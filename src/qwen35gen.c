#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * qwen35 9B — forward completo (32 camadas) + geracao greedy.
 *
 * Hibrido: camadas "linear_attention" (GatedDeltaNet, estado recorrente)
 * alternadas com "full_attention" (a cada 4, com KV cache).
 *
 * IMPORTANTE: o Store e um cache LRU. Nao se pode guardar ponteiros de
 * todas as camadas — os tensores antigos sao despejados e os ponteiros
 * ficam pendurados. Por isso os pesos de cada camada sao carregados
 * sob demanda, imediatamente antes do uso. So o estado (S, conv, KV) e
 * nosso, alocado uma vez.
 */

#define G_HID      4096
#define G_VHEADS   32
#define G_KHEADS   16
#define G_HD       128
#define G_KEYDIM   (G_KHEADS * G_HD)          /* 2048 */
#define G_VALDIM   (G_VHEADS * G_HD)          /* 4096 */
#define G_CONVDIM  (G_KEYDIM * 2 + G_VALDIM)  /* 8192 */
#define G_KERNEL   4
#define G_INTER    12288
#define G_EPS      1e-6f
#define G_NL       32
#define G_MAXSEQ   64
#define G_KV       4
#define G_AHD      256
#define G_QOUT     (16 * G_AHD)               /* 8192 */
#define G_KDIM     (G_KV * G_AHD)             /* 1024 */
#define G_VOCAB    248320
#define G_ROTDIM   64
#define G_ROTHALF  32

static GgufTensor *findt(GgufIndex *ix, const char *name)
{
    for (uint64_t i = 0; i < ix->n_tensors; i++)
        if (strcmp(ix->tensors[i].name, name) == 0)
            return &ix->tensors[i];
    return NULL;
}

static void rmsnorm_add1(float *x, const float *w, uint64_t n, float eps)
{
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++)
        ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] * inv * (1.0f + w[i]);
}

static float sigmoidf_(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static float softplusf_(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

static void l2norm_row(float *x, uint64_t n, float eps)
{
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++)
        ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] *= inv;
}

typedef struct {
    GgufIndex *ix;
    Store     *s;
    Gov       *g;
    int        add1;

    int        is_full[G_NL];

    uint8_t *qkv[G_NL], *gz[G_NL], *linout[G_NL], *conv[G_NL];
    uint8_t *alpha[G_NL], *beta_[G_NL];
    uint32_t tqkv[G_NL], tgz[G_NL], tlo[G_NL], tconv[G_NL], ta[G_NL], tb[G_NL];

    uint8_t *aq[G_NL], *ak[G_NL], *av[G_NL], *ao[G_NL];
    uint32_t taq[G_NL], tak[G_NL], tav[G_NL], tao[G_NL];

    uint8_t *fg[G_NL], *fu[G_NL], *fd[G_NL];
    uint32_t tfg[G_NL], tfu[G_NL], tfd[G_NL];

    float *an[G_NL], *pan[G_NL], *qn[G_NL], *kn[G_NL];
    float *dtb[G_NL], *alog[G_NL], *snorm[G_NL];

    float *S[G_NL], *chist[G_NL];
    float *Kc[G_NL], *Vc[G_NL];

    uint8_t *emb, *outw;
    uint32_t temb, tout;
    float *onorm;

    float *x, *res, *xn, *xin;
    float *mixed, *convb, *zbuf, *babuf, *aabuf;
    float *q32, *k32, *vvb, *core;
    float *qg, *qq, *gate, *kk, *vfull, *attn;
    float *ffg, *ffu, *ffout, *mixout;
    float *scores;
    float *logits;
    int    dbg;
} Q35;

static int q35_loadq(Q35 *M, const char *nm, uint8_t **dst)
{
    uint64_t nb = 0;
    char err[256];
    if (store_get(M->s, M->ix, nm, M->g, dst, &nb, err, sizeof err) != 0) {
        fprintf(stderr, "q35: %s\n", err);
        return -1;
    }
    return 0;
}

static int q35_loadf(Q35 *M, const char *nm, float **dst)
{
    uint8_t *d = NULL;
    uint64_t nb = 0;
    char err[256];
    if (store_get(M->s, M->ix, nm, M->g, &d, &nb, err, sizeof err) != 0) {
        fprintf(stderr, "q35: %s\n", err);
        return -1;
    }
    *dst = (float *)d;
    return 0;
}

/* Descobre o tipo da camada e aloca o estado que nos pertence. */
static int q35_detect(Q35 *M, int L)
{
    char nm[128];
    snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", L);
    M->is_full[L] = (findt(M->ix, nm) == NULL);

    if (!M->is_full[L]) {
        M->S[L]     = calloc((size_t)G_VHEADS * G_HD * G_HD, sizeof(float));
        M->chist[L] = calloc((size_t)3 * G_CONVDIM, sizeof(float));
        if (!M->S[L] || !M->chist[L])
            return -1;
    } else {
        M->Kc[L] = calloc((size_t)G_MAXSEQ * G_KDIM, sizeof(float));
        M->Vc[L] = calloc((size_t)G_MAXSEQ * G_KDIM, sizeof(float));
        if (!M->Kc[L] || !M->Vc[L])
            return -1;
    }
    return 0;
}

/* Carrega os pesos de UMA camada (sobrescreve os ponteiros daquela camada). */
static int q35_layer_load(Q35 *M, int L)
{
    char nm[128];

    #define LNAME(suf) snprintf(nm, sizeof nm, "blk.%d.%s", L, suf)
    #define LQ(data, ty, suf) do { \
        LNAME(suf); \
        GgufTensor *_t = findt(M->ix, nm); \
        if (!_t || q35_loadq(M, nm, &M->data[L]) != 0) { \
            fprintf(stderr, "q35: camada %d sem %s\n", L, nm); return -1; } \
        M->ty[L] = _t->type; \
    } while (0)
    #define LF(data, suf) do { \
        LNAME(suf); \
        if (q35_loadf(M, nm, &M->data[L]) != 0) return -1; \
    } while (0)

    LF(an,  "attn_norm.weight");
    LF(pan, "post_attention_norm.weight");
    LQ(fg, tfg, "ffn_gate.weight");
    LQ(fu, tfu, "ffn_up.weight");
    LQ(fd, tfd, "ffn_down.weight");

    if (!M->is_full[L]) {
        LQ(qkv,    tqkv,  "attn_qkv.weight");
        LQ(gz,     tgz,   "attn_gate.weight");
        LQ(linout, tlo,   "ssm_out.weight");
        LQ(conv,   tconv, "ssm_conv1d.weight");
        LQ(alpha,  ta,    "ssm_alpha.weight");
        LQ(beta_,  tb,    "ssm_beta.weight");
        LF(dtb,   "ssm_dt.bias");
        LF(alog,  "ssm_a");
        LF(snorm, "ssm_norm.weight");
    } else {
        LQ(aq, taq, "attn_q.weight");
        LQ(ak, tak, "attn_k.weight");
        LQ(av, tav, "attn_v.weight");
        LQ(ao, tao, "attn_output.weight");
        LF(qn, "attn_q_norm.weight");
        LF(kn, "attn_k_norm.weight");
    }
    #undef LQ
    #undef LF
    #undef LNAME
    return 0;
}

static int q35_alloc(Q35 *M)
{
    #define AL(v, n) do { v = calloc((n), sizeof(float)); if (!v) return -1; } while (0)
    AL(M->x, G_HID); AL(M->res, G_HID); AL(M->xn, G_HID); AL(M->xin, G_HID);
    AL(M->mixed, G_CONVDIM); AL(M->convb, G_CONVDIM);
    AL(M->zbuf, G_VALDIM);
    AL(M->babuf, G_VHEADS); AL(M->aabuf, G_VHEADS);
    AL(M->q32, G_VHEADS * G_HD); AL(M->k32, G_VHEADS * G_HD);
    AL(M->vvb, G_VHEADS * G_HD); AL(M->core, G_VHEADS * G_HD);
    AL(M->qg, G_QOUT); AL(M->qq, G_QOUT); AL(M->gate, G_QOUT);
    AL(M->kk, G_KDIM); AL(M->vfull, G_KDIM); AL(M->attn, G_QOUT);
    AL(M->ffg, G_INTER); AL(M->ffu, G_INTER); AL(M->ffout, G_HID);
    AL(M->mixout, G_HID);
    AL(M->scores, G_MAXSEQ);
    AL(M->logits, G_VOCAB);
    #undef AL
    return 0;
}

/* RoPE parcial (64 de 256), convencao meia-metade (NeoX), posicao unica. */
static void q35_rope(float *q, int nh, int pos)
{
    for (int h = 0; h < nh; h++) {
        float *qh = q + h * G_AHD;
        for (int i = 0; i < G_ROTHALF; i++) {
            float ang = (float)pos * powf(1e7f, -2.0f * (float)i / (float)G_ROTDIM);
            float c = cosf(ang), s = sinf(ang);
            float a = qh[i], b = qh[i + G_ROTHALF];
            qh[i]             = a * c - b * s;
            qh[i + G_ROTHALF] = b * c + a * s;
        }
    }
}

static void q35_lin_step(Q35 *M, int L, const float *xn, int pos, float *out)
{
    matvec(M->tqkv[L], M->qkv[L], G_CONVDIM, G_HID, xn, M->mixed);
    matvec(M->tgz[L],  M->gz[L],  G_VALDIM, G_HID, xn, M->zbuf);
    matvec(M->ta[L],   M->alpha[L], G_VHEADS, G_HID, xn, M->aabuf);
    matvec(M->tb[L],   M->beta_[L], G_VHEADS, G_HID, xn, M->babuf);

    /* conv causal depthwise (kernel 4) + SiLU */
    const float *cw = (const float *)M->conv[L];
    float *hist = M->chist[L];
    for (int c = 0; c < G_CONVDIM; c++) {
        float acc = cw[c * G_KERNEL + 3] * M->mixed[c];
        if (pos >= 1)
            acc += cw[c * G_KERNEL + 2] * hist[(size_t)((pos - 1) % 3) * G_CONVDIM + c];
        if (pos >= 2)
            acc += cw[c * G_KERNEL + 1] * hist[(size_t)((pos - 2) % 3) * G_CONVDIM + c];
        if (pos >= 3)
            acc += cw[c * G_KERNEL + 0] * hist[(size_t)((pos - 3) % 3) * G_CONVDIM + c];
        M->convb[c] = acc;
    }
    silu_f32(M->convb, G_CONVDIM);
    memcpy(hist + (size_t)(pos % 3) * G_CONVDIM, M->mixed,
           G_CONVDIM * sizeof(float));

    for (int vh = 0; vh < G_VHEADS; vh++) {
        int kh = vh / (G_VHEADS / G_KHEADS);
        for (int d = 0; d < G_HD; d++) {
            M->q32[vh * G_HD + d] = M->convb[kh * G_HD + d];
            M->k32[vh * G_HD + d] = M->convb[G_KEYDIM + kh * G_HD + d];
            M->vvb[vh * G_HD + d] = M->convb[2 * G_KEYDIM + vh * G_HD + d];
        }
    }

    const float qscale = 1.0f / sqrtf((float)G_HD);
    for (int vh = 0; vh < G_VHEADS; vh++) {
        float *qp = M->q32 + vh * G_HD;
        float *kp = M->k32 + vh * G_HD;
        l2norm_row(qp, G_HD, 1e-6f);
        l2norm_row(kp, G_HD, 1e-6f);
        for (int d = 0; d < G_HD; d++)
            qp[d] *= qscale;
    }

    for (int vh = 0; vh < G_VHEADS; vh++) {
        float beta = sigmoidf_(M->babuf[vh]);
        float gt = -expf(M->alog[L][vh]) *
                   softplusf_(M->aabuf[vh] + M->dtb[L][vh]);
        float decay = expf(gt);
        float *Sh = M->S[L] + (size_t)vh * G_HD * G_HD;
        const float *kp = M->k32 + vh * G_HD;
        const float *qp = M->q32 + vh * G_HD;
        const float *vp = M->vvb + vh * G_HD;
        float *op = M->core + vh * G_HD;

        for (int j = 0; j < G_HD; j++)
            for (int d = 0; d < G_HD; d++)
                Sh[j * G_HD + d] *= decay;

        float kv_mem[G_HD], delta[G_HD];
        for (int d = 0; d < G_HD; d++) {
            double acc = 0.0;
            for (int j = 0; j < G_HD; j++)
                acc += (double)Sh[j * G_HD + d] * (double)kp[j];
            kv_mem[d] = (float)acc;
        }
        for (int d = 0; d < G_HD; d++)
            delta[d] = (vp[d] - kv_mem[d]) * beta;
        for (int j = 0; j < G_HD; j++)
            for (int d = 0; d < G_HD; d++)
                Sh[j * G_HD + d] += kp[j] * delta[d];

        for (int d = 0; d < G_HD; d++) {
            double acc = 0.0;
            for (int j = 0; j < G_HD; j++)
                acc += (double)Sh[j * G_HD + d] * (double)qp[j];
            op[d] = (float)acc;
        }
    }

    for (int vh = 0; vh < G_VHEADS; vh++) {
        float *op = M->core + vh * G_HD;
        const float *zp = M->zbuf + vh * G_HD;
        rmsnorm_f32(op, M->snorm[L], G_HD, G_EPS);
        /* Qwen3_5RMSNormGated: norm antes do gate, gate = silu(z) = z*sigmoid(z) */
        for (int d = 0; d < G_HD; d++) {
            float z = zp[d];
            op[d] *= z * sigmoidf_(z);
        }
    }

    matvec(M->tlo[L], M->linout[L], G_HID, G_VALDIM, M->core, out);
}

static void q35_att_step(Q35 *M, int L, const float *xn, int pos, float *out)
{
    matvec(M->taq[L], M->aq[L], G_QOUT, G_HID, xn, M->qg);
    matvec(M->tak[L], M->ak[L], G_KDIM, G_HID, xn, M->kk);
    matvec(M->tav[L], M->av[L], G_KDIM, G_HID, xn, M->vfull);

    for (int h = 0; h < 16; h++) {
        memcpy(M->qq + h * G_AHD, M->qg + h * 2 * G_AHD, G_AHD * sizeof(float));
        memcpy(M->gate + h * G_AHD, M->qg + h * 2 * G_AHD + G_AHD,
               G_AHD * sizeof(float));
    }

    for (int h = 0; h < 16; h++) {
        float *p = M->qq + h * G_AHD;
        if (M->add1)
            rmsnorm_add1(p, M->qn[L], G_AHD, G_EPS);
        else
            rmsnorm_f32(p, M->qn[L], G_AHD, G_EPS);
    }
    for (int h = 0; h < G_KV; h++) {
        float *p = M->kk + h * G_AHD;
        if (M->add1)
            rmsnorm_add1(p, M->kn[L], G_AHD, G_EPS);
        else
            rmsnorm_f32(p, M->kn[L], G_AHD, G_EPS);
    }

    q35_rope(M->qq, 16, pos);
    q35_rope(M->kk, G_KV, pos);

    memcpy(M->Kc[L] + (size_t)pos * G_KDIM, M->kk, G_KDIM * sizeof(float));
    memcpy(M->Vc[L] + (size_t)pos * G_KDIM, M->vfull, G_KDIM * sizeof(float));

    const float scale = 1.0f / sqrtf((float)G_AHD);
    const int npos = pos + 1;
    for (int h = 0; h < 16; h++) {
        int kvh = h / (16 / G_KV);
        const float *qp = M->qq + h * G_AHD;
        float mx = -1e30f;
        for (int p = 0; p < npos; p++) {
            const float *kh = M->Kc[L] + (size_t)p * G_KDIM + kvh * G_AHD;
            double sc = 0.0;
            for (int d = 0; d < G_AHD; d++)
                sc += (double)qp[d] * (double)kh[d];
            M->scores[p] = (float)sc * scale;
            if (M->scores[p] > mx)
                mx = M->scores[p];
        }
        double sum = 0.0;
        for (int p = 0; p < npos; p++) {
            M->scores[p] = expf(M->scores[p] - mx);
            sum += M->scores[p];
        }
        float inv = (float)(1.0 / sum);
        for (int p = 0; p < npos; p++)
            M->scores[p] *= inv;

        float *oh = M->attn + h * G_AHD;
        for (int d = 0; d < G_AHD; d++) {
            double acc = 0.0;
            for (int p = 0; p < npos; p++) {
                const float *vh = M->Vc[L] + (size_t)p * G_KDIM + kvh * G_AHD;
                acc += (double)M->scores[p] * (double)vh[d];
            }
            oh[d] = (float)acc;
        }
    }

    for (int i = 0; i < G_HID; i++)
        M->attn[i] *= sigmoidf_(M->gate[i]);

    matvec(M->tao[L], M->ao[L], G_HID, G_HID, M->attn, out);
}

static int q35_token(Q35 *M, int tok, int pos)
{
    if (q35_loadq(M, "token_embd.weight", &M->emb) != 0)
        return -1;
    embed_row_f32(M->temb, M->emb, G_HID, (uint64_t)tok, M->x);

    for (int L = 0; L < G_NL; L++) {
        if (q35_layer_load(M, L) != 0)
            return -1;

        memcpy(M->res, M->x, G_HID * sizeof(float));
        memcpy(M->xn, M->x, G_HID * sizeof(float));
        if (M->add1)
            rmsnorm_add1(M->xn, M->an[L], G_HID, G_EPS);
        else
            rmsnorm_f32(M->xn, M->an[L], G_HID, G_EPS);

        if (!M->is_full[L])
            q35_lin_step(M, L, M->xn, pos, M->mixout);
        else
            q35_att_step(M, L, M->xn, pos, M->mixout);

        for (int i = 0; i < G_HID; i++)
            M->x[i] = M->res[i] + M->mixout[i];

        memcpy(M->res, M->x, G_HID * sizeof(float));
        memcpy(M->xn, M->x, G_HID * sizeof(float));
        if (M->add1)
            rmsnorm_add1(M->xn, M->pan[L], G_HID, G_EPS);
        else
            rmsnorm_f32(M->xn, M->pan[L], G_HID, G_EPS);

        matvec(M->tfg[L], M->fg[L], G_INTER, G_HID, M->xn, M->ffg);
        matvec(M->tfu[L], M->fu[L], G_INTER, G_HID, M->xn, M->ffu);
        swiglu_f32(M->ffg, M->ffu, G_INTER);
        matvec(M->tfd[L], M->fd[L], G_HID, G_INTER, M->ffg, M->ffout);

        for (int i = 0; i < G_HID; i++)
            M->x[i] = M->res[i] + M->ffout[i];

        if (M->dbg) {
            double nm = 0.0, nf = 0.0, nx = 0.0;
            for (int i = 0; i < G_HID; i++) {
                nm += (double)M->mixout[i] * M->mixout[i];
                nf += (double)M->ffout[i] * M->ffout[i];
                nx += (double)M->x[i] * M->x[i];
            }
            fprintf(stderr, "L%02d %s |mix|=%.3f |ff|=%.3f |x|=%.3f\n", L,
                    M->is_full[L] ? "att" : "ssm", sqrt(nm), sqrt(nf),
                    sqrt(nx));
        }
    }

    if (q35_loadf(M, "output_norm.weight", &M->onorm) != 0)
        return -1;
    if (q35_loadq(M, "output.weight", &M->outw) != 0)
        return -1;

    memcpy(M->xn, M->x, G_HID * sizeof(float));
    if (M->add1)
        rmsnorm_add1(M->xn, M->onorm, G_HID, G_EPS);
    else
        rmsnorm_f32(M->xn, M->onorm, G_HID, G_EPS);

    matvec(M->tout, M->outw, G_VOCAB, G_HID, M->xn, M->logits);
    return 0;
}

int qwen35_generate_test(GgufIndex *ix, Store *s, Gov *g,
                         const char *prompt, int n_gen)
{
    Q35 *M = calloc(1, sizeof(Q35));
    if (!M)
        return 1;
    M->ix = ix;
    M->s = s;
    M->g = g;
    M->dbg = getenv("Q35_DBG") != NULL;

    for (int L = 0; L < G_NL; L++)
        if (q35_detect(M, L) != 0)
            return 1;

    if (q35_loadf(M, "blk.0.attn_norm.weight", &M->an[0]) != 0)
        return 1;
    {
        double sum = 0.0, amin = 1e30, amax = -1e30;
        int neg = 0;
        for (int i = 0; i < G_HID; i++) {
            double v = M->an[0][i];
            sum += v;
            if (v < amin) amin = v;
            if (v > amax) amax = v;
            if (v < 0) neg++;
        }
        double mean = sum / (double)G_HID;
        /* zero-centrado: y = x*rsqrt(mean+eps)*(1+w); convertido: w ja' e' 1+w */
        M->add1 = mean < 0.5;
        fprintf(stderr, "q35: attn_norm mean=%.4f min=%.4f max=%.4f neg=%d add1=%d\n",
                mean, amin, amax, neg, M->add1);
    }
    if (M->dbg) {
        const char *probe[3] = { "blk.0.ssm_norm.weight",
                                 "blk.3.attn_q_norm.weight",
                                 "output_norm.weight" };
        for (int k = 0; k < 3; k++) {
            float *p = NULL;
            if (q35_loadf(M, probe[k], &p) != 0 || !p)
                continue;
            GgufTensor *t = findt(ix, probe[k]);
            uint64_t nn = t ? t->dims[0] : 128;
            double s2 = 0.0, lo = 1e30, hi = -1e30;
            for (uint64_t i = 0; i < nn; i++) {
                s2 += p[i];
                if (p[i] < lo) lo = p[i];
                if (p[i] > hi) hi = p[i];
            }
            fprintf(stderr, "q35: %-26s mean=%.4f min=%.4f max=%.4f n=%llu\n",
                    probe[k], s2 / (double)nn, lo, hi,
                    (unsigned long long)nn);
        }

        /* consistencia do arquivo: linha do embedding x linha da cabeca */
        GgufTensor *te = findt(ix, "token_embd.weight");
        GgufTensor *to = findt(ix, "output.weight");
        uint8_t *emb = NULL, *outw = NULL;
        if (te && to && q35_loadq(M, "token_embd.weight", &emb) == 0 &&
            q35_loadq(M, "output.weight", &outw) == 0) {
            float *va = malloc((size_t)G_HID * sizeof(float));
            float *vb = malloc((size_t)G_HID * sizeof(float));
            if (va && vb) {
                int ids[3] = { 220, 64, 15 };
                for (int k = 0; k < 3; k++) {
                    embed_row_f32(te->type, emb, G_HID, (uint64_t)ids[k], va);
                    embed_row_f32(to->type, outw, G_HID, (uint64_t)ids[k], vb);
                    double dot = 0.0, na = 0.0, nb2 = 0.0;
                    for (int i = 0; i < G_HID; i++) {
                        dot += (double)va[i] * vb[i];
                        na += (double)va[i] * va[i];
                        nb2 += (double)vb[i] * vb[i];
                    }
                    fprintf(stderr, "q35: cos(tok %d) emb.head = %.4f |emb|=%.2f |head|=%.2f\n",
                            ids[k], dot / sqrt(na * nb2 + 1e-30),
                            sqrt(na), sqrt(nb2));
                }
            }
            free(va);
            free(vb);
        }
    }

    {
        GgufTensor *te = findt(M->ix, "token_embd.weight");
        GgufTensor *to = findt(M->ix, "output.weight");
        if (!te || !to) {
            fprintf(stderr, "q35: embedding/cabeca ausentes\n");
            return 1;
        }
        M->temb = te->type;
        M->tout = to->type;
    }

    if (q35_alloc(M) != 0) {
        fprintf(stderr, "q35: sem memoria\n");
        return 1;
    }

    Tok *tk = NULL;
    char terr[256];
    if (tok_load(&tk, ix->path, terr, sizeof terr) != 0)
        fprintf(stderr, "q35: tokenizador indisponivel: %s\n", terr);

    int pids[64];
    int np = 0;
    if (tk && prompt && prompt[0]) {
        np = tok_encode(tk, prompt, pids, 32);
        if (np < 0)
            np = 0;
    }
    if (np == 0) {
        pids[0] = 0;
        np = 1;
    }
    if (n_gen <= 0)
        n_gen = 8;
    if (np + n_gen > G_MAXSEQ)
        n_gen = G_MAXSEQ - np;
    if (n_gen < 1)
        n_gen = 1;

    printf("{\"arch\":\"qwen35\",\"layers\":%d,\"add1\":%s,"
           "\"n_prompt\":%d,\"prompt_ids\":[",
           G_NL, M->add1 ? "true" : "false", np);
    for (int i = 0; i < np; i++)
        printf("%s%d", i ? "," : "", pids[i]);
    printf("],\"tokens\":[");
    fflush(stdout);

    int pos = 0;
    double ms = 0.0;
    double tot_ms = 0.0;
    int n_steps = 0;
    for (int i = 0; i < np; i++) {
        double t0 = gov_now();
        if (q35_token(M, pids[i], pos) != 0) {
            printf("],\"error\":\"falha na camada\"}\n");
            tok_free(tk);
            return 1;
        }
        ms = (gov_now() - t0) * 1000.0;
        tot_ms += ms;
        n_steps++;
        pos++;
    }

    Buf text;
    buf_init(&text, 256);
    int gen = 0;
    int hit_eos = 0;
    int eos = tok_eos(tk);

    for (int step = 0; step < n_gen; step++) {
        int i1 = 0;
        float v1 = -1e30f;
        for (int i = 0; i < G_VOCAB; i++) {
            float v = M->logits[i];
            if (v > v1) { v1 = v; i1 = i; }
        }
        if (!isfinite(v1)) {
            printf("],\"error\":\"logits nao finitos\"}\n");
            break;
        }

        if (eos >= 0 && i1 == eos)
            hit_eos = 1;

        if (M->dbg && step == 0) {
            double mx = -1e30;
            for (int i = 0; i < G_VOCAB; i++)
                if (M->logits[i] > mx)
                    mx = M->logits[i];
            double sum = 0.0;
            for (int i = 0; i < G_VOCAB; i++)
                sum += exp((double)M->logits[i] - mx);
            int best[5] = {0}, bid[5];
            float bv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
            for (int i = 0; i < G_VOCAB; i++) {
                float v = M->logits[i];
                for (int k = 0; k < 5; k++)
                    if (v > bv[k]) {
                        for (int j = 4; j > k; j--) {
                            bv[j] = bv[j - 1];
                            bid[j] = bid[j - 1];
                        }
                        bv[k] = v;
                        bid[k] = i;
                        break;
                    }
            }
            (void)best;
            for (int k = 0; k < 5; k++)
                fprintf(stderr, "top%d id=%d logit=%.3f p=%.4f\n", k, bid[k],
                        bv[k], exp((double)bv[k] - mx) / sum);
        }

        printf("%s{\"pos\":%d,\"tok\":%d,\"max\":%.3f,\"ms\":%.0f}",
               step ? "," : "", pos - 1, i1, v1, ms);
        fflush(stdout);

        if (tk)
            tok_decode(tk, &i1, 1, &text);
        gen++;

        if (hit_eos || pos >= G_MAXSEQ)
            break;

        double t0 = gov_now();
        if (q35_token(M, i1, pos) != 0)
            break;
        ms = (gov_now() - t0) * 1000.0;
        tot_ms += ms;
        n_steps++;
        pos++;
    }

    if (n_steps > 0) {
        /* tempo de parede sozinho engana: registra a carga ambiente junto */
        double la[3] = { 0.0, 0.0, 0.0 };
        FILE *lf = fopen("/proc/loadavg", "r");
        if (lf) {
            if (fscanf(lf, "%lf %lf %lf", &la[0], &la[1], &la[2]) != 3) {
                la[0] = la[1] = la[2] = 0.0;
            }
            fclose(lf);
        }
        fprintf(stderr,
                "q35: %d passos, %.1f ms/token (total %.1f ms) | load %.2f %.2f %.2f\n",
                n_steps, tot_ms / (double)n_steps, tot_ms, la[0], la[1], la[2]);
    }

    printf("],\"seq_len\":%d,\"gen\":%d,\"eos\":%s,\"text\":\"",
           pos, gen, hit_eos ? "true" : "false");
    if (text.p) {
        for (size_t i = 0; i < text.len; i++) {
            unsigned char c = (unsigned char)text.p[i];
            if (c == '"' || c == '\\')
                printf("\\%c", c);
            else if (c == '\n')
                printf("\\n");
            else if (c == '\r')
                printf("\\r");
            else if (c == '\t')
                printf("\\t");
            else if (c < 0x20)
                printf("\\u%04x", c);
            else
                putchar(c);
        }
    }
    printf("\"}\n");
    if (text.p)
        free(text.p);
    tok_free(tk);
    return 0;
}
