#define _GNU_SOURCE
#include "motor.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * VoxCPM2 (arch audiocpp) — pipeline completo em C.
 *
 *   texto --> base_lm (MiniCPM 28 camadas, sem lm_head: o LM gera traco
 *             latente, nao tokens)
 *         --> residual_lm (8 camadas, sem RoPE) refina sobre fusion_concat_proj
 *         --> DiT / flow matching (12 camadas, Euler + CFG zero-star)
 *         --> feat_encoder (LocEnc) devolve o latente ao espaco do LM
 *         --> decoder do audio VAE (BigVGAN causal, depthwise) -> 48 kHz
 *
 * O GGUF e' mapeado com mmap; os tensores sao lidos direto do mapa (page
 * cache, sem copia e sem LRU com ponteiro pendurado). O kernel devolve as
 * paginas sob pressao de RAM.
 *
 * Tensores sem nome no GGUF: as 12 camadas do DiT sairam como
 * `_audiocpp.<570+9*L+slot>`, na ordem alfabetica do state_dict
 * (input_layernorm, mlp.down, mlp.gate, mlp.up, post_attention_layernorm,
 *  self_attn.k, o, q, v).
 */

/* ---------------- dimensoes (config.json) ---------------- */
#define VC_H        2048
#define VC_NL       28
#define VC_NH       16
#define VC_NKV      2
#define VC_HD       128
#define VC_QD       (VC_NH * VC_HD)   /* 2048 */
#define VC_KD       (VC_NKV * VC_HD)  /* 256  */
#define VC_INTER    6144
#define VC_EPS      1e-5f
#define VC_VOCAB    73448
#define VC_RL       8
#define VC_PATCH    4
#define VC_FEAT     64

#define VC_DH       1024
#define VC_DQD      (16 * 128)        /* 2048 */
#define VC_DKD      (2 * 128)         /* 256  */

#define VC_KVCAP    512

#define VC_AUDIO_START 101

static const float VC_ROPE_FACTOR[64] = {
    0.99779972f, 1.01465830f, 1.03496804f, 1.05942925f, 1.08888150f,
    1.12433014f, 1.16697710f, 1.21825681f, 1.27987724f, 1.35386668f,
    1.44262590f, 1.54898534f, 1.67626582f, 1.82834076f, 2.00969561f,
    2.22547893f, 2.48153638f, 2.78441593f, 3.14132891f, 3.56004784f,
    4.04871938f, 4.61556954f, 5.26848195f, 6.01443859f, 6.85883005f,
    7.80466826f, 8.85176873f, 9.99600493f, 11.22876612f, 12.53675756f,
    13.90225770f, 15.30388519f, 16.71783761f, 18.11946510f, 19.48496524f,
    20.79295668f, 22.02571787f, 23.16995407f, 24.21705454f, 25.16289275f,
    26.00728421f, 26.75324085f, 27.40615326f, 27.97300342f, 28.46167495f,
    28.88039389f, 29.23730686f, 29.54018642f, 29.79624387f, 30.01202719f,
    30.19338204f, 30.34545698f, 30.47273746f, 30.57909690f, 30.66785612f,
    30.74184556f, 30.80346599f, 30.85474570f, 30.89739266f, 30.93284130f,
    30.96229355f, 30.98675476f, 31.00706450f, 31.02392308f
};

typedef struct {
    int            fd;
    const uint8_t *map;
    size_t         size;
    GgufIndex      ix;
} VCM;

static GgufTensor *vcm_t(VCM *m, const char *name)
{
    for (uint64_t i = 0; i < m->ix.n_tensors; i++)
        if (strcmp(m->ix.tensors[i].name, name) == 0)
            return &m->ix.tensors[i];
    return NULL;
}

static const uint8_t *vcm_d(VCM *m, const char *name, GgufTensor **out)
{
    GgufTensor *t = vcm_t(m, name);
    if (!t) {
        fprintf(stderr, "voxcpm: tensor ausente: %s\n", name);
        return NULL;
    }
    if (out)
        *out = t;
    return m->map + m->ix.data_offset + t->offset;
}

/* ---------------- pilha transformer ---------------- */
typedef struct {
    int H, NH, NKV, HD, QD, KD, INTER, NL, rope;
} XC;

static const XC XC_LM  = { VC_H,  16, 2, 128, VC_QD,  VC_KD,  VC_INTER, VC_NL, 1 };
static const XC XC_RES = { VC_H,  16, 2, 128, VC_QD,  VC_KD,  VC_INTER, VC_RL, 0 };
static const XC XC_ENC = { VC_DH, 16, 2, 128, VC_DQD, VC_DKD, 4096,     12,    1 };
static const XC XC_DIT = { VC_DH, 16, 2, 128, VC_DQD, VC_DKD, 4096,     12,    1 };

typedef void (*VFmt)(int L, int slot, char *buf, size_t n, void *ud);

typedef struct { float *k, *v; } KVL;
typedef struct { KVL *l; int nl, cap; } KVC;

static int kvc_init(KVC *c, int nl, int cap, int kd)
{
    memset(c, 0, sizeof *c);
    c->l = calloc((size_t)nl, sizeof(KVL));
    if (!c->l)
        return -1;
    c->nl = nl;
    c->cap = cap;
    for (int i = 0; i < nl; i++) {
        c->l[i].k = calloc((size_t)cap * kd, sizeof(float));
        c->l[i].v = calloc((size_t)cap * kd, sizeof(float));
        if (!c->l[i].k || !c->l[i].v)
            return -1;
    }
    return 0;
}

static void kvc_free(KVC *c)
{
    if (!c->l)
        return;
    for (int i = 0; i < c->nl; i++) {
        free(c->l[i].k);
        free(c->l[i].v);
    }
    free(c->l);
    c->l = NULL;
}

static void rmsnorm_w(float *x, const float *w, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++)
        ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++)
        x[i] = x[i] * inv * w[i];
}

static void lin(const uint8_t *w, uint32_t ty, const float *bias,
                int out_dim, int in_dim, const float *x, float *y)
{
    matvec(ty, w, (uint64_t)out_dim, (uint64_t)in_dim, x, y);
    if (bias)
        for (int i = 0; i < out_dim; i++)
            y[i] += bias[i];
}

static void rope_apply(float *v, int nh, int hd, int pos)
{
    int half = hd / 2;
    for (int h = 0; h < nh; h++) {
        float *p = v + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float inv = powf(10000.0f, -2.0f * (float)i / (float)hd);
            float ang = (float)pos * (1.0f / VC_ROPE_FACTOR[i]) * inv;
            float c = cosf(ang), s = sinf(ang);
            float a = p[i], b = p[i + half];
            p[i]        = a * c - b * s;
            p[i + half] = b * c + a * s;
        }
    }
}

/*
 * Roda n tokens por uma pilha transformer.
 *   kv == NULL -> atencao plena entre os n tokens (DiT / LocEnc)
 *   kv != NULL -> k/v no cache, atencao causal ate pos0+i
 * x entra como embeddings (n x H) e sai normalizado pela norm final.
 */
static int xf_run(VCM *m, const XC *c, VFmt fmt, void *ud, const char *final_norm,
                  float *x, int n, KVC *kv, int pos0)
{
    const int H = c->H, QD = c->QD, KD = c->KD, INTER = c->INTER;
    const int NH = c->NH, NKV = c->NKV, HD = c->HD;

    float *xn   = malloc((size_t)n * H * sizeof(float));
    float *qb   = malloc((size_t)n * QD * sizeof(float));
    float *kb   = malloc((size_t)n * KD * sizeof(float));
    float *vb   = malloc((size_t)n * KD * sizeof(float));
    float *att  = malloc((size_t)n * QD * sizeof(float));
    float *proj = malloc((size_t)H * sizeof(float));
    float *gate = malloc((size_t)INTER * sizeof(float));
    float *up   = malloc((size_t)INTER * sizeof(float));
    float *wbuf = malloc((size_t)H * sizeof(float));
    float *n1   = malloc((size_t)H * sizeof(float));
    float *n2   = malloc((size_t)H * sizeof(float));
    float *scores = malloc((size_t)(pos0 + n + 2) * sizeof(float));
    int rc = -1;

    if (!xn || !qb || !kb || !vb || !att || !proj || !gate || !up || !wbuf ||
        !n1 || !n2 || !scores)
        goto done;

    if (kv && pos0 + n > kv->cap) {
        fprintf(stderr, "voxcpm: cache de KV insuficiente (%d+%d > %d)\n", pos0, n,
                kv->cap);
        goto done;
    }

    for (int L = 0; L < c->NL; L++) {
        char nm[160];
        GgufTensor *t;
        const uint8_t *p;

        fmt(L, 0, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        deq_row(t->type, p, n1, H);
        for (int i = 0; i < n; i++) {
            memcpy(xn + (size_t)i * H, x + (size_t)i * H, H * sizeof(float));
            rmsnorm_w(xn + (size_t)i * H, n1, H, VC_EPS);
        }

        fmt(L, 7, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        for (int i = 0; i < n; i++)
            lin(p, t->type, NULL, QD, H, xn + (size_t)i * H, qb + (size_t)i * QD);

        fmt(L, 5, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        for (int i = 0; i < n; i++)
            lin(p, t->type, NULL, KD, H, xn + (size_t)i * H, kb + (size_t)i * KD);

        fmt(L, 8, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        for (int i = 0; i < n; i++)
            lin(p, t->type, NULL, KD, H, xn + (size_t)i * H, vb + (size_t)i * KD);

        if (c->rope)
            for (int i = 0; i < n; i++) {
                rope_apply(qb + (size_t)i * QD, NH, HD, pos0 + i);
                rope_apply(kb + (size_t)i * KD, NKV, HD, pos0 + i);
            }

        if (kv)
            for (int i = 0; i < n; i++) {
                memcpy(kv->l[L].k + (size_t)(pos0 + i) * KD,
                       kb + (size_t)i * KD, (size_t)KD * sizeof(float));
                memcpy(kv->l[L].v + (size_t)(pos0 + i) * KD,
                       vb + (size_t)i * KD, (size_t)KD * sizeof(float));
            }

        const float scale = 1.0f / sqrtf((float)HD);
        for (int i = 0; i < n; i++) {
            int nkey = kv ? (pos0 + i + 1) : n;
            for (int h = 0; h < NH; h++) {
                int kh = h / (NH / NKV);
                const float *qp = qb + (size_t)i * QD + (size_t)h * HD;
                float mx = -1e30f;
                for (int j = 0; j < nkey; j++) {
                    const float *kp = kv ? (kv->l[L].k + (size_t)j * KD + (size_t)kh * HD)
                                         : (kb + (size_t)j * KD + (size_t)kh * HD);
                    double sc = 0.0;
                    for (int d = 0; d < HD; d++)
                        sc += (double)qp[d] * (double)kp[d];
                    scores[j] = (float)sc * scale;
                    if (scores[j] > mx)
                        mx = scores[j];
                }
                double sum = 0.0;
                for (int j = 0; j < nkey; j++) {
                    scores[j] = expf(scores[j] - mx);
                    sum += scores[j];
                }
                float inv = (float)(1.0 / sum);
                float *oh = att + (size_t)i * QD + (size_t)h * HD;
                for (int d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (int j = 0; j < nkey; j++) {
                        const float *vp = kv ? (kv->l[L].v + (size_t)j * KD + (size_t)kh * HD)
                                             : (vb + (size_t)j * KD + (size_t)kh * HD);
                        acc += (double)(scores[j] * inv) * (double)vp[d];
                    }
                    oh[d] = (float)acc;
                }
            }
        }

        fmt(L, 6, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        for (int i = 0; i < n; i++) {
            lin(p, t->type, NULL, H, QD, att + (size_t)i * QD, proj);
            for (int d = 0; d < H; d++)
                x[(size_t)i * H + d] += proj[d];
        }

        fmt(L, 4, nm, sizeof nm, ud);
        if (!(p = vcm_d(m, nm, &t)))
            goto done;
        deq_row(t->type, p, n2, H);

        for (int i = 0; i < n; i++) {
            memcpy(wbuf, x + (size_t)i * H, (size_t)H * sizeof(float));
            rmsnorm_w(wbuf, n2, H, VC_EPS);

            fmt(L, 2, nm, sizeof nm, ud);
            if (!(p = vcm_d(m, nm, &t)))
                goto done;
            lin(p, t->type, NULL, INTER, H, wbuf, gate);

            fmt(L, 3, nm, sizeof nm, ud);
            if (!(p = vcm_d(m, nm, &t)))
                goto done;
            lin(p, t->type, NULL, INTER, H, wbuf, up);

            swiglu_f32(gate, up, INTER);

            fmt(L, 1, nm, sizeof nm, ud);
            if (!(p = vcm_d(m, nm, &t)))
                goto done;
            lin(p, t->type, NULL, H, INTER, gate, proj);
            for (int d = 0; d < H; d++)
                x[(size_t)i * H + d] += proj[d];
        }
    }

    if (final_norm) {
        GgufTensor *t;
        const uint8_t *p = vcm_d(m, final_norm, &t);
        if (!p)
            goto done;
        float *w = malloc((size_t)H * sizeof(float));
        if (!w)
            goto done;
        deq_row(t->type, p, w, H);
        for (int i = 0; i < n; i++)
            rmsnorm_w(x + (size_t)i * H, w, H, VC_EPS);
        free(w);
    }
    rc = 0;

done:
    free(xn); free(qb); free(kb); free(vb); free(att);
    free(proj); free(gate); free(up); free(wbuf); free(n1); free(n2); free(scores);
    return rc;
}

static const char *SLOT_SUF[9] = {
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight"
};

static void fmt_prefixed(int L, int slot, char *buf, size_t n, void *ud)
{
    snprintf(buf, n, "%s.layers.%d.%s", (const char *)ud, L, SLOT_SUF[slot]);
}

static void fmt_audiocpp(int L, int slot, char *buf, size_t n, void *ud)
{
    (void)ud;
    snprintf(buf, n, "_audiocpp.%d", 570 + 9 * L + slot);
}

/* LocEnc: as camadas estao nomeadas, mas o post_attention_layernorm de cada
 * uma ficou sem nome e virou _audiocpp.<695+9*L> (um por camada, passo 9). */
static void fmt_locenc(int L, int slot, char *buf, size_t n, void *ud)
{
    (void)ud;
    if (slot == 4)
        snprintf(buf, n, "_audiocpp.%d", 695 + 9 * L);
    else
        snprintf(buf, n, "weights/feat_encoder.encoder.layers.%d.%s", L,
                 SLOT_SUF[slot]);
}

/* LocEnc: (P,64) -> 1024 (token especial + 12 camadas nao causais) */
static int locenc(VCM *m, const float *feat, float *out)
{
    GgufTensor *tw, *tb, *ts;
    const uint8_t *pw = vcm_d(m, "weights/feat_encoder.in_proj.weight", &tw);
    const uint8_t *pb = vcm_d(m, "weights/feat_encoder.in_proj.bias", &tb);
    const uint8_t *ps = vcm_d(m, "weights/feat_encoder.special_token", &ts);
    if (!pw || !pb || !ps)
        return -1;

    int seq = VC_PATCH + 1;
    float *bias = malloc((size_t)VC_DH * sizeof(float));
    float *x = malloc((size_t)seq * VC_DH * sizeof(float));
    int rc = -1;
    if (!bias || !x)
        goto done;

    deq_row(tb->type, pb, bias, VC_DH);
    deq_row(ts->type, ps, x, VC_DH);
    for (int i = 0; i < VC_PATCH; i++)
        lin(pw, tw->type, bias, VC_DH, VC_FEAT, feat + (size_t)i * VC_FEAT,
            x + (size_t)(i + 1) * VC_DH);

    rc = xf_run(m, &XC_ENC, fmt_locenc, NULL,
                "weights/feat_encoder.encoder.norm.weight", x, seq, NULL, 0);
    if (rc == 0)
        memcpy(out, x, (size_t)VC_DH * sizeof(float));
done:
    free(bias);
    free(x);
    return rc;
}

/* FSQ: 2048 -> 512, tanh, quantiza em 9 niveis, 512 -> 2048 */
typedef struct {
    const uint8_t *inw, *inb, *outw, *outb;
    uint32_t tinw, tinb, toutw, toutb;
    float *bi, *bo;
} FSQW;

static int fsq_load(VCM *m, FSQW *f)
{
    GgufTensor *t;
    memset(f, 0, sizeof *f);
    f->inw = vcm_d(m, "weights/fsq_layer.in_proj.weight", &t);
    if (!f->inw) return -1;
    f->tinw = t->type;
    f->inb = vcm_d(m, "weights/fsq_layer.in_proj.bias", &t);
    if (!f->inb) return -1;
    f->tinb = t->type;
    f->outw = vcm_d(m, "weights/fsq_layer.out_proj.weight", &t);
    if (!f->outw) return -1;
    f->toutw = t->type;
    f->outb = vcm_d(m, "weights/fsq_layer.out_proj.bias", &t);
    if (!f->outb) return -1;
    f->toutb = t->type;
    f->bi = malloc(512 * sizeof(float));
    f->bo = malloc((size_t)VC_H * sizeof(float));
    if (!f->bi || !f->bo)
        return -1;
    deq_row(f->tinb, f->inb, f->bi, 512);
    deq_row(f->toutb, f->outb, f->bo, VC_H);
    return 0;
}

static void fsq_free(FSQW *f)
{
    free(f->bi);
    free(f->bo);
}

static int fsq_apply(const FSQW *f, const float *in, float *out)
{
    float lat[512];
    lin(f->inw, f->tinw, f->bi, 512, VC_H, in, lat);
    for (int i = 0; i < 512; i++) {
        float v = tanhf(lat[i]);
        lat[i] = roundf(v * 9.0f) / 9.0f;
    }
    lin(f->outw, f->toutw, f->bo, VC_H, 512, lat, out);
    return 0;
}

/* ---------------- DiT + CFM ---------------- */
typedef struct {
    const uint8_t *inw, *inb, *cw, *cb, *ow, *ob;
    const uint8_t *t1w, *t1b, *t2w, *t2b;
    const uint8_t *d1w, *d1b, *d2w, *d2b;
    uint32_t tinw, tinb, tcw, tcb, tow, tob, tt1w, tt1b, tt2w, tt2b;
    uint32_t td1w, td1b, td2w, td2b;
    float *b_in, *b_c, *b_o, *b_t1, *b_t2, *b_d1, *b_d2;
} DITW;

static int dit_load(VCM *m, DITW *d)
{
    GgufTensor *t;
    memset(d, 0, sizeof *d);
    #define LW(f, ty, n) do { \
        d->f = vcm_d(m, "weights/feat_decoder.estimator." n ".weight", &t); \
        if (!d->f) { return -1; } \
        d->ty = t->type; \
    } while (0)
    #define LB(f, ty, n) do { \
        d->f = vcm_d(m, "weights/feat_decoder.estimator." n ".bias", &t); \
        if (!d->f) { return -1; } \
        d->ty = t->type; \
    } while (0)
    LW(inw, tinw, "in_proj");
    LB(inb, tinb, "in_proj");
    LW(cw, tcw, "cond_proj");
    LB(cb, tcb, "cond_proj");
    LW(ow, tow, "out_proj");
    LB(ob, tob, "out_proj");
    LW(t1w, tt1w, "time_mlp.linear_1");
    LB(t1b, tt1b, "time_mlp.linear_1");
    LW(t2w, tt2w, "time_mlp.linear_2");
    LB(t2b, tt2b, "time_mlp.linear_2");
    LW(d1w, td1w, "delta_time_mlp.linear_1");
    LB(d1b, td1b, "delta_time_mlp.linear_1");
    LW(d2w, td2w, "delta_time_mlp.linear_2");
    LB(d2b, td2b, "delta_time_mlp.linear_2");
    #undef LW
    #undef LB

    d->b_in = malloc((size_t)VC_DH * sizeof(float));
    d->b_c  = malloc((size_t)VC_DH * sizeof(float));
    d->b_o  = malloc(VC_FEAT * sizeof(float));
    d->b_t1 = malloc((size_t)VC_DH * sizeof(float));
    d->b_t2 = malloc((size_t)VC_DH * sizeof(float));
    d->b_d1 = malloc((size_t)VC_DH * sizeof(float));
    d->b_d2 = malloc((size_t)VC_DH * sizeof(float));
    if (!d->b_in || !d->b_c || !d->b_o || !d->b_t1 || !d->b_t2 || !d->b_d1 ||
        !d->b_d2)
        return -1;
    deq_row(d->tinb, d->inb, d->b_in, VC_DH);
    deq_row(d->tcb, d->cb, d->b_c, VC_DH);
    deq_row(d->tob, d->ob, d->b_o, VC_FEAT);
    deq_row(d->tt1b, d->t1b, d->b_t1, VC_DH);
    deq_row(d->tt2b, d->t2b, d->b_t2, VC_DH);
    deq_row(d->td1b, d->d1b, d->b_d1, VC_DH);
    deq_row(d->td2b, d->d2b, d->b_d2, VC_DH);
    return 0;
}

static void dit_free(DITW *d)
{
    free(d->b_in); free(d->b_c); free(d->b_o);
    free(d->b_t1); free(d->b_t2); free(d->b_d1); free(d->b_d2);
}

static void sinus_emb(float t, int dim, float *out)
{
    int half = dim / 2;
    float base = logf(10000.0f) / (float)(half - 1);
    for (int i = 0; i < half; i++) {
        float e = 1000.0f * t * expf(-(float)i * base);
        out[i]        = sinf(e);
        out[i + half] = cosf(e);
    }
}

/* x: (P,64); mu: 2x1024; cond: (P,64); dt para o mean_mode (aqui 0) */
static int dit_forward(VCM *m, const DITW *d, const float *x6, const float *mu,
                       float t, const float *cond, float dt, float *out)
{
    const int H = VC_DH;
    const int seq = 2 + 1 + VC_PATCH + VC_PATCH;
    float *hs  = malloc((size_t)seq * H * sizeof(float));
    float *te  = malloc((size_t)H * sizeof(float));
    float *t1  = malloc((size_t)H * sizeof(float));
    float *t2  = malloc((size_t)H * sizeof(float));
    float *de  = malloc((size_t)H * sizeof(float));
    float *d1  = malloc((size_t)H * sizeof(float));
    float *d2  = malloc((size_t)H * sizeof(float));
    int rc = -1;

    if (!hs || !te || !t1 || !t2 || !de || !d1 || !d2)
        goto done;

    memcpy(hs, mu, (size_t)2 * H * sizeof(float));

    sinus_emb(t, H, te);
    lin(d->t1w, d->tt1w, d->b_t1, H, H, te, t1);
    silu_f32(t1, H);
    lin(d->t2w, d->tt2w, d->b_t2, H, H, t1, t2);

    sinus_emb(dt, H, de);
    lin(d->d1w, d->td1w, d->b_d1, H, H, de, d1);
    silu_f32(d1, H);
    lin(d->d2w, d->td2w, d->b_d2, H, H, d1, d2);

    for (int i = 0; i < H; i++)
        hs[(size_t)2 * H + i] = t2[i] + d2[i];

    for (int i = 0; i < VC_PATCH; i++)
        lin(d->cw, d->tcw, d->b_c, H, VC_FEAT, cond + (size_t)i * VC_FEAT,
            hs + (size_t)(3 + i) * H);

    for (int i = 0; i < VC_PATCH; i++)
        lin(d->inw, d->tinw, d->b_in, H, VC_FEAT, x6 + (size_t)i * VC_FEAT,
            hs + (size_t)(3 + VC_PATCH + i) * H);

    if (xf_run(m, &XC_DIT, fmt_audiocpp, NULL,
               "weights/feat_decoder.estimator.decoder.norm.weight",
               hs, seq, NULL, 0) != 0)
        goto done;

    for (int i = 0; i < VC_PATCH; i++)
        lin(d->ow, d->tow, d->b_o, VC_FEAT, H, hs + (size_t)(7 + i) * H,
            out + (size_t)i * VC_FEAT);
    rc = 0;
done:
    free(hs); free(te); free(t1); free(t2); free(de); free(d1); free(d2);
    return rc;
}

static uint32_t g_seed = 0x9e3779b9u;

static float rnd_normal(void)
{
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 17;
    g_seed ^= g_seed << 5;
    double u1 = ((double)(g_seed & 0xffffff) + 1.0) / 16777217.0;
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 17;
    g_seed ^= g_seed << 5;
    double u2 = ((double)(g_seed & 0xffffff)) / 16777216.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}

static int cfm_sample(VCM *m, const DITW *d, const float *mu, const float *cond,
                      int steps, float cfg, float *feat)
{
    const int C = VC_FEAT * VC_PATCH;
    float *x   = malloc((size_t)C * sizeof(float));
    float *pos = malloc((size_t)C * sizeof(float));
    float *neg = malloc((size_t)C * sizeof(float));
    float *mu0 = calloc((size_t)2 * VC_DH, sizeof(float));
    float *ts  = malloc((size_t)(steps + 1) * sizeof(float));
    int rc = -1;

    if (!x || !pos || !neg || !mu0 || !ts || steps < 1)
        goto done;

    for (int i = 0; i < C; i++)
        x[i] = rnd_normal();
    for (int i = 0; i < C; i++)
        pos[i] = 0.0f;

    for (int i = 0; i <= steps; i++) {
        float v = 1.0f - (float)i / (float)steps;
        ts[i] = v + (cosf((float)M_PI / 2.0f * v) - 1.0f + v);
    }

    float t = ts[0];
    float dt = ts[0] - ts[1];
    int zero_init = (int)((float)(steps + 1) * 0.04f);
    if (zero_init < 1)
        zero_init = 1;

    for (int step = 1; step <= steps; step++) {
        if (step > zero_init) {
            if (dit_forward(m, d, x, mu, t, cond, 0.0f, pos) != 0)
                goto done;
            if (dit_forward(m, d, x, mu0, t, cond, 0.0f, neg) != 0)
                goto done;
            double dot = 0.0, sq = 0.0;
            for (int i = 0; i < C; i++) {
                dot += (double)pos[i] * neg[i];
                sq  += (double)neg[i] * neg[i];
            }
            float st = (float)(dot / (sq + 1e-8));
            for (int i = 0; i < C; i++)
                pos[i] = neg[i] * st + cfg * (pos[i] - neg[i] * st);
        } else {
            for (int i = 0; i < C; i++)
                pos[i] = 0.0f;
        }
        for (int i = 0; i < C; i++)
            x[i] -= dt * pos[i];
        t -= dt;
        if (step < steps)
            dt = t - ts[step + 1];
    }

    memcpy(feat, x, (size_t)C * sizeof(float));
    rc = 0;
done:
    free(x); free(pos); free(neg); free(mu0); free(ts);
    return rc;
}

/* ---------------- decoder do audio VAE ---------------- */
typedef struct {
    VCM *m;
    char err[256];
} VAE;

static float *vae_fuse(VAE *v, const char *base, int k, int in, int out,
                       int groups, int transposed, float **bias_out)
{
    char nm[192];
    GgufTensor *tg, *tv, *tb = NULL;
    snprintf(nm, sizeof nm, "%s.weight_g", base);
    const uint8_t *g = vcm_d(v->m, nm, &tg);
    snprintf(nm, sizeof nm, "%s.weight_v", base);
    const uint8_t *vv = vcm_d(v->m, nm, &tv);
    snprintf(nm, sizeof nm, "%s.bias", base);
    const uint8_t *bb = vcm_d(v->m, nm, &tb);
    if (!g || !vv)
        return NULL;

    int per_in = in / groups;
    int ing = per_in; /* canais de entrada por grupo (stride no tensor) */
    float *w = malloc((size_t)k * in * out * sizeof(float));
    float *gv = malloc((size_t)(in > out ? in : out) * sizeof(float));
    float *vfl = malloc((size_t)k * in * out * sizeof(float));
    if (!w || !gv || !vfl) {
        free(w); free(gv); free(vfl);
        return NULL;
    }
    /* Conv1d guarda weight_g por canal de saida; ConvTranspose1d (torch
     * [in,out,k]) guarda por canal de entrada. */
    deq_row(tg->type, g, gv, (uint64_t)(transposed ? in : out));
    deq_row(tv->type, vv, vfl, (uint64_t)k * in * out);
    /*
     * Layout ggml: ne0 = kernel (indice mais rapido).
     *   Conv1d [out, in/groups, k]           -> idx = kk + ic*k + oc*k*ing
     *   ConvTranspose1d [in, out/groups, k]  -> idx = kk + oc*k + ic*k*out
     * `w` fica no mesmo layout do tensor, so' com o weight_norm aplicado.
     */
    if (transposed) {
        for (int ic = 0; ic < in; ic++) {
            double ss = 0.0;
            for (int oc = 0; oc < out; oc++)
                for (int kk = 0; kk < k; kk++) {
                    size_t idx = (size_t)kk + (size_t)oc * k + (size_t)ic * k * out;
                    ss += (double)vfl[idx] * vfl[idx];
                }
            double nrm = sqrt(ss) + 1e-9;
            for (int oc = 0; oc < out; oc++)
                for (int kk = 0; kk < k; kk++) {
                    size_t idx = (size_t)kk + (size_t)oc * k + (size_t)ic * k * out;
                    w[idx] = gv[ic] * (float)((double)vfl[idx] / nrm);
                }
        }
    } else {
        for (int oc = 0; oc < out; oc++) {
            double ss = 0.0;
            for (int ic = 0; ic < ing; ic++)
                for (int kk = 0; kk < k; kk++) {
                    size_t idx = (size_t)kk + (size_t)ic * k + (size_t)oc * k * ing;
                    ss += (double)vfl[idx] * vfl[idx];
                }
            double nrm = sqrt(ss) + 1e-9;
            for (int ic = 0; ic < ing; ic++)
                for (int kk = 0; kk < k; kk++) {
                    size_t idx = (size_t)kk + (size_t)ic * k + (size_t)oc * k * ing;
                    w[idx] = gv[oc] * (float)((double)vfl[idx] / nrm);
                }
        }
    }
    if (getenv("VC_VAE_DBG")) {
        double nw = 0.0;
        size_t nw_all = transposed ? (size_t)k * in * out : (size_t)k * ing * out;
        for (size_t i = 0; i < nw_all; i++)
            nw += (double)w[i] * w[i];
        double nv = 0.0;
        for (size_t i = 0; i < nw_all; i++)
            nv += (double)vfl[i] * vfl[i];
        fprintf(stderr, "  [fuse] %-42s k=%-2d in=%-4d out=%-4d g0=%.4f |w|=%.4f |v|=%.4f\n",
                base, k, in, out, gv[0], sqrt(nw), sqrt(nv));
    }
    free(gv);
    free(vfl);

    if (bias_out) {
        float *b = malloc((size_t)out * sizeof(float));
        if (!b) {
            free(w);
            return NULL;
        }
        if (bb)
            deq_row(tb->type, bb, b, (uint64_t)out);
        else
            memset(b, 0, (size_t)out * sizeof(float));
        *bias_out = b;
    }
    return w;
}

/* conv1d causal: x[T][in] -> y[To][out], leftpad amostras, dil, stride */
static int conv_causal(const float *w, const float *b, int k, int in, int out,
                       int groups, int dil, int stride, int leftpad, int T,
                       const float *x, int *Tout, float **yout)
{
    int per_in = in / groups, per_out = out / groups;
    int ing = per_in;
    int To = (T + leftpad - (k - 1) * dil - 1) / stride + 1;
    if (To <= 0)
        return -1;
    float *y = calloc((size_t)To * out, sizeof(float));
    if (!y)
        return -1;

    for (int oc = 0; oc < out; oc++) {
        int gidx = oc / per_out;
        for (int t = 0; t < To; t++) {
            int base = t * stride - leftpad;
            double acc = 0.0;
            for (int kk = 0; kk < k; kk++) {
                int tt = base + kk * dil;
                if (tt < 0 || tt >= T)
                    continue;
                const float *xr = x + (size_t)tt * in + gidx * per_in;
                const float *wr = w + (size_t)kk + (size_t)oc * k * ing;
                for (int ic = 0; ic < ing; ic++)
                    acc += (double)xr[ic] * (double)wr[(size_t)ic * k];
            }
            y[(size_t)t * out + oc] = (float)acc + (b ? b[oc] : 0.0f);
        }
    }
    *Tout = To;
    *yout = y;
    return 0;
}

/* conv transpose 1d (kernel 2s, stride s) + corte final causal */
static int conv_t_causal(const float *w, const float *b, int k, int in, int out,
                         int stride, int trim, int T, const float *x,
                         int *Tout, float **yout)
{
    int Tfull = (T - 1) * stride + k;
    int To = Tfull - trim;
    if (To <= 0)
        return -1;
    float *y = calloc((size_t)Tfull * out, sizeof(float));
    if (!y)
        return -1;

    for (int oc = 0; oc < out; oc++)
        for (int t = 0; t < Tfull; t++)
            y[(size_t)t * out + oc] = b ? b[oc] : 0.0f;

    for (int i = 0; i < T; i++)
        for (int kk = 0; kk < k; kk++) {
            int t = i * stride + kk;
            for (int oc = 0; oc < out; oc++) {
                double acc = 0.0;
                const float *wr = w + (size_t)kk + (size_t)oc * k;
                for (int ic = 0; ic < in; ic++)
                    acc += (double)x[(size_t)i * in + ic] * (double)wr[(size_t)ic * k * out];
                y[(size_t)t * out + oc] += (float)acc;
            }
        }

    *Tout = To;
    *yout = y;
    return 0;
}

static void snake_apply(float *x, const float *alpha, int T, int C)
{
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) {
            float a = alpha[c];
            float v = x[(size_t)t * C + c];
            float s = sinf(a * v);
            x[(size_t)t * C + c] = v + s * s / (a + 1e-9f);
        }
}

static int vae_load_alpha(VAE *v, const char *base, float *dst, int C)
{
    GgufTensor *t;
    const uint8_t *p = vcm_d(v->m, base, &t);
    if (!p)
        return -1;
    deq_row(t->type, p, dst, (uint64_t)C);
    return 0;
}

static int g_vae_dbg = 0;

static void dbg_stats(const char *tag, const float *v, size_t n)
{
    if (!g_vae_dbg)
        return;
    double ss = 0.0;
    float lo = 1e30f, hi = -1e30f;
    for (size_t i = 0; i < n; i++) {
        ss += (double)v[i] * v[i];
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    fprintf(stderr, "  [vae] %-12s n=%zu rms=%.5f min=%.4f max=%.4f\n", tag, n,
            sqrt(ss / (double)n), lo, hi);
}

static int vae_sr_cond(VAE *v, int block, float *x, int T, int C, int idx)
{
    char nm[192];
    GgufTensor *ts, *tb;
    snprintf(nm, sizeof nm, "audiovae_weights/decoder.sr_cond_model.%d.scale_embed.weight",
             block + 2);
    const uint8_t *ps = vcm_d(v->m, nm, &ts);
    snprintf(nm, sizeof nm, "audiovae_weights/decoder.sr_cond_model.%d.bias_embed.weight",
             block + 2);
    const uint8_t *pb = vcm_d(v->m, nm, &tb);
    if (!ps || !pb)
        return -1;
    /* embedding: weight [4][C] (ne0 = C) -> coluna idx */
    float *tabs = malloc((size_t)4 * C * sizeof(float));
    float *tabb = malloc((size_t)4 * C * sizeof(float));
    float *sc = malloc((size_t)C * sizeof(float));
    float *bi = malloc((size_t)C * sizeof(float));
    if (!tabs || !tabb || !sc || !bi) {
        free(tabs); free(tabb); free(sc); free(bi);
        return -1;
    }
    deq_row(ts->type, ps, tabs, (uint64_t)4 * C);
    deq_row(tb->type, pb, tabb, (uint64_t)4 * C);
    for (int c = 0; c < C; c++) {
        sc[c] = tabs[(size_t)idx * C + c];
        bi[c] = tabb[(size_t)idx * C + c];
    }
    if (getenv("VC_VAE_DBG")) {
        for (int r = 0; r < 4; r++) {
            double ss = 0.0, sb = 0.0;
            for (int c = 0; c < C; c++) {
                ss += (double)tabs[(size_t)r * C + c] * tabs[(size_t)r * C + c];
                sb += (double)tabb[(size_t)r * C + c] * tabb[(size_t)r * C + c];
            }
            fprintf(stderr, "  [sr] blk%d row%d scale_rms=%.3f bias_rms=%.3f\n", block, r,
                    sqrt(ss / C), sqrt(sb / C));
        }
    }
    free(tabs);
    free(tabb);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) {
            size_t i = (size_t)t * C + c;
            x[i] = x[i] * sc[c] + bi[c];
        }
    free(sc);
    free(bi);
    return 0;
}


static int vae_res_unit(VAE *v, const char *base, float **xp, int T, int C, int dil)
{
    char nm[256];
    float *x = *xp;
    float *res = malloc((size_t)T * C * sizeof(float));
    if (!res) {
        snprintf(v->err, sizeof v->err, "sem memoria");
        return -1;
    }
    memcpy(res, x, (size_t)T * C * sizeof(float)); /* residual real, antes do snake */
    float *a1 = malloc((size_t)C * sizeof(float));
    float *a2 = malloc((size_t)C * sizeof(float));
    float *w = NULL, *b = NULL, *y = NULL;
    int To = 0, rc = -1;

    if (!a1 || !a2)
        goto done;
    snprintf(nm, sizeof nm, "%s.block.0.alpha", base);
    if (vae_load_alpha(v, nm, a1, C) != 0)
        goto done;
    snprintf(nm, sizeof nm, "%s.block.2.alpha", base);
    if (vae_load_alpha(v, nm, a2, C) != 0)
        goto done;

    /* conv1: depthwise k7 com dilatacao */
    snprintf(nm, sizeof nm, "%s.block.1", base);
    w = vae_fuse(v, nm, 7, C, C, C, 0, &b);
    if (!w)
        goto done;
    snake_apply(x, a1, T, C);
    if (conv_causal(w, b, 7, C, C, C, dil, 1, 6 * dil, T, x, &To, &y) != 0)
        goto done;
    free(w); w = NULL;
    free(b); b = NULL;

    /* x original nao e' mais necessario: o residual esta em res */

    /* conv2: k1 denso */
    snprintf(nm, sizeof nm, "%s.block.3", base);
    w = vae_fuse(v, nm, 1, C, C, 1, 0, &b);
    if (!w)
        goto done;
    snake_apply(y, a2, To, C);
    {
        float *y2 = NULL;
        int To2 = 0;
        if (conv_causal(w, b, 1, C, C, 1, 1, 1, 0, To, y, &To2, &y2) != 0)
            goto done;
        free(y);
        y = y2;
        To = To2;
    }
    for (size_t i = 0; i < (size_t)To * C; i++)
        y[i] += res[i];
    free(res);
    *xp = y;
    y = NULL;
    rc = To;
done:
    free(a1); free(a2); free(w); free(b); free(y);
    return rc;
}

/* Decodifica os latentes (n_patch*P, 64) para WAV PCM16 48 kHz. */
int vcp_vae_decode_wav(VCM *m, const float *feats, int n_patch, const char *path,
                       char *err, size_t errlen)
{
    static const int RATES[6] = { 8, 6, 5, 2, 2, 2 };
    VAE v;
    v.m = m;
    snprintf(v.err, sizeof v.err, "?");

    g_vae_dbg = getenv("VC_VAE_DBG") != NULL;

    int T = n_patch * VC_PATCH;
    float *x = malloc((size_t)T * VC_FEAT * sizeof(float));
    if (!x) {
        snprintf(err, errlen, "sem memoria");
        return -1;
    }
    memcpy(x, feats, (size_t)T * VC_FEAT * sizeof(float));
    dbg_stats("latent", x, (size_t)T * VC_FEAT);

    int C = VC_FEAT;
    char nm[192];
    float *w = NULL, *b = NULL, *y = NULL;
    int To = 0, rc = -1;

    /* conv_in: depthwise k7 (64) + pointwise 1x1 -> 2048 */
    w = vae_fuse(&v, "audiovae_weights/decoder.model.0", 7, C, C, C, 0, &b);
    if (!w) { snprintf(err, errlen, "conv_in.0"); goto done; }
    if (conv_causal(w, b, 7, C, C, C, 1, 1, 6, T, x, &To, &y) != 0) {
        snprintf(err, errlen, "conv_in.0 conv");
        goto done;
    }
    free(w); w = NULL; free(b); b = NULL;
    free(x); x = NULL;
    C = 2048;
    w = vae_fuse(&v, "audiovae_weights/decoder.model.1", 1, 64, C, 1, 0, &b);
    if (!w) { snprintf(err, errlen, "conv_in.1"); goto done; }
    {
        float *y2 = NULL;
        int To2 = 0;
        if (conv_causal(w, b, 1, 64, C, 1, 1, 1, 0, To, y, &To2, &y2) != 0) {
            snprintf(err, errlen, "conv_in.1 conv");
            goto done;
        }
        free(y); y = y2; To = To2;
    }
    free(w); w = NULL; free(b); b = NULL;
    x = y;
    y = NULL;
    dbg_stats("conv_in", x, (size_t)To * C);

    for (int i = 0; i < 6; i++) {
        int s = RATES[i];
        int Co = C / 2;
        if (vae_sr_cond(&v, i, x, To, C, 3) != 0) {
            snprintf(err, errlen, "sr_cond %d", i);
            goto done;
        }

        float *al = malloc((size_t)C * sizeof(float));
        if (!al) { snprintf(err, errlen, "sem memoria"); goto done; }
        snprintf(nm, sizeof nm, "audiovae_weights/decoder.model.%d.block.0.alpha", 2 + i);
        if (vae_load_alpha(&v, nm, al, C) != 0) { free(al); snprintf(err, errlen, "snake"); goto done; }
        snake_apply(x, al, To, C);
        free(al);
        dbg_stats("  pre_t", x, (size_t)To * C);

        snprintf(nm, sizeof nm, "audiovae_weights/decoder.model.%d.block.1", 2 + i);
        w = vae_fuse(&v, nm, 2 * s, C, Co, 1, 1, &b);
        if (!w) { snprintf(err, errlen, "conv_t %d", i); goto done; }
        {
            int pad = (s + 1) / 2;          /* ceil(s/2) */
            int trim = pad * 2 - (s % 2);
            float *yt = NULL;
            int Tot = 0;
            if (conv_t_causal(w, b, 2 * s, C, Co, s, trim, To, x, &Tot, &yt) != 0) {
                snprintf(err, errlen, "conv_t conv %d", i);
                goto done;
            }
            free(x);
            x = yt;
            To = Tot;
        }
        free(w); w = NULL; free(b); b = NULL;
        dbg_stats("  conv_t", x, (size_t)To * Co);

        C = Co;
        for (int r = 0; r < 3; r++) {
            static const int DIL[3] = { 1, 3, 9 };
            snprintf(nm, sizeof nm, "audiovae_weights/decoder.model.%d.block.%d",
                     2 + i, 2 + r);
            int nT = vae_res_unit(&v, nm, &x, To, C, DIL[r]);
            if (nT < 0) {
                snprintf(err, errlen, "res %d.%d", i, r);
                goto done;
            }
            To = nT;
            if (g_vae_dbg) {
                char tag[32];
                snprintf(tag, sizeof tag, "  res%d", r);
                dbg_stats(tag, x, (size_t)To * C);
            }
        }
        {
            char tag[32];
            snprintf(tag, sizeof tag, "block%d", i);
            dbg_stats(tag, x, (size_t)To * C);
        }
    }

    /* snake_out + conv_out + tanh */
    {
        float *al = malloc((size_t)C * sizeof(float));
        if (!al) { snprintf(err, errlen, "sem memoria"); goto done; }
        if (vae_load_alpha(&v, "audiovae_weights/decoder.model.8.alpha", al, C) != 0) {
            free(al);
            snprintf(err, errlen, "snake_out");
            goto done;
        }
        snake_apply(x, al, To, C);
        free(al);
    }
    dbg_stats("snake_out", x, (size_t)To * C);
    w = vae_fuse(&v, "audiovae_weights/decoder.model.9", 7, C, 1, 1, 0, &b);
    if (!w) { snprintf(err, errlen, "conv_out"); goto done; }
    {
        float *y2 = NULL;
        int To2 = 0;
        if (conv_causal(w, b, 7, C, 1, 1, 1, 1, 6, To, x, &To2, &y2) != 0) {
            snprintf(err, errlen, "conv_out conv");
            goto done;
        }
        free(x);
        x = NULL;
        y = y2;
        To = To2;
    }
    free(w); w = NULL; free(b); b = NULL;
    x = y;
    y = NULL;
    dbg_stats("conv_out", x, (size_t)To);

    {
        FILE *f = fopen(path, "wb");
        if (!f) {
            snprintf(err, errlen, "nao escreveu %s", path);
            goto done;
        }
        uint32_t data_bytes = (uint32_t)To * 2;
        uint32_t file_bytes = 36 + data_bytes;
        uint16_t u16;
        uint32_t u32;
        fwrite("RIFF", 1, 4, f);
        u32 = file_bytes; fwrite(&u32, 4, 1, f);
        fwrite("WAVEfmt ", 1, 8, f);
        u32 = 16; fwrite(&u32, 4, 1, f);
        u16 = 1;  fwrite(&u16, 2, 1, f);
        u16 = 1;  fwrite(&u16, 2, 1, f);
        u32 = 48000; fwrite(&u32, 4, 1, f);
        u32 = 48000 * 2; fwrite(&u32, 4, 1, f);
        u16 = 2;  fwrite(&u16, 2, 1, f);
        u16 = 16; fwrite(&u16, 2, 1, f);
        fwrite("data", 1, 4, f);
        u32 = data_bytes; fwrite(&u32, 4, 1, f);
        double peak = 0.0;
        for (int t = 0; t < To; t++) {
            float v = tanhf(x[t]);
            if (fabs(v) > peak)
                peak = fabs(v);
            int s = (int)lrintf(v * 32767.0f);
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            int16_t pcm = (int16_t)s;
            fwrite(&pcm, 2, 1, f);
        }
        fclose(f);
        fprintf(stderr, "voxcpm: wav %d amostras (%.2fs), pico %.3f\n", To,
                (double)To / 48000.0, peak);
    }
    rc = To;

done:
    free(w); free(b); free(x); free(y);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Geracao: texto -> latentes (LM+DiT) -> WAV (VAE)                    */
/* ------------------------------------------------------------------ */
int vcp_tok_encode(const char *json_path, const char *text, int **out_ids,
                   int *out_n, char *err, size_t errlen);

static int parse_ids_csv(const char *csv, int **out, int *n)
{
    int cap = 64, k = 0;
    int *v = malloc((size_t)cap * sizeof(int));
    if (!v)
        return -1;
    const char *p = csv;
    while (*p) {
        while (*p == ' ' || *p == ',')
            p++;
        if (!*p)
            break;
        long x = strtol(p, (char **)&p, 10);
        if (k == cap) {
            cap *= 2;
            int *nv = realloc(v, (size_t)cap * sizeof(int));
            if (!nv) {
                free(v);
                return -1;
            }
            v = nv;
        }
        v[k++] = (int)x;
    }
    *out = v;
    *n = k;
    return 0;
}

int voxcpm_generate(const char *model_path, const char *tok_path, const char *text,
                    const char *ids_csv, int n_patch, const char *wavpath,
                    int steps, int stage, int verbose)
{
    VCM m;
    memset(&m, 0, sizeof m);
    m.fd = -1;

    int *ids = NULL;
    int n_ids = 0;
    float *x = NULL, *fbias = NULL, *cat = NULL, *rin = NULL;
    float *res_hidden = NULL, *lm_hidden = NULL, *lmfsq = NULL;
    float *lbias = NULL, *rbias = NULL, *ebias = NULL, *sbias = NULL;
    float *mu = NULL, *feat = NULL, *enc = NULL, *ce = NULL, *feats = NULL;
    KVC kv_lm, kv_res;
    int kv_lm_ok = 0, kv_res_ok = 0;
    FSQW fsq;
    DITW dit;
    int fsq_ok = 0, dit_ok = 0;
    int rc = 1;

    memset(&kv_lm, 0, sizeof kv_lm);
    memset(&kv_res, 0, sizeof kv_res);
    memset(&fsq, 0, sizeof fsq);
    memset(&dit, 0, sizeof dit);

    char err[256];
    if (gguf_load(&m.ix, model_path, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        return 1;
    }
    m.fd = open(model_path, O_RDONLY);
    if (m.fd < 0) {
        printf("FAIL: nao abriu %s\n", model_path);
        gguf_free(&m.ix);
        return 1;
    }
    struct stat stbuf;
    if (fstat(m.fd, &stbuf) != 0)
        goto cleanup;
    m.size = (size_t)stbuf.st_size;
    m.map = mmap(NULL, m.size, PROT_READ, MAP_PRIVATE, m.fd, 0);
    if (m.map == MAP_FAILED) {
        m.map = NULL;
        printf("FAIL: mmap\n");
        goto cleanup;
    }

    double t0 = motor_now();
    printf("{\"arch\":\"voxcpm2\",\"tensores\":%llu,\"file_mb\":%.0f",
           (unsigned long long)m.ix.n_tensors, (double)m.size / 1048576.0);

    if (stage == 5) {
        extern int vcp_vae_encode(VCM *m, const float *pcm, int n, float **out,
                                  int *out_t, char *err, size_t errlen);
        int n16 = 16000; /* 1 s a 16 kHz */
        float *pcm = malloc((size_t)n16 * sizeof(float));
        float *lat = NULL;
        int lt = 0;
        char verr[256] = "?";
        int frames = -1;
        if (pcm) {
            for (int i = 0; i < n16; i++)
                pcm[i] = 0.5f * sinf(2.0f * (float)M_PI * 440.0f * (float)i / 16000.0f);
            if (vcp_vae_encode(&m, pcm, n16, &lat, &lt, verr, sizeof verr) == 0) {
                if (getenv("VC_VAE_DBG"))
                    fprintf(stderr, "  [enc] latente %d x 64, %d amostras de audio\n", lt, lt * 640);
                frames = vcp_vae_decode_wav(&m, lat, lt / VC_PATCH, wavpath, verr,
                                            sizeof verr);
            }
        }
        /* correlacao com a senoide original (48 kHz): valida o decoder */
        if (frames > 0) {
            FILE *f = fopen(wavpath, "rb");
            if (f) {
                fseek(f, 44, SEEK_SET);
                int n = frames;
                short *pcm = malloc((size_t)n * sizeof(short));
                if (pcm && fread(pcm, 2, (size_t)n, f) == (size_t)n) {
                    double sx = 0, sy = 0, sxy = 0;
                    for (int i = 0; i < n; i++) {
                        double y = pcm[i] / 32768.0;
                        double x = sin(2.0 * M_PI * 440.0 * i / 48000.0);
                        sx += x * x; sy += y * y; sxy += x * y;
                    }
                    double corr = sxy / sqrt((sx * sy) + 1e-30);
                    double mx = 0.0, my = 0.0;
                    for (int i = 0; i < n; i++) {
                        mx += sin(2.0 * M_PI * 440.0 * i / 48000.0) / n;
                        my += pcm[i] / 32768.0 / n;
                    }
                    double cx = 0, cy = 0, cxy = 0;
                    for (int i = 0; i < n; i++) {
                        double y = pcm[i] / 32768.0 - my;
                        double x = sin(2.0 * M_PI * 440.0 * i / 48000.0) - mx;
                        cx += x * x; cy += y * y; cxy += x * y;
                    }
                    double corr0 = cxy / sqrt((cx * cy) + 1e-30);
                    fprintf(stderr, "  [rt] corr_sem_dc=%.4f  dc_out=%.6f  rms_sem_dc=%.6f\n",
                            corr0, my, sqrt(cy / n));
                    fprintf(stderr,
                            "  [rt] corr=%.4f  rms_in=0.354  rms_out=%.6f  ganho=%.1f\n",
                            corr, sqrt(sy / n), sqrt(sy / n) > 0 ? 0.354 / sqrt(sy / n) : 0.0);
                }
                free(pcm);
                fclose(f);
            }
        }
        printf(",\"stage\":\"roundtrip\",\"lat_t\":%d,\"frames\":%d,\"erro\":\"%s\"}\n",
               lt, frames, frames > 0 ? "" : verr);
        free(pcm); free(lat);
        rc = frames > 0 ? 0 : 1;
        goto cleanup;
    }

    if (stage == 4) {
        int np = n_patch > 0 ? n_patch : 1;
        float z = getenv("VC_VAE_ZERO") ? (float)atof(getenv("VC_VAE_ZERO")) : 0.5f;
        float *fz = malloc((size_t)np * VC_PATCH * VC_FEAT * sizeof(float));
        int frames = -1;
        char verr[256] = "sem memoria";
        if (fz) {
            int rnd = getenv("VC_VAE_RAND") != NULL;
            for (int i = 0; i < np * VC_PATCH * VC_FEAT; i++)
                fz[i] = rnd ? rnd_normal() * z : z;
            frames = vcp_vae_decode_wav(&m, fz, np, wavpath, verr, sizeof verr);
            free(fz);
        }
        printf(",\"stage\":\"vae\",\"latent\":%.3f,\"frames\":%d,\"vae_erro\":\"%s\"}\n",
               z, frames, frames > 0 ? "" : verr);
        rc = frames > 0 ? 0 : 1;
        goto cleanup;
    }

    if (ids_csv && ids_csv[0]) {
        if (parse_ids_csv(ids_csv, &ids, &n_ids) != 0)
            goto cleanup;
    } else {
        if (vcp_tok_encode(tok_path, text ? text : "Ola, mundo.", &ids, &n_ids, err,
                           sizeof err) != 0) {
            printf(",\"erro\":\"tokenizador: %s\"}\n", err);
            goto cleanup;
        }
    }
    if (n_ids <= 0) {
        printf(",\"erro\":\"sem tokens\"}\n");
        goto cleanup;
    }

    int L = n_ids + 1; /* + audio_start */
    if (L > VC_KVCAP - 8) {
        L = VC_KVCAP - 8;
        n_ids = L - 1;
    }
    printf(",\"n_text\":%d,\"ids\":[", n_ids);
    for (int i = 0; i < n_ids; i++)
        printf("%s%d", i ? "," : "", ids[i]);
    printf("]");

    GgufTensor *te;
    const uint8_t *emb = vcm_d(&m, "weights/base_lm.embed_tokens.weight", &te);
    if (!emb)
        goto cleanup;

    x = malloc((size_t)L * VC_H * sizeof(float));
    if (!x)
        goto cleanup;
    for (int i = 0; i < L - 1; i++)
        embed_row_f32(te->type, emb, VC_H, (uint64_t)ids[i], x + (size_t)i * VC_H);
    embed_row_f32(te->type, emb, VC_H, (uint64_t)VC_AUDIO_START,
                  x + (size_t)(L - 1) * VC_H);

    if (kvc_init(&kv_lm, VC_NL, VC_KVCAP, VC_KD) != 0)
        goto cleanup;
    kv_lm_ok = 1;
    if (kvc_init(&kv_res, VC_RL, VC_KVCAP, VC_KD) != 0)
        goto cleanup;
    kv_res_ok = 1;

    /* prefill do base_lm */
    if (xf_run(&m, &XC_LM, fmt_prefixed, (void *)"weights/base_lm",
               "weights/base_lm.norm.weight", x, L, &kv_lm, 0) != 0)
        goto cleanup;
    double t_lm = motor_now();
    printf(",\"lm_ms\":%.0f", (t_lm - t0) * 1000.0);

    /* residual_lm: fusion_concat_proj(cat(h, 0)) */
    GgufTensor *fw, *fb;
    const uint8_t *p_fw = vcm_d(&m, "weights/fusion_concat_proj.weight", &fw);
    const uint8_t *p_fb = vcm_d(&m, "weights/fusion_concat_proj.bias", &fb);
    if (!p_fw || !p_fb)
        goto cleanup;

    fbias = malloc((size_t)VC_H * sizeof(float));
    cat   = malloc((size_t)2 * VC_H * sizeof(float));
    rin   = malloc((size_t)L * VC_H * sizeof(float));
    if (!fbias || !cat || !rin)
        goto cleanup;
    deq_row(fb->type, p_fb, fbias, VC_H);
    memset(cat + VC_H, 0, (size_t)VC_H * sizeof(float));
    for (int i = 0; i < L; i++) {
        memcpy(cat, x + (size_t)i * VC_H, (size_t)VC_H * sizeof(float));
        lin(p_fw, fw->type, fbias, VC_H, 2 * VC_H, cat, rin + (size_t)i * VC_H);
    }
    lm_hidden  = malloc((size_t)VC_H * sizeof(float));
    res_hidden = malloc((size_t)VC_H * sizeof(float));
    if (!lm_hidden || !res_hidden)
        goto cleanup;
    memcpy(lm_hidden, x + (size_t)(L - 1) * VC_H, (size_t)VC_H * sizeof(float));

    if (xf_run(&m, &XC_RES, fmt_prefixed, (void *)"weights/residual_lm",
               "weights/residual_lm.norm.weight", rin, L, &kv_res, 0) != 0)
        goto cleanup;
    memcpy(res_hidden, rin + (size_t)(L - 1) * VC_H, (size_t)VC_H * sizeof(float));
    printf(",\"res_ms\":%.0f", (motor_now() - t_lm) * 1000.0);

    if (stage <= 1) {
        double ss = 0.0, mx = 0.0;
        for (int i = 0; i < VC_H; i++) {
            ss += (double)lm_hidden[i] * lm_hidden[i];
            if (fabs(lm_hidden[i]) > mx)
                mx = fabs(lm_hidden[i]);
        }
        printf(",\"hidden_rms\":%.4f,\"hidden_max\":%.3f}\n", sqrt(ss / VC_H), mx);
        rc = 0;
        goto cleanup;
    }

    if (fsq_load(&m, &fsq) != 0)
        goto cleanup;
    fsq_ok = 1;
    if (dit_load(&m, &dit) != 0)
        goto cleanup;
    dit_ok = 1;

    GgufTensor *lw, *lb, *rw, *rb, *ew, *eb, *sw, *sb, *hw;
    const uint8_t *p_lw = vcm_d(&m, "weights/lm_to_dit_proj.weight", &lw);
    const uint8_t *p_lb = vcm_d(&m, "weights/lm_to_dit_proj.bias", &lb);
    const uint8_t *p_rw = vcm_d(&m, "weights/res_to_dit_proj.weight", &rw);
    const uint8_t *p_rb = vcm_d(&m, "weights/res_to_dit_proj.bias", &rb);
    const uint8_t *p_ew = vcm_d(&m, "weights/enc_to_lm_proj.weight", &ew);
    const uint8_t *p_eb = vcm_d(&m, "weights/enc_to_lm_proj.bias", &eb);
    const uint8_t *p_sw = vcm_d(&m, "weights/stop_proj.weight", &sw);
    const uint8_t *p_sb = vcm_d(&m, "weights/stop_proj.bias", &sb);
    const uint8_t *p_hw = vcm_d(&m, "weights/stop_head.weight", &hw);
    if (!p_lw || !p_rb || !p_rw || !p_ew || !p_eb || !p_sw || !p_sb || !p_hw || !p_lb)
        goto cleanup;

    lbias = malloc((size_t)VC_DH * sizeof(float));
    rbias = malloc((size_t)VC_DH * sizeof(float));
    ebias = malloc((size_t)VC_H * sizeof(float));
    sbias = malloc((size_t)VC_H * sizeof(float));
    mu    = malloc((size_t)2 * VC_DH * sizeof(float));
    lmfsq = malloc((size_t)VC_H * sizeof(float));
    feat  = malloc((size_t)VC_PATCH * VC_FEAT * sizeof(float));
    enc   = malloc((size_t)VC_DH * sizeof(float));
    ce    = malloc((size_t)VC_H * sizeof(float));
    if (!lbias || !rbias || !ebias || !sbias || !mu || !lmfsq || !feat || !enc || !ce)
        goto cleanup;
    deq_row(lb->type, p_lb, lbias, VC_DH);
    deq_row(rb->type, p_rb, rbias, VC_DH);
    deq_row(eb->type, p_eb, ebias, VC_H);
    deq_row(sb->type, p_sb, sbias, VC_H);

    int max_patch = VC_KVCAP - L - 2;
    if (max_patch < 1)
        max_patch = 1;
    int total_patch = n_patch > max_patch ? max_patch : n_patch;
    if (total_patch < 1)
        total_patch = 1;
    feats = calloc((size_t)total_patch * VC_PATCH * VC_FEAT, sizeof(float));
    if (!feats)
        goto cleanup;

    float cond0[VC_PATCH * VC_FEAT];
    memset(cond0, 0, sizeof cond0);

    int gen = 0;
    for (int i = 0; i < total_patch; i++) {
        double ts0 = motor_now();

        if (fsq_apply(&fsq, lm_hidden, lmfsq) != 0)
            break;
        lin(p_lw, lw->type, lbias, VC_DH, VC_H, lmfsq, mu);
        lin(p_rw, rw->type, rbias, VC_DH, VC_H, res_hidden, mu + VC_DH);

        if (cfm_sample(&m, &dit, mu, cond0, steps, 2.0f, feat) != 0)
            break;
        memcpy(feats + (size_t)gen * VC_PATCH * VC_FEAT, feat,
               (size_t)VC_PATCH * VC_FEAT * sizeof(float));

        float stop[2] = { 0.0f, 0.0f };
        {
            float sp[VC_H];
            lin(p_sw, sw->type, sbias, VC_H, VC_H, lm_hidden, sp);
            silu_f32(sp, VC_H);
            matvec(hw->type, p_hw, 2, VC_H, sp, stop);
        }
        gen++;

        if (locenc(&m, feat, enc) != 0)
            break;
        lin(p_ew, ew->type, ebias, VC_H, VC_DH, enc, ce);

        if (verbose) {
            double f0 = 0.0;
            for (int k = 0; k < VC_PATCH * VC_FEAT; k++)
                f0 += (double)feat[k] * feat[k];
            fprintf(stderr, "patch %02d stop=[%.2f %.2f] feat_rms=%.3f %.0f ms\n", i,
                    stop[0], stop[1], sqrt(f0 / (VC_PATCH * VC_FEAT)),
                    (motor_now() - ts0) * 1000.0);
        }

        if (i >= 2 && stop[1] > stop[0])
            break;

        int pos = L + i;
        memcpy(x, ce, (size_t)VC_H * sizeof(float));
        if (xf_run(&m, &XC_LM, fmt_prefixed, (void *)"weights/base_lm",
                   "weights/base_lm.norm.weight", x, 1, &kv_lm, pos) != 0)
            break;
        if (fsq_apply(&fsq, x, lmfsq) != 0)
            break;
        memcpy(lm_hidden, lmfsq, (size_t)VC_H * sizeof(float));

        memcpy(cat, lm_hidden, (size_t)VC_H * sizeof(float));
        memcpy(cat + VC_H, ce, (size_t)VC_H * sizeof(float));
        lin(p_fw, fw->type, fbias, VC_H, 2 * VC_H, cat, rin);
        if (xf_run(&m, &XC_RES, fmt_prefixed, (void *)"weights/residual_lm",
                   "weights/residual_lm.norm.weight", rin, 1, &kv_res, pos) != 0)
            break;
        memcpy(res_hidden, rin, (size_t)VC_H * sizeof(float));
    }

    printf(",\"patches\":%d,\"gen_ms\":%.0f", gen, (motor_now() - t_lm) * 1000.0);

    if (gen > 0 && wavpath && wavpath[0]) {
        double ta = motor_now();
        char verr[256];
        int frames = vcp_vae_decode_wav(&m, feats, gen, wavpath, verr, sizeof verr);
        if (frames > 0)
            printf(",\"wav\":\"%s\",\"frames\":%d,\"seg\":%.2f,\"vae_ms\":%.0f", wavpath,
                   frames, (double)frames / 48000.0, (motor_now() - ta) * 1000.0);
        else
            printf(",\"vae_erro\":\"%s\"", verr);
    }
    printf("}\n");
    rc = 0;

cleanup:
    free(ids);
    free(x); free(fbias); free(cat); free(rin);
    free(res_hidden); free(lm_hidden); free(lmfsq);
    free(lbias); free(rbias); free(ebias); free(sbias);
    free(mu); free(feat); free(enc); free(ce); free(feats);
    if (kv_lm_ok) kvc_free(&kv_lm);
    if (kv_res_ok) kvc_free(&kv_res);
    if (fsq_ok) fsq_free(&fsq);
    if (dit_ok) dit_free(&dit);
    if (m.map)
        munmap((void *)m.map, m.size);
    if (m.fd >= 0)
        close(m.fd);
    gguf_free(&m.ix);
    return rc;
}

/* ---------------- encoder do audio VAE (para medir a escala) ---------------- */
int vcp_vae_encode(VCM *m, const float *pcm16k, int n16, float **out, int *out_t,
                   char *err, size_t errlen);

int vcp_vae_encode(VCM *m, const float *pcm16k, int n16, float **out, int *out_t,
                   char *err, size_t errlen)
{
    static const int ERATES[4] = { 2, 5, 8, 8 };
    VAE v;
    v.m = m;
    g_vae_dbg = getenv("VC_VAE_DBG") != NULL;

    float *x = malloc((size_t)n16 * sizeof(float));
    if (!x) { snprintf(err, errlen, "sem memoria"); return -1; }
    memcpy(x, pcm16k, (size_t)n16 * sizeof(float));

    int C = 1, To = n16;
    float *w = NULL, *b = NULL, *y = NULL;
    char nm[256];
    int rc = -1, T = n16;

    /* conv_in: 1 -> 128 depthwise k7 */
    w = vae_fuse(&v, "audiovae_weights/encoder.block.0", 7, 1, 128, 1, 0, &b);
    if (!w) { snprintf(err, errlen, "enc conv_in"); goto done; }
    if (conv_causal(w, b, 7, 1, 128, 1, 1, 1, 6, To, x, &T, &y) != 0) {
        snprintf(err, errlen, "enc conv_in conv");
        goto done;
    }
    free(w); w = NULL; free(b); b = NULL;
    free(x); x = y; y = NULL; To = T; C = 128;
    dbg_stats("enc_in", x, (size_t)To * C);

    for (int i = 0; i < 4; i++) {
        int s = ERATES[i];
        int Co = C * 2;
        int pad = (s + 1) / 2;
        float *al = malloc((size_t)C * sizeof(float));
        if (!al) { snprintf(err, errlen, "sem memoria"); goto done; }
        for (int r = 0; r < 3; r++) {
            static const int DIL[3] = { 1, 3, 9 };
            snprintf(nm, sizeof nm, "audiovae_weights/encoder.block.%d.block.%d", i + 1, r);
            int nT = vae_res_unit(&v, nm, &x, To, C, DIL[r]);
            if (nT < 0) { free(al); snprintf(err, errlen, "enc res %d.%d", i, r); goto done; }
            To = nT;
        }
        snprintf(nm, sizeof nm, "audiovae_weights/encoder.block.%d.block.3.alpha", i + 1);
        if (vae_load_alpha(&v, nm, al, C) != 0) { free(al); snprintf(err, errlen, "enc snake"); goto done; }
        snake_apply(x, al, To, C);
        free(al);

        snprintf(nm, sizeof nm, "audiovae_weights/encoder.block.%d.block.4", i + 1);
        w = vae_fuse(&v, nm, 2 * s, C, Co, 1, 0, &b);
        if (!w) { snprintf(err, errlen, "enc conv %d", i); goto done; }
        {
            float *y2 = NULL;
            int T2 = 0;
            if (conv_causal(w, b, 2 * s, C, Co, 1, 1, s, 2 * pad, To, x, &T2, &y2) != 0) {
                snprintf(err, errlen, "enc conv step %d", i);
                goto done;
            }
            free(x); x = y2; To = T2;
        }
        free(w); w = NULL; free(b); b = NULL;
        C = Co;
        dbg_stats("enc_blk", x, (size_t)To * C);
    }

    /* fc_mu: 2048 -> 64, k3 */
    w = vae_fuse(&v, "audiovae_weights/encoder.fc_mu", 3, C, 64, 1, 0, &b);
    if (!w) { snprintf(err, errlen, "enc fc_mu"); goto done; }
    {
        float *y2 = NULL;
        int T2 = 0;
        if (conv_causal(w, b, 3, C, 64, 1, 1, 1, 2, To, x, &T2, &y2) != 0) {
            snprintf(err, errlen, "enc fc_mu conv");
            goto done;
        }
        free(x); x = y2; To = T2; C = 64;
    }
    dbg_stats("enc_mu", x, (size_t)To * C);
    *out = x;
    *out_t = To;
    x = NULL;
    rc = 0;
done:
    free(w); free(b); free(x); free(y);
    return rc;
}
