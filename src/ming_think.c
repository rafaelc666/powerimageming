/* ming_think.c — THINKER do Text Encoder V2 (BailingMoeV2, 20 camadas).
   F2c do PLANO-V2-TE.md — spec em PLANO-V2-TE.md §F2c.
   Referência 1:1: ComfyUI/comfy/text_encoders/ming_image.py (BailingMoeV2 +
   BailingAttention + BailingGate + BailingSparseMoe + BailingDecoderLayer).
   Régua: tools/ming_te_trace.py → dumps mtk-*.bin (torch f32) comparados
   elemento a elemento contra os nossos mtc-*.bin via tools/compara-mt.py.

   Geometria: hidden 2048 · 16Q/4KV×128 · rope parcial 64/128 θ=600k · eps 1e-6
   L0 denso (5120) · L1-19 MoE (256 experts × 512, top-8, grupos 8×32 top-4,
   sigmoid+bias noaux, pesos ×2.5, shared experts) · captures ANTES de L5/L12.
   M-RoPE: 32 freqs = t (default), 12 de h (even<24), 12 de w (odd<24);
   bloco query = 1 posição temporal (t=start), w = start + arange(256) - 127.
   Peso: mmap safetensors (bf16/f32 por tensor) → f32 on the fly, zero cópia.
*/
#include "motor.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/stat.h>

#define TK_HID    2048
#define TK_NH     16      /* heads de query */
#define TK_NKV    4       /* heads de key/value (GQA 4:1) */
#define TK_HD     128     /* head_dim */
#define TK_QKV    3072    /* (16+4+4)*128 */
#define TK_ROPE   64      /* dims rotacionados por cabeça */
#define TK_THETA  600000.0f
#define TK_EPS    1e-6f
#define TK_LAYERS 20
#define TK_EXP    256
#define TK_TOPK   8
#define TK_NGROUP 8
#define TK_TOPGRP 4
#define TK_RS     2.5f    /* routed_scaling_factor */
#define TK_INTER  5120    /* MLP denso L0 */
#define TK_IMOE   512     /* intermediate MoE (gate_up 1024 = gate 512 + up 512) */
#define TK_NQUERY 256     /* query_tokens inseridos no <imagePatch> */
#define TK_PATCH  157157u /* id do token <imagePatch> */

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

static void *tk_malloc(size_t n, const char *what){
    void *p = malloc(n);
    if (!p) { printf("[TkN] ERR malloc %s (%zu bytes)\n", what, n); exit(1); }
    return p;
}

static float tk_w32(const uint8_t *p, uint32_t dtype, size_t i){
    if (dtype == SAF_F32) return *(const float *)(p + i * 4);
    return saf_bf16_to_f32(*(const uint16_t *)(p + i * 2));
}

static size_t tk_esz(uint32_t dtype){ return dtype == SAF_F32 ? 4 : 2; }

/* out[m][n] = a[m][k] · W[n][k]^T — W raw do mmap (bf16/f32), f32 no compute */
static void tk_mm(float *out, const float *a, const uint8_t *w, uint32_t wdt,
                  int m, int k, int n){
    size_t es = tk_esz(wdt);
    for (int mm = 0; mm < m; mm++){
        const float *ar = a + (size_t)mm * k;
        float *orow = out + (size_t)mm * n;
        for (int nn = 0; nn < n; nn++){
            const uint8_t *wr = w + (size_t)nn * k * es;
            float acc = 0.f;
            if (wdt == SAF_F32){
                const float *wf = (const float *)wr;
                for (int kk = 0; kk < k; kk++) acc += wf[kk] * ar[kk];
            } else {
                const uint16_t *wb = (const uint16_t *)wr;
                for (int kk = 0; kk < k; kk++)
                    acc += saf_bf16_to_f32(wb[kk]) * ar[kk];
            }
            orow[nn] = acc;
        }
    }
}

/* RMSNorm f32: x · rsqrt(mean(x²)+eps) · w (w raw bf16/f32) */
static void tk_rms(float *o, const float *x, const uint8_t *w, uint32_t wdt,
                   int n, float eps){
    float s = 0.f;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    float r = 1.f / sqrtf(s / n + eps);
    if (wdt == SAF_F32){
        const float *wf = (const float *)w;
        for (int i = 0; i < n; i++) o[i] = x[i] * r * wf[i];
    } else {
        const uint16_t *wb = (const uint16_t *)w;
        for (int i = 0; i < n; i++) o[i] = x[i] * r * saf_bf16_to_f32(wb[i]);
    }
}

/* RMSNorm LINHA A LINHA (rows × n) — o rms_norm do torch é por token,
   nunca sobre o tensor inteiro (bug clássico: passar rows*n como n) */
static void tk_rms_rows(float *o, const float *x, const uint8_t *w, uint32_t wdt,
                        int rows, int n, float eps){
    for (int r = 0; r < rows; r++)
        tk_rms(o + (size_t)r * n, x + (size_t)r * n, w, wdt, n, eps);
}

static void tk_dump(const char *name, const float *x, size_t n){
    char p[256]; snprintf(p, sizeof p, "/tmp/mtc-%s.bin", name);
    FILE *f = fopen(p, "wb");
    if (f) { fwrite(x, 4, n, f); fclose(f); }
}

/* tensor "prefixo+sufixo" (ex.: "thinker.layers.3." + "attention.dense.weight") */
static SafTensor *tk_t(SafIndex *ix, const char *pre, const char *suf){
    char fn[160];
    snprintf(fn, sizeof fn, "%s%s", pre, suf);
    return saf_find(ix, fn);
}

static float tk_sig(float x){ return 1.f / (1.f + expf(-x)); }
static float tk_silu(float x){ return x * tk_sig(x); }

/* ------------------------------------------------------------------ */
/* M-RoPE — BailingMoeV2.freqs_cis com blocks=[(start,1,256)]          */
/* ------------------------------------------------------------------ */

/* cs/sn: [seq][32] — freqs índices 0-31 (o cos espelha para 32-63 na rotação) */
static void tk_freqs(float *cs, float *sn, int seq, int start){
    float inv[TK_ROPE / 2];
    for (int j = 0; j < TK_ROPE / 2; j++)
        inv[j] = 1.f / powf(TK_THETA, (2.f * j) / (float)TK_ROPE);
    for (int pos = 0; pos < seq; pos++){
        float t = (float)pos;
        if (pos >= start + TK_NQUERY) t -= (float)(TK_NQUERY - 1); /* tail: 1 pos temporal atrás */
        float h = t, w = t;   /* ref: h/w = clone do t DEPOIS do shift do bloco */
        if (pos >= start && pos < start + TK_NQUERY){
            t = (float)start;
            h = (float)start;                                  /* gh=1 */
            w = (float)start + (float)(pos - start) - 127.f;   /* arange(256)-127 */
        }
        float fr[TK_ROPE / 2];
        for (int j = 0; j < TK_ROPE / 2; j++) fr[j] = t * inv[j];
        for (int j = 0; j < 12; j++){                /* even<24 → h, odd<24 → w */
            fr[2 * j]     = h * inv[2 * j];
            fr[2 * j + 1] = w * inv[2 * j + 1];
        }
        for (int j = 0; j < TK_ROPE / 2; j++){
            cs[(size_t)pos * 32 + j] = cosf(fr[j]);
            sn[(size_t)pos * 32 + j] = sinf(fr[j]);
        }
    }
}

/* rope parcial nos 64 primeiros dims de cada cabeça (split-half NeoX):
   out1 = x1·cos − x2·sin ; out2 = x2·cos + x1·sin ; dims ≥ 64 passam */
static void tk_rope(float *x, const float *cs, const float *sn, int pos,
                    int nhead){
    const float *c = cs + (size_t)pos * 32, *s = sn + (size_t)pos * 32;
    for (int hh = 0; hh < nhead; hh++){
        float *d = x + (size_t)hh * TK_HD;
        for (int j = 0; j < 32; j++){
            float a = d[j], b = d[j + 32];
            d[j]      = a * c[j] - b * s[j];
            d[j + 32] = b * c[j] + a * s[j];
        }
    }
}

/* ------------------------------------------------------------------ */
/* atenção GQA causal — BailingAttention                               */
/* ------------------------------------------------------------------ */

/* qkv já é [seq][3072] (fatias por cabeça: q 0-15, k 16-19, v 20-23).
   1) q_norm/k_norm RMS por cabeça sobre 128 dims (ANTES do rope, como na ref)
   2) rope parcial nos 64 dims
   3) GQA: q head j ↔ kv head j/4 ; causal ; softmax ; out = Σ a·v
   Escreve out [seq][16*128] (cabeças concatenadas, dense vem depois). */
static void tk_attn(float *out, float *qkv, float *sc_buf, int seq,
                    const float *cs, const float *sn,
                    const uint8_t *qn_w, const uint8_t *kn_w, uint32_t ndt){
    const float scale = 1.f / sqrtf((float)TK_HD);
    for (int pos = 0; pos < seq; pos++){
        float *row = qkv + (size_t)pos * TK_QKV;
        for (int hh = 0; hh < TK_NH; hh++)
            tk_rms(row + (size_t)hh * TK_HD, row + (size_t)hh * TK_HD,
                   qn_w, ndt, TK_HD, TK_EPS);
        for (int hh = 0; hh < TK_NKV; hh++)
            tk_rms(row + (size_t)(TK_NH + hh) * TK_HD, row + (size_t)(TK_NH + hh) * TK_HD,
                   kn_w, ndt, TK_HD, TK_EPS);
        tk_rope(row, cs, sn, pos, TK_NH);
        tk_rope(row + TK_NH * TK_HD, cs, sn, pos, TK_NKV);
    }
    for (int j = 0; j < TK_NH; j++){
        size_t koff = (size_t)TK_NH * TK_HD + (size_t)(j / 4) * TK_HD;
        size_t voff = (size_t)(TK_NH + TK_NKV) * TK_HD + (size_t)(j / 4) * TK_HD;
        for (int sp = 0; sp < seq; sp++){
            const float *qrow = qkv + (size_t)sp * TK_QKV + (size_t)j * TK_HD;
            float mx = -1e30f;
            for (int tp = 0; tp <= sp; tp++){
                const float *krow = qkv + (size_t)tp * TK_QKV + koff;
                float s = 0.f;
                for (int d = 0; d < TK_HD; d++) s += qrow[d] * krow[d];
                s *= scale;
                sc_buf[tp] = s;
                if (s > mx) mx = s;
            }
            float den = 0.f;
            for (int tp = 0; tp <= sp; tp++){
                sc_buf[tp] = expf(sc_buf[tp] - mx);
                den += sc_buf[tp];
            }
            float inv = 1.f / den;
            float *o = out + (size_t)sp * TK_HID + (size_t)j * TK_HD;
            memset(o, 0, TK_HD * sizeof(float));
            for (int tp = 0; tp <= sp; tp++){
                float a = sc_buf[tp] * inv;
                const float *vrow = qkv + (size_t)tp * TK_QKV + voff;
                for (int d = 0; d < TK_HD; d++) o[d] += a * vrow[d];
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* MLP denso genérico (hidden variável: thinker 2048, connector 1536)  */
/* ------------------------------------------------------------------ */

static void tk_dense_mlp_h(float *out, const float *hh, const uint8_t *gw,
                           const uint8_t *uw, const uint8_t *dw, uint32_t dt,
                           int seq, int inter, int hid){
    float *g = tk_malloc((size_t)inter * sizeof(float), "mlp g");
    float *u = tk_malloc((size_t)inter * sizeof(float), "mlp u");
    for (int pos = 0; pos < seq; pos++){
        const float *xr = hh + (size_t)pos * hid;
        tk_mm(g, xr, gw, dt, 1, hid, inter);
        tk_mm(u, xr, uw, dt, 1, hid, inter);
        for (int i = 0; i < inter; i++) g[i] = tk_silu(g[i]) * u[i];
        tk_mm(out + (size_t)pos * hid, g, dw, dt, 1, inter, hid);
    }
    free(g); free(u);
}

/* ------------------------------------------------------------------ */
/* MoE L1-19 — BailingGate (sigmoid+bias, grupos 8×32) + experts + shared */
/* ------------------------------------------------------------------ */

/* top-k por selection (ordem irrelevante: torch.topk(..., sorted=False)) */
static void tk_topk(const float *v, int n, int k, int *idx){
    for (int i = 0; i < k; i++){
        int best = -1; float bv = -1e30f;
        for (int j = 0; j < n; j++){
            int usado = 0;
            for (int u = 0; u < i; u++) if (idx[u] == j) { usado = 1; break; }
            if (!usado && v[j] > bv) { bv = v[j]; best = j; }
        }
        idx[i] = best;
    }
}

/* out [seq][2048] = routed experts + shared experts.
   gu [256][1024][2048], dn [256][2048][512] (raw mmap, bf16/f32). */
static void tk_moe(float *out, const float *hh, int seq,
                   const uint8_t *g_w, uint32_t gdt,
                   const uint8_t *bias_w, uint32_t bdt,
                   const uint8_t *gu, const uint8_t *dn, uint32_t ed,
                   const uint8_t *sh_g, const uint8_t *sh_u, const uint8_t *sh_dn,
                   uint32_t sdt){
    float *score = tk_malloc(TK_EXP * sizeof(float), "moe score");
    float *rout  = tk_malloc(TK_EXP * sizeof(float), "moe routing");
    float *maskd = tk_malloc(TK_EXP * sizeof(float), "moe masked");
    float *gh = tk_malloc(TK_IMOE * sizeof(float), "moe gh");
    float *uh = tk_malloc(TK_IMOE * sizeof(float), "moe uh");
    float *eh = tk_malloc(TK_IMOE * sizeof(float), "moe eh");
    float *eo = tk_malloc(TK_HID * sizeof(float), "moe eo");
    int gsel[TK_TOPGRP], sel[TK_TOPK];
    float wsel[TK_TOPK];
    const size_t esz = tk_esz(ed);
    const size_t gu_es = (size_t)(2 * TK_IMOE) * TK_HID * esz;
    const size_t dn_es = (size_t)TK_HID * TK_IMOE * esz;

    for (int pos = 0; pos < seq; pos++){
        const float *xr = hh + (size_t)pos * TK_HID;
        tk_mm(score, xr, g_w, gdt, 1, TK_HID, TK_EXP);
        /* noaux: peso = sigmoid SEM bias; bias entra SÓ na seleção (routing) */
        for (int e = 0; e < TK_EXP; e++) score[e] = tk_sig(score[e]);
        for (int e = 0; e < TK_EXP; e++)
            rout[e] = score[e] + tk_w32(bias_w, bdt, e);
        /* grupos 8×32: top2 por grupo (soma) → top-4 grupos → top-8 experts */
        float gsc[TK_NGROUP];
        for (int g = 0; g < TK_NGROUP; g++){
            float t1 = -1e30f, t2 = -1e30f;
            for (int j = 0; j < 32; j++){
                float v = rout[g * 32 + j];
                if (v > t1) { t2 = t1; t1 = v; }
                else if (v > t2) t2 = v;
            }
            gsc[g] = t1 + t2;
        }
        tk_topk(gsc, TK_NGROUP, TK_TOPGRP, gsel);
        for (int e = 0; e < TK_EXP; e++) maskd[e] = -1e30f;
        for (int g = 0; g < TK_TOPGRP; g++)
            for (int j = 0; j < 32; j++)
                maskd[gsel[g] * 32 + j] = rout[gsel[g] * 32 + j];
        tk_topk(maskd, TK_EXP, TK_TOPK, sel);
        float wsum = 0.f;
        for (int t = 0; t < TK_TOPK; t++){ wsel[t] = score[sel[t]]; wsum += wsel[t]; }
        float norm = 1.f / (wsum + 1e-20f);
        for (int t = 0; t < TK_TOPK; t++) wsel[t] = wsel[t] * norm * TK_RS;
        /* experts roteados */
        float *acc = out + (size_t)pos * TK_HID;
        memset(acc, 0, TK_HID * sizeof(float));
        for (int t = 0; t < TK_TOPK; t++){
            int e = sel[t];
            const uint8_t *guf = gu + (size_t)e * gu_es;
            const uint8_t *dnf = dn + (size_t)e * dn_es;
            tk_mm(gh, xr, guf, ed, 1, TK_HID, TK_IMOE);                    /* gate (linhas 0-511) */
            tk_mm(uh, xr, guf + (size_t)TK_IMOE * TK_HID * esz, ed, 1, TK_HID, TK_IMOE); /* up (512-1023) */
            for (int i = 0; i < TK_IMOE; i++) eh[i] = tk_silu(gh[i]) * uh[i];
            tk_mm(eo, eh, dnf, ed, 1, TK_IMOE, TK_HID);
            for (int o = 0; o < TK_HID; o++) acc[o] += wsel[t] * eo[o];
        }
        /* shared experts: MLP sempre aplicada */
        tk_dense_mlp_h(eo, xr, sh_g, sh_u, sh_dn, sdt, 1, TK_IMOE, TK_HID);
        for (int o = 0; o < TK_HID; o++) acc[o] += eo[o];
    }
    free(score); free(rout); free(maskd); free(gh); free(uh); free(eh); free(eo);
}


/* ------------------------------------------------------------------ */
/* CONNECTOR (F2d) — MingConnector 28L + proj_in/out + proj_directvlm  */
/* ------------------------------------------------------------------ */

#define CN_HID   1536
#define CN_INTER 8960
#define CN_LAYERS 28
#define CN_NH    12
#define CN_NKV   2
#define CN_HD    128
#define CN_THETA 1000000.0f

/* rope FULL do connector: 64 pares por cabeça (todos os 128 dims) */
static void cn_rope(float *x, const float *c, const float *s, int pos,
                    int nhead){
    const float *cc = c + (size_t)pos * 64, *ss = s + (size_t)pos * 64;
    for (int hh = 0; hh < nhead; hh++){
        float *d = x + (size_t)hh * CN_HD;
        for (int j = 0; j < 64; j++){
            float a = d[j], b = d[j + 64];
            d[j]      = a * cc[j] - b * ss[j];
            d[j + 64] = b * cc[j] + a * ss[j];
        }
    }
}

/* atenção bidirecional (mask=None), GQA 12Q/2KV (q head j ↔ kv head j/6) */
static void cn_attn(float *out, float *q, float *k, float *v, float *sc,
                    int caps, const float *cs, const float *sn){
    const float scale = 1.f / sqrtf((float)CN_HD);
    for (int pos = 0; pos < caps; pos++){
        cn_rope(q + (size_t)pos * (CN_NH * CN_HD), cs, sn, pos, CN_NH);
        cn_rope(k + (size_t)pos * (CN_NKV * CN_HD), cs, sn, pos, CN_NKV);
    }
    for (int j = 0; j < CN_NH; j++){
        size_t koff = (size_t)(j / 6) * CN_HD;
        for (int sp = 0; sp < caps; sp++){
            const float *qrow = q + (size_t)sp * (CN_NH * CN_HD) + (size_t)j * CN_HD;
            float mx = -1e30f;
            for (int tp = 0; tp < caps; tp++){
                const float *krow = k + (size_t)tp * (CN_NKV * CN_HD) + koff;
                float s = 0.f;
                for (int d = 0; d < CN_HD; d++) s += qrow[d] * krow[d];
                s *= scale;
                sc[tp] = s;
                if (s > mx) mx = s;
            }
            float den = 0.f;
            for (int tp = 0; tp < caps; tp++){
                sc[tp] = expf(sc[tp] - mx);
                den += sc[tp];
            }
            float inv = 1.f / den;
            float *o = out + (size_t)sp * (CN_NH * CN_HD) + (size_t)j * CN_HD;
            memset(o, 0, CN_HD * sizeof(float));
            for (int tp = 0; tp < caps; tp++){
                float a = sc[tp] * inv;
                const float *vrow = v + (size_t)tp * (CN_NKV * CN_HD) + koff;
                for (int d = 0; d < CN_HD; d++) o[d] += a * vrow[d];
            }
        }
    }
}

/* linear com bias: out = a·W^T + b (b raw bf16/f32) */
static void tk_mmb(float *out, const float *a, const uint8_t *w, uint32_t wdt,
                   const uint8_t *b, uint32_t bdt, int m, int k, int n){
    tk_mm(out, a, w, wdt, m, k, n);
    for (int mm = 0; mm < m; mm++)
        for (int nn = 0; nn < n; nn++)
            out[(size_t)mm * n + nn] += tk_w32(b, bdt, nn);
}

/* connector completo sobre x[start:start+256] + capturas → dumps mtc-caps/direct.
   Se caps_out/direct_out não forem NULL, devolve os buffers (o chamador libera). */
static int tk_conn_run(SafIndex *ix, const float *fin, const float *cap5b,
                       const float *cap12b, int seq, int start, int dump,
                       float **caps_ret, float **direct_ret){
    const int caps = TK_NQUERY, cut = start - 1;
    SafTensor *pi_w = saf_find(ix, "proj_in.weight");
    SafTensor *pi_b = saf_find(ix, "proj_in.bias");
    if (!pi_w || !pi_b) { printf("[TkN] ERR: proj_in ausente\n"); return 1; }
    float *cn  = tk_malloc((size_t)caps * CN_HID * 4, "cn");
    float *hh2 = tk_malloc((size_t)caps * CN_HID * 4, "cn hh");
    float *q   = tk_malloc((size_t)caps * CN_NH * CN_HD * 4, "cn q");
    float *kk  = tk_malloc((size_t)caps * CN_NKV * CN_HD * 4, "cn k");
    float *vv  = tk_malloc((size_t)caps * CN_NKV * CN_HD * 4, "cn v");
    float *ao  = tk_malloc((size_t)caps * CN_NH * CN_HD * 4, "cn ao");
    float *sc  = tk_malloc((size_t)caps * 4, "cn sc");
    float *mo  = tk_malloc((size_t)caps * CN_HID * 4, "cn mo");

    tk_mmb(cn, fin + (size_t)start * TK_HID, saf_data(ix, pi_w), pi_w->dtype,
           saf_data(ix, pi_b), pi_b->dtype, caps, TK_HID, CN_HID);
    if (dump) tk_dump("cn-in", cn, (size_t)caps * CN_HID);
    float nrm = 0.f;
    for (size_t i = 0; i < (size_t)caps * CN_HID; i++) nrm += cn[i] * cn[i];
    printf("[TkN] cn-in (pós proj_in): norma %.4f\n", sqrtf(nrm));

    /* freqs do connector: θ=1M, 64 freqs, posições arange(256) */
    float *cs = tk_malloc((size_t)caps * 64 * 4, "cn cos");
    float *sn = tk_malloc((size_t)caps * 64 * 4, "cn sin");
    {
        float inv[64];
        for (int j = 0; j < 64; j++)
            inv[j] = 1.f / powf(CN_THETA, (2.f * j) / (float)CN_HD);
        for (int pos = 0; pos < caps; pos++)
            for (int j = 0; j < 64; j++){
                float f = (float)pos * inv[j];
                cs[(size_t)pos * 64 + j] = cosf(f);
                sn[(size_t)pos * 64 + j] = sinf(f);
            }
    }

    for (int li = 0; li < CN_LAYERS; li++){
        char nm[64];
        snprintf(nm, sizeof nm, "connector.layers.%d.", li);
        SafTensor *iln = tk_t(ix, nm, "input_layernorm.weight");
        SafTensor *qw  = tk_t(ix, nm, "self_attn.q_proj.weight");
        SafTensor *qb  = tk_t(ix, nm, "self_attn.q_proj.bias");
        SafTensor *kw  = tk_t(ix, nm, "self_attn.k_proj.weight");
        SafTensor *kb  = tk_t(ix, nm, "self_attn.k_proj.bias");
        SafTensor *vw  = tk_t(ix, nm, "self_attn.v_proj.weight");
        SafTensor *vb  = tk_t(ix, nm, "self_attn.v_proj.bias");
        SafTensor *ow  = tk_t(ix, nm, "self_attn.o_proj.weight");
        SafTensor *pln = tk_t(ix, nm, "post_attention_layernorm.weight");
        SafTensor *gw  = tk_t(ix, nm, "mlp.gate_proj.weight");
        SafTensor *uw  = tk_t(ix, nm, "mlp.up_proj.weight");
        SafTensor *dw  = tk_t(ix, nm, "mlp.down_proj.weight");
        if (!iln || !qw || !qb || !kw || !kb || !vw || !vb || !ow || !pln || !gw || !uw || !dw){
            printf("[TkN] ERR: tensores connector L%d ausentes\n", li);
            return 1;
        }
        tk_rms_rows(hh2, cn, saf_data(ix, iln), iln->dtype, caps, CN_HID, TK_EPS);
        tk_mmb(q, hh2, saf_data(ix, qw), qw->dtype, saf_data(ix, qb), qb->dtype, caps, CN_HID, CN_NH * CN_HD);
        tk_mmb(kk, hh2, saf_data(ix, kw), kw->dtype, saf_data(ix, kb), kb->dtype, caps, CN_HID, CN_NKV * CN_HD);
        tk_mmb(vv, hh2, saf_data(ix, vw), vw->dtype, saf_data(ix, vb), vb->dtype, caps, CN_HID, CN_NKV * CN_HD);
        cn_attn(ao, q, kk, vv, sc, caps, cs, sn);
        tk_mm(mo, ao, saf_data(ix, ow), ow->dtype, caps, CN_NH * CN_HD, CN_HID);
        for (size_t i = 0; i < (size_t)caps * CN_HID; i++) cn[i] += mo[i];
        tk_rms_rows(hh2, cn, saf_data(ix, pln), pln->dtype, caps, CN_HID, TK_EPS);
        tk_dense_mlp_h(mo, hh2, saf_data(ix, gw), saf_data(ix, uw), saf_data(ix, dw),
                       gw->dtype, caps, CN_INTER, CN_HID);
        for (size_t i = 0; i < (size_t)caps * CN_HID; i++) cn[i] += mo[i];
        if (dump){
            char dnm[16]; snprintf(dnm, sizeof dnm, "cn%d", li);
            tk_dump(dnm, cn, (size_t)caps * CN_HID);
        }
        float nn = 0.f;
        for (size_t i = 0; i < (size_t)caps * CN_HID; i++) nn += cn[i] * cn[i];
        printf("[TkN] cn%d: norma %.4f\n", li, sqrtf(nn));
    }
    SafTensor *cnrm = saf_find(ix, "connector.norm.weight");
    SafTensor *po_w = saf_find(ix, "proj_out.weight");
    SafTensor *po_b = saf_find(ix, "proj_out.bias");
    if (!cnrm || !po_w || !po_b) { printf("[TkN] ERR: connector norm/proj_out ausentes\n"); return 1; }
    tk_rms_rows(cn, cn, saf_data(ix, cnrm), cnrm->dtype, caps, CN_HID, TK_EPS);
    float *caps_out = tk_malloc((size_t)caps * 2560 * 4, "caps out");
    tk_mmb(caps_out, cn, saf_data(ix, po_w), po_w->dtype, saf_data(ix, po_b), po_b->dtype,
           caps, CN_HID, 2560);
    if (dump) tk_dump("caps", caps_out, (size_t)caps * 2560);
    float nn = 0.f;
    for (size_t i = 0; i < (size_t)caps * 2560; i++) nn += caps_out[i] * caps_out[i];
    printf("[TkN] caps (cap_feats): [%d][2560] norma %.4f\n", caps, sqrtf(nn));

    /* direct: cat(cap5, cap12, fin)[:, :cut] → RMSNorm(6144, eps 1e-5) → Linear */
    SafTensor *pd0 = saf_find(ix, "proj_directvlm.0.weight");
    SafTensor *pd1w = saf_find(ix, "proj_directvlm.1.weight");
    SafTensor *pd1b = saf_find(ix, "proj_directvlm.1.bias");
    if (!pd0 || !pd1w || !pd1b) { printf("[TkN] ERR: proj_directvlm ausente\n"); return 1; }
    float *dr = tk_malloc((size_t)cut * 6144 * 4, "direct in");
    for (int r = 0; r < cut; r++){
        for (int d = 0; d < TK_HID; d++){
            dr[(size_t)r * 6144 + d]        = cap5b[(size_t)r * TK_HID + d];
            dr[(size_t)r * 6144 + TK_HID + d]  = cap12b[(size_t)r * TK_HID + d];
            dr[(size_t)r * 6144 + 2 * TK_HID + d] = fin[(size_t)r * TK_HID + d];
        }
    }
    tk_rms_rows(dr, dr, saf_data(ix, pd0), pd0->dtype, cut, 6144, 1e-5f);
    float *direct = tk_malloc((size_t)cut * 3840 * 4, "direct out");
    tk_mmb(direct, dr, saf_data(ix, pd1w), pd1w->dtype, saf_data(ix, pd1b), pd1b->dtype,
           cut, 6144, 3840);
    if (dump) tk_dump("direct", direct, (size_t)cut * 3840);
    nn = 0.f;
    for (size_t i = 0; i < (size_t)cut * 3840; i++) nn += direct[i] * direct[i];
    printf("[TkN] direct: [%d][3840] norma %.4f | ctx DiT = [%d][3840]\n",
           cut, sqrtf(nn), caps + cut);

    free(cn); free(hh2); free(q); free(kk); free(vv); free(ao); free(sc); free(mo);
    free(cs); free(sn); free(dr);
    if (caps_ret && direct_ret){
        *caps_ret = caps_out;      /* buffers vivos para o chamador (DiT) */
        *direct_ret = direct;
    } else {
        free(caps_out); free(direct);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* forward completo                                                    */
/* ------------------------------------------------------------------ */

/* ids_full: ids do TEMPLATE formatado (contém o TK_PATCH).
   Monta seq = texto + 256 queries + tail, roda as 20 camadas, dumpa mtc-*.bin.
   Retorna 0 ok. norms[] recebe as normas dos pontos de checagem (pode ser NULL). */
int ming_think_forward(SafIndex *ix, const uint32_t *ids_full, int n_full,
                       int dump, float *norms,
                       float **caps_ret, float **direct_ret, int *ndirect_ret){
    /* localizar o patch */
    int start = -1;
    for (int i = 0; i < n_full; i++)
        if (ids_full[i] == TK_PATCH) { start = i; break; }
    if (start < 0) { printf("[TkN] ERR: template sem <imagePatch>\n"); return 1; }
    int tail = n_full - (start + 1);
    int seq = start + TK_NQUERY + tail;

    SafTensor *emb_t = saf_find(ix, "thinker.embed_tokens.weight");
    SafTensor *qt_t  = saf_find(ix, "query_tokens");
    if (!emb_t || !qt_t) { printf("[TkN] ERR: embed/query_tokens ausentes\n"); return 1; }
    const uint8_t *ew = saf_data(ix, emb_t);
    const uint8_t *qw = saf_data(ix, qt_t);
    uint32_t edt = emb_t->dtype, qdt = qt_t->dtype;

    /* buffers de trabalho */
    float *x    = tk_malloc((size_t)seq * TK_HID * 4, "x");
    float *hh   = tk_malloc((size_t)seq * TK_HID * 4, "hh");
    float *qkv  = tk_malloc((size_t)seq * TK_QKV * 4, "qkv");
    float *ao   = tk_malloc((size_t)seq * TK_HID * 4, "attn out");
    float *mo   = tk_malloc((size_t)seq * TK_HID * 4, "moe out");
    float *scb  = tk_malloc((size_t)seq * 4, "scores");
    float *cs   = tk_malloc((size_t)seq * 32 * 4, "rope cos");
    float *sn   = tk_malloc((size_t)seq * 32 * 4, "rope sin");
    float *norm = tk_malloc((size_t)seq * TK_HID * 4, "norm out");
    float *cap5b  = tk_malloc((size_t)seq * TK_HID * 4, "cap5");
    float *cap12b = tk_malloc((size_t)seq * TK_HID * 4, "cap12");

    /* x0 = emb[texto] ++ query_tokens ++ emb[tail] */
    size_t o = 0;
    for (int i = 0; i < start; i++, o += TK_HID){
        const uint8_t *r = ew + (size_t)ids_full[i] * TK_HID * tk_esz(edt);
        for (int d = 0; d < TK_HID; d++) x[o + d] = tk_w32(r, edt, d);
    }
    for (int i = 0; i < TK_NQUERY; i++, o += TK_HID)
        for (int d = 0; d < TK_HID; d++) x[o + d] = tk_w32(qw, qdt, (size_t)i * TK_HID + d);
    for (int i = start + 1; i < n_full; i++, o += TK_HID){
        const uint8_t *r = ew + (size_t)ids_full[i] * TK_HID * tk_esz(edt);
        for (int d = 0; d < TK_HID; d++) x[o + d] = tk_w32(r, edt, d);
    }
    tk_freqs(cs, sn, seq, start);
    if (dump) tk_dump("x0", x, (size_t)seq * TK_HID);
    float n0 = 0.f; for (size_t i = 0; i < (size_t)seq * TK_HID; i++) n0 += x[i] * x[i];
    printf("[TkN] seq=%d (texto %d + queries %d + tail %d) | norma x0: %.4f\n",
           seq, start, TK_NQUERY, tail, sqrtf(n0));
    if (norms) norms[0] = sqrtf(n0);

    for (int i = 0; i < TK_LAYERS; i++){
        if (i == 5 || i == 12){
            memcpy(i == 5 ? cap5b : cap12b, x, (size_t)seq * TK_HID * 4);
            if (dump){
                char nm[16]; snprintf(nm, sizeof nm, "cap%d", i);
                tk_dump(nm, x, (size_t)seq * TK_HID);
            }
            float nn = 0.f;
            for (size_t k = 0; k < (size_t)seq * TK_HID; k++) nn += x[k] * x[k];
            printf("[TkN] captura L%d (entrada): norma %.4f\n", i, sqrtf(nn));
            if (norms) norms[i == 5 ? 21 : 22] = sqrtf(nn);
        }
        char nm[64];
        snprintf(nm, sizeof nm, "thinker.layers.%d.", i);
        SafTensor *iln = tk_t(ix, nm, "input_layernorm.weight");
        SafTensor *qkv_w = tk_t(ix, nm, "attention.query_key_value.weight");
        SafTensor *qn = tk_t(ix, nm, "attention.q_norm.weight");
        SafTensor *kn = tk_t(ix, nm, "attention.k_norm.weight");
        SafTensor *dense = tk_t(ix, nm, "attention.dense.weight");
        SafTensor *pln = tk_t(ix, nm, "post_attention_layernorm.weight");
        if (!iln || !qkv_w || !qn || !kn || !dense || !pln){
            printf("[TkN] ERR: tensores da L%d ausentes\n", i); return 1;
        }
        uint32_t wdt = qkv_w->dtype;
        tk_rms_rows(hh, x, saf_data(ix, iln), iln->dtype, seq, TK_HID, TK_EPS);
        if (dump && i == 0) tk_dump("hpre0", hh, (size_t)seq * TK_HID);
        tk_mm(qkv, hh, saf_data(ix, qkv_w), wdt, seq, TK_HID, TK_QKV);
        if (dump && i == 0) tk_dump("qkv0", qkv, (size_t)seq * TK_QKV);
        tk_attn(ao, qkv, scb, seq, cs, sn, saf_data(ix, qn), saf_data(ix, kn), qn->dtype);
        if (dump && i == 0) tk_dump("qkvr0", qkv, (size_t)seq * TK_QKV); /* pós norm+rope */
        tk_mm(norm, ao, saf_data(ix, dense), dense->dtype, seq, TK_HID, TK_HID);
        for (size_t k = 0; k < (size_t)seq * TK_HID; k++) x[k] += norm[k];
        if (i == 0 && dump) tk_dump("attn0", ao, (size_t)seq * TK_HID);
        tk_rms_rows(hh, x, saf_data(ix, pln), pln->dtype, seq, TK_HID, TK_EPS);
        if (i == 0){
            SafTensor *gw = tk_t(ix, nm, "mlp.gate_proj.weight");
            SafTensor *uw = tk_t(ix, nm, "mlp.up_proj.weight");
            SafTensor *dw = tk_t(ix, nm, "mlp.down_proj.weight");
            tk_dense_mlp_h(mo, hh, saf_data(ix, gw), saf_data(ix, uw), saf_data(ix, dw),
                         gw->dtype, seq, TK_INTER, TK_HID);
            if (dump) tk_dump("mlp0", mo, (size_t)seq * TK_HID);
        } else {
            SafTensor *gw = tk_t(ix, nm, "mlp.gate.proj.weight");
            SafTensor *bi = tk_t(ix, nm, "mlp.gate.expert_bias");
            SafTensor *gu = tk_t(ix, nm, "mlp.experts.gate_up_proj.weight");
            SafTensor *dn = tk_t(ix, nm, "mlp.experts.down_proj.weight");
            SafTensor *sg = tk_t(ix, nm, "mlp.shared_experts.gate_proj.weight");
            SafTensor *su = tk_t(ix, nm, "mlp.shared_experts.up_proj.weight");
            SafTensor *sd = tk_t(ix, nm, "mlp.shared_experts.down_proj.weight");
            if (!gw || !bi || !gu || !dn || !sg || !su || !sd){
                printf("[TkN] ERR: tensores MoE da L%d ausentes\n", i); return 1;
            }
            tk_moe(mo, hh, seq, saf_data(ix, gw), gw->dtype,
                   saf_data(ix, bi), bi->dtype,
                   saf_data(ix, gu), saf_data(ix, dn), gu->dtype,
                   saf_data(ix, sg), saf_data(ix, su), saf_data(ix, sd), sg->dtype);
            if (i == 1 && dump) tk_dump("moe1", mo, (size_t)seq * TK_HID);
        }
        for (size_t k = 0; k < (size_t)seq * TK_HID; k++) x[k] += mo[k];
        if (dump){
            char dn2[16]; snprintf(dn2, sizeof dn2, "L%d", i);
            tk_dump(dn2, x, (size_t)seq * TK_HID);
        }
        float nn = 0.f;
        for (size_t k = 0; k < (size_t)seq * TK_HID; k++) nn += x[k] * x[k];
        printf("[TkN] L%d pós-mlp: norma %.4f\n", i, sqrtf(nn));
        if (norms) norms[1 + i] = sqrtf(nn);
    }
    SafTensor *fn = saf_find(ix, "thinker.norm.weight");
    tk_rms_rows(x, x, saf_data(ix, fn), fn->dtype, seq, TK_HID, TK_EPS);
    if (dump) tk_dump("fin", x, (size_t)seq * TK_HID);
    float nn = 0.f;
    for (size_t k = 0; k < (size_t)seq * TK_HID; k++) nn += x[k] * x[k];
    printf("[TkN] final norm: %.4f\n", sqrtf(nn));
    if (norms) norms[23] = sqrtf(nn);

    /* ---------- CONNECTOR (F2d): caps + direct → ctx do DiT ---------- */
    int rc2 = tk_conn_run(ix, x, cap5b, cap12b, seq, start, dump, caps_ret, direct_ret);
    if (ndirect_ret) *ndirect_ret = start - 1;   /* cut do direct (ctx do DiT) */

    free(x); free(hh); free(qkv); free(ao); free(mo); free(scb);
    free(cs); free(sn); free(norm); free(cap5b); free(cap12b);
    return rc2;
}

/* ------------------------------------------------------------------ */
/* CLI think-check                                                     */
/* ------------------------------------------------------------------ */

/* template EXATO do MingImageTokenizer (llama_template + IMAGE_BLOCK) */
/* \\x seguido de dígito hex COME o dígito (\x84A!) — separar com concat de literais */
static const char *TK_TPL =
    "<role>SYSTEM</role>\xe4\xbd\xa0\xe6\x98\xaf\xe4\xb8\x80\xe4\xb8\xaa\xe5\x8f\x8b\xe5\xa5\xbd"
    "\xe7\x9a\x84"
    "AI"
    "\xe5\x8a\xa9\xe6\x89\x8b\xe3\x80\x82\n\n"
    "detailed thinking off<|role_end|><role>HUMAN</role>%s<|role_end|><role>ASSISTANT</role>"
    "<image><imagePatch></image>";

int ming_think_check(const char *te_path, const char *tok_bin, const char *prompt){
    setvbuf(stdout, NULL, _IONBF, 0);   /* normas ao vivo no log (run demora minutos) */
    if (ming_tok_load(tok_bin) != 0){
        printf("[TkN] ERR: tokenizer\n");
        return 1;
    }
    char tpl[4096];
    snprintf(tpl, sizeof tpl, TK_TPL, prompt);
    uint32_t *ids = tk_malloc(16384 * sizeof(uint32_t), "ids");
    int n = ming_tok_encode(tpl, ids, 16384);
    if (n <= 0){ printf("[TkN] ERR: encode (%d)\n", n); free(ids); return 1; }
    int npatch = 0;
    for (int i = 0; i < n; i++) if (ids[i] == TK_PATCH) npatch++;
    printf("[TkN] template+prompt: %d ids | patches: %d\n", n, npatch);
    { printf("[TkN] ids:"); for (int i = 0; i < n && i < 45; i++) printf(" %u", ids[i]);
      printf("%s\n", n > 45 ? " ..." : ""); }
    if (npatch != 1){ printf("[TkN] ERR: esperava 1 patch, achei %d\n", npatch); free(ids); return 1; }

    SafIndex ix;
    char err[512];
    if (saf_load(&ix, te_path, err, sizeof err) != 0){
        printf("[TkN] ERR: %s\n", err); free(ids); return 1;
    }
    printf("[TkN] TE carregado (mmap): %llu tensores\n",
           (unsigned long long)ix.n_t);
    float norms[24];
    float *caps = NULL, *direct = NULL;
    int rc = ming_think_forward(&ix, ids, n, 1, norms, &caps, &direct, NULL);
    saf_free(&ix);
    free(ids);
    free(caps); free(direct);
    if (rc == 0)
        printf("[TkN] dumps /tmp/mtc-*.bin prontos — comparar com tools/compara-mt.py\n");
    return rc;
}

/* ------------------------------------------------------------------ */
/* ctx do DiT a partir do prompt — F2e, com cache por prompt           */
/* ------------------------------------------------------------------ */

/* cache: tools/te-cache/<fnv64>.bin = "MINGCTX" + ncap u32 + ndirect u32
   + caps[ncap×2560] f32 + direct[ndirect×3840] f32 (~26 MB — vs 32 GB de
   releitura do TE a cada geração). */

static uint64_t tk_fnv(const char *s){
    uint64_t h = 0xCBF29CE484222325ULL;
    for (; *s; s++){ h ^= (unsigned char)*s; h *= 0x100000001B3ULL; }
    return h;
}

int ming_te_ctx(const char *home, const char *prompt,
                float **caps, int *ncap, float **direct, int *ndirect){
    static const char *tcand[] = { "%s/motor-c/tools",
                                   "%s/dev-projetos 3/BlueBookStudio/motor-c/tools", 0 };
    static const char *ecand[] = { "%s/ComfyUI/models/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors",
                                   "%s/dev-projetos 3/BlueBookStudio/ComfyUI/models/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors", 0 };
    char tools[700], tep[1024];
    int okt = 0, oke = 0;
    for (int i = 0; tcand[i] && !okt; i++){ snprintf(tools, sizeof tools, tcand[i], home); okt = access(tools, 0) == 0; }
    for (int i = 0; ecand[i] && !oke; i++){ snprintf(tep, sizeof tep, ecand[i], home); oke = access(tep, 0) == 0; }
    if (!okt || !oke){ printf("[TE] ERR: tools(%d) TE(%d) não achados a partir de %s\n", okt, oke, home); return 1; }

    /* 1) cache por prompt */
    char cpath[900]; snprintf(cpath, sizeof cpath, "%s/te-cache/%016llx.bin", tools, (unsigned long long)tk_fnv(prompt));
    FILE *f = fopen(cpath, "rb");
    if (f){
        char magic[8]; uint32_t nc = 0, nd = 0;
        if (fread(magic, 1, 7, f) == 7 && !memcmp(magic, "MINGCTX", 7) &&
            fread(&nc, 4, 1, f) == 1 && fread(&nd, 4, 1, f) == 1 && nc > 0 && nd > 0){
            float *c = tk_malloc((size_t)nc * 2560 * 4, "ctx caps cache");
            float *d = tk_malloc((size_t)nd * 3840 * 4, "ctx direct cache");
            if (fread(c, 4, (size_t)nc * 2560, f) == (size_t)nc * 2560 &&
                fread(d, 4, (size_t)nd * 3840, f) == (size_t)nd * 3840){
                fclose(f);
                *caps = c; *ncap = (int)nc; *direct = d; *ndirect = (int)nd;
                printf("[TE] cache do prompt: caps %d×2560 + direct %d×3840 (%s)\n", nc, nd, cpath);
                return 0;
            }
            free(c); free(d);
        }
        fclose(f);
        printf("[TE] cache inválido, recalculando\n");
    }

    /* 2) TE completo (thinker + connector) */
    char tokbin[800]; snprintf(tokbin, sizeof tokbin, "%s/ming-tokenizer.bin", tools);
    if (ming_tok_load(tokbin) != 0){ printf("[TE] ERR: tokenizer\n"); return 1; }

    char tpl[4096];
    snprintf(tpl, sizeof tpl, TK_TPL, prompt);
    uint32_t *ids = tk_malloc(16384 * sizeof(uint32_t), "ids");
    int n = ming_tok_encode(tpl, ids, 16384);
    if (n <= 0){ printf("[TE] ERR: encode (%d)\n", n); free(ids); return 1; }
    int npatch = 0;
    for (int i = 0; i < n; i++) if (ids[i] == TK_PATCH) npatch++;
    if (npatch != 1){ printf("[TE] ERR: %d patches no template\n", npatch); free(ids); return 1; }

    SafIndex ix; char err[512];
    if (saf_load(&ix, tep, err, sizeof err) != 0){ printf("[TE] ERR: %s\n", err); free(ids); return 1; }
    int nd = 0;
    int rc = ming_think_forward(&ix, ids, n, 0, NULL, caps, direct, &nd);
    saf_free(&ix);
    free(ids);
    if (rc != 0) return rc;
    *ncap = TK_NQUERY;
    *ndirect = nd;

    /* 3) grava cache */
    { char cdir[800]; snprintf(cdir, sizeof cdir, "%s/te-cache", tools);
      mkdir(cdir, 0755);
      f = fopen(cpath, "wb");
      if (f){
          fwrite("MINGCTX", 1, 7, f);
          uint32_t nc = (uint32_t)*ncap, nd = (uint32_t)*ndirect;
          fwrite(&nc, 4, 1, f); fwrite(&nd, 4, 1, f);
          fwrite(*caps, 4, (size_t)nc * 2560, f);
          fwrite(*direct, 4, (size_t)nd * 3840, f);
          fclose(f);
          printf("[TE] ctx calculado e em cache: %s\n", cpath);
      }
    }
    return 0;
}
