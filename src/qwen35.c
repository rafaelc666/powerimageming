#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * qwen35 (Qwen3.5 / DeepSeek-V4-Pro 9B heretic) — bloco linear_attention.
 *
 * Porte fiel de Qwen3_5GatedDeltaNet + torch_recurrent_gated_delta_rule
 * (transformers/models/qwen3_5/modeling_qwen3_5.py). Nada de Python na
 * implementacao; a referencia em Python so foi lida para conferir a conta.
 *
 * Layout dos tensores no GGUF (blk.N):
 *   attn_qkv.weight   [4096 x 8192]  Q6_K  in_proj_qkv  (q|k|v)
 *   attn_gate.weight  [4096 x 4096]  Q4_K  in_proj_z    (gate do RMSNorm)
 *   ssm_alpha.weight  [4096 x 32]    Q4_K  in_proj_a    (dt)
 *   ssm_beta.weight   [4096 x 32]    Q4_K  in_proj_b    (beta)
 *   ssm_conv1d.weight [4 x 8192]     F32   conv1d depthwise
 *   ssm_dt.bias       [32]           F32
 *   ssm_a             [32]           F32   A_log
 *   ssm_norm.weight   [128]          F32   RMSNormGated
 *   ssm_out.weight    [4096 x 4096]  Q4_K  out_proj
 *   attn_norm.weight  [4096]         F32   input_layernorm
 *   post_attention_norm.weight [4096] F32  post_attention_layernorm
 *   ffn_gate/up/down  4096<->12288
 */

#define Q_HID      4096
#define Q_VHEADS   32   /* linear_num_value_heads */
#define Q_KHEADS   16   /* linear_num_key_heads   */
#define Q_HD       128  /* head_k_dim = head_v_dim */
#define Q_KEYDIM   (Q_KHEADS * Q_HD)              /* 2048 */
#define Q_VALDIM   (Q_VHEADS * Q_HD)              /* 4096 */
#define Q_CONVDIM  (Q_KEYDIM * 2 + Q_VALDIM)      /* 8192 */
#define Q_KERNEL   4
#define Q_INTER    12288
#define Q_EPS      1e-6f
#define Q_T        4    /* tokens de teste */

static GgufTensor *findt(GgufIndex *ix, const char *name)
{
    for (uint64_t i = 0; i < ix->n_tensors; i++)
        if (strcmp(ix->tensors[i].name, name) == 0)
            return &ix->tensors[i];
    return NULL;
}

static int loadw(Store *s, GgufIndex *ix, Gov *g, const char *name,
                 uint8_t **data, uint64_t *nb)
{
    char err[256];
    return store_get(s, ix, name, g, data, nb, err, sizeof err);
}

/* RMSNorm zero-centrada do Qwen3.5: x * rsqrt(mean(x^2)+eps) * (1 + w). */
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

/* l2norm da FLA: x / sqrt(sum(x^2) + eps) */
static void l2norm_row(float *x, uint64_t n, float eps)
{
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++)
        ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] *= inv;
}

int qwen35_layer_test(GgufIndex *ix, Store *s, Gov *g)
{
    char name[128];

    /* -------- pesos do bloco 0 -------- */
    uint8_t *w_qkv = NULL, *w_gate_z = NULL, *w_alpha = NULL, *w_beta = NULL;
    uint8_t *w_conv = NULL, *w_out = NULL;
    uint8_t *w_ffg = NULL, *w_ffu = NULL, *w_ffd = NULL;
    uint64_t nb = 0;
    float *dt_bias = NULL, *a_log = NULL, *ssm_norm = NULL;
    float *in_norm = NULL, *post_norm = NULL;

    #define GETQ(var, suffix) do { \
        snprintf(name, sizeof name, "blk.0.%s", suffix); \
        if (loadw(s, ix, g, name, &var, &nb) != 0) { \
            printf("FAIL: tensor %s nao carregou\n", name); return 1; } \
    } while (0)
    #define GETF(var, suffix) do { \
        uint8_t *d = NULL; \
        snprintf(name, sizeof name, "blk.0.%s", suffix); \
        if (loadw(s, ix, g, name, &d, &nb) != 0) { \
            printf("FAIL: tensor %s nao carregou\n", name); return 1; } \
        var = (float *)d; \
    } while (0)

    GETQ(w_qkv, "attn_qkv.weight");
    GETQ(w_gate_z, "attn_gate.weight");
    GETQ(w_alpha, "ssm_alpha.weight");
    GETQ(w_beta, "ssm_beta.weight");
    GETQ(w_conv, "ssm_conv1d.weight");
    GETQ(w_out, "ssm_out.weight");
    GETQ(w_ffg, "ffn_gate.weight");
    GETQ(w_ffu, "ffn_up.weight");
    GETQ(w_ffd, "ffn_down.weight");
    GETF(dt_bias, "ssm_dt.bias");
    GETF(a_log, "ssm_a");
    GETF(ssm_norm, "ssm_norm.weight");
    GETF(in_norm, "attn_norm.weight");
    GETF(post_norm, "post_attention_norm.weight");
    #undef GETQ
    #undef GETF

    GgufTensor *t_qkv = findt(ix, "blk.0.attn_qkv.weight");
    GgufTensor *t_gz  = findt(ix, "blk.0.attn_gate.weight");
    GgufTensor *t_al  = findt(ix, "blk.0.ssm_alpha.weight");
    GgufTensor *t_be  = findt(ix, "blk.0.ssm_beta.weight");
    GgufTensor *t_co  = findt(ix, "blk.0.ssm_conv1d.weight");
    GgufTensor *t_ou  = findt(ix, "blk.0.ssm_out.weight");
    GgufTensor *t_fg  = findt(ix, "blk.0.ffn_gate.weight");
    GgufTensor *t_fu  = findt(ix, "blk.0.ffn_up.weight");
    GgufTensor *t_fd  = findt(ix, "blk.0.ffn_down.weight");
    if (!t_qkv || !t_gz || !t_al || !t_be || !t_co || !t_ou ||
        !t_fg || !t_fu || !t_fd) {
        printf("FAIL: tensores do bloco 0 incompletos\n");
        return 1;
    }

    /* A norma do qwen35 e zero-centrada (w ~ 0, escala 1+w). Se o GGUF ja
     * tiver embutido o +1 (w ~ 1), usamos o peso direto. Detecta na hora. */
    int add1 = fabsf(in_norm[0]) < 0.5f;

    /* -------- buffers -------- */
    const int T = Q_T;
    float *x        = calloc((size_t)T * Q_HID, sizeof(float));
    float *res      = calloc((size_t)T * Q_HID, sizeof(float));
    float *xn       = calloc((size_t)T * Q_HID, sizeof(float));
    float *mixed    = calloc((size_t)T * Q_CONVDIM, sizeof(float));
    float *conv     = calloc((size_t)T * Q_CONVDIM, sizeof(float));
    float *z        = calloc((size_t)T * Q_VALDIM, sizeof(float));
    float *ba       = calloc((size_t)T * Q_VHEADS, sizeof(float));
    float *aa       = calloc((size_t)T * Q_VHEADS, sizeof(float));
    float *q32      = calloc((size_t)T * Q_VHEADS * Q_HD, sizeof(float));
    float *k32      = calloc((size_t)T * Q_VHEADS * Q_HD, sizeof(float));
    float *vv       = calloc((size_t)T * Q_VHEADS * Q_HD, sizeof(float));
    float *core     = calloc((size_t)T * Q_VHEADS * Q_HD, sizeof(float));
    float *closed   = calloc((size_t)Q_VHEADS * Q_HD, sizeof(float));
    float *proj     = calloc((size_t)Q_HID, sizeof(float));
    float *ffg      = calloc((size_t)Q_INTER, sizeof(float));
    float *ffu      = calloc((size_t)Q_INTER, sizeof(float));
    float *S        = calloc((size_t)Q_VHEADS * Q_HD * Q_HD, sizeof(float));
    float *xn2      = calloc((size_t)Q_HID, sizeof(float));

    if (!x || !res || !xn || !mixed || !conv || !z || !ba || !aa || !q32 ||
        !k32 || !vv || !core || !closed || !proj || !ffg || !ffu || !S || !xn2) {
        printf("FAIL: sem memoria\n");
        return 1;
    }

    /* entrada deterministica */
    for (int t = 0; t < T; t++)
        for (int i = 0; i < Q_HID; i++)
            x[(size_t)t * Q_HID + i] = sinf((float)(t * Q_HID + i) * 0.001f) * 0.5f;
    memcpy(res, x, (size_t)T * Q_HID * sizeof(float));

    double t0 = gov_now();

    /* -------- pre-projecoes por token -------- */
    for (int t = 0; t < T; t++) {
        float *xr = x + (size_t)t * Q_HID;
        float *nr = xn + (size_t)t * Q_HID;
        memcpy(nr, xr, Q_HID * sizeof(float));
        if (add1)
            rmsnorm_add1(nr, in_norm, Q_HID, Q_EPS);
        else
            rmsnorm_f32(nr, in_norm, Q_HID, Q_EPS);

        matvec(t_qkv->type, w_qkv, Q_CONVDIM, Q_HID, nr, mixed + (size_t)t * Q_CONVDIM);
        matvec(t_gz->type, w_gate_z, Q_VALDIM, Q_HID, nr, z + (size_t)t * Q_VALDIM);
        matvec(t_al->type, w_alpha, Q_VHEADS, Q_HID, nr, aa + (size_t)t * Q_VHEADS);
        matvec(t_be->type, w_beta, Q_VHEADS, Q_HID, nr, ba + (size_t)t * Q_VHEADS);
    }

    /* -------- conv1d causal depthwise (kernel 4) + SiLU -------- */
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < Q_CONVDIM; c++) {
            float acc = 0.0f;
            for (int k = 0; k < Q_KERNEL; k++) {
                int idx = t + k - (Q_KERNEL - 1);
                if (idx < 0)
                    continue;
                acc += w_conv[c * Q_KERNEL + k] *
                       mixed[(size_t)idx * Q_CONVDIM + c];
            }
            conv[(size_t)t * Q_CONVDIM + c] = acc;
        }
    }
    silu_f32(conv, (uint64_t)T * Q_CONVDIM);

    /* -------- split q|k|v e repeat_interleave (16 -> 32 heads) -------- */
    for (int t = 0; t < T; t++) {
        const float *cv = conv + (size_t)t * Q_CONVDIM;
        for (int vh = 0; vh < Q_VHEADS; vh++) {
            int kh = vh / (Q_VHEADS / Q_KHEADS); /* interleave: 0,0,1,1,... */
            for (int d = 0; d < Q_HD; d++) {
                q32[((size_t)t * Q_VHEADS + vh) * Q_HD + d] = cv[kh * Q_HD + d];
                k32[((size_t)t * Q_VHEADS + vh) * Q_HD + d] = cv[Q_KEYDIM + kh * Q_HD + d];
                vv [((size_t)t * Q_VHEADS + vh) * Q_HD + d] = cv[2 * Q_KEYDIM + vh * Q_HD + d];
            }
        }
    }

    /* l2norm em q/k + escala 1/sqrt(head_dim) em q */
    const float qscale = 1.0f / sqrtf((float)Q_HD);
    for (int t = 0; t < T; t++) {
        for (int vh = 0; vh < Q_VHEADS; vh++) {
            float *qp = q32 + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            float *kp = k32 + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            l2norm_row(qp, Q_HD, 1e-6f);
            l2norm_row(kp, Q_HD, 1e-6f);
            for (int d = 0; d < Q_HD; d++)
                qp[d] *= qscale;
        }
    }

    /* -------- gated delta rule (forma recorrente, estado zero) -------- */
    for (int t = 0; t < T; t++) {
        for (int vh = 0; vh < Q_VHEADS; vh++) {
            float beta = sigmoidf_(ba[(size_t)t * Q_VHEADS + vh]);
            float gt = -expf(a_log[vh]) *
                       softplusf_(aa[(size_t)t * Q_VHEADS + vh] + dt_bias[vh]);
            float decay = expf(gt);

            float *Sh = S + (size_t)vh * Q_HD * Q_HD;
            const float *kp = k32 + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            const float *qp = q32 + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            const float *vp = vv + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            float *op = core + ((size_t)t * Q_VHEADS + vh) * Q_HD;

            for (int j = 0; j < Q_HD; j++)
                for (int d = 0; d < Q_HD; d++)
                    Sh[j * Q_HD + d] *= decay;

            float kv_mem[Q_HD];
            for (int d = 0; d < Q_HD; d++) {
                double acc = 0.0;
                for (int j = 0; j < Q_HD; j++)
                    acc += (double)Sh[j * Q_HD + d] * (double)kp[j];
                kv_mem[d] = (float)acc;
            }
            float delta[Q_HD];
            for (int d = 0; d < Q_HD; d++)
                delta[d] = (vp[d] - kv_mem[d]) * beta;
            for (int j = 0; j < Q_HD; j++)
                for (int d = 0; d < Q_HD; d++)
                    Sh[j * Q_HD + d] += kp[j] * delta[d];

            for (int d = 0; d < Q_HD; d++) {
                double acc = 0.0;
                for (int j = 0; j < Q_HD; j++)
                    acc += (double)Sh[j * Q_HD + d] * (double)qp[j];
                op[d] = (float)acc;
            }
        }
    }

    /* -------- verificacao de forma fechada para t=0 (estado zero) --------
     * Com S=0, depois de um passo: S = beta * k (x) v, entao
     * out = S^T q = beta * (q . k) * v.                              */
    double maxdiff = 0.0;
    for (int vh = 0; vh < Q_VHEADS; vh++) {
        const float *kp = k32 + (size_t)vh * Q_HD;
        const float *qp = q32 + (size_t)vh * Q_HD;
        const float *vp = vv + (size_t)vh * Q_HD;
        float beta = sigmoidf_(ba[vh]);
        double dot = 0.0;
        for (int d = 0; d < Q_HD; d++)
            dot += (double)qp[d] * (double)kp[d];
        for (int d = 0; d < Q_HD; d++) {
            float c = (float)(beta * dot * (double)vp[d]);
            closed[vh * Q_HD + d] = c;
            double diff = fabs((double)c - (double)core[(size_t)vh * Q_HD + d]);
            if (diff > maxdiff)
                maxdiff = diff;
        }
    }

    /* -------- RMSNorm com gate (ssm_norm * silu(z)) -------- */
    for (int t = 0; t < T; t++) {
        for (int vh = 0; vh < Q_VHEADS; vh++) {
            float *op = core + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            const float *zp = z + ((size_t)t * Q_VHEADS + vh) * Q_HD;
            rmsnorm_f32(op, ssm_norm, Q_HD, Q_EPS);
            for (int d = 0; d < Q_HD; d++)
                op[d] *= 1.0f / (1.0f + expf(-zp[d]));
        }
    }

    /* -------- out_proj + residual + FFN -------- */
    for (int t = 0; t < T; t++) {
        float *xr = x + (size_t)t * Q_HID;
        float *rr = res + (size_t)t * Q_HID;
        matvec(t_ou->type, w_out, Q_HID, Q_VALDIM,
               core + (size_t)t * Q_VALDIM, proj);
        for (int i = 0; i < Q_HID; i++)
            xr[i] = rr[i] + proj[i];
    }

    for (int t = 0; t < T; t++) {
        float *xr = x + (size_t)t * Q_HID;
        memcpy(xn2, xr, Q_HID * sizeof(float));
        if (add1)
            rmsnorm_add1(xn2, post_norm, Q_HID, Q_EPS);
        else
            rmsnorm_f32(xn2, post_norm, Q_HID, Q_EPS);

        matvec(t_fg->type, w_ffg, Q_INTER, Q_HID, xn2, ffg);
        matvec(t_fu->type, w_ffu, Q_INTER, Q_HID, xn2, ffu);
        swiglu_f32(ffg, ffu, Q_INTER);
        matvec(t_fd->type, w_ffd, Q_HID, Q_INTER, ffg, proj);
        for (int i = 0; i < Q_HID; i++)
            xr[i] += proj[i];
    }

    double ms = (gov_now() - t0) * 1000.0;

    int finite = 1;
    double sum = 0.0, l2 = 0.0;
    for (size_t i = 0; i < (size_t)T * Q_HID; i++) {
        if (!isfinite(x[i])) { finite = 0; break; }
        sum += x[i];
        l2 += (double)x[i] * x[i];
    }

    printf("{\"block\":0,\"arch\":\"qwen35\",\"ms\":%.1f,\"finite\":%s,"
           "\"add1\":%s,\"in_norm0\":%.4f,\"ssm_norm0\":%.4f,"
           "\"maxdiff_t0\":%.3g,\"x0\":%.6f,\"sum\":%.6f,\"l2\":%.6f}\n",
           ms, finite ? "true" : "false", add1 ? "true" : "false",
           in_norm[0], ssm_norm[0], maxdiff, x[0], sum, l2);

    free(x); free(res); free(xn); free(mixed); free(conv); free(z);
    free(ba); free(aa); free(q32); free(k32); free(vv); free(core);
    free(closed); free(proj); free(ffg); free(ffu); free(S); free(xn2);
    return finite ? 0 : 1;
}
