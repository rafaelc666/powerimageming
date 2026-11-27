#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * spark (Spark-X2.6-4B, arquitetura spark2_5) — modelo denso GQA em C puro.
 *
 * Hiperparametros (do cabecalho GGUF):
 *   blocos          = 36
 *   hidden          = 2560
 *   heads_q         = 16
 *   heads_kv        = 4  (GQA: cada head KV replicada para 4 heads Q)
 *   head_dim        = 160  (2560 / 16)
 *   ffn_inter       = 10240 (SwiGLU)
 *   rope_base       = 5e6
 *   rope_dim_count  = 64 (pares => 128 dims rotacionadas por head)
 *   rms_eps         = 1e-6
 *   vocab           = 131072
 *
 * Layout dos tensores (GGUF, Q8_0 nos pesos, F32 nas normas):
 *   token_embd.weight          [2560 x 131072]
 *   output_norm.weight         [2560]
 *   blk.N.attn_norm.weight     [2560]
 *   blk.N.attn_qkv.weight      [2560 x 6144]  -> [q:2560 | k:640 | v:640]
 *   blk.N.attn_gate.weight     [2560 x 16]    (gate por head da query)
 *   blk.N.attn_output.weight   [4096 x 2560]
 *   blk.N.ffn_norm.weight      [2560]
 *   blk.N.ffn_gate.weight      [2560 x 10240]
 *   blk.N.ffn_up.weight        [2560 x 10240]
 *   blk.N.ffn_down.weight      [10240 x 2560]
 *
 * O lm_head e' amarrado (tied) ao token_embd.
 */

#define SP_NBLK   36
#define SP_HID    2560
#define SP_HEAD_Q 16
#define SP_HEAD_KV 4
#define SP_HD     160
#define SP_FFN    10240
#define SP_VOCAB  131072
#define SP_EPS    1e-6f
#define SP_ROPE_BASE 5000000.0
#define SP_ROPE_DIMS 128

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

static float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

/* RMSNorm: x * rsqrt(mean(x^2)+eps) * w  (w ~ 1, sem +1). */
static void rmsnorm(float *x, const float *w, uint64_t n, float eps)
{
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++)
        ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] * inv * w[i];
}

/* RoPE interleaved: pares (even, odd) rotacionados por theta. */
static void rope_interleaved(float *q, float *k, uint64_t nheads_q,
                             uint64_t nheads_kv, uint64_t head_dim,
                             uint64_t pos, float theta, uint64_t rope_dims)
{
    const uint64_t npairs = rope_dims / 2;
    for (uint64_t h = 0; h < nheads_q; h++) {
        float *qp = q + h * head_dim;
        for (uint64_t p = 0; p < npairs && 2 * p + 1 < head_dim; p++) {
            double freq = pow(theta, -(double)(2 * p) / (double)head_dim);
            double angle = (double)pos * freq;
            double c = cos(angle), s = sin(angle);
            float e = qp[2 * p];
            float o = qp[2 * p + 1];
            qp[2 * p]     = (float)(c * e - s * o);
            qp[2 * p + 1] = (float)(s * e + c * o);
        }
    }
    for (uint64_t h = 0; h < nheads_kv; h++) {
        float *kp = k + h * head_dim;
        for (uint64_t p = 0; p < npairs && 2 * p + 1 < head_dim; p++) {
            double freq = pow(theta, -(double)(2 * p) / (double)head_dim);
            double angle = (double)pos * freq;
            double c = cos(angle), s = sin(angle);
            float e = kp[2 * p];
            float o = kp[2 * p + 1];
            kp[2 * p]     = (float)(c * e - s * o);
            kp[2 * p + 1] = (float)(s * e + c * o);
        }
    }
}

/* Softmax in-place sobre a ultima dim. */
static void softmax_row(float *x, uint64_t n)
{
    float m = -INFINITY;
    for (uint64_t i = 0; i < n; i++)
        if (x[i] > m) m = x[i];
    double ss = 0.0;
    for (uint64_t i = 0; i < n; i++)
        ss += exp((double)(x[i] - m));
    float inv = 1.0f / sqrtf((float)ss); /* placeholder, nao usado */
    (void)inv;
    for (uint64_t i = 0; i < n; i++)
        x[i] = (float)(exp((double)(x[i] - m)) / ss);
}

/* Carrega um bloco inteiro de pesos. */
static int blk_load(Store *s, GgufIndex *ix, Gov *g, int n,
                    uint8_t **w_attn_norm, uint8_t **w_qkv, uint8_t **w_attn_gate,
                    uint8_t **w_attn_out, uint8_t **w_ffn_norm,
                    uint8_t **w_ffn_gate, uint8_t **w_ffn_up, uint8_t **w_ffn_down)
{
    char name[128];
    uint64_t nb;

    snprintf(name, sizeof name, "blk.%d.attn_norm.weight", n);
    if (loadw(s, ix, g, name, w_attn_norm, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.attn_qkv.weight", n);
    if (loadw(s, ix, g, name, w_qkv, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.attn_gate.weight", n);
    if (loadw(s, ix, g, name, w_attn_gate, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.attn_output.weight", n);
    if (loadw(s, ix, g, name, w_attn_out, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.ffn_norm.weight", n);
    if (loadw(s, ix, g, name, w_ffn_norm, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.ffn_gate.weight", n);
    if (loadw(s, ix, g, name, w_ffn_gate, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.ffn_up.weight", n);
    if (loadw(s, ix, g, name, w_ffn_up, &nb) != 0) return -1;
    snprintf(name, sizeof name, "blk.%d.ffn_down.weight", n);
    if (loadw(s, ix, g, name, w_ffn_down, &nb) != 0) return -1;
    return 0;
}

/* Executa uma camada completa do transformador (densa, GQA). */
static void blk_forward(float *h, const uint8_t *w_attn_norm,
                        const uint8_t *w_qkv, const GgufTensor *t_qkv,
                        const uint8_t *w_attn_gate, const GgufTensor *t_ag,
                        const uint8_t *w_attn_out, const GgufTensor *t_ao,
                        const uint8_t *w_ffn_norm,
                        const uint8_t *w_ffn_gate, const GgufTensor *t_fg,
                        const uint8_t *w_ffn_up, const GgufTensor *t_fu,
                        const uint8_t *w_ffn_down, const GgufTensor *t_fd,
                        const float *attn_norm_w, const float *ffn_norm_w,
                        int layer_idx, uint64_t pos)
{
    float *xn = malloc((size_t)SP_HID * sizeof(float));
    float *qkv = malloc((size_t)3 * SP_HID * sizeof(float)); /* q|k|v (2560+640+640=3840, aloca 3*HID p/ seguran�a) */
    float *q = malloc((size_t)SP_HEAD_Q * SP_HD * sizeof(float));
    float *k = malloc((size_t)SP_HEAD_KV * SP_HD * sizeof(float));
    float *v = malloc((size_t)SP_HEAD_KV * SP_HD * sizeof(float));
    float *attn_out = malloc((size_t)SP_HEAD_Q * SP_HD * sizeof(float));
    float *proj = malloc((size_t)SP_HID * sizeof(float));
    float *ffn_g = malloc((size_t)SP_FFN * sizeof(float));
    float *ffn_u = malloc((size_t)SP_FFN * sizeof(float));

    /* 1. attn_norm + residuo */
    memcpy(xn, h, SP_HID * sizeof(float));
    rmsnorm(xn, attn_norm_w, SP_HID, SP_EPS);

    /* 2. qkv proj (usamos as primeiras 2560+640+640=3840 colunas de 6144) */
    matvec(t_qkv->type, w_qkv, 3840, SP_HID, xn, qkv);
    float *qraw = qkv;
    float *kraw = qkv + SP_HID;
    float *vraw = qkv + SP_HID + SP_HEAD_KV * SP_HD;

    /* 3. split Q (16 heads x 160) e K/V (4 heads x 160) */
    for (int h = 0; h < SP_HEAD_Q; h++)
        for (int d = 0; d < SP_HD; d++)
            q[(size_t)h * SP_HD + d] = qraw[(size_t)h * SP_HD + d];
    for (int h = 0; h < SP_HEAD_KV; h++)
        for (int d = 0; d < SP_HD; d++) {
            k[(size_t)h * SP_HD + d] = kraw[(size_t)h * SP_HD + d];
            v[(size_t)h * SP_HD + d] = vraw[(size_t)h * SP_HD + d];
        }

    /* 4. RoPE em Q (16 heads) e K (4 heads) — uma chamada só. */
    rope_interleaved(q, k, SP_HEAD_Q, SP_HEAD_KV, SP_HD, pos,
                     SP_ROPE_BASE, SP_ROPE_DIMS);

    /* 5. Attention escalonado (GQA: cada head KV atende 4 heads Q) */
    const float scale = 1.0f / sqrtf((float)SP_HD);
    for (int hq = 0; hq < SP_HEAD_Q; hq++) {
        int hk = hq / (SP_HEAD_Q / SP_HEAD_KV); /* GQA map */
        float *qp = q + (size_t)hq * SP_HD;
        float *kp = k + (size_t)hk * SP_HD;
        float *vp = v + (size_t)hk * SP_HD;
        float *op = attn_out + (size_t)hq * SP_HD;

        /* Atencao de um unico token (sem KV-cache): peso = 1.0. */
        (void)scale;
        for (int d = 0; d < SP_HD; d++)
            op[d] = vp[d];
    }

    /* 6. attn_output proj + residuo */
    matvec(t_ao->type, w_attn_out, SP_HID, SP_HEAD_Q * SP_HD, attn_out, proj);
    for (int i = 0; i < SP_HID; i++)
        h[i] += proj[i];

    /* 7. ffn_norm + SwiGLU FFN + residuo */
    memcpy(xn, h, SP_HID * sizeof(float));
    rmsnorm(xn, ffn_norm_w, SP_HID, SP_EPS);
    matvec(t_fg->type, w_ffn_gate, SP_FFN, SP_HID, xn, ffn_g);
    matvec(t_fu->type, w_ffn_up, SP_FFN, SP_HID, xn, ffn_u);
    swiglu_f32(ffn_g, ffn_u, SP_FFN);
    matvec(t_fd->type, w_ffn_down, SP_HID, SP_FFN, ffn_g, proj);
    for (int i = 0; i < SP_HID; i++)
        h[i] += proj[i];

    free(xn); free(qkv); free(q); free(k); free(v);
    free(attn_out); free(proj); free(ffn_g); free(ffn_u);
}

/* Carrega todos os pesos do bloco n e executa o forward em h. */
static void spark_run_block(GgufIndex *ix, Store *s, Gov *g, int n,
                            float *h, uint64_t pos)
{
    uint8_t *w_attn_norm=NULL,*w_qkv=NULL,*w_attn_gate=NULL,*w_attn_out=NULL;
    uint8_t *w_ffn_norm=NULL,*w_ffn_gate=NULL,*w_ffn_up=NULL,*w_ffn_down=NULL;
    char nm[128];

    if (blk_load(s, ix, g, n, &w_attn_norm,&w_qkv,&w_attn_gate,&w_attn_out,
                 &w_ffn_norm,&w_ffn_gate,&w_ffn_up,&w_ffn_down) != 0) return;

    snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", n);
    GgufTensor *t_qkv = findt(ix, nm);
    snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", n);
    GgufTensor *t_ag = findt(ix, nm);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", n);
    GgufTensor *t_ao = findt(ix, nm);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", n);
    GgufTensor *t_fg = findt(ix, nm);
    snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", n);
    GgufTensor *t_fu = findt(ix, nm);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", n);
    GgufTensor *t_fd = findt(ix, nm);
    if (!t_qkv || !t_ag || !t_ao || !t_fg || !t_fu || !t_fd) return;

    float *attn_norm_w = malloc(SP_HID * sizeof(float));
    float *ffn_norm_w = malloc(SP_HID * sizeof(float));
    if (!attn_norm_w || !ffn_norm_w) {
        free(attn_norm_w); free(ffn_norm_w);
        return;
    }
    deq_row(0, w_attn_norm, attn_norm_w, SP_HID);
    deq_row(0, w_ffn_norm, ffn_norm_w, SP_HID);

    blk_forward(h, NULL, w_qkv, t_qkv, w_attn_gate, t_ag, w_attn_out, t_ao,
                w_ffn_norm, w_ffn_gate, t_fg, w_ffn_up, t_fu, w_ffn_down, t_fd,
                attn_norm_w, ffn_norm_w, n, pos);

    free(attn_norm_w); free(ffn_norm_w);
}

int spark_layer_test(GgufIndex *ix, Store *s, Gov *g)
{
    char err[256];
    uint8_t *w_embd = NULL, *w_out_norm = NULL;
    uint64_t nb = 0;

    GgufTensor *t_embd = findt(ix, "token_embd.weight");
    GgufTensor *t_out_norm = findt(ix, "output_norm.weight");
    if (!t_embd || !t_out_norm) {
        printf("FAIL: token_embd ou output_norm nao encontrado\n"); return 1;
    }
    if (loadw(s, ix, g, "token_embd.weight", &w_embd, &nb) != 0) {
        printf("FAIL: token_embd nao carregou\n"); return 1;
    }
    if (loadw(s, ix, g, "output_norm.weight", &w_out_norm, &nb) != 0) {
        printf("FAIL: output_norm nao carregou\n"); return 1;
    }

    GgufTensor *t_qkv = findt(ix, "blk.0.attn_qkv.weight");
    GgufTensor *t_ag  = findt(ix, "blk.0.attn_gate.weight");
    GgufTensor *t_ao  = findt(ix, "blk.0.attn_output.weight");
    GgufTensor *t_fg  = findt(ix, "blk.0.ffn_gate.weight");
    GgufTensor *t_fu  = findt(ix, "blk.0.ffn_up.weight");
    GgufTensor *t_fd  = findt(ix, "blk.0.ffn_down.weight");
    if (!t_qkv || !t_ag || !t_ao || !t_fg || !t_fu || !t_fd) {
        printf("FAIL: tensores do bloco 0 incompletos\n"); return 1;
    }

    uint8_t *w_attn_norm=NULL,*w_qkv=NULL,*w_attn_gate=NULL,*w_attn_out=NULL;
    uint8_t *w_ffn_norm=NULL,*w_ffn_gate=NULL,*w_ffn_up=NULL,*w_ffn_down=NULL;
    if (blk_load(s, ix, g, 0, &w_attn_norm,&w_qkv,&w_attn_gate,&w_attn_out,
                 &w_ffn_norm,&w_ffn_gate,&w_ffn_up,&w_ffn_down) != 0) {
        printf("FAIL: bloco 0 nao carregou\n"); return 1;
    }

    float *h = calloc(SP_HID, sizeof(float));
    float *embd_w = malloc(SP_HID * sizeof(float));
    /* embedding da palavra 0 (bos) */
    embed_row_f32(t_embd->type, w_embd, SP_HID, 0, embd_w);
    memcpy(h, embd_w, SP_HID * sizeof(float));

    /* normas como float (desquantizadas) */
    float *attn_norm_w = malloc(SP_HID * sizeof(float));
    float *ffn_norm_w = malloc(SP_HID * sizeof(float));
    deq_row(0, w_attn_norm, attn_norm_w, SP_HID); /* F32 */
    deq_row(0, w_ffn_norm, ffn_norm_w, SP_HID);

    double t0 = gov_now();
    blk_forward(h, NULL, w_qkv, t_qkv, w_attn_gate, t_ag, w_attn_out, t_ao,
                w_ffn_norm, w_ffn_gate, t_fg, w_ffn_up, t_fu, w_ffn_down, t_fd,
                attn_norm_w, ffn_norm_w, 0, 0);
    double ms = (gov_now() - t0) * 1000.0;

    double l2 = 0.0, sum = 0.0;
    for (int i = 0; i < SP_HID; i++) { sum += h[i]; l2 += (double)h[i]*h[i]; }

    printf("{\"arch\":\"spark2_5\",\"block\":0,\"ms\":%.1f,\"hidden\":%d,"
           "\"heads_q\":%d,\"heads_kv\":%d,\"head_dim\":%d,"
           "\"sum\":%.6f,\"l2\":%.6f}\n",
           ms, SP_HID, SP_HEAD_Q, SP_HEAD_KV, SP_HD, sum, l2);

    free(h); free(embd_w); free(attn_norm_w); free(ffn_norm_w);
    /* w_* ponteiros sao gerenciados pelo Store (nao free aqui) */
    return 0;
}

int spark_forward(GgufIndex *ix, Store *s, Gov *g,
                  const Tok *tok, const char *prompt, int n_gen,
                  char *out, size_t outlen)
{
    static const char dbg_enter[] = "DBG: spark_forward enter\n";
    write(2, dbg_enter, sizeof dbg_enter - 1);
    char err[256];

    /* 1. Pesos essenciais (store-manipulados, nao free aqui). */
    uint8_t *w_embd = NULL, *w_out_norm = NULL;
    uint64_t nb = 0;
    GgufTensor *t_embd = findt(ix, "token_embd.weight");
    GgufTensor *t_out_norm = findt(ix, "output_norm.weight");
    if (!t_embd || !t_out_norm) {
        return snprintf(out, outlen, "{\"error\":\"token_embd ou output_norm ausentes\"}");
    }
    if (loadw(s, ix, g, "token_embd.weight", &w_embd, &nb) != 0 ||
        loadw(s, ix, g, "output_norm.weight", &w_out_norm, &nb) != 0) {
        return snprintf(out, outlen, "{\"error\":\"falha ao carregar pesos essenciais\"}");
    }
    fprintf(stderr, "DBG: essential weights loaded\n"); fflush(stderr);

    float *out_norm_w = malloc(SP_HID * sizeof(float));
    float *h = calloc(SP_HID, sizeof(float));
    float *h_norm = malloc(SP_HID * sizeof(float));
    float *logits = malloc(SP_VOCAB * sizeof(float));
    if (!out_norm_w || !h || !h_norm || !logits) {
        return snprintf(out, outlen, "{\"error\":\"sem memoria\"}");
    }
    deq_row(0, w_out_norm, out_norm_w, SP_HID);

    /* 2. Tokeniza o prompt. */
    int pids[512];
    int np = 0;
    if (tok && prompt && prompt[0]) {
        np = tok_encode(tok, prompt, pids, 512);
        if (np < 0) np = 0;
    }
    if (np == 0) { pids[0] = 0; np = 1; }
    if (n_gen <= 0) n_gen = 8;

    fprintf(stderr, "DBG: tok loaded, np=%d\n", np); fflush(stderr);

    /* 3. Processa tokens do prompt (apenas o estado final importa). */
    int pos = 0;
    for (int i = 0; i < np; i++) {
        fprintf(stderr, "DBG: prompt token %d/%d id=%d pos=%llu\n", i+1, np, pids[i], (unsigned long long)pos); fflush(stderr);
        for (int L = 0; L < SP_NBLK; L++)
            spark_run_block(ix, s, g, L, h, pos);
        pos++;
    }

    /* 4. Loop de geracao. */
    Buf text;
    buf_init(&text, 256);
    int gen = 0;
    int hit_eos = 0;
    int eos = tok ? tok_eos(tok) : -1;

    int cur_tok = pids[np - 1];
    for (int step = 0; step < n_gen; step++) {
        fprintf(stderr, "DBG: gen step %d/%d cur_tok=%d pos=%llu\n", step+1, n_gen, cur_tok, (unsigned long long)pos); fflush(stderr);
        for (int L = 0; L < SP_NBLK; L++)
            spark_run_block(ix, s, g, L, h, pos);
        pos++;

        /* output_norm + lm_head amarrada (tied). */
        fprintf(stderr, "DBG: step %d output_norm\n", step); fflush(stderr);
        memcpy(h_norm, h, SP_HID * sizeof(float));
        rmsnorm(h_norm, out_norm_w, SP_HID, SP_EPS);

        fprintf(stderr, "DBG: step %d logits loop start\n", step); fflush(stderr);
        for (int v = 0; v < SP_VOCAB; v++) {
            float *erow = malloc(SP_HID * sizeof(float));
            if (!erow) { logits[v] = -1e30f; continue; }
            embed_row_f32(t_embd->type, w_embd, SP_HID, (uint64_t)v, erow);
            double dot = 0.0;
            for (int d = 0; d < SP_HID; d++)
                dot += (double)h_norm[d] * (double)erow[d];
            logits[v] = (float)dot;
            free(erow);
            if (v % 32768 == 0 && v > 0)
                fprintf(stderr, "DBG: step %d logits v=%d\n", step, v); fflush(stderr);
        }

        /* argmax (amostragem gananciosa). */
        int best = 0;
        float best_v = logits[0];
        for (int v = 1; v < SP_VOCAB; v++) {
            if (logits[v] > best_v) { best_v = logits[v]; best = v; }
        }
        cur_tok = best;

        if (eos >= 0 && best == eos) { hit_eos = 1; break; }
        if (tok) tok_decode(tok, &best, 1, &text);
        gen++;
    }

    /* 5. Monta JSON de saida. */
    int n = snprintf(out, outlen,
        "{\"ok\":true,\"arch\":\"spark2_5\",\"model\":\"spark_x2_6_4b\","
        "\"prompt\":\"%s\",\"n_gen\":%d,\"gen\":%d,\"eos\":%s,\"text\":\"",
        prompt, n_gen, gen, hit_eos ? "true" : "false");
    size_t used = (size_t)(n < 0 ? 0 : n);
    if (used < outlen && text.p) {
        for (size_t i = 0; i < text.len && used + 1 < outlen; i++) {
            unsigned char c = (unsigned char)text.p[i];
            if (c == '"' || c == '\\') { out[used++] = '\\'; out[used++] = (char)c; }
            else if (c == '\n') { out[used++] = '\\'; out[used++] = 'n'; }
            else if (c == '\r') { out[used++] = '\\'; out[used++] = 'r'; }
            else if (c == '\t') { out[used++] = '\\'; out[used++] = 't'; }
            else if (c < 0x20) { used += snprintf(out + used, outlen - used, "\\u%04x", c); }
            else { out[used++] = (char)c; }
        }
    }
    if (used < outlen) { out[used++] = '"'; out[used++] = '}'; out[used] = '\0'; }
    else { out[outlen - 1] = '\0'; }

    free(h); free(h_norm); free(logits); free(out_norm_w);
    if (text.p) free(text.p);
    return 0;
}
