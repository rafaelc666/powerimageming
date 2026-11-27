#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Talker do Qwen3-TTS 1.7B (VoiceDesign), lido direto de safetensors BF16.
 *
 * Diferencas em relacao ao talker do 0.6B (talker.c):
 *   - dimensoes em tempo de execucao (hidden 2048, inter 6144, 28 camadas)
 *   - pesos BF16 no mmap, convertidos durante o matvec (sem desquantizar
 *     o arquivo inteiro, que gastaria 7 GB em float)
 *   - nomes HF: talker.model.layers.N.self_attn.q_proj.weight, etc.
 */

#define T17_MAXL   64
#define T17_MAXSEQ 256

typedef struct {
    SafIndex ix;

    int H;    /* hidden  (2048) */
    int I;    /* ffn     (6144) */
    int NH;   /* cabecas q      (16)  */
    int NKV;  /* cabecas kv     (8)   */
    int HD;   /* dim da cabeca  (128) */
    int NL;   /* camadas        (28)  */
    int V;    /* vocab codec    (3072)*/

    const uint8_t *wq[T17_MAXL], *wk[T17_MAXL], *wv[T17_MAXL], *wo[T17_MAXL];
    const uint8_t *wg[T17_MAXL], *wu[T17_MAXL], *wd[T17_MAXL];
    float *an[T17_MAXL], *qn[T17_MAXL], *kn[T17_MAXL], *fn[T17_MAXL];

    float *out_norm;
    const uint8_t *head; /* talker.codec_head.weight  [V, H] */
    const uint8_t *emb;  /* talker.model.codec_embedding     [V, H] */

    float *Kc[T17_MAXL], *Vc[T17_MAXL];

    /* buffers de trabalho */
    float *x, *xn, *res, *q, *k, *v, *attn, *ao, *gate, *up, *ff;
    float *logits, *scores;

    int seq_len;
} T17;

/* ------------------------------------------------------------------ */

static void mv_bf16(const uint8_t *W, int rows, int cols, const float *x,
                    float *y)
{
    const uint16_t *w = (const uint16_t *)W;
    for (int r = 0; r < rows; r++) {
        const uint16_t *row = w + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++)
            acc += saf_bf16_to_f32(row[c]) * x[c];
        y[r] = acc;
    }
}

static void row_bf16(const uint8_t *T, int cols, int idx, float *dst)
{
    const uint16_t *t = (const uint16_t *)T + (size_t)idx * (size_t)cols;
    for (int c = 0; c < cols; c++)
        dst[c] = saf_bf16_to_f32(t[c]);
}

/* ------------------------------------------------------------------ */

static int need(SafIndex *ix, const char *name, SafTensor **out)
{
    SafTensor *t = saf_find(ix, name);
    if (!t) {
        fprintf(stderr, "t17: tensor ausente: %s\n", name);
        return -1;
    }
    if (t->dtype != SAF_BF16 && t->dtype != SAF_F16 && t->dtype != SAF_F32) {
        fprintf(stderr, "t17: dtype nao suportado em %s (%s)\n", name,
                saf_dtype_name(t->dtype));
        return -1;
    }
    *out = t;
    return 0;
}

static int need_layer(SafIndex *ix, int L, const char *suffix, SafTensor **out)
{
    char buf[160];
    snprintf(buf, sizeof buf, "talker.model.layers.%d.%s", L, suffix);
    return need(ix, buf, out);
}

static int load_all(T17 *T, const char *path)
{
    char err[256];
    if (saf_load(&T->ix, path, err, sizeof err) != 0) {
        fprintf(stderr, "t17: %s\n", err);
        return -1;
    }
    SafIndex *ix = &T->ix;
    if (ix->n_t < 300) {
        fprintf(stderr, "t17: arquivo com %llu tensores, parece incompleto\n",
                (unsigned long long)ix->n_t);
        return -1;
    }

    SafTensor *t = NULL;
    if (need_layer(ix, 0, "self_attn.q_proj.weight", &t) != 0)
        return -1;
    T->NH = (int)t->dims[0] / 128;
    T->H = (int)t->dims[1];
    if (need_layer(ix, 0, "self_attn.k_proj.weight", &t) != 0)
        return -1;
    T->NKV = (int)t->dims[0] / 128;
    T->HD = 128;
    if (need_layer(ix, 0, "mlp.gate_proj.weight", &t) != 0)
        return -1;
    T->I = (int)t->dims[0];
    if (need(ix, "talker.codec_head.weight", &t) != 0)
        return -1;
    T->V = (int)t->dims[0];
    if ((int)t->dims[1] != T->H) {
        fprintf(stderr, "t17: codec_head com hidden %llu != %d\n",
                (unsigned long long)t->dims[1], T->H);
        return -1;
    }

    int nl = 0;
    while (nl < T17_MAXL) {
        char buf[160];
        snprintf(buf, sizeof buf, "talker.model.layers.%d.input_layernorm.weight",
                 nl);
        if (!saf_find(ix, buf))
            break;
        nl++;
    }
    T->NL = nl;
    if (T->NL == 0) {
        fprintf(stderr, "t17: nenhuma camada encontrada\n");
        return -1;
    }

    for (int L = 0; L < T->NL; L++) {
        SafTensor *s = NULL;
        if (need_layer(ix, L, "self_attn.q_proj.weight", &s) != 0) return -1;
        T->wq[L] = saf_data(ix, s);
        if (need_layer(ix, L, "self_attn.k_proj.weight", &s) != 0) return -1;
        T->wk[L] = saf_data(ix, s);
        if (need_layer(ix, L, "self_attn.v_proj.weight", &s) != 0) return -1;
        T->wv[L] = saf_data(ix, s);
        if (need_layer(ix, L, "self_attn.o_proj.weight", &s) != 0) return -1;
        T->wo[L] = saf_data(ix, s);
        if (need_layer(ix, L, "mlp.gate_proj.weight", &s) != 0) return -1;
        T->wg[L] = saf_data(ix, s);
        if (need_layer(ix, L, "mlp.up_proj.weight", &s) != 0) return -1;
        T->wu[L] = saf_data(ix, s);
        if (need_layer(ix, L, "mlp.down_proj.weight", &s) != 0) return -1;
        T->wd[L] = saf_data(ix, s);

        if (need_layer(ix, L, "input_layernorm.weight", &s) != 0) return -1;
        if (saf_get_f32(ix, s->name, &T->an[L], NULL, err, sizeof err) != 0) {
            fprintf(stderr, "t17: %s\n", err); return -1;
        }
        if (need_layer(ix, L, "post_attention_layernorm.weight", &s) != 0) return -1;
        if (saf_get_f32(ix, s->name, &T->fn[L], NULL, err, sizeof err) != 0) {
            fprintf(stderr, "t17: %s\n", err); return -1;
        }
        if (need_layer(ix, L, "self_attn.q_norm.weight", &s) != 0) return -1;
        if (saf_get_f32(ix, s->name, &T->qn[L], NULL, err, sizeof err) != 0) {
            fprintf(stderr, "t17: %s\n", err); return -1;
        }
        if (need_layer(ix, L, "self_attn.k_norm.weight", &s) != 0) return -1;
        if (saf_get_f32(ix, s->name, &T->kn[L], NULL, err, sizeof err) != 0) {
            fprintf(stderr, "t17: %s\n", err); return -1;
        }
    }

    SafTensor *s = NULL;
    if (need(ix, "talker.model.norm.weight", &s) != 0) return -1;
    if (saf_get_f32(ix, s->name, &T->out_norm, NULL, err, sizeof err) != 0) {
        fprintf(stderr, "t17: %s\n", err); return -1;
    }
    if (need(ix, "talker.codec_head.weight", &s) != 0) return -1;
    T->head = saf_data(ix, s);
    if (need(ix, "talker.model.codec_embedding.weight", &s) != 0) return -1;
    T->emb = saf_data(ix, s);
    return 0;
}

static int alloc_buffers(T17 *T)
{
    size_t H = (size_t)T->H, I = (size_t)T->I;
    T->x = calloc(H, sizeof(float));
    T->xn = calloc(H, sizeof(float));
    T->res = calloc(H, sizeof(float));
    T->q = calloc((size_t)T->NH * T->HD, sizeof(float));
    T->k = calloc((size_t)T->NKV * T->HD, sizeof(float));
    T->v = calloc((size_t)T->NKV * T->HD, sizeof(float));
    T->attn = calloc((size_t)T->NH * T->HD, sizeof(float));
    T->ao = calloc(H, sizeof(float));
    T->gate = calloc(I, sizeof(float));
    T->up = calloc(I, sizeof(float));
    T->ff = calloc(H, sizeof(float));
    T->logits = calloc((size_t)T->V, sizeof(float));
    T->scores = calloc(T17_MAXSEQ, sizeof(float));
    if (!T->x || !T->xn || !T->res || !T->q || !T->k || !T->v || !T->attn ||
        !T->ao || !T->gate || !T->up || !T->ff || !T->logits || !T->scores)
        return -1;
    for (int L = 0; L < T->NL; L++) {
        size_t n = (size_t)T17_MAXSEQ * T->NKV * T->HD;
        T->Kc[L] = calloc(n, sizeof(float));
        T->Vc[L] = calloc(n, sizeof(float));
        if (!T->Kc[L] || !T->Vc[L])
            return -1;
    }
    return 0;
}

static void free_all(T17 *T)
{
    for (int L = 0; L < T17_MAXL; L++) {
        free(T->Kc[L]);
        free(T->Vc[L]);
        free(T->an[L]);
        free(T->qn[L]);
        free(T->kn[L]);
        free(T->fn[L]);
    }
    free(T->out_norm);
    free(T->x); free(T->xn); free(T->res);
    free(T->q); free(T->k); free(T->v); free(T->attn); free(T->ao);
    free(T->gate); free(T->up); free(T->ff);
    free(T->logits); free(T->scores);
    if (T->ix.map)
        saf_free(&T->ix);
}

/* ------------------------------------------------------------------ */

static void forward_one(T17 *T, const float *x_in, int pos)
{
    const int H = T->H, NH = T->NH, NKV = T->NKV, HD = T->HD;
    const int qd = NH * HD, kd = NKV * HD;
    const float eps = 1e-6f, theta = 1000000.0f;
    int mrope[3] = { 24, 20, 20 };
    int pos3[3] = { pos, pos, pos };

    memcpy(T->x, x_in, (size_t)H * sizeof(float));

    for (int L = 0; L < T->NL; L++) {
        memcpy(T->res, T->x, (size_t)H * sizeof(float));
        memcpy(T->xn, T->x, (size_t)H * sizeof(float));
        rmsnorm_f32(T->xn, T->an[L], H, eps);

        mv_bf16(T->wq[L], qd, H, T->xn, T->q);
        mv_bf16(T->wk[L], kd, H, T->xn, T->k);
        mv_bf16(T->wv[L], kd, H, T->xn, T->v);

        for (int h = 0; h < NH; h++)
            rmsnorm_f32(T->q + h * HD, T->qn[L], HD, eps);
        for (int h = 0; h < NKV; h++)
            rmsnorm_f32(T->k + h * HD, T->kn[L], HD, eps);

        rope_mrope_f32(T->q, T->k, NH, NKV, HD, pos3, theta, mrope);

        {
            size_t off = (size_t)pos * NKV * HD;
            memcpy(T->Kc[L] + off, T->k, (size_t)kd * sizeof(float));
            memcpy(T->Vc[L] + off, T->v, (size_t)kd * sizeof(float));
        }

        const float scale = 1.0f / sqrtf((float)HD);
        for (int h = 0; h < NH; h++) {
            int kvh = h / (NH / NKV);
            float *qh = T->q + h * HD;
            float *oh = T->attn + h * HD;
            int npos = pos + 1;
            float mx = -1e30f;
            for (int p = 0; p < npos; p++) {
                const float *kh = T->Kc[L] + (size_t)p * NKV * HD + kvh * HD;
                float sc = 0.0f;
                for (int d = 0; d < HD; d++)
                    sc += qh[d] * kh[d];
                T->scores[p] = sc * scale;
                if (T->scores[p] > mx)
                    mx = T->scores[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < npos; p++) {
                T->scores[p] = expf(T->scores[p] - mx);
                sum += T->scores[p];
            }
            for (int p = 0; p < npos; p++)
                T->scores[p] /= sum;
            for (int d = 0; d < HD; d++) {
                float acc = 0.0f;
                for (int p = 0; p < npos; p++) {
                    const float *vh = T->Vc[L] + (size_t)p * NKV * HD + kvh * HD;
                    acc += T->scores[p] * vh[d];
                }
                oh[d] = acc;
            }
        }

        mv_bf16(T->wo[L], H, qd, T->attn, T->ao);
        for (int i = 0; i < H; i++)
            T->x[i] = T->res[i] + T->ao[i];

        memcpy(T->res, T->x, (size_t)H * sizeof(float));
        memcpy(T->xn, T->x, (size_t)H * sizeof(float));
        rmsnorm_f32(T->xn, T->fn[L], H, eps);

        mv_bf16(T->wg[L], T->I, H, T->xn, T->gate);
        mv_bf16(T->wu[L], T->I, H, T->xn, T->up);
        swiglu_f32(T->gate, T->up, T->I);
        mv_bf16(T->wd[L], H, T->I, T->gate, T->ff);

        for (int i = 0; i < H; i++)
            T->x[i] = T->res[i] + T->ff[i];
    }

    rmsnorm_f32(T->x, T->out_norm, H, eps);
    mv_bf16(T->head, T->V, H, T->x, T->logits);
}

int talker17_generate_test(const char *path, int n_gen)
{
    T17 *T = calloc(1, sizeof(T17));
    if (!T)
        return 1;
    if (load_all(T, path) != 0) {
        free_all(T);
        free(T);
        return 1;
    }
    if (alloc_buffers(T) != 0) {
        fprintf(stderr, "t17: sem memoria para buffers\n");
        free_all(T);
        free(T);
        return 1;
    }
    if (n_gen <= 0)
        n_gen = 8;

    fprintf(stderr,
            "t17: hidden=%d inter=%d cabecas=%d/%d cab_dim=%d camadas=%d vocab=%d "
            "tensores=%llu\n",
            T->H, T->I, T->NH, T->NKV, T->HD, T->NL, T->V,
            (unsigned long long)T->ix.n_t);

    int tok = 2149; /* codec BOS, mesmo do 0.6B */
    double t0 = gov_now();
    int finite = 1;
    printf("{\"model\":\"qwen3-tts-1.7b\",\"start\":%d,\"generated\":[", tok);
    for (int step = 0; step < n_gen; step++) {
        row_bf16(T->emb, T->H, tok, T->x);
        forward_one(T, T->x, T->seq_len);
        T->seq_len++;

        int best = 0;
        float bv = T->logits[0];
        for (int i = 1; i < T->V; i++)
            if (T->logits[i] > bv) {
                bv = T->logits[i];
                best = i;
            }
        if (!isfinite(bv)) {
            finite = 0;
            break;
        }
        tok = best;
        printf("%s%d", step ? "," : "", tok);
        fflush(stdout);
    }
    double ms = (gov_now() - t0) * 1000.0;
    printf("],\"final_seq_len\":%d,\"finite\":%s}\n", T->seq_len,
           finite ? "true" : "false");
    fprintf(stderr, "t17: %.1f ms total (%.1f ms/token)\n", ms,
            ms / (double)(n_gen > 0 ? n_gen : 1));

    free_all(T);
    free(T);
    return finite ? 0 : 1;
}
