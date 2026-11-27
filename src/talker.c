#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define T_HIDDEN     1024
#define T_HEADS      16
#define T_KVHEADS    8
#define T_HEADDIM    128
#define T_INTER      3072
#define T_EPS        1e-6f
#define T_THETA      1000000.0f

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

int talker_layer_test(GgufIndex *ix, Store *s, Gov *g)
{
    const char *prefix = "talker.blk.0";
    char name[128];

    /* --- carrega pesos da camada 0 --- */
    uint8_t *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL;
    uint8_t *wg = NULL, *wu = NULL, *wd = NULL;
    uint64_t nbq, nbk, nbv, nbo, nbg, nbu, nbd;
    float *attn_norm = NULL, *q_norm = NULL, *k_norm = NULL, *ffn_norm = NULL;

    #define GETW(var, nbvar, suffix) do { \
        snprintf(name, sizeof name, "%s.%s", prefix, suffix); \
        if (loadw(s, ix, g, name, &var, &nbvar) != 0) { \
            printf("FAIL: tensor %s nao carregou\\n", name); \
            return 1; \
        } \
    } while (0)

    GETW(wq, nbq, "attn_q.weight");
    GETW(wk, nbk, "attn_k.weight");
    GETW(wv, nbv, "attn_v.weight");
    GETW(wo, nbo, "attn_output.weight");
    GETW(wg, nbg, "ffn_gate.weight");
    GETW(wu, nbu, "ffn_up.weight");
    GETW(wd, nbd, "ffn_down.weight");

    /* norms (F32) */
    {
        GgufTensor *tn;
        uint8_t *d; uint64_t nb;
        snprintf(name, sizeof name, "%s.attn_norm.weight", prefix);
        tn = findt(ix, name);
        if (!tn) { printf("FAIL: %s ausente\\n", name); return 1; }
        if (loadw(s, ix, g, name, &d, &nb) != 0) { printf("FAIL: %s\\n", name); return 1; }
        attn_norm = (float *)d; /* F32, sem copia */
        snprintf(name, sizeof name, "%s.attn_q_norm.weight", prefix);
        tn = findt(ix, name);
        if (!tn) { printf("FAIL: %s ausente\\n", name); return 1; }
        if (loadw(s, ix, g, name, &d, &nb) != 0) { printf("FAIL: %s\\n", name); return 1; }
        q_norm = (float *)d;
        snprintf(name, sizeof name, "%s.attn_k_norm.weight", prefix);
        tn = findt(ix, name);
        if (!tn) { printf("FAIL: %s ausente\\n", name); return 1; }
        if (loadw(s, ix, g, name, &d, &nb) != 0) { printf("FAIL: %s\\n", name); return 1; }
        k_norm = (float *)d;
        snprintf(name, sizeof name, "%s.ffn_norm.weight", prefix);
        tn = findt(ix, name);
        if (!tn) { printf("FAIL: %s ausente\\n", name); return 1; }
        if (loadw(s, ix, g, name, &d, &nb) != 0) { printf("FAIL: %s\\n", name); return 1; }
        ffn_norm = (float *)d;
    }

    /* --- buffers --- */
    float *x = calloc(T_HIDDEN, sizeof(float));
    float *res = calloc(T_HIDDEN, sizeof(float));
    float *xn = calloc(T_HIDDEN, sizeof(float));
    float *q = calloc(T_HEADS * T_HEADDIM, sizeof(float));
    float *k = calloc(T_KVHEADS * T_HEADDIM, sizeof(float));
    float *v = calloc(T_KVHEADS * T_HEADDIM, sizeof(float));
    float *attn = calloc(T_HEADS * T_HEADDIM, sizeof(float));
    float *ao = calloc(T_HIDDEN, sizeof(float));
    float *gate = calloc(T_INTER, sizeof(float));
    float *up = calloc(T_INTER, sizeof(float));
    float *ffnout = calloc(T_HIDDEN, sizeof(float));
    /* KV cache para 1 posicao */
    float *Kcache = calloc(T_KVHEADS * T_HEADDIM, sizeof(float));
    float *Vcache = calloc(T_KVHEADS * T_HEADDIM, sizeof(float));

    if (!x || !res || !xn || !q || !k || !v || !attn || !ao || !gate || !up ||
        !ffnout || !Kcache || !Vcache) {
        printf("FAIL: sem memoria\\n");
        return 1;
    }

    /* entrada dummy: senoide */ 
    for (int i = 0; i < T_HIDDEN; i++)
        x[i] = sinf((float)i * 0.01f) * 0.5f;

    int mrope[3] = {24, 20, 20};
    int pos3[3] = {0, 0, 0};

    double t0 = gov_now();

    /* residual */
    memcpy(res, x, T_HIDDEN * sizeof(float));

    /* attn norm */
    memcpy(xn, res, T_HIDDEN * sizeof(float));
    rmsnorm_f32(xn, attn_norm, T_HIDDEN, T_EPS);

    /* projeções */
    GgufTensor *tq = findt(ix, "talker.blk.0.attn_q.weight");
    GgufTensor *tk = findt(ix, "talker.blk.0.attn_k.weight");
    GgufTensor *tv = findt(ix, "talker.blk.0.attn_v.weight");
    GgufTensor *to = findt(ix, "talker.blk.0.attn_output.weight");
    GgufTensor *tg = findt(ix, "talker.blk.0.ffn_gate.weight");
    GgufTensor *tu = findt(ix, "talker.blk.0.ffn_up.weight");
    GgufTensor *td = findt(ix, "talker.blk.0.ffn_down.weight");

    matvec(tq->type, wq, tq->dims[1], tq->dims[0], xn, q);
    matvec(tk->type, wk, tk->dims[1], tk->dims[0], xn, k);
    matvec(tv->type, wv, tv->dims[1], tv->dims[0], xn, v);

    /* q/k norm por cabeça */
    for (int h = 0; h < T_HEADS; h++)
        rmsnorm_f32(q + h * T_HEADDIM, q_norm, T_HEADDIM, T_EPS);
    for (int h = 0; h < T_KVHEADS; h++)
        rmsnorm_f32(k + h * T_HEADDIM, k_norm, T_HEADDIM, T_EPS);

    /* RoPE mRoPE */
    rope_mrope_f32(q, k, T_HEADS, T_KVHEADS, T_HEADDIM, pos3, T_THETA, mrope);

    /* armazena no cache (pos 0) */
    memcpy(Kcache, k, T_KVHEADS * T_HEADDIM * sizeof(float));
    memcpy(Vcache, v, T_KVHEADS * T_HEADDIM * sizeof(float));

    /* attention: 1 posicao no cache -> softmax trivial, saida = V */
    for (int h = 0; h < T_HEADS; h++) {
        int kvh = h / (T_HEADS / T_KVHEADS);
        float *vh = Vcache + kvh * T_HEADDIM;
        float *oh = attn + h * T_HEADDIM;
        for (int d = 0; d < T_HEADDIM; d++)
            oh[d] = vh[d];
    }

    /* output projection */
    matvec(to->type, wo, to->dims[1], to->dims[0], attn, ao);

    /* residual */
    for (int i = 0; i < T_HIDDEN; i++)
        x[i] = res[i] + ao[i];

    /* ffn */
    memcpy(res, x, T_HIDDEN * sizeof(float));
    memcpy(xn, x, T_HIDDEN * sizeof(float));
    rmsnorm_f32(xn, ffn_norm, T_HIDDEN, T_EPS);

    matvec(tg->type, wg, tg->dims[1], tg->dims[0], xn, gate);
    matvec(tu->type, wu, tu->dims[1], tu->dims[0], xn, up);
    swiglu_f32(gate, up, T_INTER);
    matvec(td->type, wd, td->dims[1], td->dims[0], gate, ffnout);

    for (int i = 0; i < T_HIDDEN; i++)
        x[i] = res[i] + ffnout[i];

    double ms = (gov_now() - t0) * 1000.0;

    /* finiteness check */
    int finite = 1;
    double sum = 0.0, l2 = 0.0;
    for (int i = 0; i < T_HIDDEN; i++) {
        if (!isfinite(x[i])) { finite = 0; break; }
        sum += x[i];
        l2 += (double)x[i] * x[i];
    }

    printf("{\"layer\":0,\"ms\":%.1f,\"finite\":%s,\"x0\":%.6f,\"x1\":%.6f,"
           "\"x2\":%.6f,\"x3\":%.6f,\"sum\":%.6f,\"l2\":%.6f}\\n",
           ms, finite ? "true" : "false", x[0], x[1], x[2], x[3], sum, l2);

    /* cleanup (nao libera pesos do store; apenas buffers) */
    free(x); free(res); free(xn); free(q); free(k); free(v);
    free(attn); free(ao); free(gate); free(up); free(ffnout);
    free(Kcache); free(Vcache);

    #undef GETW
    return finite ? 0 : 1;
}

/* ================================================================== */
/* Talker: geracao autoregressiva com cache KV crescente.               */
/* ================================================================== */

#define TG_NLAYERS 28
#define TG_MAXSEQ  128

typedef struct {
    GgufIndex *ix;
    Store     *store;
    Gov       *gov;

    /* pesos por camada */
    uint8_t *wq[TG_NLAYERS], *wk[TG_NLAYERS], *wv[TG_NLAYERS], *wo[TG_NLAYERS];
    uint8_t *wg[TG_NLAYERS], *wu[TG_NLAYERS], *wd[TG_NLAYERS];
    float   *attn_norm[TG_NLAYERS], *q_norm[TG_NLAYERS], *k_norm[TG_NLAYERS], *ffn_norm[TG_NLAYERS];

    /* saida */
    float   *output_norm;
    uint8_t *output_w;

    /* embeddings */
    uint8_t *tok_embd;       /* codec: 1024 x 3072 */
    uint8_t *tok_embd_text;  /* text:  2048 x 151936 */
    uint8_t *text_proj_fc1; float *text_proj_fc1_b;
    uint8_t *text_proj_fc2; float *text_proj_fc2_b;

    /* cache KV */
    int      seq_len;
    float   *Kc[TG_NLAYERS];
    float   *Vc[TG_NLAYERS];
    float   *logits; /* 3072 */
    float   *scores; /* TG_MAXSEQ */
} TG;

static int tg_load_layer(TG *T, int L)
{
    char buf[128];
    #define LOADW(arr, suffix) do { \
        snprintf(buf, sizeof buf, "talker.blk.%d.%s", L, suffix); \
        uint64_t nb = 0; \
        if (store_get(T->store, T->ix, buf, T->gov, &arr[L], &nb, \
                      (char[256]){0}, 256) != 0) { \
            /* retry with err buffer */ \
        } \
    } while (0)
    /* Pesos quantizados: store_get com buffer de erro real */
    char err[256];
    #undef LOADW
    #define LOADW(arr, suffix) do { \
        snprintf(buf, sizeof buf, "talker.blk.%d.%s", L, suffix); \
        uint64_t nb = 0; \
        if (store_get(T->store, T->ix, buf, T->gov, &arr[L], &nb, err, sizeof err) != 0) { \
            fprintf(stderr, "tg: %s\n", err); \
            return -1; \
        } \
    } while (0)

    LOADW(T->wq, "attn_q.weight");
    LOADW(T->wk, "attn_k.weight");
    LOADW(T->wv, "attn_v.weight");
    LOADW(T->wo, "attn_output.weight");
    LOADW(T->wg, "ffn_gate.weight");
    LOADW(T->wu, "ffn_up.weight");
    LOADW(T->wd, "ffn_down.weight");

    /* norms F32: carrega e interpreta como float* */
    #define LOADN(arr, suffix) do { \
        snprintf(buf, sizeof buf, "talker.blk.%d.%s", L, suffix); \
        uint8_t *d = NULL; uint64_t nb = 0; \
        if (store_get(T->store, T->ix, buf, T->gov, &d, &nb, err, sizeof err) != 0) { \
            fprintf(stderr, "tg: %s\n", err); return -1; \
        } \
        arr[L] = (float *)d; \
    } while (0)
    LOADN(T->attn_norm, "attn_norm.weight");
    LOADN(T->q_norm,    "attn_q_norm.weight");
    LOADN(T->k_norm,    "attn_k_norm.weight");
    LOADN(T->ffn_norm,  "ffn_norm.weight");
    #undef LOADW
    #undef LOADN
    return 0;
}

static int tg_init(TG *T, GgufIndex *ix, Store *s, Gov *g)
{
    memset(T, 0, sizeof *T);
    T->ix = ix; T->store = s; T->gov = g;

    for (int L = 0; L < TG_NLAYERS; L++) {
        if (tg_load_layer(T, L) != 0)
            return -1;
        T->Kc[L] = calloc(TG_MAXSEQ * T_KVHEADS * T_HEADDIM, sizeof(float));
        T->Vc[L] = calloc(TG_MAXSEQ * T_KVHEADS * T_HEADDIM, sizeof(float));
        if (!T->Kc[L] || !T->Vc[L])
            return -1;
    }

    /* output norm + weight */
    {
        char err[256];
        uint8_t *d = NULL; uint64_t nb = 0;
        if (store_get(s, ix, "talker.output_norm.weight", g, &d, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        T->output_norm = (float *)d;
        if (store_get(s, ix, "talker.output.weight", g, &T->output_w, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
    }

    /* embeddings */
    {
        char err[256]; uint64_t nb = 0;
        if (store_get(s, ix, "talker.token_embd.weight", g, &T->tok_embd, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        if (store_get(s, ix, "talker.token_embd_text.weight", g, &T->tok_embd_text, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        /* text_proj */
        if (store_get(s, ix, "talker.text_proj.fc1.weight", g, &T->text_proj_fc1, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        uint8_t *d = NULL;
        if (store_get(s, ix, "talker.text_proj.fc1.bias", g, &d, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        T->text_proj_fc1_b = (float *)d;
        if (store_get(s, ix, "talker.text_proj.fc2.weight", g, &T->text_proj_fc2, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        if (store_get(s, ix, "talker.text_proj.fc2.bias", g, &d, &nb, err, sizeof err) != 0) {
            fprintf(stderr, "tg: %s\n", err); return -1;
        }
        T->text_proj_fc2_b = (float *)d;
    }

    T->logits = calloc(3072, sizeof(float));
    T->scores = calloc(TG_MAXSEQ, sizeof(float));
    T->seq_len = 0;
    if (!T->logits || !T->scores)
        return -1;
    return 0;
}

static void tg_free(TG *T)
{
    for (int L = 0; L < TG_NLAYERS; L++) {
        free(T->Kc[L]);
        free(T->Vc[L]);
    }
    free(T->logits);
    free(T->scores);
    /* pesos pertencem ao store; nao liberar aqui */
}

/* forward de um token na posicao pos; preenche T->logits */
static void tg_forward_one(TG *T, const float *x_in, int pos)
{
    /* x: hidden de entrada (1024) */
    float x[T_HIDDEN];
    float res[T_HIDDEN];
    float xn[T_HIDDEN];
    float q[T_HEADS * T_HEADDIM];
    float k[T_KVHEADS * T_HEADDIM];
    float v[T_KVHEADS * T_HEADDIM];
    float attn[T_HEADS * T_HEADDIM];
    float ao[T_HIDDEN];
    float gate[T_INTER];
    float up[T_INTER];
    float ffnout[T_HIDDEN];

    memcpy(x, x_in, T_HIDDEN * sizeof(float));

    int mrope[3] = {24, 20, 20};
    int pos3[3] = {pos, pos, pos};

    for (int L = 0; L < TG_NLAYERS; L++) {
        /* residual */
        memcpy(res, x, T_HIDDEN * sizeof(float));

        /* attn norm */
        memcpy(xn, x, T_HIDDEN * sizeof(float));
        rmsnorm_f32(xn, T->attn_norm[L], T_HIDDEN, T_EPS);

        /* projecoes */
        /* dims conhecidos: q 1024->2048, k/v 1024->1024, o 2048->1024 */
        matvec(12, T->wq[L], 2048, 1024, xn, q);   /* Q4_K */
        matvec(12, T->wk[L], 1024, 1024, xn, k);
        matvec(12, T->wv[L], 1024, 1024, xn, v);

        /* q/k norm por cabeca */
        for (int h = 0; h < T_HEADS; h++)
            rmsnorm_f32(q + h * T_HEADDIM, T->q_norm[L], T_HEADDIM, T_EPS);
        for (int h = 0; h < T_KVHEADS; h++)
            rmsnorm_f32(k + h * T_HEADDIM, T->k_norm[L], T_HEADDIM, T_EPS);

        /* RoPE */
        rope_mrope_f32(q, k, T_HEADS, T_KVHEADS, T_HEADDIM, pos3, T_THETA, mrope);

        /* armazena no cache */
        memcpy(T->Kc[L] + pos * T_KVHEADS * T_HEADDIM, k,
               T_KVHEADS * T_HEADDIM * sizeof(float));
        memcpy(T->Vc[L] + pos * T_KVHEADS * T_HEADDIM, v,
               T_KVHEADS * T_HEADDIM * sizeof(float));

        /* attention sobre 0..pos */
        const float scale = 1.0f / sqrtf((float)T_HEADDIM);
        for (int h = 0; h < T_HEADS; h++) {
            int kvh = h / (T_HEADS / T_KVHEADS);
            float *qh = q + h * T_HEADDIM;
            float *oh = attn + h * T_HEADDIM;
            /* scores */
            int npos = pos + 1;
            float mx = -1e9f;
            for (int p = 0; p < npos; p++) {
                float *kh = T->Kc[L] + p * T_KVHEADS * T_HEADDIM + kvh * T_HEADDIM;
                double sc = 0.0;
                for (int d = 0; d < T_HEADDIM; d++)
                    sc += (double)qh[d] * (double)kh[d];
                T->scores[p] = (float)(sc * scale);
                if (T->scores[p] > mx) mx = T->scores[p];
            }
            /* softmax */
            double sum = 0.0;
            for (int p = 0; p < npos; p++) {
                T->scores[p] = expf(T->scores[p] - mx);
                sum += T->scores[p];
            }
            for (int p = 0; p < npos; p++)
                T->scores[p] = (float)(T->scores[p] / sum);
            /* saida */
            for (int d = 0; d < T_HEADDIM; d++) {
                double acc = 0.0;
                for (int p = 0; p < npos; p++) {
                    float *vh = T->Vc[L] + p * T_KVHEADS * T_HEADDIM + kvh * T_HEADDIM;
                    acc += T->scores[p] * vh[d];
                }
                oh[d] = (float)acc;
            }
        }

        /* output projection: 2048 -> 1024 */
        matvec(12, T->wo[L], 1024, 2048, attn, ao);

        for (int i = 0; i < T_HIDDEN; i++)
            x[i] = res[i] + ao[i];

        /* ffn */
        memcpy(res, x, T_HIDDEN * sizeof(float));
        memcpy(xn, x, T_HIDDEN * sizeof(float));
        rmsnorm_f32(xn, T->ffn_norm[L], T_HIDDEN, T_EPS);

        matvec(12, T->wg[L], 3072, 1024, xn, gate);
        matvec(12, T->wu[L], 3072, 1024, xn, up);
        swiglu_f32(gate, up, T_INTER);
        matvec(12, T->wd[L], 1024, 3072, gate, ffnout);

        for (int i = 0; i < T_HIDDEN; i++)
            x[i] = res[i] + ffnout[i];
    }

    /* output norm + projection para vocab 3072 */
    rmsnorm_f32(x, T->output_norm, T_HIDDEN, T_EPS);
    matvec(12, T->output_w, 3072, 1024, x, T->logits);
}

/* gera n tokens a partir do token inicial `start_tok` (codec) */
static void tg_generate(TG *T, int start_tok, int n)
{
    int tok = start_tok;
    printf("{\"start\":%d,\"generated\":[", tok);
    for (int step = 0; step < n; step++) {
        /* embedding do token atual */
        float x[T_HIDDEN];
        embed_row_f32(12, T->tok_embd, T_HIDDEN, (uint64_t)tok, x);
        /* forward */
        tg_forward_one(T, x, T->seq_len);
        T->seq_len++;
        /* argmax */
        int best = 0; float bv = T->logits[0];
        for (int i = 1; i < 3072; i++)
            if (T->logits[i] > bv) { bv = T->logits[i]; best = i; }
        tok = best;
        printf("%s%d", step ? "," : "", tok);
    }
    printf("],\"final_seq_len\":%d}\n", T->seq_len);
}

int talker_generate_test(GgufIndex *ix, Store *s, Gov *g)
{
    TG T;
    if (tg_init(&T, ix, s, g) != 0) {
        tg_free(&T);
        return 1;
    }
    /* codec BOS = 2149 */
    double t0 = gov_now();
    tg_generate(&T, 2149, 8);
    double ms = (gov_now() - t0) * 1000.0;
    fprintf(stderr, "geracao: %.1f ms total (%.1f ms/token)\n", ms, ms / 8.0);
    tg_free(&T);
    return 0;
}
