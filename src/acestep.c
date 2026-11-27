#define _GNU_SOURCE
#include "motor.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

/* Progresso observavel: o servidor instala um hook para reportar estagio e
 * passo; a CLI e os testes deixam NULL (custo zero). */
static void (*g_prog_fn)(void *ud, const char *stage, int step, int total);
static void *g_prog_ud;

void acestep_set_progress(void (*fn)(void *, const char *, int, int), void *ud)
{
    g_prog_fn = fn;
    g_prog_ud = ud;
}

static void ac_prog(const char *stage, int step, int total)
{
    if (g_prog_fn)
        g_prog_fn(g_prog_ud, stage, step, total);
}

/*
 * ACE-Step v1.5 XL turbo — texto -> musica, em C puro.
 *
 * Cadeia (fiel a ACE-Step-1.5/acestep/models/xl_turbo/
 * modeling_acestep_v15_xl_turbo.py):
 *
 *   prompt  --(Qwen3-Embedding 0.6B, causal, 28 camadas)--> 1024
 *           --text_projector--> 2048
 *   letra   --embed_tokens(1024)--> lyric_encoder (8 camadas, 2048)
 *   timbre  --silence_latent[:750]--> timbre_encoder (4 camadas + CLS)
 *   condicao = [letra ; timbre ; texto]  (cross-attention do DiT)
 *
 *   contexto = [silence_latent[:T] (64) ; chunk_mask (64)] = 128
 *   ruido    = N(0,1) em [T,64]
 *   loop (8 passos, shift=3, Euler):
 *       v = DiT([contexto ; x_t])           # 32 camadas, 2560, adaLN
 *       x_{t+1} = x_t - v * dt              # ultimo passo: x0 = x_t - v*t
 *   VAE (AutoencoderOobleck, 25 Hz -> 48 kHz estéreo) --> WAV
 *
 * Tudo lido direto do mmap dos GGUFs; sem cópia de pesos.
 */

/* ---------------- dimensoes (config.json / KV do GGUF) ---------------- */
#define AC_TX_H      1024   /* text encoder                 */
#define AC_TX_NL     28
#define AC_TX_NH     16
#define AC_TX_NKV    8
#define AC_TX_HD     128
#define AC_TX_FF     3072
#define AC_TX_VOCAB  151669
#define AC_TX_EPS    1e-6f
#define AC_TX_THETA  1e6f

#define AC_E_H       2048   /* encoder (letra/timbre)       */
#define AC_E_FF      6144
#define AC_E_NH      16
#define AC_E_NKV     8
#define AC_E_HD      128
#define AC_E_EPS     1e-6f

#define AC_D_H       2560   /* DiT                          */
#define AC_D_FF      9728
#define AC_D_NH      32
#define AC_D_NKV     8
#define AC_D_HD      128
#define AC_D_NL      32
#define AC_D_EPS     1e-6f
#define AC_D_THETA   1e6f
#define AC_D_WINDOW  128
#define AC_PATCH     2
#define AC_IN_CH     192    /* 64 (contexto) + 64 (mascara) + 64 (x) */
#define AC_FEAT      64
#define AC_TEXT_H    1024

#define AC_FPS       25     /* latentes por segundo        */
#define AC_SR        48000
#define AC_HOP       1920   /* 2560/128 * 96 -> 48k/25      */

/* schedule oficial de 8 passos com shift=3: 3t/(1+2t) em t=linspace(1,0,9)[:-1] */
static const float AC_TS[8] = { 1.0f, 0.9545454545454546f, 0.9f,
                                0.8333333333333334f, 0.75f, 0.6428571428571429f,
                                0.5f, 0.3f };

/* ---------------- modelo mapeado ---------------- */
typedef struct {
    int            fd;
    const uint8_t *map;
    size_t         size;
    GgufIndex      ix;
    uint8_t       *used;   /* bitmap: 1 = tensor ja' lido pela inferencia */
    const char    *role;   /* "dit" / "txt" / "vae", so' para diagnostico   */
} AM;

/* procura sem marcar uso (manifesto) */
static GgufTensor *find_t(AM *m, const char *nm)
{
    for (uint64_t i = 0; i < m->ix.n_tensors; i++)
        if (strcmp(m->ix.tensors[i].name, nm) == 0)
            return &m->ix.tensors[i];
    return NULL;
}

/* unico caminho de leitura de peso do motor: marca o tensor como usado */
static GgufTensor *at(AM *m, const char *nm)
{
    GgufTensor *t = find_t(m, nm);
    if (t && m->used)
        m->used[t - m->ix.tensors] = 1;
    return t;
}

static const uint8_t *ad(AM *m, const char *nm, GgufTensor **out)
{
    GgufTensor *t = at(m, nm);
    if (!t) {
        fprintf(stderr, "acestep: tensor ausente: %s\n", nm);
        return NULL;
    }
    if (out)
        *out = t;
    return m->map + m->ix.data_offset + t->offset;
}

static void am_close(AM *m)
{
    if (m->map)
        munmap((void *)m->map, m->size);
    if (m->fd >= 0)
        close(m->fd);
    free(m->used);
    gguf_free(&m->ix);
    memset(m, 0, sizeof *m);
    m->fd = -1;
}

static int am_open(AM *m, const char *path)
{
    memset(m, 0, sizeof *m);
    m->fd = -1;
    char err[256];
    if (gguf_load(&m->ix, path, err, sizeof err) != 0) {
        fprintf(stderr, "acestep: %s: %s\n", path, err);
        return -1;
    }
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) {
        gguf_free(&m->ix);
        return -1;
    }
    struct stat sb;
    if (fstat(m->fd, &sb) != 0) {
        am_close(m);
        return -1;
    }
    m->size = (size_t)sb.st_size;
    m->map = mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->map == MAP_FAILED) {
        m->map = NULL;
        am_close(m);
        return -1;
    }
    m->used = calloc((size_t)m->ix.n_tensors, 1);
    return 0;
}

/* ---------------- manifesto de tensores obrigatorios ---------------- */

/*
 * O manifesto declara, por modulo, o que a inferencia precisa. E' verificado
 * no load e qualquer ausencia derruba a execucao com o nome exato do tensor.
 * A auditoria (am_audit) mede o inverso: o que ficou no arquivo sem ser lido.
 */
static const char *const AC_BLK_SUF[] = {
    "self_attn.q_proj.weight",  "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",  "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",  "self_attn.k_norm.weight",
    "self_attn_norm.weight",
    "cross_attn.q_proj.weight", "cross_attn.k_proj.weight",
    "cross_attn.v_proj.weight", "cross_attn.o_proj.weight",
    "cross_attn.q_norm.weight", "cross_attn.k_norm.weight",
    "cross_attn_norm.weight",
    "mlp.gate_proj.weight",     "mlp.up_proj.weight",
    "mlp.down_proj.weight",     "mlp_norm.weight",
    "scale_shift_table",
};
#define AC_BLK_NSUF ((int)(sizeof AC_BLK_SUF / sizeof *AC_BLK_SUF))

/* camada do encoder de texto (letra/timbre): 11 tensores */
static const char *const AC_ENC_SUF[] = {
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
};

/* tensores fora dos blocos do DiT */
static const char *const AC_DIT_TOP[] = {
    "decoder.proj_in.1.weight",           "decoder.proj_in.1.bias",
    "decoder.proj_out.1.weight",          "decoder.proj_out.1.bias",
    "decoder.condition_embedder.weight",  "decoder.condition_embedder.bias",
    "decoder.norm_out.weight",            "decoder.scale_shift_table",
    "decoder.time_embed.time_proj.weight",   "decoder.time_embed.time_proj.bias",
    "decoder.time_embed.linear_1.weight",    "decoder.time_embed.linear_1.bias",
    "decoder.time_embed.linear_2.weight",    "decoder.time_embed.linear_2.bias",
    "decoder.time_embed_r.time_proj.weight", "decoder.time_embed_r.time_proj.bias",
    "decoder.time_embed_r.linear_1.weight",  "decoder.time_embed_r.linear_1.bias",
    "decoder.time_embed_r.linear_2.weight",  "decoder.time_embed_r.linear_2.bias",
    "encoder.text_projector.weight",
    NULL,
};

static int ac_need(AM *m, const char *nm, int *nmiss)
{
    if (find_t(m, nm))
        return 1;
    fprintf(stderr, "acestep: MANIFESTO [%s]: ausente: %s\n",
            m->role ? m->role : "?", nm);
    (*nmiss)++;
    return 0;
}

/* 32 blocos do DiT + tensores de topo; devolve quantos faltam */
static int ac_manifest_dit(AM *m)
{
    int nmiss = 0;
    char nm[256];
    for (int i = 0; i < AC_D_NL; i++)
        for (int s = 0; s < AC_BLK_NSUF; s++) {
            snprintf(nm, sizeof nm, "decoder.layers.%d.%s", i, AC_BLK_SUF[s]);
            ac_need(m, nm, &nmiss);
        }
    for (int i = 0; AC_DIT_TOP[i]; i++)
        ac_need(m, AC_DIT_TOP[i], &nmiss);
    if (nmiss)
        fprintf(stderr, "acestep: MANIFESTO [%s]: %d de %d ausentes\n",
                m->role ? m->role : "?", nmiss,
                AC_D_NL * AC_BLK_NSUF + (int)(sizeof AC_DIT_TOP / sizeof *AC_DIT_TOP) - 1);
    return nmiss;
}

/* encoder de texto: nl camadas + embed_tokens/norm */
static int ac_manifest_enc(AM *m, const char *mod, int nl)
{
    int nmiss = 0;
    char nm[256];
    const int nsuf = (int)(sizeof AC_ENC_SUF / sizeof *AC_ENC_SUF);
    for (int i = 0; i < nl; i++)
        for (int s = 0; s < nsuf; s++) {
            snprintf(nm, sizeof nm, "%s.layers.%d.%s", mod, i, AC_ENC_SUF[s]);
            ac_need(m, nm, &nmiss);
        }
    snprintf(nm, sizeof nm, "%s.embed_tokens.weight", mod); ac_need(m, nm, &nmiss);
    snprintf(nm, sizeof nm, "%s.embed_tokens.bias", mod);   ac_need(m, nm, &nmiss);
    snprintf(nm, sizeof nm, "%s.norm.weight", mod);         ac_need(m, nm, &nmiss);
    if (nmiss)
        fprintf(stderr, "acestep: MANIFESTO [%s]: %s: %d de %d ausentes\n",
                m->role ? m->role : "?", mod, nmiss, nl * nsuf + 3);
    return nmiss;
}

/*
 * Tensores legitimamente nao lidos neste pipeline: o codec RVQ inteiro
 * (tokenizer e detokenizer) e o encoder do VAE, ja' que so' decodificamos
 * audio. Qualquer outro peso nao lido e' erro: significa caminho pulado.
 */
static int ac_unused_ok(const char *nm)
{
    static const char *const ok[] = {
        "tokenizer.", "detokenizer.", "encoder.block.", "encoder.conv",
        "encoder.snake", "null_condition_emb",
    };
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++)
        if (strncmp(nm, ok[i], strlen(ok[i])) == 0)
            return 1;
    return 0;
}

/*
 * Auditoria: relata o que sobrou sem leitura e devolve o numero de pesos
 * nao lidos FORA da allow-list (qualquer valor > 0 = falha do motor).
 */
static int am_audit(AM *m, int verbose)
{
    if (!m->used)
        return -1;
    uint64_t n = 0, bytes = 0;
    int falhas = 0;
    for (uint64_t i = 0; i < m->ix.n_tensors; i++) {
        if (m->used[i])
            continue;
        const char *nm = m->ix.tensors[i].name;
        n++;
        bytes += m->ix.tensors[i].nbytes;
        if (!ac_unused_ok(nm)) {
            falhas++;
            fprintf(stderr, "acestep: PESO NAO USADO [%s]: %s\n",
                    m->role ? m->role : "?", nm);
        }
        if (verbose)
            printf("  [nao lido] %-56s %10llu B\n", nm,
                   (unsigned long long)m->ix.tensors[i].nbytes);
    }
    fprintf(stderr,
            "acestep: AUDITORIA [%s] %llu de %llu tensores nunca lidos "
            "(%.1f MB), %d fora da allow-list\n", m->role ? m->role : "?",
            (unsigned long long)n, (unsigned long long)m->ix.n_tensors,
            bytes / 1048576.0, falhas);
    return falhas;
}

/* ---------------- operacoes basicas ---------------- */

/* y[rows] = W[rows][cols] * x + (bias) */
static int lin(AM *m, const char *wn, const char *bn, const float *x, float *y)
{
    GgufTensor *t = at(m, wn);
    if (!t || t->n_dims < 2)
        return -1;
    uint64_t cols = t->dims[0], rows = t->dims[1];
    const uint8_t *w = m->map + m->ix.data_offset + t->offset;
    if (matvec(t->type, w, rows, cols, x, y) != 0)
        return -1;
    if (bn && bn[0]) {
        GgufTensor *tb = at(m, bn);
        if (tb) {
            float *b = malloc((size_t)rows * sizeof(float));
            if (!b)
                return -1;
            deq_row(tb->type, m->map + m->ix.data_offset + tb->offset, b, rows);
            for (uint64_t i = 0; i < rows; i++)
                y[i] += b[i];
            free(b);
        }
    }
    return 0;
}

/* y = matvec(W, x) com W em [rows][cols] (dims invertidas do gguf) */
static int mv_rows(AM *m, const char *wn, const float *x, float *y,
                   uint64_t *rows_out, uint64_t *cols_out)
{
    GgufTensor *t = at(m, wn);
    if (!t || t->n_dims < 2)
        return -1;
    uint64_t cols = t->dims[0], rows = t->dims[1];
    if (rows_out)
        *rows_out = rows;
    if (cols_out)
        *cols_out = cols;
    return matvec(t->type, m->map + m->ix.data_offset + t->offset, rows, cols, x, y);
}

/*
 * y[T][rows] = x[T][cols] * W^T. Cada linha do peso e' desquantizada uma vez
 * por faixa e multiplicada pelos T tokens (em vez de um matvec por token,
 * que gastaria uma criacao de threads por token).
 */
typedef struct {
    uint32_t       type;
    const uint8_t *w;
    uint64_t       rb, cols, rows, r0, r1;
    const float   *x;
    double        *acc;
    int            T;
    float         *y;
} MMJob;

static void mm_slice(const MMJob *j)
{
    float *row = malloc((size_t)j->cols * sizeof(float));
    if (!row)
        return;
    for (uint64_t r = j->r0; r < j->r1; r++) {
        deq_row(j->type, j->w + r * j->rb, row, j->cols);
        for (int i = 0; i < j->T; i++) {
            const float *xi = j->x + (size_t)i * j->cols;
            double acc = 0.0;
            for (uint64_t c = 0; c < j->cols; c++)
                acc += (double)row[c] * (double)xi[c];
            j->y[(size_t)i * j->rows + r] = (float)acc;
        }
    }
    free(row);
}

static void *mm_worker(void *p)
{
    mm_slice((const MMJob *)p);
    return NULL;
}

static int mm_rows(AM *m, const char *wn, const float *x, int T, float *y)
{
    GgufTensor *t = at(m, wn);
    if (!t || t->n_dims < 2)
        return -1;
    const uint64_t cols = t->dims[0], rows = t->dims[1];
    const uint8_t *w = m->map + m->ix.data_offset + t->offset;
    const uint64_t rb = 0; /* recalculado por tipo abaixo */
    (void)rb;
    uint64_t rb_t = 0;
    {   /* bytes por linha: usa matvec para obter pelo tipo */
        static const uint32_t types[] = {0,1,2,3,8,12,14,30};
        (void)types;
    }
    /* row_bytes nao e' exportado: descobre pelo primeiro tensor do tipo */
    extern uint64_t ac_row_bytes(uint32_t type, uint64_t cols);
    rb_t = ac_row_bytes(t->type, cols);
    if (rb_t == 0) {
        for (int i = 0; i < T; i++)
            if (matvec(t->type, w, rows, cols, x + (size_t)i * cols,
                       y + (size_t)i * rows) != 0)
                return -1;
        return 0;
    }
    double *acc = malloc((size_t)T * sizeof(double));
    if (!acc)
        return -1;
    int nt = matvec_threads();
    if (nt < 1)
        nt = 1;
    if (T < 4 || rows * cols * (uint64_t)T < 4000000)
        nt = 1;
    if ((uint64_t)nt > rows)
        nt = (int)rows;

    MMJob base = { t->type, w, rb_t, cols, rows, 0, rows, x, acc, T, y };
    if (nt == 1) {
        mm_slice(&base);
        free(acc);
        return 0;
    }
    pthread_t th[16];
    MMJob jobs[16];
    int ok[16];
    const uint64_t chunk = rows / (uint64_t)nt;
    for (int i = 0; i < nt; i++) {
        jobs[i] = base;
        jobs[i].r0 = (uint64_t)i * chunk;
        jobs[i].r1 = (i == nt - 1) ? rows : (uint64_t)(i + 1) * chunk;
        ok[i] = pthread_create(&th[i], NULL, mm_worker, &jobs[i]) == 0;
        if (!ok[i])
            mm_slice(&jobs[i]);
    }
    for (int i = 0; i < nt; i++)
        if (ok[i])
            pthread_join(th[i], NULL);
    free(acc);
    return 0;
}

static float *row_deq(AM *m, const char *nm, uint64_t n)
{
    GgufTensor *t = at(m, nm);
    if (!t)
        return NULL;
    float *out = malloc((size_t)n * sizeof(float));
    if (!out)
        return NULL;
    deq_row(t->type, m->map + m->ix.data_offset + t->offset, out, n);
    return out;
}

static void rms_apply(float *x, const float *w, uint64_t n, float eps)
{
    double acc = 0.0;
    for (uint64_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    const float s = 1.0f / sqrtf((float)(acc / (double)n) + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] * s * (w ? w[i] : 1.0f);
}

/* RMSNorm com peso vindo do GGUF, sobre T linhas de H */
static int rms_rows(AM *m, const char *wn, float *x, int T, int H, float eps)
{
    float *w = NULL;
    if (wn && wn[0]) {
        w = row_deq(m, wn, (uint64_t)H);
        if (!w)
            return -1;
    }
    for (int t = 0; t < T; t++)
        rms_apply(x + (size_t)t * H, w, (uint64_t)H, eps);
    free(w);
    return 0;
}

static void silu_inplace(float *x, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* RoPE estilo Qwen3: pares (i, i+HD/2), theta livre. */
static void rope_qwen(float *q, float *k, int T, int NH, int NKV, int HD, float theta)
{
    const int half = HD / 2;
    for (int t = 0; t < T; t++) {
        float *qt = q + (size_t)t * NH * HD;
        float *kt = k + (size_t)t * NKV * HD;
        for (int i = 0; i < half; i++) {
            const float fr = 1.0f / powf(theta, (float)(2 * i) / (float)HD);
            const float ang = (float)t * fr;
            const float c = cosf(ang), s = sinf(ang);
            for (int h = 0; h < NH; h++) {
                float *p = qt + (size_t)h * HD;
                const float a = p[i], b = p[i + half];
                p[i] = a * c - b * s;
                p[i + half] = b * c + a * s;
            }
            for (int h = 0; h < NKV; h++) {
                float *p = kt + (size_t)h * HD;
                const float a = p[i], b = p[i + half];
                p[i] = a * c - b * s;
                p[i + half] = b * c + a * s;
            }
        }
    }
}

/*
 * Atencao multi-head. `causal` = mascara triangular; `window` > 0 limita a
 * janela a esquerda (sliding attention bidirecional do DiT).
 * Vetores q/k/v em [T][heads*HD].
 */
static void attn_heads(const float *q, const float *k, const float *v, int T,
                       int NH, int NKV, int HD, int causal, int window,
                       float *out, float *scr)
{
    const int rep = NH / NKV;
    const float scale = 1.0f / sqrtf((float)HD);
    for (int h = 0; h < NH; h++) {
        const int kh = h / rep;
        for (int i = 0; i < T; i++) {
            const float *qi = q + ((size_t)i * NH + h) * HD;
            int lo = 0, hi = T - 1;
            if (causal)
                hi = i;
            if (window > 0) {
                lo = causal ? i - window + 1 : i - window;
                hi = causal ? i : i + window;
                if (lo < 0)
                    lo = 0;
                if (hi > T - 1)
                    hi = T - 1;
            }
            float mx = -1e30f;
            for (int j = lo; j <= hi; j++) {
                const float *kj = k + ((size_t)j * NKV + kh) * HD;
                double acc = 0.0;
                for (int d = 0; d < HD; d++)
                    acc += (double)qi[d] * (double)kj[d];
                const float s = (float)acc * scale;
                scr[j - lo] = s;
                if (s > mx)
                    mx = s;
            }
            double sum = 0.0;
            for (int j = lo; j <= hi; j++) {
                scr[j - lo] = expf(scr[j - lo] - mx);
                sum += scr[j - lo];
            }
            const float inv = (float)(1.0 / (sum + 1e-20));
            float *o = out + ((size_t)i * NH + h) * HD;
            for (int d = 0; d < HD; d++)
                o[d] = 0.0f;
            for (int j = lo; j <= hi; j++) {
                const float w = scr[j - lo] * inv;
                const float *vj = v + ((size_t)j * NKV + kh) * HD;
                for (int d = 0; d < HD; d++)
                    o[d] += w * vj[d];
            }
        }
    }
}

/* ---------------- transformer genérico (Qwen3) ---------------- */
typedef struct {
    int   H, NH, NKV, HD, FF, NL;
    int   causal, window;
    float theta, eps;
} TXC;

typedef struct {
    float *q, *k, *v, *ao, *att, *h, *g, *u, *d, *scr;
    int    T, cap;
} TXW;

static void txw_free(TXW *w)
{
    free(w->q); free(w->k); free(w->v); free(w->ao); free(w->att);
    free(w->h); free(w->g); free(w->u); free(w->d); free(w->scr);
    memset(w, 0, sizeof *w);
}

static int txw_init(TXW *w, const TXC *c, int T)
{
    memset(w, 0, sizeof *w);
    const size_t qd = (size_t)T * c->NH * c->HD;
    const size_t kd = (size_t)T * c->NKV * c->HD;
    const size_t hd = (size_t)T * c->H;
    w->q = malloc(qd * 4); w->k = malloc(kd * 4); w->v = malloc(kd * 4);
    w->ao = malloc(qd * 4); w->att = malloc(hd * 4);
    w->h = malloc(hd * 4); w->g = malloc((size_t)T * c->FF * 4);
    w->u = malloc((size_t)T * c->FF * 4); w->d = malloc(hd * 4);
    w->scr = malloc((size_t)T * 4);
    w->T = T;
    w->cap = T;
    if (!w->q || !w->k || !w->v || !w->ao || !w->att || !w->h || !w->g ||
        !w->u || !w->d || !w->scr) {
        txw_free(w);
        return -1;
    }
    return 0;
}

/*
 * Roda `NL` camadas sobre x [T][H] (in place). `base` e' o prefixo do nome,
 * p.ex. "layers." (texto) ou "encoder.lyric_encoder.layers.".
 * `norm` e' o RMSNorm final (pode ser NULL).
 */
static int tx_run(AM *m, const TXC *c, const char *base, const char *norm,
                  float *x, int T)
{
    TXW w;
    if (txw_init(&w, c, T) != 0)
        return -1;

    char nm[256];
    for (int L = 0; L < c->NL; L++) {
        /* --- atencao --- */
        memcpy(w.att, x, (size_t)T * c->H * sizeof(float));
        snprintf(nm, sizeof nm, "%s%d.input_layernorm.weight", base, L);
        if (rms_rows(m, nm, w.att, T, c->H, c->eps) != 0)
            goto fail;
        snprintf(nm, sizeof nm, "%s%d.self_attn.q_proj.weight", base, L);
        if (mm_rows(m, nm, w.att, T, w.q) != 0) goto fail;
        snprintf(nm, sizeof nm, "%s%d.self_attn.k_proj.weight", base, L);
        if (mm_rows(m, nm, w.att, T, w.k) != 0) goto fail;
        snprintf(nm, sizeof nm, "%s%d.self_attn.v_proj.weight", base, L);
        if (mm_rows(m, nm, w.att, T, w.v) != 0) goto fail;

        /* q_norm / k_norm por cabeca (Qwen3) */
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < c->NH; h++) {
                snprintf(nm, sizeof nm, "%s%d.self_attn.q_norm.weight", base, L);
                float *qw = row_deq(m, nm, (uint64_t)c->HD);
                if (!qw) goto fail;
                rms_apply(w.q + ((size_t)t * c->NH + h) * c->HD, qw, c->HD, c->eps);
                free(qw);
            }
            for (int h = 0; h < c->NKV; h++) {
                snprintf(nm, sizeof nm, "%s%d.self_attn.k_norm.weight", base, L);
                float *kw = row_deq(m, nm, (uint64_t)c->HD);
                if (!kw) goto fail;
                rms_apply(w.k + ((size_t)t * c->NKV + h) * c->HD, kw, c->HD, c->eps);
                free(kw);
            }
        }
        rope_qwen(w.q, w.k, T, c->NH, c->NKV, c->HD, c->theta);

        attn_heads(w.q, w.k, w.v, T, c->NH, c->NKV, c->HD, c->causal, c->window,
                   w.ao, w.scr);

        snprintf(nm, sizeof nm, "%s%d.self_attn.o_proj.weight", base, L);
        if (mv_rows(m, nm, w.ao, w.h, NULL, NULL) != 0) goto fail;
        for (size_t i = 0; i < (size_t)T * c->H; i++)
            x[i] += w.h[i];

        /* --- MLP --- */
        memcpy(w.att, x, (size_t)T * c->H * sizeof(float));
        snprintf(nm, sizeof nm, "%s%d.post_attention_layernorm.weight", base, L);
        if (rms_rows(m, nm, w.att, T, c->H, c->eps) != 0) goto fail;
        snprintf(nm, sizeof nm, "%s%d.mlp.gate_proj.weight", base, L);
        if (mm_rows(m, nm, w.att, T, w.g) != 0) goto fail;
        snprintf(nm, sizeof nm, "%s%d.mlp.up_proj.weight", base, L);
        if (mm_rows(m, nm, w.att, T, w.u) != 0) goto fail;
        silu_inplace(w.g, (uint64_t)T * c->FF);
        for (size_t i = 0; i < (size_t)T * c->FF; i++)
            w.g[i] *= w.u[i];
        snprintf(nm, sizeof nm, "%s%d.mlp.down_proj.weight", base, L);
        if (mv_rows(m, nm, w.g, w.d, NULL, NULL) != 0) goto fail;
        for (size_t i = 0; i < (size_t)T * c->H; i++)
            x[i] += w.d[i];

        if ((L & 7) == 7)
            fprintf(stderr, "  [tx %s] camada %d/%d ok\n", base, L + 1, c->NL);
    }

    if (norm && norm[0] && rms_rows(m, norm, x, T, c->H, c->eps) != 0)
        goto fail;

    txw_free(&w);
    return 0;
fail:
    txw_free(&w);
    return -1;
}

/* ---------------- helpers de estatistica ---------------- */
static void stats(const char *tag, const float *x, size_t n)
{
    double ss = 0.0;
    float mn = 1e30f, mx = -1e30f;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) {
            bad++;
            continue;
        }
        ss += (double)x[i] * (double)x[i];
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    fprintf(stderr, "  [%s] n=%zu rms=%.5f min=%.4f max=%.4f%s%zu\n", tag, n,
            sqrt(ss / (double)(n ? n : 1)), mn, mx, bad ? " nao-finitos=" : "", bad);
}

/* ---------------- WAV estéreo PCM16 ---------------- */
static int wav_stereo(const char *path, int sr, const float *l, const float *r,
                      long n)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    const uint32_t data = (uint32_t)n * 4, riff = data + 36;
    const uint16_t fmt = 1, ch = 2, bits = 16, align = 4;
    const uint32_t br = (uint32_t)sr * align;
    uint16_t b16;
    uint32_t b32;
    fwrite("RIFF", 1, 4, f); b32 = riff; fwrite(&b32, 4, 1, f);
    fwrite("WAVEfmt ", 1, 8, f); b32 = 16; fwrite(&b32, 4, 1, f);
    b16 = fmt; fwrite(&b16, 2, 1, f); b16 = ch; fwrite(&b16, 2, 1, f);
    b32 = (uint32_t)sr; fwrite(&b32, 4, 1, f); fwrite(&br, 4, 1, f);
    b16 = align; fwrite(&b16, 2, 1, f); b16 = bits; fwrite(&b16, 2, 1, f);
    fwrite("data", 1, 4, f); b32 = data; fwrite(&b32, 4, 1, f);
    for (long i = 0; i < n; i++) {
        float a = l ? l[i] : 0.0f, b = r ? r[i] : a;
        if (a > 1.0f) a = 1.0f;
        if (a < -1.0f) a = -1.0f;
        if (b > 1.0f) b = 1.0f;
        if (b < -1.0f) b = -1.0f;
        int16_t s1 = (int16_t)lrintf(a * 32767.0f);
        int16_t s2 = (int16_t)lrintf(b * 32767.0f);
        fwrite(&s1, 2, 1, f);
        fwrite(&s2, 2, 1, f);
    }
    fclose(f);
    return 0;
}

/* =================================================================== */
/* Encoders de condicao                                                */
/* =================================================================== */

/* Texto: Qwen3-Embedding 0.6B (causal) -> last_hidden [T][1024] */
static int text_encode(AM *m, const Tok *tk, const char *text, float **out, int *Tout)
{
    int ids[512];
    int T = tok_encode(tk, text, ids, 512);
    if (T <= 0) {
        fprintf(stderr, "acestep: tokenizacao vazia\n");
        return -1;
    }
    GgufTensor *te = at(m, "embed_tokens.weight");
    if (!te) {
        fprintf(stderr, "acestep: embed_tokens ausente\n");
        return -1;
    }
    const uint8_t *tbl = m->map + m->ix.data_offset + te->offset;
    float *x = malloc((size_t)T * AC_TX_H * sizeof(float));
    if (!x)
        return -1;
    for (int i = 0; i < T; i++)
        embed_row_f32(te->type, tbl, AC_TX_H, (uint64_t)ids[i],
                      x + (size_t)i * AC_TX_H);

    static const TXC C = { AC_TX_H, AC_TX_NH, AC_TX_NKV, AC_TX_HD, AC_TX_FF,
                           AC_TX_NL, 1, 0, AC_TX_THETA, AC_TX_EPS };
    if (tx_run(m, &C, "layers.", "norm.weight", x, T) != 0) {
        free(x);
        return -1;
    }
    *out = x;
    *Tout = T;
    return 0;
}

/* Letra: embed_tokens(1024) -> lyric_encoder (8 camadas, 2048) */
static int lyric_encode(AM *txt, AM *dit, const Tok *tk, const char *lyrics,
                        float **out, int *Tout)
{
    int ids[2048];
    int T = tok_encode(tk, lyrics, ids, 2048);
    if (T <= 0)
        return -1;
    GgufTensor *te = at(txt, "embed_tokens.weight");
    if (!te)
        return -1;
    const uint8_t *tbl = txt->map + txt->ix.data_offset + te->offset;
    float *pre = malloc((size_t)T * AC_TEXT_H * sizeof(float));
    float *x = malloc((size_t)T * AC_E_H * sizeof(float));
    if (!pre || !x) {
        free(pre); free(x);
        return -1;
    }
    for (int i = 0; i < T; i++)
        embed_row_f32(te->type, tbl, AC_TEXT_H, (uint64_t)ids[i],
                      pre + (size_t)i * AC_TEXT_H);

    /* projecao 1024 -> 2048 (embed_tokens do lyric encoder, com bias) */
    GgufTensor *wt = at(dit, "encoder.lyric_encoder.embed_tokens.weight");
    GgufTensor *bt = at(dit, "encoder.lyric_encoder.embed_tokens.bias");
    if (!wt || !bt) {
        free(pre); free(x);
        return -1;
    }
    float *bias = row_deq(dit, "encoder.lyric_encoder.embed_tokens.bias", AC_E_H);
    for (int i = 0; i < T; i++) {
        if (matvec(wt->type, dit->map + dit->ix.data_offset + wt->offset,
                   AC_E_H, AC_TEXT_H, pre + (size_t)i * AC_TEXT_H,
                   x + (size_t)i * AC_E_H) != 0) {
            free(pre); free(x); free(bias);
            return -1;
        }
        for (int c = 0; c < AC_E_H; c++)
            x[(size_t)i * AC_E_H + c] += bias[c];
    }
    free(pre);
    free(bias);

    static const TXC C = { AC_E_H, AC_E_NH, AC_E_NKV, AC_E_HD, AC_E_FF, 8,
                           0, 0, AC_D_THETA, AC_E_EPS };
    if (tx_run(dit, &C, "encoder.lyric_encoder.layers.",
               "encoder.lyric_encoder.norm.weight", x, T) != 0) {
        free(x);
        return -1;
    }
    *out = x;
    *Tout = T;
    return 0;
}

/* Timbre: silence_latent[:750] (64) -> 4 camadas + CLS -> 1 vetor 2048 */
static int timbre_encode(AM *dit, const float *silence, int slen,
                         float **out)
{
    int T = slen < 750 ? slen : 750;
    float *x = malloc((size_t)(T + 1) * AC_E_H * sizeof(float));
    if (!x)
        return -1;
    GgufTensor *wt = at(dit, "encoder.timbre_encoder.embed_tokens.weight");
    float *bias = row_deq(dit, "encoder.timbre_encoder.embed_tokens.bias", AC_E_H);
    if (!wt || !bias) {
        free(x);
        free(bias);
        return -1;
    }
    for (int i = 0; i < T; i++) {
        if (matvec(wt->type, dit->map + dit->ix.data_offset + wt->offset,
                   AC_E_H, AC_FEAT, silence + (size_t)i * AC_FEAT,
                   x + (size_t)(i + 1) * AC_E_H) != 0) {
            free(x); free(bias);
            return -1;
        }
        for (int c = 0; c < AC_E_H; c++)
            x[(size_t)(i + 1) * AC_E_H + c] += bias[c];
    }
    free(bias);
    /* CLS na posicao 0 */
    float *sp = row_deq(dit, "encoder.timbre_encoder.special_token", AC_E_H);
    if (!sp) {
        free(x);
        return -1;
    }
    memcpy(x, sp, (size_t)AC_E_H * sizeof(float));
    free(sp);

    static const TXC C = { AC_E_H, AC_E_NH, AC_E_NKV, AC_E_HD, AC_E_FF, 4,
                           0, 0, AC_D_THETA, AC_E_EPS };
    if (tx_run(dit, &C, "encoder.timbre_encoder.layers.",
               "encoder.timbre_encoder.norm.weight", x, T + 1) != 0) {
        free(x);
        return -1;
    }
    float *res = malloc((size_t)AC_E_H * sizeof(float));
    if (!res) {
        free(x);
        return -1;
    }
    memcpy(res, x, (size_t)AC_E_H * sizeof(float)); /* posicao 0 */
    free(x);
    *out = res;
    return 0;
}

/* =================================================================== */
/* VAE (AutoencoderOobleck: snake-beta + conv com weight_norm)         */
/* =================================================================== */

typedef struct {
    float *w, *b;
    int    k, in, out;
} CW;

static void cw_free(CW *c)
{
    free(c->w);
    free(c->b);
    memset(c, 0, sizeof *c);
}

/*
 * Carrega a conv e funde o weight_norm ganho-direcao:
 *   w = g * v / ||v||   (norma por canal de saida em Conv1d e por canal de
 *   entrada em ConvTranspose1d, igual ao PyTorch).
 * Layout mantido o do GGUF: [k][in][out] ou, transposta, [k][out][in].
 */
static int cw_load(AM *m, const char *base, int k, int in, int out, int trans, CW *c)
{
    memset(c, 0, sizeof *c);
    char nm[256];
    GgufTensor *tv = NULL, *tg = NULL, *tb = NULL;
    snprintf(nm, sizeof nm, "%s.weight_v", base);
    const uint8_t *pv = ad(m, nm, &tv);
    snprintf(nm, sizeof nm, "%s.weight_g", base);
    const uint8_t *pg = ad(m, nm, &tg);
    if (!pv || !pg)
        return -1;
    c->k = k;
    c->in = in;
    c->out = out;
    const size_t nel = (size_t)k * in * out;
    c->w = malloc(nel * sizeof(float));
    float *v = malloc(nel * sizeof(float));
    const int ng = trans ? in : out;
    float *g = malloc((size_t)ng * sizeof(float));
    if (!c->w || !v || !g) {
        free(c->w); free(v); free(g);
        memset(c, 0, sizeof *c);
        return -1;
    }
    deq_row(tv->type, pv, v, nel);
    deq_row(tg->type, pg, g, (uint64_t)ng);

    if (trans) {
        for (int ic = 0; ic < in; ic++) {
            double ss = 0.0;
            for (int o = 0; o < out; o++)
                for (int kk = 0; kk < k; kk++) {
                    const size_t i = (size_t)kk + (size_t)o * k + (size_t)ic * k * out;
                    ss += (double)v[i] * v[i];
                }
            const double nr = sqrt(ss) + 1e-9;
            for (int o = 0; o < out; o++)
                for (int kk = 0; kk < k; kk++) {
                    const size_t i = (size_t)kk + (size_t)o * k + (size_t)ic * k * out;
                    c->w[((size_t)o * k + kk) * in + ic] =
                        g[ic] * (float)((double)v[i] / nr);
                }
        }
    } else {
        for (int o = 0; o < out; o++) {
            double ss = 0.0;
            for (int ic = 0; ic < in; ic++)
                for (int kk = 0; kk < k; kk++) {
                    const size_t i = (size_t)kk + (size_t)ic * k + (size_t)o * k * in;
                    ss += (double)v[i] * v[i];
                }
            const double nr = sqrt(ss) + 1e-9;
            for (int ic = 0; ic < in; ic++)
                for (int kk = 0; kk < k; kk++) {
                    const size_t i = (size_t)kk + (size_t)ic * k + (size_t)o * k * in;
                    c->w[((size_t)o * k + kk) * in + ic] =
                        g[o] * (float)((double)v[i] / nr);
                }
        }
    }
    free(v);
    free(g);

    snprintf(nm, sizeof nm, "%s.bias", base);
    const uint8_t *pb = ad(m, nm, &tb);
    if (pb) {
        c->b = malloc((size_t)out * sizeof(float));
        if (!c->b) {
            cw_free(c);
            return -1;
        }
        deq_row(tb->type, pb, c->b, (uint64_t)out);
    }
    return 0;
}

/* Conv sem weight_norm (proj_in/proj_out do DiT): peso direto do GGUF. */
static int cw_load_plain(AM *m, const char *base, int k, int in, int out,
                         int trans, CW *c)
{
    memset(c, 0, sizeof *c);
    char nm[256];
    GgufTensor *tw = NULL, *tb = NULL;
    snprintf(nm, sizeof nm, "%s.weight", base);
    const uint8_t *pw = ad(m, nm, &tw);
    if (!pw)
        return -1;
    c->k = k;
    c->in = in;
    c->out = out;
    const size_t nel = (size_t)k * in * out;
    c->w = malloc(nel * sizeof(float));
    float *v = malloc(nel * sizeof(float));
    if (!c->w || !v) {
        free(c->w);
        free(v);
        memset(c, 0, sizeof *c);
        return -1;
    }
    /* mesmo layout das convs com weight_norm: [out][k][in], laço interno
     * contíguo em `ic` (o GGUF vem [k][in][out]). */
    deq_row(tw->type, pw, v, nel);
    for (int o = 0; o < out; o++)
        for (int kk = 0; kk < k; kk++)
            for (int ic = 0; ic < in; ic++)
                c->w[((size_t)o * k + kk) * in + ic] =
                    v[(size_t)kk + (size_t)ic * k + (size_t)o * k * in];
    free(v);
    snprintf(nm, sizeof nm, "%s.bias", base);
    const uint8_t *pb = ad(m, nm, &tb);
    if (pb) {
        c->b = malloc((size_t)out * sizeof(float));
        if (!c->b) {
            cw_free(c);
            return -1;
        }
        deq_row(tb->type, pb, c->b, (uint64_t)out);
    }
    (void)trans;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Estagios do VAE em paralelo                                         */
/* Cada faixa recebe um intervalo de CANAIS DE SAIDA. Canais sao       */
/* independentes nas duas convs (nenhum acumulador e compartilhado) e  */
/* dentro do canal a ordem das parcelas (i, kk) e a do caminho serial, */
/* entao o resultado e bit a bit o mesmo com 1 ou 16 threads.          */
/* ------------------------------------------------------------------ */
typedef void (*AcRange)(void *ctx, int lo, int hi);

typedef struct {
    AcRange fn;
    void   *ctx;
    int     lo, hi;
} AcJob;

static int ac_threads(void)
{
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("AC_THREADS");
        long c = sysconf(_SC_NPROCESSORS_ONLN);
        n = e ? atoi(e) : (int)(c > 0 ? c : 1);
        if (n < 1)
            n = 1;
        if (n > 16)
            n = 16;
    }
    return n;
}

static void *ac_worker(void *p)
{
    AcJob *j = p;
    j->fn(j->ctx, j->lo, j->hi);
    return NULL;
}

static void ac_par(int n, AcRange fn, void *ctx)
{
    int nt = ac_threads();
    if (nt <= 1 || n < 2) {
        fn(ctx, 0, n);
        return;
    }
    if (nt > n)
        nt = n;
    pthread_t th[16];
    AcJob jobs[16];
    int ok[16];
    const int chunk = n / nt;
    for (int i = 0; i < nt; i++) {
        jobs[i].fn = fn;
        jobs[i].ctx = ctx;
        jobs[i].lo = i * chunk;
        jobs[i].hi = (i == nt - 1) ? n : (i + 1) * chunk;
        ok[i] = (pthread_create(&th[i], NULL, ac_worker, &jobs[i]) == 0);
        if (!ok[i])
            ac_worker(&jobs[i]);
    }
    for (int i = 0; i < nt; i++)
        if (ok[i])
            pthread_join(th[i], NULL);
}

typedef struct {
    const CW    *c;
    const float *x;
    float       *y;
    int          T, To, stride, pad, dil;
} AcConv1Job;

static void conv1d_range(void *p, int lo, int hi)
{
    AcConv1Job *j = p;
    const CW *c = j->c;
    for (int o = lo; o < hi; o++) {
        const float *wr = c->w + (size_t)o * c->k * c->in;
        const double bo = c->b ? c->b[o] : 0.0;
        for (int t = 0; t < j->To; t++) {
            double acc = bo;
            for (int kk = 0; kk < c->k; kk++) {
                const int tt = t * j->stride - j->pad + kk * j->dil;
                if (tt < 0 || tt >= j->T)
                    continue;
                const float *xr = j->x + (size_t)tt * c->in;
                const float *wq = wr + (size_t)kk * c->in;
                for (int ic = 0; ic < c->in; ic++)
                    acc += (double)xr[ic] * (double)wq[ic];
            }
            j->y[(size_t)t * c->out + o] = (float)acc;
        }
    }
}

static int conv1d(const CW *c, const float *x, int T, int stride, int pad,
                  int dil, float **yout, int *To_out)
{
    const int To = (T + 2 * pad - dil * (c->k - 1) - 1) / stride + 1;
    if (To <= 0)
        return -1;
    float *y = malloc((size_t)To * c->out * sizeof(float));
    if (!y)
        return -1;
    AcConv1Job j = { c, x, y, T, To, stride, pad, dil };
    ac_par(c->out, conv1d_range, &j);
    *yout = y;
    *To_out = To;
    return 0;
}

typedef struct {
    const CW    *c;
    const float *x;
    float       *y;
    int          T, To, stride, pad;
} AcConvTJob;

static void conv_t_range(void *p, int lo, int hi)
{
    AcConvTJob *j = p;
    const CW *c = j->c;
    for (int i = 0; i < j->T; i++) {
        const float *xr = j->x + (size_t)i * c->in;
        for (int kk = 0; kk < c->k; kk++) {
            const int t = i * j->stride - j->pad + kk;
            if (t < 0 || t >= j->To)
                continue;
            float *yr = j->y + (size_t)t * c->out;
            for (int o = lo; o < hi; o++) {
                const float *wr = c->w + ((size_t)o * c->k + kk) * c->in;
                double acc = 0.0;
                for (int ic = 0; ic < c->in; ic++)
                    acc += (double)xr[ic] * (double)wr[ic];
                yr[o] += (float)acc;
            }
        }
    }
}

static int conv_t(const CW *c, const float *x, int T, int stride, int pad,
                  float **yout, int *To_out)
{
    const int To = (T - 1) * stride - 2 * pad + c->k;
    if (To <= 0)
        return -1;
    float *y = malloc((size_t)To * c->out * sizeof(float));
    if (!y)
        return -1;
    for (int t = 0; t < To; t++)
        for (int o = 0; o < c->out; o++)
            y[(size_t)t * c->out + o] = c->b ? c->b[o] : 0.0f;

    AcConvTJob j = { c, x, y, T, To, stride, pad };
    ac_par(c->out, conv_t_range, &j);
    *yout = y;
    *To_out = To;
    return 0;
}

/*
 * SnakeBeta: y = x + sin^2(alpha*x) / beta.
 * Os tensores do GGUF guardam alpha/beta em log-escala (diffusers
 * SnakeBeta com alpha_logscale=True), por isso o exp antes de usar.
 */
typedef struct {
    const float *a, *b, *x;
    float       *y;
    int          T, C;
} AcSnakeJob;

static void snake_range(void *p, int lo, int hi)
{
    AcSnakeJob *j = p;
    for (int c = lo; c < hi; c++) {
        const float ac = j->a[c], bc = j->b[c];
        for (int t = 0; t < j->T; t++) {
            const size_t i = (size_t)t * j->C + c;
            const float v = j->x[i];
            const float s = sinf(ac * v);
            j->y[i] = v + (s * s) / bc;
        }
    }
}

static int snake_layer(AM *m, const char *base, const float *x, int T, int C,
                       float **yout)
{
    char nm[256];
    snprintf(nm, sizeof nm, "%s.alpha", base);
    float *a = row_deq(m, nm, (uint64_t)C);
    snprintf(nm, sizeof nm, "%s.beta", base);
    float *b = row_deq(m, nm, (uint64_t)C);
    if (!a || !b) {
        free(a); free(b);
        return -1;
    }
    float *y = malloc((size_t)T * C * sizeof(float));
    if (!y) {
        free(a); free(b);
        return -1;
    }
    for (int c = 0; c < C; c++) {
        a[c] = expf(a[c]);
        b[c] = expf(b[c]);
    }
        AcSnakeJob j = { a, b, x, y, T, C };
    ac_par(C, snake_range, &j);
    free(a);
    free(b);
    *yout = y;
    return 0;
}

static int res_unit(AM *m, const char *base, const float *x, int T, int C,
                    int dil, float **yout)
{
    char nm[256];
    CW c1, c2;
    float *s1 = NULL, *y1 = NULL, *s2 = NULL, *y2 = NULL;
    int T1 = 0, T2 = 0;

    snprintf(nm, sizeof nm, "%s.snake1", base);
    if (snake_layer(m, nm, x, T, C, &s1) != 0)
        return -1;
    snprintf(nm, sizeof nm, "%s.conv1", base);
    if (cw_load(m, nm, 7, C, C, 0, &c1) != 0) {
        free(s1);
        return -1;
    }
    int r = conv1d(&c1, s1, T, 1, 3 * dil, dil, &y1, &T1);
    cw_free(&c1);
    free(s1);
    if (r != 0)
        return -1;

    snprintf(nm, sizeof nm, "%s.snake2", base);
    if (snake_layer(m, nm, y1, T1, C, &s2) != 0) {
        free(y1);
        return -1;
    }
    snprintf(nm, sizeof nm, "%s.conv2", base);
    if (cw_load(m, nm, 1, C, C, 0, &c2) != 0) {
        free(y1); free(s2);
        return -1;
    }
    r = conv1d(&c2, s2, T1, 1, 0, 1, &y2, &T2);
    cw_free(&c2);
    free(s2);
    if (r != 0) {
        free(y1);
        return -1;
    }
    for (size_t i = 0; i < (size_t)T1 * C; i++)
        y2[i] += x[i];
    free(y1);
    *yout = y2;
    return 0;
}

/*
 * Despejo por estágio do decoder, para o oráculo (tools/vae_ref.py).
 * AC_VAE_DUMP=<dir> grava cada ativação como float32 em [T][C] (tempo-maior,
 * canais por último), que é o layout que o oráculo converte de [1][C][T].
 */
static void vae_dump(const char *name, const float *x, int T, int C)
{
    const char *d = getenv("AC_VAE_DUMP");
    if (!d || !*d)
        return;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", d, name);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "acestep: nao escreveu %s\n", path);
        return;
    }
    const size_t n = (size_t)T * (size_t)C;
    if (fwrite(x, sizeof(float), n, f) != n)
        fprintf(stderr, "acestep: escrita curta em %s\n", path);
    fclose(f);
    fprintf(stderr, "  [dump] %s %dx%d\n", name, T, C);
}

/* latentes [T][64] -> estéreo 48 kHz */
static int vae_decode(AM *m, const float *z, int T, float **L, float **R,
                      long *Nout, int verbose)
{
    CW c1;
    float *y = NULL;
    int Ty = 0;
    if (cw_load(m, "decoder.conv1", 7, AC_FEAT, 2048, 0, &c1) != 0)
        return -1;
    int r = conv1d(&c1, z, T, 1, 3, 1, &y, &Ty);
    cw_free(&c1);
    if (r != 0)
        return -1;
    if (verbose)
        stats("vae.conv1", y, (size_t)Ty * 2048);
    vae_dump("conv1", y, Ty, 2048);

    static const int strides[5] = { 10, 6, 4, 4, 2 };
    static const int outs[5] = { 1024, 512, 256, 128, 128 };
    int cin = 2048;
    for (int b = 0; b < 5; b++) {
        char nm[256];
        CW ct;
        float *s1 = NULL, *yt = NULL, *cur = NULL;
        int Tt = 0, Tc = 0;
        snprintf(nm, sizeof nm, "decoder.block.%d.snake1", b);
        if (snake_layer(m, nm, y, Ty, cin, &s1) != 0) {
            free(y);
            return -1;
        }
        {
            char tn[64];
            snprintf(tn, sizeof tn, "b%d.snake1", b);
            vae_dump(tn, s1, Ty, cin);
        }
        snprintf(nm, sizeof nm, "decoder.block.%d.conv_t1", b);
        if (cw_load(m, nm, 2 * strides[b], cin, outs[b], 1, &ct) != 0) {
            free(y); free(s1);
            return -1;
        }
        r = conv_t(&ct, s1, Ty, strides[b], (strides[b] + 1) / 2, &yt, &Tt);
        cw_free(&ct);
        free(s1);
        free(y);
        if (r != 0)
            return -1;
        cur = yt;
        Tc = Tt;
        {
            char tn[64];
            snprintf(tn, sizeof tn, "b%d.conv_t", b);
            vae_dump(tn, yt, Tt, outs[b]);
        }
        if (b == 0 && getenv("AC_TRACE")) {
            char tg[32];
            snprintf(tg, sizeof tg, "b0.conv_t");
            stats(tg, yt, (size_t)Tt * outs[b]);
            float *ab = row_deq(m, "decoder.block.0.snake1.alpha", 1024);
            float *bb = row_deq(m, "decoder.block.0.snake1.beta", 1024);
            if (ab && bb) {
                stats("b0.snake1.alpha", ab, 1024);
                stats("b0.snake1.beta", bb, 1024);
            }
            free(ab); free(bb);
        }
        for (int u = 1; u <= 3; u++) {
            float *o = NULL;
            char bs[256];
            snprintf(bs, sizeof bs, "decoder.block.%d.res_unit%d", b, u);
            if (res_unit(m, bs, cur, Tc, outs[b], 1 << (u - 1), &o) != 0) {
                free(cur);
                return -1;
            }
            free(cur);
            cur = o;
            {
                char tn[64];
                snprintf(tn, sizeof tn, "b%d.res%d", b, u);
                vae_dump(tn, cur, Tc, outs[b]);
            }
            if (b == 0 && getenv("AC_TRACE")) {
                char tg[32];
                snprintf(tg, sizeof tg, "b0.res%d", u);
                stats(tg, cur, (size_t)Tc * outs[b]);
            }
        }
        y = cur;
        Ty = Tc;
        cin = outs[b];
        if (verbose)
            fprintf(stderr, "  [vae] bloco %d -> %d quadros x %d\n", b, Ty, cin);
    }

    float *s = NULL;
    if (snake_layer(m, "decoder.snake1", y, Ty, 128, &s) != 0) {
        free(y);
        return -1;
    }
    vae_dump("snake_out", s, Ty, 128);
    free(y);
    CW c2;
    if (cw_load(m, "decoder.conv2", 7, 128, 2, 0, &c2) != 0) {
        free(s);
        return -1;
    }
    float *o = NULL;
    int To = 0;
    r = conv1d(&c2, s, Ty, 1, 3, 1, &o, &To);
    cw_free(&c2);
    free(s);
    if (r != 0)
        return -1;
    vae_dump("conv2", o, To, 2);

    float *l = malloc((size_t)To * sizeof(float));
    float *rr = malloc((size_t)To * sizeof(float));
    if (!l || !rr) {
        free(o); free(l); free(rr);
        return -1;
    }
    float mx = 0.0f;
    for (int t = 0; t < To; t++) {
        l[t] = o[(size_t)t * 2];
        rr[t] = o[(size_t)t * 2 + 1];
        if (fabsf(l[t]) > mx) mx = fabsf(l[t]);
        if (fabsf(rr[t]) > mx) mx = fabsf(rr[t]);
    }
    free(o);
    *L = l;
    *R = rr;
    *Nout = To;
    if (verbose)
        fprintf(stderr, "  [vae] saida %d amostras (%.2fs) pico %.4f\n", To,
                (double)To / AC_SR, mx);
    return 0;
}

/* =================================================================== */
/* DiT (flow matching, 32 camadas, adaLN)                              */
/* =================================================================== */

typedef struct {
    int    T, Tp, Lc;
    float *inp;   /* [T][192]                    */
    float *h;     /* [Tp][2560]                  */
    float *nrm;
    float *q, *k, *v, *ao, *att, *tmp, *g, *u, *d;
    float *scr;
    float *enc;   /* [Lc][2560]                  */
    float *ek, *ev; /* [32][Lc][1024]            */
    float *emb;   /* [2560]                      */
    float *prj;   /* [6][2560]                   */
} DW;

static void dw_free(DW *w)
{
    free(w->inp); free(w->h); free(w->nrm); free(w->q); free(w->k); free(w->v);
    free(w->ao); free(w->att); free(w->tmp); free(w->g); free(w->u); free(w->d);
    free(w->scr); free(w->enc); free(w->ek); free(w->ev); free(w->emb);
    free(w->prj);
    memset(w, 0, sizeof *w);
}

static int dw_init(DW *w, int T, int Lc)
{
    memset(w, 0, sizeof *w);
    w->T = T;
    w->Tp = (T + AC_PATCH - 1) / AC_PATCH;
    w->Lc = Lc;
    const size_t Tp = (size_t)w->Tp, H = AC_D_H, QD = AC_D_NH * AC_D_HD;
    const size_t KD = AC_D_NKV * AC_D_HD;
    w->inp = malloc((size_t)T * AC_IN_CH * sizeof(float));
    w->h = malloc(Tp * H * sizeof(float));
    w->nrm = malloc(Tp * H * sizeof(float));
    w->q = malloc(Tp * QD * sizeof(float));
    w->k = malloc(Tp * KD * sizeof(float));
    w->v = malloc(Tp * KD * sizeof(float));
    w->ao = malloc(Tp * QD * sizeof(float));
    w->att = malloc(Tp * H * sizeof(float));
    w->tmp = malloc(Tp * H * sizeof(float));
    w->g = malloc(Tp * AC_D_FF * sizeof(float));
    w->u = malloc(Tp * AC_D_FF * sizeof(float));
    w->d = malloc(Tp * H * sizeof(float));
    /* o cross-attn varre Lc posicoes: precisa do maior dos dois */
    w->scr = malloc(((Tp > (size_t)Lc ? Tp : (size_t)Lc) + 8) * sizeof(float));
    w->enc = malloc((size_t)Lc * H * sizeof(float));
    w->ek = malloc(AC_D_NL * (size_t)Lc * KD * sizeof(float));
    w->ev = malloc(AC_D_NL * (size_t)Lc * KD * sizeof(float));
    w->emb = malloc(H * sizeof(float));
    w->prj = malloc(6 * H * sizeof(float));
    if (!w->inp || !w->h || !w->nrm || !w->q || !w->k || !w->v || !w->ao ||
        !w->att || !w->tmp || !w->g || !w->u || !w->d || !w->scr || !w->enc ||
        !w->ek || !w->ev || !w->emb || !w->prj) {
        dw_free(w);
        return -1;
    }
    return 0;
}

/* ---- diagnostico opt-in: AC_DIAG=1 imprime a tabela por camada ----
 * Invariante que este rastro existe para vigiar: depois de um bloco residual
 * a norma NUNCA pode cair, e nao deve multiplicar por ordens de grandeza.
 * Foi assim que o bug do rms_rows in-place apareceu (self_h < in). */
static int diag_on(void)
{
    static int on = -1;
    if (on < 0)
        on = getenv("AC_DIAG") != NULL;
    return on;
}

static void diag(int L, const char *what, const float *buf, size_t n)
{
    if (!diag_on())
        return;
    char tg[32];
    snprintf(tg, sizeof tg, "d.L%d.%s", L, what);
    stats(tg, buf, n);
}

static double rms_of(const float *x, uint64_t n)
{
    double acc = 0.0;
    for (uint64_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    return n ? sqrt(acc / (double)n) : 0.0;
}

/*
 * Limites do invariante do fluxo residual (ver acestep_resid_check).
 * Calibragem medida no modelo real, com a referencia do diffusers
 * (AceStepTransformerBlock): o maior crescimento legitimo observado e o MLP da
 * camada 0, 20,8x (28,2 -> 587), porque o fluxo nasce ~2 ordens de grandeza
 * abaixo do equilibrio e o MLP e quadratico na entrada. Um limite de 10x
 * dispararia em toda geracao por comportamento correto. 100x deixa folga de ~5x
 * sobre o legitimo e ainda pega a classe de bug que interessa: modulacao errada
 * por ordens de grandeza (1e3..1e5) -- e a regra de nao desabar continua
 * pegando o residuo sobrescrito, que foi o bug real.
 */
#define AC_RESID_QUEDA_MIN 0.5    /* pode oscilar, nao pode desabar */
#define AC_RESID_CRESC_MAX 100.0  /* duas ordens de grandeza por bloco */

/*
 * Invariante do fluxo residual: num bloco residual a norma nao pode
 * desabar (sinal de que o residuo foi sobrescrito em vez de somado) nem
 * crescer mais de uma ordem de grandeza de uma vez. Devolve 0 se esta
 * dentro do esperado, -1 se violou, e escreve o motivo em why.
 */
int acestep_resid_check(const char *bloco, double antes, double depois,
                        char *why, size_t wn)
{
    const double ref = antes > 0.0 ? antes : 1e-30;
    const double razao = depois / ref;
    if (razao < AC_RESID_QUEDA_MIN) {
        snprintf(why, wn, "%s: norma caiu %.3g -> %.3g (%.2fx): residuo sobrescrito?",
                 bloco, antes, depois, razao);
        return -1;
    }
    if (razao > AC_RESID_CRESC_MAX) {
        snprintf(why, wn, "%s: norma cresceu %.3g -> %.3g (%.1fx, limite %.1fx)",
                 bloco, antes, depois, razao, (double)AC_RESID_CRESC_MAX);
        return -1;
    }
    return 0;
}

/* aplica o invariante em todas as camadas, sem excecao */
static void resid_guard(int L, const char *bloco, double antes, double depois)
{
    char why[256];
    if (acestep_resid_check(bloco, antes, depois, why, sizeof why) != 0)
        fprintf(stderr, "acestep: INVARIANTE RESIDUAL camada %d: %s\n", L, why);
}

/*
 * Diagnostico do sampler (AC_VSTATS=1): a rede prediz velocidade?
 *
 * Em flow matching, v = x1 - x0 com x_t = (1-t)*x0 + t*x1. Assinaturas em
 * t=1 (x_t = x1, i.i.d.):
 *  - velocidade correta: v ~ x1 (o otimo condicional, ja' que E[x0|x1] ~ 0)
 *    => corr(v,x) ~ +1, rms(v) ~ rms(x), ac1(v) ~ 0; o alvo empirico
 *    v = x1 - x0 teria corr 1/sqrt(2) e rms sqrt(2)*rms(x).
 *  - x0 previsto: corr(v,x) ~ 0, rms(v) ~ escala do latente (~1) e ac1(v)
 *    alto (latente e' liso no tempo).
 *  - campo degradado (o nosso caso): corr positiva porem baixa, rms menor
 *    que o esperado e ac1(v) intermediario (mistura de x1 com um componente
 *    liso).
 */
/* autocorrelacao temporal de um canal (media removida) para lags 1..nl */
static void ac_chan(const double *b, int T, int C, int c, int nl, double *ac)
{
    double m = 0.0;
    for (int t = 0; t < T; t++)
        m += b[(size_t)t * C + c];
    m /= T;
    double d0 = 0.0;
    for (int t = 0; t < T; t++) {
        const double d = b[(size_t)t * C + c] - m;
        d0 += d * d;
    }
    for (int lag = 1; lag <= nl; lag++) {
        double s = 0.0;
        for (int t = 0; t + lag < T; t++)
            s += (b[(size_t)t * C + c] - m) * (b[(size_t)(t + lag) * C + c] - m);
        ac[lag - 1] = s / (d0 + 1e-30);
    }
}

/* AC_TSER=1: autocorrelacao lag 1..8 POR CANAL de x0_hat = x - t*v e de x.
 * Em p1 o x ainda e o ruido inicial, entao a comparacao x0 vs ruido sai direto. */
static void ac_tser(int passo, float t, const float *x, const float *v, int T, int C)
{
    enum { NL = 8 };
    const size_t n = (size_t)T * C;
    double *x0 = malloc(n * sizeof(double));
    double *xr = malloc(n * sizeof(double));
    double *a0 = malloc(NL * sizeof(double));
    double *ar = malloc(NL * sizeof(double));
    if (!x0 || !xr || !a0 || !ar) {
        free(x0); free(xr); free(a0); free(ar);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        x0[i] = (double)x[i] - (double)t * v[i];
        xr[i] = (double)x[i];
    }
    double m0[NL], lo0[NL], hi0[NL], mr[NL], lor[NL], hir[NL];
    int k0[NL], kr[NL];
    for (int l = 0; l < NL; l++) {
        m0[l] = mr[l] = 0.0;
        lo0[l] = lor[l] = 9.0;
        hi0[l] = hir[l] = -9.0;
        k0[l] = kr[l] = 0;
    }
    for (int c = 0; c < C; c++) {
        ac_chan(x0, T, C, c, NL, a0);
        ac_chan(xr, T, C, c, NL, ar);
        for (int l = 0; l < NL; l++) {
            m0[l] += a0[l]; mr[l] += ar[l];
            if (a0[l] < lo0[l]) lo0[l] = a0[l];
            if (a0[l] > hi0[l]) hi0[l] = a0[l];
            if (ar[l] < lor[l]) lor[l] = ar[l];
            if (ar[l] > hir[l]) hir[l] = ar[l];
            if (a0[l] > 0.5) k0[l]++;
            if (ar[l] > 0.5) kr[l]++;
        }
    }
    fprintf(stderr, "  [tser p%d] autocorrelacao temporal por canal (%d canais, %d quadros)\n",
            passo, C, T);
    fprintf(stderr, "    lag |    x0_hat:  media    min    max  n>0.5 |   ruido x:  media    min    max  n>0.5\n");
    for (int l = 0; l < NL && l < T - 1; l++) {
        fprintf(stderr, "      %d |      %+8.4f %+6.3f %+6.3f %4d/%d |     %+8.4f %+6.3f %+6.3f %4d/%d\n",
                l + 1, m0[l] / C, lo0[l], hi0[l], k0[l], C,
                mr[l] / C, lor[l], hir[l], kr[l], C);
    }
    free(x0); free(xr); free(a0); free(ar);
}

static void vstats(int passo, float t, const float *x, const float *v, int T, int C)
{
    const size_t n = (size_t)T * C;
    double sx2 = 0.0, sv2 = 0.0, sxv = 0.0;
    for (size_t i = 0; i < n; i++) {
        sx2 += (double)x[i] * x[i];
        sv2 += (double)v[i] * v[i];
        sxv += (double)x[i] * v[i];
    }
    const double rx = sqrt(sx2 / n), rv = sqrt(sv2 / n);
    const double corr = sxv / (sqrt(sx2) * sqrt(sv2) + 1e-30);
    double num = 0.0, den = 0.0, ax = 0.0, dx = 0.0;
    double av = 0.0, dv = 0.0;
    for (int c = 0; c < C; c++)
        for (int tt = 0; tt + 1 < T; tt++) {
            const double a = (double)x[(size_t)tt * C + c] - t * v[(size_t)tt * C + c];
            const double b = (double)x[(size_t)(tt + 1) * C + c] - t * v[(size_t)(tt + 1) * C + c];
            num += a * b;
            den += a * a;
            ax += (double)x[(size_t)tt * C + c] * x[(size_t)(tt + 1) * C + c];
            dx += (double)x[(size_t)tt * C + c] * x[(size_t)tt * C + c];
            av += (double)v[(size_t)tt * C + c] * v[(size_t)(tt + 1) * C + c];
            dv += (double)v[(size_t)tt * C + c] * v[(size_t)tt * C + c];
        }
    fprintf(stderr,
            "  [vstats p%d] t=%.3f rms(x)=%.4f rms(v)=%.4f v/x=%.3f "
            "corr(v,x)=%+.4f ac1(x)=%+.4f ac1(v)=%+.4f ac1(x0_hat)=%+.4f\n",
            passo, t, rx, rv, rv / (rx + 1e-30), corr, ax / (dx + 1e-30),
            av / (dv + 1e-30), num / (den + 1e-30));
}

/* embedding senoidal + MLP do timestep; devolve emb [2560] e prj [6][2560] */
static void temb_of(AM *m, const char *base, float t, float *emb, float *prj)
{
    const int D = 256, half = D / 2;
    float sinus[256];
    const float ts = t * 1000.0f;
    for (int i = 0; i < half; i++) {
        const float fr = expf(-logf(10000.0f) * (float)i / (float)half);
        const float ang = ts * fr;
        sinus[i] = cosf(ang);
        sinus[i + half] = sinf(ang);
    }
    char nm[256];
    snprintf(nm, sizeof nm, "%s.linear_1.weight", base);
    float *t1 = malloc(AC_D_H * sizeof(float));
    if (!t1)
        return;
    lin(m, nm, NULL, sinus, t1);
    snprintf(nm, sizeof nm, "%s.linear_1.bias", base);
    GgufTensor *tb = at(m, nm);
    if (tb) {
        float *b = row_deq(m, nm, AC_D_H);
        if (b) {
            for (int i = 0; i < AC_D_H; i++) t1[i] += b[i];
            free(b);
        }
    }
    silu_inplace(t1, AC_D_H);
    snprintf(nm, sizeof nm, "%s.linear_2.weight", base);
    lin(m, nm, NULL, t1, emb);
    snprintf(nm, sizeof nm, "%s.linear_2.bias", base);
    tb = at(m, nm);
    if (tb) {
        float *b = row_deq(m, nm, AC_D_H);
        if (b) {
            for (int i = 0; i < AC_D_H; i++) emb[i] += b[i];
            free(b);
        }
    }
    free(t1);
    /* ref: timestep_proj = time_proj(act2(temb)) -- o SiLU vai numa COPIA;
     * o temb que modula o adaLN e a saida pura de linear_2 (sem ativacao). */
    float *act = malloc(AC_D_H * sizeof(float));
    if (!act)
        return;
    memcpy(act, emb, AC_D_H * sizeof(float));
    silu_inplace(act, AC_D_H);
    snprintf(nm, sizeof nm, "%s.time_proj.weight", base);
    if (lin(m, nm, NULL, act, prj) != 0)
        fprintf(stderr, "acestep: %s: matvec falhou\n", nm);
    free(act);
    snprintf(nm, sizeof nm, "%s.time_proj.bias", base);
    tb = at(m, nm);
    if (tb) {
        float *b = row_deq(m, nm, 6 * AC_D_H);
        if (b) {
            for (int i = 0; i < 6 * AC_D_H; i++) prj[i] += b[i];
            if (diag_on()) {
                fprintf(stderr, "  [diag] %-14s prj rms:", base);
                for (int si = 0; si < 6; si++)
                    fprintf(stderr, " %8.3f", (float)rms_of(prj + (size_t)si * AC_D_H, AC_D_H));
                fprintf(stderr, "\n");
            }
            free(b);
        }
    }
}

/* projeta a condicao no espaco do DiT e pre-calcula K/V do cross-attn */
static int dit_enc(DW *w, AM *m, const float *cond)
{
    GgufTensor *cw = at(m, "decoder.condition_embedder.weight");
    if (!cw)
        return -1;
    float *b = row_deq(m, "decoder.condition_embedder.bias", AC_D_H);
    for (int i = 0; i < w->Lc; i++) {
        if (matvec(cw->type, m->map + m->ix.data_offset + cw->offset, AC_D_H,
                   AC_E_H, cond + (size_t)i * AC_E_H,
                   w->enc + (size_t)i * AC_D_H) != 0) {
            free(b);
            return -1;
        }
        if (b)
            for (int c = 0; c < AC_D_H; c++)
                w->enc[(size_t)i * AC_D_H + c] += b[c];
    }
    free(b);

    const size_t KD = AC_D_NKV * AC_D_HD;
    for (int L = 0; L < AC_D_NL; L++) {
        char nm[256];
        float *ek = w->ek + (size_t)L * w->Lc * KD;
        float *ev = w->ev + (size_t)L * w->Lc * KD;
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.k_proj.weight", L);
        if (mm_rows(m, nm, w->enc, w->Lc, ek) != 0)
            return -1;
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.v_proj.weight", L);
        if (mm_rows(m, nm, w->enc, w->Lc, ev) != 0)
            return -1;
        /* k_norm por cabeca */
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.k_norm.weight", L);
        float *kn = row_deq(m, nm, AC_D_HD);
        if (!kn)
            return -1;
        for (int i = 0; i < w->Lc; i++)
            for (int h = 0; h < AC_D_NKV; h++)
                rms_apply(ek + ((size_t)i * AC_D_NKV + h) * AC_D_HD, kn, AC_D_HD,
                          AC_D_EPS);
        free(kn);
    }
    return 0;
}

/* um passo do DiT: entrada [T][192] em w->inp; saida v [T][64] */
/*
 * nrm = RMSNorm(h) * (1+sc) + sh, com o fluxo residual (w->h) INTACTO.
 * Unico lugar do DiT que normaliza: normalizar w->h in-place foi o bug que
 * multiplicava a magnitude por (1+scale) a cada bloco e virava a saida em ruido.
 * Com sh == NULL e sc == NULL faz so a norma (cross-attn).
 */
static int adaLN(AM *m, DW *w, const char *wn, int Tp, int H,
                 const float *sh, const float *sc)
{
    memcpy(w->nrm, w->h, (size_t)Tp * H * sizeof(float));
    if (rms_rows(m, wn, w->nrm, Tp, H, AC_D_EPS) != 0)
        return -1;
    if (!sh && !sc)
        return 0;
    for (int i = 0; i < Tp; i++)
        for (int c = 0; c < H; c++) {
            float *v = &w->nrm[(size_t)i * H + c];
            *v = *v * (1.0f + sc[c]) + sh[c];
        }
    return 0;
}

/* tabela scale_shift_table da camada L (6*H floats), NULL se ausente */
static float *ac_tbl(AM *m, int L)
{
    char nm[128];
    snprintf(nm, sizeof nm, "decoder.layers.%d.scale_shift_table", L);
    return row_deq(m, nm, 6 * (uint64_t)AC_D_H);
}

/* rms de scale (secao 1) e cscale (secao 4): tabela da camada + prj_t + prj_r.
 * prj_r == NULL mede o caso "sem ramo r"; unico lugar que faz essa conta. */
static void ac_scale_of(const float *tbl, const float *prj_t, const float *prj_r,
                        double *scale, double *cscale)
{
    const size_t H = AC_D_H;
    double a1 = 0.0, a4 = 0.0;
    for (size_t c = 0; c < H; c++) {
        const double s1 = (double)tbl[H + c] + (double)prj_t[H + c] +
                          (prj_r ? (double)prj_r[H + c] : 0.0);
        const double s4 = (double)tbl[4 * H + c] + (double)prj_t[4 * H + c] +
                          (prj_r ? (double)prj_r[4 * H + c] : 0.0);
        a1 += s1 * s1;
        a4 += s4 * s4;
    }
    *scale = sqrt(a1 / H);
    *cscale = sqrt(a4 / H);
}

/* scale/cscale das camadas de referencia (L0/L16/L31) */
static void ac_layers_print(AM *m, const float *prj_t, const float *prj_r)
{
    static const int lay[3] = { 0, 16, 31 };
    for (int i = 0; i < 3; i++) {
        float *tbl = ac_tbl(m, lay[i]);
        double sc, cs;
        if (!tbl) {
            printf("    L%d ausente\n", lay[i]);
            continue;
        }
        ac_scale_of(tbl, prj_t, prj_r, &sc, &cs);
        printf("    L%-2d scale=%.2f cscale=%.2f\n", lay[i], sc, cs);
        free(tbl);
    }
}

/* as 6 secoes de um prj em uma linha */
static void ac_prj_print(const char *rot, const float *prj)
{
    static const char *sec[6] = { "shift", "scale", "gate", "cshift", "cscale", "cgate" };
    printf("%s", rot);
    for (int k = 0; k < 6; k++)
        printf(" %s=%.2f", sec[k], (float)rms_of(prj + (size_t)k * AC_D_H, AC_D_H));
    printf("\n");
}

/*
 * Grade 2-D (AC_RPROBE=grid): para cada t do schedule (AC_TS), o scale em L0
 * com r=0, o minimo/maximo ao longo de r em [0,1] e a referencia sem ramo r.
 * Mostra se o piso do scale se move ao longo do schedule ou e' constante.
 */
static int ac_rprobe_grid(AM *m)
{
    const int H = AC_D_H;
    const int N = 101;
    float *prj_t = malloc(6 * H * sizeof(float));
    float *prj_r = malloc(6 * H * sizeof(float));
    float *emb = malloc(H * sizeof(float));
    float *tbl0 = ac_tbl(m, 0);
    if (!prj_t || !prj_r || !emb || !tbl0) {
        free(prj_t);
        free(prj_r);
        free(emb);
        free(tbl0);
        return -1;
    }
    printf("grade t x r em L0 (%d pontos de r):\n", N);
    printf("  %-8s %-9s %-20s %-9s %-9s\n", "t", "r=0", "min (r)", "max", "sem r");
    for (int ti = 0; ti < 8; ti++) {
        const float t = AC_TS[ti];
        double sc0 = 0.0, cs, best = 1e9, worst = 0.0, best_r = 0.0, snor;
        temb_of(m, "decoder.time_embed", t, emb, prj_t);
        for (int i = 0; i < N; i++) {
            const float r = (float)i / (float)(N - 1);
            double sc;
            temb_of(m, "decoder.time_embed_r", r, emb, prj_r);
            ac_scale_of(tbl0, prj_t, prj_r, &sc, &cs);
            if (i == 0)
                sc0 = sc;
            if (sc < best) {
                best = sc;
                best_r = r;
            }
            if (sc > worst)
                worst = sc;
        }
        ac_scale_of(tbl0, prj_t, NULL, &snor, &cs);
        printf("  t=%.4f %-9.2f min=%-7.2f(r=%.2f) %-9.2f %.2f\n", t, sc0, best,
               best_r, worst, snor);
    }
    free(prj_t);
    free(prj_r);
    free(emb);
    free(tbl0);
    return 0;
}

/*
 * Sonda do ramo r (AC_RPROBE=<t>): avalia time_embed_r em varios r e mostra as
 * 6 secoes do prj e o scale/cscale que resultam em L0/L16/L31, sem inferencia.
 * Referencia (diffusers): timestep_r == timestep, logo o embutimento do ramo r
 * e' avaliado em (t - r) = 0. A sonda mede se algum outro r traz scale para O(1).
 */
static int ac_rprobe(AM *m, float tcur)
{
    const int H = AC_D_H;
    const float cand[] = { 0.0f, 1.0f / 22.0f, 0.9545454545f, 0.5f, 1.0f };
    const int ncand = (int)(sizeof cand / sizeof *cand);
    float *prj_t = malloc(6 * H * sizeof(float));
    float *prj_r = malloc(6 * H * sizeof(float));
    float *emb = malloc(H * sizeof(float));
    if (!prj_t || !prj_r || !emb) {
        free(prj_t);
        free(prj_r);
        free(emb);
        return -1;
    }
    printf("sonda do ramo r (t=%.3f, prj_t somado como na inferencia):\n", tcur);

    /* base: ramo r desligado (tabela + prj_t e' O(1)) */
    temb_of(m, "decoder.time_embed", tcur, emb, prj_t);
    ac_prj_print("  sem ramo r  prj_t rms:", prj_t);
    ac_layers_print(m, prj_t, NULL);

    for (int i = 0; i < ncand; i++) {
        const float r = cand[i];
        char rot[32];
        temb_of(m, "decoder.time_embed_r", r, emb, prj_r);
        snprintf(rot, sizeof rot, "  r=%.6f  prj_r rms:", r);
        ac_prj_print(rot, prj_r);
        ac_layers_print(m, prj_t, prj_r);
    }

    /* varredura: algum r em [0,1] leva scale a O(1)? (L0) */
    float *tbl0 = ac_tbl(m, 0);
    if (tbl0) {
        const int N = 101;
        double best = 1e9, worst = 0.0, best_r = 0.0;
        for (int i = 0; i < N; i++) {
            const float r = (float)i / (float)(N - 1);
            double sc, cs;
            temb_of(m, "decoder.time_embed_r", r, emb, prj_r);
            ac_scale_of(tbl0, prj_t, prj_r, &sc, &cs);
            if (sc < best) {
                best = sc;
                best_r = r;
            }
            if (sc > worst)
                worst = sc;
        }
        printf("  varredura r em [0,1] (101 pontos, L0): scale min=%.2f em r=%.2f, max=%.2f\n",
               best, best_r, worst);
        free(tbl0);
    }

    free(prj_t);
    free(prj_r);
    free(emb);
    return 0;
}

/* oraculo de um bloco do DiT em dupla precisao (AC_ORACLE=<camada>) */
#include "acestep_oracle.inc"

static int dit_forward(DW *w, AM *m, float *out)
{
    const int Tp = w->Tp, H = AC_D_H;
    {
        const char *orc = getenv("AC_ORACLE");
        if (orc && !g_os.on)
            osnap_init(orc[0] ? atoi(orc) : 0, Tp);
    }
    /* ablacoes estruturais: AC_ABL=rope,mask (comparacao com a referencia) */
    const char *abl = getenv("AC_ABL");
    const int abl_rope = abl && strstr(abl, "rope") != NULL;
    const int abl_mask = abl && strstr(abl, "mask") != NULL;
    char nm[256];

    /* proj_in: Conv1d k=2 s=2, 192 -> 2560 */
    {
        CW c;
        if (cw_load_plain(m, "decoder.proj_in.1", AC_PATCH, AC_IN_CH, AC_D_H, 0, &c) != 0)
            return -1;
        float *y = NULL;
        int To = 0;
        int r = conv1d(&c, w->inp, w->T, AC_PATCH, 0, 1, &y, &To);
        cw_free(&c);
        if (r != 0 || To != Tp) {
            free(y);
            return -1;
        }
        memcpy(w->h, y, (size_t)Tp * H * sizeof(float));
        free(y);
        if (diag_on()) stats("proj_in_out", w->h, (size_t)Tp * H);
    }

    /* escala/deslocamento globais: tabela (2 x 2560) + emb */
    float *ost = row_deq(m, "decoder.scale_shift_table", 2 * (uint64_t)H);
    if (!ost)
        return -1;

    if (getenv("AC_TRACE")) {
        static const char *wn[4] = {
            "decoder.layers.0.self_attn.q_proj.weight",
            "decoder.layers.0.self_attn.k_proj.weight",
            "decoder.layers.0.self_attn.v_proj.weight",
            "decoder.layers.0.mlp.down_proj.weight" };
        for (int i = 0; i < 4; i++) {
            GgufTensor *t = at(m, wn[i]);
            if (!t) continue;
            float *row = malloc(t->dims[0] * sizeof(float));
            deq_row(t->type, m->map + m->ix.data_offset + t->offset, row, t->dims[0]);
            char tg[48];
            snprintf(tg, sizeof tg, "w:%s(%s)", wn[i] + 24, ggml_type_name(t->type));
            stats(tg, row, t->dims[0]);
            /* sanidade do matvec: com x = 1, y[r] deve ser a soma da linha r */
            float *xx = malloc(t->dims[0] * sizeof(float));
            float *yy = malloc(t->dims[1] * sizeof(float));
            for (uint64_t c = 0; c < t->dims[0]; c++) xx[c] = 1.0f;
            matvec(t->type, m->map + m->ix.data_offset + t->offset, t->dims[1],
                   t->dims[0], xx, yy);
            double s0 = 0.0;
            for (uint64_t c = 0; c < t->dims[0]; c++) s0 += (double)row[c];
            fprintf(stderr, "      soma_linha0=%.4f matvec[0]=%.4f\n", s0, yy[0]);
            free(xx); free(yy); free(row);
        }
    }

    for (int L = 0; L < AC_D_NL; L++) {
        const double r_in = rms_of(w->h, (size_t)Tp * H);
        OS_TAKE(h_in, w->h, (size_t)Tp * H);
        diag(L, "in", w->h, (size_t)Tp * H);
        float *tbl = NULL;
        {
            snprintf(nm, sizeof nm, "decoder.layers.%d.scale_shift_table", L);
            tbl = row_deq(m, nm, 6 * (uint64_t)H);
            if (!tbl) {
                free(ost);
                return -1;
            }
        }
        float *shift = malloc(H * sizeof(float));
        float *scale = malloc(H * sizeof(float));
        float *gate = malloc(H * sizeof(float));
        float *cshift = malloc(H * sizeof(float));
        float *cscale = malloc(H * sizeof(float));
        float *cgate = malloc(H * sizeof(float));
        if (!shift || !scale || !gate || !cshift || !cscale || !cgate) {
            free(tbl); free(ost);
            free(shift); free(scale); free(gate);
            free(cshift); free(cscale); free(cgate);
            return -1;
        }
        for (int c = 0; c < H; c++) {
            shift[c] = tbl[(size_t)0 * H + c] + w->prj[(size_t)0 * H + c];
            scale[c] = tbl[(size_t)1 * H + c] + w->prj[(size_t)1 * H + c];
            gate[c] = tbl[(size_t)2 * H + c] + w->prj[(size_t)2 * H + c];
            cshift[c] = tbl[(size_t)3 * H + c] + w->prj[(size_t)3 * H + c];
            cscale[c] = tbl[(size_t)4 * H + c] + w->prj[(size_t)4 * H + c];
            cgate[c] = tbl[(size_t)5 * H + c] + w->prj[(size_t)5 * H + c];
        }
        free(tbl);
        if (diag_on()) {
            static const char *sec[6] = { "shift", "scale", "gate", "cshift", "cscale", "cgate" };
            const float *b6[6] = { shift, scale, gate, cshift, cscale, cgate };
            fprintf(stderr, "  [diag] L%-2d adaln rms:", L);
            for (int si = 0; si < 6; si++)
                fprintf(stderr, " %s=%.2f", sec[si], (float)rms_of(b6[si], H));
            fprintf(stderr, "\n");
        }

        /* ---- self-attention com adaLN ---- */
        snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn_norm.weight", L);
        if (adaLN(m, w, nm, Tp, H, shift, scale) != 0)
            goto layer_fail;
        diag(L, "self_norm", w->nrm, (size_t)Tp * H);
        OS_TAKE(self_norm, w->nrm, (size_t)Tp * H);
        snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.q_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->q) != 0) goto layer_fail;
        snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.k_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->k) != 0) goto layer_fail;
        snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.v_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->v) != 0) goto layer_fail;
        {
            float *qn, *kn;
            snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.q_norm.weight", L);
            qn = row_deq(m, nm, AC_D_HD);
            snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.k_norm.weight", L);
            kn = row_deq(m, nm, AC_D_HD);
            if (!qn || !kn) {
                free(qn); free(kn);
                goto layer_fail;
            }
            for (int i = 0; i < Tp; i++) {
                for (int h = 0; h < AC_D_NH; h++)
                    rms_apply(w->q + ((size_t)i * AC_D_NH + h) * AC_D_HD, qn,
                              AC_D_HD, AC_D_EPS);
                for (int h = 0; h < AC_D_NKV; h++)
                    rms_apply(w->k + ((size_t)i * AC_D_NKV + h) * AC_D_HD, kn,
                              AC_D_HD, AC_D_EPS);
            }
            free(qn); free(kn);
        }
        diag(L, "q", w->q, (size_t)Tp * AC_D_NH * AC_D_HD);
        if (!abl_rope)
            rope_qwen(w->q, w->k, Tp, AC_D_NH, AC_D_NKV, AC_D_HD, AC_D_THETA);
        OS_TAKE(q, w->q, (size_t)Tp * AC_D_NH * AC_D_HD);
        OS_TAKE(k, w->k, (size_t)Tp * AC_D_NKV * AC_D_HD);
        OS_TAKE(v, w->v, (size_t)Tp * AC_D_NKV * AC_D_HD);
        attn_heads(w->q, w->k, w->v, Tp, AC_D_NH, AC_D_NKV, AC_D_HD, 0,
                   (L % 2 == 0 && !abl_mask) ? AC_D_WINDOW : 0, w->ao, w->scr);
        diag(L, "attn", w->ao, (size_t)Tp * AC_D_NH * AC_D_HD);
        OS_TAKE(ao, w->ao, (size_t)Tp * AC_D_NH * AC_D_HD);
        snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.o_proj.weight", L);
        if (mm_rows(m, nm, w->ao, Tp, w->tmp) != 0) goto layer_fail;
        for (size_t i = 0; i < (size_t)Tp * H; i++)
            w->tmp[i] *= gate[i % (size_t)H];
        for (size_t i = 0; i < (size_t)Tp * H; i++)
            w->h[i] += w->tmp[i];
        diag(L, "self", w->tmp, (size_t)Tp * H);
        diag(L, "self_h", w->h, (size_t)Tp * H);
        OS_TAKE(h1, w->h, (size_t)Tp * H);
        const double r_self = rms_of(w->h, (size_t)Tp * H);
        resid_guard(L, "self_attn", r_in, r_self);

        /* ---- cross-attention ---- */
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn_norm.weight", L);
        if (adaLN(m, w, nm, Tp, H, NULL, NULL) != 0)
            goto layer_fail;
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.q_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->q) != 0) goto layer_fail;
        {
            float *qn;
            snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.q_norm.weight", L);
            qn = row_deq(m, nm, AC_D_HD);
            if (!qn) goto layer_fail;
            for (int i = 0; i < Tp; i++)
                for (int h = 0; h < AC_D_NH; h++)
                    rms_apply(w->q + ((size_t)i * AC_D_NH + h) * AC_D_HD, qn,
                              AC_D_HD, AC_D_EPS);
            free(qn);
        }
        {
            const size_t KD = AC_D_NKV * AC_D_HD;
            float *ek = w->ek + (size_t)L * w->Lc * KD;
            float *ev = w->ev + (size_t)L * w->Lc * KD;
            const int rep = AC_D_NH / AC_D_NKV;
            const float sc = 1.0f / sqrtf((float)AC_D_HD);
            for (int h = 0; h < AC_D_NH; h++) {
                const int kh = h / rep;
                for (int i = 0; i < Tp; i++) {
                    const float *qi = w->q + ((size_t)i * AC_D_NH + h) * AC_D_HD;
                    float mx = -1e30f;
                    for (int j = 0; j < w->Lc; j++) {
                        const float *kj = ek + ((size_t)j * AC_D_NKV + kh) * AC_D_HD;
                        double acc = 0.0;
                        for (int d = 0; d < AC_D_HD; d++)
                            acc += (double)qi[d] * (double)kj[d];
                        w->scr[j] = (float)acc * sc;
                        if (w->scr[j] > mx) mx = w->scr[j];
                    }
                    double sum = 0.0;
                    for (int j = 0; j < w->Lc; j++) {
                        w->scr[j] = expf(w->scr[j] - mx);
                        sum += w->scr[j];
                    }
                    const float inv = (float)(1.0 / (sum + 1e-20));
                    float *o = w->ao + ((size_t)i * AC_D_NH + h) * AC_D_HD;
                    for (int d = 0; d < AC_D_HD; d++)
                        o[d] = 0.0f;
                    for (int j = 0; j < w->Lc; j++) {
                        const float ww = w->scr[j] * inv;
                        const float *vj = ev + ((size_t)j * AC_D_NKV + kh) * AC_D_HD;
                        for (int d = 0; d < AC_D_HD; d++)
                            o[d] += ww * vj[d];
                    }
                }
            }
        }
        snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.o_proj.weight", L);
        if (mm_rows(m, nm, w->ao, Tp, w->tmp) != 0) goto layer_fail;
        for (size_t i = 0; i < (size_t)Tp * H; i++)
            w->h[i] += w->tmp[i];
        diag(L, "cross", w->tmp, (size_t)Tp * H);
        diag(L, "cross_h", w->h, (size_t)Tp * H);
        OS_TAKE(h2, w->h, (size_t)Tp * H);
        const double r_cross = rms_of(w->h, (size_t)Tp * H);
        resid_guard(L, "cross_attn", r_self, r_cross);

        /* ---- MLP com adaLN ---- */
        snprintf(nm, sizeof nm, "decoder.layers.%d.mlp_norm.weight", L);
        if (adaLN(m, w, nm, Tp, H, cshift, cscale) != 0)
            goto layer_fail;
        snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.gate_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->g) != 0) goto layer_fail;
        snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.up_proj.weight", L);
        if (mm_rows(m, nm, w->nrm, Tp, w->u) != 0) goto layer_fail;
        /* decomposicao do MLP em todas as camadas: foi o que mostrou que o
         * pico da camada 0 vem da entrada quadratica, nao de peso lido errado */
        diag(L, "mlp_in", w->nrm, (size_t)Tp * H);
        OS_TAKE(mlp_norm, w->nrm, (size_t)Tp * H);
        diag(L, "gate", w->g, (size_t)Tp * AC_D_FF);
        diag(L, "up", w->u, (size_t)Tp * AC_D_FF);
        OS_TAKE(g, w->g, (size_t)Tp * AC_D_FF);
        OS_TAKE(u, w->u, (size_t)Tp * AC_D_FF);
        silu_inplace(w->g, (size_t)Tp * AC_D_FF);
        for (size_t i = 0; i < (size_t)Tp * AC_D_FF; i++)
            w->g[i] *= w->u[i];
        diag(L, "silu_gu", w->g, (size_t)Tp * AC_D_FF);
        OS_TAKE(gu, w->g, (size_t)Tp * AC_D_FF);
        snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.down_proj.weight", L);
        if (mm_rows(m, nm, w->g, Tp, w->d) != 0) goto layer_fail;
        for (size_t i = 0; i < (size_t)Tp * H; i++)
            w->h[i] += w->d[i] * cgate[i % (size_t)H];
        diag(L, "mlpout", w->d, (size_t)Tp * H);
        OS_TAKE(d, w->d, (size_t)Tp * H);
        diag(L, "mlp_h", w->h, (size_t)Tp * H);
        OS_TAKE(h3, w->h, (size_t)Tp * H);
        if (g_os.on && L == g_os.L)
            os_run(m, w, L, Tp);
        resid_guard(L, "mlp", r_cross, rms_of(w->h, (size_t)Tp * H));

        free(shift); free(scale); free(gate);
        free(cshift); free(cscale); free(cgate);
        if (getenv("AC_TRACE") && (L < 2 || L == 15 || L == 31)) {
            char tg[32];
            snprintf(tg, sizeof tg, "h%d", L);
            stats(tg, w->h, (size_t)Tp * H);
        }
        if ((L & 7) == 7)
            fprintf(stderr, "  [dit] camada %d/%d ok\n", L + 1, AC_D_NL);
        continue;
layer_fail:
        free(shift); free(scale); free(gate);
        free(cshift); free(cscale); free(cgate);
        free(ost);
        return -1;
    }

    /* norm_out com escala/deslocamento globais */
    if (rms_rows(m, "decoder.norm_out.weight", w->h, Tp, H, AC_D_EPS) != 0) {
        free(ost);
        return -1;
    }
    for (int i = 0; i < Tp; i++)
        for (int c = 0; c < H; c++) {
            const float sh = ost[(size_t)0 * H + c] + w->emb[c];
            const float sc = ost[(size_t)1 * H + c] + w->emb[c];
            w->h[(size_t)i * H + c] = w->h[(size_t)i * H + c] * (1.0f + sc) + sh;
        }
    free(ost);
    if (getenv("AC_TRACE")) stats("norm_out", w->h, (size_t)Tp * H);

    /* proj_out: ConvTranspose1d k=2 s=2, 2560 -> 64 */
    {
        CW c;
        if (cw_load_plain(m, "decoder.proj_out.1", AC_PATCH, AC_D_H, AC_FEAT, 1, &c) != 0)
            return -1;
        float *y = NULL;
        int To = 0;
        int r = conv_t(&c, w->h, Tp, AC_PATCH, 0, &y, &To);
        cw_free(&c);
        if (r != 0 || To != w->T) {
            free(y);
            return -1;
        }
        memcpy(out, y, (size_t)To * AC_FEAT * sizeof(float));
        free(y);
    }
    return 0;
}

/* ---------------- amostrador (Euler, shift 3, 8 passos) ---------------- */

typedef struct { uint64_t s; } RNG;

static float rng_gauss(RNG *r)
{
    /* xorshift64* + Box-Muller */
    double u1, u2;
    r->s ^= r->s >> 12; r->s ^= r->s << 25; r->s ^= r->s >> 27;
    uint64_t a = r->s * 2685821657736338717ULL;
    r->s ^= r->s >> 12; r->s ^= r->s << 25; r->s ^= r->s >> 27;
    uint64_t b = r->s * 2685821657736338717ULL;
    u1 = ((a >> 11) + 0.5) / 9007199254740992.0;
    u2 = ((b >> 11) + 0.5) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}
/* =================================================================== */
/* Driver                                                             */
/* =================================================================== */

/*
 * AC_DUMP=<base> grava vetores float32 em <base> (latente final), <base>.x1
 * (ruido inicial) e <base>.cond (condicao), para comparar execucoes com o
 * mesmo seed. Unico ponto de escrita; base NULL nao faz nada.
 */
static void ac_dump(const char *base, const char *suf, const float *v, size_t n)
{
    if (!base || !v)
        return;
    char path[512];
    snprintf(path, sizeof path, "%s%s", base, suf);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "acestep: nao abriu %s\n", path);
        return;
    }
    if (fwrite(v, sizeof(float), n, f) != n)
        fprintf(stderr, "acestep: escrita incompleta em %s\n", path);
    fclose(f);
}

int acestep_generate(const char *dit_path, const char *vae_path,
                     const char *txt_path, const char *caption,
                     const char *lyrics, const char *metas, const char *lang,
                     float duration, int steps, const char *wavpath,
                     int stage, int verbose)
{
    AM dit, txt;
    memset(&dit, 0, sizeof dit);
    memset(&txt, 0, sizeof txt);
    dit.fd = -1;
    txt.fd = -1;
    if (am_open(&dit, dit_path) != 0)
        return 1;
    if (am_open(&txt, txt_path) != 0) {
        am_close(&dit);
        return 1;
    }
    fprintf(stderr, "acestep: dit %llu tensores, texto %llu tensores\n",
            (unsigned long long)dit.ix.n_tensors,
            (unsigned long long)txt.ix.n_tensors);

    /* manifesto: falha alto e nomeia o tensor se o arquivo nao servir */
    dit.role = "dit";
    txt.role = "txt";
    int ausentes = ac_manifest_dit(&dit);
    AM *enc = find_t(&dit, "encoder.lyric_encoder.embed_tokens.weight") ? &dit : &txt;
    ausentes += ac_manifest_enc(enc, "encoder.lyric_encoder", 8);
    ausentes += ac_manifest_enc(enc, "encoder.timbre_encoder", 4);
    if (ausentes) {
        fprintf(stderr,
                "acestep: manifesto incompleto (%d tensores); modelo "
                "incompativel com este motor\n", ausentes);
        am_close(&dit);
        am_close(&txt);
        return 1;
    }

    ac_prog("codificando texto e letra", 0, 1);

    const char *rprobe = getenv("AC_RPROBE");
    if (rprobe) {
        if (strncmp(rprobe, "grid", 4) == 0) {
            ac_rprobe_grid(&dit);
        } else {
            /* AC_RPROBE=<t> escolhe o t avaliado (ex.: 0.5); sem valor util usa 1.0 */
            const double tr = rprobe[0] ? atof(rprobe) : 0.0;
            ac_rprobe(&dit, (tr > 0.0 && tr <= 1.0) ? (float)tr : 1.0f);
        }
        am_close(&dit);
        am_close(&txt);
        return 0;
    }

    const char *dump = getenv("AC_DUMP");  /* ver ac_dump() */

    char prompt[4096], lyr[8192];
    snprintf(prompt, sizeof prompt,
             "# Instruction\nFill the audio semantic mask based on the given "
             "conditions:\n\n# Caption\n%s\n\n# Metas\n%s<|endoftext|>\n",
             caption ? caption : "", metas ? metas : "");
    snprintf(lyr, sizeof lyr, "# Languages\n%s\n\n# Lyric\n%s<|endoftext|>",
             (lang && lang[0]) ? lang : "en", lyrics ? lyrics : "");

    Tok *tk = NULL;
    char err[256];
    if (tok_load(&tk, txt_path, err, sizeof err) != 0) {
        fprintf(stderr, "acestep: tokenizer: %s\n", err);
        am_close(&dit);
        am_close(&txt);
        return 1;
    }

    /* ---- texto -> 1024 -> 2048 ---- */
    float *th = NULL;
    int tt = 0;
    if (text_encode(&txt, tk, prompt, &th, &tt) != 0) {
        fprintf(stderr, "acestep: text encoder falhou\n");
        tok_free(tk); am_close(&dit); am_close(&txt);
        return 1;
    }
    if (verbose)
        stats("text_enc", th, (size_t)tt * AC_TX_H);

    GgufTensor *tp = at(&dit, "encoder.text_projector.weight");
    float *te = malloc((size_t)tt * AC_E_H * sizeof(float));
    if (!tp || !te) {
        fprintf(stderr, "acestep: text_projector ausente\n");
        free(th); free(te); tok_free(tk); am_close(&dit); am_close(&txt);
        return 1;
    }
    for (int i = 0; i < tt; i++)
        if (matvec(tp->type, dit.map + dit.ix.data_offset + tp->offset, AC_E_H,
                   AC_TEXT_H, th + (size_t)i * AC_TEXT_H,
                   te + (size_t)i * AC_E_H) != 0)
            break;
    free(th);

    /* ---- letra ---- */
    float *lh = NULL;
    int lt = 0;
    if (lyric_encode(&txt, &dit, tk, lyr, &lh, &lt) != 0) {
        fprintf(stderr, "acestep: lyric encoder falhou\n");
        free(te); tok_free(tk); am_close(&dit); am_close(&txt);
        return 1;
    }
    tok_free(tk);

    /* ---- silence_latent (64 x 15000) ---- */
    GgufTensor *slt = at(&dit, "silence_latent");
    if (!slt) {
        fprintf(stderr, "acestep: silence_latent ausente\n");
        free(te); free(lh); am_close(&dit); am_close(&txt);
        return 1;
    }
    const int slen = (int)slt->dims[1];
    float *silence = row_deq(&dit, "silence_latent", (uint64_t)slen * AC_FEAT);
    if (!silence) {
        free(te); free(lh); am_close(&dit); am_close(&txt);
        return 1;
    }

    /* ---- timbre (usa o silence_latent como referencia) ---- */
    float *tb = NULL;
    if (timbre_encode(&dit, silence, slen, &tb) != 0) {
        fprintf(stderr, "acestep: timbre encoder falhou\n");
        free(silence); free(te); free(lh); am_close(&dit); am_close(&txt);
        return 1;
    }

    /* ---- condicao [letra ; timbre ; texto] ---- */
    const int Lc = lt + 1 + tt;
    float *cond = malloc((size_t)Lc * AC_E_H * sizeof(float));
    if (!cond) {
        free(silence); free(te); free(lh); free(tb);
        am_close(&dit); am_close(&txt);
        return 1;
    }
    memcpy(cond, lh, (size_t)lt * AC_E_H * sizeof(float));
    memcpy(cond + (size_t)lt * AC_E_H, tb, (size_t)AC_E_H * sizeof(float));
    memcpy(cond + (size_t)(lt + 1) * AC_E_H, te, (size_t)tt * AC_E_H * sizeof(float));
    free(te);
    free(lh);
    free(tb);
    if (verbose)
        stats("cond", cond, (size_t)Lc * AC_E_H);

    int T = (int)(duration * (float)AC_FPS);
    if (T < 8)
        T = 8;
    if (T % 2)
        T++;
    if (T > slen)
        T = slen & ~1;

    /* Decodificar um latente pronto (AC_VAE_IN) nao precisa do DiT: pula a
     * amostragem e vai direto ao VAE. */
    const char *vae_in = getenv("AC_VAE_IN");
    float *v = NULL;
    float *x = NULL;
    if (vae_in && stage != 5) {
        x = malloc((size_t)T * AC_FEAT * sizeof(float));
        if (!x) {
            free(cond);
            free(silence);
            am_close(&dit);
            am_close(&txt);
            return 1;
        }
    }
    if (stage == 5) {
        x = malloc((size_t)T * AC_FEAT * sizeof(float));
        if (x)
            for (int t = 0; t < T; t++)
                memcpy(x + (size_t)t * AC_FEAT,
                       silence + (size_t)(t % slen) * AC_FEAT,
                       AC_FEAT * sizeof(float));
        if (x) stats("silence_in", x, (size_t)T * AC_FEAT);
    }
    if (stage >= 3 && stage != 5 && !vae_in) {
        /* contexto: [silence (64) ; mascara (64)] por quadro */
        float *ctx = malloc((size_t)T * AC_IN_CH * sizeof(float));
        x = malloc((size_t)T * AC_FEAT * sizeof(float));
        v = malloc((size_t)T * AC_FEAT * sizeof(float));
        if (!ctx || !x || !v) {
            free(ctx); free(x); free(v); free(cond); free(silence);
            am_close(&dit); am_close(&txt);
            return 1;
        }
        for (int t = 0; t < T; t++) {
            memcpy(ctx + (size_t)t * AC_IN_CH,
                   silence + (size_t)(t % slen) * AC_FEAT,
                   AC_FEAT * sizeof(float));
            for (int c = 0; c < AC_FEAT; c++)
                ctx[(size_t)t * AC_IN_CH + AC_FEAT + c] = 1.0f;
        }
        /* AC_CTX=zero|nosil|nomask|swap: abalacao dos 128 canais de contexto
         * (0..63 silence_latent, 64..127 mascara) que entram no proj_in */
        {
            const char *cx = getenv("AC_CTX");
            if (cx) {
                double s2 = 0.0, m2 = 0.0;
                for (int t = 0; t < T; t++) {
                    const float *b = ctx + (size_t)t * AC_IN_CH;
                    for (int c = 0; c < AC_FEAT; c++) {
                        s2 += (double)b[c] * b[c];
                        m2 += (double)b[AC_FEAT + c] * b[AC_FEAT + c];
                    }
                }
                const double nn = (double)T * AC_FEAT;
                fprintf(stderr, "acestep: ctx por quadro: rms(silence)=%.4f rms(mask)=%.4f\n",
                        sqrt(s2 / nn), sqrt(m2 / nn));
                const int zero = strstr(cx, "zero") != NULL;
                const int zs = zero || strstr(cx, "nosil") != NULL;
                const int zm = zero || strstr(cx, "nomask") != NULL;
                const int sw = strstr(cx, "swap") != NULL;
                for (int t = 0; t < T; t++) {
                    float *b = ctx + (size_t)t * AC_IN_CH;
                    if (sw)
                        for (int c = 0; c < AC_FEAT; c++) {
                            const float s = b[c];
                            b[c] = b[AC_FEAT + c];
                            b[AC_FEAT + c] = s;
                        }
                    for (int c = 0; c < AC_FEAT; c++) {
                        if (zs) b[c] = 0.0f;
                        if (zm) b[AC_FEAT + c] = 0.0f;
                    }
                }
                fprintf(stderr, "acestep: AC_CTX=%s aplicado\n", cx);
            }
        }
        RNG rng = { 0x9E3779B97F4A7C15ULL ^ 12345ULL };
        for (size_t i = 0; i < (size_t)T * AC_FEAT; i++)
            x[i] = rng_gauss(&rng);

        DW w;
        if (dw_init(&w, T, Lc) != 0) {
            fprintf(stderr, "acestep: sem memoria para o DiT (T=%d, Lc=%d)\n", T, Lc);
            free(ctx); free(x); free(v); free(cond); free(silence);
            am_close(&dit); am_close(&txt);
            return 1;
        }
        if (dit_enc(&w, &dit, cond) != 0) {
            fprintf(stderr, "acestep: condicionamento do DiT falhou\n");
            dw_free(&w); free(ctx); free(x); free(v); free(cond); free(silence);
            am_close(&dit); am_close(&txt);
            return 1;
        }

        /* timestep_r == timestep => (t - r) = 0: o ramo r e uma constante.
         * AC_NOR=<n!=0> derruba o ramo r (ablacao). */
        const char *norv = getenv("AC_NOR");
        const int nor = norv && norv[0] != '0';
        float *embR = NULL, *prjR = NULL;
        if (!nor) {
            embR = malloc(AC_D_H * sizeof(float));
            prjR = malloc(6 * AC_D_H * sizeof(float));
            if (!embR || !prjR) {
                dw_free(&w); free(ctx); free(x); free(v); free(cond); free(silence);
                am_close(&dit); am_close(&txt);
                return 1;
            }
            temb_of(&dit, "decoder.time_embed_r", 0.0f, embR, prjR);
        }

        /* AC_ORDER=xsm|xms: ordem dos tres blocos de 64 canais no proj_in.
         * default = [silence | mask | x]; xsm = [x | silence | mask];
         * xms = [x | mask | silence]. */
        const char *ordv = getenv("AC_ORDER");
        const int ord_xms = ordv && strstr(ordv, "xms") != NULL;
        const int ord_xsm = ordv && strstr(ordv, "xsm") != NULL;
        if (ord_xsm || ord_xms)
            fprintf(stderr, "acestep: AC_ORDER=%s\n", ordv);

        int nst = steps < 8 ? (steps > 0 ? steps : 1) : 8;
        ac_prog("fluxo (DiT)", 0, nst);
        for (int s = 0; s < nst; s++) {
            const float tcur = AC_TS[s];
            temb_of(&dit, "decoder.time_embed", tcur, w.emb, w.prj);
            /* ref: temb = temb_t + temb_r e timestep_proj = tj_t + tj_r;
             * (emb_r, prj_r) e constante mas continua sendo somado. */
            if (!nor) {
                for (int i = 0; i < AC_D_H; i++)
                    w.emb[i] += embR[i];
                for (int i = 0; i < 6 * AC_D_H; i++)
                    w.prj[i] += prjR[i];
            }
            for (int t = 0; t < T; t++) {
                float *d = w.inp + (size_t)t * AC_IN_CH;
                const float *cs = ctx + (size_t)t * AC_IN_CH;  /* sil | mask */
                const float *xt = x + (size_t)t * AC_FEAT;
                if (ord_xms) {          /* x | mask | silence */
                    memcpy(d, xt, AC_FEAT * sizeof(float));
                    memcpy(d + AC_FEAT, cs + AC_FEAT, AC_FEAT * sizeof(float));
                    memcpy(d + 2 * AC_FEAT, cs, AC_FEAT * sizeof(float));
                } else if (ord_xsm) {   /* x | silence | mask */
                    memcpy(d, xt, AC_FEAT * sizeof(float));
                    memcpy(d + AC_FEAT, cs, 2 * AC_FEAT * sizeof(float));
                } else {                /* silence | mask | x (default) */
                    memcpy(d, cs, 2 * AC_FEAT * sizeof(float));
                    memcpy(d + 2 * AC_FEAT, xt, AC_FEAT * sizeof(float));
                }
            }
            /* ruido inicial, para separar reacao ao texto de ruido comum */
            if (s == 0)
                ac_dump(dump, ".x1", x, (size_t)T * AC_FEAT);
            if (dit_forward(&w, &dit, v) != 0) {
                fprintf(stderr, "acestep: DiT falhou no passo %d\n", s);
                break;
            }
            if (s == 0)
                ac_dump(dump, ".v", v, (size_t)T * AC_FEAT);
            if (getenv("AC_VSTATS"))
                vstats(s + 1, tcur, x, v, T, AC_FEAT);
            if (getenv("AC_TSER"))
                ac_tser(s + 1, tcur, x, v, T, AC_FEAT);
            const float dt = (s == nst - 1) ? tcur : (tcur - AC_TS[s + 1]);
            for (size_t i = 0; i < (size_t)T * AC_FEAT; i++)
                x[i] -= v[i] * dt;
            stats("x0", x, (size_t)T * AC_FEAT);
            if (dump) {
                char sfx[16];
                snprintf(sfx, sizeof sfx, ".s%d", s + 1);
                ac_dump(dump, sfx, x, (size_t)T * AC_FEAT);
            }
            fprintf(stderr, "  [passo %d/%d] t=%.4f dt=%.4f\n", s + 1, nst, tcur, dt);
            ac_prog("fluxo (DiT)", s + 1, nst);
        }
        free(embR);
        free(prjR);
        dw_free(&w);
        free(ctx);
    }

    int rc = 0;
    /* AC_VAE_IN=<arquivo> decodifica um latente arbitrario (T*64 floats) em vez
     * do x0 do DiT; AC_WAVF32=<arquivo> grava L||R em float32 para comparacao. */
    if (stage >= 4 && x && vae_in) {
        FILE *f = fopen(vae_in, "rb");
        const size_t nz = (size_t)T * AC_FEAT;
        if (!f || fread(x, sizeof(float), nz, f) != nz) {
            fprintf(stderr, "acestep: AC_VAE_IN ilegivel: %s\n", vae_in);
            rc = 1;
        }
        if (f)
            fclose(f);
    }
    if (stage >= 4 && x && rc == 0) {
        ac_prog("decodificando audio (VAE)", 0, 1);
        AM vae;
        memset(&vae, 0, sizeof vae);
        vae.fd = -1;
        if (am_open(&vae, vae_path) != 0) {
            rc = 1;
        } else {
            vae.role = "vae";
            float *L = NULL, *R = NULL;
            long N = 0;
            if (vae_decode(&vae, x, T, &L, &R, &N, verbose) != 0) {
                fprintf(stderr, "acestep: decoder do VAE falhou\n");
                rc = 1;
            } else {
                const char *wf = getenv("AC_WAVF32");
                if (wf) {
                    FILE *g = fopen(wf, "wb");
                    if (!g || fwrite(L, sizeof(float), (size_t)N, g) != (size_t)N ||
                        fwrite(R, sizeof(float), (size_t)N, g) != (size_t)N)
                        fprintf(stderr, "acestep: nao escreveu %s\n", wf);
                    if (g)
                        fclose(g);
                }
                if (wav_stereo(wavpath, AC_SR, L, R, N) != 0) {
                    fprintf(stderr, "acestep: nao escreveu %s\n", wavpath);
                    rc = 1;
                } else {
                    printf("acestep: wav %ld amostras (%.2fs) em %s\n", N,
                           (double)N / AC_SR, wavpath);
                    ac_prog("pronto", 1, 1);
                }
                free(L);
                free(R);
            }
            if (am_audit(&vae, getenv("AC_AUDIT") != NULL) > 0)
                rc = 1;
            am_close(&vae);
        }
    }

    if (x) {
        ac_dump(dump, "", x, (size_t)T * AC_FEAT);
        ac_dump(dump, ".cond", cond, (size_t)Lc * AC_E_H);
    }

    free(x);
    free(v);
    free(cond);
    free(silence);
    const int aud = getenv("AC_AUDIT") != NULL;
    if (am_audit(&dit, aud) > 0 || am_audit(&txt, aud) > 0)
        rc = 1;
    am_close(&dit);
    am_close(&txt);
    return rc;
}
