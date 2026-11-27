#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Conversões                                                          */
/* ------------------------------------------------------------------ */
static float fp16_to_f32(uint16_t h)
{
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1f;
    int mant = h & 0x3ff;
    float v;

    if (exp == 0)
        v = ldexpf((float)mant, -24);
    else if (exp == 31)
        v = mant ? NAN : INFINITY;
    else
        v = ldexpf((float)(mant + 1024), exp - 25);

    return sign ? -v : v;
}

static float bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

const char *ggml_type_name(uint32_t t)
{
    switch (t) {
    case 0:  return "F32";
    case 1:  return "F16";
    case 2:  return "Q4_0";
    case 8:  return "Q8_0";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "?";
    }
}

/* ------------------------------------------------------------------ */
/* Q4_K: blocos de 256 valores em 144 bytes                            */
/* ------------------------------------------------------------------ */
static void q4k_scales(const uint8_t *q, int j, uint8_t *sc, uint8_t *m)
{
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void deq_q4k(const uint8_t *src, float *dst, uint64_t n)
{
    const uint64_t blocks = n / 256;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = src + b * 144;
        float d, dmin;
        uint16_t dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        d = fp16_to_f32(dh);
        dmin = fp16_to_f32(dmh);

        const uint8_t *scales = blk + 4;
        const uint8_t *q = blk + 16; /* 12 bytes de escalas + 4 de padding */
        float *out = dst + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            q4k_scales(scales, is + 0, &sc1, &m1);
            q4k_scales(scales, is + 1, &sc2, &m2);
            const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
            const float d2 = d * (float)sc2, mn2 = dmin * (float)m2;

            for (int l = 0; l < 32; l++)
                out[j + l] = d1 * (float)(q[l] & 0x0f) - mn1;
            for (int l = 0; l < 32; l++)
                out[j + 32 + l] = d2 * (float)(q[l] >> 4) - mn2;

            q += 32;
            is += 2;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Q6_K: blocos de 256 valores em 210 bytes                            */
/* ------------------------------------------------------------------ */
static void deq_q6k(const uint8_t *src, float *dst, uint64_t n)
{
    const uint64_t blocks = n / 256;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = src + b * 210;
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_f32(dh);
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        float *out = dst + b * 256;

        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                /* nibble baixo de ql[l]/ql[l+32]; nibble alto dos MESMOS bytes.
                 * (ler ql[l+64]/ql[l+96] invadia a regiao do qh) */
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[half * 128 + l + 0]  = d * (float)sc[is + 0] * (float)q1;
                out[half * 128 + l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[half * 128 + l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[half * 128 + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Q8_0: blocos de 32 valores em 34 bytes                              */
/* ------------------------------------------------------------------ */
static void deq_q8_0(const uint8_t *src, float *dst, uint64_t n)
{
    const uint64_t blocks = n / 32;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = src + b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_f32(dh);
        const int8_t *q = (const int8_t *)(blk + 2);
        for (int i = 0; i < 32; i++)
            dst[b * 32 + i] = d * (float)q[i];
    }
}

/* ------------------------------------------------------------------ */
/* Q4_0: blocos de 32 valores em 18 bytes (1 f16 de escala + 16 nibbles) */
/* ------------------------------------------------------------------ */
static void deq_q4_0(const uint8_t *src, float *dst, uint64_t n)
{
    const uint64_t blocks = n / 32;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = src + b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_f32(dh);
        const uint8_t *q = blk + 2;
        float *out = dst + b * 32;
        /* nibble baixo -> primeira metade do bloco; alto -> segunda */
        for (int j = 0; j < 16; j++) {
            out[j]      = d * (float)((int)(q[j] & 0x0F) - 8);
            out[j + 16] = d * (float)((int)(q[j] >> 4) - 8);
        }
    }
}

/* Falha alta: um tipo sem caminho nao pode virar zero em silencio. */
static void loud_fail(const char *what, uint32_t type, uint64_t n)
{
    fprintf(stderr,
            "qkern: %s: tipo %u (%s) sem caminho para %llu valores — "
            "resultado marcado com NaN (nao zerado em silencio)\n",
            what, type, ggml_type_name(type), (unsigned long long)n);
}

/* ------------------------------------------------------------------ */
/* Dequantização de uma linha                                          */
/* ------------------------------------------------------------------ */
void deq_row(uint32_t type, const uint8_t *src, float *dst, uint64_t n)
{
    switch (type) {
    case 0: /* F32 */
        memcpy(dst, src, (size_t)n * sizeof(float));
        break;
    case 1: { /* F16 */
        const uint16_t *h = (const uint16_t *)src;
        for (uint64_t i = 0; i < n; i++)
            dst[i] = fp16_to_f32(h[i]);
        break;
    }
    case 30: { /* BF16 */
        const uint16_t *h = (const uint16_t *)src;
        for (uint64_t i = 0; i < n; i++)
            dst[i] = bf16_to_f32(h[i]);
        break;
    }
    case 2: /* Q4_0 */
        if (n % 32 != 0) {
            loud_fail("deq_row", type, n);
            for (uint64_t i = 0; i < n; i++)
                dst[i] = NAN;
            break;
        }
        deq_q4_0(src, dst, n);
        break;
    case 8: /* Q8_0 */
        deq_q8_0(src, dst, n);
        break;
    case 12: /* Q4_K */
        deq_q4k(src, dst, n);
        break;
    case 14: /* Q6_K */
        deq_q6k(src, dst, n);
        break;
    default: {
        /* antes: preenchia com zero e ninguem sabia. Agora grita uma vez
         * por tipo e devolve NaN, que contamina a saida de forma visivel. */
        static _Atomic uint32_t warned = UINT32_MAX;
        if (atomic_load(&warned) != type) {
            atomic_store(&warned, type);
            loud_fail("deq_row", type, n);
        }
        for (uint64_t i = 0; i < n; i++)
            dst[i] = NAN;
        break;
    }
    }
}

/* Bytes por linha, para percorrer a matriz sem decodificar tudo antes. */
uint64_t ac_row_bytes(uint32_t type, uint64_t cols)
{
    switch (type) {
    case 0: return cols * 4;
    case 1: case 30: return cols * 2;
    case 2: return (cols / 32) * 18;
    case 8: return (cols / 32) * 34;
    case 12: return (cols / 256) * 144;
    case 14: return (cols / 256) * 210;
    default: return 0;
    }
}

/*
 * Q4_K fundido: calcula o produto interno direto dos nibbles, sem
 * desquantizar para um buffer float. Para cada sub-bloco de 32 valores:
 *   dot += d*sc * sum(q_i * x_i) - dmin*m * sum(x_i)
 * que e exatamente (d*sc*q_i - dmin*m) * x_i somado.
 */
typedef struct {
    const uint8_t *w;
    const float   *x;
    float         *y;
    uint64_t       cols;
} Q4kCtx;

static void q4k_rows(void *p, uint64_t r0, uint64_t r1)
{
    const Q4kCtx *c = p;
    const uint8_t *w = c->w;
    const float *x = c->x;
    float *y = c->y;
    const uint64_t blocks = c->cols / 256;
    for (uint64_t r = r0; r < r1; r++) {
        const uint8_t *row = w + r * blocks * 144;
        double acc = 0.0;
        for (uint64_t b = 0; b < blocks; b++) {
            const uint8_t *blk = row + b * 144;
            uint16_t dh, dmh;
            memcpy(&dh, blk, 2);
            memcpy(&dmh, blk + 2, 2);
            const float d = fp16_to_f32(dh);
            const float dmin = fp16_to_f32(dmh);
            const uint8_t *scales = blk + 4;
            const uint8_t *q = blk + 16;
            const float *xb = x + b * 256;

            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                q4k_scales(scales, is + 0, &sc1, &m1);
                q4k_scales(scales, is + 1, &sc2, &m2);
                const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
                const float d2 = d * (float)sc2, mn2 = dmin * (float)m2;

                double sqx1 = 0.0, sx1 = 0.0, sqx2 = 0.0, sx2 = 0.0;
                for (int l = 0; l < 32; l++) {
                    const float xv1 = xb[j + l];
                    const float xv2 = xb[j + 32 + l];
                    sqx1 += (double)(q[l] & 0x0f) * xv1;
                    sx1 += xv1;
                    sqx2 += (double)(q[l] >> 4) * xv2;
                    sx2 += xv2;
                }
                acc += (double)d1 * sqx1 - (double)mn1 * sx1;
                acc += (double)d2 * sqx2 - (double)mn2 * sx2;
                q += 32;
                is += 2;
            }
        }
        y[r] = (float)acc;
    }
}

static int g_threads = 1;

void matvec_set_threads(int n)
{
    if (n < 1)
        n = 1;
    if (n > 16)
        n = 16;
    g_threads = n;
}

int matvec_threads(void)
{
    return g_threads;
}

typedef void (*RangeFn)(void *ctx, uint64_t r0, uint64_t r1);

typedef struct {
    RangeFn  fn;
    void    *ctx;
    uint64_t r0, r1;
} RowJob;

static void *row_worker(void *p)
{
    RowJob *j = p;
    j->fn(j->ctx, j->r0, j->r1);
    return NULL;
}

/* Divide as linhas entre threads; cai no serial se pouco trabalho. */
static void parallel_rows(uint64_t rows, uint64_t min_rows, RangeFn fn, void *ctx)
{
    int nt = g_threads;
    if (nt <= 1 || rows < min_rows) {
        fn(ctx, 0, rows);
        return;
    }
    if ((uint64_t)nt > rows)
        nt = (int)rows;
    if (nt > 16)
        nt = 16;

    pthread_t th[16];
    RowJob jobs[16];
    int ok[16];
    const uint64_t chunk = rows / (uint64_t)nt;

    for (int i = 0; i < nt; i++) {
        jobs[i].fn = fn;
        jobs[i].ctx = ctx;
        jobs[i].r0 = (uint64_t)i * chunk;
        jobs[i].r1 = (i == nt - 1) ? rows : (uint64_t)(i + 1) * chunk;
        ok[i] = (pthread_create(&th[i], NULL, row_worker, &jobs[i]) == 0);
        if (!ok[i])
            row_worker(&jobs[i]);
    }
    for (int i = 0; i < nt; i++)
        if (ok[i])
            pthread_join(th[i], NULL);
}

/*
 * Q4_0 fundido: produto interno direto dos nibbles, sem buffer float.
 * UM kernel para nvec = 1 (matvec) e nvec = 2 (CFG): o numero de vetores e
 * escolhido antes do laco de linhas, entao cada ramo mantem os acumuladores
 * em registrador. Um laco unico com acc[v] indexado por variavel derrama para
 * a pilha: medido ~2x mais lento no q_proj 4096x4096 (15,0 ms contra 7,6 ms)
 * e o CFG cai de 1,58x para 1,35x. Por isso o ramo nvec = 2 existe e e o
 * unico especializado. Nos dois ramos a ordem das parcelas e a da referencia
 * ingenua (nibble baixo 0..15, depois alto 16..31): maxdiff = 0 bit a bit.
 */
typedef struct {
    const uint8_t *w;
    const float   *x;
    float         *y;
    uint64_t       cols, nvec;
} Q40Ctx;

static void q4_0_rows(void *p, uint64_t r0, uint64_t r1)
{
    const Q40Ctx *c = p;
    const uint64_t blocks = c->cols / 32;
    const uint8_t *w = c->w;
    const float *x = c->x;
    float *y = c->y;

    if (c->nvec == 2) {
        for (uint64_t r = r0; r < r1; r++) {
            const uint8_t *row = w + r * blocks * 18;
            double a0 = 0.0, a1 = 0.0;
            for (uint64_t b = 0; b < blocks; b++) {
                const uint8_t *blk = row + b * 18;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                const float d = fp16_to_f32(dh);
                const uint8_t *q = blk + 2;
                const float *xb = x + b * 64; /* 32 valores x 2 vetores */
                for (int j = 0; j < 16; j++) {
                    const float lo = d * (float)((int)(q[j] & 0x0F) - 8);
                    a0 += (double)lo * (double)xb[2 * j];
                    a1 += (double)lo * (double)xb[2 * j + 1];
                }
                for (int j = 0; j < 16; j++) {
                    const float hi = d * (float)((int)(q[j] >> 4) - 8);
                    a0 += (double)hi * (double)xb[2 * (j + 16)];
                    a1 += (double)hi * (double)xb[2 * (j + 16) + 1];
                }
            }
            y[2 * r] = (float)a0;
            y[2 * r + 1] = (float)a1;
        }
        return;
    }

    for (uint64_t r = r0; r < r1; r++) {
        const uint8_t *row = w + r * blocks * 18;
        double acc = 0.0;
        for (uint64_t b = 0; b < blocks; b++) {
            const uint8_t *blk = row + b * 18;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const float d = fp16_to_f32(dh);
            const uint8_t *q = blk + 2;
            const float *xb = x + b * 32;
            for (int j = 0; j < 16; j++)
                acc += (double)(d * (float)((int)(q[j] & 0x0F) - 8)) *
                       (double)xb[j];
            for (int j = 0; j < 16; j++)
                acc += (double)(d * (float)((int)(q[j] >> 4) - 8)) *
                       (double)xb[j + 16];
        }
        y[r] = (float)acc;
    }
}

/* ------------------------------------------------------------------ */
/* CFG (nvec vetores) e prefill (ntok tokens) sobre a mesma linha      */
/* ------------------------------------------------------------------ */
#define MV_NVEC_MAX 8

/* Um contexto para os dois: nvec > 0 no CFG (x[c*nvec+v], y[r*nvec+v]),
 * ntok > 0 no prefill (x[t*cols+c], y[t*rows+r]). */
typedef struct {
    uint32_t       type;
    const uint8_t *w;
    const float   *x;
    float         *y;
    uint64_t       rows, cols, rb, nvec, ntok;
} DeqCtx;

/* Desquantiza a linha UMA vez e a aplica aos nvec vetores: a ordem das
 * parcelas e a mesma da referencia, entao e bit-identico a nvec matvec. */
static void deq_rows_nvec(void *p, uint64_t r0, uint64_t r1)
{
    const DeqCtx *c = p;
    float *row = malloc((size_t)c->cols * sizeof(float));
    if (!row) {
        for (uint64_t r = r0; r < r1; r++)
            for (uint64_t v = 0; v < c->nvec; v++)
                c->y[r * c->nvec + v] = NAN;
        return;
    }
    for (uint64_t r = r0; r < r1; r++) {
        deq_row(c->type, c->w + r * c->rb, row, c->cols);
        for (uint64_t v = 0; v < c->nvec; v++) {
            double acc = 0.0;
            for (uint64_t cc = 0; cc < c->cols; cc++)
                acc += (double)row[cc] * (double)c->x[cc * c->nvec + v];
            c->y[r * c->nvec + v] = (float)acc;
        }
    }
    free(row);
}

int matvec_n(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
             const float *x, uint64_t nvec, float *y)
{
    if (nvec == 0 || nvec > MV_NVEC_MAX)
        return -1;
    const uint64_t rb = ac_row_bytes(type, cols);
    if (rb == 0)
        return -1;
    if (type == 2 && nvec <= 2) { /* Q4_0: caminho fundido */
        if (cols % 32 != 0)
            return -1;
        Q40Ctx c = { w, x, y, cols, nvec };
        parallel_rows(rows, 128, q4_0_rows, &c);
        return 0;
    }
    DeqCtx c = { type, w, x, y, rows, cols, rb, nvec, 0 };
    parallel_rows(rows, 128, deq_rows_nvec, &c);
    return 0;
}

/* Desquantiza a linha UMA vez e a aplica a todos os tokens do bloco. */
static void deq_rows_tokens(void *p, uint64_t r0, uint64_t r1)
{
    const DeqCtx *c = p;
    float *row = malloc((size_t)c->cols * sizeof(float));
    if (!row) {
        for (uint64_t t = 0; t < c->ntok; t++)
            for (uint64_t r = r0; r < r1; r++)
                c->y[t * c->rows + r] = NAN;
        return;
    }
    for (uint64_t r = r0; r < r1; r++) {
        deq_row(c->type, c->w + r * c->rb, row, c->cols);
        for (uint64_t t = 0; t < c->ntok; t++) {
            const float *xt = c->x + t * c->cols;
            double acc = 0.0;
            for (uint64_t cc = 0; cc < c->cols; cc++)
                acc += (double)row[cc] * (double)xt[cc];
            c->y[t * c->rows + r] = (float)acc;
        }
    }
    free(row);
}

int matvec_tokens(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
                  const float *x, uint64_t ntok, float *y)
{
    if (ntok == 0)
        return -1;
    const uint64_t rb = ac_row_bytes(type, cols);
    if (rb == 0)
        return -1;
    DeqCtx c = { type, w, x, y, rows, cols, rb, 0, ntok };
    parallel_rows(rows, 64, deq_rows_tokens, &c);
    return 0;
}

int matvec(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
           const float *x, float *y)
{
    if (type == 2) { /* Q4_0: caminho fundido */
        if (cols % 32 != 0)
            return -1;
        Q40Ctx c = { w, x, y, cols, 1 };
        parallel_rows(rows, 128, q4_0_rows, &c);
        return 0;
    }
    if (type == 12) { /* Q4_K: caminho fundido */
        if (cols % 256 != 0)
            return -1;
        Q4kCtx c = { w, x, y, cols };
        parallel_rows(rows, 128, q4k_rows, &c);
        return 0;
    }

    const uint64_t rb = ac_row_bytes(type, cols);
    if (rb == 0)
        return -1;
    DeqCtx c = { type, w, x, y, rows, cols, rb, 1, 0 };
    /* mesma regra de antes: bloco pequeno nao paga o custo de criar thread */
    const uint64_t min_rows = (262144 + cols - 1) / cols;
    parallel_rows(rows, min_rows, deq_rows_nvec, &c);
    return 0;
}

void rmsnorm_f32(float *x, const float *w, uint64_t n, float eps)
{
    double acc = 0.0;
    for (uint64_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    const float scale = 1.0f / sqrtf((float)(acc / (double)n) + eps);
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] * scale * w[i];
}

void silu_f32(float *x, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        x[i] = x[i] / (1.0f + expf(-x[i]));
}

void softmax_f32(float *x, uint64_t n)
{
    if (n == 0)
        return;
    float mx = x[0];
    for (uint64_t i = 1; i < n; i++)
        if (x[i] > mx)
            mx = x[i];
    double sum = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    if (sum <= 0.0)
        return;
    float inv = (float)(1.0 / sum);
    for (uint64_t i = 0; i < n; i++)
        x[i] *= inv;
}

void swiglu_f32(float *gate, const float *up, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g)); /* silu(g) */
        gate[i] = s * up[i];
    }
}

void rope_mrope_f32(float *q, float *k, uint64_t nhq, uint64_t nhk,
                    uint64_t head_dim, const int *pos3, float theta,
                    const int *mrope_section)
{
    const uint64_t half = head_dim / 2;
    /* fronteiras cumulativas dos pares por eixo */
    int b1 = mrope_section[0];
    int b2 = b1 + mrope_section[1];
    int b3 = b2 + mrope_section[2];
    if (b3 < (int)half)
        b3 = (int)half;

    /* q: nhq heads, cada um head_dim floats, contíguos */
    for (uint64_t h = 0; h < nhq; h++) {
        float *qh = q + h * head_dim;
        for (uint64_t i = 0; i < half; i++) {
            int axis = (i < (uint64_t)b1) ? 0 : (i < (uint64_t)b2) ? 1 : 2;
            float p = (float)pos3[axis];
            float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
            float ang = p * freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float a = qh[2 * i];
            float b = qh[2 * i + 1];
            qh[2 * i] = a * c - b * s;
            qh[2 * i + 1] = a * s + b * c;
        }
    }
    for (uint64_t h = 0; h < nhk; h++) {
        float *kh = k + h * head_dim;
        for (uint64_t i = 0; i < half; i++) {
            int axis = (i < (uint64_t)b1) ? 0 : (i < (uint64_t)b2) ? 1 : 2;
            float p = (float)pos3[axis];
            float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
            float ang = p * freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float a = kh[2 * i];
            float b = kh[2 * i + 1];
            kh[2 * i] = a * c - b * s;
            kh[2 * i + 1] = a * s + b * c;
        }
    }
}

void embed_row_f32(uint32_t type, const uint8_t *table, uint64_t row_elems,
                   uint64_t idx, float *dst)
{
    const uint64_t rb = ac_row_bytes(type, row_elems);
    if (rb == 0) {
        for (uint64_t i = 0; i < row_elems; i++)
            dst[i] = 0.0f;
        return;
    }
    deq_row(type, table + idx * rb, dst, row_elems);
}
