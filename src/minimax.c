/*
 * MiniMax Music 3 — Parte 1: condition encoder.
 *
 * Fecha o §3.4 / "Parte 1" do PLANO-MINIMAX-MUSIC3.md. Entrada: o contexto por
 * quadro de 25 Hz que o AR produz, 8 fatias de 4096 =
 *   [ hidden final do LM (4096) | depth_hidden_1..7 (7 x 4096) ] = 32768
 * Saída: 2048 por quadro de flow (86,1328125 Hz), obtida por
 *
 *   w     = softmax(layer_weight_logits)            (8 pesos, somam 1)
 *   mix   = layer_scale * sum_l w[l] * ctx[l]       (4096 por quadro)
 *   cond  = Conv1d(4096 -> 2048, k=3, padding=1)(mix) + proj.bias
 *   saida = nearest(cond, latent_length(quadros))
 *
 * Tudo levemente diferente disso foi descartado por medição e está no plano:
 * o "3" de proj.weight [3,4096,2048] é largura de kernel, não 3 fontes; a
 * escala entra ANTES da conv; e o softmax é sobre os 8 logits (não sobre o
 * dados). Conferido contra comfy/ldm/minimax_music/dit.py::aligned_condition.
 *
 * Os 4 tensores do GGUF são F32 (96,0 MB), lidos por mmap, sem cópia.
 *
 * Uso:
 *   ./motor minicond [--model DIR] [--frames N] [--latent-len N] [--seed N]
 *                    [--out FILE] [--dump-context FILE] [--dump-tensors DIR]
 *                    [--compare FILE] [--quiet]
 *
 * Sem argumentos roda a bateria de validação (a)-(e) do plano e imprime as
 * medidas. `--out` grava a condição crua em F32 [out_len][2048] (quadro
 * maior), que é o layout que a Parte 3 consome; `--compare` compara com um
 * arquivo de referência (o do oráculo em torch, tools/cond_ref.py).
 */
#include "motor.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MM_LAYERS   8
#define MM_DIN      4096
#define MM_DOUT     2048
#define MM_CTX      (MM_LAYERS * MM_DIN)   /* 32768 por quadro */
#define MM_KERNEL   3

/* latent_length() da referência: int() trunca. Ver mm_latent_frames_ceil(). */
static uint64_t mm_latent_frames_ref(uint64_t audio_frames)
{
    double v = (double)audio_frames * 44100.0 / 24000.0 * 960.0 / 512.0;
    uint64_t n = (uint64_t)v;          /* truncamento, como int() no torch */
    return n ? n : 1;
}

/*
 * O mesmo número arredondado para cima (1723 para 500 quadros). O plano cita
 * 1723 e a Parte 2 cita 882 176 amostras = 1723 x 512, então o pipeline do
 * vendor usa ceil enquanto o dit.py usa int(). A diferença é 1 quadro de flow
 * (512 amostras, 11,6 ms); a escolha fica explícita aqui e é medida no teste.
 */
static uint64_t mm_latent_frames_ceil(uint64_t audio_frames)
{
    double v = (double)audio_frames * 44100.0 / 24000.0 * 960.0 / 512.0;
    uint64_t n = (uint64_t)ceil(v);
    return n ? n : 1;
}

typedef struct {
    int            fd;
    const uint8_t *map;
    size_t         size;
    GgufIndex      ix;
    const float   *w;      /* proj.weight [3][4096][2048] -> [k][ic][oc] */
    const float   *bias;   /* proj.bias [2048]                          */
    const float   *logits; /* layer_weight_logits [8]                   */
    const float   *scale;  /* layer_scale [1]                           */
} MmCond;

/* ------------------------------------------------------------------ */
/* Carga                                                              */
/* ------------------------------------------------------------------ */
static GgufTensor *mm_find(GgufIndex *ix, const char *name)
{
    for (uint64_t i = 0; i < ix->n_tensors; i++)
        if (strcmp(ix->tensors[i].name, name) == 0)
            return &ix->tensors[i];
    return NULL;
}

static const float *mm_tensor(MmCond *m, const char *name, uint64_t want0,
                              uint64_t want1, uint64_t want2, char *err,
                              size_t errlen)
{
    GgufTensor *t = mm_find(&m->ix, name);
    if (!t) {
        snprintf(err, errlen, "tensor '%s' ausente no condition_encoder", name);
        return NULL;
    }
    if (t->type != 0) {
        snprintf(err, errlen, "tensor '%s' tipo %u, esperado F32",
                 name, t->type);
        return NULL;
    }
    int want_nd = want2 ? 3 : (want1 ? 2 : 1);
    if ((int)t->n_dims != want_nd) {
        snprintf(err, errlen, "tensor '%s' tem %u dims, esperado %d",
                 name, t->n_dims, want_nd);
        return NULL;
    }
    if (t->dims[0] != want0 || (want1 && t->dims[1] != want1) ||
        (want2 && t->dims[2] != want2)) {
        snprintf(err, errlen, "tensor '%s' dims %llux%llux%llu, esperado %llux%llux%llu",
                 name, (unsigned long long)t->dims[0],
                 (unsigned long long)(t->n_dims > 1 ? t->dims[1] : 0),
                 (unsigned long long)(t->n_dims > 2 ? t->dims[2] : 0),
                 (unsigned long long)want0, (unsigned long long)want1,
                 (unsigned long long)want2);
        return NULL;
    }
    return (const float *)(m->map + m->ix.data_offset + t->offset);
}

static int mm_open(MmCond *m, const char *dir, char *err, size_t errlen)
{
    char path[2048];
    snprintf(path, sizeof path, "%s/condition_encoder.gguf", dir);
    memset(m, 0, sizeof *m);
    m->fd = -1;

    if (gguf_load(&m->ix, path, err, errlen) != 0)
        return -1;

    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) {
        snprintf(err, errlen, "open %.200s: %s", path, strerror(errno));
        gguf_free(&m->ix);
        return -1;
    }
    struct stat stt;
    if (fstat(m->fd, &stt) != 0 || stt.st_size <= 0) {
        snprintf(err, errlen, "fstat %.200s falhou", path);
        close(m->fd);
        gguf_free(&m->ix);
        return -1;
    }
    m->size = (size_t)stt.st_size;
    m->map = mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->map == MAP_FAILED) {
        snprintf(err, errlen, "mmap %.200s: %s", path, strerror(errno));
        close(m->fd);
        gguf_free(&m->ix);
        return -1;
    }

    /* proj.weight: ne0 = 3 (kernel) é o índice mais rápido -> [k][ic][oc] */
    m->w = mm_tensor(m, "proj.weight", MM_KERNEL, MM_DIN, MM_DOUT, err, errlen);
    if (!m->w) goto fail;
    m->bias = mm_tensor(m, "proj.bias", MM_DOUT, 0, 0, err, errlen);
    if (!m->bias) goto fail;
    m->logits = mm_tensor(m, "layer_weight_logits", MM_LAYERS, 0, 0, err, errlen);
    if (!m->logits) goto fail;
    m->scale = mm_tensor(m, "layer_scale", 1, 0, 0, err, errlen);
    if (!m->scale) goto fail;
    return 0;

fail:
    munmap((void *)m->map, m->size);
    close(m->fd);
    gguf_free(&m->ix);
    return -1;
}

static void mm_close(MmCond *m)
{
    if (m->map && m->map != MAP_FAILED)
        munmap((void *)m->map, m->size);
    if (m->fd >= 0)
        close(m->fd);
    gguf_free(&m->ix);
}

/* índice de W[k][ic][oc] no arquivo (ne0 = k é o mais rápido) */
static inline uint64_t mm_widx(uint64_t k, uint64_t ic, uint64_t oc)
{
    return k + ic * MM_KERNEL + oc * (MM_KERNEL * MM_DIN);
}

/* ------------------------------------------------------------------ */
/* Os três passos                                                     */
/* ------------------------------------------------------------------ */
/* (1) pesos por fatia: softmax dos 8 logits e a escala escalar */
static void mm_cond_weights(const MmCond *m, float w[MM_LAYERS], float *scale)
{
    memcpy(w, m->logits, sizeof(float) * MM_LAYERS);
    softmax_f32(w, MM_LAYERS);
    *scale = *m->scale;
}

/* (2) soma ponderada das 8 fatias de 4096, com a escala da referência */
static void mm_cond_mix(const float *ctx, uint64_t frames, const float w[MM_LAYERS],
                        float scale, float *mix)
{
    for (uint64_t t = 0; t < frames; t++) {
        const float *c = ctx + t * MM_CTX;
        float *o = mix + t * MM_DIN;
        for (uint64_t d = 0; d < MM_DIN; d++) {
            float acc = 0.0f;
            for (int l = 0; l < MM_LAYERS; l++)
                acc += w[l] * c[l * MM_DIN + d];
            o[d] = scale * acc;
        }
    }
}

/*
 * (3) Conv1d 4096 -> 2048, k=3, padding=1:
 *   out[t][oc] = bias[oc] + sum_ic sum_k W[k][ic][oc] * mix[t + k - 1][ic]
 * O laço interno lê os 3 taps contíguos de uma vez (k é o índice mais rápido
 * no arquivo), e os quadros são divididos entre threads: cada quadro é
 * independente, então o resultado não depende do número de threads.
 */
typedef struct {
    const float *mix;
    const float *w;
    const float *bias;
    float       *out;
    uint64_t     frames;
    uint64_t     t0, t1;
} ConvJob;

static void mm_conv_range(const ConvJob *j)
{
    for (uint64_t t = j->t0; t < j->t1; t++) {
        const float *xm = t > 0 ? j->mix + (t - 1) * MM_DIN : NULL;
        const float *x0 = j->mix + t * MM_DIN;
        const float *xp = t + 1 < j->frames ? j->mix + (t + 1) * MM_DIN : NULL;
        float *o = j->out + t * MM_DOUT;

        for (uint64_t oc = 0; oc < MM_DOUT; oc++) {
            const float *wp = j->w + (size_t)oc * MM_KERNEL * MM_DIN;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            if (xm && xp) {
                for (uint64_t ic = 0; ic < MM_DIN; ic++) {
                    const float *k3 = wp + ic * MM_KERNEL;
                    s0 += k3[0] * xm[ic];
                    s1 += k3[1] * x0[ic];
                    s2 += k3[2] * xp[ic];
                }
            } else if (xm) {           /* último quadro: k=2 sai do padding */
                for (uint64_t ic = 0; ic < MM_DIN; ic++) {
                    const float *k3 = wp + ic * MM_KERNEL;
                    s0 += k3[0] * xm[ic];
                    s1 += k3[1] * x0[ic];
                }
            } else if (xp) {           /* primeiro quadro: k=0 sai do padding */
                for (uint64_t ic = 0; ic < MM_DIN; ic++) {
                    const float *k3 = wp + ic * MM_KERNEL;
                    s1 += k3[1] * x0[ic];
                    s2 += k3[2] * xp[ic];
                }
            } else {                   /* quadro único: só o tap do meio */
                for (uint64_t ic = 0; ic < MM_DIN; ic++)
                    s1 += wp[ic * MM_KERNEL + 1] * x0[ic];
            }
            o[oc] = s0 + s1 + s2 + j->bias[oc];
        }
    }
}

static void *mm_conv_worker(void *p)
{
    mm_conv_range((const ConvJob *)p);
    return NULL;
}

static void mm_conv(const MmCond *m, const float *mix, uint64_t frames, float *out)
{
    int nt = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if ((uint64_t)nt > frames) nt = (int)frames;

    if (nt <= 1) {
        ConvJob j = { mix, m->w, m->bias, out, frames, 0, frames };
        mm_conv_range(&j);
        return;
    }
    pthread_t th[16];
    ConvJob job[16];
    int started = 0;
    for (int i = 0; i < nt; i++) {
        uint64_t a = frames * (uint64_t)i / (uint64_t)nt;
        uint64_t b = frames * (uint64_t)(i + 1) / (uint64_t)nt;
        job[i] = (ConvJob){ mix, m->w, m->bias, out, frames, a, b };
        if (a == b)
            continue;
        if (pthread_create(&th[started], NULL, mm_conv_worker, &job[i]) == 0)
            started++;
        else
            mm_conv_range(&job[i]);   /* sem thread: faz na principal */
    }
    for (int i = 0; i < started; i++)
        pthread_join(th[i], NULL);
}

/* (4) interpolate(mode="nearest"): src = floor(i * in / out), exato em inteiro */
static void mm_resample(const float *in, uint64_t in_len, float *out,
                        uint64_t out_len)
{
    for (uint64_t i = 0; i < out_len; i++) {
        uint64_t j = (i * in_len) / out_len;
        if (j >= in_len)
            j = in_len - 1;
        memcpy(out + i * MM_DOUT, in + j * MM_DOUT, MM_DOUT * sizeof(float));
    }
}

/* ------------------------------------------------------------------ */
/* RNG determinístico para o contexto sintético                       */
/* ------------------------------------------------------------------ */
static uint64_t mm_rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float mm_randf(uint64_t *s)
{
    return (float)((double)(mm_rng_next(s) >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}

/*
 * Contexto sintético com a forma da seção 3.4: cada quadro tem 8 fatias de
 * 4096, cada fatia normalizada para RMS 1. Assim o único peso entre fatias é
 * o softmax do modelo — que é o que o teste (e) mede.
 */
static void mm_synth_context(float *ctx, uint64_t frames, uint64_t seed)
{
    uint64_t s = seed ? seed : 1;
    for (uint64_t t = 0; t < frames; t++) {
        for (int l = 0; l < MM_LAYERS; l++) {
            float *blk = ctx + t * MM_CTX + (size_t)l * MM_DIN;
            double acc = 0.0;
            for (uint64_t d = 0; d < MM_DIN; d++) {
                blk[d] = mm_randf(&s);
                acc += (double)blk[d] * blk[d];
            }
            float rms = (float)sqrt(acc / (double)MM_DIN);
            if (rms > 0.0f) {
                float inv = 1.0f / rms;
                for (uint64_t d = 0; d < MM_DIN; d++)
                    blk[d] *= inv;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Estatísticas                                                       */
/* ------------------------------------------------------------------ */
static double mm_rms(const float *x, uint64_t n)
{
    double acc = 0.0;
    for (uint64_t i = 0; i < n; i++)
        acc += (double)x[i] * (double)x[i];
    return sqrt(acc / (double)n);
}

static double mm_cos(const float *a, const float *b, uint64_t n)
{
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        ab += (double)a[i] * (double)b[i];
        aa += (double)a[i] * (double)a[i];
        bb += (double)b[i] * (double)b[i];
    }
    if (aa <= 0.0 || bb <= 0.0)
        return 0.0;
    return ab / sqrt(aa * bb);
}

static int mm_finite(const float *x, uint64_t n)
{
    for (uint64_t i = 0; i < n; i++)
        if (!isfinite(x[i]))
            return 0;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Cadeia completa                                                    */
/* ------------------------------------------------------------------ */
/*
 * Roda mix + conv + resample. `mix` e `conv` podem ser NULL (só a saída
 * interessa). Devolve a condição em out[out_len][2048]. Tempo de cada etapa
 * em *ms_mix / *ms_conv / *ms_resamp quando os ponteiros são != NULL.
 */
static void mm_cond_forward(const MmCond *m, const float *ctx, uint64_t frames,
                            const float w[MM_LAYERS], float scale,
                            uint64_t out_len, float *out,
                            float *mix_opt, float *conv_opt,
                            double *ms_mix, double *ms_conv, double *ms_resamp)
{
    float *mix = mix_opt ? mix_opt : malloc(frames * MM_DIN * sizeof(float));
    float *conv = conv_opt ? conv_opt : malloc(frames * MM_DOUT * sizeof(float));

    double t0 = gov_now();
    mm_cond_mix(ctx, frames, w, scale, mix);
    double t1 = gov_now();
    mm_conv(m, mix, frames, conv);
    double t2 = gov_now();
    mm_resample(conv, frames, out, out_len);
    double t3 = gov_now();

    if (ms_mix) *ms_mix = (t1 - t0) * 1000.0;
    if (ms_conv) *ms_conv = (t2 - t1) * 1000.0;
    if (ms_resamp) *ms_resamp = (t3 - t2) * 1000.0;

    if (!mix_opt) free(mix);
    if (!conv_opt) free(conv);
}

/* ------------------------------------------------------------------ */
/* Dump / comparação                                                  */
/* ------------------------------------------------------------------ */
static int mm_write_raw(const char *path, const void *data, uint64_t nbytes)
{
    FILE *f = fopen(path, "wb");
    if (!f) {
        printf("[FAIL] abrir %s: %s\n", path, strerror(errno));
        return -1;
    }
    size_t wr = fwrite(data, 1, (size_t)nbytes, f);
    int ok = (wr == (size_t)nbytes);
    fclose(f);
    if (!ok)
        printf("[FAIL] escrever %s (%zu de %llu bytes)\n", path, wr,
               (unsigned long long)nbytes);
    return ok ? 0 : -1;
}

static float *mm_read_raw(const char *path, uint64_t nbytes)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("[FAIL] abrir %s: %s\n", path, strerror(errno));
        return NULL;
    }
    float *buf = malloc((size_t)nbytes);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)nbytes, f);
    fclose(f);
    if (rd != (size_t)nbytes) {
        printf("[FAIL] %s tem %zu bytes, esperado %llu\n", path, rd,
               (unsigned long long)nbytes);
        free(buf);
        return NULL;
    }
    return buf;
}

/* ------------------------------------------------------------------ */
/* Validação (a)-(e)                                                  */
/* ------------------------------------------------------------------ */
typedef struct {
    int pass;
    int fail;
} Score;

static void mm_check(Score *sc, int ok, const char *what, const char *detail)
{
    if (ok) {
        sc->pass++;
        printf("[PASS] %s%s%s\n", what, detail && detail[0] ? " — " : "",
               detail ? detail : "");
    } else {
        sc->fail++;
        printf("[FAIL] %s%s%s\n", what, detail && detail[0] ? " — " : "",
               detail ? detail : "");
    }
}

/* (a) a conv é k=3 com padding=1, e a ordem dos taps é a da referência */
static void mm_test_conv_taps(const MmCond *m, Score *sc)
{
    const uint64_t frames = 14;
    float *mix = calloc(frames * MM_DIN, sizeof(float));
    float *out = malloc(frames * MM_DOUT * sizeof(float));
    float *ref = malloc(frames * MM_DOUT * sizeof(float));

    /* impulso único: quadro 10, canal 7 */
    mix[10 * MM_DIN + 7] = 1.0f;
    mm_conv(m, mix, frames, out);

    int bad = 0;
    double worst = 0.0;
    const uint64_t ocs[] = { 0, 1, 1000, MM_DOUT - 1 };
    printf("  impulso em mix[10][7]=1 -> out[t][oc] = bias + W[k][7][oc]\n");
    printf("  %-6s %-14s %-14s %-14s %-14s\n", "t", "oc=0", "oc=1", "oc=1000", "oc=2047");
    for (int r = 0; r < 6; r++) {
        uint64_t t = 8 + (uint64_t)r;          /* t = 8..13 */
        printf("  %-6llu", (unsigned long long)t);
        for (int c = 0; c < 4; c++) {
            uint64_t oc = ocs[c];
            /* k efetivo: t=9 -> tap 2, t=10 -> tap 1, t=11 -> tap 0 */
            int taps_here = (t == 9) ? 2 : (t == 10) ? 1 : (t == 11) ? 0 : -1;
            float want = m->bias[oc];
            if (taps_here >= 0)
                want += m->w[mm_widx((uint64_t)taps_here, 7, oc)];
            double d = fabs((double)out[t * MM_DOUT + oc] - (double)want);
            if (d > worst) worst = d;
            if (d > 1e-6) bad++;
            printf(" %-14.6f", (double)out[t * MM_DOUT + oc]);
        }
        printf("\n");
    }
    char det[160];
    snprintf(det, sizeof det, "t=9->tap2, t=10->tap1, t=11->tap0; maxdiff %.3g", worst);
    mm_check(sc, bad == 0, "(a) ordem dos taps (k=3, padding=1)", det);

    /* borda: impulso no quadro 0 só pode aparecer em t=0 (tap 1) e t=1 (tap 0) */
    memset(mix, 0, frames * MM_DIN * sizeof(float));
    mix[0] = 1.0f;                              /* canal 0 do quadro 0 */
    mm_conv(m, mix, frames, out);
    double e0 = fabs((double)out[0 * MM_DOUT + 0] -
                     (double)(m->bias[0] + m->w[mm_widx(1, 0, 0)]));
    double e1 = fabs((double)out[1 * MM_DOUT + 0] -
                     (double)(m->bias[0] + m->w[mm_widx(0, 0, 0)]));
    double e2 = fabs((double)out[2 * MM_DOUT + 0] - (double)m->bias[0]);
    snprintf(det, sizeof det, "t=0/t=1/t=2 erros %.3g / %.3g / %.3g", e0, e1, e2);
    mm_check(sc, e0 < 1e-6 && e1 < 1e-6 && e2 < 1e-6,
             "(a) padding no início do eixo temporal", det);

    /* (b) mix nulo -> saída tem de ser exatamente o bias */
    memset(mix, 0, frames * MM_DIN * sizeof(float));
    mm_conv(m, mix, frames, out);
    int bias_ok = 1;
    for (uint64_t t = 0; t < frames && bias_ok; t++)
        for (uint64_t oc = 0; oc < MM_DOUT; oc++)
            if (out[t * MM_DOUT + oc] != m->bias[oc]) { bias_ok = 0; break; }
    mm_check(sc, bias_ok, "(b) bias: mix nulo devolve o bias exato", "");

    /* conferência contra a definição, em ordem de soma diferente (tolerância) */
    memset(mix, 0, frames * MM_DIN * sizeof(float));
    uint64_t s = 99;
    for (uint64_t i = 0; i < frames * MM_DIN; i++)
        mix[i] = mm_randf(&s);
    mm_conv(m, mix, frames, out);
    uint64_t check_t[] = { 0, 1, 5, 12, 13 };
    double maxd = 0.0;
    for (size_t ci = 0; ci < sizeof(check_t) / sizeof(check_t[0]); ci++) {
        uint64_t t = check_t[ci];
        for (uint64_t oc = 0; oc < MM_DOUT; oc++) {
            double acc = m->bias[oc];
            for (uint64_t k = 0; k < MM_KERNEL; k++) {
                long tt = (long)t + (long)k - 1;
                if (tt < 0 || tt >= (long)frames)
                    continue;
                double part = 0.0;
                for (uint64_t ic = 0; ic < MM_DIN; ic++)
                    part += (double)m->w[mm_widx(k, ic, oc)] *
                            (double)mix[(uint64_t)tt * MM_DIN + ic];
                acc += part;
            }
            ref[t * MM_DOUT + oc] = (float)acc;
            double d = fabs(acc - (double)out[t * MM_DOUT + oc]);
            if (d > maxd) maxd = d;
        }
    }
    snprintf(det, sizeof det, "5 quadros x 2048 canais, soma em outra ordem, maxdiff %.3g", maxd);
    mm_check(sc, maxd < 1e-4, "(a) conv contra a definição", det);

    free(mix);
    free(out);
    free(ref);
}

/* (d) reamostragem exata: nearest com floor(i*in/out), sem off-by-one */
static void mm_test_resample(Score *sc)
{
    struct { uint64_t in, out; } cases[] = {
        { 500, 0 }, { 200, 0 }, { 25, 0 }, { 1, 0 }, { 9000, 0 }
    };
    int all_ok = 1;
    printf("  %-8s %-10s %-10s %-12s\n", "quadros", "int()", "ceil", "mapeamento");
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        uint64_t in = cases[c].in;
        uint64_t ref = mm_latent_frames_ref(in);
        uint64_t up = mm_latent_frames_ceil(in);
        uint64_t out = up;                       /* valida o caminho do plano */
        float *src = malloc(in * MM_DOUT * sizeof(float));
        float *dst = malloc(out * MM_DOUT * sizeof(float));
        for (uint64_t t = 0; t < in; t++)
            for (uint64_t d = 0; d < MM_DOUT; d++)
                src[t * MM_DOUT + d] = (float)t;
        mm_resample(src, in, dst, out);
        int ok = 1;
        for (uint64_t i = 0; i < out; i++) {
            uint64_t j = (i * in) / out;
            if (dst[i * MM_DOUT] != (float)j || dst[i * MM_DOUT + MM_DOUT - 1] != (float)j)
                ok = 0;
        }
        /* o último quadro da saída tem de vir do último da entrada */
        if (dst[(out - 1) * MM_DOUT] != (float)(in - 1))
            ok = 0;
        if (!ok) all_ok = 0;
        printf("  %-8llu %-10llu %-10llu %-12s\n",
               (unsigned long long)in, (unsigned long long)ref,
               (unsigned long long)up, ok ? "ok" : "ERRADO");
        free(src);
        free(dst);
    }
    char det[220];
    snprintf(det, sizeof det,
             "500 quadros: int()=%llu (dit.py) e ceil=%llu (plano/Parte 2, 882176 amostras)",
             (unsigned long long)mm_latent_frames_ref(500),
             (unsigned long long)mm_latent_frames_ceil(500));
    mm_check(sc, all_ok, "(d) nearest floor(i*in/out) em 5 tamanhos", det);
}

static void mm_test_weights(const MmCond *m, Score *sc)
{
    float w[MM_LAYERS], scale = 0.0f;
    mm_cond_weights(m, w, &scale);
    double sum = 0.0;
    printf("  softmax(layer_weight_logits):");
    for (int l = 0; l < MM_LAYERS; l++) {
        printf(" %.6f", (double)w[l]);
        sum += (double)w[l];
    }
    printf("\n  layer_scale = %.6f\n", (double)scale);
    char det[200];
    snprintf(det, sizeof det, "soma %.9f, escala %.6f", sum, (double)scale);
    mm_check(sc, fabs(sum - 1.0) < 1e-6 && isfinite(scale),
             "(b) softmax soma 1 e layer_scale finito", det);

    /* a fatia que mais pesa é medição, não escolha de projeto */
    int arg = 0;
    for (int l = 1; l < MM_LAYERS; l++)
        if (w[l] > w[arg])
            arg = l;
    printf("  fatia dominante: %d (%.2f%% do peso) — 0 = hidden do LM, 1..7 = depth\n",
           arg, (double)w[arg] * 100.0);
}

/* (c) dois contextos -> condições diferentes; mesma seed -> bit-idêntico */
static void mm_test_contrast(const MmCond *m, const float w[MM_LAYERS], float scale,
                             Score *sc)
{
    const uint64_t frames = 64;
    uint64_t out_len = mm_latent_frames_ceil(frames);
    float *ctx_a = malloc(frames * MM_CTX * sizeof(float));
    float *ctx_b = malloc(frames * MM_CTX * sizeof(float));
    float *out_a = malloc(out_len * MM_DOUT * sizeof(float));
    float *out_a2 = malloc(out_len * MM_DOUT * sizeof(float));
    float *out_b = malloc(out_len * MM_DOUT * sizeof(float));

    mm_synth_context(ctx_a, frames, 1);
    mm_synth_context(ctx_b, frames, 2);
    mm_cond_forward(m, ctx_a, frames, w, scale, out_len, out_a, NULL, NULL, NULL, NULL, NULL);
    mm_cond_forward(m, ctx_a, frames, w, scale, out_len, out_a2, NULL, NULL, NULL, NULL, NULL);
    mm_cond_forward(m, ctx_b, frames, w, scale, out_len, out_b, NULL, NULL, NULL, NULL, NULL);

    uint64_t n = out_len * MM_DOUT;
    int det_ok = memcmp(out_a, out_a2, n * sizeof(float)) == 0;
    double cos = mm_cos(out_a, out_b, n);
    char d1[160];
    snprintf(d1, sizeof d1, "%llu x 2048 floats bit-idênticos na repetição da seed",
             (unsigned long long)out_len);
    mm_check(sc, det_ok, "(c) determinismo com a mesma entrada", d1);

    char d2[160];
    snprintf(d2, sizeof d2, "cos(cond_a, cond_b) = %.6f, rms %.4f / %.4f",
             cos, mm_rms(out_a, n), mm_rms(out_b, n));
    mm_check(sc, cos < 0.999 && cos > -0.999 && mm_finite(out_a, n) &&
             mm_finite(out_b, n), "(c) contextos distintos -> condições distintas", d2);

    /* a escala multiplica a mistura antes da conv: mix(s) == s * mix(1) exato */
    float *mix1 = malloc(frames * MM_DIN * sizeof(float));
    float *mixs = malloc(frames * MM_DIN * sizeof(float));
    mm_cond_mix(ctx_a, frames, w, 1.0f, mix1);
    mm_cond_mix(ctx_a, frames, w, 3.0f, mixs);
    int scale_ok = 1;
    for (uint64_t i = 0; i < frames * MM_DIN && scale_ok; i++)
        if (mixs[i] != 3.0f * mix1[i])
            scale_ok = 0;
    mm_check(sc, scale_ok, "(b) a escala entra na mistura, antes da conv", "");

    free(ctx_a); free(ctx_b);
    free(out_a); free(out_a2); free(out_b);
    free(mix1); free(mixs);
}

/* ------------------------------------------------------------------ */
/* CLI                                                                */
/* ------------------------------------------------------------------ */
static void mm_usage(void)
{
    printf(
        "uso: motor minicond [--model DIR] [--frames N] [--latent-len N]\n"
        "                    [--seed N] [--out FILE] [--dump-context FILE]\n"
        "                    [--dump-tensors DIR] [--compare FILE] [--quiet]\n\n"
        "  Parte 1 do MiniMax Music 3 (condition encoder), validada sozinha.\n"
        "  --frames N       quadros de AR de 25 Hz (padrão 500 = 20 s)\n"
        "  --latent-len N   quadros de flow de saída (padrão: ceil, 1723 p/ 500)\n"
        "  --out FILE       grava a condição F32 [latent-len][2048]\n"
        "  --compare FILE   compara a saída com uma referência F32 do mesmo tamanho\n"
        "  --dump-context   grava o contexto sintético F32 [frames][32768]\n"
        "  --dump-tensors   grava os 4 pesos F32 crus (para o oráculo em torch)\n"
        "  --quiet          só as medidas, sem o cabeçalho\n");
}

int minimax_cond_main(Gov *g, const char *home, int argc, char **argv)
{
    const char *model = NULL, *out_path = NULL, *ctx_path = NULL;
    const char *tensors_dir = NULL, *cmp_path = NULL;
    uint64_t frames = 500, out_len = 0, seed = 1234;
    int quiet = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model = argv[++i];
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--latent-len") == 0 && i + 1 < argc) out_len = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--dump-context") == 0 && i + 1 < argc) ctx_path = argv[++i];
        else if (strcmp(argv[i], "--dump-tensors") == 0 && i + 1 < argc) tensors_dir = argv[++i];
        else if (strcmp(argv[i], "--compare") == 0 && i + 1 < argc) cmp_path = argv[++i];
        else if (strcmp(argv[i], "--quiet") == 0) quiet = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            mm_usage();
            return 0;
        }
    }
    if (frames < 1 || frames > 9000) {
        printf("FAIL: --frames fora de 1..9000\n");
        return 1;
    }
    if (out_len == 0)
        out_len = mm_latent_frames_ceil(frames);
    if (out_len < 1 || out_len > 65536) {
        printf("FAIL: --latent-len fora de 1..65536\n");
        return 1;
    }

    char dir[1024];
    if (model)
        snprintf(dir, sizeof dir, "%s", model);
    else
        snprintf(dir, sizeof dir, "%s/models/minimax-music3", home);

    MmCond m;
    char err[256];
    long avail0 = gov_mem_available_mb();
    double t_open = gov_now();
    if (mm_open(&m, dir, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        return 1;
    }
    double t_open_ms = (gov_now() - t_open) * 1000.0;

    if (!quiet) {
        printf("MiniMax Music 3 — Parte 1: condition encoder\n");
        printf("  modelo      %s/condition_encoder.gguf\n", dir);
        printf("  4 tensores   proj.weight [3,4096,2048] + proj.bias [2048]\n");
        printf("               layer_weight_logits [8] + layer_scale [1]  (F32, %.1f MB)\n",
               (double)m.size / (1024.0 * 1024.0));
        printf("  carga        %.0f ms (mmap, sem cópia de peso)\n", t_open_ms);
        printf("  quadros AR   %llu (%.2f s a 25 Hz) -> %llu de flow\n",
               (unsigned long long)frames, (double)frames / 25.0,
               (unsigned long long)out_len);
    }

    float w[MM_LAYERS], scale = 0.0f;
    mm_cond_weights(&m, w, &scale);

    Score sc = { 0, 0 };
    if (!quiet) {
        printf("\n== pesos por fatia (e) ==\n");
        mm_test_weights(&m, &sc);
        printf("\n== conv (a)(b) ==\n");
        mm_test_conv_taps(&m, &sc);
        printf("\n== reamostragem (d) ==\n");
        mm_test_resample(&sc);
        printf("\n== contraste e determinismo (c) ==\n");
        mm_test_contrast(&m, w, scale, &sc);
    }

    /* ---------------- execução de verdade ---------------- */
    float *ctx = malloc(frames * MM_CTX * sizeof(float));
    float *mix = malloc(frames * MM_DIN * sizeof(float));
    float *conv = malloc(frames * MM_DOUT * sizeof(float));
    float *cond = malloc(out_len * MM_DOUT * sizeof(float));
    if (!ctx || !mix || !conv || !cond) {
        printf("FAIL: sem memória para %llu quadros\n", (unsigned long long)frames);
        return 1;
    }
    mm_synth_context(ctx, frames, seed);

    double ms_mix = 0, ms_conv = 0, ms_resamp = 0;
    double t0 = gov_now();
    mm_cond_forward(&m, ctx, frames, w, scale, out_len, cond, mix, conv,
                    &ms_mix, &ms_conv, &ms_resamp);
    double total_ms = (gov_now() - t0) * 1000.0;

    uint64_t n_out = out_len * MM_DOUT;
    long avail1 = gov_mem_available_mb();

    printf("\n== medidas (contexto sintético, seed %llu, %d threads) ==\n",
           (unsigned long long)seed, matvec_threads());
    printf("  contexto     %llu x %d = %.1f MB, rms por fatia 1.0000\n",
           (unsigned long long)frames, MM_CTX,
           (double)frames * MM_CTX * 4.0 / (1024.0 * 1024.0));
    printf("  mix          rms %.6f\n", mm_rms(mix, frames * MM_DIN));
    printf("  conv         rms %.6f, finito %s\n", mm_rms(conv, frames * MM_DOUT),
           mm_finite(conv, frames * MM_DOUT) ? "sim" : "NAO");
    printf("  condição     rms %.6f, finito %s, %llu quadros x 2048\n",
           mm_rms(cond, n_out), mm_finite(cond, n_out) ? "sim" : "NAO",
           (unsigned long long)out_len);
    printf("  tempo        mix %.0f ms + conv %.0f ms + nearest %.0f ms = %.0f ms\n",
           ms_mix, ms_conv, ms_resamp, total_ms);
    printf("  RAM          disponível %ld MB -> %ld MB (rss %ld MB)\n",
           avail0, avail1, gov_self_rss_mb());

    int big_ok = mm_finite(cond, n_out) && mm_rms(cond, n_out) > 0.0;
    mm_check(&sc, big_ok, "(1) condição finita e não nula", "");

    if (ctx_path) {
        if (mm_write_raw(ctx_path, ctx, frames * MM_CTX * sizeof(float)) == 0)
            printf("  gravado      %s (contexto F32, %llu bytes)\n", ctx_path,
                   (unsigned long long)(frames * MM_CTX * sizeof(float)));
    }
    if (out_path) {
        if (mm_write_raw(out_path, cond, n_out * sizeof(float)) == 0)
            printf("  gravado      %s (condição F32, %llu bytes)\n", out_path,
                   (unsigned long long)(n_out * sizeof(float)));
    }
    if (tensors_dir) {
        char p[1200];
        snprintf(p, sizeof p, "%s/proj_weight.f32", tensors_dir);
        mm_write_raw(p, m.w, (uint64_t)MM_KERNEL * MM_DIN * MM_DOUT * sizeof(float));
        snprintf(p, sizeof p, "%s/proj_bias.f32", tensors_dir);
        mm_write_raw(p, m.bias, MM_DOUT * sizeof(float));
        snprintf(p, sizeof p, "%s/layer_weight_logits.f32", tensors_dir);
        mm_write_raw(p, m.logits, MM_LAYERS * sizeof(float));
        snprintf(p, sizeof p, "%s/layer_scale.f32", tensors_dir);
        mm_write_raw(p, m.scale, sizeof(float));
        printf("  gravado      %s/{proj_weight,proj_bias,layer_weight_logits,layer_scale}.f32\n",
               tensors_dir);
    }
    if (cmp_path) {
        float *ref = mm_read_raw(cmp_path, n_out * sizeof(float));
        if (ref) {
            double maxd = 0.0, rmsd = 0.0;
            for (uint64_t i = 0; i < n_out; i++) {
                double d = fabs((double)cond[i] - (double)ref[i]);
                if (d > maxd) maxd = d;
                rmsd += d * d;
            }
            rmsd = sqrt(rmsd / (double)n_out);
            double cos = mm_cos(cond, ref, n_out);
            printf("  vs oráculo   maxdiff %.3g, rms(diff) %.3g, cos %.6f\n",
                   maxd, rmsd, cos);
            char det[160];
            snprintf(det, sizeof det, "maxdiff %.3g, cos %.6f", maxd, cos);
            mm_check(&sc, maxd < 1e-4 && cos > 0.9999,
                     "(2) contra a referência em torch", det);
            free(ref);
        }
    }

    printf("\n%d passaram, %d falharam\n", sc.pass, sc.fail);

    free(ctx); free(mix); free(conv); free(cond);
    mm_close(&m);
    (void)g;
    return sc.fail == 0 ? 0 : 1;
}
