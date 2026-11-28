#ifndef MOTOR_H
#define MOTOR_H

#include <stddef.h>
#include <stdint.h>

#define MOTOR_VERSION "0.1.0"
#define MOTOR_MAX_TENSORS 8192
#define MOTOR_MAX_MODELS 12

/* Ming M6 v2: limite da grade de patches (tokens por lado) — 1088/16 = 68 */
#define MING_GRADE_MAX 68

/* ------------------------------------------------------------------ */
/* Governador de recursos: RAM, VRAM e disco com orçamento fixo.       */
/* ------------------------------------------------------------------ */
typedef struct {
    long   ram_budget_mb;    /* 0 = sem teto próprio (só o disponível) */
    long   vram_budget_mb;   /* 0 = sem teto próprio                  */
    double disk_budget_mbs;  /* 0 = sem limite de leitura             */

    long   ram_reserved_mb;
    long   vram_reserved_mb;

    double disk_tokens;      /* bytes disponíveis no balde            */
    double disk_last_refill; /* instante do último reabastecimento    */
    uint64_t disk_bytes_total; /* bytes cobrados do balde             */
    double   disk_t0;          /* instante da primeira cobrança       */
} Gov;

int  gov_init(Gov *g, long ram_mb, long vram_mb, double disk_mbs);

long gov_mem_available_mb(void);
long gov_mem_total_mb(void);
long gov_self_rss_mb(void);

int  gov_vram_total_mb(void); /* -1 quando não há GPU                */
int  gov_vram_free_mb(void);  /* -1 quando não há GPU                */

/* 0 = cabe no orçamento; -1 = recusado, com motivo em why. */
int  gov_admit(Gov *g, long ram_mb, long vram_mb, char *why, size_t whylen);
void gov_reserve(Gov *g, long ram_mb, long vram_mb);
void gov_release(Gov *g, long ram_mb, long vram_mb);

/* Consome `bytes` do balde de disco, dormindo o necessário.        */
int  gov_disk_charge(Gov *g, size_t bytes);
double gov_now(void);

/* ------------------------------------------------------------------ */
/* GGUF: leitura do cabeçalho, índice de tensores e carga limitada.    */
/* ------------------------------------------------------------------ */
typedef struct {
    char     name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset; /* relativo ao início da área de dados */
    uint64_t nbytes;
} GgufTensor;

typedef struct {
    int         ok;
    char        path[512];
    uint32_t    version;
    uint64_t    n_tensors;
    uint64_t    n_kv;
    uint64_t    data_offset;
    uint64_t    file_size;
    char        arch[64];
    char        name[128];
    GgufTensor *tensors;
} GgufIndex;

int  gguf_load(GgufIndex *ix, const char *path, char *err, size_t errlen);
void gguf_dump_kv(const char *path); /* imprime hiperparametros do cabecalho */
void gguf_free(GgufIndex *ix);
uint64_t gguf_data_bytes(const GgufIndex *ix);

typedef struct {
    uint64_t bytes_total;
    uint64_t bytes_done;
    double   secs;
    double   mbs;
} LoadReport;

/*
 * Colocação híbrida: quanto de peso cabe na VRAM, quanto sobra para a RAM
 * e quanto, se sobrar, tem de ser lido do disco a cada token.
 */
typedef struct Plan {
    uint64_t vram_bytes;
    uint64_t ram_bytes;
    uint64_t disk_bytes;
    int      n_gpu;
    int      n_cpu;
    int      n_stream;
} Plan;

int plan_hybrid(const GgufIndex *ix, long vram_mb, long ram_mb, Plan *out);

/*
 * Cache de tensores com teto de RAM: os pesos moram no disco e só o que
 * está em uso ocupa memória. É o que permite modelo maior que a RAM.
 */
typedef struct {
    char     name[128];
    uint64_t nbytes;
    uint8_t *data;
    uint64_t tick;
} StoreSlot;

typedef struct {
    int         fd;
    char        path[512];
    long        budget_mb;
    long        used_mb;
    long        peak_mb;
    StoreSlot  *slots;
    int         n_slots;
    int         cap_slots;
    uint64_t    tick;
    uint64_t    gets;
    uint64_t    hits;
    uint64_t    misses;
    uint64_t    bytes_read;
} Store;

int  store_open(Store *s, const char *path, long budget_mb, int cap_slots);
int  store_get(Store *s, const GgufIndex *ix, const char *name, Gov *g,
               uint8_t **data, uint64_t *nbytes, char *err, size_t errlen);
void store_close(Store *s);

/* Lê a área de dados em blocos, respeitando o balde de disco.        */
int gguf_stream_load(const GgufIndex *ix, Gov *g, long ram_cap_mb,
                     uint8_t **buf, LoadReport *rep, char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* Modelos da casa                                                     */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *id;
    const char *family;
    const char *rel_path;  /* relativo ao HOME do motor */
    long        need_ram_mb;
    long        need_vram_mb;
    const char *note;
} ModelDef;

extern const ModelDef MOTOR_MODELS[MOTOR_MAX_MODELS];
extern const int      MOTOR_MODEL_COUNT;

/* ------------------------------------------------------------------ */
/* API HTTP                                                            */
/* ------------------------------------------------------------------ */
typedef struct {
    char *method;
    char *path;
    char *body;
    int   body_len;
} HttpReq;

typedef struct {
    int         status;
    char       *body;   /* alocado no heap, liberado pelo servidor */
    size_t      body_len; /* 0 = calcular via strlen (compat. com handlers antigos) */
    const char *ctype;
} HttpResp;

typedef void (*HttpHandler)(HttpReq *req, HttpResp *resp, void *ud);

int http_serve(int port, HttpHandler handler, void *ud, char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* Utilidades                                                          */
/* ------------------------------------------------------------------ */
typedef struct {
    char  *p;
    size_t len;
    size_t cap;
} Buf;

void buf_init(Buf *b, size_t cap);
void buf_addf(Buf *b, const char *fmt, ...);
void buf_add(Buf *b, const char *s);
char *buf_take(Buf *b);

/* Extrai o valor string de `"key":"valor"`; 1 = achou. */
int json_get_str(const char *json, const char *key, char *out, size_t outlen);
long json_get_num(const char *json, const char *key, long fallback);

/* ------------------------------------------------------------------ */
/* Kernels numericos                                                   */
/* ------------------------------------------------------------------ */
const char *ggml_type_name(uint32_t type);

/* Converte uma linha de `n` elementos do tipo para float. */
void deq_row(uint32_t type, const uint8_t *src, float *dst, uint64_t n);

/* y[rows] = W[rows][cols] * x[cols], com W quantizado. */
int  matvec(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
            const float *x, float *y);

/*
 * CFG: y[rows][nvec] = W[rows][cols] * X[cols][nvec], entrelaçados por coluna
 * (x[c*nvec + v], y[r*nvec + v]). Lê o peso UMA vez para os nvec ramos e é
 * bit-idêntico a nvec chamadas de matvec (mesma ordem de parcelas por vetor).
 * nvec em 1..8.
 */
int  matvec_n(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
              const float *x, uint64_t nvec, float *y);

/*
 * Prefill: y[ntok][rows] = W[rows][cols] * x[ntok][cols], planares
 * (x[t*cols + c], y[t*rows + r]). Desquantiza cada linha uma vez e a aplica a
 * todos os tokens do bloco: o peso é lido 1 vez em vez de ntok vezes.
 * Bit-idêntico a ntok chamadas de matvec.
 */
int  matvec_tokens(uint32_t type, const uint8_t *w, uint64_t rows, uint64_t cols,
                   const float *x, uint64_t ntok, float *y);

void rmsnorm_f32(float *x, const float *w, uint64_t n, float eps);
void silu_f32(float *x, uint64_t n);

/* Softmax in place. */
void softmax_f32(float *x, uint64_t n);

/* SwiGLU: gate[i] = silu(gate[i]) * up[i], resultado em gate. */
void swiglu_f32(float *gate, const float *up, uint64_t n);

/* RoPE mRoPE interleaved: aplica rotacao em q (nhq heads) e k (nhk heads).
   pos3[3] sao as posicoes para os 3 eixos (temporal, altura, largura).
   mrope_section[3] define quantos pares de dimensoes por eixo. */
void rope_mrope_f32(float *q, float *k, uint64_t nhq, uint64_t nhk,
                    uint64_t head_dim, const int *pos3, float theta,
                    const int *mrope_section);

/* Copia a linha `idx` de uma tabela de embedding quantizada para dst (float). */
void embed_row_f32(uint32_t type, const uint8_t *table, uint64_t row_elems,
                   uint64_t idx, float *dst);

/* Paralelismo do matvec Q4_K (1..16 threads). */
void matvec_set_threads(int n);
int  matvec_threads(void);

/* Escreve um WAV PCM16 mono. Devolve os quadros escritos, -1 em erro. */
long wav_write_silence(const char *path, int sample_rate, long frames);

double motor_now(void);

/* Teste de uma camada do talker do Qwen3-TTS 0.6B sobre pesos reais. */
int talker_layer_test(GgufIndex *ix, Store *s, Gov *g);
int talker_generate_test(GgufIndex *ix, Store *s, Gov *g);

/* ------------------------------------------------------------------ */
/* .safetensors (HF): mmap + parser do header JSON                     */
/* ------------------------------------------------------------------ */
#define SAF_F32   0
#define SAF_F16   1
#define SAF_BF16  2

typedef struct {
    char     name[128];
    uint32_t dtype;
    int      ndim;
    uint64_t dims[4];
    uint64_t off;      /* relativo ao inicio da area de dados */
    uint64_t nbytes;
} SafTensor;

typedef struct {
    int            fd;
    const uint8_t *map;
    size_t         size;
    uint64_t       data_off;
    SafTensor     *t;
    uint64_t       n_t;
    char          *path;
} SafIndex;

int  saf_load(SafIndex *ix, const char *path, char *err, size_t errlen);
void saf_free(SafIndex *ix);
SafTensor *saf_find(SafIndex *ix, const char *name);
const uint8_t *saf_data(const SafIndex *ix, const SafTensor *t);
int  saf_get_f32(const SafIndex *ix, const char *name, float **out, uint64_t *n,
                 char *err, size_t errlen);
float saf_bf16_to_f32(uint16_t h);
float saf_half_to_f32(uint16_t h);
const char *saf_dtype_name(uint32_t dtype);

/* Talker do Qwen3-TTS 1.7B (safetensors BF16, hidden 2048).           */
int talker17_generate_test(const char *path, int n_gen);

/* Spark-X2.6-4B (arquitetura spark2_5, densa GQA).                    */
typedef struct Tok Tok;
int spark_layer_test(GgufIndex *ix, Store *s, Gov *g);
int spark_forward(GgufIndex *ix, Store *s, Gov *g,
                  const Tok *tok, const char *prompt, int n_gen,
                  char *out, size_t outlen);

/* Teste do bloco linear_attention (GatedDeltaNet) do qwen35 9B. */
int qwen35_layer_test(GgufIndex *ix, Store *s, Gov *g);
int qwen35_generate_test(GgufIndex *ix, Store *s, Gov *g,
                         const char *prompt, int n_gen);

/* VoxCPM2 (arch audiocpp): texto -> latentes (LM+DiT) -> WAV (VAE 48 kHz). */
int voxcpm_generate(const char *model_path, const char *tok_path, const char *text,
                    const char *ids_csv, int n_patch, const char *wavpath,
                    int steps, int stage, int verbose);

/* ACE-Step v1.5 XL turbo (arch acestep-dit): texto -> musica 48 kHz. */
/* Hook de progresso (estagio + passo) usado pelo servidor; NULL desliga. */
void acestep_set_progress(void (*fn)(void *, const char *, int, int), void *ud);

int acestep_generate(const char *dit_path, const char *vae_path,
                     const char *txt_path, const char *caption,
                     const char *lyrics, const char *metas, const char *lang,
                     float duration, int steps, const char *wavpath,
                     int stage, int verbose);

/* MuseTalk V1.5 (lipsync): video+audio -> video com lip-sync.
   stage 0 = inventário/smoke de modelos; stages >0 = pipeline (em construção). */
int musetalk_run(const char *home, const char *model_dir,
                 const char *video, const char *audio, const char *out,
                 int stage, int bbox_shift, int batch, int fps, int frames);

/*
 * Invariante do fluxo residual do DiT: a norma nao pode desabar depois de um
 * bloco residual (indica residuo sobrescrito) nem crescer mais de uma ordem
 * de grandeza. Usado dentro do forward e coberto pelo `selftest`.
 */
int acestep_resid_check(const char *bloco, double antes, double depois,
                        char *why, size_t wn);

/* MiniMax Music 3, Parte 1: condition encoder (8x4096 -> 2048 por quadro de
   flow). Valida-se sozinho com contexto sintetico; `--dump-*` alimenta o
   oraculo em torch (tools/cond_ref.py). */
int minimax_cond_main(Gov *g, const char *home, int argc, char **argv);

/* Tokenizador BPE byte-level, com vocabulario lido do proprio GGUF. */
typedef struct Tok Tok;
int  tok_load(Tok **out, const char *path, char *err, size_t errlen);
void tok_free(Tok *t);
int  tok_encode(const Tok *t, const char *text, int *ids, int max_ids);
void tok_decode(const Tok *t, const int *ids, int n, Buf *out);
const char *tok_piece(const Tok *t, int id);
int  tok_eos(const Tok *t);

#endif /* MOTOR_H */

/* Ming Image (difusao) — gerenciador isolado. */
int ming_run(const char *home, const char *model_dir, int stage);
int ming_tok_run(const char *home, const char *prompt);
int ming_gen_run(const char *home, const char *model_dir,
                const char *prompt, int seed,
                const char *ref_path, const char *out_path,
                int hm, int wm);

/* Ming V2 — thinker do Text Encoder (BailingMoeV2). F2c.
   Régua: tools/ming_te_trace.py (mtk-*.bin) × /tmp/mtc-*.bin (compara-mt.py). */
int ming_tok_load(const char *bin);
int ming_tok_encode(const char *text, uint32_t *out, int out_cap);
int ming_think_forward(SafIndex *ix, const uint32_t *ids_full, int n_full,
                       int dump, float *norms,
                       float **caps_ret, float **direct_ret, int *ndirect_ret);
int ming_think_check(const char *te_path, const char *tok_bin, const char *prompt);
/* ctx do DiT por prompt (thinker+connector, cache em tools/te-cache). F2e. */
int ming_te_ctx(const char *home, const char *prompt,
                float **caps, int *ncap, float **direct, int *ndirect);
