#define _GNU_SOURCE
#include "motor.h"

#include <errno.h>
#include <sys/stat.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------ */
/* Registro de modelos da casa                                         */
/* ------------------------------------------------------------------ */
/*
 * Motores-alvo dos projetos da casa. Devem ficar 100% prontos.
 * Presenca checada por access() no arquivo principal de cada modelo.
 */
const ModelDef MOTOR_MODELS[MOTOR_MAX_MODELS] = {
    /* --- voz --- */
    { "qwen3-tts-0.6b", "tts",
      "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf", 700, 0,
      "Qwen3-TTS 0.6B Base (clonagem)" },
    { "qwen3-tts-1.7b", "tts-design",
      "models/qwen3_tts/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign/snapshots/5ecdb67327fd37bb2e042aab12ff7391903235d3/model.safetensors",
      3900, 0, "Qwen3-TTS 1.7B VoiceDesign (voz por descricao)" },
    { "voxcpm2", "tts",
      "models/voxcpm2/VoxCPM2/voxcpm2-q8_0.gguf", 3000, 0,
      "VoxCPM2 q8_0" },
    { "lfm3-omni-2b", "omni",
      "models/lfm3_omni/LFM3-Omni-2B.gguf", 2200, 0,
      "LFM3 Omni 2B (Akhenaton)" },

    /* --- musica --- */
    { "minimax-music3", "music",
      "models/minimax-music3/language_model_q4_0.gguf", 8200, 0,
      "MiniMax Music 3 (LM 5.6G + transformer 1.4G + vocoder)" },
    { "ace-step-xl", "music",
      "../../dev-projetos 2/ace-step-studio-data/models/acestep-v15-xl-turbo-Q4_K_M.gguf",
      3400, 0, "ACE-Step XL Turbo + VAE" },

    /* --- texto / imagem (Akhenaton) --- */
    { "qwen3-9b-especial", "chat",
      "models/qwen3_9b/qwen3-9b-especial.gguf", 6000, 0,
      "DeepSeek-V4-Pro-Qwen3.5-9B heretic MTP Q4_K_M (Akhenaton)" },
    { "spark_x2_6_4b", "chat",
      "models/spark_x2_6/Spark-X2.6-4B-Q8_0.gguf", 4500, 0,
      "Spark-X2.6-4B Q8_0 (spark2_5 densa GQA, motor C proprio)" },
    { "ming-image-4b", "image",
      "ComfyUI/models/diffusion_models/ming_image_0.1_design_int8_convrot.safetensors",
      6000, 0, "Ming 4B image (diffusion 5.8G + text encoder 19G)" },

    /* --- video / lip-sync --- */
    { "musetalk", "lipsync",
      "../../dev-projetos 2/lipsync-lab/MuseTalk/models/musetalkV15/unet.pth",
      5500, 0, "MuseTalk V1.5 lip-sync (interface: 12labs)" },
};
const int MOTOR_MODEL_COUNT = 10;

/* ------------------------------------------------------------------ */
/* Estado                                                              */
/* ------------------------------------------------------------------ */
typedef struct {
    Gov       gov;
    char      home[512];
    Store     store;
    GgufIndex ix;
    int       loaded;
    long      loaded_ram_mb;
    char      loaded_id[64];
    Plan      plan;
    double    started;
} State;

typedef struct {
    int    id;
    char   kind[8];
    char   model[64];
    char   text[512];
    char   caption[512];
    char   lyrics[4096];
    float  dur;
    int    steps;
    int    ngen;
    char   home[512];
    char   video[512];
    char   audio[512];
    char   out[512];
    char   status[16];
    double t0;
    double secs;
    long   frames;
    char   err[256];
} Job;

#define MAX_JOBS 64
static Job g_jobs[MAX_JOBS];
static int g_njobs;
static int g_next_id = 1;
static pthread_mutex_t g_mux = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_gen_mux = PTHREAD_MUTEX_INITIALIZER;

/* ------------------------------------------------------------------ */
/* Auxiliares                                                          */
/* ------------------------------------------------------------------ */
static int job_running_id_locked(void)
{
    for (int i = 0; i < g_njobs; i++)
        if (strcmp(g_jobs[i].status, "rodando") == 0)
            return g_jobs[i].id;
    return 0;
}

static const ModelDef *model_find(const char *id)
{
    for (int i = 0; i < MOTOR_MODEL_COUNT; i++)
        if (strcmp(MOTOR_MODELS[i].id, id) == 0)
            return &MOTOR_MODELS[i];
    return NULL;
}

static void path_join(const char *home, const char *rel, char *out, size_t n)
{
    snprintf(out, n, "%s/%s", home, rel);
}

static void reply(HttpResp *r, int status, char *body)
{
    r->status = status;
    r->body = body;
    r->ctype = "application/json";
}

static char *json_error(const char *msg)
{
    Buf b;
    buf_init(&b, 128);
    buf_addf(&b, "{\"ok\":false,\"error\":\"%s\"}", msg);
    return buf_take(&b);
}

static void unload(State *st)
{
    if (!st->loaded)
        return;
    store_close(&st->store);
    gguf_free(&st->ix);
    gov_release(&st->gov, st->loaded_ram_mb, 0);
    st->loaded = 0;
    st->loaded_ram_mb = 0;
    st->loaded_id[0] = '\0';
}

/* ------------------------------------------------------------------ */
/* Rotas                                                               */
/* ------------------------------------------------------------------ */
static void h_health(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req;
    State *st = ud;
    Buf b;
    buf_init(&b, 192);
    buf_addf(&b,
             "{\"ok\":true,\"motor\":\"%s\",\"uptime_s\":%.1f,"
             "\"loaded\":%s}",
             MOTOR_VERSION, gov_now() - st->started,
             st->loaded ? "true" : "false");
    reply(resp, 200, buf_take(&b));
}

static void h_models(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req;
    State *st = ud;
    Buf b;
    buf_init(&b, 1024);
    buf_add(&b, "{\"ok\":true,\"models\":[");
    for (int i = 0; i < MOTOR_MODEL_COUNT; i++) {
        char path[1024];
        path_join(st->home, MOTOR_MODELS[i].rel_path, path, sizeof path);
        int present = access(path, R_OK) == 0;
        buf_addf(&b,
                 "%s{\"id\":\"%s\",\"family\":\"%s\",\"present\":%s,"
                 "\"need_ram_mb\":%ld,\"need_vram_mb\":%ld,\"note\":\"%s\"}",
                 i ? "," : "", MOTOR_MODELS[i].id, MOTOR_MODELS[i].family,
                 present ? "true" : "false", MOTOR_MODELS[i].need_ram_mb,
                 MOTOR_MODELS[i].need_vram_mb, MOTOR_MODELS[i].note);
    }
    buf_add(&b, "]}");
    reply(resp, 200, buf_take(&b));
}

static void h_stats(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req;
    State *st = ud;
    int running = 0;
    pthread_mutex_lock(&g_mux);
    for (int i = 0; i < g_njobs; i++)
        if (strcmp(g_jobs[i].status, "rodando") == 0)
            running++;
    pthread_mutex_unlock(&g_mux);

    Buf b;
    buf_init(&b, 768);
    buf_addf(&b,
             "{\"ok\":true,\"uptime_s\":%.1f,"
             "\"ram\":{\"total_mb\":%ld,\"available_mb\":%ld,\"rss_mb\":%ld,"
             "\"budget_mb\":%ld,\"reserved_mb\":%ld},"
             "\"vram\":{\"total_mb\":%d,\"free_mb\":%d,\"budget_mb\":%ld,"
             "\"reserved_mb\":%ld},"
             "\"disk\":{\"budget_mbs\":%.0f,\"avg_mbs\":%.1f,"
             "\"charged_bytes\":%llu,\"store_read_bytes\":%llu},"
             "\"cache\":{\"slots\":%d,\"used_mb\":%ld,\"peak_mb\":%ld,"
             "\"gets\":%llu,\"hits\":%llu,\"misses\":%llu},"
             "\"loaded\":\"%s\",\"jobs_running\":%d}",
             gov_now() - st->started,
             gov_mem_total_mb(), gov_mem_available_mb(), gov_self_rss_mb(),
             st->gov.ram_budget_mb, st->gov.ram_reserved_mb,
             gov_vram_total_mb(), gov_vram_free_mb(),
             st->gov.vram_budget_mb, st->gov.vram_reserved_mb,
             st->gov.disk_budget_mbs,
             (st->gov.disk_t0 > 0 && gov_now() > st->gov.disk_t0)
                 ? ((double)st->gov.disk_bytes_total / (1024.0 * 1024.0)) /
                       (gov_now() - st->gov.disk_t0)
                 : 0.0,
             (unsigned long long)st->gov.disk_bytes_total,
             (unsigned long long)st->store.bytes_read,
             st->store.n_slots, st->store.used_mb, st->store.peak_mb,
             (unsigned long long)st->store.gets,
             (unsigned long long)st->store.hits,
             (unsigned long long)st->store.misses,
             st->loaded ? st->loaded_id : "", running);
    reply(resp, 200, buf_take(&b));
}

static void h_load(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    char id[64];
    if (!json_get_str(req->body, "model", id, sizeof id)) {
        reply(resp, 400, json_error("campo 'model' obrigatorio"));
        return;
    }
    const ModelDef *m = model_find(id);
    if (!m) {
        reply(resp, 404, json_error("modelo desconhecido"));
        return;
    }

    char path[1024];
    path_join(st->home, m->rel_path, path, sizeof path);
    if (access(path, R_OK) != 0) {
        reply(resp, 404, json_error("arquivo do modelo ausente"));
        return;
    }

    unload(st);

    char err[256];
    GgufIndex ix;
    if (gguf_load(&ix, path, err, sizeof err) != 0) {
        reply(resp, 500, json_error(err));
        return;
    }

    long vram = st->gov.vram_budget_mb;
    if (vram <= 0) {
        vram = gov_vram_free_mb();
        if (vram < 0)
            vram = 0;
    }
    Plan plan;
    plan_hybrid(&ix, vram, m->need_ram_mb, &plan);

    char why[200];
    if (gov_admit(&st->gov, m->need_ram_mb, 0, why, sizeof why) != 0) {
        gguf_free(&ix);
        reply(resp, 503, json_error(why));
        return;
    }
    if (store_open(&st->store, path, m->need_ram_mb, 4096) != 0) {
        gguf_free(&ix);
        reply(resp, 500, json_error("nao foi possivel abrir o cache de tensores"));
        return;
    }

    st->ix = ix;
    st->plan = plan;
    st->loaded = 1;
    st->loaded_ram_mb = m->need_ram_mb;
    snprintf(st->loaded_id, sizeof st->loaded_id, "%s", m->id);
    gov_reserve(&st->gov, m->need_ram_mb, 0);

    Buf b;
    buf_init(&b, 512);
    buf_addf(&b,
             "{\"ok\":true,\"model\":\"%s\",\"arch\":\"%s\",\"tensors\":%llu,"
             "\"data_mb\":%llu,\"cache_budget_mb\":%ld,"
             "\"plan\":{\"vram_mb\":%llu,\"ram_mb\":%llu,\"disk_mb\":%llu,"
             "\"n_gpu\":%d,\"n_cpu\":%d,\"n_stream\":%d}}",
             m->id, ix.arch, (unsigned long long)ix.n_tensors,
             (unsigned long long)(gguf_data_bytes(&ix) / (1024u * 1024u)),
             m->need_ram_mb,
             (unsigned long long)(plan.vram_bytes / (1024u * 1024u)),
             (unsigned long long)(plan.ram_bytes / (1024u * 1024u)),
             (unsigned long long)(plan.disk_bytes / (1024u * 1024u)),
             plan.n_gpu, plan.n_cpu, plan.n_stream);
    reply(resp, 200, buf_take(&b));
}

static void h_unload(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req;
    State *st = ud;
    unload(st);
    reply(resp, 200, strdup("{\"ok\":true}"));
}

static void h_tensor(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    if (!st->loaded) {
        reply(resp, 409, json_error("nenhum modelo carregado"));
        return;
    }
    char name[128];
    if (!json_get_str(req->body, "name", name, sizeof name)) {
        reply(resp, 400, json_error("campo 'name' obrigatorio"));
        return;
    }

    uint64_t hits_before = st->store.hits;
    uint8_t *data = NULL;
    uint64_t nbytes = 0;
    char err[256];
    double t0 = gov_now();
    if (store_get(&st->store, &st->ix, name, &st->gov, &data, &nbytes,
                  err, sizeof err) != 0) {
        reply(resp, 404, json_error(err));
        return;
    }
    double secs = gov_now() - t0;
    int hit = st->store.hits > hits_before;

    Buf b;
    buf_init(&b, 256);
    buf_addf(&b,
             "{\"ok\":true,\"name\":\"%s\",\"bytes\":%llu,\"hit\":%s,"
             "\"secs\":%.3f,\"mbs\":%.1f}",
             name, (unsigned long long)nbytes, hit ? "true" : "false",
             secs, (!hit && secs > 0)
                       ? ((double)nbytes / (1024.0 * 1024.0)) / secs
                       : 0.0);
    reply(resp, 200, buf_take(&b));
}

static void *job_thread(void *arg)
{
    Job *j = arg;
    int rc = 0;
    /* Uma geracao pesada por vez: os motores usam GBs de RAM/VRAM. */
    pthread_mutex_lock(&g_gen_mux);
    int sem_motor = (strcmp(j->kind, "music") == 0)
                        ? (strstr(j->model, "minimax") != NULL)
                        : (strncmp(j->model, "voxcpm2", 7) != 0);
    if (sem_motor) {
        pthread_mutex_unlock(&g_gen_mux);
        pthread_mutex_lock(&g_mux);
        j->secs = gov_now() - j->t0;
        snprintf(j->err, sizeof j->err,
                 "modelo '%s' sem caminho de geracao no motor C", j->model);
        snprintf(j->status, sizeof j->status, "erro");
        pthread_mutex_unlock(&g_mux);
        return NULL;
    }
    if (strcmp(j->kind, "music") == 0) {
        char ditp[1024], vaep[1024], txtp[1024], tmp[1024];
        const char *D = "../../dev-projetos 2/ace-step-studio-data/models";
        snprintf(tmp, sizeof tmp, "%s/acestep-v15-xl-turbo-Q4_K_M.gguf", D);
        path_join(j->home, tmp, ditp, sizeof ditp);
        snprintf(tmp, sizeof tmp, "%s/vae-BF16.gguf", D);
        path_join(j->home, tmp, vaep, sizeof vaep);
        snprintf(tmp, sizeof tmp, "%s/Qwen3-Embedding-0.6B-Q8_0.gguf", D);
        path_join(j->home, tmp, txtp, sizeof txtp);
        float dur = j->dur > 0 ? j->dur : 10.0f;
        int steps = j->steps > 0 ? j->steps : 8;
        rc = acestep_generate(ditp, vaep, txtp, j->caption, j->lyrics, "", "en",
                              dur, steps, j->out, 4, 0);
    } else {
        char modelp[1024], tokp[1024];
        path_join(j->home, "models/voxcpm2/VoxCPM2/voxcpm2-q8_0.gguf", modelp,
                  sizeof modelp);
        path_join(j->home, "models/voxcpm2/VoxCPM2/tokenizer.json", tokp,
                  sizeof tokp);
        int ngen = j->ngen > 0 ? j->ngen : 8;
        int steps = j->steps > 0 ? j->steps : 10;
        rc = voxcpm_generate(modelp, tokp, j->text, NULL, ngen, j->out, steps, 4,
                             0);
    }

    pthread_mutex_unlock(&g_gen_mux);
    pthread_mutex_lock(&g_mux);
    j->secs = gov_now() - j->t0;
    if (rc != 0) {
        snprintf(j->err, sizeof j->err, "falha na geracao (rc=%d)", rc);
        snprintf(j->status, sizeof j->status, "erro");
    } else {
        snprintf(j->status, sizeof j->status, "ok");
    }
    pthread_mutex_unlock(&g_mux);
    return NULL;
}

static void h_tts(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    char text[512], model[64] = "", out[512] = "";
    int ngen = 0, steps = 0;
    if (!json_get_str(req->body, "text", text, sizeof text)) {
        reply(resp, 400, json_error("campo 'text' obrigatorio"));
        return;
    }
    json_get_str(req->body, "model", model, sizeof model);
    json_get_str(req->body, "out", out, sizeof out);
    ngen = (int)json_get_num(req->body, "ngen", 0);
    steps = (int)json_get_num(req->body, "steps", 0);

    int busy = 0;
    pthread_mutex_lock(&g_mux);
    busy = job_running_id_locked();
    pthread_mutex_unlock(&g_mux);
    if (busy) {
        char msg[128];
        snprintf(msg, sizeof msg, "ja existe uma geracao em andamento (job #%d)", busy);
        reply(resp, 409, json_error(msg));
        return;
    }

    Job *j = NULL;
    pthread_mutex_lock(&g_mux);
    if (g_njobs < MAX_JOBS) {
        j = &g_jobs[g_njobs++];
        memset(j, 0, sizeof *j);
        j->id = g_next_id++;
        snprintf(j->kind, sizeof j->kind, "tts");
        snprintf(j->model, sizeof j->model, "%s",
                 model[0] ? model : "voxcpm2");
        snprintf(j->text, sizeof j->text, "%s", text);
        j->ngen = ngen;
        j->steps = steps;
        snprintf(j->home, sizeof j->home, "%s", st->home);
        if (out[0])
            snprintf(j->out, sizeof j->out, "%s", out);
        else
            snprintf(j->out, sizeof j->out, "/tmp/motor-%d.wav", j->id);
        snprintf(j->status, sizeof j->status, "rodando");
        j->t0 = gov_now();
    }
    pthread_mutex_unlock(&g_mux);

    if (!j) {
        reply(resp, 429, json_error("fila de jobs cheia"));
        return;
    }

    pthread_t th;
    if (pthread_create(&th, NULL, job_thread, j) != 0) {
        pthread_mutex_lock(&g_mux);
        snprintf(j->status, sizeof j->status, "erro");
        snprintf(j->err, sizeof j->err, "nao foi possivel criar a thread");
        pthread_mutex_unlock(&g_mux);
        reply(resp, 500, json_error("falha ao iniciar o job"));
        return;
    }
    pthread_detach(th);

    Buf b;
    buf_init(&b, 256);
    buf_addf(&b,
             "{\"ok\":true,\"job\":%d,\"model\":\"%s\",\"out\":\"%s\","
             "\"backend\":\"voxcpm\",\"status\":\"rodando\"}",
             j->id, j->model, j->out);
    reply(resp, 202, buf_take(&b));
}

static void h_music(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    char caption[512] = "", lyrics[4096] = "", model[64] = "", out[512] = "";
    json_get_str(req->body, "caption", caption, sizeof caption);
    if (!caption[0])
        json_get_str(req->body, "text", caption, sizeof caption);
    if (!caption[0]) {
        reply(resp, 400, json_error("campo 'caption' obrigatorio"));
        return;
    }
    json_get_str(req->body, "lyrics", lyrics, sizeof lyrics);
    json_get_str(req->body, "model", model, sizeof model);
    json_get_str(req->body, "out", out, sizeof out);
    long dur = json_get_num(req->body, "dur", 10);
    long steps = json_get_num(req->body, "steps", 8);

    int busy = 0;
    pthread_mutex_lock(&g_mux);
    busy = job_running_id_locked();
    pthread_mutex_unlock(&g_mux);
    if (busy) {
        char msg[128];
        snprintf(msg, sizeof msg, "ja existe uma geracao em andamento (job #%d)", busy);
        reply(resp, 409, json_error(msg));
        return;
    }

    Job *j = NULL;
    pthread_mutex_lock(&g_mux);
    if (g_njobs < MAX_JOBS) {
        j = &g_jobs[g_njobs++];
        memset(j, 0, sizeof *j);
        j->id = g_next_id++;
        snprintf(j->kind, sizeof j->kind, "music");
        snprintf(j->model, sizeof j->model, "%s",
                 model[0] ? model : "ace-step-xl");
        snprintf(j->caption, sizeof j->caption, "%s", caption);
        snprintf(j->lyrics, sizeof j->lyrics, "%s", lyrics);
        j->dur = (float)dur;
        j->steps = (int)steps;
        snprintf(j->home, sizeof j->home, "%s", st->home);
        if (out[0])
            snprintf(j->out, sizeof j->out, "%s", out);
        else
            snprintf(j->out, sizeof j->out, "/tmp/motor-%d.wav", j->id);
        snprintf(j->status, sizeof j->status, "rodando");
        j->t0 = gov_now();
    }
    pthread_mutex_unlock(&g_mux);

    if (!j) {
        reply(resp, 429, json_error("fila de jobs cheia"));
        return;
    }

    pthread_t th;
    if (pthread_create(&th, NULL, job_thread, j) != 0) {
        pthread_mutex_lock(&g_mux);
        snprintf(j->status, sizeof j->status, "erro");
        snprintf(j->err, sizeof j->err, "nao foi possivel criar a thread");
        pthread_mutex_unlock(&g_mux);
        reply(resp, 500, json_error("falha ao iniciar o job"));
        return;
    }
    pthread_detach(th);

    Buf b;
    buf_init(&b, 256);
    buf_addf(&b,
             "{\"ok\":true,\"job\":%d,\"model\":\"%s\",\"out\":\"%s\","
             "\"backend\":\"acestep\",\"status\":\"rodando\"}",
             j->id, j->model, j->out);
    reply(resp, 202, buf_take(&b));
}

static void h_audio(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)ud;
    char idbuf[32];
    /* extrai ?id=N */
    const char *q = strchr(req->path, '?');
    int jid = 0;
    if (q) {
        const char *p = strstr(q, "id=");
        if (p)
            jid = atoi(p + 3);
    }
    if (jid <= 0) {
        reply(resp, 400, json_error("parametro 'id' obrigatorio"));
        return;
    }
    char path[512] = "";
    pthread_mutex_lock(&g_mux);
    for (int i = 0; i < g_njobs; i++) {
        if (g_jobs[i].id == jid) {
            snprintf(path, sizeof path, "%s", g_jobs[i].out);
            break;
        }
    }
    pthread_mutex_unlock(&g_mux);
    if (!path[0]) {
        reply(resp, 404, json_error("job nao encontrado"));
        return;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        reply(resp, 404, json_error("arquivo de audio ausente"));
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        reply(resp, 500, json_error("sem memoria"));
        return;
    }
    fread(buf, 1, (size_t)sz, f);
    fclose(f);
    resp->status = 200;
    resp->body = buf;
    resp->body_len = (size_t)sz;
    resp->ctype = "audio/wav";
}

static void h_jobs(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req;
    (void)ud;
    Buf b;
    buf_init(&b, 512);
    buf_add(&b, "{\"ok\":true,\"jobs\":[");
    pthread_mutex_lock(&g_mux);
    for (int i = 0; i < g_njobs; i++) {
        Job *j = &g_jobs[i];
        buf_addf(&b,
                 "%s{\"id\":%d,\"model\":\"%s\",\"status\":\"%s\","
                 "\"out\":\"%s\",\"frames\":%ld,\"secs\":%.3f,\"err\":\"%s\"}",
                 i ? "," : "", j->id, j->model, j->status, j->out,
                 j->frames, j->secs, j->err);
    }
    pthread_mutex_unlock(&g_mux);
    buf_add(&b, "]}");
    reply(resp, 200, buf_take(&b));
}

static void h_musetalk(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)req; (void)ud;
    reply(resp, 501,
          json_error("MuseTalk em construcao - use CLI: motor musetalk --stage 4"));
}

static void h_ming(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    char prompt[2048] = "";
    char ref[512] = "";
    int seed = 42;
    if (job_running_id_locked()) {
        reply(resp, 409, json_error("motor ocupado com outro job"));
        return;
    }
    if (!json_get_str(req->body, "prompt", prompt, sizeof prompt) || !prompt[0]) {
        reply(resp, 400, json_error("campo 'prompt' obrigatorio"));
        return;
    }
    seed = (int)json_get_num(req->body, "seed", 42);
    json_get_str(req->body, "ref", ref, sizeof ref);
    int hm = (int)json_get_num(req->body, "ht", 8);
    int wm = (int)json_get_num(req->body, "htw", hm);

    mkdir("/tmp/ming-out", 0755);
    unsigned long n = (unsigned long)time(NULL);
    char out[1024];
    snprintf(out, sizeof out, "/tmp/ming-out/ming-%lu.png", n);

    int rc = ming_gen_run(st->home, NULL, prompt, seed,
                          ref[0] ? ref : NULL, out, hm, wm);
    if (rc != 0) {
        reply(resp, 500, json_error("falha na geracao de imagem"));
        return;
    }
    char body[2048];
    snprintf(body, sizeof body,
             "{\"ok\":true,\"imagem\":\"/v1/ming/img/ming-%lu.png\",\"arquivo\":\"%s\"}",
             n, out);
    reply(resp, 200, strdup(body));
}

static void h_ming_img(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)ud;
    const char *p = req->path;
    const char *base = "/v1/ming/img/";
    size_t bl = strlen(base);
    if (strncmp(p, base, bl) != 0) { reply(resp, 404, json_error("rota inexistente")); return; }
    const char *nome = p + bl;
    if (strstr(nome, "..") || strchr(nome, '/')) {
        reply(resp, 403, json_error("caminho invalido"));
        return;
    }
    char path[1200];
    snprintf(path, sizeof path, "/tmp/ming-out/%s", nome);
    FILE *f = fopen(path, "rb");
    if (!f) { reply(resp, 404, json_error("imagem nao encontrada")); return; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    resp->status = 200;
    resp->body = buf;
    resp->body_len = rd;
    resp->ctype = "image/png";
}

static void h_completion(HttpReq *req, HttpResp *resp, void *ud)
{
    (void)ud;
    State *st = (State *)ud;
    char model[64] = "spark_x2_6_4b", prompt[1024] = "";
    int n_gen = 128;
    if (!json_get_str(req->body, "prompt", prompt, sizeof prompt)) {
        json_get_str(req->body, "text", prompt, sizeof prompt);
    }
    if (!prompt[0]) {
        reply(resp, 400, json_error("campo 'prompt' obrigatorio"));
        return;
    }
    json_get_str(req->body, "model", model, sizeof model);
    n_gen = (int)json_get_num(req->body, "max_tokens", 128);

    const ModelDef *md = model_find(model);
    if (!md || strcmp(md->family, "chat") != 0) {
        reply(resp, 400, json_error("modelo nao encontrado ou nao e chat"));
        return;
    }

    char path[1024];
    path_join(st->home, md->rel_path, path, sizeof path);

    GgufIndex ix;
    char err[256];
    if (gguf_load(&ix, path, err, sizeof err) != 0) {
        reply(resp, 500, json_error(err));
        return;
    }
    Store s;
    if (store_open(&s, path, 4096, 4096) != 0) {
        gguf_free(&ix);
        reply(resp, 500, json_error("cache de tensores"));
        return;
    }
    Gov g;
    gov_init(&g, 0, 0, 512.0);

    Tok *tk = NULL;
    char terr[256];
    tok_load(&tk, path, terr, sizeof terr);

    char out[2048];
    int rc = spark_forward(&ix, &s, &g, tk, prompt, n_gen, out, sizeof out);
    tok_free(tk);
    store_close(&s);
    gguf_free(&ix);

    if (rc != 0) {
        reply(resp, 500, json_error("falha no forward do spark"));
        return;
    }
    reply(resp, 200, strdup(out));
}

static void h_static(HttpReq *req, HttpResp *resp, void *ud)
{
    State *st = ud;
    const char *p = req->path;
    char rel[512], path[1024];
    if (strcmp(p, "/") == 0)
        snprintf(rel, sizeof rel, "web/index.html");
    else if (strncmp(p, "/ui/", 4) == 0)
        snprintf(rel, sizeof rel, "web/%s", p + 4);
    else {
        reply(resp, 404, json_error("rota inexistente"));
        return;
    }
    if (strstr(rel, "..")) {
        reply(resp, 403, json_error("caminho invalido"));
        return;
    }
    snprintf(path, sizeof path, "%s", rel);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(path, sizeof path, "%s/motor-c/%s", st->home, rel);
        f = fopen(path, "rb");
    }
    if (!f) {
        reply(resp, 404, json_error("arquivo nao encontrado"));
        return;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) {
        fclose(f);
        reply(resp, 500, json_error("falha ao ler arquivo"));
        return;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        reply(resp, 500, json_error("sem memoria"));
        return;
    }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';

    const char *ctype = "application/octet-stream";
    size_t n = strlen(path);
    if (n > 5 && strcmp(path + n - 5, ".html") == 0) ctype = "text/html; charset=utf-8";
    else if (n > 4 && strcmp(path + n - 4, ".css") == 0) ctype = "text/css; charset=utf-8";
    else if (n > 3 && strcmp(path + n - 3, ".js") == 0) ctype = "application/javascript; charset=utf-8";
    else if (n > 4 && strcmp(path + n - 4, ".png") == 0) ctype = "image/png";
    else if (n > 4 && strcmp(path + n - 4, ".svg") == 0) ctype = "image/svg+xml";

    resp->status = 200;
    resp->body = buf;
    resp->body_len = rd;
    resp->ctype = ctype;
}

static void route(HttpReq *req, HttpResp *resp, void *ud)
{
    const char *p = req->path;
    int get = strcmp(req->method, "GET") == 0;
    int post = strcmp(req->method, "POST") == 0;

    if (get && strncmp(p, "/v1/ming/img/", 13) == 0)
        return h_ming_img(req, resp, ud);
    if (get && (strcmp(p, "/") == 0 || strncmp(p, "/ui/", 4) == 0))
        return h_static(req, resp, ud);
    if (get && strcmp(p, "/health") == 0)
        return h_health(req, resp, ud);
    if (get && strcmp(p, "/v1/models") == 0)
        return h_models(req, resp, ud);
    if (get && strcmp(p, "/v1/stats") == 0)
        return h_stats(req, resp, ud);
    if (get && strcmp(p, "/v1/jobs") == 0)
        return h_jobs(req, resp, ud);
    if (post && strcmp(p, "/v1/load") == 0)
        return h_load(req, resp, ud);
    if (post && strcmp(p, "/v1/unload") == 0)
        return h_unload(req, resp, ud);
    if (post && strcmp(p, "/v1/tensor") == 0)
        return h_tensor(req, resp, ud);
    if (post && strcmp(p, "/v1/tts") == 0)
        return h_tts(req, resp, ud);
    if (post && strcmp(p, "/v1/music") == 0)
        return h_music(req, resp, ud);
    if (get && strncmp(p, "/v1/audio", 9) == 0 && (p[9] == '\0' || p[9] == '?'))
        return h_audio(req, resp, ud);
    if (post && strcmp(p, "/v1/ming") == 0)
        return h_ming(req, resp, ud);
    if (post && strcmp(p, "/v1/completion") == 0)
        return h_completion(req, resp, ud);

    resp->status = 404;
    resp->ctype = "application/json";
    resp->body = strdup("{\"ok\":false,\"error\":\"rota inexistente\"}");
}

/* ------------------------------------------------------------------ */
/* CLI                                                                 */
/* ------------------------------------------------------------------ */
static int cmd_models(State *st)
{
    printf("%-26s %-11s %-8s %8s %8s  %s\n",
           "MODELO", "FAMILIA", "ARQUIVO", "RAM_MB", "VRAM_MB", "NOTA");
    for (int i = 0; i < MOTOR_MODEL_COUNT; i++) {
        char path[1024];
        path_join(st->home, MOTOR_MODELS[i].rel_path, path, sizeof path);
        printf("%-26s %-11s %-8s %8ld %8ld  %s\n",
               MOTOR_MODELS[i].id, MOTOR_MODELS[i].family,
               access(path, R_OK) == 0 ? "ok" : "ausente",
               MOTOR_MODELS[i].need_ram_mb, MOTOR_MODELS[i].need_vram_mb,
               MOTOR_MODELS[i].note);
    }
    return 0;
}

static int cmd_selftest(State *st)
{
    int pass = 0, fail = 0;
    char err[256];

    long avail = gov_mem_available_mb();
    long total = gov_mem_total_mb();
    printf("[%s] meminfo: total %ld MB, disponivel %ld MB\n",
           (avail > 0 && total > 0) ? "PASS" : "FAIL", total, avail);
    avail > 0 ? pass++ : fail++;

    int vt = gov_vram_total_mb(), vf = gov_vram_free_mb();
    printf("[INFO] vram: total %d MB, livre %d MB\n", vt, vf);

    for (int i = 0; i < MOTOR_MODEL_COUNT; i++) {
        char path[1024];
        path_join(st->home, MOTOR_MODELS[i].rel_path, path, sizeof path);
        if (access(path, R_OK) != 0) {
            printf("[SKIP] %-26s ausente\n", MOTOR_MODELS[i].id);
            continue;
        }
        if (!strstr(path, ".gguf")) {
            printf("[INFO] %-26s presente (nao-GGUF, safetensors)\n",
                   MOTOR_MODELS[i].id);
            pass++;
            continue;
        }
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("[FAIL] %-26s %s\n", MOTOR_MODELS[i].id, err);
            fail++;
            continue;
        }
        long vram = st->gov.vram_budget_mb > 0 ? st->gov.vram_budget_mb : 2048;
        Plan plan;
        plan_hybrid(&ix, vram, MOTOR_MODELS[i].need_ram_mb, &plan);
        printf("[PASS] %-26s arch=%-10s tensores=%llu dados=%llu MB "
               "gpu=%llu MB cpu=%llu MB disco=%llu MB (%d/%d/%d)\n",
               MOTOR_MODELS[i].id, ix.arch,
               (unsigned long long)ix.n_tensors,
               (unsigned long long)(gguf_data_bytes(&ix) / (1024u * 1024u)),
               (unsigned long long)(plan.vram_bytes / (1024u * 1024u)),
               (unsigned long long)(plan.ram_bytes / (1024u * 1024u)),
               (unsigned long long)(plan.disk_bytes / (1024u * 1024u)),
               plan.n_gpu, plan.n_cpu, plan.n_stream);
        gguf_free(&ix);
        pass++;
    }

    /* cache de tensores: 128 MB, primeiro tensor duas vezes (miss, hit) */
    char path[1024];
    path_join(st->home, "models/voxcpm2/VoxCPM2/voxcpm2-q8_0.gguf", path, sizeof path);
    if (access(path, R_OK) == 0) {
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) == 0) {
            Store s;
            if (store_open(&s, path, 128, 4096) == 0) {
                const char *first = NULL;
                for (uint64_t i = 0; i < ix.n_tensors; i++)
                    if (ix.tensors[i].nbytes > 0) {
                        first = ix.tensors[i].name;
                        break;
                    }
                uint8_t *d = NULL;
                uint64_t nb = 0;
                int a = store_get(&s, &ix, first, &st->gov, &d, &nb, err, sizeof err);
                int b = a == 0 ? store_get(&s, &ix, first, &st->gov, &d, &nb, err, sizeof err) : -1;
                int ok = a == 0 && b == 0 && s.hits == 1 && s.misses == 1;
                printf("[%s] cache: tensor '%s' %llu bytes, hits=%llu misses=%llu "
                       "usado=%ld MB\n", ok ? "PASS" : "FAIL",
                       first ? first : "?", (unsigned long long)nb,
                       (unsigned long long)s.hits, (unsigned long long)s.misses,
                       s.used_mb);
                ok ? pass++ : fail++;
                store_close(&s);
            } else {
                printf("[FAIL] cache: nao abriu\n");
                fail++;
            }
            gguf_free(&ix);
        }
    } else {
        printf("[SKIP] cache: voxcpm2 ausente\n");
    }

    /*
     * Balde de disco: a rajada inicial e de 1 s (64 MB). Cobrar 80 MB
     * obriga a esperar ~0,25 s; cobrar 4 MB nao espera nada, por desenho.
     */
    Gov g;
    gov_init(&g, 0, 0, 64.0);
    double t0 = gov_now();
    gov_disk_charge(&g, 4u * 1024u * 1024u);
    double burst = gov_now() - t0;
    t0 = gov_now();
    gov_disk_charge(&g, 80u * 1024u * 1024u);
    double dt = gov_now() - t0;
    int tok = burst < 0.01 && dt >= 0.20;
    printf("[%s] disco: rajada de 4 MB em %.3f s, 80 MB a 64 MB/s em %.3f s\n",
           tok ? "PASS" : "FAIL", burst, dt);
    tok ? pass++ : fail++;

    /*
     * Invariante do fluxo residual do DiT: depois de um bloco residual a norma
     * nao pode desabar nem crescer mais de 10x. Foi essa a assinatura do bug em
     * que o rms_rows normalizava w->h in-place e destruia o residuo (self_h
     * ficava MENOR que a entrada da camada). O guarda roda tambem no forward
     * real; aqui garantimos que ele acusa o que deve e cala o que nao deve.
     */
    {
        static const struct { const char *nome; double v[4]; int viola; } casos[] = {
            { "cresce normal",    { 1.0, 1.4, 1.6, 2.5 },  0 },
            { "plano",            { 1.0, 1.0, 1.0, 1.0 },  0 },
            { "oscila 3%",        { 1.0, 0.97, 1.2, 1.1 }, 0 },
            { "residuo morto",    { 1.0, 0.4, 0.4, 1.0 },  1 },
            { "explosao 250x",     { 1.0, 1.2, 250.0, 250.0 }, 1 },
            { "cai na 3a camada", { 1.0, 1.5, 0.6, 1.2 },  1 },
        };
        static const char *blocos[3] = { "self_attn", "cross_attn", "mlp" };
        const int ncasos = (int)(sizeof casos / sizeof casos[0]);
        int ok = 1;
        for (int c = 0; c < ncasos; c++) {
            int viu = 0;
            for (int b = 0; b < 3; b++) {
                char why[256];
                if (acestep_resid_check(blocos[b], casos[c].v[b], casos[c].v[b + 1],
                                        why, sizeof why) != 0)
                    viu = 1;
            }
            if (viu != casos[c].viola) {
                printf("[FAIL] invariante residual: caso '%s' %s\n", casos[c].nome,
                       viu ? "acusou indevidamente" : "passou em silencio");
                ok = 0;
            }
        }
        printf("[%s] invariante residual: %d casos (queda, explosao, normal)\n",
               ok ? "PASS" : "FAIL", ncasos);
        ok ? pass++ : fail++;
    }

    long f = wav_write_silence("/tmp/motor-selftest.wav", 24000, 12000);
    printf("[%s] wav: %ld quadros em /tmp/motor-selftest.wav\n",
           f == 12000 ? "PASS" : "FAIL", f);
    f == 12000 ? pass++ : fail++;

    printf("\n%d passaram, %d falharam\n", pass, fail);
    return fail == 0 ? 0 : 1;
}

/*
 * Prova de kernel: matvec de um tensor real do Qwen3-TTS 0.6B.
 * Grava o vetor de entrada em /tmp/motor-ref-x.bin para a referencia
 * independente em tools/ref_matvec.py comparar o resultado.
 */
static int cmd_kerneltest(State *st)
{
    char path[1024], err[256];
    path_join(st->home,
              "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf",
              path, sizeof path);

    GgufIndex ix;
    if (gguf_load(&ix, path, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        return 1;
    }

    const char *want = "talker.blk.0.attn_q.weight";
    GgufTensor *tn = NULL;
    for (uint64_t i = 0; i < ix.n_tensors; i++)
        if (strcmp(ix.tensors[i].name, want) == 0) {
            tn = &ix.tensors[i];
            break;
        }
    if (!tn) {
        printf("FAIL: tensor %s ausente\n", want);
        gguf_free(&ix);
        return 1;
    }

    Store s;
    if (store_open(&s, path, 256, 64) != 0) {
        printf("FAIL: cache de tensores\n");
        gguf_free(&ix);
        return 1;
    }
    uint8_t *w = NULL;
    uint64_t nb = 0;
    if (store_get(&s, &ix, want, &st->gov, &w, &nb, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        store_close(&s);
        gguf_free(&ix);
        return 1;
    }

    const uint64_t cols = tn->dims[0];
    const uint64_t rows = tn->dims[1];
    float *x = malloc((size_t)cols * sizeof(float));
    float *y = malloc((size_t)rows * sizeof(float));
    if (!x || !y) {
        printf("FAIL: sem memoria\n");
        free(x);
        free(y);
        store_close(&s);
        gguf_free(&ix);
        return 1;
    }

    for (uint64_t i = 0; i < cols; i++)
        x[i] = sinf((float)i * 0.001f) + 0.5f;

    double t0 = gov_now();
    int rc = matvec(tn->type, w, rows, cols, x, y);
    double ms = (gov_now() - t0) * 1000.0;
    if (rc != 0) {
        printf("FAIL: tipo %s nao suportado no matvec\n", ggml_type_name(tn->type));
        free(x);
        free(y);
        store_close(&s);
        gguf_free(&ix);
        return 1;
    }

    double sum = 0.0, l2 = 0.0;
    for (uint64_t i = 0; i < rows; i++) {
        sum += (double)y[i];
        l2 += (double)y[i] * (double)y[i];
    }

    FILE *fx = fopen("/tmp/motor-ref-x.bin", "wb");
    if (fx) {
        fwrite(x, sizeof(float), (size_t)cols, fx);
        fclose(fx);
    }

    float *w0 = malloc((size_t)cols * sizeof(float));
    if (w0)
        deq_row(tn->type, w, w0, cols);

    printf("{\"tensor\":\"%s\",\"type\":\"%s\",\"rows\":%llu,"
           "\"cols\":%llu,\"ms\":%.1f,"
           "\"y\":[%.6f,%.6f,%.6f,%.6f],\"sum\":%.6f,\"l2\":%.6f,"
           "\"w8\":[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f],"
           "\"x8\":[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]}\n",
           want, ggml_type_name(tn->type), (unsigned long long)rows,
           (unsigned long long)cols, ms, y[0], y[1], y[2], y[3], sum, l2,
           w0 ? w0[0] : 0.0f, w0 ? w0[1] : 0.0f, w0 ? w0[2] : 0.0f,
           w0 ? w0[3] : 0.0f, w0 ? w0[4] : 0.0f, w0 ? w0[5] : 0.0f,
           w0 ? w0[6] : 0.0f, w0 ? w0[7] : 0.0f,
           x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
    free(w0);

    free(x);
    free(y);
    store_close(&s);
    gguf_free(&ix);
    return 0;
}

/*
 * Lista os tensores de um GGUF (nome, tipo, dimensoes, bytes).
 * Util para mapear a arquitetura (talker, code_pred, code2wav) sem
 * precisar de Python.
 */
static int cmd_tensors(State *st, const char *patharg)
{
    char path[1024];
    if (patharg && patharg[0]) {
        snprintf(path, sizeof path, "%s", patharg);
    } else {
        path_join(st->home,
                  "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf",
                  path, sizeof path);
    }

    char err[256];

    /* .safetensors: leitor proprio (mmap + header JSON) */
    size_t plen = strlen(path);
    if (plen > 12 && !strcmp(path + plen - 12, ".safetensors")) {
        SafIndex sx;
        if (saf_load(&sx, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        printf("arquivo: %s\n", path);
        printf("formato: safetensors  tensores: %llu  data_offset: %llu  "
               "file_size: %zu\n",
               (unsigned long long)sx.n_t,
               (unsigned long long)sx.data_off, sx.size);
        printf("%-60s %-8s %12s  %s\n", "TENSOR", "TIPO", "BYTES", "DIMS");
        uint64_t total = 0;
        for (uint64_t i = 0; i < sx.n_t; i++) {
            SafTensor *t = &sx.t[i];
            total += t->nbytes;
            printf("%-60s %-8s %12llu  ", t->name, saf_dtype_name(t->dtype),
                   (unsigned long long)t->nbytes);
            for (int d = t->ndim - 1; d >= 0; d--)
                printf("%llu%s", (unsigned long long)t->dims[d],
                       d ? "x" : "");
            printf("\n");
        }
        printf("total de dados: %.1f MB\n", (double)total / (1024.0 * 1024.0));
        saf_free(&sx);
        return 0;
    }

    GgufIndex ix;
    if (gguf_load(&ix, path, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        return 1;
    }

    printf("arquivo: %s\n", path);
    printf("version: %u  tensores: %llu  kv: %llu  data_offset: %llu  "
           "file_size: %llu\n",
           ix.version, (unsigned long long)ix.n_tensors,
           (unsigned long long)ix.n_kv, (unsigned long long)ix.data_offset,
           (unsigned long long)ix.file_size);
    printf("arch: %s  name: %s\n", ix.arch, ix.name);
    printf("%-60s %-8s %12s  %s\n", "TENSOR", "TIPO", "BYTES", "DIMS");
    uint64_t total = 0;
    for (uint64_t i = 0; i < ix.n_tensors; i++) {
        GgufTensor *t = &ix.tensors[i];
        printf("%-60s %-8s %12llu  ", t->name, ggml_type_name(t->type),
               (unsigned long long)t->nbytes);
        for (uint32_t d = 0; d < t->n_dims; d++)
            printf("%s%llu", d ? "x" : "", (unsigned long long)t->dims[d]);
        printf("\n");
        total += t->nbytes;
    }
    printf("total de dados: %llu bytes (%.1f MB)\n",
           (unsigned long long)total, total / (1024.0 * 1024.0));

    /* Agrupamento por prefixo para mapear blocos. */
    printf("\n--- prefixos (primeiro segmento do nome) ---\n");
    char seen[256][128];
    int nseen = 0;
    for (uint64_t i = 0; i < ix.n_tensors; i++) {
        char buf[128];
        snprintf(buf, sizeof buf, "%s", ix.tensors[i].name);
        char *dot = strchr(buf, '.');
        if (dot)
            *dot = '\0';
        int found = 0;
        for (int s = 0; s < nseen; s++)
            if (strcmp(seen[s], buf) == 0) {
                found = 1;
                break;
            }
        if (!found && nseen < 256) {
            snprintf(seen[nseen], sizeof seen[nseen], "%s", buf);
            nseen++;
        }
    }
    for (int s = 0; s < nseen; s++)
        printf("  %s\n", seen[s]);

    gguf_free(&ix);
    return 0;
}

/*
 * Bench do matvec Q4_K: compara o caminho fundido com a desquantizacao
 * ingenua (deq_row + dot) e mede o tempo de cada um.
 */
static int cmd_bench(State *st)
{
    char path[1024], err[256];
    path_join(st->home,
              "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf",
              path, sizeof path);
    GgufIndex ix;
    if (gguf_load(&ix, path, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err);
        return 1;
    }
    const char *want = "talker.blk.0.attn_q.weight";
    GgufTensor *tn = NULL;
    for (uint64_t i = 0; i < ix.n_tensors; i++)
        if (strcmp(ix.tensors[i].name, want) == 0) { tn = &ix.tensors[i]; break; }
    if (!tn) { printf("FAIL: %s ausente\n", want); gguf_free(&ix); return 1; }

    Store s;
    if (store_open(&s, path, 700, 4096) != 0) { printf("FAIL: cache\n"); gguf_free(&ix); return 1; }
    uint8_t *w = NULL; uint64_t nb = 0;
    if (store_get(&s, &ix, want, &st->gov, &w, &nb, err, sizeof err) != 0) {
        printf("FAIL: %s\n", err); store_close(&s); gguf_free(&ix); return 1;
    }

    const uint64_t cols = tn->dims[0], rows = tn->dims[1];
    float *x = malloc(cols * sizeof(float));
    float *y1 = malloc(rows * sizeof(float));
    float *y2 = malloc(rows * sizeof(float));
    float *row = malloc(cols * sizeof(float));
    for (uint64_t i = 0; i < cols; i++)
        x[i] = sinf((float)i * 0.001f) + 0.5f;

    /* referencia: deq_row + dot */
    const uint64_t rb = (cols / 256) * 144;
    for (uint64_t r = 0; r < rows; r++) {
        deq_row(tn->type, w + r * rb, row, cols);
        double acc = 0.0;
        for (uint64_t c = 0; c < cols; c++)
            acc += (double)row[c] * (double)x[c];
        y2[r] = (float)acc;
    }

    /* mede o caminho fundido */
    const int reps = 20;
    double t0 = gov_now();
    for (int i = 0; i < reps; i++)
        matvec(tn->type, w, rows, cols, x, y1);
    double ms_fused = (gov_now() - t0) * 1000.0 / reps;

    /* mede a referencia ingenua */
    t0 = gov_now();
    for (int i = 0; i < reps; i++) {
        for (uint64_t r = 0; r < rows; r++) {
            deq_row(tn->type, w + r * rb, row, cols);
            double acc = 0.0;
            for (uint64_t c = 0; c < cols; c++)
                acc += (double)row[c] * (double)x[c];
            y2[r] = (float)acc;
        }
    }
    double ms_naive = (gov_now() - t0) * 1000.0 / reps;

    double maxdiff = 0.0;
    for (uint64_t r = 0; r < rows; r++) {
        double d = fabs((double)y1[r] - (double)y2[r]);
        if (d > maxdiff) maxdiff = d;
    }
    double gflops = (2.0 * (double)rows * (double)cols) / (ms_fused * 1e6);
    printf("{\"tensor\":\"%s\",\"rows\":%llu,\"cols\":%llu,"
           "\"ms_fused\":%.2f,\"ms_naive\":%.2f,\"speedup\":%.2f,"
           "\"maxdiff\":%.3g,\"gflops\":%.2f}\n",
           want, (unsigned long long)rows, (unsigned long long)cols,
           ms_fused, ms_naive, ms_naive / ms_fused, maxdiff, gflops);

    free(x); free(y1); free(y2); free(row);
    store_close(&s);
    gguf_free(&ix);
    return 0;
}

static void usage(const char *argv0)
{
    printf("motor %s — motor unico em C para os modelos da casa\n\n"
           "uso: %s [serve|models|selftest|kerneltest|info] [opcoes]\n\n"
           "  --home DIR       raiz dos modelos (padrao: %s)\n"
           "  --port N         porta da API (padrao: 8790)\n"
           "  --ram-mb N       teto de RAM do motor (0 = sem teto)\n"
           "  --vram-mb N      teto de VRAM do motor (0 = sem teto)\n"
           "  --disk-mbs N     teto de leitura de disco (padrao: 512)\n"
           "  --threads N      threads do matvec (padrao: nucleos online)\n"
            "\ncomandos: serve models selftest kerneltest bench info tensors kv qwen35test sparktest qwen35gen talker17 musetalk minicond\n"
           "  minicond                Parte 1 do MiniMax Music 3 (condition encoder), com testes\n"
           "  tensors [caminho.gguf]  lista os tensores do GGUF (default: Qwen3-TTS 0.6B)\n"
           "  kv [caminho.gguf]       dump dos hiperparametros (default: 9B heretic)\n",
           MOTOR_VERSION, argv0,
           getenv("MOTOR_HOME") ? getenv("MOTOR_HOME")
                                : "/mnt/hd1/dev-projetos 3/BlueBookStudio");
}

int main(int argc, char **argv)
{
    State st;
    memset(&st, 0, sizeof st);
    snprintf(st.home, sizeof st.home, "%s",
             getenv("MOTOR_HOME") ? getenv("MOTOR_HOME")
                                  : "/mnt/hd1/dev-projetos 3/BlueBookStudio");

    long ram_mb = 0, vram_mb = 0;
    double disk_mbs = 512.0;
    int port = 8790;
    int threads = 0; /* 0 = automatico (nucleos online) */
    const char *cmd = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--home") == 0 && i + 1 < argc)
            snprintf(st.home, sizeof st.home, "%s", argv[++i]);
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ram-mb") == 0 && i + 1 < argc)
            ram_mb = atol(argv[++i]);
        else if (strcmp(argv[i], "--vram-mb") == 0 && i + 1 < argc)
            vram_mb = atol(argv[++i]);
        else if (strcmp(argv[i], "--disk-mbs") == 0 && i + 1 < argc)
            disk_mbs = atof(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-' && !cmd)
            cmd = argv[i];
    }

    gov_init(&st.gov, ram_mb, vram_mb, disk_mbs);
    {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        matvec_set_threads(threads > 0 ? threads : (ncpu > 0 ? (int)ncpu : 1));
    }
    st.started = gov_now();

    if (cmd && strcmp(cmd, "models") == 0)
        return cmd_models(&st);
    if (cmd && strcmp(cmd, "selftest") == 0)
        return cmd_selftest(&st);
    if (cmd && strcmp(cmd, "kerneltest") == 0)
        return cmd_kerneltest(&st);
    if (cmd && strcmp(cmd, "bench") == 0)
        return cmd_bench(&st);
    if (cmd && strcmp(cmd, "talkergen") == 0) {
        char path[1024], err[256];
        path_join(st.home,
                  "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf",
                  path, sizeof path);
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        Store s;
        if (store_open(&s, path, 700, 4096) != 0) {
            printf("FAIL: cache de tensores\n");
            gguf_free(&ix);
            return 1;
        }
        int rc = talker_generate_test(&ix, &s, &st.gov);
        store_close(&s);
        gguf_free(&ix);
        return rc;
    }
    if (cmd && strcmp(cmd, "talkertest") == 0) {
        char path[1024], err[256];
        path_join(st.home,
                  "models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf",
                  path, sizeof path);
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        Store s;
        if (store_open(&s, path, 700, 4096) != 0) {
            printf("FAIL: cache de tensores\n");
            gguf_free(&ix);
            return 1;
        }
        int rc = talker_layer_test(&ix, &s, &st.gov);
        store_close(&s);
        gguf_free(&ix);
        return rc;
    }
    if (cmd && strcmp(cmd, "qwen35test") == 0) {
        char path[1024], err[256];
        path_join(st.home, "models/qwen3_9b/qwen3-9b-especial.gguf",
                  path, sizeof path);
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        Store s;
        if (store_open(&s, path, 2048, 4096) != 0) {
            printf("FAIL: cache de tensores\n");
            gguf_free(&ix);
            return 1;
        }
        int rc = qwen35_layer_test(&ix, &s, &st.gov);
        store_close(&s);
        gguf_free(&ix);
        return rc;
    }
    if (cmd && strcmp(cmd, "sparktest") == 0) {
        char path[1024], err[256];
        path_join(st.home, "models/spark_x2_6/Spark-X2.6-4B-Q8_0.gguf",
                  path, sizeof path);
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        Store s;
        if (store_open(&s, path, 4096, 4096) != 0) {
            printf("FAIL: cache de tensores\n");
            gguf_free(&ix);
            return 1;
        }
        int rc = spark_layer_test(&ix, &s, &st.gov);
        store_close(&s);
        gguf_free(&ix);
        return rc;
    }
    if (cmd && strcmp(cmd, "talker17") == 0) {
        char path[1024];
        const char *modelarg = NULL;
        int ngen = 4;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
                modelarg = argv[++i];
            else if (strcmp(argv[i], "--ngen") == 0 && i + 1 < argc)
                ngen = atoi(argv[++i]);
        }
        if (modelarg && modelarg[0]) {
            if (modelarg[0] == '/')
                snprintf(path, sizeof path, "%s", modelarg);
            else
                path_join(st.home, modelarg, path, sizeof path);
        } else {
            path_join(st.home,
                      "models/qwen3_tts/.cache/huggingface/hub/"
                      "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign/snapshots/"
                      "5ecdb67327fd37bb2e042aab12ff7391903235d3/model.safetensors",
                      path, sizeof path);
        }
        return talker17_generate_test(path, ngen);
    }
    if (cmd && strcmp(cmd, "voxcpm") == 0) {
        char path[1024], tokp[1024];
        const char *text = NULL, *ids = NULL, *wav = NULL;
        const char *modelarg = NULL, *tokarg = NULL;
        int ngen = 8, steps = 10, stage = 3, verbose = 0;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
                modelarg = argv[++i];
            else if (strcmp(argv[i], "--tok") == 0 && i + 1 < argc)
                tokarg = argv[++i];
            else if ((strcmp(argv[i], "--text") == 0 ||
                      strcmp(argv[i], "-t") == 0) && i + 1 < argc)
                text = argv[++i];
            else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc)
                ids = argv[++i];
            else if ((strcmp(argv[i], "--out") == 0 ||
                      strcmp(argv[i], "-o") == 0) && i + 1 < argc)
                wav = argv[++i];
            else if (strcmp(argv[i], "--ngen") == 0 && i + 1 < argc)
                ngen = atoi(argv[++i]);
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)
                steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc)
                stage = atoi(argv[++i]);
            else if (strcmp(argv[i], "-v") == 0)
                verbose = 1;
            else if (argv[i][0] != '-' && strcmp(argv[i], "voxcpm") != 0)
                text = argv[i];
        }
        if (modelarg && modelarg[0]) {
            if (modelarg[0] == '/')
                snprintf(path, sizeof path, "%s", modelarg);
            else
                path_join(st.home, modelarg, path, sizeof path);
        } else {
            path_join(st.home, "models/voxcpm2/VoxCPM2/voxcpm2-q8_0.gguf", path,
                      sizeof path);
        }
        if (tokarg && tokarg[0]) {
            if (tokarg[0] == '/')
                snprintf(tokp, sizeof tokp, "%s", tokarg);
            else
                path_join(st.home, tokarg, tokp, sizeof tokp);
        } else if (ids && ids[0]) {
            tokp[0] = '\0';
        } else {
            path_join(st.home, "models/voxcpm2/VoxCPM2/tokenizer.json", tokp,
                      sizeof tokp);
        }
        if (!wav)
            wav = "/tmp/voxcpm_out.wav";
        return voxcpm_generate(path, tokp, text, ids, ngen, wav, steps, stage,
                               verbose);
    }

    if (cmd && strcmp(cmd, "minicond") == 0)
        return minimax_cond_main(&st.gov, st.home, argc, argv);

    if (cmd && strcmp(cmd, "acestep") == 0) {
        char ditp[1024], vaep[1024], txtp[1024], wav[1024];
        const char *da = NULL, *va = NULL, *ta = NULL, *out = NULL;
        const char *cap = "", *lyr = "", *metas = "", *lang = "en";
        float dur = 10.0f;
        int steps = 8, stage = 3, verbose = 0;
        for (int i = 1; i < argc; i++) {
            if ((strcmp(argv[i], "--dit") == 0) && i + 1 < argc) da = argv[++i];
            else if ((strcmp(argv[i], "--vae") == 0) && i + 1 < argc) va = argv[++i];
            else if ((strcmp(argv[i], "--txt") == 0) && i + 1 < argc) ta = argv[++i];
            else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--text") == 0) && i + 1 < argc) cap = argv[++i];
            else if (strcmp(argv[i], "--lyrics") == 0 && i + 1 < argc) lyr = argv[++i];
            else if (strcmp(argv[i], "--metas") == 0 && i + 1 < argc) metas = argv[++i];
            else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) lang = argv[++i];
            else if (strcmp(argv[i], "--dur") == 0 && i + 1 < argc) dur = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) stage = atoi(argv[++i]);
            else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) out = argv[++i];
            else if (strcmp(argv[i], "-v") == 0) verbose = 1;
        }
        const char *D = "../../dev-projetos 2/ace-step-studio-data/models";
        char tmp[1024];
        if (da && da[0]) { if (da[0]=='/') snprintf(ditp,sizeof ditp,"%s",da); else path_join(st.home, da, ditp, sizeof ditp); }
        else { snprintf(tmp,sizeof tmp,"%s/acestep-v15-xl-turbo-Q4_K_M.gguf",D); path_join(st.home, tmp, ditp, sizeof ditp); }
        if (va && va[0]) { if (va[0]=='/') snprintf(vaep,sizeof vaep,"%s",va); else path_join(st.home, va, vaep, sizeof vaep); }
        else { snprintf(tmp,sizeof tmp,"%s/vae-BF16.gguf",D); path_join(st.home, tmp, vaep, sizeof vaep); }
        if (ta && ta[0]) { if (ta[0]=='/') snprintf(txtp,sizeof txtp,"%s",ta); else path_join(st.home, ta, txtp, sizeof txtp); }
        else { snprintf(tmp,sizeof tmp,"%s/Qwen3-Embedding-0.6B-Q8_0.gguf",D); path_join(st.home, tmp, txtp, sizeof txtp); }
        if (out && out[0]) snprintf(wav, sizeof wav, "%s", out);
        else snprintf(wav, sizeof wav, "/tmp/acestep_out.wav");
        return acestep_generate(ditp, vaep, txtp, cap, lyr, metas, lang, dur,
                               steps, wav, stage, verbose);
    }

    if (cmd && strcmp(cmd, "qwen35gen") == 0) {
        char path[1024], err[256];
        const char *prompt = NULL;
        const char *modelarg = NULL;
        int ngen = 8;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)
                modelarg = argv[++i];
            else if (strcmp(argv[i], "--ngen") == 0 && i + 1 < argc)
                ngen = atoi(argv[++i]);
            else if (argv[i][0] != '-' && strcmp(argv[i], "qwen35gen") != 0)
                prompt = argv[i];
        }
        if (modelarg && modelarg[0]) {
            if (modelarg[0] == '/')
                snprintf(path, sizeof path, "%s", modelarg);
            else
                path_join(st.home, modelarg, path, sizeof path);
        } else {
            path_join(st.home, "models/qwen3_9b/qwen3-9b-especial.gguf",
                      path, sizeof path);
        }
        GgufIndex ix;
        if (gguf_load(&ix, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        int cache_mb = (int)(ix.file_size / (1024u * 1024u)) + 256;
        store_close(&st.store);
        Store s;
        if (store_open(&s, path, cache_mb, 4096) != 0) {
            printf("FAIL: cache de tensores\n");
            gguf_free(&ix);
            return 1;
        }
        int rc = qwen35_generate_test(&ix, &s, &st.gov, prompt, ngen);
        store_close(&s);
        gguf_free(&ix);
        return rc;
    }

    if (cmd && strcmp(cmd, "musetalk") == 0) {
        const char *model_dir = NULL, *video = NULL, *audio = NULL, *out = NULL;
        int stage = 0, bbox_shift = 0, batch = 8, fps = 25, frames = 0;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
            else if (strcmp(argv[i], "--video") == 0 && i + 1 < argc) video = argv[++i];
            else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) audio = argv[++i];
            else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) out = argv[++i];
            else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) stage = atoi(argv[++i]);
            else if (strcmp(argv[i], "--bbox_shift") == 0 && i + 1 < argc) bbox_shift = atoi(argv[++i]);
            else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch = atoi(argv[++i]);
            else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) fps = atoi(argv[++i]);
            else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = atoi(argv[++i]);
        }
        return musetalk_run(st.home, model_dir, video, audio, out,
                            stage, bbox_shift, batch, fps, frames);
    }

    if (cmd && strcmp(cmd, "ming-gen") == 0) {
        const char *model_dir = NULL, *prompt = NULL, *ref = NULL;
        const char *out = "/tmp/ming-gen.png";
        int seed = 42;
        int hm = 8, wm = 8;   /* grade de patches; padrão 8×8 = 128×128 */
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
            else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = atoi(argv[++i]);
            else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref = argv[++i];
            else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out = argv[++i];
            else if (strcmp(argv[i], "--ht") == 0 && i + 1 < argc) { hm = wm = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--htw") == 0 && i + 1 < argc) wm = atoi(argv[++i]);
            else if (strcmp(argv[i], "--hth") == 0 && i + 1 < argc) hm = atoi(argv[++i]);
        }
        if (!prompt) { printf("uso: motor ming-gen --prompt \"...\" [--seed N] [--ht N] [--htw N] [--hth N] [--ref ref.bin] [--out img.png]\n  --ht: grade quadrada (8=128px, 16=256px, 32=512px, 48=768px, 64=1024px, 68=1088px)\n"); return 1; }
        return ming_gen_run(st.home, model_dir, prompt, seed, ref, out, hm, wm);
    }
    if (cmd && strcmp(cmd, "tok-ming") == 0) {
        const char *prompt = NULL;
        for (int i = 1; i < argc; i++)
            if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        if (!prompt) { printf("uso: motor tok-ming --prompt \"...\"\n"); return 1; }
        return ming_tok_run(st.home, prompt);
    }
    if (cmd && strcmp(cmd, "think-check") == 0) {
        const char *prompt = NULL;
        for (int i = 1; i < argc; i++)
            if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        if (!prompt) prompt = "banho e tosa com agendamento online";
        /* tokenizer F2b + TE V2 bf16 (F2a) */
        char tokp[1024], tep[1024];
        static const char *tcand[] = { "%s/motor-c/tools/ming-tokenizer.bin",
                                       "%s/dev-projetos 3/BlueBookStudio/motor-c/tools/ming-tokenizer.bin", 0 };
        static const char *ecand[] = { "%s/ComfyUI/models/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors",
                                       "%s/dev-projetos 3/BlueBookStudio/ComfyUI/models/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors", 0 };
        int okt = 0, oke = 0;
        for (int i = 0; tcand[i]; i++) {
            snprintf(tokp, sizeof tokp, tcand[i], st.home);
            FILE *f = fopen(tokp, "rb");
            if (f) { fclose(f); okt = 1; break; }
        }
        for (int i = 0; ecand[i]; i++) {
            snprintf(tep, sizeof tep, ecand[i], st.home);
            FILE *f = fopen(tep, "rb");
            if (f) { fclose(f); oke = 1; break; }
        }
        if (!okt || !oke) { printf("think-check: tokenizer(%d) TE(%d) não encontrados\n", okt, oke); return 1; }
        return ming_think_check(tep, tokp, prompt);
    }
    if (cmd && strcmp(cmd, "ming") == 0) {
        const char *model_dir = NULL;
        int stage = 0;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
            else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) stage = atoi(argv[++i]);
        }
        return ming_run(st.home, model_dir, stage);
    }
    if (cmd && strcmp(cmd, "tok") == 0) {
        char path[1024], err[256];
        path_join(st.home, "models/qwen3_9b/qwen3-9b-especial.gguf",
                  path, sizeof path);
        Tok *tk = NULL;
        if (tok_load(&tk, path, err, sizeof err) != 0) {
            printf("FAIL: %s\n", err);
            return 1;
        }
        const char *idsarg = NULL, *textarg = NULL;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc)
                idsarg = argv[++i];
            else if (strcmp(argv[i], "tok") == 0)
                ;
            else if (argv[i][0] != '-')
                textarg = argv[i];
        }
        if (idsarg) {
            int ids[4096];
            int n = 0;
            char *dup = strdup(idsarg);
            for (char *p = strtok(dup, ","); p && n < 4096;
                 p = strtok(NULL, ","))
                ids[n++] = atoi(p);
            free(dup);
            Buf b;
            buf_init(&b, 256);
            tok_decode(tk, ids, n, &b);
            printf("%s\n", b.p ? b.p : "");
            free(b.p);
        } else if (textarg) {
            int ids[8192];
            int n = tok_encode(tk, textarg, ids, 8192);
            printf("{\"n\":%d,\"ids\":[", n);
            for (int i = 0; i < n; i++)
                printf("%s%d", i ? "," : "", ids[i]);
            printf("]}\n");
        } else {
            printf("uso: ./motor tok \"texto\"  |  ./motor tok --ids 0,2834\n");
        }
        tok_free(tk);
        return 0;
    }
    if (cmd && strcmp(cmd, "tensors") == 0) {
        const char *p = NULL;
        for (int i = 1; i < argc; i++)
            if (argv[i][0] != '-') {
                if (strcmp(argv[i], "tensors") != 0)
                    p = argv[i];
            }
        return cmd_tensors(&st, p);
    }
    if (cmd && strcmp(cmd, "kv") == 0) {
        const char *p = NULL;
        for (int i = 1; i < argc; i++)
            if (argv[i][0] != '-') {
                if (strcmp(argv[i], "kv") != 0)
                    p = argv[i];
            }
        char path[1024];
        if (p && p[0])
            snprintf(path, sizeof path, "%s", p);
        else
            path_join(st.home, "models/qwen3_9b/qwen3-9b-especial.gguf",
                      path, sizeof path);
        gguf_dump_kv(path);
        return 0;
    }
    if (cmd && strcmp(cmd, "info") == 0) {
        printf("motor %s\nhome: %s\nRAM total: %ld MB, disponivel: %ld MB\n"
               "VRAM total: %d MB, livre: %d MB\n",
               MOTOR_VERSION, st.home, gov_mem_total_mb(),
               gov_mem_available_mb(), gov_vram_total_mb(), gov_vram_free_mb());
        return 0;
    }
    if (cmd && strcmp(cmd, "serve") != 0) {
        usage(argv[0]);
        return 2;
    }

    char err[256];
    printf("motor %s em http://127.0.0.1:%d (home: %s)\n",
           MOTOR_VERSION, port, st.home);
    printf("teto: RAM %ld MB, VRAM %ld MB, disco %.0f MB/s\n",
           ram_mb, vram_mb, disk_mbs);
    fflush(stdout);
    return http_serve(port, route, &st, err, sizeof err) == 0 ? 0 : 1;
}
