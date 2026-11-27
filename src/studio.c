/*
 * MOTOR Studio — cliente nativo (GTK4 + libadwaita) do engine ACE-Step.
 *
 * PROTÓTIPO (18/11): o desenho em C continua no `motor`; esta janela fala com
 * o `ace-server` do HOT-Step (LM 5 Hz + DiT + VAE, backend Vulkan), que gera a
 * faixa em dezenas de segundos. As opções expostas aqui foram copiadas do
 * próprio engine: `/props` (defaults) e `/plugins` (solvers, schedulers e
 * modos de guidance carregados por ele).
 *
 * Rotas usadas (verificadas no binário e por medição):
 *   GET  /health            -> {"status":"ok"}
 *   GET  /props             -> modelos, defaults e presets
 *   GET  /plugins           -> catálogo de solvers/schedulers/guidance
 *   POST /synth   {..}      -> {"id":"..."}
 *   GET  /job?id=ID         -> {"status","phase","phase_step","phase_total"}
 *   GET  /job?id=ID&result=1-> WAV
 *
 * Build: make studio
 * Uso:   ./studio [--ace-port N] [--ace BIN]
 *                [--mm-port N] [--mm-bin BIN] [--mm-cfg JSON]
 *                [--mm-lib DIR] [--mm-model ID]
 *
 * Os caminhos do audiocpp e o id do modelo podem vir do ambiente
 * (MOTOR_MM_BIN, MOTOR_MM_CFG, MOTOR_MM_LIB, MOTOR_MM_MODEL, MOTOR_MM_PORT);
 * a linha de comando vence o ambiente, que vence o padrão compilado.
 */
#include <adwaita.h>
#include <glib/gstdio.h>
#include <gst/gst.h>
#include <json-glib/json-glib.h>
#include <libsoup/soup.h>

#define STUDIO_APP_ID   "br.com.bluebook.MotorStudio"
#define STUDIO_TITLE    "MOTOR Studio"

/* instalação completa (1.5.2, backend Vulkan) + pasta de modelos GGUF */
#define ACE_BIN_DEFAULT "/mnt/hd1/dev-projetos 8/hot-step-1.5.2/engine/ace-server"
#define ACE_MODELS      "/mnt/hd1/dev-projetos 8/hot-step-data/models-proto"

/* MiniMax Music 3: servidor do audio.cpp (vendor) na 8081, backend CPU.
 * O binário linka libcublas mesmo em CPU, daí o LD_LIBRARY_PATH em cuda-libs. */
#define MM_BIN_DEFAULT   "/home/rafael/IA/audio.cpp-0.9.3/audiocpp_server"
#define MM_CFG_DEFAULT   "/home/rafael/IA/audio.cpp-0.9.3/server-music.json"
#define MM_LIB_DEFAULT   "/home/rafael/IA/audio.cpp-0.9.3/cuda-libs"
#define MM_MODEL_DEFAULT "minimax_music3_q4_0"

typedef struct {
    GtkApplication *app;
    AdwApplicationWindow *win;
    GtkWidget *stack;
    GtkWidget *status_chip;
    GtkWidget *prompt;          /* GtkTextView — estilo */
    GtkWidget *prompt_count;    /* contador de caracteres */
    GtkWidget *lyrics;          /* GtkTextView  — letra */
    GtkWidget *dur_row;
    GtkWidget *steps_row;
    GtkWidget *guidance_row;
    GtkWidget *shift_row;
    GtkWidget *temp_row;
    GtkWidget *seed_row;
    GtkWidget *solver_dd;
    GtkWidget *sched_dd;
    GtkWidget *guide_dd;
    /* faixa */
    GtkWidget *neg_prompt;
    GtkWidget *bpm_row;
    GtkWidget *key_row;
    GtkWidget *ts_dd;
    GtkWidget *lang_row;
    /* tarefa / edição */
    GtkWidget *task_dd;
    GtkWidget *track_dd;
    GtkWidget *rep_start_row;
    GtkWidget *rep_end_row;
    GtkWidget *cover_row;
    GtkWidget *ref_sub;         /* rótulo da dropzone de referência */
    char      *ref_path;        /* arquivo escolhido (lego/extract/cover/repaint) */
    /* LM */
    GtkWidget *lm_cfg_row;
    GtkWidget *lm_topp_row;
    GtkWidget *lm_topk_row;
    GtkWidget *lm_rep_row;
    GtkWidget *lm_minp_row;
    /* avançado */
    GtkWidget *stork_row;
    GtkWidget *custom_ts_row;
    GtkWidget *cfg_a_row;
    GtkWidget *cfg_b_row;
    /* pós */
    GtkWidget *dcw_row;
    GtkWidget *dcw_dd;
    GtkWidget *lshift_row;
    GtkWidget *lrescale_row;
    GtkWidget *lss_row;
    GtkWidget *pp_dd;
    GtkWidget *ppvae_row;
    GtkWidget *lrc_row;
    GtkWidget *clip_row;
    GtkWidget *fmt_dd;
    char       *plugins_json;
    GtkWidget *gen_btn;
    GtkWidget *gen_spinner;
    GtkWidget *gen_hint;
    GtkWidget *gen_bar;
    GtkWidget *play_btn;
    GtkWidget *seek;
    GtkWidget *time_lbl;
    GtkWidget *track_lbl;
    GtkWidget *jobs_list;
    GtkWidget *recent_list;
    GtkWidget *models_list;
    GstElement *playbin;
    guint       tick_id;
    int         port;
    char       *ace_bin;
    int         mm_port;
    char       *mm_bin;
    char       *mm_cfg;
    char       *mm_lib;         /* diretório das libs CUDA (LD_LIBRARY_PATH) */
    char       *mm_model;       /* id do modelo no server-music.json */
    GtkWidget  *engine_dd;      /* ACE-Step | MiniMax Music 3 */
    GtkWidget  *win_title;      /* AdwWindowTitle (subtítulo por motor) */
    char       *last_wav;
    gboolean    busy;
    gboolean    seeking;
    /* --- Ming: geração de imagem (motor C local) --- */
    GtkWidget  *ming_prompt;   /* GtkTextView */
    GtkWidget  *ming_seed;     /* GtkSpinButton */
    GtkWidget  *ming_go;
    GtkWidget  *ming_pic;      /* GtkPicture preview */
    GtkWidget  *ming_status;
    gboolean    ming_busy;
} Studio;

/* usados antes de serem definidos mais abaixo */
static void clear_list(GtkWidget *list);
static void refresh_recent(Studio *s);

/* ------------------------------------------------------------------ */
/* HTTP (libsoup 3) — chamadas bloqueantes, sempre fora da thread GTK  */
/* ------------------------------------------------------------------ */
static int g_port = 8090;
static int g_mm_port = 8081;

static char *http_call_on(int port, const char *method, const char *path,
                          const char *json, int *status_out)
{
    char url[512];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", port, path);
    SoupSession *sess = soup_session_new();
    SoupMessage *msg = soup_message_new(method, url);
    if (!msg) {
        g_object_unref(sess);
        return NULL;
    }
    if (json) {
        GBytes *body = g_bytes_new(json, strlen(json));
        soup_message_set_request_body_from_bytes(msg, "application/json", body);
        g_bytes_unref(body);
    }
    GError *err = NULL;
    GBytes *resp = soup_session_send_and_read(sess, msg, NULL, &err);
    char *out = NULL;
    if (resp) {
        gsize n = 0;
        const char *d = g_bytes_get_data(resp, &n);
        out = g_strndup(d, n);
        g_bytes_unref(resp);
    } else if (err) {
        g_error_free(err);
    }
    if (status_out)
        *status_out = soup_message_get_status(msg);
    g_object_unref(msg);
    g_object_unref(sess);
    return out;
}

static char *http_call(const char *method, const char *path, const char *json,
                       int *status_out)
{
    return http_call_on(g_port, method, path, json, status_out);
}

/*
 * POST multipart/form-data: parte `request` (o JSON de sempre) + parte
 * `audio` (o arquivo de referência). É o formato que o engine usa para
 * encodar a base em latents/audio_codes — o JSON puro não carrega áudio.
 */
static char *http_call_multipart(const char *path, const char *json,
                                 const char *audio_path, int *status_out)
{
    gchar *data = NULL;
    gsize len = 0;
    if (!g_file_get_contents(audio_path, &data, &len, NULL))
        return NULL;

    const char *ctype = "audio/wav";
    gchar *lower = g_ascii_strdown(audio_path, -1);
    if (g_str_has_suffix(lower, ".mp3"))
        ctype = "audio/mpeg";
    else if (g_str_has_suffix(lower, ".flac"))
        ctype = "audio/flac";
    else if (g_str_has_suffix(lower, ".ogg"))
        ctype = "audio/ogg";
    g_free(lower);

    char url[512];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", g_port, path);
    SoupSession *sess = soup_session_new();
    SoupMessage *msg = soup_message_new("POST", url);
    char *out = NULL;
    if (msg) {
        GBytes *abytes = g_bytes_new_take(data, len);
        SoupMultipart *mp = soup_multipart_new("multipart/form-data");
        soup_multipart_append_form_string(mp, "request", json);
        char *base = g_path_get_basename(audio_path);
        soup_multipart_append_form_file(mp, "audio", base, ctype, abytes);
        g_free(base);

        SoupMessageHeaders *hdrs = soup_message_get_request_headers(msg);
        GBytes *body = NULL;
        soup_multipart_to_message(mp, hdrs, &body);
        if (body) {
            /* g_strdup: set_request_body_from_bytes mexe nos headers e deixa
             * pendurado o ponteiro devolvido por headers_get_one. */
            char *ct = g_strdup(soup_message_headers_get_one(hdrs, "Content-Type"));
            soup_message_set_request_body_from_bytes(msg, ct, body);
            g_free(ct);
            g_bytes_unref(body);
        }
        soup_multipart_free(mp);
        g_bytes_unref(abytes);

        GError *err = NULL;
        GBytes *resp = soup_session_send_and_read(sess, msg, NULL, &err);
        if (resp) {
            gsize n = 0;
            const char *d = g_bytes_get_data(resp, &n);
            out = g_strndup(d, n);
            g_bytes_unref(resp);
        } else if (err) {
            g_error_free(err);
        }
        if (status_out)
            *status_out = soup_message_get_status(msg);
        g_object_unref(msg);
    }
    g_object_unref(sess);
    return out;
}

/*
 * Baixa um corpo binário (wav) para arquivo. Não dá para reusar http_call:
 * ele copia com strlen e um wav tem NUL no meio do cabeçalho.
 */
static gboolean http_download(const char *path, const char *outfile)
{
    char url[512];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", g_port, path);
    SoupSession *sess = soup_session_new();
    SoupMessage *msg = soup_message_new("GET", url);
    if (!msg) {
        g_object_unref(sess);
        return FALSE;
    }
    GError *err = NULL;
    GBytes *body = soup_session_send_and_read(sess, msg, NULL, &err);
    gboolean ok = FALSE;
    if (body && soup_message_get_status(msg) == 200) {
        gsize n = 0;
        const char *d = g_bytes_get_data(body, &n);
        if (n > 44 && g_file_set_contents(outfile, d, (gssize)n, NULL))
            ok = TRUE;
    }
    if (err)
        g_error_free(err);
    if (body)
        g_bytes_unref(body);
    g_object_unref(msg);
    g_object_unref(sess);
    return ok;
}

static gboolean mm_up(void)
{
    int st = 0;
    char *r = http_call_on(g_mm_port, "GET", "/health", NULL, &st);
    g_free(r);
    return st == 200;
}

/*
 * POST de geração do MiniMax: /v1/audio/speech devolve o ÁUDIO no corpo (WAV),
 * não um id de job como o /synth do ACE — daí não existir polling aqui. Se vier
 * JSON com o áudio em base64, decodifica; se vier erro, devolve o texto.
 */
static gboolean http_post_audio(int port, const char *path, const char *json,
                                const char *outfile, char **err_out,
                                int *status_out)
{
    if (err_out)
        *err_out = NULL;
    if (status_out)
        *status_out = 0;

    char url[512];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", port, path);
    SoupSession *sess = soup_session_new();
    soup_session_set_timeout(sess, 3600);   /* 20 s de música leva minutos */
    SoupMessage *msg = soup_message_new("POST", url);
    if (!msg) {
        g_object_unref(sess);
        return FALSE;
    }
    GBytes *in = g_bytes_new(json, strlen(json));
    soup_message_set_request_body_from_bytes(msg, "application/json", in);
    g_bytes_unref(in);

    GError *gerr = NULL;
    GBytes *resp = soup_session_send_and_read(sess, msg, NULL, &gerr);
    int status = soup_message_get_status(msg);
    if (status_out)
        *status_out = status;

    gboolean ok = FALSE;
    if (resp) {
        gsize n = 0;
        const char *d = g_bytes_get_data(resp, &n);
        if (status == 200) {
            if (n > 4 && memcmp(d, "RIFF", 4) == 0) {
                ok = g_file_set_contents(outfile, d, (gssize)n, NULL);
            } else {
                JsonParser *p = json_parser_new();
                if (json_parser_load_from_data(p, d, (gssize)n, NULL)) {
                    JsonNode *root = json_parser_get_root(p);
                    if (root && JSON_NODE_HOLDS_OBJECT(root)) {
                        JsonObject *o = json_node_get_object(root);
                        const char *keys[] = { "audio", "b64_json", NULL };
                        for (int k = 0; keys[k] && !ok; k++) {
                            if (!json_object_has_member(o, keys[k]))
                                continue;
                            gsize len = 0;
                            guchar *raw = g_base64_decode(
                                json_object_get_string_member(o, keys[k]), &len);
                            if (raw && len > 44)
                                ok = g_file_set_contents(outfile,
                                                         (const char *)raw,
                                                         (gssize)len, NULL);
                            g_free(raw);
                        }
                    }
                }
                g_object_unref(p);
                if (!ok && err_out)
                    *err_out = g_strdup("o MiniMax não devolveu áudio nem base64");
            }
        } else if (err_out) {
            *err_out = g_strndup(d, MIN(n, (gsize)300));
        }
        g_bytes_unref(resp);
    } else if (err_out) {
        *err_out = g_strdup(gerr ? gerr->message : "sem resposta do MiniMax");
    }
    if (gerr)
        g_error_free(gerr);
    g_object_unref(msg);
    g_object_unref(sess);
    return ok;
}

/* sobe o audiocpp_server se a 8081 estiver vazia (modelo carrega no 1º pedido;
 * são ~7 GB residentes e minutos por música, tudo no CPU) */
static void ensure_mm_engine(Studio *s)
{
    if (mm_up())
        return;
    const char *bin = (s && s->mm_bin) ? s->mm_bin : MM_BIN_DEFAULT;
    const char *cfg = (s && s->mm_cfg) ? s->mm_cfg : MM_CFG_DEFAULT;
    const char *lib = (s && s->mm_lib) ? s->mm_lib : MM_LIB_DEFAULT;
    char portarg[16];
    snprintf(portarg, sizeof portarg, "%d", g_mm_port);
    char *argv[] = {
        (char *)bin, "--config", (char *)cfg,
        "--host", "127.0.0.1", "--port", portarg, NULL
    };
    gchar **env = g_get_environ();
    if (lib && *lib)
        env = g_environ_setenv(env, "LD_LIBRARY_PATH", lib, TRUE);
    GError *err = NULL;
    if (!g_spawn_async(NULL, argv, env, G_SPAWN_DO_NOT_REAP_CHILD, NULL, NULL,
                       NULL, &err)) {
        if (err)
            g_error_free(err);
        g_strfreev(env);
        return;
    }
    g_strfreev(env);
    for (int i = 0; i < 240; i++) {
        if (mm_up())
            return;
        g_usleep(250000);
    }
}

static gboolean engine_up(void)
{
    int st = 0;
    char *r = http_call("GET", "/health", NULL, &st);
    g_free(r);
    return st == 200;
}

/* pastilha de estado do header, reavaliada a cada 5 s */
static void set_status(Studio *s)
{
    if (!s->status_chip)
        return;
    gboolean mm = s->engine_dd &&
                  gtk_drop_down_get_selected(GTK_DROP_DOWN(s->engine_dd)) == 1;
    gboolean ok = mm ? mm_up() : engine_up();
    char buf[64];
    snprintf(buf, sizeof buf, "● %s %s", mm ? "MiniMax" : "ACE-Step",
             ok ? "online" : "fora do ar");
    gtk_label_set_text(GTK_LABEL(s->status_chip), buf);
    gtk_widget_remove_css_class(s->status_chip, ok ? "status-off" : "status-ok");
    gtk_widget_add_css_class(s->status_chip, ok ? "status-ok" : "status-off");
}

static gboolean status_tick(gpointer data)
{
    set_status(data);
    return G_SOURCE_CONTINUE;
}

/* sobe o ace-server se a porta estiver vazia (os modelos carregam no 1º job) */
static void ensure_engine(Studio *s)
{
    if (engine_up())
        return;
    const char *bin = s->ace_bin ? s->ace_bin : ACE_BIN_DEFAULT;
    char portarg[16];
    snprintf(portarg, sizeof portarg, "%d", g_port);
    char *argv[] = {
        (char *)bin, "--models", (char *)ACE_MODELS,
        "--host", "127.0.0.1", "--port", portarg, NULL
    };
    GError *err = NULL;
    if (!g_spawn_async(NULL, argv, NULL, G_SPAWN_DO_NOT_REAP_CHILD, NULL, NULL,
                       NULL, &err)) {
        if (err)
            g_error_free(err);
        return;
    }
    for (int i = 0; i < 120; i++) {
        if (engine_up())
            return;
        g_usleep(250000);
    }
}

/* ------------------------------------------------------------------ */
/* Catálogo de plugins do engine -> dropdowns                          */
/* ------------------------------------------------------------------ */
static void fill_dd(GtkWidget *dd, const char *json, const char *list_key,
                    const char *first_label)
{
    GtkStringList *sl = gtk_string_list_new(NULL);
    if (first_label)
        gtk_string_list_append(sl, first_label);
    JsonParser *p = json_parser_new();
    if (json && json_parser_load_from_data(p, json, -1, NULL)) {
        JsonObject *o = json_node_get_object(json_parser_get_root(p));
        if (json_object_has_member(o, list_key)) {
            JsonArray *arr = json_object_get_array_member(o, list_key);
            for (guint i = 0; i < json_array_get_length(arr); i++) {
                JsonObject *it = json_array_get_object_element(arr, i);
                const char *name = json_object_has_member(it, "name")
                                   ? json_object_get_string_member(it, "name") : NULL;
                const char *disp = json_object_has_member(it, "display")
                                   ? json_object_get_string_member(it, "display") : NULL;
                if (name)
                    /* o valor enviado é o id; o rótulo mostra o nome bonito */
                    gtk_string_list_append(sl, disp ? disp : name);
            }
        }
    }
    g_object_unref(p);
    gtk_drop_down_set_model(GTK_DROP_DOWN(dd), G_LIST_MODEL(sl));
    g_object_unref(sl);
}

/* id correspondente ao item selecionado de um dropdown alimentado por fill_dd */
static char *dd_id(GtkWidget *dd, const char *json, const char *list_key,
                   const char *first_id)
{
    guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(dd));
    if (first_id && sel == 0)
        return g_strdup(first_id);
    JsonParser *p = json_parser_new();
    char *out = NULL;
    if (json && json_parser_load_from_data(p, json, -1, NULL)) {
        JsonObject *o = json_node_get_object(json_parser_get_root(p));
        if (json_object_has_member(o, list_key)) {
            JsonArray *arr = json_object_get_array_member(o, list_key);
            guint idx = first_id ? sel - 1 : sel;
            if (idx < json_array_get_length(arr)) {
                JsonObject *it = json_array_get_object_element(arr, idx);
                if (json_object_has_member(it, "name"))
                    out = g_strdup(json_object_get_string_member(it, "name"));
            }
        }
    }
    g_object_unref(p);
    return out;
}

/* ------------------------------------------------------------------ */
/* Player (GStreamer playbin)                                          */
/* ------------------------------------------------------------------ */
static gboolean on_tick(gpointer data)
{
    Studio *s = data;
    if (!s->playbin)
        return G_SOURCE_CONTINUE;
    gint64 pos = 0, dur = 0;
    if (gst_element_query_position(s->playbin, GST_FORMAT_TIME, &pos) &&
        gst_element_query_duration(s->playbin, GST_FORMAT_TIME, &dur) && dur > 0) {
        if (!s->seeking)
            gtk_range_set_value(GTK_RANGE(s->seek), (double)pos / (double)dur);
        char buf[64];
        snprintf(buf, sizeof buf, "%d:%02d / %d:%02d",
                 (int)(pos / 60000000000LL), (int)((pos / 1000000000LL) % 60),
                 (int)(dur / 60000000000LL), (int)((dur / 1000000000LL) % 60));
        gtk_label_set_text(GTK_LABEL(s->time_lbl), buf);
    }
    return G_SOURCE_CONTINUE;
}

static void play_file(Studio *s, const char *path)
{
    if (!s->playbin) {
        s->playbin = gst_element_factory_make("playbin", "player");
        s->tick_id = g_timeout_add(250, on_tick, s);
    }
    char *uri = g_filename_to_uri(path, NULL, NULL);
    if (!uri)
        return;
    g_object_set(s->playbin, "uri", uri, NULL);
    gst_element_set_state(s->playbin, GST_STATE_PLAYING);
    gtk_button_set_icon_name(GTK_BUTTON(s->play_btn), "media-playback-pause-symbolic");
    g_free(uri);
}

static void on_play_clicked(GtkButton *b, gpointer data)
{
    Studio *s = data;
    if (!s->playbin || !s->last_wav) {
        if (s->last_wav)
            play_file(s, s->last_wav);
        return;
    }
    GstState st = GST_STATE_VOID_PENDING;
    gst_element_get_state(s->playbin, &st, NULL, 0);
    if (st == GST_STATE_PLAYING) {
        gst_element_set_state(s->playbin, GST_STATE_PAUSED);
        gtk_button_set_icon_name(b, "media-playback-start-symbolic");
    } else {
        gst_element_set_state(s->playbin, GST_STATE_PLAYING);
        gtk_button_set_icon_name(b, "media-playback-pause-symbolic");
    }
}

static void on_seek_changed(GtkRange *r, gpointer data)
{
    Studio *s = data;
    if (!s->playbin)
        return;
    s->seeking = TRUE;
    gint64 dur = 0;
    if (gst_element_query_duration(s->playbin, GST_FORMAT_TIME, &dur) && dur > 0)
        gst_element_seek_simple(s->playbin, GST_FORMAT_TIME,
                                GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT,
                                (gint64)(gtk_range_get_value(r) * (double)dur));
    s->seeking = FALSE;
}

/* ------------------------------------------------------------------ */
/* Geração: thread de trabalho + volta para a thread GTK               */
/* ------------------------------------------------------------------ */
/* o corpo do /synth é montado na thread GTK e viaja pronto para a thread de
 * rede: assim nenhum widget é tocado fora da thread principal. */
typedef struct {
    Studio *studio;
    int     engine;         /* 0 = ACE-Step, 1 = MiniMax Music 3 */
    char   *body;
    char   *audio_path;     /* != NULL -> o /synth vai como multipart */
    char   *caption;
    char   *wav;
    double  secs;
    char   *err;
} GenJob;

typedef struct {
    Studio *studio;
    char    phase[48];
    int     step;
    int     total;
    double  elapsed;
} ProgUpdate;

static gboolean prog_ui(gpointer data)
{
    ProgUpdate *u = data;
    Studio *s = u->studio;
    char hint[160];
    snprintf(hint, sizeof hint, "%s · %d/%d · %.0f s",
             u->phase, u->step, u->total, u->elapsed);
    gtk_label_set_text(GTK_LABEL(s->gen_hint), hint);
    if (u->total > 0) {
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(s->gen_bar),
                                      (double)u->step / (double)u->total);
    } else {
        gtk_progress_bar_pulse(GTK_PROGRESS_BAR(s->gen_bar));
    }
    g_free(u);
    return G_SOURCE_REMOVE;
}

/* MiniMax: uma requisição síncrona; o wav é o próprio corpo da resposta */
static gpointer gen_thread_mm(GenJob *j)
{
    gint64 t0 = g_get_monotonic_time();
    ensure_mm_engine(j->studio);

    char out[256];
    snprintf(out, sizeof out, "%s/ace-studio-minimax-%lld.wav",
             g_get_tmp_dir(), (long long)(g_get_real_time() / 1000000));
    char *err = NULL;
    int st = 0;
    if (http_post_audio(g_mm_port, "/v1/audio/speech", j->body, out, &err, &st)) {
        j->wav = g_strdup(out);
    } else if (err) {
        j->err = err;
    } else {
        j->err = g_strdup_printf("o MiniMax recusou o pedido (HTTP %d)", st);
    }
    j->secs = (double)(g_get_monotonic_time() - t0) / 1e6;
    return j;
}

static gpointer gen_thread(gpointer data)
{
    GenJob *j = data;
    if (j->engine == 1)
        return gen_thread_mm(j);

    int st = 0;
    gint64 t0 = g_get_monotonic_time();
    char *resp = j->audio_path
                 ? http_call_multipart("/synth", j->body, j->audio_path, &st)
                 : http_call("POST", "/synth", j->body, &st);

    char *id = NULL;
    if (resp) {
        JsonParser *p = json_parser_new();
        if (json_parser_load_from_data(p, resp, -1, NULL)) {
            JsonObject *o = json_node_get_object(json_parser_get_root(p));
            if (json_object_has_member(o, "id"))
                id = g_strdup(json_object_get_string_member(o, "id"));
            else if (json_object_has_member(o, "error"))
                j->err = g_strdup(json_object_get_string_member(o, "error"));
        }
        g_object_unref(p);
    }
    g_free(resp);
    if (!id) {
        if (!j->err)
            j->err = j->audio_path
                     ? g_strdup("nao consegui enviar o audio de referencia")
                     : g_strdup("o engine recusou o pedido");
        return j;
    }

    /* espera o job; o Vulkan leva ~25 s para 8 s de áudio, 2 min é folga */
    for (int i = 0; i < 900; i++) {
        char path[96];
        snprintf(path, sizeof path, "/job?id=%s", id);
        char *js = http_call("GET", path, NULL, &st);
        if (js) {
            JsonParser *p = json_parser_new();
            if (json_parser_load_from_data(p, js, -1, NULL)) {
                JsonObject *o = json_node_get_object(json_parser_get_root(p));
                const char *status = json_object_has_member(o, "status")
                                     ? json_object_get_string_member(o, "status") : "";
                const char *phase = json_object_has_member(o, "phase")
                                    ? json_object_get_string_member(o, "phase") : "";
                int step = json_object_has_member(o, "phase_step")
                           ? (int)json_object_get_int_member(o, "phase_step") : 0;
                int total = json_object_has_member(o, "phase_total")
                            ? (int)json_object_get_int_member(o, "phase_total") : 0;

                if (g_strcmp0(status, "done") == 0) {
                    char rp[128], out[256];
                    snprintf(rp, sizeof rp, "/job?id=%s&result=1", id);
                    snprintf(out, sizeof out, "%s/ace-studio-%s.wav",
                             g_get_tmp_dir(), id);
                    if (http_download(rp, out))
                        j->wav = g_strdup(out);
                    else
                        j->err = g_strdup("nao consegui baixar o wav");
                    j->secs = (double)(g_get_monotonic_time() - t0) / 1e6;
                    g_object_unref(p);
                    g_free(js);
                    g_free(id);
                    return j;
                }
                if (g_strcmp0(status, "error") == 0 ||
                    g_strcmp0(status, "failed") == 0) {
                    const char *e = json_object_has_member(o, "error")
                                    ? json_object_get_string_member(o, "error") : "";
                    j->err = g_strdup(e[0] ? e : "o job falhou no engine");
                    g_object_unref(p);
                    g_free(js);
                    g_free(id);
                    return j;
                }
                ProgUpdate *u = g_new0(ProgUpdate, 1);
                u->studio = j->studio;
                g_strlcpy(u->phase, phase, sizeof u->phase);
                u->step = step;
                u->total = total;
                u->elapsed = (double)(g_get_monotonic_time() - t0) / 1e6;
                g_idle_add(prog_ui, u);
            }
            g_object_unref(p);
            g_free(js);
        }
        g_usleep(500000);
    }
    g_free(id);
    j->err = g_strdup("tempo esgotado esperando o job");
    return j;
}

static gboolean gen_done(gpointer data)
{
    GenJob *j = data;
    Studio *s = j->studio;
    s->busy = FALSE;
    gtk_widget_set_sensitive(s->gen_btn, TRUE);
    gtk_spinner_stop(GTK_SPINNER(s->gen_spinner));
    gtk_widget_set_visible(s->gen_spinner, FALSE);
    gtk_widget_set_visible(s->gen_bar, FALSE);

    if (j->err) {
        gtk_label_set_text(GTK_LABEL(s->gen_hint), j->err);
        adw_toast_overlay_add_toast(
            ADW_TOAST_OVERLAY(g_object_get_data(G_OBJECT(s->win), "toast")),
            adw_toast_new(j->err));
    } else {
        char msg[160];
        snprintf(msg, sizeof msg, "pronto em %.0f s", j->secs);
        gtk_label_set_text(GTK_LABEL(s->gen_hint), msg);
        g_free(s->last_wav);
        s->last_wav = g_strdup(j->wav);
        char *base = g_path_get_basename(j->wav);
        gtk_label_set_text(GTK_LABEL(s->track_lbl), base);
        g_free(base);
        gtk_widget_set_sensitive(s->play_btn, TRUE);
        play_file(s, j->wav);
        refresh_recent(s);
        gtk_widget_grab_focus(s->play_btn);
    }
    g_free(j->body);
    g_free(j->audio_path);
    g_free(j->caption);
    g_free(j->wav);
    g_free(j->err);
    g_free(j);
    return G_SOURCE_REMOVE;
}

/* ponte thread -> GTK: o resultado volta por idle, nunca direto da thread */
static gpointer gen_entry(gpointer data)
{
    GenJob *j = gen_thread(data);
    g_idle_add(gen_done, j);
    return NULL;
}

/* texto completo de um GtkTextView (prompt ou letra) */
static char *text_view_text(GtkWidget *tv)
{
    GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    GtkTextIter a, b;
    gtk_text_buffer_get_bounds(buf, &a, &b);
    return gtk_text_buffer_get_text(buf, &a, &b, FALSE);
}

/* ------------------------------------------------------------------ */
/* Enums fixos do engine (lidos do binário e do /props)                */
/* ------------------------------------------------------------------ */
static const char *const TASK_IDS[] = {
    "text2music", "cover", "cover-nofsq", "repaint", "lego", "extract"
};
static const char *const TASK_LABELS[] = {
    "Texto -> música", "Cover (ruído sem fsq)", "Cover sem FSQ", "Repintar trecho",
    "Lego (uma faixa)", "Extrair faixa"
};
/* as 12 faixas de stem que o engine reconhece (STEM_TRACK_NAMES) */
static const char *const TRACK_IDS[] = {
    "", "vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard",
    "percussion", "strings", "synth", "fx", "brass", "woodwinds"
};
static const char *const FMT_IDS[] = { "mp3", "wav16", "wav24", "wav32" };
static const char *const DCW_MODES[] = { "low", "high" };
static const char *const TS_IDS[] = { "", "2", "3", "4", "6" };

static const char *const ENGINE_IDS[] = { "ace", "minimax" };
static const char *const ENGINE_LABELS[] = {
    "ACE-Step 1.5 · Vulkan", "MiniMax Music 3 · CPU"
};

static const char *dd_pick(GtkWidget *dd, const char *const *ids, guint n)
{
    guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(dd));
    return (sel < n) ? ids[sel] : "";
}

static GtkWidget *dd_from_ids(const char *const *ids, const char *const *labels,
                              guint n, guint selected)
{
    GtkStringList *sl = gtk_string_list_new(NULL);
    for (guint i = 0; i < n; i++)
        gtk_string_list_append(sl, labels ? labels[i] : (ids[i][0] ? ids[i] : "—"));
    /* gtk_drop_down_new() toma posse do modelo (transfer full): NÃO soltar
     * a referência aqui, senão o dropdown fica com um modelo pendurado. */
    GtkWidget *dd = gtk_drop_down_new(G_LIST_MODEL(sl), NULL);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(dd), selected);
    return dd;
}

/* dropdown vazio de partida, até o /plugins preencher de verdade */
static GtkWidget *dd_empty(void)
{
    GtkStringList *sl = gtk_string_list_new(NULL);
    return gtk_drop_down_new(G_LIST_MODEL(sl), NULL);
}

/* ------------------------------------------------------------------ */
/* Corpo do /synth: só entra o que é significativo, o resto fica no    */
/* default do engine (76 chaves em /props -> default)                  */
/* ------------------------------------------------------------------ */
static void j_str(JsonBuilder *b, const char *k, const char *v)
{
    if (!v || !*v)
        return;
    json_builder_set_member_name(b, k);
    json_builder_add_string_value(b, v);
}

static void j_dbl(JsonBuilder *b, const char *k, double v)
{
    json_builder_set_member_name(b, k);
    json_builder_add_double_value(b, v);
}

static void j_int(JsonBuilder *b, const char *k, int v)
{
    json_builder_set_member_name(b, k);
    json_builder_add_int_value(b, v);
}

static void j_bool(JsonBuilder *b, const char *k, gboolean v)
{
    json_builder_set_member_name(b, k);
    json_builder_add_boolean_value(b, v);
}

static double spin(GtkWidget *row)
{
    return adw_spin_row_get_value(ADW_SPIN_ROW(row));
}

static const char *entry(GtkWidget *row)
{
    return gtk_editable_get_text(GTK_EDITABLE(row));
}

static char *build_body(Studio *s)
{
    JsonBuilder *b = json_builder_new();
    json_builder_begin_object(b);

    /* faixa */
    char *cap = text_view_text(s->prompt);
    j_str(b, "caption", cap);
    g_free(cap);
    char *lyr = text_view_text(s->lyrics);
    j_str(b, "lyrics", lyr);
    g_free(lyr);
    j_str(b, "negative_prompt", entry(s->neg_prompt));
    j_dbl(b, "duration", spin(s->dur_row));
    int bpm = (int)spin(s->bpm_row);
    if (bpm > 0)
        j_int(b, "bpm", bpm);
    j_str(b, "keyscale", entry(s->key_row));
    j_str(b, "timesignature", dd_pick(s->ts_dd, TS_IDS, G_N_ELEMENTS(TS_IDS)));
    j_str(b, "vocal_language", entry(s->lang_row));

    /* tarefa */
    j_str(b, "task_type", dd_pick(s->task_dd, TASK_IDS, G_N_ELEMENTS(TASK_IDS)));
    j_str(b, "track", dd_pick(s->track_dd, TRACK_IDS, G_N_ELEMENTS(TRACK_IDS)));
    j_dbl(b, "repainting_start", spin(s->rep_start_row));
    double rep_end = spin(s->rep_end_row);
    if (rep_end > 0)
        j_dbl(b, "repainting_end", rep_end);
    j_dbl(b, "audio_cover_strength", spin(s->cover_row));

    /* amostragem */
    j_int(b, "inference_steps", (int)spin(s->steps_row));
    j_dbl(b, "guidance_scale", spin(s->guidance_row));
    j_dbl(b, "shift", spin(s->shift_row));
    char *sol = dd_id(s->solver_dd, s->plugins_json, "solvers", "euler");
    j_str(b, "solver", sol);
    g_free(sol);
    char *sch = dd_id(s->sched_dd, s->plugins_json, "schedulers", "");
    j_str(b, "scheduler", sch);
    g_free(sch);
    char *gui_ = dd_id(s->guide_dd, s->plugins_json, "guidance", "apg");
    j_str(b, "guidance_mode", gui_);
    g_free(gui_);
    j_int(b, "stork_substeps", (int)spin(s->stork_row));
    j_str(b, "custom_timesteps", entry(s->custom_ts_row));
    j_dbl(b, "cfg_interval_start", spin(s->cfg_a_row));
    j_dbl(b, "cfg_interval_end", spin(s->cfg_b_row));
    j_int(b, "seed", (int)spin(s->seed_row));

    /* LM */
    j_dbl(b, "lm_temperature", spin(s->temp_row));
    j_dbl(b, "lm_cfg_scale", spin(s->lm_cfg_row));
    j_dbl(b, "lm_top_p", spin(s->lm_topp_row));
    j_int(b, "lm_top_k", (int)spin(s->lm_topk_row));
    j_dbl(b, "lm_rep_penalty", spin(s->lm_rep_row));
    j_dbl(b, "lm_min_p", spin(s->lm_minp_row));

    /* pós-processamento */
    j_dbl(b, "dcw_scaler", spin(s->dcw_row));
    j_str(b, "dcw_mode", dd_pick(s->dcw_dd, DCW_MODES, G_N_ELEMENTS(DCW_MODES)));
    j_dbl(b, "latent_shift", spin(s->lshift_row));
    j_dbl(b, "latent_rescale", spin(s->lrescale_row));
    j_dbl(b, "lss_strength", spin(s->lss_row));
    char *pp = dd_id(s->pp_dd, s->plugins_json, "postprocess", "");
    j_str(b, "postprocess_plugin", pp);
    g_free(pp);
    j_bool(b, "pp_vae_reencode", adw_switch_row_get_active(ADW_SWITCH_ROW(s->ppvae_row)));
    j_bool(b, "get_lrc", adw_switch_row_get_active(ADW_SWITCH_ROW(s->lrc_row)));
    j_dbl(b, "peak_clip", spin(s->clip_row));
    j_str(b, "output_format", dd_pick(s->fmt_dd, FMT_IDS, G_N_ELEMENTS(FMT_IDS)));

    json_builder_end_object(b);
    JsonNode *root = json_builder_get_root(b);
    JsonGenerator *g = json_generator_new();
    json_generator_set_root(g, root);
    char *out = json_generator_to_data(g, NULL);
    json_node_free(root);
    g_object_unref(g);
    g_object_unref(b);
    return out;
}

/*
 * Corpo do /v1/audio/speech do MiniMax: `input` é o estilo, `lyrics` a letra
 * (obrigatória no modelo), e o resto são os poucos campos do contrato que o
 * painel já tem em mãos. Duração é orçamento de quadros do AR, não corte exato.
 */
static char *build_mm_body(Studio *s)
{
    JsonBuilder *b = json_builder_new();
    json_builder_begin_object(b);

    char *cap = text_view_text(s->prompt);
    j_str(b, "input", cap);                    /* estilo */
    g_free(cap);
    j_str(b, "model", (s->mm_model && *s->mm_model) ? s->mm_model
                                                   : MM_MODEL_DEFAULT);
    j_str(b, "response_format", "wav");
    int seed = (int)spin(s->seed_row);
    if (seed < 0)                               /* -1 = aleatória de verdade */
        seed = (int)(g_get_real_time() & 0x7fffffff);
    j_int(b, "seed", seed);

    /* os campos do modelo vão aninhados em `options` — é como a UI do próprio
     * audiocpp monta o pedido: {model, input, seed, response_format, options} */
    json_builder_set_member_name(b, "options");
    json_builder_begin_object(b);
    char *lyr = text_view_text(s->lyrics);
    j_str(b, "lyrics", lyr);
    g_free(lyr);
    j_dbl(b, "duration_sec", spin(s->dur_row));
    j_int(b, "num_inference_steps", (int)spin(s->steps_row));
    j_dbl(b, "guidance_scale", spin(s->guidance_row));
    j_dbl(b, "ar_guidance_scale", 1.5);
    j_int(b, "top_k", 50);
    json_builder_end_object(b);

    json_builder_end_object(b);
    JsonNode *root = json_builder_get_root(b);
    JsonGenerator *g = json_generator_new();
    json_generator_set_root(g, root);
    char *out = json_generator_to_data(g, NULL);
    json_node_free(root);
    g_object_unref(g);
    g_object_unref(b);
    return out;
}

static void on_engine_changed(GObject *o, GParamSpec *ps, gpointer data)
{
    Studio *s = data;
    (void)o;
    (void)ps;
    int eng = s->engine_dd
              ? (int)gtk_drop_down_get_selected(GTK_DROP_DOWN(s->engine_dd)) : 0;
    if (s->win_title)
        adw_window_title_set_subtitle(ADW_WINDOW_TITLE(s->win_title),
            eng == 1 ? "MiniMax Music 3 · CPU (audiocpp :8081)"
                     : "ACE-Step 1.5 turbo · Vulkan");
    if (s->gen_btn)
        gtk_button_set_label(GTK_BUTTON(s->gen_btn),
                             eng == 1 ? "Gerar com MiniMax" : "Gerar música");
    set_status(s);
}

static void on_generate(GtkButton *b, gpointer data)
{
    Studio *s = data;
    (void)b;
    if (s->busy)
        return;
    char *cap = text_view_text(s->prompt);
    if (!cap || !*cap) {
        g_free(cap);
        adw_toast_overlay_add_toast(
            ADW_TOAST_OVERLAY(g_object_get_data(G_OBJECT(s->win), "toast")),
            adw_toast_new("escreve um estilo primeiro"));
        return;
    }
    int eng = s->engine_dd
              ? (int)gtk_drop_down_get_selected(GTK_DROP_DOWN(s->engine_dd)) : 0;

    if (eng == 1) {
        char *lyr = text_view_text(s->lyrics);
        gboolean has = lyr && *lyr;
        g_free(lyr);
        if (!has) {
            adw_toast_overlay_add_toast(
                ADW_TOAST_OVERLAY(g_object_get_data(G_OBJECT(s->win), "toast")),
                adw_toast_new("MiniMax Music 3 precisa de letra"));
            g_free(cap);
            return;
        }
    }

    /* lego / extract / cover / repaint sem base = job failed no engine */
    if (eng == 0 &&
        g_strcmp0(dd_pick(s->task_dd, TASK_IDS, G_N_ELEMENTS(TASK_IDS)),
                  "text2music") != 0 && !s->ref_path) {
        adw_toast_overlay_add_toast(
            ADW_TOAST_OVERLAY(g_object_get_data(G_OBJECT(s->win), "toast")),
            adw_toast_new("escolhe um áudio de referência para essa tarefa"));
        g_free(cap);
        return;
    }

    GenJob *j = g_new0(GenJob, 1);
    j->studio = s;
    j->engine = eng;
    j->caption = g_strdup(cap);
    g_free(cap);
    j->body = eng ? build_mm_body(s) : build_body(s);
    j->audio_path = (eng == 0 && s->ref_path) ? g_strdup(s->ref_path) : NULL;

    s->busy = TRUE;
    gtk_widget_set_sensitive(s->gen_btn, FALSE);
    gtk_widget_set_visible(s->gen_spinner, TRUE);
    gtk_spinner_start(GTK_SPINNER(s->gen_spinner));
    gtk_widget_set_visible(s->gen_bar, TRUE);
    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(s->gen_bar), 0.0);
    gtk_label_set_text(GTK_LABEL(s->gen_hint),
                       eng ? "carregando o MiniMax (~7 GB, minutos)…"
                           : "enfileirando no engine…");
    g_thread_unref(g_thread_new("gen", gen_entry, j));
}

/* ------------------------------------------------------------------ */
/* Abas: jobs e modelos (leitura sob demanda)                          */
/* ------------------------------------------------------------------ */
static void refresh_jobs(Studio *s)
{
    clear_list(s->jobs_list);
    int st = 0;
    char *txt = http_call("GET", "/jobs", NULL, &st);
    if (!txt) {
        gtk_list_box_append(GTK_LIST_BOX(s->jobs_list),
                            gtk_label_new("engine fora do ar"));
        return;
    }
    JsonParser *p = json_parser_new();
    if (json_parser_load_from_data(p, txt, -1, NULL)) {
        JsonNode *root = json_parser_get_root(p);
        JsonArray *arr = NULL;
        if (root && JSON_NODE_HOLDS_ARRAY(root))
            arr = json_node_get_array(root);
        else if (root && JSON_NODE_HOLDS_OBJECT(root)) {
            JsonObject *o = json_node_get_object(root);
            if (json_object_has_member(o, "jobs"))
                arr = json_object_get_array_member(o, "jobs");
        }
        guint n = arr ? json_array_get_length(arr) : 0;
        if (n == 0)
            gtk_list_box_append(GTK_LIST_BOX(s->jobs_list),
                                gtk_label_new("nenhum job nesta sessão"));
        for (guint k = 0; arr && k < n; k++) {
            JsonObject *jb = json_array_get_object_element(arr, k);
            const char *id = json_object_has_member(jb, "id")
                             ? json_object_get_string_member(jb, "id") : "?";
            const char *status = json_object_has_member(jb, "status")
                                 ? json_object_get_string_member(jb, "status") : "?";
            GtkWidget *row = adw_action_row_new();
            adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), id);
            GtkWidget *tag = gtk_label_new(status);
            gtk_widget_add_css_class(tag, "dim-label");
            adw_action_row_add_suffix(ADW_ACTION_ROW(row), tag);
            gtk_list_box_append(GTK_LIST_BOX(s->jobs_list), row);
        }
    }
    g_object_unref(p);
    g_free(txt);
}

static void refresh_models(Studio *s)
{
    clear_list(s->models_list);
    int st = 0;
    char *txt = http_call("GET", "/props", NULL, &st);
    if (!txt) {
        gtk_list_box_append(GTK_LIST_BOX(s->models_list),
                            gtk_label_new("engine fora do ar"));
        return;
    }
    JsonParser *p = json_parser_new();
    if (json_parser_load_from_data(p, txt, -1, NULL)) {
        JsonObject *o = json_node_get_object(json_parser_get_root(p));
        if (json_object_has_member(o, "models")) {
            JsonObject *m = json_object_get_object_member(o, "models");
            const char *keys[] = { "lm", "dit", "vae", "embedding", NULL };
            for (int i = 0; keys[i]; i++) {
                GString *val = g_string_new("");
                if (json_object_has_member(m, keys[i])) {
                    JsonArray *a = json_object_get_array_member(m, keys[i]);
                    for (guint k = 0; k < json_array_get_length(a); k++) {
                        if (k)
                            g_string_append(val, ", ");
                        g_string_append(val, json_array_get_string_element(a, k));
                    }
                }
                GtkWidget *row = adw_action_row_new();
                adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), keys[i]);
                adw_action_row_set_subtitle(ADW_ACTION_ROW(row), val->str);
                gtk_list_box_append(GTK_LIST_BOX(s->models_list), row);
                g_string_free(val, TRUE);
            }
        }
    }
    g_object_unref(p);
    g_free(txt);
}

static void on_page_changed(AdwViewStack *stack, GParamSpec *ps, gpointer data)
{
    Studio *s = data;
    (void)ps;
    const char *name = adw_view_stack_get_visible_child_name(stack);
    if (g_strcmp0(name, "jobs") == 0)
        refresh_jobs(s);
    else if (g_strcmp0(name, "models") == 0)
        refresh_models(s);
}

/* ------------------------------------------------------------------ */
/* CSS                                                                 */
/* ------------------------------------------------------------------ */
static void load_css(void)
{
    const char *css =
        "window { background: #0d1015; }\n"
        "headerbar { background: #0d1015; border-bottom: 1px solid #1b212b;\n"
        "  box-shadow: none; }\n"
        ".card { background: #141922; border: 1px solid #1f2733;\n"
        "  border-radius: 14px; padding: 16px; }\n"
        ".card-title { font-size: 1.05em; font-weight: 700; color: #eaf1f8; }\n"
        ".dim { color: #8b97a6; }\n"
        ".rail { background: #0a0d12; border-right: 1px solid #1b212b;\n"
        "  padding: 12px 6px; }\n"
        ".logo-mark { background: #35e3a4; color: #06130e; border-radius: 10px;\n"
        "  font-weight: 900; padding: 3px 11px; margin-bottom: 10px; }\n"
        ".rail-btn { background: transparent; border: none; box-shadow: none;\n"
        "  border-radius: 12px; padding: 8px 2px; }\n"
        ".rail-btn:hover { background: #151c26; }\n"
        ".rail-btn:checked { background: #12291f; }\n"
        ".rail-btn:checked image { color: #35e3a4; }\n"
        ".rail-btn:checked .rail-label { color: #35e3a4; }\n"
        ".rail-label { font-size: 0.68em; color: #8b97a6; }\n"
        ".inspector { background: #0f141b; border-left: 1px solid #1b212b;\n"
        "  padding: 14px; }\n"
        ".prompt-box, .lyrics-box { background: #0e131a;\n"
        "  border: 1px solid #1f2733; border-radius: 10px; }\n"
        ".prompt-box text, .lyrics-box text { background: transparent;\n"
        "  color: #dfe8f1; }\n"
        ".chip { background: #161d27; border: 1px solid #232c39;\n"
        "  border-radius: 999px; padding: 3px 12px; box-shadow: none;\n"
        "  font-size: 0.86em; color: #c3ced9; }\n"
        ".chip:hover { background: #1d2734; border-color: #2e3b4c; }\n"
        ".dropzone { background: #0e131a; border: 1px dashed #2a3444;\n"
        "  border-radius: 12px; padding: 14px; }\n"
        ".dropzone:hover { border-color: #35e3a4; }\n"
        ".dropzone-icon { color: #35e3a4; }\n"
        ".drop-title { font-weight: 700; color: #dfe8f1; }\n"
        ".gen-btn { background: #35e3a4; color: #04140e; border: none;\n"
        "  box-shadow: none; border-radius: 12px; padding: 12px 18px;\n"
        "  font-weight: 800; }\n"
        ".gen-btn:hover { background: #4bf0b4; }\n"
        ".gen-btn:disabled { background: #1b3a30; color: #6f9084; }\n"
        ".player-bar { background: #10161e; padding: 8px 14px; }\n"
        ".play-btn { min-width: 44px; min-height: 44px; border-radius: 999px;\n"
        "  background: #35e3a4; color: #04140e; border: none; box-shadow: none; }\n"
        ".play-btn:hover { background: #4bf0b4; }\n"
        ".track-title { font-weight: 700; }\n"
        ".timecode { font-feature-settings: \"tnum\"; color: #8b97a6;\n"
        "  font-size: 0.9em; }\n"
        "scale.seek { min-height: 22px; }\n"
        "scale.seek trough { background: #1f2733; min-height: 5px;\n"
        "  border-radius: 99px; }\n"
        "scale.seek highlight { background: #35e3a4; border-radius: 99px; }\n"
        "scale.seek slider { background: #eaf1f8; }\n"
        "progressbar.gen trough { background: #1f2733; min-height: 8px;\n"
        "  border-radius: 99px; }\n"
        "progressbar.gen progress { background: #35e3a4; }\n"
        ".status-chip { padding: 2px 10px; border-radius: 999px;\n"
        "  background: #141a23; font-size: 0.85em; font-weight: 600; }\n"
        ".status-ok { color: #35e3a4; }\n"
        ".status-off { color: #ff6b6b; }\n";
    GtkCssProvider *p = gtk_css_provider_new();
    gtk_css_provider_load_from_string(p, css);
    gtk_style_context_add_provider_for_display(
        gdk_display_get_default(), GTK_STYLE_PROVIDER(p),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(p);
}

/* ------------------------------------------------------------------ */
/* Montagem da janela                                                  */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* Áudio de referência (dropzone + diálogo)                            */
/* ------------------------------------------------------------------ */
static void apply_ref(Studio *s, char *path)
{
    g_free(s->ref_path);
    s->ref_path = path;
    if (s->ref_sub) {
        char *base = g_path_get_basename(path);
        gtk_label_set_text(GTK_LABEL(s->ref_sub), base);
        g_free(base);
    }
    adw_toast_overlay_add_toast(
        ADW_TOAST_OVERLAY(g_object_get_data(G_OBJECT(s->win), "toast")),
        adw_toast_new("áudio de referência carregado"));
}

static void on_ref_picked(GObject *src, GAsyncResult *res, gpointer data)
{
    Studio *s = data;
    GError *err = NULL;
    GFile *f = gtk_file_dialog_open_finish(GTK_FILE_DIALOG(src), res, &err);
    if (!f) {
        if (err)
            g_error_free(err);
        return;
    }
    char *path = g_file_get_path(f);
    g_object_unref(f);
    if (path)
        apply_ref(s, path);
}

static void on_pick_ref(GtkButton *b, gpointer data)
{
    Studio *s = data;
    (void)b;
    GtkFileDialog *d = gtk_file_dialog_new();
    gtk_file_dialog_set_title(d, "Áudio de referência (wav, mp3, flac)");
    GtkFileFilter *ff = gtk_file_filter_new();
    gtk_file_filter_set_name(ff, "Áudio");
    gtk_file_filter_add_mime_type(ff, "audio/*");
    gtk_file_dialog_set_default_filter(d, ff);
    gtk_file_dialog_open(d, GTK_WINDOW(s->win), NULL, on_ref_picked, s);
    g_object_unref(ff);
    g_object_unref(d);
}

static void on_dropzone_click(GtkGestureClick *g, int n_press, double x, double y,
                              gpointer data)
{
    (void)g;
    (void)n_press;
    (void)x;
    (void)y;
    on_pick_ref(NULL, data);
}

static gboolean on_drop_file(GtkDropTarget *t, const GValue *value,
                             double x, double y, gpointer data)
{
    (void)t;
    (void)x;
    (void)y;
    if (!G_VALUE_HOLDS(value, G_TYPE_FILE))
        return FALSE;
    GFile *f = g_value_get_object(value);
    char *p = f ? g_file_get_path(f) : NULL;
    if (!p)
        return FALSE;
    apply_ref(data, p);
    return TRUE;
}

static GtkWidget *build_dropzone(Studio *s)
{
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    gtk_widget_add_css_class(box, "dropzone");
    gtk_widget_set_valign(box, GTK_ALIGN_FILL);
    gtk_widget_set_vexpand(box, TRUE);

    GtkWidget *ic = gtk_image_new_from_icon_name("audio-x-generic-symbolic");
    gtk_image_set_pixel_size(GTK_IMAGE(ic), 28);
    gtk_widget_add_css_class(ic, "dropzone-icon");
    gtk_widget_set_halign(ic, GTK_ALIGN_CENTER);

    GtkWidget *l1 = gtk_label_new("Arraste um áudio aqui");
    gtk_widget_add_css_class(l1, "drop-title");
    gtk_widget_set_halign(l1, GTK_ALIGN_CENTER);
    gtk_label_set_wrap(GTK_LABEL(l1), TRUE);
    gtk_label_set_justify(GTK_LABEL(l1), GTK_JUSTIFY_CENTER);
    gtk_label_set_max_width_chars(GTK_LABEL(l1), 16);

    s->ref_sub = gtk_label_new("ou clique para escolher");
    gtk_widget_add_css_class(s->ref_sub, "dim");
    gtk_label_set_wrap(GTK_LABEL(s->ref_sub), TRUE);
    gtk_label_set_justify(GTK_LABEL(s->ref_sub), GTK_JUSTIFY_CENTER);
    gtk_widget_set_halign(s->ref_sub, GTK_ALIGN_CENTER);

    gtk_box_append(GTK_BOX(box), ic);
    gtk_box_append(GTK_BOX(box), l1);
    gtk_box_append(GTK_BOX(box), s->ref_sub);

    GtkGesture *g = gtk_gesture_click_new();
    g_signal_connect(g, "released", G_CALLBACK(on_dropzone_click), s);
    gtk_widget_add_controller(box, GTK_EVENT_CONTROLLER(g));

    GtkDropTarget *dt = gtk_drop_target_new(G_TYPE_FILE, GDK_ACTION_COPY);
    g_signal_connect(dt, "drop", G_CALLBACK(on_drop_file), s);
    gtk_widget_add_controller(box, GTK_EVENT_CONTROLLER(dt));
    return box;
}

/* ------------------------------------------------------------------ */
/* Peças visuais: cartão, chips, rail, lista                           */
/* ------------------------------------------------------------------ */
static void clear_list(GtkWidget *list)
{
    GtkWidget *child = gtk_widget_get_first_child(list);
    while (child) {
        GtkWidget *next = gtk_widget_get_next_sibling(child);
        gtk_list_box_remove(GTK_LIST_BOX(list), child);
        child = next;
    }
}

static GtkWidget *make_card(const char *title, GtkWidget **head_out)
{
    GtkWidget *card = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_add_css_class(card, "card");
    if (title) {
        GtkWidget *head = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
        GtkWidget *t = gtk_label_new(title);
        gtk_widget_add_css_class(t, "card-title");
        gtk_widget_set_halign(t, GTK_ALIGN_START);
        gtk_widget_set_hexpand(t, TRUE);
        gtk_box_append(GTK_BOX(head), t);
        gtk_box_append(GTK_BOX(card), head);
        if (head_out)
            *head_out = head;
    }
    return card;
}

static void on_prompt_changed(GtkTextBuffer *buf, gpointer data)
{
    char txt[48];
    snprintf(txt, sizeof txt, "%d caracteres",
             gtk_text_buffer_get_char_count(buf));
    gtk_label_set_text(GTK_LABEL(data), txt);
}

/* chip = atalho de estilo: anexa a palavra ao prompt se ainda não estiver lá */
static void on_chip(GtkButton *b, gpointer data)
{
    Studio *s = data;
    const char *tag = g_object_get_data(G_OBJECT(b), "tag");
    if (!tag || !s->prompt)
        return;
    char *cur = text_view_text(s->prompt);
    char *low = g_ascii_strdown(cur, -1);
    char *lowtag = g_ascii_strdown(tag, -1);
    if (!strstr(low, lowtag)) {
        GtkTextBuffer *buf = gtk_text_view_get_buffer(GTK_TEXT_VIEW(s->prompt));
        GtkTextIter end;
        gtk_text_buffer_get_end_iter(buf, &end);
        char *ins = cur[0] ? g_strdup_printf(", %s", tag) : g_strdup(tag);
        gtk_text_buffer_insert(buf, &end, ins, -1);
        g_free(ins);
    }
    g_free(low);
    g_free(lowtag);
    g_free(cur);
}

static GtkWidget *make_chip_row(Studio *s, const char *const *tags)
{
    /* FlowBox: os chips quebram linha em vez de forçar largura mínima */
    GtkWidget *fb = gtk_flow_box_new();
    gtk_flow_box_set_selection_mode(GTK_FLOW_BOX(fb), GTK_SELECTION_NONE);
    gtk_flow_box_set_column_spacing(GTK_FLOW_BOX(fb), 6);
    gtk_flow_box_set_row_spacing(GTK_FLOW_BOX(fb), 6);
    gtk_flow_box_set_max_children_per_line(GTK_FLOW_BOX(fb), 10);
    gtk_widget_set_hexpand(fb, TRUE);
    gtk_widget_set_valign(fb, GTK_ALIGN_CENTER);
    for (int i = 0; tags[i]; i++) {
        GtkWidget *b = gtk_button_new_with_label(tags[i]);
        gtk_widget_add_css_class(b, "chip");
        gtk_widget_set_halign(b, GTK_ALIGN_START);
        gtk_widget_set_valign(b, GTK_ALIGN_CENTER);
        g_object_set_data_full(G_OBJECT(b), "tag", g_strdup(tags[i]), g_free);
        g_signal_connect(b, "clicked", G_CALLBACK(on_chip), s);
        gtk_flow_box_append(GTK_FLOW_BOX(fb), b);
    }
    return fb;
}

static void on_rail_toggled(GtkToggleButton *b, gpointer data)
{
    Studio *s = data;
    if (!gtk_toggle_button_get_active(b))
        return;
    const char *page = g_object_get_data(G_OBJECT(b), "page");
    if (page && s->stack)
        adw_view_stack_set_visible_child_name(ADW_VIEW_STACK(s->stack), page);
}

static GtkWidget *rail_item(const char *icon, const char *label,
                            const char *page, Studio *s)
{
    GtkWidget *b = gtk_toggle_button_new();
    gtk_widget_add_css_class(b, "rail-btn");
    gtk_widget_set_tooltip_text(b, label);
    GtkWidget *v = gtk_box_new(GTK_ORIENTATION_VERTICAL, 3);
    gtk_widget_set_valign(v, GTK_ALIGN_CENTER);
    GtkWidget *img = gtk_image_new_from_icon_name(icon);
    gtk_image_set_pixel_size(GTK_IMAGE(img), 19);
    GtkWidget *l = gtk_label_new(label);
    gtk_widget_add_css_class(l, "rail-label");
    gtk_box_append(GTK_BOX(v), img);
    gtk_box_append(GTK_BOX(v), l);
    gtk_button_set_child(GTK_BUTTON(b), v);
    g_object_set_data(G_OBJECT(b), "page", (gpointer)page);
    g_signal_connect(b, "toggled", G_CALLBACK(on_rail_toggled), s);
    return b;
}

static GtkWidget *build_rail(Studio *s)
{
    GtkWidget *rail = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_add_css_class(rail, "rail");
    gtk_widget_set_size_request(rail, 66, -1);

    GtkWidget *logo = gtk_label_new("M");
    gtk_widget_add_css_class(logo, "logo-mark");
    gtk_widget_set_halign(logo, GTK_ALIGN_CENTER);
    gtk_box_append(GTK_BOX(rail), logo);

    GtkWidget *criar = rail_item("audio-x-generic-symbolic", "Criar", "create", s);
    GtkWidget *fila = rail_item("document-open-recent-symbolic", "Fila", "jobs", s);
    GtkWidget *mods = rail_item("drive-harddisk-symbolic", "Modelos", "models", s);
    GtkWidget *ming = rail_item("image-x-generic-symbolic", "Imagem", "ming", s);
    gtk_toggle_button_set_group(GTK_TOGGLE_BUTTON(fila), GTK_TOGGLE_BUTTON(criar));
    gtk_toggle_button_set_group(GTK_TOGGLE_BUTTON(mods), GTK_TOGGLE_BUTTON(criar));
    gtk_toggle_button_set_group(GTK_TOGGLE_BUTTON(ming), GTK_TOGGLE_BUTTON(criar));
    gtk_box_append(GTK_BOX(rail), criar);
    gtk_box_append(GTK_BOX(rail), fila);
    gtk_box_append(GTK_BOX(rail), mods);
    gtk_box_append(GTK_BOX(rail), ming);
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(criar), TRUE);
    return rail;
}

/* ------------------------------------------------------------------ */
/* Ming: geração de imagem (POST /v1/ming + preview local)             */
/* ------------------------------------------------------------------ */
typedef struct {
    Studio *s;
    char *body;
    char *out;
} MingTask;

static gboolean ming_gen_done(gpointer data);

static gpointer ming_gen_thread(gpointer data)
{
    MingTask *t = data;
    int st = 0;
    char *resp = http_call("POST", "/v1/ming", t->body, &st);
    if (!resp) {
        t->out = g_strdup_printf("erro: motor offline (http %d)", st);
        g_idle_add(ming_gen_done, t);
        return NULL;
    }
    JsonParser *p = json_parser_new();
    t->out = g_strdup("erro: resposta inválida");
    if (json_parser_load_from_data(p, resp, -1, NULL)) {
        JsonNode *root = json_parser_get_root(p);
        JsonObject *o = root && JSON_NODE_HOLDS_OBJECT(root)
            ? json_node_get_object(root) : NULL;
        if (o) {
            const char *f = json_object_get_string_member(o, "arquivo");
            if (f) { g_free(t->out); t->out = g_strdup(f); }
        }
    }
    g_object_unref(p);
    g_free(resp);
    g_idle_add(ming_gen_done, t);
    return NULL;
}

static gboolean ming_gen_done(gpointer data)
{
    MingTask *t = data;
    Studio *s = t->s;
    s->ming_busy = FALSE;
    gtk_widget_set_sensitive(s->ming_go, TRUE);
    if (t->out && g_file_test(t->out, G_FILE_TEST_EXISTS)) {
        gtk_picture_set_filename(GTK_PICTURE(s->ming_pic), t->out);
        gtk_label_set_text(GTK_LABEL(s->ming_status), t->out);
    } else {
        gtk_label_set_text(GTK_LABEL(s->ming_status),
                           t->out ? t->out : "erro desconhecido");
    }
    g_free(t->out);
    g_free(t->body);
    g_free(t);
    return G_SOURCE_REMOVE;
}

static void on_ming_go(GtkButton *b, gpointer data)
{
    Studio *s = data;
    if (s->ming_busy) return;
    char *prompt = text_view_text(s->ming_prompt);
    if (!prompt[0]) {
        g_free(prompt);
        gtk_label_set_text(GTK_LABEL(s->ming_status), "digite um prompt");
        return;
    }
    int seed = (int)gtk_spin_button_get_value(GTK_SPIN_BUTTON(s->ming_seed));
    char *esc = g_malloc(strlen(prompt) * 2 + 1);
    {
        char *o = esc;
        for (const char *q = prompt; *q; q++) {
            if (*q == '"' || *q == '\\') *o++ = '\\';
            *o++ = *q;
        }
        *o = '\0';
    }
    char body[2600];
    snprintf(body, sizeof body, "{\"prompt\":\"%s\",\"seed\":%d}", esc, seed);
    g_free(esc);
    g_free(prompt);

    s->ming_busy = TRUE;
    gtk_widget_set_sensitive(GTK_WIDGET(b), FALSE);
    gtk_label_set_text(GTK_LABEL(s->ming_status),
                       "gerando… (12 passos; primeira geração carrega o modelo)");
    MingTask *t = g_new0(MingTask, 1);
    t->s = s;
    t->body = g_strdup(body);
    g_thread_unref(g_thread_new("ming", ming_gen_thread, t));
}

static GtkWidget *build_ming_page(Studio *s)
{
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_set_margin_top(box, 16);
    gtk_widget_set_margin_bottom(box, 16);
    gtk_widget_set_margin_start(box, 16);
    gtk_widget_set_margin_end(box, 16);

    GtkWidget *titulo = gtk_label_new("Ming · geração de imagem (100% local)");
    gtk_widget_add_css_class(titulo, "title-1");
    gtk_widget_set_halign(titulo, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), titulo);

    GtkWidget *desc = gtk_label_new(
        "NextDiT + Wan VAE em C puro. 12 passos. Consistência via refs (DNA).");
    gtk_widget_set_halign(desc, GTK_ALIGN_START);
    gtk_widget_add_css_class(desc, "dim-label");
    gtk_box_append(GTK_BOX(box), desc);

    GtkWidget *plbl = gtk_label_new("Prompt");
    gtk_widget_set_halign(plbl, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), plbl);
    GtkWidget *pv = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(pv), GTK_WRAP_WORD);
    gtk_widget_set_size_request(GTK_WIDGET(pv), 600, 90);
    gtk_text_view_set_accepts_tab(GTK_TEXT_VIEW(pv), FALSE);
    s->ming_prompt = pv;
    gtk_box_append(GTK_BOX(box), pv);

    GtkWidget *seed_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *slbl = gtk_label_new("Seed");
    gtk_box_append(GTK_BOX(seed_row), slbl);
    GtkWidget *spin = gtk_spin_button_new_with_range(0, 2147483647, 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(spin), 42);
    s->ming_seed = spin;
    gtk_box_append(GTK_BOX(seed_row), spin);
    gtk_box_append(GTK_BOX(box), seed_row);

    GtkWidget *go = gtk_button_new_with_label("Gerar imagem");
    gtk_widget_add_css_class(go, "suggested-action");
    s->ming_go = go;
    g_signal_connect(go, "clicked", G_CALLBACK(on_ming_go), s);
    gtk_box_append(GTK_BOX(box), go);

    s->ming_status = gtk_label_new("");
    gtk_widget_set_halign(s->ming_status, GTK_ALIGN_START);
    gtk_label_set_wrap(GTK_LABEL(s->ming_status), TRUE);
    gtk_box_append(GTK_BOX(box), s->ming_status);

    s->ming_pic = gtk_picture_new();
    gtk_picture_set_can_shrink(GTK_PICTURE(s->ming_pic), TRUE);
    gtk_widget_set_size_request(s->ming_pic, 512, 512);
    gtk_widget_add_css_class(s->ming_pic, "card");
    gtk_box_append(GTK_BOX(box), s->ming_pic);

    return box;
}

/* ------------------------------------------------------------------ */
/* Faixas recentes (arquivos gerados nesta máquina)                    */
/* ------------------------------------------------------------------ */
static gint cmp_mtime_desc(gconstpointer a, gconstpointer b)
{
    GStatBuf sa, sb;
    const char *pa = *(const char *const *)a;
    const char *pb = *(const char *const *)b;
    gint ta = g_stat(pa, &sa) == 0 ? (gint)sa.st_mtime : 0;
    gint tb = g_stat(pb, &sb) == 0 ? (gint)sb.st_mtime : 0;
    return tb - ta;
}

static void on_recent_play(GtkButton *b, gpointer data)
{
    Studio *s = data;
    const char *path = g_object_get_data(G_OBJECT(b), "path");
    if (!path)
        return;
    char *base = g_path_get_basename(path);
    gtk_label_set_text(GTK_LABEL(s->track_lbl), base);
    g_free(base);
    gtk_widget_set_sensitive(s->play_btn, TRUE);
    play_file(s, path);
}

static void refresh_recent(Studio *s)
{
    if (!s->recent_list)
        return;
    clear_list(s->recent_list);

    GPtrArray *files = g_ptr_array_new_with_free_func(g_free);
    GDir *d = g_dir_open(g_get_tmp_dir(), 0, NULL);
    if (d) {
        const char *n;
        while ((n = g_dir_read_name(d))) {
            if (g_str_has_prefix(n, "ace-studio-") && g_str_has_suffix(n, ".wav"))
                g_ptr_array_add(files, g_build_filename(g_get_tmp_dir(), n, NULL));
        }
        g_dir_close(d);
    }
    if (files->len > 1)
        g_ptr_array_sort(files, cmp_mtime_desc);

    if (files->len == 0) {
        GtkWidget *row = adw_action_row_new();
        adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row),
                                      "nenhuma faixa ainda");
        gtk_list_box_append(GTK_LIST_BOX(s->recent_list), row);
    }
    for (guint i = 0; i < files->len && i < 8; i++) {
        const char *path = g_ptr_array_index(files, i);
        char *base = g_path_get_basename(path);
        GtkWidget *row = adw_action_row_new();
        adw_preferences_row_set_title(ADW_PREFERENCES_ROW(row), base);
        GStatBuf stbuf;
        if (g_stat(path, &stbuf) == 0) {
            char *sub = g_strdup_printf("%.1f MB", (double)stbuf.st_size / 1048576.0);
            adw_action_row_set_subtitle(ADW_ACTION_ROW(row), sub);
            g_free(sub);
        }
        GtkWidget *pb = gtk_button_new_from_icon_name("media-playback-start-symbolic");
        gtk_widget_add_css_class(pb, "circular");
        gtk_widget_set_valign(pb, GTK_ALIGN_CENTER);
        g_object_set_data_full(G_OBJECT(pb), "path", g_strdup(path), g_free);
        g_signal_connect(pb, "clicked", G_CALLBACK(on_recent_play), s);
        adw_action_row_add_suffix(ADW_ACTION_ROW(row), pb);
        gtk_list_box_append(GTK_LIST_BOX(s->recent_list), row);
        g_free(base);
    }
    g_ptr_array_free(files, TRUE);
}

/* ------------------------------------------------------------------ */
/* Barra de reprodução (rodapé)                                        */
/* ------------------------------------------------------------------ */
static GtkWidget *build_player_bar(Studio *s)
{
    GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 14);
    gtk_widget_add_css_class(bar, "player-bar");

    s->play_btn = gtk_button_new_from_icon_name("media-playback-start-symbolic");
    gtk_widget_add_css_class(s->play_btn, "play-btn");
    gtk_widget_set_valign(s->play_btn, GTK_ALIGN_CENTER);
    gtk_widget_set_sensitive(s->play_btn, FALSE);
    g_signal_connect(s->play_btn, "clicked", G_CALLBACK(on_play_clicked), s);
    gtk_box_append(GTK_BOX(bar), s->play_btn);

    GtkWidget *col = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_hexpand(col, TRUE);
    gtk_widget_set_valign(col, GTK_ALIGN_CENTER);

    GtkWidget *head = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    s->track_lbl = gtk_label_new("Nenhuma faixa ainda — gere algo para ouvir aqui");
    gtk_widget_add_css_class(s->track_lbl, "track-title");
    gtk_label_set_ellipsize(GTK_LABEL(s->track_lbl), PANGO_ELLIPSIZE_MIDDLE);
    gtk_widget_set_halign(s->track_lbl, GTK_ALIGN_START);
    gtk_widget_set_hexpand(s->track_lbl, TRUE);
    gtk_box_append(GTK_BOX(head), s->track_lbl);

    s->time_lbl = gtk_label_new("0:00 / 0:00");
    gtk_widget_add_css_class(s->time_lbl, "timecode");
    gtk_widget_set_halign(s->time_lbl, GTK_ALIGN_END);
    gtk_box_append(GTK_BOX(head), s->time_lbl);
    gtk_box_append(GTK_BOX(col), head);

    s->seek = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 0, 1, 0.001);
    gtk_scale_set_draw_value(GTK_SCALE(s->seek), FALSE);
    gtk_widget_set_hexpand(s->seek, TRUE);
    gtk_widget_add_css_class(s->seek, "seek");
    g_signal_connect(s->seek, "value-changed", G_CALLBACK(on_seek_changed), s);
    gtk_box_append(GTK_BOX(col), s->seek);

    gtk_box_append(GTK_BOX(bar), col);
    return bar;
}

/* ------------------------------------------------------------------ */
/* Inspetor da direita: faixa, saída e o botão de gerar                */
/* ------------------------------------------------------------------ */
static GtkWidget *build_inspector(Studio *s)
{
    GtkWidget *col = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_add_css_class(col, "inspector");
    gtk_widget_set_size_request(col, 258, -1);

    AdwPreferencesGroup *gm = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(gm, "Motor");
    GtkWidget *eng_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(eng_row), "Engine");
    s->engine_dd = dd_from_ids(ENGINE_IDS, ENGINE_LABELS,
                               G_N_ELEMENTS(ENGINE_IDS), 0);
    gtk_widget_set_valign(s->engine_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(eng_row), s->engine_dd);
    adw_preferences_group_add(gm, eng_row);
    gtk_box_append(GTK_BOX(col), GTK_WIDGET(gm));

    AdwPreferencesGroup *gf = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(gf, "Faixa");

    s->bpm_row = adw_spin_row_new_with_range(0, 300, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->bpm_row),
                                  "BPM (0 = auto)");
    adw_preferences_group_add(gf, s->bpm_row);

    s->key_row = adw_entry_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->key_row), "Tonalidade");
    gtk_editable_set_text(GTK_EDITABLE(s->key_row), "E minor");
    adw_preferences_group_add(gf, s->key_row);

    s->dur_row = adw_spin_row_new_with_range(4, 240, 2);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->dur_row), "Duração (s)");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->dur_row), 30);
    adw_preferences_group_add(gf, s->dur_row);

    s->seed_row = adw_spin_row_new_with_range(-1, 2147483647, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->seed_row),
                                  "Semente (-1 = aleatória)");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->seed_row), -1);
    adw_preferences_group_add(gf, s->seed_row);
    gtk_box_append(GTK_BOX(col), GTK_WIDGET(gf));

    AdwPreferencesGroup *go = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(go, "Saída");

    GtkWidget *fmt_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(fmt_row), "Formato");
    s->fmt_dd = dd_from_ids(FMT_IDS, NULL, G_N_ELEMENTS(FMT_IDS), 1);
    gtk_widget_set_valign(s->fmt_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(fmt_row), s->fmt_dd);
    adw_preferences_group_add(go, fmt_row);

    s->clip_row = adw_spin_row_new_with_range(0, 48, 0.5);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->clip_row),
                                  "Peak clip (dB)");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->clip_row), 10);
    adw_preferences_group_add(go, s->clip_row);

    s->lrc_row = adw_switch_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lrc_row), "Gerar LRC");
    adw_switch_row_set_active(ADW_SWITCH_ROW(s->lrc_row), TRUE);
    adw_preferences_group_add(go, s->lrc_row);

    s->ppvae_row = adw_switch_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->ppvae_row),
                                  "Pós-VAE reencode");
    adw_preferences_group_add(go, s->ppvae_row);
    gtk_box_append(GTK_BOX(col), GTK_WIDGET(go));

    /* rodapé: gerar + progresso */
    GtkWidget *foot = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_valign(foot, GTK_ALIGN_END);
    gtk_widget_set_vexpand(foot, TRUE);

    s->gen_btn = gtk_button_new_with_label("Gerar música");
    gtk_widget_add_css_class(s->gen_btn, "gen-btn");
    g_signal_connect(s->gen_btn, "clicked", G_CALLBACK(on_generate), s);
    gtk_box_append(GTK_BOX(foot), s->gen_btn);

    s->gen_bar = gtk_progress_bar_new();
    gtk_widget_add_css_class(s->gen_bar, "gen");
    gtk_widget_set_visible(s->gen_bar, FALSE);
    gtk_box_append(GTK_BOX(foot), s->gen_bar);

    GtkWidget *hrow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    s->gen_spinner = gtk_spinner_new();
    gtk_widget_set_visible(s->gen_spinner, FALSE);
    gtk_box_append(GTK_BOX(hrow), s->gen_spinner);
    s->gen_hint = gtk_label_new("pronto para gerar");
    gtk_widget_add_css_class(s->gen_hint, "dim");
    gtk_label_set_ellipsize(GTK_LABEL(s->gen_hint), PANGO_ELLIPSIZE_END);
    gtk_widget_set_halign(s->gen_hint, GTK_ALIGN_START);
    gtk_widget_set_hexpand(s->gen_hint, TRUE);
    gtk_box_append(GTK_BOX(hrow), s->gen_hint);
    gtk_box_append(GTK_BOX(foot), hrow);

    gtk_box_append(GTK_BOX(col), foot);
    return col;
}

/* ------------------------------------------------------------------ */
/* Página Criar                                                        */
/* ------------------------------------------------------------------ */
static GtkWidget *build_create_page(Studio *s)
{
    GtkWidget *page_scroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(page_scroll),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_widget_set_hexpand(page_scroll, TRUE);
    gtk_widget_set_vexpand(page_scroll, TRUE);

    GtkWidget *clamp = adw_clamp_new();
    adw_clamp_set_maximum_size(ADW_CLAMP(clamp), 820);
    adw_clamp_set_tightening_threshold(ADW_CLAMP(clamp), 680);

    GtkWidget *col = gtk_box_new(GTK_ORIENTATION_VERTICAL, 14);
    gtk_widget_set_margin_start(col, 18);
    gtk_widget_set_margin_end(col, 18);
    gtk_widget_set_margin_top(col, 16);
    gtk_widget_set_margin_bottom(col, 22);

    /* --- descreva sua faixa --- */
    GtkWidget *phead = NULL;
    GtkWidget *pcard = make_card("Descreva sua faixa", &phead);
    s->prompt_count = gtk_label_new("");
    gtk_widget_add_css_class(s->prompt_count, "dim");
    gtk_box_append(GTK_BOX(phead), s->prompt_count);

    GtkWidget *pscroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(pscroll),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_widget_add_css_class(pscroll, "prompt-box");
    gtk_widget_set_size_request(pscroll, -1, 92);
    GtkWidget *pv = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(pv), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_top_margin(GTK_TEXT_VIEW(pv), 8);
    gtk_text_view_set_bottom_margin(GTK_TEXT_VIEW(pv), 8);
    gtk_text_view_set_left_margin(GTK_TEXT_VIEW(pv), 10);
    gtk_text_view_set_right_margin(GTK_TEXT_VIEW(pv), 10);
    GtkTextBuffer *pb = gtk_text_view_get_buffer(GTK_TEXT_VIEW(pv));
    gtk_text_buffer_set_text(pb,
        "pop punk, female vocal, energetic guitar, 160 bpm", -1);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(pscroll), pv);
    s->prompt = pv;
    gtk_box_append(GTK_BOX(pcard), pscroll);
    g_signal_connect(pb, "changed", G_CALLBACK(on_prompt_changed),
                     s->prompt_count);
    on_prompt_changed(pb, s->prompt_count);

    static const char *const MOODS[] = {
        "Emotional", "Hopeful", "Melancholic", "Energetic", "Chill", NULL };
    static const char *const GENRES[] = {
        "Indie folk", "Acoustic", "Pop", "Rock", "Lo-fi", NULL };

    GtkWidget *mrow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *mlbl = gtk_label_new("Humor");
    gtk_widget_add_css_class(mlbl, "dim");
    gtk_widget_set_size_request(mlbl, 56, -1);
    gtk_widget_set_halign(mlbl, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(mrow), mlbl);
    gtk_box_append(GTK_BOX(mrow), make_chip_row(s, MOODS));
    gtk_box_append(GTK_BOX(pcard), mrow);

    GtkWidget *grow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget *glbl = gtk_label_new("Gênero");
    gtk_widget_add_css_class(glbl, "dim");
    gtk_widget_set_size_request(glbl, 56, -1);
    gtk_widget_set_halign(glbl, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(grow), glbl);
    gtk_box_append(GTK_BOX(grow), make_chip_row(s, GENRES));
    gtk_box_append(GTK_BOX(pcard), grow);

    gtk_box_append(GTK_BOX(col), pcard);

    /* --- referência + letra, lado a lado --- */
    GtkWidget *grid = gtk_grid_new();
    gtk_grid_set_column_spacing(GTK_GRID(grid), 14);
    gtk_grid_set_column_homogeneous(GTK_GRID(grid), TRUE);

    GtkWidget *rcard = make_card("Áudio de referência", NULL);
    gtk_widget_set_hexpand(rcard, TRUE);
    gtk_widget_set_size_request(rcard, -1, 188);
    gtk_box_append(GTK_BOX(rcard), build_dropzone(s));
    gtk_grid_attach(GTK_GRID(grid), rcard, 0, 0, 1, 1);

    GtkWidget *lcard = make_card("Letra", NULL);
    gtk_widget_set_hexpand(lcard, TRUE);
    GtkWidget *lscroll = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(lscroll),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_widget_add_css_class(lscroll, "lyrics-box");
    gtk_widget_set_size_request(lscroll, -1, 134);
    gtk_widget_set_vexpand(lscroll, TRUE);
    GtkWidget *tv = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_top_margin(GTK_TEXT_VIEW(tv), 8);
    gtk_text_view_set_bottom_margin(GTK_TEXT_VIEW(tv), 8);
    gtk_text_view_set_left_margin(GTK_TEXT_VIEW(tv), 10);
    gtk_text_view_set_right_margin(GTK_TEXT_VIEW(tv), 10);
    GtkTextBuffer *tb = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    gtk_text_buffer_set_text(tb,
        "[Verse 1]\nWalking down the empty street,\n", -1);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(lscroll), tv);
    s->lyrics = tv;
    gtk_box_append(GTK_BOX(lcard), lscroll);
    gtk_grid_attach(GTK_GRID(grid), lcard, 1, 0, 1, 1);

    gtk_box_append(GTK_BOX(col), grid);

    /* --- tarefa / edição --- */
    AdwPreferencesGroup *gt = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(gt, "Tarefa / edição");
    adw_preferences_group_set_description(gt,
        "Lego gera UMA faixa sobre a base; Extract tira uma faixa dela; "
        "Cover e Repaint partem do áudio de referência.");

    GtkWidget *task_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(task_row),
                                  "Tipo de tarefa");
    s->task_dd = dd_from_ids(TASK_IDS, TASK_LABELS, G_N_ELEMENTS(TASK_IDS), 0);
    gtk_widget_set_valign(s->task_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(task_row), s->task_dd);
    adw_preferences_group_add(gt, task_row);

    GtkWidget *track_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(track_row),
                                  "Faixa (lego / extract)");
    s->track_dd = dd_from_ids(TRACK_IDS, NULL, G_N_ELEMENTS(TRACK_IDS), 0);
    gtk_widget_set_valign(s->track_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(track_row), s->track_dd);
    adw_preferences_group_add(gt, track_row);

    s->rep_start_row = adw_spin_row_new_with_range(0, 600, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->rep_start_row),
                                  "Repaint — início (s)");
    adw_preferences_group_add(gt, s->rep_start_row);

    s->rep_end_row = adw_spin_row_new_with_range(-1, 600, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->rep_end_row),
                                  "Repaint — fim (s, -1 = fim)");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->rep_end_row), -1);
    adw_preferences_group_add(gt, s->rep_end_row);

    s->cover_row = adw_spin_row_new_with_range(0, 1, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->cover_row),
                                  "Força do cover");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->cover_row), 1.0);
    adw_preferences_group_add(gt, s->cover_row);

    gtk_box_append(GTK_BOX(col), GTK_WIDGET(gt));

    /* --- ajustes finos --- */
    AdwPreferencesGroup *ga = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(ga, "Ajustes finos");
    adw_preferences_group_set_description(ga,
        "Padrões do preset turbo. As listas de solver, scheduler, guidance e "
        "pós-processamento vêm do próprio engine (/plugins).");

    AdwExpanderRow *exp_det = ADW_EXPANDER_ROW(adw_expander_row_new());
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(exp_det), "Detalhes");
    adw_expander_row_set_subtitle(exp_det,
        "compasso, idioma do vocal e prompt negativo");
    adw_preferences_group_add(ga, GTK_WIDGET(exp_det));

    static const char *const TS_LABELS[] = { "—", "2/4", "3/4", "4/4", "6/8" };
    GtkWidget *ts_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(ts_row), "Compasso");
    s->ts_dd = dd_from_ids(TS_IDS, TS_LABELS, G_N_ELEMENTS(TS_IDS), 0);
    gtk_widget_set_valign(s->ts_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(ts_row), s->ts_dd);
    adw_expander_row_add_row(exp_det, ts_row);

    s->lang_row = adw_entry_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lang_row),
                                  "Idioma do vocal (pt, en, es…)");
    gtk_editable_set_text(GTK_EDITABLE(s->lang_row), "pt");
    adw_expander_row_add_row(exp_det, s->lang_row);

    s->neg_prompt = adw_entry_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->neg_prompt),
                                  "Prompt negativo");
    adw_expander_row_add_row(exp_det, s->neg_prompt);

    AdwExpanderRow *exp_dit = ADW_EXPANDER_ROW(adw_expander_row_new());
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(exp_dit),
                                  "Amostragem (DiT)");
    adw_expander_row_set_subtitle(exp_dit,
        "passos, solver, scheduler, guidance e CFG");
    adw_preferences_group_add(ga, GTK_WIDGET(exp_dit));

    s->steps_row = adw_spin_row_new_with_range(1, 60, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->steps_row), "Passos");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->steps_row), 8);
    adw_expander_row_add_row(exp_dit, s->steps_row);

    s->guidance_row = adw_spin_row_new_with_range(0, 20, 0.5);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->guidance_row),
                                  "Guidance scale");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->guidance_row), 1.0);
    adw_expander_row_add_row(exp_dit, s->guidance_row);

    s->shift_row = adw_spin_row_new_with_range(0, 10, 0.5);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->shift_row), "Shift");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->shift_row), 3.0);
    adw_expander_row_add_row(exp_dit, s->shift_row);

    GtkWidget *solver_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(solver_row), "Solver");
    s->solver_dd = dd_empty();
    gtk_widget_set_valign(s->solver_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(solver_row), s->solver_dd);
    adw_expander_row_add_row(exp_dit, solver_row);

    GtkWidget *sched_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(sched_row), "Scheduler");
    s->sched_dd = dd_empty();
    gtk_widget_set_valign(s->sched_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(sched_row), s->sched_dd);
    adw_expander_row_add_row(exp_dit, sched_row);

    GtkWidget *guide_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(guide_row), "Guidance");
    s->guide_dd = dd_empty();
    gtk_widget_set_valign(s->guide_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(guide_row), s->guide_dd);
    adw_expander_row_add_row(exp_dit, guide_row);

    s->temp_row = adw_spin_row_new_with_range(0, 2, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->temp_row),
                                  "Temperatura do LM");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->temp_row), 0.85);
    adw_expander_row_add_row(exp_dit, s->temp_row);

    s->stork_row = adw_spin_row_new_with_range(2, 40, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->stork_row),
                                  "Subpassos Stork");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->stork_row), 10);
    adw_expander_row_add_row(exp_dit, s->stork_row);

    s->custom_ts_row = adw_entry_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->custom_ts_row),
                                  "Timesteps (ex.: 1,.8,.5,.2)");
    adw_expander_row_add_row(exp_dit, s->custom_ts_row);

    s->cfg_a_row = adw_spin_row_new_with_range(0, 1, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->cfg_a_row),
                                  "CFG intervalo — início");
    adw_expander_row_add_row(exp_dit, s->cfg_a_row);

    s->cfg_b_row = adw_spin_row_new_with_range(0, 1, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->cfg_b_row),
                                  "CFG intervalo — fim");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->cfg_b_row), 1.0);
    adw_expander_row_add_row(exp_dit, s->cfg_b_row);

    AdwExpanderRow *exp_lm = ADW_EXPANDER_ROW(adw_expander_row_new());
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(exp_lm),
                                  "Modelo de linguagem");
    adw_expander_row_set_subtitle(exp_lm,
        "CFG, top-p, top-k, repetição e min-p do LM 5 Hz");
    adw_preferences_group_add(ga, GTK_WIDGET(exp_lm));

    s->lm_cfg_row = adw_spin_row_new_with_range(0, 8, 0.1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lm_cfg_row),
                                  "CFG do LM");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->lm_cfg_row), 2.0);
    adw_expander_row_add_row(exp_lm, s->lm_cfg_row);

    s->lm_topp_row = adw_spin_row_new_with_range(0, 1, 0.01);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lm_topp_row), "Top-p");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->lm_topp_row), 0.9);
    adw_expander_row_add_row(exp_lm, s->lm_topp_row);

    s->lm_topk_row = adw_spin_row_new_with_range(0, 200, 1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lm_topk_row),
                                  "Top-k (0 = desligado)");
    adw_expander_row_add_row(exp_lm, s->lm_topk_row);

    s->lm_rep_row = adw_spin_row_new_with_range(1, 2, 0.01);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lm_rep_row),
                                  "Penalidade de repetição");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->lm_rep_row), 1.0);
    adw_expander_row_add_row(exp_lm, s->lm_rep_row);

    s->lm_minp_row = adw_spin_row_new_with_range(0, 1, 0.01);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lm_minp_row), "Min-p");
    adw_expander_row_add_row(exp_lm, s->lm_minp_row);

    AdwExpanderRow *exp_pp = ADW_EXPANDER_ROW(adw_expander_row_new());
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(exp_pp),
                                  "Refino e pós-processamento");
    adw_expander_row_set_subtitle(exp_pp,
        "DCW, LSS, latent shift/rescale e pós-VAE");
    adw_preferences_group_add(ga, GTK_WIDGET(exp_pp));

    s->dcw_row = adw_spin_row_new_with_range(0, 10, 0.1);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->dcw_row),
                                  "DCW scaler");
    adw_expander_row_add_row(exp_pp, s->dcw_row);

    static const char *const DCW_LABELS[] = { "low", "high" };
    GtkWidget *dcw_row_ui = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(dcw_row_ui), "DCW modo");
    s->dcw_dd = dd_from_ids(DCW_MODES, DCW_LABELS, G_N_ELEMENTS(DCW_MODES), 0);
    gtk_widget_set_valign(s->dcw_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(dcw_row_ui), s->dcw_dd);
    adw_expander_row_add_row(exp_pp, dcw_row_ui);

    s->lshift_row = adw_spin_row_new_with_range(-5, 5, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lshift_row),
                                  "Latent shift");
    adw_expander_row_add_row(exp_pp, s->lshift_row);

    s->lrescale_row = adw_spin_row_new_with_range(0, 3, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lrescale_row),
                                  "Latent rescale");
    adw_spin_row_set_value(ADW_SPIN_ROW(s->lrescale_row), 1.0);
    adw_expander_row_add_row(exp_pp, s->lrescale_row);

    s->lss_row = adw_spin_row_new_with_range(0, 3, 0.05);
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(s->lss_row),
                                  "LSS strength");
    adw_expander_row_add_row(exp_pp, s->lss_row);

    GtkWidget *pp_row = adw_action_row_new();
    adw_preferences_row_set_title(ADW_PREFERENCES_ROW(pp_row),
                                  "Plugin de pós-processamento");
    s->pp_dd = dd_empty();
    gtk_widget_set_valign(s->pp_dd, GTK_ALIGN_CENTER);
    adw_action_row_add_suffix(ADW_ACTION_ROW(pp_row), s->pp_dd);
    adw_expander_row_add_row(exp_pp, pp_row);

    gtk_box_append(GTK_BOX(col), GTK_WIDGET(ga));

    /* --- faixas recentes --- */
    AdwPreferencesGroup *gr = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(gr, "Faixas recentes");
    s->recent_list = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(s->recent_list),
                                    GTK_SELECTION_NONE);
    gtk_widget_add_css_class(s->recent_list, "boxed-list");
    adw_preferences_group_add(gr, s->recent_list);
    gtk_box_append(GTK_BOX(col), GTK_WIDGET(gr));
    refresh_recent(s);

    adw_clamp_set_child(ADW_CLAMP(clamp), col);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(page_scroll), clamp);
    return page_scroll;
}

static GtkWidget *build_list_page(Studio *s, int which)
{
    GtkWidget *page = adw_preferences_page_new();
    AdwPreferencesGroup *g = ADW_PREFERENCES_GROUP(adw_preferences_group_new());
    adw_preferences_group_set_title(g, which == 0 ? "Jobs" : "Modelos");
    GtkWidget *list = gtk_list_box_new();
    gtk_list_box_set_selection_mode(GTK_LIST_BOX(list), GTK_SELECTION_NONE);
    gtk_widget_add_css_class(list, "boxed-list");
    if (which == 0)
        s->jobs_list = list;
    else
        s->models_list = list;
    adw_preferences_group_add(g, list);
    adw_preferences_page_add(ADW_PREFERENCES_PAGE(page), g);
    return page;
}

static void on_activate(GtkApplication *app, gpointer data)
{
    Studio *s = data;
    adw_style_manager_set_color_scheme(adw_style_manager_get_default(),
                                       ADW_COLOR_SCHEME_FORCE_DARK);
    load_css();

    s->win = ADW_APPLICATION_WINDOW(adw_application_window_new(app));
    gtk_window_set_title(GTK_WINDOW(s->win), STUDIO_TITLE);
    gtk_window_set_default_size(GTK_WINDOW(s->win), 1180, 840);

    AdwToolbarView *tv = ADW_TOOLBAR_VIEW(adw_toolbar_view_new());
    AdwHeaderBar *hb = ADW_HEADER_BAR(adw_header_bar_new());
    s->win_title = adw_window_title_new(STUDIO_TITLE, "ACE-Step 1.5 turbo · Vulkan");
    adw_header_bar_set_title_widget(hb, s->win_title);

    s->stack = adw_view_stack_new();
    adw_view_stack_add_titled(ADW_VIEW_STACK(s->stack),
                              build_create_page(s), "create", "Criar");
    adw_view_stack_add_titled(ADW_VIEW_STACK(s->stack),
                              build_list_page(s, 0), "jobs", "Fila");
    adw_view_stack_add_titled(ADW_VIEW_STACK(s->stack),
                              build_list_page(s, 1), "models", "Modelos");
    adw_view_stack_add_titled(ADW_VIEW_STACK(s->stack),
                              build_ming_page(s), "ming", "Imagem");

    /* preenche as listas de plugins com o catálogo do engine */
    int st = 0;
    s->plugins_json = http_call("GET", "/plugins", NULL, &st);
    fill_dd(s->solver_dd, s->plugins_json, "solvers", NULL);
    fill_dd(s->sched_dd, s->plugins_json, "schedulers", "(padrão do engine)");
    fill_dd(s->guide_dd, s->plugins_json, "guidance", NULL);
    fill_dd(s->pp_dd, s->plugins_json, "postprocess", "(nenhum)");

    g_signal_connect(s->stack, "notify::visible-child-name",
                     G_CALLBACK(on_page_changed), s);

    /* rail de ícones + área de trabalho + inspetor */
    GtkWidget *body = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_box_append(GTK_BOX(body), build_rail(s));
    gtk_box_append(GTK_BOX(body), s->stack);
    gtk_box_append(GTK_BOX(body), build_inspector(s));

    s->status_chip = gtk_label_new("");
    gtk_widget_add_css_class(s->status_chip, "status-chip");
    adw_header_bar_pack_end(hb, s->status_chip);
    g_signal_connect(s->engine_dd, "notify::selected",
                     G_CALLBACK(on_engine_changed), s);
    on_engine_changed(NULL, NULL, s);
    set_status(s);
    g_timeout_add_seconds(5, status_tick, s);

    adw_toolbar_view_add_top_bar(tv, GTK_WIDGET(hb));
    adw_toolbar_view_set_top_bar_style(tv, ADW_TOOLBAR_FLAT);
    adw_toolbar_view_add_bottom_bar(tv, build_player_bar(s));
    adw_toolbar_view_set_bottom_bar_style(tv, ADW_TOOLBAR_RAISED);
    adw_toolbar_view_set_content(tv, body);

    AdwToastOverlay *toast = ADW_TOAST_OVERLAY(adw_toast_overlay_new());
    adw_toast_overlay_set_child(toast, GTK_WIDGET(tv));
    g_object_set_data(G_OBJECT(s->win), "toast", toast);

    adw_application_window_set_content(s->win, GTK_WIDGET(toast));
    gtk_window_present(GTK_WINDOW(s->win));
}

/* valores já resolvidos (flag > ambiente > padrão compilado) */
static void studio_usage(const char *argv0, const char *bin, const char *cfg,
                         const char *lib, const char *model)
{
    printf("uso: %s [--ace-port N] [--ace BIN]\n"
           "          [--mm-port N] [--mm-bin BIN] [--mm-cfg JSON]\n"
           "          [--mm-lib DIR] [--mm-model ID]\n\n"
           "  valores em uso (padrão, ambiente MOTOR_MM_*, ou flag):\n"
           "    porta  %d          (MOTOR_MM_PORT / --mm-port)\n"
           "    bin    %s   (MOTOR_MM_BIN / --mm-bin)\n"
           "    cfg    %s   (MOTOR_MM_CFG / --mm-cfg)\n"
           "    lib    %s   (MOTOR_MM_LIB / --mm-lib)\n"
           "    model  %s   (MOTOR_MM_MODEL / --mm-model)\n\n"
           "  ACE-Step: --ace BIN e --ace-port N.\n",
           argv0, g_mm_port,
           bin ? bin : MM_BIN_DEFAULT, cfg ? cfg : MM_CFG_DEFAULT,
           lib ? lib : MM_LIB_DEFAULT, model ? model : MM_MODEL_DEFAULT);
}

int main(int argc, char **argv)
{
    Studio s = { 0 };
    int port = 8090;
    const char *mbin = ACE_BIN_DEFAULT;
    const char *mmbin = getenv("MOTOR_MM_BIN");
    const char *mmcfg = getenv("MOTOR_MM_CFG");
    const char *mmlib = getenv("MOTOR_MM_LIB");
    const char *mmmodel = getenv("MOTOR_MM_MODEL");
    if (getenv("MOTOR_MM_PORT"))
        g_mm_port = atoi(getenv("MOTOR_MM_PORT"));

    for (int i = 1; i < argc; i++) {
        if (g_strcmp0(argv[i], "--ace-port") == 0 && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (g_strcmp0(argv[i], "--ace") == 0 && i + 1 < argc)
            mbin = argv[++i];
        else if (g_strcmp0(argv[i], "--mm-port") == 0 && i + 1 < argc)
            g_mm_port = atoi(argv[++i]);
        else if (g_strcmp0(argv[i], "--mm-bin") == 0 && i + 1 < argc)
            mmbin = argv[++i];
        else if (g_strcmp0(argv[i], "--mm-cfg") == 0 && i + 1 < argc)
            mmcfg = argv[++i];
        else if (g_strcmp0(argv[i], "--mm-lib") == 0 && i + 1 < argc)
            mmlib = argv[++i];
        else if (g_strcmp0(argv[i], "--mm-model") == 0 && i + 1 < argc)
            mmmodel = argv[++i];
        else if (g_strcmp0(argv[i], "--help") == 0 ||
                 g_strcmp0(argv[i], "-h") == 0) {
            studio_usage(argv[0], mmbin, mmcfg, mmlib, mmmodel);
            return 0;
        }
    }
    g_port = port;
    s.port = port;
    s.mm_port = g_mm_port;
    s.ace_bin = (char *)mbin;
    s.mm_bin = (char *)mmbin;
    s.mm_cfg = (char *)mmcfg;
    s.mm_lib = (char *)mmlib;
    s.mm_model = (char *)mmmodel;
    adw_init();
    gst_init(&argc, &argv);
    ensure_engine(&s);

    GtkApplication *app = gtk_application_new(STUDIO_APP_ID,
                                              G_APPLICATION_DEFAULT_FLAGS);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), &s);
    /* só o nome do programa: as flags do estúdio já foram lidas acima e o
     * GApplication recusa qualquer opção que não conheça ("Unknown option") */
    int rc = g_application_run(G_APPLICATION(app), 1, argv);
    g_object_unref(app);
    return rc;
}
