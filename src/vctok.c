#define _GNU_SOURCE
#include "motor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Tokenizador do VoxCPM2 lido de tokenizer.json (HuggingFace).
 *
 * O tokenizer e' um BPE "metaspace" (Llama/SentencePiece):
 *   normalizer = Prepend "▁" + Replace " " -> "▁"
 *   pre_tokenizer = null
 * ou seja: nada de byte-level nem de regex de pre-tokenizacao. Basta
 * normalizar e rodar os merges por rank sobre os caracteres.
 *
 * O vocabulario e' grande (73k tokens) e os merges sao 104k pares; ambos
 * ficam em tabelas hash abertas, construidas uma vez por processo.
 */

typedef struct {
    char   **tok;      /* texto do token */
    int     *tid;      /* id do token   */
    int      ntok;
    int      hcap;
    struct { uint64_t h; int32_t id; } *htab;

    struct { uint64_t key; int32_t rank; } *mtab;
    int      mcap, nmrg;

    int      unk;
} VTok;

static VTok g_tok;
static int  g_tok_ready = 0;

static uint64_t fnv1a(const char *s)
{
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= *p;
        h *= 1099511628211ULL;
    }
    return h;
}

static int tok_find(const VTok *t, const char *s)
{
    uint64_t h = fnv1a(s);
    int mask = t->hcap - 1;
    int i = (int)(h & (uint64_t)mask);
    for (int probe = 0; probe < t->hcap; probe++) {
        int j = (i + probe) & mask;
        if (t->htab[j].id < 0)
            return -1;
        if (t->htab[j].h == h && strcmp(t->tok[t->htab[j].id], s) == 0)
            return t->htab[j].id;
    }
    return -1;
}

static int tok_put(VTok *t, const char *s, int id)
{
    uint64_t h = fnv1a(s);
    int mask = t->hcap - 1;
    int i = (int)(h & (uint64_t)mask);
    for (int probe = 0; probe < t->hcap; probe++) {
        int j = (i + probe) & mask;
        if (t->htab[j].id < 0) {
            t->htab[j].h = h;
            t->htab[j].id = id;
            return 0;
        }
    }
    return -1;
}

static int merge_rank(const VTok *t, int a, int b)
{
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    int mask = t->mcap - 1;
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int i = (int)(h & (uint64_t)mask);
    for (int probe = 0; probe < t->mcap; probe++) {
        int j = (i + probe) & mask;
        if (t->mtab[j].rank < 0)
            return -1;
        if (t->mtab[j].key == key)
            return t->mtab[j].rank;
    }
    return -1;
}

static void merge_put(VTok *t, int a, int b, int rank)
{
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    int mask = t->mcap - 1;
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int i = (int)(h & (uint64_t)mask);
    for (int probe = 0; probe < t->mcap; probe++) {
        int j = (i + probe) & mask;
        if (t->mtab[j].rank < 0) {
            t->mtab[j].key = key;
            t->mtab[j].rank = rank;
            return;
        }
    }
}

/* ---------------- parser JSON minimo ---------------- */

static void utf8_put(char *out, size_t *o, unsigned cp)
{
    if (cp < 0x80) {
        out[(*o)++] = (char)cp;
    } else if (cp < 0x800) {
        out[(*o)++] = (char)(0xC0 | (cp >> 6));
        out[(*o)++] = (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out[(*o)++] = (char)(0xE0 | (cp >> 12));
        out[(*o)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[(*o)++] = (char)(0x80 | (cp & 0x3F));
    } else {
        out[(*o)++] = (char)(0xF0 | (cp >> 18));
        out[(*o)++] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[(*o)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[(*o)++] = (char)(0x80 | (cp & 0x3F));
    }
}

static int hex4(const char *p, unsigned *out)
{
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

/* Le uma string JSON em *pp (deve apontar para '"'); devolve malloc. */
static char *json_str(const char **pp)
{
    const char *p = *pp;
    if (*p != '"')
        return NULL;
    p++;
    size_t cap = 32, o = 0;
    char *out = malloc(cap * 4 + 8);
    if (!out)
        return NULL;
    while (*p && *p != '"') {
        if (o + 8 > cap * 4) {
            cap *= 2;
            char *nb = realloc(out, cap * 4 + 8);
            if (!nb) {
                free(out);
                return NULL;
            }
            out = nb;
        }
        if (*p == '\\') {
            p++;
            switch (*p) {
            case 'n': out[o++] = '\n'; p++; break;
            case 't': out[o++] = '\t'; p++; break;
            case 'r': out[o++] = '\r'; p++; break;
            case 'b': out[o++] = '\b'; p++; break;
            case 'f': out[o++] = '\f'; p++; break;
            case '/': out[o++] = '/'; p++; break;
            case '\\': out[o++] = '\\'; p++; break;
            case '"': out[o++] = '"'; p++; break;
            case 'u': {
                unsigned cp = 0;
                if (hex4(p + 1, &cp) != 0) {
                    free(out);
                    return NULL;
                }
                p += 5;
                if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = 0;
                    if (hex4(p + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                utf8_put(out, &o, cp);
                break;
            }
            default: out[o++] = *p; p++; break;
            }
        } else {
            out[o++] = *p++;
        }
    }
    if (*p != '"') {
        free(out);
        return NULL;
    }
    p++;
    out[o] = '\0';
    *pp = p;
    return out;
}

static void skip_ws(const char **p)
{
    while (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t')
        (*p)++;
}

static int parse_vocab(VTok *t, const char *js)
{
    const char *p = strstr(js, "\"vocab\"");
    if (!p)
        return -1;
    p = strchr(p, '{');
    if (!p)
        return -1;
    p++;

    int cap = 1 << 17;
    while (cap < 262144 && cap < 4 * 73448)
        cap <<= 1;
    t->hcap = cap;
    t->htab = malloc((size_t)cap * sizeof *t->htab);
    t->tok = malloc((size_t)73448 * 3 * sizeof(char *));
    t->tid = malloc((size_t)73448 * 3 * sizeof(int));
    if (!t->htab || !t->tok || !t->tid)
        return -1;
    for (int i = 0; i < t->hcap; i++)
        t->htab[i].id = -1;

    while (1) {
        skip_ws(&p);
        if (*p == '}')
            break;
        if (*p == ',') {
            p++;
            continue;
        }
        char *s = json_str(&p);
        if (!s)
            return -1;
        skip_ws(&p);
        if (*p != ':') {
            free(s);
            return -1;
        }
        p++;
        skip_ws(&p);
        long id = strtol(p, (char **)&p, 10);
        if (t->ntok < 73448 * 3) {
            t->tok[t->ntok] = s;
            t->tid[t->ntok] = (int)id;
            tok_put(t, s, t->ntok);
            t->ntok++;
        } else {
            free(s);
        }
    }
    return 0;
}

static int parse_merges(VTok *t, const char *js)
{
    const char *p = strstr(js, "\"merges\"");
    if (!p)
        return -1;
    p = strchr(p, '[');
    if (!p)
        return -1;
    p++;

    int cap = 1;
    while (cap < 262144)
        cap <<= 1;
    t->mcap = cap;
    t->mtab = malloc((size_t)cap * sizeof *t->mtab);
    if (!t->mtab)
        return -1;
    for (int i = 0; i < cap; i++)
        t->mtab[i].rank = -1;

    while (1) {
        skip_ws(&p);
        if (*p == ']')
            break;
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '"') {
            /* merges podem vir como [a, b] em vez de "a b" */
            return -1;
        }
        char *s = json_str(&p);
        if (!s)
            return -1;
        char *sp = strchr(s, ' ');
        if (!sp) {
            free(s);
            continue;
        }
        *sp = '\0';
        int a = tok_find(t, s);
        int b = tok_find(t, sp + 1);
        if (a >= 0 && b >= 0)
            merge_put(t, a, b, t->nmrg);
        t->nmrg++;
        free(s);
    }
    return 0;
}

static int tok_load_json(VTok *t, const char *path, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "nao abriu %s", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        snprintf(err, errlen, "fseek");
        return -1;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        snprintf(err, errlen, "arquivo vazio");
        return -1;
    }
    rewind(f);
    char *js = malloc((size_t)sz + 1);
    if (!js) {
        fclose(f);
        snprintf(err, errlen, "sem memoria");
        return -1;
    }
    if (fread(js, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(js);
        snprintf(err, errlen, "leitura curta");
        return -1;
    }
    fclose(f);
    js[sz] = '\0';

    memset(t, 0, sizeof *t);
    if (parse_vocab(t, js) != 0) {
        free(js);
        snprintf(err, errlen, "header sem vocab");
        return -1;
    }
    if (parse_merges(t, js) != 0) {
        free(js);
        snprintf(err, errlen, "header sem merges");
        return -1;
    }
    free(js);
    t->unk = 0;
    return 0;
}

/* ---------------- normalizacao + BPE ---------------- */

static int is_cjk(unsigned cp)
{
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF);
}

static size_t utf8_cp(const char *s, unsigned *cp)
{
    const unsigned char *p = (const unsigned char *)s;
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0) {
        *cp = ((unsigned)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
        return 2;
    }
    if ((p[0] & 0xF0) == 0xE0) {
        *cp = ((unsigned)(p[0] & 0x0F) << 12) | ((unsigned)(p[1] & 0x3F) << 6) |
              (p[2] & 0x3F);
        return 3;
    }
    *cp = ((unsigned)(p[0] & 0x07) << 18) | ((unsigned)(p[1] & 0x3F) << 12) |
          ((unsigned)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    return 4;
}

static void sym_free(char **sym, int n)
{
    for (int i = 0; i < n; i++)
        free(sym[i]);
}

int vcp_tok_encode(const char *path, const char *text, int **out_ids, int *out_n,
                   char *err, size_t errlen)
{
    if (!g_tok_ready) {
        if (tok_load_json(&g_tok, path, err, errlen) != 0)
            return -1;
        g_tok_ready = 1;
    }
    const VTok *t = &g_tok;

    /* normalizer: prepend "▁" e troca ' ' por "▁" */
    size_t tlen = strlen(text);
    char *norm = malloc(tlen * 4 + 8);
    if (!norm) {
        snprintf(err, errlen, "sem memoria");
        return -1;
    }
    size_t o = 0;
    norm[o++] = (char)0xE2;
    norm[o++] = (char)0x96;
    norm[o++] = (char)0x81; /* ▁ */
    for (size_t i = 0; i < tlen; i++) {
        if (text[i] == ' ') {
            norm[o++] = (char)0xE2;
            norm[o++] = (char)0x96;
            norm[o++] = (char)0x81;
        } else {
            norm[o++] = text[i];
        }
    }
    norm[o] = '\0';

    /* simbolos iniciais: um por codepoint */
    int cap = (int)o + 8;
    char **sym = malloc((size_t)cap * sizeof(char *));
    if (!sym) {
        free(norm);
        snprintf(err, errlen, "sem memoria");
        return -1;
    }
    int ns = 0;
    const char *p = norm;
    while (*p) {
        unsigned cp;
        size_t len = utf8_cp(p, &cp);
        char *s = malloc(len + 1);
        if (!s) {
            sym_free(sym, ns);
            free(norm);
            snprintf(err, errlen, "sem memoria");
            return -1;
        }
        memcpy(s, p, len);
        s[len] = '\0';
        sym[ns++] = s;
        p += len;
    }
    free(norm);

    /* BPE: sempre aplica o par de menor rank */
    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        for (int i = 0; i + 1 < ns; i++) {
            int a = tok_find(t, sym[i]);
            int b = tok_find(t, sym[i + 1]);
            if (a < 0 || b < 0)
                continue;
            int r = merge_rank(t, a, b);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best = i;
            }
        }
        if (best < 0)
            break;
        int a = tok_find(t, sym[best]);
        int b = tok_find(t, sym[best + 1]);
        int newid = -1;
        {
            size_t l1 = strlen(sym[best]), l2 = strlen(sym[best + 1]);
            char *cat = malloc(l1 + l2 + 1);
            if (!cat) {
                sym_free(sym, ns);
                snprintf(err, errlen, "sem memoria");
                return -1;
            }
            memcpy(cat, sym[best], l1);
            memcpy(cat + l1, sym[best + 1], l2 + 1);
            newid = tok_find(t, cat);
            free(cat);
        }
        (void)a; (void)b;
        if (newid < 0)
            break;
        /* merge de todas as ocorrencias do par escolhido */
        int w = 0;
        for (int i = 0; i < ns; i++) {
            if (i + 1 < ns && tok_find(t, sym[i]) == a &&
                tok_find(t, sym[i + 1]) == b) {
                size_t l1 = strlen(sym[i]), l2 = strlen(sym[i + 1]);
                char *cat = malloc(l1 + l2 + 1);
                if (!cat) {
                    sym_free(sym, ns);
                    snprintf(err, errlen, "sem memoria");
                    return -1;
                }
                memcpy(cat, sym[i], l1);
                memcpy(cat + l1, sym[i + 1], l2 + 1);
                free(sym[i]);
                free(sym[i + 1]);
                sym[w++] = cat;
                i++;
            } else {
                sym[w++] = sym[i];
            }
        }
        ns = w;
    }

    /* ids + divisao de tokens CJK multi-caractere */
    int *ids = malloc((size_t)(ns * 4 + 8) * sizeof(int));
    if (!ids) {
        sym_free(sym, ns);
        snprintf(err, errlen, "sem memoria");
        return -1;
    }
    int ni = 0;
    for (int i = 0; i < ns; i++) {
        const char *s = sym[i];
        int has_pre = (strncmp(s, "\xE2\x96\x81", 3) == 0);
        const char *core = s + (has_pre ? 3 : 0);
        int ncp = 0, all_cjk = 1;
        const char *q = core;
        while (*q) {
            unsigned cp;
            size_t len = utf8_cp(q, &cp);
            if (!is_cjk(cp))
                all_cjk = 0;
            ncp++;
            q += len;
        }
        if (ncp >= 2 && all_cjk) {
            if (has_pre) {
                int id = tok_find(t, "\xE2\x96\x81");
                ids[ni++] = id >= 0 ? id : t->unk;
            }
            q = core;
            while (*q) {
                unsigned cp;
                size_t len = utf8_cp(q, &cp);
                char one[8];
                memcpy(one, q, len);
                one[len] = '\0';
                int id = tok_find(t, one);
                ids[ni++] = id >= 0 ? id : t->unk;
                q += len;
            }
        } else {
            int id = tok_find(t, s);
            ids[ni++] = id >= 0 ? id : t->unk;
        }
    }
    sym_free(sym, ns);

    *out_ids = ids;
    *out_n = ni;
    return 0;
}
