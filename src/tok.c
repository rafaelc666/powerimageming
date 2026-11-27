#define _GNU_SOURCE
#include "motor.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Tokenizador BPE byte-level (estilo GPT-2/Qwen), sem dependencias.
 *
 * Le do proprio GGUF:
 *   tokenizer.ggml.tokens      -> array de strings (vocabulario)
 *   tokenizer.ggml.token_type  -> array de u32
 *   tokenizer.ggml.merges      -> array de strings "esq dir"
 *   tokenizer.ggml.{bos,eos,padding}_token_id
 *
 * O texto e' convertido para o alfabeto byte-level do GPT-2 (cada byte vira
 * um caractere unicode), depois o BPE aplica os merges por rank. Decodificar
 * e' o caminho inverso.
 */

struct Tok {
    char    **str;
    uint8_t  *type;
    int       n;

    int      *ids;      /* tabela hash: id do token ou -1 */
    int       hcap;

    struct { uint64_t key; int32_t rank; int32_t res; } *mrg;
    int       mcap;

    int       byte_id[256];
    int       rev[512]; /* codepoint -> byte */
    int       bos, eos, pad;
};

/* ---------------- leitura binaria ---------------- */

static int rd(FILE *f, void *b, size_t n)
{
    return fread(b, 1, n, f) == n ? 0 : -1;
}
static int rd_u32(FILE *f, uint32_t *v) { return rd(f, v, 4); }
static int rd_u64(FILE *f, uint64_t *v) { return rd(f, v, 8); }

static int rd_str(FILE *f, char **out)
{
    uint64_t n;
    if (rd_u64(f, &n))
        return -1;
    if (n == UINT64_MAX) {
        *out = NULL;
        return 0;
    }
    char *s = malloc((size_t)n + 1);
    if (!s)
        return -1;
    if (n && rd(f, s, (size_t)n)) {
        free(s);
        return -1;
    }
    s[n] = '\0';
    *out = s;
    return 0;
}

static int fixed_size(uint32_t t)
{
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static int skip_value(FILE *f, uint32_t t)
{
    if (t == 8) {
        char *s = NULL;
        int rc = rd_str(f, &s);
        free(s);
        return rc;
    }
    if (t == 9) {
        uint32_t et;
        uint64_t cnt;
        if (rd_u32(f, &et) || rd_u64(f, &cnt))
            return -1;
        int fs = fixed_size(et);
        if (fs)
            return fseeko(f, (off_t)(cnt * (uint64_t)fs), SEEK_CUR) == 0 ? 0 : -1;
        for (uint64_t i = 0; i < cnt; i++)
            if (skip_value(f, et))
                return -1;
        return 0;
    }
    int fs = fixed_size(t);
    if (!fs)
        return -1;
    return fseeko(f, (off_t)fs, SEEK_CUR) == 0 ? 0 : -1;
}

/* ---------------- hash ---------------- */

static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ULL;
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}

static int tok_find(const Tok *t, const char *s)
{
    if (!t->hcap || !s)
        return -1;
    int mask = t->hcap - 1;
    int i = (int)(fnv(s) & (uint64_t)mask);
    for (int p = 0; p < t->hcap; p++) {
        int id = t->ids[i];
        if (id < 0)
            return -1;
        if (strcmp(t->str[id], s) == 0)
            return id;
        i = (i + 1) & mask;
    }
    return -1;
}

static void tok_hput(Tok *t, int id)
{
    int mask = t->hcap - 1;
    int i = (int)(fnv(t->str[id]) & (uint64_t)mask);
    while (t->ids[i] >= 0)
        i = (i + 1) & mask;
    t->ids[i] = id;
}

static int merge_find(const Tok *t, uint64_t key)
{
    int mask = t->mcap - 1;
    int i = (int)((key * 1099511628211ULL) & (uint64_t)mask);
    for (int p = 0; p < t->mcap; p++) {
        if (t->mrg[i].res < 0)
            return -1;
        if (t->mrg[i].key == key)
            return i;
        i = (i + 1) & mask;
    }
    return -1;
}

/* ---------------- carga ---------------- */

int tok_load(Tok **out, const char *path, char *err, size_t errlen)
{
    *out = NULL;
    Tok *t = calloc(1, sizeof *t);
    if (!t) {
        snprintf(err, errlen, "sem memoria para o tokenizador");
        return -1;
    }
    t->bos = t->eos = t->pad = -1;

    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "abrir %s: %s", path, strerror(errno));
        free(t);
        return -1;
    }

    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        rd_u32(f, &ver) || rd_u64(f, &nt) || rd_u64(f, &nkv)) {
        snprintf(err, errlen, "%s: cabecalho GGUF invalido", path);
        fclose(f);
        free(t);
        return -1;
    }

    int have_types = 0;
    for (uint64_t i = 0; i < nkv; i++) {
        char *key = NULL;
        uint32_t ty = 0;
        if (rd_str(f, &key) || rd_u32(f, &ty)) {
            free(key);
            goto trunc;
        }

        if (ty == 9 && strcmp(key, "tokenizer.ggml.tokens") == 0) {
            uint32_t et;
            uint64_t cnt;
            if (rd_u32(f, &et) || rd_u64(f, &cnt) || et != 8 || cnt == 0 ||
                cnt > (1u << 22))
                goto trunc;
            t->str = calloc((size_t)cnt, sizeof(char *));
            if (!t->str)
                goto trunc;
            t->n = (int)cnt;
            for (uint64_t k = 0; k < cnt; k++)
                if (rd_str(f, &t->str[k]))
                    goto trunc;
        } else if (ty == 9 && strcmp(key, "tokenizer.ggml.merges") == 0) {
            uint32_t et;
            uint64_t cnt;
            if (rd_u32(f, &et) || rd_u64(f, &cnt) || et != 8 ||
                cnt > (1u << 22))
                goto trunc;
            int cap = 1;
            while (cap < (int)cnt * 2 + 8)
                cap <<= 1;
            t->mrg = malloc((size_t)cap * sizeof *t->mrg);
            if (!t->mrg)
                goto trunc;
            for (int k = 0; k < cap; k++) {
                t->mrg[k].key = 0;
                t->mrg[k].rank = -1;
                t->mrg[k].res = -1;
            }
            t->mcap = cap;

            /* o hash de tokens precisa existir para resolver os merges */
            if (!t->hcap) {
                int hc = 1;
                while (hc < t->n * 2 + 8)
                    hc <<= 1;
                t->ids = malloc((size_t)hc * sizeof(int));
                if (!t->ids)
                    goto trunc;
                for (int k = 0; k < hc; k++)
                    t->ids[k] = -1;
                t->hcap = hc;
                for (int k = 0; k < t->n; k++)
                    tok_hput(t, k);
            }

            int next = 0;
            for (uint64_t k = 0; k < cnt; k++) {
                char *m = NULL;
                if (rd_str(f, &m))
                    goto trunc;
                if (m) {
                    char *sp = strchr(m, ' ');
                    if (sp) {
                        *sp = '\0';
                        int l = tok_find(t, m);
                        int r = tok_find(t, sp + 1);
                        int merged = tok_find(t, m); /* placeholder */
                        if (l >= 0 && r >= 0) {
                            /* id do token concatenado */
                            size_t ll = strlen(m), rl = strlen(sp + 1);
                            char *cat = malloc(ll + rl + 1);
                            if (cat) {
                                memcpy(cat, m, ll);
                                memcpy(cat + ll, sp + 1, rl);
                                cat[ll + rl] = '\0';
                                merged = tok_find(t, cat);
                                free(cat);
                            }
                            if (merged >= 0) {
                                uint64_t key = ((uint64_t)(uint32_t)l << 32) |
                                               (uint32_t)r;
                                int slot = (int)((key * 1099511628211ULL) &
                                                 (uint64_t)(t->mcap - 1));
                                while (t->mrg[slot].res >= 0)
                                    slot = (slot + 1) & (t->mcap - 1);
                                t->mrg[slot].key = key;
                                t->mrg[slot].rank = next;
                                t->mrg[slot].res = merged;
                            }
                        }
                    }
                    free(m);
                }
                next++;
            }
        } else if (ty == 9 && strcmp(key, "tokenizer.ggml.token_type") == 0) {
            uint32_t et;
            uint64_t cnt;
            if (rd_u32(f, &et) || rd_u64(f, &cnt) || cnt > (1u << 22))
                goto trunc;
            if (et != 4 && et != 5) {
                for (uint64_t k = 0; k < cnt; k++)
                    if (skip_value(f, et))
                        goto trunc;
            } else {
                t->type = malloc((size_t)cnt);
                if (!t->type)
                    goto trunc;
                for (uint64_t k = 0; k < cnt; k++) {
                    uint32_t v;
                    if (rd_u32(f, &v))
                        goto trunc;
                    t->type[k] = (uint8_t)v;
                }
                have_types = 1;
            }
        } else if (ty == 4 && strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            uint32_t v;
            if (rd_u32(f, &v))
                goto trunc;
            t->bos = (int)v;
        } else if (ty == 4 && strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            uint32_t v;
            if (rd_u32(f, &v))
                goto trunc;
            t->eos = (int)v;
        } else if (ty == 4 &&
                   strcmp(key, "tokenizer.ggml.padding_token_id") == 0) {
            uint32_t v;
            if (rd_u32(f, &v))
                goto trunc;
            t->pad = (int)v;
        } else if (skip_value(f, ty)) {
            free(key);
            goto trunc;
        }
        free(key);
    }
    fclose(f);
    f = NULL;

    if (!t->str || t->n <= 0) {
        snprintf(err, errlen, "%s: vocabulario ausente", path);
        tok_free(t);
        return -1;
    }
    (void)have_types;

    if (!t->hcap) {
        int hc = 1;
        while (hc < t->n * 2 + 8)
            hc <<= 1;
        t->ids = malloc((size_t)hc * sizeof(int));
        if (!t->ids) {
            snprintf(err, errlen, "sem memoria para o hash do vocabulario");
            tok_free(t);
            return -1;
        }
        for (int k = 0; k < hc; k++)
            t->ids[k] = -1;
        t->hcap = hc;
        for (int k = 0; k < t->n; k++)
            tok_hput(t, k);
    }

    /* alfabeto byte-level do GPT-2 -> id do token de 1 byte */
    {
        int bs[256], cs[256], nb = 0;
        for (int b = 33; b <= 126; b++) { bs[nb] = b; cs[nb] = b; nb++; }
        for (int b = 161; b <= 172; b++) { bs[nb] = b; cs[nb] = b; nb++; }
        for (int b = 174; b <= 255; b++) { bs[nb] = b; cs[nb] = b; nb++; }
        int allb[256], allc[256], na = nb, extra = 0;
        for (int i = 0; i < nb; i++) { allb[i] = bs[i]; allc[i] = cs[i]; }
        for (int b = 0; b < 256; b++) {
            int found = 0;
            for (int i = 0; i < nb; i++)
                if (bs[i] == b) { found = 1; break; }
            if (!found) {
                allb[na] = b;
                allc[na] = 256 + extra;
                extra++;
                na++;
            }
        }
        for (int i = 0; i < 512; i++)
            t->rev[i] = -1;
        int cp_of[256];
        for (int i = 0; i < na; i++) {
            if (allc[i] < 512)
                t->rev[allc[i]] = allb[i];
            cp_of[allb[i]] = allc[i];
        }
        for (int b = 0; b < 256; b++) {
            char u[4];
            int n = 0, cp = cp_of[b];
            if (cp < 0x80) {
                u[n++] = (char)cp;
            } else if (cp < 0x800) {
                u[n++] = (char)(0xC0 | (cp >> 6));
                u[n++] = (char)(0x80 | (cp & 0x3F));
            } else {
                u[n++] = (char)(0xE0 | (cp >> 12));
                u[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                u[n++] = (char)(0x80 | (cp & 0x3F));
            }
            u[n] = '\0';
            t->byte_id[b] = tok_find(t, u);
        }
    }

    *out = t;
    return 0;

trunc:
    snprintf(err, errlen, "%s: metadados do tokenizador truncados", path);
    if (f)
        fclose(f);
    tok_free(t);
    return -1;
}

void tok_free(Tok *t)
{
    if (!t)
        return;
    if (t->str) {
        for (int i = 0; i < t->n; i++)
            free(t->str[i]);
        free(t->str);
    }
    free(t->type);
    free(t->ids);
    free(t->mrg);
    free(t);
}

const char *tok_piece(const Tok *t, int id)
{
    if (!t || id < 0 || id >= t->n)
        return "";
    return t->str[id] ? t->str[id] : "";
}

int tok_eos(const Tok *t) { return t ? t->eos : -1; }

/* ---------------- encode ---------------- */

static int push_id(int **ids, int *n, int *cap, int id)
{
    if (*n >= *cap) {
        int nc = *cap ? *cap * 2 : 64;
        int *p = realloc(*ids, (size_t)nc * sizeof(int));
        if (!p)
            return -1;
        *ids = p;
        *cap = nc;
    }
    (*ids)[(*n)++] = id;
    return 0;
}

static int is_letter(unsigned char c)
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
}
static int is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int is_space(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
}
static int is_nl(unsigned char c) { return c == '\n' || c == '\r'; }

static int bpe_chunk(const Tok *t, const unsigned char *p, size_t len,
                     int **ids, int *n, int *cap)
{
    if (len == 0)
        return 0;
    int *sym = malloc(len * sizeof(int));
    if (!sym)
        return -1;
    size_t m = 0;
    for (size_t k = 0; k < len; k++) {
        int id = t->byte_id[p[k]];
        if (id < 0) {
            free(sym);
            return -1;
        }
        sym[m++] = id;
    }

    for (;;) {
        size_t best = SIZE_MAX;
        int best_rank = INT_MAX, best_res = -1;
        for (size_t k = 0; k + 1 < m; k++) {
            uint64_t key = ((uint64_t)(uint32_t)sym[k] << 32) |
                           (uint32_t)sym[k + 1];
            int e = merge_find(t, key);
            if (e >= 0 && t->mrg[e].rank < best_rank) {
                best_rank = t->mrg[e].rank;
                best = k;
                best_res = t->mrg[e].res;
            }
        }
        if (best == SIZE_MAX)
            break;
        sym[best] = best_res;
        memmove(&sym[best + 1], &sym[best + 2],
                (m - best - 2) * sizeof(int));
        m--;
    }

    int rc = 0;
    for (size_t k = 0; k < m; k++)
        if (push_id(ids, n, cap, sym[k])) { rc = -1; break; }
    free(sym);
    return rc;
}

int tok_encode(const Tok *t, const char *text, int *ids, int max_ids)
{
    if (!t || !text || !ids || max_ids <= 0)
        return -1;

    int *out = NULL;
    int n = 0, cap = 0;
    size_t i = 0, len = strlen(text);

    while (i < len) {
        unsigned char c = (unsigned char)text[i];
        size_t j = i;

        if (is_letter(c)) {
            while (j < len && is_letter((unsigned char)text[j]))
                j++;
        } else if (is_digit(c)) {
            j = i + 1;
        } else if (is_space(c)) {
            if (!is_nl(c) && i + 1 < len &&
                is_letter((unsigned char)text[i + 1])) {
                j = i + 1;
                while (j < len && is_letter((unsigned char)text[j]))
                    j++;
            } else if (!is_nl(c) && i + 1 < len &&
                       !is_space((unsigned char)text[i + 1])) {
                j = i + 2;
                while (j < len && !is_space((unsigned char)text[j]) &&
                       !is_letter((unsigned char)text[j]) &&
                       !is_digit((unsigned char)text[j]))
                    j++;
                while (j < len && is_nl((unsigned char)text[j]))
                    j++;
            } else {
                j = i;
                while (j < len && is_space((unsigned char)text[j]))
                    j++;
            }
        } else if (is_nl(c)) {
            j = i;
            while (j < len && is_space((unsigned char)text[j]))
                j++;
        } else {
            j = i;
            while (j < len && !is_space((unsigned char)text[j]) &&
                   !is_letter((unsigned char)text[j]) &&
                   !is_digit((unsigned char)text[j]))
                j++;
            while (j < len && is_nl((unsigned char)text[j]))
                j++;
        }
        if (j <= i)
            j = i + 1;
        if (bpe_chunk(t, (const unsigned char *)text + i, j - i, &out, &n,
                      &cap) != 0) {
            free(out);
            return -1;
        }
        i = j;
    }

    int take = n < max_ids ? n : max_ids;
    memcpy(ids, out, (size_t)take * sizeof(int));
    free(out);
    return take;
}

/* ---------------- decode ---------------- */

void tok_decode(const Tok *t, const int *ids, int n, Buf *out)
{
    if (!t || !out)
        return;
    for (int k = 0; k < n; k++) {
        int id = ids[k];
        if (id < 0 || id >= t->n)
            continue;
        const char *s = t->str[id];
        if (!s)
            continue;
        int ty = t->type ? t->type[id] : 1;

        if (ty == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x') {
            /* token de byte: "<0xNN>" */
            unsigned v = 0;
            if (sscanf(s, "<0x%2x>", &v) == 1) {
                char b = (char)v;
                buf_add(out, "");
                size_t l = out->len;
                (void)l;
                /* buf_add so' aceita string; escreve direto */
                if (out->len + 2 <= out->cap) {
                    out->p[out->len++] = b;
                    out->p[out->len] = '\0';
                }
                continue;
            }
        }
        if (ty == 3 || ty == 4) {
            buf_add(out, s);
            continue;
        }

        /* byte-level: cada codepoint unicode volta a ser um byte */
        const unsigned char *p = (const unsigned char *)s;
        while (*p) {
            int cp = 0, adv = 1;
            if (p[0] < 0x80) {
                cp = p[0];
            } else if ((p[0] & 0xE0) == 0xC0 && p[1]) {
                cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
                adv = 2;
            } else if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
                cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) |
                     (p[2] & 0x3F);
                adv = 3;
            } else if ((p[0] & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
                cp = -1;
                adv = 4;
            }
            if (cp >= 0 && cp < 512 && t->rev[cp] >= 0) {
                char b = (char)t->rev[cp];
                if (out->len + 2 <= out->cap) {
                    out->p[out->len++] = b;
                    out->p[out->len] = '\0';
                }
            } else {
                char tmp[5];
                memcpy(tmp, p, (size_t)adv);
                tmp[adv] = '\0';
                buf_add(out, tmp);
            }
            p += adv;
        }
    }
}
