#define _GNU_SOURCE
#include "motor.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ------------------------------------------------------------------ */
/* .safetensors: 8 bytes LE com o tamanho do header, header JSON e      */
/* depois a area de dados contigua. Cada tensor tem dtype, shape e      */
/* data_offsets relativos ao inicio da area de dados.                   */
/* ------------------------------------------------------------------ */

static int dtype_code(const char *s, size_t n)
{
    if (n == 3 && !strncmp(s, "F32", 3)) return SAF_F32;
    if (n == 3 && !strncmp(s, "F16", 3)) return SAF_F16;
    if (n == 4 && !strncmp(s, "BF16", 4)) return SAF_BF16;
    return -1;
}

/* strstr limitado: procura needle em [b, b+len) */
static char *find_in(char *b, size_t len, const char *needle)
{
    size_t nl = strlen(needle);
    if (nl == 0 || len < nl)
        return NULL;
    for (size_t i = 0; i + nl <= len; i++)
        if (!memcmp(b + i, needle, nl))
            return b + i;
    return NULL;
}

int saf_load(SafIndex *ix, const char *path, char *err, size_t errlen)
{
    memset(ix, 0, sizeof *ix);
    ix->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errlen, "abrir %s: no such file", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        snprintf(err, errlen, "stat %s falhou", path);
        close(fd);
        return -1;
    }
    uint64_t hlen = 0;
    if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > 128ull * 1024 * 1024) {
        snprintf(err, errlen, "header invalido em %s", path);
        close(fd);
        return -1;
    }

    uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        snprintf(err, errlen, "mmap %s falhou", path);
        close(fd);
        return -1;
    }

    ix->fd = fd;
    ix->map = map;
    ix->size = (size_t)st.st_size;
    ix->path = strdup(path);
    ix->data_off = 8 + hlen;

    char *hdr = malloc((size_t)hlen + 1);
    if (!hdr) {
        snprintf(err, errlen, "sem memoria para o header");
        saf_free(ix);
        return -1;
    }
    memcpy(hdr, map + 8, (size_t)hlen);
    hdr[hlen] = '\0';

    uint64_t cap = 256;
    ix->t = calloc(cap, sizeof(SafTensor));
    if (!ix->t) {
        free(hdr);
        snprintf(err, errlen, "sem memoria para a tabela");
        saf_free(ix);
        return -1;
    }

    char *p = hdr, *end = hdr + hlen;
    while (p < end && *p != '{')
        p++;
    if (p >= end) {
        free(hdr);
        snprintf(err, errlen, "header sem objeto");
        saf_free(ix);
        return -1;
    }
    p++;

    while (p < end) {
        while (p < end && (*p == ' ' || *p == ',' || *p == '\n' ||
                           *p == '\r' || *p == '\t'))
            p++;
        if (p >= end || *p == '}')
            break;
        if (*p != '"') {
            p++;
            continue;
        }
        char *ks = ++p;
        while (p < end && *p != '"')
            p++;
        if (p >= end)
            break;
        size_t klen = (size_t)(p - ks);
        p++; /* fecha aspas */
        while (p < end && *p != ':')
            p++;
        if (p >= end)
            break;
        p++;
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\t'))
            p++;
        if (p >= end || *p != '{')
            continue;

        char *ob = p;
        int depth = 0;
        while (p < end) {
            if (*p == '{')
                depth++;
            else if (*p == '}') {
                depth--;
                if (depth == 0) {
                    p++;
                    break;
                }
            }
            p++;
        }
        size_t olen = (size_t)(p - ob);
        char saved = *p;
        *p = '\0';

        if (klen == 12 && !strncmp(ks, "__metadata__", 12)) {
            *p = saved;
            continue;
        }

        if (ix->n_t == cap) {
            cap *= 2;
            SafTensor *nt = realloc(ix->t, cap * sizeof(SafTensor));
            if (!nt) {
                *p = saved;
                free(hdr);
                snprintf(err, errlen, "sem memoria para %llu tensores",
                         (unsigned long long)ix->n_t);
                saf_free(ix);
                return -1;
            }
            ix->t = nt;
        }
        SafTensor *t = &ix->t[ix->n_t];
        memset(t, 0, sizeof *t);
        if (klen >= sizeof t->name)
            klen = sizeof t->name - 1;
        memcpy(t->name, ks, klen);

        char *d = find_in(ob, olen, "\"dtype\":\"");
        if (d) {
            char *ds = d + 9;
            char *de = memchr(ds, '"', olen - (size_t)(ds - ob));
            if (de)
                t->dtype = dtype_code(ds, (size_t)(de - ds));
        }

        char *sh = find_in(ob, olen, "\"shape\":[");
        if (sh) {
            char *q = sh + 9;
            while (q < ob + olen && *q != ']' && t->ndim < 4) {
                while (*q == ' ' || *q == ',')
                    q++;
                if (*q == ']')
                    break;
                t->dims[t->ndim++] = strtoull(q, &q, 10);
            }
        }

        char *of = find_in(ob, olen, "\"data_offsets\":[");
        if (of) {
            char *q = of + 16; /* "data_offsets":[ */
            uint64_t a = strtoull(q, &q, 10);
            while (*q == ' ' || *q == ',')
                q++;
            uint64_t b = strtoull(q, &q, 10);
            t->off = a;
            t->nbytes = b > a ? b - a : 0;
        } else {
            t->nbytes = 0;
        }

        *p = saved;
        if (t->nbytes)
            ix->n_t++;
    }

    free(hdr);
    if (ix->n_t == 0) {
        snprintf(err, errlen, "nenhum tensor no header");
        saf_free(ix);
        return -1;
    }
    return 0;
}

void saf_free(SafIndex *ix)
{
    if (!ix)
        return;
    if (ix->map && ix->map != MAP_FAILED) {
        munmap((void *)ix->map, ix->size);
        ix->map = NULL;
    }
    if (ix->fd >= 0) {
        close(ix->fd);
        ix->fd = -1;
    }
    free(ix->t);
    ix->t = NULL;
    ix->n_t = 0;
    free(ix->path);
    ix->path = NULL;
}

SafTensor *saf_find(SafIndex *ix, const char *name)
{
    for (uint64_t i = 0; i < ix->n_t; i++)
        if (!strcmp(ix->t[i].name, name))
            return &ix->t[i];
    return NULL;
}

const uint8_t *saf_data(const SafIndex *ix, const SafTensor *t)
{
    return ix->map + ix->data_off + t->off;
}

/* ------------------------------------------------------------------ */
/* Conversao para float                                                 */
/* ------------------------------------------------------------------ */

float saf_bf16_to_f32(uint16_t h)
{
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

float saf_half_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else { /* subnormal */
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

int saf_get_f32(const SafIndex *ix, const char *name, float **out, uint64_t *n,
                char *err, size_t errlen)
{
    SafIndex *m = (SafIndex *)ix;
    SafTensor *t = saf_find(m, name);
    if (!t) {
        snprintf(err, errlen, "tensor %s ausente", name);
        return -1;
    }
    uint64_t count = 1;
    for (int i = 0; i < t->ndim; i++)
        count *= t->dims[i];
    float *f = malloc((size_t)count * sizeof(float));
    if (!f) {
        snprintf(err, errlen, "sem memoria para %s", name);
        return -1;
    }
    const uint8_t *d = saf_data(ix, t);
    if (t->dtype == SAF_F32) {
        memcpy(f, d, (size_t)count * sizeof(float));
    } else if (t->dtype == SAF_BF16) {
        const uint16_t *h = (const uint16_t *)d;
        for (uint64_t i = 0; i < count; i++)
            f[i] = saf_bf16_to_f32(h[i]);
    } else if (t->dtype == SAF_F16) {
        const uint16_t *h = (const uint16_t *)d;
        for (uint64_t i = 0; i < count; i++)
            f[i] = saf_half_to_f32(h[i]);
    } else {
        free(f);
        snprintf(err, errlen, "%s: dtype %d nao suportado", name, t->dtype);
        return -1;
    }
    *out = f;
    if (n)
        *n = count;
    return 0;
}

const char *saf_dtype_name(uint32_t dtype)
{
    switch (dtype) {
    case SAF_F32:  return "F32";
    case SAF_F16:  return "F16";
    case SAF_BF16: return "BF16";
    default:       return "?";
    }
}
