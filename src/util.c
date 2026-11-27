#define _GNU_SOURCE
#include "motor.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double motor_now(void)
{
    return gov_now();
}

/* ------------------------------------------------------------------ */
/* Buffer dinâmico                                                     */
/* ------------------------------------------------------------------ */
void buf_init(Buf *b, size_t cap)
{
    b->cap = cap ? cap : 256;
    b->len = 0;
    b->p = malloc(b->cap);
    if (b->p)
        b->p[0] = '\0';
}

static void buf_reserve(Buf *b, size_t extra)
{
    if (!b->p)
        return;
    if (b->len + extra + 1 <= b->cap)
        return;
    size_t want = b->cap;
    while (want < b->len + extra + 1)
        want *= 2;
    char *np = realloc(b->p, want);
    if (!np)
        return;
    b->p = np;
    b->cap = want;
}

void buf_add(Buf *b, const char *s)
{
    if (!b->p || !s)
        return;
    size_t n = strlen(s);
    buf_reserve(b, n);
    if (b->len + n + 1 > b->cap)
        return;
    memcpy(b->p + b->len, s, n + 1);
    b->len += n;
}

void buf_addf(Buf *b, const char *fmt, ...)
{
    if (!b->p)
        return;
    va_list ap;
    va_start(ap, fmt);
    char tmp[1024];
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    if ((size_t)n < sizeof tmp) {
        buf_add(b, tmp);
        return;
    }
    char *big = malloc((size_t)n + 1);
    if (!big)
        return;
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    buf_add(b, big);
    free(big);
}

char *buf_take(Buf *b)
{
    char *p = b->p;
    b->p = NULL;
    b->len = b->cap = 0;
    return p;
}

/* ------------------------------------------------------------------ */
/* JSON mínimo                                                         */
/* ------------------------------------------------------------------ */
static const char *skip_ws(const char *p)
{
    while (*p && isspace((unsigned char)*p))
        p++;
    return p;
}

int json_get_str(const char *json, const char *key, char *out, size_t outlen)
{
    if (!json || !key || !out || outlen == 0)
        return 0;
    out[0] = '\0';

    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t plen = strlen(pat);

    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        /* a chave pode aparecer dentro de outro valor; exige ':' depois */
        const char *q = skip_ws(p + plen);
        if (*q != ':') {
            p += plen;
            continue;
        }
        q = skip_ws(q + 1);
        if (*q != '"') {
            p += plen;
            continue;
        }
        q++;
        size_t n = 0;
        while (*q && *q != '"' && n + 1 < outlen) {
            if (*q == '\\' && q[1]) {
                q++;
                char c = *q;
                out[n++] = c == 'n' ? '\n' : (c == 't' ? '\t' : c);
                q++;
            } else {
                out[n++] = *q++;
            }
        }
        out[n] = '\0';
        return 1;
    }
    return 0;
}

long json_get_num(const char *json, const char *key, long fallback)
{
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = json ? strstr(json, pat) : NULL;
    if (!p)
        return fallback;
    p = skip_ws(p + strlen(pat));
    if (*p != ':')
        return fallback;
    p = skip_ws(p + 1);
    char *end = NULL;
    long v = strtol(p, &end, 10);
    return end == p ? fallback : v;
}

/* ------------------------------------------------------------------ */
/* WAV PCM16 mono                                                      */
/* ------------------------------------------------------------------ */
static void put_u16(unsigned char *p, unsigned v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
}

static void put_u32(unsigned char *p, unsigned long v)
{
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

long wav_write_silence(const char *path, int sample_rate, long frames)
{
    if (frames < 0 || sample_rate <= 0)
        return -1;

    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;

    const unsigned long data_bytes = (unsigned long)frames * 2UL;
    unsigned char hdr[44];
    memcpy(hdr, "RIFF", 4);
    put_u32(hdr + 4, data_bytes + 36UL);
    memcpy(hdr + 8, "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    put_u32(hdr + 16, 16UL);
    put_u16(hdr + 20, 1);
    put_u16(hdr + 22, 1);
    put_u32(hdr + 24, (unsigned long)sample_rate);
    put_u32(hdr + 28, (unsigned long)sample_rate * 2UL);
    put_u16(hdr + 32, 2);
    put_u16(hdr + 34, 16);
    memcpy(hdr + 36, "data", 4);
    put_u32(hdr + 40, data_bytes);

    if (fwrite(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fclose(f);
        return -1;
    }
    unsigned char zeros[4096];
    memset(zeros, 0, sizeof zeros);
    unsigned long left = data_bytes;
    while (left) {
        size_t n = left < sizeof zeros ? (size_t)left : sizeof zeros;
        if (fwrite(zeros, 1, n, f) != n) {
            fclose(f);
            return -1;
        }
        left -= n;
    }
    fclose(f);
    return frames;
}
