#define _GNU_SOURCE
#include "motor.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

double gov_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static long meminfo_kb(const char *key)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f)
        return -1;
    char line[256];
    long value = -1;
    size_t klen = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, klen) == 0) {
            value = strtol(line + klen, NULL, 10);
            break;
        }
    }
    fclose(f);
    return value;
}

long gov_mem_available_mb(void)
{
    long kb = meminfo_kb("MemAvailable:");
    return kb < 0 ? -1 : kb / 1024;
}

long gov_mem_total_mb(void)
{
    long kb = meminfo_kb("MemTotal:");
    return kb < 0 ? -1 : kb / 1024;
}

long gov_self_rss_mb(void)
{
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f)
        return -1;
    long size = 0, resident = 0;
    int got = fscanf(f, "%ld %ld", &size, &resident);
    fclose(f);
    if (got != 2)
        return -1;
    long page_kb = sysconf(_SC_PAGESIZE) / 1024;
    return resident * page_kb / 1024;
}

/* Sonda a GPU via nvidia-smi, com cache de 1 s para não pesar. */
static int vram_probe(int *total_mb, int *free_mb)
{
    static double stamp = -1e9;
    static int cached_total = -1, cached_free = -1;
    double now = gov_now();

    if (now - stamp < 1.0) {
        *total_mb = cached_total;
        *free_mb = cached_free;
        return cached_total >= 0 ? 0 : -1;
    }
    stamp = now;

    FILE *p = popen("nvidia-smi --query-gpu=memory.total,memory.free "
                    "--format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) {
        cached_total = cached_free = -1;
        *total_mb = *free_mb = -1;
        return -1;
    }
    int t = -1, fr = -1;
    if (fscanf(p, "%d, %d", &t, &fr) != 2) {
        t = fr = -1;
    }
    pclose(p);
    cached_total = t;
    cached_free = fr;
    *total_mb = t;
    *free_mb = fr;
    return t >= 0 ? 0 : -1;
}

int gov_vram_total_mb(void)
{
    int t = -1, f = -1;
    vram_probe(&t, &f);
    return t;
}

int gov_vram_free_mb(void)
{
    int t = -1, f = -1;
    vram_probe(&t, &f);
    return f;
}

int gov_init(Gov *g, long ram_mb, long vram_mb, double disk_mbs)
{
    memset(g, 0, sizeof *g);
    g->ram_budget_mb = ram_mb;
    g->vram_budget_mb = vram_mb;
    g->disk_budget_mbs = disk_mbs;
    g->disk_tokens = disk_mbs > 0 ? disk_mbs * 1024.0 * 1024.0 : 0;
    g->disk_last_refill = gov_now();
    return 0;
}

/*
 * Regra dura: nunca aceitar trabalho que possa empurrar a máquina para swap
 * ou para um OOM do driver de vídeo. Quando não cabe, recusar com motivo —
 * quem chamou decide esperar, reduzir ou trocar de modelo.
 */
int gov_admit(Gov *g, long ram_mb, long vram_mb, char *why, size_t whylen)
{
    if (ram_mb > 0) {
        long avail = gov_mem_available_mb();
        if (avail < 0) {
            snprintf(why, whylen, "nao foi possivel ler /proc/meminfo");
            return -1;
        }
        long after = avail - g->ram_reserved_mb;
        if (ram_mb > after) {
            snprintf(why, whylen,
                     "RAM: pedido %ld MB, disponivel %ld MB, reservado %ld MB",
                     ram_mb, avail, g->ram_reserved_mb);
            return -1;
        }
        if (g->ram_budget_mb > 0) {
            long self = gov_self_rss_mb();
            if (self < 0)
                self = 0;
            if (self + g->ram_reserved_mb + ram_mb > g->ram_budget_mb) {
                snprintf(why, whylen,
                         "RAM: pedido %ld MB estoura o teto de %ld MB (rss %ld, reservado %ld)",
                         ram_mb, g->ram_budget_mb, self, g->ram_reserved_mb);
                return -1;
            }
        }
    }

    if (vram_mb > 0) {
        int avail = gov_vram_free_mb();
        if (avail < 0) {
            snprintf(why, whylen, "VRAM: nenhuma GPU visivel (nvidia-smi)");
            return -1;
        }
        int after = avail - (int)g->vram_reserved_mb;
        if (vram_mb > after) {
            snprintf(why, whylen,
                     "VRAM: pedido %ld MB, livre %d MB, reservado %ld MB",
                     vram_mb, avail, g->vram_reserved_mb);
            return -1;
        }
        if (g->vram_budget_mb > 0 &&
            g->vram_reserved_mb + vram_mb > g->vram_budget_mb) {
            snprintf(why, whylen,
                     "VRAM: pedido %ld MB estoura o teto de %ld MB",
                     vram_mb, g->vram_budget_mb);
            return -1;
        }
    }
    return 0;
}

void gov_reserve(Gov *g, long ram_mb, long vram_mb)
{
    if (ram_mb > 0)
        g->ram_reserved_mb += ram_mb;
    if (vram_mb > 0)
        g->vram_reserved_mb += vram_mb;
}

void gov_release(Gov *g, long ram_mb, long vram_mb)
{
    g->ram_reserved_mb -= ram_mb;
    if (g->ram_reserved_mb < 0)
        g->ram_reserved_mb = 0;
    g->vram_reserved_mb -= vram_mb;
    if (g->vram_reserved_mb < 0)
        g->vram_reserved_mb = 0;
}

/*
 * Balde de fichas: a leitura do disco nunca passa de disk_budget_mbs.
 * Se o pedido é maior que o balde, ele é servido em fatias.
 */
int gov_disk_charge(Gov *g, size_t bytes)
{
    if (g->disk_budget_mbs <= 0 || bytes == 0)
        return 0;

    const double rate = g->disk_budget_mbs * 1024.0 * 1024.0;
    const double cap = rate > 4.0 * 1024 * 1024 ? rate : 4.0 * 1024 * 1024;
    double want = (double)bytes;
    double spent_start = gov_now();

    while (want > 0) {
        double now = gov_now();
        g->disk_tokens += (now - g->disk_last_refill) * rate;
        g->disk_last_refill = now;
        if (g->disk_tokens > cap)
            g->disk_tokens = cap;

        if (g->disk_tokens <= 0) {
            double need = (want < cap ? want : cap) / rate + 0.001;
            struct timespec ts;
            ts.tv_sec = (time_t)need;
            ts.tv_nsec = (long)((need - (double)ts.tv_sec) * 1e9);
            nanosleep(&ts, NULL);
            continue;
        }
        double take = want < g->disk_tokens ? want : g->disk_tokens;
        g->disk_tokens -= take;
        want -= take;
    }

    if (g->disk_t0 <= 0)
        g->disk_t0 = spent_start;
    g->disk_bytes_total += bytes;
    return 0;
}
