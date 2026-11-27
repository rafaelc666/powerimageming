#define _GNU_SOURCE
#include "motor.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int store_open(Store *s, const char *path, long budget_mb, int cap_slots)
{
    memset(s, 0, sizeof *s);
    s->fd = -1;
    snprintf(s->path, sizeof s->path, "%s", path);
    s->budget_mb = budget_mb > 0 ? budget_mb : 256;
    s->cap_slots = cap_slots > 0 ? cap_slots : 512;

    s->slots = calloc((size_t)s->cap_slots, sizeof *s->slots);
    if (!s->slots)
        return -1;

    s->fd = open(path, O_RDONLY);
    if (s->fd < 0) {
        free(s->slots);
        s->slots = NULL;
        return -1;
    }
    return 0;
}

static void slot_drop(Store *s, int i)
{
    if (!s->slots[i].data)
        return;
    s->used_mb -=
        (long)((s->slots[i].nbytes + 1024u * 1024u - 1) / (1024u * 1024u));
    if (s->used_mb < 0)
        s->used_mb = 0;
    free(s->slots[i].data);
    s->slots[i].data = NULL;
    s->slots[i].nbytes = 0;
    s->slots[i].name[0] = '\0';
}

/* Despeja o tensor usado há mais tempo até caber o próximo. */
static int make_room(Store *s, uint64_t need_bytes)
{
    long need_mb = (long)((need_bytes + 1024u * 1024u - 1) / (1024u * 1024u));
    if (need_mb > s->budget_mb) {
        return -1;
    }
    while (s->used_mb + need_mb > s->budget_mb) {
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < s->n_slots; i++) {
            if (s->slots[i].data && s->slots[i].tick < oldest) {
                oldest = s->slots[i].tick;
                victim = i;
            }
        }
        if (victim < 0)
            break;
        slot_drop(s, victim);
    }
    return 0;
}

int store_get(Store *s, const GgufIndex *ix, const char *name, Gov *g,
              uint8_t **data, uint64_t *nbytes, char *err, size_t errlen)
{
    *data = NULL;
    *nbytes = 0;

    if (!s || s->fd < 0) {
        snprintf(err, errlen, "cache de tensores fechado");
        return -1;
    }

    const GgufTensor *tn = NULL;
    for (uint64_t i = 0; i < ix->n_tensors; i++) {
        if (strcmp(ix->tensors[i].name, name) == 0) {
            tn = &ix->tensors[i];
            break;
        }
    }
    if (!tn) {
        snprintf(err, errlen, "tensor '%s' nao existe no modelo", name);
        return -1;
    }
    if (tn->nbytes == 0) {
        snprintf(err, errlen, "tensor '%s' com tamanho desconhecido", name);
        return -1;
    }

    s->tick++;
    s->gets++;

    for (int i = 0; i < s->n_slots; i++) {
        if (s->slots[i].data && strcmp(s->slots[i].name, name) == 0) {
            s->slots[i].tick = s->tick;
            s->hits++;
            *data = s->slots[i].data;
            *nbytes = s->slots[i].nbytes;
            return 0;
        }
    }

    if (make_room(s, tn->nbytes) != 0) {
        snprintf(err, errlen,
                 "tensor de %llu MB nao cabe no teto de %ld MB",
                 (unsigned long long)(tn->nbytes / (1024u * 1024u)),
                 s->budget_mb);
        return -1;
    }

    if (s->n_slots >= s->cap_slots) {
        snprintf(err, errlen, "limite de %d tensores em cache", s->cap_slots);
        return -1;
    }

    uint8_t *mem = malloc((size_t)tn->nbytes);
    if (!mem) {
        snprintf(err, errlen, "sem memoria para %llu bytes",
                 (unsigned long long)tn->nbytes);
        return -1;
    }

    uint64_t done = 0;
    const size_t chunk = 1u << 20;
    while (done < tn->nbytes) {
        size_t want = (size_t)((tn->nbytes - done) < chunk ? (tn->nbytes - done) : chunk);
        gov_disk_charge(g, want);
        ssize_t got = pread(s->fd, mem + done, want,
                            (off_t)(ix->data_offset + tn->offset + done));
        if (got != (ssize_t)want) {
            snprintf(err, errlen, "leitura curta de '%s' (%zd de %zu)",
                     name, got, want);
            free(mem);
            return -1;
        }
        done += want;
    }

    s->misses++;
    s->bytes_read += tn->nbytes;

    StoreSlot *slot = &s->slots[s->n_slots++];
    snprintf(slot->name, sizeof slot->name, "%s", name);
    slot->nbytes = tn->nbytes;
    slot->data = mem;
    slot->tick = s->tick;

    s->used_mb += (long)((tn->nbytes + 1024u * 1024u - 1) / (1024u * 1024u));
    if (s->used_mb > s->peak_mb)
        s->peak_mb = s->used_mb;

    *data = mem;
    *nbytes = tn->nbytes;
    return 0;
}

void store_close(Store *s)
{
    if (!s)
        return;
    for (int i = 0; i < s->n_slots; i++)
        slot_drop(s, i);
    free(s->slots);
    s->slots = NULL;
    s->n_slots = 0;
    if (s->fd >= 0) {
        close(s->fd);
        s->fd = -1;
    }
}
