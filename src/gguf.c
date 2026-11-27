#define _GNU_SOURCE
#include "motor.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* ------------------------------------------------------------------ */
/* Leitura do cabeçalho GGUF                                           */
/* ------------------------------------------------------------------ */

static int read_u32(FILE *f, uint32_t *v)
{
    return fread(v, sizeof *v, 1, f) == 1 ? 0 : -1;
}

static int read_u64(FILE *f, uint64_t *v)
{
    return fread(v, sizeof *v, 1, f) == 1 ? 0 : -1;
}

/* len == UINT64_MAX significa string nula. */
static int read_str(FILE *f, char *out, size_t cap)
{
    uint64_t n;
    if (read_u64(f, &n))
        return -1;
    if (n == UINT64_MAX)
        return -1;
    if (out && cap) {
        size_t take = n < cap - 1 ? (size_t)n : cap - 1;
        if (fread(out, 1, take, f) != take)
            return -1;
        if (n > take && fseeko(f, (off_t)(n - take), SEEK_CUR) != 0)
            return -1;
        out[take] = '\0';
    } else if (fseeko(f, (off_t)n, SEEK_CUR) != 0) {
        return -1;
    }
    return 0;
}

static int fixed_size(uint32_t t)
{
    switch (t) {
    case 0: case 1: case 7: return 1; /* u8, i8, bool  */
    case 2: case 3: return 2;         /* u16, i16      */
    case 4: case 5: case 6: return 4; /* u32, i32, f32 */
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static int skip_value(FILE *f, uint32_t t);

static int skip_array(FILE *f)
{
    uint32_t elem;
    uint64_t count;
    if (read_u32(f, &elem) || read_u64(f, &count))
        return -1;
    int fs = fixed_size(elem);
    if (fs)
        return fseeko(f, (off_t)(count * (uint64_t)fs), SEEK_CUR) == 0 ? 0 : -1;
    for (uint64_t i = 0; i < count; i++)
        if (skip_value(f, elem))
            return -1;
    return 0;
}

static int skip_value(FILE *f, uint32_t t)
{
    if (t == 8)                    /* string */
        return read_str(f, NULL, 0);
    if (t == 9)                    /* array  */
        return skip_array(f);
    int fs = fixed_size(t);
    if (!fs)
        return -1;
    return fseeko(f, (off_t)fs, SEEK_CUR) == 0 ? 0 : -1;
}

/* bytes por bloco e elementos por bloco, por tipo ggml. */
static void type_block(uint32_t t, uint64_t *bytes, uint64_t *elems)
{
    switch (t) {
    case 0:  *bytes = 4;   *elems = 1;   break; /* F32    */
    case 1:  *bytes = 2;   *elems = 1;   break; /* F16    */
    case 2:  *bytes = 18;  *elems = 32;  break; /* Q4_0   */
    case 3:  *bytes = 20;  *elems = 32;  break; /* Q4_1   */
    case 6:  *bytes = 22;  *elems = 32;  break; /* Q5_0   */
    case 7:  *bytes = 24;  *elems = 32;  break; /* Q5_1   */
    case 8:  *bytes = 34;  *elems = 32;  break; /* Q8_0   */
    case 9:  *bytes = 36;  *elems = 32;  break; /* Q8_1   */
    case 10: *bytes = 84;  *elems = 256; break; /* Q2_K   */
    case 11: *bytes = 110; *elems = 256; break; /* Q3_K   */
    case 12: *bytes = 144; *elems = 256; break; /* Q4_K   */
    case 13: *bytes = 176; *elems = 256; break; /* Q5_K   */
    case 14: *bytes = 210; *elems = 256; break; /* Q6_K   */
    case 15: *bytes = 292; *elems = 256; break; /* Q8_K   */
    case 16: *bytes = 66;  *elems = 256; break; /* IQ2_XXS*/
    case 17: *bytes = 74;  *elems = 256; break; /* IQ2_XS */
    case 18: *bytes = 98;  *elems = 256; break; /* IQ3_XXS*/
    case 19: *bytes = 50;  *elems = 256; break; /* IQ1_S  */
    case 20: *bytes = 18;  *elems = 32;  break; /* IQ4_NL */
    case 21: *bytes = 110; *elems = 256; break; /* IQ3_S  */
    case 22: *bytes = 82;  *elems = 256; break; /* IQ2_S  */
    case 23: *bytes = 136; *elems = 256; break; /* IQ4_XS */
    case 24: *bytes = 1;   *elems = 1;   break; /* I8     */
    case 25: *bytes = 2;   *elems = 1;   break; /* I16    */
    case 26: *bytes = 4;   *elems = 1;   break; /* I32    */
    case 27: *bytes = 8;   *elems = 1;   break; /* I64    */
    case 28: *bytes = 8;   *elems = 1;   break; /* F64    */
    case 29: *bytes = 56;  *elems = 256; break; /* IQ1_M  */
    case 30: *bytes = 2;   *elems = 1;   break; /* BF16   */
    default: *bytes = 0;   *elems = 0;   break;
    }
}

int gguf_load(GgufIndex *ix, const char *path, char *err, size_t errlen)
{
    memset(ix, 0, sizeof *ix);
    snprintf(ix->path, sizeof ix->path, "%s", path);

    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "abrir %s: %s", path, strerror(errno));
        return -1;
    }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        snprintf(err, errlen, "%s: assinatura GGUF ausente", path);
        fclose(f);
        return -1;
    }
    if (read_u32(f, &ix->version) || ix->version < 2 || ix->version > 3) {
        snprintf(err, errlen, "%s: versao GGUF %u nao suportada",
                 path, ix->version);
        fclose(f);
        return -1;
    }
    if (read_u64(f, &ix->n_tensors) || read_u64(f, &ix->n_kv)) {
        snprintf(err, errlen, "%s: cabecalho truncado", path);
        fclose(f);
        return -1;
    }
    if (ix->n_tensors == 0 || ix->n_tensors > MOTOR_MAX_TENSORS) {
        snprintf(err, errlen, "%s: contagem de tensores invalida (%llu)",
                 path, (unsigned long long)ix->n_tensors);
        fclose(f);
        return -1;
    }

    ix->tensors = calloc((size_t)ix->n_tensors, sizeof *ix->tensors);
    if (!ix->tensors) {
        snprintf(err, errlen, "sem memoria para o indice");
        fclose(f);
        return -1;
    }

    for (uint64_t i = 0; i < ix->n_kv; i++) {
        char key[160];
        uint32_t t;
        if (read_str(f, key, sizeof key) || read_u32(f, &t))
            goto truncado;

        if (t == 8 && (strcmp(key, "general.architecture") == 0 ||
                       strcmp(key, "general.name") == 0)) {
            int is_arch = strcmp(key, "general.architecture") == 0;
            char *dst = is_arch ? ix->arch : ix->name;
            size_t cap = is_arch ? sizeof ix->arch : sizeof ix->name;
            if (read_str(f, dst, cap))
                goto truncado;
        } else if (skip_value(f, t)) {
            goto truncado;
        }
    }

    for (uint64_t i = 0; i < ix->n_tensors; i++) {
        GgufTensor *tn = &ix->tensors[i];
        if (read_str(f, tn->name, sizeof tn->name) ||
            read_u32(f, &tn->n_dims) || tn->n_dims > 4)
            goto truncado;

        uint64_t elems = 1;
        for (uint32_t d = 0; d < tn->n_dims; d++) {
            if (read_u64(f, &tn->dims[d]))
                goto truncado;
            elems *= tn->dims[d];
        }
        if (read_u32(f, &tn->type) || read_u64(f, &tn->offset))
            goto truncado;

        uint64_t bb = 0, be = 0;
        type_block(tn->type, &bb, &be);
        tn->nbytes = (bb && be) ? (elems / be) * bb : 0;
    }

    off_t here = ftello(f);
    if (here < 0)
        goto truncado;
    uint64_t aligned = ((uint64_t)here + 31u) & ~(uint64_t)31u;
    ix->data_offset = aligned;

    if (fseeko(f, 0, SEEK_END) != 0)
        goto truncado;
    off_t end = ftello(f);
    if (end < 0)
        goto truncado;
    ix->file_size = (uint64_t)end;

    fclose(f);
    ix->ok = 1;
    return 0;

truncado:
    snprintf(err, errlen, "%s: arquivo truncado ou corrompido", path);
    fclose(f);
    gguf_free(ix);
    return -1;
}

void gguf_free(GgufIndex *ix)
{
    free(ix->tensors);
    ix->tensors = NULL;
    ix->ok = 0;
}

uint64_t gguf_data_bytes(const GgufIndex *ix)
{
    if (!ix->ok || ix->file_size < ix->data_offset)
        return 0;
    return ix->file_size - ix->data_offset;
}

/* ---------------- Dump dos metadados KV (hiperparâmetros) ---------------- */

static int read_scalar(FILE *f, uint32_t t, char *out, size_t cap)
{
    uint8_t buf[8];
    int fs = fixed_size(t);
    if (!fs)
        return -1;
    if (fread(buf, 1, (size_t)fs, f) != (size_t)fs)
        return -1;
    switch (t) {
    case 0: snprintf(out, cap, "%u", buf[0]); break;
    case 1: snprintf(out, cap, "%d", (int)(int8_t)buf[0]); break;
    case 2: { uint16_t v; memcpy(&v, buf, 2); snprintf(out, cap, "%u", v); } break;
    case 3: { int16_t v; memcpy(&v, buf, 2); snprintf(out, cap, "%d", v); } break;
    case 4: { uint32_t v; memcpy(&v, buf, 4); snprintf(out, cap, "%u", v); } break;
    case 5: { int32_t v; memcpy(&v, buf, 4); snprintf(out, cap, "%d", v); } break;
    case 6: { float v; memcpy(&v, buf, 4); snprintf(out, cap, "%.6g", v); } break;
    case 7: snprintf(out, cap, "%s", buf[0] ? "true" : "false"); break;
    case 10: { uint64_t v; memcpy(&v, buf, 8); snprintf(out, cap, "%llu", (unsigned long long)v); } break;
    case 11: { int64_t v; memcpy(&v, buf, 8); snprintf(out, cap, "%lld", (long long)v); } break;
    case 12: { double v; memcpy(&v, buf, 8); snprintf(out, cap, "%.8g", v); } break;
    default: snprintf(out, cap, "?"); break;
    }
    return 0;
}

void gguf_dump_kv(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("erro ao abrir %s\n", path);
        return;
    }
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
        read_u32(f, &ver) || read_u64(f, &nt) || read_u64(f, &nkv)) {
        printf("erro: cabecalho GGUF invalido em %s\n", path);
        fclose(f);
        return;
    }
    printf("arquivo: %s\nversion=%u  tensores=%llu  kv=%llu\n\n",
           path, ver, (unsigned long long)nt, (unsigned long long)nkv);

    for (uint64_t i = 0; i < nkv; i++) {
        char key[160];
        uint32_t t;
        if (read_str(f, key, sizeof key) || read_u32(f, &t))
            break;
        char val[256];
        if (t == 8) {
            if (read_str(f, val, sizeof val))
                break;
            printf("%-44s = \"%s\"\n", key, val);
        } else if (t == 9) {
            uint32_t et;
            uint64_t cnt;
            if (read_u32(f, &et) || read_u64(f, &cnt))
                break;
            printf("%-44s = [%llu x %s]", key, (unsigned long long)cnt,
                   ggml_type_name(et));
            int fsz = fixed_size(et);
            if (cnt <= 8 && fsz) {
                printf(" {");
                for (uint64_t k = 0; k < cnt; k++) {
                    char e[64];
                    if (read_scalar(f, et, e, sizeof e))
                        break;
                    printf("%s%s", k ? ", " : "", e);
                }
                printf("}");
            } else if (fsz) {
                fseeko(f, (off_t)(cnt * (uint64_t)fsz), SEEK_CUR);
            } else {
                for (uint64_t k = 0; k < cnt; k++)
                    if (skip_value(f, et))
                        break;
            }
            printf("\n");
        } else {
            if (read_scalar(f, t, val, sizeof val))
                break;
            printf("%-44s = %s\n", key, val);
        }
    }
    fclose(f);
}

/*
 * Lê a área de dados inteira em blocos de 1 MB, cobrando cada bloco do balde
 * de disco. Se o modelo não couber no teto de RAM, recusa em vez de estourar.
 */
int gguf_stream_load(const GgufIndex *ix, Gov *g, long ram_cap_mb,
                     uint8_t **buf, LoadReport *rep, char *err, size_t errlen)
{
    *buf = NULL;
    memset(rep, 0, sizeof *rep);

    uint64_t total = gguf_data_bytes(ix);
    if (total == 0) {
        snprintf(err, errlen, "modelo sem area de dados");
        return -1;
    }
    if (ram_cap_mb > 0 && total > (uint64_t)ram_cap_mb * 1024u * 1024u) {
        snprintf(err, errlen,
                 "modelo pede %llu MB de RAM, teto de %ld MB",
                 (unsigned long long)(total / (1024u * 1024u)), ram_cap_mb);
        return -1;
    }

    FILE *f = fopen(ix->path, "rb");
    if (!f) {
        snprintf(err, errlen, "reabrir %s: %s", ix->path, strerror(errno));
        return -1;
    }
    if (fseeko(f, (off_t)ix->data_offset, SEEK_SET) != 0) {
        snprintf(err, errlen, "posicionar em %s", ix->path);
        fclose(f);
        return -1;
    }

    uint8_t *mem = malloc((size_t)total);
    if (!mem) {
        snprintf(err, errlen, "sem memoria para %llu MB",
                 (unsigned long long)(total / (1024u * 1024u)));
        fclose(f);
        return -1;
    }

    const size_t chunk = 1u << 20;
    double t0 = gov_now();
    uint64_t done = 0;
    while (done < total) {
        size_t want = (size_t)((total - done) < chunk ? (total - done) : chunk);
        gov_disk_charge(g, want); /* bloqueia o quanto for preciso */
        size_t got = fread(mem + done, 1, want, f);
        if (got != want) {
            snprintf(err, errlen, "leitura curta em %s (%zu de %zu)",
                     ix->path, got, want);
            free(mem);
            fclose(f);
            return -1;
        }
        done += want;
    }
    double secs = gov_now() - t0;
    fclose(f);

    rep->bytes_total = total;
    rep->bytes_done = done;
    rep->secs = secs;
    rep->mbs = secs > 0 ? ((double)done / (1024.0 * 1024.0)) / secs : 0.0;

    *buf = mem;
    return 0;
}

/*
 * Colocação híbrida: enche a VRAM primeiro, o resto vai para a RAM e o que
 * passar do teto de RAM fica marcado para streaming de disco.
 */
int plan_hybrid(const GgufIndex *ix, long vram_mb, long ram_mb, Plan *out)
{
    memset(out, 0, sizeof *out);
    if (!ix->ok)
        return -1;

    uint64_t vram_cap = vram_mb > 0 ? (uint64_t)vram_mb * 1024u * 1024u : 0;
    uint64_t ram_cap = ram_mb > 0 ? (uint64_t)ram_mb * 1024u * 1024u : UINT64_MAX;

    for (uint64_t i = 0; i < ix->n_tensors; i++) {
        uint64_t n = ix->tensors[i].nbytes;
        if (n == 0)
            continue;
        if (out->vram_bytes + n <= vram_cap) {
            out->vram_bytes += n;
            out->n_gpu++;
        } else if (out->ram_bytes + n <= ram_cap) {
            out->ram_bytes += n;
            out->n_cpu++;
        } else {
            out->disk_bytes += n;
            out->n_stream++;
        }
    }
    return 0;
}
