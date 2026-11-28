/* ming_tok.c — F2b: tokenizer BPE do Ming em C (vocab 156.891, merges 156.635).
   Pre-tokenizer hand-coded do regex GPT-4 (contractions/word runs/digits/punct/newlines),
   ByteLevel byte→unicode, merge loop greedy por rank (hash idA,idB → rank,idMerged).
   Limitação documentada: normalizer NFC assumido no input; \p{L}/\p{N} cobrem
   ASCII + Latin-1 + Latin Extended-A (PT-BR completo). added_tokens por substring. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "motor.h"

typedef struct { char *s; uint32_t len; } TokStr;
typedef struct { uint32_t idA, idB, rank, idM; } TokMerge;

static TokStr *mt_vocab = NULL;        static uint32_t mt_n_vocab = 0;
static TokMerge *mt_merges = NULL;     static uint32_t mt_n_merges = 0;
static TokStr *mt_added = NULL;        static uint32_t *mt_added_id = NULL; static uint32_t mt_n_added = 0;
static TokStr *mt_bytemap = NULL;
static uint32_t *mt_hash = NULL;       static uint64_t mt_hash_cap = 0;  /* índice em mt_merges+1 */
static int mt_carregado = 0;
static void mt_vocab_hash_build(void);

static void mt_hash_build(void){
    mt_hash_cap = (uint64_t)mt_n_merges * 2 + 16;
    mt_hash = calloc(mt_hash_cap, sizeof(uint32_t));      /* 0 = vazio */
    for (uint32_t i = 0; i < mt_n_merges; i++) {
        uint64_t k = ((uint64_t)mt_merges[i].idA << 24) ^ mt_merges[i].idB;
        uint64_t j = k % mt_hash_cap;
        while (mt_hash[j]) j = (j + 1) % mt_hash_cap;
        mt_hash[j] = i + 1;
    }
}
/* retorna o merge (rank menor já resolvido pelo hash) para o par, ou -1 */
static long mt_hash_find(uint32_t idA, uint32_t idB){
    if (!mt_hash) return -1;
    uint64_t k = ((uint64_t)idA << 24) ^ idB;
    for (uint64_t j = k % mt_hash_cap; mt_hash[j]; j = (j + 1) % mt_hash_cap)
        if (mt_merges[mt_hash[j]-1].idA == idA && mt_merges[mt_hash[j]-1].idB == idB)
            return (long)(mt_hash[j]-1);
    return -1;
}

int ming_tok_load(const char *bin){
    FILE *f = fopen(bin, "rb");
    if (!f) { printf("ERR: %s\n", bin); return 1; }
    char magic[8]; fread(magic, 1, 7, f);
    if (memcmp(magic, "MINGTOK", 7)) { printf("ERR: magic\n"); fclose(f); return 1; }
    uint32_t ver; fread(&ver, 4, 1, f);
    fread(&mt_n_vocab, 4, 1, f);
    mt_vocab = calloc(mt_n_vocab, sizeof(TokStr));
    for (uint32_t i = 0; i < mt_n_vocab; i++) {
        uint32_t l; fread(&l, 4, 1, f);
        mt_vocab[i].len = l; mt_vocab[i].s = malloc(l+1);
        fread(mt_vocab[i].s, 1, l, f); mt_vocab[i].s[l] = 0;
    }
    fread(&mt_n_merges, 4, 1, f);
    mt_merges = calloc(mt_n_merges, sizeof(TokMerge));
    fread(mt_merges, sizeof(TokMerge), mt_n_merges, f);
    mt_hash_build();
    fread(&mt_n_added, 4, 1, f);
    mt_added = calloc(mt_n_added, sizeof(TokStr)); mt_added_id = calloc(mt_n_added, 4);
    for (uint32_t i = 0; i < mt_n_added; i++) {
        uint32_t l; fread(&mt_added_id[i], 4, 1, f); fread(&l, 4, 1, f);
        mt_added[i].len = l; mt_added[i].s = malloc(l+1);
        fread(mt_added[i].s, 1, l, f); mt_added[i].s[l] = 0;
    }
    uint32_t nbm; fread(&nbm, 4, 1, f);
    mt_bytemap = calloc(nbm, sizeof(TokStr));
    for (uint32_t i = 0; i < nbm; i++) {
        uint32_t l; fread(&l, 4, 1, f);
        mt_bytemap[i].len = l; mt_bytemap[i].s = malloc(l+1);
        fread(mt_bytemap[i].s, 1, l, f); mt_bytemap[i].s[l] = 0;
    }
    mt_vocab_hash_build();
    fclose(f); mt_carregado = 1;
    printf("[tok-ming] vocab %u | merges %u | added %u (bin %s)\n", mt_n_vocab, mt_n_merges, mt_n_added, bin);
    return 0;
}

/* ---- classes de caractere (pragmático: ASCII + Latin-1 + Latin Ext-A) ---- */
static long mt_utf8_next(const unsigned char *s, long i, long n, uint32_t *cp){
    unsigned char c = s[i];
    if (c < 0x80) { *cp = c; return i+1; }
    if ((c & 0xC0) == 0x80) { *cp = 0xFFFD; return i+1; }   /* continuação órfã: 1 byte */
    int len = (c&0xE0)==0xC0 ? 2 : (c&0xF0)==0xE0 ? 3 : (c&0xF8)==0xF0 ? 4 : 1;
    if (len == 0) { *cp = 0xFFFD; return i+1; }
    uint32_t v = c & (0xFF >> (len+1));
    for (int k = 1; k < len && i+k < n; k++) v = (v<<6) | (s[i+k] & 0x3F);
    *cp = v; return i+len;
}
static int mt_is_letter(uint32_t cp){
    return (cp>='A'&&cp<='Z') || (cp>='a'&&cp<='z') ||
           cp==0xAA||cp==0xBA||(cp>=0xC0&&cp<=0xFF&&cp!=0xD7&&cp!=0xF7) || (cp>=0x100&&cp<=0x17F) ||
           (cp>=0x1E00&&cp<=0x1EFF) || (cp>=0x370&&cp<=0x3FF) || (cp>=0x400&&cp<=0x4FF);
}
static int mt_is_digit(uint32_t cp){ return (cp>='0'&&cp<='9') || cp==0xB2||cp==0xB3||cp==0xB9; }
static int mt_is_space(uint32_t cp){ return cp==' '||cp=='\t'||cp=='\n'||cp=='\r'||cp==0x0B||cp==0x0C||cp==0xA0; }
static int mt_is_crlf(uint32_t cp){ return cp=='\n'||cp=='\r'; }

/* comprime (idA,idB) → idMerged repetidamente; ids[] em contexto */
static void mt_bpe(uint32_t *ids, int *nids){
    while (*nids >= 2) {
        long best = -1; uint32_t best_rank = 0xFFFFFFFFu; int best_pos = -1;
        for (int i = 0; i+1 < *nids; i++) {
            long m = mt_hash_find(ids[i], ids[i+1]);
            if (m >= 0 && mt_merges[m].rank < best_rank) { best_rank = mt_merges[m].rank; best = m; best_pos = i; }
        }
        if (best < 0) break;
        ids[best_pos] = mt_merges[best].idM;
        memmove(ids+best_pos+1, ids+best_pos+2, (size_t)(*nids-best_pos-2)*sizeof(uint32_t));
        (*nids)--;
    }
}


/* ---- hash string→id (para os 256 símbolos base e debug) ---- */
typedef struct { uint32_t id; uint32_t len; const char *s; int used; } mt_se;
static mt_se *mt_sh = NULL; static uint64_t mt_sh_cap = 0;
static uint64_t mt_fnv(const char *s, uint32_t len){
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}
static uint32_t mt_vocab_id(const char *s, uint32_t len){
    uint64_t j = mt_fnv(s, len) % mt_sh_cap;
    while (mt_sh[j].used) {
        if (mt_sh[j].len == len && memcmp(mt_sh[j].s, s, len) == 0) return mt_sh[j].id;
        j = (j+1) % mt_sh_cap;
    }
    return 0xFFFFFFFFu;
}
static void mt_vocab_hash_build(void){
    mt_sh_cap = (uint64_t)mt_n_vocab * 2 + 64;
    mt_sh = calloc(mt_sh_cap, sizeof(mt_se));
    for (uint32_t i = 0; i < mt_n_vocab; i++) {
        uint64_t j = mt_fnv(mt_vocab[i].s, mt_vocab[i].len) % mt_sh_cap;
        while (mt_sh[j].used) j = (j+1) % mt_sh_cap;
        mt_sh[j].used = 1; mt_sh[j].id = i; mt_sh[j].s = mt_vocab[i].s; mt_sh[j].len = mt_vocab[i].len;
    }
}

static uint32_t mt_byte_id[256]; static int mt_byte_pronto = 0;
static void mt_bytes_ids(void){
    for (int i = 0; i < 256; i++) mt_byte_id[i] = mt_vocab_id(mt_bytemap[i].s, mt_bytemap[i].len);
    mt_byte_pronto = 1;
}

/* ---- pre-tokenizer: regex GPT-4 hand-coded, retorno = tamanho do match ou 0 ---- */
static long mt_match(const unsigned char *s, long i, long n){
    uint32_t cp;
    long rem = n - i;
    /* alt 1: ' + (?i:[sdmt]|ll|ve|re) */
    if (s[i]=='\'' && rem >= 2){
        uint32_t c2; long j2 = mt_utf8_next(s, i+1, n, &c2);
        if (c2=='s'||c2=='S'||c2=='d'||c2=='D'||c2=='m'||c2=='M'||c2=='t'||c2=='T') return j2-i;
        if (j2 < n){
            uint32_t c3; long j3 = mt_utf8_next(s, j2, n, &c3);
            if ((c2=='l'||c2=='L')&&(c3=='l'||c3=='L')) return j3-i;
            if ((c2=='v'||c2=='V')&&(c3=='e'||c3=='E')) return j3-i;
            if ((c2=='r'||c2=='R')&&(c3=='e'||c3=='E')) return j3-i;
        }
    }
    /* alt 2: [^\r\n\p{L}\p{N}]?+\p{L}+  (possessive) */
    {
        long j = i; int took = 0;
        if (j < n){
            long jn = mt_utf8_next(s, j, n, &cp);
            if (!mt_is_crlf(cp) && !mt_is_letter(cp) && !mt_is_digit(cp)){ j = jn; took = 1; }
        }
        long k = j, last = -1;
        while (k < n){ long kn = mt_utf8_next(s, k, n, &cp); if (!mt_is_letter(cp)) break; last = kn; k = kn; }
        if (last >= 0) return last - i;
        /* possessive falhou → segue para as próximas alternativas (semântica regex crate) */
    }
    /* alt 3: \p{N} um dígito */
    {
        mt_utf8_next(s, i, n, &cp);
        if (mt_is_digit(cp)) { long jn = mt_utf8_next(s, i, n, &cp); return jn-i; }
    }
    /* alt 4: " ?[^\s\p{L}\p{N}]++[\r\n]* */
    {
        long j = i;
        if (j < n && s[j]==' '){
            uint32_t c2; long jn = mt_utf8_next(s, j, n, &c2);   /* jn = após o espaço */
            if (jn < n){
                uint32_t c3; long j3 = mt_utf8_next(s, jn, n, &c3);
                int punct3 = !mt_is_space(c3) && !mt_is_letter(c3) && !mt_is_digit(c3);
                if (punct3) j = jn;   /* casa; senão cai para whitespace alts */
            }
        }
        long k = j, last = -1;
        while (k < n){ long kn = mt_utf8_next(s, k, n, &cp); if (cp==' '||mt_is_space(cp)||mt_is_letter(cp)||mt_is_digit(cp)) break; last = kn; k = kn; }
        if (last < 0) goto ws;   /* alt 4 não casou → whitespace alts */
        k = last;
        while (k < n){ long kn = mt_utf8_next(s, k, n, &cp); if (!mt_is_crlf(cp)) break; k = kn; }
        return k - i;
    }
ws:{
    uint32_t wcp;
    long k = i, last_nl = -1;
    while (k < n){ long kn = mt_utf8_next(s, k, n, &wcp); if (!mt_is_space(wcp)) break; if (mt_is_crlf(wcp)) last_nl = kn; k = kn; }
    long run = k - i;
    if (run == 0) return 0;
    if (last_nl >= 0) return last_nl - i;        /* \s*[\r\n] */
    if (k >= n) return run;                       /* \s+(?!\S) — até o fim */
    return run;                                   /* \s+ */
    }
    /* alt 5+6+7: runs de whitespace — decidir com o último newline */
    {
        long k = i, last_nl = -1;
        while (k < n){ long kn = mt_utf8_next(s, k, n, &cp); if (!mt_is_space(cp)) break; if (mt_is_crlf(cp)) last_nl = kn; k = kn; }
        long run = k - i;
        if (run == 0) return 0;
        if (last_nl >= 0) return last_nl - i;        /* alt 5: \s*[\r\n] — termina no último newline */
        if (k >= n) return run;                       /* alt 6: \s+(?!\S) — até o fim */
        /* espaço simples seguido de texto: alt 7 casaria o run todo, mas o gap
           acima já separa; retorna o run (equivalente ao \s+ final) */
        return run;
    }
}

int ming_tok_encode(const char *text, uint32_t *out, int out_cap){
    if (!mt_carregado) return -1;
    if (!mt_byte_pronto) mt_bytes_ids();
    long n = (long)strlen(text), pos = 0; int nout = 0;
    while (pos < n && nout < out_cap) {
        /* added tokens: match mais longo na posição */
        long best_len = 0; uint32_t best_id = 0;
        for (uint32_t a = 0; a < mt_n_added; a++)
            if (mt_added[a].len && (long)mt_added[a].len <= n-pos &&
                memcmp(text+pos, mt_added[a].s, mt_added[a].len) == 0)
                if ((long)mt_added[a].len > best_len) { best_len = mt_added[a].len; best_id = mt_added_id[a]; }
        if (best_len) { out[nout++] = best_id; pos += best_len; continue; }
        long mlen = mt_match((const unsigned char*)text, pos, n);
        if (mlen == 0) {   /* gap: acha a próxima posição com match */
            long q = pos; uint32_t gcp;
            while (q < n && mt_match((const unsigned char*)text, q, n) == 0)
                q = mt_utf8_next((const unsigned char*)text, q, n, &gcp);
            if (q <= pos) q = pos + 1;
            mlen = (q < n ? q : n) - pos;
        }
        /* bytes do pre-token → ids base → BPE */
        fprintf(stderr, "[pt] match len=%ld\n", mlen);
        uint32_t ids[4096]; int k = 0;
        for (long b = pos; b < pos+mlen && k < 4096; b++)
            ids[k++] = mt_byte_id[(unsigned char)text[b]];
        mt_bpe(ids, &k);
        { {
            fprintf(stderr, "[dbg2] pós-BPE:"); for (int q = 0; q < k; q++) fprintf(stderr, " %u", ids[q]);
            fprintf(stderr, "\n"); } }
        for (int x = 0; x < k && nout < out_cap; x++) out[nout++] = ids[x];
        pos += mlen;
    }
    return nout;
}

int ming_tok_run(const char *home, const char *prompt){
    char path[1024];
    static const char *cand[] = { "%s/motor-c/tools/ming-tokenizer.bin",
                                  "%s/dev-projetos 3/BlueBookStudio/motor-c/tools/ming-tokenizer.bin", 0 };
    int ok = 1;
    for (int i = 0; cand[i] && ok; i++) {
        snprintf(path, sizeof path, cand[i], home);
        ok = ming_tok_load(path);
        if (ok) continue;
        break;
    }
    if (ok) return 1;
    static uint32_t ids[16384];
    int n = ming_tok_encode(prompt, ids, 16384);
    printf("{\"n\":%d,\"ids\":[", n);
    for (int i = 0; i < n; i++) printf("%s%u", i ? "," : "", ids[i]);
    printf("]}\n");
    return 0;
}
