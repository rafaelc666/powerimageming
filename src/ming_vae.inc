/* ==================================================================== */
/* M4 — decoder do VAE do Ming (Wan VAE, caminho imagem T=1).            */
/* Ground truth: trace real com hooks (tools/ming_vae_trace.py) + dumps  */
/* m4stage-*.bin. Grafo CONFIRMADO empiricamente:                        */
/*   conv2 1×1 16→16 · conv1 last-tap 16→384 · middle [res·attn·res] ·   */
/*   ups0-2 res384 · ups3 up2×+conv 384→192 · ups4 res 192→384(1×1) ·    */
/*   ups5,6 res384 · ups7 up2×+conv 384→192 · ups8-10 res192 ·           */
/*   ups11 up2×+conv 192→96 · ups12-14 res96 · head norm·silu·conv 96→4  */
/* (os Resamples PULAM time_conv/fold no caminho feat_cache=None;        */
/*  sem DupUp; convs kt=3 viram conv2d do ÚLTIMO tap — causal_zero).     */
/* ==================================================================== */

/* conv NHWC: x [HW][in], y [HW][out]; weight bf16 [out][in·kt·kh·kw] —
   extrai o ÚLTIMO tap temporal (kt>1) e roda im2col + matvec_tokens. */
static float *VAE_PAT = NULL; static long VAE_PAT_CAP = 0;
static uint16_t *VAE_W2D = NULL; static long VAE_W2D_CAP = 0;
static float VAE_BIAS[1152];

static void v_conv(const uint16_t *W, const uint16_t *bw, int in, int out,
                   int kt, int kh, int kw, int H, int Wd, const float *x, float *y) {
    long HW = (long)H * Wd, khkw = (long)kh * kw, row = in * khkw;
    const uint16_t *W2 = W;
    if (kt > 1) { /* de-intercala o último tap: [out][in·kh·kw] */
        long need = (long)out * row, srow = (long)in * kt * khkw;
        if (need > VAE_W2D_CAP) { uint16_t *np=(uint16_t*)realloc(VAE_W2D, need * 2); if(!np){ printf("ERR: realloc VAE_W2D\n"); exit(1); } VAE_W2D=np; VAE_W2D_CAP = need; }
        for (long o = 0; o < out; o++)
            for (long c = 0; c < in; c++)
                for (long i = 0; i < khkw; i++)
                    VAE_W2D[o * row + c * khkw + i] =
                        W[o * srow + c * kt * khkw + (kt - 1) * khkw + i];
        W2 = VAE_W2D;
    }
    long need = HW * row;
    if (need > VAE_PAT_CAP) { float *np=(float*)realloc(VAE_PAT, need * 4); if(!np){ printf("ERR: realloc VAE_PAT\n"); exit(1); } VAE_PAT=np; VAE_PAT_CAP = need; }
    float *src;
    if (kh == 1 && kw == 1) src = (float*)x;      /* 1×1: im2col é identidade */
    else {
        int pad = (kh == 3) ? 1 : 0;
        for (long p = 0; p < HW; p++) {
            int y = p / Wd, xx = p % Wd;
            float *pt = VAE_PAT + p * row;
            for (int ci = 0; ci < in; ci++)
                for (int ki = 0; ki < kh; ki++)
                    for (int kj = 0; kj < kw; kj++) {
                        int sy = y - pad + ki, sx = xx - pad + kj;
                        pt[ci * khkw + ki * kw + kj] =
                            (sy < 0 || sy >= H || sx < 0 || sx >= Wd) ? 0.0f
                            : x[((long)sy * Wd + sx) * in + ci];
                    }
        }
        src = VAE_PAT;
    }
    mg_vf(bw, out, VAE_BIAS);
    if (gpu_ok() && (kh == 1 || kh == 3)) {
        int pad = (kh == 3) ? 1 : 0;
        if (gpu_conv2d(y, x, H, Wd, in, out, W2, bw, kh, kw, pad) == 0) return;
    }
    mg_lin(W2, VAE_BIAS, out, row, src, HW, y);
}

/* RMS_norm do vae (F.normalize por pixel · sqrt(C) · gamma): */
static void v_rms(const float *x, const uint16_t *gw, int C, long HW, float *o) {
    static float g[384]; mg_vf(gw, C, g);
    for (long p = 0; p < HW; p++) {
        const float *xp = x + p * C;
        float ss = 0;
        for (int c = 0; c < C; c++) ss += xp[c] * xp[c];
        float r = sqrtf((float)C) / fmaxf(sqrtf(ss), 1e-12f);
        for (int c = 0; c < C; c++) o[p * C + c] = xp[c] * r * g[c];
    }
}
static void v_silu(float *x, long n) {
    for (long i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* ResidualBlock: norm→silu→conv→norm→silu→conv + shortcut (identity/1×1) */
static void v_res(SafIndex *ix, const char *base, int in, int out,
                  int H, int Wd, float *x, float *t1, float *t2) {
    long HW = (long)H * Wd;
    char nm[128];
    snprintf(nm, 128, "%s.residual.0.gamma", base);
    v_rms(x, mg_w(ix, nm), in, HW, t1);
    v_silu(t1, HW * in);
    snprintf(nm, 128, "%s.residual.2.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.residual.2.bias", base);
      v_conv(w, mg_w(ix, nm), in, out, 3, 3, 3, H, Wd, t1, t2); }
    snprintf(nm, 128, "%s.residual.3.gamma", base);
    v_rms(t2, mg_w(ix, nm), out, HW, t1);
    v_silu(t1, HW * out);
    snprintf(nm, 128, "%s.residual.6.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.residual.6.bias", base);
      v_conv(w, mg_w(ix, nm), out, out, 3, 3, 3, H, Wd, t1, t2); }
    if (in != out) {
        snprintf(nm, 128, "%s.shortcut.weight", base);
        { const uint16_t *w = mg_w(ix, nm);
          snprintf(nm, 128, "%s.shortcut.bias", base);
          v_conv(w, mg_w(ix, nm), in, out, 1, 1, 1, H, Wd, x, t1); }
        for (long i = 0; i < HW * out; i++) x[i] = t1[i] + t2[i];
    } else {
        for (long i = 0; i < HW * out; i++) x[i] += t2[i];
    }
}

/* atenção 1-cabeça: norm → to_qkv 1×1 → softmax(q·k/√C)·v → proj 1×1 → +x */
static void v_attn(SafIndex *ix, const char *base, int C, int H, int Wd,
                   float *x, float *t1, float *t2, float *t3) {
    long HW = (long)H * Wd;
    char nm[128];
    snprintf(nm, 128, "%s.norm.gamma", base);
    v_rms(x, mg_w(ix, nm), C, HW, t1);
    snprintf(nm, 128, "%s.to_qkv.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.to_qkv.bias", base);
      v_conv(w, mg_w(ix, nm), C, 3 * C, 1, 1, 1, H, Wd, t1, t3); }
    const float sc = 1.0f / sqrtf((float)C);
    static float *SROW = NULL; static long SROW_CAP = 0;
    if (HW > SROW_CAP) { float *np=(float*)realloc(SROW, SROW_CAP * sizeof(float)); if(!np){ printf("ERR: realloc SROW\n"); exit(1); } SROW=np; SROW_CAP = HW; }
    float *srow = SROW;
    for (long i = 0; i < HW; i++) {
        const float *qi = t3 + i * 3 * C;
        float mx = -1e30f;
        for (long j = 0; j < HW; j++) {
            const float *kj = t3 + j * 3 * C + C;
            float d = 0;
            for (int c = 0; c < C; c++) d += qi[c] * kj[c];
            d *= sc; srow[j] = d; if (d > mx) mx = d;
        }
        float Z = 0;
        for (long j = 0; j < HW; j++) { srow[j] = expf(srow[j] - mx); Z += srow[j]; }
        float *oi = t2 + i * C;
        for (int c = 0; c < C; c++) oi[c] = 0;
        for (long j = 0; j < HW; j++) {
            const float *vj = t3 + j * 3 * C + 2 * C;
            float p = srow[j] / Z;
            for (int c = 0; c < C; c++) oi[c] += p * vj[c];
        }
    }
    snprintf(nm, 128, "%s.proj.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.proj.bias", base);
      v_conv(w, mg_w(ix, nm), C, C, 1, 1, 1, H, Wd, t2, t1); }
    for (long i = 0; i < HW * C; i++) x[i] += t1[i];
}

/* Resample (feat_cache=None): upsample nearest-exact 2× fundido no im2col
   (origem do patch = (y2/2, x2/2)) → conv 3×3 (kt=1) → volta pro act */
static void v_resample(SafIndex *ix, const char *base, int C, int outC,
                       int H, int Wd, float *act, float *t1) {
    int H2 = H * 2, W2 = Wd * 2;
    char nm[128];
    snprintf(nm, 128, "%s.resample.1.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.resample.1.bias", base);
      long HW = (long)H2 * W2, row = C * 9;
      long need = HW * row;
      if (need > VAE_PAT_CAP) { float *np=(float*)realloc(VAE_PAT, need * 4); if(!np){ printf("ERR: realloc VAE_PAT\n"); exit(1); } VAE_PAT=np; VAE_PAT_CAP = need; }
      for (long p = 0; p < HW; p++) {
          int y = p / W2, xx = p % W2;
          float *pt = VAE_PAT + p * row;
          for (int ci = 0; ci < C; ci++)
              for (int ki = 0; ki < 3; ki++)
                  for (int kj = 0; kj < 3; kj++) {
                      /* tap na grade upsampled (y+ki-1) → input (y+ki-1)/2 */
                      int yy = y - 1 + ki, xxp = xx - 1 + kj;
                      float v = 0.0f;
                      if (yy >= 0 && xxp >= 0) {
                          int sy = yy / 2, sx = xxp / 2;
                          if (sy < H && sx < Wd)
                              v = act[((long)sy * Wd + sx) * C + ci];
                      }
                      pt[ci * 9 + ki * 3 + kj] = v;
                  }
      }
      mg_vf(mg_w(ix, nm), outC, VAE_BIAS);
      mg_lin(w, VAE_BIAS, outC, row, VAE_PAT, HW, t1); }
    memcpy(act, t1, (size_t)H2 * W2 * outC * sizeof(float));
}

/* compara ativação NHWC com dump torch NCHW [C][1][H][W] */
static void v_checa(const char *tools, const char *nome, const float *nhwc,
                    int C, int H, int Wd) {
    long HW = (long)H * Wd, n = HW * C;
    char pp[700];
    snprintf(pp, sizeof pp, "%s/m5stage-%s.bin", tools, nome);
    FILE *f = fopen(pp, "rb");
    if (!f) {
        snprintf(pp, sizeof pp, "%s/m4stage-%s.bin", tools, nome);
        f = fopen(pp, "rb");
    }
    if (!f) { printf("[M4] %-10s dump ausente (%s)\n", nome, pp); return; }
    float *ref = (float*)malloc(n * 4);
    if (fread(ref, 4, n, f) != (size_t)n) { printf("[M4] %s: leitura curta\n", nome); free(ref); return; }
    fclose(f);
    double sC = 0, sT = 0, dmax = 0, dsum = 0;
    for (long p = 0; p < HW; p++) {
        int y = p / Wd, xx = p % Wd;
        for (int c = 0; c < C; c++) {
            float t = ref[(long)c * HW + y * Wd + xx], v = nhwc[p * C + c];
            sC += (double)v * v; sT += (double)t * t;
            double d = fabs((double)t - v);
            if (d > dmax) dmax = d;
            dsum += d;
        }
    }
    printf("[M4] %-10s C %.4f | torch %.4f | desvio %.3f%% | maxdiff %.5f | media %.5f\n",
           nome, sqrt(sC), sqrt(sT),
           fabs(sqrt(sC) - sqrt(sT)) / sqrt(sT) * 100.0, dmax, dsum / n);
    free(ref);
}

/* PNG RGBA mínimo (zlib stored + CRC32) */
static unsigned int v_crc32(const unsigned char *b, long n) {
    static unsigned int tab[256]; static int tab_ok = 0;
    if (!tab_ok) {
        for (unsigned int i = 0; i < 256; i++) {
            unsigned int c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            tab[i] = c;
        }
        tab_ok = 1;
    }
    unsigned int c = 0xFFFFFFFFu;
    for (long i = 0; i < n; i++) c = tab[(c ^ b[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
static void v_w32(unsigned char *p, unsigned int v) {
    p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}
static void v_png(const char *path, const unsigned char *rgba, int W, int Hh) {
    long raw = (long)(W * 4 + 1) * Hh;
    unsigned char *r = (unsigned char*)malloc(raw);
    long rn = 0;
    for (int y = 0; y < Hh; y++) {        /* filtro none por linha */
        r[rn++] = 0;
        memcpy(r + rn, rgba + (long)y * W * 4, (size_t)W * 4);
        rn += (long)W * 4;
    }
    long nb = (raw + 65534) / 65535;      /* blocos stored de ≤65535 */
    unsigned char *z = (unsigned char*)malloc(raw + nb * 5 + 16);
    long zn = 0;
    z[zn++] = 0x78; z[zn++] = 0x01;
    for (long bi = 0, off = 0; bi < nb; bi++, off += 65535) {
        long L = raw - off; if (L > 65535) L = 65535;
        z[zn++] = (bi == nb - 1) ? 0x01 : 0x00;
        z[zn++] = L & 0xFF; z[zn++] = (L >> 8) & 0xFF;
        z[zn++] = (~L) & 0xFF; z[zn++] = ((~L) >> 8) & 0xFF;
        memcpy(z + zn, r + off, (size_t)L);
        zn += L;
    }
    /* adler32 sobre os dados DESCOMPRIMIDOS (RFC 1950) */
    unsigned int s1 = 1, s2 = 0;
    for (long i = 0; i < rn; i++) { s1 = (s1 + r[i]) % 65521; s2 = (s2 + s1) % 65521; }
    z[zn++] = s2 >> 8; z[zn++] = s2 & 0xFF; z[zn++] = s1 >> 8; z[zn++] = s1 & 0xFF;
    free(r);

    FILE *f = fopen(path, "wb");
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
    unsigned char ch[64];
    v_w32(ch, 13); fwrite(ch, 1, 4, f);
    memcpy(ch, "IHDR", 4);
    v_w32(ch + 4, W); v_w32(ch + 8, Hh);
    ch[12] = 8; ch[13] = 6; ch[14] = 0; ch[15] = 0; ch[16] = 0;
    v_w32(ch + 17, v_crc32(ch, 17));      /* CRC sobre "IHDR"+dados (17 bytes) */
    fwrite(ch, 1, 21, f);
    v_w32(ch, (unsigned int)zn); fwrite(ch, 1, 4, f);
    fwrite("IDAT", 1, 4, f);
    fwrite(z, 1, zn, f);
    { unsigned char *id = (unsigned char*)malloc(zn + 4);
      memcpy(id, "IDAT", 4); memcpy(id + 4, z, zn);
      v_w32(ch, v_crc32(id, zn + 4)); fwrite(ch, 1, 4, f);
      free(id); }
    v_w32(ch, 0); fwrite(ch, 1, 4, f);
    memcpy(ch, "IEND", 4);
    v_w32(ch + 4, v_crc32(ch, 4));
    fwrite(ch, 1, 8, f);
    fclose(f);
    free(z);
}

/* ============ M5 — ENCODER (imagem RGBA → mu → ref_frame) ============
   Espelho do decoder: conv1 kt3 4→96 · downsamples [res·res·down2×3
   (ZeroPad right/bottom + conv stride-2) · res c/ shortcut nas trocas] ·
   middle res·attn·res @384 · head norm(384)·silu·conv kt3 384→32 ·
   quant 1×1 32→32 · mu = canais 0..15 · ref_frame = mu × 8.0064.       */

/* conv 3×3 stride-2 com pad assimétrico do ZeroPad((0,1,0,1)):
   out (y,x) lê input (2y−1+ki, 2x−1+kj) com zero-pad (topo/esq via conv,
   dir/baixo via o pad explícito) */
static void v_conv_s2(const uint16_t *W, const uint16_t *bw, int in, int out,
                      int H, int Wd, const float *x, float *y) {
    int H2 = H / 2, W2 = Wd / 2;
    long HW = (long)H2 * W2, row = in * 9;
    long need = HW * row;
    if (need > VAE_PAT_CAP) { float *np=(float*)realloc(VAE_PAT, need * 4); if(!np){ printf("ERR: realloc VAE_PAT\n"); exit(1); } VAE_PAT=np; VAE_PAT_CAP = need; }
    for (long p = 0; p < HW; p++) {
        int y = p / W2, xx = p % W2;
        float *pt = VAE_PAT + p * row;
        for (int ci = 0; ci < in; ci++)
            for (int ki = 0; ki < 3; ki++)
                for (int kj = 0; kj < 3; kj++) {
                    int sy = 2 * y + ki, sx = 2 * xx + kj;
                    pt[ci * 9 + ki * 3 + kj] =
                        (sy >= H || sx >= Wd) ? 0.0f
                        : x[((long)sy * Wd + sx) * in + ci];
                }
    }
    mg_vf(bw, out, VAE_BIAS);
    mg_lin(W, VAE_BIAS, out, row, VAE_PAT, HW, y);
}

/* downsample3d p/ T=1 (feat_cache=None): SEM time_conv — o down2d puro */
static void v_dsample(SafIndex *ix, const char *base, int C,
                      int H, int Wd, float *act, float *t1) {
    char nm[128];
    snprintf(nm, 128, "%s.resample.1.weight", base);
    { const uint16_t *w = mg_w(ix, nm);
      snprintf(nm, 128, "%s.resample.1.bias", base);
      v_conv_s2(w, mg_w(ix, nm), C, C, H, Wd, act, t1); }
    memcpy(act, t1, (size_t)(H / 2) * (Wd / 2) * C * sizeof(float));
}

/* encode completo: x RGBA [4][H][W] CHW em [-1,1] → mu [16][H/8][W/8] CHW */
static int mg_vae_encode(SafIndex *ix, const char *tools,
                         float *img, int H, int Wd, float *mu, int verbose) {
    long HW = (long)H * Wd;
    float *act = (float*)malloc(HW * 96 * 4);
    float *t1  = (float*)malloc(HW * 96 * 4);
    float *t2  = (float*)malloc(HW * 384 * 4);
    float *t3  = (float*)malloc(4096 * 1152 * 4);   /* qkv da atenção @16×16 */
    long h = HW;
    for (long p = 0; p < h; p++)
        for (int c = 0; c < 4; c++) act[p * 4 + c] = img[(long)c * h + p];

    v_conv(mg_w(ix, "encoder.conv1.weight"), mg_w(ix, "encoder.conv1.bias"),
           4, 96, 3, 3, 3, H, Wd, act, t1);
    memcpy(act, t1, h * 96 * 4);
    if (verbose) v_checa(tools, "enc_conv1", act, 96, H, Wd);

    char nm[64], nb[64];
    for (int b = 0; b <= 1; b++) {          /* down0, down1: res 96 */
        snprintf(nm, 64, "encoder.downsamples.%d", b);
        v_res(ix, nm, 96, 96, H, Wd, act, t1, t2);
        snprintf(nb, 64, "down%d", b);
        if (verbose) v_checa(tools, nb, act, 96, H, Wd);
    }
    v_dsample(ix, "encoder.downsamples.2", 96, H, Wd, act, t1);   /* → /2 */
    { int H2 = H / 2; h = (long)H2 * (Wd / 2);
      if (verbose) v_checa(tools, "down2", act, 96, H2, Wd / 2); }

    v_res(ix, "encoder.downsamples.3", 96, 192, H / 2, Wd / 2, act, t1, t2);
    if (verbose) v_checa(tools, "down3", act, 192, H / 2, Wd / 2);
    v_res(ix, "encoder.downsamples.4", 192, 192, H / 2, Wd / 2, act, t1, t2);
    if (verbose) v_checa(tools, "down4", act, 192, H / 2, Wd / 2);
    v_dsample(ix, "encoder.downsamples.5", 192, H / 2, Wd / 2, act, t1);
    { int H4 = H / 4; if (verbose) v_checa(tools, "down5", act, 192, H4, Wd / 4); }

    v_res(ix, "encoder.downsamples.6", 192, 384, H / 4, Wd / 4, act, t1, t2);
    if (verbose) v_checa(tools, "down6", act, 384, H / 4, Wd / 4);
    v_res(ix, "encoder.downsamples.7", 384, 384, H / 4, Wd / 4, act, t1, t2);
    if (verbose) v_checa(tools, "down7", act, 384, H / 4, Wd / 4);
    v_dsample(ix, "encoder.downsamples.8", 384, H / 4, Wd / 4, act, t1);
    { int H8 = H / 8; if (verbose) v_checa(tools, "down8", act, 384, H8, Wd / 8); }

    v_res(ix, "encoder.downsamples.9", 384, 384, H / 8, Wd / 8, act, t1, t2);
    if (verbose) v_checa(tools, "down9", act, 384, H / 8, Wd / 8);
    v_res(ix, "encoder.downsamples.10", 384, 384, H / 8, Wd / 8, act, t1, t2);
    if (verbose) v_checa(tools, "down10", act, 384, H / 8, Wd / 8);

    v_res(ix, "encoder.middle.0", 384, 384, H / 8, Wd / 8, act, t1, t2);
    if (verbose) v_checa(tools, "encmiddle0", act, 384, H / 8, Wd / 8);
    v_attn(ix, "encoder.middle.1", 384, H / 8, Wd / 8, act, t1, t2, t3);
    if (verbose) v_checa(tools, "encmiddle1", act, 384, H / 8, Wd / 8);
    v_res(ix, "encoder.middle.2", 384, 384, H / 8, Wd / 8, act, t1, t2);
    if (verbose) v_checa(tools, "encmiddle2", act, 384, H / 8, Wd / 8);

    v_rms(act, mg_w(ix, "encoder.head.0.gamma"), 384, h, t1);
    v_silu(t1, h * 384);
    v_conv(mg_w(ix, "encoder.head.2.weight"), mg_w(ix, "encoder.head.2.bias"),
           384, 32, 3, 3, 3, H / 8, Wd / 8, t1, t2);
    v_conv(mg_w(ix, "conv1.weight"), mg_w(ix, "conv1.bias"),
           32, 32, 1, 1, 1, H / 8, Wd / 8, t2, t1);
    if (verbose) { v_checa(tools, "enc_head", t2, 32, H / 8, Wd / 8);
                   v_checa(tools, "quant_conv1", t1, 32, H / 8, Wd / 8); }

    /* mu = canais 0..15 (NHWC → CHW) */
    { long hw8 = (long)(H / 8) * (Wd / 8);
      for (int c = 0; c < 16; c++)
          for (long p = 0; p < hw8; p++)
              mu[(long)c * hw8 + p] = t1[p * 32 + c]; }
    free(act); free(t1); free(t2); free(t3);
    return 0;
}

#define MING_SCALE 8.0064f

static int mg_stage9(const char *home, const char *model_dir) {
    MingPaths P; ming_default_paths(&P, home, model_dir);
    char tools[700];
    { static const char *cand[] = {
          "%s/motor-c/tools", "%s/dev-projetos 3/BlueBookStudio/motor-c/tools", 0 };
      struct stat stt; int ok = 0;
      for (int i = 0; cand[i] && !ok; i++) {
          snprintf(tools, sizeof tools, cand[i], home);
          if (stat(tools, &stt) == 0) ok = 1;
      }
      if (!ok) { printf("ERR: motor-c/tools não achado a partir de %s\n", home); return 1; } }
    printf("[M5] VAE: %s\n", P.vae);
    SafIndex ix; char err[256];
    if (saf_load(&ix, P.vae, err, sizeof err) != 0) { printf("ERR: %s\n", err); return 1; }
    printf("[M5] tensores: %llu\n", (unsigned long long)ix.n_t);
    matvec_set_threads(8);

    static float img[4][128][128];
    { char ip[800]; snprintf(ip, sizeof ip, "%s/m5-input-image.bin", tools);
      FILE *f = fopen(ip, "rb");
      if (!f) { printf("ERR: %s\n", ip); return 1; }
      if (fread(img, 4, 4 * 128 * 128, f) != 4 * 128 * 128) { printf("ERR leitura\n"); return 1; }
      fclose(f); }

    static float mu[16][16][16];
    mg_vae_encode(&ix, tools, img[0][0], 128, 128, mu[0][0], 1);

    { char rp[800]; snprintf(rp, sizeof rp, "%s/m5-ref-latente-torch.bin", tools);
      FILE *f = fopen(rp, "rb");
      float *ref = (float*)malloc(16 * 16 * 16 * 4);
      if (fread(ref, 4, 16 * 16 * 16, f) != 16 * 16 * 16) { printf("ERR leitura\n"); return 1; }
      fclose(f);
      double sC = 0, sT = 0, dmax = 0, dsum = 0;
      long n = 16 * 16 * 16;
      for (long i = 0; i < n; i++) {
          sC += (double)mu[0][0][i] * mu[0][0][i];
          sT += (double)ref[i] * ref[i];
          double d = fabs((double)ref[i] - mu[0][0][i]);
          if (d > dmax) dmax = d;
          dsum += d;
      }
      printf("[M5] MU FINAL   C %.4f | torch %.4f | desvio %.3f%% | maxdiff %.5f | media %.5f\n",
             sqrt(sC), sqrt(sT), fabs(sqrt(sC) - sqrt(sT)) / sqrt(sT) * 100.0, dmax, dsum / n);
      free(ref);
    }
    { FILE *f = fopen("/tmp/m5-ref-c.bin", "wb");
      /* ref_frame = mu × 8.0064 (a convenção que entra no DiT) */
      float rr[16][16][16];
      for (int i = 0; i < 16 * 16 * 16; i++)
          ((float*)rr)[i] = ((float*)mu)[i] * MING_SCALE;
      fwrite(rr, 4, 16 * 16 * 16, f); fclose(f); }
    printf("[M5] ref_frame C (mu × 8.0064) em /tmp/m5-ref-c.bin\n");
    saf_free(&ix);
    return 0;
}

/* ============ v_decode: decode VAE completo (128x128) ============
   Recebe o index do VAE carregado + latente [16][16][16] (SEM scale) e
   produz: /tmp/m4-pixels-c.bin (float NCHW) + rgb RGBA (malloc). */
static int v_decode(SafIndex *ix, const char *tools, float lat[16][16][16],
                    unsigned char **rgb_out, int *W_out, int *H_out){
    /* buffers NHWC (máx: 16384 px × 384 canais) */
    float *act = (float*)malloc(16384 * 384 * 4);
    float *t1  = (float*)malloc(16384 * 384 * 4);
    float *t2  = (float*)malloc(16384 * 384 * 4);
    float *t3  = (float*)malloc(4096 * 1152 * 4);
    long HW = 256;

    /* latente NCHW→NHWC + conv2 1×1 16→16 */
    for (long p = 0; p < HW; p++)
        for (int c = 0; c < 16; c++) act[p * 16 + c] = lat[c][p / 16][p % 16];
    v_conv(mg_w(ix, "conv2.weight"), mg_w(ix, "conv2.bias"), 16, 16, 1, 1, 1, 16, 16, act, t1);
    memcpy(act, t1, HW * 16 * 4);
    v_checa(tools, "conv2", act, 16, 16, 16);

    /* conv1 16→384 (kt=3, last tap) */
    v_conv(mg_w(ix, "decoder.conv1.weight"), mg_w(ix, "decoder.conv1.bias"),
           16, 384, 3, 3, 3, 16, 16, act, t1);
    memcpy(act, t1, HW * 384 * 4);
    v_checa(tools, "dec_conv1", act, 384, 16, 16);

    v_res(ix, "decoder.middle.0", 384, 384, 16, 16, act, t1, t2);
    v_checa(tools, "middle0", act, 384, 16, 16);
    v_attn(ix, "decoder.middle.1", 384, 16, 16, act, t1, t2, t3);
    v_checa(tools, "middle1", act, 384, 16, 16);
    v_res(ix, "decoder.middle.2", 384, 384, 16, 16, act, t1, t2);
    v_checa(tools, "middle2", act, 384, 16, 16);

    char nm[64];
    for (int b = 0; b <= 2; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 384, 384, 16, 16, act, t1, t2);
        snprintf(nm, 64, "ups%d", b);
        v_checa(tools, nm, act, 384, 16, 16);
    }
    v_resample(ix, "decoder.upsamples.3", 384, 192, 16, 16, act, t1);
    HW = 1024;
    v_checa(tools, "ups3", act, 192, 32, 32);

    v_res(ix, "decoder.upsamples.4", 192, 384, 32, 32, act, t1, t2);
    v_checa(tools, "ups4", act, 384, 32, 32);
    for (int b = 5; b <= 6; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 384, 384, 32, 32, act, t1, t2);
        snprintf(nm, 64, "ups%d", b);
        v_checa(tools, nm, act, 384, 32, 32);
    }
    v_resample(ix, "decoder.upsamples.7", 384, 192, 32, 32, act, t1);
    HW = 4096;
    v_checa(tools, "ups7", act, 192, 64, 64);
    for (int b = 8; b <= 10; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 192, 192, 64, 64, act, t1, t2);
        snprintf(nm, 64, "ups%d", b);
        v_checa(tools, nm, act, 192, 64, 64);
    }
    v_resample(ix, "decoder.upsamples.11", 192, 96, 64, 64, act, t1);
    HW = 16384;
    v_checa(tools, "ups11", act, 96, 128, 128);
    for (int b = 12; b <= 14; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 96, 96, 128, 128, act, t1, t2);
        snprintf(nm, 64, "ups%d", b);
        v_checa(tools, nm, act, 96, 128, 128);
    }

    /* head: norm(96) → silu → conv 96→4 (kt=3) */
    v_rms(act, mg_w(ix, "decoder.head.0.gamma"), 96, HW, t1);
    v_silu(t1, HW * 96);
    v_conv(mg_w(ix, "decoder.head.2.weight"), mg_w(ix, "decoder.head.2.bias"),
           96, 4, 3, 3, 3, 128, 128, t1, t2);

    /* NHWC→NCHW + comparação final */
    static float px[4][128][128];
    for (int c = 0; c < 4; c++)
        for (long p = 0; p < HW; p++)
            px[c][p / 128][p % 128] = t2[p * 4 + c];
    { char pp[800]; snprintf(pp, sizeof pp, "%s/m4-pixels-torch.bin", tools);
      FILE *f = fopen(pp, "rb");
      if (!f) { printf("ERR: %s\n", pp); return 1; }
      float *ref = (float*)malloc(4 * 128 * 128 * 4);
      if (fread(ref, 4, 4 * 128 * 128, f) != 4 * 128 * 128) { printf("ERR leitura\n"); return 1; }
      fclose(f);
      double sC = 0, sT = 0, dmax = 0, dsum = 0;
      long n = (long)4 * 128 * 128;
      const float *pv = px[0][0];
      for (long i = 0; i < n; i++) {
          sC += (double)pv[i] * pv[i]; sT += (double)ref[i] * ref[i];
          double d = fabs((double)ref[i] - pv[i]);
          if (d > dmax) dmax = d;
          dsum += d;
      }
      printf("[M4] FINAL      C %.4f | torch %.4f | desvio %.3f%% | maxdiff %.5f | media %.5f\n",
             sqrt(sC), sqrt(sT), fabs(sqrt(sC) - sqrt(sT)) / sqrt(sT) * 100.0, dmax, dsum / n);
      free(ref);
    }
    { FILE *f = fopen("/tmp/m4-pixels-c.bin", "wb");
      fwrite(px, 4, 4 * 128 * 128, f); fclose(f); }
    { unsigned char *rgb = (unsigned char*)malloc(128 * 128 * 4);
      for (long i = 0; i < 128 * 128; i++)
          for (int c = 0; c < 4; c++) {
              float v = px[c][i / 128][i % 128];
              rgb[i * 4 + c] = (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
          }
      v_png("/tmp/m4-c-preview.png", rgb, 128, 128);
      free(rgb); }

    {
        unsigned char *rgb = (unsigned char*)malloc(128 * 128 * 4);
        for (long i = 0; i < 128 * 128; i++)
            for (int c = 0; c < 4; c++) {
                float v = px[c][i / 128][i % 128];
                rgb[i * 4 + c] = (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
            }
        *rgb_out = rgb; *W_out = 128; *H_out = 128;
    }
    free(act); free(t1); free(t2); free(t3);
    return 0;
}

/* ============ v_decode_full: decode VAE em resolução arbitrária ============
   Mesmo grafo do v_decode, porém parametrizado pelo latente LH×LW:
   conv2 1×1 16→16 · conv1 16→384 · middle @LH×LW · ups0-2 @LH×LW ·
   ups3 →2× · ups4-6 · ups7 →2× · ups8-10 · ups11 →2× · ups12-14 ·
   head @8LH×8LW → saída 8LH×8LW. lat: [16][LH][LW] planar (SEM scale). */
static int v_decode_full(SafIndex *ix, const char *tools, const float *lat,
                         int LH, int LW,
                         unsigned char **rgb_out, int *W_out, int *H_out){
    (void)tools;
    long HW = (long)LH * LW;
    long HW_MAX = (long)(8 * LH) * (8 * LW);   /* tamanho final após upsamples */
    float *act = (float*)malloc(HW_MAX * 384 * sizeof(float));
    float *t1  = (float*)malloc(HW_MAX * 384 * sizeof(float));
    float *t2  = (float*)malloc(HW_MAX * 384 * sizeof(float));
    float *t3  = (float*)malloc(HW * 1152 * sizeof(float));  /* qkv da atenção @LH×LW */
    if (!act || !t1 || !t2 || !t3) { printf("ERR: malloc VAE full\n"); return 1; }

    for (long p = 0; p < HW; p++)
        for (int c = 0; c < 16; c++) act[p * 16 + c] = lat[(long)c * HW + p];
    v_conv(mg_w(ix, "conv2.weight"), mg_w(ix, "conv2.bias"), 16, 16, 1, 1, 1, LH, LW, act, t1);
    memcpy(act, t1, HW * 16 * 4);
    v_conv(mg_w(ix, "decoder.conv1.weight"), mg_w(ix, "decoder.conv1.bias"),
           16, 384, 3, 3, 3, LH, LW, act, t1);
    memcpy(act, t1, HW * 384 * 4);

    v_res(ix, "decoder.middle.0", 384, 384, LH, LW, act, t1, t2);
    v_attn(ix, "decoder.middle.1", 384, LH, LW, act, t1, t2, t3);
    v_res(ix, "decoder.middle.2", 384, 384, LH, LW, act, t1, t2);

    int H = LH, Wd = LW;
    char nm[64];
    for (int b = 0; b <= 2; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 384, 384, H, Wd, act, t1, t2);
    }
    v_resample(ix, "decoder.upsamples.3", 384, 192, H, Wd, act, t1); H *= 2; Wd *= 2;
    v_res(ix, "decoder.upsamples.4", 192, 384, H, Wd, act, t1, t2);
    for (int b = 5; b <= 6; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 384, 384, H, Wd, act, t1, t2);
    }
    v_resample(ix, "decoder.upsamples.7", 384, 192, H, Wd, act, t1); H *= 2; Wd *= 2;
    for (int b = 8; b <= 10; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 192, 192, H, Wd, act, t1, t2);
    }
    v_resample(ix, "decoder.upsamples.11", 192, 96, H, Wd, act, t1); H *= 2; Wd *= 2;
    for (int b = 12; b <= 14; b++) {
        snprintf(nm, 64, "decoder.upsamples.%d", b);
        v_res(ix, nm, 96, 96, H, Wd, act, t1, t2);
    }

    long HWf = (long)H * Wd;
    v_rms(act, mg_w(ix, "decoder.head.0.gamma"), 96, HWf, t1);
    v_silu(t1, HWf * 96);
    v_conv(mg_w(ix, "decoder.head.2.weight"), mg_w(ix, "decoder.head.2.bias"),
           96, 4, 3, 3, 3, H, Wd, t1, t2);

    unsigned char *rgb = (unsigned char*)malloc((size_t)HWf * 4);
    for (long p = 0; p < HWf; p++)
        for (int c = 0; c < 4; c++) {
            float v = t2[p * 4 + c];
            rgb[p * 4 + c] = (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
        }
    free(act); free(t1); free(t2); free(t3);
    *rgb_out = rgb; *W_out = H; *H_out = Wd;
    return 0;
}

static int mg_stage8(const char *home, const char *model_dir) {
    MingPaths P; ming_default_paths(&P, home, model_dir);
    char tools[700];
    { static const char *cand[] = {
          "%s/motor-c/tools", "%s/dev-projetos 3/BlueBookStudio/motor-c/tools", 0 };
      struct stat stt; int ok = 0;
      for (int i = 0; cand[i] && !ok; i++) {
          snprintf(tools, sizeof tools, cand[i], home);
          if (stat(tools, &stt) == 0) ok = 1;
      }
      if (!ok) { printf("ERR: motor-c/tools não achado a partir de %s\n", home); return 1; } }
    printf("[M4] VAE: %s\n", P.vae);
    SafIndex ix; char err[256];
    if (saf_load(&ix, P.vae, err, sizeof err) != 0) { printf("ERR: %s\n", err); return 1; }
    printf("[M4] tensores: %llu\n", (unsigned long long)ix.n_t);
    matvec_set_threads(8);

    static float lat[16][16][16];
    { char lp[800]; snprintf(lp, sizeof lp, "%s/m3-latente-torch.bin", tools);
      FILE *f = fopen(lp, "rb");
      if (!f) { printf("ERR: %s\n", lp); return 1; }
      if (fread(lat, 4, 16 * 16 * 16, f) != 16 * 16 * 16) { printf("ERR leitura\n"); return 1; }
      fclose(f); }

    unsigned char *rgb = NULL; int W = 0, H = 0;
    if (v_decode(&ix, tools, lat, &rgb, &W, &H) != 0) { printf("ERR: v_decode\n"); return 1; }
    { /* comparação final (mesma do M4) */
      char pp[800]; snprintf(pp, sizeof pp, "%s/m4-pixels-torch.bin", tools);
      FILE *f = fopen(pp, "rb");
      if (!f) { printf("ERR: %s\n", pp); return 1; }
      float *ref = (float*)malloc(4 * 128 * 128 * 4);
      if (fread(ref, 4, 4 * 128 * 128, f) != 4 * 128 * 128) { printf("ERR leitura\n"); return 1; }
      fclose(f);
      float px[4][128][128]; FILE *fc = fopen("/tmp/m4-pixels-c.bin", "rb");
      if (!fc) { printf("ERR: m4-pixels-c.bin\n"); return 1; }
      if (fread(px, 4, 4 * 128 * 128, fc) != 4 * 128 * 128) { printf("ERR leitura c\n"); return 1; }
      fclose(fc);
      double sC = 0, sT = 0, dmax = 0, dsum = 0;
      long n = (long)4 * 128 * 128;
      const float *pv = px[0][0];
      for (long i = 0; i < n; i++) {
          sC += (double)pv[i] * pv[i]; sT += (double)ref[i] * ref[i];
          double d = fabs((double)ref[i] - pv[i]);
          if (d > dmax) dmax = d;
          dsum += d;
      }
      printf("[M4] FINAL      C %.4f | torch %.4f | desvio %.3f%% | maxdiff %.5f | media %.5f\n",
             sqrt(sC), sqrt(sT), fabs(sqrt(sC) - sqrt(sT)) / sqrt(sT) * 100.0, dmax, dsum / n);
      free(ref);
    }
    v_png("/tmp/m4-c-preview.png", rgb, W, H);
    free(rgb);
    printf("[M4] pixels C: /tmp/m4-pixels-c.bin | preview: /tmp/m4-c-preview.png\n");
    saf_free(&ix);
    return 0;
}

/* ============ M5 parte 2 — DiT omni com ref_frames ============
   Inputs do trace: latente M3, ctx sintético, ref = mu × 8.0064.
   Compara C vs torch COM ref e SEM ref (m5-dit-out-*.bin). */
static int mg_stage10(const char *home, const char *model_dir) {
    MingPaths P; ming_default_paths(&P, home, model_dir);
    char tools[700];
    { static const char *cand[] = {
          "%s/motor-c/tools", "%s/dev-projetos 3/BlueBookStudio/motor-c/tools", 0 };
      struct stat stt; int ok = 0;
      for (int i = 0; cand[i] && !ok; i++) {
          snprintf(tools, sizeof tools, cand[i], home);
          if (stat(tools, &stt) == 0) ok = 1;
      }
      if (!ok) { printf("ERR: motor-c/tools não achado\n"); return 1; } }
    char bf16[600]; snprintf(bf16, sizeof bf16, "%s", P.unet);
    { char *sl = strrchr(bf16, '/'); if (!sl) { printf("caminho invalido\n"); return 1; }
      snprintf(sl + 1, 600 - (sl + 1 - bf16), "ming_image_0.1_design_bf16.safetensors"); }
    printf("[M5] DiT: %s\n", bf16);
    mg_carregar(bf16);
    matvec_set_threads(8);

    static float lat[16][16][16], ctx[MG_NCAP][2560], mu[16][16][16];
    { char lp[800]; snprintf(lp, sizeof lp, "%s/m3-latente-torch.bin", tools);
      FILE *f = fopen(lp, "rb");
      if (!f || fread(lat, 4, 16*16*16, f) != 16*16*16) { printf("ERR lat\n"); return 1; }
      fclose(f); }
    { char cp[800]; snprintf(cp, sizeof cp, "%s/oraculo-ctx.bin", tools);
      FILE *f = fopen(cp, "rb");
      if (!f || fread(ctx, 4, MG_NCAP*2560, f) != MG_NCAP*2560) { printf("ERR ctx\n"); return 1; }
      fclose(f); }
    { char rp[800]; snprintf(rp, sizeof rp, "%s/m5-ref-latente-torch.bin", tools);
      FILE *f = fopen(rp, "rb");
      if (!f || fread(mu, 4, 16*16*16, f) != 16*16*16) { printf("ERR mu\n"); return 1; }
      fclose(f); }
    static float reff[16][16][16];
    for (int i = 0; i < 16*16*16; i++)
        ((float*)reff)[i] = ((float*)mu)[i] * MING_SCALE;
    printf("[M5] ref_frame norma: %.4f (mu %.4f × 8.0064)\n",
           mg_norma(reff[0][0], 16*16*16), mg_norma(mu[0][0], 16*16*16));

    static float vref[16][16][16], vnoref[16][16][16];
    MG_TRACE_LAYERS = 1;
    mg_dit_r((float*)lat, 8, 8, &ctx[0][0], MG_NCAP, NULL, 0, 0.5f, (float*)vref, (float*)reff, 1);
    MG_TRACE_LAYERS = 0;
    printf("[M5] saída COM ref: norma %.4f\n", mg_norma(vref[0][0], 16*16*16));
    mg_dit_r((float*)lat, 8, 8, &ctx[0][0], MG_NCAP, NULL, 0, 0.5f, (float*)vnoref, NULL, 0);
    printf("[M5] saída SEM ref: norma %.4f\n", mg_norma(vnoref[0][0], 16*16*16));
    { double d = 0;
      for (int i = 0; i < 16*16*16; i++) {
          double dd = fabs((double)vref[0][0][i] - vnoref[0][0][i]);
          if (dd > d) d = dd; }
      printf("[M5] efeito do ref no C: maxdiff %.4f\n", d); }

    /* comparações vs o trace torch */
    static const char *alvos[2] = { "m5-dit-out-comref.bin", "m5-dit-out-semref.bin" };
    static float *outs[2] = { vref[0][0], vnoref[0][0] };
    for (int k = 0; k < 2; k++) {
        char op[800]; snprintf(op, sizeof op, "%s/%s", tools, alvos[k]);
        FILE *f = fopen(op, "rb");
        if (!f) { printf("[M5] %s ausente\n", alvos[k]); continue; }
        float *ref = (float*)malloc(16*16*16*4);
        if (fread(ref, 4, 16*16*16, f) != 16*16*16) { printf("ERR leitura\n"); free(ref); continue; }
        fclose(f);
        double sC = 0, sT = 0, dmax = 0, dsum = 0;
        long n = 16*16*16;
        for (long i = 0; i < n; i++) {
            sC += (double)outs[k][i] * outs[k][i];
            sT += (double)ref[i] * ref[i];
            double d = fabs((double)ref[i] - outs[k][i]);
            if (d > dmax) dmax = d;
            dsum += d;
        }
        printf("[M5] %-18s C %.4f | torch %.4f | desvio %.3f%% | maxdiff %.5f | media %.5f\n",
               alvos[k], sqrt(sC), sqrt(sT),
               fabs(sqrt(sC) - sqrt(sT)) / sqrt(sT) * 100.0, dmax, dsum / n);
        free(ref);
    }
    return 0;
}
