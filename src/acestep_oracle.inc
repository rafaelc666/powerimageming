/* ------------------------------------------------------------------ */
/* Oráculo independente de um bloco do DiT (AC_ORACLE=<camada>)        */
/* Dupla precisão, laços ingênuos, sem reuso de buffer e sem as        */
/* primitivas otimizadas (matvec/mm_rows/rms_apply/attn_heads/rope).   */
/* Compara estágio por estágio com os intermediários do caminho        */
/* otimizado, capturados durante o forward.                            */
/* ------------------------------------------------------------------ */

typedef struct {
    int    on, L, Tp;
    float *h_in, *self_norm, *q, *k, *v, *ao, *h1, *h2, *mlp_norm;
    float *g, *u, *gu, *d, *h3;
} OSNAP;

static OSNAP g_os;

static void osnap_free(void)
{
    free(g_os.h_in); free(g_os.self_norm); free(g_os.q); free(g_os.k);
    free(g_os.v); free(g_os.ao); free(g_os.h1); free(g_os.h2);
    free(g_os.mlp_norm); free(g_os.g); free(g_os.u); free(g_os.gu);
    free(g_os.d); free(g_os.h3);
    memset(&g_os, 0, sizeof g_os);
}

static int osnap_init(int L, int Tp)
{
    osnap_free();
    const size_t qd = (size_t)Tp * AC_D_NH * AC_D_HD;
    const size_t kd = (size_t)Tp * AC_D_NKV * AC_D_HD;
    const size_t hd = (size_t)Tp * AC_D_H;
    const size_t fd = (size_t)Tp * AC_D_FF;
    g_os.h_in = malloc(hd * 4);
    g_os.self_norm = malloc(hd * 4);
    g_os.q = malloc(qd * 4);
    g_os.k = malloc(kd * 4);
    g_os.v = malloc(kd * 4);
    g_os.ao = malloc(qd * 4);
    g_os.h1 = malloc(hd * 4);
    g_os.h2 = malloc(hd * 4);
    g_os.mlp_norm = malloc(hd * 4);
    g_os.g = malloc(fd * 4);
    g_os.u = malloc(fd * 4);
    g_os.gu = malloc(fd * 4);
    g_os.d = malloc(hd * 4);
    g_os.h3 = malloc(hd * 4);
    if (!g_os.h_in || !g_os.self_norm || !g_os.q || !g_os.k || !g_os.v ||
        !g_os.ao || !g_os.h1 || !g_os.h2 || !g_os.mlp_norm || !g_os.g ||
        !g_os.u || !g_os.gu || !g_os.d || !g_os.h3) {
        osnap_free();
        return -1;
    }
    g_os.L = L;
    g_os.Tp = Tp;
    g_os.on = 1;
    return 0;
}

#define OS_TAKE(field, src, n)                                                 \
    do {                                                                       \
        if (g_os.on && L == g_os.L)                                            \
            memcpy(g_os.field, (src), (n) * sizeof(float));                    \
    } while (0)

/* tensor inteiro em double, na ordem [rows][cols] do GGUF */
static double *os_tensor(AM *m, const char *nm, int *rows, int *cols)
{
    GgufTensor *t = find_t(m, nm);
    if (!t || t->n_dims < 2)
        return NULL;
    const uint64_t c = t->dims[0], r = t->dims[1];
    float *f = row_deq(m, nm, r * c);
    if (!f)
        return NULL;
    double *d = malloc((size_t)r * c * sizeof(double));
    if (!d) {
        free(f);
        return NULL;
    }
    for (uint64_t i = 0; i < r * c; i++)
        d[i] = (double)f[i];
    free(f);
    if (rows) *rows = (int)r;
    if (cols) *cols = (int)c;
    return d;
}

/* vetor 1-D do modelo em double */
static double *os_row(AM *m, const char *nm, uint64_t n)
{
    float *f = row_deq(m, nm, n);
    if (!f)
        return NULL;
    double *d = malloc(n * sizeof(double));
    if (!d) {
        free(f);
        return NULL;
    }
    for (uint64_t i = 0; i < n; i++)
        d[i] = (double)f[i];
    free(f);
    return d;
}

static void d_mv(const double *W, int rows, int cols, const double *x, double *y)
{
    for (int r = 0; r < rows; r++) {
        double a = 0.0;
        for (int c = 0; c < cols; c++)
            a += W[(size_t)r * cols + c] * x[c];
        y[r] = a;
    }
}

static void d_rms(double *x, const double *wt, int H, double eps)
{
    double ss = 0.0;
    for (int i = 0; i < H; i++)
        ss += x[i] * x[i];
    const double s = 1.0 / sqrt(ss / (double)H + eps);
    for (int i = 0; i < H; i++)
        x[i] = x[i] * s * wt[i];
}

static void os_cmp(const char *nome, const float *a, const double *b, size_t n)
{
    double num = 0.0, da = 0.0, db = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double e = (double)a[i] - b[i];
        num += e * e;
        da += (double)a[i] * (double)a[i];
        db += b[i] * b[i];
        if (fabs(e) > mx)
            mx = fabs(e);
    }
    printf("  %-14s otim=%9.4f orac=%9.4f  erro=%.3e (%.2f%%)  max=%.3e\n", nome,
           sqrt(da / (double)n), sqrt(db / (double)n), sqrt(num / (double)n),
           100.0 * sqrt(num / (db + 1e-300)), mx);
}

/* roda o bloco L inteiro em double e compara com os valores capturados */
static int os_run(AM *m, DW *w, int L, int Tp)
{
    const int H = AC_D_H, NH = AC_D_NH, NKV = AC_D_NKV, HD = AC_D_HD, FF = AC_D_FF;
    const size_t nh = (size_t)Tp * H, nq = (size_t)Tp * NH * HD;
    const size_t nk = (size_t)Tp * NKV * HD, nf = (size_t)Tp * FF;
    const double eps = AC_D_EPS;
    char nm[256];
    int ok = 0;

    double *Wq = NULL, *Wk = NULL, *Wv = NULL, *Wo = NULL;
    double *Cq = NULL, *Co = NULL, *Wg = NULL, *Wu = NULL, *Wd = NULL;
    double *qn = NULL, *kn = NULL, *cqn = NULL, *sn = NULL, *cn = NULL, *mn = NULL;
    double *tbl = NULL;
    double *x = NULL, *q = NULL, *kk = NULL, *vv = NULL, *ao = NULL;
    double *tmp = NULL, *gv = NULL, *uv = NULL, *su = NULL, *hprev = NULL;

    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.q_proj.weight", L);
    Wq = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.k_proj.weight", L);
    Wk = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.v_proj.weight", L);
    Wv = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.o_proj.weight", L);
    Wo = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.q_proj.weight", L);
    Cq = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.o_proj.weight", L);
    Co = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.gate_proj.weight", L);
    Wg = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.up_proj.weight", L);
    Wu = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.mlp.down_proj.weight", L);
    Wd = os_tensor(m, nm, NULL, NULL);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.q_norm.weight", L);
    qn = os_row(m, nm, AC_D_HD);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn.k_norm.weight", L);
    kn = os_row(m, nm, AC_D_HD);
    snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn.q_norm.weight", L);
    cqn = os_row(m, nm, AC_D_HD);
    snprintf(nm, sizeof nm, "decoder.layers.%d.self_attn_norm.weight", L);
    sn = os_row(m, nm, AC_D_H);
    snprintf(nm, sizeof nm, "decoder.layers.%d.cross_attn_norm.weight", L);
    cn = os_row(m, nm, AC_D_H);
    snprintf(nm, sizeof nm, "decoder.layers.%d.mlp_norm.weight", L);
    mn = os_row(m, nm, AC_D_H);
    snprintf(nm, sizeof nm, "decoder.layers.%d.scale_shift_table", L);
    tbl = os_row(m, nm, 6 * (uint64_t)AC_D_H);
    x = malloc(nh * sizeof(double));
    q = malloc(nq * sizeof(double));
    kk = malloc(nk * sizeof(double));
    vv = malloc(nk * sizeof(double));
    ao = malloc(nq * sizeof(double));
    tmp = malloc(nh * sizeof(double));
    gv = malloc(nf * sizeof(double));
    uv = malloc(nf * sizeof(double));
    su = malloc(nf * sizeof(double));
    hprev = malloc(nh * sizeof(double));
    if (!Wq || !Wk || !Wv || !Wo || !Cq || !Co || !Wg || !Wu || !Wd || !qn ||
        !kn || !cqn || !sn || !cn || !mn || !tbl || !x || !q || !kk || !vv ||
        !ao || !tmp || !gv || !uv || !su || !hprev) {
        printf("  oraculo L%d: tensor/buffer ausente\n", L);
        goto done;
    }

    {
        double *shift = malloc(H * sizeof(double));
        double *scale = malloc(H * sizeof(double));
        double *g_msa = malloc(H * sizeof(double));
        double *cs = malloc(H * sizeof(double));
        double *ccs = malloc(H * sizeof(double));
        double *cg = malloc(H * sizeof(double));
        if (!shift || !scale || !g_msa || !cs || !ccs || !cg) {
            free(shift); free(scale); free(g_msa); free(cs); free(ccs); free(cg);
            goto done;
        }
        for (int c = 0; c < H; c++) {
            shift[c] = tbl[c] + (double)w->prj[c];
            scale[c] = tbl[H + c] + (double)w->prj[H + c];
            g_msa[c] = tbl[2 * H + c] + (double)w->prj[2 * H + c];
            cs[c] = tbl[3 * H + c] + (double)w->prj[3 * H + c];
            ccs[c] = tbl[4 * H + c] + (double)w->prj[4 * H + c];
            cg[c] = tbl[5 * H + c] + (double)w->prj[5 * H + c];
        }
        printf("  --- oraculo L%d (Tp=%d) ---\n", L, Tp);

        /* S1: adaLN norm */
        for (size_t i = 0; i < nh; i++)
            x[i] = (double)g_os.h_in[i];
        for (int t = 0; t < Tp; t++) {
            d_rms(x + (size_t)t * H, sn, H, eps);
            for (int c = 0; c < H; c++)
                x[(size_t)t * H + c] = x[(size_t)t * H + c] * (1.0 + scale[c]) + shift[c];
        }
        os_cmp("self_norm", g_os.self_norm, x, nh);

        /* S2: q, k, v + q/k norm + rope */
        for (int t = 0; t < Tp; t++) {
            d_mv(Wq, NH * HD, H, x + (size_t)t * H, q + (size_t)t * NH * HD);
            d_mv(Wk, NKV * HD, H, x + (size_t)t * H, kk + (size_t)t * NKV * HD);
            d_mv(Wv, NKV * HD, H, x + (size_t)t * H, vv + (size_t)t * NKV * HD);
        }
        for (int t = 0; t < Tp; t++) {
            for (int h = 0; h < NH; h++)
                d_rms(q + ((size_t)t * NH + h) * HD, qn, HD, eps);
            for (int h = 0; h < NKV; h++)
                d_rms(kk + ((size_t)t * NKV + h) * HD, kn, HD, eps);
        }
        for (int t = 0; t < Tp; t++) {
            for (int i = 0; i < HD / 2; i++) {
                const double fr = 1.0 / pow(AC_D_THETA, (2.0 * i) / (double)HD);
                const double ang = (double)t * fr;
                const double c = cos(ang), s = sin(ang);
                for (int h = 0; h < NH; h++) {
                    double *p = q + ((size_t)t * NH + h) * HD;
                    const double a = p[i], b = p[i + HD / 2];
                    p[i] = a * c - b * s;
                    p[i + HD / 2] = b * c + a * s;
                }
                for (int h = 0; h < NKV; h++) {
                    double *p = kk + ((size_t)t * NKV + h) * HD;
                    const double a = p[i], b = p[i + HD / 2];
                    p[i] = a * c - b * s;
                    p[i + HD / 2] = b * c + a * s;
                }
            }
        }
        os_cmp("q (pos-rope)", g_os.q, q, nq);
        os_cmp("k (pos-rope)", g_os.k, kk, nk);
        os_cmp("v", g_os.v, vv, nk);

        /* S4: atencao self (janela nas camadas pares) + o_proj + gate */
        {
            const int win = (L % 2 == 0) ? AC_D_WINDOW : 0;
            const int rep = NH / NKV;
            for (int h = 0; h < NH; h++) {
                const int kh = h / rep;
                for (int i = 0; i < Tp; i++) {
                    int lo = 0, hi = Tp - 1;
                    double scr[AC_D_WINDOW * 2 + 2];
                    double mx = -1e30, sum = 0.0;
                    if (win > 0) {
                        lo = i - win;
                        hi = i + win;
                        if (lo < 0) lo = 0;
                        if (hi > Tp - 1) hi = Tp - 1;
                    }
                    for (int j = lo; j <= hi; j++) {
                        double a = 0.0;
                        for (int d = 0; d < HD; d++)
                            a += q[((size_t)i * NH + h) * HD + d] *
                                 kk[((size_t)j * NKV + kh) * HD + d];
                        scr[j - lo] = a / sqrt((double)HD);
                        if (scr[j - lo] > mx) mx = scr[j - lo];
                    }
                    for (int j = lo; j <= hi; j++) {
                        scr[j - lo] = exp(scr[j - lo] - mx);
                        sum += scr[j - lo];
                    }
                    for (int d = 0; d < HD; d++)
                        ao[((size_t)i * NH + h) * HD + d] = 0.0;
                    for (int j = lo; j <= hi; j++)
                        for (int d = 0; d < HD; d++)
                            ao[((size_t)i * NH + h) * HD + d] +=
                                scr[j - lo] / sum *
                                vv[((size_t)j * NKV + kh) * HD + d];
                }
            }
        }
        os_cmp("self attn out", g_os.ao, ao, nq);
        for (int t = 0; t < Tp; t++) {
            d_mv(Wo, H, NH * HD, ao + (size_t)t * NH * HD, tmp + (size_t)t * H);
            for (int c = 0; c < H; c++)
                tmp[(size_t)t * H + c] = tmp[(size_t)t * H + c] * g_msa[c] +
                                         (double)g_os.h_in[(size_t)t * H + c];
        }
        os_cmp("h pos-self", g_os.h1, tmp, nh);

        /* S5: cross-attn usa os K/V ja' projetados (entrada do bloco) */
        {
            const size_t KD = (size_t)AC_D_NKV * AC_D_HD;
            const double sc = 1.0 / sqrt((double)HD);
            const int rep = NH / NKV;
            for (size_t i = 0; i < nh; i++)
                x[i] = tmp[i];  /* h1: saida do self-attn, nao o self_norm */
            for (int t = 0; t < Tp; t++)
                d_rms(x + (size_t)t * H, cn, H, eps);
            for (int t = 0; t < Tp; t++) {
                d_mv(Cq, NH * HD, H, x + (size_t)t * H, q + (size_t)t * NH * HD);
                for (int h = 0; h < NH; h++)
                    d_rms(q + ((size_t)t * NH + h) * HD, cqn, HD, eps);
            }
            for (int h = 0; h < NH; h++) {
                const int kh = h / rep;
                for (int i = 0; i < Tp; i++) {
                    double scr[4096];
                    double mx = -1e30, sum = 0.0;
                    for (int j = 0; j < w->Lc; j++) {
                        double a = 0.0;
                        for (int d = 0; d < HD; d++)
                            a += q[((size_t)i * NH + h) * HD + d] *
                                 (double)w->ek[(size_t)L * w->Lc * KD + (size_t)j * KD +
                                               (size_t)kh * HD + d];
                        scr[j] = a * sc;
                        if (scr[j] > mx) mx = scr[j];
                    }
                    for (int j = 0; j < w->Lc; j++) {
                        scr[j] = exp(scr[j] - mx);
                        sum += scr[j];
                    }
                    for (int d = 0; d < HD; d++)
                        ao[((size_t)i * NH + h) * HD + d] = 0.0;
                    for (int j = 0; j < w->Lc; j++)
                        for (int d = 0; d < HD; d++)
                            ao[((size_t)i * NH + h) * HD + d] +=
                                scr[j] / sum *
                                (double)w->ev[(size_t)L * w->Lc * KD + (size_t)j * KD +
                                              (size_t)kh * HD + d];
                }
            }
            for (int t = 0; t < Tp; t++) {
                d_mv(Co, H, NH * HD, ao + (size_t)t * NH * HD, tmp + (size_t)t * H);
                for (int c = 0; c < H; c++)
                    tmp[(size_t)t * H + c] += (double)g_os.h1[(size_t)t * H + c];
            }
        }
        os_cmp("h pos-cross", g_os.h2, tmp, nh);

        /* S6-S9: MLP */
        for (int t = 0; t < Tp; t++) {
            for (int c = 0; c < H; c++)
                x[(size_t)t * H + c] = tmp[(size_t)t * H + c];
            d_rms(x + (size_t)t * H, mn, H, eps);
            for (int c = 0; c < H; c++)
                x[(size_t)t * H + c] = x[(size_t)t * H + c] * (1.0 + ccs[c]) + cs[c];
        }
        os_cmp("mlp_norm", g_os.mlp_norm, x, nh);
        for (int t = 0; t < Tp; t++) {
            d_mv(Wg, FF, H, x + (size_t)t * H, gv + (size_t)t * FF);
            d_mv(Wu, FF, H, x + (size_t)t * H, uv + (size_t)t * FF);
        }
        os_cmp("gate", g_os.g, gv, nf);
        os_cmp("up", g_os.u, uv, nf);
        for (size_t i = 0; i < nf; i++)
            su[i] = (gv[i] / (1.0 + exp(-gv[i]))) * uv[i];
        os_cmp("silu(g)*u", g_os.gu, su, nf);
        for (size_t i = 0; i < nh; i++)
            hprev[i] = tmp[i];  /* h2 do proprio oraculo */
        for (int t = 0; t < Tp; t++)
            d_mv(Wd, H, FF, su + (size_t)t * FF, tmp + (size_t)t * H);
        os_cmp("mlp out (sem gate)", g_os.d, tmp, nh);
        for (size_t i = 0; i < nh; i++)
            tmp[i] = hprev[i] + tmp[i] * cg[i % (size_t)H];
        os_cmp("h pos-mlp", g_os.h3, tmp, nh);
        free(shift); free(scale); free(g_msa); free(cs); free(ccs); free(cg);
    }
    ok = 1;

done:
    free(Wq); free(Wk); free(Wv); free(Wo); free(Cq); free(Co);
    free(Wg); free(Wu); free(Wd); free(qn); free(kn); free(cqn);
    free(sn); free(cn); free(mn); free(tbl);
    free(x); free(q); free(kk); free(vv); free(ao); free(tmp);
    free(gv); free(uv); free(su); free(hprev);
    osnap_free();
    return ok ? 0 : -1;
}

