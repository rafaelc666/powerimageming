/* ==================================================================== */
/* M2 — forward DiT (NextDiT) do Ming com pesos bf16 reais (21-22/11).   */
/* Semântica: arquivo001.md "M2 — SEMÂNTICA FINAL COMPLETA".             */
/* Réguas: tools/oraculo-m2.json + inputs tools/oraculo-x/ctx.bin.       */
/* Correções estruturais já embutidas:                                   */
/*   · cap stride 2560 (rmsnorm) vs capout stride 3840 (linear)          */
/*   · qkv recebe modulate(attention_norm1(x), scale_msa)                */
/*   · rope com o sinal do flux (even'=cos·e+sin·o; odd'=-sin·e+cos·o)   */
/* ==================================================================== */
#define MG_DIM      3840
#define MG_HEADS    30
#define MG_HD       128
#define MG_FFN      10240
#define MG_NCAP     32
#define MG_HT       8
#define MG_NIMG     (MG_HT*MG_HT)
#define MG_NTOT     (MG_NCAP+MG_NIMG)
#define MG_TIN      500.0f
/* M5 omni: até 8 frames de referência */
#define MG_NREF_MAX 8
#define MG_NIMG_R   (MG_NIMG*MG_NREF_MAX)
#define MG_NTOT_R   (MG_NCAP+MG_NIMG+MG_NIMG_R)
   /* (1.0-0.5)*time_scale(1000) */
#define MG_BF16T    30u      /* tipo ggml BF16 */
static int MG_TRACE_LAYERS = 0;  /* 1 = printf normas por bloco (debug M5) */


static const uint16_t *mg_w(SafIndex *ix, const char *name){
    SafTensor *t=saf_find(ix,name);
    if(!t){fprintf(stderr,"mg: tensor ausente: %s\n",name);exit(1);}
    return (const uint16_t *)saf_data(ix,t);
}
static void mg_vf(const uint16_t *w,int n,float *o){
    for(int i=0;i<n;i++) o[i]=saf_bf16_to_f32(w[i]);
}
/* rmsnorm no jeito torch: x * rsqrt(mean(x^2)+eps) * w */
static void mg_rms(const float *x,const float *w,int n,float eps,float *o){
    float ss=0; for(int i=0;i<n;i++) ss+=x[i]*x[i];
    float r=1.0f/sqrtf(ss/n+eps);
    for(int i=0;i<n;i++) o[i]=x[i]*r*w[i];
}
static void mg_silu(float *x,int n){
    for(int i=0;i<n;i++) x[i]=x[i]/(1.0f+expf(-x[i]));
}
static void mg_ln(const float *x,int n,float eps,float *o){
    float m=0; for(int i=0;i<n;i++) m+=x[i]; m/=n;
    float v=0; for(int i=0;i<n;i++){float d=x[i]-m;v+=d*d;} v/=n;
    float r=1.0f/sqrtf(v+eps);
    for(int i=0;i<n;i++) o[i]=(x[i]-m)*r;
}
static double mg_norma(const float *x,long n){
    double s=0; for(long i=0;i<n;i++) s+=(double)x[i]*x[i];
    return sqrt(s);
}
/* linear bf16 para todos os tokens: y[ntok][rows] = W[rows][cols]·x[ntok][cols] + b */
static void mg_lin(const uint16_t *w,const float *b,int rows,int cols,
                   const float *x,int ntok,float *y){
    if (gpu_ok() && gpu_matmul(y, x, ntok, cols, w, rows) == 0) {
        if(b) for(int i=0;i<ntok;i++) for(int j=0;j<rows;j++) y[(size_t)i*rows+j]+=b[j];
        return;
    }
    matvec_tokens(MG_BF16T,(const uint8_t*)w,(uint64_t)rows,(uint64_t)cols,
                  x,(uint64_t)ntok,y);
    if(b) for(int i=0;i<ntok;i++) for(int j=0;j<rows;j++) y[(size_t)i*rows+j]+=b[j];
}
/* rope por eixo (EmbedND): 16/24/24 pares nos eixos t/h/w, theta 256 */
static void mg_freqs(const int *pos3,float *cs,float *sn){
    static const int sec[3]={32,48,48};
    int j=0;
    for(int a=0;a<3;a++){
        int da=sec[a];
        for(int k=0;k<da/2;k++){
            float inv=powf(256.0f,-2.0f*(float)k/(float)da);
            float ang=(float)pos3[a]*inv;
            cs[j]=cosf(ang); sn[j]=sinf(ang); j++;
        }
    }
}
/* rope intercalado, convenção do flux: even'=cos·even+sin·odd; odd'=-sin·even+cos·odd */
static void mg_rope(float *q,float *k,int ntok,int stride,const float *cs,const float *sn){
    for(int i=0;i<ntok;i++){
        for(int h=0;h<MG_HEADS;h++){
            float *qp=q+(size_t)i*stride+h*MG_HD;
            float *kp=k+(size_t)i*stride+h*MG_HD;
            for(int j=0;j<64;j++){
                float a=qp[2*j], b=qp[2*j+1];
                qp[2*j]  =a*cs[i*64+j]-b*sn[i*64+j];
                qp[2*j+1]=a*sn[i*64+j]+b*cs[i*64+j];
                a=kp[2*j]; b=kp[2*j+1];
                kp[2*j]  =a*cs[i*64+j]-b*sn[i*64+j];
                kp[2*j+1]=a*sn[i*64+j]+b*cs[i*64+j];
            }
        }
    }
}
/* atenção softmax bidirecional completa (mask None): qkv [ntok][3·DIM] → out [ntok][DIM] */
static void mg_attn(int ntok,const float *qkv,float *out){
    /* scores por cabeça: buffer reaproveitado (resolução arbitrária) */
    static float *SC_BUF=NULL; static long SC_CAP=0;
    if((long)ntok>SC_CAP){ float *np=(float*)realloc(SC_BUF,(size_t)ntok*sizeof(float)); if(!np){ printf("ERR: realloc SC_BUF\n"); exit(1); } SC_BUF=np; SC_CAP=ntok; }
    float *sc=SC_BUF;
    for(int h=0;h<MG_HEADS;h++){
        const float *Q=qkv+h*MG_HD, *K=qkv+MG_DIM+h*MG_HD, *V=qkv+2*MG_DIM+h*MG_HD;
        for(int i=0;i<ntok;i++){
            const float *qi=Q+(size_t)i*3*MG_DIM;
            float mx=-1e30f;
            for(int j=0;j<ntok;j++){
                const float *kj=K+(size_t)j*3*MG_DIM;
                float d=0; for(int d2=0;d2<MG_HD;d2++) d+=qi[d2]*kj[d2];
                d/=sqrtf((float)MG_HD);
                sc[j]=d; if(d>mx) mx=d;
            }
            float Z=0;
            for(int j=0;j<ntok;j++){ sc[j]=expf(sc[j]-mx); Z+=sc[j]; }
            float *oi=out+(size_t)i*MG_DIM+h*MG_HD;
            for(int d2=0;d2<MG_HD;d2++) oi[d2]=0;
            for(int j=0;j<ntok;j++){
                const float *vj=V+(size_t)j*3*MG_DIM;
                float p=sc[j]/Z;
                for(int d2=0;d2<MG_HD;d2++) oi[d2]+=p*vj[d2];
            }
        }
    }
}
/* um bloco; pref = "layers.N"/"noise_refiner.N" (modulado) ou
   "context_refiner.N" (não modulado). temb só é usado se modulado.
   Buffers: t1 [ntok][DIM], t2 [ntok][FFN], t3 [ntok][3·DIM], t4 [ntok][FFN]. */
static void mg_block(SafIndex *ix,const char *pref,int ntok,
                     float *x,const float *temb,
                     float *t1,float *t2,float *t3,float *t4,
                     const float *cs,const float *sn){
    char nm[160];
    float ada[4*MG_DIM];
    int mod=(strstr(pref,"context")==NULL);
    if(mod){
        float ab[4*MG_DIM];
        snprintf(nm,sizeof nm,"%s.adaLN_modulation.0.weight",pref);
        matvec(MG_BF16T,(const uint8_t*)mg_w(ix,nm),4*MG_DIM,256,temb,ada);
        snprintf(nm,sizeof nm,"%s.adaLN_modulation.0.bias",pref);
        { const uint16_t *bp=mg_w(ix,nm); mg_vf(bp,4*MG_DIM,ab); }
        for(int j=0;j<4*MG_DIM;j++) ada[j]+=ab[j];
    }
    const float *scale_msa=ada, *gate_msa=ada+MG_DIM,
               *scale_mlp=ada+2*MG_DIM, *gate_mlp=ada+3*MG_DIM;
    if(strstr(pref,"noise_refiner.0"))
        printf("[M2dg] gates 0-7: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
            ada[MG_DIM+0],ada[MG_DIM+1],ada[MG_DIM+2],ada[MG_DIM+3],ada[MG_DIM+4],ada[MG_DIM+5],ada[MG_DIM+6],ada[MG_DIM+7]);
    if(strstr(pref,"noise_refiner.0"))
        printf("[M2da] ada 0-7: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f | norma: %.4f\n",
            ada[0],ada[1],ada[2],ada[3],ada[4],ada[5],ada[6],ada[7],mg_norma(ada,4*MG_DIM));
    float wn[MG_DIM];
    /* ---------- atenção: qkv recebe modulate(attention_norm1(x), scale_msa) ---------- */
    snprintf(nm,sizeof nm,"%s.attention_norm1.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); float wn1[MG_DIM]; mg_vf(wp,MG_DIM,wn1);
      for(int i=0;i<ntok;i++){
        mg_rms(x+(size_t)i*MG_DIM,wn1,MG_DIM,1e-5f,t1+(size_t)i*MG_DIM);
        if(mod) for(int j=0;j<MG_DIM;j++) t1[(size_t)i*MG_DIM+j]*=(1.0f+scale_msa[j]);
      } }
    if(MG_TRACE_LAYERS && strstr(pref,"context_refiner.0")){
        printf("  ctxC.n1: %.4f\n", mg_norma(t1,(long)ntok*MG_DIM));
        { FILE*f=fopen("/tmp/m5c-ctx0-n1.bin","wb"); fwrite(t1,4,(size_t)ntok*MG_DIM,f); fclose(f); }
    }
    snprintf(nm,sizeof nm,"%s.attention.qkv.weight",pref);
    mg_lin(mg_w(ix,nm),NULL,3*MG_DIM,MG_DIM,t1,ntok,t3);
    snprintf(nm,sizeof nm,"%s.attention.q_norm.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); float wh[MG_HD]; mg_vf(wp,MG_HD,wh);
      for(int i=0;i<ntok;i++) for(int h=0;h<MG_HEADS;h++)
        mg_rms(t3+(size_t)i*3*MG_DIM+(size_t)h*MG_HD,wh,MG_HD,1e-5f,t3+(size_t)i*3*MG_DIM+(size_t)h*MG_HD); }
    snprintf(nm,sizeof nm,"%s.attention.k_norm.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); float wh[MG_HD]; mg_vf(wp,MG_HD,wh);
      for(int i=0;i<ntok;i++) for(int h=0;h<MG_HEADS;h++)
        mg_rms(t3+(size_t)i*3*MG_DIM+MG_DIM+(size_t)h*MG_HD,wh,MG_HD,1e-5f,t3+(size_t)i*3*MG_DIM+MG_DIM+(size_t)h*MG_HD); }
    mg_rope(t3,t3+MG_DIM,ntok,3*MG_DIM,cs,sn);
    if(MG_TRACE_LAYERS && strstr(pref,"context_refiner.0")){
        printf("  ctxC.qrope: %.4f\n", mg_norma(t3,64));
        { FILE*f=fopen("/tmp/m5c-ctx0-qrope.bin","wb");
          for(int i=0;i<ntok;i++) fwrite(t3+(size_t)i*3*MG_DIM,4,MG_DIM,f);  /* só a parte q, strided */
          fclose(f); }
    }
    mg_attn(ntok,t3,t2);
    snprintf(nm,sizeof nm,"%s.attention.out.weight",pref);
    mg_lin(mg_w(ix,nm),NULL,MG_DIM,MG_DIM,t2,ntok,t1);
    if(MG_TRACE_LAYERS && strstr(pref,"context_refiner.0")){
        printf("  ctxC.attn(pós-out-proj): %.4f\n", mg_norma(t1,(long)ntok*MG_DIM));
        { FILE*f=fopen("/tmp/m5c-ctx0-attn.bin","wb"); fwrite(t1,4,(size_t)ntok*MG_DIM,f); fclose(f); }
    }
    if(strstr(pref,"noise_refiner.0"))
        printf("[M2dn] noise: norm1-out=%.4f qkv-in=%.4f qkv-out=%.4f q-rope=%.4f attn=%.4f out-proj=%.4f\n",
            mg_norma(t1,(long)ntok*MG_DIM),mg_norma(t1,(long)ntok*MG_DIM),
            mg_norma(t3,(long)ntok*3*MG_DIM),mg_norma(t3,(long)ntok*MG_DIM),
            mg_norma(t2,(long)ntok*MG_DIM),mg_norma(t1,(long)ntok*MG_DIM));
    snprintf(nm,sizeof nm,"%s.attention_norm2.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); mg_vf(wp,MG_DIM,wn); }
    for(int i=0;i<ntok;i++){
        mg_rms(t1+(size_t)i*MG_DIM,wn,MG_DIM,1e-5f,t2);

        if((i==0||i==1) && strstr(pref,"noise_refiner.0")){
            printf("[M2dn3] norm2 tok%d 0-3: %.6f %.6f %.6f %.6f | norma tok%d: %.4f\n",
                i,t2[0],t2[1],t2[2],t2[3],i,mg_norma(t2,MG_DIM));
        }
        for(int j=0;j<MG_DIM;j++)
            x[(size_t)i*MG_DIM+j]+= mod ? tanhf(gate_msa[j])*t2[j] : t2[j];
    }
    if(strstr(pref,"noise_refiner.0"))
        printf("[M2dn] noise: pos-attn-resid=%.4f\n",mg_norma(x,(long)ntok*MG_DIM));
    /* ---------- ffn ---------- */
    snprintf(nm,sizeof nm,"%s.ffn_norm1.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); mg_vf(wp,MG_DIM,wn); }
    for(int i=0;i<ntok;i++){
        mg_rms(x+(size_t)i*MG_DIM,wn,MG_DIM,1e-5f,t1+(size_t)i*MG_DIM);
        if(mod) for(int j=0;j<MG_DIM;j++) t1[(size_t)i*MG_DIM+j]*=(1.0f+scale_mlp[j]);
    }
    snprintf(nm,sizeof nm,"%s.feed_forward.w1.weight",pref);
    mg_lin(mg_w(ix,nm),NULL,MG_FFN,MG_DIM,t1,ntok,t2);
    snprintf(nm,sizeof nm,"%s.feed_forward.w3.weight",pref);
    mg_lin(mg_w(ix,nm),NULL,MG_FFN,MG_DIM,t1,ntok,t4);
    for(long i=0;i<(long)ntok*MG_FFN;i++)
        t2[i]=t2[i]/(1.0f+expf(-t2[i]))*t4[i];
    snprintf(nm,sizeof nm,"%s.feed_forward.w2.weight",pref);
    mg_lin(mg_w(ix,nm),NULL,MG_DIM,MG_FFN,t2,ntok,t1);
    snprintf(nm,sizeof nm,"%s.ffn_norm2.weight",pref);
    { const uint16_t *wp=mg_w(ix,nm); mg_vf(wp,MG_DIM,wn); }
    for(int i=0;i<ntok;i++){
        mg_rms(t1+(size_t)i*MG_DIM,wn,MG_DIM,1e-5f,t2);

        for(int j=0;j<MG_DIM;j++)
            x[(size_t)i*MG_DIM+j]+= mod ? tanhf(gate_mlp[j])*t2[j] : t2[j];
    }
    if(strstr(pref,"noise_refiner.0"))
        printf("[M2dn] noise: ffn-out=%.4f norm2b-out=%.4f pos-ffn-resid=%.4f\n",
            mg_norma(t1,(long)ntok*MG_DIM),mg_norma(t2,(long)ntok*MG_DIM),mg_norma(x,(long)ntok*MG_DIM));
}


/* ============ M3: o forward DiT chamável (sigma variável) ============
   xc: latente [16][16][16] (16 canais × 16×16); ctx: [32][2560];
   sigma: o sigma do passo (t_in = (1−σ)·1000); vout: [16][16][16] = -output (velocidade). */
static SafIndex MG_IX; static int MG_CARREGADO = 0;
static void mg_carregar(const char *bf16){
    char err[256];
    if(saf_load(&MG_IX,bf16,err,sizeof err)!=0){printf("ERR: %s\n",err);exit(1);}
    MG_CARREGADO=1;
}
/* forward com frames de referência (M5 omni, caminho Ming):
   refs entram DEPOIS do main no eixo t (posições 34+f, h, w), adaln ÚNICO
   (tz=None — o "clean" é o conteúdo: latente limpa ×8.0064, sem ruído),
   atenção bidirecional sobre todos os tokens, output só do main. */
static void mg_dit_r(float *xc, int hm, int wm, const float *caps, int ncap,
                     const float *direct, int ndirect,
                     float sigma, float *vout,
                     float *refs, int nref){
    if(!MG_CARREGADO){fprintf(stderr,"mg_dit: pesos não carregados\n");exit(1);}
    if(hm<1||wm<1||hm>MING_GRADE_MAX||wm>MING_GRADE_MAX){printf("ERR: grade inválida\n");exit(1);}
    float t_in=(1.0f-sigma)*1000.0f;
    float temb[256], t0[256], th[1024];
    {
        for(int i=0;i<128;i++){
            float f=expf(-logf(10000.0f)*(float)i/128.0f);
            float a=t_in*f; t0[i]=cosf(a); t0[128+i]=sinf(a);
        }
        float bb[1024];
        { const uint16_t *bp=mg_w(&MG_IX,"t_embedder.mlp.0.bias"); mg_vf(bp,1024,bb); }
        matvec(MG_BF16T,(const uint8_t*)mg_w(&MG_IX,"t_embedder.mlp.0.weight"),1024,256,t0,th);
        for(int j=0;j<1024;j++) th[j]+=bb[j];
        mg_silu(th,1024);
        float bb2[256];
        { const uint16_t *bp=mg_w(&MG_IX,"t_embedder.mlp.2.bias"); mg_vf(bp,256,bb2); }
        matvec(MG_BF16T,(const uint8_t*)mg_w(&MG_IX,"t_embedder.mlp.2.weight"),256,1024,th,temb);
        for(int j=0;j<256;j++) temb[j]+=bb2[j];
    }
    /* cap_embedder sobre os ncap caps; direct entra PRONTO (3840) no fim —
       ctx do DiT = cat(cap_embedder(caps), direct) (comfy embed_cap) */
    int nctx=ncap+ndirect;
    float *cap=(float*)malloc((size_t)ncap*2560*sizeof(float));
    float *capout=(float*)malloc((size_t)nctx*MG_DIM*sizeof(float));
    if(!cap||!capout){printf("ERR: malloc cap\n");exit(1);}
    {
        float wn[2560]; const uint16_t *wp=mg_w(&MG_IX,"cap_embedder.0.weight"); mg_vf(wp,2560,wn);
        for(int i=0;i<ncap;i++) mg_rms(caps+(size_t)i*2560,wn,2560,1e-5f,cap+(size_t)i*2560);
        float bb[MG_DIM]; const uint16_t *bp=mg_w(&MG_IX,"cap_embedder.1.bias"); mg_vf(bp,MG_DIM,bb);
        mg_lin(mg_w(&MG_IX,"cap_embedder.1.weight"),bb,MG_DIM,2560,cap,ncap,capout);
        if(ndirect>0&&direct) memcpy(capout+(size_t)ncap*MG_DIM,direct,(size_t)ndirect*MG_DIM*sizeof(float));
        if(MG_TRACE_LAYERS){
            printf("  cap-norm: %.4f | cap-embedder: %.4f\n",
                mg_norma(cap,(long)ncap*2560), mg_norma(capout,(long)nctx*MG_DIM));
            { FILE*f=fopen("/tmp/m5c-cap-norm.bin","wb"); fwrite(cap,4,(size_t)ncap*2560,f); fclose(f); }
            { FILE*f=fopen("/tmp/m5c-cap-embed.bin","wb"); fwrite(capout,4,(size_t)nctx*MG_DIM,f); fclose(f); }
        }
    }
    int nimg_main=hm*wm;
    int nimg=nimg_main*(1+nref);
    int ntot=nctx+nimg;
    int lh=2*hm, lw=2*wm;
    long hw=(long)lh*lw;
    float *img=(float*)malloc((size_t)nimg*MG_DIM*sizeof(float));
    float *pat=(float*)malloc((size_t)nimg*64*sizeof(float));
    float *t1=(float*)malloc((size_t)ntot*MG_DIM*sizeof(float));
    float *t2=(float*)malloc((size_t)ntot*MG_FFN*sizeof(float));
    float *t3=(float*)malloc((size_t)ntot*(size_t)3*MG_DIM*sizeof(float));
    float *t4=(float*)malloc((size_t)ntot*MG_FFN*sizeof(float));
    float *X=(float*)malloc((size_t)ntot*MG_DIM*sizeof(float));
    float *out=(float*)malloc((size_t)ntot*64*sizeof(float));
    int (*pos3)[3]=(int(*)[3])malloc((size_t)ntot*3*sizeof(int));
    float *cs=(float*)malloc((size_t)ntot*64*sizeof(float));
    float *sn=(float*)malloc((size_t)ntot*64*sizeof(float));
    if(!capout||!img||!pat||!t1||!t2||!t3||!t4||!X||!out||!pos3||!cs||!sn){ printf("ERR: malloc M6\n"); exit(1); }
    {
        for(int hi=0;hi<hm;hi++)
            for(int wj=0;wj<wm;wj++){
                float *p=pat+((long)hi*wm+wj)*64;
                for(int p1=0;p1<2;p1++) for(int p2=0;p2<2;p2++) for(int c=0;c<16;c++){
                    int y=hi*2+p1, x=wj*2+p2;
                    p[(p1*2+p2)*16+c]=xc[((long)c*lh+y)*lw+x];
                }
            }
        for(int f=0;f<nref;f++)
            for(int hi=0;hi<hm;hi++)
                for(int wj=0;wj<wm;wj++){
                    float *p=pat+((long)(nimg_main+f*nimg_main+hi*wm+wj))*64;
                    for(int p1=0;p1<2;p1++) for(int p2=0;p2<2;p2++) for(int c=0;c<16;c++){
                        int y=hi*2+p1, x=wj*2+p2;
                        p[(p1*2+p2)*16+c]=refs[((long)c*lh+y)*lw+x];
                    }
                }
        float bb[MG_DIM]; const uint16_t *bp=mg_w(&MG_IX,"x_embedder.bias"); mg_vf(bp,MG_DIM,bb);
        mg_lin(mg_w(&MG_IX,"x_embedder.weight"),bb,MG_DIM,64,pat,nimg,img);
    }
    for(int i=0;i<nctx;i++){ pos3[i][0]=i+1; pos3[i][1]=0; pos3[i][2]=0; mg_freqs(pos3[i],cs+i*64,sn+i*64); }
    if(MG_TRACE_LAYERS){
        FILE*f=fopen("/tmp/m5c-freqs-cap.bin","wb"); fwrite(cs,4,(size_t)nctx*64,f); fclose(f);
        f=fopen("/tmp/m5c-freqs-cap-sn.bin","wb"); fwrite(sn,4,(size_t)nctx*64,f); fclose(f);
        printf("  freqs cap tok0 cos0-3: %.6f %.6f %.6f %.6f\n", cs[0],cs[1],cs[2],cs[3]);
    }
    for(int i=0;i<nimg_main;i++){
        int hi=i/wm, wj=i%wm;
        pos3[nctx+i][0]=nctx+1; pos3[nctx+i][1]=hi; pos3[nctx+i][2]=wj;
        mg_freqs(pos3[nctx+i],cs+(size_t)(nctx+i)*64,sn+(size_t)(nctx+i)*64);
    }
    for(int f=0;f<nref;f++)
        for(int i=0;i<nimg_main;i++){
            int hi=i/wm, wj=i%wm;
            int idx=nctx+nimg_main+(long)f*nimg_main+i;
            pos3[idx][0]=nctx+2+f;
            pos3[idx][1]=hi;
            pos3[idx][2]=wj;
            mg_freqs(pos3[idx],cs+idx*64,sn+idx*64);
        }
    for(int b=0;b<2;b++){
        char pref[64]; snprintf(pref,64,"context_refiner.%d",b);
        mg_block(&MG_IX,pref,nctx,capout,NULL,t1,t2,t3,t4,cs,sn);
        if(MG_TRACE_LAYERS){
            printf("  ctxref.%d: %.4f\n", b, mg_norma(capout,(long)nctx*MG_DIM));
            char dp[64]; snprintf(dp,64,"/tmp/m5c-ctxref%d.bin",b);
            FILE*f=fopen(dp,"wb"); fwrite(capout,4,(size_t)nctx*MG_DIM,f); fclose(f);
        }
    }
    if(MG_TRACE_LAYERS) {
        printf("  nr0(pre) total: %.4f | main: %.4f | ref: %.4f\n",
            mg_norma(img,(long)nimg*MG_DIM),
            mg_norma(img,(long)nimg_main*MG_DIM),
            nref ? mg_norma(img+(size_t)nimg_main*MG_DIM,(long)(nimg-nimg_main)*MG_DIM) : 0.0);
        { FILE*f=fopen("/tmp/m5c-embed-main.bin","wb"); fwrite(img,4,nimg_main*MG_DIM,f); fclose(f);
          if(nref){ f=fopen("/tmp/m5c-embed-ref.bin","wb"); fwrite(img+(size_t)nimg_main*MG_DIM,4,(size_t)(nimg-nimg_main)*MG_DIM,f); fclose(f); } }
    }
    for(int b=0;b<2;b++){
        char pref[64]; snprintf(pref,64,"noise_refiner.%d",b);
        mg_block(&MG_IX,pref,nimg,img,temb,t1,t2,t3,t4,cs+(size_t)nctx*64,sn+(size_t)nctx*64);
        if(MG_TRACE_LAYERS) {
            printf("  nr%d: %.4f\n", b, mg_norma(img,(long)nimg*MG_DIM));
            char dp[64]; snprintf(dp,64,"/tmp/m5c-nr%d.bin",b);
            FILE*f=fopen(dp,"wb"); fwrite(img,4,(size_t)nimg*MG_DIM,f); fclose(f);
        }
    }
    for(int i=0;i<nctx;i++) memcpy(X+(size_t)i*MG_DIM,capout+(size_t)i*MG_DIM,MG_DIM*sizeof(float));
    memcpy(X+(size_t)nctx*MG_DIM,img,(size_t)nimg*MG_DIM*sizeof(float));
    if(MG_TRACE_LAYERS){
        printf("  capout(pós-ctxref): %.4f | X(layer-0 IN): %.4f\n",
            mg_norma(capout,(long)nctx*MG_DIM), mg_norma(X,(long)ntot*MG_DIM));
        { FILE*f=fopen("/tmp/m5c-X-in.bin","wb"); fwrite(X,4,(size_t)ntot*MG_DIM,f); fclose(f); }
    }
    for(int b=0;b<30;b++){
        char pref[64]; snprintf(pref,64,"layers.%d",b);
        mg_block(&MG_IX,pref,ntot,X,temb,t1,t2,t3,t4,cs,sn);
        if(MG_TRACE_LAYERS) printf("  L%02d: %.4f\n", b, mg_norma(X,(long)ntot*MG_DIM));
    }
    {
        float *sc=(float*)malloc(MG_DIM*sizeof(float)), tsi[256], bb[MG_DIM];
        float *l=(float*)malloc(MG_DIM*sizeof(float));
        { const uint16_t *bp=mg_w(&MG_IX,"final_layer.adaLN_modulation.1.bias"); mg_vf(bp,MG_DIM,bb); }
        mg_silu(temb,256); memcpy(tsi,temb,256*sizeof(float));
        matvec(MG_BF16T,(const uint8_t*)mg_w(&MG_IX,"final_layer.adaLN_modulation.1.weight"),MG_DIM,256,tsi,sc);
        for(int j=0;j<MG_DIM;j++) sc[j]+=bb[j];
        /* o linear só precisa dos tokens MAIN (refs são descartadas) */
        for(int i=nctx;i<nctx+nimg_main;i++){
            mg_ln(X+(size_t)i*MG_DIM,MG_DIM,1e-6f,l);
            for(int j=0;j<MG_DIM;j++) X[(size_t)i*MG_DIM+j]=l[j]*(1.0f+sc[j]);
        }
        float bb2[64]; const uint16_t *bp=mg_w(&MG_IX,"final_layer.linear.bias"); mg_vf(bp,64,bb2);
        mg_lin(mg_w(&MG_IX,"final_layer.linear.weight"),bb2,64,MG_DIM,X+(size_t)nctx*MG_DIM,nimg_main,out);
        for(int hi=0;hi<hm;hi++)
            for(int wj=0;wj<wm;wj++){
                float *o=out+((long)hi*wm+wj)*64;
                for(int p1=0;p1<2;p1++) for(int p2=0;p2<2;p2++) for(int c=0;c<16;c++){
                    int y=hi*2+p1, x=wj*2+p2;
                    vout[((long)c*lh+y)*lw+x]=-o[(p1*2+p2)*16+c];
                }
            }
        free(sc); free(l);
    }
    free(cap); free(capout); free(img); free(pat); free(t1); free(t2); free(t3); free(t4);
    free(X); free(out); free(pos3); free(cs); free(sn);
}

/* caminho sem ref (M2/M3 preservados): delega com nref=0 */
static void mg_dit(float xc[16][16][16], float ctx[MG_NCAP][2560],
                   float sigma, float vout[16][16][16]){
    /* caminho dos testes M2-M5: oraculo 32 caps, sem direct */
    mg_dit_r(&xc[0][0][0],8,8,&ctx[0][0],MG_NCAP,NULL,0,sigma,&vout[0][0][0],NULL,0);
}

/* ============ M3: sampler euler flow-matching, 12 passos ============ */
static int mg_stage7(const char *home,const char *model_dir){
    MingPaths P; ming_default_paths(&P,home,model_dir);
    char bf16[600]; snprintf(bf16,sizeof bf16,"%s",P.unet);
    char *sl=strrchr(bf16,'/'); if(!sl){printf("caminho invalido\n");return 1;}
    snprintf(sl+1,600-(sl+1-bf16),"ming_image_0.1_design_bf16.safetensors");
    char tools[600],x0bin[700],cbin[700];
    { char up[600]; snprintf(up,sizeof up,"%s",bf16);
      char *d=strrchr(up,'/'); if(d)*d=0;
      char *d2=strrchr(up,'/'); if(d2)*d2=0;
      char *d3=strrchr(up,'/'); if(d3)*d3=0;
      char *d4=strrchr(up,'/'); if(d4)*d4=0;
      snprintf(tools,sizeof tools,"%s/motor-c/tools",up); }
    { struct stat stt; if(stat(tools,&stt)!=0){
        const char *h=getenv("HOME");
        if(h) snprintf(tools,sizeof tools,"%s/dev-projetos 3/BlueBookStudio/motor-c/tools",h); } }
    snprintf(x0bin,sizeof x0bin,"%s/oraculo-x0.bin",tools);
    snprintf(cbin,sizeof cbin,"%s/oraculo-ctx.bin",tools);
    printf("[M3] pesos: %s\n",bf16);
    mg_carregar(bf16);
    printf("[M3] tensores: %llu\n",(unsigned long long)MG_IX.n_t);
    matvec_set_threads(8);

    static float x[16][16][16]; static float ctx[MG_NCAP][2560];
    { FILE *f=fopen(x0bin,"rb"); if(!f){printf("ERR: %s\n",x0bin);return 1;}
      if(fread(x,4,16*16*16,f)!=16*16*16){printf("ERR leitura x0\n");return 1;} fclose(f); }
    { FILE *f=fopen(cbin,"rb"); if(!f){printf("ERR: %s\n",cbin);return 1;}
      if(fread(ctx,4,MG_NCAP*2560,f)!=MG_NCAP*2560){printf("ERR leitura ctx\n");return 1;} fclose(f); }

    /* sigmas: ModelSamplingFlux shift + simple_scheduler (12 passos) */
    float mm=(1.15f-0.5f)/3840.0f, b0=0.5f-mm*256.0f;
    float seq_len=(float)(MG_HT*MG_HT);  /* 64 tokens */
    float shift=seq_len*mm+b0;
    float sig[13];
    { /* buffer de 10000 sigmas, amostrado como simple_scheduler */
        float es=expf(shift);
        float s10000[10001];
        for(int i=1;i<=10000;i++){
            float t=(float)i/10000.0f;
            s10000[i]=es/(es+(1.0f/t-1.0f));
        }
        float ss=10000.0f/12.0f;
        for(int st=0;st<12;st++) sig[st]=s10000[10000-(1+(int)(st*ss))];
        sig[12]=0.0f;
    }
    printf("[M3] shift=%.4f | sigma_0=%.4f sigma_11=%.4f\n",shift,sig[0],sig[11]);

    /* euler flow-matching: x += (σ_next − σ)·v */
    static float v[16][16][16];
    for(int st=0;st<12;st++){
        mg_dit(x,ctx,sig[st],v);
        float d=sig[st+1]-sig[st];
        for(int c=0;c<16;c++) for(int y=0;y<16;y++) for(int xx=0;xx<16;xx++)
            x[c][y][xx]+=d*v[c][y][xx];
        printf("  passo %2d: σ=%.4f→%.4f | norma x=%.4f\n",st,sig[st],sig[st+1],mg_norma(&x[0][0][0],16*16*16));
    }
    printf("[M3] latente final norma: %.4f\n",mg_norma(&x[0][0][0],16*16*16));
    { FILE *f=fopen("/tmp/m3-latente-c.bin","wb"); fwrite(x,4,16*16*16,f); fclose(f); }
    printf("[M3] latente salva em /tmp/m3-latente-c.bin (comparar com o torch)\n");
    return 0;
}

static int mg_stage6(const char *home,const char *model_dir){
    MingPaths P; ming_default_paths(&P,home,model_dir);
    char bf16[600]; snprintf(bf16,sizeof bf16,"%s",P.unet);
    char *sl=strrchr(bf16,'/'); if(!sl){printf("caminho invalido\n");return 1;}
    snprintf(sl+1,600-(sl+1-bf16),"ming_image_0.1_design_bf16.safetensors");
    char tools[600],xbin[700],cbin[700];
    { char up[600]; snprintf(up,sizeof up,"%s",bf16);
      char *d=strrchr(up,'/'); if(d)*d=0;
      char *d2=strrchr(up,'/'); if(d2)*d2=0;
      char *d3=strrchr(up,'/'); if(d3)*d3=0;
      char *d4=strrchr(up,'/'); if(d4)*d4=0;  /* BlueBookStudio */
      snprintf(tools,sizeof tools,"%s/motor-c/tools",up); }
    { struct stat stt; if(stat(tools,&stt)!=0){
        const char *h=getenv("HOME");
        if(h) snprintf(tools,sizeof tools,"%s/dev-projetos 3/BlueBookStudio/motor-c/tools",h); } }
    snprintf(xbin,sizeof xbin,"%s/oraculo-x.bin",tools);
    snprintf(cbin,sizeof cbin,"%s/oraculo-ctx.bin",tools);
    printf("[M2] pesos: %s\n",bf16);
    SafIndex ix; char err[256];
    if(saf_load(&ix,bf16,err,sizeof err)!=0){printf("ERR: %s\n",err);return 1;}
    printf("[M2] tensores: %llu\n",(unsigned long long)ix.n_t);
    matvec_set_threads(8);

    static float xc[16][16][16];
    static float ctx[MG_NCAP][2560];
    { FILE *f=fopen(xbin,"rb"); if(!f){printf("ERR: %s\n",xbin);return 1;}
      if(fread(xc,4,16*16*16,f)!=16*16*16){printf("ERR leitura x\n");return 1;} fclose(f); }
    { FILE *f=fopen(cbin,"rb"); if(!f){printf("ERR: %s\n",cbin);return 1;}
      if(fread(ctx,4,MG_NCAP*2560,f)!=MG_NCAP*2560){printf("ERR leitura ctx\n");return 1;} fclose(f); }

    /* t_embedder: [cos,sin](t·1000) → mlp.0 → silu → mlp.2 */
    float temb[256], t0[256], th[1024];
    {
        for(int i=0;i<128;i++){
            float f=expf(-logf(10000.0f)*(float)i/128.0f);
            float a=MG_TIN*f; t0[i]=cosf(a); t0[128+i]=sinf(a);
        }
        float bb[1024];
        { const uint16_t *bp=mg_w(&ix,"t_embedder.mlp.0.bias"); mg_vf(bp,1024,bb); }
        matvec(MG_BF16T,(const uint8_t*)mg_w(&ix,"t_embedder.mlp.0.weight"),1024,256,t0,th);
        for(int j=0;j<1024;j++) th[j]+=bb[j];
        mg_silu(th,1024);
        float bb2[256];
        { const uint16_t *bp=mg_w(&ix,"t_embedder.mlp.2.bias"); mg_vf(bp,256,bb2); }
        matvec(MG_BF16T,(const uint8_t*)mg_w(&ix,"t_embedder.mlp.2.weight"),256,1024,th,temb);
        for(int j=0;j<256;j++) temb[j]+=bb2[j];
    }
    printf("[M2dt2] temb 0-7: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
        temb[0],temb[1],temb[2],temb[3],temb[4],temb[5],temb[6],temb[7]);
    /* cap_embedder: RMSNorm(2560) → Linear(2560→3840)
       cap stride 2560; capout stride 3840 — não confundir. */
    static float cap[MG_NCAP][2560], capout[MG_NCAP][MG_DIM];
    {
        float wn[2560]; const uint16_t *wp=mg_w(&ix,"cap_embedder.0.weight"); mg_vf(wp,2560,wn);
        for(int i=0;i<MG_NCAP;i++) mg_rms(ctx[i],wn,2560,1e-5f,cap[i]);
        float bb[MG_DIM]; const uint16_t *bp=mg_w(&ix,"cap_embedder.1.bias"); mg_vf(bp,MG_DIM,bb);
        mg_lin(mg_w(&ix,"cap_embedder.1.weight"),bb,MG_DIM,2560,cap[0],MG_NCAP,capout[0]);
    }
    /* patchify (ordem interna p1,p2,c) + x_embedder */
    static float img[MG_NIMG][MG_DIM];
    {
        static float pat[MG_NIMG][64];
        for(int hi=0;hi<MG_HT;hi++) for(int wj=0;wj<MG_HT;wj++){
            float *p=pat[hi*MG_HT+wj];
            for(int p1=0;p1<2;p1++) for(int p2=0;p2<2;p2++) for(int c=0;c<16;c++)
                p[(p1*2+p2)*16+c]=xc[c][hi*2+p1][wj*2+p2];
        }
        float bb[MG_DIM]; const uint16_t *bp=mg_w(&ix,"x_embedder.bias"); mg_vf(bp,MG_DIM,bb);
        mg_lin(mg_w(&ix,"x_embedder.weight"),bb,MG_DIM,64,pat[0],MG_NIMG,img[0]);
    }
    /* posições + freqs: cap=(arange+1,0,0); img=(ceil(32/32)+1, h, w)=(33,h,w) */
    static int pos3[MG_NTOT_R][3];
    static float cs[MG_NTOT_R][64], sn[MG_NTOT_R][64];
    for(int i=0;i<MG_NCAP;i++){ pos3[i][0]=i+1; pos3[i][1]=0; pos3[i][2]=0; mg_freqs(pos3[i],cs[i],sn[i]); }
    for(int i=0;i<MG_NIMG;i++){
        int hi=i/MG_HT, wj=i%MG_HT;
        pos3[MG_NCAP+i][0]=MG_NCAP+1; pos3[MG_NCAP+i][1]=hi; pos3[MG_NCAP+i][2]=wj;
        mg_freqs(pos3[MG_NCAP+i],cs[MG_NCAP+i],sn[MG_NCAP+i]);
    }
    static float t1[MG_NTOT_R][MG_DIM], t2[MG_NTOT_R][MG_FFN], t3[MG_NTOT_R][3*MG_DIM], t4[MG_NTOT_R][MG_FFN];
    /* context_refiner (2 blocos, não modulados) sobre o cap_embedder output */
    for(int b=0;b<2;b++){
        char pref[64]; snprintf(pref,64,"context_refiner.%d",b);
        mg_block(&ix,pref,MG_NCAP,capout[0],NULL,t1[0],t2[0],t3[0],t4[0],cs[0],sn[0]);
        printf("  context_refiner_%d: %.4f\n",b,mg_norma(capout[0],(long)MG_NCAP*MG_DIM));
    }
    /* noise_refiner (2 blocos, modulados) sobre os tokens da imagem */
    for(int b=0;b<2;b++){
        char pref[64]; snprintf(pref,64,"noise_refiner.%d",b);
        mg_block(&ix,pref,MG_NIMG,img[0],temb,t1[0],t2[0],t3[0],t4[0],cs[MG_NCAP],sn[MG_NCAP]);
        printf("  noise_refiner_%d: %.4f\n",b,mg_norma(img[0],(long)MG_NIMG*MG_DIM));
    }
    /* concat [cap refinado; img refinado] */
    static float X[MG_NTOT][MG_DIM];
    for(int i=0;i<MG_NCAP;i++) memcpy(X[i],capout[i],MG_DIM*sizeof(float));
    memcpy(X+MG_NCAP,img,sizeof img);
    /* 30 layers */
    for(int b=0;b<30;b++){
        char pref[64]; snprintf(pref,64,"layers.%d",b);
        mg_block(&ix,pref,MG_NTOT,X[0],temb,t1[0],t2[0],t3[0],t4[0],cs[0],sn[0]);
        printf("  layer_%02d: %.4f\n",b,mg_norma(X[0],(long)MG_NTOT*MG_DIM));
    }
    /* final_layer + unpatchify + -output */
    static float out[MG_NTOT][64]; static float IMG[16][16][16];
    {
        float sc[MG_DIM], tsi[256], bb[MG_DIM];
        { const uint16_t *bp=mg_w(&ix,"final_layer.adaLN_modulation.1.bias"); mg_vf(bp,MG_DIM,bb); }
        mg_silu(temb,256); memcpy(tsi,temb,256*sizeof(float));
        matvec(MG_BF16T,(const uint8_t*)mg_w(&ix,"final_layer.adaLN_modulation.1.weight"),MG_DIM,256,tsi,sc);
        for(int j=0;j<MG_DIM;j++) sc[j]+=bb[j];
        for(int i=0;i<MG_NTOT;i++){
            float l[MG_DIM]; mg_ln(X[i],MG_DIM,1e-6f,l);
            for(int j=0;j<MG_DIM;j++) X[i][j]=l[j]*(1.0f+sc[j]);
        }
        float bb2[64]; const uint16_t *bp=mg_w(&ix,"final_layer.linear.bias"); mg_vf(bp,64,bb2);
        mg_lin(mg_w(&ix,"final_layer.linear.weight"),bb2,64,MG_DIM,X[0],MG_NTOT,out[0]);
        for(int hi=0;hi<MG_HT;hi++) for(int wj=0;wj<MG_HT;wj++){
            float *o=out[MG_NCAP+hi*MG_HT+wj];
            for(int p1=0;p1<2;p1++) for(int p2=0;p2<2;p2++) for(int c=0;c<16;c++)
                IMG[c][hi*2+p1][wj*2+p2]=-o[(p1*2+p2)*16+c];
        }
    }
    printf("[M2] saida_norma: %.4f\n",mg_norma(&IMG[0][0][0],16*16*16));
    double sm=0,am=0;
    for(int c=0;c<16;c++) for(int y=0;y<16;y++) for(int xx=0;xx<16;xx++){
        sm+=(double)IMG[c][y][xx]; float a=fabsf(IMG[c][y][xx]); if(a>am) am=a;
    }
    printf("[M2] saida_soma: %.4f\n",sm);
    printf("[M2] saida_absmax: %.4f\n",am);
    saf_free(&ix);
    return 0;
}
