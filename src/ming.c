/* ming.c — gerenciador Ming Image (difusao) em C, isolado. Stage 0: inventario safetensors. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "motor.h"
#include <math.h>
#include "gpu.h"

static int mg_file_exists(const char *p){ struct stat st; return p&&p[0]&&stat(p,&st)==0&&S_ISREG(st.st_mode); }
static void mg_path_join(char *o,size_t n,const char *a,const char *b){
    if(!a||!a[0]){snprintf(o,n,"%s",b?b:"");return;}
    size_t la=strlen(a); if(la && a[la-1]=='/') la--;
    snprintf(o,n,"%.*s/%s",(int)la,a,b?b:"");
}

typedef struct { char root[512]; char unet[512]; char te[512]; char vae[512]; } MingPaths;

static void ming_default_paths(MingPaths *p, const char *home, const char *model_dir){
    memset(p,0,sizeof*p);
    if (model_dir && model_dir[0]) {
        snprintf(p->root,sizeof p->root,"%s",model_dir);
        mg_path_join(p->unet,sizeof p->unet,p->root,"ming_image_0.1_design_int8_convrot.safetensors");
        mg_path_join(p->te,sizeof p->te,p->root,"ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors");
        mg_path_join(p->vae,sizeof p->vae,p->root,"ming_image_vae_bf16.safetensors");
        return;
    }
    char c0[512],c1[512],c2[512],c3[512];
    mg_path_join(c0,sizeof c0,home,"dev-projetos 3/BlueBookStudio/ComfyUI/models");
    mg_path_join(c1,sizeof c1,home,"../dev-projetos 3/BlueBookStudio/ComfyUI/models");
    mg_path_join(c2,sizeof c2,home,"../../dev-projetos 3/BlueBookStudio/ComfyUI/models");
    mg_path_join(c3,sizeof c3,home,"BlueBookStudio/ComfyUI/models");
    const char *cands[5]={c0,c1,c2,c3,NULL};
    for (int i=0;cands[i];i++){
        char probe[512]; mg_path_join(probe,sizeof probe,cands[i],"diffusion_models/ming_image_0.1_design_int8_convrot.safetensors");
        if (mg_file_exists(probe)){ snprintf(p->root,sizeof p->root,"%s",cands[i]); break; }
    }
    if (!p->root[0]) snprintf(p->root,sizeof p->root,"%s",c0);
    mg_path_join(p->unet,sizeof p->unet,p->root,"diffusion_models/ming_image_0.1_design_int8_convrot.safetensors");
    mg_path_join(p->te,sizeof p->te,p->root,"text_encoders/ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors");
    mg_path_join(p->vae,sizeof p->vae,p->root,"vae/ming_image_vae_bf16.safetensors");
}

static void mg_print_inv(SafIndex *ix, const char *label){
    printf("[%s] %llu tensores\n", label, (unsigned long long)ix->n_t);
    for (uint64_t i=0;i<ix->n_t && i<5;i++) printf("  %s  %s\n", ix->t[i].name, saf_dtype_name(ix->t[i].dtype));
}

#include "ming_m2.inc"
#include "ming_vae.inc"

int ming_run(const char *home, const char *model_dir, int stage){
    MingPaths P; ming_default_paths(&P, home, model_dir);
    printf("ming stage %d — inventario\n", stage);
    printf("  root: %s\n  unet: %s [%s]\n  te:   %s [%s]\n  vae:  %s [%s]\n",
        P.root, P.unet, mg_file_exists(P.unet)?"presente":"AUSENTE",
        P.te, mg_file_exists(P.te)?"presente":"AUSENTE",
        P.vae, mg_file_exists(P.vae)?"presente":"AUSENTE");
    if (stage==0){
        int ok=1;
        SafIndex ix; char err[256];
        if (mg_file_exists(P.unet)){ if(saf_load(&ix,P.unet,err,sizeof err)==0){ mg_print_inv(&ix,"unet"); saf_free(&ix);} else {printf("ERR unet: %s\n",err); ok=0;} }
        if (mg_file_exists(P.te)){ if(saf_load(&ix,P.te,err,sizeof err)==0){ mg_print_inv(&ix,"text_encoder"); saf_free(&ix);} else {printf("ERR te: %s\n",err); ok=0;} }
        if (mg_file_exists(P.vae)){ if(saf_load(&ix,P.vae,err,sizeof err)==0){ mg_print_inv(&ix,"vae"); saf_free(&ix);} else {printf("ERR vae: %s\n",err); ok=0;} }
        printf(ok?"[OK] stage 0 concluido.\n":"[FAIL] stage 0.\n");
        return ok?0:1;
    }
    if (stage==1){
        /* dump completo de chaves/shapes para planejar F1 */
        const char *files[3]={P.unet,P.te,P.vae};
        const char *labels[3]={"unet","text_encoder","vae"};
        for (int f=0;f<3;f++){
            if (!mg_file_exists(files[f])) continue;
            SafIndex ix; char err[256];
            if (saf_load(&ix,files[f],err,sizeof err)!=0){ printf("ERR %s: %s\n",labels[f],err); continue; }
            char outp[512]; snprintf(outp,sizeof outp,"/tmp/ming_%s_tensors.txt",labels[f]);
            FILE *fp=fopen(outp,"w");
            for (uint64_t i=0;i<ix.n_t;i++){
                SafTensor *t=&ix.t[i];
                fprintf(fp,"%s  %s  [",t->name,saf_dtype_name(t->dtype));
                for (int d=0;d<t->ndim;d++) fprintf(fp,"%s%llu",(d?",":""),(unsigned long long)t->dims[d]);
                fprintf(fp,"]\n");
            }
            fclose(fp);
            printf("[%s] %llu tensores -> %s\n",labels[f],(unsigned long long)ix.n_t,outp);
            saf_free(&ix);
        }
        printf("[OK] stage 1: inventario completo dumpado em /tmp/ming_*_tensors.txt\n");
        return 0;
    }
    if (stage==2){
        /* smoke x_embedder: linear 64 -> 3840 */
        SafIndex ix; char err[256];
        if (saf_load(&ix,P.unet,err,sizeof err)!=0){ printf("ERR: %s\n",err); return 1; }
        /* carrega bf16 -> f32 */
        SafTensor *tw=saf_find(&ix,"x_embedder.weight"); SafTensor *tb=saf_find(&ix,"x_embedder.bias");
        printf("x_embedder.weight shape:"); for(int d=0;d<tw->ndim;d++) printf(" %llu",(unsigned long long)tw->dims[d]); printf("\n");
        printf("x_embedder.bias   shape:"); for(int d=0;d<tb->ndim;d++) printf(" %llu",(unsigned long long)tb->dims[d]); printf("\n");
        /* smoke: input 64 ones -> output 3840 */
        int in=64,out=3840;
        float *inp=calloc(in,sizeof(float)); for(int i=0;i<in;i++) inp[i]=1.0f;
        float *res=calloc(out,sizeof(float));
        const uint8_t *dw=saf_data(&ix,tw); const uint8_t *db=saf_data(&ix,tb);
        /* bf16 weights */
        for (int o=0;o<out;o++){
            float acc=0;
            for (int i=0;i<in;i++){
                uint16_t h=*(const uint16_t*)(dw+(o*in+i)*2);
                acc += saf_bf16_to_f32(h)*inp[i];
            }
            uint16_t hb=*(const uint16_t*)(db+o*2);
            res[o]=acc+saf_bf16_to_f32(hb);
        }
        /* rms */
        double s2=0; for(int i=0;i<out;i++) s2+=res[i]*res[i];
        printf("x_embedder smoke: out=%d rms=%.6f (finito=%s)\n", out, sqrt(s2/out),
            (s2==s2 && s2<1e12)?"sim":"nao");
        free(inp); free(res);
        saf_free(&ix);
        printf("[OK] stage 2: x_embedder smoke.\n");
        return 0;
    }
    if (stage==3){
        SafIndex ix; char err[256];
        if (saf_load(&ix,P.unet,err,sizeof err)!=0){ printf("ERR: %s\n",err); return 1; }
        /* t_embedder: mlp 0 (256->1024) + mlp 2 (1024->256), sinusoidal input t=0 */
        /* sinusoidal embedding dim 256 for t=0 */
        int in=256,mid=1024,out=256;
        float *x=calloc(in,sizeof(float)); /* t=0 -> sin/cos of 0 */
        for (int i=0;i<in/2;i++){ x[2*i]=sinf(0); x[2*i+1]=cosf(0); }
        /* mlp0 */
        float *h=calloc(mid,sizeof(float));
        SafTensor *w0=saf_find(&ix,"t_embedder.mlp.0.weight"); SafTensor *b0=saf_find(&ix,"t_embedder.mlp.0.bias");
        const uint8_t *dw0=saf_data(&ix,w0); const uint8_t *db0=saf_data(&ix,b0);
        for (int o=0;o<mid;o++){ float acc=0; for(int i=0;i<in;i++){ uint16_t hh=*(const uint16_t*)(dw0+(o*in+i)*2); acc+=saf_bf16_to_f32(hh)*x[i]; } uint16_t hb=*(const uint16_t*)(db0+o*2); h[o]=acc+saf_bf16_to_f32(hb); if(h[o]<0) h[o]=0; /* silu approx: relu-ish smoke */ }
        /* mlp2 */
        float *res=calloc(out,sizeof(float));
        SafTensor *w2=saf_find(&ix,"t_embedder.mlp.2.weight"); SafTensor *b2=saf_find(&ix,"t_embedder.mlp.2.bias");
        const uint8_t *dw2=saf_data(&ix,w2); const uint8_t *db2=saf_data(&ix,b2);
        for (int o=0;o<out;o++){ float acc=0; for(int i=0;i<mid;i++){ uint16_t hh=*(const uint16_t*)(dw2+(o*mid+i)*2); acc+=saf_bf16_to_f32(hh)*h[i]; } uint16_t hb=*(const uint16_t*)(db2+o*2); res[o]=acc+saf_bf16_to_f32(hb); }
        double s2=0; for(int i=0;i<out;i++) s2+=res[i]*res[i];
        printf("t_embedder smoke: out=%d rms=%.6f (finito=%s)\n", out, sqrt(s2/out), (s2==s2 && s2<1e12)?"sim":"nao");
        free(x); free(h); free(res);
        saf_free(&ix);
        printf("[OK] stage 3: t_embedder smoke.\n");
        return 0;
    }
    if (stage==4){
        SafIndex ix; char err[256];
        if (saf_load(&ix,P.unet,err,sizeof err)!=0){ printf("ERR: %s\n",err); return 1; }
        /* cap_embedder.1: linear 2560 -> 3840 */
        int in=2560,out=3840;
        float *inp=calloc(in,sizeof(float)); for(int i=0;i<in;i++) inp[i]=0.1f;
        float *res=calloc(out,sizeof(float));
        SafTensor *w=saf_find(&ix,"cap_embedder.1.weight"); SafTensor *b=saf_find(&ix,"cap_embedder.1.bias");
        const uint8_t *dw=saf_data(&ix,w); const uint8_t *db=saf_data(&ix,b);
        for (int o=0;o<out;o++){ float acc=0; for(int i=0;i<in;i++){ uint16_t hh=*(const uint16_t*)(dw+(o*in+i)*2); acc+=saf_bf16_to_f32(hh)*inp[i]; } uint16_t hb=*(const uint16_t*)(db+o*2); res[o]=acc+saf_bf16_to_f32(hb); }
        double s2=0; for(int i=0;i<out;i++) s2+=res[i]*res[i];
        printf("cap_embedder smoke: out=%d rms=%.6f (finito=%s)\n", out, sqrt(s2/out), (s2==s2 && s2<1e12)?"sim":"nao");
        free(inp); free(res);
        saf_free(&ix);
        printf("[OK] stage 4: cap_embedder smoke.\n");
        return 0;
    }
    if (stage==5){
        printf("noise_refiner usa quantizacao int8 convrot (weight_scale).\n");
        printf("Tensors de escala: noise_refiner.*.weight_scale (F32) + pesos int8.\n");
        printf("VAE e bf16 (mais simples). UNet/text-encoder sao int8 convrot.\n");
        printf("Caminho recomendado (F1): converter offline int8->bf16/f32 via Python\n");
        printf("(one-shot, mesmo padrao do musetalk_convert.py) e motor C trabalha com bf16/f32.\n");
        printf("[OK] stage 5: diagnostico.\n");
        return 0;
    }

    if (stage==6) return mg_stage6(home, model_dir);
    if (stage==7) return mg_stage7(home, model_dir);
    if (stage==8) return mg_stage8(home, model_dir);
    if (stage==9) return mg_stage9(home, model_dir);
    if (stage==10) return mg_stage10(home, model_dir);
    printf("stage %d ainda nao implementado (F6+).\n", stage);
    return 0;
}

/* ============ M6: ming_gen_run — geração completa 100% casa ============
   seed determinístico (xorshift64) → ruído → 12 passos euler (mg_dit_r,
   com refs opcionais) → latente ÷8.0064 → decode VAE (v_decode) → PNG.
   ref_path: .bin com 16×16×16 floats (latente ref JÁ ×8.0064). */
static uint64_t mg_rng_state;
static uint64_t mg_rng_next(void){
    mg_rng_state ^= mg_rng_state >> 12;
    mg_rng_state ^= mg_rng_state << 25;
    mg_rng_state ^= mg_rng_state >> 27;
    return mg_rng_state * 2685821657736338717ULL;
}
static float mg_rng_norm(void){ /* normal aproximada (Box-Muller sobre uint64) */
    double u1 = ((double)(mg_rng_next() >> 11) + 1.0) / 9007199254740992.0;
    double u2 = ((double)(mg_rng_next() >> 11) + 1.0) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

int ming_gen_run(const char *home, const char *model_dir,
                 const char *prompt, int seed,
                 const char *ref_path, const char *out_path,
                 int hm, int wm){
    gpu_init();  /* GPU se disponível; fallback CPU automático */
    if (hm < 1 || wm < 1 || hm > MING_GRADE_MAX || wm > MING_GRADE_MAX) {
        printf("grade inválida (1..%d): %dx%d\n", MING_GRADE_MAX, hm, wm);
        return 1;
    }
    int lh = 2 * hm, lw = 2 * wm, hw = lh * lw;
    MingPaths P; ming_default_paths(&P, home, model_dir);
    char bf16[600]; snprintf(bf16, sizeof bf16, "%s", P.unet);
    char *sl = strrchr(bf16, '/'); if (!sl) { printf("caminho invalido\n"); return 1; }
    snprintf(sl + 1, 600 - (sl + 1 - bf16), "ming_image_0.1_design_bf16.safetensors");
    char tools[700];
    { static const char *cand[] = { "%s/motor-c/tools",
          "%s/dev-projetos 3/BlueBookStudio/motor-c/tools", 0 };
      struct stat stt; int ok = 0;
      for (int i = 0; cand[i] && !ok; i++) { snprintf(tools, sizeof tools, cand[i], home); if (stat(tools, &stt) == 0) ok = 1; }
      if (!ok) { printf("ERR: motor-c/tools não achado a partir de %s\n", home); return 1; } }
    /* ctx real do Text Encoder V2 (thinker + connector + cache por prompt) */
    float *caps = NULL, *direct = NULL; int ncap = 0, ndirect = 0;
    printf("[M6] TE V2: prompt '%s'\n", prompt ? prompt : "");
    if (!prompt || !prompt[0]) { printf("ERR: prompt vazio (TE V2 exige prompt)\n"); return 1; }
    if (ming_te_ctx(home, prompt, &caps, &ncap, &direct, &ndirect) != 0) return 1;
    printf("[M6] pesos: %s\n", bf16);
    mg_carregar(bf16);
    matvec_set_threads(8);

    float *x = (float*)malloc((size_t)16 * hw * sizeof(float));
    float *v = (float*)malloc((size_t)16 * hw * sizeof(float));
    if (!x || !v) { printf("ERR: malloc latente\n"); return 1; }
    /* (oraculo-ctx.bin aposentado — ctx vem do TE V2 em caps/direct) */

    float *refs = NULL; int nref = 0;
    if (ref_path && ref_path[0]) {
        FILE *f = fopen(ref_path, "rb");
        if (!f) { printf("ERR: ref %s\n", ref_path); return 1; }
        refs = (float*)malloc((size_t)16 * hw * sizeof(float));
        if (fread(refs, 4, (size_t)16 * hw, f) != (size_t)16 * hw) { printf("ERR leitura ref\n"); return 1; }
        fclose(f); nref = 1;
        printf("[M6] ref carregado: norma %.4f\n", mg_norma(refs, 16 * hw));
    }

    /* ruído com seed determinístico */
    mg_rng_state = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(uint32_t)seed * 0x9E3779B1ULL);
    for (long i = 0; i < (long)16 * hw; i++) x[i] = mg_rng_norm();
    printf("[M6] seed=%d | grade %dx%d (latente %dx%d) | ruído norma %.4f\n",
           seed, hm, wm, lh, lw, mg_norma(x, 16 * hw));

    /* sigmas: ModelSamplingFlux shift + simple_scheduler (12 passos) */
    float mm = (1.15f - 0.5f) / 3840.0f, b0 = 0.5f - mm * 256.0f;
    float seq_len = (float)(hm * wm);
    float shift = seq_len * mm + b0;
    float sig[13];
    { float es = expf(shift);
      float s10000[10001];
      for (int i = 1; i <= 10000; i++) {
          float t = (float)i / 10000.0f;
          s10000[i] = es / (es + (1.0f / t - 1.0f));
      }
      float ss = 10000.0f / 12.0f;
      for (int st = 0; st < 12; st++) sig[st] = s10000[10000 - (1 + (int)(st * ss))];
      sig[12] = 0.0f; }

    for (int st = 0; st < 12; st++) {
        mg_dit_r(x, hm, wm, caps, ncap, direct, ndirect, sig[st], v, nref ? refs : 0, nref);
        float d = sig[st + 1] - sig[st];
        for (long i = 0; i < (long)16 * hw; i++) x[i] += d * v[i];
        printf("  passo %2d: σ=%.4f→%.4f | norma x=%.4f\n",
               st, sig[st], sig[st + 1], mg_norma(x, 16 * hw));
    }
    printf("[M6] latente final norma %.4f\n", mg_norma(x, 16 * hw));

    /* process_latent_out: ÷ 8.0064 antes do decode */
    for (long i = 0; i < (long)16 * hw; i++) x[i] /= 8.0064f;

    SafIndex ix; char err[256];
    if (saf_load(&ix, P.vae, err, sizeof err) != 0) { printf("ERR VAE: %s\n", err); return 1; }
    unsigned char *rgb = NULL; int W = 0, H = 0;
    if (v_decode_full(&ix, tools, x, lh, lw, &rgb, &W, &H) != 0) { printf("ERR: v_decode\n"); return 1; }
    saf_free(&ix);
    v_png(out_path ? out_path : "/tmp/ming-gen.png", rgb, W, H);
    free(rgb); free(x); free(v); if (refs) free(refs); free(caps); free(direct);
    printf("[M6] imagem salva: %s (%dx%d)\n", out_path ? out_path : "/tmp/ming-gen.png", W, H);
    return 0;
}
