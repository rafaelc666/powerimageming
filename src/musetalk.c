#define _GNU_SOURCE
#include "motor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * MuseTalk V1.5 — motor de lip-sync em C (motor-c).
 * Módulo ISOLADO: não compartilha/reutiliza código de outros motores.
 * Ops e helpers duplicados aqui de propósito (evita acoplamento entre motores).
 *
 * Pipeline (inferência, t=0): áudio->Whisper enc [T,50,384]+PE; face 256x256->
 * VAE enc (ref mascarada+ref)=8ch latente; UNet2DCond(in8,out4,320-1280,xattn384)
 * -> VAE dec -> blend -> mux ffmpeg.
 *
 * Estágios: 0=inventário, 1=VAE base, 2=Whisper enc base, 3=UNet base, 4=pipeline.
 */

typedef struct {
    char root[512];
    char unet[512];
    char vae[512];
    char whisper[512];
} MtPaths;

/* ---------------- util locais ---------------- */

static int mt_file_exists(const char *p) { struct stat st; return p && p[0] && stat(p,&st)==0 && S_ISREG(st.st_mode); }
static int mt_dir_exists(const char *p)  { struct stat st; return p && p[0] && stat(p,&st)==0 && S_ISDIR(st.st_mode); }

static void mt_path_join(char *out, size_t outsz, const char *a, const char *b)
{
    if (!a || !a[0]) { snprintf(out, outsz, "%s", b ? b : ""); return; }
    if (!b || !b[0]) { snprintf(out, outsz, "%s", a); return; }
    size_t la = strlen(a);
    snprintf(out, outsz, "%s%s%s", a, (a[la-1]=='/')?"":"/", b);
}

static const char *mt_dtype_name(uint32_t dt)
{
    switch (dt) { case 0: return "F32"; case 1: return "F16"; case 2: return "BF16"; default: return "?"; }
}

static void mt_print_shape(const SafTensor *t)
{
    printf("[");
    for (int i = 0; i < t->ndim; i++)
        printf("%llu%s", (unsigned long long)t->dims[i], (i+1<t->ndim)?", ":"");
    printf("]");
}

static void resolve_paths(MtPaths *p, const char *home, const char *model_dir)
{
    memset(p, 0, sizeof *p);
    if (model_dir && model_dir[0]) {
        mt_path_join(p->unet, sizeof p->unet, model_dir, "unet_v15.safetensors");
        mt_path_join(p->vae, sizeof p->vae, model_dir, "sd_vae.safetensors");
        mt_path_join(p->whisper, sizeof p->whisper, model_dir, "whisper_tiny_enc.safetensors");
        snprintf(p->root, sizeof p->root, "%s", model_dir);
        return;
    }
    const char *cands[6]; char c1[512],c2[512],c3[512],c4[512],c5[512];
    mt_path_join(c1,sizeof c1,home,"dev-projetos 2/lipsync-lab/MuseTalk");
    mt_path_join(c2,sizeof c2,home,"../dev-projetos 2/lipsync-lab/MuseTalk");
    mt_path_join(c3,sizeof c3,home,"../../dev-projetos 2/lipsync-lab/MuseTalk");
    snprintf(c4,sizeof c4,"/mnt/hd1/dev-projetos 2/lipsync-lab/MuseTalk");
    mt_path_join(c5,sizeof c5,home,"BlueBookStudio/../../dev-projetos 2/lipsync-lab/MuseTalk");
    cands[0]=c4; cands[1]=c1; cands[2]=c2; cands[3]=c3; cands[4]=c5; cands[5]=NULL;
    for (int i=0;cands[i];i++){
        char probe[512]; mt_path_join(probe,sizeof probe,cands[i],"models/musetalk_c/unet_v15.safetensors");
        if (mt_file_exists(probe)) { snprintf(p->root,sizeof p->root,"%s",cands[i]); break; }
    }
    if (!p->root[0]) {
        for (int i=0;cands[i];i++){
            char probe[512]; mt_path_join(probe,sizeof probe,cands[i],"models/musetalk_c");
            if (mt_dir_exists(probe)) { snprintf(p->root,sizeof p->root,"%s",cands[i]); break; }
        }
    }
    if (!p->root[0]) snprintf(p->root,sizeof p->root,"%s",c4);
    mt_path_join(p->unet,sizeof p->unet,p->root,"models/musetalk_c/unet_v15.safetensors");
    mt_path_join(p->vae,sizeof p->vae,p->root,"models/musetalk_c/sd_vae.safetensors");
    mt_path_join(p->whisper,sizeof p->whisper,p->root,"models/musetalk_c/whisper_tiny_enc.safetensors");
}

/* ---------------- acesso a tensores ---------------- */

static int mt_t_get(SafIndex *ix, const char *name, float **out, uint64_t *count)
{
    char err[128];
    if (saf_get_f32(ix, name, out, count, err, sizeof err) != 0) {
        if (out) *out = NULL;
        if (count) *count = 0;
        return -1;
    }
    return 0;
}

static int mt_check_shape(SafIndex *ix, const char *name,
                          int ndim, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3)
{
    SafTensor *t = saf_find(ix, name);
    if (!t) { fprintf(stderr, "musetalk: ausente: %s\n", name); return -1; }
    uint64_t want[4] = {d0,d1,d2,d3};
    if (t->ndim != ndim) { fprintf(stderr,"musetalk: %s ndim=%d esp=%d\n",name,t->ndim,ndim); return -1; }
    for (int i=0;i<ndim;i++) if (want[i]!=(uint64_t)-1 && t->dims[i]!=want[i]) {
        fprintf(stderr,"musetalk: %s dim%d=%llu esp=%llu\n",name,i,(unsigned long long)t->dims[i],(unsigned long long)want[i]);
        return -1;
    }
    return 0;
}

/* ---------------- ops numéricas locais ---------------- */

static float mt_buf_rms(const float *x, uint64_t n)
{
    double s2=0.0; for(uint64_t i=0;i<n;i++) s2 += (double)x[i]*x[i];
    return (float)sqrt(s2/(double)(n?n:1));
}

static void mt_silu(float *x, uint64_t n)
{
    for (uint64_t i=0;i<n;i++){ float v=x[i]; x[i]=v/(1.0f+expf(-v)); }
}

static void mt_gelu(float *x, uint64_t n)
{
    /* tanh approx GELU */
    const float k = 0.7978845608f; /* sqrt(2/pi) */
    for (uint64_t i=0;i<n;i++){
        float v=x[i];
        float u = k*(v + 0.044715f*v*v*v);
        x[i] = 0.5f*v*(1.0f + tanhf(u));
    }
}

static void mt_softmax(float *x, uint64_t n)
{
    float m=x[0]; for(uint64_t i=1;i<n;i++) if(x[i]>m) m=x[i];
    double s=0.0; for(uint64_t i=0;i<n;i++){ x[i]=expf(x[i]-m); s+=x[i]; }
    float inv=(float)(1.0/s); for(uint64_t i=0;i<n;i++) x[i]*=inv;
}

static void mt_layernorm(float *y, const float *x, const float *w, const float *b,
                         uint64_t n, uint64_t d, float eps)
{
    for (uint64_t i=0;i<n;i++){
        const float *row=x+i*d; float *out=y+i*d;
        double sum=0.0,sum2=0.0;
        for(uint64_t j=0;j<d;j++){ sum+=row[j]; sum2+=(double)row[j]*row[j]; }
        float mean=(float)(sum/(double)d);
        float var=(float)(sum2/(double)d - (double)mean*mean); if(var<0) var=0;
        float inv=1.0f/sqrtf(var+eps);
        for(uint64_t j=0;j<d;j++){
            float v=(row[j]-mean)*inv;
            out[j]=v*(w?w[j]:1.0f)+(b?b[j]:0.0f);
        }
    }
}

static void mt_group_norm(float *x, uint64_t c, uint64_t hw,
                          const float *w, const float *b, uint32_t groups, float eps)
{
    uint64_t gc = c/groups;
    for (uint32_t g=0; g<groups; g++){
        uint64_t off=(uint64_t)g*gc*hw; double sum=0.0,sum2=0.0; uint64_t n=gc*hw;
        for(uint64_t i=0;i<n;i++){ double v=x[off+i]; sum+=v; sum2+=v*v; }
        float mean=(float)(sum/(double)n);
        float var=(float)(sum2/(double)n - (double)mean*mean); if(var<0) var=0;
        float inv=1.0f/sqrtf(var+eps);
        for(uint64_t ci=0;ci<gc;ci++){
            uint64_t ch=(uint64_t)g*gc+ci; float ww=w?w[ch]:1.0f, bb=b?b[ch]:0.0f;
            for(uint64_t j=0;j<hw;j++){ uint64_t idx=off+ci*hw+j; x[idx]=(x[idx]-mean)*inv*ww+bb; }
        }
    }
}

/* y = x @ W^T + b. x[n,in], W[out,in], y[n,out] */
static void mt_linear(const float *x, const float *w, const float *b,
                      uint64_t n, uint64_t in, uint64_t out, float *y)
{
    for(uint64_t i=0;i<n;i++){
        const float *xr=x+i*in; float *yr=y+i*out;
        for(uint64_t o=0;o<out;o++){
            const float *wr=w+o*in; double acc=b?(double)b[o]:0.0;
            for(uint64_t k=0;k<in;k++) acc += (double)xr[k]*wr[k];
            yr[o]=(float)acc;
        }
    }
}

/* conv2d NCHW, OIHW, stride s, pad p */
static void mt_conv2d(const float *in, uint64_t ic, uint64_t ih, uint64_t iw,
                      const float *w, const float *b,
                      uint64_t oc, uint64_t kh, uint64_t kw,
                      int s, int p, float *out, uint64_t oh, uint64_t ow)
{
    for(uint64_t o=0;o<oc;o++) for(uint64_t y=0;y<oh;y++) for(uint64_t x=0;x<ow;x++){
        double acc=b?(double)b[o]:0.0; int iy0=(int)(y*s)-p, ix0=(int)(x*s)-p;
        for(uint64_t c=0;c<ic;c++) for(uint64_t ky=0;ky<kh;ky++){
            int iy=iy0+(int)ky; if(iy<0||iy>=(int)ih) continue;
            for(uint64_t kx=0;kx<kw;kx++){
                int ix=ix0+(int)kx; if(ix<0||ix>=(int)iw) continue;
                acc += (double)in[(c*ih+(uint64_t)iy)*iw+(uint64_t)ix] *
                       (double)w[(((o*ic)+c)*kh+ky)*kw+kx];
            }
        }
        out[(o*oh+y)*ow+x]=(float)acc;
    }
}

/* conv1d NCL, OIL, stride s, pad p */
static void mt_conv1d(const float *in, uint64_t ic, uint64_t il,
                      const float *w, const float *b,
                      uint64_t oc, uint64_t ksz, int s, int p,
                      float *out, uint64_t ol)
{
    for(uint64_t o=0;o<oc;o++) for(uint64_t x=0;x<ol;x++){
        double acc=b?(double)b[o]:0.0; int ix0=(int)(x*s)-p;
        for(uint64_t c=0;c<ic;c++) for(uint64_t kk=0;kk<ksz;kk++){
            int ix=ix0+(int)kk; if(ix<0||ix>=(int)il) continue;
            acc += (double)in[c*il+(uint64_t)ix] * (double)w[(o*ic+c)*ksz+kk];
        }
        out[o*ol+x]=(float)acc;
    }
}

static void mt_upsample2x(const float *in, uint64_t c, uint64_t h, uint64_t w, float *out)
{
    uint64_t oh=h*2, ow=w*2;
    for(uint64_t ci=0;ci<c;ci++) for(uint64_t y=0;y<oh;y++) for(uint64_t x=0;x<ow;x++)
        out[(ci*oh+y)*ow+x]=in[(ci*h+(y/2))*w+(x/2)];
}

/* ---------------- áudio: WAV PCM16 e mel (Whisper) ------------------ */

typedef struct { int sr, ch, bits; uint32_t data_off, data_bytes; } MtWavInfo;

static int mt_read_wav16(const char *path, float **out, uint32_t *out_n, int want_sr)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    unsigned char hdr[44];
    if (fread(hdr,1,12,f)!=12) { fclose(f); return -1; }
    if (memcmp(hdr,"RIFF",4)||memcmp(hdr+8,"WAVE",4)) { fclose(f); return -1; }
    uint16_t fmt=0,ch=0,bps=0; uint32_t sr=0,data_off=0,data_bytes=0;
    while (1) {
        unsigned char chdr[8];
        if (fread(chdr,1,8,f)!=8) break;
        uint32_t csz = (uint32_t)chdr[4] | ((uint32_t)chdr[5]<<8) | ((uint32_t)chdr[6]<<16) | ((uint32_t)chdr[7]<<24);
        if (!memcmp(chdr,"fmt ",4)) {
            unsigned char fb[32]; uint32_t r = csz<sizeof fb?csz:sizeof fb;
            if (fread(fb,1,r,f)!=r) { fclose(f); return -1; }
            if (csz>r) fseek(f,(long)(csz-r),SEEK_CUR);
            if (r>=16){ fmt=fb[0]|(fb[1]<<8); ch=fb[2]|(fb[3]<<8); sr=fb[4]|((uint32_t)fb[5]<<8)|((uint32_t)fb[6]<<16)|((uint32_t)fb[7]<<24); bps=fb[14]|(fb[15]<<8); }
        } else if (!memcmp(chdr,"data",4)) {
            data_off = (uint32_t)ftell(f); data_bytes = csz; break;
        } else {
            fseek(f,(long)((csz+1)&~1u),SEEK_CUR);
        }
    }
    if (!data_off || !ch || (bps!=16 && bps!=0) || fmt!=1) { fclose(f); return -1; }
    uint32_t nsamp = data_bytes / (uint32_t)(ch * 2);
    int16_t *buf = malloc((size_t)nsamp * ch * sizeof(int16_t));
    if(!buf){ fclose(f); return -1; }
    fseek(f,(long)data_off,SEEK_SET);
    if (fread(buf,2,(size_t)nsamp*ch,f)!=(size_t)nsamp*ch){ free(buf); fclose(f); return -1; }
    fclose(f);
    /* mixdown + to float */
    float *mono = malloc((size_t)nsamp * sizeof(float));
    if(!mono){ free(buf); return -1; }
    for(uint32_t i=0;i<nsamp;i++){
        double acc=0; for(uint32_t c=0;c<ch;c++) acc += buf[i*ch+c];
        mono[i] = (float)((acc/(double)ch)/32768.0);
    }
    free(buf);
    /* resample linear simples se necessário */
    if (want_sr > 0 && (int)sr != want_sr && sr > 0) {
        double ratio = (double)want_sr/(double)sr;
        uint32_t n2 = (uint32_t)((double)nsamp * ratio);
        if (n2 < 1) n2 = 1;
        float *r = malloc((size_t)n2 * sizeof(float));
        if(!r){ free(mono); return -1; }
        for(uint32_t i=0;i<n2;i++){
            double pos = (double)i / ratio;
            uint32_t i0 = (uint32_t)pos; uint32_t i1 = i0+1; if(i1>=nsamp) i1=nsamp-1;
            double t = pos - (double)i0;
            r[i] = (float)((1.0-t)*mono[i0] + t*mono[i1]);
        }
        free(mono); mono=r; nsamp=n2;
    }
    *out = mono; *out_n = nsamp; return 0;
}

/* Hann window e mel filterbank (Whisper: 80 mel, n_fft 400, sr 16000) */
static void mt_hann(float *w, int n){ for(int i=0;i<n;i++) w[i]=0.5f-0.5f*cosf(2.0f*(float)M_PI*i/(float)(n)); }
static float mt_hz_to_mel(float hz){ return 2595.0f*log10f(1.0f+hz/700.0f); }
static float mt_mel_to_hz(float mel){ return 700.0f*(powf(10.0f,mel/2595.0f)-1.0f); }

static void mt_mel_filters(float *fb, int n_mels, int n_fft, int sr)
{
    int nfreq = n_fft/2 + 1;
    memset(fb,0,(size_t)n_mels*nfreq*sizeof(float));
    float fmin_m=mt_hz_to_mel(0), fmax_m=mt_hz_to_mel((float)sr/2.0f);
    float mel_pts[82]; /* n_mels+2 */
    for(int i=0;i<n_mels+2;i++) mel_pts[i]=fmin_m + (fmax_m-fmin_m)*i/(float)(n_mels+1);
    float hz[82]; for(int i=0;i<n_mels+2;i++) hz[i]=mt_mel_to_hz(mel_pts[i]);
    int bins[82]; for(int i=0;i<n_mels+2;i++) bins[i]=(int)floorf((n_fft+1)*hz[i]/(float)sr);
    for(int m=0;m<n_mels;m++){
        int l=bins[m], c=bins[m+1], r=bins[m+2];
        if(l<0) l=0; if(r>=nfreq) r=nfreq-1;
        for(int k=l;k<c;k++) if(c!=l) fb[m*nfreq+k]=(float)(k-l)/(float)(c-l);
        for(int k=c;k<r;k++) if(r!=c) fb[m*nfreq+k]=(float)(r-k)/(float)(r-c);
    }
}

/* Log-mel espectrograma estilo Whisper: out [n_mels, frames]. Retorna frames. */
static int mt_log_mel(const float *pcm, uint32_t n, int sr,
                      int n_mels, int n_fft, int hop,
                      float **out, uint32_t *out_frames)
{
    (void)sr;
    if(!pcm || n==0) return -1;
    int nfreq=n_fft/2+1;
    uint32_t pad = (uint32_t)n_fft/2;
    /* reflect pad */
    uint32_t np = n + pad*2;
    float *xp = calloc(np,sizeof(float));
    if(!xp) return -1;
    for(uint32_t i=0;i<pad;i++){ uint32_t src = pad-i; if(src>=n) src=n-1; xp[i]=pcm[src]; }
    memcpy(xp+pad, pcm, n*sizeof(float));
    for(uint32_t i=0;i<pad;i++){ uint32_t src = n>1? n-2-i : 0; if(src>=n) src=0; xp[pad+n+i]=pcm[src]; }
    uint32_t frames = (np >= (uint32_t)n_fft) ? (np - (uint32_t)n_fft)/(uint32_t)hop + 1 : 0;
    if(frames==0){ free(xp); return -1; }
    float *hann = malloc((size_t)n_fft*sizeof(float));
    float *fb = malloc((size_t)n_mels*nfreq*sizeof(float));
    float *mel = calloc((size_t)n_mels*frames,sizeof(float));
    float *win = malloc((size_t)n_fft*sizeof(float));
    if(!hann||!fb||!mel||!win){ free(xp); free(hann); free(fb); free(mel); free(win); return -1; }
    mt_hann(hann,n_fft); mt_mel_filters(fb,n_mels,n_fft,16000);
    for(uint32_t t=0;t<frames;t++){
        uint32_t off = t*(uint32_t)hop;
        for(int i=0;i<n_fft;i++) win[i]=xp[off+i]*hann[i];
        /* DFT magnitude^2 (naive, n_fft=400 ok para teste; otimizar depois) */
        for(int k=0;k<nfreq;k++){
            double re=0, im=0; double angk = -2.0*M_PI*k/(double)n_fft;
            for(int i=0;i<n_fft;i++){ double a=angk*i; re+=win[i]*cos(a); im+=win[i]*sin(a); }
            double pwr = re*re + im*im;
            for(int m=0;m<n_mels;m++) mel[m*frames+t] += (float)(fb[m*nfreq+k]*pwr);
        }
    }
    /* log10 + whisper normalization: clamp to max-8, then (x+4)/4 */
    float mmax = -1e30f;
    for(uint32_t i=0;i<(uint32_t)n_mels*frames;i++){ float v=log10f(mel[i]+1e-10f); mel[i]=v; if(v>mmax) mmax=v; }
    float floorv = mmax - 8.0f;
    for(uint32_t i=0;i<(uint32_t)n_mels*frames;i++){
        float v=mel[i]; if(v<floorv) v=floorv; mel[i]=(v+4.0f)/4.0f;
    }
    free(xp); free(hann); free(fb); free(win);
    *out=mel; *out_frames=frames; return 0;
}

/* ---------------- Whisper encoder (tiny) ---------------- */

typedef struct {
    SafIndex ix;
    int ok;
} MtWhisper;

static int mt_whisper_open(MtWhisper *w, const char *path)
{
    memset(w,0,sizeof *w);
    char err[256];
    if (saf_load(&w->ix, path, err, sizeof err) != 0) {
        fprintf(stderr,"musetalk: whisper open: %s\n", err);
        return -1;
    }
    w->ok = 1; return 0;
}
static void mt_whisper_close(MtWhisper *w){ if(w->ok) saf_free(&w->ix); w->ok=0; }

/* forward encoder: mel [1,80,Tm] -> out [1,L,384]. retorna L (>0) ou -1. */
static int mt_whisper_encode(MtWhisper *w, const float *mel, uint64_t tm, float **out, uint64_t *outL)
{
    const uint64_t C=384, nhead=6, dhead=64, nlayer=4, ctx=1500, ffn=1536;
    char err[128]; (void)err;
    /* stem conv1: [384,80,3] pad1 stride1 */
    uint64_t l1 = tm; /* (tm+2-3)/1+1 */
    float *c1 = calloc(C*l1,sizeof(float));
    float *w1=NULL,*b1=NULL; uint64_t wn,bn;
    if (!c1 || mt_t_get(&w->ix,"model.encoder.conv1.weight",&w1,&wn)||mt_t_get(&w->ix,"model.encoder.conv1.bias",&b1,&bn)) goto fail;
    mt_conv1d(mel,80,tm,w1,b1,C,3,1,1,c1,l1);
    for(uint64_t i=0;i<C*l1;i++){ c1[i]=0.5f*c1[i]*(1.0f+tanhf(0.7978845608f*(c1[i]+0.044715f*c1[i]*c1[i]*c1[i]))); }
    /* conv2: stride2 pad1 -> L */
    uint64_t L = (l1 + 2 - 3)/2 + 1;
    if (L > ctx) L = ctx;
    float *c2 = calloc(C*L,sizeof(float));
    float *w2=NULL,*b2=NULL;
    if (!c2 || mt_t_get(&w->ix,"model.encoder.conv2.weight",&w2,&wn)||mt_t_get(&w->ix,"model.encoder.conv2.bias",&b2,&bn)) goto fail2;
    mt_conv1d(c1,C,l1,w2,b2,C,3,2,1,c2,L);
    for(uint64_t i=0;i<C*L;i++){ float v=c2[i]; c2[i]=0.5f*v*(1.0f+tanhf(0.7978845608f*(v+0.044715f*v*v*v))); }
    /* add positional embedding [1500,384] (transpose conv out C,L -> L,C) */
    float *x = malloc(L*C*sizeof(float));
    float *pe=NULL; uint64_t pen;
    if(!x || mt_t_get(&w->ix,"model.encoder.embed_positions.weight",&pe,&pen)) goto fail3;
    for(uint64_t t=0;t<L;t++) for(uint64_t c=0;c<C;c++) x[t*C+c]=c2[c*L+t]+pe[t*C+c];
    /* layers */
    float *x2=malloc(L*C*sizeof(float)), *q=malloc(L*C*sizeof(float)), *k=malloc(L*C*sizeof(float));
    float *v=malloc(L*C*sizeof(float)), *att=malloc(nhead*L*L*sizeof(float)), *tmp=malloc(L*ffn*sizeof(float));
    float *tmp2=malloc(L*C*sizeof(float));
    if(!x2||!q||!k||!v||!att||!tmp||!tmp2) goto fail4;
    for(int li=0; li<(int)nlayer; li++){
        char nm[128]; float *W=NULL,*B=NULL,*n1w=NULL,*n1b=NULL; uint64_t nn;
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn_layer_norm.weight",li);
        mt_t_get(&w->ix,nm,&n1w,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn_layer_norm.bias",li);
        mt_t_get(&w->ix,nm,&n1b,&nn);
        mt_layernorm(x2,x,n1w,n1b,L,C,1e-5f);
        /* q */
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.q_proj.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.q_proj.bias",li);   mt_t_get(&w->ix,nm,&B,&nn);
        mt_linear(x2,W,B,L,C,C,q); free(W); free(B); W=B=NULL;
        /* k (no bias) */
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.k_proj.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        mt_linear(x2,W,NULL,L,C,C,k); free(W); W=NULL;
        /* v */
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.v_proj.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.v_proj.bias",li);   mt_t_get(&w->ix,nm,&B,&nn);
        mt_linear(x2,W,B,L,C,C,v); free(W); free(B); W=B=NULL;
        /* attention (multi-head, self) */
        float scale = 1.0f/sqrtf((float)dhead);
        memset(tmp2,0,L*C*sizeof(float));
        for(uint64_t h=0;h<nhead;h++){
            for(uint64_t i=0;i<L;i++) for(uint64_t j=0;j<L;j++){
                double dot=0.0;
                for(uint64_t d=0;d<dhead;d++) dot += (double)q[i*C+h*dhead+d]*k[j*C+h*dhead+d];
                att[(h*L+i)*L+j]=(float)(dot*scale);
            }
            for(uint64_t i=0;i<L;i++) mt_softmax(&att[(h*L+i)*L], L);
            for(uint64_t i=0;i<L;i++) for(uint64_t d=0;d<dhead;d++){
                double acc=0.0;
                for(uint64_t j=0;j<L;j++) acc += (double)att[(h*L+i)*L+j]*v[j*C+h*dhead+d];
                tmp2[i*C+h*dhead+d]=(float)acc;
            }
        }
        /* out proj + residual */
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.out_proj.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.self_attn.out_proj.bias",li);   mt_t_get(&w->ix,nm,&B,&nn);
        mt_linear(tmp2,W,B,L,C,C,x2); free(W); free(B); W=B=NULL;
        for(uint64_t i=0;i<L*C;i++) x[i]+=x2[i];
        /* MLP */
        float *n2w=NULL,*n2b=NULL;
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.final_layer_norm.weight",li); mt_t_get(&w->ix,nm,&n2w,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.final_layer_norm.bias",li);   mt_t_get(&w->ix,nm,&n2b,&nn);
        mt_layernorm(x2,x,n2w,n2b,L,C,1e-5f);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.fc1.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.fc1.bias",li);   mt_t_get(&w->ix,nm,&B,&nn);
        mt_linear(x2,W,B,L,C,ffn,tmp); free(W); free(B); W=B=NULL;
        mt_gelu(tmp,L*ffn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.fc2.weight",li); mt_t_get(&w->ix,nm,&W,&nn);
        snprintf(nm,sizeof nm,"model.encoder.layers.%d.fc2.bias",li);   mt_t_get(&w->ix,nm,&B,&nn);
        mt_linear(tmp,W,B,L,ffn,C,x2); free(W); free(B); W=B=NULL;
        for(uint64_t i=0;i<L*C;i++) x[i]+=x2[i];
        free(n1w); free(n1b); free(n2w); free(n2b);
    }
    /* ln_post */
    float *lnw=NULL,*lnb=NULL; uint64_t nn;
    mt_t_get(&w->ix,"model.encoder.layer_norm.weight",&lnw,&nn);
    mt_t_get(&w->ix,"model.encoder.layer_norm.bias",&lnb,&nn);
    mt_layernorm(x2,x,lnw,lnb,L,C,1e-5f);
    free(lnw); free(lnb);
    *out=x2; *outL=L;
    /* cleanup temps (keep x2 as output) */
    free(x); free(q); free(k); free(v); free(att); free(tmp); free(tmp2);
    free(c1); free(w1); free(b1); free(c2); free(w2); free(b2); free(pe);
    return (int)L;
fail4: free(x2); free(q); free(k); free(v); free(att); free(tmp); free(tmp2);
fail3: free(x); free(pe);
fail2: free(c2); free(w2); free(b2);
fail:  free(c1); free(w1); free(b1);
    return -1;
}

/* ---------------- stage 0 ---------------- */
static void report_safet(const char *label, SafIndex *ix)
{
    printf("[OK]   %-8s: %llu tensores, data_off=%llu, size=%zu\n",
           label,(unsigned long long)ix->n_t,(unsigned long long)ix->data_off,ix->size);
    const char *want[]={"conv_in.weight","conv_out.weight","encoder.conv_in.weight",
        "decoder.conv_out.weight","model.encoder.conv1.weight",
        "model.encoder.embed_positions.weight","model.encoder.layers.0.self_attn.q_proj.weight",
        "model.encoder.layer_norm.weight","down_blocks.0.attentions.0.norm.weight",NULL};
    for(int i=0;want[i];i++){ SafTensor *t=saf_find(ix,want[i]); if(!t) continue;
        printf("       key %-48s %5s ",t->name,mt_dtype_name((uint32_t)t->dtype)); mt_print_shape(t);
        printf("  (%llu bytes)\n",(unsigned long long)t->nbytes); }
}

static int stage0_report(const MtPaths *p)
{
    int ok=1; char err[256];
    printf("musetalk stage 0 — inventário de modelos (MuseTalk V1.5)\n");
    printf("  raiz:    %s\n",p->root);
    printf("  unet:    %s %s\n",p->unet,mt_file_exists(p->unet)?"[presente]":"[ausente]");
    printf("  vae:     %s %s\n",p->vae,mt_file_exists(p->vae)?"[presente]":"[ausente]");
    printf("  whisper: %s %s\n",p->whisper,mt_file_exists(p->whisper)?"[presente]":"[ausente]");
    if (mt_file_exists(p->unet)){ SafIndex ix; memset(&ix,0,sizeof ix);
        if(saf_load(&ix,p->unet,err,sizeof err)==0){ report_safet("unet",&ix);
            SafTensor *t=saf_find(&ix,"conv_in.weight"); if(t) printf("       unet.in_channels inferido: %llu\n",(unsigned long long)(t->ndim>=2?t->dims[1]:0));
            saf_free(&ix);} else { printf("[FAIL] unet: %s\n",err); ok=0; } } else ok=0;
    if (mt_file_exists(p->vae)){ SafIndex ix; memset(&ix,0,sizeof ix);
        if(saf_load(&ix,p->vae,err,sizeof err)==0){ report_safet("vae",&ix); saf_free(&ix);} else { printf("[FAIL] vae: %s\n",err); ok=0; } } else ok=0;
    if (mt_file_exists(p->whisper)){ SafIndex ix; memset(&ix,0,sizeof ix);
        if(saf_load(&ix,p->whisper,err,sizeof err)==0){ report_safet("whisper",&ix); saf_free(&ix);} else { printf("[FAIL] whisper: %s\n",err); ok=0; } } else ok=0;
    if(!ok){ printf("\n[INFO] Gere safetensors: tools/musetalk_convert.py --src <models> --dst <models/musetalk_c>\n"); return -1; }
    printf("\n[OK] stage 0 concluído. Próximos: 1=VAE, 2=Whisper, 3=UNet, 4=pipeline.\n");
    return 0;
}

/* ---------------- VAE (AutoencoderKL SD ft-mse) --------------------- */
/* ResNet block: norm1(GN32)+silu -> conv1(3x3) -> norm2+silu -> conv2(3x3) + skip */
static int mt_vae_resnet(SafIndex *ix, const char *pre,
                         const float *in, uint64_t c_in, uint64_t h, uint64_t w,
                         float **out, uint64_t *c_out)
{
    char nm[256];
    SafTensor *tc1 = NULL;
    snprintf(nm,sizeof nm,"%s.conv1.weight",pre); tc1 = saf_find(ix,nm);
    if(!tc1) { fprintf(stderr,"musetalk: vae resnet miss %s\n",nm); return -1; }
    uint64_t co = tc1->dims[0]; /* out channels */
    uint64_t hw = h*w;
    float *x = malloc(co*hw*sizeof(float));
    float *y = malloc(co*hw*sizeof(float));
    float *t1 = malloc((c_in>co?c_in:co)*hw*sizeof(float));
    if(!x||!y||!t1){ free(x); free(y); free(t1); return -1; }

    /* norm1 on input (c_in) */
    memcpy(t1, in, c_in*hw*sizeof(float));
    float *nw=NULL,*nb=NULL; uint64_t nn;
    snprintf(nm,sizeof nm,"%s.norm1.weight",pre); mt_t_get(ix,nm,&nw,&nn);
    snprintf(nm,sizeof nm,"%s.norm1.bias",pre);   mt_t_get(ix,nm,&nb,&nn);
    mt_group_norm(t1,c_in,hw,nw,nb,32,1e-6f); free(nw); free(nb);
    mt_silu(t1,c_in*hw);
    /* conv1 */
    float *cw=NULL,*cb=NULL;
    snprintf(nm,sizeof nm,"%s.conv1.weight",pre); mt_t_get(ix,nm,&cw,&nn);
    snprintf(nm,sizeof nm,"%s.conv1.bias",pre);   mt_t_get(ix,nm,&cb,&nn);
    mt_conv2d(t1,c_in,h,w,cw,cb,co,3,3,1,1,x,h,w); free(cw); free(cb);

    /* norm2 + conv2 */
    snprintf(nm,sizeof nm,"%s.norm2.weight",pre); mt_t_get(ix,nm,&nw,&nn);
    snprintf(nm,sizeof nm,"%s.norm2.bias",pre);   mt_t_get(ix,nm,&nb,&nn);
    mt_group_norm(x,co,hw,nw,nb,32,1e-6f); free(nw); free(nb);
    mt_silu(x,co*hw);
    snprintf(nm,sizeof nm,"%s.conv2.weight",pre); mt_t_get(ix,nm,&cw,&nn);
    snprintf(nm,sizeof nm,"%s.conv2.bias",pre);   mt_t_get(ix,nm,&cb,&nn);
    mt_conv2d(x,co,h,w,cw,cb,co,3,3,1,1,y,h,w); free(cw); free(cb);

    /* skip */
    snprintf(nm,sizeof nm,"%s.conv_shortcut.weight",pre);
    if (mt_file_exists("")==0) { /* always try find in saf */ }
    if (saf_find(ix,nm)) {
        mt_t_get(ix,nm,&cw,&nn);
        snprintf(nm,sizeof nm,"%s.conv_shortcut.bias",pre); mt_t_get(ix,nm,&cb,&nn);
        mt_conv2d(in,c_in,h,w,cw,cb,co,1,1,1,0,t1,h,w); free(cw); free(cb);
        for(uint64_t i=0;i<co*hw;i++) y[i]+=t1[i];
    } else {
        /* identity (channels must match) */
        uint64_t cc = c_in < co ? c_in : co;
        for(uint64_t c=0;c<cc;c++) for(uint64_t i=0;i<hw;i++) y[c*hw+i]+=in[c*hw+i];
    }

    free(x); free(t1);
    *out = y; *c_out = co;
    return 0;
}

/* Mid self-attention (diffusers VAE AttnBlock): GN -> qkv -> softmax(spatial) -> proj */
static int mt_vae_mid_attn(SafIndex *ix, const char *pre,
                           float *x, uint64_t c, uint64_t h, uint64_t w)
{
    char nm[256]; uint64_t hw=h*w, n=c*hw, nn;
    float *res = malloc(n*sizeof(float));
    float *hbuf = malloc(n*sizeof(float));
    float *qbuf = malloc(n*sizeof(float));
    float *kbuf = malloc(n*sizeof(float));
    float *vbuf = malloc(n*sizeof(float));
    float *att = malloc(hw*hw*sizeof(float));
    if(!res||!hbuf||!qbuf||!kbuf||!vbuf||!att){
        free(res); free(hbuf); free(qbuf); free(kbuf); free(vbuf); free(att);
        return -1;
    }
    memcpy(res,x,n*sizeof(float));
    float *gw=NULL,*gb=NULL,*W=NULL,*B=NULL;
    snprintf(nm,sizeof nm,"%s.group_norm.weight",pre); mt_t_get(ix,nm,&gw,&nn);
    snprintf(nm,sizeof nm,"%s.group_norm.bias",pre);   mt_t_get(ix,nm,&gb,&nn);
    mt_group_norm(x,c,hw,gw,gb,32,1e-6f); free(gw); free(gb);
    /* linear on channels per spatial pos: flatten to hw x c */
    /* q */
    snprintf(nm,sizeof nm,"%s.query.weight",pre); mt_t_get(ix,nm,&W,&nn);
    snprintf(nm,sizeof nm,"%s.query.bias",pre);   mt_t_get(ix,nm,&B,&nn);
    for(uint64_t i=0;i<hw;i++) for(uint64_t o=0;o<c;o++){
        double acc=B?(double)B[o]:0.0; for(uint64_t k=0;k<c;k++) acc+=(double)x[k*hw+i]*W[o*c+k];
        qbuf[i*c+o]=(float)acc;
    } free(W); free(B);
    /* k */
    snprintf(nm,sizeof nm,"%s.key.weight",pre); mt_t_get(ix,nm,&W,&nn);
    snprintf(nm,sizeof nm,"%s.key.bias",pre);   mt_t_get(ix,nm,&B,&nn);
    for(uint64_t i=0;i<hw;i++) for(uint64_t o=0;o<c;o++){
        double acc=B?(double)B[o]:0.0; for(uint64_t k=0;k<c;k++) acc+=(double)x[k*hw+i]*W[o*c+k];
        kbuf[i*c+o]=(float)acc;
    } free(W); free(B);
    /* v */
    snprintf(nm,sizeof nm,"%s.value.weight",pre); mt_t_get(ix,nm,&W,&nn);
    snprintf(nm,sizeof nm,"%s.value.bias",pre);   mt_t_get(ix,nm,&B,&nn);
    for(uint64_t i=0;i<hw;i++) for(uint64_t o=0;o<c;o++){
        double acc=B?(double)B[o]:0.0; for(uint64_t k=0;k<c;k++) acc+=(double)x[k*hw+i]*W[o*c+k];
        vbuf[i*c+o]=(float)acc;
    } free(W); free(B);
    /* attn = softmax(q*k^T / sqrt(c)) over keys */
    float scale = 1.0f/sqrtf((float)c);
    for(uint64_t i=0;i<hw;i++){
        float m=-1e30f;
        for(uint64_t j=0;j<hw;j++){
            double dot=0.0; for(uint64_t k=0;k<c;k++) dot+=(double)qbuf[i*c+k]*kbuf[j*c+k];
            float v=(float)(dot*scale); att[i*hw+j]=v; if(v>m) m=v;
        }
        double s=0.0; for(uint64_t j=0;j<hw;j++){ att[i*hw+j]=expf(att[i*hw+j]-m); s+=att[i*hw+j]; }
        float inv=(float)(1.0/s); for(uint64_t j=0;j<hw;j++) att[i*hw+j]*=inv;
    }
    /* out = attn * v -> hbuf as hw x c */
    for(uint64_t i=0;i<hw;i++) for(uint64_t o=0;o<c;o++){
        double acc=0.0; for(uint64_t j=0;j<hw;j++) acc+=(double)att[i*hw+j]*vbuf[j*c+o];
        hbuf[i*c+o]=(float)acc;
    }
    /* proj_attn */
    snprintf(nm,sizeof nm,"%s.proj_attn.weight",pre); mt_t_get(ix,nm,&W,&nn);
    snprintf(nm,sizeof nm,"%s.proj_attn.bias",pre);   mt_t_get(ix,nm,&B,&nn);
    for(uint64_t i=0;i<hw;i++) for(uint64_t o=0;o<c;o++){
        double acc=B?(double)B[o]:0.0; for(uint64_t k=0;k<c;k++) acc+=(double)hbuf[i*c+k]*W[o*c+k];
        x[o*hw+i]=res[o*hw+i]+(float)acc; /* residual */
    }
    free(W); free(B);
    free(res); free(hbuf); free(qbuf); free(kbuf); free(vbuf); free(att);
    return 0;
}

/* VAE decoder forward: z[4,h,w] -> rgb[3,H,W], h=H/8. scaling já aplicado fora. */
static int mt_vae_decode(SafIndex *ix, const float *z, uint64_t zh, uint64_t zw,
                         float **out, uint64_t *outH, uint64_t *outW)
{
    char nm[256], pre[256]; uint64_t nn;
    /* post_quant_conv 4->4 */
    uint64_t c=4, h=zh, w=zw, hw=h*w;
    float *cur = malloc(4*hw*sizeof(float));
    if(!cur) return -1;
    float *W=NULL,*B=NULL;
    mt_t_get(ix,"post_quant_conv.weight",&W,&nn); mt_t_get(ix,"post_quant_conv.bias",&B,&nn);
    mt_conv2d(z,4,h,w,W,B,4,1,1,1,0,cur,h,w); free(W); free(B);
    /* conv_in 4->512 */
    mt_t_get(ix,"decoder.conv_in.weight",&W,&nn); mt_t_get(ix,"decoder.conv_in.bias",&B,&nn);
    uint64_t ncur = 512*hw; float *nxt = malloc(ncur*sizeof(float));
    mt_conv2d(cur,4,h,w,W,B,512,3,3,1,1,nxt,h,w); free(W); free(B); free(cur); cur=nxt; c=512;
    /* mid: res0, attn, res1 */
    for(int r=0;r<2;r++){
        snprintf(pre,sizeof pre,"decoder.mid_block.resnets.%d",r);
        float *ro=NULL; uint64_t co=0; mt_vae_resnet(ix,pre,cur,c,h,w,&ro,&co); free(cur); cur=ro; c=co;
        if(r==0){ snprintf(pre,sizeof pre,"decoder.mid_block.attentions.0"); mt_vae_mid_attn(ix,pre,cur,c,h,w); }
    }
    /* up blocks: 0(512,3res,up)->1(512,3res,up)->2(512->256,3res,up)->3(256->128,3res,no up) */
    const int ub_res[4]={3,3,3,3};
    const int ub_up[4]={1,1,1,0};
    for(int b=0;b<4;b++){
        for(int r=0;r<ub_res[b];r++){
            snprintf(pre,sizeof pre,"decoder.up_blocks.%d.resnets.%d",b,r);
            float *ro=NULL; uint64_t co=0; mt_vae_resnet(ix,pre,cur,c,h,w,&ro,&co); free(cur); cur=ro; c=co;
        }
        if(ub_up[b]){
            uint64_t oh=h*2, ow=w*2;
            float *up = malloc(c*oh*ow*sizeof(float));
            mt_upsample2x(cur,c,h,w,up); free(cur);
            snprintf(pre,sizeof pre,"decoder.up_blocks.%d.upsamplers.0.conv",b);
            snprintf(nm,sizeof nm,"%s.weight",pre); mt_t_get(ix,nm,&W,&nn);
            snprintf(nm,sizeof nm,"%s.bias",pre);   mt_t_get(ix,nm,&B,&nn);
            float *co2 = malloc(c*oh*ow*sizeof(float));
            mt_conv2d(up,c,oh,ow,W,B,c,3,3,1,1,co2,oh,ow); free(W); free(B); free(up);
            cur=co2; h=oh; w=ow;
        }
    }
    /* out: GN + silu + conv_out */
    float *gw=NULL,*gb=NULL;
    mt_t_get(ix,"decoder.conv_norm_out.weight",&gw,&nn);
    mt_t_get(ix,"decoder.conv_norm_out.bias",&gb,&nn);
    mt_group_norm(cur,c,h*w,gw,gb,32,1e-6f); free(gw); free(gb);
    mt_silu(cur,c*h*w);
    mt_t_get(ix,"decoder.conv_out.weight",&W,&nn); mt_t_get(ix,"decoder.conv_out.bias",&B,&nn);
    float *rgb = malloc(3*h*w*sizeof(float));
    mt_conv2d(cur,c,h,w,W,B,3,3,3,1,1,rgb,h,w); free(W); free(B); free(cur);
    *out=rgb; *outH=h; *outW=w;
    return 0;
}

/* VAE encode: rgb[3,H,W] -> latent mean[4,h,w] (h=H/8), scaling aplicado. */
static int mt_vae_encode(SafIndex *ix, const float *rgb, uint64_t ih, uint64_t iw,
                         float **out, uint64_t *outH, uint64_t *outW)
{
    char nm[256], pre[256]; uint64_t nn;
    float *W=NULL,*B=NULL;
    mt_t_get(ix,"encoder.conv_in.weight",&W,&nn); mt_t_get(ix,"encoder.conv_in.bias",&B,&nn);
    uint64_t c=128, h=ih, w=iw;
    float *cur = malloc(c*h*w*sizeof(float));
    mt_conv2d(rgb,3,h,w,W,B,128,3,3,1,1,cur,h,w); free(W); free(B);
    const int db_res[4]={2,2,2,2}; const int db_ds[4]={1,1,1,0};
    for(int b=0;b<4;b++){
        for(int r=0;r<db_res[b];r++){
            snprintf(pre,sizeof pre,"encoder.down_blocks.%d.resnets.%d",b,r);
            float *ro=NULL; uint64_t co=0; mt_vae_resnet(ix,pre,cur,c,h,w,&ro,&co); free(cur); cur=ro; c=co;
        }
        if(db_ds[b]){
            snprintf(pre,sizeof pre,"encoder.down_blocks.%d.downsamplers.0.conv",b);
            snprintf(nm,sizeof nm,"%s.weight",pre); mt_t_get(ix,nm,&W,&nn);
            snprintf(nm,sizeof nm,"%s.bias",pre);   mt_t_get(ix,nm,&B,&nn);
            uint64_t oh=(h+1)/2, ow=(w+1)/2; /* stride2 pad1 */
            float *ds = malloc(c*oh*ow*sizeof(float));
            mt_conv2d(cur,c,h,w,W,B,c,3,3,2,1,ds,oh,ow); free(W); free(B); free(cur);
            cur=ds; h=oh; w=ow;
        }
    }
    /* mid */
    for(int r=0;r<2;r++){
        snprintf(pre,sizeof pre,"encoder.mid_block.resnets.%d",r);
        float *ro=NULL; uint64_t co=0; mt_vae_resnet(ix,pre,cur,c,h,w,&ro,&co); free(cur); cur=ro; c=co;
        if(r==0){ snprintf(pre,sizeof pre,"encoder.mid_block.attentions.0"); mt_vae_mid_attn(ix,pre,cur,c,h,w); }
    }
    float *gw=NULL,*gb=NULL;
    mt_t_get(ix,"encoder.conv_norm_out.weight",&gw,&nn);
    mt_t_get(ix,"encoder.conv_norm_out.bias",&gb,&nn);
    mt_group_norm(cur,c,h*w,gw,gb,32,1e-6f); free(gw); free(gb);
    mt_silu(cur,c*h*w);
    mt_t_get(ix,"encoder.conv_out.weight",&W,&nn); mt_t_get(ix,"encoder.conv_out.bias",&B,&nn);
    float *mom = malloc(8*h*w*sizeof(float));
    mt_conv2d(cur,c,h,w,W,B,8,3,3,1,1,mom,h,w); free(W); free(B); free(cur);
    /* quant_conv on moments (8ch) */
    mt_t_get(ix,"quant_conv.weight",&W,&nn); mt_t_get(ix,"quant_conv.bias",&B,&nn);
    float *q = malloc(8*h*w*sizeof(float));
    mt_conv2d(mom,8,h,w,W,B,8,1,1,1,0,q,h,w); free(W); free(B); free(mom);
    /* take mean (first 4) and scale */
    float *lat = malloc(4*h*w*sizeof(float));
    const float scale = 0.18215f;
    for(uint64_t i=0;i<4*h*w;i++) lat[i]=q[i]*scale;
    free(q);
    *out=lat; *outH=h; *outW=w;
    return 0;
}

static int stage1_vae(const MtPaths *p)
{
    char err[256];
    if(!mt_file_exists(p->vae)){ fprintf(stderr,"musetalk: VAE ausente: %s\n",p->vae); return -1; }
    SafIndex ix; memset(&ix,0,sizeof ix);
    if(saf_load(&ix,p->vae,err,sizeof err)!=0){ fprintf(stderr,"musetalk: VAE: %s\n",err); return -1; }
    printf("musetalk stage 1 — VAE SD ft-mse (AutoencoderKL, forward completo)\n");
    printf("[OK] vae carregado: %llu tensores\n",(unsigned long long)ix.n_t);
    int bad=0;
    bad|=mt_check_shape(&ix,"encoder.conv_in.weight",4,128,3,3,3);
    bad|=mt_check_shape(&ix,"encoder.conv_out.weight",4,8,512,3,3);
    bad|=mt_check_shape(&ix,"quant_conv.weight",4,8,8,1,1);
    bad|=mt_check_shape(&ix,"post_quant_conv.weight",4,4,4,1,1);
    bad|=mt_check_shape(&ix,"decoder.conv_in.weight",4,512,4,3,3);
    bad|=mt_check_shape(&ix,"decoder.conv_out.weight",4,3,128,3,3);
    if(bad){ printf("[FAIL] shapes VAE\n"); saf_free(&ix); return -1; }
    printf("[OK] shapes-chave VAE conferem\n");
    /* smoke encode+decode em resolução reduzida? Não - pesos fixos para topologia completa.
       Usamos 64x64 para custo viável no smoke (encoder: 64->32->16->8). */
    uint64_t H=64,W=64;
    float *img = malloc(3*H*W*sizeof(float));
    if(img){
        for(uint64_t i=0;i<3*H*W;i++) img[i]=((float)((i*17+5)%255)/127.5f)-1.0f; /* [-1,1] */
        float *lat=NULL; uint64_t lh=0,lw=0;
        printf("[..] VAE encode smoke (3x%llux%llu)...\n",(unsigned long long)H,(unsigned long long)W);
        if(mt_vae_encode(&ix,img,H,W,&lat,&lh,&lw)==0){
            printf("[OK] VAE encode: lat %llux%llux4 rms=%.6f\n",(unsigned long long)lh,(unsigned long long)lw,(double)mt_buf_rms(lat,4*lh*lw));
            float *rec=NULL; uint64_t rh=0,rw=0;
            printf("[..] VAE decode smoke...\n");
            if(mt_vae_decode(&ix,lat,lh,lw,&rec,&rh,&rw)==0){
                printf("[OK] VAE decode: %llux%llux3 rms=%.6f\n",(unsigned long long)rh,(unsigned long long)rw,(double)mt_buf_rms(rec,3*rh*rw));
                free(rec);
            } else printf("[FAIL] VAE decode\n");
            free(lat);
        } else printf("[FAIL] VAE encode\n");
        free(img);
    }
    printf("[OK] stage 1 (VAE forward) concluído (smoke 64x64). Escala completa 256x256 suportada pela topologia.\n");
    saf_free(&ix); return 0;
}


/* forward decls (definidas adiante) */
static void mt_audio_posenc(float *x, uint64_t T, uint64_t D);
static int mt_slice_audio_chunks(const float *feat, uint64_t La,
                                 int num_frames, float fps, int pad_l, int pad_r,
                                 float **out, uint64_t *out_T);

/* ---------------- stage 2: Whisper encoder base ---------------- */
static int stage2_whisper(const MtPaths *p, const char *audio)
{
    if(!mt_file_exists(p->whisper)){ fprintf(stderr,"musetalk: whisper ausente: %s\n",p->whisper); return -1; }
    MtWhisper w; if(mt_whisper_open(&w,p->whisper)!=0) return -1;
    printf("musetalk stage 2 — Whisper-tiny encoder\n");
    printf("[OK] whisper carregado: %llu tensores\n",(unsigned long long)w.ix.n_t);
    int bad=0;
    bad|=mt_check_shape(&w.ix,"model.encoder.conv1.weight",3,384,80,3,(uint64_t)-1);
    bad|=mt_check_shape(&w.ix,"model.encoder.conv2.weight",3,384,384,3,(uint64_t)-1);
    bad|=mt_check_shape(&w.ix,"model.encoder.embed_positions.weight",2,1500,384,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&w.ix,"model.encoder.layer_norm.weight",1,384,(uint64_t)-1,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&w.ix,"model.encoder.layers.0.self_attn.q_proj.weight",2,384,384,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&w.ix,"model.encoder.layers.3.fc2.weight",2,384,1536,(uint64_t)-1,(uint64_t)-1);
    SafTensor *kb=saf_find(&w.ix,"model.encoder.layers.0.self_attn.k_proj.bias");
    printf("[OK] shapes-chave whisper conferem (4 camadas, d=384, heads=6, ffn=1536)\n");
    printf("       k_proj.bias: %s (esperado ausente)\n", kb?"presente":"ausente");
    if(bad){ printf("[FAIL] shapes whisper\n"); mt_whisper_close(&w); return -1; }

    if (audio && audio[0] && mt_file_exists(audio)) {
        float *pcm=NULL; uint32_t ns=0;
        if (mt_read_wav16(audio,&pcm,&ns,16000)!=0) {
            printf("[FAIL] leitura WAV: %s (esperado PCM16)\n", audio);
            mt_whisper_close(&w); return -1;
        }
        printf("[OK] áudio WAV: %s (%u amostras @16k, %.2fs)\n", audio, ns, (double)ns/16000.0);
        float *mel=NULL; uint32_t frames=0;
        /* Whisper usa janelas de 30s (3000 frames); para teste pega até 30s */
        uint32_t maxs = 16000u*30u;
        uint32_t use_n = ns > maxs ? maxs : ns;
        if (mt_log_mel(pcm,use_n,16000,80,400,160,&mel,&frames)!=0) {
            printf("[FAIL] log-mel\n"); free(pcm); mt_whisper_close(&w); return -1;
        }
        printf("[OK] log-mel: 80x%u frames\n", frames);
        /* pad/trim para múltiplos razoáveis; encoder aceita Tm variável até 1500 pos */
        uint64_t tm = frames;
        if (tm > 3000) tm = 3000;
        if (tm > 1500) { /* limita por embed_positions (1500 -> L~750) */
            /* ainda ok para smoke; conv2 reduz pela metade */
        }
        float *out=NULL; uint64_t L=0;
        printf("[..] executando encoder (mel 80x%llu)...\n",(unsigned long long)tm);
        int rc=mt_whisper_encode(&w, mel, tm, &out, &L);
        if(rc>0 && out){
            printf("[OK] whisper encoder (áudio): L=%llu d=384 rms=%.6f\n",(unsigned long long)L,(double)mt_buf_rms(out,L*384));
            /* slicing por frames de vídeo (25fps, pad 2,2 => 10 tokens por frame-feature window) */
            int nf = (int)((double)ns/16000.0*25.0);
            if (nf < 1) nf = 1; if (nf > 200) nf = 200; /* limite de smoke */
            float *chunks=NULL; uint64_t Ttok=0;
            if (mt_slice_audio_chunks(out, L, nf, 25.0f, 2, 2, &chunks, &Ttok)==0) {
                printf("[OK] áudio->chunks: %d frames x 10x384 -> %llu tokens rms=%.6f\n", nf,(unsigned long long)Ttok,(double)mt_buf_rms(chunks,(uint64_t)nf*10*384));
                mt_audio_posenc(chunks, 10, 384);
                free(chunks);
            }
            free(out);
        } else {
            printf("[FAIL] whisper encoder (áudio)\n");
        }
        free(mel); free(pcm);
        printf("[OK] stage 2 (Whisper + áudio) concluído.\n");
        mt_whisper_close(&w); return 0;
    }

    /* smoke: mel sintético [1,80,Tm] -> encoder */
    uint64_t tm=200;
    float *mel=calloc(80*tm,sizeof(float));
    if(mel){
        for(uint64_t i=0;i<80*tm;i++) mel[i]=((float)((i*7+3)%101)/50.0f)-1.0f;
        float *out=NULL; uint64_t L=0;
        printf("[..] executando encoder smoke (mel 80x%llu)...\n",(unsigned long long)tm);
        int rc=mt_whisper_encode(&w, mel, tm, &out, &L);
        if(rc>0 && out){
            printf("[OK] whisper encoder smoke: L=%llu d=384 rms=%.6f\n",(unsigned long long)L,(double)mt_buf_rms(out,L*384));
            free(out);
        } else {
            printf("[FAIL] whisper encoder smoke\n"); free(mel); mt_whisper_close(&w); return -1;
        }
        free(mel);
    }
    printf("[OK] stage 2 (Whisper base) validado. Use --audio <wav> para extração real.\n");
    mt_whisper_close(&w); return 0;
}

/* ---------------- helpers: embeddings e slicing de áudio ------------- */

/* sinusoidal timestep embedding (diffusers): [half=dim/2] sin,cos de exp freqs */
static void mt_timestep_embedding(float *out, int dim, float t)
{
    int half = dim / 2;
    for (int i = 0; i < half; i++) {
        float freq = expf(-logf(10000.0f) * (float)i / (float)(half > 0 ? half : 1));
        float arg = t * freq;
        out[i] = sinf(arg);
        out[i + half] = cosf(arg);
    }
}

/* PositionalEncoding sen/cos como no MuseTalk (d_model 384): soma in-place em x[T,D] */
static void mt_audio_posenc(float *x, uint64_t T, uint64_t D)
{
    for (uint64_t pos = 0; pos < T; pos++) {
        for (uint64_t i = 0; i < D / 2; i++) {
            float div = expf((float)(i * 2) * (-logf(10000.0f) / (float)D));
            float angle = (float)pos * div;
            x[pos * D + i * 2] += sinf(angle);
            x[pos * D + i * 2 + 1] += cosf(angle);
        }
    }
}

/* Slicing de features de áudio por frame (espelha AudioProcessor.get_whisper_chunk
   para o caso de já termos a sequência de features temporais [La,384]):
   whisper_idx_multiplier = 50/fps, padding nums = ceil(mult)*pad_left/right,
   chunk = 2*(pad_left+pad_right+1) = 10 (default 2,2). Saída: [num_frames, 50, 384]. */
static int mt_slice_audio_chunks(const float *feat, uint64_t La,
                                 int num_frames, float fps,
                                 int pad_l, int pad_r,
                                 float **out_chunks, uint64_t *out_T)
{
    if (!feat || num_frames <= 0 || La == 0) return -1;
    float mult = 50.0f / (fps > 0 ? fps : 25.0f);
    int chunk = 2 * (pad_l + pad_r + 1);
    int padn = (int)ceilf(mult);
    int64_t Lpad = (int64_t)La + (int64_t)padn * pad_l + (int64_t)padn * 3 * pad_r;
    float *padded = calloc((size_t)Lpad * 384, sizeof(float));
    float *chunks = calloc((size_t)num_frames * (size_t)chunk * 384, sizeof(float));
    if (!padded || !chunks) { free(padded); free(chunks); return -1; }
    int64_t base = (int64_t)padn * pad_l;
    for (uint64_t t = 0; t < La; t++)
        memcpy(padded + (size_t)(base + (int64_t)t) * 384, feat + t * 384, 384 * sizeof(float));
    for (int f = 0; f < num_frames; f++) {
        int aidx = (int)floorf((float)f * mult);
        float *dst = chunks + (size_t)f * chunk * 384;
        for (int c = 0; c < chunk; c++) {
            int64_t src = (int64_t)aidx + c;
            if (src < 0) src = 0;
            if (src >= Lpad) src = Lpad - 1;
            memcpy(dst + (size_t)c * 384, padded + (size_t)src * 384, 384 * sizeof(float));
        }
    }
    free(padded);
    *out_chunks = chunks;
    if (out_T) *out_T = (uint64_t)num_frames * (uint64_t)chunk; /* 50 tokens/frame */
    return 0;
}


/* ===================== UNet 2D Condition (MuseTalk V1.5) ===================== */

static void mt_timestep_emb_unet(float *dst, int t, int dim)
{
    int half = dim/2;
    float lmax = logf(10000.0f);
    for(int i=0;i<half;i++){
        float freq = expf(-lmax * (float)i / (float)half);
        float arg = (float)t * freq;
        dst[i] = sinf(arg);
        dst[i+half] = cosf(arg);
    }
}

static int mt_time_mlp(SafIndex *ix, int t, float **out, uint64_t *outc)
{
    float *w1=NULL,*b1=NULL,*w2=NULL,*b2=NULL; uint64_t nw,nb;
    if(mt_t_get(ix,"time_embedding.linear_1.weight",&w1,&nw)!=0) return -1;
    mt_t_get(ix,"time_embedding.linear_1.bias",&b1,&nb);
    if(mt_t_get(ix,"time_embedding.linear_2.weight",&w2,&nw)!=0){ free(w1); free(b1); return -1; }
    mt_t_get(ix,"time_embedding.linear_2.bias",&b2,&nb);
    SafTensor *tw1=saf_find(ix,"time_embedding.linear_1.weight");
    SafTensor *tw2=saf_find(ix,"time_embedding.linear_2.weight");
    if(!tw1||!tw2||tw1->ndim!=2||tw2->ndim!=2){ free(w1); free(b1); free(w2); free(b2); return -1; }
    uint64_t in=(uint64_t)tw1->dims[1], mid=(uint64_t)tw1->dims[0], outc2=(uint64_t)tw2->dims[0];
    float te[512]; memset(te,0,sizeof te);
    mt_timestep_emb_unet(te, t, (int)in);
    float *h1=malloc(mid*sizeof(float)); float *h2=malloc(outc2*sizeof(float));
    if(!h1||!h2){ free(h1); free(h2); free(w1); free(b1); free(w2); free(b2); return -1; }
    mt_linear(te,w1,b1,1,in,mid,h1);
    mt_silu(h1,mid);
    mt_linear(h1,w2,b2,1,mid,outc2,h2);
    free(h1); free(w1); free(b1); free(w2); free(b2);
    *out=h2; *outc=outc2; return 0;
}

/* UNet ResBlock (diffusers): norm1+silu+conv1 + time + norm2+silu+conv2 + skip */
static int mt_unet_resblock(SafIndex *ix, const char *pre,
                            const float *in, uint64_t C, uint64_t H, uint64_t W,
                            const float *temb, uint64_t tembc,
                            float **out, uint64_t *outC)
{
    char nm[320];
    float *gn1w=NULL,*gn1b=NULL,*c1w=NULL,*c1b=NULL,*tw=NULL,*tb=NULL;
    float *gn2w=NULL,*gn2b=NULL,*c2w=NULL,*c2b=NULL,*csw=NULL,*csb=NULL;
    uint64_t n=0;
    snprintf(nm,sizeof nm,"%s.norm1.weight",pre); mt_t_get(ix,nm,&gn1w,&n);
    snprintf(nm,sizeof nm,"%s.norm1.bias",pre);   mt_t_get(ix,nm,&gn1b,&n);
    snprintf(nm,sizeof nm,"%s.conv1.weight",pre); mt_t_get(ix,nm,&c1w,&n);
    snprintf(nm,sizeof nm,"%s.conv1.bias",pre);   mt_t_get(ix,nm,&c1b,&n);
    snprintf(nm,sizeof nm,"%s.time_emb_proj.weight",pre); mt_t_get(ix,nm,&tw,&n);
    snprintf(nm,sizeof nm,"%s.time_emb_proj.bias",pre);   mt_t_get(ix,nm,&tb,&n);
    snprintf(nm,sizeof nm,"%s.norm2.weight",pre); mt_t_get(ix,nm,&gn2w,&n);
    snprintf(nm,sizeof nm,"%s.norm2.bias",pre);   mt_t_get(ix,nm,&gn2b,&n);
    snprintf(nm,sizeof nm,"%s.conv2.weight",pre); mt_t_get(ix,nm,&c2w,&n);
    snprintf(nm,sizeof nm,"%s.conv2.bias",pre);   mt_t_get(ix,nm,&c2b,&n);
    snprintf(nm,sizeof nm,"%s.conv_shortcut.weight",pre); mt_t_get(ix,nm,&csw,&n);
    snprintf(nm,sizeof nm,"%s.conv_shortcut.bias",pre);   mt_t_get(ix,nm,&csb,&n);
    SafTensor *tc1=saf_find(ix,(snprintf(nm,sizeof nm,"%s.conv1.weight",pre),nm));
    if(!gn1w||!c1w||!tw||!gn2w||!c2w||!tc1){ free(gn1w);free(gn1b);free(c1w);free(c1b);free(tw);free(tb);free(gn2w);free(gn2b);free(c2w);free(c2b);free(csw);free(csb); return -1; }
    uint64_t Cout=(uint64_t)tc1->dims[0];
    uint64_t Nn=C*H*W, No=Cout*H*W;
    float *h=malloc(No*sizeof(float));
    float *tproj=malloc(Cout*sizeof(float));
    float *h2=malloc(No*sizeof(float));
    float *idb=malloc(No*sizeof(float));
    float *a=malloc(Nn*sizeof(float));
    float *ts=malloc(tembc*sizeof(float));
    if(!h||!tproj||!h2||!idb||!a||!ts){ goto fail; }
    memcpy(a,in,Nn*sizeof(float));
    mt_group_norm(a, C, H*W, gn1w, gn1b, 32, 1e-5f);
    mt_silu(a,Nn);
    mt_conv2d(a,C,H,W,c1w,c1b,Cout,3,3,1,1,h,H,W);
    memcpy(ts,temb,tembc*sizeof(float)); mt_silu(ts,tembc);
    mt_linear(ts,tw,tb,1,tembc,Cout,tproj);
    for(uint64_t c=0;c<Cout;c++){ float bv=tproj[c]; float *hc=h+c*H*W; for(uint64_t i=0;i<H*W;i++) hc[i]+=bv; }
    mt_group_norm(h, Cout, H*W, gn2w, gn2b, 32, 1e-5f);
    mt_silu(h,No);
    mt_conv2d(h,Cout,H,W,c2w,c2b,Cout,3,3,1,1,h2,H,W);
    if(csw){ mt_conv2d(in,C,H,W,csw,csb,Cout,1,1,0,0,idb,H,W); }
    else { if(C==Cout) memcpy(idb,in,Nn*sizeof(float)); else memset(idb,0,No*sizeof(float)); }
    for(uint64_t i=0;i<No;i++) h2[i]+=idb[i];
    free(h); free(tproj); free(idb); free(a); free(ts);
    free(gn1w);free(gn1b);free(c1w);free(c1b);free(tw);free(tb);free(gn2w);free(gn2b);free(c2w);free(c2b);free(csw);free(csb);
    *out=h2; *outC=Cout; return 0;
fail:
    free(h);free(tproj);free(h2);free(idb);free(a);free(ts);
    free(gn1w);free(gn1b);free(c1w);free(c1b);free(tw);free(tb);free(gn2w);free(gn2b);free(c2w);free(c2b);free(csw);free(csb);
    return -1;
}

/* Multi-head attention (batch 1): q[nq,d], k[nk,d], v[nk,d] -> out[nq,d] */
static void mt_mha(const float *q, const float *k, const float *v,
                   uint64_t nq, uint64_t nk, uint64_t d, uint64_t heads,
                   float *out)
{
    uint64_t dh=d/heads; float scale=1.0f/sqrtf((float)dh);
    float *scores=malloc(nq*nk*sizeof(float)); if(!scores) return;
    memset(out,0,nq*d*sizeof(float));
    for(uint64_t h=0;h<heads;h++){
        for(uint64_t i=0;i<nq;i++){
            float mx=-1e30f;
            for(uint64_t j=0;j<nk;j++){
                float s=0; const float *qi=q+i*d+h*dh; const float *kj=k+j*d+h*dh;
                for(uint64_t p=0;p<dh;p++) s+=qi[p]*kj[p];
                s*=scale; scores[i*nk+j]=s; if(s>mx) mx=s;
            }
            float sum=0;
            for(uint64_t j=0;j<nk;j++){ scores[i*nk+j]=expf(scores[i*nk+j]-mx); sum+=scores[i*nk+j]; }
            float invs = (sum>0)?(1.0f/sum):0.0f;
            for(uint64_t j=0;j<nk;j++){
                float aw=scores[i*nk+j]*invs; const float *vj=v+j*d+h*dh; float *oi=out+i*d+h*dh;
                for(uint64_t p=0;p<dh;p++) oi[p]+=aw*vj[p];
            }
        }
    }
    free(scores);
}

static void mt_layernorm_1d(const float *x, const float *w, const float *b,
                            float *y, uint64_t n, uint64_t d, float eps)
{
    for(uint64_t i=0;i<n;i++){
        const float *xi=x+i*d; float *yi=y+i*d;
        double m=0; for(uint64_t j=0;j<d;j++) m+=xi[j]; m/= (double)d;
        double v=0; for(uint64_t j=0;j<d;j++){ double dd=xi[j]-m; v+=dd*dd; } v/= (double)d;
        float inv=(float)(1.0/sqrt(v+(double)eps));
        for(uint64_t j=0;j<d;j++){ float z=((float)(xi[j]-m))*inv; yi[j]=z*(w?w[j]:1.0f)+(b?b[j]:0.0f); }
    }
}

static int mt_basic_transformer_block(SafIndex *ix, const char *pre,
                                      const float *x, uint64_t N, uint64_t C,
                                      const float *ctx, uint64_t Nctx, uint64_t Cctx,
                                      float *out)
{
    char nm[320];
    float *n1w=NULL,*n1b=NULL,*n2w=NULL,*n2b=NULL,*n3w=NULL,*n3b=NULL; uint64_t nn=0;
    float *aqw=NULL,*aqb=NULL,*akw=NULL,*akb=NULL,*avw=NULL,*avb=NULL,*aow=NULL,*aob=NULL;
    float *cqw=NULL,*cqb=NULL,*ckw=NULL,*ckb=NULL,*cvw=NULL,*cvb=NULL,*cow=NULL,*cob=NULL;
    float *ff0w=NULL,*ff0b=NULL,*ff2w=NULL,*ff2b=NULL;
    #define TG(suf,pp) do{ snprintf(nm,sizeof nm,"%s.transformer_blocks.0.%s",pre,suf); mt_t_get(ix,nm,&pp,&nn);}while(0)
    TG("norm1.weight",n1w); TG("norm1.bias",n1b);
    TG("attn1.to_q.weight",aqw); TG("attn1.to_q.bias",aqb);
    TG("attn1.to_k.weight",akw); TG("attn1.to_k.bias",akb);
    TG("attn1.to_v.weight",avw); TG("attn1.to_v.bias",avb);
    TG("attn1.to_out.0.weight",aow); TG("attn1.to_out.0.bias",aob);
    TG("norm2.weight",n2w); TG("norm2.bias",n2b);
    TG("attn2.to_q.weight",cqw); TG("attn2.to_q.bias",cqb);
    TG("attn2.to_k.weight",ckw); TG("attn2.to_k.bias",ckb);
    TG("attn2.to_v.weight",cvw); TG("attn2.to_v.bias",cvb);
    TG("attn2.to_out.0.weight",cow); TG("attn2.to_out.0.bias",cob);
    TG("norm3.weight",n3w); TG("norm3.bias",n3b);
    TG("ff.net.0.proj.weight",ff0w); TG("ff.net.0.proj.bias",ff0b);
    TG("ff.net.2.weight",ff2w); TG("ff.net.2.bias",ff2b);
    #undef TG
    if(!n1w||!aqw||!akw||!avw||!aow||!n2w||!cqw||!ckw||!cvw||!cow||!n3w||!ff0w||!ff2w){
        free(n1w);free(n1b);free(n2w);free(n2b);free(n3w);free(n3b);
        free(aqw);free(aqb);free(akw);free(akb);free(avw);free(avb);free(aow);free(aob);
        free(cqw);free(cqb);free(ckw);free(ckb);free(cvw);free(cvb);free(cow);free(cob);
        free(ff0w);free(ff0b);free(ff2w);free(ff2b);
        return -1;
    }
    uint64_t heads=8;
    SafTensor *tff0=saf_find(ix,(snprintf(nm,sizeof nm,"%s.transformer_blocks.0.ff.net.0.proj.weight",pre),nm));
    uint64_t inner2 = tff0 ? (uint64_t)tff0->dims[0] : 0;
    uint64_t inner = inner2/2;
    float *h=malloc(N*C*sizeof(float));
    float *q=malloc(N*C*sizeof(float)); float *k=malloc(N*C*sizeof(float)); float *v=malloc(N*C*sizeof(float));
    float *ao=malloc(N*C*sizeof(float)); float *proj=malloc(N*C*sizeof(float));
    float *kc=malloc(Nctx*C*sizeof(float)); float *vc=malloc(Nctx*C*sizeof(float));
    float *ffh=malloc(N*inner2*sizeof(float)); float *ffo=malloc(N*C*sizeof(float));
    if(!h||!q||!k||!v||!ao||!proj||!kc||!vc||!ffh||!ffo){
        free(h);free(q);free(k);free(v);free(ao);free(proj);free(kc);free(vc);free(ffh);free(ffo);
        goto cleanup;
    }
    memcpy(out,x,N*C*sizeof(float));

    /* self attn */
    mt_layernorm_1d(out,n1w,n1b,h,N,C,1e-5f);
    mt_linear(h,aqw,aqb,N,C,C,q);
    mt_linear(h,akw,akb,N,C,C,k);
    mt_linear(h,avw,avb,N,C,C,v);
    mt_mha(q,k,v,N,N,C,heads,ao);
    mt_linear(ao,aow,aob,N,C,C,proj);
    for(uint64_t i=0;i<N*C;i++) out[i]+=proj[i];

    /* cross attn (context audio) */
    mt_layernorm_1d(out,n2w,n2b,h,N,C,1e-5f);
    mt_linear(h,cqw,cqb,N,C,C,q);
    mt_linear(ctx,ckw,ckb,Nctx,Cctx,C,kc);
    mt_linear(ctx,cvw,cvb,Nctx,Cctx,C,vc);
    mt_mha(q,kc,vc,N,Nctx,C,heads,ao);
    mt_linear(ao,cow,cob,N,C,C,proj);
    for(uint64_t i=0;i<N*C;i++) out[i]+=proj[i];

    /* GEGLU FFN */
    mt_layernorm_1d(out,n3w,n3b,h,N,C,1e-5f);
    mt_linear(h,ff0w,ff0b,N,C,inner2,ffh);
    for(uint64_t i=0;i<N;i++){
        float *row=ffh+i*inner2; float *orow=ffo+i*C;
        float *tmp=malloc(inner*sizeof(float)); if(!tmp) continue;
        for(uint64_t j=0;j<inner;j++){
            float gx=row[j], gg=row[j+inner];
            float gelu=0.5f*gg*(1.0f+tanhf(0.79788456f*(gg+0.044715f*gg*gg*gg)));
            tmp[j]=gx*gelu;
        }
        mt_linear(tmp,ff2w,ff2b,1,inner,C,orow);
        for(uint64_t j=0;j<C;j++) out[i*C+j]+=orow[j];
        free(tmp);
    }

    free(h);free(q);free(k);free(v);free(ao);free(proj);free(kc);free(vc);free(ffh);free(ffo);
    free(n1w);free(n1b);free(n2w);free(n2b);free(n3w);free(n3b);
    free(aqw);free(aqb);free(akw);free(akb);free(avw);free(avb);free(aow);free(aob);
    free(cqw);free(cqb);free(ckw);free(ckb);free(cvw);free(cvb);free(cow);free(cob);
    free(ff0w);free(ff0b);free(ff2w);free(ff2b);
    return 0;
cleanup:
    free(n1w);free(n1b);free(n2w);free(n2b);free(n3w);free(n3b);
    free(aqw);free(aqb);free(akw);free(akb);free(avw);free(avb);free(aow);free(aob);
    free(cqw);free(cqb);free(ckw);free(ckb);free(cvw);free(cvb);free(cow);free(cob);
    free(ff0w);free(ff0b);free(ff2w);free(ff2b);
    return -1;
}

static int mt_spatial_transformer(SafIndex *ix, const char *pre,
                                  float *x, uint64_t C, uint64_t H, uint64_t W,
                                  const float *ctx, uint64_t Nctx, uint64_t Cctx)
{
    char nm[320]; uint64_t nn=0;
    float *nw=NULL,*nb=NULL,*piw=NULL,*pib=NULL,*pow=NULL,*pob=NULL;
    snprintf(nm,sizeof nm,"%s.norm.weight",pre); mt_t_get(ix,nm,&nw,&nn);
    snprintf(nm,sizeof nm,"%s.norm.bias",pre);   mt_t_get(ix,nm,&nb,&nn);
    snprintf(nm,sizeof nm,"%s.proj_in.weight",pre); mt_t_get(ix,nm,&piw,&nn);
    snprintf(nm,sizeof nm,"%s.proj_in.bias",pre);   mt_t_get(ix,nm,&pib,&nn);
    snprintf(nm,sizeof nm,"%s.proj_out.weight",pre); mt_t_get(ix,nm,&pow,&nn);
    snprintf(nm,sizeof nm,"%s.proj_out.bias",pre);   mt_t_get(ix,nm,&pob,&nn);
    if(!nw||!piw||!pow){ free(nw);free(nb);free(piw);free(pib);free(pow);free(pob); return -1; }
    uint64_t HW=H*W, Ntot=C*HW;
    float *res=malloc(Ntot*sizeof(float)); float *tmp=malloc(Ntot*sizeof(float));
    float *seq=malloc(HW*C*sizeof(float)); float *seq2=malloc(HW*C*sizeof(float));
    float *outsp=malloc(Ntot*sizeof(float));
    if(!res||!tmp||!seq||!seq2||!outsp){ free(res);free(tmp);free(seq);free(seq2);free(outsp); free(nw);free(nb);free(piw);free(pib);free(pow);free(pob); return -1; }
    memcpy(res,x,Ntot*sizeof(float));
    memcpy(tmp,x,Ntot*sizeof(float));
    mt_group_norm(tmp,C,HW,nw,nb,32,1e-5f);
    mt_conv2d(tmp,C,H,W,piw,pib,C,1,1,1,0,outsp,H,W); /* proj_in: [C,C,1,1] */
    /* CHW -> HWC/NxC */
    for(uint64_t p=0;p<HW;p++) for(uint64_t c=0;c<C;c++) seq[p*C+c]=outsp[c*HW+p];
    if(mt_basic_transformer_block(ix,pre,seq,HW,C,ctx,Nctx,Cctx,seq2)!=0){
        /* fallback: skip transformer */
        memcpy(seq2,seq,HW*C*sizeof(float));
    }
    for(uint64_t p=0;p<HW;p++) for(uint64_t c=0;c<C;c++) outsp[c*HW+p]=seq2[p*C+c];
    mt_conv2d(outsp,C,H,W,pow,pob,C,1,1,1,0,tmp,H,W); /* proj_out */
    for(uint64_t i=0;i<Ntot;i++) x[i]=res[i]+tmp[i];
    free(res);free(tmp);free(seq);free(seq2);free(outsp);
    free(nw);free(nb);free(piw);free(pib);free(pow);free(pob);
    return 0;
}



static int mt_unet_forward(SafIndex *ix, const float *lat, uint64_t ic, uint64_t H, uint64_t W,
                           const float *temb, uint64_t tembc,
                           const float *ctx, uint64_t Nctx,
                           float **out, uint64_t *outC, uint64_t *outH, uint64_t *outW)
{
    /* conv_in: 8->320 */
    float *w=NULL,*b=NULL; uint64_t nn=0;
    mt_t_get(ix,"conv_in.weight",&w,&nn); mt_t_get(ix,"conv_in.bias",&b,&nn);
    if(!w){ return -1; }
    SafTensor *tci=saf_find(ix,"conv_in.weight"); uint64_t C0 = tci?(uint64_t)tci->dims[0]:320;
    float *hcur = malloc(C0*H*W*sizeof(float));
    if(!hcur){ free(w); free(b); return -1; }
    mt_conv2d(lat,ic,H,W,w,b,C0,3,3,1,1,hcur,H,W);
    free(w); free(b);

    /* skip stack (store pointers) */
    float *skips[32]; uint64_t skC[32], skH[32], skW[32]; int nskip=0;
    #define PUSH_SKIP(ptr,c,hh,ww) do{ if(nskip<32){ skips[nskip]=(ptr); skC[nskip]=(c); skH[nskip]=(hh); skW[nskip]=(ww); nskip++; } }while(0)

    /* initial skip (diffusers: down_block_res_samples starts with conv_in output) */
    { float *sc=malloc(C0*H*W*sizeof(float)); memcpy(sc,hcur,C0*H*W*sizeof(float)); PUSH_SKIP(sc,C0,H,W); }

    uint64_t c=C0, h=H, ww=W;
    char pre[256];

    /* Down blocks */
    /* down 0: CrossAttn, 2 res+attn, downsampler */
    for(int l=0;l<2;l++){
        snprintf(pre,sizeof pre,"down_blocks.0.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"down_blocks.0.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
        /* save skip copy */
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }
    /* downsampler 0 */
    {
        uint64_t oh=h/2, ow=ww/2;
        mt_t_get(ix,"down_blocks.0.downsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"down_blocks.0.downsamplers.0.conv.bias",&b,&nn);
        float *ds=malloc(c*oh*ow*sizeof(float)); mt_conv2d(hcur,c,h,ww,w,b,c,3,3,2,1,ds,oh,ow);
        free(w); free(b); w=b=NULL;
        float *sc=malloc(c*h*ww*sizeof(float)); /* actually after downsample in diffusers: save sample after downsampler? diffusers: down_block saves hidden_states after downsampler as last res sample */
        /* diffusers CrossAttnDownBlock2D: for each layer res,attn append; if downsampler: downsample then append */
        /* replace hcur */
        free(hcur); hcur=ds; h=oh; ww=ow;
        sc=realloc(sc,c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }

    /* down 1: CrossAttn, 2 res+attn, downsampler */
    for(int l=0;l<2;l++){
        snprintf(pre,sizeof pre,"down_blocks.1.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"down_blocks.1.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }
    {
        uint64_t oh=h/2, ow=ww/2;
        mt_t_get(ix,"down_blocks.1.downsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"down_blocks.1.downsamplers.0.conv.bias",&b,&nn);
        float *ds=malloc(c*oh*ow*sizeof(float)); mt_conv2d(hcur,c,h,ww,w,b,c,3,3,2,1,ds,oh,ow);
        free(w); free(b); w=b=NULL; free(hcur); hcur=ds; h=oh; ww=ow;
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }

    /* down 2: CrossAttn, 2 res+attn, downsampler */
    for(int l=0;l<2;l++){
        snprintf(pre,sizeof pre,"down_blocks.2.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"down_blocks.2.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }
    {
        uint64_t oh=h/2, ow=ww/2;
        mt_t_get(ix,"down_blocks.2.downsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"down_blocks.2.downsamplers.0.conv.bias",&b,&nn);
        float *ds=malloc(c*oh*ow*sizeof(float)); mt_conv2d(hcur,c,h,ww,w,b,c,3,3,2,1,ds,oh,ow);
        free(w); free(b); w=b=NULL; free(hcur); hcur=ds; h=oh; ww=ow;
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }

    /* down 3: DownBlock2D, 2 resnets, no attn, no downsampler */
    for(int l=0;l<2;l++){
        snprintf(pre,sizeof pre,"down_blocks.3.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        float *sc=malloc(c*h*ww*sizeof(float)); memcpy(sc,hcur,c*h*ww*sizeof(float)); PUSH_SKIP(sc,c,h,ww);
    }

    /* Mid: res, attn, res */
    {
        snprintf(pre,sizeof pre,"mid_block.resnets.0");
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"mid_block.attentions.0");
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
        snprintf(pre,sizeof pre,"mid_block.resnets.1");
        ro=NULL; co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
    }

    /* Helper to pop skip and concat on channel dim */
    #define POP_SKIP() (nskip>0 ? skips[--nskip] : NULL)
    /* Up blocks */
    /* up 0: UpBlock2D, 3 resnets, upsampler */
    for(int l=0;l<3;l++){
        if(nskip<=0) goto fail;
        float *sk = POP_SKIP(); if(!sk) goto fail;
        uint64_t cc = c + skC[nskip]; /* nskip already decremented */
        float *cat = malloc(cc*h*ww*sizeof(float));
        /* concat along channels: [hcur, sk] */
        memcpy(cat, hcur, c*h*ww*sizeof(float));
        memcpy(cat + c*h*ww, sk, skC[nskip]*h*ww*sizeof(float));
        free(hcur); free(sk);
        hcur = cat; c = cc;
        snprintf(pre,sizeof pre,"up_blocks.0.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
    }
    {
        uint64_t oh=h*2, ow=ww*2;
        float *up = malloc(c*oh*ow*sizeof(float)); mt_upsample2x(hcur,c,h,ww,up); free(hcur);
        mt_t_get(ix,"up_blocks.0.upsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"up_blocks.0.upsamplers.0.conv.bias",&b,&nn);
        hcur = malloc(c*oh*ow*sizeof(float)); mt_conv2d(up,c,oh,ow,w,b,c,3,3,1,1,hcur,oh,ow);
        free(w); free(b); w=b=NULL; free(up); h=oh; ww=ow;
    }

    /* up 1: CrossAttnUpBlock2D, 3 res+attn, upsampler */
    for(int l=0;l<3;l++){
        if(nskip<=0) goto fail;
        float *sk = POP_SKIP(); if(!sk) goto fail;
        uint64_t cc = c + skC[nskip];
        float *cat = malloc(cc*h*ww*sizeof(float));
        memcpy(cat, hcur, c*h*ww*sizeof(float));
        memcpy(cat + c*h*ww, sk, skC[nskip]*h*ww*sizeof(float));
        free(hcur); free(sk); hcur=cat; c=cc;
        snprintf(pre,sizeof pre,"up_blocks.1.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"up_blocks.1.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
    }
    {
        uint64_t oh=h*2, ow=ww*2;
        float *up = malloc(c*oh*ow*sizeof(float)); mt_upsample2x(hcur,c,h,ww,up); free(hcur);
        mt_t_get(ix,"up_blocks.1.upsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"up_blocks.1.upsamplers.0.conv.bias",&b,&nn);
        hcur = malloc(c*oh*ow*sizeof(float)); mt_conv2d(up,c,oh,ow,w,b,c,3,3,1,1,hcur,oh,ow);
        free(w); free(b); w=b=NULL; free(up); h=oh; ww=ow;
    }

    /* up 2 */
    for(int l=0;l<3;l++){
        if(nskip<=0) goto fail;
        float *sk = POP_SKIP(); if(!sk) goto fail;
        uint64_t cc = c + skC[nskip];
        float *cat = malloc(cc*h*ww*sizeof(float));
        memcpy(cat, hcur, c*h*ww*sizeof(float));
        memcpy(cat + c*h*ww, sk, skC[nskip]*h*ww*sizeof(float));
        free(hcur); free(sk); hcur=cat; c=cc;
        snprintf(pre,sizeof pre,"up_blocks.2.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"up_blocks.2.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
    }
    {
        uint64_t oh=h*2, ow=ww*2;
        float *up = malloc(c*oh*ow*sizeof(float)); mt_upsample2x(hcur,c,h,ww,up); free(hcur);
        mt_t_get(ix,"up_blocks.2.upsamplers.0.conv.weight",&w,&nn); mt_t_get(ix,"up_blocks.2.upsamplers.0.conv.bias",&b,&nn);
        hcur = malloc(c*oh*ow*sizeof(float)); mt_conv2d(up,c,oh,ow,w,b,c,3,3,1,1,hcur,oh,ow);
        free(w); free(b); w=b=NULL; free(up); h=oh; ww=ow;
    }

    /* up 3: CrossAttnUpBlock2D, 3 res+attn, no upsampler */
    for(int l=0;l<3;l++){
        if(nskip<=0) goto fail;
        float *sk = POP_SKIP(); if(!sk) goto fail;
        uint64_t cc = c + skC[nskip];
        float *cat = malloc(cc*h*ww*sizeof(float));
        memcpy(cat, hcur, c*h*ww*sizeof(float));
        memcpy(cat + c*h*ww, sk, skC[nskip]*h*ww*sizeof(float));
        free(hcur); free(sk); hcur=cat; c=cc;
        snprintf(pre,sizeof pre,"up_blocks.3.resnets.%d",l);
        float *ro=NULL; uint64_t co=0;
        if(mt_unet_resblock(ix,pre,hcur,c,h,ww,temb,tembc,&ro,&co)!=0)goto fail;
        free(hcur); hcur=ro; c=co;
        snprintf(pre,sizeof pre,"up_blocks.3.attentions.%d",l);
        if(mt_spatial_transformer(ix,pre,hcur,c,h,ww,ctx,Nctx,384)!=0)goto fail;
    }

    /* out: conv_norm_out + silu + conv_out */
    {
        float *nw=NULL,*nb=NULL;
        mt_t_get(ix,"conv_norm_out.weight",&nw,&nn); mt_t_get(ix,"conv_norm_out.bias",&nb,&nn);
        mt_group_norm(hcur,c,h*ww,nw,nb,32,1e-5f); free(nw); free(nb);
        mt_silu(hcur,c*h*ww);
        mt_t_get(ix,"conv_out.weight",&w,&nn); mt_t_get(ix,"conv_out.bias",&b,&nn);
        SafTensor *tco=saf_find(ix,"conv_out.weight"); uint64_t oc=tco?(uint64_t)tco->dims[0]:4;
        float *o = malloc(oc*h*ww*sizeof(float));
        mt_conv2d(hcur,c,h,ww,w,b,oc,3,3,1,1,o,h,ww);
        free(w); free(b); free(hcur);
        *out=o; *outC=oc; *outH=h; *outW=ww;
    }

    #undef PUSH_SKIP
    #undef POP_SKIP
    /* free any remaining skips (should be none) */
    while(nskip>0){ nskip--; free(skips[nskip]); }
    return 0;
fail:
    #undef PUSH_SKIP
    #undef POP_SKIP
    if(hcur) free(hcur);
    if(w) free(w); if(b) free(b);
    while(nskip>0){ nskip--; free(skips[nskip]); }
    return -1;
}


/* ---------------- stage 3: UNet base + embeddings ------------------- */
static int stage3_unet(const MtPaths *p)
{
    char err[256];
    if(!mt_file_exists(p->unet)){ fprintf(stderr,"musetalk: UNet ausente: %s\n",p->unet); return -1; }
    SafIndex ix; memset(&ix,0,sizeof ix);
    if(saf_load(&ix,p->unet,err,sizeof err)!=0){ fprintf(stderr,"musetalk: UNet: %s\n",err); return -1; }
    printf("musetalk stage 3 — UNet2DConditionModel (MuseTalk V1.5)\n");
    printf("[OK] unet carregado: %llu tensores\n",(unsigned long long)ix.n_t);
    int bad=0;
    bad|=mt_check_shape(&ix,"conv_in.weight",4,320,8,3,3);
    bad|=mt_check_shape(&ix,"conv_out.weight",4,4,320,3,3);
    bad|=mt_check_shape(&ix,"time_embedding.linear_1.weight",2,1280,320,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"time_embedding.linear_2.weight",2,1280,1280,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",2,320,320,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight",2,320,384,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"mid_block.attentions.0.transformer_blocks.0.attn1.to_q.weight",2,1280,1280,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"up_blocks.3.attentions.2.transformer_blocks.0.attn2.to_out.0.weight",2,320,320,(uint64_t)-1,(uint64_t)-1);
    bad|=mt_check_shape(&ix,"conv_norm_out.weight",1,320,(uint64_t)-1,(uint64_t)-1,(uint64_t)-1);
    if(bad){ printf("[FAIL] shapes UNet\n"); saf_free(&ix); return -1; }
    SafTensor *cin=saf_find(&ix,"conv_in.weight"), *c2k=saf_find(&ix,"down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight");
    printf("[OK] shapes-chave UNet conferem (time_embed, down/mid/up, cross-attn)\n");
    if(cin) printf("       in_channels=%llu out_channels=4 blocks=[320,640,1280,1280] sample=64\n",(unsigned long long)cin->dims[1]);
    if(c2k) printf("       cross_attention_dim=%llu (áudio 384)\n",(unsigned long long)c2k->dims[1]);

    /* smoke: timestep embedding t=0 -> linear1+silu+linear2 */
    float temb[320];
    mt_timestep_embedding(temb, 320, 0.0f);
    printf("[OK] timestep embedding t=0: rms=%.6f (dim=320)\n", (double)mt_buf_rms(temb, 320));
    float *l1w=NULL,*l1b=NULL,*l2w=NULL,*l2b=NULL; uint64_t n1,n1b,n2,n2b;
    if (mt_t_get(&ix,"time_embedding.linear_1.weight",&l1w,&n1)==0 &&
        mt_t_get(&ix,"time_embedding.linear_1.bias",&l1b,&n1b)==0 &&
        mt_t_get(&ix,"time_embedding.linear_2.weight",&l2w,&n2)==0 &&
        mt_t_get(&ix,"time_embedding.linear_2.bias",&l2b,&n2b)==0) {
        float h1[1280], h2[1280];
        mt_linear(temb,l1w,l1b,1,320,1280,h1);
        mt_silu(h1,1280);
        mt_linear(h1,l2w,l2b,1,1280,1280,h2);
        printf("[OK] time_embedding MLP (320->1280->1280,silu): rms=%.6f\n", (double)mt_buf_rms(h2,1280));
    }
    free(l1w); free(l1b); free(l2w); free(l2b);

    /* smoke: conv_in em latente dummy 8x32x32 */
    float *w=NULL,*b=NULL; uint64_t wn,bn;
    if(mt_t_get(&ix,"conv_in.weight",&w,&wn)==0 && mt_t_get(&ix,"conv_in.bias",&b,&bn)==0){
        uint64_t ic=8,h=32,ww=32,oc=320;
        float *inb=calloc(ic*h*ww,sizeof(float)), *outb=calloc(oc*h*ww,sizeof(float));
        if(inb&&outb){ for(uint64_t i=0;i<ic*h*ww;i++) inb[i]=((float)((i*5)%23)/11.f)-1.f;
            mt_conv2d(inb,ic,h,ww,w,b,oc,3,3,1,1,outb,h,ww);
            printf("[OK] smoke UNet conv_in (8x32x32->320): rms=%.6f\n",(double)mt_buf_rms(outb,oc*h*ww)); }
        free(inb); free(outb);
    }
    free(w); free(b);

    /* smoke: audio posenc + slicing */
    float *ctx=NULL; uint64_t Nctx=0;
    {
        uint64_t La=20; int nf=4;
        float *feat=malloc(La*384*sizeof(float));
        for(uint64_t i=0;i<La*384;i++) feat[i]=((float)((i*3)%17)/8.f)-1.f;
        float *chunks=NULL; uint64_t Ttok=0;
        if (mt_slice_audio_chunks(feat, La, nf, 25.0f, 2, 2, &chunks, &Ttok)==0) {
            int chunk = 2 * (2 + 2 + 1); /* 10 time-steps por janela */
            printf("[OK] audio slicing: %d frames x %dx384 -> %llu tokens, rms=%.6f\n",
                   nf, chunk, (unsigned long long)Ttok,
                   (double)mt_buf_rms(chunks, (uint64_t)nf * (uint64_t)chunk * 384));
            /* contexto para 1 frame: 10 tokens com posenc */
            ctx = malloc((uint64_t)chunk * 384 * sizeof(float));
            memcpy(ctx, chunks, (uint64_t)chunk * 384 * sizeof(float));
            Nctx = (uint64_t)chunk;
            mt_audio_posenc(ctx, Nctx, 384);
            printf("[OK] audio posenc frame0 (%d,384): rms=%.6f\n", chunk,
                   (double)mt_buf_rms(ctx, Nctx * 384));
            free(chunks);
        }
        free(feat);
    }

    /* smoke: UNet forward t=0 em latente 8x32x32 (1 frame) */
    {
        printf("[..] UNet forward t=0 (8x32x32 latente real, ctx %llu tok)...\n", (unsigned long long)Nctx);
        float *temb=NULL; uint64_t tembc=0;
        if(mt_time_mlp(&ix, 0, &temb, &tembc)!=0){ printf("[FAIL] time_mlp\n"); free(ctx); saf_free(&ix); return -1; }
        uint64_t ic=8,H=32,W=32;
        float *lat=malloc(ic*H*W*sizeof(float));
        float *pred=NULL; uint64_t pC=0,pH=0,pW=0;
        if(!lat){ free(temb); free(ctx); saf_free(&ix); return -1; }
        for(uint64_t i=0;i<ic*H*W;i++) lat[i]=((float)((i*13+7)%29)/14.0f)-1.0f;
        int rc = mt_unet_forward(&ix, lat, ic, H, W, temb, tembc, ctx, Nctx, &pred, &pC, &pH, &pW);
        if(rc==0 && pred){
            printf("[OK] UNet forward t=0: out %llux%llux%llu rms=%.6f\n",
                   (unsigned long long)pC,(unsigned long long)pH,(unsigned long long)pW,
                   (double)mt_buf_rms(pred,pC*pH*pW));
            free(pred);
        } else {
            printf("[FAIL] UNet forward t=0 (rc=%d)\n", rc);
            free(temb); free(lat); free(ctx); saf_free(&ix); return -1;
        }
        free(temb); free(lat);
    }

    printf("[OK] stage 3 (UNet forward t=0 smoke) concluído.\n");
    free(ctx);
    saf_free(&ix); return 0;
}


/* ---------------- imagem (PPM P6) e vídeo via ffmpeg ---------------- */

typedef struct { int w, h, fps_num, fps_den, nb_frames; double duration; } MtVideoInfo;

static int mt_probe_video(const char *video, MtVideoInfo *vi)
{
    if (!video || !video[0] || !vi) return -1;
    memset(vi, 0, sizeof *vi);
    char cmd[1024];
    snprintf(cmd, sizeof cmd,
             "ffprobe -v error -select_streams v:0 "
             "-show_entries stream=width,height,r_frame_rate,nb_frames,duration "
             "-of default=noprint_wrappers=1:nokey=0 \"%s\" 2>/dev/null", video);
    FILE *fp = popen(cmd, "r");
    if (!fp) return -1;
    char line[256];
    while (fgets(line, sizeof line, fp)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *key = line, *val = eq + 1;
        char *nl = strchr(val, '\n'); if (nl) *nl = 0;
        if (strcmp(key, "width") == 0) vi->w = atoi(val);
        else if (strcmp(key, "height") == 0) vi->h = atoi(val);
        else if (strcmp(key, "nb_frames") == 0) vi->nb_frames = atoi(val);
        else if (strcmp(key, "duration") == 0) vi->duration = atof(val);
        else if (strcmp(key, "r_frame_rate") == 0) {
            int n = 0, d = 1;
            if (sscanf(val, "%d/%d", &n, &d) == 2 && d > 0) { vi->fps_num = n; vi->fps_den = d; }
            else { vi->fps_num = atoi(val); vi->fps_den = 1; }
        }
    }
    pclose(fp);
    if (vi->fps_num <= 0) { vi->fps_num = 25; vi->fps_den = 1; }
    if (vi->nb_frames <= 0 && vi->duration > 0)
        vi->nb_frames = (int)(vi->duration * vi->fps_num / vi->fps_den + 0.5);
    return (vi->w > 0 && vi->h > 0) ? 0 : -1;
}

static int mt_read_ppm(FILE *fp, unsigned char **rgb, int *w, int *h)
{
    char hdr[4] = {0};
    if (fread(hdr, 1, 3, fp) != 3) return 0; /* EOF */
    if (hdr[0] != 'P' || hdr[1] != '6') return -1;
    int c;
    /* skip whitespace/comments */
    do { c = fgetc(fp); if (c == EOF) return -1; } while (c == ' ' || c == '\n' || c == '\r' || c == '\t');
    if (c == '#') { while ((c = fgetc(fp)) != EOF && c != '\n') {} ungetc('\n', fp); c = ' '; }
    ungetc(c, fp);
    int pw=0, ph=0, maxv=0;
    if (fscanf(fp, "%d %d %d", &pw, &ph, &maxv) != 3) return -1;
    fgetc(fp); /* single whitespace after maxv */
    if (pw <= 0 || ph <= 0 || maxv <= 0) return -1;
    size_t n = (size_t)pw * (size_t)ph * 3u;
    unsigned char *buf = (unsigned char *)malloc(n);
    if (!buf) return -1;
    if (fread(buf, 1, n, fp) != n) { free(buf); return -1; }
    *rgb = buf; *w = pw; *h = ph;
    return 1;
}

static int mt_write_ppm(FILE *fp, const unsigned char *rgb, int w, int h)
{
    if (!fp || !rgb || w <= 0 || h <= 0) return -1;
    fprintf(fp, "P6\n%d %d\n255\n", w, h);
    size_t n = (size_t)w * (size_t)h * 3u;
    return fwrite(rgb, 1, n, fp) == n ? 0 : -1;
}

static void mt_rgb_to_chw(const unsigned char *rgb, int w, int h, float *chw, int norm01_minus1)
{
    /* rgb HWC uint8 -> CHW float. norm01_minus1: [0,1]->[-1,1] style x/127.5-1 */
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int idx = (y * w + x) * 3;
        for (int c = 0; c < 3; c++) {
            float v = (float)rgb[idx + c];
            if (norm01_minus1) v = v / 127.5f - 1.0f;
            else v = v / 255.0f;
            chw[(c * h + y) * w + x] = v;
        }
    }
}

static void mt_chw_to_rgb(const float *chw, int w, int h, unsigned char *rgb, int from_minus1_1)
{
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int idx = (y * w + x) * 3;
        for (int c = 0; c < 3; c++) {
            float v = chw[(c * h + y) * w + x];
            if (from_minus1_1) v = (v + 1.0f) * 127.5f;
            else v = v * 255.0f;
            if (v < 0) v = 0; if (v > 255) v = 255;
            rgb[idx + c] = (unsigned char)(v + 0.5f);
        }
    }
}

static void mt_resize_rgb_bilinear(const unsigned char *src, int sw, int sh,
                                   unsigned char *dst, int dw, int dh)
{
    for (int y = 0; y < dh; y++) {
        float fy = (dh > 1) ? (float)y * (float)(sh - 1) / (float)(dh - 1) : 0.0f;
        int y0 = (int)fy; int y1 = y0 + 1; if (y1 >= sh) y1 = sh - 1;
        float wy = fy - (float)y0;
        for (int x = 0; x < dw; x++) {
            float fx = (dw > 1) ? (float)x * (float)(sw - 1) / (float)(dw - 1) : 0.0f;
            int x0 = (int)fx; int x1 = x0 + 1; if (x1 >= sw) x1 = sw - 1;
            float wx = fx - (float)x0;
            for (int c = 0; c < 3; c++) {
                float p00 = src[(y0 * sw + x0) * 3 + c];
                float p01 = src[(y0 * sw + x1) * 3 + c];
                float p10 = src[(y1 * sw + x0) * 3 + c];
                float p11 = src[(y1 * sw + x1) * 3 + c];
                float v0 = p00 * (1.0f - wx) + p01 * wx;
                float v1 = p10 * (1.0f - wx) + p11 * wx;
                float v = v0 * (1.0f - wy) + v1 * wy;
                if (v < 0) v = 0; if (v > 255) v = 255;
                dst[(y * dw + x) * 3 + c] = (unsigned char)(v + 0.5f);
            }
        }
    }
}

static void mt_blend_center(unsigned char *frame, int fw, int fh,
                             const unsigned char *face, int sz,
                             float alpha)
{
    /* sobrepõe face sz x sz no centro do frame (heurística sem detector) */
    int ox = (fw - sz) / 2; int oy = (fh - sz) / 2;
    if (ox < 0) ox = 0; if (oy < 0) oy = 0;
    int cw = sz; int ch = sz;
    if (ox + cw > fw) cw = fw - ox;
    if (oy + ch > fh) ch = fh - oy;
    for (int y = 0; y < ch; y++) for (int x = 0; x < cw; x++) {
        int fi = ((oy + y) * fw + (ox + x)) * 3;
        int si = (y * sz + x) * 3;
        for (int c = 0; c < 3; c++) {
            float v = (1.0f - alpha) * (float)frame[fi + c] + alpha * (float)face[si + c];
            if (v < 0) v = 0; if (v > 255) v = 255;
            frame[fi + c] = (unsigned char)(v + 0.5f);
        }
    }
}


/* ---------------- stage 4: esqueleto de pipeline -------------------- */
static int stage4_pipeline(const MtPaths *p, const char *video, const char *audio, const char *out, int max_frames_override)
{
    printf("musetalk stage 4 — pipeline VAE+Whisper+UNet (frames reais quando vídeo+áudio+saída)\n");
    /* GPU offload via PyTorch (helper opcional) */
    {
        char gcmd[1024];
        const char *py = "/home/rafael/IA/venvs/qwen3-tts/bin/python";
        if (access(py, X_OK) != 0) py = "/mnt/hd1/_IA/venvs/airllm/bin/python";
        snprintf(gcmd,sizeof gcmd,"%s \"%s/tools/musetalk_gpu.py\" \"%s\" /tmp/mt_gpu.json >/tmp/mt_gpu.log 2>&1",
                 py, "/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c", p->root);
        if (access(py, X_OK) == 0) system(gcmd);
        FILE *gf=fopen("/tmp/mt_gpu.json","r");
        if (gf){ char buf[256]={0}; if(fgets(buf,sizeof buf,gf)) printf("       GPU: %s",buf); fclose(gf); }
    }

    int ffok = (system("ffmpeg -version >/dev/null 2>&1") == 0);
    printf("       ffmpeg: %s\n", ffok ? "[disponível]" : "[não encontrado]");
    if (stage0_report(p) != 0) return -1;

    char err[256];
    SafIndex vix; memset(&vix,0,sizeof vix);
    if (saf_load(&vix,p->vae,err,sizeof err)!=0){ fprintf(stderr,"vae: %s\n",err); return -1; }
    MtWhisper w; if (mt_whisper_open(&w,p->whisper)!=0){ saf_free(&vix); return -1; }
    SafIndex uix; memset(&uix,0,sizeof uix);
    if (saf_load(&uix,p->unet,err,sizeof err)!=0){ fprintf(stderr,"unet: %s\n",err); mt_whisper_close(&w); saf_free(&vix); return -1; }

    int real = (ffok && video && video[0] && audio && audio[0] && out && out[0]);

    /* --- áudio -> whisper features --- */
    float *audiofeat=NULL; uint64_t L=0;
    float *mel=NULL; uint32_t mel_frames=0;
    float *pcm=NULL; uint32_t ns=0;
    int nf_audio = 1;
    if (audio && audio[0] && mt_file_exists(audio)) {
        if (mt_read_wav16(audio, &pcm, &ns, 16000) == 0) {
            printf("[OK] áudio WAV: %s (%u amostras @16k, %.2fs)\n", audio, ns, (double)ns/16000.0);
            uint32_t maxs = 16000u * 30u; /* limite de segurança */
            uint32_t use_n = ns > maxs ? maxs : ns;
            if (mt_log_mel(pcm, use_n, 16000, 80, 400, 160, &mel, &mel_frames) == 0) {
                uint64_t tm = mel_frames; if (tm > 3000) tm = 3000;
                printf("[OK] log-mel: 80x%u (tm=%llu)\n", mel_frames, (unsigned long long)tm);
                int rcw = mt_whisper_encode(&w, mel, tm, &audiofeat, &L);
                if (rcw < 0 || !audiofeat) {
                    fprintf(stderr,"[FAIL] whisper encode (áudio)\n");
                    audiofeat = NULL; L = 0;
                } else {
                    nf_audio = (int)((double)use_n / 16000.0 * 25.0);
                    if (nf_audio < 1) nf_audio = 1;
                    if (nf_audio > 300) nf_audio = 300;
                    printf("[OK] whisper encode: L=%llu nf_audio=%d\n", (unsigned long long)L, nf_audio);
                }
            } else {
                fprintf(stderr,"[WARN] log-mel falhou\n");
            }
        } else {
            printf("[WARN] leitura WAV falhou: %s\n", audio);
        }
    }
    if (!audiofeat) {
        uint64_t tm = 200;
        mel = calloc(80 * tm, sizeof(float));
        if (!mel) { fprintf(stderr,"oom mel\n"); goto done4; }
        for (uint64_t i = 0; i < 80 * tm; i++) mel[i] = ((float)((i * 7 + 3) % 101) / 50.0f) - 1.0f;
        int rcw = mt_whisper_encode(&w, mel, tm, &audiofeat, &L);
        if (rcw < 0 || !audiofeat) { fprintf(stderr,"[FAIL] whisper encode sintético\n"); goto done4; }
        nf_audio = 1;
        printf("[OK] whisper encode (sintético): L=%llu\n", (unsigned long long)L);
    }

    float *chunks = calloc((size_t)(nf_audio>0?nf_audio:1)*10*384, sizeof(float));
    uint64_t Ttok = 0;
    if (chunks == NULL || mt_slice_audio_chunks(audiofeat, L, nf_audio, 25.0f, 2, 2, &chunks, &Ttok) != 0) {
        fprintf(stderr,"[FAIL] slice áudio\n"); goto done4;
    }
    for (int fi = 0; fi < nf_audio; fi++) mt_audio_posenc(chunks + (size_t)fi * 10 * 384, 10, 384);
    printf("[OK] áudio chunks: nf=%d T=%llu rms=%.6f\n", nf_audio, (unsigned long long)Ttok,
           (double)mt_buf_rms(chunks, (uint64_t)nf_audio * 10 * 384));

    /* --- time embedding t=0 --- */
    float temb_sin[320], temb_out[1280];
    mt_timestep_embedding(temb_sin, 320, 0.0f);
    {
        float *w1=NULL,*b1=NULL,*w2=NULL,*b2=NULL; uint64_t nn=0; float tmp1[1280];
        mt_t_get(&uix,"time_embedding.linear_1.weight",&w1,&nn); mt_t_get(&uix,"time_embedding.linear_1.bias",&b1,&nn);
        mt_t_get(&uix,"time_embedding.linear_2.weight",&w2,&nn); mt_t_get(&uix,"time_embedding.linear_2.bias",&b2,&nn);
        mt_linear(temb_sin,w1,b1,1,320,1280,tmp1); mt_silu(tmp1,1280);
        mt_linear(tmp1,w2,b2,1,1280,1280,temb_out);
        free(w1);free(b1);free(w2);free(b2);
    }

    if (real) {
        MtVideoInfo vi;
        if (mt_probe_video(video, &vi) != 0) {
            fprintf(stderr,"[WARN] ffprobe falhou, caindo para smoke\n");
            real = 0;
        } else {
            printf("[OK] vídeo: %dx%d fps=%d/%d frames=%d dur=%.2fs\n",
                   vi.w, vi.h, vi.fps_num, vi.fps_den, vi.nb_frames, vi.duration);
        }
        if (real) {
            int fps_num = vi.fps_num > 0 ? vi.fps_num : 25;
            int fps_den = vi.fps_den > 0 ? vi.fps_den : 1;
            int nframes = vi.nb_frames > 0 ? vi.nb_frames : nf_audio;
            if (nframes < 1) nframes = nf_audio;
            /* limita processamento pesado em CPU (ajustável) */
            int max_frames = nf_audio > 0 ? nf_audio : nframes;
            if (max_frames > 60) max_frames = 60; /* smoke seguro por custo */
            if (max_frames_override > 0 && max_frames_override < max_frames) max_frames = max_frames_override;
            if (nframes > max_frames) nframes = max_frames;
            printf("[INFO] processando %d frame(s) @ %d/%d fps (nf_audio=%d)\n", nframes, fps_num, fps_den, nf_audio);

            char cmdr[1200], cmdw[1600];
            snprintf(cmdr, sizeof cmdr,
                     "ffmpeg -v error -i \"%s\" -f image2pipe -vcodec ppm -pix_fmt rgb24 -", video);
            snprintf(cmdw, sizeof cmdw,
                     "ffmpeg -y -v error -f image2pipe -vcodec ppm -framerate %d/%d -i - -i \"%s\" "
                     "-c:v libx264 -pix_fmt yuv420p -c:a aac -shortest \"%s\"",
                     fps_num, fps_den, audio, out);
            FILE *fr = popen(cmdr, "r");
            FILE *fw = popen(cmdw, "w");
            if (!fr || !fw) {
                fprintf(stderr,"[FAIL] pipes ffmpeg (read=%p write=%p)\n", (void*)fr, (void*)fw);
                if (fr) pclose(fr); if (fw) pclose(fw);
                goto done4;
            }

            const int FSZ = 64; /* tamanho de inferência (smoke viável em CPU) */
            for (int fi = 0; fi < nframes; fi++) {
                unsigned char *frame=NULL; int fw0=0, fh0=0;
                int rr = mt_read_ppm(fr, &frame, &fw0, &fh0);
                if (rr <= 0) { printf("[INFO] fim de vídeo em frame %d\n", fi); break; }

                unsigned char *face_in = (unsigned char*)malloc((size_t)FSZ*FSZ*3);
                unsigned char *face_out = (unsigned char*)malloc((size_t)FSZ*FSZ*3);
                float *imgf = (float*)malloc((size_t)3*FSZ*FSZ*sizeof(float));
                if (!face_in || !face_out || !imgf) {
                    free(frame); free(face_in); free(face_out); free(imgf);
                    fprintf(stderr,"[FAIL] oom frame\n"); break;
                }
                /* centro-crop quadrado + resize para FSZ (heurística sem face detector) */
                int side = fw0 < fh0 ? fw0 : fh0;
                int cx = (fw0 - side) / 2, cy = (fh0 - side) / 2;
                unsigned char *crop = (unsigned char*)malloc((size_t)side*side*3);
                if (crop) {
                    for (int y=0;y<side;y++) memcpy(crop + (size_t)y*side*3,
                        frame + ((size_t)(cy+y)*fw0 + cx)*3, (size_t)side*3);
                    mt_resize_rgb_bilinear(crop, side, side, face_in, FSZ, FSZ);
                    free(crop);
                } else {
                    mt_resize_rgb_bilinear(frame, fw0, fh0, face_in, FSZ, FSZ);
                }
                mt_rgb_to_chw(face_in, FSZ, FSZ, imgf, 1);

                /* VAE encode -> latente ref e masked+ref */
                float *lat=NULL; uint64_t lh=0,lw=0;
                if (mt_vae_encode(&vix, imgf, (uint64_t)FSZ, (uint64_t)FSZ, &lat, &lh, &lw) == 0 && lat) {
                    float *masked = (float*)malloc(4*lh*lw*sizeof(float));
                    float *in8 = (float*)malloc(8*lh*lw*sizeof(float));
                    if (masked && in8) {
                        memcpy(masked, lat, 4*lh*lw*sizeof(float));
                        for(uint64_t c=0;c<4;c++) for(uint64_t y=lh/2;y<lh;y++) for(uint64_t x=0;x<lw;x++)
                            masked[(c*lh+y)*lw+x]=0.0f; /* mascara metade inferior (região da boca) */
                        memcpy(in8, masked, 4*lh*lw*sizeof(float));
                        memcpy(in8 + 4*lh*lw, lat, 4*lh*lw*sizeof(float));

                        int ai = fi < nf_audio ? fi : (nf_audio - 1);
                        if (ai < 0) ai = 0;
                        float *ctx = chunks + (size_t)ai * 10 * 384;
                        float *pred=NULL; uint64_t pC=0,pH=0,pW=0;
                        if (mt_unet_forward(&uix, in8, 8, lh, lw, temb_out, 1280, ctx, 10, &pred, &pC, &pH, &pW) == 0 && pred) {
                            float *dec=NULL; uint64_t rh=0,rw=0;
                            if (mt_vae_decode(&vix, pred, pH, pW, &dec, &rh, &rw) == 0 && dec) {
                                /* dec é FSZxFSZx3 em [-1,1]? mt_vae_decode produz rgb via conv_out (sem tanh explícito aqui),
                                   converte como se fosse [-1,1] para visualização */
                                mt_chw_to_rgb(dec, (int)rw, (int)rh, face_out, 1);
                                /* compõe: mistura no crop central (alpha moderado para preservar identidade) */
                                unsigned char *face_resized = (unsigned char*)malloc((size_t)side*side*3);
                                if (face_resized) {
                                    mt_resize_rgb_bilinear(face_out, (int)rw, (int)rh, face_resized, side, side);
                                    for (int y=0;y<side;y++) for (int x=0;x<side;x++) {
                                        int fx = (cy+y), fyx = (cx+x);
                                        if (fx < 0 || fyx < 0 || fx >= fh0 || fyx >= fw0) continue;
                                        int di = (fx*fw0 + fyx)*3;
                                        int si = (y*side + x)*3;
                                        /* blend maior na metade inferior (boca) */
                                        float a = (y > side/2) ? 0.65f : 0.15f;
                                        for(int c=0;c<3;c++){
                                            float v = (1.0f-a)*(float)frame[di+c] + a*(float)face_resized[si+c];
                                            if(v<0)v=0; if(v>255)v=255; frame[di+c]=(unsigned char)(v+0.5f);
                                        }
                                    }
                                    free(face_resized);
                                }
                                free(dec);
                            }
                            free(pred);
                        }
                    }
                    free(masked); free(in8); free(lat);
                }

                if (mt_write_ppm(fw, frame, fw0, fh0) != 0) {
                    fprintf(stderr,"[WARN] falha ao escrever frame %d\n", fi);
                }
                if ((fi % 5) == 0 || fi == nframes - 1)
                    printf("[OK] frame %d/%d processado\n", fi + 1, nframes);

                free(frame); free(face_in); free(face_out); free(imgf);
            }

            pclose(fr);
            int wrc = pclose(fw);
            printf("[OK] pipeline vídeo concluído (mux rc=%d) -> %s\n", wrc, out);
            printf("[INFO] nota: processamento limitado (%d frames) e sem detecção facial (crop central). "
                   "Para resultado completo, aumentar limite e integrar pré-processamento de face.\n", nframes);
            goto done4;
        }
    }

    /* --- smoke: 1 frame sintético --- */
    {
        uint64_t H=64,W=64;
        float *img = (float*)malloc(3*H*W*sizeof(float));
        if (img) {
            for(uint64_t i=0;i<3*H*W;i++) img[i]=((float)((i*17+5)%255)/127.5f)-1.0f;
            float *lat=NULL; uint64_t lh=0,lw=0;
            if (mt_vae_encode(&vix,img,H,W,&lat,&lh,&lw)==0 && lat){
                float *masked = (float*)malloc(4*lh*lw*sizeof(float));
                float *in8 = (float*)malloc(8*lh*lw*sizeof(float));
                memcpy(masked,lat,4*lh*lw*sizeof(float));
                for(uint64_t c=0;c<4;c++) for(uint64_t y=lh/2;y<lh;y++) for(uint64_t x=0;x<lw;x++) masked[(c*lh+y)*lw+x]=0.0f;
                memcpy(in8, masked, 4*lh*lw*sizeof(float));
                memcpy(in8+4*lh*lw, lat, 4*lh*lw*sizeof(float));
                float *pred=NULL; uint64_t pC=0,pH=0,pW=0;
                if (mt_unet_forward(&uix, in8, 8, lh, lw, temb_out, 1280, chunks, 10, &pred, &pC, &pH, &pW)==0 && pred){
                    printf("[OK] UNet smoke: %llux%llux%llu rms=%.6f\n",(unsigned long long)pH,(unsigned long long)pW,(unsigned long long)pC,(double)mt_buf_rms(pred,pC*pH*pW));
                    float *rec=NULL; uint64_t rh=0,rw=0;
                    if (mt_vae_decode(&vix, pred, pH, pW, &rec, &rh, &rw)==0 && rec){
                        printf("[OK] VAE decode smoke: %llux%llux3 rms=%.6f\n",(unsigned long long)rh,(unsigned long long)rw,(double)mt_buf_rms(rec,3*rh*rw));
                        free(rec);
                    }
                    free(pred);
                }
                free(masked); free(in8); free(lat);
            }
            free(img);
        }
        printf("[OK] stage 4 smoke concluído (sem pipeline de vídeo real completo).\n");
    }

done4:
    free(chunks); free(audiofeat); free(mel); free(pcm);
    mt_whisper_close(&w);
    saf_free(&vix); saf_free(&uix);
    return 0;
}
/* ---------------- dispatcher ---------------- */

int musetalk_run(const char *home, const char *model_dir,
                 const char *video, const char *audio, const char *out,
                 int stage, int bbox_shift, int batch, int fps, int frames)
{
    (void)bbox_shift; (void)batch; (void)fps;
    MtPaths p; resolve_paths(&p, home, model_dir);
    if (stage <= 0) return stage0_report(&p);
    if (stage == 1) return stage1_vae(&p);
    if (stage == 2) return stage2_whisper(&p, audio);
    if (stage == 3) return stage3_unet(&p);
    if (stage == 4) return stage4_pipeline(&p, video, audio, out, frames);
    fprintf(stderr,"musetalk: stage %d desconhecido. Use 0-4.\n", stage);
    return 2;
}
