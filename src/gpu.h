#ifndef GPU_H
#define GPU_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Backend GPU via libtorch cu124 (GTX 1070 sm_61). Inicialização lazy. */
int  gpu_init(void);          /* 0 = ok (CUDA disponível) */
int  gpu_ok(void);
void gpu_shutdown(void);
/* matmul: out[ntok][rows] = x[ntok][cols] · W[rows][cols]^T  (bf16) */
int  gpu_matmul(float *out, const float *x, int ntok, int cols,
                const uint16_t *w, int rows);
/* conv2d NHWC genérico (kh=kw=1 ou 3, pad=0/1, stride=1): out[H][W][outC] */
int  gpu_conv2d(float *out, const float *x, int H, int W, int inC, int outC,
                const uint16_t *w, const uint16_t *bias, int kh, int kw, int pad);
#ifdef __cplusplus
}
#endif
#endif
