/* Backend GPU do motor (Ming e futuros) via libtorch cu124.
   Compilar com g++ e -D_GLIBCXX_USE_CXX11_ABI=0 (ABI das wheels do torch). */
#include <torch/torch.h>
#include "gpu.h"
#include <cstdio>
#include <cstring>

static bool g_ok = false;
static bool g_tried = false;

extern "C" int gpu_init(void){
    if (g_tried) return g_ok ? 0 : 1;
    g_tried = true;
    try {
        if (torch::cuda::device_count() < 1) { std::printf("GPU: sem device CUDA\n"); return 1; }
        torch::NoGradGuard no_grad;
        auto t = torch::empty({1}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
        t.fill_(1.0f);
        g_ok = t.item<float>() == 1.0f;
        std::printf("GPU: libtorch %s cuda ok (%d devices)\n", TORCH_VERSION, (int)torch::cuda::device_count());
    } catch (const std::exception &e) {
        std::printf("GPU: init falhou: %s\n", e.what());
        g_ok = false;
    }
    return g_ok ? 0 : 1;
}
extern "C" int gpu_ok(void){ return g_ok ? 1 : 0; }
extern "C" void gpu_shutdown(void){ g_ok = false; g_tried = false; }

extern "C" int gpu_matmul(float *out, const float *x, int ntok, int cols,
                          const uint16_t *w, int rows){
    if (!g_ok) return 1;
    try {
        torch::NoGradGuard no_grad;
        auto opt = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
        auto xt = torch::from_blob((void*)x, {ntok, cols}, torch::dtype(torch::kFloat32)).to(opt);
        auto ww = torch::from_blob((void*)w, {rows, cols}, torch::dtype(torch::kBFloat16)).to(opt);
        auto r = torch::matmul(xt, ww.t());   /* [ntok][rows] bf16 */
        auto rf = r.to(torch::kCPU).to(torch::kFloat32);
        std::memcpy(out, rf.data_ptr<float>(), (size_t)ntok * rows * sizeof(float));
        return 0;
    } catch (const std::exception &e) {
        std::printf("GPU: matmul falhou: %s\n", e.what());
        return 1;
    }
}

extern "C" int gpu_conv2d(float *out, const float *x, int H, int W, int inC, int outC,
                           const uint16_t *w, const uint16_t *bias, int kh, int kw, int pad){
    if (!g_ok) return 1;
    try {
        torch::NoGradGuard no_grad;
        auto opt = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
        auto xt = torch::from_blob((void*)x, {H, W, inC}, torch::dtype(torch::kFloat32)).to(opt);
        xt = xt.permute({2, 0, 1}).unsqueeze(0);
        auto ww = torch::from_blob((void*)w, {outC, inC, kh, kw}, torch::dtype(torch::kBFloat16)).to(opt);
        torch::Tensor b;
        if (bias) b = torch::from_blob((void*)bias, {outC}, torch::dtype(torch::kBFloat16)).to(opt);
        auto y = torch::conv2d(xt, ww, b, 1, pad);
        auto yn = y.squeeze(0).permute({1, 2, 0});
        auto yf = yn.to(torch::kCPU).to(torch::kFloat32);
        std::memcpy(out, yf.data_ptr<float>(), (size_t)H * W * outC * sizeof(float));
        return 0;
    } catch (const std::exception &e) {
        std::printf("GPU: conv falhou: %s\n", e.what());
        return 1;
    }
}
