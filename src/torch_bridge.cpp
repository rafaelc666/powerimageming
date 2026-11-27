#include <torch/torch.h>
#include <cstdio>

extern "C" void torch_bridge_test(void) {
    auto t = torch::randn({2,3}, torch::kCUDA);
    printf("torch CUDA tensor ok: %s\n", t.device().str().c_str());
}
