#include <cuda_runtime.h>
#include <stdio.h>

extern "C" void cuda_conv2d_init(void) {
    int n; cudaGetDeviceCount(&n);
    printf("CUDA devices: %d\n", n);
}
