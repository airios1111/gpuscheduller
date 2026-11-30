// Vector add: allocate, copy in, launch, copy out. Two launch styles: one element per thread, and a
// grid-stride loop that covers any size with a fixed grid.      vadd [elements]
#include "common.h"

__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];  // the grid is rounded up: guard the overhang
}

__global__ void vadd_stride(const float* a, const float* b, float* c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) c[i] = a[i] + b[i];
}

int main(int argc, char** argv) {
    const int n = arg_int(argc, argv, 1, 1 << 24), threads = 256;
    std::vector<float> a = random_floats(n, 1), b = random_floats(n, 2);
    DeviceArray<float> da(a), db(b), dc(n);
    auto check = [&] {
        std::vector<float> c = dc.host();
        for (int i = 0; i < n; ++i)
            if (c[i] != a[i] + b[i]) return false;
        return true;
    };
    int bad = 0;
    double ms = gpu_ms([&] { LAUNCH(vadd, dim3((n + threads - 1) / threads), dim3(threads), 0)(da.p, db.p, dc.p, n); });
    bad += report("vadd", check());
    std::printf("  %.3f ms, %.1f GB/s\n", ms, 12.0 * n / ms / 1e6);
    dc.zero();
    ms = gpu_ms([&] { LAUNCH(vadd_stride, dim3(64), dim3(threads), 0)(da.p, db.p, dc.p, n); });
    bad += report("vadd_stride", check());
    std::printf("  %.3f ms, %.1f GB/s\n", ms, 12.0 * n / ms / 1e6);
    LAUNCH(vadd, dim3(1), dim3(2048), 0)(da.p, db.p, dc.p, n);  // a block has at most 1024 threads
    bad += report("a 2048-thread block is refused", cudaGetLastError() == cudaErrorInvalidConfiguration);
    return bad;
}
