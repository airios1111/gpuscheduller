// Histogram of bytes: an atomic per element on global memory, then one histogram per block in shared
// memory, merged at the end (one global atomic per bin and block).   histogram [n]
#include "common.h"

__global__ void hist_global(const unsigned char* in, unsigned* bins, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) atomicAdd(&bins[in[i]], 1u);
}

__global__ void hist_shared(const unsigned char* in, unsigned* bins, int n) {
    __shared__ unsigned local[256];
    for (int b = threadIdx.x; b < 256; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) atomicAdd(&local[in[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x)
        if (local[b]) atomicAdd(&bins[b], local[b]);
}

int main(int argc, char** argv) {
    const int n = arg_int(argc, argv, 1, 1 << 26);
    std::vector<unsigned char> x(n);
    std::vector<unsigned> want(256, 0);
    unsigned s = 7;
    for (auto& v : x) {
        s = s * 1664525u + 1013904223u;
        v = (unsigned char)((s >> 24) & (s >> 16));  // uneven, as real data is
        ++want[v];
    }
    DeviceArray<unsigned char> in(x);
    DeviceArray<unsigned> bins(256);
    int bad = 0;
    auto run = [&](const char* name, auto launch) {
        double ms = gpu_ms(launch, 3);
        bins.zero();
        launch();
        CUDA_SYNC();
        bad += report(name, bins.host() == want);
        std::printf("  %.3f ms, %.2f GB/s\n", ms, n / ms / 1e6);
    };
    run("global atomics", [&] { LAUNCH(hist_global, dim3(64), dim3(256), 0)(in.p, bins.p, n); });
    run("shared-memory bins", [&] { LAUNCH(hist_shared, dim3(64), dim3(256), 0)(in.p, bins.p, n); });
    return bad;
}
