// Overlap copies with compute: the array is processed in chunks, each on its own stream, so chunk i+1
// uploads while chunk i computes. Only pinned host memory allows it. The last chunk may be shorter.
//   streams [n] [streams]
#include "common.h"

__global__ void scale(float* x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        for (int k = 0; k < 64; ++k) x[i] = x[i] * 1.5f + 1.f - x[i] * 0.5f;  // some work: x + 1, 64 times
}

int main(int argc, char** argv) {
    const int n = arg_int(argc, argv, 1, 1 << 26), S = arg_int(argc, argv, 2, 4);
    if (n < 1 || S < 1 || S > 64) return 2;
    float *h, *d;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h), n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), n * sizeof(float)));
    std::vector<cudaStream_t> st(S);
    for (auto& s : st) CUDA_CHECK(cudaStreamCreate(&s));
    int bad = 0;
    auto run = [&](const char* name, int parts) {
        for (int i = 0; i < n; ++i) h[i] = (float)(i % 1000);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        const int chunk = (n + parts - 1) / parts;
        for (int c = 0; c * (long long)chunk < n; ++c) {
            const int at = c * chunk, m = n - at < chunk ? n - at : chunk;
            CUDA_CHECK(cudaMemcpyAsync(d + at, h + at, m * sizeof(float), cudaMemcpyHostToDevice, st[c % S]));
            LAUNCH(scale, dim3(m < 65536 ? (m + 255) / 256 : 256), dim3(256), st[c % S])(d + at, m);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(h + at, d + at, m * sizeof(float), cudaMemcpyDeviceToHost, st[c % S]));
        }
        for (auto& s : st) CUDA_CHECK(cudaStreamSynchronize(s));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        bool ok = true;
        for (int i = 0; i < n; ++i) ok = ok && std::fabs(h[i] - (i % 1000 + 64)) < 0.5f;
        bad += report(name, ok);
        std::printf("  %.2f ms end to end\n", ms);
    };
    run("one stream, one chunk", 1);
    run("streams", S);
    run("streams, twice as many chunks", 2 * S);
    for (auto& s : st) cudaStreamDestroy(s);
    cudaFree(d);
    cudaFreeHost(h);
    return bad;
}
