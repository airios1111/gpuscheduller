// Shared by every program in this folder: error checks, GPU timing, test data.
//
// LAUNCH(kernel, grid, block, stream)(args...) is kernel<<<grid, block, 0, stream>>>(args...). It is a
// macro only so the same source also builds with a C++ compiler against emu/ (see emu/cuda_runtime.h).
#pragma once
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef CUDA_EMU
#define LAUNCH(kernel, grid, block, stream) emu::launcher(kernel, grid, block)
#else
#define LAUNCH(kernel, grid, block, stream) kernel<<<grid, block, 0, stream>>>
#endif

#define CUDA_CHECK(x)                                                                                    \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                                \
        }                                                                                                \
    } while (0)

// Launch errors (bad block size) show at once; faults inside the kernel show at the synchronize.
#define CUDA_SYNC()                           \
    do {                                      \
        CUDA_CHECK(cudaGetLastError());       \
        CUDA_CHECK(cudaDeviceSynchronize());  \
    } while (0)

template <class T>
struct DeviceArray {  // device memory, freed at the end of the scope
    T* p = nullptr;
    size_t n;
    explicit DeviceArray(size_t count) : n(count) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    explicit DeviceArray(const std::vector<T>& v) : DeviceArray(v.size()) {
        CUDA_CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceArray() { cudaFree(p); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    std::vector<T> host() const {
        std::vector<T> v(n);
        CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    void zero() { CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T))); }
};

// Average GPU milliseconds of one launch, measured with CUDA events after a warm-up launch.
template <class F>
double gpu_ms(F launch, int reps = 5) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    launch();
    CUDA_SYNC();
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

inline std::vector<float> random_floats(size_t n, unsigned seed) {
    std::vector<float> v(n);
    unsigned x = seed * 2654435761u + 1;
    for (float& f : v) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        f = (float)(x & 0xffff) / 65536.f - 0.5f;
    }
    return v;
}

inline int arg_int(int argc, char** argv, int k, int def) { return argc > k ? std::atoi(argv[k]) : def; }

// Prints "PASS name" or "FAIL name"; main returns the number of failures.
inline int report(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 0 : 1;
}
