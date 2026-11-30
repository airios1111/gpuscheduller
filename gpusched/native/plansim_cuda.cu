// CUDA backend: one GPU thread simulates one candidate plan. Compile with -fmad=false, so the GPU's
// doubles match the CPU's exactly. Every candidate has its own scratch in global memory.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#include "plansim.h"

using plansim::Problem;

#ifdef _WIN32
#define PS_API extern "C" __declspec(dllexport)
#else
#define PS_API extern "C" __attribute__((visibility("default")))
#endif

#define CK(x)                                                                                            \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "plansim: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            return 2;                                                                                    \
        }                                                                                                \
    } while (0)

__global__ void run_candidates(Problem p, int n, const int32_t* shapes, const int32_t* order,
                               const int32_t* placement, const int32_t* blocking, char* mem, int64_t stride,
                               double* start, double* end, double* score, int* failed) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    plansim::Sim sim(p, mem + c * stride, start + (int64_t)c * p.n_jobs, end + (int64_t)c * p.n_jobs);
    const int32_t* sh = shapes + (int64_t)c * p.n_workloads;
    if (sim.simulate(sh, order + (int64_t)c * p.n_order, placement[c], blocking[c])) atomicExch(failed, 1);
    score[c] = sim.score(sh);
}

namespace {
struct Device {  // frees everything it allocated, on every return path
    std::vector<void*> held;
    ~Device() {
        for (void* x : held) cudaFree(x);
    }
    template <class T>
    cudaError_t alloc(T** out, int64_t count) {
        void* x = nullptr;
        cudaError_t e = cudaMalloc(&x, std::max<int64_t>(1, count) * sizeof(T));
        if (e == cudaSuccess) {
            held.push_back(x);
            *out = static_cast<T*>(x);
        }
        return e;
    }
    template <class T>
    cudaError_t upload(const T** field, int64_t count) {  // replace a host pointer by a device copy
        T* d = nullptr;
        cudaError_t e = alloc(&d, count);
        if (e == cudaSuccess && count > 0) e = cudaMemcpy(d, *field, count * sizeof(T), cudaMemcpyHostToDevice);
        *field = d;
        return e;
    }
};
}  // namespace

PS_API int ps_abi() { return 2; }

PS_API int ps_run(const Problem* host, int n, const int32_t* shapes, const int32_t* order, const int32_t* placement,
                  const int32_t* blocking, double* start, double* end,
                  double* score, int /*threads*/) {
    Device dev;
    Problem p = *host;
    const int N = p.n_nodes, W = p.n_workloads, S = p.n_shapes, B = p.n_bursts;
    for (const int32_t** f : {&p.node_gpus, &p.node_dom, &p.node_rack, &p.node_pool}) CK(dev.upload(f, N));
    for (const int32_t** f : {&p.w_shape, &p.w_slot, &p.w_dep}) CK(dev.upload(f, W + 1));
    for (const int32_t** f : {&p.s_gpp, &p.s_pods, &p.s_replicas, &p.s_pool}) CK(dev.upload(f, S));
    for (const int32_t** f : {&p.s_pin, &p.s_burst}) CK(dev.upload(f, S + 1));
    CK(dev.upload(&p.w_submit, W));
    CK(dev.upload(&p.s_hours, S));
    CK(dev.upload(&p.b_start, B));
    CK(dev.upload(&p.b_hours, B));
    CK(dev.upload(&p.b_extra, B));
    CK(dev.upload(&p.pins, p.n_pins));
    CK(dev.upload(&p.deps, p.n_deps));
    CK(dev.upload(&p.slot_pod, p.n_jobs));
    CK(dev.upload(&p.fixed, p.n_fixed));
    CK(dev.upload(&p.down, p.n_down));
    CK(dev.upload(&p.w_service, W));
    CK(dev.upload(&p.w_priority, W));
    CK(dev.upload(&p.w_deadline, W));
    CK(dev.upload(&p.s_spend, S));

    const int64_t stride = plansim::scratch_bytes(p), O = p.n_order;
    const int64_t per = stride + 16ll * p.n_jobs + 4ll * (W + O + 4);
    size_t avail = 0, total = 0;
    CK(cudaMemGetInfo(&avail, &total));
    const int chunk = (int)std::max<int64_t>(1, std::min<int64_t>(n, (int64_t)(avail * 0.7) / per));  // what fits
    int32_t *dsh, *dor, *dpl, *dbl;
    double *dst, *den, *dsc;
    char* mem;
    int* failed;
    CK(dev.alloc(&dsh, (int64_t)chunk * W));
    CK(dev.alloc(&dor, chunk * O));
    CK(dev.alloc(&dpl, chunk));
    CK(dev.alloc(&dbl, chunk));
    CK(dev.alloc(&dst, (int64_t)chunk * p.n_jobs));
    CK(dev.alloc(&den, (int64_t)chunk * p.n_jobs));
    CK(dev.alloc(&dsc, chunk));
    CK(dev.alloc(&mem, chunk * stride));
    CK(dev.alloc(&failed, 1));
    CK(cudaMemset(failed, 0, sizeof(int)));
    for (int at = 0; at < n; at += chunk) {
        const int m = std::min(chunk, n - at), block = 64;
        CK(cudaMemcpy(dsh, shapes + (int64_t)at * W, 4ll * m * W, cudaMemcpyHostToDevice));
        if (O) CK(cudaMemcpy(dor, order + at * O, 4ll * m * O, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpl, placement + at, 4ll * m, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbl, blocking + at, 4ll * m, cudaMemcpyHostToDevice));
        run_candidates<<<(m + block - 1) / block, block>>>(p, m, dsh, dor, dpl, dbl, mem, stride, dst, den, dsc, failed);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(start + (int64_t)at * p.n_jobs, dst, 8ll * m * p.n_jobs, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(end + (int64_t)at * p.n_jobs, den, 8ll * m * p.n_jobs, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(score + at, dsc, 8ll * m, cudaMemcpyDeviceToHost));
    }
    int bad = 0;
    CK(cudaMemcpy(&bad, failed, sizeof(int), cudaMemcpyDeviceToHost));
    return bad;
}
