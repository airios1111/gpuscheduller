// A tiny CUDA emulator: enough of the runtime to *run* the kernels of this folder on a CPU, so their
// logic is tested where there is no GPU (CI, laptops). Use:  g++ -x c++ -DCUDA_EMU -Icuda/emu file.cu
//
// Every CUDA thread of a block is a fiber (a separate stack on one OS thread). A fiber runs until it
// reaches a barrier (__syncthreads) or a shuffle; then the next one runs. Fibers are started and
// resumed in a shuffled order that differs per block, and in every other block one warp runs as far
// ahead of the others as the barriers allow, so code that forgets a barrier reads wrong data.
// Blocks run one after another, in order.
// It says nothing about speed, and does not catch races that the shuffled order happens not to expose.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <ucontext.h>
#endif

#define __global__
#define __device__
#define __host__
#define __inline__ inline
#define __restrict__ __restrict
#define __shared__ static  // blocks run one at a time, so one copy is enough; it keeps the last block's data

struct dim3 {
    int x, y, z;
    dim3(int x_ = 1, int y_ = 1, int z_ = 1) : x(x_), y(y_), z(z_) {}
};
inline dim3 blockIdx, blockDim, gridDim, threadIdx;

namespace emu {
enum class State { ready, block_barrier, warp_barrier, done };

struct Fiber {
    State state = State::ready;
    dim3 idx;
    int linear = 0;
    bool started = false;
#ifdef _WIN32
    void* handle = nullptr;
#else
    ucontext_t ctx;
    std::unique_ptr<char[]> stack;
#endif
};

struct Machine {
    std::vector<Fiber> fibers;
    std::function<void()> body;
    Fiber* cur = nullptr;
    int64_t warp_value[1024];
    bool invalid_launch = false;
#ifdef _WIN32
    void* main = nullptr;
#else
    ucontext_t main;
#endif
};
inline Machine m;

inline void to_main() {
#ifdef _WIN32
    SwitchToFiber(m.main);
#else
    swapcontext(&m.cur->ctx, &m.main);
#endif
}

inline void wait(State s) {
    m.cur->state = s;
    to_main();
}

inline void fiber_main() {
    for (;;) {  // a fiber is reused for the next block
        m.body();
        m.cur->state = State::done;
        to_main();
    }
}
#ifdef _WIN32
inline void __stdcall fiber_entry(void*) { fiber_main(); }
#endif

inline void resume(Fiber& f) {
    m.cur = &f;
    threadIdx = f.idx;
    f.state = State::ready;
#ifdef _WIN32
    if (!f.handle) f.handle = CreateFiberEx(32768, 131072, 0, fiber_entry, nullptr);
    SwitchToFiber(f.handle);
#else
    if (!f.started) {
        const size_t size = 131072;
        f.stack.reset(new char[size]);
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.get();
        f.ctx.uc_stack.ss_size = size;
        f.ctx.uc_link = nullptr;
        makecontext(&f.ctx, fiber_main, 0);
        f.started = true;
    }
    swapcontext(&m.main, &f.ctx);
#endif
}

[[noreturn]] inline void die(const char* why) {
    std::fprintf(stderr, "emulator: %s\n", why);
    std::exit(3);
}

inline bool warp_ready(int w, int n) {
    for (int i = w * 32; i < n && i < w * 32 + 32; ++i)
        if (m.fibers[i].state == State::ready) return true;
    return false;
}

inline bool release_warp(int w, int n) {  // all threads of the warp wait at a shuffle: go on
    for (int i = w * 32; i < n && i < w * 32 + 32; ++i)
        if (m.fibers[i].state != State::warp_barrier) return false;
    for (int i = w * 32; i < n && i < w * 32 + 32; ++i) m.fibers[i].state = State::ready;
    return true;
}

inline void run_block(unsigned& rng, bool warp_first) {
    int n = blockDim.x * blockDim.y * blockDim.z;
    for (int i = 0; i < n; ++i) m.fibers[i].state = State::ready;
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    int lead = -1;
    for (;;) {
        for (int i = n - 1; i > 0; --i) {
            rng = rng * 1664525u + 1013904223u;
            std::swap(order[i], order[(rng >> 8) % (i + 1)]);
        }
        bool ran = false;
        int warp = -1;  // the only warp that may run now (-1: all of them)
        if (warp_first) {
            if (lead < 0 || !warp_ready(lead, n)) {
                lead = -1;
                for (int i : order)
                    if (m.fibers[i].state == State::ready) { lead = i / 32; break; }
            }
            warp = lead;
        }
        for (int i : order)
            if (m.fibers[i].state == State::ready && (warp < 0 || i / 32 == warp)) {
                resume(m.fibers[i]);
                ran = true;
            }
        if (warp >= 0) release_warp(warp, n);
        if (ran) continue;
        int done = 0, at_block = 0;
        for (int i = 0; i < n; ++i) {
            done += m.fibers[i].state == State::done;
            at_block += m.fibers[i].state == State::block_barrier;
        }
        if (done == n) return;
        bool freed = false;
        for (int w = 0; w < n; w += 32) {  // a warp whose threads all wait at a shuffle goes on
            if (release_warp(w / 32, n)) freed = true;
        }
        if (freed) continue;
        if (at_block != n) die("deadlock: some threads of a block wait at a barrier the others do not reach");
        for (int i = 0; i < n; ++i) m.fibers[i].state = State::ready;
    }
}

template <class... P>
struct Launcher {
    void (*kernel)(P...);
    dim3 grid, block;
    template <class... A>
    void operator()(A... args) const {
        long n = (long)block.x * block.y * block.z;
        if (n < 1 || n > 1024 || grid.x < 1 || grid.y < 1 || grid.z < 1) {
            m.invalid_launch = true;
            return;
        }
#ifdef _WIN32
        if (!m.main) m.main = ConvertThreadToFiber(nullptr);
#endif
        if (m.fibers.empty()) m.fibers.resize(1024);
        gridDim = grid;
        blockDim = block;
        auto call = kernel;
        m.body = [=] { call(args...); };
        for (int z = 0, i = 0; z < block.z; ++z)
            for (int y = 0; y < block.y; ++y)
                for (int x = 0; x < block.x; ++x, ++i) {
                    m.fibers[i].idx = dim3(x, y, z);
                    m.fibers[i].linear = i;
                }
        unsigned rng = 12345;
        for (int z = 0; z < grid.z; ++z)
            for (int y = 0; y < grid.y; ++y)
                for (int x = 0; x < grid.x; ++x) {
                    blockIdx = dim3(x, y, z);
                    run_block(rng, (x + y + z) % 2 == 1);
                }
    }
};

template <class... P>
Launcher<P...> launcher(void (*k)(P...), dim3 grid, dim3 block) {
    return {k, grid, block};
}

}  // namespace emu

// ---- device functions
inline void __syncthreads() { emu::wait(emu::State::block_barrier); }

template <class T>
T __shfl_down_sync(unsigned, T v, int delta) {
    static_assert(sizeof(T) <= 8, "shuffle of a 4 or 8 byte value");
    int me = emu::m.cur->linear, n = blockDim.x * blockDim.y * blockDim.z;
    std::memcpy(&emu::m.warp_value[me], &v, sizeof v);
    emu::wait(emu::State::warp_barrier);
    int src = me % 32 + delta < 32 && me + delta < n ? me + delta : me;  // out of range: own value
    T out;
    std::memcpy(&out, &emu::m.warp_value[src], sizeof out);
    emu::wait(emu::State::warp_barrier);  // nobody overwrites its value before all have read
    return out;
}

template <class T>
T atomicAdd(T* p, T v) {
    T old = *p;
    *p = old + v;
    return old;
}

// ---- host runtime
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2,
                   cudaErrorInvalidConfiguration = 9, cudaErrorInvalidDevice = 101 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
using cudaStream_t = int;
using cudaEvent_t = std::chrono::steady_clock::time_point*;
struct cudaDeviceProp {
    char name[64];
    int multiProcessorCount, major, minor;
    size_t totalGlobalMem;
};

inline const char* cudaGetErrorString(cudaError_t e) {
    return e == cudaSuccess ? "no error" : e == cudaErrorInvalidConfiguration ? "invalid configuration argument"
           : e == cudaErrorMemoryAllocation ? "out of memory" : "error";
}
inline cudaError_t cudaGetLastError() {
    bool bad = emu::m.invalid_launch;
    emu::m.invalid_launch = false;
    return bad ? cudaErrorInvalidConfiguration : cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::malloc(n ? n : 1);
    if (!*p) return cudaErrorMemoryAllocation;
    std::memset(*p, 0xA5, n);  // device memory starts uninitialised
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t) { return cudaMemcpy(d, s, n, k); }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = 1; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(*b - *a).count();
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { return d == 0 ? cudaSuccess : cudaErrorInvalidDevice; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::memset(p, 0, sizeof *p);
    std::strcpy(p->name, "CUDA emulator (CPU)");
    p->multiProcessorCount = 2;
    return cudaSuccess;
}
