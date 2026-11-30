// Sum of n floats: a grid-stride loop per thread, shuffles inside each warp, shared memory across the
// warps of a block, then one atomic per block. An atomic per element, for comparison.   reduce [n]
#include "common.h"

__inline__ __device__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;  // lane 0 holds the warp's total (a shuffle past lane 31 returns the lane's own value,
               // which only changes lanes whose result is not used)
}

// The block size must be a multiple of 32.
__global__ void reduce_tree(const float* in, float* out, int n) {
    __shared__ float totals[32];  // at most 1024 threads = 32 warps
    float v = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) v += in[i];
    v = warp_sum(v);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) totals[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = warp_sum(lane < (int)blockDim.x / 32 ? totals[lane] : 0.f);
        if (lane == 0) atomicAdd(out, v);
    }
}

__global__ void reduce_atomic(const float* in, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) atomicAdd(out, in[i]);
}

int main(int argc, char** argv) {
    const int n = arg_int(argc, argv, 1, 1 << 24);
    std::vector<float> x = random_floats(n, 3);
    double want = 0, size = 0;
    for (float f : x) { want += f; size += std::fabs(f); }
    DeviceArray<float> in(x), out(1);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int bad = 0;
    auto run = [&](const char* name, auto launch) {
        double ms = gpu_ms(launch, 3);
        out.zero();
        launch();
        CUDA_SYNC();
        double got = out.host()[0];
        bad += report(name, std::fabs(got - want) <= 1e-5 * size + 1e-6);  // float addition is not associative
        std::printf("  %.3f ms, %.1f GB/s\n", ms, 4.0 * n / ms / 1e6);
    };
    run("tree", [&] { LAUNCH(reduce_tree, dim3(2 * prop.multiProcessorCount), dim3(256), 0)(in.p, out.p, n); });
    run("tree, 32-thread blocks", [&] { LAUNCH(reduce_tree, dim3(3), dim3(32), 0)(in.p, out.p, n); });
    run("atomic per element", [&] { LAUNCH(reduce_atomic, dim3(2 * prop.multiProcessorCount), dim3(256), 0)(in.p, out.p, n); });
    return bad;
}
