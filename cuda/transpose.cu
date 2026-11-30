// Transpose of an N x N matrix: naive, and through a shared-memory tile whose rows are padded by one
// element, so reading a column touches 32 different banks instead of one.   transpose [N]
#include "common.h"

__global__ void transpose_naive(const float* in, float* out, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < N && y < N) out[x * N + y] = in[y * N + x];  // writes are N apart: not coalesced
}

__global__ void transpose_tiled(const float* in, float* out, int N) {
    __shared__ float tile[32][33];
    int tx = threadIdx.x, ty = threadIdx.y, x0 = blockIdx.x * 32, y0 = blockIdx.y * 32;
    if (x0 + tx < N && y0 + ty < N) tile[ty][tx] = in[(y0 + ty) * N + x0 + tx];
    __syncthreads();
    if (x0 + ty < N && y0 + tx < N) out[(x0 + ty) * N + y0 + tx] = tile[tx][ty];  // coalesced writes
}

int main(int argc, char** argv) {
    const int N = arg_int(argc, argv, 1, 4096);
    std::vector<float> a = random_floats((size_t)N * N, 4);
    DeviceArray<float> in(a), out((size_t)N * N);
    dim3 block(32, 32), grid((N + 31) / 32, (N + 31) / 32);
    int bad = 0;
    auto run = [&](const char* name, auto launch) {
        out.zero();
        double ms = gpu_ms(launch);
        std::vector<float> o = out.host();
        bool ok = true;
        for (int y = 0; y < N && ok; ++y)
            for (int x = 0; x < N; ++x) ok = ok && o[(size_t)x * N + y] == a[(size_t)y * N + x];
        bad += report(name, ok);
        std::printf("  %.3f ms, %.1f GB/s\n", ms, 8.0 * N * N / ms / 1e6);
    };
    run("naive", [&] { LAUNCH(transpose_naive, grid, block, 0)(in.p, out.p, N); });
    run("tiled", [&] { LAUNCH(transpose_tiled, grid, block, 0)(in.p, out.p, N); });
    double ms = gpu_ms([&] { CUDA_CHECK(cudaMemcpy(out.p, in.p, in.n * 4, cudaMemcpyDeviceToDevice)); });
    std::printf("device-to-device copy, the upper limit: %.1f GB/s\n", 8.0 * N * N / ms / 1e6);
    return bad;
}
