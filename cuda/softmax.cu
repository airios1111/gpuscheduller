// Row-wise softmax: one block per row, a maximum and a sum by warp shuffles (as in reduce.cu).
// Subtracting the row maximum first keeps exp() from overflowing.   softmax [rows] [columns]
#include "common.h"

struct Max { __device__ float operator()(float a, float b) const { return a > b ? a : b; } };
struct Sum { __device__ float operator()(float a, float b) const { return a + b; } };

// Combine one value per thread into totals[0], visible to the whole block.
template <class Op>
__inline__ __device__ float block_reduce(float v, float* totals, float identity, Op op) {
    for (int off = 16; off > 0; off >>= 1) v = op(v, __shfl_down_sync(0xffffffffu, v, off));
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) totals[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)blockDim.x / 32 ? totals[lane] : identity;
        for (int off = 16; off > 0; off >>= 1) v = op(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    if (threadIdx.x == 0) totals[0] = v;  // warp 0's shuffles order this after its lanes' reads
    __syncthreads();
    float r = totals[0];
    __syncthreads();  // all threads have r: totals may be reused
    return r;
}

__global__ void softmax(const float* in, float* out, int cols) {
    __shared__ float totals[32];
    const float* row = in + (size_t)blockIdx.x * cols;
    float mx = -INFINITY, sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = row[c] > mx ? row[c] : mx;
    mx = block_reduce(mx, totals, -INFINITY, Max());
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += expf(row[c] - mx);
    sum = block_reduce(sum, totals, 0.f, Sum());
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[(size_t)blockIdx.x * cols + c] = expf(row[c] - mx) / sum;
}

int main(int argc, char** argv) {
    const int rows = arg_int(argc, argv, 1, 4096), cols = arg_int(argc, argv, 2, 4096);
    std::vector<float> a = random_floats((size_t)rows * cols, 5);
    for (float& f : a) f = f * 20.f + 200.f;  // exp(200) does not fit in a float
    DeviceArray<float> in(a), out((size_t)rows * cols);
    double ms = gpu_ms([&] { LAUNCH(softmax, dim3(rows), dim3(256), 0)(in.p, out.p, cols); });
    std::vector<float> o = out.host();
    bool ok = true;
    for (int r = 0; r < rows; ++r) {
        const float* x = &a[(size_t)r * cols];
        double mx = x[0], sum = 0;
        for (int c = 0; c < cols; ++c) mx = x[c] > mx ? x[c] : mx;
        for (int c = 0; c < cols; ++c) sum += std::exp(x[c] - mx);
        for (int c = 0; c < cols; ++c) ok = ok && std::fabs(o[(size_t)r * cols + c] - std::exp(x[c] - mx) / sum) < 1e-5;
    }
    int bad = report("softmax", ok);
    std::printf("  %.3f ms, %.1f GB/s\n", ms, 4.0 * rows * cols / ms / 1e6);
    return bad;
}
