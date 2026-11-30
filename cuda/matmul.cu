// C = A x B, N x N row-major floats, four ways:
//   naive   one thread per element; every operand comes from global memory
//   tiled   32 x 32 tiles of A and B in shared memory: 1/32 of the global loads
//   tuned   tiled, and each thread keeps a 4 x 4 block of C in registers: 1/4 of the shared loads
//   cuBLAS  NVIDIA's library, the target (build with -DWITH_CUBLAS -lcublas)
// Each result is checked against the CPU for N <= 512, and against tiled above that.   matmul [N]
#include "common.h"
#ifdef WITH_CUBLAS
#include <cublas_v2.h>
#endif

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < N; ++k) acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
}

constexpr int TILE = 32;

__global__ void matmul_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < N; t += TILE) {
        As[ty][tx] = (row < N && t + tx < N) ? A[row * N + t + tx] : 0.f;  // past the edge: zeros
        Bs[ty][tx] = (t + ty < N && col < N) ? B[(t + ty) * N + col] : 0.f;
        __syncthreads();  // the tiles are complete
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();  // everyone has read them: they may be overwritten
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

// A block of 16 x 16 threads computes a 64 x 64 tile of C, 4 x 4 elements per thread. Per step it loads
// 64 x 16 of A and 16 x 64 of B. A thread then does 16 multiply-adds per 8 shared loads (tiled: 1 per 2).
constexpr int P = 16, R = 4, M = P * R;

__global__ void matmul_tuned(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    __shared__ float As[M][P];
    __shared__ float Bs[P][M];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * M + ty * R, col = blockIdx.x * M + tx * R;
    float acc[R][R] = {};
    for (int t = 0; t < N; t += P) {
        for (int i = 0; i < R; ++i) {
            As[ty * R + i][tx] = (row + i < N && t + tx < N) ? A[(row + i) * N + t + tx] : 0.f;
            Bs[ty][tx * R + i] = (t + ty < N && col + i < N) ? B[(t + ty) * N + col + i] : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < P; ++k) {
            float a[R], b[R];
            for (int i = 0; i < R; ++i) {
                a[i] = As[ty * R + i][k];
                b[i] = Bs[k][tx * R + i];
            }
            for (int i = 0; i < R; ++i)
                for (int j = 0; j < R; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < R; ++j)
            if (row + i < N && col + j < N) C[(row + i) * N + col + j] = acc[i][j];
}

int main(int argc, char** argv) {
    const int N = arg_int(argc, argv, 1, 2048);
    std::vector<float> a = random_floats((size_t)N * N, 1), b = random_floats((size_t)N * N, 2), want;
    if (N <= 512) {
        want.assign((size_t)N * N, 0.f);
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < N; ++j) want[i * N + j] += a[i * N + k] * b[k * N + j];
    }
    DeviceArray<float> A(a), B(b), C((size_t)N * N);
    int bad = 0;
    auto run = [&](const char* name, auto launch, int reps) {
        CUDA_CHECK(cudaMemset(C.p, 0xff, C.n * sizeof(float)));  // NaNs: an element nobody writes is an error
        double ms = gpu_ms(launch, reps);
        std::vector<float> c = C.host();
        if (want.empty()) want = c;
        bool ok = true;
        for (size_t i = 0; i < c.size(); ++i) ok = ok && std::fabs(c[i] - want[i]) < 1e-5f * N;  // NaN fails too
        bad += report(name, ok);
        std::printf("  %9.3f ms  %7.1f GFLOP/s\n", ms, 2.0 * N * N * N / ms / 1e6);
    };
    auto up = [&](int t) { return dim3((N + t - 1) / t, (N + t - 1) / t); };
    run("tiled", [&] { LAUNCH(matmul_tiled, up(TILE), dim3(TILE, TILE), 0)(A.p, B.p, C.p, N); }, 5);
    run("tuned", [&] { LAUNCH(matmul_tuned, up(M), dim3(P, P), 0)(A.p, B.p, C.p, N); }, 5);
    run("naive", [&] { LAUNCH(matmul_naive, up(16), dim3(16, 16), 0)(A.p, B.p, C.p, N); }, 1);
#ifdef WITH_CUBLAS
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return 2;
    const float one = 1.f, zero = 0.f;
    // cuBLAS is column-major: row-major A x B is column-major B x A.
    run("cuBLAS", [&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B.p, N, A.p, N, &zero, C.p, N); }, 5);
    cublasDestroy(h);
#endif
    return bad;
}
