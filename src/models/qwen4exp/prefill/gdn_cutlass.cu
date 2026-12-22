#include "gdn_cutlass.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>

namespace qwada::prefill::detail {
namespace {

constexpr int M = 128, N = 64, WM = 64, WN = 32;
constexpr int threads = (M / WM) * (N / WN) * 32;

using namespace cutlass::gemm;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Product = device::Gemm<Half, Row, Half, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
                             cutlass::arch::Sm80, GemmShape<M, N, 32>, GemmShape<WM, WN, 32>, GemmShape<16, 8, 16>,
                             cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                             threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
using Mma = Product::GemmKernel::Mma;
constexpr size_t tile_bytes = M * N * sizeof(float);
constexpr size_t shared_bytes = sizeof(Mma::SharedStorage) > tile_bytes ? sizeof(Mma::SharedStorage) : tile_bytes;
static_assert(shared_bytes <= 48 * 1024);

__device__ __forceinline__ float convolve(float a, float b, float c, float x, float4 w) {
    const float s = a * w.x + b * w.y + c * w.z + x * w.w;
    return s / (1.0f + __expf(-s));
}

// Permute pairs of channels to spread the warp's fragment stores across banks.
__device__ __forceinline__ int pair_index(int row, int pair) {
    return row * (N / 2) + (pair ^ ((row & 3) * 4));
}

template<int K, int C>
__global__ void project_conv(const Half* input, const Half* weights, const float4* conv, float* h, float* tails, int rows) {
    static_assert(K % 32 == 0 && C % N == 0 && C % threads == 0);
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid % 32;
    const int start = blockIdx.x * M, base = blockIdx.y * N;
    extern __shared__ __align__(16) char buf[];
    Mma::IteratorA::Params pa{Row(K)};
    Mma::IteratorB::Params pb{Col(K)};
    Mma::IteratorA a(pa, const_cast<Half*>(input), {rows, K}, tid, {start, 0});
    Mma::IteratorB b(pb, const_cast<Half*>(weights), {K, C}, tid, {0, base});
    Mma mma(*reinterpret_cast<Mma::SharedStorage*>(buf), tid, warp, lane);
    Mma::FragmentC acc;
    static_assert(Mma::FragmentC::kElements == WM * WN / 32);
    acc.clear();
    mma(K / 32, acc, a, b, acc);
    __syncthreads();

    // Reuse the operand buffers for the FP32 accumulators. Each 16x8 instruction gives
    // a lane two channel pairs eight rows apart, with the row iteration varying fastest.
    auto* tile = reinterpret_cast<float2*>(buf);
#pragma unroll
    for (int n = 0; n < WN / 8; ++n) {
#pragma unroll
        for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int row = warp % (M / WM) * WM + m * 16 + lane / 4 + k * 8;
                const int pair = warp / (M / WM) * WN / 2 + n * 4 + lane % 4;
                const int idx = (n * (WM / 16) + m) * 4 + 2 * k;
                tile[pair_index(row, pair)] = make_float2(acc[idx], acc[idx + 1]);
            }
        }
    }
    __syncthreads();

    constexpr int count = M * (N / 2) / threads;
    const int first = tid / (N / 2) * count, pair = tid % (N / 2);
    const int c = base + pair * 2;
    const float4 w0 = conv[c], w1 = conv[c + 1];
    auto get = [&](int r) { return tile[pair_index(r, pair)]; };
    // The first three rows stay unfiltered until the preceding tile has published its tail.
    float2 p0 = get((first + M - 3) % M), p1 = get((first + M - 2) % M), p2 = get((first + M - 1) % M);
#pragma unroll 8
    for (int j = 0; j < count; ++j) {
        const int r = first + j, i = start + r;
        const float2 v = get(r);
        const float2 out = make_float2(convolve(p0.x, p1.x, p2.x, v.x, w0), convolve(p0.y, p1.y, p2.y, v.y, w1));
        if (i < rows) {
            if (r >= M - 3) *reinterpret_cast<float2*>(tails + (blockIdx.x * 3 + r - (M - 3)) * C + c) = v;
            if (i >= rows - 3) *reinterpret_cast<float2*>(tails + (gridDim.x * 3 + i - (rows - 3)) * C + c) = v;
            *reinterpret_cast<float2*>(h + i * C + c) = r < 3 ? v : out;
        }
        p0 = p1;
        p1 = p2;
        p2 = v;
    }
}

// Only the first tile reads and updates history. Other tiles read the preceding tile's raw rows.
template<int C>
__global__ void finish_edges(float* history, const float* tails, float* h, const float4* weights, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, tile = blockIdx.y, pos = tile * M;
    const float4 w = weights[c];
    float a, b, e;
    if (tile) {
        const float* tail = tails + (tile - 1) * 3 * C + c;
        a = tail[0];
        b = tail[C];
        e = tail[2 * C];
    } else {
        a = history[c * 3];
        b = history[c * 3 + 1];
        e = history[c * 3 + 2];
        const float* last = tails + gridDim.y * 3 * C + c;
        history[c * 3] = last[0];
        history[c * 3 + 1] = last[C];
        history[c * 3 + 2] = last[2 * C];
    }
#pragma unroll
    for (int j = 0; j < 3 && pos + j < rows; ++j) {
        const float x = h[(pos + j) * C + c];
        h[(pos + j) * C + c] = convolve(a, b, e, x, w);
        a = b;
        b = e;
        e = x;
    }
}

template<int K, int C>
bool launch_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                 float* scratch, float* h, int rows, void* stream) {
    if (rows < 3) return false;
    const int tiles = (rows + M - 1) / M;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* conv = reinterpret_cast<const float4*>(conv_w);
    project_conv<K, C><<<dim3(tiles, C / N), threads, shared_bytes, s>>>(reinterpret_cast<const Half*>(input),
        reinterpret_cast<const Half*>(weights), conv, h, scratch, rows);
    if (cudaGetLastError() != cudaSuccess) return false;
    finish_edges<C><<<dim3(C / threads, tiles), threads, 0, s>>>(history, scratch, h, conv, rows);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, void* stream) {
    using namespace models::qwen4exp;
    const auto launch = shape_is_flash() ? launch_conv<kFlash.embd, kFlash.conv()> : launch_conv<kA3b.embd, kA3b.conv()>;
    return launch(input, weights, history, conv_w, scratch, h, rows, stream);
}

bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream) {
    constexpr int64_t batch = 1024;
    const auto& shape = models::qwen4exp::active_shape();
    static_assert(batch % 16 == 0);
    for (int64_t t = 0; t < rows;) {
        const int n = int(rows - t < 2 * batch ? rows - t : batch);
        float* block = h + t * shape.value() / 2;
        if (!gdn_cutlass_conv(input + t * shape.embd, weights, history, conv_w, qkv, block, n, stream)) return false;
        // The recurrence can overwrite the tails and pack its output over consumed convolution rows.
        gdn_recurrence(state, block, gate + t * shape.gdn_v, beta + t * shape.gdn_v, z + t * shape.value(),
                       gamma, eps, qkv, y, reinterpret_cast<uint16_t*>(block), n, stream);
        t += n;
    }
    return true;
}

}  // namespace qwada::prefill::detail
