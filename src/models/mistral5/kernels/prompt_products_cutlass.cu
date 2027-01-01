// src/models/mistral5/kernels/prompt_products_cutlass.cu - see prompt_products.hpp.
#include "prompt_products.hpp"

#include "kernels/cuda/cutlass_project.cuh"
#include "launch.cuh"

#include <cuda_bf16.h>

namespace qwada::models::mistral5 {
namespace {
using namespace cutlass::gemm;
using B16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int N = 128, TK = 32, kThreads = 128;

// A block's M rows by N columns, a warp's WM by 64 of them. kTwoSums: the even and the odd panels of TK inputs are summed apart.
template <int M_, int WM_, bool kTwoSums_>
struct Tile {
    static constexpr int M = M_, WM = WM_, WN = 64;
    static constexpr bool kTwoSums = kTwoSums_;
    using Mma = typename device::Gemm<B16, Row, B16, Col, float, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                      GemmShape<M, N, TK>, GemmShape<WM, WN, TK>, GemmShape<16, 8, 16>,
                                      cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                                      threadblock::GemmIdentityThreadblockSwizzle<1>, 3>::GemmKernel::Mma;
    using Sums = typename Mma::FragmentC;
    static constexpr size_t kShared = sizeof(typename Mma::SharedStorage);
    static_assert((M / WM) * (N / WN) * 32 == kThreads && kShared <= 48 * 1024);
};
using OneSum = Tile<128, 64, false>;
using TwoSums = Tile<64, 32, true>;
constexpr int kLeastRows = 1024;   // fewer leave most of the card without a tile

// The block's tile of the grid (columns, rows). The blocks go through the output by bands of row tiles, a column tile after the
// other, so that those which run together share their operands: a whole matrix for each row tile would not stay in the cache.
struct At {
    int col, row;
};
__device__ __forceinline__ At tile_at() {
    constexpr int kBand = 16;
    const int cols = gridDim.x, i = blockIdx.y * cols + blockIdx.x, band = i / (kBand * cols) * kBand, in = i - band * cols;
    const int rows = min(kBand, (int) gridDim.y - band);
    return {in / rows, band + in % rows};
}

template <class T>
__device__ __forceinline__ void product(char* buf, At at, const uint16_t* x, const uint16_t* w, int rows, int cols, int k,
                                        typename T::Sums& acc) {
    using Mma = typename T::Mma;
    const int tid = threadIdx.x;
    typename Mma::IteratorA::Params pa{Row(k)};
    typename Mma::IteratorB::Params pb{Col(k)};
    typename Mma::IteratorA a(pa, reinterpret_cast<B16*>(const_cast<uint16_t*>(x)), {rows, k}, tid, {at.row * T::M, 0});
    typename Mma::IteratorB b(pb, reinterpret_cast<B16*>(const_cast<uint16_t*>(w)), {k, cols}, tid, {0, at.col * N});
    prefill::detail::project<Mma, T::kTwoSums>(buf, tid, tid >> 5, tid & 31, k, a, b, acc);
}

// body(row, column, v0, v1) for the lane's column pairs, both counted in the block's tile.
template <class T, class Body>
__device__ __forceinline__ void pairs(const typename T::Sums& acc, const Body& body) {
    constexpr int WM = T::WM, WN = T::WN, kGroups = T::M / WM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < WN / 8; ++j)
#pragma unroll
        for (int m = 0; m < WM / 16; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = (j * (WM / 16) + m) * 4 + h * 2;
                body(warp % kGroups * WM + m * 16 + (lane >> 2) + h * 8, warp / kGroups * WN + j * 8 + (lane & 3) * 2, acc[i], acc[i + 1]);
            }
}

template <class T>
__global__ void __launch_bounds__(kThreads, 2) relu2_product_kernel(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int cols,
                                                                    int k, float cap) {
    extern __shared__ __align__(16) char buf[];
    const At at = tile_at();
    typename T::Sums acc;
    product<T>(buf, at, x, w, rows, cols, k, acc);
    const auto f = [&](float v) {
        v = fmaxf(cap * tanhf(v / cap), 0.0f);
        return v * v;
    };
    pairs<T>(acc, [&](int r, int c, float v0, float v1) {
        r += at.row * T::M, c += at.col * N;
        if (r < rows && c < cols)
            *reinterpret_cast<__nv_bfloat162*>(y + (size_t) r * cols + c) = __floats2bfloat162_rn(f(v0), f(v1));
    });
}

// The convolution, SiLU and norm of a row's vector of kGdpK channels by a warp, 4 channels a lane (lane + 32 i).
constexpr int M = OneSum::M, kTaps = 4, kKeep = kTaps - 1, kPer = kGdpK / 32;
static_assert(N == kGdpK);

struct GdpIn {
    const uint16_t *x, *w;
    const float4* taps;   // [cols]
    float *out;           // [rows][cols]; the first kKeep rows of every tile but raw until gdp_edges
    float *tails;         // [tiles + 1][kKeep][cols]: the last raw rows of each tile, then of the call
    float* gate;          // [rows][width - cols]
    int rows, cols, width, k;
    int normed;           // the columns before it are vectors with an L2 norm of one
};

struct Taps {
    float4 w[kPer];
    float x[kTaps][kPer];   // the channels' last inputs, oldest first
};

__device__ __forceinline__ void filter(const Taps& t, bool normed, float (&y)[kPer]) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        float s = 0.f;
        s += t.w[i].x * t.x[0][i];
        s += t.w[i].y * t.x[1][i];
        s += t.w[i].z * t.x[2][i];
        s += t.w[i].w * t.x[3][i];
        y[i] = s / (1.0f + expf(-s));
    }
    if (!normed) return;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) ss += y[i] * y[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
    for (int i = 0; i < kPer; ++i) y[i] = y[i] * inv;
}

__device__ __forceinline__ void next_row(Taps& t) {
#pragma unroll
    for (int j = 0; j < kKeep; ++j)
#pragma unroll
        for (int i = 0; i < kPer; ++i) t.x[j][i] = t.x[j + 1][i];
}

__global__ void __launch_bounds__(kThreads, 2) gdp_in_kernel(const GdpIn a) {
    extern __shared__ __align__(16) char buf[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const At own = tile_at();
    const int r0 = own.row * M, c0 = own.col * N;
    OneSum::Sums acc;
    product<OneSum>(buf, own, a.x, a.w, a.rows, a.width, a.k, acc);
    if (c0 >= a.cols) {
        pairs<OneSum>(acc, [&](int r, int c, float v0, float v1) {
            if (r0 + r < a.rows)
                *reinterpret_cast<float2*>(a.gate + (size_t) (r0 + r) * (a.width - a.cols) + c0 - a.cols + c) = make_float2(v0, v1);
        });
        return;
    }
    // The operands' memory takes the raw product by halves of the tile's rows, the last kKeep of the half before in front; the
    // columns are swapped within a warp's 32 so that the product's 8 rows a store spread over the banks.
    constexpr int kHalf = OneSum::WM, kWarpRows = kHalf / (kThreads / 32);
    static_assert((kHalf + kKeep) * N * sizeof(float) <= OneSum::kShared);
    float (*const raw)[N] = reinterpret_cast<float (*)[N]>(buf);
    const auto at = [&](int r, int c) -> float& { return raw[r][c ^ ((r & 3) * 8)]; };
    Taps t;
#pragma unroll
    for (int i = 0; i < kPer; ++i) t.w[i] = a.taps[c0 + lane + 32 * i];
#pragma unroll 1
    for (int half = 0; half < M / kHalf; ++half) {
        __syncthreads();
        if (half) {
            if (warp < kKeep)
#pragma unroll
                for (int i = 0; i < kPer; ++i) at(warp, lane + 32 * i) = at(kHalf + warp, lane + 32 * i);
            __syncthreads();
        }
        if (warp % (M / kHalf) == half)
            pairs<OneSum>(acc, [&](int r, int c, float v0, float v1) { *reinterpret_cast<float2*>(&at(r - half * kHalf + kKeep, c)) = make_float2(v0, v1); });
        __syncthreads();
        const int first = warp * kWarpRows;
#pragma unroll
        for (int j = 0; j < kKeep; ++j)
#pragma unroll
            for (int i = 0; i < kPer; ++i) t.x[j][i] = at(first + j, lane + 32 * i);
#pragma unroll 4
        for (int n = 0; n < kWarpRows; ++n) {
            const int in = half * kHalf + first + n, r = r0 + in;
#pragma unroll
            for (int i = 0; i < kPer; ++i) t.x[kKeep][i] = at(kKeep + first + n, lane + 32 * i);
            if (r < a.rows) {
                float y[kPer];
                filter(t, c0 < a.normed, y);
#pragma unroll
                for (int i = 0; i < kPer; ++i) {
                    const int c = c0 + lane + 32 * i;
                    const float x = t.x[kKeep][i];
                    a.out[(size_t) r * a.cols + c] = in < kKeep ? x : y[i];
                    if (in >= M - kKeep) a.tails[(size_t) (own.row * kKeep + in - (M - kKeep)) * a.cols + c] = x;
                    if (r >= a.rows - kKeep) a.tails[(size_t) (gridDim.y * kKeep + r - (a.rows - kKeep)) * a.cols + c] = x;
                }
            }
            next_row(t);
        }
    }
}

// A tile's first kKeep rows, a warp a tile and vector: their inputs before the tile from the tile before, the first tile's from
// the state, which then moves on.
constexpr int kEdgeWarps = 4;
__global__ void gdp_edges_kernel(const GdpIn a, float* state) {
    const int lane = threadIdx.x & 31, tile = blockIdx.y * kEdgeWarps + (threadIdx.x >> 5), c0 = blockIdx.x * N;
    const int tiles = (a.rows + M - 1) / M;
    if (tile >= tiles) return;
    Taps t;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = c0 + lane + 32 * i;
        t.w[i] = a.taps[c];
#pragma unroll
        for (int j = 0; j < kKeep; ++j) {
            float* const own = state + (size_t) j * a.cols + c;
            t.x[j][i] = tile ? a.tails[(size_t) ((tile - 1) * kKeep + j) * a.cols + c] : *own;
            if (!tile) *own = a.tails[(size_t) (tiles * kKeep + j) * a.cols + c];
        }
    }
#pragma unroll 1
    for (int r = tile * M; r < min(tile * M + kKeep, a.rows); ++r) {
        float* const row = a.out + (size_t) r * a.cols + c0 + lane;
#pragma unroll
        for (int i = 0; i < kPer; ++i) t.x[kKeep][i] = row[32 * i];
        float y[kPer];
        filter(t, c0 < a.normed, y);
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[32 * i] = y[i];
        next_row(t);
    }
}

unsigned tiles_of(int rows, int m) { return (unsigned) ((rows + m - 1) / m); }
}  // namespace

// The library adds this path's products up in two sums for narrow outputs and for few rows, in one for the others. The kernels
// keep to its order, and take the two sums, whose error is the smaller one, where it changes from one row count to the next.
bool relu2_product(const uint16_t* w, int cols, int k, const uint16_t* x, int rows, float cap, uint16_t* y, void* stream) {
    constexpr int kOneSumRows = 9985, kNarrow = 4096;
    if (rows < kLeastRows || cols % N || k % (2 * TK)) return false;
    const auto run = [&]<class T>(T) {
        launch(relu2_product_kernel<T>, dim3((unsigned) (cols / N), tiles_of(rows, T::M)), dim3(kThreads), T::kShared, (cudaStream_t) stream,
               x, w, y, rows, cols, k, cap);
    };
    if (cols <= kNarrow || rows < kOneSumRows) run(TwoSums{});
    else run(OneSum{});
    check("relu2_product");
    return true;
}

size_t gdp_tail_floats(int rows, const GdpShape& s) { return (size_t) (tiles_of(rows, M) + 1) * kKeep * s.conv_cols(); }

bool gdp_in_product(const uint16_t* w, int k, const uint16_t* x, int rows, const GdpShape& s, const float* conv_w, float* state,
                    float* tails, float* out, float* gate, void* stream) {
    constexpr int kOneSumRows = 6913;
    const int cols = s.conv_cols(), width = cols + s.out_cols();
    if (rows < kOneSumRows || s.conv != kTaps || cols % N || width % N || k % TK) return false;
    const GdpIn a{x, w, reinterpret_cast<const float4*>(conv_w), out, tails, gate, rows, cols, width, k, s.q_cols() + s.k_cols()};
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned tiles = tiles_of(rows, M);
    launch(gdp_in_kernel, dim3((unsigned) (width / N), tiles), dim3(kThreads), OneSum::kShared, st, a);
    launch(gdp_edges_kernel, dim3((unsigned) (cols / N), (tiles + kEdgeWarps - 1) / kEdgeWarps), dim3(kEdgeWarps * 32), 0, st, a, state);
    check("gdp_in_product");
    return true;
}

}  // namespace qwada::models::mistral5
