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
                             threadblock::GemmIdentityThreadblockSwizzle<1>, 4>;
using Mma = Product::GemmKernel::Mma;
constexpr size_t tile_bytes = M * N * sizeof(float);
constexpr size_t shared_bytes = sizeof(Mma::SharedStorage) > tile_bytes ? sizeof(Mma::SharedStorage) : tile_bytes;
static_assert(shared_bytes <= 48 * 1024);

// Two MMA instructions consume one 32-element panel. Rotate the two register
// fragments after each panel so the next update always targets the first one.
template<class Op>
struct TwoSumMma : Op {
    using Panel = typename Op::FragmentC;
    using FragmentC = cutlass::Array<float, 2 * Panel::kElements>;
    int step = 0;

    __device__ void operator()(FragmentC& dst, const typename Op::TransformedFragmentA& a,
                               const typename Op::TransformedFragmentB& b, const FragmentC& src) {
        auto* sums = reinterpret_cast<Panel*>(&dst);
        Op::operator()(sums[0], a, b, reinterpret_cast<const Panel*>(&src)[0]);
        if (step++ & 1) {
            const Panel tmp = sums[0];
            sums[0] = sums[1];
            sums[1] = tmp;
        }
    }
};

template<class Base>
struct TwoSumPolicy : Base::Policy {
    using Operator = TwoSumMma<typename Base::Policy::Operator>;
};
template<class Base>
using SplitMma = threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
    typename Base::SmemIteratorA, Base::kCacheOpA, typename Base::IteratorB, typename Base::SmemIteratorB,
    Base::kCacheOpB, float, Row, TwoSumPolicy<Base>, Base::kStages>;
static_assert(sizeof(SplitMma<Mma>::SharedStorage) <= shared_bytes);

// Keep even and odd panels in fixed registers when CUTLASS exposes its pipeline state.
template<class Base>
struct PairedMma : Base {
    using Base::Base;

    __device__ void run(int steps, typename Base::FragmentC& even, typename Base::IteratorA a,
                        typename Base::IteratorB b) {
        static_assert(Base::kWarpGemmIterations == 2 && !Base::Detail::kStagedAccumulation);
        typename Base::PublicPipeState pipe;
        typename Base::FragmentC odd;
        odd.clear();
        this->prologue(a, b, steps);
        this->gmem_wait();

        // Prime the first warp operands. Each iteration preloads the next panel.
        this->warp_tile_iterator_A_.set_kgroup_index(0);
        this->warp_tile_iterator_A_.load(pipe.warp_loaded_frag_A_[0]);
        ++this->warp_tile_iterator_A_;
        this->warp_tile_iterator_B_.set_kgroup_index(0);
        this->warp_tile_iterator_B_.load(pipe.warp_loaded_frag_B_[0]);
        ++this->warp_tile_iterator_B_;
        typename Base::Operator op;
        op.transform(pipe.warp_transformed_frag_A_[0], pipe.warp_transformed_frag_B_[0],
                     pipe.warp_loaded_frag_A_[0], pipe.warp_loaded_frag_B_[0]);

        while (steps > 1 - Base::kStages) {
            this->mac_loop_iter(pipe, even, a, b, steps);
            this->mac_loop_iter(pipe, odd, a, b, steps);
        }
        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<0>();
#pragma unroll
        for (int i = 0; i < Base::FragmentC::kElements; ++i) even[i] += odd[i];
    }
};

template<class Base, bool TwoSums>
__device__ __forceinline__ void project(char* buf, int tid, int warp, int lane, int k,
                                        typename Base::IteratorA a, typename Base::IteratorB b,
                                        typename Base::FragmentC& acc) {
    acc.clear();
    if constexpr (!TwoSums) {
        Base mma(*reinterpret_cast<typename Base::SharedStorage*>(buf), tid, warp, lane);
        mma(k / 32, acc, a, b, acc);
    } else if constexpr (requires { typename Base::PublicPipeState; }) {
        PairedMma<Base> mma(*reinterpret_cast<typename Base::SharedStorage*>(buf), tid, warp, lane);
        mma.run(k / 32, acc, a, b);
    } else {
        using Split = SplitMma<Base>;
        Split mma(*reinterpret_cast<typename Split::SharedStorage*>(buf), tid, warp, lane);
        typename Split::FragmentC sums;
        sums.clear();
        mma(k / 32, sums, a, b, sums);
        constexpr int count = Base::FragmentC::kElements;
        static_assert(Split::FragmentC::kElements == 2 * count);
#pragma unroll
        for (int i = 0; i < count; ++i) acc[i] = sums[i] + sums[i + count];
    }
}

__device__ __forceinline__ float convolve(float a, float b, float c, float x, float4 w) {
    const float s = a * w.x + b * w.y + c * w.z + x * w.w;
    return s / (1.0f + __expf(-s));
}

// Permute pairs of channels to spread the warp's fragment stores across banks.
__device__ __forceinline__ int pair_index(int row, int pair) {
    return row * (N / 2) + (pair ^ ((row & 3) * 4));
}

template<int K, int C, bool TwoSums>
__global__ void project_conv(const Half* input, const Half* weights, const float4* conv, float* h, float* tails, int rows) {
    static_assert(K % 32 == 0 && C % N == 0 && C % threads == 0);
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid % 32;
    const int start = blockIdx.x * M, base = blockIdx.y * N;
    extern __shared__ __align__(16) char buf[];
    Mma::IteratorA::Params pa{Row(K)};
    Mma::IteratorB::Params pb{Col(K)};
    Mma::IteratorA a(pa, const_cast<Half*>(input), {rows, K}, tid, {start, 0});
    Mma::IteratorB b(pb, const_cast<Half*>(weights), {K, C}, tid, {0, base});
    Mma::FragmentC acc;
    static_assert(K % 64 == 0 && Mma::FragmentC::kElements == WM * WN / 32);
    project<Mma, TwoSums>(buf, tid, warp, lane, K, a, b, acc);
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

template<int K, int C, bool TwoSums>
bool launch_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                 float* scratch, float* h, int rows, void* stream) {
    if (rows < 3) return false;
    const int tiles = (rows + M - 1) / M;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* conv = reinterpret_cast<const float4*>(conv_w);
    project_conv<K, C, TwoSums><<<dim3(tiles, C / N), threads, shared_bytes, s>>>(reinterpret_cast<const Half*>(input),
        reinterpret_cast<const Half*>(weights), conv, h, scratch, rows);
    if (cudaGetLastError() != cudaSuccess) return false;
    finish_edges<C><<<dim3(C / threads, tiles), threads, 0, s>>>(history, scratch, h, conv, rows);
    return cudaGetLastError() == cudaSuccess;
}

constexpr int gate_rows = 64, head = 128, gate_warp_rows = 32;
constexpr int gate_row_groups = gate_rows / gate_warp_rows;
constexpr int gate_warps = gate_row_groups * (head / WN);
using GateMma = device::Gemm<Half, Row, Half, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, GemmShape<gate_rows, head, 32>, GemmShape<gate_warp_rows, WN, 32>, GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    threadblock::GemmIdentityThreadblockSwizzle<1>, 3>::GemmKernel::Mma;
constexpr size_t gate_shared_bytes = sizeof(GateMma::SharedStorage);
static_assert(gate_rows * head * sizeof(float) <= gate_shared_bytes && gate_shared_bytes <= 48 * 1024);
static_assert(GateMma::FragmentC::kElements == gate_warp_rows * WN / 32);
static_assert(sizeof(SplitMma<GateMma>::SharedStorage) <= gate_shared_bytes);

// One warp owns a head. Reproduce the four independent XOR trees before adding their sums in order.
__device__ __forceinline__ ushort4 normalize_head(float4 v, float4 z, float4 g, float eps) {
    float a = v.x * v.x, b = v.y * v.y, c = v.z * v.z, d = v.w * v.w;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, offset);
        b += __shfl_xor_sync(0xffffffffu, b, offset);
        c += __shfl_xor_sync(0xffffffffu, c, offset);
        d += __shfl_xor_sync(0xffffffffu, d, offset);
    }
    const float sp = (a + c) + (b + d);
    const float ss = __shfl_sync(0xffffffffu, sp, 0) + __shfl_sync(0xffffffffu, sp, 8)
                   + __shfl_sync(0xffffffffu, sp, 16) + __shfl_sync(0xffffffffu, sp, 24);
    const float scale = rsqrtf(ss / head + eps);
    auto gated = [=](float x, float weight, float gate) {
        const float sig = 1.0f / (1.0f + __expf(-gate));
        return __half_as_ushort(__float2half_rn(x * scale * weight * sig));
    };
    return make_ushort4(gated(v.x, g.x, z.x), gated(v.y, g.y, z.y), gated(v.z, g.z, z.z), gated(v.w, g.w, z.w));
}

template<bool TwoSums>
__global__ void project_gate(const Half* input, const Half* weights, const float4* y, const float4* gamma,
                             float eps, ushort4* output, int rows, int k, int width) {
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid % 32;
    const int start = blockIdx.y * gate_rows, base = blockIdx.x * head;
    extern __shared__ __align__(16) char buf[];
    GateMma::IteratorA::Params pa{Row(k)};
    GateMma::IteratorB::Params pb{Col(k)};
    GateMma::IteratorA a(pa, const_cast<Half*>(input), {rows, k}, tid, {start, 0});
    GateMma::IteratorB b(pb, const_cast<Half*>(weights), {k, width}, tid, {0, base});
    GateMma::FragmentC acc;
    static_assert(models::qwen4exp::kA3b.embd % 64 == 0 && models::qwen4exp::kFlash.embd % 64 == 0);
    project<GateMma, TwoSums>(buf, tid, warp, lane, k, a, b, acc);
    __syncthreads();

    // Exchange channel stripes for whole heads through the operand buffers.
    auto* tile = reinterpret_cast<float2*>(buf);
#pragma unroll
    for (int n = 0; n < WN / 8; ++n) {
#pragma unroll
        for (int m = 0; m < gate_warp_rows / 16; ++m) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = warp % gate_row_groups * gate_warp_rows + m * 16 + lane / 4 + i * 8;
                const int pair = warp / gate_row_groups * (WN / 2) + n * 4 + lane % 4;
                const int p = (n * (gate_warp_rows / 16) + m) * 4 + 2 * i;
                tile[row * (head / 2) + (pair ^ ((row & 3) * 4))] = make_float2(acc[p], acc[p + 1]);
            }
        }
    }
    __syncthreads();
#pragma unroll 4
    for (int r = warp; r < gate_rows; r += gate_warps) {
        if (start + r >= rows) continue;
        const int at = ((start + r) * width + base) / 4 + lane;
        const float4 z = reinterpret_cast<float4*>(buf)[r * (head / 4) + (lane ^ ((r & 3) * 2))];
        output[at] = normalize_head(y[at], z, gamma[lane], eps);
    }
}

}  // namespace

bool gdn_cutlass_gate(const uint16_t* input, const uint16_t* weights, const float* y, const float* gamma,
                      float eps, uint16_t* output, int rows, bool two_sums, void* stream) {
    const auto& shape = models::qwen4exp::active_shape();
    const dim3 grid(shape.gdn_v, (rows + gate_rows - 1) / gate_rows);
    const auto kernel = two_sums ? project_gate<true> : project_gate<false>;
    kernel<<<grid, gate_warps * 32, gate_shared_bytes, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Half*>(input), reinterpret_cast<const Half*>(weights),
        reinterpret_cast<const float4*>(y), reinterpret_cast<const float4*>(gamma), eps,
        reinterpret_cast<ushort4*>(output), rows, shape.embd, shape.value());
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, bool two_sums, void* stream) {
    using namespace models::qwen4exp;
    const auto launch = shape_is_flash()
        ? (two_sums ? launch_conv<kFlash.embd, kFlash.conv(), true> : launch_conv<kFlash.embd, kFlash.conv(), false>)
        : (two_sums ? launch_conv<kA3b.embd, kA3b.conv(), true> : launch_conv<kA3b.embd, kA3b.conv(), false>);
    return launch(input, weights, history, conv_w, scratch, h, rows, stream);
}

bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z,
                      const uint16_t* gate_weights, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream) {
    constexpr int64_t batch = 1024;
    const auto& shape = models::qwen4exp::active_shape();
    const bool two_sums = gdn_two_sums(rows);
    const bool gate_two_sums = gate_weights && gdn_gate_two_sums(rows);
    static_assert(batch % 16 == 0);
    for (int64_t t = 0; t < rows;) {
        const int n = int(rows - t < 2 * batch ? rows - t : batch);
        float* block = h + t * shape.value() / 2;
        if (!gdn_cutlass_conv(input + t * shape.embd, weights, history, conv_w, qkv, block, n, two_sums, stream)) return false;
        // The recurrence can overwrite the tails and pack its output over consumed convolution rows.
        auto* output = reinterpret_cast<uint16_t*>(block);
        gdn_recurrence(state, block, gate + t * shape.gdn_v, beta + t * shape.gdn_v,
                       gate_weights ? nullptr : z + t * shape.value(), gamma, eps, qkv, y,
                       gate_weights ? nullptr : output, n, stream);
        if (gate_weights && !gdn_cutlass_gate(input + t * shape.embd, gate_weights, y, gamma, eps, output, n,
                                             gate_two_sums, stream))
            return false;
        t += n;
    }
    return true;
}

}  // namespace qwada::prefill::detail
