#include "dflash2_kernels.hpp"

#include <cuda_bf16.h>
#include <math_constants.h>
#include <mma.h>

namespace qwada::core::dflash2 {
namespace {

using Bf16 = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

constexpr int kKeys = attention_tile_cells;
constexpr int kQueries = 16;
constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
template <bool Flash>
struct Groups {
    static constexpr int queries = Flash ? flash.queries : heads;
    static constexpr int keys = Flash ? flash.keys : kv_heads;
    static constexpr int per_key = queries / keys;
    static constexpr int rows = kQueries / per_key;
};

template <int D>
struct Tile {
    union {
        Bf16 q[kQueries][D + 16];
        Bf16 p[2][kQueries][kKeys];
    };
    Bf16 kv[kKeys][D + 16];
    float score[kQueries][kKeys];
};

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
    const unsigned shared = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(shared), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template <bool Full, bool Flash, int D>
__device__ const Bf16* kv_row(const Bf16* draft, const Bf16* prefix, int pos, int offset, int head) {
    const int cell = Full ? pos + offset : (pos + offset) & (W - 1);
    return offset < 0 ? prefix + (size_t) cell * Groups<Flash>::keys * D + head * D
                      : draft + offset * Groups<Flash>::keys * D + head * D;
}

template <bool Full, bool Flash, int D>
__device__ void stage_kv(Tile<D>& tile, const Bf16* draft, const Bf16* prefix, int pos, int start,
                         int last, int head) {
    constexpr int chunks = D * sizeof(Bf16) / sizeof(uint4);
    for (int i = threadIdx.x; i < kKeys * chunks; i += kThreads) {
        const int r = i / chunks, col = i % chunks, offset = start + r;
        const bool valid = offset <= last;
        const auto* row = valid ? kv_row<Full, Flash, D>(draft, prefix, pos, offset, head) : draft;
        copy16(tile.kv[r] + col * 8, row + col * 8, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int D, bool Full, bool Flash = false>
__global__ void attention_mma_tiles(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* context_k,
                                    const Bf16* context_v, const int64_t* position, int rows, float* partial,
                                    const BlockContext* blocks, int layer) {
    constexpr int stride = D + 8;
    const int pos = (int) position[blockIdx.z];
    const int prefix = Full ? pos : min(pos, D == dim ? W - 1 : W);
    const int start = (int) blockIdx.y * kKeys - prefix;
    const int last = rows - 1;
    if (start > last) return;
    int tiles = gridDim.y;
    if (blocks) {
        const auto& own = blocks[blockIdx.z];
        context_k = reinterpret_cast<const Bf16*>(own.k[layer]);
        context_v = reinterpret_cast<const Bf16*>(own.v[layer]);
        partial = own.partial;
        if (Full) tiles = own.tiles;
        const size_t before = (size_t) blockIdx.z * rows * D;
        q += before * Groups<Flash>::queries;
        k += before * Groups<Flash>::keys;
        v += before * Groups<Flash>::keys;
    }

    __shared__ __align__(32) Tile<D> tile;
    const int group = blockIdx.x, head = group % Groups<Flash>::keys, row0 = group / Groups<Flash>::keys * Groups<Flash>::rows;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    constexpr int chunks = D * sizeof(Bf16) / sizeof(uint4);
    for (int i = t; i < kQueries * chunks; i += kThreads) {
        const int r = i / chunks, col = i % chunks;
        const int row = row0 + r / Groups<Flash>::per_key, query_head = head * Groups<Flash>::per_key + r % Groups<Flash>::per_key;
        const bool valid = row < rows;
        const auto* from = valid ? q + (row * Groups<Flash>::queries + query_head) * D : q;
        copy16(tile.q[r] + col * 8, from + col * 8, valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    stage_kv<Full, Flash>(tile, k, context_k, pos, start, last, head);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf16, wmma::row_major>;
    using K = wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf16, wmma::col_major>;
    using V = wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf16, wmma::row_major>;
    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    Acc scores;
    wmma::fill_fragment(scores, 0.0f);
#pragma unroll
    for (int col = 0; col < D; col += 16) {
        A q_frag;
        K k_frag;
        wmma::load_matrix_sync(q_frag, tile.q[0] + col, D + 16);
        wmma::load_matrix_sync(k_frag, tile.kv[warp * 16] + col, D + 16);
        wmma::mma_sync(scores, q_frag, k_frag, scores);
    }
    wmma::store_matrix_sync(tile.score[0] + warp * 16, scores, kKeys, wmma::mem_row_major);
    __syncthreads();

    float* out = partial + ((size_t) group * tiles + blockIdx.y) * kQueries * stride;
    const int qr = t / 8, key_lane = lane % 8;
    const int row = row0 + qr / Groups<Flash>::per_key;
    const int left = Full ? -prefix : max(-prefix, row - W + (D == dim ? 1 : 0));
    const int right = D == dim && !Flash ? min(row, last) : last;
    constexpr float scale = D == dim ? 0.08838834765f : 0.0625f;
    float logits[kKeys / 8];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < kKeys / 8; ++j) {
        const int key = key_lane + j * 8, offset = start + key;
        const bool visible = row < rows && offset >= left && offset <= right;
        logits[j] = visible ? tile.score[qr][key] * scale : -CUDART_INF_F;
        maximum = fmaxf(maximum, logits[j]);
    }
    for (int d = 4; d > 0; d >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d, 8));

    float sum = 0;
#pragma unroll
    for (int j = 0; j < kKeys / 8; ++j) {
        const int key = key_lane + j * 8;
        const float p = maximum == -CUDART_INF_F ? 0.0f : expf(logits[j] - maximum);
        sum += p;
        const Bf16 hi = __float2bfloat16_rn(p);
        tile.p[0][qr][key] = hi;
        tile.p[1][qr][key] = __float2bfloat16_rn(p - (float) hi);
    }
    for (int d = 4; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 8);
    if (key_lane == 0) {
        out[qr * stride + D] = maximum;
        out[qr * stride + D + 1] = sum;
    }
    stage_kv<Full, Flash>(tile, v, context_v, pos, start, last, head);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

#pragma unroll
    for (int c = 0; c < D; c += kWarps * 16) {
        const int col = c + warp * 16;
        Acc result;
        wmma::fill_fragment(result, 0.0f);
#pragma unroll
        for (int j = 0; j < kKeys; j += 16) {
            V val;
            A prob;
            wmma::load_matrix_sync(val, tile.kv[j] + col, D + 16);
            wmma::load_matrix_sync(prob, tile.p[0][0] + j, kKeys);
            wmma::mma_sync(result, prob, val, result);
            // Preserve the softmax residual through the BF16 tensor-core product.
            wmma::load_matrix_sync(prob, tile.p[1][0] + j, kKeys);
            wmma::mma_sync(result, prob, val, result);
        }
        wmma::store_matrix_sync(out + col, result, stride, wmma::mem_row_major);
    }
}

template <int D, bool Full, bool Flash = false>
__global__ void attention_mma_join(const float* partial, Bf16* out, int tiles, int rows, const int64_t* position,
                                   const BlockContext* blocks) {
    constexpr int stride = D + 8, tile_stride = kQueries * stride;
    const int col = threadIdx.x, lane = col % 32, warp = col / 32;
    const int item = blockIdx.x, row = item / Groups<Flash>::queries, head = item % Groups<Flash>::queries;
    const int group = row / Groups<Flash>::rows * Groups<Flash>::keys + head / Groups<Flash>::per_key;
    const int query = (row % Groups<Flash>::rows) * Groups<Flash>::per_key + head % Groups<Flash>::per_key;
    const int pos = (int) position[blockIdx.y];
    if (blocks) {
        partial = blocks[blockIdx.y].partial;
        if (Full) tiles = blocks[blockIdx.y].tiles;
        out += (size_t) blockIdx.y * gridDim.x * D;
    }
    const int prefix = Full ? pos : min(pos, D == dim ? W - 1 : W);
    const int splits = (prefix + (D == dim && !Flash ? row + 1 : rows) + kKeys - 1) / kKeys;
    const float* first = partial + (size_t) group * tiles * tile_stride + query * stride;
    __shared__ float reduction[D / 32];
    __shared__ float maximum, denominator;
    extern __shared__ float weights[];
    float m = -CUDART_INF_F;
    for (int i = col; i < splits; i += D) m = fmaxf(m, first[i * tile_stride + D]);
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!lane) reduction[warp] = m;
    __syncthreads();
    if (!col) {
        for (int i = 1; i < D / 32; ++i) m = fmaxf(m, reduction[i]);
        maximum = m;
    }
    __syncthreads();

    float sum = 0;
    for (int i = col; i < splits; i += D) {
        const float w = expf(first[i * tile_stride + D] - maximum);
        sum += w * first[i * tile_stride + D + 1];
        weights[i] = w;
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (!lane) reduction[warp] = sum;
    __syncthreads();
    if (!col) {
        for (int i = 1; i < D / 32; ++i) sum += reduction[i];
        denominator = sum;
    }
    __syncthreads();
    float val = 0;
    for (int i = 0; i < splits; ++i) val = fmaf(weights[i], first[i * tile_stride + col], val);
    out[item * D + col] = __float2bfloat16_rn(val / denominator);
}

template <int D, bool Full, bool Flash = false>
void launch(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* ck, const Bf16* cv, int rows,
            const int64_t* pos, int tiles, float* partial, Bf16* out, cudaStream_t s, const BlockContext* blocks, int layer,
            int n) {
    const int groups = Groups<Flash>::keys * ((rows + Groups<Flash>::rows - 1) / Groups<Flash>::rows);
    attention_mma_tiles<D, Full, Flash><<<dim3(groups, tiles, n), kThreads, 0, s>>>(q, k, v, ck, cv, pos, rows, partial,
                                                                                 blocks, layer);
    attention_mma_join<D, Full, Flash><<<dim3(rows * Groups<Flash>::queries, n), D, tiles * sizeof(float), s>>>(partial, out, tiles,
                                                                                                    rows, pos, blocks);
}
}  // namespace

int attention_tiles(int capacity) { return (capacity + B + kKeys - 1) / kKeys; }

size_t attention_workspace(int dimension, int capacity) {
    return (size_t) B * heads * attention_tiles(capacity) * (dimension + 8);
}

void attention_mma(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck, const uint16_t* cv,
                   int rows, int dimension, const int64_t* pos, int capacity, bool full, float* partial,
                   uint16_t* out, cudaStream_t s, bool flash_next, const BlockContext* blocks, int layer, int n) {
    const auto* qb = reinterpret_cast<const Bf16*>(q);
    const auto* kb = reinterpret_cast<const Bf16*>(k);
    const auto* vb = reinterpret_cast<const Bf16*>(v);
    const auto* ckb = reinterpret_cast<const Bf16*>(ck);
    const auto* cvb = reinterpret_cast<const Bf16*>(cv);
    auto* ob = reinterpret_cast<Bf16*>(out);
    const int tiles = attention_tiles(full ? capacity : W);
    if (flash_next) launch<dim, false, true>(qb, kb, vb, ckb, cvb, rows, pos, tiles, partial, ob, s, blocks, layer, n);
    else if (dimension == dim) launch<dim, false>(qb, kb, vb, ckb, cvb, rows, pos, tiles, partial, ob, s, blocks, layer, n);
    else if (full) launch<dmtp_dim, true>(qb, kb, vb, ckb, cvb, rows, pos, tiles, partial, ob, s, blocks, layer, n);
    else launch<dmtp_dim, false>(qb, kb, vb, ckb, cvb, rows, pos, tiles, partial, ob, s, blocks, layer, n);
}
}  // namespace qwada::core::dflash2
