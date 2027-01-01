// src/models/mistral5/kernels/sdsa_select.cu - idx_select (qwada/models/mistral5/kernels.hpp): a prompt's rows against every key
// before them, the best keys of each kept on the way.
//
// A block takes a tile of rows through all the keys, by tiles that the other blocks read at the same time, and keeps a list a
// row: the keys that score at least the row's threshold, in position order. A full list is cut to about its top_k best, and the
// worst of them is the new threshold. No score outside the lists leaves the block. The products and their order are idx_scores',
// so are the scores' bits. Few rows keep too few blocks busy: they take idx_scores and idx_topk.
#include "kernels/cuda/mx_mma.cuh"
#include "launch.cuh"
#include "sdsa_topk.cuh"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace {
namespace mx = qwada::kernels::mxmma;

constexpr int kHeads = 4, kWarps = 8, kThreads = 32 * kWarps;
constexpr int kWarpRows = 16 / kHeads, kTileOfRows = kWarps * kWarpRows;   // a warp's rows of the tile
constexpr int kKeys = 128, kPart = 64;
constexpr int kMine = kPart / 16;             // a lane's scores of a row and part
constexpr int kPadded = kIdxDim + 16;         // a row in shared memory: eight rows at a time meet no bank twice as often as they must
constexpr int kPieces = kIdxDim / 16, kLoads = kKeys * kPieces / kThreads;   // a key in pieces of 16 codes, and a lane's of a tile
constexpr int kLeastRows = 4096, kPairRows = 32;   // what the lists pay from, and what the two kernels get room for at least
constexpr int kList = 4096, kSlack = 512;   // a row's list, and what a cut may leave beyond top_k
constexpr int kPivots = 8;

struct Shared {
    __half a[kTileOfRows * kHeads][kPadded], b[kKeys][kPadded];
    float scale[kKeys];
    uint32_t least[kTileOfRows];                  // a row's threshold as its order_key: the least that enters its list
    int count[kTileOfRows], full;
    int64_t end;                                  // the tile's keys
};

struct List {
    uint32_t *key, *at;   // [kList]: the scores' order_keys and the positions, in position order
};

/// What a cut leaves of a list: the keys from lo on, or with ties >= 0 those above lo and the first `ties` equal to it.
struct Cut {
    uint32_t lo;
    int ties;
};

__device__ __forceinline__ int warp_add(int v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The lane's share of a list's n keys, 0 for one past them, with the loads of four steps together.
template <class Take>
__device__ __forceinline__ void each(const uint32_t* __restrict__ key, int n, const Take& take) {
    constexpr int kTogether = 4;
    const int lane = threadIdx.x & 31;
    for (int i0 = 4 * lane; i0 < n; i0 += 128 * kTogether) {
        uint4 v[kTogether];
#pragma unroll
        for (int u = 0; u < kTogether; ++u) v[u] = *reinterpret_cast<const uint4*>(key + i0 + 128 * u);
#pragma unroll
        for (int u = 0; u < kTogether; ++u) {
            const uint32_t k[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) take(i0 + 128 * u + q < n ? k[q] : 0u);
        }
    }
}

// Which of a list's n keys are its top_k best: exactly, or up to kSlack more. `least`: what still enters. Every round counts the
// keys from each of kPivots sampled ones on, which leaves the cut between two of them.
__device__ __noinline__ Cut find_cut(const uint32_t* __restrict__ key, int n, int top_k, uint32_t least, int slack) {
    const int lane = threadIdx.x & 31;
    // from lo on there are at least top_k, from hi on fewer; the list may hold keys one below what still enters
    uint32_t lo = least ? least - 1 : 0, hi = 0xffffffffu;
    int from_lo = n, from_hi = 0;
    uint32_t pick = key[(int64_t) lane * n / 32];
    bool has = pick > lo;
    const auto find = [&] {
        has = false;
        each(key, n, [&](uint32_t x) {
            if (x > lo && x < hi) pick = x, has = true;
        });
    };
    if (__ballot_sync(0xffffffffu, has) == 0) find();   // a few samples may miss the few keys above lo
    while (from_lo > top_k + slack) {
        const uint32_t with = __ballot_sync(0xffffffffu, has);
        if (!with) return {lo, top_k - from_hi};   // what is left between them equals lo
        const int m = __popc(with);
        int rank = 0;   // of the lane's pick, the smallest first
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const uint32_t v = __shfl_sync(0xffffffffu, pick, l);
            if ((with >> l & 1u) && (v < pick || (v == pick && l < lane))) ++rank;
        }
        const int aim = m - (int) ((int64_t) (top_k + slack / 2 - from_hi) * m / (from_lo - from_hi));
        const int r0 = max(0, min(m - kPivots, aim - kPivots / 2));
        uint32_t p[kPivots];
        int c[kPivots];
#pragma unroll
        for (int i = 0; i < kPivots; ++i) {
            const uint32_t at = __ballot_sync(0xffffffffu, has && rank == min(r0 + i, m - 1));
            p[i] = __shfl_sync(0xffffffffu, pick, __ffs(at) - 1);
            c[i] = 0;
        }
        each(key, n, [&](uint32_t x) {
#pragma unroll
            for (int i = 0; i < kPivots; ++i) c[i] += x >= p[i];
        });
#pragma unroll
        for (int i = 0; i < kPivots; ++i) {
            c[i] = warp_add(c[i]);
            if (c[i] >= top_k && p[i] > lo) lo = p[i], from_lo = c[i];
            if (c[i] < top_k && p[i] < hi) hi = p[i], from_hi = c[i];
        }
        if (from_lo <= top_k + slack) break;
        find();
    }
    return {lo, -1};
}

// The list without what the cut drops, through put(rank, key, position); a put into the list itself is behind what is read.
template <class Put>
__device__ __forceinline__ int cut_list(const List& l, int n, const Cut& c, const Put& put) {
    const int lane = threadIdx.x & 31;
    int out = 0, ties = 0;
    const auto load = [&](const uint32_t* from, int i0) { return reinterpret_cast<const uint4*>(from + min(i0, kList - 128))[lane]; };
    uint4 kn[2] = {load(l.key, 0), load(l.key, 128)}, an[2] = {load(l.at, 0), load(l.at, 128)};   // two steps ahead of the puts
    for (int i0 = 0; i0 < n; i0 += 128) {
        const uint4 kv = kn[0], av = an[0];
        kn[0] = kn[1], an[0] = an[1], kn[1] = load(l.key, i0 + 256), an[1] = load(l.at, i0 + 256);
        const uint32_t k[4] = {kv.x, kv.y, kv.z, kv.w}, a[4] = {av.x, av.y, av.z, av.w};
        uint32_t keep = 0, tie = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool in = i0 + 4 * lane + q < n;
            if (in && (c.ties < 0 ? k[q] >= c.lo : k[q] > c.lo)) keep |= 1u << q;
            if (in && c.ties >= 0 && k[q] == c.lo) tie |= 1u << q;
        }
        if (c.ties >= 0) {
            int before = __popc(tie);
            const int own = before;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += y;
            }
            const int all = __shfl_sync(0xffffffffu, before, 31);
            int rank = ties + before - own;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (tie >> q & 1u) {
                    if (rank < c.ties) keep |= 1u << q;
                    ++rank;
                }
            ties += all;
        }
        int upto = __popc(keep);
        const int own = upto;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, upto, o);
            if (lane >= o) upto += y;
        }
        int rank = out + upto - own;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (keep >> q & 1u) put(rank++, k[q], a[q]);
        out += __shfl_sync(0xffffffffu, upto, 31);
        __syncwarp();
    }
    return out;
}

struct Args {
    const float *qf, *qw;
    const int32_t* pos;
    const uint8_t* idx;
    int64_t cs;
    int rows, top_k;
    uint32_t* lists;      // [row tile][kTileOfRows][2][kList]
    int32_t* sel;         // [rows][top_k]
};

// The lane's share of the tile of keys from `from` on; one past the `left` there are is the last of them.
struct Share {
    uint4 codes[kLoads];
    float scale;
};
__device__ __forceinline__ void load_keys(Share& s, const uint8_t* __restrict__ from, int64_t cs, int64_t left) {
    const int last = (int) min((int64_t) kKeys, left) - 1, tid = threadIdx.x;
#pragma unroll
    for (int it = 0; it < kLoads; ++it)
        s.codes[it] = reinterpret_cast<const uint4*>(from + min(tid / kPieces + it * (kThreads / kPieces), last) * cs)[tid % kPieces];
    s.scale = *reinterpret_cast<const float*>(from + min(tid % kKeys, last) * cs + kIdxDim);
}

__global__ void __launch_bounds__(kThreads, 2) idx_select_kernel(const Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    Shared& sm = *reinterpret_cast<Shared*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, r0 = blockIdx.x * kTileOfRows;
    const auto keys_of = [&](int r) {   // the keys before row r's end, 0 if it takes them all
        const int64_t n = r < a.rows ? (int64_t) a.pos[r] + 1 : 0;
        return n > a.top_k ? n : 0;
    };
    if (tid == 0) {
        int64_t n = 0;
        for (int i = 0; i < kTileOfRows; ++i) n = max(n, keys_of(r0 + i));
        sm.end = n;
    }
    if (tid < kTileOfRows) sm.least[tid] = 0, sm.count[tid] = 0;
    if (tid == 0) sm.full = 0;
    for (int i = tid; i < kTileOfRows * kHeads * kIdxDim / 4; i += kThreads) {
        const int q = i / (kIdxDim / 4), c = i % (kIdxDim / 4) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r0 + q / kHeads < a.rows) v = *reinterpret_cast<const float4*>(a.qf + ((size_t) r0 * kHeads + q) * kIdxDim + c);
        *reinterpret_cast<__half2*>(&sm.a[q][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.a[q][c + 2]) = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const int64_t end = sm.end;
    if (end == 0) return;
    uint32_t* const lists = a.lists + (size_t) blockIdx.x * kTileOfRows * 2 * kList;
    const auto list = [&](int i) { return List{lists + (size_t) i * 2 * kList, lists + (size_t) i * 2 * kList + kList}; };
    // a lane has scores of row `own` and of the one after the next
    const int own = warp * kWarpRows + (g >> 2), h = g & 3;
    float w[2];
    int64_t n[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + own + 2 * half;
        n[half] = keys_of(r);
        w[half] = n[half] ? a.qw[(size_t) r * kHeads + h] : 0.f;
    }
    Share keys;
    load_keys(keys, a.idx, a.cs, end);
    for (int64_t key0 = 0; key0 < end; key0 += kKeys) {
#pragma unroll
        for (int it = 0; it < kLoads; ++it) {
            const uint4 v = keys.codes[it];
            uint4* const to = reinterpret_cast<uint4*>(&sm.b[tid / kPieces + it * (kThreads / kPieces)][16 * (tid % kPieces)]);
            to[0] = make_uint4(mx::e4m3x2_half2(v.x), mx::e4m3x2_half2(v.x >> 16), mx::e4m3x2_half2(v.y), mx::e4m3x2_half2(v.y >> 16));
            to[1] = make_uint4(mx::e4m3x2_half2(v.z), mx::e4m3x2_half2(v.z >> 16), mx::e4m3x2_half2(v.w), mx::e4m3x2_half2(v.w >> 16));
        }
        if (tid < kKeys) sm.scale[tid] = keys.scale;
        __syncthreads();
        if (key0 + kKeys < end) load_keys(keys, a.idx + (key0 + kKeys) * a.cs, a.cs, end - key0 - kKeys);
#pragma unroll 1
        for (int part = 0; part < kKeys; part += kPart) {   // in parts, for the registers
            const int left[2] = {(int) min((int64_t) kPart, n[0] - key0 - part), (int) min((int64_t) kPart, n[1] - key0 - part)};
            float acc[kPart / 8][4] = {};
#pragma unroll
            for (int ks = 0; ks < kIdxDim / 16; ++ks) {
                const uint2 a0 = *reinterpret_cast<const uint2*>(&sm.a[warp * 16 + g][ks * 16 + 4 * t]);
                const uint2 a1 = *reinterpret_cast<const uint2*>(&sm.a[warp * 16 + g + 8][ks * 16 + 4 * t]);
                const uint32_t ar[4] = {a0.x, a1.x, a0.y, a1.y};
#pragma unroll
                for (int j = 0; j < kPart / 8; ++j) {
                    const uint2 b = *reinterpret_cast<const uint2*>(&sm.b[part + j * 8 + g][ks * 16 + 4 * t]);
                    mx::mma_f16_k16(acc[j], ar, b.x, b.y, acc[j]);
                }
            }
            // The sum over the heads of a score ends at the lane whose head is key / 8 % 4, and every lane has four scores a row.
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float v[kPart / 8][2], u[kPart / 16][2];
#pragma unroll
                for (int j = 0; j < kPart / 8; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e) v[j][e] = w[half] * fmaxf(acc[j][2 * half + e], 0.0f);
#pragma unroll
                for (int j = 0; j < kPart / 16; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        u[j][e] = (h & 1 ? v[2 * j + 1][e] : v[2 * j][e]) + __shfl_xor_sync(0xffffffffu, h & 1 ? v[2 * j][e] : v[2 * j + 1][e], 4);
                const int i = own + 2 * half;
                const uint32_t least = sm.least[i];
                uint32_t k[kMine], in[2] = {0u, 0u};   // the lane's scores, and a bit a key of the part that enters
#pragma unroll
                for (int m = 0; m < kPart / 32; ++m)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float sum = (h & 2 ? u[2 * m + 1][e] : u[2 * m][e]) + __shfl_xor_sync(0xffffffffu, h & 2 ? u[2 * m][e] : u[2 * m + 1][e], 8);
                        const int at = 32 * m + 8 * h + 2 * t + e;
                        k[2 * m + e] = order_key(sum * sm.scale[part + at]);
                        if (at < left[half] && k[2 * m + e] >= least) in[m] |= 1u << (at & 31);
                    }
                uint32_t all[2] = {in[0], in[1]};   // the row's, of its sixteen lanes
#pragma unroll
                for (int o = 1; o < 16; o <<= 1)
#pragma unroll
                    for (int m = 0; m < 2; ++m) all[m] |= __shfl_xor_sync(0xffffffffu, all[m], o);
                if (!(all[0] | all[1])) continue;
                const int had = sm.count[i], low = __popc(all[0]);
                const List l = list(i);
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int bit = 8 * h + 2 * t + e;
                        if (!(in[m] >> bit & 1u)) continue;
                        const int rank = had + (m ? low : 0) + __popc(all[m] & ((1u << bit) - 1u));
                        l.key[rank] = k[2 * m + e], l.at[rank] = (uint32_t) (key0 + part + 32 * m + bit);
                    }
                if ((lane & 15) == 0) sm.count[i] = had + low + __popc(all[1]);
            }
            __syncwarp();
        }
#pragma unroll 1
        for (int i = warp * kWarpRows; i < (warp + 1) * kWarpRows; ++i)
            if (sm.count[i] > kList - kKeys) sm.full = 1;
        __syncthreads();
        if (!sm.full) continue;
        // One full list cuts all of the block's: its warps wait for each other at every step.
#pragma unroll 1
        for (int i = warp * kWarpRows; i < (warp + 1) * kWarpRows; ++i) {
            const int had = sm.count[i];
            if (had <= a.top_k + kSlack) continue;
            const List l = list(i);
            const Cut c = find_cut(l.key, had, a.top_k, sm.least[i], kSlack);
            const int left = cut_list(l, had, c, [&](int rank, uint32_t k, uint32_t at) { l.key[rank] = k, l.at[rank] = at; });
            if (lane == 0) sm.count[i] = left, sm.least[i] = c.ties < 0 ? c.lo : c.lo + 1;   // a later key loses a tie
            __syncwarp();
        }
        __syncthreads();
        if (tid == 0) sm.full = 0;
        __syncthreads();
    }
#pragma unroll 1
    for (int i = warp * kWarpRows; i < (warp + 1) * kWarpRows; ++i) {
        const int had = sm.count[i], r = r0 + i;
        if (had == 0) continue;
        const List l = list(i);
        const Cut c = had > a.top_k ? find_cut(l.key, had, a.top_k, sm.least[i], 0) : Cut{0u, -1};
        int32_t* to = a.sel + (size_t) r * a.top_k;
        cut_list(l, had, c, [&](int rank, uint32_t, uint32_t at) { to[rank] = (int32_t) at; });
    }
}

constexpr size_t kTileBytes = (size_t) kTileOfRows * 2 * kList * sizeof(uint32_t);
int tiles_of(int rows) { return (rows + kTileOfRows - 1) / kTileOfRows; }

}  // namespace

size_t idx_select_bytes(int rows, int top_k, int64_t max_keys) {
    const size_t pair = idx_topk_scratch_bytes(std::min(rows, kLeastRows), top_k, max_keys) + (size_t) kPairRows * max_keys * sizeof(float);
    return rows < kLeastRows ? pair : std::max(pair, tiles_of(std::min(rows, 2 * kLeastRows)) * kTileBytes);   // blocks for the whole card
}

void idx_select(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c, int64_t max_keys,
                int32_t* sel, void* scratch, size_t bytes, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (bytes < idx_select_bytes(rows, top_k, max_keys)) throw std::runtime_error("mistral5 idx_select: too little scratch");
    const bool lists = rows >= kLeastRows && heads == kHeads && top_k <= kList - kKeys - kSlack &&
                       (reinterpret_cast<uintptr_t>(c.idx) | (uintptr_t) idx_stride(c)) % sizeof(uint4) == 0;   // as its loads need them
    const size_t top = lists ? 0 : idx_topk_scratch_bytes(rows, top_k, max_keys);
    float* const scores = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + top);
    const int64_t room = lists ? (int64_t) (bytes / kTileBytes) * kTileOfRows : (int64_t) ((bytes - top) / sizeof(float)) / max_keys;
    const int steps = (int) ((rows + room - 1) / room);
    const int step = lists ? tiles_of((rows + steps - 1) / steps) * kTileOfRows : (int) std::min<int64_t>(rows, room);
    for (int r = 0; r < rows; r += step) {
        const int n = std::min(step, rows - r);
        const float *q = qf + (size_t) r * heads * kIdxDim, *w = qw + (size_t) r * heads;
        int32_t* const to = sel + (size_t) r * top_k;
        if (!lists) {
            idx_scores(q, w, pos + r, n, heads, top_k, c, max_keys, scores, max_keys, stream);
            idx_topk(scores, max_keys, pos + r, n, top_k, max_keys, to, scratch, stream);
            continue;
        }
        static const bool ok = cudaFuncSetAttribute(idx_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)) == cudaSuccess;
        if (!ok) throw std::runtime_error("mistral5 idx_select: shared memory");
        const Args a{q, w, pos + r, c.idx, idx_stride(c), n, top_k, static_cast<uint32_t*>(scratch), to};
        launch(idx_select_kernel, dim3((unsigned) tiles_of(n)), dim3(kThreads), sizeof(Shared), (cudaStream_t) stream, a);
        check("idx_select");
    }
}

}  // namespace qwada::models::mistral5
