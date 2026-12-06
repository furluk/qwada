// include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp - the prompt path's QSA block scores in two precisions with
// the same selection.  Header-only and host/device: the CUDA scorer (qsa_select.cu) and the GPU-free test
// (tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp) read the same constants.
//
// qsa_block_scores_tc scores every block in 3xTF32: per indexer head h and pooled key k, with qh = tf32(q),
// ql = tf32(q - qh), kh = tf32(k), kl = tf32(k - kh) (cvt.rna), the chain of 16 m16n8k8 steps adds ql*kh, qh*kl,
// qh*kh into one FP32 accumulator (48 MMAs), and the score is relu(head 0) + ... + relu(head 3).
// The two-pass scorer computes S1, the same relu sum over the FP16 operands h(q) and h(k) (8 m16n8k16 MMAs per head,
// FP32 accumulation), for every block; bounds |S1 - S3| per block, and computes S3 again, bit for bit as
// qsa_block_scores_tc does, only for the blocks whose bound reaches the top-k cut-off.  Every other block keeps S1,
// which lies strictly on the same side of the cut-off as its S3, so qsa_block_topk returns the 3xTF32 row's cells in
// the same order (the threshold key, the count above it and the tied cells are the same).
//
// THE BOUND (per query q, block b; conservative on purpose).  The FP16 split: h(x) = x rounded to FP16 (nearest, ties
// to even; |x| < 2^-14 gives 0, so no subnormal reaches an MMA; past FP16's range, inf, so no bound) and
// l16(x) = x - h(x), exact.  The TF32 split: x = xh + xl + r(x) with |r(x)| <= 2^-10 |xl| (the remainder of rounding
// x - xh).  Per head, with S1* and S3* the chains' exact sums and every dot product bounded by Cauchy-Schwarz:
//   q.k - S1* = h(q).l16(k) + l16(q).h(k) + l16(q).l16(k)
//   q.k - S3* = ql.kl + qh.r(k) + ql.r(k) + r(q).k
//   accumulation: each MMA's FP32 result is taken to be within ulps * 2^-23 of the absolute sum of its addends (the
//     accumulator and its exact products: 8 for TF32, 16 for FP16).  A truncating alignment with no guard bits gives
//     at most 9 (TF32) or 17 (FP16) such ulps, so kUlps (16) and kUlps1 (32) are margins, not fits.  Over a chain of
//     n MMAs the error is at most n * ulps * 2^-23 * A, A = the chain's absolute sum of products:
//       A(S1) <= |h(q)| |h(k)|,   A(S3) <= |qh| |kh| + |qh| |kl| + |ql| |kh|
//   relu is 1-Lipschitz; the head sums ((r0 + r1) + r2) + r3 add at most 3 * 2^-24 relative each (folded into kG3).
//   Every norm bounds both splits: per element the larger magnitude of h(x) and xh (the high norm), of l16(x) and xl
//   (the low norm).  Summed over the four heads, with a and c the query's high and low head norms summed and kh, kl
//   the block's:
//     eps_b = kl * P + kh * Q + kAbs,
//     P = ((1 + kG3 + kRem) a + 3 c) s,   Q = ((1 + kG3 + kRem) c + (kG1 + kG3) a) s,   kRem = 2^-10,  s = kSlack
//   kAbs (2^-100) covers flushed subnormals (TF32 inputs, products, accumulators, the remainders of subnormal low
//   parts); kSlack the second-order terms.  All norms are upper bounds (the keys' in FP32, the queries' in double,
//   every operation rounded up), eps is rounded up and the interval [S1 - eps, S1 + eps] is rounded outwards (CUDA
//   __f*_rd / __f*_ru), so the interval is an enclosure of S3 under the stated MMA model.
//
// THE CUT-OFF RULE (per query): T = the width-th largest S3 cell key, the threshold qsa_block_topk computes.  With
// T1 = the width-th largest S1 and E = the largest eps over the candidate blocks, T lies in [T1 - E, T1 + E]: the
// width cells with S1 >= T1 have S3 >= T1 - E, and every block with S3 > T1 + E has S1 > T1.  A block with
// S1 - eps > T1 + E is above T for certain, one with S1 + eps < T1 - E below it; every other block (including every
// block whose S3 equals T, so the ties) is scored again with the 3xTF32 arithmetic.
//
// THE SHORT LIST (per settled query): the candidates whose S1 + eps reaches max(T1 - E, F), the window's lower end.
// Every other block has S3 and its row score below that end, so below T: the threshold over the list (weighted as in
// the row) is the row's, and the cells over it are the row's, so qsa_two_pass_topk reads the list, not the row.
//
// THE CANDIDATES (calls from kListBlocks blocks, with room in the scratch): the sample (pass 1 over every stride-th
// block, into its own rows) gives each query its P, Q and F before pass 1, which then lists the blocks whose S1 + eps
// reaches F and flags a block with no bound, so the band kernel reads the list instead of the row.  Otherwise the
// band kernel takes the sample from the row and reads the whole row.  The sample scores are the row's, so F and the
// candidates are the same either way.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define BASALT_TP_HD __host__ __device__
#else
#define BASALT_TP_HD
#endif

namespace basalt::kernels::two_pass {

constexpr int kSteps = 16;                    ///< the 3xTF32 chain: K = 128 in m16n8k8 steps, per head
constexpr int kSteps1 = 8;                    ///< the single-pass chain: K = 128 in m16n8k16 steps, per head
constexpr double kUlps = 16.0;                ///< accumulation allowance per TF32 MMA, FP32 ulps of its absolute sum
constexpr double kUlps1 = 32.0;               ///< the same per FP16 MMA
constexpr double kG1 = kSteps1 * kUlps1 * 0x1p-23;             ///< the single-pass chain: 8 MMAs
constexpr double kG3 = 3 * kSteps * kUlps * 0x1p-23 + 0x1p-21;  ///< the 3xTF32 chain: 48 MMAs, plus the head sums
constexpr double kRem = 0x1p-10;              ///< the TF32 remainder against the low part
constexpr double kSlack = 1.0 + 0x1p-10;
constexpr float kAbs = 0x1p-100f;
constexpr float kMaxEps = 1e30f;              ///< larger bounds (or non-finite norms) mean: score this query again

/// Candidate blocks per query held by the band kernel (shared memory); more, and the query is scored again in full.
constexpr int kCandCap = 5120;
/// Blocks re-scored per query and per column residue (b % 8): eight lists of this many; more is a full re-score.
constexpr int kResCap = 128;
constexpr int kSampleStride = 32;             ///< the candidate threshold comes from every 32nd block
/// Blocks on a query's short list (a power of two: the list is sorted in shared memory); more, and its top-k reads
/// the row.
constexpr int kListCap = 2048;
/// The calls (a batch of up to 256 queries) that take the two-pass path: the batch's last query has at least this
/// many blocks (32,768 cells).
constexpr int64_t kMinBlocks = 8192;
/// The two-pass calls whose pass 1 lists the candidates (with room in the scratch): the last query has at least this
/// many blocks.  Below it the test in pass 1 costs more than the list saves the band kernel.
constexpr int64_t kListBlocks = 3 << 14;

/// The sample's stride for a call whose queries have at most `nb` blocks: every stride-th block, at most kCandCap.
BASALT_TP_HD inline int64_t sample_stride(int64_t nb) {
    int64_t stride = kSampleStride;
    while ((nb + stride - 1) / stride > kCandCap) stride *= 2;
    return stride;
}

/// The per-query coefficients of eps_b = kl_b * P + kh_b * Q (+ kAbs), from the head norm sums a and c.
BASALT_TP_HD inline void coefficients(double a, double c, double& P, double& Q) {
    P = ((1.0 + kG3 + kRem) * a + 3.0 * c) * kSlack;
    Q = ((1.0 + kG3 + kRem) * c + (kG1 + kG3) * a) * kSlack;
}

/// qsa_select.cu's order_key: the float's order as an unsigned key (NaN lowest, -0 as +0).
BASALT_TP_HD inline uint32_t order_key_host(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/// The float of a key order_key produced (the inverse, for keys of non-NaN values).
BASALT_TP_HD inline float key_float_host(uint32_t k) {
    const uint32_t b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// cvt.rna.tf32.f32 on the host: round to nearest, ties away from zero, 10 explicit mantissa bits (low 13 bits 0).
inline float tf32_rna_host(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;   // Inf and NaN unchanged
    b = (b + 0x1000u) & 0xffffe000u;                   // magnitude rounding; a carry moves into the exponent
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

/// The single-pass scorer's FP16 operand, as a float: nearest, ties to even; |x| < 2^-14 gives 0, past FP16's
/// largest value inf (Inf and NaN unchanged).
inline float h16_host(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return x;
    if ((b & 0x7fffffffu) < 0x38800000u) return 0.0f;                  // below 2^-14
    b = (b + 0x0fffu + ((b >> 13) & 1u)) & 0xffffe000u;                 // 10 mantissa bits, ties to even
    if ((b & 0x7fffffffu) > 0x477fe000u) b = (b & 0x80000000u) | 0x7f800000u;   // past 65504
    float r;
    std::memcpy(&r, &b, 4);
    return r;
}

/// Scratch the two-pass scorer takes from the caller (bytes, 256-aligned parts): the key norms of every block
/// (one layer, one chunk) and, per call of at most nq_cap queries, the coefficients, modes, residue counts, re-score
/// lists and the 16-query tile flags; then, when `avail` bytes hold them, the short lists and their lengths, and
/// after them, when `avail` holds those too, each query's P, Q, F, its candidates (count, no-bound flag, blocks) and
/// its sample.
struct Layout {
    uint64_t kn = 0, qc = 0, mode = 0, cnt = 0, ids = 0, tiles = 0, lst_n = 0, lst = 0, pqf = 0, cn = 0, cand = 0,
             samp = 0, total = 0;
    bool listed = false, fused = false;
};
inline Layout layout(int64_t nq_cap, int64_t max_blocks, uint64_t avail = ~uint64_t(0)) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    Layout l;
    uint64_t o = 0;
    l.kn = o;    o += up((uint64_t) max_blocks * 8u);
    l.qc = o;    o += up((uint64_t) nq_cap * 8u);
    l.mode = o;  o += up((uint64_t) nq_cap * 4u);
    l.cnt = o;   o += up((uint64_t) nq_cap * 8u * 4u);
    l.ids = o;   o += up((uint64_t) nq_cap * 8u * (uint64_t) kResCap * 4u);
    l.tiles = o; o += up((uint64_t) ((nq_cap + 15) / 16) * 4u);
    l.total = o;
    const uint64_t lst_n = up((uint64_t) nq_cap * 4u), lst = up((uint64_t) nq_cap * (uint64_t) kListCap * 4u);
    if (o + lst_n + lst <= avail) {
        l.lst_n = o;
        l.lst = o + lst_n;
        l.total = o + lst_n + lst;
        l.listed = true;
        const uint64_t pqf = up((uint64_t) nq_cap * 16u), cn = up((uint64_t) nq_cap * 8u),
                       cand = up((uint64_t) nq_cap * (uint64_t) kCandCap * 4u);
        if (l.total + pqf + cn + 2 * cand <= avail) {
            l.pqf = l.total;
            l.cn = l.pqf + pqf;
            l.cand = l.cn + cn;
            l.samp = l.cand + cand;
            l.total = l.samp + cand;
            l.fused = true;
        }
    }
    return l;
}

/// The device counters (qsa_two_pass_stats): what the scorer did, and with the check on (qsa_two_pass_check) what
/// the comparison against the 3xTF32 scorer found.
enum Stat : int {
    kStCalls = 0,       ///< two-pass calls
    kStQueries,         ///< their queries with a sparse selection (n_kv > width)
    kStIdentity,        ///< their queries whose selection is every cell (nothing to score)
    kStFull,            ///< queries flagged for a full re-score (no bound, a list full, too few cells above F)
    kStFullTiles,       ///< 16-query tiles scored again in full (3xTF32; every query of the tile)
    kStBand,            ///< blocks scored again (3xTF32) next to the cut-off
    kStBandMax,         ///< the most blocks scored again for one query
    kStCand,            ///< candidate blocks (the band kernel's shared list)
    kStCandMax,
    kStBlocks,          ///< blocks scored once (single-pass) in two-pass calls
    kStListed,          ///< settled queries whose top-k read their short list
    kStListMax,         ///< the longest short list
    kChkQueries,        ///< check: queries compared (ids)
    kChkIdQueries,      ///< check: queries whose ids differ from the 3xTF32 scorer's
    kChkIdEntries,      ///< check: id entries that differ
    kChkRescored,       ///< check: scored-again blocks compared bitwise with the 3xTF32 score
    kChkRescoredDiff,   ///< check: ... that differ (must be 0)
    kChkKept,           ///< check: blocks that kept S1 (compared against eps)
    kChkKeptOut,        ///< check: ... with |S1 - S3| > eps (must be 0)
    kChkRatioMax,       ///< check: the largest |S1 - S3| / eps seen, as float bits
    kStatCount
};

}  // namespace basalt::kernels::two_pass
