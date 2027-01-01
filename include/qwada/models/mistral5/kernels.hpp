// include/qwada/models/mistral5/kernels.hpp - the Mistral 5 kernels: the wide residual (three fp32 streams, each block
// reading a sigmoid-weighted sum of them and writing its update back with a retention), the gated DeltaProduct mixer
// (causal convolution, three Householder steps a token over an fp32 state, the gated group norm), the sparse MQA (cache
// rows, the FP8 indexer, its top-k, the attention over the chosen keys), the hand-off of experts off the card and the
// glue between the products. Adapted from Basalt.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them: each row reduces
// in its own fixed order.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::models::mistral5 {

constexpr int kRows = 16;            ///< rows of a decode window
constexpr int kStreams = 3;          ///< residual streams
constexpr int kSdsaHeadDim = 256;    ///< the sparse attention's head width (keys and values)
constexpr int kSdsaMaxHeads = 16;    ///< its query heads
constexpr int kIdxDim = 128;         ///< the indexer's head width
constexpr int kIdxMaxHeads = 8;      ///< its heads at most
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width
constexpr int kGdpMaxN = 4;          ///< its Householder steps a token at most
constexpr int kRuns = kRows;         ///< conversations of a decode window at most
constexpr int kTileRows = 4;         ///< rows of a tile of the indexer's scores in a decode window

/// Rows [row, row + rows) of a decode window belong to the conversation in `slot`, in order; the first `keep` of them stay.
/// A run without rows does nothing.
struct RowRun {
    int32_t row = 0, rows = 0, slot = 0, keep = 0;
};
/// At most kTileRows rows of one conversation.
struct RowTile {
    int32_t row = 0, rows = 0;
};

// ---- the wide residual ------------------------------------------------------------------------------------------------

/// streams[r][s] = bf16 table[tokens[r]] widened, for every stream s (the table may be mapped host memory).
void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream);
/// streams[r][s] = x[r] for every stream s.
void replicate_streams(const float* x, int rows, int width, float* streams, void* stream);
/// out[r] = bf16 table[tokens[r]] widened.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);
/// Where values go in BF16: hi = bf16(x), and lo = bf16(x - hi) unless it is null.
struct Halves {
    uint16_t *hi = nullptr, *lo = nullptr;
};

/// A read of the streams through a norm: out[r] = rms(sum_s sigmoid(logit[s]) streams[r][s]) * norm, and with `out_q`
/// its q8_1 codes (the bits of qwada::kernels::native_quantize_q8_1 of out); `out` may be null when `halves` takes it.
struct StreamRead {
    const float* logit = nullptr;
    const float* norm = nullptr;
    float* out = nullptr;
    void* out_q = nullptr;
    Halves halves = {};
};
/// A sublayer's write, then up to two reads: with `write`, streams[r][s] = streams[r][s] (1 - max_forget
/// sigmoid(-retain[s])) + 2 sigmoid(write[s]) (update[r] + update2[r]) (update2 may be null); then reads[0..n_reads)
/// of the streams as written. Rows of up to 4,096 values, a multiple of 32.
void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// y = relu(cap tanh(x / cap))^2 over n values (a multiple of 32) and y's q8_1 codes in `yq`.
void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream);
/// out[r] = rms(sum_j w[r][j] e[r * k + j]) * norm (j in slot order): the routed experts' latent sum through its norm, as floats
/// or in BF16 (either may be null). Up to 1,024 values wide.
void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    Halves halves, void* stream);
/// y = bf16(relu(cap tanh(x / cap))^2) over n values.
void relu2_bf16(const float* x, uint16_t* y, int64_t n, float cap, void* stream);
/// n values in BF16.
void to_halves(const float* x, Halves y, int64_t n, void* stream);
/// y = a + b over n values.
void add(const float* a, const float* b, float* y, int64_t n, void* stream);
/// out[r] = [rms(e[r]) * we | rms(h[from[r]]) * wh]: the MTP block's input before its projection (e, h of `width` values;
/// `from` null: h[r]).
void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream, const int32_t* from = nullptr);
/// Row to[i] of `dst` takes row from[i] of `src`, i < n (`width` floats a row; null: row i; to[i] < 0: none). No row is both read and written.
void copy_rows(const float* src, const int32_t* from, float* dst, const int32_t* to, int n, int width, void* stream);
/// The drafter's greedy pick of each row's logits and its probability under their softmax. A row's logits are lo [base], token
/// i's, then hi [n_more], token more[i]'s or nobody's (-1). The lowest place wins a tie.
void draft_pick(const float* lo, int base, const float* hi, const int32_t* more, int n_more, int rows, int32_t* id, float* prob,
                void* scratch, void* stream);
size_t draft_pick_scratch_bytes(int logits, int rows);
/// Row slot[i] of `rows` takes row token[i] of `head` (`row_bytes` each, a multiple of 16), and ids[slot[i]] that token, i < n
/// (`token` and `slot` mapped host memory, the slots distinct).
void head_rows(const uint8_t* head, int64_t row_bytes, const int32_t* token, const int32_t* slot, int n, uint8_t* rows,
               int32_t* ids, void* stream);

// ---- the experts off the card: a decode window's hand-off to the host through mapped memory

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the card sets `hidden` to the ticket once the hidden values the host needs are out; the
/// host sets `done` to it once the rows of the pairs it finishes are in; `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t hidden;
    alignas(64) uint32_t done;
    uint32_t abort;
};

/// tab [2][n_expert]: the addresses of the experts' up rows and down rows on the card, 0 for those off it; without its up rows
/// an expert has no down rows there either. When a pair's expert lacks some: advances `seq` (device), publishes the choices to
/// ids_m and the experts' inputs x[r] of the rows with a pair off the card to x_m (`width` floats each, mapped), then the ticket
/// and the ring. `rows` at most kRows, k at most 16.
void moe_ring(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);
/// After moe_ring and mxfp4_expert_up: the hidden rows (`width` q8_1 values each) of the groups without down rows on the card
/// (down[g] == 0) as Q8_0 rows into hidden_m, entry i's into row dst[i] (mapped), then the bell's `hidden` = `seq`. `count`:
/// a device word, zero on entry and on return.
void moe_hidden(const unsigned long long* down, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const void* hidden,
                int width, uint8_t* hidden_m, MoeBell* bell, const uint32_t* seq, uint32_t* count, void* stream);
constexpr size_t moe_hidden_row_bytes(int width) { return (size_t) width / 32 * 34; }
/// Pair p whose expert has no down rows on the card (down [n_expert]) takes row p of `host_rows` (mapped) into row p of `out`
/// once the bell's done matches `seq`. With `wait` false nobody computes those pairs: their rows are set to zero.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* down, const float* host_rows, float* out,
               int width, const MoeBell* bell, const uint32_t* seq, bool wait, void* stream);

/// Row pair[i] of `out` takes row i of `rows` (`width` floats a row; rows and pair mapped host memory), i < n: the pairs of a
/// prompt that the CPU computed.
void moe_scatter(const float* rows, const int32_t* pair, int n, int width, float* out, void* stream);

/// to = from, `bytes` of them, one side in mapped host memory (both 16-byte aligned, room for whole 16 bytes). A copy of the
/// copy engine's that waits for its stream can hold up the other streams' copies; this one does not.
void mapped_copy(const void* from, void* to, size_t bytes, void* stream);

// ---- the gated DeltaProduct ---------------------------------------------------------------------------------------------

/// The shapes of one DeltaProduct layer.
struct GdpShape {
    int heads = 24, n = 3;    ///< heads, Householder steps a token
    int conv = 4;             ///< the causal convolution's taps
    int q_cols() const { return heads * kGdpK; }
    int k_cols() const { return heads * n * kGdpK; }
    int v_cols() const { return heads * n * kGdpV; }
    int conv_cols() const { return q_cols() + k_cols() + v_cols(); }
    int out_cols() const { return heads * kGdpV; }
};
/// Where a decode window's rows of several conversations keep their DeltaProduct state and records.
struct GdpRecords {
    const int32_t* at = nullptr;   ///< [rows] row r is row at[r] % kRows of slot at[r] / kRows, and its records' row is at[r]
    int64_t state = 0;             ///< floats between two slots' convolution states
    float* ab = nullptr;           ///< the decays' and betas' records
};
/// The convolution states of `layers` layers (`in_stride` floats apart in `in`, conv_cols() rows of `ld` floats; the states
/// one after another) moved on by `rows` inputs.
void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream);
/// The causal depthwise convolution of the projection's first conv_cols() columns (row r at proj + r * ld) and SiLU, into
/// out [rows][conv_cols]: each channel over its last `conv` inputs, the ones before the call from `state`
/// ([conv - 1][conv_cols], oldest first, left as it is). w is [conv_cols][conv]. `in_copy`: the rows' inputs
/// ([rows][conv_cols]). Then the rows' scan inputs in place: in `out` each head's q and each step's k L2-normed (a 1e-6
/// floor under the squared norm); in `ab` (rows `ld_ab` apart) the decay input of head h to its decay
/// exp(-exp(a_log[h]) softplus(ab[r][h] + dt_bias[h])) and the step inputs ab[r][heads + h * n + j] to their betas
/// sigmoid(.). With `rec`, `state` is slot 0's, and the rows of `out`, `in_copy` and rec->ab (which then takes the decays and
/// betas) are the records'.
void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream, const GdpRecords* rec = nullptr);
/// What gdp_conv_prep does in `ab`.
void gdp_rates(float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s, void* stream);
/// The recurrence over each run's rows in order from its slot's `state` (fp32 [heads][kGdpV][kGdpK], the slots `stride` floats
/// apart), the state after the last row into `state_out` (it may be `state`): each row decays the state by its decay, then for
/// each step j moves it toward v_j along k_j by beta_j; the row's output is state . q / sqrt(kGdpK) into out
/// [rows][heads][kGdpV]. conv and ab: the records gdp_conv_prep leaves. `runs`: device memory.
void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int64_t stride,
              const RowRun* runs, int n_runs, const GdpShape& s, float* out, void* stream);
/// The kept DeltaProduct states of `layers` layers, and a window's records beside them.
struct GdpKept {
    float *state = nullptr, *conv = nullptr;   ///< [slot][layer][heads][kGdpV][kGdpK], [slot][layer][taps - 1][conv_cols]
    const float* state_win = nullptr;          ///< the states after the runs' last rows, as `state`
    const float *in = nullptr, *rec = nullptr, *ab = nullptr;   ///< [layer][slots * kRows][conv_cols], the same, [heads * (1 + n)]
    int slots = 1, layers = 0;
};
/// Moves the runs' slots on by the rows they keep (at least one).
void gdp_settle(const GdpKept& k, const RowRun* runs, int n_runs, const GdpShape& s, void* stream);
/// Floats of a head's record of a prompt row: its decay, its betas, the inner products of the row's steps.
constexpr int kGdpRec = 16;
constexpr int64_t gdp_prompt_ab_cols(const GdpShape& s) { return (int64_t) s.heads * (1 + s.n) + (int64_t) s.heads * kGdpRec; }
/// gdp_scan over a prompt chunk's rows: the same recurrence, a row's products with the state summed together before its steps
/// (so the sums round in another order). Rows of `ab` hold gdp_prompt_ab_cols floats at least, a multiple of 4; the records go
/// behind the betas.
void gdp_scan_prompt(const float* conv, float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream);
/// y[r][h] = rms(x[r][h] * silu(gate[r][h])) * w[h] per head of kGdpV values (the gated group norm, eps); gate rows `ld`
/// apart. With `yq`, also y's q8_1 codes (the bits of qwada::kernels::native_quantize_q8_1 of y), with `yb` y in BF16; `y` may
/// be null.
void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream, uint16_t* yb = nullptr);

// ---- the sparse MQA ---------------------------------------------------------------------------------------------------

/// A cache row's format: the release's FP8 (E4M3 codes, a power-of-two scale per 128 values), int8 (an absmax/127 scale per
/// 128 values), or BF16 (the MTP block's).
enum class KvFmt : int { Fp8 = 0, Int8 = 1, Bf16 = 2 };
/// Bytes of one cached position: key then value, 256 values each, then 4 fp32 scales (key's two, value's two) unless BF16.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::Bf16 ? 4 * (size_t) kSdsaHeadDim : 2 * (size_t) kSdsaHeadDim + 16; }
/// Bytes of one indexer key: 128 E4M3 codes and an fp32 power-of-two scale.
constexpr size_t kIdxRowBytes = kIdxDim + 4;

/// One SDSA layer's caches: rows by position.
struct SdsaCache {
    uint8_t* kv = nullptr;       ///< position p's row at kv + p * kv_stride()
    uint8_t* idx = nullptr;      ///< position p's indexer key at idx + p * idx_stride()
    KvFmt fmt = KvFmt::Fp8;
    /// The bytes between two positions' rows, and between their indexer keys, when several caches lie side by side; 0: packed.
    int64_t kv_cs = 0, idx_cs = 0;
};
constexpr int64_t kv_stride(const SdsaCache& c) { return c.kv_cs ? c.kv_cs : (int64_t) kv_row_bytes(c.fmt); }
constexpr int64_t idx_stride(const SdsaCache& c) { return c.idx_cs ? c.idx_cs : (int64_t) kIdxRowBytes; }

/// The conversations of a call's rows when the caches' range holds several, on the card.
struct RowCells {
    const int32_t* first = nullptr;   ///< [rows] row r's position p lies at cell first[r] + p (null: at p)
    const RowTile* tiles = nullptr;   ///< the rows by conversation, for idx_scores
    int n_tiles = 0;
};

/// The rows' keys and values (k, v: 256 values each at row r * ld) into their positions' cache rows.
void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream,
              const RowCells& at = {});

/// The indexer's inputs of the rows: k = layernorm(kw[r][0..128)) (weights, biases, eps) to the positions' indexer rows;
/// q (rows of `heads` x kIdxDim, from the q product) rounded per (row, head) to E4M3 with a power-of-two scale into qf
/// [rows][heads][kIdxDim] (the codes' values), and the head weights qw[r][h] = kw[r][kIdxDim + h] * scale(r, h) *
/// head_scale. kw rows `ld_kw` apart.
void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream, const RowCells& at = {});
/// Each row's scores over keys 0..pos[r]: sum_h qw[r][h] relu(qf[r][h] . key) * key scale, into scores [rows][ld].
/// Only rows whose pos[r] + 1 exceeds top_k are scored. `max_keys` bounds pos[r] + 1 (the grid).
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream, const RowCells& at = {});
/// Each scored row's top_k keys (the larger score first; the lower position wins a tie) into sel [rows][top_k], in
/// position order; a row with at most top_k keys takes keys 0..pos[r]. `max_keys` bounds pos[r] + 1. A long row among few
/// is selected in two stages over several blocks, with the same result as one block.
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream);
/// Bytes of scratch for idx_topk with at most `rows` rows and `max_keys` keys: the candidates of a long row split over blocks.
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys);
/// idx_scores and idx_topk in one for a prompt's rows, which share one cache: the same keys into sel, without the scores' matrix.
/// `scratch` has `bytes` bytes, at least idx_select_bytes; more make fewer calls of many rows.
void idx_select(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c, int64_t max_keys,
                int32_t* sel, void* scratch, size_t bytes, void* stream);
/// Bytes of scratch for idx_select with at most `rows` rows and `max_keys` keys.
size_t idx_select_bytes(int rows, int top_k, int64_t max_keys);
/// Bytes of attention scratch for `rows` rows attending to at most top_k of at most `max_keys` keys.
size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys);
/// Each row's attention over its keys (sel's top_k when pos[r] + 1 > top_k, else 0..pos[r]): q [rows][heads][256] at
/// `ld_q` floats a row, scores q . k * scale, softmax in fp32, into out [rows][heads][256]. The keys go in fixed chunks,
/// each a block, merged in order by a second kernel.
void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream);
/// sdsa_attend writing its output directly as q8_1 blocks into out_q8 (bit-identical to native_quantize_q8_1 of out).
void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const RowCells& at = {});
/// sdsa_attend for a prompt chunk's rows: a block a row over all its keys in one running softmax, no scratch.
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream);

// ---- the image encoder's steps between its cuBLAS products. Rows are patches in raster order of the patch grid.

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
constexpr int kVisionHead = 128;   ///< values of an encoder head
/// The fused q|k|v product [rows][3 * heads * hd] to FP16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Every row's attention over all n rows, `heads` heads of kVisionHead values: FP16 q, k, v [n][heads * kVisionHead], FP32 scores
/// and sums, FP16 weights relative to the largest so far, BF16 out [n][heads * kVisionHead].
void v_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, uint16_t* out, void* stream);
/// silu(gate) * up to BF16 [rows][f]; gu [rows][2 * f] has eight gates, then their eight values, and so on.
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

}  // namespace qwada::models::mistral5
