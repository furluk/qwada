// src/models/mistral5/prompt.hpp - long reads: a pass runs up to kPassRows rows in chunks of up to kMaxChunk block by block, the
// products on the tensor cores, so every chunk of the pass shares a layer's experts. Those without a VRAM copy are copied in
// two layers ahead. A read of one chunk waits for each layer's routing instead: the experts it chose and the card lacks are
// copied in, or computed by the CPU when few rows chose them. Until the routing is known, the experts it will most likely
// choose are copied in. The buffers and that staging lie in slots the experts' VRAM
// copies lend while prompts are read. The scheme is Basalt's. A pass that copies every expert in works on a stream of its own, so
// windows of other conversations run beside it.
//
// What a prompt chose decides which experts hold the VRAM copies after it: a read of one chunk copies an expert right into the
// slot of one worth less.
//
// A chunk may hold the rows of several conversations: the products and the experts take them all at once, and what reads other
// rows - the DeltaProduct, the attention, the MTP block - each conversation's in turn.
//
// The dense products take their MXFP8 weights widened to BF16 (exact) and the inputs rounded to BF16; the BF16 matrices take
// the inputs as two BF16 halves; the routed experts round as the decode path's do.
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qwada::models::mistral5 {

struct Bump;

/// The conversation a pass reads for.
struct PromptState {
    float *gs = nullptr, *gconv = nullptr;   ///< the DeltaProduct states and convolution histories, moved on in place
    const SdsaCache* caches = nullptr;       ///< [sparse attention layer]
    const SdsaCache* mtp = nullptr;          ///< the MTP block's (null: no drafting)
    float* h_last = nullptr;                 ///< [n_embd] the final state of the row before the pass, then of its last row
};

/// A conversation's rows of a pass.
struct PromptPart {
    const PromptState* st = nullptr;
    const int32_t* tokens = nullptr;
    int rows = 0;
    int64_t pos = 0;
    bool before = false;                     ///< the MTP's caches still lack the row before `pos`
};

struct PromptPass {
    const PromptPart* parts = nullptr;
    int n_parts = 1;                         ///< more than one: a pass of one chunk, their rows one after another
    const float* embeddings = nullptr;       ///< [rows][n_embd] in place of the tokens' (null: theirs)
    int rows = 0, chunks = 1;                ///< of all parts; the chunks split the rows evenly
    bool follows = false;                    ///< another pass comes right after this one
    int mark = 0;                            ///< one part: the state before this row is kept as well (0: none)
    /// Between blocks, with the share of the pass the card has finished; `failed` stops the pass (its rows are not in). Windows
    /// of other conversations may run there when the CPU has experts of its own; `waiting`: while the card goes on with the pass.
    std::function<model::Beside(double, bool waiting)> step;
};

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384, kMinChunk = 512, kPassRows = 32768;
    static constexpr int kMaxChosen = 8192;     ///< the longest read that takes only the experts it chose
    static constexpr int kLeastChunk = 4096;    ///< a pass is shortened before its chunks get shorter than this
    static constexpr int kMaxPass = kPassRows / kLeastChunk;
    static constexpr int kMaxParts = 16;
    static constexpr int kAhead = 3;            ///< the blocks launched ahead of the card at most
    static constexpr int kMarkRows = 128;       ///< a mark lies a multiple of these rows into its chunk
    static constexpr int kMarkFrom = 4096;      ///< buffers for fewer rows keep no mark
    static constexpr int64_t kKeyStep = 1024;   ///< the keys' bound of a chunk is a multiple of it

    explicit PromptPath(const Mistral5Model& m) : m_(m), g_(m.geo()) {}
    ~PromptPath();
    PromptPath(const PromptPath&) = delete;
    PromptPath& operator=(const PromptPath&) = delete;
    bool init(cudaStream_t windows, std::string& err);

    /// Opens the buffers for a read of `rows` rows of a prompt that ends at position `last`, unless they are open and serve it.
    /// `room` false: the copies cannot lend enough.
    bool begin(int64_t rows, int64_t last, bool& room, std::string& err);
    /// The experts' slots a read of one chunk needs at any position.
    int64_t least_slots();
    /// Those with which such a read runs in the longest passes. Not while the buffers are open.
    int64_t most_slots(int64_t rows, int64_t last);
    /// Whether the open buffers serve such a read.
    bool serves(int64_t rows, int64_t last) const;
    /// Whether more room gave a read of `rows` rows longer passes or chunks than these buffers do.
    bool short_of(int64_t rows) const;
    /// Gives the slots back: before anything decodes. Inside a pass (a window of another conversation in step()) they stay lent.
    bool end(std::string& err);
    bool open() const { return open_; }
    int chunk_rows() const { return R_; }
    int pass_chunks() const { return S_; }

    /// The passes from here on come after what the windows' stream holds now.
    bool follow();
    /// Waits for the passes.
    bool wait() { return cudaStreamSynchronize(st_) == cudaSuccess; }

    /// Reads a pass of at most pass_chunks() chunks of at most chunk_rows() rows. `stopped`: step() ended it.
    bool pass(const PromptPass& p, bool& stopped, std::string& err);
    /// The mark a pass of `rows` rows in `chunks` chunks would take for `row`, at most that one (0: none).
    int mark_at(int rows, int chunks, int row) const;
    /// The last mark's state to the host, laid out as save_running() does. Before end().
    bool read_mark(uint8_t* host);

private:
    /// A conversation's rows of a chunk: from `at` on, at the positions from pos0 on.
    struct Run {
        const PromptState* st = nullptr;
        int at = 0, rows = 0;
        int64_t pos0 = 0;
        bool before = false;                 // PromptPart's, or a chunk of the pass came before
        const int32_t* pos = nullptr;        // [1 + rows]: the position before the first row first
    };
    /// A chunk's own buffers; everything else is shared by the chunks of a pass.
    struct Chunk {
        float* streams = nullptr;            // [R][kStreams][E]
        float *xa = nullptr, *xr = nullptr;  // [R][E]: the block's inputs of the mixer and of the experts or the MLP
        int32_t *tokens = nullptr, *pos = nullptr;   // [R], [R + kMaxParts]
        int rows = 0, at = 0;                // at: its first row in the pass
        int mark = 0;                        // the pass's, in this chunk's rows
        std::vector<Run> runs;
    };
    // the sublayers' scratch, one range: a sublayer's own layout at a time
    struct GdpBuf {
        float *proj = nullptr, *ab = nullptr, *conv = nullptr, *go = nullptr;
        uint16_t* gn = nullptr;
    };
    struct SdsaBuf {
        uint16_t *hi = nullptr, *lo = nullptr;
        float *cat = nullptr, *proj = nullptr, *kw = nullptr, *xln = nullptr, *iq = nullptr, *qf = nullptr, *qw = nullptr, *att = nullptr;
        int32_t* sel = nullptr;
        void* select = nullptr;              // the rest of the range
    };
    struct MoeBuf {
        uint16_t *hi = nullptr, *lo = nullptr;
        float *rlog = nullptr, *lat = nullptr, *rw = nullptr, *rows = nullptr;
        int32_t *ids = nullptr, *pair = nullptr, *tok = nullptr;
        void *act = nullptr, *group = nullptr, *hidden = nullptr;
    };
    struct MlpBuf {
        float* v = nullptr;
        uint16_t* h = nullptr;
    };
    /// The first shape begin() tries: chunks a pass and rows a chunk.
    static void longest(int64_t rows, int& R, int& S);
    void lay(GdpBuf& b, Bump& a, int64_t R) const;
    void lay(SdsaBuf& b, Bump& a, int64_t R) const;
    void lay(MoeBuf& b, Bump& a, int64_t R) const;
    void lay(MlpBuf& b, Bump& a, int64_t R) const;
    void lay_all(Bump& a, int R, int S, int off);
    int64_t bytes(int R, int S, int off);

    Halves halves(float* x) const { return {reinterpret_cast<uint16_t*>(x), reinterpret_cast<uint16_t*>(x) + (int64_t) R_ * g_.n_embd}; }

    // prompt.cpp: the products and the staging
    const uint16_t* widened(const Mx8& m);
    void gemm(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y, bool add);
    void product(const Bf16& m, const Halves& x, int rows, float* y, int64_t ld_y);
    void product(const Mx8& m, const uint16_t* x, int rows, float* y);
    void issue(int layer);
    void start();

    // prompt_blocks.cpp
    void step(const Chunk& c, const Ports* to, const float* update2, std::span<const StreamRead> reads);
    StreamRead ffn_read(const BlockWeights& b, const Chunk& c) const;
    std::vector<StreamRead> first_reads(const BlockWeights& b, const Chunk& c) const;
    void block(const BlockWeights& b, const BlockWeights* next, Chunk& c, bool last, bool follows);
    size_t state_floats() const { return (size_t) g_.gdp.heads * kGdpV * kGdpK; }
    size_t history_floats() const { return (size_t) (g_.gdp.conv - 1) * g_.gdp.conv_cols(); }
    size_t mark_floats() const { return (size_t) g_.gdp_layers() * (state_floats() + history_floats()) + (m_.mtp() ? (size_t) g_.n_embd : 0); }
    void keep(float* to, const float* from, size_t floats) { cudaMemcpyAsync(to, from, floats * 4, cudaMemcpyDeviceToDevice, st_); }
    void gdp_scan_marked(const Chunk& c, int layer, const float* conv, float* ab, int64_t ld_ab, float* state, float* out);
    void gdp(const BlockWeights& b, const Chunk& c);
    void sdsa_products(const SdsaWeights& s, const SdsaBuf& b, const float* x, int rows, bool keys_only);
    void sdsa_keys(const SdsaWeights& s, const SdsaCache& c, const SdsaBuf& b, int at, int rows, const int32_t* pos, bool keys_only);
    void sdsa(const BlockWeights& b, const Chunk& c);
    MoeBuf moe_buf() const;
    void moe_route(const MoeWeights& mw, const MoeBuf& w, int rows);
    void moe_experts(const MoeBuf& w, const unsigned long long* blobs, int64_t pairs);
    void moe_sum(const MoeWeights& mw, const MoeBuf& w, int rows);
    void moe_ahead(const MoeWeights& mw, int rows, bool last, bool follows);
    void guess(int layer);
    void guess_more(int more);
    void guess_on();
    int guesses_due();
    void moe_chosen(const MoeWeights& mw, int rows);
    void mlp(const Mx8& up, const Mx8& down, int rows);
    void finish(Chunk& c);

    const Mistral5Model& m_;
    const Geometry& g_;
    // A read that takes only the experts it chose (chosen_) works on the windows' stream: it copies experts into slots they may
    // use, and shares the CPU's threads with them. Any other has its own, and the windows run beside it.
    cudaStream_t windows_ = nullptr, own_ = nullptr, st_ = nullptr, copy_ = nullptr;
    void* blas_ = nullptr;                   // cublasHandle_t
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr, ran_[kAhead] = {}, before_ = nullptr;
    int32_t* io_h_ = nullptr;                // pinned: a pass's tokens and positions
    bool open_ = false, passing_ = false, ahead_ = false;      // ahead_: the next pass's first two layers are being copied in
    int R_ = 0, S_ = 0;
    int64_t last_ = 0, least_ = 0;           // last_: the positions a read may reach
    Chunk chunks_[kMaxPass];
    // the mixer's and the experts' inputs; where only products take them, as the halves of their rows, one after the other
    float *xa_ = nullptr, *xr_ = nullptr;    // the running chunk's
    float *routed_ = nullptr, *upd_ = nullptr;   // [R][E], upd_ with a row before it
    uint16_t* wide_ = nullptr;               // a block's MXFP8 matrices widened
    uint64_t wide_values_ = 0, wide_used_ = 0;
    std::vector<std::pair<const uint8_t*, const uint16_t*>> wide_at_;
    void* blas_ws_ = nullptr;
    // a read of one chunk (chosen_): each layer's choices and expert inputs come to the host, and the CPU's rows go back
    static constexpr int kCpuPairs = 4096, kRounds = 9;
    bool chosen_ = false;
    uint8_t* moe_scratch_ = nullptr;         // the experts' scratch, beside the mixer's
    unsigned long long* round_blobs_ = nullptr;   // [2][n_expert]: the experts' halves
    void* pinned_ = nullptr;
    int32_t *ids_h_ = nullptr, *cpu_pair_ = nullptr;   // [kMaxChosen * k], [kCpuPairs]
    float *lat_h_ = nullptr, *cpu_rows_ = nullptr;     // [kMaxChosen][n_latent], [kCpuPairs][n_latent]
    int32_t* counts_h_ = nullptr;            // [n_moe][n_expert] how often a longer read's last chunk chose each expert
    std::vector<int32_t> cpu_row_;           // [kCpuPairs] the CPU's rows
    std::vector<int> counted_;               // [n_moe] that chunk's rows
    unsigned long long* blobs_h_ = nullptr;  // [kRounds][2][n_expert]
    cudaEvent_t chose_ = nullptr, copy_from_ = nullptr, copy_to_ = nullptr;
    int timed_copies_ = 0;                   // the copies between copy_from_ and copy_to_
    double copy_ms_ = 0.07, cpu_ms_ = 0.17;  // a half's copy, and the CPU's time for one of few rows, as last measured
    unsigned long long* blobs_ = nullptr;    // [n_moe][2][n_expert] VRAM addresses
    float* mark_ = nullptr;                  // the state at the last mark: the recurrence's, the histories, the final state
    cudaEvent_t marked_ = nullptr;
    uint8_t* scratch_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    uint8_t* staging_ = nullptr;             // [2][stage_n_] halves
    int stage_n_ = 0;
    struct Copy {
        const uint8_t* from;
        int at, n;                           // halves, the first one's place in the layer's staging
    };
    // chosen_: the next layer's likely halves, copied in before its choices are known; the layers take turns in the two parts
    uint8_t* guess_ = nullptr;               // [2][guess_n_] halves
    int guess_n_ = 0, guess_layer_ = 0, guessed_n_ = 0, landed_ = 0;
    static constexpr int kGuessBatch = 4, kGuesses = 128;
    std::vector<int> likely_;
    std::vector<int32_t> guess_at_;          // [n_expert][2] a half's place in its layer's part, -1
    cudaEvent_t guessed_[kGuesses / kGuessBatch] = {}, guess_used_[2] = {};
    std::vector<std::vector<Copy>> copies_;  // [MoE layer]
};

}  // namespace qwada::models::mistral5
