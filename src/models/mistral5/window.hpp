// src/models/mistral5/window.hpp - the decode windows of every slot: all slots' caches and states in one range each, a window
// over rows of several conversations replayed from a CUDA graph per shape, and the MTP block's drafts for several of them.
// Adapted from Basalt.
//
// A row's result does not depend on the other rows of its call. A window does not write the DeltaProduct states: it reads a
// slot's kept state and leaves the one after its last row beside it, with its rows' inputs; the next call, whose position says
// how many rows were kept, moves the kept state on by those rows (settle). A table on the card names each row's slot, so the
// graphs serve any slots.
#pragma once

#include "models/mistral5/cells.hpp"
#include "models/mistral5/draft_vocab.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "qwada/core/graph.hpp"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

/// The forward's scratch for `R` rows.
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][the widest input projection]
    float *ab = nullptr, *go = nullptr, *gn = nullptr;          // [R][heads * (1 + n)], [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;   // [2][pairs]: the groups' up rows and down rows
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // [R][context]
    int32_t* sel = nullptr;                                     // [R][top_k]
    void* attn_scr = nullptr;
    void* top_scr = nullptr;
};

/// A call's rows, on the card.
struct alignas(16) RowTable {
    int32_t tok[kRows], pos[kRows];
    int32_t first[kRows];                 ///< the cell of position 0 of the row's slot
    int32_t at[kRows];                    ///< slot * kRows + the row's place in its slot's window
    int32_t tap[kRows];                   ///< the row's place in the tap
    int32_t from[kRuns], to[kRuns];       ///< settling: the tap rows of the last kept states and where they go (-1: none)
    RowRun runs[kRuns];
    RowTile tiles[kRows];
};
/// A chain of drafts for several slots, on the card.
struct alignas(16) DraftTable {
    int32_t pos[kMaxDrafts][kRuns];
    int32_t tok[1 + kMaxDrafts][kRuns];   ///< the anchors, then the picks
    float prob[kMaxDrafts][kRuns];
    int32_t first[kRuns], from[kRuns];    ///< as RowTable's first; the tap row of the state before the anchor
    RowTile tiles[kRuns];
};

/// Where a slot's conversation stands.
struct SlotState {
    int id = 0;
    int64_t win_pos = 0;                  ///< the last window's first position and rows (0 rows: settled)
    int win_rows = 0;
    std::vector<int32_t> win_tok = {};
    int64_t mtp_next = 0;                 ///< the MTP's caches hold the positions before it
    bool stale = false;                   ///< a failed call left the state unknown
};

/// One slot's part of a window.
struct Lane {
    SlotState* s = nullptr;
    const int32_t* tokens = nullptr;
    int rows = 0;
    int64_t pos = 0;
    const float* embeddings = nullptr;    ///< [rows][n_embd] in place of the tokens'; only for a window of one lane
};

constexpr int kStage = 4;   ///< pinned staging slots for the calls' row tables

class Windows {
public:
    explicit Windows(const Mistral5Model& m) : m_(m), g_(m.geo()) {}
    ~Windows();
    bool init(int slots, std::string& err);

    /// A free slot, or -1.
    int take_slot();
    void free_slot(int slot);

    /// Moves the slots on to the positions `pos` of their lanes: the last windows' kept rows into the kept states, and the MTP
    /// block's caches of the positions whose next token is now known.
    bool settle(const Lane* lanes, int n, std::string& err);
    /// A window over settled lanes, at most kRows rows in all: the head over the last `head` rows, into logits() from row 0.
    bool forward(const Lane* lanes, int n, int head, std::string& err);

    /// A lane's drafts: `tokens` its anchor, at `pos`.
    /// Starts at most `n` drafts for each of the settled lanes (at most kRuns).
    bool draft_begin(const Lane* lanes, int n_lanes, int n, std::string& err);
    /// Waits for them; lane i's draft j is drafted().tok[1 + j][i].
    bool draft_end(std::string& err);
    const DraftTable& drafted() const { return *dt_h_; }

    // ---- a slot's own memory
    size_t gs_floats() const { return gs_floats_; }
    size_t gconv_floats() const { return gconv_floats_; }
    float* gs(int slot) const { return gs_ + (size_t) slot * gs_floats_; }
    float* gconv(int slot) const { return gconv_ + (size_t) slot * gconv_floats_; }
    /// The state of the row before mtp_next, then the last window's rows' final normed states: [1 + kRows][E].
    float* tap(int slot) const { return tap_ + (size_t) slot * (1 + kRows) * g_.n_embd; }
    /// Position p's key/value rows of a slot: values(slot) + p * value_bytes(); its indexer keys: keys(slot) + p * key_bytes().
    uint8_t* values(int slot) const { return cells_.values() + first_cell(slot) * cells_.value_bytes(); }
    uint8_t* keys(int slot) const { return cells_.keys() + first_cell(slot) * cells_.key_bytes(); }
    int64_t value_bytes() const { return cells_.value_bytes(); }
    int64_t key_bytes() const { return cells_.key_bytes(); }
    /// The sparse attention layers' caches of a slot, and the MTP block's last.
    std::vector<SdsaCache> caches(int slot) const;

    // window_cells.cpp: the VRAM behind the slots' cells, taken from the experts' copies as conversations grow, and the cells
    // that wait in pinned RAM instead (--kv-resident, --kv-ram-mib)
    /// Whether the slot's conversation can hold `positions` (`ok`), which are backed then. What the slots hold past their
    /// conversations goes first, then rows go to RAM, then the slot's new rows lie there from the start.
    bool room(int slot, int64_t positions, bool& ok, std::string& err);
    /// The slot's conversation is gone, and its cells with it.
    bool release(int slot, std::string& err);
    /// Before a read of `rows` rows in passes, of `all` the prompts still have, that ends at position `last`: the other slots'
    /// rows go to RAM until the readers' own fit in VRAM and the copies can lend what the longest passes take. First what
    /// any slot holds past its conversation goes back, then go the rows whose place is there, then any of a slot that does not
    /// decode (`busy`: those that do), and before a read of several passes its keys.
    bool make_way(const std::vector<int>& readers, int64_t rows, int64_t all, int64_t last, const std::vector<int>& busy, std::string& err);
    /// Then, for a slot that reads `rows` rows from position `pos` on: its rows the read uses most come back to VRAM.
    bool bring(int slot, int64_t pos, int64_t rows, std::string& err);
    /// Copies to or from cells, on `stream` or at once without one.
    bool copy_cells(void* to, const void* from, size_t n, cudaStream_t stream = nullptr) const { return cells_.copy(to, from, n, stream); }
    /// The slot's conversation will hold `positions`: they are backed from now on, and what it holds past them goes back
    /// beside the next windows. Its keys come back from RAM.
    bool hold(int slot, int64_t positions, std::string& err);
    /// The slots that decode lately, but `reader`, can go on for `rows` positions beside a read, when nothing may move, unless
    /// there is no room for them.
    bool ahead(int reader, int64_t rows, std::string& err);
    /// Whether they still can, for a window each.
    bool beside(int reader) const;
    /// Between requests: the experts' copies give their VRAM to the driver, or have it back.
    bool set_low(bool low, std::string& err);
    /// While `still`, no cells move: some of the experts' copies are lent.
    void keep_still(bool still) { still_ = still; }

    cudaStream_t stream() const { return stream_; }
    PromptPath& prompt() { return *prompt_; }
    DraftVocab& vocab() { return vocab_; }
    float* logits() const { return logits_; }        ///< [kRows][V] the last window's
    int32_t* picks() const { return pick_; }         ///< [kRows]
    int32_t* picks_host() const { return pick_h_; }
    float* bias_row() const { return bias_row_; }    ///< [V] a redraw's bias
    uint64_t serial() const { return serial_; }      ///< the last window's number: whose logits they are
    int64_t lookups() const { return lookups_; }

private:
    /// Launch sequences by their shape: the first run goes direct, the second is captured.
    struct Graphs {
        std::map<uint64_t, std::vector<core::CapturedGraph>> parts;
        std::set<uint64_t> direct;
    };
    /// A call's shape: what its launches depend on beside the row table.
    struct Shape {
        int rows = 0, runs = 0, tiles = 0;
        int64_t keys = 0;
        bool embedded = false;            // the rows' embeddings are in w_.hn
    };

    bool check(std::string& err);
    int64_t keys_of(int64_t last) const;
    /// Runs `launches` (launches on cur_ only) through its graphs. It may call its argument to end one graph and begin the
    /// next: the first runs while the rest is being submitted.
    bool run(Graphs& g, uint64_t key, const std::function<void(const std::function<void()>&)>& launches, std::string& err);
    bool settle_some(const Lane* const* lanes, int n, std::string& err);
    /// The next call's host table; stage() sends it.
    RowTable& table();
    void stage();

    // window_cells.cpp
    int64_t first_cell(int slot) const { return slot * cells_.stride(); }
    bool lately(int slot) const { return seen_[(size_t) slot] > 0 && serial_ - seen_[(size_t) slot] < (uint64_t) slots_; }
    bool still() const { return still_ || (prompt_ && prompt_->open()); }
    bool reach(int slot, int64_t positions, std::string& err);
    bool move_cells(int slot, int64_t positions, std::string& err, size_t ram = 0);
    bool change(uint64_t takes, uint64_t gives, const std::function<bool(core::vmm::Transfer&)>& f, std::string& err);
    bool cells_out(int slot, Cells::Kind k, const std::vector<size_t>& which, std::string& err);
    bool cells_in(int slot, Cells::Kind k, const std::vector<size_t>& which, size_t kept, std::string& err);
    bool keys_in(int slot, std::string& err);
    size_t ram_free() const;
    size_t owed() const;
    std::vector<size_t> on_card(int slot, Cells::Kind k, size_t end, size_t most) const;
    size_t to_ram_before(int slot) const;
    size_t rows_within(int slot) const;
    size_t ram_within(int slot) const;
    size_t spare() const;
    bool trim(int slot, std::string& err);
    bool make_room(size_t need, std::string& err);
    bool tidy(std::string& err);

    // window_blocks.cpp: launches on cur_
    void window(const Shape& s, int head, const std::function<void()>& cut);
    void quantize(const float* x, void* xq, int64_t K, int rows);
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantized = false);
    void bf16(const Bf16& m, const float* x, int rows, float* y, int64_t ld_y);
    void gdp(Work& w, const BlockWeights& b, const Shape& s);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, const RowCells& at,
                   bool keys_only, bool quantized);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, const RowCells& at,
              int64_t keys, float* out, bool quantized);
    void moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_own(Work& w, const MoeWeights& mw, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out);
    void shared_expert(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out, bool quantized);

    // window_draft.cpp
    void mtp_history(int rows);
    void draft_chain(int n, int rows, int64_t keys);

    const Mistral5Model& m_;
    const Geometry& g_;
    int slots_ = 0;
    std::vector<bool> taken_;
    cudaStream_t stream_ = nullptr, cur_ = nullptr;
    /// A block's routed experts run here beside its mixer and shared expert: forked after the block's reads, joined before
    /// their merge.
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ = nullptr, join_ = nullptr;
    void *block_ = nullptr, *pinned_ = nullptr;
    std::unique_ptr<PromptPath> prompt_;
    DraftVocab vocab_;
    Work w_;
    RowTable *rt_ = nullptr, *rt_h_ = nullptr;   // the pinned tables [kStage]
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    // the drafter's chain, a row a slot
    Work dw_;
    float *cat_ = nullptr, *x_ = nullptr, *res_ = nullptr, *lo_ = nullptr, *hi_ = nullptr;
    void* pick_scr_ = nullptr;
    DraftTable *dt_ = nullptr, *dt_h_ = nullptr;
    Cells cells_;
    bool still_ = false;
    static constexpr size_t kSwap = 64;          // granules of pinned RAM that only keys and rows changing places use
    size_t swap_ = kSwap;
    std::vector<int64_t> want_, end_;            // [slot] the positions its conversation holds or will, and those of its last window
    std::vector<uint64_t> seen_, used_;          // [slot] that window's number, and the last one's when the slot was in use
    int64_t resident_ = 0;                       // the newest positions of a conversation in use that stay in VRAM (0: all)
    // every slot's: the kept DeltaProduct states ([slot][layer][heads][V][K]), a window's after its last row, the
    // convolution histories ([slot][layer][conv - 1][conv_cols]), and by layer the windows' rows' inputs, convolutions and
    // decays ([layer][slots * kRows][...])
    std::vector<SdsaCache> caches_;              // slot 0's, the MTP block's last
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0, gconv_floats_ = 0;    // a slot's
    float* tap_ = nullptr;
    float *logits_ = nullptr, *bias_row_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr;
    uint64_t serial_ = 0;
    int64_t lookups_ = 0;
    Graphs windows_, settles_, drafts_;
};

}  // namespace qwada::models::mistral5
