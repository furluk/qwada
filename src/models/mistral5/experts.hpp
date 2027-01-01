// src/models/mistral5/experts.hpp - the routed experts: every one in page-locked RAM, copies of what the recent rows used most in
// VRAM, and the thread that computes the rest on the CPU when a decode window rings for it.
//
// A blob's halves, its up rows and its down rows, have VRAM copies of their own, a slot each. The load puts the up rows in
// units and the down rows by columns. Most hidden values are zero, so the CPU reads few of the columns and VRAM serves better
// holding the up rows of more experts: without its down half there, the card hands an expert's hidden values to the CPU.
#pragma once

#include "models/mistral5/pack.hpp"
#include "models/mistral5/placement.hpp"
#include "qwada/core/vmm.hpp"
#include "qwada/kernels/cpu/pool.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

struct ExpertOptions {
    int pool_workers = 0;             ///< 0: the machine's cores less the serving thread's
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    std::string profile;              ///< the routing order that decides which experts start with a VRAM copy (empty: by index)
    int slots = 0;                    ///< VRAM copies over all layers, in whole experts (0 or less: what the free memory holds)
    bool elastic = false;             ///< the slots' cells may take VRAM from the copies (give_up)
    int64_t reserve_bytes = 0;        ///< VRAM left free beside them (negative: as much past the free figure)
    bool frozen = false;              ///< diagnostic: the experts that start with a copy keep it
};

class Experts {
public:
    static constexpr int kParts = 2;   ///< a blob's halves: 0 the up rows, 1 the down rows

    Experts();
    ~Experts();
    Experts(const Experts&) = delete;
    Experts& operator=(const Experts&) = delete;

    /// Reads the experts of layers [0, pack.experts.size()) into RAM.
    bool load(const std::string& path, const Pack& pack, const ExpertOptions& o, std::string& err);
    /// Takes the VRAM copies and starts the CPU's thread; a second call does nothing. `draft_layer`: the layer whose experts
    /// are all copied first (the drafter's, which never waits for the CPU), or -1.
    bool place(int draft_layer, std::string& err);

    /// The VRAM slots, of slot_bytes() each: half an expert.
    int64_t slots() const;
    int64_t slot_bytes() const;
    /// Whether some expert of `layer` lacks a VRAM copy.
    bool off_card(int layer) const;
    /// The layer's table on the card [kParts][n_expert]: the halves' VRAM addresses, 0 without a copy; without its up half an
    /// expert has no down half there.
    const unsigned long long* table(int layer) const;

    // ---- the copies follow the routing. Between calls, the streams idle:
    /// Counts the rows of the windows since the last call; the copies that arrived meanwhile take their places.
    void turn();
    /// Before a window's launches: the CPU's thread stops napping, and the card's table is brought up to date on `stream`.
    void ready(void* stream);
    /// Beside a window: starts copying in the next experts, unless copies are still on their way.
    void bring_in();
    /// A prompt's rows chose expert e counts[e] times.
    void saw(int layer, const int32_t* counts, int rows);
    /// Up to `most` halves of `layer` without a VRAM copy that its next rows need most likely: e kParts + part.
    std::vector<int> likely(int layer, int most) const;
    /// The layer's VRAM copies of experts counts[] has no row for, the worst first.
    Placement::Holders holders(int layer, const int32_t* counts) const;
    /// The VRAM slot of the next of `holders`, for the caller to copy half `part` of expert e into; null when all are worth more.
    uint8_t* claim(int layer, int e, int part, Placement::Holders& holders);

    // ---- the VRAM the slots' cells take from the copies and give back, by granules; nothing is lent, no window is running
    /// What give_up() can take now (without copies yet, the driver has the VRAM: no limit).
    uint64_t spare(int64_t least) const;
    /// `bytes` of the copies' VRAM into `pages`, their least used experts losing theirs. False with `err` when that leaves
    /// fewer than `least` slots, and nothing has changed.
    bool give_up(uint64_t bytes, int64_t least, core::vmm::Transfer& pages, std::string& err);
    /// What give_up() took and `pages` holds goes back behind the copies, filled again beside the next windows.
    bool take_back(core::vmm::Transfer& pages, std::string& err);

    /// Between requests: what give_up() can take goes back to the driver, or comes back with experts in it, less what other
    /// programs have taken since.
    bool set_low(bool low, int64_t least, std::string& err);

    // ---- the slots a prompt borrows, the last ones; the streams idle
    /// The slots that can be lent (not the drafter's), and the most halves of a layer without a copy while `slots` are.
    int64_t lendable() const;
    int most_off(int64_t slots) const;
    /// Waits for the copies on their way.
    bool settle(std::string& err);
    /// Lends the last `slots` slots, one range from the address returned; their experts lose their copies. Until restore() no
    /// expert moves, and a window may run only when has_cpu(). The slots are filled again beside the next windows.
    uint8_t* lend(int64_t slots);
    bool restore(std::string& err);
    /// Expert e's VRAM copy of a half (null without one or while it is lent), and its blob in RAM.
    const uint8_t* copy(int layer, int e, int part) const;
    const uint8_t* host(int layer, int e) const;
    /// Its down rows, by columns (kernels/cpu/mxfp4_cols.hpp).
    const uint8_t* columns(int layer, int e) const;
    /// Pairs [first, first + n) of a list belong to expert e.
    struct Share {
        int e = 0, first = 0, n = 0;
    };
    /// Whether the CPU can compute experts (it cannot when every one has a VRAM copy).
    bool has_cpu() const;
    /// The CPU's pool (null: no expert is without a VRAM copy), and the format of the blobs it computes.
    kernels::cpu::ExpertPool* pool() const;
    const kernels::cpu::NativeFmt& format() const;
    /// On the CPU, between windows: pair i of `shares` takes row rows[i] of x [n_rows][width] into row i of `out`.
    /// The pool's threads work from start() on, the caller joins them in finish(); the arrays stay as they are until then.
    void start(int layer, const std::vector<Share>& shares, const int32_t* rows, int n_rows, const float* x, float* out);
    void finish();

    /// On `stream`: the pairs without a whole VRAM copy go to the CPU (x: the rows' latent inputs), and come back into their rows
    /// of `out` in merge(). hidden(), after the card's up rows of the same pairs: what it hands over of those without a down
    /// half (moe_hidden). `wait` false (the drafter): nothing was rung and those pairs are zero.
    void ring(int layer, int rows, const float* x, const int32_t* ids, void* stream);
    void hidden(const unsigned long long* down, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const void* rows,
                void* stream);
    void merge(int layer, int rows, const int32_t* ids, float* out, bool wait, void* stream);
    /// Whether the CPU's thread failed; its reason in `err`.
    bool failed(std::string& err) const;
    /// The pairs whose up rows the CPU computed so far.
    int64_t cpu_pairs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwada::models::mistral5
