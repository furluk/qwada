// src/models/mistral5/experts.hpp - the routed experts: every one in page-locked RAM, copies of the most used in VRAM, and
// the thread that computes the others on the CPU when a decode window rings for them.
#pragma once

#include "models/mistral5/pack.hpp"
#include "qwada/kernels/cpu/pool.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

struct ExpertOptions {
    int pool_workers = 0;             ///< 0: the machine's cores less the serving thread's
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    std::string profile;              ///< the routing order that decides which experts get a VRAM copy (empty: by index)
    int slots = 0;                    ///< VRAM copies over all layers (0 or less: what the free memory holds)
    int64_t reserve_bytes = 0;        ///< VRAM left free beside them (negative: as much past the free figure)
};

class Experts {
public:
    Experts();
    ~Experts();
    Experts(const Experts&) = delete;
    Experts& operator=(const Experts&) = delete;

    /// Reads the experts of layers [0, pack.experts.size()) into RAM.
    bool load(const std::string& path, const Pack& pack, const ExpertOptions& o, std::string& err);
    /// Takes the VRAM copies and starts the CPU's thread; a second call does nothing. `draft_layer`: the layer whose experts
    /// are all copied first (the drafter's, which never waits for the CPU), or -1.
    bool place(int draft_layer, std::string& err);

    int64_t slots() const;
    /// Whether some expert of `layer` has no VRAM copy.
    bool off_card(int layer) const;
    /// The layer's table on the card: each expert's VRAM address, 0 without a copy.
    const unsigned long long* table(int layer) const;

    // ---- the slots a long prompt borrows: the last ones, which hold the least used experts; the streams idle
    int64_t blob_bytes() const;
    /// The slots that can be lent (not the drafter's), and the most experts of a layer without a copy while `slots` are.
    int64_t lendable() const;
    int most_off(int64_t slots) const;
    /// Lends the last `slots` slots, one range from the address returned. Until restore() no window may run.
    uint8_t* lend(int64_t slots);
    bool restore(std::string& err);
    /// Expert e's blob: its VRAM copy (null without one or while it is lent), and its place in RAM.
    const uint8_t* copy(int layer, int e) const;
    const uint8_t* host(int layer, int e) const;
    /// Pairs [first, first + n) of a list belong to expert e.
    struct Share {
        int e = 0, first = 0, n = 0;
    };
    /// Whether the CPU can compute experts (it cannot when every one has a VRAM copy).
    bool has_cpu() const;
    /// On the CPU, between windows: pair i of `shares` takes row rows[i] of x [n_rows][width] into row i of `out`.
    void compute(int layer, const std::vector<Share>& shares, const int32_t* rows, int n_rows, const float* x, float* out);

    /// On `stream`: the pairs without a VRAM copy go to the CPU (x: the rows' latent inputs), and come back into their rows
    /// of `out` in merge(). `wait` false (the drafter): nothing was rung and those pairs are zero.
    void ring(int layer, int rows, const float* x, const int32_t* ids, void* stream);
    void merge(int layer, int rows, const int32_t* ids, float* out, bool wait, void* stream);
    /// Before a window's launches: the CPU's thread stops napping.
    void wake();
    /// Whether the CPU's thread failed; its reason in `err`.
    bool failed(std::string& err) const;
    /// The pairs the CPU computed so far.
    int64_t cpu_pairs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwada::models::mistral5
