// include/qwada/kernels/cpu/pool.hpp - the CPU expert pool.
//
// A layer runs TEN experts against ONE activation, and the expert kernel is DRAM-bound, tracking core count almost
// exactly.  So the pool's job is not to be clever - it is to keep every physical core reading expert bytes for the
// whole layer, and to be cheap enough that ten dispatches per layer cost less than one expert.
//
// WHY A FLAT BATCH AND NOT A RING.  A lock-free SPMC ring is what you need when jobs arrive while others are still
// being computed.  Here they cannot: the host must SUM all ten outputs before the next layer starts, so a layer is a
// barrier by construction and the queue never holds more than one batch.  A ring would add a wrap-around to get
// wrong and buy nothing. Each list uses a single atomic claim word. With L3 shares the last task of each
// list credits its whole count to the global completion counter.
//
// THE COMPLETION PROTOCOL, because this is where a pool usually goes wrong.  `run()` returns once `done == n`; it
// does not wait for the workers to park again, and the next batch does not wait for them either, because every claim
// carries its batch: `head` is one 64-bit word `epoch | njobs | index`, a claim is a CAS that only succeeds for the
// epoch the worker woke for, and a late worker's claim simply fails.  A worker still in the drain loop of a finished
// batch, or one that wakes late from a sleep, touches nothing of the batch until a claim succeeds, and a claim that
// succeeds belongs to the current batch, whose description the host cannot change until that job's `done` has
// landed.  So a batch ends with its last job, not with its slowest worker's return to the park: a worker the OS
// has descheduled between two claims holds up nobody.
#pragma once

#include "qwada/kernels/cpu/expert.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"
#include "qwada/platform/cpu.hpp"
#include "qwada/platform/memory.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace qwada::kernels::cpu {

/// One expert for the `nt` tokens of a verify window that were routed to it.  Every token's output is bitwise the
/// single-token job's.
struct ExpertJobMulti {
    const uint8_t* blob = nullptr;
    const uint8_t* down_cols = nullptr;   ///< its down rows by columns (mxfp4_cols.hpp), read instead of the blob's; all jobs or none
    int nt = 0;
    const ActQ* act[MAXT] = {};
    float* out[MAXT] = {};
    /// a native pack's activations (the layer's `vec_dot_type`), one per token.
    const void* nact[MAXT] = {};
    /// The quantized intermediates (native_quant_h's), one per token, of an expert whose gate/up rows run elsewhere: only its
    /// down rows run, once the batch's HiddenWait returns. Such jobs follow the batch's others.
    const void* hidden[MAXT] = {};
};

/// Blocks until the `hidden` rows of a batch's jobs are filled; false: they never will be, and the jobs' outputs stay as
/// they are. Any of the pool's threads calls it, also several at once.
struct HiddenWait {
    bool (*wait)(void* ctx) = nullptr;   // null: they are filled before the batch starts
    void* ctx = nullptr;
};

/// The activations a native batch quantizes itself before its gate/up parts read them: token t's input row `x[t]` of
/// `n` floats into its job slot, `nact[t]` (native_quant_act) or `act[t]` (act_quant_any, act_quant_q8_1).  A null row
/// needs none.
struct BatchInputs {
    enum Kind { kNative, kAny, kQ8_1 };
    Kind kind = kNative;
    int n = 0, n_tok = 0;
    const float* x[MAXT] = {};
    void* nact[MAXT] = {};
    ActQ* act[MAXT] = {};
};

/// Contiguous prompt rows. Only the output corresponding to the gate format is written.
struct PromptInputs {
    const NativeFmt& fmt;
    const float* x;
    const char* needed;
    int count;
    uint8_t* nact;
    ActQ* act;
};

/// How worker threads are allocated across physical/logical CPU cores.  `All` uses every core and is the default; the
/// hybrid-aware ones are opt-in (--pool-affinity auto|p-cores).
using PoolAffinity = platform::CpuAffinity;
using CpuTopology = platform::CpuTopology;

using platform::detect_cpu_topology;

/// One logical processor per PHYSICAL core, so a worker is never scheduled onto an SMT sibling of another worker:
/// `hardware_concurrency()/2` workers on logical processors 0..N/2 could put every worker on a sibling pair and halve
/// the useful bandwidth - which shows up as "the CPU path is slower than the model says" with no clue why.
///
/// `skip_first` drops the first core, which is reserved for the host loop.
std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity = PoolAffinity::All);

class ExpertPool {
public:
    /// `n_workers` is the worker count (at least 1); the caller sizes it (see program/auto_plan).  Workers are not pinned (the OS places them) unless `l3_split` pins them, and each owns one `ExpertScratch`, so nothing in the token path allocates.
    ///
    /// The host thread joins the drain: `run()` claims jobs itself instead of spinning on `done_`, so the pool uses
    /// every core.
    ///
    /// `l3_split` on a processor with several L3 caches: every worker runs on one core, the workers spread over the
    /// caches, and row-split batches give each cache a share of every expert's rows to claim first.
    /// Whole experts use one shared queue.
    explicit ExpertPool(int n_workers, PoolAffinity affinity = PoolAffinity::All, bool l3_split = false);
    /// The watchdog's view of the pool: the batch, the counters, every thread's state.
    void diag(std::FILE* f) const;
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    int workers() const { return n_; }
    /// How many of the workers take work.  The rest stay parked and never claim.
    int active_workers() const { return active_.load(std::memory_order_relaxed); }
    /// Change the active worker count live, clamped to 1..workers(); returns the count in effect.  The threads stay as
    /// created.  Host thread only, between batches: it waits for every worker to park first.  Work is split by the
    /// active count, so a given count always cuts the same tasks, and outputs do not depend on the count.
    int set_active_workers(int k);
    bool is_hybrid() const { return topo_.is_hybrid; }
    int p_cores() const { return topo_.p_cores; }
    int p_threads() const { return topo_.p_threads; }
    int e_cores() const { return topo_.e_cores; }
    PoolAffinity affinity() const { return affinity_; }

    /// Finish quantizing all requested rows before publishing any expert jobs that read them.
    void quantize_prompt(const PromptInputs& inputs, bool parallel);
    /// Split experts by rows. With allow_whole, large batches can assign all rows of an expert to one thread.
    void run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool allow_whole = false, HiddenWait hidden = {});
    /// run_split_multi_native in two halves: start publishes the layer's batch, which the workers take while the caller
    /// does other work; finish joins them and returns once every part is done. A layer of more than kMaxSplitMulti
    /// experts runs whole in start. `jobs` and their buffers stay untouched until finish returns. With `inputs` the
    /// threads that take the first parts quantize the jobs' activations, one token each, while the other gate/up parts
    /// prefetch their rows and wait; `inputs` stays untouched until finish returns. Without them, allow_whole as below.
    void start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, const BatchInputs* inputs = nullptr,
                                  bool allow_whole = false);
    void finish_split_multi_native();
    /// The last finished batch's time from its start until its activations were quantized, ms (0 without `inputs`).
    double last_inputs_ms = 0;
    static constexpr int kMaxSplitMulti = 96;
    /// Row-range tasks per thread in each phase of the multi-token paths.  The cores differ in speed, so a thread
    /// that finishes early claims another: the more and smaller the tasks, the shorter the wait for the slowest one
    /// at the end of a phase, until the claim traffic and the short streams cost more than the tail they remove.
    static constexpr int kTasksPerThread = 12;
    static constexpr int kTasksPerThreadAvx2 = 8;   // the native multi-token path on AVX2
    /// Work for the parked workers between batches (not the host thread): `fn(ctx, worker, workers, stop)` runs once
    /// per worker index and must return soon after `stop` reads true.  Returns at once.  The next batch, `idle_stop`
    /// or the destructor raises `stop`, ends the claims and waits for every claimed job to return, so the work never
    /// overlaps a batch; it must not write anything a batch reads.
    using IdleFn = void (*)(void* ctx, int worker, int workers, const std::atomic<bool>& stop);
    void idle_start(IdleFn fn, void* ctx);
    void idle_stop();
    /// The native batches' time shared out by bytes, accumulated ms: gate/up rows, the intermediate quantization, down rows.
    double ms_multi_gu = 0, ms_multi_q = 0, ms_multi_down = 0;
    int64_t multi_bytes = 0;

    /// --decode-timing: where the batches start_split_multi_native starts spend their time, summed until taken.  Per
    /// batch: the setup before its publish and the time from the publish to its last part.  Per thread that took a
    /// part: the time from the publish to its first claim, its gate/up and down parts without their waits, its waits
    /// for the batch's activations and for an expert's intermediate (prefetching meanwhile), and the time from its last
    /// part to the batch's end.  Also every stop of the idle work.
    struct Timeline {
        int64_t batches = 0, threads = 0, experts = 0, bytes = 0, stops = 0;
        double setup_us = 0, wall_us = 0, latest_first_us = 0, stop_us = 0;
        double first_us = 0, gu_us = 0, down_us = 0, inputs_us = 0, ready_us = 0, tail_us = 0;
    };
    /// Host thread only, between batches.
    void set_timeline(bool on) { timeline_on_ = on; }
    Timeline take_timeline();

    /// The L3 shares of a row-split batch (1 without `l3_split`): share `d` of `domains()` covers rows
    /// [domain_row(d, rows), domain_row(d + 1, rows)) of every expert's gate/up rows (rows = n_ff) and down rows
    /// (rows = n_embd).
    int domains() const { return dom_n_; }
    int domain_row(int d, int rows) const { return (int) ((int64_t) rows * d / dom_n_); }
    /// The calling thread's share: a worker's cache, the host's once it finished a native batch, else -1.
    static int thread_domain();
    static constexpr int kMaxDomains = 8;

    /// Total `_mm_pause` iterations spent waiting are not counted - see the note on the
    /// atomics below.  Counting needs a LOCKED read-modify-write in the park loop, which would add to the
    /// contention being measured.
    long long pauses() const { return 0; }

    /// **A PARKED WORKER WAITS THIS LONG, THEN SLEEPS.**  The park spins (see `kYieldEvery`) because a layer's
    /// batches are microseconds apart and a wake-up from the OS costs more than that.  But a wait that never ends
    /// keeps every worker's core at 100% while the engine waits for a request.  Between requests the workers block on
    /// `sleep_cv_`.
    /// NOT only between requests: with most experts in VRAM many layers have no CPU work, so the workers also sleep
    /// mid-request - which the claim protocol above must survive.
    static constexpr std::chrono::milliseconds kSpinBeforeSleep{20};
    /// A parked worker pauses, and yields its core once every this long until the next batch or the sleep: a thread
    /// the OS queued behind it (a worker taken off this core in the middle of its task when the threads outnumber the
    /// cores, or another program's) waits at most this long.  With nothing else runnable the yield returns at once.
    /// Between the yields the spin makes no system call: one per check would draw power the cores still working lack.
    static constexpr std::chrono::microseconds kYieldEvery{50};
    /// A pool wait that sees no completion for this long is a bug; the engine stops with a message instead of
    /// spinning forever, and the server starts it again.
    static constexpr std::chrono::seconds kStall{60};

private:
    void worker(int id);
    void drain(int id, uint32_t epoch);
    void run_phase(int mode, int n_tasks);
    /// Rows [r0, r1) of expert `e` of the native batch: gate/up with SwiGLU into the split buffer, the intermediate's
    /// quantization, and the down projection into the job's outputs.
    void native_gu_range(int e, int r0, int r1);
    void native_quantize(int e);
    /// A down part that finds its expert's intermediate not yet quantized: prefetch its `bytes` of down rows at `p`
    /// while the gate/up parts finish, stopping early once they have.
    void prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const;
    /// A gate/up part of rows [r0, r1) of expert `e` that finds the batch's activations not yet quantized: quantize the
    /// tokens no thread has taken, prefetch its gate and up rows while the others finish, then wait.
    void wait_inputs(int e, int r0, int r1);
    /// Quantize the batch's tokens no thread has taken yet; the last one done opens the gate/up parts.
    void quantize_inputs();
    void native_down_range(int e, int r0, int r1);
    /// Part `part` of expert e's product by columns; the last one done adds the parts up.
    void native_down_columns(int e, int part);
    float* columns_acc(int e, int t, int part) const;
    /// Claim the next job of batch `epoch`, or -1 (that batch is exhausted, or it is not the current one).
    int claim(uint32_t epoch);
    /// Publish the batch whose description the caller has just written: reset `done`, then `head`, then the epoch.
    /// `shares`: a native batch's tasks go to the L3 shares' lists instead of `head`.
    uint32_t begin_batch(int n, bool shares = false);
    /// The host's waits, bounded by `kStall`.
    void wait_parked(const char* what);
    void wait_done(int n);
    /// The wait of a fused batch's down part for its expert's quantized intermediate, bounded the same way.
    void wait_ready(int e);
    /// The batch's `hidden` rows are in; false: given up.
    bool wait_hidden();
    /// After a stall was logged: release the GPU's waits, then stop the process.
    [[noreturn]] static void stalled();
    /// Bump `epoch_`, and wake the workers that went to sleep.  Every publish goes through here.
    void publish();

    int n_ = 0;
    /// Workers with id < active_ take work; written only while every worker is parked, before the next publish.
    std::atomic<int> active_{0};
    // ---- EACH ATOMIC GETS ITS OWN CACHE LINE.
    //
    // `head_`, `done_`, `parked_` and `epoch_` are the four that workers and the host contend on; sharing a cache
    // line they would invalidate each other on every access.  The line the host must WRITE to publish work
    // (`epoch_`) must not be hammered by the very threads waiting for it, so the parked spin carries no counter (a
    // locked read-modify-write per iteration) and `alignas(64)` stops the four sharing.  `parked_` is read only by
    // `set_active_workers` and the diagnostics.
    // Diagnostics: each worker's state (kParked, kSleeping, kBetween, or the job it runs) and the host's (kIdle,
    // kWaitParked, kWaitDone, or its job), printed by the serve watchdog through `diag`
    static constexpr int32_t kParked = -1, kSleeping = -2, kBetween = -3, kIdle = -10, kWaitParked = -11,
                             kWaitDone = -12;
    // A claim updates only its worker's diagnostic line.
    struct alignas(64) WorkerState {
        std::atomic<int32_t> value{kParked};
    };
    std::unique_ptr<WorkerState[]> wstate_;
    std::atomic<int32_t> hstate_{kIdle};
    std::atomic<int64_t> hstate_ms_{0};
    alignas(64) std::atomic<uint64_t> head_{0};   // epoch << 32 | njobs << 16 | next index
    alignas(64) std::atomic<uint32_t> done_{0};
    alignas(64) std::atomic<uint32_t> parked_{0};
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<bool> stop_{false};
    // The sleep after `kSpinBeforeSleep`.  `sleepers_` is how `publish` knows whether anyone needs waking, so the
    // token path pays one uncontended load per publish and never takes the mutex while the workers spin.
    alignas(64) std::atomic<uint32_t> sleepers_{0};
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::chrono::microseconds spin_before_sleep_{kSpinBeforeSleep};
    std::vector<std::thread> threads_;
    // idle work (mode 7): one job per worker index
    IdleFn idle_fn_ = nullptr;
    void* idle_ctx_ = nullptr;
    bool idle_live_ = false;
    alignas(64) std::atomic<bool> idle_halt_{false};
    // the started native batch's activations (start_split_multi_native): the next token to take, the tokens not yet
    // done, 0 while they are being quantized, and when that ended
    const BatchInputs* in_ = nullptr;
    alignas(64) std::atomic<int> in_next_{0};
    alignas(64) std::atomic<int> in_left_{0};
    alignas(64) std::atomic<int> inputs_{1};
    std::atomic<int64_t> inputs_at_{0};
    int njobs_ = 0;
    std::atomic<int> mode_{0};   // 7 idle work, 8 split rows, 9 whole experts, 10 prompt activations
    const PromptInputs* prompt_ = nullptr;
    ExpertJobMulti* mjobs_ = nullptr;
    struct SplitBufMulti {
        alignas(64) float ff[MAXT][kNativeMaxFF];
        ActQ a2[MAXT];
        alignas(64) uint8_t hq[MAXT][kNativeHBytes];   // native down activations
    };
    const NativeFmt* nfmt_ = nullptr;
    // run_split_multi_native's one batch per layer (mode 8): per expert, the gate/up parts left to do and whether its
    // intermediate is quantized
    struct alignas(64) FusedExpert {
        std::atomic<int> gu_left{0};
        std::atomic<int> ready{0};
        std::atomic<int> down_left{0};   // parts of a product by columns
    };
    std::unique_ptr<FusedExpert[]> fused_;
    int whole_order_[kMaxSplitMulti];
    HiddenWait hidden_;
    std::atomic<int> hidden_in_{0};   // the batch's hidden rows: 0 awaited, 1 in, -1 given up
    int fused_n_ = 0, fused_gu_n_ = 0, fused_gu_parts_ = 1, fused_d_parts_ = 1, fused_tail_ = 1;
    /// The first row of `part` of `parts` over `rows` rows (`part == parts` gives `rows`): equal parts, then
    /// `fused_tail_` quarter-size ones.
    int part_row(int part, int parts, int rows) const;
    // ---- the L3 shares (`l3_split`): per share its gate/up and down tasks, each list with its own claim word
    // (epoch << 32 | tasks << 16 | next, as head_); the shares' parts per expert are fused_*_parts_ / dom_n_
    int dom_n_ = 1;
    std::vector<int> cpu_of_, dom_of_;   // worker id -> processor, share (empty: not pinned)
    int host_cpu_ = -1, host_dom_ = 0;
    struct alignas(64) DomHead {
        std::atomic<uint64_t> w{0};
        std::atomic<uint32_t> left{0};
    };
    DomHead dom_gu_[kMaxDomains], dom_dn_[kMaxDomains];
    /// Claim from one share's list of batch `epoch`, or -1.
    static int claim_from(std::atomic<uint64_t>& head, uint32_t epoch);
    /// A native batch's tasks by share: every gate/up list before any down list, the thread's own share first.
    void drain_domains(int id, uint32_t epoch);
    // --decode-timing: a thread's marks in the timed batch, ns; `first` and `last` from its publish
    struct alignas(64) Mark {
        int64_t first = -1, last = 0, gu = 0, down = 0, inputs = 0, ready = 0;
        int parts = 0;
    };
    /// The part that ran from `t0`: its time into `m`.
    void mark_part(Mark& m, int64_t t0, bool gu) const;
    /// After the timed batch's last part: every thread's marks into the timeline, then cleared.
    void take_marks();
    // `mk`: the calling thread's marks in a timed batch, or null
    void run_gu_task(int e, int r0, int r1, Mark* mk);
    void run_down_task(int e, int part, int r0, int r1, Mark* mk);
    /// Whether a batch has enough experts to give each to one thread; then their order.
    bool order_whole(int nb);
    /// Sets up one batch of at most kMaxSplitMulti experts: its parts per expert; the tasks it makes and the gate/up
    /// share of its bytes.
    int split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int n, double& gu_share);
    // a started batch: its epoch, tasks (0: none), experts, gate/up share and start
    uint32_t pend_epoch_ = 0;
    int pend_tasks_ = 0, pend_n_ = 0;
    double pend_gu_share_ = 0;
    std::chrono::steady_clock::time_point pend_t0_{};
    std::vector<SplitBufMulti> split_multi_;
    struct FreeAligned {
        void operator()(float* p) const { platform::free_aligned(p); }
    };
    std::unique_ptr<float[], FreeAligned> cols_acc_;   // [kMaxSplitMulti][MAXT][kMxfp4ColsParts][n_embd]: products by columns
    size_t cols_acc_n_ = 0;
    // --decode-timing: per worker, then the host; whether timing is on and the started batch is timed (published with
    // it); its publish and setup
    std::unique_ptr<Mark[]> marks_;
    bool timeline_on_ = false, timed_ = false;
    int64_t pub_ns_ = 0, setup_ns_ = 0;
    Timeline tl_;
    PoolAffinity affinity_ = PoolAffinity::All;
    CpuTopology topo_;
};

}  // namespace qwada::kernels::cpu
