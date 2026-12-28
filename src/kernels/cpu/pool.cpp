// src/kernels/cpu/pool.cpp - the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "qwada/kernels/cpu/pool.hpp"

#include "qwada/core/progress.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/mxfp4_cols.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <numeric>
#include <string>
#include <utility>
#include <immintrin.h>

#include <cstdio>
#include <cstdlib>
#include "qwada/log.hpp"

namespace qwada::kernels::cpu {

namespace {
constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}
thread_local int t_dom = -1;   // the calling thread's L3 share (l3_split)
constexpr double kColsShare = 0.2;   // of the down rows' bytes, what a product by columns reads
}  // namespace

int ExpertPool::thread_domain() { return t_dom; }

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

namespace {
/// The clock of one wait: the time is read every 1024 spins, and `progress` (any number that changes when the wait is
/// getting somewhere) restarts it.  `expired` is true once ExpertPool::kStall has passed without any.  It is armed by its
/// first reading, so it does not depend on how many spins that takes to come round.
class StallClock {
public:
    bool expired(uint32_t progress) {
        if ((++spins_ & 1023u) != 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (!armed_ || progress != seen_) {
            armed_ = true;
            seen_ = progress;
            t0_ = now;
            return false;
        }
        return now - t0_ > ExpertPool::kStall;
    }

private:
    uint32_t spins_ = 0, seen_ = 0;
    bool armed_ = false;
    std::chrono::steady_clock::time_point t0_{};
};

std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), (uint32_t) (h >> 32), (uint32_t) h & 0xffffu,
                 (uint32_t) (h >> 16) & 0xffffu, done_.load(), parked_.load(), n_, sleepers_.load(), mode_.load(std::memory_order_relaxed));
    if (dom_n_ > 1) {   // a native batch's tasks are in the shares' lists, not in `head`
        std::fprintf(f, "  expert pool L3 shares (gate/up, down claimed of tasks, epoch):");
        for (int d = 0; d < dom_n_; ++d) {
            const uint64_t g = dom_gu_[d].w.load(), k = dom_dn_[d].w.load();
            std::fprintf(f, " %d: %u/%u %u/%u %u", d, (uint32_t) g & 0xffffu, (uint32_t) (g >> 16) & 0xffffu,
                         (uint32_t) k & 0xffffu, (uint32_t) (k >> 16) & 0xffffu, (uint32_t) (g >> 32));
        }
        std::fprintf(f, "\n");
    }
    std::fprintf(f, "  expert pool active workers: %d\n", active_.load());
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].value.load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, PoolAffinity affinity, bool l3_split)
    : affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    n_ = n_workers;
    if (n_ < 1) n_ = 1;
    active_.store(n_);
    const std::vector<platform::L3Domain> doms = l3_split && !topo_.is_hybrid ? platform::l3_domains()
                                                                               : std::vector<platform::L3Domain>{};
    if (doms.size() >= 2 && doms.size() <= (size_t) kMaxDomains) {
        // one worker per core, the caches in turn, then on the cores' siblings the same way (the host's core last)
        const int D = (int) doms.size();
        std::vector<std::vector<int>> prim((size_t) D), sib((size_t) D), host_sib((size_t) D);
        for (int d = 0; d < D; ++d)
            for (const std::vector<int>& core : doms[(size_t) d].cores) {
                const bool host = core.front() == topo_.host_core;
                if (host) host_dom_ = d;
                else prim[(size_t) d].push_back(core.front());
                for (size_t s = 1; s < core.size(); ++s) (host ? host_sib : sib)[(size_t) d].push_back(core[s]);
            }
        std::vector<std::pair<int, int>> order;   // (processor, share)
        for (int pass = 0; pass < 3; ++pass) {
            const auto& lists = pass == 0 ? prim : pass == 1 ? sib : host_sib;
            for (size_t i = 0;; ++i) {
                bool any = false;
                for (int d = 0; d < D; ++d)
                    if (i < lists[(size_t) d].size()) {
                        order.emplace_back(lists[(size_t) d][i], d);
                        any = true;
                    }
                if (!any) break;
            }
        }
        dom_n_ = D;
        host_cpu_ = topo_.host_core;
        cpu_of_.assign((size_t) n_, -1);
        dom_of_.assign((size_t) n_, 0);
        std::string where;
        for (int i = 0; i < n_; ++i) {
            if (i < (int) order.size()) {
                cpu_of_[(size_t) i] = order[(size_t) i].first;
                dom_of_[(size_t) i] = order[(size_t) i].second;
            } else {
                dom_of_[(size_t) i] = i % D;
            }
        }
        for (int d = 0; d < D; ++d) {
            int k = d == host_dom_ ? 1 : 0;
            for (int i = 0; i < n_; ++i) k += dom_of_[(size_t) i] == d ? 1 : 0;
            where += (d ? ", " : "") + std::to_string(k);
        }
        qwada::log::info("qwada", "expert pool pinned over %d L3 caches: %s threads, the host on processor %d", D,
                          where.c_str(), host_cpu_);
    }
    wstate_.reset(new WorkerState[(size_t) n_]);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    qwada::core::diag_pool_fn().store(&diag_active_pool);
    split_multi_.resize((size_t) kMaxSplitMulti);
    fused_.reset(new FusedExpert[(size_t) kMaxSplitMulti]);
    marks_.reset(new Mark[(size_t) n_ + 1]);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        threads_.emplace_back([this, i] { worker(i); });
    }
}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    idle_stop();
    stop_.store(true, std::memory_order_release);
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    if (!dom_of_.empty()) {
        if (cpu_of_[(size_t) id] >= 0) platform::pin_current_thread(cpu_of_[(size_t) id]);
        t_dom = dom_of_[(size_t) id];
    }
    uint32_t seen = 0;
    // ARRIVE at the park before the first wait, so `parked_ == n_` is true from construction: a
    // `set_active_workers` before the first batch waits for `parked_ == n_` and would otherwise never return.
    parked_.fetch_add(1, std::memory_order_acq_rel);
    for (;;) {
        // Park: wait for work.  `_mm_pause` rather than a bare spin because it yields the pipeline to the sibling
        // hyperthread and draws little power, which leaves the package's budget to the cores still working;
        // `epoch_` is bumped once per LAYER, not once per expert, so most of these iterations are spent here with
        // nothing to do.
        //
        // **AND NOTHING ELSE HAPPENS IN HERE**: no counter is bumped per iteration (a locked read-modify-write, five
        // workers against one cache line, would make the workers invalidate each other's caches and the very line the
        // host writes to publish work).  See the note on the atomics in pool.hpp.
        //
        // Once every `kYieldEvery` the worker yields its core, and after `kSpinBeforeSleep` with no work it sleeps.
        // The clock is read once every 64 checks.
        const auto parked_at = std::chrono::steady_clock::now();
        auto yield_at = parked_at + kYieldEvery;
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            _mm_pause();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now - parked_at < spin_before_sleep_) {
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + kYieldEvery;
                }
                continue;
            }
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].value.store(kSleeping, std::memory_order_relaxed);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].value.store(kParked, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        // An inactive worker stays counted as parked and claims nothing; it just waits for the next epoch.
        if (id >= active_.load(std::memory_order_acquire)) continue;
        parked_.fetch_sub(1, std::memory_order_acq_rel);   // leaving the park

        // Drain: one claim per iteration, so a slow worker takes fewer experts and a fast one takes more, with no
        // schedule made ahead.  Only this epoch's jobs: if the host has already moved on, the claims fail and the
        // worker parks again.
        wstate_[(size_t) id].value.store(kBetween, std::memory_order_relaxed);
        drain(id, seen);
        wstate_[(size_t) id].value.store(kParked, std::memory_order_relaxed);
        parked_.fetch_add(1, std::memory_order_acq_rel);   // back at the park
    }
}

int ExpertPool::claim(uint32_t epoch) { return claim_from(head_, epoch); }

int ExpertPool::claim_from(std::atomic<uint64_t>& head, uint32_t epoch) {
    uint64_t h = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
    }
}

uint32_t ExpertPool::begin_batch(int n, bool shares) {
    if (n < 0 || n > 0xffff) {
        qwada::log::error("qwada", "expert pool batch of %d jobs is out of range", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    done_.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    if (shares) {   // the native batch's lists by L3 share; the plain list stays empty
        const uint32_t gu = (uint32_t) (fused_gu_n_ * (fused_gu_parts_ / dom_n_)), dn = (uint32_t) (fused_n_ * (fused_d_parts_ / dom_n_));
        for (int d = 0; d < dom_n_; ++d) {
            dom_gu_[d].left.store(gu, std::memory_order_relaxed);
            dom_dn_[d].left.store(dn, std::memory_order_relaxed);
            dom_gu_[d].w.store(pack_head(e, gu, 0), std::memory_order_relaxed);
            dom_dn_[d].w.store(pack_head(e, dn, 0), std::memory_order_relaxed);
        }
        head_.store(pack_head(e, 0, 0), std::memory_order_release);
    } else {
        head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    }
    publish();
    return e;
}

void ExpertPool::stalled() {
    qwada::core::release_gpu_waits(qwada::log::stream());   // the GPU may be spinning on this layer's flag
    std::abort();
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    while (parked_.load(std::memory_order_acquire) != (uint32_t) n_) {
        _mm_pause();
        if (clock.expired(parked_.load(std::memory_order_relaxed))) {
            qwada::log::error("qwada", "the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again",
                         what, parked_.load(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    StallClock clock;
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        _mm_pause();
        if (clock.expired(d)) {                                       // progress restarts the clock
            qwada::log::error("qwada", "the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again",
                         d, n, parked_.load(), n_);
            stalled();
        }
    }
}

void ExpertPool::wait_ready(int e) {
    StallClock clock;
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        _mm_pause();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            qwada::log::error("qwada", "the CPU expert pool stalled: the gate/up rows of expert %d of the batch did not finish "
                                 "(%u of %d tasks done, %u of %d workers parked) - stopping the engine so the server can "
                                 "start it again",
                         e, done_.load(), njobs_, parked_.load(), n_);
            stalled();
        }
    }
}

bool ExpertPool::wait_hidden() {
    int in = hidden_in_.load(std::memory_order_acquire);
    if (in == 0) {
        in = hidden_.wait == nullptr || hidden_.wait(hidden_.ctx) ? 1 : -1;
        hidden_in_.store(in, std::memory_order_release);
    }
    return in > 0;
}

namespace {
constexpr int kPromptRows = 16;

void quantize_prompt_rows(const PromptInputs& in, int first, int end) {
    const int width = (int) in.fmt.n_embd;
    const bool q2 = q2_native_kernels(in.fmt.gu_type);
    for (int t = first; t < end; ++t) {
        if (!in.needed[t]) continue;
        const float* x = in.x + (size_t) t * width;
        if (q2) act_quant_any(x, width, in.act[t]);
        else native_quant_act(in.fmt, x, in.nact + (size_t) t * kNativeActBytes);
    }
}
}  // namespace

void ExpertPool::quantize_prompt(const PromptInputs& inputs, bool parallel) {
    if (!parallel || inputs.count < 4 * kPromptRows) {
        quantize_prompt_rows(inputs, 0, inputs.count);
        return;
    }
    prompt_ = &inputs;
    run_phase(10, (inputs.count + kPromptRows - 1) / kPromptRows);
    prompt_ = nullptr;
    mode_.store(0, std::memory_order_relaxed);
}

void ExpertPool::drain(int id, uint32_t epoch) {
    // A late worker can see a later mode. Only a claim with its own epoch
    // lets it read the batch description.
    if (dom_n_ > 1 && mode_.load(std::memory_order_relaxed) == 8) {
        drain_domains(id, epoch);
        return;
    }
    for (;;) {
        const int ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        if (id >= 0) wstate_[(size_t) id].value.store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        const int mode = mode_.load(std::memory_order_relaxed);
        if (mode == 7) {
            idle_fn_(idle_ctx_, (int) i, active_.load(std::memory_order_relaxed), idle_halt_);
        } else if (mode == 10) {
            const int first = ci * kPromptRows;
            quantize_prompt_rows(*prompt_, first, std::min(first + kPromptRows, prompt_->count));
        } else if (mode == 9) {
            const int e = whole_order_[i];
            native_gu_range(e, 0, (int) nfmt_->n_ff);
            native_quantize(e);
            native_down_range(e, 0, (int) nfmt_->n_embd);
        } else {
            // a native layer in one batch: gate/up parts, then down parts, each down part after its expert's quantize
            const int n = fused_gu_n_, pg = fused_gu_parts_, pd = fused_d_parts_;
            Mark* mk = timed_ ? &marks_[(size_t) (id >= 0 ? id : n_)] : nullptr;
            const int64_t t0 = mk != nullptr ? now_ns() : 0;
            const bool gu = (int) i < n * pg;
            if (gu) {
                const int e = (int) i / pg, part = (int) i % pg;
                run_gu_task(e, part_row(part, pg, (int) nfmt_->n_ff), part_row(part + 1, pg, (int) nfmt_->n_ff), mk);
            } else {
                const int k = (int) i - n * pg, e = k / pd, part = k % pd;
                run_down_task(e, part, part_row(part, pd, (int) nfmt_->n_embd), part_row(part + 1, pd, (int) nfmt_->n_embd), mk);
            }
            if (mk != nullptr) mark_part(*mk, t0, gu);
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::drain_domains(int id, uint32_t epoch) {
    const int D = dom_n_, own = id >= 0 ? dom_of_[(size_t) id] : (t_dom >= 0 ? t_dom : host_dom_);
    // every share's gate/up list before any down list, so a down task still waits only for gate/up tasks already
    // running; the own share first in each, then the others' (a share another cache warmed is read from there)
    for (int phase = 0; phase < 2; ++phase)
        for (int k = 0; k < D; ++k) {
            const int d = (own + k) % D;
            DomHead& list = phase == 0 ? dom_gu_[d] : dom_dn_[d];
            auto& head = list.w;
            int ci = claim_from(head, epoch);
            if (ci < 0) continue;
            const int parts = (phase == 0 ? fused_gu_parts_ : fused_d_parts_) / D;
            const uint32_t count = (uint32_t) (parts * (phase == 0 ? fused_gu_n_ : fused_n_));
            const int rows = (int) (phase == 0 ? nfmt_->n_ff : nfmt_->n_embd);
            const int R0 = domain_row(d, rows), R = domain_row(d + 1, rows) - R0;
            // Gate/up writes aligned scratch rows. Split on cache lines when
            // every part can have a whole line without reducing parallelism.
            constexpr int per_line = 64 / sizeof(float);
            const bool by_line = phase == 0 && rows % (per_line * D) == 0 && parts <= R / per_line;
            const auto split = [&](int i) {
                if (!by_line) return part_row(i, parts, R);
                const int lines = R / per_line;
                return per_line * (i * (lines / parts) + (std::min)(i, lines % parts));
            };
            do {
                if (id >= 0) wstate_[(size_t) id].value.store(ci, std::memory_order_relaxed);
                else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
                const int e = ci / parts, lp = ci % parts;
                const int r0 = R0 + split(lp), r1 = R0 + split(lp + 1);
                Mark* mk = timed_ ? &marks_[(size_t) (id >= 0 ? id : n_)] : nullptr;
                const int64_t t0 = mk != nullptr ? now_ns() : 0;
                if (phase == 0) run_gu_task(e, r0, r1, mk);
                else run_down_task(e, d * parts + lp, r0, r1, mk);
                if (mk != nullptr) mark_part(*mk, t0, phase == 0);
                // The final part acquires all prior results on this list before
                // publishing them together to the host.
                if (list.left.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    done_.fetch_add(count, std::memory_order_release);
            } while ((ci = claim_from(head, epoch)) >= 0);
        }
}

void ExpertPool::run_gu_task(int e, int r0, int r1, Mark* mk) {
    if (inputs_.load(std::memory_order_acquire) == 0) {
        const int64_t w0 = mk != nullptr ? now_ns() : 0;
        wait_inputs(e, r0, r1);
        if (mk != nullptr) mk->inputs += now_ns() - w0;
    }
    native_gu_range(e, r0, r1);
    FusedExpert& fe = fused_[(size_t) e];
    if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        native_quantize(e);
        fe.ready.store(1, std::memory_order_release);
    }
}

void ExpertPool::run_down_task(int e, int part, int r0, int r1, Mark* mk) {
    // every gate/up task is claimed before any down task, so this waits only for tasks already running; the wait
    // would leave the memory bus idle, so it first pulls this part's down rows into the cache
    const bool handed = mjobs_[e].hidden[0] != nullptr;
    if ((handed ? hidden_in_ : fused_[(size_t) e].ready).load(std::memory_order_acquire) == 0) {
        const int64_t w0 = mk != nullptr ? now_ns() : 0;
        if (mjobs_[e].down_cols) {
            if (part < kMxfp4ColsParts) mxfp4_cols_prefetch(mjobs_[e].down_cols, (int) nfmt_->n_ff, (int) nfmt_->n_embd, part);
        } else {
            prefetch_until_ready(e, mjobs_[e].blob + nfmt_->down_off + (size_t) r0 * nfmt_->d_row,
                                 (size_t) (r1 - r0) * nfmt_->d_row);
        }
        if (!handed && fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) wait_ready(e);
        if (mk != nullptr) mk->ready += now_ns() - w0;
    }
    if (handed && !wait_hidden()) return;
    if (mjobs_[e].down_cols) native_down_columns(e, part);
    else native_down_range(e, r0, r1);
}

void ExpertPool::mark_part(Mark& m, int64_t t0, bool gu) const {
    const int64_t t1 = now_ns();
    if (m.first < 0) m.first = t0 - pub_ns_;
    (gu ? m.gu : m.down) += t1 - t0;
    m.last = t1 - pub_ns_;
    ++m.parts;
}

void ExpertPool::take_marks() {
    // every part's marks landed before its `done`, which wait_done has seen; no claim of this batch is left
    const int64_t end = now_ns() - pub_ns_;
    ++tl_.batches;
    tl_.experts += pend_n_;
    tl_.bytes += (int64_t) pend_n_ * (int64_t) nfmt_->bytes;
    tl_.setup_us += (double) setup_ns_ / 1e3;
    tl_.wall_us += (double) end / 1e3;
    int64_t latest = 0;
    for (int i = 0; i <= n_; ++i) {
        Mark& m = marks_[(size_t) i];
        if (m.parts > 0) {
            ++tl_.threads;
            latest = (std::max)(latest, m.first);
            tl_.first_us += (double) m.first / 1e3;
            tl_.gu_us += (double) (m.gu - m.inputs) / 1e3;
            tl_.down_us += (double) (m.down - m.ready) / 1e3;
            tl_.inputs_us += (double) m.inputs / 1e3;
            tl_.ready_us += (double) m.ready / 1e3;
            tl_.tail_us += (double) (end - m.last) / 1e3;
        }
        m = Mark{};
    }
    tl_.latest_first_us += (double) latest / 1e3;
    timed_ = false;
}

ExpertPool::Timeline ExpertPool::take_timeline() {
    const Timeline t = tl_;
    tl_ = Timeline{};
    return t;
}

int ExpertPool::part_row(int part, int parts, int rows) const {
    // the last fused_tail_ parts are a quarter of the others: the threads that finish early pick up short tasks, so
    // the wait for the slowest one before the down rows, and at the end of the layer, is a quarter of a task
    const int small = (std::min)(fused_tail_, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

void ExpertPool::prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const {
    // into L2 (a part is tens of KB, more than L1 holds), checking every 4 KB whether the wait is already over
    for (size_t o = 0; o < bytes; o += 64) {
        _mm_prefetch((const char*) p + o, _MM_HINT_T1);
        if ((o & 4095) == 4032 && fused_[(size_t) e].ready.load(std::memory_order_relaxed) != 0) return;
    }
}

void ExpertPool::quantize_inputs() {
    const BatchInputs* in = in_;
    if (in == nullptr) return;
    for (;;) {
        const int t = in_next_.fetch_add(1, std::memory_order_relaxed);
        if (t >= in->n_tok) return;
        if (const float* x = in->x[t]) {
            if (in->kind == BatchInputs::kNative) native_quant_act(*nfmt_, x, in->nact[t]);
            else if (in->kind == BatchInputs::kAny) act_quant_any(x, in->n, *in->act[t]);
            else act_quant_q8_1(x, in->n, *in->act[t]);
        }
        if (in_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            inputs_at_.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
            inputs_.store(1, std::memory_order_release);
        }
    }
}

void ExpertPool::wait_inputs(int e, int r0, int r1) {
    quantize_inputs();
    // the part's gate rows, then its up rows, into L2 while the other tokens are quantized, checking every 4 KB
    const ExpertJobMulti& j = mjobs_[e];
    const uint8_t* const at[2] = {j.blob + (size_t) r0 * nfmt_->gu_row, j.blob + nfmt_->up_off + (size_t) r0 * nfmt_->up_row};
    const size_t bytes[2] = {(size_t) (r1 - r0) * nfmt_->gu_row, (size_t) (r1 - r0) * nfmt_->up_row};
    for (int k = 0; k < 2 && inputs_.load(std::memory_order_relaxed) == 0; ++k)
        for (size_t o = 0; o < bytes[k]; o += 64) {
            _mm_prefetch((const char*) at[k] + o, _MM_HINT_T1);
            if ((o & 4095) == 4032 && inputs_.load(std::memory_order_relaxed) != 0) break;
        }
    StallClock clock;
    while (inputs_.load(std::memory_order_acquire) == 0) {
        _mm_pause();
        if (clock.expired(done_.load(std::memory_order_relaxed))) {
            qwada::log::error("qwada", "the CPU expert pool stalled: %d of the batch's activations were never quantized "
                                 "(%u of %d tasks done, %u of %d workers parked) - stopping the engine so the server can "
                                 "start it again",
                         in_left_.load(), done_.load(), njobs_, parked_.load(), n_);
            stalled();
        }
    }
}

void ExpertPool::native_gu_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    if (q2_native_kernels(nfmt_->gu_type)) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then SwiGLU
        thread_local float gbuf[MAXT][kNativeMaxFF], ubuf[MAXT][kNativeMaxFF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (nfmt_->n_embd / 64);
        q2_rows_any(j.blob, nfmt_->gu_row, nbk, j.act, j.nt, gp, r0, r1);
        q2_rows_any(j.blob + nfmt_->up_off, nfmt_->gu_row, nbk, j.act, j.nt, up, r0, r1);
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = (gbuf[t][r] / (1.f + std::exp(-gbuf[t][r]))) * ubuf[t][r];
        return;
    }
    float* ff[MAXT];
    for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
    native_gu_rows(*nfmt_, j.blob, j.nact, j.nt, ff, r0, r1);
}

void ExpertPool::native_down_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    if (q2_native_kernels(nfmt_->d_type)) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < j.nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(j.blob + nfmt_->down_off, nfmt_->d_row, (int) (nfmt_->n_ff / 64), a2, j.nt, j.out, r0, r1);
        return;
    }
    const void* hq[MAXT];
    for (int t = 0; t < j.nt; ++t) hq[t] = j.hidden[0] ? j.hidden[t] : sb.hq[t];
    if (j.down_cols) {
        mxfp4_cols_rows(j.down_cols, (int) nfmt_->n_ff, (int) nfmt_->n_embd, hq, j.nt, j.out);
        return;
    }
    native_down_rows(*nfmt_, j.blob, hq, j.nt, j.out, r0, r1);
}

float* ExpertPool::columns_acc(int e, int t, int part) const {
    return cols_acc_.get() + (((size_t) e * MAXT + (size_t) t) * kMxfp4ColsParts + (size_t) part) * (size_t) nfmt_->n_embd;
}

void ExpertPool::native_down_columns(int e, int part) {
    if (part >= kMxfp4ColsParts) return;
    const ExpertJobMulti& j = mjobs_[e];
    const int n_in = (int) nfmt_->n_ff, n_out = (int) nfmt_->n_embd;
    for (int t = 0; t < j.nt; ++t)
        mxfp4_cols_part(j.down_cols, n_in, n_out, j.hidden[0] ? j.hidden[t] : split_multi_[(size_t) e].hq[t], part, columns_acc(e, t, part));
    if (fused_[(size_t) e].down_left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    for (int t = 0; t < j.nt; ++t) mxfp4_cols_sum(columns_acc(e, t, 0), n_out, j.out[t]);
}

void ExpertPool::native_quantize(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2_native_kernels(nfmt_->d_type)) act_quant_any(sb.ff[t], (int) nfmt_->n_ff, sb.a2[t]);
        else native_quant_h(*nfmt_, sb.ff[t], sb.hq[t]);
}

int ExpertPool::set_active_workers(int k) {
    k = (std::min)((std::max)(k, 1), n_);
    idle_stop();
    wait_parked("before changing the active workers");
    active_.store(k, std::memory_order_release);
    return k;
}

void ExpertPool::idle_start(IdleFn fn, void* ctx) {
    if (n_ == 1 || fn == nullptr) return;
    idle_stop();
    idle_fn_ = fn;
    idle_ctx_ = ctx;
    idle_halt_.store(false, std::memory_order_relaxed);
    mode_.store(7, std::memory_order_relaxed);
    const int act = active_.load(std::memory_order_relaxed);
    njobs_ = act;
    begin_batch(act);   // the host does not drain it
    idle_live_ = true;
}

void ExpertPool::idle_stop() {
    if (!idle_live_) return;
    const int64_t t0 = timeline_on_ ? now_ns() : 0;
    idle_halt_.store(true, std::memory_order_release);
    // no job of the idle batch can be claimed from here on (a late worker's claim fails), and the claimed ones end
    // before the next batch resets `done`
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t claimed = 0;
    for (;;) {
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        claimed = i < n ? i : n;
        if (i >= n || head_.compare_exchange_weak(h, (h & ~(uint64_t) 0xffffu) | n, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
            break;
    }
    wait_done((int) claimed);
    idle_live_ = false;
    mode_.store(0, std::memory_order_relaxed);
    if (timeline_on_) {
        ++tl_.stops;
        tl_.stop_us += (double) (now_ns() - t0) / 1e3;
    }
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    idle_stop();
    mode_.store(mode, std::memory_order_relaxed);
    njobs_ = n_tasks;
    const uint32_t e = begin_batch(n_tasks, mode == 8 && dom_n_ > 1);
    drain(-1, e);
    wait_done(n_tasks);
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

int ExpertPool::split_multi_batch(const NativeFmt& f, ExpertJobMulti* jobs, int nb, double& gu_share) {
    mjobs_ = jobs;
    nfmt_ = &f;
    const int threads = active_.load(std::memory_order_relaxed) + 1;
    const bool avx512 = cpu_avx512_ok();
    const int tpt = avx512 ? kTasksPerThread : kTasksPerThreadAvx2;
    // One batch for the whole layer: an expert's down rows start once its own gate/up rows are done and quantized,
    // so there is no barrier between the three steps and the cores' speed differences cost one tail, not two.
    // The share of tasks follows the share of bytes of the two projections.
    const double down_bytes = (double) (f.d_row * (size_t) f.n_embd) * (jobs[0].down_cols ? kColsShare : 1.0);
    gu_share = (double) f.down_off / ((double) f.down_off + down_bytes);
    int whole = 0;
    while (whole < nb && jobs[whole].hidden[0] == nullptr) ++whole;
    fused_n_ = nb;
    fused_gu_n_ = whole;
    fused_tail_ = threads;
    fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / (std::max)(whole, 1))));
    fused_d_parts_ = (std::min)((int) f.n_embd, (std::max)(1, (int) std::lround(tpt * threads * (1.0 - gu_share) / nb)));
    if (dom_n_ > 1) {   // whole parts per L3 share, each share's short tail parts as many as its threads
        const int D = dom_n_;
        fused_gu_parts_ = D * (std::min)((int) f.n_ff / D, (std::max)(1, (int) std::lround((double) fused_gu_parts_ / D)));
        fused_tail_ = (std::max)(1, threads / D);
        // The byte split can leave only one or two long down tasks in a cache's last expert.
        // On AVX2 aim for a regular and a short part per thread, up to eight parts per cache
        // (four of each on Zen 2). Keep the byte split when experts already outnumber threads.
        const int min_down = !avx512 && nb <= threads ? (std::min)(8, 2 * fused_tail_) : 1;
        fused_d_parts_ = D * (std::min)((int) f.n_embd / D, (std::max)(min_down, (int) std::lround((double) fused_d_parts_ / D)));
    }
    if (jobs[0].down_cols) {
        fused_d_parts_ = (kMxfp4ColsParts + dom_n_ - 1) / dom_n_ * dom_n_;
        if (const size_t n = (size_t) kMaxSplitMulti * MAXT * kMxfp4ColsParts * (size_t) f.n_embd; n > cols_acc_n_) {
            cols_acc_.reset(static_cast<float*>(platform::alloc_aligned(n * sizeof(float), 64)));
            if (!cols_acc_) throw std::bad_alloc();
            cols_acc_n_ = n;
        }
    }
    if (whole == 0) gu_share = 0;
    hidden_in_.store(0, std::memory_order_relaxed);
    for (int e = 0; e < nb; ++e) {
        fused_[(size_t) e].gu_left.store(fused_gu_parts_, std::memory_order_relaxed);
        fused_[(size_t) e].down_left.store(kMxfp4ColsParts, std::memory_order_relaxed);
        fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
    }
    return whole * fused_gu_parts_ + nb * fused_d_parts_;
}

bool ExpertPool::order_whole(int nb) {
    if (nb < 2 * (active_workers() + 1)) return false;
    // Start the busiest experts first without changing the caller's job order.
    std::iota(whole_order_, whole_order_ + nb, 0);
    std::sort(whole_order_, whole_order_ + nb, [this](int x, int y) { return mjobs_[x].nt > mjobs_[y].nt; });
    return true;
}

void ExpertPool::start_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, const BatchInputs* inputs, bool allow_whole) {
    pend_tasks_ = 0;
    last_inputs_ms = 0;
    if (n <= 0) return;
    const bool quantize = inputs != nullptr && inputs->n_tok > 0;
    in_ = quantize ? inputs : nullptr;
    in_next_.store(0, std::memory_order_relaxed);
    in_left_.store(quantize ? inputs->n_tok : 0, std::memory_order_relaxed);
    if (n > kMaxSplitMulti) {   // the whole layer here, its activations first
        if (quantize) {
            const auto t0 = std::chrono::steady_clock::now();
            nfmt_ = &f;
            quantize_inputs();
            last_inputs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            in_ = nullptr;
        }
        run_split_multi_native(f, jobs, n, allow_whole);
        return;
    }
    pend_t0_ = std::chrono::steady_clock::now();
    int tasks = split_multi_batch(f, jobs, n, pend_gu_share_);
    idle_stop();
    const bool whole = allow_whole && !quantize && order_whole(n);
    if (whole) tasks = n;
    mode_.store(whole ? 9 : 8, std::memory_order_relaxed);
    njobs_ = tasks;
    inputs_.store(quantize ? 0 : 1, std::memory_order_relaxed);   // published with the batch
    timed_ = timeline_on_;
    if (timed_) {
        pub_ns_ = now_ns();
        setup_ns_ = pub_ns_ - std::chrono::duration_cast<std::chrono::nanoseconds>(pend_t0_.time_since_epoch()).count();
    }
    pend_epoch_ = begin_batch(tasks, !whole && dom_n_ > 1);
    pend_tasks_ = tasks;
    pend_n_ = n;
}

void ExpertPool::finish_split_multi_native() {
    if (pend_tasks_ <= 0) return;
    if (dom_n_ > 1 && t_dom < 0) {   // the thread that finishes the token path's batches is the host: its core and share
        platform::pin_current_thread(host_cpu_);
        t_dom = host_dom_;
    }
    if (inputs_.load(std::memory_order_acquire) == 0) quantize_inputs();   // the tokens no worker has taken yet
    drain(-1, pend_epoch_);
    wait_done(pend_tasks_);
    if (timed_) take_marks();
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pend_t0_).count();
    ms_multi_gu += ms * pend_gu_share_;
    ms_multi_down += ms * (1.0 - pend_gu_share_);
    multi_bytes += (int64_t) pend_n_ * (int64_t) nfmt_->bytes;
    if (in_ != nullptr) {
        const std::chrono::steady_clock::time_point at{std::chrono::steady_clock::duration(inputs_at_.load(std::memory_order_relaxed))};
        last_inputs_ms = std::chrono::duration<double, std::milli>(at - pend_t0_).count();
        in_ = nullptr;
    }
    mode_.store(0, std::memory_order_relaxed);
    pend_tasks_ = 0;
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, bool allow_whole, HiddenWait hidden) {
    if (n <= 0) return;
    hidden_ = hidden;
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        const auto a = std::chrono::steady_clock::now();
        double gu_share = 0;
        inputs_.store(1, std::memory_order_relaxed);
        const int tasks = split_multi_batch(f, jobs + b0, nb, gu_share);
        if (allow_whole && order_whole(nb)) {
            run_phase(9, nb);
        } else {
            run_phase(8, tasks);
        }
        // the three steps are not timed apart: the batch's time is shared out by the bytes of the two projections
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        ms_multi_gu += ms * gu_share;
        ms_multi_down += ms * (1.0 - gu_share);
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_.store(0, std::memory_order_relaxed);
}

}  // namespace qwada::kernels::cpu
