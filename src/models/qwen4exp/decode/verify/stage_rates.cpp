// src/models/qwen4exp/decode/verify/stage_rates.cpp - what the CPU pool and the staging copy reach beside each other.
#include "common.hpp"
#include "expert_plan.hpp"
#include "qwada/core/on_device.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/pool.hpp"
#include "qwada/log.hpp"
#include "qwada/models/qwen4exp/decode/stage_split.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/models/qwen4exp/kernels/dec_moe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qwada::core {
using namespace verify_detail;

namespace {
std::string gbps(double bytes_us) {
    char b[24];
    std::snprintf(b, sizeof b, "%.0f", bytes_us / 1e3);
    return b;
}
}  // namespace

// Experts of the most common size, spread over the layers: the copy takes one set after the other while the pool
// computes others, and each side counts only the time in which both were at work.
bool Verifier::dm_stage_rates(StageRates& out, std::string& err) {
    using namespace qwada::kernels;
    namespace C = qwada::kernels::cpu;
    constexpr int kSets = 12, kPool = 8;   // copies a round, experts a pool batch
    constexpr double kWakeUs = 500e3, kTimeUs = 150e3;
    const ModelGeometry& g = *g_;
    const auto& lay = C::expert_layout();
    DecMoe* d = dm_;
    size_t bytes = 0;
    int64_t most = 0;
    for (const auto& f : lay.fmt) {
        const int64_t n = std::count_if(lay.fmt.begin(), lay.fmt.end(), [&](const auto& o) { return o.bytes == f.bytes; });
        if (n > most) { most = n; bytes = f.bytes; }
    }
    struct Blob { const uint8_t* host; unsigned long long dev; int64_t layer; };
    std::vector<Blob> blobs;
    for (int64_t e = 0; e < g.n_expert; ++e)
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (lay.fmt[(size_t) l].bytes != bytes) continue;
            const uint8_t* h = warm_src_->resident_blob(l, e);
            const auto a = (unsigned long long) warm_src_->device_alias(l, e);
            if (h != nullptr && a != 0 && (a & 15ull) == 0) blobs.push_back({h, a, l});
        }
    const int set = std::min(d->stage_slots, 4);
    if ((int64_t) blobs.size() < 4 * set * kSets) return true;
    const OnDevice on(device_);
    const int64_t NE = g.n_expert;
    // one made-up layer a set: its first `set` experts are misses with an address, all of them staged
    std::vector<unsigned long long> src((size_t) (NE * kSets), 0);
    for (int s = 0; s < kSets; ++s)
        for (int q = 0; q < set; ++q) src[(size_t) (s * NE + q)] = blobs[(size_t) (s * set + q)].dev;
    std::vector<int32_t> ids((size_t) set), res((size_t) NE, -1), all((size_t) kDmCap + 1, set);
    for (int q = 0; q < set; ++q) ids[(size_t) q] = q;
    const size_t src_b = src.size() * 8, res_b = res.size() * 4, ids_b = (size_t) set * 4, all_b = all.size() * 4;
    uint8_t* mem = nullptr;
    cudaEvent_t ev[kSets + 1] = {};
    bool ok = cudaMalloc((void**) &mem, src_b + res_b + ids_b + all_b) == cudaSuccess;
    for (auto& e : ev) ok = ok && cudaEventCreate(&e) == cudaSuccess;
    if (ok)
        ok = cudaMemcpy(mem, src.data(), src_b, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(mem + src_b, res.data(), res_b, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(mem + src_b + res_b, ids.data(), ids_b, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(mem + src_b + res_b + ids_b, all.data(), all_b, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        std::vector<float> x((size_t) g.n_embd);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i * 37 % 101) - 50) * 0.02f;
        std::vector<uint8_t> act(C::kNativeActBytes);
        std::vector<std::vector<float>> rows(kPool, std::vector<float>((size_t) g.n_embd));
        size_t next = (size_t) (set * kSets);
        const auto batch = [&] {   // one layer's experts, as a window's layer gives them
            const auto& f = lay.fmt[(size_t) blobs[next % blobs.size()].layer];
            C::ExpertJobMulti jobs[kPool];
            C::native_quant_act(f, x.data(), act.data());
            int n = 0;
            for (size_t tries = 0; n < kPool && tries < blobs.size(); ++tries, ++next) {
                const Blob& b = blobs[next % blobs.size()];
                const auto& o = lay.fmt[(size_t) b.layer];
                if (o.gu_type != f.gu_type || o.up_type != f.up_type || o.d_type != f.d_type) continue;
                jobs[n].blob = b.host;
                jobs[n].nt = 1;
                jobs[n].nact[0] = act.data();
                jobs[n].out[0] = rows[(size_t) n].data();
                ++n;
            }
            warm_pool_->run_split_multi_native(f, jobs, n);
            return n;
        };
        using Clock = std::chrono::steady_clock;
        const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); };
        const auto median = [](std::vector<double>& v) {
            std::nth_element(v.begin(), v.begin() + (long) v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        DmRouteArgs a;
        a.ids = (const int32_t*) (mem + src_b + res_b);
        a.res0 = (const int32_t*) (mem + src_b);
        a.stage_k = (const int32_t*) (mem + src_b + res_b + ids_b);
        a.n_tok = 1; a.k = set; a.n_expert = (int) NE; a.n_embd = (int) g.n_embd;
        a.plan = d->plan;
        std::vector<double> alone, beside, link;
        const auto t0 = Clock::now();
        for (int round = 0; ok && round < 1000; ++round) {
            // an idle card's link takes a while to reach its full rate: only the rounds after that count
            const double at = since(t0);
            if (at > kWakeUs + kTimeUs) break;
            cudaEventRecord(ev[0], d->st_s);
            for (int s = 0; s < kSets; ++s) {
                a.stage_src = (const unsigned long long*) mem + s * NE;
                dec_moe_stage(a, staging_, d->stage_stride, (int64_t) bytes, d->stage_blocks, d->st_s);
                cudaEventRecord(ev[s + 1], d->st_s);
            }
            while (cudaEventQuery(ev[1]) == cudaErrorNotReady) batch();
            const auto t1 = Clock::now();
            int64_t n = 0;
            double us = 0.0;
            while (cudaEventQuery(ev[kSets]) == cudaErrorNotReady) {
                n += batch();
                us = since(t1);
            }
            float ms = 0.0f;
            ok = cudaStreamSynchronize(d->st_s) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, ev[1], ev[kSets]) == cudaSuccess;
            if (!ok || at < kWakeUs || n == 0 || !(ms > 0.0f)) continue;
            beside.push_back((double) n * (double) bytes / us);
            link.push_back((double) (set * (kSets - 1)) * (double) bytes / ((double) ms * 1e3));
            const auto t2 = Clock::now();
            const int one = batch() + batch() + batch();
            alone.push_back((double) one * (double) bytes / since(t2));
        }
        if (ok && link.size() >= 3) {
            out.pool = stage_rate_step(median(alone));
            out.pool_beside = std::min(out.pool, stage_rate_step(median(beside)));
            out.link = stage_rate_step(median(link));
        }
    }
    for (cudaEvent_t e : ev) if (e) cudaEventDestroy(e);
    if (mem) cudaFree(mem);
    if (!ok) { err = std::string("verify: the staged share's rates: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}

bool Verifier::set_stage_split(std::string& err) {
    if (dm_ == nullptr || dm_->stage_src == nullptr) return true;
    using namespace qwada::kernels;
    const ModelGeometry& g = *g_;
    const auto& lay = qwada::kernels::cpu::expert_layout();
    StageRates r;
    if (!dm_stage_rates(r, err)) return false;
    std::vector<int32_t> counts;
    int least = kDmCap + 1;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto k = stage_counts((int64_t) lay.fmt[(size_t) l].bytes, r, kDmCap, dm_->stage_slots);
        const auto first = std::find_if(k.begin(), k.end(), [](int32_t v) { return v > 0; });
        least = std::min(least, (int) (first - k.begin()));
        counts.insert(counts.end(), k.begin(), k.end());
    }
    dm_->stage_on = least <= kDmCap;
    const OnDevice on(device_);
    if (cudaMemcpy(dm_->stage_k, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "verify: the staged share's counts";
        return false;
    }
    const std::string rates = r.link > 0.0 ? " (CPU " + gbps(r.pool) + ", " + gbps(r.pool_beside) + " beside a copy of " +
                                             gbps(r.link) + " GB/s)" : "";
    if (least > kDmCap) qwada::log::info("qwada verify", "the CPU computes every miss%s", rates.c_str());
    else qwada::log::info("qwada verify", "a layer with %d+ CPU misses sends a share of them over PCIe to "
                           "CUDA0%s", least, rates.c_str());
    return true;
}

}  // namespace qwada::core
