#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <atomic>
#include <vector>

namespace basalt::core {

// The CPU tier's cache warm-up.  After layer l's doorbell the parked pool workers score layer l + 1's router on layer
// l's FFN input (the ring's q8_1 rows; the router in 4-bit with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every token's top k, rank the
// predicted experts only the CPU holds by their summed weight, and read the likeliest ones into their caches.  With
// the pool's L3 shares each cache reads the rows its own threads compute (another cache's lines are no faster than
// RAM); without, each worker an equal part.  The next batch stops the work (with the L3 shares already the next
// layer's ring); the experts are computed as before.
struct CpuWarm {
    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    int n_expert = 0, n_embd = 0, k = 0;
    const std::vector<basalt::kernels::cpu::NativeFmt>* fmt = nullptr;   ///< per layer: the blob's rows
    static constexpr int kMaxBlobs = 4;
    int max_blobs = 1;                                ///< predicted experts read per gap, likeliest first
    ExpertSource* src = nullptr;
    const basalt::kernels::cpu::ExpertPool* pool = nullptr;   ///< its L3 shares
    // the job in flight
    int layer = 0, n_tok = 0;
    const uint8_t* xq = nullptr;                      ///< the ring's q8_1 rows, tokens back to back
    const int32_t* res0 = nullptr, *res1 = nullptr;   ///< the layer's CUDA0 / peer residency (res1 may be null)
    std::vector<float> logits;                        ///< [kVerifyMaxT][n_expert]
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    const uint8_t* blobs[kMaxBlobs] = {};             ///< the experts to read, likeliest first
    int n_blobs = 0;
    struct alignas(64) Next {
        std::atomic<uint32_t> v{0};
    };
    Next next[basalt::kernels::cpu::ExpertPool::kMaxDomains];   ///< per L3 share: its next chunk to read
    int64_t t0_ns = 0;     ///< when the job was armed (steady clock)
    int64_t delay_ns = 0;  ///< how long after that its reads start
    /// With the L3 shares: a job's reads wait while the GPU reads the layer's CPU rows from RAM, this many bytes of
    /// them per ns (0: no wait)
    int64_t row_bytes_per_ns = 0;
    std::atomic<uint64_t> sink{0};
};

namespace verify_detail {
void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop);
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4);
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs);
}

}  // namespace basalt::core
