// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the streamed walk's minimum, the largest chunk), with and without an
// expert source, a resident and a streamed KV, ring depths and spare memory budgets. Each expert layout runs in
// its own process. Needs a CUDA device for the MMQ plan (exit 77 without).
#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/layout.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/decode/session.hpp"
#include "qwada/models/qwen4exp/decode/dflash2.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = qwada::kernels::cpu;
namespace Q4 = qwada::models::qwen4exp;
using qwada::prefill::Prefill;

bool load_layout(const std::string& mode, const qwada::core::ModelGeometry& g, std::string& err) {
    if (mode == "q2") return true;   // no native layout
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        int gt = GGML_TYPE_NVFP4, dt = GGML_TYPE_NVFP4;
        if (mode == "a3b") { gt = GGML_TYPE_IQ4_XS; dt = GGML_TYPE_Q4_K; }
        if (mode == "flash") {
            constexpr int types[][2] = {{GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_0}, {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL},
                                        {GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0}};
            gt = types[l % 3][0]; dt = types[l % 3][1];
        }
        if (mode == "kquant" || (mode == "mixed" && l % 2 == 1)) { gt = GGML_TYPE_Q4_K; dt = GGML_TYPE_Q5_1; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * g.n_expert;
    }
    return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[2], "--exclusive-cuda") == 0 && !qwada::test::claim_cuda()) return 1;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    qwada::core::ModelGeometry g;
    if (mode == "a3b") {
        Q4::active_shape_index_ref() = Q4::kA3bShape;
        g.n_layers = 40; g.n_embd = Q4::kA3b.embd; g.n_head = Q4::kA3b.heads;
        g.n_expert = Q4::kA3b.n_expert; g.n_expert_used = Q4::kA3b.top_k; g.n_ff = Q4::kA3b.ff;
        g.hc_lr = Q4::kA3b.lr; g.ssm_v_heads = Q4::kA3b.gdn_v;
        g.ssm_conv_channels = Q4::kA3b.conv(); g.ssm_value_dim = Q4::kA3b.value();
    }
    std::string err;
    if (!load_layout(mode, g, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    namespace P = qwada::prefill::detail;
    {
        uint8_t arena[96]{};
        uint8_t* slots[] = {arena, arena + 16, arena + 32, arena + 64, arena + 80};
        const int events[] = {1, 1, 4, 4, 4};
        for (size_t issued = 0; issued < 16; ++issued) {
            ++cases;
            size_t seen = 0;
            auto check = [&](int event, Prefill::RingRange range) {
                if (range.bytes == 0 || range.bytes % 16 || !range.contains(range.base, range.bytes) ||
                    !range.contains(range.base + range.bytes - 1, 1) || range.contains(range.base - 1, 2) ||
                    range.contains(range.base + range.bytes - 1, 2) || range.contains(range.base, range.bytes + 1))
                    return false;
                for (size_t off = 0; off < range.bytes; off += 16) {
                    const size_t sl = (issued + seen++) % 5;
                    if (events[sl] != event || (uintptr_t) slots[sl] != range.base + off) return false;
                }
                return true;
            };
            if (!P::release_ring(issued, 5, slots, 16, events, check) || seen != (issued < 5 ? 0 : 5)) {
                ++fails;
                std::printf("  FAIL staging ring release after %zu transfers\n", issued);
            }
        }
        int calls = 0;
        ++cases;
        if (P::release_ring(7, 5, slots, 16, events, [&](int, Prefill::RingRange) { return ++calls != 2; }) ||
            calls != 2) ++fails;
    }
    P::sync_dims(g);
    {
        // Repeated picks share a row. A fresh layer must discard the previous inverse map.
        int32_t table[12] = {};
        const int32_t picks[] = {5, 0, 5, 3, 1, 3, 0, 2, 4};
        for (int n = 9; n >= 0; --n) {
            ++cases;
            int32_t* unique = table + 6;
            const int count = P::compact_cpu_rows(picks, n, 6, table, unique);
            std::vector<int32_t> expected;
            for (int i = 0; i < n; ++i)
                if (std::find(expected.begin(), expected.end(), picks[i]) == expected.end()) expected.push_back(picks[i]);
            if (count != (int) expected.size() || !std::equal(expected.begin(), expected.end(), unique)) ++fails;
            for (int t = 0; t < 6; ++t) {
                const auto at = std::find(expected.begin(), expected.end(), t);
                if (table[t] != (at == expected.end() ? -1 : (int) (at - expected.begin()))) ++fails;
            }
        }
    }
    {
        // Exercise predicted slots in every order around a staging ring wrap.
        int slots[] = {0, 1, P::STAGE - 1, P::STAGE, P::STAGE + 1, P::STAGE + 5};
        do {
            for (int count = 0; count <= 6; ++count) {
                int predicted = -1, staged = -1;
                for (int i = 0; i < count; ++i) {
                    if (slots[i] < P::STAGE) staged = slots[i];
                    else predicted = std::max(predicted, slots[i]);
                }
                ++cases;
                if (P::last_staged_copy(slots, count) != (staged >= 0 ? staged : predicted)) ++fails;
            }
        } while (std::next_permutation(slots, slots + 6));
    }
    {
        P::MmqPlan plan = P::mmq_plan();
        const size_t capacity = P::GEMM_SCRATCH * sizeof(uint16_t);
        ++cases;
        if ((mode == "flash" || mode == "a3b") && !plan.share_gemm()) ++fails;
        if (plan.share_gemm() && (plan.down_offset() % 256 || plan.down_offset() < plan.gu_bytes() ||
                                  plan.down_offset() + plan.down_bytes() > capacity)) ++fails;
        // Include both read tails and the down projection's scale table in the fit test.
        plan.any = true;
        plan.fallback = false;
        plan.packed_hidden = true;
        plan.gu_max = 1u << 20;
        plan.d_max = (capacity - plan.down_offset() - P::MMQ_TAIL - P::MMQ_SCALES) / P::MMQ_GROUP;
        ++cases;
        if (!plan.share_gemm() || plan.down_offset() + plan.down_bytes() != capacity) ++fails;
        ++plan.d_max;
        ++cases;
        if (plan.share_gemm()) ++fails;
        --plan.d_max;
        plan.fallback = true;
        ++cases;
        if (plan.compact_weights() || plan.share_gemm()) ++fails;
        plan.fallback = false;
        plan.packed_hidden = false;
        ++cases;
        if (plan.compact_weights() || plan.share_gemm()) ++fails;
    }
    const size_t width = (size_t) g.n_embd;
    const bool unscaled = mode == "a3b" || mode == "flash" || mode == "kquant";
    if (P::mmq_plan().packed_hidden != unscaled) {
        std::printf("  FAIL hidden format layout=%s\n", mode.c_str());
        ++fails;
    }
    if (mode == "a3b" || mode == "flash") {
        // Stored bytes per 32 elements for IQ4_NL, Q5_0, Q8_0 and BF16.
        for (size_t block : {18, 22, 34, 64}) {
            const size_t row = width / 32 * block;
            size_t previous = 0;
            for (size_t n = 1; n <= 32768; ++n) {
                const size_t bytes = P::ple_buffer_bytes(n, row);
                const bool scalar = P::hc_set_bytes(n) / P::ple_row_bytes() < P::kPleMinBatch;
                ++cases;
                if (bytes < previous || bytes < n * row || (scalar && bytes < n * width * 4) ||
                    (n == 32768 && bytes != n * row)) {
                    std::printf("  FAIL PLE layout=%s block=%zu T=%zu\n", mode.c_str(), block, n);
                    ++fails;
                    break;
                }
                previous = bytes;
            }
        }
    }
    uint64_t worst_headroom = ~0ull;
    for (int kv_mode : {0, 1}) {
        qwada::core::SessionState ss;
        qwada::core::QsaState qs;
        qs.max_cells = mode == "a3b" ? 1048576 : mode == "flash" ? 262144 : 300000;
        qs.kv_mode = kv_mode;
        qs.kv_int8 = true;
        qs.n_pages = 1024;
        ss.qsa_states = &qs;
        if (mode == "a3b") {
            using Draft = qwada::core::DFlash2;
            for (int T : {2047, 2048, 2049, 8192, 32768}) {
                for (bool resident : {false, true}) {
                    const auto base = Prefill::bytes_needed(g, ss, T, resident);
                    ss.dmtp_prefill = true;
                    const uint64_t size = Prefill::bytes_needed(g, ss, T, resident);
                    const uint64_t extra = T <= Draft::window ? 0 :
                        qwada::prefill::detail::Alloc::padded(T * Draft::capture_layers.size() * Draft::hidden * sizeof(uint16_t));
                    ++cases;
                    if (size != base + extra || !Prefill::layout_fits(g, ss, T, true, nullptr, nullptr, resident) ||
                        !Prefill::layout_fits(g, ss, T, true, nullptr, nullptr, resident, size / 2)) {
                        ++fails;
                        std::printf("  FAIL DMTP layout T=%d resident=%d\n", T, (int) resident);
                    }
                    ss.dmtp_prefill = false;
                }
            }
        }
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            for (int ring : {9, 40, 256, 384}) {
                Prefill::set_ring_depth(ring);
                uint64_t previous = 0;
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 6145, 8192, 12288, 16383, 16384, 16385, 25088, 32768}) {
                    for (int layout = 0; layout < 3; ++layout) {
                        const bool src = layout != 0, resident = layout == 2;
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap, resident) &&
                                        (!resident || Prefill::bytes_needed(g, ss, T, true) < Prefill::bytes_needed(g, ss, T));
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        if (!ok) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld src=%d resident=%d: used %llu of %llu\n",
                                        mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T, (int) src, (int) resident,
                                        (unsigned long long) used, (unsigned long long) cap);
                        }
                    }
                    const uint64_t full = Prefill::bytes_needed(g, ss, T);
                    // Off-card experts need the full staging ring even if the resident layout would fit.
                    const uint64_t resident = Prefill::bytes_needed(g, ss, T, true);
                    const uint64_t staging = Prefill::ring_slots_for(T) *
                        qwada::prefill::detail::Alloc::padded(qwada::prefill::detail::MAXBLOB());
                    ++cases;
                    if (full != resident + staging) {
                        ++fails;
                        std::printf("  FAIL staging layout=%s T=%lld\n", mode.c_str(), (long long) T);
                    }
                    // The automatic loan planner bisects on this size.
                    if (full < previous) {
                        ++fails;
                        std::printf("  FAIL layout=%s T=%lld: smaller than previous chunk\n", mode.c_str(), (long long) T);
                    }
                    previous = full;
                    if (stream_min == 6144 && ring == 384 && kv_mode == 0 && T >= 6143)
                        std::printf("layout %s: %lld tokens, %llu bytes\n", mode.c_str(), (long long) T,
                                    (unsigned long long) full);
                    for (uint64_t budget : {uint64_t{255}, full / 3, full / 2, resident, full - 1, full}) {
                        uint64_t spare = budget;
                        const uint64_t loan = Prefill::bytes_needed(g, ss, T, false, &spare);
                        ++cases;
                        if (spare > budget || loan + spare != full || (budget == full / 2 && spare == 0) ||
                            (budget == resident && loan < staging) ||
                            !Prefill::layout_fits(g, ss, T, true, nullptr, nullptr, false, spare)) {
                            ++fails;
                            std::printf("  FAIL split layout=%s T=%lld budget=%llu spare=%llu loan=%llu\n",
                                        mode.c_str(), (long long) T, (unsigned long long) budget,
                                        (unsigned long long) spare, (unsigned long long) loan);
                        }
                    }
                }
            }
        }
        // Check the prediction slots, the short fused layout and the streamed ring transitions.
        if (kv_mode == 0 && (mode == "flash" || mode == "a3b")) {
            Prefill::set_stream_all_min(6144);
            Prefill::set_ring_depth(384);
            const bool flash = mode == "flash";
            if (flash) {
                const auto large = Prefill::bytes_needed(g, ss, 8192);
                for (int capacity : {6144, 6656, 7168, 8192}) {
                    qwada::prefill::HybridChunk hybrid;
                    hybrid.enable(capacity);
                    uint64_t used = 0, cap = 0;
                    ++cases;
                    if (Prefill::ring_slots_for(capacity) != 128 ||
                        !Prefill::layout_fits(g, ss, capacity, true, &used, &cap, false)) ++fails;
                }
                ++cases;
                if (Prefill::bytes_needed(g, ss, 8192) != large || Prefill::ring_slots_for(8192) != 256) ++fails;
            }
            for (const auto& [rows, prefix] : {std::pair{6143, 0}, {6144, 160}, {6400, 160}, {6401, 192},
                                              {7680, 192}, {7681, 224}, {12288, 224}, {12289, 0}}) {
                ++cases;
                const size_t expected = flash && prefix ? (size_t) prefix : SIZE_MAX;
                if (P::expert_stream_prefix(rows, 256) != expected || P::expert_stream_prefix(rows, 192) != SIZE_MAX) {
                    ++fails;
                    std::printf("  FAIL streamed prefix layout=%s rows=%d\n", mode.c_str(), rows);
                }
            }
            {   // the cache's experts: the live table after swaps, and the lent ones it marks not resident
                std::vector<uint8_t> held;
                const std::vector<int32_t> residency = {-1, 4, -1, 0, -1};
                const std::vector<std::pair<int32_t, int32_t>> lent = {{2, 7}};
                P::cached_experts(residency.data(), residency.size(), &lent, held);
                bool ok = held == std::vector<uint8_t>{0, 1, 1, 1, 0};
                P::cached_experts(residency.data(), residency.size(), nullptr, held);
                ok = ok && held == std::vector<uint8_t>{0, 1, 0, 1, 0};
                P::cached_experts(nullptr, residency.size(), nullptr, held);
                ++cases;
                if (!ok || held != std::vector<uint8_t>(residency.size(), 0)) {
                    ++fails;
                    std::printf("  FAIL cached experts layout=%s\n", mode.c_str());
                }
            }
            const auto predictions = [](int64_t capacity) {
                return qwada::prefill::detail::prediction_slots(capacity, (int) Prefill::ring_slots_for(capacity));
            };
            ++cases;
            if (Prefill::ring_slots_for(1024) != 64 ||
                Prefill::ring_slots_for(2048) != (flash ? 96 : 160) ||
                Prefill::ring_slots_for(4095) != (flash ? 96 : 160) ||
                Prefill::ring_slots_for(4096) != (flash ? 128 : 160) ||
                Prefill::ring_slots_for(6144) != 256 || predictions(4096) != (flash ? 96 : 64) ||
                predictions(6144) != 112 || predictions(16384) != 176) {
                ++fails;
                std::printf("  FAIL prediction ring layout=%s\n", mode.c_str());
            }
            // Absolute MMQ bounds must not overwrite another group's finished rows.
            std::vector<float> dm(57 * width), gu(57 * 2 * P::FF);
            for (int64_t first : {0, 1, 17, 56}) {
                float* base = P::group_gu(dm.data(), dm.data(), first);
                ++cases;
                if (base + first * 2 * P::FF != dm.data() + first * width ||
                    base + 57 * 2 * P::FF > dm.data() + dm.size() ||
                    P::group_gu(gu.data(), dm.data(), first) != gu.data()) {
                    ++fails;
                    std::printf("  FAIL gate/up bounds layout=%s\n", mode.c_str());
                }
            }
            uint64_t previous = 0;
            bool reduced = false;
            auto shape = qwada::kernels::qsa_real_shapes();
            shape.n_head = g.n_head;
            const int64_t cap = qwada::kernels::qsa_selection_width(qwada::kernels::kTopkMaxCells, shape);
            const int64_t blocks = qs.max_cells / shape.idx_block + 2;
            P::Alloc count;
            count.count_only = true;
            for (int64_t T = 1; T <= 32768; ++T) {
                const auto attention = P::gdn_set_bytes(T);
                const auto fused = P::fused_layout(T, true);
                const auto before = P::scratch_plan(T, g.n_expert, fused, attention, false);
                const auto after = P::scratch_plan(T, g.n_expert, fused, attention, true);
                const auto total = [&](const P::Scratch& s) {
                    return s.bytes(T) + (s.joined ? 0 : P::Alloc::padded(T * width * sizeof(float)));
                };
                bool ok = true;
                const auto separate = P::qsa_rows(count, T, cap, blocks, 256, 32, shape, false, ok);
                const auto shared = P::qsa_rows(count, T, cap, blocks, 256, 32, shape, true, ok);
                const auto old_plan = P::scratch_plan(T, g.n_expert, fused, std::max(attention, separate.live), true);
                const auto plan = P::scratch_plan(T, g.n_expert, fused, std::max(attention, shared.live), true, shared.logical);
                ++cases;
                if (!ok || shared.logical != separate.live || shared.live >= separate.live ||
                    plan.batch_bytes != old_plan.batch_bytes || plan.region < shared.live || total(plan) > total(old_plan)) {
                    std::printf("  FAIL QSA scratch layout=%s T=%lld\n", mode.c_str(), (long long) T);
                    ++fails;
                    break;
                }
                const uint64_t rows = std::min<uint64_t>(T, before.region / P::ple_row_bytes());
                const auto floats = [&](uint64_t cols) { return P::al256(rows * cols * sizeof(float)); };
                const auto ple = 3 * floats(g.hc * width) + floats(width) + floats(g.hc);
                ++cases;
                if (after.batch_bytes != before.region || total(after) > total(before) ||
                    after.region < ple || after.region * 3 < before.region * 2) {
                    std::printf("  FAIL compact scratch layout=%s T=%lld\n", mode.c_str(), (long long) T);
                    ++fails;
                    break;
                }
                reduced |= total(after) * 8 < total(before) * 7;
                const uint64_t full = Prefill::bytes_needed(g, ss, T);
                const uint64_t budget = full / 2;
                uint64_t spare = budget;
                const uint64_t loan = Prefill::bytes_needed(g, ss, T, false, &spare);
                ++cases;
                if (full < previous || spare > budget || loan + spare != full ||
                    !Prefill::layout_fits(g, ss, T, true, nullptr, nullptr, false, spare)) {
                    ++fails;
                    std::printf("  FAIL mixed rows layout=%s T=%lld, previous=%llu now=%llu\n",
                                mode.c_str(), (long long) T, (unsigned long long) previous, (unsigned long long) full);
                    break;
                }
                previous = full;
            }
            if (P::mmq_plan().any && !P::mmq_plan().fallback && !reduced) {
                std::printf("  FAIL no scratch savings layout=%s\n", mode.c_str());
                ++fails;
            }
        }
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
