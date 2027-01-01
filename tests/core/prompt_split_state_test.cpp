// tests/core/prompt_split_state_test.cpp - the prompt-time layer split's state moves, at the model's geometry and for
// every KV format: a layer range's state from a whole session into a prompt session carved for that range
// (session_copy_state through StagedCopy), the range's new cells back, and the range into a whole-model checkpoint
// (conversation_checkpoint_save_layers). Every byte is checked against the source, the rest against what was there.
// With KV streaming the whole session's cells are its host copy.
#include "qwada/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "qwada/models/qwen4exp/decode/layer.hpp"
#include "qwada/models/qwen4exp/decode/session.hpp"
#include "qwada/core/staged_copy.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q4.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q8.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace qwada::core;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

std::mt19937_64 g_rng(7);

void fill(void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    for (uint8_t& b : h) b = (uint8_t) g_rng();
    cudaMemcpy(d, h.data(), bytes, cudaMemcpyDefault);
}
std::vector<uint8_t> get(const void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    cudaMemcpy(h.data(), d, bytes, cudaMemcpyDefault);
    return h;
}

// one QSA array: its bytes (a streamed state's cells: its host copy) and its bytes per KV page (0: not paged)
struct Arr { const void* p; uint64_t page, bytes; };

std::vector<Arr> arrays(const QsaState& st, const ModelGeometry& g) {
    qwada::kernels::QsaShapes s = qwada::kernels::qsa_real_shapes();
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size, n = (uint64_t) st.n_pages;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / qwada::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * qwada::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const bool h = st.kv_mode == 1;
    std::vector<Arr> v;
    if (st.kv_hybrid) v = {{st.k_q, code, 0}, {st.k_scale, scale, 0}, {st.v_q4, q4, 0}};
    else if (st.kv_q4) v = {{h ? st.host.k_q4 : st.k_q4, q4, 0}, {h ? st.host.v_q4 : st.v_q4, q4, 0}};
    else if (st.kv_int8)
        v = {{h ? st.host.k_q : st.k_q, code, 0}, {h ? st.host.v_q : st.v_q, code, 0},
             {h ? st.host.k_scale : st.k_scale, scale, 0}, {h ? st.host.v_scale : st.v_scale, scale, 0}};
    else v = {{h ? st.host.k_pool : st.k_pool, code * 2, 0}, {h ? st.host.v_pool : st.v_pool, code * 2, 0}};
    for (Arr& a : v) a.bytes = a.page * n;
    const uint64_t row = (uint64_t) g.idx_key_dim * 4;
    v.push_back({st.idx_pooled, row, row * (uint64_t) st.idx_pooled_rows});   // "page": one pooled row
    v.push_back({st.idx_tail, 0, (uint64_t) (s.idx_block - 1) * row});
    v.push_back({st.idx_dead, 0, row});
    v.push_back({st.idx_block_pos, 0, 4});
    return v;
}

void fill_state(const SessionState& s, const ModelGeometry& g, uint64_t gdn_row) {
    fill(s.gdn_state, (size_t) (s.gdn_alloc * (int64_t) gdn_row));
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        for (const Arr& a : arrays(s.qsa_states[s.qsa_ord0 + j], g)) fill(const_cast<void*>(a.p), a.bytes);
}

// [lo, hi) of the bytes of `got` equal `want`'s, the rest `before`'s
bool range_is(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, const std::vector<uint8_t>& before,
              uint64_t lo, uint64_t hi) {
    for (uint64_t i = 0; i < got.size(); ++i)
        if (got[i] != (i >= lo && i < hi ? want[i] : before[i])) return false;
    return true;
}

void run_format(const char* name, bool int8, bool q4, bool hybrid, int dst_dev, bool streamed = false) {
    qsa_set_kv_int8(int8);
    qsa_set_kv_q4(q4);
    qsa_set_kv_hybrid(hybrid);
    const ModelGeometry g;
    // cell bounds mid-page and mid-block; a streamed session needs more cells than it keeps in VRAM
    const int64_t K = 10, cells = streamed ? qsa_kv_resident_min() + 3000 : 2600, lb = 37, a0 = 1001, c1 = 2302;
    const int64_t I = g.qsa_interval, g0 = lb - lb / I, q0 = lb / I;
    std::string err;
    ConversationStateSizes z;
    CHECK(conversation_state_sizes(g, z, err));
    const uint64_t gdn_row = z.gdn / (uint64_t) g.n_gdn_layers();
    // the whole session on device 0, the prompt session of layers [lb, n_layers) on `dst_dev`
    SessionState ss, ps;
    void* sb = nullptr;
    void* pb = nullptr;
    cudaSetDevice(0);
    qsa_set_kv_resident(streamed ? qsa_kv_resident_min() : 0);
    const uint64_t sbytes = session_bytes(g, cells, K);
    CHECK(cudaMalloc(&sb, sbytes) == cudaSuccess && session_init(g, cells, K, sb, ss) > 0);
    qsa_set_kv_resident(0);
    CHECK(ss.qsa_states[ss.qsa_primary()].kv_mode == (streamed ? 1 : 0));
    cudaSetDevice(dst_dev);
    const uint64_t pbytes = prompt_session_bytes(g, cells, lb, g.n_layers);
    CHECK(cudaMalloc(&pb, pbytes) == cudaSuccess);
    prompt_session_carve(g, cells, K, pb, ps, lb, g.n_layers);
    CHECK(ps.gdn_ord0 == g0 && ps.gdn_alloc == g.n_gdn_layers() - g0 && ps.qsa_ord0 == q0 &&
          ps.qsa_alloc == g.n_qsa_layers() - q0);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    prompt_session_clear(ps, g, st);
    cudaStreamSynchronize(st);
    cudaSetDevice(0);
    fill_state(ss, g, gdn_row);
    StagedCopy in, back;
    CHECK(in.init(0, dst_dev, 1u << 20, err) && back.init(dst_dev, 0, 3u << 18, err));   // pieces off every array size
    const DeviceCopy copy_in = [&](void* d, const void* s, uint64_t n) { return in.copy(d, s, n, err); };
    const DeviceCopy copy_back = [&](void* d, const void* s, uint64_t n) { return back.copy(d, s, n, err); };
    // ---- in: the range's state and its cells [0, a0)
    CHECK(session_copy_state(ps, ss, g, lb, g.n_layers, 0, a0, copy_in, err) && in.wait(err));
    CHECK(get(ps.gdn_state, ps.gdn_alloc * gdn_row) ==
          get((const uint8_t*) ss.gdn_state + g0 * gdn_row, ps.gdn_alloc * gdn_row));
    qwada::kernels::QsaShapes s = qwada::kernels::qsa_real_shapes();
    for (int64_t q = q0; q < g.n_qsa_layers(); ++q) {
        const std::vector<Arr> from = arrays(ss.qsa_states[q], g), to = arrays(ps.qsa_states[q], g);
        CHECK(from.size() == to.size());
        for (size_t i = 0; i < from.size() && i < to.size(); ++i) {
            // the pages (or pooled rows) the cells reach, every byte of the unpaged arrays
            uint64_t n = to[i].bytes;
            if (to[i].page > 0)
                n = i + 4 == to.size() ? std::min<uint64_t>(to[i].bytes, (uint64_t) (a0 / s.idx_block + 2) * to[i].page)
                                       : (uint64_t) ((a0 + s.page_size - 1) / s.page_size) * to[i].page;
            CHECK(get(to[i].p, n) == get(from[i].p, n));
        }
    }
    // ---- the stage reads its cells [a0, c1); then they go back, and nothing else of the whole session moves
    std::vector<std::vector<uint8_t>> before;
    cudaSetDevice(dst_dev);
    fill_state(ps, g, gdn_row);
    cudaSetDevice(0);
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q)
        for (const Arr& a : arrays(ss.qsa_states[q], g)) before.push_back(get(a.p, a.bytes));
    const std::vector<uint8_t> gdn_before = get(ss.gdn_state, ss.gdn_alloc * gdn_row), ple_before = get(ss.ple_hist, z.ple);
    CHECK(session_copy_state(ss, ps, g, lb, g.n_layers, a0, c1, copy_back, err) && back.wait(err));
    CHECK(get(ss.ple_hist, z.ple) == ple_before);   // the range does not reach layer 1: the PLE window stays
    std::vector<uint8_t> gdn_want = gdn_before;
    {
        const std::vector<uint8_t> p = get(ps.gdn_state, ps.gdn_alloc * gdn_row);
        std::copy(p.begin(), p.end(), gdn_want.begin() + (std::ptrdiff_t) (g0 * gdn_row));
    }
    CHECK(get(ss.gdn_state, ss.gdn_alloc * gdn_row) == gdn_want);
    size_t k = 0;
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q) {
        const std::vector<Arr> to = arrays(ss.qsa_states[q], g);
        for (size_t i = 0; i < to.size(); ++i, ++k) {
            const std::vector<uint8_t> got = get(to[i].p, to[i].bytes);
            if (q < q0) {
                CHECK(got == before[k]);
                continue;
            }
            const std::vector<uint8_t> want = get(arrays(ps.qsa_states[q], g)[i].p, to[i].bytes);
            uint64_t lo = 0, hi = to[i].bytes;
            if (to[i].page > 0 && i + 4 == to.size()) {   // the pooled rows the cells reach and the spare one after
                lo = (uint64_t) (a0 / s.idx_block) * to[i].page;
                hi = std::min<uint64_t>(to[i].bytes, (uint64_t) (c1 / s.idx_block + 2) * to[i].page);
            } else if (to[i].page > 0) {
                lo = (uint64_t) (a0 / s.page_size) * to[i].page;
                hi = (uint64_t) ((c1 + s.page_size - 1) / s.page_size) * to[i].page;
            }
            CHECK(range_is(got, want, before[k], lo, hi));
        }
    }
    // ---- a whole-model checkpoint with the range's running state from the prompt session
    ConversationCheckpoint c;
    c.ids.assign((size_t) c1, 1);
    CHECK(conversation_checkpoint_save(c, ss, g, err));
    fill_state(ss, g, gdn_row);   // the whole session moves on; the checkpoint keeps the range's state from `ps`
    ConversationCheckpoint w = c;
    CHECK(conversation_checkpoint_save_layers(w, ps, g, lb, g.n_layers, err));
    std::vector<uint8_t> want(c.state_a.begin(), c.state_a.end());
    {
        const std::vector<uint8_t> p = get(ps.gdn_state, ps.gdn_alloc * gdn_row);
        std::copy(p.begin(), p.end(), want.begin() + (std::ptrdiff_t) (g0 * gdn_row));
    }
    CHECK(std::vector<uint8_t>(w.state_a.begin(), w.state_a.end()) == want);
    CHECK(std::vector<uint8_t>(w.state_b.begin(), w.state_b.end()) == std::vector<uint8_t>(c.state_b.begin(), c.state_b.end()));
    for (int64_t q = 0; q < g.n_qsa_layers(); ++q) {
        auto slice = [q](const CheckpointBytes& b, uint64_t each) {
            return std::vector<uint8_t>(b.begin() + (std::ptrdiff_t) (q * each), b.begin() + (std::ptrdiff_t) ((q + 1) * each));
        };
        if (q < q0) {
            CHECK(slice(w.state_c, z.tail) == slice(c.state_c, z.tail) && slice(w.state_d, z.dead) == slice(c.state_d, z.dead) &&
                  slice(w.state_e, z.block_pos) == slice(c.state_e, z.block_pos));
        } else {   // (arrays() ends with the tail, the spare key and the block position)
            const std::vector<Arr> a = arrays(ps.qsa_states[q], g);
            const size_t n = a.size();
            CHECK(slice(w.state_c, z.tail) == get(a[n - 3].p, z.tail) && slice(w.state_d, z.dead) == get(a[n - 2].p, z.dead) &&
                  slice(w.state_e, z.block_pos) == get(a[n - 1].p, z.block_pos));
        }
    }
    // a range the session does not hold is refused
    CHECK(!conversation_checkpoint_save_layers(w, ps, g, lb - 4, g.n_layers, err));
    CHECK(!session_copy_state(ss, ps, g, lb - 4, g.n_layers, a0, c1, copy_back, err));
    std::printf("prompt_split_state_test: %s KV%s, tier card CUDA%d: %s\n", name, streamed ? " streamed" : "", dst_dev,
                g_fail ? "FAILED" : "ok");
    cudaSetDevice(dst_dev);
    cudaStreamDestroy(st);
    cudaFree(pb);
    delete[] ps.qsa_states;
    cudaSetDevice(0);
    session_release(ss);
    cudaFree(sb);
}

// A lazy session holds nothing until its first cells, gets them zeroed, and gives everything back.
void run_lazy(bool streamed) {
    qsa_set_kv_int8(true);
    qsa_set_kv_q4(false);
    qsa_set_kv_hybrid(false);
    const ModelGeometry g;
    const int64_t K = 10, floor = 4096, cells = streamed ? qsa_kv_resident_min() + 3000 : 9000;
    const size_t gdn = (size_t) session_bytes(g, cells, K) - (size_t) session_bytes(g, cells, K, 0, -1, true);
    std::string err;
    SessionState s;
    void* b = nullptr;
    qsa_set_kv_resident(streamed ? qsa_kv_resident_min() : 0);
    qsa_set_kv_elastic(floor);
    CHECK(cudaMalloc(&b, session_bytes(g, cells, K, 0, -1, true)) == cudaSuccess &&
          session_init(g, cells, K, b, s, 0, -1, true) > 0);
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    CHECK(s.lazy() && session_kv_cells(s) == 0 && session_kv_mapped_bytes(s) == 0);
    session_zero(s, g, nullptr, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const uint64_t first = session_kv_grow_bytes(s, floor);
    for (int turn = 0; turn < 2; ++turn) {
        CHECK(session_kv_map(s, floor, err) && session_kv_cells(s) >= floor && session_kv_mapped_bytes(s) == first);
        const std::vector<uint8_t> state = get(s.gdn_state, gdn);
        CHECK(std::all_of(state.begin(), state.end(), [](uint8_t v) { return v == 0; }));
        fill(s.gdn_state, gdn);
        CHECK(session_kv_map(s, cells, err) && session_kv_cells(s) >= cells && session_kv_unmap(s, 0, err));
        CHECK(session_kv_cells(s) == 0 && session_kv_mapped_bytes(s) == 0);
    }
    std::printf("prompt_split_state_test: lazy session%s: %s\n", streamed ? ", streamed" : "", g_fail ? "FAILED" : "ok");
    session_release(s);
    cudaFree(b);
}
// A streamed session whose pools may hold every cell: at home while they do, through growth, a smaller pool and back, a
// reload from the host copy and a copy into another session.
void run_pool() {
    qsa_set_kv_int8(true);
    qsa_set_kv_q4(false);
    qsa_set_kv_hybrid(false);
    const ModelGeometry g;
    const int64_t K = 10, floor = 4096, cells = 32768, held = 13001;
    std::string err;
    SessionState a, b;
    void *ab = nullptr, *bb = nullptr;
    qsa_set_kv_resident(-1);
    qsa_set_kv_elastic(floor);
    const uint64_t bytes = session_bytes(g, cells, K);
    CHECK(cudaMalloc(&ab, bytes) == cudaSuccess && session_init(g, cells, K, ab, a) > 0);
    CHECK(cudaMalloc(&bb, bytes) == cudaSuccess && session_init(g, cells, K, bb, b) > 0);
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    const qwada::kernels::QsaShapes s = qwada::kernels::qsa_real_shapes();
    const size_t codes = (size_t) held * g.n_head_kv * g.head_dim, scales = codes / qwada::kernels::KV_Q8_GROUP * 2;
    // the slots' bytes of the held cells against a host copy's, every layer
    auto same = [&](const SessionState& x, const SessionState& y) {
        bool ok = true;
        for (int64_t j = 0; j < x.qsa_alloc; ++j) {
            const QsaState &p = x.qsa_states[j], &q = y.qsa_states[j];
            ok = ok && get(p.k_q, codes) == get(q.host.k_q, codes) && get(p.v_q, codes) == get(q.host.v_q, codes) &&
                 get(p.k_scale, scales) == get(q.host.k_scale, scales) && get(p.v_scale, scales) == get(q.host.v_scale, scales);
            const std::vector<uint8_t> t = get(p.page_table, (size_t) (held / s.page_size) * 4);
            for (int64_t i = 0; i < held / s.page_size; ++i) ok = ok && ((const int32_t*) t.data())[i] == (int32_t) i;
        }
        return ok;
    };
    CHECK(a.qsa_states[0].kv_mode == 1 && session_kv_pool(a) >= cells);
    session_zero(a, g, nullptr, nullptr);
    session_zero(b, g, nullptr, nullptr);
    CHECK(session_kv_window(a, floor) && !session_kv_pool_covers(a, held));
    CHECK(session_kv_map(a, 2 * floor, err) && session_kv_window(a, 2 * floor));   // grown before anything past it was written
    CHECK(session_kv_map(a, held, err) && session_kv_window(a, held));
    for (int64_t j = 0; j < a.qsa_alloc; ++j) {
        const QsaState& q = a.qsa_states[j];
        fill(q.host.k_q, codes); fill(q.host.v_q, codes); fill(q.host.k_scale, scales); fill(q.host.v_scale, scales);
        qsa_kv_reload(q, g, held, nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess && session_kv_at_home(a, held) && same(a, a));
    // a smaller pool gives VRAM back and keeps the cells; what is past it streams, and it comes home when it fits again
    const uint64_t mapped = session_kv_mapped_bytes(a), less = session_kv_bytes_for(a, held, 2 * floor);
    session_kv_set_pool(a, 2 * floor);
    CHECK(session_kv_unmap(a, session_kv_cells(a), err) && session_kv_cells(a) >= held && session_kv_mapped_bytes(a) < mapped &&
          session_kv_mapped_bytes(a) >= less);
    CHECK(session_kv_at_home(a, 2 * floor) && !session_kv_at_home(a, held) && !session_kv_bring_home(a, g, held));
    CHECK(!session_kv_window(a, held) && !session_kv_at_home(a, 1));
    session_kv_set_pool(a, 4 * floor);
    CHECK(session_kv_cells(a) < held && session_kv_map(a, held, err) && !session_kv_at_home(a, held) &&
          session_kv_pool_covers(a, held));
    CHECK(session_kv_bring_home(a, g, held) && session_kv_at_home(a, held) && same(a, a));
    // its keys copied to RAM, all but the floor's cells given back, and everything as it was once they are back
    {
        const size_t key = (size_t) session_key_bytes(a, g, held) / (size_t) a.qsa_alloc;
        for (int64_t j = 0; j < a.qsa_alloc; ++j) fill((uint8_t*) a.qsa_states[j].idx_pooled, key);
        std::vector<std::vector<uint8_t>> keys;
        for (int64_t j = 0; j < a.qsa_alloc; ++j) keys.push_back(get(a.qsa_states[j].idx_pooled, key));
        std::vector<uint8_t> ram(key * (size_t) a.qsa_alloc);
        CHECK(key >= (size_t) (held / s.idx_block) * (size_t) g.idx_key_dim * 4 && session_keys_copy(a, g, held, ram.data(), true, err));
        CHECK(session_kv_unmap(a, floor, err) && session_kv_cells(a) < held);
        CHECK(session_kv_map(a, held, err) && !session_kv_at_home(a, held) && session_keys_copy(a, g, held, ram.data(), false, err));
        for (int64_t j = 0; j < a.qsa_alloc; ++j) CHECK(get(a.qsa_states[j].idx_pooled, key) == keys[(size_t) j]);
        CHECK(session_kv_bring_home(a, g, held) && same(a, a));
    }
    // into another session, from the slots and from the host copy
    CHECK(session_kv_map(b, held, err));
    for (const bool home : {true, false}) {
        if (!home) CHECK(!session_kv_window(a, cells));
        for (int64_t j = 0; j < b.qsa_alloc; ++j) {
            const QsaState& q = b.qsa_states[j];
            cudaMemset(q.host.k_q, 0x7f, codes);
            cudaMemset(q.k_q, 0x7f, codes);
            CHECK(conversation_kv_copy(a.qsa_states[j], q, g, held, true, err));
        }
        CHECK(cudaDeviceSynchronize() == cudaSuccess && session_kv_at_home(b, held) && same(b, a) && same(b, b));
    }
    std::printf("prompt_split_state_test: a streamed session's pools: %s\n", g_fail ? "FAILED" : "ok");
    for (SessionState* x : {&a, &b}) session_release(*x);
    cudaFree(ab);
    cudaFree(bb);
}

// Sessions that share RAM: whole in VRAM without any, then streamed from it, home again, with every held cell as it was
// in each place, and saves, restores and copies between sessions in either state.
void run_shared_ram() {
    qsa_set_kv_int8(true);
    qsa_set_kv_q4(false);
    qsa_set_kv_hybrid(false);
    const ModelGeometry g;
    const int64_t K = 10, floor = 4096, cells = 32768, held = 13001;
    std::string err;
    RamPool pool;
    if (!pool.open(uint64_t{420} << 20, err)) {
        std::printf("prompt_split_state_test: shared RAM: %s, skipped\n", err.c_str());
        return;
    }
    qsa_set_kv_ram(&pool);
    qsa_set_kv_resident(-1);
    qsa_set_kv_elastic(floor);
    SessionState a, b;
    void *ab = nullptr, *bb = nullptr;
    const uint64_t bytes = session_bytes(g, cells, K);
    CHECK(cudaMalloc(&ab, bytes) == cudaSuccess && session_init(g, cells, K, ab, a) > 0);
    CHECK(cudaMalloc(&bb, bytes) == cudaSuccess && session_init(g, cells, K, bb, b) > 0);
    qsa_set_kv_elastic(0);
    qsa_set_kv_resident(0);
    const size_t codes = (size_t) held * g.n_head_kv * g.head_dim, scales = codes / qwada::kernels::KV_Q8_GROUP * 2;
    using Bytes = std::vector<std::vector<uint8_t>>;
    auto slots = [&](const SessionState& x) {
        Bytes r;
        for (int64_t j = 0; j < x.qsa_alloc; ++j) {
            const QsaState& q = x.qsa_states[j];
            r.push_back(get(q.k_q, codes)); r.push_back(get(q.v_q, codes));
            r.push_back(get(q.k_scale, scales)); r.push_back(get(q.v_scale, scales));
        }
        return r;
    };
    auto ram = [&](const SessionState& x) {
        Bytes r;
        for (int64_t j = 0; j < x.qsa_alloc; ++j) {
            const auto& q = x.qsa_states[j].host;
            r.push_back(get(q.k_q, codes)); r.push_back(get(q.v_q, codes));
            r.push_back(get(q.k_scale, scales)); r.push_back(get(q.v_scale, scales));
        }
        return r;
    };
    session_zero(a, g, nullptr, nullptr);
    session_zero(b, g, nullptr, nullptr);
    CHECK(!session_kv_in_ram(a) && pool.free_bytes() == pool.bytes());
    CHECK(session_kv_window(a, floor) && session_kv_map(a, held, err) && session_kv_window(a, held));
    for (int64_t j = 0; j < a.qsa_alloc; ++j) {
        const QsaState& q = a.qsa_states[j];
        fill(q.k_q, codes); fill(q.v_q, codes); fill(q.k_scale, scales); fill(q.v_scale, scales);
        cudaMemset(q.host.k_q, 0x7f, codes);   // what a window writes for a RAM copy that is not there
    }
    const Bytes want = slots(a);
    // more than the pool holds changes nothing; the held cells fit
    CHECK(!session_kv_ram_resize(a, g, cells, err) && !session_kv_in_ram(a) && pool.free_bytes() == pool.bytes());
    const uint64_t need = session_kv_ram_bytes(a, held);
    CHECK(session_kv_ram_resize(a, g, held, err) && session_kv_in_ram(a) && session_kv_ram_cells(a) >= held &&
          pool.bytes() - pool.free_bytes() == need && ram(a) == want && session_kv_at_home(a, held));
    CHECK(session_kv_cells(a) >= held && session_kv_cells(a) <= session_kv_ram_cells(a));
    CHECK(!session_kv_ram_resize(b, g, held, err) && !session_kv_in_ram(b));
    // it counts every cell its pieces hold, so growing into them takes nothing
    CHECK(session_kv_ram_held(a) == need && session_kv_ram_bytes(a, session_kv_ram_cells(a) + 1) > need);
    // a smaller pool: the RAM has every cell, and they come home from there
    session_kv_set_pool(a, 2 * floor);
    CHECK(session_kv_unmap(a, session_kv_cells(a), err) && !session_kv_window(a, held) && ram(a) == want);
    // saved, restored and copied while it streams, into a session without RAM
    CHECK(session_kv_map(b, held, err) && !session_kv_in_ram(b));
    for (int64_t j = 0; j < a.qsa_alloc; ++j) {
        ConversationKv image;
        uint64_t print = 0;
        CHECK(conversation_kv_save(image, a.qsa_states[j], g, held, true, err));
        CHECK(conversation_kv_restore(image, b.qsa_states[j], g, held, true, err));
        CHECK(conversation_kv_verify(image, b.qsa_states[j], g, held, true, print, err));
    }
    CHECK(session_kv_at_home(b, held) && slots(b) == want);
    for (int64_t j = 0; j < a.qsa_alloc; ++j) {
        cudaMemset(b.qsa_states[j].k_q, 0x7f, codes);
        CHECK(conversation_kv_copy(a.qsa_states[j], b.qsa_states[j], g, held, true, err));
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess && session_kv_at_home(b, held) && slots(b) == want);
    // home again without the RAM, which the other session then takes
    session_kv_set_pool(a, 4 * floor);
    CHECK(session_kv_map(a, held, err) && session_kv_bring_home(a, g, held) && session_kv_ram_resize(a, g, 0, err));
    CHECK(!session_kv_in_ram(a) && pool.free_bytes() == pool.bytes() && session_kv_at_home(a, held) && slots(a) == want);
    CHECK(session_kv_ram_resize(b, g, held, err) && ram(b) == want && slots(a) == want);
    // and back from a session without RAM into the one that has some
    for (int64_t j = 0; j < a.qsa_alloc; ++j) {
        const QsaState& q = b.qsa_states[j];
        cudaMemset(q.k_q, 0x7f, codes);
        std::memset(q.host.k_q, 0x7f, codes);
        CHECK(conversation_kv_copy(a.qsa_states[j], q, g, held, true, err));
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess && ram(b) == want && slots(b) == want);
    // a copy past what a session without RAM has in VRAM is refused
    session_kv_set_pool(a, 2 * floor);
    CHECK(session_kv_unmap(a, session_kv_cells(a), err));
    CHECK(!conversation_kv_copy(b.qsa_states[0], a.qsa_states[0], g, held, true, err));
    std::printf("prompt_split_state_test: sessions sharing RAM: %s\n", g_fail ? "FAILED" : "ok");
    for (SessionState* x : {&a, &b}) session_release(*x);
    CHECK(pool.free_bytes() == pool.bytes());
    qsa_set_kv_ram(nullptr);
    cudaFree(ab);
    cudaFree(bb);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("prompt_split_state_test: no GPU, skipped\n");
        return 77;
    }
    for (int dev : {0, n > 1 ? 1 : 0}) {
        run_format("fp16", false, false, false, dev);
        run_format("int8", true, false, false, dev);
        run_format("q4", false, true, false, dev);
        run_format("hybrid K8V4", false, false, true, dev);
        run_format("fp16", false, false, false, dev, true);
        run_format("int8", true, false, false, dev, true);
        run_format("q4", false, true, false, dev, true);
        if (n < 2) break;
    }
    run_lazy(false);
    run_lazy(true);
    run_pool();
    run_shared_ram();
    if (g_fail) { std::printf("prompt_split_state_test: %d failures\n", g_fail); return 1; }
    std::printf("prompt_split_state_test: ok\n");
    return 0;
}
