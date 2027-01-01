// src/models/qwen4exp/serve/idle_keys.cpp - idle conversations whose VRAM others use meanwhile.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

namespace qwada::models::qwen4exp::serve {

// A streamed conversation's K/V has its host copy already.  Its indexer keys have none: with a copy of them, idle
// conversation `b` (-1: the solo session's) keeps its slot and gives back all but the floor's cells.  False when it
// stays as it is (`e` empty) or the device failed (`e` set).  The device is idle.
bool QfnRuntime::keys_to_ram(int b, std::string& e) {
    qwada::core::SessionState& u = b >= 0 ? *bslot_ss[0][(size_t) b] : ss;
    if (qwada::core::qsa_kv_ram() != nullptr || !stages.empty() || !qwada::core::session_kv_in_ram(u) || kvd.holds(u))
        return false;
    const auto t0 = Clock::now();
    const int64_t cells = b >= 0 ? (int64_t) bs[(size_t) b].ids.size()
                                 : (int64_t) (solo_out != nullptr ? solo_out->live : live).size();
    const int64_t had = qwada::core::session_kv_cells(u);
    const uint64_t bytes = qwada::core::session_key_bytes(u, g, cells);
    if (cells <= kv_floor || cells > had || !capture_admit(bytes, conversation_floor())) return false;
    KeysInRam keys{cells, {}};
    void* ram = nullptr;
    if (cudaMallocHost(&ram, (size_t) bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    keys.ram.reset((uint8_t*) ram);
    if (!qwada::core::session_keys_copy(u, g, cells, keys.ram.get(), true, e)) return false;
    const uint64_t mapped = qwada::core::session_kv_mapped_bytes(u);
    if (!qwada::core::session_kv_unmap(u, kv_floor, e)) { e = "elastic KV: " + e; return false; }
    keys_in_ram[u.qsa_states] = std::move(keys);
    ++kv_moves;
    qwada::log::info("qwada serve", "%s's idle conversation, %lld tokens: %llu MiB of keys to RAM, %llu MiB of VRAM back, "
                     "in %.0f ms", b >= 0 ? ("slot " + std::to_string(b)).c_str() : "the solo session", (long long) cells,
                     (unsigned long long) (bytes >> 20),
                     (unsigned long long) ((mapped - qwada::core::session_kv_mapped_bytes(u)) >> 20),
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// Before anything reads session `s` again: its cells backed and its keys in them.  False as kv_fit.
bool QfnRuntime::keys_back(qwada::core::SessionState& s, std::string& e) {
    const auto it = keys_in_ram.find(s.qsa_states);
    if (it == keys_in_ram.end()) return true;
    const auto t0 = Clock::now();
    const int64_t cells = it->second.cells;
    if (!kv_fit(s, cells, e)) return false;
    if (!qwada::core::session_keys_copy(s, g, cells, it->second.ram.get(), false, e)) return false;
    keys_in_ram.erase(it);
    qwada::log::info("qwada serve", "an idle conversation of %lld tokens has its keys in VRAM again, in %.0f ms",
                     (long long) cells, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

}  // namespace qwada::models::qwen4exp::serve
