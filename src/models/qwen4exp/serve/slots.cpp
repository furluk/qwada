// src/models/qwen4exp/serve/slots.cpp - slots operations.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace qwada::models::qwen4exp::serve {

// a view of the solo session carrying slot b's state: what the request path and the solo verifier work on for a
// request that runs in that slot
void QfnRuntime::make_view(qwada::core::SessionState& v, int b) {
    const qwada::core::SessionState& t = *bslot_ss[0][(size_t) b];
    v = ss;
    v.gdn_state = t.gdn_state;
    v.gdn_arena = t.gdn_arena;
    v.kv_extra = t.kv_extra;
    v.qsa_states = t.qsa_states;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// the session a request just left behind (its prompt) -> slot b's sessions, on every stage
bool QfnRuntime::copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) {
    const int64_t upto = (int64_t) ids.size();
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        qwada::core::SessionState& from = k == 0 ? *rsp : stages[k - 1]->ss;
        qwada::core::SessionState& to = *bslot_ss[k][(size_t) b];
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const qwada::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        // the elastic KV: the slot backs the copied cells and its room past them, and gives back the rest
        if (k == 0 && (!kv_fit(to, upto + kKvGrowCells, e) || !kv_release(to, upto + kKvGrowCells, e)))
            return false;
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
        qwada::core::ConversationCheckpoint ck;
        ck.ids = ids;
        if (!qwada::core::conversation_checkpoint_save(ck, from, g, e) ||
            !qwada::core::conversation_checkpoint_restore(ck, to, g, e))
            return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            qwada::core::ConversationKv img;
            if (!qwada::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                return false;
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
            if (!qwada::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch admission: device sync failed"; return false; }
    }
    return !batch_spec || move_draft(main_store(), b, upto, e);
}

bool QfnRuntime::hold_slot(int b, const ConvCheckpoint* at, std::string& e) {
    slot_held = SlotHeld{};
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    slot_held.ck.resize(bslot_ss.size());
    slot_held.kv.resize(bslot_ss.size());
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        qwada::core::SessionState& from = *bslot_ss[k][(size_t) b];
        const qwada::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        if (from.gdn_state == to.gdn_state) continue;
        const qwada::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot hold: device sync failed"; return false; }
        if (at == nullptr) {
            slot_held.ck[k].ids = bs[(size_t) b].ids;
            if (!qwada::core::conversation_checkpoint_save(slot_held.ck[k], from, g, e)) return false;
        }
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            slot_held.kv[k].emplace_back();
            if (!qwada::core::conversation_kv_save(slot_held.kv[k].back(), from.qsa_states[from.qsa_ord0 + j], g,
                                                    upto, true, e))
                return false;
            if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot hold: device sync failed"; return false; }
        }
    }
    slot_held.b = b;
    return true;
}

// slot b's sessions -> the main ones (the reverse of copy_to_slot): a request that continues the
// conversation an idle slot holds reads on from there.  Every stage, the same calls.
// `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
bool QfnRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    if (at != nullptr && at->stage_parts.size() != stages.size()) { e = "a checkpoint without its stage parts"; return false; }
    const bool held = slot_held.b == b;
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        qwada::core::SessionState& from = *bslot_ss[k][(size_t) b];
        qwada::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const qwada::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
        if (at != nullptr) {
            if (!qwada::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                return false;
        } else if (held) {
            if (!qwada::core::conversation_checkpoint_restore(slot_held.ck[k], to, g, e)) return false;
        } else {
            qwada::core::ConversationCheckpoint ck;
            ck.ids = bs[(size_t) b].ids;
            if (!qwada::core::conversation_checkpoint_save(ck, from, g, e) ||
                !qwada::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
        }
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            // the slot's cells straight into the request's session (a held slot's from its RAM copy)
            if (held ? !qwada::core::conversation_kv_restore(slot_held.kv[k][(size_t) j],
                                                              to.qsa_states[to.qsa_ord0 + j], g, upto, true, e)
                     : !qwada::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                           to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { e = "batch slot restore: device sync failed"; return false; }
    }
    if (batch_spec && !copy_draft(b, main_store(), upto, e)) return false;
    if (held) {
        slot_held = SlotHeld{};
        drop_draft(b);
    }
    return true;
}

int QfnRuntime::main_store() const { return dflash2 ? dflash2->main_store() : mtp.main_store(); }

// a conversation's draft state (the draft layer's K/V, the block drafter's context) from one store into another
bool QfnRuntime::move_draft(int from, int to, int64_t cells, std::string& e) {
    if (mtp_on && !mtp.copy_store(from, to, cells, e)) return false;
    if (dflash2) dflash2->move_store(from, to);
    return true;
}

void QfnRuntime::drop_draft(int store) {
    if (!dflash2) return;
    dflash2->trim_store(store, 0);
    grant_prefix((int64_t) dflash2->prefix_bytes(0, store), store);
}

// the same, where the conversation goes on in both
bool QfnRuntime::copy_draft(int from, int to, int64_t cells, std::string& e) {
    return (!mtp_on || mtp.copy_store(from, to, cells, e)) && (!dflash2 || dflash2->copy_store(from, to, cells, e));
}

// the solo conversation's draft K/V from slot 0's store back into the main sequence once a request in another slot
// has drafted there; `keep` false: the solo session gave its cells to that request, nothing comes back
void QfnRuntime::solo_draft_back(bool keep) {
    if (!solo_draft_in0) return;
    solo_draft_in0 = false;
    std::string e;
    if (keep && live_ok && !live.empty() && !move_draft(0, main_store(), (int64_t) live.size(), e))
        qwada::log::warn("qwada serve", "the solo conversation's draft K/V: %s", e.c_str());
}

// hashes of everything slot b's sessions hold for its first `upto` tokens, per part (GDN state, PLE history,
// indexer tails, dead rows, block positions, K, V, scales, pooled rows), for comparing a slot's state window by
// window against another run of the same request
bool QfnRuntime::slot_digest(int b, int64_t upto, uint64_t* part) {
    for (int i = 0; i < 10; ++i) part[i] = 1469598103934665603ull;
    auto mix = [&](int i, const uint8_t* p, size_t n) {
        uint64_t h = part[i];
        size_t k = 0;
        for (; k + 8 <= n; k += 8) {
            uint64_t w;
            std::memcpy(&w, p + k, 8);
            h = (h ^ w) * 1099511628211ull;
            h ^= h >> 29;
        }
        for (; k < n; ++k) h = (h ^ p[k]) * 1099511628211ull;
        part[i] = h;
    };
    std::string e;
    const qwada::core::SessionState& from = *bslot_ss[0][(size_t) b];
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    qwada::core::ConversationCheckpoint ck;
    ck.ids.assign((size_t) upto, 0);
    if (!qwada::core::conversation_checkpoint_save(ck, from, g, e)) return false;
    const qwada::core::CheckpointBytes* cv[5] = {&ck.state_a, &ck.state_b, &ck.state_c, &ck.state_d, &ck.state_e};
    for (int i = 0; i < 5; ++i) mix(i, cv[i]->data(), cv[i]->size());
    for (int64_t j = 0; j < from.qsa_alloc; ++j) {
        qwada::core::ConversationKv img;
        if (!qwada::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto & ~int64_t(3), true, e)) return false;   // whole pages: the cells past `upto` may hold rejected rows
        if (cudaDeviceSynchronize() != cudaSuccess) return false;
        const qwada::core::ConversationBuffer* kb[5] = {&img.k, &img.v, &img.k_scale, &img.v_scale, &img.pooled};
        for (int i = 0; i < 5; ++i) {   // (the pooled rows past the completed blocks are not state)
            const size_t cnt = i == 4 ? std::min(kb[i]->size(), (size_t) (upto >> 2) * (size_t) img.idx_dim * 4) : kb[i]->size();
            kb[i]->visit(0, cnt, [&](const uint8_t* p, size_t n, size_t) { mix(5 + i, p, n); return true; });
        }
    }
    return true;
}

}  // namespace qwada::models::qwen4exp::serve
