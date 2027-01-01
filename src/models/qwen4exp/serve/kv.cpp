// src/models/qwen4exp/serve/kv.cpp - kv operations.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

namespace qwada::models::qwen4exp::serve {

// the expert cache never shrinks below the slots the prompt path's smallest loan needs (a 256-token chunk, and
// the 128 slots a loan leaves), so the next prompt can always be read
int64_t QfnRuntime::cache_floor_slots(int64_t chunk) {
    if (pf_parts.empty() || pf_parts[0].first < 0) return 0;
    const int64_t k = part_slots(pf_parts[0], chunk);
    int64_t f = k + 128;
    if (o.prefill_auto) f = std::max<int64_t>(f, (k * 100 + auto_lend_pct - 1) / auto_lend_pct);
    return std::min<int64_t>(f, xcache.full_slots());
}

// The experts the decoding slots routed lately leave CUDA0's slots from `first` on, which a prompt's loan or the
// KV is about to take: each trades places with a less-routed expert of its layer below `first` that has a RAM
// copy (a slot keeps its layer's size; the experts from `first` on come back from RAM).  One blob copy per
// trade; the table is uploaded by the caller.  `why` names the taker for the log.  `lent_out`: entries whose
// slots a loan still out holds (the prompt path's buffers, no expert), so their experts are copied from RAM.
bool QfnRuntime::move_routed_below(int64_t first, const char* why, std::string& e,
                                const std::vector<serve_loans::LentEntry>* lent_out) {

    if (drive.d.usage.empty() || srcp != &src || !src.complement_ready() || multi_gpu || first <= 0 ||
        first >= xcache.slots())
        return true;
    const auto t0 = Clock::now();
    const auto& lay = qwada::kernels::cpu::expert_layout();
    int64_t moved = 0, routed = 0, from_ram = 0;
    std::vector<uint8_t> out_of;
    if (lent_out != nullptr && !lent_out->empty()) {
        out_of.assign(host_res.size(), 0);
        for (const auto& [i, slot] : *lent_out) out_of[(size_t) i] = 1;
    }
    std::vector<uint8_t> in_ram((size_t) g.n_expert);
    std::vector<serve_loans::RoutedTrade> trades;
    // the residence table follows the copies only once they have landed: a failed copy leaves the cache as it was
    struct Moved {
        int32_t* row;
        int32_t hot;
        int32_t cold;
        int32_t hot_slot;
        int32_t cold_slot;
    };
    std::vector<Moved> done;
    // A copy that fails after others were issued leaves the cold experts' slots holding the hot blobs, so the table
    // cannot keep naming them: both ends of every issued trade become a miss, which recomputes them.
    auto give_up = [&](const std::string& why) {
        (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaGetLastError();
        for (const Moved& d : done) {
            d.row[d.hot] = qwada::core::kNotResident;
            d.row[d.cold] = qwada::core::kNotResident;
        }
        e = why;
        return false;
    };
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const float* u = drive.d.usage.data() + (size_t) (l * g.n_expert);
        int32_t* r = host_res.data() + (size_t) (l * g.n_expert);
        for (int64_t ex = 0; ex < g.n_expert; ++ex) in_ram[(size_t) ex] = src.has_resident(l, ex) ? 1 : 0;
        trades.clear();
        routed += serve_loans::plan_routed_trades(u, r, in_ram.data(),
                                                  out_of.empty() ? nullptr : out_of.data() + (size_t) (l * g.n_expert),
                                                  (int32_t) g.n_expert, first, trades);
        for (const serve_loans::RoutedTrade& t : trades) {
            const void* from = xcache.device_slot(t.from);
            cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
            if (t.from_ram) {
                if ((from = srcp->blob(l, t.hot)) == nullptr)
                    return give_up("moving an expert out of the cache's tail: its RAM copy is gone");
                kind = cudaMemcpyHostToDevice;
                ++from_ram;
            }
            if (cudaMemcpyAsync(xcache.device_slot(t.to), from, (size_t) lay.blob_bytes(l), kind, adapt_stream) !=
                cudaSuccess)
                return give_up(std::string("moving an expert out of the cache's tail: ") +
                               cudaGetErrorString(cudaGetLastError()));
            done.push_back({r, t.hot, t.cold, t.to, t.from});
            ++moved;
        }
    }
    if (moved > 0 && cudaStreamSynchronize(adapt_stream) != cudaSuccess)
        return give_up(std::string("moving experts out of the cache's tail: ") + cudaGetErrorString(cudaGetLastError()));
    for (const Moved& d : done) {
        d.row[d.hot] = d.hot_slot;
        d.row[d.cold] = d.cold_slot;
    }
    const std::string ram_note = from_ram > 0 ? std::to_string(from_ram) + " from RAM, " : std::string();
    qwada::log::info("qwada batch", "%s: %lld of the %lld routed experts in the cache's last %lld slots moved "
                         "below them (%s%.1f ms)", why, (long long) moved, (long long) routed,
                 (long long) (xcache.slots() - first), ram_note.c_str(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

bool QfnRuntime::kv_drain(std::string& e) {
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "elastic KV: an adaptive swap failed"; return false; }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "elastic KV: a prompt's loan is still out"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("elastic KV: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    homes_settle();
    return true;
}

// The experts the elastic KV displaced with no RAM copy get one beside the work: a worker copies them from the file
// (homes_fill), and the next quiet point adopts the copies (kv_drain, a solo request's first window), so none is
// made on the request's path.  Only between windows, with no adaptive round in flight.
void QfnRuntime::homes_settle() {
    if (homes_thr.joinable()) {
        if (!homes_thr.finished()) return;
        homes_thr.join();
    }
    if (!homes_job.experts.empty()) {
        const size_t n = homes_job.experts.size();
        if (!homes_job.err.empty()) {
            qwada::log::info("qwada serve", "elastic KV: no RAM homes for %zu displaced experts: %s", n,
                              homes_job.err.c_str());
            src.homes_drop(homes_job);
        } else {
            if (xq_stage != 0 || !src.homes_adopt(homes_job)) return;
            qwada::log::info("qwada serve", "elastic KV: %zu displaced experts in RAM homes (%.0f MiB held)", n,
                              (double) src.homes_bytes() / 1048576.0);
        }
        homes_job.experts.clear();
    }
    if (homes_want.empty()) return;
    for (const auto& [l, ex] : homes_want)
        if (host_res[(size_t) ((int64_t) l * g.n_expert + ex)] < 0 && !src.has_resident(l, ex) && !(peer.valid() && peer.has(l, ex)))
            homes_job.experts.emplace_back(l, ex);
    homes_want.clear();
    if (homes_job.experts.empty()) return;
    homes_job.err.clear();
    int dev = 0;
    (void) cudaGetDevice(&dev);
    homes_thr.run([this, dev] {
        const qwada::core::OnDevice on(dev);
        (void) src.homes_fill(homes_job);
    });
}

// Count owners once. Slot zero can alias the solo session, and native MTP pools belong to their session.
int64_t QfnRuntime::kv_committed() const {
    int64_t used = xcache.mapped_bytes() + draft_budget + (int64_t) qwada::core::session_kv_mapped_bytes(ss);
    if (!bslot_ss.empty())
        for (const auto& u : bslot_ss[0])
            if (u.get() != &ss) used += (int64_t) qwada::core::session_kv_mapped_bytes(*u);
    return used;
}

int64_t QfnRuntime::kv_room(int64_t held) const {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return std::min<int64_t>(0, kv_budget.limit - kv_committed());
    uint64_t card = 0;
    int dev = 0;
    const bool measured = o.vram_reserve_mib < 0 && cudaGetDevice(&dev) == cudaSuccess &&
                          qwada::core::device_card_free(dev, card);
    // Unmapped handles are still charged to the device until the other arena takes them.
    return kv_budget.room(kv_committed(), (int64_t) free + held, measured ? (int64_t) card + held : -1);
}

void QfnRuntime::grant_prefix(int64_t bytes, int store) {
    if (!dflash2 || store == kNoStore) return;
    dflash2->limit_prefix((uint64_t) bytes, store);
    draft_budget = (int64_t) dflash2->prefix_grants();
}

// Return only bytes just released, within the shared ceiling. A failed grow leaves the remaining experts in RAM.
bool QfnRuntime::cache_regrow(int64_t released, std::string& e, qwada::core::vmm::Transfer* pages) {
    if (!xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes()) return true;
    const int64_t room = std::min(released, kv_room(pages ? (int64_t) pages->bytes() : 0));
    if (room <= 0) return true;
    std::string gerr;
    (void) xcache.grow(xcache.mapped_bytes() + room, gerr, pages);
    if (pages) pages->clear();
    const int64_t live = xcache.slots();
    std::vector<RefillSource> sources(host_res.size(), RefillSource::unavailable);
    for (size_t j = 0; j < host_res.size(); ++j) {
        if (host_res[j] >= 0) continue;
        const int64_t l = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
        if ((!src.complement_ready() || src.has_resident(l, ex)) && !(peer.valid() && peer.has(l, ex)))
            sources[j] = RefillSource::available;
    }
    auto plan = plan_cache_refill(vram_evicted, live, g.n_expert, xq_across, std::move(sources), drive.d.usage);
    std::string ferr;
    for (const auto& [pick, slot] : plan.fills) {
        const int64_t layer = pick / g.n_expert;
        const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
        if (b == nullptr || !xcache.fill_slot_queued(slot, b, ferr,
                (int64_t) qwada::kernels::cpu::expert_layout().blob_bytes(layer))) {
            e = "elastic KV: refilling the cache failed: " + ferr;
            return false;
        }
    }
    if (!xcache.sync_queued(ferr)) { e = "elastic KV: " + ferr; return false; }
    for (const auto& [pick, slot] : plan.fills) host_res[(size_t) pick] = slot;
    vram_evicted.swap(plan.pending);
    res_upload();
    relend();
    return true;
}

// The experts the KV just took CUDA0's slots from take the peer's slots of less-routed experts (by the routing counts,
// then the profile's rank), so the next most-routed experts stay on a GPU while the KV holds CUDA0's tail.  Between
// windows: the copies come from the RAM copy and land before it returns.
bool QfnRuntime::peer_take(const std::vector<int32_t>& off, std::string& e) {
    if (off.empty() || !peer.valid() || peer.exclusive() || peer.asleep() || !xpeers.empty()) return true;
    const auto t0 = Clock::now();
    auto used = [&](int32_t i) { return drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i]; };
    auto rank = [&](int32_t i) { return prof_rank.empty() ? 0 : prof_rank[(size_t) i]; };
    auto better = [&](int32_t a, int32_t b) {
        const float ua = used(a), ub = used(b);
        return ua != ub ? ua > ub : rank(a) < rank(b);
    };
    peer.apply_pending(true);
    const std::vector<int32_t>& pres = peer.residency();
    // one pool when every layer's blobs are one size (a slot takes any layer's expert), else one per layer
    const int64_t pools = xq_across ? 1 : g.n_layers;
    auto pool_of = [&](size_t i) { return xq_across ? (size_t) 0 : i / (size_t) g.n_expert; };
    std::vector<std::vector<int32_t>> in((size_t) pools), on((size_t) pools);
    for (const int32_t i : off)
        if (pres[(size_t) i] < 0) in[pool_of((size_t) i)].push_back(i);
    for (size_t i = 0; i < pres.size(); ++i)
        if (pres[i] >= 0 && !in[pool_of(i)].empty()) on[pool_of(i)].push_back((int32_t) i);
    std::vector<std::array<int32_t, 3>> due;   // (peer slot, its expert, the expert it takes)
    for (int64_t p = 0; p < pools; ++p) {
        std::vector<int32_t>& a = in[(size_t) p];
        std::vector<int32_t>& b = on[(size_t) p];
        const size_t n = std::min(a.size(), b.size());
        if (n == 0) continue;
        std::sort(a.begin(), a.end(), [&](int32_t x, int32_t y) { return better(x, y) || (!better(y, x) && x < y); });
        std::partial_sort(b.begin(), b.begin() + (ptrdiff_t) n, b.end(),
                          [&](int32_t x, int32_t y) { return better(y, x) || (!better(x, y) && x > y); });
        for (size_t k = 0; k < n && better(a[k], b[k]); ++k) due.push_back({pres[(size_t) b[k]], b[k], a[k]});
    }
    if (due.empty()) return true;
    if (peer_defer) {   // the prompt read that follows lends the peer's coldest slots and refills them: no copy here
        peer_due.insert(peer_due.end(), due.begin(), due.end());
        peer_due_off += (int64_t) off.size();
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;
    for (const auto& d : due) want.emplace_back(d[0], d[2]);
    int64_t moved = 0;
    if (!peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    qwada::log::info("qwada serve", "elastic KV: the peer took %lld of the %zu experts the KV moved off CUDA0 (%.1f ms)",
                      (long long) moved, off.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// The prompt split lent the peer's slots `lent` (expert, slot): a due handoff into one of them gives the slot its new
// expert, so the loan's refill copies that one instead of the old
void QfnRuntime::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent) {
    if (peer_due.empty()) return;
    std::vector<int32_t> at((size_t) peer.cache().slots(), -1);   // slot -> its entry in `lent`
    for (size_t j = 0; j < lent.size(); ++j)
        if (lent[j].second >= 0 && lent[j].second < (int32_t) at.size()) at[(size_t) lent[j].second] = (int32_t) j;
    size_t kept = 0;
    for (const auto& d : peer_due) {
        const int32_t j = d[0] >= 0 && d[0] < (int32_t) at.size() ? at[(size_t) d[0]] : -1;
        if (j >= 0 && lent[(size_t) j].first == d[1] && host_res[(size_t) d[2]] < 0) {
            lent[(size_t) j].first = d[2];
            ++peer_due_lent_n;
        } else {
            peer_due[kept++] = d;
        }
    }
    peer_due.resize(kept);
}

// before the first window: the due handoffs no loan took are copied now
bool QfnRuntime::peer_due_apply(std::string& e) {
    peer_defer = false;
    if (peer_due.empty() && peer_due_lent_n == 0) return true;
    const auto t0 = Clock::now();
    std::vector<std::pair<int32_t, int32_t>> want;
    const std::vector<int32_t>& pres = peer.residency();
    for (const auto& d : peer_due)
        if (pres[(size_t) d[1]] == d[0] && pres[(size_t) d[2]] < 0 && host_res[(size_t) d[2]] < 0) want.emplace_back(d[0], d[2]);
    peer_due.clear();
    int64_t moved = 0;
    if (!want.empty() && !peer.place(want, moved, e)) { e = "elastic KV: " + e; return false; }
    qwada::log::info("qwada serve", "elastic KV: the peer took %lld of the %lld experts the KV moved off CUDA0 (%lld "
                      "with the prompt's loan, the rest in %.1f ms)", (long long) (moved + peer_due_lent_n), (long long) peer_due_off,
                      (long long) peer_due_lent_n,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    peer_due_lent_n = 0;
    peer_due_off = 0;
    return true;
}

// The experts come first: the pools share what the expert cache's full size leaves.  When every conversation fits there
// whole, it is kept whole.  Else an idle one keeps the minimum, and the working ones the same most, as large as fits and
// at least the minimum, which displaces experts if it must (kv_fit).  The rest of a conversation streams from RAM.  When
// the RAM is a shared pool, those it has no room for stay whole in VRAM: it goes to the conversations that stream
// already, then to `s`, then to idle ones, then to the longest.
// `draft`: bytes the drafter's prefix grows by.
std::vector<QfnRuntime::KvShare> QfnRuntime::kv_share(qwada::core::SessionState& s, int64_t cells, int64_t draft) {
    const int64_t grid = kv_floor, least = (qwada::core::qsa_kv_resident_min() + grid - 1) / grid * grid;
    std::vector<KvShare> all;
    std::vector<bool> works;
    auto add = [&](qwada::core::SessionState& u, bool active) {
        for (size_t i = 0; i < all.size(); ++i)
            if (all[i].s->qsa_states == u.qsa_states) { works[i] = works[i] || active; return; }
        all.push_back({&u, qwada::core::session_kv_cells(u), qwada::core::session_kv_pool(u)});
        works.push_back(active);
    };
    add(s, true);
    all[0].cells = std::max(all[0].cells, cells);
    if (rsp != nullptr && (solo_busy || rsp->qsa_states != ss.qsa_states)) add(*rsp, true);
    add(ss, false);
    if (!bslot_ss.empty())
        for (size_t b = 0; b < bslot_ss[0].size(); ++b) add(*bslot_ss[0][b], b < bs.size() && bs[b].active);
    int64_t room = kv_room() - draft - std::max<int64_t>(0, xcache.full_bytes() - xcache.mapped_bytes());
    for (const KvShare& u : all) room += (int64_t) qwada::core::session_kv_mapped_bytes(*u.s);
    const int64_t whole = (s.max_cells + grid - 1) / grid * grid;
    std::vector<uint8_t> streams(all.size(), 1);
    if (const qwada::core::RamPool* ram = qwada::core::qsa_kv_ram()) {
        std::vector<int> rank(all.size());
        std::vector<size_t> order(all.size());
        int64_t left = (int64_t) ram->free_bytes();
        for (size_t i = 0; i < all.size(); ++i) {
            const qwada::core::SessionState& u = *all[i].s;
            const int64_t held = (int64_t) qwada::core::session_kv_ram_held(u);
            order[i] = i;
            rank[i] = i == 0 ? 1 : held > 0 && !qwada::core::session_kv_at_home(u, all[i].cells) ? 0 : works[i] ? 3 : 2;
            left += rank[i] != 0 ? held : std::max<int64_t>(0, held - (int64_t) qwada::core::session_kv_ram_bytes(u, all[i].cells));
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return rank[a] != rank[b] ? rank[a] < rank[b] : all[a].cells > all[b].cells;
        });
        for (const size_t i : order) {
            if (rank[i] == 0 || all[i].cells <= least) continue;
            const int64_t need = (int64_t) qwada::core::session_kv_ram_bytes(*all[i].s, all[i].cells);
            streams[i] = need <= left ? 1 : 0;
            if (streams[i]) left -= need;
        }
    }
    auto pool = [&](size_t i, int64_t level) {
        if (!streams[i]) return works[i] ? whole : all[i].pool;
        return works[i] ? level : std::min(all[i].pool, level);
    };
    auto fits = [&](int64_t level, int64_t idle) {
        int64_t need = 0;
        for (size_t i = 0; i < all.size(); ++i)
            need += (int64_t) qwada::core::session_kv_bytes_for(*all[i].s, all[i].cells,
                                                                 pool(i, works[i] ? level : std::min(idle, level)));
        return need <= room;
    };
    int64_t level = whole, idle = whole;
    if (!fits(whole, whole)) {
        idle = least;
        int64_t lo = least / grid, hi = whole / grid;   // the largest that fits, or the least
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (fits(mid * grid, idle)) lo = mid;
            else hi = mid - 1;
        }
        level = lo * grid;
    }
    for (size_t i = 0; i < all.size(); ++i) {
        all[i].pool = pool(i, works[i] ? level : idle);
        all[i].no_ram = !streams[i] && works[i] && all[i].cells > level;
    }
    return all;
}

// The shared RAM `shares` are about to take, from the sessions that hold some but are whole in VRAM anyway or empty
bool QfnRuntime::kv_ram_make_room(const std::vector<KvShare>& shares, std::string& e) {
    const qwada::core::RamPool* ram = qwada::core::qsa_kv_ram();
    if (ram == nullptr) return true;
    int64_t need = 0;
    for (const KvShare& u : shares)
        if (u.pool < u.cells)
            need += std::max<int64_t>(0, (int64_t) qwada::core::session_kv_ram_bytes(*u.s, u.cells) -
                    (int64_t) qwada::core::session_kv_ram_held(*u.s));
    auto give = [&](qwada::core::SessionState& u) {
        const bool takes = std::any_of(shares.begin(), shares.end(), [&](const KvShare& x) {
            return x.s->qsa_states == u.qsa_states && x.pool < x.cells;
        });
        return need <= (int64_t) ram->free_bytes() || takes || qwada::core::session_kv_ram_cells(u) == 0 ||
               !qwada::core::session_kv_at_home(u, qwada::core::session_kv_cells(u)) || kv_ram_drop(u, e);
    };
    if (need > (int64_t) ram->free_bytes() && !kv_ram_trim(e)) return false;
    if (!give(ss)) return false;
    if (!bslot_ss.empty())
        for (const auto& u : bslot_ss[0])
            if (!give(*u)) return false;
    return true;
}

// `s` goes on without the shared RAM: its cells are all in VRAM, or nobody needs them any more
bool QfnRuntime::kv_ram_drop(qwada::core::SessionState& s, std::string& e) {
    if (qwada::core::session_kv_ram_cells(s) == 0) return true;
    if (kvd.holds(s)) kvd_finish();
    if (qwada::core::session_kv_ram_resize(s, g, 0, e)) return true;
    e = "elastic KV: " + e;
    return false;
}

// The shared RAM behind `s` follows its cells.  When it has no room for them, they come home to the pool that holds
// them all by now.
bool QfnRuntime::kv_ram_settle(qwada::core::SessionState& s, int64_t cells, std::string& e) {
    const int64_t held = qwada::core::session_kv_ram_cells(s);
    if (held == 0 || held >= cells) return true;
    if (qwada::core::session_kv_ram_bytes(s, cells) - qwada::core::session_kv_ram_held(s) <=
        qwada::core::qsa_kv_ram()->free_bytes()) {
        if (qwada::core::session_kv_ram_resize(s, g, cells, e)) return true;
        e = "elastic KV: " + e;
        return false;
    }
    if (qwada::core::session_kv_pool_covers(s, cells) && qwada::core::session_kv_bring_home(s, g, held))
        return kv_ram_drop(s, e);
    e = "elastic KV: the shared RAM is full";
    return false;
}

// `shrink` false: only VRAM that is free now (a prompt read is running beside the windows, its loan in the
// cache's last slots) - false with `e` empty when that is not enough
// `min_cells`: when `cells` would take the cache below its floor, as many as leave it, down to these
bool QfnRuntime::kv_fit(qwada::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells, int store) {
    kv_short = false;
    if (kv_floor <= 0) return true;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    int64_t add = (int64_t) qwada::core::session_kv_grow_bytes(s, cells);
    const int64_t prefix = dflash2 ? (int64_t) dflash2->prefix_bytes(0, store) : 0;
    const int64_t previous_grant = dflash2 ? (int64_t) dflash2->prefix_grant(store) : 0;
    auto draft_growth = [&] {
        return dflash2 ? (int64_t) dflash2->prefix_bytes(cells, store) - prefix : 0;
    };
    // a streamed conversation whose pool does not hold it all may have a larger share by now
    const auto ram_lags = [&] {
        const int64_t held = qwada::core::session_kv_ram_cells(s);
        return held > 0 && held < cells;
    };
    const bool share = kv_auto() && (add > 0 || qwada::core::session_kv_pool(s) < cells || ram_lags());
    if (!share && add <= 0 && draft_growth() <= previous_grant - prefix) return true;
    const auto t0 = Clock::now();
    const int64_t had = qwada::core::session_kv_cells(s);
    std::vector<KvShare> shares;
    bool no_ram = false;   // a working conversation stays whole in VRAM for want of shared RAM
    auto plan = [&] {
        shares = kv_share(s, cells, std::max<int64_t>(0, draft_growth() - (previous_grant - prefix)));
        no_ram = std::any_of(shares.begin(), shares.end(), [](const KvShare& u) { return u.no_ram; });
    };
    // the others only shrink here: each grows with its own cells
    auto only_shrinking = [&] {
        std::erase_if(shares, [&](const KvShare& u) {
            return u.s != &s && u.pool >= std::min(u.cells, qwada::core::session_kv_pool(*u.s));
        });
    };
    if (share) {
        if (kv_tails && qwada::core::session_kv_ram_bytes(s, cells) >
                qwada::core::session_kv_ram_held(s) + qwada::core::qsa_kv_ram()->free_bytes() && !kv_ram_trim(e)) return false;
        plan();
        if (idle_prompt && shares[0].pool < cells) {   // the kept prompt buffers go before any cell
            idle_prompt.reset();
            plan();
        }
        if (!shrink) {   // beside a prompt read nothing is given back, and this pool grows by what is free now
            shares.resize(1);
            const int64_t most = kv_room() + (int64_t) qwada::core::session_kv_mapped_bytes(s);
            int64_t& p = shares[0].pool;
            const int64_t all = (cells + kv_floor - 1) / kv_floor * kv_floor;
            const bool fixed = !qwada::core::session_kv_in_ram(s) ||   // the slots are its only copy
                (qwada::core::session_kv_ram_cells(s) > 0 &&
                 qwada::core::session_kv_ram_bytes(s, cells) >
                     qwada::core::session_kv_ram_held(s) + qwada::core::qsa_kv_ram()->free_bytes());
            p = fixed ? all : std::min(p, all);
            while (!fixed && p - kv_floor >= qwada::core::qsa_kv_resident_min() &&
                   (int64_t) qwada::core::session_kv_bytes_for(s, cells, p) > most) p -= kv_floor;
        }
        only_shrinking();
        const int64_t now = qwada::core::session_kv_pool(s);
        const bool same = add <= 0 && !ram_lags() && shares.size() == 1 && std::min(now, cells) == std::min(shares[0].pool, cells);
        if (same && draft_growth() <= previous_grant - prefix) return true;
    }
    if (shrink && !kv_drain(e)) return false;
    const int64_t before = xcache.slots(), cache_had = xcache.mapped_bytes();
    int64_t parked = 0;   // bytes the idle conversations gave up
    while (shrink && no_ram) {   // their share of the RAM goes to a working one first
        const int64_t got = park_idle(&s, 1, true, e, true);
        if (got < 0) return false;
        if (got == 0) break;
        parked += got;
        plan();
        only_shrinking();
    }
    if (shrink && !kv_ram_make_room(shares, e)) return false;
    // A refused growth leaves the pool as it was.
    struct PoolBack {
        qwada::core::SessionState& s;
        int64_t pool;
        bool kept = false;
        ~PoolBack() { if (!kept) qwada::core::session_kv_set_pool(s, pool); }
    } back{s, qwada::core::session_kv_pool(s)};
    int64_t shared = 0;   // bytes the pools gave up
    for (const KvShare& u : shares) {
        const int64_t now = qwada::core::session_kv_pool(*u.s);
        const int64_t mapped = (int64_t) qwada::core::session_kv_mapped_bytes(*u.s), at = qwada::core::session_kv_cells(*u.s);
        if (u.pool < u.cells && qwada::core::qsa_kv_ram() != nullptr && qwada::core::session_kv_ram_cells(*u.s) < u.cells) {
            // it streams from now on: every cell is in RAM before one leaves the slots
            if (!qwada::core::session_kv_ram_resize(*u.s, g, u.cells, e)) { e = "elastic KV: " + e; return false; }
        }
        if (u.pool < now && kvd.holds(*u.s)) kvd_finish();
        qwada::core::session_kv_set_pool(*u.s, u.pool);
        if (u.pool >= now || !shrink) continue;
        if (!qwada::core::session_kv_unmap(*u.s, at, e)) { e = "elastic KV: " + e; return false; }
        if (&u == &shares.front()) back.pool = u.pool;
        shared += mapped - (int64_t) qwada::core::session_kv_mapped_bytes(*u.s);
    }
    if (share) add = (int64_t) qwada::core::session_kv_grow_bytes(s, cells);
    const uint64_t kv_had = qwada::core::session_kv_mapped_bytes(s);
    // Replan the optional prefix after prepare_request has trimmed it.
    grant_prefix(prefix, store);
    int64_t room = kv_room();
    if (idle_prompt && add + draft_growth() > room) {   // the kept prompt buffers go before any expert
        idle_prompt.reset();
        room = kv_room();
    }
    if (!shrink && add > room) { e.clear(); return false; }
    // the KV of idle conversations whose time is up goes before the expert cache's slots, any idle one's before
    // a refusal
    auto park = [&](bool any, bool drop = false) {
        const int64_t got = add > room ? park_idle(&s, add - room, any, e, false, drop) : 0;
        if (got > 0) {
            parked += got;
            room = kv_room();
        }
        return got >= 0;
    };
    if (!park(false)) return false;
    const int64_t floor = cache_floor_slots();
    auto keep_for = [&](int64_t a) { return xcache.shrink_limit(xcache.mapped_bytes() - (a - room)); };
    auto fits = [&](int64_t a) {
        if (a <= room) return true;
        return shrink && xcache.segmented() && a - room <= xcache.mapped_bytes() &&
               xcache.slots_after_shrink(keep_for(a)) >= floor;
    };
    if (add > room) {
        auto leaves_floor = [&](int64_t c) {
            return fits((int64_t) qwada::core::session_kv_grow_bytes(s, c));
        };
        if (!leaves_floor(cells) && !park(true)) return false;
        if (!leaves_floor(min_cells > 0 ? std::min(min_cells, cells) : cells) && !park(true, true)) return false;
        if (!leaves_floor(cells)) {
            // the most cells on the 256-cell grid that leave it, down to `min_cells`
            int64_t best = -1;
            if (min_cells > 0 && min_cells < cells && leaves_floor(min_cells)) {
                best = min_cells;
                for (int64_t lo = min_cells / 256 + 1, hi = cells / 256; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (mid * 256 > min_cells && leaves_floor(mid * 256)) { best = mid * 256; lo = mid + 1; }
                    else hi = mid - 1;
                }
            }
            if (best < 0) {
                kv_short = true;
                const int64_t want = min_cells > 0 && min_cells < cells ? min_cells : cells;
                e = "elastic KV: " + std::to_string(want) + " cells of KV (+" +
                    std::to_string((int64_t) qwada::core::session_kv_grow_bytes(s, want) >> 20) +
                    " MiB) would take the expert cache below the " + std::to_string(floor) +
                    " slots the next prompt chunk needs (" + std::to_string(xcache.slots()) + " now, " +
                    std::to_string(room >> 20) + " MiB free above the reserve)";
                return false;
            }
            cells = best;
            add = (int64_t) qwada::core::session_kv_grow_bytes(s, cells);
        }
    }
    int64_t displaced = 0, with_home = 0, routed_no_home = 0;   // what this move costs: see the line below
    // The target gets priority. DMTP falls back to native MTP if its prefix cannot be backed.
    const int64_t draft = fits(add + draft_growth()) ? draft_growth() : 0;
    qwada::core::vmm::Transfer pages(xcache.segment_bytes(), add);
    auto evict = [&](int64_t keep, qwada::core::vmm::Transfer* transfer) {
        if (kv_keep_routed && !move_routed_below(xcache.slots_after_shrink(keep), "elastic KV", e)) return false;
        // The experts these cells displace with no RAM copy are read from the file until homes_settle has given them
        // one beside the work.
        if (!xcache.shrink(keep, e, transfer)) return false;
        const int64_t live = xcache.slots();
        std::vector<int32_t> off;
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = qwada::core::kNotResident;
                off.push_back((int32_t) i);
                ++displaced;
                const int64_t l = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
                if (src.complement_ready() && src.has_resident(l, ex)) {
                    ++with_home;
                    continue;
                }
                if (srcp == &src && src.complement_ready()) homes_want.emplace_back((int32_t) l, (int32_t) ex);
                if (!drive.d.usage.empty() && drive.d.usage[i] > 0.0f) ++routed_no_home;
            }
        res_upload();
        relend();
        // a long prompt's cells take a block of CUDA0's cache: its experts go to the peer; a short request's few
        // are left to the adaptive rounds
        if (cells - had >= kPeerTakeCells && !peer_take(off, e)) return false;
        homes_settle();
        return true;
    };
    if (add + draft > room && !evict(keep_for(add + draft), &pages)) return false;
    if (add + draft > kv_budget.limit - kv_committed()) {
        kv_short = shrink;
        e = shrink ? "elastic KV: insufficient space within the startup budget" : "";
        return false;
    }
    bool oom = false;
    if (!qwada::core::session_kv_map(s, cells, e, &oom, &pages)) {
        if (!oom) { e = "elastic KV: " + e; return false; }
        // Mapped extents stay valid. Return unused handles before retrying the missing pages.
        idle_prompt.reset();
        pages.clear();
        const int64_t keep = xcache.shrink_limit(xcache.mapped_bytes() - 64 * ElasticBudget::mib);
        const bool retry = shrink && xcache.segmented() && keep < xcache.mapped_bytes() &&
                           xcache.slots_after_shrink(keep) >= floor;
        if (retry) {
            qwada::log::warn("qwada serve", "elastic KV: retrying allocation after releasing %lld MiB of experts",
                             (long long) ((xcache.mapped_bytes() - keep) >> 20));
            e.clear();
            if (!evict(keep, nullptr)) return false;
            if (!qwada::core::session_kv_map(s, cells, e, &oom) && !oom) { e = "elastic KV: " + e; return false; }
        }
        if (oom) {
            if (!qwada::core::session_kv_unmap(s, had, e)) return false;
            kv_short = shrink;
            e = shrink ? "elastic KV: insufficient VRAM to back the next window" : "";
            return false;
        }
    }
    if (!kv_ram_settle(s, cells, e)) return false;
    back.kept = true;
    grant_prefix(prefix + draft, store);
    // the rest of what they held is the cache's again: what they gave back and the cache gave up, less these cells
    const int64_t kv_took = (int64_t) qwada::core::session_kv_mapped_bytes(s) - (int64_t) kv_had;
    const int64_t returned = parked + shared + previous_grant - (prefix + draft);
    if (returned > 0 && !cache_regrow(returned + (cache_had - xcache.mapped_bytes()) - kv_took, e)) return false;
    if (pages.reused()) qwada::log::info("qwada serve", "elastic KV: reused %lld MiB of backing",
                                        (long long) (pages.reused() >> 20));
    ++kv_moves;
    const std::string in_vram = qwada::core::session_kv_pool(s) < cells
        ? " (" + std::to_string(qwada::core::session_kv_pool(s)) + " in VRAM)" : std::string();
    qwada::log::info("qwada serve", "elastic KV: %lld cells backed%s (+%.0f MiB), the expert cache %lld -> %lld "
                         "slots, %lld experts displaced (%lld with a RAM copy, %lld routed of the rest), in %.1f ms",
                 (long long) qwada::core::session_kv_cells(s), in_vram.c_str(), (double) add / 1048576.0, (long long) before,
                 (long long) xcache.slots(), (long long) displaced, (long long) with_home,
                 (long long) routed_no_home, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// Before `unread` prompt tokens are read beside decoding slots: each slot backs the cells its reply can reach meanwhile.
// During the read only free VRAM is left to it, and without that it would wait for the read to end.
bool QfnRuntime::cells_beside_read(int64_t unread, std::string& e) {
    if (kv_floor <= 0) return true;
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        qwada::core::SessionState& u = *bslot_ss[0][(size_t) b];
        const int64_t next = sl.p + kKvWindowCells;
        const int64_t reach = next + std::min(unread / kReadPerReplyToken, std::max<int64_t>(0, sl.max_new - sl.produced));
        if (std::min(reach, u.max_cells) <= qwada::core::session_kv_cells(u)) continue;
        if (!kv_fit(u, std::max(reach, sl.p + kKvGrowCells), e, true, next, b) && !kv_short) return false;
        e.clear();
        kv_short = false;
    }
    return true;
}

// Before `unread` prompt tokens are read into `s`: a cache too small to lend the slots for large chunks gets the VRAM
// of idle conversations back, even of those neither tier can hold: reading one again is faster than such a read.
bool QfnRuntime::room_to_read(const qwada::core::SessionState& s, int64_t unread, std::string& e) {
    if (kv_floor <= 0 || !xcache.segmented() || xcache.mapped_bytes() >= xcache.full_bytes() || unread < kFastReadChunk)
        return true;
    const int64_t want = cache_floor_slots(kFastReadChunk), before = xcache.slots();
    if (before >= want || idle_list(&s, true).empty()) return true;
    if (!kv_drain(e)) return false;
    const int64_t need = (want - before) * (xcache.mapped_bytes() / std::max<int64_t>(before, 1));
    int64_t got = 0;
    for (const bool drop : {false, true}) {
        const int64_t more = got < need ? park_idle(&s, need - got, true, e, false, drop) : 0;
        if (more < 0) return false;
        got += more;
    }
    if (!cache_regrow(got, e)) return false;
    qwada::log::info("qwada serve", "a long read: the expert cache %lld -> %lld slots", (long long) before,
                      (long long) xcache.slots());
    return true;
}

bool QfnRuntime::kv_release(qwada::core::SessionState& s, int64_t cells, std::string& e, int store) {
    if (kv_floor <= 0) return true;
    const bool empty = cells <= 0;
    cells = empty ? kv_base(s) : std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    const bool drafts = dflash2 && store != kNoStore;
    const int64_t granted = drafts ? (int64_t) dflash2->prefix_grant(store) : 0;
    const int64_t prefix = drafts ? std::min(granted, (int64_t) dflash2->prefix_bytes(cells, store)) : 0;
    const int64_t returned = granted - prefix;
    if (returned == 0 && qwada::core::session_kv_bytes_for(s, qwada::core::session_kv_cells(s)) <=
        qwada::core::session_kv_bytes_for(s, cells)) return true;
    if (xcache.segmented() && xcache.mapped_bytes() < xcache.full_bytes()) idle_prompt.reset();   // the cache takes the room
    const auto t0 = Clock::now();
    if (!kv_drain(e)) return false;
    const int64_t before = xcache.slots(), had = qwada::core::session_kv_cells(s);
    const uint64_t mapped = qwada::core::session_kv_mapped_bytes(s);
    const int64_t gap = std::max<int64_t>(0, xcache.full_bytes() - xcache.mapped_bytes());
    // The last segment also backs any padding after the final expert.
    qwada::core::vmm::Transfer pages(xcache.segment_bytes(), gap ? gap + xcache.segment_bytes() - 1 : 0);
    if (kvd.holds(s)) {   // a copy out of the cells that stay goes on
        if (empty) kvd_finish();
        else kvd.wait(cells, s.max_cells);
    }
    if (!qwada::core::session_kv_unmap(s, cells, e, &pages)) { e = "elastic KV: " + e; return false; }
    // its shared RAM stays behind it until another conversation needs it (kv_ram_make_room, kv_ram_trim)
    if (empty) qwada::core::session_kv_forget(s);
    else if (qwada::core::session_kv_ram_cells(s) > cells) kv_tails = true;
    // the arenas give back whole extents, so a cut inside one frees nothing
    grant_prefix(prefix, store);
    if (!cache_regrow(returned + (int64_t) (mapped - qwada::core::session_kv_mapped_bytes(s)), e, &pages)) return false;
    // the slots are the experts' again: the homes above the loan go (see release_loan_homes), the loan keeps its own
    release_loan_homes("elastic KV");
    if (pages.reused()) qwada::log::info("qwada serve", "elastic KV: reused %lld MiB of backing",
                                        (long long) (pages.reused() >> 20));
    ++kv_moves;
    qwada::log::info("qwada serve", "elastic KV: %lld -> %lld cells backed, the expert cache %lld -> %lld "
                         "slots, in %.1f ms", (long long) had, (long long) qwada::core::session_kv_cells(s),
                 (long long) before, (long long) xcache.slots(),
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}

// Whether `s` keeps what it backs past `cells` for now: always while every expert fits, else before a short read, which
// would wait longer for it to go than more experts gain.
bool QfnRuntime::keep_spare_cells(const qwada::core::SessionState& s, int64_t cells) {
    if (kv_floor <= 0 || !xcache.segmented() || (dflash2 && dflash2->uses_mtp())) return false;
    const bool full = xcache.mapped_bytes() >= xcache.full_bytes();
    if (!full && (cells > kShortRead + kKvGrowCells || cells > qwada::core::session_kv_pool(s))) return false;
    cells = std::min<int64_t>(std::max<int64_t>(cells, kv_floor), s.max_cells);
    if (qwada::core::session_kv_mapped_bytes(s) > qwada::core::session_kv_bytes_for(s, cells)) (full ? kv_spare : kv_late) = true;
    return true;
}

// Between requests, beside the slots' windows: what a short read left behind goes back once it is copied to the
// conversation cache.
bool QfnRuntime::release_late_cells(std::string& e) {
    kv_late = false;
    int64_t given = 0;
    return kv_give_back((int64_t) live.size(), nullptr, -1, nullptr, given, e, kKvGrowCells);
}

// The shared RAM that sessions hold past their cells goes back.
bool QfnRuntime::kv_ram_trim(std::string& e) {
    if (!kv_tails) return true;
    kv_tails = false;
    std::vector<qwada::core::SessionState*> all{&ss};
    if (!bslot_ss.empty())
        for (const auto& u : bslot_ss[0]) all.push_back(u.get());
    for (qwada::core::SessionState* s : all) {
        const int64_t cells = qwada::core::session_kv_cells(*s);
        if (qwada::core::session_kv_ram_cells(*s) <= cells) continue;
        if (kvd.holds(*s)) kvd_finish();
        if (!qwada::core::session_kv_ram_resize(*s, g, cells, e)) { e = "elastic KV: " + e; return false; }
    }
    return true;
}

bool QfnRuntime::release_spare_cells(std::string& e) {
    if ((!kv_spare && !kv_late) || (kv_late && !kvd.copied())) return true;
    kv_spare = kv_late = false;
    int64_t given = 0;
    return kv_give_back((int64_t) live.size(), nullptr, -1, nullptr, given, e, kKvGrowCells);
}

// the elastic KV's spare cells back to the expert cache: every session keeps what it holds (the solo session
// `ss_keep` cells, a decoding slot its next window too), idle ones first; `skip` and slot `skip_slot` are left
// alone, and it stops once `enough` (if set) is true; a session that holds something keeps `pad` cells more
bool QfnRuntime::kv_give_back(int64_t ss_keep, const qwada::core::SessionState* skip, int skip_slot, const std::function<bool()>& enough, int64_t& given, std::string& e, int64_t pad) {
    std::vector<qwada::core::SessionState*> sess;
    std::vector<qwada::program::KvHold> holds;
    std::vector<int> stores;   // where each session's draft state is
    auto add = [&](qwada::core::SessionState& s, int64_t keep, bool active, int store) {
        if (&s == skip) return;
        if (keep > 0) keep += pad;
        for (size_t i = 0; i < sess.size(); ++i)
            if (sess[i] == &s) {
                holds[i].keep = std::max(holds[i].keep, keep);
                holds[i].active = holds[i].active || active;
                stores[i] = store;
                return;
            }
        sess.push_back(&s);
        holds.push_back({qwada::core::session_kv_cells(s), keep, active, s.lazy()});
        stores.push_back(store);
    };
    add(ss, ss_keep, false, solo_draft_in0 ? 0 : kNoStore);
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size() && b < bs.size(); ++b) {
        if ((int) b == skip_slot) continue;
        const BSlot& sb = bs[b];
        add(*bslot_ss[0][b], std::max<int64_t>((int64_t) sb.ids.size(), sb.active ? sb.p + kKvWindowCells : 0),
            sb.active, b > 0 || sb.active || sb.cached ? (int) b : solo_draft_in0 ? 0 : kNoStore);
    }
    for (const auto& [i, keep] : qwada::program::kv_giveback_order(holds, kv_floor)) {
        if (holds[(size_t) i].backed < 0) continue;
        const int store = stores[(size_t) i];
        if (dflash2 && store != kNoStore) dflash2->trim_store(store, keep);
        if (!kv_release(*sess[(size_t) i], keep, e, store)) return false;
        given += holds[(size_t) i].backed - qwada::core::session_kv_cells(*sess[(size_t) i]);
        if (enough && enough()) break;
    }
    return true;
}

}  // namespace qwada::models::qwen4exp::serve
