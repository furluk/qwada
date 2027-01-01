// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession.
#include "session_engine.hpp"

#include "decode_loop.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/core/device.hpp"
#include "qwada/core/draft_cum.hpp"
#include "qwada/program/community_row.hpp"
#include "qwada/program/conv_cache.hpp"
#include "qwada/program/probe_rates.hpp"
#include "qwada/protocol.hpp"
#include "qwada/spec/window_rows.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <numeric>
#include <sstream>
#include <type_traits>

namespace qwada::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;

class SessionRuntime;

/// The rows of a window after the token it feeds: the drafts stay while the drafter's chance that all of them so far
/// are accepted holds `th`, at most `most` rows in all.
int chance_window(const float* conf, int n_draft, float th, int most) {
    int T = 1;
    float all = 1.0f;
    while (T < most && T - 1 < n_draft) {
        all *= conf[T - 1];
        if (all < th) break;
        ++T;
    }
    return T;
}

/// A picture's embedding rows, placed at prompt position `at`.
struct Block {
    int64_t at = 0;
    std::vector<float> rows;
    int n_rows = 0;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, qwada::core::ModelFile& file, std::string& error, qwada::model::LoadedModel& model)
        : Runtime(options, file, error, model.desc().n_vocab, vocab_), model_(model) {}

    int init_before_input() override {
        const int slots = std::max(o.batch, 1);
        sessions_.resize((size_t) slots);
        for (auto& s : sessions_) {
            const qwada::model::Result r = model_.make_session(s);
            if (!r.ok()) { qwada::log::error("qwada serve", "%s", r.message.c_str()); return 1; }
        }
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling_.resize((size_t) o.batch);
        }
        conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots);
        if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            const std::string text = "qwada conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            const uint64_t identity = qwada::core::conversation_store_hash_file(
                o.model, qwada::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            if (o.prompt_cache <= 0) {
                qwada::log::warn("qwada serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                qwada::log::warn("qwada serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                qwada::log::info("qwada serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, indexed in %.0f ms", o.conversation_cache_dir.c_str(),
                                  st.files, (double) st.bytes / 1073741824.0, (long long) o.conversation_cache_disk_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            qwada::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!qwada::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !qwada::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !qwada::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                qwada::log::error("qwada serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    // the pack's quantization label and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        const qwada::core::Json* nm = model_file.meta().get("name");
        std::string ids;
        for (int d : qwada::program::engine_gpu_order(o.peer_device, o.peer_devices, {})) {
            std::string bus;
            if (qwada::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        return "quant=" + qwada::program::pack_quant_label(nm != nullptr && nm->is_string() ? nm->s : std::string()) +
               " gpus=" + ids + " ";
    }
    int init_after_input() override {
        for (auto& s : sessions_)
            if (const qwada::model::Result r = s->prepare(); !r.ok()) {
                qwada::log::error("qwada serve", "%s", r.message.c_str());
                return 1;
            }
        start_guard();
        std::printf("INFO %s joint_rows=%lld\n", (identity_words() + sessions_[0]->info_words()).c_str(), (long long) joint_rows());
        std::printf("INFO cache_watch=1\n");
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1"
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=0 lookup=0%s engine=" QWADA_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, slots.c_str());
    }
    bool windows_in_flight() override { return false; }
    bool next_batch_window() override;
    /// Inside a prompt read, `done` of it since `from`: a window of the active slots when their last one is long enough ago.
    qwada::model::Beside windows_beside(double done, bool waiting, Clock::time_point& from, Clock::time_point& last);
    bool drain_windows() override { return true; }
    int64_t joint_rows() const override { return o.batch > 1 && o.prompt_cache > 0 ? model_.joint_rows() : 0; }
    Flow read_joint(std::vector<JointRead>& reads) override;
    void script_command(const std::string&) override {
        std::printf("ERR BSCRIPT: this model's slots take no scripts\n");
        std::fflush(stdout);
    }
    void probe_command(const std::string& line, std::string& e) override {
        qwada::program::ProbeEnv env;
        const qwada::model::Result has = session().probe_env(env);   // refused: the CPU computes no experts
        if (line == "PROBE tune") {
            const std::string common = tune_words();
            if (common.empty()) { e = "PROBE: VRAM query failed"; return; }
            std::printf("PROBE end mode=%s scale=%.9g workers=%d misses=%d slots=%lld windows=%lld %s\n",
                        session().max_window() > 1 ? "mtp" : "plain", (double) qwada::core::draft_cum_user_scale(),
                        has.ok() ? env.pool->active_workers() : 0, (int) has.ok(), (long long) session().expert_slots(),
                        (long long) solo_windows, common.c_str());
        } else if (line.rfind("PROBE set ", 0) == 0) {   // live values for the next requests
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const size_t eq = std::min(kv.find('='), kv.size() - 1);
                const std::string key = kv.substr(0, eq);
                char* end = nullptr;
                const double v = std::strtod(kv.c_str() + eq + 1, &end);
                const bool number = end != kv.c_str() + eq + 1 && *end == '\0' && std::isfinite(v);
                if (number && key == "workers" && v >= 1 && v <= INT32_MAX && has.ok()) env.pool->set_active_workers((int) v);
                else if (number && key == "draft" && v >= 0) qwada::core::draft_cum_user_scale() = (float) v;
                else e = "PROBE: bad setting " + kv;
            }
            if (e.empty()) std::printf("PROBE end workers=%d\n", has.ok() ? env.pool->active_workers() : 0);
        } else if (!has.ok()) {
            e = "PROBE: " + has.message;
        } else if (line == "PROBE rates") {
            qwada::program::probe_rates(env, stdout, e);
        } else {
            e = "PROBE: expected PROBE rates, PROBE tune or PROBE set";
        }
    }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        int64_t slots = 0;
        if (const qwada::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return memory_reply(reserve, slots, reply);
    }
    void sleep_command(Sleep to, std::string& e) override {
        std::string reply;
        int64_t slots = 0;
        if (const qwada::model::Result r = session().set_low_memory(to != Sleep::awake, slots); !r.ok()) {
            e = r.message;
            return;
        }
        memory_reply(-1, slots, &reply);
        std::fputs(reply.c_str(), stdout);
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    Flow enc_command(const std::string& cmd) override;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                qwada::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec) && disk.put(std::move(s), kDiskQueueCap)) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            if (!capture_admit(session().running_bytes() + session().cells_bytes(positions), floor)) {
                qwada::log::info("qwada serve", "conversation cache: %zu tokens not written to disk (physical RAM admission)", ids.size());
                return;
            }
            qwada::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, cvec, se)) {
                qwada::log::warn("qwada serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), kDiskQueueCap)) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, cvec_cached)) {
            set_active(0);
            spill(live, live_imgs, checks, cvec_cached);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
        }
        set_active(active);
        if (at_exit) disk.flush();
        return written;
    }
    bool park_idle_engine(std::string&) override { return false; }
    bool capture_admit(uint64_t need, uint64_t floor) override {
        return qwada::platform::ram_guard_level() == qwada::platform::RamLevel::Ok &&
               qwada::core::conversation_memory_admit(qwada::core::conversation_available_memory(), need, floor);
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(qwada::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e) {
        const int64_t positions = (int64_t) ids.size();
        image.live.ids = ids;
        image.live.imgs = imgs;
        image.live.state_a.resize(session().running_bytes());
        qwada::model::Result r = session().save_running(image.live.state_a.edit(), positions);
        if (r.ok()) r = session().save_cells(image.kv, positions);
        if (!r.ok()) { e = r.message; return false; }
        image.checkpoints = cks;
        image.cvec = cvec;
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no room or the
    // session goes on holding it (`kept`) and only the disk lacks it.
    bool park_current(size_t held, int64_t kept) override {
        return !live_ok || live.empty() || park(live, live_imgs, checks, cvec_cached, held, kept);
    }
    bool park(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec, size_t held,
              int64_t kept) {
        if (!conversations->enabled() && !disk.enabled()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) ids.size() < o.conversation_cache_min_tokens) return true;
        int64_t deepest = 0;
        for (const ConvCheckpoint& c : cks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
        const bool disk_wants = disk.enabled() && !(kept > 0 && kept >= deepest) && !disk_has(ids, imgs, cks, cvec);
        bool to_disk = !conversations->enabled() || kept > 0;
        if (to_disk && !disk_wants) return true;
        const int64_t positions = (int64_t) ids.size();
        const size_t estimate = session().running_bytes() + session().cells_bytes(positions);
        const bool ram_room = !to_disk && conversations->make_room(estimate, held);
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        if (to_disk ? disk.queued_bytes() + estimate > kDiskQueueCap : !ram_room) return true;
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        if (!capture_admit(estimate, floor)) {
            qwada::log::info("qwada serve", "conversation cache: %zu tokens not parked (physical RAM admission)", ids.size());
            return true;
        }
        qwada::core::SavedConversation image;
        if (!capture(image, ids, imgs, cks, cvec, err)) return false;
        (void) (to_disk ? disk.put(std::move(image), kDiskQueueCap) : conversations->put(std::move(image), held));
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), kDiskQueueCap);
        return true;
    }
    /// Memory for `positions` positions in slot b. While the model has none left, the idle slots give theirs up, the longest
    /// idle first and `keep` never: their conversations go to the RAM or the disk tier.
    qwada::model::Result reserve(int b, int64_t positions, int keep) {
        std::vector<char> gone(sessions_.size(), 0);
        for (;;) {
            const qwada::model::Result r = sessions_[(size_t) b]->reserve(positions);
            if (r.status != qwada::model::Status::NoRoom) return r;
            int least = -1;
            double since = 0;
            for (int s = 0; s < (int) bs.size(); ++s) {
                if (s == b || s == keep || gone[(size_t) s] || bs[(size_t) s].active || (s == 0 && solo_busy)) continue;
                const double idle = bs[(size_t) s].cached ? bs[(size_t) s].idle_busy : s == 0 ? solo_idle_busy : 0;
                if (least < 0 || idle < since) least = s, since = idle;
            }
            if (least < 0) return r;
            gone[(size_t) least] = 1;
            if (!give_up_slot(least)) return {qwada::model::Status::Error, err};
        }
    }
    bool give_up_slot(int b) {
        BSlot& sl = bs[(size_t) b];
        const int active = active_;
        set_active(b);
        size_t tokens = 0;
        bool ok = true;
        if (sl.cached) {
            tokens = sl.ids.size();
            ok = park(sl.ids, sl.imgs, sl.checks, sl.cvec, 0, 0);
            sl = BSlot{};
        } else if (b == 0) {   // the solo session's conversation, here or set aside for a request in another slot
            if (solo_out != nullptr) {
                tokens = solo_out->live.size();
                ok = !solo_out->live_ok || solo_out->live.empty() || park(solo_out->live, solo_out->live_imgs, solo_out->checks, solo_out->cvec, 0, 0);
                *solo_out = SoloBook{};
            } else {
                tokens = live.size();
                ok = park_current(0, 0);
                live.clear();
                live_imgs.clear();
                checks.clear();
                live_ok = false;
                disk_prefix = {};
            }
        }
        if (ok)
            if (const qwada::model::Result r = session().release(); !r.ok()) err = r.message, ok = false;
        set_active(active);
        if (ok && tokens > 0) qwada::log::info("qwada batch", "slot %d gives up its idle conversation of %zu tokens for another's", b, tokens);
        return ok;
    }
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override {
        const int64_t positions = (int64_t) (at != nullptr ? at->ids : bs[(size_t) b].ids).size();
        const qwada::model::Result r = session().copy_conversation(*sessions_[(size_t) b], positions, at != nullptr ? at->state_a.data() : nullptr);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0) return true;
        e = "a request reads its prompt in its own slot";
        return false;
    }
    bool slots_share_cells() const override { return sessions_[0]->copies_conversations(); }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache. `save` copies it to the host.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        return checkpoint_at(to, source, prompt, [&](uint8_t* host) {
            const qwada::model::Result r = session().save_running(host, to);
            if (!r.ok()) err = r.message;
            return r.ok();
        });
    }
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt, const std::function<bool(uint8_t*)>& save) {
        if (o.prompt_cache <= 0 || to < 1) return true;
        for (ConvCheckpoint& c : checks)
            if ((int64_t) c.ids.size() == to) {
                c.used = ++check_clock;
                if (source > c.source) c.source = source;
                return true;
            }
        ConvCheckpoint c;
        c.source = source;
        c.ids.assign(prompt.begin(), prompt.begin() + to);
        c.imgs = imgs_below(req_imgs, to);
        c.state_a.resize(session().running_bytes());
        if (!save(c.state_a.edit())) return false;
        c.used = ++check_clock;
        checks.push_back(std::move(c));
        while ((int) checks.size() > o.prompt_cache) {
            std::vector<uint64_t> stamps;
            stamps.reserve(checks.size());
            for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
            checks.erase(checks.begin() + (std::ptrdiff_t) qwada::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache));
        }
        return true;
    }

    qwada::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    void set_active(int slot) { active_ = slot; }
    std::vector<const qwada::model::ModelSession*> decoding() const {
        std::vector<const qwada::model::ModelSession*> v;
        for (size_t s = 0; s < bs.size(); ++s)
            if (bs[s].active) v.push_back(sessions_[s].get());
        return v;
    }
    /// The commands that cannot wait for the end of a read: a BSTOP ends its slot at its next window, a BYIELD is this read's.
    void take_read_commands() {
        std::lock_guard<std::mutex> lk(in_mu);
        for (auto it = in_lines.begin(); it != in_lines.end();) {
            const bool stop = it->rfind("BSTOP ", 0) == 0;
            if (!stop && it->rfind("BYIELD ", 0) != 0) {
                ++it;
                continue;
            }
            const int b = std::atoi(it->c_str() + (stop ? 6 : 7));
            if (!stop) yield_to_ = b;
            else if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
            it = in_lines.erase(it);
        }
    }
    int yield_to_ = -1;   ///< the slot a BYIELD named: the read gives way in it
    int active() const { return active_; }
    void set_slot_sampling(int slot, const qwada::kernels::SamplerParams& sp) { slot_sampling_[(size_t) slot] = sp; }
    const qwada::model::ModelDesc& desc() const { return model_.desc(); }
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = std::fopen(qwada::core::diagnostics().draft_log.c_str(), "a");
        return f;
    }

private:
    /// One slot's part of a batch window: the tokens it feeds, its picks, and why it ends there (null: it goes on).
    struct SlotWindow {
        int b = 0;
        std::vector<int32_t> in, out, history;
        const char* fin = nullptr;
    };
    bool run_group(std::vector<SlotWindow>& group, std::string& e);
    void slot_done(int b, const char* fin);
    static constexpr double kReadPerWindow = 4;   // the reading between two windows, in window lengths
    double window_ms_ = 0;                        // the active slots' windows, drafts included (smoothed)
    bool in_read_ = false;
    std::vector<int> window_widths() const;
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        char line[160];
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld vram_free_mib=%lld\n", reserve,
                      (long long) slots, (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<qwada::program::grammar::PackVocab> vocab_;
    qwada::model::LoadedModel& model_;
    std::vector<std::unique_ptr<qwada::model::ModelSession>> sessions_;
    std::vector<qwada::kernels::SamplerParams> slot_sampling_;
    qwada::spec::WindowRows window_rows_;   // what the batch windows cost
    int active_ = 0;

public:
    int64_t solo_windows = 0;   ///< the last solo request's
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// No adaptive step: the model's tiers move by themselves.
    struct TierStep {
        explicit TierStep(SessionRequest&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = 0;
        n_draft_ = 0;
        cum_ = qwada::core::DraftCumAdapt{};
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
    }
    void decode_stats_begin() {
        rt_.solo_windows = 0;
        counts0_ = rt_.session().expert_counts();
        draft_log_ = qwada::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int draft_window() {
        return chance_window(conf_.data(), n_draft_, cum_.th(), (int) std::min<int64_t>(max_window(), runtime_.o.max_context - p));
    }
    void lookup_window(int&, bool&, int&) {}
    void fill_drafts(int T, bool) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = drafts_[(size_t) i - 1];
    }
    int before_window(int T, int64_t pos) {
        const qwada::model::Result r = rt_.reserve(rt_.active(), pos + T, -1);
        if (r.ok()) return 0;
        qwada::log::warn("qwada serve", "the reply ends after %lld tokens: %s", (long long) produced_n, r.message.c_str());
        if (r.status == qwada::model::Status::NoRoom) return 1;
        runtime_.err = r.message;
        return 2;
    }
    int32_t* history_stage() {
        history_.resize((size_t) max_window() * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int, int&) {
        qwada::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_;
        const qwada::model::Result r = rt_.session().decode_window(d);
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const qwada::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool after_accept(int, int&, int, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool) {
        window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_);
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string&, int phase) {
        if (phase == 2) draws_ += (uint64_t) keep;
        return true;
    }
    void on_token(int32_t) {}
    void count_round() { ++rt_.solo_windows; }
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int, int, bool, bool, bool will_draft, After& after_launch) {
        cum_.observe_chances(conf_.data(), T - 1, a);
        n_draft_ = 0;
        if (!will_draft || ppl != nullptr || max_window() < 2) return true;
        if (qwada::model::Result r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1); !r.ok()) {
            if (r.status == qwada::model::Status::NotImplemented) return true;
            runtime_.err = r.message;
            return false;
        }
        after_launch();
        if (qwada::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point) {
        if (draft_log_ == nullptr) return;
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        std::fprintf(draft_log_, "W %d %d 0 %.3f %.3f %.3f", T, a, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    void observe_policy(bool, int, int, int, Clock::time_point) {}
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    Flow prepare_image() override;
    Flow decode() override { return decode_loop(*this); }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const qwada::model::Result r = rt_.session().restore_running(c.state_a.data(), (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const qwada::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    bool gives_way() const {
        return rt_.yield_to_ >= 0 && rt_.yield_to_ == rt_.active() && runtime_.o.batch > 0 && runtime_.o.prompt_cache > 0 &&
               runtime_.req_imgs.empty();
    }
    /// The read gave way: its slot holds the part read, which the same request goes on from.
    void hold_read() {
        const int b = rt_.active();
        SessionRuntime::BSlot& sl = runtime_.bs[(size_t) b];
        sl = SessionRuntime::BSlot{};
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.disk_prefix = runtime_.disk_prefix;
        sl.disk_prefix.limit(at);
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.cvec = runtime_.cvec_cached;
        sl.idle_busy = runtime_.busy_now();
        sl.checks = runtime_.checks;
        yielded_at = at;
        yielded_slot = b;
        qwada::log::info("qwada batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it", (long long) at,
                          (long long) n, b);
    }
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    Flow make_room() override {
        const int64_t need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
        const qwada::model::Result r = rt_.reserve(rt_.active(), need, slot_source);
        if (r.ok()) return Flow::proceed;
        const bool declined = r.status == qwada::model::Status::NoRoom;
        // only the server knows whether another request will end and make room
        const bool may_wait = declined && runtime_.admit_slot >= 0 && !solo_req;
        qwada::log::warn("qwada serve", "prompt of %lld tokens %s: %s", (long long) n, may_wait ? "has no room now" : "refused",
                          r.message.c_str());
        if (may_wait) std::printf("BWAIT %d %s\n", slot_b, r.message.c_str());
        else std::printf("ERR %s\n", r.message.c_str());
        std::fflush(stdout);
        if (!declined) return Flow::error;
        if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
        if (in_slot) keep_in_slot();
        if (!leave_slot()) return Flow::error;
        runtime_.admit_slot = -1;
        return Flow::next;
    }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        qwada::model::Result r = rt_.session().restore_cells(incoming->kv, positions);
        if (r.ok()) r = rt_.session().restore_running(incoming->live.state_a.data(), positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        if (!r.ok()) {
            qwada::log::warn("qwada serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    Flow prompt_end() override {
        rt_.session().end_prompt();
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const qwada::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        qwada::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    std::vector<int32_t> drafts_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    qwada::core::DraftCumAdapt cum_;
    FILE* draft_log_ = nullptr;
    qwada::model::ModelSession::ExpertCounts counts0_;
    std::string error_;
    size_t next_block_ = 0;
    std::vector<int64_t> marks_;   // where the read keeps the state on its way
    double live_ms_ = -1e9;
};

// A window of every active slot: as many slots as fit run together, with their drafts as a solo window takes them. Then the
// drafts of their next windows, which run while the tokens go out.
bool SessionRuntime::next_batch_window() {
    std::vector<SlotWindow> group;
    int rows = 0;
    const std::vector<int> width = window_widths();
    const auto run = [&] {
        std::string e;
        const bool ok = group.empty() || run_group(group, e);
        group.clear();
        rows = 0;
        if (!ok) std::printf("ERR %s\n", e.c_str());
        return ok;
    };
    for (int b = 0; b < (int) bs.size(); ++b) {
        BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        const int T = width[(size_t) b];
        if (const qwada::model::Result r = reserve(b, sl.p + T, -1); !r.ok()) {
            if (r.status != qwada::model::Status::NoRoom) {
                std::printf("ERR %s\n", r.message.c_str());
                return false;
            }
            qwada::log::warn("qwada batch", "slot %d's reply ends after %lld tokens: %s", b, (long long) sl.produced, r.message.c_str());
            slot_done(b, "length");
            std::fflush(stdout);
            continue;
        }
        if (!group.empty() && rows + T > model_.window_rows() && !run()) return false;
        SlotWindow w;
        w.b = b;
        w.in.assign((size_t) T, sl.x);
        std::copy(sl.dr, sl.dr + (T - 1), w.in.begin() + 1);
        w.out.assign((size_t) T, -1);
        rows += T;
        group.push_back(std::move(w));
    }
    return run();
}

// While the card goes on with the read (`waiting`), one after the other. Else none shortly before the read ends: the slots go on
// right after it.
qwada::model::Beside SessionRuntime::windows_beside(double done, bool waiting, Clock::time_point& from, Clock::time_point& last) {
    if (!batch_on()) return qwada::model::Beside::none;
    const Clock::time_point now = Clock::now();
    const auto ms = [&](Clock::time_point since) { return std::chrono::duration<double, std::milli>(now - since).count(); };
    const double pace = kReadPerWindow * window_ms_;
    if (!waiting && (ms(last) < pace || ms(from) * (1 - done) < done * pace / 2)) return qwada::model::Beside::none;
    in_read_ = true;
    const bool ok = next_batch_window();
    in_read_ = false;
    last = Clock::now();
    from += last - now;   // the windows' own time is not the read's
    return ok ? qwada::model::Beside::ran : qwada::model::Beside::failed;
}

// Each active slot's rows. A lone slot's drafts stay as a solo window takes them; several slots share their rows out by the
// drafts' chances and what the windows of each size cost.
std::vector<int> SessionRuntime::window_widths() const {
    std::vector<int> width(bs.size(), 0);
    std::vector<std::array<float, std::extent_v<decltype(BSlot::dr)>>> chance(bs.size());
    std::vector<float> all;
    int n = 0;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        if (!sl.active) continue;
        ++n;
        const int most = (int) std::min<int64_t>({(int64_t) sessions_[b]->max_window(), o.max_context - sl.p, (int64_t) sl.n_dr + 1});
        width[b] = std::max(1, most);
        float c = 1.0f;
        for (int j = 0; j + 1 < width[b]; ++j) all.push_back(chance[b][(size_t) j] = c *= sl.dprob[j]);
    }
    const int room = std::min(model_.window_rows(), qwada::spec::WindowRows::kMaxRows);
    if (n < 2 || n > room) {
        for (size_t b = 0; b < bs.size(); ++b)
            if (width[b] > 1) width[b] = std::max(1, chance_window(bs[b].dprob, bs[b].n_dr, bs[b].cum.th(), width[b]));
        return width;
    }
    std::sort(all.begin(), all.end(), std::greater<float>());
    all.resize(std::min(all.size(), (size_t) (room - n)));
    const int keep = window_rows_.choose(n, all.data(), (int) all.size());
    for (int rows = std::accumulate(width.begin(), width.end(), 0); rows > n + keep; --rows) {
        size_t weakest = bs.size();   // of the slots' last drafts: a slot's chances fall from draft to draft
        for (size_t b = 0; b < bs.size(); ++b)
            if (width[b] > 1 && (weakest == bs.size() || chance[b][(size_t) width[b] - 2] < chance[weakest][(size_t) width[weakest] - 2])) weakest = b;
        --width[weakest];
    }
    return width;
}

void SessionRuntime::slot_done(int b, const char* fin) {
    BSlot& sl = bs[(size_t) b];
    std::printf("BDONE %d %lld %s %.1f %lld %lld\n", b, (long long) sl.produced, fin,
                std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(), (long long) sl.drafts_accepted,
                (long long) sl.drafts_offered);
    sl.active = false;
    sl.cached = o.prompt_cache > 0;
    sl.idle_busy = busy_now();
    sl.guard.reset();
}

bool SessionRuntime::run_group(std::vector<SlotWindow>& group, std::string& e) {
    const auto t0 = Clock::now();
    int rows = 0, tokens = 0;
    std::vector<qwada::model::ModelSession*> who;
    std::vector<qwada::model::DecodeRequest> req;
    for (SlotWindow& w : group) {
        BSlot& sl = bs[(size_t) w.b];
        const int T = (int) w.in.size();
        qwada::kernels::SamplerParams& sp = slot_sampling_[(size_t) w.b];
        sp.counter = (uint64_t) sl.produced;
        qwada::model::DecodeRequest d;
        d.tokens = w.in.data();
        d.n_tokens = T;
        d.pos = sl.p;
        (T > 1 ? d.row_tokens : d.next_token) = w.out.data();
        d.sampling = &sp;
        if (sl.pen_n > 0) {
            w.history.resize((size_t) T * sl.pen_n);
            qwada::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.in.data(), T, sl.pen_n, w.history.data());
            d.history = w.history.data();
            d.history_len = sl.pen_n;
        }
        who.push_back(sessions_[(size_t) w.b].get());
        req.push_back(d);
    }
    if (const qwada::model::Result r = model_.decode_windows(who.data(), req.data(), (int) who.size()); !r.ok()) { e = r.message; return false; }
    who.clear();
    std::vector<int32_t> anchors;
    std::vector<int64_t> at;
    std::string lines;
    for (SlotWindow& w : group) {
        BSlot& sl = bs[(size_t) w.b];
        const int T = (int) w.in.size();
        rows += T;
        int a = 0;
        while (a < T - 1 && w.in[(size_t) a + 1] == w.out[(size_t) a]) ++a;
        if (sl.guard != nullptr && sl.guard->on()) {
            // the first pick the grammar refuses is drawn again under its mask, and the window ends there
            const int miss = sl.guard->scan(w.out.data(), a + 1);
            if (miss >= 0) {
                std::vector<float> bias;
                sl.guard->mask_bias({}, bias);
                int32_t y = -1;
                if (const qwada::model::Result r = sessions_[(size_t) w.b]->resample_row(miss, bias.data(), y); !r.ok()) { e = r.message; return false; }
                w.out[(size_t) miss] = y;
                a = miss;
                if (!sl.guard->take(y)) qwada::log::info("qwada grammar", "slot %d: the masked draw was token %d", w.b, (int) y);
            }
        }
        sl.cum.observe_chances(sl.dprob, T - 1, a);
        sl.drafts_offered += T - 1;
        sl.drafts_accepted += a;
        lines += "BT " + std::to_string(w.b);
        for (int i = 0; i <= a && w.fin == nullptr; ++i) {
            const int32_t y = w.out[(size_t) i];
            sl.ids.push_back(w.in[(size_t) i]);
            ++sl.produced;
            ++sl.p;
            ++tokens;
            sl.x = y;
            lines += " " + std::to_string(y);
            const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            w.fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.p + 2 > o.max_context ? "length" : nullptr;
        }
        lines += "\n";
        sl.n_dr = 0;
        if (w.fin != nullptr || sessions_[(size_t) w.b]->max_window() < 2) continue;
        who.push_back(sessions_[(size_t) w.b].get());
        anchors.push_back(sl.x);
        at.push_back(sl.p);
    }
    bool drafting = !who.empty();
    if (drafting) {
        const qwada::model::Result r = model_.draft_begin(who.data(), anchors.data(), at.data(), (int) who.size());
        if (!r.ok() && r.status != qwada::model::Status::NotImplemented) { e = r.message; return false; }
        drafting = r.ok();
    }
    qwada::protocol::emit_text(lines);
    qwada::core::progress_beat();
    for (SlotWindow& w : group) {
        BSlot& sl = bs[(size_t) w.b];
        if (w.fin != nullptr) {
            slot_done(w.b, w.fin);
        } else if (drafting) {
            qwada::model::ModelSession& ses = *sessions_[(size_t) w.b];
            const int max_n = std::min(ses.max_window() - 1, (int) std::size(sl.dr));
            if (const qwada::model::Result r = ses.draft_end(sl.dr, sl.dprob, max_n, sl.n_dr); !r.ok()) { e = r.message; return false; }
        }
    }
    std::fflush(stdout);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (in_read_) return true;   // slower than the windows these times are for
    window_ms_ += (ms - window_ms_) * (window_ms_ > 0 ? 0.25 : 1);
    window_rows_.observe(rows, tokens, ms);
    return true;
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Each picture's pad tokens take its rows from the request's embeddings file, in order.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, rt_.session().scored_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    std::ifstream ef(emb_path, std::ios::binary);
    if (!ef) bad = "cannot open " + emb_path;
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (ids[(size_t) i] != runtime_.o.image_pad_id) { ++i; continue; }
        int32_t hdr[5];
        if (!ef.read((char*) hdr, sizeof hdr) || hdr[0] != kEmbeddingsMagic) { bad = "bad embeddings file"; break; }
        // pictures may follow each other without a token between them
        const int64_t run = hdr[1];
        if (run < 1 || run > n - i || !std::all_of(ids.begin() + i, ids.begin() + i + run, [&](auto t) { return t == runtime_.o.image_pad_id; })) {
            bad = "the prompt and its images do not match";
            break;
        }
        Block b;
        b.at = i;
        b.n_rows = hdr[1];
        b.rows.resize((size_t) hdr[1] * (size_t) hdr[4]);
        if (!ef.read((char*) b.rows.data(), (std::streamsize) (b.rows.size() * sizeof(float)))) { bad = "short embeddings file"; break; }
        runtime_.req_imgs.push_back({i, picture_hash(hdr[1], hdr[2], hdr[3], b.rows.data(), b.rows.size())});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && ids[(size_t) (n - 1)] == runtime_.o.image_pad_id) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    if (at == read_from) {
        rt_.yield_to_ = -1;
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
        marks_.clear();
        if (runtime_.o.prompt_cache > 0) marks_ = qwada::program::conv_cache::read_marks(read_from, n - 1);
    }
    while (at < to) {
        const Block* image = next_block_ < blocks_.size() && blocks_[next_block_].at == at ? &blocks_[next_block_++] : nullptr;
        const int64_t end = image ? at + image->n_rows : next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
        const int64_t base = at;
        qwada::model::PrefillRequest pr;
        pr.tokens = image ? nullptr : ids32.data() + at;
        pr.n_tokens = (int) (end - at);
        pr.pos = at;
        pr.total_tokens = (int) (n - 1 - at);
        pr.rows_after = to - end;
        pr.more = end < n - 1;
        pr.progress = [this, base](int k) { progress_line("PP", base + k); qwada::core::progress_beat(); };
        pr.live = [this, base](int k) {
            qwada::core::progress_beat();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
            live_ms_ = ms;
            progress_line("PL", base + k);
        };
        pr.stop = [this] { return runtime_.halted(); };
        pr.decoding = [this] { return rt_.decoding(); };
        pr.between = [this, from = Clock::now(), last = Clock::now()](double done, bool waiting) mutable {
            rt_.take_read_commands();
            return rt_.windows_beside(done, waiting, from, last);
        };
        if (!image)
            for (const int64_t m : marks_)
                if (m > at && m < end) pr.marks.push_back((int) (m - at));
        pr.mark = [this, base](int k, const std::function<bool(uint8_t*)>& save) {
            return rt_.checkpoint_at(base + k, ConvCheckpoint::kPeriodic, ids, save);
        };
        int64_t paused = -1;
        pr.pause = [&](int k) {
            rt_.take_read_commands();
            if (!gives_way()) return false;
            paused = base + k;
            return true;
        };
        const qwada::model::Result r = image ? rt_.session().prefill_embeddings(pr, image->rows.data()) : rt_.session().prefill_chunk(pr);
        at = paused >= 0 ? paused : end;
        if (!r.ok()) {
            qwada::log::error("qwada serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        progress_line("PP", at);
        runtime_.pp_reached = at;
        if (paused >= 0) {
            hold_read();
            cancelled = true;
            return Flow::quit;
        }
    }
    if ((to == turn_at || to == root_at) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

// Each prompt's reusable start goes into its slot first, then the rest of all of them is read at once. A conversation the last
// ones took the memory of has left its slot again: its request reads it on its own.
Flow SessionRuntime::read_joint(std::vector<JointRead>& reads) {
    struct Part {
        JointRead* read;
        std::vector<int64_t> ids;
        std::vector<int32_t> held;   // what the slot holds after: all but the last token
        int64_t resume;
    };
    const auto t0 = Clock::now();
    std::vector<Part> parts;
    for (JointRead& r : reads) {
        admit_slot = r.slot;
        admit_max_new = 1;
        line = "GEN 1 " + r.ids;
        SessionRequest request(*this);
        const Flow flow = request.hold();
        admit_slot = -1;
        if (flow == Flow::error) return flow;
        if (flow != Flow::proceed) continue;
        const std::vector<int64_t>& ids = request.prompt();
        parts.push_back({&r, ids, {ids.begin(), ids.end() - 1}, request.resumed()});
    }
    int64_t total = 0;
    std::erase_if(parts, [&](const Part& p) {
        const BSlot& sl = bs[(size_t) p.read->slot];
        const int64_t has = p.read->slot == 0 ? (live_ok ? (int64_t) live.size() : 0) : sl.cached ? (int64_t) sl.ids.size() : 0;
        const int64_t fresh = (int64_t) p.held.size() - p.resume;
        if (has != p.resume || fresh <= 0 || total + fresh > joint_rows()) return true;
        total += fresh;
        return false;
    });
    if (parts.size() < 2) return Flow::next;
    const auto t1 = Clock::now();
    qwada::core::progress_at("reading several prompts together, tokens", total);
    std::vector<qwada::model::ModelSession*> who;
    std::vector<qwada::model::PrefillRequest> req;
    for (const Part& p : parts) {
        qwada::model::PrefillRequest r;
        r.tokens = p.held.data() + p.resume;
        r.n_tokens = r.total_tokens = (int) ((int64_t) p.held.size() - p.resume);
        r.pos = p.resume;
        who.push_back(sessions_[(size_t) p.read->slot].get());
        req.push_back(std::move(r));
    }
    req[0].live = [](int) { qwada::core::progress_beat(); };
    req[0].stop = [this] { return halted(); };
    req[0].decoding = [this] { return decoding(); };
    req[0].between = [this, from = Clock::now(), last = Clock::now()](double done, bool waiting) mutable {
        take_read_commands();
        return windows_beside(done, waiting, from, last);
    };
    const qwada::model::Result r = model_.prefill_joint(who.data(), req.data(), (int) who.size());
    if (r.status == qwada::model::Status::NotImplemented) return Flow::next;
    const bool stopped = !r.ok() && halted();
    req_imgs.clear();
    for (const Part& p : parts) {
        const int b = p.read->slot;
        BSlot& sl = bs[(size_t) b];
        if (b == 0) {
            live = p.held;
            live_imgs.clear();
            live_ok = r.ok();
            solo_idle_busy = busy_now();
        } else {
            sl.ids = p.held;
            sl.imgs.clear();
            sl.cached = r.ok();
            sl.idle_busy = busy_now();
        }
        if (!r.ok()) continue;
        p.read->resume = p.resume;
        p.read->upto = (int64_t) p.held.size();
        // the conversation's next turn continues from here
        set_active(b);
        if (b > 0) checks.swap(sl.checks);
        const bool saved = checkpoint_at(p.read->upto, ConvCheckpoint::kTurnEnd, p.ids);
        if (b > 0) checks.swap(sl.checks);
        set_active(0);
        if (!saved) {
            std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
            return Flow::error;
        }
    }
    if (!r.ok() && !stopped) {
        qwada::log::error("qwada serve", "%s", r.message.c_str());
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    if (r.ok())
        qwada::log::info("qwada batch", "%zu prompts read together: %lld tokens in %.0f ms, after %.0f ms to restore them", parts.size(),
                          (long long) total, std::chrono::duration<double, std::milli>(Clock::now() - t1).count(),
                          std::chrono::duration<double, std::milli>(t1 - t0).count());
    return Flow::next;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`. The slots'
// windows run between the encoder's layers.
Flow SessionRuntime::enc_command(const std::string& cmd) {
    std::istringstream in(cmd);
    std::string word;
    in >> word;
    std::vector<std::string> words;
    while (in >> word) words.push_back(word);
    std::vector<std::string> replies;
    std::string fail;
    std::function<qwada::model::Beside(double, bool)> between;
    if (batch_on()) between = [this, from = Clock::now(), last = Clock::now()](double done, bool waiting) mutable { return windows_beside(done, waiting, from, last); };
    for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
        std::ifstream f(words[i], std::ios::binary);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<float> rows;
        int rows_n = 0;
        const auto te = Clock::now();
        const qwada::model::Result er = bytes.empty() ? qwada::model::Result{qwada::model::Status::Error, "cannot read the image " + words[i]}
                                                       : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, between);
        if (!er.ok()) { fail = er.message; break; }
        const int32_t nx = 0, ny = 0, width = (int32_t) (rows.size() / (size_t) rows_n);
        const int32_t hdr[5] = {kEmbeddingsMagic, rows_n, nx, ny, width};
        std::FILE* fo = std::fopen(words[i + 1].c_str(), "wb");
        const bool ok = fo && std::fwrite(hdr, sizeof hdr, 1, fo) == 1 &&
                        std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
        if (fo) std::fclose(fo);
        if (!ok) { fail = "cannot write " + words[i + 1]; break; }
        replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                          std::to_string((int) std::chrono::duration<double, std::milli>(Clock::now() - te).count()));
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
    return Flow::next;
}

}  // namespace

int run_session(CommonOptions& o, qwada::core::ModelFile& file, const qwada::model::ModelAdapter& adapter,
                qwada::model::LoadedModel& model) {
    std::string err;
    SessionRuntime runtime(o, file, err, model);
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace qwada::program::serve
