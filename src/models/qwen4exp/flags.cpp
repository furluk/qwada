// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "qwada/core/diag.hpp"
#include "qwada/core/draft_cum.hpp"
#include "qwada/log.hpp"
#include "qwada/model/flags.hpp"
#include "qwada/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

namespace qwada::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kRouteTailSkipDefault = 9;
constexpr float kRoutePriorDefault = 0.5f;
}  // namespace

bool parse_flag(const std::string& a, model::FlagArgs& args, Options& o, int& code) {
    if (a == "--rope-scaling") o.rope_scaling = args.next("--rope-scaling");
    else if (a == "--rope-scale") o.rope_scale = args.number<double>("--rope-scale");
    else if (a == "--rope-freq-base") o.rope_freq_base = args.number<double>("--rope-freq-base");
    else if (a == "--rope-freq-scale") o.rope_freq_scale = args.number<double>("--rope-freq-scale");
    else if (a == "--yarn-orig-ctx") o.yarn_orig_ctx = args.number<double>("--yarn-orig-ctx");
    else if (a == "--yarn-ext-factor") o.yarn_ext_factor = args.number<double>("--yarn-ext-factor");
    else if (a == "--yarn-attn-factor") o.yarn_attn_factor = args.number<double>("--yarn-attn-factor");
    else if (a == "--yarn-beta-fast") o.yarn_beta_fast = args.number<double>("--yarn-beta-fast");
    else if (a == "--yarn-beta-slow") o.yarn_beta_slow = args.number<double>("--yarn-beta-slow");
    else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max<int64_t>(0, args.number<int64_t>("--prompt-cache-every"));
    else if (a == "--dump-residual") o.dump_residual = args.next("--dump-residual");
    else if (a == "--dump-mixed") o.dump_mixed = args.next("--dump-mixed");
    else if (a == "--dump-routing") o.dump_routing = args.next("--dump-routing");
    else if (a == "--ple-gguf") o.ple_gguf = args.next("--ple-gguf");
    else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
    else if (a == "--ple-row-cache") o.ple_row_cache = args.number<int64_t>("--ple-row-cache");
    else if (a == "--ple-inflight") o.ple_inflight = args.number<int>("--ple-inflight");
    else if (a == "--ple-delay-us") o.ple_delay_us = args.number<double>("--ple-delay-us");
    else if (a == "--kv") o.kv = args.next("--kv");
    else if (a == "--kv-resident") {
        const std::string v = args.next("--kv-resident");
        o.kv_resident = v == "auto" ? qwada::program::kKvResidentAuto : model::flag_number<int64_t>("--kv-resident", v, "auto or ");
    }
    else if (a == "--kv-ram-mib") o.kv_ram_mib = args.number<int64_t>("--kv-ram-mib");
    else if (a == "--no-capture") o.no_capture = true;
    else if (a == "--no-pool") o.no_pool = true;
    else if (a == "--stage-timing") o.stage_timing = true;
    else if (a == "--graph-only") { o.graph_only = true; o.generates = false; }
    else if (a == "--gpu-only-full") o.gpu_only_full = true;
    else if (a == "--prefill") {
        const std::string v = args.next("--prefill");
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        // auto:N (N = 16384 or 32768) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? model::flag_number<int64_t>("--prefill auto:N", v.substr(5)) : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 32768 ? 32768 : want_max >= 16384 ? 16384 : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : model::flag_number<int64_t>("--prefill", v, "auto or ");
    }
    else if (a == "--vram-elastic") o.vram_elastic = true;
    else if (a == "--vram-segment-mib") o.vram_segment_mib = args.number<int64_t>("--vram-segment-mib");
    else if (a == "--prefill-until") o.prefill_until = args.number<int64_t>("--prefill-until");
    else if (a == "--dump-final-r") o.dump_final_r = args.next("--dump-final-r");
    else if (a == "--spec") { o.spec = args.number<int>("--spec"); o.spec_given = true; }
    else if (a == "--dflash2") o.dflash2 = args.next("--dflash2");
    else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
    else if (a == "--spec-corrupt") o.spec_corrupt = args.number<int>("--spec-corrupt");
    else if (a == "--mtp-window") o.mtp_window = args.number<int64_t>("--mtp-window");
    else if (a == "--adapt-every") { o.adapt_every = args.number<int>("--adapt-every"); o.adapt_every_given = true; }
    else if (a == "--adapt-decay") { o.adapt_decay = args.number<float>("--adapt-decay"); o.adapt_decay_set = true; }
    else if (a == "--prefill-cpu-share") o.prefill_cpu_share = args.number<double>("--prefill-cpu-share");
    else if (a == "--relaxed-drafting") {   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { qwada::log::error("qwada", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
    }
    else if (a == "--route-tail-skip") {   // the value is optional: an integer 1..9 when one follows
        o.route_tail_skip = kRouteTailSkipDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const long v = std::strtol(args.peek(), &e, 10);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (v < 1 || v > 9) { qwada::log::error("qwada", "--route-tail-skip: R must be 1..9"); { code = 2; return true; } }
                o.route_tail_skip = (int) v;
            }
        }
    }
    else if (a == "--route-prior") {   // the value is optional: a number in (0, 16] when one follows
        o.route_prior = kRoutePriorDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 16.0f)) { qwada::log::error("qwada", "--route-prior: LAMBDA must be in (0, 16]"); { code = 2; return true; } }
                o.route_prior = v;
            }
        }
    }
    else if (a == "--short-read") o.short_read = std::max<int64_t>(0, args.number<int64_t>("--short-read"));
    else if (a == "--read-beside") o.read_beside = true;
    else if (a == "--read-decode-share") {
        const double f = args.number<double>("--read-decode-share");
        if (f < 0.0 || f > 1.0) { qwada::log::error("qwada", "--read-decode-share needs 0 to 1"); { code = 2; return true; } }
        o.read_decode_share = f;
    }
    else if (a == "--read-live-chunk") {
        const long long n = args.number<int64_t>("--read-live-chunk");
        if (n < 256 || n % 256 != 0) {
            qwada::log::error("qwada", "--read-live-chunk needs a multiple of 256, at least 256");
            { code = 2; return true; }
        }
        o.read_live_chunk = n;
    }
    else if (a == "--draft-threshold-scale") {
        const char* v = args.next("--draft-threshold-scale");
        char* e = nullptr;
        const float f = std::strtof(v, &e);
        if (e == v || *e != '\0' || !std::isfinite(f) || f < 0.0f) {
            qwada::log::error("qwada", "--draft-threshold-scale needs a number of 0 or more");
            { code = 2; return true; }
        }
        qwada::core::draft_cum_user_scale() = f;
    }
    else if (a == "--suffix-draft") o.suffix_draft = std::max(0, args.number<int>("--suffix-draft"));
    else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, args.number<int>("--mtp-max-t"));
    else if (a == "--control-vector") o.cvec_files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next("--control-vector-scaled"));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                qwada::log::error("qwada", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
    }
    else if (a == "--control-vector-layer-range") {
        o.cvec_first = args.number<int>("--control-vector-layer-range");
        o.cvec_last = args.number<int>("--control-vector-layer-range");
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.cvec_mode = 0;
        else if (m == "add") o.cvec_mode = 1;
        else { qwada::log::error("qwada", "--cvec-mode: add or project, got '%s'", m.c_str()); { code = 2; return true; } }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) o.cvec_single = model::flag_number<int>("--cvec-dir single:L", d.substr(7));
        else { qwada::log::error("qwada", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
    }
    else if (a == "--adapt-swaps") o.adapt_swaps = args.number<int>("--adapt-swaps");
    else if (a == "--peer-exclusive") { o.peer_exclusive = true; o.peer_exclusive_given = true; }
    else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = args.number<int>("--peer-adapt-swaps");
    else if (a == "--no-peer-prefill") o.no_peer_prefill = true;
    else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
    else if (a == "--expert-profile-save-every")
        o.expert_profile_save_min = args.number<double>("--expert-profile-save-every");
    else if (a == "--gpu-stages") o.gpu_stages = true;
    else if (a == "--mmap-experts") o.mmap_experts = true;
    else if (a == "--shared-expert-arena") o.shared_expert_arena = args.next("--shared-expert-arena");
    else if (a == "--resident-cpu-experts") o.resident_cpu_experts = o.resident_cpu_explicit = true;
    else if (a == "--expert-mirror") {
        const std::string mode = args.next("--expert-mirror");
        if (mode == "compact") o.expert_mirror = ExpertMirror::compact;
        else if (mode == "auto") o.expert_mirror = ExpertMirror::automatic;
        else if (mode == "full") o.expert_mirror = ExpertMirror::full;
        else {
            qwada::log::error("qwada", "--expert-mirror expects compact, auto or full, got '%s'", mode.c_str());
            code = 2;
            return true;
        }
    }
    else if (a == "--resident-experts") {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    else if (a == "--stats") o.stats = true;
    else if (a == "--profile") qwada::core::diagnostics().profile = true;
    else if (a == "--wait-stats") qwada::core::diagnostics().wait_stats = true;
    else if (a == "--force-zero-doorbell") qwada::core::diagnostics().zero_doorbell = true;
    else if (a == "--decode-timing") qwada::core::diagnostics().decode_timing = true;
    else if (a == "--draft-log") qwada::core::diagnostics().draft_log = args.next("--draft-log");
    else if (a == "--exp") {
        const std::string list = args.next("--exp");   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { qwada::log::error("qwada generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            const std::string name = kv.substr(0, eq);
            qwada::core::diagnostics().exp[name] = model::flag_number<double>(("--exp " + name).c_str(), kv.substr(eq + 1));
        }
    }
    else return false;
    return true;
}

std::optional<int> finish_flags(Options& o) {
    if (o.expert_mirror != ExpertMirror::compact) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    if (o.route_tail_skip > 0 || o.route_prior > 0.0f || o.relaxed_drafting > 0.0f) {
        qwada::log::warn("qwada", "lossy flags enabled, these flags will affect the accuracy of the served model");
        if (o.relaxed_drafting > 0.0f)
            qwada::log::warn("qwada", "--relaxed-drafting %g accepts draft tokens the model would not pick", (double) o.relaxed_drafting);
        if (o.route_prior > 0.0f)
            qwada::log::warn("qwada", "--route-prior %g changes expert routing", (double) o.route_prior);
        if (o.route_tail_skip > 0)
            qwada::log::warn("qwada", "--route-tail-skip %d drops low-ranked missed experts", o.route_tail_skip);
    }
    return std::nullopt;
}

}  // namespace qwada::models::qwen4exp
