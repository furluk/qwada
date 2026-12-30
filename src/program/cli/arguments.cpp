#include "arguments.hpp"
#include "help.hpp"
#include "tokens.hpp"

#include "qwada/core/draft_cum.hpp"
#include "qwada/log.hpp"
#include "qwada/model/adapter.hpp"
#include "qwada/model/flags.hpp"
#include "qwada/program/options.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace qwada::program::cli {
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter) {
    bool have_tokens = false, unknown = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        model::FlagArgs args(argc, argv, i);
        auto next = [&](const char* what) { return args.next(what); };
        bool parsed = true;
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--model") o.model = next("--model");
        else if (a == "--tokens") {
            if (have_tokens) { qwada::log::error("qwada", "supply one token input only"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { qwada::log::error("qwada", "%s", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { qwada::log::error("qwada", "supply one token input only"); return 2; }
            if (const auto code = load_tokens_file(next("--tokens-file"), o.tokens)) return *code;
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = args.number<int64_t>("--max-new");
        else if (a == "--max-context") { o.max_context = args.number<int64_t>("--max-context"); }
        else if (a == "--diag-dump") o.diag_dump = next("--diag-dump");
        else if (a == "--diag-tier-ram") o.diag_tier_ram = args.number<int>("--diag-tier-ram");
        else if (a == "--diag-tier-vram") o.diag_tier_vram = args.number<int>("--diag-tier-vram");
        else if (a == "--diag-serial-prompt") o.diag_serial_prompt = true;
        else if (a == "--diag-logits") o.diag_logits = next("--diag-logits");
        else if (a == "--image") o.images.push_back(next("--image"));
        else if (a == "--image-at") o.image_at.push_back(args.number<int64_t>("--image-at"));
        else if (a == "--image-pad-id") { o.image_pad_id = args.number<int64_t>("--image-pad-id"); o.image_pad_given = true; }
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) args.number<int64_t>("--seed"); o.greedy = false; }
        else if (a == "--top-k") o.top_k = args.number<int>("--top-k");
        else if (a == "--top-p") o.top_p = args.number<float>("--top-p");
        else if (a == "--temperature") o.temperature = args.number<float>("--temperature");
        else if (a == "--pool-workers") { o.pool_workers = args.number<int>("--pool-workers"); o.pool_workers_given = true; }
        else if (a == "--pool-affinity") {
            const std::string v = next("--pool-affinity");
            o.pool_affinity_given = true;
            if (v == "auto") o.pool_affinity = qwada::kernels::cpu::PoolAffinity::Auto;
            else if (v == "p-cores" || v == "pcores") o.pool_affinity = qwada::kernels::cpu::PoolAffinity::PCores;
            else if (v == "all") o.pool_affinity = qwada::kernels::cpu::PoolAffinity::All;
            else {
                qwada::log::error("qwada generate", "unknown --pool-affinity value '%s' (expected auto, p-cores, or all)", v.c_str());
                return 2;
            }
        }
        else parsed = false;
        // The chain continues in a second statement: the compiler limits how deeply `else if` blocks may nest.
        if (!parsed) {
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : model::flag_number<int>("--expert-cache", v, "auto or ");
        }
        else if (a == "--gpu") o.gpu = next("--gpu");
        else if (a == "--gpu-plan") o.gpu_plan = true;
        else if (a == "--exclusive-cuda") o.exclusive_cuda = true;
        else if (a == "--ppl-base") o.ppl_base = next("--ppl-base");
        else if (a == "--ppl-out") o.ppl_out = next("--ppl-out");
        else if (a == "--vram-reserve-mib") {
            o.vram_reserve_mib = args.number<int>("--vram-reserve-mib");
            o.vram_reserve_given = true;
        }
        else if (a == "--draft-threshold-scale") {
            const char* v = next("--draft-threshold-scale");
            char* e = nullptr;
            const float f = std::strtof(v, &e);
            if (e == v || *e != '\0' || !std::isfinite(f) || f < 0.0f) {
                qwada::log::error("qwada", "--draft-threshold-scale needs a number of 0 or more");
                return 2;
            }
            qwada::core::draft_cum_user_scale() = f;
        }
        else if (a == "--batch") o.batch = args.number<int>("--batch");
        else if (a == "--slots") o.batch = args.number<int>("--slots");   // the same as --batch
        else if (a == "--grammar") {
            const std::string v = next("--grammar");
            if (v != "on" && v != "off") { qwada::log::error("qwada", "--grammar: on or off"); return 2; }
            o.grammar = v == "on";
        }
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--serve") o.serve = true;
        else if (a == "--vision") { o.vision = true; o.vision_in_engine = true; }
        else if (a == "--vision-external") o.vision = true;
        else if (a == "--vision-max-tokens") {
            const std::string v = next("--vision-max-tokens");
            int n = 0;
            const auto result = std::from_chars(v.data(), v.data() + v.size(), n);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || n < 8 ||
                n > std::numeric_limits<int>::max() / 4) {
                qwada::log::error("qwada", "--vision-max-tokens needs an integer from 8 to %d",
                                   std::numeric_limits<int>::max() / 4);
                return 2;
            }
            o.vision_max_tokens = n;
        }
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, args.number<int>("--prompt-cache"));
        else if (a == "--conversation-cache-dynamic") o.conversation_cache_dynamic = true;
        else if (a == "--conversation-cache-dir") o.conversation_cache_dir = next("--conversation-cache-dir");
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-disk-mib" ||
                 a == "--conversation-cache-min-tokens" || a == "--ram-reserve-mib") {
            const std::string value = next(a.c_str());
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens"
                                  ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                qwada::log::error("qwada", "%s needs a nonnegative integer within range", a.c_str());
                return 2;
            }
            if (a == "--conversation-cache-mib") o.conversation_cache_mib = number;
            else if (a == "--conversation-cache-min-free-mib") o.conversation_cache_min_free_mib = number;
            else if (a == "--conversation-cache-disk-mib") o.conversation_cache_disk_mib = number;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = (int) number;
            else if (a == "--ram-reserve-mib") o.ram_reserve_mib = number;
            else o.conversation_cache_slots = (int) number;
        }
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max<int64_t>(0, args.number<int64_t>("--prompt-cache-root"));
        else if (a == "--turn-token") { o.turn_token = args.number<int64_t>("--turn-token"); o.turn_token_given = true; }
        else if (a == "--tail-role-token") o.tail_role_token = args.number<int64_t>("--tail-role-token");
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { qwada::log::error("qwada", "--eos-ids: %s", e.c_str()); return 2; }
            o.stop_eos = true;
        }
        else if (a == "--peer-reserve-mib") o.peer_reserve_mib = args.number<int>("--peer-reserve-mib");
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--resident-budget-gib") {
            const double gib = args.number<double>("--resident-budget-gib");
            if (!(gib > 0.0)) { qwada::log::error("qwada generate", "--resident-budget-gib needs N > 0"); return 2; }
            o.resident_budget = (uint64_t) (gib * 1073741824.0);
            o.resident_budget_given = true;
        }
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.  A flag another model takes is unknown to this one.
            int code = 0;
            if (adapter == nullptr || !adapter->parse_flag(a, args, o, code)) {
                qwada::log::error("qwada", "unknown argument: %s", a.c_str());
                unknown = true;   // the rest is read too: one run names every unknown flag
                while (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ++i;
            }
            if (code != 0) return code;
        }
        }
    }
    if (unknown) { usage(); return 2; }
    if (o.vision_max_tokens != 0 && !o.vision_in_engine) {
        qwada::log::error("qwada", "--vision-max-tokens needs --vision");
        return 2;
    }
    qwada::platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
    if (o.serve && o.ram_reserve_mib == 0 && !o.gpu_plan)
        qwada::log::warn("qwada", "RAM guard off (--ram-reserve-mib 0): low RAM can stop the engine or the machine");
    if (adapter != nullptr) return adapter->finish_flags(o);
    return std::nullopt;
}

}  // namespace qwada::program::cli
