#include "qwada/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "qwada/core/model_file.hpp"
#include "qwada/models/qwen4exp/kernels/rope_scaling.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/log.hpp"
#include "qwada/models/qwen4exp/options.hpp"
#include "qwada/platform/system.hpp"

#include <algorithm>
#include <cmath>

namespace qwada::models::qwen4exp::cli {

std::string profile_key(const qwada::core::Json& meta) {
    using T = qwada::core::Json::Type;
    const qwada::core::Json* kv = meta.get("gguf_kv");
    const qwada::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    const qwada::core::Json* nl = kv->get(arch->s + ".block_count");
    const qwada::core::Json* ne = kv->get(arch->s + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    uint64_t layers = nl->u64();
    // llama.cpp counts the draft layers in block_count; the key counts the model's
    const qwada::core::Json* nx = kv->get(arch->s + ".nextn_predict_layers");
    if (nx != nullptr && nx->type == T::Int && !nx->neg && nx->u64() < layers) layers -= nx->u64();
    return arch->s + "-" + std::to_string(layers) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512" && key != "qwen4exp-40x256") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
    // Built-in defaults for what is given nowhere: the fastest settings that need no knowledge of the machine.
    // Speculation needs the pack's drafter; prompt chunks are sized from what the expert cache can lend; the experts
    // the GPU does not hold go to page-locked RAM when they fit (a plain file mapping when not); the adaptive tier
    // of a server on one card runs a round every window.  An explicit flag always wins.
    if (!o.spec_given) {
        if (!o.dflash2.empty()) o.spec = kDFlash2VerifyDefault;
        else if (!o.mtp.empty()) o.spec = 8;
    }
    if (!o.prefill_given) {
        o.prefill_auto = o.prefill_auto_fit = true;
        o.prefill_auto_max = 32768;
        o.prefill_chunk = o.prefill_auto_max;
    }
    if (!o.mmap_experts && !o.resident_cpu_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (!o.adapt_every_given && o.serve && !multi_gpu) o.adapt_every = 1;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        qwada::log::error("qwada generate", "--shared-expert-arena backs the resident arena and cannot be used with --mmap-experts");
        return 2;
    }
    if (o.resident_cpu_experts && !o.mmap_experts) {
        qwada::log::error("qwada generate", "--resident-cpu-experts requires --mmap-experts");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> prepare_input_options(Options& o) {
    bool have_tokens = !o.tokens.empty();
    if (o.prefill_auto && o.expert_profile.empty()) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {o.turn_token};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        qwada::log::error("qwada generate", "--tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        qwada::log::error("qwada generate", "invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us");
        return 2;
    }
    if (o.kv.empty()) o.kv = "fp16";
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        qwada::log::error("qwada generate", "--kv must be fp16, int8, q4_0 or k8v4");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu, int min_vram_reserve_mib,
                                              qwada::kernels::RopeScaling& rope_cfg) {
    // positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        qwada::log::error("qwada generate", "--max-context must be below 2^31");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        qwada::log::error("qwada generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    // THE ROPE KNOBS (rope_scaling.hpp).  Anything invalid dies here, at second zero, rather than becoming a
    // NaN angle inside one of the twelve QSA layers.  Only the RANGES are checked - the config itself is
    // resolved after the model file has had its say, right before session_init.
    {
        using RST = qwada::kernels::RopeScalingType;
        // an absent --rope-scaling (the empty default) leaves the type to the model file's rope keys,
        // resolved below; anything present must be one of the three names
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            qwada::log::error("qwada generate", "--rope-scaling must be none, linear or yarn (got '%s')",
                         o.rope_scaling.c_str());
            return 2;
        }
        // every knob FINITE first: `atof("nan")` is NaN, and a NaN passes every range comparison below
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                qwada::log::error("qwada generate", "a rope scaling knob is not a finite number (%g)", v);
                return 2;
            }
        // 0 is the absent default; an explicit factor must extend, not shrink
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            qwada::log::error("qwada generate", "--rope-scale %g must be >= 1 (it extends the context, not shrinks it)",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            qwada::log::error("qwada generate", "--rope-freq-base must be a base above 1 (0 = the model's)");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            qwada::log::error("qwada generate", "invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)");
            return 2;
        }
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0) {
        qwada::log::error("qwada generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        qwada::log::error("qwada generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    // a negative reserve sizes CUDA0's expert cache past the driver's free figure: only where an allocation past it
    // succeeds (a driver that pages device memory), and with no second card
    if (o.vram_reserve_given && o.vram_reserve_mib < 0 &&
        (!qwada::platform::gpu_memory_pages() || multi_gpu || o.peer_device >= 1)) {
        qwada::log::error("qwada", "--vram-reserve-mib %d: a negative reserve needs one GPU whose driver pages device "
                           "memory", o.vram_reserve_mib);
        return 2;
    }
    if (o.vram_reserve_given && o.vram_reserve_mib > 0 && o.vram_reserve_mib < min_vram_reserve_mib) {
        qwada::log::error("qwada", "--vram-reserve-mib %d: use 0 or at least %d", o.vram_reserve_mib,
                           min_vram_reserve_mib);
        return 2;
    }
    if (o.peer_exclusive && (o.peer_device < 1 || !o.resident_cpu_experts || !o.serve)) {
        qwada::log::error("qwada generate", "--peer-exclusive needs a second GPU (--gpu 0,1), --resident-experts and --serve");
        return 2;
    }
    if (o.peer_exclusive && o.peer_devices.size() > 1) {
        qwada::log::error("qwada generate", "--peer-exclusive runs with one expert tier card (--gpu 0,1)");
        return 2;
    }
    // the peer tier is the second card's only user: a layer split would put a second engine part on it
    if (o.peer_device >= 1 && !o.layer_split.empty()) {
        qwada::log::error("qwada generate", "--peer-device cannot be combined with --layer-split (use one or the other)");
        return 2;
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        qwada::log::error("qwada generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }

    return std::nullopt;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (o.kv_resident < 0 && o.kv_resident != qwada::program::kKvResidentAuto) {
        qwada::log::error("qwada generate", "--kv-resident must be auto or >= 0");
        return 2;
    }
    if (o.kv_ram_mib < 0 || (o.kv_ram_mib > 0 && o.kv_resident != qwada::program::kKvResidentAuto)) {
        qwada::log::error("qwada generate", "--kv-ram-mib must be >= 0 and needs --kv-resident auto");
        return 2;
    }
    if (o.kv == "k8v4" && o.kv_resident != 0) {
        qwada::log::error("qwada generate", "--kv k8v4 does not support --kv-resident streaming (yet)");
        return 2;
    }
    return std::nullopt;
}

bool normalize_speculation_options(Options& o) {
    // --serve with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and every step
    // is a one-token window through the verify path.
    const bool no_spec = o.serve && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (qwada/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
    }
    return no_spec;
}

qwada::kernels::SamplerParams sampling_options(const Options& o) {
    qwada::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            qwada::log::info("qwada generate", "sampling greedy");
        else
            qwada::log::info("qwada generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }


    return sp;
}

}  // namespace qwada::models::qwen4exp::cli
