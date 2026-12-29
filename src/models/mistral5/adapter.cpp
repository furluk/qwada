// src/models/mistral5/adapter.cpp - registers the architecture, validates and describes the file from its `mistral5.*`
// metadata, and loads the pack into a Mistral5Model.
#include "models/mistral5/adapter.hpp"

#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/tokenizer/pretok.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/log.hpp"
#include "qwada/model/flags.hpp"
#include "qwada/program/options.hpp"

namespace qwada::models::mistral5 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        auto m = std::make_unique<Mistral5Model>();
        if (model::Result r = m->load(req); !r.ok()) return r;
        out = std::move(m);
        return {};
    }
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "mistral5-72x512") return {};
        return {key + ".prof"};
    }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }
    PreTokenizer pretokenizer() const override { return mistral5::pretokenizers().front(); }
    std::vector<PreTokenizer> pretokenizers() const override { return mistral5::pretokenizers(); }
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", ""}; }
    // A call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each call with its own [TOOL_CALLS]. The model opens its thinking
    // itself.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = f.trigger = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        f.reply_opens_think = true;
        return f;
    }
    std::string model_name(const GgufFile& g) const override { return model_name_meta(g); }
    int quality_window() const override { return kRows; }
    int max_expert_cards() const override { return 1; }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (name == "--kv") o.kv = args.next("--kv");
        else if (name == "--kv-resident") {
            const std::string v = args.next("--kv-resident");
            o.kv_resident = v == "auto" ? program::kKvResidentAuto : model::flag_number<int64_t>("--kv-resident", v, "auto or ");
        }
        else if (name == "--kv-ram-mib") o.kv_ram_mib = args.number<int64_t>("--kv-ram-mib");
        else if (name == "--spec") o.spec = args.number<int>("--spec"), o.spec_given = true;
        else if (name == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
        else if (name == "--draft-log") core::diagnostics().draft_log = args.next("--draft-log");
        else if (name == "--diag-teacher") o.diag_teacher = true;
        else if (name == "--diag-tier-frozen") o.diag_tier_frozen = true;
        else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp8" && o.kv != "int8") {
            log::error("qwada mistral5", "--kv %s: this model takes fp8 or int8", o.kv.c_str());
            return 2;
        }
        if (o.kv_resident < 0 && o.kv_resident != program::kKvResidentAuto) {
            log::error("qwada mistral5", "--kv-resident must be auto or >= 0");
            return 2;
        }
        if (o.kv_ram_mib < 0 || (o.kv_ram_mib > 0 && o.kv_resident == 0)) {
            log::error("qwada mistral5", "--kv-ram-mib must be >= 0 and needs --kv-resident");
            return 2;
        }
        if (!o.spec_given) o.spec = kMaxDrafts + 1;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace qwada::models::mistral5
