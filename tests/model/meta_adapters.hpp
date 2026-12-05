// tests/model/meta_adapters.hpp - registers an adapter per architecture that has the model's metadata rules and nothing
// else, so a CPU test links no model and no runtime.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/qwen4exp/meta.hpp"

#include <memory>
#include <string>

namespace basalt::test {

class MetaAdapter final : public model::ModelAdapter {
public:
    using Validate = std::string (*)(const GgufFile&);
    using Describe = model::ModelDesc (*)(const GgufFile&);
    using Name = std::string (*)(const GgufFile&);
    MetaAdapter(const char* arch, Validate validate, Describe describe, Name name)
        : arch_(arch), validate_(validate), describe_(describe), name_(name) {}
    const char* arch() const override { return arch_; }
    std::string validate(const GgufFile& g) const override { return validate_(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_(g); }
    std::string model_name(const GgufFile& g) const override { return name_(g); }
    model::Result load(const model::LoadRequest&, std::unique_ptr<model::LoadedModel>&) const override {
        return {model::Status::NotImplemented, "metadata only"};
    }
    model::TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_expert_cards() const override { return 0; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }

private:
    const char* arch_;
    Validate validate_;
    Describe describe_;
    Name name_;
};

inline void register_meta_adapters() {
    if (model::find_adapter("qwen4exp") == nullptr)
        model::register_adapter(std::make_unique<MetaAdapter>("qwen4exp", models::qwen4exp::validate_meta,
                                                              models::qwen4exp::describe_meta, models::qwen4exp::model_name_meta));
}

}  // namespace basalt::test
