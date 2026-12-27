// tests/model/adapter_builtin_test.cpp - the program's own registration: the real adapters, once each, and their contracts.
// Linking the models needs the CUDA runtime, so this runs where that is installed; no GPU work.
#include "qwada/model/adapter.hpp"
#include "qwada/models/builtin.hpp"

#include <cstdio>
#include <memory>

int main() {
    using namespace qwada;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    check(model::find_adapter("qwen4exp") != nullptr, "the qwen4exp adapter is registered");
    check(model::find_adapter("mistral5") != nullptr, "the mistral5 adapter is registered");
    check(model::adapter_names().size() == 2, "registering twice keeps one adapter per name");
    if (const model::ModelAdapter* qw = model::find_adapter("qwen4exp")) {
        std::unique_ptr<model::LoadedModel> loaded;
        check(qw->load({}, loaded).status == model::Status::NotImplemented, "qwen4exp has no shared-server load: it runs its own start");
    }
    if (const model::ModelAdapter* mt = model::find_adapter("mistral5")) {
        std::unique_ptr<model::LoadedModel> loaded;
        const model::Result r = mt->load({}, loaded);
        check(!r.ok() && r.status != model::Status::NotImplemented && loaded == nullptr, "mistral5 loads itself, and refuses a start without a file");
        const auto form = mt->tool_form();
        check(form.json_args && form.reply_opens_think && form.trigger == "[TOOL_CALLS]", "mistral5 writes JSON arguments and opens its own thinking");
        check(mt->pretokenizers().size() == 2 && mt->pretokenizer().ignore_merges, "mistral5 names its pre-tokenizer twice");
    }
    return failures ? 1 : 0;
}
