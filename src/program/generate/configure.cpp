#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "qwada/model/adapter.hpp"
#include "qwada/models/builtin.hpp"
#include "qwada/program/gpu_select.hpp"
#include "qwada/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace qwada::program::generate {

namespace cli = qwada::program::cli;

int run(int argc, char** argv) {
    qwada::models::register_builtin_models();
    std::unique_ptr<qwada::program::CommonOptions> options;
    const qwada::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    qwada::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<qwada::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, (adapter != nullptr ? adapter->max_expert_cards() : qwada::model::max_expert_cards()) + 1)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
