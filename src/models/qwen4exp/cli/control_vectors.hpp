// Load the control-vector files selected by the CLI.
#pragma once

#include "qwada/models/qwen4exp/shared_names.hpp"
#include <string>

namespace qwada::core {
struct ModelGeometry;
}

namespace qwada::models::qwen4exp {
struct Options;
}

namespace qwada::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const qwada::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace qwada::models::qwen4exp::cli
