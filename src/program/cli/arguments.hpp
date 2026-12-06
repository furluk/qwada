#pragma once

#include <optional>
#include <string>

namespace qwada::program { struct CommonOptions; }
namespace qwada::model { class ModelAdapter; }

namespace qwada::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace qwada::program::cli
