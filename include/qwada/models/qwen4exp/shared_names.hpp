// include/qwada/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace qwada::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace qwada::program

namespace qwada::models::qwen4exp {
using namespace qwada::program;
namespace cli { using namespace qwada::program::cli; }
namespace serve { using namespace qwada::program::serve; }
namespace tokenizer { using namespace qwada::program::tokenizer; }
}  // namespace qwada::models::qwen4exp
