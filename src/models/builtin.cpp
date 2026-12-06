#include "qwada/models/builtin.hpp"

#include "qwada/model/adapter.hpp"
#include "models/qwen4exp/adapter.hpp"

namespace qwada::models {

void register_builtin_models() {
    if (model::find_adapter("qwen4exp") == nullptr) model::register_adapter(qwen4exp::make_adapter());
}

}  // namespace qwada::models
