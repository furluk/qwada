// The pre-tokenizers the model's packs may name.
#include "models/qwen4exp/adapter.hpp"

namespace qwada::models::qwen4exp::tokenizer {
std::vector<model::ModelAdapter::PreTokenizer> pretokenizers() {
    return {{"qwen35", pretok_qwen35}, {"qwen4", pretok_qwen35, true}};
}
}  // namespace qwada::models::qwen4exp::tokenizer
