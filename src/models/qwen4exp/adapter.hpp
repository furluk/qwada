#pragma once
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qwada/model/adapter.hpp"

namespace qwada::models::qwen4exp {
struct Options;
}

namespace qwada::models::qwen4exp {
std::unique_ptr<model::ModelAdapter> make_adapter();
int run_engine(Options& o, std::vector<program::GpuCard>& cards);
bool parse_flag(const std::string& name, model::FlagArgs& args, Options& o, int& code);
std::optional<int> finish_flags(Options& o);
}

namespace qwada::models::qwen4exp::tokenizer {
/// The qwen35 pre-tokenizer: `ends` gets where each piece of the text ends.
void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends);
/// Every pre-tokenizer the model's packs may name (the pack's tokenizer.json says which); the first is the default.
/// Qwen4 packs name `qwen4`: Qwen3.5's split, tiktoken-encoded (a piece that is a vocabulary entry is that token).
std::vector<model::ModelAdapter::PreTokenizer> pretokenizers();
}  // namespace qwada::models::qwen4exp::tokenizer
