// src/models/mistral5/tokenizer/pretok.hpp - the model's pre-tokenizer.
#pragma once

#include "qwada/model/adapter.hpp"

#include <cstddef>
#include <vector>

namespace qwada::models::mistral5 {

/// The byte offsets where the pieces of `text` (UTF-8) end.
void pretok(const char* text, size_t size, std::vector<size_t>& ends);

/// Every pre-tokenizer the model's packs may name; the first is the default.
inline std::vector<model::ModelAdapter::PreTokenizer> pretokenizers() {
    return {{"mistral5", pretok, true}, {"tekken", pretok, true}};
}

}  // namespace qwada::models::mistral5
