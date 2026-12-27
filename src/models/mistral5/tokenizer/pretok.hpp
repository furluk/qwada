// src/models/mistral5/tokenizer/pretok.hpp - the model's pre-tokenizer.
#pragma once

#include <cstddef>
#include <vector>

namespace qwada::models::mistral5 {

/// The byte offsets where the pieces of `text` (UTF-8) end.
void pretok(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace qwada::models::mistral5
