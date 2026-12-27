// src/models/tokenizer_library.cpp - the engine's tokenizer as a shared library with a C interface, for the Python server:
// it needs a prompt's ids before the engine sees the request (serve/util/native_tokenizer.py).
#include "models/mistral5/tokenizer/pretok.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "qwada/program/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <string_view>

namespace {

struct Handle {
    std::mutex mu;   // encode() keeps scratch and a memo in the tokenizer
    qwada::program::Tokenizer tok;
    std::vector<int32_t> ids;
};

void put_error(const std::string& text, char* err, size_t err_size) {
    if (err == nullptr || err_size == 0) return;
    const size_t n = std::min(text.size(), err_size - 1);
    std::memcpy(err, text.data(), n);
    err[n] = '\0';
}

}  // namespace

extern "C" {

/// A tokenizer from the pack's vocab.json, merges.txt and token_type.json; `pre` is the pre-tokenizer its tokenizer.json
/// names. Null with `err` when the tables or the name are not usable.
void* qwada_tokenizer_open(const char* vocab, size_t vocab_size, const char* merges, size_t merges_size,
                           const char* types, size_t types_size, const char* pre, char* err, size_t err_size) {
    try {
        auto known = qwada::models::qwen4exp::tokenizer::pretokenizers();
        for (auto& p : qwada::models::mistral5::pretokenizers()) known.push_back(p);
        for (const auto& p : known) {
            if (std::string_view(p.name) != pre) continue;
            auto h = std::make_unique<Handle>();
            h->tok.set_pretokenize(p.split);
            h->tok.set_ignore_merges(p.ignore_merges);
            std::string why;
            if (h->tok.load({vocab, vocab_size}, {merges, merges_size}, {types, types_size}, why)) return h.release();
            put_error(why, err, err_size);
            return nullptr;
        }
        put_error("unknown pre-tokenizer " + std::string(pre), err, err_size);
    } catch (const std::exception& e) {
        put_error(e.what(), err, err_size);
    }
    return nullptr;
}

void qwada_tokenizer_close(void* handle) { delete static_cast<Handle*>(handle); }

/// The ids of UTF-8 `text` read as ordinary text: a special token's literal in it stays text. `out` has room for `size`
/// ids, the most a text can have. Returns their number, or -1 with `err`. Calls on one handle may come from any thread.
int64_t qwada_tokenizer_encode(void* handle, const char* text, size_t size, int32_t* out, char* err, size_t err_size) {
    try {
        auto& h = *static_cast<Handle*>(handle);
        const std::lock_guard<std::mutex> lock(h.mu);
        std::string why;
        if (!h.tok.encode({text, size}, false, {{0, size}}, h.ids, why)) {
            put_error(why, err, err_size);
            return -1;
        }
        if (h.ids.size() > size) {
            put_error("more tokens than bytes", err, err_size);
            return -1;
        }
        std::copy(h.ids.begin(), h.ids.end(), out);
        return (int64_t) h.ids.size();
    } catch (const std::exception& e) {
        put_error(e.what(), err, err_size);
        return -1;
    }
}

}  // extern "C"
