// include/qwada/program/quality_ref.hpp - a reference of whole conversations for the quality gate, in safetensors: every
// assistant row's likeliest tokens with their log-probabilities, and the probability of all the others together.
// Tensors: tokens and roles by token (role 1: the assistant wrote it), conv_off the conversations' first tokens, row_off each
// row's first entry in topk_ids and topk_lp (the likeliest first), leftover by row. Row i predicts token i + 1.
#pragma once

#include "qwada/platform/file.hpp"
#include "qwada/program/json_scan.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace qwada::program {

class QualityRef {
public:
    QualityRef() = default;
    QualityRef(const QualityRef&) = delete;
    QualityRef& operator=(const QualityRef&) = delete;
    ~QualityRef() { platform::close_fd(fd_); }

    static bool named(const std::string& path) { return path.ends_with(".safetensors"); }

    /// Everything but the rows' entries, which stay in the file.
    bool open(const std::string& path, std::string& err) {
        err = path + ": not a quality reference";
        uint64_t head = 0;
        fd_ = platform::open_fd_utf8(path);
        if (fd_ < 0 || !platform::file_size(path, size_) || size_ < 8 || !platform::pread_all(fd_, &head, 8, 0) || head > size_ - 8 ||
            head > kMostHeader)
            return false;
        std::string json((size_t) head, '\0');
        if (!platform::pread_all(fd_, json.data(), head, 8) || !directory(json)) return false;
        data_ = 8 + head;
        std::vector<uint8_t> roles;
        if (!load("conv_off", "I64", conv_) || !load("row_off", "I64", row_) || !load("tokens", "I32", tokens_) ||
            !load("roles", "U8", roles) || !load("leftover", "F32", leftover_))
            return false;
        const size_t n = tokens_.size();
        const Tensor &ids = tensors_["topk_ids"], &lp = tensors_["topk_lp"];
        if (ids.type != "I32" || lp.type != "F32" || ids.bytes != lp.bytes || !rising(conv_, (int64_t) n) ||
            row_.size() != n + 1 || !rising(row_, (int64_t) (ids.bytes / 4)) || roles.size() != n || leftover_.size() != n)
            return false;
        scored_.resize(n);
        for (size_t i = 0; i + 1 < n; ++i) scored_[i] = row_[i + 1] > row_[i] && roles[i + 1] == 1;
        err.clear();
        return true;
    }
    int conversations() const { return (int) conv_.size() - 1; }
    std::vector<int32_t> tokens(int c) const { return {tokens_.begin() + conv_[(size_t) c], tokens_.begin() + conv_[(size_t) c + 1]}; }
    /// Whether the row at `pos` of conversation c is scored, and the first that is (-1: none).
    bool scored(int c, int64_t pos) const {
        const int64_t i = conv_[(size_t) c] + pos;
        return i + 1 < conv_[(size_t) c + 1] && scored_[(size_t) i];
    }
    int64_t first(int c) const {
        for (int64_t p = 0; p < conv_[(size_t) c + 1] - conv_[(size_t) c]; ++p)
            if (scored(c, p)) return p;
        return -1;
    }
    /// The row's stored tokens and log-probabilities, and the others' probability.
    bool row(int c, int64_t pos, std::vector<int32_t>& ids, std::vector<float>& lp, float& others) const {
        const size_t i = (size_t) (conv_[(size_t) c] + pos), n = (size_t) (row_[i + 1] - row_[i]);
        ids.resize(n);
        lp.resize(n);
        others = leftover_[i];
        return n > 0 && platform::pread_all(fd_, ids.data(), n * 4, data_ + tensors_.at("topk_ids").at + (uint64_t) row_[i] * 4) &&
               platform::pread_all(fd_, lp.data(), n * 4, data_ + tensors_.at("topk_lp").at + (uint64_t) row_[i] * 4);
    }

private:
    static constexpr uint64_t kMostHeader = 64ull << 20;
    struct Tensor {
        std::string type;
        uint64_t at = 0, bytes = 0;
    };

    static bool rising(const std::vector<int64_t>& v, int64_t last) {
        if (v.size() < 2 || v.front() != 0 || v.back() != last) return false;
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i] < v[i - 1]) return false;
        return true;
    }

    // {"__metadata__": {name: text}, name: {"dtype": text, "shape": [..], "data_offsets": [begin, end]}, ...}
    bool directory(const std::string& text) {
        json::Scan s{text};
        std::string name, key, skipped;
        const auto members = [&](const auto& value) {
            if (!s.eat('{')) return false;
            if (s.eat('}')) return true;
            do {
                if (!s.str(key) || !s.eat(':') || !value()) return false;
            } while (s.eat(','));
            return s.eat('}');
        };
        const auto numbers = [&](std::vector<int64_t>& v) {
            if (!s.eat('[')) return false;
            if (s.eat(']')) return true;
            do {
                if (!s.integer(v.emplace_back())) return false;
            } while (s.eat(','));
            return s.eat(']');
        };
        return members([&] {
            name = key;
            if (name == "__metadata__") return members([&] { return s.str(skipped); });
            Tensor t;
            std::vector<int64_t> shape, span;
            if (!members([&] { return key == "dtype" ? s.str(t.type) : key == "shape" ? numbers(shape) : key == "data_offsets" && numbers(span); }) ||
                span.size() != 2 || span[1] < span[0] || (uint64_t) span[1] > size_ - 8 - text.size())
                return false;
            t.at = (uint64_t) span[0];
            t.bytes = (uint64_t) (span[1] - span[0]);
            tensors_[name] = t;
            return true;
        });
    }

    template <class T>
    bool load(const char* name, const char* type, std::vector<T>& out) const {
        const auto t = tensors_.find(name);
        if (t == tensors_.end() || t->second.type != type) return false;
        out.resize((size_t) (t->second.bytes / sizeof(T)));
        return platform::pread_all(fd_, out.data(), out.size() * sizeof(T), data_ + t->second.at);
    }

    int fd_ = -1;
    uint64_t size_ = 0, data_ = 0;
    std::map<std::string, Tensor> tensors_;
    std::vector<int64_t> conv_, row_;
    std::vector<int32_t> tokens_;
    std::vector<float> leftover_;
    std::vector<uint8_t> scored_;
};

}  // namespace qwada::program
