#pragma once
// Teacher-forced quality gate against a llama.cpp KL-divergence base (`llama-perplexity --kl-divergence-base`) or a reference of
// whole conversations (quality_ref.hpp).
// The KL-divergence base holds "_logits_", n_ctx (u32), n_vocab, n_chunk (i32), the n_chunk * n_ctx evaluation tokens, then
// per chunk the n_ctx - 1 - n_ctx/2 scored rows (positions n_ctx/2 .. n_ctx-2), each row two floats (scale, min
// log-prob) and n_vocab log-probs quantized to uint16 over [min, max], padded to an even count.
// A serve request with `ppl=K` reads chunk K's first half as its prompt and then teacher-forces the rest through
// the verify windows; every scored row is compared with the base row here and written as one line to
// --ppl-out: chunk pos target nll nll_base kld same_top top top_base dlogp_top_base.
// Of a reference, chunk K is conversation K: its prompt ends before the first scored row's target, and only the scored rows are
// compared. Their KLD counts the tokens the reference left out as one; nll_base is nan for a target among those.
#include "qwada/platform/file.hpp"
#include "qwada/program/quality_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "qwada/log.hpp"

namespace qwada::program {

class PplGate {
public:
    /// the base file and the output file, set from --ppl-base and --ppl-out before the first get()
    static void configure(const std::string& base, const std::string& out) {
        paths().first = base;
        paths().second = out;
    }
    static PplGate& get() {
        static PplGate g;
        return g;
    }
    bool available() const { return (ref_ || fd_ >= 0) && out_ != nullptr; }
    int64_t first() const { return ref_ ? first_ : n_ctx_ / 2; }
    int64_t end() const { return ref_ ? (int64_t) tok_.size() - 1 : n_ctx_ - 1; }   // one past the last scored position
    bool scores(int64_t pos) const { return !ref_ || ref_->scored(chunk_, pos); }
    int32_t token(int64_t pos) const { return tok_[(size_t) pos]; }

    // chunk K's tokens; the request's prompt must be the chunk's first first() + 1 tokens
    bool begin(int chunk, const int64_t* ids, int64_t n, int64_t n_vocab, std::string& err) {
        if (std::string late; !wait(late)) pending_.clear();   // a stopped request's
        if (!available()) { err = "ppl: --ppl-base / --ppl-out not set or not readable"; return false; }
        if (!ref_ && n_vocab != n_vocab_) { err = "ppl: the base has another vocabulary size"; return false; }
        if (chunk < 0 || chunk >= n_chunk_) { err = "ppl: chunk out of range"; return false; }
        if (ref_) {
            tok_ = ref_->tokens(chunk);
            first_ = ref_->first(chunk);
            if (first_ < 0) { err = "ppl: the conversation has no scored row"; return false; }
            if (std::any_of(tok_.begin(), tok_.end(), [&](int32_t t) { return t < 0 || t >= n_vocab; })) {
                err = "ppl: the reference has tokens outside the vocabulary";
                return false;
            }
        }
        if (n != first() + 1) { err = "ppl: the prompt must be the chunk's first " + std::to_string(first() + 1) + " tokens"; return false; }
        if (!ref_) {
            tok_.resize((size_t) n_ctx_);
            if (!read_at(tok_.data(), tok_.size() * 4, 20 + (uint64_t) chunk * n_ctx_ * 4)) {
                err = "ppl: reading the chunk tokens failed";
                return false;
            }
        }
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] != tok_[(size_t) i]) { err = "ppl: the prompt differs from the chunk tokens"; return false; }
        chunk_ = chunk;
        return true;
    }

    // score row `pos` from its head logits (copied); the work runs beside the next window, the lines go out in order
    bool score(int64_t pos, std::vector<float>&& logits, std::string& err) {
        if (!wait(err, kBeside - 1)) return false;
        pending_.push_back(std::async(std::launch::async, [this, pos, l = std::move(logits)]() { return ref_ ? ref_row(pos, l) : row(pos, l); }));
        return true;
    }
    // until at most `left` rows are still being scored
    bool wait(std::string& err, size_t left = 0) {
        bool ok = true;
        while (pending_.size() > left) {
            const std::string line = pending_.front().get();
            pending_.pop_front();
            if (line.empty()) ok = false;
            else std::fputs(line.c_str(), out_);
        }
        if (!ok) err = "ppl: reading a base row failed";
        return ok;
    }
    // the chunk is done: flush its lines and let the page cache drop the base rows it read
    bool finish(std::string& err) {
        const bool ok = wait(err);
        std::fflush(out_);
        if (!ref_) qwada::platform::advise_dontneed(fd_, 0, 0);   // the rows this chunk read need not stay cached
        return ok;
    }

private:
    static constexpr size_t kBeside = 8;   // rows scored at once
    static std::pair<std::string, std::string>& paths() {
        static std::pair<std::string, std::string> p;
        return p;
    }
    PplGate() {
        const char* base = paths().first.c_str();
        const char* out = paths().second.c_str();
        if (paths().first.empty() || paths().second.empty()) return;
        if (QualityRef::named(paths().first)) {
            std::string err;
            auto ref = std::make_unique<QualityRef>();
            if (!ref->open(paths().first, err)) {
                qwada::log::error("qwada ppl", "%s", err.c_str());
                return;
            }
            n_chunk_ = ref->conversations();
            ref_ = std::move(ref);
            out_ = qwada::platform::open_file_utf8(paths().second, "ab");
            if (out_ == nullptr) qwada::log::error("qwada ppl", "cannot write %s", out);
            return;
        }
        fd_ = qwada::platform::open_fd_utf8(paths().first);
        char magic[8];
        uint32_t n_ctx = 0;
        int32_t nv[2] = {0, 0};
        if (fd_ < 0 || !read_at(magic, 8, 0) || std::memcmp(magic, "_logits_", 8) != 0 || !read_at(&n_ctx, 4, 8) ||
            !read_at(nv, 8, 12) || n_ctx < 4 || nv[0] <= 0 || nv[1] <= 0) {
            qwada::log::error("qwada ppl", "%s is not a llama.cpp KL-divergence base", base);
            close_fd();
            return;
        }
        n_ctx_ = n_ctx;
        n_vocab_ = nv[0];
        n_chunk_ = nv[1];
        row_u16_ = 2 * ((n_vocab_ + 1) / 2) + 4;
        out_ = qwada::platform::open_file_utf8(paths().second, "ab");
        if (out_ == nullptr) {
            qwada::log::error("qwada ppl", "cannot write %s", out);
            close_fd();
        }
    }
    ~PplGate() {
        pending_.clear();
        if (out_ != nullptr) std::fclose(out_);
        close_fd();
    }
    void close_fd() {
        qwada::platform::close_fd(fd_);
        fd_ = -1;
    }
    bool read_at(void* dst, size_t bytes, uint64_t off) const {
        uint8_t* p = (uint8_t*) dst;
        while (bytes > 0) {
            const int64_t r = qwada::platform::pread(fd_, p, bytes, off);
            if (r <= 0) return false;
            p += r;
            off += (uint64_t) r;
            bytes -= (size_t) r;
        }
        return true;
    }

    /// The likeliest token of a row, and the log of its logits' summed exponentials.
    static float log_sum(const std::vector<float>& lg, int64_t& top) {
        top = 0;
        for (size_t i = 1; i < lg.size(); ++i)
            if (lg[i] > lg[(size_t) top]) top = (int64_t) i;
        const float maxv = lg[(size_t) top];
        double sum = 0.0;
        for (float v : lg) sum += std::exp(v - maxv);
        return maxv + (float) std::log(sum);
    }

    // A row's line; empty when the base could not be read.
    std::string ref_row(int64_t pos, const std::vector<float>& lg) const {
        std::vector<int32_t> ids;
        std::vector<float> lp;
        float others = 0;
        if (!ref_->row(chunk_, pos, ids, lp, others)) return {};
        int64_t top = 0;
        const float lse = log_sum(lg, top);
        const int32_t tgt = tok_[(size_t) pos + 1];
        double kld = 0.0, rest = 1.0, nll_base = std::numeric_limits<double>::quiet_NaN();
        for (size_t j = 0; j < ids.size(); ++j) {
            if (ids[j] < 0 || (size_t) ids[j] >= lg.size()) return {};
            const double q = lg[(size_t) ids[j]] - lse, r = lp[j];
            kld += std::exp(r) * (r - q);
            rest -= std::exp(q);
            if (ids[j] == tgt) nll_base = -r;
        }
        if (others > 0) kld += others * std::log(others / std::max(rest, 1e-12));
        return line(pos, lse - lg[(size_t) tgt], nll_base, kld, top, ids[0],
                    std::fabs((double) (lg[(size_t) ids[0]] - lse) - (double) lp[0]));
    }

    std::string line(int64_t pos, double nll, double nll_base, double kld, int64_t top, int64_t top_b, double dlogp) const {
        char s[256];
        std::snprintf(s, sizeof s, "%d\t%lld\t%d\t%.6f\t%.6f\t%.7g\t%d\t%lld\t%lld\t%.6f\n", chunk_, (long long) pos,
                     tok_[(size_t) pos + 1], nll, nll_base, kld, (int) (top == top_b), (long long) top, (long long) top_b, dlogp);
        return s;
    }

    // the same arithmetic as llama-perplexity's KL-divergence pass
    std::string row(int64_t pos, const std::vector<float>& lg) const {
        const int64_t r = pos - first(), rows = n_ctx_ - 1 - first();
        const uint64_t off = 20 + (uint64_t) n_chunk_ * n_ctx_ * 4 +
                             ((uint64_t) chunk_ * rows + (uint64_t) r) * (uint64_t) row_u16_ * 2;
        std::vector<uint16_t> base((size_t) row_u16_);
        if (!read_at(base.data(), base.size() * 2, off)) return {};
        float scale, min_lp;
        std::memcpy(&scale, base.data(), 4);
        std::memcpy(&min_lp, base.data() + 2, 4);
        const uint16_t* b = base.data() + 4;
        const int64_t V = n_vocab_;
        int64_t top = 0;
        const float lse = log_sum(lg, top);
        const int32_t tgt = tok_[(size_t) pos + 1];
        const double nll = lse - lg[(size_t) tgt];
        const double nll_base = -(scale * b[tgt] + min_lp);
        double kld = 0.0;
        int64_t top_b = 0;
        float lb_max = 0.0f;
        for (int64_t i = 0; i < V; ++i) {
            const float lb = scale * b[i] + min_lp;
            if (i == 0 || lb > lb_max) { lb_max = lb; top_b = i; }
            if (lb > -16.0f) kld += std::exp(lb) * (lb - lg[(size_t) i] + lse);
        }
        const double dlogp = std::fabs((double) (lg[(size_t) top_b] - lse) - (double) lb_max);
        return line(pos, nll, nll_base, kld, top, top_b, dlogp);
    }

    int fd_ = -1;
    std::FILE* out_ = nullptr;
    int64_t n_ctx_ = 0, n_vocab_ = 0, n_chunk_ = 0, row_u16_ = 0;
    int chunk_ = -1;
    std::vector<int32_t> tok_;
    std::unique_ptr<QualityRef> ref_;   // the base is a reference of conversations
    int64_t first_ = 0;                 // its conversation's first scored row
    std::deque<std::future<std::string>> pending_;   // the rows being scored, in order
};

}  // namespace qwada::program
