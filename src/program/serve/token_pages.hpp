// src/program/serve/token_pages.hpp - request lines that name what an earlier one already sent.
#pragma once
#include "../cli/tokens.hpp"

#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace qwada::program::serve {

// The token lists the client sent last, in pages it numbers itself.  A request writes "^<to>:<from>:<keep>:<id,...>"
// where its ids would be: the first `keep` ids of page `from`, then the ids given.  The whole list becomes page `to`.
// Both sides follow the same stream, so their pages agree whatever becomes of the requests.
class TokenPages {
public:
    static constexpr int kPages = 16;

    bool take(const char* text, std::vector<int32_t>& ids, std::string& err) {
        const char* p = text;
        const char* const end = text + std::strlen(text);
        int64_t v[3] = {};
        if (p == end || *p++ != '^') return refuse(err, "not a page");
        for (int64_t& x : v) {
            const auto r = std::from_chars(p, end, x);
            if (r.ec != std::errc{} || r.ptr == end || *r.ptr != ':') return refuse(err, "expected ^<to>:<from>:<keep>:<ids>");
            p = r.ptr + 1;
        }
        const auto [to, from, keep] = v;
        if (to < 0 || to >= kPages || from < 0 || from >= kPages || keep < 0 || keep > (int64_t) pages_[from].size())
            return refuse(err, "tokens that were not sent");
        std::vector<int64_t> tail;
        if ((*p != '\0' || keep == 0) && !cli::parse_i64_list(p, tail, err)) return false;
        ids.clear();
        ids.reserve((size_t) keep + tail.size());
        ids.assign(pages_[from].begin(), pages_[from].begin() + (std::ptrdiff_t) keep);
        ids.insert(ids.end(), tail.begin(), tail.end());
        pages_[to] = ids;
        return true;
    }

private:
    static bool refuse(std::string& err, const char* why) { err = std::string("token page: ") + why; return false; }
    std::vector<int32_t> pages_[kPages];
};

}  // namespace qwada::program::serve
