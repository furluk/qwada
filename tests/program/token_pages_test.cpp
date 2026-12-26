// token_pages_test - request lines that repeat an earlier one's tokens by number (serve/token_pages.hpp), and the id
// list parser they share with plain lines.
#include "../../src/program/serve/token_pages.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}
}  // namespace

int main() {
    using V = std::vector<int32_t>;
    qwada::program::serve::TokenPages pages;
    V ids;
    std::string err;
    check(pages.take("^3:3:0:5,6,7", ids, err) && ids == V{5, 6, 7}, "a whole list");
    check(pages.take("^3:3:2:8,9", ids, err) && ids == V{5, 6, 8, 9}, "a list that continues its page");
    check(pages.take("^4:3:3:1", ids, err) && ids == V{5, 6, 8, 1}, "a list that starts like another page");
    check(pages.take("^3:3:4:", ids, err) && ids == V{5, 6, 8, 9}, "the same list again: page 3 is unchanged");
    check(pages.take("^4:4:4:2147483647", ids, err) && ids == V{5, 6, 8, 1, 2147483647}, "page 4 holds its own list");
    for (const char* bad : {"^3:3:5:1", "^16:0:0:1", "^0:16:0:1", "^0:-1:0:1", "^3:3:-1:1", "^3:3:0:", "^3:3:2", "^3:3:x:1",
                            "3:3:2:1", "^", "", "^3:3:2:1,x", "^3:3:2:2147483648", "^3:3:2:-1"}) {
        err.clear();
        check(!pages.take(bad, ids, err) && !err.empty(), bad);
    }
    check(pages.take("^3:3:4:", ids, err) && ids == V{5, 6, 8, 9}, "a refused line changes no page");

    std::vector<int64_t> list;
    using L = std::vector<int64_t>;
    check(qwada::program::cli::parse_i64_list(" 1,2 3,\t4\r\n,,5 ", list, err) && list == L{1, 2, 3, 4, 5}, "separators");
    for (const char* bad : {"", " , ", "1,a", "1.5", "-1", "2147483648", "1,2x"})
        check(!qwada::program::cli::parse_i64_list(bad, list, err) && list.empty(), bad);
    std::printf("token_pages_test: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
