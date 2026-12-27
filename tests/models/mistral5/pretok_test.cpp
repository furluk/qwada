// tests/models/mistral5/pretok_test.cpp - the pre-tokenizer against the release's expression: fixed cases, and, given a golden
// file (records of `<text bytes> <pieces>\n`, the pieces' end offsets on one line, the text), every record in it.
#include "models/mistral5/tokenizer/pretok.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

std::vector<std::string> split(const std::string& text) {
    std::vector<size_t> ends;
    qwada::models::mistral5::pretok(text.data(), text.size(), ends);
    std::vector<std::string> out;
    size_t from = 0;
    for (const size_t e : ends) {
        out.push_back(text.substr(from, e - from));
        from = e;
    }
    if (from != text.size()) out.push_back("<rest>");
    return out;
}

void expect(const std::string& text, const std::vector<std::string>& want) {
    if (split(text) == want) return;
    ++failures;
    std::printf("FAIL \"%s\":", text.c_str());
    for (const std::string& p : split(text)) std::printf(" [%s]", p.c_str());
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    expect("", {});
    expect("Hello world", {"Hello", " world"});
    expect("camelCase HTTPServer don't", {"camel", "Case", " HTTPServer", " don", "'t"});
    expect("1234567 12 x1y", {"1", "234", "567", " ", "12", " x", "1", "y"});
    expect("a  b\n\n c", {"a", " ", " b", "\n\n", " c"});
    expect("x == y; // z\n", {"x", " ==", " y", ";", " //", " z", "\n"});
    expect("\xc3\x89tude \xe4\xb8\xad\xe6\x96\x87", {"\xc3\x89tude", " \xe4\xb8\xad\xe6\x96\x87"});
    expect("end   ", {"end", "   "});
    int records = 0;
    if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary);
        size_t bytes = 0, n = 0;
        while (f >> bytes >> n) {
            std::vector<size_t> want(n), got;
            for (size_t& e : want) f >> e;
            f.get();
            std::string text(bytes, '\0');
            f.read(text.data(), (std::streamsize) bytes);
            qwada::models::mistral5::pretok(text.data(), text.size(), got);
            ++records;
            if (got != want && ++failures <= 10) std::printf("FAIL record %d: \"%s\"\n", records, text.c_str());
        }
    }
    std::printf("mistral5_pretok_test: %d records, %d failures\n", records, failures);
    return failures != 0;
}
