// tests/model/flag_number_test.cpp - the numbers of the command line: a value counts only when all of it is a number.
#include "qwada/model/flags.hpp"

#include <cstdint>
#include <cstdio>

namespace {
int failures = 0;

template <typename T>
void takes(const char* text, T want) {
    T got{};
    const bool ok = qwada::model::parse_number(text, got) == std::errc{} && got == want;
    std::printf("%s takes '%s'\n", ok ? "ok  " : "FAIL", text);
    if (!ok) ++failures;
}

template <typename T>
void refuses(const char* text, std::errc why = std::errc::invalid_argument) {
    T got = T(7);
    const bool ok = qwada::model::parse_number(text, got) == why && got == T(7);
    std::printf("%s refuses '%s'\n", ok ? "ok  " : "FAIL", text);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    takes<int>("16", 16);
    takes<int>("-400", -400);
    takes<int64_t>("1099511627776", int64_t(1) << 40);
    takes<double>("0.6", 0.6);
    takes<double>("1e-05", 1e-05);
    takes<float>("1", 1.0f);
    for (const char* text : {"", "abc", "16x", "1.5", "256K", " 16", "16 "}) refuses<int>(text);
    for (const char* text : {"", "abc", "0,6", "0.6x", "nan", "inf"}) refuses<double>(text);
    refuses<int>("4294967296", std::errc::result_out_of_range);
    return failures ? 1 : 0;
}
