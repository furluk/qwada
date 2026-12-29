// include/qwada/model/flags.hpp - the argument cursor a model's flags read their values from.
#pragma once

#include "qwada/log.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
#include <system_error>
#include <type_traits>

namespace qwada::model {

/// `text`, all of it, as a finite number of the type; `out` changes only when it is one.
template <typename T>
std::errc parse_number(const std::string& text, T& out) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{}) return result.ec;
    if (result.ptr != text.data() + text.size()) return std::errc::invalid_argument;
    if constexpr (std::is_floating_point_v<T>)
        if (!std::isfinite(value)) return std::errc::invalid_argument;
    out = value;
    return std::errc{};
}

/// The number `text` gives flag `what`; anything else ends the program. `also`: what the caller takes besides a number.
template <typename T>
T flag_number(const char* what, const std::string& text, const char* also = "") {
    T value{};
    const std::errc e = parse_number(text, value);
    if (e == std::errc{}) return value;
    if (e == std::errc::result_out_of_range) qwada::log::error("qwada", "%s: %s is out of range", what, text.c_str());
    else qwada::log::error("qwada", "%s: expected %s%s, not '%s'", what, also,
                           std::is_floating_point_v<T> ? "a number" : "a whole number", text.c_str());
    std::exit(2);
}

class FlagArgs {
public:
    FlagArgs(int argc, char** argv, int& i) : argc_(argc), argv_(argv), i_(i) {}
    /// The next argument, the value of flag `what`; a flag without one ends the program.
    const char* next(const char* what) {
        if (i_ + 1 >= argc_) {
            qwada::log::error("qwada", "%s needs a value", what);
            std::exit(2);
        }
        return argv_[++i_];
    }
    /// The next argument as a number; anything else ends the program.
    template <typename T>
    T number(const char* what) { return flag_number<T>(what, next(what)); }
    /// The next argument, for a flag whose value is optional, or null; take() consumes it.
    const char* peek() const { return i_ + 1 < argc_ ? argv_[i_ + 1] : nullptr; }
    void take() { ++i_; }

private:
    int argc_;
    char** argv_;
    int& i_;
};

}  // namespace qwada::model
