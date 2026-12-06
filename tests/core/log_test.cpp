// include/qwada/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "qwada/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using qwada::log::Level;
    using qwada::log::render;
    is(render(Level::info, "qwada generate", "session is up (engine %s)", "1.2"),
       "qwada generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "qwada serve", "RAM %d MiB low", 512), "qwada serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "qwada generate", "cannot open %s", "x.basalt"),
       "qwada generate: error: cannot open x.basalt\n", "error marker after the tag");
    is(render(Level::error, "qwada", "kernel: %s", "bad"), "qwada: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "qwada-bench", "NVML is unavailable"), "qwada-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "qwada load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "qwada load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "qwada serve", "%.0f%% of %lld", 12.0, 7ll), "qwada serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "qwada", "%s", ""), "qwada: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "qwada generate", "%s", longer.c_str()), "qwada generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "qwada serve", "two\nlines"), "qwada serve: two\nlines\n", "an inner newline is kept");
    is(qwada::log::line(Level::warning, "qwada mtp", "text"), "qwada mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        qwada::log::Parsed p;
        if (!qwada::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("qwada generate: error: no GPU"), "error|qwada generate|no GPU", "parse: error");
    is(parsed("qwada serve: warning: low RAM"), "warning|qwada serve|low RAM", "parse: warning");
    is(parsed("qwada load: cuda0 1 2"), "info|qwada load|cuda0 1 2", "parse: info");
    is(parsed("qwada: error: kernel: bad"), "error|qwada|kernel: bad", "parse: no area");
    is(parsed("qwada-bench: warning: NVML"), "warning|qwada-bench|NVML", "parse: a tool's tag");
    is(parsed("qwada error: old form"), "error|qwada|old form", "parse: older error form");
    is(parsed("qwada warning: old form"), "warning|qwada|old form", "parse: older warning form");
    is(parsed("qwada serve: no error here"), "info|qwada serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("qwada (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
