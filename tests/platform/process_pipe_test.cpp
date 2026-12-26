// tests/platform/process_pipe_test.cpp - platform::spawn_piped, the pipe calls and capture_output, with this program as
// the child. CPU only, no model. `--echo` is the child's mode: it answers each line of its input with the same line
// upper-cased on its output, reports on its error stream, and ends with code 7 when its input ends.
#include "qwada/platform/file.hpp"
#include "qwada/platform/process.hpp"
#include "qwada/platform/system.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("process_pipe %-54s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

int child_echo() {
    // the protocol is newline-framed bytes: no text-mode translation may touch it
    qwada::platform::set_stdio_binary();
    std::fprintf(stderr, "child ready\n");
    std::fflush(stderr);
    std::string line;
    while (std::getline(std::cin, line)) {
        for (char& c : line) c = (char) std::toupper((unsigned char) c);
        std::cout << line << "\n" << std::flush;
    }
    return 7;
}

std::string read_line(int fd) {
    std::string line;
    char c = 0;
    while (qwada::platform::pipe_read(fd, &c, 1) == 1 && c != '\n') line += c;
    return line;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--echo") == 0) return child_echo();
    if (argc > 1 && std::strcmp(argv[1], "--both") == 0) {
        std::fputs("to stdout\n", stdout);
        std::fflush(stdout);
        std::fputs("to stderr\n", stderr);
        return 0;
    }
    using namespace qwada::platform;
    const std::string self = module_path();
    check(!self.empty(), "the program knows its own path");
    check(process_id() > 0, "process_id");
    check(!python_interpreter(".").empty(), "python_interpreter names something");

    const std::string log = temp_dir() + "/qwada_process_pipe_test.err";
    PipedChild pc;
    std::string err;
    check(spawn_piped({self, "--echo"}, log, pc, err), "the child starts: " + err);
    if (pc.in_fd >= 0) {
        check(pc.child.id > 0 && pc.out_fd >= 0, "the child has an id and both pipes");
        check(pipe_write_all(pc.in_fd, "hello\n", 6), "a request is written");
        check(read_line(pc.out_fd) == "HELLO", "its reply comes back, no CR");
        std::string big(200000, 'x');
        big += "\n";
        check(pipe_write_all(pc.in_fd, big.data(), big.size()), "a request larger than a pipe buffer is written");
        std::string got = read_line(pc.out_fd);
        check(got.size() == 200000 && got[0] == 'X', "and answered in full");
        check(child_wait(pc.child, 0) == -1, "the child is still running while its input is open");
        using Clock = std::chrono::steady_clock;
        const auto ms = [](Clock::time_point since) {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        };
        auto t0 = Clock::now();
        check(!pipe_wait_readable(pc.out_fd, 0) && !pipe_wait_readable(pc.out_fd, 50) && ms(t0) >= 40,
              "a silent pipe is waited on until the timeout");
        std::vector<double> took;
        bool all = true;
        for (int i = 0; i < 21; ++i) {   // the request leaves while this thread waits for the reply
            std::thread later([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(3 + i % 5));
                t0 = Clock::now();
                (void) pipe_write_all(pc.in_fd, "late\n", 5);
            });
            all = pipe_wait_readable(pc.out_fd, 20000) && all;
            const auto woke = Clock::now();
            later.join();
            took.push_back(std::chrono::duration<double, std::milli>(woke - t0).count());
            all = read_line(pc.out_fd) == "LATE" && all;
        }
        std::sort(took.begin(), took.end());
        std::printf("process_pipe a reply wakes the waiting thread after %.2f ms (median)\n", took[took.size() / 2]);
        check(all && took.back() < 10000, "a reply ends the wait");
        close_fd(pc.in_fd);
        pc.in_fd = -1;
        check(pipe_wait_readable(pc.out_fd, 20000), "the end of the output ends the wait");
        char c;
        check(pipe_read(pc.out_fd, &c, 1) == 0, "the end of its output is seen once it ends");
        check(child_wait(pc.child, 10000) == 7, "its exit code is reported");
        close_fd(pc.out_fd);
        child_close(pc.child);
        std::ifstream f(log);
        std::string line;
        std::getline(f, line);
        check(line.rfind("child ready", 0) == 0, "its error stream went to the log file");
    }
    std::remove(log.c_str());

    // a program that cannot be started is refused, not crashed
    PipedChild none;
    std::string err2;
    const bool started = spawn_piped({temp_dir() + "/qwada_no_such_program"}, log, none, err2);
    if (started) {   // fork starts a child that fails at exec: its exit code says so
        check(child_wait(none.child, 10000) != 0, "a missing program ends non-zero");
        close_fd(none.in_fd);
        close_fd(none.out_fd);
        child_close(none.child);
    } else {
        check(!err2.empty(), "a missing program is refused with a reason");
    }
    std::remove(log.c_str());

    const auto both = capture_output({self, "--both"}, true);
    check(both && both->find("to stdout") != std::string::npos && both->find("to stderr") != std::string::npos,
          "capture_output with stderr mixed in");
    const auto only = capture_output({self, "--both"}, false);
    check(only && only->find("to stdout") != std::string::npos && only->find("to stderr") == std::string::npos,
          "capture_output without stderr");
    return failures ? 1 : 0;
}
