#include "serve.hpp"

#include "qwada/log.hpp"
#include "qwada/platform/file.hpp"
#include "qwada/platform/process.hpp"
#include "qwada/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace qwada::program::cli {

namespace {

/// Runs a Python module of this installation in this process's place, from the installation's directory. Only returns on
/// failure.
int run_module(const char* who, const char* module, std::string python, const std::vector<std::string>& words) {
    const std::string exe = qwada::platform::module_path();
    if (exe.empty()) { qwada::log::error(who, "cannot find this binary"); return 1; }
    const std::string src_dir = qwada::platform::install_root();
    if (src_dir.empty()) { qwada::log::error(who, "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = qwada::platform::python_interpreter(src_dir);
    // A path is relative to the caller's directory. Only its folder is resolved: a virtual environment's interpreter is a
    // link that must keep its own place. A bare name is looked up.
    std::string folder;
    if (const auto cut = python.find_last_of("/\\"); cut != std::string::npos &&
        qwada::platform::absolute_path(python.substr(0, cut + 1), folder)) python = folder + "/" + python.substr(cut + 1);
    if (qwada::platform::set_working_dir(src_dir) != 0) {
        qwada::log::error(who, "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", module, "--engine-bin", exe};
    args.insert(args.end(), words.begin(), words.end());
    // Does not return when it works. Windows has no exec, so this process waits for the child and ends with its
    // exit code. Reaching the line below means it never started, and errno says why.
    qwada::platform::exec_replacing(args);
    qwada::log::error(who, "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace

/// Runs a Python tool, such as setup, over this binary. The working directory changes, so it gets the one its paths are relative to.
int tool_subcommand(const char* who, const char* module, int argc, char** argv) {
    std::string python, here;
    if (!qwada::platform::absolute_path(".", here)) {
        qwada::log::error(who, "cannot read the working directory");
        return 1;
    }
    std::vector<std::string> words = {"--base", here};
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--python") == 0 && i + 1 < argc) python = argv[++i];
        else words.push_back(argv[i]);
    }
    return run_module(who, module, python, words);
}

/// Runs the Python server over this binary. A leading MODEL.basalt stands for `--model MODEL.basalt`.
/// Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    std::string python;
    std::vector<std::string> extra;
    std::vector<std::size_t> model_options;
    bool have_config = false;
    // the working directory changes below: the paths the server reads must not depend on it
    auto absolute = [](const std::string& path, const char* hint = "") {
        std::string real;
        if (!qwada::platform::absolute_path(path, real)) {
            qwada::log::error("qwada serve", "cannot open %s%s", path.c_str(), hint);
            std::exit(1);
        }
        return real;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { qwada::log::error("qwada serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--python") python = value();
        else if (a == "--model" || a.starts_with("--model=")) {
            model_options.push_back(extra.size());
            extra.push_back(a);
            if (a == "--model") extra.push_back(value());
        }
        else if (a == "--config" || a.starts_with("--config=")) {
            have_config = true;
            extra.insert(extra.end(), {"--config", absolute(a == "--config" ? value() : a.substr(9), " (bin/qwada setup writes one)")});
        }
        // only the first argument can be MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !a.empty() && a[0] != '-') extra.insert(extra.end(), {"--model", absolute(a)});
        else extra.push_back(a);
    }
    if (!have_config) {
        for (const auto at : model_options) {
            if (extra[at] == "--model") extra[at + 1] = absolute(extra[at + 1]);
            else extra[at] = "--model=" + absolute(extra[at].substr(8));
        }
    }
    if (extra.empty()) {
        qwada::log::error("qwada", "usage: qwada serve --config FILE [--model NAME] | MODEL.basalt [--python PY] [server args...]");
        qwada::log::error("qwada", "no config file yet: bin/qwada setup writes one");
        return 2;
    }
    return run_module("qwada serve", "serve.server", python, extra);
}

}  // namespace qwada::program::cli
