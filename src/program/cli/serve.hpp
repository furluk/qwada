#pragma once

namespace qwada::program::cli {

int serve_subcommand(int argc, char** argv);
int tool_subcommand(const char* who, const char* module, int argc, char** argv);

}  // namespace qwada::program::cli
