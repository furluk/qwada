// src/program/serve/joint.cpp - BREAD: several slots' prompts read together.
#include "state.hpp"

namespace qwada::program::serve {

// BREAD <slot>:<id,id,...> <slot>:<id,id,...> ...: reads each prompt but its last token into its slot, all of them at
// once, and answers BREAD <ms> <slot>:<reused>:<held> ... with the ones it read.  Each prompt's BGEN then finds its
// slot holding it; one that is not in the answer is read by its BGEN.
Flow Runtime::joint_command() {
    const auto t0 = Clock::now();
    std::vector<JointRead> reads;
    std::istringstream in(line.substr(6));
    for (std::string item; in >> item;) {
        const size_t colon = item.find(':');
        char* end = nullptr;
        const long b = std::strtol(item.c_str(), &end, 10);
        const bool known = std::any_of(reads.begin(), reads.end(), [&](const JointRead& r) { return r.slot == (int) b; });
        if (colon == std::string::npos || end != item.c_str() + colon || b < 0 || b >= (long) bs.size() ||
            bs[(size_t) b].active || known)
            continue;
        reads.push_back({(int) b, item.substr(colon + 1)});
    }
    if (reads.size() > 1 && joint_rows() > 0 && read_joint(reads) == Flow::error) return Flow::error;
    std::string answer = "BREAD " + std::to_string(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    for (const JointRead& r : reads)
        if (r.upto > 0) {
            answer += " " + std::to_string(r.slot) + ":" + std::to_string(r.resume) + ":" + std::to_string(r.upto);
            ++joint_due;
        }
    std::printf("%s\n", answer.c_str());
    std::fflush(stdout);
    return Flow::next;
}

}  // namespace qwada::program::serve
