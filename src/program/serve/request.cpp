// src/program/serve/request.cpp - ordered execution of one request.
#include "request.hpp"

namespace qwada::program::serve {

namespace {
struct WorkScope {   // what tells the idle conversations' parking where this request works, until it ends
    Runtime& r;
    ~WorkScope() { r.solo_out = nullptr; r.solo_busy = false; r.park_keep = -1; }
};
}  // namespace

Flow Request::execute() {
    const WorkScope scope{runtime_};
    if (const Flow flow = parse(); flow != Flow::proceed) return flow;
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return flow;
    if (const Flow flow = restore(); flow != Flow::proceed) return flow;
    if (const Flow flow = read_prompt(); flow != Flow::proceed) return flow;
    if (const Flow flow = decode(); flow != Flow::proceed) return flow;
    return complete();
}

Flow Request::hold() {
    const WorkScope scope{runtime_};
    if (const Flow flow = parse(); flow != Flow::proceed) return flow;
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return flow;
    if (const Flow flow = restore(); flow != Flow::proceed) return flow;
    runtime_.live.assign(ids32.begin(), ids32.begin() + (std::ptrdiff_t) resume);
    runtime_.live_imgs.clear();
    runtime_.live_ok = resume > 0;
    if (in_slot) {
        keep_in_slot();
        // an empty slot takes the drafter's fresh state too
        if (resume == 0 && !slot_draft_keep(slot_b)) return Flow::error;
    }
    return leave_slot() ? Flow::proceed : Flow::error;
}

}  // namespace qwada::program::serve
