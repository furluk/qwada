// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a batch slot keeps its conversation's shortest and longest checkpoint, one at its very end included.
#include "qwada/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using qwada::program::conv_cache::eviction_victim;
using qwada::program::conv_cache::CheckLength;
using qwada::program::conv_cache::read_marks;
using qwada::program::conv_cache::slot_checks;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("conv_cache_test\n");
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const std::vector<CheckLength> c = {{900}, {100}, {0}, {500}, {1200}, {800, true}};
        const auto at_end = slot_checks(c.data(), c.size(), 900);
        check(at_end.root == 1 && at_end.last == 0, "a slot keeps the checkpoint at its very end");
        check(at_end.before == 3, "and the turn's end before it, not a longer stride");
        const auto past = slot_checks(c.data(), c.size(), 1300);
        check(past.root == 1 && past.before == 0 && past.last == 4, "the last two turns' ends");
        const auto stride = slot_checks(c.data() + 4, 2, 1300);
        check(stride.root == 1 && stride.before < 0 && stride.last == 0, "two are the shortest and the longest");
        const std::vector<CheckLength> strides = {{100}, {300, true}, {600, true}, {900}};
        const auto read = slot_checks(strides.data(), strides.size(), 900);
        check(read.before == 2 && read.stride == 1, "without a turn's end between them, the longest strides");
        const std::vector<CheckLength> turns = {{100}, {300}, {600, true}, {700, true}, {900}};
        const auto doc = slot_checks(turns.data(), turns.size(), 900);
        check(doc.root == 0 && doc.before == 1 && doc.stride == 3 && doc.last == 4, "the stride inside the last turn beside the end of the one before");
        const auto one = slot_checks(c.data(), c.size(), 100);
        check(one.root == 1 && one.last == 1 && one.before < 0, "a single one is both");
        const auto none = slot_checks(c.data(), c.size(), 99);
        check(none.root < 0 && none.last < 0 && none.before < 0, "none within what it holds: none kept");
    }
    {
        check(read_marks(0, 4095).empty() && read_marks(1000, 5000).empty(), "a short read keeps nothing on its way");
        check(read_marks(0, 4096) == std::vector<int64_t>{3072}, "a longer one the state short of its end");
        check(read_marks(20000, 97000) == std::vector<int64_t>{28392, 62184, 95976}, "a long one twice further back");
        check(read_marks(0, 1000000) == std::vector<int64_t>{500000, 965184, 998976}, "the furthest no nearer than the middle");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
