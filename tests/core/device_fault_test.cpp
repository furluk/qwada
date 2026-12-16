// A card the runtime cannot serve is reported with the call, the error and the card, and leaves no error behind.
#include "../exclusive_cuda.hpp"
#include "qwada/core/device.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    using namespace qwada::core;
    std::string why;
    uint64_t f = 0, t = 0;
    check(!device_memory(99, f, t, why), "a card that does not exist has no memory to read");
    check(why.rfind("cuda", 0) == 0 && why.find("(code ") != std::string::npos && why.find("device 99 of ") != std::string::npos,
          "the failure names the call, the error code and the card");
    why.clear();
    check(!devices_allocate({99}, why) && why.find("device 99 of ") != std::string::npos, "an unserved card fails the allocation check");
    check(cudaGetLastError() == cudaSuccess, "the checks leave no sticky error");
    check(devices_allocate({}, why), "no cards, nothing to fail");
    std::string why2;
    check(devices_allocate({-1}, why) == device_memory(-1, f, t, why2), "the current card (-1) is served exactly when it answers a query");
    // The optional card monitor must not return a previous card's reading on a failed lookup.
    uint64_t bytes = 0;
    const bool available = device_card_free(0, bytes);
    bytes = UINT64_MAX;
    check(!device_card_free(99, bytes) && bytes == UINT64_MAX, "no stale reading for a missing card");
    if (available) {
        check(device_card_free(0, bytes) && bytes != UINT64_MAX, "card monitor still answers after a bad ordinal");
        check(device_card_free(0, bytes), "repeat card monitor query");
    }
    check(cudaGetLastError() == cudaSuccess, "the card monitor leaves no sticky error");
    std::printf(fails == 0 ? "device_fault: ok\n" : "device_fault: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
