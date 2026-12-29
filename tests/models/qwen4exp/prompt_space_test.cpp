// The prompt buffers in spare VRAM (prompt_space.hpp): growing keeps the address and maps the difference, letting go
// gives the VRAM back, and a size beyond the range still works.  Exits 77 without a CUDA device.
#include "../../exclusive_cuda.hpp"
#include "../../../src/models/qwen4exp/serve/prompt_space.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
constexpr uint64_t MiB = 1ull << 20;

size_t free_vram() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

// the whole block can be written and read back
bool usable(void* p, uint64_t bytes, int v) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemset(p, v, (size_t) bytes) != cudaSuccess ||
        cudaMemcpy(h.data(), p, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (const uint8_t x : h)
        if (x != (uint8_t) v) return false;
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    using namespace qwada::models::qwen4exp::serve;
    int bad = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++bad; }
    };
    const bool ranged = qwada::core::vmm::supported();
    cudaError_t st = cudaSuccess;
    PromptSpace s;
    s.open(256 * MiB);
    const size_t before = free_vram();
    {
        HeldPromptSpace held(&s);
        check(s.data() == nullptr && s.bytes() == 0, "an unused space holds nothing");
        check(held->resize(48 * MiB + 5, st) && usable(s.data(), s.bytes(), 1), "first size");
        void* const at = s.data();
        check(held->resize(160 * MiB, st) && usable(s.data(), 160 * MiB, 2), "larger");
        check(!ranged || s.data() == at, "growing keeps the address");
        const size_t large = free_vram();
        check(held->resize(64 * MiB, st) && usable(s.data(), 64 * MiB, 3), "smaller");
        check(!ranged || s.data() == at, "shrinking keeps the address");
        check(free_vram() >= large + 90 * MiB, "shrinking gives VRAM back");
        check(held->resize(300 * MiB, st) && usable(s.data(), 300 * MiB, 4), "beyond the range");
        check(held->resize(32 * MiB, st) && usable(s.data(), 32 * MiB, 5), "back inside the range");
        check(!ranged || s.data() == at, "the range is used again");
        HeldPromptSpace other = std::move(held);   // the engine keeps it between reads
        check(!held && other->bytes() == 32 * MiB, "handing over keeps the memory");
    }
    check(s.data() == nullptr && s.bytes() == 0, "letting go empties the space");
    check(free_vram() + 4 * MiB >= before, "letting go gives all VRAM back");
    size_t f = 0, total = 0;
    cudaMemGetInfo(&f, &total);
    s.open(2 * total);
    check(!s.resize(2 * total, st) && st == cudaErrorMemoryAllocation && s.bytes() == 0, "too large reports out of memory");
    check(s.resize(16 * MiB, st) && usable(s.data(), 16 * MiB, 6), "usable after a refusal");
    s.close();
    std::printf("prompt space: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
