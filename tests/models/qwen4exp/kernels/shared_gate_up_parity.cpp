// tests/models/qwen4exp/kernels/shared_gate_up_parity.cpp - the shared expert's paired gate/up kernel, bitwise against
// separate and single-column products and against the CPU. --bench times it.
#include "../../../exclusive_cuda.hpp"
#include "../../../kernels/mmvq_pair.hpp"
#include "qwada/models/qwen4exp/kernels/shared_gate_up.hpp"

#include <string>

int main(int argc, char** argv) {
    namespace k = qwada::kernels;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 2;
        bench |= arg == "--bench";
    }
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;
    struct Shape { int type, n_in, n_out, first; } const shapes[] = {
        {8, 2048, 512, 5}, {14, 2560, 640, 2},   // the fitted ones, from this many columns
        {8, 2560, 640, 9}, {14, 2048, 512, 9},   // the shared kernel's
    };
    int failures = 0;
    for (const Shape& c : shapes)
        for (int ncols = 1; ncols <= 8; ++ncols) {
            failures += k::shared_gate_up_fitted(c.type, c.n_in, c.n_out, ncols) != (ncols >= c.first);
            failures += !pair_case(k::shared_gate_up_pair, c.type, c.n_in, c.n_out, ncols, s);
            // Distinct tokens expose swaps of the first and last columns.
            if (ncols > 1) failures += !pair_case(k::shared_gate_up_pair, c.type, c.n_in, c.n_out, ncols, s, false);
        }
    k::native_mmvq_set_multi_exact(false);
    for (const Shape& c : shapes) failures += k::shared_gate_up_fitted(c.type, c.n_in, c.n_out, 8);
    k::native_mmvq_set_multi_exact(true);
    if (bench && (!bench_shared(s, 8, 2048, k::shared_gate_up_pair) || !bench_shared(s, 14, 2560, k::shared_gate_up_pair)))
        return 1;
    std::printf("shared_gate_up_parity: %s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
