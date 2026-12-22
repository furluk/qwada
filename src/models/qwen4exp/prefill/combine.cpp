#include "experts.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/peer_experts.hpp"
#include <chrono>
#include <thread>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        if (models::qwen4exp::shape_is_flash()) {
            // Avoid a long wake-up delay on short waits. Block normally if the batch runs longer.
            const auto deadline = Clock::now() + std::chrono::milliseconds(25);
            while (cpu_fut.wait_for(std::chrono::seconds(0)) == std::future_status::timeout && Clock::now() < deadline)
                std::this_thread::yield();
        }
        if (!cpu_fut.get()) { err = "prefill: CPU activation transfer failed"; return false; }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    return true;
}

}  // namespace qwada::prefill
