#include "gpu.hpp"

#include "qwada/core/device.hpp"
#include "qwada/log.hpp"
#include "qwada/platform/gpu.hpp"
#include "qwada/program/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cuda_runtime.h>

namespace qwada::program::cli {

int release_gpu_subcommand() {
    const std::vector<std::string> notes = qwada::platform::cuda_recover();
    for (const std::string& s : notes) std::printf("%s\n", s.c_str());
    if (notes.empty())
        std::printf("no engine has a GPU hidden. A card that CUDA programs still do not see is switched off in the NVIDIA "
                    "Control Panel, Manage 3D settings, CUDA - GPUs\n");
    return 0;
}

std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, int max_expert_tiers) {
    namespace bp = qwada::program;
    bp::GpuSpec spec;
    std::string gerr;
    if (!bp::parse_gpu_spec(o.gpu, spec, gerr)) {
        if (o.gpu_plan) {
            bp::GpuChoice bad;
            bad.error = gerr;
            std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
        } else {
            qwada::log::error("qwada", "%s", gerr.c_str());
        }
        return 2;
    }
    bool known = false;
    const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
    const bp::GpuChoice choice = bp::choose_gpus(spec, visible, known);
    if (o.gpu_plan) {
        std::printf("%s\n", bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context, o.model_name).c_str());
        return choice.error.empty() ? 0 : 2;
    }
    if (!choice.error.empty()) { qwada::log::error("qwada", "%s", choice.error.c_str()); return 2; }
    for (const std::string& s : choice.notes) qwada::log::info("qwada", "%s", s.c_str());
    if (!choice.warning.empty()) qwada::log::warn("qwada", "%s", choice.warning.c_str());
    bp::apply_gpus(visible, choice.cards);
    // before CUDA starts: a card an ended run hid from CUDA programs (--exclusive-cuda) would be hidden from this one
    for (const std::string& s : qwada::platform::cuda_recover()) qwada::log::info("qwada", "%s", s.c_str());
    int seen = 0;
    if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < (int) choice.cards.size()) {
        qwada::log::error("qwada", "gpu %s: CUDA sees %d of the %zu GPUs chosen", o.gpu.empty() ? "0" : o.gpu.c_str(),
                           seen, choice.cards.size());
        return 2;
    }
    // CUDA has started, so this process keeps its cards; programs that start CUDA from now on do not see them
    if (o.exclusive_cuda)
        for (int d = 0; d < (int) choice.cards.size(); ++d) {
            std::string bus, note, err = "the card has no PCI bus id";
            if (!qwada::core::device_pci_bus_id(d, bus) || !qwada::platform::cuda_claim(bus, note, err)) {
                qwada::log::error("qwada", "--exclusive-cuda: %s", err.c_str());
                return 2;
            }
            if (note.empty()) note = bus + " hidden from CUDA programs started from now on (--exclusive-cuda)";
            qwada::log::info("qwada", "%s", note.c_str());
        }
    bp::RoleInputs ri;
    for (int i : choice.cards) ri.cards.push_back((size_t) i < visible.size() ? visible[(size_t) i] : bp::GpuCard{});
    ri.max_expert_tiers = max_expert_tiers;   // the device-planned tail's peer windows
    const std::vector<bp::GpuRole> roles = bp::choose_roles(ri);
    std::string line;
    for (size_t d = 0; d < roles.size(); ++d) {
        const bp::GpuCard& c = ri.cards[d];
        line += std::string(d ? ", " : "") + (c.name.empty() ? "GPU" : c.name) +
                (c.smi >= 0 ? " (nvidia-smi " + std::to_string(c.smi) + ")" : "") + " " + bp::gpu_role_name(roles[d]);
        if (roles[d] == bp::GpuRole::ExpertTier) {
            o.peer_devices.push_back((int) d);
            o.peer_gbps.push_back(c.mem_gbps);
        }
    }
    qwada::log::info("qwada", "gpus: %s", line.c_str());
    if (std::count(roles.begin(), roles.end(), bp::GpuRole::Idle) > 0)
        qwada::log::warn("qwada", "%s",
                          ("expert tiers max " + std::to_string(ri.max_expert_tiers) + "; later cards idle").c_str());
    if (!o.peer_devices.empty()) o.peer_device = o.peer_devices[0];
    chosen_cards = ri.cards;
    return std::nullopt;
}

}  // namespace qwada::program::cli
