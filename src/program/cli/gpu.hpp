#pragma once

#include <optional>
#include <vector>
#include "qwada/program/gpu_select.hpp"

namespace qwada::program { struct CommonOptions; }

namespace qwada::program::cli {

// An exit code for --gpu-plan or a failed choice; otherwise selected cards and roles are applied.
std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, int max_expert_tiers);

}  // namespace qwada::program::cli
