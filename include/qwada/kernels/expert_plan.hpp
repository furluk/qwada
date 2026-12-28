// include/qwada/kernels/expert_plan.hpp - a decode window's routed (row, slot) pairs grouped by expert.
#pragma once

#include <cstdint>

namespace qwada::kernels {

constexpr int kPlanMaxPairs = 1024;   ///< the (row, slot) pairs one moe_plan call takes at most

/// The grouped expert kernels' plan from the router's choices: group g is an expert on the card (its blob at blobs[e], a
/// device address into ptr[g]; 0 when it is not on the card) and its entries are the (row, slot) pairs that chose it, in
/// row order; an entry writes row r * k + slot of the output. A pair whose expert is not on the card is left out (the
/// caller supplies its row). `parts` 2: a second table follows, blobs [2][n_expert], whose address for the group's expert
/// goes into ptr[rows k + g] and may be 0. ptr [parts][rows k], start [rows k + 2], n_groups [1], dst and tok [rows k].
/// rows * k <= kPlanMaxPairs, n_expert <= 512.
void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, int parts = 1);

}  // namespace qwada::kernels
