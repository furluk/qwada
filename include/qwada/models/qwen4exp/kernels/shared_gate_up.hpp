// include/qwada/models/qwen4exp/kernels/shared_gate_up.hpp - the shared expert's gate and up projections in one launch.
#pragma once

namespace qwada::kernels {

/// Whether the shared expert's own paired kernel takes this shape, and so beats two independent streams.
bool shared_gate_up_fitted(int type, int n_in, int n_out, int ncols) noexcept;

/// native_mmvq_pair with a kernel fitted to the shared expert's shapes; other shapes take the shared kernel. The same
/// bits either way. Returns false without launching when neither can take the pair.
bool shared_gate_up_pair(int type, const void* gate, const void* up, const void* x_q8_1, float* y_gate, float* y_up,
                         int n_in, int n_out, int ncols, void* stream);

}  // namespace qwada::kernels
