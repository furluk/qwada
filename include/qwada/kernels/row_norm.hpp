// include/qwada/kernels/row_norm.hpp - norms of fp32 rows of up to 8192 values (a multiple of 4), a block a row: a row's
// result does not depend on the rows beside it.
#pragma once

namespace qwada::kernels {

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i].
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i], the variance that of the centred row.
void layernorm_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                    void* stream);

}  // namespace qwada::kernels
