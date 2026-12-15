#pragma once
#include <cstdint>

namespace qwada::kernels {
// Pinned CUDA weighted-reduction contract for one token, k in [1, 15].
// The backend fuses k=2..15; k=1 is its ordinary multiply/contiguous/add path.
// parts: k contiguous F32 rows of n_embd; weights: k F32 values. The first
// product rounds to F32, following products accumulate with FMA in expert order,
// and optional shared is added once afterward. Shared is not router weighted.
// Requires a nonnull ordered stream and disjoint output. No allocation or sync.
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream);
/// n_tok rows (parts [n,k,N], weights [n,k], shared/output [n,N]) in one launch, each as the single call.
/// shared_gate [n], or null: each row's shared output times its gate first, a separate IEEE product as the shared
/// expert's own gate kernel makes it.
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const float* shared_gate = nullptr);
/// Eight picks per token. dst[0..*count) lists the resident and staged GPU rows in parts.
/// Read all other rows from mapped memory after the stream has waited for the host.
void native_moe_combine_host8(const float* parts, const float* mapped, const int32_t* dst, const int32_t* count,
                              const float* weights, const float* shared, float* output, int64_t n_embd, int n_tok,
                              void* stream, const float* shared_gate);
/// Wait for the host plan and its PCIe list, copy the plan, and build the device pointers for staging.
/// ptrs has slots entries separate from the incoming plan, which still holds the source addresses.
void native_moe_upload_plan(int32_t* plan, const int32_t* mapped, int words, const uint32_t* ready,
                            const uint32_t* staged, uint32_t ring, unsigned long long* ptrs, const uint8_t* base,
                            int64_t bytes, int slots, void* stream);
}
