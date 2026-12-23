#include "run.hpp"
#ifdef QWADA_SHARED_CUTLASS
#include "shared_cutlass.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/kernels/dequant_bf16.hpp"
#endif
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg,
                                              const core::WeightRef* wsu, const core::WeightRef* wsd) {
    // Reuse the router input before the shared FP16 products displace it.
    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
#ifdef QWADA_SHARED_CUTLASS
    if (shared_cutlass_rows(T) && core::exp_flag("shared_cutlass") == 1 &&
        wsg->native_data && wsu->native_data && wsg->ne0 == N && wsu->ne0 == N && wsg->ne1 == FF && wsu->ne1 == FF &&
        m.gemm.scratch_elems() >= 2 * FF * N) {
        auto* pair = m.gemm.scratch();
        qwada::kernels::dequant_f16(wsg->native_type, wsg->native_data, 0, FF, N, pair, m.cs);
        qwada::kernels::dequant_f16(wsu->native_type, wsu->native_data, 0, FF, N, pair + FF * N, m.cs);
        if (!shared_cutlass(m.mixed_h, pair, m.sh_h, (int) T, m.cs)) {
            err = "prefill: shared expert CUTLASS launch failed";
            return false;
        }
    } else
#endif
    {
        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    }
    return native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err);
}

}  // namespace qwada::prefill
