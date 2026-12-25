#pragma once

#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/core/draft_cum.hpp"
#include "qwada/models/qwen4exp/decode/kv_arena.hpp"
#include "qwada/core/direct_upload.hpp"
#include "qwada/core/load_progress.hpp"
#include "qwada/core/on_device.hpp"

#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/platform/file.hpp"
#include "qwada/platform/memory.hpp"
#include "qwada/kernels/bf16_gemv.hpp"
#include "qwada/kernels/cpu/expert.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/models/qwen4exp/kernels/fused_gr.hpp"
#include "qwada/models/qwen4exp/kernels/gr.hpp"
#include "qwada/models/qwen4exp/kernels/hc_fused.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q4.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q8.hpp"
#include "qwada/models/qwen4exp/kernels/native_moe.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/models/qwen4exp/kernels/native_qsa.hpp"
#include "qwada/models/qwen4exp/kernels/native_rope.hpp"
#include "qwada/models/qwen4exp/kernels/native_router.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "qwada/models/qwen4exp/kernels/q5k_head.hpp"
#include "qwada/models/qwen4exp/kernels/q6k_head.hpp"
#include "qwada/models/qwen4exp/kernels/q80_proxy.hpp"
#include "qwada/kernels/quantize_act.hpp"
#include "qwada/models/qwen4exp/kernels/rope.hpp"
#include "qwada/models/qwen4exp/kernels/router_top10.hpp"
#include "qwada/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/shared_expert.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include "qwada/models/qwen4exp/kernels/dense_tc.hpp"
#include "qwada/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "qwada/platform/compiler.hpp"
#include "qwada/log.hpp"


namespace qwada::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

double ms_since(Clock::time_point t);
qwada::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);
/// Ends the capture on `cs` and makes `exec` of it; `ok` false discards it.
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err);
/// The per-layer rows the window needs if it takes `tok` after `prev`, which then ends with `tok`.
void prefetch_ple_rows(SessionState& ss, int32_t* prev, int32_t tok);

}
