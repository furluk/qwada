// One draft graph for the blocks of several conversations, and their context rows out of one window.
#include "dflash2_state.hpp"

#include "qwada/ggml/ggml.h"

#include <algorithm>

namespace qwada::core {
using namespace dflash2;

namespace {
constexpr int head_cols = 32;   // scored rows of one graph, at most
constexpr int tile_step = 256;  // the full-attention grid grows by this many tiles
// Graphs exist for these draft counts per block; a block with fewer ignores the rest.
int graph_count(int count) { return count <= 3 ? 3 : count <= 5 ? 5 : 7; }
}

void DFlash2::State::init_batch(int slots) {
    auto& b = batch;
    check(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
    init_work(b.work, slots, std::min(head_cols, slots * B), n_rows ? n_rows : vocab);
    // one projection may write every layer's rows
    b.window.kv = allocate<uint16_t>((size_t) taps * kernels::kBatchMaxT * 2 * (dmtp ? dmtp_kv : shape.kv_width()));
    b.window.hidden = allocate<uint16_t>(kernels::kBatchMaxT * shape.width);
    b.blocks = allocate<BlockContext>(slots);
    b.pos_dev = allocate<int64_t>(slots);
    b.block_ids = allocate<int32_t>(slots * B);
    b.host_blocks = allocate_host<BlockContext>(slots);
    b.host_pos = allocate_host<int64_t>(slots);
    b.host_ids = allocate_host<int32_t>(slots * B);
    b.host_drafts = allocate_host<int32_t>(slots * B);
    b.host_conf = allocate_host<float>(slots * B);
    if (!n_rows) return;
    b.maps = allocate<int32_t>((size_t) slots * n_rows);
    for (int i = 0; i < slots; ++i)
        check(cudaMemcpy(b.maps + (size_t) i * n_rows, main().draft_rows, n_rows * sizeof(int32_t), cudaMemcpyDeviceToDevice));
}

void DFlash2::State::append_slots(const SlotRows* kept, int n, int window_rows) {
    const auto s = batch.stream;
    const auto& out = batch.window;
    const int h = shape.width, keys = dmtp ? dmtp_kv : shape.kv_width();
    if (n > max_blocks || window_rows > kernels::kBatchMaxT) throw std::runtime_error("window too large");
    StoreRows at{};
    at.rows = window_rows;
    for (int i = 0; i < taps; ++i) at.norm[i] = layers[i].k_norm;
    for (int i = 0; i < n; ++i) {
        const auto& own = kept[i];
        auto& c = this->at(own.slot);
        if (own.rows == 0 || (dmtp && !extend_prefix(c, own.pos, own.rows))) continue;
        auto& ring = at.ring[i];
        std::copy(c.k.begin(), c.k.end(), ring.k);
        std::copy(c.v.begin(), c.v.end(), ring.v);
        ring.capacity = dmtp ? c.prefix->cap : W;
        for (int r = 0; r < own.rows; ++r) at.row[at.n++] = {own.row + r, i, own.pos + r};
        advance(c, own.pos, own.rows);
    }
    if (at.n == 0) return;

    const bool q4 = dmtp || q4_projections;
    const void* down = dmtp ? dmtp->fc : fc;
    project_rows(verify_features, down, out.hidden, window_rows, h, taps * h, q4, s);
    norm(out.hidden, hidden_norm, out.hidden, window_rows, s, dmtp != nullptr, h);
    const size_t offset = shape.q_width() * (q4 ? ggml_row_size(GGML_TYPE_Q4_K, h) : h * sizeof(uint16_t));
    if (!q4 && !flash_next) {
        ContextLayers all;
        for (int i = 0; i < taps; ++i)
            all.layer[i].projection = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(layers[i].qkv) + offset);
        project_layers(all, out.hidden, out.kv, window_rows, s);
        store_rows(at, out.kv, taps, false, false, s);
    } else {
        for (at.layer = 0; at.layer < taps; ++at.layer) {
            const auto* weight = dmtp ? dmtp->layers[at.layer].kv : static_cast<const uint8_t*>(layers[at.layer].qkv) + offset;
            project_rows(out.hidden, weight, out.kv, window_rows, 2 * keys, h, q4, s);
            store_rows(at, out.kv, 1, dmtp != nullptr, flash_next, s);
        }
    }
    check(cudaGetLastError());
}

void DFlash2::State::capture_batch(int blocks, int count, int tier) {
    auto& b = batch;
    auto& exec = b.graphs[{blocks, count, tier}];
    if (exec) return;
    const auto stream = b.stream;
    // Flash-Next and DMTP have non-causal draft attention, so all mask rows must participate.
    const int rows = flash_next || dmtp ? B : count + 1, prefix = dmtp ? 1 : 0;
    const Frame f{b.work, stream, blocks, rows, count, tier, b.block_ids, b.block_ids + prefix, rows, b.pos_dev, b.maps, n_rows,
                  nullptr, b.blocks, dmtp ? b.cells : W};
    auto record = [&] {
        check(cudaMemcpyAsync(b.blocks, b.host_blocks, blocks * sizeof(BlockContext), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(b.pos_dev, b.host_pos, blocks * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(b.block_ids, b.host_ids, (size_t) blocks * rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (n_rows) context_ids(b.blocks, b.maps, n_rows, n_base, blocks, stream);
        record_block_forward(f);
    };
    record();   // warm up the first launch before capture
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    record();
    const size_t drafts = (size_t) blocks * (count - prefix);
    check(cudaMemcpyAsync(b.host_drafts, b.work.selected, drafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(b.host_conf, b.work.selected_conf, drafts * sizeof(float), cudaMemcpyDeviceToHost, stream));
    end_capture(stream, exec);
}

void DFlash2::State::launch_batch(const SlotDraft* drafts, int n, cudaEvent_t heads_ready) {
    auto& b = batch;
    int count = 0, tier = 0, tiles = 0;
    for (int i = 0; i < n; ++i) {
        if (drafts[i].count < 1 || drafts[i].count >= B) throw std::runtime_error("draft count out of range");
        count = std::max(count, graph_count(drafts[i].count));
    }
    if (n > max_blocks || n * count > head_cols - B / 2) throw std::runtime_error("too many drafts for one graph");
    b.count = count;
    for (int i = 0; i < n; ++i) {
        const auto& d = drafts[i];
        auto& c = at(d.slot);
        note_drafted(c, d.anchor, d.drafts[0], b.stream);
        tier = std::max(tier, c.tier);
        set_ids(b.host_ids + i * (flash_next || dmtp ? B : count + 1), d.anchor, d.drafts[0]);
        b.host_pos[i] = d.pos;
        auto& own = b.host_blocks[i];
        std::copy(c.k.begin(), c.k.end(), own.k);
        std::copy(c.v.begin(), c.v.end(), own.v);
        own.partial = c.attn_partial;
        own.draft_rows = c.draft_rows;
        own.tiles = dmtp ? attention_tiles(c.prefix->cap) : 0;
        own.first_head = d.mtp_head;
        tiles = std::max(tiles, own.tiles);
    }
    if (dmtp) {
        if (tiles > attention_tiles(b.cells)) {
            for (auto& [key, graph] : b.graphs) cudaGraphExecDestroy(graph);
            b.graphs.clear();
            b.cells = (tiles + tile_step - 1) / tile_step * tile_step * attention_tile_cells - B;
        }
        check(cudaStreamWaitEvent(b.stream, heads_ready, 0));
    }
    capture_batch(n, count, tier);
    check(cudaGraphLaunch(b.graphs[{n, count, tier}], b.stream));
}

bool DFlash2::commit_slots(const SlotRows* kept, int n, int window_rows, std::string& err) {
    try {
        state_->append_slots(kept, n, window_rows);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 slot context: ") + e.what();
        return false;
    }
}

bool DFlash2::launch_slots(const SlotDraft* drafts, int n, std::string& err, void* heads_ready) {
    if (n == 0) return true;
    try {
        state_->launch_batch(drafts, n, (cudaEvent_t) heads_ready);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 slot drafts: ") + e.what();
        return false;
    }
}

bool DFlash2::collect_slots(const SlotDraft* drafts, int n, std::string& err) {
    const auto& b = state_->batch;
    if (const cudaError_t e = cudaStreamSynchronize(b.stream); e != cudaSuccess) {
        err = std::string("DFlash2 slot drafts: ") + cudaGetErrorString(e);
        return false;
    }
    const int prefix = state_->dmtp ? 1 : 0, stride = b.count - prefix;
    for (int i = 0; i < n; ++i) {
        const auto& d = drafts[i];
        std::copy_n(b.host_drafts + i * stride, d.count - prefix, d.drafts + prefix);
        std::copy_n(b.host_conf + i * stride, d.count - prefix, d.conf + prefix);
    }
    return true;
}
}  // namespace qwada::core
