// The disk tier of the conversation cache (conversation_store.hpp): a parked image written, matched by its live tokens
// and checkpoints, read back cut at the match (from the write queue and from the files, in a fresh store as after a
// restart; inside a K/V block, on a block's edge and in the tail), refused when a payload byte of a shared block changed
// or the identity differs, written again a turn on with only its new state, stored as of its last checkpoint when its
// live end is a reply past it, the directory kept to its budget, and only a chat's root and last three turn-end states
// written (a cut at a state not written goes back to the nearest one before it, refcounts of a shared root kept).
#include "qwada/core/conversation_store.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/platform/file.hpp"
#include "qwada/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace qwada::core;

namespace {
int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);    \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

std::mt19937_64 rng(7);

// The writer may briefly hold the index lock even when its queue is empty.
ConversationStore::Inventory inventory_of(const ConversationStore& store) {
    ConversationStore::Inventory result;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        if (store.try_inventory(result)) return result;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    CHECK(false);
    return {};
}

void fill(CheckpointBytes& b, size_t n) {
    b.resize(n);
    for (size_t i = 0; i < n; ++i) b.edit()[i] = (uint8_t) rng();
}
void fill(ConversationBuffer& b, size_t n) {
    b.resize(n);
    b.visit(0, n, [](uint8_t* p, size_t c, size_t) { for (size_t i = 0; i < c; ++i) p[i] = (uint8_t) rng(); return true; });
}
ConversationCheckpoint state(const std::vector<int32_t>& ids, size_t len) {
    ConversationCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
    fill(c.state_a, (3u << 20) + 123);
    fill(c.state_b, 1024);
    fill(c.state_c, 12 * 3 * 512);
    fill(c.state_d, 12 * 512);
    fill(c.state_e, 12 * 4);
    return c;
}

constexpr int64_t kPage = 64, kHeads = 2, kDim = 128, kIdx = 128;

ConversationKv kv_layer(int64_t tokens, bool index) {
    ConversationKv k;
    k.format = 1;
    k.cells = (tokens + kPage - 1) / kPage * kPage;
    k.heads = kHeads;
    k.head_dim = kDim;
    k.page_size = kPage;
    k.idx_dim = kIdx;
    k.pooled_rows = index ? tokens / qwada::kernels::qsa_real_shapes().idx_block + 1 : 0;
    fill(k.k, (size_t) (k.cells * kHeads * kDim));
    fill(k.v, (size_t) (k.cells * kHeads * kDim));
    fill(k.k_scale, (size_t) (k.cells * kHeads * 4));
    fill(k.v_scale, (size_t) (k.cells * kHeads * 4));
    if (index) fill(k.pooled, (size_t) (k.pooled_rows * kIdx * 4));
    return k;
}

SavedConversation image(const std::vector<int32_t>& ids, const std::vector<size_t>& checks) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = (int64_t) i + 1;
    s.layer_lo = 0;
    s.layer_hi = 48;
    s.live = state(ids, ids.size());
    for (size_t c : checks) s.checkpoints.push_back(state(ids, c));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), true));
    s.kv.push_back(kv_layer((int64_t) ids.size(), false));   // the draft layer: no indexer
    return s;
}

bool prefix_of(const ConversationBuffer& part, const ConversationBuffer& whole) {
    if (part.size() > whole.size()) return false;
    std::vector<uint8_t> a(part.size()), b(part.size());
    return part.read(a.data(), 0, a.size()) && whole.read(b.data(), 0, b.size()) && a == b;
}

uint64_t dir_bytes(const std::string& dir, size_t* count = nullptr) {
    std::vector<qwada::platform::DirFile> files;
    uint64_t n = 0;
    if (qwada::platform::list_files(dir, files))
        for (const auto& f : files) n += f.bytes;
    if (count) *count = files.size();
    return n;
}

bool same_state(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.state_a == b.state_a && a.state_b == b.state_b && a.state_c == b.state_c && a.state_d == b.state_d && a.state_e == b.state_e &&
           a.draft == b.draft;
}

// the checks every cut image passes: live = the state at `at`, K/V the prefix up to it
void check_cut(const SavedConversation& got, const SavedConversation& src, int64_t at, const ConversationCheckpoint& want) {
    CHECK((int64_t) got.live.ids.size() == at);
    CHECK(std::equal(got.live.ids.begin(), got.live.ids.end(), src.live.ids.begin()));
    CHECK(same_state(got.live, want));
    CHECK(got.geometry == src.geometry && got.layer_lo == src.layer_lo && got.layer_hi == src.layer_hi);
    CHECK(got.kv.size() == src.kv.size());
    for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
        const ConversationKv& k = got.kv[i];
        CHECK(k.cells == (at + kPage - 1) / kPage * kPage);
        CHECK(k.k.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.k, src.kv[i].k));
        CHECK(k.v.size() == (size_t) (k.cells * kHeads * kDim) && prefix_of(k.v, src.kv[i].v));
        CHECK(prefix_of(k.k_scale, src.kv[i].k_scale) && prefix_of(k.v_scale, src.kv[i].v_scale));
        const int64_t rows = src.kv[i].pooled_rows > 0 ? at / qwada::kernels::qsa_real_shapes().idx_block + 1 : 0;
        CHECK(k.pooled_rows == rows && k.pooled.size() == (size_t) (rows * kIdx * 4) && prefix_of(k.pooled, src.kv[i].pooled));
    }
    // the chain: the root, then the state at the match once more when it is a checkpoint
    CHECK(!got.checkpoints.empty() && got.checkpoints.front().ids.size() == src.checkpoints.front().ids.size() &&
          same_state(got.checkpoints.front(), src.checkpoints.front()));
    if (at == (int64_t) src.live.ids.size()) {
        CHECK(got.checkpoints.size() == 1);
    } else {
        CHECK(got.checkpoints.size() == 2 && (int64_t) got.checkpoints[1].ids.size() == at &&
              same_state(got.checkpoints[1], want));
    }
}

using Src = ConversationCheckpoint::Source;

// a chat of `ids` with a checkpoint of the given source at each length
SavedConversation chat(const std::vector<int32_t>& ids, const std::vector<std::pair<size_t, Src>>& checks) {
    SavedConversation s = image(ids, {});
    for (const auto& c : checks) {
        s.checkpoints.push_back(state(ids, c.first));
        s.checkpoints.back().source = c.second;
    }
    return s;
}

void copy_state_bytes(ConversationCheckpoint& to, const ConversationCheckpoint& from) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
}

// state files in `dir` ("<identity>-s<key>.bcs")
size_t state_files(const std::string& dir) {
    std::vector<qwada::platform::DirFile> files;
    size_t n = 0;
    if (qwada::platform::list_files(dir, files))
        for (const auto& f : files) n += f.name.size() > 18 && f.name[17] == 's';
    return n;
}

void remove_dir(const std::string& dir) {
    std::vector<qwada::platform::DirFile> left;
    if (qwada::platform::list_files(dir, left))
        for (const auto& f : left) qwada::platform::remove_file(dir + "/" + f.name);
    qwada::platform::remove_file(dir);
}
}  // namespace

// A model with compressed caches: its layers hold rows of `page_size` cells, no scales or pooled rows, and only one
// part of running state.
void compressed_rows(const std::string& dir) {
    constexpr uint64_t kLatentRow = 1024, kKeyRow = 256;
    std::vector<int32_t> ids(9000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 5);
    const auto running = [&](size_t len) {
        ConversationCheckpoint c;
        c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) len);
        fill(c.state_a, 1u << 20);
        return c;
    };
    SavedConversation src;
    src.live = running(ids.size());
    src.checkpoints.push_back(running(4097));
    src.checkpoints.back().source = ConversationCheckpoint::kRoot;
    src.checkpoints.push_back(running(5000));
    for (int ratio : {1, 2, 2, 1}) {
        ConversationKv k;
        const int64_t rows = (int64_t) ids.size() / ratio + 1;
        k.page_size = ratio;
        k.cells = rows * ratio;
        fill(k.k, (size_t) rows * kLatentRow);
        fill(k.v, (size_t) rows * kKeyRow);
        src.kv.push_back(std::move(k));
    }
    const auto check_at = [&](const SavedConversation& got, int64_t at, const ConversationCheckpoint& c) {
        CHECK((int64_t) got.live.ids.size() == at);
        CHECK(got.live.state_a == c.state_a);
        CHECK(got.kv.size() == src.kv.size());
        for (size_t i = 0; i < got.kv.size() && i < src.kv.size(); ++i) {
            const int64_t r = src.kv[i].page_size, rows = (at + r - 1) / r;
            CHECK(got.kv[i].page_size == r);
            CHECK(got.kv[i].cells == rows * r);
            CHECK(got.kv[i].k.size() == (size_t) rows * kLatentRow);
            CHECK(got.kv[i].v.size() == (size_t) rows * kKeyRow);
            CHECK(prefix_of(got.kv[i].k, src.kv[i].k));
            CHECK(prefix_of(got.kv[i].v, src.kv[i].v));
        }
    };
    std::string err;
    {
        ConversationStore st;
        st.set_row_cells(1);
        CHECK(st.open(dir, 77, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        st.flush();
        CHECK(st.stats().written == 1);
        const auto inventory = inventory_of(st);
        // The stored end is the deepest checkpoint, excluding the short reply.
        CHECK(inventory.count == 1 && inventory.tokens == src.checkpoints.back().ids.size() && inventory.queued == 0);
        CHECK(inventory.bytes == st.stats().bytes && inventory.budget_used >= inventory.bytes);
    }
    {
        ConversationStore other;
        std::string why;
        CHECK(other.open(dir, 78, 1ull << 30, why));
        const auto inventory = inventory_of(other);
        CHECK(!inventory.count && !inventory.tokens && !inventory.bytes && inventory.budget_used > 0);
    }
    ConversationStore st;   // a restart: only the files
    st.set_row_cells(1);
    CHECK(st.open(dir, 77, 1ull << 30, err));
    std::vector<int32_t> p(ids.begin(), ids.begin() + 4200);
    p.push_back(-5);
    auto m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 4097);
    SavedConversation got;
    CHECK(st.load(m, got, err));   // odd: the last row of a ratio 2 layer is only half under the match
    check_at(got, 4097, src.checkpoints[0]);
    p.assign(ids.begin(), ids.begin() + 7000);
    p.push_back(-5);
    m = st.best(p.data(), p.size(), {}, true);
    CHECK(m.tokens == 5000);
    SavedConversation got2;
    CHECK(st.load(m, got2, err));
    check_at(got2, 5000, src.checkpoints[1]);
}

int main() {
    const std::string dir = qwada::platform::temp_dir() + "/qwada-store-test-" +
                            std::to_string((long long) qwada::platform::process_id());
    std::vector<int32_t> ids(10000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 7 + 3);
    const SavedConversation src = [&] {   // its live end far past the last checkpoint
        SavedConversation c = image(ids, {2048, 4096, 5000});
        c.checkpoints[0].source = ConversationCheckpoint::kRoot;
        return c;
    }();
    const uint64_t id = 42;
    {
        const auto folder = dir + "-stream";
        auto shape = src;
        ConversationKvStream stream;
        stream.copy = [](void* to, const void* from, size_t n) { std::memcpy(to, from, n); return true; };
        stream.layers.resize(shape.kv.size());
        std::vector<std::vector<uint8_t>> buffers;
        for (size_t i = 0; i < shape.kv.size(); ++i) {
            auto& k = shape.kv[i];
            size_t j = 0;
            for (auto* b : {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}) {
                auto& v = buffers.emplace_back(b->size());
                CHECK(b->read(v.data(), 0, v.size()));
                stream.layers[i][j++] = {v.data(), v.size()};
                *b = {};
            }
        }
        const auto expected = buffers;
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            CHECK(st.put(std::move(shape), 20ull << 20, &stream));
            CHECK(st.stats().written == 1 && st.queued_bytes() == 0);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            auto p = ids;
            p.push_back(0);
            auto m = st.best(p.data(), p.size(), {}, true);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            check_cut(got, src, 10000, src.live);
            for (auto& v : buffers) std::fill(v.begin(), v.end(), 0);
            SavedConversation direct;
            --stream.layers.back()[0].bytes;
            CHECK(!st.load(m, direct, err, &stream) && direct.kv.empty());
            CHECK(std::all_of(buffers[0].begin(), buffers[0].end(), [](uint8_t x) { return !x; }));
            ++stream.layers.back()[0].bytes;
            auto bad = stream;
            bad.copy = [](void*, const void*, size_t) { return false; };
            CHECK(!st.load(m, direct, err, &bad) && direct.kv.empty());
            CHECK(st.load(m, direct, err, &stream));
            CHECK(buffers == expected && same_state(direct.live, src.live));
            CHECK(direct.kv.size() == src.kv.size() && direct.kv[0].k.empty());

            // Grow a restored conversation across the next block boundary.
            auto history = direct.disk_prefix;
            CHECK(history.tokens == 10000 && history.generation != 0);
            auto next_ids = ids;
            next_ids.resize(15000, 42);
            auto next = image(next_ids, {2048, 5000});
            next.checkpoints.front() = src.checkpoints.front();
            next.checkpoints.back() = src.checkpoints.back();
            for (size_t i = 0; i < next.kv.size(); ++i) {
                auto& k = next.kv[i];
                size_t j = 0;
                for (auto* b : {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}) {
                    auto& v = buffers[5 * i + j];
                    v.resize(b->size(), 17);
                    stream.layers[i][j++] = {v.data(), v.size()};
                    *b = {};
                }
            }
            // A failed transfer must not retire the preceding generation.
            const auto first = history;
            CHECK(!st.put(SavedConversation(next), 20ull << 20, &bad, &history));
            CHECK(history.generation == first.generation && st.stats().files == 1);
            CHECK(st.load(st.best(p.data(), p.size(), {}, true), got, err));
            check_cut(got, src, 10000, src.live);
            auto before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &history));
            CHECK(history.tokens == 15000 && history.generation != first.generation);
            CHECK(st.stats().reused_blocks - before.reused_blocks == 2);
            size_t full = 0;
            for (const auto& v : buffers) full += v.size();
            const size_t block_bytes = 4096 * (3 * 2 * (kHeads * kDim + kHeads * 4) + 2 * kIdx);
            CHECK(st.stats().streamed_kv_bytes - before.streamed_kv_bytes == full - 2 * block_bytes);
            auto check_bytes = [&] {
                auto query = next.live.ids;
                query.push_back(-1);
                auto hit = st.best(query.data(), query.size(), {}, true);
                CHECK(hit.tokens == 15000 && st.load(hit, got, err));
                CHECK(same_state(got.live, next.live));
                size_t j = 0;
                for (const auto& k : got.kv)
                    for (const auto* b : {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}) {
                        std::vector<uint8_t> v(b->size());
                        CHECK(b->read(v.data(), 0, v.size()));
                        CHECK(v == buffers[j++]);
                    }
            };
            check_bytes();
            // A pause is private. Repeated interruptions retain completed blocks,
            // while the previous generation stays readable until commit.
            ConversationStore::IdleCapture idle;
            idle.requested = [] { return true; };
            ConversationDiskPrefix pending;
            auto pending_image = next;
            pending_image.live.ids.back() ^= 1;
            auto probe = pending_image.live.ids;
            probe.push_back(-1);
            for (int i = 0; i < 2; ++i) {
                before = st.stats();
                CHECK(!st.put(SavedConversation(pending_image), 20ull << 20, &stream, &pending, &idle));
                CHECK(pending.paused && idle.paused && st.queued_bytes() == 0);
                CHECK(st.stats().reused_blocks - before.reused_blocks == (uint64_t) i);
                CHECK(st.stats().streamed_kv_bytes - before.streamed_kv_bytes == block_bytes);
                CHECK(st.stats().files == 1 && st.stats().dropped == before.dropped);
                CHECK(!st.holds(pending_image.live.ids, {}, true));
                CHECK(st.best(probe.data(), probe.size(), {}, true).tokens < 15000);
                check_bytes();
            }
            // A same-session continuation can publish the new tail with no
            // borrowed pointers left in the writer after the interruption.
            before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &pending));
            CHECK(!pending.paused && st.stats().reused_blocks - before.reused_blocks == 2);
            CHECK(st.stats().streamed_kv_bytes - before.streamed_kv_bytes == full - 2 * block_bytes);
            history = pending;
            check_bytes();

            // A rewind and regeneration of identical IDs can change their K/V.
            const auto previous = history;
            history.limit(5000);
            history.limit(15000);
            CHECK(!st.put(SavedConversation(next), 20ull << 20, &bad, &history));
            CHECK(st.stats().files == 1 && history.tokens == 5000);
            check_bytes();
            buffers.front()[6000 * kHeads * kDim] ^= 1;
            before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &history));
            CHECK(st.stats().reused_blocks - before.reused_blocks == 1);
            check_bytes();
            // A stale generation cannot borrow from a same-name replacement.
            auto stale = previous;
            before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &stale));
            CHECK(st.stats().reused_blocks == before.reused_blocks);
            check_bytes();
            history = stale;
            // Even an overlong claim cannot reuse a different token prefix.
            next.live.ids[5500] ^= 1;
            buffers.front()[5500 * kHeads * kDim] ^= 1;
            before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &history));
            CHECK(st.stats().reused_blocks == before.reused_blocks);
            check_bytes();
            // At an exact boundary the last block can still contain a mutable draft cell.
            history.limit(8192);
            buffers[10][8191 * kHeads * kDim] ^= 1;
            before = st.stats();
            CHECK(st.put(SavedConversation(next), 20ull << 20, &stream, &history));
            CHECK(st.stats().reused_blocks - before.reused_blocks == 1);
            check_bytes();
        }
        remove_dir(folder);
    }
    {
        const auto folder = dir + "-draft-pages";
        std::string err;
        auto chat = image(ids, {4096, 9500});
        chat.checkpoints.front().source = ConversationCheckpoint::kRoot;
        auto first = std::make_shared<ConversationDraftPage>();
        auto second = std::make_shared<ConversationDraftPage>();
        first->data.fill(0x53);
        second->data.fill(0xa7);
        const auto bare = chat.bytes();
        chat.live.draft_pages = {first, second};
        chat.checkpoints[0].draft_pages = {first};
        chat.checkpoints[1].draft_pages = {first, second};
        CHECK(chat.bytes() >= bare + 2 * sizeof(ConversationDraftPage));
        CHECK(chat.bytes() < bare + 2 * sizeof(ConversationDraftPage) + 1024);
        auto query = ids;
        query.push_back(42);
        auto verify = [&](ConversationStore& st) {
            SavedConversation got;
            auto match = st.best(query.data(), query.size(), {}, true);
            CHECK(st.load_bytes(match, false) >= 2 * sizeof(ConversationDraftPage));
            CHECK(st.load(match, got, err));
            CHECK(got.live.draft_pages.size() == 2 && got.checkpoints.size() == 2);
            if (got.live.draft_pages.size() == 2 && got.checkpoints.size() == 2) {
                CHECK(got.live.draft_pages[0]->data == first->data);
                CHECK(got.live.draft_pages[1]->data == second->data);
                CHECK(got.checkpoints.front().draft_pages == std::vector<DraftPagePtr>{got.live.draft_pages[0]});
                CHECK(got.checkpoints.back().draft_pages == got.live.draft_pages);
            }
            CHECK(st.load(st.best(query.data(), 4097, {}, true), got, err));
            CHECK(got.live.draft_pages.size() == 1 && got.live.draft_pages[0]->data == first->data);
        };
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            CHECK(st.put(SavedConversation(chat), 1ull << 30));
            verify(st);
            st.flush();
            verify(st);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            verify(st);
            // Change only the tail. The two full pages stay on disk.
            fill(chat.checkpoints.back().draft, 129);
            CHECK(st.put(SavedConversation(chat), 1ull << 30));
            st.flush();
            CHECK(st.stats().written_bytes < sizeof(ConversationDraftPage));
            verify(st);
        }
        remove_dir(folder);
    }
    {
        const auto folder = dir + "-idle";
        std::string err;
        ConversationDiskPrefix proof;
        auto full = image(ids, {2048, 4096, 9500});
        fill(full.live.draft, 127);
        fill(full.checkpoints.back().draft, (1u << 20) + 91);
        full.checkpoints[0].source = ConversationCheckpoint::kRoot;
        full.checkpoints[1].source = ConversationCheckpoint::kPeriodic;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            ConversationStore::IdleCapture idle;
            idle.requested = [] { return true; };
            CHECK(!st.put(SavedConversation(full), 1ull << 30, nullptr, &proof, &idle));
            CHECK(idle.paused && proof.paused && st.stats().files == 0);
            CHECK(idle.retained.kv.size() == full.kv.size());
            auto live = std::move(idle.retained);
            CHECK(live.checkpoints.size() == full.checkpoints.size() && same_state(live.live, full.live));
            CHECK(live.kv.front().k.size() == full.kv.front().k.size());
            // A model swap drains even with input queued. No new read of the first block.
            idle.requested = [] { return false; };
            CHECK(st.put(std::move(live), 1ull << 30, nullptr, &proof, &idle));
            CHECK(!idle.paused && !proof.paused && st.stats().reused_blocks == 1);
            CHECK(idle.retained.kv.size() == full.kv.size());
            CHECK(idle.retained.live.ids == full.live.ids && same_state(idle.retained.live, full.live));
            CHECK(idle.retained.checkpoints.size() == full.checkpoints.size());
            for (size_t i = 0; i < full.checkpoints.size(); ++i) {
                CHECK(idle.retained.checkpoints[i].ids == full.checkpoints[i].ids);
                CHECK(same_state(idle.retained.checkpoints[i], full.checkpoints[i]));
            }
            st.flush();
        }
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(folder, id, 1ull << 30, err));
            auto query = ids;
            query.push_back(42);
            SavedConversation got;
            CHECK(st.load(st.best(query.data(), query.size(), {}, true), got, err));
            check_cut(got, full, 9500, full.checkpoints.back());
            CHECK(got.live.draft == full.checkpoints.back().draft);
            CHECK(got.checkpoints.back().draft == got.live.draft);
            CHECK(got.checkpoints.front().draft.empty());

            // With a long reply, the current window belongs to the live end,
            // not the preceding turn. Exercise queued and published reads.
            auto later = src;
            fill(later.live.draft, 257);
            fill(later.checkpoints.back().draft, 91);
            CHECK(st.put(SavedConversation(later), 1ull << 30));
            for (int pass = 0; pass < 2; ++pass) {
                if (pass) st.flush();
                CHECK(st.load(st.best(query.data(), query.size(), {}, true), got, err));
                check_cut(got, later, 10000, later.live);
                CHECK(got.live.draft == later.live.draft);
                CHECK(st.load(st.best(query.data(), 5001, {}, true), got, err));
                CHECK(got.live.draft == later.checkpoints.back().draft);
            }
        }
        remove_dir(folder);
    }
    {
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        SavedConversation copy = src;
        CHECK(st.put(std::move(copy), 1ull << 30));
        CHECK(st.holds(src.live.ids, src.live.imgs, src.cvec));
        // a prompt past the turn checkpoint but off the live tokens: the checkpoint
        std::vector<int32_t> p(ids.begin(), ids.begin() + 9500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 5000);
        SavedConversation got;
        CHECK(st.load(m, got, err));   // possibly still queued: out of RAM
        check_cut(got, src, 5000, src.checkpoints[2]);
        st.flush();
        CHECK(st.stats().written == 1);
        SavedConversation got2;
        CHECK(st.load(m, got2, err));   // from the files: a whole block and part of the next
        check_cut(got2, src, 5000, src.checkpoints[2]);
        // a cut on the first block's edge: its cells from one block, the pooled row past them from the next
        std::vector<int32_t> q(ids.begin(), ids.begin() + 4500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 4096);
        SavedConversation got3;
        CHECK(st.load(m2, got3, err));
        check_cut(got3, src, 4096, src.checkpoints[1]);
        // another control-vector state or another picture never matches
        CHECK(st.best(p.data(), p.size(), {}, false).tokens == 0);
        CHECK(st.best(p.data(), p.size(), {ConversationImageKey{4500, 9}}, true).tokens == 4096);
    }
    {
        // a fresh store on the same directory: the index comes from the file (as after a restart)
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 10000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        check_cut(got, src, 10000, src.live);
        // another identity sees nothing
        ConversationStore other;
        other.set_row_cells(4);
        CHECK(other.open(dir, id + 1, 1ull << 30, err));
        CHECK(other.best(p.data(), p.size(), {}, true).tokens == 0);
    }
    {
        // the same conversation a turn on, with the bytes it had: only its new state and its tail are written; its live
        // end a reply past the turn's checkpoint, it is stored as of that checkpoint
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> ids2 = ids;
        for (int i = 0; i < 300; ++i) ids2.push_back(91 + i);
        SavedConversation next = src;
        next.live = state(ids2, ids2.size());
        next.checkpoints.push_back(state(ids2, ids.size()));
        next.checkpoints.back().state_a = src.live.state_a;   // the turn's checkpoint: the state the conversation had
        next.checkpoints.back().state_b = src.live.state_b;
        next.checkpoints.back().state_c = src.live.state_c;
        next.checkpoints.back().state_d = src.live.state_d;
        next.checkpoints.back().state_e = src.live.state_e;
        next.live.ids = ids2;
        SavedConversation longer = image(ids2, {});
        for (size_t i = 0; i < next.kv.size(); ++i) {   // the old cells' bytes, then new ones
            ConversationKv k = longer.kv[i];
            const ConversationKv& old = src.kv[i];
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            const ConversationBuffer* from[5] = {&old.k, &old.v, &old.k_scale, &old.v_scale, &old.pooled};
            for (int b = 0; b < 5; ++b) {
                std::vector<uint8_t> tmp(from[b]->size());
                from[b]->read(tmp.data(), 0, tmp.size());
                to[b]->visit(0, tmp.size(), [&](uint8_t* q, size_t c, size_t at) { std::memcpy(q, tmp.data() + at, c); return true; });
            }
            next.kv[i] = std::move(k);
        }
        const uint64_t before = dir_bytes(dir);
        const SavedConversation keep = next;
        CHECK(st.put(std::move(next), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.written == 1);
        // the turn's checkpoint and its tail; no live state, no block and no old checkpoint again
        CHECK(s.written_bytes < (uint64_t) (keep.live.state_a.size() + 3 * (2u << 20)));
        CHECK(dir_bytes(dir) < before + s.written_bytes);   // the old conversation file is gone
        std::vector<int32_t> p = ids2;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        for (size_t i = 0; i < got.kv.size(); ++i) CHECK(prefix_of(got.kv[i].k, keep.kv[i].k) && prefix_of(got.kv[i].pooled, keep.kv[i].pooled));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
        // the chain keeps the checkpoint the state came from
        CHECK(got.checkpoints.size() == 2 && got.checkpoints.back().ids.size() == ids.size() &&
              same_state(got.checkpoints.back(), src.live));
        // the old turn's prefix still reads back from the shared files
        std::vector<int32_t> q(ids.begin(), ids.begin() + 9500);
        q.push_back(-5);
        auto m2 = st.best(q.data(), q.size(), {}, true);
        CHECK(m2.tokens == 5000);
        SavedConversation got2;
        CHECK(st.load(m2, got2, err));
        check_cut(got2, src, 5000, src.checkpoints[2]);
    }
    {
        // a fresh store again: the conversation stored as of its checkpoint reads back from the checkpoint's state file
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == (int64_t) ids.size());
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(got.live.ids.size() == ids.size() && same_state(got.live, src.live));
    }
    {
        // one changed payload byte of a shared block: the read fails, the conversation and the block go
        std::vector<qwada::platform::DirFile> files;
        CHECK(qwada::platform::list_files(dir, files));
        std::string block;
        uint64_t block_bytes = 0;
        for (const auto& f : files)
            if (f.name.size() > 18 && f.name[17] == 'b') { block = f.name; block_bytes = f.bytes; }
        CHECK(!block.empty());
        const std::string path = dir + "/" + block;
        std::FILE* f = block.empty() ? nullptr : qwada::platform::open_file_utf8(path, "r+b");
        CHECK(f != nullptr);
        if (f) {
            qwada::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            const int c = std::fgetc(f);
            qwada::platform::fseek64(f, (int64_t) block_bytes - 8192, SEEK_SET);
            std::fputc(c ^ 0x5a, f);
            std::fclose(f);
        }
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        CHECK(st.open(dir, id, 1ull << 30, err));
        CHECK(st.stats().files == 1);
        std::vector<int32_t> p = ids;
        p.push_back(1);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens > 0);
        SavedConversation got;
        CHECK(!st.load(m, got, err));
        CHECK(st.stats().files == 0);
        uint64_t sz = 0;
        CHECK(!qwada::platform::file_size(path, sz));
    }
    {
        // the budget: a second conversation pushes the least recently used one out
        ConversationStore st;
        st.set_row_cells(4);
        std::string err;
        SavedConversation a = src;
        const uint64_t one = a.bytes();
        CHECK(st.open(dir, id, one + one / 2, err));
        CHECK(st.put(std::move(a), 1ull << 30));
        st.flush();
        std::vector<int32_t> ids2(ids.size());
        for (size_t i = 0; i < ids2.size(); ++i) ids2[i] = (int32_t) (i * 5 + 1);
        SavedConversation b = image(ids2, {4096});
        CHECK(st.put(std::move(b), 1ull << 30));
        st.flush();
        const auto s = st.stats();
        CHECK(s.files == 1 && s.evicted == 1);
        std::vector<int32_t> p = ids2;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);
        // the same conversation a turn later supersedes it
        std::vector<int32_t> ids3 = ids2;
        for (int i = 0; i < 300; ++i) ids3.push_back(77);
        SavedConversation c = image(ids3, {4096, 10000});
        CHECK(st.put(std::move(c), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1);
        p = ids3;
        p.push_back(0);
        CHECK(st.best(p.data(), p.size(), {}, true).tokens == 10000);   // as of its checkpoint, 300 tokens back
    }
    {
        // only the root and the last three turn ends are written; strides and older turn ends are not
        const std::string d2 = dir + "-keep";
        std::vector<int32_t> a(12000);
        for (size_t i = 0; i < a.size(); ++i) a[i] = (int32_t) (i * 11 + 5);
        const Src T = ConversationCheckpoint::kTurnEnd, P = ConversationCheckpoint::kPeriodic, R = ConversationCheckpoint::kRoot;
        const SavedConversation sa = chat(a, {{1000, R}, {3000, P}, {4000, T}, {5000, P}, {6000, T}, {7000, T},
                                              {8000, T}, {9000, T}, {9500, P}});
        std::string err;
        {
            ConversationStore st;
            st.set_row_cells(4);
            CHECK(st.open(d2, id, 1ull << 30, err));
            SavedConversation copy = sa;
            CHECK(st.put(std::move(copy), 1ull << 30));
            st.flush();
            CHECK(st.stats().written == 1);
            CHECK(state_files(d2) == 4);   // root 1000, turn ends 7000, 8000, 9000
            // a cut at a state that was not written goes back to the nearest one before it
            std::vector<int32_t> p(a.begin(), a.begin() + 6500);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 1000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(got.live.ids.size() == 1000 && same_state(got.live, sa.checkpoints[0]));
            CHECK(got.kv.size() == sa.kv.size());
            for (size_t i = 0; i < got.kv.size(); ++i)
                CHECK(prefix_of(got.kv[i].k, sa.kv[i].k) && prefix_of(got.kv[i].pooled, sa.kv[i].pooled));
            // past a stride: the turn end before it, with the root beside
            p.assign(a.begin(), a.begin() + 9700);
            p.push_back(-5);
            m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 9000);
            SavedConversation g2;
            CHECK(st.load(m, g2, err));
            CHECK(same_state(g2.live, sa.checkpoints[7]));
            CHECK(g2.checkpoints.size() == 2 && g2.checkpoints[0].ids.size() == 1000 &&
                  g2.checkpoints[0].source == R && same_state(g2.checkpoints[0], sa.checkpoints[0]) &&
                  g2.checkpoints[1].source == T);
            // the live end is a reply past the last turn end: stored as of it
            p = a;
            p.push_back(-5);
            CHECK(st.best(p.data(), p.size(), {}, true).tokens == 9000);
        }
        {
            ConversationStore st;
            st.set_row_cells(4);   // after a restart the kinds come from the file
            CHECK(st.open(d2, id, 1ull << 30, err));
            std::vector<int32_t> p(a.begin(), a.begin() + 8200);
            p.push_back(-5);
            auto m = st.best(p.data(), p.size(), {}, true);
            CHECK(m.tokens == 8000);
            SavedConversation got;
            CHECK(st.load(m, got, err));
            CHECK(same_state(got.live, sa.checkpoints[6]) && got.checkpoints.size() == 2 &&
                  got.checkpoints[0].source == R && got.checkpoints[1].source == T);
        }
        remove_dir(d2);
        // two chats that share a root: its state file is shared, and stays while either chat is stored
        const std::string d3 = dir + "-share";
        std::vector<int32_t> b = a;
        for (size_t i = 1500; i < b.size(); ++i) b[i] = (int32_t) (i * 13 + 2);
        SavedConversation sb = chat(b, {{1000, R}, {7000, T}, {8000, T}, {9000, T}});
        copy_state_bytes(sb.checkpoints[0], sa.checkpoints[0]);
        {
            SavedConversation first = sa;
            ConversationStore probe;
            CHECK(probe.open(d3, id, 1ull << 30, err));
            CHECK(probe.put(std::move(first), 1ull << 30));
            probe.flush();
        }
        const uint64_t one = dir_bytes(d3);
        ConversationStore st;
        st.set_row_cells(4);
        CHECK(st.open(d3, id, one + one / 4, err));
        CHECK(st.stats().files == 1 && state_files(d3) == 4);
        CHECK(st.put(SavedConversation(sb), 1ull << 30));
        st.flush();
        CHECK(st.stats().files == 1 && st.stats().evicted == 1);   // the first chat went out of the budget
        CHECK(state_files(d3) == 4);   // its three turn ends are gone; the shared root stays with the second
        std::vector<int32_t> p(b.begin(), b.begin() + 7500);
        p.push_back(-5);
        auto m = st.best(p.data(), p.size(), {}, true);
        CHECK(m.tokens == 7000);
        SavedConversation got;
        CHECK(st.load(m, got, err));
        CHECK(same_state(got.live, sb.checkpoints[1]) && same_state(got.checkpoints[0], sa.checkpoints[0]));
        remove_dir(d3);
    }
    {
        const std::string dir2 = dir + "-rows";
        compressed_rows(dir2);
        std::vector<qwada::platform::DirFile> rows_left;
        if (qwada::platform::list_files(dir2, rows_left))
            for (const auto& f : rows_left) qwada::platform::remove_file(dir2 + "/" + f.name);
        qwada::platform::remove_file(dir2);
    }
    std::vector<qwada::platform::DirFile> left;
    if (qwada::platform::list_files(dir, left))
        for (const auto& f : left) qwada::platform::remove_file(dir + "/" + f.name);
    qwada::platform::remove_file(dir);
    if (failures) {
        std::fprintf(stderr, "conversation_store_test: %d failures\n", failures);
        return 1;
    }
    std::printf("conversation_store_test: ok\n");
    return 0;
}
