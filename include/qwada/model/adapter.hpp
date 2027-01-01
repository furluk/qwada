// include/qwada/model/adapter.hpp - the seam between the shared engine and one model.
//
// Shared code (core, kernels, tiers, cache, server) sees a model only through `ModelDesc` and this interface.
// Each model lives in src/models/<arch>/ and registers an adapter under its architecture name. Shared code
// never includes a model's headers, and models never include each other (tools/check_model_layering.sh).
#pragma once

#include "qwada/kernels/cpu/pool.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/program/grammar/tool_form.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qwada {
class GgufFile;
}
namespace qwada::core {
struct ConversationKv;
}
namespace qwada::program {
struct CommonOptions;
struct GpuCard;
struct ProbeEnv;
}

namespace qwada::model {

/// Geometry of the model as shared code needs it. A model fills what it has; the rest stays zero.
struct ModelDesc {
    std::string arch;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    int64_t n_expert = 0;        ///< routed experts per layer
    int64_t n_expert_used = 0;   ///< router top-k
    int64_t n_ff_exp = 0;        ///< routed expert hidden width
    int64_t n_expert_shared = 0;
    int64_t context_length = 0;  ///< the longest context the model supports (0: not stated)
    /// ggml type id of the gate/up/down blobs of one routed expert, per layer (empty: read from the tensors).
    std::vector<int32_t> expert_gate_up_type;
    std::vector<int32_t> expert_down_type;
};

/// A per-token side table read from storage (a per-layer embedding or an Engram table).
struct SideTableSpec {
    enum class Kind { Ple, Engram };
    Kind kind = Kind::Ple;
    std::string tensor;          ///< tensor name in the pack
    int64_t row_values = 0;
    int64_t rows = 0;
};

/// Tokenizer source: where the vocabulary lives and which chat template family the server uses.
struct TokenizerSpec {
    std::string vocab_key;       ///< metadata key holding the token list
    std::string chat_format;     ///< server-side chat format name
};

/// Outcome of a model operation.
enum class Status { Ok, NotImplemented, Error, NoRoom };

struct Result {
    Status status = Status::Ok;
    std::string message;
    bool ok() const { return status == Status::Ok; }
};

struct LoadRequest {
    std::vector<std::string> paths;   ///< pack or GGUF shards
    std::string diag_dump;            ///< diagnostic: directory for per-layer tensor dumps (empty = off)
    int diag_tier_ram = -1;           ///< diagnostic: fixed RAM-tier experts per layer (-1 = sized from free memory)
    int diag_tier_vram = -1;          ///< diagnostic: fixed VRAM-tier experts per layer (-1 = sized from free memory)
    std::vector<int> peer_devices;    ///< CUDA devices of the expert tier cards after the main one
    int64_t max_context = 0;          ///< --max-context, or the default every model shares
    int sessions = 1;                 ///< sessions the model will be asked for (--batch)
    bool vision = false;              ///< --vision: requests may carry images (each slot keeps buffers for one)
    int vision_max_tokens = 0;        ///< --vision-max-tokens: the prompt rows an image may take (0: the model's own limit)
    std::string expert_profile;       ///< the routing order of the experts (empty: the file's own order)
    int expert_cache = 0;             ///< VRAM expert slots over all layers (0 or -1: from the free memory)
    uint64_t resident_budget = 0;     ///< bytes the RAM tier may take (0: from the free memory)
    int pool_workers = 0;             ///< CPU pool workers (0: the machine's physical cores)
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    int peer_reserve_mib = 600;       ///< VRAM a second card leaves free
    bool prompt_skip = true;          ///< a prompt's far rows may stop at the layer a model says is the last they matter to
    int vram_reserve_mib = 0;         ///< VRAM the main card leaves free beyond what the model needs (0: none)
    int spec = 0;                     ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;               ///< run the drafter the pack carries, if any
    int drafter_device = -1;          ///< diagnostic: the CUDA device it runs on (-1: the main card)
    std::string profile_dir;          ///< the engine's data/profiles, where a model finds the files its name keys
    int draft_experts = 32;           ///< the drafter's routed experts each stage keeps (0: all)
    bool diag_tier_frozen = false;    ///< diagnostic: the VRAM tier keeps what it holds, no bus copy and no promotion
    int64_t kv_resident = 0;          ///< --kv-resident: a conversation's newest positions that stay in VRAM (0: all, < 0: the model's choice)
    int64_t kv_ram_mib = 0;           ///< --kv-ram-mib: pinned RAM all conversations share for the others (0: for all of them)
    std::string kv;                   ///< --kv: the KV storage as the model names it, checked by its flags (empty: default)
};

struct DecodeRequest {
    const int32_t* tokens = nullptr;  ///< window of tokens, row 0 is the next position
    int n_tokens = 0;
    int64_t pos = 0;
    int32_t* next_token = nullptr;    ///< greedy token after the window's last row (optional)
    /// The pick after each row (optional, [n_tokens]). The window's rows then stay until a later call starts at an earlier
    /// position, which drops those past it.
    int32_t* row_tokens = nullptr;
    float* logits = nullptr;          ///< n_vocab logits after the window's last row (optional)
    const kernels::SamplerParams* sampling = nullptr;   ///< how next_token is drawn (null: greedy)
    const int32_t* history = nullptr; ///< per row, the last `history_len` tokens the pick follows (host), for the penalties
    int history_len = 0;
};

/// What a call for a window of the model's other sessions, inside a read, came to: `failed` ends the read.
enum class Beside { none, ran, failed };

class ModelSession;

struct PrefillRequest {
    const int32_t* tokens = nullptr;
    int n_tokens = 0;
    int64_t pos = 0;
    /// Positions between these tokens and the read's stop, -1 unknown. State is saved or resumed only at that stop: a model
    /// may leave rows further back short of its last layers.
    int64_t rows_after = -1;
    std::function<void(int)> progress;   ///< optional: called with the tokens of this request read so far
    std::function<void(int)> live;       ///< optional: an estimate of the same, from a driver thread, inside a chunk
    std::function<bool()> stop;          ///< optional: true ends the read at a chunk's end; nothing can continue from there
    /// optional: asked with the tokens of this request read so far wherever the read can go on from in a later one; true ends
    /// it there, with those tokens in.
    std::function<bool(int)> pause;
    /// optional: counts of these tokens, ascending, near which a later prompt may go on. `mark` is called with the count the
    /// model took the running state at, the one asked for or a little less, and what copies that state to the host
    /// (running_bytes()); false ends the read. A model takes those that cost the read nothing and leaves the others out.
    std::vector<int> marks;
    std::function<bool(int, const std::function<bool(uint8_t*)>&)> mark;
    /// optional: called between two layers with the share of these tokens done, for windows of the model's other sessions.
    /// `waiting`: the card goes on with the read meanwhile, so a window hardly holds it up.
    std::function<Beside(double, bool waiting)> between;
    std::function<std::vector<const ModelSession*>()> decoding;   ///< optional: the model's sessions that write a reply now
    int total_tokens = 0;                ///< what the whole prompt still has to read, this part included: sizes the workspaces
    bool more = false;                   ///< another part follows: the workspaces stay until end_prompt()
};

/// Model-owned per-conversation state (recurrent state, KV, windows).
class ModelSession {
public:
    virtual ~ModelSession() = default;
    virtual Result decode_window(const DecodeRequest& r) = 0;
    virtual Result prefill_chunk(const PrefillRequest& r) = 0;
    /// Takes the memory the session will hold (expert tiers), so the first request does not wait for it.
    virtual Result prepare() { return {}; }
    /// The prompt is read: workspaces a part kept with `more` go back.
    virtual void end_prompt() {}
    /// A logit bias (device copy, n_vocab floats) for the next draws; null clears it.
    virtual Result set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }
    /// Draws the token of row `row` of the last decoded window again under `bias` (n_vocab floats): the grammar's mask.
    virtual Result resample_row(int row, const float* bias, int32_t& token) { (void) row; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }
    /// The rows a decode window may hold; 1 when the session drafts nothing.
    virtual int max_window() const { return 1; }
    /// Starts the drafts after `anchor`, the token at position `pos`. The rows of the last window before `pos` were accepted.
    virtual Result draft_begin(int32_t anchor, int64_t pos) { (void) anchor; (void) pos; return {Status::NotImplemented, "this model has no drafter"}; }
    /// The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`.
    virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n) { (void) ids; (void) conf; (void) max_n; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }
    /// The logits (n_vocab floats) of row `row` of the last decode window.
    virtual Result copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }
    /// The rows a decode window may hold with every row's logits kept for copy_logits(): what the quality gate scores at once.
    virtual int scored_window() const { return 1; }
    /// low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now.
    virtual Result set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and
    /// images too; its VRAM use is resized to that now. The slots it holds now.
    virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }
    /// Memory for a conversation of `positions` positions, before anything writes them. NoRoom while the model's other sessions
    /// hold it: nothing has changed for this one.
    virtual Result reserve(int64_t positions) { (void) positions; return {}; }
    /// Nothing continues the session's conversation: the memory behind it is free for the others.
    virtual Result release() { return {}; }
    /// The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.
    virtual size_t running_bytes() const { return 0; }
    virtual Result save_running(uint8_t* host, int64_t pos) { (void) host; (void) pos; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    virtual Result restore_running(const uint8_t* host, int64_t pos) { (void) host; (void) pos; return {Status::NotImplemented, "this model keeps no checkpoint"}; }
    /// The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's
    /// `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked
    /// out of VRAM takes along; a store cuts it at any position, so restore takes what a cut left.
    virtual size_t cells_bytes(int64_t positions) const { (void) positions; return 0; }
    virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }
    /// The tokens the session holds from now on, position by position (a restored conversation's).
    /// Whether copy_conversation() works between this model's sessions.
    virtual bool copies_conversations() const { return false; }
    /// Takes over the first `positions` positions of the conversation in `from`, which keeps its own: all it holds, or with
    /// `running` (its save_running() there) a start of it, which may be decoding on.
    virtual Result copy_conversation(ModelSession& from, int64_t positions, const uint8_t* running) { (void) from; (void) positions; (void) running; return {Status::NotImplemented, "this model's sessions copy no conversation"}; }
    virtual Result set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }
    /// What `PROBE rates` measures this model's paths with (after prepare).
    virtual Result probe_env(program::ProbeEnv& env) { (void) env; return {Status::NotImplemented, "this model has no probe"}; }
    /// Conversations shorter than this are cheaper to read again than to keep on disk.
    virtual int64_t disk_min_tokens() const { return 8192; }
    /// The routed experts of decode so far: `lookups` the main card or the CPU served, `hits` the main card's share of
    /// those, `offloaded` what a bus copy or another card served, `files` those of `lookups`
    /// read from the file.
    struct ExpertCounts { int64_t hits = 0, lookups = 0, offloaded = 0, files = 0; };
    virtual ExpertCounts expert_counts() const { return {}; }
    /// The experts the card has room for.
    virtual int64_t expert_slots() const { return 0; }
    /// Facts for the engine's INFO lines once the session is prepared: `key=value` words.
    virtual std::string info_words() const { return {}; }
    /// An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block). Rows with no
    /// vision support leave the default. `between` as PrefillRequest's, or empty.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                const std::function<Beside(double, bool)>& between) {
        (void) data; (void) bytes; (void) rows; (void) n_rows; (void) between;
        return {Status::NotImplemented, "this model takes no images"};
    }
    /// A request's pictures are encoded: the encoder gives its memory back.
    virtual void images_done() {}
    /// As prefill_chunk, but the request has no tokens: its rows' embeddings are `rows` (from encode_image).
    virtual Result prefill_embeddings(const PrefillRequest& r, const float* rows) {
        (void) r; (void) rows;
        return {Status::NotImplemented, "this model takes no images"};
    }
};

/// A loaded model: weights resolved, ready to make sessions.
class LoadedModel {
public:
    virtual ~LoadedModel() = default;
    virtual const ModelDesc& desc() const = 0;
    /// The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands).
    virtual int64_t context() const { return 0; }
    virtual Result make_session(std::unique_ptr<ModelSession>& out) = 0;
    /// The most rows a window over several sessions may hold (0: the model runs them one after another).
    virtual int window_rows() const { return 0; }
    /// decode_window() of `n` different sessions of this model, at most window_rows() rows in all when it has any. After an
    /// error the state of every one of them is unknown.
    virtual Result decode_windows(ModelSession* const* s, const DecodeRequest* r, int n) {
        for (int i = 0; i < n; ++i)
            if (Result e = s[i]->decode_window(r[i]); !e.ok()) return e;
        return {};
    }
    /// The most tokens prefill_joint() reads at once, over all sessions (0: the model reads one session's prompt at a time).
    virtual int joint_rows() const { return 0; }
    /// prefill_chunk() of `n` different sessions as one read; the first request's `live`, `stop` and `between` are the read's.
    /// NotImplemented: they do not fit in one, each session is as it was. After an error the state of every one is unknown.
    virtual Result prefill_joint(ModelSession* const* s, const PrefillRequest* r, int n) {
        (void) s; (void) r; (void) n;
        return {Status::NotImplemented, "this model reads one session's prompt at a time"};
    }
    /// draft_begin() of `n` different sessions; each one's draft_end() comes before the next call of this.
    virtual Result draft_begin(ModelSession* const* s, const int32_t* anchors, const int64_t* pos, int n) {
        for (int i = 0; i < n; ++i)
            if (Result e = s[i]->draft_begin(anchors[i], pos[i]); !e.ok()) return e;
        return {};
    }
};

/// The texts of the model's own tokens in the pack's vocabulary: the defaults of --eos-ids, --turn-token, --image-pad-id.
struct TokenNames {
    std::vector<std::string> eos;
    std::string turn;
    std::string image_pad;
    std::string video_pad;   ///< empty: the model reads no video
};

class FlagArgs;

class ModelAdapter {
public:
    virtual ~ModelAdapter() = default;
    /// Architecture name: the pack `meta.arch` and the GGUF `general.architecture`.
    virtual const char* arch() const = 0;
    /// Refuses a file that is not this model; empty string when it is.
    virtual std::string validate(const GgufFile& meta) const = 0;
    /// Geometry from the file's metadata.
    virtual ModelDesc describe(const GgufFile& meta) const = 0;
    virtual Result load(const LoadRequest& req, std::unique_ptr<LoadedModel>& out) const = 0;
    /// The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the
    /// start refuses when one is missing. Empty for a pack the engine ships no profile for.
    virtual std::vector<std::string> shipped_profiles(const std::string& /*key*/) const { return {}; }
    virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const { return {}; }
    virtual TokenizerSpec tokenizer_spec() const = 0;
    /// A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs load()'s sessions.
    virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
        (void) o; (void) cards;
        return std::nullopt;
    }
    /// The verify window a start with these flags runs (0: plain decode), once finish_flags() has run.
    virtual int planned_spec(const program::CommonOptions& o) const;
    /// The flags the quality gate starts this model with, space separated.
    virtual const char* quality_flags() const { return ""; }
    /// The model's name for the pack this metadata is: what a community benchmark row records and the folder of its
    /// own bench fixtures. Empty for a model that has none.
    virtual std::string model_name(const GgufFile& meta) const {
        (void) meta;
        return {};
    }
    /// The widest window the gate scores on this model; 0 takes what the request asks.
    virtual int quality_window() const { return 1; }
    /// The cards that may hold experts beside the main one.
    virtual int max_expert_cards() const = 0;
    virtual TokenNames token_names() const = 0;
    /// The pre-tokenizer's name in the pack's tokenizer.json and its rule.
    /// `ignore_merges`: a piece that is itself a vocabulary entry is that token, not merged from its bytes (Hugging Face
    /// BPE's ignore_merges; llama.cpp ties it to the pre-tokenizer too).
    struct PreTokenizer {
        const char* name = "";
        void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
        bool ignore_merges = false;
    };
    virtual PreTokenizer pretokenizer() const = 0;
    /// Every pre-tokenizer the model's packs may name (the pack's tokenizer.json says which); the first one is `pretokenizer()`.
    virtual std::vector<PreTokenizer> pretokenizers() const { return {pretokenizer()}; }
    virtual program::grammar::ToolForm tool_form() const = 0;
    /// The options object of this model: the common flags and its own.
    virtual std::unique_ptr<program::CommonOptions> make_options() const;
    /// Takes a flag outside the common set; false when this model has no such flag. `code`: an exit code for a bad value.
    virtual bool parse_flag(const std::string& name, FlagArgs& args, program::CommonOptions& o, int& code) const {
        (void) name; (void) args; (void) o; (void) code;
        return false;
    }
    /// After the last flag: what the model's flags imply; an exit code when they conflict.
    virtual std::optional<int> finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }
};

/// Registry of adapters by architecture name. Registration is explicit (`models::register_builtin_models()`
/// from the program's main), so linking order never decides what exists.
void register_adapter(std::unique_ptr<ModelAdapter> a);
/// Null when no adapter has that architecture.
const ModelAdapter* find_adapter(const std::string& arch);
std::vector<std::string> adapter_names();
/// The most expert cards any registered model takes: a card plan before a model is known.
int max_expert_cards();
/// The adapter for a file's `general.architecture`, or null with `err` set.
const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err);
/// Replaces the old architecture guard: empty when the file belongs to a registered model and validates.
std::string check_architecture(const GgufFile& meta);

}  // namespace qwada::model
