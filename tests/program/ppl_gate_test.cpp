// tests/program/ppl_gate_test.cpp - the quality gate over a small base file: its shape checks, and the row of a chunk it reads.
// With the argument `reference`, over a small reference of conversations.
#include "qwada/program/ppl_gate.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using qwada::program::PplGate;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

// Odd vocabulary, so a row carries its padding. Each row's log-probs are a normalized ramp that depends on the chunk and the row.
constexpr int kCtx = 8, kVocab = 7, kChunks = 2;
constexpr int kRows = kCtx - 1 - kCtx / 2;

static float base_lp(int chunk, int row, int i) {
    double sum = 0.0;
    for (int j = 0; j < kVocab; ++j) sum += std::exp(-0.5 * j);
    return (float) (-0.5 * ((i + chunk + row) % kVocab) - std::log(sum));
}

static void write_base(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    f.write("_logits_", 8);
    const uint32_t ctx = kCtx;
    const int32_t v = kVocab, c = kChunks;
    f.write((const char*) &ctx, 4);
    f.write((const char*) &v, 4);
    f.write((const char*) &c, 4);
    for (int k = 0; k < kChunks; ++k)
        for (int i = 0; i < kCtx; ++i) {
            const int32_t t = (k * 3 + i) % kVocab;
            f.write((const char*) &t, 4);
        }
    const float scale = 0.001f, lo = -20.0f;
    for (int k = 0; k < kChunks; ++k)
        for (int r = 0; r < kRows; ++r) {
            f.write((const char*) &scale, 4);
            f.write((const char*) &lo, 4);
            for (int i = 0; i < kVocab + 1; ++i) {
                const uint16_t q = i < kVocab ? (uint16_t) std::lround((base_lp(k, r, i) - lo) / scale) : 0;
                f.write((const char*) &q, 2);
            }
        }
}

// Two conversations; the second's tokens 0..5 have roles - user assistant assistant user assistant, so rows 1, 2 and 4 are scored.
static std::string write_reference(const std::string& path, bool cut) {
    const std::vector<int64_t> conv = {0, 3, 9}, row = {0, 0, 2, 2, 2, 4, 6, 6, 8, 8};
    const std::vector<int32_t> tokens = {1, 2, 3, 1, 4, 5, 6, 2, 3}, ids = {3, 0, 5, 1, 2, 0, 3, 1};
    const std::vector<uint8_t> roles = {0, 2, 1, 0, 2, 1, 1, 2, 1};
    std::vector<float> lp, others(9, 0.f);
    for (int i = 0; i < 4; ++i) lp.push_back(std::log(0.6f)), lp.push_back(std::log(0.3f));
    for (size_t i = 0; i < others.size(); ++i) others[i] = row[i + 1] > row[i] ? 0.1f : 0.f;
    std::string head = R"({"__metadata__":{"model":"a \"small\" one"})", data;
    const auto add = [&](const char* name, const char* type, const void* p, size_t n, size_t width) {
        head += std::string(",\"") + name + R"(":{"dtype":")" + type + R"(","shape":[)" + std::to_string(n) + R"(],"data_offsets":[)" +
                std::to_string(data.size()) + "," + std::to_string(data.size() + n * width) + "]}";
        data.append((const char*) p, n * width);
    };
    add("conv_off", "I64", conv.data(), conv.size(), 8);
    add("row_off", "I64", row.data(), row.size(), 8);
    add("tokens", "I32", tokens.data(), tokens.size(), 4);
    add("topk_ids", "I32", ids.data(), ids.size(), 4);
    add("topk_lp", "F32", lp.data(), lp.size(), 4);
    add("leftover", "F32", others.data(), others.size(), 4);
    add("roles", "U8", roles.data(), roles.size(), 1);
    head += "}";
    const uint64_t n = head.size();
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) &n, 8);
    f << head;
    f.write(data.data(), (std::streamsize) (data.size() - (cut ? 4 : 0)));
    return path;
}

static int reference_test(const std::filesystem::path& dir) {
    std::string err;
    qwada::program::QualityRef cut;
    CHECK(!cut.open(write_reference((dir / "cut.safetensors").string(), true), err));
    CHECK(!err.empty());
    const std::string out = (dir / "rows.tsv").string();
    PplGate::configure(write_reference((dir / "ref.safetensors").string(), false), out);
    PplGate& g = PplGate::get();
    CHECK(g.available());
    const std::vector<int64_t> prompt = {1, 4};
    CHECK(!g.begin(2, prompt.data(), 2, kVocab, err));
    CHECK(!g.begin(1, prompt.data(), 1, kVocab, err));
    CHECK(!g.begin(1, prompt.data(), 2, 6, err));   // token 6 is outside this vocabulary
    CHECK(g.begin(1, prompt.data(), 2, kVocab, err));
    CHECK(g.first() == 1 && g.end() == 5);
    CHECK(g.scores(1) && g.scores(2) && !g.scores(3) && g.scores(4) && !g.scores(5));
    // row 1 stores tokens 5 and 1, row 2 tokens 2 and 0: the first as the reference has it, the second with the two exchanged
    const auto logits = [](int a, int b) {
        std::vector<float> l(kVocab, std::log(0.1f / (kVocab - 2)) + 3.f);
        l[(size_t) a] = std::log(0.6f) + 3.f, l[(size_t) b] = std::log(0.3f) + 3.f;
        return l;
    };
    CHECK(g.score(1, logits(5, 1), err));
    CHECK(g.score(2, logits(0, 2), err));
    CHECK(g.finish(err));
    std::ifstream rows(out);
    double pos[2], nll[2], base[2], kld[2];
    int tgt[2], same[2];
    for (int i = 0; i < 2; ++i) {
        std::string chunk, b;
        std::string rest;
        rows >> chunk >> pos[i] >> tgt[i] >> nll[i] >> b >> kld[i] >> same[i];
        std::getline(rows, rest);
        base[i] = std::atof(b.c_str());
        CHECK(chunk == "1");
    }
    CHECK(pos[0] == 1 && tgt[0] == 5 && same[0] == 1 && std::fabs(kld[0]) < 1e-5 && std::fabs(nll[0] - base[0]) < 1e-5);
    CHECK(pos[1] == 2 && tgt[1] == 6 && same[1] == 0 && std::fabs(kld[1] - 0.3 * std::log(2.0)) < 1e-5);
    CHECK(!std::isfinite(base[1]));   // the reference has no log-probability of token 6
    return g_fail;
}

int main(int argc, char**) {
    // under ctest's own folder and always the same: the gate keeps its files open, so not every system can delete them here
    const auto dir = std::filesystem::current_path() / (argc > 1 ? "ppl-gate-reference" : "ppl-gate");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);   // rows are appended to a file that is there
    std::filesystem::create_directories(dir);
    if (argc > 1) {
        const int failed = reference_test(dir);
        std::filesystem::remove_all(dir, ec);
        if (failed == 0) std::printf("ppl_gate_test reference OK\n");
        return failed == 0 ? 0 : 1;
    }
    const std::string base = (dir / "base.kld").string(), out = (dir / "rows.tsv").string();
    write_base(base);
    PplGate::configure(base, out);
    PplGate& g = PplGate::get();
    CHECK(g.available());
    CHECK(g.first() == kCtx / 2);
    CHECK(g.end() == kCtx - 1);

    std::vector<int64_t> prompt;
    for (int i = 0; i <= kCtx / 2; ++i) prompt.push_back((3 + i) % kVocab);   // chunk 1's first half
    std::string err;
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab + 1, err));          // another vocabulary
    CHECK(!g.begin(kChunks, prompt.data(), (int64_t) prompt.size(), kVocab, err));        // no such chunk
    CHECK(!g.begin(1, prompt.data(), (int64_t) prompt.size() - 1, kVocab, err));          // a short prompt
    CHECK(!g.begin(0, prompt.data(), (int64_t) prompt.size(), kVocab, err));              // another chunk's tokens
    CHECK(g.begin(1, prompt.data(), (int64_t) prompt.size(), kVocab, err));
    CHECK(g.token(kCtx - 1) == (3 + kCtx - 1) % kVocab);

    // The base's own row scores nothing; the row before it, read in its place, scores more.
    std::vector<float> own(kVocab), other(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        own[(size_t) i] = base_lp(1, 2, i);
        other[(size_t) i] = base_lp(1, 1, i);
    }
    CHECK(g.score(g.first() + 2, std::vector<float>(own), err));
    CHECK(g.score(g.first() + 2, std::vector<float>(other), err));
    CHECK(g.finish(err));

    std::ifstream rows(out);
    std::string line;
    std::vector<std::vector<std::string>> got;
    while (std::getline(rows, line)) {
        std::istringstream in(line);
        std::vector<std::string> c;
        for (std::string x; std::getline(in, x, '\t');) c.push_back(x);
        got.push_back(c);
    }
    CHECK(got.size() == 2);
    if (got.size() == 2) {
        CHECK(got[0][0] == "1");
        CHECK(got[0][1] == std::to_string(kCtx / 2 + 2));
        CHECK(std::atof(got[0][4].c_str()) > 0.0);
        const double same = std::atof(got[0][5].c_str()), moved = std::atof(got[1][5].c_str());
        CHECK(std::fabs(same) < 2e-2);
        CHECK(moved > same + 0.01);
        CHECK(got[0][6] == "1");
    }
    std::filesystem::remove_all(dir, ec);
    if (g_fail == 0) std::printf("ppl_gate_test OK\n");
    return g_fail == 0 ? 0 : 1;
}
