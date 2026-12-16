#include "models/qwen4exp/serve/prompt_seed.hpp"

#include <cstdio>

using qwada::models::qwen4exp::serve::prompt_seed_limit;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    CHECK(prompt_seed_limit(false, {1, 0}, {0, 1}) == 32);
    CHECK(prompt_seed_limit(true, {}, {}) == 32);
    CHECK(prompt_seed_limit(true, {1}, {0, 1}) == 32);
    CHECK(prompt_seed_limit(true, {0, 0}, {2, 1}) == 32);
    CHECK(prompt_seed_limit(true, {1, 2}, {0, 0}) == 32);
    CHECK(prompt_seed_limit(true, {1, 0}, {0, 1}) == 320);
    CHECK(prompt_seed_limit(true, {0.25f, 0.5f}, {100, 200}) == 32);
    // With one active history entry, (1, 2, 2) is exactly at the one-third boundary.
    CHECK(prompt_seed_limit(true, {1, 0, 0}, {1, 2, 1}) == 32);
    CHECK(prompt_seed_limit(true, {1, 0, 0}, {1, 2, 2}) == 32);
    CHECK(prompt_seed_limit(true, {1, 0, 0}, {1, 2, 3}) == 320);
    CHECK(prompt_seed_limit(true, {0.125f, 0, 0}, {100000, 200000, 300000}) == 320);
    return fails ? 1 : 0;
}
