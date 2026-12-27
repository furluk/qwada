// src/models/mistral5/bump.hpp - lays buffers out in one region of memory.
#pragma once

#include <algorithm>
#include <cstdint>

namespace qwada::models::mistral5 {

/// Hands out 256-byte aligned pieces of a region (null: counts only).
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    template <class T>
    void take(T*& p, uint64_t n) {
        p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += (std::max<uint64_t>(n * sizeof(T), 16) + 255) / 256 * 256;
    }
    void bytes(void*& p, uint64_t n) {
        uint8_t* q = nullptr;
        take(q, n);
        p = q;
    }
};

}  // namespace qwada::models::mistral5
