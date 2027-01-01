// tests/kernels/mxfp4_layouts.hpp - the layouts of qwada/kernels/cpu/mxfp4_cols.hpp and mxfp4_avx2.hpp value by value, for tests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace qwada::test {

/// n_out rows of n_in MXFP4 values (17-byte blocks of 32) by columns into `cols` (as many bytes).
inline void mxfp4_by_columns(const uint8_t* rows, int n_in, int n_out, uint8_t* cols) {
    const size_t row = (size_t) n_in / 32 * 17, scales = (size_t) n_in / 32 * 128, unit = scales + (size_t) n_in * 64;
    std::fill(cols, cols + row * (size_t) n_out, (uint8_t) 0);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* u = cols + (size_t) (r / 128) * unit;
        const int h = r % 128 / 64, nibble = r % 32 / 16, g = r % 8, m = r % 64 / 32 * 2 + r % 16 / 8;
        for (int c = 0; c < n_in; ++c) {
            const uint8_t* b = rows + (size_t) r * row + (size_t) (c / 32) * 17;
            const int j = c % 32, code = j < 16 ? b[1 + j] & 15 : b[1 + j - 16] >> 4;
            u[(size_t) (c / 32) * 128 + (size_t) (h * 64 + g / 4 * 32 + nibble * 16 + g % 4 * 4 + m)] = b[0];
            u[scales + (size_t) c * 64 + (size_t) (h * 32 + g * 4 + m)] |= (uint8_t) (code << (4 * nibble));
        }
    }
}

/// n_out rows of n_in MXFP4 values (17-byte blocks of 32) in units of 32 rows into `units` (as many bytes).
inline void mxfp4_in_units(const uint8_t* rows, int n_in, int n_out, uint8_t* units) {
    const size_t row = (size_t) n_in / 32 * 17, scales = (size_t) n_in;
    for (int r = 0; r < n_out; ++r)
        for (int k = 0; k < n_in / 32; ++k)
            for (int j = 0; j < 17; ++j) {
                uint8_t* u = units + (size_t) (r / 32) * 32 * row;
                const size_t block = (size_t) (k / 4 * 128 + r % 32 * 4 + k % 4);
                (j == 0 ? u[block] : u[scales + block * 16 + (size_t) (j - 1)]) = rows[(size_t) r * row + (size_t) (k * 17 + j)];
            }
}

}  // namespace qwada::test
