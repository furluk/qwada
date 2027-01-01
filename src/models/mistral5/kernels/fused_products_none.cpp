// src/models/mistral5/kernels/fused_products_none.cpp - fused_products.hpp for a build without CUTLASS.
#include "fused_products.hpp"

namespace qwada::models::mistral5 {

bool relu2_product(const uint16_t*, int, int, const uint16_t*, int, float, uint16_t*, void*) { return false; }
bool gdp_in_product(const uint16_t*, int, const uint16_t*, int, const GdpShape&, const float*, float*, float*, float*, float*, void*) {
    return false;
}
size_t gdp_tail_floats(int, const GdpShape&) { return 0; }
bool v_qkv_product(const uint16_t*, const uint16_t*, int, int, int, float, uint16_t*, uint16_t*, uint16_t*, void*) { return false; }
bool v_swiglu_product(const uint16_t*, int, int, const uint16_t*, int, uint16_t*, void*) { return false; }

}  // namespace qwada::models::mistral5
