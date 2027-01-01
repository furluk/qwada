// src/models/mistral5/kernels/prompt_products_none.cpp - prompt_products.hpp for a build without CUTLASS.
#include "prompt_products.hpp"

namespace qwada::models::mistral5 {

bool relu2_product(const uint16_t*, int, int, const uint16_t*, int, float, uint16_t*, void*) { return false; }
bool gdp_in_product(const uint16_t*, int, const uint16_t*, int, const GdpShape&, const float*, float*, float*, float*, float*, void*) {
    return false;
}
size_t gdp_tail_floats(int, const GdpShape&) { return 0; }

}  // namespace qwada::models::mistral5
