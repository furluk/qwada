// src/models/mistral5/session.cpp - a session's slot and its counters (adapted from Basalt).
#include "models/mistral5/session.hpp"

namespace qwada::models::mistral5 {

Session::~Session() {
    if (st_.id >= 0) win_.free_slot(st_.id);
    for (void* p : {(void*) bias_, (void*) hist_})
        if (p) cudaFree(p);
}

bool Session::init(std::string& err) {
    st_.id = win_.take_slot();
    if (st_.id < 0) {
        err = "every slot has its session";
        return false;
    }
    if (cudaMalloc((void**) &bias_, (size_t) g_.n_vocab * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for a slot's token bias";
        return false;
    }
    return true;
}

model::Result Session::prepare() {
    std::string err;
    if (!m_.place_experts(err)) return fail(err);
    return {};
}

std::string Session::info_words() const {
    return std::string("kv=") + (m_.kv_fmt() == KvFmt::Fp8 ? "fp8" : "int8") +
           " expert_slots=" + std::to_string(m_.experts().slots());
}

Session::ExpertCounts Session::expert_counts() const {
    ExpertCounts c;
    c.lookups = win_.lookups();
    c.hits = c.lookups - m_.experts().cpu_pairs();
    return c;
}

bool Session::settle(int64_t pos, std::string& err) {
    const Lane l{&st_, nullptr, 0, pos};
    return win_.settle(&l, 1, err);
}

}  // namespace qwada::models::mistral5
