// src/models/mistral5/session.cpp - a session's slot and its counters (adapted from Basalt).
#include "models/mistral5/session.hpp"

#include "qwada/program/probe_rates.hpp"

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
           " expert_slots=" + std::to_string(expert_slots());
}

int64_t Session::expert_slots() const { return m_.experts().slots() / Experts::kParts; }

Session::ExpertCounts Session::expert_counts() const {
    ExpertCounts c;
    c.lookups = win_.lookups();
    c.hits = c.lookups - m_.experts().cpu_pairs();
    return c;
}

model::Result Session::probe_env(program::ProbeEnv& env) {
    const Experts& ex = m_.experts();
    if (!ex.pool()) return {model::Status::NotImplemented, "every expert has a VRAM copy: the CPU computes none"};
    env.pool = ex.pool();
    env.ram_blob = [&ex](int64_t layer, int64_t e) { return ex.host((int) layer, (int) e); };
    env.down_cols = [&ex](int64_t layer, int64_t e) { return ex.columns((int) layer, (int) e); };
    env.fmt.assign((size_t) g_.n_moe, ex.format());
    env.n_layers = g_.n_moe;
    env.n_expert = g_.n_expert;
    env.top_k = g_.n_used;
    return {};
}

bool Session::settle(int64_t pos, std::string& err) {
    const Lane l{&st_, nullptr, 0, pos};
    return win_.settle(&l, 1, err);
}

}  // namespace qwada::models::mistral5
