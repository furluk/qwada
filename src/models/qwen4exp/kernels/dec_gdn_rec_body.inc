// dec_gdn_rec_body.inc - the code of dec_gdn_rec.cu, included once per shape: Q4_NS names the namespace of the copy and
// Q4_SHAPE the shape its constants come from (include/qwada/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int S = 128;   // state size
constexpr int RG = 4;    // row groups
constexpr int RPG = S / RG;
constexpr int NJ = Q4_SHAPE.embd / 256;   // uint4 of bf16 per lane in a hidden-wide alpha/beta row

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// q8_1_quant with native_mmvq.cu's division
__device__ __forceinline__ int8_t q8_1_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// a / b with the division's bits where |a| and |b| lie in [2^-60, 2^60) (`ok` is cleared otherwise): the division's
// own fast path (a reciprocal, one Newton step, one correction), correctly rounded while every step stays in the normal
// range.  It has no branch, so independent divisions interleave.
__device__ __forceinline__ float div_fast(float a, float b, bool& ok) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    const float e = __fmaf_rn(-b, r, 1.0f);
    r = __fmaf_rn(r, e, r);
    const float q = __fmaf_rn(a, r, 0.0f);
    const float d = __fmaf_rn(-b, q, a);
    const float aa = fabsf(a), ab = fabsf(b);
    ok &= (aa >= 0x1p-60f) & (aa < 0x1p60f) & (ab >= 0x1p-60f) & (ab < 0x1p60f);
    return __fmaf_rn(r, d, q);
}

// the output gate: norm_q8's sigmoid
__device__ __forceinline__ float gate_sigmoid(float z) { return 1.0f / (1.0f + __expf(-z)); }

// conv1d over [hist(3) | x_0 .. x_t] of one channel (xv[t] = its raw projection of token t):
// gdn_conv_l2_multi_kernel's expression
template<int MAXT>
__device__ __forceinline__ float conv_sum(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int t) {
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        win[j] = src < 3 ? hist[src] : xv[src - 3];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = xv[t];
    return v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
}
// then SiLU
template<int MAXT>
__device__ __forceinline__ float conv_silu(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int t) {
    const float sum = conv_sum<MAXT>(hist, w, xv, t);
    return sum / (1.0f + __expf(-sum));
}
// conv_silu of tokens [0, T) (0 past them) with the divisions by div_fast, so the tokens interleave; conv_silu itself
// where div_fast's range check fails.  The same bits either way.
template<int MAXT>
__device__ __forceinline__ void conv_silu_all(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int T,
                                              float (&y)[MAXT]) {
    bool ok = true;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        const float sum = conv_sum<MAXT>(hist, w, xv, t);
        bool ok_t = true;
        const float v = div_fast(sum, 1.0f + __expf(-sum), ok_t);
        y[t] = t < T ? v : 0.0f;
        ok &= ok_t | (t >= T);
    }
    if (!ok) {
#pragma unroll
        for (int t = 0; t < MAXT; ++t)
            if (t < T) y[t] = conv_silu<MAXT>(hist, w, xv, t);
    }
}

// Per-phase timestamps from each column group leader; null in the engine.
__device__ __forceinline__ void stamp(const DecRecArgs& a, int i, int group) {
    if (a.stamps == nullptr || threadIdx.x % S != 0) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.stamps[group * 10 + i] = t;
}

struct RecSmem {
    float qn[kDecMaxT][S], kn[kDecMaxT][S];
    float v[kDecMaxT][32];
    float oc[kDecMaxT][32];
    float red_kv[2][RG][32], red_o[2][RG][32];   // split_block: by token parity
    float part[2][kDecMaxT][RG];   // the q/k L2 partials
    float g[kDecMaxT], b[kDecMaxT];
    float wsum[kDecMaxT][4];       // per-token norm partials
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

// alpha (is_beta false) or beta of `head` for token t: gdn_ab_multi_unrolled_kernel's sum, one warp.  The row's
// weights are in shared memory; the token's 80 activations per lane are loaded at once.
__device__ __forceinline__ float ab_one(const DecRecArgs& a, const uint4* __restrict__ w_sm, bool is_beta, int t, int lane,
                                        float dt, float sa) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float4 xa[NJ], xb[NJ];
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        xa[q] = xt[2 * j];
        xb[q] = xt[2 * j + 1];
    }
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const uint4 w = w_sm[lane + 32 * q];
        v = fmaf(__uint_as_float(w.x << 16), xa[q].x, v); v = fmaf(__uint_as_float(w.x & 0xffff0000u), xa[q].y, v);
        v = fmaf(__uint_as_float(w.y << 16), xa[q].z, v); v = fmaf(__uint_as_float(w.y & 0xffff0000u), xa[q].w, v);
        v = fmaf(__uint_as_float(w.z << 16), xb[q].x, v); v = fmaf(__uint_as_float(w.z & 0xffff0000u), xb[q].y, v);
        v = fmaf(__uint_as_float(w.w << 16), xb[q].z, v); v = fmaf(__uint_as_float(w.w & 0xffff0000u), xb[q].w, v);
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (is_beta) return 1.0f / (1.0f + __expf(-v));
    const float u = v + dt;
    const float sp = u > 20.0f ? u : log1pf(__expf(u));
    return sp * sa;
}

// Load a range of the lane's activation pairs for both gates.
template<int Begin = 0, int End = NJ>
__device__ __forceinline__ void ab_load(const DecRecArgs& a, int t, int lane, float4 (&xa)[NJ], float4 (&xb)[NJ]) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
#pragma unroll
    for (int q = Begin; q < End; ++q) {
        const int j = lane + 32 * q;
        xa[q] = xt[2 * j];
        xb[q] = xt[2 * j + 1];
    }
}
// alpha and beta of the head for the loaded token, ab_one's two sums in one pass over the activations
__device__ __forceinline__ void ab_pair(const uint4 (&w_sm)[2][32 * NJ], int lane, const float4 (&xa)[NJ],
                                        const float4 (&xb)[NJ], float dt, float sa, float& alpha, float& beta) {
    float v[2] = {0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < NJ; ++q)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4 w = w_sm[r][lane + 32 * q];
            float u = v[r];
            u = fmaf(__uint_as_float(w.x << 16), xa[q].x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa[q].y, u);
            u = fmaf(__uint_as_float(w.y << 16), xa[q].z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa[q].w, u);
            u = fmaf(__uint_as_float(w.z << 16), xb[q].x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb[q].y, u);
            u = fmaf(__uint_as_float(w.w << 16), xb[q].z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb[q].w, u);
            v[r] = u;
        }
    for (int o = 16; o > 0; o >>= 1) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        v[1] += __shfl_xor_sync(0xffffffffu, v[1], o);
    }
    beta = 1.0f / (1.0f + __expf(-v[1]));
    const float u = v[0] + dt;
    const float sp = u > 20.0f ? u : log1pf(__expf(u));
    alpha = sp * sa;
}

// The launch's value head `head` under the head map (dec_gdn.hpp): gh the layer's value head, qh its key head, lq
// the card's key head, nkl / nvl the card's key and value heads, cl the card's qkv channels.
struct HeadMap {
    int gh, qh, lq, nkl, nvl, cl;
};
__device__ __forceinline__ HeadMap head_map(const DecRecArgs& a, int head) {
    HeadMap m;
    if (a.nk > 0) {
        m.nkl = a.nk; m.nvl = a.nk * (a.h_v / a.h_k); m.lq = head % a.nk;
        m.gh = (head / a.nk) * a.h_k + a.k0 + m.lq; m.qh = a.k0 + m.lq;
        m.cl = (2 * m.nkl + m.nvl) * S;
    } else {
        m.nkl = a.h_k; m.nvl = a.h_v; m.lq = head % a.h_k; m.gh = head; m.qh = m.lq; m.cl = a.C;
    }
    return m;
}

// The gated RMS norm of one lane's value (ss: the head's sum of squares, sig: gate_sigmoid of its z) and the q8_1 of
// its 32-value block; head and nvl are the card's (packed) value head and value-head count.
__device__ __forceinline__ void norm_q8(const DecRecArgs& a, int t, int head, int nvl, int rank, int lane, float oc,
                                        float ss, float gam, float sig) {
    const int value_dim = S * nvl, col = rank * 32 + lane;
    const float scale = rsqrtf(ss / (float) S + a.eps);
    const float yv = oc * scale * gam * sig;
    if (a.y) a.y[(size_t) t * value_dim + head * S + col] = yv;
    float amax = fabsf(yv), sum = yv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    Q81* blk = reinterpret_cast<Q81*>(a.yq) + (size_t) t * (value_dim / 32) + head * (S / 32) + rank;
    blk->qs[lane] = q8_1_quant_fm(yv, d, amax);
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

// sum of squares over the warp's 32 values, the recurrence's butterfly
__device__ __forceinline__ float sq32(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

// h ? a : b as a select: a choice between two elements of one array would become a run-time index and put the array
// in local memory
__device__ __forceinline__ float pick(bool h, float a, float b) {
    float r;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\tselp.f32 %0, %1, %2, p;\n\t}" : "=f"(r) : "f"(a), "f"(b), "r"((unsigned) h));
    return r;
}
// a + b, or fmaxf(a, b) for MAX
template <bool MAX>
__device__ __forceinline__ float join(float a, float b) { return MAX ? fmaxf(a, b) : a + b; }
// One halving step at lane offset OFF over the first 2N values: the lanes with that bit set keep values N..2N - 1 and
// send 0..N - 1, the others the reverse; value j becomes the kept value joined with the partner's.
template <bool MAX, int N, int OFF, int NV>
__device__ __forceinline__ void halve(float (&v)[NV], int lane) {
    const bool h = (lane & OFF) != 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float keep = pick(h, v[j + N], v[j]), send = pick(h, v[j], v[j + N]);
        v[j] = join<MAX>(keep, __shfl_xor_sync(0xffffffffu, send, OFF));
    }
}
// The xor butterfly of sq32 (offsets 16, 8, 4, 2, 1) for NV values at once: halving steps while a lane holds more
// than one value, then plain butterfly steps.  Each value is summed over the same pairs in the same tree (and
// a + b == b + a), so each total has the butterfly's bits; lane l ends with value l / (32 / NV).  MAX: the maximum.
template <int NV, bool MAX = false, int N = NV, int OFF = 16>
__device__ __forceinline__ float warp_sums(float (&v)[NV], int lane) {
    if constexpr (OFF == 0) {
        return v[0];
    } else if constexpr (N > 1) {
        halve<MAX, N / 2, OFF>(v, lane);
        return warp_sums<NV, MAX, N / 2, OFF / 2>(v, lane);
    } else {
        v[0] = join<MAX>(v[0], __shfl_xor_sync(0xffffffffu, v[0], OFF));
        return warp_sums<NV, MAX, 1, OFF / 2>(v, lane);
    }
}

// SUB synchronizes one column group with its own named barrier.
template<bool SUB>
__device__ __forceinline__ void rec_sync(int rank = 0) {
    if (SUB) asm volatile("bar.sync %0, %1;" ::"r"(rank + 1), "n"(S) : "memory");
    else __syncthreads();
}

// A column group's constants (the state too: only a.state_out writes it, after the token): the 32 state rows of the
// thread's column, the conv weights and history of the head's q and k channel `tid` and of the column's v channel,
// the gate constants; the head's alpha/beta rows go into shared memory as one cp.async group.
struct GroupIn {
    float s[RPG], wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
    float dt, sa, gam;
    int cq, ck, cv, lcq, lck, lcv;
};
template<bool Stream = false>
__device__ __forceinline__ void group_in(const DecRecArgs& a, const HeadMap& hm, int head, int rank, int tid,
                                         RecSmem& sm, GroupIn& g) {
    const int rg = tid / 32, col = rank * 32 + tid % 32, gh = hm.gh, qk = S * a.h_k;
    // Stage both gate rows while the state and convolution data load.
    for (int i = tid; i < 2 * 32 * NJ; i += S) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(&sm.wab[r][k])),
                     "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
    // Stream read-only state. The one-token path can write back the same cells.
#pragma unroll
    for (int r = 0; r < RPG; ++r)
        g.s[r] = Stream ? __ldcs(base + r * row_stride) : base[r * row_stride];
    // Uniform loads on the write-back path. Only the V warp needs these channels when streaming.
    const bool load_v = !Stream || rg == 1;
    const float* hist = a.state + (size_t) S * a.h_v * S;
    g.cq = hm.qh * S + tid; g.ck = qk + hm.qh * S + tid; g.cv = 2 * qk + gh * S + col;
    g.lcq = hm.lq * S + tid; g.lck = hm.nkl * S + hm.lq * S + tid; g.lcv = 2 * hm.nkl * S + head * S + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        g.wq[j] = a.conv_w[g.cq * 4 + j]; g.wk[j] = a.conv_w[g.ck * 4 + j];
        if (load_v) g.wv[j] = a.conv_w[g.cv * 4 + j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        g.hq[j] = hist[g.cq * 3 + j]; g.hk[j] = hist[g.ck * 3 + j];
        if (load_v) g.hv[j] = hist[g.cv * 3 + j];
    }
    g.dt = a.dt[gh]; g.sa = a.ssm_a[gh]; g.gam = a.gamma[col];
}

// The state after the window's one token, where group_in read it (a.state_out == a.state; each thread its own cells).
__device__ __forceinline__ void group_out(const DecRecArgs& a, int gh, int rank, int tid, const GroupIn& g) {
    const int rg = tid / 32, col = rank * 32 + tid % 32;
    float* base = a.state_out + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = g.s[r];
}

// One column group of a head, the four groups in one block (rec_kernel, rec_seg_kernel): they exchange their norm
// partials in shared memory.
template<int MAXT, bool SUB>
__device__ __forceinline__ void rec_block(const DecRecArgs& a, int T, int head, int rank, RecSmem& sm, RecSmem* groups) {
    const int tid = threadIdx.x % S, rg = tid / 32, lane = tid % 32;
    stamp(a, 0, head * 4 + rank);
    const int col = rank * 32 + lane;
    const HeadMap hm = head_map(a, head);
    const int gh = hm.gh;
    const int value_dim = S * hm.nvl;   // the card's z / output stride
    const int C = a.C, CL = hm.cl;
    GroupIn g;
    group_in(a, hm, head, rank, tid, sm, g);
    stamp(a, 1, head * 4 + rank);
    // alpha and beta read only the hc output and constants, both complete before this kernel can launch (its
    // predecessor passed its own wait on the hc read), so they are computed while the projections still run
    asm volatile("cp.async.wait_all;" ::: "memory");
    rec_sync<SUB>(rank);
    for (int job = rg; job < 2 * T; job += RG) {   // (gate, token) jobs over the four warps
        const int t = job >> 1;
        const bool is_beta = job & 1;
        const float v = ab_one(a, sm.wab[is_beta], is_beta, t, lane, g.dt, g.sa);
        if (lane == 0) (is_beta ? sm.b : sm.g)[t] = v;
    }
    pdl_wait();
    stamp(a, 2, head * 4 + rank);

    // ---- every load of the previous kernels' outputs, issued together
    float xq[MAXT], xk[MAXT], xv[MAXT], zz[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * CL + g.lcq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * CL + g.lck] : 0.0f;
        xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * CL + g.lcv] : 0.0f;
        zz[t] = t < T && rg == 0 ? a.z[(size_t) t * value_dim + head * S + col] : 0.0f;
    }
    stamp(a, 3, head * 4 + rank);
    if (a.qkv_out != nullptr) {   // the raw channels at the full layout, for the commit
        const bool own_qk = rank == 0 && head < hm.nkl;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            if (own_qk) { a.qkv_out[(size_t) t * C + g.cq] = xq[t]; a.qkv_out[(size_t) t * C + g.ck] = xk[t]; }
            if (rg == 1) a.qkv_out[(size_t) t * C + g.cv] = xv[t];
        }
    }

    // ---- conv + SiLU of the head's q and k channels (L2-normalized) and of the block's v columns
    float yq[MAXT], yk[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        yq[t] = conv_silu<MAXT>(g.hq, g.wq, xq, t);
        yk[t] = conv_silu<MAXT>(g.hk, g.wk, xk, t);
        float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        if (rg == 1) {
            const float yv = conv_silu<MAXT>(g.hv, g.wv, xv, t);
            sm.v[t][lane] = yv;
            if (!a.save_delta) a.h[(size_t) t * C + g.cv] = yv;
        }
    }
    rec_sync<SUB>(rank);
    const bool write_qk = rank == 0 && head < hm.nkl;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk) {
            if (!a.save_delta) a.h[(size_t) t * C + g.cq] = yq[t];
            a.h[(size_t) t * C + g.ck] = yk[t];
        }
    }
    if (tid < T) {   // the gates, for the commit
        if (rank == 0) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1 && !a.save_delta) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    stamp(a, 4, head * 4 + rank);
    rec_sync<SUB>(rank);
    stamp(a, 5, head * 4 + rank);

    // ---- the recurrence: gdn_step_norm_multi_kernel's sums
    float wsum_t = 0.0f;   // lane t of warp 0: this rank's sum of squares of token t
    for (int t = 0; t < T; ++t) {
        const float gt = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(g.s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[0][rg][lane] = kv;
        rec_sync<SUB>(rank);
        const float kv_col =
            sm.red_kv[0][0][lane] + sm.red_kv[0][1][lane] + sm.red_kv[0][2][lane] + sm.red_kv[0][3][lane];
        const float delta = (sm.v[t][lane] - gt * kv_col) * sm.b[t];
        if (a.save_delta && rg == 0) a.h[(size_t) t * C + g.cv] = delta;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            g.s[r] = fmaf(gt, g.s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(g.s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[0][rg][lane] = o;
        rec_sync<SUB>(rank);
        if (rg == 0) {
            const float oc = (sm.red_o[0][0][lane] + sm.red_o[0][1][lane] + sm.red_o[0][2][lane] + sm.red_o[0][3][lane]) *
                             rsqrtf((float) S);
            const float sq_part = sq32(oc);
            sm.oc[t][lane] = oc;
            if (lane == t) wsum_t = sq_part;
        }
    }
    if (a.state_out != nullptr) group_out(a, gh, rank, tid, g);
    stamp(a, 6, head * 4 + rank);
    if (rg == 0 && lane < T) sm.wsum[lane][0] = wsum_t;
    __syncthreads();
    stamp(a, 7, head * 4 + rank);

    // ---- the gated RMS norm and the q8_1 of the output: one warp, one q8_1 block per token
    if (rg == 0) {
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ss = groups[0].wsum[t][0] + groups[1].wsum[t][0] +
                             groups[2].wsum[t][0] + groups[3].wsum[t][0];
            norm_q8(a, t, head, hm.nvl, rank, lane, sm.oc[t][lane], ss, g.gam, gate_sigmoid(zz[t]));
        }
    }
    stamp(a, 8, head * 4 + rank);
    stamp(a, 9, head * 4 + rank);
}

// One column group of a head in a block of its own (rec_split_kernel, rec_quad_kernel; SUB: 128 threads of a larger
// block on the group's named barrier): rec_block's conv, gates and recurrence, the raw output to a.o, with the same
// bits.  The gates one token per warp, alpha and beta from one load of the token's activations, the first issued
// before the wait on the rows; the SiLU divisions of every token interleaved (conv_silu_all), the q and k sums of
// squares of every token in one tree (warp_sums); one pass over the rows updates the state with token t and sums
// token t's output and token t+1's kv, so each token takes one barrier.
template<int MAXT, bool SUB = false>
__device__ __forceinline__ void split_block(const DecRecArgs& a, int T, int head, int rank, RecSmem& sm) {
    const int tid = threadIdx.x % S, rg = tid / 32, lane = tid % 32;
    stamp(a, 0, head * 4 + rank);
    const int col = rank * 32 + lane;
    const HeadMap hm = head_map(a, head);
    const int gh = hm.gh;
    const int value_dim = S * hm.nvl;
    const int C = a.C, CL = hm.cl;
    // In short windows, overlap part of the wider activation row with the state loads.
    constexpr int early = NJ == 10 && MAXT <= RG ? 4 : 0;
    GroupIn g;
    {
        float4 xa[NJ], xb[NJ];
        if constexpr (early > 0) {
            if (rg < T) ab_load<0, early>(a, rg, lane, xa, xb);
        }
        group_in<(MAXT > 1)>(a, hm, head, rank, tid, sm, g);
        stamp(a, 1, head * 4 + rank);
        if (rg < T) ab_load<early>(a, rg, lane, xa, xb);
        asm volatile("cp.async.wait_all;" ::: "memory");
        rec_sync<SUB>(rank);
        for (int t = rg; t < T; t += RG) {
            if (t != rg) ab_load(a, t, lane, xa, xb);
            float al, be;
            ab_pair(sm.wab, lane, xa, xb, g.dt, g.sa, al, be);
            if (lane == 0) { sm.g[t] = al; sm.b[t] = be; }
        }
    }
    pdl_wait();
    stamp(a, 2, head * 4 + rank);

    float xq[MAXT], xk[MAXT], xv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * CL + g.lcq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * CL + g.lck] : 0.0f;
        xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * CL + g.lcv] : 0.0f;
    }
    stamp(a, 3, head * 4 + rank);
    if (a.qkv_out != nullptr) {
        const bool own_qk = rank == 0 && head < hm.nkl;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            if (own_qk) { a.qkv_out[(size_t) t * C + g.cq] = xq[t]; a.qkv_out[(size_t) t * C + g.ck] = xk[t]; }
            if (rg == 1) a.qkv_out[(size_t) t * C + g.cv] = xv[t];
        }
    }

    float yq[MAXT], yk[MAXT], sqk[2 * MAXT];   // sqk: q's sum of squares of token t at t, k's at MAXT + t
    conv_silu_all<MAXT>(g.hq, g.wq, xq, T, yq);
    conv_silu_all<MAXT>(g.hk, g.wk, xk, T, yk);
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        sqk[t] = yq[t] * yq[t];
        sqk[MAXT + t] = yk[t] * yk[t];
    }
    {
        constexpr int per = 32 / (2 * MAXT);   // lanes per value
        const float total = warp_sums(sqk, lane);
        const int m = lane / per;
        if (lane % per == 0 && m % MAXT < T) sm.part[m / MAXT][m % MAXT][rg] = total;
    }
    if (rg == 1) {
        float yv[MAXT];
        conv_silu_all<MAXT>(g.hv, g.wv, xv, T, yv);
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            sm.v[t][lane] = yv[t];
            if (!a.save_delta) a.h[(size_t) t * C + g.cv] = yv[t];
        }
    }
    rec_sync<SUB>(rank);
    const bool write_qk = rank == 0 && head < hm.nkl;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk) {
            if (!a.save_delta) a.h[(size_t) t * C + g.cq] = yq[t];
            a.h[(size_t) t * C + g.ck] = yk[t];
        }
    }
    if (tid < T) {
        if (rank == 0) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1 && !a.save_delta) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    stamp(a, 4, head * 4 + rank);
    __syncwarp();   // each warp reads only the keys written by its own lanes
    stamp(a, 5, head * 4 + rank);

    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(g.s[r], sm.kn[0][rg * RPG + r], kv);
    sm.red_kv[0][rg][lane] = kv;
    rec_sync<SUB>(rank);
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = __expf(sm.g[t]);
        const float kv_col =
            sm.red_kv[p][0][lane] + sm.red_kv[p][1][lane] + sm.red_kv[p][2][lane] + sm.red_kv[p][3][lane];
        const float delta = (sm.v[t][lane] - gt * kv_col) * sm.b[t];
        if (a.save_delta && rg == 0) a.h[(size_t) t * C + g.cv] = delta;
        float o = 0.0f, kv_next = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            g.s[r] = fmaf(gt, g.s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(g.s[r], sm.qn[t][rg * RPG + r], o);
            if (t + 1 < T) kv_next = fmaf(g.s[r], sm.kn[t + 1][rg * RPG + r], kv_next);
        }
        sm.red_o[p][rg][lane] = o;
        if (t + 1 < T) sm.red_kv[p ^ 1][rg][lane] = kv_next;
        rec_sync<SUB>(rank);
        if (rg == 0)
            a.o[(size_t) t * value_dim + head * S + col] =
                (sm.red_o[p][0][lane] + sm.red_o[p][1][lane] + sm.red_o[p][2][lane] + sm.red_o[p][3][lane]) *
                rsqrtf((float) S);
    }
    if (a.state_out != nullptr) group_out(a, gh, rank, tid, g);
    stamp(a, 6, head * 4 + rank);
}

template<int MAXT>
__global__ void __launch_bounds__(4 * S) rec_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char rec_storage[];
    RecSmem* groups = reinterpret_cast<RecSmem*>(rec_storage);
    const int rank = threadIdx.x / S;
    rec_block<MAXT, true>(a, T, blockIdx.x, rank, groups[rank], groups);
}

template<int MAXT>
__global__ void __launch_bounds__(S) rec_split_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem sm;
    split_block<MAXT>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm);
}

// The launch's arguments moved to the segment of row `r`.
__device__ __forceinline__ DecRecArgs seg_args(DecRecArgs a, const SegRow& r, size_t state_off) {
    const size_t vd = (size_t) S * a.h_v, r0 = (size_t) r.row0;
    a.state = r.gdn + state_off;
    a.qkv += r0 * a.C; a.x += r0 * a.n_embd; a.z += r0 * vd; a.h += r0 * a.C;
    a.gate += r0 * a.h_v; a.beta += r0 * a.h_v;
    if (a.y) a.y += r0 * vd;
    if (a.o) a.o += r0 * vd;
    if (a.done) a.done += r0 * a.h_v;
    a.yq = static_cast<char*>(a.yq) + r0 * (vd / 32) * sizeof(Q81);
    return a;
}

// One block per segment row and value head; only each segment's first row computes.
template<int MAXT>
__global__ void __launch_bounds__(4 * S) rec_seg_kernel(const DecRecArgs a0, const SegRow* rows,
                                                       size_t state_off) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    extern __shared__ __align__(16) unsigned char rec_storage[];
    RecSmem* groups = reinterpret_cast<RecSmem*>(rec_storage);
    const int rank = threadIdx.x / S;
    rec_block<MAXT, true>(seg_args(a0, r, state_off), r.n, blockIdx.x, rank, groups[rank], groups);
}

// token t of value head `head`, one warp: the head's four 32-value sums of squares of a.o (sq32's tree, in one
// warp_sums) added in rank order, the gates' sigmoids by div_fast, then norm_q8 per rank
__device__ __forceinline__ void norm_token(const DecRecArgs& a, int t, int head, int nvl, int lane) {
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], z[4], sq[4], sig[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        oc[r] = __ldcg(a.o + base + 32 * r);
        z[r] = a.z[base + 32 * r];
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) sq[r] = oc[r] * oc[r];
    const float tot = warp_sums(sq, lane);   // rank r's at lanes 8 r .. 8 r + 7
    const float ss = __shfl_sync(0xffffffffu, tot, 0) + __shfl_sync(0xffffffffu, tot, 8) +
                     __shfl_sync(0xffffffffu, tot, 16) + __shfl_sync(0xffffffffu, tot, 24);
    bool ok = true;
#pragma unroll
    for (int r = 0; r < 4; ++r) sig[r] = div_fast(1.0f, 1.0f + __expf(-z[r]), ok);
    if (!ok) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sig[r] = gate_sigmoid(z[r]);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], sig[r]);
}

// one warp per (token, value head)
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    norm_token(a, w / nvl, w % nvl, nvl, lane);
}

// The last block's share of the head's norm: rank `rank`'s q8_1 block of every token, one warp of the block's four
// (rec_norm_kernel's operations, every token at once).  The tokens' sums of squares (sq32's tree, in one warp_sums) go
// through shared memory to the head's total in rank order; the gates' sigmoids by div_fast; norm_q8's sum tree by
// warp_sums and its maximum by another tree (a maximum is exact).
template<int MAXT>
__device__ __forceinline__ void norm_rank(const DecRecArgs& a, int T, int head, int nvl, int rank, int lane,
                                          RecSmem& sm) {
    constexpr int per = 32 / MAXT;   // lanes per token in the trees
    const int value_dim = S * nvl, col = rank * 32 + lane;
    const float gam = a.gamma[col];
    float oc[MAXT], z[MAXT], v[MAXT], sig[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        const size_t i = (size_t) t * value_dim + head * S + col;
        oc[t] = t < T ? __ldcg(a.o + i) : 0.0f;
        z[t] = t < T ? a.z[i] : 0.0f;
        v[t] = oc[t] * oc[t];
    }
    {
        const float tot = warp_sums(v, lane);
        if (lane % per == 0 && lane / per < T) sm.wsum[lane / per][rank] = tot;
    }
    bool ok = true;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        bool ok_t = true;
        sig[t] = div_fast(1.0f, 1.0f + __expf(-z[t]), ok_t);
        ok &= ok_t | (t >= T);
    }
    if (!ok) {
#pragma unroll
        for (int t = 0; t < MAXT; ++t) sig[t] = gate_sigmoid(z[t]);
    }
    __syncthreads();
    float yv[MAXT], amax[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
        const float scale = rsqrtf(ss / (float) S + a.eps);
        yv[t] = t < T ? oc[t] * scale * gam * sig[t] : 0.0f;
        if (a.y && t < T) a.y[(size_t) t * value_dim + head * S + col] = yv[t];
        amax[t] = fabsf(yv[t]);
        v[t] = yv[t];
    }
    const float tmax = warp_sums<MAXT, true>(amax, lane), tsum = warp_sums(v, lane);
    Q81* blk = reinterpret_cast<Q81*>(a.yq) + head * (S / 32) + rank;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        const float am = __shfl_sync(0xffffffffu, tmax, t * per);
        if (t < T)
            blk[(size_t) t * (value_dim / 32)].qs[lane] = q8_1_quant_fm(yv[t], q8_1_finite(div_approx_ftz(am, 127.0f)), am);
    }
    if (lane % per == 0 && lane / per < T)
        blk[(size_t) (lane / per) * (value_dim / 32)].ds = q8_1_ds(q8_1_finite(div_approx_ftz(tmax, 127.0f)), tsum);
}

// One block per value head and column group, rec_split_kernel's work; the head's last block to finish then
// normalizes the head's tokens, one warp per rank (norm_rank).  a.done[head] counts the finished blocks and is left
// zero.
template<int MAXT>
__device__ __forceinline__ void quad_block(const DecRecArgs& a, int T, RecSmem& sm) {
    const int head = blockIdx.x / 4;
    split_block<MAXT>(a, T, head, blockIdx.x % 4, sm);
    // Publish all columns through the leader. The last arrival acquires the other groups' stores.
    __syncthreads();
    bool last = false;
    if (threadIdx.x == 0) {
        unsigned prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(a.done + head) : "memory");
        last = prev == 3u;
        if (last) a.done[head] = 0u;
    }
    if (!__syncthreads_or(last)) return;
    stamp(a, 7, blockIdx.x);
    norm_rank<MAXT>(a, T, head, a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v, threadIdx.x / 32, threadIdx.x % 32, sm);
    stamp(a, 8, blockIdx.x);
}

template<int T>
__global__ void __launch_bounds__(S) rec_quad_kernel(const DecRecArgs a) {
    // The butterflies need a power of two, but the recurrence can use the exact window.
    constexpr int MAXT = T <= 2 ? T : T <= 4 ? 4 : 8;
    __shared__ RecSmem sm;
    quad_block<MAXT>(a, T, sm);
}

// rec_quad_kernel for every segment, blockIdx.y the row whose segment it computes (only a segment's first row).  A
// segment's length is known only on the device: each takes the narrowest butterflies that hold it.
template<int MAXT>
__global__ void __launch_bounds__(S) rec_quad_seg_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ RecSmem sm;
    const DecRecArgs a = seg_args(a0, r, state_off);
    if constexpr (MAXT > 4) {
        if (r.n > 4) { quad_block<8>(a, r.n, sm); return; }
    }
    if constexpr (MAXT > 2) {
        if (r.n > 2) { quad_block<4>(a, r.n, sm); return; }
    }
    if constexpr (MAXT > 1) {
        if (r.n > 1) { quad_block<2>(a, r.n, sm); return; }
    }
    quad_block<1>(a, 1, sm);
}

}  // namespace

#ifndef FZ_DEV_ONLY   // the peer mixer includes the device stage without these host entry points
// the launch's value heads under the head map; -1 when the map is out of range
static int mapped_heads(const DecRecArgs& a) {
    if (a.nk == 0) return a.h_v;
    if (a.nk < 0 || a.k0 < 0 || a.k0 + a.nk > a.h_k) return -1;
    return a.nk * (a.h_v / a.h_k);
}

// the current device's SM count, 0 if unknown
static int device_sm_count() {
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (known[dev] == 0 && cudaDeviceGetAttribute(&known[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        known[dev] = -1;
    }
    return known[dev] > 0 ? known[dev] : 0;
}

template<typename Kernel, typename... Args>
static void launch_head(Kernel kernel, dim3 grid, cudaStream_t stream, Args... args) {
    constexpr size_t bytes = 4 * sizeof(RecSmem);
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
    if (e != cudaSuccess) {
        qwada::log::error("qwada", "dec_gdn_rec: shared memory: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    launch_pdl(kernel, grid, dim3(4 * S), bytes, stream, args...);
}

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || a.n_embd != 32 * 8 * NJ || a.h_k <= 0 || a.h_v % a.h_k != 0 ||
        mapped_heads(a) < 1 || (a.state_out != nullptr && (n_tok != 1 || a.state_out != a.state || a.nk != 0))) {
        qwada::log::error("qwada", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) mapped_heads(a));
    const cudaStream_t s = (cudaStream_t) stream;
    // a block per column group for a window of several tokens, or when a head's four blocks fit in one wave
    if (a.o != nullptr && a.done != nullptr && (n_tok > 1 || 4 * (int) grid.x <= device_sm_count())) {
        const dim3 qgrid(grid.x * 4), block(S);
        static void (*const by_width[])(DecRecArgs) = {
            rec_quad_kernel<1>, rec_quad_kernel<2>, rec_quad_kernel<3>, rec_quad_kernel<4>,
            rec_quad_kernel<5>, rec_quad_kernel<6>, rec_quad_kernel<7>, rec_quad_kernel<8>,
        };
        static_assert(sizeof(by_width) / sizeof(*by_width) == kDecMaxT);
        launch_pdl(by_width[n_tok - 1], qgrid, block, 0, s, a);
    } else if (n_tok <= 2) launch_head(rec_kernel<2>, grid, s, a, n_tok);
    else if (n_tok <= 4) launch_head(rec_kernel<4>, grid, s, a, n_tok);
    else launch_head(rec_kernel<kDecMaxT>, grid, s, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || !rows || a.n_embd != 32 * 8 * NJ || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0 || a.state_out != nullptr) {
        qwada::log::error("qwada", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) n_rows);
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.o != nullptr && a.done != nullptr) {
        const dim3 qgrid(grid.x * 4, grid.y), block(S);
        if (max_n <= 1) launch_pdl(rec_quad_seg_kernel<1>, qgrid, block, 0, s, a, rows, state_off);
        else if (max_n <= 2) launch_pdl(rec_quad_seg_kernel<2>, qgrid, block, 0, s, a, rows, state_off);
        else if (max_n <= 4) launch_pdl(rec_quad_seg_kernel<4>, qgrid, block, 0, s, a, rows, state_off);
        else launch_pdl(rec_quad_seg_kernel<kDecMaxT>, qgrid, block, 0, s, a, rows, state_off);
    } else if (max_n <= 2) launch_head(rec_seg_kernel<2>, grid, s, a, rows, state_off);
    else if (max_n <= 4) launch_head(rec_seg_kernel<4>, grid, s, a, rows, state_off);
    else launch_head(rec_seg_kernel<kDecMaxT>, grid, s, a, rows, state_off);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "dec_gdn_rec_seg: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || a.n_embd != 32 * 8 * NJ || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1 || (a.state_out != nullptr && (n_tok != 1 || a.state_out != a.state || a.nk != 0))) {
        qwada::log::error("qwada", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok <= 2) launch_pdl(rec_split_kernel<2>, grid, block, 0, s, a, n_tok);
    else if (n_tok <= 4) launch_pdl(rec_split_kernel<4>, grid, block, 0, s, a, n_tok);
    else launch_pdl(rec_split_kernel<kDecMaxT>, grid, block, 0, s, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}

#endif
}  // namespace Q4_NS
