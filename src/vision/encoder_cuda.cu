// src/vision/encoder_cuda.cu - see qwada/vision/encoder_cuda.hpp.
#include "qwada/vision/encoder_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "products.hpp"
#include "vision_kernels.cuh"

namespace qwada::vision {

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) { fail(std::string(#x) + ": " + cudaGetErrorString(e_)); return false; } \
    } while (0)
#define CB(x)                                                                                    \
    do {                                                                                         \
        cublasStatus_t s_ = (x);                                                                 \
        if (s_ != CUBLAS_STATUS_SUCCESS) { fail(std::string(#x) + " failed: " + std::to_string((int) s_)); return false; } \
    } while (0)

namespace {
__global__ void probe_kernel(int*) {}
}  // namespace

bool probe_device(std::string& err) {
    probe_kernel<<<1, 1>>>(nullptr);
    const cudaError_t launched = cudaGetLastError();     // a cubin this card lacks is reported by the launch
    const cudaError_t e = launched == cudaSuccess ? cudaDeviceSynchronize() : launched;
    if (e != cudaSuccess) {
        err = cudaGetErrorString(e);
        (void) cudaGetLastError();                       // leave the error state clean for whatever tries next
        return false;
    }
    return true;
}

namespace {
constexpr int E = 1152, F = 4304, H = 16, D = 72;

constexpr size_t kAlign = 256;
constexpr int kGroup = 8192;   // the MLP's rows at a time: what passes between its products stays in the cache
// the product library's scratch: a fixed size, so the algorithm choice never depends on where the arena sits
constexpr size_t kBlasWorkspace = 32u << 20;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

}  // namespace

struct CudaEncoder::Impl {
    // byte offsets of the tensors inside the weight image (host copy and device region share the layout)
    struct LayerOff {
        size_t ln1w, ln1b, ln2w, ln2b, bqkv, bo, bup, bdown, wqkv, wo, wup, wdown;
    };
    struct Layer {
        float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown;
        __nv_bfloat16 *wqkv, *wo, *wup, *wdown;
    };
    int layers = 0, proj = 0, nmax = 0;
    float eps = 1e-6f;
    cudaStream_t stream = nullptr, up_stream = nullptr;
    std::vector<cudaEvent_t> arrived;   // the weights a stage reads are on the device: embedding, each layer, merger
    cudaEvent_t passed = nullptr;       // the stage whose weights are done with
    cublasHandle_t blas = nullptr;
    std::string err;
    // weight image
    uint8_t* image = nullptr;
    bool image_pinned = false;
    size_t wbytes = 0;
    size_t o_wpatch = 0, o_wframe[2] = {}, o_bpatch = 0, o_pos = 0, o_postw = 0, o_postb = 0, o_bm0 = 0, o_bm2 = 0, o_wm0 = 0, o_wm2 = 0;
    std::vector<LayerOff> LO;
    // placement
    uint8_t* arena = nullptr;
    size_t arena_size = 0;
    std::vector<Layer> L;
    float *wpatch = nullptr, *wframe[2] = {};   // a still picture's (the two frames' sum), and each frame's
    float *bpatch = nullptr, *pos = nullptr, *postw = nullptr, *postb = nullptr, *bm0 = nullptr, *bm2 = nullptr;
    __nv_bfloat16 *wm0 = nullptr, *wm2 = nullptr;
    // work buffers for nmax patches; `mid` for a group of them
    float *x = nullptr, *rope = nullptr;
    __nv_bfloat16 *act = nullptr, *mid = nullptr;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;
    float *d_patches = nullptr, *d_out = nullptr;   // in the place of q, k, v: before the first layer and after the last
    Products prod;

    void fail(const std::string& s) { err = s; }
    ~Impl() {
        release_image();
        if (blas) cublasDestroy(blas);
        for (cudaEvent_t ev : arrived) cudaEventDestroy(ev);
        if (passed) cudaEventDestroy(passed);
        if (up_stream) cudaStreamDestroy(up_stream);
        if (stream) cudaStreamDestroy(stream);
    }
    void release_image() {
        if (!image) return;
        if (image_pinned) cudaFreeHost(image);
        else std::free(image);
        image = nullptr;
    }

    // the work buffers' sizes for N patches, in placement order
    struct Work {
        size_t x, act, mid, rope, head, scratch, blas;
        size_t total() const { return x + act + mid + rope + 3 * head + scratch + blas; }
    };
    Work work(size_t N) const {
        const size_t G = std::min<size_t>(N, kGroup), others = std::max(N * 768 * 4, N / 4 * (size_t) proj * 4);
        return {up(N * E * 4), up(N * E * 2), up(G * F * 2), up(N * 36 * 2 * 4), std::max(up(N * E * 2), up(others / 3 + 1)),
                up(Products::scratch_bytes(std::max(G, N))), kBlasWorkspace};
    }

    // Y[M][N] = X[M][K] . W[N][K]^T, added to Y with `add`
    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K, bool add) {
        const float one = 1.f, beta = add ? 1.f : 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &beta, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    bool create(std::string& e) {
        if (stream) return true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&up_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&passed, cudaEventDisableTiming) != cudaSuccess || cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            e = "cannot create the encoder's stream and product handle";
            return false;
        }
        return true;
    }

    bool stage(const Mmproj& m, bool pinned, std::string& e) {
        const Hparams& h = m.hp();
        if (h.embd != E || h.heads != H || h.ffn != F || h.patch != 16 || h.merge != 2 || h.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;   // in the order the stages read them
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch = take((size_t) E * 768 * 4);
        for (size_t& o : o_wframe) o = take((size_t) E * 768 * 4);
        o_bpatch = take((size_t) E * 4);
        o_pos = take((size_t) E * 2304 * 4);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        o_postw = take((size_t) E * 4);
        o_postb = take((size_t) E * 4);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        wbytes = cur;
        release_image();
        if (pinned) {
            if (cudaHostAlloc((void**) &image, wbytes, cudaHostAllocDefault) != cudaSuccess) { e = "cannot pin the encoder weights"; return false; }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            if (!image) { e = "out of memory"; return false; }
        }
        std::memset(image, 0, wbytes);
        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) count * esize);
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
        auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
        {
            const auto* w0 = m.need("v.patch_embd.weight", 0, (int64_t) E * 768, er);
            const auto* w1 = m.need("v.patch_embd.weight.1", 0, (int64_t) E * 768, er);
            if (w0 && w1) {
                float* w = (float*) (image + o_wpatch);
                for (size_t i = 0; i < (size_t) E * 768; ++i) w[i] = ((const float*) w0->data)[i] + ((const float*) w1->data)[i];
                std::memcpy(image + o_wframe[0], w0->data, (size_t) E * 768 * 4);
                std::memcpy(image + o_wframe[1], w1->data, (size_t) E * 768 * 4);
            } else ok = false;
        }
        f32(o_bpatch, "v.patch_embd.bias", E);
        f32(o_pos, "v.position_embd.weight", (int64_t) E * 2304);
        f32(o_postw, "v.post_ln.weight", E);
        f32(o_postb, "v.post_ln.bias", E);
        f32(o_bm0, "mm.0.bias", 4 * E);
        f32(o_bm2, "mm.2.bias", proj);
        b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
        b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
            const auto* wq = m.need(p + "attn_qkv.weight", 30, (int64_t) 3 * E * E, er);
            const auto* bq = m.need(p + "attn_qkv.bias", 0, 3 * E, er);
            if (!wq || !bq) { ok = false; break; }
            for (int c = 0; c < 3 * E; ++c) {
                std::memcpy(image + y.wqkv + (size_t) c * E * 2, (const uint16_t*) wq->data + (size_t) qkv_column(c) * E, E * 2);
                ((float*) (image + y.bqkv))[c] = ((const float*) bq->data)[qkv_column(c)];
            }
            f32(y.bo, p + "attn_out.bias", E);
            f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

    size_t arena_bytes(int max_tokens) const { return wbytes + work((size_t) max_tokens * 4).total(); }

    bool attach(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (!image) { e = "the encoder weights are not staged"; return false; }
        if (!create(e)) return false;
        nmax = max_tokens * 4;
        const Work w = work((size_t) nmax);
        if (bytes < wbytes + w.total()) { e = "the encoder's device region is too small"; return false; }
        arena = (uint8_t*) base;
        arena_size = bytes;
        auto at = [&](size_t off) { return arena + off; };
        for (int f = 0; f < 2; ++f) wframe[f] = (float*) at(o_wframe[f]);
        wpatch = (float*) at(o_wpatch); bpatch = (float*) at(o_bpatch); pos = (float*) at(o_pos);
        postw = (float*) at(o_postw); postb = (float*) at(o_postb); bm0 = (float*) at(o_bm0); bm2 = (float*) at(o_bm2);
        wm0 = (__nv_bfloat16*) at(o_wm0); wm2 = (__nv_bfloat16*) at(o_wm2);
        L.resize(layers);
        for (int l = 0; l < layers; ++l) {
            const LayerOff& o = LO[l];
            Layer& y = L[l];
            y.ln1w = (float*) at(o.ln1w); y.ln1b = (float*) at(o.ln1b); y.ln2w = (float*) at(o.ln2w); y.ln2b = (float*) at(o.ln2b);
            y.bqkv = (float*) at(o.bqkv); y.bo = (float*) at(o.bo); y.bup = (float*) at(o.bup); y.bdown = (float*) at(o.bdown);
            y.wqkv = (__nv_bfloat16*) at(o.wqkv); y.wo = (__nv_bfloat16*) at(o.wo);
            y.wup = (__nv_bfloat16*) at(o.wup); y.wdown = (__nv_bfloat16*) at(o.wdown);
        }
        size_t cur = wbytes;
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        x = (float*) next(w.x); act = (__nv_bfloat16*) next(w.act); mid = (__nv_bfloat16*) next(w.mid); rope = (float*) next(w.rope);
        qh = (__half*) next(w.head); kh = (__half*) next(w.head); vh = (__half*) next(w.head);
        d_patches = d_out = (float*) qh;
        prod = {stream, blas, (float*) next(w.scratch)};
        uint8_t* ws = next(w.blas);
        CB(cublasSetWorkspace(blas, ws, w.blas));
        while (arrived.size() < (size_t) layers + 2) {
            cudaEvent_t ev = nullptr;
            CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            arrived.push_back(ev);
        }
        for (int s = 0; s < layers + 2; ++s) {
            CK(cudaMemcpyAsync(arena + stage_begin(s), image + stage_begin(s), stage_begin(s + 1) - stage_begin(s),
                               cudaMemcpyHostToDevice, up_stream));
            CK(cudaEventRecord(arrived[s], up_stream));
        }
        return true;
    }

    // where the weights of stage `s` start: 0 the embedding, 1.. the layers, then the merger
    size_t stage_begin(int s) const { return s == 0 ? 0 : s <= layers ? LO[s - 1].ln1w : s == layers + 1 ? o_postw : wbytes; }

    void detach() {
        if (up_stream) cudaStreamSynchronize(up_stream);
        if (stream) cudaStreamSynchronize(stream);
        arena = nullptr;
        arena_size = 0;
        nmax = 0;
    }

    bool init(const Mmproj& m, int max_tokens, std::string& e) {
        if (!stage(m, false, e)) return false;
        void* base = nullptr;
        const size_t bytes = arena_bytes(max_tokens);
        if (cudaMalloc(&base, bytes) != cudaSuccess) { e = "out of device memory"; return false; }
        own = base;
        if (!attach(base, bytes, max_tokens, e)) { if (e.empty()) e = err; return false; }
        CK(cudaStreamSynchronize(up_stream));
        release_image();   // the weights are on the device
        return true;
    }
    void* own = nullptr;   // the arena `init` allocated

    bool run(const Image& canvas, std::vector<float>& out, const TapFn& tap, const CudaEncoder::PassedFn& on_passed,
             const CudaEncoder::BetweenFn& between) {
        const int patches = canvas.w / 16 * (canvas.h / 16), pictures = std::max(canvas.pairs, 1), at_once = per_pass(patches, pictures);
        const size_t bytes = (size_t) patches * 768 * (canvas.pairs > 0 ? 2 : 1);   // of a picture or a frame pair
        if (patches < 4 || patches % 4 != 0 || patches * at_once > nmax || canvas.rgb.size() != bytes * (size_t) pictures) {
            fail("image outside the sized range");
            return false;
        }
        out.resize((size_t) patches / 4 * (size_t) pictures * (size_t) proj);
        for (int i = 0; i < pictures; i += at_once) {
            const int count = std::min(at_once, pictures - i);
            CudaEncoder::BetweenFn part;
            if (between) part = [&](double done) { return between((i + done * count) / pictures); };
            if (!pass(canvas, canvas.rgb.data() + (size_t) i * bytes, bytes * (size_t) count, count,
                      out.data() + (size_t) i * (size_t) (patches / 4) * (size_t) proj, tap,
                      i + count == pictures ? on_passed : CudaEncoder::PassedFn(), part))
                return false;
        }
        if (tap) tap("out", out.data(), out.size());
        return true;
    }

    // pictures of n patches each that go through the layers together
    static int per_pass(int n, int pictures) { return std::max(1, std::min(pictures, kGroup / std::max(n, 1))); }

    // `count` pictures or frame pairs of the canvas's size, each attending to itself only
    bool pass(const Image& canvas, const uint8_t* rgb, size_t bytes, int count, float* out, const TapFn& tap,
              const CudaEncoder::PassedFn& on_passed, const CudaEncoder::BetweenFn& between) {
        const int gx = canvas.w / 16, gy = canvas.h / 16, each = gx * gy, n = each * count, m = n / 4;
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> h(count);
            if (!bf) CK(cudaMemcpy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            else {
                std::vector<__nv_bfloat16> b(count);
                CK(cudaMemcpy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i) h[i] = __bfloat162float(b[i]);
            }
            tap(name, h.data(), count);
            return true;
        };
        // between two stages: the next one waits for its weights, and the caller hears that the last one's are done with
        const auto enter = [&](int s) -> bool {
            if (s > 0 && on_passed) {
                CK(cudaEventRecord(passed, stream));
                if (!on_passed(stage_begin(s), passed)) { fail("the caller stopped the encoder"); return false; }
            }
            if (s > 0 && s < layers + 2 && between) {
                CK(cudaStreamSynchronize(stream));
                if (!between((double) s / (layers + 2))) { fail("the caller stopped the encoder"); return false; }
            }
            if (s < layers + 2) CK(cudaStreamWaitEvent(stream, arrived[s], 0));
            return true;
        };
        const auto did = [&](bool ok) {
            if (!ok) fail("a product of the encoder failed");
            return ok;
        };
        CK(cudaMemcpyAsync(act, rgb, bytes, cudaMemcpyHostToDevice, stream));
        const int frames = canvas.pairs > 0 ? 2 : 1;
        for (int i = 0; i < count; ++i)
            for (int f = 0; f < frames; ++f)
                launch_patches((const uint8_t*) act + (size_t) (i * frames + f) * each * 768,
                               d_patches + ((size_t) f * n + (size_t) i * each) * 768, each, gx, stream);
        if (!enter(0)) return false;
        for (int f = 0; f < frames; ++f)
            if (!gemm_f32(d_patches + (size_t) f * n * 768, frames == 1 ? wpatch : wframe[f], x, n, E, 768, f > 0)) return false;
        for (int i = 0; i < count; ++i) {
            launch_embed_finish(x + (size_t) i * each * E, bpatch, pos, each, gx, gy, stream);
            launch_rope_table(rope + (size_t) i * each * 72, each, gx, stream);
        }
        if (!host_tap("embed", x, (size_t) n * E, false)) return false;
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            if (!enter(1 + l)) return false;
            launch_layernorm(x, y.ln1w, y.ln1b, act, n, eps, stream);
            if (!did(prod.qkv(act, y.wqkv, y.bqkv, rope, qh, kh, vh, n, 0, n))) return false;
            launch_attention(qh, kh, vh, act, each, count, scale_log2, stream);
            if (!did(prod.residual(act, y.wo, y.bo, x, n, E, E))) return false;
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            launch_layernorm(x, y.ln2w, y.ln2b, act, n, eps, stream);
            for (int at = 0; at < n; at += kGroup) {
                const int rows = std::min(kGroup, n - at);
                if (!did(prod.gelu(act + (size_t) at * E, y.wup, y.bup, mid, rows, F, E) &&
                         prod.residual(mid, y.wdown, y.bdown, x + (size_t) at * E, rows, E, F)))
                    return false;
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        if (!enter(layers + 1)) return false;
        launch_layernorm(x, postw, postb, act, n, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
        __nv_bfloat16* merged = (__nv_bfloat16*) x;   // the residual stream is done with
        if (!did(prod.gelu(act, wm0, bm0, merged, m, 4 * E, 4 * E) && prod.plain(merged, wm2, bm2, d_out, m, proj, 4 * E))) return false;
        if (!enter(layers + 2)) return false;
        CK(cudaMemcpyAsync(out, d_out, (size_t) m * proj * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        return true;
    }
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() {
    if (impl_->own) { impl_->detach(); cudaFree(impl_->own); }
}

bool CudaEncoder::init(const Mmproj& mp, int max_tokens, std::string& err) {
    if (impl_->init(mp, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

bool CudaEncoder::encode(const Image& canvas, std::vector<float>& out, const TapFn& tap, const PassedFn& passed,
                         const BetweenFn& between) {
    return impl_->run(canvas, out, tap, passed, between);
}

bool CudaEncoder::stage(const Mmproj& mp, bool pinned, std::string& err) { return impl_->stage(mp, pinned, err); }
bool CudaEncoder::create(std::string& err) { return impl_->create(err); }
size_t CudaEncoder::weights_bytes() const { return impl_->wbytes; }
int CudaEncoder::pass_tokens(const Image& canvas) {
    const int n = canvas.w / 16 * (canvas.h / 16);
    return n / 4 * Impl::per_pass(n, std::max(canvas.pairs, 1));
}
size_t CudaEncoder::arena_bytes(int max_tokens) const { return impl_->arena_bytes(max_tokens); }
bool CudaEncoder::attach(void* arena, size_t bytes, int max_tokens, std::string& err) {
    if (impl_->attach(arena, bytes, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}
void CudaEncoder::detach() { impl_->detach(); }
size_t CudaEncoder::device_bytes() const { return impl_->arena_size; }
std::string CudaEncoder::last_error() const { return impl_->err; }

}  // namespace qwada::vision
