#include "glimmer_prefill.h"

#include <algorithm>
#include <cstdio>

#ifdef GLIMMER_MLX_QUEUE
#include <mlx/backend/metal/device.h>
#include <mlx/stream.h>
#endif

extern "C" void *glimmer_prefill_mlx_command_queue(void) {
#ifdef GLIMMER_MLX_QUEUE
    using namespace mlx::core;
    try {
        const auto stream = default_stream(Device(Device::gpu));
        void *raw = metal::get_command_encoder(stream).get_command_buffer();
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)raw;
        return (__bridge void *)buffer.commandQueue;
    } catch (...) {
        return nullptr;
    }
#else
    return nullptr;
#endif
}

namespace {

void release_bindings(LamqMetalContext *ctx) {
    // The shared core deliberately keeps file residency across suspension. Here
    // the last prefilling caller may also be the last owner of a mapped file.
    for (const auto &range : ctx->mapped_static) {
        ctx->remove_resident_file(range.buf);
        ctx->remove_resident_static(range.buf);
    }
    ctx->mapped_static.clear();
    ctx->mapped_static_cache.clear();
    ctx->suspend_residency();
    if (@available(macOS 26.0, *)) {
        if (ctx->res_file_requested) {
            auto files = (id<MTLResidencySet>)ctx->res_file_obj;
            [(id<MTL4CommandQueue>)ctx->queue4_obj removeResidencySet:files];
            [files endResidency];
            ctx->res_file_requested = false;
        }
    }
}

struct ScopedBindings {
    LamqMetalContext *ctx;
    bool session;
    ~ScopedBindings() {
        if (session) ctx->clear_dynamic_maps();
        else release_bindings(ctx);
    }
};

LamqBufRef activation(LamqMetalContext *ctx, const GlimmerActivation &a) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)a.metal;
    if (buf && buf.device == ctx->device) {
        const uintptr_t off = a.view.ptr - (uintptr_t)buf.contents;
        if (off <= buf.length && a.view.nbytes <= buf.length - off) {
            ctx->ensure_resident_dynamic(buf);
            return {buf, off, a.view.nbytes};
        }
    }
    return ctx->wrap(a.view, true);
}

struct Weights {
    LamqBufRef w, a, b;
    bool bind(LamqMetalContext *ctx, const GlimmerProjection &proj) {
        const auto mask = proj.cfg.file_mask;
        w = ctx->wrap(proj.weights, false, mask & 1);
        a = ctx->wrap(proj.first, false, mask & 2);
        b = ctx->wrap(proj.second, false, mask & 4);
        return w.buf && a.buf && b.buf;
    }
};

// Same field order as Params in glimmer_prefill_int8.metal.
struct Params {
    uint32_t m, k, din, dout;
    uint32_t start, width, kind, flags;
    uint32_t row0, total_k, k0;
};

constexpr size_t kScratchLimit = 19988480;
constexpr uint32_t kMaxRows = 512;

bool valid(const GlimmerProjection &proj) {
    const auto &[c, w, a, b] = proj;
    if (!w.ptr || !a.ptr || !b.ptr) return false;
    // The maximum possible dot product must fit in signed int32.
    if (!c.m || !c.din || !c.dout || c.din > c.k || c.dout > c.n ||
        c.k > 131072 || (c.k % 64) || c.n > (1u << 20)) return false;
    const uint64_t elems = uint64_t(c.k) * c.n;
    if (c.kind >= 32) {
        return c.kind <= 64 && !(c.kind % 8) && !(c.k % 128) && !(c.n % 128) &&
               w.nbytes == elems * c.kind / 128 &&
               a.nbytes == c.k * (c.suh_is_f32 ? 4u : 2u) &&
               b.nbytes == c.n * (c.svh_is_f32 ? 4u : 2u);
    }
    const bool zp = c.kind == GLIMMER_PREFILL_ZP16;
    return c.din == c.k && c.dout == c.n && (zp || (c.kind >= 4 && c.kind <= 6)) &&
           w.nbytes == elems * (zp ? 4 : c.kind) / 8 &&
           a.nbytes == elems / 32 && b.nbytes == (zp ? 1024 : a.nbytes);
}

enum class Input { Standard, GateUp, SplitGateUp, Quantized };

// All projections in a command buffer reuse the same arena. The final barrier
// of each wave retires its writes before any subsequent projection starts.
int encode(LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, LamqBufRef bx,
           const Weights &weights, LamqBufRef by, size_t budget = kScratchLimit,
           Input input = Input::Standard) {
    auto ctx = pass.ctx;
    const auto &[bw, ba, bb] = weights;
    const bool stq = c.kind >= 32;
    const bool small = stq && c.n <= 256 && !(c.m % 64) && c.k < 16384;
    const bool down = !small && c.k > c.n && c.m >= 128;
    const uint32_t bm = down ? 128 : 64, bn = down || small ? 64 : 128;
    const uint32_t alignment = stq ? 128 : bn;
    const uint32_t chunks = (c.k >= 16384 && c.k % 384 == 0) ? 3 : 1;
    const uint32_t chunk = c.k / chunks;
    const bool fused_affine = (!stq && chunks == 1);
    const bool q4_2d = (c.kind == GLIMMER_PREFILL_Q4_G64 || c.kind == GLIMMER_PREFILL_ZP16);
    const uint32_t flags = c.x_is_f16 | (c.scales_is_f16 << 1) |
                           (c.suh_is_f32 << 2) | (c.svh_is_f32 << 3);
    char name[64];
    snprintf(name, sizeof(name), "glimmer_dequant_i8_%u", c.kind);
    auto dequant = ctx->pso(name);
    auto amax = ctx->pso(c.kind == GLIMMER_PREFILL_ZP16 ? "glimmer_zp16_amax" : "glimmer_affine_amax");
    const bool swiglu = input == Input::GateUp || input == Input::SplitGateUp;
    auto quant = ctx->pso(swiglu ? (stq ? "glimmer_stq_swiglu_quant" : "glimmer_affine_swiglu_quant")
                                 : (stq ? "glimmer_stq_quant" : "glimmer_affine_quant"));
    const char *out_suf = c.x_is_f16 ? "f16" : "bf16";
    char gname[64], tname[64];
    if (fused_affine) {
        snprintf(gname, sizeof(gname), "glimmer_i8_fused_%s_%s", down ? "128x64" : "64x128", out_suf);
        snprintf(tname, sizeof(tname), "glimmer_i8_fused_tail_%s_%s", down ? "128x64" : "64x128", out_suf);
    } else {
        snprintf(gname, sizeof(gname), "glimmer_i8_%s", small ? "64x64" : down ? "128x64" : "64x128");
        snprintf(tname, sizeof(tname), "glimmer_i8_tail_%s", down ? "128x64" : "64x128");
    }
    auto gemm = ctx->pso(gname);
    auto add = ctx->pso(down ? "glimmer_i8_add_128x64" : "glimmer_i8_add_64x128");
    auto tail = ctx->pso(tname);
    auto tail_add = ctx->pso(down ? "glimmer_i8_tail_add_128x64" : "glimmer_i8_tail_add_64x128");
    auto post = ctx->pso(stq ? "glimmer_stq_post_fwht128_slab" : "glimmer_affine_post");
    if (!dequant || !amax || !quant || !gemm || !add || !tail || !tail_add || !post) return -2;

    // Budget the activation, row scales, weights AND (when needed) int32 output in one arena.
    // Only activation rows need splitting for very wide projections.
    uint32_t rows = std::min(kMaxRows, c.m);
    size_t slab = 0;
    for (;;) {
        const size_t fixed = lamq_align_up(size_t(rows) * c.k, 256) + lamq_align_up(rows * 4, 256);
        const size_t per_col = chunk + (fused_affine ? 0 : size_t(rows) * 4);
        const size_t reserve = fixed + (stq ? 0 : c.n * sizeof(float));
        if (reserve < budget) {
            const size_t cols = (budget - reserve) / per_col;
            const size_t cap = !stq ? 2048 : rows == 512 ? 512 : 768;
            slab = cols >= c.n && chunks == 1 && c.n <= cap
                ? c.n : std::min(cap, cols / 2 / alignment * alignment);
        }
        if (slab || rows <= 1) break;
        rows /= 2;
    }
    if (!slab) return -3;
    slab = std::min<size_t>(slab, c.n);
    const size_t xs = lamq_align_up(size_t(rows) * c.k, 256);
    const size_t wi = xs + lamq_align_up(rows * 4, 256);
    const size_t slots = slab < c.n || chunks > 1 ? 2 : 1;
    const size_t yi = wi + slots * slab * chunk;
    const size_t ws = yi + (fused_affine ? 0 : slots * slab * rows * 4);
    const size_t needed = ws + (stq ? 0 : c.n * sizeof(float));
    if (needed > budget || (input == Input::Quantized && rows != c.m)) return -3;
    auto sc = ctx->ensure_scratch(needed);
    if (!sc) return -3;

    auto dispatch = [&](NSUInteger arg, const Params &p, size_t nx, size_t ny, size_t threads) {
        pass.set_bytes(arg, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(nx, ny, 1), MTLSizeMake(threads, 1, 1));
    };
    if (!stq) {
        Params p{0, c.k, c.din, c.dout, 0, c.n, c.kind, flags, 0, c.k, 0};
        pass.set_pso(amax);
        pass.set_buf(0, ba);
        pass.set_buf(1, bb);
        pass.set_buf(2, sc, ws);
        dispatch(3, p, (c.n + 3) / 4, 1, 128);
    }
    for (size_t row = 0; row < c.m; row += rows) {
        Params p{std::min(rows, c.m - uint32_t(row)), c.k, c.din, c.dout,
                 0, 0, c.kind, flags, uint32_t(row), c.k, 0};
        if (input != Input::Quantized) {
            pass.set_pso(quant);
            pass.set_buf(0, bx);
            pass.set_buf(1, ba);
            pass.set_buf(2, sc, 0);
            pass.set_buf(3, sc, xs);
            if (swiglu) {
                p.k0 = input == Input::GateUp ? c.din : c.m * c.din;
                if (input == Input::GateUp) p.flags |= 16;
            }
            dispatch(4, p, p.m, 1, 512);
            if (swiglu) pass.barrier(); // Dequantisation can now overwrite gate/up.
        }
        if (!stq && !row && !swiglu) pass.barrier();

        // In each wave NAX consumes slab i-1 while the ALUs unpack slab i
        // and finish slab i-2. The two scratch slots have disjoint live ranges.
        const size_t count = ((c.n + slab - 1) / slab) * chunks;
        p.k = chunk;
        auto select = [&](size_t i) {
            p.start = uint32_t((i / chunks) * slab);
            p.k0 = uint32_t((i % chunks) * chunk);
            p.width = uint32_t(std::min<size_t>(slab, c.n - p.start));
        };
        const size_t stages = fused_affine ? (count + 1) : (count + 2);
        for (size_t i = 0; i < stages; ++i) {
            const size_t cur = i % slots, prev = (i + 1) % slots;
            if (i && i <= count) {
                select(i - 1);
                const bool edge = p.width % bn || p.m % bm;
                if (fused_affine) {
                    pass.set_pso(edge ? tail : gemm);
                    pass.set_buf(0, sc, 0);
                    pass.set_buf(1, sc, wi + prev * slab * chunk);
                    pass.set_buf(2, sc, xs);
                    pass.set_buf(3, sc, ws + p.start * 4);
                    pass.set_buf(4, by);
                    dispatch(5, p, (p.width + bn - 1) / bn, (p.m + bm - 1) / bm, 128);
                } else {
                    pass.set_pso(edge ? (p.k0 ? tail_add : tail) : (p.k0 ? add : gemm));
                    pass.set_buf(0, sc, 0);
                    pass.set_buf(1, sc, wi + prev * slab * chunk);
                    pass.set_buf(2, sc, yi + ((i - 1) / chunks % slots) * slab * rows * 4);
                    dispatch(3, p, (p.width + bn - 1) / bn, (p.m + bm - 1) / bm, 128);
                }
            }
            if (i < count) {
                select(i);
                pass.set_pso(dequant);
                pass.set_buf(0, bw);
                pass.set_buf(1, sc, wi + cur * slab * chunk);
                if (stq) {
                    dispatch(2, p, chunk / 64, p.width / 32, 128);
                } else if (q4_2d) {
                    pass.set_buf(2, ba);
                    pass.set_buf(3, bb);
                    pass.set_buf(4, sc, ws + p.start * 4);
                    pass.set_bytes(5, &p, sizeof(p));
                    const uint32_t ng = chunk / 64;
                    pass.dispatch_tgs(
                        MTLSizeMake((ng + 15) / 16, (p.width + 7) / 8, 1),
                        MTLSizeMake(16, 8, 1));
                } else {
                    pass.set_buf(2, ba);
                    pass.set_buf(3, bb);
                    pass.set_buf(4, sc, ws + p.start * 4);
                    dispatch(5, p, (p.width * (chunk / 32) + 127) / 128, 1, 128);
                }
            }
            if (!fused_affine && i >= 2 && (i - 1) % chunks == 0) {
                select(i - 2);
                pass.set_pso(post);
                pass.set_buf(0, sc, yi + ((i - 2) / chunks % slots) * slab * rows * 4);
                pass.set_buf(1, sc, xs);
                if (stq) pass.set_buf(2, bb);
                else pass.set_buf(2, sc, ws + p.start * 4);
                pass.set_buf(3, by);
                dispatch(4, p, (p.width + 511) / 512, p.m, 128);
            }
            pass.barrier();
        }
    }
    return 0;
}

// STQ-3 and mixed-rate STQ use identical PAIR1 geometry. Interleave gate/up
// slabs to keep both matrix products at M=512 without a full BF16 intermediate.
constexpr uint32_t kHidden = 6656, kInter = 19968, kSlab = 512;

bool full_stq(const GlimmerProjection *proj, uint32_t count) {
    if (count != 3 || proj[0].cfg.m != kMaxRows) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &c = proj[i].cfg;
        if (c.kind < 32 || c.din != c.k || c.dout != c.n ||
            c.k != (i == 2 ? kInter : kHidden) || c.n != (i == 2 ? kHidden : kInter))
            return false;
    }
    return true;
}

int encode_stq_mlp(LamqMtl4Pass &pass, const GlimmerProjection *proj, const Weights *weights,
                   LamqBufRef x, LamqBufRef y) {
    // The two rotated inputs fit exactly in the as-yet unwritten final output.
    // Scratch holds down X and its scales, two unpacked weights, two INT32
    // products, a single BF16 gate slab and one peak per FWHT block.
    constexpr size_t m = kMaxRows, xsize = m * kHidden, wsize = kSlab * kHidden;
    constexpr size_t dot_size = m * kSlab * 4;
    constexpr size_t xs = m * kInter, scales = xs + m * 4, wi = scales + 2 * m * 4;
    constexpr size_t yi = wi + 2 * wsize, gate = yi + 2 * dot_size;
    constexpr size_t peaks = gate + m * kSlab * 2;
    static_assert(peaks + m * (kInter / 128) * 4 <= kScratchLimit);
    auto ctx = pass.ctx;
    auto sc = ctx->scratch_buf;
    auto quant = ctx->pso("glimmer_stq_quant");
    auto gemm = ctx->pso("glimmer_i8_128x64");
    auto swiglu = ctx->pso("glimmer_stq_swiglu_slab");
    auto reduce = ctx->pso("glimmer_stq_rescale");
    if (!quant || !gemm || !swiglu || !reduce) return -2;
    Params p[2];
    id<MTLComputePipelineState> unpack[2];
    for (unsigned j = 0; j < 2; ++j) {
        const auto &c = proj[j].cfg;
        const auto flags = c.x_is_f16 | (c.suh_is_f32 << 2) | (c.svh_is_f32 << 3);
        p[j] = {m, kHidden, kHidden, kInter, 0, kSlab, c.kind, flags, 0, kHidden, 0};
        char name[48];
        snprintf(name, sizeof(name), "glimmer_dequant_i8_%u", c.kind);
        unpack[j] = ctx->pso(name);
        if (!unpack[j]) return -2;
        pass.set_pso(quant);
        pass.set_buf(0, x);
        pass.set_buf(1, weights[j].a);
        pass.set_buf(2, y.buf, y.offset + j * xsize);
        pass.set_buf(3, sc, scales + j * m * 4);
        pass.set_bytes(4, &p[j], sizeof(Params));
        pass.dispatch_tgs(MTLSizeMake(m, 1, 1), MTLSizeMake(512, 1, 1));
    }
    // Wave i unpacks i, multiplies i-1 and transforms i-2. The gate
    // postprocess writes one slab, which the following up wave consumes.
    constexpr size_t count = 2 * (kInter / kSlab);
    for (size_t i = 0; i < count + 2; ++i) {
        const size_t j = i % 2, prev = 1 - j;
        if (i && i <= count) {
            pass.set_pso(gemm);
            pass.set_buf(0, y.buf, y.offset + prev * xsize);
            pass.set_buf(1, sc, wi + prev * wsize);
            pass.set_buf(2, sc, yi + prev * dot_size);
            pass.set_bytes(3, &p[prev], sizeof(Params));
            pass.dispatch_tgs(MTLSizeMake(kSlab / 64, m / 128, 1), MTLSizeMake(128, 1, 1));
        }
        if (i >= 2) {
            pass.set_pso(swiglu);
            pass.set_buf(0, sc, yi + j * dot_size);
            pass.set_buf(1, sc, scales + j * m * 4);
            pass.set_buf(2, weights[j].b);
            pass.set_buf(3, sc, gate);
            pass.set_buf(4, weights[2].a);
            pass.set_buf(5, sc, 0);
            pass.set_buf(6, sc, peaks);
            Params post = p[j];
            post.flags |= (j << 4) | (proj[2].cfg.suh_is_f32 << 5);
            pass.set_bytes(7, &post, sizeof(post));
            pass.dispatch_tgs(MTLSizeMake(kSlab / 512, m, 1), MTLSizeMake(128, 1, 1));
        }
        if (i < count) {
            p[j].start = uint32_t(i / 2) * kSlab;
            pass.set_pso(unpack[j]);
            pass.set_buf(0, weights[j].w);
            pass.set_buf(1, sc, wi + j * wsize);
            pass.set_bytes(2, &p[j], sizeof(Params));
            pass.dispatch_tgs(MTLSizeMake(kHidden / 64, kSlab / 32, 1), MTLSizeMake(128, 1, 1));
        }
        pass.barrier();
    }
    pass.set_pso(reduce);
    pass.set_buf(0, sc, 0);
    pass.set_buf(1, sc, peaks);
    pass.set_buf(2, sc, xs);
    pass.set_bytes(3, &p[0], sizeof(Params));
    pass.dispatch_tgs(MTLSizeMake(m, 1, 1), MTLSizeMake(512, 1, 1));
    pass.barrier();
    return encode(pass, proj[2].cfg, {}, weights[2], y, kScratchLimit, Input::Quantized);
}

// For padded or fused weights, retire gate/up in row batches. Each row has
// exactly one scale after SwiGLU and the optional STQ input rotation.
int encode_mlp(LamqMtl4Pass &pass, const GlimmerProjection *proj, const Weights *weights,
               LamqBufRef x, LamqBufRef y, uint32_t count) {
    if (full_stq(proj, count)) return encode_stq_mlp(pass, proj, weights, x, y);
    const auto &down = proj[count - 1].cfg;
    const size_t inter = down.din;
    uint32_t rows = std::min(kMaxRows, down.m);
    while (rows && 4 * rows * inter > kScratchLimit / 2) rows /= 2;
    if (!rows) return -3;
    const size_t budget = kScratchLimit - lamq_align_up(4 * rows * inter, 256);
    for (uint32_t row = 0; row < down.m;) {
        const auto m = std::min(rows, down.m - row);
        LamqBufRef gu{pass.ctx->scratch_buf, budget, 4 * m * inter};
        auto dst = gu;
        for (unsigned j = 0; j < count - 1; ++j) {
            auto c = proj[j].cfg;
            c.m = m;
            int rc = encode(pass, c, x, weights[j], dst, budget);
            if (rc) return rc;
            dst.offset += 2 * m * inter;
        }
        auto c = down;
        c.m = m;
        int rc = encode(pass, c, gu, weights[count - 1], y, budget,
                        count == 2 ? Input::GateUp : Input::SplitGateUp);
        if (rc) return rc;
        x.offset += size_t(m) * proj[0].cfg.din * 2;
        y.offset += size_t(m) * down.dout * 2;
        row += m;
    }
    return 0;
}

int submit(LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
           const GlimmerActivation *y, bool session, uint32_t count, bool mlp) {
    if (!lamq_metal_supports_metal4(ctx) || !proj || !y || !x.view.ptr ||
        (mlp ? (count != 2 && count != 3) : (!count || count > 4))) return -1;
    const auto &first = proj[0].cfg;
    if (x.view.nbytes < uint64_t(first.m) * first.din * 2) return -1;
    for (unsigned i = 0; i < count; ++i) {
        const auto &c = proj[i].cfg;
        if (!valid(proj[i]) || c.m != first.m || c.x_is_f16 != first.x_is_f16) return -1;
        if (!mlp || i == count - 1) {
            const auto &out = y[mlp ? 0 : i].view;
            if (!out.ptr || out.nbytes < uint64_t(c.m) * c.dout * 2) return -1;
        }
        if (mlp && i == count - 1) {
            if (c.dout != first.din || first.dout != (count == 2 ? 2 : 1) * c.din) return -1;
        } else if (c.din != first.din || (mlp && c.dout != first.dout)) return -1;
    }

    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        ScopedBindings bindings{ctx, session};
        auto bx = activation(ctx, x);
        if (!bx.buf) return -4;
        Weights weights[4];
        LamqBufRef by[4];
        for (unsigned i = 0; i < count; ++i) {
            if (!weights[i].bind(ctx, proj[i])) return -4;
            if (!mlp || !i) {
                by[i] = activation(ctx, y[i]);
                if (!by[i].buf) return -4;
            }
        }
        // An arena cannot move once the encoder has recorded a GPU address.
        if (count > 1 && !ctx->ensure_scratch(kScratchLimit)) return -3;
        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        int rc = 0;
        if (mlp) {
            rc = encode_mlp(pass, proj, weights, bx, by[0], count);
        } else {
            for (unsigned i = 0; !rc && i < count; ++i)
                rc = encode(pass, proj[i].cfg, bx, weights[i], by[i]);
        }
        if (rc) {
            pass.discard();
            return rc;
        }
        return pass.commit_and_wait();
    }
}
} // namespace

extern "C" int glimmer_prefill_linear(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session) {
    return submit(ctx, proj, x, y, session, 1, false);
}

extern "C" int glimmer_prefill_multi_linear(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session, uint32_t count) {
    return submit(ctx, proj, x, y, session, count, false);
}

extern "C" int glimmer_prefill_mlp(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session, uint32_t count) {
    return submit(ctx, proj, x, y, session, count, true);
}

extern "C" void glimmer_prefill_suspend_residency(LamqMetalContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        release_bindings(ctx);
    }
}

extern "C" void glimmer_prefill_flush_file_residency(LamqMetalContext *ctx) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    ctx->flush_file_residency();
}
