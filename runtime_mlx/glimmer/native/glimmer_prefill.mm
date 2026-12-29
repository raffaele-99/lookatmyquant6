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

extern "C" void glimmer_prefill_suspend_residency(LamqMetalContext *ctx) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    ctx->suspend_residency();
}

extern "C" void glimmer_prefill_flush_file_residency(LamqMetalContext *ctx) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    ctx->flush_file_residency();
}

namespace {

// This context is shared across models. No CPU address may survive its MLX owner.
struct ScopedBindings {
    LamqMetalContext *ctx;
    ~ScopedBindings() {
        for (const auto &range : ctx->mapped_static) {
            ctx->remove_resident_file(range.buf);
            ctx->remove_resident_static(range.buf);
        }
        ctx->mapped_static.clear();
        ctx->mapped_static_cache.clear();
        ctx->suspend_residency();
    }
};

// Same field order as Params in glimmer_prefill_int8.metal.
struct Params {
    uint32_t m, k, din, dout;
    uint32_t start, width, kind, flags;
    uint32_t row0, total_k, k0;
};

constexpr size_t kScratchLimit = 19968000;
constexpr uint32_t kMaxRows = 512;

bool valid(const GlimmerPrefillConfig &c, LamqPtrView x, LamqPtrView w,
           LamqPtrView a, LamqPtrView b, LamqPtrView y) {
    if (!x.ptr || !w.ptr || !a.ptr || !b.ptr || !y.ptr) return false;
    // The maximum possible dot product must fit in signed int32.
    if (!c.m || !c.din || !c.dout || c.din > c.k || c.dout > c.n ||
        c.k > 131072 || (c.k % 64) || c.n > (1u << 20)) return false;
    if (x.nbytes < uint64_t(c.m) * c.din * 2 || y.nbytes < uint64_t(c.m) * c.dout * 2)
        return false;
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

int run(LamqMetalContext *ctx, const GlimmerPrefillConfig &c, LamqPtrView x,
        LamqPtrView weights, LamqPtrView first, LamqPtrView second, LamqPtrView y) {
    const bool stq = c.kind >= 32;
    const bool down = c.k > c.n && c.m >= 128;
    const uint32_t bm = down ? 128 : 64, bn = down ? 64 : 128;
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
    auto quant = ctx->pso(stq ? "glimmer_stq_quant" : "glimmer_affine_quant");
    const char *out_suf = c.x_is_f16 ? "f16" : "bf16";
    char gname[64], tname[64];
    if (fused_affine) {
        snprintf(gname, sizeof(gname), "glimmer_i8_fused_%s_%s", down ? "128x64" : "64x128", out_suf);
        snprintf(tname, sizeof(tname), "glimmer_i8_fused_tail_%s_%s", down ? "128x64" : "64x128", out_suf);
    } else {
        snprintf(gname, sizeof(gname), "glimmer_i8_%s", down ? "128x64" : "64x128");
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
        if (reserve < kScratchLimit) {
            size_t cols = (kScratchLimit - reserve) / per_col;
            if (cols >= c.n && chunks == 1) slab = std::min<size_t>(c.n, 2048);
            if (!slab || slab < c.n) slab = std::min<size_t>(2048, cols / 2 / alignment * alignment);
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
    auto sc = ctx->ensure_scratch(ws + (stq ? 0 : c.n * sizeof(float)));
    if (!sc) return -3;

    ScopedBindings bindings{ctx};
    auto wrap_weight = [&](LamqPtrView v, uint32_t bit) {
        const bool file = (c.file_mask & bit) != 0;
        return ctx->wrap(v, !file, file);
    };
    auto bx = ctx->wrap(x, true);
    auto by = ctx->wrap(y, true);
    auto bw = wrap_weight(weights, 1);
    auto ba = wrap_weight(first, 2);
    auto bb = wrap_weight(second, 4);
    if (!bx.buf || !by.buf || !bw.buf || !ba.buf || !bb.buf) return -4;

    LamqMtl4Pass pass;
    if (!pass.begin(ctx)) return -5;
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
        pass.set_pso(quant);
        pass.set_buf(0, bx);
        pass.set_buf(1, ba);
        pass.set_buf(2, sc, 0);
        pass.set_buf(3, sc, xs);
        dispatch(4, p, p.m, 1, 512);
        if (!stq && !row) pass.barrier();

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
    return pass.commit_and_wait();
}
} // namespace

extern "C" int glimmer_prefill_linear(
    LamqMetalContext *ctx, const GlimmerPrefillConfig *cfg, LamqPtrView x,
    LamqPtrView weights, LamqPtrView first, LamqPtrView second, LamqPtrView y) {
    if (!lamq_metal_supports_metal4(ctx) || !cfg || !valid(*cfg, x, weights, first, second, y))
        return -1;
    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        return run(ctx, *cfg, x, weights, first, second, y);
    }
}
