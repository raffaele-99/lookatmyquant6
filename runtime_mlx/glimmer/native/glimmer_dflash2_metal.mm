#import "glimmer_dflash2_metal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
using U = uint32_t;
using B = LamqBufRef;
using Grid = MTLSize;
using PSO = id<MTLComputePipelineState>;

constexpr U BF = 16, ZP = 17, CERT4 = 104, CERT5 = 105;
constexpr U splits = 16;

U div_up(U n, U d) { return (n + d - 1) / d; }
U bits(float f) { return std::bit_cast<U>(f); }
Grid grid(U x, U y = 1, U z = 1) { return MTLSizeMake(x, y, z); }

void check(bool ok, const char *what) {
    if (!ok) throw std::invalid_argument(what);
}

struct Linear {
    U kind = 0, M = 0, K = 0, flags = 0;
    B w[6]{};
    PSO short_batch = nil, tile8 = nil, tile16 = nil;
    bool tiled() const { return (kind == 4 || kind == ZP) && (flags & 4); }
    bool stq() const { return kind >= 32 && kind <= 64; }
    bool cert() const { return kind == CERT4 || kind == CERT5; }
};

struct Layer {
    B input_ln, post_ln, q_norm, k_norm, att_base, mlp_base;
    Linear qkv, kv, q, k, v, o, gate_up, gate, up, down, att_conv, mlp_conv;
};

// Use a separate scratch arena. A target rollback can still need the target's scratch.
struct Arena {
    id<MTLBuffer> storage = nil;
    B x, norm, u, coeff, qkv, k, v, q_rot, k_blk, v_blk, partial, lse, attn;
    B proj, gate, up, act, packed, rot, logits, ids_part, vals_part, ids, unary, sel, scores;

    void create(LamqMetalContext *ctx, const GlimmerDF2Model &c, U parts) {
        size_t off = 0;
        auto take = [&](size_t n) -> B {
            B b{nil, off, n};
            off += lamq_align_up(n, 256);
            return b;
        };
        const U H = c.H, I = c.I, Q = c.Q * c.D, V = c.KV * c.D;
        const size_t T = 16, g = c.max_block - 1;
        x = take(2*T*H);
        norm = take(2*T*H);
        u = take(2*T*H);
        coeff = take(c.conv_group ? 8*T*(H / c.conv_group) : 0);
        qkv = take(2*T*(Q+2*V));
        k = take(2*T*V);
        v = take(2*T*V);
        q_rot = take(2*T*Q);
        k_blk = take(2*T*V);
        v_blk = take(2*T*V);
        partial = take(4*T*Q*splits);
        lse = take(4*T*c.Q*splits);
        attn = take(2*T*Q);
        proj = take(2*T*H);
        gate = take(4*T*I);
        up = take(2*T*I);
        act = take(2*T*I);
        packed = take(2*T*lamq_align_up(std::max({H, I, Q, c.fc.K}), 128));
        rot = take(4*T*lamq_align_up(std::max({H, 2*I, Q+2*V, c.rank, c.fc.K,
                                              c.conv_group ? 4*H/c.conv_group : 0u}), 128));
        logits = take(4*g*c.shortlist);
        ids_part = take(4*g*parts*c.top_k);
        vals_part = take(4*g*parts*c.top_k);
        ids = take(4*g*c.top_k);
        unary = take(4*g*c.top_k);
        sel = take(2*g*c.rank);
        scores = take(4*g*c.top_k*c.top_k);
        storage = [ctx->device newBufferWithLength:off options:MTLResourceStorageModeShared];
        check(storage != nil, "Failed to allocate DFlash-2 scratch");
        ctx->ensure_resident_static(storage);
        for (B *b : {&x,&norm,&u,&coeff,&qkv,&k,&v,&q_rot,&k_blk,&v_blk,&partial,&lse,
                     &attn,&proj,&gate,&up,&act,&packed,&rot,&logits,&ids_part,&vals_part,
                     &ids,&unary,&sel,&scores}) b->buf = storage;
    }
};

// Timestamp the actual command stream, not the CPU interval around queue submission.
struct Timer {
    id<NSObject> heap = nil;
    double frequency = 0, ms = 0;
    void setup(id<MTLDevice> device) {
        if (@available(macOS 26.0, *)) {
            auto desc = [MTL4CounterHeapDescriptor new];
            desc.type = MTL4CounterHeapTypeTimestamp;
            desc.count = 2;
            heap = [device newCounterHeapWithDescriptor:desc error:nullptr];
            frequency = [device queryTimestampFrequency];
        }
    }
    void mark(LamqMtl4Pass &pass, U i) {
        if (@available(macOS 26.0, *)) {
            if (heap && pass.use_mtl4)
                [(id<MTL4ComputeCommandEncoder>)pass.enc4_obj
                    writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                    intoHeap:(id<MTL4CounterHeap>)heap atIndex:i];
        }
    }
    void resolve() {
        ms = 0;
        if (@available(macOS 26.0, *)) {
            if (!heap || frequency <= 0) return;
            NSData *d = [(id<MTL4CounterHeap>)heap resolveCounterRange:NSMakeRange(0, 2)];
            if (d.length != 2*sizeof(MTL4TimestampHeapEntry)) return;
            auto t = static_cast<const MTL4TimestampHeapEntry *>(d.bytes);
            if (t[0].timestamp && t[1].timestamp > t[0].timestamp)
                ms = 1000.0 * (t[1].timestamp - t[0].timestamp) / frequency;
        }
    }
};

struct Invocation {
    LamqMtl4Pass pass;
    std::vector<B> kr, vr;
    B aux{}, anchor{}, embed{}, out{};
    // Optional and disabled buffers still need a valid Metal address.
    B dummy{};
    void run(PSO p, Grid groups, U threads, std::initializer_list<B> inputs,
             std::initializer_list<U> params, bool fence = true) {
        check(p != nil, "Missing DFlash-2 pipeline");
        pass.set_pso(p);
        U i = 0;
        for (const auto &b : inputs) pass.set_buf(i++, b.buf ? b : dummy);
        pass.set_bytes(i, params.begin(), params.size() * sizeof(U));
        pass.dispatch_tgs(groups, grid(threads));
        if (fence) pass.barrier();
    }
    void run(const char *name, Grid groups, U threads, std::initializer_list<B> inputs,
             std::initializer_list<U> params, bool fence = true) {
        run(pass.ctx->pso(name), groups, threads, inputs, params, fence);
    }
};

const char *format(U kind) {
    switch (kind) {
        case 4: return "q4_g64";
        case 6: return "q6_g64";
        case 8: return "q8_g64";
        case BF: return "bf16";
        case ZP: return "zp16";
        case 32: return "2bit";
        case 40: return "2p5bit";
        case 48: return "3bit";
        case 56: return "3p5bit";
        case 64: return "4bit";
        case CERT4: return "cert4p1";
        case CERT5: return "cert5p1";
        default: throw std::invalid_argument("Unsupported DFlash-2 linear kind");
    }
}

enum class Mode { Append, Forward, Propose, Sync };
} // namespace

struct GlimmerDF2Engine {
    LamqMetalContext *ctx;
    GlimmerDF2Model c;
    U parts, eps, log_theta;
    B hidden_norm, norm, mask, ids;
    Linear fc, selector, pred, succ, head;
    std::vector<Layer> layers;
    Arena s;
    Timer timer;
    std::vector<id<MTLBuffer>> owned;

    ~GlimmerDF2Engine() {
        if (!ctx) return;
        for (auto buf : owned) {
            ctx->remove_resident_file(buf);
            ctx->remove_resident_static(buf);
        }
        ctx->remove_resident_static(s.storage);
        ctx->flush_file_residency();
        ctx->flush_static_residency();
    }

    B bind(GlimmerDF2Tensor t, size_t min_bytes) {
        check(t.data.ptr && t.data.nbytes >= min_bytes, "Truncated DFlash-2 weight");
        const size_t n = ctx->mapped_static.size();
        auto ref = ctx->wrap(t.data, false, t.is_file_backed != 0);
        check(ref.buf != nil, "Cannot wrap DFlash-2 weight");
        if (ctx->mapped_static.size() != n) {
            // The common context can outlive the runner. Keep target-owned ranges
            // in its map but never leave a borrowed drafter address there.
            owned.push_back(ref.buf);
            ctx->mapped_static_cache.erase(ctx->mapped_static.back().base);
            ctx->mapped_static.pop_back();
        }
        return ref;
    }

    Linear bind(const GlimmerDF2Linear &d, U m, U k, bool lm = false, bool table = false) {
        check(m && k && d.M == m && d.K == k, "Bad DFlash-2 linear dimensions");
        Linear l{d.kind, m, k, d.flags};
        std::string fmt = format(d.kind);
        const size_t n = (size_t)m * k;
        if (l.tiled()) check(m % 32 == 0 && k % 256 == 0, "Invalid DFlash-2 NAX tile dimensions");
        if (l.stq()) {
            check(!lm && !table, "Unsupported PAIR1 head");
            const size_t kp = lamq_align_up(k, 128), mp = lamq_align_up(m, 128);
            l.w[0] = bind(d.w[0], kp * mp * d.kind / 128);
            l.w[1] = bind(d.w[1], kp * (d.flags & 1u ? 4 : 2));
            l.w[2] = bind(d.w[2], mp * (d.flags & 2u ? 4 : 2));
            l.short_batch = ctx->pso(("lamq_stq_gemv_" + fmt + "_bf16").c_str());
            l.tile16 = ctx->pso(("lamq_stq_nax_" + fmt + "_f32").c_str());
            check(l.tile16 && l.short_batch, "Missing PAIR1 pipeline");
            return l;
        }
        if (d.kind == BF) {
            l.w[0] = bind(d.w[0], 2*n);
        } else {
            check(k % 64 == 0, "DFlash-2 packed widths require whole groups");
            if (l.cert()) {
                check(lm, "Cert bitplanes require an LM head");
                l.w[0] = bind(d.w[0], n * (d.kind - 100) / 8);
                l.w[1] = bind(d.w[1], n / 8);
                if (d.flags & 1) {
                    l.w[2] = bind(d.w[2], n / 32);
                    l.w[3] = bind(d.w[3], n / 32);
                } else {
                    l.w[2] = bind(d.w[2], 2*m);
                    l.w[4] = bind(d.w[4], d.kind == CERT5 ? 128 : 64);
                    if (d.flags & 8) l.w[5] = bind(d.w[5], 4*k);
                    if (d.flags & 16) check(k % 128 == 0, "Cert FWHT needs whole 128-element blocks");
                }
            } else {
                l.w[0] = bind(d.w[0], n * (d.kind == ZP ? 4 : d.kind) / 8);
                l.w[1] = bind(d.w[1], n / 32);
                l.w[2] = bind(d.w[2], d.kind == ZP ? 1024 : n / 32);
            }
        }
        if (table) {
            check(d.kind == BF || d.kind == 4 || d.kind == 8, "Invalid codebook precision");
            return l;
        }
        std::string prefix = lm ? "lamq_df2_shortlist_nax" : "lamq_df2_nax";
        std::string suffix = "_" + fmt + (lm ? "_f32" : "_bf16");
        l.tile8 = ctx->pso((prefix + "8" + suffix).c_str());
        l.tile16 = ctx->pso((prefix + "16" + suffix).c_str());
        l.short_batch = ctx->pso(d.kind == 4 ? "lamq_df2_q4_gemv_bf16" :
                                 d.kind == ZP ? "lamq_df2_zp16_gemv_bf16" :
                                 "lamq_df2_small_gemv_bf16");
        check(l.tile8 && l.tile16 && l.short_batch, "Missing DFlash-2 GEMM pipeline");
        return l;
    }

    void setup(const GlimmerDF2Model &d) {
        c = d;
        c.layer = nullptr;
        const U H = c.H, Q = c.Q * c.D, V = c.KV * c.D, I = c.I;
        check(H && I && c.Q && c.KV && c.Q % c.KV == 0 && c.D && c.D <= 256 && c.D % 32 == 0 &&
              c.layers && d.layer && c.window && c.max_block >= 2 && c.max_block <= 16 &&
              (!c.conv_group || H % c.conv_group == 0) && c.top_k && c.top_k <= 32 &&
              c.top_k <= c.shortlist && c.shortlist <= 64 * 4096 && c.shortlist <= c.vocab && d.fc.K && d.fc.K % H == 0,
              "Invalid DFlash-2 dimensions");
        eps = bits(c.eps);
        log_theta = bits(std::log(c.theta));
        parts = std::min(64u, div_up(c.shortlist, 512));
        hidden_norm = bind(d.hidden_norm, H*2);
        norm = bind(d.norm, H*2);
        mask = bind(d.mask, H*2);
        if (d.ids.data.ptr) ids = bind(d.ids, c.shortlist*4);
        fc = bind(d.fc, H, d.fc.K);
        selector = bind(d.selector, c.rank, H);
        pred = bind(d.pred, c.vocab, c.rank, false, true);
        succ = bind(d.succ, c.vocab, c.rank, false, true);
        check(pred.kind == succ.kind && pred.flags == succ.flags, "Incompatible Markov tables");
        bool tiled_head = (d.head.kind == 4 || d.head.kind == ZP) && (d.head.flags & 4);
        head = bind(d.head, tiled_head ? c.shortlist : c.vocab, H, true);
        layers.resize(c.layers);
        for (U i = 0; i < c.layers; ++i) {
            auto &l = layers[i];
            const auto &a = d.layer[i];
            l.input_ln = bind(a.input_ln, 2*H);
            l.post_ln = bind(a.post_ln, 2*H);
            l.q_norm = bind(a.q_norm, 2*c.D);
            l.k_norm = bind(a.k_norm, 2*c.D);
            if (a.qkv.kind) {
                l.qkv = bind(a.qkv, Q+2*V, H);
                l.kv = bind(a.kv, 2*V, H);
            } else {
                l.q = bind(a.q, Q, H);
                l.k = bind(a.k, V, H);
                l.v = bind(a.v, V, H);
            }
            l.o = bind(a.o, H, Q);
            if (a.gate_up.kind) {
                l.gate_up = bind(a.gate_up, 2*I, H);
            } else {
                l.gate = bind(a.gate, I, H);
                l.up = bind(a.up, I, H);
            }
            l.down = bind(a.down, H, I);
            if (c.conv_group) {
                l.att_base = bind(a.att_base, 8*H);
                l.mlp_base = bind(a.mlp_base, 8*H);
                l.att_conv = bind(a.att_conv, 4*H/c.conv_group, H);
                l.mlp_conv = bind(a.mlp_conv, 4*H/c.conv_group, H);
            }
        }
        ctx->flush_file_residency();
        s.create(ctx, c, parts);
        timer.setup(ctx->device);
    }

    void q4(Invocation &cb, const Linear &l, U t, B x, B out, bool lm=false) {
        const U m = lm ? c.shortlist : l.M;
        const auto &w = l.w;
        std::initializer_list<U> cfg{t, m, l.K, l.flags | (lm && ids.buf && !l.tiled() ? 2u : 0u)};
        cb.run("lamq_df2_pack_q4_x", grid(l.K/64), 128, {x, s.packed}, cfg);
        const char *name = lm
            ? (l.kind == ZP ? "lamq_df2_zp16_reg_f32" : "lamq_df2_q4_reg_f32")
            : (l.kind == ZP ? "lamq_df2_zp16_reg_bf16" : "lamq_df2_q4_reg_bf16");
        cb.run(name, grid(div_up(m, 32)), 128, {s.packed,w[0],w[1],w[2],ids,out}, cfg);
    }

    void linear(Invocation &cb, const Linear &l, U t, B x, B out) {
        const U m = l.M, k = l.K, fmt = l.kind;
        if (l.stq()) {
            const U it = div_up(k, 128)*8, op = div_up(m, 128)*4;
            std::initializer_list<U> cfg{t, k, m, it, op, 0, 0, 0};
            if (t == 1 && !l.flags) {
                cb.run("lamq_stq_fwht128_pre_bf16_to_f32", grid(it/8), 32,
                       {x, l.w[1], s.packed}, cfg);
                cb.run(l.short_batch, grid(op/4), 512, {s.packed, l.w[0], l.w[2], out}, cfg);
            } else {
                cb.run(l.flags & 1u ? "lamq_df2_stq_pack_float" : "lamq_stq_pack_nax_in_bf16",
                       grid(it/8, 16), 32, {x, l.w[1], s.packed}, cfg);
                cb.run(l.tile16, grid(op), 128, {s.packed, l.w[0], s.rot}, cfg);
                cb.run(l.flags & 2u ? "lamq_df2_stq_post_float" : "lamq_stq_fwht128_post_f32_to_bf16",
                       grid(op/4, t), 32, {s.rot, l.w[2], out}, cfg);
            }
        } else if (l.tiled()) {
            q4(cb, l, t, x, out);
        } else if (t <= 2 || k % 64) {
            const U rows = fmt == 4 || fmt == ZP ? 8 : 4;
            cb.run(l.short_batch, grid(div_up(m, rows), div_up(t, 4)), 128,
                   {x, l.w[0], l.w[1], l.w[2], out}, {t, m, k, l.flags | (fmt << 8)});
        } else if ((fmt == 4 || fmt == ZP) && k % 256 == 0) {
            q4(cb, l, t, x, out);
        } else {
            PSO p = t <= 8 ? l.tile8 : l.tile16;
            if (fmt == BF)
                cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], out}, {t, m, k, 0});
            else
                cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], l.w[1], l.w[2], out}, {t, m, k, l.flags});
        }
    }

    void rms(Invocation &cb, U t, B x, B w, B y) {
        cb.run("lamq_df2_rmsnorm_bf16", grid(t), 256, {x,w,y}, {t,c.H,eps,0});
    }

    void append(Invocation &cb, const GlimmerDF2Args &a) {
        const U t = a.n_keep;
        if (a.tap_mtl_buf && a.tap_rows[t-1]) {
            // STQ reads this scratch into packed before it writes rot again.
            auto &pass = cb.pass;
            pass.set_pso(ctx->pso("lamq_df2_gather_taps_bf16"));
            pass.set_buf(0, cb.aux);
            pass.set_buf(1, s.rot);
            pass.set_bytes(2, a.tap_rows, sizeof(a.tap_rows));
            pass.set_bytes(3, &fc.K, sizeof(U));
            pass.dispatch_tgs(grid(div_up(fc.K, 256), t), grid(256));
            pass.barrier();
            cb.aux = s.rot;
        }
        linear(cb, fc, t, cb.aux, s.proj);
        rms(cb, t, s.proj, hidden_norm, s.norm);
        std::initializer_list<U> cfg{t, a.seen, a.seen + a.rope_delta, a.cap, a.ring_cap,
                                     c.KV, c.D, eps, log_theta, 3, 0, 0};
        for (U i = 0; i < c.layers; ++i) {
            const auto &l = layers[i];
            if (l.kv.kind) {
                linear(cb, l.kv, t, s.norm, s.qkv);
                cb.run("lamq_df2_store_kv_ring_bf16", grid(t*c.KV), c.D,
                       {s.qkv, l.k_norm, cb.kr[i], cb.vr[i]}, cfg);
            } else {
                linear(cb, l.k, t, s.norm, s.k);
                linear(cb, l.v, t, s.norm, s.v);
                cb.run("lamq_df2_store_kv_split_ring_bf16", grid(t*c.KV), c.D,
                       {s.k, s.v, l.k_norm, cb.kr[i], cb.vr[i]}, cfg);
            }
        }
    }

    void conv(Invocation &cb, U t, B input, B base, B output, U residual) {
        bool vec = !(c.conv_group % 4);
        cb.run(vec ? "lamq_df2_gconv_2tap_v4_bf16" : "lamq_df2_gconv_2tap_bf16",
               grid(div_up(t*c.H, vec ? 1024 : 256)), 256,
               {input, s.coeff, base, s.x, output}, {t, c.H, c.conv_group, residual, residual, 0, 0, 0});
    }

    B pre(Invocation &cb, U t, B w, const Linear &kernel, B base) {
        rms(cb, t, s.x, w, s.norm);
        if (!c.conv_group) return s.norm;
        linear(cb, kernel, t, s.norm, s.coeff);
        conv(cb, t, s.norm, base, s.u, 0);
        return s.u;
    }

    void post(Invocation &cb, U t, B base) {
        if (c.conv_group) conv(cb, t, s.proj, base, s.x, 1);
        else cb.run("lamq_df2_res_add_bf16", grid(div_up(t*c.H, 256)), 256,
                    {s.x, s.proj, s.x}, {t*c.H,0,0,0});
    }

    void attention(Invocation &cb, const GlimmerDF2Args &a, U i, U seen) {
        const Layer &l = layers[i];
        const U t = a.block;
        const B x = pre(cb, t, l.input_ln, l.att_conv, l.att_base);
        std::initializer_list<U> cfg{t, c.Q, c.KV, c.D, seen + a.rope_delta, eps, log_theta, 7};
        Grid prep = grid(t*(c.Q+c.KV));
        if (l.qkv.kind) {
            linear(cb, l.qkv, t, x, s.qkv);
            cb.run("lamq_df2_prep_qkv_rope_bf16", prep, c.D,
                   {s.qkv, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
        } else {
            linear(cb, l.q, t, x, s.qkv);
            linear(cb, l.k, t, x, s.k);
            linear(cb, l.v, t, x, s.v);
            cb.run("lamq_df2_prep_qkv_split_rope_bf16", prep, c.D,
                   {s.qkv, s.k, s.v, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
        }
        const U gqa = c.Q / c.KV;
        const bool nax = c.D == 128 && t*gqa >= 16;
        const U context = std::min(seen, nax ? c.window : a.ring_cap);
        const U n = std::min(nax ? 8u : splits, div_up(context + t, 128));
        const Grid groups = nax ? grid(div_up(t*gqa, 64), c.KV, n) : grid(div_up(gqa, 8), t*c.KV, n);
        cb.run(nax ? "lamq_df2_sw_sdpa_nax_bf16" : "lamq_df2_sw_sdpa_splitk_bf16",
               groups, nax ? 128 : 256, {s.q_rot, cb.kr[i], cb.vr[i], s.k_blk, s.v_blk, s.partial, s.lse},
               {t, seen, a.cap, a.ring_cap, c.window, c.causal, n, c.Q, c.KV, c.D,
                bits(1.0f / std::sqrt((float)c.D)), 0});
        cb.run("lamq_df2_sw_sdpa_merge_bf16", grid(t*c.Q), c.D/4,
               {s.partial, s.lse, s.attn}, {t, n, c.Q, c.D});
        linear(cb, l.o, t, s.attn, s.proj);
        post(cb, t, l.att_base);
    }

    void mlp(Invocation &cb, const Layer &l, U t) {
        const B x = pre(cb, t, l.post_ln, l.mlp_conv, l.mlp_base);
        const bool vec = c.I % 4 == 0;
        const Grid groups = grid(div_up(t*c.I, vec ? 1024 : 256));
        if (l.gate_up.kind) {
            linear(cb, l.gate_up, t, x, s.gate);
            cb.run(vec ? "lamq_df2_swiglu_v4_bf16" : "lamq_df2_swiglu_bf16",
                   groups, 256, {s.gate, s.act}, {t, c.I, 0, 0});
        } else {
            linear(cb, l.gate, t, x, s.gate);
            linear(cb, l.up, t, x, s.up);
            cb.run(vec ? "lamq_df2_swiglu_split_v4_bf16" : "lamq_df2_swiglu_split_bf16",
                   groups, 256, {s.gate, s.up, s.act}, {t, c.I, 0, 0});
        }
        linear(cb, l.down, t, s.act, s.proj);
        post(cb, t, l.mlp_base);
    }

    void forward(Invocation &cb, const GlimmerDF2Args &a) {
        cb.run("lamq_df2_init_block_bf16", grid(div_up(a.block*c.H, 256)), 256,
               {cb.anchor, cb.embed, {}, mask, s.x}, {a.block, c.H, cb.embed.buf ? 1u : 0u, 0, a.anchor_id});
        for (U i = 0; i < c.layers; ++i) {
            attention(cb, a, i, a.seen + a.n_keep);
            mlp(cb, layers[i], a.block);
        }
        rms(cb, a.block, s.x, norm, cb.out.buf ? cb.out : s.norm);
    }

    void shortlist(Invocation &cb, B x, U g) {
        const auto &w = head.w;
        const U m = c.shortlist;
        const U gather = ids.buf ? 1 : 0;
        const Grid groups = grid(div_up(m, head.cert() ? 32 : 64));
        PSO p = g <= 8 ? head.tile8 : head.tile16;
        U flags = head.flags;
        if (head.cert() && (flags & 24u)) {
            cb.run("lamq_df2_cert_input_f16", grid(div_up(c.H, 128), g), 32,
                   {x,w[5],s.u}, {g,m,c.H,flags >> 3});
            x = s.u;
            flags |= 4;
        }
        // Rank raw logits. Only the final top-K merge applies the multiplier and softcap.
        std::initializer_list<U> cfg{g, m, c.H, gather, bits(1.f), 0, head.kind, flags};
        if ((head.kind == 4 || head.kind == ZP) && c.H % 256 == 0) {
            q4(cb, head, g, x, s.logits, true);
        } else if (head.kind == BF) {
            if (c.H % 64)
                cb.run("lamq_df2_shortlist_score_bf16", grid(div_up(m, 8), div_up(g, 4)), 128,
                       {x,w[0],ids,s.logits}, cfg);
            else
                cb.run(p, groups, 128, {x,w[0],ids,s.logits}, cfg);
        } else if (head.cert()) {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],w[3],w[4],ids,s.logits}, cfg);
        } else {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],ids,s.logits}, cfg);
        }
    }

    void propose(Invocation &cb, const GlimmerDF2Args &a) {
        const U g = a.block - 1, k = c.top_k;
        B x{s.storage, s.norm.offset + 2*c.H, 2*g*c.H};
        linear(cb, selector, g, x, s.sel);
        shortlist(cb, x, g);
        std::initializer_list<U> cfg{g, c.shortlist, parts, k, ids.buf ? 1u : 0u,
                                     bits(c.out_mult), bits(c.softcap), 0};
        cb.run("lamq_df2_topk_part_f32", grid(parts,g), 256, {s.logits, s.ids_part, s.vals_part}, cfg);
        cb.run("lamq_df2_topk_merge_f32", grid(g), 256, {s.ids_part, s.vals_part, ids, s.ids, s.unary}, cfg);
        cb.run("lamq_df2_lattice_scores_f32", grid(g,k), 256,
               {s.sel, s.ids, s.unary, pred.w[0], pred.w[1], pred.w[2],
                succ.w[0], succ.w[1], succ.w[2], s.scores},
               {g, a.anchor_id, pred.kind, c.rank, k, pred.flags, 0, 0});
    }

    B input(void *buffer, size_t offset, size_t bytes) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
        check(b && b.device == ctx->device && offset <= b.length && bytes <= b.length - offset,
              "Invalid target Metal buffer");
        return B{b, offset, bytes};
    }

    int execute(const GlimmerDF2Args &a, Mode mode) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        const bool sync = mode == Mode::Sync || mode == Mode::Append;
        const bool draft = mode != Mode::Append;
        const bool score = mode == Mode::Propose || mode == Mode::Sync;
        if (!a.k || !a.v || a.cap > a.ring_cap || a.ring_cap < c.window ||
            a.cap < std::min(a.ring_cap, a.seen + a.n_keep) ||
            (draft && (!a.block || a.block > c.max_block || a.anchor_id >= c.vocab)) ||
            (score && (a.block < 2 || !a.cand_ids_out || !a.scores_out)) ||
            (sync ? (!a.n_keep || a.n_keep > 16) : (a.n_keep != 0)) ||
            (a.encode_rollback_fn && (!sync || !a.target_eng || !a.target_cache_desc))) return -2;

        Invocation cb;
        cb.dummy = s.x;
        std::vector<id<MTLBuffer>> borrowed;
        auto wrap = [&](LamqPtrView v, size_t bytes, bool ring = false) -> B {
            check(v.ptr && v.nbytes >= bytes, "Invalid input buffer");
            auto ref = ring ? ctx->wrap(v, true) : ctx->wrap_fresh(v, true);
            check(ref.buf != nil, "Cannot bind input buffer");
            if (!ring) borrowed.push_back(ref.buf);
            return ref;
        };
        auto run = [&]() -> int {
            const size_t kv_bytes = (size_t)c.KV * a.cap * c.D * 2;
            for (U i = 0; i < c.layers; i++) {
                cb.kr.push_back(wrap(a.k[i], kv_bytes, true));
                cb.vr.push_back(wrap(a.v[i], kv_bytes, true));
            }
            if (sync) {
                U rows = a.n_keep;
                if (a.tap_mtl_buf && a.tap_rows[a.n_keep-1]) {
                    rows = a.tap_rows[a.n_keep-1] + 1;
                    if (rows > 16 || a.tap_rows[0]) return -2;
                    for (U i = 1; i < a.n_keep; ++i)
                        if (a.tap_rows[i] <= a.tap_rows[i-1]) return -2;
                }
                const size_t bytes = 2ull * rows * fc.K;
                cb.aux = a.tap_mtl_buf ? input(a.tap_mtl_buf, a.tap_offset, bytes) : wrap(a.aux_hidden, bytes);
            }
            if (draft) {
                if (a.embed_mtl_buf) cb.embed = input(a.embed_mtl_buf, a.embed_offset, 2ull*c.H*c.vocab);
                else cb.anchor = wrap(a.anchor_emb, 2*c.H);
                if (!score) cb.out = wrap(a.hidden_out, 2*a.block*c.H);
            }
            auto &pass = cb.pass;
            if (!pass.begin(ctx, true)) return -3;
            timer.mark(pass, 0);
            if (a.encode_rollback_fn) {
                const int rc = a.encode_rollback_fn(a.target_eng, &pass, a.target_cache_desc,
                                                    a.n_keep, a.target_start_pos);
                if (rc) { pass.discard(); return rc; }
                pass.barrier();
            }
            if (sync) append(cb, a); // The final ring write includes a dispatch barrier.
            if (draft) forward(cb, a);
            if (score) propose(cb, a);
            timer.mark(pass, 1);
            int rc = pass.commit_and_wait();
            if (rc) return rc;
            timer.resolve();
            if (score) {
                const auto *ptr = static_cast<const uint8_t *>(s.storage.contents);
                const size_t count = (a.block - 1)*c.top_k;
                std::memcpy(a.cand_ids_out, ptr + s.ids.offset, count * sizeof(int32_t));
                std::memcpy(a.scores_out, ptr + s.scores.offset, count * c.top_k * sizeof(float));
            }
            return 0;
        };
        int result;
        try {
            result = run();
        } catch (const std::exception &) {
            if (cb.pass.enc4_obj || cb.pass.enc3) cb.pass.discard();
            result = -4;
        }
        for (auto buf : borrowed) ctx->remove_resident_dynamic(buf);
        if (!borrowed.empty()) ctx->commit_residency_sets();
        return result;
    }
};

GlimmerDF2Engine *glimmer_df2_create(LamqMetalContext *ctx, const GlimmerDF2Model *model,
                                     char *error, size_t error_size) {
    if (!ctx || !ctx->supports_metal4 || !model) return nullptr;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx->mu);
        try {
            auto eng = std::make_unique<GlimmerDF2Engine>();
            eng->ctx = ctx;
            eng->setup(*model);
            return eng.release();
        } catch (const std::exception &e) {
            if (error && error_size) std::snprintf(error, error_size, "%s", e.what());
            return nullptr;
        }
    }
}

void glimmer_df2_destroy(GlimmerDF2Engine *eng, int context_alive) {
    if (!eng) return;
    @autoreleasepool {
        if (!context_alive) {
            eng->ctx = nullptr;
            delete eng;
        } else {
            std::lock_guard<std::mutex> lock(eng->ctx->mu);
            delete eng;
        }
    }
}

int glimmer_df2_append_kv(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Append) : -1; }
}
int glimmer_df2_forward_block(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Forward) : -1; }
}
int glimmer_df2_propose(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Propose) : -1; }
}
int glimmer_df2_sync_propose(GlimmerDF2Engine *eng, const GlimmerDF2Args *args) {
    @autoreleasepool { return eng && args ? eng->execute(*args, Mode::Sync) : -1; }
}
double glimmer_df2_last_gpu_ms(const GlimmerDF2Engine *eng) {
    return eng ? eng->timer.ms : 0.0;
}
