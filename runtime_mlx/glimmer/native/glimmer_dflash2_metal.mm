#import "glimmer_dflash2_metal.h"
#import "glimmer_metal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>

namespace {
using U = uint32_t;
using B = LamqBufRef;
using Grid = MTLSize;
using PSO = id<MTLComputePipelineState>;

constexpr U BF = 16, ZP = 17, CERT4 = 104, CERT5 = 105;
constexpr U splits = 16, max_extra = 512;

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
    bool stq_s4() const { return kind == 48 && M % 128 == 0; }
    bool reg_q4(U t) const {
        return tiled() || ((kind == 4 || kind == ZP) && K % 256 == 0 && t > 2);
    }
    bool cert() const { return kind == CERT4 || kind == CERT5; }
    bool cert_reg() const { return kind == CERT5 && (flags & 64); }
    bool cert5_affine() const { return kind == CERT5 && (flags & 1) && !(flags & 32) && !(flags & 64); }
};

struct Projection {
    const Linear &linear;
    B dst;
};

struct Layer {
    B input_ln, post_ln, q_norm, k_norm, att_base, mlp_base;
    Linear qkv, kv, q, k, v, o, gate_up, gate, up, down, att_conv, mlp_conv;
};

// Use a separate scratch arena. A target rollback can still need the target's scratch.
struct Arena {
    B tree;
    id<MTLBuffer> storage = nil;
    B x, norm, u, coeff, qkv, k, v, q_rot, k_blk, v_blk, partial, lse, attn;
    B proj, gate_up, act, taps, logits, ids_part, vals_part, ids, unary, sel, scores, extra_ids;
    std::vector<B> packed, kv;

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
        gate_up = take(4*T*I);
        act = take(2*T*I);
        taps = take(2*T*c.fc.K);
        // A single large slot handles FC, O and down. All parallel inputs have width H.
        packed.push_back(take(2*T*lamq_align_up(std::max({H, I, Q, c.fc.K}), 128)));
        while (packed.size() < std::max(3u, 2*c.layers))
            packed.push_back(take(2*T*lamq_align_up(H, 128)));
        for (U i = 0; i < c.layers; ++i) kv.push_back(take(4*T*V));
        logits = take(std::max<size_t>(4*g*c.vocab, 1u << 20));
        extra_ids = take(4*max_extra);
        ids_part = take(4*g*parts*c.top_k);
        vals_part = take(4*g*parts*c.top_k);
        ids = take(4*g*c.top_k);
        unary = take(4*g*c.top_k);
        sel = take(2*g*c.rank);
        scores = take(4*g*c.top_k*c.top_k);
        tree = take(16*8*sizeof(float));
        storage = [ctx->device newBufferWithLength:off options:MTLResourceStorageModeShared];
        check(storage != nil, "Failed to allocate DFlash-2 scratch");
        ctx->ensure_resident_static(storage);
        for (B *b : {&x,&norm,&u,&coeff,&qkv,&k,&v,&q_rot,&k_blk,&v_blk,&partial,&lse,
                     &attn,&proj,&gate_up,&act,&taps,&extra_ids,&logits,&ids_part,&vals_part,
                     &ids,&unary,&sel,&scores,&tree}) b->buf = storage;
        for (B &b : packed) b.buf = storage;
        for (B &b : kv) b.buf = storage;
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
    U eps, log_theta;
    B hidden_norm, norm, mask, ids;
    Linear fc, selector, pred, succ, head, shortlist_head;
    std::vector<Projection> append_ops;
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
        if (l.cert_reg()) {
            check(lm && (d.flags & 1) && m % 64 == 0 && k % 64 == 0, "Invalid Cert5 tiles");
            l.w[0] = bind(d.w[0], n * 13 / 16);
            return l;
        }
        if (l.tiled()) check(m % 32 == 0 && k % 256 == 0, "Invalid DFlash-2 NAX tile dimensions");
        if (l.stq()) {
            check(!lm && !table, "Unsupported PAIR1 head");
            const size_t kp = lamq_align_up(k, 128), mp = lamq_align_up(m, 128);
            l.w[0] = bind(d.w[0], kp * mp * d.kind / 128);
            l.w[1] = bind(d.w[1], kp * (d.flags & 1u ? 4 : 2));
            l.w[2] = bind(d.w[2], mp * (d.flags & 2u ? 4 : 2));
            l.short_batch = ctx->pso(("lamq_stq_gemv_" + fmt + "_bf16").c_str());
            l.tile16 = l.stq_s4() ? ctx->pso("lamq_df2_stq_nax_3bit_bf16")
                                  : ctx->pso(("lamq_stq_nax_" + fmt + "_bf16").c_str());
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
              c.top_k <= c.shortlist && c.vocab <= 64 * 4096 && c.shortlist <= c.vocab && d.fc.K && d.fc.K % H == 0,
              "Invalid DFlash-2 dimensions");
        eps = bits(c.eps);
        log_theta = bits(std::log(c.theta));
        const U parts = std::min(64u, div_up(c.vocab, 512));
        hidden_norm = bind(d.hidden_norm, H*2);
        norm = bind(d.norm, H*2);
        mask = bind(d.mask, H*2);
        if (d.ids.data.ptr) ids = bind(d.ids, c.shortlist*4);
        fc = bind(d.fc, H, d.fc.K);
        selector = bind(d.selector, c.rank, H);
        pred = bind(d.pred, c.vocab, c.rank, false, true);
        succ = bind(d.succ, c.vocab, c.rank, false, true);
        check(pred.kind == succ.kind && pred.flags == succ.flags, "Incompatible Markov tables");
        head = bind(d.head, c.vocab, H, true);
        check(!head.tiled(), "Full-vocabulary head must support row gathers");
        if (d.shortlist_head.kind) {
            shortlist_head = bind(d.shortlist_head, c.shortlist, H, true);
            const bool cert_tiles = head.cert() && (head.flags & 1) && !(c.shortlist % 64)
                                    && (shortlist_head.flags & 32);
            check(head.kind == shortlist_head.kind && (head.flags ^ shortlist_head.flags) ==
                  (shortlist_head.tiled() ? 4u : cert_tiles ? 32u : shortlist_head.cert_reg() ? 64u : 0u),
                  "Incompatible shortlist head");
        }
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
        if (shortlist_head.cert_reg()) {
            Invocation cb;
            cb.dummy = s.x;
            const auto &w = head.w;
            check(cb.pass.begin(ctx, true), "Cannot start Cert5 head packing");
            cb.run("lamq_df2_pack_cert5", grid(c.shortlist/32, H/64), 32,
                   {w[0], w[1], w[2], w[3], ids, shortlist_head.w[0]},
                   {H/64, ids.buf ? 1u : 0u}, false);
            check(cb.pass.commit_and_wait() == 0, "Cannot pack Cert5 head");
        }
        for (U i = 0; i < c.layers; ++i) {
            const Layer &l = layers[i];
            B kv = s.kv[i];
            if (l.kv.kind) {
                append_ops.push_back({l.kv, kv});
            } else {
                kv.length /= 2;
                append_ops.push_back({l.k, kv});
                kv.offset += kv.length;
                append_ops.push_back({l.v, kv});
            }
        }
        timer.setup(ctx->device);
    }

    void q4(Invocation &cb, const Linear &l, U t, B packed, B out, U rows,
            U stride = 0, U offset = 0, B remap = {}) {
        const char *name = stride
            ? (l.kind == ZP ? "lamq_df2_zp16_reg_f32" : "lamq_df2_q4_reg_f32")
            : (l.kind == ZP ? "lamq_df2_zp16_reg_bf16" : "lamq_df2_q4_reg_bf16");
        cb.run(name, grid(div_up(rows, 32)), 128, {packed,l.w[0],l.w[1],l.w[2],remap,out},
               {t, rows, l.K, l.flags | (remap.buf ? 2u : 0u), stride ? stride : rows, offset}, false);
    }

    // All projections in a batch read the same input. STQ requires one FWHT per
    // scale vector, whereas Q4 and ZP16 can share a single swizzled activation.
    void project(Invocation &cb, U t, B x, std::span<const Projection> ops,
                 U gate_flags = 0, bool fence = true) {
        B shared{};
        bool packed = false;
        for (U i = 0; i < ops.size(); ++i) {
            const Linear &l = ops[i].linear;
            if (l.stq()) {
                const U it = div_up(l.K, 128)*8, op = div_up(l.M, 128)*4;
                cb.run(t == 1 ? "lamq_stq_fwht128_pre_bf16_to_f32" : "lamq_stq_pack_nax_in_bf16",
                       grid(it/8, t == 1 ? 1 : 16), 32, {x, l.w[1], s.packed[i]},
                       {t, l.K, l.M, it, op, l.flags | gate_flags, 0, 0}, false);
                packed = true;
            } else if (l.reg_q4(t) && !shared.buf) {
                shared = s.packed[i];
                cb.run("lamq_df2_pack_q4_x", grid(l.K/64), 128, {x, shared},
                       {t, l.M, l.K, 0}, false);
                packed = true;
            }
        }
        if (packed) cb.pass.barrier();
        for (U i = 0; i < ops.size(); ++i) {
            const auto &[l, out] = ops[i];
            const U m = l.M, k = l.K, fmt = l.kind;
            if (l.stq()) {
                const U it = div_up(k, 128)*8, op = div_up(m, 128)*4;
                cb.run(t == 1 ? l.short_batch : l.tile16, grid(op/4), t == 1 || l.stq_s4() ? 512 : 256,
                       {s.packed[i], l.w[0], l.w[2], out}, {t, k, m, it, op, l.flags, 0, 0}, false);
            } else if (l.reg_q4(t)) {
                q4(cb, l, t, shared, out, m);
            } else if (t <= 2 || k % 64) {
                const U rows = fmt == 4 || fmt == ZP ? 8 : 4;
                cb.run(l.short_batch, grid(div_up(m, rows), div_up(t, 4)), 128,
                       {x, l.w[0], l.w[1], l.w[2], out}, {t, m, k, l.flags | (fmt << 8)}, false);
            } else {
                PSO p = t <= 8 ? l.tile8 : l.tile16;
                if (fmt == BF)
                    cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], out}, {t, m, k, 0}, false);
                else
                    cb.run(p, grid(div_up(m, 64)), 128, {x, l.w[0], l.w[1], l.w[2], out},
                           {t, m, k, l.flags}, false);
            }
        }
        if (fence) cb.pass.barrier();
    }

    void linear(Invocation &cb, const Linear &l, U t, B x, B out, U gate_flags = 0, bool fence = true) {
        const Projection op{l, out};
        project(cb, t, x, {&op, 1}, gate_flags, fence);
    }

    void rms(Invocation &cb, U t, B x, B w, B y) {
        cb.run("lamq_df2_rmsnorm_bf16", grid(t), 256, {x,w,y}, {t,c.H,eps,0});
    }

    void append(Invocation &cb, const GlimmerDF2Args &a) {
        const U t = a.n_keep;
        if (a.tap_mtl_buf && a.tap_rows[t-1]) {
            auto &pass = cb.pass;
            pass.set_pso(ctx->pso("lamq_df2_gather_taps_bf16"));
            pass.set_buf(0, cb.aux);
            pass.set_buf(1, s.taps);
            pass.set_bytes(2, a.tap_rows, sizeof(a.tap_rows));
            pass.set_bytes(3, &fc.K, sizeof(U));
            pass.dispatch_tgs(grid(div_up(fc.K, 256), t), grid(256));
            pass.barrier();
            cb.aux = s.taps;
        }
        linear(cb, fc, t, cb.aux, s.proj);
        rms(cb, t, s.proj, hidden_norm, s.norm);
        std::initializer_list<U> cfg{t, a.seen, a.seen + a.rope_delta, a.cap, a.ring_cap,
                                     c.KV, c.D, eps, log_theta, 3, 0, 0};
        project(cb, t, s.norm, append_ops);
        U next = 0;
        for (U i = 0; i < c.layers; ++i) {
            const auto &l = layers[i];
            B k = append_ops[next++].dst;
            if (l.kv.kind) {
                cb.run("lamq_df2_store_kv_ring_bf16", grid(t*c.KV), c.D,
                       {k, l.k_norm, cb.kr[i], cb.vr[i]}, cfg, false);
            } else {
                B v = append_ops[next++].dst;
                cb.run("lamq_df2_store_kv_split_ring_bf16", grid(t*c.KV), c.D,
                       {k, v, l.k_norm, cb.kr[i], cb.vr[i]}, cfg, false);
            }
        }
        cb.pass.barrier();
    }

    void conv(Invocation &cb, U t, B input, B base, B output, U residual) {
        bool vec = !(c.conv_group % 4);
        cb.run(vec ? "lamq_df2_gconv_2tap_v4_bf16" : "lamq_df2_gconv_2tap_bf16",
               grid(div_up(t*c.H, vec ? 1024 : 256)), 256,
               {input, s.coeff, base, s.x, output}, {t, c.H, c.conv_group, residual, residual, 0, 0, 0});
    }

    void post(Invocation &cb, U t, B base) {
        if (c.conv_group) conv(cb, t, s.proj, base, s.x, 1);
        else cb.run("lamq_df2_res_add_bf16", grid(div_up(t*c.H, 256)), 256,
                    {s.x, s.proj, s.x}, {t*c.H,0,0,0});
    }

    B pre_normed(Invocation &cb, U t, const Linear &kernel, B base) {
        if (!c.conv_group) return s.norm;
        linear(cb, kernel, t, s.norm, s.coeff);
        conv(cb, t, s.norm, base, s.u, 0);
        return s.u;
    }

    void post_rms(Invocation &cb, U t, B base, B next_ln, B next_out) {
        if (c.conv_group && !(c.H % 4) && !(c.conv_group % 4)) {
            cb.run("lamq_df2_gconv_res_rms_bf16", grid(t), 256,
                   {s.proj, s.coeff, base, s.x, next_ln, next_out},
                   {t, c.H, c.conv_group, 1, 1, eps, 0, 0});
        } else {
            post(cb, t, base);
            rms(cb, t, s.x, next_ln, next_out);
        }
    }

    void attention(Invocation &cb, const GlimmerDF2Args &a, U i, U seen) {
        const Layer &l = layers[i];
        const U t = a.block;
        const B x = pre_normed(cb, t, l.att_conv, l.att_base);
        std::initializer_list<U> cfg{t, c.Q, c.KV, c.D, seen + a.rope_delta, eps, log_theta, 7};
        Grid prep = grid(t*(c.Q+c.KV));
        if (l.qkv.kind) {
            linear(cb, l.qkv, t, x, s.qkv);
            cb.run("lamq_df2_prep_qkv_rope_bf16", prep, c.D,
                   {s.qkv, l.q_norm, l.k_norm, s.q_rot, s.k_blk, s.v_blk}, cfg);
        } else {
            const Projection ops[] = {{l.q, s.qkv}, {l.k, s.k}, {l.v, s.v}};
            project(cb, t, x, ops);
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
        post_rms(cb, t, l.att_base, l.post_ln, s.norm);
    }

    void mlp(Invocation &cb, U i, U t) {
        const Layer &l = layers[i];
        const B x = pre_normed(cb, t, l.mlp_conv, l.mlp_base);
        const bool vec = c.I % 4 == 0;
        const Grid groups = grid(div_up(t*c.I, vec ? 1024 : 256));
        const size_t bytes = 2ull*t*c.I;
        B up{s.storage, s.gate_up.offset + bytes, bytes};
        if (l.gate_up.kind) {
            linear(cb, l.gate_up, t, x, s.gate_up);
        } else {
            const Projection ops[] = {{l.gate, s.gate_up}, {l.up, up}};
            project(cb, t, x, ops);
        }
        if (l.down.stq() && vec) {
            linear(cb, l.down, t, s.gate_up, s.proj, l.gate_up.kind ? 8u : 16u);
        } else {
            if (l.gate_up.kind)
                cb.run(vec ? "lamq_df2_swiglu_v4_bf16" : "lamq_df2_swiglu_bf16",
                       groups, 256, {s.gate_up, s.act}, {t, c.I, 0, 0});
            else
                cb.run(vec ? "lamq_df2_swiglu_split_v4_bf16" : "lamq_df2_swiglu_split_bf16",
                       groups, 256, {s.gate_up, up, s.act}, {t, c.I, 0, 0});
            linear(cb, l.down, t, s.act, s.proj);
        }
        const bool last = i + 1 == c.layers;
        post_rms(cb, t, l.mlp_base, last ? norm : layers[i + 1].input_ln,
                 last && cb.out.buf ? cb.out : s.norm);
    }

    void forward(Invocation &cb, const GlimmerDF2Args &a) {
        rms(cb, a.block, s.x, layers[0].input_ln, s.norm);
        for (U i = 0; i < c.layers; ++i) {
            attention(cb, a, i, a.seen + a.n_keep);
            mlp(cb, i, a.block);
        }
    }

    void shortlist(Invocation &cb, const Linear &l, B x, U g, U m, U stride, U offset, B remap) {
        const auto &w = l.w;
        const Grid groups = grid(div_up(m, 64));
        PSO p = g <= 8 ? l.tile8 : l.tile16;
        const U flags = l.flags | (l.cert() && (l.flags & 24u) ? 4u : 0u);
        // Rank raw logits. Only the final top-K merge applies the multiplier and softcap.
        std::initializer_list<U> cfg{g, m, c.H, remap.buf ? 1u : 0u, bits(1.f), 0,
                                     l.kind, flags, stride, offset};
        if (l.cert_reg()) {
            cb.run("lamq_df2_cert5_reg_f32", grid(div_up(m, 128)), 128, {x,w[0],s.logits}, cfg, false);
        } else if (l.cert5_affine() && c.H % 64 == 0) {
            cb.run("lamq_df2_cert5_full_reg_f32", grid(div_up(m, 128)), 128,
                   {x,w[0],w[1],w[2],w[3],remap,s.logits}, cfg, false);
        } else if ((l.kind == 4 || l.kind == ZP) && c.H % 256 == 0) {
            q4(cb, l, g, x, s.logits, m, stride, offset, remap);
        } else if (l.kind == BF) {
            if (c.H % 64)
                cb.run("lamq_df2_shortlist_score_bf16", grid(div_up(m, 8), div_up(g, 4)), 128,
                       {x,w[0],remap,s.logits}, cfg, false);
            else
                cb.run(p, groups, 128, {x,w[0],remap,s.logits}, cfg, false);
        } else if (l.cert()) {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],w[3],w[4],remap,s.logits}, cfg, false);
        } else {
            cb.run(p, groups, 128, {x,w[0],w[1],w[2],remap,s.logits}, cfg, false);
        }
    }

    void propose(Invocation &cb, const GlimmerDF2Args &a) {
        const U g = a.block - 1, k = c.top_k;
        const bool full = a.vocab_tier == 1;
        const U base = full ? c.vocab : c.shortlist;
        const U count = base + (full ? 0 : a.extra_count);
        const U parts = std::min(64u, div_up(count, 512));
        const bool compact = !full && shortlist_head.kind;
        const bool reg = compact && shortlist_head.cert_reg();
        const bool cert5_full_reg = head.cert5_affine() && c.H % 64 == 0;
        B x{s.storage, s.norm.offset + 2*c.H, 2*g*c.H}, input = x;
        bool selector_ran = false;
        if (head.cert() && (head.flags & 24u)) {
            input = s.u;
            cb.run("lamq_df2_cert_input_f16", grid(div_up(c.H, 128), g), 32,
                   {x,head.w[5],input}, {g,base,c.H,head.flags >> 3});
        } else if (reg || cert5_full_reg || ((head.kind == 4 || head.kind == ZP) && c.H % 256 == 0)) {
            if (selector.reg_q4(g)) {
                input = s.packed[0]; // Selector packs this same activation below.
            } else {
                // Run BF16/STQ selector concurrently with Q4/Cert5 input packing.
                linear(cb, selector, g, x, s.sel, 0, false);
                selector_ran = true;
                input = s.packed[1];
                cb.run("lamq_df2_pack_q4_x", grid(c.H/64), 128, {x,input}, {g,base,c.H,0});
            }
        }
        if (!selector_ran) linear(cb, selector, g, x, s.sel, 0, false);
        const Linear &primary = compact ? shortlist_head : head;
        const bool primary_uses_packed = reg || (primary.cert5_affine() && c.H % 64 == 0)
            || ((primary.kind == 4 || primary.kind == ZP) && c.H % 256 == 0)
            || (head.cert() && (head.flags & 24u));
        shortlist(cb, primary, primary_uses_packed ? input : x, g, base, count, 0,
                  full || compact ? B{} : ids);
        if (count > base) {
            const bool tail_uses_packed = cert5_full_reg || ((head.kind == 4 || head.kind == ZP) && c.H % 256 == 0)
                || (head.cert() && (head.flags & 24u));
            shortlist(cb, head, tail_uses_packed ? input : x, g, a.extra_count, count, base, s.extra_ids);
        }
        cb.pass.barrier();
        std::initializer_list<U> cfg{g, count, parts, k, !full && ids.buf ? 1u : 0u,
                                     bits(c.out_mult), bits(c.softcap), base};
        cb.run("lamq_df2_topk_part_f32", grid(parts,g), 256, {s.logits, s.ids_part, s.vals_part}, cfg);
        cb.run("lamq_df2_topk_merge_f32", grid(g), 256,
               {s.ids_part, s.vals_part, ids, s.ids, s.unary, s.extra_ids}, cfg);
        cb.run("lamq_df2_lattice_scores_f32", grid(g,k), 256,
               {s.sel, s.ids, s.unary, pred.w[0], pred.w[1], pred.w[2],
                succ.w[0], succ.w[1], succ.w[2], s.scores},
               {g, a.anchor_id, pred.kind, c.rank, k, pred.flags, 0, 0}, a.tree_cfg != nullptr);
    }

    void select_tree(LamqMtl4Pass &pass, const U *config) {
        PSO p = ctx->pso("lamq_df2_select_tree");
        check(p != nil, "Missing greedy DFlash-2 tree pipeline");
        pass.set_pso(p);
        pass.set_buf(0, s.ids);
        pass.set_buf(1, s.scores);
        pass.set_buf(2, s.tree);
        pass.set_bytes(3, config, 128*sizeof(U));
        pass.dispatch_tgs(grid(1), grid(256));
    }

    B input(void *buffer, size_t offset, size_t bytes) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffer;
        check(b && b.device == ctx->device && offset <= b.length && bytes <= b.length - offset,
              "Invalid target Metal buffer");
        return B{b, offset, bytes};
    }

    int rollback(Invocation &cb, const GlimmerDF2Args &a) {
        auto &pass = cb.pass;
        auto restore = [&]() {
            // The target ends its SWA restore dispatches with a barrier.
            return a.encode_rollback_fn(a.target_eng, &pass, a.target_cache_desc,
                                        a.n_keep, a.target_start_pos);
        };
        if (!a.compact_target_kv) return restore();

        const auto &cache = *static_cast<const GlimmerCacheDesc *>(a.target_cache_desc);
        const U n = a.target_num_layers, h = a.target_n_kv_heads, d = a.target_head_dim;
        const U bits = cache.global_bits, last = a.tap_rows[a.n_keep - 1];
        const U swa = std::popcount(a.target_swa_mask);
        if (!n || n > 64 || (n < 64 && (a.target_swa_mask >> n)) ||
            !h || !d || d > 256 || d % 32 || (bits && bits != 4 && bits != 8) ||
            !a.tap_mtl_buf || last < a.n_keep || last >= 16 ||
            (swa && (cache.swa_window <= last || 4ull*swa*h*d*a.n_keep > s.logits.length)) ||
            (swa < n && cache.global_cap <= uint64_t(a.target_start_pos) + last)) return -2;

        // Match LamqDf2TargetKV. Each dispatch covers every layer of its kind.
        struct TargetKV {
            U start, keep, heads, dim, window, cap, bits, n_swa, rows[16];
            struct { uint64_t k, v, ks, kb, vs, vb; } layers[64];
        } kv{a.target_start_pos, a.n_keep, h, d, cache.swa_window, cache.global_cap, bits, swa};
        std::memcpy(kv.rows, a.tap_rows, sizeof(kv.rows));
        auto address = [&](const LamqPtrView *table, U i, size_t bytes) {
            check(table && table[i].ptr && table[i].nbytes >= bytes, "Invalid target cache");
            auto b = ctx->wrap(table[i], true);
            check(b.buf != nil, "Cannot bind target cache");
            return b.buf.gpuAddress + b.offset;
        };
        const U width = bits ? d*bits/16 : d;
        for (U i = 0, si = 0, gi = swa; i < n; ++i) {
            const bool sliding = (a.target_swa_mask >> i) & 1;
            auto &v = kv.layers[sliding ? si++ : gi++];
            const size_t bytes = sliding ? 2ull*h*d*kv.window : 2ull*h*width*kv.cap;
            v.k = address(cache.k_cache, i, bytes);
            v.v = address(cache.v_cache, i, bytes);
            if (!sliding && bits) {
                const size_t meta = 2ull*h*(d/32)*kv.cap;
                v.ks = address(cache.k_scale, i, meta);
                v.kb = address(cache.k_bias, i, meta);
                v.vs = address(cache.v_scale, i, meta);
                v.vb = address(cache.v_bias, i, meta);
            }
        }
        auto dispatch = [&](const char *name, Grid groups, U threads, bool ring) {
            PSO p = ctx->pso(name);
            check(p != nil, "Missing target compaction pipeline");
            pass.set_pso(p);
            pass.set_bytes(0, &kv, sizeof(kv));
            // The logit arena stays idle until after the entire draft forward pass.
            if (ring) pass.set_buf(1, s.logits);
            pass.dispatch_tgs(groups, grid(threads));
        };
        const Grid rings = grid(a.n_keep, h, swa);
        if (swa) {
            dispatch("lamq_df2_compact_swa_gather_bf16", rings, d, true);
            pass.barrier();
        }
        if (int rc = restore()) return rc;
        if (swa) dispatch("lamq_df2_compact_swa_scatter_bf16", rings, d, true);
        if (swa < n) dispatch("lamq_df2_compact_global_kv", grid(1, h, n-swa), width, false);
        pass.barrier();
        return 0;
    }

    int execute(const GlimmerDF2Args &a, Mode mode) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        const bool sync = mode == Mode::Sync || mode == Mode::Append;
        const bool draft = mode != Mode::Append;
        const bool score = mode == Mode::Propose || mode == Mode::Sync;
        if (a.tree_cfg) {
            const auto *cfg = a.tree_cfg;
            if (!score || !a.tree_out || cfg[0] != a.block - 1 || cfg[1] != c.top_k || c.top_k > 16 ||
                cfg[2] > 15 || !cfg[3] || cfg[3] > cfg[2] || cfg[4] > 15 || cfg[5] > 16) return -2;
        }
        if (!a.k || !a.v || a.cap > a.ring_cap || a.ring_cap < c.window ||
            a.cap < std::min(a.ring_cap, a.seen + a.n_keep) ||
            (draft && (!a.block || a.block > c.max_block || a.anchor_id >= c.vocab)) ||
            (score && (a.block < 2 || !a.cand_ids_out || !a.scores_out)) ||
            (sync ? (!a.n_keep || a.n_keep > 16) : (a.n_keep != 0)) ||
            (a.compact_target_kv && !a.encode_rollback_fn) ||
            (a.encode_rollback_fn && (!sync || !a.target_eng || !a.target_cache_desc))) return -2;

        if (score) {
            if (a.vocab_tier > 1 || a.extra_count > max_extra) return -2;
            if (a.vocab_tier == 0 && a.extra_count) {
                if (!a.extra_ids || a.extra_count > c.vocab - c.shortlist) return -2;
                for (U i = 0; i < a.extra_count; ++i)
                    if (U(a.extra_ids[i]) >= c.vocab) return -2;
                auto *ptr = static_cast<uint8_t *>(s.storage.contents);
                std::memcpy(ptr + s.extra_ids.offset, a.extra_ids, a.extra_count * sizeof(int32_t));
            }
        }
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
            if (draft) {
                // Append and target rollback do not read the masked block.
                cb.run("lamq_df2_init_block_bf16", grid(div_up(a.block*c.H, 256)), 256,
                       {cb.anchor, cb.embed, {}, mask, s.x},
                       {a.block, c.H, cb.embed.buf ? 1u : 0u, 0, a.anchor_id}, !sync);
            }
            if (a.encode_rollback_fn) {
                const int rc = rollback(cb, a);
                if (rc) { pass.discard(); return rc; }
            }
            if (sync) append(cb, a); // The final ring write includes a dispatch barrier.
            if (draft) forward(cb, a);
            if (score) propose(cb, a);
            if (a.tree_cfg) select_tree(pass, a.tree_cfg);
            timer.mark(pass, 1);
            int rc = pass.commit_and_wait();
            if (rc) return rc;
            timer.resolve();
            if (score) {
                const auto *ptr = static_cast<const uint8_t *>(s.storage.contents);
                const size_t count = (a.block - 1)*c.top_k;
                std::memcpy(a.cand_ids_out, ptr + s.ids.offset, count * sizeof(int32_t));
                std::memcpy(a.scores_out, ptr + s.scores.offset, count * c.top_k * sizeof(float));
                if (a.tree_cfg) std::memcpy(a.tree_out, ptr + s.tree.offset, 16*8*sizeof(float));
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

// The Hessian couples each position only to the common slope. Eliminate the
// 15 independent intercepts before solving for the slope (Schur complement).
extern "C" void glimmer_df2_fit_tree(const double (*labels)[4], uint32_t count, double *theta,
                                     const double *prior, const double *precision) {
    using Vec = std::array<double, 16>;
    auto loss = [&](const double *x) {
        double sum = 0;
        for (uint32_t j = 0; j < 16; ++j) {
            double d = x[j] - prior[j];
            sum += .5 * precision[j] * d * d;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = labels[i]; // offset index, logit(q), accepted, cap
            double z = x[0] * r[1] + x[uint32_t(r[0])];
            double e = std::exp(-std::abs(z));
            double p = z < 0 ? e / (1 + e) : 1 / (1 + e);
            if (r[3] < 1 && p >= r[3]) {
                double cap = std::clamp(r[3], 1e-6, 1 - 1e-6);
                sum -= std::log(r[2] ? cap : 1 - cap);
            } else {
                sum += std::log1p(e) + std::max(0., r[2] ? -z : z);
            }
        }
        return sum;
    };
    double current = loss(theta);
    for (int iter = 0; iter < 16; ++iter) {
        Vec diag, cross{}, grad, step, trial;
        for (uint32_t j = 0; j < 16; ++j) {
            diag[j] = precision[j];
            grad[j] = precision[j] * (theta[j] - prior[j]);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = labels[i];
            uint32_t j = uint32_t(r[0]);
            double p = 1 / (1 + std::exp(-theta[0] * r[1] - theta[j]));
            if (r[3] < 1 && p >= r[3]) continue;
            double w = p * (1 - p), d = p - r[2];
            diag[0] += w * r[1] * r[1];
            diag[j] += w;
            cross[j] += w * r[1];
            grad[0] += d * r[1];
            grad[j] += d;
        }
        for (unsigned j = 1; j < 16; ++j) {
            diag[0] -= cross[j] * cross[j] / diag[j];
            grad[0] -= cross[j] * grad[j] / diag[j];
        }
        step[0] = grad[0] / diag[0];
        double largest = std::abs(step[0]);
        for (unsigned j = 1; j < 16; ++j) {
            step[j] = (grad[j] - cross[j] * step[0]) / diag[j];
            largest = std::max(largest, std::abs(step[j]));
        }
        for (double scale = 1;; scale *= .5) {
            if (scale * largest <= 1e-8) return;
            for (unsigned j = 0; j < 16; ++j) trial[j] = theta[j] - scale * step[j];
            double value = loss(trial.data());
            if (value <= current) {
                std::copy(trial.begin(), trial.end(), theta);
                current = value;
                break;
            }
        }
    }
}
