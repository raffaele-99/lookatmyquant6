#include "glimmer_prefill.h"

#include <algorithm>
#include <chrono>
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

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
// Publish only complete libraries. A driver can accept the source and then
// reject a particular NAX pipeline, in which case retry everything with 4.0.
bool compile_41(LamqMetalContext *ctx, const char *tag, NSString *source) API_AVAILABLE(macos(27.0)) {
    if (ctx->libs.contains(tag)) return true;
    auto opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeFast;
    auto lib = [ctx->device newLibraryWithSource:source options:opts error:nullptr];
    if (!lib) return false;
    decltype(ctx->psos) pending;
    for (NSString *name in lib.functionNames) {
        if (ctx->psos.contains(name.UTF8String)) continue;
        auto fn = [lib newFunctionWithName:name];
        if (!fn || fn.functionType != MTLFunctionTypeKernel) continue;
        auto desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        if (ctx->archive) desc.binaryArchives = @[ctx->archive];
        auto state = [ctx->device newComputePipelineStateWithDescriptor:desc
                         options:MTLPipelineOptionNone reflection:nullptr error:nullptr];
        if (!state) return false;
        pending.emplace(name.UTF8String, state);
        if ([ctx->archive addComputePipelineFunctionsWithDescriptor:desc error:nullptr])
            ctx->archive_dirty = true;
    }
    ctx->psos.merge(pending);
    ctx->libs.emplace(tag, lib);
    return true;
}
#endif

struct AneHook {
    GlimmerPrefillAneFfnFn fn;
    void *user;
};
struct AneAttnHook {
    GlimmerPrefillAneAttnFn fn;
    void *user;
};
std::mutex hook_mu;
std::unordered_map<LamqMetalContext *, AneHook> hooks;
std::unordered_map<LamqMetalContext *, AneAttnHook> qg_hooks;
std::unordered_map<LamqMetalContext *, AneAttnHook> linear_hooks;

// Continue appending to the same allocator. Reset only when all prior commands completed.
bool continue_after_ane(LamqMtl4Pass &pass, bool reset_allocator = false) {
    if (@available(macOS 26.0, *)) {
        auto ctx = pass.ctx;
        auto alloc = (id<MTL4CommandAllocator>)ctx->alloc4_obj;
        if (reset_allocator) [alloc reset];
        auto cb = (id<MTL4CommandBuffer>)ctx->cb4_obj;
        [cb beginCommandBufferWithAllocator:alloc];
        auto enc = [cb computeCommandEncoder];
        if (!enc) {
            [cb endCommandBuffer];
            return false;
        }
        [enc setArgumentTable:(id<MTL4ArgumentTable>)ctx->arg_table4_obj];
        pass.enc4_obj = enc;
        pass.cur_pso = nil;
        return true;
    }
    return false;
}

int try_ane(LamqMetalContext *ctx, const GlimmerProjection *proj, uint32_t count,
            LamqBufRef x, LamqBufRef y, LamqMtl4Pass *pass = nullptr, uint32_t layer = UINT32_MAX) {
    AneHook hook;
    {
        std::lock_guard lock(hook_mu);
        auto it = hooks.find(ctx);
        if (it == hooks.end()) return 1;
        hook = it->second;
    }
    const auto &c = proj[0].cfg;
    uint64_t signal = 0;
    GlimmerPrefillAneFfnArgs args{
        layer, count, c.m, c.din, proj[count - 1].cfg.din, c.x_is_f16,
        GLIMMER_ANE_FFN_PROBE_ONLY, 0, (__bridge void *)x.buf, x.offset,
        (__bridge void *)y.buf, y.offset, (__bridge void *)ctx->sync_event, ctx->sync_val, &signal};
    int rc = hook.fn(ctx, proj, &args, hook.user);
    if (rc) return rc;
    if (pass) {
        if (pass->commit_async()) return -5;
        args.wait_value = pass->async_sig;
    }
    args.flags = 0;
    signal = 0;
    const auto start = std::chrono::steady_clock::now();
    rc = hook.fn(ctx, proj, &args, hook.user);
    if (pass) {
        // The callback waits on the producer event. A declined submission still needs that dependency.
        if (!rc && signal > ctx->sync_val) ctx->sync_val = signal;
        pass->wait_before_commit_sig = ctx->sync_val;
        if (rc < 0 || !continue_after_ane(*pass, rc == 0)) return rc < 0 ? rc : -5;
        return rc;
    }
    if (rc) return rc;
    if (signal > ctx->sync_val) {
        ctx->sync_val = signal;
        if (![ctx->sync_event waitUntilSignaledValue:signal timeoutMS:60000]) return -5;
    }
    ctx->last_gpu_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return 0;
}

int try_ane_attn(LamqMetalContext *ctx,
                 const std::unordered_map<LamqMetalContext *, AneAttnHook> &table,
                 const GlimmerProjection *proj, uint32_t count,
                 LamqBufRef x, LamqBufRef y, LamqBufRef yg,
                 LamqMtl4Pass &pass, uint32_t layer,
                 GlimmerPrefillConcurrentGpuFn gpu_fn = nullptr, void *gpu_ctx = nullptr) {
    AneAttnHook hook;
    {
        std::lock_guard lock(hook_mu);
        auto it = table.find(ctx);
        if (it == table.end()) return 1;
        hook = it->second;
    }
    const auto &c = proj[0].cfg;
    uint64_t signal = 0;
    GlimmerPrefillAneAttnArgs args{
        layer, count, c.m, c.din, c.dout, c.x_is_f16, GLIMMER_ANE_FFN_PROBE_ONLY, 0,
        (__bridge void *)x.buf, x.offset, (__bridge void *)y.buf, y.offset,
        (__bridge void *)ctx->sync_event, ctx->sync_val, &signal,
        yg.buf ? (__bridge void *)yg.buf : nullptr, yg.buf ? yg.offset : 0ull,
        gpu_fn, gpu_ctx};
    int rc = hook.fn(ctx, proj, &args, hook.user);
    if (rc) return rc;
    if (pass.commit_async()) return -5;
    args.wait_value = pass.async_sig;
    args.flags = 0;
    signal = 0;
    rc = hook.fn(ctx, proj, &args, hook.user);
    if (!rc && signal > ctx->sync_val) ctx->sync_val = signal;
    pass.wait_before_commit_sig = ctx->sync_val;
    if (rc < 0 || !continue_after_ane(pass, rc == 0)) return rc < 0 ? rc : -5;
    return rc;
}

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
    LamqBufRef w, a, b, d{};
    bool bind(LamqMetalContext *ctx, const GlimmerProjection &proj) {
        const auto mask = proj.cfg.file_mask;
        w = ctx->wrap(proj.weights, false, mask & 1);
        a = ctx->wrap(proj.first, false, mask & 2);
        b = ctx->wrap(proj.second, false, mask & 4);
        if (proj.cfg.kind == GLIMMER_PREFILL_BF12) {
            d = ctx->wrap(proj.third, false, mask & 8);
            if (!d.buf) return false;
        }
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
constexpr size_t kSmallWorkspaceLimit = 64u << 20;
constexpr uint32_t kSmallArenaRows = 256;
constexpr uint32_t kDirectRows = 512;
constexpr uint32_t kMaxRows = 2048;
constexpr uint32_t kPairSlab = 384;

uint32_t linear_slab(uint32_t m) {
    // At 1024 rows a 384-column slab launches 48 complete 64x128 tiles.
    return m >= 1024 && m < kMaxRows ? 384 : 512;
}

size_t scratch_budget(uint32_t m) {
    // At larger M, leave room for slab-major X and two live pairs of dot products.
    return m <= 512 ? kScratchLimit : kScratchLimit + 32768ull * std::min(m, kMaxRows);
}

void trim_scratch(LamqMetalContext *ctx, size_t budget) {
    if (ctx->scratch_cap <= budget) return;
    ctx->remove_resident_static(ctx->scratch_buf);
    ctx->scratch_buf = nil;
    ctx->scratch_cap = 0;
}

// Separate from the standalone projection arena. The session owns both the buffer and its residency.
struct PrefillWorkspace {
    LamqBufRef scratch, norm, qkvg[4], tiles, staged[2], sub;

    bool bind(LamqMetalContext *ctx, const GlimmerPrefillForwardArgs &a);
};

std::mutex workspace_mu;
std::unordered_map<LamqMetalContext *, id<MTLBuffer>> workspaces;

void release_workspace(LamqMetalContext *ctx, size_t keep_bytes = 0) {
    std::lock_guard lock(workspace_mu);
    auto it = workspaces.find(ctx);
    if (it == workspaces.end() || (keep_bytes && it->second.length <= keep_bytes)) return;
    ctx->remove_resident_static(it->second);
    workspaces.erase(it);
}

bool PrefillWorkspace::bind(LamqMetalContext *ctx, const GlimmerPrefillForwardArgs &a) {
    const size_t h = size_t(a.m) * a.hidden * 2, kv = size_t(a.m) * a.n_kv * 256;
    const size_t q = kv * 16, padded = lamq_align_up(a.m, 4) * a.n_kv * 4096;
    // Up to 256 rows fit all 19,968 rotated channels in kScratchLimit; 257..512 rows keep
    // the 40 MiB arena so direct STQ stays single-chunk within the 64 MiB workspace cap.
    const size_t arena = a.m <= kSmallArenaRows ? kScratchLimit :
                         std::max<size_t>(40u << 20, scratch_budget(a.m) + (8u << 20));
    // Attention overwrites raw Q. O and MLP reuse the dead gate, query tiles and staged KV.
    const size_t tail = std::max(h, q + padded + 2 * kv);
    const size_t bytes = arena + h + q + 2 * kv + tail;
    if (a.m <= 512 && bytes > kSmallWorkspaceLimit) return false;
    std::lock_guard lock(workspace_mu);
    auto &buf = workspaces[ctx];
    if (buf.length < bytes || (a.m <= 512 && buf.length > kSmallWorkspaceLimit)) {
        if (buf) ctx->remove_resident_static(buf);
        buf = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return false;
        ctx->ensure_resident_static(buf);
    }
    // Count any retained standalone projection arena against the same cap.
    if (a.m <= 512) trim_scratch(ctx, kSmallWorkspaceLimit - buf.length);
    scratch = {buf, 0, arena};
    norm = {buf, arena, h};
    qkvg[0] = {buf, arena + h, q};
    qkvg[1] = {buf, arena + h + q, kv};
    qkvg[2] = {buf, arena + h + q + kv, kv};
    qkvg[3] = {buf, arena + h + q + 2 * kv, q};
    tiles = {buf, qkvg[3].offset + q, padded};
    staged[0] = {buf, tiles.offset + padded, kv};
    staged[1] = {buf, staged[0].offset + kv, kv};
    sub = {buf, qkvg[3].offset, h};
    return true;
}

bool valid(const GlimmerProjection &proj) {
    const auto &[c, w, a, b, d] = proj;
    if (!w.ptr || !a.ptr || !b.ptr) return false;
    // The maximum possible dot product must fit in signed int32.
    if (!c.m || !c.din || !c.dout || c.din > c.k || c.dout > c.n ||
        c.k > 131072 || c.n > (1u << 20)) return false;
    const uint64_t elems = uint64_t(c.k) * c.n;
    if (c.kind == GLIMMER_PREFILL_BF12) {
        return c.din == c.k && c.dout == c.n && !(c.k % 8) && c.k < 65536 &&
               c.e_base <= 241 && w.nbytes == elems && a.nbytes == elems / 2 &&
               b.nbytes && !(b.nbytes % 4) && b.nbytes / 4 <= UINT32_MAX &&
               d.ptr && d.nbytes == (c.n + 1) * 4;
    }
    if (c.k % 64) return false;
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

struct BF12Params {
    uint32_t m, k, n, start, width, e_base, esc_count;
};

// QKVG temporarily stores both K/V slabs in the second STQ slot and the dot buffers.
int bf12_stage(LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, const Weights &weights,
               LamqBufRef x, LamqBufRef y, size_t offset, uint32_t start, uint32_t width,
               bool unpack, LamqBufRef workspace = {}) {
    auto ctx = pass.ctx;
    auto sc = workspace.buf ?: ctx->scratch_buf;
    offset += workspace.offset;
    BF12Params p{c.m, c.k, c.n, start, width, c.e_base, uint32_t(weights.b.length / 4)};
    if (unpack) {
        auto kernel = ctx->pso(c.x_is_f16 ? "glimmer_dequant_bf12_f16" : "glimmer_dequant_bf12_bf16");
        if (!kernel) return -2;
        pass.set_pso(kernel);
        pass.set_buf(0, weights.w);
        pass.set_buf(1, weights.a);
        pass.set_buf(2, weights.b);
        pass.set_buf(3, weights.d);
        pass.set_buf(4, sc, offset);
        pass.set_bytes(5, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(width, 1, 1), MTLSizeMake(256, 1, 1));
        return 0;
    }
    const uint32_t bm = width > 256 && c.m >= 128 && c.m <= 512 ? 128 : 64;
    const uint32_t bn = bm == 128 || width <= 256 ? 64 : 128;
    char name[64];
    snprintf(name, sizeof(name), "glimmer_bf12_%s%ux%u_%s",
             c.m % bm || width % bn ? "tail_" : "", bm, bn, c.x_is_f16 ? "f16" : "bf16");
    auto kernel = ctx->pso(name);
    if (!kernel) return -2;
    pass.set_pso(kernel);
    pass.set_buf(0, x);
    pass.set_buf(1, sc, offset);
    pass.set_buf(2, y);
    pass.set_bytes(3, &p, sizeof(p));
    pass.dispatch_tgs(MTLSizeMake((width + bn - 1) / bn, (c.m + bm - 1) / bm, 1),
                      MTLSizeMake(128, 1, 1));
    return 0;
}

int encode_bf12(LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, const Weights &weights,
                LamqBufRef x, LamqBufRef y, size_t budget, LamqBufRef workspace = {}) {
    const size_t stride = 2 * c.k;
    const uint32_t slab = static_cast<uint32_t>(std::min<size_t>({c.n, 768, budget / (2 * stride) / 64 * 64}));
    if (!slab) return -3;
    const uint32_t slabs = (c.n + slab - 1) / slab;
    if (!workspace.buf && !pass.ctx->ensure_scratch(stride * slab * std::min(slabs, 2u))) return -3;
    auto stage = [&](uint32_t i, bool unpack) {
        return bf12_stage(pass, c, weights, x, y, (i % 2) * stride * slab,
                          i * slab, std::min(slab, c.n - i * slab), unpack, workspace);
    };
    for (uint32_t i = 0; i <= slabs; ++i) {
        if (i && stage(i - 1, false)) return -2;
        if (i < slabs && stage(i, true)) return -2;
        pass.barrier();
    }
    return 0;
}

enum class Input { Standard, GateUp, SplitGateUp, Rotated };

// Direct NAX keeps each PAIR1 right operand in registers. Only the packed
// input and INT32 result need space for the last, partially filled panel.
constexpr uint32_t kDirectTile = 64;

uint32_t direct_rows(uint32_t m) {
    return static_cast<uint32_t>(lamq_align_up(m, kDirectTile));
}

// Bound each INT32 slot to 312 tiles. At 177 rows this gives 1,664
// columns, an exact divisor of both Glimmer projection widths.
uint32_t direct_slab(uint32_t rows) {
    return 312 * 16 / (rows / kDirectTile) / 128 * 128;
}

// Prepare a row batch and select its weight decoder. Direct panels include
// the NAX multiply. Staged panels only unpack into the arena.
enum class StqInput { Staged, Direct, Rotated };

id<MTLComputePipelineState> prepare_stq(
    LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, const Weights &weights,
    LamqBufRef x, LamqBufRef rotated, size_t scales, uint32_t m, Params &p, LamqBufRef workspace,
    StqInput input = StqInput::Staged) {
    const bool direct = input != StqInput::Staged;
    const bool pre_rotated = input == StqInput::Rotated;
    char name[48];
    snprintf(name, sizeof(name), direct ? "glimmer_stq_direct_%u" : "glimmer_dequant_i8_%u", c.kind);
    auto decode = pass.ctx->pso(name);
    auto quant = pass.ctx->pso(pre_rotated ? "glimmer_rotated_pack_quant" :
                               direct ? "glimmer_stq_pack_quant" : "glimmer_stq_quant");
    if (!decode || !quant) return nil;
    const auto flags = c.x_is_f16 | (c.suh_is_f32 << 2) | (c.svh_is_f32 << 3);
    p = {m, c.k, pre_rotated ? c.k : c.din, c.dout, 0, 0, c.kind, flags, 0, c.k, 0};
    pass.set_pso(quant);
    pass.set_buf(0, x);
    pass.set_buf(1, weights.a);
    pass.set_buf(2, rotated);
    pass.set_buf(3, workspace.buf ?: pass.ctx->scratch_buf, workspace.offset + scales);
    pass.set_bytes(4, &p, sizeof(p));
    pass.dispatch_tgs(MTLSizeMake(direct ? direct_rows(m) : m, 1, 1), MTLSizeMake(512, 1, 1));
    return decode;
}

void dispatch_direct(LamqMtl4Pass &pass, id<MTLComputePipelineState> gemm, const Params &p,
                     LamqBufRef x, LamqBufRef w, LamqBufRef dot) {
    pass.set_pso(gemm);
    pass.set_buf(0, x);
    pass.set_buf(1, w);
    pass.set_buf(2, dot);
    pass.set_bytes(3, &p, sizeof(p));
    pass.dispatch_tgs(MTLSizeMake(direct_rows(p.m) / kDirectTile, p.width / 16, 1), MTLSizeMake(32, 1, 1));
}

void dispatch_stq_post(LamqMtl4Pass &pass, id<MTLComputePipelineState> post, const Params &p,
                       LamqBufRef dot, size_t scales, LamqBufRef svh, LamqBufRef y) {
    pass.set_pso(post);
    pass.set_buf(0, dot);
    pass.set_buf(1, dot.buf, scales);
    pass.set_buf(2, svh);
    pass.set_buf(3, y);
    pass.set_bytes(4, &p, sizeof(p));
    pass.dispatch_tgs(MTLSizeMake((p.width + 511) / 512, p.m, 1), MTLSizeMake(128, 1, 1));
}

// Decline before encoding when a very wide input needs the staged row schedule.
int encode_direct(LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, LamqBufRef x,
                  const Weights &weights, LamqBufRef y, size_t budget, LamqBufRef workspace,
                  StqInput input) {
    const uint32_t rows = direct_rows(c.m);
    const size_t xs = size_t(rows) * c.k, yi = xs + lamq_align_up(c.m * 4, 256);
    if (yi >= budget) return 1;
    const uint32_t slab = static_cast<uint32_t>(std::min<size_t>({c.n, direct_slab(rows), (budget - yi) / (rows * 4) / 128 * 128}));
    if (!slab) return 1;
    auto ctx = pass.ctx;
    auto post = ctx->pso("glimmer_stq_post_fwht128_slab");
    if (!post) return -2;
    const size_t bytes = size_t(slab) * rows * 4;
    auto sc = workspace.buf ?: ctx->ensure_scratch(yi + bytes);
    if (!sc) return -3;
    const LamqBufRef packed{sc, workspace.offset, xs}, dot{sc, workspace.offset + yi, bytes};
    Params p;
    auto gemm = prepare_stq(pass, c, weights, x, packed, xs, c.m, p, workspace, input);
    if (!gemm) return -2;
    pass.barrier();
    for (p.start = 0; p.start < c.n; p.start += slab) {
        p.width = std::min(slab, c.n - p.start);
        dispatch_direct(pass, gemm, p, packed, weights.w, dot);
        pass.barrier();
        dispatch_stq_post(pass, post, p, dot, workspace.offset + xs, weights.b, y);
        pass.barrier();
    }
    return 0;
}

// All projections in a command buffer reuse the same arena. The final barrier
// of each wave retires its writes before any subsequent projection starts.
int encode(LamqMtl4Pass &pass, const GlimmerPrefillConfig &c, LamqBufRef bx,
           const Weights &weights, LamqBufRef by, size_t budget = 0,
           Input input = Input::Standard, uint32_t k0 = 0,
           LamqBufRef workspace = {}, uint32_t width = 0) {
    auto ctx = pass.ctx;
    if (!budget) budget = workspace.buf ? workspace.length : scratch_budget(c.m);
    if (c.kind == GLIMMER_PREFILL_BF12)
        return input == Input::Standard ? encode_bf12(pass, c, weights, bx, by, budget, workspace) : -1;
    const auto &[bw, ba, bb, bd] = weights;
    const bool stq = c.kind >= 32;
    const bool rotated = input == Input::Rotated;
    const uint32_t k = rotated ? width : c.k;
    if (stq && c.m <= kDirectRows && input == Input::Standard) {
        int rc = encode_direct(pass, c, bx, weights, by, budget, workspace, StqInput::Direct);
        if (rc <= 0) return rc;
    }
    const bool small = stq && !rotated && c.n <= 256 && !(c.m % 64) && c.k < 16384;
    const bool tall = !small && (stq ? c.m < 1024 : c.k > c.n && c.m >= 128);
    const uint32_t bm = tall ? 128 : 64, bn = tall || small ? 64 : 128;
    const uint32_t alignment = stq ? 128 : bn;
    uint32_t chunks = 1;
    // Sum the down dot products in INT32 before the single inverse transform.
    if (rotated && k >= 16384 && !(k % 384)) chunks = 3;
    else if (rotated && k >= 8192 && !(k % 256)) chunks = 2;
    if (!rotated && c.k >= 16384) {
        if (stq && !(c.k % 512)) chunks = 4;
        else if (!(c.k % 384)) chunks = 3;
    }
    const uint32_t chunk = k / chunks;
    const bool fused_affine = (!stq && chunks == 1);
    const bool q4_2d = (c.kind == GLIMMER_PREFILL_Q4_G64 || c.kind == GLIMMER_PREFILL_ZP16);
    const uint32_t flags = c.x_is_f16 | (c.scales_is_f16 << 1) |
                           (c.suh_is_f32 << 2) | (c.svh_is_f32 << 3);
    char name[64];
    snprintf(name, sizeof(name), "glimmer_dequant_i8_%u", c.kind);
    auto dequant = ctx->pso(name);
    auto amax = ctx->pso(c.kind == GLIMMER_PREFILL_ZP16 ? "glimmer_zp16_amax" : "glimmer_affine_amax");
    const bool swiglu = input == Input::GateUp || input == Input::SplitGateUp;
    const bool need_fwht = stq && !rotated;
    auto quant = ctx->pso(swiglu ? (need_fwht ? "glimmer_stq_swiglu_quant" : "glimmer_affine_swiglu_quant")
                                 : (need_fwht ? "glimmer_stq_quant" : "glimmer_affine_quant"));
    const char *out_suf = c.x_is_f16 ? "f16" : "bf16";
    char gname[64], tname[64];
    if (fused_affine) {
        snprintf(gname, sizeof(gname), "glimmer_i8_fused_%s_%s", tall ? "128x64" : "64x128", out_suf);
        snprintf(tname, sizeof(tname), "glimmer_i8_fused_tail_%s_%s", tall ? "128x64" : "64x128", out_suf);
    } else {
        snprintf(gname, sizeof(gname), "glimmer_i8_%s", small ? "64x64" : tall ? "128x64" : "64x128");
        snprintf(tname, sizeof(tname), "glimmer_i8_tail_%s", tall ? "128x64" : "64x128");
    }
    auto gemm = ctx->pso(gname);
    auto add = ctx->pso(tall ? "glimmer_i8_add_128x64" : "glimmer_i8_add_64x128");
    auto tail = ctx->pso(tname);
    auto tail_add = ctx->pso(tall ? "glimmer_i8_tail_add_128x64" : "glimmer_i8_tail_add_64x128");
    auto post = ctx->pso(stq ? "glimmer_stq_post_fwht128_slab" : "glimmer_affine_post");
    if (!dequant || !amax || !quant || !gemm || !add || !tail || !tail_add || !post) return -2;

    // Budget the activation, row scales, weights AND (when needed) int32 output in one arena.
    // Only activation rows need splitting for very wide projections.
    uint32_t rows = std::min(kMaxRows, c.m);
    size_t slab = 0;
    for (;;) {
        const size_t fixed = lamq_align_up(size_t(rows) * k, 256) + lamq_align_up(rows * 4, 256);
        const size_t per_col = chunk + (fused_affine ? 0 : size_t(rows) * 4);
        const size_t reserve = fixed + (stq ? 0 : c.n * sizeof(float));
        if (reserve < budget) {
            const size_t cols = (budget - reserve) / per_col;
            const size_t cap = stq ? linear_slab(rows) : 2048;
            slab = cols >= c.n && chunks == 1 && c.n <= cap
                ? c.n : std::min(cap, cols / 2 / alignment * alignment);
        }
        if (slab || rows <= 1) break;
        rows /= 2;
    }
    if (!slab) return -3;
    slab = std::min<size_t>(slab, c.n);
    const size_t xs = workspace.offset + lamq_align_up(size_t(rows) * k, 256);
    const size_t wi = xs + lamq_align_up(rows * 4, 256);
    const size_t slots = slab < c.n || chunks > 1 ? 2 : 1;
    const size_t yi = wi + slots * slab * chunk;
    const size_t ws = yi + (fused_affine ? 0 : slots * slab * rows * 4);
    const size_t needed = ws - workspace.offset + (stq ? 0 : c.n * sizeof(float));
    if (needed > budget || (rotated && rows != c.m)) return -3;
    auto sc = workspace.buf ?: ctx->ensure_scratch(needed);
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
        Params p{std::min(rows, c.m - uint32_t(row)), k, rotated ? k : c.din, c.dout,
                 0, 0, c.kind, flags, uint32_t(row), c.k, 0};
        pass.set_pso(quant);
        pass.set_buf(0, bx);
        pass.set_buf(1, ba);
        pass.set_buf(2, sc, workspace.offset);
        pass.set_buf(3, sc, xs);
        if (swiglu) {
            p.k0 = input == Input::GateUp ? c.din : c.m * c.din;
            if (input == Input::GateUp) p.flags |= 16;
        }
        dispatch(4, p, p.m, 1, 512);
        if (swiglu || rotated || (!stq && !row)) pass.barrier();
        if (rotated && k0) p.flags |= 32;

        // In each wave NAX consumes slab i-1 while the ALUs unpack slab i
        // and finish slab i-2. The two scratch slots have disjoint live ranges.
        const size_t count = ((c.n + slab - 1) / slab) * chunks;
        p.k = chunk;
        auto select = [&](size_t i) {
            p.start = uint32_t((i / chunks) * slab);
            p.k0 = uint32_t((i % chunks) * chunk);
            p.total_k = k;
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
                    pass.set_buf(0, sc, workspace.offset);
                    pass.set_buf(1, sc, wi + prev * slab * chunk);
                    pass.set_buf(2, sc, xs);
                    pass.set_buf(3, sc, ws + p.start * 4);
                    pass.set_buf(4, by);
                    dispatch(5, p, (p.width + bn - 1) / bn, (p.m + bm - 1) / bm, 128);
                } else {
                    const bool accumulate = p.k0 != 0;
                    pass.set_pso(edge ? (accumulate ? tail_add : tail) : (accumulate ? add : gemm));
                    pass.set_buf(0, sc, workspace.offset);
                    pass.set_buf(1, sc, wi + prev * slab * chunk);
                    pass.set_buf(2, sc, yi + ((i - 1) / chunks % slots) * slab * rows * 4);
                    dispatch(3, p, (p.width + bn - 1) / bn, (p.m + bm - 1) / bm, 128);
                }
            }
            if (i < count) {
                select(i);
                p.k0 += k0;
                p.total_k = c.k;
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

id<MTLComputePipelineState> stq_gemm(LamqMetalContext *ctx, uint32_t m, uint32_t bm) {
    if (bm == 128) return ctx->pso(m % 128 ? "glimmer_i8_tail_128x64" : "glimmer_i8_128x64");
    return ctx->pso(m % 64 ? "glimmer_i8_tail_64x128" : "glimmer_i8_64x128");
}

// Each chunk owns complete 128-channel Hadamard blocks. Accumulate the
// independent down projections after the inverse transform.
struct GluParams {
    Params gate, up;
    uint32_t inter, down_f32, shift, chunk;
};

int encode_stq_rows(LamqMtl4Pass &pass, const GlimmerProjection *proj, const Weights *weights,
                    LamqBufRef x, LamqBufRef y, uint32_t count, uint32_t m, LamqBufRef workspace) {
    auto ctx = pass.ctx;
    auto sc = workspace.buf;
    auto down = proj[count - 1].cfg;
    down.m = m;
    const bool packed = count == 2;
    const auto &g = proj[0].cfg;
    const auto &u = proj[count - 2].cfg;
    const uint32_t shift = packed ? down.din % 128 : 0;
    const bool direct = m <= kDirectRows && !shift;
    const uint32_t rows = direct ? direct_rows(m) : m;
    const size_t row_scale = lamq_align_up(m * 4, 256);
    const size_t rot = size_t(rows) * g.k;
    const size_t fixed = (count - 1) * (rot + row_scale);
    if (fixed >= workspace.length) return 1;
    const size_t scales = workspace.length - (count - 1) * row_scale;
    const size_t available = workspace.length - fixed;
    // Each of two slots owns both projections. Unpack, NAX and SwiGLU
    // overlap without overwriting a pending weight or dot product.
    const size_t stride = 4 * ((direct ? 0 : g.k) + rows * 4);
    const uint32_t padding = shift ? 128 : 0;
    uint32_t chunk = down.k;
    uint32_t slab = 0;
    while (chunk) {
        const size_t input = size_t(m) * chunk;
        // Quantise the intermediate once per row, then reuse its space for down weights.
        const size_t quant = lamq_align_up(size_t(rows) * chunk, 256) + row_scale;
        const size_t down_slots = 2 * 128 * (chunk + 4 * m);
        const uint32_t min_slab = chunk > 4096 ? 256 : 128;
        if (available >= quant + std::max(2 * input, down_slots) &&
            available >= 2 * input + stride * (min_slab + padding)) {
            const size_t cols = (available - 2 * input) / stride - padding;
            slab = static_cast<uint32_t>(std::min<size_t>({direct ? direct_slab(rows) : kPairSlab, chunk, cols / 128 * 128}));
            break;
        }
        // Prefer equal halves to a narrow tail in the larger row batches.
        chunk = chunk > 8192 ? static_cast<uint32_t>(lamq_align_up(chunk / 2, 128)) : chunk - 128;
    }
    if (!slab) return 1;
    const size_t wsize = direct ? 0 : size_t(slab + padding) * g.k;
    const size_t dot = size_t(slab + padding) * rows * 4;
    auto swiglu = ctx->pso("glimmer_stq_swiglu_slab");
    const bool tall = m < 512 || (m < 1024 && slab < 384);
    const uint32_t bm = tall ? 128 : 64, bn = tall ? 64 : 128;
    auto gemm = direct ? nil : stq_gemm(ctx, m, bm);
    if ((!direct && !gemm) || !swiglu) return -2;
    Params p[2];
    LamqBufRef rotated[2];
    id<MTLComputePipelineState> decode[2];
    for (unsigned j = 0; j < count - 1; ++j) {
        rotated[j] = {sc, workspace.offset + available + j * rot, rot};
        decode[j] = prepare_stq(pass, proj[j].cfg, weights[j], x, rotated[j],
                                scales + j * row_scale, m, p[j], workspace,
                                direct ? StqInput::Direct : StqInput::Staged);
        if (!decode[j]) return -2;
    }
    if (packed) {
        rotated[1] = rotated[0];
        p[1] = p[0];
        decode[1] = decode[0];
    }
    auto wi = [&](uint32_t i, uint32_t j) { return workspace.offset + (2 * (i % 2) + j) * wsize; };
    auto yi = [&](uint32_t i, uint32_t j) { return workspace.offset + 4 * wsize + (2 * (i % 2) + j) * dot; };
    for (uint32_t k0 = 0; k0 < down.k; k0 += chunk) {
        const uint32_t k = std::min(chunk, down.k - k0);
        const size_t bytes = 2ull * m * k;
        const LamqBufRef inter{sc, workspace.offset + available - bytes, bytes};
        const uint32_t n = (k + slab - 1) / slab;
        auto select = [&](uint32_t i) {
            p[0].start = k0 + i * slab;
            p[0].width = std::min(slab, k - i * slab);
            p[1].start = p[0].start + (packed ? down.din - shift : 0);
            p[1].width = std::min(p[0].width + padding, u.n - p[1].start);
        };
        for (uint32_t t = 0; t < n + 2; ++t) {
            if (t && t <= n) {
                select(t - 1);
                if (!direct) pass.set_pso(gemm);
                // Start each wave with the previous wave's last input.
                for (unsigned side = 0; side < 2; ++side) {
                    const unsigned j = side ^ (t & 1);
                    if (direct) {
                        dispatch_direct(pass, decode[j], p[j], rotated[j], weights[packed ? 0 : j].w,
                                        {sc, yi(t - 1, j), dot});
                        continue;
                    }
                    pass.set_buf(0, rotated[j]);
                    pass.set_buf(1, sc, wi(t - 1, j));
                    pass.set_buf(2, sc, yi(t - 1, j));
                    pass.set_bytes(3, &p[j], sizeof(Params));
                    pass.dispatch_tgs(MTLSizeMake(p[j].width / bn, (m + bm - 1) / bm, 1),
                                      MTLSizeMake(128, 1, 1));
                }
            }
            // Consume the previous dots before unpacking more weights into cache.
            if (t >= 2) {
                const uint32_t i = t - 2;
                select(i);
                GluParams glu{p[0], p[1], down.din, down.suh_is_f32, shift, k};
                pass.set_pso(swiglu);
                for (unsigned j = 0; j < 2; ++j) {
                    pass.set_buf(j, sc, yi(i, j));
                    pass.set_buf(2 + j, sc, workspace.offset + scales + (packed ? 0 : j * row_scale));
                    pass.set_buf(4 + j, weights[packed ? 0 : j].b);
                }
                pass.set_buf(6, weights[count - 1].a);
                pass.set_buf(7, sc, inter.offset + size_t(i) * slab * 2);
                pass.set_bytes(8, &glu, sizeof(glu));
                pass.dispatch_tgs(MTLSizeMake(m, direct ? p[1].width / 128 : 1, 1),
                                  MTLSizeMake(direct ? 32 : p[1].width / 4, 1, 1));
            }
            if (!direct && t < n) {
                select(t);
                for (unsigned j = 0; j < 2; ++j) {
                    pass.set_pso(decode[j]);
                    pass.set_buf(0, weights[packed ? 0 : j].w);
                    pass.set_buf(1, sc, wi(t, j));
                    pass.set_bytes(2, &p[j], sizeof(Params));
                    pass.dispatch_tgs(MTLSizeMake(g.k / 64, p[j].width / 32, 1), MTLSizeMake(128, 1, 1));
                }
            }
            pass.barrier();
        }
        // The pack barrier retires inter before the dot products reuse it.
        // Split K retains the staged accumulation across complete Hadamard blocks.
        int rc = direct && k == down.k
            ? encode_direct(pass, down, inter, weights[count - 1], y, available, workspace, StqInput::Rotated)
            : 1;
        if (rc > 0) rc = encode(pass, down, inter, weights[count - 1], y, available,
                                Input::Rotated, k0, workspace, k);
        if (rc) return rc;
    }
    return 0;
}

int encode_mlp(LamqMtl4Pass &pass, const GlimmerProjection *proj, const Weights *weights,
               LamqBufRef x, LamqBufRef y, uint32_t count, LamqBufRef workspace = {}) {
    if (!workspace.buf) workspace = {pass.ctx->scratch_buf, 0, pass.ctx->scratch_cap};
    const auto &down = proj[count - 1].cfg;
    const auto &gate = proj[0].cfg;
    const auto &up = proj[count - 2].cfg;
    if (gate.kind >= 32 && up.kind >= 32 && down.kind >= 32 && gate.k == up.k &&
        down.k == lamq_align_up(down.din, 128) && gate.k == lamq_align_up(gate.din, 128)) {
        for (uint32_t row = 0; row < down.m;) {
            uint32_t m = std::min(kMaxRows, down.m - row);
            int rc;
            while ((rc = encode_stq_rows(pass, proj, weights, x, y, count, m, workspace)) > 0) {
                if (m == 1) return -3;
                m /= 2;
            }
            if (rc) return rc;
            x.offset += size_t(m) * gate.din * 2;
            y.offset += size_t(m) * down.dout * 2;
            row += m;
        }
        return 0;
    }
    // Mixed affine projections need an explicit intermediate.
    const size_t inter = down.din;
    const size_t arena = workspace.length;
    const uint32_t max_k = std::max({gate.k, up.k, down.k});
    const size_t reserve = 256ull * max_k + 4ull * std::max({gate.n, up.n, down.n}) + 1024;
    if (reserve >= arena) return -3;
    // Reserve a double-buffered 128-column slab and its dots before sizing the batch.
    const size_t row_bytes = 4 * inter + max_k + 2 * 128 * 4 + 4;
    uint32_t rows = static_cast<uint32_t>(std::min<size_t>({kMaxRows, down.m, (arena - reserve) / row_bytes}));
    if (rows < down.m && rows >= 128) rows = rows / 128 * 128;
    if (!rows) return -3;
    const size_t budget = arena - lamq_align_up(4 * rows * inter, 256);
    for (uint32_t row = 0; row < down.m;) {
        const auto m = std::min(rows, down.m - row);
        LamqBufRef gu{workspace.buf, workspace.offset + budget, 4 * m * inter};
        auto dst = gu;
        for (unsigned j = 0; j < count - 1; ++j) {
            auto c = proj[j].cfg;
            c.m = m;
            int rc = encode(pass, c, x, weights[j], dst, budget, Input::Standard, 0, workspace);
            if (rc) return rc;
            dst.offset += 2 * m * inter;
        }
        auto c = down;
        c.m = m;
        int rc = encode(pass, c, gu, weights[count - 1], y, budget,
                        count == 2 ? Input::GateUp : Input::SplitGateUp, 0, workspace);
        if (rc) return rc;
        x.offset += size_t(m) * proj[0].cfg.din * 2;
        y.offset += size_t(m) * down.dout * 2;
        row += m;
    }
    return 0;
}

// Pair both BF12 projections and both STQ preparations. Feed Q then gate
// through one pipeline to reuse the same rotated input across each run.
// Decline before encoding if the shape needs separate scratch schedules.
int try_encode_qkvg(LamqMtl4Pass &pass, const GlimmerProjection *proj,
                    const Weights *weights, LamqBufRef x, const LamqBufRef *y, LamqBufRef workspace = {}) {
    const auto &q = proj[0].cfg, &g = proj[3].cfg;
    const auto &k = proj[1].cfg, &v = proj[2].cfg;
    if (q.kind < 32 || g.kind < 32 || q.k != g.k || q.n != g.n ||
        k.kind != GLIMMER_PREFILL_BF12 || v.kind != GLIMMER_PREFILL_BF12) return 1;
    auto ctx = pass.ctx;
    const size_t budget = workspace.buf ? workspace.length : ctx->scratch_cap;
    const bool direct = q.m <= kDirectRows;
    const uint32_t rows = direct ? direct_rows(q.m) : q.m;
    const size_t xsize = size_t(rows) * q.k, xs = 2 * xsize;
    const size_t wi = lamq_align_up(xs + 2 * size_t(q.m) * 4, 256);
    const size_t ksize = size_t(k.k) * k.n * 2, kvsize = ksize + size_t(v.k) * v.n * 2;
    if (wi + kvsize >= budget) return 1;
    const size_t cols = std::min((budget - wi) / (2 * (q.k + 4 * size_t(q.m))),
                                 (budget - wi - kvsize) / q.k);
    const uint32_t slab = direct
        ? static_cast<uint32_t>(std::min<size_t>({
              q.n, direct_slab(rows), (budget - wi - kvsize) / (2 * size_t(rows) * 4) / 128 * 128}))
        : static_cast<uint32_t>(std::min<size_t>({linear_slab(q.m), q.n, cols / 128 * 128}));
    if (!slab) return 1;
    const size_t wsize = direct ? 0 : slab * q.k, dsize = size_t(slab) * rows * 4;
    const size_t yi = wi + 2 * wsize, kv = direct ? yi + 2 * dsize : wi + wsize;
    if (kv + kvsize > budget) return 1;
    const bool tall = q.m < 512;
    const uint32_t bm = tall ? 128 : 64, bn = tall ? 64 : 128;
    auto gemm = direct ? nil : stq_gemm(ctx, q.m, bm);
    auto post = ctx->pso("glimmer_stq_post_fwht128_slab");
    if ((!direct && !gemm) || !post) return -2;
    auto sc = workspace.buf ?: ctx->scratch_buf;
    Params p[2];
    LamqBufRef inputs[2], dots[2];
    id<MTLComputePipelineState> decode[2];
    for (unsigned j = 0; j < 2; ++j) {
        inputs[j] = {sc, workspace.offset + j * xsize, xsize};
        dots[j] = {sc, workspace.offset + yi + j * dsize, dsize};
        decode[j] = prepare_stq(pass, proj[j * 3].cfg, weights[j * 3], x, inputs[j],
                                xs + j * q.m * 4, q.m, p[j], workspace,
                                direct ? StqInput::Direct : StqInput::Staged);
        if (!decode[j]) return -2;
    }
    for (bool dequant : {true, false}) {
        for (unsigned i : {1u, 2u}) {
            const auto &c = proj[i].cfg;
            int rc = bf12_stage(pass, c, weights[i], x, y[i], kv + (i == 1 ? 0 : ksize),
                                0, c.n, dequant, workspace);
            if (rc) return rc;
        }
        if (dequant) pass.barrier();
    }
    auto finish = [&](unsigned j, unsigned slot) {
        dispatch_stq_post(pass, post, p[j], dots[slot], workspace.offset + xs + j * q.m * 4,
                          weights[j * 3].b, y[j * 3]);
    };
    if (direct) {
        // K/V and both direct products have disjoint destinations.
        for (uint32_t start = 0; start < q.n; start += slab) {
            for (unsigned j = 0; j < 2; ++j) {
                p[j].start = start;
                p[j].width = std::min(slab, q.n - start);
                dispatch_direct(pass, decode[j], p[j], inputs[j], weights[j * 3].w, dots[j]);
            }
            pass.barrier();
            for (unsigned j = 0; j < 2; ++j) finish(j, j);
            pass.barrier();
        }
        return 0;
    }
    // Both K/V matmuls overlap the first Q unpack. The last Q post
    // overlaps the first gate matmul without a separate drain wave.
    const uint32_t n = (q.n + slab - 1) / slab;
    auto select = [&](uint32_t i) {
        const uint32_t j = i / n;
        p[j].start = (i % n) * slab;
        p[j].width = std::min(slab, q.n - p[j].start);
        return j;
    };
    for (uint32_t i = 0; i < 2 * n + 2; ++i) {
        const size_t cur = i % 2, prev = 1 - cur;
        if (i && i <= 2 * n) {
            const auto j = select(i - 1);
            pass.set_pso(gemm);
            pass.set_buf(0, inputs[j]);
            pass.set_buf(1, sc, workspace.offset + wi + prev * wsize);
            pass.set_buf(2, dots[prev]);
            pass.set_bytes(3, p + j, sizeof(Params));
            pass.dispatch_tgs(MTLSizeMake(p[j].width / bn, (q.m + bm - 1) / bm, 1), MTLSizeMake(128, 1, 1));
        }
        if (i < 2 * n) {
            const auto j = select(i);
            pass.set_pso(decode[j]);
            pass.set_buf(0, weights[j * 3].w);
            pass.set_buf(1, sc, workspace.offset + wi + cur * wsize);
            pass.set_bytes(2, p + j, sizeof(Params));
            pass.dispatch_tgs(MTLSizeMake(q.k / 64, p[j].width / 32, 1), MTLSizeMake(128, 1, 1));
        }
        if (i >= 2) finish(select(i - 2), static_cast<unsigned>(cur));
        pass.barrier();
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
        if (mlp) {
            int rc = try_ane(ctx, proj, count, bx, by[0]);
            if (rc <= 0) return rc;
        }
        // An arena cannot move once the encoder has recorded a GPU address.
        const size_t budget = scratch_budget(first.m);
        if (first.m <= 512) release_workspace(ctx, kSmallWorkspaceLimit - budget);
        trim_scratch(ctx, budget);
        if (count > 1 && !ctx->ensure_scratch(budget)) return -3;
        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        int rc = 0;
        if (mlp) {
            rc = encode_mlp(pass, proj, weights, bx, by[0], count);
        } else {
            rc = count == 4 ? try_encode_qkvg(pass, proj, weights, bx, by) : 1;
            if (rc > 0) {
                rc = 0;
                for (unsigned i = 0; !rc && i < count; ++i)
                    rc = encode(pass, proj[i].cfg, bx, weights[i], by[i]);
            }
        }
        if (rc) {
            pass.discard();
            return rc;
        }
        return pass.commit_and_wait();
    }
}
} // namespace

extern "C" int glimmer_prefill_compile_source(
    LamqMetalContext *ctx, const char *lib_tag, const char *source_utf8, char *err_buf, size_t err_cap) {
    if (!ctx || !source_utf8) return -1;
    std::lock_guard lock(ctx->mu);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *)) {
        @autoreleasepool {
            NSString *src = [NSString stringWithUTF8String:source_utf8];
            if (src && ctx->supports_metal4 && compile_41(ctx, lib_tag ? lib_tag : "anon", src))
                return 0;
        }
    }
#endif
    // The core selects MTLLanguageVersion4_0 on Metal 4 devices.
    std::string error;
    int rc = ctx->compile_source(lib_tag, source_utf8, error);
    if (rc && err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", error.c_str());
    return rc;
}

extern "C" void glimmer_prefill_set_ane_ffn_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneFfnFn fn, void *user_data) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    std::lock_guard registry(hook_mu);
    if (fn) hooks[ctx] = {fn, user_data};
    else hooks.erase(ctx);
}

extern "C" void glimmer_prefill_set_ane_qg_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneAttnFn fn, void *user_data) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    std::lock_guard registry(hook_mu);
    if (fn) qg_hooks[ctx] = {fn, user_data};
    else qg_hooks.erase(ctx);
}

extern "C" void glimmer_prefill_set_ane_linear_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneAttnFn fn, void *user_data) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    std::lock_guard registry(hook_mu);
    if (fn) linear_hooks[ctx] = {fn, user_data};
    else linear_hooks.erase(ctx);
}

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
        release_workspace(ctx);
        release_bindings(ctx);
    }
}

extern "C" void glimmer_prefill_flush_file_residency(LamqMetalContext *ctx) {
    if (!ctx) return;
    std::lock_guard lock(ctx->mu);
    ctx->flush_file_residency();
}

// Both queues read the same immutable file pages. A second bytesNoCopy
// allocation for each page forces the decoder to rewire them for the LM head.
// Retain only matching buffers, never the decoder context or its dynamic maps.
extern "C" void glimmer_prefill_share_weights(
    LamqMetalContext *ctx, LamqMetalContext *decoder,
    const GlimmerPrefillLayerDesc *layers, uint32_t count) {
    if (!ctx || !decoder || !layers || ctx == decoder || ctx->device != decoder->device) return;
    std::scoped_lock lock(ctx->mu, decoder->mu);
    const size_t page = NSPageSize();
    auto share = [&](LamqPtrView view) {
        const auto base = view.ptr & ~(page - 1);
        auto it = decoder->mapped_static_cache.find(base);
        if (it == decoder->mapped_static_cache.end()) return;
        const auto &range = it->second;
        if (range.length != lamq_align_up(view.ptr - base + view.nbytes, page)) return;
        if (ctx->mapped_static_cache.emplace(base, range).second) {
            ctx->mapped_static.push_back(range);
            ctx->ensure_resident_file(range.buf);
        }
    };
    for (uint32_t i = 0; i < count; ++i) {
        for (const auto &p : layers[i].proj) {
            if (p.cfg.file_mask & 1) share(p.weights);
            if (p.cfg.file_mask & 2) share(p.first);
            if (p.cfg.file_mask & 4) share(p.second);
            if (p.cfg.file_mask & 8) share(p.third);
        }
    }
}

namespace {

// Each query row retains 128 FP32 sums, its peak and its normaliser.
// The KV window and the quantised queries each include one FP32 scale per row.
struct FlashPlan {
    size_t state_bytes = 0, kv_bytes = 0, query_bytes = 0;
    uint32_t span = 0;

    FlashPlan(const GlimmerFlashConfig &p, size_t available) {
        if (p.window_size || p.sparse_block_size || p.q_len < 64 || p.kv_len < 4096) return;
        const size_t rows = lamq_align_up(p.q_len, 4) * p.n_heads;
        const size_t carry = rows * 130 * sizeof(float), queries = rows * 132;
        // V also stores 128 signed 16-bit column sums per 64 keys.
        const size_t stride = size_t(p.n_kv) * (2 * 132 + 4);
        if (carry + queries >= available) return;
        const size_t cap = (available - carry - queries) / stride;
        if (cap < 2048) return;
        span = static_cast<uint32_t>(std::min<size_t>({8192, lamq_align_up(p.kv_len, 64), cap}) / 64 * 64);
        state_bytes = carry;
        kv_bytes = span * stride;
        query_bytes = queries;
    }
};

int encode_flash_windows(LamqMtl4Pass &pass, const GlimmerFlashConfig &p, const LamqBufRef *buffers,
                         LamqBufRef qtile, uint32_t bits, uint32_t is_f16, LamqBufRef scratch,
                         const FlashPlan &plan) {
    char name[64];
    const char *suffix = is_f16 ? "f16" : "bf16";
    snprintf(name, sizeof(name), "glimmer_flash_expand_i8_%u_%s", bits, suffix);
    auto expand = pass.ctx->pso(name);
    snprintf(name, sizeof(name), "glimmer_flash_window_i8_%s", suffix);
    auto attend = pass.ctx->pso(name);
    auto prepare = pass.ctx->pso(is_f16 ? "glimmer_flash_prepare_q_i8_f16" : "glimmer_flash_prepare_q_i8_bf16");
    if (!prepare || !expand || !attend) return -2;
    const auto group = MTLSizeMake(256, 1, 1);
    const size_t queries = scratch.offset + plan.state_bytes;
    const size_t dense = queries + plan.query_bytes;
    const LamqBufRef qi{scratch.buf, queries, plan.query_bytes};
    const auto padded = lamq_align_up(p.q_len, 4);
    // Native prep has already tiled the queries. Standalone inputs can use either external layout.
    const struct { GlimmerFlashConfig p; uint32_t tiled; } prep{p, !buffers[0].buf};
    pass.set_pso(prepare);
    pass.set_buf(0, buffers[0].buf ? buffers[0] : qtile);
    pass.set_buf(1, qi);
    pass.set_bytes(2, &prep, sizeof(prep));
    pass.dispatch_tgs(MTLSizeMake(padded * 2, p.n_kv, 1), group);
    for (uint32_t start = 0; start < p.kv_len; start += plan.span) {
        const uint32_t rows = std::min(plan.span, p.kv_len - start);
        const struct { GlimmerFlashConfig p; uint32_t start, span; } w{p, start, plan.span};
        if (start) pass.barrier();
        pass.set_pso(expand);
        for (unsigned i = 0; i < 6; ++i) pass.set_buf(i, buffers[i + 1].buf ? buffers[i + 1] : buffers[1]);
        pass.set_buf(6, scratch.buf, dense);
        pass.set_bytes(7, &w, sizeof(w));
        pass.dispatch_tgs(MTLSizeMake((rows + 63) / 64, 2 * p.n_kv, 1), group);
        pass.barrier();
        pass.set_pso(attend);
        pass.set_buf(0, qi);
        pass.set_buf(1, scratch.buf, dense);
        pass.set_buf(2, scratch.buf, dense + size_t(p.n_kv) * plan.span * 132);
        pass.set_buf(3, p.gated ? buffers[9] : qi);
        pass.set_buf(4, buffers[11]);
        pass.set_buf(5, scratch);
        pass.set_bytes(6, &w, sizeof(w));
        pass.dispatch_tgs(MTLSizeMake(padded / 4, p.n_kv, 1), group);
    }
    return 0;
}

int encode_flash(LamqMtl4Pass &pass, const GlimmerFlashConfig &p, const LamqBufRef *buffers,
                 LamqBufRef qtile, uint32_t bits, uint32_t is_f16, LamqBufRef scratch) {
    const FlashPlan plan(p, scratch.length);
    if (plan.span) return encode_flash_windows(pass, p, buffers, qtile, bits, is_f16, scratch, plan);
    char name[48];
    const uint32_t staged = p.staged_len ? p.staged_len : p.q_len;
    if (p.ring_size && !(p.ring_size % 64 || staged % 64 || p.kv_len % 64 || p.sparse_block_size)) {
        snprintf(name, sizeof(name), "glimmer_flash_ring_%s", is_f16 ? "f16" : "bf16");
    } else {
        snprintf(name, sizeof(name), "glimmer_flash_%u_%s", bits, is_f16 ? "f16" : "bf16");
    }
    auto kernel = pass.ctx->pso(name);
    if (!kernel) return -2;
    pass.set_pso(kernel);
    pass.set_buf(0, qtile);
    for (size_t i = 1; i < 12; ++i) pass.set_buf(i, buffers[i].buf ? buffers[i] : qtile);
    pass.set_bytes(12, &p, sizeof(p));
    pass.dispatch_tgs(MTLSizeMake((p.q_len + 3) / 4, p.n_kv, 1), MTLSizeMake(256, 1, 1));
    return 0;
}

} // namespace

extern "C" int glimmer_prefill_flash_attention(
    LamqMetalContext *ctx, const GlimmerFlashConfig *cfg, const GlimmerActivation buffers[12],
    uint32_t bits, uint32_t is_f16, uint32_t session) {
    if (!lamq_metal_supports_metal4(ctx) || !cfg || !buffers ||
        (bits != 0 && bits != 4 && bits != 8)) return -1;
    const auto &p = *cfg;
    const uint32_t length = p.ring_size ? p.ring_size : p.kv_len;
    const uint32_t staged_len = p.staged_len ? p.staged_len : p.q_len;
    if (!p.q_len || !p.n_kv || p.n_heads != 16ull * p.n_kv || p.kv_stride < length || p.kv_len > INT32_MAX ||
        uint64_t(p.start_pos) + p.q_len > p.kv_len ||
        uint64_t(p.n_heads) * lamq_align_up(p.q_len, 4) > UINT32_MAX / 128 ||
        uint64_t(p.n_kv) * p.kv_stride > UINT32_MAX / 128 ||
        bool(p.sparse_num_blocks) != bool(p.sparse_block_size)) return -1;
    if (p.ring_size && (bits || !p.window_size || p.window_size > p.ring_size ||
                        staged_len < p.q_len || staged_len > p.kv_len ||
                        uint64_t(p.n_kv) * staged_len > UINT32_MAX / 128 ||
                        p.kv_len != p.start_pos + p.q_len)) return -1;

    const size_t q = size_t(p.n_heads) * p.q_len * 256;
    const size_t rows = size_t(p.n_kv - 1) * p.kv_stride + length;
    const size_t kv = rows * (bits ? bits * 16 : 256);
    const size_t scales = bits ? rows * 8 : 0;
    const size_t staged = p.ring_size ? size_t(p.n_kv) * staged_len * 256 : 0;
    const size_t sizes[] = {q, kv, scales, scales, kv, scales, scales, staged, staged,
                            p.gated ? q : 0, p.sparse_num_blocks * sizeof(uint32_t), q};
    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        ScopedBindings bindings{ctx, bool(session)};
        auto prepare = ctx->pso("glimmer_flash_prepare_q");
        if (!prepare) return -2;
        LamqBufRef refs[12]{};
        for (size_t i = 0; i < 12; ++i) {
            if (!sizes[i]) continue;
            if (!buffers[i].view.ptr || buffers[i].view.nbytes < sizes[i]) return -1;
            refs[i] = activation(ctx, buffers[i]);
            if (!refs[i].buf) return -4;
        }
        // NAX consumes four tokens and sixteen heads per tile. Pad the last Q tile only.
        const size_t tiles = (p.q_len + 3) / 4;
        const size_t budget = scratch_budget(p.q_len);
        if (p.q_len <= 512) release_workspace(ctx, kSmallWorkspaceLimit - budget);
        trim_scratch(ctx, budget);
        const FlashPlan plan(p, budget);
        const size_t qbytes = plan.span ? 0 : tiles * 4 * p.n_heads * 256;
        const size_t extra = plan.state_bytes + plan.kv_bytes + plan.query_bytes;
        auto queries = ctx->ensure_scratch(qbytes + extra);
        if (!queries) return -3;
        const auto grid = MTLSizeMake(tiles, p.n_kv, 1);
        const auto group = MTLSizeMake(256, 1, 1);
        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        if (!plan.span) {
            pass.set_pso(prepare);
            pass.set_buf(0, refs[0]);
            pass.set_buf(1, queries);
            pass.set_bytes(2, cfg, sizeof(*cfg));
            pass.dispatch_tgs(grid, group);
            pass.barrier();
        }
        if (int rc = encode_flash(pass, p, refs, {queries, 0, qbytes}, bits, is_f16, {queries, qbytes, extra})) {
            pass.discard();
            return rc;
        }
        return pass.commit_and_wait();
    }
}

namespace {

using Forward = GlimmerPrefillForwardArgs;
struct BoundLayer {
    GlimmerProjection proj[8];
    Weights weights[8];
    LamqBufRef norm[4], freq, kv[6], tap;
    uint32_t norm_mask, count, rows, bits, ring;

    bool bind(LamqMetalContext *ctx, const Forward &a, uint32_t li) {
        const auto &d = a.layers[li];
        const auto &cache = a.caches[li];
        const bool final = li + 1 == a.num_layers && !cache.tap.view.ptr;
        rows = final && a.last_layer_kv_only ? 0 : final && a.last_token_only ? 1 : a.m;
        ring = d.sliding ? a.window : 0;
        bits = d.sliding ? 0 : a.bits;
        count = d.mlp_count;
        if ((count != 2 && count != 3) || (d.sliding && !ring)) return false;
        const uint32_t h = a.hidden, k = a.n_kv * 128, q = k * 16;
        const uint32_t inter = d.proj[4 + count].cfg.din;
        const uint32_t in[] = {h, h, h, h, q, h, count == 2 ? inter : h, inter};
        const uint32_t out[] = {q, k, k, q, h, count == 2 ? 2 * inter : inter, count == 2 ? h : inter, h};
        for (unsigned i = 0; i < 5 + count; ++i) {
            if (!rows && i != 1 && i != 2) continue;
            proj[i] = d.proj[i];
            auto &c = proj[i].cfg;
            c.m = i == 1 || i == 2 ? a.m : rows;
            c.x_is_f16 = a.is_f16;
            if (!valid(proj[i]) || c.din != in[i] || c.dout != out[i] ||
                (i >= 5 && c.kind == GLIMMER_PREFILL_BF12) || !weights[i].bind(ctx, proj[i])) return false;
        }
        norm_mask = d.norm_f32_mask;
        for (unsigned j = 0; j < 4; ++j) {
            if (d.norm[j].nbytes != h * (norm_mask & (1 << j) ? 4u : 2u)) return false;
            norm[j] = ctx->wrap(d.norm[j]);
            if (!norm[j].buf) return false;
        }
        if (d.inv_freq.ptr) {
            if (d.inv_freq.nbytes != 64 * sizeof(float)) return false;
            freq = ctx->wrap(d.inv_freq);
            if (!freq.buf) return false;
        }
        const size_t stride = ring ? ring : a.capacity;
        for (unsigned i = 0; i < 6; ++i) {
            if (!bits && i % 3) continue;
            const size_t row = !bits ? 256 : i % 3 ? 8 : bits * 16;
            if (cache.kv[i].view.nbytes != stride * a.n_kv * row) return false;
            kv[i] = activation(ctx, cache.kv[i]);
            if (!kv[i].buf) return false;
        }
        if (cache.tap.view.ptr) {
            if (cache.tap.view.nbytes != a.output.view.nbytes) return false;
            tap = activation(ctx, cache.tap);
            if (!tap.buf) return false;
        }
        return true;
    }
};

struct NormParams {
    uint32_t width, flags;
    float eps, next_eps;
};

struct PrepParams {
    uint32_t m, q_len, n_kv, start, stride, sliding, rope;
    float eps, qk_scale;
};

struct SparseParams {
    uint32_t candidates, take, recent, n_kv, stride, padded_q, bits;
};

LamqBufRef tail_rows(LamqBufRef x, const Forward &a, uint32_t rows) {
    const size_t offset = size_t(a.m - rows) * a.hidden * 2;
    return {x.buf, x.offset + offset, x.length - offset};
}

int encode_sparse(LamqMtl4Pass &pass, const Forward &a, const PrefillWorkspace &ws,
                  const BoundLayer &l, GlimmerFlashConfig &p, LamqBufRef &blocks) {
    if (!a.global_sparse_k || l.ring || a.start_pos < 2112 || p.kv_len <= a.global_sparse_k + 2048) return 0;
    const uint32_t take = (a.global_sparse_k + 63) / 64, boundary = (a.start_pos - 2048) / 64;
    if (boundary <= take + 1) return 0;
    auto bound = pass.ctx->pso(a.is_f16 ? "glimmer_prefill_bound_f16" : "glimmer_prefill_bound_bf16");
    auto select = pass.ctx->pso("glimmer_prefill_select");
    if (!bound || !select) return -2;
    const SparseParams s{boundary - 1, take, (p.kv_len + 63) / 64 - boundary, a.n_kv,
                         a.capacity, uint32_t(lamq_align_up(l.rows, 4)), a.bits};
    p.sparse_block_size = 64;
    p.sparse_num_blocks = 1 + s.take + s.recent;
    const size_t offset = lamq_align_up(s.candidates * 4, 256);
    blocks = {ws.scratch.buf, offset, size_t(p.sparse_num_blocks) * 4};
    if (offset + blocks.length > ws.scratch.length) return -3;
    pass.set_pso(bound);
    for (unsigned j = 0; j < 3; ++j) pass.set_buf(j, l.kv[j].buf ? l.kv[j] : l.kv[0]);
    pass.set_buf(3, ws.tiles);
    pass.set_buf(4, ws.scratch);
    pass.set_bytes(5, &s, sizeof(s));
    const auto grid = MTLSizeMake(s.candidates, 1, 1), group = MTLSizeMake(32, 1, 1);
    pass.dispatch_tgs(grid, group);
    pass.barrier();
    pass.set_pso(select);
    pass.set_buf(0, ws.scratch);
    pass.set_buf(1, blocks);
    pass.set_bytes(2, &s, sizeof(s));
    pass.dispatch_tgs(grid, group);
    pass.barrier();
    return 0;
}

struct ConcurrentKvCtx {
    LamqMtl4Pass *pass;
    const BoundLayer *layer;
    const PrefillWorkspace *ws;
    bool done;
};

int run_concurrent_kv(void *ud) {
    auto *c = static_cast<ConcurrentKvCtx *>(ud);
    auto &pass = *c->pass;
    const auto &l = *c->layer;
    const auto &ws = *c->ws;
    if (!continue_after_ane(pass, true)) return -5;
    int rc = 0;
    const auto &k = l.proj[1].cfg, &v = l.proj[2].cfg;
    const size_t ksize = size_t(k.k) * k.n * 2, kvsize = ksize + size_t(v.k) * v.n * 2;
    if (k.kind == GLIMMER_PREFILL_BF12 && v.kind == GLIMMER_PREFILL_BF12 && kvsize <= ws.scratch.length) {
        for (bool dequant : {true, false}) {
            for (unsigned i : {1u, 2u}) {
                rc = bf12_stage(pass, l.proj[i].cfg, l.weights[i], ws.norm, ws.qkvg[i],
                                i == 1 ? 0 : ksize, 0, l.proj[i].cfg.n, dequant, ws.scratch);
                if (rc) break;
            }
            if (rc) break;
            if (dequant) pass.barrier();
        }
    } else {
        for (unsigned i : {1u, 2u}) {
            rc = encode(pass, l.proj[i].cfg, ws.norm, l.weights[i], ws.qkvg[i],
                        ws.scratch.length, Input::Standard, 0, ws.scratch);
            if (rc) break;
        }
    }
    if (rc) {
        pass.discard();
        return rc;
    }
    rc = pass.commit_and_wait();
    if (!rc) c->done = true;
    return rc;
}

int encode_attention(LamqMtl4Pass &pass, const Forward &a, const PrefillWorkspace &ws,
                     const BoundLayer &l, uint32_t li) {
    const auto &sc = ws.scratch;
    const auto *plane = ws.qkvg;
    int rc = 1;
    bool kv_done = false;
    if (l.rows == a.m) {
        const GlimmerProjection qg[2] = {l.proj[0], l.proj[3]};
        ConcurrentKvCtx kv_ctx{&pass, &l, &ws, false};
        rc = try_ane_attn(pass.ctx, qg_hooks, qg, 2, ws.norm, plane[0], plane[3],
                          pass, li, &run_concurrent_kv, &kv_ctx);
        kv_done = kv_ctx.done;
        if (rc < 0) return rc;
        if (rc == 0 && !kv_done) {
            for (unsigned i : {1u, 2u}) {
                rc = encode(pass, l.proj[i].cfg, ws.norm, l.weights[i], plane[i],
                            sc.length, Input::Standard, 0, sc);
                if (rc) return rc;
            }
        }
    }
    if (rc > 0 && !kv_done && l.rows == a.m) {
        rc = try_encode_qkvg(pass, l.proj, l.weights, ws.norm, plane, sc);
        if (rc < 0) return rc;
    }
    if (rc > 0) {
        for (unsigned i = 0; i < 4; ++i) {
            const bool kv = i == 1 || i == 2;
            if ((!l.rows && !kv) || (kv && kv_done)) continue;
            auto src = kv ? ws.norm : tail_rows(ws.norm, a, l.rows);
            rc = encode(pass, l.proj[i].cfg, src, l.weights[i], plane[i], sc.length, Input::Standard, 0, sc);
            if (rc) return rc;
        }
    }
    const char *suffix = l.bits == 4 ? (a.is_f16 ? "q4_f16" : "q4") :
                         l.bits == 8 ? (a.is_f16 ? "q8_f16" : "q8") : a.is_f16 ? "f16" : "bf16";
    char name[64];
    snprintf(name, sizeof(name), "glimmer_prefill_prep_qkvg_%s", suffix);
    auto prep = pass.ctx->pso(name);
    if (!prep) return -2;
    const PrepParams params{a.m, l.rows, a.n_kv, a.start_pos, l.ring ? a.m : a.capacity,
                            bool(l.ring), bool(l.freq.buf), a.eps, a.qk_scale};
    pass.set_pso(prep);
    for (unsigned i = 0; i < 3; ++i) pass.set_buf(i, plane[i]);
    pass.set_buf(3, l.freq.buf ? l.freq : ws.norm);
    pass.set_buf(4, ws.tiles);
    for (unsigned j = 0; j < 6; ++j) {
        auto dst = l.ring ? ws.staged[j / 3] : l.kv[j];
        pass.set_buf(5 + j, dst.buf ? dst : ws.norm);
    }
    pass.set_bytes(11, &params, sizeof(params));
    const uint32_t heads = a.n_kv * 16;
    pass.dispatch_tgs(MTLSizeMake((a.m * a.n_kv + l.rows * heads + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
    pass.barrier();

    const uint32_t end = a.start_pos + a.m;
    GlimmerFlashConfig p{l.rows, end, heads, a.n_kv, end - l.rows, 1, l.ring, l.ring,
                         1, 0, 0, l.ring ? l.ring : a.capacity, 0.08838834764831845f, 0, a.m};
    if (l.rows) {
        LamqBufRef buffers[12]{};
        for (unsigned j = 0; j < 6; ++j) buffers[j + 1] = l.kv[j];
        buffers[7] = ws.staged[0];
        buffers[8] = ws.staged[1];
        buffers[9] = plane[3];
        buffers[11] = plane[0];
        if (int status = encode_sparse(pass, a, ws, l, p, buffers[10])) return status;
        if (int status = encode_flash(pass, p, buffers, ws.tiles, l.bits, a.is_f16, ws.scratch)) return status;
        pass.barrier();
    }
    if (l.ring) {
        auto commit = pass.ctx->pso(a.is_f16 ? "glimmer_prefill_swa_commit_ring_f16" :
                                               "glimmer_prefill_swa_commit_ring_bf16");
        if (!commit) return -2;
        pass.set_pso(commit);
        pass.set_buf(0, ws.staged[0]);
        pass.set_buf(1, ws.staged[1]);
        pass.set_buf(2, l.kv[0]);
        pass.set_buf(3, l.kv[3]);
        pass.set_bytes(4, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake((std::min(a.m, l.ring) + 7) / 8, a.n_kv, 1), MTLSizeMake(128, 1, 1));
        // O can quantise its input during the ring copy. Its first barrier precedes any write to sub.
    }
    if (!l.rows) return 0;
    rc = try_ane_attn(pass.ctx, linear_hooks, &l.proj[4], 1, plane[0], ws.sub, {}, pass, li);
    if (rc <= 0) return rc;
    return encode(pass, l.proj[4].cfg, plane[0], l.weights[4], ws.sub, sc.length, Input::Standard, 0, sc);
}

int encode_layers(LamqMtl4Pass &pass, const Forward &a, const PrefillWorkspace &ws,
                  const BoundLayer *layers, LamqBufRef input, LamqBufRef output) {
    auto ctx = pass.ctx;
    auto first = ctx->pso(a.is_f16 ? "glimmer_prefill_centered_rmsnorm_f16" :
                                     "glimmer_prefill_centered_rmsnorm_bf16");
    auto add = ctx->pso(a.is_f16 ? "glimmer_prefill_add_rms_res_rms_f16" :
                                   "glimmer_prefill_add_rms_res_rms_bf16");
    if (!first || !add) return -2;
    const NormParams init{a.hidden, layers->norm_mask & 1, a.eps, 0};
    pass.set_pso(first);
    pass.set_buf(0, input);
    pass.set_buf(1, layers->norm[0]);
    pass.set_buf(2, ws.norm);
    pass.set_bytes(3, &init, sizeof(init));
    pass.dispatch_tgs(MTLSizeMake(a.m, 1, 1), MTLSizeMake(256, 1, 1));
    pass.barrier();

    for (uint32_t li = 0; li < a.num_layers; ++li) {
        const auto &l = layers[li];
        int rc = encode_attention(pass, a, ws, l, li);
        if (rc || !l.rows) return rc;
        auto residual = tail_rows(li ? output : input, a, l.rows);
        auto dest = tail_rows(output, a, l.rows);
        for (unsigned j : {1u, 3u}) {
            const bool ffn = j == 3, next = !ffn || li + 1 < a.num_layers;
            const auto &target = layers[li + (ffn && next)];
            const uint32_t index = ffn ? 0 : 2;
            const bool tap = ffn && l.tap.buf;
            const uint32_t flags = ((l.norm_mask >> j) & 1) | (((target.norm_mask >> index) & 1) << 1)
                                 | (tap ? 4u : 0u) | (next ? 8u : 0u);
            const NormParams params{a.hidden, flags, a.post_eps, a.eps};
            pass.set_pso(add);
            pass.set_buf(0, ws.sub);
            pass.set_buf(1, l.norm[j]);
            pass.set_buf(2, residual);
            pass.set_buf(3, target.norm[index]);
            pass.set_buf(4, dest);
            pass.set_buf(5, ws.norm);
            pass.set_buf(6, tap ? l.tap : dest);
            pass.set_bytes(7, &params, sizeof(params));
            pass.dispatch_tgs(MTLSizeMake(l.rows, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
            if (ffn) break;
            residual = dest;
            rc = try_ane(ctx, l.proj + 5, l.count, ws.norm, ws.sub, &pass, li);
            if (rc > 0) rc = encode_mlp(pass, l.proj + 5, l.weights + 5, ws.norm, ws.sub, l.count, ws.scratch);
            if (rc) return rc;
        }
    }
    return 0;
}

} // namespace

extern "C" int glimmer_prefill_forward(LamqMetalContext *ctx, const GlimmerPrefillForwardArgs *args) {
    if (!lamq_metal_supports_metal4(ctx) || !args || !args->layers || !args->caches) return -1;
    const auto &a = *args;
    if (!a.num_layers || a.num_layers > 256 || !a.m || a.m > kMaxRows || !a.hidden || a.hidden > 8192 ||
        a.hidden % 128 || !a.n_kv || a.n_kv > 2 || a.capacity > (1u << 20) || a.window > (1u << 20) ||
        a.capacity < uint64_t(a.start_pos) + a.m || (a.bits && a.bits != 4 && a.bits != 8) ||
        a.input.view.nbytes != size_t(a.m) * a.hidden * 2 || a.output.view.nbytes != a.input.view.nbytes)
        return 1;
    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        ScopedBindings bindings{ctx, true};
        auto x = activation(ctx, a.input), y = activation(ctx, a.output);
        if (!x.buf || !y.buf) return 1;
        std::vector<BoundLayer> layers(a.num_layers);
        for (uint32_t i = 0; i < a.num_layers; ++i)
            if (!layers[i].bind(ctx, a, i)) return 1;
        PrefillWorkspace workspace;
        if (!workspace.bind(ctx, a)) return 1;
        LamqMtl4Pass pass;
        if (!pass.begin(ctx) || !pass.use_mtl4) {
            pass.discard();
            return 1;
        }
        if (int rc = encode_layers(pass, a, workspace, layers.data(), x, y)) {
            pass.discard();
            return rc;
        }
        return pass.commit_and_wait();
    }
}

extern "C" int glimmer_prefill_final_rmsnorm(
    LamqMetalContext *ctx, uint32_t m, uint32_t hidden, float eps, uint32_t w_is_f32,
    GlimmerActivation x, LamqPtrView weight, uint32_t weight_file_backed, GlimmerActivation y) {
    if (!lamq_metal_supports_metal4(ctx) || !m || !hidden || (hidden & 3u) || w_is_f32 > 2u) return -1;
    const size_t bytes = size_t(m) * hidden * 2u;
    const size_t wbytes = size_t(hidden) * (w_is_f32 == 1u ? 4u : 2u);
    if (x.view.nbytes < bytes || y.view.nbytes < bytes || !weight.ptr || weight.nbytes < wbytes) return -1;
    @autoreleasepool {
        std::lock_guard lock(ctx->mu);
        ScopedBindings bindings{ctx, true};
        auto pso = ctx->pso("glimmer_rmsnorm_bf16");
        if (!pso) return -2;
        auto bx = activation(ctx, x);
        auto bw = weight_file_backed ? ctx->wrap(weight, false, true) : ctx->wrap(weight, true, false);
        auto by = activation(ctx, y);
        if (!bx.buf || !bw.buf || !by.buf) return -4;
        LamqMtl4Pass pass;
        if (!pass.begin(ctx, true)) return -5;
        struct {
            uint32_t N_rows, D;
            float eps, scale_mult;
            uint32_t w_is_f32, pad0, pad1, pad2;
        } np{m, hidden, eps, 1.0f, w_is_f32, 0u, 0u, 0u};
        pass.set_pso(pso);
        pass.set_buf(0, bx);
        pass.set_buf(1, bw);
        pass.set_buf(2, by);
        pass.set_bytes(3, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
        return pass.commit_and_wait();
    }
}

extern "C" uint32_t glimmer_prefill_direct_rows_limit(void) {
    return kDirectRows;
}
