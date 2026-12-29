#import "glimmer_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ============================================================================
// GPU Uniform Structs (must mirror glimmer_kernels.metal byte-for-byte!)
// ============================================================================

struct GlimmerDims4 {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    uint32_t aux;
};

struct GlimmerNormParams {
    uint32_t N_rows;
    uint32_t D;
    float    eps;
    float    scale_mult;
    uint32_t w_is_f32;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GlimmerAddRmsResRmsParams {
    uint32_t D, w1_type, w2_type, flags;
    float eps1, eps2;
    uint32_t tap_start, tap_stride;
};

struct GlimmerEmbedParams {
    uint32_t T;
    uint32_t H;
    uint32_t vocab_size;
    float    eps;
    uint32_t token_ids[16];
};

struct GlimmerPrepQkvgParams {
    uint32_t T;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t swa_window;
    uint32_t kv_cap;
    uint32_t flags;
    float    eps;
    float    qk_scale_factor;
    uint16_t tree_pos_offsets[16]{};
};

struct GlimmerSwaRingParams {
    uint32_t T;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t swa_window;
    uint32_t n_keep;
    uint32_t save_rb;
    uint32_t _pad;
};

struct GlimmerSdpaParams {
    uint32_t T;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t swa_window;
    uint32_t kv_cap;
    uint32_t n_splits;
    uint32_t flags;
    uint32_t gate_stride;
    uint32_t gate_off;
    float    scale_log2;
    uint32_t n_selected = 0;
    uint16_t tree_mask[16]{};
    uint16_t tree_pos_offsets[16]{};
};

struct GlimmerEnvParams {
    uint32_t rows, head_dim, kv_cap, valid_len;
    uint32_t from_blk, n_blocks, env_stride;
    uint32_t sink, recent, k_mid;
};

struct GlimmerSwiGLUParams {
    uint32_t T;
    uint32_t I;
    uint32_t gu_stride;
    uint32_t up_offset;
};

struct GlimmerSoftcapParams {
    uint32_t T;
    uint32_t V;
    float    output_multiplier;
    float    softcap;
    uint32_t n_parts;
    uint32_t write_argmax;
    uint32_t top_k;
    uint32_t _pad;
};

struct GlimmerTapCopyParams {
    uint32_t T;
    uint32_t H;
    uint32_t n_taps;
    uint32_t tap_slot;
    uint32_t layout;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GlimmerCertParams {
    uint32_t T, M, K, aux;
    float out_mult, softcap, log_margin;
    uint32_t flags;
};

struct GlimmerLinearParams {
    uint32_t T, M, K, aux;
    uint32_t bits, flags;
    float multiplier, softcap;
};

// ============================================================================
// Wrapped Weight Descriptors
// ============================================================================

struct GlimmerBoundLinear {
    int32_t    kind = GLIMMER_LIN_NONE;
    uint32_t   M = 0, K = 0, aux = 0, aux2 = 0, flags = 0;
    LamqBufRef w0{nil, 0, 0};
    LamqBufRef w1{nil, 0, 0};
    LamqBufRef w2{nil, 0, 0};
    LamqBufRef w3{nil, 0, 0};
    LamqBufRef w4{nil, 0, 0};
    LamqBufRef w5{nil, 0, 0};
    LamqBufRef w6{nil, 0, 0};
};

static GlimmerBoundLinear wrap_linear(LamqMetalContext *ctx, const GlimmerLinearDesc &d, bool is_dynamic = false) {
    GlimmerBoundLinear b;
    b.kind = d.kind;
    b.M = d.M;
    b.K = d.K;
    b.aux = d.aux;
    b.aux2 = d.aux2;
    b.flags = d.flags & 3u;
    auto wrap = [&](LamqPtrView v, uint32_t i) {
        return ctx->wrap(v, is_dynamic, (d.flags & (1u << (8u + i))) != 0);
    };
    if (d.kind == GLIMMER_LIN_NONE) return b;
    b.w0 = wrap(d.w0, 0);
    b.w1 = wrap(d.w1, 1);
    b.w2 = wrap(d.w2, 2);
    b.w3 = wrap(d.w3, 3);
    b.w4 = wrap(d.w4, 4);
    b.w5 = wrap(d.w5, 5);
    b.w6 = wrap(d.w6, 6);
    return b;
}

struct GlimmerBoundLayer {
    int32_t            layer_idx = 0;
    int32_t            is_sliding = 0;
    int32_t            use_rope = 0;
    int32_t            swa_slot = -1;
    uint32_t           norm_type[4]{};
    float              rope_theta = 0.0f;

    LamqBufRef         input_ln_w{nil, 0, 0};
    LamqBufRef         post_attn_ln_w{nil, 0, 0};
    LamqBufRef         pre_ffn_ln_w{nil, 0, 0};
    LamqBufRef         post_ffn_ln_w{nil, 0, 0};

    GlimmerBoundLinear qkvg_proj;
    GlimmerBoundLinear q_proj;
    GlimmerBoundLinear k_proj;
    GlimmerBoundLinear v_proj;
    GlimmerBoundLinear gate_proj;
    GlimmerBoundLinear o_proj;

    GlimmerBoundLinear gate_up_proj;
    GlimmerBoundLinear mlp_gate_proj;
    GlimmerBoundLinear mlp_up_proj;
    GlimmerBoundLinear down_proj;
};

// Twenty-four verification splits need 6 MiB of FP32 partials at T=16, H=32, D=128.
static constexpr uint32_t sdpa_split_limit(uint32_t T) {
    return T == 1u ? 36u : 24u;
}

static constexpr uint32_t choose_sdpa_splits(uint32_t total, uint32_t window, uint32_t T) {
    if (total <= 16u) return 1u;
    const uint32_t max_keys = window ? std::min(total, window) : total;
    if (max_keys <= 256u) return 4u;
    if (max_keys > 4096u) {
        // One or two 64-row tiles per KV head fill a wave with 32 threadgroups.
        if (T <= 4u && T > 1u) return 16u;
        if (T == 8u) return 8u;
        return sdpa_split_limit(T);
    }
    if (T == 1u) return max_keys <= 2049u ? 32u : 36u;
    if (T <= 4u) return 16u;
    return T <= 8u ? 12u : 6u;
}

// Use the physical tile counts for both allocation and dispatch. PAIR1
// trellises can have more padding than the logical input and output require.
struct StqShape {
    uint32_t it, op, rows;
    size_t packed_bytes, tm2_bytes;

    StqShape(const auto &lin, uint32_t T, bool f32 = false) {
        it = lin.aux2 >> 16 ? lin.aux2 & 65535u : lamq_align_up(lin.K, 128) / 16;
        op = lin.aux2 >> 16 ? lin.aux2 >> 16 : lamq_align_up(lin.M, 128) / 32;
        const bool tm2 = T > 16 && !f32;
        rows = T == 1 ? 1 : lamq_align_up(T, tm2 ? 32 : 16);
        packed_bytes = (size_t)rows * it * 16u * (T == 1 ? 4u : 2u);
        tm2_bytes = tm2 ? (size_t)rows * op * 128u : 0u;
    }
};

struct StqArena {
    size_t base = 0, stride = 0;
    size_t operator[](size_t i) const { return base + i * stride; }
};

// Static scratch arena layout (bump-allocated inside ONE static MTLBuffer!)
struct GlimmerScratchLayout {
    static constexpr uint32_t kTMax = 16u;
    static constexpr uint32_t kMaxSplits = 64u;
    static constexpr uint32_t kArgmaxParts = 64u;

    size_t h_cur = 0;       // [TMax, H] bf16
    size_t h_norm = 0;      // [TMax, H] bf16
    size_t qkvg = 0;        // BF16 fused rows or four contiguous projection planes
    size_t q_rot = 0;       // [n_heads, TMax, head_dim] bf16
    size_t blk_k = 0;       // [n_kv_heads, TMax, head_dim] bf16
    size_t blk_v = 0;       // [n_kv_heads, TMax, head_dim] bf16
    size_t o_part = 0;      // [splits, n_heads, T, head_dim] f32
    size_t lse_part = 0;    // [splits, n_heads, T] f32
    size_t attn_out = 0;    // [TMax, Q_dim] bf16
    size_t proj_out = 0;    // [TMax, H] bf16
    size_t mlp_gu = 0;      // [TMax, 2*I] bf16
    size_t mlp_mid = 0;     // [TMax, I] bf16
    StqArena x_rot;         // STQ Q/K/V/G slots, reused for Gate/Up
    size_t arg_part_ids = 0;// [TMax, kArgmaxParts] u32
    size_t arg_part_vals = 0;// [TMax, kArgmaxParts] f32
    size_t total_bytes = 0;

    void build(const GlimmerModelDesc &model) {
        const uint32_t H = model.hidden_size, I = model.intermediate_size, hd = model.head_dim;
        const uint32_t n_heads = model.num_attention_heads, n_kv = model.num_key_value_heads;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            const size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        const size_t Q_dim = (size_t)n_heads * hd;
        const size_t KV_dim = (size_t)n_kv * hd;
        const size_t qkvg_w = 2u * Q_dim + 2u * KV_dim;

        h_cur = alloc((size_t)kTMax * H * 2u);
        h_norm = alloc((size_t)kTMax * H * 2u);
        qkvg = alloc((size_t)kTMax * qkvg_w * 2u);
        q_rot = alloc((size_t)n_heads * kTMax * hd * 2u);
        blk_k = alloc((size_t)n_kv * kTMax * hd * 2u);
        blk_v = alloc((size_t)n_kv * kTMax * hd * 2u);
        // Short blocks use more splits. Reserve the maximum product, not both maxima.
        size_t partial_rows = 0;
        for (uint32_t t = 1; t <= kTMax; ++t)
            partial_rows = std::max(partial_rows, (size_t)t * sdpa_split_limit(t) * n_heads);
        o_part = alloc(partial_rows * hd * 4u);
        lse_part = alloc(partial_rows * 4u);
        attn_out = alloc((size_t)kTMax * Q_dim * 2u);
        proj_out = alloc((size_t)kTMax * H * 2u);
        mlp_gu = alloc((size_t)kTMax * 2u * I * 2u);
        mlp_mid = alloc((size_t)kTMax * I * 2u);
        arg_part_ids = alloc((size_t)kTMax * kArgmaxParts * 4u);
        arg_part_vals = alloc((size_t)kTMax * kArgmaxParts * 4u);
        size_t single = 0, split_tmp = 0;
        x_rot.stride = 0;
        auto reserve_stq = [&](const GlimmerLinearDesc &lin, bool split, bool f32 = false) {
            if (lin.kind != GLIMMER_LIN_STQ) return;
            const StqShape shape(lin, kTMax, f32);
            const size_t packed = lamq_align_up(shape.packed_bytes, 256u);
            if (split) {
                x_rot.stride = std::max(x_rot.stride, packed);
                split_tmp = std::max(split_tmp, shape.tm2_bytes);
            } else {
                single = std::max(single, packed + shape.tm2_bytes);
            }
        };
        reserve_stq(model.lm_head, false, true);
        for (uint32_t i = 0; i < model.num_hidden_layers; ++i) {
            const auto &l = model.layers[i];
            for (auto lin : {&l.q_proj, &l.k_proj, &l.v_proj, &l.gate_proj, &l.mlp_gate_proj, &l.mlp_up_proj})
                reserve_stq(*lin, true);
            for (auto lin : {&l.qkvg_proj, &l.o_proj, &l.gate_up_proj, &l.down_proj})
                reserve_stq(*lin, false);
        }
        // A single large projection may reuse the whole rotation arena.
        x_rot.base = alloc(std::max(single, 4u * x_rot.stride + split_tmp));
        total_bytes = off;
    }
};

struct GlimmerKV {
    LamqBufRef k, ks, kb, v, vs, vb;
};

// Only immutable, complete blocks survive an append or trim. The last partial
// block always comes from the bound cache, including a prefix written by MLX.
static constexpr uint32_t env_blocks(uint32_t tokens) {
    return tokens / 64u + (tokens % 64u != 0u);
}

struct GlimmerEnvPlan {
    GlimmerEnvParams p{};
    uint32_t n_kv = 0, n_selected = 0;
    size_t layer_bytes = 0;
    size_t upper = 0, stats = 0, scores = 0, ids = 0, count = 0, scratch_bytes = 0;

    GlimmerEnvPlan(uint32_t T, uint32_t heads, uint32_t kv_heads, uint32_t hd,
                   uint32_t start, uint32_t cap, uint32_t k, uint32_t threshold,
                   uint32_t sink, uint32_t recent, size_t base, size_t required, bool force = false)
        : n_kv(kv_heads), scratch_bytes(required) {
        const uint32_t ctx = start + T;
        if (!threshold) threshold = 16384u;
        if (!k || (!force && ctx <= threshold / 2u)) return;
        const uint32_t blocks = env_blocks(ctx);
        sink = std::min(blocks, env_blocks(sink ? sink : 128u));
        recent = std::min(blocks - sink, env_blocks(recent ? recent : 2048u));
        const uint32_t mid = std::min(blocks - sink - recent, env_blocks(k));
        p = {heads / kv_heads * T, hd, cap, ctx, 0u, blocks, env_blocks(cap), sink, recent, mid};
        layer_bytes = (size_t)kv_heads * p.env_stride * (hd / 32u) * 96u;
        if (!force && (ctx <= threshold || blocks == sink + recent + mid)) return;
        n_selected = sink + recent + mid;

        // Reuse the not-yet-live partial output and MLP arenas. Only the selected
        // IDs need to survive the first SDPA dispatch. Two planes per KV head hold
        // box upper bounds and 32-token centroid scores.
        upper = base;
        stats = lamq_align_up(upper + 2u * (size_t)heads * T * blocks * sizeof(float), 256u);
        scores = lamq_align_up(stats + 2u * (size_t)heads * T * 2u * sizeof(float), 256u);
        ids = lamq_align_up(std::max(required, scores + (size_t)kv_heads * blocks * sizeof(float)), 256u);
        count = ids + (size_t)kv_heads * n_selected * sizeof(uint32_t);
        scratch_bytes = count + sizeof(uint32_t);
    }

    uint32_t splits(uint32_t T) const {
        return std::min(sdpa_split_limit(T), std::max(1u, n_selected / 4u));
    }
};

// Keep the shared context's pipeline names and archive, but select MSL per library.
static int compile_glimmer_source(
    LamqMetalContext *ctx, const char *lib_tag, const char *source_utf8,
    std::string &err_out, uint32_t *out_lang_ver
) {
    if (ctx->libs.contains(lib_tag)) return 0;
    NSString *source = [NSString stringWithUTF8String:source_utf8];
    if (!source) {
        err_out = "invalid UTF-8 Metal source";
        return -2;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
    auto compile = [&](MTLLanguageVersion version, uint32_t code) -> int {
        opts.languageVersion = version;
        NSError *error = nil;
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:source options:opts error:&error];
        if (!lib) {
            err_out = error ? error.localizedDescription.UTF8String : "Metal library compile failed";
            return -3;
        }

        // A pipeline failure must leave the tag and all its names free for the retry.
        decltype(ctx->psos) pipelines;
        NSMutableArray<MTLComputePipelineDescriptor *> *descriptors = ctx->archive ? [NSMutableArray array] : nil;
        for (NSString *name in lib.functionNames) {
            std::string key(name.UTF8String);
            if (ctx->psos.contains(key)) continue;
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn || fn.functionType != MTLFunctionTypeKernel) continue;
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            if (ctx->archive) desc.binaryArchives = @[ctx->archive];
            id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                options:MTLPipelineOptionNone reflection:nil error:&error];
            if (!pso) {
                err_out = error ? error.localizedDescription.UTF8String : "PSO creation failed for " + key;
                return -4;
            }
            pipelines.emplace(key, pso);
            [descriptors addObject:desc];
        }
        ctx->libs.emplace(lib_tag, lib);
        ctx->psos.merge(pipelines);
        for (MTLComputePipelineDescriptor *desc in descriptors) {
            if ([ctx->archive addComputePipelineFunctionsWithDescriptor:desc error:nil])
                ctx->archive_dirty = true;
        }
        // Report the lowest language version actually used across all loaded libraries.
        *out_lang_ver = *out_lang_ver ? std::min(*out_lang_ver, code) : code;
        return 0;
    };
    if (ctx->supports_metal4) {
#ifdef __MAC_27_0
        if (@available(macOS 27.0, *)) {
            if (compile(MTLLanguageVersion4_1, 410) == 0) return 0;
            err_out.clear();
        }
#endif
        if (@available(macOS 26.0, *)) return compile(MTLLanguageVersion4_0, 400);
    }
    if (@available(macOS 15.0, *)) return compile(MTLLanguageVersion3_2, 320);
    return compile(MTLLanguageVersion3_1, 310);
}

} // namespace

// ============================================================================
// GlimmerNativeEngine Definition
// ============================================================================

struct GlimmerNativeEngine {
    LamqMetalContext *ctx = nullptr;
    uint32_t metal_language_version = 0;
    bool model_bound = false;

    // Test-only timing brackets all GPU work, with no extra submit or wait.
    id<NSObject> timestamp_heap = nil;

    void timestamp(LamqMtl4Pass &pass, NSUInteger index) const {
        if (!timestamp_heap || !pass.use_mtl4) return;
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)pass.enc4_obj
                writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                intoHeap:(id<MTL4CounterHeap>)timestamp_heap atIndex:index];
        }
    }

    // Model geometry
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t sliding_window = 0;
    uint32_t num_swa_layers = 0;
    float    rms_norm_eps = 1e-5f;
    float    post_norm_eps = 1e-8f;
    float    qk_scale_factor = 3.87f;
    float    output_multiplier = 0.19611613513818404f;
    float    final_logit_softcapping = 20.0f;

    int32_t            has_gpu_embed = 0;
    LamqBufRef         embed_table{nil, 0, 0};
    LamqBufRef         final_norm_w{nil, 0, 0};
    int32_t            final_norm_w_is_f32 = 0;
    GlimmerBoundLinear lm_head;
    std::vector<GlimmerBoundLayer> layers;

    // Precomputed per-layer double-derived RoPE inv_freq buffer [num_layers, head_dim/2] f32
    id<MTLBuffer> inv_freq_buf = nil;
    size_t        inv_freq_stride = 0; // bytes per layer (256B aligned)

    // Scratch & persistent unified I/O buffers
    GlimmerScratchLayout scr;
    id<MTLBuffer> io_buf = nil;
    size_t io_x_off = 0;
    size_t io_logits_off = 0;
    size_t io_tapped_off = 0;
    size_t io_argmax_ids_off = 0;
    size_t io_argmax_vals_off = 0;
    size_t io_tapped_slots_cap = 0;

    // SWA rollback backup buffer (allocated lazily when save_rollback && T > 1)
    id<MTLBuffer> rb_buf = nil;
    size_t rb_cap = 0;
    size_t rb_layer_stride = 0; // bytes per SWA layer (for one of K or V)
    size_t rb_v_off = 0;
    uint32_t last_rb_T = 0;
    uint32_t last_rb_start_pos = 0;
    bool     has_valid_rb = false;

    // Reusable per-forward dynamic cache wrap vectors (0 heap alloc per step)
    std::vector<LamqBufRef> c_kc, c_ks, c_kb, c_vc, c_vs, c_vb;

    const GlimmerCacheDesc *bound_cache = nullptr;

    // One persistent slab per global layer. All layers advance in one command buffer.
    id<MTLBuffer> envelopes = nil;
    uint32_t env_valid_tokens = 0;
    struct TestCache {
        uint64_t key, scale, bias;
        uint32_t bits, cap, hd, heads;
        bool operator==(const TestCache &) const = default;
    } test_cache{};

    void release_envelopes() {
        if (envelopes) ctx->remove_resident_static(envelopes);
        envelopes = nil;
        env_valid_tokens = 0;
    }

    bool prepare_envelopes(GlimmerEnvPlan &plan, uint32_t layers, uint32_t start) {
        const size_t bytes = layers * plan.layer_bytes;
        if (bytes != envelopes.length) {
            release_envelopes();
            if (!bytes) return true;
            envelopes = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!envelopes) return false;
            ctx->ensure_resident_static(envelopes);
        }
        plan.p.from_blk = std::min(start, env_valid_tokens) / 64u;
        return true;
    }

    void clear_cache_refs() {
        bound_cache = nullptr;
        env_valid_tokens = 0;
        test_cache = {};
        for (auto *refs : {&c_kc, &c_ks, &c_kb, &c_vc, &c_vs, &c_vb}) {
            std::fill(refs->begin(), refs->end(), LamqBufRef{nil, 0, 0});
        }
        has_valid_rb = false;
    }

    // Cached PSOs — common linears
    id<MTLComputePipelineState> p_q8[8]{};
    id<MTLComputePipelineState> p_q8_sk[8]{};
    id<MTLComputePipelineState> p_q6[8]{};
    id<MTLComputePipelineState> p_q6_sk[8]{};
    id<MTLComputePipelineState> p_q5[8]{};
    id<MTLComputePipelineState> p_q5_sk[8]{};
    id<MTLComputePipelineState> p_q4[8]{};
    id<MTLComputePipelineState> p_q4_wk[8]{};
    id<MTLComputePipelineState> p_bf16[8]{};
    id<MTLComputePipelineState> p_fp16[8]{};
    id<MTLComputePipelineState> p_bf12[8]{};
    id<MTLComputePipelineState> p_nax_bf16 = nil, p_nax8_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q8 = nil, p_nax8_q8 = nil;
    id<MTLComputePipelineState> p_nax8_q6 = nil;
    id<MTLComputePipelineState> p_nax_q6_bn32 = nil, p_nax8_q6_bn32 = nil;
    id<MTLComputePipelineState> p_nax_q5_bn32 = nil, p_nax8_q5_bn32 = nil;
    id<MTLComputePipelineState> p_nax_q4 = nil, p_nax8_q4 = nil;
    id<MTLComputePipelineState> p_argmax_part = nil;
    id<MTLComputePipelineState> p_argmax_reduce = nil;

    // Cached PSOs — Glimmer kernels
    id<MTLComputePipelineState> p_embed_norm = nil;
    id<MTLComputePipelineState> p_scaleless_norm = nil;
    id<MTLComputePipelineState> p_centered_norm = nil;
    id<MTLComputePipelineState> p_centered_norm_res = nil;
    id<MTLComputePipelineState> p_add_rms_res_rms = nil;
    id<MTLComputePipelineState> p_final_norm = nil;
    id<MTLComputePipelineState> p_prep_qkvg[3]{}; // 0=bf16, 1=q8, 2=q4
    id<MTLComputePipelineState> p_swa_commit = nil;
    id<MTLComputePipelineState> p_swa_restore = nil;
    id<MTLComputePipelineState> p_sdpa[2][4][3]{}; // [sparse][HD64/128/256 or M64][KV format]
    id<MTLComputePipelineState> p_sdpa_merge = nil;
    id<MTLComputePipelineState> p_env_build[3]{}, p_env_score = nil, p_env_score_nax = nil;
    id<MTLComputePipelineState> p_env_stats = nil, p_env_reduce = nil, p_block_topk = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_softcap = nil;
    id<MTLComputePipelineState> p_topk_part = nil;
    id<MTLComputePipelineState> p_topk_merge = nil;
    id<MTLComputePipelineState> p_copy_tap = nil;
    enum VectorKind { Q3, Q4, Affine, ZP16, BF12, DenseBF16, DenseF16, NumKinds };
    struct VectorKernels {
        id<MTLComputePipelineState> gemv[8]{}, nax[2]{};
    } vector_linear[NumKinds];

    uint32_t nax_min_T = 4u;

    // One reusable, shared arena. Reserve an entry per vocabulary row to avoid
    // speculative overflow, even for a flat distribution or many tied logits.
    mutable id<MTLBuffer> cert_work = nil;
    mutable uint32_t cert_rows = 0;
    mutable size_t cert_meta = 0, cert_values = 0, cert_ids = 0;
    mutable float cert_margin = 0;

    static bool is_cert(const GlimmerBoundLinear &lin) {
        return lin.kind == GLIMMER_LIN_CERT4P1 || lin.kind == GLIMMER_LIN_CERT5P1;
    }

    int encode_cert(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off, id<MTLBuffer> y_buf, NSUInteger y_off,
        float multiplier, float cap, bool greedy, float margin
    ) const {
        cert_rows = 0;
        const uint32_t M = lin.M, K = lin.K;
        const bool affine = lin.aux2 & 1u, rotate = lin.aux2 & 2u;
        const uint32_t gs = lin.aux ? lin.aux : 64u;
        const uint32_t bits = lin.kind == GLIMMER_LIN_CERT4P1 ? 4u : 5u;
        if (!T || T > 16u || !M || !K || (K & 31u) || (rotate && (K & 127u)) ||
            !lin.w0.buf || !lin.w1.buf || !lin.w2.buf ||
            (affine ? (!lin.w3.buf || (gs & 31u) || K % gs) : !lin.w4.buf)) return -50;

        const bool nax = T >= 2u && (K & 63u) == 0u && ctx->supports_metal4;
        const uint32_t bm = T > 8u ? 16u : 8u;
        const bool prune = lin.w5.buf && multiplier > 0.0f &&
                           (greedy || margin < 0.0f) && (T <= 4u || nax);
        const bool gather = prune && nax;
        const uint32_t flags = (lin.w6.buf ? 2u : 0u) | (rotate ? 4u : 0u) | ((lin.flags & 3u) << 3u) |
                               (rotate || gather ? 64u : 0u) | (affine ? ((gs / 32u) << 8u) : 0u);
        GlimmerCertParams cfg{T, M, K, prune ? std::min(M, 64u) : gs, multiplier, cap,
                              greedy ? 0.0f : margin, flags | (prune ? 32u : 0u)};
        auto prep = ctx->pso("lamq_cert_prep_bf16_x");
        if (!prep) return -51;

        // The first bm words hold extra seeds. Relative to meta, counts
        // start at 8, coarse winners at 24 and seed fallbacks at 16 or 40.
        constexpr size_t norm = 512u, threshold = 768u, seeds = 1024u, x32 = 1536u;
        const size_t x16 = lamq_align_up(x32 + (size_t)T * K * 4u, 256u);
        const size_t list = lamq_align_up(x16 + (size_t)T * K * 2u, 256u);
        const size_t ub = lamq_align_up(list + (size_t)M * 8u, 256u);
        cert_meta = bm * sizeof(uint32_t);
        const size_t rows = lamq_align_up(ub + (size_t)M * bm * 4u, 256u);
        cert_values = gather ? lamq_align_up(rows + (size_t)M * 4u, 256u) : rows;
        cert_ids = lamq_align_up(cert_values + (size_t)T * M * 4u, 256u);
        const size_t total = prune ? cert_ids + (size_t)T * M * 4u : list;
        if (!cert_work || cert_work.length < total) {
            if (cert_work) ctx->remove_resident_static(cert_work);
            cert_work = [ctx->device newBufferWithLength:lamq_align_up(total, 16384u)
                                               options:MTLResourceStorageModeShared];
            if (!cert_work) return -52;
            ctx->ensure_resident_static(cert_work);
        }
        auto grid = [&](uint32_t groups, uint32_t threads) {
            pass.dispatch_tgs(MTLSizeMake(groups, 1, 1), MTLSizeMake(threads, 1, 1));
        };
        pass.set_pso(prep);
        pass.set_buf(0, x_buf, x_off);
        pass.set_buf(1, lin.w6.buf ? lin.w6 : lin.w2);
        pass.set_buf(2, cert_work, x32);
        pass.set_buf(3, cert_work, x16);
        pass.set_buf(4, cert_work, norm);
        pass.set_bytes(5, &cfg, sizeof(cfg));
        grid(T, 256u);
        // Seed selection can overlap rotation. No CPU scan of mapped weights.
        if (prune) {
            auto select = ctx->pso("lamq_cert_select_seeds");
            if (!select) return -51;
            pass.set_pso(select);
            pass.set_buf(0, affine ? lin.w5 : lin.w2);
            pass.set_buf(1, cert_work, seeds);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            grid(cfg.aux, 32u);
        }
        pass.barrier();

        char name[64];
        if (!prune) {
            // Odd 32-column tails use vector GEMV panels instead of reading past K.
            for (uint32_t t = 0; t < T; t += cfg.T) {
                cfg.T = nax ? T : std::min(4u, T - t);
                if (nax) std::snprintf(name, sizeof(name), "lamq_nax%u_cert%up1_%s_f32",
                                      bm, bits, affine ? "affine" : "full");
                else std::snprintf(name, sizeof(name), "%s_cert%up1_full_t%u_f32",
                                   affine ? "glimmer" : "lamq", bits, cfg.T);
                auto full = ctx->pso(name);
                if (!full) return -53;
                pass.set_pso(full);
                pass.set_buf(0, cert_work, nax ? x16 : x32 + (size_t)t * K * 4u);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, affine ? lin.w3 : lin.w4);
                pass.set_buf(5, cert_work);
                pass.set_buf(6, y_buf, y_off + (size_t)t * M * 4u);
                pass.set_bytes(7, &cfg, sizeof(cfg));
                const uint32_t block = nax ? 64u : (affine ? 4u : 8u);
                grid((M + block - 1u) / block, 128u);
            }
            return 0;
        }

        auto stage = [&](const char *suffix) {
            std::snprintf(name, sizeof(name), "lamq_cert%up1_%s", bits, suffix);
            return ctx->pso(name);
        };
        const char *prefix = affine ? "affine_" : "";
        std::snprintf(name, sizeof(name), "lamq_nax%u_cert%up1_%sgather_f32", bm, bits, prefix);
        auto seed = gather ? ctx->pso(name) : stage("seed_thresh");
        auto tighten = gather ? seed : stage("tighten_prep");
        auto refine = gather ? seed : stage("refine_f32");
        auto compact = gather ? ctx->pso("lamq_cert_affine_compact") : nil;
        auto argmax = ctx->pso("lamq_cert_argmax_surv");
        if (nax) std::snprintf(name, sizeof(name), "lamq_nax%u_cert%up1_%sfilter_f32", bm, bits, prefix);
        else std::snprintf(name, sizeof(name), "lamq_cert%up1_%sfilter_t%u_f32", bits, prefix, T);
        auto filter = ctx->pso(name);
        if (!seed || !filter || !tighten || !refine || (gather && !compact) || (greedy && !argmax)) return -54;

        auto exact = [&](id<MTLComputePipelineState> pso, uint32_t phase) {
            pass.set_pso(pso);
            pass.set_buf(0, cert_work, gather ? x16 : x32);
            pass.set_buf(1, lin.w0);
            pass.set_buf(2, lin.w1);
            pass.set_buf(3, lin.w2);
            pass.set_buf(4, affine ? lin.w3 : lin.w4);
            if (gather) {
                // Use the dense NAX accumulation order even for a single winner.
                auto tile = cfg;
                tile.aux = phase;
                pass.set_buf(5, cert_work, phase == 2u ? rows : seeds);
                pass.set_buf(6, cert_work, cert_values);
                pass.set_bytes(7, &tile, sizeof(tile));
                pass.set_buf(8, cert_work, threshold);
                pass.set_buf(9, cert_work, cert_meta);
                pass.set_buf(10, cert_work, cert_ids);
            }
        };
        exact(seed, 0u);
        if (gather) {
            std::memset(cert_work.contents, 0, norm);
            auto *meta = (uint32_t *)((uint8_t *)cert_work.contents + cert_meta);
            meta[5] = meta[6] = 1u;
            grid(1u, 128u);
        } else {
            std::memset(cert_work.contents, 0xff, T * sizeof(int32_t));
            pass.set_buf(5, cert_work, seeds);
            pass.set_buf(6, cert_work, threshold);
            pass.set_buf(7, cert_work);
            pass.set_bytes(8, &cfg, sizeof(cfg));
            grid(T, 256u);
        }
        pass.barrier();

        cfg.aux = M;
        pass.set_pso(filter);
        pass.set_buf(0, cert_work, affine && !nax ? x32 : x16);
        pass.set_buf(1, lin.w0);
        pass.set_buf(2, lin.w2);
        pass.set_buf(3, affine ? lin.w3 : lin.w4);
        pass.set_buf(4, cert_work, threshold);
        pass.set_buf(5, lin.w5);
        pass.set_buf(6, cert_work, norm);
        pass.set_buf(7, cert_work);
        pass.set_buf(8, cert_work, list);
        pass.set_buf(9, cert_work, cert_meta);
        pass.set_buf(10, cert_work, ub);
        pass.set_bytes(11, &cfg, sizeof(cfg));
        if (nax) grid((M + 63u) / 64u, 128u);
        else if (affine) grid((M + 3u) / 4u, 128u);
        else grid((M + 31u) / 32u, 256u);
        pass.barrier();

        exact(tighten, 1u);
        if (gather) {
            grid(1u, 128u);
            pass.barrier();
            pass.set_pso(compact);
            pass.set_buf(0, cert_work, list);
            pass.set_buf(1, cert_work, ub);
            pass.set_buf(2, cert_work, threshold);
            pass.set_buf(3, cert_work, cert_meta);
            pass.set_buf(4, cert_work, rows);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            grid((M + 127u) / 128u, 128u);
        } else {
            pass.set_buf(5, cert_work, threshold);
            pass.set_buf(6, cert_work, cert_meta);
            pass.set_bytes(7, &cfg, sizeof(cfg));
            grid(T, 64u);
        }
        pass.barrier();

        exact(refine, 2u);
        if (!gather) {
            pass.set_buf(5, cert_work);
            pass.set_buf(6, cert_work, list);
            pass.set_buf(7, cert_work, cert_meta);
            pass.set_buf(8, cert_work, cert_values);
            pass.set_buf(9, cert_work, cert_ids);
            pass.set_buf(10, cert_work, ub);
            pass.set_buf(11, cert_work, threshold);
            pass.set_bytes(12, &cfg, sizeof(cfg));
        }
        pass.dispatch_indirect(cert_work, cert_meta + 16u, MTLSizeMake(128, 1, 1));
        if (greedy) {
            pass.barrier();
            pass.set_pso(argmax);
            pass.set_buf(0, cert_work, cert_values);
            pass.set_buf(1, cert_work, cert_ids);
            pass.set_buf(2, cert_work, cert_meta);
            pass.set_buf(3, cert_work);
            pass.set_buf(4, io_buf, io_argmax_ids_off);
            pass.set_buf(5, cert_work, norm);
            pass.set_bytes(6, &cfg, sizeof(cfg));
            grid(T, 256u);
        }
        cert_rows = T;
        cert_margin = cfg.log_margin;
        return 0;
    }

    // Consume only the GPU's compact survivors in shared memory. Never copy
    // dense logits or require another command buffer for a sparse draw.
    struct CertItem { uint32_t id; float mass; };
    using CertDist = std::vector<CertItem>;

    bool cert_dist(const LamqSampleCfg &cfg, uint32_t t, CertDist &row) const {
        if (cert_rows != cfg.T || cfg.V != vocab_size || t >= cert_rows) return false;
        const auto *data = (const uint8_t *)cert_work.contents;
        const auto *meta = (const uint32_t *)(data + cert_meta);
        const uint32_t n = meta[8u + t];
        if (!n || n > cfg.V || meta[1]) return false;
        const auto *z = (const float *)(data + cert_values) + (size_t)t * cfg.V;
        const auto *ids = (const uint32_t *)(data + cert_ids) + (size_t)t * cfg.V;
        const float maximum = *std::max_element(z, z + n);
        row.clear();
        if (cfg.temp <= 0.0f) {
            uint32_t best = UINT32_MAX;
            for (uint32_t i = 0; i < n; ++i) if (z[i] == maximum) best = std::min(best, ids[i]);
            row.push_back({best, 1.0f});
            return true;
        }
        if (cfg.min_p <= 0.0f || cfg.top_p < 1.0f) return false;
        const float cutoff = cfg.temp * std::log(cfg.min_p);
        if (cutoff < cert_margin - 1e-5f) return false;
        for (uint32_t i = 0; i < n; ++i)
            if (z[i] - maximum >= cutoff) row.push_back({ids[i], z[i]});
        if (row.empty()) return false;
        if (cfg.top_k && cfg.top_k < cfg.V) {
            // Match the GPU's sorted top-k draw, including ties at the boundary.
            auto end = row.begin() + std::min<size_t>(cfg.top_k, row.size());
            std::partial_sort(row.begin(), end, row.end(), [](auto a, auto b) {
                return a.mass == b.mass ? a.id < b.id : a.mass > b.mass;
            });
            row.erase(end, row.end());
        } else {
            std::sort(row.begin(), row.end(), [](auto a, auto b) { return a.id < b.id; });
        }
        double sum = 0;
        for (auto &item : row) {
            item.mass = std::exp((item.mass - maximum) / cfg.temp);
            sum += item.mass;
        }
        for (auto &item : row) item.mass /= sum;
        return true;
    }

    static CertItem cert_draw(const CertDist &row, float u, double mass = 1.0) {
        double target = std::clamp(u, 0.f, 0.99999994f) * mass;
        CertItem last = row.front();
        for (auto item : row) {
            if (item.mass <= 0.f) continue;
            last = item;
            if ((target -= item.mass) < 0.) break;
        }
        return last;
    }

    int cert_sample(
        const LamqSampleCfg *cfg, const float *u, uint32_t *tok, float *prob,
        const uint32_t *eval, float *eval_prob, uint32_t *q_cnt, uint32_t *q_ids, float *q_probs
    ) const {
        CertDist row;
        for (uint32_t t = 0; t < cfg->T; ++t) {
            if (!cert_dist(*cfg, t, row)) return -55;
            const auto pick = cert_draw(row, u ? u[t] : 0.5f);
            if (tok) tok[t] = pick.id;
            if (prob) prob[t] = pick.mass;
            if (eval && eval_prob) {
                eval_prob[t] = 0;
                for (auto item : row) if (item.id == eval[t]) eval_prob[t] = item.mass;
            }
            if ((cfg->flags & 4u) && q_cnt) {
                q_cnt[t] = row.size() > 1024u ? UINT32_MAX : (uint32_t)row.size();
                if (q_ids && q_probs && row.size() <= 1024u)
                    for (size_t i = 0; i < row.size(); ++i) {
                        q_ids[t * 1024u + i] = row[i].id;
                        q_probs[t * 1024u + i] = row[i].mass;
                    }
            }
        }
        return 0;
    }

    int cert_verify(
        const LamqSampleCfg *cfg, uint32_t K, const uint32_t *proposals, const float *q_sel,
        uint32_t mode, const uint32_t *q_cnt, uint32_t stride, LamqPtrView q_ids, LamqPtrView q_probs,
        const float *u, float final_u, uint32_t *matches, uint32_t *final_tok
    ) const {
        CertDist row;
        for (uint32_t t = 0; t <= K; ++t) {
            if (!cert_dist(*cfg, t, row)) return -55;
            if (t < K) {
                float p = 0;
                for (auto item : row) if (item.id == proposals[t]) p = item.mass;
                const float q = mode ? q_sel[t] : 1.0f;
                if (q > 0 && (p >= q || (u ? u[t] : 0.5f) * q < p)) continue;
            }
            *matches = t;
            *final_tok = cert_draw(row, final_u).id;
            if (t == K || cfg->temp <= 0.f) return 0;

            // Residual draw in ascending token order from max(p - q, 0).
            std::sort(row.begin(), row.end(), [](auto a, auto b) { return a.id < b.id; });
            const size_t base = (size_t)t * stride;
            const uint32_t n = mode ? q_cnt[t] : 1u;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t id = mode ? ((const uint32_t *)q_ids.ptr)[base + j] : proposals[t];
                const float q = mode ? ((const float *)q_probs.ptr)[base + j] : 1.0f;
                auto it = std::lower_bound(row.begin(), row.end(), id, [](auto a, auto i) { return a.id < i; });
                if (it != row.end() && it->id == id) it->mass = std::max(0.f, it->mass - q);
            }
            double mass = 0;
            for (auto item : row) mass += item.mass;
            if (mass > 1e-30) *final_tok = cert_draw(row, final_u, mass).id;
            return 0;
        }
        return -55;
    }

    bool init_psos() {
        auto get = [&](const char *name) -> id<MTLComputePipelineState> { return ctx->pso(name); };
        char buf[96];
        for (uint32_t t = 1u; t <= 8u; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_t%u_bf16", t);    p_q8[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_sk_t%u_bf16", t); p_q8_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_t%u_bf16", t);    p_q6[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_sk_t%u_bf16", t); p_q6_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_t%u_bf16", t);    p_q5[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_sk_t%u_bf16", t); p_q5_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_t%u_bf16", t);    p_q4[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_wk_t%u_bf16", t); p_q4_wk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_t%u_bf16", t);      p_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_t%u_bf16", t);      p_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf12_t%u_bf16", t);      p_bf12[t - 1] = get(buf);

        }

        const char *formats[NumKinds] = {"q3", "q4", "affine_gvar", "zp16", "bf12", "dense_bf16", "dense_f16"};
        for (unsigned i = 0; i < NumKinds; ++i) {
            auto &ps = vector_linear[i];
            for (unsigned t = 1; t <= 8; ++t) {
                if (i == ZP16) std::snprintf(buf, sizeof(buf), "glimmer_zp16_q4_g64_t%u_bf16", t);
                else std::snprintf(buf, sizeof(buf), "glimmer_%s_t%u", formats[i], t);
                ps.gemv[t - 1] = get(buf);
                if (!ps.gemv[t - 1]) return false;
            }
            if (ctx->supports_metal4) {
                for (unsigned j = 0; j < 2; ++j) {
                    std::snprintf(buf, sizeof(buf), "glimmer_nax%u_%s", 8u << j, formats[i]);
                    ps.nax[j] = get(buf);
                    if (!ps.nax[j]) return false;
                }
            }
        }

        if (ctx->supports_metal4) {
            p_nax_bf16 = get("lamq_nax_bf16_gemm");
            p_nax8_bf16 = get("lamq_nax8_bf16_gemm");
            p_nax_q8 = get("lamq_nax_q8_g64_gemm");
            p_nax8_q8 = get("lamq_nax8_q8_g64_gemm");
            p_nax8_q6 = get("lamq_nax8_q6_g64_gemm");
            p_nax_q6_bn32 = get("lamq_nax_q6_g64_bn32_gemm");
            p_nax8_q6_bn32 = get("lamq_nax8_q6_g64_bn32_gemm");
            p_nax_q5_bn32 = get("lamq_nax_q5_g64_bn32_gemm");
            p_nax8_q5_bn32 = get("lamq_nax8_q5_g64_bn32_gemm");
            p_nax_q4 = get("lamq_nax_q4_g64_gemm");
            p_nax8_q4 = get("lamq_nax8_q4_g64_gemm");
        }
        p_argmax_part = get("lamq_argmax_part_f32");
        p_argmax_reduce = get("lamq_argmax_reduce_f32");

        p_embed_norm = get("glimmer_embed_gather_scaleless_rmsnorm_bf16");
        p_scaleless_norm = get("glimmer_scaleless_rmsnorm_bf16");
        p_centered_norm = get("glimmer_centered_rmsnorm_bf16");
        p_centered_norm_res = get("glimmer_centered_rmsnorm_res_add_bf16");
        p_add_rms_res_rms = get("glimmer_add_rms_res_rms_bf16");
        p_final_norm = get("glimmer_rmsnorm_bf16");
        p_prep_qkvg[0] = get("glimmer_prep_qkvg_bf16");
        p_prep_qkvg[1] = get("glimmer_prep_qkvg_q8");
        p_prep_qkvg[2] = get("glimmer_prep_qkvg_q4");
        p_swa_commit = get("glimmer_swa_commit_ring_bf16");
        p_swa_restore = get("glimmer_swa_restore_ring_bf16");
        const char *hd_tag[] = {"_hd64", "", "_hd256", "_m64"};
        const char *kv_tag[] = {"bf16", "q8", "q4"};
        for (int sparse = 0; sparse < 2; ++sparse) {
            for (int h = 0; h < 4; ++h) {
                for (int k = 0; k < 3; ++k) {
                    std::snprintf(buf, sizeof(buf), "glimmer_sdpa_nax_splitk_gate%s%s_%s",
                                  hd_tag[h], sparse ? "_sparse" : "", kv_tag[k]);
                    p_sdpa[sparse][h][k] = get(buf);
                    if (!p_sdpa[sparse][h][k]) return false;
                }
            }
        }
        p_sdpa_merge = get("glimmer_sdpa_merge_gate_bf16");
        for (int i = 0; i < 3; ++i) {
            std::snprintf(buf, sizeof(buf), "glimmer_global_env_build_%s", kv_tag[i]);
            p_env_build[i] = get(buf);
            if (!p_env_build[i]) return false;
        }
        p_env_score = get("glimmer_global_env_score");
        p_env_score_nax = get("glimmer_global_env_score_nax");
        p_env_stats = get("glimmer_global_env_stats");
        p_env_reduce = get("glimmer_global_env_reduce");
        p_block_topk = get("glimmer_global_block_topk_select");
        if (!p_env_score || !p_env_score_nax || !p_env_stats || !p_env_reduce || !p_block_topk) return false;
        p_swiglu = get("glimmer_swiglu_bf16");
        p_softcap = get("glimmer_logit_softcap_f32");
        p_topk_part = get("glimmer_logit_topk_part_f32");
        p_topk_merge = get("glimmer_logit_topk_merge_f32");
        p_copy_tap = get("glimmer_copy_tap_bf16");

        return p_scaleless_norm && p_centered_norm && p_centered_norm_res && p_add_rms_res_rms &&
               p_final_norm && p_prep_qkvg[0] && p_sdpa_merge &&
               p_swiglu && p_softcap && p_bf16[0] && p_q4[0];
    }

    void encode_envelopes(
        LamqMtl4Pass &pass, const GlimmerEnvPlan &plan, uint32_t slot, int kv_idx, const GlimmerKV &kv
    ) const {
        const auto &p = plan.p;
        pass.set_pso(p_env_build[kv_idx]);
        pass.set_buf(0, kv.k);
        pass.set_buf(1, kv.ks);
        pass.set_buf(2, kv.kb);
        pass.set_buf(3, envelopes, slot * plan.layer_bytes);
        pass.set_bytes(4, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(p.n_blocks - p.from_blk, plan.n_kv, 1), MTLSizeMake(128, 1, 1));
    }

    void encode_selection(
        LamqMtl4Pass &pass, const GlimmerEnvPlan &plan, uint32_t slot,
        LamqBufRef q, id<MTLBuffer> sc, LamqBufRef selected
    ) const {
        const auto &p = plan.p;
        const auto threads = MTLSizeMake(256, 1, 1);
        pass.set_pso(p.head_dim == 128u ? p_env_score_nax : p_env_score);
        pass.set_buf(0, q);
        pass.set_buf(1, envelopes, slot * plan.layer_bytes);
        pass.set_buf(2, sc, plan.upper);
        pass.set_bytes(3, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake((p.n_blocks + 63u) / 64u, (p.rows + 63u) / 64u, plan.n_kv), threads);
        pass.barrier();

        pass.set_pso(p_env_stats);
        pass.set_buf(0, sc, plan.upper);
        pass.set_buf(1, sc, plan.stats);
        pass.set_bytes(2, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(p.rows, 2u * plan.n_kv, 1), threads);
        pass.barrier();

        pass.set_pso(p_env_reduce);
        pass.set_buf(0, sc, plan.upper);
        pass.set_buf(1, sc, plan.stats);
        pass.set_buf(2, sc, plan.scores);
        pass.set_bytes(3, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake((p.n_blocks + 31u) / 32u, plan.n_kv, 1), threads);
        pass.barrier();

        pass.set_pso(p_block_topk);
        pass.set_buf(0, sc, plan.scores);
        pass.set_buf(1, selected);
        pass.set_buf(2, sc, plan.count);
        pass.set_bytes(3, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(plan.n_kv, 1, 1), MTLSizeMake(512, 1, 1));
    }

    // The standalone hooks and the model share tile selection, binding and split reduction.
    void encode_sdpa(
        LamqMtl4Pass &pass, const GlimmerSdpaParams &p, int kv_idx,
        LamqBufRef q, const GlimmerKV &kv, LamqBufRef blk_k, LamqBufRef blk_v, LamqBufRef gate,
        LamqBufRef partial, LamqBufRef lse, LamqBufRef out, LamqBufRef selected = {}
    ) const {
        const uint32_t rows = (p.n_heads / p.n_kv_heads) * p.T;
        const bool wide = p.head_dim == 128u && rows >= 64u;
        const int tile = wide ? 3 : hd_to_idx(p.head_dim);
        pass.set_pso(p_sdpa[p.n_selected != 0u][tile][kv_idx]);
        pass.set_buf(0, q);
        pass.set_buf(1, kv.k);
        pass.set_buf(2, kv.ks);
        pass.set_buf(3, kv.kb);
        pass.set_buf(4, kv.v);
        pass.set_buf(5, kv.vs);
        pass.set_buf(6, kv.vb);
        pass.set_buf(7, blk_k);
        pass.set_buf(8, blk_v);
        pass.set_buf(9, gate);
        pass.set_buf(10, partial);
        pass.set_buf(11, lse);
        pass.set_buf(12, out);
        pass.set_bytes(13, &p, sizeof(p));
        if (p.n_selected) pass.set_buf(14, selected);
        const uint32_t tiles = (rows + 15u) / 16u;
        const uint32_t limit = (uint32_t)pass.cur_pso.maxTotalThreadsPerThreadgroup / 32u;
        const uint32_t nsg = wide ? 8u : std::min({tiles, 16u, limit});
        const uint32_t groups = wide ? (rows + 63u) / 64u : (tiles + nsg - 1u) / nsg;
        pass.dispatch_tgs(MTLSizeMake(groups, p.n_kv_heads, p.n_splits), MTLSizeMake(nsg * 32u, 1, 1));
        if (p.n_splits == 1u) return;

        pass.barrier();
        pass.set_pso(p_sdpa_merge);
        pass.set_buf(0, partial);
        pass.set_buf(1, lse);
        pass.set_buf(2, gate);
        pass.set_buf(3, out);
        pass.set_bytes(4, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake((NSUInteger)p.T * p.n_heads, 1, 1), MTLSizeMake(p.head_dim, 1, 1));
    }

    void encode_add_rms_res_rms(
        LamqMtl4Pass &pass, uint32_t T, uint32_t D, float eps1, float eps2,
        const LamqBufRef &x, const LamqBufRef &residual,
        const LamqBufRef &w1, uint32_t w1_type, const LamqBufRef &w2, uint32_t w2_type, bool centered2,
        const LamqBufRef &res_out, const LamqBufRef &y_norm, const LamqBufRef &tap_out = {},
        uint32_t n_taps = 0, uint32_t tap_slot = 0, uint32_t tap_layout = 0
    ) const {
        const bool tap = tap_slot < n_taps;
        const GlimmerAddRmsResRmsParams p{
            D, w1_type, w2_type, (centered2 ? 1u : 0u) | (tap ? 2u : 0u), eps1, eps2,
            tap ? tap_slot * (tap_layout ? 1u : T) : 0u, tap_layout ? n_taps : 1u
        };
        pass.set_pso(p_add_rms_res_rms);
        pass.set_buf(0, x);
        pass.set_buf(1, residual);
        pass.set_buf(2, w1);
        pass.set_buf(3, w2);
        pass.set_buf(4, res_out);
        pass.set_buf(5, y_norm);
        pass.set_buf(6, tap ? tap_out : res_out);
        pass.set_bytes(7, &p, sizeof(p));
        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
    }

    bool ensure_io_buf(uint32_t min_tap_slots) {
        if (io_buf && min_tap_slots <= io_tapped_slots_cap) return true;
        const size_t need_taps = std::max<size_t>(min_tap_slots, std::max<size_t>(io_tapped_slots_cap, 8u));
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            const size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        const size_t x_off = alloc((size_t)GlimmerScratchLayout::kTMax * hidden_size * 2u);
        const size_t lg_off = alloc((size_t)GlimmerScratchLayout::kTMax * vocab_size * 4u);
        const size_t tap_off = alloc(need_taps * (size_t)GlimmerScratchLayout::kTMax * hidden_size * 2u);
        const size_t aid_off = alloc((size_t)GlimmerScratchLayout::kTMax * 4u);
        const size_t aval_off = alloc((size_t)GlimmerScratchLayout::kTMax * 4u);
        const size_t total = lamq_align_up(off, 16384u);

        if (io_buf != nil) {
            ctx->remove_resident_static(io_buf);
            io_buf = nil;
        }
        io_buf = [ctx->device newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!io_buf) return false;
        ctx->ensure_resident_static(io_buf);
        io_x_off = x_off;
        io_logits_off = lg_off;
        io_tapped_off = tap_off;
        io_argmax_ids_off = aid_off;
        io_argmax_vals_off = aval_off;
        io_tapped_slots_cap = need_taps;
        return true;
    }

    bool ensure_rb_buf() {
        const size_t n_swa = std::max<size_t>(num_swa_layers, 1u);
        const size_t per_layer = lamq_align_up((size_t)num_kv_heads * GlimmerScratchLayout::kTMax * head_dim * 2u, 256u);
        const size_t half_bytes = n_swa * per_layer;
        const size_t total = lamq_align_up(half_bytes * 2u, 16384u);
        if (rb_buf != nil && rb_cap >= total) return true;
        if (rb_buf != nil) {
            ctx->remove_resident_static(rb_buf);
            rb_buf = nil;
        }
        rb_buf = [ctx->device newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!rb_buf) return false;
        ctx->ensure_resident_static(rb_buf);
        rb_cap = total;
        rb_layer_stride = per_layer;
        rb_v_off = half_bytes;
        return true;
    }

    // The immutable weights select one of five PAIR1 rates. Cache the PSOs
    // after loading the extra library, not in the per-layer command loop.
    struct StqKernels {
        id<MTLComputePipelineState> gemv[2]{}, nax[2]{}, tm2 = nil;
    } stq[5];
    id<MTLComputePipelineState> stq_pre = nil, stq_pack = nil, stq_post = nil;

    void init_stq() {
        stq_pre = ctx->pso("lamq_stq_fwht128_pre_bf16_to_f32");
        stq_pack = ctx->pso("lamq_stq_pack_nax_in_bf16");
        stq_post = ctx->pso("lamq_stq_fwht128_post_f32_to_bf16");
        const char *rates[] = {"2bit", "2p5bit", "3bit", "3p5bit", "4bit"};
        for (unsigned i = 0; i < 5; ++i) {
            auto get = [&](const char *fmt) {
                char name[80];
                std::snprintf(name, sizeof(name), fmt, rates[i]);
                return ctx->pso(name);
            };
            stq[i].gemv[0] = get("lamq_stq_gemv_%s_s2_bf16");
            stq[i].gemv[1] = get("lamq_stq_gemv_%s_f32");
            stq[i].nax[0] = get("lamq_stq_nax_%s_bf16");
            stq[i].nax[1] = get("lamq_stq_nax_%s_fused_f32");
            stq[i].tm2 = get("lamq_stq_nax_%s_tm2_f32");
        }
    }

    struct LamqStqCfg {
        uint32_t T, din, dout, IT, OP, flags;
        float multiplier, softcap;
    };
    static_assert(sizeof(LamqStqCfg) == 32);

    struct StqDispatch {
        LamqStqCfg cfg;
        id<MTLComputePipelineState> mat;
        size_t x_rot_off, tmp;
        uint32_t rows;
        bool tm2;
    };

    int encode_stq_prep(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, const StqShape &shape, size_t x_rot_off, size_t tmp_off, StqDispatch &job,
        bool f32 = false, float mult = 1.0f, float cap = 0.0f, uint32_t gate_flags = 0u
    ) const {
        if (!lin.M || !lin.K || !lin.w0.buf) return -10;
        const uint32_t n = lin.aux == 3 ? 48 : lin.aux == 4 ? 64 : lin.aux;
        if (n < 32 || n > 64 || n % 8) return -40;
        const uint32_t op = shape.op, it = shape.it, rows = shape.rows;
        const auto &k = stq[(n - 32) / 8];
        const bool tm2 = shape.tm2_bytes != 0;
        const auto prep = T == 1 ? stq_pre : stq_pack;
        const auto mat = T == 1 ? k.gemv[f32] : tm2 ? k.tm2 : k.nax[f32];
        if (!prep || !mat || (tm2 && !stq_post)) return -41;
        if (op % 4 || it % 8 || it * 16 < lin.K || op * 32 < lin.M ||
            lin.w0.length < (size_t)op * it * n * 4u ||
            lin.w2.length < it * 16u * (lin.flags & 1u ? 4 : 2) ||
            lin.w3.length < op * 32u * (lin.flags & 2u ? 4 : 2) ||
            x_rot_off + shape.packed_bytes > tmp_off ||
            tmp_off > ctx->scratch_cap || shape.tm2_bytes > ctx->scratch_cap - tmp_off) return -42;
        const LamqStqCfg cfg{T, lin.K, lin.M, it, op, lin.flags | (f32 ? 4u : 0u) | gate_flags, mult, cap};
        job = {cfg, mat, x_rot_off, tmp_off, rows, tm2};
        pass.set_pso(prep);
        pass.set_buf(0, x, xo);
        pass.set_buf(1, lin.w2);
        pass.set_buf(2, ctx->scratch_buf, x_rot_off);
        pass.set_bytes(3, &cfg, sizeof(cfg));
        pass.dispatch_tgs(MTLSizeMake(it / 8, rows, 1), MTLSizeMake(32, 1, 1));
        return 0;
    }

    void encode_stq_mat(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, const StqDispatch &job,
        id<MTLBuffer> y, NSUInteger yo
    ) const {
        const auto &cfg = job.cfg;
        const uint32_t op = cfg.OP, T = cfg.T;
        id<MTLBuffer> sc = ctx->scratch_buf;
        pass.set_pso(job.mat);
        pass.set_buf(0, sc, job.x_rot_off);
        pass.set_buf(1, lin.w0);
        if (job.tm2) {
            pass.set_buf(2, sc, job.tmp);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(op, job.rows / 32, 1), MTLSizeMake(128, 1, 1));
            pass.barrier();
            pass.set_pso(stq_post);
            pass.set_buf(0, sc, job.tmp);
            pass.set_buf(1, lin.w3);
            pass.set_buf(2, y, yo);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(op / 4, T, 1), MTLSizeMake(32, 1, 1));
        } else {
            pass.set_buf(2, lin.w3);
            pass.set_buf(3, y, yo);
            pass.set_bytes(4, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(op / 4, (T + 15) / 16, 1), MTLSizeMake(256, 1, 1));
        }
    }

    int encode_stq(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo, size_t x_rot_off,
        bool f32, float mult = 1.0f, float cap = 0.0f, uint32_t gate_flags = 0u
    ) const {
        StqDispatch job;
        const StqShape shape(lin, T, f32);
        const size_t tmp_off = lamq_align_up(x_rot_off + shape.packed_bytes, 256u);
        int rc = encode_stq_prep(pass, lin, T, x, xo, shape, x_rot_off, tmp_off, job, f32, mult, cap, gate_flags);
        if (rc) return rc;
        pass.barrier();
        encode_stq_mat(pass, lin, job, y, yo);
        return 0;
    }

    int encode_vector_linear(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo,
        bool f32, float mult = 1.0f, float cap = 0.0f
    ) const {
        VectorKind kind;
        uint32_t bits = 0;
        switch (lin.kind) {
            case GLIMMER_LIN_BF16: kind = DenseBF16; break;
            case GLIMMER_LIN_FP16: kind = DenseF16; break;
            case GLIMMER_LIN_ZP16: kind = ZP16; break;
            case GLIMMER_LIN_BF12: kind = BF12; break;
            case GLIMMER_LIN_Q3: kind = Q3; bits = 3; break;
            case GLIMMER_LIN_Q4: kind = Q4; bits = 4; break;
            case GLIMMER_LIN_Q5: kind = Affine; bits = 5; break;
            case GLIMMER_LIN_Q6: kind = Affine; bits = 6; break;
            case GLIMMER_LIN_Q8: kind = Affine; bits = 8; break;
            default: return -11;
        }
        const uint32_t aux = bits && !lin.aux ? 64u : lin.aux;
        if (!lin.M || !lin.K || (lin.K & 7u) || !lin.w0.buf ||
            (bits && ((aux != 32u && aux != 64u && aux != 128u) || lin.K % aux)) ||
            (kind == ZP16 && lin.K % 64u) || (kind == BF12 && !lin.w3.buf) ||
            ((bits || kind == ZP16 || kind == BF12) && (!lin.w1.buf || !lin.w2.buf))) return -12;
        // Use the same reduction order as T=1 on short dense rows.
        const bool nax = ctx->supports_metal4 && T >= nax_min_T && !(lin.K & 31u) &&
                         (kind != DenseBF16 || lin.K >= 512u);
        const uint32_t bn = nax ? 32u : 8u;
        const auto &ps = vector_linear[kind];
        GlimmerLinearParams d{T, lin.M, lin.K, aux, bits, lin.flags | (f32 ? 4u : 0u), mult, cap};
        for (uint32_t t = 0; t < T; t += d.T) {
            d.T = nax ? T : std::min(8u, T - t);
            auto kernel = nax ? ps.nax[T > 8] : ps.gemv[d.T - 1];
            if (!kernel) return -13;
            pass.set_pso(kernel);
            pass.set_buf(0, x, xo + (size_t)t * lin.K * 2u);
            pass.set_buf(1, lin.w0);
            pass.set_buf(2, lin.w1.buf ? lin.w1 : lin.w0);
            pass.set_buf(3, lin.w2.buf ? lin.w2 : lin.w0);
            pass.set_buf(4, lin.w3.buf ? lin.w3 : lin.w0);
            pass.set_buf(5, y, yo + (size_t)t * lin.M * (f32 ? 4u : 2u));
            pass.set_bytes(6, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((lin.M + bn - 1) / bn, 1, 1), MTLSizeMake(128, 1, 1));
        }
        return 0;
    }

    int encode_linear_bf16(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo
    ) const {
        if (!lin.M || !lin.K || !lin.w0.buf) return -10;
        if (lin.kind == GLIMMER_LIN_STQ)
            return encode_stq(pass, lin, T, x, xo, y, yo, scr.x_rot[0], false);

        // Keep the common G64 and dense kernels for their tuned geometries.
        const bool affine = lin.kind >= GLIMMER_LIN_Q8 && lin.kind <= GLIMMER_LIN_Q4;
        const bool dense = lin.kind == GLIMMER_LIN_BF16 || lin.kind == GLIMMER_LIN_FP16;
        const bool common_nax = ctx->supports_metal4 && T >= nax_min_T && lin.M >= 1024 &&
                                lin.K >= 512 && !(lin.K & 63u);
        if ((affine && ((lin.aux && lin.aux != 64) || lin.flags)) ||
            (!affine && !dense && !(lin.kind == GLIMMER_LIN_BF12 && T < nax_min_T)) ||
            (lin.kind == GLIMMER_LIN_FP16 && T >= nax_min_T))
            return encode_vector_linear(pass, lin, T, x, xo, y, yo, false);

        id<MTLComputePipelineState> nax = nil;
        uint32_t rows = 64u;
        if (common_nax) {
            const bool m8 = T <= 8;
            switch (lin.kind) {
                case GLIMMER_LIN_Q4: nax = m8 ? p_nax8_q4 : p_nax_q4; break;
                case GLIMMER_LIN_Q5: nax = m8 ? p_nax8_q5_bn32 : p_nax_q5_bn32; rows = 32; break;
                case GLIMMER_LIN_Q6:
                    if (m8 && lin.M < 4096) nax = p_nax8_q6;
                    else { nax = m8 ? p_nax8_q6_bn32 : p_nax_q6_bn32; rows = 32; }
                    break;
                case GLIMMER_LIN_Q8: nax = m8 ? p_nax8_q8 : p_nax_q8; break;
                case GLIMMER_LIN_BF16:
                    if (lin.K >= 1024) { nax = m8 ? p_nax8_bf16 : p_nax_bf16; rows = 256; }
                    break;
            }
        }
        for (uint32_t t = 0; t < T; t += 8u) {
            const uint32_t tc = nax ? T : std::min(8u, T - t), i = tc - 1;
            auto kernel = nax;
            if (!kernel) {
                rows = 8;
                const bool wide = !(lin.K & 511u);
                const bool split = wide && lin.K >= 4096;
                switch (lin.kind) {
                    case GLIMMER_LIN_BF12: kernel = p_bf12[i]; break;
                    case GLIMMER_LIN_BF16: kernel = p_bf16[i]; break;
                    case GLIMMER_LIN_FP16: kernel = p_fp16[i]; break;
                    case GLIMMER_LIN_Q4: kernel = wide && lin.K >= 1024 ? p_q4_wk[i] : p_q4[i]; break;
                    case GLIMMER_LIN_Q5:
                        if (split && lin.M <= 2048) { kernel = p_q5_sk[i]; rows = 4; }
                        else kernel = p_q5[i];
                        break;
                    case GLIMMER_LIN_Q6:
                        if (split && lin.M <= 2048) { kernel = p_q6_sk[i]; rows = 4; }
                        else kernel = p_q6[i];
                        break;
                    case GLIMMER_LIN_Q8:
                        if (split && lin.M <= 1024) { kernel = p_q8_sk[i]; rows = 4; }
                        else kernel = p_q8[i];
                        break;
                }
            }
            if (!kernel) return -11;
            GlimmerDims4 d{tc, lin.M, lin.K, lin.aux};
            pass.set_pso(kernel);
            pass.set_buf(0, x, xo + (size_t)t * lin.K * 2u);
            pass.set_buf(1, lin.w0);
            unsigned next = 2;
            if (!dense) {
                pass.set_buf(next++, lin.w1);
                pass.set_buf(next++, lin.w2);
                if (!affine) pass.set_buf(next++, lin.w3);
            }
            pass.set_buf(next++, y, yo + (size_t)t * lin.M * 2u);
            pass.set_bytes(next, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((lin.M + rows - 1) / rows, 1, 1), MTLSizeMake(128, 1, 1));
            if (nax) break;
        }
        return 0;
    }

    struct LinearOutput {
        const GlimmerBoundLinear &lin;
        NSUInteger offset;
    };

    // One preparation barrier for all independent projections. Mixed formats
    // join the STQ matrix products and share the caller's output barrier.
    template <size_t N>
    int encode_split_bf16(
        LamqMtl4Pass &pass, uint32_t T, id<MTLBuffer> x, NSUInteger xo,
        id<MTLBuffer> y, StqArena x_rot, const LinearOutput (&outputs)[N]
    ) const {
        static_assert(N <= 4);
        StqDispatch jobs[N];
        // All packed inputs remain live until their products run. Only the
        // FP32 output after the last packed slot can be shared between jobs.
        const size_t tmp_off = lamq_align_up(x_rot[N], 256u);
        bool prepared = false;
        for (size_t i = 0; i < N; ++i) {
            const auto &lin = outputs[i].lin;
            if (lin.kind != GLIMMER_LIN_STQ) continue;
            const StqShape shape(lin, T);
            if (shape.packed_bytes > x_rot.stride) return -42;
            const int rc = encode_stq_prep(pass, lin, T, x, xo, shape, x_rot[i], tmp_off, jobs[i]);
            if (rc) return rc;
            prepared = true;
        }
        if (prepared) pass.barrier();
        bool tmp_in_use = false;
        for (size_t i = 0; i < N; ++i) {
            const auto &out = outputs[i];
            if (out.lin.kind == GLIMMER_LIN_STQ) {
                if (jobs[i].tm2 && tmp_in_use) pass.barrier();
                encode_stq_mat(pass, out.lin, jobs[i], y, out.offset);
                tmp_in_use = jobs[i].tm2;
            } else {
                const int rc = encode_linear_bf16(pass, out.lin, T, x, xo, y, out.offset);
                if (rc) return rc;
            }
        }
        return 0;
    }

    int encode_mlp(
        LamqMtl4Pass &pass, const GlimmerBoundLayer &L, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo
    ) const {
        const uint32_t I = intermediate_size;
        const bool fused = L.gate_up_proj.kind != GLIMMER_LIN_NONE;
        const NSUInteger up_off = scr.mlp_gu + (NSUInteger)T * I * 2u;
        auto sc = ctx->scratch_buf;
        int rc;
        if (fused) {
            rc = encode_linear_bf16(pass, L.gate_up_proj, T, x, xo, sc, scr.mlp_gu);
        } else {
            rc = encode_split_bf16(pass, T, x, xo, sc, scr.x_rot,
                                   {{L.mlp_gate_proj, scr.mlp_gu}, {L.mlp_up_proj, up_off}});
        }
        if (rc) return rc;
        pass.barrier();
        if (L.down_proj.kind == GLIMMER_LIN_STQ && L.down_proj.K == I && !(I & 3u))
            return encode_stq(pass, L.down_proj, T, sc, scr.mlp_gu, y, yo, scr.x_rot[0],
                              false, 1.0f, 0.0f, fused ? 8u : 16u);

        GlimmerSwiGLUParams gp{T, I, fused ? 2u * I : I, fused ? I : T * I};
        pass.set_pso(p_swiglu);
        pass.set_buf(0, sc, scr.mlp_gu);
        pass.set_buf(1, sc, scr.mlp_mid);
        pass.set_bytes(2, &gp, sizeof(gp));
        pass.dispatch_tgs(MTLSizeMake((I + 1023u) / 1024u, T, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();
        return encode_linear_bf16(pass, L.down_proj, T, sc, scr.mlp_mid, y, yo);
    }

    int encode_linear_f32(
        LamqMtl4Pass &pass, const GlimmerBoundLinear &lin, uint32_t T,
        id<MTLBuffer> x, NSUInteger xo, id<MTLBuffer> y, NSUInteger yo,
        float mult = 1.0f, float cap = 0.0f, bool greedy = false, float margin = 0.0f
    ) const {
        if (is_cert(lin)) return encode_cert(pass, lin, T, x, xo, y, yo, mult, cap, greedy, margin);
        if (lin.kind == GLIMMER_LIN_STQ) return encode_stq(pass, lin, T, x, xo, y, yo, scr.x_rot[0], true, mult, cap);
        return encode_vector_linear(pass, lin, T, x, xo, y, yo, true, mult, cap);
    }

    static inline int hd_to_idx(uint32_t hd) {
        if (hd == 64u) return 0;
        if (hd == 128u) return 1;
        if (hd == 256u) return 2;
        return -1;
    }
    static inline int kv_bits_to_idx(uint32_t bits) {
        if (bits == 0u) return 0;
        if (bits == 8u) return 1;
        if (bits == 4u) return 2;
        return -1;
    }
};

// ============================================================================
// C-ABI Implementation
// ============================================================================

extern "C" {

GlimmerNativeEngine *glimmer_engine_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *glimmer_metal_src,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        LamqMetalContext *ctx = lamq_metal_create(archive_path);
        if (!ctx) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Failed to create LamqMetalContext");
            return nullptr;
        }
        std::string err;
        uint32_t lang_ver = 0;
        if (common_metal_src && common_metal_src[0]) {
            if (compile_glimmer_source(ctx, "common", common_metal_src, err, &lang_ver) != 0) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "common compile: %s", err.c_str());
                lamq_metal_destroy(ctx);
                return nullptr;
            }
        }
        if (glimmer_metal_src && glimmer_metal_src[0]) {
            if (compile_glimmer_source(ctx, "glimmer", glimmer_metal_src, err, &lang_ver) != 0) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "glimmer compile: %s", err.c_str());
                lamq_metal_destroy(ctx);
                return nullptr;
            }
        }
        ctx->save_archive();

        auto *eng = new GlimmerNativeEngine();
        eng->ctx = ctx;
        eng->metal_language_version = lang_ver;
        if (!eng->init_psos()) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Missing required Glimmer Metal PSOs");
            delete eng;
            lamq_metal_destroy(ctx);
            return nullptr;
        }
        return eng;
    }
}

void glimmer_engine_destroy(GlimmerNativeEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->ctx) {
            eng->release_envelopes();
            if (eng->inv_freq_buf) eng->ctx->remove_resident_static(eng->inv_freq_buf);
            if (eng->io_buf) eng->ctx->remove_resident_static(eng->io_buf);
            if (eng->rb_buf) eng->ctx->remove_resident_static(eng->rb_buf);
            eng->inv_freq_buf = nil;
            eng->io_buf = nil;
            eng->rb_buf = nil;
            lamq_metal_destroy(eng->ctx);
            eng->ctx = nullptr;
        }
        delete eng;
    }
}

int glimmer_engine_compile_extra(
    GlimmerNativeEngine *eng,
    const char *tag,
    const char *metal_src,
    char *err_buf,
    size_t err_cap
) {
    if (!eng || !eng->ctx || !tag || !metal_src) return -1;
    @autoreleasepool {
        std::string err;
        int rc = compile_glimmer_source(eng->ctx, tag, metal_src, err, &eng->metal_language_version);
        if (!rc && std::strcmp(tag, "stq") == 0) eng->init_stq();
        if (rc != 0 && err_buf && err_cap) {
            std::snprintf(err_buf, err_cap, "%s", err.c_str());
        }
        return rc;
    }
}

int glimmer_engine_save_archive(GlimmerNativeEngine *eng) {
    if (!eng || !eng->ctx) return -1;
    @autoreleasepool { return eng->ctx->save_archive(); }
}

int glimmer_engine_supports_metal4(const GlimmerNativeEngine *eng) {
    return (eng && eng->ctx && eng->ctx->supports_metal4) ? 1 : 0;
}

int glimmer_engine_metal_language_version(const GlimmerNativeEngine *eng) {
    return eng ? (int)eng->metal_language_version : 0;
}

int glimmer_engine_has_kernel(const GlimmerNativeEngine *eng, const char *fn_name) {
    if (!eng || !eng->ctx || !fn_name) return 0;
    return eng->ctx->pso(fn_name) != nil ? 1 : 0;
}

double glimmer_engine_last_gpu_ms(const GlimmerNativeEngine *eng) {
    return (eng && eng->ctx) ? eng->ctx->last_gpu_ms : 0.0;
}

uint64_t glimmer_engine_envelope_bytes(const GlimmerNativeEngine *eng) {
    return eng ? eng->envelopes.length : 0u;
}

void glimmer_engine_invalidate_cache(GlimmerNativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->clear_cache_refs();
        eng->ctx->clear_dynamic_maps();
    }
}

void glimmer_engine_suspend_residency(GlimmerNativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->clear_cache_refs();
        eng->ctx->suspend_residency();
    }
}

int glimmer_engine_bind_model(GlimmerNativeEngine *eng, const GlimmerModelDesc *desc) {
    if (!eng || !eng->ctx || !desc || !desc->layers || desc->num_hidden_layers == 0u) return -1;
    if (GlimmerNativeEngine::hd_to_idx(desc->head_dim) < 0 ||
        (desc->hidden_size | desc->intermediate_size) & 3u) return -2;
    if (desc->num_attention_heads == 0u || desc->num_key_value_heads == 0u ||
        (desc->num_attention_heads % desc->num_key_value_heads) != 0u) return -3;

    @autoreleasepool {
        if (eng->hidden_size != desc->hidden_size || eng->vocab_size != desc->vocab_size)
            eng->io_tapped_slots_cap = 0;
        eng->hidden_size = desc->hidden_size;
        eng->intermediate_size = desc->intermediate_size;
        eng->num_layers = desc->num_hidden_layers;
        eng->num_heads = desc->num_attention_heads;
        eng->num_kv_heads = desc->num_key_value_heads;
        eng->head_dim = desc->head_dim;
        eng->vocab_size = desc->vocab_size;
        eng->sliding_window = desc->sliding_window;
        eng->rms_norm_eps = desc->rms_norm_eps;
        eng->post_norm_eps = desc->post_norm_eps;
        eng->qk_scale_factor = desc->qk_scale_factor;
        eng->output_multiplier = desc->output_multiplier;
        eng->final_logit_softcapping = desc->final_logit_softcapping;

        eng->has_gpu_embed = desc->has_gpu_embed;
        eng->embed_table = desc->has_gpu_embed ? eng->ctx->wrap(desc->embed_table, false, desc->file_mask & 1u) : LamqBufRef{nil, 0, 0};
        eng->final_norm_w = eng->ctx->wrap(desc->final_norm_w, false, desc->file_mask & 2u);
        eng->final_norm_w_is_f32 = desc->final_norm_w_is_f32;
        eng->lm_head = wrap_linear(eng->ctx, desc->lm_head, false);

        eng->layers.clear();
        eng->layers.resize(desc->num_hidden_layers);
        uint32_t swa_count = 0u;
        for (uint32_t li = 0u; li < desc->num_hidden_layers; ++li) {
            const auto &ld = desc->layers[li];
            auto &bl = eng->layers[li];
            bl.layer_idx = ld.layer_idx;
            bl.is_sliding = ld.is_sliding;
            bl.use_rope = ld.use_rope;
            bl.swa_slot = ld.is_sliding ? (int32_t)(swa_count++) : -1;
            for (uint32_t j = 0; j < 4; ++j) {
                bl.norm_type[j] = (ld.norm_flags >> 8u)
                    ? ((ld.norm_flags >> (8u + 2u * j)) & 3u) : ld.norm_w_is_f32;
            }
            bl.rope_theta = ld.rope_theta;

            bl.input_ln_w = eng->ctx->wrap(ld.input_ln_w, false, ld.norm_flags & 1u);
            bl.post_attn_ln_w = eng->ctx->wrap(ld.post_attn_ln_w, false, ld.norm_flags & 2u);
            bl.pre_ffn_ln_w = eng->ctx->wrap(ld.pre_ffn_ln_w, false, ld.norm_flags & 4u);
            bl.post_ffn_ln_w = eng->ctx->wrap(ld.post_ffn_ln_w, false, ld.norm_flags & 8u);

            bl.qkvg_proj = wrap_linear(eng->ctx, ld.qkvg_proj, false);
            bl.q_proj = wrap_linear(eng->ctx, ld.q_proj, false);
            bl.k_proj = wrap_linear(eng->ctx, ld.k_proj, false);
            bl.v_proj = wrap_linear(eng->ctx, ld.v_proj, false);
            bl.gate_proj = wrap_linear(eng->ctx, ld.gate_proj, false);
            bl.o_proj = wrap_linear(eng->ctx, ld.o_proj, false);

            bl.gate_up_proj = wrap_linear(eng->ctx, ld.gate_up_proj, false);
            bl.mlp_gate_proj = wrap_linear(eng->ctx, ld.mlp_gate_proj, false);
            bl.mlp_up_proj = wrap_linear(eng->ctx, ld.mlp_up_proj, false);
            bl.down_proj = wrap_linear(eng->ctx, ld.down_proj, false);
        }
        eng->num_swa_layers = swa_count;
        eng->ctx->flush_file_residency();

        // Precompute float64-derived per-layer RoPE inv_freq buffer
        const uint32_t half_d = eng->head_dim >> 1u;
        const size_t stride = lamq_align_up((size_t)half_d * sizeof(float), 256u);
        const size_t inv_total = lamq_align_up(stride * eng->num_layers, 16384u);
        if (eng->inv_freq_buf != nil) {
            eng->ctx->remove_resident_static(eng->inv_freq_buf);
            eng->inv_freq_buf = nil;
        }
        eng->inv_freq_buf = [eng->ctx->device newBufferWithLength:inv_total options:MTLResourceStorageModeShared];
        if (!eng->inv_freq_buf) return -4;
        eng->inv_freq_stride = stride;
        uint8_t *inv_base = (uint8_t *)eng->inv_freq_buf.contents;
        std::memset(inv_base, 0, inv_total);
        for (uint32_t li = 0u; li < eng->num_layers; ++li) {
            float *dst = (float *)(inv_base + (size_t)li * stride);
            const double theta = (double)eng->layers[li].rope_theta;
            if (eng->layers[li].use_rope && theta > 0.0) {
                const double log_t = std::log(theta);
                for (uint32_t i = 0u; i < half_d; ++i) {
                    dst[i] = (float)std::exp(-2.0 * (double)i / (double)eng->head_dim * log_t);
                }
            }
        }
        eng->ctx->ensure_resident_static(eng->inv_freq_buf);

        // Build scratch & I/O staging arenas
        eng->scr.build(*desc);
        if (!eng->ctx->ensure_scratch(eng->scr.total_bytes)) return -5;
        if (!eng->ensure_io_buf(8u)) return -6;

        eng->c_kc.resize(eng->num_layers);
        eng->c_ks.resize(eng->num_layers);
        eng->c_kb.resize(eng->num_layers);
        eng->c_vc.resize(eng->num_layers);
        eng->c_vs.resize(eng->num_layers);
        eng->c_vb.resize(eng->num_layers);
        eng->clear_cache_refs();
        eng->model_bound = true;
        return 0;
    }
}

int glimmer_engine_project_lm_head(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, LamqPtrView y_f32
) {
    if (!eng || !eng->model_bound || !T || T > GlimmerScratchLayout::kTMax) return -1;
    const auto &head = eng->lm_head;
    if (!head.w0.buf || x_bf16.nbytes < (size_t)T * head.K * 2u ||
        y_f32.nbytes < (size_t)T * head.M * 4u) return -2;
    @autoreleasepool {
        // The caller owns these two views only until return. Keep them out of the KV map.
        auto ctx = eng->ctx;
        auto x = ctx->wrap_fresh(x_bf16, false);
        auto y = ctx->wrap_fresh(y_f32, false);
        LamqMtl4Pass pass;
        if (!x.buf || !y.buf || !pass.begin(ctx)) return -3;
        ctx->ensure_resident_dynamic(x.buf);
        ctx->ensure_resident_dynamic(y.buf);
        eng->timestamp(pass, 0);
        int rc = eng->encode_linear_f32(pass, head, T, x.buf, x.offset, y.buf, y.offset);
        if (rc) {
            pass.discard();
        } else {
            eng->timestamp(pass, 1);
            rc = pass.commit_and_wait();
        }
        ctx->remove_resident_dynamic(x.buf);
        ctx->remove_resident_dynamic(y.buf);
        ctx->commit_residency_sets();
        return rc;
    }
}

void *glimmer_engine_io_logits_ptr(GlimmerNativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)eng->io_buf.contents + eng->io_logits_off;
}

void *glimmer_engine_io_tapped_ptr(GlimmerNativeEngine *eng, uint32_t n_taps) {
    if (!eng) return nullptr;
    @autoreleasepool {
        if (!eng->ensure_io_buf(std::max<uint32_t>(n_taps, 1u))) return nullptr;
        return (uint8_t *)eng->io_buf.contents + eng->io_tapped_off;
    }
}

LamqMetalContext *glimmer_engine_metal_ctx(GlimmerNativeEngine *eng) {
    return eng ? eng->ctx : nullptr;
}

static void *buffer_info(LamqBufRef ref, uint64_t *offset, uint64_t *nbytes) {
    if (offset) *offset = ref.offset;
    if (nbytes) *nbytes = ref.length;
    return (__bridge void *)ref.buf;
}

void *glimmer_engine_tap_buffer(GlimmerNativeEngine *eng, uint32_t n_taps, uint64_t *offset, uint64_t *nbytes) {
    if (!eng || !eng->model_bound || !n_taps || n_taps > 64u || !eng->ensure_io_buf(n_taps)) return nullptr;
    return buffer_info({eng->io_buf, eng->io_tapped_off,
                        (size_t)n_taps * GlimmerScratchLayout::kTMax * eng->hidden_size * 2u}, offset, nbytes);
}

void *glimmer_engine_logits_buffer(GlimmerNativeEngine *eng, uint64_t *offset, uint64_t *nbytes) {
    if (!eng || !eng->io_buf) return nullptr;
    return buffer_info({eng->io_buf, eng->io_logits_off,
                        (size_t)GlimmerScratchLayout::kTMax * eng->vocab_size * 4u}, offset, nbytes);
}

void *glimmer_engine_embed_buffer(GlimmerNativeEngine *eng, uint64_t *offset, uint64_t *nbytes) {
    if (!eng || !eng->has_gpu_embed) return nullptr;
    return buffer_info(eng->embed_table, offset, nbytes);
}

int glimmer_engine_register_cache_buffer(GlimmerNativeEngine *eng, LamqPtrView view, void *buffer) {
    @autoreleasepool {
        return eng && eng->ctx && eng->ctx->register_dynamic_buffer(view, (__bridge id<MTLBuffer>)buffer);
    }
}

int glimmer_engine_sample_io_logits(
    GlimmerNativeEngine *eng, const LamqSampleCfg *cfg, const float *u_sample,
    uint32_t *out_tok, float *out_prob, const uint32_t *eval_tok, float *out_eval_prob,
    uint32_t *out_q_cnt, uint32_t *out_q_ids, float *out_q_probs
) {
    if (!eng || !eng->ctx || !eng->io_buf || !cfg || !cfg->T || cfg->T > 16u || cfg->V != eng->vocab_size) return -1;
    if (eng->cert_rows)
        return eng->cert_sample(cfg, u_sample, out_tok, out_prob, eval_tok, out_eval_prob,
                                out_q_cnt, out_q_ids, out_q_probs);
    const size_t stride = (size_t)cfg->V * sizeof(float);
    for (uint32_t start = 0; start < cfg->T; start += 8u) {
        LamqSampleCfg panel = *cfg;
        panel.T = std::min(8u, cfg->T - start);
        LamqBufRef logits{eng->io_buf, eng->io_logits_off + start * stride, panel.T * stride};
        auto shift = [start](auto p, size_t width = 1) { return p ? p + start * width : nullptr; };
        int rc = lamq_metal_sample_buf_f32(
            eng->ctx, &panel, logits, shift(u_sample), shift(out_tok), shift(out_prob),
            shift(eval_tok), shift(out_eval_prob), nullptr, shift(out_q_cnt),
            shift(out_q_ids, 1024), shift(out_q_probs, 1024)
        );
        if (rc) return rc;
    }
    return 0;
}

int glimmer_engine_verify_io_logits(
    GlimmerNativeEngine *eng,
    const LamqSampleCfg *cfg,
    uint32_t K,
    const uint32_t *proposals,
    const float *draft_q_sel,
    uint32_t draft_mode,
    const uint32_t *draft_q_cnt,
    uint32_t draft_q_stride,
    LamqPtrView draft_q_ids_u32,
    LamqPtrView draft_q_probs_f32,
    const float *u_accept,
    float u_final,
    uint32_t *out_matches,
    uint32_t *out_final_tok
) {
    if (!eng || !eng->ctx || !eng->io_buf || !cfg) return -1;
    if (K > 15u || cfg->T != K + 1u || cfg->V != eng->vocab_size ||
        !out_matches || !out_final_tok || (K && !proposals)) return -2;
    if (draft_mode > 1u) return -3;
    if (draft_mode == 1u) {
        if (!draft_q_sel || !draft_q_cnt) return -3;
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t cnt = draft_q_cnt[j];
            if (!cnt) continue;
            if (cnt > draft_q_stride || !draft_q_ids_u32.ptr || !draft_q_probs_f32.ptr) return -3;
            const size_t end = ((size_t)j * draft_q_stride + cnt) * 4u;
            if (end > draft_q_ids_u32.nbytes || end > draft_q_probs_f32.nbytes) return -3;
        }
    }
    if (eng->cert_rows)
        return eng->cert_verify(cfg, K, proposals, draft_q_sel, draft_mode, draft_q_cnt, draft_q_stride,
                                draft_q_ids_u32, draft_q_probs_f32, u_accept, u_final, out_matches, out_final_tok);
    // The common verifier takes seven proposals and one bonus row. Reuse
    // the bonus row as the next panel's first distribution on a full match.
    const size_t stride = (size_t)cfg->V * sizeof(float);
    uint32_t start = 0u;
    for (;;) {
        const uint32_t count = std::min(7u, K - start);
        LamqSampleCfg panel = *cfg;
        panel.T = count + 1u;
        LamqBufRef logits{eng->io_buf, eng->io_logits_off + start * stride, panel.T * stride};
        const size_t q_off = (size_t)start * draft_q_stride * sizeof(uint32_t);
        auto shifted = [q_off](LamqPtrView view) -> LamqPtrView {
            if (!view.ptr || q_off >= view.nbytes) return {0, 0};
            return {view.ptr + q_off, view.nbytes - q_off};
        };
        uint32_t matched = 0u;
        const int rc = lamq_metal_verify_buf_f32(
            eng->ctx, &panel, logits, count, proposals ? proposals + start : nullptr,
            draft_q_sel ? draft_q_sel + start : nullptr, draft_mode,
            draft_q_cnt ? draft_q_cnt + start : nullptr, draft_q_stride,
            shifted(draft_q_ids_u32), shifted(draft_q_probs_f32),
            u_accept ? u_accept + start : nullptr, u_final, &matched, out_final_tok
        );
        if (rc != 0) return rc;
        start += matched;
        if (matched < count || start == K) {
            *out_matches = start;
            return 0;
        }
    }
}

int glimmer_engine_forward(
    GlimmerNativeEngine *eng,
    const GlimmerCacheDesc *cache,
    GlimmerForwardArgs *args
) {
    if (!eng || !eng->model_bound || !cache || !args) return -1;
    const uint32_t T = args->T;
    if (T == 0u || T > GlimmerScratchLayout::kTMax) return -2;
    const int hd_idx = GlimmerNativeEngine::hd_to_idx(eng->head_dim);
    const int gkv_idx = GlimmerNativeEngine::kv_bits_to_idx(cache->global_bits);
    if (hd_idx < 0 || gkv_idx < 0) return -3;

    @autoreleasepool {
        // Count tapped layers
        uint32_t n_taps = 0u;
        uint32_t tap_slots[64];
        for (uint32_t li = 0u; li < eng->num_layers && li < 64u; ++li) {
            if ((args->tap_layer_mask >> li) & 1ULL) {
                tap_slots[li] = n_taps++;
            } else {
                tap_slots[li] = 0xFFFFFFFFu;
            }
        }
        if (n_taps > 0u && !args->tapped_out.ptr) {
            if (!eng->ensure_io_buf(n_taps)) return -4;
        }
        const bool need_rb = (T > 1u && args->save_rollback != 0u && eng->num_swa_layers > 0u);
        if (need_rb && !eng->ensure_rb_buf()) return -5;

        const uint32_t global_layers = eng->num_layers - eng->num_swa_layers;
        if (global_layers && (T > cache->global_cap || args->start_pos > cache->global_cap - T)) return -3;
        GlimmerEnvPlan plan(T, eng->num_heads, eng->num_kv_heads, eng->head_dim, args->start_pos,
                            cache->global_cap, global_layers ? args->global_sparse_k : 0u,
                            args->global_sparse_thresh, args->global_sparse_sink, args->global_sparse_recent,
                            eng->scr.o_part, eng->scr.total_bytes);
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(plan.scratch_bytes);
        if (!sc) return -6;

        // Cache descriptors remain immutable until invalidation or storage growth.
        // Reserve headroom for transient external views before wrap() can evict KV.
        if (eng->ctx->mapped_dynamic_cache.size() > 508u) {
            glimmer_engine_invalidate_cache(eng);
        }
        if (eng->bound_cache != cache) {
            eng->env_valid_tokens = 0;
            eng->test_cache = {};
            for (uint32_t li = 0u; li < eng->num_layers; ++li) {
                eng->c_kc[li] = eng->ctx->wrap(cache->k_cache[li], true);
                eng->c_vc[li] = eng->ctx->wrap(cache->v_cache[li], true);
                if (!eng->c_kc[li].buf || !eng->c_vc[li].buf) return -7;
                if (!eng->layers[li].is_sliding && cache->global_bits != 0u) {
                    eng->c_ks[li] = eng->ctx->wrap(cache->k_scale[li], true);
                    eng->c_kb[li] = eng->ctx->wrap(cache->k_bias[li], true);
                    eng->c_vs[li] = eng->ctx->wrap(cache->v_scale[li], true);
                    eng->c_vb[li] = eng->ctx->wrap(cache->v_bias[li], true);
                    if (!eng->c_ks[li].buf || !eng->c_kb[li].buf || !eng->c_vs[li].buf || !eng->c_vb[li].buf) return -8;
                } else {
                    // BF16 ignores scales and biases. Do not pin a growable scratch arena here.
                    eng->c_ks[li] = eng->c_kb[li] = eng->c_kc[li];
                    eng->c_vs[li] = eng->c_vb[li] = eng->c_vc[li];
                }
            }
            eng->bound_cache = cache;
        }

        if (!eng->prepare_envelopes(plan, global_layers, args->start_pos)) return -6;

        // Resolve optional external input/output views
        LamqBufRef b_x_ext{nil, 0, 0};
        if (args->use_x_emb) {
            if (args->x_emb_cpu != nullptr) {
                std::memcpy((uint8_t *)eng->io_buf.contents + eng->io_x_off,
                            args->x_emb_cpu, (size_t)T * eng->hidden_size * 2u);
                b_x_ext = {eng->io_buf, eng->io_x_off, (NSUInteger)((size_t)T * eng->hidden_size * 2u)};
            } else {
                b_x_ext = eng->ctx->wrap(args->x_emb, true);
                if (!b_x_ext.buf) return -9;
            }
        } else if (!eng->has_gpu_embed || !eng->embed_table.buf) {
            return -10;
        }

        LamqBufRef b_logits{eng->io_buf, eng->io_logits_off, 0};
        if (args->logits_mode != 0u && args->logits_out.ptr) {
            b_logits = eng->ctx->wrap(args->logits_out, true);
            if (!b_logits.buf) return -11;
        }
        LamqBufRef b_tapped{eng->io_buf, eng->io_tapped_off, 0};
        if (n_taps > 0u && args->tapped_out.ptr) {
            b_tapped = eng->ctx->wrap(args->tapped_out, true);
            if (!b_tapped.buf || b_tapped.length < (size_t)n_taps * T * eng->hidden_size * 2u) return -12;
        }

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -13;
        eng->timestamp(pass, 0);

        const uint32_t H = eng->hidden_size;
        const uint32_t Q_dim = eng->num_heads * eng->head_dim;
        const uint32_t KV_dim = eng->num_kv_heads * eng->head_dim;
        const uint32_t qkvg_stride = 2u * Q_dim + 2u * KV_dim;
        const size_t q_tmp = eng->scr.qkvg;
        const size_t k_tmp = q_tmp + (size_t)T * Q_dim * 2u;
        const size_t v_tmp = k_tmp + (size_t)T * KV_dim * 2u;
        const size_t g_tmp = v_tmp + (size_t)T * KV_dim * 2u;
        const float scale_log2 = (1.0f / std::sqrt((float)eng->head_dim)) * 1.4426950408889634f;

        // 0. Embedding gather / scaleless RMSNorm -> scr.h_cur
        if (!args->use_x_emb) {
            GlimmerEmbedParams ep{};
            ep.T = T;
            ep.H = H;
            ep.vocab_size = eng->vocab_size;
            ep.eps = eng->rms_norm_eps;
            for (uint32_t t = 0u; t < T; ++t) ep.token_ids[t] = args->token_ids[t];
            pass.set_pso(eng->p_embed_norm);
            pass.set_buf(0, eng->embed_table);
            pass.set_buf(1, sc, eng->scr.h_cur);
            pass.set_bytes(2, &ep, sizeof(ep));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        } else if (args->skip_embed_norm) {
            pass.copy_buf(b_x_ext.buf, b_x_ext.offset, sc, eng->scr.h_cur, (size_t)T * H * 2u);
            pass.barrier_blit_to_dispatch();
        } else {
            GlimmerNormParams np{T, H, eng->rms_norm_eps, 1.0f, 0u, 0u, 0u, 0u};
            pass.set_pso(eng->p_scaleless_norm);
            pass.set_buf(0, b_x_ext);
            pass.set_buf(1, sc, eng->scr.h_cur);
            pass.set_bytes(2, &np, sizeof(np));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        }

        const bool fuse_final = args->logits_mode == 2u || (args->logits_mode == 1u && T == 1u);
        const LamqBufRef proj{sc, eng->scr.proj_out, 0};
        const LamqBufRef residual{sc, eng->scr.h_cur, 0};
        const LamqBufRef norm{sc, eng->scr.h_norm, 0};

        // 1. Decoder Layers 0 .. num_layers - 1
        uint32_t global_slot = 0;
        for (uint32_t li = 0u; li < eng->num_layers; ++li) {
            const auto &L = eng->layers[li];

            // 1a. Later layers already have their input norm from the previous layer.
            if (li == 0u) {
                GlimmerNormParams np{T, H, eng->rms_norm_eps, 1.0f, L.norm_type[0], 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm);
                pass.set_buf(0, sc, eng->scr.h_cur);
                pass.set_buf(1, L.input_ln_w);
                pass.set_buf(2, sc, eng->scr.h_norm);
                pass.set_bytes(3, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1b. QKVG projection (fused or split) -> scr.qkvg
            const bool split_qkvg = L.qkvg_proj.kind == GLIMMER_LIN_NONE;
            const int qkvg_rc = split_qkvg
                ? eng->encode_split_bf16(pass, T, sc, eng->scr.h_norm, sc, eng->scr.x_rot,
                    {{L.q_proj, q_tmp}, {L.k_proj, k_tmp}, {L.v_proj, v_tmp}, {L.gate_proj, g_tmp}})
                : eng->encode_linear_bf16(pass, L.qkvg_proj, T, sc, eng->scr.h_norm, sc, eng->scr.qkvg);
            if (qkvg_rc) { pass.discard(); return qkvg_rc; }
            pass.barrier();

            // 1c. Prep QKVG: scaleless QK-norm + qk_scale_factor + conditional RoPE + KV store
            const bool is_sliding = (L.is_sliding != 0);
            if (is_sliding && !cache->swa_window) {
                pass.discard();
                return -3;
            }
            const bool stage_swa = (is_sliding && T > 1u);
            const int kv_idx = is_sliding ? 0 : gkv_idx;
            {
                const uint32_t flags = (is_sliding ? 1u : 0u)
                                     | (L.use_rope ? 2u : 0u)
                                     | (stage_swa ? 4u : 0u)
                                     | (args->has_tree_mask ? 16u : 0u)
                                     | (split_qkvg ? 32u : 0u);
                GlimmerPrepQkvgParams qp{
                    T, eng->num_heads, eng->num_kv_heads, eng->head_dim,
                    args->start_pos, cache->swa_window, cache->global_cap,
                    flags, eng->rms_norm_eps, eng->qk_scale_factor
                };
                if (args->has_tree_mask) {
                    std::memcpy(qp.tree_pos_offsets, args->tree_pos_offsets, sizeof(qp.tree_pos_offsets));
                }
                pass.set_pso(eng->p_prep_qkvg[kv_idx]);
                pass.set_buf(0, sc, eng->scr.qkvg);
                pass.set_buf(1, eng->inv_freq_buf, (NSUInteger)li * eng->inv_freq_stride);
                pass.set_buf(2, sc, eng->scr.q_rot);
                pass.set_buf(3, sc, eng->scr.attn_out); // Unused gate output. SDPA reads the projection directly.
                pass.set_buf(4, eng->c_kc[li]);
                pass.set_buf(5, eng->c_ks[li]);
                pass.set_buf(6, eng->c_kb[li]);
                pass.set_buf(7, eng->c_vc[li]);
                pass.set_buf(8, eng->c_vs[li]);
                pass.set_buf(9, eng->c_vb[li]);
                pass.set_buf(10, sc, eng->scr.blk_k);
                pass.set_buf(11, sc, eng->scr.blk_v);
                pass.set_bytes(12, &qp, sizeof(qp));
                pass.dispatch_tgs(MTLSizeMake((NSUInteger)T * (eng->num_heads + eng->num_kv_heads), 1, 1),
                                  MTLSizeMake(eng->head_dim, 1, 1));
                pass.barrier();
            }

            // 1d. 16:1 GQA Split-K SDPA + fused `* sigmoid(gate)` -> scr.attn_out
            {
                const uint32_t selected = is_sliding ? 0u : plan.n_selected;
                const uint32_t n_splits = selected ? plan.splits(T) : choose_sdpa_splits(
                    args->start_pos + T, is_sliding ? cache->swa_window : 0u, T);
                const uint32_t flags = (is_sliding ? 1u : 0u) | (stage_swa ? 2u : 0u)
                                     | (args->has_tree_mask ? 4u : 0u);
                const size_t gate_buf = split_qkvg ? g_tmp : eng->scr.qkvg;
                GlimmerSdpaParams sp{
                    T, eng->num_heads, eng->num_kv_heads, eng->head_dim,
                    args->start_pos, cache->swa_window, cache->global_cap,
                    n_splits, flags, split_qkvg ? Q_dim : qkvg_stride,
                    split_qkvg ? 0u : Q_dim + 2u * KV_dim, scale_log2, selected
                };
                if (args->has_tree_mask) {
                    std::memcpy(sp.tree_mask, args->tree_mask, sizeof(sp.tree_mask));
                    std::memcpy(sp.tree_pos_offsets, args->tree_pos_offsets, sizeof(sp.tree_pos_offsets));
                }
                const GlimmerKV kv{eng->c_kc[li], eng->c_ks[li], eng->c_kb[li],
                                   eng->c_vc[li], eng->c_vs[li], eng->c_vb[li]};
                const LamqBufRef q{sc, eng->scr.q_rot, 0};
                const LamqBufRef blocks{sc, plan.ids, 0};
                if (!is_sliding && plan.layer_bytes) {
                    eng->encode_envelopes(pass, plan, global_slot, kv_idx, kv);
                    if (selected) {
                        pass.barrier();
                        eng->encode_selection(pass, plan, global_slot, q, sc, blocks);
                        pass.barrier();
                    }
                    ++global_slot;
                }
                eng->encode_sdpa(pass, sp, kv_idx, q, kv,
                    {sc, eng->scr.blk_k, 0}, {sc, eng->scr.blk_v, 0}, {sc, gate_buf, 0},
                    {sc, eng->scr.o_part, 0}, {sc, eng->scr.lse_part, 0}, {sc, eng->scr.attn_out, 0}, blocks);
                pass.barrier();

                // Commit staged SWA block K/V into ring buffer (after SDPA finished reading old slots!)
                if (stage_swa) {
                    const size_t rb_k_off = need_rb ? ((size_t)L.swa_slot * eng->rb_layer_stride) : 0u;
                    const size_t rb_v_off = need_rb ? (eng->rb_v_off + (size_t)L.swa_slot * eng->rb_layer_stride) : 0u;
                    id<MTLBuffer> rb_use = need_rb ? eng->rb_buf : sc;
                    GlimmerSwaRingParams rp{
                        T, eng->num_kv_heads, eng->head_dim,
                        args->start_pos, cache->swa_window, 0u, need_rb ? 1u : 0u, 0u
                    };
                    pass.set_pso(eng->p_swa_commit);
                    pass.set_buf(0, sc, eng->scr.blk_k);
                    pass.set_buf(1, sc, eng->scr.blk_v);
                    pass.set_buf(2, eng->c_kc[li]);
                    pass.set_buf(3, eng->c_vc[li]);
                    pass.set_buf(4, rb_use, rb_k_off);
                    pass.set_buf(5, rb_use, rb_v_off);
                    pass.set_bytes(6, &rp, sizeof(rp));
                    pass.dispatch_tgs(MTLSizeMake((NSUInteger)T * eng->num_kv_heads, 1, 1),
                                      MTLSizeMake(eng->head_dim, 1, 1));
                }
            }

            // 1e. o_proj -> scr.proj_out
            {
                int rc = eng->encode_linear_bf16(pass, L.o_proj, T, sc, eng->scr.attn_out, sc, eng->scr.proj_out);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();
            }

            // 1f-g. Add the normalised attention output and prepare the MLP input.
            eng->encode_add_rms_res_rms(
                pass, T, H, eng->post_norm_eps, eng->rms_norm_eps, proj, residual,
                L.post_attn_ln_w, L.norm_type[1], L.pre_ffn_ln_w, L.norm_type[2], true, residual, norm);
            pass.barrier();

            // 1h-i. GateUp, SwiGLU and down projection.
            {
                int rc = eng->encode_mlp(pass, L, T, sc, eng->scr.h_norm, sc, eng->scr.proj_out);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();
            }

            // 1j. Capture the BF16 residual before the next input norm or final norm.
            const uint32_t slot = li < 64u ? tap_slots[li] : 0xFFFFFFFFu;
            const bool last = li + 1u == eng->num_layers;
            if (!last || fuse_final) {
                const auto &w2 = last ? eng->final_norm_w : eng->layers[li + 1u].input_ln_w;
                const uint32_t type2 = last ? (uint32_t)eng->final_norm_w_is_f32 : eng->layers[li + 1u].norm_type[0];
                eng->encode_add_rms_res_rms(
                    pass, T, H, eng->post_norm_eps, eng->rms_norm_eps, proj, residual,
                    L.post_ffn_ln_w, L.norm_type[3], w2, type2, !last, residual, norm,
                    b_tapped, n_taps, slot, args->tap_layout);
                pass.barrier();
            } else {
                // No logits or only the last row: do not normalise the entire block.
                GlimmerNormParams np{T, H, eng->post_norm_eps, 1.0f, L.norm_type[3], 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm_res);
                pass.set_buf(0, proj);
                pass.set_buf(1, residual);
                pass.set_buf(2, L.post_ffn_ln_w);
                pass.set_buf(3, residual);
                pass.set_bytes(4, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
                if (slot < n_taps) {
                    GlimmerTapCopyParams tp{T, H, n_taps, slot, args->tap_layout, 0u, 0u, 0u};
                    pass.set_pso(eng->p_copy_tap);
                    pass.set_buf(0, residual);
                    pass.set_buf(1, b_tapped);
                    pass.set_bytes(2, &tp, sizeof(tp));
                    pass.dispatch_tgs(MTLSizeMake((H + 1023u) / 1024u, T, 1), MTLSizeMake(256, 1, 1));
                }
            }
        }

        // 2. Final Standard (non-centered) RMSNorm + LM Head + Softcap + Optional Argmax
        eng->cert_rows = 0;
        uint32_t n_lg_rows = 0u;
        if (args->logits_mode != 0u) {
            n_lg_rows = (args->logits_mode == 1u) ? 1u : T;
            if (!fuse_final) {
                const NSUInteger h_in_off = eng->scr.h_cur + (NSUInteger)(T - n_lg_rows) * H * 2u;
                GlimmerNormParams np{n_lg_rows, H, eng->rms_norm_eps, 1.0f, (uint32_t)eng->final_norm_w_is_f32, 0u, 0u, 0u};
                pass.set_pso(eng->p_final_norm);
                pass.set_buf(0, sc, h_in_off);
                pass.set_buf(1, eng->final_norm_w);
                pass.set_buf(2, norm);
                pass.set_bytes(3, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(n_lg_rows, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            const bool greedy = args->compute_argmax != 0u;
            const int rc = eng->encode_linear_f32(
                pass, eng->lm_head, n_lg_rows, sc, eng->scr.h_norm, b_logits.buf, b_logits.offset,
                eng->output_multiplier, eng->final_logit_softcapping, greedy, args->cert_log_margin
            );
            if (rc != 0) { pass.discard(); return rc; }
            if (greedy && !eng->cert_rows) {
                const uint32_t n_parts = GlimmerScratchLayout::kArgmaxParts;
                GlimmerDims4 ad{n_lg_rows, eng->vocab_size, n_parts, 0u};
                pass.barrier();
                pass.set_pso(eng->p_argmax_part);
                pass.set_buf(0, b_logits);
                pass.set_buf(1, sc, eng->scr.arg_part_ids);
                pass.set_buf(2, sc, eng->scr.arg_part_vals);
                pass.set_bytes(3, &ad, sizeof(ad));
                pass.dispatch_tgs(MTLSizeMake(n_parts, n_lg_rows, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
                pass.set_pso(eng->p_argmax_reduce);
                pass.set_buf(0, sc, eng->scr.arg_part_ids);
                pass.set_buf(1, sc, eng->scr.arg_part_vals);
                pass.set_buf(2, eng->io_buf, eng->io_argmax_ids_off);
                pass.set_buf(3, eng->io_buf, eng->io_argmax_vals_off);
                pass.set_bytes(4, &ad, sizeof(ad));
                pass.dispatch_tgs(MTLSizeMake(n_lg_rows, 1, 1), MTLSizeMake(64, 1, 1));
            }
        }

        eng->timestamp(pass, 1);
        int rc = pass.commit_and_wait();
        eng->env_valid_tokens = rc ? 0u : plan.p.valid_len;
        if (rc != 0) return rc;

        if (need_rb) {
            eng->last_rb_T = T;
            eng->last_rb_start_pos = args->start_pos;
            eng->has_valid_rb = true;
        } else {
            eng->has_valid_rb = false;
        }

        if (args->logits_mode != 0u && args->compute_argmax != 0u) {
            const uint32_t *ids = (const uint32_t *)((const uint8_t *)eng->io_buf.contents + eng->io_argmax_ids_off);
            for (uint32_t r = 0u; r < n_lg_rows; ++r) {
                args->argmax_out[r] = ids[r];
            }
        }
        return 0;
    }
}

int glimmer_engine_commit_cb(GlimmerNativeEngine *eng, void *lamq_mtl4_pass) {
    auto *pass = static_cast<LamqMtl4Pass *>(lamq_mtl4_pass);
    if (!eng || !pass || pass->ctx != eng->ctx) return -1;
    @autoreleasepool { return pass->commit_and_wait(); }
}

int glimmer_engine_encode_rollback(
    GlimmerNativeEngine *eng, void *lamq_mtl4_pass, const GlimmerCacheDesc *cache,
    uint32_t n_keep, uint32_t start_pos
) {
    auto *encoder = static_cast<LamqMtl4Pass *>(lamq_mtl4_pass);
    if (!eng || !encoder || encoder->ctx != eng->ctx || !cache || !eng->model_bound) return -1;
    if (eng->has_valid_rb && eng->num_swa_layers &&
        (cache != eng->bound_cache || start_pos != eng->last_rb_start_pos)) {
        return -2;
    }
    // Invalidate global sparse envelopes from start_pos onward before rollback or
    // GPU tree KV compaction so the touched 64-token block is rebuilt cleanly.
    if (cache == eng->bound_cache) {
        eng->env_valid_tokens = std::min(eng->env_valid_tokens, start_pos);
    }
    if (!eng->has_valid_rb || !eng->num_swa_layers) return 0;
    eng->has_valid_rb = false;
    if (n_keep >= eng->last_rb_T) return 0;
    auto &pass = *encoder;
    for (uint32_t li = 0u; li < eng->num_layers; ++li) {
        const auto &L = eng->layers[li];
        if (!L.is_sliding || L.swa_slot < 0) continue;

        const size_t rb_k_off = (size_t)L.swa_slot * eng->rb_layer_stride;
        const size_t rb_v_off = eng->rb_v_off + (size_t)L.swa_slot * eng->rb_layer_stride;
        GlimmerSwaRingParams rp{
            eng->last_rb_T, eng->num_kv_heads, eng->head_dim,
            start_pos, cache->swa_window, n_keep, 0u, 0u
        };
        pass.set_pso(eng->p_swa_restore);
        pass.set_buf(0, eng->rb_buf, rb_k_off);
        pass.set_buf(1, eng->rb_buf, rb_v_off);
        pass.set_buf(2, eng->c_kc[li]);
        pass.set_buf(3, eng->c_vc[li]);
        pass.set_bytes(4, &rp, sizeof(rp));
        pass.dispatch_tgs(MTLSizeMake((NSUInteger)eng->last_rb_T * eng->num_kv_heads, 1, 1),
                          MTLSizeMake(eng->head_dim, 1, 1));
    }

    pass.barrier();
    return 0;
}

int glimmer_engine_rollback(
    GlimmerNativeEngine *eng, const GlimmerCacheDesc *cache, uint32_t n_keep, uint32_t start_pos
) {
    if (!eng || !eng->model_bound || !cache) return -1;
    if (!eng->has_valid_rb) {
        if (cache == eng->bound_cache) {
            eng->env_valid_tokens = std::min(eng->env_valid_tokens, start_pos);
        }
        return 0;
    }
    @autoreleasepool {
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -2;
        int rc = glimmer_engine_encode_rollback(eng, &pass, cache, n_keep, start_pos);
        if (rc) { pass.discard(); return rc; }
        return glimmer_engine_commit_cb(eng, &pass);
    }
}

// ============================================================================
// Standalone Unit-Test Kernel Entry Points
// ============================================================================

int glimmer_test_enable_timestamps(GlimmerNativeEngine *eng, int enable) {
    if (!eng || !eng->ctx || !eng->ctx->supports_metal4) return -1;
    if (!enable) {
        eng->timestamp_heap = nil;
        return 0;
    }
    if (@available(macOS 26.0, *)) {
        auto desc = [MTL4CounterHeapDescriptor new];
        desc.type = MTL4CounterHeapTypeTimestamp;
        desc.count = 2;
        eng->timestamp_heap = [eng->ctx->device newCounterHeapWithDescriptor:desc error:nullptr];
    }
    return eng->timestamp_heap ? 0 : -2;
}

double glimmer_test_command_ms(GlimmerNativeEngine *eng) {
    if (!eng || !eng->timestamp_heap) return 0;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            NSData *data = [(id<MTL4CounterHeap>)eng->timestamp_heap resolveCounterRange:NSMakeRange(0, 2)];
            const auto hz = [eng->ctx->device queryTimestampFrequency];
            if (!hz || data.length != 2 * sizeof(MTL4TimestampHeapEntry)) return 0;
            const auto *ticks = (const MTL4TimestampHeapEntry *)data.bytes;
            if (ticks[0].timestamp && ticks[1].timestamp > ticks[0].timestamp)
                return 1000.0 * (ticks[1].timestamp - ticks[0].timestamp) / hz;
        }
    }
    return 0;
}

int glimmer_test_scaleless_rmsnorm(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, float scale_mult,
    LamqPtrView x_bf16, LamqPtrView y_bf16
) {
    if (!eng || !eng->ctx || N_rows == 0u || D == 0u) return -1;
    @autoreleasepool {
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto by = eng->ctx->wrap(y_bf16, true);
        if (!bx.buf || !by.buf) return -2;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -3;
        GlimmerNormParams np{N_rows, D, eps, scale_mult, 0u, 0u, 0u, 0u};
        pass.set_pso(eng->p_scaleless_norm);
        pass.set_buf(0, bx);
        pass.set_buf(1, by);
        pass.set_bytes(2, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(N_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_centered_rmsnorm(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, int32_t w_is_f32,
    LamqPtrView x_bf16, LamqPtrView w, LamqPtrView y_bf16
) {
    if (!eng || !eng->ctx || N_rows == 0u || D == 0u) return -1;
    @autoreleasepool {
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto bw = eng->ctx->wrap(w, true);
        auto by = eng->ctx->wrap(y_bf16, true);
        if (!bx.buf || !bw.buf || !by.buf) return -2;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -3;
        GlimmerNormParams np{N_rows, D, eps, 1.0f, (uint32_t)w_is_f32, 0u, 0u, 0u};
        pass.set_pso(eng->p_centered_norm);
        pass.set_buf(0, bx);
        pass.set_buf(1, bw);
        pass.set_buf(2, by);
        pass.set_bytes(3, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(N_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_centered_rmsnorm_res_add(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, int32_t w_is_f32,
    LamqPtrView x_bf16, LamqPtrView residual_bf16, LamqPtrView w, LamqPtrView out_bf16
) {
    if (!eng || !eng->ctx || N_rows == 0u || D == 0u) return -1;
    @autoreleasepool {
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto br = eng->ctx->wrap(residual_bf16, true);
        auto bw = eng->ctx->wrap(w, true);
        auto bo = eng->ctx->wrap(out_bf16, true);
        if (!bx.buf || !br.buf || !bw.buf || !bo.buf) return -2;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -3;
        GlimmerNormParams np{N_rows, D, eps, 1.0f, (uint32_t)w_is_f32, 0u, 0u, 0u};
        pass.set_pso(eng->p_centered_norm_res);
        pass.set_buf(0, bx);
        pass.set_buf(1, br);
        pass.set_buf(2, bw);
        pass.set_buf(3, bo);
        pass.set_bytes(4, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(N_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_add_rms_res_rms(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t D, float eps1, float eps2,
    uint32_t w1_type, uint32_t w2_type, uint32_t centered2,
    uint32_t n_taps, uint32_t tap_slot, uint32_t tap_layout,
    LamqPtrView x_bf16, LamqPtrView residual_bf16, LamqPtrView w1, LamqPtrView w2,
    LamqPtrView res_out_bf16, LamqPtrView y_norm_bf16, LamqPtrView tap_out_bf16
) {
    if (!eng || !eng->ctx || !T || !D || (D & 3u) || w1_type > 2u || w2_type > 2u ||
        centered2 > 1u || tap_layout > 1u || (n_taps && tap_slot >= n_taps)) return -1;
    const size_t bytes = (size_t)T * D * 2u;
    if (x_bf16.nbytes < bytes || residual_bf16.nbytes < bytes ||
        res_out_bf16.nbytes < bytes || y_norm_bf16.nbytes < bytes ||
        w1.nbytes < (size_t)D * (w1_type == 1u ? 4u : 2u) ||
        w2.nbytes < (size_t)D * (w2_type == 1u ? 4u : 2u) ||
        tap_out_bf16.nbytes < n_taps * bytes) return -2;
    @autoreleasepool {
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto br = eng->ctx->wrap(residual_bf16, true);
        auto bw1 = eng->ctx->wrap(w1, true);
        auto bw2 = eng->ctx->wrap(w2, true);
        auto bo = eng->ctx->wrap(res_out_bf16, true);
        auto by = eng->ctx->wrap(y_norm_bf16, true);
        auto bt = n_taps ? eng->ctx->wrap(tap_out_bf16, true) : LamqBufRef{};
        if (!bx.buf || !br.buf || !bw1.buf || !bw2.buf || !bo.buf || !by.buf || (n_taps && !bt.buf)) return -2;
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -3;
        eng->encode_add_rms_res_rms(pass, T, D, eps1, eps2, bx, br, bw1, w1_type, bw2, w2_type,
                                    centered2 != 0u, bo, by, bt, n_taps, tap_slot, tap_layout);
        const int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_prep_qkvg(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t swa_window, uint32_t kv_cap,
    int32_t is_sliding, int32_t use_rope, float rope_theta,
    float eps, float qk_scale_factor, uint32_t kv_bits,
    LamqPtrView qkvg_bf16,
    LamqPtrView q_out_bf16,
    LamqPtrView gate_out_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias
) {
    if (!eng || !eng->ctx || T == 0u || GlimmerNativeEngine::hd_to_idx(head_dim) < 0) return -1;
    if (T > 16u || (is_sliding ? !swa_window : (kv_cap < T || start_pos > kv_cap - T))) return -1;
    const int kv_idx = is_sliding ? 0 : GlimmerNativeEngine::kv_bits_to_idx(kv_bits);
    if (kv_idx < 0) return -2;

    @autoreleasepool {
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(4096u);
        if (!sc) return -3;

        // Write inv_freq into scratch[0..head_dim/2*4]
        const uint32_t half_d = head_dim >> 1u;
        float *inv_p = (float *)sc.contents;
        if (use_rope && rope_theta > 0.0f) {
            const double log_t = std::log((double)rope_theta);
            for (uint32_t i = 0u; i < half_d; ++i) {
                inv_p[i] = (float)std::exp(-2.0 * (double)i / (double)head_dim * log_t);
            }
        } else {
            std::memset(inv_p, 0, half_d * sizeof(float));
        }

        auto b_qkvg = eng->ctx->wrap(qkvg_bf16, true);
        auto b_q = eng->ctx->wrap(q_out_bf16, true);
        auto b_g = gate_out_bf16.ptr ? eng->ctx->wrap(gate_out_bf16, true) : LamqBufRef{sc, 0, 0};
        auto b_kc = eng->ctx->wrap(k_cache, true);
        auto b_vc = eng->ctx->wrap(v_cache, true);
        auto b_ks = k_scale.ptr ? eng->ctx->wrap(k_scale, true) : LamqBufRef{sc, 0, 0};
        auto b_kb = k_bias.ptr ? eng->ctx->wrap(k_bias, true) : LamqBufRef{sc, 0, 0};
        auto b_vs = v_scale.ptr ? eng->ctx->wrap(v_scale, true) : LamqBufRef{sc, 0, 0};
        auto b_vb = v_bias.ptr ? eng->ctx->wrap(v_bias, true) : LamqBufRef{sc, 0, 0};
        if (!b_qkvg.buf || !b_q.buf || !b_kc.buf || !b_vc.buf) return -4;

        const uint32_t flags = (is_sliding ? 1u : 0u)
                             | (use_rope ? 2u : 0u)
                             | (gate_out_bf16.ptr ? 8u : 0u);
        GlimmerPrepQkvgParams qp{
            T, n_heads, n_kv_heads, head_dim,
            start_pos, swa_window, kv_cap, flags, eps, qk_scale_factor
        };

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -5;
        pass.set_pso(eng->p_prep_qkvg[kv_idx]);
        pass.set_buf(0, b_qkvg);
        pass.set_buf(1, sc, 0);
        pass.set_buf(2, b_q);
        pass.set_buf(3, b_g);
        pass.set_buf(4, b_kc);
        pass.set_buf(5, b_ks);
        pass.set_buf(6, b_kb);
        pass.set_buf(7, b_vc);
        pass.set_buf(8, b_vs);
        pass.set_buf(9, b_vb);
        pass.set_buf(10, sc, 0);
        pass.set_buf(11, sc, 0);
        pass.set_bytes(12, &qp, sizeof(qp));
        pass.dispatch_tgs(MTLSizeMake((NSUInteger)T * (n_heads + n_kv_heads), 1, 1),
                          MTLSizeMake(head_dim, 1, 1));
        int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

static int glimmer_test_sdpa(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t swa_window, uint32_t kv_cap,
    int32_t is_sliding, uint32_t kv_bits, uint32_t n_splits,
    LamqPtrView q_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias,
    LamqPtrView gate_bf16,
    LamqPtrView out_bf16,
    uint32_t k, uint32_t sink, uint32_t recent, uint32_t incremental,
    LamqPtrView out_selected_blocks, uint32_t *out_selected_count, uint32_t stage
) {
    if (!eng || !eng->ctx || T == 0u || n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return -1;
    const int hd_idx = GlimmerNativeEngine::hd_to_idx(head_dim);
    if (T > 16u || (is_sliding ? !swa_window : (kv_cap < T || start_pos > kv_cap - T))) return -1;
    const int kv_idx = is_sliding ? 0 : GlimmerNativeEngine::kv_bits_to_idx(kv_bits);
    if (hd_idx < 0 || kv_idx < 0) return -2;

    @autoreleasepool {
        const size_t partial_cap = (size_t)sdpa_split_limit(T) * n_heads * T * (head_dim + 1u) * 4u + 512u;
        GlimmerEnvPlan plan(T, n_heads, n_kv_heads, head_dim, start_pos, kv_cap, k,
                            0u, sink, recent, 0, k ? partial_cap : 0, true);
        if (k) {
            const GlimmerNativeEngine::TestCache key{k_cache.ptr, k_scale.ptr, k_bias.ptr,
                                                     kv_bits, kv_cap, head_dim, n_kv_heads};
            if (eng->bound_cache) glimmer_engine_invalidate_cache(eng);
            if (!incremental || key != eng->test_cache) eng->env_valid_tokens = 0;
            eng->test_cache = key;
            if (!eng->prepare_envelopes(plan, 1u, start_pos)) return -3;
            if (stage == 2u && eng->env_valid_tokens != plan.p.valid_len) return -4;
            if (out_selected_blocks.ptr &&
                out_selected_blocks.nbytes < (size_t)n_kv_heads * plan.n_selected * 4u) return -4;
        }
        const uint32_t sp_cnt = k ? plan.splits(T) : n_splits ? std::min(n_splits, GlimmerScratchLayout::kMaxSplits)
            : choose_sdpa_splits(start_pos + T, is_sliding ? swa_window : 0u, T);
        const size_t o_bytes = lamq_align_up((size_t)sp_cnt * n_heads * T * head_dim * 4u, 256u);
        const size_t lse_bytes = lamq_align_up((size_t)sp_cnt * n_heads * T * 4u, 256u);
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(std::max(plan.scratch_bytes, o_bytes + lse_bytes));
        if (!sc) return -3;

        auto b_q = eng->ctx->wrap(q_bf16, true);
        auto b_kc = eng->ctx->wrap(k_cache, true);
        auto b_vc = eng->ctx->wrap(v_cache, true);
        auto b_ks = k_scale.ptr ? eng->ctx->wrap(k_scale, true) : LamqBufRef{sc, 0, 0};
        auto b_kb = k_bias.ptr ? eng->ctx->wrap(k_bias, true) : LamqBufRef{sc, 0, 0};
        auto b_vs = v_scale.ptr ? eng->ctx->wrap(v_scale, true) : LamqBufRef{sc, 0, 0};
        auto b_vb = v_bias.ptr ? eng->ctx->wrap(v_bias, true) : LamqBufRef{sc, 0, 0};
        auto b_g = eng->ctx->wrap(gate_bf16, true);
        auto b_o = eng->ctx->wrap(out_bf16, true);
        const LamqBufRef blocks = out_selected_blocks.ptr ? eng->ctx->wrap(out_selected_blocks, true)
                                                          : LamqBufRef{sc, plan.ids, 0};
        if (!b_q.buf || !b_kc.buf || !b_vc.buf || !b_g.buf || !b_o.buf || !blocks.buf) return -4;
        if (kv_idx && (!k_scale.ptr || !k_bias.ptr || !v_scale.ptr || !v_bias.ptr ||
                       !b_ks.buf || !b_kb.buf || !b_vs.buf || !b_vb.buf)) return -4;

        const uint32_t Q_dim = n_heads * head_dim;
        const float scale_log2 = (1.0f / std::sqrt((float)head_dim)) * 1.4426950408889634f;

        GlimmerSdpaParams sp{
            T, n_heads, n_kv_heads, head_dim,
            start_pos, swa_window, kv_cap, sp_cnt,
            is_sliding ? 1u : 0u, Q_dim, 0u, scale_log2, plan.n_selected
        };

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -5;
        eng->timestamp(pass, 0);
        const GlimmerKV kv{b_kc, b_ks, b_kb, b_vc, b_vs, b_vb};
        if (k && stage != 2u) {
            eng->encode_envelopes(pass, plan, 0u, kv_idx, kv);
            if (stage == 0u) pass.barrier();
        }
        if (k && stage != 1u) {
            eng->encode_selection(pass, plan, 0u, b_q, sc, blocks);
            if (stage == 0u) pass.barrier();
        }
        if (stage == 0u) {
            eng->encode_sdpa(pass, sp, kv_idx, b_q, kv, {sc, 0, 0}, {sc, 0, 0}, b_g,
                             {sc, 0, 0}, {sc, o_bytes, 0}, b_o, blocks);
        }
        eng->timestamp(pass, 1);
        const int rc = pass.commit_and_wait();
        if (k) {
            eng->env_valid_tokens = rc ? 0u : plan.p.valid_len;
            if (!rc && out_selected_count && stage != 1u)
                std::memcpy(out_selected_count, (uint8_t*)sc.contents + plan.count, sizeof(uint32_t));
            // Do not retain borrowed test buffers. Only the envelope survives.
            eng->ctx->clear_dynamic_maps();
        } else {
            glimmer_engine_invalidate_cache(eng);
        }
        return rc;
    }
}

int glimmer_test_sdpa_splitk_gate(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t swa_window, uint32_t kv_cap,
    int32_t is_sliding, uint32_t kv_bits, uint32_t n_splits,
    LamqPtrView q_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias,
    LamqPtrView gate_bf16,
    LamqPtrView out_bf16
) {
    return glimmer_test_sdpa(eng, T, n_heads, n_kv_heads, head_dim, start_pos, swa_window, kv_cap,
        is_sliding, kv_bits, n_splits, q_bf16, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias,
        gate_bf16, out_bf16, 0, 0, 0, 0, {}, nullptr, 0);
}

int glimmer_test_sdpa_sparse_gate(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t kv_cap, uint32_t kv_bits,
    uint32_t k, uint32_t sink, uint32_t recent, uint32_t skip_env_build,
    LamqPtrView q_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias,
    LamqPtrView gate_bf16, LamqPtrView out_bf16,
    LamqPtrView out_selected_blocks, uint32_t *out_selected_count, uint32_t stage
) {
    if (!k || stage > 2u) return -1;
    return glimmer_test_sdpa(eng, T, n_heads, n_kv_heads, head_dim, start_pos, 0u, kv_cap,
        0, kv_bits, 0u, q_bf16, k_cache, k_scale, k_bias, v_cache, v_scale, v_bias,
        gate_bf16, out_bf16, k, sink, recent, skip_env_build, out_selected_blocks, out_selected_count, stage);
}

int glimmer_test_swiglu(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t I,
    LamqPtrView gate_up_bf16,
    LamqPtrView out_bf16
) {
    if (!eng || !eng->ctx || T == 0u || I == 0u) return -1;
    @autoreleasepool {
        auto bgu = eng->ctx->wrap(gate_up_bf16, true);
        auto bo = eng->ctx->wrap(out_bf16, true);
        if (!bgu.buf || !bo.buf) return -2;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -3;
        GlimmerSwiGLUParams gp{T, I, 2u * I, I};
        pass.set_pso(eng->p_swiglu);
        pass.set_buf(0, bgu);
        pass.set_buf(1, bo);
        pass.set_bytes(2, &gp, sizeof(gp));
        pass.dispatch_tgs(MTLSizeMake((I + 1023u) / 1024u, T, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_logit_softcap(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t V,
    float output_multiplier, float softcap,
    uint32_t top_k,
    LamqPtrView in_logits_f32,
    LamqPtrView out_logits_f32,
    uint32_t *out_argmax,
    uint32_t *out_topk_ids,
    float *out_topk_vals
) {
    if (!eng || !eng->ctx || T == 0u || V == 0u) return -1;
    @autoreleasepool {
        const uint32_t n_parts = 64u;
        const uint32_t tk = std::min<uint32_t>(top_k, 32u);
        const size_t part_ids_off = 0u;
        const size_t part_vals_off = lamq_align_up((size_t)T * n_parts * std::max<uint32_t>(tk, 1u) * 4u, 256u);
        const size_t out_ids_off = lamq_align_up(part_vals_off + (size_t)T * n_parts * std::max<uint32_t>(tk, 1u) * 4u, 256u);
        const size_t out_vals_off = lamq_align_up(out_ids_off + (size_t)T * std::max<uint32_t>(tk, 1u) * 4u, 256u);
        const size_t total = lamq_align_up(out_vals_off + (size_t)T * std::max<uint32_t>(tk, 1u) * 4u, 256u);
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(total);
        if (!sc) return -2;

        auto bi = eng->ctx->wrap(in_logits_f32, true);
        auto bo = eng->ctx->wrap(out_logits_f32, true);
        if (!bi.buf || !bo.buf) return -3;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -4;

        GlimmerSoftcapParams scp{T, V, output_multiplier, softcap, n_parts, out_argmax ? 1u : 0u, tk, 0u};
        pass.set_pso(eng->p_softcap);
        pass.set_buf(0, bi);
        pass.set_buf(1, bo);
        pass.set_buf(2, sc, part_ids_off);
        pass.set_buf(3, sc, part_vals_off);
        pass.set_bytes(4, &scp, sizeof(scp));
        pass.dispatch_tgs(MTLSizeMake(n_parts, T, 1), MTLSizeMake(256, 1, 1));

        if (out_argmax && eng->p_argmax_reduce) {
            pass.barrier();
            GlimmerDims4 ad{T, V, n_parts, 0u};
            pass.set_pso(eng->p_argmax_reduce);
            pass.set_buf(0, sc, part_ids_off);
            pass.set_buf(1, sc, part_vals_off);
            pass.set_buf(2, sc, out_ids_off);
            pass.set_buf(3, sc, out_vals_off);
            pass.set_bytes(4, &ad, sizeof(ad));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
        }

        const size_t tk_out_ids_off = out_ids_off + (out_argmax ? 0u : 0u);
        if (tk > 0u && out_topk_ids && out_topk_vals) {
            // Note: run argmax read before top-k OR keep separate offsets; let's run in separate pass or finish argmax first
            pass.barrier();
            pass.set_pso(eng->p_topk_part);
            pass.set_buf(0, bo);
            pass.set_buf(1, sc, part_ids_off);
            pass.set_buf(2, sc, part_vals_off);
            pass.set_bytes(3, &scp, sizeof(scp));
            pass.dispatch_tgs(MTLSizeMake(n_parts, T, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();

            pass.set_pso(eng->p_topk_merge);
            pass.set_buf(0, sc, part_ids_off);
            pass.set_buf(1, sc, part_vals_off);
            pass.set_buf(2, sc, tk_out_ids_off);
            pass.set_buf(3, sc, out_vals_off);
            pass.set_bytes(4, &scp, sizeof(scp));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }

        int rc = pass.commit_and_wait();
        if (rc == 0) {
            const uint8_t *base = (const uint8_t *)sc.contents;
            if (tk > 0u && out_topk_ids && out_topk_vals) {
                std::memcpy(out_topk_ids, base + tk_out_ids_off, (size_t)T * tk * sizeof(uint32_t));
                std::memcpy(out_topk_vals, base + out_vals_off, (size_t)T * tk * sizeof(float));
                if (out_argmax) {
                    for (uint32_t t = 0u; t < T; ++t) out_argmax[t] = out_topk_ids[(size_t)t * tk];
                }
            } else if (out_argmax) {
                std::memcpy(out_argmax, base + out_ids_off, (size_t)T * sizeof(uint32_t));
            }
        }
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_cert_head(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, uint32_t *out_argmax
) {
    if (!eng || !eng->model_bound || !eng->is_cert(eng->lm_head) ||
        !T || T > GlimmerScratchLayout::kTMax || x_bf16.nbytes < (size_t)T * eng->lm_head.K * 2) return -1;
    @autoreleasepool {
        auto x = eng->ctx->wrap(x_bf16, true);
        LamqMtl4Pass pass;
        if (!x.buf || !pass.begin(eng->ctx)) return -2;
        eng->timestamp(pass, 0);
        int rc = eng->encode_cert(pass, eng->lm_head, T, x.buf, x.offset, eng->io_buf, eng->io_logits_off,
                                  eng->output_multiplier, eng->final_logit_softcapping, out_argmax != nullptr, 0.f);
        if (rc || (out_argmax && !eng->cert_rows)) {
            pass.discard();
            if (!rc) rc = -3;
        } else {
            eng->timestamp(pass, 1);
            rc = pass.commit_and_wait();
            if (!rc && out_argmax)
                std::memcpy(out_argmax, (const uint8_t *)eng->io_buf.contents + eng->io_argmax_ids_off, T * 4u);
        }
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_linear(
    GlimmerNativeEngine *eng,
    const GlimmerLinearDesc *lin,
    uint32_t T,
    int32_t out_f32,
    LamqPtrView x_bf16,
    LamqPtrView y_out
) {
    if (!eng || !eng->ctx || !lin || !T || T > (lin->kind == GLIMMER_LIN_STQ ? 512u : 16u)) return -1;
    if (x_bf16.nbytes < (size_t)T * lin->K * 2u ||
        y_out.nbytes < (size_t)T * lin->M * (out_f32 ? 4u : 2u)) return -2;
    @autoreleasepool {
        auto bl = wrap_linear(eng->ctx, *lin, true);
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto by = eng->ctx->wrap(y_out, true);
        if (!bx.buf || !by.buf) return -2;
        size_t bytes = 0;
        if (lin->kind == GLIMMER_LIN_STQ) {
            const StqShape shape(*lin, T, out_f32);
            bytes = lamq_align_up(shape.packed_bytes, 256u) + shape.tm2_bytes;
        } else bytes = (size_t)T * lin->K * 2u;
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(eng->scr.x_rot[0] + bytes);
        LamqMtl4Pass pass;
        if (!sc || !pass.begin(eng->ctx, true)) return -3;
        eng->timestamp(pass, 0);
        int rc = out_f32
            ? eng->encode_linear_f32(pass, bl, T, bx.buf, bx.offset, by.buf, by.offset)
            : eng->encode_linear_bf16(pass, bl, T, bx.buf, bx.offset, by.buf, by.offset);
        if (rc != 0) {
            pass.discard();
            glimmer_engine_invalidate_cache(eng);
            return rc;
        }
        eng->timestamp(pass, 1);
        rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_stq_split(
    GlimmerNativeEngine *eng, const GlimmerLinearDesc *first, const GlimmerLinearDesc *second,
    uint32_t T, LamqPtrView x_bf16, LamqPtrView y_bf16
) {
    if (!eng || !eng->ctx || !first || !second || !T || T > 512u ||
        first->kind != GLIMMER_LIN_STQ || second->kind != GLIMMER_LIN_STQ || first->K != second->K) return -1;
    const size_t plane = (size_t)T * first->M * 2u;
    if (x_bf16.nbytes < (size_t)T * first->K * 2u ||
        y_bf16.nbytes < plane + (size_t)T * second->M * 2u) return -2;
    @autoreleasepool {
        auto ctx = eng->ctx;
        const StqShape a(*first, T), b(*second, T);
        const StqArena rot{0, lamq_align_up(std::max(a.packed_bytes, b.packed_bytes), 256u)};
        if (!ctx->ensure_scratch(rot[2] + std::max(a.tm2_bytes, b.tm2_bytes))) return -3;
        const auto left = wrap_linear(ctx, *first, true);
        const auto right = wrap_linear(ctx, *second, true);
        auto x = ctx->wrap(x_bf16, true);
        auto y = ctx->wrap(y_bf16, true);
        LamqMtl4Pass pass;
        if (!x.buf || !y.buf || !pass.begin(ctx)) return -3;
        int rc = eng->encode_split_bf16(pass, T, x.buf, x.offset, y.buf, rot,
                                        {{left, y.offset}, {right, y.offset + plane}});
        if (rc) pass.discard();
        else rc = pass.commit_and_wait();
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

int glimmer_test_stq_mlp(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, LamqPtrView y_bf16
) {
    if (!eng || !eng->model_bound || !T || T > GlimmerScratchLayout::kTMax) return -1;
    const auto &layer = eng->layers.front();
    const uint32_t H = eng->hidden_size, I = eng->intermediate_size;
    const auto is_stq = [](const GlimmerBoundLinear &lin, uint32_t m, uint32_t k) {
        return lin.kind == GLIMMER_LIN_STQ && lin.M == m && lin.K == k;
    };
    const bool valid_gu = layer.gate_up_proj.kind == GLIMMER_LIN_NONE
        ? is_stq(layer.mlp_gate_proj, I, H) && is_stq(layer.mlp_up_proj, I, H)
        : is_stq(layer.gate_up_proj, 2 * I, H);
    if (!valid_gu || !is_stq(layer.down_proj, H, I) ||
        x_bf16.nbytes < (size_t)T * H * 2 || y_bf16.nbytes < (size_t)T * H * 2) return -2;
    @autoreleasepool {
        auto x = eng->ctx->wrap(x_bf16, true);
        auto y = eng->ctx->wrap(y_bf16, true);
        auto sc = eng->ctx->scratch_buf;
        LamqMtl4Pass pass;
        if (!x.buf || !y.buf || !sc || !pass.begin(eng->ctx)) return -3;
        eng->timestamp(pass, 0);
        int rc = eng->encode_mlp(pass, layer, T, x.buf, x.offset, y.buf, y.offset);
        if (rc) pass.discard();
        else {
            eng->timestamp(pass, 1);
            rc = pass.commit_and_wait();
        }
        glimmer_engine_invalidate_cache(eng);
        return rc;
    }
}

} // extern "C"
