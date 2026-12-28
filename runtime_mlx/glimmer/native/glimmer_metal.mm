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

struct GlimmerEmbedParams {
    uint32_t T;
    uint32_t H;
    uint32_t vocab_size;
    float    eps;
    uint32_t token_ids[16];
};

struct GlimmerPackQkvgParams {
    uint32_t T;
    uint32_t Q_dim;
    uint32_t KV_dim;
    uint32_t _pad;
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
    uint32_t _pad0;
    uint32_t _pad1;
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
};

struct GlimmerSwiGLUParams {
    uint32_t T;
    uint32_t I;
    uint32_t gu_stride;
    uint32_t _pad;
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
    uint32_t T;
    uint32_t M;
    uint32_t K;
    uint32_t flags;
    uint32_t group_size;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct GlimmerAffineVarParams {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    uint32_t bits;
    uint32_t group_size;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// ============================================================================
// Wrapped Weight Descriptors
// ============================================================================

struct GlimmerBoundLinear {
    int32_t    kind = GLIMMER_LIN_NONE;
    uint32_t   M = 0, K = 0, aux = 0, aux2 = 0;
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
    if (d.kind == GLIMMER_LIN_NONE) return b;
    b.w0 = ctx->wrap(d.w0, is_dynamic);
    b.w1 = ctx->wrap(d.w1, is_dynamic);
    b.w2 = ctx->wrap(d.w2, is_dynamic);
    b.w3 = ctx->wrap(d.w3, is_dynamic);
    b.w4 = ctx->wrap(d.w4, is_dynamic);
    b.w5 = ctx->wrap(d.w5, is_dynamic);
    b.w6 = ctx->wrap(d.w6, is_dynamic);
    return b;
}

struct GlimmerBoundLayer {
    int32_t            layer_idx = 0;
    int32_t            is_sliding = 0;
    int32_t            use_rope = 0;
    int32_t            swa_slot = -1;
    int32_t            norm_w_is_f32 = 0;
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

// Static scratch arena layout (bump-allocated inside ONE static MTLBuffer!)
struct GlimmerScratchLayout {
    static constexpr uint32_t kTMax = 16u;
    static constexpr uint32_t kMaxSplits = 16u;
    static constexpr uint32_t kArgmaxParts = 64u;

    size_t h_cur = 0;       // [TMax, H] bf16
    size_t h_norm = 0;      // [TMax, H] bf16
    size_t qkvg = 0;        // [TMax, 2*Q_dim + 2*KV_dim] bf16
    size_t q_tmp = 0;       // [TMax, Q_dim] bf16 (unfused path)
    size_t k_tmp = 0;       // [TMax, KV_dim] bf16
    size_t v_tmp = 0;       // [TMax, KV_dim] bf16
    size_t g_tmp = 0;       // [TMax, Q_dim] bf16
    size_t q_rot = 0;       // [n_heads, TMax, head_dim] bf16
    size_t blk_k = 0;       // [n_kv_heads, TMax, head_dim] bf16
    size_t blk_v = 0;       // [n_kv_heads, TMax, head_dim] bf16
    size_t o_part = 0;      // [kMaxSplits, n_heads, TMax, head_dim] f32
    size_t lse_part = 0;    // [kMaxSplits, n_heads, TMax] f32
    size_t attn_out = 0;    // [TMax, Q_dim] bf16
    size_t proj_out = 0;    // [TMax, H] bf16
    size_t mlp_gu = 0;      // [TMax, 2*I] bf16
    size_t mlp_mid = 0;     // [TMax, I] bf16
    size_t x_rot_f16 = 0;   // [TMax, H] fp16 (for Cert4p1/Cert5p1)
    size_t x_rot_f32 = 0;   // [TMax, max(H, I)] f32 (for STQ PAIR1 fwht128_pre)
    size_t arg_part_ids = 0;// [TMax, kArgmaxParts] u32
    size_t arg_part_vals = 0;// [TMax, kArgmaxParts] f32
    size_t total_bytes = 0;

    void build(uint32_t H, uint32_t I, uint32_t n_heads, uint32_t n_kv, uint32_t hd) {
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
        q_tmp = alloc((size_t)kTMax * Q_dim * 2u);
        k_tmp = alloc((size_t)kTMax * KV_dim * 2u);
        v_tmp = alloc((size_t)kTMax * KV_dim * 2u);
        g_tmp = alloc((size_t)kTMax * Q_dim * 2u);
        q_rot = alloc((size_t)n_heads * kTMax * hd * 2u);
        blk_k = alloc((size_t)n_kv * kTMax * hd * 2u);
        blk_v = alloc((size_t)n_kv * kTMax * hd * 2u);
        o_part = alloc((size_t)kMaxSplits * n_heads * kTMax * hd * 4u);
        lse_part = alloc((size_t)kMaxSplits * n_heads * kTMax * 4u);
        attn_out = alloc((size_t)kTMax * Q_dim * 2u);
        proj_out = alloc((size_t)kTMax * H * 2u);
        mlp_gu = alloc((size_t)kTMax * 2u * I * 2u);
        mlp_mid = alloc((size_t)kTMax * I * 2u);
        x_rot_f16 = alloc((size_t)kTMax * H * 2u);
        x_rot_f32 = alloc((size_t)kTMax * std::max<size_t>(H, I) * 4u);
        arg_part_ids = alloc((size_t)kTMax * kArgmaxParts * 4u);
        arg_part_vals = alloc((size_t)kTMax * kArgmaxParts * 4u);
        total_bytes = off;
    }
};

static inline uint32_t choose_sdpa_splits(uint32_t max_keys) {
    if (max_keys <= 256u) return 1u;
    if (max_keys <= 1024u) return 4u;
    if (max_keys <= 4096u) return 8u;
    return 16u;
}

} // namespace

// ============================================================================
// GlimmerNativeEngine Definition
// ============================================================================

struct GlimmerNativeEngine {
    LamqMetalContext *ctx = nullptr;
    bool model_bound = false;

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
    size_t io_cap = 0;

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

    // Cached PSOs — common linears
    id<MTLComputePipelineState> p_q8[8]{};
    id<MTLComputePipelineState> p_q8_sk[8]{};
    id<MTLComputePipelineState> p_q6[8]{};
    id<MTLComputePipelineState> p_q6_sk[8]{};
    id<MTLComputePipelineState> p_q6_lm[8]{};
    id<MTLComputePipelineState> p_q5[8]{};
    id<MTLComputePipelineState> p_q5_sk[8]{};
    id<MTLComputePipelineState> p_q5_lm[8]{};
    id<MTLComputePipelineState> p_q4[8]{};
    id<MTLComputePipelineState> p_q4_wk[8]{};
    id<MTLComputePipelineState> p_bf16[8]{};
    id<MTLComputePipelineState> p_bf16_lm[8]{};
    id<MTLComputePipelineState> p_fp16[8]{};
    id<MTLComputePipelineState> p_fp16_lm[8]{};
    id<MTLComputePipelineState> p_bf12[8]{};
    id<MTLComputePipelineState> p_nax_bf16 = nil, p_nax8_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q8 = nil, p_nax8_q8 = nil;
    id<MTLComputePipelineState> p_nax_q6 = nil, p_nax8_q6 = nil;
    id<MTLComputePipelineState> p_nax_q6_bn32 = nil, p_nax8_q6_bn32 = nil;
    id<MTLComputePipelineState> p_nax_q6_lm_bn32 = nil, p_nax8_q6_lm_bn32 = nil;
    id<MTLComputePipelineState> p_nax_q5 = nil, p_nax8_q5 = nil;
    id<MTLComputePipelineState> p_nax_q5_bn32 = nil, p_nax8_q5_bn32 = nil;
    id<MTLComputePipelineState> p_nax_q4 = nil, p_nax8_q4 = nil;
    id<MTLComputePipelineState> p_argmax_reduce = nil;

    // Cached PSOs — Glimmer kernels
    id<MTLComputePipelineState> p_embed_norm = nil;
    id<MTLComputePipelineState> p_scaleless_norm = nil;
    id<MTLComputePipelineState> p_centered_norm = nil;
    id<MTLComputePipelineState> p_centered_norm_res = nil;
    id<MTLComputePipelineState> p_final_norm = nil;
    id<MTLComputePipelineState> p_pack_qkvg = nil;
    id<MTLComputePipelineState> p_prep_qkvg[3]{}; // 0=bf16, 1=q8, 2=q4
    id<MTLComputePipelineState> p_swa_commit = nil;
    id<MTLComputePipelineState> p_swa_restore = nil;
    id<MTLComputePipelineState> p_sdpa[3][3]{};   // [hd_idx: 0=64, 1=128, 2=256][kv_idx: 0=bf16, 1=q8, 2=q4]
    id<MTLComputePipelineState> p_sdpa_merge = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_swiglu_split = nil;
    id<MTLComputePipelineState> p_softcap = nil;
    id<MTLComputePipelineState> p_topk_part = nil;
    id<MTLComputePipelineState> p_topk_merge = nil;
    id<MTLComputePipelineState> p_copy_tap = nil;
    id<MTLComputePipelineState> p_zp16[8]{};
    id<MTLComputePipelineState> p_zp16_lm[8]{};
    id<MTLComputePipelineState> p_q8_lm[8]{};
    id<MTLComputePipelineState> p_q4_lm[8]{};
    id<MTLComputePipelineState> p_bf12_lm[8]{};
    id<MTLComputePipelineState> p_affine_gvar = nil;
    id<MTLComputePipelineState> p_affine_gvar_lm = nil;
    id<MTLComputePipelineState> p_fwht128 = nil;
    id<MTLComputePipelineState> p_cert4p1_lm[8]{};
    id<MTLComputePipelineState> p_cert5p1_lm[8]{};

    uint32_t nax_min_T = 4u;

    bool init_psos() {
        auto get = [&](const char *name) -> id<MTLComputePipelineState> { return ctx->pso(name); };
        char buf[96];
        for (uint32_t t = 1u; t <= 8u; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_t%u_bf16", t);    p_q8[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_sk_t%u_bf16", t); p_q8_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_t%u_bf16", t);    p_q6[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_sk_t%u_bf16", t); p_q6_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_lm_t%u_f32", t);  p_q6_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_t%u_bf16", t);    p_q5[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_sk_t%u_bf16", t); p_q5_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_lm_t%u_f32", t);  p_q5_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_t%u_bf16", t);    p_q4[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_wk_t%u_bf16", t); p_q4_wk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_t%u_bf16", t);      p_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_lm_t%u_f32", t);    p_bf16_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_t%u_bf16", t);      p_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_lm_t%u_f32", t);    p_fp16_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf12_t%u_bf16", t);      p_bf12[t - 1] = get(buf);

            std::snprintf(buf, sizeof(buf), "glimmer_zp16_q4_g64_t%u_bf16", t);    p_zp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_zp16_q4_g64_lm_t%u_f32", t);  p_zp16_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_q8_g64_lm_t%u_f32", t);       p_q8_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_q4_g64_lm_t%u_f32", t);       p_q4_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_bf12_lm_t%u_f32", t);         p_bf12_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_cert4p1_full_t%u_f32", t);    p_cert4p1_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "glimmer_cert5p1_full_t%u_f32", t);    p_cert5p1_lm[t - 1] = get(buf);
        }

        if (ctx->supports_metal4) {
            p_nax_bf16 = get("lamq_nax_bf16_gemm");
            p_nax8_bf16 = get("lamq_nax8_bf16_gemm");
            p_nax_q8 = get("lamq_nax_q8_g64_gemm");
            p_nax8_q8 = get("lamq_nax8_q8_g64_gemm");
            p_nax_q6 = get("lamq_nax_q6_g64_gemm");
            p_nax8_q6 = get("lamq_nax8_q6_g64_gemm");
            p_nax_q6_bn32 = get("lamq_nax_q6_g64_bn32_gemm");
            p_nax8_q6_bn32 = get("lamq_nax8_q6_g64_bn32_gemm");
            p_nax_q6_lm_bn32 = get("lamq_nax_q6_g64_lm_bn32_f32");
            p_nax8_q6_lm_bn32 = get("lamq_nax8_q6_g64_lm_bn32_f32");
            p_nax_q5 = get("lamq_nax_q5_g64_gemm");
            p_nax8_q5 = get("lamq_nax8_q5_g64_gemm");
            p_nax_q5_bn32 = get("lamq_nax_q5_g64_bn32_gemm");
            p_nax8_q5_bn32 = get("lamq_nax8_q5_g64_bn32_gemm");
            p_nax_q4 = get("lamq_nax_q4_g64_gemm");
            p_nax8_q4 = get("lamq_nax8_q4_g64_gemm");
        }
        p_argmax_reduce = get("lamq_argmax_reduce_f32");

        p_embed_norm = get("glimmer_embed_gather_scaleless_rmsnorm_bf16");
        p_scaleless_norm = get("glimmer_scaleless_rmsnorm_bf16");
        p_centered_norm = get("glimmer_centered_rmsnorm_bf16");
        p_centered_norm_res = get("glimmer_centered_rmsnorm_res_add_bf16");
        p_final_norm = get("glimmer_rmsnorm_bf16");
        p_pack_qkvg = get("glimmer_pack_qkvg_bf16");
        p_prep_qkvg[0] = get("glimmer_prep_qkvg_bf16");
        p_prep_qkvg[1] = get("glimmer_prep_qkvg_q8");
        p_prep_qkvg[2] = get("glimmer_prep_qkvg_q4");
        p_swa_commit = get("glimmer_swa_commit_ring_bf16");
        p_swa_restore = get("glimmer_swa_restore_ring_bf16");
        p_sdpa[0][0] = get("glimmer_sdpa_splitk_gate_hd64_bf16");
        p_sdpa[0][1] = get("glimmer_sdpa_splitk_gate_hd64_q8");
        p_sdpa[0][2] = get("glimmer_sdpa_splitk_gate_hd64_q4");
        p_sdpa[1][0] = get("glimmer_sdpa_splitk_gate_bf16");
        p_sdpa[1][1] = get("glimmer_sdpa_splitk_gate_q8");
        p_sdpa[1][2] = get("glimmer_sdpa_splitk_gate_q4");
        p_sdpa[2][0] = get("glimmer_sdpa_splitk_gate_hd256_bf16");
        p_sdpa[2][1] = get("glimmer_sdpa_splitk_gate_hd256_q8");
        p_sdpa[2][2] = get("glimmer_sdpa_splitk_gate_hd256_q4");
        p_sdpa_merge = get("glimmer_sdpa_merge_gate_bf16");
        p_swiglu = get("glimmer_swiglu_bf16");
        p_swiglu_split = get("glimmer_swiglu_split_bf16");
        p_softcap = get("glimmer_logit_softcap_f32");
        p_topk_part = get("glimmer_logit_topk_part_f32");
        p_topk_merge = get("glimmer_logit_topk_merge_f32");
        p_copy_tap = get("glimmer_copy_tap_bf16");
        p_affine_gvar = get("glimmer_affine_gvar_bf16");
        p_affine_gvar_lm = get("glimmer_affine_gvar_lm_f32");
        p_fwht128 = get("glimmer_fwht128_signs_f16");

        return p_scaleless_norm && p_centered_norm && p_centered_norm_res &&
               p_final_norm && p_prep_qkvg[0] && p_sdpa[1][0] && p_sdpa_merge &&
               p_swiglu && p_softcap && p_bf16[0] && p_q4[0] && p_zp16[0];
    }

    bool ensure_io_buf(uint32_t min_tap_slots) {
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

        if (io_buf != nil && io_cap >= total && io_tapped_slots_cap >= need_taps) {
            return true;
        }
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
        io_cap = total;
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

    int encode_linear_bf16(
        LamqMtl4Pass &pass,
        const GlimmerBoundLinear &lin,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        if (lin.kind == GLIMMER_LIN_NONE || lin.M == 0u || lin.K == 0u) return -10;
        const uint32_t gs = (lin.aux == 0u) ? 64u : lin.aux;

        // Hook for MIT STQ PAIR1 when `lamq_stq_kernels.metal` is compiled via `glimmer_engine_compile_extra`
        if (lin.kind == GLIMMER_LIN_STQ) {
            const uint32_t bits = (lin.aux == 3u) ? 3u : 4u;
            const char *gemv_name = (bits == 3u) ? "lamq_stq_gemv_3bit_bf16" : "lamq_stq_gemv_4bit_bf16";
            id<MTLComputePipelineState> st_pre = ctx->pso("lamq_stq_fwht128_pre_bf16_to_f32");
            id<MTLComputePipelineState> st_gemv = ctx->pso(gemv_name);
            if (!st_pre || !st_gemv) return -40; // lamq_stq_kernels.metal not yet loaded
            const uint32_t op_dim = (lin.aux2 >> 16u) ? (lin.aux2 >> 16u) : (((lin.M + 127u) / 128u) * 4u);
            const uint32_t it_dim = (lin.aux2 & 0xFFFFu) ? (lin.aux2 & 0xFFFFu) : (((lin.K + 127u) / 128u) * 8u);
            struct LamqStqCfg { uint32_t T, din, dout, IT, OP, p0, p1, p2; };
            LamqStqCfg cfg{T, lin.K, lin.M, it_dim, op_dim, 0u, 0u, 0u};
            id<MTLBuffer> sc_buf = ctx->scratch_buf;
            if (!sc_buf) return -41;
            // Grid: (K_pad / 128, T, 1) = (IT / 8, T, 1), TG: (32, 1, 1)
            pass.set_pso(st_pre);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, lin.w2.buf ? lin.w2 : LamqBufRef{sc_buf, 0, 0});
            pass.set_buf(2, sc_buf, scr.x_rot_f32);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(std::max<uint32_t>(it_dim / 8u, 1u), T, 1), MTLSizeMake(32, 1, 1));
            pass.barrier();

            // Grid: (OP / 4, T, 1), TG: (512, 1, 1) (S=4)
            pass.set_pso(st_gemv);
            pass.set_buf(0, sc_buf, scr.x_rot_f32);
            pass.set_buf(1, lin.w0);
            pass.set_buf(2, lin.w3.buf ? lin.w3 : LamqBufRef{sc_buf, 0, 0});
            pass.set_buf(3, y_buf, y_off);
            pass.set_bytes(4, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(std::max<uint32_t>(op_dim / 4u, 1u), T, 1), MTLSizeMake(512, 1, 1));
            return 0;
        }

        // Non-64 group size affine fallback (group_size 32 or 128)
        if ((lin.kind == GLIMMER_LIN_Q8 || lin.kind == GLIMMER_LIN_Q6 ||
             lin.kind == GLIMMER_LIN_Q5 || lin.kind == GLIMMER_LIN_Q4) && gs != 64u) {
            const uint32_t bits = (lin.kind == GLIMMER_LIN_Q8) ? 8u
                                : (lin.kind == GLIMMER_LIN_Q6) ? 6u
                                : (lin.kind == GLIMMER_LIN_Q5) ? 5u : 4u;
            GlimmerAffineVarParams vp{T, lin.M, lin.K, bits, gs, 0u, 0u, 0u};
            pass.set_pso(p_affine_gvar);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, lin.w0);
            pass.set_buf(2, lin.w1);
            pass.set_buf(3, lin.w2);
            pass.set_buf(4, y_buf, y_off);
            pass.set_bytes(5, &vp, sizeof(vp));
            pass.dispatch_tgs(MTLSizeMake((lin.M + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            return 0;
        }

        // Metal 4 NAX GEMM fast path for T >= nax_min_T (handles T=4..16 in ONE shot!)
        if (ctx->supports_metal4 && T >= nax_min_T && lin.M >= 1024u && lin.K >= 512u && (lin.K & 63u) == 0u) {
            const bool use8 = (T <= 8u);
            const NSUInteger ty = use8 ? 1u : ((T + 15u) / 16u);
            GlimmerDims4 dims{T, lin.M, lin.K, lin.aux};
            if (lin.kind == GLIMMER_LIN_Q5) {
                id<MTLComputePipelineState> st = use8 ? (p_nax8_q5_bn32 ? p_nax8_q5_bn32 : p_nax8_q5)
                                                      : (p_nax_q5_bn32 ? p_nax_q5_bn32 : p_nax_q5);
                if (st) {
                    const bool bn32 = (st == p_nax8_q5_bn32 || st == p_nax_q5_bn32);
                    pass.set_pso(st);
                    pass.set_buf(0, x_buf, x_off);
                    pass.set_buf(1, lin.w0);
                    pass.set_buf(2, lin.w1);
                    pass.set_buf(3, lin.w2);
                    pass.set_buf(4, y_buf, y_off);
                    pass.set_bytes(5, &dims, sizeof(dims));
                    pass.dispatch_tgs(MTLSizeMake(bn32 ? ((lin.M + 31u) / 32u) : ((lin.M + 63u) / 64u), ty, 1), MTLSizeMake(128, 1, 1));
                    return 0;
                }
            } else if (lin.kind == GLIMMER_LIN_Q6) {
                id<MTLComputePipelineState> st = use8 ? ((p_nax8_q6_bn32 && lin.M >= 4096u) ? p_nax8_q6_bn32 : p_nax8_q6)
                                                      : (p_nax_q6_bn32 ? p_nax_q6_bn32 : p_nax_q6);
                if (st) {
                    const bool bn32 = (st == p_nax8_q6_bn32 || st == p_nax_q6_bn32);
                    pass.set_pso(st);
                    pass.set_buf(0, x_buf, x_off);
                    pass.set_buf(1, lin.w0);
                    pass.set_buf(2, lin.w1);
                    pass.set_buf(3, lin.w2);
                    pass.set_buf(4, y_buf, y_off);
                    pass.set_bytes(5, &dims, sizeof(dims));
                    pass.dispatch_tgs(MTLSizeMake(bn32 ? ((lin.M + 31u) / 32u) : ((lin.M + 63u) / 64u), ty, 1), MTLSizeMake(128, 1, 1));
                    return 0;
                }
            } else if (lin.kind == GLIMMER_LIN_Q8) {
                id<MTLComputePipelineState> st = use8 ? p_nax8_q8 : p_nax_q8;
                if (st) {
                    pass.set_pso(st);
                    pass.set_buf(0, x_buf, x_off);
                    pass.set_buf(1, lin.w0);
                    pass.set_buf(2, lin.w1);
                    pass.set_buf(3, lin.w2);
                    pass.set_buf(4, y_buf, y_off);
                    pass.set_bytes(5, &dims, sizeof(dims));
                    pass.dispatch_tgs(MTLSizeMake((lin.M + 63u) / 64u, ty, 1), MTLSizeMake(128, 1, 1));
                    return 0;
                }
            } else if (lin.kind == GLIMMER_LIN_Q4) {
                id<MTLComputePipelineState> st = use8 ? p_nax8_q4 : p_nax_q4;
                if (st) {
                    pass.set_pso(st);
                    pass.set_buf(0, x_buf, x_off);
                    pass.set_buf(1, lin.w0);
                    pass.set_buf(2, lin.w1);
                    pass.set_buf(3, lin.w2);
                    pass.set_buf(4, y_buf, y_off);
                    pass.set_bytes(5, &dims, sizeof(dims));
                    pass.dispatch_tgs(MTLSizeMake((lin.M + 63u) / 64u, ty, 1), MTLSizeMake(128, 1, 1));
                    return 0;
                }
            } else if (lin.kind == GLIMMER_LIN_BF16 && lin.K >= 1024u) {
                id<MTLComputePipelineState> st = use8 ? p_nax8_bf16 : p_nax_bf16;
                if (st) {
                    pass.set_pso(st);
                    pass.set_buf(0, x_buf, x_off);
                    pass.set_buf(1, lin.w0);
                    pass.set_buf(2, y_buf, y_off);
                    pass.set_bytes(3, &dims, sizeof(dims));
                    pass.dispatch_tgs(MTLSizeMake((lin.M + 255u) / 256u, ty, 1), MTLSizeMake(128, 1, 1));
                    return 0;
                }
            }
        }

        // Standard T=1..8 chunked loop (handles T=1..16 cleanly!)
        const NSUInteger ntg8 = (lin.M + 7u) / 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            const uint32_t ti = tc - 1u;
            const NSUInteger xo = x_off + (NSUInteger)t0 * lin.K * 2u;
            const NSUInteger yo = y_off + (NSUInteger)t0 * lin.M * 2u;
            GlimmerDims4 dc{tc, lin.M, lin.K, lin.aux};

            if (lin.kind == GLIMMER_LIN_Q8 || lin.kind == GLIMMER_LIN_Q6 ||
                lin.kind == GLIMMER_LIN_Q5 || lin.kind == GLIMMER_LIN_Q4) {
                const bool wk8 = (lin.kind == GLIMMER_LIN_Q8 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 1024u && p_q8_sk[ti]);
                const bool wk6 = (lin.kind == GLIMMER_LIN_Q6 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 2048u && p_q6_sk[ti]);
                const bool wk5 = (lin.kind == GLIMMER_LIN_Q5 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 2048u && p_q5_sk[ti]);
                const bool wk4 = (lin.kind == GLIMMER_LIN_Q4 && lin.K >= 1024u && (lin.K & 511u) == 0u && p_q4_wk[ti]);
                id<MTLComputePipelineState> st = wk8 ? p_q8_sk[ti]
                                               : wk6 ? p_q6_sk[ti]
                                               : wk5 ? p_q5_sk[ti]
                                               : wk4 ? p_q4_wk[ti]
                                               : (lin.kind == GLIMMER_LIN_Q8) ? p_q8[ti]
                                               : (lin.kind == GLIMMER_LIN_Q6) ? p_q6[ti]
                                               : (lin.kind == GLIMMER_LIN_Q5) ? p_q5[ti] : p_q4[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                const NSUInteger gx = (wk8 || wk6 || wk5) ? ((lin.M + 3u) / 4u) : ntg8;
                pass.dispatch_tgs(MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_ZP16) {
                pass.set_pso(p_zp16[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_BF12) {
                pass.set_pso(p_bf12[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, lin.w3);
                pass.set_buf(5, y_buf, yo);
                pass.set_bytes(6, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_BF16 || lin.kind == GLIMMER_LIN_FP16) {
                id<MTLComputePipelineState> st = (lin.kind == GLIMMER_LIN_BF16) ? p_bf16[ti] : p_fp16[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, yo);
                pass.set_bytes(3, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                return -11;
            }
        }
        return 0;
    }

    int encode_linear_f32(
        LamqMtl4Pass &pass,
        const GlimmerBoundLinear &lin,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off,
        id<MTLBuffer> scratch_buf
    ) const {
        if (lin.kind == GLIMMER_LIN_NONE || lin.M == 0u || lin.K == 0u) return -12;
        const uint32_t gs = (lin.aux == 0u) ? 64u : lin.aux;

        // Non-64 group size affine fallback
        if ((lin.kind == GLIMMER_LIN_Q8 || lin.kind == GLIMMER_LIN_Q6 ||
             lin.kind == GLIMMER_LIN_Q5 || lin.kind == GLIMMER_LIN_Q4) && gs != 64u) {
            const uint32_t bits = (lin.kind == GLIMMER_LIN_Q8) ? 8u
                                : (lin.kind == GLIMMER_LIN_Q6) ? 6u
                                : (lin.kind == GLIMMER_LIN_Q5) ? 5u : 4u;
            GlimmerAffineVarParams vp{T, lin.M, lin.K, bits, gs, 0u, 0u, 0u};
            pass.set_pso(p_affine_gvar_lm);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, lin.w0);
            pass.set_buf(2, lin.w1);
            pass.set_buf(3, lin.w2);
            pass.set_buf(4, y_buf, y_off);
            pass.set_bytes(5, &vp, sizeof(vp));
            pass.dispatch_tgs(MTLSizeMake((lin.M + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            return 0;
        }

        // Metal 4 NAX LM Q6 BN=32 fast path
        if (ctx->supports_metal4 && lin.kind == GLIMMER_LIN_Q6 && T >= nax_min_T &&
            lin.M >= 1024u && lin.K >= 512u && (lin.K & 63u) == 0u) {
            id<MTLComputePipelineState> st = (T <= 8u) ? p_nax8_q6_lm_bn32 : p_nax_q6_lm_bn32;
            if (st) {
                GlimmerDims4 dims{T, lin.M, lin.K, 0u};
                pass.set_pso(st);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                pass.dispatch_tgs(MTLSizeMake((lin.M + 31u) / 32u, (T <= 8u) ? 1u : ((T + 15u) / 16u), 1), MTLSizeMake(128, 1, 1));
                return 0;
            }
        }

        // Cert4p1 / Cert5p1 progressive LM head
        if (lin.kind == GLIMMER_LIN_CERT4P1 || lin.kind == GLIMMER_LIN_CERT5P1) {
            const bool affine_mode = (lin.aux2 & 1u) != 0u;
            const bool use_fwht = (lin.aux2 & 2u) != 0u;
            const bool has_signs = (lin.w6.buf != nil);
            id<MTLBuffer> cur_x_buf = x_buf;
            NSUInteger cur_x_off = x_off;
            uint32_t cert_flags = affine_mode ? 1u : 0u;

            if (!affine_mode && (use_fwht || has_signs) && (lin.K & 127u) == 0u && scratch_buf != nil) {
                GlimmerDims4 fd{T, lin.M, lin.K, (has_signs ? 1u : 0u) | (use_fwht ? 2u : 0u)};
                pass.set_pso(p_fwht128);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, has_signs ? lin.w6 : LamqBufRef{scratch_buf, 0, 0});
                pass.set_buf(2, scratch_buf, scr.x_rot_f16);
                pass.set_bytes(3, &fd, sizeof(fd));
                pass.dispatch_tgs(MTLSizeMake(lin.K / 128u, T, 1), MTLSizeMake(32, 1, 1));
                pass.barrier();
                cur_x_buf = scratch_buf;
                cur_x_off = scr.x_rot_f16;
                cert_flags |= 2u; // x_is_f16
            }

            const NSUInteger ntg4 = (lin.M + 3u) / 4u;
            for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                const uint32_t ti = tc - 1u;
                const NSUInteger xo = cur_x_off + (NSUInteger)t0 * lin.K * 2u;
                const NSUInteger yo = y_off + (NSUInteger)t0 * lin.M * 4u;
                GlimmerCertParams cp{tc, lin.M, lin.K, cert_flags, gs, 0u, 0u, 0u};
                id<MTLComputePipelineState> st = (lin.kind == GLIMMER_LIN_CERT5P1) ? p_cert5p1_lm[ti] : p_cert4p1_lm[ti];
                pass.set_pso(st);
                pass.set_buf(0, cur_x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, lin.w3.buf ? lin.w3 : LamqBufRef{cur_x_buf, 0, 0});
                pass.set_buf(5, lin.w4.buf ? lin.w4 : LamqBufRef{cur_x_buf, 0, 0});
                pass.set_buf(6, y_buf, yo);
                pass.set_bytes(7, &cp, sizeof(cp));
                pass.dispatch_tgs(MTLSizeMake(ntg4, 1, 1), MTLSizeMake(128, 1, 1));
            }
            return 0;
        }

        const NSUInteger ntg8 = (lin.M + 7u) / 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            const uint32_t ti = tc - 1u;
            const NSUInteger xo = x_off + (NSUInteger)t0 * lin.K * 2u;
            const NSUInteger yo = y_off + (NSUInteger)t0 * lin.M * 4u;
            GlimmerDims4 dc{tc, lin.M, lin.K, lin.aux};

            if (lin.kind == GLIMMER_LIN_BF16 || lin.kind == GLIMMER_LIN_FP16) {
                id<MTLComputePipelineState> st = (lin.kind == GLIMMER_LIN_BF16) ? p_bf16_lm[ti] : p_fp16_lm[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, yo);
                pass.set_bytes(3, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_Q6 || lin.kind == GLIMMER_LIN_Q5 ||
                       lin.kind == GLIMMER_LIN_Q8 || lin.kind == GLIMMER_LIN_Q4) {
                id<MTLComputePipelineState> st = (lin.kind == GLIMMER_LIN_Q6) ? p_q6_lm[ti]
                                               : (lin.kind == GLIMMER_LIN_Q5) ? p_q5_lm[ti]
                                               : (lin.kind == GLIMMER_LIN_Q8) ? p_q8_lm[ti] : p_q4_lm[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_ZP16) {
                pass.set_pso(p_zp16_lm[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == GLIMMER_LIN_BF12) {
                pass.set_pso(p_bf12_lm[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, lin.w3);
                pass.set_buf(5, y_buf, yo);
                pass.set_bytes(6, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg8, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                return -13;
            }
        }
        return 0;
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
        if (common_metal_src && common_metal_src[0]) {
            if (ctx->compile_source("common", common_metal_src, err) != 0) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "common compile: %s", err.c_str());
                lamq_metal_destroy(ctx);
                return nullptr;
            }
        }
        if (glimmer_metal_src && glimmer_metal_src[0]) {
            if (ctx->compile_source("glimmer", glimmer_metal_src, err) != 0) {
                if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "glimmer compile: %s", err.c_str());
                lamq_metal_destroy(ctx);
                return nullptr;
            }
        }
        ctx->save_archive();

        auto *eng = new GlimmerNativeEngine();
        eng->ctx = ctx;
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
        int rc = eng->ctx->compile_source(tag, metal_src, err);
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

int glimmer_engine_has_kernel(const GlimmerNativeEngine *eng, const char *fn_name) {
    if (!eng || !eng->ctx || !fn_name) return 0;
    return eng->ctx->pso(fn_name) != nil ? 1 : 0;
}

double glimmer_engine_last_gpu_ms(const GlimmerNativeEngine *eng) {
    return (eng && eng->ctx) ? eng->ctx->last_gpu_ms : 0.0;
}

void glimmer_engine_invalidate_cache(GlimmerNativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->ctx->clear_dynamic_maps();
        eng->has_valid_rb = false;
    }
}

void glimmer_engine_suspend_residency(GlimmerNativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool { eng->ctx->suspend_residency(); }
}

int glimmer_engine_bind_model(GlimmerNativeEngine *eng, const GlimmerModelDesc *desc) {
    if (!eng || !eng->ctx || !desc || !desc->layers || desc->num_hidden_layers == 0u) return -1;
    if (GlimmerNativeEngine::hd_to_idx(desc->head_dim) < 0) return -2;
    if (desc->num_attention_heads == 0u || desc->num_key_value_heads == 0u ||
        (desc->num_attention_heads % desc->num_key_value_heads) != 0u) return -3;

    @autoreleasepool {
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
        eng->embed_table = desc->has_gpu_embed ? eng->ctx->wrap(desc->embed_table, false) : LamqBufRef{nil, 0, 0};
        eng->final_norm_w = eng->ctx->wrap(desc->final_norm_w, false);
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
            bl.norm_w_is_f32 = ld.norm_w_is_f32;
            bl.rope_theta = ld.rope_theta;

            bl.input_ln_w = eng->ctx->wrap(ld.input_ln_w, false);
            bl.post_attn_ln_w = eng->ctx->wrap(ld.post_attn_ln_w, false);
            bl.pre_ffn_ln_w = eng->ctx->wrap(ld.pre_ffn_ln_w, false);
            bl.post_ffn_ln_w = eng->ctx->wrap(ld.post_ffn_ln_w, false);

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
        eng->scr.build(eng->hidden_size, eng->intermediate_size, eng->num_heads, eng->num_kv_heads, eng->head_dim);
        if (!eng->ctx->ensure_scratch(eng->scr.total_bytes)) return -5;
        if (!eng->ensure_io_buf(8u)) return -6;

        eng->c_kc.resize(eng->num_layers);
        eng->c_ks.resize(eng->num_layers);
        eng->c_kb.resize(eng->num_layers);
        eng->c_vc.resize(eng->num_layers);
        eng->c_vs.resize(eng->num_layers);
        eng->c_vb.resize(eng->num_layers);
        eng->has_valid_rb = false;
        eng->model_bound = true;
        return 0;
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

        id<MTLBuffer> sc = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sc) return -6;

        // Wrap dynamic KV cache views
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
                eng->c_ks[li] = {sc, 0, 0};
                eng->c_kb[li] = {sc, 0, 0};
                eng->c_vs[li] = {sc, 0, 0};
                eng->c_vb[li] = {sc, 0, 0};
            }
        }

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
            if (!b_tapped.buf) return -12;
        }

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -13;

        const uint32_t H = eng->hidden_size;
        const uint32_t I = eng->intermediate_size;
        const uint32_t Q_dim = eng->num_heads * eng->head_dim;
        const uint32_t KV_dim = eng->num_kv_heads * eng->head_dim;
        const uint32_t qkvg_stride = 2u * Q_dim + 2u * KV_dim;
        const uint32_t gqa = eng->num_heads / eng->num_kv_heads;
        const uint32_t n_q_groups = (gqa + 15u) / 16u;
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

        // 1. Decoder Layers 0 .. num_layers - 1
        for (uint32_t li = 0u; li < eng->num_layers; ++li) {
            const auto &L = eng->layers[li];

            // Capture LayerInputs BEFORE input_layernorm for DFlash-2!
            if (li < 64u && tap_slots[li] != 0xFFFFFFFFu) {
                GlimmerTapCopyParams tp{T, H, n_taps, tap_slots[li], args->tap_layout, 0u, 0u, 0u};
                pass.set_pso(eng->p_copy_tap);
                pass.set_buf(0, sc, eng->scr.h_cur);
                pass.set_buf(1, b_tapped);
                pass.set_bytes(2, &tp, sizeof(tp));
                pass.dispatch_tgs(MTLSizeMake((H + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
            }

            // 1a. input_layernorm (CenteredRMSNorm, eps = rms_norm_eps)
            {
                GlimmerNormParams np{T, H, eng->rms_norm_eps, 1.0f, (uint32_t)L.norm_w_is_f32, 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm);
                pass.set_buf(0, sc, eng->scr.h_cur);
                pass.set_buf(1, L.input_ln_w);
                pass.set_buf(2, sc, eng->scr.h_norm);
                pass.set_bytes(3, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1b. QKVG projection (fused or split) -> scr.qkvg
            if (L.qkvg_proj.kind != GLIMMER_LIN_NONE) {
                int rc = eng->encode_linear_bf16(pass, L.qkvg_proj, T, sc, eng->scr.h_norm, sc, eng->scr.qkvg);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();
            } else {
                int rc = eng->encode_linear_bf16(pass, L.q_proj, T, sc, eng->scr.h_norm, sc, eng->scr.q_tmp);
                if (rc == 0) rc = eng->encode_linear_bf16(pass, L.k_proj, T, sc, eng->scr.h_norm, sc, eng->scr.k_tmp);
                if (rc == 0) rc = eng->encode_linear_bf16(pass, L.v_proj, T, sc, eng->scr.h_norm, sc, eng->scr.v_tmp);
                if (rc == 0) rc = eng->encode_linear_bf16(pass, L.gate_proj, T, sc, eng->scr.h_norm, sc, eng->scr.g_tmp);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();

                GlimmerPackQkvgParams pp{T, Q_dim, KV_dim, 0u};
                pass.set_pso(eng->p_pack_qkvg);
                pass.set_buf(0, sc, eng->scr.q_tmp);
                pass.set_buf(1, sc, eng->scr.k_tmp);
                pass.set_buf(2, sc, eng->scr.v_tmp);
                pass.set_buf(3, sc, eng->scr.g_tmp);
                pass.set_buf(4, sc, eng->scr.qkvg);
                pass.set_bytes(5, &pp, sizeof(pp));
                pass.dispatch_tgs(MTLSizeMake((qkvg_stride + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1c. Prep QKVG: scaleless QK-norm + qk_scale_factor + conditional RoPE + KV store
            const bool is_sliding = (L.is_sliding != 0);
            const bool stage_swa = (is_sliding && T > 1u);
            const int kv_idx = is_sliding ? 0 : gkv_idx;
            {
                const uint32_t flags = (is_sliding ? 1u : 0u)
                                     | (L.use_rope ? 2u : 0u)
                                     | (stage_swa ? 4u : 0u);
                // Gate is read directly from scr.qkvg in SDPA -> write_gate=0 saves DRAM!
                GlimmerPrepQkvgParams qp{
                    T, eng->num_heads, eng->num_kv_heads, eng->head_dim,
                    args->start_pos, cache->swa_window, cache->global_cap,
                    flags, eng->rms_norm_eps, eng->qk_scale_factor, 0u, 0u
                };
                pass.set_pso(eng->p_prep_qkvg[kv_idx]);
                pass.set_buf(0, sc, eng->scr.qkvg);
                pass.set_buf(1, eng->inv_freq_buf, (NSUInteger)li * eng->inv_freq_stride);
                pass.set_buf(2, sc, eng->scr.q_rot);
                pass.set_buf(3, sc, eng->scr.g_tmp);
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
                const uint32_t max_keys = is_sliding
                    ? std::min<uint32_t>(args->start_pos + T, cache->swa_window)
                    : (args->start_pos + T);
                const uint32_t n_splits = choose_sdpa_splits(max_keys);
                const uint32_t flags = (is_sliding ? 1u : 0u) | (stage_swa ? 2u : 0u);
                GlimmerSdpaParams sp{
                    T, eng->num_heads, eng->num_kv_heads, eng->head_dim,
                    args->start_pos, cache->swa_window, cache->global_cap,
                    n_splits, flags, qkvg_stride, Q_dim + 2u * KV_dim, scale_log2
                };
                pass.set_pso(eng->p_sdpa[hd_idx][kv_idx]);
                pass.set_buf(0, sc, eng->scr.q_rot);
                pass.set_buf(1, eng->c_kc[li]);
                pass.set_buf(2, eng->c_ks[li]);
                pass.set_buf(3, eng->c_kb[li]);
                pass.set_buf(4, eng->c_vc[li]);
                pass.set_buf(5, eng->c_vs[li]);
                pass.set_buf(6, eng->c_vb[li]);
                pass.set_buf(7, sc, eng->scr.blk_k);
                pass.set_buf(8, sc, eng->scr.blk_v);
                pass.set_buf(9, sc, eng->scr.qkvg);
                pass.set_buf(10, sc, eng->scr.o_part);
                pass.set_buf(11, sc, eng->scr.lse_part);
                pass.set_buf(12, sc, eng->scr.attn_out);
                pass.set_bytes(13, &sp, sizeof(sp));
                pass.dispatch_tgs(MTLSizeMake(n_q_groups, (NSUInteger)T * eng->num_kv_heads, n_splits),
                                  MTLSizeMake(256, 1, 1));
                pass.barrier();

                if (n_splits > 1u) {
                    pass.set_pso(eng->p_sdpa_merge);
                    pass.set_buf(0, sc, eng->scr.o_part);
                    pass.set_buf(1, sc, eng->scr.lse_part);
                    pass.set_buf(2, sc, eng->scr.qkvg);
                    pass.set_buf(3, sc, eng->scr.attn_out);
                    pass.set_bytes(4, &sp, sizeof(sp));
                    pass.dispatch_tgs(MTLSizeMake((NSUInteger)T * eng->num_heads, 1, 1),
                                      MTLSizeMake(eng->head_dim, 1, 1));
                    pass.barrier();
                }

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

            // 1f. post_attention_layernorm (CenteredRMSNorm, eps=post_norm_eps) + residual add -> scr.h_cur
            {
                GlimmerNormParams np{T, H, eng->post_norm_eps, 1.0f, (uint32_t)L.norm_w_is_f32, 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm_res);
                pass.set_buf(0, sc, eng->scr.proj_out);
                pass.set_buf(1, sc, eng->scr.h_cur);
                pass.set_buf(2, L.post_attn_ln_w);
                pass.set_buf(3, sc, eng->scr.h_cur);
                pass.set_bytes(4, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1g. pre_feedforward_layernorm (CenteredRMSNorm, eps=rms_norm_eps) -> scr.h_norm
            {
                GlimmerNormParams np{T, H, eng->rms_norm_eps, 1.0f, (uint32_t)L.norm_w_is_f32, 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm);
                pass.set_buf(0, sc, eng->scr.h_cur);
                pass.set_buf(1, L.pre_ffn_ln_w);
                pass.set_buf(2, sc, eng->scr.h_norm);
                pass.set_bytes(3, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1h. MLP Gate+Up + Fused SwiGLU -> scr.mlp_mid
            if (L.gate_up_proj.kind != GLIMMER_LIN_NONE) {
                int rc = eng->encode_linear_bf16(pass, L.gate_up_proj, T, sc, eng->scr.h_norm, sc, eng->scr.mlp_gu);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();

                GlimmerSwiGLUParams gp{T, I, 2u * I, 0u};
                pass.set_pso(eng->p_swiglu);
                pass.set_buf(0, sc, eng->scr.mlp_gu);
                pass.set_buf(1, sc, eng->scr.mlp_mid);
                pass.set_bytes(2, &gp, sizeof(gp));
                pass.dispatch_tgs(MTLSizeMake((I + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            } else {
                const NSUInteger up_off = eng->scr.mlp_gu + (NSUInteger)T * I * 2u;
                int rc = eng->encode_linear_bf16(pass, L.mlp_gate_proj, T, sc, eng->scr.h_norm, sc, eng->scr.mlp_gu);
                if (rc == 0) rc = eng->encode_linear_bf16(pass, L.mlp_up_proj, T, sc, eng->scr.h_norm, sc, up_off);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();

                GlimmerSwiGLUParams gp{T, I, I, 0u};
                pass.set_pso(eng->p_swiglu_split);
                pass.set_buf(0, sc, eng->scr.mlp_gu);
                pass.set_buf(1, sc, up_off);
                pass.set_buf(2, sc, eng->scr.mlp_mid);
                pass.set_bytes(3, &gp, sizeof(gp));
                pass.dispatch_tgs(MTLSizeMake((I + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 1i. MLP down_proj -> scr.proj_out
            {
                int rc = eng->encode_linear_bf16(pass, L.down_proj, T, sc, eng->scr.mlp_mid, sc, eng->scr.proj_out);
                if (rc != 0) { pass.discard(); return rc; }
                pass.barrier();
            }

            // 1j. post_feedforward_layernorm (CenteredRMSNorm, eps=post_norm_eps) + residual add -> scr.h_cur
            {
                GlimmerNormParams np{T, H, eng->post_norm_eps, 1.0f, (uint32_t)L.norm_w_is_f32, 0u, 0u, 0u};
                pass.set_pso(eng->p_centered_norm_res);
                pass.set_buf(0, sc, eng->scr.proj_out);
                pass.set_buf(1, sc, eng->scr.h_cur);
                pass.set_buf(2, L.post_ffn_ln_w);
                pass.set_buf(3, sc, eng->scr.h_cur);
                pass.set_bytes(4, &np, sizeof(np));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }
        }

        // 2. Final Standard (non-centered) RMSNorm + LM Head + Softcap + Optional Argmax
        uint32_t n_lg_rows = 0u;
        if (args->logits_mode != 0u) {
            const uint32_t t_start = (args->logits_mode == 1u) ? (T - 1u) : 0u;
            n_lg_rows = (args->logits_mode == 1u) ? 1u : T;
            const NSUInteger h_in_off = eng->scr.h_cur + (NSUInteger)t_start * H * 2u;

            GlimmerNormParams np{n_lg_rows, H, eng->rms_norm_eps, 1.0f, (uint32_t)eng->final_norm_w_is_f32, 0u, 0u, 0u};
            pass.set_pso(eng->p_final_norm);
            pass.set_buf(0, sc, h_in_off);
            pass.set_buf(1, eng->final_norm_w);
            pass.set_buf(2, sc, eng->scr.h_norm);
            pass.set_bytes(3, &np, sizeof(np));
            pass.dispatch_tgs(MTLSizeMake(n_lg_rows, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();

            int rc = eng->encode_linear_f32(pass, eng->lm_head, n_lg_rows, sc, eng->scr.h_norm,
                                            b_logits.buf, b_logits.offset, sc);
            if (rc != 0) { pass.discard(); return rc; }
            pass.barrier();

            // Exact `tanh(x * output_multiplier / softcap) * softcap` (+ optional argmax chunk reduction)
            const uint32_t n_parts = GlimmerScratchLayout::kArgmaxParts;
            const uint32_t do_arg = (args->compute_argmax != 0u) ? 1u : 0u;
            GlimmerSoftcapParams scp{
                n_lg_rows, eng->vocab_size, eng->output_multiplier, eng->final_logit_softcapping,
                n_parts, do_arg, 0u, 0u
            };
            pass.set_pso(eng->p_softcap);
            pass.set_buf(0, b_logits);
            pass.set_buf(1, b_logits);
            pass.set_buf(2, sc, eng->scr.arg_part_ids);
            pass.set_buf(3, sc, eng->scr.arg_part_vals);
            pass.set_bytes(4, &scp, sizeof(scp));
            pass.dispatch_tgs(MTLSizeMake(n_parts, n_lg_rows, 1), MTLSizeMake(256, 1, 1));

            if (do_arg && eng->p_argmax_reduce) {
                pass.barrier();
                GlimmerDims4 ad{n_lg_rows, eng->vocab_size, n_parts, 0u};
                pass.set_pso(eng->p_argmax_reduce);
                pass.set_buf(0, sc, eng->scr.arg_part_ids);
                pass.set_buf(1, sc, eng->scr.arg_part_vals);
                pass.set_buf(2, eng->io_buf, eng->io_argmax_ids_off);
                pass.set_buf(3, eng->io_buf, eng->io_argmax_vals_off);
                pass.set_bytes(4, &ad, sizeof(ad));
                pass.dispatch_tgs(MTLSizeMake(n_lg_rows, 1, 1), MTLSizeMake(64, 1, 1));
            }
        }

        int rc = pass.commit_and_wait();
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

int glimmer_engine_rollback(
    GlimmerNativeEngine *eng,
    const GlimmerCacheDesc *cache,
    uint32_t n_keep,
    uint32_t start_pos
) {
    if (!eng || !eng->model_bound || !cache) return -1;
    if (!eng->has_valid_rb || eng->num_swa_layers == 0u) return 0;
    if (start_pos != eng->last_rb_start_pos || n_keep >= eng->last_rb_T) {
        eng->has_valid_rb = false;
        return 0;
    }

    @autoreleasepool {
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -2;

        for (uint32_t li = 0u; li < eng->num_layers; ++li) {
            const auto &L = eng->layers[li];
            if (!L.is_sliding || L.swa_slot < 0) continue;
            auto b_kc = eng->ctx->wrap(cache->k_cache[li], true);
            auto b_vc = eng->ctx->wrap(cache->v_cache[li], true);
            if (!b_kc.buf || !b_vc.buf) { pass.discard(); return -3; }

            const size_t rb_k_off = (size_t)L.swa_slot * eng->rb_layer_stride;
            const size_t rb_v_off = eng->rb_v_off + (size_t)L.swa_slot * eng->rb_layer_stride;
            GlimmerSwaRingParams rp{
                eng->last_rb_T, eng->num_kv_heads, eng->head_dim,
                start_pos, cache->swa_window, n_keep, 0u, 0u
            };
            pass.set_pso(eng->p_swa_restore);
            pass.set_buf(0, eng->rb_buf, rb_k_off);
            pass.set_buf(1, eng->rb_buf, rb_v_off);
            pass.set_buf(2, b_kc);
            pass.set_buf(3, b_vc);
            pass.set_bytes(4, &rp, sizeof(rp));
            pass.dispatch_tgs(MTLSizeMake((NSUInteger)eng->last_rb_T * eng->num_kv_heads, 1, 1),
                              MTLSizeMake(eng->head_dim, 1, 1));
        }

        int rc = pass.commit_and_wait();
        eng->has_valid_rb = false;
        return rc;
    }
}

// ============================================================================
// Standalone Unit-Test Kernel Entry Points
// ============================================================================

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
        eng->ctx->clear_dynamic_maps();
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
        GlimmerNormParams np{N_rows, D, eps, 1.0f, (uint32_t)(w_is_f32 != 0), 0u, 0u, 0u};
        pass.set_pso(eng->p_centered_norm);
        pass.set_buf(0, bx);
        pass.set_buf(1, bw);
        pass.set_buf(2, by);
        pass.set_bytes(3, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(N_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        eng->ctx->clear_dynamic_maps();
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
        GlimmerNormParams np{N_rows, D, eps, 1.0f, (uint32_t)(w_is_f32 != 0), 0u, 0u, 0u};
        pass.set_pso(eng->p_centered_norm_res);
        pass.set_buf(0, bx);
        pass.set_buf(1, br);
        pass.set_buf(2, bw);
        pass.set_buf(3, bo);
        pass.set_bytes(4, &np, sizeof(np));
        pass.dispatch_tgs(MTLSizeMake(N_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        eng->ctx->clear_dynamic_maps();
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
            start_pos, swa_window, kv_cap, flags, eps, qk_scale_factor, 0u, 0u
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
        eng->ctx->clear_dynamic_maps();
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
    if (!eng || !eng->ctx || T == 0u || n_heads == 0u || n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u) return -1;
    const int hd_idx = GlimmerNativeEngine::hd_to_idx(head_dim);
    const int kv_idx = is_sliding ? 0 : GlimmerNativeEngine::kv_bits_to_idx(kv_bits);
    if (hd_idx < 0 || kv_idx < 0) return -2;

    @autoreleasepool {
        const uint32_t sp_cnt = std::max<uint32_t>(1u, std::min<uint32_t>(n_splits, 16u));
        const size_t o_bytes = lamq_align_up((size_t)sp_cnt * n_heads * T * head_dim * 4u, 256u);
        const size_t lse_bytes = lamq_align_up((size_t)sp_cnt * n_heads * T * 4u, 256u);
        id<MTLBuffer> sc = eng->ctx->ensure_scratch(o_bytes + lse_bytes + 1024u);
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
        if (!b_q.buf || !b_kc.buf || !b_vc.buf || !b_g.buf || !b_o.buf) return -4;

        const uint32_t Q_dim = n_heads * head_dim;
        const uint32_t gqa = n_heads / n_kv_heads;
        const uint32_t n_q_groups = (gqa + 15u) / 16u;
        const float scale_log2 = (1.0f / std::sqrt((float)head_dim)) * 1.4426950408889634f;

        GlimmerSdpaParams sp{
            T, n_heads, n_kv_heads, head_dim,
            start_pos, swa_window, kv_cap, sp_cnt,
            is_sliding ? 1u : 0u, Q_dim, 0u, scale_log2
        };

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) return -5;
        pass.set_pso(eng->p_sdpa[hd_idx][kv_idx]);
        pass.set_buf(0, b_q);
        pass.set_buf(1, b_kc);
        pass.set_buf(2, b_ks);
        pass.set_buf(3, b_kb);
        pass.set_buf(4, b_vc);
        pass.set_buf(5, b_vs);
        pass.set_buf(6, b_vb);
        pass.set_buf(7, sc, 0);
        pass.set_buf(8, sc, 0);
        pass.set_buf(9, b_g);
        pass.set_buf(10, sc, 0);
        pass.set_buf(11, sc, o_bytes);
        pass.set_buf(12, b_o);
        pass.set_bytes(13, &sp, sizeof(sp));
        pass.dispatch_tgs(MTLSizeMake(n_q_groups, (NSUInteger)T * n_kv_heads, sp_cnt),
                          MTLSizeMake(256, 1, 1));

        if (sp_cnt > 1u) {
            pass.barrier();
            pass.set_pso(eng->p_sdpa_merge);
            pass.set_buf(0, sc, 0);
            pass.set_buf(1, sc, o_bytes);
            pass.set_buf(2, b_g);
            pass.set_buf(3, b_o);
            pass.set_bytes(4, &sp, sizeof(sp));
            pass.dispatch_tgs(MTLSizeMake((NSUInteger)T * n_heads, 1, 1),
                              MTLSizeMake(head_dim, 1, 1));
        }

        int rc = pass.commit_and_wait();
        eng->ctx->clear_dynamic_maps();
        return rc;
    }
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
        GlimmerSwiGLUParams gp{T, I, 2u * I, 0u};
        pass.set_pso(eng->p_swiglu);
        pass.set_buf(0, bgu);
        pass.set_buf(1, bo);
        pass.set_bytes(2, &gp, sizeof(gp));
        pass.dispatch_tgs(MTLSizeMake((I + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        eng->ctx->clear_dynamic_maps();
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
        eng->ctx->clear_dynamic_maps();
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
    if (!eng || !eng->ctx || !lin || T == 0u || T > 16u) return -1;
    @autoreleasepool {
        auto bl = wrap_linear(eng->ctx, *lin, true);
        auto bx = eng->ctx->wrap(x_bf16, true);
        auto by = eng->ctx->wrap(y_out, true);
        if (!bx.buf || !by.buf) return -2;

        id<MTLBuffer> sc = eng->ctx->ensure_scratch(lamq_align_up((size_t)T * lin->K * 2u + 4096u, 4096u));
        const size_t saved_rot = eng->scr.x_rot_f16;
        eng->scr.x_rot_f16 = 0u;

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, true)) {
            eng->scr.x_rot_f16 = saved_rot;
            return -3;
        }
        int rc = out_f32
            ? eng->encode_linear_f32(pass, bl, T, bx.buf, bx.offset, by.buf, by.offset, sc)
            : eng->encode_linear_bf16(pass, bl, T, bx.buf, bx.offset, by.buf, by.offset);
        eng->scr.x_rot_f16 = saved_rot;
        if (rc != 0) {
            pass.discard();
            eng->ctx->clear_dynamic_maps();
            return rc;
        }
        rc = pass.commit_and_wait();
        eng->ctx->clear_dynamic_maps();
        return rc;
    }
}

} // extern "C"
