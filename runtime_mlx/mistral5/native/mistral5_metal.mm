#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "mistral5_metal.h"

// ============================================================================
// Internal GPU Parameter Structs (must mirror mistral5_kernels.metal byte-for-byte)
// ============================================================================

struct M5Dims4 {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    uint32_t aux;
};

struct M5NormParams {
    uint32_t D;
    float eps;
};

struct M5Pack2Params {
    uint32_t T;
    uint32_t M0;
    uint32_t M1;
};

struct M5Pack4Params {
    uint32_t T;
    uint32_t M0;
    uint32_t M1;
    uint32_t M2;
    uint32_t M3;
};

struct M5ScaledDims {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    float scale;
};

struct M5GdpParams {
    uint32_t L;
    uint32_t H;
    uint32_t save_delta;
    uint32_t qkv_stride;
};

struct M5GdpTreeParams {
    uint32_t L;
    uint32_t H;
    uint32_t qkv_stride;
    uint32_t _pad;
    int8_t   parents[8];
    uint8_t  child_counts[8];
};

struct M5GdpPathParams {
    uint32_t count;
    uint32_t M;
    uint32_t path[8];
};

struct M5DsaCompactParams {
    uint32_t start_pos;
    uint32_t count;
    uint32_t stride;
    uint32_t _pad;
    uint32_t path[8];
};

struct M5AppendParams {
    uint32_t T;
    uint32_t D;
    uint32_t pos;
    uint32_t stride;
    uint32_t col_off;
};

struct M5IndexParams {
    uint32_t pos0;
    uint32_t n_keys;
    uint32_t stride;
    uint32_t H;
    uint32_t is_tree;
    uint16_t tree_mask[8];
};

struct M5NaxIndexParams {
    uint32_t pos0;
    uint32_t n_keys;
    uint32_t stride;
    uint32_t T;
    uint32_t keys_per_tg;
    uint32_t is_tree;
    uint16_t tree_mask[8];
};

static bool m5_nax_index_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("LAMQ_M5_NAX_INDEX");
        cached = (env && env[0]) ? (atoi(env) != 0 ? 1 : 0) : 1;
    }
    return cached != 0;
}

struct M5TopkParams {
    uint32_t n_keys;
    uint32_t stride;
    uint32_t K;
    uint32_t P;
    uint32_t eq_cap;
};

struct M5MqaParams {
    uint32_t pos0;
    uint32_t T;
    uint32_t topk;
    uint32_t sparse;
    uint32_t splits;
    uint32_t is_tree;
    uint16_t tree_mask[8];
};

struct M5MoeDedupParams {
    uint32_t max_m;
    uint32_t n_u;
};

struct M5LookupGateParams {
    uint32_t V;
    uint32_t n_cands;
    float inv_temp;
};

// ============================================================================
// Arena Ring C Function Pointer Types (resolved via dlsym from FastArenaRing)
// ============================================================================

typedef int (*FnArenaResolveSplit)(
    void *a, int layer_idx, const int32_t *ids, int32_t n, int32_t top_k, int32_t max_m,
    uint32_t *r_blocks, uint8_t *r_rates, uint32_t *r_cnt, uint8_t *r_slots, uint8_t *r_tok,
    uint32_t *p_blocks, uint8_t *p_rates, uint32_t *p_cnt, uint8_t *p_slots, uint8_t *p_tok,
    uint32_t *inv_perm, int32_t *counts8
);
typedef int (*FnArenaJoinLayer)(void *a);
typedef int (*FnArenaPrepareLA)(void *a, int next_layer_idx, const float *scores, int32_t t_len, int is_dsa);
typedef int (*FnArenaCommitLA)(void *a, int next_layer_idx);
typedef int (*FnArenaSubmitOcoLA)(void *a, int next_layer_idx, const float *scores, int32_t t_len, int is_dsa);
typedef void (*FnArenaCheckAbsent)(const void *a, int layer_idx, const int32_t *ids, int32_t n, uint8_t *out_absent);
typedef int32_t (*FnArenaLastL1Misses)(const void *a);

struct ArenaFns {
    void *handle = nullptr;
    FnArenaResolveSplit resolve_split = nullptr;
    FnArenaJoinLayer join_layer = nullptr;
    FnArenaPrepareLA prepare_la = nullptr;
    FnArenaCommitLA commit_la = nullptr;
    FnArenaSubmitOcoLA submit_oco_la = nullptr;
    FnArenaCheckAbsent check_absent = nullptr;
    FnArenaLastL1Misses last_l1_misses = nullptr;

    bool bind(void *h) {
        if (!h) return false;
        if (handle == h && resolve_split && join_layer) return true;
        handle = h;
        resolve_split = (FnArenaResolveSplit)dlsym(h, "arena_resolve_layer_split");
        join_layer = (FnArenaJoinLayer)dlsym(h, "arena_join_layer");
        prepare_la = (FnArenaPrepareLA)dlsym(h, "arena_prepare_lookahead");
        commit_la = (FnArenaCommitLA)dlsym(h, "arena_commit_lookahead");
        submit_oco_la = (FnArenaSubmitOcoLA)dlsym(h, "arena_submit_oco_lookahead");
        check_absent = (FnArenaCheckAbsent)dlsym(h, "arena_check_absent");
        last_l1_misses = (FnArenaLastL1Misses)dlsym(h, "arena_last_l1_misses");
        return resolve_split != nullptr && join_layer != nullptr;
    }
};

// ============================================================================
// Wrapped Linear + Pipeline Table (shared by M5MtpEngine & M5TargetEngine)
// ============================================================================

struct WrappedLin {
    int32_t kind = M5_LIN_NONE;
    uint32_t M = 0, K = 0, aux = 0, aux2 = 0;
    LamqBufRef b0{nil, 0, 0};
    LamqBufRef b1{nil, 0, 0};
    LamqBufRef b2{nil, 0, 0};
    LamqBufRef b3{nil, 0, 0};
    LamqBufRef b4{nil, 0, 0};
    LamqBufRef b5{nil, 0, 0};
    LamqBufRef b6{nil, 0, 0};
};

static WrappedLin wrap_lin(LamqMetalContext *ctx, const M5LinearDesc &d, bool fresh = false) {
    WrappedLin w;
    w.kind = d.kind;
    w.M = d.M;
    w.K = d.K;
    w.aux = d.aux;
    w.aux2 = d.aux2;
    auto do_wrap = [&](const LamqPtrView &v) -> LamqBufRef {
        if (!v.ptr || !v.nbytes) return LamqBufRef{nil, 0, 0};
        return fresh ? ctx->wrap_fresh(v) : ctx->wrap(v, false);
    };
    w.b0 = do_wrap(d.w0);
    w.b1 = do_wrap(d.w1);
    w.b2 = do_wrap(d.w2);
    w.b3 = do_wrap(d.w3);
    w.b4 = do_wrap(d.w4);
    w.b5 = do_wrap(d.w5);
    w.b6 = do_wrap(d.w6);
    return w;
}

static LamqBufRef wrap_view(LamqMetalContext *ctx, const LamqPtrView &v, bool dynamic = false, bool fresh = false) {
    if (!v.ptr || !v.nbytes) return LamqBufRef{nil, 0, 0};
    if (fresh) return ctx->wrap_fresh(v);
    return ctx->wrap(v, dynamic);
}

struct M5PsoTable {
    // Common Q/BF12/BF16 BF16-out (T=1..8)
    id<MTLComputePipelineState> p_q8_bf16[9]{};
    id<MTLComputePipelineState> p_q8_sk_bf16[9]{};
    id<MTLComputePipelineState> p_q6_bf16[9]{};
    id<MTLComputePipelineState> p_q4_bf16[9]{};
    id<MTLComputePipelineState> p_q4_wk_bf16[9]{};
    id<MTLComputePipelineState> p_bf16_bf16[9]{};
    id<MTLComputePipelineState> p_bf12_bf16[9]{};
    id<MTLComputePipelineState> p_nax_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q8 = nil;
    id<MTLComputePipelineState> p_nax_q6 = nil;
    id<MTLComputePipelineState> p_nax_q4 = nil;
    id<MTLComputePipelineState> p_nax8_bf16 = nil;
    id<MTLComputePipelineState> p_nax8_q8 = nil;
    id<MTLComputePipelineState> p_nax8_q6 = nil;
    id<MTLComputePipelineState> p_nax8_q6_bn32 = nil;
    id<MTLComputePipelineState> p_nax8_q4 = nil;
    id<MTLComputePipelineState> p_nax8_lm6_bf16 = nil;

    // Mistral 5 LM6 / Cert5p1 / F32-out linears (T=1..8)
    id<MTLComputePipelineState> p_lm6_fused_bf16[9]{};
    id<MTLComputePipelineState> p_lm6_fused_t1_large = nil;
    id<MTLComputePipelineState> p_lm6_fused_t1_small = nil;
    id<MTLComputePipelineState> p_lm6_f32[9]{};
    id<MTLComputePipelineState> p_cert5p1_full_f32[9]{};
    id<MTLComputePipelineState> p_cert5p1_pruned_f32[9]{};
    id<MTLComputePipelineState> p_cert5p1_filter_f32[9]{};
    id<MTLComputePipelineState> p_nax8_cert5p1_filter = nil;
    id<MTLComputePipelineState> p_cert5p1_prep_refine = nil;
    id<MTLComputePipelineState> p_cert5p1_tighten_prep = nil;
    id<MTLComputePipelineState> p_cert5p1_refine_f32 = nil;
    id<MTLComputePipelineState> p_cert5p1_refine_tight_f32 = nil;
    id<MTLComputePipelineState> p_cert5p1_refine_to_lg = nil;
    id<MTLComputePipelineState> p_fill_neg_inf = nil;
    id<MTLComputePipelineState> p_cert5p1_argmax_surv = nil;
    id<MTLComputePipelineState> p_cert5p1_filter_t1_z = nil;
    id<MTLComputePipelineState> p_cert5p1_top2_z_surv = nil;
    id<MTLComputePipelineState> p_cert5p1_lookup_gate = nil;
    id<MTLComputePipelineState> p_hi5_idx_chunk = nil;
    id<MTLComputePipelineState> p_hi5_idx_coarse_k1024 = nil;
    id<MTLComputePipelineState> p_hi5_idx_refine_k2048 = nil;
    id<MTLComputePipelineState> p_hi5_idx_reduce_top2 = nil;
    id<MTLComputePipelineState> p_cert5p1_f16_norm = nil;
    id<MTLComputePipelineState> p_cert5p1_seed_thresh = nil;
    id<MTLComputePipelineState> p_bf12_f32[9]{};
    id<MTLComputePipelineState> p_bf16_sf32[9]{};
    id<MTLComputePipelineState> p_q8_f32[9]{};
    id<MTLComputePipelineState> p_q6_f32[9]{};

    // Rotations
    id<MTLComputePipelineState> p_rot12_h128 = nil;
    id<MTLComputePipelineState> p_rot12_h256 = nil;
    id<MTLComputePipelineState> p_rot12_h512 = nil;
    id<MTLComputePipelineState> p_rot12_h128_f16 = nil;
    id<MTLComputePipelineState> p_rot12_h256_f16 = nil;
    id<MTLComputePipelineState> p_rot12_h512_f16 = nil;
    id<MTLComputePipelineState> p_fwht4096_f32 = nil;
    id<MTLComputePipelineState> p_fwht4096_f16 = nil;
    id<MTLComputePipelineState> p_fwht_small_f32 = nil;

    // Norms, residuals, activations, packing
    id<MTLComputePipelineState> p_rmsnorm = nil;
    id<MTLComputePipelineState> p_mtp_concat_norm = nil;
    id<MTLComputePipelineState> p_layernorm = nil;
    id<MTLComputePipelineState> p_add_inplace = nil;
    id<MTLComputePipelineState> p_add2_inplace = nil;
    id<MTLComputePipelineState> p_pack2 = nil;
    id<MTLComputePipelineState> p_pack4 = nil;
    id<MTLComputePipelineState> p_clamped_relu2 = nil;
    id<MTLComputePipelineState> p_embed_gather = nil;
    id<MTLComputePipelineState> p_wide_init = nil;
    id<MTLComputePipelineState> p_read_norm = nil;
    id<MTLComputePipelineState> p_res_write = nil;
    id<MTLComputePipelineState> p_fused_wrn = nil;
    id<MTLComputePipelineState> p_fused_cw = nil;
    id<MTLComputePipelineState> p_fused_cwrn = nil;

    // GDP
    id<MTLComputePipelineState> p_gdp_step = nil;
    id<MTLComputePipelineState> p_gdp_tree_step = nil;
    id<MTLComputePipelineState> p_gdp_replay_deltas = nil;
    id<MTLComputePipelineState> p_gdp_replay_window = nil;
    id<MTLComputePipelineState> p_gdp_replay_deltas_path = nil;
    id<MTLComputePipelineState> p_gdp_replay_window_path = nil;
    id<MTLComputePipelineState> p_dsa_compact_u8 = nil;
    id<MTLComputePipelineState> p_dsa_compact_u16 = nil;

    // DSA
    id<MTLComputePipelineState> p_pack_fp8_append = nil;
    id<MTLComputePipelineState> p_bf16_append = nil;
    id<MTLComputePipelineState> p_fp8_round_128 = nil;
    id<MTLComputePipelineState> p_index_u32[9]{};
    id<MTLComputePipelineState> p_nax_index_bm8 = nil;
    id<MTLComputePipelineState> p_nax_index_bm16 = nil;
    id<MTLComputePipelineState> p_nax_index_bm32 = nil;
    id<MTLComputePipelineState> p_nax_index_hist11_bm8 = nil;
    id<MTLComputePipelineState> p_nax_index_hist11_bm16 = nil;
    id<MTLComputePipelineState> p_nax_index_hist11_bm32 = nil;
    id<MTLComputePipelineState> p_radix_topk = nil;
    id<MTLComputePipelineState> p_topk_s1 = nil;
    id<MTLComputePipelineState> p_topk_s2 = nil;
    id<MTLComputePipelineState> p_topk_s3 = nil;
    id<MTLComputePipelineState> p_topk_s4 = nil;
    id<MTLComputePipelineState> p_mqa_fp8_s1 = nil;
    id<MTLComputePipelineState> p_mqa_fp8_sk = nil;
    id<MTLComputePipelineState> p_mqa_bf16_s1 = nil;
    id<MTLComputePipelineState> p_mqa_bf16_sk = nil;
    id<MTLComputePipelineState> p_mqa_reduce = nil;

    // MoE + Routing
    id<MTLComputePipelineState> p_route_512 = nil;
    id<MTLComputePipelineState> p_la_scores_512 = nil;
    id<MTLComputePipelineState> p_qrot768 = nil;
    id<MTLComputePipelineState> p_qhad4096 = nil;
    id<MTLComputePipelineState> p_rtr2_w1 = nil;
    id<MTLComputePipelineState> p_rtr2_w2 = nil;
    id<MTLComputePipelineState> p_fp8_round_32 = nil;
    id<MTLComputePipelineState> p_mxfp4_w1 = nil;
    id<MTLComputePipelineState> p_mxfp4_w2 = nil;
    id<MTLComputePipelineState> p_r3_w1 = nil;
    id<MTLComputePipelineState> p_r3_w1_c1 = nil;
    id<MTLComputePipelineState> p_r3_w1_c2 = nil;
    id<MTLComputePipelineState> p_r3_w1_c4 = nil;
    id<MTLComputePipelineState> p_r3_w2 = nil;
    id<MTLComputePipelineState> p_r3_w2_c1 = nil;
    id<MTLComputePipelineState> p_r3_w2_c2 = nil;
    id<MTLComputePipelineState> p_r3_w2_c4 = nil;
    id<MTLComputePipelineState> p_mixed_w1 = nil;
    id<MTLComputePipelineState> p_mixed_w1_c1 = nil;
    id<MTLComputePipelineState> p_mixed_w1_c2 = nil;
    id<MTLComputePipelineState> p_mixed_w1_c4 = nil;
    id<MTLComputePipelineState> p_mixed_w2 = nil;
    id<MTLComputePipelineState> p_mixed_w2_c1 = nil;
    id<MTLComputePipelineState> p_mixed_w2_c2 = nil;
    id<MTLComputePipelineState> p_mixed_w2_c4 = nil;
    id<MTLComputePipelineState> p_wsum_norm = nil;
    id<MTLComputePipelineState> p_wsum_norm_perm = nil;

    // Argmax / Top2 / Lookup gate
    id<MTLComputePipelineState> p_argmax_part = nil;
    id<MTLComputePipelineState> p_argmax_reduce = nil;
    id<MTLComputePipelineState> p_top2_prob = nil;
    id<MTLComputePipelineState> p_lookup_gate = nil;

    bool init(LamqMetalContext *ctx, bool is_target) {
        char nm[96];
        for (int t = 1; t <= 8; ++t) {
            snprintf(nm, sizeof(nm), "lamq_q8_g64_t%d_bf16", t);      p_q8_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_q8_g64_sk_t%d_bf16", t);   p_q8_sk_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_q6_g64_t%d_bf16", t);      p_q6_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_q4_g64_t%d_bf16", t);      p_q4_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_q4_g64_wk_t%d_bf16", t);   p_q4_wk_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_bf16_t%d_bf16", t);        p_bf16_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "lamq_bf12_t%d_bf16", t);        p_bf12_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_lm6_fused_t%d_bf16", t);     p_lm6_fused_bf16[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_lm6_t%d_f32", t);            p_lm6_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_cert5p1_full_t%d_f32", t);   p_cert5p1_full_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_cert5p1_pruned_t%d_f32", t); p_cert5p1_pruned_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_cert5p1_filter_t%d_f32", t); p_cert5p1_filter_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_bf12_t%d_f32", t);           p_bf12_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_bf16_scaled_t%d_f32", t);    p_bf16_sf32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_q8_g64_t%d_f32", t);         p_q8_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_q6_g64_t%d_f32", t);         p_q6_f32[t] = ctx->pso(nm);
            snprintf(nm, sizeof(nm), "m5_index_scores_u32_t%d", t);   p_index_u32[t] = ctx->pso(nm);
            if (!p_q8_bf16[t] || !p_lm6_fused_bf16[t] || !p_cert5p1_full_f32[t] || !p_index_u32[t]) return false;
        }
        p_lm6_fused_t1_large = ctx->pso("m5_lm6_fused_t1_large_bf16");
        p_lm6_fused_t1_small = ctx->pso("m5_lm6_fused_t1_small_bf16");
        p_cert5p1_f16_norm = ctx->pso("m5_cert5p1_f32_to_f16_norm");
        p_cert5p1_seed_thresh = ctx->pso("m5_cert5p1_seed_thresh");
        p_cert5p1_prep_refine = ctx->pso("m5_cert5p1_prep_refine");
        p_cert5p1_tighten_prep = ctx->pso("m5_cert5p1_tighten_prep");
        p_cert5p1_refine_f32 = ctx->pso("m5_cert5p1_refine_f32");
        p_cert5p1_refine_tight_f32 = ctx->pso("m5_cert5p1_refine_tight_f32");
        p_cert5p1_refine_to_lg = ctx->pso("m5_cert5p1_refine_to_lg_f32");
        p_fill_neg_inf = ctx->pso("m5_fill_neg_inf_f32");
        p_cert5p1_argmax_surv = ctx->pso("m5_cert5p1_argmax_surv");
        p_cert5p1_filter_t1_z = ctx->pso("m5_cert5p1_filter_t1_z_f32");
        p_cert5p1_top2_z_surv = ctx->pso("m5_cert5p1_top2_z_surv");
        p_cert5p1_lookup_gate = ctx->pso("m5_cert5p1_lookup_gate");
        p_hi5_idx_chunk = ctx->pso("m5_hi5_idx_chunk_f32");
        p_hi5_idx_coarse_k1024 = ctx->pso("m5_hi5_idx_coarse_k1024_f32");
        p_hi5_idx_refine_k2048 = ctx->pso("m5_hi5_idx_refine_k2048_f32");
        p_hi5_idx_reduce_top2 = ctx->pso("m5_hi5_idx_reduce_top2_f32");
        p_rot12_h128 = ctx->pso("m5_multi_rotate12_h128_bf16");
        p_rot12_h256 = ctx->pso("m5_multi_rotate12_h256_bf16");
        p_rot12_h512 = ctx->pso("m5_multi_rotate12_h512_bf16");
        p_rot12_h128_f16 = ctx->pso("m5_multi_rotate12_h128_f16");
        p_rot12_h256_f16 = ctx->pso("m5_multi_rotate12_h256_f16");
        p_rot12_h512_f16 = ctx->pso("m5_multi_rotate12_h512_f16");
        p_fwht4096_f32 = ctx->pso("m5_fwht4096_bf16_to_f32");
        p_fwht4096_f16 = ctx->pso("m5_fwht4096_bf16_to_f16");
        p_fwht_small_f32 = ctx->pso("m5_fwht_small_bf16_to_f32");

        p_rmsnorm = ctx->pso("m5_rmsnorm_bf16");
        p_mtp_concat_norm = ctx->pso("m5_mtp_concat_rmsnorm_bf16");
        p_layernorm = ctx->pso("m5_layernorm_bf16");
        p_add_inplace = ctx->pso("m5_add_inplace_bf16");
        p_add2_inplace = ctx->pso("m5_add2_inplace_bf16");
        p_pack2 = ctx->pso("m5_pack2_bf16");
        p_pack4 = ctx->pso("m5_pack4_bf16");
        p_clamped_relu2 = ctx->pso("m5_clamped_relu2_bf16");
        p_embed_gather = ctx->pso("m5_embed_gather_bf16");
        p_pack_fp8_append = ctx->pso("m5_pack_fp8_append_128");
        p_bf16_append = ctx->pso("m5_bf16_append");
        p_fp8_round_128 = ctx->pso("m5_fp8_round_128_inplace_bf16");
        p_radix_topk = ctx->pso("m5_radix_topk_f32");
        p_topk_s1 = ctx->pso("m5_topk_hist11_s1");
        p_topk_s2 = ctx->pso("m5_topk_hist11_s2");
        p_topk_s3 = ctx->pso("m5_topk_hist11_s3");
        p_topk_s4 = ctx->pso("m5_topk_hist11_s4");
        p_mqa_fp8_s1 = ctx->pso("m5_shared_mqa_fp8_s1");
        p_mqa_fp8_sk = ctx->pso("m5_shared_mqa_fp8_sk");
        p_mqa_bf16_s1 = ctx->pso("m5_shared_mqa_bf16_s1");
        p_mqa_bf16_sk = ctx->pso("m5_shared_mqa_bf16_sk");
        p_mqa_reduce = ctx->pso("m5_shared_mqa_reduce_d256");

        p_route_512 = ctx->pso("m5_route_512_top10");
        p_qrot768 = ctx->pso("m5_qrot768_f16");
        p_qhad4096 = ctx->pso("m5_qhad4096_f16");
        p_wsum_norm = ctx->pso("m5_weighted_sum_rmsnorm");
        p_argmax_part = ctx->pso("lamq_argmax_part_f32");
        p_argmax_reduce = ctx->pso("lamq_argmax_reduce_f32");
        p_top2_prob = ctx->pso("lamq_top2_prob_f32");
        p_lookup_gate = ctx->pso("m5_lookup_gate_f32");
        if (ctx->supports_metal4) {
            p_nax_bf16 = ctx->pso("lamq_nax_bf16_gemm");
            p_nax_q8   = ctx->pso("lamq_nax_q8_g64_gemm");
            p_nax_q6   = ctx->pso("lamq_nax_q6_g64_gemm");
            p_nax_q4   = ctx->pso("lamq_nax_q4_g64_gemm");
            p_nax8_bf16 = ctx->pso("lamq_nax8_bf16_gemm");
            p_nax8_q8   = ctx->pso("lamq_nax8_q8_g64_gemm");
            p_nax8_q6   = ctx->pso("lamq_nax8_q6_g64_gemm");
            p_nax8_q6_bn32 = ctx->pso("lamq_nax8_q6_g64_bn32_gemm");
            p_nax8_q4   = ctx->pso("lamq_nax8_q4_g64_gemm");
            p_nax8_lm6_bf16 = ctx->pso("m5_nax8_lm6_fused_bf16");
            p_nax8_cert5p1_filter = ctx->pso("m5_nax8_cert5p1_filter_f32");
            p_nax_index_bm8  = ctx->pso("m5_nax_index_u32_bm8");
            p_nax_index_bm16 = ctx->pso("m5_nax_index_u32_bm16");
            p_nax_index_bm32 = ctx->pso("m5_nax_index_u32_bm32_bn32");
            p_nax_index_hist11_bm8  = ctx->pso("m5_nax_index_hist11_bm8");
            p_nax_index_hist11_bm16 = ctx->pso("m5_nax_index_hist11_bm16");
            p_nax_index_hist11_bm32 = ctx->pso("m5_nax_index_hist11_bm32");
        }

        if (!is_target) {
            p_rtr2_w1 = ctx->pso("m5_rtr2_f128_w1");
            p_rtr2_w2 = ctx->pso("m5_rtr2_f128_w2");
            p_fp8_round_32 = ctx->pso("m5_fp8_round_32_bf16");
            p_mxfp4_w1 = ctx->pso("m5_mxfp4_w1");
            p_mxfp4_w2 = ctx->pso("m5_mxfp4_w2");
            return p_rmsnorm && p_mtp_concat_norm && p_rtr2_w1 && p_rtr2_w2 && p_fp8_round_32 && p_mxfp4_w1 && p_mxfp4_w2 && p_mqa_fp8_s1;
        }
        p_wide_init = ctx->pso("m5_wide_init_bf16");
        p_read_norm = ctx->pso("m5_read_norm_bf16");
        p_res_write = ctx->pso("m5_residual_write_inplace_bf16");
        p_fused_wrn = ctx->pso("m5_fused_write_read_norm_inplace_bf16");
        p_fused_cw = ctx->pso("m5_fused_combine_write_inplace_bf16");
        p_fused_cwrn = ctx->pso("m5_fused_combine_write_read_norm_inplace_bf16");
        p_gdp_step = ctx->pso("m5_gdp_step_fused");
        p_gdp_tree_step = ctx->pso("m5_gdp_tree_step_fused");
        p_gdp_replay_deltas = ctx->pso("m5_gdp_replay_deltas");
        p_gdp_replay_window = ctx->pso("m5_gdp_replay_window");
        p_gdp_replay_deltas_path = ctx->pso("m5_gdp_replay_deltas_path");
        p_gdp_replay_window_path = ctx->pso("m5_gdp_replay_window_path");
        p_dsa_compact_u8 = ctx->pso("m5_dsa_compact_tail_u8");
        p_dsa_compact_u16 = ctx->pso("m5_dsa_compact_tail_u16");
        p_la_scores_512 = ctx->pso("m5_la_scores_512");
        p_r3_w1 = ctx->pso("m5_f128_r3_w1_dedup_tok");
        p_r3_w1_c1 = ctx->pso("m5_f128_r3_w1_c1");
        p_r3_w1_c2 = ctx->pso("m5_f128_r3_w1_c2");
        p_r3_w1_c4 = ctx->pso("m5_f128_r3_w1_c4");
        p_r3_w2 = ctx->pso("m5_f128_r3_w2_dedup");
        p_r3_w2_c1 = ctx->pso("m5_f128_r3_w2_c1");
        p_r3_w2_c2 = ctx->pso("m5_f128_r3_w2_c2");
        p_r3_w2_c4 = ctx->pso("m5_f128_r3_w2_c4");
        p_mixed_w1 = ctx->pso("m5_f128_mixed_w1_dedup_tok");
        p_mixed_w1_c1 = ctx->pso("m5_f128_mixed_w1_c1");
        p_mixed_w1_c2 = ctx->pso("m5_f128_mixed_w1_c2");
        p_mixed_w1_c4 = ctx->pso("m5_f128_mixed_w1_c4");
        p_mixed_w2 = ctx->pso("m5_f128_mixed_w2_dedup");
        p_mixed_w2_c1 = ctx->pso("m5_f128_mixed_w2_c1");
        p_mixed_w2_c2 = ctx->pso("m5_f128_mixed_w2_c2");
        p_mixed_w2_c4 = ctx->pso("m5_f128_mixed_w2_c4");
        p_wsum_norm_perm = ctx->pso("m5_weighted_sum_rmsnorm_perm");
        return p_wide_init && p_gdp_step && p_r3_w1 && p_mixed_w1 && p_wsum_norm_perm;
    }
};

// ============================================================================
// Unified Concurrent Encoder Wrapper (Metal 4 `LamqMtl4Pass`, Pipelined MTL4, or MTL3 Concurrent)
// ============================================================================

struct M5Enc {
    LamqMtl4Pass *pass4 = nullptr;
    id<MTLComputeCommandEncoder> enc3 = nil;
    bool concurrent = true;
    LamqMetalContext *ctx4 = nullptr;
    id<NSObject> enc4 = nil;
    id<NSObject> argt4 = nil;
    mutable id<MTLComputePipelineState> cur_pso = nil;

    inline void set_pso(id<MTLComputePipelineState> p) const {
        if (pass4) {
            pass4->set_pso(p);
        } else if (enc4) {
            if (!p || p == cur_pso) return;
            cur_pso = p;
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)enc4 setComputePipelineState:p];
            }
        } else {
            if (!p || p == cur_pso) return;
            cur_pso = p;
            [enc3 setComputePipelineState:p];
        }
    }
    inline void set_buf(NSUInteger idx, id<MTLBuffer> b, NSUInteger off = 0) const {
        if (pass4) {
            pass4->set_buf(idx, b, off);
        } else if (enc4) {
            if (!b) return;
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ArgumentTable>)argt4 setAddress:(b.gpuAddress + off) atIndex:idx];
            }
        } else {
            [enc3 setBuffer:b offset:off atIndex:idx];
        }
    }
    inline void set_buf(NSUInteger idx, const LamqBufRef &r) const {
        set_buf(idx, r.buf, r.offset);
    }
    inline void set_bytes(NSUInteger idx, const void *data, size_t nbytes) const {
        if (pass4) {
            pass4->set_bytes(idx, data, nbytes);
        } else if (enc4) {
            if (@available(macOS 26.0, *)) {
                uint64_t addr = ctx4->alloc_uniform(data, nbytes);
                [(id<MTL4ArgumentTable>)argt4 setAddress:addr atIndex:idx];
            }
        } else {
            [enc3 setBytes:data length:nbytes atIndex:idx];
        }
    }
    inline void dispatch(MTLSize grid, MTLSize tg) const {
        if (pass4) {
            pass4->dispatch_tgs(grid, tg);
        } else if (enc4) {
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)enc4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
        } else {
            [enc3 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }
    inline void dispatch_indirect(id<MTLBuffer> ind_buf, NSUInteger ind_off, MTLSize tg) const {
        if (pass4) {
            pass4->dispatch_indirect(ind_buf, ind_off, tg);
        } else if (enc4) {
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)enc4
                    dispatchThreadgroupsWithIndirectBuffer:(ind_buf.gpuAddress + ind_off)
                                     threadsPerThreadgroup:tg];
            }
        } else {
            [enc3 dispatchThreadgroupsWithIndirectBuffer:ind_buf
                                    indirectBufferOffset:ind_off
                                   threadsPerThreadgroup:tg];
        }
    }
    inline void barrier() const {
        if (pass4) {
            pass4->barrier();
        } else if (enc4) {
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)enc4
                    barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
            }
        } else if (concurrent) {
            [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
};

static inline bool lin_needs_rot(const WrappedLin &w) {
    return w.kind == M5_LIN_LM6 || w.kind == M5_LIN_LM6_RAW || w.kind == M5_LIN_CERT5P1;
}

static inline void enc_rotate_bf16_to_f32(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    uint32_t K,
    uint32_t n_seeds,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &signs,
    id<MTLBuffer> z_buf, NSUInteger z_off
) {
    if (K == 1536u || K == 3072u || K == 6144u) {
        id<MTLComputePipelineState> pso = (K == 1536u) ? ps.p_rot12_h128 : ((K == 3072u) ? ps.p_rot12_h256 : ps.p_rot12_h512);
        uint32_t H = K / 12u;
        enc.set_pso(pso);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, signs);
        enc.set_buf(2, z_buf, z_off);
        enc.set_bytes(3, &T, sizeof(uint32_t));
        enc.dispatch(MTLSizeMake(T * n_seeds, 1, 1), MTLSizeMake(H, 1, 1));
    } else if (K == 4096u) {
        enc.set_pso(ps.p_fwht4096_f32);
        for (uint32_t s = 0; s < n_seeds; ++s) {
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, signs.buf, signs.offset + (NSUInteger)s * 4096u * 4u);
            enc.set_buf(2, z_buf, z_off + (NSUInteger)s * T * 4096u * 4u);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    } else {
        enc.set_pso(ps.p_fwht_small_f32);
        for (uint32_t s = 0; s < n_seeds; ++s) {
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, signs.buf, signs.offset + (NSUInteger)s * K * 4u);
            enc.set_buf(2, z_buf, z_off + (NSUInteger)s * T * K * 4u);
            enc.set_bytes(3, &K, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
}

static inline uint32_t m5_nax8_min_t() {
    static const uint32_t v = []() -> uint32_t {
        const char *e = getenv("LAMQ_M5_NAX8_MIN_T");
        if (!e || !e[0]) return 8u;
        int x = atoi(e);
        return (x <= 0) ? 99u : (uint32_t)x;
    }();
    return v;
}

static inline uint32_t m5_nax8_q4_min_t() {
    static const uint32_t v = []() -> uint32_t {
        const char *e = getenv("LAMQ_M5_NAX8_Q4_MIN_T");
        if (!e || !e[0]) e = getenv("LAMQ_M5_NAX8_MIN_T");
        if (!e || !e[0]) return 6u;
        int x = atoi(e);
        return (x <= 0) ? 99u : (uint32_t)x;
    }();
    return v;
}

static inline uint32_t m5_nax8_c5_min_t() {
    static const uint32_t v = []() -> uint32_t {
        const char *e = getenv("LAMQ_M5_NAX8_C5_MIN_T");
        if (!e || !e[0]) return 7u;
        int x = atoi(e);
        return (x <= 0) ? 99u : (uint32_t)x;
    }();
    return v;
}

static inline uint32_t m5_nax8_lm6_min_t() {
    static const uint32_t v = []() -> uint32_t {
        const char *e = getenv("LAMQ_M5_NAX8_LM6_MIN_T");
        if (!e || !e[0]) return 5u;
        int x = atoi(e);
        return (x <= 0) ? 99u : (uint32_t)x;
    }();
    return v;
}

static inline bool will_use_nax8_lm6(const M5PsoTable &ps, uint32_t T, const WrappedLin &w) {
    if (w.kind != M5_LIN_LM6) return false;
    if (T < m5_nax8_lm6_min_t() || T > 8u || w.aux2 == 0u || ps.p_nax8_lm6_bf16 == nil) return false;
    if (w.M < 3072u || w.K < 1536u || (w.M & 31u) != 0u || (w.K & 127u) != 0u) return false;
    return (w.K == 1536u && ps.p_rot12_h128_f16 != nil)
        || (w.K == 3072u && ps.p_rot12_h256_f16 != nil)
        || (w.K == 6144u && ps.p_rot12_h512_f16 != nil)
        || (w.K == 4096u && ps.p_fwht4096_f16 != nil);
}

static inline void enc_rotate_bf16_to_f16(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    uint32_t K,
    uint32_t n_seeds,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &signs,
    id<MTLBuffer> z_buf, NSUInteger z_off
) {
    if (K == 1536u || K == 3072u || K == 6144u) {
        id<MTLComputePipelineState> pso = (K == 1536u) ? ps.p_rot12_h128_f16
                                        : ((K == 3072u) ? ps.p_rot12_h256_f16 : ps.p_rot12_h512_f16);
        uint32_t H = K / 12u;
        enc.set_pso(pso);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, signs);
        enc.set_buf(2, z_buf, z_off);
        enc.set_bytes(3, &T, sizeof(uint32_t));
        enc.dispatch(MTLSizeMake(T * n_seeds, 1, 1), MTLSizeMake(H, 1, 1));
    } else if (K == 4096u) {
        enc.set_pso(ps.p_fwht4096_f16);
        for (uint32_t s = 0; s < n_seeds; ++s) {
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, signs.buf, signs.offset + (NSUInteger)s * 4096u * 4u);
            enc.set_buf(2, z_buf, z_off + (NSUInteger)s * T * 4096u * 2u);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
}

static inline void enc_linear_rot_only(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off
) {
    if (w.kind == M5_LIN_LM6) {
        uint32_t n_seeds = w.aux ? w.aux : 1u;
        if (will_use_nax8_lm6(ps, T, w)) {
            enc_rotate_bf16_to_f16(enc, ps, T, w.K, n_seeds, x_buf, x_off, w.b3, rot_buf, rot_off);
        } else {
            enc_rotate_bf16_to_f32(enc, ps, T, w.K, n_seeds, x_buf, x_off, w.b3, rot_buf, rot_off);
        }
    } else if (w.kind == M5_LIN_LM6_RAW || w.kind == M5_LIN_CERT5P1) {
        enc_rotate_bf16_to_f32(enc, ps, T, w.K, 1u, x_buf, x_off, w.b4, rot_buf, rot_off);
    }
}

static void enc_linear_body_bf16(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off
) {
    const uint32_t nax8_min_t = m5_nax8_min_t();
    M5Dims4 d{T, w.M, w.K, w.aux};
    if (w.kind == M5_LIN_LM6) {
        if (will_use_nax8_lm6(ps, T, w)) {
            enc.set_pso(ps.p_nax8_lm6_bf16);
            enc.set_buf(0, rot_buf, rot_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, w.b1);
            enc.set_buf(3, w.b2);
            enc.set_buf(4, w.b4);
            enc.set_buf(5, y_buf, y_off);
            enc.set_bytes(6, &d, sizeof(d));
            enc.dispatch(MTLSizeMake(w.M / 32u, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        if (T == 1u) {
            if (w.M > 4096u && ps.p_lm6_fused_t1_large != nil) {
                enc.set_pso(ps.p_lm6_fused_t1_large);
                enc.set_buf(0, rot_buf, rot_off);
                enc.set_buf(1, w.b0);
                enc.set_buf(2, w.b1);
                enc.set_buf(3, w.b2);
                enc.set_buf(4, w.b4);
                enc.set_buf(5, y_buf, y_off);
                enc.set_bytes(6, &d, sizeof(d));
                enc.dispatch(MTLSizeMake((w.M + 31u) / 32u, 1, 1), MTLSizeMake(256, 1, 1));
                return;
            }
            if (ps.p_lm6_fused_t1_small != nil) {
                enc.set_pso(ps.p_lm6_fused_t1_small);
                enc.set_buf(0, rot_buf, rot_off);
                enc.set_buf(1, w.b0);
                enc.set_buf(2, w.b1);
                enc.set_buf(3, w.b2);
                enc.set_buf(4, w.b4);
                enc.set_buf(5, y_buf, y_off);
                enc.set_bytes(6, &d, sizeof(d));
                enc.dispatch(MTLSizeMake((w.M + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        // T=2..8: SG=4, RPS=2 -> 8 rows/TG (128 threads/TG, 150+ GB/s!), weights unpacked ONCE outside `t` loop!
        uint32_t tgs = (w.M + 7u) / 8u;
        enc.set_pso(ps.p_lm6_fused_bf16[T]);
        enc.set_buf(0, rot_buf, rot_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, w.b4);
        enc.set_buf(5, y_buf, y_off);
        enc.set_bytes(6, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    uint32_t tgs = (w.M + 7u) / 8u;
    if (w.kind == M5_LIN_BF12) {
        enc.set_pso(ps.p_bf12_bf16[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, w.b3);
        enc.set_buf(5, y_buf, y_off);
        enc.set_bytes(6, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    // Apple Silicon Metal 4 NAX `BM=8` `matmul2d` fast paths for T=5..8 verify (Q4 shared/dense w1/w2 = 566 MB, Q8 down/up = 140 MB!)
    if (w.kind == M5_LIN_Q8 && T >= nax8_min_t && T <= 8u && ps.p_nax8_q8 != nil && w.M >= 1024u && w.K >= 1024u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax8_q8);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 7u) / 8u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q6 && T >= nax8_min_t && T <= 8u && (ps.p_nax8_q6_bn32 != nil || ps.p_nax8_q6 != nil) && w.M >= 1024u && w.K >= 1024u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        const bool use_bn32 = (ps.p_nax8_q6_bn32 != nil);
        enc.set_pso(use_bn32 ? ps.p_nax8_q6_bn32 : ps.p_nax8_q6);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake(use_bn32 ? ((w.M + 31u) / 32u) : ((w.M + 63u) / 64u), (T + 7u) / 8u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q4 && T >= m5_nax8_q4_min_t() && T <= 8u && ps.p_nax8_q4 != nil && w.M >= 1024u && w.K >= 1024u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax8_q4);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 7u) / 8u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_BF16 && T == 8u && ps.p_nax8_bf16 != nil && w.M >= 1024u && w.K >= 1024u && (w.K & 31u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax8_bf16);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 7u) / 8u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    // Apple Silicon Metal 4 NAX `matmul2d` fast paths (wins for T >= 12 prefill; T <= 8 uses split-K GEMV)
    if (w.kind == M5_LIN_Q8 && T >= 12u && ps.p_nax_q8 != nil && w.M >= 512u && w.K >= 512u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax_q8);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q6 && T >= 12u && ps.p_nax_q6 != nil && w.M >= 512u && w.K >= 512u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax_q6);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q4 && T >= 12u && ps.p_nax_q4 != nil && w.M >= 512u && w.K >= 512u && (w.K & 63u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax_q4);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_BF16 && T >= 12u && ps.p_nax_bf16 != nil && w.M >= 512u && w.K >= 512u && (w.K & 31u) == 0u) {
        M5Dims4 nd{T, w.M, w.K, 0u};
        enc.set_pso(ps.p_nax_bf16);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &nd, sizeof(nd));
        enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q8 && (w.K & 511u) == 0u && w.K >= 2048u && ps.p_q8_sk_bf16[T] != nil) {
        uint32_t sk_tgs = (w.M + 3u) / 4u;
        enc.set_pso(ps.p_q8_sk_bf16[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(sk_tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q4 && (w.K & 511u) == 0u && ps.p_q4_wk_bf16[T] != nil) {
        enc.set_pso(ps.p_q4_wk_bf16[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6 || w.kind == M5_LIN_Q4) {
        id<MTLComputePipelineState> pso = (w.kind == M5_LIN_Q8) ? ps.p_q8_bf16[T]
                                        : ((w.kind == M5_LIN_Q6) ? ps.p_q6_bf16[T] : ps.p_q4_bf16[T]);
        enc.set_pso(pso);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_BF16) {
        enc.set_pso(ps.p_bf16_bf16[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
    }
}

static inline void enc_linear_bf16(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off
) {
    if (lin_needs_rot(w)) {
        enc_linear_rot_only(enc, ps, T, w, x_buf, x_off, rot_buf, rot_off);
        enc.barrier();
    }
    enc_linear_body_bf16(enc, ps, T, w, x_buf, x_off, y_buf, y_off, rot_buf, rot_off);
}

static inline void enc_relu2_and_w2(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    uint32_t hidden,
    const WrappedLin &w2,
    id<MTLBuffer> mid_buf, NSUInteger mid_off,
    id<MTLBuffer> out_buf, NSUInteger out_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off
) {
    uint32_t n_el = T * hidden;
    enc.set_pso(ps.p_clamped_relu2);
    enc.set_buf(0, mid_buf, mid_off);
    enc.set_buf(1, mid_buf, mid_off);
    enc.set_bytes(2, &n_el, sizeof(n_el));
    enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    enc.barrier();
    enc_linear_bf16(enc, ps, T, w2, mid_buf, mid_off, out_buf, out_off, rot_buf, rot_off);
}

static void enc_linear_body_f32(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off,
    float bf16_scale = 1.0f
) {
    M5Dims4 d{T, w.M, w.K, w.aux};
    uint32_t tgs = (w.M + 7u) / 8u;
    if (w.kind == M5_LIN_CERT5P1) {
        enc.set_pso(ps.p_cert5p1_full_f32[T]);
        enc.set_buf(0, rot_buf, rot_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, w.b3);
        enc.set_buf(5, y_buf, y_off);
        enc.set_bytes(6, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_LM6_RAW) {
        enc.set_pso(ps.p_lm6_f32[T]);
        enc.set_buf(0, rot_buf, rot_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_BF12) {
        enc.set_pso(ps.p_bf12_f32[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, w.b3);
        enc.set_buf(5, y_buf, y_off);
        enc.set_bytes(6, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6) {
        enc.set_pso(w.kind == M5_LIN_Q8 ? ps.p_q8_f32[T] : ps.p_q6_f32[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
        return;
    }
    if (w.kind == M5_LIN_BF16) {
        M5ScaledDims sd{T, w.M, w.K, bf16_scale};
        enc.set_pso(ps.p_bf16_sf32[T]);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &sd, sizeof(sd));
        enc.dispatch(MTLSizeMake(tgs, 1, 1), MTLSizeMake(128, 1, 1));
    }
}

static inline void enc_linear_f32(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off,
    float bf16_scale = 1.0f
) {
    if (lin_needs_rot(w)) {
        enc_linear_rot_only(enc, ps, T, w, x_buf, x_off, rot_buf, rot_off);
        enc.barrier();
    }
    enc_linear_body_f32(enc, ps, T, w, x_buf, x_off, y_buf, y_off, rot_buf, rot_off, bf16_scale);
}

static inline void enc_rmsnorm(
    const M5Enc &enc, const M5PsoTable &ps,
    uint32_t T, uint32_t D, float eps,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &w,
    id<MTLBuffer> y_buf, NSUInteger y_off
) {
    M5NormParams p{D, eps};
    enc.set_pso(ps.p_rmsnorm);
    enc.set_buf(0, x_buf, x_off);
    enc.set_buf(1, w);
    enc.set_buf(2, y_buf, y_off);
    enc.set_bytes(3, &p, sizeof(p));
    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

static inline void enc_layernorm(
    const M5Enc &enc, const M5PsoTable &ps,
    uint32_t T, uint32_t D, float eps,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &w, const LamqBufRef &b,
    id<MTLBuffer> y_buf, NSUInteger y_off
) {
    M5NormParams p{D, eps};
    enc.set_pso(ps.p_layernorm);
    enc.set_buf(0, x_buf, x_off);
    enc.set_buf(1, w);
    enc.set_buf(2, b);
    enc.set_buf(3, y_buf, y_off);
    enc.set_bytes(4, &p, sizeof(p));
    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

// Encode DSA attention + KV/indexer append + optional sparse top-K + shared-KV MQA -> attn_out [T, dim]
struct DsaWeights {
    WrappedLin wq, kv, wk, wv, wo;
    LamqBufRef idx_kn_w, idx_kn_b, idx_qn_w, idx_qn_b;
    WrappedLin idx_wk, idx_wq_b;
    LamqBufRef idx_weights_proj;
};

struct DsaScratchLayout {
    NSUInteger q_off;       // [T, 16*256] bf16
    NSUInteger kv_off;      // [T, 512] bf16
    NSUInteger ik_raw_off;  // [T, 128] bf16
    NSUInteger ik_nrm_off;  // [T, 128] bf16
    NSUInteger iq_in_off;   // [T, 3072] bf16
    NSUInteger iq_off;      // [T, 512] bf16
    NSUInteger iw_off;      // [T, 4] f32
    NSUInteger mqa_out_off; // [T, 16*256] bf16
    NSUInteger mqa_part_off;// [T, 4, 16, 256] f32
    NSUInteger mqa_stat_off;// [T, 4, 16, 2] f32
    NSUInteger rot_off;     // slot A: [4, T, max_K] f32
    NSUInteger rot_off_b;   // slot B: [4, T, max_K] f32
    NSUInteger rot_off_c;   // slot C: [4, T, max_K] f32
    NSUInteger idx_ids_off; // [T, 2048] u32
    // Separate dynamic score/parallel-topk scratch buffer allocated on demand for sparse >2048!
};

static void enc_dsa_block(
    const M5Enc &enc,
    const M5PsoTable &ps,
    uint32_t T,
    uint32_t pos,
    uint32_t dim,
    uint32_t head_dim,
    uint32_t index_dim,
    uint32_t index_heads,
    uint32_t index_topk,
    bool fp8_kv,
    float index_eps,
    const DsaWeights &dw,
    id<MTLBuffer> ax_buf, NSUInteger ax_off,
    const LamqBufRef &ck, const LamqBufRef &cks,
    const LamqBufRef &cv, const LamqBufRef &cvs,
    const LamqBufRef &cik, const LamqBufRef &ciks,
    id<MTLBuffer> scratch,
    const DsaScratchLayout &sl,
    id<MTLBuffer> sparse_buf,
    id<MTLBuffer> out_buf, NSUInteger out_off,
    bool kv_only = false,
    const uint16_t *tree_mask = nullptr
) {
    const uint32_t n_keys = pos + T;
    const bool is_sparse = (!kv_only && n_keys > index_topk && sparse_buf != nil);

    // Wave 1 (CONCURRENT): kv/wk+wv || idx_wk || wq || idx_qn_norm || idx_weights_proj
    if (dw.kv.kind != M5_LIN_NONE) {
        bool any_rot = false;
        if (lin_needs_rot(dw.kv)) { enc_linear_rot_only(enc, ps, T, dw.kv, ax_buf, ax_off, scratch, sl.rot_off); any_rot = true; }
        if (lin_needs_rot(dw.idx_wk)) { enc_linear_rot_only(enc, ps, T, dw.idx_wk, ax_buf, ax_off, scratch, sl.rot_off_b); any_rot = true; }
        if (!kv_only && lin_needs_rot(dw.wq)) { enc_linear_rot_only(enc, ps, T, dw.wq, ax_buf, ax_off, scratch, sl.rot_off_c); any_rot = true; }
        if (any_rot) enc.barrier();

        enc_linear_body_bf16(enc, ps, T, dw.kv, ax_buf, ax_off, scratch, sl.kv_off, scratch, sl.rot_off);
        enc_linear_body_bf16(enc, ps, T, dw.idx_wk, ax_buf, ax_off, scratch, sl.ik_raw_off, scratch, sl.rot_off_b);
        if (!kv_only) {
            enc_linear_body_bf16(enc, ps, T, dw.wq, ax_buf, ax_off, scratch, sl.q_off, scratch, sl.rot_off_c);
        }
    } else {
        bool any_rot = false;
        if (lin_needs_rot(dw.wk)) { enc_linear_rot_only(enc, ps, T, dw.wk, ax_buf, ax_off, scratch, sl.rot_off); any_rot = true; }
        if (lin_needs_rot(dw.wv)) { enc_linear_rot_only(enc, ps, T, dw.wv, ax_buf, ax_off, scratch, sl.rot_off_b); any_rot = true; }
        if (lin_needs_rot(dw.idx_wk)) { enc_linear_rot_only(enc, ps, T, dw.idx_wk, ax_buf, ax_off, scratch, sl.rot_off_c); any_rot = true; }
        if (any_rot) enc.barrier();

        enc_linear_body_bf16(enc, ps, T, dw.wk, ax_buf, ax_off, scratch, sl.kv_off, scratch, sl.rot_off);
        enc_linear_body_bf16(enc, ps, T, dw.wv, ax_buf, ax_off, scratch, sl.kv_off + (NSUInteger)T * head_dim * 2u, scratch, sl.rot_off_b);
        enc_linear_body_bf16(enc, ps, T, dw.idx_wk, ax_buf, ax_off, scratch, sl.ik_raw_off, scratch, sl.rot_off_c);
    }
    if (is_sparse) {
        enc_layernorm(enc, ps, T, dim, index_eps, ax_buf, ax_off, dw.idx_qn_w, dw.idx_qn_b, scratch, sl.iq_in_off);
        WrappedLin wp;
        wp.kind = M5_LIN_BF16;
        wp.M = index_heads;
        wp.K = dim;
        wp.b0 = dw.idx_weights_proj;
        float w_scale = 1.0f / std::sqrt((float)(index_dim * index_heads));
        enc_linear_body_f32(enc, ps, T, wp, ax_buf, ax_off, scratch, sl.iw_off, scratch, sl.rot_off, w_scale);
    }
    enc.barrier();

    // Wave 2 (CONCURRENT): K append || V append || idx_k_norm || (if unfused: wq) || (if sparse: idx_wq_b)
    if (dw.kv.kind != M5_LIN_NONE) {
        M5AppendParams pk{T, head_dim, pos, 2u * head_dim, 0u};
        M5AppendParams pv{T, head_dim, pos, 2u * head_dim, head_dim};
        if (fp8_kv) {
            enc.set_pso(ps.p_pack_fp8_append);
            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, ck);
            enc.set_buf(2, cks);
            enc.set_bytes(3, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T * (head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));

            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, cv);
            enc.set_buf(2, cvs);
            enc.set_bytes(3, &pv, sizeof(pv));
            enc.dispatch(MTLSizeMake(T * (head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
        } else {
            enc.set_pso(ps.p_bf16_append);
            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, ck);
            enc.set_bytes(2, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));

            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, cv);
            enc.set_bytes(2, &pv, sizeof(pv));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    } else {
        M5AppendParams pk{T, head_dim, pos, head_dim, 0u};
        if (fp8_kv) {
            enc.set_pso(ps.p_pack_fp8_append);
            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, ck);
            enc.set_buf(2, cks);
            enc.set_bytes(3, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T * (head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));

            enc.set_buf(0, scratch, sl.kv_off + (NSUInteger)T * head_dim * 2u);
            enc.set_buf(1, cv);
            enc.set_buf(2, cvs);
            enc.set_bytes(3, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T * (head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
        } else {
            enc.set_pso(ps.p_bf16_append);
            enc.set_buf(0, scratch, sl.kv_off);
            enc.set_buf(1, ck);
            enc.set_bytes(2, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));

            enc.set_buf(0, scratch, sl.kv_off + (NSUInteger)T * head_dim * 2u);
            enc.set_buf(1, cv);
            enc.set_bytes(2, &pk, sizeof(pk));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (!kv_only) {
            enc_linear_bf16(enc, ps, T, dw.wq, ax_buf, ax_off, scratch, sl.q_off, scratch, sl.rot_off_b);
        }
    }
    enc_layernorm(enc, ps, T, index_dim, index_eps, scratch, sl.ik_raw_off, dw.idx_kn_w, dw.idx_kn_b, scratch, sl.ik_nrm_off);
    if (is_sparse) {
        enc_linear_bf16(enc, ps, T, dw.idx_wq_b, scratch, sl.iq_in_off, scratch, sl.iq_off, scratch, sl.rot_off);
    }
    enc.barrier();

    // Wave 3 (CONCURRENT): indexer key FP8 append || (if sparse: iq FP8 round)
    {
        M5AppendParams pik{T, index_dim, pos, index_dim, 0u};
        enc.set_pso(ps.p_pack_fp8_append);
        enc.set_buf(0, scratch, sl.ik_nrm_off);
        enc.set_buf(1, cik);
        enc.set_buf(2, ciks);
        enc.set_bytes(3, &pik, sizeof(pik));
        enc.dispatch(MTLSizeMake(T * (index_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
    }
    if (kv_only) return;
    if (is_sparse) {
        enc.set_pso(ps.p_fp8_round_128);
        enc.set_buf(0, scratch, sl.iq_off);
        enc.dispatch(MTLSizeMake(T * index_heads, 1, 1), MTLSizeMake(32, 1, 1));
        enc.barrier();

        // Wave 4: Score all n_keys -> Top-K (fuses hist11_s1 into NAX index for n_keys >= 16384!)
        uint32_t stride = n_keys;
        constexpr uint32_t kHistP = 32u;
        const NSUInteger off_ph_pre = lamq_align_up((size_t)T * stride * 4u, 256u);
        static const bool allow_fused_hist11 = []() {
            const char *e = getenv("LAMQ_M5_FUSED_HIST11");
            return !(e && e[0] == '0');
        }();
        id<MTLComputePipelineState> nax_hist_pso = nil;
        if (allow_fused_hist11 && T >= 2u && m5_nax_index_enabled() && index_heads == 4u && index_dim == 128u && n_keys >= 16384u) {
            nax_hist_pso = (T <= 2u) ? ps.p_nax_index_hist11_bm8
                         : (T <= 4u ? ps.p_nax_index_hist11_bm16 : ps.p_nax_index_hist11_bm32);
        }
        bool fused_hist11 = (nax_hist_pso != nil);
        if (fused_hist11) {
            M5NaxIndexParams np{};
            np.pos0 = pos; np.n_keys = n_keys; np.stride = stride; np.T = T; np.keys_per_tg = kHistP;
            if (tree_mask) {
                np.is_tree = 1u;
                memcpy(np.tree_mask, tree_mask, 8u * sizeof(uint16_t));
            }
            enc.set_pso(nax_hist_pso);
            enc.set_buf(0, scratch, sl.iq_off);
            enc.set_buf(1, cik);
            enc.set_buf(2, ciks);
            enc.set_buf(3, scratch, sl.iw_off);
            enc.set_buf(4, sparse_buf, 0);
            enc.set_buf(5, sparse_buf, off_ph_pre);
            enc.set_bytes(6, &np, sizeof(np));
            enc.dispatch(MTLSizeMake(kHistP, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            id<MTLComputePipelineState> nax_idx_pso = nil;
            if (m5_nax_index_enabled() && index_heads == 4u && index_dim == 128u && n_keys >= 2048u) {
                nax_idx_pso = (T <= 2u) ? ps.p_nax_index_bm8 : (T <= 4u ? ps.p_nax_index_bm16 : ps.p_nax_index_bm32);
            }
            if (nax_idx_pso) {
                uint32_t kpt = (n_keys >= 32768u) ? 256u : 64u;
                M5NaxIndexParams np{};
                np.pos0 = pos; np.n_keys = n_keys; np.stride = stride; np.T = T; np.keys_per_tg = kpt;
                if (tree_mask) {
                    np.is_tree = 1u;
                    memcpy(np.tree_mask, tree_mask, 8u * sizeof(uint16_t));
                }
                enc.set_pso(nax_idx_pso);
                enc.set_buf(0, scratch, sl.iq_off);
                enc.set_buf(1, cik);
                enc.set_buf(2, ciks);
                enc.set_buf(3, scratch, sl.iw_off);
                enc.set_buf(4, sparse_buf, 0);
                enc.set_bytes(5, &np, sizeof(np));
                enc.dispatch(MTLSizeMake((n_keys + kpt - 1u) / kpt, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                M5IndexParams ip{};
                ip.pos0 = pos; ip.n_keys = n_keys; ip.stride = stride; ip.H = index_heads;
                if (tree_mask) {
                    ip.is_tree = 1u;
                    memcpy(ip.tree_mask, tree_mask, 8u * sizeof(uint16_t));
                }
                enc.set_pso(ps.p_index_u32[T]);
                enc.set_buf(0, scratch, sl.iq_off);
                enc.set_buf(1, cik);
                enc.set_buf(2, ciks);
                enc.set_buf(3, scratch, sl.iw_off);
                enc.set_buf(4, sparse_buf, 0);
                enc.set_bytes(5, &ip, sizeof(ip));
                enc.dispatch(MTLSizeMake((n_keys + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
        enc.barrier();

        if (n_keys >= 16384u) {
            constexpr uint32_t P = 32u, EQ_CAP = 8192u;
            NSUInteger off_ph = off_ph_pre;
            NSUInteger off_meta = lamq_align_up(off_ph + (size_t)T * P * 2048u * 4u, 256u);
            NSUInteger off_tgo = lamq_align_up(off_meta + (size_t)T * 4u * 4u, 256u);
            NSUInteger off_gt = lamq_align_up(off_tgo + (size_t)T * P * 2u * 4u, 256u);
            NSUInteger off_eqk = lamq_align_up(off_gt + (size_t)T * index_topk * 4u, 256u);
            NSUInteger off_eqi = lamq_align_up(off_eqk + (size_t)T * EQ_CAP * 4u, 256u);
            M5TopkParams tp{n_keys, stride, index_topk, P, EQ_CAP};

            if (!fused_hist11) {
                enc.set_pso(ps.p_topk_s1);
                enc.set_buf(0, sparse_buf, 0);
                enc.set_buf(1, sparse_buf, off_ph);
                enc.set_bytes(2, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(P, T, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }

            enc.set_pso(ps.p_topk_s2);
            enc.set_buf(0, sparse_buf, off_ph);
            enc.set_buf(1, sparse_buf, off_meta);
            enc.set_buf(2, sparse_buf, off_tgo);
            enc.set_bytes(3, &tp, sizeof(tp));
            enc.dispatch(MTLSizeMake(1, T, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            enc.set_pso(ps.p_topk_s3);
            enc.set_buf(0, sparse_buf, 0);
            enc.set_buf(1, sparse_buf, off_meta);
            enc.set_buf(2, sparse_buf, off_tgo);
            enc.set_buf(3, sparse_buf, off_gt);
            enc.set_buf(4, sparse_buf, off_eqk);
            enc.set_buf(5, sparse_buf, off_eqi);
            enc.set_bytes(6, &tp, sizeof(tp));
            enc.dispatch(MTLSizeMake(P, T, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            enc.set_pso(ps.p_topk_s4);
            enc.set_buf(0, sparse_buf, 0);
            enc.set_buf(1, sparse_buf, off_meta);
            enc.set_buf(2, sparse_buf, off_gt);
            enc.set_buf(3, sparse_buf, off_eqk);
            enc.set_buf(4, sparse_buf, off_eqi);
            enc.set_buf(5, scratch, sl.idx_ids_off);
            enc.set_bytes(6, &tp, sizeof(tp));
            enc.dispatch(MTLSizeMake(1, T, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        } else {
            M5TopkParams tp{n_keys, stride, index_topk, 1u, 0u};
            enc.set_pso(ps.p_radix_topk);
            enc.set_buf(0, sparse_buf, 0);
            enc.set_buf(1, scratch, sl.idx_ids_off);
            enc.set_bytes(2, &tp, sizeof(tp));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }
    }

    // Wave 5: 16-head shared-KV MQA (splits=8 for T<=2 -> 2x GPU occupancy on M6!)
    uint32_t est = is_sparse ? index_topk : n_keys;
    uint32_t splits = (est >= 512u) ? ((T <= 2u) ? 8u : 4u) : 1u;
    M5MqaParams mp{};
    mp.pos0 = pos; mp.T = T; mp.topk = index_topk; mp.sparse = is_sparse ? 1u : 0u; mp.splits = splits;
    if (tree_mask) {
        mp.is_tree = 1u;
        memcpy(mp.tree_mask, tree_mask, 8u * sizeof(uint16_t));
    }
    if (splits == 1u) {
        enc.set_pso(fp8_kv ? ps.p_mqa_fp8_s1 : ps.p_mqa_bf16_s1);
        enc.set_buf(0, scratch, sl.q_off);
        enc.set_buf(1, ck);
        enc.set_buf(2, fp8_kv ? cks : ck);
        enc.set_buf(3, cv);
        enc.set_buf(4, fp8_kv ? cvs : cv);
        enc.set_buf(5, scratch, sl.idx_ids_off);
        enc.set_buf(6, scratch, sl.mqa_out_off);
        enc.set_buf(7, scratch, sl.mqa_stat_off);
        enc.set_bytes(8, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(512, 1, 1));
        enc.barrier();
    } else {
        enc.set_pso(fp8_kv ? ps.p_mqa_fp8_sk : ps.p_mqa_bf16_sk);
        enc.set_buf(0, scratch, sl.q_off);
        enc.set_buf(1, ck);
        enc.set_buf(2, fp8_kv ? cks : ck);
        enc.set_buf(3, cv);
        enc.set_buf(4, fp8_kv ? cvs : cv);
        enc.set_buf(5, scratch, sl.idx_ids_off);
        enc.set_buf(6, scratch, sl.mqa_part_off);
        enc.set_buf(7, scratch, sl.mqa_stat_off);
        enc.set_bytes(8, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(T, splits, 1), MTLSizeMake(512, 1, 1));
        enc.barrier();

        enc.set_pso(ps.p_mqa_reduce);
        enc.set_buf(0, scratch, sl.mqa_part_off);
        enc.set_buf(1, scratch, sl.mqa_stat_off);
        enc.set_buf(2, scratch, sl.mqa_out_off);
        enc.set_bytes(3, &splits, sizeof(uint32_t));
        enc.dispatch(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(128, 1, 1));
        enc.barrier();
    }

    // Wave 6: Output projection wo -> out_buf
    enc_linear_bf16(enc, ps, T, dw.wo, scratch, sl.mqa_out_off, out_buf, out_off, scratch, sl.rot_off);
}

static size_t sparse_scratch_needed(uint32_t T, uint32_t n_keys, uint32_t topk) {
    size_t sz = lamq_align_up((size_t)T * n_keys * 4u, 256u);
    if (n_keys >= 16384u) {
        constexpr uint32_t P = 32u, EQ_CAP = 8192u;
        sz = lamq_align_up(sz + (size_t)T * P * 2048u * 4u, 256u);
        sz = lamq_align_up(sz + (size_t)T * 4u * 4u, 256u);
        sz = lamq_align_up(sz + (size_t)T * P * 2u * 4u, 256u);
        sz = lamq_align_up(sz + (size_t)T * topk * 4u, 256u);
        sz = lamq_align_up(sz + (size_t)T * EQ_CAP * 4u, 256u);
        sz = lamq_align_up(sz + (size_t)T * EQ_CAP * 4u, 256u);
    }
    return sz;
}

// ============================================================================
// Phase 5A: M5MtpEngine (1-CB Pure Metal 4 Pinned `mtp_rtr2` Drafter)
// ============================================================================

struct M5TargetEngine;
static LamqMetalContext *m5_target_get_ctx(M5TargetEngine *tgt);
static bool m5_target_has_pending_commit(const M5TargetEngine *tgt);
static void m5_target_wait_pending_commit(M5TargetEngine *tgt);
static void m5_target_poll_pending_commit(M5TargetEngine *tgt);

struct M5MtpEngine {
    LamqMetalContext *ctx = nullptr;
    M5TargetEngine *shared_target = nullptr;
    bool owns_ctx = true;
    M5PsoTable ps;

    uint32_t dim = 3072, heads = 16, head_dim = 256;
    uint32_t index_heads = 4, index_dim = 128, index_topk = 2048;
    uint32_t experts = 512, top_k = 10, latent = 768, expert_hidden = 4096;
    bool fp8_kv = true, fp8_index = true, expert_is_mxfp4 = false;
    float norm_eps = 1e-5f, index_eps = 1e-6f;

    LamqBufRef mtp_norm_e, mtp_norm_h, mtp_norm;
    WrappedLin mtp_linear;

    LamqBufRef attn_norm;
    DsaWeights dsa;

    LamqBufRef sc_pre_norm, router_biases, routed_norm, ffn_norm;
    WrappedLin gate, down_proj, up_proj, sh_w1, sh_w2;

    LamqBufRef expert_bank, fiber128_rtr2, signs_768, signs_4096;

    uint32_t hot_embed_rows = 0;
    LamqBufRef hot_embed_table;
    uint32_t draft_vocab_size = 0;
    WrappedLin draft_head;
    WrappedLin full_lm_head;
    id<MTLBuffer> active_rows_buf = nil;
    uint32_t active_rows_len = 0;
    uint32_t active_rows_cap = 0;

    // Reusable scratch + small shared host-readable results & BF16 I/O staging buffer (0 wrap_fresh churn!)
    id<MTLBuffer> sparse_buf = nil;
    size_t sparse_cap = 0;
    id<MTLBuffer> host_io_buf = nil; // [0..4096): scalars/top2/lookup; then emb/hid/hout + compact Cert5p1 survivors
    size_t io_emb_off = 0, io_hid_off = 0, io_hout_off = 0;
    size_t c5_sval_shared_off = 0, c5_sid_shared_off = 0;
    size_t io_slot_bytes = 0;
    id<MTLBuffer> logits_scratch = nil;
    size_t logits_scratch_cap = 0;

    bool last_c5_sampled_ok = false;
    uint32_t last_c5_cnt = 0;

    double last_gpu_ms = 0.0;

    id<MTLBuffer> ensure_sparse(size_t need) {
        if (sparse_buf && sparse_cap >= need) return sparse_buf;
        if (sparse_buf) ctx->remove_resident_static(sparse_buf);
        size_t cap = lamq_align_up(std::max(need, (size_t)256 << 10), 16384u);
        sparse_buf = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        sparse_cap = sparse_buf ? cap : 0;
        if (sparse_buf) ctx->ensure_resident_static(sparse_buf);
        return sparse_buf;
    }

    id<MTLBuffer> ensure_logits_scratch(size_t need) {
        if (logits_scratch && logits_scratch_cap >= need) return logits_scratch;
        if (logits_scratch) ctx->remove_resident_static(logits_scratch);
        size_t cap = lamq_align_up(need, 16384u);
        logits_scratch = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        logits_scratch_cap = logits_scratch ? cap : 0;
        if (logits_scratch) ctx->ensure_resident_static(logits_scratch);
        return logits_scratch;
    }
};

extern "C" M5MtpEngine *m5_mtp_create_shared(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5MtpDesc *desc,
    M5TargetEngine *shared_target,
    char *err_buf,
    size_t err_cap
) {
    if (!desc || !common_metal_src || !m5_metal_src) return nullptr;
    @autoreleasepool {
        LamqMetalContext *shared_ctx = shared_target ? m5_target_get_ctx(shared_target) : nullptr;
        const bool owns_ctx = (shared_ctx == nullptr);
        LamqMetalContext *ctx = shared_ctx;
        if (owns_ctx) {
            ctx = lamq_metal_create(archive_path);
            if (!ctx) return nullptr;
            if (lamq_metal_compile_source(ctx, "common", common_metal_src, err_buf, err_cap) != 0) {
                lamq_metal_destroy(ctx);
                return nullptr;
            }
            if (lamq_metal_compile_source(ctx, "mistral5", m5_metal_src, err_buf, err_cap) != 0) {
                lamq_metal_destroy(ctx);
                return nullptr;
            }
            lamq_metal_save_archive(ctx);
        }

        auto *eng = new M5MtpEngine();
        eng->ctx = ctx;
        eng->shared_target = owns_ctx ? nullptr : shared_target;
        eng->owns_ctx = owns_ctx;
        if (!eng->ps.init(ctx, false)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing required mistral5 mtp PSO");
            delete eng;
            if (owns_ctx) lamq_metal_destroy(ctx);
            return nullptr;
        }

        eng->dim = desc->dim;
        eng->heads = desc->heads;
        eng->head_dim = desc->head_dim;
        eng->index_heads = desc->index_heads;
        eng->index_dim = desc->index_dim;
        eng->index_topk = desc->index_topk;
        eng->experts = desc->experts;
        eng->top_k = desc->top_k;
        eng->latent = desc->latent;
        eng->expert_hidden = desc->expert_hidden;
        eng->fp8_kv = desc->fp8_kv != 0;
        eng->fp8_index = desc->fp8_index != 0;
        eng->expert_is_mxfp4 = desc->expert_is_mxfp4 != 0;
        eng->norm_eps = desc->norm_eps;
        eng->index_eps = desc->index_eps;

        eng->mtp_norm_e = wrap_view(ctx, desc->mtp_norm_e);
        eng->mtp_norm_h = wrap_view(ctx, desc->mtp_norm_h);
        eng->mtp_linear = wrap_lin(ctx, desc->mtp_linear);
        eng->mtp_norm = wrap_view(ctx, desc->mtp_norm);

        eng->attn_norm = wrap_view(ctx, desc->attn_norm);
        eng->dsa.wq = wrap_lin(ctx, desc->wq);
        eng->dsa.kv = wrap_lin(ctx, desc->kv);
        eng->dsa.wk = wrap_lin(ctx, desc->wk);
        eng->dsa.wv = wrap_lin(ctx, desc->wv);
        eng->dsa.wo = wrap_lin(ctx, desc->wo);
        eng->dsa.idx_kn_w = wrap_view(ctx, desc->idx_k_norm_w);
        eng->dsa.idx_kn_b = wrap_view(ctx, desc->idx_k_norm_b);
        eng->dsa.idx_qn_w = wrap_view(ctx, desc->idx_q_norm_w);
        eng->dsa.idx_qn_b = wrap_view(ctx, desc->idx_q_norm_b);
        eng->dsa.idx_wk = wrap_lin(ctx, desc->idx_wk);
        eng->dsa.idx_wq_b = wrap_lin(ctx, desc->idx_wq_b);
        eng->dsa.idx_weights_proj = wrap_view(ctx, desc->idx_weights_proj);

        eng->sc_pre_norm = wrap_view(ctx, desc->shortcut_pre_norm);
        eng->gate = wrap_lin(ctx, desc->gate);
        eng->router_biases = wrap_view(ctx, desc->router_biases);
        eng->down_proj = wrap_lin(ctx, desc->down_proj);
        eng->routed_norm = wrap_view(ctx, desc->routed_norm);
        eng->up_proj = wrap_lin(ctx, desc->up_proj);
        eng->ffn_norm = wrap_view(ctx, desc->ffn_norm);
        eng->sh_w1 = wrap_lin(ctx, desc->sh_w1);
        eng->sh_w2 = wrap_lin(ctx, desc->sh_w2);

        eng->expert_bank = ctx->wrap(desc->expert_bank, false, desc->expert_bank_file_backed);
        eng->fiber128_rtr2 = wrap_view(ctx, desc->fiber128_rtr2);
        eng->signs_768 = wrap_view(ctx, desc->signs_768);
        eng->signs_4096 = wrap_view(ctx, desc->signs_4096);

        eng->hot_embed_rows = desc->hot_embed_rows;
        eng->hot_embed_table = ctx->wrap(desc->hot_embed_table, false, desc->hot_embed_file_backed);
        eng->draft_vocab_size = desc->draft_vocab_size;
        eng->draft_head = wrap_lin(ctx, desc->draft_head);
        eng->full_lm_head = wrap_lin(ctx, desc->full_lm_head);

        eng->io_slot_bytes = lamq_align_up((size_t)8u * (size_t)eng->dim * 2u, 256u);
        eng->io_emb_off = 4096u;
        eng->io_hid_off = eng->io_emb_off + eng->io_slot_bytes;
        eng->io_hout_off = eng->io_hid_off + eng->io_slot_bytes;
        eng->c5_sval_shared_off = lamq_align_up(eng->io_hout_off + eng->io_slot_bytes, 256u);
        eng->c5_sid_shared_off = lamq_align_up(eng->c5_sval_shared_off + (size_t)8192u * 4u, 256u);
        size_t io_total = lamq_align_up(eng->c5_sid_shared_off + (size_t)8192u * 4u, 16384u);
        eng->host_io_buf = [ctx->device newBufferWithLength:io_total options:MTLResourceStorageModeShared];
        if (eng->host_io_buf) ctx->ensure_resident_static(eng->host_io_buf);
        ctx->flush_file_residency();
        return eng;
    }
}

extern "C" M5MtpEngine *m5_mtp_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5MtpDesc *desc,
    char *err_buf,
    size_t err_cap
) {
    return m5_mtp_create_shared(archive_path, common_metal_src, m5_metal_src, desc, nullptr, err_buf, err_cap);
}

extern "C" void m5_mtp_destroy(M5MtpEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->shared_target) {
            m5_target_wait_pending_commit(eng->shared_target);
        }
        LamqMetalContext *ctx = eng->ctx;
        const bool owns_ctx = eng->owns_ctx;
        if (ctx) {
            if (eng->host_io_buf) ctx->remove_resident_static(eng->host_io_buf);
            if (eng->sparse_buf) ctx->remove_resident_static(eng->sparse_buf);
            if (eng->logits_scratch) ctx->remove_resident_static(eng->logits_scratch);
            if (eng->active_rows_buf) ctx->remove_resident_static(eng->active_rows_buf);
            if (!owns_ctx) ctx->flush_static_residency();
        }
        delete eng;
        if (owns_ctx) lamq_metal_destroy(ctx);
    }
}

extern "C" void m5_mtp_invalidate_cache(M5MtpEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool { eng->ctx->clear_dynamic_maps(); }
}

extern "C" void m5_mtp_suspend_residency(M5MtpEngine *eng) {
    if (!eng || !eng->ctx) return;
    if (eng->shared_target) {
        // Wait for outstanding target commits before releasing shared dynamic wrappers.
        m5_target_suspend_residency(eng->shared_target);
        return;
    }
    @autoreleasepool { eng->ctx->suspend_residency(); }
}

void m5_set_file_residency(LamqMetalContext *ctx, bool resident) {
    if (!ctx || ctx->res_file_requested == resident || !ctx->res_file_obj) return;
    if (@available(macOS 26.0, *)) {
        if (resident) {
            ctx->res_file_dirty = true;
            ctx->flush_file_residency();
        } else {
            // Keep the no-copy buffers and allocation list. Only release the wire
            // request. A second suspension or destruction must not request it again.
            id<MTLResidencySet> files = (id<MTLResidencySet>)ctx->res_file_obj;
            [(id<MTL4CommandQueue>)ctx->queue4_obj removeResidencySet:files];
            [files endResidency];
            ctx->res_file_requested = false;
        }
    }
}

extern "C" void m5_mtp_release_file_residency(M5MtpEngine *eng) {
    if (!eng) return;
    if (eng->shared_target) m5_target_wait_pending_commit(eng->shared_target);
    m5_set_file_residency(eng->ctx, false);
}

extern "C" double m5_mtp_last_gpu_ms(const M5MtpEngine *eng) {
    return eng ? eng->last_gpu_ms : 0.0;
}

extern "C" int m5_mtp_set_active_rows(
    M5MtpEngine *eng,
    const uint32_t *rows,
    uint32_t count
) {
    if (!eng || !eng->ctx) return -1;
    @autoreleasepool {
        if (count == 0u || !rows) {
            eng->active_rows_len = 0u;
            return 0;
        }
        if (eng->full_lm_head.kind != M5_LIN_CERT5P1 || eng->full_lm_head.M == 0u) {
            eng->active_rows_len = 0u;
            return -2;
        }
        LamqMetalContext *ctx = eng->ctx;
        if (!eng->active_rows_buf || count > eng->active_rows_cap) {
            if (eng->active_rows_buf) ctx->remove_resident_static(eng->active_rows_buf);
            uint32_t cap = std::max(count, 131072u);
            size_t nbytes = lamq_align_up((size_t)cap * sizeof(uint32_t), 16384u);
            eng->active_rows_buf = [ctx->device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
            if (!eng->active_rows_buf) {
                eng->active_rows_cap = 0u;
                eng->active_rows_len = 0u;
                return -3;
            }
            eng->active_rows_cap = (uint32_t)(nbytes / sizeof(uint32_t));
            ctx->ensure_resident_static(eng->active_rows_buf);
        }
        uint32_t *dst = (uint32_t *)[eng->active_rows_buf contents];
        const uint32_t lim = eng->full_lm_head.M;
        uint32_t out_n = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (rows[i] < lim) dst[out_n++] = rows[i];
        }
        eng->active_rows_len = out_n;
        return 0;
    }
}

// Exact CPU compact Cert5p1 survivor sampler & Leviathan verifier (<5 us, 0 extra GPU CBs!)
struct C5CandItem {
    uint32_t id;
    float logit;
    float prob;
};

static bool c5_build_dist_and_sample_row(
    const float *surv_vals,
    const uint32_t *surv_ids,
    uint32_t cnt,
    const LamqSampleCfg &cfg,
    float u_val,
    std::vector<C5CandItem> &kept,
    uint32_t *out_tok,
    float *out_prob
) {
    kept.clear();
    if (cnt == 0u) return false;
    float row_max = -1e30f;
    uint32_t best_id = surv_ids[0];
    for (uint32_t i = 0; i < cnt; ++i) {
        const float v = surv_vals[i];
        const uint32_t id = surv_ids[i];
        if (v > row_max || (v == row_max && id < best_id)) {
            row_max = v;
            best_id = id;
        }
    }
    if (cfg.temp <= 0.0f) {
        kept.push_back({best_id, row_max, 1.0f});
        if (out_tok) *out_tok = best_id;
        if (out_prob) *out_prob = 1.0f;
        return true;
    }
    const float inv_t = 1.0f / cfg.temp;
    const float log_min_p = (cfg.min_p > 0.0f) ? logf(cfg.min_p) : -1e30f;
    kept.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        const float sc = (surv_vals[i] - row_max) * inv_t;
        if (sc >= log_min_p) {
            kept.push_back({surv_ids[i], surv_vals[i], expf(sc)});
        }
    }
    if (kept.empty()) {
        kept.push_back({best_id, row_max, 1.0f});
    }
    const bool do_tk = (cfg.top_k > 0u && cfg.top_k < cfg.V && kept.size() > cfg.top_k);
    const bool do_tp = (cfg.top_p < 1.0f && kept.size() > 1u);
    if (do_tk || do_tp) {
        std::sort(kept.begin(), kept.end(), [](const C5CandItem &a, const C5CandItem &b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
        });
        if (do_tk) kept.resize(cfg.top_k);
        if (do_tp) {
            double z_all = 0.0;
            for (const auto &it : kept) z_all += (double)it.prob;
            const double p_cut = (double)cfg.top_p * z_all;
            const bool incl = (cfg.flags & 1u) != 0u;
            double cs = 0.0;
            size_t keep_n = 1;
            for (size_t i = 0; i < kept.size(); ++i) {
                if (i > 0) {
                    if (incl ? (cs >= p_cut) : (cs > p_cut)) break;
                }
                cs += (double)kept[i].prob;
                keep_n = i + 1;
            }
            kept.resize(keep_n);
        }
    }
    // Sort by token ID ascending so CDF draw order matches GPU left-to-right scan 0..V-1
    std::sort(kept.begin(), kept.end(), [](const C5CandItem &a, const C5CandItem &b) {
        return a.id < b.id;
    });
    double z_sum = 0.0;
    for (const auto &it : kept) z_sum += (double)it.prob;
    const float inv_z = (float)(1.0 / std::max(z_sum, 1e-30));
    for (auto &it : kept) it.prob *= inv_z;

    const float u_clamped = std::min(std::max(u_val, 0.0f), 0.99999994f);
    double acc = 0.0;
    size_t chosen = kept.size() - 1;
    for (size_t i = 0; i < kept.size(); ++i) {
        acc += (double)kept[i].prob;
        if (acc >= (double)u_clamped) {
            chosen = i;
            break;
        }
    }
    if (out_tok) *out_tok = kept[chosen].id;
    if (out_prob) *out_prob = kept[chosen].prob;
    return true;
}

extern "C" int m5_mtp_kv_only_step(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
) {
    if (!eng || T < 1u || T > 8u || !cache || !eng->host_io_buf) return -1;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        const size_t io_nbytes = (size_t)T * (size_t)eng->dim * 2u;
        if (!hid_bf16.ptr || io_nbytes > eng->io_slot_bytes) return -2;
        uint8_t *io_base = (uint8_t *)[eng->host_io_buf contents];
        bool gather_hot = (use_hot_embed != 0 && token_ids != nullptr && eng->hot_embed_table.buf != nil);
        if (gather_hot) {
            for (uint32_t t = 0; t < T; ++t) {
                if (token_ids[t] >= eng->hot_embed_rows) { gather_hot = false; break; }
            }
        }
        LamqBufRef b_emb{nil, 0, 0};
        if (gather_hot) {
            m5_set_file_residency(ctx, true);
            memcpy(io_base + 320u, token_ids, (size_t)T * sizeof(uint32_t));
        } else {
            if (!emb_bf16.ptr) return -2;
            memcpy(io_base + eng->io_emb_off, (const void *)(uintptr_t)emb_bf16.ptr, io_nbytes);
            b_emb = {eng->host_io_buf, (NSUInteger)eng->io_emb_off, (NSUInteger)io_nbytes};
        }
        memcpy(io_base + eng->io_hid_off, (const void *)(uintptr_t)hid_bf16.ptr, io_nbytes);
        LamqBufRef b_hid{eng->host_io_buf, (NSUInteger)eng->io_hid_off, (NSUInteger)io_nbytes};
        LamqBufRef ck = wrap_view(ctx, cache->k, true);
        LamqBufRef cks = wrap_view(ctx, cache->k_scale, true);
        LamqBufRef cv = wrap_view(ctx, cache->v, true);
        LamqBufRef cvs = wrap_view(ctx, cache->v_scale, true);
        LamqBufRef cik = wrap_view(ctx, cache->ik, true);
        LamqBufRef ciks = wrap_view(ctx, cache->ik_scale, true);
        if (!ck.buf || !cv.buf || !cik.buf || !ciks.buf) return -2;

        const uint32_t D = eng->dim;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(off, 256u);
            off = r + bytes;
            return r;
        };
        NSUInteger pair_off = alloc((size_t)T * 2u * D * 2u);
        NSUInteger x_off    = alloc((size_t)T * D * 2u);
        NSUInteger ax_off   = alloc((size_t)T * D * 2u);
        size_t rot_sz = (size_t)4u * T * std::max(2u * D, 4096u) * 4u;
        DsaScratchLayout sl{};
        sl.kv_off     = alloc((size_t)T * 2u * eng->head_dim * 2u);
        sl.ik_raw_off = alloc((size_t)T * eng->index_dim * 2u);
        sl.ik_nrm_off = alloc((size_t)T * eng->index_dim * 2u);
        sl.rot_off    = alloc(rot_sz);
        sl.rot_off_b  = alloc(rot_sz);
        sl.rot_off_c  = alloc(rot_sz);

        id<MTLBuffer> scratch = ctx->ensure_scratch(off);
        if (!scratch) return -3;

        static const int mtp_mtl4_env = []() {
            const char *e = getenv("LAMQ_M5_MTP_MTL4");
            if (!e) return -1;
            return (e[0] == '1') ? 1 : 0;
        }();
        const bool mtp_use_mtl4 = (mtp_mtl4_env >= 0) ? (mtp_mtl4_env == 1) : (!eng->owns_ctx);
        if (eng->shared_target) m5_target_poll_pending_commit(eng->shared_target);
        LamqMtl4Pass pass;
        const bool keep_aux_uniforms = (mtp_use_mtl4 && eng->shared_target && m5_target_has_pending_commit(eng->shared_target));
        const bool begun = keep_aux_uniforms ? pass.begin_chained(ctx, 0, true) : pass.begin(ctx, mtp_use_mtl4);
        if (!begun) return -5;
        M5Enc enc{&pass, nil, true};

        id<MTLBuffer> emb_b = b_emb.buf;
        NSUInteger emb_o = b_emb.offset;
        if (gather_hot) {
            enc.set_pso(eng->ps.p_embed_gather);
            enc.set_buf(0, eng->hot_embed_table);
            enc.set_buf(1, eng->host_io_buf, 320u);
            enc.set_buf(2, eng->host_io_buf, eng->io_emb_off);
            enc.set_bytes(3, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
            emb_b = eng->host_io_buf;
            emb_o = eng->io_emb_off;
        }

        // 1. concat(rmsnorm(emb), rmsnorm(hid)) -> pair [T, 2*D]
        {
            M5NormParams np{D, eng->norm_eps};
            enc.set_pso(eng->ps.p_mtp_concat_norm);
            enc.set_buf(0, emb_b, emb_o);
            enc.set_buf(1, b_hid);
            enc.set_buf(2, eng->mtp_norm_e);
            enc.set_buf(3, eng->mtp_norm_h);
            enc.set_buf(4, scratch, pair_off);
            enc.set_bytes(5, &np, sizeof(np));
            enc.dispatch(MTLSizeMake(2u * T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }
        // 2. mtp_linear(pair) -> x [T, D]
        enc_linear_bf16(enc, eng->ps, T, eng->mtp_linear, scratch, pair_off, scratch, x_off, scratch, sl.rot_off);
        enc.barrier();
        // 3. attention_norm(x) -> ax [T, D]
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->attn_norm, scratch, ax_off);
        enc.barrier();
        // 4. KV + indexer key append only
        enc_dsa_block(
            enc, eng->ps, T, pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
            eng->fp8_kv, eng->index_eps, eng->dsa, scratch, ax_off,
            ck, cks, cv, cvs, cik, ciks, scratch, sl, nil, nil, 0, true
        );

        int rc = pass.commit_and_wait();
        if (rc != 0) return -10;
        eng->last_gpu_ms = ctx->last_gpu_ms;
        return 0;
    }
}

static int m5_mtp_step_impl(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  last_only,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache,
    LamqPtrView h_out_bf16,
    int32_t  score_mode,
    LamqPtrView out_logits_f32,
    uint32_t *out_top2_ids,
    float    *out_top2_probs,
    uint32_t n_lookup_cands,
    const uint32_t *lookup_cand_ids,
    float    lookup_inv_temp,
    float    *out_lookup_stats,
    float    cert_log_margin
) {
    if (!eng || T < 1u || T > 8u || !cache || !eng->host_io_buf) return -1;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        m5_set_file_residency(ctx, true);
        const bool is_last_only = (last_only != 0 && T > 1u);
        const uint32_t T_q = is_last_only ? 1u : T;
        const uint32_t pos_q = is_last_only ? (pos + T - 1u) : pos;
        const uint32_t D = eng->dim;
        const size_t io_in_nbytes = (size_t)T * (size_t)D * 2u;
        const size_t io_out_nbytes = (size_t)T_q * (size_t)D * 2u;
        if (io_in_nbytes > eng->io_slot_bytes) return -2;
        uint8_t *io_base = (uint8_t *)[eng->host_io_buf contents];
        bool gather_hot = (use_hot_embed != 0 && token_ids != nullptr && eng->hot_embed_table.buf != nil);
        if (gather_hot) {
            for (uint32_t t = 0u; t < T; ++t) {
                if (token_ids[t] >= eng->hot_embed_rows) { gather_hot = false; break; }
            }
        }
        LamqBufRef b_emb{nil, 0, 0};
        if (gather_hot) {
            memcpy(io_base + 320u, token_ids, (size_t)T * sizeof(uint32_t));
        } else {
            if (!emb_bf16.ptr) return -2;
            memcpy(io_base + eng->io_emb_off, (const void *)(uintptr_t)emb_bf16.ptr, io_in_nbytes);
            b_emb = {eng->host_io_buf, (NSUInteger)eng->io_emb_off, (NSUInteger)io_in_nbytes};
        }
        // hid_bf16.ptr == 0 reuses previous step's h_out already sitting in host_io_buf (0 MLX syncs in draft chain!)
        if (hid_bf16.ptr != 0) {
            memcpy(io_base + eng->io_hid_off, (const void *)(uintptr_t)hid_bf16.ptr, io_in_nbytes);
        } else {
            if (is_last_only) return -2;
            memcpy(io_base + eng->io_hid_off, io_base + eng->io_hout_off, io_in_nbytes);
        }
        LamqBufRef b_hid{eng->host_io_buf, (NSUInteger)eng->io_hid_off, (NSUInteger)io_in_nbytes};
        LamqBufRef b_hout{eng->host_io_buf, (NSUInteger)eng->io_hout_off, (NSUInteger)io_out_nbytes};
        LamqBufRef ck = wrap_view(ctx, cache->k, true);
        LamqBufRef cks = wrap_view(ctx, cache->k_scale, true);
        LamqBufRef cv = wrap_view(ctx, cache->v, true);
        LamqBufRef cvs = wrap_view(ctx, cache->v_scale, true);
        LamqBufRef cik = wrap_view(ctx, cache->ik, true);
        LamqBufRef ciks = wrap_view(ctx, cache->ik_scale, true);
        if (!ck.buf || !cv.buf || !cik.buf || !ciks.buf) return -2;

        LamqBufRef b_logits_out{nil, 0, 0};
        if (score_mode == 2) {
            b_logits_out = ctx->wrap_fresh(out_logits_f32, true);
            if (!b_logits_out.buf) return -2;
        }

        const uint32_t routes = T_q * eng->top_k;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(off, 256u);
            off = r + bytes;
            return r;
        };
        NSUInteger emb_tmp_off  = alloc((size_t)T * D * 2u);
        NSUInteger pair_off     = alloc((size_t)T * 2u * D * 2u);
        NSUInteger x_off        = alloc((size_t)T * D * 2u);
        NSUInteger sc_off       = alloc((size_t)T_q * D * 2u);
        NSUInteger ax_off       = alloc((size_t)T * D * 2u);
        NSUInteger attn_out_off = alloc((size_t)T_q * D * 2u);
        NSUInteger fx_off       = alloc((size_t)T_q * D * 2u);
        NSUInteger sh_mid_off   = alloc((size_t)T_q * eng->expert_hidden * 2u);
        NSUInteger sh_out_off   = alloc((size_t)T_q * D * 2u);
        NSUInteger gate_lg_off  = alloc((size_t)T_q * eng->experts * 4u);
        NSUInteger ids_off      = alloc((size_t)routes * 4u);
        NSUInteger wts_off      = alloc((size_t)routes * 4u);
        NSUInteger lat_off      = alloc((size_t)T_q * eng->latent * 2u);
        NSUInteger z1_off       = alloc((size_t)T_q * eng->latent * 2u);
        NSUInteger moe_h_off    = alloc((size_t)routes * eng->expert_hidden * 2u);
        NSUInteger z2_off       = alloc((size_t)routes * eng->expert_hidden * 2u);
        NSUInteger moe_y_off    = alloc((size_t)routes * eng->latent * 2u);
        NSUInteger moe_z_off    = alloc((size_t)T_q * eng->latent * 2u);
        NSUInteger routed_off   = alloc((size_t)T_q * D * 2u);

        const NSUInteger x_q_off  = x_off  + (is_last_only ? (NSUInteger)(T - 1u) * D * 2u : 0u);
        const NSUInteger ax_q_off = ax_off + (is_last_only ? (NSUInteger)(T - 1u) * D * 2u : 0u);

        size_t rot_sz = (size_t)4u * T * std::max(2u * D, 4096u) * 4u;
        DsaScratchLayout sl{};
        sl.q_off        = alloc((size_t)T_q * eng->heads * eng->head_dim * 2u);
        sl.kv_off       = alloc((size_t)T * 2u * eng->head_dim * 2u);
        sl.ik_raw_off   = alloc((size_t)T * eng->index_dim * 2u);
        sl.ik_nrm_off   = alloc((size_t)T * eng->index_dim * 2u);
        sl.iq_in_off    = alloc((size_t)T_q * D * 2u);
        sl.iq_off       = alloc((size_t)T_q * eng->index_heads * eng->index_dim * 2u);
        sl.iw_off       = alloc((size_t)T_q * eng->index_heads * 4u);
        sl.mqa_out_off  = alloc((size_t)T_q * eng->heads * eng->head_dim * 2u);
        sl.mqa_part_off = alloc((size_t)T_q * 8u * eng->heads * eng->head_dim * 4u);
        sl.mqa_stat_off = alloc((size_t)T_q * 8u * eng->heads * 2u * 4u);
        sl.rot_off      = alloc(rot_sz);
        sl.rot_off_b    = alloc(rot_sz);
        sl.rot_off_c    = alloc(rot_sz);
        NSUInteger rot_off_d = alloc(rot_sz);
        sl.idx_ids_off  = alloc((size_t)T_q * eng->index_topk * 4u);
        constexpr uint32_t kMtpC5CandCap = 8192u;
        const uint32_t c5_n_tgs = (eng->draft_vocab_size + 31u) / 32u;
        const uint32_t hi5_max_v = std::max(eng->draft_vocab_size, eng->full_lm_head.M);
        const uint32_t hi5_max_chunks = (hi5_max_v + 31u) / 32u;
        NSUInteger c5_f16_off     = alloc((size_t)T_q * D * 2u);
        NSUInteger c5_norm_off    = alloc((size_t)T_q * 4u);
        NSUInteger c5_thresh_off  = alloc((size_t)T_q * 4u);
        NSUInteger c5_cand_off    = alloc((size_t)kMtpC5CandCap * 8u);
        NSUInteger c5_cand_ub_off = alloc((size_t)kMtpC5CandCap * 8u * 4u);
        NSUInteger c5_sval_off    = alloc((size_t)kMtpC5CandCap * 4u);
        NSUInteger c5_sid_off     = alloc((size_t)kMtpC5CandCap * 4u);
        NSUInteger c5_zpart_off   = alloc((size_t)std::max(1u, c5_n_tgs) * 4u);
        NSUInteger hi5_chunks_off = alloc((size_t)std::max(1u, hi5_max_chunks) * 24u);

        id<MTLBuffer> scratch = ctx->ensure_scratch(off);
        if (!scratch) return -3;

        const uint32_t n_keys = pos + T;
        id<MTLBuffer> sparse_buf = nil;
        if (n_keys > eng->index_topk) {
            sparse_buf = eng->ensure_sparse(sparse_scratch_needed(T_q, n_keys, eng->index_topk));
            if (!sparse_buf) return -3;
        }
        const bool is_sparse = (n_keys > eng->index_topk && sparse_buf != nil);

        uint32_t *io_cands = (uint32_t *)(io_base + 16);
        uint32_t *io_top2_ids = (uint32_t *)(io_base + 64);
        float    *io_top2_probs = (float *)(io_base + 128);
        float    *io_lu_stats = (float *)(io_base + 256);
        uint32_t n_lu = std::min(n_lookup_cands, 8u);
        if (n_lu > 0u && lookup_cand_ids) {
            memcpy(io_cands, lookup_cand_ids, n_lu * sizeof(uint32_t));
        }

        static const bool allow_mtp_hi5_draft = []() {
            const char *e = getenv("LAMQ_M5_MTP_HI5_DRAFT");
            return !(e && e[0] == '0');
        }();
        const bool has_active_hi5 = (
            eng->active_rows_len > 0u
            && eng->active_rows_buf != nil
            && eng->full_lm_head.kind == M5_LIN_CERT5P1
        );
        const WrappedLin &dh_hi5 = has_active_hi5 ? eng->full_lm_head : eng->draft_head;
        const uint32_t hi5_n_act = has_active_hi5 ? eng->active_rows_len : dh_hi5.M;
        const bool use_hi5_draft = (
            allow_mtp_hi5_draft
            && score_mode == 1
            && T_q == 1u
            && dh_hi5.kind == M5_LIN_CERT5P1
            && (has_active_hi5 || dh_hi5.M >= 65536u)
            && hi5_n_act > 0u
            && (dh_hi5.K & 1023u) == 0u
            && eng->ps.p_hi5_idx_chunk != nil
            && eng->ps.p_hi5_idx_reduce_top2 != nil
            && eng->ps.p_cert5p1_f16_norm != nil
            && (n_lu == 0u || fabsf(lookup_inv_temp - 1.0f) < 1e-6f)
        );

        id<MTLBuffer> lg_buf = nil;
        NSUInteger lg_off = 0;
        if (score_mode == 2) {
            lg_buf = b_logits_out.buf;
            lg_off = b_logits_out.offset;
        } else if (!use_hi5_draft && (score_mode == 1 || score_mode == 3) && eng->draft_head.kind != M5_LIN_NONE) {
            lg_buf = eng->ensure_logits_scratch((size_t)T_q * eng->draft_vocab_size * 4u);
            if (!lg_buf) return -3;
        }

        static const int mtp_mtl4_env = []() {
            const char *e = getenv("LAMQ_M5_MTP_MTL4");
            if (!e) return -1;
            return (e[0] == '1') ? 1 : 0;
        }();
        const bool mtp_use_mtl4 = (mtp_mtl4_env >= 0) ? (mtp_mtl4_env == 1) : (!eng->owns_ctx);
        if (eng->shared_target) m5_target_poll_pending_commit(eng->shared_target);
        LamqMtl4Pass pass;
        const bool keep_aux_uniforms = (mtp_use_mtl4 && eng->shared_target && m5_target_has_pending_commit(eng->shared_target));
        const bool begun = keep_aux_uniforms ? pass.begin_chained(ctx, 0, true) : pass.begin(ctx, mtp_use_mtl4);
        if (!begun) return -5;
        M5Enc enc{&pass, nil, true};

        // 0. Optional GPU HotEmbedCache lookup (all T rows)
        id<MTLBuffer> emb_b = b_emb.buf;
        NSUInteger emb_o = b_emb.offset;
        if (gather_hot) {
            enc.set_pso(eng->ps.p_embed_gather);
            enc.set_buf(0, eng->hot_embed_table);
            enc.set_buf(1, eng->host_io_buf, 320u);
            enc.set_buf(2, scratch, emb_tmp_off);
            enc.set_bytes(3, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
            emb_b = scratch;
            emb_o = emb_tmp_off;
        }

        // 1. Entry: concat(rmsnorm(emb), rmsnorm(hid)) -> mtp_linear -> x (all T rows)
        {
            M5NormParams np{D, eng->norm_eps};
            enc.set_pso(eng->ps.p_mtp_concat_norm);
            enc.set_buf(0, emb_b, emb_o);
            enc.set_buf(1, b_hid);
            enc.set_buf(2, eng->mtp_norm_e);
            enc.set_buf(3, eng->mtp_norm_h);
            enc.set_buf(4, scratch, pair_off);
            enc.set_bytes(5, &np, sizeof(np));
            enc.dispatch(MTLSizeMake(2u * T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }
        enc_linear_bf16(enc, eng->ps, T, eng->mtp_linear, scratch, pair_off, scratch, x_off, scratch, sl.rot_off);
        enc.barrier();

        // 2. CONCURRENT pre-norms: sc_pre_norm(x_q) || attn_norm(x)
        enc_rmsnorm(enc, eng->ps, T_q, D, eng->norm_eps, scratch, x_q_off, eng->sc_pre_norm, scratch, sc_off);
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->attn_norm, scratch, ax_off);
        enc.barrier();

        // 3. CONCURRENT Wave A: MoE(gate || down_proj on T_q) || DSA(kv/wk+wv & idx_wk on T; wq/idx_qn/iw on T_q)
        const DsaWeights &dw = eng->dsa;
        const bool fused_kv = (dw.kv.kind != M5_LIN_NONE);
        {
            bool any_rot = false;
            if (lin_needs_rot(eng->down_proj)) { enc_linear_rot_only(enc, eng->ps, T_q, eng->down_proj, scratch, sc_off, scratch, sl.rot_off); any_rot = true; }
            if (fused_kv) {
                if (lin_needs_rot(dw.kv))     { enc_linear_rot_only(enc, eng->ps, T, dw.kv, scratch, ax_off, scratch, sl.rot_off_b); any_rot = true; }
                if (lin_needs_rot(dw.idx_wk)) { enc_linear_rot_only(enc, eng->ps, T, dw.idx_wk, scratch, ax_off, scratch, sl.rot_off_c); any_rot = true; }
                if (lin_needs_rot(dw.wq))     { enc_linear_rot_only(enc, eng->ps, T_q, dw.wq, scratch, ax_q_off, scratch, rot_off_d); any_rot = true; }
            } else {
                if (lin_needs_rot(dw.wk))     { enc_linear_rot_only(enc, eng->ps, T, dw.wk, scratch, ax_off, scratch, sl.rot_off_b); any_rot = true; }
                if (lin_needs_rot(dw.wv))     { enc_linear_rot_only(enc, eng->ps, T, dw.wv, scratch, ax_off, scratch, sl.rot_off_c); any_rot = true; }
                if (lin_needs_rot(dw.idx_wk)) { enc_linear_rot_only(enc, eng->ps, T, dw.idx_wk, scratch, ax_off, scratch, rot_off_d); any_rot = true; }
            }
            if (any_rot) enc.barrier();

            if (!lin_needs_rot(eng->gate)) {
                enc_linear_body_f32(enc, eng->ps, T_q, eng->gate, scratch, sc_off, scratch, gate_lg_off, scratch, sl.rot_off);
            }
            enc_linear_body_bf16(enc, eng->ps, T_q, eng->down_proj, scratch, sc_off, scratch, lat_off, scratch, sl.rot_off);
            if (fused_kv) {
                enc_linear_body_bf16(enc, eng->ps, T, dw.kv, scratch, ax_off, scratch, sl.kv_off, scratch, sl.rot_off_b);
                enc_linear_body_bf16(enc, eng->ps, T, dw.idx_wk, scratch, ax_off, scratch, sl.ik_raw_off, scratch, sl.rot_off_c);
                enc_linear_body_bf16(enc, eng->ps, T_q, dw.wq, scratch, ax_q_off, scratch, sl.q_off, scratch, rot_off_d);
            } else {
                enc_linear_body_bf16(enc, eng->ps, T, dw.wk, scratch, ax_off, scratch, sl.kv_off, scratch, sl.rot_off_b);
                enc_linear_body_bf16(enc, eng->ps, T, dw.wv, scratch, ax_off, scratch, sl.kv_off + (NSUInteger)T * eng->head_dim * 2u, scratch, sl.rot_off_c);
                enc_linear_body_bf16(enc, eng->ps, T, dw.idx_wk, scratch, ax_off, scratch, sl.ik_raw_off, scratch, rot_off_d);
            }
            if (is_sparse) {
                enc_layernorm(enc, eng->ps, T_q, D, eng->index_eps, scratch, ax_q_off, dw.idx_qn_w, dw.idx_qn_b, scratch, sl.iq_in_off);
                WrappedLin wp;
                wp.kind = M5_LIN_BF16;
                wp.M = eng->index_heads;
                wp.K = D;
                wp.b0 = dw.idx_weights_proj;
                float w_scale = 1.0f / std::sqrt((float)(eng->index_dim * eng->index_heads));
                enc_linear_body_f32(enc, eng->ps, T_q, wp, scratch, ax_q_off, scratch, sl.iw_off, scratch, sl.rot_off, w_scale);
            }
            enc.barrier();
            if (lin_needs_rot(eng->gate)) {
                enc_linear_f32(enc, eng->ps, T_q, eng->gate, scratch, sc_off, scratch, gate_lg_off, scratch, sl.rot_off);
                enc.barrier();
            }
        }

        // 4. CONCURRENT Wave B: MoE(route_512 || qrot768 on T_q) || DSA(K/V pack & idx_k_norm on T; unfused wq & sparse idx_wq_b on T_q)
        {
            enc.set_pso(eng->ps.p_route_512);
            enc.set_buf(0, scratch, gate_lg_off);
            enc.set_buf(1, eng->router_biases);
            enc.set_buf(2, scratch, ids_off);
            enc.set_buf(3, scratch, wts_off);
            enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(32, 1, 1));

            if (eng->expert_is_mxfp4) {
                uint32_t nb1 = T_q * (eng->latent / 32u);
                enc.set_pso(eng->ps.p_fp8_round_32);
                enc.set_buf(0, scratch, lat_off);
                enc.set_buf(1, scratch, z1_off);
                enc.set_bytes(2, &nb1, sizeof(nb1));
                enc.dispatch(MTLSizeMake((nb1 + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_qrot768);
                enc.set_buf(0, scratch, lat_off);
                enc.set_buf(1, eng->signs_768);
                enc.set_buf(2, scratch, z1_off);
                enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(64, 1, 1));
            }

            if (fused_kv) {
                M5AppendParams pk{T, eng->head_dim, pos, 2u * eng->head_dim, 0u};
                M5AppendParams pv{T, eng->head_dim, pos, 2u * eng->head_dim, eng->head_dim};
                if (eng->fp8_kv) {
                    enc.set_pso(eng->ps.p_pack_fp8_append);
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, ck); enc.set_buf(2, cks);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, cv); enc.set_buf(2, cvs);
                    enc.set_bytes(3, &pv, sizeof(pv));
                    enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    enc.set_pso(eng->ps.p_bf16_append);
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, ck); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, cv); enc.set_bytes(2, &pv, sizeof(pv));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                }
            } else {
                M5AppendParams pk{T, eng->head_dim, pos, eng->head_dim, 0u};
                if (eng->fp8_kv) {
                    enc.set_pso(eng->ps.p_pack_fp8_append);
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, ck); enc.set_buf(2, cks);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                    enc.set_buf(0, scratch, sl.kv_off + (NSUInteger)T * eng->head_dim * 2u); enc.set_buf(1, cv); enc.set_buf(2, cvs);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    enc.set_pso(eng->ps.p_bf16_append);
                    enc.set_buf(0, scratch, sl.kv_off); enc.set_buf(1, ck); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.set_buf(0, scratch, sl.kv_off + (NSUInteger)T * eng->head_dim * 2u); enc.set_buf(1, cv); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                }
                enc_linear_bf16(enc, eng->ps, T_q, dw.wq, scratch, ax_q_off, scratch, sl.q_off, scratch, sl.rot_off_b);
            }
            enc_layernorm(enc, eng->ps, T, eng->index_dim, eng->index_eps, scratch, sl.ik_raw_off, dw.idx_kn_w, dw.idx_kn_b, scratch, sl.ik_nrm_off);
            if (is_sparse) {
                enc_linear_bf16(enc, eng->ps, T_q, dw.idx_wq_b, scratch, sl.iq_in_off, scratch, sl.iq_off, scratch, sl.rot_off);
            }
            enc.barrier();
        }

        // 5. CONCURRENT MoE(rtr2_w1 -> qhad4096 -> rtr2_w2 -> wsum_norm -> up_proj on T_q) || DSA(cik on T; sparse/MQA/wo/x+=attn on T_q)
        uint32_t est = is_sparse ? eng->index_topk : n_keys;
        uint32_t splits = (est >= 512u) ? ((T_q <= 2u) ? 8u : 4u) : 1u;
        M5MqaParams mp{pos_q, T_q, eng->index_topk, is_sparse ? 1u : 0u, splits};
        M5AppendParams pik{T, eng->index_dim, pos, eng->index_dim, 0u};

        if (!is_sparse) {
            // Wave C: expert_w1 (rtr2 or mxfp4) || pack cik (T) || MQA (T_q)
            if (eng->expert_is_mxfp4) {
                enc.set_pso(eng->ps.p_mxfp4_w1);
                enc.set_buf(0, scratch, z1_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, scratch, moe_h_off);
                enc.set_bytes(4, &eng->top_k, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(64u, routes, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_rtr2_w1);
                enc.set_buf(0, scratch, z1_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, eng->fiber128_rtr2);
                enc.set_buf(4, scratch, moe_h_off);
                enc.set_bytes(5, &eng->top_k, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(64u, routes, 1), MTLSizeMake(256, 1, 1));
            }

            enc.set_pso(eng->ps.p_pack_fp8_append);
            enc.set_buf(0, scratch, sl.ik_nrm_off); enc.set_buf(1, cik); enc.set_buf(2, ciks);
            enc.set_bytes(3, &pik, sizeof(pik));
            enc.dispatch(MTLSizeMake(T * (eng->index_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));

            if (splits == 1u) {
                enc.set_pso(eng->fp8_kv ? eng->ps.p_mqa_fp8_s1 : eng->ps.p_mqa_bf16_s1);
                enc.set_buf(0, scratch, sl.q_off);
                enc.set_buf(1, ck); enc.set_buf(2, eng->fp8_kv ? cks : ck);
                enc.set_buf(3, cv); enc.set_buf(4, eng->fp8_kv ? cvs : cv);
                enc.set_buf(5, scratch, sl.idx_ids_off);
                enc.set_buf(6, scratch, sl.mqa_out_off);
                enc.set_buf(7, scratch, sl.mqa_stat_off);
                enc.set_bytes(8, &mp, sizeof(mp));
                enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(512, 1, 1));
            } else {
                enc.set_pso(eng->fp8_kv ? eng->ps.p_mqa_fp8_sk : eng->ps.p_mqa_bf16_sk);
                enc.set_buf(0, scratch, sl.q_off);
                enc.set_buf(1, ck); enc.set_buf(2, eng->fp8_kv ? cks : ck);
                enc.set_buf(3, cv); enc.set_buf(4, eng->fp8_kv ? cvs : cv);
                enc.set_buf(5, scratch, sl.idx_ids_off);
                enc.set_buf(6, scratch, sl.mqa_part_off);
                enc.set_buf(7, scratch, sl.mqa_stat_off);
                enc.set_bytes(8, &mp, sizeof(mp));
                enc.dispatch(MTLSizeMake(T_q, splits, 1), MTLSizeMake(512, 1, 1));
            }
            enc.barrier();

            // Wave D: qhad4096 / fp8_round_32 || (mqa_reduce if splits > 1)
            if (eng->expert_is_mxfp4) {
                uint32_t nb2 = routes * (eng->expert_hidden / 32u);
                enc.set_pso(eng->ps.p_fp8_round_32);
                enc.set_buf(0, scratch, moe_h_off);
                enc.set_buf(1, scratch, z2_off);
                enc.set_bytes(2, &nb2, sizeof(nb2));
                enc.dispatch(MTLSizeMake((nb2 + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_qhad4096);
                enc.set_buf(0, scratch, moe_h_off);
                enc.set_buf(1, eng->signs_4096);
                enc.set_buf(2, scratch, z2_off);
                enc.dispatch(MTLSizeMake(routes, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (splits > 1u) {
                enc.set_pso(eng->ps.p_mqa_reduce);
                enc.set_buf(0, scratch, sl.mqa_part_off);
                enc.set_buf(1, scratch, sl.mqa_stat_off);
                enc.set_buf(2, scratch, sl.mqa_out_off);
                enc.set_bytes(3, &splits, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T_q * 4u, 1, 1), MTLSizeMake(128, 1, 1));
            }
            enc.barrier();

            // Wave E: expert_w2 (rtr2 or mxfp4) || dsa.wo
            if (eng->expert_is_mxfp4) {
                enc.set_pso(eng->ps.p_mxfp4_w2);
                enc.set_buf(0, scratch, z2_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, scratch, moe_y_off);
                enc.dispatch(MTLSizeMake(24u, routes, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_rtr2_w2);
                enc.set_buf(0, scratch, z2_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, eng->fiber128_rtr2);
                enc.set_buf(4, scratch, moe_y_off);
                enc.dispatch(MTLSizeMake(24u, routes, 1), MTLSizeMake(256, 1, 1));
            }
            enc_linear_bf16(enc, eng->ps, T_q, dw.wo, scratch, sl.mqa_out_off, scratch, attn_out_off, scratch, sl.rot_off);
            enc.barrier();

            // Wave F: wsum_norm || x_q += attn_out
            enc.set_pso(eng->ps.p_wsum_norm);
            enc.set_buf(0, scratch, moe_y_off);
            enc.set_buf(1, scratch, wts_off);
            enc.set_buf(2, eng->routed_norm);
            enc.set_buf(3, scratch, moe_z_off);
            enc.set_bytes(4, &eng->top_k, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(256, 1, 1));
            {
                uint32_t n_el = T_q * D;
                enc.set_pso(eng->ps.p_add_inplace);
                enc.set_buf(0, scratch, x_q_off);
                enc.set_buf(1, scratch, attn_out_off);
                enc.set_bytes(2, &n_el, sizeof(n_el));
                enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            enc.barrier();

            // Wave G: up_proj(moe_z -> routed) || ffn_norm(x_q -> fx)
            enc_linear_bf16(enc, eng->ps, T_q, eng->up_proj, scratch, moe_z_off, scratch, routed_off, scratch, sl.rot_off);
            enc_rmsnorm(enc, eng->ps, T_q, D, eng->norm_eps, scratch, x_q_off, eng->ffn_norm, scratch, fx_off);
            enc.barrier();
        } else {
            // Sparse path (>2048 keys): overlap expert_w1/prep/expert_w2/wsum_norm/up_proj with indexer + topk + MQA!
            // Wave C: expert_w1 || pack cik (T) || iq FP8 round (T_q)
            if (eng->expert_is_mxfp4) {
                enc.set_pso(eng->ps.p_mxfp4_w1);
                enc.set_buf(0, scratch, z1_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, scratch, moe_h_off);
                enc.set_bytes(4, &eng->top_k, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(64u, routes, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_rtr2_w1);
                enc.set_buf(0, scratch, z1_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, eng->fiber128_rtr2);
                enc.set_buf(4, scratch, moe_h_off);
                enc.set_bytes(5, &eng->top_k, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(64u, routes, 1), MTLSizeMake(256, 1, 1));
            }

            enc.set_pso(eng->ps.p_pack_fp8_append);
            enc.set_buf(0, scratch, sl.ik_nrm_off); enc.set_buf(1, cik); enc.set_buf(2, ciks);
            enc.set_bytes(3, &pik, sizeof(pik));
            enc.dispatch(MTLSizeMake(T * (eng->index_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));

            enc.set_pso(eng->ps.p_fp8_round_128);
            enc.set_buf(0, scratch, sl.iq_off);
            enc.dispatch(MTLSizeMake(T_q * eng->index_heads, 1, 1), MTLSizeMake(32, 1, 1));
            enc.barrier();

            // Wave D: qhad4096 / fp8_round_32 || index_u32 (T_q at pos_q, n_keys = pos + T)
            if (eng->expert_is_mxfp4) {
                uint32_t nb2 = routes * (eng->expert_hidden / 32u);
                enc.set_pso(eng->ps.p_fp8_round_32);
                enc.set_buf(0, scratch, moe_h_off);
                enc.set_buf(1, scratch, z2_off);
                enc.set_bytes(2, &nb2, sizeof(nb2));
                enc.dispatch(MTLSizeMake((nb2 + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_qhad4096);
                enc.set_buf(0, scratch, moe_h_off);
                enc.set_buf(1, eng->signs_4096);
                enc.set_buf(2, scratch, z2_off);
                enc.dispatch(MTLSizeMake(routes, 1, 1), MTLSizeMake(256, 1, 1));
            }

            uint32_t stride = n_keys;
            constexpr uint32_t kMtpHistP = 32u;
            const NSUInteger mtp_off_ph = lamq_align_up((size_t)T_q * stride * 4u, 256u);
            static const bool mtp_allow_fused_hist11 = []() {
                const char *e = getenv("LAMQ_M5_FUSED_HIST11");
                return !(e && e[0] == '0');
            }();
            id<MTLComputePipelineState> nax_hist_pso = nil;
            if (mtp_allow_fused_hist11 && T_q >= 1u && m5_nax_index_enabled() && eng->index_heads == 4u && eng->index_dim == 128u && n_keys >= 16384u) {
                nax_hist_pso = (T_q <= 2u) ? eng->ps.p_nax_index_hist11_bm8
                             : (T_q <= 4u ? eng->ps.p_nax_index_hist11_bm16 : eng->ps.p_nax_index_hist11_bm32);
            }
            const bool mtp_fused_hist11 = (nax_hist_pso != nil);
            if (mtp_fused_hist11) {
                M5NaxIndexParams np{pos_q, n_keys, stride, T_q, kMtpHistP};
                enc.set_pso(nax_hist_pso);
                enc.set_buf(0, scratch, sl.iq_off);
                enc.set_buf(1, cik); enc.set_buf(2, ciks);
                enc.set_buf(3, scratch, sl.iw_off);
                enc.set_buf(4, sparse_buf, 0);
                enc.set_buf(5, sparse_buf, mtp_off_ph);
                enc.set_bytes(6, &np, sizeof(np));
                enc.dispatch(MTLSizeMake(kMtpHistP, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                id<MTLComputePipelineState> nax_idx_pso = nil;
                if (m5_nax_index_enabled() && eng->index_heads == 4u && eng->index_dim == 128u && n_keys >= 2048u) {
                    nax_idx_pso = (T_q <= 2u) ? eng->ps.p_nax_index_bm8 : (T_q <= 4u ? eng->ps.p_nax_index_bm16 : eng->ps.p_nax_index_bm32);
                }
                if (nax_idx_pso) {
                    uint32_t kpt = (n_keys >= 32768u) ? 256u : 64u;
                    M5NaxIndexParams np{pos_q, n_keys, stride, T_q, kpt};
                    enc.set_pso(nax_idx_pso);
                    enc.set_buf(0, scratch, sl.iq_off);
                    enc.set_buf(1, cik); enc.set_buf(2, ciks);
                    enc.set_buf(3, scratch, sl.iw_off);
                    enc.set_buf(4, sparse_buf, 0);
                    enc.set_bytes(5, &np, sizeof(np));
                    enc.dispatch(MTLSizeMake((n_keys + kpt - 1u) / kpt, 1, 1), MTLSizeMake(128, 1, 1));
                } else {
                    M5IndexParams ip{pos_q, n_keys, stride, eng->index_heads};
                    enc.set_pso(eng->ps.p_index_u32[T_q]);
                    enc.set_buf(0, scratch, sl.iq_off);
                    enc.set_buf(1, cik); enc.set_buf(2, ciks);
                    enc.set_buf(3, scratch, sl.iw_off);
                    enc.set_buf(4, sparse_buf, 0);
                    enc.set_bytes(5, &ip, sizeof(ip));
                    enc.dispatch(MTLSizeMake((n_keys + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            enc.barrier();

            // Wave E: expert_w2 || top-K
            if (eng->expert_is_mxfp4) {
                enc.set_pso(eng->ps.p_mxfp4_w2);
                enc.set_buf(0, scratch, z2_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, scratch, moe_y_off);
                enc.dispatch(MTLSizeMake(24u, routes, 1), MTLSizeMake(256, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_rtr2_w2);
                enc.set_buf(0, scratch, z2_off);
                enc.set_buf(1, eng->expert_bank);
                enc.set_buf(2, scratch, ids_off);
                enc.set_buf(3, eng->fiber128_rtr2);
                enc.set_buf(4, scratch, moe_y_off);
                enc.dispatch(MTLSizeMake(24u, routes, 1), MTLSizeMake(256, 1, 1));
            }

            if (n_keys >= 16384u) {
                constexpr uint32_t P = 32u, EQ_CAP = 8192u;
                NSUInteger off_ph = mtp_off_ph;
                NSUInteger off_meta = lamq_align_up(off_ph + (size_t)T_q * P * 2048u * 4u, 256u);
                NSUInteger off_tgo = lamq_align_up(off_meta + (size_t)T_q * 4u * 4u, 256u);
                NSUInteger off_gt = lamq_align_up(off_tgo + (size_t)T_q * P * 2u * 4u, 256u);
                NSUInteger off_eqk = lamq_align_up(off_gt + (size_t)T_q * eng->index_topk * 4u, 256u);
                NSUInteger off_eqi = lamq_align_up(off_eqk + (size_t)T_q * EQ_CAP * 4u, 256u);
                M5TopkParams tp{n_keys, stride, eng->index_topk, P, EQ_CAP};
                if (!mtp_fused_hist11) {
                    enc.set_pso(eng->ps.p_topk_s1);
                    enc.set_buf(0, sparse_buf, 0); enc.set_buf(1, sparse_buf, off_ph); enc.set_bytes(2, &tp, sizeof(tp));
                    enc.dispatch(MTLSizeMake(P, T_q, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                }
                enc.set_pso(eng->ps.p_topk_s2);
                enc.set_buf(0, sparse_buf, off_ph); enc.set_buf(1, sparse_buf, off_meta); enc.set_buf(2, sparse_buf, off_tgo); enc.set_bytes(3, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(1, T_q, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
                enc.set_pso(eng->ps.p_topk_s3);
                enc.set_buf(0, sparse_buf, 0); enc.set_buf(1, sparse_buf, off_meta); enc.set_buf(2, sparse_buf, off_tgo);
                enc.set_buf(3, sparse_buf, off_gt); enc.set_buf(4, sparse_buf, off_eqk); enc.set_buf(5, sparse_buf, off_eqi); enc.set_bytes(6, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(P, T_q, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
                enc.set_pso(eng->ps.p_topk_s4);
                enc.set_buf(0, sparse_buf, 0); enc.set_buf(1, sparse_buf, off_meta); enc.set_buf(2, sparse_buf, off_gt);
                enc.set_buf(3, sparse_buf, off_eqk); enc.set_buf(4, sparse_buf, off_eqi); enc.set_buf(5, scratch, sl.idx_ids_off); enc.set_bytes(6, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(1, T_q, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            } else {
                M5TopkParams tp{n_keys, stride, eng->index_topk, 1u, 0u};
                enc.set_pso(eng->ps.p_radix_topk);
                enc.set_buf(0, sparse_buf, 0); enc.set_buf(1, scratch, sl.idx_ids_off); enc.set_bytes(2, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }

            // Wave F: wsum_norm || MQA
            enc.set_pso(eng->ps.p_wsum_norm);
            enc.set_buf(0, scratch, moe_y_off); enc.set_buf(1, scratch, wts_off);
            enc.set_buf(2, eng->routed_norm); enc.set_buf(3, scratch, moe_z_off);
            enc.set_bytes(4, &eng->top_k, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(256, 1, 1));

            if (splits == 1u) {
                enc.set_pso(eng->fp8_kv ? eng->ps.p_mqa_fp8_s1 : eng->ps.p_mqa_bf16_s1);
                enc.set_buf(0, scratch, sl.q_off);
                enc.set_buf(1, ck); enc.set_buf(2, eng->fp8_kv ? cks : ck);
                enc.set_buf(3, cv); enc.set_buf(4, eng->fp8_kv ? cvs : cv);
                enc.set_buf(5, scratch, sl.idx_ids_off); enc.set_buf(6, scratch, sl.mqa_out_off); enc.set_buf(7, scratch, sl.mqa_stat_off);
                enc.set_bytes(8, &mp, sizeof(mp));
                enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(512, 1, 1));
            } else {
                enc.set_pso(eng->fp8_kv ? eng->ps.p_mqa_fp8_sk : eng->ps.p_mqa_bf16_sk);
                enc.set_buf(0, scratch, sl.q_off);
                enc.set_buf(1, ck); enc.set_buf(2, eng->fp8_kv ? cks : ck);
                enc.set_buf(3, cv); enc.set_buf(4, eng->fp8_kv ? cvs : cv);
                enc.set_buf(5, scratch, sl.idx_ids_off); enc.set_buf(6, scratch, sl.mqa_part_off); enc.set_buf(7, scratch, sl.mqa_stat_off);
                enc.set_bytes(8, &mp, sizeof(mp));
                enc.dispatch(MTLSizeMake(T_q, splits, 1), MTLSizeMake(512, 1, 1));
            }
            enc.barrier();

            // Wave G: up_proj || (mqa_reduce if splits > 1)
            enc_linear_bf16(enc, eng->ps, T_q, eng->up_proj, scratch, moe_z_off, scratch, routed_off, scratch, sl.rot_off);
            if (splits > 1u) {
                enc.set_pso(eng->ps.p_mqa_reduce);
                enc.set_buf(0, scratch, sl.mqa_part_off); enc.set_buf(1, scratch, sl.mqa_stat_off); enc.set_buf(2, scratch, sl.mqa_out_off);
                enc.set_bytes(3, &splits, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T_q * 4u, 1, 1), MTLSizeMake(128, 1, 1));
            }
            enc.barrier();

            // Wave H: dsa.wo -> x_q += attn_out -> ffn_norm
            enc_linear_bf16(enc, eng->ps, T_q, dw.wo, scratch, sl.mqa_out_off, scratch, attn_out_off, scratch, sl.rot_off);
            enc.barrier();
            {
                uint32_t n_el = T_q * D;
                enc.set_pso(eng->ps.p_add_inplace);
                enc.set_buf(0, scratch, x_q_off); enc.set_buf(1, scratch, attn_out_off); enc.set_bytes(2, &n_el, sizeof(n_el));
                enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            enc.barrier();
            enc_rmsnorm(enc, eng->ps, T_q, D, eng->norm_eps, scratch, x_q_off, eng->ffn_norm, scratch, fx_off);
            enc.barrier();
        }

        // Shared FFN: sh_w1 -> clamped_relu2 -> sh_w2 (T_q rows)
        enc_linear_bf16(enc, eng->ps, T_q, eng->sh_w1, scratch, fx_off, scratch, sh_mid_off, scratch, sl.rot_off);
        enc.barrier();
        enc_relu2_and_w2(
            enc, eng->ps, T_q, eng->expert_hidden, eng->sh_w2,
            scratch, sh_mid_off, scratch, sh_out_off, scratch, sl.rot_off
        );
        enc.barrier();

        // 6. x_q += routed + shared; h_out = mtp_norm(x_q)
        {
            uint32_t n_el = T_q * D;
            enc.set_pso(eng->ps.p_add2_inplace);
            enc.set_buf(0, scratch, x_q_off);
            enc.set_buf(1, scratch, routed_off);
            enc.set_buf(2, scratch, sh_out_off);
            enc.set_bytes(3, &n_el, sizeof(n_el));
            enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }
        enc_rmsnorm(enc, eng->ps, T_q, D, eng->norm_eps, scratch, x_q_off, eng->mtp_norm, b_hout.buf, b_hout.offset);

        // 7. Optional DraftHead: 1-pass hi5 adaptive vocab (0 extra RAM, 0 fallback!) OR Cert5p1 / dense fallback
        bool used_mtp_c5_greedy = false;
        bool used_mtp_c5_sampled = false;
        const NSUInteger mtp_c5_ex_off = 512u;
        const NSUInteger mtp_c5_meta_off = 512u + 8u * 4u;
        if (score_mode >= 1 && (eng->draft_head.kind != M5_LIN_NONE || has_active_hi5) && (lg_buf != nil || score_mode == 1)) {
            enc.barrier();
            eng->last_c5_sampled_ok = false;
            eng->last_c5_cnt = 0;

            if (use_hi5_draft) {
                enc_rotate_bf16_to_f32(enc, eng->ps, 1u, dh_hi5.K, 1u, b_hout.buf, b_hout.offset, dh_hi5.b4, scratch, sl.rot_off);
                enc.barrier();

                enc.set_pso(eng->ps.p_cert5p1_f16_norm);
                enc.set_buf(0, scratch, sl.rot_off);
                enc.set_buf(1, scratch, c5_f16_off);
                enc.set_buf(2, scratch, c5_norm_off);
                enc.set_bytes(3, &dh_hi5.K, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                const uint32_t n_chunks = (hi5_n_act + 31u) / 32u;
                struct U4 { uint32_t x, y, z, w; };
                static const bool allow_hi5_coarse = []() {
                    const char *e = getenv("LAMQ_M5_MTP_HI5_COARSE");
                    return !(e && e[0] == '0');
                }();
                static const uint32_t hi5_full_chunks = []() -> uint32_t {
                    const char *e = getenv("LAMQ_M5_MTP_HI5_FULL_ROWS");
                    uint32_t rows = (e && e[0]) ? (uint32_t)std::max(0, atoi(e)) : 8192u;
                    return (rows + 31u) / 32u;
                }();
                const bool use_hi5_coarse = (
                    allow_hi5_coarse
                    && dh_hi5.K >= 2048u
                    && n_chunks > hi5_full_chunks
                    && eng->ps.p_hi5_idx_coarse_k1024 != nil
                    && eng->ps.p_hi5_idx_refine_k2048 != nil
                );
                if (use_hi5_coarse) {
                    U4 cp{hi5_n_act, dh_hi5.K, has_active_hi5 ? 1u : 0u, hi5_full_chunks};
                    enc.set_pso(eng->ps.p_hi5_idx_coarse_k1024);
                    enc.set_buf(0, scratch, c5_f16_off);
                    enc.set_buf(1, dh_hi5.b0);
                    enc.set_buf(2, dh_hi5.b2);
                    enc.set_buf(3, dh_hi5.b3);
                    enc.set_buf(4, has_active_hi5 ? eng->active_rows_buf : eng->host_io_buf, 0);
                    enc.set_buf(5, scratch, hi5_chunks_off);
                    enc.set_bytes(6, &cp, sizeof(cp));
                    enc.dispatch(MTLSizeMake(n_chunks, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();

                    const uint32_t n_tail = n_chunks - hi5_full_chunks;
                    U4 rf{n_chunks, dh_hi5.K, hi5_full_chunks, 0u};
                    enc.set_pso(eng->ps.p_hi5_idx_refine_k2048);
                    enc.set_buf(0, scratch, c5_f16_off);
                    enc.set_buf(1, dh_hi5.b0);
                    enc.set_buf(2, dh_hi5.b2);
                    enc.set_buf(3, dh_hi5.b3);
                    enc.set_buf(4, scratch, hi5_chunks_off);
                    enc.set_bytes(5, &rf, sizeof(rf));
                    enc.dispatch(MTLSizeMake((n_tail + 3u) / 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                } else {
                    U4 cp{hi5_n_act, dh_hi5.K, has_active_hi5 ? 1u : 0u, 0u};
                    enc.set_pso(eng->ps.p_hi5_idx_chunk);
                    enc.set_buf(0, scratch, c5_f16_off);
                    enc.set_buf(1, dh_hi5.b0);
                    enc.set_buf(2, dh_hi5.b2);
                    enc.set_buf(3, dh_hi5.b3);
                    enc.set_buf(4, has_active_hi5 ? eng->active_rows_buf : eng->host_io_buf, 0);
                    enc.set_buf(5, scratch, hi5_chunks_off);
                    enc.set_bytes(6, &cp, sizeof(cp));
                    enc.dispatch(MTLSizeMake(n_chunks, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                }

                U4 rp{n_chunks, dh_hi5.K, n_lu, dh_hi5.M};
                enc.set_pso(eng->ps.p_hi5_idx_reduce_top2);
                enc.set_buf(0, scratch, hi5_chunks_off);
                enc.set_buf(1, scratch, c5_f16_off);
                enc.set_buf(2, dh_hi5.b0);
                enc.set_buf(3, dh_hi5.b2);
                enc.set_buf(4, dh_hi5.b3);
                enc.set_buf(5, eng->host_io_buf, 16);
                enc.set_buf(6, eng->host_io_buf, 64);
                enc.set_buf(7, eng->host_io_buf, 128);
                enc.set_buf(8, eng->host_io_buf, 256);
                enc.set_bytes(9, &rp, sizeof(rp));
                enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                const WrappedLin &dh = eng->draft_head;
                const bool c5_lu_ok = (n_lu == 0u) || (score_mode == 1 && n_lu <= 8u && fabsf(lookup_inv_temp - 1.0f) < 1e-6f && eng->ps.p_cert5p1_lookup_gate != nil);
                const bool c5_base = (
                    T_q == 1u
                    && c5_lu_ok
                    && dh.kind == M5_LIN_CERT5P1
                    && dh.b5.buf != nil
                    && dh.b6.buf != nil
                    && dh.aux2 > 0u
                    && (dh.K & 1023u) == 0u
                    && eng->ps.p_cert5p1_f16_norm != nil
                    && eng->ps.p_cert5p1_seed_thresh != nil
                    && eng->ps.p_cert5p1_prep_refine != nil
                );
                static const bool allow_mtp_c5_greedy_65k = []() {
                    const char *e = getenv("LAMQ_M5_MTP_C5_GREEDY");
                    return e && e[0] == '1';
                }();
                const bool do_c5_greedy = (
                    c5_base
                    && score_mode == 1
                    && (dh.M > 65536u || (dh.M >= 65536u && allow_mtp_c5_greedy_65k))
                    && eng->ps.p_cert5p1_filter_t1_z != nil
                    && eng->ps.p_cert5p1_refine_f32 != nil
                    && eng->ps.p_cert5p1_top2_z_surv != nil
                );
                const bool do_c5_sampled = (
                    c5_base
                    && score_mode == 3
                    && cert_log_margin < 0.0f
                    && eng->ps.p_cert5p1_filter_f32[1] != nil
                    && eng->ps.p_cert5p1_refine_f32 != nil
                );
                if (do_c5_greedy || do_c5_sampled) {
                    int32_t *ex_dst = (int32_t *)(io_base + mtp_c5_ex_off);
                    ex_dst[0] = -1;
                    const float margin_f = do_c5_greedy ? -6.5f : cert_log_margin;
                    uint32_t margin_bits = 0u;
                    memcpy(&margin_bits, &margin_f, sizeof(uint32_t));

                    enc_rotate_bf16_to_f32(enc, eng->ps, 1u, dh.K, 1u, b_hout.buf, b_hout.offset, dh.b4, scratch, sl.rot_off);
                    enc.barrier();

                    enc.set_pso(eng->ps.p_cert5p1_f16_norm);
                    enc.set_buf(0, scratch, sl.rot_off);
                    enc.set_buf(1, scratch, c5_f16_off);
                    enc.set_buf(2, scratch, c5_norm_off);
                    enc.set_bytes(3, &dh.K, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

                    M5Dims4 sd{1u, dh.aux2, dh.K, margin_bits};
                    enc.set_pso(eng->ps.p_cert5p1_seed_thresh);
                    enc.set_buf(0, scratch, sl.rot_off);
                    enc.set_buf(1, dh.b0);
                    enc.set_buf(2, dh.b1);
                    enc.set_buf(3, dh.b2);
                    enc.set_buf(4, dh.b3);
                    enc.set_buf(5, dh.b6);
                    enc.set_buf(6, scratch, c5_thresh_off);
                    enc.set_bytes(7, &sd, sizeof(sd));
                    enc.set_buf(8, eng->host_io_buf, mtp_c5_ex_off);
                    enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();

                    const uint32_t f_tgs = (dh.M + 31u) / 32u;
                    M5Dims4 fd{1u, dh.M, dh.K, kMtpC5CandCap};
                    if (do_c5_greedy) {
                        used_mtp_c5_greedy = true;
                        enc.set_pso(eng->ps.p_cert5p1_filter_t1_z);
                        enc.set_buf(0, scratch, c5_f16_off);
                        enc.set_buf(1, dh.b0);
                        enc.set_buf(2, dh.b2);
                        enc.set_buf(3, dh.b3);
                        enc.set_buf(4, scratch, c5_thresh_off);
                        enc.set_buf(5, dh.b5);
                        enc.set_buf(6, scratch, c5_norm_off);
                        enc.set_buf(7, scratch, c5_cand_off);
                        enc.set_buf(8, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_buf(9, scratch, c5_zpart_off);
                        enc.set_bytes(10, &fd, sizeof(fd));
                        enc.dispatch(MTLSizeMake(f_tgs, 1, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        used_mtp_c5_sampled = true;
                        enc.set_pso(eng->ps.p_cert5p1_filter_f32[1]);
                        enc.set_buf(0, scratch, c5_f16_off);
                        enc.set_buf(1, dh.b0);
                        enc.set_buf(2, dh.b2);
                        enc.set_buf(3, dh.b3);
                        enc.set_buf(4, scratch, c5_thresh_off);
                        enc.set_buf(5, dh.b5);
                        enc.set_buf(6, scratch, c5_norm_off);
                        enc.set_buf(7, scratch, c5_cand_off);
                        enc.set_buf(8, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_bytes(9, &fd, sizeof(fd));
                        enc.set_buf(10, scratch, c5_cand_ub_off);
                        enc.dispatch(MTLSizeMake(f_tgs, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    enc.barrier();

                    const bool do_mtp_tight = (!do_c5_greedy && eng->ps.p_cert5p1_tighten_prep != nil && eng->ps.p_cert5p1_refine_tight_f32 != nil);
                    if (do_mtp_tight) {
                        M5Dims4 td{1u, kMtpC5CandCap, dh.K, margin_bits};
                        enc.set_pso(eng->ps.p_cert5p1_tighten_prep);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, dh.b0);
                        enc.set_buf(2, dh.b1);
                        enc.set_buf(3, dh.b2);
                        enc.set_buf(4, dh.b3);
                        enc.set_buf(5, scratch, c5_thresh_off);
                        enc.set_buf(6, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_bytes(7, &td, sizeof(td));
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
                    } else {
                        enc.set_pso(eng->ps.p_cert5p1_prep_refine);
                        enc.set_buf(0, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_bytes(1, &kMtpC5CandCap, sizeof(uint32_t));
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
                    }
                    enc.barrier();

                    if (do_c5_greedy) {
                        M5Dims4 rd{1u, kMtpC5CandCap, dh.K, kMtpC5CandCap};
                        enc.set_pso(eng->ps.p_cert5p1_refine_f32);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, dh.b0);
                        enc.set_buf(2, dh.b1);
                        enc.set_buf(3, dh.b2);
                        enc.set_buf(4, dh.b3);
                        enc.set_buf(5, scratch, c5_cand_off);
                        enc.set_buf(6, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_buf(7, scratch, c5_sval_off);
                        enc.set_buf(8, scratch, c5_sid_off);
                        enc.set_bytes(9, &rd, sizeof(rd));
                        enc.dispatch_indirect(eng->host_io_buf, mtp_c5_meta_off + 4u * 4u, MTLSizeMake(128, 1, 1));
                        enc.barrier();

                        M5Dims4 zd{1u, f_tgs, 0u, kMtpC5CandCap};
                        enc.set_pso(eng->ps.p_cert5p1_top2_z_surv);
                        enc.set_buf(0, scratch, c5_sval_off);
                        enc.set_buf(1, scratch, c5_sid_off);
                        enc.set_buf(2, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_buf(3, scratch, c5_zpart_off);
                        enc.set_buf(4, scratch, c5_thresh_off);
                        enc.set_buf(5, eng->host_io_buf, 64);
                        enc.set_buf(6, eng->host_io_buf, 128);
                        enc.set_bytes(7, &zd, sizeof(zd));
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        if (n_lu > 0u) {
                            enc.barrier();
                            M5Dims4 ld{0u, n_lu, dh.K, kMtpC5CandCap};
                            enc.set_pso(eng->ps.p_cert5p1_lookup_gate);
                            enc.set_buf(0, scratch, sl.rot_off);
                            enc.set_buf(1, dh.b0);
                            enc.set_buf(2, dh.b1);
                            enc.set_buf(3, dh.b2);
                            enc.set_buf(4, dh.b3);
                            enc.set_buf(5, scratch, c5_sval_off);
                            enc.set_buf(6, eng->host_io_buf, mtp_c5_meta_off);
                            enc.set_buf(7, eng->host_io_buf, 128);
                            enc.set_buf(8, eng->host_io_buf, 16);
                            enc.set_buf(9, eng->host_io_buf, 256);
                            enc.set_bytes(10, &ld, sizeof(ld));
                            enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                    } else {
                        M5Dims4 rd{1u, kMtpC5CandCap, dh.K, kMtpC5CandCap};
                        enc.set_pso(do_mtp_tight ? eng->ps.p_cert5p1_refine_tight_f32 : eng->ps.p_cert5p1_refine_f32);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, dh.b0);
                        enc.set_buf(2, dh.b1);
                        enc.set_buf(3, dh.b2);
                        enc.set_buf(4, dh.b3);
                        enc.set_buf(5, scratch, c5_cand_off);
                        enc.set_buf(6, eng->host_io_buf, mtp_c5_meta_off);
                        enc.set_buf(7, eng->host_io_buf, eng->c5_sval_shared_off);
                        enc.set_buf(8, eng->host_io_buf, eng->c5_sid_shared_off);
                        enc.set_bytes(9, &rd, sizeof(rd));
                        if (do_mtp_tight) {
                            enc.set_buf(10, scratch, c5_cand_ub_off);
                            enc.set_buf(11, scratch, c5_thresh_off);
                        }
                        enc.dispatch_indirect(eng->host_io_buf, mtp_c5_meta_off + 4u * 4u, MTLSizeMake(128, 1, 1));
                    }
                } else if (lg_buf != nil) {
                    enc_linear_f32(enc, eng->ps, T_q, eng->draft_head, b_hout.buf, b_hout.offset, lg_buf, lg_off, scratch, sl.rot_off);
                    if (score_mode == 1 || n_lu > 0u) enc.barrier();
                    if (score_mode == 1) {
                        M5Dims4 td{T_q, eng->draft_vocab_size, 0u, 0u};
                        enc.set_pso(eng->ps.p_top2_prob);
                        enc.set_buf(0, lg_buf, lg_off);
                        enc.set_buf(1, eng->host_io_buf, 64);
                        enc.set_buf(2, eng->host_io_buf, 128);
                        enc.set_bytes(3, &td, sizeof(td));
                        enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (n_lu > 0u) {
                        M5LookupGateParams lp{eng->draft_vocab_size, n_lu, lookup_inv_temp};
                        enc.set_pso(eng->ps.p_lookup_gate);
                        enc.set_buf(0, lg_buf, lg_off);
                        enc.set_buf(1, eng->host_io_buf, 16);
                        enc.set_buf(2, eng->host_io_buf, 256);
                        enc.set_bytes(3, &lp, sizeof(lp));
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
            }
        }

        int rc = pass.commit_and_wait();
        if (rc == 0 && (used_mtp_c5_greedy || used_mtp_c5_sampled)) {
            const uint32_t *smeta = (const uint32_t *)(io_base + mtp_c5_meta_off);
            const bool need_fb = (smeta[1] != 0u)
                || (smeta[0] > kMtpC5CandCap)
                || (used_mtp_c5_greedy && smeta[8] < 2u)
                || (used_mtp_c5_sampled && (smeta[8] == 0u || smeta[8] >= kMtpC5CandCap));
            if (need_fb) {
                if (!lg_buf) lg_buf = eng->ensure_logits_scratch((size_t)T_q * eng->draft_vocab_size * 4u);
                if (lg_buf) {
                    LamqMtl4Pass fb_pass;
                    if (fb_pass.begin(ctx, true)) {
                        M5Enc fb_enc{&fb_pass, nil, true};
                        enc_linear_body_f32(fb_enc, eng->ps, T_q, eng->draft_head, b_hout.buf, b_hout.offset, lg_buf, lg_off, scratch, sl.rot_off);
                        if (used_mtp_c5_greedy) {
                            fb_enc.barrier();
                            M5Dims4 td{T_q, eng->draft_vocab_size, 0u, 0u};
                            fb_enc.set_pso(eng->ps.p_top2_prob);
                            fb_enc.set_buf(0, lg_buf, lg_off);
                            fb_enc.set_buf(1, eng->host_io_buf, 64);
                            fb_enc.set_buf(2, eng->host_io_buf, 128);
                            fb_enc.set_bytes(3, &td, sizeof(td));
                            fb_enc.dispatch(MTLSizeMake(T_q, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                        rc = fb_pass.commit_and_wait();
                    }
                }
            } else if (used_mtp_c5_sampled) {
                eng->last_c5_sampled_ok = true;
                eng->last_c5_cnt = smeta[8];
            }
        }
        if (score_mode == 2 && b_logits_out.buf) {
            ctx->remove_resident_dynamic(b_logits_out.buf);
        }
        if (rc != 0) return -10;
        eng->last_gpu_ms = ctx->last_gpu_ms;

        if (h_out_bf16.ptr != 0) {
            memcpy((void *)(uintptr_t)h_out_bf16.ptr, io_base + eng->io_hout_off, io_out_nbytes);
        }
        if (score_mode == 1 && out_top2_ids && out_top2_probs) {
            memcpy(out_top2_ids, io_top2_ids, 2u * T_q * sizeof(uint32_t));
            memcpy(out_top2_probs, io_top2_probs, 2u * T_q * sizeof(float));
        }
        if (n_lu > 0u && out_lookup_stats) {
            memcpy(out_lookup_stats, io_lu_stats, 2u * n_lu * sizeof(float));
        }
        return 0;
    }
}

extern "C" int m5_mtp_step(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    uint32_t token_id,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache,
    LamqPtrView h_out_bf16,
    int32_t  score_mode,
    LamqPtrView out_logits_f32,
    uint32_t *out_top2_ids,
    float    *out_top2_probs,
    uint32_t n_lookup_cands,
    const uint32_t *lookup_cand_ids,
    float    lookup_inv_temp,
    float    *out_lookup_stats,
    float    cert_log_margin
) {
    uint32_t tid_arr[1] = {token_id};
    const int32_t hot_ok = (use_hot_embed != 0 && T == 1u) ? 1 : 0;
    return m5_mtp_step_impl(
        eng, T, pos, 0, hot_ok, tid_arr, emb_bf16, hid_bf16, cache, h_out_bf16,
        score_mode, out_logits_f32, out_top2_ids, out_top2_probs,
        n_lookup_cands, lookup_cand_ids, lookup_inv_temp, out_lookup_stats, cert_log_margin
    );
}

extern "C" int m5_mtp_step_fused_kv(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache,
    LamqPtrView h_out_bf16,
    int32_t  score_mode,
    LamqPtrView out_logits_f32,
    uint32_t *out_top2_ids,
    float    *out_top2_probs,
    uint32_t n_lookup_cands,
    const uint32_t *lookup_cand_ids,
    float    lookup_inv_temp,
    float    *out_lookup_stats,
    float    cert_log_margin
) {
    return m5_mtp_step_impl(
        eng, T, pos, (T > 1u ? 1 : 0), use_hot_embed, token_ids, emb_bf16, hid_bf16, cache, h_out_bf16,
        score_mode, out_logits_f32, out_top2_ids, out_top2_probs,
        n_lookup_cands, lookup_cand_ids, lookup_inv_temp, out_lookup_stats, cert_log_margin
    );
}

extern "C" int m5_mtp_sample_scratch(
    M5MtpEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
) {
    if (!eng || !eng->ctx || !cfg) return -1;
    if (eng->last_c5_sampled_ok && cfg->T == 1u && eng->host_io_buf != nil) {
        const uint8_t *io_base = (const uint8_t *)[eng->host_io_buf contents];
        const float *svals = (const float *)(io_base + eng->c5_sval_shared_off);
        const uint32_t *sids = (const uint32_t *)(io_base + eng->c5_sid_shared_off);
        std::vector<C5CandItem> kept;
        uint32_t tok = 0u;
        float pr = 1.0f;
        if (c5_build_dist_and_sample_row(svals, sids, eng->last_c5_cnt, *cfg, u_sample ? u_sample[0] : 0.5f, kept, &tok, &pr)) {
            if (out_tok) out_tok[0] = tok;
            if (out_prob) out_prob[0] = pr;
            if ((cfg->flags & 4u) && out_q_cnt && out_q_ids && out_q_probs) {
                if (kept.size() <= 1024u) {
                    out_q_cnt[0] = (uint32_t)kept.size();
                    for (size_t i = 0; i < kept.size(); ++i) {
                        out_q_ids[i] = kept[i].id;
                        out_q_probs[i] = kept[i].prob;
                    }
                } else {
                    out_q_cnt[0] = 0xFFFFFFFFu;
                }
            }
            return 0;
        }
    }
    if (!eng->logits_scratch) return -1;
    LamqBufRef b_lg{
        eng->logits_scratch,
        0,
        (NSUInteger)((size_t)cfg->T * (size_t)cfg->V * sizeof(float))
    };
    return lamq_metal_sample_buf_f32(
        eng->ctx, cfg, b_lg, u_sample, out_tok, out_prob,
        nullptr, nullptr, nullptr,
        out_q_cnt, out_q_ids, out_q_probs
    );
}

// ============================================================================
// Phase 5B: M5TargetEngine (40-Block Pipelined Pure ObjC++ / Metal 4 Target)
// ============================================================================

struct TargetBlock {
    int32_t layer_idx = 0;
    int32_t is_dsa = 0;
    int32_t ffn_kind = 0; // 0=none, 1=dense, 2=MoE
    int32_t arena_layer_idx = -1;
    int32_t next_moe_block = -1;
    int32_t la_only_block = -1;
    int32_t gdp_ordinal = -1; // 0..31 index into delta journal buffer
    int32_t moe_ordinal = -1; // 0..27 index into per-layer shared meta slots

    LamqBufRef attn_reader, attn_norm, attn_write_w, attn_keep_w;

    // GDP
    WrappedLin gdp_qkv_gate, gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate;
    WrappedLin gdp_decay_beta, gdp_w_decay, gdp_w_beta, gdp_wo;
    LamqBufRef gdp_conv, gdp_a_log, gdp_dt_bias, gdp_o_norm;

    // DSA
    DsaWeights dsa;

    // Dense FFN
    LamqBufRef dense_reader, dense_norm, dense_write_w, dense_keep_w;
    WrappedLin dense_w1, dense_w2;

    // MoE + Shared FFN
    LamqBufRef sc_reader, sc_pre_norm, router_biases, routed_norm;
    LamqBufRef ffn_reader, ffn_norm, ffn_write_w, ffn_keep_w;
    WrappedLin gate, down_proj, up_proj, sh_w1, sh_w2;

    // Optional resident bank
    LamqBufRef res_slab;
    const uint32_t *res_blocks_cpu = nullptr;
    const uint8_t  *res_rates_cpu = nullptr;
};

// Per-MoE-layer host/GPU shared descriptor slot (zero overwrite hazard across pipelined CBs!)
struct MoeMetaSlot {
    uint32_t ids[16 * 10];         // 640 B (written by GPU route_512, read by CPU)
    uint32_t r_blocks[160];        // 640 B
    uint8_t  r_rates[160];         // 160 B
    uint32_t r_cnt[160];           // 640 B
    uint8_t  r_slots[160 * 16];    // 2560 B
    uint8_t  r_tok[160];           // 160 B
    uint32_t p_blocks[160];        // 640 B
    uint8_t  p_rates[160];         // 160 B
    uint32_t p_cnt[160];           // 640 B
    uint8_t  p_slots[160 * 16];    // 2560 B
    uint8_t  p_tok[160];           // 160 B
    uint32_t inv_perm[160];        // 640 B
    float    la_scores[16 * 512];  // 32768 B (written by GPU la_scores_512, read by CPU)
};

struct M5TargetEngine {
    LamqMetalContext *ctx = nullptr;
    M5PsoTable ps;
    ArenaFns arena_fns;

    uint32_t dim = 3072, streams = 3, heads = 16, head_dim = 256, linear_heads = 24;
    uint32_t index_heads = 4, index_dim = 128, index_topk = 2048;
    uint32_t experts = 512, top_k = 10, latent = 768, expert_hidden = 4096, vocab_size = 262144;
    bool fp8_kv = true, fp8_index = true;
    float norm_eps = 1e-5f, index_eps = 1e-6f;

    std::vector<TargetBlock> blocks;
    uint32_t n_gdp_blocks = 0;
    uint32_t n_moe_blocks = 0;

    LamqBufRef readout_reader, final_norm;
    LamqBufRef mixed_books, mixed_shifts, fiber128_shared, fiber128_r1, signs_768, signs_4096;
    WrappedLin lm_head;
    uint32_t hot_embed_rows = 0;
    LamqBufRef hot_embed_table;

    // Reusable private & shared buffers
    id<MTLBuffer> meta_buf = nil;      // StorageModeShared: MoeMetaSlot[n_moe_blocks] + argmax_io + x_io + hout_io[2] + c5_surv
    size_t argmax_io_off = 0;
    size_t x_io_off = 0;
    size_t hout_io_off[2]{};
    uint32_t hout_cur = 0;
    size_t c5_sval_shared_off = 0;
    size_t c5_sid_shared_off = 0;
    size_t io_slot_bytes = 0;
    bool last_c5_sampled_ok = false;
    uint32_t last_c5_T = 0;
    uint32_t last_c5_cnt[8]{};
    id<MTLBuffer> sparse_buf = nil;
    size_t sparse_cap = 0;
    id<MTLBuffer> logits_scratch = nil;
    size_t logits_scratch_cap = 0;

    // Metal 4 pipelined micro-CB ring (zero per-CB alloc, zero ObjC buffer retain/release, zero MTL3 hazard tracking!)
    static constexpr uint32_t kM4RingN = 32u;
    bool use_mtl4_target = false;
    id<NSObject> m4_allocs[kM4RingN]{};
    id<NSObject> m4_cbs[kM4RingN]{};
    id<NSObject> m4_argts[kM4RingN]{};
    uint64_t m4_slot_sig[kM4RingN]{};

    // Lazily allocated O(1) GDP delta journal buffer (allocated ONLY when save_delta != 0)
    id<MTLBuffer> delta_buf = nil;
    size_t delta_cap = 0;
    size_t delta_layer_stride = 0;
    size_t off_d_old_state = 0, off_d_old_win = 0, off_d_wlog = 0, off_d_flog = 0, off_d_klog = 0, off_d_elog = 0;
    uint32_t saved_delta_L_per_gdp[64]{};

    // Persistent 7 GB expert arena slab wrap (never evicted by clear_dynamic_maps; re-wrapped only if slab ptr/size changes!)
    uint64_t cached_arena_ptr = 0;
    uint64_t cached_arena_bytes = 0;
    LamqBufRef cached_arena_slab{nil, 0, 0};

    // Self-throttling LA EMA (mirrors FastArenaRing._ema_miss_rate)
    double ema_miss_rate = 3.0;
    double la_throttle_floor = 0.25;

    double last_gpu_ms = 0.0;
    uint32_t last_io_waits = 0;

    id<MTLBuffer> ensure_sparse(size_t need) {
        if (sparse_buf && sparse_cap >= need) return sparse_buf;
        if (sparse_buf) ctx->remove_resident_static(sparse_buf);
        size_t cap = lamq_align_up(std::max(need, (size_t)256 << 10), 16384u);
        sparse_buf = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        sparse_cap = sparse_buf ? cap : 0;
        if (sparse_buf) ctx->ensure_resident_static(sparse_buf);
        return sparse_buf;
    }

    id<MTLBuffer> ensure_logits_scratch(size_t need) {
        if (logits_scratch && logits_scratch_cap >= need) return logits_scratch;
        if (logits_scratch) ctx->remove_resident_static(logits_scratch);
        size_t cap = lamq_align_up(need, 16384u);
        logits_scratch = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        logits_scratch_cap = logits_scratch ? cap : 0;
        if (logits_scratch) ctx->ensure_resident_static(logits_scratch);
        return logits_scratch;
    }

    bool ensure_delta_buf() {
        if (delta_buf) return true;
        const uint32_t H = linear_heads;
        const uint32_t W = 704u;
        const uint32_t MAX_L = 8u;
        size_t o = 0;
        auto a = [&](size_t b) -> size_t { size_t r = lamq_align_up(o, 256u); o = r + b; return r; };
        off_d_old_state = a((size_t)H * 128u * 64u * 4u);
        off_d_old_win   = a((size_t)3u * H * W * 2u);
        off_d_wlog      = a((size_t)MAX_L * H * W * 2u);
        off_d_flog      = a((size_t)MAX_L * H * 4u);
        off_d_klog      = a((size_t)MAX_L * H * 3u * 128u * 4u);
        off_d_elog      = a((size_t)MAX_L * H * 3u * 64u * 4u);
        delta_layer_stride = lamq_align_up(o, 256u);
        size_t total = lamq_align_up(delta_layer_stride * std::max(1u, n_gdp_blocks), 16384u);
        delta_buf = [ctx->device newBufferWithLength:total options:MTLResourceStorageModePrivate];
        delta_cap = delta_buf ? total : 0;
        if (delta_buf) ctx->ensure_resident_static(delta_buf);
        return delta_buf != nil;
    }

    uint64_t pending_commit_sig = 0;
    id<MTLCommandBuffer> pending_commit_cb3 = nil;

    void wait_pending_commit() {
        if (pending_commit_sig != 0 && ctx && ctx->sync_event) {
            if (@available(macOS 26.0, *)) {
                if ([ctx->sync_event signaledValue] < pending_commit_sig) {
                    [ctx->sync_event waitUntilSignaledValue:pending_commit_sig timeoutMS:60000];
                }
            }
            pending_commit_sig = 0;
        }
        if (pending_commit_cb3 != nil) {
            [pending_commit_cb3 waitUntilCompleted];
            pending_commit_cb3 = nil;
        }
    }
};

static LamqMetalContext *m5_target_get_ctx(M5TargetEngine *tgt) {
    return tgt ? tgt->ctx : nullptr;
}

static bool m5_target_has_pending_commit(const M5TargetEngine *tgt) {
    return tgt && (tgt->pending_commit_sig != 0 || tgt->pending_commit_cb3 != nil);
}

static void m5_target_wait_pending_commit(M5TargetEngine *tgt) {
    if (tgt) tgt->wait_pending_commit();
}

static void m5_target_poll_pending_commit(M5TargetEngine *tgt) {
    if (!tgt) return;
    if (tgt->pending_commit_sig != 0 && tgt->ctx && tgt->ctx->sync_event) {
        if (@available(macOS 26.0, *)) {
            if ([tgt->ctx->sync_event signaledValue] >= tgt->pending_commit_sig) {
                tgt->pending_commit_sig = 0;
            }
        }
    }
    if (tgt->pending_commit_cb3 != nil && [tgt->pending_commit_cb3 status] >= MTLCommandBufferStatusCompleted) {
        tgt->pending_commit_cb3 = nil;
    }
}

// CPU resident dedup helper (when run->arena_ring_ptr == NULL, e.g. preset="all" or synthetic tests)
static void resident_resolve_split(
    const uint32_t *ids, uint32_t n_routes, uint32_t top_k, uint32_t max_m,
    const uint32_t *res_blocks, const uint8_t *res_rates,
    MoeMetaSlot *slot, int32_t counts8[8]
) {
    // Group unique experts with r==3 FIRST, then r!=3
    struct Grp { uint32_t blk; uint8_t rate; uint32_t cnt; uint8_t orig[16]; };
    std::vector<Grp> g3, go;
    g3.reserve(n_routes);
    go.reserve(n_routes);
    for (uint32_t i = 0; i < n_routes; ++i) {
        uint32_t e = ids[i];
        uint32_t blk = res_blocks[e];
        uint8_t rt = res_rates[e];
        auto &vec = (rt == 3u) ? g3 : go;
        bool placed = false;
        for (auto &g : vec) {
            if (g.blk == blk && g.cnt < max_m) {
                g.orig[g.cnt++] = (uint8_t)i;
                placed = true;
                break;
            }
        }
        if (!placed) {
            Grp ng{blk, rt, 1u, {}};
            ng.orig[0] = (uint8_t)i;
            vec.push_back(ng);
        }
    }
    uint32_t n3u = (uint32_t)g3.size(), nou = (uint32_t)go.size();
    uint32_t u = 0, r3_idx = 0, ro_idx = 0;
    for (int pass_c1 = 1; pass_c1 >= 0; --pass_c1) {
        for (const auto &g : g3) {
            if ((g.cnt == 1u) != (pass_c1 != 0)) continue;
            slot->r_blocks[u] = g.blk;
            slot->r_rates[u] = g.rate;
            slot->r_cnt[u] = g.cnt;
            for (uint32_t m = 0; m < g.cnt; ++m) {
                uint8_t orig_r = g.orig[m];
                slot->r_slots[u * max_m + m] = (uint8_t)r3_idx;
                slot->r_tok[r3_idx] = (uint8_t)(orig_r / top_k);
                slot->inv_perm[orig_r] = r3_idx;
                r3_idx++;
            }
            u++;
        }
    }
    for (int pass_c1 = 1; pass_c1 >= 0; --pass_c1) {
        for (const auto &g : go) {
            if ((g.cnt == 1u) != (pass_c1 != 0)) continue;
            slot->r_blocks[u] = g.blk;
            slot->r_rates[u] = g.rate;
            slot->r_cnt[u] = g.cnt;
            for (uint32_t m = 0; m < g.cnt; ++m) {
                uint8_t orig_r = g.orig[m];
                slot->r_slots[u * max_m + m] = (uint8_t)ro_idx;
                slot->r_tok[r3_idx + ro_idx] = (uint8_t)(orig_r / top_k);
                slot->inv_perm[orig_r] = r3_idx + ro_idx;
                ro_idx++;
            }
            u++;
        }
    }
    counts8[0] = (int32_t)(n3u + nou);
    counts8[1] = (int32_t)(r3_idx + ro_idx);
    counts8[2] = 0;
    counts8[3] = 0;
    counts8[4] = (int32_t)n3u;
    counts8[5] = (int32_t)r3_idx;
    counts8[6] = 0;
    counts8[7] = 0;
}

static void enc_moe_split_group(
    const M5Enc &enc,
    const M5TargetEngine *eng,
    const LamqBufRef &slab,
    id<MTLBuffer> scratch,
    NSUInteger z1_off,
    NSUInteger moe_h_off,
    NSUInteger z2_off,
    NSUInteger moe_out_base_off,
    uint32_t out_route_offset, // 0 for ready, n_rr for pend
    id<MTLBuffer> meta_buf,
    NSUInteger blks_off,
    NSUInteger rts_off,
    NSUInteger cnts_off,
    NSUInteger slts_off,
    NSUInteger toks_off,
    uint32_t nu,
    uint32_t nr,
    uint32_t n3u,
    uint32_t n3r,
    uint32_t max_m
) {
    if (nu == 0u || nr == 0u) return;
    const M5PsoTable &ps = eng->ps;
    const uint32_t nou = nu - n3u;
    const uint32_t nor = nr - n3r;
    const NSUInteger oth_h_off  = moe_h_off + (NSUInteger)n3r * 4096u * 2u;
    const NSUInteger oth_z2_off = z2_off    + (NSUInteger)n3r * 4096u * 2u;

    // Scan 2-way cnt partition [cnt==1, cnt>=2] in ~5ns on CPU so c1 and hi (c2/c4/gen) run
    // concurrently in their tightest register-lean PSOs with ZERO extra barrier!
    const uint32_t *cnt_cpu = (const uint32_t *)((const uint8_t *)[meta_buf contents] + cnts_off);
    const uint8_t  *rt_cpu  = (const uint8_t *)[meta_buf contents] + rts_off;
    uint32_t n3u_c1 = 0u, max_r3_hi = 1u;
    if (n3u > 0u && n3r > 0u) {
        while (n3u_c1 < n3u && cnt_cpu[n3u_c1] == 1u) ++n3u_c1;
        for (uint32_t ui = n3u_c1; ui < n3u; ++ui) {
            if (cnt_cpu[ui] > max_r3_hi) max_r3_hi = cnt_cpu[ui];
        }
    }
    const uint32_t n3u_hi = n3u - n3u_c1;

    uint32_t nou_c1 = 0u, max_oth_hi = 1u;
    bool oth_has_low_r = false;
    if (nou > 0u && nor > 0u) {
        for (uint32_t ui = 0u; ui < nou; ++ui) {
            if (rt_cpu[n3u + ui] < 4u) { oth_has_low_r = true; break; }
        }
        if (!oth_has_low_r) {
            while (nou_c1 < nou && cnt_cpu[n3u + nou_c1] == 1u) ++nou_c1;
            for (uint32_t ui = nou_c1; ui < nou; ++ui) {
                if (cnt_cpu[n3u + ui] > max_oth_hi) max_oth_hi = cnt_cpu[n3u + ui];
            }
        }
    }
    const uint32_t nou_hi = nou - nou_c1;

    id<MTLComputePipelineState> pso_r3_w1_hi = (max_r3_hi <= 2u && ps.p_r3_w1_c2) ? ps.p_r3_w1_c2
                                             : ((max_r3_hi <= 4u && ps.p_r3_w1_c4) ? ps.p_r3_w1_c4 : ps.p_r3_w1);
    id<MTLComputePipelineState> pso_r3_w2_hi = (max_r3_hi <= 2u && ps.p_r3_w2_c2) ? ps.p_r3_w2_c2
                                             : ((max_r3_hi <= 4u && ps.p_r3_w2_c4) ? ps.p_r3_w2_c4 : ps.p_r3_w2);
    id<MTLComputePipelineState> pso_mx_w1_hi = oth_has_low_r ? ps.p_mixed_w1
                                             : ((max_oth_hi <= 2u && ps.p_mixed_w1_c2) ? ps.p_mixed_w1_c2
                                                : ((max_oth_hi <= 4u && ps.p_mixed_w1_c4) ? ps.p_mixed_w1_c4 : ps.p_mixed_w1));
    id<MTLComputePipelineState> pso_mx_w2_hi = oth_has_low_r ? ps.p_mixed_w2
                                             : ((max_oth_hi <= 2u && ps.p_mixed_w2_c2) ? ps.p_mixed_w2_c2
                                                : ((max_oth_hi <= 4u && ps.p_mixed_w2_c4) ? ps.p_mixed_w2_c4 : ps.p_mixed_w2));

    // Wave 1 (ALL CONCURRENT): r3_w1_{c1,hi} || mixed_w1_{c1,hi}
    if (n3u_c1 > 0u && n3r > 0u) {
        M5MoeDedupParams mp{max_m, n3u_c1};
        enc.set_pso(ps.p_r3_w1_c1 ? ps.p_r3_w1_c1 : ps.p_r3_w1);
        enc.set_buf(0, scratch, z1_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off);
        enc.set_buf(3, meta_buf, cnts_off);
        enc.set_buf(4, meta_buf, slts_off);
        enc.set_buf(5, meta_buf, toks_off);
        enc.set_buf(6, eng->fiber128_shared);
        enc.set_buf(7, scratch, moe_h_off);
        enc.set_bytes(8, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(ps.p_r3_w1_c1 ? 64u : 128u, n3u_c1, 1), MTLSizeMake(256, 1, 1));
    }
    if (n3u_hi > 0u && n3r > 0u) {
        M5MoeDedupParams mp{max_m, n3u_hi};
        enc.set_pso(pso_r3_w1_hi);
        enc.set_buf(0, scratch, z1_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)n3u_c1 * 4u);
        enc.set_buf(3, meta_buf, cnts_off + (NSUInteger)n3u_c1 * 4u);
        enc.set_buf(4, meta_buf, slts_off + (NSUInteger)n3u_c1 * max_m);
        enc.set_buf(5, meta_buf, toks_off);
        enc.set_buf(6, eng->fiber128_shared);
        enc.set_buf(7, scratch, moe_h_off);
        enc.set_bytes(8, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(128u, n3u_hi, 1), MTLSizeMake(256, 1, 1));
    }
    if (nou_c1 > 0u && nor > 0u) {
        M5MoeDedupParams mp{max_m, nou_c1};
        enc.set_pso(ps.p_mixed_w1_c1 ? ps.p_mixed_w1_c1 : ps.p_mixed_w1);
        enc.set_buf(0, scratch, z1_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)n3u * 4u);
        enc.set_buf(3, meta_buf, rts_off + (NSUInteger)n3u);
        enc.set_buf(4, meta_buf, cnts_off + (NSUInteger)n3u * 4u);
        enc.set_buf(5, meta_buf, slts_off + (NSUInteger)n3u * max_m);
        enc.set_buf(6, meta_buf, toks_off + (NSUInteger)n3r);
        enc.set_buf(7, eng->mixed_shifts);
        enc.set_buf(8, eng->mixed_books);
        enc.set_buf(9, eng->fiber128_shared);
        enc.set_buf(10, eng->fiber128_r1);
        enc.set_buf(11, scratch, oth_h_off);
        enc.set_bytes(12, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(128u, nou_c1, 1), MTLSizeMake(256, 1, 1));
    }
    if (nou_hi > 0u && nor > 0u) {
        M5MoeDedupParams mp{max_m, nou_hi};
        const uint32_t o_base = n3u + nou_c1;
        enc.set_pso(pso_mx_w1_hi);
        enc.set_buf(0, scratch, z1_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)o_base * 4u);
        enc.set_buf(3, meta_buf, rts_off + (NSUInteger)o_base);
        enc.set_buf(4, meta_buf, cnts_off + (NSUInteger)o_base * 4u);
        enc.set_buf(5, meta_buf, slts_off + (NSUInteger)o_base * max_m);
        enc.set_buf(6, meta_buf, toks_off + (NSUInteger)n3r);
        enc.set_buf(7, eng->mixed_shifts);
        enc.set_buf(8, eng->mixed_books);
        enc.set_buf(9, eng->fiber128_shared);
        enc.set_buf(10, eng->fiber128_r1);
        enc.set_buf(11, scratch, oth_h_off);
        enc.set_bytes(12, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(128u, nou_hi, 1), MTLSizeMake(256, 1, 1));
    }
    enc.barrier();

    // Wave 2: Single merged qhad4096 across ALL nr routes (both r3 and mixed)!
    enc.set_pso(ps.p_qhad4096);
    enc.set_buf(0, scratch, moe_h_off);
    enc.set_buf(1, eng->signs_4096);
    enc.set_buf(2, scratch, z2_off);
    enc.dispatch(MTLSizeMake(nr, 1, 1), MTLSizeMake(256, 1, 1));
    enc.barrier();

    // Wave 3 (ALL CONCURRENT): r3_w2_{c1,hi} || mixed_w2_{c1,hi}
    if (n3u_c1 > 0u && n3r > 0u) {
        M5MoeDedupParams mp{max_m, n3u_c1};
        NSUInteger dst_off = moe_out_base_off + (NSUInteger)out_route_offset * 768u * 2u;
        enc.set_pso(ps.p_r3_w2_c1 ? ps.p_r3_w2_c1 : ps.p_r3_w2);
        enc.set_buf(0, scratch, z2_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off);
        enc.set_buf(3, meta_buf, cnts_off);
        enc.set_buf(4, meta_buf, slts_off);
        enc.set_buf(5, eng->fiber128_shared);
        enc.set_buf(6, scratch, dst_off);
        enc.set_bytes(7, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(24u, n3u_c1, 1), MTLSizeMake(256, 1, 1));
    }
    if (n3u_hi > 0u && n3r > 0u) {
        M5MoeDedupParams mp{max_m, n3u_hi};
        NSUInteger dst_off = moe_out_base_off + (NSUInteger)out_route_offset * 768u * 2u;
        enc.set_pso(pso_r3_w2_hi);
        enc.set_buf(0, scratch, z2_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)n3u_c1 * 4u);
        enc.set_buf(3, meta_buf, cnts_off + (NSUInteger)n3u_c1 * 4u);
        enc.set_buf(4, meta_buf, slts_off + (NSUInteger)n3u_c1 * max_m);
        enc.set_buf(5, eng->fiber128_shared);
        enc.set_buf(6, scratch, dst_off);
        enc.set_bytes(7, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(24u, n3u_hi, 1), MTLSizeMake(256, 1, 1));
    }
    if (nou_c1 > 0u && nor > 0u) {
        M5MoeDedupParams mp{max_m, nou_c1};
        NSUInteger dst_off = moe_out_base_off + (NSUInteger)(out_route_offset + n3r) * 768u * 2u;
        enc.set_pso(ps.p_mixed_w2_c1 ? ps.p_mixed_w2_c1 : ps.p_mixed_w2);
        enc.set_buf(0, scratch, oth_z2_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)n3u * 4u);
        enc.set_buf(3, meta_buf, rts_off + (NSUInteger)n3u);
        enc.set_buf(4, meta_buf, cnts_off + (NSUInteger)n3u * 4u);
        enc.set_buf(5, meta_buf, slts_off + (NSUInteger)n3u * max_m);
        enc.set_buf(6, eng->mixed_shifts);
        enc.set_buf(7, eng->mixed_books);
        enc.set_buf(8, eng->fiber128_shared);
        enc.set_buf(9, eng->fiber128_r1);
        enc.set_buf(10, scratch, dst_off);
        enc.set_bytes(11, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(24u, nou_c1, 1), MTLSizeMake(256, 1, 1));
    }
    if (nou_hi > 0u && nor > 0u) {
        M5MoeDedupParams mp{max_m, nou_hi};
        const uint32_t o_base = n3u + nou_c1;
        NSUInteger dst_off = moe_out_base_off + (NSUInteger)(out_route_offset + n3r) * 768u * 2u;
        enc.set_pso(pso_mx_w2_hi);
        enc.set_buf(0, scratch, oth_z2_off);
        enc.set_buf(1, slab);
        enc.set_buf(2, meta_buf, blks_off + (NSUInteger)o_base * 4u);
        enc.set_buf(3, meta_buf, rts_off + (NSUInteger)o_base);
        enc.set_buf(4, meta_buf, cnts_off + (NSUInteger)o_base * 4u);
        enc.set_buf(5, meta_buf, slts_off + (NSUInteger)o_base * max_m);
        enc.set_buf(6, eng->mixed_shifts);
        enc.set_buf(7, eng->mixed_books);
        enc.set_buf(8, eng->fiber128_shared);
        enc.set_buf(9, eng->fiber128_r1);
        enc.set_buf(10, scratch, dst_off);
        enc.set_bytes(11, &mp, sizeof(mp));
        enc.dispatch(MTLSizeMake(24u, nou_hi, 1), MTLSizeMake(256, 1, 1));
    }
}

extern "C" M5TargetEngine *m5_target_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5TargetDesc *desc,
    char *err_buf,
    size_t err_cap
) {
    if (!desc || !desc->blocks || desc->n_blocks == 0u || !common_metal_src || !m5_metal_src) return nullptr;
    @autoreleasepool {
        LamqMetalContext *ctx = lamq_metal_create(archive_path);
        if (!ctx) return nullptr;
        if (lamq_metal_compile_source(ctx, "common", common_metal_src, err_buf, err_cap) != 0) {
            lamq_metal_destroy(ctx);
            return nullptr;
        }
        if (lamq_metal_compile_source(ctx, "mistral5", m5_metal_src, err_buf, err_cap) != 0) {
            lamq_metal_destroy(ctx);
            return nullptr;
        }
        lamq_metal_save_archive(ctx);

        auto *eng = new M5TargetEngine();
        eng->ctx = ctx;
        if (!eng->ps.init(ctx, true)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing required mistral5 target PSO");
            delete eng;
            lamq_metal_destroy(ctx);
            return nullptr;
        }

        eng->dim = desc->dim;
        eng->streams = desc->streams;
        eng->heads = desc->heads;
        eng->head_dim = desc->head_dim;
        eng->linear_heads = desc->linear_heads;
        eng->index_heads = desc->index_heads;
        eng->index_dim = desc->index_dim;
        eng->index_topk = desc->index_topk;
        eng->experts = desc->experts;
        eng->top_k = desc->top_k;
        eng->latent = desc->latent;
        eng->expert_hidden = desc->expert_hidden;
        eng->vocab_size = desc->vocab_size;
        eng->fp8_kv = desc->fp8_kv != 0;
        eng->fp8_index = desc->fp8_index != 0;
        eng->norm_eps = desc->norm_eps;
        eng->index_eps = desc->index_eps;

        eng->readout_reader = wrap_view(ctx, desc->readout_reader);
        eng->final_norm = wrap_view(ctx, desc->final_norm);
        eng->mixed_books = wrap_view(ctx, desc->mixed_books);
        eng->mixed_shifts = wrap_view(ctx, desc->mixed_shifts);
        eng->fiber128_shared = wrap_view(ctx, desc->fiber128_shared);
        eng->fiber128_r1 = wrap_view(ctx, desc->fiber128_r1);
        eng->signs_768 = wrap_view(ctx, desc->signs_768);
        eng->signs_4096 = wrap_view(ctx, desc->signs_4096);
        eng->lm_head = wrap_lin(ctx, desc->lm_head);
        eng->hot_embed_rows = desc->hot_embed_rows;
        eng->hot_embed_table = ctx->wrap(desc->hot_embed_table, false, desc->hot_embed_file_backed);

        eng->blocks.resize(desc->n_blocks);
        for (uint32_t bi = 0; bi < desc->n_blocks; ++bi) {
            const M5TargetBlockDesc &sd = desc->blocks[bi];
            TargetBlock &tb = eng->blocks[bi];
            tb.layer_idx = sd.layer_idx;
            tb.is_dsa = sd.is_dsa;
            tb.ffn_kind = sd.ffn_kind;
            tb.arena_layer_idx = sd.arena_layer_idx;
            tb.next_moe_block = sd.next_moe_block;
            tb.la_only_block = sd.la_only_block;

            tb.attn_reader = wrap_view(ctx, sd.attn_reader);
            tb.attn_norm = wrap_view(ctx, sd.attn_norm);
            tb.attn_write_w = wrap_view(ctx, sd.attn_write_w);
            tb.attn_keep_w = wrap_view(ctx, sd.attn_keep_w);

            if (!tb.is_dsa) {
                tb.gdp_ordinal = (int32_t)eng->n_gdp_blocks++;
                tb.gdp_qkv_gate = wrap_lin(ctx, sd.gdp_qkv_gate);
                tb.gdp_wq = wrap_lin(ctx, sd.gdp_wq);
                tb.gdp_wk = wrap_lin(ctx, sd.gdp_wk);
                tb.gdp_wv = wrap_lin(ctx, sd.gdp_wv);
                tb.gdp_wo_gate = wrap_lin(ctx, sd.gdp_wo_gate);
                tb.gdp_decay_beta = wrap_lin(ctx, sd.gdp_decay_beta);
                tb.gdp_w_decay = wrap_lin(ctx, sd.gdp_w_decay);
                tb.gdp_w_beta = wrap_lin(ctx, sd.gdp_w_beta);
                tb.gdp_wo = wrap_lin(ctx, sd.gdp_wo);
                tb.gdp_conv = wrap_view(ctx, sd.gdp_conv);
                tb.gdp_a_log = wrap_view(ctx, sd.gdp_a_log);
                tb.gdp_dt_bias = wrap_view(ctx, sd.gdp_dt_bias);
                tb.gdp_o_norm = wrap_view(ctx, sd.gdp_o_norm);
            } else {
                tb.dsa.wq = wrap_lin(ctx, sd.dsa_wq);
                tb.dsa.kv = wrap_lin(ctx, sd.dsa_kv);
                tb.dsa.wk = wrap_lin(ctx, sd.dsa_wk);
                tb.dsa.wv = wrap_lin(ctx, sd.dsa_wv);
                tb.dsa.wo = wrap_lin(ctx, sd.dsa_wo);
                tb.dsa.idx_kn_w = wrap_view(ctx, sd.idx_k_norm_w);
                tb.dsa.idx_kn_b = wrap_view(ctx, sd.idx_k_norm_b);
                tb.dsa.idx_qn_w = wrap_view(ctx, sd.idx_q_norm_w);
                tb.dsa.idx_qn_b = wrap_view(ctx, sd.idx_q_norm_b);
                tb.dsa.idx_wk = wrap_lin(ctx, sd.idx_wk);
                tb.dsa.idx_wq_b = wrap_lin(ctx, sd.idx_wq_b);
                tb.dsa.idx_weights_proj = wrap_view(ctx, sd.idx_weights_proj);
            }

            if (tb.ffn_kind == 1) {
                tb.dense_reader = wrap_view(ctx, sd.dense_reader);
                tb.dense_norm = wrap_view(ctx, sd.dense_norm);
                tb.dense_write_w = wrap_view(ctx, sd.dense_write_w);
                tb.dense_keep_w = wrap_view(ctx, sd.dense_keep_w);
                tb.dense_w1 = wrap_lin(ctx, sd.dense_w1);
                tb.dense_w2 = wrap_lin(ctx, sd.dense_w2);
            } else if (tb.ffn_kind == 2) {
                tb.moe_ordinal = (int32_t)eng->n_moe_blocks++;
                tb.sc_reader = wrap_view(ctx, sd.sc_reader);
                tb.sc_pre_norm = wrap_view(ctx, sd.sc_pre_norm);
                tb.gate = wrap_lin(ctx, sd.gate);
                tb.router_biases = wrap_view(ctx, sd.router_biases);
                tb.down_proj = wrap_lin(ctx, sd.down_proj);
                tb.routed_norm = wrap_view(ctx, sd.routed_norm);
                tb.up_proj = wrap_lin(ctx, sd.up_proj);
                tb.ffn_reader = wrap_view(ctx, sd.ffn_reader);
                tb.ffn_norm = wrap_view(ctx, sd.ffn_norm);
                tb.ffn_write_w = wrap_view(ctx, sd.ffn_write_w);
                tb.ffn_keep_w = wrap_view(ctx, sd.ffn_keep_w);
                tb.sh_w1 = wrap_lin(ctx, sd.sh_w1);
                tb.sh_w2 = wrap_lin(ctx, sd.sh_w2);
                tb.res_slab = ctx->wrap(sd.res_slab, false, sd.res_slab_file_backed);
                tb.res_blocks_cpu = (const uint32_t *)(uintptr_t)sd.res_blocks.ptr;
                tb.res_rates_cpu = (const uint8_t *)(uintptr_t)sd.res_rates.ptr;
            }
        }

        ctx->flush_file_residency();
        size_t meta_sz = lamq_align_up((size_t)std::max(1u, eng->n_moe_blocks) * sizeof(MoeMetaSlot), 256u);
        eng->argmax_io_off = meta_sz;
        eng->io_slot_bytes = lamq_align_up((size_t)8u * (size_t)eng->dim * 2u, 256u);
        eng->x_io_off = lamq_align_up(eng->argmax_io_off + 4096u, 256u);
        eng->hout_io_off[0] = eng->x_io_off + eng->io_slot_bytes;
        eng->hout_io_off[1] = eng->hout_io_off[0] + eng->io_slot_bytes;
        eng->c5_sval_shared_off = lamq_align_up(eng->hout_io_off[1] + eng->io_slot_bytes, 256u);
        eng->c5_sid_shared_off = lamq_align_up(eng->c5_sval_shared_off + (size_t)8u * 4096u * 4u, 256u);
        size_t total_meta = lamq_align_up(eng->c5_sid_shared_off + (size_t)8u * 4096u * 4u, 16384u);
        eng->meta_buf = [ctx->device newBufferWithLength:total_meta options:MTLResourceStorageModeShared];
        if (eng->meta_buf) ctx->ensure_resident_static(eng->meta_buf);

        const char *m4_env = getenv("LAMQ_M5_TARGET_MTL4");
        const bool want_m4 = !(m4_env != nullptr && m4_env[0] == '0');
        if (want_m4 && ctx->supports_metal4 && ctx->queue4_obj != nil && ctx->sync_event != nil) {
            if (@available(macOS 26.0, *)) {
                bool ok = true;
                MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = 31;
                for (uint32_t si = 0; si < M5TargetEngine::kM4RingN; ++si) {
                    NSError *m4err = nil;
                    id<MTL4CommandAllocator> a4 = [ctx->device newCommandAllocator];
                    id<MTL4CommandBuffer> cb4 = [ctx->device newCommandBuffer];
                    id<MTL4ArgumentTable> argt = [ctx->device newArgumentTableWithDescriptor:atd error:&m4err];
                    if (!a4 || !cb4 || !argt) { ok = false; break; }
                    eng->m4_allocs[si] = a4;
                    eng->m4_cbs[si] = cb4;
                    eng->m4_argts[si] = argt;
                    eng->m4_slot_sig[si] = 0;
                }
                eng->use_mtl4_target = ok;
            }
        }
        return eng;
    }
}

extern "C" void m5_target_destroy(M5TargetEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        if (ctx) {
            if (eng->meta_buf) ctx->remove_resident_static(eng->meta_buf);
            if (eng->sparse_buf) ctx->remove_resident_static(eng->sparse_buf);
            if (eng->logits_scratch) ctx->remove_resident_static(eng->logits_scratch);
            if (eng->delta_buf) ctx->remove_resident_static(eng->delta_buf);
            if (eng->cached_arena_slab.buf) ctx->remove_resident_static(eng->cached_arena_slab.buf);
        }
        delete eng;
        lamq_metal_destroy(ctx);
    }
}

extern "C" void m5_target_sync(M5TargetEngine *eng) {
    if (!eng) return;
    @autoreleasepool { eng->wait_pending_commit(); }
}

extern "C" void m5_target_invalidate_cache(M5TargetEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->wait_pending_commit();
        eng->ctx->clear_dynamic_maps();
    }
}

extern "C" void m5_target_suspend_residency(M5TargetEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->wait_pending_commit();
        if (eng->cached_arena_slab.buf) {
            eng->ctx->remove_resident_static(eng->cached_arena_slab.buf);
            eng->cached_arena_slab = {nil, 0, 0};
            eng->cached_arena_ptr = 0;
            eng->cached_arena_bytes = 0;
        }
        eng->ctx->suspend_residency();
    }
}

extern "C" void m5_target_release_file_residency(M5TargetEngine *eng) {
    if (!eng) return;
    eng->wait_pending_commit();
    m5_set_file_residency(eng->ctx, false);
}

extern "C" double m5_target_last_gpu_ms(const M5TargetEngine *eng) {
    return eng ? eng->last_gpu_ms : 0.0;
}

extern "C" uint32_t m5_target_last_io_waits(const M5TargetEngine *eng) {
    return eng ? eng->last_io_waits : 0u;
}

extern "C" uint64_t m5_target_hout_ptr(const M5TargetEngine *eng) {
    if (!eng || !eng->meta_buf) return 0ULL;
    const uint8_t *base = (const uint8_t *)[eng->meta_buf contents];
    return (uint64_t)(uintptr_t)(base + eng->hout_io_off[eng->hout_cur]);
}

extern "C" int m5_target_commit_deltas(
    M5TargetEngine *eng,
    uint32_t count,
    const M5GdpCacheViews *gdp_caches,
    uint32_t n_blocks,
    int32_t  wait_complete
) {
    if (!eng || !eng->delta_buf || !gdp_caches || n_blocks != eng->blocks.size()) return -1;
    if (count == 0u) return 0;
    @autoreleasepool {
        eng->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        bool any_replayed = false;
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];
            if (!tb.is_dsa && tb.gdp_ordinal >= 0 && tb.gdp_ordinal < 64 && eng->saved_delta_L_per_gdp[tb.gdp_ordinal] > count) {
                any_replayed = true;
                break;
            }
        }
        if (!any_replayed) return 0;

        LamqMtl4Pass pass;
        if (!pass.begin_aux(ctx, true)) return -5;
        M5Enc enc{&pass, nil, true};
        const uint32_t H = eng->linear_heads;
        const uint32_t WD = H * 704u;

        // ALL 32 GDP layers' replay_deltas + replay_window touch disjoint buffers -> 100% concurrent!
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];
            if (tb.is_dsa || tb.gdp_ordinal < 0 || tb.gdp_ordinal >= 64) continue;
            uint32_t logged_L = eng->saved_delta_L_per_gdp[tb.gdp_ordinal];
            if (logged_L <= count) continue;
            LamqBufRef cw = wrap_view(ctx, gdp_caches[bi].window, true);
            LamqBufRef cs = wrap_view(ctx, gdp_caches[bi].state, true);
            if (!cw.buf || !cs.buf) continue;
            NSUInteger lbase = (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride;

            M5Dims4 ds{count, H, 0u, 0u};
            enc.set_pso(eng->ps.p_gdp_replay_deltas);
            enc.set_buf(0, eng->delta_buf, lbase + eng->off_d_old_state);
            enc.set_buf(1, eng->delta_buf, lbase + eng->off_d_flog);
            enc.set_buf(2, eng->delta_buf, lbase + eng->off_d_klog);
            enc.set_buf(3, eng->delta_buf, lbase + eng->off_d_elog);
            enc.set_buf(4, cs);
            enc.set_bytes(5, &ds, sizeof(ds));
            enc.dispatch(MTLSizeMake(H, 1, 1), MTLSizeMake(256, 1, 1));

            M5Dims4 dw{count, WD, 0u, 0u};
            enc.set_pso(eng->ps.p_gdp_replay_window);
            enc.set_buf(0, eng->delta_buf, lbase + eng->off_d_old_win);
            enc.set_buf(1, eng->delta_buf, lbase + eng->off_d_wlog);
            enc.set_buf(2, cw);
            enc.set_bytes(3, &dw, sizeof(dw));
            enc.dispatch(MTLSizeMake((WD + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        }

        if (wait_complete != 0) {
            return (pass.commit_and_wait() == 0) ? 0 : -10;
        }
        if (pass.commit_async() != 0) return -10;
        if (pass.use_mtl4) eng->pending_commit_sig = pass.async_sig;
        else eng->pending_commit_cb3 = pass.cb3;
        return 0;
    }
}

extern "C" int m5_target_commit_tree_path(
    M5TargetEngine *eng,
    uint32_t start_pos,
    uint32_t count,
    const uint32_t *path_nodes,
    const M5GdpCacheViews *gdp_caches,
    const M5DsaCacheViews *dsa_caches,
    uint32_t n_blocks,
    int32_t  wait_complete
) {
    if (!eng || !eng->delta_buf || !path_nodes || !gdp_caches || !dsa_caches || n_blocks != eng->blocks.size()) return -1;
    if (count == 0u || count > 8u) return -1;
    @autoreleasepool {
        eng->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        LamqMtl4Pass pass;
        if (!pass.begin_aux(ctx, true)) return -5;
        M5Enc enc{&pass, nil, true};
        const uint32_t H = eng->linear_heads;
        const uint32_t WD = H * 704u;

        bool needs_dsa_compact = false;
        if (count > 1u) {
            for (uint32_t i = 0u; i < count; ++i) {
                if (path_nodes[i] != i) { needs_dsa_compact = true; break; }
            }
        }

        // ALL 32 GDP layers + 8 DSA layers touch disjoint buffers -> 100% concurrent in 1 CB!
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];
            if (!tb.is_dsa) {
                if (tb.gdp_ordinal < 0 || tb.gdp_ordinal >= 64) continue;
                LamqBufRef cw = wrap_view(ctx, gdp_caches[bi].window, true);
                LamqBufRef cs = wrap_view(ctx, gdp_caches[bi].state, true);
                if (!cw.buf || !cs.buf) continue;
                NSUInteger lbase = (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride;

                M5GdpPathParams ps{};
                ps.count = count; ps.M = H;
                memcpy(ps.path, path_nodes, count * sizeof(uint32_t));
                enc.set_pso(eng->ps.p_gdp_replay_deltas_path);
                enc.set_buf(0, cs);
                enc.set_buf(1, eng->delta_buf, lbase + eng->off_d_flog);
                enc.set_buf(2, eng->delta_buf, lbase + eng->off_d_klog);
                enc.set_buf(3, eng->delta_buf, lbase + eng->off_d_elog);
                enc.set_bytes(4, &ps, sizeof(ps));
                enc.dispatch(MTLSizeMake(H, 1, 1), MTLSizeMake(256, 1, 1));

                M5GdpPathParams pw{};
                pw.count = count; pw.M = WD;
                memcpy(pw.path, path_nodes, count * sizeof(uint32_t));
                enc.set_pso(eng->ps.p_gdp_replay_window_path);
                enc.set_buf(0, cw);
                enc.set_buf(1, eng->delta_buf, lbase + eng->off_d_wlog);
                enc.set_bytes(2, &pw, sizeof(pw));
                enc.dispatch(MTLSizeMake((WD + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (needs_dsa_compact) {
                auto enc_compact = [&](const LamqBufRef &ref, uint32_t stride, bool is_u16) {
                    if (!ref.buf || stride == 0u) return;
                    M5DsaCompactParams cp{};
                    cp.start_pos = start_pos; cp.count = count; cp.stride = stride;
                    memcpy(cp.path, path_nodes, count * sizeof(uint32_t));
                    enc.set_pso(is_u16 ? eng->ps.p_dsa_compact_u16 : eng->ps.p_dsa_compact_u8);
                    enc.set_buf(0, ref);
                    enc.set_bytes(1, &cp, sizeof(cp));
                    enc.dispatch(MTLSizeMake((stride + 63u) / 64u, 1, 1), MTLSizeMake(64, 1, 1));
                };
                LamqBufRef ck  = wrap_view(ctx, dsa_caches[bi].k, true);
                LamqBufRef cks = wrap_view(ctx, dsa_caches[bi].k_scale, true);
                LamqBufRef cv  = wrap_view(ctx, dsa_caches[bi].v, true);
                LamqBufRef cvs = wrap_view(ctx, dsa_caches[bi].v_scale, true);
                LamqBufRef cik = wrap_view(ctx, dsa_caches[bi].ik, true);
                LamqBufRef ciks = wrap_view(ctx, dsa_caches[bi].ik_scale, true);
                enc_compact(ck, eng->head_dim, !eng->fp8_kv);
                enc_compact(cv, eng->head_dim, !eng->fp8_kv);
                if (eng->fp8_kv) {
                    uint32_t kv_s = eng->head_dim / 128u;
                    enc_compact(cks, kv_s, false);
                    enc_compact(cvs, kv_s, false);
                }
                enc_compact(cik, eng->index_dim, false);
                enc_compact(ciks, eng->index_dim / 128u, false);
            }
        }
        if (wait_complete != 0) {
            return (pass.commit_and_wait() == 0) ? 0 : -10;
        }
        if (pass.commit_async() != 0) return -10;
        if (pass.use_mtl4) eng->pending_commit_sig = pass.async_sig;
        else eng->pending_commit_cb3 = pass.cb3;
        return 0;
    }
}

extern "C" int m5_target_step(
    M5TargetEngine *eng,
    uint32_t T_init,
    LamqPtrView x_bf16,
    const M5TargetRunState *run,
    LamqPtrView out_h_bf16,
    uint32_t *out_t_actual,
    int32_t  score_mode,
    LamqPtrView out_logits_f32,
    uint32_t *out_argmax_ids
) {
    if (!eng || T_init < 1u || T_init > 8u || !run || run->n_blocks != eng->blocks.size() || !eng->meta_buf) return -1;
    @autoreleasepool {
        eng->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        m5_set_file_residency(ctx, true);
        const size_t x_nbytes = (size_t)T_init * (size_t)eng->dim * 2u;
        if (x_nbytes > eng->io_slot_bytes) return -2;
        uint8_t *meta_base = (uint8_t *)[eng->meta_buf contents];
        bool gather_hot = (run->use_hot_embed != 0 && eng->hot_embed_table.buf != nil);
        if (gather_hot) {
            for (uint32_t t = 0; t < T_init; ++t) {
                if (run->token_ids[t] >= eng->hot_embed_rows) { gather_hot = false; break; }
            }
        }
        if (gather_hot) {
            memcpy(meta_base + eng->argmax_io_off + 768u, run->token_ids, (size_t)T_init * sizeof(uint32_t));
        } else {
            if (!x_bf16.ptr) return -2;
            memcpy(meta_base + eng->x_io_off, (const void *)(uintptr_t)x_bf16.ptr, x_nbytes);
        }
        eng->hout_cur ^= 1u;
        const size_t cur_hout_off = eng->hout_io_off[eng->hout_cur];
        eng->last_c5_sampled_ok = false;
        eng->last_c5_T = 0;
        LamqBufRef bx{eng->meta_buf, (NSUInteger)eng->x_io_off, (NSUInteger)x_nbytes};
        LamqBufRef bhout{eng->meta_buf, (NSUInteger)cur_hout_off, (NSUInteger)x_nbytes};

        const bool use_m4 = eng->use_mtl4_target;
        LamqBufRef b_logits_out{nil, 0, 0};
        if (score_mode == 2) {
            b_logits_out = ctx->wrap_fresh(out_logits_f32, use_m4);
            if (!b_logits_out.buf) return -2;
        }
        struct ScopedDynCleanup {
            LamqMetalContext *c = nullptr;
            id<MTLBuffer> b = nil;
            ~ScopedDynCleanup() { if (c && b) c->remove_resident_dynamic(b); }
        } logits_cleanup{use_m4 ? ctx : nullptr, b_logits_out.buf};

        const bool use_arena = (run->arena_ring_ptr != nullptr && run->arena_lib_handle != nullptr);
        LamqBufRef arena_slab{nil, 0, 0};
        if (use_arena) {
            if (!eng->arena_fns.bind(run->arena_lib_handle)) return -4;
            if (eng->cached_arena_slab.buf == nil
                || eng->cached_arena_ptr != run->arena_slab.ptr
                || eng->cached_arena_bytes != run->arena_slab.nbytes) {
                if (eng->cached_arena_slab.buf) {
                    ctx->remove_resident_static(eng->cached_arena_slab.buf);
                    eng->cached_arena_slab = {nil, 0, 0};
                    ctx->flush_static_residency();
                }
                eng->cached_arena_slab = ctx->wrap_fresh(run->arena_slab, false);
                eng->cached_arena_ptr = run->arena_slab.ptr;
                eng->cached_arena_bytes = run->arena_slab.nbytes;
                if (eng->cached_arena_slab.buf) ctx->ensure_resident_static(eng->cached_arena_slab.buf);
            }
            arena_slab = eng->cached_arena_slab;
            if (!arena_slab.buf) return -2;
        }

        const bool is_tree = (run->is_tree != 0);
        const bool save_delta = is_tree || (run->save_delta != 0 && T_init >= 2u);
        memset(eng->saved_delta_L_per_gdp, 0, sizeof(eng->saved_delta_L_per_gdp));
        if (save_delta) {
            if (!eng->ensure_delta_buf()) return -3;
        }

        // Pre-wrap dynamic cache views for all blocks
        const uint32_t NB = run->n_blocks;
        std::vector<LamqBufRef> gdp_win(NB), gdp_st(NB);
        std::vector<LamqBufRef> dsa_k(NB), dsa_ks(NB), dsa_v(NB), dsa_vs(NB), dsa_ik(NB), dsa_iks(NB);
        for (uint32_t bi = 0; bi < NB; ++bi) {
            if (!eng->blocks[bi].is_dsa) {
                gdp_win[bi] = wrap_view(ctx, run->gdp_caches[bi].window, true);
                gdp_st[bi] = wrap_view(ctx, run->gdp_caches[bi].state, true);
                if (!gdp_win[bi].buf || !gdp_st[bi].buf) return -2;
            } else {
                dsa_k[bi] = wrap_view(ctx, run->dsa_caches[bi].k, true);
                dsa_ks[bi] = wrap_view(ctx, run->dsa_caches[bi].k_scale, true);
                dsa_v[bi] = wrap_view(ctx, run->dsa_caches[bi].v, true);
                dsa_vs[bi] = wrap_view(ctx, run->dsa_caches[bi].v_scale, true);
                dsa_ik[bi] = wrap_view(ctx, run->dsa_caches[bi].ik, true);
                dsa_iks[bi] = wrap_view(ctx, run->dsa_caches[bi].ik_scale, true);
                if (!dsa_k[bi].buf || !dsa_v[bi].buf || !dsa_ik[bi].buf || !dsa_iks[bi].buf) return -2;
            }
        }

        // Allocate single static private scratch layout for T_init
        const uint32_t D = eng->dim;
        const uint32_t H = eng->linear_heads;
        const uint32_t qkv_stride = H * (128u + 384u + 192u + 64u); // 18432
        const uint32_t max_routes = T_init * eng->top_k;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(off, 256u);
            off = r + bytes;
            return r;
        };
        NSUInteger streams_off    = alloc((size_t)T_init * eng->streams * D * 2u);
        NSUInteger x_mix_off      = alloc((size_t)T_init * D * 2u);
        NSUInteger mix_out_off    = alloc((size_t)T_init * D * 2u);
        NSUInteger qkvg_off       = alloc((size_t)T_init * qkv_stride * 2u);
        NSUInteger db_off         = alloc((size_t)T_init * 4u * H * 2u);
        NSUInteger gdp_z_off      = alloc((size_t)T_init * H * 64u * 2u);
        NSUInteger ffn_x_off      = alloc((size_t)T_init * D * 2u);
        NSUInteger ffn_mid_off    = alloc((size_t)T_init * 12288u * 2u);
        NSUInteger sh_out_off     = alloc((size_t)T_init * D * 2u);
        NSUInteger sc_off         = alloc((size_t)T_init * D * 2u);
        NSUInteger sc_next_off    = alloc((size_t)T_init * D * 2u);
        NSUInteger gate_lg_off    = alloc((size_t)T_init * eng->experts * 4u);
        NSUInteger gate_lg_b_off  = alloc((size_t)T_init * eng->experts * 4u);
        NSUInteger wts_off        = alloc((size_t)max_routes * 4u);
        NSUInteger wts_next_off   = alloc((size_t)max_routes * 4u);
        NSUInteger lat_off        = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger z1_off         = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger moe_h_off      = alloc((size_t)max_routes * eng->expert_hidden * 2u);
        NSUInteger z2_off         = alloc((size_t)max_routes * eng->expert_hidden * 2u);
        NSUInteger moe_out_off    = alloc((size_t)max_routes * eng->latent * 2u);
        NSUInteger moe_z_off      = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger routed_off     = alloc((size_t)T_init * D * 2u);
        NSUInteger tmp_q_off      = alloc((size_t)T_init * H * 128u * 2u);
        NSUInteger tmp_k_off      = alloc((size_t)T_init * 3u * H * 128u * 2u);
        NSUInteger tmp_v_off      = alloc((size_t)T_init * 3u * H * 64u * 2u);
        NSUInteger tmp_g_off      = alloc((size_t)T_init * H * 64u * 2u);
        NSUInteger tmp_dec_off    = alloc((size_t)T_init * H * 2u);
        NSUInteger tmp_bet_off    = alloc((size_t)T_init * 3u * H * 2u);
        NSUInteger am_pids_off    = alloc((size_t)T_init * 64u * 4u);
        NSUInteger am_pvals_off   = alloc((size_t)T_init * 64u * 4u);
        NSUInteger c5_f16_off     = alloc((size_t)T_init * D * 2u);
        NSUInteger c5_norm_off    = alloc(256u);
        NSUInteger c5_thresh_off  = alloc(256u);
        constexpr uint32_t kC5CandCap = 32768u;
        constexpr uint32_t kC5PerTCap = 4096u;
        NSUInteger c5_cand_off    = alloc((size_t)kC5CandCap * 8u);
        NSUInteger c5_cand_ub_off = alloc((size_t)kC5CandCap * 8u * 4u);
        NSUInteger c5_sval_off    = alloc((size_t)T_init * kC5PerTCap * 4u);
        NSUInteger c5_sid_off     = alloc((size_t)T_init * kC5PerTCap * 4u);
        NSUInteger gdp_stk_win_off = is_tree ? alloc((size_t)4u * 3u * H * 704u * 2u) : 0u;
        NSUInteger gdp_stk_st_off  = is_tree ? alloc((size_t)4u * H * 128u * 64u * 4u) : 0u;

        size_t rot_sz = (size_t)4u * T_init * std::max(D, 4096u) * 4u;
        DsaScratchLayout sl{};
        sl.q_off        = alloc((size_t)T_init * eng->heads * eng->head_dim * 2u);
        sl.kv_off       = alloc((size_t)T_init * 2u * eng->head_dim * 2u);
        sl.ik_raw_off   = alloc((size_t)T_init * eng->index_dim * 2u);
        sl.ik_nrm_off   = alloc((size_t)T_init * eng->index_dim * 2u);
        sl.iq_in_off    = alloc((size_t)T_init * D * 2u);
        sl.iq_off       = alloc((size_t)T_init * eng->index_heads * eng->index_dim * 2u);
        sl.iw_off       = alloc((size_t)T_init * eng->index_heads * 4u);
        sl.mqa_out_off  = alloc((size_t)T_init * eng->heads * eng->head_dim * 2u);
        sl.mqa_part_off = alloc((size_t)T_init * 8u * eng->heads * eng->head_dim * 4u);
        sl.mqa_stat_off = alloc((size_t)T_init * 8u * eng->heads * 2u * 4u);
        sl.rot_off      = alloc(rot_sz);
        sl.rot_off_b    = alloc(rot_sz);
        sl.rot_off_c    = alloc(rot_sz);
        NSUInteger rot_off_d = alloc(rot_sz);
        sl.idx_ids_off  = alloc((size_t)T_init * eng->index_topk * 4u);

        id<MTLBuffer> scratch = ctx->ensure_scratch(off);
        if (!scratch) return -3;

        id<MTLBuffer> sparse_buf = nil;
        if (run->pos + T_init > eng->index_topk) {
            sparse_buf = eng->ensure_sparse(sparse_scratch_needed(T_init, run->pos + T_init, eng->index_topk));
            if (!sparse_buf) return -3;
        }

        id<MTLBuffer> lg_buf = nil;
        NSUInteger lg_off = 0;
        if (score_mode == 2) {
            lg_buf = b_logits_out.buf;
            lg_off = b_logits_out.offset;
        } else if ((score_mode == 1 || score_mode == 3) && eng->lm_head.kind != M5_LIN_NONE) {
            lg_buf = eng->ensure_logits_scratch((size_t)T_init * eng->vocab_size * 4u);
            if (!lg_buf) return -3;
        }

        MoeMetaSlot *meta_slots = (MoeMetaSlot *)[eng->meta_buf contents];
        auto slot_byte_off = [&](int32_t ord) -> NSUInteger {
            return (NSUInteger)ord * sizeof(MoeMetaSlot);
        };

        uint32_t T = T_init;
        bool use_la = use_arena && (run->use_lookahead != 0);
        bool use_c_pred = use_la && (run->use_c_pred != 0) && eng->arena_fns.prepare_la && eng->arena_fns.commit_la;
        bool cur_mrsp = !is_tree && use_arena && (run->has_mrsp != 0) && save_delta && eng->arena_fns.check_absent && (T >= 2u);
        float mrsp_probs[16];
        if (cur_mrsp) memcpy(mrsp_probs, run->mrsp_probs, T * sizeof(float));
        uint32_t mrsp_excl_misses[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t mrsp_layers_seen = 0u;

        // Track submitted CBs for pipelined synchronization (Metal 4 ring OR Metal 3 unretained fallback).
        static const bool do_prof = (getenv("LAMQ_M5_PROFILE") != nullptr && getenv("LAMQ_M5_PROFILE")[0] == '1');
        struct CbHandle {
            id<MTLCommandBuffer> cb3 = nil;
            uint64_t sig4 = 0;
            bool valid() const { return cb3 != nil || sig4 != 0; }
        };
        std::vector<std::pair<id<MTLCommandBuffer>, int>> all_cbs;
        if (!use_m4) all_cbs.reserve(96);

        uint32_t m4_slot = 0u;
        uint64_t m4_completed_sig = 0u;
        uint32_t m4_cb_count = 0u;
        id<MTLCommandBuffer> cur_cb3 = nil;
        id<MTLComputeCommandEncoder> raw_enc3 = nil;
        M5Enc enc{};
        enc.concurrent = true;

        auto open_m4_slot = [&](uint32_t slot, bool queue_barrier) -> bool {
            if (@available(macOS 26.0, *)) {
                uint64_t prev_sig = eng->m4_slot_sig[slot];
                if (prev_sig > m4_completed_sig) {
                    if ([ctx->sync_event signaledValue] < prev_sig) {
                        [ctx->sync_event waitUntilSignaledValue:prev_sig timeoutMS:60000];
                    }
                    m4_completed_sig = std::max(m4_completed_sig, prev_sig);
                }
                id<MTL4CommandAllocator> a4 = (id<MTL4CommandAllocator>)eng->m4_allocs[slot];
                id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)eng->m4_cbs[slot];
                id<MTL4ArgumentTable> argt = (id<MTL4ArgumentTable>)eng->m4_argts[slot];
                [a4 reset];
                [cb4 beginCommandBufferWithAllocator:a4];
                id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                if (!e4) { [cb4 endCommandBuffer]; return false; }
                [e4 setArgumentTable:argt];
                if (queue_barrier) {
                    [e4 barrierAfterQueueStages:MTLStageDispatch
                                   beforeStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
                }
                enc.ctx4 = ctx;
                enc.enc4 = e4;
                enc.argt4 = argt;
                enc.cur_pso = nil;
                return true;
            }
            return false;
        };

        if (use_m4) {
            ctx->reset_uniforms();
            ctx->commit_residency_sets();
            if (!open_m4_slot(m4_slot, false)) return -5;
        } else {
            cur_cb3 = [ctx->queue commandBufferWithUnretainedReferences];
            raw_enc3 = [cur_cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            enc.enc3 = raw_enc3;
            enc.cur_pso = nil;
        }

        auto wait_cb = [&](CbHandle h) -> bool {
            if (!h.valid()) return true;
            if (use_m4) {
                if (h.sig4 <= m4_completed_sig) return true;
                if ([ctx->sync_event signaledValue] >= h.sig4) {
                    m4_completed_sig = std::max(m4_completed_sig, h.sig4);
                    return true;
                }
                BOOL ok = [ctx->sync_event waitUntilSignaledValue:h.sig4 timeoutMS:60000];
                if (ok) m4_completed_sig = std::max(m4_completed_sig, h.sig4);
                return ok != NO;
            }
            [h.cb3 waitUntilCompleted];
            return [h.cb3 status] == MTLCommandBufferStatusCompleted;
        };

        auto commit_current_cb = [&](int tag = 0, bool need_signal = true) -> CbHandle {
            if (use_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)enc.enc4 endEncoding];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)eng->m4_cbs[m4_slot];
                    [cb4 endCommandBuffer];
                    id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)ctx->queue4_obj;
                    id<MTL4CommandBuffer> arr[1] = {cb4};
                    [q4 commit:arr count:1];
                    uint64_t sig = 0u;
                    if (need_signal) {
                        sig = ++ctx->sync_val;
                        [q4 signalEvent:ctx->sync_event value:sig];
                        eng->m4_slot_sig[m4_slot] = sig;
                    } else {
                        // Next signaled CB (at most 1-2 CBs later, and always the final CB) signals sync_val + 1
                        eng->m4_slot_sig[m4_slot] = ctx->sync_val + 1u;
                    }
                    m4_cb_count++;
                    m4_slot = (m4_slot + 1u) % M5TargetEngine::kM4RingN;
                    open_m4_slot(m4_slot, true);
                    return CbHandle{nil, sig};
                }
            }
            [raw_enc3 endEncoding];
            [cur_cb3 commit];
            id<MTLCommandBuffer> committed = cur_cb3;
            all_cbs.push_back({committed, tag});
            cur_cb3 = [ctx->queue commandBufferWithUnretainedReferences];
            raw_enc3 = [cur_cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            enc.enc3 = raw_enc3;
            enc.cur_pso = nil;
            return CbHandle{committed, 0};
        };
        double prof_wait_gate_ms = 0.0, prof_resolve_ms = 0.0, prof_join_ms = 0.0, prof_final_wait_ms = 0.0;
        CFAbsoluteTime prof_t0 = CFAbsoluteTimeGetCurrent();

        // Helper: encode CONCURRENT GDP mixer for block `tb` on `x_mix_off` -> `mix_out_off`
        auto enc_gdp_mixer = [&](uint32_t bi, const TargetBlock &tb) {
            const bool fused_qkvg = (tb.gdp_qkv_gate.kind != M5_LIN_NONE);
            const bool fused_db   = (tb.gdp_decay_beta.kind != M5_LIN_NONE);
            if (fused_qkvg && fused_db) {
                bool any_rot = false;
                if (lin_needs_rot(tb.gdp_qkv_gate))   { enc_linear_rot_only(enc, eng->ps, T, tb.gdp_qkv_gate, scratch, x_mix_off, scratch, sl.rot_off); any_rot = true; }
                if (lin_needs_rot(tb.gdp_decay_beta)) { enc_linear_rot_only(enc, eng->ps, T, tb.gdp_decay_beta, scratch, x_mix_off, scratch, sl.rot_off_b); any_rot = true; }
                if (any_rot) enc.barrier();
                enc_linear_body_bf16(enc, eng->ps, T, tb.gdp_qkv_gate, scratch, x_mix_off, scratch, qkvg_off, scratch, sl.rot_off);
                enc_linear_body_bf16(enc, eng->ps, T, tb.gdp_decay_beta, scratch, x_mix_off, scratch, db_off, scratch, sl.rot_off_b);
                enc.barrier();
            } else {
                if (fused_qkvg) {
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_qkv_gate, scratch, x_mix_off, scratch, qkvg_off, scratch, sl.rot_off);
                } else {
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_wq, scratch, x_mix_off, scratch, tmp_q_off, scratch, sl.rot_off);
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_wk, scratch, x_mix_off, scratch, tmp_k_off, scratch, sl.rot_off_b);
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_wv, scratch, x_mix_off, scratch, tmp_v_off, scratch, sl.rot_off_c);
                    enc.barrier();
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_wo_gate, scratch, x_mix_off, scratch, tmp_g_off, scratch, sl.rot_off);
                    enc.barrier();
                    M5Pack4Params pp{T, H * 128u, 3u * H * 128u, 3u * H * 64u, H * 64u};
                    uint32_t n_el = T * qkv_stride;
                    enc.set_pso(eng->ps.p_pack4);
                    enc.set_buf(0, scratch, tmp_q_off);
                    enc.set_buf(1, scratch, tmp_k_off);
                    enc.set_buf(2, scratch, tmp_v_off);
                    enc.set_buf(3, scratch, tmp_g_off);
                    enc.set_buf(4, scratch, qkvg_off);
                    enc.set_bytes(5, &pp, sizeof(pp));
                    enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                if (fused_db) {
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_decay_beta, scratch, x_mix_off, scratch, db_off, scratch, sl.rot_off_b);
                } else {
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_w_decay, scratch, x_mix_off, scratch, tmp_dec_off, scratch, sl.rot_off_b);
                    enc_linear_bf16(enc, eng->ps, T, tb.gdp_w_beta, scratch, x_mix_off, scratch, tmp_bet_off, scratch, sl.rot_off_c);
                    enc.barrier();
                    M5Pack2Params pp{T, H, 3u * H};
                    uint32_t n_el = T * 4u * H;
                    enc.set_pso(eng->ps.p_pack2);
                    enc.set_buf(0, scratch, tmp_dec_off);
                    enc.set_buf(1, scratch, tmp_bet_off);
                    enc.set_buf(2, scratch, db_off);
                    enc.set_bytes(3, &pp, sizeof(pp));
                    enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                enc.barrier();
            }

            if (is_tree) {
                M5GdpTreeParams tp{};
                tp.L = T; tp.H = H; tp.qkv_stride = qkv_stride;
                memcpy(tp.parents, run->tree_parents, 8u);
                memcpy(tp.child_counts, run->tree_child_counts, 8u);
                if (tb.gdp_ordinal >= 0 && tb.gdp_ordinal < 64) {
                    eng->saved_delta_L_per_gdp[tb.gdp_ordinal] = T;
                }
                NSUInteger lbase = (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride;
                enc.set_pso(eng->ps.p_gdp_tree_step);
                enc.set_buf(0, scratch, qkvg_off);
                enc.set_buf(1, scratch, db_off);
                enc.set_buf(2, tb.gdp_conv);
                enc.set_buf(3, tb.gdp_a_log);
                enc.set_buf(4, tb.gdp_dt_bias);
                enc.set_buf(5, tb.gdp_o_norm);
                enc.set_buf(6, gdp_win[bi]);
                enc.set_buf(7, gdp_st[bi]);
                enc.set_buf(8, scratch, gdp_z_off);
                enc.set_buf(9, eng->delta_buf, lbase + eng->off_d_wlog);
                enc.set_buf(10, eng->delta_buf, lbase + eng->off_d_flog);
                enc.set_buf(11, eng->delta_buf, lbase + eng->off_d_klog);
                enc.set_buf(12, eng->delta_buf, lbase + eng->off_d_elog);
                enc.set_buf(13, scratch, gdp_stk_win_off);
                enc.set_buf(14, scratch, gdp_stk_st_off);
                enc.set_bytes(15, &tp, sizeof(tp));
                enc.dispatch(MTLSizeMake(H, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            } else {
                M5GdpParams gp{T, H, save_delta ? 1u : 0u, qkv_stride};
                if (save_delta && tb.gdp_ordinal >= 0 && tb.gdp_ordinal < 64) {
                    eng->saved_delta_L_per_gdp[tb.gdp_ordinal] = T;
                }
                id<MTLBuffer> d_buf = save_delta ? eng->delta_buf : gdp_st[bi].buf;
                NSUInteger lbase = save_delta ? (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride : 0u;
                enc.set_pso(eng->ps.p_gdp_step);
                enc.set_buf(0, scratch, qkvg_off);
                enc.set_buf(1, scratch, db_off);
                enc.set_buf(2, tb.gdp_conv);
                enc.set_buf(3, tb.gdp_a_log);
                enc.set_buf(4, tb.gdp_dt_bias);
                enc.set_buf(5, tb.gdp_o_norm);
                enc.set_buf(6, gdp_win[bi]);
                enc.set_buf(7, gdp_st[bi]);
                enc.set_buf(8, scratch, gdp_z_off);
                enc.set_buf(9, d_buf, save_delta ? lbase + eng->off_d_wlog : 0u);
                enc.set_buf(10, d_buf, save_delta ? lbase + eng->off_d_flog : 0u);
                enc.set_buf(11, d_buf, save_delta ? lbase + eng->off_d_klog : 0u);
                enc.set_buf(12, d_buf, save_delta ? lbase + eng->off_d_elog : 0u);
                enc.set_buf(13, d_buf, save_delta ? lbase + eng->off_d_old_win : 0u);
                enc.set_buf(14, d_buf, save_delta ? lbase + eng->off_d_old_state : 0u);
                enc.set_bytes(15, &gp, sizeof(gp));
                enc.dispatch(MTLSizeMake(H, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }

            enc_linear_bf16(enc, eng->ps, T, tb.gdp_wo, scratch, gdp_z_off, scratch, mix_out_off, scratch, sl.rot_off);
        };

        // Helper: encode shortcut + gate + route_512 for MoE block `mbi`
        auto enc_moe_gate = [&](uint32_t mbi, NSUInteger sc_dst_off, NSUInteger wts_dst_off, bool read_sc) {
            const TargetBlock &mb = eng->blocks[mbi];
            if (read_sc) {
                enc.set_pso(eng->ps.p_read_norm);
                enc.set_buf(0, scratch, streams_off);
                enc.set_buf(1, mb.sc_reader);
                enc.set_buf(2, mb.sc_pre_norm);
                enc.set_buf(3, scratch, sc_dst_off);
                enc.set_bytes(4, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }
            enc_linear_f32(enc, eng->ps, T, mb.gate, scratch, sc_dst_off, scratch, gate_lg_off, scratch, sl.rot_off);
            enc.barrier();
            enc.set_pso(eng->ps.p_route_512);
            enc.set_buf(0, scratch, gate_lg_off);
            enc.set_buf(1, mb.router_biases);
            enc.set_buf(2, eng->meta_buf, slot_byte_off(mb.moe_ordinal) + offsetof(MoeMetaSlot, ids));
            enc.set_buf(3, scratch, wts_dst_off);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(32, 1, 1));
        };

        // Helper: encode lookahead scores for target MoE block `la_bi`
        auto enc_la_scores = [&](uint32_t la_bi) {
            const TargetBlock &lb = eng->blocks[la_bi];
            enc.set_pso(eng->ps.p_read_norm);
            enc.set_buf(0, scratch, streams_off);
            enc.set_buf(1, lb.sc_reader);
            enc.set_buf(2, lb.sc_pre_norm);
            enc.set_buf(3, scratch, ffn_x_off);
            enc.set_bytes(4, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            enc_linear_f32(enc, eng->ps, T, lb.gate, scratch, ffn_x_off, scratch, gate_lg_b_off, scratch, sl.rot_off_b);
            enc.barrier();
            enc.set_pso(eng->ps.p_la_scores_512);
            enc.set_buf(0, scratch, gate_lg_b_off);
            enc.set_buf(1, lb.router_biases);
            enc.set_buf(2, eng->meta_buf, slot_byte_off(lb.moe_ordinal) + offsetof(MoeMetaSlot, la_scores));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        };

        // Helper: encode CONCURRENT (enc_moe_gate(mbi) || enc_la_scores(la_bi))!
        auto enc_moe_gate_and_la = [&](uint32_t mbi, NSUInteger sc_dst_off, NSUInteger wts_dst_off, bool read_sc, uint32_t la_bi) {
            const TargetBlock &mb = eng->blocks[mbi];
            const TargetBlock &lb = eng->blocks[la_bi];
            enc.set_pso(eng->ps.p_read_norm);
            enc.set_buf(0, scratch, streams_off);
            enc.set_buf(1, lb.sc_reader);
            enc.set_buf(2, lb.sc_pre_norm);
            enc.set_buf(3, scratch, ffn_x_off);
            enc.set_bytes(4, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            if (read_sc) {
                enc.set_pso(eng->ps.p_read_norm);
                enc.set_buf(0, scratch, streams_off);
                enc.set_buf(1, mb.sc_reader);
                enc.set_buf(2, mb.sc_pre_norm);
                enc.set_buf(3, scratch, sc_dst_off);
                enc.set_bytes(4, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
            enc.barrier();

            bool any_rot = false;
            if (lin_needs_rot(mb.gate)) { enc_linear_rot_only(enc, eng->ps, T, mb.gate, scratch, sc_dst_off, scratch, sl.rot_off); any_rot = true; }
            if (lin_needs_rot(lb.gate)) { enc_linear_rot_only(enc, eng->ps, T, lb.gate, scratch, ffn_x_off, scratch, sl.rot_off_b); any_rot = true; }
            if (any_rot) enc.barrier();
            enc_linear_body_f32(enc, eng->ps, T, mb.gate, scratch, sc_dst_off, scratch, gate_lg_off, scratch, sl.rot_off);
            enc_linear_body_f32(enc, eng->ps, T, lb.gate, scratch, ffn_x_off, scratch, gate_lg_b_off, scratch, sl.rot_off_b);
            enc.barrier();

            enc.set_pso(eng->ps.p_route_512);
            enc.set_buf(0, scratch, gate_lg_off);
            enc.set_buf(1, mb.router_biases);
            enc.set_buf(2, eng->meta_buf, slot_byte_off(mb.moe_ordinal) + offsetof(MoeMetaSlot, ids));
            enc.set_buf(3, scratch, wts_dst_off);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(32, 1, 1));

            enc.set_pso(eng->ps.p_la_scores_512);
            enc.set_buf(0, scratch, gate_lg_b_off);
            enc.set_buf(1, lb.router_biases);
            enc.set_buf(2, eng->meta_buf, slot_byte_off(lb.moe_ordinal) + offsetof(MoeMetaSlot, la_scores));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        };

        // Optional GPU HotEmbed gather + Initialize 3-stream wide residual: [T, D] -> [T, 3, D]
        if (gather_hot) {
            enc.set_pso(eng->ps.p_embed_gather);
            enc.set_buf(0, eng->hot_embed_table);
            enc.set_buf(1, eng->meta_buf, eng->argmax_io_off + 768u);
            enc.set_buf(2, bx);
            enc.set_bytes(3, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }
        {
            enc.set_pso(eng->ps.p_wide_init);
            enc.set_buf(0, bx);
            enc.set_buf(1, scratch, streams_off);
            enc.set_bytes(2, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }

        // State for pipelined pre-computed gate + lookahead
        int32_t pending_gate_bi = -1;
        CbHandle pending_gate_cb{};
        NSUInteger active_sc_off = sc_off;
        NSUInteger active_wts_off = wts_off;
        int32_t pending_la_bi = -1;
        CbHandle pending_la_cb{};
        uint32_t io_waits = 0u;

        for (uint32_t bi = 0; bi < NB; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];

            if (tb.ffn_kind != 2) {
                enc.set_pso(eng->ps.p_read_norm);
                enc.set_buf(0, scratch, streams_off);
                enc.set_buf(1, tb.attn_reader);
                enc.set_buf(2, tb.attn_norm);
                enc.set_buf(3, scratch, x_mix_off);
                enc.set_bytes(4, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                if (!tb.is_dsa) {
                    enc_gdp_mixer(bi, tb);
                } else {
                    enc_dsa_block(
                        enc, eng->ps, T, run->pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
                        eng->fp8_kv, eng->index_eps, tb.dsa, scratch, x_mix_off,
                        dsa_k[bi], dsa_ks[bi], dsa_v[bi], dsa_vs[bi], dsa_ik[bi], dsa_iks[bi],
                        scratch, sl, sparse_buf, scratch, mix_out_off, false,
                        is_tree ? run->tree_mask : nullptr
                    );
                }
                enc.barrier();

                if (tb.ffn_kind == 1) {
                    enc.set_pso(eng->ps.p_fused_wrn);
                    enc.set_buf(0, scratch, streams_off);
                    enc.set_buf(1, scratch, mix_out_off);
                    enc.set_buf(2, tb.attn_write_w);
                    enc.set_buf(3, tb.attn_keep_w);
                    enc.set_buf(4, tb.dense_reader);
                    enc.set_buf(5, tb.dense_norm);
                    enc.set_buf(6, scratch, ffn_x_off);
                    enc.set_bytes(7, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();

                    enc_linear_bf16(enc, eng->ps, T, tb.dense_w1, scratch, ffn_x_off, scratch, ffn_mid_off, scratch, sl.rot_off);
                    enc.barrier();
                    enc_relu2_and_w2(
                        enc, eng->ps, T, tb.dense_w1.M, tb.dense_w2,
                        scratch, ffn_mid_off, scratch, sh_out_off, scratch, sl.rot_off
                    );
                    enc.barrier();

                    enc.set_pso(eng->ps.p_res_write);
                    enc.set_buf(0, scratch, streams_off);
                    enc.set_buf(1, scratch, sh_out_off);
                    enc.set_buf(2, tb.dense_write_w);
                    enc.set_buf(3, tb.dense_keep_w);
                    enc.set_bytes(4, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                } else {
                    enc.set_pso(eng->ps.p_res_write);
                    enc.set_buf(0, scratch, streams_off);
                    enc.set_buf(1, scratch, mix_out_off);
                    enc.set_buf(2, tb.attn_write_w);
                    enc.set_buf(3, tb.attn_keep_w);
                    enc.set_bytes(4, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                }

                if (tb.next_moe_block >= 0) {
                    uint32_t nxt = (uint32_t)tb.next_moe_block;
                    const TargetBlock &nb = eng->blocks[nxt];
                    pending_gate_bi = (int32_t)nxt;
                    active_sc_off = sc_off;
                    active_wts_off = wts_off;

                    int32_t prev_la_bi = pending_la_bi;
                    CbHandle prev_la_cb = pending_la_cb;
                    pending_la_bi = -1;
                    pending_la_cb = {};

                    const bool cur_la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                    const int32_t la_bi = (nb.next_moe_block >= 0 && eng->blocks[nb.next_moe_block].arena_layer_idx >= 0)
                        ? nb.next_moe_block : -1;
                    if (use_la && !cur_la_th && la_bi >= 0) {
                        enc_moe_gate_and_la(nxt, sc_off, wts_off, true, (uint32_t)la_bi);
                        pending_la_bi = la_bi;
                    } else {
                        enc_moe_gate(nxt, sc_off, wts_off, true);
                    }
                    pending_gate_cb = commit_current_cb(0);
                    if (pending_la_bi >= 0) pending_la_cb = pending_gate_cb;

                    if (prev_la_bi >= 0 && prev_la_cb.valid()) {
                        wait_cb(prev_la_cb);
                        bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                        if (use_c_pred && !la_th) {
                            const TargetBlock &lb = eng->blocks[prev_la_bi];
                            if (lb.arena_layer_idx >= 0) {
                                eng->arena_fns.submit_oco_la(
                                    run->arena_ring_ptr, lb.arena_layer_idx,
                                    meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, 1
                                );
                            }
                        }
                    }
                } else if (use_la && tb.la_only_block >= 0 && eng->blocks[tb.la_only_block].arena_layer_idx >= 0) {
                    const bool cur_la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                    if (!cur_la_th) {
                        enc_la_scores((uint32_t)tb.la_only_block);
                        pending_la_bi = tb.la_only_block;
                        pending_la_cb = commit_current_cb(0);
                    }
                }
                continue;
            }

            // ================================================================
            // MoE Block (`ME` or `*E`): 0-Bubble Concurrent GPU / NVMe Pipeline!
            // ================================================================
            if (pending_gate_bi != (int32_t)bi) {
                enc_moe_gate(bi, sc_off, wts_off, true);
                active_sc_off = sc_off;
                active_wts_off = wts_off;
                pending_gate_bi = (int32_t)bi;
                pending_gate_cb = commit_current_cb();
            }

            // Stage A (CB_a): OVERLAP (down_proj + qrot768) CONCURRENTLY with (read_norm + GDP/DSA + Shared FFN)!
            const bool dp_needs_rot = lin_needs_rot(tb.down_proj);
            enc.set_pso(eng->ps.p_read_norm);
            enc.set_buf(0, scratch, streams_off);
            enc.set_buf(1, tb.attn_reader);
            enc.set_buf(2, tb.attn_norm);
            enc.set_buf(3, scratch, x_mix_off);
            enc.set_bytes(4, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            if (dp_needs_rot) {
                enc_linear_rot_only(enc, eng->ps, T, tb.down_proj, scratch, active_sc_off, scratch, rot_off_d);
            } else {
                enc_linear_body_bf16(enc, eng->ps, T, tb.down_proj, scratch, active_sc_off, scratch, lat_off, scratch, rot_off_d);
            }
            enc.barrier();

            if (dp_needs_rot) {
                enc_linear_body_bf16(enc, eng->ps, T, tb.down_proj, scratch, active_sc_off, scratch, lat_off, scratch, rot_off_d);
            } else {
                enc.set_pso(eng->ps.p_qrot768);
                enc.set_buf(0, scratch, lat_off);
                enc.set_buf(1, eng->signs_768);
                enc.set_buf(2, scratch, z1_off);
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
            }
            if (!tb.is_dsa) {
                enc_gdp_mixer(bi, tb);
            } else {
                enc_dsa_block(
                    enc, eng->ps, T, run->pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
                    eng->fp8_kv, eng->index_eps, tb.dsa, scratch, x_mix_off,
                    dsa_k[bi], dsa_ks[bi], dsa_v[bi], dsa_vs[bi], dsa_ik[bi], dsa_iks[bi],
                    scratch, sl, sparse_buf, scratch, mix_out_off, false,
                    is_tree ? run->tree_mask : nullptr
                );
            }
            enc.barrier();

            enc.set_pso(eng->ps.p_fused_wrn);
            enc.set_buf(0, scratch, streams_off);
            enc.set_buf(1, scratch, mix_out_off);
            enc.set_buf(2, tb.attn_write_w);
            enc.set_buf(3, tb.attn_keep_w);
            enc.set_buf(4, tb.ffn_reader);
            enc.set_buf(5, tb.ffn_norm);
            enc.set_buf(6, scratch, ffn_x_off);
            enc.set_bytes(7, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            if (dp_needs_rot) {
                enc.set_pso(eng->ps.p_qrot768);
                enc.set_buf(0, scratch, lat_off);
                enc.set_buf(1, eng->signs_768);
                enc.set_buf(2, scratch, z1_off);
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
            }
            enc.barrier();

            enc_linear_bf16(enc, eng->ps, T, tb.sh_w1, scratch, ffn_x_off, scratch, ffn_mid_off, scratch, sl.rot_off);
            enc.barrier();
            enc_relu2_and_w2(
                enc, eng->ps, T, eng->expert_hidden, tb.sh_w2,
                scratch, ffn_mid_off, scratch, sh_out_off, scratch, sl.rot_off
            );

            const bool gate_already_done = !pending_gate_cb.valid()
                || (use_m4 && (pending_gate_cb.sig4 <= m4_completed_sig
                    || [ctx->sync_event signaledValue] >= pending_gate_cb.sig4));
            if (gate_already_done) {
                if (use_m4 && pending_gate_cb.valid()) {
                    m4_completed_sig = std::max(m4_completed_sig, pending_gate_cb.sig4);
                }
                enc.barrier();
            } else {
                commit_current_cb(1, false);
                CFAbsoluteTime tw0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
                bool ok = wait_cb(pending_gate_cb);
                if (do_prof) prof_wait_gate_ms += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3;
                if (!ok) return -10;
            }
            pending_gate_bi = -1;
            pending_gate_cb = {};

            MoeMetaSlot *ms = &meta_slots[tb.moe_ordinal];
            NSUInteger m_base = slot_byte_off(tb.moe_ordinal);

            const bool blk_use_arena = use_arena && (tb.arena_layer_idx >= 0);

            if (cur_mrsp
                && blk_use_arena
                && (tb.layer_idx == 5 || tb.layer_idx == 7 || tb.layer_idx == 9 || tb.layer_idx == 12 || tb.layer_idx == 14)
                && T >= 2u) {
                mrsp_layers_seen++;
                bool seen_e[512] = {false};
                for (uint32_t k = 0; k < eng->top_k; ++k) {
                    uint32_t e = ms->ids[k];
                    if (e < 512u) seen_e[e] = true;
                }
                int32_t excl_ids[80];
                uint8_t excl_tok[80];
                int32_t n_excl = 0;
                for (uint32_t tok = 1u; tok < T; ++tok) {
                    for (uint32_t k = 0; k < eng->top_k; ++k) {
                        uint32_t e = ms->ids[tok * eng->top_k + k];
                        if (e < 512u && !seen_e[e]) {
                            seen_e[e] = true;
                            excl_ids[n_excl] = (int32_t)e;
                            excl_tok[n_excl] = (uint8_t)tok;
                            n_excl++;
                        }
                    }
                }
                if (n_excl > 0) {
                    uint8_t abs_mask[80];
                    eng->arena_fns.check_absent(run->arena_ring_ptr, tb.arena_layer_idx, excl_ids, n_excl, abs_mask);
                    for (int32_t j = 0; j < n_excl; ++j) {
                        if (abs_mask[j]) mrsp_excl_misses[excl_tok[j]]++;
                    }
                }
                static const uint32_t kMinMiss[5] = {6u, 9u, 12u, 15u, 18u};
                static const float kMaxP[5] = {0.68f, 0.78f, 0.84f, 0.84f, 0.84f};
                static const float kTauMult[5] = {1.15f, 1.25f, 1.35f, 1.30f, 1.25f};
                const uint32_t li_idx = std::min(mrsp_layers_seen - 1u, 4u);
                const float p_lim = std::min(kMaxP[li_idx], run->mrsp_tau * kTauMult[li_idx]);
                while (T >= 2u) {
                    const uint32_t m_tail = mrsp_excl_misses[T - 1u];
                    const float p_tail = mrsp_probs[T - 1u];
                    if (m_tail >= kMinMiss[li_idx] && p_tail < p_lim) {
                        T -= 1u;
                    } else {
                        break;
                    }
                }
                if (T < 2u) cur_mrsp = false;
            }

            uint32_t n_routes = T * eng->top_k;
            uint32_t max_m = 4u;
            int32_t counts8[8] = {0};
            int n_crit = 0;
            const LamqBufRef &active_slab = blk_use_arena ? arena_slab : tb.res_slab;
            if (blk_use_arena) {
                CFAbsoluteTime tr0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
                n_crit = eng->arena_fns.resolve_split(
                    run->arena_ring_ptr, tb.arena_layer_idx,
                    (const int32_t *)ms->ids, (int32_t)n_routes, (int32_t)eng->top_k, (int32_t)max_m,
                    ms->r_blocks, ms->r_rates, ms->r_cnt, ms->r_slots, ms->r_tok,
                    ms->p_blocks, ms->p_rates, ms->p_cnt, ms->p_slots, ms->p_tok,
                    ms->inv_perm, counts8
                );
                if (do_prof) prof_resolve_ms += (CFAbsoluteTimeGetCurrent() - tr0) * 1e3;
                if (n_crit < 0) return -11;
                const int32_t n_l1_miss = eng->arena_fns.last_l1_misses
                    ? eng->arena_fns.last_l1_misses(run->arena_ring_ptr)
                    : n_crit;
                if (n_l1_miss >= 2) eng->ema_miss_rate = std::max(eng->ema_miss_rate, (double)n_l1_miss);
                else eng->ema_miss_rate = 0.96 * eng->ema_miss_rate + 0.04 * (double)n_l1_miss;
            } else {
                resident_resolve_split(
                    ms->ids, n_routes, eng->top_k, max_m,
                    tb.res_blocks_cpu, tb.res_rates_cpu, ms, counts8
                );
            }

            uint32_t n_ru = (uint32_t)counts8[0], n_rr = (uint32_t)counts8[1];
            uint32_t n_pu = (uint32_t)counts8[2], n_pr = (uint32_t)counts8[3];
            uint32_t n_r3_u = (uint32_t)counts8[4], n_r3_r = (uint32_t)counts8[5];
            uint32_t n_p3_u = (uint32_t)counts8[6], n_p3_r = (uint32_t)counts8[7];

            if (n_ru > 0u) {
                enc_moe_split_group(
                    enc, eng, active_slab, scratch, z1_off, moe_h_off, z2_off, moe_out_off, 0u,
                    eng->meta_buf,
                    m_base + offsetof(MoeMetaSlot, r_blocks),
                    m_base + offsetof(MoeMetaSlot, r_rates),
                    m_base + offsetof(MoeMetaSlot, r_cnt),
                    m_base + offsetof(MoeMetaSlot, r_slots),
                    m_base + offsetof(MoeMetaSlot, r_tok),
                    n_ru, n_rr, n_r3_u, n_r3_r, max_m
                );
            }

            if (n_crit > 0 || n_pu > 0u) {
                // Commit Stage A + READY MoE even when n_ru == 0 if gate_already_done left Stage A uncommitted!
                if (n_ru > 0u || gate_already_done) commit_current_cb(2, false);

                bool prepared_la = false;
                int32_t la_target_arena_idx = -1;
                bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                if (use_c_pred && !la_th && pending_la_bi >= 0) {
                    const TargetBlock &lb = eng->blocks[pending_la_bi];
                    if (pending_la_cb.valid()) wait_cb(pending_la_cb);
                    if (lb.arena_layer_idx >= 0) {
                        eng->arena_fns.prepare_la(
                            run->arena_ring_ptr, lb.arena_layer_idx,
                            meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, lb.is_dsa ? 1 : 0
                        );
                        la_target_arena_idx = lb.arena_layer_idx;
                        prepared_la = true;
                    }
                    pending_la_bi = -1;
                    pending_la_cb = {};
                }

                if (n_crit > 0) {
                    CFAbsoluteTime tj0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
                    int jerr = eng->arena_fns.join_layer(run->arena_ring_ptr);
                    if (do_prof) prof_join_ms += (CFAbsoluteTimeGetCurrent() - tj0) * 1e3;
                    if (jerr != 0) return -12;
                    io_waits++;
                }

                if (prepared_la && la_target_arena_idx >= 0) {
                    eng->arena_fns.commit_la(run->arena_ring_ptr, la_target_arena_idx);
                }

                if (n_pu > 0u) {
                    enc_moe_split_group(
                        enc, eng, active_slab, scratch, z1_off, moe_h_off, z2_off, moe_out_off, n_rr,
                        eng->meta_buf,
                        m_base + offsetof(MoeMetaSlot, p_blocks),
                        m_base + offsetof(MoeMetaSlot, p_rates),
                        m_base + offsetof(MoeMetaSlot, p_cnt),
                        m_base + offsetof(MoeMetaSlot, p_slots),
                        m_base + offsetof(MoeMetaSlot, p_tok),
                        n_pu, n_pr, n_p3_u, n_p3_r, max_m
                    );
                    enc.barrier();
                }
            } else {
                if (n_ru > 0u) enc.barrier();
                if (use_c_pred && pending_la_bi >= 0) {
                    bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                    if (!la_th) {
                        const TargetBlock &lb = eng->blocks[pending_la_bi];
                        if (pending_la_cb.valid()) wait_cb(pending_la_cb);
                        if (lb.arena_layer_idx >= 0) {
                            eng->arena_fns.submit_oco_la(
                                run->arena_ring_ptr, lb.arena_layer_idx,
                                meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, lb.is_dsa ? 1 : 0
                            );
                        }
                    }
                    pending_la_bi = -1;
                    pending_la_cb = {};
                }
            }

            {
                enc.set_pso(eng->ps.p_wsum_norm_perm);
                enc.set_buf(0, scratch, moe_out_off);
                enc.set_buf(1, eng->meta_buf, m_base + offsetof(MoeMetaSlot, inv_perm));
                enc.set_buf(2, scratch, active_wts_off);
                enc.set_buf(3, tb.routed_norm);
                enc.set_buf(4, scratch, moe_z_off);
                enc.set_bytes(5, &eng->top_k, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }
            enc_linear_bf16(enc, eng->ps, T, tb.up_proj, scratch, moe_z_off, scratch, routed_off, scratch, sl.rot_off);
            enc.barrier();

            NSUInteger nxt_sc_off = (active_sc_off == sc_off) ? sc_next_off : sc_off;
            NSUInteger nxt_wts_off = (active_wts_off == wts_off) ? wts_next_off : wts_off;

            if (tb.next_moe_block >= 0) {
                uint32_t nxt = (uint32_t)tb.next_moe_block;
                const TargetBlock &nb = eng->blocks[nxt];
                enc.set_pso(eng->ps.p_fused_cwrn);
                enc.set_buf(0, scratch, streams_off);
                enc.set_buf(1, scratch, routed_off);
                enc.set_buf(2, scratch, sh_out_off);
                enc.set_buf(3, tb.ffn_write_w);
                enc.set_buf(4, tb.ffn_keep_w);
                enc.set_buf(5, nb.sc_reader);
                enc.set_buf(6, nb.sc_pre_norm);
                enc.set_buf(7, scratch, nxt_sc_off);
                enc.set_bytes(8, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                pending_gate_bi = (int32_t)nxt;
                active_sc_off = nxt_sc_off;
                active_wts_off = nxt_wts_off;

                const bool cur_la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                const int32_t la_bi = (nb.next_moe_block >= 0 && eng->blocks[nb.next_moe_block].arena_layer_idx >= 0)
                    ? nb.next_moe_block : -1;
                if (use_la && !cur_la_th && la_bi >= 0) {
                    enc_moe_gate_and_la(nxt, nxt_sc_off, nxt_wts_off, false, (uint32_t)la_bi);
                    pending_la_bi = la_bi;
                } else {
                    enc_moe_gate(nxt, nxt_sc_off, nxt_wts_off, false);
                }
                pending_gate_cb = commit_current_cb(3);
                if (pending_la_bi >= 0) pending_la_cb = pending_gate_cb;
            } else {
                enc.set_pso(eng->ps.p_fused_cw);
                enc.set_buf(0, scratch, streams_off);
                enc.set_buf(1, scratch, routed_off);
                enc.set_buf(2, scratch, sh_out_off);
                enc.set_buf(3, tb.ffn_write_w);
                enc.set_buf(4, tb.ffn_keep_w);
                enc.set_bytes(5, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                const bool cur_la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                if (use_la && !cur_la_th && tb.la_only_block >= 0 && eng->blocks[tb.la_only_block].arena_layer_idx >= 0) {
                    enc_la_scores((uint32_t)tb.la_only_block);
                    pending_la_bi = tb.la_only_block;
                    pending_la_cb = commit_current_cb(3);
                }
            }
        }

        // Final readout: wide_residual_readout + final_norm -> out_h_bf16
        {
            enc.set_pso(eng->ps.p_read_norm);
            enc.set_buf(0, scratch, streams_off);
            enc.set_buf(1, eng->readout_reader);
            enc.set_buf(2, eng->final_norm);
            enc.set_buf(3, bhout);
            enc.set_bytes(4, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }

        // Optional fused full-vocab 262K LM head + Cert5p1 pruning (with per-token draft seeds & log_margin)
        bool used_indirect_greedy = false;
        bool used_indirect_sampled = false;
        if (score_mode >= 1 && eng->lm_head.kind != M5_LIN_NONE && (lg_buf != nil || score_mode == 1)) {
            enc.barrier();
            static const bool use_nax8_cert = []() {
                const char *e = getenv("LAMQ_M5_NAX8_CERT5P1");
                return !(e && e[0] == '0');
            }();
            const bool allow_prune = (score_mode == 1) || (score_mode == 3 && run->cert_allow_prune != 0);
            const bool can_pruned_base = (
                allow_prune
                && eng->lm_head.kind == M5_LIN_CERT5P1
                && eng->lm_head.b5.buf != nil
                && eng->lm_head.b6.buf != nil
                && eng->lm_head.aux2 > 0u
                && (eng->lm_head.K & 1023u) == 0u
                && eng->ps.p_cert5p1_f16_norm != nil
                && eng->ps.p_cert5p1_seed_thresh != nil
            );
            const bool can_indirect_greedy = (
                can_pruned_base
                && score_mode == 1
                && eng->ps.p_cert5p1_filter_f32[T] != nil
                && eng->ps.p_cert5p1_prep_refine != nil
                && eng->ps.p_cert5p1_refine_f32 != nil
                && eng->ps.p_cert5p1_argmax_surv != nil
            );
            const bool can_indirect_sampled = (
                can_pruned_base
                && score_mode == 3
                && run->cert_log_margin < 0.0f
                && eng->ps.p_cert5p1_filter_f32[T] != nil
                && eng->ps.p_cert5p1_prep_refine != nil
                && eng->ps.p_cert5p1_refine_f32 != nil
            );
            const bool use_pruned_dense = (
                can_pruned_base
                && !can_indirect_greedy
                && !can_indirect_sampled
                && eng->ps.p_cert5p1_pruned_f32[T] != nil
            );
            if (can_indirect_greedy || can_indirect_sampled || use_pruned_dense) {
                const WrappedLin &lh = eng->lm_head;
                int32_t *ex_dst = (int32_t *)(meta_base + eng->argmax_io_off + 512u);
                for (uint32_t t = 0; t < T; ++t) {
                    int32_t s_id = run->extra_seeds[t];
                    ex_dst[t] = (s_id >= 0 && (uint32_t)s_id < lh.M) ? s_id : -1;
                }
                const float margin_f = (score_mode == 1) ? 0.0f : run->cert_log_margin;
                uint32_t margin_bits = 0u;
                memcpy(&margin_bits, &margin_f, sizeof(uint32_t));

                enc_rotate_bf16_to_f32(enc, eng->ps, T, lh.K, 1u, bhout.buf, bhout.offset, lh.b4, scratch, sl.rot_off);
                enc.barrier();

                // CONCURRENT: f16_norm || seed_thresh (also zeroes surv_meta[0..15]!) || (if sampled: fill lg_buf = -1e30f)
                enc.set_pso(eng->ps.p_cert5p1_f16_norm);
                enc.set_buf(0, scratch, sl.rot_off);
                enc.set_buf(1, scratch, c5_f16_off);
                enc.set_buf(2, scratch, c5_norm_off);
                enc.set_bytes(3, &lh.K, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));

                M5Dims4 sd{T, lh.aux2, lh.K, margin_bits};
                enc.set_pso(eng->ps.p_cert5p1_seed_thresh);
                enc.set_buf(0, scratch, sl.rot_off);
                enc.set_buf(1, lh.b0);
                enc.set_buf(2, lh.b1);
                enc.set_buf(3, lh.b2);
                enc.set_buf(4, lh.b3);
                enc.set_buf(5, lh.b6);
                enc.set_buf(6, scratch, c5_thresh_off);
                enc.set_bytes(7, &sd, sizeof(sd));
                enc.set_buf(8, eng->meta_buf, eng->argmax_io_off + 512u);
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                if (can_indirect_greedy || can_indirect_sampled) {
                    // 2-Stage Indirect Cert5p1 (regx/rxh 155 GB/s for T=1..6, NAX8 for T=7..8 + exact best_hi5_row tightening!)
                    const NSUInteger surv_meta_off = eng->argmax_io_off + 512u + 8u * 4u;
                    M5Dims4 fd{T, lh.M, lh.K, kC5CandCap};
                    const bool do_nax8_c5 = (
                        use_nax8_cert
                        && T >= m5_nax8_c5_min_t()
                        && (lh.M & 63u) == 0u
                        && (lh.K & 63u) == 0u
                        && eng->ps.p_nax8_cert5p1_filter != nil
                    );
                    if (do_nax8_c5) {
                        enc.set_pso(eng->ps.p_nax8_cert5p1_filter);
                        enc.set_buf(0, scratch, c5_f16_off);
                        enc.set_buf(1, lh.b0);
                        enc.set_buf(2, lh.b2);
                        enc.set_buf(3, lh.b3);
                        enc.set_buf(4, scratch, c5_thresh_off);
                        enc.set_buf(5, lh.b5);
                        enc.set_buf(6, scratch, c5_norm_off);
                        enc.set_buf(7, scratch, c5_cand_off);
                        enc.set_buf(8, eng->meta_buf, surv_meta_off);
                        enc.set_bytes(9, &fd, sizeof(fd));
                        enc.set_buf(10, scratch, c5_cand_ub_off);
                        enc.dispatch(MTLSizeMake(lh.M / 64u, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        const uint32_t f_rps = (T <= 5u) ? 4u : 2u;
                        const uint32_t f_tgs = (lh.M + 8u * f_rps - 1u) / (8u * f_rps);
                        enc.set_pso(eng->ps.p_cert5p1_filter_f32[T]);
                        enc.set_buf(0, scratch, c5_f16_off);
                        enc.set_buf(1, lh.b0);
                        enc.set_buf(2, lh.b2);
                        enc.set_buf(3, lh.b3);
                        enc.set_buf(4, scratch, c5_thresh_off);
                        enc.set_buf(5, lh.b5);
                        enc.set_buf(6, scratch, c5_norm_off);
                        enc.set_buf(7, scratch, c5_cand_off);
                        enc.set_buf(8, eng->meta_buf, surv_meta_off);
                        enc.set_bytes(9, &fd, sizeof(fd));
                        enc.set_buf(10, scratch, c5_cand_ub_off);
                        enc.dispatch(MTLSizeMake(f_tgs, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    enc.barrier();

                    const bool do_tight = (eng->ps.p_cert5p1_tighten_prep != nil && eng->ps.p_cert5p1_refine_tight_f32 != nil);
                    if (do_tight) {
                        M5Dims4 td{T, kC5CandCap, lh.K, margin_bits};
                        enc.set_pso(eng->ps.p_cert5p1_tighten_prep);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, lh.b0);
                        enc.set_buf(2, lh.b1);
                        enc.set_buf(3, lh.b2);
                        enc.set_buf(4, lh.b3);
                        enc.set_buf(5, scratch, c5_thresh_off);
                        enc.set_buf(6, eng->meta_buf, surv_meta_off);
                        enc.set_bytes(7, &td, sizeof(td));
                        enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
                    } else {
                        enc.set_pso(eng->ps.p_cert5p1_prep_refine);
                        enc.set_buf(0, eng->meta_buf, surv_meta_off);
                        enc.set_bytes(1, &kC5CandCap, sizeof(uint32_t));
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
                    }
                    enc.barrier();

                    if (can_indirect_greedy) {
                        used_indirect_greedy = true;
                        M5Dims4 rd{T, kC5CandCap, lh.K, kC5PerTCap};
                        enc.set_pso(do_tight ? eng->ps.p_cert5p1_refine_tight_f32 : eng->ps.p_cert5p1_refine_f32);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, lh.b0);
                        enc.set_buf(2, lh.b1);
                        enc.set_buf(3, lh.b2);
                        enc.set_buf(4, lh.b3);
                        enc.set_buf(5, scratch, c5_cand_off);
                        enc.set_buf(6, eng->meta_buf, surv_meta_off);
                        enc.set_buf(7, scratch, c5_sval_off);
                        enc.set_buf(8, scratch, c5_sid_off);
                        enc.set_bytes(9, &rd, sizeof(rd));
                        if (do_tight) {
                            enc.set_buf(10, scratch, c5_cand_ub_off);
                            enc.set_buf(11, scratch, c5_thresh_off);
                        }
                        enc.dispatch_indirect(eng->meta_buf, surv_meta_off + 4u * 4u, MTLSizeMake(128, 1, 1));
                        enc.barrier();

                        M5Dims4 ad{T, 0u, 0u, kC5PerTCap};
                        enc.set_pso(eng->ps.p_cert5p1_argmax_surv);
                        enc.set_buf(0, scratch, c5_sval_off);
                        enc.set_buf(1, scratch, c5_sid_off);
                        enc.set_buf(2, eng->meta_buf, surv_meta_off);
                        enc.set_buf(3, eng->meta_buf, eng->argmax_io_off + 512u);
                        enc.set_buf(4, eng->meta_buf, eng->argmax_io_off);
                        enc.set_buf(5, eng->meta_buf, eng->argmax_io_off + 256u);
                        enc.set_bytes(6, &ad, sizeof(ad));
                        enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        // Compact Cert5p1 survivor-only refinement directly into shared meta_buf (0 fill_neg_inf, 0 2nd/3rd CB!)
                        used_indirect_sampled = true;
                        M5Dims4 rd{T, kC5CandCap, lh.K, kC5PerTCap};
                        enc.set_pso(do_tight ? eng->ps.p_cert5p1_refine_tight_f32 : eng->ps.p_cert5p1_refine_f32);
                        enc.set_buf(0, scratch, sl.rot_off);
                        enc.set_buf(1, lh.b0);
                        enc.set_buf(2, lh.b1);
                        enc.set_buf(3, lh.b2);
                        enc.set_buf(4, lh.b3);
                        enc.set_buf(5, scratch, c5_cand_off);
                        enc.set_buf(6, eng->meta_buf, surv_meta_off);
                        enc.set_buf(7, eng->meta_buf, eng->c5_sval_shared_off);
                        enc.set_buf(8, eng->meta_buf, eng->c5_sid_shared_off);
                        enc.set_bytes(9, &rd, sizeof(rd));
                        if (do_tight) {
                            enc.set_buf(10, scratch, c5_cand_ub_off);
                            enc.set_buf(11, scratch, c5_thresh_off);
                        }
                        enc.dispatch_indirect(eng->meta_buf, surv_meta_off + 4u * 4u, MTLSizeMake(128, 1, 1));
                    }
                } else {
                    // Single-pass zero-`h[32]` Cert5p1 pruned GEMV for ALL T=1..8 (eliminates T>4 503 MB double-read!)
                    const uint32_t p_rps = (T <= 4u) ? 4u : 2u;
                    const uint32_t ptgs = (lh.M + 4u * p_rps - 1u) / (4u * p_rps);
                    M5Dims4 cd{T, lh.M, lh.K, 0u};
                    enc.set_pso(eng->ps.p_cert5p1_pruned_f32[T]);
                    enc.set_buf(0, scratch, sl.rot_off);
                    enc.set_buf(1, scratch, c5_f16_off);
                    enc.set_buf(2, lh.b0);
                    enc.set_buf(3, lh.b1);
                    enc.set_buf(4, lh.b2);
                    enc.set_buf(5, lh.b3);
                    enc.set_buf(6, scratch, c5_thresh_off);
                    enc.set_buf(7, lh.b5);
                    enc.set_buf(8, scratch, c5_norm_off);
                    enc.set_buf(9, lg_buf, lg_off);
                    enc.set_bytes(10, &cd, sizeof(cd));
                    enc.dispatch(MTLSizeMake(ptgs, 1, 1), MTLSizeMake(128, 1, 1));
                }
            } else if (lg_buf != nil) {
                enc_linear_f32(enc, eng->ps, T, eng->lm_head, bhout.buf, bhout.offset, lg_buf, lg_off, scratch, sl.rot_off);
            }
            if (score_mode == 1 && !used_indirect_greedy && lg_buf != nil) {
                enc.barrier();
                M5Dims4 pd{T, eng->vocab_size, 64u, 0u};
                enc.set_pso(eng->ps.p_argmax_part);
                enc.set_buf(0, lg_buf, lg_off);
                enc.set_buf(1, scratch, am_pids_off);
                enc.set_buf(2, scratch, am_pvals_off);
                enc.set_bytes(3, &pd, sizeof(pd));
                enc.dispatch(MTLSizeMake(64u, T, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                enc.set_pso(eng->ps.p_argmax_reduce);
                enc.set_buf(0, scratch, am_pids_off);
                enc.set_buf(1, scratch, am_pvals_off);
                enc.set_buf(2, eng->meta_buf, eng->argmax_io_off);
                enc.set_buf(3, eng->meta_buf, eng->argmax_io_off + 256u);
                enc.set_bytes(4, &pd, sizeof(pd));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
            }
        }

        // Commit final CB & wait
        double total_gpu_ms = 0.0;
        double gpu_by_tag[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        int cnt_by_tag[5] = {0, 0, 0, 0, 0};
        size_t total_cbs = 0;
        if (use_m4) {
            if (@available(macOS 26.0, *)) {
                [(id<MTL4ComputeCommandEncoder>)enc.enc4 endEncoding];
                id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)eng->m4_cbs[m4_slot];
                [cb4 endCommandBuffer];
                id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)ctx->queue4_obj;
                id<MTL4CommandBuffer> arr[1] = {cb4};
                [q4 commit:arr count:1];
                uint64_t final_sig = ++ctx->sync_val;
                [q4 signalEvent:ctx->sync_event value:final_sig];
                eng->m4_slot_sig[m4_slot] = final_sig;
                m4_cb_count++;
                total_cbs = m4_cb_count;
                CFAbsoluteTime tf0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
                BOOL ok = [ctx->sync_event waitUntilSignaledValue:final_sig timeoutMS:60000];
                if (do_prof) prof_final_wait_ms = (CFAbsoluteTimeGetCurrent() - tf0) * 1e3;
                if (!ok) return -10;
                total_gpu_ms = (CFAbsoluteTimeGetCurrent() - prof_t0) * 1e3;
            }
        } else {
            [raw_enc3 endEncoding];
            [cur_cb3 commit];
            all_cbs.push_back({cur_cb3, 4});
            total_cbs = all_cbs.size();
            CFAbsoluteTime tf0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
            [cur_cb3 waitUntilCompleted];
            if (do_prof) prof_final_wait_ms = (CFAbsoluteTimeGetCurrent() - tf0) * 1e3;
            if ([cur_cb3 status] != MTLCommandBufferStatusCompleted) return -10;
            for (const auto &pr : all_cbs) {
                id<MTLCommandBuffer> b = pr.first;
                if ([b status] != MTLCommandBufferStatusCompleted) return -10;
                double dt = ([b GPUEndTime] - [b GPUStartTime]) * 1e3;
                if (dt > 0.0) {
                    total_gpu_ms += dt;
                    int tg = (pr.second >= 0 && pr.second < 5) ? pr.second : 0;
                    gpu_by_tag[tg] += dt;
                    cnt_by_tag[tg]++;
                }
            }
        }
        eng->last_gpu_ms = total_gpu_ms;
        eng->last_io_waits = io_waits;
        if (do_prof) {
            double wall_ms = (CFAbsoluteTimeGetCurrent() - prof_t0) * 1e3;
            fprintf(
                stderr,
                "[M5PROF m4=%d T=%u io_w=%u cbs=%zu] wall=%.2fms gpu=%.2fms (nonmoe=%.2f[%d] cbA=%.2f[%d] passA=%.2f[%d] passB_fin=%.2f[%d] final=%.2f[%d]) | cpu: wait_gate=%.2f resolve=%.2f join=%.2f final_w=%.2f\n",
                use_m4 ? 1 : 0, T, io_waits, total_cbs, wall_ms, total_gpu_ms,
                gpu_by_tag[0], cnt_by_tag[0], gpu_by_tag[1], cnt_by_tag[1],
                gpu_by_tag[2], cnt_by_tag[2], gpu_by_tag[3], cnt_by_tag[3],
                gpu_by_tag[4], cnt_by_tag[4],
                prof_wait_gate_ms, prof_resolve_ms, prof_join_ms, prof_final_wait_ms
            );
        }

        // Rare indirect-filter survivor overflow fallback: run exact full Cert5p1 (+ argmax if greedy)!
        if (used_indirect_greedy || used_indirect_sampled) {
            const uint32_t *smeta = (const uint32_t *)(meta_base + eng->argmax_io_off + 512u + 8u * 4u);
            bool need_fb = (smeta[1] != 0u) || (smeta[0] > kC5CandCap);
            if (!need_fb && used_indirect_sampled) {
                for (uint32_t t = 0; t < T; ++t) {
                    if (smeta[8u + t] == 0u || smeta[8u + t] >= kC5PerTCap) { need_fb = true; break; }
                }
            }
            if (need_fb) {
                if (!lg_buf) lg_buf = eng->ensure_logits_scratch((size_t)T * eng->vocab_size * 4u);
                if (lg_buf) {
                    LamqMtl4Pass fb_pass;
                    if (fb_pass.begin(ctx, true)) {
                        M5Enc fb_enc{};
                        fb_enc.pass4 = &fb_pass;
                        enc_linear_body_f32(fb_enc, eng->ps, T, eng->lm_head, bhout.buf, bhout.offset, lg_buf, lg_off, scratch, sl.rot_off);
                        if (used_indirect_greedy) {
                            fb_enc.barrier();
                            M5Dims4 pd{T, eng->vocab_size, 64u, 0u};
                            fb_enc.set_pso(eng->ps.p_argmax_part);
                            fb_enc.set_buf(0, lg_buf, lg_off);
                            fb_enc.set_buf(1, scratch, am_pids_off);
                            fb_enc.set_buf(2, scratch, am_pvals_off);
                            fb_enc.set_bytes(3, &pd, sizeof(pd));
                            fb_enc.dispatch(MTLSizeMake(64u, T, 1), MTLSizeMake(256, 1, 1));
                            fb_enc.barrier();
                            fb_enc.set_pso(eng->ps.p_argmax_reduce);
                            fb_enc.set_buf(0, scratch, am_pids_off);
                            fb_enc.set_buf(1, scratch, am_pvals_off);
                            fb_enc.set_buf(2, eng->meta_buf, eng->argmax_io_off);
                            fb_enc.set_buf(3, eng->meta_buf, eng->argmax_io_off + 256u);
                            fb_enc.set_bytes(4, &pd, sizeof(pd));
                            fb_enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
                        }
                        if (fb_pass.commit_and_wait() != 0) return -10;
                    }
                }
            } else if (used_indirect_sampled) {
                eng->last_c5_sampled_ok = true;
                eng->last_c5_T = T;
                for (uint32_t t = 0; t < T; ++t) eng->last_c5_cnt[t] = smeta[8u + t];
            }
        }

        if (out_h_bf16.ptr != 0) {
            const size_t hout_bytes = (size_t)T * (size_t)eng->dim * 2u;
            memcpy((void *)(uintptr_t)out_h_bf16.ptr, meta_base + cur_hout_off, hout_bytes);
        }
        if (out_t_actual) *out_t_actual = T;
        if (score_mode == 1 && out_argmax_ids) {
            const uint32_t *am = (const uint32_t *)(meta_base + eng->argmax_io_off);
            memcpy(out_argmax_ids, am, T * sizeof(uint32_t));
        }
        return 0;
    }
}

extern "C" int m5_target_sample_scratch(
    M5TargetEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob
) {
    if (!eng || !eng->ctx || !cfg) return -1;
    if (eng->last_c5_sampled_ok && cfg->T == eng->last_c5_T && eng->meta_buf != nil) {
        const uint8_t *meta_base = (const uint8_t *)[eng->meta_buf contents];
        const float *svals_all = (const float *)(meta_base + eng->c5_sval_shared_off);
        const uint32_t *sids_all = (const uint32_t *)(meta_base + eng->c5_sid_shared_off);
        std::vector<C5CandItem> kept;
        for (uint32_t t = 0; t < cfg->T; ++t) {
            uint32_t tok = 0u;
            float pr = 1.0f;
            if (!c5_build_dist_and_sample_row(
                    svals_all + (size_t)t * 4096u, sids_all + (size_t)t * 4096u,
                    eng->last_c5_cnt[t], *cfg, u_sample ? u_sample[t] : 0.5f, kept, &tok, &pr)) {
                goto dense_sample_fb;
            }
            if (out_tok) out_tok[t] = tok;
            if (out_prob) out_prob[t] = pr;
        }
        return 0;
    }
dense_sample_fb:
    if (!eng->logits_scratch) return -1;
    LamqBufRef b_lg{
        eng->logits_scratch,
        0,
        (NSUInteger)((size_t)cfg->T * (size_t)cfg->V * sizeof(float))
    };
    return lamq_metal_sample_buf_f32(
        eng->ctx, cfg, b_lg, u_sample, out_tok, out_prob,
        nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr
    );
}

extern "C" int m5_target_verify_scratch(
    M5TargetEngine *eng,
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
    if (!eng || !eng->ctx || !cfg || !out_matches || !out_final_tok) return -1;
    if (eng->last_c5_sampled_ok && cfg->T == eng->last_c5_T && cfg->T == K + 1u && K <= 7u && eng->meta_buf != nil) {
        const uint8_t *meta_base = (const uint8_t *)[eng->meta_buf contents];
        const float *svals_all = (const float *)(meta_base + eng->c5_sval_shared_off);
        const uint32_t *sids_all = (const uint32_t *)(meta_base + eng->c5_sid_shared_off);
        std::vector<C5CandItem> kept[8];
        uint32_t sampled_tok[8]{};
        float p_prop[8]{};
        bool ok = true;
        for (uint32_t t = 0; t <= K; ++t) {
            if (!c5_build_dist_and_sample_row(
                    svals_all + (size_t)t * 4096u, sids_all + (size_t)t * 4096u,
                    eng->last_c5_cnt[t], *cfg, u_final, kept[t], &sampled_tok[t], nullptr)) {
                ok = false;
                break;
            }
            if (t < K && proposals) {
                const uint32_t pid = proposals[t];
                auto it = std::lower_bound(kept[t].begin(), kept[t].end(), pid,
                    [](const C5CandItem &c, uint32_t v) { return c.id < v; });
                p_prop[t] = (it != kept[t].end() && it->id == pid) ? it->prob : 0.0f;
            }
        }
        if (ok) {
            if (K == 0u) {
                *out_matches = 0u;
                *out_final_tok = sampled_tok[0];
                return 0;
            }
            uint32_t matches = K;
            for (uint32_t j = 0; j < K; ++j) {
                const float p = p_prop[j];
                const float q = (draft_mode == 0u) ? 1.0f : (draft_q_sel ? draft_q_sel[j] : 0.0f);
                const float u = u_accept ? u_accept[j] : 0.5f;
                const bool acc = (q > 0.0f) && ((p >= q) || (u * q < p));
                if (!acc) {
                    matches = j;
                    break;
                }
            }
            *out_matches = matches;
            if (matches == K || cfg->temp <= 0.0f) {
                *out_final_tok = sampled_tok[matches];
                return 0;
            }
            const uint32_t m = matches;
            const auto &pm = kept[m];
            std::vector<float> res(pm.size(), 0.0f);
            double res_sum = 0.0;
            if (draft_mode == 0u) {
                const uint32_t pid = proposals[m];
                for (size_t i = 0; i < pm.size(); ++i) {
                    float r = (pm[i].id == pid) ? 0.0f : pm[i].prob;
                    res[i] = r;
                    res_sum += (double)r;
                }
            } else {
                const uint32_t q_cnt = draft_q_cnt ? draft_q_cnt[m] : 0u;
                std::vector<std::pair<uint32_t, float>> q_sorted;
                if (q_cnt > 0u && draft_q_ids_u32.ptr && draft_q_probs_f32.ptr) {
                    const uint32_t *qids = (const uint32_t *)(uintptr_t)draft_q_ids_u32.ptr + (size_t)m * draft_q_stride;
                    const float *qprs = (const float *)(uintptr_t)draft_q_probs_f32.ptr + (size_t)m * draft_q_stride;
                    q_sorted.resize(q_cnt);
                    for (uint32_t qi = 0; qi < q_cnt; ++qi) q_sorted[qi] = {qids[qi], qprs[qi]};
                    std::sort(q_sorted.begin(), q_sorted.end(),
                        [](const auto &a, const auto &b) { return a.first < b.first; });
                }
                size_t qi = 0;
                for (size_t i = 0; i < pm.size(); ++i) {
                    while (qi < q_sorted.size() && q_sorted[qi].first < pm[i].id) qi++;
                    float qv = (qi < q_sorted.size() && q_sorted[qi].first == pm[i].id) ? q_sorted[qi].second : 0.0f;
                    float r = std::max(0.0f, pm[i].prob - qv);
                    res[i] = r;
                    res_sum += (double)r;
                }
            }
            if (res_sum <= 1e-30) {
                *out_final_tok = sampled_tok[m];
                return 0;
            }
            const float u_clamped = std::min(std::max(u_final, 0.0f), 0.99999994f);
            const double target_mass = (double)u_clamped * res_sum;
            double acc = 0.0;
            uint32_t chosen = pm.back().id;
            for (size_t i = 0; i < pm.size(); ++i) {
                if (res[i] <= 0.0f) continue;
                acc += (double)res[i];
                chosen = pm[i].id;
                if (acc >= target_mass) break;
            }
            *out_final_tok = chosen;
            return 0;
        }
    }
    if (!eng->logits_scratch) return -1;
    LamqBufRef b_lg{
        eng->logits_scratch,
        0,
        (NSUInteger)((size_t)cfg->T * (size_t)cfg->V * sizeof(float))
    };
    return lamq_metal_verify_buf_f32(
        eng->ctx, cfg, b_lg, K, proposals, draft_q_sel, draft_mode,
        draft_q_cnt, draft_q_stride, draft_q_ids_u32, draft_q_probs_f32,
        u_accept, u_final, out_matches, out_final_tok
    );
}
