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
};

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

struct ArenaFns {
    void *handle = nullptr;
    FnArenaResolveSplit resolve_split = nullptr;
    FnArenaJoinLayer join_layer = nullptr;
    FnArenaPrepareLA prepare_la = nullptr;
    FnArenaCommitLA commit_la = nullptr;
    FnArenaSubmitOcoLA submit_oco_la = nullptr;
    FnArenaCheckAbsent check_absent = nullptr;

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

    // Mistral 5 LM6 / Cert5p1 / F32-out linears (T=1..8)
    id<MTLComputePipelineState> p_lm6_fused_bf16[9]{};
    id<MTLComputePipelineState> p_lm6_fused_t1_large = nil;
    id<MTLComputePipelineState> p_lm6_fused_t1_small = nil;
    id<MTLComputePipelineState> p_lm6_f32[9]{};
    id<MTLComputePipelineState> p_cert5p1_full_f32[9]{};
    id<MTLComputePipelineState> p_cert5p1_pruned_f32[9]{};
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
    id<MTLComputePipelineState> p_fwht4096_f32 = nil;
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
    id<MTLComputePipelineState> p_gdp_replay_deltas = nil;
    id<MTLComputePipelineState> p_gdp_replay_window = nil;

    // DSA
    id<MTLComputePipelineState> p_pack_fp8_append = nil;
    id<MTLComputePipelineState> p_bf16_append = nil;
    id<MTLComputePipelineState> p_fp8_round_128 = nil;
    id<MTLComputePipelineState> p_index_u32[9]{};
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
    id<MTLComputePipelineState> p_r3_w1 = nil;
    id<MTLComputePipelineState> p_r3_w2 = nil;
    id<MTLComputePipelineState> p_mixed_w1 = nil;
    id<MTLComputePipelineState> p_mixed_w2 = nil;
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
        p_rot12_h128 = ctx->pso("m5_multi_rotate12_h128_bf16");
        p_rot12_h256 = ctx->pso("m5_multi_rotate12_h256_bf16");
        p_rot12_h512 = ctx->pso("m5_multi_rotate12_h512_bf16");
        p_fwht4096_f32 = ctx->pso("m5_fwht4096_bf16_to_f32");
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

        if (!is_target) {
            p_rtr2_w1 = ctx->pso("m5_rtr2_f128_w1");
            p_rtr2_w2 = ctx->pso("m5_rtr2_f128_w2");
            return p_rmsnorm && p_mtp_concat_norm && p_rtr2_w1 && p_rtr2_w2 && p_mqa_fp8_s1;
        }
        p_wide_init = ctx->pso("m5_wide_init_bf16");
        p_read_norm = ctx->pso("m5_read_norm_bf16");
        p_res_write = ctx->pso("m5_residual_write_inplace_bf16");
        p_fused_wrn = ctx->pso("m5_fused_write_read_norm_inplace_bf16");
        p_fused_cw = ctx->pso("m5_fused_combine_write_inplace_bf16");
        p_fused_cwrn = ctx->pso("m5_fused_combine_write_read_norm_inplace_bf16");
        p_gdp_step = ctx->pso("m5_gdp_step_fused");
        p_gdp_replay_deltas = ctx->pso("m5_gdp_replay_deltas");
        p_gdp_replay_window = ctx->pso("m5_gdp_replay_window");
        p_la_scores_512 = ctx->pso("m5_la_scores_512");
        p_r3_w1 = ctx->pso("m5_f128_r3_w1_dedup_tok");
        p_r3_w2 = ctx->pso("m5_f128_r3_w2_dedup");
        p_mixed_w1 = ctx->pso("m5_f128_mixed_w1_dedup_tok");
        p_mixed_w2 = ctx->pso("m5_f128_mixed_w2_dedup");
        p_wsum_norm_perm = ctx->pso("m5_weighted_sum_rmsnorm_perm");
        return p_wide_init && p_gdp_step && p_r3_w1 && p_mixed_w1 && p_wsum_norm_perm;
    }
};

// ============================================================================
// Shared Encoding Helpers (Zero Allocation, Pure Metal Command Encoding)
// ============================================================================

static inline void enc_rotate_bf16_to_f32(
    id<MTLComputeCommandEncoder> enc,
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
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:signs.buf offset:signs.offset atIndex:1];
        [enc setBuffer:z_buf offset:z_off atIndex:2];
        [enc setBytes:&T length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T * n_seeds, 1, 1) threadsPerThreadgroup:MTLSizeMake(H, 1, 1)];
    } else if (K == 4096u) {
        [enc setComputePipelineState:ps.p_fwht4096_f32];
        for (uint32_t s = 0; s < n_seeds; ++s) {
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:signs.buf offset:signs.offset + (NSUInteger)s * 4096u * 4u atIndex:1];
            [enc setBuffer:z_buf offset:z_off + (NSUInteger)s * T * 4096u * 4u atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        [enc setComputePipelineState:ps.p_fwht_small_f32];
        for (uint32_t s = 0; s < n_seeds; ++s) {
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:signs.buf offset:signs.offset + (NSUInteger)s * K * 4u atIndex:1];
            [enc setBuffer:z_buf offset:z_off + (NSUInteger)s * T * K * 4u atIndex:2];
            [enc setBytes:&K length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

static void enc_linear_bf16(
    id<MTLComputeCommandEncoder> enc,
    const M5PsoTable &ps,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off
) {
    M5Dims4 d{T, w.M, w.K, w.aux};
    if (w.kind == M5_LIN_LM6) {
        uint32_t n_seeds = w.aux ? w.aux : 1u;
        enc_rotate_bf16_to_f32(enc, ps, T, w.K, n_seeds, x_buf, x_off, w.b3, rot_buf, rot_off);
        if (T == 1u && w.M > 4096u && ps.p_lm6_fused_t1_large != nil) {
            uint32_t tgs = (w.M + 31u) / 32u;
            [enc setComputePipelineState:ps.p_lm6_fused_t1_large];
            [enc setBuffer:rot_buf offset:rot_off atIndex:0];
            [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
            [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
            [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
            [enc setBuffer:w.b4.buf offset:w.b4.offset atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&d length:sizeof(d) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        if (T == 1u && ps.p_lm6_fused_t1_small != nil) {
            uint32_t tgs = (w.M + 7u) / 8u;
            [enc setComputePipelineState:ps.p_lm6_fused_t1_small];
            [enc setBuffer:rot_buf offset:rot_off atIndex:0];
            [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
            [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
            [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
            [enc setBuffer:w.b4.buf offset:w.b4.offset atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&d length:sizeof(d) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        uint32_t sg = (T >= 2u && T <= 4u) ? 4u : 2u;
        uint32_t rps = (T >= 2u && T <= 4u) ? 2u : ((T <= 6u) ? 4u : 3u);
        uint32_t tgs = (w.M + sg * rps - 1u) / (sg * rps);
        [enc setComputePipelineState:ps.p_lm6_fused_bf16[T]];
        [enc setBuffer:rot_buf offset:rot_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:w.b4.buf offset:w.b4.offset atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
        return;
    }
    uint32_t tgs = (w.M + 7u) / 8u;
    if (w.kind == M5_LIN_BF12) {
        [enc setComputePipelineState:ps.p_bf12_bf16[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:w.b3.buf offset:w.b3.offset atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_Q8 && (w.K & 511u) == 0u && w.K >= 2048u && ps.p_q8_sk_bf16[T] != nil) {
        uint32_t sk_tgs = (w.M + 3u) / 4u;
        [enc setComputePipelineState:ps.p_q8_sk_bf16[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(sk_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_Q4 && (w.K & 511u) == 0u && ps.p_q4_wk_bf16[T] != nil) {
        [enc setComputePipelineState:ps.p_q4_wk_bf16[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6 || w.kind == M5_LIN_Q4) {
        id<MTLComputePipelineState> pso = (w.kind == M5_LIN_Q8) ? ps.p_q8_bf16[T]
                                        : ((w.kind == M5_LIN_Q6) ? ps.p_q6_bf16[T] : ps.p_q4_bf16[T]);
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_BF16) {
        [enc setComputePipelineState:ps.p_bf16_bf16[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void enc_linear_f32(
    id<MTLComputeCommandEncoder> enc,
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
        enc_rotate_bf16_to_f32(enc, ps, T, w.K, 1u, x_buf, x_off, w.b4, rot_buf, rot_off);
        [enc setComputePipelineState:ps.p_cert5p1_full_f32[T]];
        [enc setBuffer:rot_buf offset:rot_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:w.b3.buf offset:w.b3.offset atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_LM6_RAW) {
        enc_rotate_bf16_to_f32(enc, ps, T, w.K, 1u, x_buf, x_off, w.b4, rot_buf, rot_off);
        [enc setComputePipelineState:ps.p_lm6_f32[T]];
        [enc setBuffer:rot_buf offset:rot_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_BF12) {
        [enc setComputePipelineState:ps.p_bf12_f32[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:w.b3.buf offset:w.b3.offset atIndex:4];
        [enc setBuffer:y_buf offset:y_off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6) {
        [enc setComputePipelineState:(w.kind == M5_LIN_Q8 ? ps.p_q8_f32[T] : ps.p_q6_f32[T])];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:w.b1.buf offset:w.b1.offset atIndex:2];
        [enc setBuffer:w.b2.buf offset:w.b2.offset atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (w.kind == M5_LIN_BF16) {
        M5ScaledDims sd{T, w.M, w.K, bf16_scale};
        [enc setComputePipelineState:ps.p_bf16_sf32[T]];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:w.b0.buf offset:w.b0.offset atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&sd length:sizeof(sd) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static inline void enc_rmsnorm(
    id<MTLComputeCommandEncoder> enc, const M5PsoTable &ps,
    uint32_t T, uint32_t D, float eps,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &w,
    id<MTLBuffer> y_buf, NSUInteger y_off
) {
    M5NormParams p{D, eps};
    [enc setComputePipelineState:ps.p_rmsnorm];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w.buf offset:w.offset atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_layernorm(
    id<MTLComputeCommandEncoder> enc, const M5PsoTable &ps,
    uint32_t T, uint32_t D, float eps,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &w, const LamqBufRef &b,
    id<MTLBuffer> y_buf, NSUInteger y_off
) {
    M5NormParams p{D, eps};
    [enc setComputePipelineState:ps.p_layernorm];
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:w.buf offset:w.offset atIndex:1];
    [enc setBuffer:b.buf offset:b.offset atIndex:2];
    [enc setBuffer:y_buf offset:y_off atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
    NSUInteger rot_off;     // [4, T, 6144] f32
    NSUInteger idx_ids_off; // [T, 2048] u32
    // Separate dynamic score/parallel-topk scratch buffer allocated on demand for sparse >2048!
};

static void enc_dsa_block(
    id<MTLComputeCommandEncoder> enc,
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
    id<MTLBuffer> sparse_buf, // holds scores + parallel-topk temp when pos+T > index_topk
    id<MTLBuffer> out_buf, NSUInteger out_off,
    bool kv_only = false
) {
    // 1. K/V projections + append into cache at `pos`
    if (dw.kv.kind != M5_LIN_NONE) {
        enc_linear_bf16(enc, ps, T, dw.kv, ax_buf, ax_off, scratch, sl.kv_off, scratch, sl.rot_off);
        M5AppendParams pk{T, head_dim, pos, 2u * head_dim, 0u};
        M5AppendParams pv{T, head_dim, pos, 2u * head_dim, head_dim};
        if (fp8_kv) {
            [enc setComputePipelineState:ps.p_pack_fp8_append];
            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
            [enc setBuffer:cks.buf offset:cks.offset atIndex:2];
            [enc setBytes:&pk length:sizeof(pk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * (head_dim / 128u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:cv.buf offset:cv.offset atIndex:1];
            [enc setBuffer:cvs.buf offset:cvs.offset atIndex:2];
            [enc setBytes:&pv length:sizeof(pv) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * (head_dim / 128u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:ps.p_bf16_append];
            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
            [enc setBytes:&pk length:sizeof(pk) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:cv.buf offset:cv.offset atIndex:1];
            [enc setBytes:&pv length:sizeof(pv) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        enc_linear_bf16(enc, ps, T, dw.wk, ax_buf, ax_off, scratch, sl.kv_off, scratch, sl.rot_off);
        enc_linear_bf16(enc, ps, T, dw.wv, ax_buf, ax_off, scratch, sl.kv_off + (NSUInteger)T * head_dim * 2u, scratch, sl.rot_off);
        M5AppendParams pk{T, head_dim, pos, head_dim, 0u};
        if (fp8_kv) {
            [enc setComputePipelineState:ps.p_pack_fp8_append];
            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
            [enc setBuffer:cks.buf offset:cks.offset atIndex:2];
            [enc setBytes:&pk length:sizeof(pk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * (head_dim / 128u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setBuffer:scratch offset:sl.kv_off + (NSUInteger)T * head_dim * 2u atIndex:0];
            [enc setBuffer:cv.buf offset:cv.offset atIndex:1];
            [enc setBuffer:cvs.buf offset:cvs.offset atIndex:2];
            [enc setBytes:&pk length:sizeof(pk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * (head_dim / 128u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:ps.p_bf16_append];
            [enc setBuffer:scratch offset:sl.kv_off atIndex:0];
            [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
            [enc setBytes:&pk length:sizeof(pk) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:scratch offset:sl.kv_off + (NSUInteger)T * head_dim * 2u atIndex:0];
            [enc setBuffer:cv.buf offset:cv.offset atIndex:1];
            [enc setBytes:&pk length:sizeof(pk) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // 2. Indexer key projection + LayerNorm + FP8 pack/append into indexer cache
    enc_linear_bf16(enc, ps, T, dw.idx_wk, ax_buf, ax_off, scratch, sl.ik_raw_off, scratch, sl.rot_off);
    enc_layernorm(enc, ps, T, index_dim, index_eps, scratch, sl.ik_raw_off, dw.idx_kn_w, dw.idx_kn_b, scratch, sl.ik_nrm_off);
    {
        M5AppendParams pik{T, index_dim, pos, index_dim, 0u};
        [enc setComputePipelineState:ps.p_pack_fp8_append];
        [enc setBuffer:scratch offset:sl.ik_nrm_off atIndex:0];
        [enc setBuffer:cik.buf offset:cik.offset atIndex:1];
        [enc setBuffer:ciks.buf offset:ciks.offset atIndex:2];
        [enc setBytes:&pik length:sizeof(pik) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T * (index_dim / 128u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (kv_only) return;

    // 3. Query projection
    enc_linear_bf16(enc, ps, T, dw.wq, ax_buf, ax_off, scratch, sl.q_off, scratch, sl.rot_off);

    // 4. Optional sparse indexer scoring + radix top-K (when pos + T > index_topk)
    const uint32_t n_keys = pos + T;
    const bool is_sparse = (n_keys > index_topk);
    if (is_sparse && sparse_buf != nil) {
        enc_layernorm(enc, ps, T, dim, index_eps, ax_buf, ax_off, dw.idx_qn_w, dw.idx_qn_b, scratch, sl.iq_in_off);
        enc_linear_bf16(enc, ps, T, dw.idx_wq_b, scratch, sl.iq_in_off, scratch, sl.iq_off, scratch, sl.rot_off);
        // FP8 block-128 round iq in-place
        [enc setComputePipelineState:ps.p_fp8_round_128];
        [enc setBuffer:scratch offset:sl.iq_off atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(T * index_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // weights_proj -> [T, 4] f32 scaled by (index_dim * index_heads)^-0.5
        WrappedLin wp;
        wp.kind = M5_LIN_BF16;
        wp.M = index_heads;
        wp.K = dim;
        wp.b0 = dw.idx_weights_proj;
        float w_scale = 1.0f / std::sqrt((float)(index_dim * index_heads));
        enc_linear_f32(enc, ps, T, wp, ax_buf, ax_off, scratch, sl.iw_off, scratch, sl.rot_off, w_scale);

        // Score all n_keys
        uint32_t stride = n_keys;
        M5IndexParams ip{pos, n_keys, stride, index_heads};
        [enc setComputePipelineState:ps.p_index_u32[T]];
        [enc setBuffer:scratch offset:sl.iq_off atIndex:0];
        [enc setBuffer:cik.buf offset:cik.offset atIndex:1];
        [enc setBuffer:ciks.buf offset:ciks.offset atIndex:2];
        [enc setBuffer:scratch offset:sl.iw_off atIndex:3];
        [enc setBuffer:sparse_buf offset:0 atIndex:4];
        [enc setBytes:&ip length:sizeof(ip) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n_keys + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Top-K: parallel 4-stage when n_keys >= 16384, single-stage 4-pass radix otherwise
        if (n_keys >= 16384u) {
            constexpr uint32_t P = 32u, EQ_CAP = 8192u;
            NSUInteger off_ph = lamq_align_up((size_t)T * stride * 4u, 256u);
            NSUInteger off_meta = lamq_align_up(off_ph + (size_t)T * P * 2048u * 4u, 256u);
            NSUInteger off_tgo = lamq_align_up(off_meta + (size_t)T * 4u * 4u, 256u);
            NSUInteger off_gt = lamq_align_up(off_tgo + (size_t)T * P * 2u * 4u, 256u);
            NSUInteger off_eqk = lamq_align_up(off_gt + (size_t)T * index_topk * 4u, 256u);
            NSUInteger off_eqi = lamq_align_up(off_eqk + (size_t)T * EQ_CAP * 4u, 256u);
            M5TopkParams tp{n_keys, stride, index_topk, P, EQ_CAP};

            [enc setComputePipelineState:ps.p_topk_s1];
            [enc setBuffer:sparse_buf offset:0 atIndex:0];
            [enc setBuffer:sparse_buf offset:off_ph atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(P, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ps.p_topk_s2];
            [enc setBuffer:sparse_buf offset:off_ph atIndex:0];
            [enc setBuffer:sparse_buf offset:off_meta atIndex:1];
            [enc setBuffer:sparse_buf offset:off_tgo atIndex:2];
            [enc setBytes:&tp length:sizeof(tp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ps.p_topk_s3];
            [enc setBuffer:sparse_buf offset:0 atIndex:0];
            [enc setBuffer:sparse_buf offset:off_meta atIndex:1];
            [enc setBuffer:sparse_buf offset:off_tgo atIndex:2];
            [enc setBuffer:sparse_buf offset:off_gt atIndex:3];
            [enc setBuffer:sparse_buf offset:off_eqk atIndex:4];
            [enc setBuffer:sparse_buf offset:off_eqi atIndex:5];
            [enc setBytes:&tp length:sizeof(tp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(P, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ps.p_topk_s4];
            [enc setBuffer:sparse_buf offset:0 atIndex:0];
            [enc setBuffer:sparse_buf offset:off_meta atIndex:1];
            [enc setBuffer:sparse_buf offset:off_gt atIndex:2];
            [enc setBuffer:sparse_buf offset:off_eqk atIndex:3];
            [enc setBuffer:sparse_buf offset:off_eqi atIndex:4];
            [enc setBuffer:scratch offset:sl.idx_ids_off atIndex:5];
            [enc setBytes:&tp length:sizeof(tp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            M5TopkParams tp{n_keys, stride, index_topk, 1u, 0u};
            [enc setComputePipelineState:ps.p_radix_topk];
            [enc setBuffer:sparse_buf offset:0 atIndex:0];
            [enc setBuffer:scratch offset:sl.idx_ids_off atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // 5. 16-head shared-KV MQA (Split-K S=4 when active keys >= 512, S=1 otherwise)
    uint32_t est = is_sparse ? index_topk : n_keys;
    uint32_t splits = (est >= 512u) ? 4u : 1u;
    M5MqaParams mp{pos, T, index_topk, is_sparse ? 1u : 0u, splits};
    if (splits == 1u) {
        [enc setComputePipelineState:(fp8_kv ? ps.p_mqa_fp8_s1 : ps.p_mqa_bf16_s1)];
        [enc setBuffer:scratch offset:sl.q_off atIndex:0];
        [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
        [enc setBuffer:(fp8_kv ? cks.buf : ck.buf) offset:(fp8_kv ? cks.offset : ck.offset) atIndex:2];
        [enc setBuffer:cv.buf offset:cv.offset atIndex:3];
        [enc setBuffer:(fp8_kv ? cvs.buf : cv.buf) offset:(fp8_kv ? cvs.offset : cv.offset) atIndex:4];
        [enc setBuffer:scratch offset:sl.idx_ids_off atIndex:5];
        [enc setBuffer:scratch offset:sl.mqa_out_off atIndex:6];
        [enc setBuffer:scratch offset:sl.mqa_stat_off atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc setComputePipelineState:(fp8_kv ? ps.p_mqa_fp8_sk : ps.p_mqa_bf16_sk)];
        [enc setBuffer:scratch offset:sl.q_off atIndex:0];
        [enc setBuffer:ck.buf offset:ck.offset atIndex:1];
        [enc setBuffer:(fp8_kv ? cks.buf : ck.buf) offset:(fp8_kv ? cks.offset : ck.offset) atIndex:2];
        [enc setBuffer:cv.buf offset:cv.offset atIndex:3];
        [enc setBuffer:(fp8_kv ? cvs.buf : cv.buf) offset:(fp8_kv ? cvs.offset : cv.offset) atIndex:4];
        [enc setBuffer:scratch offset:sl.idx_ids_off atIndex:5];
        [enc setBuffer:scratch offset:sl.mqa_part_off atIndex:6];
        [enc setBuffer:scratch offset:sl.mqa_stat_off atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, splits, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        [enc setComputePipelineState:ps.p_mqa_reduce];
        [enc setBuffer:scratch offset:sl.mqa_part_off atIndex:0];
        [enc setBuffer:scratch offset:sl.mqa_stat_off atIndex:1];
        [enc setBuffer:scratch offset:sl.mqa_out_off atIndex:2];
        [enc setBytes:&splits length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 6. Output projection wo -> out_buf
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

struct M5MtpEngine {
    LamqMetalContext *ctx = nullptr;
    M5PsoTable ps;

    uint32_t dim = 3072, heads = 16, head_dim = 256;
    uint32_t index_heads = 4, index_dim = 128, index_topk = 2048;
    uint32_t experts = 512, top_k = 10, latent = 768, expert_hidden = 4096;
    bool fp8_kv = true, fp8_index = true;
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

    // Reusable scratch + small shared host-readable results buffer
    id<MTLBuffer> sparse_buf = nil;
    size_t sparse_cap = 0;
    id<MTLBuffer> host_io_buf = nil; // top2_ids, top2_probs, lookup_cands, lookup_stats, token_id
    id<MTLBuffer> logits_scratch = nil;
    size_t logits_scratch_cap = 0;

    double last_gpu_ms = 0.0;

    id<MTLBuffer> ensure_sparse(size_t need) {
        if (sparse_buf && sparse_cap >= need) return sparse_buf;
        size_t cap = lamq_align_up(std::max(need, (size_t)256 << 10), 16384u);
        sparse_buf = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        sparse_cap = sparse_buf ? cap : 0;
        return sparse_buf;
    }

    id<MTLBuffer> ensure_logits_scratch(size_t need) {
        if (logits_scratch && logits_scratch_cap >= need) return logits_scratch;
        size_t cap = lamq_align_up(need, 16384u);
        logits_scratch = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        logits_scratch_cap = logits_scratch ? cap : 0;
        return logits_scratch;
    }
};

extern "C" M5MtpEngine *m5_mtp_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5MtpDesc *desc,
    char *err_buf,
    size_t err_cap
) {
    if (!desc || !common_metal_src || !m5_metal_src) return nullptr;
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

        auto *eng = new M5MtpEngine();
        eng->ctx = ctx;
        if (!eng->ps.init(ctx, false)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing required mistral5 mtp PSO");
            delete eng;
            lamq_metal_destroy(ctx);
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

        eng->expert_bank = wrap_view(ctx, desc->expert_bank);
        eng->fiber128_rtr2 = wrap_view(ctx, desc->fiber128_rtr2);
        eng->signs_768 = wrap_view(ctx, desc->signs_768);
        eng->signs_4096 = wrap_view(ctx, desc->signs_4096);

        eng->hot_embed_rows = desc->hot_embed_rows;
        eng->hot_embed_table = wrap_view(ctx, desc->hot_embed_table);
        eng->draft_vocab_size = desc->draft_vocab_size;
        eng->draft_head = wrap_lin(ctx, desc->draft_head);

        eng->host_io_buf = [ctx->device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        return eng;
    }
}

extern "C" void m5_mtp_destroy(M5MtpEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        delete eng;
        lamq_metal_destroy(ctx);
    }
}

extern "C" void m5_mtp_invalidate_cache(M5MtpEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool { eng->ctx->clear_dynamic_maps(); }
}

extern "C" double m5_mtp_last_gpu_ms(const M5MtpEngine *eng) {
    return eng ? eng->last_gpu_ms : 0.0;
}

extern "C" int m5_mtp_kv_only_step(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
) {
    if (!eng || T < 1u || T > 8u || !cache) return -1;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        LamqBufRef b_emb = ctx->wrap_fresh(emb_bf16);
        LamqBufRef b_hid = ctx->wrap_fresh(hid_bf16);
        LamqBufRef ck = wrap_view(ctx, cache->k, true);
        LamqBufRef cks = wrap_view(ctx, cache->k_scale, true);
        LamqBufRef cv = wrap_view(ctx, cache->v, true);
        LamqBufRef cvs = wrap_view(ctx, cache->v_scale, true);
        LamqBufRef cik = wrap_view(ctx, cache->ik, true);
        LamqBufRef ciks = wrap_view(ctx, cache->ik_scale, true);
        if (!b_emb.buf || !b_hid.buf || !ck.buf || !cv.buf || !cik.buf || !ciks.buf) return -2;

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
        DsaScratchLayout sl{};
        sl.kv_off     = alloc((size_t)T * 2u * eng->head_dim * 2u);
        sl.ik_raw_off = alloc((size_t)T * eng->index_dim * 2u);
        sl.ik_nrm_off = alloc((size_t)T * eng->index_dim * 2u);
        sl.rot_off    = alloc((size_t)T * 2u * D * 4u);

        id<MTLBuffer> scratch = ctx->ensure_scratch(off);
        if (!scratch) return -3;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. concat(rmsnorm(emb), rmsnorm(hid)) -> pair [T, 2*D]
        {
            M5NormParams np{D, eng->norm_eps};
            [enc setComputePipelineState:eng->ps.p_mtp_concat_norm];
            [enc setBuffer:b_emb.buf offset:b_emb.offset atIndex:0];
            [enc setBuffer:b_hid.buf offset:b_hid.offset atIndex:1];
            [enc setBuffer:eng->mtp_norm_e.buf offset:eng->mtp_norm_e.offset atIndex:2];
            [enc setBuffer:eng->mtp_norm_h.buf offset:eng->mtp_norm_h.offset atIndex:3];
            [enc setBuffer:scratch offset:pair_off atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2u * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 2. mtp_linear(pair) -> x [T, D]
        enc_linear_bf16(enc, eng->ps, T, eng->mtp_linear, scratch, pair_off, scratch, x_off, scratch, sl.rot_off);
        // 3. attention_norm(x) -> ax [T, D]
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->attn_norm, scratch, ax_off);
        // 4. KV + indexer key append only
        enc_dsa_block(
            enc, eng->ps, T, pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
            eng->fp8_kv, eng->index_eps, eng->dsa, scratch, ax_off,
            ck, cks, cv, cvs, cik, ciks, scratch, sl, nil, nil, 0, true
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -10;
        eng->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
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
    float    *out_lookup_stats
) {
    if (!eng || T < 1u || T > 8u || !cache) return -1;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        const bool gather_hot = (use_hot_embed != 0 && T == 1u && eng->hot_embed_table.buf != nil && token_id < eng->hot_embed_rows);
        LamqBufRef b_emb = gather_hot ? LamqBufRef{nil, 0, 0} : ctx->wrap_fresh(emb_bf16);
        LamqBufRef b_hid = ctx->wrap_fresh(hid_bf16);
        LamqBufRef b_hout = ctx->wrap_fresh(h_out_bf16);
        LamqBufRef ck = wrap_view(ctx, cache->k, true);
        LamqBufRef cks = wrap_view(ctx, cache->k_scale, true);
        LamqBufRef cv = wrap_view(ctx, cache->v, true);
        LamqBufRef cvs = wrap_view(ctx, cache->v_scale, true);
        LamqBufRef cik = wrap_view(ctx, cache->ik, true);
        LamqBufRef ciks = wrap_view(ctx, cache->ik_scale, true);
        if ((!gather_hot && !b_emb.buf) || !b_hid.buf || !b_hout.buf || !ck.buf || !cv.buf || !cik.buf || !ciks.buf) return -2;

        LamqBufRef b_logits_out{nil, 0, 0};
        if (score_mode == 2) {
            b_logits_out = ctx->wrap_fresh(out_logits_f32);
            if (!b_logits_out.buf) return -2;
        }

        const uint32_t D = eng->dim;
        const uint32_t routes = T * eng->top_k;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(off, 256u);
            off = r + bytes;
            return r;
        };
        NSUInteger emb_tmp_off  = alloc((size_t)T * D * 2u);
        NSUInteger pair_off     = alloc((size_t)T * 2u * D * 2u);
        NSUInteger x_off        = alloc((size_t)T * D * 2u);
        NSUInteger sc_off       = alloc((size_t)T * D * 2u);
        NSUInteger ax_off       = alloc((size_t)T * D * 2u);
        NSUInteger attn_out_off = alloc((size_t)T * D * 2u);
        NSUInteger fx_off       = alloc((size_t)T * D * 2u);
        NSUInteger sh_mid_off   = alloc((size_t)T * eng->expert_hidden * 2u);
        NSUInteger sh_out_off   = alloc((size_t)T * D * 2u);
        NSUInteger gate_lg_off  = alloc((size_t)T * eng->experts * 4u);
        NSUInteger ids_off      = alloc((size_t)routes * 4u);
        NSUInteger wts_off      = alloc((size_t)routes * 4u);
        NSUInteger lat_off      = alloc((size_t)T * eng->latent * 2u);
        NSUInteger z1_off       = alloc((size_t)T * eng->latent * 2u);
        NSUInteger moe_h_off    = alloc((size_t)routes * eng->expert_hidden * 2u);
        NSUInteger z2_off       = alloc((size_t)routes * eng->expert_hidden * 2u);
        NSUInteger moe_y_off    = alloc((size_t)routes * eng->latent * 2u);
        NSUInteger moe_z_off    = alloc((size_t)T * eng->latent * 2u);
        NSUInteger routed_off   = alloc((size_t)T * D * 2u);

        DsaScratchLayout sl{};
        sl.q_off        = alloc((size_t)T * eng->heads * eng->head_dim * 2u);
        sl.kv_off       = alloc((size_t)T * 2u * eng->head_dim * 2u);
        sl.ik_raw_off   = alloc((size_t)T * eng->index_dim * 2u);
        sl.ik_nrm_off   = alloc((size_t)T * eng->index_dim * 2u);
        sl.iq_in_off    = alloc((size_t)T * D * 2u);
        sl.iq_off       = alloc((size_t)T * eng->index_heads * eng->index_dim * 2u);
        sl.iw_off       = alloc((size_t)T * eng->index_heads * 4u);
        sl.mqa_out_off  = alloc((size_t)T * eng->heads * eng->head_dim * 2u);
        sl.mqa_part_off = alloc((size_t)T * 4u * eng->heads * eng->head_dim * 4u);
        sl.mqa_stat_off = alloc((size_t)T * 4u * eng->heads * 2u * 4u);
        sl.rot_off      = alloc((size_t)T * 2u * D * 4u);
        sl.idx_ids_off  = alloc((size_t)T * eng->index_topk * 4u);

        id<MTLBuffer> scratch = ctx->ensure_scratch(off);
        if (!scratch) return -3;

        id<MTLBuffer> sparse_buf = nil;
        if (pos + T > eng->index_topk) {
            sparse_buf = eng->ensure_sparse(sparse_scratch_needed(T, pos + T, eng->index_topk));
            if (!sparse_buf) return -3;
        }

        // Prepare shared host_io_buf layout:
        //   [0..63]:    token_id (u32) + lookup_cand_ids (up to 8 u32)
        //   [64..127]:  top2_ids (2*T u32)
        //   [128..191]: top2_probs (2*T f32)
        //   [256..383]: lookup_stats (16 f32)
        uint8_t *io_base = (uint8_t *)[eng->host_io_buf contents];
        uint32_t *io_tok = (uint32_t *)(io_base + 0);
        uint32_t *io_cands = (uint32_t *)(io_base + 16);
        uint32_t *io_top2_ids = (uint32_t *)(io_base + 64);
        float    *io_top2_probs = (float *)(io_base + 128);
        float    *io_lu_stats = (float *)(io_base + 256);
        if (gather_hot) io_tok[0] = token_id;
        uint32_t n_lu = std::min(n_lookup_cands, 8u);
        if (n_lu > 0u && lookup_cand_ids) {
            memcpy(io_cands, lookup_cand_ids, n_lu * sizeof(uint32_t));
        }

        id<MTLBuffer> lg_buf = nil;
        NSUInteger lg_off = 0;
        if (score_mode == 2) {
            lg_buf = b_logits_out.buf;
            lg_off = b_logits_out.offset;
        } else if (score_mode == 1 && eng->draft_head.kind != M5_LIN_NONE) {
            lg_buf = eng->ensure_logits_scratch((size_t)T * eng->draft_vocab_size * 4u);
            if (!lg_buf) return -3;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 0. Optional GPU HotEmbedCache lookup
        id<MTLBuffer> emb_b = b_emb.buf;
        NSUInteger emb_o = b_emb.offset;
        if (gather_hot) {
            [enc setComputePipelineState:eng->ps.p_embed_gather];
            [enc setBuffer:eng->hot_embed_table.buf offset:eng->hot_embed_table.offset atIndex:0];
            [enc setBuffer:eng->host_io_buf offset:0 atIndex:1];
            [enc setBuffer:scratch offset:emb_tmp_off atIndex:2];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            emb_b = scratch;
            emb_o = emb_tmp_off;
        }

        // 1. Entry: concat(rmsnorm(emb), rmsnorm(hid)) -> mtp_linear -> x
        {
            M5NormParams np{D, eng->norm_eps};
            [enc setComputePipelineState:eng->ps.p_mtp_concat_norm];
            [enc setBuffer:emb_b offset:emb_o atIndex:0];
            [enc setBuffer:b_hid.buf offset:b_hid.offset atIndex:1];
            [enc setBuffer:eng->mtp_norm_e.buf offset:eng->mtp_norm_e.offset atIndex:2];
            [enc setBuffer:eng->mtp_norm_h.buf offset:eng->mtp_norm_h.offset atIndex:3];
            [enc setBuffer:scratch offset:pair_off atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2u * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_linear_bf16(enc, eng->ps, T, eng->mtp_linear, scratch, pair_off, scratch, x_off, scratch, sl.rot_off);

        // 2. Shortcut MoE pre-norm + router gate + top-10 routing + down_proj
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->sc_pre_norm, scratch, sc_off);
        enc_linear_f32(enc, eng->ps, T, eng->gate, scratch, sc_off, scratch, gate_lg_off, scratch, sl.rot_off);
        {
            [enc setComputePipelineState:eng->ps.p_route_512];
            [enc setBuffer:scratch offset:gate_lg_off atIndex:0];
            [enc setBuffer:eng->router_biases.buf offset:eng->router_biases.offset atIndex:1];
            [enc setBuffer:scratch offset:ids_off atIndex:2];
            [enc setBuffer:scratch offset:wts_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        enc_linear_bf16(enc, eng->ps, T, eng->down_proj, scratch, sc_off, scratch, lat_off, scratch, sl.rot_off);

        // 3. DSA attention -> x += attn_out
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->attn_norm, scratch, ax_off);
        enc_dsa_block(
            enc, eng->ps, T, pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
            eng->fp8_kv, eng->index_eps, eng->dsa, scratch, ax_off,
            ck, cks, cv, cvs, cik, ciks, scratch, sl, sparse_buf, scratch, attn_out_off, false
        );
        {
            uint32_t n_el = T * D;
            [enc setComputePipelineState:eng->ps.p_add_inplace];
            [enc setBuffer:scratch offset:x_off atIndex:0];
            [enc setBuffer:scratch offset:attn_out_off atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 4. Shared FFN: ffn_norm -> sh_w1 -> clamped_relu2 -> sh_w2
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->ffn_norm, scratch, fx_off);
        enc_linear_bf16(enc, eng->ps, T, eng->sh_w1, scratch, fx_off, scratch, sh_mid_off, scratch, sl.rot_off);
        {
            uint32_t n_el = T * eng->expert_hidden;
            [enc setComputePipelineState:eng->ps.p_clamped_relu2];
            [enc setBuffer:scratch offset:sh_mid_off atIndex:0];
            [enc setBuffer:scratch offset:sh_mid_off atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_linear_bf16(enc, eng->ps, T, eng->sh_w2, scratch, sh_mid_off, scratch, sh_out_off, scratch, sl.rot_off);

        // 5. Pinned 512-expert rtr2 Fiber128-Triple MoE: qrot768 -> w1 -> qhad4096 -> w2 -> wsum_rmsnorm -> up_proj
        {
            [enc setComputePipelineState:eng->ps.p_qrot768];
            [enc setBuffer:scratch offset:lat_off atIndex:0];
            [enc setBuffer:eng->signs_768.buf offset:eng->signs_768.offset atIndex:1];
            [enc setBuffer:scratch offset:z1_off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:eng->ps.p_rtr2_w1];
            [enc setBuffer:scratch offset:z1_off atIndex:0];
            [enc setBuffer:eng->expert_bank.buf offset:eng->expert_bank.offset atIndex:1];
            [enc setBuffer:scratch offset:ids_off atIndex:2];
            [enc setBuffer:eng->fiber128_rtr2.buf offset:eng->fiber128_rtr2.offset atIndex:3];
            [enc setBuffer:scratch offset:moe_h_off atIndex:4];
            [enc setBytes:&eng->top_k length:sizeof(uint32_t) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(256u, routes, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:eng->ps.p_qhad4096];
            [enc setBuffer:scratch offset:moe_h_off atIndex:0];
            [enc setBuffer:eng->signs_4096.buf offset:eng->signs_4096.offset atIndex:1];
            [enc setBuffer:scratch offset:z2_off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(routes, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:eng->ps.p_rtr2_w2];
            [enc setBuffer:scratch offset:z2_off atIndex:0];
            [enc setBuffer:eng->expert_bank.buf offset:eng->expert_bank.offset atIndex:1];
            [enc setBuffer:scratch offset:ids_off atIndex:2];
            [enc setBuffer:eng->fiber128_rtr2.buf offset:eng->fiber128_rtr2.offset atIndex:3];
            [enc setBuffer:scratch offset:moe_y_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(48u, routes, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:eng->ps.p_wsum_norm];
            [enc setBuffer:scratch offset:moe_y_off atIndex:0];
            [enc setBuffer:scratch offset:wts_off atIndex:1];
            [enc setBuffer:eng->routed_norm.buf offset:eng->routed_norm.offset atIndex:2];
            [enc setBuffer:scratch offset:moe_z_off atIndex:3];
            [enc setBytes:&eng->top_k length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_linear_bf16(enc, eng->ps, T, eng->up_proj, scratch, moe_z_off, scratch, routed_off, scratch, sl.rot_off);

        // 6. x += routed + shared; h_out = mtp_norm(x)
        {
            uint32_t n_el = T * D;
            [enc setComputePipelineState:eng->ps.p_add2_inplace];
            [enc setBuffer:scratch offset:x_off atIndex:0];
            [enc setBuffer:scratch offset:routed_off atIndex:1];
            [enc setBuffer:scratch offset:sh_out_off atIndex:2];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, scratch, x_off, eng->mtp_norm, b_hout.buf, b_hout.offset);

        // 7. Optional DraftHead + top2_prob + lookup_gate inside the SAME 1-CB!
        if (score_mode >= 1 && eng->draft_head.kind != M5_LIN_NONE && lg_buf != nil) {
            enc_linear_f32(enc, eng->ps, T, eng->draft_head, b_hout.buf, b_hout.offset, lg_buf, lg_off, scratch, sl.rot_off);
            if (score_mode == 1) {
                M5Dims4 td{T, eng->draft_vocab_size, 0u, 0u};
                [enc setComputePipelineState:eng->ps.p_top2_prob];
                [enc setBuffer:lg_buf offset:lg_off atIndex:0];
                [enc setBuffer:eng->host_io_buf offset:64 atIndex:1];
                [enc setBuffer:eng->host_io_buf offset:128 atIndex:2];
                [enc setBytes:&td length:sizeof(td) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (n_lu > 0u) {
                M5LookupGateParams lp{eng->draft_vocab_size, n_lu, lookup_inv_temp};
                [enc setComputePipelineState:eng->ps.p_lookup_gate];
                [enc setBuffer:lg_buf offset:lg_off atIndex:0];
                [enc setBuffer:eng->host_io_buf offset:16 atIndex:1];
                [enc setBuffer:eng->host_io_buf offset:256 atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -10;
        eng->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;

        if (score_mode == 1 && out_top2_ids && out_top2_probs) {
            memcpy(out_top2_ids, io_top2_ids, 2u * T * sizeof(uint32_t));
            memcpy(out_top2_probs, io_top2_probs, 2u * T * sizeof(float));
        }
        if (n_lu > 0u && out_lookup_stats) {
            memcpy(out_lookup_stats, io_lu_stats, 2u * n_lu * sizeof(float));
        }
        return 0;
    }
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

    // Reusable private & shared buffers
    id<MTLBuffer> meta_buf = nil;      // StorageModeShared: MoeMetaSlot[n_moe_blocks] + argmax_io
    size_t argmax_io_off = 0;
    id<MTLBuffer> sparse_buf = nil;
    size_t sparse_cap = 0;
    id<MTLBuffer> logits_scratch = nil;
    size_t logits_scratch_cap = 0;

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
        size_t cap = lamq_align_up(std::max(need, (size_t)256 << 10), 16384u);
        sparse_buf = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        sparse_cap = sparse_buf ? cap : 0;
        return sparse_buf;
    }

    id<MTLBuffer> ensure_logits_scratch(size_t need) {
        if (logits_scratch && logits_scratch_cap >= need) return logits_scratch;
        size_t cap = lamq_align_up(need, 16384u);
        logits_scratch = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
        logits_scratch_cap = logits_scratch ? cap : 0;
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
        return delta_buf != nil;
    }
};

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
    for (const auto &g : g3) {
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
    for (const auto &g : go) {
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
    id<MTLComputeCommandEncoder> enc,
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

    // 1. Dedicated fast-path r == 3 (`rtr1p75`, 83.7% of Mistral 5 Nano experts)
    if (n3u > 0u && n3r > 0u) {
        M5MoeDedupParams mp{max_m, n3u};
        [enc setComputePipelineState:ps.p_r3_w1];
        [enc setBuffer:scratch offset:z1_off atIndex:0];
        [enc setBuffer:slab.buf offset:slab.offset atIndex:1];
        [enc setBuffer:meta_buf offset:blks_off atIndex:2];
        [enc setBuffer:meta_buf offset:cnts_off atIndex:3];
        [enc setBuffer:meta_buf offset:slts_off atIndex:4];
        [enc setBuffer:meta_buf offset:toks_off atIndex:5];
        [enc setBuffer:eng->fiber128_shared.buf offset:eng->fiber128_shared.offset atIndex:6];
        [enc setBuffer:scratch offset:moe_h_off atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(256u, n3u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ps.p_qhad4096];
        [enc setBuffer:scratch offset:moe_h_off atIndex:0];
        [enc setBuffer:eng->signs_4096.buf offset:eng->signs_4096.offset atIndex:1];
        [enc setBuffer:scratch offset:z2_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n3r, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        NSUInteger dst_off = moe_out_base_off + (NSUInteger)out_route_offset * 768u * 2u;
        [enc setComputePipelineState:ps.p_r3_w2];
        [enc setBuffer:scratch offset:z2_off atIndex:0];
        [enc setBuffer:slab.buf offset:slab.offset atIndex:1];
        [enc setBuffer:meta_buf offset:blks_off atIndex:2];
        [enc setBuffer:meta_buf offset:cnts_off atIndex:3];
        [enc setBuffer:meta_buf offset:slts_off atIndex:4];
        [enc setBuffer:eng->fiber128_shared.buf offset:eng->fiber128_shared.offset atIndex:5];
        [enc setBuffer:scratch offset:dst_off atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(48u, n3u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 2. Remaining mixed rates r != 3 (packed right after r == 3)
    uint32_t nou = nu - n3u;
    uint32_t nor = nr - n3r;
    if (nou > 0u && nor > 0u) {
        M5MoeDedupParams mp{max_m, nou};
        [enc setComputePipelineState:ps.p_mixed_w1];
        [enc setBuffer:scratch offset:z1_off atIndex:0];
        [enc setBuffer:slab.buf offset:slab.offset atIndex:1];
        [enc setBuffer:meta_buf offset:blks_off + (NSUInteger)n3u * 4u atIndex:2];
        [enc setBuffer:meta_buf offset:rts_off + (NSUInteger)n3u atIndex:3];
        [enc setBuffer:meta_buf offset:cnts_off + (NSUInteger)n3u * 4u atIndex:4];
        [enc setBuffer:meta_buf offset:slts_off + (NSUInteger)n3u * max_m atIndex:5];
        [enc setBuffer:meta_buf offset:toks_off + (NSUInteger)n3r atIndex:6];
        [enc setBuffer:eng->mixed_shifts.buf offset:eng->mixed_shifts.offset atIndex:7];
        [enc setBuffer:eng->mixed_books.buf offset:eng->mixed_books.offset atIndex:8];
        [enc setBuffer:eng->fiber128_shared.buf offset:eng->fiber128_shared.offset atIndex:9];
        [enc setBuffer:eng->fiber128_r1.buf offset:eng->fiber128_r1.offset atIndex:10];
        [enc setBuffer:scratch offset:moe_h_off atIndex:11];
        [enc setBytes:&mp length:sizeof(mp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(256u, nou, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:ps.p_qhad4096];
        [enc setBuffer:scratch offset:moe_h_off atIndex:0];
        [enc setBuffer:eng->signs_4096.buf offset:eng->signs_4096.offset atIndex:1];
        [enc setBuffer:scratch offset:z2_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nor, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        NSUInteger dst_off = moe_out_base_off + (NSUInteger)(out_route_offset + n3r) * 768u * 2u;
        [enc setComputePipelineState:ps.p_mixed_w2];
        [enc setBuffer:scratch offset:z2_off atIndex:0];
        [enc setBuffer:slab.buf offset:slab.offset atIndex:1];
        [enc setBuffer:meta_buf offset:blks_off + (NSUInteger)n3u * 4u atIndex:2];
        [enc setBuffer:meta_buf offset:rts_off + (NSUInteger)n3u atIndex:3];
        [enc setBuffer:meta_buf offset:cnts_off + (NSUInteger)n3u * 4u atIndex:4];
        [enc setBuffer:meta_buf offset:slts_off + (NSUInteger)n3u * max_m atIndex:5];
        [enc setBuffer:eng->mixed_shifts.buf offset:eng->mixed_shifts.offset atIndex:6];
        [enc setBuffer:eng->mixed_books.buf offset:eng->mixed_books.offset atIndex:7];
        [enc setBuffer:eng->fiber128_shared.buf offset:eng->fiber128_shared.offset atIndex:8];
        [enc setBuffer:eng->fiber128_r1.buf offset:eng->fiber128_r1.offset atIndex:9];
        [enc setBuffer:scratch offset:dst_off atIndex:10];
        [enc setBytes:&mp length:sizeof(mp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(48u, nou, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
                tb.res_slab = wrap_view(ctx, sd.res_slab);
                tb.res_blocks_cpu = (const uint32_t *)(uintptr_t)sd.res_blocks.ptr;
                tb.res_rates_cpu = (const uint8_t *)(uintptr_t)sd.res_rates.ptr;
            }
        }

        size_t meta_sz = lamq_align_up((size_t)std::max(1u, eng->n_moe_blocks) * sizeof(MoeMetaSlot), 256u);
        eng->argmax_io_off = meta_sz;
        size_t total_meta = lamq_align_up(meta_sz + 4096u, 16384u);
        eng->meta_buf = [ctx->device newBufferWithLength:total_meta options:MTLResourceStorageModeShared];
        return eng;
    }
}

extern "C" void m5_target_destroy(M5TargetEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        delete eng;
        lamq_metal_destroy(ctx);
    }
}

extern "C" void m5_target_invalidate_cache(M5TargetEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool { eng->ctx->clear_dynamic_maps(); }
}

extern "C" double m5_target_last_gpu_ms(const M5TargetEngine *eng) {
    return eng ? eng->last_gpu_ms : 0.0;
}

extern "C" uint32_t m5_target_last_io_waits(const M5TargetEngine *eng) {
    return eng ? eng->last_io_waits : 0u;
}

extern "C" int m5_target_commit_deltas(
    M5TargetEngine *eng,
    uint32_t count,
    const M5GdpCacheViews *gdp_caches,
    uint32_t n_blocks
) {
    if (!eng || !eng->delta_buf || !gdp_caches || n_blocks != eng->blocks.size()) return -1;
    if (count == 0u) return 0;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const uint32_t H = eng->linear_heads;
        const uint32_t WD = H * 704u;
        bool any_replayed = false;

        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];
            if (tb.is_dsa || tb.gdp_ordinal < 0 || tb.gdp_ordinal >= 64) continue;
            uint32_t logged_L = eng->saved_delta_L_per_gdp[tb.gdp_ordinal];
            if (logged_L <= count) continue;
            LamqBufRef cw = wrap_view(ctx, gdp_caches[bi].window, true);
            LamqBufRef cs = wrap_view(ctx, gdp_caches[bi].state, true);
            if (!cw.buf || !cs.buf) continue;
            any_replayed = true;
            NSUInteger lbase = (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride;

            M5Dims4 ds{count, H, 0u, 0u};
            [enc setComputePipelineState:eng->ps.p_gdp_replay_deltas];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_old_state atIndex:0];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_flog atIndex:1];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_klog atIndex:2];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_elog atIndex:3];
            [enc setBuffer:cs.buf offset:cs.offset atIndex:4];
            [enc setBytes:&ds length:sizeof(ds) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            M5Dims4 dw{count, WD, 0u, 0u};
            [enc setComputePipelineState:eng->ps.p_gdp_replay_window];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_old_win atIndex:0];
            [enc setBuffer:eng->delta_buf offset:lbase + eng->off_d_wlog atIndex:1];
            [enc setBuffer:cw.buf offset:cw.offset atIndex:2];
            [enc setBytes:&dw length:sizeof(dw) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((WD + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        if (!any_replayed) return 0;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -10;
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
    if (!eng || T_init < 1u || T_init > 8u || !run || run->n_blocks != eng->blocks.size()) return -1;
    @autoreleasepool {
        LamqMetalContext *ctx = eng->ctx;
        LamqBufRef bx = ctx->wrap_fresh(x_bf16);
        LamqBufRef bhout = ctx->wrap_fresh(out_h_bf16);
        if (!bx.buf || !bhout.buf) return -2;

        LamqBufRef b_logits_out{nil, 0, 0};
        if (score_mode == 2) {
            b_logits_out = ctx->wrap_fresh(out_logits_f32);
            if (!b_logits_out.buf) return -2;
        }

        const bool use_arena = (run->arena_ring_ptr != nullptr && run->arena_lib_handle != nullptr);
        LamqBufRef arena_slab{nil, 0, 0};
        if (use_arena) {
            if (!eng->arena_fns.bind(run->arena_lib_handle)) return -4;
            if (eng->cached_arena_slab.buf == nil
                || eng->cached_arena_ptr != run->arena_slab.ptr
                || eng->cached_arena_bytes != run->arena_slab.nbytes) {
                eng->cached_arena_slab = ctx->wrap_fresh(run->arena_slab);
                eng->cached_arena_ptr = run->arena_slab.ptr;
                eng->cached_arena_bytes = run->arena_slab.nbytes;
            }
            arena_slab = eng->cached_arena_slab;
            if (!arena_slab.buf) return -2;
        }

        const bool save_delta = (run->save_delta != 0 && T_init >= 2u);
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
        NSUInteger streams_off  = alloc((size_t)T_init * eng->streams * D * 2u);
        NSUInteger x_mix_off    = alloc((size_t)T_init * D * 2u);
        NSUInteger mix_out_off  = alloc((size_t)T_init * D * 2u);
        NSUInteger qkvg_off     = alloc((size_t)T_init * qkv_stride * 2u);
        NSUInteger db_off       = alloc((size_t)T_init * 4u * H * 2u);
        NSUInteger gdp_z_off    = alloc((size_t)T_init * H * 64u * 2u);
        NSUInteger ffn_x_off    = alloc((size_t)T_init * D * 2u);
        NSUInteger ffn_mid_off  = alloc((size_t)T_init * 12288u * 2u); // dense FFN up to 12288, shared 4096
        NSUInteger sh_out_off   = alloc((size_t)T_init * D * 2u);
        NSUInteger sc_off       = alloc((size_t)T_init * D * 2u);
        NSUInteger sc_next_off  = alloc((size_t)T_init * D * 2u);
        NSUInteger gate_lg_off  = alloc((size_t)T_init * eng->experts * 4u);
        NSUInteger wts_off      = alloc((size_t)max_routes * 4u);
        NSUInteger wts_next_off = alloc((size_t)max_routes * 4u);
        NSUInteger lat_off      = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger z1_off       = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger moe_h_off    = alloc((size_t)max_routes * eng->expert_hidden * 2u);
        NSUInteger z2_off       = alloc((size_t)max_routes * eng->expert_hidden * 2u);
        NSUInteger moe_out_off  = alloc((size_t)max_routes * eng->latent * 2u);
        NSUInteger moe_z_off    = alloc((size_t)T_init * eng->latent * 2u);
        NSUInteger routed_off   = alloc((size_t)T_init * D * 2u);
        // Temp split buffers (only used if gdp_qkv_gate or gdp_decay_beta isn't fused)
        NSUInteger tmp_q_off    = alloc((size_t)T_init * H * 128u * 2u);
        NSUInteger tmp_k_off    = alloc((size_t)T_init * 3u * H * 128u * 2u);
        NSUInteger tmp_v_off    = alloc((size_t)T_init * 3u * H * 64u * 2u);
        NSUInteger tmp_g_off    = alloc((size_t)T_init * H * 64u * 2u);
        NSUInteger tmp_dec_off  = alloc((size_t)T_init * H * 2u);
        NSUInteger tmp_bet_off  = alloc((size_t)T_init * 3u * H * 2u);
        // Argmax partial buffers (64 parts) + Cert5p1 pruned temp buffers
        NSUInteger am_pids_off   = alloc((size_t)T_init * 64u * 4u);
        NSUInteger am_pvals_off  = alloc((size_t)T_init * 64u * 4u);
        NSUInteger c5_f16_off    = alloc((size_t)T_init * D * 2u);
        NSUInteger c5_norm_off   = alloc(256u);
        NSUInteger c5_thresh_off = alloc(256u);

        DsaScratchLayout sl{};
        sl.q_off        = alloc((size_t)T_init * eng->heads * eng->head_dim * 2u);
        sl.kv_off       = alloc((size_t)T_init * 2u * eng->head_dim * 2u);
        sl.ik_raw_off   = alloc((size_t)T_init * eng->index_dim * 2u);
        sl.ik_nrm_off   = alloc((size_t)T_init * eng->index_dim * 2u);
        sl.iq_in_off    = alloc((size_t)T_init * D * 2u);
        sl.iq_off       = alloc((size_t)T_init * eng->index_heads * eng->index_dim * 2u);
        sl.iw_off       = alloc((size_t)T_init * eng->index_heads * 4u);
        sl.mqa_out_off  = alloc((size_t)T_init * eng->heads * eng->head_dim * 2u);
        sl.mqa_part_off = alloc((size_t)T_init * 4u * eng->heads * eng->head_dim * 4u);
        sl.mqa_stat_off = alloc((size_t)T_init * 4u * eng->heads * 2u * 4u);
        sl.rot_off      = alloc((size_t)4u * T_init * std::max(D, 4096u) * 4u);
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
        } else if (score_mode == 1 && eng->lm_head.kind != M5_LIN_NONE) {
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
        bool cur_mrsp = use_arena && (run->has_mrsp != 0) && save_delta && eng->arena_fns.check_absent && (T >= 3u);
        float mrsp_probs[16];
        if (cur_mrsp) memcpy(mrsp_probs, run->mrsp_probs, T * sizeof(float));
        uint32_t mrsp_tail_misses = 0u;

        // Track submitted CBs for total GPU timing & pipelined synchronization
        static const bool do_prof = (getenv("LAMQ_M5_PROFILE") != nullptr && getenv("LAMQ_M5_PROFILE")[0] == '1');
        std::vector<std::pair<id<MTLCommandBuffer>, int>> all_cbs;
        all_cbs.reserve(96);
        id<MTLCommandBuffer> cur_cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cur_cb computeCommandEncoder];

        auto commit_current_cb = [&](int tag = 0) -> id<MTLCommandBuffer> {
            [enc endEncoding];
            [cur_cb commit];
            id<MTLCommandBuffer> committed = cur_cb;
            all_cbs.push_back({committed, tag});
            cur_cb = [ctx->queue commandBuffer];
            enc = [cur_cb computeCommandEncoder];
            return committed;
        };
        double prof_wait_gate_ms = 0.0, prof_resolve_ms = 0.0, prof_join_ms = 0.0, prof_final_wait_ms = 0.0;
        CFAbsoluteTime prof_t0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;

        // Helper: encode GDP mixer for block `tb` on `x_mix_off` -> `mix_out_off`
        auto enc_gdp_mixer = [&](uint32_t bi, const TargetBlock &tb) {
            if (tb.gdp_qkv_gate.kind != M5_LIN_NONE) {
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_qkv_gate, scratch, x_mix_off, scratch, qkvg_off, scratch, sl.rot_off);
            } else {
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_wq, scratch, x_mix_off, scratch, tmp_q_off, scratch, sl.rot_off);
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_wk, scratch, x_mix_off, scratch, tmp_k_off, scratch, sl.rot_off);
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_wv, scratch, x_mix_off, scratch, tmp_v_off, scratch, sl.rot_off);
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_wo_gate, scratch, x_mix_off, scratch, tmp_g_off, scratch, sl.rot_off);
                M5Pack4Params pp{T, H * 128u, 3u * H * 128u, 3u * H * 64u, H * 64u};
                uint32_t n_el = T * qkv_stride;
                [enc setComputePipelineState:eng->ps.p_pack4];
                [enc setBuffer:scratch offset:tmp_q_off atIndex:0];
                [enc setBuffer:scratch offset:tmp_k_off atIndex:1];
                [enc setBuffer:scratch offset:tmp_v_off atIndex:2];
                [enc setBuffer:scratch offset:tmp_g_off atIndex:3];
                [enc setBuffer:scratch offset:qkvg_off atIndex:4];
                [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (tb.gdp_decay_beta.kind != M5_LIN_NONE) {
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_decay_beta, scratch, x_mix_off, scratch, db_off, scratch, sl.rot_off);
            } else {
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_w_decay, scratch, x_mix_off, scratch, tmp_dec_off, scratch, sl.rot_off);
                enc_linear_bf16(enc, eng->ps, T, tb.gdp_w_beta, scratch, x_mix_off, scratch, tmp_bet_off, scratch, sl.rot_off);
                M5Pack2Params pp{T, H, 3u * H};
                uint32_t n_el = T * 4u * H;
                [enc setComputePipelineState:eng->ps.p_pack2];
                [enc setBuffer:scratch offset:tmp_dec_off atIndex:0];
                [enc setBuffer:scratch offset:tmp_bet_off atIndex:1];
                [enc setBuffer:scratch offset:db_off atIndex:2];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            M5GdpParams gp{T, H, save_delta ? 1u : 0u, qkv_stride};
            if (save_delta && tb.gdp_ordinal >= 0 && tb.gdp_ordinal < 64) {
                eng->saved_delta_L_per_gdp[tb.gdp_ordinal] = T;
            }
            id<MTLBuffer> d_buf = save_delta ? eng->delta_buf : gdp_st[bi].buf;
            NSUInteger lbase = save_delta ? (NSUInteger)tb.gdp_ordinal * eng->delta_layer_stride : 0u;
            [enc setComputePipelineState:eng->ps.p_gdp_step];
            [enc setBuffer:scratch offset:qkvg_off atIndex:0];
            [enc setBuffer:scratch offset:db_off atIndex:1];
            [enc setBuffer:tb.gdp_conv.buf offset:tb.gdp_conv.offset atIndex:2];
            [enc setBuffer:tb.gdp_a_log.buf offset:tb.gdp_a_log.offset atIndex:3];
            [enc setBuffer:tb.gdp_dt_bias.buf offset:tb.gdp_dt_bias.offset atIndex:4];
            [enc setBuffer:tb.gdp_o_norm.buf offset:tb.gdp_o_norm.offset atIndex:5];
            [enc setBuffer:gdp_win[bi].buf offset:gdp_win[bi].offset atIndex:6];
            [enc setBuffer:gdp_st[bi].buf offset:gdp_st[bi].offset atIndex:7];
            [enc setBuffer:scratch offset:gdp_z_off atIndex:8];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_wlog : 0u) atIndex:9];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_flog : 0u) atIndex:10];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_klog : 0u) atIndex:11];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_elog : 0u) atIndex:12];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_old_win : 0u) atIndex:13];
            [enc setBuffer:d_buf offset:(save_delta ? lbase + eng->off_d_old_state : 0u) atIndex:14];
            [enc setBytes:&gp length:sizeof(gp) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            enc_linear_bf16(enc, eng->ps, T, tb.gdp_wo, scratch, gdp_z_off, scratch, mix_out_off, scratch, sl.rot_off);
        };

        // Helper: encode shortcut + gate + route_512 for MoE block `mbi` into its MetaSlot + `wts_dst_off`
        auto enc_moe_gate = [&](uint32_t mbi, NSUInteger sc_dst_off, NSUInteger wts_dst_off, bool read_sc) {
            const TargetBlock &mb = eng->blocks[mbi];
            if (read_sc) {
                [enc setComputePipelineState:eng->ps.p_read_norm];
                [enc setBuffer:scratch offset:streams_off atIndex:0];
                [enc setBuffer:mb.sc_reader.buf offset:mb.sc_reader.offset atIndex:1];
                [enc setBuffer:mb.sc_pre_norm.buf offset:mb.sc_pre_norm.offset atIndex:2];
                [enc setBuffer:scratch offset:sc_dst_off atIndex:3];
                [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_linear_f32(enc, eng->ps, T, mb.gate, scratch, sc_dst_off, scratch, gate_lg_off, scratch, sl.rot_off);
            [enc setComputePipelineState:eng->ps.p_route_512];
            [enc setBuffer:scratch offset:gate_lg_off atIndex:0];
            [enc setBuffer:mb.router_biases.buf offset:mb.router_biases.offset atIndex:1];
            [enc setBuffer:eng->meta_buf offset:slot_byte_off(mb.moe_ordinal) + offsetof(MoeMetaSlot, ids) atIndex:2];
            [enc setBuffer:scratch offset:wts_dst_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };

        // Helper: encode lookahead scores for target MoE block `la_bi` into `la_bi`'s MetaSlot.la_scores
        auto enc_la_scores = [&](uint32_t la_bi) {
            const TargetBlock &lb = eng->blocks[la_bi];
            [enc setComputePipelineState:eng->ps.p_read_norm];
            [enc setBuffer:scratch offset:streams_off atIndex:0];
            [enc setBuffer:lb.sc_reader.buf offset:lb.sc_reader.offset atIndex:1];
            [enc setBuffer:lb.sc_pre_norm.buf offset:lb.sc_pre_norm.offset atIndex:2];
            [enc setBuffer:scratch offset:ffn_x_off atIndex:3];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_linear_f32(enc, eng->ps, T, lb.gate, scratch, ffn_x_off, scratch, gate_lg_off, scratch, sl.rot_off);
            [enc setComputePipelineState:eng->ps.p_la_scores_512];
            [enc setBuffer:scratch offset:gate_lg_off atIndex:0];
            [enc setBuffer:lb.router_biases.buf offset:lb.router_biases.offset atIndex:1];
            [enc setBuffer:eng->meta_buf offset:slot_byte_off(lb.moe_ordinal) + offsetof(MoeMetaSlot, la_scores) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        // Initialize 3-stream wide residual: [T, D] -> [T, 3, D]
        {
            [enc setComputePipelineState:eng->ps.p_wide_init];
            [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
            [enc setBuffer:scratch offset:streams_off atIndex:1];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // State for pipelined pre-computed gate + lookahead
        int32_t pending_gate_bi = -1;
        id<MTLCommandBuffer> pending_gate_cb = nil;
        NSUInteger active_sc_off = sc_off;
        NSUInteger active_wts_off = wts_off;
        int32_t pending_la_bi = -1;
        id<MTLCommandBuffer> pending_la_cb = nil;
        uint32_t io_waits = 0u;

        for (uint32_t bi = 0; bi < NB; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];

            if (tb.ffn_kind != 2) {
                // Non-MoE block: M- (GDP + dense FFN) or M* (GDP only) — fuse straight into current CB!
                [enc setComputePipelineState:eng->ps.p_read_norm];
                [enc setBuffer:scratch offset:streams_off atIndex:0];
                [enc setBuffer:tb.attn_reader.buf offset:tb.attn_reader.offset atIndex:1];
                [enc setBuffer:tb.attn_norm.buf offset:tb.attn_norm.offset atIndex:2];
                [enc setBuffer:scratch offset:x_mix_off atIndex:3];
                [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!tb.is_dsa) {
                    enc_gdp_mixer(bi, tb);
                } else {
                    enc_dsa_block(
                        enc, eng->ps, T, run->pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
                        eng->fp8_kv, eng->index_eps, tb.dsa, scratch, x_mix_off,
                        dsa_k[bi], dsa_ks[bi], dsa_v[bi], dsa_vs[bi], dsa_ik[bi], dsa_iks[bi],
                        scratch, sl, sparse_buf, scratch, mix_out_off, false
                    );
                }

                if (tb.ffn_kind == 1) {
                    // Fuse residual_write(attn) + read_norm(dense_ffn)
                    [enc setComputePipelineState:eng->ps.p_fused_wrn];
                    [enc setBuffer:scratch offset:streams_off atIndex:0];
                    [enc setBuffer:scratch offset:mix_out_off atIndex:1];
                    [enc setBuffer:tb.attn_write_w.buf offset:tb.attn_write_w.offset atIndex:2];
                    [enc setBuffer:tb.attn_keep_w.buf offset:tb.attn_keep_w.offset atIndex:3];
                    [enc setBuffer:tb.dense_reader.buf offset:tb.dense_reader.offset atIndex:4];
                    [enc setBuffer:tb.dense_norm.buf offset:tb.dense_norm.offset atIndex:5];
                    [enc setBuffer:scratch offset:ffn_x_off atIndex:6];
                    [enc setBytes:&D length:sizeof(uint32_t) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    enc_linear_bf16(enc, eng->ps, T, tb.dense_w1, scratch, ffn_x_off, scratch, ffn_mid_off, scratch, sl.rot_off);
                    {
                        uint32_t n_el = T * tb.dense_w1.M;
                        [enc setComputePipelineState:eng->ps.p_clamped_relu2];
                        [enc setBuffer:scratch offset:ffn_mid_off atIndex:0];
                        [enc setBuffer:scratch offset:ffn_mid_off atIndex:1];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    enc_linear_bf16(enc, eng->ps, T, tb.dense_w2, scratch, ffn_mid_off, scratch, sh_out_off, scratch, sl.rot_off);

                    // Write dense FFN back into streams
                    [enc setComputePipelineState:eng->ps.p_res_write];
                    [enc setBuffer:scratch offset:streams_off atIndex:0];
                    [enc setBuffer:scratch offset:sh_out_off atIndex:1];
                    [enc setBuffer:tb.dense_write_w.buf offset:tb.dense_write_w.offset atIndex:2];
                    [enc setBuffer:tb.dense_keep_w.buf offset:tb.dense_keep_w.offset atIndex:3];
                    [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    // M* block: write attention update into streams
                    [enc setComputePipelineState:eng->ps.p_res_write];
                    [enc setBuffer:scratch offset:streams_off atIndex:0];
                    [enc setBuffer:scratch offset:mix_out_off atIndex:1];
                    [enc setBuffer:tb.attn_write_w.buf offset:tb.attn_write_w.offset atIndex:2];
                    [enc setBuffer:tb.attn_keep_w.buf offset:tb.attn_keep_w.offset atIndex:3];
                    [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // If next block is a MoE layer (`*E` right after `M*`!), emit its gate + k=+2 LA scores NOW & commit CB
                // so CPU submits M*-preceded DSA lookahead WHILE M* executes on GPU and starts P0 preads on `*E`!
                if (tb.next_moe_block >= 0) {
                    uint32_t nxt = (uint32_t)tb.next_moe_block;
                    const TargetBlock &nb = eng->blocks[nxt];
                    enc_moe_gate(nxt, sc_off, wts_off, true);
                    pending_gate_bi = (int32_t)nxt;
                    active_sc_off = sc_off;
                    active_wts_off = wts_off;

                    int32_t prev_la_bi = pending_la_bi;
                    id<MTLCommandBuffer> prev_la_cb = pending_la_cb;
                    pending_la_bi = -1;
                    pending_la_cb = nil;

                    if (use_la && nb.next_moe_block >= 0) {
                        enc_la_scores((uint32_t)nb.next_moe_block);
                        pending_la_bi = nb.next_moe_block;
                    }
                    // Commit M* + Gate(*E) + LA(next_ME) FIRST so GPU runs M* while CPU submits prev_la!
                    pending_gate_cb = commit_current_cb(0);
                    if (pending_la_bi >= 0) pending_la_cb = pending_gate_cb;

                    if (prev_la_bi >= 0 && prev_la_cb != nil) {
                        [prev_la_cb waitUntilCompleted];
                        bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                        if (use_c_pred && !la_th) {
                            const TargetBlock &lb = eng->blocks[prev_la_bi];
                            eng->arena_fns.submit_oco_la(
                                run->arena_ring_ptr, lb.arena_layer_idx,
                                meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, 1
                            );
                        }
                    }
                } else if (use_la && tb.la_only_block >= 0) {
                    enc_la_scores((uint32_t)tb.la_only_block);
                    pending_la_bi = tb.la_only_block;
                    pending_la_cb = commit_current_cb(0);
                }
                continue;
            }

            // ================================================================
            // MoE Block (`ME` or `*E`): 0-Bubble GPU / NVMe Split-MoE Pipeline!
            // ================================================================
            if (pending_gate_bi != (int32_t)bi) {
                enc_moe_gate(bi, sc_off, wts_off, true);
                active_sc_off = sc_off;
                active_wts_off = wts_off;
                pending_gate_bi = (int32_t)bi;
                pending_gate_cb = commit_current_cb();
            }

            // Stage A (CB_a): Mixer + Shared FFN + down_proj + qrot768 — COMMIT IMMEDIATELY before waiting on gate CB!
            // GPU runs CB_a immediately after pending_gate_cb with 0.000 ms GPU bubble!
            [enc setComputePipelineState:eng->ps.p_read_norm];
            [enc setBuffer:scratch offset:streams_off atIndex:0];
            [enc setBuffer:tb.attn_reader.buf offset:tb.attn_reader.offset atIndex:1];
            [enc setBuffer:tb.attn_norm.buf offset:tb.attn_norm.offset atIndex:2];
            [enc setBuffer:scratch offset:x_mix_off atIndex:3];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!tb.is_dsa) {
                enc_gdp_mixer(bi, tb);
            } else {
                enc_dsa_block(
                    enc, eng->ps, T, run->pos, D, eng->head_dim, eng->index_dim, eng->index_heads, eng->index_topk,
                    eng->fp8_kv, eng->index_eps, tb.dsa, scratch, x_mix_off,
                    dsa_k[bi], dsa_ks[bi], dsa_v[bi], dsa_vs[bi], dsa_ik[bi], dsa_iks[bi],
                    scratch, sl, sparse_buf, scratch, mix_out_off, false
                );
            }

            // Fuse residual_write(attn) + read_norm(shared_ffn)
            [enc setComputePipelineState:eng->ps.p_fused_wrn];
            [enc setBuffer:scratch offset:streams_off atIndex:0];
            [enc setBuffer:scratch offset:mix_out_off atIndex:1];
            [enc setBuffer:tb.attn_write_w.buf offset:tb.attn_write_w.offset atIndex:2];
            [enc setBuffer:tb.attn_keep_w.buf offset:tb.attn_keep_w.offset atIndex:3];
            [enc setBuffer:tb.ffn_reader.buf offset:tb.ffn_reader.offset atIndex:4];
            [enc setBuffer:tb.ffn_norm.buf offset:tb.ffn_norm.offset atIndex:5];
            [enc setBuffer:scratch offset:ffn_x_off atIndex:6];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Shared FFN
            enc_linear_bf16(enc, eng->ps, T, tb.sh_w1, scratch, ffn_x_off, scratch, ffn_mid_off, scratch, sl.rot_off);
            {
                uint32_t n_el = T * eng->expert_hidden;
                [enc setComputePipelineState:eng->ps.p_clamped_relu2];
                [enc setBuffer:scratch offset:ffn_mid_off atIndex:0];
                [enc setBuffer:scratch offset:ffn_mid_off atIndex:1];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_linear_bf16(enc, eng->ps, T, tb.sh_w2, scratch, ffn_mid_off, scratch, sh_out_off, scratch, sl.rot_off);

            // Routed down_proj + qrot768 -> z1
            enc_linear_bf16(enc, eng->ps, T, tb.down_proj, scratch, active_sc_off, scratch, lat_off, scratch, sl.rot_off);
            {
                [enc setComputePipelineState:eng->ps.p_qrot768];
                [enc setBuffer:scratch offset:lat_off atIndex:0];
                [enc setBuffer:eng->signs_768.buf offset:eng->signs_768.offset atIndex:1];
                [enc setBuffer:scratch offset:z1_off atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            // Commit CB_a NOW -> GPU starts Mixer+Shared+down_proj+qrot768 immediately!
            commit_current_cb(1);

            // Wait on pending_gate_cb (already completed or finishing!) to read ids[T*10] on CPU
            if (pending_gate_cb != nil) {
                CFAbsoluteTime tw0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
                [pending_gate_cb waitUntilCompleted];
                if (do_prof) prof_wait_gate_ms += (CFAbsoluteTimeGetCurrent() - tw0) * 1e3;
                if ([pending_gate_cb status] != MTLCommandBufferStatusCompleted) return -10;
            }
            pending_gate_bi = -1;
            pending_gate_cb = nil;

            MoeMetaSlot *ms = &meta_slots[tb.moe_ordinal];
            NSUInteger m_base = slot_byte_off(tb.moe_ordinal);

            // Mid-Flight Routing-Aware Speculative Pruning (MRSP at L5, L7, L9)
            if (cur_mrsp && (tb.layer_idx == 5 || tb.layer_idx == 7 || tb.layer_idx == 9) && T >= 3u) {
                bool prev_seen[512] = {false};
                for (uint32_t j = 0; j < (T - 1u) * eng->top_k; ++j) {
                    uint32_t e = ms->ids[j];
                    if (e < 512u) prev_seen[e] = true;
                }
                int32_t tail_ids[16];
                int32_t n_tail = 0;
                for (uint32_t k = 0; k < eng->top_k; ++k) {
                    uint32_t e = ms->ids[(T - 1u) * eng->top_k + k];
                    if (e < 512u && !prev_seen[e]) tail_ids[n_tail++] = (int32_t)e;
                }
                if (n_tail > 0) {
                    uint8_t abs_mask[16];
                    eng->arena_fns.check_absent(run->arena_ring_ptr, tb.arena_layer_idx, tail_ids, n_tail, abs_mask);
                    for (int32_t j = 0; j < n_tail; ++j) mrsp_tail_misses += abs_mask[j];
                }
                float p_tail = mrsp_probs[T - 1u];
                if ((tb.layer_idx == 5 && mrsp_tail_misses >= 7u && p_tail < 0.65f)
                    || (tb.layer_idx == 9 && mrsp_tail_misses >= 16u && p_tail < std::min(0.85f, run->mrsp_tau * 1.45f))) {
                    T -= 1u;
                    mrsp_tail_misses = 0u;
                    if (T < 3u) cur_mrsp = false;
                }
            }

            // Direct C++ split resolution -> starts P0 NVMe preads IMMEDIATELY while CB_a runs on GPU!
            uint32_t n_routes = T * eng->top_k;
            uint32_t max_m = (T <= 4u) ? 4u : 8u;
            int32_t counts8[8] = {0};
            int n_crit = 0;
            const LamqBufRef &active_slab = use_arena ? arena_slab : tb.res_slab;
            if (use_arena) {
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
                if (n_crit >= 2) eng->ema_miss_rate = std::max(eng->ema_miss_rate, (double)n_crit);
                else eng->ema_miss_rate = 0.96 * eng->ema_miss_rate + 0.04 * (double)n_crit;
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

            // Pass A: Ready experts (overlaps on GPU while CPU waits for P0 NVMe preads!)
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

            // If there are pending P0 NVMe reads, commit Pass A NOW so Pass A overlaps with join_layer!
            if (n_crit > 0 || n_pu > 0u) {
                if (n_ru > 0u) commit_current_cb(2);

                // Overlap C11 lookahead ranking (<8 us) DURING P0 I/O wait if next MoE LA scores exist!
                bool prepared_la = false;
                int32_t la_target_arena_idx = -1;
                bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                if (use_c_pred && !la_th && pending_la_bi >= 0) {
                    const TargetBlock &lb = eng->blocks[pending_la_bi];
                    if (pending_la_cb != nil) [pending_la_cb waitUntilCompleted];
                    eng->arena_fns.prepare_la(
                        run->arena_ring_ptr, lb.arena_layer_idx,
                        meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, lb.is_dsa ? 1 : 0
                    );
                    la_target_arena_idx = lb.arena_layer_idx;
                    prepared_la = true;
                    pending_la_bi = -1;
                    pending_la_cb = nil;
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

                // Pass B: Newly arrived pending experts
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
                }
            } else if (use_c_pred && pending_la_bi >= 0) {
                bool la_th = (eng->la_throttle_floor > 0.0 && eng->ema_miss_rate < eng->la_throttle_floor);
                if (!la_th) {
                    const TargetBlock &lb = eng->blocks[pending_la_bi];
                    if (pending_la_cb != nil) [pending_la_cb waitUntilCompleted];
                    eng->arena_fns.submit_oco_la(
                        run->arena_ring_ptr, lb.arena_layer_idx,
                        meta_slots[lb.moe_ordinal].la_scores, (int32_t)T, lb.is_dsa ? 1 : 0
                    );
                }
                pending_la_bi = -1;
                pending_la_cb = nil;
            }

            // Finish MoE: weighted_sum_rmsnorm_perm -> up_proj -> combine_write (+ next gate!)
            {
                [enc setComputePipelineState:eng->ps.p_wsum_norm_perm];
                [enc setBuffer:scratch offset:moe_out_off atIndex:0];
                [enc setBuffer:eng->meta_buf offset:m_base + offsetof(MoeMetaSlot, inv_perm) atIndex:1];
                [enc setBuffer:scratch offset:active_wts_off atIndex:2];
                [enc setBuffer:tb.routed_norm.buf offset:tb.routed_norm.offset atIndex:3];
                [enc setBuffer:scratch offset:moe_z_off atIndex:4];
                [enc setBytes:&eng->top_k length:sizeof(uint32_t) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_linear_bf16(enc, eng->ps, T, tb.up_proj, scratch, moe_z_off, scratch, routed_off, scratch, sl.rot_off);

            // Ping-pong next shortcut & weights buffers so they don't collide while current CB finishes!
            NSUInteger nxt_sc_off = (active_sc_off == sc_off) ? sc_next_off : sc_off;
            NSUInteger nxt_wts_off = (active_wts_off == wts_off) ? wts_next_off : wts_off;

            if (tb.next_moe_block >= 0) {
                uint32_t nxt = (uint32_t)tb.next_moe_block;
                const TargetBlock &nb = eng->blocks[nxt];
                // Fused combine_write + read_norm(next_moe.shortcut) in ONE kernel!
                [enc setComputePipelineState:eng->ps.p_fused_cwrn];
                [enc setBuffer:scratch offset:streams_off atIndex:0];
                [enc setBuffer:scratch offset:routed_off atIndex:1];
                [enc setBuffer:scratch offset:sh_out_off atIndex:2];
                [enc setBuffer:tb.ffn_write_w.buf offset:tb.ffn_write_w.offset atIndex:3];
                [enc setBuffer:tb.ffn_keep_w.buf offset:tb.ffn_keep_w.offset atIndex:4];
                [enc setBuffer:nb.sc_reader.buf offset:nb.sc_reader.offset atIndex:5];
                [enc setBuffer:nb.sc_pre_norm.buf offset:nb.sc_pre_norm.offset atIndex:6];
                [enc setBuffer:scratch offset:nxt_sc_off atIndex:7];
                [enc setBytes:&D length:sizeof(uint32_t) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_moe_gate(nxt, nxt_sc_off, nxt_wts_off, false);
                pending_gate_bi = (int32_t)nxt;
                active_sc_off = nxt_sc_off;
                active_wts_off = nxt_wts_off;

                // Optional k=+2 lookahead scores for block after `nxt`
                if (use_la && nb.next_moe_block >= 0) {
                    enc_la_scores((uint32_t)nb.next_moe_block);
                    pending_la_bi = nb.next_moe_block;
                }
                pending_gate_cb = commit_current_cb(3);
                if (pending_la_bi >= 0) pending_la_cb = pending_gate_cb;
            } else {
                [enc setComputePipelineState:eng->ps.p_fused_cw];
                [enc setBuffer:scratch offset:streams_off atIndex:0];
                [enc setBuffer:scratch offset:routed_off atIndex:1];
                [enc setBuffer:scratch offset:sh_out_off atIndex:2];
                [enc setBuffer:tb.ffn_write_w.buf offset:tb.ffn_write_w.offset atIndex:3];
                [enc setBuffer:tb.ffn_keep_w.buf offset:tb.ffn_keep_w.offset atIndex:4];
                [enc setBytes:&D length:sizeof(uint32_t) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (use_la && tb.la_only_block >= 0) {
                    enc_la_scores((uint32_t)tb.la_only_block);
                    pending_la_bi = tb.la_only_block;
                    pending_la_cb = commit_current_cb(3);
                }
            }
        }

        // Final readout: wide_residual_readout + final_norm -> out_h_bf16
        {
            [enc setComputePipelineState:eng->ps.p_read_norm];
            [enc setBuffer:scratch offset:streams_off atIndex:0];
            [enc setBuffer:eng->readout_reader.buf offset:eng->readout_reader.offset atIndex:1];
            [enc setBuffer:eng->final_norm.buf offset:eng->final_norm.offset atIndex:2];
            [enc setBuffer:bhout.buf offset:bhout.offset atIndex:3];
            [enc setBytes:&D length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Optional fused full-vocab 262K LM head + 2-pass argmax inside final CB!
        if (score_mode >= 1 && eng->lm_head.kind != M5_LIN_NONE && lg_buf != nil) {
            bool use_pruned = (
                score_mode == 1
                && eng->lm_head.kind == M5_LIN_CERT5P1
                && eng->lm_head.b5.buf != nil
                && eng->lm_head.b6.buf != nil
                && eng->lm_head.aux2 > 0u
                && (eng->lm_head.K & 1023u) == 0u
                && eng->ps.p_cert5p1_pruned_f32[T] != nil
                && eng->ps.p_cert5p1_f16_norm != nil
                && eng->ps.p_cert5p1_seed_thresh != nil
            );
            if (use_pruned) {
                const WrappedLin &lh = eng->lm_head;
                enc_rotate_bf16_to_f32(enc, eng->ps, T, lh.K, 1u, bhout.buf, bhout.offset, lh.b4, scratch, sl.rot_off);
                [enc setComputePipelineState:eng->ps.p_cert5p1_f16_norm];
                [enc setBuffer:scratch offset:sl.rot_off atIndex:0];
                [enc setBuffer:scratch offset:c5_f16_off atIndex:1];
                [enc setBuffer:scratch offset:c5_norm_off atIndex:2];
                [enc setBytes:&lh.K length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                M5Dims4 sd{T, lh.aux2, lh.K, 0u};
                [enc setComputePipelineState:eng->ps.p_cert5p1_seed_thresh];
                [enc setBuffer:scratch offset:sl.rot_off atIndex:0];
                [enc setBuffer:lh.b0.buf offset:lh.b0.offset atIndex:1];
                [enc setBuffer:lh.b1.buf offset:lh.b1.offset atIndex:2];
                [enc setBuffer:lh.b2.buf offset:lh.b2.offset atIndex:3];
                [enc setBuffer:lh.b3.buf offset:lh.b3.offset atIndex:4];
                [enc setBuffer:lh.b6.buf offset:lh.b6.offset atIndex:5];
                [enc setBuffer:scratch offset:c5_thresh_off atIndex:6];
                [enc setBytes:&sd length:sizeof(sd) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Split T > 4 into two zero-spill <=4 chunks (4 + (T-4)) so pruned pass never spills registers!
                for (uint32_t t0 = 0u; t0 < T; t0 += 4u) {
                    uint32_t tc = std::min<uint32_t>(4u, T - t0);
                    uint32_t ptgs = (lh.M + 15u) / 16u;
                    M5Dims4 cd{tc, lh.M, lh.K, 0u};
                    [enc setComputePipelineState:eng->ps.p_cert5p1_pruned_f32[tc]];
                    [enc setBuffer:scratch offset:sl.rot_off + (NSUInteger)t0 * lh.K * 4u atIndex:0];
                    [enc setBuffer:scratch offset:c5_f16_off + (NSUInteger)t0 * lh.K * 2u atIndex:1];
                    [enc setBuffer:lh.b0.buf offset:lh.b0.offset atIndex:2];
                    [enc setBuffer:lh.b1.buf offset:lh.b1.offset atIndex:3];
                    [enc setBuffer:lh.b2.buf offset:lh.b2.offset atIndex:4];
                    [enc setBuffer:lh.b3.buf offset:lh.b3.offset atIndex:5];
                    [enc setBuffer:scratch offset:c5_thresh_off + (NSUInteger)t0 * 4u atIndex:6];
                    [enc setBuffer:lh.b5.buf offset:lh.b5.offset atIndex:7];
                    [enc setBuffer:scratch offset:c5_norm_off + (NSUInteger)t0 * 4u atIndex:8];
                    [enc setBuffer:lg_buf offset:lg_off + (NSUInteger)t0 * lh.M * 4u atIndex:9];
                    [enc setBytes:&cd length:sizeof(cd) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(ptgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                enc_linear_f32(enc, eng->ps, T, eng->lm_head, bhout.buf, bhout.offset, lg_buf, lg_off, scratch, sl.rot_off);
            }
            if (score_mode == 1) {
                M5Dims4 pd{T, eng->vocab_size, 64u, 0u};
                [enc setComputePipelineState:eng->ps.p_argmax_part];
                [enc setBuffer:lg_buf offset:lg_off atIndex:0];
                [enc setBuffer:scratch offset:am_pids_off atIndex:1];
                [enc setBuffer:scratch offset:am_pvals_off atIndex:2];
                [enc setBytes:&pd length:sizeof(pd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:eng->ps.p_argmax_reduce];
                [enc setBuffer:scratch offset:am_pids_off atIndex:0];
                [enc setBuffer:scratch offset:am_pvals_off atIndex:1];
                [enc setBuffer:eng->meta_buf offset:eng->argmax_io_off atIndex:2];
                [enc setBuffer:eng->meta_buf offset:eng->argmax_io_off + 256u atIndex:3];
                [enc setBytes:&pd length:sizeof(pd) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }

        // Commit final CB & wait
        [enc endEncoding];
        [cur_cb commit];
        all_cbs.push_back({cur_cb, 4});
        CFAbsoluteTime tf0 = do_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
        [cur_cb waitUntilCompleted];
        if (do_prof) prof_final_wait_ms = (CFAbsoluteTimeGetCurrent() - tf0) * 1e3;
        if ([cur_cb status] != MTLCommandBufferStatusCompleted) return -10;

        double total_gpu_ms = 0.0;
        double gpu_by_tag[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        int cnt_by_tag[5] = {0, 0, 0, 0, 0};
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
        eng->last_gpu_ms = total_gpu_ms;
        eng->last_io_waits = io_waits;
        if (do_prof) {
            double wall_ms = (CFAbsoluteTimeGetCurrent() - prof_t0) * 1e3;
            fprintf(
                stderr,
                "[M5PROF T=%u io_w=%u cbs=%zu] wall=%.2fms gpu=%.2fms (nonmoe=%.2f[%d] cbA=%.2f[%d] passA=%.2f[%d] passB_fin=%.2f[%d] final=%.2f[%d]) | cpu: wait_gate=%.2f resolve=%.2f join=%.2f final_w=%.2f\n",
                T, io_waits, all_cbs.size(), wall_ms, total_gpu_ms,
                gpu_by_tag[0], cnt_by_tag[0], gpu_by_tag[1], cnt_by_tag[1],
                gpu_by_tag[2], cnt_by_tag[2], gpu_by_tag[3], cnt_by_tag[3],
                gpu_by_tag[4], cnt_by_tag[4],
                prof_wait_gate_ms, prof_resolve_ms, prof_join_ms, prof_final_wait_ms
            );
        }

        if (out_t_actual) *out_t_actual = T;
        if (score_mode == 1 && out_argmax_ids) {
            const uint32_t *am = (const uint32_t *)((const uint8_t *)[eng->meta_buf contents] + eng->argmax_io_off);
            memcpy(out_argmax_ids, am, T * sizeof(uint32_t));
        }
        return 0;
    }
}
