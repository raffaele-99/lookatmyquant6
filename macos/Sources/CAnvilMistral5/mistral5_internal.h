#pragma once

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
#include "anvil_arena_ring.h"

// ============================================================================
// Shared Internal Structs & Helpers for `mistral5_metal.mm` & `mistral5_prefill.mm`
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

struct M5AppendParams {
    uint32_t T;
    uint32_t D;
    uint32_t pos;
    uint32_t stride;
    uint32_t col_off;
};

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
        if (!h) {
            handle = nullptr;
            resolve_split = reinterpret_cast<FnArenaResolveSplit>(&arena_resolve_layer_split);
            join_layer = reinterpret_cast<FnArenaJoinLayer>(&arena_join_layer);
            prepare_la = reinterpret_cast<FnArenaPrepareLA>(&arena_prepare_lookahead);
            commit_la = reinterpret_cast<FnArenaCommitLA>(&arena_commit_lookahead);
            submit_oco_la = reinterpret_cast<FnArenaSubmitOcoLA>(&arena_submit_oco_lookahead);
            check_absent = reinterpret_cast<FnArenaCheckAbsent>(&arena_check_absent);
            last_l1_misses = reinterpret_cast<FnArenaLastL1Misses>(&arena_last_l1_misses);
            return true;
        }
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

struct DsaWeights {
    WrappedLin wq, kv, wk, wv, wo;
    LamqBufRef idx_kn_w, idx_kn_b, idx_qn_w, idx_qn_b;
    WrappedLin idx_wk, idx_wq_b;
    LamqBufRef idx_weights_proj;
};

struct M5PsoTable {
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
    id<MTLComputePipelineState> p_mtp_c5_coarse_k1024 = nil;
    id<MTLComputePipelineState> p_hi5_idx_reduce_top2 = nil;
    id<MTLComputePipelineState> p_cert5p1_f16_norm = nil;
    id<MTLComputePipelineState> p_cert5p1_seed_thresh = nil;
    id<MTLComputePipelineState> p_bf12_f32[9]{};
    id<MTLComputePipelineState> p_bf16_sf32[9]{};
    id<MTLComputePipelineState> p_q8_f32[9]{};
    id<MTLComputePipelineState> p_q6_f32[9]{};

    id<MTLComputePipelineState> p_rot12_h128 = nil;
    id<MTLComputePipelineState> p_rot12_h256 = nil;
    id<MTLComputePipelineState> p_rot12_h512 = nil;
    id<MTLComputePipelineState> p_rot12_h128_f16 = nil;
    id<MTLComputePipelineState> p_rot12_h256_f16 = nil;
    id<MTLComputePipelineState> p_rot12_h512_f16 = nil;
    id<MTLComputePipelineState> p_fwht4096_f32 = nil;
    id<MTLComputePipelineState> p_fwht4096_f16 = nil;
    id<MTLComputePipelineState> p_fwht_small_f32 = nil;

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

    id<MTLComputePipelineState> p_gdp_step = nil;
    id<MTLComputePipelineState> p_gdp_tree_step = nil;
    id<MTLComputePipelineState> p_gdp_replay_deltas = nil;
    id<MTLComputePipelineState> p_gdp_replay_window = nil;
    id<MTLComputePipelineState> p_gdp_replay_deltas_path = nil;
    id<MTLComputePipelineState> p_gdp_replay_window_path = nil;
    id<MTLComputePipelineState> p_dsa_compact_u8 = nil;
    id<MTLComputePipelineState> p_dsa_compact_u16 = nil;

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

    id<MTLComputePipelineState> p_argmax_part = nil;
    id<MTLComputePipelineState> p_argmax_reduce = nil;
    id<MTLComputePipelineState> p_top2_prob = nil;
    id<MTLComputePipelineState> p_lookup_gate = nil;

    bool init(LamqMetalContext *ctx, bool is_target);
};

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

struct M5PrefillState;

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

    id<MTLBuffer> sparse_buf = nil;
    size_t sparse_cap = 0;
    id<MTLBuffer> host_io_buf = nil;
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

struct TargetBlock {
    int32_t layer_idx = 0;
    int32_t is_dsa = 0;
    int32_t ffn_kind = 0;
    int32_t arena_layer_idx = -1;
    int32_t next_moe_block = -1;
    int32_t la_only_block = -1;
    int32_t gdp_ordinal = -1;
    int32_t moe_ordinal = -1;

    LamqBufRef attn_reader, attn_norm, attn_write_w, attn_keep_w;

    WrappedLin gdp_qkv_gate, gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate;
    WrappedLin gdp_decay_beta, gdp_w_decay, gdp_w_beta, gdp_wo;
    LamqBufRef gdp_conv, gdp_a_log, gdp_dt_bias, gdp_o_norm;

    DsaWeights dsa;

    LamqBufRef dense_reader, dense_norm, dense_write_w, dense_keep_w;
    WrappedLin dense_w1, dense_w2;

    LamqBufRef sc_reader, sc_pre_norm, router_biases, routed_norm;
    LamqBufRef ffn_reader, ffn_norm, ffn_write_w, ffn_keep_w;
    WrappedLin gate, down_proj, up_proj, sh_w1, sh_w2;

    LamqBufRef res_slab;
    const uint32_t *res_blocks_cpu = nullptr;
    const uint8_t  *res_rates_cpu = nullptr;
};

struct MoeMetaSlot {
    uint32_t ids[16 * 10];
    uint32_t r_blocks[160];
    uint8_t  r_rates[160];
    uint32_t r_cnt[160];
    uint8_t  r_slots[160 * 16];
    uint8_t  r_tok[160];
    uint32_t p_blocks[160];
    uint8_t  p_rates[160];
    uint32_t p_cnt[160];
    uint8_t  p_slots[160 * 16];
    uint8_t  p_tok[160];
    uint32_t inv_perm[160];
    float    la_scores[16 * 512];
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

    id<MTLBuffer> meta_buf = nil;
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

    static constexpr uint32_t kM4RingN = 32u;
    bool use_mtl4_target = false;
    id<NSObject> m4_allocs[kM4RingN]{};
    id<NSObject> m4_cbs[kM4RingN]{};
    id<NSObject> m4_argts[kM4RingN]{};
    uint64_t m4_slot_sig[kM4RingN]{};

    id<MTLBuffer> delta_buf = nil;
    size_t delta_cap = 0;
    size_t delta_layer_stride = 0;
    size_t off_d_old_state = 0, off_d_old_win = 0, off_d_wlog = 0, off_d_flog = 0, off_d_klog = 0, off_d_elog = 0;
    uint32_t saved_delta_L_per_gdp[64]{};

    uint64_t cached_arena_ptr = 0;
    uint64_t cached_arena_bytes = 0;
    LamqBufRef cached_arena_slab{nil, 0, 0};

    double ema_miss_rate = 3.0;
    double la_throttle_floor = 0.25;

    double last_gpu_ms = 0.0;
    uint32_t last_io_waits = 0;

    M5PrefillState *prefill = nullptr;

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

static inline LamqBufRef m5_wrap_view(LamqMetalContext *ctx, const LamqPtrView &v, bool dynamic = false, bool fresh = false) {
    if (!v.ptr || !v.nbytes) return LamqBufRef{nil, 0, 0};
    if (fresh) return ctx->wrap_fresh(v);
    return ctx->wrap(v, dynamic);
}

static inline bool m5_lin_needs_rot(const WrappedLin &w) {
    return w.kind == M5_LIN_LM6 || w.kind == M5_LIN_LM6_RAW || w.kind == M5_LIN_CERT5P1;
}

static inline void m5_enc_rmsnorm(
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

static inline void m5_enc_layernorm(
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

void m5_enc_linear_f32_row1(
    const M5Enc &enc,
    const M5PsoTable &ps,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> rot_buf, NSUInteger rot_off,
    float bf16_scale = 1.0f
);

void m5_target_prefill_destroy(M5TargetEngine *eng);
