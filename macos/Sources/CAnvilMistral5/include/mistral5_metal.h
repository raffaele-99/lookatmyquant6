#pragma once

#include <stddef.h>
#include <stdint.h>

#include "lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct M5MtpEngine M5MtpEngine;
typedef struct M5TargetEngine M5TargetEngine;

/* Supported linear weight formats (zero-copy wrapped from MLX arrays) */
enum M5LinKind {
    M5_LIN_NONE    = 0,
    M5_LIN_BF16    = 1,
    M5_LIN_Q8      = 2,
    M5_LIN_Q6      = 3,
    M5_LIN_Q4      = 4,
    M5_LIN_BF12    = 5,
    M5_LIN_LM6     = 6,   /* FusedLM6 (single or multi-seed) */
    M5_LIN_CERT5P1 = 7,   /* Cert5p1LM6 (output.weight / DraftHead) */
    M5_LIN_LM6_RAW = 8    /* Raw unpacked lm6 (codes, scales, book16, signs) */
};

typedef struct {
    int32_t  kind;
    uint32_t M;
    uint32_t K;
    uint32_t aux;       /* e_base for BF12, n_seeds for LM6, 0 otherwise */
    uint32_t aux2;      /* k_seed for Cert5p1 pruned, 0 otherwise */
    LamqPtrView w0;     /* codes / w / sm / hi5 */
    LamqPtrView w1;     /* scales / c4 / lo1 */
    LamqPtrView w2;     /* biases / esc / book16 / scales(cert5p1) */
    LamqPtrView w3;     /* row_ptr / signs_all / book16(cert5p1) */
    LamqPtrView w4;     /* tg_part8 (LM6) / signs (cert5p1, lm6_raw) */
    LamqPtrView w5;     /* row_r2 (cert5p1) */
    LamqPtrView w6;     /* seed_ids (cert5p1) */
} M5LinearDesc;

typedef struct {
    uint32_t dim;          /* 3072 */
    uint32_t heads;        /* 16 */
    uint32_t head_dim;     /* 256 */
    uint32_t index_heads;  /* 4 */
    uint32_t index_dim;    /* 128 */
    uint32_t index_topk;   /* 2048 */
    uint32_t experts;      /* 512 */
    uint32_t top_k;        /* 10 */
    uint32_t latent;       /* 768 */
    uint32_t expert_hidden;/* 4096 */
    int32_t  fp8_kv;       /* 1 = FP8 E4M3FN/E8M0 KV cache, 0 = BF16 */
    int32_t  fp8_index;    /* 1 = FP8 indexer */
    float    norm_eps;     /* 1e-5 */
    float    index_eps;    /* 1e-6 */

    /* Norms & entry */
    LamqPtrView mtp_norm_e;
    LamqPtrView mtp_norm_h;
    M5LinearDesc mtp_linear;
    LamqPtrView mtp_norm;

    /* Layer 0 DSA */
    LamqPtrView attn_norm;
    M5LinearDesc wq;
    M5LinearDesc kv;       /* fused [wk; wv] or split */
    M5LinearDesc wk;       /* used when kv.kind == NONE */
    M5LinearDesc wv;
    M5LinearDesc wo;
    LamqPtrView idx_k_norm_w;
    LamqPtrView idx_k_norm_b;
    LamqPtrView idx_q_norm_w;
    LamqPtrView idx_q_norm_b;
    M5LinearDesc idx_wk;
    M5LinearDesc idx_wq_b;
    LamqPtrView idx_weights_proj; /* BF16 [4, 3072] */

    /* Layer 0 Shortcut MoE + Shared FFN */
    LamqPtrView shortcut_pre_norm;
    M5LinearDesc gate;
    LamqPtrView router_biases;    /* FP32 [512] */
    M5LinearDesc down_proj;
    LamqPtrView routed_norm;
    M5LinearDesc up_proj;
    LamqPtrView ffn_norm;
    M5LinearDesc sh_w1;
    M5LinearDesc sh_w2;

    /* Pinned 512-expert rtr2 or mxfp4 bank + Fiber128 LUT + RHT signs */
    int32_t     expert_is_mxfp4;  /* 0 = rtr2 (Fiber128), 1 = mxfp4 (mtp_stock) */
    uint32_t    expert_bank_file_backed;
    LamqPtrView expert_bank;      /* uint32 [512, 395648] (rtr2) or [512, 835584] (mxfp4) */
    LamqPtrView fiber128_rtr2;    /* half [8192, 8] (unused when expert_is_mxfp4=1) */
    LamqPtrView signs_768;        /* float [768] */
    LamqPtrView signs_4096;       /* float [4096] */

    /* Optional HotEmbedCache + DraftHead (shortlist + full Cert5p1LM6 LM head for 1-pass hi5 adaptive vocab) */
    uint32_t hot_embed_rows;
    uint32_t hot_embed_file_backed;
    LamqPtrView hot_embed_table;  /* BF16 [hot_embed_rows, 3072] */
    uint32_t draft_vocab_size;
    M5LinearDesc draft_head;      /* Cert5p1LM6 / LM6_RAW / Q6 / Q8 / BF16 */
    M5LinearDesc full_lm_head;    /* Full 262K Cert5p1LM6 (0 extra weight RAM) */
} M5MtpDesc;

typedef struct {
    LamqPtrView k;
    LamqPtrView k_scale;
    LamqPtrView v;
    LamqPtrView v_scale;
    LamqPtrView ik;
    LamqPtrView ik_scale;
    uint32_t    cap;
} M5DsaCacheViews;

/* Target block descriptor (40 blocks: M-, M*, *E, ME) */
typedef struct {
    int32_t layer_idx;
    int32_t is_dsa;       /* 0 = GDP 'M', 1 = DSA '*' */
    int32_t ffn_kind;     /* 0 = none ('*'), 1 = dense ('-'), 2 = MoE ('E') */
    int32_t arena_layer_idx; /* dense 0..27 index into FastArenaRing, or -1 */
    int32_t next_moe_block;  /* block index of next MoE block if directly next, or -1 */
    int32_t la_only_block;   /* block index of upcoming *E MoE layer for M* block, or -1 */

    /* Attention connection */
    LamqPtrView attn_reader;      /* BF16 [3] */
    LamqPtrView attn_norm;        /* BF16 [3072] */
    LamqPtrView attn_write_w;     /* FP32 [3] */
    LamqPtrView attn_keep_w;      /* FP32 [3] */

    /* GDP weights (when is_dsa == 0) */
    M5LinearDesc gdp_qkv_gate;    /* fused [q,k,v,gate] or split below */
    M5LinearDesc gdp_wq;
    M5LinearDesc gdp_wk;
    M5LinearDesc gdp_wv;
    M5LinearDesc gdp_wo_gate;
    M5LinearDesc gdp_decay_beta;  /* fused [decay,beta] or split */
    M5LinearDesc gdp_w_decay;
    M5LinearDesc gdp_w_beta;
    M5LinearDesc gdp_wo;
    LamqPtrView gdp_conv;         /* BF16 [H*704, 4] */
    LamqPtrView gdp_a_log;        /* BF16 [H] */
    LamqPtrView gdp_dt_bias;      /* BF16 [H] */
    LamqPtrView gdp_o_norm;       /* BF16 [H*64] */

    /* DSA weights (when is_dsa == 1) */
    M5LinearDesc dsa_wq;
    M5LinearDesc dsa_kv;
    M5LinearDesc dsa_wk;
    M5LinearDesc dsa_wv;
    M5LinearDesc dsa_wo;
    LamqPtrView idx_k_norm_w;
    LamqPtrView idx_k_norm_b;
    LamqPtrView idx_q_norm_w;
    LamqPtrView idx_q_norm_b;
    M5LinearDesc idx_wk;
    M5LinearDesc idx_wq_b;
    LamqPtrView idx_weights_proj;

    /* Dense FFN (when ffn_kind == 1, layers.{i+1}.ffn) */
    LamqPtrView dense_reader;
    LamqPtrView dense_norm;
    LamqPtrView dense_write_w;
    LamqPtrView dense_keep_w;
    M5LinearDesc dense_w1;
    M5LinearDesc dense_w2;

    /* MoE + Shared FFN (when ffn_kind == 2, layers.{i}.*) */
    LamqPtrView sc_reader;
    LamqPtrView sc_pre_norm;
    M5LinearDesc gate;
    LamqPtrView router_biases;
    M5LinearDesc down_proj;
    LamqPtrView routed_norm;
    M5LinearDesc up_proj;
    LamqPtrView ffn_reader;
    LamqPtrView ffn_norm;
    LamqPtrView ffn_write_w;
    LamqPtrView ffn_keep_w;
    M5LinearDesc sh_w1;
    M5LinearDesc sh_w2;

    /* Resident mixed-rate bank for this block, including mappings alongside arena blocks. */
    uint32_t    res_slab_file_backed;
    LamqPtrView res_slab;         /* uint32 [...] */
    LamqPtrView res_blocks;       /* uint32 [experts] (host-readable) */
    LamqPtrView res_rates;        /* uint8 [experts] (host-readable) */
} M5TargetBlockDesc;

typedef struct {
    uint32_t dim;           /* 3072 */
    uint32_t streams;       /* 3 */
    uint32_t heads;         /* 16 */
    uint32_t head_dim;      /* 256 */
    uint32_t linear_heads;  /* 24 */
    uint32_t index_heads;   /* 4 */
    uint32_t index_dim;     /* 128 */
    uint32_t index_topk;    /* 2048 */
    uint32_t experts;       /* 512 */
    uint32_t top_k;         /* 10 */
    uint32_t latent;        /* 768 */
    uint32_t expert_hidden; /* 4096 */
    uint32_t vocab_size;    /* 262144 */
    int32_t  fp8_kv;
    int32_t  fp8_index;
    float    norm_eps;
    float    index_eps;

    uint32_t n_blocks;      /* 40 */
    const M5TargetBlockDesc *blocks;

    /* Final readout */
    LamqPtrView readout_reader;   /* BF16 [3] */
    LamqPtrView final_norm;       /* BF16 [3072] */

    /* Mixed-rate MoE shared tables */
    LamqPtrView mixed_books;      /* half [7, 4096] */
    LamqPtrView mixed_shifts;     /* uint8 [7, 8] */
    LamqPtrView fiber128_shared;  /* half [8192, 8] */
    LamqPtrView fiber128_r1;      /* half [8192, 8] */
    LamqPtrView signs_768;        /* float [768] */
    LamqPtrView signs_4096;       /* float [4096] */

    /* Full LM head (optional fused scoring in final CB!) */
    M5LinearDesc lm_head;

    /* Optional HotEmbedCache for zero-MLX-eval GPU embedding gather */
    uint32_t    hot_embed_rows;
    uint32_t    hot_embed_file_backed;
    LamqPtrView hot_embed_table;  /* BF16 [hot_embed_rows, dim] */
} M5TargetDesc;

typedef struct {
    LamqPtrView window;    /* BF16 [3, H*704] */
    LamqPtrView state;     /* FP32 [H, 128, 64] */
} M5GdpCacheViews;

typedef struct {
    /* Indexed parallel to target blocks (entries unused when block type doesn't match) */
    const M5GdpCacheViews *gdp_caches;  /* length n_blocks */
    const M5DsaCacheViews *dsa_caches;  /* length n_blocks */
    uint32_t n_blocks;
    uint32_t pos;
    int32_t  save_delta;
    /* Arena ring slab + C11 FastArenaRing* handle (NULL -> resident bank mode) */
    LamqPtrView arena_slab;
    void *arena_ring_ptr;
    void *arena_lib_handle;  /* dlopen handle from ctypes FastArenaRing._lib._handle */
    int32_t use_lookahead;
    int32_t use_c_pred;
    int32_t has_mrsp;
    float   mrsp_tau;
    float   mrsp_probs[16];
    int32_t cert_allow_prune;  /* 1 = allow Cert5p1 pruning (greedy or min_p>0 with top_p==1) */
    float   cert_log_margin;   /* <= 0.0f: temp*log(min_p) for min_p pruning, 0.0f for greedy */
    int32_t extra_seeds[8];    /* per-token extra seed token IDs (<0 = none; guesses[t] during verify) */
    /* Optional DFS speculative tree verification (T <= 8, max_stack <= 2) */
    int32_t  is_tree;
    int8_t   tree_parents[8];
    uint8_t  tree_child_counts[8];
    uint16_t tree_mask[8];
    /* Optional direct GPU HotEmbed gather (zero MLX _embed_ids eval!) */
    int32_t  use_hot_embed;
    uint32_t token_ids[8];
} M5TargetRunState;

/* =========================================================================
 * C-ABI Entry Points
 * ========================================================================= */

/* --- Phase 5A: Pinned 1-layer MTP Drafter --- */
M5MtpEngine *m5_mtp_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5MtpDesc *desc,
    char *err_buf,
    size_t err_cap
);
M5MtpEngine *m5_mtp_create_shared(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5MtpDesc *desc,
    M5TargetEngine *shared_target,
    char *err_buf,
    size_t err_cap
);
void m5_mtp_destroy(M5MtpEngine *eng);
void m5_mtp_invalidate_cache(M5MtpEngine *eng);
void m5_mtp_suspend_residency(M5MtpEngine *eng);
void m5_mtp_release_file_residency(M5MtpEngine *eng);

/* 1-CB full MTP step (T=1..8):
 *   - If `use_hot_embed != 0` and `T == 1`, gathers `emb` from `hot_embed_table[token_id]`.
 *   - Otherwise reads `emb_bf16` `[T, dim]`.
 *   - Writes `h_out_bf16` `[T, dim]`.
 *   - If `score_mode == 1` (greedy top2): runs DraftHead + top2_prob -> fills `out_top2_ids[2]`, `out_top2_probs[2]`.
 *   - If `score_mode == 2` (full draft logits): runs DraftHead -> fills `out_logits_f32` `[T, draft_vocab_size]`.
 *   - If `n_lookup_cands > 0` (<=8) and `score_mode >= 1`: also computes exact softmax `[prob, rank]` in `out_lookup_stats[2*n]`.
 */
int m5_mtp_step(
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
);

/* 1-CB KV-only MTP catchup (T=1..8): skips attention + MoE + DraftHead completely! */
int m5_mtp_kv_only_step(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
);

/* Set prompt-adaptive active row indices (sorted uint32) for 1-pass hi5 DraftHead over full_lm_head.
 * Pass `count == 0` or `rows == NULL` to clear and revert to contiguous `draft_head`. */
int m5_mtp_set_active_rows(
    M5MtpEngine *eng,
    const uint32_t *rows,
    uint32_t count
);

/* 1-CB fused KV-only prefix (rows 0..T-2) + full draft step (row T-1) for T in [1..8]!
 *   - Updates MTP KV/indexer cache for all T positions [pos .. pos+T-1].
 *   - Runs DSA attention, MoE, Shared FFN, mtp_norm, and DraftHead ONLY on row T-1.
 *   - Writes 1 row `[1, dim]` to `h_out_bf16` (if non-null) and scores row T-1. */
int m5_mtp_step_fused_kv(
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
);

double m5_mtp_last_gpu_ms(const M5MtpEngine *eng);
int32_t m5_mtp_last_c5_sampled_ok(const M5MtpEngine *eng);
uint32_t m5_mtp_last_c5_cnt(const M5MtpEngine *eng);

/* Exact GPU sampling on M5MtpEngine private logits_scratch (after m5_mtp_step with score_mode==3) */
int m5_mtp_sample_scratch(
    M5MtpEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
);

/* --- Phase 5B: 40-Block Streaming Target Engine --- */
M5TargetEngine *m5_target_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *m5_metal_src,
    const M5TargetDesc *desc,
    char *err_buf,
    size_t err_cap
);
void m5_target_destroy(M5TargetEngine *eng);
LamqMetalContext *m5_target_metal_ctx(M5TargetEngine *eng);
void m5_target_invalidate_cache(M5TargetEngine *eng);
void m5_target_suspend_residency(M5TargetEngine *eng);
void m5_target_release_file_residency(M5TargetEngine *eng);
void m5_target_sync(M5TargetEngine *eng);

/* Execute all 40 target blocks in pure Objective-C++ / Metal 4 with direct C11 FastArenaRing I/O overlap.
 *   - Writes final readout hidden states `[t_actual, dim]` BF16 into `out_h_bf16`.
 *   - Sets `*out_t_actual` (may be `< T` if MRSP pruned cold-bomb tail tokens at L5/L9).
 *   - If `score_mode == 1` (greedy argmax): also scores full `lm_head` + 2-pass argmax -> `out_argmax_ids[t_actual]`.
 *   - If `score_mode == 2` (full logits): scores full `lm_head` -> `out_logits_f32` `[t_actual, vocab_size]`.
 *   - When `run->save_delta != 0`, retains O(1) rank-3 GDP deltas inside engine for `m5_target_commit_deltas()`.
 */
int m5_target_step(
    M5TargetEngine *eng,
    uint32_t T,
    LamqPtrView x_bf16,
    const M5TargetRunState *run,
    LamqPtrView out_h_bf16,
    uint32_t *out_t_actual,
    int32_t  score_mode,
    LamqPtrView out_logits_f32,
    uint32_t *out_argmax_ids
);

/* 1-CB O(1) rollback/commit of all 32 GDP layers to accepted `count` tokens (`1 <= count < saved_L`).
 * When `wait_complete == 0`, submits asynchronously on Target's queue (overlaps behind MTP drafting).
 */
int m5_target_commit_deltas(
    M5TargetEngine *eng,
    uint32_t count,
    const M5GdpCacheViews *gdp_caches,
    uint32_t n_blocks,
    int32_t  wait_complete
);

/* 1-CB O(1) commit of accepted tree path `path_nodes[0..count-1]` across all 32 GDP layers + 8 DSA tails.
 * When `wait_complete == 0`, submits asynchronously on Target's queue (overlaps behind MTP drafting).
 */
int m5_target_commit_tree_path(
    M5TargetEngine *eng,
    uint32_t start_pos,
    uint32_t count,
    const uint32_t *path_nodes,
    const M5GdpCacheViews *gdp_caches,
    const M5DsaCacheViews *dsa_caches,
    uint32_t n_blocks,
    int32_t  wait_complete
);

/* Per-stage GPU timing telemetry (sum of CB GPU execution times in last target step). */
double m5_target_last_gpu_ms(const M5TargetEngine *eng);
uint32_t m5_target_last_io_waits(const M5TargetEngine *eng);
/* Pointer to active ping-pong h_out BF16 [T, dim] slot in StorageModeShared meta_buf (zero MLX copy!) */
uint64_t m5_target_hout_ptr(const M5TargetEngine *eng);

/* Exact GPU sampling & Leviathan verification directly on M5TargetEngine private logits_scratch
 * (after m5_target_step with score_mode==3; ZERO 262K logits host copy!) */
int m5_target_sample_scratch(
    M5TargetEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob
);

int m5_target_verify_scratch(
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
);

/* --- Rank 1B: Native Metal 4 NAX Batched GPU Prefill (T = 1..4096) --- */

/* Compile the batched prefill Metal 4 shader library on an existing Target engine (idempotent). */
int m5_target_compile_prefill(
    M5TargetEngine *eng,
    const char *prefill_metal_src,
    char *err_buf,
    size_t err_cap
);

/* Batched Metal 4 NAX prefill for `T` tokens (`1 <= T <= 4096`) starting at `run->pos`.
 *   - Uses `run->use_hot_embed != 0` with `token_ids[T]`, OR `x_bf16` `[T, dim]`.
 *   - Sub-tiles dense, GDP, DSA, and shared-FFN phases in `<= 512`-token slices for bounded workspace
 *     while running MoE across the entire `T` in one sorted double-buffered pass over expert files.
 *   - Updates all GDP caches (`window`, `state`) and DSA caches (`k`, `v`, `ik`) in-place.
 *   - Retains `[T, dim]` BF16 final hidden states in transient shared memory (`m5_target_prefill_hout_ptr`),
 *     and optionally copies them to `out_h_bf16` if `out_h_bf16.ptr != 0`.
 *   - If `score_last != 0` and `out_last_logits_f32.ptr != 0`, scores `lm_head` on row `T - 1`
 *     into `out_last_logits_f32` `[vocab_size]` FP32.
 */
int m5_target_prefill_chunk(
    M5TargetEngine *eng,
    uint32_t T,
    const uint32_t *token_ids,
    LamqPtrView x_bf16,
    const M5TargetRunState *run,
    LamqPtrView out_h_bf16,
    int32_t score_last,
    LamqPtrView out_last_logits_f32
);

/* Shared pointer to the last `m5_target_prefill_chunk` `[T, dim]` BF16 readout (zero copy into MTP). */
uint64_t m5_target_prefill_hout_ptr(const M5TargetEngine *eng);

/* Peak transient workspace bytes allocated by batched prefill. */
uint64_t m5_target_prefill_peak_bytes(const M5TargetEngine *eng);

/* Release all transient prefill Metal buffers immediately after prefill finishes. */
void m5_target_prefill_release(M5TargetEngine *eng);

/* Batched Metal 4 NAX KV-only prefill for the 1-layer MTP drafter (`1 <= T <= 4096`). */
int m5_mtp_kv_prefill(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
);

#ifdef __cplusplus
}

// Mistral can release the file request independently of the shared MLX sets.
void m5_set_file_residency(LamqMetalContext *ctx, bool resident);
#endif
