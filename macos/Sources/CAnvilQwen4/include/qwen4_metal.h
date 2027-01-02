#pragma once

#include "lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4NativeEngine Q4NativeEngine;

enum Q4LinearKind : int32_t {
    Q4_LIN_NONE = 0,
    Q4_LIN_BF16 = 1,
    Q4_LIN_FP16 = 2,
    Q4_LIN_Q8 = 3,
    Q4_LIN_Q6 = 4,
    Q4_LIN_Q4 = 5,
    Q4_LIN_BF12 = 6,
    Q4_LIN_Q5 = 7,
};

typedef struct {
    int32_t kind;
    uint32_t M;
    uint32_t K;
    uint32_t aux;       /* e_base for BF12 */
    LamqPtrView w0;     /* dense w, or wq, or bf12 sm */
    LamqPtrView w1;     /* scales, or bf12 c4 */
    LamqPtrView w2;     /* biases, or bf12 esc */
    LamqPtrView w3;     /* bf12 row_ptr */
} Q4LinearDesc;

typedef struct {
    LamqPtrView hc_norm;       /* [8192] bf16 */
    Q4LinearDesc dn;           /* [down_m (+4), 8192] */
    Q4LinearDesc up;           /* [8192, down_m] */
    uint32_t down_m;
    uint32_t use_combine;
    int32_t separate_inject;   /* 1 if block_inject is separate from dn */
    LamqPtrView block_inject;  /* [4, 8192] bf16 when separate_inject != 0 */
} Q4HCDesc;

typedef struct {
    LamqPtrView codes;
    LamqPtrView scales;
    LamqPtrView exp_fid;
    LamqPtrView kern_fid;
    LamqPtrView exp_code_off;
    LamqPtrView exp_scale_off;
    LamqPtrView luts[7];       /* lut_ht1, lut_ht2, lut_ht3, lut_rtr1, lut_rtr2, lut_rtr3, scalar_luts */
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t sg_t1;
    uint32_t ntg_t1;
    uint32_t sg_grp;
    uint32_t ntg_grp;
    uint32_t plan_cap;
    uint32_t f456_mask;        /* bit0=rtr2(4), bit1=rtr3(5), bit2=rtr4(6) -> fast indirect f456 path! */
    const char *kname_t1;
    const char *kname_grp;
    const char *kname_plan;
    uint32_t file_backed;
} Q4MoESideDesc;

typedef struct {
    int32_t is_split;
    int32_t has_dyn_pool;
    uint32_t gu_f456_mask;     /* bit0=rtr2(4), bit1=rtr3(5), bit2=rtr4(6) */
    uint32_t dn_f456_mask;
    LamqPtrView gu_luts[7];
    LamqPtrView dn_luts[7];
    uint8_t gu_fid[256];       /* 4, 5, or 6 per global expert */
    uint8_t dn_fid[256];
    int32_t hot_id_map[256];   /* >=0: permanent hot local index (!has_dyn_pool), -1: cold */
    /* Permanent hot slab (when has_dyn_pool == 0) */
    LamqPtrView hot_gu_codes;
    LamqPtrView hot_gu_scales;
    LamqPtrView hot_gu_coff;
    LamqPtrView hot_gu_soff;
    LamqPtrView hot_dn_codes;
    LamqPtrView hot_dn_scales;
    LamqPtrView hot_dn_coff;
    LamqPtrView hot_dn_soff;
    LamqPtrView hot_sign_bits;
    LamqPtrView hot_sign_offs;
    /* Unified dynamic GPU pool (when has_dyn_pool != 0) */
    LamqPtrView pool_words;
    LamqPtrView pool_gu_coff;
    LamqPtrView pool_gu_soff;
    LamqPtrView pool_dn_coff;
    LamqPtrView pool_dn_soff;
    LamqPtrView pool_sign_off;
    uint32_t pool_n_slots;
    uint32_t pool_n_buckets;
    const uint32_t *pool_bucket_starts; /* [pool_n_buckets] */
    const uint64_t *pool_slot_byte_off; /* [pool_n_slots] */
    const int32_t *pool_min_bucket;     /* [256] */
    const int32_t *pool_resident_slot;  /* [256]: -2=hot, -1=cold, >=0=slot */
    const int32_t *pool_slot_experts;   /* [pool_n_slots] */
    const int64_t *pool_slot_ticks;     /* [pool_n_slots] */
    int64_t pool_tick;
    /* Cold blob backing */
    int32_t cold_fd;
    int32_t cold_dir_fd;
    int32_t cold_ubc_fd;
    uint64_t ubc_mask[4];
    const uint8_t *cold_mm_base;
    uint64_t cold_mm_len;
    uint64_t cold_file_off[256];
    uint32_t cold_nbytes[256];
    uint32_t cold_layout[256 * 5]; /* [eid*5 + 0..4]: gc, gs, dc, ds, sign byte offsets */
} Q4SplitLayerDesc;

typedef struct {
    uint32_t layer_idx;
    LamqPtrView pool_words;
    LamqPtrView pool_gu_coff;
    LamqPtrView pool_gu_soff;
    LamqPtrView pool_dn_coff;
    LamqPtrView pool_dn_soff;
    LamqPtrView pool_sign_off;
    uint32_t pool_n_slots;
    uint32_t pool_n_buckets;
    const uint32_t *pool_bucket_starts;
    const uint64_t *pool_slot_byte_off;
    const int32_t *pool_min_bucket;
    const int32_t *pool_resident_slot;
    const int32_t *pool_slot_experts;
    const int64_t *pool_slot_ticks;
    int64_t pool_tick;
    int32_t cold_dir_fd;
    int32_t cold_ubc_fd;
    uint64_t ubc_mask[4];
} Q4SplitPoolSyncDesc;

typedef struct {
    int32_t resident_slot[256];
    int32_t *slot_experts;     /* caller-allocated [n_slots] */
    int64_t *slot_ticks;       /* caller-allocated [n_slots] */
    int64_t tick;
    int64_t hits;
    int64_t misses;
    int64_t evictions;
    int32_t resident_count;
} Q4SplitPoolExportDesc;

typedef struct {
    int64_t hits;
    int64_t misses;
    int64_t evictions;
    int32_t resident_count;
} Q4SplitPoolCounters;

typedef struct {
    int32_t layer_idx;
    int32_t is_full_attn;      /* 0 = GDN, 1 = QSA */
    int32_t has_ple;
    int32_t gdn_gate_sigmoid;  /* 1 = sigmoid, 0 = silu */

    Q4HCDesc attn_hc;
    Q4HCDesc mlp_hc;

    /* PLE (when has_ple != 0) */
    Q4LinearDesc ple_key_proj;
    Q4LinearDesc ple_val_proj;
    LamqPtrView ple_norm_key;
    LamqPtrView ple_norm_query;
    LamqPtrView ple_norm_conv;
    LamqPtrView ple_conv_w;

    /* GDN (when is_full_attn == 0) */
    Q4LinearDesc gdn_qkvz;
    Q4LinearDesc gdn_out_proj;
    LamqPtrView gdn_in_proj_ab; /* [64, 2048] bf16 */
    LamqPtrView gdn_conv_w;     /* [4, 8192] f32 */
    LamqPtrView gdn_A_exp_neg;  /* [32] f32 */
    LamqPtrView gdn_dt_bias;    /* [32] f32 */
    LamqPtrView gdn_norm_w;     /* [128] f32 */

    /* QSA (when is_full_attn == 1) */
    Q4LinearDesc qsa_q_proj;
    Q4LinearDesc qsa_o_proj;
    LamqPtrView qsa_kv_idx_w;   /* [1664, 2048] bf16 */
    Q4LinearDesc qsa_kv_idx_lin;/* optional Q8/Q6/Q4 kv_idx_proj (kind == 0 -> bf16 qsa_kv_idx_w) */
    LamqPtrView qsa_q_norm;     /* [256] bf16 */
    LamqPtrView qsa_k_norm;     /* [256] bf16 */
    LamqPtrView qsa_idx_q_norm; /* [128] bf16 */
    LamqPtrView qsa_idx_k_norm; /* [128] bf16 */

    /* MoE */
    Q4LinearDesc sh_gu;         /* [1024, 2048] */
    Q4LinearDesc sh_dn;         /* [2048, 512] */
    LamqPtrView sh_gate_w;      /* [1, 2048] bf16 */
    LamqPtrView router_w;       /* [256, 2048] f32 or bf16 */
    int32_t router_w_bf16;
    LamqPtrView gu_s_in;        /* [2048] f32 */
    LamqPtrView dn_s_in_all;    /* [256, 512] f32 */
    Q4MoESideDesc gu_side;
    Q4MoESideDesc dn_side;
    Q4SplitLayerDesc split;
} Q4LayerDesc;

typedef struct {
    uint32_t vocab_size;
    uint32_t m0;               /* bucket 0 rows (e.g., 276) */
    uint32_t m1;               /* DenseStage total rows (prefix 16384 when Cert4p1 enabled, else 248044) */
    uint32_t n_mats;           /* DenseStage n_mats (prefix 7 when Cert4p1 enabled, else 11) */
    int32_t b0_is_bf16;        /* 1 = bf16, 0 = fp16 */
    LamqPtrView b0_dense;
    LamqPtrView s_in;          /* [n_mats, 2048] f32 */
    LamqPtrView codes;
    LamqPtrView scales;
    LamqPtrView levels;
    LamqPtrView dims;
    LamqPtrView luts[7];
    LamqPtrView inv_perm;      /* [V] i32 */
    /* Per-T DenseStage kernel names & launch config for T=1..8 (index T-1) */
    const char *stage_kname[8];
    uint32_t stage_sg[8];
    uint32_t stage_ntg[8];
    /* Optional Certified 4+1 tail buckets (`b8..b11`, 231,660 rows, 0 B extra weight RAM!) */
    uint32_t tail_n_mats;      /* 0 = disabled, else e.g. 4 */
    uint32_t tail_m;           /* total tail rows (e.g. 231660) */
    uint32_t tail_mat_rows[8]; /* per-tail-mat row counts */
    LamqPtrView tail_hi4;      /* [tail_m, 256] u32 */
    LamqPtrView tail_lo1;      /* [tail_m, 64] u32 */
    LamqPtrView tail_scales;   /* [tail_m] f16 */
    LamqPtrView tail_r2;       /* [tail_m] f16 */
    LamqPtrView tail_lut32;    /* [32] f16 */
    LamqPtrView tail_s_in;     /* [tail_n_mats, 2048] f32 */
    LamqPtrView tail_mat_ends; /* [tail_n_mats] u32 */
    LamqPtrView top_to_vocab;  /* [m0 + m1] i32 */
    LamqPtrView tail_to_vocab; /* [tail_m] i32 */
    Q4LinearDesc pre_q6;       /* optional Q6_G64 [m0 + m1, 2048] fused prefix (kind == 0 -> b0 + DenseStage) */
} Q4LMHeadDesc;

typedef struct {
    uint32_t n_layers;
    uint32_t indexer_budget;   /* 2048 */
    uint32_t indexer_gs;       /* 4 */
    int32_t has_gpu_embed;
    int32_t has_gpu_rows;
    int32_t is_split;
    LamqPtrView embed_dense;
    LamqPtrView embed_rows;
    Q4HCDesc final_mixer;
    Q4LMHeadDesc lm_head;
    const Q4LayerDesc *layers; /* [n_layers] */
} Q4ModelDesc;

typedef struct {
    uint32_t kv_bits;          /* 0, 4, or 8 */
    uint32_t cap;
    uint32_t raw_ring;
    LamqPtrView cos_table;
    LamqPtrView sin_table;
    /* Indexed by layer_idx [0..n_layers-1]; unused entries are {0, 0}. */
    const LamqPtrView *gdn_conv;
    const LamqPtrView *gdn_rec;
    const LamqPtrView *gdn_rec_alt; /* optional double buffer when record_hist != 0 */
    const LamqPtrView *ple_conv;
    const LamqPtrView *k_cache;
    const LamqPtrView *k_scale;
    const LamqPtrView *k_bias;
    const LamqPtrView *v_cache;
    const LamqPtrView *v_scale;
    const LamqPtrView *v_bias;
    const LamqPtrView *qsa_k_raw;
    const LamqPtrView *qsa_k_cmp;
} Q4CacheDesc;

/* Optional timings from one resident forward. Precise counters can perturb dispatch overlap. */
typedef struct {
    const char *stage;
    uint64_t ticks;
} Q4ForwardStamp;

typedef struct {
    uint64_t frequency;
    uint32_t count, detailed, replay_delta, candidates, overflow;
    uint32_t survivors[16];
    uint32_t routed_layers, units[12];
    Q4ForwardStamp stamps[1024];
} Q4ForwardProfile;

typedef struct {
    uint32_t T;
    uint32_t start_pos;
    uint32_t record_hist;
    uint32_t logits_mode;       /* 0 = none, 1 = last, 2 = all */
    uint32_t use_x_emb;         /* 1 = read x_emb directly, 0 = GPU embed lookup via token_ids */
    uint32_t compute_argmax;    /* 1 = compute greedy argmax inside same CB into argmax_out */
    int32_t token_ids[16];
    const void *x_emb_cpu;      /* optional [T, 2048] bf16 host ptr (zero mx.eval!) */
    const void *ple_emb_cpu;    /* optional [T, 2048] bf16 host ptr (zero mx.eval!) */
    LamqPtrView x_emb;          /* optional device view when x_emb_cpu == NULL */
    LamqPtrView ple_emb;        /* optional device view when ple_emb_cpu == NULL */
    LamqPtrView logits_out;     /* optional [1 or T, V] f32 when logits_mode != 0 */
    LamqPtrView wide_h_out;     /* optional [T, 8192] bf16 */
    LamqPtrView final_h_out;    /* optional [T, 2048] bf16 */
    uint64_t aux_capture_mask;  /* bit li set -> copy attn h_in of layer li into aux_out */
    uint32_t aux_capture_final; /* 1 -> also append final_mixer output to aux_out */
    LamqPtrView aux_out;        /* optional [T, n_aux * 2048] bf16 */
    uint32_t tree_mode;             /* 1 = DFS-preorder SpecTree verify (T <= 16, leaves cache untouched until commit_tree) */
    uint32_t tree_depths_packed[2]; /* 4 bits/node: [0]=nodes 0..7, [1]=nodes 8..15, depth in [0..15] */
    uint32_t tree_anc[8];           /* 16 bits/node: node t at (tree_anc[t >> 1] >> ((t & 1) * 16)) & 0xFFFF */
    int32_t  tree_parents[16];
    uint32_t tree_child_counts[16];
    int32_t  tree_gdn_anc[48];      /* [16, 3] signed ancestor indices for 4-tap GDN conv */
    uint32_t argmax_out[16];    /* output: top-1 token ID per row when compute_argmax != 0 */
    /* 1-CB Fused Cert4p1 Sampling (`sample_mode == 1` for 1 <= top_k <= 64, ZERO 248K scatter & ZERO 2nd CB!) */
    uint32_t sample_mode;       /* 0 = off, 1 = 1-CB fused Cert4p1 top_k<=64 sample (+ optional sparse q in io_topk) */
    uint32_t sample_top_k;      /* 1..64 */
    uint32_t sample_write_q;    /* 1 = populate io_topk_ids[T, 64] & io_topk_probs[T, 64] */
    float    sample_temp;
    float    sample_top_p;
    float    sample_min_p;
    float    sample_u[16];
    uint32_t sample_tok_out[16];
    float    sample_prob_out[16];
    uint32_t sample_q_cnt_out[16];
    /* Split-pack runtime I/O control & stats (ignored when is_split == 0) */
    uint32_t split_io_mode;          /* 0 = mmap memcpy (fallback pread), 1 = pread (+ dual-FD UBC) */
    uint32_t split_cold_misses_out;  /* output: total unique cold experts fetched across all layers */
    uint64_t split_cold_bytes_out;   /* output: total cold expert bytes read across all layers */
    /* Optional async PLE fill callback: runs overlapped with Layer 0 GPU execution before CB1 commits */
    int (*ple_fill_cb)(void *user, void *dst_ple_u16);
    void *ple_fill_user;
    /* Deferred GDN state and update history. */
    uint32_t gdn_write_off;          /* Slot in rb_buf[0..31]. Low four bits count carried rows. */
    uint32_t gdn_n_pending;          /* 0..16 previously accepted slots */
    uint8_t  gdn_pend_slots[16];     /* up to 16 slot indices (0..31) to replay & commit into gdn_rec */
    uint32_t gdn_defer_write;        /* 1 = skip writing post-round state to s_alt (deferred until next round!) */
    Q4ForwardProfile *profile;       /* NULL disables timestamps */
} Q4ForwardArgs;

Q4NativeEngine *q4_engine_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *qwen4_metal_src,
    char *err_buf,
    size_t err_cap
);
void q4_engine_destroy(Q4NativeEngine *eng);
LamqMetalContext *q4_engine_metal_ctx(Q4NativeEngine *eng);
int q4_engine_compile_extra(
    Q4NativeEngine *eng,
    const char *tag,
    const char *metal_src,
    char *err_buf,
    size_t err_cap
);
int q4_engine_save_archive(Q4NativeEngine *eng);
int q4_engine_bind_model(Q4NativeEngine *eng, const Q4ModelDesc *desc);
int q4_engine_sync_split_pool(Q4NativeEngine *eng, const Q4SplitPoolSyncDesc *desc);
int q4_engine_release_split_pools(Q4NativeEngine *eng);
int q4_engine_export_split_pool(Q4NativeEngine *eng, uint32_t layer_idx, Q4SplitPoolExportDesc *out);
int q4_engine_split_pool_counters(Q4NativeEngine *eng, uint32_t layer_idx, Q4SplitPoolCounters *out);
int q4_engine_update_routers(Q4NativeEngine *eng, const LamqPtrView *router_w, const int32_t *router_bf16, uint32_t n_layers);
int q4_engine_set_split_ubc(Q4NativeEngine *eng, uint32_t layer_idx, int32_t dir_fd, int32_t ubc_fd, const uint64_t ubc_mask[4]);
int q4_engine_forward(Q4NativeEngine *eng, const Q4CacheDesc *cache, Q4ForwardArgs *args);
int q4_engine_rollback(Q4NativeEngine *eng, const Q4CacheDesc *cache, uint32_t n_keep, uint32_t start_pos);
int q4_engine_rollback_ex(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    uint32_t n_keep,
    uint32_t gdn_total_keep,
    uint32_t start_pos
);
int q4_engine_flush_gdn(Q4NativeEngine *eng, const Q4CacheDesc *cache, uint32_t n_pending);
int q4_engine_flush_gdn_path(Q4NativeEngine *eng, const Q4CacheDesc *cache, const uint32_t *slots, uint32_t n_pending);
int q4_engine_commit_tree(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    const uint32_t *path_nodes,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t is_linear_prefix
);
void *q4_engine_io_logits_ptr(Q4NativeEngine *eng);
void *q4_engine_io_wide_ptr(Q4NativeEngine *eng);
void *q4_engine_io_final_ptr(Q4NativeEngine *eng);
void *q4_engine_io_aux_ptr(Q4NativeEngine *eng, uint32_t n_slots);
void *q4_engine_io_topk_ids_ptr(Q4NativeEngine *eng);
void *q4_engine_io_topk_probs_ptr(Q4NativeEngine *eng);
void *q4_engine_io_mtp_anchor_qr_ptr(Q4NativeEngine *eng);
typedef struct {
    LamqPtrView norm_emb;      /* [2048] bf16 */
    LamqPtrView norm_hid;      /* [8192] bf16 */
    Q4LinearDesc fc_emb;       /* [2048, 2048] Q8 or BF16 */
    Q4LinearDesc fc_hid;       /* [2048, 2048] Q8 or BF16 */
    Q4LayerDesc layer;         /* 1 full-attention QSA + 256-expert MoE layer */
    Q4HCDesc final_mixer;      /* hyper_connection_mixer */
    uint32_t draft_stage_mats; /* 0 = disabled, else e.g. 9 (or 7 prefix when Cert4p1 enabled) */
    uint32_t draft_stage_rows; /* e.g. 65536 (or 16384 prefix when Cert4p1 enabled) */
    uint32_t draft_tail_mats;  /* 0 = none, else e.g. 2 (b8..b9 = 49,152 rows for 65K draft) */
    uint32_t draft_tail_rows;  /* e.g. 49152 */
    const char *draft_stage_kname[8];
    uint32_t draft_stage_sg[8];
    uint32_t draft_stage_ntg[8];
    Q4LinearDesc kv_idx_lin;   /* optional Q4/Q6/Q8 kv_idx_proj (kind == 0 -> use layer.qsa_kv_idx_w bf16) */
} Q4MTPDesc;

typedef struct {
    uint32_t kv_bits;
    uint32_t cap;
    uint32_t raw_ring;
    uint32_t raw_width;        /* 128 or 256 (custom_rope) */
    LamqPtrView cos_table;
    LamqPtrView sin_table;
    LamqPtrView k_cache;
    LamqPtrView k_scale;
    LamqPtrView k_bias;
    LamqPtrView v_cache;
    LamqPtrView v_scale;
    LamqPtrView v_bias;
    LamqPtrView qsa_k_raw;
    LamqPtrView qsa_k_cmp;
} Q4MTPCacheDesc;

typedef struct {
    uint32_t T;
    uint32_t start_pos;
    int32_t rope_delta;
    uint32_t cache_only;       /* 1 = update_cache only (stops after QSA KV store + update_ik) */
    uint32_t logits_mode;      /* 0 = mixed only (no head), 1 = full 248K logits, 2 = 65K draft logits */
    uint32_t compute_top2;     /* 1 = run lamq_top2_prob_f32 inside same CB into top2_ids/top2_prob */
    uint32_t use_gpu_tok;      /* 1 = look up token_ids[0..T-1] directly from GPU embed_dense */
    uint32_t use_io_h_wide;    /* 1 = read h_wide directly from eng->io_buf + io_wide_off + h_wide_row_off */
    uint32_t h_wide_row_off;   /* starting row offset in io_wide_off (0..7) when use_io_h_wide != 0 */
    int32_t  token_ids[16];     /* token IDs when use_gpu_tok != 0 */
    const void *tok_emb_cpu;   /* optional [T, 2048] bf16 host ptr when use_gpu_tok == 0 */
    LamqPtrView tok_emb;       /* [T, 2048] bf16 device ptr when tok_emb_cpu == NULL */
    LamqPtrView h_wide;        /* [T, 8192] bf16 device ptr when use_io_h_wide == 0 */
    uint32_t top2_ids[16];     /* output: [T, 2] local indices (or full vocab if logits_mode==1) */
    float top2_prob[16];       /* output: [T, 2] softmax probs */
    /* 1-CB Fused Cert4p1 Sampling for MTP (`sample_mode == 1` for 1 <= top_k <= 64, ZERO 2nd CB!) */
    uint32_t sample_mode;      /* 0 = off, 1 = 1-CB fused Cert4p1 top_k<=64 sample + sparse q */
    uint32_t sample_top_k;
    uint32_t sample_write_q;
    float    sample_temp;
    float    sample_top_p;
    float    sample_min_p;
    float    sample_u[16];
    uint32_t sample_tok_out[16];
    float    sample_prob_out[16];
    uint32_t sample_q_cnt_out[16];
    uint32_t chain_steps_out;  /* K/V writes, including an overflowed row */
    /* Batched MTP SpecTree drafting (`tree_mode == 1`, T=1..16 children in ONE CB, tree_total_nodes <= 16, skips update_ik!) */
    uint32_t tree_mode;
    uint32_t tree_base_pos;
    uint32_t tree_total_nodes;
    uint32_t tree_depths_packed[2];
    uint32_t tree_anc[8];
    Q4ForwardProfile *profile;  /* Optional sampled step timestamps */
} Q4MTPArgs;

typedef struct {
    uint32_t target_sync_mode; /* 0 = none, 1 = rollback, 2 = commit_tree */
    uint32_t target_n_keep;
    uint32_t target_start_pos;
    uint32_t target_is_linear_prefix;
    uint32_t target_path[16];

    uint32_t upd_T;            /* 0..15 tokens for concurrent mtp_update_cache */
    uint32_t mtp_start_pos;
    int32_t  mtp_rope_delta;
    uint32_t upd_use_gpu_tok;
    int32_t  upd_token_ids[16];
    const void *upd_tok_emb_cpu;
    uint32_t upd_h_from_io;    /* 1 = gather rows upd_h_rows from io_wide_off */
    uint32_t upd_has_prev_h;   /* 1 = row 0 from upd_prev_h_cpu, rows 1..T-1 from io_wide_off */
    uint32_t upd_h_rows[16];
    const void *upd_prev_h_cpu;
    LamqPtrView upd_h_wide;
    uint32_t defer_gdn;        /* 1 = skip GDN state replay in rollback/commit_tree (replayed in registers on next verify!) */
    uint32_t gdn_write_off;    /* First GDN slot for this round, after any carried prefix */
} Q4MTPSyncArgs;

typedef struct {
    uint32_t enabled;          /* 0 = unconditional chain_len steps, 1 = GPU indirect early-exit gate */
    uint32_t use_cal_samp;     /* 0 = top-1, 1 = calibrated sampling, 2 = resident MTP */
    uint32_t n_eos;            /* 0..8 */
    uint32_t eos_ids[8];       /* EOS token IDs that stop the chain immediately */
    float    ema_step_acc;     /* Dinkelbach _ema_step_acc */
    float    cal;              /* Dinkelbach acceptance_cal (or 1.0) */
    float    tau_step[16];     /* effective Dinkelbach threshold after step s (s = 0..14) */
    float    rho_next[16];     /* OOD decay rho for step s+1 */
} Q4MTPChainGateCfg;

int q4_engine_bind_mtp(Q4NativeEngine *eng, const Q4MTPDesc *desc);
int q4_engine_set_mtp_prompt_tail_cands(
    Q4NativeEngine *eng,
    const uint32_t *cands_xy,
    uint32_t n_cands
);
int q4_engine_mtp_forward(Q4NativeEngine *eng, const Q4MTPCacheDesc *cache, Q4MTPArgs *args);
int q4_engine_mtp_sync(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *args
);
int q4_engine_mtp_sync_and_step(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *step_args
);
int q4_engine_mtp_chain_sample(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *step_args,
    uint32_t chain_len,
    uint32_t save_anchor_after_0,
    uint32_t *n_ok_out
);
int q4_engine_mtp_chain_sample_ex(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *step_args,
    uint32_t chain_len,
    uint32_t save_anchor_after_0,
    const Q4MTPChainGateCfg *gate_cfg,
    uint32_t *n_ok_out
);
void *q4_engine_mtp_mixed_ptr(Q4NativeEngine *eng);
void *q4_engine_mtp_h_ptr(Q4NativeEngine *eng);
void *q4_engine_mtp_logits_ptr(Q4NativeEngine *eng);

typedef struct {
    LamqPtrView input_layernorm;          /* [2048] bf16 */
    LamqPtrView post_attention_layernorm; /* [2048] bf16 */
    LamqPtrView q_norm;                   /* [128] bf16 */
    LamqPtrView k_norm;                   /* [128] bf16 */
    Q4LinearDesc qkv_proj;                /* [2560, 2048] */
    Q4LinearDesc kv_proj;                 /* [512, 2048] */
    Q4LinearDesc o_proj;                  /* [2048, 2048] */
    Q4LinearDesc gate_up_proj;            /* [2*inter, 2048] */
    Q4LinearDesc down_proj;               /* [2048, inter] */
    LamqPtrView att_conv_base;            /* [2, 2, 128, 16] bf16 (when conv_taps == 2) */
    Q4LinearDesc att_conv_proj;           /* [512, 2048] */
    LamqPtrView mlp_conv_base;            /* [2, 2, 128, 16] bf16 */
    Q4LinearDesc mlp_conv_proj;           /* [512, 2048] */
} Q4DF2LayerDesc;

typedef struct {
    uint32_t n_layers;                    /* <= 8 (5 for Qwen4-DFlash2) */
    uint32_t inter_size;                  /* 6144 */
    uint32_t sliding_window;              /* 2048 */
    uint32_t is_causal;                   /* 1 */
    uint32_t conv_taps;                   /* 2 or 0 */
    uint32_t cb_bits;                     /* 4, 8, 16 (GPU) or 0 (mmap unsupported) */
    float rms_norm_eps;                   /* 1e-6 */
    float rope_theta;                     /* 10000000.0 */
    float out_mult;                       /* 1.0 */
    float softcap;                        /* <=0 disables */
    Q4LinearDesc fc;                      /* [2048, n_target_layers*2048] */
    LamqPtrView hidden_norm;              /* [2048] bf16 */
    LamqPtrView norm;                     /* [2048] bf16 */
    LamqPtrView mask_emb;                 /* [2048] bf16 */
    LamqPtrView sel_hidden_proj;          /* [256, 2048] bf16 */
    LamqPtrView pred_w;
    LamqPtrView pred_sc;
    LamqPtrView pred_bi;
    LamqPtrView succ_w;
    LamqPtrView succ_sc;
    LamqPtrView succ_bi;
    uint32_t wide_stage_mats;             /* 0 = full vocab, else e.g. 11 (or 7 prefix when Cert4p1 enabled) */
    uint32_t wide_stage_rows;
    uint32_t wide_tail_mats;              /* 0 = none, else e.g. 3 (b8..b10 = 114,688 rows for 131K draft) */
    uint32_t wide_tail_rows;
    LamqPtrView wide_d_ids;               /* [m0 + wide_stage_rows + wide_tail_rows] i32 */
    const char *wide_stage_kname[8];
    uint32_t wide_stage_sg[8];
    uint32_t wide_stage_ntg[8];
    Q4DF2LayerDesc layers[8];
} Q4DFlash2Desc;

typedef struct {
    uint32_t n_layers;
    uint32_t seen;
    uint32_t cap;
    uint32_t ring_cap;
    int32_t rope_delta;
    LamqPtrView k_ring[8];                /* [2, cap, 128] bf16 */
    LamqPtrView v_ring[8];                /* [2, cap, 128] bf16 */
} Q4DF2CacheDesc;

typedef struct {
    uint32_t blk_len;                     /* 2..8 */
    uint32_t anchor_id;
    uint32_t use_gpu_anchor;              /* 1 = lookup anchor_id directly from GPU embed_dense! */
    const void *anchor_emb_cpu;           /* optional [2048] bf16 host ptr when use_gpu_anchor == 0 */
    LamqPtrView anchor_emb;               /* [2048] bf16 device ptr when anchor_emb_cpu == NULL */
    int32_t cand_ids_out[8 * 16];         /* output: [gamma, 16] vocab IDs */
    float scores_out[8 * 16 * 16];        /* output: [gamma, 16, 16] lattice scores */
} Q4DF2ProposeArgs;

typedef struct {
    uint32_t do_rollback;                 /* 1 = rollback target cache to n_keep concurrently! */
    uint32_t n_keep;                      /* 1..8 accepted tokens to append to DFlash2 KV */
    uint32_t start_pos;                   /* start_pos of those n_keep tokens */
    uint32_t blk_len;                     /* 2..8 */
    uint32_t anchor_id;                   /* next_id to propose from */
    uint32_t use_io_aux;                  /* 1 = read aux directly from eng->io_buf + io_aux_off */
    uint32_t use_gpu_anchor;              /* 1 = lookup anchor_id directly from GPU embed_dense */
    uint32_t gdn_write_off;               /* GDN rollback bank offset (0 or 16) */
    uint32_t defer_gdn;                   /* 1 = skip GDN state replay in rollback (replayed in registers next verify) */
    const void *anchor_emb_cpu;           /* optional [2048] bf16 host ptr */
    LamqPtrView aux_hidden;               /* optional device ptr when use_io_aux == 0 */
    int32_t cand_ids_out[8 * 16];
    float scores_out[8 * 16 * 16];
} Q4DF2SyncProposeArgs;

int q4_engine_bind_dflash2(Q4NativeEngine *eng, const char *df2_metal_src, const Q4DFlash2Desc *desc, char *err_buf, size_t err_cap);
int q4_engine_df2_append_kv(Q4NativeEngine *eng, const Q4DF2CacheDesc *cache, LamqPtrView aux_hidden, uint32_t T, uint32_t start_pos, uint32_t use_io_aux);
int q4_engine_df2_propose(Q4NativeEngine *eng, const Q4DF2CacheDesc *cache, Q4DF2ProposeArgs *args);
int q4_engine_df2_sync_propose(Q4NativeEngine *eng, const Q4CacheDesc *target_cache, const Q4DF2CacheDesc *df2_cache, Q4DF2SyncProposeArgs *args);
void q4_engine_clear_dynamic_maps(Q4NativeEngine *eng);
int q4_engine_register_cache_buffer(Q4NativeEngine *eng, LamqPtrView view, void *buffer);
void q4_engine_suspend_residency(Q4NativeEngine *eng);
int q4_engine_set_prefill_queue(Q4NativeEngine *eng, void *queue);
void q4_engine_unbind_mtp(Q4NativeEngine *eng);
int q4_engine_set_embed_residency(Q4NativeEngine *eng, uint32_t enabled);

/* Exact GPU sampling & Leviathan verification directly on eng->io_buf (zero MLX logits transfer!) */
int q4_engine_sample_io_logits(
    Q4NativeEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
);

int q4_engine_verify_io_logits(
    Q4NativeEngine *eng,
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

double q4_engine_last_gpu_ms(const Q4NativeEngine *eng);
uint64_t q4_engine_scratch_bytes(const Q4NativeEngine *eng);
int q4_engine_test_qsa_score(
    Q4NativeEngine *eng,
    uint32_t T,
    uint32_t start_pos,
    uint32_t tree,
    LamqPtrView query_bf16,
    LamqPtrView groups_bf16,
    LamqPtrView scores_f32,
    LamqPtrView ids_u32
);
int q4_engine_test_topk(
    Q4NativeEngine *eng,
    uint32_t T,
    uint32_t n_groups,
    uint32_t keep,
    LamqPtrView scores_f32,
    LamqPtrView out_ids_u32
);
/* Isolated dispatch costs use one route set and a greedy head.
 * Use Q4ForwardArgs.profile to measure the actual sampled path. */
int q4_engine_profile_stages(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    uint32_t T,
    uint32_t start_pos,
    double *out_ms_16
);

/* Optional hook for Rank 7 (ANE causal prefill) to supply precomputed per-layer
 * attention input projections (GDN: qkvz [T, 12288] + ab [T, 64]; QSA: q_raw [T, 8192] + kv_idx [T, 1664]).
 * Return 0 if projections were supplied into dst_a / dst_b, or >0 to fall back to GPU NAX GEMM. */
typedef struct {
    uint32_t layer_idx;
    uint32_t is_full_attn;          /* 0 = GDN (dst_a=qkvz, dst_b=ab), 1 = QSA (dst_a=q_raw, dst_b=kv_idx) */
    uint32_t T;
    uint32_t start_pos;
    void    *h_in_mtl_buf;          /* id<MTLBuffer> */
    uint64_t h_in_off;              /* [T, 2048] bf16 */
    void    *dst_a_mtl_buf;         /* id<MTLBuffer> */
    uint64_t dst_a_off;             /* GDN: qkvz [T, 12288] bf16; QSA: q_raw [T, 8192] bf16 */
    void    *dst_b_mtl_buf;         /* id<MTLBuffer> */
    uint64_t dst_b_off;             /* GDN: ab [T, 64] bf16; QSA: kv_idx [T, 1664] bf16 */
    void    *sync_event;            /* id<MTLSharedEvent> */
    uint64_t wait_value;
    uint64_t *signal_value_out;
} Q4PrefillAneAttnArgs;

typedef int (*Q4PrefillAneAttnFn)(void *user, const Q4PrefillAneAttnArgs *args);

typedef struct {
    Q4PrefillAneAttnFn fn;
    void *user;
} Q4PrefillAneAttnHook;

typedef struct {
    uint32_t T;                     /* 1..512 (packed) or 1..256 (split) */
    uint32_t start_pos;
    uint32_t use_x_emb;             /* 1 = read x_emb_cpu / x_emb, 0 = GPU embed lookup via token_ids */
    uint32_t compute_last_logits;   /* 1 = project last token h_final[T-1] -> logits_out (or io_logits_off) */
    uint32_t split_io_mode;         /* 0 = mmap memcpy (fallback pread), 1 = pread (+ dual-FD UBC) */
    const int32_t *token_ids;       /* [T] token IDs when use_x_emb == 0 */
    const void *x_emb_cpu;          /* optional [T, 2048] bf16 host ptr when use_x_emb != 0 */
    const void *ple_emb_cpu;        /* optional [T, 2048] bf16 host ptr when n_ple > 0 */
    LamqPtrView x_emb;              /* optional device view when use_x_emb != 0 && x_emb_cpu == NULL */
    LamqPtrView ple_emb;            /* optional device view when n_ple > 0 && ple_emb_cpu == NULL */
    LamqPtrView logits_out;         /* optional [1, V] f32 when compute_last_logits != 0 (ptr==0 -> io_logits_off) */
    LamqPtrView wide_h_out;         /* optional [T, 8192] bf16 (for MTP batched KV append) */
    LamqPtrView final_h_out;        /* optional [T, 2048] bf16 */
    uint64_t aux_capture_mask;      /* bit li set -> copy attn h_in of layer li into aux_out */
    uint32_t aux_capture_final;     /* 1 -> also append final_mixer output to aux_out */
    LamqPtrView aux_out;            /* optional [T, n_aux * 2048] bf16 (for DFlash-2 batched KV append) */
    /* Optional async PLE fill callback: runs overlapped with Layer 0 GPU execution */
    int (*ple_fill_cb)(void *user, void *dst_ple_u16);
    void *ple_fill_user;
    /* Split-pack runtime stats */
    uint32_t split_cold_misses_out;
    uint64_t split_cold_bytes_out;
    /* Optional Rank 7 ANE attention projection hook (NULL for pure GPU prefill) */
    const Q4PrefillAneAttnHook *ane_attn_hook;
} Q4PrefillArgs;

int q4_engine_prefill_chunk(Q4NativeEngine *eng, const Q4CacheDesc *cache, Q4PrefillArgs *args);
void q4_engine_prefill_release_workspace(Q4NativeEngine *eng);
uint64_t q4_engine_prefill_workspace_bytes(const Q4NativeEngine *eng);
int q4_engine_mtp_prefill_kv(
    Q4NativeEngine *eng,
    const Q4MTPCacheDesc *cache,
    uint32_t T,
    uint32_t start_pos,
    int32_t rope_delta,
    uint32_t use_gpu_tok,
    const int32_t *token_ids,
    const void *tok_emb_cpu,
    LamqPtrView h_wide_view
);
int q4_engine_df2_prefill_kv(
    Q4NativeEngine *eng,
    const Q4DF2CacheDesc *cache,
    LamqPtrView aux_hidden,
    uint32_t T,
    uint32_t start_pos
);

#ifdef __cplusplus
}
#endif
