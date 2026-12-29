#pragma once

#include "lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The caller owns the context, all input views and any target buffers.
 * One invocation runs synchronously in a single command buffer. */
typedef struct GlimmerDF2Engine GlimmerDF2Engine;

typedef struct {
    LamqPtrView data;
    uint64_t is_file_backed;
} GlimmerDF2Tensor;

typedef struct {
    /* 4/6/8 affine, 16 BF16, 17 ZP16, 32..64 PAIR1 N, 104/105 Cert4p1/5p1. */
    /* Q4/ZP16 flags: bit 0 = FP16 metadata, bit 2 = 32-row NAX tiles.
     * A tiled head contains the selected rows in shortlist order. */
    uint32_t kind, M, K, flags;
    /* Affine: codes, scales, biases. ZP16: codes, packed_sb, LUT.
     * STQ: trellis, suh, svh. Cert: high, low, scales, biases, book, signs. */
    GlimmerDF2Tensor w[6];
} GlimmerDF2Linear;

typedef struct {
    GlimmerDF2Tensor input_ln, post_ln, q_norm, k_norm, att_base, mlp_base;
    GlimmerDF2Linear qkv, kv, q, k, v, o, gate_up, gate, up, down, att_conv, mlp_conv;
} GlimmerDF2Layer;

typedef struct {
    uint32_t H, Q, KV, D, I, layers, window, causal;
    uint32_t conv_group, rank, top_k, vocab, shortlist, max_block;
    float eps, theta, out_mult, softcap;
    GlimmerDF2Tensor hidden_norm, norm, mask, ids;
    GlimmerDF2Linear fc, selector, pred, succ, head;
    const GlimmerDF2Layer *layer;
} GlimmerDF2Model;

typedef int (*GlimmerDF2Rollback)(void *engine, void *pass, const void *cache,
                                  uint32_t n_keep, uint32_t start_pos);

typedef struct {
    /* seen is the absolute position before any append. */
    uint32_t seen, cap, ring_cap, rope_delta;
    uint32_t block, anchor_id, n_keep, target_start_pos;
    const LamqPtrView *k, *v;
    LamqPtrView aux_hidden, anchor_emb, hidden_out;
    void *tap_mtl_buf;
    uint64_t tap_offset;
    void *embed_mtl_buf;
    uint64_t embed_offset;
    GlimmerDF2Rollback encode_rollback_fn;
    void *target_eng;
    const void *target_cache_desc;
    int32_t *cand_ids_out;
    float *scores_out;
    uint32_t tap_rows[16]; /* Non-prefix DFS path, or all zero for contiguous taps. */
} GlimmerDF2Args;

GlimmerDF2Engine *glimmer_df2_create(LamqMetalContext *ctx, const GlimmerDF2Model *model,
                                     char *error, size_t error_size);
void glimmer_df2_destroy(GlimmerDF2Engine *engine, int context_alive);
int glimmer_df2_append_kv(GlimmerDF2Engine *engine, const GlimmerDF2Args *args);
int glimmer_df2_forward_block(GlimmerDF2Engine *engine, const GlimmerDF2Args *args);
int glimmer_df2_propose(GlimmerDF2Engine *engine, const GlimmerDF2Args *args);
int glimmer_df2_sync_propose(GlimmerDF2Engine *engine, const GlimmerDF2Args *args);
double glimmer_df2_last_gpu_ms(const GlimmerDF2Engine *engine);

#ifdef __cplusplus
}
#endif
