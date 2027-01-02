#pragma once

#include "lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

// For STQ the rate is the number of words per 32 x 16 PAIR1 tile.
enum GlimmerPrefillKind {
    GLIMMER_PREFILL_Q4_G64 = 4,
    GLIMMER_PREFILL_Q5_G64 = 5,
    GLIMMER_PREFILL_Q6_G64 = 6,
    GLIMMER_PREFILL_BF12 = 12,
    GLIMMER_PREFILL_ZP16 = 16,
    GLIMMER_PREFILL_STQ_2 = 32,
    GLIMMER_PREFILL_STQ_2P5 = 40,
    GLIMMER_PREFILL_STQ_3 = 48,
    GLIMMER_PREFILL_STQ_3P5 = 56,
    GLIMMER_PREFILL_STQ_4 = 64,
};

typedef struct {
    uint32_t kind, m, k, n; // k and n include any STQ padding
    uint32_t din, dout, x_is_f16, scales_is_f16;
    uint32_t suh_is_f32, svh_is_f32, file_mask; // bits 0..3: weights, first, second, third
    uint32_t e_base;
} GlimmerPrefillConfig;

typedef struct {
    GlimmerPrefillConfig cfg;
    // Affine scales/biases, ZP16 packed_sb/zp_lut or STQ suh/svh.
    // BF12 uses sm, c4, esc and row_ptr, in that order.
    LamqPtrView weights, first, second, third;
} GlimmerProjection;

typedef struct {
    LamqPtrView view;
    void *metal; // Optional kDLMetal export. The caller retains the capsule.
} GlimmerActivation;

int glimmer_prefill_compile_source(
    LamqMetalContext *ctx, const char *lib_tag, const char *source_utf8, char *err_buf, size_t err_cap);

enum GlimmerAneFfnFlags { GLIMMER_ANE_FFN_PROBE_ONLY = 1u };

typedef struct {
    uint32_t layer_idx, count, m, hidden_size, inter_size, x_is_f16, flags, reserved;
    void *x_mtl_buf;
    uint64_t x_offset;
    void *y_mtl_buf;
    uint64_t y_offset;
    void *sync_event;
    uint64_t wait_value;
    uint64_t *signal_value;
} GlimmerPrefillAneFfnArgs;

// Return zero on success, positive to decline before submission, negative on error.
// Standalone MLP uses UINT32_MAX for layer_idx. Async callbacks set *signal_value.
typedef int (*GlimmerPrefillAneFfnFn)(
    LamqMetalContext *ctx, const GlimmerProjection *proj,
    const GlimmerPrefillAneFfnArgs *args, void *user_data);

// Unregister with a null function before destroying the context or user data.
void glimmer_prefill_set_ane_ffn_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneFfnFn fn, void *user_data);

typedef int (*GlimmerPrefillConcurrentGpuFn)(void *user_data);

typedef struct {
    uint32_t layer_idx, count, m, k, n, x_is_f16, flags, reserved;
    void *x_mtl_buf;
    uint64_t x_offset;
    void *y_mtl_buf;
    uint64_t y_offset;
    void *sync_event;
    uint64_t wait_value;
    uint64_t *signal_value;
    void *yg_mtl_buf;
    uint64_t yg_offset;
    GlimmerPrefillConcurrentGpuFn gpu_concurrent_fn;
    void *gpu_concurrent_ctx;
} GlimmerPrefillAneAttnArgs;

typedef int (*GlimmerPrefillAneAttnFn)(
    LamqMetalContext *ctx, const GlimmerProjection *proj,
    const GlimmerPrefillAneAttnArgs *args, void *user_data);

void glimmer_prefill_set_ane_qg_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneAttnFn fn, void *user_data);
void glimmer_prefill_set_ane_linear_fn(
    LamqMetalContext *ctx, GlimmerPrefillAneAttnFn fn, void *user_data);

// A session retains the weight owners until suspend_residency releases their mappings.
int glimmer_prefill_linear(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session);
int glimmer_prefill_multi_linear(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session, uint32_t count);
int glimmer_prefill_mlp(
    LamqMetalContext *ctx, const GlimmerProjection *proj, GlimmerActivation x,
    const GlimmerActivation *y, uint32_t session, uint32_t count);
void glimmer_prefill_suspend_residency(LamqMetalContext *ctx);
void glimmer_prefill_flush_file_residency(LamqMetalContext *ctx);
void *glimmer_prefill_mlx_command_queue(void);

// Head-major GQA (16:1, D=128). All positions and lengths count tokens.
typedef struct {
    uint32_t q_len, kv_len, n_heads, n_kv;
    uint32_t start_pos, causal, window_size, ring_size;
    uint32_t gated, sparse_block_size, sparse_num_blocks, kv_stride;
    float scale;
    uint32_t q_token_major, staged_len;
} GlimmerFlashConfig;

// Slots: Q, K, Ks, Kb, V, Vs, Vb, staged K/V, gate, global block IDs, output.
// A nonzero ring_size selects dense circular history plus the staged query chunk.
// Gate and gated output use token-major layout. Leave unused slots empty.
int glimmer_prefill_flash_attention(
    LamqMetalContext *ctx, const GlimmerFlashConfig *cfg, const GlimmerActivation buffers[12],
    uint32_t bits, uint32_t is_f16, uint32_t session);

// Immutable session data. Projection order: Q, K, V, gate, O, then the two or three FFN projections.
typedef struct {
    GlimmerProjection proj[8];
    LamqPtrView norm[4], inv_freq;
    uint32_t mlp_count, sliding, norm_f32_mask;
} GlimmerPrefillLayerDesc;

// Rebind each chunk. Slots: K, Ks, Kb, V, Vs, Vb. Dense rings omit the affine parameters.
typedef struct {
    GlimmerActivation kv[6], tap;
} GlimmerPrefillCacheDesc;

typedef struct {
    uint32_t num_layers, m, hidden, n_kv;
    uint32_t start_pos, capacity, window, bits, is_f16;
    uint32_t last_layer_kv_only, last_token_only, global_sparse_k;
    float eps, post_eps, qk_scale;
    GlimmerActivation input, output;
    const GlimmerPrefillLayerDesc *layers;
    const GlimmerPrefillCacheDesc *caches;
} GlimmerPrefillForwardArgs;

// Submit a batch-one chunk. Positive status declines before cache mutation.
int glimmer_prefill_forward(LamqMetalContext *ctx, const GlimmerPrefillForwardArgs *args);

// Apply Glimmer's standard (non-centered) final RMSNorm to [m, hidden] BF16 rows.
int glimmer_prefill_final_rmsnorm(
    LamqMetalContext *ctx, uint32_t m, uint32_t hidden, float eps, uint32_t w_is_f32,
    GlimmerActivation x, LamqPtrView weight, uint32_t weight_file_backed, GlimmerActivation y);

// Maximum row count handled by the direct PAIR1-to-NAX STQ prefill path.
uint32_t glimmer_prefill_direct_rows_limit(void);

#ifdef __cplusplus
}
#endif
