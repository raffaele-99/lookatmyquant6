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
    uint32_t suh_is_f32, svh_is_f32, file_mask; // bits 0..2: weights, first, second
} GlimmerPrefillConfig;

typedef struct {
    GlimmerPrefillConfig cfg;
    // Affine scales/biases, ZP16 packed_sb/zp_lut or STQ suh/svh.
    LamqPtrView weights, first, second;
} GlimmerProjection;

typedef struct {
    LamqPtrView view;
    void *metal; // Optional kDLMetal export. The caller retains the capsule.
} GlimmerActivation;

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

#ifdef __cplusplus
}
#endif
