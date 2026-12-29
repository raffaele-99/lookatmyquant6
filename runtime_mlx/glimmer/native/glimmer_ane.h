#pragma once

#include "glimmer_prefill.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlimmerAneContext GlimmerAneContext;

typedef struct {
    uint32_t available, has_ane, num_anes, num_ane_cores;
    char arch_type[32];
    char unavailable_reason[256];
} GlimmerAneHardwareInfo;

typedef struct {
    uint32_t hidden_size, inter_size, ane_channels, max_rows;
    uint32_t watchdog_ms, fault_mode; // 0: normal, 1: timeout, 2: evaluation failure, 3: non-finite output
    const char *cache_dir;
} GlimmerAneConfig;

typedef struct {
    uint32_t rate, k, n, din, dout, suh_is_f32, svh_is_f32, file_mask;
    LamqPtrView trellis, suh, svh;
} GlimmerAneStqProj;

typedef struct {
    LamqPtrView view;
    void *metal;
} GlimmerAneActivation;

typedef struct {
    uint64_t dispatches_served, fallback_count, watchdog_trips, nonfinite_trips, surface_bytes;
    double last_total_ms, last_unpack_ms, last_gpu_ms, last_ane_ms, last_join_ms, compile_ms, load_ms;
    uint32_t retired, ane_channels, gpu_channels;
    char retire_reason[256];
} GlimmerAneStats;

// Mirror the 88-byte GlimmerPrefillAneFfnArgs even with the original 96-byte projection header.
#ifndef GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY
#define GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY 1u
typedef struct {
    uint32_t layer_idx, count, m, hidden_size, inter_size, x_is_f16, flags, reserved;
    void *x_mtl_buf;
    uint64_t x_offset;
    void *y_mtl_buf;
    uint64_t y_offset;
    void *sync_event;
    uint64_t wait_value;
    uint64_t *signal_value;
} GlimmerAnePrefillArgs;
#endif

int glimmer_ane_probe_hardware(GlimmerAneHardwareInfo *out);
// The caller reserves a separate Metal context for this engine until destroy returns.
GlimmerAneContext *glimmer_ane_create(LamqMetalContext *metal_ctx, const GlimmerAneConfig *cfg,
                                     char *err_buf, size_t err_cap);
void glimmer_ane_destroy(GlimmerAneContext *ane);

// Gate, up, down. Session callers retain the weights until suspend_residency.
int glimmer_ane_mlp_stq(GlimmerAneContext *ane, const GlimmerAneStqProj proj[3],
                        GlimmerAneActivation x, GlimmerAneActivation y,
                        uint32_t m, uint32_t x_is_f16, uint32_t session);
int glimmer_ane_mlp_stq_gpu_only(GlimmerAneContext *ane, const GlimmerAneStqProj proj[3],
                                 GlimmerAneActivation x, GlimmerAneActivation y,
                                 uint32_t m, uint32_t x_is_f16, uint32_t session);
int glimmer_ane_get_stats(const GlimmerAneContext *ane, GlimmerAneStats *out);
// Includes the uniform ring and status page. Keep the existing statistics ABI unchanged.
uint64_t glimmer_ane_scratch_bytes(const GlimmerAneContext *ane);
void glimmer_ane_set_fault_mode(GlimmerAneContext *ane, uint32_t fault_mode, uint32_t watchdog_ms);
void glimmer_ane_reset_breaker(GlimmerAneContext *ane);
void glimmer_ane_suspend_residency(GlimmerAneContext *ane);

// Return zero if handled, positive for GPU fallback, or negative on error.
int glimmer_ane_prefill_hook(LamqMetalContext *ctx, const void *proj_opaque,
                             const GlimmerAnePrefillArgs *args, void *user_data);
void *glimmer_ane_prefill_hook_ptr(void);
void glimmer_ane_set_prefill_proj_stride(GlimmerAneContext *ane, uint32_t stride);

#ifdef __cplusplus
}
#endif
