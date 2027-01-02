#pragma once

#include "qwen4_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4AneContext Q4AneContext;

typedef struct {
    uint32_t available;
    uint32_t has_ane;
    uint32_t num_anes;
    uint32_t num_ane_cores;
    char arch_type[32];
    char unavailable_reason[256];
} Q4AneHardwareInfo;

typedef struct {
    uint32_t watchdog_ms;      /* 0 -> default 2000 ms */
    uint32_t fault_mode;       /* 0: normal, 1: timeout, 2: eval failure, 3: non-finite output */
    const char *cache_dir;     /* optional stable cache directory for compiled ANE MIL program */
} Q4AneConfig;

typedef struct {
    uint64_t dispatches_served;
    uint64_t fallback_count;
    uint64_t watchdog_trips;
    uint64_t nonfinite_trips;
    uint64_t weight_bank_bytes;
    uint64_t io_surface_bytes;
    double compile_ms;
    double load_ms;
    double weight_build_ms;
    double last_total_ms;
    double last_ane_ms;
    double last_gpu_ms;
    uint32_t retired;
    uint32_t n_layers;
    uint32_t n_gdn_layers;
    uint32_t n_qsa_layers;
    char retire_reason[256];
} Q4AneStats;

int q4_ane_probe_hardware(Q4AneHardwareInfo *out);

Q4AneContext *q4_ane_create(
    Q4NativeEngine *eng,
    const Q4AneConfig *cfg,
    char *err_buf,
    size_t err_cap
);

void q4_ane_destroy(Q4AneContext *ane);

int q4_ane_get_stats(const Q4AneContext *ane, Q4AneStats *out);
uint64_t q4_ane_memory_bytes(const Q4AneContext *ane);
void q4_ane_set_fault_mode(Q4AneContext *ane, uint32_t fault_mode, uint32_t watchdog_ms);
void q4_ane_reset_breaker(Q4AneContext *ane);

/* Causal 2-Chunk Half-Layer Stagger prefill (`T = 1024 = 2 x 512` or `T = 512 = 2 x 256`).
 * Packed checkpoints only (`is_split == 0`). Falls back seamlessly to GPU on ANE fault/retire. */
int q4_engine_prefill_chunk_ane_2x(
    Q4NativeEngine *eng,
    Q4AneContext *ane,
    const Q4CacheDesc *cache,
    Q4PrefillArgs *args
);

#ifdef __cplusplus
}
#endif
