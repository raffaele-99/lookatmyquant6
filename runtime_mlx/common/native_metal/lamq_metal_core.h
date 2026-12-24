#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LamqMetalContext LamqMetalContext;

typedef struct {
    uint64_t ptr;
    uint64_t nbytes;
} LamqPtrView;

LamqMetalContext *lamq_metal_create(const char *archive_path);
void lamq_metal_destroy(LamqMetalContext *ctx);

int lamq_metal_compile_source(
    LamqMetalContext *ctx,
    const char *lib_tag,
    const char *source_utf8,
    char *err_buf,
    size_t err_cap
);

int lamq_metal_has_kernel(LamqMetalContext *ctx, const char *fn_name);
int lamq_metal_save_archive(LamqMetalContext *ctx);
double lamq_metal_last_gpu_ms(const LamqMetalContext *ctx);
uint64_t lamq_metal_scratch_bytes(const LamqMetalContext *ctx);

/* Smoke / unit-test C-ABI entry points for common primitives (single CB) */
int lamq_metal_test_qlinear(
    LamqMetalContext *ctx,
    int bits,           /* 4, 6, 8, or 16 (bf16 dense) */
    uint32_t T,
    uint32_t M,
    uint32_t K,
    LamqPtrView x_bf16,
    LamqPtrView w_codes,
    LamqPtrView w_scales,
    LamqPtrView w_biases,
    LamqPtrView y_bf16
);

int lamq_metal_test_lm_bucket(
    LamqMetalContext *ctx,
    int fmt_id,         /* 9=lm5, 10=lm6, 11=lm8, 0=fp16 */
    uint32_t T,
    uint32_t M,
    uint32_t K,
    LamqPtrView x_f16,
    LamqPtrView codes,
    LamqPtrView scales,
    LamqPtrView lut,
    LamqPtrView y_f32
);

int lamq_metal_test_bf12(
    LamqMetalContext *ctx,
    uint32_t T,
    uint32_t M,
    uint32_t K,
    uint32_t e_base,
    LamqPtrView x_bf16,
    LamqPtrView sm,
    LamqPtrView c4,
    LamqPtrView esc,
    LamqPtrView row_ptr,
    LamqPtrView y_bf16
);

int lamq_metal_test_rht2048(
    LamqMetalContext *ctx,
    uint32_t n_rows,
    LamqPtrView x_bf16,
    LamqPtrView signs_f32,
    LamqPtrView y_f16
);

int lamq_metal_test_top2(
    LamqMetalContext *ctx,
    uint32_t T,
    uint32_t V,
    LamqPtrView logits_f32,
    LamqPtrView out_ids_u32,
    LamqPtrView out_prob_f32
);

#ifdef __cplusplus
}
#endif

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct LamqBufRef {
    id<MTLBuffer> buf;
    NSUInteger offset;
    NSUInteger length;
};

struct LamqMappedRange {
    uintptr_t base;
    size_t length;
    id<MTLBuffer> buf;
    bool is_dynamic;
};

struct LamqDynKey {
    uint64_t base;
    uint64_t length;
    bool operator==(const LamqDynKey &o) const { return base == o.base && length == o.length; }
};

struct LamqDynKeyHash {
    size_t operator()(const LamqDynKey &k) const {
        return std::hash<uint64_t>{}(k.base) ^ (std::hash<uint64_t>{}(k.length) * 0x9e3779b97f4a7c15ULL);
    }
};

struct LamqMetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBinaryArchive> archive = nil;
    std::string archive_path;
    bool archive_dirty = false;
    bool supports_metal4 = false;

    std::mutex mu;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
    std::unordered_map<std::string, id<MTLLibrary>> libs;
    std::vector<LamqMappedRange> mapped_static;
    std::unordered_map<uint64_t, LamqMappedRange> mapped_static_cache;  /* O(1) permanent model weight map */
    std::unordered_map<LamqDynKey, LamqMappedRange, LamqDynKeyHash> mapped_dynamic_cache; /* (base, map_len) active-cache map */

    id<MTLBuffer> scratch_buf = nil;
    size_t scratch_cap = 0;

    double last_gpu_ms = 0.0;

    /* Zero-copy wrap (0 bytes extra phys_footprint, 16 KiB Apple Silicon page alignment). */
    LamqBufRef wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic = false);
    LamqBufRef wrap(LamqPtrView v, bool is_dynamic = false) { return wrap(v.ptr, v.nbytes, is_dynamic); }
    /* Fresh zero-copy wrap bypassing static VA cache (for replaceable drafter weights -> ARC-owned only while bound). */
    LamqBufRef wrap_fresh(uint64_t ptr_u64, uint64_t nbytes);
    LamqBufRef wrap_fresh(LamqPtrView v) { return wrap_fresh(v.ptr, v.nbytes); }
    void clear_dynamic_maps();

    /* Static scratch arena (bump allocated per command buffer, zero per-step malloc). */
    id<MTLBuffer> ensure_scratch(size_t needed_bytes);

    /* Lookup cached pipeline state. */
    id<MTLComputePipelineState> pso(const char *name);

    /* Compile MSL source into libraries & build PSOs for every kernel function in it. */
    int compile_source(const char *lib_tag, const char *source_utf8, std::string &err_out);
    int save_archive();
};

static inline size_t lamq_align_up(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}
#endif
