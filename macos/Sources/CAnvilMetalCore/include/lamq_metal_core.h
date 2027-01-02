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
int lamq_metal_supports_metal4(const LamqMetalContext *ctx);
int lamq_metal_save_archive(LamqMetalContext *ctx);
double lamq_metal_last_gpu_ms(const LamqMetalContext *ctx);
uint64_t lamq_metal_scratch_bytes(const LamqMetalContext *ctx);

/* Exact GPU sampling configuration shared across Qwen4 & Mistral 5 Nano */
typedef struct {
    uint32_t T;           /* number of rows (1..8) */
    uint32_t V;           /* vocabulary size */
    float    temp;        /* <=0 -> greedy argmax; >0 -> temperature sampling */
    float    min_p;       /* 0 -> disabled; (0,1] -> keep z >= log(min_p) */
    float    top_p;       /* 1 -> disabled; (0,1) -> nucleus cumulative cutoff */
    uint32_t top_k;       /* 0 or >=V -> disabled; else keep top_k highest logits */
    uint32_t flags;       /* bit0: inclusive_top_p (1=Qwen4 <=, 0=Mistral <); bit1: has_forbid; bit2: write_sparse_q */
    uint32_t n_parts;     /* multi-TG chunk count (default 64) */
} LamqSampleCfg;

/* Exact GPU sampling on [T, V] FP32 logits (runs on MTL4 when available).
 * u_sample[T]: uniform random draws in [0, 1).
 * out_tok[T]: sampled uint32 token IDs.
 * out_prob[T]: exact post-filter sampling probability of out_tok[t].
 * eval_tok[T] (optional, nullable): extra token IDs whose post-filter prob is returned in out_eval_prob[T].
 * forbid_tok[T] (optional, nullable): token IDs to exclude when flags bit 1 is set.
 * out_q_cnt[T], out_q_ids[T*1024], out_q_probs[T*1024] (optional, nullable): sparse kept (id, prob) when flags bit 2 is set.
 */
int lamq_metal_sample_logits_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,
    LamqPtrView logits_f32,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    const uint32_t *forbid_tok,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
);

/* Exact GPU Leviathan rejection verification on target_logits[K+1, V].
 * proposals[K]: drafted token IDs.
 * draft_q_sel[K]: drafted proposal probabilities q_j(proposals[j]) (ignored if draft_mode==0 deterministic).
 * draft_mode: 0 = deterministic (q(d_j)=1), 1 = sparse/subset per-row (q_cnt[K], q_ids, q_probs with stride q_stride).
 * u_accept[K]: uniform draws in [0, 1) for acceptance checks.
 * u_final: uniform draw in [0, 1) for bonus or residual correction token.
 * out_matches: number of accepted draft tokens in [0..K].
 * out_final_tok: bonus token (if matches==K) or residual correction token (if matches<K).
 */
int lamq_metal_verify_sampled_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,   /* cfg->T must be K + 1 */
    LamqPtrView target_logits_f32,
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

int lamq_metal_test_nax_gemm(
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

#if defined(__OBJC__) && defined(__cplusplus)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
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

    /* Native Metal 4 command infrastructure (macOS 26+, Apple Silicon Metal4 family) */
    id<NSObject> queue4_obj = nil;        /* id<MTL4CommandQueue> */
    id<NSObject> alloc4_obj = nil;        /* id<MTL4CommandAllocator> */
    id<NSObject> cb4_obj = nil;           /* id<MTL4CommandBuffer> */
    id<NSObject> alloc4_aux_obj = nil;    /* id<MTL4CommandAllocator> for overlapped CB0 */
    id<NSObject> cb4_aux_obj = nil;       /* id<MTL4CommandBuffer> for overlapped CB0 */
    id<NSObject> arg_table4_obj = nil;    /* id<MTL4ArgumentTable> */
    id<NSObject> res_static_obj = nil;    /* id<MTLResidencySet> */
    id<NSObject> res_dynamic_obj = nil;   /* id<MTLResidencySet> */
    id<MTLSharedEvent> sync_event = nil;
    uint64_t sync_val = 0;
    id<MTLBuffer> uniform_buf = nil;      /* 256 KiB StorageModeShared bump uniform ring */
    uint8_t *uniform_ptr = nullptr;
    uint64_t uniform_gpu = 0;
    size_t uniform_cap = 0;
    size_t uniform_off = 0;
    std::vector<id<MTLBuffer>> retired_uniform_bufs;
    std::unordered_set<const void *> res_static_seen;
    std::unordered_set<const void *> res_dynamic_seen;
    bool res_static_dirty = false;
    bool res_dynamic_dirty = false;
    bool residency_attached = false;

    /* Dedicated static scratch buffer for GPU sampling / verification (~2.5 MB, allocated lazily once) */
    id<MTLBuffer> sample_scratch_buf = nil;
    size_t sample_scratch_cap = 0;

    std::mutex mu;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
    std::unordered_map<std::string, id<MTLLibrary>> libs;
    std::vector<LamqMappedRange> mapped_static;
    std::unordered_map<uint64_t, LamqMappedRange> mapped_static_cache;  /* O(1) permanent model weight map */
    std::unordered_map<LamqDynKey, LamqMappedRange, LamqDynKeyHash> mapped_dynamic_cache; /* (base, map_len) active-cache map */

    id<MTLBuffer> scratch_buf = nil;
    size_t scratch_cap = 0;

    double last_gpu_ms = 0.0;

    /* File mappings stay resident while the MLX-backed sets are detached. */
    id<NSObject> res_file_obj = nil;      /* id<MTLResidencySet> */
    std::unordered_set<const void *> res_file_seen;
    bool res_file_dirty = false;
    bool res_file_requested = false;

    ~LamqMetalContext();

    /* Zero-copy wrap (0 bytes extra phys_footprint, 16 KiB Apple Silicon page alignment). */
    /* Retain both original signatures. The overloads default to MLX backing. */
    LamqBufRef wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic = false);
    LamqBufRef wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic, bool is_file_backed);
    LamqBufRef wrap(LamqPtrView v, bool is_dynamic = false) {
        return wrap(v.ptr, v.nbytes, is_dynamic);
    }
    LamqBufRef wrap(LamqPtrView v, bool is_dynamic, bool is_file_backed) {
        return wrap(v.ptr, v.nbytes, is_dynamic, is_file_backed);
    }
    /* Fresh zero-copy wrap bypassing static VA cache (for replaceable buffers -> ARC-owned only while bound). */
    LamqBufRef wrap_fresh(uint64_t ptr_u64, uint64_t nbytes, bool add_dynamic = true);
    LamqBufRef wrap_fresh(LamqPtrView v, bool add_dynamic = true) { return wrap_fresh(v.ptr, v.nbytes, add_dynamic); }
    bool register_dynamic_buffer(LamqPtrView view, id<MTLBuffer> buffer);
    void clear_dynamic_maps();

    /* Metal 4 Residency helpers (O(1) pointer-set dedup, lazy commit before MTL4 queue submit). */
    void ensure_resident_static(id<MTLBuffer> buf);
    void remove_resident_static(id<MTLBuffer> buf);
    void flush_static_residency();
    void ensure_resident_file(id<MTLBuffer> buf);
    void remove_resident_file(id<MTLBuffer> buf);
    void flush_file_residency();
    void ensure_resident_dynamic(id<MTLBuffer> buf);
    void remove_resident_dynamic(id<MTLBuffer> buf);
    void commit_residency_sets();
    void suspend_residency();

    /* Static scratch arena (bump allocated per command buffer, zero per-step malloc). */
    id<MTLBuffer> ensure_scratch(size_t needed_bytes);
    id<MTLBuffer> ensure_sample_scratch(size_t needed_bytes);

    /* Bump-allocate small uniform constants inside uniform_buf (16B aligned). */
    uint64_t alloc_uniform(const void *data, size_t nbytes);
    void reset_uniforms() {
        uniform_off = 0;
        if (!retired_uniform_bufs.empty()) {
            for (id<MTLBuffer> old_buf : retired_uniform_bufs) {
                remove_resident_static(old_buf);
            }
            retired_uniform_bufs.clear();
        }
    }

    /* Lookup cached pipeline state. */
    id<MTLComputePipelineState> pso(const char *name);

    /* Compile MSL source into libraries & build PSOs for every kernel function in it. */
    int compile_source(const char *lib_tag, const char *source_utf8, std::string &err_out);
    int save_archive();
};

static inline size_t lamq_align_up(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

/* Lightweight unified compute encoder supporting Metal 4 (MTL4CommandBuffer + MTL4ArgumentTable +
 * explicit barriers + MTLSharedEvent) with seamless Metal 3 concurrent fallback. */
struct LamqMtl4Pass {
    LamqMetalContext *ctx = nullptr;
    bool use_mtl4 = false;
    bool use_aux_cb = false;
    id<MTLCommandBuffer> cb3 = nil;
    id<MTLComputeCommandEncoder> enc3 = nil;
    id<NSObject> enc4_obj = nil;        /* id<MTL4ComputeCommandEncoder> */
    id<MTLComputePipelineState> cur_pso = nil;
    uint64_t wait_before_commit_sig = 0;
    uint64_t async_sig = 0;
    double async_t0 = 0.0;

    bool begin(LamqMetalContext *c, bool prefer_mtl4 = true);
    bool begin_aux(LamqMetalContext *c, bool prefer_mtl4 = true);
    bool begin_chained(LamqMetalContext *c, uint64_t wait_sig, bool prefer_mtl4 = true);
    void set_pso(id<MTLComputePipelineState> p);
    void set_buf(NSUInteger idx, id<MTLBuffer> buf, NSUInteger offset = 0);
    void set_buf(NSUInteger idx, const LamqBufRef &r) { set_buf(idx, r.buf, r.offset); }
    void set_bytes(NSUInteger idx, const void *data, size_t nbytes);
    void dispatch_tgs(MTLSize grid, MTLSize tg);
    void dispatch_indirect(id<MTLBuffer> indirect_buf, NSUInteger offset, MTLSize tg);
    void fill_zero(id<MTLBuffer> buf, NSUInteger offset, NSUInteger length);
    void copy_buf(id<MTLBuffer> src, NSUInteger src_off, id<MTLBuffer> dst, NSUInteger dst_off, NSUInteger length);
    void barrier();
    void barrier_blit_to_dispatch();
    void barrier_dispatch_to_blit();
    int commit_async();
    int wait();
    int commit_and_wait();
    void discard();
};

/* Direct MTLBuffer sampling & Leviathan verify entry points (for Qwen4 & Mistral 5 Nano internal GPU buffers,
 * including MTLResourceStorageModePrivate scratch buffers!). */
int lamq_metal_sample_buf_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,
    LamqBufRef logits_f32,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    const uint32_t *forbid_tok,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
);

int lamq_metal_verify_buf_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,
    LamqBufRef target_logits_f32,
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
#endif
