#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../../common/native_metal/lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlimmerNativeEngine GlimmerNativeEngine;

/* Supported linear weight formats (zero-copy wrapped from MLX / mmap buffers). */
enum GlimmerLinearKind : int32_t {
    GLIMMER_LIN_NONE    = 0,
    GLIMMER_LIN_BF16    = 1,
    GLIMMER_LIN_FP16    = 2,
    GLIMMER_LIN_Q8      = 3,  /* MLX affine 8-bit */
    GLIMMER_LIN_Q6      = 4,  /* MLX affine 6-bit */
    GLIMMER_LIN_Q5      = 5,  /* MLX affine 5-bit */
    GLIMMER_LIN_Q4      = 6,  /* MLX affine 4-bit */
    GLIMMER_LIN_ZP16    = 7,  /* Q4_G64 + ZP16Scales (packed_sb u16, zp_lut u32[256]) */
    GLIMMER_LIN_BF12    = 8,  /* BF12-Exact (sm, c4, esc, row_ptr, aux=e_base) */
    GLIMMER_LIN_CERT4P1 = 9,  /* Cert4p1 progressive head (hi4, lo1, scales, biases|book32, row_r2, signs) */
    GLIMMER_LIN_CERT5P1 = 10, /* Cert5p1 progressive head (hi5, lo1, scales, biases|book64, row_r2, signs) */
    GLIMMER_LIN_STQ     = 11, /* STQ PAIR1 trellis */
    GLIMMER_LIN_Q3      = 12, /* MLX affine 3-bit */
};

typedef struct {
    int32_t     kind;
    uint32_t    M;
    uint32_t    K;
    uint32_t    aux;        /* BF12: e_base. Affine/Cert: group size. STQ: N=32,40,48,56,64. */
    uint32_t    aux2;       /* Cert: bit0=affine, bit1=FWHT. STQ: (OP << 16) | IT. */
    uint32_t    flags;      /* Bits 0,1: FP16 affine scale/bias or FP32 STQ suh/svh.
                               Bits 8..14: file backing for w0..w6. */
    LamqPtrView w0;         /* dense w / wq / bf12 sm / cert hi / stq codes */
    LamqPtrView w1;         /* scales / zp16 packed_sb / bf12 c4 / cert lo1 / stq scales */
    LamqPtrView w2;         /* biases / zp16 zp_lut / bf12 esc / cert scales / stq suh */
    LamqPtrView w3;         /* bf12 row_ptr / cert biases / stq svh */
    LamqPtrView w4;         /* cert book32 or book64 */
    LamqPtrView w5;         /* cert row_r2 */
    LamqPtrView w6;         /* cert optional input signs [K] f32 */
} GlimmerLinearDesc;

typedef struct {
    int32_t           layer_idx;
    int32_t           is_sliding;      /* 1 = SWA ring + RoPE, 0 = global NoPE */
    int32_t           use_rope;        /* 1 = apply RoPE (rope_theta), 0 = NoPE */
    float             rope_theta;      /* 500000.0f on SWA layers, 0.0f on global */

    /* CenteredRMSNorm weights [H]. */
    LamqPtrView       input_ln_w;
    LamqPtrView       post_attn_ln_w;
    LamqPtrView       pre_ffn_ln_w;
    LamqPtrView       post_ffn_ln_w;
    int32_t           norm_w_is_f32;   /* 0 = BF16, 1 = FP32, 2 = FP16 */
    uint32_t          norm_flags;      /* Bits 0..3: file backing. Bits 8..15: optional 2-bit types. */

    /* Attention linears: fused qkvg_proj OR split (q, k, v, gate) */
    GlimmerLinearDesc qkvg_proj;       /* kind != NONE -> fused [Q, K, V, Gate] */
    GlimmerLinearDesc q_proj;
    GlimmerLinearDesc k_proj;
    GlimmerLinearDesc v_proj;
    GlimmerLinearDesc gate_proj;
    GlimmerLinearDesc o_proj;

    /* MLP linears: fused gate_up_proj OR split (mlp_gate, mlp_up) */
    GlimmerLinearDesc gate_up_proj;    /* kind != NONE -> fused [Gate, Up] */
    GlimmerLinearDesc mlp_gate_proj;
    GlimmerLinearDesc mlp_up_proj;
    GlimmerLinearDesc down_proj;
} GlimmerLayerDesc;

typedef struct {
    uint32_t               hidden_size;
    uint32_t               intermediate_size;
    uint32_t               num_hidden_layers;
    uint32_t               num_attention_heads;
    uint32_t               num_key_value_heads;
    uint32_t               head_dim;
    uint32_t               vocab_size;
    uint32_t               sliding_window;
    float                  rms_norm_eps;            /* 1e-5 */
    float                  post_norm_eps;           /* 1e-8 */
    float                  qk_scale_factor;         /* 3.87 */
    float                  output_multiplier;       /* 0.19611613513818404 */
    float                  final_logit_softcapping; /* 20.0 (<=0 disables) */

    /* Optional GPU embedding table (BF16 [vocab_size, hidden_size]) for token_id path */
    int32_t                has_gpu_embed;
    LamqPtrView            embed_table;

    /* Final standard RMSNorm */
    LamqPtrView            final_norm_w;
    int32_t                final_norm_w_is_f32;
    uint32_t               file_mask;  /* bit0=embed_table, bit1=final_norm_w */

    /* Output LM head */
    GlimmerLinearDesc      lm_head;

    /* Decoder layers [num_hidden_layers] */
    const GlimmerLayerDesc *layers;
} GlimmerModelDesc;

typedef struct {
    uint32_t           global_bits;    /* 0 = bf16, 8 = q8_0, 4 = q4_0 */
    uint32_t           swa_window;     /* ring size for SWA layers */
    uint32_t           global_cap;     /* linear capacity for global layers */
    /* Indexed by layer_idx [0..num_hidden_layers-1].
     * SWA layers use k_cache/v_cache ([1, n_kv, swa_window, hd] bf16).
     * Global layers use k_cache/v_cache (+ scale/bias when global_bits in {4, 8}). */
    const LamqPtrView *k_cache;
    const LamqPtrView *k_scale;
    const LamqPtrView *k_bias;
    const LamqPtrView *v_cache;
    const LamqPtrView *v_scale;
    const LamqPtrView *v_bias;
} GlimmerCacheDesc;

typedef struct {
    uint32_t    T;                  /* 1..16 tokens */
    uint32_t    start_pos;          /* cache offset before this call */
    uint32_t    use_x_emb;          /* 1 = read x_emb (or x_emb_cpu); 0 = GPU embed gather from token_ids */
    uint32_t    skip_embed_norm;    /* 1 = x_emb already scaleless-RMSNormed; 0 = apply scaleless RMSNorm */
    uint32_t    logits_mode;        /* 0 = none, 1 = last row only [1, V], 2 = all T rows [T, V] */
    uint32_t    compute_argmax;     /* 1 = compute greedy argmax inside same CB into argmax_out */
    uint32_t    save_rollback;      /* 1 = save overwritten SWA ring slots for rollback (when T > 1) */
    uint32_t    tap_layout;         /* 0 = [n_taps, T, H], 1 = [T, n_taps, H] */
    uint64_t    tap_layer_mask;     /* bit li set -> capture LayerOutputs after layer li's post_feedforward_layernorm */
    uint32_t    token_ids[16];      /* input token IDs when use_x_emb == 0 */
    const void *x_emb_cpu;          /* optional host [T, H] BF16 pointer (copied into io_buf, 0 mx.eval) */
    LamqPtrView x_emb;              /* optional device [T, H] BF16 view when x_emb_cpu == NULL */
    LamqPtrView logits_out;         /* optional external FP32 output buffer (NULL -> internal io_logits) */
    LamqPtrView tapped_out;         /* optional external BF16 tapped buffer (NULL -> internal io_tapped) */
    uint32_t    argmax_out[16];     /* output greedy token IDs when compute_argmax != 0 */
    uint32_t    has_tree_mask;
    uint16_t    tree_mask[16];        /* Intra-block visibility, including self. */
    uint16_t    tree_pos_offsets[16]; /* RoPE positions relative to start_pos. */
    float       cert_log_margin;      /* temp * log(min_p) for compact sampling, otherwise zero. */
    uint32_t    global_sparse_k;      /* Middle token budget. Zero selects exact dense attention. */
    uint32_t    global_sparse_thresh; /* Activate above this length. Zero selects 16384. */
    uint32_t    global_sparse_sink;   /* Always keep the first tokens. Zero selects 128. */
    uint32_t    global_sparse_recent; /* Always keep the last tokens. Zero selects 2048. */
} GlimmerForwardArgs;

/* =========================================================================
 * Engine Lifecycle & Execution C-ABI
 * ========================================================================= */

/* Include glimmer_metal.mm in the archive key for the embedded M6 decode kernels. */
GlimmerNativeEngine *glimmer_engine_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *glimmer_metal_src,
    char *err_buf,
    size_t err_cap
);

void glimmer_engine_destroy(GlimmerNativeEngine *eng);

/* Compile additional Metal libraries (e.g., lamq_stq_kernels.metal, lamq_cert_head_kernels.metal)
 * into the engine's LamqMetalContext & binary archive. */
int glimmer_engine_compile_extra(
    GlimmerNativeEngine *eng,
    const char *tag,
    const char *metal_src,
    char *err_buf,
    size_t err_cap
);

int glimmer_engine_save_archive(GlimmerNativeEngine *eng);
int glimmer_engine_supports_metal4(const GlimmerNativeEngine *eng);
int glimmer_engine_metal_language_version(const GlimmerNativeEngine *eng);
int glimmer_engine_has_kernel(const GlimmerNativeEngine *eng, const char *fn_name);
double glimmer_engine_last_gpu_ms(const GlimmerNativeEngine *eng);
uint64_t glimmer_engine_envelope_bytes(const GlimmerNativeEngine *eng);
void glimmer_engine_invalidate_cache(GlimmerNativeEngine *eng);
void glimmer_engine_suspend_residency(GlimmerNativeEngine *eng);

int glimmer_engine_bind_model(GlimmerNativeEngine *eng, const GlimmerModelDesc *desc);

/* Project final hidden states through the bound head before logit scaling and softcapping. */
int glimmer_engine_project_lm_head(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, LamqPtrView y_f32
);

int glimmer_engine_forward(
    GlimmerNativeEngine *eng,
    const GlimmerCacheDesc *cache,
    GlimmerForwardArgs *args
);

/* Roll back SWA ring buffer slots overwritten during the previous T>1 verify_block call. */
int glimmer_engine_rollback(
    GlimmerNativeEngine *eng,
    const GlimmerCacheDesc *cache,
    uint32_t n_keep,
    uint32_t start_pos
);

/* Zero-copy unified-memory I/O staging pointers owned by the engine. */
void *glimmer_engine_io_logits_ptr(GlimmerNativeEngine *eng);
void *glimmer_engine_io_tapped_ptr(GlimmerNativeEngine *eng, uint32_t n_taps);

/* Borrowed handles. Acquire the tap buffer before other I/O handles, as it can grow the arena. */
LamqMetalContext *glimmer_engine_metal_ctx(GlimmerNativeEngine *eng);
void *glimmer_engine_tap_buffer(GlimmerNativeEngine *eng, uint32_t n_taps, uint64_t *out_offset, uint64_t *out_nbytes);
void *glimmer_engine_logits_buffer(GlimmerNativeEngine *eng, uint64_t *out_offset, uint64_t *out_nbytes);
void *glimmer_engine_embed_buffer(GlimmerNativeEngine *eng, uint64_t *out_offset, uint64_t *out_nbytes);
int glimmer_engine_register_cache_buffer(GlimmerNativeEngine *eng, LamqPtrView view, void *mtl_buffer);
int glimmer_engine_encode_rollback(
    GlimmerNativeEngine *eng, void *lamq_mtl4_pass, const GlimmerCacheDesc *cache,
    uint32_t n_keep, uint32_t start_pos
);
int glimmer_engine_commit_cb(GlimmerNativeEngine *eng, void *lamq_mtl4_pass);
int glimmer_engine_sample_io_logits(
    GlimmerNativeEngine *eng, const LamqSampleCfg *cfg, const float *u_sample,
    uint32_t *out_tok, float *out_prob, const uint32_t *eval_tok, float *out_eval_prob,
    uint32_t *out_q_cnt, uint32_t *out_q_ids, float *out_q_probs
);
int glimmer_engine_verify_io_logits(
    GlimmerNativeEngine *eng, const LamqSampleCfg *cfg, uint32_t K, const uint32_t *proposals,
    const float *draft_q_sel, uint32_t draft_mode, const uint32_t *draft_q_cnt, uint32_t draft_q_stride,
    LamqPtrView draft_q_ids_u32, LamqPtrView draft_q_probs_f32, const float *u_accept, float u_final,
    uint32_t *out_matches, uint32_t *out_final_tok
);

/* =========================================================================
 * Standalone Unit-Test Kernel Entry Points (single-CB GPU verification)
 * ========================================================================= */

/* Opt-in, two command-stream timestamps. The normal last_gpu_ms still includes the host wait. */
int glimmer_test_enable_timestamps(GlimmerNativeEngine *eng, int enable);
double glimmer_test_command_ms(GlimmerNativeEngine *eng);

int glimmer_test_scaleless_rmsnorm(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, float scale_mult,
    LamqPtrView x_bf16, LamqPtrView y_bf16
);

int glimmer_test_centered_rmsnorm(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, int32_t w_is_f32,
    LamqPtrView x_bf16, LamqPtrView w, LamqPtrView y_bf16
);

int glimmer_test_centered_rmsnorm_res_add(
    GlimmerNativeEngine *eng,
    uint32_t N_rows, uint32_t D, float eps, int32_t w_is_f32,
    LamqPtrView x_bf16, LamqPtrView residual_bf16, LamqPtrView w, LamqPtrView out_bf16
);

int glimmer_test_add_rms_res_rms(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t D, float eps1, float eps2,
    uint32_t w1_type, uint32_t w2_type, uint32_t centered2,
    uint32_t n_taps, uint32_t tap_slot, uint32_t tap_layout,
    LamqPtrView x_bf16, LamqPtrView residual_bf16, LamqPtrView w1, LamqPtrView w2,
    LamqPtrView res_out_bf16, LamqPtrView y_norm_bf16, LamqPtrView tap_out_bf16
);

int glimmer_test_prep_qkvg(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t swa_window, uint32_t kv_cap,
    int32_t is_sliding, int32_t use_rope, float rope_theta,
    float eps, float qk_scale_factor, uint32_t kv_bits,
    LamqPtrView qkvg_bf16,
    LamqPtrView q_out_bf16,
    LamqPtrView gate_out_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias
);

int glimmer_test_sdpa_splitk_gate(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t swa_window, uint32_t kv_cap,
    int32_t is_sliding, uint32_t kv_bits, uint32_t n_splits,
    LamqPtrView q_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias,
    LamqPtrView gate_bf16,
    LamqPtrView out_bf16
);

/* Stage 0 runs the complete path. Stage 1 builds envelopes. Stage 2 scores and selects.
 * skip_env_build reuses complete blocks and refreshes the tail from start_pos.
 * Optional outputs: compact [n_kv_heads, count] block IDs and a scalar count. */
int glimmer_test_sdpa_sparse_gate(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t kv_cap, uint32_t kv_bits,
    uint32_t k, uint32_t sink, uint32_t recent, uint32_t skip_env_build,
    LamqPtrView q_bf16,
    LamqPtrView k_cache, LamqPtrView k_scale, LamqPtrView k_bias,
    LamqPtrView v_cache, LamqPtrView v_scale, LamqPtrView v_bias,
    LamqPtrView gate_bf16, LamqPtrView out_bf16,
    LamqPtrView out_selected_blocks, uint32_t *out_selected_count, uint32_t stage
);

int glimmer_test_swiglu(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t I,
    LamqPtrView gate_up_bf16,
    LamqPtrView out_bf16
);

int glimmer_test_logit_softcap(
    GlimmerNativeEngine *eng,
    uint32_t T, uint32_t V,
    float output_multiplier, float softcap,
    uint32_t top_k,
    LamqPtrView in_logits_f32,
    LamqPtrView out_logits_f32,
    uint32_t *out_argmax,
    uint32_t *out_topk_ids,
    float *out_topk_vals
);

/* Run the resident head only. NULL out_argmax requests dense logits in the I/O buffer. */
int glimmer_test_cert_head(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, uint32_t *out_argmax
);

int glimmer_test_linear(
    GlimmerNativeEngine *eng,
    const GlimmerLinearDesc *lin,
    uint32_t T,
    int32_t out_f32,
    LamqPtrView x_bf16,
    LamqPtrView y_out
);

/* Write two STQ projections in consecutive [T, M] planes. */
int glimmer_test_stq_split(
    GlimmerNativeEngine *eng, const GlimmerLinearDesc *first, const GlimmerLinearDesc *second,
    uint32_t T, LamqPtrView x_bf16, LamqPtrView y_bf16
);

/* Time the bound first layer's fused PAIR1 MLP in a single command buffer. */
int glimmer_test_stq_mlp(
    GlimmerNativeEngine *eng, uint32_t T, LamqPtrView x_bf16, LamqPtrView y_bf16
);

#ifdef __cplusplus
}
#endif
