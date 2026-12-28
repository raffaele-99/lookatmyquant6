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
    GLIMMER_LIN_Q8      = 3,  /* MLX affine 8-bit (fast path for group_size=64, fallback for 32/128) */
    GLIMMER_LIN_Q6      = 4,  /* MLX affine 6-bit */
    GLIMMER_LIN_Q5      = 5,  /* MLX affine 5-bit */
    GLIMMER_LIN_Q4      = 6,  /* MLX affine 4-bit */
    GLIMMER_LIN_ZP16    = 7,  /* Q4_G64 + ZP16Scales (packed_sb u16, zp_lut u32[256]) */
    GLIMMER_LIN_BF12    = 8,  /* BF12-Exact (sm, c4, esc, row_ptr, aux=e_base) */
    GLIMMER_LIN_CERT4P1 = 9,  /* Cert4p1 progressive head (hi4, lo1, scales, biases|book32, row_r2, signs) */
    GLIMMER_LIN_CERT5P1 = 10, /* Cert5p1 progressive head (hi5, lo1, scales, biases|book64, row_r2, signs) */
    GLIMMER_LIN_STQ     = 11, /* STQ PAIR1 trellis (hooks into lamq_stq_kernels.metal when loaded) */
};

typedef struct {
    int32_t     kind;
    uint32_t    M;
    uint32_t    K;
    uint32_t    aux;        /* BF12: e_base; affine: group_size (default 64); STQ: bits (3|4); Cert: group_size */
    uint32_t    aux2;       /* Cert: bit0=affine_mode, bit1=use_fwht128; STQ: tile_size (128) */
    LamqPtrView w0;         /* dense w / wq / bf12 sm / cert hi / stq codes */
    LamqPtrView w1;         /* scales / zp16 packed_sb / bf12 c4 / cert lo1 / stq scales */
    LamqPtrView w2;         /* biases / zp16 zp_lut / bf12 esc / cert scales / stq su */
    LamqPtrView w3;         /* bf12 row_ptr / cert biases / stq sv */
    LamqPtrView w4;         /* cert book32 or book64 */
    LamqPtrView w5;         /* cert row_r2 */
    LamqPtrView w6;         /* cert optional input signs [K] f32 */
} GlimmerLinearDesc;

typedef struct {
    int32_t           layer_idx;
    int32_t           is_sliding;      /* 1 = SWA ring + RoPE, 0 = global NoPE */
    int32_t           use_rope;        /* 1 = apply RoPE (rope_theta), 0 = NoPE */
    float             rope_theta;      /* 500000.0f on SWA layers, 0.0f on global */

    /* CenteredRMSNorm weights (1D [H], BF16 or FP32 per norm_w_is_f32) */
    LamqPtrView       input_ln_w;
    LamqPtrView       post_attn_ln_w;
    LamqPtrView       pre_ffn_ln_w;
    LamqPtrView       post_ffn_ln_w;
    int32_t           norm_w_is_f32;   /* 0 = BF16, 1 = FP32 */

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
    uint64_t    tap_layer_mask;     /* bit li set -> capture LayerInputs before layer li's input_layernorm */
    uint32_t    token_ids[16];      /* input token IDs when use_x_emb == 0 */
    const void *x_emb_cpu;          /* optional host [T, H] BF16 pointer (copied into io_buf, 0 mx.eval) */
    LamqPtrView x_emb;              /* optional device [T, H] BF16 view when x_emb_cpu == NULL */
    LamqPtrView logits_out;         /* optional external FP32 output buffer (NULL -> internal io_logits) */
    LamqPtrView tapped_out;         /* optional external BF16 tapped buffer (NULL -> internal io_tapped) */
    uint32_t    argmax_out[16];     /* output greedy token IDs when compute_argmax != 0 */
} GlimmerForwardArgs;

/* =========================================================================
 * Engine Lifecycle & Execution C-ABI
 * ========================================================================= */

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
int glimmer_engine_has_kernel(const GlimmerNativeEngine *eng, const char *fn_name);
double glimmer_engine_last_gpu_ms(const GlimmerNativeEngine *eng);
void glimmer_engine_invalidate_cache(GlimmerNativeEngine *eng);
void glimmer_engine_suspend_residency(GlimmerNativeEngine *eng);

int glimmer_engine_bind_model(GlimmerNativeEngine *eng, const GlimmerModelDesc *desc);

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

/* =========================================================================
 * Standalone Unit-Test Kernel Entry Points (single-CB GPU verification)
 * ========================================================================= */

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

int glimmer_test_linear(
    GlimmerNativeEngine *eng,
    const GlimmerLinearDesc *lin,
    uint32_t T,
    int32_t out_f32,
    LamqPtrView x_bf16,
    LamqPtrView y_out
);

#ifdef __cplusplus
}
#endif
