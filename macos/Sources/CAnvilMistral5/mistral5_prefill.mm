#include "mistral5_internal.h"

#include <numeric>

// ============================================================================
// Rank 1B: Native Metal 4 NAX Batched GPU Prefill (T = 1..4096)
//   - Bounded aliased transient workspace (<= 380 MiB @ T=4096; freed immediately)
//   - Dense/GDP/DSA/Shared-FFN sub-tiled in <= 512-token causal slices
//   - MoE runs across ENTIRE T in one sorted double-buffered pass over expert files
//   - Sub-tiled batched MTP KV-only prefill reusing target prefill workspace
// ============================================================================

namespace {

constexpr uint32_t kPfMaxT = 4096u;
constexpr uint32_t kPfTileT = 512u;
constexpr uint32_t kPfMaxGpuRoutes = 1024u;
constexpr uint32_t kPfMoeDescSlots = 64u;
constexpr uint32_t kPfMaxExperts = 512u;
constexpr uint32_t kPfMaxTopK = 16u;
constexpr uint32_t kPfIdxSubT = 32u;

struct M5PfDims4 {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    uint32_t aux;
};

struct M5PfScaledDims {
    uint32_t T;
    uint32_t M;
    uint32_t K;
    float scale;
};

struct M5PfBf12Params {
    uint32_t m0;
    uint32_t m_cnt;
    uint32_t K;
    uint32_t e_base;
};

struct M5PfGdpParams {
    uint32_t T;
    uint32_t H;
    uint32_t qkv_stride;
    uint32_t n_chunks;
};

struct M5PfIdxParams {
    uint32_t pos0;
    uint32_t T;
    uint32_t n_keys;
    uint32_t n_blks;
    uint32_t topk;
    uint32_t k_pad;
    uint32_t eq_cap;
    uint32_t _pad;
};

struct M5PfMqaParams {
    uint32_t pos0;
    uint32_t T;
    uint32_t topk;
    uint32_t sparse;
};

struct M5PfMoeTile {
    uint32_t u;
    uint32_t t0;
};

struct PfMoeDescSlot {
    uint32_t    u_blocks[kPfMaxExperts];
    uint8_t     u_rates[kPfMaxExperts];
    uint32_t    u_off[kPfMaxExperts];
    uint32_t    u_cnt[kPfMaxExperts];
    uint32_t    u_out_off[kPfMaxExperts];
    uint32_t    batch_tok_ids[kPfMaxGpuRoutes];
    M5PfMoeTile tiles_nt16[kPfMaxGpuRoutes];
    M5PfMoeTile tiles_nt64[kPfMaxExperts];
};

static inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < (1u << 30u)) p <<= 1u;
    return p;
}

} // namespace

struct M5PrefillState {
    bool compiled = false;

    // Section 1: Batched NAX Linear PSOs
    id<MTLComputePipelineState> p_fwht_small_f16 = nil;
    id<MTLComputePipelineState> p_bf12_unpack = nil;
    id<MTLComputePipelineState> p_bf16_tiny_sf32 = nil;
    id<MTLComputePipelineState> p_nax_bf16_bf16 = nil;
    id<MTLComputePipelineState> p_nax_bf16_sf32 = nil;
    id<MTLComputePipelineState> p_nax_q8_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q6_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q4_bf16 = nil;
    id<MTLComputePipelineState> p_nax_q8_f32 = nil;
    id<MTLComputePipelineState> p_nax_q6_f32 = nil;
    id<MTLComputePipelineState> p_nax_lm6_m64_n64 = nil;
    id<MTLComputePipelineState> p_nax_lm6_m64_n128 = nil;
    id<MTLComputePipelineState> p_nax_lm6_m32_n64 = nil;
    id<MTLComputePipelineState> p_nax_lm6_raw_f32 = nil;

    // Section 2: Batched GDP PSOs
    id<MTLComputePipelineState> p_gdp_conv1d = nil;
    id<MTLComputePipelineState> p_gdp_s1 = nil;
    id<MTLComputePipelineState> p_gdp_s2 = nil;
    id<MTLComputePipelineState> p_gdp_post = nil;

    // Section 3: Batched DSA PSOs
    id<MTLComputePipelineState> p_zero_u32 = nil;
    id<MTLComputePipelineState> p_idx_hist = nil;
    id<MTLComputePipelineState> p_idx_thresh = nil;
    id<MTLComputePipelineState> p_idx_gather = nil;
    id<MTLComputePipelineState> p_idx_final = nil;
    id<MTLComputePipelineState> p_mqa_fp8 = nil;
    id<MTLComputePipelineState> p_mqa_bf16 = nil;

    // Section 4: Batched MoE PSOs
    id<MTLComputePipelineState> p_gather_z1 = nil;
    id<MTLComputePipelineState> p_moe_w1_nt16 = nil;
    id<MTLComputePipelineState> p_moe_w1_nt64 = nil;
    id<MTLComputePipelineState> p_moe_w2_nt16 = nil;
    id<MTLComputePipelineState> p_moe_w2_nt64 = nil;

    // Transient workspace (registered dynamically; freed on m5_target_prefill_release)
    id<MTLBuffer> priv_buf = nil;
    size_t priv_cap = 0;

    id<MTLBuffer> staging_buf[2] = {nil, nil};
    size_t staging_cap = 0;

    id<MTLBuffer> meta_shared = nil;
    size_t meta_cap = 0;
    NSUInteger tok_ids_off = 0;
    NSUInteger router_ids_off = 0;
    NSUInteger inv_perm_off = 0;
    NSUInteger desc_slots_off = 0;
    NSUInteger x_in_off = 0;
    NSUInteger hout_off = 0;

    uint32_t last_T = 0;
    uint64_t peak_bytes = 0;

    bool init_psos(LamqMetalContext *ctx) {
        p_fwht_small_f16   = ctx->pso("m5_prefill_fwht_small_bf16_to_f16");
        p_bf12_unpack      = ctx->pso("m5_prefill_bf12_unpack_bf16");
        p_bf16_tiny_sf32   = ctx->pso("m5_prefill_bf16_tiny_sf32");
        p_nax_bf16_bf16    = ctx->pso("m5_prefill_nax_bf16_bf16");
        p_nax_bf16_sf32    = ctx->pso("m5_prefill_nax_bf16_sf32");
        p_nax_q8_bf16      = ctx->pso("m5_prefill_nax_q8_bf16");
        p_nax_q6_bf16      = ctx->pso("m5_prefill_nax_q6_bf16");
        p_nax_q4_bf16      = ctx->pso("m5_prefill_nax_q4_bf16");
        p_nax_q8_f32       = ctx->pso("m5_prefill_nax_q8_f32");
        p_nax_q6_f32       = ctx->pso("m5_prefill_nax_q6_f32");
        p_nax_lm6_m64_n64  = ctx->pso("m5_prefill_nax_lm6_m64_n64_bf16");
        p_nax_lm6_m64_n128 = ctx->pso("m5_prefill_nax_lm6_m64_n128_bf16");
        p_nax_lm6_m32_n64  = ctx->pso("m5_prefill_nax_lm6_m32_n64_bf16");
        p_nax_lm6_raw_f32  = ctx->pso("m5_prefill_nax_lm6_raw_f32");

        p_gdp_conv1d = ctx->pso("m5_prefill_gdp_conv1d_inplace");
        p_gdp_s1     = ctx->pso("m5_prefill_gdp_stage1_b16");
        p_gdp_s2     = ctx->pso("m5_prefill_gdp_stage2_b16");
        p_gdp_post   = ctx->pso("m5_prefill_gdp_post_gate_norm");

        p_zero_u32   = ctx->pso("m5_prefill_zero_u32");
        p_idx_hist   = ctx->pso("m5_prefill_index_hist");
        p_idx_thresh = ctx->pso("m5_prefill_hist_thresh");
        p_idx_gather = ctx->pso("m5_prefill_index_gather");
        p_idx_final  = ctx->pso("m5_prefill_finalize_topk");
        p_mqa_fp8    = ctx->pso("m5_prefill_nax_mqa_fp8");
        p_mqa_bf16   = ctx->pso("m5_prefill_nax_mqa_bf16");

        p_gather_z1   = ctx->pso("m5_prefill_gather_z1_f16");
        p_moe_w1_nt16 = ctx->pso("m5_prefill_nax_mixed_w1_nt16");
        p_moe_w1_nt64 = ctx->pso("m5_prefill_nax_mixed_w1_nt64");
        p_moe_w2_nt16 = ctx->pso("m5_prefill_nax_mixed_w2_nt16");
        p_moe_w2_nt64 = ctx->pso("m5_prefill_nax_mixed_w2_nt64");

        compiled = (
            p_fwht_small_f16 != nil && p_bf12_unpack != nil && p_bf16_tiny_sf32 != nil &&
            p_nax_bf16_bf16 != nil && p_nax_bf16_sf32 != nil &&
            p_nax_q8_bf16 != nil && p_nax_q6_bf16 != nil && p_nax_q4_bf16 != nil &&
            p_nax_q8_f32 != nil && p_nax_q6_f32 != nil &&
            p_nax_lm6_m64_n64 != nil && p_nax_lm6_m64_n128 != nil &&
            p_nax_lm6_m32_n64 != nil && p_nax_lm6_raw_f32 != nil &&
            p_gdp_conv1d != nil && p_gdp_s1 != nil && p_gdp_s2 != nil && p_gdp_post != nil &&
            p_zero_u32 != nil && p_idx_hist != nil && p_idx_thresh != nil &&
            p_idx_gather != nil && p_idx_final != nil &&
            p_mqa_fp8 != nil && p_mqa_bf16 != nil &&
            p_gather_z1 != nil && p_moe_w1_nt16 != nil && p_moe_w1_nt64 != nil &&
            p_moe_w2_nt16 != nil && p_moe_w2_nt64 != nil
        );
        return compiled;
    }

    uint64_t current_bytes() const {
        uint64_t sum = 0;
        if (priv_buf) sum += priv_buf.length;
        if (staging_buf[0]) sum += staging_buf[0].length;
        if (staging_buf[1]) sum += staging_buf[1].length;
        if (meta_shared) sum += meta_shared.length;
        return sum;
    }

    void update_peak() {
        uint64_t cur = current_bytes();
        if (cur > peak_bytes) peak_bytes = cur;
    }

    void release_buffers(LamqMetalContext *ctx) {
        if (ctx) {
            if (priv_buf) ctx->remove_resident_dynamic(priv_buf);
            if (staging_buf[0]) ctx->remove_resident_dynamic(staging_buf[0]);
            if (staging_buf[1]) ctx->remove_resident_dynamic(staging_buf[1]);
            if (meta_shared) ctx->remove_resident_dynamic(meta_shared);
            ctx->commit_residency_sets();
        }
        priv_buf = nil;
        priv_cap = 0;
        staging_buf[0] = nil;
        staging_buf[1] = nil;
        staging_cap = 0;
        meta_shared = nil;
        meta_cap = 0;
        last_T = 0;
    }

    bool ensure_buffers(
        LamqMetalContext *ctx,
        size_t need_priv,
        size_t need_staging,
        uint32_t T,
        uint32_t dim,
        bool need_x_in
    ) {
        size_t p_al = lamq_align_up(std::max<size_t>(need_priv, 65536u), 16384u);
        if (!priv_buf || priv_cap < p_al) {
            if (priv_buf) ctx->remove_resident_dynamic(priv_buf);
            priv_buf = [ctx->device newBufferWithLength:p_al options:MTLResourceStorageModePrivate];
            priv_cap = priv_buf ? p_al : 0;
            if (!priv_buf) return false;
        }
        ctx->ensure_resident_dynamic(priv_buf);

        if (need_staging > 0) {
            size_t s_al = lamq_align_up(need_staging, 16384u);
            if (!staging_buf[0] || !staging_buf[1] || staging_cap < s_al) {
                if (staging_buf[0]) ctx->remove_resident_dynamic(staging_buf[0]);
                if (staging_buf[1]) ctx->remove_resident_dynamic(staging_buf[1]);
                staging_buf[0] = [ctx->device newBufferWithLength:s_al options:MTLResourceStorageModeShared];
                staging_buf[1] = [ctx->device newBufferWithLength:s_al options:MTLResourceStorageModeShared];
                staging_cap = (staging_buf[0] && staging_buf[1]) ? s_al : 0;
                if (!staging_buf[0] || !staging_buf[1]) return false;
            }
            ctx->ensure_resident_dynamic(staging_buf[0]);
            ctx->ensure_resident_dynamic(staging_buf[1]);
        }

        size_t mo = 0;
        auto mal = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(mo, 256u);
            mo = r + bytes;
            return r;
        };
        tok_ids_off    = mal((size_t)kPfMaxT * sizeof(uint32_t));
        router_ids_off = mal((size_t)kPfMaxT * kPfMaxTopK * sizeof(uint32_t));
        inv_perm_off   = mal((size_t)kPfMaxT * kPfMaxTopK * sizeof(uint32_t));
        desc_slots_off = mal((size_t)kPfMoeDescSlots * sizeof(PfMoeDescSlot));
        x_in_off       = need_x_in ? mal((size_t)T * dim * 2u) : 0u;
        hout_off       = mal((size_t)T * dim * 2u);
        size_t m_al = lamq_align_up(mo, 16384u);
        if (!meta_shared || meta_cap < m_al) {
            if (meta_shared) ctx->remove_resident_dynamic(meta_shared);
            meta_shared = [ctx->device newBufferWithLength:m_al options:MTLResourceStorageModeShared];
            meta_cap = meta_shared ? m_al : 0;
            if (!meta_shared) return false;
        }
        ctx->ensure_resident_dynamic(meta_shared);
        update_peak();
        return true;
    }
};

// ============================================================================
// Batched NAX Linear Projection Helpers (All M5LinKind formats, T = 1..512)
// ============================================================================

static void enc_pf_rotate_bf16_to_f16(
    const M5Enc &enc,
    const M5PsoTable &ps,
    const M5PrefillState *pf,
    uint32_t T,
    uint32_t K,
    uint32_t n_seeds,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    const LamqBufRef &signs,
    id<MTLBuffer> z_buf, NSUInteger z_off
) {
    if (K == 1536u || K == 3072u || K == 6144u) {
        id<MTLComputePipelineState> pso = (K == 1536u) ? ps.p_rot12_h128_f16
                                        : ((K == 3072u) ? ps.p_rot12_h256_f16 : ps.p_rot12_h512_f16);
        uint32_t H = K / 12u;
        enc.set_pso(pso);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, signs);
        enc.set_buf(2, z_buf, z_off);
        enc.set_bytes(3, &T, sizeof(uint32_t));
        enc.dispatch(MTLSizeMake(T * n_seeds, 1, 1), MTLSizeMake(H, 1, 1));
    } else if (K == 4096u) {
        enc.set_pso(ps.p_fwht4096_f16);
        for (uint32_t s = 0u; s < n_seeds; ++s) {
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, signs.buf, signs.offset + (NSUInteger)s * 4096u * 4u);
            enc.set_buf(2, z_buf, z_off + (NSUInteger)s * T * 4096u * 2u);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    } else {
        enc.set_pso(pf->p_fwht_small_f16);
        for (uint32_t s = 0u; s < n_seeds; ++s) {
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, signs.buf, signs.offset + (NSUInteger)s * K * 4u);
            enc.set_buf(2, z_buf, z_off + (NSUInteger)s * T * K * 2u);
            enc.set_bytes(3, &K, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
}

static void enc_pf_linear_bf16(
    const M5Enc &enc,
    const M5PsoTable &ps,
    const M5PrefillState *pf,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> priv_buf,
    NSUInteger rot_off,
    NSUInteger bf12_slab_off
) {
    if (w.kind == M5_LIN_NONE || w.M == 0u || w.K == 0u) return;
    M5PfDims4 d{T, w.M, w.K, w.aux};

    if (w.kind == M5_LIN_LM6) {
        uint32_t n_seeds = w.aux ? w.aux : 1u;
        enc_pf_rotate_bf16_to_f16(enc, ps, pf, T, w.K, n_seeds, x_buf, x_off, w.b3, priv_buf, rot_off);
        enc.barrier();

        const bool aligned64 = (w.aux2 != 0u) && ((w.M & 63u) == 0u);
        if (aligned64 && w.M >= 4096u && T >= 128u) {
            enc.set_pso(pf->p_nax_lm6_m64_n128);
            enc.set_buf(0, priv_buf, rot_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, w.b1);
            enc.set_buf(3, w.b2);
            enc.set_buf(4, w.b4);
            enc.set_buf(5, y_buf, y_off);
            enc.set_bytes(6, &d, sizeof(d));
            enc.dispatch(MTLSizeMake(w.M / 64u, (T + 127u) / 128u, 1), MTLSizeMake(256, 1, 1));
        } else if (aligned64) {
            enc.set_pso(pf->p_nax_lm6_m64_n64);
            enc.set_buf(0, priv_buf, rot_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, w.b1);
            enc.set_buf(3, w.b2);
            enc.set_buf(4, w.b4);
            enc.set_buf(5, y_buf, y_off);
            enc.set_bytes(6, &d, sizeof(d));
            enc.dispatch(MTLSizeMake(w.M / 64u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        } else {
            enc.set_pso(pf->p_nax_lm6_m32_n64);
            enc.set_buf(0, priv_buf, rot_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, w.b1);
            enc.set_buf(3, w.b2);
            enc.set_buf(4, w.b4);
            enc.set_buf(5, y_buf, y_off);
            enc.set_bytes(6, &d, sizeof(d));
            enc.dispatch(MTLSizeMake((w.M + 31u) / 32u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
        return;
    }

    if (w.kind == M5_LIN_BF12) {
        M5PfBf12Params bp{0u, w.M, w.K, w.aux};
        enc.set_pso(pf->p_bf12_unpack);
        enc.set_buf(0, w.b0);
        enc.set_buf(1, w.b1);
        enc.set_buf(2, w.b2);
        enc.set_buf(3, w.b3);
        enc.set_buf(4, priv_buf, bf12_slab_off);
        enc.set_bytes(5, &bp, sizeof(bp));
        enc.dispatch(MTLSizeMake((w.M + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        enc.barrier();

        enc.set_pso(pf->p_nax_bf16_bf16);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, priv_buf, bf12_slab_off);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &d, sizeof(d));
        enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        return;
    }

    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6 || w.kind == M5_LIN_Q4) {
        id<MTLComputePipelineState> pso = (w.kind == M5_LIN_Q8) ? pf->p_nax_q8_bf16
                                        : ((w.kind == M5_LIN_Q6) ? pf->p_nax_q6_bf16 : pf->p_nax_q4_bf16);
        enc.set_pso(pso);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        return;
    }

    if (w.kind == M5_LIN_BF16) {
        enc.set_pso(pf->p_nax_bf16_bf16);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &d, sizeof(d));
        enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
    }
}

static void enc_pf_linear_f32(
    const M5Enc &enc,
    const M5PsoTable &ps,
    const M5PrefillState *pf,
    uint32_t T,
    const WrappedLin &w,
    id<MTLBuffer> x_buf, NSUInteger x_off,
    id<MTLBuffer> y_buf, NSUInteger y_off,
    id<MTLBuffer> priv_buf,
    NSUInteger rot_off,
    NSUInteger bf12_slab_off,
    float bf16_scale = 1.0f
) {
    if (w.kind == M5_LIN_NONE || w.M == 0u || w.K == 0u) return;
    M5PfDims4 d{T, w.M, w.K, w.aux};

    if (w.kind == M5_LIN_LM6_RAW) {
        enc_pf_rotate_bf16_to_f16(enc, ps, pf, T, w.K, 1u, x_buf, x_off, w.b4, priv_buf, rot_off);
        enc.barrier();
        enc.set_pso(pf->p_nax_lm6_raw_f32);
        enc.set_buf(0, priv_buf, rot_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake((w.M + 31u) / 32u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        return;
    }

    if (w.kind == M5_LIN_BF12) {
        M5PfBf12Params bp{0u, w.M, w.K, w.aux};
        enc.set_pso(pf->p_bf12_unpack);
        enc.set_buf(0, w.b0);
        enc.set_buf(1, w.b1);
        enc.set_buf(2, w.b2);
        enc.set_buf(3, w.b3);
        enc.set_buf(4, priv_buf, bf12_slab_off);
        enc.set_bytes(5, &bp, sizeof(bp));
        enc.dispatch(MTLSizeMake((w.M + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        enc.barrier();

        M5PfScaledDims sd{T, w.M, w.K, 1.0f};
        enc.set_pso(pf->p_nax_bf16_sf32);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, priv_buf, bf12_slab_off);
        enc.set_buf(2, y_buf, y_off);
        enc.set_bytes(3, &sd, sizeof(sd));
        enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        return;
    }

    if (w.kind == M5_LIN_Q8 || w.kind == M5_LIN_Q6) {
        enc.set_pso(w.kind == M5_LIN_Q8 ? pf->p_nax_q8_f32 : pf->p_nax_q6_f32);
        enc.set_buf(0, x_buf, x_off);
        enc.set_buf(1, w.b0);
        enc.set_buf(2, w.b1);
        enc.set_buf(3, w.b2);
        enc.set_buf(4, y_buf, y_off);
        enc.set_bytes(5, &d, sizeof(d));
        enc.dispatch(MTLSizeMake((w.M + 63u) / 64u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        return;
    }

    if (w.kind == M5_LIN_BF16) {
        M5PfScaledDims sd{T, w.M, w.K, bf16_scale};
        if (w.M <= 16u) {
            enc.set_pso(pf->p_bf16_tiny_sf32);
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, y_buf, y_off);
            enc.set_bytes(3, &sd, sizeof(sd));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            enc.set_pso(pf->p_nax_bf16_sf32);
            enc.set_buf(0, x_buf, x_off);
            enc.set_buf(1, w.b0);
            enc.set_buf(2, y_buf, y_off);
            enc.set_bytes(3, &sd, sizeof(sd));
            enc.dispatch(MTLSizeMake((w.M + 255u) / 256u, (T + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        }
    }
}

static inline void acc_lin_scratch_bounds(
    const WrappedLin &w,
    size_t &max_rot_f16_elems_per_tok,
    size_t &max_bf12_elems
) {
    if (w.kind == M5_LIN_LM6) {
        uint32_t ns = w.aux ? w.aux : 1u;
        max_rot_f16_elems_per_tok = std::max(max_rot_f16_elems_per_tok, (size_t)ns * (size_t)w.K);
    } else if (w.kind == M5_LIN_LM6_RAW) {
        max_rot_f16_elems_per_tok = std::max(max_rot_f16_elems_per_tok, (size_t)w.K);
    } else if (w.kind == M5_LIN_BF12) {
        max_bf12_elems = std::max(max_bf12_elems, (size_t)w.M * (size_t)w.K);
    }
}

// ============================================================================
// C-ABI Lifecycle Functions
// ============================================================================

extern "C" int m5_target_compile_prefill(
    M5TargetEngine *eng,
    const char *prefill_metal_src,
    char *err_buf,
    size_t err_cap
) {
    if (!eng || !eng->ctx || !prefill_metal_src) return -1;
    @autoreleasepool {
        if (!eng->prefill) eng->prefill = new M5PrefillState();
        if (eng->prefill->compiled) return 0;
        if (lamq_metal_compile_source(eng->ctx, "mistral5_prefill", prefill_metal_src, err_buf, err_cap) != 0) {
            return -2;
        }
        lamq_metal_save_archive(eng->ctx);
        if (!eng->prefill->init_psos(eng->ctx)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "missing required mistral5_prefill PSO");
            return -3;
        }
        return 0;
    }
}

extern "C" uint64_t m5_target_prefill_hout_ptr(const M5TargetEngine *eng) {
    if (!eng || !eng->prefill || !eng->prefill->meta_shared || eng->prefill->last_T == 0u) return 0u;
    return (uint64_t)((uintptr_t)[eng->prefill->meta_shared contents] + eng->prefill->hout_off);
}

extern "C" uint64_t m5_target_prefill_peak_bytes(const M5TargetEngine *eng) {
    return (eng && eng->prefill) ? eng->prefill->peak_bytes : 0u;
}

extern "C" void m5_target_prefill_release(M5TargetEngine *eng) {
    if (!eng || !eng->prefill) return;
    @autoreleasepool {
        eng->wait_pending_commit();
        eng->prefill->release_buffers(eng->ctx);
    }
}

void m5_target_prefill_destroy(M5TargetEngine *eng) {
    if (!eng || !eng->prefill) return;
    @autoreleasepool {
        eng->prefill->release_buffers(eng->ctx);
        delete eng->prefill;
        eng->prefill = nullptr;
    }
}

// ============================================================================
// Batched Metal 4 NAX Target Prefill (T = 1..4096, <= 512-token dense/mixer sub-tiles)
// ============================================================================

extern "C" int m5_target_prefill_chunk(
    M5TargetEngine *eng,
    uint32_t T,
    const uint32_t *token_ids,
    LamqPtrView x_bf16,
    const M5TargetRunState *run,
    LamqPtrView out_h_bf16,
    int32_t score_last,
    LamqPtrView out_last_logits_f32
) {
    if (!eng || !eng->ctx || !run || T < 1u || T > kPfMaxT) return -1;
    if (!eng->prefill || !eng->prefill->compiled) return -2;
    if (run->n_blocks != (uint32_t)eng->blocks.size()) return -1;
    if (eng->experts > kPfMaxExperts || eng->top_k > kPfMaxTopK) return -1;

    @autoreleasepool {
        eng->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        M5PrefillState *pf = eng->prefill;
        m5_set_file_residency(ctx, true);

        const uint32_t NB = run->n_blocks;
        const uint32_t D = eng->dim;
        const uint32_t H = eng->linear_heads;
        const uint32_t qkv_stride = H * 768u;
        const uint32_t tile_T = std::min(T, kPfTileT);
        const uint32_t tile_n_chunks = (tile_T + 15u) / 16u;
        const uint32_t n_routes_total = T * eng->top_k;
        const bool use_m4 = eng->use_mtl4_target;

        // Determine hot-embed gather vs caller-provided BF16 input
        bool gather_hot = (run->use_hot_embed != 0 && token_ids != nullptr && eng->hot_embed_table.buf != nil);
        if (gather_hot) {
            for (uint32_t t = 0u; t < T; ++t) {
                if (token_ids[t] >= eng->hot_embed_rows) { gather_hot = false; break; }
            }
        }
        if (!gather_hot && (!x_bf16.ptr || x_bf16.nbytes < (uint64_t)T * D * 2u)) return -2;

        // Arena binding
        const bool use_arena = (run->arena_ring_ptr != nullptr);
        FastArenaRing *arena_ring = (FastArenaRing *)run->arena_ring_ptr;
        LamqBufRef arena_slab{nil, 0, 0};
        if (use_arena) {
            if (eng->cached_arena_slab.buf == nil
                || eng->cached_arena_ptr != run->arena_slab.ptr
                || eng->cached_arena_bytes != run->arena_slab.nbytes) {
                if (eng->cached_arena_slab.buf) {
                    ctx->remove_resident_static(eng->cached_arena_slab.buf);
                    eng->cached_arena_slab = {nil, 0, 0};
                    ctx->flush_static_residency();
                }
                eng->cached_arena_slab = ctx->wrap_fresh(run->arena_slab, false);
                eng->cached_arena_ptr = run->arena_slab.ptr;
                eng->cached_arena_bytes = run->arena_slab.nbytes;
                if (eng->cached_arena_slab.buf) ctx->ensure_resident_static(eng->cached_arena_slab.buf);
            }
            arena_slab = eng->cached_arena_slab;
            if (!arena_slab.buf) return -2;
            arena_prefill_prepare(arena_ring);
        }

        // Pre-wrap dynamic cache views for all blocks
        std::vector<LamqBufRef> gdp_win(NB), gdp_st(NB);
        std::vector<LamqBufRef> dsa_k(NB), dsa_ks(NB), dsa_v(NB), dsa_vs(NB), dsa_ik(NB), dsa_iks(NB);
        bool has_unfused_gdp = false;
        bool has_dsa_block = false;
        bool has_moe_block = false;
        bool has_dense_ffn = false;
        size_t max_rot_f16_per_tok = std::max<size_t>(D, eng->lm_head.K);
        size_t max_bf12_elems = 0u;
        uint32_t max_ffn_hidden = eng->expert_hidden;

        for (uint32_t bi = 0u; bi < NB; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];
            if (!tb.is_dsa) {
                gdp_win[bi] = m5_wrap_view(ctx, run->gdp_caches[bi].window, true);
                gdp_st[bi]  = m5_wrap_view(ctx, run->gdp_caches[bi].state, true);
                if (!gdp_win[bi].buf || !gdp_st[bi].buf) return -2;
                if (tb.gdp_qkv_gate.kind == M5_LIN_NONE || tb.gdp_decay_beta.kind == M5_LIN_NONE) {
                    has_unfused_gdp = true;
                }
                acc_lin_scratch_bounds(tb.gdp_qkv_gate, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_wq, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_wk, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_wv, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_wo_gate, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_decay_beta, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_w_decay, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_w_beta, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.gdp_wo, max_rot_f16_per_tok, max_bf12_elems);
            } else {
                has_dsa_block = true;
                dsa_k[bi]   = m5_wrap_view(ctx, run->dsa_caches[bi].k, true);
                dsa_ks[bi]  = m5_wrap_view(ctx, run->dsa_caches[bi].k_scale, true);
                dsa_v[bi]   = m5_wrap_view(ctx, run->dsa_caches[bi].v, true);
                dsa_vs[bi]  = m5_wrap_view(ctx, run->dsa_caches[bi].v_scale, true);
                dsa_ik[bi]  = m5_wrap_view(ctx, run->dsa_caches[bi].ik, true);
                dsa_iks[bi] = m5_wrap_view(ctx, run->dsa_caches[bi].ik_scale, true);
                if (!dsa_k[bi].buf || !dsa_v[bi].buf || !dsa_ik[bi].buf || !dsa_iks[bi].buf) return -2;
                acc_lin_scratch_bounds(tb.dsa.wq, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.kv, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.wk, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.wv, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.wo, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.idx_wk, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dsa.idx_wq_b, max_rot_f16_per_tok, max_bf12_elems);
            }
            if (tb.ffn_kind == 1) {
                has_dense_ffn = true;
                max_ffn_hidden = std::max(max_ffn_hidden, tb.dense_w1.M);
                acc_lin_scratch_bounds(tb.dense_w1, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.dense_w2, max_rot_f16_per_tok, max_bf12_elems);
            } else if (tb.ffn_kind == 2) {
                has_moe_block = true;
                max_ffn_hidden = std::max(max_ffn_hidden, tb.sh_w1.M);
                acc_lin_scratch_bounds(tb.gate, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.down_proj, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.up_proj, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.sh_w1, max_rot_f16_per_tok, max_bf12_elems);
                acc_lin_scratch_bounds(tb.sh_w2, max_rot_f16_per_tok, max_bf12_elems);
            }
        }

        // Optional last-token logits output buffer
        const bool do_score_last = (score_last != 0 && out_last_logits_f32.ptr != 0 && eng->lm_head.kind != M5_LIN_NONE);
        LamqBufRef b_logits_out{nil, 0, 0};
        if (do_score_last) {
            b_logits_out = ctx->wrap_fresh(out_last_logits_f32, use_m4);
            if (!b_logits_out.buf) return -2;
        }
        struct ScopedDynCleanup {
            LamqMetalContext *c = nullptr;
            id<MTLBuffer> b = nil;
            ~ScopedDynCleanup() { if (c && b) c->remove_resident_dynamic(b); }
        } logits_cleanup{use_m4 ? ctx : nullptr, b_logits_out.buf};

        // --------------------------------------------------------------------
        // Layout aliased transient private workspace (strictly bounded <= 380 MiB @ T=4096!)
        // --------------------------------------------------------------------
        size_t off = 0;
        auto alloc_at = [](size_t &cur, size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(cur, 256u);
            cur = r + bytes;
            return r;
        };

        // Persistent region across each block (buf_a / buf_b / lat are strictly lifetime-aliased)
        NSUInteger streams_off   = alloc_at(off, (size_t)T * eng->streams * D * 2u);
        NSUInteger buf_a_off     = alloc_at(off, (size_t)T * D * 2u);
        NSUInteger buf_b_off     = alloc_at(off, (size_t)T * D * 2u);
        const NSUInteger x_mix_off   = buf_a_off;
        const NSUInteger mix_out_off = buf_b_off;
        const NSUInteger sc_off      = buf_a_off;
        const NSUInteger ffn_x_off   = buf_a_off;
        const NSUInteger sh_out_off  = buf_b_off;
        const NSUInteger routed_off  = buf_a_off;

        NSUInteger wts_off       = has_moe_block ? alloc_at(off, (size_t)n_routes_total * sizeof(float)) : 0u;
        NSUInteger lat_off       = has_moe_block ? alloc_at(off, (size_t)T * eng->latent * 2u) : 0u;
        const NSUInteger moe_z_off = lat_off; // lat dies after qrot768; moe_z lives only during wsum -> up_proj
        NSUInteger z1_off        = has_moe_block ? alloc_at(off, (size_t)T * eng->latent * 2u) : 0u;
        NSUInteger moe_out_off   = has_moe_block ? alloc_at(off, (size_t)n_routes_total * eng->latent * 2u) : 0u;
        size_t rot_bytes         = std::max((size_t)tile_T * max_rot_f16_per_tok * 2u, (size_t)std::max(D, eng->lm_head.K) * 4u);
        NSUInteger rot_off       = alloc_at(off, rot_bytes);
        NSUInteger bf12_slab_off = (max_bf12_elems > 0u) ? alloc_at(off, max_bf12_elems * 2u) : 0u;

        const size_t phase_base = lamq_align_up(off, 256u);
        size_t phase_max_end = phase_base;

        // Phase A: Router gate logits (sized for tile_T <= 512)
        size_t cur_a = phase_base;
        NSUInteger gate_lg_off = has_moe_block ? alloc_at(cur_a, (size_t)tile_T * eng->experts * sizeof(float)) : phase_base;
        phase_max_end = std::max(phase_max_end, cur_a);

        // Phase B: GDP Mixer (sized for tile_T <= 512)
        size_t cur_b = phase_base;
        NSUInteger qkvg_off = alloc_at(cur_b, (size_t)tile_T * qkv_stride * 2u);
        NSUInteger db_off   = alloc_at(cur_b, (size_t)tile_T * 4u * H * 2u);
        NSUInteger gdp_R_off = alloc_at(cur_b, (size_t)H * tile_n_chunks * 64u * 128u * 2u);
        NSUInteger gdp_T_off = alloc_at(cur_b, (size_t)H * tile_n_chunks * 64u * 64u * 4u);
        NSUInteger gdp_f_off = alloc_at(cur_b, (size_t)H * tile_n_chunks * 64u * 4u * 4u);
        NSUInteger gdp_y_off = alloc_at(cur_b, (size_t)tile_T * H * 64u * 2u);
        NSUInteger gdp_z_off = alloc_at(cur_b, (size_t)tile_T * H * 64u * 2u);
        NSUInteger tmp_q_off = 0u, tmp_k_off = 0u, tmp_v_off = 0u, tmp_g_off = 0u, tmp_dec_off = 0u, tmp_bet_off = 0u;
        if (has_unfused_gdp) {
            tmp_q_off   = alloc_at(cur_b, (size_t)tile_T * H * 128u * 2u);
            tmp_k_off   = alloc_at(cur_b, (size_t)tile_T * 3u * H * 128u * 2u);
            tmp_v_off   = alloc_at(cur_b, (size_t)tile_T * 3u * H * 64u * 2u);
            tmp_g_off   = alloc_at(cur_b, (size_t)tile_T * H * 64u * 2u);
            tmp_dec_off = alloc_at(cur_b, (size_t)tile_T * H * 2u);
            tmp_bet_off = alloc_at(cur_b, (size_t)tile_T * 3u * H * 2u);
        }
        phase_max_end = std::max(phase_max_end, cur_b);

        // Phase C: DSA Mixer (per-token buffers sized for tile_T <= 512; key-block metadata for max_n_keys)
        const uint32_t max_n_keys = run->pos + T;
        const bool dsa_any_sparse = has_dsa_block && (max_n_keys > eng->index_topk);
        const uint32_t max_n_blks = (max_n_keys + 31u) / 32u;
        const uint32_t eq_cap = dsa_any_sparse ? std::min(std::max(max_n_keys, 2048u), 16384u) : 0u;
        size_t cur_c = phase_base;
        NSUInteger dsa_q_off = 0u, dsa_kv_off = 0u, dsa_ik_raw_off = 0u, dsa_ik_nrm_off = 0u, dsa_mqa_out_off = 0u;
        NSUInteger dsa_iq_in_off = 0u, dsa_iq_off = 0u, dsa_iw_off = 0u, dsa_idx_ids_off = 0u;
        NSUInteger idx_hist_off = 0u, idx_blkmax_off = 0u, idx_meta_off = 0u, idx_cnt_off = 0u;
        NSUInteger idx_gt_off = 0u, idx_eqk_off = 0u, idx_eqi_off = 0u;
        if (has_dsa_block) {
            dsa_q_off       = alloc_at(cur_c, (size_t)tile_T * eng->heads * eng->head_dim * 2u);
            dsa_kv_off      = alloc_at(cur_c, (size_t)tile_T * 2u * eng->head_dim * 2u);
            dsa_ik_raw_off  = alloc_at(cur_c, (size_t)tile_T * eng->index_dim * 2u);
            dsa_ik_nrm_off  = alloc_at(cur_c, (size_t)tile_T * eng->index_dim * 2u);
            dsa_mqa_out_off = alloc_at(cur_c, (size_t)tile_T * eng->heads * eng->head_dim * 2u);
            if (dsa_any_sparse) {
                dsa_iq_in_off   = alloc_at(cur_c, (size_t)tile_T * D * 2u);
                dsa_iq_off      = alloc_at(cur_c, (size_t)tile_T * eng->index_heads * eng->index_dim * 2u);
                dsa_iw_off      = alloc_at(cur_c, (size_t)tile_T * eng->index_heads * sizeof(float));
                dsa_idx_ids_off = alloc_at(cur_c, (size_t)tile_T * eng->index_topk * sizeof(uint32_t));
                const uint32_t sub_t = std::min(tile_T, kPfIdxSubT);
                idx_hist_off    = alloc_at(cur_c, (size_t)sub_t * 2048u * sizeof(uint32_t));
                idx_blkmax_off  = alloc_at(cur_c, (size_t)sub_t * max_n_blks * sizeof(uint16_t));
                idx_meta_off    = alloc_at(cur_c, (size_t)sub_t * 4u * sizeof(uint32_t));
                idx_cnt_off     = alloc_at(cur_c, (size_t)sub_t * 2u * sizeof(uint32_t));
                idx_gt_off      = alloc_at(cur_c, (size_t)sub_t * eng->index_topk * sizeof(uint32_t));
                idx_eqk_off     = alloc_at(cur_c, (size_t)sub_t * eq_cap * sizeof(uint32_t));
                idx_eqi_off     = alloc_at(cur_c, (size_t)sub_t * eq_cap * sizeof(uint32_t));
            }
        }
        phase_max_end = std::max(phase_max_end, cur_c);

        // Phase D: Dense or Shared FFN intermediate (sized for tile_T <= 512)
        size_t cur_d = phase_base;
        NSUInteger ffn_mid_off = (has_dense_ffn || has_moe_block)
            ? alloc_at(cur_d, (size_t)tile_T * max_ffn_hidden * 2u)
            : phase_base;
        phase_max_end = std::max(phase_max_end, cur_d);

        // Phase E: Bounded MoE sub-batch scratch (<= 1024 routes -> constant 17.5 MiB!)
        size_t cur_e = phase_base;
        NSUInteger z1_packed_off = 0u, moe_h_off = 0u, z2_off = 0u;
        if (has_moe_block) {
            const uint32_t sub_routes_cap = std::min(n_routes_total, kPfMaxGpuRoutes);
            z1_packed_off = alloc_at(cur_e, (size_t)sub_routes_cap * eng->latent * 2u);
            moe_h_off     = alloc_at(cur_e, (size_t)sub_routes_cap * eng->expert_hidden * 2u);
            z2_off        = alloc_at(cur_e, (size_t)sub_routes_cap * eng->expert_hidden * 2u);
        }
        phase_max_end = std::max(phase_max_end, cur_e);

        // Staging cap for double-buffered file-backed MoE streaming (16/24/32 MiB)
        const size_t staging_need = (use_arena && has_moe_block)
            ? ((T <= 256u) ? (16u << 20) : ((T <= 512u) ? (24u << 20) : (32u << 20)))
            : 0u;

        if (!pf->ensure_buffers(ctx, phase_max_end, staging_need, T, D, !gather_hot)) return -3;
        pf->last_T = T;

        id<MTLBuffer> priv = pf->priv_buf;
        id<MTLBuffer> meta_buf = pf->meta_shared;
        uint8_t *meta_base = (uint8_t *)[meta_buf contents];

        if (gather_hot) {
            memcpy(meta_base + pf->tok_ids_off, token_ids, (size_t)T * sizeof(uint32_t));
        } else {
            memcpy(meta_base + pf->x_in_off, (const void *)(uintptr_t)x_bf16.ptr, (size_t)T * D * 2u);
        }

        // --------------------------------------------------------------------
        // Pipelined Command Buffer Ring (Metal 4 ring or Metal 3 fallback)
        // --------------------------------------------------------------------
        struct CbHandle {
            id<MTLCommandBuffer> cb3 = nil;
            uint64_t sig4 = 0;
            bool valid() const { return cb3 != nil || sig4 != 0; }
        };

        uint32_t m4_slot = 0u;
        uint64_t m4_completed_sig = 0u;
        id<MTLCommandBuffer> cur_cb3 = nil;
        id<MTLComputeCommandEncoder> raw_enc3 = nil;
        M5Enc enc{};
        enc.concurrent = true;

        auto open_m4_slot = [&](uint32_t slot, bool queue_barrier) -> bool {
            if (@available(macOS 26.0, *)) {
                uint64_t prev_sig = eng->m4_slot_sig[slot];
                if (prev_sig > m4_completed_sig) {
                    if ([ctx->sync_event signaledValue] < prev_sig) {
                        [ctx->sync_event waitUntilSignaledValue:prev_sig timeoutMS:60000];
                    }
                    m4_completed_sig = std::max(m4_completed_sig, prev_sig);
                }
                id<MTL4CommandAllocator> a4 = (id<MTL4CommandAllocator>)eng->m4_allocs[slot];
                id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)eng->m4_cbs[slot];
                id<MTL4ArgumentTable> argt = (id<MTL4ArgumentTable>)eng->m4_argts[slot];
                [a4 reset];
                [cb4 beginCommandBufferWithAllocator:a4];
                id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                if (!e4) { [cb4 endCommandBuffer]; return false; }
                [e4 setArgumentTable:argt];
                if (queue_barrier) {
                    [e4 barrierAfterQueueStages:MTLStageDispatch
                                   beforeStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
                }
                enc.ctx4 = ctx;
                enc.enc4 = e4;
                enc.argt4 = argt;
                enc.cur_pso = nil;
                return true;
            }
            return false;
        };

        if (use_m4) {
            ctx->reset_uniforms();
            ctx->commit_residency_sets();
            if (!open_m4_slot(m4_slot, false)) return -5;
        } else {
            cur_cb3 = [ctx->queue commandBufferWithUnretainedReferences];
            raw_enc3 = [cur_cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            enc.enc3 = raw_enc3;
            enc.cur_pso = nil;
        }

        auto wait_cb = [&](CbHandle h) -> bool {
            if (!h.valid()) return true;
            if (use_m4) {
                if (h.sig4 <= m4_completed_sig) return true;
                if ([ctx->sync_event signaledValue] >= h.sig4) {
                    m4_completed_sig = std::max(m4_completed_sig, h.sig4);
                    return true;
                }
                BOOL ok = [ctx->sync_event waitUntilSignaledValue:h.sig4 timeoutMS:60000];
                if (ok) m4_completed_sig = std::max(m4_completed_sig, h.sig4);
                return ok != NO;
            }
            [h.cb3 waitUntilCompleted];
            return [h.cb3 status] == MTLCommandBufferStatusCompleted;
        };

        auto commit_current_cb = [&](bool reopen_next = true) -> CbHandle {
            if (use_m4) {
                if (@available(macOS 26.0, *)) {
                    ctx->commit_residency_sets();
                    [(id<MTL4ComputeCommandEncoder>)enc.enc4 endEncoding];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)eng->m4_cbs[m4_slot];
                    [cb4 endCommandBuffer];
                    id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)ctx->queue4_obj;
                    id<MTL4CommandBuffer> arr[1] = {cb4};
                    [q4 commit:arr count:1];
                    uint64_t sig = ++ctx->sync_val;
                    [q4 signalEvent:ctx->sync_event value:sig];
                    eng->m4_slot_sig[m4_slot] = sig;
                    m4_slot = (m4_slot + 1u) % M5TargetEngine::kM4RingN;
                    if (reopen_next) open_m4_slot(m4_slot, true);
                    return CbHandle{nil, sig};
                }
            }
            [raw_enc3 endEncoding];
            [cur_cb3 commit];
            id<MTLCommandBuffer> committed = cur_cb3;
            if (reopen_next) {
                cur_cb3 = [ctx->queue commandBufferWithUnretainedReferences];
                raw_enc3 = [cur_cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                enc.enc3 = raw_enc3;
                enc.cur_pso = nil;
            } else {
                cur_cb3 = nil;
                raw_enc3 = nil;
            }
            return CbHandle{committed, 0};
        };

        // Track descriptor slots & staging buffers used in current open CB
        CbHandle desc_slot_cb[kPfMoeDescSlots]{};
        uint32_t next_desc_slot = 0u;
        std::vector<uint32_t> cb_used_desc_slots;
        cb_used_desc_slots.reserve(kPfMoeDescSlots);
        CbHandle stage_cb[2]{};

        auto commit_and_mark_slots = [&](bool reopen_next = true) -> CbHandle {
            CbHandle h = commit_current_cb(reopen_next);
            for (uint32_t s : cb_used_desc_slots) desc_slot_cb[s] = h;
            cb_used_desc_slots.clear();
            return h;
        };

        // --------------------------------------------------------------------
        // Helper: Sub-Tiled Batched GDP Mixer (x_mix_off -> mix_out_off in <= 512-tok slices)
        // --------------------------------------------------------------------
        auto enc_pf_gdp_mixer_tile = [&](uint32_t bi, const TargetBlock &tb, uint32_t cur_T, NSUInteger cur_x_off, NSUInteger cur_y_off) {
            const uint32_t cur_n_chunks = (cur_T + 15u) / 16u;
            if (tb.gdp_qkv_gate.kind != M5_LIN_NONE) {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_qkv_gate, priv, cur_x_off, priv, qkvg_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
            } else {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_wq, priv, cur_x_off, priv, tmp_q_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_wk, priv, cur_x_off, priv, tmp_k_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_wv, priv, cur_x_off, priv, tmp_v_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_wo_gate, priv, cur_x_off, priv, tmp_g_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                M5Pack4Params pp{cur_T, H * 128u, 3u * H * 128u, 3u * H * 64u, H * 64u};
                uint32_t n_el = cur_T * qkv_stride;
                enc.set_pso(eng->ps.p_pack4);
                enc.set_buf(0, priv, tmp_q_off);
                enc.set_buf(1, priv, tmp_k_off);
                enc.set_buf(2, priv, tmp_v_off);
                enc.set_buf(3, priv, tmp_g_off);
                enc.set_buf(4, priv, qkvg_off);
                enc.set_bytes(5, &pp, sizeof(pp));
                enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }

            if (tb.gdp_decay_beta.kind != M5_LIN_NONE) {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_decay_beta, priv, cur_x_off, priv, db_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
            } else {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_w_decay, priv, cur_x_off, priv, tmp_dec_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_w_beta, priv, cur_x_off, priv, tmp_bet_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                M5Pack2Params pp{cur_T, H, 3u * H};
                uint32_t n_el = cur_T * 4u * H;
                enc.set_pso(eng->ps.p_pack2);
                enc.set_buf(0, priv, tmp_dec_off);
                enc.set_buf(1, priv, tmp_bet_off);
                enc.set_buf(2, priv, db_off);
                enc.set_bytes(3, &pp, sizeof(pp));
                enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }

            M5PfGdpParams gp{cur_T, H, qkv_stride, cur_n_chunks};
            // 1. In-place causal depthwise conv1d + SiLU + exact window carry-over
            {
                uint32_t n_vec4 = (H * 704u) / 4u;
                enc.set_pso(pf->p_gdp_conv1d);
                enc.set_buf(0, priv, qkvg_off);
                enc.set_buf(1, gdp_win[bi]);
                enc.set_buf(2, tb.gdp_conv);
                enc.set_bytes(3, &gp, sizeof(gp));
                enc.dispatch(MTLSizeMake((n_vec4 + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }
            // 2. NAX B=16 Stage 1 (Gram + Block-Schur inverse + packed R + factors)
            {
                enc.set_pso(pf->p_gdp_s1);
                enc.set_buf(0, priv, qkvg_off);
                enc.set_buf(1, priv, db_off);
                enc.set_buf(2, tb.gdp_a_log);
                enc.set_buf(3, tb.gdp_dt_bias);
                enc.set_buf(4, priv, gdp_R_off);
                enc.set_buf(5, priv, gdp_T_off);
                enc.set_buf(6, priv, gdp_f_off);
                enc.set_bytes(7, &gp, sizeof(gp));
                enc.dispatch(MTLSizeMake(cur_n_chunks, H, 1), MTLSizeMake(128, 1, 1));
                enc.barrier();
            }
            // 3. NAX B=16 Stage 2 (2-slice BF16 EFT state recurrence in-place -> gdp_y)
            {
                enc.set_pso(pf->p_gdp_s2);
                enc.set_buf(0, priv, gdp_R_off);
                enc.set_buf(1, priv, qkvg_off);
                enc.set_buf(2, priv, gdp_T_off);
                enc.set_buf(3, priv, gdp_f_off);
                enc.set_buf(4, gdp_st[bi]);
                enc.set_buf(5, priv, gdp_y_off);
                enc.set_bytes(6, &gp, sizeof(gp));
                enc.dispatch(MTLSizeMake(2u * H, 1, 1), MTLSizeMake(128, 1, 1));
                enc.barrier();
            }
            // 4. Fused post-stage gate SiLU + per-head RMSNorm -> gdp_z
            {
                uint32_t th_tgs = (cur_T * H + 3u) / 4u;
                enc.set_pso(pf->p_gdp_post);
                enc.set_buf(0, priv, gdp_y_off);
                enc.set_buf(1, priv, qkvg_off);
                enc.set_buf(2, tb.gdp_o_norm);
                enc.set_buf(3, priv, gdp_z_off);
                enc.set_bytes(4, &gp, sizeof(gp));
                enc.dispatch(MTLSizeMake(th_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                enc.barrier();
            }
            // 5. Output projection gdp_wo -> cur_y_off
            enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, tb.gdp_wo, priv, gdp_z_off, priv, cur_y_off, priv, rot_off, bf12_slab_off);
        };

        auto enc_pf_gdp_mixer = [&](uint32_t bi, const TargetBlock &tb) {
            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                const NSUInteger row_off = (NSUInteger)t0 * D * 2u;
                enc_pf_gdp_mixer_tile(bi, tb, ct, x_mix_off + row_off, mix_out_off + row_off);
                if (t0 + ct < T) enc.barrier();
            }
        };

        // --------------------------------------------------------------------
        // Helper: Sub-Tiled Batched DSA Mixer (x_mix_off -> mix_out_off in <= 512-tok slices)
        // --------------------------------------------------------------------
        auto enc_pf_dsa_mixer_tile = [&](uint32_t bi, const TargetBlock &tb, uint32_t cur_pos, uint32_t cur_T, NSUInteger cur_x_off, NSUInteger cur_y_off) {
            const DsaWeights &dw = tb.dsa;
            // 1. Q, K/V, idx_wk projections
            enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.wq, priv, cur_x_off, priv, dsa_q_off, priv, rot_off, bf12_slab_off);
            enc.barrier();
            if (dw.kv.kind != M5_LIN_NONE) {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.kv, priv, cur_x_off, priv, dsa_kv_off, priv, rot_off, bf12_slab_off);
            } else {
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.wk, priv, cur_x_off, priv, dsa_kv_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.wv, priv, cur_x_off, priv, dsa_kv_off + (NSUInteger)cur_T * eng->head_dim * 2u, priv, rot_off, bf12_slab_off);
            }
            enc.barrier();
            enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.idx_wk, priv, cur_x_off, priv, dsa_ik_raw_off, priv, rot_off, bf12_slab_off);
            enc.barrier();

            // 2. Append K/V (FP8 or BF16) + LayerNorm(idx_k) + Append ik (FP8) at cur_pos
            if (dw.kv.kind != M5_LIN_NONE) {
                M5AppendParams pk{cur_T, eng->head_dim, cur_pos, 2u * eng->head_dim, 0u};
                M5AppendParams pv{cur_T, eng->head_dim, cur_pos, 2u * eng->head_dim, eng->head_dim};
                if (eng->fp8_kv) {
                    enc.set_pso(eng->ps.p_pack_fp8_append);
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_k[bi]); enc.set_buf(2, dsa_ks[bi]);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_v[bi]); enc.set_buf(2, dsa_vs[bi]);
                    enc.set_bytes(3, &pv, sizeof(pv));
                    enc.dispatch(MTLSizeMake(cur_T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    enc.set_pso(eng->ps.p_bf16_append);
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_k[bi]); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_v[bi]); enc.set_bytes(2, &pv, sizeof(pv));
                    enc.dispatch(MTLSizeMake(cur_T, 1, 1), MTLSizeMake(256, 1, 1));
                }
            } else {
                M5AppendParams pk{cur_T, eng->head_dim, cur_pos, eng->head_dim, 0u};
                if (eng->fp8_kv) {
                    enc.set_pso(eng->ps.p_pack_fp8_append);
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_k[bi]); enc.set_buf(2, dsa_ks[bi]);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                    enc.set_buf(0, priv, dsa_kv_off + (NSUInteger)cur_T * eng->head_dim * 2u);
                    enc.set_buf(1, dsa_v[bi]); enc.set_buf(2, dsa_vs[bi]);
                    enc.set_bytes(3, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    enc.set_pso(eng->ps.p_bf16_append);
                    enc.set_buf(0, priv, dsa_kv_off); enc.set_buf(1, dsa_k[bi]); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.set_buf(0, priv, dsa_kv_off + (NSUInteger)cur_T * eng->head_dim * 2u);
                    enc.set_buf(1, dsa_v[bi]); enc.set_bytes(2, &pk, sizeof(pk));
                    enc.dispatch(MTLSizeMake(cur_T, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            m5_enc_layernorm(enc, eng->ps, cur_T, eng->index_dim, eng->index_eps, priv, dsa_ik_raw_off, dw.idx_kn_w, dw.idx_kn_b, priv, dsa_ik_nrm_off);
            enc.barrier();

            {
                M5AppendParams pik{cur_T, eng->index_dim, cur_pos, eng->index_dim, 0u};
                enc.set_pso(eng->ps.p_pack_fp8_append);
                enc.set_buf(0, priv, dsa_ik_nrm_off);
                enc.set_buf(1, dsa_ik[bi]);
                enc.set_buf(2, dsa_iks[bi]);
                enc.set_bytes(3, &pik, sizeof(pik));
                enc.dispatch(MTLSizeMake(cur_T * (eng->index_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
            }
            enc.barrier();

            // 3. Optional Sparse Top-K Indexer (ONLY for rows with end = cur_pos + row + 1 > index_topk!)
            const uint32_t cur_n_keys = cur_pos + cur_T;
            const bool is_sparse = (cur_n_keys > eng->index_topk);
            if (is_sparse) {
                const uint32_t t_sp0 = (cur_pos >= eng->index_topk) ? 0u : (eng->index_topk - cur_pos);
                const uint32_t T_sp = cur_T - t_sp0;
                const NSUInteger x_sp_off = cur_x_off + (NSUInteger)t_sp0 * D * 2u;

                m5_enc_layernorm(enc, eng->ps, T_sp, D, eng->index_eps, priv, x_sp_off, dw.idx_qn_w, dw.idx_qn_b, priv, dsa_iq_in_off);
                {
                    WrappedLin wp{};
                    wp.kind = M5_LIN_BF16;
                    wp.M = eng->index_heads;
                    wp.K = D;
                    wp.b0 = dw.idx_weights_proj;
                    float w_scale = 1.0f / std::sqrt((float)(eng->index_dim * eng->index_heads));
                    enc_pf_linear_f32(enc, eng->ps, pf, T_sp, wp, priv, x_sp_off, priv, dsa_iw_off, priv, rot_off, bf12_slab_off, w_scale);
                }
                enc.barrier();

                enc_pf_linear_bf16(enc, eng->ps, pf, T_sp, dw.idx_wq_b, priv, dsa_iq_in_off, priv, dsa_iq_off, priv, rot_off, bf12_slab_off);
                enc.barrier();

                enc.set_pso(eng->ps.p_fp8_round_128);
                enc.set_buf(0, priv, dsa_iq_off);
                enc.dispatch(MTLSizeMake(T_sp * eng->index_heads, 1, 1), MTLSizeMake(32, 1, 1));
                enc.barrier();

                const uint32_t k_pad = next_pow2_u32(eng->index_topk);
                for (uint32_t s0 = 0u; s0 < T_sp; s0 += kPfIdxSubT) {
                    const uint32_t sc = std::min(kPfIdxSubT, T_sp - s0);
                    const uint32_t sub_pos0 = cur_pos + t_sp0 + s0;
                    const uint32_t sub_n_keys = sub_pos0 + sc;
                    const uint32_t sub_n_blks = (sub_n_keys + 31u) / 32u;
                    M5PfIdxParams ip{sub_pos0, sc, sub_n_keys, sub_n_blks, eng->index_topk, k_pad, eq_cap, 0u};

                    const NSUInteger sub_iq_off  = dsa_iq_off + (NSUInteger)s0 * eng->index_heads * eng->index_dim * 2u;
                    const NSUInteger sub_iw_off  = dsa_iw_off + (NSUInteger)s0 * eng->index_heads * sizeof(float);
                    const NSUInteger sub_ids_off = dsa_idx_ids_off + (NSUInteger)(t_sp0 + s0) * eng->index_topk * sizeof(uint32_t);

                    // Zero hist + counters
                    {
                        uint32_t n_hist = sc * 2048u;
                        uint32_t n_cnt = sc * 2u;
                        enc.set_pso(pf->p_zero_u32);
                        enc.set_buf(0, priv, idx_hist_off);
                        enc.set_bytes(1, &n_hist, sizeof(n_hist));
                        enc.dispatch(MTLSizeMake((n_hist + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                        enc.set_buf(0, priv, idx_cnt_off);
                        enc.set_bytes(1, &n_cnt, sizeof(n_cnt));
                        enc.dispatch(MTLSizeMake((n_cnt + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                        enc.barrier();
                    }
                    // Pass 1: NAX score -> 11-bit hist + blk_max
                    {
                        enc.set_pso(pf->p_idx_hist);
                        enc.set_buf(0, priv, sub_iq_off);
                        enc.set_buf(1, dsa_ik[bi]);
                        enc.set_buf(2, dsa_iks[bi]);
                        enc.set_buf(3, priv, sub_iw_off);
                        enc.set_buf(4, priv, idx_hist_off);
                        enc.set_buf(5, priv, idx_blkmax_off);
                        enc.set_bytes(6, &ip, sizeof(ip));
                        enc.dispatch(MTLSizeMake(sub_n_blks, 1, 1), MTLSizeMake(128, 1, 1));
                        enc.barrier();
                    }
                    // Pass 2: exact 11-bit threshold bin
                    {
                        enc.set_pso(pf->p_idx_thresh);
                        enc.set_buf(0, priv, idx_hist_off);
                        enc.set_buf(1, priv, idx_meta_off);
                        enc.set_bytes(2, &ip, sizeof(ip));
                        enc.dispatch(MTLSizeMake(1, sc, 1), MTLSizeMake(256, 1, 1));
                        enc.barrier();
                    }
                    // Pass 3: pruned NAX gather gt_ids + pivot eq_keys/eq_ids
                    {
                        enc.set_pso(pf->p_idx_gather);
                        enc.set_buf(0, priv, sub_iq_off);
                        enc.set_buf(1, dsa_ik[bi]);
                        enc.set_buf(2, dsa_iks[bi]);
                        enc.set_buf(3, priv, sub_iw_off);
                        enc.set_buf(4, priv, idx_blkmax_off);
                        enc.set_buf(5, priv, idx_meta_off);
                        enc.set_buf(6, priv, idx_gt_off);
                        enc.set_buf(7, priv, idx_eqk_off);
                        enc.set_buf(8, priv, idx_eqi_off);
                        enc.set_buf(9, priv, idx_cnt_off);
                        enc.set_bytes(10, &ip, sizeof(ip));
                        enc.dispatch(MTLSizeMake(sub_n_blks, 1, 1), MTLSizeMake(128, 1, 1));
                        enc.barrier();
                    }
                    // Pass 4: exact 3x7-bit radix finish + deterministic bitonic sort -> sub_ids_off
                    {
                        enc.set_pso(pf->p_idx_final);
                        enc.set_buf(0, priv, idx_meta_off);
                        enc.set_buf(1, priv, idx_gt_off);
                        enc.set_buf(2, priv, idx_eqk_off);
                        enc.set_buf(3, priv, idx_eqi_off);
                        enc.set_buf(4, priv, sub_ids_off);
                        enc.set_bytes(5, &ip, sizeof(ip));
                        enc.dispatch(MTLSizeMake(1, sc, 1), MTLSizeMake(256, 1, 1));
                        enc.barrier();
                    }
                }
            }

            // 4. NAX BK=64 Shared-KV 16-Head MQA (FP8 or BF16, Dense or Sparse)
            {
                M5PfMqaParams mp{cur_pos, cur_T, eng->index_topk, is_sparse ? 1u : 0u};
                enc.set_pso(eng->fp8_kv ? pf->p_mqa_fp8 : pf->p_mqa_bf16);
                enc.set_buf(0, priv, dsa_q_off);
                enc.set_buf(1, dsa_k[bi]);
                enc.set_buf(2, eng->fp8_kv ? dsa_ks[bi] : dsa_k[bi]);
                enc.set_buf(3, dsa_v[bi]);
                enc.set_buf(4, eng->fp8_kv ? dsa_vs[bi] : dsa_v[bi]);
                enc.set_buf(5, priv, is_sparse ? dsa_idx_ids_off : dsa_q_off);
                enc.set_buf(6, priv, dsa_mqa_out_off);
                enc.set_bytes(7, &mp, sizeof(mp));
                enc.dispatch(MTLSizeMake(cur_T, 1, 1), MTLSizeMake(128, 1, 1));
                enc.barrier();
            }

            // 5. Output projection wo -> cur_y_off
            enc_pf_linear_bf16(enc, eng->ps, pf, cur_T, dw.wo, priv, dsa_mqa_out_off, priv, cur_y_off, priv, rot_off, bf12_slab_off);
        };

        auto enc_pf_dsa_mixer = [&](uint32_t bi, const TargetBlock &tb) {
            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                const NSUInteger row_off = (NSUInteger)t0 * D * 2u;
                enc_pf_dsa_mixer_tile(bi, tb, run->pos + t0, ct, x_mix_off + row_off, mix_out_off + row_off);
                if (t0 + ct < T) enc.barrier();
            }
        };

        // --------------------------------------------------------------------
        // Helper: Sub-Tiled Dense/Shared FFN (w1 -> clamped_relu2 -> w2 in <= 512-tok slices)
        // --------------------------------------------------------------------
        auto enc_pf_ffn_tiled = [&](const WrappedLin &w1, const WrappedLin &w2, NSUInteger x_in_off, NSUInteger y_out_off) {
            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                const NSUInteger row_off = (NSUInteger)t0 * D * 2u;
                enc_pf_linear_bf16(enc, eng->ps, pf, ct, w1, priv, x_in_off + row_off, priv, ffn_mid_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                {
                    uint32_t n_el = ct * w1.M;
                    enc.set_pso(eng->ps.p_clamped_relu2);
                    enc.set_buf(0, priv, ffn_mid_off);
                    enc.set_buf(1, priv, ffn_mid_off);
                    enc.set_bytes(2, &n_el, sizeof(n_el));
                    enc.dispatch(MTLSizeMake((n_el + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                }
                enc_pf_linear_bf16(enc, eng->ps, pf, ct, w2, priv, ffn_mid_off, priv, y_out_off + row_off, priv, rot_off, bf12_slab_off);
                if (t0 + ct < T) enc.barrier();
            }
        };

        // --------------------------------------------------------------------
        // Helper: Encode shortcut read_norm (optional) + sub-tiled router gate + top10
        // --------------------------------------------------------------------
        auto enc_pf_moe_gate = [&](uint32_t mbi, bool read_sc) {
            const TargetBlock &mb = eng->blocks[mbi];
            if (read_sc) {
                enc.set_pso(eng->ps.p_read_norm);
                enc.set_buf(0, priv, streams_off);
                enc.set_buf(1, mb.sc_reader);
                enc.set_buf(2, mb.sc_pre_norm);
                enc.set_buf(3, priv, sc_off);
                enc.set_bytes(4, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }
            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                enc_pf_linear_f32(enc, eng->ps, pf, ct, mb.gate, priv, sc_off + (NSUInteger)t0 * D * 2u, priv, gate_lg_off, priv, rot_off, bf12_slab_off);
                enc.barrier();
                enc.set_pso(eng->ps.p_route_512);
                enc.set_buf(0, priv, gate_lg_off);
                enc.set_buf(1, mb.router_biases);
                enc.set_buf(2, meta_buf, pf->router_ids_off + (NSUInteger)t0 * eng->top_k * sizeof(uint32_t));
                enc.set_buf(3, priv, wts_off + (NSUInteger)t0 * eng->top_k * sizeof(float));
                enc.dispatch(MTLSizeMake(ct, 1, 1), MTLSizeMake(32, 1, 1));
                if (t0 + ct < T) enc.barrier();
            }
        };

        // --------------------------------------------------------------------
        // Helper: Encode MoE GPU sub-batches (each <= 1024 routes) for an expert group
        // --------------------------------------------------------------------
        struct MoeExpertRun {
            uint32_t block_off; // block offset (= byte_off / 16) inside `slab_buf + slab_off`
            uint8_t  rate;
            uint32_t act_idx;   // index into active_experts / expert_out_off / expert_tok_ids
        };

        // Reusable CPU scratch buffers for per-block MoE grouping & streaming
        std::vector<uint32_t> exp_counts(eng->experts);
        std::vector<uint32_t> exp_to_act(eng->experts);
        std::vector<uint32_t> active_experts;
        std::vector<uint32_t> active_counts;
        std::vector<uint32_t> active_out_off;
        std::vector<uint32_t> exp_cursor;
        std::vector<uint32_t> grouped_tok_ids(n_routes_total);
        active_experts.reserve(eng->experts);
        active_counts.reserve(eng->experts);
        active_out_off.reserve(eng->experts);
        exp_cursor.reserve(eng->experts);

        std::vector<uint32_t> hit_indices(eng->experts), hit_blocks(eng->experts);
        std::vector<uint8_t>  hit_rates(eng->experts);
        std::vector<uint32_t> miss_indices(eng->experts);
        std::vector<int64_t>  miss_file_offs(eng->experts);
        std::vector<uint32_t> miss_sizes(eng->experts);
        std::vector<uint8_t>  miss_rates(eng->experts);
        std::vector<MoeExpertRun> gpu_group;
        gpu_group.reserve(eng->experts);

        auto enc_pf_moe_expert_group = [&](
            id<MTLBuffer> slab_buf,
            NSUInteger slab_off,
            const std::vector<MoeExpertRun> &runs
        ) -> bool {
            if (runs.empty()) return true;
            size_t idx = 0;
            uint32_t run_pos = 0u;
            while (idx < runs.size()) {
                // Flush current CB before reusing any descriptor slot already consumed in this CB!
                if (cb_used_desc_slots.size() >= kPfMoeDescSlots) {
                    commit_and_mark_slots(true);
                }
                uint32_t dslot = (next_desc_slot++) % kPfMoeDescSlots;
                if (desc_slot_cb[dslot].valid()) {
                    if (!wait_cb(desc_slot_cb[dslot])) return false;
                    desc_slot_cb[dslot] = {};
                }
                cb_used_desc_slots.push_back(dslot);

                NSUInteger slot_byte_off = pf->desc_slots_off + (NSUInteger)dslot * sizeof(PfMoeDescSlot);
                PfMoeDescSlot *ds = (PfMoeDescSlot *)(meta_base + slot_byte_off);

                uint32_t n_u = 0u;
                uint32_t sub_routes = 0u;
                uint32_t n_t16 = 0u;
                uint32_t n_t64 = 0u;

                while (idx < runs.size()) {
                    const MoeExpertRun &er = runs[idx];
                    const uint32_t total_cnt = active_counts[er.act_idx];
                    const uint32_t rem = total_cnt - run_pos;
                    if (rem == 0u) { idx++; run_pos = 0u; continue; }
                    if (n_u >= kPfMaxExperts) break;
                    const uint32_t avail = kPfMaxGpuRoutes - sub_routes;
                    if (avail == 0u) break;
                    if (n_u > 0u && rem > avail) break;

                    const uint32_t take = std::min(rem, avail);
                    const uint32_t g_off = active_out_off[er.act_idx] + run_pos;

                    ds->u_blocks[n_u]  = er.block_off;
                    ds->u_rates[n_u]   = er.rate;
                    ds->u_off[n_u]     = sub_routes;
                    ds->u_cnt[n_u]     = take;
                    ds->u_out_off[n_u] = g_off;

                    memcpy(ds->batch_tok_ids + sub_routes, grouped_tok_ids.data() + g_off, (size_t)take * sizeof(uint32_t));

                    if (take <= 32u) {
                        ds->tiles_nt16[n_t16++] = M5PfMoeTile{n_u, 0u};
                        if (take > 16u) ds->tiles_nt16[n_t16++] = M5PfMoeTile{n_u, 16u};
                    } else {
                        for (uint32_t t0 = 0u; t0 < take; t0 += 64u) {
                            ds->tiles_nt64[n_t64++] = M5PfMoeTile{n_u, t0};
                        }
                    }

                    sub_routes += take;
                    n_u++;
                    run_pos += take;
                    if (run_pos >= total_cnt) {
                        idx++;
                        run_pos = 0u;
                    }
                }
                if (sub_routes == 0u) continue;

                // 1. Gather contiguous z1_packed [sub_routes, 768] FP16
                enc.set_pso(pf->p_gather_z1);
                enc.set_buf(0, priv, z1_off);
                enc.set_buf(1, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, batch_tok_ids));
                enc.set_buf(2, priv, z1_packed_off);
                enc.dispatch(MTLSizeMake(sub_routes, 1, 1), MTLSizeMake(192, 1, 1));
                enc.barrier();

                // 2. NAX Mixed-Rate W1 + clamped ReLU^2 -> moe_h [sub_routes, 4096] BF16
                if (n_t16 > 0u) {
                    enc.set_pso(pf->p_moe_w1_nt16);
                    enc.set_buf(0, priv, z1_packed_off);
                    enc.set_buf(1, slab_buf, slab_off);
                    enc.set_buf(2, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_blocks));
                    enc.set_buf(3, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_rates));
                    enc.set_buf(4, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_off));
                    enc.set_buf(5, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_cnt));
                    enc.set_buf(6, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_out_off));
                    enc.set_buf(7, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, tiles_nt16));
                    enc.set_buf(8, eng->mixed_shifts);
                    enc.set_buf(9, eng->mixed_books);
                    enc.set_buf(10, priv, moe_h_off);
                    enc.dispatch(MTLSizeMake(64u, n_t16, 1), MTLSizeMake(128, 1, 1));
                }
                if (n_t64 > 0u) {
                    enc.set_pso(pf->p_moe_w1_nt64);
                    enc.set_buf(0, priv, z1_packed_off);
                    enc.set_buf(1, slab_buf, slab_off);
                    enc.set_buf(2, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_blocks));
                    enc.set_buf(3, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_rates));
                    enc.set_buf(4, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_off));
                    enc.set_buf(5, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_cnt));
                    enc.set_buf(6, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_out_off));
                    enc.set_buf(7, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, tiles_nt64));
                    enc.set_buf(8, eng->mixed_shifts);
                    enc.set_buf(9, eng->mixed_books);
                    enc.set_buf(10, priv, moe_h_off);
                    enc.dispatch(MTLSizeMake(64u, n_t64, 1), MTLSizeMake(128, 1, 1));
                }
                enc.barrier();

                // 3. Quantized Hadamard 4096 -> z2 [sub_routes, 4096] FP16
                enc.set_pso(eng->ps.p_qhad4096);
                enc.set_buf(0, priv, moe_h_off);
                enc.set_buf(1, eng->signs_4096);
                enc.set_buf(2, priv, z2_off);
                enc.dispatch(MTLSizeMake(sub_routes, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                // 4. NAX Mixed-Rate W2 -> direct scatter into moe_out [u_out_off[u] + t0 ..]
                if (n_t16 > 0u) {
                    enc.set_pso(pf->p_moe_w2_nt16);
                    enc.set_buf(0, priv, z2_off);
                    enc.set_buf(1, slab_buf, slab_off);
                    enc.set_buf(2, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_blocks));
                    enc.set_buf(3, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_rates));
                    enc.set_buf(4, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_off));
                    enc.set_buf(5, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_cnt));
                    enc.set_buf(6, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_out_off));
                    enc.set_buf(7, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, tiles_nt16));
                    enc.set_buf(8, eng->mixed_shifts);
                    enc.set_buf(9, eng->mixed_books);
                    enc.set_buf(10, priv, moe_out_off);
                    enc.dispatch(MTLSizeMake(12u, n_t16, 1), MTLSizeMake(128, 1, 1));
                }
                if (n_t64 > 0u) {
                    enc.set_pso(pf->p_moe_w2_nt64);
                    enc.set_buf(0, priv, z2_off);
                    enc.set_buf(1, slab_buf, slab_off);
                    enc.set_buf(2, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_blocks));
                    enc.set_buf(3, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_rates));
                    enc.set_buf(4, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_off));
                    enc.set_buf(5, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_cnt));
                    enc.set_buf(6, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, u_out_off));
                    enc.set_buf(7, meta_buf, slot_byte_off + offsetof(PfMoeDescSlot, tiles_nt64));
                    enc.set_buf(8, eng->mixed_shifts);
                    enc.set_buf(9, eng->mixed_books);
                    enc.set_buf(10, priv, moe_out_off);
                    enc.dispatch(MTLSizeMake(12u, n_t64, 1), MTLSizeMake(128, 1, 1));
                }
                enc.barrier();
            }
            return true;
        };

        // --------------------------------------------------------------------
        // Entry: Optional GPU HotEmbed Gather -> Wide Residual Init [T, 3, D]
        // --------------------------------------------------------------------
        if (gather_hot) {
            enc.set_pso(eng->ps.p_embed_gather);
            enc.set_buf(0, eng->hot_embed_table);
            enc.set_buf(1, meta_buf, pf->tok_ids_off);
            enc.set_buf(2, priv, x_mix_off);
            enc.set_bytes(3, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            enc.set_pso(eng->ps.p_wide_init);
            enc.set_buf(0, priv, x_mix_off);
            enc.set_buf(1, priv, streams_off);
            enc.set_bytes(2, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        } else {
            enc.set_pso(eng->ps.p_wide_init);
            enc.set_buf(0, meta_buf, pf->x_in_off);
            enc.set_buf(1, priv, streams_off);
            enc.set_bytes(2, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }

        int32_t pending_gate_bi = -1;
        CbHandle pending_gate_cb{};

        // --------------------------------------------------------------------
        // Main 40-Block Prefill Loop
        // --------------------------------------------------------------------
        for (uint32_t bi = 0u; bi < NB; ++bi) {
            const TargetBlock &tb = eng->blocks[bi];

            if (tb.ffn_kind != 2) {
                enc.set_pso(eng->ps.p_read_norm);
                enc.set_buf(0, priv, streams_off);
                enc.set_buf(1, tb.attn_reader);
                enc.set_buf(2, tb.attn_norm);
                enc.set_buf(3, priv, x_mix_off);
                enc.set_bytes(4, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                if (!tb.is_dsa) {
                    enc_pf_gdp_mixer(bi, tb);
                } else {
                    enc_pf_dsa_mixer(bi, tb);
                }
                enc.barrier();

                if (tb.ffn_kind == 1) {
                    enc.set_pso(eng->ps.p_fused_wrn);
                    enc.set_buf(0, priv, streams_off);
                    enc.set_buf(1, priv, mix_out_off);
                    enc.set_buf(2, tb.attn_write_w);
                    enc.set_buf(3, tb.attn_keep_w);
                    enc.set_buf(4, tb.dense_reader);
                    enc.set_buf(5, tb.dense_norm);
                    enc.set_buf(6, priv, ffn_x_off);
                    enc.set_bytes(7, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();

                    enc_pf_ffn_tiled(tb.dense_w1, tb.dense_w2, ffn_x_off, sh_out_off);
                    enc.barrier();

                    enc.set_pso(eng->ps.p_res_write);
                    enc.set_buf(0, priv, streams_off);
                    enc.set_buf(1, priv, sh_out_off);
                    enc.set_buf(2, tb.dense_write_w);
                    enc.set_buf(3, tb.dense_keep_w);
                    enc.set_bytes(4, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                } else {
                    enc.set_pso(eng->ps.p_res_write);
                    enc.set_buf(0, priv, streams_off);
                    enc.set_buf(1, priv, mix_out_off);
                    enc.set_buf(2, tb.attn_write_w);
                    enc.set_buf(3, tb.attn_keep_w);
                    enc.set_bytes(4, &D, sizeof(uint32_t));
                    enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    enc.barrier();
                }

                // Pre-launch gate for immediately following MoE block
                if (tb.next_moe_block == (int32_t)(bi + 1u) && (bi + 1u) < NB) {
                    enc_pf_moe_gate(bi + 1u, true);
                    pending_gate_bi = (int32_t)(bi + 1u);
                    pending_gate_cb = commit_and_mark_slots(true);
                }
                continue;
            }

            // ================================================================
            // MoE Block (`ME` or `*E`): Sorted Single-Pass Chunk Streaming
            // ================================================================
            if (pending_gate_bi != (int32_t)bi) {
                enc_pf_moe_gate(bi, true);
                pending_gate_bi = (int32_t)bi;
                pending_gate_cb = commit_and_mark_slots(true);
            }

            // Wait for gate CB to inspect router IDs [T * top_k]
            if (!wait_cb(pending_gate_cb)) return -10;
            pending_gate_bi = -1;
            pending_gate_cb = {};

            // Group all T * top_k routes by expert_id on CPU (<10 us)
            const uint32_t *ids_cpu = (const uint32_t *)(meta_base + pf->router_ids_off);
            uint32_t *inv_perm_cpu = (uint32_t *)(meta_base + pf->inv_perm_off);
            std::fill(exp_counts.begin(), exp_counts.end(), 0u);
            for (uint32_t i = 0u; i < n_routes_total; ++i) {
                uint32_t e = ids_cpu[i];
                if (e < eng->experts) exp_counts[e]++;
            }

            active_experts.clear();
            active_counts.clear();
            active_out_off.clear();
            uint32_t running_off = 0u;
            for (uint32_t e = 0u; e < eng->experts; ++e) {
                if (exp_counts[e] > 0u) {
                    exp_to_act[e] = (uint32_t)active_experts.size();
                    active_experts.push_back(e);
                    active_counts.push_back(exp_counts[e]);
                    active_out_off.push_back(running_off);
                    running_off += exp_counts[e];
                }
            }
            const uint32_t n_active = (uint32_t)active_experts.size();
            exp_cursor = active_out_off;
            for (uint32_t i = 0u; i < n_routes_total; ++i) {
                uint32_t e = ids_cpu[i];
                uint32_t a = exp_to_act[e];
                uint32_t dst = exp_cursor[a]++;
                grouped_tok_ids[dst] = i / eng->top_k;
                inv_perm_cpu[i] = dst;
            }

            // Partition active experts into HIT (resident/arena) vs file-sorted MISS batches
            const bool blk_use_arena = use_arena && (tb.arena_layer_idx >= 0);
            struct MissBatch {
                std::vector<int64_t>  file_offs;
                std::vector<uint32_t> sizes;
                std::vector<uint64_t> dst_offs;
                std::vector<MoeExpertRun> runs;
            };
            std::vector<MissBatch> miss_batches;
            uint8_t want_admit[kPfMaxExperts]{};
            gpu_group.clear();

            if (blk_use_arena) {
                int32_t n_hits = 0, n_misses = 0;
                int prc = arena_prefill_partition(
                    arena_ring, tb.arena_layer_idx,
                    active_experts.data(), active_counts.data(), (int32_t)n_active,
                    hit_indices.data(), hit_blocks.data(), hit_rates.data(), &n_hits,
                    miss_indices.data(), miss_file_offs.data(), miss_sizes.data(), miss_rates.data(), &n_misses
                );
                if (prc != 0) return -11;

                // Select global top-frequency misses across all 0..511 experts to pre-warm free arena quota
                // (never letting file-order batch 0 fill the arena with low-frequency cold experts).
                uint64_t free_budget = arena_prefill_layer_free_budget(arena_ring, tb.arena_layer_idx);
                if (free_budget > 0ULL && n_misses > 0) {
                    std::vector<int32_t> rank(n_misses);
                    std::iota(rank.begin(), rank.end(), 0);
                    std::sort(rank.begin(), rank.end(), [&](int32_t a, int32_t c) {
                        return active_counts[miss_indices[a]] > active_counts[miss_indices[c]];
                    });
                    uint64_t used_plan = 0ULL;
                    for (int32_t ri : rank) {
                        uint64_t sz = (uint64_t)miss_sizes[ri];
                        if (used_plan + sz <= free_budget) {
                            uint32_t eid = active_experts[miss_indices[ri]];
                            if (eid < kPfMaxExperts) want_admit[eid] = 1u;
                            used_plan += sz;
                        }
                    }
                }

                for (int32_t hi = 0; hi < n_hits; ++hi) {
                    gpu_group.push_back(MoeExpertRun{hit_blocks[hi], hit_rates[hi], hit_indices[hi]});
                }

                // Pack file-offset-sorted MISS experts into bounded staging-sized batches
                const size_t st_cap = pf->staging_cap;
                int32_t mi = 0;
                while (mi < n_misses) {
                    MissBatch mb{};
                    uint64_t byte_off = 0u;
                    while (mi < n_misses) {
                        uint32_t sz = miss_sizes[mi];
                        uint64_t aligned_sz = lamq_align_up((size_t)sz, 16u);
                        if (!mb.runs.empty() && byte_off + aligned_sz > st_cap) break;
                        if (aligned_sz > st_cap) return -12;
                        mb.file_offs.push_back(miss_file_offs[mi]);
                        mb.sizes.push_back(sz);
                        mb.dst_offs.push_back(byte_off);
                        mb.runs.push_back(MoeExpertRun{(uint32_t)(byte_off >> 4u), miss_rates[mi], miss_indices[mi]});
                        byte_off += aligned_sz;
                        mi++;
                    }
                    miss_batches.push_back(std::move(mb));
                }
            } else {
                // Resident bank mode (all active experts reside in tb.res_slab)
                for (uint32_t ai = 0u; ai < n_active; ++ai) {
                    uint32_t e = active_experts[ai];
                    gpu_group.push_back(MoeExpertRun{tb.res_blocks_cpu[e], tb.res_rates_cpu[e], ai});
                }
            }

            // Kick off async NVMe pread for MISS batch 0 BEFORE encoding mixer + shared FFN + HIT MoE!
            constexpr int32_t kMaxBatchJids = 512;
            int32_t cur_jids[kMaxBatchJids];
            int32_t next_jids[kMaxBatchJids];
            int32_t cur_n_jids = 0;
            if (!miss_batches.empty()) {
                if (!wait_cb(stage_cb[0])) return -10;
                stage_cb[0] = {};
                const MissBatch &mb0 = miss_batches[0];
                cur_n_jids = arena_prefill_submit_batch(
                    arena_ring, tb.arena_layer_idx,
                    mb0.file_offs.data(), mb0.sizes.data(),
                    [pf->staging_buf[0] contents], mb0.dst_offs.data(),
                    (int32_t)mb0.runs.size(), cur_jids, kMaxBatchJids
                );
                if (cur_n_jids < 0) return -13;
            }

            // Encode sub-tiled down_proj + qrot768 (sc_off -> lat_off -> z1_off); sc_off (buf_a) is dead after this!
            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                enc_pf_linear_bf16(
                    enc, eng->ps, pf, ct, tb.down_proj,
                    priv, sc_off + (NSUInteger)t0 * D * 2u,
                    priv, lat_off + (NSUInteger)t0 * eng->latent * 2u,
                    priv, rot_off, bf12_slab_off
                );
                enc.barrier();
            }
            enc.set_pso(eng->ps.p_qrot768);
            enc.set_buf(0, priv, lat_off);
            enc.set_buf(1, eng->signs_768);
            enc.set_buf(2, priv, z1_off);
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
            enc.barrier();

            // Encode attention read_norm + GDP or DSA mixer + fused_wrn(ffn)
            enc.set_pso(eng->ps.p_read_norm);
            enc.set_buf(0, priv, streams_off);
            enc.set_buf(1, tb.attn_reader);
            enc.set_buf(2, tb.attn_norm);
            enc.set_buf(3, priv, x_mix_off);
            enc.set_bytes(4, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            if (!tb.is_dsa) {
                enc_pf_gdp_mixer(bi, tb);
            } else {
                enc_pf_dsa_mixer(bi, tb);
            }
            enc.barrier();

            enc.set_pso(eng->ps.p_fused_wrn);
            enc.set_buf(0, priv, streams_off);
            enc.set_buf(1, priv, mix_out_off);
            enc.set_buf(2, tb.attn_write_w);
            enc.set_buf(3, tb.attn_keep_w);
            enc.set_buf(4, tb.ffn_reader);
            enc.set_buf(5, tb.ffn_norm);
            enc.set_buf(6, priv, ffn_x_off);
            enc.set_bytes(7, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            // Sub-tiled Shared FFN (sh_w1 -> clamped_relu2 -> sh_w2 -> sh_out_off)
            enc_pf_ffn_tiled(tb.sh_w1, tb.sh_w2, ffn_x_off, sh_out_off);
            enc.barrier();

            // Encode HIT (or resident-bank) MoE sub-batches
            if (!gpu_group.empty()) {
                const LamqBufRef &active_slab = blk_use_arena ? arena_slab : tb.res_slab;
                if (!enc_pf_moe_expert_group(active_slab.buf, active_slab.offset, gpu_group)) return -10;
            }

            // Double-buffered MISS streaming loop
            if (!miss_batches.empty()) {
                // Commit mixer + shared FFN + HIT MoE so GPU runs concurrently with MISS batch 0 pread
                commit_and_mark_slots(true);

                for (size_t b = 0; b < miss_batches.size(); ++b) {
                    const int s = (int)(b & 1u);
                    if (arena_prefill_wait_batch(arena_ring, cur_jids, cur_n_jids) != 0) return -14;

                    // Non-evicting warm-up admission: admit ONLY the pre-selected global top-frequency experts.
                    const MissBatch &mb = miss_batches[b];
                    const uint8_t *st_ptr = (const uint8_t *)[pf->staging_buf[s] contents];
                    for (size_t oi = 0; oi < mb.runs.size(); ++oi) {
                        uint32_t eid = active_experts[mb.runs[oi].act_idx];
                        if (eid < kPfMaxExperts && want_admit[eid]) {
                            (void)arena_prefill_admit_if_free(
                                arena_ring, tb.arena_layer_idx, eid,
                                st_ptr + mb.dst_offs[oi], mb.sizes[oi]
                            );
                        }
                    }

                    // Overlap MISS batch b+1 pread into alternate staging buffer
                    int32_t next_n_jids = 0;
                    if (b + 1 < miss_batches.size()) {
                        const int ns = s ^ 1;
                        if (!wait_cb(stage_cb[ns])) return -10;
                        stage_cb[ns] = {};
                        const MissBatch &mb_next = miss_batches[b + 1];
                        next_n_jids = arena_prefill_submit_batch(
                            arena_ring, tb.arena_layer_idx,
                            mb_next.file_offs.data(), mb_next.sizes.data(),
                            [pf->staging_buf[ns] contents], mb_next.dst_offs.data(),
                            (int32_t)mb_next.runs.size(), next_jids, kMaxBatchJids
                        );
                        if (next_n_jids < 0) return -13;
                    }

                    if (!enc_pf_moe_expert_group(pf->staging_buf[s], 0, mb.runs)) return -10;
                    stage_cb[s] = commit_and_mark_slots(true);

                    if (b + 1 < miss_batches.size()) {
                        cur_n_jids = next_n_jids;
                        memcpy(cur_jids, next_jids, (size_t)next_n_jids * sizeof(int32_t));
                    }
                }
            }

            // Scatter-accumulate weighted MoE outputs + RMSNorm -> up_proj -> combine into streams
            enc.set_pso(eng->ps.p_wsum_norm_perm);
            enc.set_buf(0, priv, moe_out_off);
            enc.set_buf(1, meta_buf, pf->inv_perm_off);
            enc.set_buf(2, priv, wts_off);
            enc.set_buf(3, tb.routed_norm);
            enc.set_buf(4, priv, moe_z_off);
            enc.set_bytes(5, &eng->top_k, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();

            for (uint32_t t0 = 0u; t0 < T; t0 += kPfTileT) {
                const uint32_t ct = std::min(kPfTileT, T - t0);
                enc_pf_linear_bf16(
                    enc, eng->ps, pf, ct, tb.up_proj,
                    priv, moe_z_off + (NSUInteger)t0 * eng->latent * 2u,
                    priv, routed_off + (NSUInteger)t0 * D * 2u,
                    priv, rot_off, bf12_slab_off
                );
                enc.barrier();
            }

            if (tb.next_moe_block == (int32_t)(bi + 1u) && (bi + 1u) < NB) {
                const TargetBlock &nb = eng->blocks[bi + 1u];
                enc.set_pso(eng->ps.p_fused_cwrn);
                enc.set_buf(0, priv, streams_off);
                enc.set_buf(1, priv, routed_off);
                enc.set_buf(2, priv, sh_out_off);
                enc.set_buf(3, tb.ffn_write_w);
                enc.set_buf(4, tb.ffn_keep_w);
                enc.set_buf(5, nb.sc_reader);
                enc.set_buf(6, nb.sc_pre_norm);
                enc.set_buf(7, priv, sc_off);
                enc.set_bytes(8, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();

                enc_pf_moe_gate(bi + 1u, false);
                pending_gate_bi = (int32_t)(bi + 1u);
                pending_gate_cb = commit_and_mark_slots(true);
            } else {
                enc.set_pso(eng->ps.p_fused_cw);
                enc.set_buf(0, priv, streams_off);
                enc.set_buf(1, priv, routed_off);
                enc.set_buf(2, priv, sh_out_off);
                enc.set_buf(3, tb.ffn_write_w);
                enc.set_buf(4, tb.ffn_keep_w);
                enc.set_bytes(5, &D, sizeof(uint32_t));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.barrier();
            }
        }

        // --------------------------------------------------------------------
        // Final Readout -> meta_shared[hout_off] (+ optional score_last row T-1)
        // --------------------------------------------------------------------
        enc.set_pso(eng->ps.p_read_norm);
        enc.set_buf(0, priv, streams_off);
        enc.set_buf(1, eng->readout_reader);
        enc.set_buf(2, eng->final_norm);
        enc.set_buf(3, meta_buf, pf->hout_off);
        enc.set_bytes(4, &D, sizeof(uint32_t));
        enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));

        if (do_score_last) {
            enc.barrier();
            NSUInteger last_row_off = pf->hout_off + (NSUInteger)(T - 1u) * D * 2u;
            m5_enc_linear_f32_row1(
                enc, eng->ps, eng->lm_head,
                meta_buf, last_row_off,
                b_logits_out.buf, b_logits_out.offset,
                priv, rot_off
            );
        }

        CbHandle final_cb = commit_and_mark_slots(false);
        if (!wait_cb(final_cb)) return -10;

        if (out_h_bf16.ptr != 0) {
            size_t copy_bytes = std::min<size_t>((size_t)out_h_bf16.nbytes, (size_t)T * D * 2u);
            memcpy((void *)(uintptr_t)out_h_bf16.ptr, meta_base + pf->hout_off, copy_bytes);
        }
        return 0;
    }
}

// ============================================================================
// Batched Metal 4 NAX MTP KV-Only Prefill (T = 1..4096, sliced <= 512 tokens)
// ============================================================================

static int m5_mtp_kv_prefill_tile(
    M5MtpEngine *eng,
    M5PrefillState *pf,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
) {
    @autoreleasepool {
        if (eng->shared_target) eng->shared_target->wait_pending_commit();
        LamqMetalContext *ctx = eng->ctx;
        m5_set_file_residency(ctx, true);

        const uint32_t D = eng->dim;
        const size_t io_nbytes = (size_t)T * D * 2u;
        if (!hid_bf16.ptr) return -2;

        bool gather_hot = (use_hot_embed != 0 && token_ids != nullptr && eng->hot_embed_table.buf != nil);
        if (gather_hot) {
            for (uint32_t t = 0u; t < T; ++t) {
                if (token_ids[t] >= eng->hot_embed_rows) { gather_hot = false; break; }
            }
        }
        if (!gather_hot && !emb_bf16.ptr) return -2;

        LamqBufRef ck   = m5_wrap_view(ctx, cache->k, true);
        LamqBufRef cks  = m5_wrap_view(ctx, cache->k_scale, true);
        LamqBufRef cv   = m5_wrap_view(ctx, cache->v, true);
        LamqBufRef cvs  = m5_wrap_view(ctx, cache->v_scale, true);
        LamqBufRef cik  = m5_wrap_view(ctx, cache->ik, true);
        LamqBufRef ciks = m5_wrap_view(ctx, cache->ik_scale, true);
        if (!ck.buf || !cv.buf || !cik.buf || !ciks.buf) return -2;

        // Compute required private scratch for 1-CB MTP KV-only tile (<= 25 MiB at T <= 512)
        size_t max_rot_f16_per_tok = 2u * D;
        size_t max_bf12_elems = 0u;
        acc_lin_scratch_bounds(eng->mtp_linear, max_rot_f16_per_tok, max_bf12_elems);
        acc_lin_scratch_bounds(eng->dsa.kv, max_rot_f16_per_tok, max_bf12_elems);
        acc_lin_scratch_bounds(eng->dsa.wk, max_rot_f16_per_tok, max_bf12_elems);
        acc_lin_scratch_bounds(eng->dsa.wv, max_rot_f16_per_tok, max_bf12_elems);
        acc_lin_scratch_bounds(eng->dsa.idx_wk, max_rot_f16_per_tok, max_bf12_elems);

        size_t off = 0;
        auto alloc = [&](size_t bytes) -> NSUInteger {
            NSUInteger r = lamq_align_up(off, 256u);
            off = r + bytes;
            return r;
        };
        NSUInteger emb_priv_off  = gather_hot ? alloc(io_nbytes) : 0u;
        NSUInteger pair_off      = alloc((size_t)T * 2u * D * 2u);
        NSUInteger x_off         = alloc((size_t)T * D * 2u);
        NSUInteger ax_off        = alloc((size_t)T * D * 2u);
        NSUInteger kv_off        = alloc((size_t)T * 2u * eng->head_dim * 2u);
        NSUInteger ik_raw_off    = alloc((size_t)T * eng->index_dim * 2u);
        NSUInteger ik_nrm_off    = alloc((size_t)T * eng->index_dim * 2u);
        NSUInteger rot_off       = alloc((size_t)T * max_rot_f16_per_tok * 2u);
        NSUInteger bf12_slab_off = (max_bf12_elems > 0u) ? alloc(max_bf12_elems * 2u) : 0u;

        // Reuse target's prefill priv_buf when large enough (0 extra allocation!)
        id<MTLBuffer> priv = nil;
        bool temp_priv = false;
        if (pf->priv_buf != nil && pf->priv_cap >= off) {
            priv = pf->priv_buf;
            ctx->ensure_resident_dynamic(priv);
        } else {
            size_t cap = lamq_align_up(off, 16384u);
            priv = [ctx->device newBufferWithLength:cap options:MTLResourceStorageModePrivate];
            if (!priv) return -3;
            ctx->ensure_resident_dynamic(priv);
            temp_priv = true;
        }

        // Range-based zero-copy hit against target's prefill h_out buffer (supports sliced tiles!)
        id<MTLBuffer> hid_buf = nil;
        NSUInteger hid_off = 0u;
        bool zero_copy_hid = false;
        if (pf->meta_shared != nil && pf->last_T > 0u) {
            uint64_t pf_hout_start = (uint64_t)((uintptr_t)[pf->meta_shared contents] + pf->hout_off);
            uint64_t pf_hout_end   = pf_hout_start + (uint64_t)pf->last_T * D * 2u;
            if (hid_bf16.ptr >= pf_hout_start && hid_bf16.ptr + io_nbytes <= pf_hout_end) {
                hid_buf = pf->meta_shared;
                hid_off = pf->hout_off + (NSUInteger)(hid_bf16.ptr - pf_hout_start);
                ctx->ensure_resident_dynamic(hid_buf);
                zero_copy_hid = true;
            }
        }

        // Shared input staging for token_ids (+ emb/hid if not zero-copy)
        id<MTLBuffer> temp_io = nil;
        id<MTLBuffer> tok_buf = nil;
        NSUInteger tok_off = 0u;
        id<MTLBuffer> emb_in_buf = nil;
        NSUInteger emb_in_off = 0u;

        const bool reuse_meta_tok = (gather_hot && zero_copy_hid && pf->meta_shared != nil);
        if (reuse_meta_tok) {
            tok_buf = pf->meta_shared;
            tok_off = pf->tok_ids_off;
            memcpy((uint8_t *)[tok_buf contents] + tok_off, token_ids, (size_t)T * sizeof(uint32_t));
        } else {
            size_t io_sz = 0u;
            NSUInteger t_off = 0u, e_off = 0u, h_off = 0u;
            if (gather_hot) { t_off = lamq_align_up(io_sz, 256u); io_sz = t_off + (size_t)T * sizeof(uint32_t); }
            else            { e_off = lamq_align_up(io_sz, 256u); io_sz = e_off + io_nbytes; }
            if (!zero_copy_hid) { h_off = lamq_align_up(io_sz, 256u); io_sz = h_off + io_nbytes; }
            temp_io = [ctx->device newBufferWithLength:lamq_align_up(io_sz, 16384u) options:MTLResourceStorageModeShared];
            if (!temp_io) {
                if (temp_priv) ctx->remove_resident_dynamic(priv);
                return -3;
            }
            ctx->ensure_resident_dynamic(temp_io);
            uint8_t *base = (uint8_t *)[temp_io contents];
            if (gather_hot) {
                tok_buf = temp_io;
                tok_off = t_off;
                memcpy(base + t_off, token_ids, (size_t)T * sizeof(uint32_t));
            } else {
                emb_in_buf = temp_io;
                emb_in_off = e_off;
                memcpy(base + e_off, (const void *)(uintptr_t)emb_bf16.ptr, io_nbytes);
            }
            if (!zero_copy_hid) {
                hid_buf = temp_io;
                hid_off = h_off;
                memcpy(base + h_off, (const void *)(uintptr_t)hid_bf16.ptr, io_nbytes);
            }
        }

        struct ScopedTmpCleanup {
            LamqMetalContext *c;
            id<MTLBuffer> b0;
            id<MTLBuffer> b1;
            ~ScopedTmpCleanup() {
                if (b0) c->remove_resident_dynamic(b0);
                if (b1) c->remove_resident_dynamic(b1);
                if (b0 || b1) c->commit_residency_sets();
            }
        } cleanup{ctx, temp_priv ? priv : nil, temp_io};

        LamqMtl4Pass pass;
        if (!pass.begin(ctx, eng->shared_target ? eng->shared_target->use_mtl4_target : true)) return -5;
        M5Enc enc{&pass, nil, true};

        // 1. Optional HotEmbed gather -> emb_priv_off
        if (gather_hot) {
            enc.set_pso(eng->ps.p_embed_gather);
            enc.set_buf(0, eng->hot_embed_table);
            enc.set_buf(1, tok_buf, tok_off);
            enc.set_buf(2, priv, emb_priv_off);
            enc.set_bytes(3, &D, sizeof(uint32_t));
            enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
            emb_in_buf = priv;
            emb_in_off = emb_priv_off;
        }

        // 2. concat(rmsnorm(emb), rmsnorm(hid)) -> pair [T, 2*D]
        {
            M5NormParams np{D, eng->norm_eps};
            enc.set_pso(eng->ps.p_mtp_concat_norm);
            enc.set_buf(0, emb_in_buf, emb_in_off);
            enc.set_buf(1, hid_buf, hid_off);
            enc.set_buf(2, eng->mtp_norm_e);
            enc.set_buf(3, eng->mtp_norm_h);
            enc.set_buf(4, priv, pair_off);
            enc.set_bytes(5, &np, sizeof(np));
            enc.dispatch(MTLSizeMake(2u * T, 1, 1), MTLSizeMake(256, 1, 1));
            enc.barrier();
        }

        // 3. mtp_linear(pair) -> x [T, D]
        enc_pf_linear_bf16(enc, eng->ps, pf, T, eng->mtp_linear, priv, pair_off, priv, x_off, priv, rot_off, bf12_slab_off);
        enc.barrier();

        // 4. attention_norm(x) -> ax [T, D]
        m5_enc_rmsnorm(enc, eng->ps, T, D, eng->norm_eps, priv, x_off, eng->attn_norm, priv, ax_off);
        enc.barrier();

        // 5. KV + idx_wk projections -> append KV (FP8 or BF16) + LayerNorm(idx_k) + append ik (FP8)
        const DsaWeights &dw = eng->dsa;
        if (dw.kv.kind != M5_LIN_NONE) {
            enc_pf_linear_bf16(enc, eng->ps, pf, T, dw.kv, priv, ax_off, priv, kv_off, priv, rot_off, bf12_slab_off);
        } else {
            enc_pf_linear_bf16(enc, eng->ps, pf, T, dw.wk, priv, ax_off, priv, kv_off, priv, rot_off, bf12_slab_off);
            enc.barrier();
            enc_pf_linear_bf16(enc, eng->ps, pf, T, dw.wv, priv, ax_off, priv, kv_off + (NSUInteger)T * eng->head_dim * 2u, priv, rot_off, bf12_slab_off);
        }
        enc.barrier();
        enc_pf_linear_bf16(enc, eng->ps, pf, T, dw.idx_wk, priv, ax_off, priv, ik_raw_off, priv, rot_off, bf12_slab_off);
        enc.barrier();

        if (dw.kv.kind != M5_LIN_NONE) {
            M5AppendParams pk{T, eng->head_dim, pos, 2u * eng->head_dim, 0u};
            M5AppendParams pv{T, eng->head_dim, pos, 2u * eng->head_dim, eng->head_dim};
            if (eng->fp8_kv) {
                enc.set_pso(eng->ps.p_pack_fp8_append);
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, ck); enc.set_buf(2, cks);
                enc.set_bytes(3, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, cv); enc.set_buf(2, cvs);
                enc.set_bytes(3, &pv, sizeof(pv));
                enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_bf16_append);
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, ck); enc.set_bytes(2, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, cv); enc.set_bytes(2, &pv, sizeof(pv));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
        } else {
            M5AppendParams pk{T, eng->head_dim, pos, eng->head_dim, 0u};
            if (eng->fp8_kv) {
                enc.set_pso(eng->ps.p_pack_fp8_append);
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, ck); enc.set_buf(2, cks);
                enc.set_bytes(3, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
                enc.set_buf(0, priv, kv_off + (NSUInteger)T * eng->head_dim * 2u);
                enc.set_buf(1, cv); enc.set_buf(2, cvs);
                enc.set_bytes(3, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T * (eng->head_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
            } else {
                enc.set_pso(eng->ps.p_bf16_append);
                enc.set_buf(0, priv, kv_off); enc.set_buf(1, ck); enc.set_bytes(2, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                enc.set_buf(0, priv, kv_off + (NSUInteger)T * eng->head_dim * 2u);
                enc.set_buf(1, cv); enc.set_bytes(2, &pk, sizeof(pk));
                enc.dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
        m5_enc_layernorm(enc, eng->ps, T, eng->index_dim, eng->index_eps, priv, ik_raw_off, dw.idx_kn_w, dw.idx_kn_b, priv, ik_nrm_off);
        enc.barrier();

        {
            M5AppendParams pik{T, eng->index_dim, pos, eng->index_dim, 0u};
            enc.set_pso(eng->ps.p_pack_fp8_append);
            enc.set_buf(0, priv, ik_nrm_off);
            enc.set_buf(1, cik);
            enc.set_buf(2, ciks);
            enc.set_bytes(3, &pik, sizeof(pik));
            enc.dispatch(MTLSizeMake(T * (eng->index_dim / 128u), 1, 1), MTLSizeMake(32, 1, 1));
        }

        int rc = pass.commit_and_wait();
        if (rc != 0) return -10;
        eng->last_gpu_ms = ctx->last_gpu_ms;
        return 0;
    }
}

extern "C" int m5_mtp_kv_prefill(
    M5MtpEngine *eng,
    uint32_t T,
    uint32_t pos,
    int32_t  use_hot_embed,
    const uint32_t *token_ids,
    LamqPtrView emb_bf16,
    LamqPtrView hid_bf16,
    const M5DsaCacheViews *cache
) {
    if (!eng || !eng->ctx || !cache || T < 1u || T > kPfMaxT) return -1;

    const uint32_t D = eng->dim;
    // Fallback to T<=8 micro-batches if prefill library is not compiled on shared_target
    M5PrefillState *pf = (eng->shared_target != nullptr) ? eng->shared_target->prefill : nullptr;
    if (!pf || !pf->compiled) {
        for (uint32_t s = 0u; s < T; s += 8u) {
            uint32_t chunk = std::min(8u, T - s);
            LamqPtrView sub_emb{emb_bf16.ptr ? (emb_bf16.ptr + (uint64_t)s * D * 2u) : 0u, (uint64_t)chunk * D * 2u};
            LamqPtrView sub_hid{hid_bf16.ptr + (uint64_t)s * D * 2u, (uint64_t)chunk * D * 2u};
            int rc = m5_mtp_kv_only_step(
                eng, chunk, pos + s, use_hot_embed,
                token_ids ? (token_ids + s) : nullptr,
                sub_emb, sub_hid, cache
            );
            if (rc != 0) return rc;
        }
        return 0;
    }

    // Slice into <= kPfTileT (512) sub-chunks so MTP KV scratch stays tiny even for T = 4096.
    double total_gpu_ms = 0.0;
    for (uint32_t s = 0u; s < T; s += kPfTileT) {
        const uint32_t chunk = std::min(kPfTileT, T - s);
        LamqPtrView sub_emb{emb_bf16.ptr ? (emb_bf16.ptr + (uint64_t)s * D * 2u) : 0u, (uint64_t)chunk * D * 2u};
        LamqPtrView sub_hid{hid_bf16.ptr ? (hid_bf16.ptr + (uint64_t)s * D * 2u) : 0u, (uint64_t)chunk * D * 2u};
        int rc = m5_mtp_kv_prefill_tile(
            eng, pf, chunk, pos + s, use_hot_embed,
            token_ids ? (token_ids + s) : nullptr,
            sub_emb, sub_hid, cache
        );
        if (rc != 0) return rc;
        total_gpu_ms += eng->last_gpu_ms;
    }
    eng->last_gpu_ms = total_gpu_ms;
    return 0;
}
