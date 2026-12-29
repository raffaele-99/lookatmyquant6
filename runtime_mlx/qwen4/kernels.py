"""Qwen4-specific Apple Silicon Metal kernels and QSA sparse attention wrapper."""
from __future__ import annotations

from functools import lru_cache
import os

import mlx.core as mx
import numpy as np

from ..common.dense_stage import _has_mpp, _u32
from ..common.metal_ops import (
    gdn_pre_dyn_kernel as _q4_gdn_pre_dyn_k,
    gdn_pre_dyn_tiled_kernel as _q4_gdn_pre_dyn_tiled_k,
    gdn_pre_kernel as _q4_gdn_pre_k,
    gdn_pre_multi_kernel as _q4_gdn_pre_multi_k,
    gdn_pre_tree_kernel as _q4_gdn_pre_tree_k,
    gdn_rollback_ab_kernel as _q4_gdn_rollback_ab_k,
    gdn_rollback_path_ab_kernel as _q4_gdn_rollback_path_ab_k,
    gdn_step_ab_kernel as _q4_gdn_step_ab_k,
    gdn_step_dyn_ab_kernel as _q4_gdn_step_dyn_ab_k,
    gdn_step_dyn_kernel as _q4_gdn_step_dyn_k,
    gdn_step_kernel as _q4_gdn_step_k,
    gdn_step_multi_ab_kernel as _q4_gdn_step_multi_ab_k,
    gdn_step_multi_kernel as _q4_gdn_step_multi_k,
    gdn_step_tiled_ab_kernel as _q4_gdn_step_tiled_ab_k,
    gdn_step_tree_ab_kernel as _q4_gdn_step_tree_ab_k,
    get_gdn_post_kernel as _get_q4_gdn_post_k,
    get_qsa_score_nax_bmax_kernel as _get_q4_qsa_score_nax_k,
    get_qsa_union_bq2_kernel as _get_q4_qsa_union_bq2_k,
    make_sparse_gather_sdpa_kernel as _make_qsa_sdpa_kernel,
    make_sparse_gather_sdpa_nax_bq2_kernel as _make_qsa_sdpa_nax_bq2_kernel,
    make_sparse_gather_sdpa_nax_kernel as _make_qsa_sdpa_nax_kernel,
    qsa_score_kernel as _q4_qsa_score_k,
    qsa_score_multi_bmax_kernel,
    qsa_score_multi_kernel,
    rht2048_kernel as _q4_rht2048_k,
    rht2048_multi_kernel as _q4_rht2048_multi_k,
    run_gdn_chunk_nax as _run_q4_gdn_chunk_nax,
    split_k_sdpa_merge as _qsa_split_merge_c,
    swiglu_rht512_kernel as _q4_swiglu_rht512_k,
)
from ..common.topk import block_topk_indices, block_topk_width
from .qsa_prefill import select_group_ids

# Fused Qwen4 HC residual combine + next group-2048 RMSNorm in 1 Metal launch (exact bfloat16 parity)
_QWEN4_HC_COMBINE_NORM_SRC = """
    const uint blk = threadgroup_position_in_grid.x; // token * 4 + c
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint t = blk >> 2u;
    const uint c = blk & 3u;
    const float inj_v = (float)inj[t * 4u + c];
    const ulong h_off = (ulong)blk * 2048u;
    const ulong d_off = (ulong)t * 2048u;
    const ulong w_off = (ulong)c * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        bfloat16_t vb = (bfloat16_t)((float)hyper_in[h_off + idx] + (float)delta[d_off + idx] * inj_v);
        h_out[h_off + idx] = vb;
        float vf = (float)vb;
        vals[k] = vf;
        ss += vf * vf;
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8u; i++) ss += red[i];
    const float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint idx = tid + k * 256u;
        h_norm_out[h_off + idx] = (bfloat16_t)(vals[k] * inv * (1.0f + (float)norm_w[w_off + idx]));
    }
"""

_q4_hc_combine_norm_k = mx.fast.metal_kernel(
    name="qwen4_hc_combine_norm_2048",
    input_names=["hyper_in", "delta", "inj", "norm_w"],
    output_names=["h_out", "h_norm_out"],
    source=_QWEN4_HC_COMBINE_NORM_SRC,
)

# Fused MoE top-8 FP32 reduction + shared residual + 4-stream HC combine (+ optional group-2048 RMSNorm).
# Grid: (T * 256, 1, 1), Threadgroup: (256, 1, 1). Reads dn_out[T*8, 2048] ONCE with coalesced float4 loads.
_QWEN4_MOE_REDUCE_HC_COMBINE_NORM_SRC = """
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint i0 = tid * 4u;
    const uint i1 = 1024u + i0;

    float tw[8];
    const ulong tw_off = (ulong)t * 8ul;
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) tw[e] = top_w[tw_off + e];

    float4 r0 = float4(0.0f);
    float4 r1 = float4(0.0f);
    const ulong dn_base = (ulong)t * (8ul * 2048ul);
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const ulong eo = dn_base + (ulong)e * 2048ul;
        const float w = tw[e];
        const float4 d0 = *(const device float4*)(dn_out + eo + i0);
        const float4 d1 = *(const device float4*)(dn_out + eo + i1);
        r0 = fma(d0, float4(w), r0);
        r1 = fma(d1, float4(w), r1);
    }

    const ulong sh_off = (ulong)t * 2048ul;
    const bfloat4 s0 = *(const device bfloat4*)(sh + sh_off + i0);
    const bfloat4 s1 = *(const device bfloat4*)(sh + sh_off + i1);
    const float4 del0 = float4(bfloat4(float4(bfloat4(r0)) + float4(s0)));
    const float4 del1 = float4(bfloat4(float4(bfloat4(r1)) + float4(s1)));

    const ulong inj_off = (ulong)t * 4ul;
    const float inj_f[4] = {
        (float)inj[inj_off + 0u],
        (float)inj[inj_off + 1u],
        (float)inj[inj_off + 2u],
        (float)inj[inj_off + 3u],
    };
    threadgroup float red[4][8];
    const ulong h_tok = (ulong)t * 8192ul;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float inj_v = inj_f[c];
        const ulong h_off = h_tok + (ulong)c * 2048ul;
        const float4 h0 = float4(*(const device bfloat4*)(hyper_in + h_off + i0));
        const float4 h1 = float4(*(const device bfloat4*)(hyper_in + h_off + i1));
        const bfloat4 ob0 = bfloat4(fma(del0, float4(inj_v), h0));
        const bfloat4 ob1 = bfloat4(fma(del1, float4(inj_v), h1));
        *(device bfloat4*)(h_out + h_off + i0) = ob0;
        *(device bfloat4*)(h_out + h_off + i1) = ob1;

        if (WITH_NORM) {
            const float4 v0 = float4(ob0);
            const float4 v1 = float4(ob1);
            float ss = dot(v0, v0) + dot(v1, v1);
            ss = simd_sum(ss);
            if (lane == 0u) red[c][sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) ss += red[c][i];
            const float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + 1e-6f);
            const ulong w_off0 = (ulong)c * 2048ul + i0;
            const ulong w_off1 = (ulong)c * 2048ul + i1;
            const float4 w0 = float4((float)norm_w[w_off0], (float)norm_w[w_off0 + 1u], (float)norm_w[w_off0 + 2u], (float)norm_w[w_off0 + 3u]);
            const float4 w1 = float4((float)norm_w[w_off1], (float)norm_w[w_off1 + 1u], (float)norm_w[w_off1 + 2u], (float)norm_w[w_off1 + 3u]);
            *(device bfloat4*)(h_norm_out + h_off + i0) = bfloat4(v0 * inv * (float4(1.0f) + w0));
            *(device bfloat4*)(h_norm_out + h_off + i1) = bfloat4(v1 * inv * (float4(1.0f) + w1));
        }
    }
"""

_q4_moe_reduce_hc_combine_norm_k = mx.fast.metal_kernel(
    name="qwen4_moe_reduce_hc_combine_norm_2048",
    input_names=["dn_out", "top_w", "sh", "hyper_in", "inj", "norm_w"],
    output_names=["h_out", "h_norm_out"],
    source=_QWEN4_MOE_REDUCE_HC_COMBINE_NORM_SRC,
)

# Multi-wave gathered MoE top-8 FP32 reduction + shared residual + 4-stream HC combine (+ optional group-2048 RMSNorm).
# Reads up to 4 FP32 wave buffers directly via packed `inv[T*8] = (wave_id << 28) | row_in_wave`,
# eliminating both `mx.concatenate(outputs)` and `out_all[inv]` 128 MB FP32 copies on split checkpoints.
_QWEN4_MOE_GATHER_REDUCE_HC_COMBINE_NORM_SRC = """
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x; // 0..255
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint i0 = tid * 4u;
    const uint i1 = 1024u + i0;

    float tw[8];
    uint pk_v[8];
    const ulong tw_off = (ulong)t * 8ul;
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        tw[e] = top_w[tw_off + e];
        pk_v[e] = inv[tw_off + e];
    }

    float4 r0 = float4(0.0f);
    float4 r1 = float4(0.0f);
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint pk = pk_v[e];
        const uint wid = pk >> 28u;
        const ulong eo = (ulong)(pk & 0x0FFFFFFFu) * 2048ul;
        const device float* src = (wid == 0u) ? dn0 : ((wid == 1u) ? dn1 : ((wid == 2u) ? dn2 : dn3));
        const float w = tw[e];
        const float4 d0 = *(const device float4*)(src + eo + i0);
        const float4 d1 = *(const device float4*)(src + eo + i1);
        r0 = fma(d0, float4(w), r0);
        r1 = fma(d1, float4(w), r1);
    }

    const ulong sh_off = (ulong)t * 2048ul;
    const bfloat4 s0 = *(const device bfloat4*)(sh + sh_off + i0);
    const bfloat4 s1 = *(const device bfloat4*)(sh + sh_off + i1);
    const float4 del0 = float4(bfloat4(float4(bfloat4(r0)) + float4(s0)));
    const float4 del1 = float4(bfloat4(float4(bfloat4(r1)) + float4(s1)));

    const ulong inj_off = (ulong)t * 4ul;
    const float inj_f[4] = {
        (float)inj[inj_off + 0u],
        (float)inj[inj_off + 1u],
        (float)inj[inj_off + 2u],
        (float)inj[inj_off + 3u],
    };
    threadgroup float red[4][8];
    const ulong h_tok = (ulong)t * 8192ul;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float inj_v = inj_f[c];
        const ulong h_off = h_tok + (ulong)c * 2048ul;
        const float4 h0 = float4(*(const device bfloat4*)(hyper_in + h_off + i0));
        const float4 h1 = float4(*(const device bfloat4*)(hyper_in + h_off + i1));
        const bfloat4 ob0 = bfloat4(fma(del0, float4(inj_v), h0));
        const bfloat4 ob1 = bfloat4(fma(del1, float4(inj_v), h1));
        *(device bfloat4*)(h_out + h_off + i0) = ob0;
        *(device bfloat4*)(h_out + h_off + i1) = ob1;

        if (WITH_NORM) {
            const float4 v0 = float4(ob0);
            const float4 v1 = float4(ob1);
            float ss = dot(v0, v0) + dot(v1, v1);
            ss = simd_sum(ss);
            if (lane == 0u) red[c][sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) ss += red[c][i];
            const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + 1e-6f);
            const ulong w_off0 = (ulong)c * 2048ul + i0;
            const ulong w_off1 = (ulong)c * 2048ul + i1;
            const float4 w0 = float4((float)norm_w[w_off0], (float)norm_w[w_off0 + 1u], (float)norm_w[w_off0 + 2u], (float)norm_w[w_off0 + 3u]);
            const float4 w1 = float4((float)norm_w[w_off1], (float)norm_w[w_off1 + 1u], (float)norm_w[w_off1 + 2u], (float)norm_w[w_off1 + 3u]);
            *(device bfloat4*)(h_norm_out + h_off + i0) = bfloat4(v0 * inv_rms * (float4(1.0f) + w0));
            *(device bfloat4*)(h_norm_out + h_off + i1) = bfloat4(v1 * inv_rms * (float4(1.0f) + w1));
        }
    }
"""

_q4_moe_gather_reduce_hc_combine_norm_k = mx.fast.metal_kernel(
    name="qwen4_moe_gather_reduce_hc_combine_norm_2048",
    input_names=["dn0", "dn1", "dn2", "dn3", "inv", "top_w", "sh", "hyper_in", "inj", "norm_w"],
    output_names=["h_out", "h_norm_out"],
    source=_QWEN4_MOE_GATHER_REDUCE_HC_COMBINE_NORM_SRC,
)

_Q4_MPP_HDR = (
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace mpp::tensor_ops;\n"
)

# Each lane expands half a group of 64 HC weights. The two projections
# share the unpacker, but use different strides and matrix orientations.
_Q4_HC_NAX_HEADER = _Q4_MPP_HDR + """
template <uint Bits>
inline void q4_hc_unpack32(const device uint* wp, float4 vs, float4 vb, threadgroup bfloat4* dst) {
    if constexpr (Bits == 6u) {
        // Six words encode 32 values. Each 24-bit window holds four codes.
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint a = wp[3u * i], b = wp[3u * i + 1u], c = wp[3u * i + 2u];
            const uint4 words(a, (a >> 24u) | (b << 8u), (b >> 16u) | (c << 16u), c >> 8u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint w = words[j];
                const uint4 q = uint4(w, w >> 6u, w >> 12u, w >> 18u) & 63u;
                dst[i * 4u + j] = bfloat4(fma(float4(q), vs, vb));
            }
        }
    } else {
        const device uint4* p = (const device uint4*)wp;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint4 words = p[i];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                dst[i * 4u + j] = bfloat4(fma(float4(as_type<uchar4>(words[j])), vs, vb));
        }
    }
}

// Match MLX and the native Q6 decoder at the BF16 sigmoid and reduction boundaries.
inline bfloat q4_hc_sigmoid(float x) {
    const bfloat p = 1.0bf / (1.0bf + bfloat(metal::precise::exp(abs(x))));
    return x < 0.0f ? p : 1.0bf - p;
}

inline bfloat4 q4_hc_add(bfloat4 sum, float4 x, bfloat4 h) {
    #pragma clang fp contract(off) reassociate(off)
    const bfloat4 p = bfloat4(1.0bf) / (bfloat4(1.0bf) + bfloat4(metal::precise::exp(abs(x))));
    return sum + select(bfloat4(1.0bf) - p, p, x < 0.0f) * h;
}
"""

_Q4_HC_NAX_DN_SRC = """
    uint T_len = uint(X_shape[0]);
    constexpr uint M = 260u, GPR = 128u;
    uint tid = thread_position_in_threadgroup.x;
    uint m0 = threadgroup_position_in_grid.x * 64u;
    uint t0 = threadgroup_position_in_grid.y * 64u;
    if (m0 >= M || t0 >= T_len) return;

    threadgroup bfloat tg_w[64u * 64u];
    uint local_row = tid >> 1u, half_c = tid & 1u;
    uint row_idx = m0 + local_row;
    bool valid_r = row_idx < M;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
        tg_w, metal::extents<int, 64, 64>()
    );
    auto tX = metal::tensor<device bfloat, metal::extents<int, 8192, metal::dynamic_extent>, metal::tensor_inline>(
        (device bfloat*)X, metal::extents<int, 8192, metal::dynamic_extent>(int(T_len))
    );
    auto x0 = tX.slice<64, 64>(0, int(t0));
    auto cT = op.get_destination_cooperative_tensor<decltype(tW), decltype(x0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint g = 0u; g < GPR; ++g) {
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(tg_w + local_row * 64u + half_c * 32u);
        if (valid_r) {
            float4 vs = float4(float(scales[(ulong)row_idx * GPR + g]));
            float4 vb = float4(float(biases[(ulong)row_idx * GPR + g]));
            const uint off = ((row_idx * GPR + g) * 2u + half_c) * BITS;
            q4_hc_unpack32<BITS>(wq + off, vs, vb, dst4);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst4[i] = bfloat4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xk = tX.slice<64, 64>(int(g * 64u), int(t0));
        op.run(tW, xk, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        uint tok = t0 + uint(idx[0]), row = m0 + uint(idx[1]);
        if (tok < T_len && row < M) {
            float v = float(bfloat(cT[i])) * 0.25f;
            float sig = BITS == 6 ? float(q4_hc_sigmoid(v)) : 1.0f / (1.0f + metal::precise::exp(-v));
            if (row < 256u) {
                mix_w[ulong(tok) * 256ul + row] = bfloat(v * sig);
            } else {
                inj[ulong(tok) * 4ul + (row - 256u)] = bfloat(2.0f * sig);
            }
        }
    }
"""

# Fuse the up projection, sigmoid and four-stream mean without a [T, 8192] intermediate.
_Q4_HC_NAX_UP_MIX_SRC = """
    uint T_len = uint(mix_w_shape[0]);
    constexpr uint H = 2048u, GPR = 4u;
    uint tid = thread_position_in_threadgroup.x;
    uint h0 = threadgroup_position_in_grid.x * 64u;
    uint t0 = threadgroup_position_in_grid.y * 64u;
    if (h0 >= H || t0 >= T_len) return;

    threadgroup bfloat tg_w[64u * 64u];  // 8 KiB
    threadgroup float  tg_s[64u * 64u];  // 16 KiB -> 24 KiB total
    uint local_row = tid >> 1u, half_c = tid & 1u;

    // tX (left: [64_K, 64_T]) x tW^T (right: [64_K, 64_H]) -> cUp [64_H contiguous, 64_T]!
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tX = metal::tensor<device bfloat, metal::extents<int, 256, metal::dynamic_extent>, metal::tensor_inline>(
        (device bfloat*)mix_w, metal::extents<int, 256, metal::dynamic_extent>(int(T_len))
    );
    auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
        tg_w, metal::extents<int, 64, 64>()
    );
    auto tS = metal::tensor<threadgroup float, metal::extents<int, 64, 64>, metal::tensor_inline>(
        tg_s, metal::extents<int, 64, 64>()
    );
    auto x0 = tX.slice<64, 64>(0, int(t0));
    auto cUp = op.get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();

    // Each thread accumulates 8 tokens x 4 contiguous h dims in registers -> coalesced 128B reads of h_norm.
    const uint tok_g = tid >> 4u;       // 0..7 (8 tokens/pass, 8 passes = 64 tokens)
    const uint h_q = (tid & 15u) * 4u;  // 0, 4, ..., 60
    vec<ACC, 4> acc[8];
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) acc[p] = vec<ACC, 4>(0);

    for (uint c = 0u; c < 4u; ++c) {
        #pragma unroll
        for (uint16_t i = 0; i < cUp.get_capacity(); ++i) if (cUp.is_valid_element(i)) cUp[i] = 0.0f;
        uint row_idx = c * H + h0 + local_row;
        for (uint g = 0u; g < GPR; ++g) {
            threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(tg_w + local_row * 64u + half_c * 32u);
            float4 vs = float4(float(scales[(ulong)row_idx * GPR + g]));
            float4 vb = float4(float(biases[(ulong)row_idx * GPR + g]));
            const uint off = ((row_idx * GPR + g) * 2u + half_c) * BITS;
            q4_hc_unpack32<BITS>(wq + off, vs, vb, dst4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto xk = tX.slice<64, 64>(int(g * 64u), int(t0));
            op.run(xk, tW, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cUp.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
            const uint tl = p * 8u + tok_g;
            const uint tok = t0 + tl;
            if (tok < T_len) {
                const float4 uv = float4(bfloat4(*(const threadgroup float4*)(tg_s + tl * 64u + h_q)));
                const bfloat4 hv = *(const device bfloat4*)(h_norm + ulong(tok) * 8192ul + ulong(c) * H + h0 + h_q);
                if constexpr (BITS == 6) {
                    acc[p] = q4_hc_add(acc[p], uv, hv);
                } else {
                    const float4 wv = float4(1.0f) / (float4(1.0f) + metal::precise::exp(-uv));
                    acc[p] = fma(wv, float4(hv), acc[p]);
                }
            }
        }
        if (c < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        const uint tl = p * 8u + tok_g;
        const uint tok = t0 + tl;
        if (tok < T_len) {
            *(device bfloat4*)(mixed + ulong(tok) * H + h0 + h_q) = bfloat4(acc[p] * ACC(0.25f));
        }
    }
"""


@lru_cache(maxsize=1)
def _get_q4_hc_nax_dn_k():
    return mx.fast.metal_kernel(
        name="qwen4_hc_nax_dn_k64_8192",
        input_names=["X", "wq", "scales", "biases"],
        output_names=["mix_w", "inj"],
        header=_Q4_HC_NAX_HEADER,
        source=_Q4_HC_NAX_DN_SRC,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(maxsize=1)
def _get_q4_hc_nax_up_mix_k():
    return mx.fast.metal_kernel(
        name="qwen4_hc_nax_up_mix_coal_2048",
        input_names=["mix_w", "wq", "scales", "biases", "h_norm"],
        output_names=["mixed"],
        header=_Q4_HC_NAX_HEADER,
        source=_Q4_HC_NAX_UP_MIX_SRC,
        compile_options={"math_mode": "fast"},
    )


def run_q4_hc_nax(
    h_norm: mx.array,
    wq_d: mx.array,
    sc_d: mx.array,
    bi_d: mx.array,
    wq_u: mx.array,
    sc_u: mx.array,
    bi_u: mx.array,
    *,
    bits: int,
) -> tuple[mx.array, mx.array]:
    """Fuse Q6 or Q8 hyper-connection projections in two Metal 4 launches."""
    if bits not in (6, 8):
        raise ValueError("HC NAX requires Q6 or Q8 weights")
    lead = h_norm.shape[:-1]
    t_len = int(h_norm.size // 8192)
    h2 = mx.contiguous(h_norm).reshape(t_len, 8192)
    gy = (t_len + 63) // 64
    mix_w, inj = _get_q4_hc_nax_dn_k()(
        inputs=[h2, wq_d, sc_d, bi_d],
        template=[("BITS", bits)],
        grid=(5 * 128, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, 256), (t_len, 4)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    mixed = _get_q4_hc_nax_up_mix_k()(
        inputs=[mix_w, wq_u, sc_u, bi_u, h2],
        template=[("BITS", bits), ("ACC", mx.bfloat16 if bits == 6 else mx.float32)],
        grid=(32 * 128, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t_len, 2048)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return mixed.reshape(*lead, 2048), inj.reshape(*lead, 4)


def run_q4_hc_nax_q8(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u):
    return run_q4_hc_nax(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u, bits=8)


def _unpack_kv(parts: list[mx.array] | tuple, bits: int) -> mx.array:
    return mx.dequantize(*parts, group_size=32, bits=bits) if bits else parts[0]


def _gather_kv(parts, indices: mx.array, bits: int) -> mx.array:
    # [B, queries, selected] -> [B * queries, KV heads, selected, D]
    b, n, count = indices.shape
    heads = parts[0].shape[1]
    batches = mx.arange(b)[:, None, None, None]
    kv_heads = mx.arange(heads)[None, None, :, None]
    rows = [a[batches, kv_heads, indices[:, :, None, :]].reshape(b * n, heads, count, -1) for a in parts]
    return _unpack_kv(rows, bits)


def _select_qsa_indices(
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    offsets: mx.array | None,
    *,
    b: int,
    t: int,
    n: int,
    length: int,
    start: int,
    end: int,
    gs: int,
    budget: int,
    use_fused_score: bool,
    allow_argpartition: bool,
    for_union: bool = False,
) -> tuple[mx.array, mx.array]:
    """Return group IDs and causal counts, or expand them to token IDs and a mask with offsets."""
    counts = mx.arange(start + t + 1, start + t + n + 1)[None, :, None]
    complete = counts // gs
    n_groups = (start + t + n) // gs
    keep = min(budget // gs, n_groups)
    if keep == n_groups:
        selected = mx.broadcast_to(mx.arange(n_groups), (b, n, keep)).astype(mx.int32)
    else:
        iq_sub = iq if (t == 0 and n == length) else iq[:, t : t + n]
        bmax = None
        bmax_bw = None
        if use_fused_score:
            h_idx = int(iq.shape[2])
            d_idx = int(iq.shape[3])
            comp_i32 = mx.contiguous(complete.reshape(n).astype(mx.int32))
            # Share compiled ranks over 4096 consecutive token positions. Both
            # scorers mask groups beyond the causal boundary before reading keys.
            width = (n_groups + 1023) // 1024 * 1024 if allow_argpartition and n_groups >= 8192 else n_groups
            if h_idx == 4 and d_idx == 128 and n > 1:
                bw = block_topk_width(width, keep) if allow_argpartition else None
                use_bw = bw in (4, 8, 16, 32, 64) and (width % bw) == 0
                if (
                    n >= 8
                    and iq_sub.dtype == mx.bfloat16
                    and groups_c.dtype == mx.bfloat16
                    and _has_mpp()
                    and os.environ.get("LAMQ_QWEN4_NAX_QSA", "1") != "0"
                ):
                    bw_val = int(bw) if use_bw else 0
                    bmax_shape = (1, n, width // bw_val) if bw_val > 0 else (1,)
                    scores, bmax_out = _get_q4_qsa_score_nax_k()(
                        inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                        template=[("BW", bw_val)],
                        grid=(((width + 63) // 64) * 128, (n + 63) // 64, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(1, n, width), bmax_shape],
                        output_dtypes=[mx.float32, mx.float32],
                    )
                    if bw_val > 0:
                        # The paired SDPA kernel sorts the union by ID. It only needs the
                        # exact set of groups, so avoid sorting two wide rows by score.
                        if for_union and offsets is None and keep == 512 and width <= 65536 and bw_val in (4, 8, 16):
                            return select_group_ids(scores, bmax_out, bw_val), counts
                        bmax = bmax_out
                        bmax_bw = bw_val
                else:
                    # Prefer full vectors. Only odd tiles without a divisor need a tail.
                    rows = next((r for r in (4, 3, 2) if n % r == 0), 4)
                    threads = 128
                    grid = (((width + 63) // 64) * threads, (n + rows - 1) // rows, 1)
                    if use_bw:
                        scores, bmax = qsa_score_multi_bmax_kernel(
                            inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                            template=[("R", rows), ("PARTIAL", bool(n % rows)), ("BW", bw)],
                            grid=grid, threadgroup=(threads, 1, 1),
                            output_shapes=[(1, n, width), (1, n, width // bw)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        bmax_bw = bw
                    else:
                        scores = qsa_score_multi_kernel(
                            inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                            template=[("R", rows), ("PARTIAL", bool(n % rows))],
                            grid=grid, threadgroup=(threads, 1, 1),
                            output_shapes=[(1, n, width)],
                            output_dtypes=[mx.float32],
                        )[0]
            else:
                scores = _q4_qsa_score_k(
                    inputs=[mx.contiguous(iq_sub), groups_c, comp_i32, _u32(width, n)],
                    template=[("H", h_idx), ("D", d_idx)],
                    grid=(((width + 31) // 32) * 256, n, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1, n, width)],
                    output_dtypes=[mx.float32],
                )[0]
        else:
            assert keys_f32_t is not None
            candidates = mx.arange(n_groups)
            iq_tile = iq_sub.reshape(b, n * iq.shape[2], -1).astype(mx.float32)
            scores = mx.maximum(iq_tile @ keys_f32_t[:, :, :n_groups], 0).reshape(b, n, iq.shape[2], n_groups).sum(axis=2)
            scores = mx.where(candidates < complete, scores, -mx.inf)
        ranked = (
            block_topk_indices(scores, keep, block_maxima=bmax, block_width=bmax_bw)
            if allow_argpartition
            else None
        )
        if ranked is not None:
            selected = ranked.astype(mx.int32)
        elif allow_argpartition and n_groups > 2048:
            selected = mx.argpartition(-scores, keep, axis=-1)[..., :keep].astype(mx.int32)
        else:
            selected = mx.argsort(-scores, axis=-1)[..., :keep].astype(mx.int32)
    if offsets is None:
        return selected, counts
    tokens = (selected[..., None] * gs + offsets).reshape(b, n, keep * gs)
    tails = mx.broadcast_to(complete * gs + offsets, (b, n, gs))
    indices = mx.minimum(mx.concatenate([tokens, tails], axis=-1), end - 1).astype(mx.int32)
    valid = mx.concatenate([tokens < complete * gs, tails < counts], axis=-1)
    return indices, valid


def _qsa_dense_causal(
    q: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    bits: int,
    scale: float,
) -> mx.array:
    """Dense tiled causal SDPA for `q[B, H_q, T, D]` when total length `end <= budget`."""
    length = int(q.shape[2])
    k, v = (_unpack_kv([a[:, :, :end] for a in parts], bits) for parts in (k_parts, v_parts))
    tiles = []
    for t in range(0, length, 8):
        hi = min(t + 8, length)
        tiles.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, t:hi],
                k[:, :, : start + hi],
                v[:, :, : start + hi],
                scale=scale,
                mask="causal" if hi - t > 1 else None,
            )
        )
    return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=2)


def _qsa_score_tiles(length: int, tile: int, vector: bool):
    """Align uneven prefill tiles without changing which queries use split-K."""
    if length <= tile:
        yield 0, length
        return
    if not vector or tile < 16 or tile % 2 == 0 or tile % 3 == 0:
        for start in range(0, length, tile):
            yield start, min(tile, length - start)
        return

    # Only the last tile can contain eight or fewer queries here. It uses split-K.
    # Preserve that tail and fold any new short remainder into the previous tile.
    tail = length % tile
    stop = length - tail if tail <= 8 else length
    step = tile // 8 * 8
    start = 0
    while stop - start > step + 8:
        yield start, step
        start += step
    yield start, stop - start
    if stop < length:
        yield stop, tail


def _qsa_sparse_sdpa_fast(
    q: mx.array,
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    gs: int,
    budget: int,
    bits: int,
    use_fused_score: bool,
) -> mx.array:
    """Fused sparse-gather Metal SDPA for `q[1, 16, T, 256]` (bf16, GQA 8:1, `bits in {0, 4, 8}`)."""
    length = int(q.shape[2])
    h_idx = int(iq.shape[2])
    cap = int(k_parts[0].shape[2])
    n_groups_max = max(1, end // gs)
    # Fused scorer sums indexer heads in registers and writes (1, n, width) FP32 scores.
    score_row_bytes = n_groups_max * 4 if use_fused_score else (h_idx * n_groups_max * 4)
    use_nax_qsa = _has_mpp() and os.environ.get("LAMQ_QWEN4_NAX_QSA", "1") != "0"
    max_tile = 256 if use_nax_qsa else 64
    score_tile = max(4, min(max_tile, (16 << 20) // max(1, score_row_bytes)))
    kv_in = [*k_parts, *v_parts]
    vector = use_fused_score and h_idx == 4 and iq.shape[-1] == 128

    # When NAX sparse SDPA runs on prefill (length > 16, keeping T=1..16 decode/verify on FP32 scalar SDPA),
    # flush contiguous slabs whenever `keep = group_ids.shape[-1]` changes (e.g. crossing `indexer_budget`
    # mid-chunk) and dispatch BQ=2 (MQ=16) exact block-union NAX SDPA whenever `keep <= 512`.
    if use_nax_qsa and length > 16:
        slab_outputs: list[mx.array] = []
        gids_parts: list[mx.array] = []
        cnt_parts: list[mx.array] = []
        slab_start = 0
        slab_len = 0
        slab_keep = -1

        def _flush_nax_slab() -> None:
            nonlocal slab_len, slab_keep
            if not gids_parts:
                return
            all_gids = mx.contiguous(gids_parts[0] if len(gids_parts) == 1 else mx.concatenate(gids_parts, axis=1))
            all_cnts = mx.contiguous(cnt_parts[0] if len(cnt_parts) == 1 else mx.concatenate(cnt_parts, axis=1))
            q_sub = mx.contiguous(q if (slab_start == 0 and slab_len == length) else q[:, :, slab_start : slab_start + slab_len])
            keep_s = int(all_gids.shape[-1])
            if keep_s <= 512 and slab_len >= 2:
                n_pairs = (slab_len + 1) // 2
                max_u = min(1024, max(1, keep_s * 2))
                u_packed, u_counts = _get_q4_qsa_union_bq2_k()(
                    inputs=[all_gids, all_cnts, _u32(slab_len, keep_s, gs, max_u)],
                    grid=(n_pairs * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(n_pairs, max_u), (n_pairs,)],
                    output_dtypes=[mx.uint32, mx.uint32],
                )
                kern_bq2 = _make_qsa_sdpa_nax_bq2_kernel(bits, group_size=gs)
                out_s = kern_bq2(
                    inputs=[q_sub, *kv_in, u_packed, u_counts, all_cnts, _u32(slab_len, max_u, cap)],
                    grid=(128, n_pairs, 2),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(1, 16, slab_len, 256)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            else:
                count = (keep_s + 1) * gs
                kern = _make_qsa_sdpa_nax_kernel(bits, group_size=gs)
                out_s = kern(
                    inputs=[q_sub, *kv_in, all_gids, all_cnts, _u32(slab_len, count, cap)],
                    grid=(128, slab_len, 2),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(1, 16, slab_len, 256)],
                    output_dtypes=[mx.bfloat16],
                )[0]
            slab_outputs.append(out_s)
            gids_parts.clear()
            cnt_parts.clear()
            slab_len = 0
            slab_keep = -1

        for t, n in _qsa_score_tiles(length, score_tile, vector):
            group_ids, counts = _select_qsa_indices(
                iq, groups_c, keys_f32_t, None,
                b=1, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
                use_fused_score=use_fused_score, allow_argpartition=True, for_union=True,
            )
            cur_keep = int(group_ids.shape[-1])
            if gids_parts and cur_keep != slab_keep:
                _flush_nax_slab()
            if not gids_parts:
                slab_start = t
                slab_keep = cur_keep
            gids_parts.append(group_ids)
            cnt_parts.append(counts)
            slab_len += n
        _flush_nax_slab()
        return slab_outputs[0] if len(slab_outputs) == 1 else mx.concatenate(slab_outputs, axis=2)

    outputs = []
    for t, n in _qsa_score_tiles(length, score_tile, vector):
        group_ids, counts = _select_qsa_indices(
            iq, groups_c, keys_f32_t, None,
            b=1, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=True,
        )
        count = (group_ids.shape[-1] + 1) * gs
        plan = [mx.contiguous(group_ids), mx.contiguous(counts)]
        qt = mx.contiguous(q if (t == 0 and n == length) else q[:, :, t : t + n])
        if n <= 8:
            n_sp = 8
            kern = _make_qsa_sdpa_kernel(bits, split_k=True, group_size=gs)
            o_p, lse_p = kern(
                inputs=[qt, *kv_in, *plan, _u32(n, count, cap, n_sp)],
                grid=(256, n * 2, n_sp),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_sp, 16, n, 256), (n_sp, 16, n)],
                output_dtypes=[mx.float32, mx.float32],
            )
            outputs.append(_qsa_split_merge_c(o_p, lse_p))
        else:
            kern = _make_qsa_sdpa_kernel(bits, split_k=False, group_size=gs)
            out = kern(
                inputs=[qt, *kv_in, *plan, _u32(n, count, cap)],
                grid=(256, n, 2),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 16, n, 256)],
                output_dtypes=[mx.bfloat16],
            )[0]
            outputs.append(out)
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _qsa_sparse_sdpa_fallback(
    q: mx.array,
    iq: mx.array,
    groups_c: mx.array,
    keys_f32_t: mx.array | None,
    offsets: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    end: int,
    gs: int,
    budget: int,
    bits: int,
    scale: float,
    use_fused_score: bool,
) -> mx.array:
    """Generic gather + MLX SDPA fallback for `q[B, H_q, T, D]` on CPU, `B > 1`, or non-256 dims."""
    b, heads, length, dim = q.shape
    row_bytes = sum(a.shape[-1] * a.itemsize for parts in (k_parts, v_parts) for a in parts)
    if bits:
        row_bytes += 2 * dim * q.itemsize
    gather_bytes = b * k_parts[0].shape[1] * (budget + gs) * row_bytes
    tile_cap = (48 << 20) if length <= 8 else (16 << 20)
    gather_tile = max(1, min(16, tile_cap // gather_bytes))
    outputs = []
    for t in range(0, length, 16):
        n = min(16, length - t)
        indices, valid = _select_qsa_indices(
            iq, groups_c, keys_f32_t, offsets,
            b=b, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=False,
        )
        for lo in range(0, n, gather_tile):
            hi = min(lo + gather_tile, n)
            batch = b * (hi - lo)
            qt = q[:, :, t + lo : t + hi].transpose(0, 2, 1, 3).reshape(batch, heads, 1, dim)
            kt, vt = (_gather_kv(parts, indices[:, lo:hi], bits) for parts in (k_parts, v_parts))
            out = mx.fast.scaled_dot_product_attention(
                qt, kt, vt, scale=scale, mask=valid[:, lo:hi].reshape(batch, 1, 1, -1),
            )
            if length > gather_tile:
                mx.eval(out)
            outputs.append(out.reshape(b, hi - lo, heads, dim).transpose(0, 2, 1, 3))
            del kt, vt
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def _qsa_attention(
    q: mx.array,
    iq: mx.array,
    groups: mx.array,
    k_parts: list[mx.array] | tuple,
    v_parts: list[mx.array] | tuple,
    *,
    start: int,
    gs: int,
    budget: int,
    bits: int,
) -> mx.array:
    """Qwen Sparse Attention on `q[B, H_q, T, D]`, indexer queries `iq[B, T, H_idx, D_idx]`,
    pooled indexer keys `groups[B, G, D_idx]`, and KV buffers `k_parts`/`v_parts` (`[B, H_kv, cap, D]`).
    """
    b, heads, length, dim = q.shape
    end = start + length
    scale = dim**-0.5
    if end <= budget:
        return _qsa_dense_causal(q, k_parts, v_parts, start=start, end=end, bits=bits, scale=scale)

    is_gpu = mx.default_device() == mx.gpu
    use_fast_qsa = (
        b == 1
        and heads == 16
        and k_parts[0].shape[1] == 2
        and dim == 256
        and bits in (0, 4, 8)
        and q.dtype == mx.bfloat16
        and is_gpu
    )
    h_idx, d_idx = int(iq.shape[2]), int(iq.shape[3])
    use_fused_score = (
        b == 1
        and is_gpu
        and (d_idx % 32) == 0
        and d_idx > 0
        and h_idx * d_idx <= 4096
        and (end // gs) > (budget // gs)
    )
    groups_c = mx.contiguous(groups) if use_fused_score else groups
    keys_f32_t = (
        None
        if (use_fused_score or end // gs <= budget // gs)
        else groups[:, : end // gs].astype(mx.float32).transpose(0, 2, 1)
    )
    if use_fast_qsa:
        return _qsa_sparse_sdpa_fast(
            q, iq, groups_c, keys_f32_t, k_parts, v_parts,
            start=start, end=end, gs=gs, budget=budget, bits=bits, use_fused_score=use_fused_score,
        )
    return _qsa_sparse_sdpa_fallback(
        q, iq, groups_c, keys_f32_t, mx.arange(gs), k_parts, v_parts,
        start=start, end=end, gs=gs, budget=budget, bits=bits, scale=scale, use_fused_score=use_fused_score,
    )


def _qsa_live_kv_attention(
    q: mx.array,
    iq: mx.array,
    groups: mx.array,
    live_layer,
    *,
    start: int,
    gs: int,
    budget: int,
) -> mx.array:
    """Qwen Sparse Attention over a live `Qwen4SympQE8Layer` (dense tail or zero-sync GPU LRU E8)."""
    length = int(q.shape[2])
    end = start + length
    if end <= budget and live_layer.n_compressed == 0:
        return live_layer.dense_causal_attention(q, start=start, end=end)

    h_idx, d_idx = int(iq.shape[2]), int(iq.shape[3])
    use_fused_score = (
        mx.default_device() == mx.gpu
        and (d_idx % 32) == 0
        and d_idx > 0
        and h_idx * d_idx <= 4096
        and (end // gs) > (budget // gs)
    )
    groups_c = mx.contiguous(groups) if use_fused_score else groups
    keys_f32_t = (
        None
        if (use_fused_score or end // gs <= budget // gs)
        else groups[:, : end // gs].astype(mx.float32).transpose(0, 2, 1)
    )
    n_groups_max = max(1, end // gs)
    score_row_bytes = n_groups_max * 4 if use_fused_score else (h_idx * n_groups_max * 4)
    score_tile = max(4, min(64, (16 << 20) // max(1, score_row_bytes)))
    vector = use_fused_score and h_idx == 4 and iq.shape[-1] == 128
    if length <= 8:
        group_ids, counts = _select_qsa_indices(
            iq, groups_c, keys_f32_t, None,
            b=1, t=0, n=length, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=True,
        )
        return live_layer.sparse_attention_tile(q, group_ids, counts, gs=gs)

    # Prefill path: batch score tiles into slabs of up to 256 queries so unique E8 groups
    # are decoded once per slab via O(1) group bitmap + Transform-Space prefill SDPA.
    outputs = []
    slab_gids: list[mx.array] = []
    slab_counts: list[mx.array] = []
    slab_start = 0
    slab_len = 0
    slab_keep = 0

    def _flush_slab() -> None:
        nonlocal slab_len, slab_keep
        if not slab_gids:
            return
        g_cat = slab_gids[0] if len(slab_gids) == 1 else mx.concatenate(slab_gids, axis=1)
        c_cat = slab_counts[0] if len(slab_counts) == 1 else mx.concatenate(slab_counts, axis=1)
        q_sub = q if (slab_start == 0 and slab_len == length) else q[:, :, slab_start : slab_start + slab_len]
        outputs.append(live_layer.sparse_prefill_slab(q_sub, g_cat, c_cat, gs=gs))
        slab_gids.clear()
        slab_counts.clear()
        slab_len = 0
        slab_keep = 0

    for t, n in _qsa_score_tiles(length, score_tile, vector):
        group_ids, counts = _select_qsa_indices(
            iq, groups_c, keys_f32_t, None,
            b=1, t=t, n=n, length=length, start=start, end=end, gs=gs, budget=budget,
            use_fused_score=use_fused_score, allow_argpartition=True,
        )
        cur_keep = int(group_ids.shape[-1])
        if slab_gids and (slab_len + n > 256 or cur_keep != slab_keep):
            _flush_slab()
        if not slab_gids:
            slab_start = t
            slab_keep = cur_keep
        slab_gids.append(group_ids)
        slab_counts.append(counts)
        slab_len += n
    _flush_slab()
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


def build_qwen4_tree_plan(tree, *, start_pos: int, delta: int = 0) -> dict:
    """Precompute shared GDN/QSA/PLE index tables for one DFS-preorder `SpecTree` (`T <= 16`)."""
    t_size = int(tree.size)
    parents = list(tree.parents)
    child_counts = list(tree.child_counts)
    depths = [0] * t_size
    for u in range(1, t_size):
        depths[u] = depths[parents[u]] + 1
    rope_pos = [start_pos + delta + d for d in depths]
    gdn_anc = np.empty((t_size, 3), dtype=np.int32)
    anc_paths: list[list[int]] = []
    for u in range(t_size):
        a2 = parents[u]
        a1 = parents[a2] if a2 >= 0 else a2 - 1
        a0 = parents[a1] if a1 >= 0 else a1 - 1
        gdn_anc[u, 0] = a0
        gdn_anc[u, 1] = a1
        gdn_anc[u, 2] = a2
        anc_paths.append(tree.path_to(u))
    return {
        "tree": tree,
        "size": t_size,
        "parents": parents,
        "child_counts": child_counts,
        "depths": depths,
        "max_depth": max(depths),
        "rope_pos": rope_pos,
        "anc_paths": anc_paths,
        "tree_mask": list(tree.tree_mask),
        "max_stack": int(tree.max_stack),
        "parents_mx": mx.array(parents, dtype=mx.int32),
        "child_counts_mx": mx.array(child_counts, dtype=mx.uint32),
        "gdn_conv_anc_mx": mx.array(gdn_anc, dtype=mx.int32),
    }


def _qsa_tree_attention(
    q: mx.array,
    iq: mx.array,
    ik_tree: mx.array,
    groups: mx.array | None,
    raw_ring_old: mx.array | None,
    k_parts: list[mx.array] | tuple | None,
    v_parts: list[mx.array] | tuple | None,
    live_layer,
    *,
    start: int,
    gs: int,
    budget: int,
    bits: int,
    tree_plan: dict,
    idx_k_norm: mx.array,
    eps: float,
    cos_table: mx.array,
    sin_table: mx.array,
    delta: int,
    raw_ring_size: int,
    apply_rope_fn,
    rms_norm_fn,
) -> mx.array:
    """Bit-exact QSA attention for a compact DFS-preorder verification tree (`T <= 16`)."""
    t_size = int(tree_plan["size"])
    max_end = start + int(tree_plan["max_depth"]) + 1
    scale = int(q.shape[-1]) ** -0.5

    # Dense causal-tree path when every node's logical sequence fits within `budget`.
    if max_end <= budget and (live_layer is None or live_layer.n_compressed == 0):
        total_kv = start + t_size
        if live_layer is not None:
            from ..common.kv_tans import fp8_e8m0_to_f32_mx
            k_all = fp8_e8m0_to_f32_mx(live_layer.tail_k[:, :total_kv], live_layer.tail_ks[:, :total_kv]).astype(mx.bfloat16)[None]
            v_all = fp8_e8m0_to_f32_mx(live_layer.tail_v[:, :total_kv], live_layer.tail_vs[:, :total_kv]).astype(mx.bfloat16)[None]
        else:
            assert k_parts is not None and v_parts is not None
            k_all = _unpack_kv([a[:, :, :total_kv] for a in k_parts], bits)
            v_all = _unpack_kv([a[:, :, :total_kv] for a in v_parts], bits)
        mask_np = np.zeros((t_size, total_kv), dtype=bool)
        if start > 0:
            mask_np[:, :start] = True
        for u, m_bits in enumerate(tree_plan["tree_mask"]):
            for anc in range(t_size):
                if (m_bits >> anc) & 1:
                    mask_np[u, start + anc] = True
        return mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=scale, mask=mx.array(mask_np)[None, None, :, :],
        )

    # Sparse QSA tree path (`ctx > budget`): exact per-node top-k selection including any
    # newly completed 4-token groups along each branch's ancestor path!
    g_past = start // gs
    rem_past = start % gs
    keep = min(budget // gs, g_past)
    is_gpu = mx.default_device() == mx.gpu
    h_idx, d_idx = int(iq.shape[2]), int(iq.shape[3])

    # Extract pre-tree partial-group raw indexer keys [g_past*gs .. start-1] (0..3 rows).
    if rem_past > 0:
        assert raw_ring_old is not None
        prev_slots = mx.arange(g_past * gs, start) % raw_ring_size
        ik_pre = mx.take(raw_ring_old, prev_slots, axis=1)[0, :, :d_idx]  # (rem_past, d_idx)
    else:
        ik_pre = None

    # Build exact per-node sequence of tokens from `g_past * gs` up to node `u`.
    anc_paths: list[list[int]] = tree_plan["anc_paths"]
    max_extra_g = 0
    node_extra_groups: list[list[list[int]]] = []  # physical cache slots for each extra group
    node_tails: list[list[int]] = []               # physical cache slots for partial tail
    extra_group_ik: list[tuple[int, int, mx.array, int]] = []  # (node_u, g_rel, 4xD ik, first_abs_pos)
    for u in range(t_size):
        phys_seq = list(range(g_past * gs, start)) + [start + anc for anc in anc_paths[u]]
        n_eg = len(phys_seq) // gs
        if n_eg > max_extra_g:
            max_extra_g = n_eg
        eg_list: list[list[int]] = []
        for g_rel in range(n_eg):
            grp_phys = phys_seq[g_rel * gs : (g_rel + 1) * gs]
            eg_list.append(grp_phys)
            # Gather exact 4 raw `ik` rows (from `ik_pre` if < start else `ik_tree[0, p - start]`).
            rows_ik = []
            for p_slot in grp_phys:
                if p_slot < start:
                    assert ik_pre is not None
                    rows_ik.append(ik_pre[p_slot - g_past * gs])
                else:
                    rows_ik.append(ik_tree[0, p_slot - start])
            first_abs = (g_past + g_rel) * gs + delta
            extra_group_ik.append((u, g_rel, mx.stack(rows_ik, axis=0), first_abs))
        node_extra_groups.append(eg_list)
        node_tails.append(phys_seq[n_eg * gs :])

    # Score all `t_size` queries against `g_past` shared past groups in ONE kernel call.
    assert groups is not None
    use_fused_score = (
        is_gpu and (d_idx % 32) == 0 and d_idx > 0 and h_idx * d_idx <= 4096 and g_past > 0
    )
    if g_past > 0:
        if use_fused_score:
            comp_i32 = mx.full((t_size,), g_past, dtype=mx.int32)
            groups_c = mx.contiguous(groups)
            if h_idx == 4 and d_idx == 128 and t_size > 1:
                rows = next((r for r in (4, 3, 2) if t_size % r == 0), 4)
                threads = 128
                grid = (((g_past + 63) // 64) * threads, (t_size + rows - 1) // rows, 1)
                scores_past = qsa_score_multi_kernel(
                    inputs=[mx.contiguous(iq), groups_c, comp_i32, _u32(g_past, t_size)],
                    template=[("R", rows), ("PARTIAL", bool(t_size % rows))],
                    grid=grid, threadgroup=(threads, 1, 1),
                    output_shapes=[(1, t_size, g_past)], output_dtypes=[mx.float32],
                )[0]
            else:
                scores_past = _q4_qsa_score_k(
                    inputs=[mx.contiguous(iq), groups_c, comp_i32, _u32(g_past, t_size)],
                    template=[("H", h_idx), ("D", d_idx)],
                    grid=(((g_past + 31) // 32) * 256, t_size, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1, t_size, g_past)], output_dtypes=[mx.float32],
                )[0]
        else:
            keys_f32_t = groups[:, :g_past].astype(mx.float32).transpose(0, 2, 1)
            iq_tile = iq.reshape(1, t_size * h_idx, -1).astype(mx.float32)
            scores_past = mx.maximum(iq_tile @ keys_f32_t, 0).reshape(1, t_size, h_idx, g_past).sum(axis=2)
    else:
        scores_past = mx.zeros((1, t_size, 0), dtype=mx.float32)

    # Append exact scores for the <= 2 newly completed per-branch groups (literally <= 16 vectors).
    if max_extra_g > 0 and extra_group_ik:
        stacked_raw = mx.stack([item[2] for item in extra_group_ik], axis=0)  # (M, gs, d_idx)
        pooled = mx.mean(stacked_raw.astype(mx.float32), axis=1).astype(ik_tree.dtype)  # (M, d_idx)
        pooled = rms_norm_fn(pooled, idx_k_norm, eps)
        pos_mx = mx.array([item[3] for item in extra_group_ik], dtype=mx.int32)
        g_cos = cos_table[pos_mx][None]  # (1, M, rope_dim)
        g_sin = sin_table[pos_mx][None]
        pooled_r = apply_rope_fn(pooled[None, :, None, :], None, g_cos, g_sin, axis=2)[0, :, 0, :].astype(mx.float32)
        iq_f32 = iq[0].astype(mx.float32)  # (T, H_idx, D_idx)
        u_idx = mx.array([item[0] for item in extra_group_ik], dtype=mx.int32)
        # ReLU(iq[u] @ pooled_r[m]).sum(head)
        dots = mx.maximum(mx.sum(iq_f32[u_idx] * pooled_r[:, None, :], axis=-1), 0.0).sum(axis=-1)
        extra_np = np.full((t_size, max_extra_g), -np.inf, dtype=np.float32)
        dots_np = np.asarray(dots, dtype=np.float32)
        for m_i, (u_i, g_rel, _, _) in enumerate(extra_group_ik):
            extra_np[u_i, g_rel] = dots_np[m_i]
        scores_all = mx.concatenate([scores_past, mx.array(extra_np)[None]], axis=-1)
    else:
        scores_all = scores_past

    total_g = int(scores_all.shape[-1])
    keep_eff = min(budget // gs, total_g)
    if keep_eff == total_g:
        sel_g = mx.broadcast_to(mx.arange(total_g, dtype=mx.int32), (1, t_size, keep_eff))
    else:
        ranked = block_topk_indices(scores_all, keep_eff)
        if ranked is not None:
            sel_g = ranked.astype(mx.int32)
        elif total_g > 2048:
            sel_g = mx.argpartition(-scores_all, keep_eff, axis=-1)[..., :keep_eff].astype(mx.int32)
        else:
            sel_g = mx.argsort(-scores_all, axis=-1)[..., :keep_eff].astype(mx.int32)

    # Expand selected group IDs + per-node partial tails into exact physical cache indices.
    k_sel = (keep_eff + 1) * gs
    sel_g_np = np.asarray(sel_g[0], dtype=np.int32)  # (T, keep_eff)
    idx_np = np.zeros((1, t_size, k_sel), dtype=np.int32)
    val_np = np.zeros((1, t_size, k_sel), dtype=np.uint8)
    offs_4 = np.arange(gs, dtype=np.int32)
    for u in range(t_size):
        g_row = sel_g_np[u]
        n_eg = len(node_extra_groups[u])
        valid_g = (g_row >= 0) & (g_row < g_past + n_eg)
        # Fast vectorized fill for past groups `< g_past`
        past_m = valid_g & (g_row < g_past)
        if np.any(past_m):
            p_pos = np.flatnonzero(past_m)
            toks = (g_row[p_pos, None] * gs + offs_4[None, :]).reshape(-1)
            dst_cols = (p_pos[:, None] * gs + offs_4[None, :]).reshape(-1)
            idx_np[0, u, dst_cols] = toks
            val_np[0, u, dst_cols] = 1
        extra_m = valid_g & (g_row >= g_past)
        if np.any(extra_m):
            for col in np.flatnonzero(extra_m).tolist():
                grp_phys = node_extra_groups[u][int(g_row[col]) - g_past]
                base_c = col * gs
                for j, p_slot in enumerate(grp_phys):
                    idx_np[0, u, base_c + j] = p_slot
                    val_np[0, u, base_c + j] = 1
        tail_phys = node_tails[u]
        t_base = keep_eff * gs
        for j, p_slot in enumerate(tail_phys):
            idx_np[0, u, t_base + j] = p_slot
            val_np[0, u, t_base + j] = 1

    if live_layer is not None:
        sel_u32 = np.where(val_np != 0, idx_np.astype(np.uint32), np.uint32(0xFFFFFFFF))
        if live_layer.n_compressed == 0:
            return live_layer._sparse_fp8_explicit(q, mx.array(sel_u32, mx.uint32))
        return live_layer._sparse_decode_zerosync(q, mx.array(sel_u32, mx.uint32))

    assert k_parts is not None and v_parts is not None
    idx_mx = mx.array(idx_np, dtype=mx.int32)
    val_mx = mx.array(val_np, dtype=mx.uint8)
    use_fast_qsa = (
        int(q.shape[1]) == 16
        and int(k_parts[0].shape[1]) == 2
        and int(q.shape[-1]) == 256
        and bits in (0, 4, 8)
        and q.dtype == mx.bfloat16
        and is_gpu
    )
    if use_fast_qsa:
        n_sp = 8
        cap = int(k_parts[0].shape[2])
        kern = _make_qsa_sdpa_kernel(bits, split_k=True, group_size=None)
        o_p, lse_p = kern(
            inputs=[mx.contiguous(q), *k_parts, *v_parts, idx_mx, val_mx, _u32(t_size, k_sel, cap, n_sp)],
            grid=(256, t_size * 2, n_sp),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_sp, 16, t_size, 256), (n_sp, 16, t_size)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return _qsa_split_merge_c(o_p, lse_p)

    # CPU / generic fallback
    kt = _gather_kv(k_parts, idx_mx, bits)
    vt = _gather_kv(v_parts, idx_mx, bits)
    qt = q.transpose(0, 2, 1, 3).reshape(t_size, int(q.shape[1]), 1, int(q.shape[-1]))
    out = mx.fast.scaled_dot_product_attention(
        qt, kt, vt, scale=scale, mask=(val_mx != 0).reshape(t_size, 1, 1, -1),
    )
    return out.reshape(1, t_size, int(q.shape[1]), int(q.shape[-1])).transpose(0, 2, 1, 3)


__all__ = [
    "_gather_kv",
    "_get_q4_gdn_post_k",
    "_make_qsa_sdpa_kernel",
    "_q4_gdn_pre_dyn_k",
    "_q4_gdn_pre_dyn_tiled_k",
    "_q4_gdn_pre_k",
    "_q4_gdn_pre_multi_k",
    "_q4_gdn_pre_tree_k",
    "_q4_gdn_rollback_ab_k",
    "_q4_gdn_rollback_path_ab_k",
    "_q4_gdn_step_ab_k",
    "_q4_gdn_step_dyn_ab_k",
    "_q4_gdn_step_dyn_k",
    "_q4_gdn_step_k",
    "_q4_gdn_step_multi_ab_k",
    "_q4_gdn_step_multi_k",
    "_q4_gdn_step_tiled_ab_k",
    "_q4_gdn_step_tree_ab_k",
    "_q4_hc_combine_norm_k",
    "_q4_moe_gather_reduce_hc_combine_norm_k",
    "_q4_moe_reduce_hc_combine_norm_k",
    "_q4_qsa_score_k",
    "_q4_rht2048_k",
    "_q4_rht2048_multi_k",
    "_q4_swiglu_rht512_k",
    "_qsa_attention",
    "_qsa_live_kv_attention",
    "_qsa_split_merge_c",
    "_qsa_tree_attention",
    "_run_q4_gdn_chunk_nax",
    "_unpack_kv",
    "build_qwen4_tree_plan",
    "run_q4_hc_nax",
    "run_q4_hc_nax_q8",
]
