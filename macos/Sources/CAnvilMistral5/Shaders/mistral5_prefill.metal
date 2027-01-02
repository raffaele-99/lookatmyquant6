#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// ============================================================================
// Mistral 5 Nano Native Metal 4 NAX Batched GPU Prefill Kernels (T = 1..512)
//   - Section 1: Batched NAX Linear Projections (BF16, BF12, Q8/Q6/Q4, FusedLM6, LM6_RAW)
//   - Section 2: Batched GDP (Causal Conv1D + NAX B=16 Chunkwise Householder Delta + Gate RMSNorm)
//   - Section 3: Batched DSA (Zero-Score-Buffer NAX Indexer Top-K + NAX BK=64 Shared-KV MQA)
//   - Section 4: Batched MoE (Contiguous Gather + SRAM-LUT NAX Mixed-Rate W1/W2)
// ============================================================================

struct M5PfDims4 {
    uint T;
    uint M;
    uint K;
    uint aux;
};

struct M5PfScaledDims {
    uint T;
    uint M;
    uint K;
    float scale;
};

struct M5PfBf12Params {
    uint m0;
    uint m_cnt;
    uint K;
    uint e_base;
};

struct M5PfGdpParams {
    uint T;
    uint H;
    uint qkv_stride;
    uint n_chunks;
};

struct M5PfIdxParams {
    uint pos0;
    uint T;
    uint n_keys;
    uint n_blks;
    uint topk;
    uint k_pad;
    uint eq_cap;
    uint _pad;
};

struct M5PfMqaParams {
    uint pos0;
    uint T;
    uint topk;
    uint sparse;
};

struct M5PfMoeTile {
    uint u;
    uint t0;
};

struct M5PfMoeParams {
    uint n_tiles;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ============================================================================
// Section 1: Batched Linear Helpers & Metal 4 NAX GEMMs
// ============================================================================

// Generic power-of-2 Sylvester RHT for small synthetic dims (N <= 2048) -> FP16
kernel void m5_prefill_fwht_small_bf16_to_f16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  signs [[buffer(1)]],
    device half*         out   [[buffer(2)]],
    constant uint&       N     [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tg[2048];
    const ulong base = (ulong)row * N;
    for (uint i = tid; i < N; i += 256u) tg[i] = (float)x[base + i] * signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 1u; st < N; st <<= 1u) {
        for (uint idx = tid; idx < (N >> 1u); idx += 256u) {
            uint blk = idx / st;
            uint off = idx - blk * st;
            uint i0 = blk * (st << 1u) + off;
            uint i1 = i0 + st;
            float a = tg[i0], b = tg[i1];
            tg[i0] = a + b;
            tg[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_s = rsqrt((float)N);
    for (uint i = tid; i < N; i += 256u) out[base + i] = (half)(tg[i] * inv_s);
}

inline bfloat4 m5_pf_bf12_unpack4_bf16(uint s, uint c16, ushort eb7) {
    const ushort4 sv = ushort4(as_type<uchar4>(s));
    const ushort4 cv = ushort4(
        ushort(c16 & 15u),
        ushort((c16 >> 4u) & 15u),
        ushort((c16 >> 8u) & 15u),
        ushort((c16 >> 12u) & 15u)
    );
    const ushort4 h = ((sv & ushort(0x80u)) << 8u) | (sv & ushort(0x7Fu)) | (eb7 + (cv << 7u));
    return as_type<bfloat4>(select(h, ushort4(0u), cv == ushort(15u)));
}

// Exact bit-accurate BF12 slab unpack -> BF16 [m_cnt, K] (1 SG per row, 4 SGs/TG).
// Grid: (ceil(m_cnt / 4), 1, 1), TG: (128, 1, 1).
kernel void m5_prefill_bf12_unpack_bf16(
    const device uint*      sm      [[buffer(0)]],
    const device uint*      c4      [[buffer(1)]],
    const device uint*      esc     [[buffer(2)]],
    const device uint*      row_ptr [[buffer(3)]],
    device bfloat*          w_out   [[buffer(4)]],
    constant M5PfBf12Params& p      [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint local_row = tg_id * 4u + sg;
    if (local_row >= p.m_cnt) return;
    const uint row = p.m0 + local_row;
    const uint K = p.K;
    const ushort eb7 = ushort(p.e_base << 7u);
    const device uint* sm_r = sm + (ulong)row * (K >> 2u);
    const device uint* c4_r = c4 + (ulong)row * (K >> 3u);
    device bfloat* dst = w_out + (ulong)local_row * K;

    const uint k_vec = K & ~511u;
    for (uint col = lane * 16u; col < k_vec; col += 512u) {
        const uint4 smv = *(const device uint4*)(sm_r + (col >> 2u));
        const uint2 ccv = *(const device uint2*)(c4_r + (col >> 3u));
        device bfloat4* dp = (device bfloat4*)(dst + col);
        dp[0] = m5_pf_bf12_unpack4_bf16(smv.x, ccv.x & 0xFFFFu, eb7);
        dp[1] = m5_pf_bf12_unpack4_bf16(smv.y, ccv.x >> 16u, eb7);
        dp[2] = m5_pf_bf12_unpack4_bf16(smv.z, ccv.y & 0xFFFFu, eb7);
        dp[3] = m5_pf_bf12_unpack4_bf16(smv.w, ccv.y >> 16u, eb7);
    }
    for (uint col = k_vec + lane * 8u; col < K; col += 256u) {
        const uint2 smv = *(const device uint2*)(sm_r + (col >> 2u));
        const uint cc = c4_r[col >> 3u];
        device bfloat4* dp = (device bfloat4*)(dst + col);
        dp[0] = m5_pf_bf12_unpack4_bf16(smv.x, cc & 0xFFFFu, eb7);
        dp[1] = m5_pf_bf12_unpack4_bf16(smv.y, cc >> 16u, eb7);
    }
    simdgroup_barrier(mem_flags::mem_device);
    const uint p0 = row_ptr[row], p1 = row_ptr[row + 1u];
    for (uint idx = p0 + lane; idx < p1; idx += 32u) {
        const uint ep = esc[idx];
        const uint col = ep & 0xFFFFu;
        const float ev = as_type<float>(ep & 0xFFFF0000u);
        dst[col] = (bfloat)((float)dst[col] + ev);
    }
}

// Fast scaled BF16 -> FP32 projection for tiny M <= 16 (e.g. idx_weights_proj [4, 3072]).
// Grid: (T, 1, 1), TG: (128, 1, 1) (4 SGs, each SG handles rows m = sg, sg + 4, ...).
kernel void m5_prefill_bf16_tiny_sf32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float*        y [[buffer(2)]],
    constant M5PfScaledDims& d [[buffer(3)]],
    uint tok  [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tok >= d.T) return;
    const device bfloat* xr = x + (ulong)tok * d.K;
    for (uint m = sg; m < d.M; m += 4u) {
        const device bfloat* wr = w + (ulong)m * d.K;
        float acc = 0.0f;
        for (uint c = lane * 4u; c < d.K; c += 128u) {
            acc += dot(float4(*(const device bfloat4*)(xr + c)), float4(*(const device bfloat4*)(wr + c)));
        }
        float s = simd_sum(acc) * d.scale;
        if (lane == 0u) y[(ulong)tok * d.M + m] = s;
    }
}

inline void m5_pf_unpack_q6_16(
    uint u0, uint u1, uint u2,
    thread float4 &q0, thread float4 &q1, thread float4 &q2, thread float4 &q3
) {
    q0 = float4((float)(u0 & 63u), (float)((u0 >> 6u) & 63u), (float)((u0 >> 12u) & 63u), (float)((u0 >> 18u) & 63u));
    const uint c4 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
    q1 = float4((float)(c4 & 63u), (float)((c4 >> 6u) & 63u), (float)((c4 >> 12u) & 63u), (float)((c4 >> 18u) & 63u));
    const uint c8 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    q2 = float4((float)(c8 & 63u), (float)((c8 >> 6u) & 63u), (float)((c8 >> 12u) & 63u), (float)((c8 >> 18u) & 63u));
    const uint c12 = u2 >> 8u;
    q3 = float4((float)(c12 & 63u), (float)((c12 >> 6u) & 63u), (float)((c12 >> 12u) & 63u), (float)((c12 >> 18u) & 63u));
}

#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;

// NAX Dense BF16 GEMM (BM=32, BN=64 per SG x 4 SGs = 256 cols/TG, BK=32) -> BF16 or scaled FP32.
// Grid: (ceil(M / 256), ceil(T / 32), 1), TG: (128, 1, 1).
template <typename OutT, bool SCALED>
inline void impl_pf_nax_bf16_gemm(
    const device bfloat* X,
    const device bfloat* W,
    device OutT*         Y,
    uint T, uint M, uint K, float scale,
    uint2 tg, uint sg
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const int t0 = (int)tg.y * BM;
    const int m0 = (int)(tg.x * 4u + sg) * BN;
    if (t0 >= (int)T || m0 >= (int)M) return;
    const int rows = min(BM, (int)T - t0);
    const int cols = min(BN, (int)M - m0);

    using ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using str_t = array<int64_t, 2>;
    using tens_t = tensor<device bfloat, ext_t, tensor_inline>;

    tens_t tX((device bfloat*)(X + (int64_t)t0 * K), ext_t((int)K, rows), str_t{1, (int)K});
    tens_t tW((device bfloat*)(W + (int64_t)m0 * K), ext_t((int)K, cols), str_t{1, (int)K});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto x0 = tX.template slice<BK, BM>(0, 0);
    auto w0 = tW.template slice<BK, BN>(0, 0);
    auto D = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i)
        if (D.is_valid_element(i)) D[i] = 0.0f;

    if (rows == BM && cols == BN && (K & 31u) == 0u) {
        for (int k = 0; k < (int)K; k += BK) {
            auto xk = tX.template slice<BK, BM>(k, 0);
            auto wk = tW.template slice<BK, BN>(k, 0);
            op.run(xk, wk, D);
        }
    } else {
        for (int k = 0; k < (int)K; k += BK) {
            const int klen = min(BK, (int)K - k);
            tens_t vX((device bfloat*)(X + (int64_t)t0 * K + k), ext_t(klen, rows), str_t{1, (int)K});
            tens_t vW((device bfloat*)(W + (int64_t)m0 * K + k), ext_t(klen, cols), str_t{1, (int)K});
            op.run(vX, vW, D);
        }
    }
    #pragma unroll
    for (uint16_t i = 0; i < D.get_capacity(); ++i) {
        if (D.is_valid_element(i)) {
            auto idx = D.get_multidimensional_index(i);
            const int col = (int)idx[0], tok = (int)idx[1];
            if (tok < rows && col < cols) {
                float val = SCALED ? (D[i] * scale) : D[i];
                Y[(ulong)(t0 + tok) * M + (m0 + col)] = (OutT)val;
            }
        }
    }
}

kernel void m5_prefill_nax_bf16_bf16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant M5PfDims4& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]
) { impl_pf_nax_bf16_gemm<bfloat, false>(X, W, Y, d.T, d.M, d.K, 1.0f, tg, sg); }

kernel void m5_prefill_nax_bf16_sf32(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant M5PfScaledDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]
) { impl_pf_nax_bf16_gemm<float, true>(X, W, Y, d.T, d.M, d.K, d.scale, tg, sg); }

// NAX Quantized Q8/Q6/Q4 (group_size=64) Prefill GEMM: MT=64 rows, NT=64 tokens, KT=64, 4 SGs (8 KiB SRAM).
// Amortizes dequantization over 64 tokens (4x fewer weight reads than BM=16).
// Grid: (ceil(M / 64), ceil(T / 64), 1), TG: (128, 1, 1).
template <uint BITS, typename OutT>
inline void impl_pf_nax_quant_g64_gemm(
    const device bfloat* X,
    const device uint*   wq,
    const device bfloat* scales,
    const device bfloat* biases,
    device OutT*         Y,
    M5PfDims4            d,
    uint2                tg,
    uint                 tid,
    threadgroup bfloat*  tg_w // [64 * 64]
) {
    constexpr int MT = 64, NT = 64, KT = 64;
    const int T = (int)d.T, M = (int)d.M, K = (int)d.K;
    const int m0 = (int)tg.x * MT;
    const int t0 = (int)tg.y * NT;
    if (m0 >= M || t0 >= T) return;
    const int cols = min(MT, M - m0);
    const int rows = min(NT, T - t0);
    const uint gpr = d.K >> 6u;

    const uint local_row = tid >> 1u; // 0..63
    const uint half_c    = tid & 1u;  // 0..1 -> 32 cols each
    const uint row_idx   = (uint)m0 + local_row;
    const bool valid_r   = (row_idx < d.M);

    using dev_ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using tg_ext_t  = extents<int, KT, MT>;
    using ref_x_t   = extents<int, KT, NT>;
    using str_t     = array<int64_t, 2>;
    using dev_t     = tensor<device bfloat, dev_ext_t, tensor_inline>;
    using tg_t      = tensor<threadgroup bfloat, tg_ext_t, tensor_inline>;
    using x_ref_t   = tensor<device bfloat, ref_x_t, tensor_inline>;

    tg_t tW(tg_w, tg_ext_t(), str_t{1, KT});
    constexpr auto desc = matmul2d_descriptor(
        MT, NT, KT, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<tg_t, x_ref_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;

    const uint wpr_q8 = d.K >> 2u;
    const uint wpr_q6 = (d.K * 3u) >> 4u;
    const uint wpr_q4 = d.K >> 3u;

    for (uint g = 0u; g < gpr; ++g) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_w + local_row * 64u + half_c * 32u);
        if (valid_r) {
            const float s = (float)scales[(ulong)row_idx * gpr + g];
            const float b = (float)biases[(ulong)row_idx * gpr + g];
            if constexpr (BITS == 8u) {
                const device uint4* wp = (const device uint4*)(wq + (ulong)row_idx * wpr_q8 + g * 16u + half_c * 8u);
                const uint4 p0 = wp[0], p1 = wp[1];
                const uint words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint w = words[i];
                    dst[i] = bfloat4(fma(float4((float)(w & 255u), (float)((w >> 8u) & 255u), (float)((w >> 16u) & 255u), (float)(w >> 24u)), s, b));
                }
            } else if constexpr (BITS == 6u) {
                const device uint* wp = wq + (ulong)row_idx * wpr_q6 + g * 12u + half_c * 6u;
                #pragma unroll
                for (uint p = 0u; p < 2u; ++p) {
                    float4 q0, q1, q2, q3;
                    m5_pf_unpack_q6_16(wp[p * 3u], wp[p * 3u + 1u], wp[p * 3u + 2u], q0, q1, q2, q3);
                    dst[p * 4u + 0u] = bfloat4(fma(q0, s, b));
                    dst[p * 4u + 1u] = bfloat4(fma(q1, s, b));
                    dst[p * 4u + 2u] = bfloat4(fma(q2, s, b));
                    dst[p * 4u + 3u] = bfloat4(fma(q3, s, b));
                }
            } else {
                const uint4 p = *(const device uint4*)(wq + (ulong)row_idx * wpr_q4 + g * 8u + half_c * 4u);
                const uint words[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint w = words[i];
                    dst[i * 2u + 0u] = bfloat4(fma(float4(ushort4(w, w >> 4u, w >> 8u, w >> 12u) & ushort(15u)), s, b));
                    dst[i * 2u + 1u] = bfloat4(fma(float4(ushort4(w >> 16u, w >> 20u, w >> 24u, w >> 28u) & ushort(15u)), s, b));
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dev_t vX((device bfloat*)(X + (int64_t)t0 * K + (int64_t)g * 64), dev_ext_t(KT, rows), str_t{1, K});
        op.run(tW, vX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int tok = (int)idx[0], r_loc = (int)idx[1];
            if (tok < rows && r_loc < cols) {
                Y[(ulong)(t0 + tok) * M + (m0 + r_loc)] = (OutT)cT[i];
            }
        }
    }
}

kernel void m5_prefill_nax_q8_bf16(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_pf_nax_quant_g64_gemm<8u, bfloat>(X, wq, sc, bi, Y, d, tg, tid, tg_w); }

kernel void m5_prefill_nax_q6_bf16(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_pf_nax_quant_g64_gemm<6u, bfloat>(X, wq, sc, bi, Y, d, tg, tid, tg_w); }

kernel void m5_prefill_nax_q4_bf16(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device bfloat* Y [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_pf_nax_quant_g64_gemm<4u, bfloat>(X, wq, sc, bi, Y, d, tg, tid, tg_w); }

kernel void m5_prefill_nax_q8_f32(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device float* Y [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_pf_nax_quant_g64_gemm<8u, float>(X, wq, sc, bi, Y, d, tg, tid, tg_w); }

kernel void m5_prefill_nax_q6_f32(
    const device bfloat* X [[buffer(0)]], const device uint* wq [[buffer(1)]],
    const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
    device float* Y [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat tg_w[64u * 64u]; impl_pf_nax_quant_g64_gemm<6u, float>(X, wq, sc, bi, Y, d, tg, tid, tg_w); }

// Direct Metal 4 NAX FusedLM6 / LM6_RAW Prefill GEMM (FP16 rotated input `z` -> BF16 or FP32 out).
// Grid: (ceil(M / MT), ceil(T / NT), 1), TG: (SG * 32, 1, 1).
template <int MT, int NT, int KT, int SG, typename OutT, bool USE_PART>
inline void impl_pf_nax_lm6_gemm(
    const device half*  z,
    const device uchar* codes,
    const device half*  scales,
    const device half*  book,
    const device uchar* tg_part8,
    device OutT*        out,
    M5PfDims4           d,
    uint2               tg,
    uint                tid,
    threadgroup half*   tg_lut,
    threadgroup half*   tg_w
) {
    constexpr uint N_THR = (uint)(SG * 32);
    constexpr uint G16_ROW = (uint)(KT / 16);
    constexpr uint ITERS = ((uint)MT * G16_ROW) / N_THR;
    const uint T = d.T, M = d.M, K = d.K;
    const uint m0 = tg.x * (uint)MT;
    const uint t0 = tg.y * (uint)NT;
    if (m0 >= M || t0 >= T) return;
    const uint stride_b = (K * 6u) >> 3u;
    const int rows = min(NT, (int)(T - t0));

    if (tid < 64u) tg_lut[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p_idx = 0u;
    if constexpr (USE_PART) {
        p_idx = (uint)tg_part8[m0 >> 3u];
    }
    const device half* z_part = z + (ulong)p_idx * (ulong)T * (ulong)K;

    using dev_ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using tg_ext_t  = extents<int, KT, MT>;
    using ref_x_t   = extents<int, KT, NT>;
    using str_t     = array<int64_t, 2>;
    using dev_x_t   = tensor<device half, dev_ext_t, tensor_inline>;
    using tg_w_t    = tensor<threadgroup half, tg_ext_t, tensor_inline>;
    using x_ref_t   = tensor<device half, ref_x_t, tensor_inline>;

    tg_w_t tW(tg_w, tg_ext_t(), str_t{1, KT});
    constexpr auto desc = matmul2d_descriptor(
        MT, NT, KT, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cT = op.template get_destination_cooperative_tensor<tg_w_t, x_ref_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < K; k += (uint)KT) {
        #pragma unroll
        for (uint ci = 0u; ci < ITERS; ++ci) {
            const uint gid = tid + ci * N_THR;
            const uint r_loc = gid / G16_ROW;
            const uint g_loc = gid - r_loc * G16_ROW;
            const uint row = min(m0 + r_loc, M - 1u);
            const uint col16 = (k >> 4u) + g_loc;
            const device uint* w = (const device uint*)(codes + (ulong)row * stride_b + col16 * 12u);
            const uint a = w[0], b = w[1], c = w[2];
            threadgroup half4* dst4 = (threadgroup half4*)(tg_w + r_loc * (uint)KT + g_loc * 16u);
            dst4[0] = half4(tg_lut[extract_bits(a, 0u, 6u)], tg_lut[extract_bits(a, 6u, 6u)], tg_lut[extract_bits(a, 12u, 6u)], tg_lut[extract_bits(a, 18u, 6u)]);
            dst4[1] = half4(tg_lut[extract_bits(a, 24u, 6u)], tg_lut[insert_bits(extract_bits(a, 30u, 2u), b, 2u, 4u)], tg_lut[extract_bits(b, 4u, 6u)], tg_lut[extract_bits(b, 10u, 6u)]);
            dst4[2] = half4(tg_lut[extract_bits(b, 16u, 6u)], tg_lut[extract_bits(b, 22u, 6u)], tg_lut[insert_bits(extract_bits(b, 28u, 4u), c, 4u, 2u)], tg_lut[extract_bits(c, 2u, 6u)]);
            dst4[3] = half4(tg_lut[extract_bits(c, 8u, 6u)], tg_lut[extract_bits(c, 14u, 6u)], tg_lut[extract_bits(c, 20u, 6u)], tg_lut[extract_bits(c, 26u, 6u)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dev_x_t vX((device half*)(z_part + (ulong)t0 * K + k), dev_ext_t(KT, rows), str_t{1, (int)K});
        op.run(tW, vX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint tok = t0 + (uint)idx[0];
            const uint row = m0 + (uint)idx[1];
            if (tok < T && row < M) {
                out[(ulong)tok * M + row] = (OutT)(cT[i] * (float)scales[row]);
            }
        }
    }
}

kernel void m5_prefill_nax_lm6_m64_n64_bf16(
    const device half* z [[buffer(0)]], const device uchar* codes [[buffer(1)]],
    const device half* sc [[buffer(2)]], const device half* book [[buffer(3)]],
    const device uchar* part8 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant M5PfDims4& d [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[64];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_lm6_gemm<64, 64, 64, 4, bfloat, true>(z, codes, sc, book, part8, out, d, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_lm6_m64_n128_bf16(
    const device half* z [[buffer(0)]], const device uchar* codes [[buffer(1)]],
    const device half* sc [[buffer(2)]], const device half* book [[buffer(3)]],
    const device uchar* part8 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant M5PfDims4& d [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[64];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_lm6_gemm<64, 128, 64, 8, bfloat, true>(z, codes, sc, book, part8, out, d, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_lm6_m32_n64_bf16(
    const device half* z [[buffer(0)]], const device uchar* codes [[buffer(1)]],
    const device half* sc [[buffer(2)]], const device half* book [[buffer(3)]],
    const device uchar* part8 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant M5PfDims4& d [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[64];
    threadgroup half tg_w[32u * 64u];
    impl_pf_nax_lm6_gemm<32, 64, 64, 4, bfloat, true>(z, codes, sc, book, part8, out, d, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_lm6_raw_f32(
    const device half* z [[buffer(0)]], const device uchar* codes [[buffer(1)]],
    const device half* sc [[buffer(2)]], const device half* book [[buffer(3)]],
    device float* out [[buffer(4)]], constant M5PfDims4& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[64];
    threadgroup half tg_w[32u * 64u];
    impl_pf_nax_lm6_gemm<32, 64, 64, 4, float, false>(z, codes, sc, book, codes, out, d, tg, tid, tg_lut, tg_w);
}
#endif

// ============================================================================
// Section 2: Batched GDP (Causal Conv1D In-Place + NAX B=16 Delta + Gate Norm)
// ============================================================================

// In-place bfloat4 causal depthwise conv1d (kernel_size=4) + SiLU on the first H*704 cols
// of `qkv_gate [T, qkv_stride]` with exact in-place carry-over of `window [3, H*704]`.
// Grid: (ceil((H * 704 / 4) / 256), 1, 1), TG: (256, 1, 1).
kernel void m5_prefill_gdp_conv1d_inplace(
    device bfloat*          qkv_gate [[buffer(0)]],
    device bfloat*          window   [[buffer(1)]],
    const device bfloat*    conv     [[buffer(2)]],
    constant M5PfGdpParams& p        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint D = p.H * 704u;
    const uint d = gid * 4u;
    if (d >= D || p.T == 0u) return;

    const float4 f0 = float4(*(const device bfloat4*)(conv + (d + 0u) * 4u));
    const float4 f1 = float4(*(const device bfloat4*)(conv + (d + 1u) * 4u));
    const float4 f2 = float4(*(const device bfloat4*)(conv + (d + 2u) * 4u));
    const float4 f3 = float4(*(const device bfloat4*)(conv + (d + 3u) * 4u));
    const float4 w0 = float4(f0.x, f1.x, f2.x, f3.x);
    const float4 w1 = float4(f0.y, f1.y, f2.y, f3.y);
    const float4 w2 = float4(f0.z, f1.z, f2.z, f3.z);
    const float4 w3 = float4(f0.w, f1.w, f2.w, f3.w);

    float4 x0 = float4(*(const device bfloat4*)(window + 0ul * D + d));
    float4 x1 = float4(*(const device bfloat4*)(window + 1ul * D + d));
    float4 x2 = float4(*(const device bfloat4*)(window + 2ul * D + d));

    const ulong stride = (ulong)p.qkv_stride;
    for (uint t = 0u; t < p.T; ++t) {
        device bfloat4* ptr = (device bfloat4*)(qkv_gate + (ulong)t * stride + d);
        const float4 x3 = float4(*ptr);
        const float4 s = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        *ptr = bfloat4(s / (1.0f + exp(-s)));
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    *(device bfloat4*)(window + 0ul * D + d) = bfloat4(x0);
    *(device bfloat4*)(window + 1ul * D + d) = bfloat4(x1);
    *(device bfloat4*)(window + 2ul * D + d) = bfloat4(x2);
}

// Fused GDP post-stage: `rms_norm(y * silu(gate), 1e-5) * o_norm_w -> bf16` (V=64, 0 barriers).
// Reads `gate` directly from `qkv_gate` at offset `H * 704 + head * 64`.
// Grid: (ceil(T * H / 4), 1, 1), TG: (128, 1, 1).
kernel void m5_prefill_gdp_post_gate_norm(
    const device bfloat*    y        [[buffer(0)]], // [T, H, 64]
    const device bfloat*    qkv_gate [[buffer(1)]], // [T, qkv_stride]
    const device bfloat*    o_norm_w [[buffer(2)]], // [H * 64]
    device bfloat*          out      [[buffer(3)]], // [T, H * 64]
    constant M5PfGdpParams& p        [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint idx = tg_id * 4u + sg;
    const uint n_th = p.T * p.H;
    if (idx >= n_th) return;
    const uint tok = idx / p.H;
    const uint head = idx - tok * p.H;
    const ulong y_base = (ulong)idx * 64ul;
    const ulong g_base = (ulong)tok * p.qkv_stride + (ulong)p.H * 704ul + (ulong)head * 64ul;
    const uint w_base = head * 64u;

    const float g0 = (float)qkv_gate[g_base + lane];
    const float g1 = (float)qkv_gate[g_base + lane + 32u];
    const float v0 = (float)y[y_base + lane]       * (g0 / (1.0f + exp(-g0)));
    const float v1 = (float)y[y_base + lane + 32u] * (g1 / (1.0f + exp(-g1)));
    const float ss = simd_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
    out[y_base + lane]       = (bfloat)(v0 * inv * (float)o_norm_w[w_base + lane]);
    out[y_base + lane + 32u] = (bfloat)(v1 * inv * (float)o_norm_w[w_base + lane + 32u]);
}

#if __METAL_VERSION__ >= 400
// Stage 1 of ArchB++ NAX GDP (B_tok=16, M=64):
// Reads q/k directly from `qkv_gate` and decay/beta directly from `decay_beta` + `a_log` + `dt_bias`.
// Computes 3-quadrant NAX Gram + exact 64x64 Block-Schur inverse (`T_out`) + packed `R_packed` + `factors`.
// Grid: (n_chunks, H, 1), TG: (128, 1, 1).
kernel void m5_prefill_gdp_stage1_b16(
    const device bfloat*    qkv_gate   [[buffer(0)]],
    const device bfloat*    decay_beta [[buffer(1)]],
    const device bfloat*    a_log      [[buffer(2)]],
    const device bfloat*    dt_bias    [[buffer(3)]],
    device bfloat*          R_packed   [[buffer(4)]], // [H, n_chunks, 64, 128]
    device float*           T_out      [[buffer(5)]], // [H, n_chunks, 64, 64]
    device float*           factors    [[buffer(6)]], // [H, n_chunks, 64, 4]
    constant M5PfGdpParams& p          [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    const uint sg_id = tid >> 5u;
    const uint c = tg_pos.x;
    const uint head = tg_pos.y;
    const uint T = p.T;
    const uint H = p.H;
    const uint n_chunks = p.n_chunks;
    const uint t_base = c << 4u;
    const ulong qkv_s = (ulong)p.qkv_stride;

    threadgroup bfloat tg_rows[64 * 128]; // 16 KiB
    threadgroup float  tg_T[64 * 64];     // 16 KiB -> 32 KiB exact

    device bfloat4* r_out = (device bfloat4*)(
        R_packed + ((ulong)head * n_chunks + c) * 64ul * 128ul
    );
    #pragma unroll
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint row = idx >> 5u, d4 = (idx & 31u) << 2u;
        const uint t_loc = row >> 2u, sub = row & 3u;
        const uint tok = t_base + t_loc;
        bfloat4 val = bfloat4(0.0bf);
        if (tok < T) {
            const ulong row_base = (ulong)tok * qkv_s;
            const ulong col = (sub < 3u)
                ? ((ulong)H * 128ul + ((ulong)head * 3ul + sub) * 128ul + d4)
                : ((ulong)head * 128ul + d4);
            val = *(const device bfloat4*)(qkv_gate + row_base + col);
        }
        *(threadgroup bfloat4*)(tg_rows + row * 128u + d4) = val;
        r_out[idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lower-3-quadrant Exact Gram via 3 parallel execution_simdgroup 32x32x32 bfloat ops.
    if (sg_id != 1u) {
        constexpr auto desc_g32 = matmul2d_descriptor(
            32, 32, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc_g32, execution_simdgroup> op_g32;
        const uint gr = (sg_id >> 1u) * 32u, gc = (sg_id & 1u) * 32u;
        auto tR = tensor<threadgroup bfloat, extents<int, 128, 64>, tensor_inline>(
            tg_rows, extents<int, 128, 64>()
        );
        auto r0 = tR.template slice<32, 32>(0, (int)gr);
        auto c0 = tR.template slice<32, 32>(0, (int)gc);
        auto cG = op_g32.template get_destination_cooperative_tensor<decltype(r0), decltype(c0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i)
            if (cG.is_valid_element(i)) cG[i] = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 128u; d += 32u) {
            auto ra = tR.template slice<32, 32>((int)d, (int)gr);
            auto ca = tR.template slice<32, 32>((int)d, (int)gc);
            op_g32.run(ra, ca, cG);
        }
        auto tG = tensor<threadgroup float, extents<int, 64, 64>, tensor_inline>(
            tg_T, extents<int, 64, 64>()
        ).template slice<32, 32>((int)gc, (int)gr);
        cG.store(tG);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* tg_tmp = (threadgroup float*)tg_rows;
    if (tid < 16u) {
        const uint tok = t_base + tid;
        float forget = 1.0f;
        if (tok < T) {
            const float d = (float)decay_beta[(ulong)tok * (4ul * H) + head] + (float)dt_bias[head];
            const float log_f = -exp((float)a_log[head]) * (max(d, 0.0f) + log(1.0f + exp(-fabs(d))));
            forget = exp(log_f);
        }
        tg_tmp[128u + tid] = forget;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute exact 16x16 causal interval decay table.
    if (tid < 16u) {
        const uint tj = tid;
        float prod = 1.0f;
        tg_tmp[256u + tj * 16u + tj] = 1.0f;
        for (uint ti = tj + 1u; ti < 16u; ++ti) {
            prod *= tg_tmp[128u + ti];
            tg_tmp[256u + ti * 16u + tj] = prod;
        }
    }
    if (tid >= 64u) {
        const uint j = tid - 64u, t_loc = j >> 2u, tok = t_base + t_loc;
        float incoming = 1.0f, outgoing = 1.0f, total = 1.0f;
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
            const float du = tg_tmp[128u + u];
            total *= du;
            if (u <= t_loc) incoming *= du;
            if (u > t_loc) outgoing *= du;
        }
        const float inv = rsqrt(tg_T[j * 65u] + 1.0e-6f);
        const bool is_read = (j & 3u) == 3u;
        float gain = 0.0f;
        if (tok < T) {
            if (is_read) {
                gain = rsqrt(128.0f);
            } else {
                const float raw_b = (float)decay_beta[(ulong)tok * (4ul * H) + H + head * 3u + (j & 3u)];
                gain = -(1.0f / (1.0f + exp(-raw_b)));
            }
        }
        device float* f_out = factors + (((ulong)head * n_chunks + c) * 64ul + j) * 4ul;
        f_out[0] = is_read ? 0.0f : -gain;
        f_out[1] = gain * inv * incoming;
        f_out[2] = is_read ? 0.0f : (inv * outgoing);
        f_out[3] = total;
        tg_tmp[j] = gain * inv;
        tg_tmp[64u + j] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Build M = I - lower in tg_T[64x64].
    #pragma unroll
    for (uint pi = 0u; pi < 32u; ++pi) {
        const uint idx = tid + pi * 128u;
        const uint row = idx >> 6u, j = idx & 63u;
        float val = 0.0f;
        if (j == row) val = 1.0f;
        else if (j < row && (j & 3u) != 3u) {
            const float pair = tg_tmp[256u + (row >> 2u) * 16u + (j >> 2u)];
            val = -(tg_tmp[row] * tg_tmp[64u + j] * tg_T[idx] * pair);
        }
        tg_T[idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 64x64 Block-Schur Hierarchical Inversion (8 -> 16 -> 32 -> 64).
    if (tid < 64u) {
        const uint blk = tid >> 3u, c_loc = tid & 7u, b0 = blk * 8u;
        float col_t[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) col_t[r] = (r == c_loc) ? 1.0f : 0.0f;
        for (uint r = c_loc + 1u; r < 8u; ++r) {
            float s = 0.0f;
            for (uint k_i = c_loc; k_i < r; ++k_i)
                s -= tg_T[(b0 + r) * 64u + (b0 + k_i)] * col_t[k_i];
            col_t[r] = s;
        }
        #pragma unroll
        for (uint r = c_loc + 1u; r < 8u; ++r)
            tg_T[(b0 + r) * 64u + (b0 + c_loc)] = col_t[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint pi = 0u; pi < 2u; ++pi) {
        const uint idx = tid + pi * 128u;
        const uint blk = idx >> 6u, rem = idx & 63u, r = rem >> 3u, col = rem & 7u;
        const uint off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = col; k_i < 8u; ++k_i)
            acc += tg_T[(off + 8u + r) * 64u + (off + k_i)] * tg_T[(off + k_i) * 64u + (off + col)];
        tg_tmp[1024u + idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint pi = 0u; pi < 2u; ++pi) {
        const uint idx = tid + pi * 128u;
        const uint blk = idx >> 6u, rem = idx & 63u, r = rem >> 3u, col = rem & 7u;
        const uint off = blk * 16u;
        float acc = 0.0f;
        for (uint k_i = 0u; k_i <= r; ++k_i)
            acc -= tg_T[(off + 8u + r) * 64u + (off + 8u + k_i)] * tg_tmp[1024u + blk * 64u + k_i * 8u + col];
        tg_T[(off + 8u + r) * 64u + (off + col)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 2u) {
        constexpr auto desc_bs16 = matmul2d_descriptor(
            16, 16, 16, false, false, false,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc_bs16, execution_simdgroup> op_bs16;
        const uint off = sg_id * 32u;
        auto tT = tensor<threadgroup float, extents<int, 64, 64>, tensor_inline>(
            tg_T, extents<int, 64, 64>()
        );
        auto tB = tT.template slice<16, 16>((int)off, (int)(off + 16u));
        auto tA = tT.template slice<16, 16>((int)off, (int)off);
        auto tC = tT.template slice<16, 16>((int)(off + 16u), (int)(off + 16u));
        auto tTmp = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>(
            tg_tmp + 1024u + sg_id * 256u, extents<int, 16, 16>()
        );
        auto cTmp = op_bs16.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        op_bs16.run(tB, tA, cTmp);
        cTmp.store(tTmp);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto cBL = op_bs16.template get_destination_cooperative_tensor<decltype(tC), decltype(tTmp), float>();
        op_bs16.run(tC, tTmp, cBL);
        #pragma unroll
        for (uint16_t i = 0; i < cBL.get_capacity(); ++i)
            if (cBL.is_valid_element(i)) cBL[i] = -cBL[i];
        cBL.store(tB);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        constexpr auto desc_bs32 = matmul2d_descriptor(
            32, 32, 32, false, false, false,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc_bs32, execution_simdgroups<4>> op_bs32;
        auto tT = tensor<threadgroup float, extents<int, 64, 64>, tensor_inline>(
            tg_T, extents<int, 64, 64>()
        );
        auto tB = tT.template slice<32, 32>(0, 32);
        auto tA = tT.template slice<32, 32>(0, 0);
        auto tC = tT.template slice<32, 32>(32, 32);
        auto tTmp = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(
            tg_tmp + 1024u, extents<int, 32, 32>()
        );
        auto cTmp = op_bs32.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        op_bs32.run(tB, tA, cTmp);
        cTmp.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cBL = op_bs32.template get_destination_cooperative_tensor<decltype(tC), decltype(tTmp), float>();
        op_bs32.run(tC, tTmp, cBL);
        #pragma unroll
        for (uint16_t i = 0; i < cBL.get_capacity(); ++i)
            if (cBL.is_valid_element(i)) cBL[i] = -cBL[i];
        cBL.store(tB);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4* t_out = (device float4*)(
        T_out + ((ulong)head * n_chunks + c) * 64ul * 64ul
    );
    const threadgroup float4* t_src = (const threadgroup float4*)tg_T;
    #pragma unroll
    for (uint idx = tid; idx < 1024u; idx += 128u) t_out[idx] = t_src[idx];
}

// Stage 2 of ArchB++ NAX GDP (B_tok=16, Split-V 2*H TGs, 25 KiB SRAM, 2-slice BF16 EFT):
// Updates `state [H, 128, 64]` in-place and writes `out [T, H, 64]` BF16.
// Grid: (2 * H, 1, 1), TG: (128, 1, 1).
kernel void m5_prefill_gdp_stage2_b16(
    const device bfloat*    R_packed [[buffer(0)]],
    const device bfloat*    qkv_gate [[buffer(1)]],
    const device float*     T_in     [[buffer(2)]],
    const device float*     factors  [[buffer(3)]],
    device float*           state    [[buffer(4)]], // [H, 128, 64] updated in-place
    device bfloat*          out      [[buffer(5)]], // [T, H, 64]
    constant M5PfGdpParams& p        [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint lane = tid & 31u, sg_id = tid >> 5u;
    const uint head = gid >> 1u, v0 = (gid & 1u) * 32u;
    const uint T = p.T;
    const uint H = p.H;
    const uint n_chunks = p.n_chunks;
    const uint m_total = n_chunks * 64u;
    const ulong qkv_s = (ulong)p.qkv_stride;
    const ulong v_head_off = 4ul * H * 128ul + (ulong)head * 3ul * 64ul;

    threadgroup bfloat tg_Shi[128 * 32]; // 8 KiB
    threadgroup bfloat tg_Slo[128 * 32]; // 8 KiB
    threadgroup float  tg_buf[64 * 32];  // 8 KiB
    threadgroup float  tg_f[64 * 4];     // 1 KiB -> 25 KiB total
    threadgroup bfloat* tg_Abf = (threadgroup bfloat*)tg_buf;

    constexpr auto desc_s = matmul2d_descriptor(
        32, 32, 32, true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_s, execution_simdgroup> op_s;
    constexpr auto desc_16x32 = matmul2d_descriptor(
        16, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_16x32, execution_simdgroup> op_16x32;

    auto tR_all = tensor<device bfloat, extents<int, 128, dynamic_extent>, tensor_inline>(
        (device bfloat*)(R_packed + (ulong)head * m_total * 128ul),
        extents<int, 128, dynamic_extent>((int)m_total)
    );
    auto tSh  = tensor<threadgroup bfloat, extents<int, 32, 128>, tensor_inline>(tg_Shi, extents<int, 32, 128>());
    auto tSl  = tensor<threadgroup bfloat, extents<int, 32, 128>, tensor_inline>(tg_Slo, extents<int, 32, 128>());
    auto tAh  = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>(tg_Abf, extents<int, 32, 64>());
    auto tAl  = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>(tg_Abf + 2048u, extents<int, 32, 64>());
    auto tRHS = tensor<threadgroup float, extents<int, 32, 64>, tensor_inline>(tg_buf, extents<int, 32, 64>());

    auto ks_i = tR_all.template slice<32, 32>((int)(sg_id * 32u), 0);
    auto as_i = tAh.template slice<32, 32>(0, 0);
    auto cT_S = op_s.template get_destination_cooperative_tensor<decltype(ks_i), decltype(as_i), float>();
    {
        const device float* st_base = state + (ulong)head * 128ul * 64ul + v0;
        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            for (uint r = 0u; r < 64u; r += 4u) {
                const uint rr = r + sg_id;
                tg_buf[rr * 32u + lane] = st_base[(ulong)(half_d * 64u + rr) * 64ul + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sg_id >> 1u) == half_d) {
                auto tMy = tRHS.template slice<32, 32>(0, (int)((sg_id & 1u) * 32u));
                cT_S.load(tMy);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
        auto idx = cT_S.get_multidimensional_index(i);
        const uint r = sg_id * 32u + (uint)idx[1], col = (uint)idx[0];
        const float val = cT_S[i];
        const bfloat hi = (bfloat)val;
        tg_Shi[r * 32u + col] = hi;
        tg_Slo[r * 32u + col] = (bfloat)(val - (float)hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint t_base = c << 4u, r0 = c * 64u;
        const device float* fc = factors + ((ulong)head * n_chunks + c) * 256ul;
        tg_f[tid] = fc[tid];
        tg_f[128u + tid] = fc[128u + tid];

        auto rq0 = tR_all.template slice<32, 16>(0, (int)(r0 + sg_id * 16u));
        auto sq0 = tSh.template slice<32, 32>(0, 0);
        auto cZ = op_16x32.template get_destination_cooperative_tensor<decltype(rq0), decltype(sq0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cZ.get_capacity(); ++i)
            if (cZ.is_valid_element(i)) cZ[i] = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 128u; d += 32u) {
            auto rd = tR_all.template slice<32, 16>((int)d, (int)(r0 + sg_id * 16u));
            auto sh = tSh.template slice<32, 32>(0, (int)d);
            auto sl = tSl.template slice<32, 32>(0, (int)d);
            op_16x32.run(rd, sh, cZ);
            op_16x32.run(rd, sl, cZ);
        }
        auto tZ_my = tRHS.template slice<32, 16>(0, (int)(sg_id * 16u));
        cZ.store(tZ_my);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float f3_chunk = tg_f[3u];

        #pragma unroll
        for (uint lr = 0u; lr < 16u; ++lr) {
            const uint row = sg_id * 16u + lr;
            float zval = tg_buf[row * 32u + lane] * tg_f[row * 4u + 1u];
            const uint sub = row & 3u, tok = t_base + (row >> 2u);
            if (sub < 3u && tok < T) {
                zval += tg_f[row * 4u + 0u] * (float)qkv_gate[(ulong)tok * qkv_s + v_head_off + (ulong)sub * 64ul + v0 + lane];
            }
            tg_buf[row * 32u + lane] = zval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tT_dev = tensor<device float, extents<int, 64, 64>, tensor_inline>(
            (device float*)(T_in + ((ulong)head * n_chunks + c) * 4096ul),
            extents<int, 64, 64>()
        );
        auto tq0 = tT_dev.template slice<32, 16>(0, (int)(sg_id * 16u));
        auto r0_rhs = tRHS.template slice<32, 32>(0, 0);
        auto cU = op_16x32.template get_destination_cooperative_tensor<decltype(tq0), decltype(r0_rhs), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i)
            if (cU.is_valid_element(i)) cU[i] = 0.0f;
        {
            auto tq_a = tT_dev.template slice<32, 16>(0, (int)(sg_id * 16u));
            auto ra = tRHS.template slice<32, 32>(0, 0);
            op_16x32.run(tq_a, ra, cU);
            if (sg_id >= 2u) {
                auto tq_b = tT_dev.template slice<32, 16>(32, (int)(sg_id * 16u));
                auto rb = tRHS.template slice<32, 32>(0, 32);
                op_16x32.run(tq_b, rb, cU);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            const uint row = sg_id * 16u + (uint)idx[1], col = (uint)idx[0];
            const float uval = cU[i];
            if ((row & 3u) == 3u) {
                const uint tok = t_base + (row >> 2u);
                if (tok < T) {
                    const ulong pos = (ulong)tok * H + head;
                    out[pos * 64ul + v0 + col] = (bfloat)uval;
                }
            }
            const float ap = uval * tg_f[row * 4u + 2u];
            const bfloat hi = (bfloat)ap;
            tg_Abf[row * 32u + col] = hi;
            tg_Abf[2048u + row * 32u + col] = (bfloat)(ap - (float)hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < cT_S.get_capacity(); ++i)
            if (cT_S.is_valid_element(i)) cT_S[i] *= f3_chunk;
        #pragma unroll
        for (uint m = 0u; m < 64u; m += 32u) {
            auto km = tR_all.template slice<32, 32>((int)(sg_id * 32u), (int)(r0 + m));
            auto ah = tAh.template slice<32, 32>(0, (int)m);
            auto al = tAl.template slice<32, 32>(0, (int)m);
            op_s.run(km, ah, cT_S);
            op_s.run(km, al, cT_S);
        }
        if (c + 1u < n_chunks) {
            #pragma unroll
            for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
                auto idx = cT_S.get_multidimensional_index(i);
                const uint r = sg_id * 32u + (uint)idx[1], col = (uint)idx[0];
                const float val = cT_S[i];
                const bfloat hi = (bfloat)val;
                tg_Shi[r * 32u + col] = hi;
                tg_Slo[r * 32u + col] = (bfloat)(val - (float)hi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        device float* st_out = state + (ulong)head * 128ul * 64ul + v0;
        for (uint half_d = 0u; half_d < 2u; ++half_d) {
            if ((sg_id >> 1u) == half_d) {
                auto tMy = tRHS.template slice<32, 32>(0, (int)((sg_id & 1u) * 32u));
                cT_S.store(tMy);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 64u; r += 4u) {
                const uint rr = r + sg_id;
                st_out[(ulong)(half_d * 64u + rr) * 64ul + lane] = tg_buf[rr * 32u + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif

// ============================================================================
// Section 3: Batched DSA (Zero-Score-Buffer NAX Indexer Top-K + NAX MQA)
// ============================================================================

kernel void m5_prefill_zero_u32(
    device uint*   buf [[buffer(0)]],
    constant uint& n   [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) buf[gid] = 0u;
}

#if __METAL_VERSION__ >= 400
// Pass 1: score BK=32 FP8 keys against all T queries (H=4, D=128) via NAX matmul2d -> 11-bit hist + blk_max.
// Grid: (n_blks, 1, 1), TG: (128, 1, 1).
kernel void m5_prefill_index_hist(
    const device bfloat*    q       [[buffer(0)]], // [T, 4, 128]
    const device uchar*     k       [[buffer(1)]], // [cap, 128]
    const device uchar*     k_scale [[buffer(2)]], // [cap]
    const device float*     weights [[buffer(3)]], // [T, 4]
    device atomic_uint*     hist    [[buffer(4)]], // [T, 2048] (zeroed prior)
    device ushort*          blk_max [[buffer(5)]], // [T, n_blks]
    constant M5PfIdxParams& p       [[buffer(6)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]]
) {
    constexpr uint BK = 32u, HT = 64u, NT = 128u, D = 128u, H = 4u, T_PACK = 16u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint k_base = blk_id * BK;
    if (k_base >= p.n_keys) return;

    threadgroup bfloat tg_k[BK * D];
    threadgroup float  tg_ks[BK];
    threadgroup float  tg_red[BK * HT];
    threadgroup float  tg_w[HT];

    if (tid < BK) {
        const uint j = k_base + tid;
        tg_ks[tid] = (j < p.n_keys) ? as_type<float>(((uint)k_scale[j] + 8u) << 23u) : 0.0f;
    }
    for (uint idx = tid; idx < (BK * D) / 16u; idx += NT) {
        const uint elem = idx * 16u;
        const uint k_loc = elem >> 7u, d0 = elem & 127u;
        const uint j = k_base + k_loc;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_k + elem);
        if (j < p.n_keys) {
            const uint4 raw = *(const device uint4*)(k + (ulong)j * D + d0);
            const uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
            const uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
            const ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
            const ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
            const ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
            const ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
            dst[0] = bfloat4(as_type<half4>(b0));
            dst[1] = bfloat4(as_type<half4>(b1));
            dst[2] = bfloat4(as_type<half4>(b2));
            dst[3] = bfloat4(as_type<half4>(b3));
        } else {
            dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
            dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_k_t  = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>;
    using dev_q_t = tensor<device bfloat, extents<int, 128, dynamic_extent>, tensor_inline>;
    using ref_q_t = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    using str_t   = array<int64_t, 2>;
    tg_k_t tK(tg_k, extents<int, 128, 32>());
    auto tRed = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(
        tg_red, extents<int, 64, 32>()
    );

    for (uint t_base = 0u; t_base < p.T; t_base += T_PACK) {
        const uint t_cnt = min(T_PACK, p.T - t_base);
        const uint q_row0 = t_base * H;
        const uint valid_q = t_cnt * H;
        if (tid < HT) tg_w[tid] = (tid < valid_q) ? weights[q_row0 + tid] : 0.0f;

        dev_q_t vQ((device bfloat*)(q + (ulong)q_row0 * D), extents<int, 128, dynamic_extent>((int)valid_q), str_t{1, (int)D});
        auto cT = op.template get_destination_cooperative_tensor<tg_k_t, ref_q_t, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tK, vQ, cT);
        cT.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tp = sg; tp < t_cnt; tp += 4u) {
            const uint tok = t_base + tp;
            const uint max_key = p.pos0 + tok;
            const uint j = k_base + lane;
            float my_score = -INFINITY;
            if (j <= max_key && j < p.n_keys) {
                const uint h_off = tp * H;
                const float4 rv = *(const threadgroup float4*)(tg_red + lane * HT + h_off);
                const float4 wv = *(const threadgroup float4*)(tg_w + h_off);
                my_score = dot(max(rv, float4(0.0f)), wv) * tg_ks[lane];
            }
            uint bits = as_type<uint>(my_score);
            if (bits == 0x80000000u) bits = 0u;
            const uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            const bool valid = (j < p.n_keys);
            const uint b11 = valid ? (key >> 21u) : 0u;
            const uint bmax = simd_max(b11);
            if (lane == 0u) blk_max[(ulong)tok * p.n_blks + blk_id] = (ushort)bmax;
            const uint v_mask = (uint)simd_vote::vote_t(simd_ballot(valid));
            if (v_mask == 0u) continue;
            const uint bmin = simd_min(valid ? b11 : 0xFFFFu);
            device atomic_uint* h_row = hist + (ulong)tok * 2048ul;
            if (bmin == bmax) {
                if (lane == 0u) atomic_fetch_add_explicit(h_row + bmax, popcount(v_mask), memory_order_relaxed);
            } else {
                const uint z_mask = (uint)simd_vote::vote_t(simd_ballot(valid && b11 == 1024u));
                if (z_mask && lane == 0u) atomic_fetch_add_explicit(h_row + 1024u, popcount(z_mask), memory_order_relaxed);
                const uint n_mask = (uint)simd_vote::vote_t(simd_ballot(valid && b11 == 3u));
                if (n_mask && lane == 0u) atomic_fetch_add_explicit(h_row + 3u, popcount(n_mask), memory_order_relaxed);
                if (valid && b11 != 1024u && b11 != 3u) {
                    atomic_fetch_add_explicit(h_row + b11, 1u, memory_order_relaxed);
                }
            }
        }
        if (t_base + T_PACK < p.T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2: find exact 11-bit threshold bin, n_gt, n_eq, overflow flag per query row.
// Grid: (1, T, 1), TG: (256, 1, 1).
kernel void m5_prefill_hist_thresh(
    const device uint*      hist [[buffer(0)]],
    device uint*            meta [[buffer(1)]],
    constant M5PfIdxParams& p    [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    constexpr uint NT = 256u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint row = tg_pos.y;
    const device uint* h_row = hist + (ulong)row * 2048ul;

    threadgroup uint scan_buf[9];
    threadgroup uint thr_tg, ngt_tg, neq_tg;
    if (tid == 0u) { thr_tg = 0u; ngt_tg = 0u; neq_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gt_acc = 0u;
    for (uint blk = 0u; blk < 8u; ++blk) {
        const uint rbin = 2047u - (blk * NT + tid);
        const uint c = h_row[rbin];
        const uint sg_inc = simd_prefix_inclusive_sum(c);
        if (lane == 31u) scan_buf[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v = (lane < 8u) ? scan_buf[lane] : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (lane < 8u) scan_buf[lane] = ex;
            if (lane == 7u) scan_buf[8] = ex + v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint inc_hi = gt_acc + sg_inc + scan_buf[sg];
        const uint exc_hi = inc_hi - c;
        if (exc_hi < p.topk && inc_hi >= p.topk) {
            thr_tg = rbin;
            ngt_tg = exc_hi;
            neq_tg = c;
        }
        gt_acc += scan_buf[8];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gt_acc >= p.topk) break;
    }
    if (tid == 0u) {
        meta[row * 4u + 0u] = thr_tg;
        meta[row * 4u + 1u] = ngt_tg;
        meta[row * 4u + 2u] = neq_tg;
        meta[row * 4u + 3u] = (neq_tg > p.eq_cap) ? 1u : 0u;
    }
}

// Pass 3: key-tiled block-liveness-pruned NAX gather of `gt_ids` and pivot-bin `(eq_keys, eq_ids)`.
// Grid: (n_blks, 1, 1), TG: (128, 1, 1).
kernel void m5_prefill_index_gather(
    const device bfloat*    q        [[buffer(0)]],
    const device uchar*     k        [[buffer(1)]],
    const device uchar*     k_scale  [[buffer(2)]],
    const device float*     weights  [[buffer(3)]],
    const device ushort*    blk_max  [[buffer(4)]],
    const device uint*      meta     [[buffer(5)]],
    device uint*            gt_ids   [[buffer(6)]],
    device uint*            eq_keys  [[buffer(7)]],
    device uint*            eq_ids   [[buffer(8)]],
    device atomic_uint*     counters [[buffer(9)]],
    constant M5PfIdxParams& p        [[buffer(10)]],
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]]
) {
    constexpr uint BK = 32u, HT = 64u, NT = 128u, D = 128u, H = 4u, T_PACK = 16u;
    constexpr uint MAX_TILES = 8u; // sub-chunk T <= 64 -> <= 4 tiles
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint k_base = blk_id * BK;
    if (k_base >= p.n_keys) return;
    const uint n_tiles = (p.T + T_PACK - 1u) / T_PACK;

    threadgroup uint tg_tile_live[MAX_TILES];
    threadgroup uint tg_sg_any[4];
    uint local_any = 0u;
    for (uint ti = sg; ti < min(n_tiles, MAX_TILES); ti += 4u) {
        const uint tb0 = ti * T_PACK;
        const uint tc = min(T_PACK, p.T - tb0);
        bool live = false;
        if (lane < tc) {
            const uint row = tb0 + lane;
            const uint thr = meta[row * 4u + 0u];
            live = ((uint)blk_max[(ulong)row * p.n_blks + blk_id] >= thr);
        }
        const uint mask = (uint)simd_vote::vote_t(simd_ballot(live));
        if (lane == 0u) tg_tile_live[ti] = mask;
        local_any |= mask;
    }
    if (lane == 0u) tg_sg_any[sg] = local_any;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_sg_any[0] | tg_sg_any[1] | tg_sg_any[2] | tg_sg_any[3]) == 0u) return;

    threadgroup bfloat tg_k[BK * D];
    threadgroup float  tg_ks[BK];
    threadgroup float  tg_red[BK * HT];
    threadgroup float  tg_w[HT];

    if (tid < BK) {
        const uint j = k_base + tid;
        tg_ks[tid] = (j < p.n_keys) ? as_type<float>(((uint)k_scale[j] + 8u) << 23u) : 0.0f;
    }
    for (uint idx = tid; idx < (BK * D) / 16u; idx += NT) {
        const uint elem = idx * 16u;
        const uint k_loc = elem >> 7u, d0 = elem & 127u;
        const uint j = k_base + k_loc;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_k + elem);
        if (j < p.n_keys) {
            const uint4 raw = *(const device uint4*)(k + (ulong)j * D + d0);
            const uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
            const uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
            const ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
            const ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
            const ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
            const ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
            dst[0] = bfloat4(as_type<half4>(b0));
            dst[1] = bfloat4(as_type<half4>(b1));
            dst[2] = bfloat4(as_type<half4>(b2));
            dst[3] = bfloat4(as_type<half4>(b3));
        } else {
            dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
            dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    using tg_k_t  = tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>;
    using dev_q_t = tensor<device bfloat, extents<int, 128, dynamic_extent>, tensor_inline>;
    using ref_q_t = tensor<device bfloat, extents<int, 128, 64>, tensor_inline>;
    using str_t   = array<int64_t, 2>;
    tg_k_t tK(tg_k, extents<int, 128, 32>());
    auto tRed = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(
        tg_red, extents<int, 64, 32>()
    );

    const uint lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    for (uint tile_idx = 0u; tile_idx < n_tiles; ++tile_idx) {
        const uint live_mask = tg_tile_live[tile_idx];
        if (live_mask == 0u) continue;
        const uint t_base = tile_idx * T_PACK;
        const uint t_cnt = min(T_PACK, p.T - t_base);
        const uint q_row0 = t_base * H;
        const uint valid_q = t_cnt * H;
        if (tid < HT) tg_w[tid] = (tid < valid_q) ? weights[q_row0 + tid] : 0.0f;

        dev_q_t vQ((device bfloat*)(q + (ulong)q_row0 * D), extents<int, 128, dynamic_extent>((int)valid_q), str_t{1, (int)D});
        auto cT = op.template get_destination_cooperative_tensor<tg_k_t, ref_q_t, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        op.run(tK, vQ, cT);
        cT.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tp = sg; tp < t_cnt; tp += 4u) {
            if (!((live_mask >> tp) & 1u)) continue;
            const uint tok = t_base + tp;
            const uint max_key = p.pos0 + tok;
            const uint tb = meta[tok * 4u + 0u];
            const uint j = k_base + lane;
            float my_score = -INFINITY;
            if (j <= max_key && j < p.n_keys) {
                const uint h_off = tp * H;
                const float4 rv = *(const threadgroup float4*)(tg_red + lane * HT + h_off);
                const float4 wv = *(const threadgroup float4*)(tg_w + h_off);
                my_score = dot(max(rv, float4(0.0f)), wv) * tg_ks[lane];
            }
            uint bits = as_type<uint>(my_score);
            if (bits == 0x80000000u) bits = 0u;
            const uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            const uint b11 = key >> 21u;
            const bool is_gt = (j < p.n_keys) && (b11 > tb);
            const bool is_eq = (j < p.n_keys) && (b11 == tb);

            const uint gt_mask = (uint)simd_vote::vote_t(simd_ballot(is_gt));
            if (gt_mask) {
                uint gt_base = 0u;
                if (lane == 0u) gt_base = atomic_fetch_add_explicit(counters + tok * 2u + 0u, popcount(gt_mask), memory_order_relaxed);
                gt_base = simd_broadcast_first(gt_base);
                if (is_gt) {
                    const uint pos = gt_base + popcount(gt_mask & lane_mask);
                    if (pos < p.topk) gt_ids[(ulong)tok * p.topk + pos] = j;
                }
            }
            const uint eq_mask = (uint)simd_vote::vote_t(simd_ballot(is_eq));
            if (eq_mask) {
                uint eq_base = 0u;
                if (lane == 0u) eq_base = atomic_fetch_add_explicit(counters + tok * 2u + 1u, popcount(eq_mask), memory_order_relaxed);
                eq_base = simd_broadcast_first(eq_base);
                if (is_eq) {
                    const uint pos = eq_base + popcount(eq_mask & lane_mask);
                    if (pos < p.eq_cap) {
                        eq_keys[(ulong)tok * p.eq_cap + pos] = key;
                        eq_ids[(ulong)tok * p.eq_cap + pos] = j;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 4: exact 3x7-bit radix finish on pivot bin + deterministic bitonic sort -> ascending out_ids.
// Grid: (1, T, 1), TG: (256, 1, 1). Supports any topk <= 2048 (k_pad = next_pow2(topk)).
kernel void m5_prefill_finalize_topk(
    const device uint*      meta    [[buffer(0)]],
    const device uint*      gt_ids  [[buffer(1)]],
    const device uint*      eq_keys [[buffer(2)]],
    const device uint*      eq_ids  [[buffer(3)]],
    device uint*            out_ids [[buffer(4)]],
    constant M5PfIdxParams& p       [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    constexpr uint NT = 256u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint row = tg_pos.y;
    const uint thr_bin = meta[row * 4u + 0u];
    const uint n_gt    = meta[row * 4u + 1u];
    const uint n_eq    = min(meta[row * 4u + 2u], p.eq_cap);
    const uint K = p.topk;
    const uint K_PAD = p.k_pad;

    device uint* row_out = out_ids + (ulong)row * K;
    const device uint* row_gt  = gt_ids  + (ulong)row * K;
    const device uint* row_eqk = eq_keys + (ulong)row * p.eq_cap;
    const device uint* row_eqi = eq_ids  + (ulong)row * p.eq_cap;

    threadgroup uint out_s[2048];
    for (uint j = tid; j < K_PAD; j += NT)
        out_s[j] = (j < n_gt) ? row_gt[j] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint need = (K > n_gt) ? (K - n_gt) : 0u;
    if (need > 0u) {
        if (n_eq <= need) {
            for (uint j = tid; j < n_eq; j += NT) out_s[n_gt + j] = row_eqi[j];
        } else {
            threadgroup atomic_uint hist[128];
            threadgroup uint scan_buf[9];
            threadgroup uint prefix_tg, rem_tg, eq_gt_tg, tie_cnt_tg;
            if (tid == 0u) {
                prefix_tg = thr_bin << 21u;
                rem_tg = need;
                eq_gt_tg = 0u;
                tie_cnt_tg = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 3u; ++pass) {
                const uint shift = 14u - pass * 7u;
                const uint mask_hi = (~0u << (21u - pass * 7u));
                const uint pref = prefix_tg;
                const uint rem = rem_tg;
                if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = tid; j < n_eq; j += NT) {
                    const uint key = row_eqk[j];
                    if ((key & mask_hi) == pref) {
                        const uint bin = (key >> shift) & 127u;
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint c = (tid < 128u) ? atomic_load_explicit(&hist[127u - tid], memory_order_relaxed) : 0u;
                const uint sg_inc = simd_prefix_inclusive_sum(c);
                if (lane == 31u) scan_buf[sg] = sg_inc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                    const uint ex = simd_prefix_exclusive_sum(v);
                    if (lane < 8u) scan_buf[lane] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint inc_hi = sg_inc + scan_buf[sg];
                const uint exc_hi = inc_hi - c;
                if (tid < 128u && exc_hi < rem && inc_hi >= rem) {
                    prefix_tg = pref | ((127u - tid) << shift);
                    rem_tg = rem - exc_hi;
                    eq_gt_tg += exc_hi;
                    if (pass == 2u) tie_cnt_tg = c;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint thr_key = prefix_tg;
            const uint n_eq_gt = eq_gt_tg;
            const uint need_tie = need - n_eq_gt;
            const uint tie_tot = tie_cnt_tg;

            uint gt_so_far = 0u, tie_so_far = 0u;
            const bool easy_tie = (tie_tot <= need_tie);
            for (uint base = 0u; base < n_eq; base += NT) {
                const uint i = base + tid;
                bool is_gt = false, is_tie = false;
                uint idx_val = 0u;
                if (i < n_eq) {
                    const uint key = row_eqk[i];
                    idx_val = row_eqi[i];
                    is_gt = (key > thr_key);
                    is_tie = easy_tie && (key == thr_key);
                }
                const uint packed = (is_gt ? 1u : 0u) | (is_tie ? (1u << 16u) : 0u);
                const uint sg_ex = simd_prefix_exclusive_sum(packed);
                const uint sg_tot = simd_sum(packed);
                if (lane == 0u) scan_buf[sg] = sg_tot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                    const uint ex = simd_prefix_exclusive_sum(v);
                    if (lane < 8u) scan_buf[lane] = ex;
                    if (lane == 7u) scan_buf[8] = ex + v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint off = scan_buf[sg] + sg_ex;
                if (is_gt) {
                    const uint rk = gt_so_far + (off & 0xFFFFu);
                    if (rk < n_eq_gt) out_s[n_gt + rk] = idx_val;
                } else if (is_tie) {
                    const uint rk = tie_so_far + (off >> 16u);
                    if (rk < need_tie) out_s[n_gt + n_eq_gt + rk] = idx_val;
                }
                const uint tot = scan_buf[8];
                gt_so_far += (tot & 0xFFFFu);
                tie_so_far += (tot >> 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (!easy_tie && need_tie > 0u) {
                threadgroup uint id_pref_tg, id_rem_tg;
                if (tid == 0u) { id_pref_tg = 0u; id_rem_tg = need_tie; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pass = 0u; pass < 4u; ++pass) {
                    const uint shift = 21u - pass * 7u;
                    const uint mask_hi = (pass == 0u) ? 0u : (~0u << (28u - pass * 7u));
                    const uint pref = id_pref_tg;
                    const uint rem = id_rem_tg;
                    if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < n_eq; j += NT) {
                        if (row_eqk[j] == thr_key) {
                            const uint idv = row_eqi[j];
                            if ((idv & mask_hi) == pref) {
                                const uint bin = (idv >> shift) & 127u;
                                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c = (tid < 128u) ? atomic_load_explicit(&hist[tid], memory_order_relaxed) : 0u;
                    const uint sg_inc = simd_prefix_inclusive_sum(c);
                    if (lane == 31u) scan_buf[sg] = sg_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                        const uint ex = simd_prefix_exclusive_sum(v);
                        if (lane < 8u) scan_buf[lane] = ex;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint inc_lo = sg_inc + scan_buf[sg];
                    const uint exc_lo = inc_lo - c;
                    if (tid < 128u && exc_lo < rem && inc_lo >= rem) {
                        id_pref_tg = pref | (tid << shift);
                        id_rem_tg = rem - exc_lo;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const uint thr_id = id_pref_tg;
                uint lt_so_far = 0u;
                for (uint base = 0u; base < n_eq; base += NT) {
                    const uint i = base + tid;
                    bool take = false;
                    uint idx_val = 0u;
                    if (i < n_eq && row_eqk[i] == thr_key) {
                        idx_val = row_eqi[i];
                        take = (idx_val <= thr_id);
                    }
                    const uint sg_ex = simd_prefix_exclusive_sum(take ? 1u : 0u);
                    const uint sg_tot = simd_sum(take ? 1u : 0u);
                    if (lane == 0u) scan_buf[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                        const uint ex = simd_prefix_exclusive_sum(v);
                        if (lane < 8u) scan_buf[lane] = ex;
                        if (lane == 7u) scan_buf[8] = ex + v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (take) {
                        const uint rk = lt_so_far + scan_buf[sg] + sg_ex;
                        if (rk < need_tie) out_s[n_gt + n_eq_gt + rk] = idx_val;
                    }
                    lt_so_far += scan_buf[8];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k_step = 2u; k_step <= K_PAD; k_step <<= 1u) {
        for (uint j_step = k_step >> 1u; j_step > 0u; j_step >>= 1u) {
            for (uint i = tid; i < K_PAD; i += NT) {
                const uint ixj = i ^ j_step;
                if (ixj > i) {
                    const uint a = out_s[i];
                    const uint b = out_s[ixj];
                    const bool dir = ((i & k_step) == 0u);
                    if (dir ? (a > b) : (a < b)) {
                        out_s[i] = b;
                        out_s[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint j = tid; j < K; j += NT) row_out[j] = out_s[j];
}

// NAX BK=64 Coalesced Shared-KV 16-Head MQA (H=16, D=256) supporting BOTH Dense & Sparse
// and BOTH FP8 E4M3FN/E8M0 KV (`FP8=true`, `half` NAX) AND BF16 KV (`FP8=false`, `bfloat` NAX).
// Stages scaled Q into 8 KiB SRAM `tg_q` (total SRAM = 26.3 KiB <= 32 KiB).
// Grid: (T, 1, 1), TG: (128, 1, 1).
template <bool FP8, typename ElemT, typename Vec4T>
inline void impl_pf_nax_mqa_bk64(
    const device bfloat* q,
    const device void*   k_raw,
    const device uchar*  k_scale,
    const device void*   v_raw,
    const device uchar*  v_scale,
    const device uint*   ids,
    device bfloat*       out,
    M5PfMqaParams        p,
    uint row,
    uint tid,
    threadgroup ElemT* tg_q,
    threadgroup ElemT* tg_kv,
    threadgroup ElemT* tg_sp,
    threadgroup float* tg_alpha,
    threadgroup float* tg_inv_mass,
    threadgroup uint*  tg_kidx
) {
    constexpr uint BK = 64u, MQ = 16u, D = 256u, NT = 128u, ROWS_PER_SG = 4u;
    const uint lane = tid & 31u, sg = tid >> 5u;
    const uint end = p.pos0 + row + 1u;
    const bool ranked = (p.sparse != 0u) && (end > p.topk);
    const uint count = ranked ? p.topk : end;
    const device uint* row_ids = ranked ? (ids + (ulong)row * p.topk) : nullptr;
    const ulong q_base = (ulong)row * MQ * D;

    // Load Q [16, 256] into SRAM scaled by 1/sqrt(256) = 0.0625f.
    for (uint i = tid; i < (MQ * D) / 4u; i += NT) {
        const float4 qv = float4(*(const device bfloat4*)(q + q_base + i * 4u)) * 0.0625f;
        ((threadgroup Vec4T*)tg_q)[i] = Vec4T(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_peak[ROWS_PER_SG], row_mass[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) { row_peak[r] = -1.e30f; row_mass[r] = 0.0f; }

    constexpr auto desc_qk = matmul2d_descriptor(
        64, 16, 128, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 128, 64, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    using kv_t   = tensor<threadgroup ElemT, extents<int, 128, BK>, tensor_inline>;
    using qh_t   = tensor<threadgroup ElemT, extents<int, 128, MQ>, tensor_inline>;
    using sf_t   = tensor<threadgroup float, extents<int, MQ, BK>, tensor_inline>;
    using sp_t   = tensor<threadgroup ElemT, extents<int, BK, MQ>, tensor_inline>;
    using str_t  = array<int64_t, 2>;

    kv_t tK(tg_kv, extents<int, 128, BK>());
    qh_t tQ0(tg_q +   0u, extents<int, 128, MQ>(), str_t{1, 256});
    qh_t tQ1(tg_q + 128u, extents<int, 128, MQ>(), str_t{1, 256});
    sf_t tS_f32((threadgroup float*)tg_kv, extents<int, MQ, BK>());
    sp_t tP(tg_sp, extents<int, BK, MQ>());
    kv_t tV(tg_kv, extents<int, 128, BK>());

    auto oT0 = op_pv.template get_destination_cooperative_tensor<sp_t, kv_t, float>();
    auto oT1 = op_pv.template get_destination_cooperative_tensor<sp_t, kv_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i)
        if (oT0.is_valid_element(i)) { oT0[i] = 0.0f; oT1[i] = 0.0f; }

    constexpr uint K_PER_PASS = NT / 8u; // 16 keys/pass
    constexpr uint N_PASS = BK / K_PER_PASS; // 4 passes
    const uint grp8 = tid >> 3u;
    const uint lan8 = tid & 7u;

    const device uchar*  k_u8 = (const device uchar*)k_raw;
    const device uchar*  v_u8 = (const device uchar*)v_raw;
    const device bfloat* k_bf = (const device bfloat*)k_raw;
    const device bfloat* v_bf = (const device bfloat*)v_raw;

    for (uint base = 0u; base < count; base += BK) {
        if (tid < BK) {
            const uint kpos = base + tid;
            tg_kidx[tid] = (kpos < count) ? (ranked ? row_ids[kpos] : kpos) : end;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op_qk.template get_destination_cooperative_tensor<kv_t, qh_t, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;

        #pragma unroll
        for (uint dh = 0u; dh < 2u; ++dh) {
            const uint d_base = dh * 128u;
            #pragma unroll
            for (uint pass = 0u; pass < N_PASS; ++pass) {
                const uint k_loc = pass * K_PER_PASS + grp8;
                const uint j = tg_kidx[k_loc];
                threadgroup Vec4T* dst_ptr = (threadgroup Vec4T*)(tg_kv + k_loc * 128u + lan8 * 16u);
                if (j < end) {
                    if constexpr (FP8) {
                        const uint eb = (uint)k_scale[(ulong)j * 2ul + dh];
                        const uint4 raw = *(const device uint4*)(k_u8 + (ulong)j * D + d_base + lan8 * 16u);
                        const uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                        const uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                        const ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                        const ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                        const ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                        const ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                        if (eb >= 105u && eb <= 133u) {
                            const half hs = as_type<half>(ushort((eb - 104u) << 10u));
                            dst_ptr[0] = Vec4T(as_type<half4>(b0) * hs);
                            dst_ptr[1] = Vec4T(as_type<half4>(b1) * hs);
                            dst_ptr[2] = Vec4T(as_type<half4>(b2) * hs);
                            dst_ptr[3] = Vec4T(as_type<half4>(b3) * hs);
                        } else {
                            const float ks = as_type<float>((eb + 8u) << 23u);
                            dst_ptr[0] = Vec4T(clamp(float4(as_type<half4>(b0)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[1] = Vec4T(clamp(float4(as_type<half4>(b1)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[2] = Vec4T(clamp(float4(as_type<half4>(b2)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[3] = Vec4T(clamp(float4(as_type<half4>(b3)) * ks, -65504.0f, 65504.0f));
                        }
                    } else {
                        const device bfloat4* src_ptr = (const device bfloat4*)(k_bf + (ulong)j * D + d_base + lan8 * 16u);
                        dst_ptr[0] = Vec4T(src_ptr[0]);
                        dst_ptr[1] = Vec4T(src_ptr[1]);
                        dst_ptr[2] = Vec4T(src_ptr[2]);
                        dst_ptr[3] = Vec4T(src_ptr[3]);
                    }
                } else {
                    dst_ptr[0] = Vec4T(0); dst_ptr[1] = Vec4T(0);
                    dst_ptr[2] = Vec4T(0); dst_ptr[3] = Vec4T(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_qk.run(tK, tQ0, cT);
            else          op_qk.run(tK, tQ1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        cT.store(tS_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup float* s_buf = (const threadgroup float*)tg_kv;
        const bool v0 = (tg_kidx[lane] < end);
        const bool v1 = (tg_kidx[lane + 32u] < end);
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const uint q_row = sg * ROWS_PER_SG + r;
            const float s0 = v0 ? s_buf[lane * MQ + q_row] : -1.e30f;
            const float s1 = v1 ? s_buf[(lane + 32u) * MQ + q_row] : -1.e30f;
            const float blk_max = simd_max(max(s0, s1));
            const float next_peak = max(row_peak[r], blk_max);
            const float a = (row_mass[r] > 0.0f) ? exp(row_peak[r] - next_peak) : 0.0f;
            const float p0 = v0 ? exp(s0 - next_peak) : 0.0f;
            const float p1 = v1 ? exp(s1 - next_peak) : 0.0f;
            row_mass[r] = row_mass[r] * a + simd_sum(p0 + p1);
            row_peak[r] = next_peak;
            tg_sp[q_row * BK + lane]       = (ElemT)p0;
            tg_sp[q_row * BK + lane + 32u] = (ElemT)p1;
            if (lane == 0u) tg_alpha[q_row] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
            if (oT0.is_valid_element(i)) {
                auto idx = oT0.get_multidimensional_index(i);
                const float a = tg_alpha[(uint)idx[1]];
                oT0[i] *= a; oT1[i] *= a;
            }
        }

        #pragma unroll
        for (uint dh = 0u; dh < 2u; ++dh) {
            const uint d_base = dh * 128u;
            #pragma unroll
            for (uint pass = 0u; pass < N_PASS; ++pass) {
                const uint k_loc = pass * K_PER_PASS + grp8;
                const uint j = tg_kidx[k_loc];
                threadgroup Vec4T* dst_ptr = (threadgroup Vec4T*)(tg_kv + k_loc * 128u + lan8 * 16u);
                if (j < end) {
                    if constexpr (FP8) {
                        const uint eb = (uint)v_scale[(ulong)j * 2ul + dh];
                        const uint4 raw = *(const device uint4*)(v_u8 + (ulong)j * D + d_base + lan8 * 16u);
                        const uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                        const uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                        const ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                        const ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                        const ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                        const ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                        if (eb >= 105u && eb <= 133u) {
                            const half hs = as_type<half>(ushort((eb - 104u) << 10u));
                            dst_ptr[0] = Vec4T(as_type<half4>(b0) * hs);
                            dst_ptr[1] = Vec4T(as_type<half4>(b1) * hs);
                            dst_ptr[2] = Vec4T(as_type<half4>(b2) * hs);
                            dst_ptr[3] = Vec4T(as_type<half4>(b3) * hs);
                        } else {
                            const float vs = as_type<float>((eb + 8u) << 23u);
                            dst_ptr[0] = Vec4T(clamp(float4(as_type<half4>(b0)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[1] = Vec4T(clamp(float4(as_type<half4>(b1)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[2] = Vec4T(clamp(float4(as_type<half4>(b2)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[3] = Vec4T(clamp(float4(as_type<half4>(b3)) * vs, -65504.0f, 65504.0f));
                        }
                    } else {
                        const device bfloat4* src_ptr = (const device bfloat4*)(v_bf + (ulong)j * D + d_base + lan8 * 16u);
                        dst_ptr[0] = Vec4T(src_ptr[0]);
                        dst_ptr[1] = Vec4T(src_ptr[1]);
                        dst_ptr[2] = Vec4T(src_ptr[2]);
                        dst_ptr[3] = Vec4T(src_ptr[3]);
                    }
                } else {
                    dst_ptr[0] = Vec4T(0); dst_ptr[1] = Vec4T(0);
                    dst_ptr[2] = Vec4T(0); dst_ptr[3] = Vec4T(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dh == 0u) op_pv.run(tP, tV, oT0);
            else          op_pv.run(tP, tV, oT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r)
        if (lane == 0u) tg_inv_mass[sg * ROWS_PER_SG + r] = (row_mass[r] > 0.0f) ? (1.0f / row_mass[r]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
        if (oT0.is_valid_element(i)) {
            auto idx = oT0.get_multidimensional_index(i);
            const uint d_loc = (uint)idx[0], q_row = (uint)idx[1];
            const float inv = tg_inv_mass[q_row];
            const ulong row_off = q_base + (ulong)q_row * D + d_loc;
            out[row_off +   0u] = (bfloat)(oT0[i] * inv);
            out[row_off + 128u] = (bfloat)(oT1[i] * inv);
        }
    }
}

kernel void m5_prefill_nax_mqa_fp8(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant M5PfMqaParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_q[16u * 256u];
    threadgroup half tg_kv[64u * 128u];
    threadgroup half tg_sp[16u * 64u];
    threadgroup float tg_alpha[16u];
    threadgroup float tg_inv_mass[16u];
    threadgroup uint  tg_kidx[64u];
    impl_pf_nax_mqa_bk64<true, half, half4>(q, k, ks, v, vs, ids, out, p, row, tid, tg_q, tg_kv, tg_sp, tg_alpha, tg_inv_mass, tg_kidx);
}

kernel void m5_prefill_nax_mqa_bf16(
    const device bfloat* q [[buffer(0)]], const device void* k [[buffer(1)]], const device uchar* ks [[buffer(2)]],
    const device void* v [[buffer(3)]], const device uchar* vs [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant M5PfMqaParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tg_q[16u * 256u];
    threadgroup bfloat tg_kv[64u * 128u];
    threadgroup bfloat tg_sp[16u * 64u];
    threadgroup float tg_alpha[16u];
    threadgroup float tg_inv_mass[16u];
    threadgroup uint  tg_kidx[64u];
    impl_pf_nax_mqa_bk64<false, bfloat, bfloat4>(q, k, ks, v, vs, ids, out, p, row, tid, tg_q, tg_kv, tg_sp, tg_alpha, tg_inv_mass, tg_kidx);
}
#endif

// ============================================================================
// Section 4: Batched MoE (Contiguous Gather + SRAM-LUT NAX Mixed-Rate W1/W2)
// ============================================================================

// Gather rotated z1 [T, 768] FP16 into contiguous per-expert batch rows `z1_packed [n_routes, 768]`.
// Grid: (n_routes, 1, 1), TG: (192, 1, 1) (each thread copies 1 half4 = 768 halfs / TG).
kernel void m5_prefill_gather_z1_f16(
    const device half* z1      [[buffer(0)]],
    const device uint* tok_ids [[buffer(1)]],
    device half*       out     [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint tok = tok_ids[row];
    const device half4* src = (const device half4*)(z1 + (ulong)tok * 768ul);
    device half4* dst = (device half4*)(out + (ulong)row * 768ul);
    dst[tid] = src[tid];
}

#if __METAL_VERSION__ >= 400
// Mixed-rate NAX MoE projection (`DOWN=false`: W1 [4096, 768] + clamped ReLU^2 -> moe_h;
// `DOWN=true`: W2 [768, 4096] -> direct write to `moe_out[u_out_off[u] + tok, 768]`).
// Uses 8 KiB SRAM `tg_lut[4096]` + 8 KiB SRAM `tg_w[64 * 64]` (16 KiB total) + flat tile list `(u, t0)`!
// Grid: (ROWS / 64, n_tiles, 1), TG: (128, 1, 1).
template <bool DOWN, int NT>
inline void impl_pf_nax_mixed_moe(
    const device half*        z_in,
    const device uint*        slab,
    const device uint*        u_blocks,
    const device uchar*       u_rates,
    const device uint*        u_off,
    const device uint*        u_cnt,
    const device uint*        u_out_off,
    const device M5PfMoeTile* tiles,
    const device uchar*       shifts,
    const device half*        book,
    device bfloat*            out,
    uint2                     tg,
    uint                      tid,
    threadgroup half*         tg_lut,
    threadgroup half*         tg_w
) {
    constexpr uint ROWS = DOWN ? 768u : 4096u;
    constexpr uint N    = DOWN ? 4096u : 768u;
    constexpr uint MT = 64u, KT = 64u, N_THR = 128u;
    constexpr uint C_PER_ROW = KT / 8u; // 8
    constexpr uint CHUNKS_PER_THR = (MT * KT / 8u) / N_THR; // 4

    const M5PfMoeTile tile = tiles[tg.y];
    const uint u = tile.u;
    const uint t0 = tile.t0;
    const uint cnt = u_cnt[u];
    if (t0 >= cnt) return;
    const uint valid_t = min((uint)NT, cnt - t0);
    const uint base = tg.x * MT;
    if (base >= ROWS) return;

    const uint r = (uint)u_rates[u];
    const uint width = 8u + 2u * r;
    const uint stride = (N * width + 255u) / 256u;
    const uint start_off = DOWN ? (4096u * ((768u * width + 255u) / 256u) + 2048u) : 0u;
    const device uint* raw = slab + (ulong)u_blocks[u] * 4ul + start_off;
    const device half* scale = (const device half*)(raw + (ulong)ROWS * stride);
    const device uchar* delta = shifts + 8u * r;
    const uint d0 = delta[0], d1 = delta[1], d2 = delta[2], d3 = delta[3];
    const uint d4 = delta[4], d5 = delta[5], d6 = delta[6], d7 = delta[7];

    // Stage 4096-entry FP16 codebook into 8 KiB SRAM once per threadgroup.
    const device half4* lut_src = (const device half4*)(book + 4096u * r);
    threadgroup half4* lut_dst = (threadgroup half4*)tg_lut;
    #pragma unroll
    for (uint i = tid; i < 1024u; i += N_THR) lut_dst[i] = lut_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half* z_base = z_in + (ulong)(u_off[u] + t0) * N;
    const ulong dst_tok_base = (ulong)(DOWN ? u_out_off[u] : u_off[u]) + t0;

    using dev_ext_t = extents<int, dynamic_extent, dynamic_extent>;
    using tg_ext_t  = extents<int, (int)KT, (int)MT>;
    using ref_x_t   = extents<int, (int)KT, NT>;
    using str_t     = array<int64_t, 2>;
    using tg_w_t    = tensor<threadgroup half, tg_ext_t, tensor_inline>;
    using dev_x_t   = tensor<device half, dev_ext_t, tensor_inline>;
    using x_ref_t   = tensor<device half, ref_x_t, tensor_inline>;

    tg_w_t tW(tg_w, tg_ext_t(), str_t{1, (int)KT});
    constexpr auto desc = matmul2d_descriptor(
        (int)MT, NT, (int)KT, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<tg_w_t, x_ref_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k = 0u; k < N; k += KT) {
        #pragma unroll
        for (uint ci = 0u; ci < CHUNKS_PER_THR; ++ci) {
            const uint g_ch = tid + ci * N_THR;
            const uint r_loc = g_ch / C_PER_ROW;
            const uint c8 = g_ch - r_loc * C_PER_ROW;
            const uint row = base + r_loc;
            const uint col = k + c8 * 8u;
            const device uint* row_data = raw + (ulong)row * stride;
            const uint bit = ((N >> 3u) - 1u - (col >> 3u)) * width;
            const uint wj = bit >> 5u, off = bit & 31u;
            const uint lo = row_data[wj];
            const uint hi = (wj + 1u < stride) ? row_data[wj + 1u] : 0u;
            const uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            threadgroup half4* wp = (threadgroup half4*)(tg_w + r_loc * KT + c8 * 8u);
            wp[0] = half4(tg_lut[(bits >> d0) & 4095u], tg_lut[(bits >> d1) & 4095u], tg_lut[(bits >> d2) & 4095u], tg_lut[(bits >> d3) & 4095u]);
            wp[1] = half4(tg_lut[(bits >> d4) & 4095u], tg_lut[(bits >> d5) & 4095u], tg_lut[(bits >> d6) & 4095u], tg_lut[(bits >> d7) & 4095u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dev_x_t vX((device half*)(z_base + k), dev_ext_t((int)KT, (int)valid_t), str_t{1, (int)N});
        op.run(tW, vX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint tok = (uint)idx[0], r_loc = (uint)idx[1];
            const uint row = base + r_loc;
            if (tok < valid_t && row < ROWS) {
                if constexpr (!DOWN) {
                    const float a = (float)(bfloat)(cT[i] * (float)scale[row]);
                    const float v = (float)(bfloat)(16.0f * tanh(clamp(a * (1.0f / 16.0f), -10.0f, 10.0f)));
                    out[(dst_tok_base + tok) * ROWS + row] = (bfloat)(v > 0.0f ? v * v : 0.0f);
                } else {
                    out[(dst_tok_base + tok) * ROWS + row] = (bfloat)(cT[i] * (float)scale[row]);
                }
            }
        }
    }
}

kernel void m5_prefill_nax_mixed_w1_nt16(
    const device half* z [[buffer(0)]], const device uint* slab [[buffer(1)]],
    const device uint* blks [[buffer(2)]], const device uchar* rts [[buffer(3)]],
    const device uint* off [[buffer(4)]], const device uint* cnt [[buffer(5)]],
    const device uint* out_off [[buffer(6)]], const device M5PfMoeTile* tiles [[buffer(7)]],
    const device uchar* shifts [[buffer(8)]], const device half* book [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[4096];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_mixed_moe<false, 16>(z, slab, blks, rts, off, cnt, out_off, tiles, shifts, book, out, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_mixed_w1_nt64(
    const device half* z [[buffer(0)]], const device uint* slab [[buffer(1)]],
    const device uint* blks [[buffer(2)]], const device uchar* rts [[buffer(3)]],
    const device uint* off [[buffer(4)]], const device uint* cnt [[buffer(5)]],
    const device uint* out_off [[buffer(6)]], const device M5PfMoeTile* tiles [[buffer(7)]],
    const device uchar* shifts [[buffer(8)]], const device half* book [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[4096];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_mixed_moe<false, 64>(z, slab, blks, rts, off, cnt, out_off, tiles, shifts, book, out, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_mixed_w2_nt16(
    const device half* z [[buffer(0)]], const device uint* slab [[buffer(1)]],
    const device uint* blks [[buffer(2)]], const device uchar* rts [[buffer(3)]],
    const device uint* off [[buffer(4)]], const device uint* cnt [[buffer(5)]],
    const device uint* out_off [[buffer(6)]], const device M5PfMoeTile* tiles [[buffer(7)]],
    const device uchar* shifts [[buffer(8)]], const device half* book [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[4096];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_mixed_moe<true, 16>(z, slab, blks, rts, off, cnt, out_off, tiles, shifts, book, out, tg, tid, tg_lut, tg_w);
}

kernel void m5_prefill_nax_mixed_w2_nt64(
    const device half* z [[buffer(0)]], const device uint* slab [[buffer(1)]],
    const device uint* blks [[buffer(2)]], const device uchar* rts [[buffer(3)]],
    const device uint* off [[buffer(4)]], const device uint* cnt [[buffer(5)]],
    const device uint* out_off [[buffer(6)]], const device M5PfMoeTile* tiles [[buffer(7)]],
    const device uchar* shifts [[buffer(8)]], const device half* book [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_lut[4096];
    threadgroup half tg_w[64u * 64u];
    impl_pf_nax_mixed_moe<true, 64>(z, slab, blks, rts, off, cnt, out_off, tiles, shifts, book, out, tg, tid, tg_lut, tg_w);
}
#endif
