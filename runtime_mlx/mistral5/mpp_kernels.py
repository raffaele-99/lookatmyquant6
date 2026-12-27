"""Apple M5/M6 MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`) kernels for Mistral 5 Nano.

Provides hardware-accelerated Neural Accelerator kernels for:
- 2-matrix MoE prefill (`W1` with fused clamped squared-ReLU, `W2` with row/block scales)
  across uniform trellis rates (`rtr*`), `mxfp4`, and `mixed` (`rtr1..rtr2p5`).
- Fused FP8 quantization + rotation pre-transforms (`768` Paley-Sylvester, `4096` FWHT).
- Fused long-context DSA indexer scoring with optional per-block maxima emission.
"""

from __future__ import annotations

import os
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

from ..common.dense_stage import _has_mpp
from . import MIXED_RATES
from . import PERIODS as _PERIODS

_FP4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)

_MPP_HEADER = (
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace mpp::tensor_ops;\n"
)


def mpp_enabled() -> bool:
    """Return True when Apple M5/M6 MPP acceleration is available and enabled."""
    return _has_mpp() and os.environ.get("LAMQ_M5_MPP", "1") != "0"


def _row_bytes(rate: str, n: int) -> int:
    if rate in _PERIODS:
        period = _PERIODS[rate]
        return 4 * ((n // len(period) * sum(period) + 31) // 32)
    return n * {"lm4": 4, "lm6": 6, "lm8": 8, "mxfp4": 4}[rate] // 8


def _matrix_bytes(rate: str, rows: int, n: int) -> int:
    return rows * (_row_bytes(rate, n) + (n // 32 if rate == "mxfp4" else 2))


def _expert_bytes(dim: int, inter: int, rate: str) -> int:
    return _matrix_bytes(rate, inter, dim) + _matrix_bytes(rate, dim, inter)


# ---------------------------------------------------------------------------
# Fused FP8 Quantize + Rotation Pre-Transforms (BF16 Output)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _quant_rotate768_f16_kernel():
    """Fused 32-elem E4M3 quantization + signs + Sylvester(64) x Paley(12) -> FP16."""
    return mx.fast.metal_kernel(
        name="nano_mpp_qrot768_f16",
        input_names=["x", "signs", "paley"],
        output_names=["out"],
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        ulong base = ulong(row) * 768ul;
        threadgroup float tg[768];
        #pragma unroll
        for (uint blk = 0; blk < 12u; ++blk) {
            uint idx = blk * 64u + tid;
            float a = float(x[base + idx]);
            float peak = simd_max(abs(a)) * (1.0f / 448.0f);
            float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
            float step = max(
                as_type<float>(as_type<uint>(abs(a)) & 0x7f800000u) * 0.125f,
                s == 0.0f ? 1.0f : s * (1.0f / 512.0f)
            );
            tg[idx] = (rint(a / step) * step) * signs[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float val[12];
        #pragma unroll
        for (uint j = 0; j < 12u; ++j) val[j] = tg[tid * 12u + j];
        #pragma unroll
        for (uint st = 1u; st < 32u; st *= 2u) {
            #pragma unroll
            for (uint j = 0; j < 12u; ++j) {
                float other = simd_shuffle_xor(val[j], ushort(st));
                val[j] = other + ((tid & st) ? -val[j] : val[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 12u; ++j) tg[j * 64u + tid] = val[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr float inv_sq = 0.03608439182435161f;
        #pragma unroll
        for (uint j = 0; j < 12u; ++j)
            val[j] = (tg[j * 64u + (tid ^ 32u)] + ((tid & 32u) ? -val[j] : val[j])) * inv_sq;
        // Exact Paley-12 quadratic-residue complement CSE (p=11, NQR={2,6,7,8,10}):
        // 0 global loads and 67 register ops instead of 144 global loads + 144 FMAs.
        float u0=val[1], u1=val[2], u2=val[3], u3=val[4], u4=val[5], u5=val[6];
        float u6=val[7], u7=val[8], u8=val[9], u9=val[10], u10=val[11];
        float s11 = u0+u1+u2+u3+u4+u5+u6+u7+u8+u9+u10;
        float B = s11 - val[0];
        float a0=u0+u1, a1=u1+u2, a2=u2+u3, a3=u3+u4, a4=u4+u5, a5=u5+u6;
        float a6=u6+u7, a7=u7+u8, a8=u8+u9, a9=u9+u10, a10=u10+u0;
        float b0=u0+u4, b1=u1+u5, b2=u2+u6, b3=u3+u7, b4=u4+u8, b5=u5+u9;
        float b6=u6+u10, b7=u7+u0, b8=u8+u1, b9=u9+u2, b10=u10+u3;
        ulong o = base + tid * 12u;
        out[o + 0u]  = half(clamp(val[0] + s11, -65504.0f, 65504.0f));
        out[o + 1u]  = half(clamp(B - 2.0f*(b2 + a7 + u10), -65504.0f, 65504.0f));
        out[o + 2u]  = half(clamp(B - 2.0f*(b3 + a8 + u0), -65504.0f, 65504.0f));
        out[o + 3u]  = half(clamp(B - 2.0f*(b4 + a9 + u1), -65504.0f, 65504.0f));
        out[o + 4u]  = half(clamp(B - 2.0f*(b5 + a10 + u2), -65504.0f, 65504.0f));
        out[o + 5u]  = half(clamp(B - 2.0f*(b6 + a0 + u3), -65504.0f, 65504.0f));
        out[o + 6u]  = half(clamp(B - 2.0f*(b7 + a1 + u4), -65504.0f, 65504.0f));
        out[o + 7u]  = half(clamp(B - 2.0f*(b8 + a2 + u5), -65504.0f, 65504.0f));
        out[o + 8u]  = half(clamp(B - 2.0f*(b9 + a3 + u6), -65504.0f, 65504.0f));
        out[o + 9u]  = half(clamp(B - 2.0f*(b10 + a4 + u7), -65504.0f, 65504.0f));
        out[o + 10u] = half(clamp(B - 2.0f*(b0 + a5 + u8), -65504.0f, 65504.0f));
        out[o + 11u] = half(clamp(B - 2.0f*(b1 + a6 + u9), -65504.0f, 65504.0f));
        """,
    )


@lru_cache(None)
def _quant_hadamard4096_f16_kernel():
    """Fused 32-elem E4M3 quantization + signs + 4096-point FWHT -> FP16 (1 barrier, 0-bank-conflict SRAM)."""
    return mx.fast.metal_kernel(
        name="nano_mpp_qhad4096_f16",
        input_names=["x", "signs"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        ulong base = ulong(row) * 4096ul;
        threadgroup float4 tg[32 * 33];
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {
            uint gtid = blk * 256u + tid;
            uint idx4 = gtid * 4u;
            float4 fv = float4(*(const device bfloat4*)(x + base + idx4));
            float4 sg4 = *(const device float4*)(signs + idx4);
            float4 af = abs(fv);
            float m4 = max(max(af.x, af.y), max(af.z, af.w));
            // 8 consecutive lanes (32 elements) share one E4M3 quantization block.
            m4 = max(m4, simd_shuffle_xor(m4, 1u));
            m4 = max(m4, simd_shuffle_xor(m4, 2u));
            m4 = max(m4, simd_shuffle_xor(m4, 4u));
            float peak = m4 * (1.0f / 448.0f);
            float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
            float min_step = (s == 0.0f) ? 1.0f : (s * (1.0f / 512.0f));
            float4 st4 = max(
                float4(
                    as_type<float>(as_type<uint>(af.x) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.y) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.z) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.w) & 0x7f800000u)
                ) * 0.125f,
                float4(min_step)
            );
            // Exact reciprocal for power-of-two IEEE-754 float step via exponent complement.
            float4 inv4 = float4(
                as_type<float>(0x7f000000u - as_type<uint>(st4.x)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.y)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.z)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.w))
            );
            float4 qv = (rint(fv * inv4) * st4) * sg4;
            // 4-point in-register FWHT + 32-lane SIMD FWHT = 128-point FWHT before barrier.
            float a0 = qv.x + qv.y, a1 = qv.x - qv.y;
            float a2 = qv.z + qv.w, a3 = qv.z - qv.w;
            qv = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            tg[(gtid >> 5u) * 33u + (gtid & 31u)] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr float inv_sq = 0.015625f;
        // Final 32-point SIMD FWHT across stride 128 completes 4096-point FWHT in 1 barrier (0 bank conflicts).
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint c32 = p * 8u + sg;
            float4 qv = tg[lane * 33u + c32];
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            *(device half4*)(out + base + (lane * 32u + c32) * 4u) = half4(clamp(qv * inv_sq, -65504.0f, 65504.0f));
        }
        """,
    )


@lru_cache(None)
def _quant_hadamard4096_f16_valid_kernel():
    """Valid-only fused 32-elem E4M3 quantization + signs + 1-barrier 0-bank-conflict 4096 FWHT -> FP16."""
    return mx.fast.metal_kernel(
        name="nano_mpp_qhad4096_f16_valid",
        input_names=["x", "signs", "valid_lens"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint hits = uint(x_shape[1]);
        uint route = row / hits;
        uint tok = row - route * hits;
        if (tok >= valid_lens[route]) return;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        ulong base = ulong(row) * 4096ul;
        threadgroup float4 tg[32 * 33];
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {
            uint gtid = blk * 256u + tid;
            uint idx4 = gtid * 4u;
            float4 fv = float4(*(const device bfloat4*)(x + base + idx4));
            float4 sg4 = *(const device float4*)(signs + idx4);
            float4 af = abs(fv);
            float m4 = max(max(af.x, af.y), max(af.z, af.w));
            m4 = max(m4, simd_shuffle_xor(m4, 1u));
            m4 = max(m4, simd_shuffle_xor(m4, 2u));
            m4 = max(m4, simd_shuffle_xor(m4, 4u));
            float peak = m4 * (1.0f / 448.0f);
            float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
            float min_step = (s == 0.0f) ? 1.0f : (s * (1.0f / 512.0f));
            float4 st4 = max(
                float4(
                    as_type<float>(as_type<uint>(af.x) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.y) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.z) & 0x7f800000u),
                    as_type<float>(as_type<uint>(af.w) & 0x7f800000u)
                ) * 0.125f,
                float4(min_step)
            );
            float4 inv4 = float4(
                as_type<float>(0x7f000000u - as_type<uint>(st4.x)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.y)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.z)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.w))
            );
            float4 qv = (rint(fv * inv4) * st4) * sg4;
            float a0 = qv.x + qv.y, a1 = qv.x - qv.y;
            float a2 = qv.z + qv.w, a3 = qv.z - qv.w;
            qv = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            tg[(gtid >> 5u) * 33u + (gtid & 31u)] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr float inv_sq = 0.015625f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint c32 = p * 8u + sg;
            float4 qv = tg[lane * 33u + c32];
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            *(device half4*)(out + base + (lane * 32u + c32) * 4u) = half4(clamp(qv * inv_sq, -65504.0f, 65504.0f));
        }
        """,
    )


def quant_hadamard4096_f16_valid(
    x: mx.array, signs: mx.array, valid_lens: mx.array
) -> mx.array:
    rows = x.size // 4096
    return _quant_hadamard4096_f16_valid_kernel()(
        inputs=[x, signs, valid_lens],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


@lru_cache(None)
def _fp8_round_bf16_kernel():
    """Single-launch 32-element block E4M3 quantization -> BF16 (for MXFP4)."""
    return mx.fast.metal_kernel(
        name="nano_mpp_fp8_round_bf16",
        input_names=["x"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        float a = float(x[i]);
        float peak = simd_max(abs(a)) * (1.0f / 448.0f);
        float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
        float step = max(
            as_type<float>(as_type<uint>(abs(a)) & 0x7f800000u) * 0.125f,
            s == 0.0f ? 1.0f : s * (1.0f / 512.0f)
        );
        out[i] = bfloat(rint(a / step) * step);
        """,
    )


def quant_rotate768_f16(x: mx.array, signs: mx.array, paley: mx.array) -> mx.array:
    rows = x.size // 768
    return _quant_rotate768_f16_kernel()(
        inputs=[x, signs, paley],
        grid=(rows * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


def quant_hadamard4096_f16(x: mx.array, signs: mx.array) -> mx.array:
    rows = x.size // 4096
    return _quant_hadamard4096_f16_kernel()(
        inputs=[x, signs],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


def fp8_round_bf16(x: mx.array) -> mx.array:
    return _fp8_round_bf16_kernel()(
        inputs=[x],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# MPP matmul2d MoE Prefill Kernels (W1 + W2, Uniform / MXFP4 / Mixed)
# ---------------------------------------------------------------------------


def _unpack_code(rate: str, n: int) -> tuple[str, list[str]]:
    """Decode eight consecutive columns per lane for trellis or MXFP4."""
    if rate in _PERIODS:
        period = _PERIODS[rate]
        ends = list(accumulate(period * (8 // len(period))))
        total = n // 8 * ends[-1]
        words = (total + 31) // 32
        body = f"""
            auto w = reinterpret_cast<const device uint*>(row_data);
            uint bit = {total - ends[-1]}u - (col / 8u) * {ends[-1]}u;
            uint wj = bit >> 5, off = bit & 31u;
            uint lo = w[wj], hi = wj + 1u < {words}u ? w[wj + 1u] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
        """
        if total % 32:
            body += f"if (!col) bits &= {(1 << ends[-1]) - 1}u;\n"
        if ends[-1] + 12 - ends[0] > 32:
            body += "uint carry = hi >> off;\n"
            if rate == "rtr3p5":
                body += f"if (off == 28u && wj + 2u < {words}u) carry |= w[wj + 2u] << 4;\n"
        indices = []
        for end in ends:
            shift = ends[-1] - end
            idx = f"(bits >> {shift}u)"
            if shift + 12 > 32:
                idx = f"({idx} | (carry << {32 - shift}u))"
            indices.append(f"{idx} & 4095u")
        return body, indices
    return (
        """
        uint codes4 = *reinterpret_cast<const device uint*>(row_data + (col >> 1));
        """,
        [f"(codes4 >> {i * 4}u) & 15u" for i in range(8)],
    )


@lru_cache(maxsize=128)
def _mpp_moe_kernel(
    rate: str,
    down: bool,
    offsets: bool,
    rows: int,
    n: int,
    m_tile: int,
    n_tile: int,
    k_tile: int,
    sg: int,
    valid_only: bool = False,
):
    """M5/M6 Neural Accelerator `mpp::tensor_ops::matmul2d` MoE projection kernel.

    Decodes `m_tile x k_tile` weights directly into threadgroup `bfloat` SRAM and reads
    activations directly through a `device bfloat` `metal::tensor` with hardware bounds
    clamping (`dynamic_extent`), supporting ragged `hits` with zero padding.
    """
    n_threads = sg * 32
    chunks_total = (m_tile * k_tile) // 8
    assert chunks_total % n_threads == 0
    chunks_per_thr = chunks_total // n_threads
    stock = rate == "mxfp4"
    mixed = rate == "mixed"
    # Trellis codebooks are FP16 (10-bit mantissa); keep half tiles for >0.99993 parity.
    # MXFP4 uses E8M0 block scales (full FP32 exponent range); keep bfloat tiles for bit-exact parity.
    elem_ty = "bfloat" if stock else "half"
    vec4_ty = "bfloat4" if stock else "half4"

    if mixed:
        names = ["slab", "blocks", "rates", "shifts", "ids"]
        start = (
            f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
        )
        bind = f"""
            uint e = ids[route];
            uint r = rates[e], width = 8u + 2u * r;
            uint stride = ({n}u * width + 255u) / 256u;
            auto lut = book + 4096u * r;
            auto delta = shifts + 8u * r;
            uint d0 = uint(delta[0]), d1 = uint(delta[1]), d2 = uint(delta[2]), d3 = uint(delta[3]);
            uint d4 = uint(delta[4]), d5 = uint(delta[5]), d6 = uint(delta[6]), d7 = uint(delta[7]);
            auto raw = slab + ulong(blocks[e]) * 4ul + {start};
            auto scale = reinterpret_cast<const device half*>(raw + ulong({rows}u) * stride);
        """
        row_ptr = "auto row_data = raw + ulong(row) * stride;"
        tail_mask = "if (!col) bits &= (1u << width) - 1u;" if n % 128 else ""
        decode_body = f"""
            uint bit = ({n // 8}u - 1u - (col >> 3)) * width;
            uint wj = bit >> 5u, off = bit & 31u;
            uint lo = row_data[wj], hi = wj + 1u < stride ? row_data[wj + 1u] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            {tail_mask}
        """
        vals = [f"lut[(bits >> d{i}) & 4095u]" for i in range(8)]
        fp4_stage = ""
    else:
        names = ["bank", "ids"]
        offset = _matrix_bytes(rate, n, rows) if down else 0
        exp_stride = 1 if offsets else _expert_bytes(n, rows, rate) // 4
        row_stride = _row_bytes(rate, n)
        scale_ty = "uchar" if stock else "half"
        bind = f"""
            auto raw = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {exp_stride}ul) + {offset}u;
            auto scale = reinterpret_cast<const device {scale_ty}*>(raw + {rows * row_stride}u);
        """
        row_ptr = f"auto row_data = raw + ulong(row) * {row_stride}u;"
        decode_body, indices = _unpack_code(rate, n)
        if stock:
            fp4_stage = """
                threadgroup float tg_fp4[16];
                if (tid < 16u) tg_fp4[tid] = float(book[tid]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            """
            decode_body += f"""
                uint e_sc = scale[ulong(row) * {n // 32}u + (col >> 5)];
                float factor = e_sc == 255u ? NAN : as_type<float>(e_sc ? (e_sc << 23) : 0x00400000u);
            """
            vals = [f"bfloat(tg_fp4[{idx}] * factor)" for idx in indices]
        else:
            fp4_stage = ""
            vals = [f"book[{idx}]" for idx in indices]

    if not down:
        if stock:
            epilogue = """
                float a = float(bfloat(cT[i]));
                float v = float(bfloat(16.0f * tanh(clamp(a * (1.0f / 16.0f), -10.0f, 10.0f))));
                dst[ulong(tok) * M + row] = bfloat(v > 0.0f ? v * v : 0.0f);
            """
        else:
            epilogue = """
                float a = float(bfloat(cT[i] * float(scale[row])));
                float v = float(bfloat(16.0f * tanh(clamp(a * (1.0f / 16.0f), -10.0f, 10.0f))));
                dst[ulong(tok) * M + row] = bfloat(v > 0.0f ? v * v : 0.0f);
            """
    else:
        if stock:
            epilogue = "dst[ulong(tok) * M + row] = bfloat(cT[i]);"
        else:
            epilogue = "dst[ulong(tok) * M + row] = bfloat(cT[i] * float(scale[row]));"

    valid_guard = "uint v_len = valid_lens[route]; if (t0 >= v_len) return;" if valid_only else ""
    extent_expr = "int(v_len)" if valid_only else "int(hits)"
    tok_lim = "v_len" if valid_only else "hits"
    extra_in = ["valid_lens"] if valid_only else []

    src = f"""
        constexpr uint N = {n}u, M = {rows}u, MT = {m_tile}u, NT = {n_tile}u, KT = {k_tile}u;
        constexpr uint C_PER_ROW = {k_tile // 8}u;
        uint tid = thread_position_in_threadgroup.x;
        uint base = threadgroup_position_in_grid.x * MT;
        uint route = threadgroup_position_in_grid.y;
        uint t0 = threadgroup_position_in_grid.z * NT;
        {valid_guard}
        uint hits = uint(x_shape[1]);
        {bind}
        {fp4_stage}
        threadgroup {elem_ty} tg_w[MT * KT];
        auto z = x + ulong(route) * hits * N;
        auto dst = out + ulong(route) * hits * M;

        constexpr auto desc = matmul2d_descriptor(
            {m_tile}, {n_tile}, {k_tile}, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<{sg}>> op;
        auto tW = metal::tensor<threadgroup {elem_ty}, metal::extents<int, {k_tile}, {m_tile}>, metal::tensor_inline>(
            tg_w, metal::extents<int, {k_tile}, {m_tile}>()
        );
        auto tX_full = metal::tensor<device {elem_ty}, metal::extents<int, {n}, metal::dynamic_extent>, metal::tensor_inline>(
            (device {elem_ty}*)z, metal::extents<int, {n}, metal::dynamic_extent>({extent_expr})
        );
        auto tX0 = tX_full.slice<{k_tile}, {n_tile}>(0, int(t0));
        auto cT = op.get_destination_cooperative_tensor<decltype(tW), decltype(tX0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0; k < N; k += KT) {{
            #pragma unroll
            for (uint ci = 0; ci < {chunks_per_thr}u; ++ci) {{
                uint g_ch = tid + ci * {n_threads}u;
                uint r_loc = g_ch / C_PER_ROW, c8 = g_ch - r_loc * C_PER_ROW;
                uint row = min(base + r_loc, M - 1u);
                uint col = k + c8 * 8u;
                {row_ptr}
                {decode_body}
                threadgroup {elem_ty}* wp = tg_w + r_loc * KT + c8 * 8u;
                *(threadgroup {vec4_ty}*)(wp) = {vec4_ty}({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]});
                *(threadgroup {vec4_ty}*)(wp + 4u) = {vec4_ty}({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]});
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tX = tX_full.slice<{k_tile}, {n_tile}>(int(k), int(t0));
            op.run(tW, tX, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                uint tok = t0 + uint(idx[0]), row = base + uint(idx[1]);
                if (tok < {tok_lim} && row < M) {{
                    {epilogue}
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_{rate}_d{int(down)}_o{int(offsets)}_r{rows}_n{n}_m{m_tile}_t{n_tile}_k{k_tile}_s{sg}_v{int(valid_only)}",
        input_names=["x", *names, "book", *extra_in],
        output_names=["out"],
        header=_MPP_HEADER,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def _select_moe_tiles(
    rate: str, down: bool, rows: int, n: int, hits: int
) -> tuple[int, int, int, int]:
    wide = os.environ.get("LAMQ_M5_MOE_WIDE_TILES", "1") != "0"
    if wide and hits > 128 and (rows % 32) == 0 and (n % 64) == 0:
        # Verified M6 asymmetric NAX tiles: sg=8 wins on BOTH W1 (0.398ms) and W2 (0.348ms vs 0.647ms sg=4).
        return 32, 256, 64, 8
    if wide and hits > 64 and (rows % 32) == 0 and (n % 64) == 0:
        # Verified M6 H=65..128 NAX tile: +15% W1 and +9% W2 vs (64, 128, 64, sg=8).
        return 32, 128, 64, 4
    m_tile, sg = 64, 4
    n_tile = 16 if hits <= 16 else (32 if hits <= 32 else 64)
    k_tile = 64 if (n % 64 == 0 and rate == "mixed" and hits <= 16) else 32
    return m_tile, n_tile, k_tile, sg


def mpp_moe_projection(
    z: mx.array,
    args: list[mx.array],
    table: mx.array,
    rate: str,
    down: bool,
    rows: int,
    n: int,
    offsets: bool,
    valid_lens: mx.array | None = None,
) -> mx.array:
    """Execute one MoE expert projection (`W1` or `W2`) via MPP `matmul2d`."""
    batch, hits, _ = z.shape
    m_tile, n_tile, k_tile, sg = _select_moe_tiles(rate, down, rows, n, hits)
    valid_only = valid_lens is not None
    kernel = _mpp_moe_kernel(
        rate, down, offsets, rows, n, m_tile, n_tile, k_tile, sg, valid_only=valid_only
    )
    inputs = [z, *args, table, valid_lens] if valid_only else [z, *args, table]
    return kernel(
        inputs=inputs,
        grid=(
            (rows + m_tile - 1) // m_tile * sg * 32,
            batch,
            (hits + n_tile - 1) // n_tile,
        ),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(batch, hits, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(maxsize=128)
def _mpp_moe_w2_packed_kernel(
    rate: str,
    offsets: bool,
    rows: int,
    n: int,
    m_tile: int,
    n_tile: int,
    k_tile: int,
    sg: int,
):
    """Direct-write MPP `W2` kernel streaming valid rows sequentially into pre-allocated `packed_all`."""
    n_threads = sg * 32
    chunks_total = (m_tile * k_tile) // 8
    assert chunks_total % n_threads == 0
    chunks_per_thr = chunks_total // n_threads
    stock = rate == "mxfp4"
    mixed = rate == "mixed"
    elem_ty = "bfloat" if stock else "half"
    vec4_ty = "bfloat4" if stock else "half4"

    if mixed:
        names = ["slab", "blocks", "rates", "shifts", "ids"]
        start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u"
        bind = f"""
            uint e = ids[route];
            uint r = rates[e], width = 8u + 2u * r;
            uint stride = ({n}u * width + 255u) / 256u;
            auto lut = book + 4096u * r;
            auto delta = shifts + 8u * r;
            uint d0 = uint(delta[0]), d1 = uint(delta[1]), d2 = uint(delta[2]), d3 = uint(delta[3]);
            uint d4 = uint(delta[4]), d5 = uint(delta[5]), d6 = uint(delta[6]), d7 = uint(delta[7]);
            auto raw = slab + ulong(blocks[e]) * 4ul + {start};
            auto scale = reinterpret_cast<const device half*>(raw + ulong({rows}u) * stride);
        """
        row_ptr = "auto row_data = raw + ulong(row) * stride;"
        tail_mask = "if (!col) bits &= (1u << width) - 1u;" if n % 128 else ""
        decode_body = f"""
            uint bit = ({n // 8}u - 1u - (col >> 3)) * width;
            uint wj = bit >> 5u, off = bit & 31u;
            uint lo = row_data[wj], hi = wj + 1u < stride ? row_data[wj + 1u] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            {tail_mask}
        """
        vals = [f"lut[(bits >> d{i}) & 4095u]" for i in range(8)]
        fp4_stage = ""
    else:
        names = ["bank", "ids"]
        offset = _matrix_bytes(rate, n, rows)
        exp_stride = 1 if offsets else _expert_bytes(n, rows, rate) // 4
        row_stride = _row_bytes(rate, n)
        scale_ty = "uchar" if stock else "half"
        bind = f"""
            auto raw = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {exp_stride}ul) + {offset}u;
            auto scale = reinterpret_cast<const device {scale_ty}*>(raw + {rows * row_stride}u);
        """
        row_ptr = f"auto row_data = raw + ulong(row) * {row_stride}u;"
        decode_body, indices = _unpack_code(rate, n)
        if stock:
            fp4_stage = """
                threadgroup float tg_fp4[16];
                if (tid < 16u) tg_fp4[tid] = float(book[tid]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            """
            decode_body += f"""
                uint e_sc = scale[ulong(row) * {n // 32}u + (col >> 5)];
                float factor = e_sc == 255u ? NAN : as_type<float>(e_sc ? (e_sc << 23) : 0x00400000u);
            """
            vals = [f"bfloat(tg_fp4[{idx}] * factor)" for idx in indices]
        else:
            fp4_stage = ""
            vals = [f"book[{idx}]" for idx in indices]

    if stock:
        epilogue = "dst_p[(p_base + ulong(tok)) * M + row] = bfloat(cT[i]);"
    else:
        epilogue = "dst_p[(p_base + ulong(tok)) * M + row] = bfloat(cT[i] * float(scale[row]));"

    src = f"""
        constexpr uint N = {n}u, M = {rows}u, MT = {m_tile}u, NT = {n_tile}u, KT = {k_tile}u;
        constexpr uint C_PER_ROW = {k_tile // 8}u;
        uint tid = thread_position_in_threadgroup.x;
        uint base = threadgroup_position_in_grid.x * MT;
        uint route = threadgroup_position_in_grid.y;
        uint t0 = threadgroup_position_in_grid.z * NT;
        if (threadgroup_position_in_grid.x == 0u && route == 0u && threadgroup_position_in_grid.z == 0u && tid == 0u)
            done[0] = 0u;
        uint v_len = valid_lens[route];
        if (t0 >= v_len) return;
        uint hits = uint(x_shape[1]);
        ulong p_base = ulong(out_offsets[route]);
        {bind}
        {fp4_stage}
        threadgroup {elem_ty} tg_w[MT * KT];
        auto z = x + ulong(route) * hits * N;
        device bfloat* dst_p = const_cast<device bfloat*>(packed_all);

        constexpr auto desc = matmul2d_descriptor(
            {m_tile}, {n_tile}, {k_tile}, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<{sg}>> op;
        auto tW = metal::tensor<threadgroup {elem_ty}, metal::extents<int, {k_tile}, {m_tile}>, metal::tensor_inline>(
            tg_w, metal::extents<int, {k_tile}, {m_tile}>()
        );
        auto tX_full = metal::tensor<device {elem_ty}, metal::extents<int, {n}, metal::dynamic_extent>, metal::tensor_inline>(
            (device {elem_ty}*)z, metal::extents<int, {n}, metal::dynamic_extent>(int(v_len))
        );
        auto tX0 = tX_full.slice<{k_tile}, {n_tile}>(0, int(t0));
        auto cT = op.get_destination_cooperative_tensor<decltype(tW), decltype(tX0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0; k < N; k += KT) {{
            #pragma unroll
            for (uint ci = 0; ci < {chunks_per_thr}u; ++ci) {{
                uint g_ch = tid + ci * {n_threads}u;
                uint r_loc = g_ch / C_PER_ROW, c8 = g_ch - r_loc * C_PER_ROW;
                uint row = min(base + r_loc, M - 1u);
                uint col = k + c8 * 8u;
                {row_ptr}
                {decode_body}
                threadgroup {elem_ty}* wp = tg_w + r_loc * KT + c8 * 8u;
                *(threadgroup {vec4_ty}*)(wp) = {vec4_ty}({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]});
                *(threadgroup {vec4_ty}*)(wp + 4u) = {vec4_ty}({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]});
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tX = tX_full.slice<{k_tile}, {n_tile}>(int(k), int(t0));
            op.run(tW, tX, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                uint tok = t0 + uint(idx[0]), row = base + uint(idx[1]);
                if (tok < v_len && row < M) {{
                    {epilogue}
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_w2p_{rate}_o{int(offsets)}_r{rows}_n{n}_m{m_tile}_t{n_tile}_k{k_tile}_s{sg}",
        input_names=["x", *names, "book", "packed_all", "out_offsets", "valid_lens"],
        output_names=["done"],
        header=_MPP_HEADER,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def mpp_moe_w2_packed(
    z: mx.array,
    args: list[mx.array],
    table: mx.array,
    rate: str,
    rows: int,
    n: int,
    offsets: bool,
    packed_all: mx.array,
    out_offsets: mx.array,
    valid_lens: mx.array,
) -> mx.array:
    """Execute MoE `W2` via MPP `matmul2d` writing valid rows directly into `packed_all`."""
    batch, hits, _ = z.shape
    m_tile, n_tile, k_tile, sg = _select_moe_tiles(rate, True, rows, n, hits)
    kernel = _mpp_moe_w2_packed_kernel(rate, offsets, rows, n, m_tile, n_tile, k_tile, sg)
    return kernel(
        inputs=[z, *args, table, packed_all, out_offsets, valid_lens],
        grid=(
            (rows + m_tile - 1) // m_tile * sg * 32,
            batch,
            (hits + n_tile - 1) // n_tile,
        ),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]


@lru_cache(None)
def _copy_f16_to_packed_bf16_kernel():
    """Fuse FP16->BF16 cast directly into pre-allocated `packed_all` at `out_offset`."""
    return mx.fast.metal_kernel(
        name="nano_mpp_copy_f16_to_packed_bf16",
        input_names=["src", "packed_all", "off_arr"],
        output_names=["done"],
        source="""
        uint gid = thread_position_in_grid.x;
        uint n4 = uint(src_shape[0]) * (uint(src_shape[1]) >> 2u);
        if (gid < n4) {
            ulong base4 = (ulong(off_arr[0]) * uint(src_shape[1])) >> 2u;
            half4 v = reinterpret_cast<const device half4*>(src)[gid];
            reinterpret_cast<device bfloat4*>(const_cast<device bfloat*>(packed_all))[base4 + gid] = bfloat4(v);
        }
        if (gid == 0u) done[0] = off_arr[0];
        """,
    )


def copy_f16_to_packed_bf16(
    src_f16: mx.array, packed_all: mx.array, out_offset: int
) -> mx.array:
    """Cast `(H, D)` FP16 directly into `packed_all[out_offset : out_offset + H]` as BF16."""
    n4 = int(src_f16.size) // 4
    grid_x = max(256, ((n4 + 255) // 256) * 256)
    return _copy_f16_to_packed_bf16_kernel()(
        inputs=[mx.contiguous(src_f16), packed_all, mx.array([out_offset], mx.uint32)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]


@lru_cache(maxsize=8)
def _mpp_trellis_unpack_f16_kernel(down: bool, rows: int, n: int, rows_per_tg: int):
    """SRAM `tg_lut[4096]` pre-scaled trellis unpack for hot MoE experts -> `(rows, n)` FP16."""
    start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
    tail_mask = "if (!c8) bits &= (1u << width) - 1u;" if n % 128 else ""
    c_row = n // 8
    src = f"""
        constexpr uint ROWS = {rows}u, N = {n}u, C_ROW = {c_row}u, RPT = {rows_per_tg}u, NT = 256u;
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threadgroup_position_in_grid.x;
        uint b = threadgroup_position_in_grid.y;
        uint r_start = tg * RPT;
        if (r_start >= ROWS) return;
        uint r_end = min(r_start + RPT, ROWS);

        uint e = ids[b];
        uint r = rates[e], width = 8u + 2u * r;
        uint stride = ({n}u * width + 255u) / 256u;
        auto raw = slab + ulong(blocks[e]) * 4ul + {start};
        auto scale = reinterpret_cast<const device half*>(raw + ulong(ROWS) * stride);
        auto delta = shifts + 8u * r;
        uint d0 = uint(delta[0]), d1 = uint(delta[1]), d2 = uint(delta[2]), d3 = uint(delta[3]);
        uint d4 = uint(delta[4]), d5 = uint(delta[5]), d6 = uint(delta[6]), d7 = uint(delta[7]);

        threadgroup half tg_lut[4096];
        const device half4* lut_src = reinterpret_cast<const device half4*>(book + 4096u * r);
        threadgroup half4* lut_dst = reinterpret_cast<threadgroup half4*>(tg_lut);
        for (uint i = tid; i < 1024u; i += NT) lut_dst[i] = lut_src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tot_work = (r_end - r_start) * C_ROW;
        for (uint idx = tid; idx < tot_work; idx += NT) {{
            uint rl = idx / C_ROW;
            uint c8 = idx - rl * C_ROW;
            uint row = r_start + rl;
            auto row_data = raw + ulong(row) * stride;
            uint bit = (C_ROW - 1u - c8) * width;
            uint wj = bit >> 5u, off = bit & 31u;
            uint lo = row_data[wj], hi = wj + 1u < stride ? row_data[wj + 1u] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            {tail_mask}
            half sc = scale[row];
            device half4* dst = reinterpret_cast<device half4*>(w_out + (ulong(b) * ROWS + row) * N + c8 * 8u);
            dst[0] = half4(tg_lut[(bits>>d0)&4095u], tg_lut[(bits>>d1)&4095u], tg_lut[(bits>>d2)&4095u], tg_lut[(bits>>d3)&4095u]) * sc;
            dst[1] = half4(tg_lut[(bits>>d4)&4095u], tg_lut[(bits>>d5)&4095u], tg_lut[(bits>>d6)&4095u], tg_lut[(bits>>d7)&4095u]) * sc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_tgl_u_f16_d{int(down)}_r{rows}_n{n}_rpt{rows_per_tg}",
        input_names=["slab", "blocks", "rates", "shifts", "ids", "book"],
        output_names=["w_out"],
        compile_options={"math_mode": "fast"},
        source=src,
    )


@lru_cache(None)
def _relu2_quant_hadamard4096_f16_2d_kernel():
    """Fused clamped ReLU^2 + E4M3 quantization + 1-barrier 0-bank-conflict 4096 FWHT on `(H, 4096)` FP16."""
    return mx.fast.metal_kernel(
        name="nano_mpp_r2_qhad4096_f16_2d",
        input_names=["prod", "signs"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        ulong base = ulong(row) * 4096ul;
        threadgroup float4 tg[32 * 33];
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {
            uint gtid = blk * 256u + tid;
            uint idx4 = gtid * 4u;
            float4 raw_a = float4(bfloat4(float4(*(const device half4*)(prod + base + idx4))));
            float4 rv = float4(bfloat4(16.0f * tanh(clamp(raw_a * (1.0f / 16.0f), -10.0f, 10.0f))));
            float4 fv = float4(bfloat4(max(rv, float4(0.0f)) * max(rv, float4(0.0f))));
            float4 sg4 = *(const device float4*)(signs + idx4);
            float m4 = max(max(fv.x, fv.y), max(fv.z, fv.w));
            m4 = max(m4, simd_shuffle_xor(m4, 1u));
            m4 = max(m4, simd_shuffle_xor(m4, 2u));
            m4 = max(m4, simd_shuffle_xor(m4, 4u));
            float peak = m4 * (1.0f / 448.0f);
            float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
            float min_step = (s == 0.0f) ? 1.0f : (s * (1.0f / 512.0f));
            float4 st4 = max(
                float4(
                    as_type<float>(as_type<uint>(fv.x) & 0x7f800000u),
                    as_type<float>(as_type<uint>(fv.y) & 0x7f800000u),
                    as_type<float>(as_type<uint>(fv.z) & 0x7f800000u),
                    as_type<float>(as_type<uint>(fv.w) & 0x7f800000u)
                ) * 0.125f,
                float4(min_step)
            );
            float4 inv4 = float4(
                as_type<float>(0x7f000000u - as_type<uint>(st4.x)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.y)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.z)),
                as_type<float>(0x7f000000u - as_type<uint>(st4.w))
            );
            float4 qv = (rint(fv * inv4) * st4) * sg4;
            float a0 = qv.x + qv.y, a1 = qv.x - qv.y;
            float a2 = qv.z + qv.w, a3 = qv.z - qv.w;
            qv = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            tg[(gtid >> 5u) * 33u + (gtid & 31u)] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr float inv_sq = 0.015625f;
        #pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            uint c32 = p * 8u + sg;
            float4 qv = tg[lane * 33u + c32];
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float4 o = simd_shuffle_xor(qv, ushort(st));
                qv = o + ((lane & st) ? -qv : qv);
            }
            *(device half4*)(out + base + (lane * 32u + c32) * 4u) = half4(clamp(qv * inv_sq, -65504.0f, 65504.0f));
        }
        """,
    )


def mpp_moe_unpack_w1_f16(
    slab: mx.array,
    blocks: mx.array,
    rates: mx.array,
    shifts: mx.array,
    e_ids: mx.array,
    book16: mx.array,
) -> mx.array:
    """Unpack one or more mixed-rate MoE experts' pre-scaled `W1` into FP16 via 8 KiB SRAM `tg_lut`."""
    b = int(e_ids.size)
    ku1 = _mpp_trellis_unpack_f16_kernel(False, 4096, 768, 128)
    out_shape = (4096, 768) if b == 1 else (b, 4096, 768)
    return ku1(
        inputs=[slab, blocks, rates, shifts, e_ids, book16],
        grid=((4096 // 128) * 256, b, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float16],
    )[0]


def mpp_moe_unpack_w2_f16(
    slab: mx.array,
    blocks: mx.array,
    rates: mx.array,
    shifts: mx.array,
    e_ids: mx.array,
    book16: mx.array,
) -> mx.array:
    """Unpack one or more mixed-rate MoE experts' pre-scaled `W2` into FP16 via 8 KiB SRAM `tg_lut`."""
    b = int(e_ids.size)
    ku2 = _mpp_trellis_unpack_f16_kernel(True, 768, 4096, 32)
    out_shape = (768, 4096) if b == 1 else (b, 768, 4096)
    return ku2(
        inputs=[slab, blocks, rates, shifts, e_ids, book16],
        grid=((768 // 32) * 256, b, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float16],
    )[0]


def mpp_moe_unpack_hot_f16(
    slab: mx.array,
    blocks: mx.array,
    rates: mx.array,
    shifts: mx.array,
    e_id: mx.array,
    book16: mx.array,
) -> tuple[mx.array, mx.array]:
    """Unpack one mixed-rate MoE expert's pre-scaled `(W1, W2)` into FP16 via 8 KiB SRAM `tg_lut`."""
    return (
        mpp_moe_unpack_w1_f16(slab, blocks, rates, shifts, e_id, book16),
        mpp_moe_unpack_w2_f16(slab, blocks, rates, shifts, e_id, book16),
    )


def mpp_relu2_quant_hadamard4096_f16_2d(prod: mx.array, signs: mx.array) -> mx.array:
    """Apply fused clamped ReLU^2 + E4M3 quantization + 4096 FWHT on `(H, 4096)` FP16."""
    h = int(prod.shape[0])
    return _relu2_quant_hadamard4096_f16_2d_kernel()(
        inputs=[prod, signs],
        grid=(h * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(h, 4096)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# Direct Metal 4 NAX Fused LM6 Prefill GEMM (Zero BF16 DRAM Materialisation)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _mpp_fused_lm6_kernel(
    rows: int,
    cols: int,
    m_tile: int,
    n_tile: int,
    k_tile: int,
    sg: int,
):
    """Single-launch NAX `mpp::tensor_ops::matmul2d` multi-seed `FusedLM6` prefill kernel.

    Decompresses 6-bit LUT weights directly into threadgroup `bfloat` SRAM (`tg_lut[64]` +
    `tg_w[m_tile * k_tile]`) and multiplies against rotated `device bfloat` inputs across all
    fused splits in one Metal dispatch with zero intermediate BF16 weight buffers.
    """
    n_threads = sg * 32
    g16_per_row = k_tile // 16
    tot_g16 = m_tile * g16_per_row
    assert tot_g16 % n_threads == 0
    iters_thr = tot_g16 // n_threads
    src = f"""
        constexpr uint M = {rows}u, K = {cols}u, MT = {m_tile}u, NT = {n_tile}u, KT = {k_tile}u;
        constexpr uint G16_ROW = {g16_per_row}u, STRIDE_B = (K * 6u) >> 3u;
        uint tid = thread_position_in_threadgroup.x;
        uint m_blk = threadgroup_position_in_grid.x;
        uint t_blk = threadgroup_position_in_grid.y;
        uint m0 = m_blk * MT;
        uint t0 = t_blk * NT;
        uint T_len = uint(z_shape[1]);
        if (m0 >= M || t0 >= T_len) return;

        threadgroup bfloat tg_lut[64];
        if (tid < 64u) tg_lut[tid] = bfloat(book[tid]);
        threadgroup bfloat tg_w[MT * KT];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint p_idx = uint(tg_part_32[m0 >> 5u]);
        auto z_ptr = z + ulong(p_idx) * T_len * K;

        constexpr auto desc = matmul2d_descriptor(
            {m_tile}, {n_tile}, {k_tile}, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<{sg}>> op;
        auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, {k_tile}, {m_tile}>, metal::tensor_inline>(
            tg_w, metal::extents<int, {k_tile}, {m_tile}>()
        );
        auto tX_full = metal::tensor<device bfloat, metal::extents<int, {cols}, metal::dynamic_extent>, metal::tensor_inline>(
            (device bfloat*)z_ptr, metal::extents<int, {cols}, metal::dynamic_extent>(int(T_len))
        );
        auto tX0 = tX_full.slice<{k_tile}, {n_tile}>(0, int(t0));
        auto cT = op.get_destination_cooperative_tensor<decltype(tW), decltype(tX0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k = 0; k < K; k += KT) {{
            #pragma unroll
            for (uint ci = 0; ci < {iters_thr}u; ++ci) {{
                uint gid = tid + ci * {n_threads}u;
                uint r_loc = gid / G16_ROW, g_loc = gid - r_loc * G16_ROW;
                uint row = min(m0 + r_loc, M - 1u);
                uint col16 = (k >> 4u) + g_loc;
                auto w = reinterpret_cast<const device uint*>(codes + ulong(row) * STRIDE_B + col16 * 12u);
                uint a = w[0], b = w[1], c = w[2];
                auto dst4 = reinterpret_cast<threadgroup bfloat4*>(tg_w + r_loc * KT + g_loc * 16u);
                dst4[0] = bfloat4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                dst4[1] = bfloat4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                dst4[2] = bfloat4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                dst4[3] = bfloat4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tX = tX_full.slice<{k_tile}, {n_tile}>(int(k), int(t0));
            op.run(tW, tX, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                uint tok = t0 + uint(idx[0]), row = m0 + uint(idx[1]);
                if (tok < T_len && row < M)
                    out[ulong(tok) * M + row] = bfloat(cT[i] * float(scales[row]));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_lm6_r{rows}_c{cols}_m{m_tile}_n{n_tile}_k{k_tile}_s{sg}",
        input_names=["z", "codes", "scales", "book", "tg_part_32"],
        output_names=["out"],
        header=_MPP_HEADER,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def mpp_fused_lm6_prefill(
    z_all: mx.array,
    codes: mx.array,
    scales: mx.array,
    book16: mx.array,
    tg_part_32: mx.array,
    rows: int,
    cols: int,
    splits: tuple[int, ...],
) -> mx.array:
    """Run direct Metal 4 NAX prefill GEMM over a single or multi-seed `FusedLM6`."""
    t_len = int(z_all.shape[1])
    aligned64 = (rows % 64) == 0 and all((m % 64) == 0 for m in splits)
    m_tile = 64 if aligned64 else 32
    k_tile = 64 if (cols % 64) == 0 else 32
    if rows >= 12288 and t_len >= 128 and aligned64 and k_tile == 64:
        # Verified M6 silicon win (1.21x @ T=1024) strictly for huge projections (`qkv_gate` ONLY).
        sg = 8
        n_tile = 128
    elif m_tile == 32 and k_tile == 32:
        sg = 2
        n_tile = 16 if t_len <= 16 else (32 if t_len <= 32 else 64)
    else:
        sg = 4
        n_tile = 16 if t_len <= 16 else (32 if t_len <= 32 else 64)
    n_thr = sg * 32
    kern = _mpp_fused_lm6_kernel(rows, cols, m_tile, n_tile, k_tile, sg)
    return kern(
        inputs=[mx.contiguous(z_all), codes, scales, book16, tg_part_32],
        grid=(((rows + m_tile - 1) // m_tile) * n_thr, (t_len + n_tile - 1) // n_tile, 1),
        threadgroup=(n_thr, 1, 1),
        output_shapes=[(t_len, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mpp_expert_tile(
    x: mx.array,
    bank,
    refs: mx.array,
    rate: str,
    table: mx.array | None,
    inter: int,
    quantize: bool,
    offsets: bool,
    *,
    mixed_shifts_fn,
    inputs_fn,
    signs_fn,
    paley_fn,
    pre_rotated: bool = False,
) -> mx.array:
    """Run 2-matrix MoE expert tile (`W1` + `W2`) via Apple M5/M6 MPP `matmul2d`.

    `x` has shape `[batch, hits, dim]` (BF16, or FP16/BF16 if `pre_rotated=True`).
    Supports ragged `hits >= 1` without padding.
    """
    dim = x.shape[-1]
    mixed = rate == "mixed"
    stock = rate == "mxfp4"
    args = [*bank, mixed_shifts_fn(), refs] if mixed else [bank, refs]
    book = mx.array(_FP4, mx.float16) if stock else table.astype(mx.float16)

    for down, rows in enumerate((inter, dim)):
        n = x.shape[-1]
        if down == 0 and pre_rotated:
            z = x
        elif stock:
            z = fp8_round_bf16(x) if quantize else x
        elif quantize and n == 768:
            z = quant_rotate768_f16(x, signs_fn(768, 0), paley_fn(768))
        elif quantize and n == 4096:
            z = quant_hadamard4096_f16(x, signs_fn(4096, 0))
        else:
            z = inputs_fn(x, rate, quantize, short=False).astype(mx.float16)
        x = mpp_moe_projection(z, args, book, rate, bool(down), rows, n, offsets)
    return x


def mpp_expert_tile_packed(
    x: mx.array,
    bank,
    refs: mx.array,
    rate: str,
    table: mx.array | None,
    inter: int,
    quantize: bool,
    offsets: bool,
    packed_all: mx.array,
    out_offsets: mx.array,
    valid_lens: mx.array,
    *,
    mixed_shifts_fn,
    inputs_fn,
    signs_fn,
    paley_fn,
    pre_rotated: bool = False,
) -> mx.array:
    """Run 2-matrix MoE expert tile (`W1` + direct-write `W2`) straight into `packed_all`."""
    dim = x.shape[-1]
    mixed = rate == "mixed"
    stock = rate == "mxfp4"
    args = [*bank, mixed_shifts_fn(), refs] if mixed else [bank, refs]
    book = mx.array(_FP4, mx.float16) if stock else table.astype(mx.float16)

    if pre_rotated:
        z1 = x
    elif stock:
        z1 = fp8_round_bf16(x) if quantize else x
    elif quantize and dim == 768:
        z1 = quant_rotate768_f16(x, signs_fn(768, 0), paley_fn(768))
    else:
        z1 = inputs_fn(x, rate, quantize, short=False).astype(mx.float16)
    y1 = mpp_moe_projection(
        z1, args, book, rate, False, inter, dim, offsets, valid_lens=valid_lens
    )

    if stock:
        z2 = fp8_round_bf16(y1) if quantize else y1
    elif quantize and inter == 4096:
        z2 = quant_hadamard4096_f16_valid(y1, signs_fn(4096, 0), valid_lens)
    else:
        z2 = inputs_fn(y1, rate, quantize, short=False).astype(mx.float16)
    return mpp_moe_w2_packed(
        z2, args, book, rate, dim, inter, offsets, packed_all, out_offsets, valid_lens
    )


# ---------------------------------------------------------------------------
# Exact hits==512 (b_sz >= 2) SRAM tg_lut[4096] Unpack-Once + Fused ReLU2-QHad4096
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _mpp_unpack_sram_kernel(rate: str, down: bool, offsets: bool, rows: int, n: int, rows_per_tg: int):
    """Unpack trellis expert weights once to FP16 using 8 KiB `threadgroup half tg_lut[4096]` SRAM."""
    mixed = rate == "mixed"
    if mixed:
        names = ["slab", "blocks", "rates", "shifts", "ids"]
        start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
        bind = f"""
            uint e = ids[route];
            uint r = rates[e], width = 8u + 2u * r;
            uint stride = ({n}u * width + 255u) / 256u;
            auto raw = slab + ulong(blocks[e]) * 4ul + {start};
            auto scale = reinterpret_cast<const device half*>(raw + ulong(ROWS) * stride);
            auto delta = shifts + 8u * r;
            uint d0 = uint(delta[0]), d1 = uint(delta[1]), d2 = uint(delta[2]), d3 = uint(delta[3]);
            uint d4 = uint(delta[4]), d5 = uint(delta[5]), d6 = uint(delta[6]), d7 = uint(delta[7]);
            auto g_lut = book + 4096u * r;
        """
        row_ptr = "auto row_data = raw + ulong(row) * stride;"
        tail_mask = "if (!c8) bits &= (1u << width) - 1u;" if n % 128 else ""
        decode_body = f"""
            uint bit = (C_ROW - 1u - c8) * width;
            uint wj = bit >> 5u, off = bit & 31u;
            uint lo = row_data[wj], hi = wj + 1u < stride ? row_data[wj + 1u] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
            {tail_mask}
        """
        vals = [f"tg_lut[(bits >> d{i}) & 4095u]" for i in range(8)]
    else:
        names = ["bank", "ids"]
        offset = _matrix_bytes(rate, n, rows) if down else 0
        exp_stride = 1 if offsets else _expert_bytes(n, rows, rate) // 4
        row_stride = _row_bytes(rate, n)
        bind = f"""
            auto raw = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {exp_stride}ul) + {offset}u;
            auto scale = reinterpret_cast<const device half*>(raw + {rows * row_stride}u);
            auto g_lut = book;
        """
        row_ptr = f"auto row_data = raw + ulong(row) * {row_stride}u;"
        decode_body, indices = _unpack_code(rate, n)
        decode_body = "uint col = c8 * 8u;\n" + decode_body
        vals = [f"tg_lut[{idx}]" for idx in indices]

    src = f"""
        constexpr uint ROWS = {rows}u, N = {n}u, RPG = {rows_per_tg}u, NT = 128u;
        uint tid = thread_position_in_threadgroup.x;
        uint r_blk = threadgroup_position_in_grid.x;
        uint route = threadgroup_position_in_grid.y;
        {bind}

        threadgroup half tg_lut[4096];
        for (uint i = tid; i < 4096u; i += NT) tg_lut[i] = g_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r0 = r_blk * RPG;
        for (uint rl = tid; rl < RPG; rl += NT) {{
            uint row = r0 + rl;
            if (row < ROWS) sc_out[ulong(route) * ROWS + row] = scale[row];
        }}
        constexpr uint C_ROW = N / 8u;
        constexpr uint TOT_C = RPG * C_ROW;
        for (uint ci = tid; ci < TOT_C; ci += NT) {{
            uint rl = ci / C_ROW;
            uint c8 = ci - rl * C_ROW;
            uint row = r0 + rl;
            if (row >= ROWS) continue;
            {row_ptr}
            {decode_body}
            device half4* dst = reinterpret_cast<device half4*>(w_out + (ulong(route) * ROWS + row) * N + c8 * 8u);
            dst[0] = half4({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]});
            dst[1] = half4({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]});
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_sram_unpack_{rate}_d{int(down)}_o{int(offsets)}_r{rows}_n{n}_rg{rows_per_tg}",
        input_names=[*names, "book"],
        output_names=["w_out", "sc_out"],
        compile_options={"math_mode": "fast"},
        source=src,
    )


@lru_cache(None)
def _clamped_relu2_qhad4096_f16_kernel():
    """Fused W1 row-scale + clamped squared-ReLU + 32-elem E4M3 quant + signs + 4096 FWHT -> FP16."""
    return mx.fast.metal_kernel(
        name="nano_mpp_relu2_qhad4096_f16",
        input_names=["prod", "sc", "signs"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint route = row / uint(prod_shape[1]);
        ulong base = ulong(row) * 4096ul;
        const device half* r_sc = sc + ulong(route) * 4096ul;
        threadgroup float tg[4096];
        #pragma unroll
        for (uint blk = 0; blk < 16u; ++blk) {
            uint idx = blk * 256u + tid;
            float raw_a = float(bfloat(float(prod[base + idx]) * float(r_sc[idx])));
            float rv = float(bfloat(16.0f * tanh(clamp(raw_a * (1.0f / 16.0f), -10.0f, 10.0f))));
            float a = float(bfloat(rv > 0.0f ? rv * rv : 0.0f));
            float peak = simd_max(abs(a)) * (1.0f / 448.0f);
            float s = as_type<float>((as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u);
            float step = max(
                as_type<float>(as_type<uint>(abs(a)) & 0x7f800000u) * 0.125f,
                s == 0.0f ? 1.0f : s * (1.0f / 512.0f)
            );
            float v = (rint(a / step) * step) * signs[idx];
            #pragma unroll
            for (uint st = 1u; st < 32u; st *= 2u) {
                float o = simd_shuffle_xor(v, ushort(st));
                v = o + ((tid & st) ? -v : v);
            }
            tg[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u, sg = tid >> 5u;
        #pragma unroll
        for (uint g = 0; g < 2u; ++g) {
            uint off = (g * 8u + sg) * 256u + lane;
            float v[8];
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) v[k] = tg[off + k * 32u];
            #pragma unroll
            for (uint st = 1u; st < 8u; st *= 2u) {
                #pragma unroll
                for (uint k = 0; k < 8u; ++k) {
                    if (!(k & st)) {
                        float a = v[k], b = v[k | st];
                        v[k] = a + b;
                        v[k | st] = a - b;
                    }
                }
            }
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) tg[off + k * 32u] = v[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v[16];
        #pragma unroll
        for (uint k = 0; k < 16u; ++k) v[k] = tg[tid + k * 256u];
        #pragma unroll
        for (uint st = 1u; st < 16u; st *= 2u) {
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                if (!(k & st)) {
                    float a = v[k], b = v[k | st];
                    v[k] = a + b;
                    v[k | st] = a - b;
                }
            }
        }
        constexpr float inv_sq = 0.015625f;
        #pragma unroll
        for (uint k = 0; k < 16u; ++k)
            out[base + tid + k * 256u] = half(clamp(v[k] * inv_sq, -65504.0f, 65504.0f));
        """,
    )


def mpp_expert_tile_sram512(
    z1: mx.array,
    bank,
    refs: mx.array,
    rate: str,
    table: mx.array,
    inter: int,
    offsets: bool,
    *,
    mixed_shifts_fn,
    signs_fn,
) -> mx.array:
    """SRAM `tg_lut[4096]` unpack-once + `mx.matmul` + fused `relu2_qhad4096` for exact `hits==512, b_sz>=2`."""
    b_sz, hits, dim = z1.shape
    mixed = rate == "mixed"
    book = table.astype(mx.float16)
    args1 = [*bank, mixed_shifts_fn(), refs] if mixed else [bank, refs]
    ku1 = _mpp_unpack_sram_kernel(rate, False, offsets, inter, dim, 64)
    w1, sc1 = ku1(
        inputs=[*args1, book],
        grid=(((inter + 63) // 64) * 128, b_sz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, inter, dim), (b_sz, inter)],
        output_dtypes=[mx.float16, mx.float16],
    )
    p1 = mx.matmul(z1, w1.swapaxes(-1, -2))
    z2 = _clamped_relu2_qhad4096_f16_kernel()(
        inputs=[p1, sc1, signs_fn(inter, 0)],
        grid=(b_sz * hits * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_sz, hits, inter)],
        output_dtypes=[mx.float16],
    )[0]
    # Sequence W2 unpack strictly after W1 matmul/activation finishes so W1 and W2 never coexist in RAM.
    book_dep = mx.depends(book, z2)
    ku2 = _mpp_unpack_sram_kernel(rate, True, offsets, dim, inter, 16)
    w2, sc2 = ku2(
        inputs=[*args1, book_dep],
        grid=(((dim + 15) // 16) * 128, b_sz, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b_sz, dim, inter), (b_sz, dim)],
        output_dtypes=[mx.float16, mx.float16],
    )
    p2 = mx.matmul(z2, w2.swapaxes(-1, -2))
    return (p2.astype(mx.float32) * sc2[:, None, :].astype(mx.float32)).astype(mx.bfloat16)


@lru_cache(None)
def _weighted_sum_rmsnorm_perm_kernel():
    """O(N) inverse-permutation gather + FP32 weighted sum + bit-exact BF16 RMSNorm (dim=768, top<=16)."""
    return mx.fast.metal_kernel(
        name="nano_mpp_wsum_rmsnorm_perm768",
        input_names=["packed", "inv_perm", "weights", "norm_w"],
        output_names=["out"],
        compile_options={"math_mode": "safe"},
        source="""
        constexpr uint DIM = 768u;
        uint tok = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint lane = tid & 31u, sg = tid >> 5u;

        threadgroup uint tg_idx[16];
        threadgroup float tg_w[16];
        threadgroup float tg_sq[8];
        if (tid < uint(TOP)) {
            ulong off = ulong(tok) * uint(TOP) + tid;
            tg_idx[tid] = uint(inv_perm[off]);
            tg_w[tid] = weights[off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < uint(TOP); ++k) {
            ulong r = ulong(tg_idx[k]) * DIM;
            float w = tg_w[k];
            s0 += float(packed[r + tid]) * w;
            s1 += float(packed[r + tid + 256u]) * w;
            s2 += float(packed[r + tid + 512u]) * w;
        }
        if (DO_NORM) {
            float a0 = float(bfloat(s0));
            float a1 = float(bfloat(s1));
            float a2 = float(bfloat(s2));
            float sq = simd_sum(a0 * a0 + a1 * a1 + a2 * a2);
            if (lane == 0u) tg_sq[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
            float inv = rsqrt(tot * (1.0f / 768.0f) + 1e-5f);
            ulong o = ulong(tok) * DIM;
            out[o + tid]        = bfloat(a0 * inv * float(norm_w[tid]));
            out[o + tid + 256u] = bfloat(a1 * inv * float(norm_w[tid + 256u]));
            out[o + tid + 512u] = bfloat(a2 * inv * float(norm_w[tid + 512u]));
        } else {
            ulong o = ulong(tok) * DIM;
            out[o + tid]        = bfloat(s0);
            out[o + tid + 256u] = bfloat(s1);
            out[o + tid + 512u] = bfloat(s2);
        }
        """,
    )


def weighted_sum_rmsnorm_perm(
    packed: mx.array,
    inv_perm: mx.array,
    weights: mx.array,
    norm_w: mx.array | None = None,
) -> mx.array:
    """Gather routed outputs via `inv_perm` (`[n_tokens, top]`), sum in FP32, and optionally RMSNorm."""
    n_tokens, top = int(inv_perm.shape[0]), int(inv_perm.shape[1])
    do_norm = norm_w is not None
    nw = norm_w.astype(mx.float32) if do_norm else mx.ones((768,), mx.float32)
    return _weighted_sum_rmsnorm_perm_kernel()(
        inputs=[packed, inv_perm, weights.astype(mx.float32).reshape(n_tokens, top), nw],
        template=[("TOP", top), ("DO_NORM", do_norm)],
        grid=(n_tokens * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tokens, 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ---------------------------------------------------------------------------
# MPP matmul2d Fused Long-Context DSA Indexer + Block Maxima
# ---------------------------------------------------------------------------


@lru_cache(None)
def _mpp_index_kernel():
    """Fused MPP `matmul2d` indexer scoring with optional per-block maxima output.

    One threadgroup decodes `BK=32` keys once into threadgroup `bfloat` SRAM and scores
    all `t` query tokens and `H` heads, emitting causal-masked FP32 scores and optional
    per-block maxima (`BW in {4, 8, 16, 32}`) in a single pass.
    """
    return mx.fast.metal_kernel(
        name="nano_mpp_index_scores",
        input_names=["q", "k", "k_scale", "weights", "cursor"],
        output_names=["scores", "maxima"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint BK = 32u, HT = 64u, NT = 128u;
        constexpr uint BW_SAFE = BW > 0 ? uint(BW) : 1u;
        uint tid = thread_position_in_threadgroup.x;
        uint blk_id = threadgroup_position_in_grid.x;
        uint batch = threadgroup_position_in_grid.y;
        uint t_len = uint(q_shape[1]);
        uint pos0 = cursor[0];
        uint n_keys = pos0 + t_len;
        uint k_base = blk_id * BK;
        if (k_base >= n_keys) return;

        threadgroup bfloat tg_k[BK * D];
        threadgroup float tg_ks[BK];
        threadgroup float tg_red[BK * HT];

        if (tid < BK) {
            uint j = k_base + tid;
            if (j < n_keys) {
                ulong key = ulong(batch) * uint(k_shape[1]) + j;
                tg_ks[tid] = FP8
                    ? (E8M0 ? as_type<float>((uint(k_scale[key]) + 8u) << 23) : (256.0f * float(k_scale[key])))
                    : 1.0f;
            } else {
                tg_ks[tid] = 0.0f;
            }
        }
        if (FP8) {
            for (uint idx = tid; idx < (BK * uint(D)) / 16u; idx += NT) {
                uint elem = idx * 16u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    uint4 raw = *(const device uint4*)(k + key * uint(D) + d0);
                    uint w[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        uint p = w[u];
                        ushort b0 = ushort(p & 255u), b1 = ushort((p >> 8u) & 255u);
                        ushort b2 = ushort((p >> 16u) & 255u), b3 = ushort((p >> 24u) & 255u);
                        *(threadgroup bfloat4*)(tg_k + elem + u * 4u) = bfloat4(
                            bfloat(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))),
                            bfloat(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))),
                            bfloat(as_type<half>(ushort(((b2 & 127u) << 7) | ((b2 & 128u) << 8)))),
                            bfloat(as_type<half>(ushort(((b3 & 127u) << 7) | ((b3 & 128u) << 8))))
                        );
                    }
                } else {
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u)
                        *(threadgroup bfloat4*)(tg_k + elem + u * 4u) = bfloat4(0);
                }
            }
        } else {
            for (uint idx = tid; idx < (BK * uint(D)) / 4u; idx += NT) {
                uint elem = idx * 4u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(
                        bfloat(k[key * uint(D) + d0 + 0u]),
                        bfloat(k[key * uint(D) + d0 + 1u]),
                        bfloat(k[key * uint(D) + d0 + 2u]),
                        bfloat(k[key * uint(D) + d0 + 3u])
                    );
                } else {
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            32, 64, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tK_full = metal::tensor<threadgroup bfloat, metal::extents<int, D, 32>, metal::tensor_inline>(
            tg_k, metal::extents<int, D, 32>()
        );
        auto tQ_all = metal::tensor<device bfloat, metal::extents<int, D, metal::dynamic_extent>, metal::tensor_inline>(
            (device bfloat*)(q + ulong(batch) * t_len * uint(H) * uint(D)),
            metal::extents<int, D, metal::dynamic_extent>(int(t_len * uint(H)))
        );

        constexpr uint T_PACK = (uint(H) <= HT) ? (HT / uint(H)) : 1u;
        for (uint t_base = 0; t_base < t_len; t_base += T_PACK) {
            uint t_cnt = min(T_PACK, t_len - t_base);
            if (uint(H) > HT) {
                for (uint i = tid; i < BK * HT; i += NT) tg_red[i] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint h0 = 0; h0 < uint(H); h0 += HT) {
                uint q_row0 = t_base * uint(H) + h0;
                uint valid_q = (uint(H) > HT) ? min(HT, uint(H) - h0) : (t_cnt * uint(H));
                auto tK0 = tK_full.template slice<32, 32>(0, 0);
                auto tQ0 = tQ_all.template slice<32, 64>(0, int(q_row0));
                auto cT = op.get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                    if (cT.is_valid_element(i)) cT[i] = 0.0f;
                #pragma unroll
                for (uint d = 0; d < uint(D); d += 32u) {
                    auto tK = tK_full.template slice<32, 32>(int(d), 0);
                    auto tQ = tQ_all.template slice<32, 64>(int(d), int(q_row0));
                    op.run(tK, tQ, cT);
                }
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        uint q_loc = uint(idx[0]), k_loc = uint(idx[1]);
                        float val = 0.0f;
                        if (q_loc < valid_q) {
                            uint q_glob = q_row0 + q_loc;
                            val = max(0.0f, cT[i]) * weights[ulong(batch) * t_len * uint(H) + q_glob];
                        }
                        if (uint(H) > HT) tg_red[k_loc * HT + q_loc] += val;
                        else tg_red[k_loc * HT + q_loc] = val;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint tp = 0; tp < t_cnt; ++tp) {
                uint tok = t_base + tp;
                uint row = batch * t_len + tok;
                uint max_key = pos0 + tok;
                float my_score = -INFINITY;
                if (tid < BK) {
                    uint j = k_base + tid;
                    if (j <= max_key && j < n_keys) {
                        float s = 0.0f;
                        uint h_off = (uint(H) <= HT) ? (tp * uint(H)) : 0u;
                        uint h_lim = min(uint(H), HT);
                        #pragma unroll
                        for (uint h = 0; h < h_lim; ++h) s += tg_red[tid * HT + h_off + h];
                        my_score = s * tg_ks[tid];
                    }
                    if (j < n_keys) scores[ulong(row) * uint(STRIDE) + j] = my_score;
                }
                if (BW > 0 && tid < BK) {
                    float m = my_score;
                    if (BW_SAFE >= 2u) m = max(m, simd_shuffle_xor(m, 1u));
                    if (BW_SAFE >= 4u) m = max(m, simd_shuffle_xor(m, 2u));
                    if (BW_SAFE >= 8u) m = max(m, simd_shuffle_xor(m, 4u));
                    if (BW_SAFE >= 16u) m = max(m, simd_shuffle_xor(m, 8u));
                    if (BW_SAFE >= 32u) m = max(m, simd_shuffle_xor(m, 16u));
                    if ((tid & (BW_SAFE - 1u)) == 0u) {
                        uint n_blks = (n_keys + BW_SAFE - 1u) / BW_SAFE;
                        uint b_idx = (k_base + tid) / BW_SAFE;
                        if (b_idx < n_blks) maxima[ulong(row) * n_blks + b_idx] = m;
                    }
                }
            }
            if (t_base + T_PACK < t_len) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(maxsize=16)
def _mpp_index_decode_kernel(bk: int, ht: int):
    """Static-extent `device bfloat` Q + 16-byte `uint4` FP8 decode/verify MPP indexer.

    Eliminates Metal 4 `dynamic_extent` hardware bounds clamping and `tg_q` SRAM pressure
    by zero-padding `q` to a multiple of `ht // 4` on the host/graph side.
    """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_index_decode_bk{bk}_ht{ht}",
        input_names=["q", "k", "k_scale", "weights", "cursor"],
        output_names=["scores"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source=f"""
        constexpr uint BK = {bk}u, HT = {ht}u, NT = 128u, D = 128u, H = 4u;
        uint tid = thread_position_in_threadgroup.x;
        uint blk_id = threadgroup_position_in_grid.x;
        uint batch = threadgroup_position_in_grid.y;
        uint t_real = uint(T_REAL);
        uint t_pad = uint(q_shape[1]);
        uint pos0 = cursor[0];
        uint n_keys = min(pos0 + t_real, uint(STRIDE));
        uint k_base = blk_id * BK;
        if (k_base >= n_keys) return;

        threadgroup bfloat tg_k[BK * D];
        threadgroup float tg_ks[BK];
        threadgroup float tg_red[BK * HT];

        if (tid < BK) {{
            uint j = k_base + tid;
            if (j < n_keys) {{
                ulong key = ulong(batch) * uint(k_shape[1]) + j;
                tg_ks[tid] = E8M0
                    ? as_type<float>((uint(k_scale[key]) + 8u) << 23u)
                    : (256.0f * float(k_scale[key]));
            }} else {{
                tg_ks[tid] = 0.0f;
            }}
        }}
        for (uint idx = tid; idx < (BK * D) / 16u; idx += NT) {{
            uint elem = idx * 16u;
            uint k_loc = elem >> 7u;
            uint d0 = elem & 127u;
            uint j = k_base + k_loc;
            if (j < n_keys) {{
                ulong key = ulong(batch) * uint(k_shape[1]) + j;
                uint4 raw = *(const device uint4*)(k + key * 128ul + d0);
                uint w[4] = {{raw.x, raw.y, raw.z, raw.w}};
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {{
                    uint p = w[u];
                    ushort b0 = ushort(p & 255u), b1 = ushort((p >> 8u) & 255u);
                    ushort b2 = ushort((p >> 16u) & 255u), b3 = ushort((p >> 24u) & 255u);
                    *(threadgroup bfloat4*)(tg_k + elem + u * 4u) = bfloat4(
                        bfloat(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))),
                        bfloat(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))),
                        bfloat(as_type<half>(ushort(((b2 & 127u) << 7) | ((b2 & 128u) << 8)))),
                        bfloat(as_type<half>(ushort(((b3 & 127u) << 7) | ((b3 & 128u) << 8))))
                    );
                }}
            }} else {{
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u)
                    *(threadgroup bfloat4*)(tg_k + elem + u * 4u) = bfloat4(0);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            {bk}, {ht}, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tK_full = metal::tensor<threadgroup bfloat, metal::extents<int, 128, {bk}>, metal::tensor_inline>(
            tg_k, metal::extents<int, 128, {bk}>()
        );

        constexpr uint T_PACK = HT / H;
        for (uint t_base = 0u; t_base < t_real; t_base += T_PACK) {{
            uint t_cnt = min(T_PACK, t_real - t_base);
            uint q_row0 = t_base * H;
            uint valid_q = t_cnt * H;
            auto tQ_blk = metal::tensor<device bfloat, metal::extents<int, 128, {ht}>, metal::tensor_inline>(
                (device bfloat*)(q + (ulong(batch) * t_pad * H + q_row0) * D),
                metal::extents<int, 128, {ht}>()
            );
            auto tK0 = tK_full.template slice<32, {bk}>(0, 0);
            auto tQ0 = tQ_blk.template slice<32, {ht}>(0, 0);
            auto cT = op.get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 32u) {{
                auto tK = tK_full.template slice<32, {bk}>(int(d), 0);
                auto tQ = tQ_blk.template slice<32, {ht}>(int(d), 0);
                op.run(tK, tQ, cT);
            }}
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
                if (cT.is_valid_element(i)) {{
                    auto idx = cT.get_multidimensional_index(i);
                    uint q_loc = uint(idx[0]), k_loc = uint(idx[1]);
                    float val = (q_loc < valid_q)
                        ? (max(0.0f, cT[i]) * weights[ulong(batch) * t_real * H + q_row0 + q_loc])
                        : 0.0f;
                    tg_red[k_loc * HT + q_loc] = val;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tp = 0u; tp < t_cnt; ++tp) {{
                uint tok = t_base + tp;
                uint row = batch * t_real + tok;
                uint max_key = pos0 + tok;
                if (tid < BK) {{
                    uint j = k_base + tid;
                    if (j < n_keys) {{
                        float my_score = -INFINITY;
                        if (j <= max_key) {{
                            uint h_off = tp * H;
                            float s = tg_red[tid * HT + h_off + 0u]
                                    + tg_red[tid * HT + h_off + 1u]
                                    + tg_red[tid * HT + h_off + 2u]
                                    + tg_red[tid * HT + h_off + 3u];
                            my_score = s * tg_ks[tid];
                        }}
                        scores[ulong(row) * uint(STRIDE) + j] = my_score;
                    }}
                }}
            }}
            if (t_base + T_PACK < t_real) threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        """,
    )


def mpp_index_scores(
    q: mx.array,
    keys,
    weights: mx.array,
    position: int,
    block_width: int = 0,
    *,
    cursor: mx.array | None = None,
    stride: int | None = None,
) -> tuple[mx.array, mx.array | None]:
    """Compute DSA indexer scores (and optional per-block maxima) via MPP `matmul2d`."""
    b, t, h, d = q.shape
    fp8 = isinstance(keys, tuple)
    k_args = list(keys) if fp8 else [keys, mx.ones((1,), mx.float32)]
    if cursor is not None:
        n_stride = int(stride) if stride is not None else int(k_args[0].shape[1])
        cur = cursor
        bw = 0
        n_blks = 1
    else:
        n_stride = position + t
        cur = mx.array([position], mx.uint32)
        bw = (
            block_width
            if (block_width in (4, 8, 16, 32) and n_stride % block_width == 0)
            else 0
        )
        n_blks = n_stride // bw if bw else 1
    e8m0 = bool(fp8 and k_args[1].dtype == mx.uint8)
    if (
        fp8
        and d == 128
        and h == 4
        and bw == 0
        and 1 <= t <= 16
        and q.dtype == mx.bfloat16
    ):
        if t <= 2:
            bk, ht = 64, 16
        elif t <= 4:
            bk, ht = 32, 16
        elif t <= 8:
            bk, ht = 32, 32
        else:
            bk, ht = 32, 64
        t_pack = ht // h
        rem = t % t_pack
        if rem:
            q_pad = mx.concatenate(
                [q, mx.zeros((b, t_pack - rem, h, d), q.dtype)], axis=1
            )
        else:
            q_pad = mx.contiguous(q)
        scores = _mpp_index_decode_kernel(bk, ht)(
            inputs=[q_pad, *k_args, weights, cur],
            template=[("T_REAL", t), ("E8M0", e8m0), ("STRIDE", n_stride)],
            grid=(((n_stride + bk - 1) // bk) * 128, b, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, t, n_stride)],
            output_dtypes=[mx.float32],
        )[0]
        return scores, None
    scores, maxima = _mpp_index_kernel()(
        inputs=[q, *k_args, weights, cur],
        template=[("D", d), ("H", h), ("FP8", fp8), ("E8M0", e8m0), ("BW", bw), ("STRIDE", n_stride)],
        grid=(((n_stride + 31) // 32) * 128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, n_stride), (b, t, n_blks)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return scores, (maxima if bw else None)


# ---------------------------------------------------------------------------
# Zero-Score-Buffer Key-Tiled MPP Prefill FlashIndexer (11-Bit Histogram)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _mpp_index_hist_prefill_kernel():
    """Pass 1: score BK=32 keys against all T queries via K=D MPP + cT.store + float4 dot (zero score matrix)."""
    return mx.fast.metal_kernel(
        name="nano_mpp_index_hist_prefill",
        input_names=["q", "k", "k_scale", "weights", "pos_arr"],
        output_names=["hist", "blk_max"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint BK = 32u, HT = 64u, NT = 128u;
        constexpr uint BK_STEP = (uint(D) <= 128u) ? uint(D) : 64u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        uint blk_id = threadgroup_position_in_grid.x;
        uint batch = threadgroup_position_in_grid.y;
        uint t_len = uint(q_shape[1]);
        uint pos0 = pos_arr[0];
        uint n_keys = pos0 + t_len;
        uint n_blks = (n_keys + BK - 1u) / BK;
        uint k_base = blk_id * BK;
        if (k_base >= n_keys) return;

        threadgroup bfloat tg_k[BK * D];
        threadgroup float tg_ks[BK];
        threadgroup float tg_red[BK * HT];
        threadgroup float tg_w[HT];

        if (tid < BK) {
            uint j = k_base + tid;
            if (j < n_keys) {
                ulong key = ulong(batch) * uint(k_shape[1]) + j;
                tg_ks[tid] = FP8
                    ? (E8M0 ? as_type<float>((uint(k_scale[key]) + 8u) << 23) : (256.0f * float(k_scale[key])))
                    : 1.0f;
            } else {
                tg_ks[tid] = 0.0f;
            }
        }
        if (FP8) {
            for (uint idx = tid; idx < (BK * uint(D)) / 16u; idx += NT) {
                uint elem = idx * 16u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_k + elem);
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    uint4 raw = *(const device uint4*)(k + key * uint(D) + d0);
                    uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                    uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                    ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                    ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                    ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                    ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                    dst[0] = bfloat4(as_type<half4>(b0));
                    dst[1] = bfloat4(as_type<half4>(b1));
                    dst[2] = bfloat4(as_type<half4>(b2));
                    dst[3] = bfloat4(as_type<half4>(b3));
                } else {
                    dst[0] = bfloat4(0); dst[1] = bfloat4(0); dst[2] = bfloat4(0); dst[3] = bfloat4(0);
                }
            }
        } else {
            for (uint idx = tid; idx < (BK * uint(D)) / 4u; idx += NT) {
                uint elem = idx * 4u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(
                        bfloat(k[key * uint(D) + d0 + 0u]),
                        bfloat(k[key * uint(D) + d0 + 1u]),
                        bfloat(k[key * uint(D) + d0 + 2u]),
                        bfloat(k[key * uint(D) + d0 + 3u])
                    );
                } else {
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            32, 64, int(BK_STEP), false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tK_full = metal::tensor<threadgroup bfloat, metal::extents<int, D, 32>, metal::tensor_inline>(
            tg_k, metal::extents<int, D, 32>()
        );
        auto tQ_all = metal::tensor<device bfloat, metal::extents<int, D, metal::dynamic_extent>, metal::tensor_inline>(
            (device bfloat*)(q + ulong(batch) * t_len * uint(H) * uint(D)),
            metal::extents<int, D, metal::dynamic_extent>(int(t_len * uint(H)))
        );
        auto tRed = metal::tensor<threadgroup float, metal::extents<int, 64, 32>, metal::tensor_inline>(
            tg_red, metal::extents<int, 64, 32>()
        );

        const device float* w_batch = weights + ulong(batch) * t_len * uint(H);
        device atomic_uint* a_hist = reinterpret_cast<device atomic_uint*>(hist);
        constexpr uint T_PACK = HT / uint(H);
        for (uint t_base = 0u; t_base < t_len; t_base += T_PACK) {
            uint t_cnt = min(T_PACK, t_len - t_base);
            uint q_row0 = t_base * uint(H);
            uint valid_q = t_cnt * uint(H);
            if (tid < HT) tg_w[tid] = (tid < valid_q) ? w_batch[q_row0 + tid] : 0.0f;

            auto tK0 = tK_full.template slice<int(BK_STEP), 32>(0, 0);
            auto tQ0 = tQ_all.template slice<int(BK_STEP), 64>(0, int(q_row0));
            auto cT = op.template get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < uint(D); d += BK_STEP) {
                auto tK = tK_full.template slice<int(BK_STEP), 32>(int(d), 0);
                auto tQ = tQ_all.template slice<int(BK_STEP), 64>(int(d), int(q_row0));
                op.run(tK, tQ, cT);
            }
            cT.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // All 4 warps process 4 queries concurrently with float4 vector dot!
            for (uint tp = sg; tp < t_cnt; tp += 4u) {
                uint tok = t_base + tp;
                uint row = batch * t_len + tok;
                uint max_key = pos0 + tok;
                uint j = k_base + lane;
                float my_score = -INFINITY;
                if (j <= max_key && j < n_keys) {
                    float s = 0.0f;
                    uint h_off = tp * uint(H);
                    if (uint(H) == 4u) {
                        float4 rv = *(const threadgroup float4*)(tg_red + lane * HT + h_off);
                        float4 wv = *(const threadgroup float4*)(tg_w + h_off);
                        s = dot(max(rv, float4(0.0f)), wv);
                    } else {
                        #pragma unroll
                        for (uint h = 0u; h < uint(H); ++h)
                            s += max(0.0f, tg_red[lane * HT + h_off + h]) * tg_w[h_off + h];
                    }
                    my_score = s * tg_ks[lane];
                }
                uint bits = as_type<uint>(my_score);
                if (bits == 0x80000000u) bits = 0u;
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                bool valid = (j < n_keys);
                uint b11 = valid ? (key >> 21u) : 0u;
                uint bmax = simd_max(b11);
                if (lane == 0u) blk_max[ulong(row) * n_blks + blk_id] = ushort(bmax);
                uint v_mask = uint(simd_vote::vote_t(simd_ballot(valid)));
                if (v_mask == 0u) continue;
                uint bmin = simd_min(valid ? b11 : 0xFFFFu);
                device atomic_uint* h_row = a_hist + ulong(row) * 2048ul;
                if (bmin == bmax) {
                    if (lane == 0u) atomic_fetch_add_explicit(h_row + bmax, popcount(v_mask), memory_order_relaxed);
                } else {
                    uint z_mask = uint(simd_vote::vote_t(simd_ballot(valid && b11 == 1024u)));
                    if (z_mask && lane == 0u) atomic_fetch_add_explicit(h_row + 1024u, popcount(z_mask), memory_order_relaxed);
                    uint n_mask = uint(simd_vote::vote_t(simd_ballot(valid && b11 == 0u)));
                    if (n_mask && lane == 0u) atomic_fetch_add_explicit(h_row + 0u, popcount(n_mask), memory_order_relaxed);
                    if (valid && b11 != 1024u && b11 != 0u) {
                        atomic_fetch_add_explicit(h_row + b11, 1u, memory_order_relaxed);
                    }
                }
            }
            if (t_base + T_PACK < t_len) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(None)
def _prefill_hist_thresh_kernel():
    """Pass 2: find exact 11-bit threshold bin, n_gt, n_eq, and overflow flag per query row."""
    return mx.fast.metal_kernel(
        name="nano_mpp_prefill_hist_thresh",
        input_names=["hist"],
        output_names=["meta"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint NT = 256u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        uint row = threadgroup_position_in_grid.y;
        const device uint* h_row = hist + ulong(row) * 2048ul;

        threadgroup uint scan_buf[9];
        threadgroup uint thr_tg;
        threadgroup uint ngt_tg;
        threadgroup uint neq_tg;
        if (tid == 0u) { thr_tg = 0u; ngt_tg = 0u; neq_tg = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gt_acc = 0u;
        for (uint blk = 0u; blk < 8u; ++blk) {
            uint rbin = 2047u - (blk * NT + tid);
            uint c = h_row[rbin];
            uint sg_inc = simd_prefix_inclusive_sum(c);
            if (lane == 31u) scan_buf[sg] = sg_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                uint ex = simd_prefix_exclusive_sum(v);
                if (lane < 8u) scan_buf[lane] = ex;
                if (lane == 7u) scan_buf[8] = ex + v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint inc_hi = gt_acc + sg_inc + scan_buf[sg];
            uint exc_hi = inc_hi - c;
            if (exc_hi < uint(K) && inc_hi >= uint(K)) {
                thr_tg = rbin;
                ngt_tg = exc_hi;
                neq_tg = c;
            }
            gt_acc += scan_buf[8];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (gt_acc >= uint(K)) break;
        }
        if (tid == 0u) {
            meta[row * 4u + 0u] = thr_tg;
            meta[row * 4u + 1u] = ngt_tg;
            meta[row * 4u + 2u] = neq_tg;
            meta[row * 4u + 3u] = (neq_tg > uint(EQ_CAP)) ? 1u : 0u;
        }
        """,
    )


@lru_cache(None)
def _mpp_index_gather_prefill_kernel():
    """Pass 3: 1 TG per key block loads FP8 keys ONCE across all live query tiles + K=D MPP + cT.store."""
    return mx.fast.metal_kernel(
        name="nano_mpp_index_gather_prefill",
        input_names=["q", "k", "k_scale", "weights", "pos_arr", "blk_max", "meta"],
        output_names=["gt_ids", "eq_keys", "eq_ids", "counters"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint BK = 32u, HT = 64u, NT = 128u;
        constexpr uint BK_STEP = (uint(D) <= 128u) ? uint(D) : 64u;
        constexpr uint T_PACK = HT / uint(H);
        constexpr uint MAX_TILES = 64u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        uint blk_id = threadgroup_position_in_grid.x;
        uint batch = threadgroup_position_in_grid.y;
        uint t_len = uint(q_shape[1]);
        uint n_tiles = (t_len + T_PACK - 1u) / T_PACK;

        uint pos0 = pos_arr[0];
        uint n_keys = pos0 + t_len;
        uint n_blks = (n_keys + BK - 1u) / BK;
        uint k_base = blk_id * BK;
        if (k_base >= n_keys) return;

        // Fast block-level liveness scan across all query tiles BEFORE loading any keys!
        threadgroup uint tg_tile_live[MAX_TILES];
        threadgroup uint tg_sg_any[4];
        uint local_any = 0u;
        for (uint ti = sg; ti < min(n_tiles, MAX_TILES); ti += 4u) {
            uint tb0 = ti * T_PACK;
            uint tc = min(T_PACK, t_len - tb0);
            bool live = false;
            if (lane < tc) {
                uint row = batch * t_len + tb0 + lane;
                uint thr = meta[row * 4u + 0u];
                uint ovf = meta[row * 4u + 3u];
                live = (ovf == 0u) && (uint(blk_max[ulong(row) * n_blks + blk_id]) >= thr);
            }
            uint mask = uint(simd_vote::vote_t(simd_ballot(live)));
            if (lane == 0u) tg_tile_live[ti] = mask;
            local_any |= mask;
        }
        if (n_tiles > MAX_TILES) {
            for (uint ti = MAX_TILES + sg; ti < n_tiles; ti += 4u) {
                uint tb0 = ti * T_PACK;
                uint tc = min(T_PACK, t_len - tb0);
                bool live = false;
                if (lane < tc) {
                    uint row = batch * t_len + tb0 + lane;
                    uint thr = meta[row * 4u + 0u];
                    uint ovf = meta[row * 4u + 3u];
                    live = (ovf == 0u) && (uint(blk_max[ulong(row) * n_blks + blk_id]) >= thr);
                }
                local_any |= uint(simd_vote::vote_t(simd_ballot(live)));
            }
        }
        if (lane == 0u) tg_sg_any[sg] = local_any;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tg_sg_any[0] | tg_sg_any[1] | tg_sg_any[2] | tg_sg_any[3]) == 0u) return;

        threadgroup bfloat tg_k[BK * D];
        threadgroup float tg_ks[BK];
        threadgroup float tg_red[BK * HT];
        threadgroup float tg_w[HT];

        // Load and unpack the 32 keys ONCE for all active query tiles in this chunk!
        if (tid < BK) {
            uint j = k_base + tid;
            if (j < n_keys) {
                ulong key = ulong(batch) * uint(k_shape[1]) + j;
                tg_ks[tid] = FP8
                    ? (E8M0 ? as_type<float>((uint(k_scale[key]) + 8u) << 23) : (256.0f * float(k_scale[key])))
                    : 1.0f;
            } else {
                tg_ks[tid] = 0.0f;
            }
        }
        if (FP8) {
            for (uint idx = tid; idx < (BK * uint(D)) / 16u; idx += NT) {
                uint elem = idx * 16u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_k + elem);
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    uint4 raw = *(const device uint4*)(k + key * uint(D) + d0);
                    uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                    uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                    ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                    ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                    ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                    ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                    dst[0] = bfloat4(as_type<half4>(b0));
                    dst[1] = bfloat4(as_type<half4>(b1));
                    dst[2] = bfloat4(as_type<half4>(b2));
                    dst[3] = bfloat4(as_type<half4>(b3));
                } else {
                    dst[0] = bfloat4(0); dst[1] = bfloat4(0); dst[2] = bfloat4(0); dst[3] = bfloat4(0);
                }
            }
        } else {
            for (uint idx = tid; idx < (BK * uint(D)) / 4u; idx += NT) {
                uint elem = idx * 4u;
                uint k_loc = elem / uint(D), d0 = elem - k_loc * uint(D);
                uint j = k_base + k_loc;
                if (j < n_keys) {
                    ulong key = ulong(batch) * uint(k_shape[1]) + j;
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(
                        bfloat(k[key * uint(D) + d0 + 0u]),
                        bfloat(k[key * uint(D) + d0 + 1u]),
                        bfloat(k[key * uint(D) + d0 + 2u]),
                        bfloat(k[key * uint(D) + d0 + 3u])
                    );
                } else {
                    *(threadgroup bfloat4*)(tg_k + elem) = bfloat4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc = matmul2d_descriptor(
            32, 64, int(BK_STEP), false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto tK_full = metal::tensor<threadgroup bfloat, metal::extents<int, D, 32>, metal::tensor_inline>(
            tg_k, metal::extents<int, D, 32>()
        );
        auto tQ_all = metal::tensor<device bfloat, metal::extents<int, D, metal::dynamic_extent>, metal::tensor_inline>(
            (device bfloat*)(q + ulong(batch) * t_len * uint(H) * uint(D)),
            metal::extents<int, D, metal::dynamic_extent>(int(t_len * uint(H)))
        );
        auto tRed = metal::tensor<threadgroup float, metal::extents<int, 64, 32>, metal::tensor_inline>(
            tg_red, metal::extents<int, 64, 32>()
        );

        const device float* w_batch = weights + ulong(batch) * t_len * uint(H);
        device atomic_uint* a_cnt = reinterpret_cast<device atomic_uint*>(counters);
        uint lane_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);

        for (uint tile_idx = 0u; tile_idx < n_tiles; ++tile_idx) {
            uint t_base = tile_idx * T_PACK;
            uint t_cnt = min(T_PACK, t_len - t_base);
            uint live_mask = 0u;
            if (tile_idx < MAX_TILES) {
                live_mask = tg_tile_live[tile_idx];
            } else {
                bool lv = false;
                if (lane < t_cnt) {
                    uint row = batch * t_len + t_base + lane;
                    uint thr = meta[row * 4u + 0u];
                    uint ovf = meta[row * 4u + 3u];
                    lv = (ovf == 0u) && (uint(blk_max[ulong(row) * n_blks + blk_id]) >= thr);
                }
                live_mask = uint(simd_vote::vote_t(simd_ballot(lv)));
            }
            if (live_mask == 0u) continue;

            uint q_row0 = t_base * uint(H);
            uint valid_q = t_cnt * uint(H);
            if (tid < HT) tg_w[tid] = (tid < valid_q) ? w_batch[q_row0 + tid] : 0.0f;

            auto tK0 = tK_full.template slice<int(BK_STEP), 32>(0, 0);
            auto tQ0 = tQ_all.template slice<int(BK_STEP), 64>(0, int(q_row0));
            auto cT = op.template get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < uint(D); d += BK_STEP) {
                auto tK = tK_full.template slice<int(BK_STEP), 32>(int(d), 0);
                auto tQ = tQ_all.template slice<int(BK_STEP), 64>(int(d), int(q_row0));
                op.run(tK, tQ, cT);
            }
            cT.store(tRed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tp = sg; tp < t_cnt; tp += 4u) {
                if (!((live_mask >> tp) & 1u)) continue;
                uint tok = t_base + tp;
                uint row = batch * t_len + tok;
                uint max_key = pos0 + tok;
                uint tb = meta[row * 4u + 0u];
                uint j = k_base + lane;
                float my_score = -INFINITY;
                if (j <= max_key && j < n_keys) {
                    float s = 0.0f;
                    uint h_off = tp * uint(H);
                    if (uint(H) == 4u) {
                        float4 rv = *(const threadgroup float4*)(tg_red + lane * HT + h_off);
                        float4 wv = *(const threadgroup float4*)(tg_w + h_off);
                        s = dot(max(rv, float4(0.0f)), wv);
                    } else {
                        #pragma unroll
                        for (uint h = 0u; h < uint(H); ++h)
                            s += max(0.0f, tg_red[lane * HT + h_off + h]) * tg_w[h_off + h];
                    }
                    my_score = s * tg_ks[lane];
                }
                uint bits = as_type<uint>(my_score);
                if (bits == 0x80000000u) bits = 0u;
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                uint b11 = key >> 21u;
                bool is_gt = (j < n_keys) && (b11 > tb);
                bool is_eq = (j < n_keys) && (b11 == tb);

                uint gt_mask = uint(simd_vote::vote_t(simd_ballot(is_gt)));
                if (gt_mask) {
                    uint gt_tot = popcount(gt_mask);
                    uint gt_base = 0u;
                    if (lane == 0u) gt_base = atomic_fetch_add_explicit(a_cnt + row * 2u + 0u, gt_tot, memory_order_relaxed);
                    gt_base = simd_broadcast_first(gt_base);
                    if (is_gt) {
                        uint pos = gt_base + popcount(gt_mask & lane_mask);
                        if (pos < uint(K)) gt_ids[ulong(row) * uint(K) + pos] = j;
                    }
                }
                uint eq_mask = uint(simd_vote::vote_t(simd_ballot(is_eq)));
                if (eq_mask) {
                    uint eq_tot = popcount(eq_mask);
                    uint eq_base = 0u;
                    if (lane == 0u) eq_base = atomic_fetch_add_explicit(a_cnt + row * 2u + 1u, eq_tot, memory_order_relaxed);
                    eq_base = simd_broadcast_first(eq_base);
                    if (is_eq) {
                        uint pos = eq_base + popcount(eq_mask & lane_mask);
                        if (pos < uint(EQ_CAP)) {
                            eq_keys[ulong(row) * uint(EQ_CAP) + pos] = key;
                            eq_ids[ulong(row) * uint(EQ_CAP) + pos] = j;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(None)
def _prefill_finalize_topk_kernel():
    """Pass 4: exact 3x7-bit radix finish on compact pivot bin + deterministic bitonic sort -> ascending out_ids."""
    return mx.fast.metal_kernel(
        name="nano_mpp_prefill_finalize_topk",
        input_names=["meta", "gt_ids", "eq_keys", "eq_ids"],
        output_names=["out_ids"],
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint NT = 256u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg = tid >> 5u;
        uint row = threadgroup_position_in_grid.y;

        uint thr_bin = meta[row * 4u + 0u];
        uint n_gt = meta[row * 4u + 1u];
        uint n_eq = meta[row * 4u + 2u];
        uint ovf = meta[row * 4u + 3u];
        if (ovf != 0u) return;

        device uint* row_out = out_ids + ulong(row) * uint(K);
        const device uint* row_gt = gt_ids + ulong(row) * uint(K);
        const device uint* row_eqk = eq_keys + ulong(row) * uint(EQ_CAP);
        const device uint* row_eqi = eq_ids + ulong(row) * uint(EQ_CAP);

        threadgroup uint out_s[K_PAD];
        for (uint j = tid; j < uint(K_PAD); j += NT)
            out_s[j] = (j < n_gt) ? row_gt[j] : 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint need = uint(K) - n_gt;
        if (need > 0u) {
            if (n_eq == need) {
                for (uint j = tid; j < need; j += NT) out_s[n_gt + j] = row_eqi[j];
            } else {
                threadgroup atomic_uint hist[128];
                threadgroup uint scan_buf[9];
                threadgroup uint prefix_tg;
                threadgroup uint rem_tg;
                threadgroup uint eq_gt_tg;
                threadgroup uint tie_cnt_tg;

                if (tid == 0u) {
                    prefix_tg = thr_bin << 21u;
                    rem_tg = need;
                    eq_gt_tg = 0u;
                    tie_cnt_tg = 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint pass = 0u; pass < 3u; ++pass) {
                    uint shift = 14u - pass * 7u;
                    uint mask_hi = (~0u << (21u - pass * 7u));
                    uint pref = prefix_tg;
                    uint rem = rem_tg;
                    if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint j = tid; j < n_eq; j += NT) {
                        uint key = row_eqk[j];
                        if ((key & mask_hi) == pref) {
                            uint bin = (key >> shift) & 127u;
                            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint c = (tid < 128u) ? atomic_load_explicit(&hist[127u - tid], memory_order_relaxed) : 0u;
                    uint sg_inc = simd_prefix_inclusive_sum(c);
                    if (lane == 31u) scan_buf[sg] = sg_inc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                        uint ex = simd_prefix_exclusive_sum(v);
                        if (lane < 8u) scan_buf[lane] = ex;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint inc_hi = sg_inc + scan_buf[sg];
                    uint exc_hi = inc_hi - c;
                    if (tid < 128u && exc_hi < rem && inc_hi >= rem) {
                        prefix_tg = pref | ((127u - tid) << shift);
                        rem_tg = rem - exc_hi;
                        eq_gt_tg += exc_hi;
                        if (pass == 2u) tie_cnt_tg = c;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                uint thr_key = prefix_tg;
                uint n_eq_gt = eq_gt_tg;
                uint need_tie = need - n_eq_gt;
                uint tie_tot = tie_cnt_tg;

                // Gather all key > thr_key (exact winners) and, if tie_tot == need_tie, all key == thr_key.
                uint gt_so_far = 0u;
                uint tie_so_far = 0u;
                bool easy_tie = (tie_tot == need_tie);
                for (uint base = 0u; base < n_eq; base += NT) {
                    uint i = base + tid;
                    bool is_gt = false;
                    bool is_tie = false;
                    uint idx_val = 0u;
                    if (i < n_eq) {
                        uint key = row_eqk[i];
                        idx_val = row_eqi[i];
                        is_gt = (key > thr_key);
                        is_tie = easy_tie && (key == thr_key);
                    }
                    uint packed = (is_gt ? 1u : 0u) | (is_tie ? (1u << 16u) : 0u);
                    uint sg_ex = simd_prefix_exclusive_sum(packed);
                    uint sg_tot = simd_sum(packed);
                    if (lane == 0u) scan_buf[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                        uint ex = simd_prefix_exclusive_sum(v);
                        if (lane < 8u) scan_buf[lane] = ex;
                        if (lane == 7u) scan_buf[8] = ex + v;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off = scan_buf[sg] + sg_ex;
                    if (is_gt) {
                        uint rank = gt_so_far + (off & 0xFFFFu);
                        if (rank < n_eq_gt) out_s[n_gt + rank] = idx_val;
                    } else if (is_tie) {
                        uint rank = tie_so_far + (off >> 16u);
                        if (rank < need_tie) out_s[n_gt + n_eq_gt + rank] = idx_val;
                    }
                    uint tot = scan_buf[8];
                    gt_so_far += (tot & 0xFFFFu);
                    tie_so_far += (tot >> 16u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Rare exact-float tie where tie_tot > need_tie: select the need_tie SMALLEST indices deterministically!
                if (!easy_tie && need_tie > 0u) {
                    threadgroup uint id_pref_tg;
                    threadgroup uint id_rem_tg;
                    threadgroup uint id_lt_tg;
                    if (tid == 0u) { id_pref_tg = 0u; id_rem_tg = need_tie; id_lt_tg = 0u; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    // 4 passes x 7 bits (covers up to 2^28 = 268M token indices!) ascending
                    for (uint pass = 0u; pass < 4u; ++pass) {
                        uint shift = 21u - pass * 7u;
                        uint mask_hi = (pass == 0u) ? 0u : (~0u << (28u - pass * 7u));
                        uint pref = id_pref_tg;
                        uint rem = id_rem_tg;
                        if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint j = tid; j < n_eq; j += NT) {
                            if (row_eqk[j] == thr_key) {
                                uint idv = row_eqi[j];
                                if ((idv & mask_hi) == pref) {
                                    uint bin = (idv >> shift) & 127u;
                                    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint c = (tid < 128u) ? atomic_load_explicit(&hist[tid], memory_order_relaxed) : 0u;
                        uint sg_inc = simd_prefix_inclusive_sum(c);
                        if (lane == 31u) scan_buf[sg] = sg_inc;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                            uint ex = simd_prefix_exclusive_sum(v);
                            if (lane < 8u) scan_buf[lane] = ex;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint inc_lo = sg_inc + scan_buf[sg];
                        uint exc_lo = inc_lo - c;
                        if (tid < 128u && exc_lo < rem && inc_lo >= rem) {
                            id_pref_tg = pref | (tid << shift);
                            id_rem_tg = rem - exc_lo;
                            id_lt_tg += exc_lo;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    uint thr_id = id_pref_tg;
                    uint lt_so_far = 0u;
                    for (uint base = 0u; base < n_eq; base += NT) {
                        uint i = base + tid;
                        bool take = false;
                        uint idx_val = 0u;
                        if (i < n_eq && row_eqk[i] == thr_key) {
                            idx_val = row_eqi[i];
                            take = (idx_val <= thr_id);
                        }
                        uint sg_ex = simd_prefix_exclusive_sum(take ? 1u : 0u);
                        uint sg_tot = simd_sum(take ? 1u : 0u);
                        if (lane == 0u) scan_buf[sg] = sg_tot;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            uint v = (lane < 8u) ? scan_buf[lane] : 0u;
                            uint ex = simd_prefix_exclusive_sum(v);
                            if (lane < 8u) scan_buf[lane] = ex;
                            if (lane == 7u) scan_buf[8] = ex + v;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (take) {
                            uint rank = lt_so_far + scan_buf[sg] + sg_ex;
                            if (rank < need_tie) out_s[n_gt + n_eq_gt + rank] = idx_val;
                        }
                        lt_so_far += scan_buf[8];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Deterministic bitonic sort ascending in SRAM (~2.5 us for K=2048):
        // guarantees 100% deterministic output and monotonic DRAM locality in sparse_mqa!
        for (uint k_step = 2u; k_step <= uint(K_PAD); k_step <<= 1u) {
            for (uint j_step = k_step >> 1u; j_step > 0u; j_step >>= 1u) {
                for (uint i = tid; i < uint(K_PAD); i += NT) {
                    uint ixj = i ^ j_step;
                    if (ixj > i) {
                        uint a = out_s[i];
                        uint b = out_s[ixj];
                        bool dir = ((i & k_step) == 0u);
                        if (dir ? (a > b) : (a < b)) {
                            out_s[i] = b;
                            out_s[ixj] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint j = tid; j < uint(K); j += NT) row_out[j] = out_s[j];
        """,
    )


def mpp_index_topk_prefill(
    q: mx.array,
    keys,
    weights: mx.array,
    position: int,
    topk: int,
) -> tuple[mx.array, mx.array]:
    """Zero-score-buffer key-tiled MPP prefill top-K (`chunk <= 64`, ~6 MB constant scratch).

    Returns `(winners, overflow_any)` where `winners` has shape `(b, t, topk)` (`uint32`,
    sorted ascending) and `overflow_any` is a boolean scalar indicating whether any row's
    11-bit pivot bin exceeded `EQ_CAP=8192` (triggering exact fallback in the caller).
    """
    b, t, h, d = q.shape
    fp8 = isinstance(keys, tuple)
    k_args = list(keys) if fp8 else [keys, mx.ones((1,), mx.float32)]
    e8m0 = bool(fp8 and k_args[1].dtype == mx.uint8)
    n_keys = position + t
    n_blks = (n_keys + 31) // 32
    rows = b * t
    eq_cap = 16384
    k_pad = 1 << (topk - 1).bit_length()
    t_pack = 64 // h
    n_tiles = (t + t_pack - 1) // t_pack
    pos_arr = mx.array([position], mx.uint32)

    hist, blk_max = _mpp_index_hist_prefill_kernel()(
        inputs=[q, *k_args, weights, pos_arr],
        template=[("D", d), ("H", h), ("FP8", fp8), ("E8M0", e8m0)],
        grid=(n_blks * 128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, 2048), (b, t, n_blks)],
        output_dtypes=[mx.uint32, mx.uint16],
        init_value=0,
    )
    meta = _prefill_hist_thresh_kernel()(
        inputs=[hist],
        template=[("K", topk), ("EQ_CAP", eq_cap)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 4)],
        output_dtypes=[mx.uint32],
    )[0]
    gt_ids, eq_keys, eq_ids, _ = _mpp_index_gather_prefill_kernel()(
        inputs=[q, *k_args, weights, pos_arr, blk_max, meta],
        template=[
            ("D", d),
            ("H", h),
            ("FP8", fp8),
            ("E8M0", e8m0),
            ("K", topk),
            ("EQ_CAP", eq_cap),
        ],
        grid=(n_blks * 128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, topk), (rows, eq_cap), (rows, eq_cap), (rows, 2)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
        init_value=0,
    )
    winners = _prefill_finalize_topk_kernel()(
        inputs=[meta, gt_ids, eq_keys, eq_ids],
        template=[("K", topk), ("K_PAD", k_pad), ("EQ_CAP", eq_cap)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, topk)],
        output_dtypes=[mx.uint32],
    )[0]
    overflow_any = mx.any(meta[:, 3] != 0)
    return winners, overflow_any


# ---------------------------------------------------------------------------
# MPP matmul2d Fast Zero-Drift Algebraic GDP (B_tok=16, Block-Schur + 2-Slice EFT)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _mpp_gdp_stage1_b16_kernel():
    """Stage 1 of ArchB++ GDP (B_tok=16, M=64): coalesced pack + 3-quadrant MPP bfloat Gram + exact 64x64 Block-Schur inverse."""
    return mx.fast.metal_kernel(
        name="nano_mpp_gdp_stage1_b16",
        input_names=["q", "k", "g", "beta"],
        output_names=["R_packed", "T_out", "factors"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid >> 5u;
        uint c = threadgroup_position_in_grid.x;
        uint head = threadgroup_position_in_grid.y;
        uint batch = threadgroup_position_in_grid.z;
        uint bh = batch * uint(H) + head;
        uint t_base = c << 4u;
        uint n_chunks = (uint(T) + 15u) >> 4u;

        threadgroup bfloat tg_rows[64 * 128]; // 16 KiB
        threadgroup float tg_T[64 * 64];      // 16 KiB -> 32 KiB exact

        device bfloat4* r_out = reinterpret_cast<device bfloat4*>(
            R_packed + (ulong(bh) * n_chunks + c) * 64ul * 128ul
        );
        #pragma unroll
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint row = idx >> 5u, d4 = (idx & 31u) << 2u;
            uint t_loc = row >> 2u, sub = row & 3u;
            uint tok = t_base + t_loc;
            bfloat4 val = bfloat4(0);
            if (tok < uint(T)) {
                ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
                val = (sub < 3u)
                    ? *(const device bfloat4*)(k + (pos * 3ul + sub) * 128ul + d4)
                    : *(const device bfloat4*)(q + pos * 128ul + d4);
            }
            *(threadgroup bfloat4*)(tg_rows + row * 128u + d4) = val;
            r_out[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Lower-3-quadrant Exact Gram via 3 parallel execution_simdgroup 32x32x32 bfloat ops (skip upper-right (0,1)).
        if (sg_id != 1u) {
            constexpr auto desc_g32 = matmul2d_descriptor(
                32, 32, 32, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate
            );
            matmul2d<desc_g32, execution_simdgroup> op_g32;
            uint gr = (sg_id >> 1u) * 32u, gc = (sg_id & 1u) * 32u;
            auto tR = metal::tensor<threadgroup bfloat, metal::extents<int, 128, 64>, metal::tensor_inline>(
                tg_rows, metal::extents<int, 128, 64>()
            );
            auto r0 = tR.slice<32, 32>(0, int(gr));
            auto c0 = tR.slice<32, 32>(0, int(gc));
            auto cG = op_g32.get_destination_cooperative_tensor<decltype(r0), decltype(c0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cG.get_capacity(); ++i)
                if (cG.is_valid_element(i)) cG[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 32u) {
                auto ra = tR.slice<32, 32>(int(d), int(gr));
                auto ca = tR.slice<32, 32>(int(d), int(gc));
                op_g32.run(ra, ca, cG);
            }
            auto tG = metal::tensor<threadgroup float, metal::extents<int, 64, 64>, metal::tensor_inline>(
                tg_T, metal::extents<int, 64, 64>()
            ).slice<32, 32>(int(gc), int(gr));
            cG.store(tG);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* tg_tmp = reinterpret_cast<threadgroup float*>(tg_rows);
        if (tid < 16u) {
            uint tok = t_base + tid;
            ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
            tg_tmp[128u + tid] = (tok < uint(T)) ? exp(float(g[pos])) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Precompute exact 16x16 causal interval decay table (zero division, zero 0/0).
        if (tid < 16u) {
            uint tj = tid;
            float p = 1.0f;
            tg_tmp[256u + tj * 16u + tj] = 1.0f;
            for (uint ti = tj + 1u; ti < 16u; ++ti) {
                p *= tg_tmp[128u + ti];
                tg_tmp[256u + ti * 16u + tj] = p;
            }
        }
        if (tid >= 64u) {
            uint j = tid - 64u, t_loc = j >> 2u, tok = t_base + t_loc;
            ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
            float incoming = 1.0f, outgoing = 1.0f, total = 1.0f;
            #pragma unroll
            for (uint u = 0u; u < 16u; ++u) {
                float du = tg_tmp[128u + u];
                total *= du;
                if (u <= t_loc) incoming *= du;
                if (u > t_loc) outgoing *= du;
            }
            float inv = rsqrt(tg_T[j * 65u] + 1.0e-6f);
            bool is_read = (j & 3u) == 3u;
            float gain = (tok >= uint(T)) ? 0.0f : (is_read ? rsqrt(128.0f) : -float(beta[pos * 3ul + (j & 3u)]));
            device float* f_out = factors + ((ulong(bh) * n_chunks + c) * 64ul + j) * 4ul;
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
        for (uint p = 0u; p < 32u; ++p) {
            uint idx = tid + p * 128u;
            uint row = idx >> 6u, j = idx & 63u;
            float val = 0.0f;
            if (j == row) val = 1.0f;
            else if (j < row && (j & 3u) != 3u) {
                float pair = tg_tmp[256u + (row >> 2u) * 16u + (j >> 2u)];
                val = -(tg_tmp[row] * tg_tmp[64u + j] * tg_T[idx] * pair);
            }
            tg_T[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact 64x64 Block-Schur Hierarchical Inversion (8 -> 16 -> 32 -> 64, O(1) sub-inverses):
        if (tid < 64u) {
            uint blk = tid >> 3u, c_loc = tid & 7u, b0 = blk * 8u;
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
        for (uint p = 0u; p < 2u; ++p) {
            uint idx = tid + p * 128u;
            uint blk = idx >> 6u, rem = idx & 63u, r = rem >> 3u, col = rem & 7u;
            uint off = blk * 16u;
            float acc = 0.0f;
            for (uint k_i = col; k_i < 8u; ++k_i)
                acc += tg_T[(off + 8u + r) * 64u + (off + k_i)] * tg_T[(off + k_i) * 64u + (off + col)];
            tg_tmp[1024u + idx] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            uint idx = tid + p * 128u;
            uint blk = idx >> 6u, rem = idx & 63u, r = rem >> 3u, col = rem & 7u;
            uint off = blk * 16u;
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
            uint off = sg_id * 32u;
            auto tT = metal::tensor<threadgroup float, metal::extents<int, 64, 64>, metal::tensor_inline>(
                tg_T, metal::extents<int, 64, 64>()
            );
            auto tB = tT.slice<16, 16>(int(off), int(off + 16u));
            auto tA = tT.slice<16, 16>(int(off), int(off));
            auto tC = tT.slice<16, 16>(int(off + 16u), int(off + 16u));
            auto tTmp = metal::tensor<threadgroup float, metal::extents<int, 16, 16>, metal::tensor_inline>(
                tg_tmp + 1024u + sg_id * 256u, metal::extents<int, 16, 16>()
            );
            auto cTmp = op_bs16.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
            op_bs16.run(tB, tA, cTmp);
            cTmp.store(tTmp);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto cBL = op_bs16.get_destination_cooperative_tensor<decltype(tC), decltype(tTmp), float>();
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
            auto tT = metal::tensor<threadgroup float, metal::extents<int, 64, 64>, metal::tensor_inline>(
                tg_T, metal::extents<int, 64, 64>()
            );
            auto tB = tT.slice<32, 32>(0, 32);
            auto tA = tT.slice<32, 32>(0, 0);
            auto tC = tT.slice<32, 32>(32, 32);
            auto tTmp = metal::tensor<threadgroup float, metal::extents<int, 32, 32>, metal::tensor_inline>(
                tg_tmp + 1024u, metal::extents<int, 32, 32>()
            );
            auto cTmp = op_bs32.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
            op_bs32.run(tB, tA, cTmp);
            cTmp.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cBL = op_bs32.get_destination_cooperative_tensor<decltype(tC), decltype(tTmp), float>();
            op_bs32.run(tC, tTmp, cBL);
            #pragma unroll
            for (uint16_t i = 0; i < cBL.get_capacity(); ++i)
                if (cBL.is_valid_element(i)) cBL[i] = -cBL[i];
            cBL.store(tB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float4* t_out = reinterpret_cast<device float4*>(
            T_out + (ulong(bh) * n_chunks + c) * 64ul * 64ul
        );
        const threadgroup float4* t_src = reinterpret_cast<const threadgroup float4*>(tg_T);
        #pragma unroll
        for (uint idx = tid; idx < 1024u; idx += 128u) t_out[idx] = t_src[idx];
        """,
    )


@lru_cache(None)
def _mpp_gdp_stage2_b16_kernel(mode: str = "eft2"):
    """Stage 2 of ArchB++ GDP (B_tok=16, Split-V 64 TGs, 25 KiB SRAM): exact 2-slice BF16 EFT or native FP32."""
    if mode == "eft2":
        src = """
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg_id = tid >> 5u;
            uint gid = threadgroup_position_in_grid.x;
            uint head = gid >> 1u, v0 = (gid & 1u) * 32u;
            uint batch = threadgroup_position_in_grid.y;
            uint bh = batch * uint(H) + head;

            threadgroup bfloat tg_Shi[128 * 32]; // 8 KiB
            threadgroup bfloat tg_Slo[128 * 32]; // 8 KiB
            threadgroup float tg_buf[64 * 32];   // 8 KiB
            threadgroup float tg_f[64 * 4];      // 1 KiB -> 25 KiB total
            threadgroup bfloat* tg_Abf = reinterpret_cast<threadgroup bfloat*>(tg_buf);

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

            uint n_chunks = (uint(T) + 15u) >> 4u;
            uint m_total = n_chunks * 64u;
            auto tR_all = metal::tensor<device bfloat, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
                (device bfloat*)(R_packed + ulong(bh) * m_total * 128ul),
                metal::extents<int, 128, metal::dynamic_extent>(int(m_total))
            );
            auto tSh = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 128>, metal::tensor_inline>(tg_Shi, metal::extents<int, 32, 128>());
            auto tSl = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 128>, metal::tensor_inline>(tg_Slo, metal::extents<int, 32, 128>());
            auto tAh = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 64>, metal::tensor_inline>(tg_Abf, metal::extents<int, 32, 64>());
            auto tAl = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 64>, metal::tensor_inline>(tg_Abf + 2048u, metal::extents<int, 32, 64>());
            auto tRHS = metal::tensor<threadgroup float, metal::extents<int, 32, 64>, metal::tensor_inline>(tg_buf, metal::extents<int, 32, 64>());

            auto ks_i = tR_all.slice<32, 32>(int(sg_id * 32u), 0);
            auto as_i = tAh.slice<32, 32>(0, 0);
            auto cT_S = op_s.get_destination_cooperative_tensor<decltype(ks_i), decltype(as_i), float>();
            {
                const device float* st_base = state + ulong(bh) * 128ul * 64ul + v0;
                for (uint half_d = 0u; half_d < 2u; ++half_d) {
                    for (uint r = 0u; r < 64u; r += 4u) {
                        uint rr = r + sg_id;
                        tg_buf[rr * 32u + lane] = st_base[ulong(half_d * 64u + rr) * 64ul + lane];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if ((sg_id >> 1u) == half_d) {
                        auto tMy = tRHS.slice<32, 32>(0, int((sg_id & 1u) * 32u));
                        cT_S.load(tMy);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            #pragma unroll
            for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
                auto idx = cT_S.get_multidimensional_index(i);
                uint r = sg_id * 32u + uint(idx[1]), col = uint(idx[0]);
                float val = cT_S[i];
                bfloat hi = bfloat(val);
                tg_Shi[r * 32u + col] = hi;
                tg_Slo[r * 32u + col] = bfloat(val - float(hi));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0u; c < n_chunks; ++c) {
                uint t_base = c << 4u, r0 = c * 64u;
                const device float* fc = factors + (ulong(bh) * n_chunks + c) * 256ul;
                tg_f[tid] = fc[tid];
                tg_f[128u + tid] = fc[128u + tid];

                auto rq0 = tR_all.slice<32, 16>(0, int(r0 + sg_id * 16u));
                auto sq0 = tSh.slice<32, 32>(0, 0);
                auto cZ = op_16x32.get_destination_cooperative_tensor<decltype(rq0), decltype(sq0), float>();
                #pragma unroll
                for (uint16_t i = 0; i < cZ.get_capacity(); ++i)
                    if (cZ.is_valid_element(i)) cZ[i] = 0.0f;
                #pragma unroll
                for (uint d = 0u; d < 128u; d += 32u) {
                    auto rd = tR_all.slice<32, 16>(int(d), int(r0 + sg_id * 16u));
                    auto sh = tSh.slice<32, 32>(0, int(d));
                    auto sl = tSl.slice<32, 32>(0, int(d));
                    op_16x32.run(rd, sh, cZ);
                    op_16x32.run(rd, sl, cZ);
                }
                auto tZ_my = tRHS.slice<32, 16>(0, int(sg_id * 16u));
                cZ.store(tZ_my);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float f3_chunk = tg_f[3u];

                #pragma unroll
                for (uint lr = 0u; lr < 16u; ++lr) {
                    uint row = sg_id * 16u + lr;
                    float zval = tg_buf[row * 32u + lane] * tg_f[row * 4u + 1u];
                    uint sub = row & 3u, tok = t_base + (row >> 2u);
                    if (sub < 3u && tok < uint(T)) {
                        ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
                        zval += tg_f[row * 4u + 0u] * float(v[(pos * 3ul + sub) * 64ul + v0 + lane]);
                    }
                    tg_buf[row * 32u + lane] = zval;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tT_dev = metal::tensor<device float, metal::extents<int, 64, 64>, metal::tensor_inline>(
                    (device float*)(T_in + (ulong(bh) * n_chunks + c) * 4096ul),
                    metal::extents<int, 64, 64>()
                );
                auto tq0 = tT_dev.slice<32, 16>(0, int(sg_id * 16u));
                auto r0_rhs = tRHS.slice<32, 32>(0, 0);
                auto cU = op_16x32.get_destination_cooperative_tensor<decltype(tq0), decltype(r0_rhs), float>();
                #pragma unroll
                for (uint16_t i = 0; i < cU.get_capacity(); ++i)
                    if (cU.is_valid_element(i)) cU[i] = 0.0f;
                {
                    auto tq_a = tT_dev.slice<32, 16>(0, int(sg_id * 16u));
                    auto ra = tRHS.slice<32, 32>(0, 0);
                    op_16x32.run(tq_a, ra, cU);
                    if (sg_id >= 2u) {
                        auto tq_b = tT_dev.slice<32, 16>(32, int(sg_id * 16u));
                        auto rb = tRHS.slice<32, 32>(0, 32);
                        op_16x32.run(tq_b, rb, cU);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
                    auto idx = cU.get_multidimensional_index(i);
                    uint row = sg_id * 16u + uint(idx[1]), col = uint(idx[0]);
                    float uval = cU[i];
                    if ((row & 3u) == 3u) {
                        uint tok = t_base + (row >> 2u);
                        if (tok < uint(T)) {
                            ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
                            out[pos * 64ul + v0 + col] = Out(uval);
                        }
                    }
                    float ap = uval * tg_f[row * 4u + 2u];
                    bfloat hi = bfloat(ap);
                    tg_Abf[row * 32u + col] = hi;
                    tg_Abf[2048u + row * 32u + col] = bfloat(ap - float(hi));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint16_t i = 0; i < cT_S.get_capacity(); ++i)
                    if (cT_S.is_valid_element(i)) cT_S[i] *= f3_chunk;
                #pragma unroll
                for (uint m = 0u; m < 64u; m += 32u) {
                    auto km = tR_all.slice<32, 32>(int(sg_id * 32u), int(r0 + m));
                    auto ah = tAh.slice<32, 32>(0, int(m));
                    auto al = tAl.slice<32, 32>(0, int(m));
                    op_s.run(km, ah, cT_S);
                    op_s.run(km, al, cT_S);
                }
                if (c + 1u < n_chunks) {
                    #pragma unroll
                    for (uint16_t i = 0; i < cT_S.get_capacity(); ++i) if (cT_S.is_valid_element(i)) {
                        auto idx = cT_S.get_multidimensional_index(i);
                        uint r = sg_id * 32u + uint(idx[1]), col = uint(idx[0]);
                        float val = cT_S[i];
                        bfloat hi = bfloat(val);
                        tg_Shi[r * 32u + col] = hi;
                        tg_Slo[r * 32u + col] = bfloat(val - float(hi));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                device float* st_out = final + ulong(bh) * 128ul * 64ul + v0;
                for (uint half_d = 0u; half_d < 2u; ++half_d) {
                    if ((sg_id >> 1u) == half_d) {
                        auto tMy = tRHS.slice<32, 32>(0, int((sg_id & 1u) * 32u));
                        cT_S.store(tMy);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 64u; r += 4u) {
                        uint rr = r + sg_id;
                        st_out[ulong(half_d * 64u + rr) * 64ul + lane] = tg_buf[rr * 32u + lane];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        """
    else:
        src = """
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg_id = tid >> 5u;
            uint gid = threadgroup_position_in_grid.x;
            uint head = gid >> 1u, v0 = (gid & 1u) * 32u;
            uint batch = threadgroup_position_in_grid.y;
            uint bh = batch * uint(H) + head;

            threadgroup float tg_S[128 * 32];   // 16 KiB
            threadgroup float tg_buf[64 * 32];  // 8 KiB
            threadgroup float tg_f[64 * 4];     // 1 KiB -> 25 KiB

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

            uint n_chunks = (uint(T) + 15u) >> 4u;
            uint m_total = n_chunks * 64u;
            auto tR_all = metal::tensor<device bfloat, metal::extents<int, 128, metal::dynamic_extent>, metal::tensor_inline>(
                (device bfloat*)(R_packed + ulong(bh) * m_total * 128ul),
                metal::extents<int, 128, metal::dynamic_extent>(int(m_total))
            );
            auto tS = metal::tensor<threadgroup float, metal::extents<int, 32, 128>, metal::tensor_inline>(tg_S, metal::extents<int, 32, 128>());
            auto tBuf = metal::tensor<threadgroup float, metal::extents<int, 32, 64>, metal::tensor_inline>(tg_buf, metal::extents<int, 32, 64>());

            auto ks_i = tR_all.slice<32, 32>(int(sg_id * 32u), 0);
            auto as_i = tBuf.slice<32, 32>(0, 0);
            auto cT_S = op_s.get_destination_cooperative_tensor<decltype(ks_i), decltype(as_i), float>();
            {
                const device float* st_base = state + ulong(bh) * 128ul * 64ul + v0;
                for (uint r = 0u; r < 128u; r += 4u) {
                    uint rr = r + sg_id;
                    tg_S[rr * 32u + lane] = st_base[ulong(rr) * 64ul + lane];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tMy = tS.slice<32, 32>(0, int(sg_id * 32u));
                cT_S.load(tMy);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint c = 0u; c < n_chunks; ++c) {
                uint t_base = c << 4u, r0 = c * 64u;
                const device float* fc = factors + (ulong(bh) * n_chunks + c) * 256ul;
                tg_f[tid] = fc[tid];
                tg_f[128u + tid] = fc[128u + tid];

                auto rq0 = tR_all.slice<32, 16>(0, int(r0 + sg_id * 16u));
                auto sq0 = tS.slice<32, 32>(0, 0);
                auto cZ = op_16x32.get_destination_cooperative_tensor<decltype(rq0), decltype(sq0), float>();
                #pragma unroll
                for (uint16_t i = 0; i < cZ.get_capacity(); ++i)
                    if (cZ.is_valid_element(i)) cZ[i] = 0.0f;
                #pragma unroll
                for (uint d = 0u; d < 128u; d += 32u) {
                    auto rd = tR_all.slice<32, 16>(int(d), int(r0 + sg_id * 16u));
                    auto sd = tS.slice<32, 32>(0, int(d));
                    op_16x32.run(rd, sd, cZ);
                }
                auto tZ_my = tBuf.slice<32, 16>(0, int(sg_id * 16u));
                cZ.store(tZ_my);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float f3_chunk = tg_f[3u];

                #pragma unroll
                for (uint lr = 0u; lr < 16u; ++lr) {
                    uint row = sg_id * 16u + lr;
                    float zval = tg_buf[row * 32u + lane] * tg_f[row * 4u + 1u];
                    uint sub = row & 3u, tok = t_base + (row >> 2u);
                    if (sub < 3u && tok < uint(T)) {
                        ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
                        zval += tg_f[row * 4u + 0u] * float(v[(pos * 3ul + sub) * 64ul + v0 + lane]);
                    }
                    tg_buf[row * 32u + lane] = zval;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tT_dev = metal::tensor<device float, metal::extents<int, 64, 64>, metal::tensor_inline>(
                    (device float*)(T_in + (ulong(bh) * n_chunks + c) * 4096ul),
                    metal::extents<int, 64, 64>()
                );
                auto tq0 = tT_dev.slice<32, 16>(0, int(sg_id * 16u));
                auto r0_rhs = tBuf.slice<32, 32>(0, 0);
                auto cU = op_16x32.get_destination_cooperative_tensor<decltype(tq0), decltype(r0_rhs), float>();
                #pragma unroll
                for (uint16_t i = 0; i < cU.get_capacity(); ++i)
                    if (cU.is_valid_element(i)) cU[i] = 0.0f;
                {
                    auto tq_a = tT_dev.slice<32, 16>(0, int(sg_id * 16u));
                    auto ra = tBuf.slice<32, 32>(0, 0);
                    op_16x32.run(tq_a, ra, cU);
                    if (sg_id >= 2u) {
                        auto tq_b = tT_dev.slice<32, 16>(32, int(sg_id * 16u));
                        auto rb = tBuf.slice<32, 32>(0, 32);
                        op_16x32.run(tq_b, rb, cU);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
                    auto idx = cU.get_multidimensional_index(i);
                    uint row = sg_id * 16u + uint(idx[1]), col = uint(idx[0]);
                    float uval = cU[i];
                    if ((row & 3u) == 3u) {
                        uint tok = t_base + (row >> 2u);
                        if (tok < uint(T)) {
                            ulong pos = ulong(batch * uint(T) + tok) * uint(H) + head;
                            out[pos * 64ul + v0 + col] = Out(uval);
                        }
                    }
                    tg_buf[row * 32u + col] = uval * tg_f[row * 4u + 2u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint16_t i = 0; i < cT_S.get_capacity(); ++i)
                    if (cT_S.is_valid_element(i)) cT_S[i] *= f3_chunk;
                #pragma unroll
                for (uint m = 0u; m < 64u; m += 32u) {
                    auto km = tR_all.slice<32, 32>(int(sg_id * 32u), int(r0 + m));
                    auto am = tBuf.slice<32, 32>(0, int(m));
                    op_s.run(km, am, cT_S);
                }
                if (c + 1u < n_chunks) {
                    auto tMy = tS.slice<32, 32>(0, int(sg_id * 32u));
                    cT_S.store(tMy);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            {
                auto tMy = tS.slice<32, 32>(0, int(sg_id * 32u));
                cT_S.store(tMy);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device float* st_out = final + ulong(bh) * 128ul * 64ul + v0;
                for (uint r = 0u; r < 128u; r += 4u) {
                    uint rr = r + sg_id;
                    st_out[ulong(rr) * 64ul + lane] = tg_S[rr * 32u + lane];
                }
            }
        """
    return mx.fast.metal_kernel(
        name=f"nano_mpp_gdp_stage2_b16_{mode}",
        input_names=["R_packed", "v", "T_in", "factors", "state"],
        output_names=["out", "final"],
        header=_MPP_HEADER,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def mpp_chunk_delta(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """Execute zero-drift Algebraic Block-Schur + 2-slice BF16 EFT GDP recurrence via MPP `matmul2d`.

    Caps intermediate `R_packed + T_out` working set at 33.6 MiB via SLC-resident 512-token micro-slices.
    Set `LAMQ_M5_GDP_PRECISION=fp32` for native 23-bit `MPP float` (`~4e-7` drift vs `~3e-6` EFT2).
    """
    b, t, h, _ = q.shape
    mode = "fp32" if os.environ.get("LAMQ_M5_GDP_PRECISION", "eft2").lower() == "fp32" else "eft2"
    k_s1 = _mpp_gdp_stage1_b16_kernel()
    k_s2 = _mpp_gdp_stage2_b16_kernel(mode)
    t_slice = 512
    cur_state = mx.contiguous(state)
    outs = []
    for s0 in range(0, t, t_slice):
        s1 = min(s0 + t_slice, t)
        ts = s1 - s0
        n_chunks = (ts + 15) // 16
        qs = mx.contiguous(q[:, s0:s1])
        ks = mx.contiguous(k[:, s0:s1])
        vs = mx.contiguous(v[:, s0:s1])
        gs = mx.contiguous(g[:, s0:s1])
        bs = mx.contiguous(beta[:, s0:s1])
        r_packed, t_inv, factors = k_s1(
            inputs=[qs, ks, gs, bs],
            template=[("T", ts), ("H", h)],
            grid=(n_chunks * 128, h, b),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (b * h * n_chunks, 64, 128),
                (b * h * n_chunks, 64, 64),
                (b * h * n_chunks, 64, 4),
            ],
            output_dtypes=[mx.bfloat16, mx.float32, mx.float32],
        )
        ys, cur_state = k_s2(
            inputs=[r_packed, vs, t_inv, factors, cur_state],
            template=[("T", ts), ("H", h), ("Out", v.dtype)],
            grid=(h * 2 * 128, b, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, ts, h, 64), cur_state.shape],
            output_dtypes=[v.dtype, mx.float32],
        )
        outs.append(ys)
    return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)), cur_state


# ---------------------------------------------------------------------------
# MPP matmul2d Coalesced Direct BK=64 Prefill Sparse MQA (H=16, D=256, FP8 E8M0)
# ---------------------------------------------------------------------------


@lru_cache(None)
def _mpp_coalesced_sparse_mqa_kernel():
    """128-byte uint4-burst Direct MPP-BK64 sparse MQA (desc_qk 64x16x128 + cT.store + desc_pv 16x128x64 + safe half4 scale)."""
    return mx.fast.metal_kernel(
        name="nano_mpp_coalesced_sparse_mqa_bk64",
        input_names=["q_h", "k", "k_scale", "v", "v_scale", "ids", "q_ends"],
        output_names=["out"],
        header=_MPP_HEADER,
        compile_options={"math_mode": "fast"},
        source="""
        constexpr uint BK = 64u, MQ = 16u, D = 256u, NT = 128u;
        constexpr uint ROWS_PER_SG = 4u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint row = threadgroup_position_in_grid.x;

        uint end = q_ends[row];
        const device uint* row_ids = ids + ulong(row) * uint(K_RAW);
        ulong q_base = ulong(row) * MQ * D;
        auto tQ_all = metal::tensor<device half, metal::extents<int, D, MQ>, metal::tensor_inline>(
            (device half*)(q_h + q_base), metal::extents<int, D, MQ>()
        );

        threadgroup half tg_kv[BK * 128u];     // 16 KiB (also holds FP32 scores [64x16] = 4 KiB between QK and V!)
        threadgroup half tg_sp[MQ * BK];       // 2 KiB -> 18 KiB total
        threadgroup float tg_alpha[MQ];
        threadgroup float tg_inv_mass[MQ];
        threadgroup uint tg_kidx[BK];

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

        auto tK_half = metal::tensor<threadgroup half, metal::extents<int, 128, BK>, metal::tensor_inline>(tg_kv, metal::extents<int, 128, BK>());
        auto tS_f32  = metal::tensor<threadgroup float, metal::extents<int, MQ, BK>, metal::tensor_inline>(
            reinterpret_cast<threadgroup float*>(tg_kv), metal::extents<int, MQ, BK>()
        );
        auto tP_full = metal::tensor<threadgroup half, metal::extents<int, BK, MQ>, metal::tensor_inline>(tg_sp, metal::extents<int, BK, MQ>());
        auto tV_half = metal::tensor<threadgroup half, metal::extents<int, 128, BK>, metal::tensor_inline>(tg_kv, metal::extents<int, 128, BK>());

        auto tP = tP_full.template slice<64, 16>(0, 0);
        auto tV = tV_half.template slice<128, 64>(0, 0);
        auto oT0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        auto oT1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
        #pragma unroll
        for (uint16_t i = 0; i < oT0.get_capacity(); ++i)
            if (oT0.is_valid_element(i)) { oT0[i] = 0.0f; oT1[i] = 0.0f; }

        constexpr uint K_PER_PASS = NT / 8u;
        constexpr uint N_PASS = BK / K_PER_PASS;
        uint grp8 = tid >> 3u;
        uint lan8 = tid & 7u;

        for (uint base = 0u; base < uint(K_RAW); base += BK) {
            if (tid < BK) tg_kidx[tid] = row_ids[base + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tK0 = tK_half.template slice<128, 64>(0, 0);
            auto tQ0 = tQ_all.template slice<128, 16>(0, 0);
            auto cT = op_qk.template get_destination_cooperative_tensor<decltype(tK0), decltype(tQ0), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] = 0.0f;

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {
                uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < N_PASS; ++p) {
                    uint k_loc = p * K_PER_PASS + grp8;
                    uint j = tg_kidx[k_loc];
                    threadgroup half4* dst_ptr = reinterpret_cast<threadgroup half4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (j < end) {
                        uint eb = uint(k_scale[ulong(j) * 2ul + dh]);
                        uint4 raw = *(const device uint4*)(k + ulong(j) * D + d_base + lan8 * 16u);
                        uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                        uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                        ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                        ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                        ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                        ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                        if (eb >= 105u && eb <= 133u) {
                            half hs = as_type<half>(ushort((eb - 104u) << 10u));
                            dst_ptr[0] = as_type<half4>(b0) * hs;
                            dst_ptr[1] = as_type<half4>(b1) * hs;
                            dst_ptr[2] = as_type<half4>(b2) * hs;
                            dst_ptr[3] = as_type<half4>(b3) * hs;
                        } else {
                            float ks = as_type<float>((eb + 8u) << 23u);
                            dst_ptr[0] = half4(clamp(float4(as_type<half4>(b0)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[1] = half4(clamp(float4(as_type<half4>(b1)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[2] = half4(clamp(float4(as_type<half4>(b2)) * ks, -65504.0f, 65504.0f));
                            dst_ptr[3] = half4(clamp(float4(as_type<half4>(b3)) * ks, -65504.0f, 65504.0f));
                        }
                    } else {
                        dst_ptr[0] = half4(0); dst_ptr[1] = half4(0);
                        dst_ptr[2] = half4(0); dst_ptr[3] = half4(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tQ = tQ_all.template slice<128, 16>(int(d_base), 0);
                op_qk.run(tK0, tQ, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Cooperative store full FP32 scores [64, 16] into free tg_kv SRAM (0 get_multidimensional_index!)
            cT.store(tS_f32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup float* s_buf = reinterpret_cast<const threadgroup float*>(tg_kv);
            const bool v0 = (tg_kidx[lane] < end);
            const bool v1 = (tg_kidx[lane + 32u] < end);
            #pragma unroll
            for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                uint q_row = sg * ROWS_PER_SG + r;
                float s0 = v0 ? s_buf[lane * MQ + q_row] : -1.e30f;
                float s1 = v1 ? s_buf[(lane + 32u) * MQ + q_row] : -1.e30f;
                float blk_max = simd_max(max(s0, s1));
                float next_peak = max(row_peak[r], blk_max);
                float a = (row_mass[r] > 0.0f) ? exp(row_peak[r] - next_peak) : 0.0f;
                float p0 = v0 ? exp(s0 - next_peak) : 0.0f;
                float p1 = v1 ? exp(s1 - next_peak) : 0.0f;
                row_mass[r] = row_mass[r] * a + simd_sum(p0 + p1);
                row_peak[r] = next_peak;
                tg_sp[q_row * BK + lane]       = half(p0);
                tg_sp[q_row * BK + lane + 32u] = half(p1);
                if (lane == 0u) tg_alpha[q_row] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint16_t i = 0; i < oT0.get_capacity(); ++i) {
                if (oT0.is_valid_element(i)) {
                    auto idx = oT0.get_multidimensional_index(i);
                    float a = tg_alpha[uint(idx[1])];
                    oT0[i] *= a; oT1[i] *= a;
                }
            }

            #pragma unroll
            for (uint dh = 0u; dh < 2u; ++dh) {
                uint d_base = dh * 128u;
                #pragma unroll
                for (uint p = 0u; p < N_PASS; ++p) {
                    uint k_loc = p * K_PER_PASS + grp8;
                    uint j = tg_kidx[k_loc];
                    threadgroup half4* dst_ptr = reinterpret_cast<threadgroup half4*>(
                        tg_kv + k_loc * 128u + lan8 * 16u
                    );
                    if (j < end) {
                        uint eb = uint(v_scale[ulong(j) * 2ul + dh]);
                        uint4 raw = *(const device uint4*)(v + ulong(j) * D + d_base + lan8 * 16u);
                        uchar4 c0 = as_type<uchar4>(raw.x), c1 = as_type<uchar4>(raw.y);
                        uchar4 c2 = as_type<uchar4>(raw.z), c3 = as_type<uchar4>(raw.w);
                        ushort4 b0 = ((ushort4(c0) & 127u) << 7) | ((ushort4(c0) & 128u) << 8);
                        ushort4 b1 = ((ushort4(c1) & 127u) << 7) | ((ushort4(c1) & 128u) << 8);
                        ushort4 b2 = ((ushort4(c2) & 127u) << 7) | ((ushort4(c2) & 128u) << 8);
                        ushort4 b3 = ((ushort4(c3) & 127u) << 7) | ((ushort4(c3) & 128u) << 8);
                        if (eb >= 105u && eb <= 133u) {
                            half hs = as_type<half>(ushort((eb - 104u) << 10u));
                            dst_ptr[0] = as_type<half4>(b0) * hs;
                            dst_ptr[1] = as_type<half4>(b1) * hs;
                            dst_ptr[2] = as_type<half4>(b2) * hs;
                            dst_ptr[3] = as_type<half4>(b3) * hs;
                        } else {
                            float vs = as_type<float>((eb + 8u) << 23u);
                            dst_ptr[0] = half4(clamp(float4(as_type<half4>(b0)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[1] = half4(clamp(float4(as_type<half4>(b1)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[2] = half4(clamp(float4(as_type<half4>(b2)) * vs, -65504.0f, 65504.0f));
                            dst_ptr[3] = half4(clamp(float4(as_type<half4>(b3)) * vs, -65504.0f, 65504.0f));
                        }
                    } else {
                        dst_ptr[0] = half4(0); dst_ptr[1] = half4(0);
                        dst_ptr[2] = half4(0); dst_ptr[3] = half4(0);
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
                uint d_loc = uint(idx[0]), q_row = uint(idx[1]);
                float inv = tg_inv_mass[q_row];
                ulong row_off = q_base + ulong(q_row) * D + d_loc;
                out[row_off +   0u] = bfloat(oT0[i] * inv);
                out[row_off + 128u] = bfloat(oT1[i] * inv);
            }
        }
        """,
    )


def mpp_sparse_mqa_prefill(
    q: mx.array,
    k: mx.array,
    k_scale: mx.array,
    v: mx.array,
    v_scale: mx.array,
    position: int,
    indices: mx.array,
) -> mx.array:
    """Coalesced 128B-burst Direct MPP-BK64 sparse MQA for prefill (`b=1, h=16, d=256, FP8 E8M0`)."""
    t = int(q.shape[1])
    k_raw = int(indices.shape[2])
    q_h = mx.contiguous((q[0].astype(mx.float32) * 0.0625).astype(mx.float16))
    q_ends = mx.arange(position + 1, position + t + 1, dtype=mx.uint32)
    out = _mpp_coalesced_sparse_mqa_kernel()(
        inputs=[q_h, k[0], k_scale[0], v[0], v_scale[0], indices[0].astype(mx.uint32), q_ends],
        template=[("K_RAW", k_raw)],
        grid=(t * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q_h.shape],
        output_dtypes=[q.dtype],
    )[0]
    return out[None]
