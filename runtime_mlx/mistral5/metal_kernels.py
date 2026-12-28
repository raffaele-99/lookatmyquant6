"""Metal kernels for the little-endian Nano bundles. All reductions use FP32."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx
import numpy as np

from ..common.topk import block_topk_indices, block_topk_width
from . import MIXED_RATES
from . import PERIODS as _PERIODS
from .cache import prefill_packing
from .mpp_kernels import (
    fp8_round_bf16,
    mpp_chunk_delta,
    mpp_enabled,
    mpp_expert_tile,
    mpp_expert_tile_sram512,
    mpp_fused_lm6_prefill,
    mpp_index_scores,
    mpp_index_topk_prefill,
    mpp_sparse_mqa_prefill,
    quant_rotate768_f16,
    weighted_sum_rmsnorm_perm,
)

_FP4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


@lru_cache(None)
def _paley(n):
    if n.bit_count() == 1:
        return None
    for a in reversed(range(n.bit_length())):
        p, rem = divmod(n, 1 << a)
        q = p - 1
        if rem or q % 4 != 3 or any(q % d == 0 for d in range(2, math.isqrt(q) + 1)):
            continue
        residues = np.arange(1, q) ** 2 % q
        chi = -np.ones(q, np.float32)
        chi[residues] = 1
        chi[0] = 1
        b = np.ones((p, p), np.float32)
        b[1:, 0] = -1
        b[1:, 1:] = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
        return mx.array(b)
    raise ValueError(f"unsupported Hadamard order {n}")


@lru_cache(1024)
def _signs(n, seed):
    # The packer draws a double from the low 53 bits of two MT19937 words.
    # Its comparison with 0.5 thus tests bit 20 of the first word.
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    words = rng.randint(0, 1 << 32, (n, 2), dtype=np.uint32)
    return mx.array(np.where(words[:, 0] & (1 << 20), 1.0, -1.0), mx.float32)


@lru_cache(None)
def _paley_kernel():
    return mx.fast.metal_kernel(
        name="nano_paley",
        input_names=["x", "b"],
        output_names=["y"],
        source="""
        uint i = thread_position_in_grid.x;
        uint base = i - i%P;
        float sum = 0;
        for (uint j=0; j<P; ++j) sum += x[base+j] * b[(i%P)*P+j];
        y[i] = sum;
        """,
    )


@lru_cache(None)
def _rotate12_kernel():
    # 64 to 512 lanes handle all 12 Paley columns together. The first five
    # Sylvester levels stay in registers and only the last levels use SRAM.
    return mx.fast.metal_kernel(
        name="nano_rotate12",
        input_names=["x", "signs", "paley"],
        output_names=["out"],
        source="""
        uint row=threadgroup_position_in_grid.x;
        uint tid=thread_position_in_threadgroup.x;
        uint start=row*H*12+tid*12;
        float val[12];
        #pragma unroll
        for (uint j=0;j<12;j++) val[j]=float(x[start+j])*signs[tid*12+j];
        #pragma unroll
        for (uint step=1;step<32;step*=2) {
            #pragma unroll
            for (uint j=0;j<12;j++) {
                float other=simd_shuffle_xor(val[j],ushort(step));
                val[j]=other+((tid&step)?-val[j]:val[j]);
            }
        }
        threadgroup float buf[12][H];
        #pragma unroll
        for (uint step=32;step<H;step*=2) {
            for(uint j=0;j<12;j++) buf[j][tid]=val[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=0;j<12;j++) val[j]=buf[j][tid^step]+((tid&step)?-val[j]:val[j]);
            if(step*2<H) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for(uint j=0;j<12;j++) val[j]*=rsqrt(float(12*H));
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
        out[start+0]  = val[0] + s11;
        out[start+1]  = B - 2.0f*(b2 + a7 + u10);
        out[start+2]  = B - 2.0f*(b3 + a8 + u0);
        out[start+3]  = B - 2.0f*(b4 + a9 + u1);
        out[start+4]  = B - 2.0f*(b5 + a10 + u2);
        out[start+5]  = B - 2.0f*(b6 + a0 + u3);
        out[start+6]  = B - 2.0f*(b7 + a1 + u4);
        out[start+7]  = B - 2.0f*(b8 + a2 + u5);
        out[start+8]  = B - 2.0f*(b9 + a3 + u6);
        out[start+9]  = B - 2.0f*(b10 + a4 + u7);
        out[start+10] = B - 2.0f*(b0 + a5 + u8);
        out[start+11] = B - 2.0f*(b1 + a6 + u9);
        """,
    )


def rotate(x, seed=0, block=0, *, inverse=False):
    """Sylvester times Paley, with full-width signs even for vision blocks."""
    n = x.shape[-1]
    size = block or n
    if n % size:
        raise ValueError("incomplete rotation block")
    signs = _signs(n, seed)
    b = _paley(size)
    if (
        not inverse
        and not block
        and b is not None
        and b.shape[0] == 12
        and 768 <= n <= 6144
    ):
        h = n // 12
        return _rotate12_kernel()(
            inputs=[x, signs, b],
            template=[("H", h)],
            grid=(x.size // 12, 1, 1),
            threadgroup=(h, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]
    z = x.astype(mx.float32)
    if not inverse:
        z = z * signs
    scale = 1 / math.sqrt(size)
    if b is None:
        z = mx.hadamard_transform(z.reshape(-1, size), scale=scale).reshape(x.shape)
    else:
        p = b.shape[0]
        z = z.reshape(-1, size // p, p).swapaxes(1, 2)
        z = mx.hadamard_transform(z, scale=scale).swapaxes(1, 2)
        z = _paley_kernel()(
            inputs=[z, b.T if inverse else b],
            template=[("P", p)],
            grid=(z.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]
    return z * signs if inverse else z


def _decode_scale(s):
    """Expand bit-exact `uint8` E8M0 power-of-two exponents back to FP32 scales."""
    if s.dtype == mx.uint8:
        return (s.astype(mx.uint32) << 23).view(mx.float32)
    return s


def pack_fp8(x, block):
    """E4M3FN codes and bit-exact upward-rounded power-of-two E8M0 (`uint8`) scale per group."""
    z = x.astype(mx.float32).reshape(*x.shape[:-1], -1, block)
    peak = mx.max(mx.abs(z), -1) / 448
    s_u32 = (peak.view(mx.uint32) + 0x7FFFFF) & 0x7F800000
    s_u32 = mx.where(s_u32 == 0, mx.array(0x3F800000, mx.uint32), s_u32)
    s = s_u32.view(mx.float32)
    e8m0 = (s_u32 >> 23).astype(mx.uint8)
    return mx.to_fp8(mx.clip(z / s[..., None], -448, 448)).reshape(x.shape), e8m0


@lru_cache(None)
def _pack_fp8_append_inplace_kernel():
    """Fused bit-exact E4M3FN+E8M0 pack + zero-copy in-place KV/indexer cache append (block=128)."""
    return mx.fast.metal_kernel(
        name="nano_pack_fp8_append_inplace_b128",
        input_names=["x", "dst_c", "dst_s", "pos_arr"],
        output_names=["tok"],
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint pos0 = pos_arr[0];
        uint t_len = uint(x_shape[1]);
        uint d_len = uint(x_shape[2]);
        uint n_blk = d_len >> 7u;
        uint b_idx = row / (t_len * n_blk);
        uint rem = row - b_idx * (t_len * n_blk);
        uint t_idx = rem / n_blk;
        uint blk_idx = rem - t_idx * n_blk;

        ulong src_off = (ulong(b_idx) * t_len + t_idx) * d_len + (blk_idx << 7u) + tid;
        float a = float(x[src_off]);
        float m = simd_max(abs(a));
        threadgroup float tg_m[4];
        if ((tid & 31u) == 0u) tg_m[tid >> 5u] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float peak = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3])) * (1.0f / 448.0f);
        uint s_u32 = (as_type<uint>(peak) + 0x7fffffu) & 0x7f800000u;
        if (s_u32 == 0u) s_u32 = 0x3f800000u;
        float inv_s = as_type<float>((254u << 23u) - s_u32);
        float q = clamp(a * inv_s, -448.0f, 448.0f);

        uint f = as_type<uint>(q);
        uint sign = (f >> 24u) & 0x80u;
        uint abs_f = f & 0x7fffffffu;
        uchar code;
        if (isnan(a)) {
            code = 0x7fu;
        } else if (abs_f >= 0x43e00000u) {
            code = uchar(sign | 0x7eu);
        } else if (abs_f < 0x3c800000u) {
            uint sub = uint(rint(abs(q) * 512.0f));
            code = uchar(sign | min(sub, 8u));
        } else {
            uint exp_e4 = (abs_f >> 23u) - 120u;
            uint mant23 = abs_f & 0x7fffffu;
            uint mant3 = mant23 >> 20u;
            uint rem20 = mant23 & 0xfffffu;
            uint round_up = (rem20 > 0x80000u) || (rem20 == 0x80000u && (mant3 & 1u));
            uint packed = (exp_e4 << 3u) + mant3 + round_up;
            if (packed > 0x7eu) packed = 0x7eu;
            code = uchar(sign | packed);
        }

        uint cap = uint(dst_c_shape[1]);
        ulong dst_c_off = (ulong(b_idx) * cap + (pos0 + t_idx)) * d_len + (blk_idx << 7u) + tid;
        const_cast<device uchar*>(dst_c)[dst_c_off] = code;
        if (tid == 0u) {
            ulong dst_s_off = (ulong(b_idx) * cap + (pos0 + t_idx)) * n_blk + blk_idx;
            const_cast<device uchar*>(dst_s)[dst_s_off] = uchar(s_u32 >> 23u);
        }
        if (row == 0u && tid == 0u) tok[0] = pos0 + t_len;
        """,
    )


def pack_fp8_append_inplace(
    x: mx.array, dst_codes: mx.array, dst_scales: mx.array, pos: int
) -> tuple[mx.array, mx.array]:
    """Pack `x` (`[B, T, D]`, `D % 128 == 0`) to FP8 E4M3FN + E8M0 directly into owned cache buffers."""
    b, t, d = x.shape
    n_blk = d // 128
    tok = _pack_fp8_append_inplace_kernel()(
        inputs=[mx.contiguous(x), dst_codes, dst_scales, mx.array([pos], mx.uint32)],
        grid=(b * t * n_blk * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]
    return mx.depends(dst_codes, tok), mx.depends(dst_scales, tok)


@lru_cache(None)
def _slice_copy_inplace_kernel():
    """Zero-copy in-place `[B, T, D]` write into an owned `[B, CAP, D]` cache buffer."""
    return mx.fast.metal_kernel(
        name="nano_slice_copy_inplace",
        input_names=["src", "dst", "pos_arr"],
        output_names=["tok"],
        source="""
        uint gid = thread_position_in_grid.x;
        uint b_len = uint(src_shape[0]);
        uint t_len = uint(src_shape[1]);
        uint d_len = uint(src_shape[2]);
        uint total = b_len * t_len * d_len;
        uint pos0 = pos_arr[0];
        if (gid < total) {
            uint d_idx = gid % d_len;
            uint bt = gid / d_len;
            uint t_idx = bt % t_len;
            uint b_idx = bt / t_len;
            uint cap = uint(dst_shape[1]);
            ulong dst_off = (ulong(b_idx) * cap + (pos0 + t_idx)) * d_len + d_idx;
            const_cast<device T*>(dst)[dst_off] = src[gid];
        }
        if (gid == 0u) tok[0] = pos0 + t_len;
        """,
    )


def slice_copy_inplace(data: mx.array, dst: mx.array, pos: int) -> mx.array:
    """Write `data` (`[B, T, D]`) in-place into owned `dst` (`[B, CAP, D]`) at `pos`."""
    total = int(data.size)
    grid_x = max(256, ((total + 255) // 256) * 256)
    tok = _slice_copy_inplace_kernel()(
        inputs=[mx.contiguous(data), dst, mx.array([pos], mx.uint32)],
        template=[("T", data.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]
    return mx.depends(dst, tok)


def fp8_round(x, block=32):
    data, s = pack_fp8(x, block)
    s_f32 = _decode_scale(s)
    z = mx.from_fp8(data, mx.float32).reshape(*s_f32.shape, block)
    return (z * s_f32[..., None]).reshape(x.shape).astype(x.dtype)


def _row_bytes(rate, n):
    if rate in _PERIODS:
        period = _PERIODS[rate]
        return 4 * ((n // len(period) * sum(period) + 31) // 32)
    return n * {"lm4": 4, "lm6": 6, "lm8": 8, "mxfp4": 4}[rate] // 8


def _matrix_bytes(rate, rows, n):
    return rows * (_row_bytes(rate, n) + (n // 32 if rate == "mxfp4" else 2))


def expert_bytes(dim, inter, rate):
    return _matrix_bytes(rate, inter, dim) + _matrix_bytes(rate, dim, inter)


def _unpack(rate, n):
    """Generate eight lookup indices per lane from consecutive packed columns."""
    if rate in _PERIODS:
        period = _PERIODS[rate]
        ends = list(accumulate(period * (8 // len(period))))
        total = n // 8 * ends[-1]
        words = (total + 31) // 32
        # An eight-symbol window at <=2.75 bpw fits into one aligned
        # register, including the initial state. Higher rates need a carry.
        body = f"""
            auto w = reinterpret_cast<const device uint*>(row_data);
            uint bit = {total - ends[-1]}u - (col / 8u) * {ends[-1]}u;
            uint j = bit >> 5, off = bit & 31u;
            uint lo = w[j], hi = j+1u < {words}u ? w[j+1] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u-off) : 0u);
        """
        if total % 32:
            body += f"if (!col) bits &= {(1 << ends[-1]) - 1}u;\n"
        if ends[-1] + 12 - ends[0] > 32:
            body += "uint carry = hi >> off;"
            if rate == "rtr3p5":
                body += f"if (off==28 && j+2u < {words}u) carry |= w[j+2]<<4;"
        indices = []
        for end in ends:
            shift = ends[-1] - end
            idx = f"(bits >> {shift}u)"
            if shift + 12 > 32:
                idx = f"({idx} | (carry << {32 - shift}u))"
            indices.append(f"{idx} & 4095u")
        return body, indices
    if rate == "lm6":
        return (
            """
            auto v = reinterpret_cast<const device ushort*>(row_data + col/4*3);
            uint a0 = uint(v[0]) | (uint(v[1])<<16);
            uint a1 = (uint(v[1])>>8) | (uint(v[2])<<8);
        """,
            [f"(a{i // 4} >> {6 * (i % 4)}) & 63u" for i in range(8)],
        )
    if rate == "lm8":
        return "", [f"row_data[col+{i}]" for i in range(8)]
    return (
        """
        uint codes4 = *reinterpret_cast<const device uint*>(row_data + col/2);
    """,
        [f"(codes4 >> {i * 4}) & 15u" for i in range(8)],
    )


def _bindings(count, offset, rows, n, rate):
    if not count:
        return (
            ["data", "scales"],
            """
            auto raw = reinterpret_cast<const device uchar*>(data);
            auto scale = scales;
        """,
        )
    # Each active record is a view of one resident slab or a directly filled
    # arena buffer. Binding pointers avoids a packed gather in both cases.
    if count < 0:
        # A resident bank has fixed-stride records. The shared streaming
        # slab mixes rates, so its route table already holds word offsets.
        names = ["bank", "ids"]
        stride = 1 if count == -2 else expert_bytes(n, rows, rate) // 4
        ptr = f"(bank + size_t(ids[route]) * {stride}ul)"
    else:
        names = [f"rec{i}" for i in range(count)]
        ptr = names[-1]
        for j in reversed(range(count - 1)):
            ptr = f"(route == {j} ? {names[j]} : {ptr})"
    scale_type = "uchar" if rate == "mxfp4" else "half"
    return (
        names,
        f"""
        auto raw = reinterpret_cast<const device uchar*>({ptr}) + {offset}u;
        auto scale = reinterpret_cast<const device {scale_type}*>(raw + {rows * _row_bytes(rate, n)}u);
    """,
    )


def _fits_simd(rate, n):
    return rate != "mxfp4" and n.bit_count() == 1 and n <= 32 * 8


def _register_rotation(decode, vals, n):
    """Invert the row in one SIMD group before the sensitive BF16 -> FP8 boundary.

    For 768 inputs each lane owns two 12-column Paley rows. The first
    Sylvester stage stays local and the next five use lane shuffles.
    """
    p = 1 if n.bit_count() == 1 else _paley(n).shape[0]
    step = max(8, n // 32)
    body = f"""
        float a[{step}];
        #pragma unroll
        for (uint u=0; u<{step}; u+=8) {{
            uint basecol = col+u;
            {{
                uint col = basecol;
                {decode}
                {" ".join(f"a[u+{i}] = float({v});" for i, v in enumerate(vals))}
            }}
        }}
        #pragma unroll
        for (uint step={p}; step<{step}; step*=2) {{
            #pragma unroll
            for (uint j=0; j<{step}; ++j) if (!((j/{p})&(step/{p}))) {{
                float t = a[j];
                a[j] += a[j+step];
                a[j+step] = t-a[j+step];
            }}
        }}
        #pragma unroll
        for (uint step=1; step<N/{step}; step*=2) {{
            #pragma unroll
            for (uint j=0; j<{step}; ++j) {{
                float other = simd_shuffle_xor(a[j],ushort(step));
                a[j] = other + (lane&step ? -a[j] : a[j]);
            }}
        }}
        float gain = float(scale[row])*rsqrt(float(N));
    """
    if p > 1:
        b = np.asarray(_paley(n))
        body += f"float rotated[{step}];"
        for j in range(step):
            i = j // p * p
            signed = "".join(
                ("+" if b[r, j % p] > 0 else "-") + f"a[{i + r}]" for r in range(p)
            )
            body += f"rotated[{j}] = {signed};\n"
    name = "rotated" if p > 1 else "a"
    return body, [f"float(T({name}[{i}]*gain))" for i in range(step)], step


def paired_table(rate, table):
    """Two adjacent trellis values share an overlapping 12-bit history."""
    # Two-bit pairs fit in 64 KiB. Three-bit suffixes double the table
    # and cost more cache misses on M5 than the saved scalar lookups.
    if rate != "rtr2":
        return None
    k = _PERIODS[rate][-1]
    states = mx.arange(1 << (12 + k))
    return mx.stack([table[states >> k], table[states & 4095]], axis=-1)


def _pairs(rate, body):
    # The earlier index is the later window extended by k previous bits.
    # W2 benefits from half2 loads. The expanded table hurts W1 locality
    # while that projection holds the inverse transform in registers.
    period = _PERIODS[rate]
    pair_bits = sum((period * 2)[:2])
    width = 12 + period[-1]
    vals = []
    for i in range(4):
        shift = (3 - i) * pair_bits
        idx = f"(bits>>{shift})"
        if shift + width > 32:
            idx = f"({idx}|(carry<<{32 - shift}))"
        body += f"auto pair{i}=reinterpret_cast<const device half2*>(book)[{idx}&{(1 << width) - 1}u];\n"
        vals.extend((f"pair{i}.x", f"pair{i}.y"))
    return body, vals


@lru_cache(None)
def mixed_shifts():
    shifts = []
    for rate in MIXED_RATES:
        period = _PERIODS[rate]
        ends = list(accumulate(period * (8 // len(period))))
        shifts.append([ends[-1] - end for end in ends])
    return mx.array(shifts, mx.uint8)


_BLOCK_WORDS = "ulong(blocks[e])*4ul"


def _mixed_bindings(rows, n, down, streaming):
    # Resident indices are per expert. Streaming indices are already in route
    # order. Widen the block number *before* converting to a uint pointer offset.
    args = ["slab", "blocks", "rates", "shifts"]
    if not streaming:
        args.append("ids")
    start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
    bind = f"""
        uint e = {"route" if streaming else "ids[route]"};
        uint r = rates[e], width = 8u + 2u*r;
        uint stride = ({n}u * width + 255u) / 256u;
        auto lut = book + 4096u*r;
        auto delta = shifts + 8u*r;
        auto raw = slab + {_BLOCK_WORDS} + {start};
        auto scale = reinterpret_cast<const device half*>(raw + {rows}u*stride);
    """
    body = """
        uint bit = (N/8u - 1u - col/8u)*width;
        uint j = bit>>5u, off = bit&31u;
        uint lo = row_data[j], hi = j+1u<stride ? row_data[j+1] : 0u;
        uint bits = (lo>>off) | (off ? hi<<(32u-off) : 0u);
    """
    if n % 128:
        body += "if (!col) bits &= (1u<<width)-1u;"
    vals = [f"lut[(bits >> delta[{i}]) & 4095u]" for i in range(8)]
    return args, bind, body, vals


@lru_cache(None)
def _projection(rate, rows, n, count, offset, unpack, activate, short, paired, grouped):
    """One SIMD group per row in GEMV, or one lane per eight weights in GEMM prep."""
    if n % 8:
        raise ValueError("packed rows must contain complete eight-column groups")
    stock = rate == "mxfp4"
    if rate == "mixed":
        args, bind, body, vals = _mixed_bindings(rows, n, offset, count == -2)
        stage, stride = "", "stride"
    else:
        stride = _row_bytes(rate, n)
        args, bind = _bindings(count, offset, rows, n, rate)
        body, indices = _unpack(rate, n)
        entries = (
            4096 if rate in _PERIODS else 16 if rate == "mxfp4" else 1 << int(rate[2:])
        )
        vals = [f"tg_scalar_lut[{idx}]" for idx in indices]
        if paired:
            body, vals = _pairs(rate, body)
        # MXFP4 scales are E8M0. They apply to 32 columns, not an entire row.
        if stock:
            body += f"""
                uint e = scale[row * {n // 32}u + col/32];
                float factor = e == 255 ? NAN : as_type<float>(e ? e << 23 : 0x00400000u);
            """
        # W1 has fewer packed bytes per 16 rows than the 8 KiB codebook.
        # Reuse the device cache across all ten experts instead of reloading it
        # per group. Unpacking for GEMM and dense GEMV use the staged table.
        stage = (
            "auto tg_scalar_lut = book;"
            if count and not unpack
            else f"""
            threadgroup half tg_scalar_lut[{entries}];
            for (uint j=tid; j<{entries}u; j+=512u) tg_scalar_lut[j] = book[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        )
    if grouped:
        args.append("groups")
    setup = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint route = threadgroup_position_in_grid.y;
        {"uint group = groups[route]; if (!group) return;" if grouped else ""}
        {stage}
        {bind}
        constexpr uint N = {n}, M = {rows};
        const uint STRIDE = {stride};
    """
    if unpack:
        # The short GEMV rounds the inverse transform *before* its dot
        # product. Reuse that exact register transform for the BF16 tile.
        if short:
            body, vals, step = _register_rotation(body, vals, n)
            index = f"""
                uint lane = tid & 31u;
                uint row = thread_position_in_grid.x / 32, col = lane*{step};
                if (row >= M || col >= N) return;
            """
        else:
            index = """
                uint i = thread_position_in_grid.x;
                uint row = i / (N/8), col = (i % (N/8))*8;
                if (row >= M) return;
            """
        store = " ".join(
            f"dst[{j}] = T({v}{' * factor' if stock else ''});"
            for j, v in enumerate(vals)
        )
        finish = f"""
            {index}
            auto row_data = raw + row * STRIDE;
            {body}
            auto dst = out + (route*M+row)*N + col;
            {store}
            if (!col) gains[route*M+row] = {"1.0f" if stock or short else "float(scale[row])"};
        """
        inputs, outputs = args + ["book"], ["out", "gains"]
    else:
        # For a row that fits in one SIMD group, invert the Sylvester
        # factor in registers. This saves a separate rotation launch and
        # preserves the CPU decoder's per-weight BF16 rounding.
        step = 8
        if short:
            body, vals, step = _register_rotation(body, vals, n)
        if not short and rate == "lm6" and n % 16 == 0:
            # Sixteen 6-bit codes span three aligned words. Only two
            # codewords straddle a word boundary.
            step = 16
            body = """
                auto words = reinterpret_cast<const device uint*>(row_data+col/4*3);
                uint a=words[0], b=words[1], c=words[2];
            """
            vals = []
            for i in range(step):
                j, shift = divmod(6 * i, 32)
                z = f"({'abc'[j]} >> {shift}u)"
                if shift > 26:
                    z = f"({z} | ({'abc'[j + 1]} << {32 - shift}u))"
                vals.append(f"tg_scalar_lut[{z} & 63u]")
        clamp = (
            """
            // Fast Metal tanh overflows internally for large arguments.
            // tanh(10) already rounds to 1 in FP32.
            float z = float(T(16.0f * tanh(clamp(float(T(sum))/16.f, -10.f, 10.f))));
            sum = max(z,0.0f) * max(z,0.0f);
        """
            if activate
            else ""
        )
        # Speculative verification reuses the packed row for all candidate
        # tokens. Preserve the lane order of a single-token projection.
        index = "route*B+token"
        if grouped:
            index = "((group >> (8*token)) & 255u) - 1u"
        mk = f"({index}) / REPEAT"
        weight_decl = " ".join(
            f"float4 w{j // 4} = float4({','.join(vals[j : j + 4])});"
            for j in range(0, step, 4)
        )
        products = " + ".join(f"dot(vec4[{j}],w{j})" for j in range(step // 4))
        finish = f"""
            constexpr uint B=BATCH;
            uint lane = tid & 31u;
            uint row = thread_position_in_grid.x / 32;
            if (row >= M) return;
            auto row_data = raw + row * STRIDE;
            float acc[B] = {{0}};
            for (uint col=lane*{step}; col<N; col+={step * 32}) {{
                {body}
                {weight_decl}
                #pragma unroll
                for (uint token=0;token<B;token++) {{
                    {"if (!(group >> (8*token))) break;" if grouped else ""}
                    auto vec4 = reinterpret_cast<const device float4*>(x+({mk})*N+col);
                    float value = {products};
                    acc[token] += value {"* factor" if stock else ""};
                }}
            }}
            #pragma unroll
            for(uint token=0;token<B;token++) {{
                {"if (!(group >> (8*token))) break;" if grouped else ""}
                float sum = simd_sum(acc[token]) {" " if stock or short else "* float(scale[row])"};
                if (!lane) {{
                    {clamp}
                    out[({index})*M+row] = T(sum);
                }}
            }}
        """
        inputs, outputs = ["x"] + args + ["book"], ["out"]
    return mx.fast.metal_kernel(
        name=f"nano_{rate}_{'unpack' if unpack else 'gemv'}",
        input_names=inputs,
        output_names=outputs,
        source=setup + finish,
        compile_options={"math_mode": "fast"},
    )


def _unpack_grid(rows, n, short):
    threads = rows * (32 if short else n // 8)
    return (threads + 511) // 512 * 512


def _apply(
    data,
    table,
    rate,
    rows,
    n,
    *,
    x=None,
    repeat=1,
    offset=0,
    activate=False,
    dtype=None,
    short=False,
    ids=None,
    paired=False,
    groups=None,
    offsets=False,
):
    dense = isinstance(data, dict)
    count = -2 if offsets else -1 if ids is not None else 0 if dense else len(data)
    inputs = (
        [data, ids]
        if ids is not None
        else [data["codes"], data["scales"]]
        if dense
        else list(data)
    )
    if rate == "mxfp4":
        table = mx.array(_FP4, mx.float16)
    expected = (
        4096 if rate in _PERIODS else 16 if rate == "mxfp4" else 1 << int(rate[2:])
    )
    if ids is not None:
        if data.dtype != mx.uint32 or (
            not offsets and data.shape[1] * 4 != expert_bytes(rows, n, rate)
        ):
            raise ValueError("bad resident bank")
    elif not dense:
        end = offset + _matrix_bytes(rate, rows, n)
        if not count or any(buf.nbytes < end for buf in inputs):
            raise ValueError("truncated expert record")
    elif inputs[0].nbytes != rows * _row_bytes(rate, n) or inputs[1].size != rows:
        raise ValueError("packed projection shape mismatch")
    if paired:
        expected *= 2 << _PERIODS[rate][-1]
    if table.size != expected:
        raise ValueError("incorrect codebook length")
    if groups is not None:
        inputs.append(groups)
    inputs.append(table.astype(mx.float16))
    kernel = _projection(
        rate,
        rows,
        n,
        count,
        offset,
        x is None,
        activate,
        short,
        paired,
        groups is not None,
    )
    if x is None:
        return kernel(
            inputs=inputs,
            template=[("T", dtype or mx.float16)],
            grid=(_unpack_grid(rows, n, short), count or 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(count or 1, rows, n), (count or 1, rows)],
            output_dtypes=[dtype or mx.float16, mx.float32],
        )
    routes = ids.size if ids is not None else count or x.size // n
    batch = routes if dense and routes <= 8 else 1
    grid_y = routes // batch
    if groups is not None:
        batch = 4
        if ids is None:
            routes = x.size // n
    return kernel(
        inputs=[x] + inputs,
        template=[("REPEAT", repeat), ("T", dtype), ("BATCH", batch)],
        grid=((rows + 15) // 16 * 512, grid_y, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(routes, rows)],
        output_dtypes=[dtype],
    )[0]


def decode_dense_matrix(p, table, dtype=mx.bfloat16):
    """Reconstruct a bounded matrix for vision, including block rotations."""
    w, gain = _apply(p, table, p["rate"], *p["shape"])
    z = w[0].astype(mx.float32) * gain[0, :, None]
    return rotate(z, p["seed"], p.get("block", 0), inverse=True).astype(dtype)


@lru_cache(None)
def _tgx_lm6_f32(rows, n, sg, rps):
    """Bit-exact FP32 lm6 GEMV staging rotated inputs in threadgroup SRAM (1.14x-1.70x on M6)."""
    stride_bytes = n * 6 // 8
    src = f"""
        constexpr uint M = {rows}, N = {n}, B = BATCH, SG = {sg}, RPS = {rps};
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        auto raw = reinterpret_cast<const device uchar*>(data);
        threadgroup half tg_lut[64];
        if (tid < 64u) tg_lut[tid] = book[tid];
        threadgroup float tg_x[B * 512];
        float acc[RPS][B];
        #pragma unroll
        for (uint r = 0; r < RPS; ++r)
            for (uint t = 0; t < B; ++t) acc[r][t] = 0.0f;
        for (uint blk = 0; blk < N; blk += 512u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < B * 512u; idx += SG * 32u) {{
                uint t = idx >> 9u;
                uint c = idx & 511u;
                tg_x[idx] = x[t * N + blk + c];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint col = blk + lane * 16u;
            uint byte_off = (col >> 2u) * 3u;
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {{
                uint row = base_row + r;
                if (row >= M) break;
                auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * {stride_bytes}ul + byte_off);
                uint a = words[0], b = words[1], c = words[2];
                float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                #pragma unroll
                for (uint t = 0; t < B; ++t) {{
                    auto vx = reinterpret_cast<const threadgroup float4*>(tg_x + t * 512u + lane * 16u);
                    acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1)
                               + dot(vx[2], w2) + dot(vx[3], w3);
                }}
            }}
        }}
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            float sc = float(scales[row]);
            #pragma unroll
            for (uint t = 0; t < B; ++t) {{
                float s = simd_sum(acc[r][t]) * sc;
                if (!lane) out[t * M + row] = s;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_tgx_lm6_f32_sg{sg}_r{rps}",
        input_names=["x", "data", "scales", "book"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def _run_tgx_lm6_f32(z2, p, table):
    rows, n = p["shape"]
    batch = z2.shape[0]
    sg, rps = (4, 2) if batch <= 2 else (8, 4) if batch == 4 else (4, 4)
    rptg = sg * rps
    grid_x = ((rows + rptg - 1) // rptg) * (sg * 32)
    return _tgx_lm6_f32(rows, n, sg, rps)(
        inputs=[z2, p["codes"], p["scales"], table.astype(mx.float16)],
        template=[("BATCH", batch)],
        grid=(grid_x, 1, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(batch, rows)],
        output_dtypes=[mx.float32],
    )[0]


def dense(x, p, table):
    rows, n = p["shape"]
    if x.shape[-1] != n:
        raise ValueError("packed projection shape mismatch")
    short = _fits_simd(p["rate"], n) and not p.get("block")
    z = x * _signs(n, p["seed"]) if short else rotate(x, p["seed"], p.get("block", 0))
    # Keep the FP32 vocabulary projection on Metal. Large FP32 MLX
    # matmuls can reduce the precision of the rotated input on this GPU.
    if (
        p["rate"] == "lm6"
        and not short
        and x.dtype == mx.float32
        and n % 512 == 0
        and 1 <= z.size // n <= 8
        and table.size == 64
        and p["codes"].nbytes == rows * _row_bytes("lm6", n)
        and p["scales"].size == rows
        and os.environ.get("LAMQ_M5_FAST_LM_HEAD", "1") != "0"
    ):
        z2 = mx.contiguous(z.reshape(-1, n))
        t = z2.shape[0]
        if t > 6:
            y = mx.concatenate(
                [_run_tgx_lm6_f32(z2[:4], p, table), _run_tgx_lm6_f32(z2[4:], p, table)],
                axis=0,
            )
        else:
            y = _run_tgx_lm6_f32(z2, p, table)
        return y.reshape(*x.shape[:-1], rows)
    if x.dtype != mx.float32 and x.size // n >= 8:
        # BF16 preserves the exponent range needed by squared-ReLU W2.
        # The GDP projections fit in one 54 MiB tile. Avoiding the
        # concatenation also lowers the peak of the concurrent Q/K/V pass.
        z = z.astype(mx.bfloat16)
        blocks = []
        tile = max(1, (1 << 23) // n)
        if p["rate"] == "lm6" and n in (1536, 3072) and rows <= 9216:
            tile = rows
        for start in range(0, rows, tile):
            end = min(start + tile, rows)
            part = {key: p[key][start:end] for key in ("codes", "scales")}
            w, scale = _apply(
                part, table, p["rate"], end - start, n, dtype=mx.bfloat16, short=short
            )
            prod = mx.matmul(z, w[0].T)
            out = (prod.astype(mx.float32) * scale[0]).astype(x.dtype)
            blocks.append(out)
        return blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=-1)
    y = _apply(p, table, p["rate"], rows, n, x=z, dtype=x.dtype, short=short)
    return y.reshape(*x.shape[:-1], rows)


# =============================================================================
# Multi-Seed Fused Native `LM6` (`-138.1 MB`, `0.00e+00` exact, faster B=1/4/512)
# =============================================================================


@dataclass
class FusedLM6:
    """Zero-Q6-bloat native multi-seed fused (or single) `lm6` linear projection."""

    rows: int
    cols: int
    codes: mx.array         # uint8 [rows, cols * 6 // 8]
    scales: mx.array        # float16 [rows]
    book16: mx.array        # float16 [64]
    seeds: tuple[int, ...]
    splits: tuple[int, ...]
    signs_all: mx.array | None   # float32 [K * cols] for multi-rotate12 (n=3072, K>1)
    tg_part_32: mx.array         # uint8 [rows // 32] partition id per 32-row TG
    tg_part_8: mx.array          # uint8 [rows // 8] partition id per 8-row TG

    @property
    def nbytes(self) -> int:
        extra = int(self.signs_all.nbytes) if self.signs_all is not None else 0
        return int(
            self.codes.nbytes
            + self.scales.nbytes
            + extra
            + self.tg_part_32.nbytes
            + self.tg_part_8.nbytes
        )

    def slice_single(self, start: int, length: int, seed: int) -> FusedLM6:
        """Zero-copy single-partition view `[start:start+length]` sharing `codes` & `scales`."""
        tg32 = mx.zeros((length // 32,), dtype=mx.uint8)
        tg8 = mx.zeros((length // 8,), dtype=mx.uint8)
        return FusedLM6(
            rows=int(length),
            cols=self.cols,
            codes=self.codes[start : start + length],
            scales=self.scales[start : start + length],
            book16=self.book16,
            seeds=(int(seed),),
            splits=(int(length),),
            signs_all=None,
            tg_part_32=tg32,
            tg_part_8=tg8,
        )


@lru_cache(None)
def _multi_rotate12_kernel():
    """Single-launch Paley-12 x Sylvester-H RHT across `K` independent seeds simultaneously."""
    return mx.fast.metal_kernel(
        name="nano_multi_rotate12",
        input_names=["x", "signs_all"],
        output_names=["out"],
        source="""
        uint tg = threadgroup_position_in_grid.x;
        uint k = tg / B;
        uint b = tg - k * B;
        uint tid = thread_position_in_threadgroup.x;
        uint x_start = b * H * 12u + tid * 12u;
        uint s_start = k * H * 12u + tid * 12u;
        uint o_start = tg * H * 12u + tid * 12u;
        float val[12];
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) val[j] = float(x[x_start + j]) * signs_all[s_start + j];
        #pragma unroll
        for (uint step = 1u; step < 32u; step *= 2u) {
            #pragma unroll
            for (uint j = 0u; j < 12u; ++j) {
                float other = simd_shuffle_xor(val[j], ushort(step));
                val[j] = other + ((tid & step) ? -val[j] : val[j]);
            }
        }
        threadgroup float buf[12][H];
        #pragma unroll
        for (uint step = 32u; step < H; step *= 2u) {
            for (uint j = 0u; j < 12u; ++j) buf[j][tid] = val[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < 12u; ++j) val[j] = buf[j][tid ^ step] + ((tid & step) ? -val[j] : val[j]);
            if (step * 2u < H) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_s = rsqrt(float(12u * H));
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) val[j] *= inv_s;
        float u0=val[1], u1=val[2], u2=val[3], u3=val[4], u4=val[5], u5=val[6];
        float u6=val[7], u7=val[8], u8=val[9], u9=val[10], u10=val[11];
        float s11 = u0+u1+u2+u3+u4+u5+u6+u7+u8+u9+u10;
        float Bv = s11 - val[0];
        float a0=u0+u1, a1=u1+u2, a2=u2+u3, a3=u3+u4, a4=u4+u5, a5=u5+u6;
        float a6=u6+u7, a7=u7+u8, a8=u8+u9, a9=u9+u10, a10=u10+u0;
        float b0=u0+u4, b1=u1+u5, b2=u2+u6, b3=u3+u7, b4=u4+u8, b5=u5+u9;
        float b6=u6+u10, b7=u7+u0, b8=u8+u1, b9=u9+u2, b10=u10+u3;
        out[o_start+0u]  = val[0] + s11;
        out[o_start+1u]  = Bv - 2.0f*(b2 + a7 + u10);
        out[o_start+2u]  = Bv - 2.0f*(b3 + a8 + u0);
        out[o_start+3u]  = Bv - 2.0f*(b4 + a9 + u1);
        out[o_start+4u]  = Bv - 2.0f*(b5 + a10 + u2);
        out[o_start+5u]  = Bv - 2.0f*(b6 + a0 + u3);
        out[o_start+6u]  = Bv - 2.0f*(b7 + a1 + u4);
        out[o_start+7u]  = Bv - 2.0f*(b8 + a2 + u5);
        out[o_start+8u]  = Bv - 2.0f*(b9 + a3 + u6);
        out[o_start+9u]  = Bv - 2.0f*(b10 + a4 + u7);
        out[o_start+10u] = Bv - 2.0f*(b0 + a5 + u8);
        out[o_start+11u] = Bv - 2.0f*(b1 + a6 + u9);
        """,
    )


@lru_cache(None)
def _multi_rotate12_bf16_kernel():
    """Single-launch Paley-12 x Sylvester-H RHT across `K` independent seeds directly into BF16."""
    return mx.fast.metal_kernel(
        name="nano_multi_rotate12_bf16",
        input_names=["x", "signs_all"],
        output_names=["out"],
        source="""
        uint tg = threadgroup_position_in_grid.x;
        uint k = tg / B;
        uint b = tg - k * B;
        uint tid = thread_position_in_threadgroup.x;
        uint x_start = b * H * 12u + tid * 12u;
        uint s_start = k * H * 12u + tid * 12u;
        uint o_start = tg * H * 12u + tid * 12u;
        float val[12];
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) val[j] = float(x[x_start + j]) * signs_all[s_start + j];
        #pragma unroll
        for (uint step = 1u; step < 32u; step *= 2u) {
            #pragma unroll
            for (uint j = 0u; j < 12u; ++j) {
                float other = simd_shuffle_xor(val[j], ushort(step));
                val[j] = other + ((tid & step) ? -val[j] : val[j]);
            }
        }
        threadgroup float buf[12][H];
        #pragma unroll
        for (uint step = 32u; step < H; step *= 2u) {
            for (uint j = 0u; j < 12u; ++j) buf[j][tid] = val[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < 12u; ++j) val[j] = buf[j][tid ^ step] + ((tid & step) ? -val[j] : val[j]);
            if (step * 2u < H) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_s = rsqrt(float(12u * H));
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) val[j] *= inv_s;
        float u0=val[1], u1=val[2], u2=val[3], u3=val[4], u4=val[5], u5=val[6];
        float u6=val[7], u7=val[8], u8=val[9], u9=val[10], u10=val[11];
        float s11 = u0+u1+u2+u3+u4+u5+u6+u7+u8+u9+u10;
        float Bv = s11 - val[0];
        float a0=u0+u1, a1=u1+u2, a2=u2+u3, a3=u3+u4, a4=u4+u5, a5=u5+u6;
        float a6=u6+u7, a7=u7+u8, a8=u8+u9, a9=u9+u10, a10=u10+u0;
        float b0=u0+u4, b1=u1+u5, b2=u2+u6, b3=u3+u7, b4=u4+u8, b5=u5+u9;
        float b6=u6+u10, b7=u7+u0, b8=u8+u1, b9=u9+u2, b10=u10+u3;
        out[o_start+0u]  = bfloat(val[0] + s11);
        out[o_start+1u]  = bfloat(Bv - 2.0f*(b2 + a7 + u10));
        out[o_start+2u]  = bfloat(Bv - 2.0f*(b3 + a8 + u0));
        out[o_start+3u]  = bfloat(Bv - 2.0f*(b4 + a9 + u1));
        out[o_start+4u]  = bfloat(Bv - 2.0f*(b5 + a10 + u2));
        out[o_start+5u]  = bfloat(Bv - 2.0f*(b6 + a0 + u3));
        out[o_start+6u]  = bfloat(Bv - 2.0f*(b7 + a1 + u4));
        out[o_start+7u]  = bfloat(Bv - 2.0f*(b8 + a2 + u5));
        out[o_start+8u]  = bfloat(Bv - 2.0f*(b9 + a3 + u6));
        out[o_start+9u]  = bfloat(Bv - 2.0f*(b10 + a4 + u7));
        out[o_start+10u] = bfloat(Bv - 2.0f*(b0 + a5 + u8));
        out[o_start+11u] = bfloat(Bv - 2.0f*(b1 + a6 + u9));
        """,
    )


@lru_cache(None)
def _gdp_post_gate_norm_kernel():
    """Fused GDP post-stage: `rms_norm(y * silu(gate), eps) * o_norm_w -> bf16` (V=64, 0 barriers)."""
    return mx.fast.metal_kernel(
        name="nano_gdp_post_gate_norm_v64",
        input_names=["y", "gate", "o_norm_w"],
        output_names=["out"],
        source="""
        uint th = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint idx = th * 4u + sg;
        if (idx >= uint(N_TH)) return;
        uint head = idx % uint(H_DIM);
        ulong base = ulong(idx) * 64ul;
        uint w_base = head * 64u;
        float g0 = float(gate[base + lane]);
        float g1 = float(gate[base + lane + 32u]);
        float v0 = float(y[base + lane]) * (g0 / (1.0f + metal::precise::exp(-g0)));
        float v1 = float(y[base + lane + 32u]) * (g1 / (1.0f + metal::precise::exp(-g1)));
        float ss = simd_sum(v0 * v0 + v1 * v1);
        float inv = metal::precise::rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
        out[base + lane]       = bfloat(v0 * inv * float(o_norm_w[w_base + lane]));
        out[base + lane + 32u] = bfloat(v1 * inv * float(o_norm_w[w_base + lane + 32u]));
        """,
    )


def gdp_post_gate_norm(
    y: mx.array,
    gate_raw: mx.array,
    o_norm_w: mx.array,
) -> mx.array:
    """Fused GDP `silu(gate) * y -> rms_norm(1e-5) * o_norm_w -> bf16` for `(B, T, H, 64)`."""
    b, t, h, v = y.shape
    assert v == 64
    n_th = b * t * h
    n_tg = (n_th + 3) // 4
    return _gdp_post_gate_norm_kernel()(
        inputs=[mx.contiguous(y).reshape(-1), mx.contiguous(gate_raw).reshape(-1), o_norm_w],
        template=[("N_TH", n_th), ("H_DIM", h)],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, h * v)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(None)
def _lm6_fused_bf16_kernel(sg: int, rps: int, fp32: bool = False, single_tok: bool = False):
    """Zero-`tg_x` 64-LUT multi-seed fused `lm6` BF16-output Metal GEMV (`B=1..8`, `128 B` SRAM, 0 K-loop barriers).

    - Default (`fp32=False`): dual-issue `half4` FMA per 512-col block into FP32 accumulators (`1.78x` T=4, `1.26x` T=1).
    - Strict (`fp32=True`, `LAMQ_M5_LM6_FP32=1`): bit-exact FP32 (`1.27x` T=4, `1.07x` T=1, `0.0e+00`).
    """
    x_ty = "float" if fp32 else "half"
    w_ty = "float4" if fp32 else "half4"
    if single_tok:
        if fp32:
            loop_body = """
            auto vx = reinterpret_cast<const device float4*>(x_part + col);
            float4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * stride_b + byte_off);
                uint a = words[0], b = words[1], c = words[2];
                float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                acc[r][0] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            }
            """
        else:
            loop_body = """
            auto vx = reinterpret_cast<const device half4*>(x_part + col);
            half4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {
                uint row = base_row + r;
                if (row >= M) break;
                auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * stride_b + byte_off);
                uint a = words[0], b = words[1], c = words[2];
                half4 w0 = half4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                half4 w1 = half4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                half4 w2 = half4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                half4 w3 = half4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                half4 h = fma(x3, w3, fma(x2, w2, fma(x1, w1, x0 * w0)));
                acc[r][0] += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            }
            """
    else:
        dot_stmt = (
            """
                    auto vx = reinterpret_cast<const device float4*>(x_part + ulong(t) * N + col);
                    acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
            """
            if fp32
            else """
                    auto vx = reinterpret_cast<const device half4*>(x_part + ulong(t) * N + col);
                    half4 h = fma(vx[3], w3, fma(vx[2], w2, fma(vx[1], w1, vx[0] * w0)));
                    acc[r][t] += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
            """
        )
        loop_body = f"""
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint row = base_row + r;
                if (row >= M) break;
                auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * stride_b + byte_off);
                uint a = words[0], b = words[1], c = words[2];
                {w_ty} w0 = {w_ty}(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                {w_ty} w1 = {w_ty}(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                {w_ty} w2 = {w_ty}(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                {w_ty} w3 = {w_ty}(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    {dot_stmt}
                }}
            }}
        """
    return mx.fast.metal_kernel(
        name=f"nano_lm6_fused_bf16_sg{sg}_r{rps}_f{int(fp32)}_s{int(single_tok)}",
        input_names=["x", "data", "scales", "book", "tg_part"],
        output_names=["out"],
        source=f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), B = uint(BATCH), SG = {sg}u, RPS = {rps}u;
        uint stride_b = (N * 6u) >> 3u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint tg_idx = threadgroup_position_in_grid.x;
        uint base_row = (tg_idx * SG + sg_id) * RPS;
        uint part = uint(tg_part[tg_idx]);

        auto raw = reinterpret_cast<const device uchar*>(data);
        threadgroup half tg_lut[64];
        if (tid < 64u) tg_lut[tid] = book[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[RPS][B];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r)
            #pragma unroll
            for (uint t = 0u; t < B; ++t) acc[r][t] = 0.0f;

        const device {x_ty}* x_part = x + ulong(part) * ulong(B) * ulong(N);
        for (uint blk = 0u; blk < N; blk += 512u) {{
            uint col = blk + lane * 16u;
            uint byte_off = (col >> 2u) * 3u;
            {loop_body}
        }}
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            float sc = float(scales[row]);
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                float s = simd_sum(acc[r][t]) * sc;
                if (!lane) out[ulong(t) * M + row] = bfloat(s);
            }}
        }}
        """,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _lm6_fused_bf16_touter_fp32_kernel(sg: int, rps: int):
    """Zero-spill `0.00e+00` bit-exact FP32 `FusedLM6` GEMV (`T=2..8`) via `t`-outer `x` reuse.

    Preloads packed weight words `(wa, wb, wc)` for `RPS` rows and loops `t = 0..B-1` loading
    each `x[t]` ONCE across all `RPS` rows (`146 GB/s` at T=4..5, `137 GB/s` at T=6, `107 GB/s` at T=8).
    """
    src = f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), B = uint(BATCH), SG = {sg}u, RPS = {rps}u;
        uint stride_b = (N * 6u) >> 3u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint tg_idx = threadgroup_position_in_grid.x;
        uint base_row = (tg_idx * SG + sg_id) * RPS;

        auto raw = reinterpret_cast<const device uchar*>(data);
        threadgroup half tg_lut[64];
        if (tid < 64u) tg_lut[tid] = book[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base_row >= M) return;

        float acc[RPS][B];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r)
            #pragma unroll
            for (uint t = 0u; t < B; ++t) acc[r][t] = 0.0f;

        uint p0 = uint(tg_part[base_row >> 3u]);
        uint plast = uint(tg_part[min(base_row + RPS - 1u, M - 1u) >> 3u]);
        if (p0 == plast) {{
            const device float* x_part = x + ulong(p0) * ulong(B) * ulong(N);
            for (uint blk = 0u; blk < N; blk += 512u) {{
                uint col = blk + lane * 16u;
                uint byte_off = (col >> 2u) * 3u;
                uint wa[RPS], wb[RPS], wc[RPS];
                #pragma unroll
                for (uint r = 0u; r < RPS; ++r) {{
                    uint row = base_row + r;
                    if (row < M) {{
                        auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * stride_b + byte_off);
                        wa[r] = words[0]; wb[r] = words[1]; wc[r] = words[2];
                    }} else {{ wa[r] = wb[r] = wc[r] = 0u; }}
                }}
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    auto vx = reinterpret_cast<const device float4*>(x_part + ulong(t) * N + col);
                    float4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
                    #pragma unroll
                    for (uint r = 0u; r < RPS; ++r) {{
                        uint a = wa[r], b = wb[r], c = wc[r];
                        float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                        float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                        float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                        float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                        acc[r][t] += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                    }}
                }}
            }}
        }} else {{
            for (uint blk = 0u; blk < N; blk += 512u) {{
                uint col = blk + lane * 16u;
                uint byte_off = (col >> 2u) * 3u;
                #pragma unroll
                for (uint r = 0u; r < RPS; ++r) {{
                    uint row = base_row + r;
                    if (row >= M) break;
                    uint pr = uint(tg_part[row >> 3u]);
                    const device float* x_part = x + ulong(pr) * ulong(B) * ulong(N);
                    auto words = reinterpret_cast<const device uint*>(raw + ulong(row) * stride_b + byte_off);
                    uint a = words[0], b = words[1], c = words[2];
                    float4 w0 = float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]);
                    float4 w1 = float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]);
                    float4 w2 = float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]);
                    float4 w3 = float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]);
                    #pragma unroll
                    for (uint t = 0u; t < B; ++t) {{
                        auto vx = reinterpret_cast<const device float4*>(x_part + ulong(t) * N + col);
                        acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
                    }}
                }}
            }}
        }}
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            float sc = float(scales[row]);
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                float s = simd_sum(acc[r][t]) * sc;
                if (!lane) out[ulong(t) * M + row] = bfloat(s);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_lm6_fused_bf16_touter_fp32_sg{sg}_r{rps}",
        input_names=["x", "data", "scales", "book", "tg_part"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _lm6_fast_dequant_bf16_kernel():
    """Coalesced `bfloat4` GPU dequantizer: packed `lm6` + row scales -> pre-scaled `[M, N]` BF16."""
    return mx.fast.metal_kernel(
        name="nano_lm6_fast_dequant_bf16",
        input_names=["codes", "scales", "book"],
        output_names=["out"],
        source="""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        constexpr uint N = uint(N_COLS), N16 = N >> 4u;
        uint stride_b = (N * 6u) >> 3u;
        threadgroup half tg_lut[64];
        if (tid < 64u) tg_lut[tid] = book[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = float(scales[row]);
        auto out4 = reinterpret_cast<device bfloat4*>(out + ulong(row) * N);
        auto raw = reinterpret_cast<const device uchar*>(codes) + ulong(row) * stride_b;
        for (uint g = tid; g < N16; g += 256u) {
            auto w = reinterpret_cast<const device uint*>(raw + g * 12u);
            uint a = w[0], b = w[1], c = w[2];
            out4[g * 4u + 0u] = bfloat4(float4(tg_lut[a & 63u], tg_lut[(a >> 6u) & 63u], tg_lut[(a >> 12u) & 63u], tg_lut[(a >> 18u) & 63u]) * sc);
            out4[g * 4u + 1u] = bfloat4(float4(tg_lut[(a >> 24u) & 63u], tg_lut[((a >> 30u) | (b << 2u)) & 63u], tg_lut[(b >> 4u) & 63u], tg_lut[(b >> 10u) & 63u]) * sc);
            out4[g * 4u + 2u] = bfloat4(float4(tg_lut[(b >> 16u) & 63u], tg_lut[(b >> 22u) & 63u], tg_lut[((b >> 28u) | (c << 4u)) & 63u], tg_lut[(c >> 2u) & 63u]) * sc);
            out4[g * 4u + 3u] = bfloat4(float4(tg_lut[(c >> 8u) & 63u], tg_lut[(c >> 14u) & 63u], tg_lut[(c >> 20u) & 63u], tg_lut[(c >> 26u) & 63u]) * sc);
        }
        """,
    )


def build_fused_lm6(parts: list[dict], table: mx.array) -> FusedLM6 | None:
    """Build a `FusedLM6` from 1 or more `lm6` packed metadata dicts (pure GPU, zero Q6 bloat)."""
    if not parts:
        return None
    n = int(parts[0]["shape"][1])
    if n < 512 or (n % 512) != 0:
        return None
    splits: list[int] = []
    seeds: list[int] = []
    for p in parts:
        if (
            p.get("rate") != "lm6"
            or p.get("block", 0) != 0
            or int(p["shape"][1]) != n
            or int(p["shape"][0]) <= 0
            or (int(p["shape"][0]) % 32) != 0
        ):
            return None
        splits.append(int(p["shape"][0]))
        seeds.append(int(p["seed"]))
    rows = sum(splits)
    row_bytes = (n * 6) // 8
    if len(parts) == 1:
        codes = mx.contiguous(parts[0]["codes"]).reshape(rows, row_bytes)
        scales = mx.contiguous(parts[0]["scales"]).reshape(rows)
    else:
        codes = mx.concatenate(
            [mx.contiguous(p["codes"]).reshape(int(p["shape"][0]), row_bytes) for p in parts],
            axis=0,
        )
        scales = mx.concatenate([mx.contiguous(p["scales"]).reshape(-1) for p in parts], axis=0)

    # Check if Paley-12 x Sylvester-H multi-rotate12 applies (n = 3072 -> H = 256, K > 1).
    signs_all = None
    if len(parts) > 1 and (n % 12) == 0:
        h = n // 12
        if 32 <= h <= 256 and (h & (h - 1)) == 0:
            signs_all = mx.concatenate([_signs(n, s) for s in seeds], axis=0)

    p32 = np.empty(rows // 32, dtype=np.uint8)
    p8 = np.empty(rows // 8, dtype=np.uint8)
    off32 = 0
    off8 = 0
    for idx, m in enumerate(splits):
        p32[off32 : off32 + m // 32] = idx
        p8[off8 : off8 + m // 8] = idx
        off32 += m // 32
        off8 += m // 8
    tg_part_32 = mx.array(p32, dtype=mx.uint8)
    tg_part_8 = mx.array(p8, dtype=mx.uint8)
    book16 = table.astype(mx.float16)
    to_eval = [codes, scales, book16, tg_part_32, tg_part_8]
    if signs_all is not None:
        to_eval.append(signs_all)
    mx.eval(*to_eval)
    return FusedLM6(
        rows=rows,
        cols=n,
        codes=codes,
        scales=scales,
        book16=book16,
        seeds=tuple(seeds),
        splits=tuple(splits),
        signs_all=signs_all,
        tg_part_32=tg_part_32,
        tg_part_8=tg_part_8,
    )


def _rotate_fused_lm6(x: mx.array, flm6: FusedLM6) -> mx.array:
    """Rotate `x` into `[K, T, N]` FP32 (single-launch Paley-12 for fused K>1 at N=3072)."""
    n = flm6.cols
    t = x.size // n
    k = len(flm6.seeds)
    if k == 1:
        return rotate(x, flm6.seeds[0], 0).astype(mx.float32).reshape(1, t, n)
    if flm6.signs_all is not None:
        h = n // 12
        return _multi_rotate12_kernel()(
            inputs=[mx.contiguous(x.astype(mx.float32)).reshape(-1), flm6.signs_all],
            template=[("H", h), ("B", t)],
            grid=(h * t * k, 1, 1),
            threadgroup=(h, 1, 1),
            output_shapes=[(k, t, n)],
            output_dtypes=[mx.float32],
        )[0]
    return mx.stack(
        [rotate(x, s, 0).astype(mx.float32).reshape(t, n) for s in flm6.seeds],
        axis=0,
    )


def _rotate_fused_lm6_bf16(x: mx.array, flm6: FusedLM6) -> mx.array:
    """Rotate `x` directly into `[K, T, N]` BF16 for NAX `FusedLM6` prefill."""
    n = flm6.cols
    t = x.size // n
    k = len(flm6.seeds)
    if k == 1:
        b = _paley(n)
        if b is not None and b.shape[0] == 12 and 768 <= n <= 6144:
            h = n // 12
            if 32 <= h <= 512 and (h & (h - 1)) == 0:
                return _multi_rotate12_bf16_kernel()(
                    inputs=[mx.contiguous(x).reshape(-1), _signs(n, flm6.seeds[0])],
                    template=[("H", h), ("B", t)],
                    grid=(h * t, 1, 1),
                    threadgroup=(h, 1, 1),
                    output_shapes=[(1, t, n)],
                    output_dtypes=[mx.bfloat16],
                )[0]
        return rotate(x, flm6.seeds[0], 0).astype(mx.bfloat16).reshape(1, t, n)
    if flm6.signs_all is not None:
        h = n // 12
        return _multi_rotate12_bf16_kernel()(
            inputs=[mx.contiguous(x).reshape(-1), flm6.signs_all],
            template=[("H", h), ("B", t)],
            grid=(h * t * k, 1, 1),
            threadgroup=(h, 1, 1),
            output_shapes=[(k, t, n)],
            output_dtypes=[mx.bfloat16],
        )[0]
    return mx.stack(
        [rotate(x, s, 0).astype(mx.bfloat16).reshape(t, n) for s in flm6.seeds],
        axis=0,
    )


def fused_lm6_call(x: mx.array, flm6: FusedLM6, *, return_raw: bool = False):
    """Execute a multi-seed fused (or single) `FusedLM6` projection returning split BF16 outputs (or `(y, splits)` when `return_raw=True`)."""
    n = flm6.cols
    t = x.size // n
    lead = x.shape[:-1]

    if 1 <= t <= 8 and mx.default_device() == mx.gpu:
        use_fp32 = os.environ.get("LAMQ_M5_LM6_FP32", "1") != "0"
        z = _rotate_fused_lm6(x, flm6)
        z_in = mx.contiguous(z if use_fp32 else z.astype(mx.float16))
        if use_fp32 and t >= 2:
            sg = 2
            rps = 4 if t <= 6 else 3
            gx = ((flm6.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
            y = _lm6_fused_bf16_touter_fp32_kernel(sg, rps)(
                inputs=[z_in, flm6.codes, flm6.scales, flm6.book16, flm6.tg_part_8],
                template=[("M_ROWS", flm6.rows), ("N_COLS", n), ("BATCH", t)],
                grid=(gx, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(t, flm6.rows)],
                output_dtypes=[mx.bfloat16],
            )[0]
        else:
            if (t == 1 and flm6.rows <= 4096) or t > 4:
                sg, rps, tg_p = 4, 2, flm6.tg_part_8
            else:
                sg, rps, tg_p = 8, 4, flm6.tg_part_32
            gx = (flm6.rows // (sg * rps)) * (sg * 32)
            y = _lm6_fused_bf16_kernel(sg, rps, use_fp32, t == 1)(
                inputs=[z_in, flm6.codes, flm6.scales, flm6.book16, tg_p],
                template=[("M_ROWS", flm6.rows), ("N_COLS", n), ("BATCH", t)],
                grid=(gx, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(t, flm6.rows)],
                output_dtypes=[mx.bfloat16],
            )[0]
        y = y.reshape(*lead, flm6.rows)
        if return_raw:
            return y, flm6.splits
        if len(flm6.splits) == 1:
            return [y]
        outs: list[mx.array] = []
        off = 0
        for m in flm6.splits:
            outs.append(y[..., off : off + m])
            off += m
        return outs

    # Direct Metal 4 NAX prefill path (T >= 9): single launch, zero BF16 weight materialisation, zero mx.eval stalls!
    if (
        t >= 9
        and mx.default_device() == mx.gpu
        and mpp_enabled()
        and (n % 32) == 0
        and (flm6.rows % 32) == 0
        and os.environ.get("LAMQ_M5_NAX_LM6", "1") != "0"
    ):
        z_all = _rotate_fused_lm6_bf16(x, flm6)
        y = mpp_fused_lm6_prefill(
            z_all,
            flm6.codes,
            flm6.scales,
            flm6.book16,
            flm6.tg_part_32,
            flm6.rows,
            n,
            flm6.splits,
        ).reshape(*lead, flm6.rows)
        if return_raw:
            return y, flm6.splits
        if len(flm6.splits) == 1:
            return [y]
        outs = []
        off = 0
        for m in flm6.splits:
            outs.append(y[..., off : off + m])
            off += m
        return outs

    # Fallback prefill path (non-MPP / CPU): tiled BF16 dequant + matmul.
    z_all = _rotate_fused_lm6(x, flm6).astype(mx.bfloat16)
    outs = []
    row_off = 0
    row_tile = 4096
    k_deq = _lm6_fast_dequant_bf16_kernel()
    for idx, m in enumerate(flm6.splits):
        z_k = z_all[idx].reshape(*lead, n)
        if m <= row_tile:
            w = k_deq(
                inputs=[flm6.codes[row_off : row_off + m], flm6.scales[row_off : row_off + m], flm6.book16],
                template=[("N_COLS", n)],
                grid=(m * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, n)],
                output_dtypes=[mx.bfloat16],
            )[0]
            outs.append(mx.matmul(z_k, w.T))
            del w
            if t >= 32:
                mx.eval(outs[-1])
        else:
            chunks = []
            for r0 in range(0, m, row_tile):
                r1 = min(r0 + row_tile, m)
                rm = r1 - r0
                w = k_deq(
                    inputs=[
                        flm6.codes[row_off + r0 : row_off + r1],
                        flm6.scales[row_off + r0 : row_off + r1],
                        flm6.book16,
                    ],
                    template=[("N_COLS", n)],
                    grid=(rm * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(rm, n)],
                    output_dtypes=[mx.bfloat16],
                )[0]
                c_out = mx.matmul(z_k, w.T)
                del w
                if t >= 32:
                    mx.eval(c_out)
                chunks.append(c_out)
            outs.append(mx.concatenate(chunks, axis=-1))
        row_off += m
    if return_raw:
        return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=-1)), flm6.splits
    return outs


def fused_lm6_single(x: mx.array, flm6: FusedLM6) -> mx.array:
    """Apply a single-matrix `FusedLM6` projection."""
    return fused_lm6_call(x, flm6)[0]


@mx.compile
def _clamped_relu2_plain(x):
    z = 16 * mx.tanh(x.astype(mx.float32) / 16)
    return mx.square(mx.maximum(z, 0)).astype(x.dtype)


@mx.compile
def _clamped_relu2_routed(x):
    z = (16 * mx.tanh(x.astype(mx.float32) / 16)).astype(x.dtype).astype(mx.float32)
    return mx.square(mx.maximum(z, 0)).astype(x.dtype)


def clamped_relu2(x, *, routed=False):
    return _clamped_relu2_routed(x) if routed else _clamped_relu2_plain(x)


@lru_cache(None)
def _input_kernel():
    # A SIMD group spans one 32-element E4M3 block. The clamp to 448
    # is implicit in the upward-rounded scale. rint uses ties-to-even.
    return mx.fast.metal_kernel(
        name="nano_expert_input",
        input_names=["x", "signs"],
        output_names=["z"],
        source="""
            uint i = thread_position_in_grid.x;
            float a = float(x[i]);
            float peak = simd_max(abs(a))/448.0f;
            float s = as_type<float>((as_type<uint>(peak)+0x7fffffu)&0x7f800000u);
            float step = max(as_type<float>(as_type<uint>(abs(a))&0x7f800000u)/8.f,
                             s==0 ? 1.f : s/512.f);
            z[i] = (rint(a/step)*step) * signs[i%N];
        """,
    )


def _quant_signed(x):
    n = x.shape[-1]
    return _input_kernel()(
        inputs=[x, _signs(n, 0)],
        template=[("N", n)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


def _inputs(x, rate, quantize, short=False):
    if quantize and rate != "mxfp4" and (short or x.shape[-1].bit_count() == 1):
        z = _quant_signed(x)
        return z if short else mx.hadamard_transform(z)
    if quantize:
        x = fp8_round(x)
    if short:
        return x * _signs(x.shape[-1], 0)
    return x.astype(mx.float32) if rate == "mxfp4" else rotate(x)


@lru_cache(None)
def _trellis_gemm(rate, down, offsets):
    """Packed Nano experts. Only activations and final projections leave the tile."""
    n, rows = (4096, 768) if down else (768, 4096)
    if rate == "mixed":
        names, bind, body, vals = _mixed_bindings(rows, n, down, False)
        stride = "stride"
    else:
        offset = _matrix_bytes(rate, n, rows) if down else 0
        names, bind = _bindings(-2 if offsets else -1, offset, rows, n, rate)
        body, indices = _unpack(rate, n)
        vals = [f"book[{idx}]" for idx in indices]
        stride = _row_bytes(rate, n)
    setup = f"""
        constexpr uint N = {n}, M = {rows};
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid%32, sg = tid/32;
        uint route = threadgroup_position_in_grid.y;
        uint first = threadgroup_position_in_grid.z * B;
        uint r0 = ((lane>>2)&4) + ((lane>>1)&3);
        uint c0 = ((lane>>2)&2)*2 + (lane&1)*2;
        {bind}
        auto z = x + route*x_shape[1]*N;
        auto dst = out + route*x_shape[1]*M;
    """
    if not down:
        # One SIMD group per packed row. Invert the signed Paley transform
        # before BF16 rounding, exactly as for the decode projection.
        body, vals, step = _register_rotation(body, vals, n)
        store = "".join(f"tile[sg*N+col+{j}] = T({v});" for j, v in enumerate(vals))
        source = f"""
            uint base = threadgroup_position_in_grid.x*8;
            uint row = base+sg, col = lane*{step};
            auto row_data = raw + row*{stride};
            {body}
            threadgroup T tile[8*N];
            {store}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u=sg*8; u<B; u+=64) {{
                uint token = first+u;
                if (token>=x_shape[1]) break;
                auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
                #pragma clang loop unroll_count(4)
                for (uint k=0; k<N; k+=8) {{
                    simdgroup_matrix<T,8,8> A, W;
                    simdgroup_load(A,z+token*N+k,N);
                    simdgroup_load(W,tile+k,N,ulong2(0),true);
                    simdgroup_multiply_accumulate(acc,A,W,acc);
                }}
                #pragma unroll
                for (uint j=0; j<2; ++j) {{
                    float a = float(T(acc.thread_elements()[j]));
                    float v = float(T(16.f*tanh(a*(1.f/16.f))));
                    dst[(token+r0)*M+base+c0+j] = T(v>0 ? v*v : 0.f);
                }}
            }}
        """
    else:
        # Four SIMD groups each own eight output rows. Decode a 32x32
        # trellis tile cooperatively and reuse it for the full token block.
        store = "".join(f"tile[tid*8+{j}] = T({v});" for j, v in enumerate(vals))
        source = f"""
            uint base = threadgroup_position_in_grid.x*32;
            uint row = base+tid/4;
            auto row_data = raw + row*{stride};
            threadgroup T tile[32*32];
            simdgroup_float8x8 acc[B/8];
            #pragma unroll
            for (uint i=0; i<B/8; ++i)
                acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma clang loop unroll(disable)
            for (uint k=0; k<N; k+=32) {{
                uint col = k+(tid%4)*8;
                {body}
                {store}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j=0; j<32; j+=8) {{
                    simdgroup_matrix<T,8,8> W;
                    simdgroup_load(W,tile+sg*8*32+j,32,ulong2(0),true);
                    #pragma unroll
                    for (uint i=0; i<B/8; ++i) {{
                        simdgroup_matrix<T,8,8> A;
                        uint token = min(first+i*8,uint(x_shape[1])-8);
                        simdgroup_load(A,z+token*N+k+j,N);
                        simdgroup_multiply_accumulate(acc[i],A,W,acc[i]);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            #pragma unroll
            for (uint i=0; i<B/8; ++i) {{
                uint token = first+i*8+r0;
                #pragma unroll
                for (uint j=0; j<2; ++j) {{
                    uint outcol = base+sg*8+c0+j;
                    if (token<x_shape[1])
                        dst[token*M+outcol] = T(float(T(acc[i].thread_elements()[j])) * float(scale[outcol]));
                }}
            }}
        """
    return mx.fast.metal_kernel(
        name=f"nano_gemm_{rate}_{int(down)}",
        input_names=["x", *names, "book"],
        output_names=["out"],
        source=setup + source,
        compile_options={"math_mode": "fast"},
    )


def _fused_projection(z, args, table, rate, down, offsets):
    batch, hits, _ = z.shape
    rows, threads, tile = (768, 128, 32) if down else (4096, 256, 8)
    # Balance W2 blocks so the final block does not repeat up to 56
    # token rows. W1 can reuse its complete on-chip row for all 256.
    groups = (hits + 63) // 64
    block = ((hits + 8 * groups - 1) // (8 * groups)) * 8 if down else 256
    return _trellis_gemm(rate, down, offsets)(
        inputs=[z.astype(mx.bfloat16), *args, table],
        template=[("T", mx.bfloat16), ("B", block)],
        grid=(rows // tile * threads, batch, (hits + block - 1) // block),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, hits, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _expert_tile(
    x, bank, refs, rate, table, inter, quantize, offsets, gemv, *, fused=False, pre_rotated=False
):
    """One packed row per expert. x is [experts, padded hits, dim]."""
    dim = x.shape[-1]
    valid = x.shape[1]
    if (
        mpp_enabled()
        and not gemv
        and refs is not None
        and (x.dtype == mx.bfloat16 or (pre_rotated and x.dtype == mx.float16))
        and (rate in _PERIODS or rate in ("mixed", "mxfp4"))
        and dim % 64 == 0
        and inter % 64 == 0
    ):
        return mpp_expert_tile(
            x,
            bank,
            refs,
            rate,
            table,
            inter,
            quantize,
            offsets,
            mixed_shifts_fn=mixed_shifts,
            inputs_fn=_inputs,
            signs_fn=_signs,
            paley_fn=_paley,
            pre_rotated=pre_rotated,
        )
    if fused and valid % 8:
        x = mx.pad(x, [(0, 0), (0, -valid % 8), (0, 0)])
    mixed = rate == "mixed"
    if mixed:
        args = [*bank, mixed_shifts(), refs]
    elif refs is None:
        args = list(bank)
    else:
        args = [bank, refs]
    count = len(bank) if refs is None else -2 if offsets else -1
    if rate == "mxfp4":
        table = mx.array(_FP4, mx.float16)
    else:
        table = table.astype(mx.float16)
    for down, rows in enumerate((inter, dim)):
        batch, hits, n = x.shape
        short = _fits_simd(rate, n) or (
            not down
            and n == 768
            and (mixed or rate in _PERIODS)
            and quantize
            and x.dtype == mx.bfloat16
        )
        offset = down if mixed or not down else _matrix_bytes(rate, inter, dim)
        z = _inputs(x, rate, quantize, short)
        if fused:
            x = _fused_projection(z, args, table, rate, down, offsets)
            continue
        kernel = _projection(
            rate,
            rows,
            n,
            count,
            offset,
            not gemv,
            not down,
            short,
            False,
            False,
        )
        if gemv:
            x = kernel(
                inputs=[z, *args, table],
                template=[("REPEAT", 1), ("T", x.dtype), ("BATCH", hits)],
                grid=((rows + 15) // 16 * 512, batch, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(batch, hits, rows)],
                output_dtypes=[x.dtype],
            )[0]
        else:
            # Keep unpacking behind the previous projection. Without this
            # dependency MLX can schedule every weight tile in the layer at once.
            # MLX selects a different reduction for a single matrix.
            # Keep singleton tails on the same batched path across arbitrary
            # I/O splits. The padding matrix is zero, never a second decode.
            matrices = max(2, batch)
            w, gains = kernel(
                inputs=[*args, mx.depends(table, z)],
                template=[("T", mx.bfloat16)],
                grid=(_unpack_grid(rows, n, short), batch, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(matrices, rows, n), (matrices, rows)],
                output_dtypes=[mx.bfloat16, mx.float32],
                init_value=0 if batch == 1 else None,
            )
            prod = mx.matmul(z.astype(mx.bfloat16), w.swapaxes(-1, -2))
            x = (prod[:batch].astype(mx.float32) * gains[:batch, None]).astype(x.dtype)
            if not down:
                x = clamped_relu2(x, routed=True)
    return x if x.shape[1] == valid else x[:, :valid]


def _use_fused(hits, streaming):
    if mpp_enabled():
        return True
    # M5 Max crossover on resident weights. With two live SSD buffers
    # the 112-224 row unpack batches also exceed the scratch budget.
    return hits <= (224 if streaming else 96)


def _prefill(
    x,
    records,
    ids,
    rate,
    table,
    inter,
    quantize,
    *,
    offsets=False,
    load=None,
    weights=None,
    slab_sizes=None,
    norm_w=None,
    norm_eps=1e-5,
    latent_box=None,
    packed_workspace=None,
):
    """Bucket whole experts by occupancy, then restore token and router order.

    A loaded group can alias a reusable I/O buffer. Finish each bounded
    batch before requesting another one. The next read runs concurrently.
    When `weights` is provided, accumulate weighted outputs directly into a
    single `(n_tokens, dim)` FP32 tensor per wave (10x smaller peak RAM,
    enabling 16K+ super-window prefill with 4x fewer NVMe sweeps).
    When `slab_sizes` and `norm_w` are provided, release the input latent early
    and emit bit-exact slab-wise RMSNormed outputs directly without allocating
    a full-window BF16 intermediate.
    """
    if latent_box is not None:
        x = latent_box[0]
        latent_box[0] = None
    dim, top = x.shape[-1], ids.shape[-1]
    out_dtype = x.dtype
    flat = np.asarray(ids).reshape(-1)
    experts, counts = np.unique(flat, return_counts=True)
    order = np.argsort(flat, kind="stable")
    bases = counts.cumsum() - counts
    x = x.reshape(-1, dim)
    n_tokens = x.shape[0]
    fused_sum = weights is not None

    mpp = mpp_enabled()
    can_trellis_global = (
        (dim, inter) == (768, 4096)
        and quantize
        and out_dtype == mx.bfloat16
        and (rate in _PERIODS or rate == "mixed" or (mpp and rate == "mxfp4"))
        and (load is not None or not isinstance(records, (dict, list)))
    )
    # Pre-rotate `x` ONCE for all tokens instead of 10x per routed expert copy!
    x_rot = None
    if mpp and can_trellis_global:
        if rate == "mxfp4":
            x_rot = fp8_round_bf16(x)
        else:
            x_rot = quant_rotate768_f16(x, _signs(768, 0), _paley(768))
        mx.eval(x_rot)
        del x
        x = None

    from ..common.metal_ops import apple_silicon_memory_bytes

    total_ram = apple_silicon_memory_bytes()
    n_routes = n_tokens * top
    use_perm_hyb = use_direct_packed = False
    if fused_sum and slab_sizes is not None and norm_w is not None:
        use_perm_hyb, direct = prefill_packing(
            n_tokens, top, dim, inter, norm_eps,
            bf16=out_dtype == mx.bfloat16, mpp=mpp, total_ram=total_ram,
        )
        use_direct_packed = direct and can_trellis_global and rate == "mixed" and not offsets
    hot_unpack_default = "1" if n_tokens >= 24576 else "0"
    use_hot_unpack = (
        mpp
        and can_trellis_global
        and use_perm_hyb
        and rate == "mixed"
        and not offsets
        and os.environ.get("LAMQ_M5_MOE_HOT_UNPACK", hot_unpack_default) != "0"
    )
    hot_thresh = int(os.environ.get("LAMQ_M5_MOE_HOT_THRESH", "768"))
    hot_chunk = 1024
    hot_book16 = table.astype(mx.float16) if use_hot_unpack else None
    hot_shifts = mixed_shifts() if use_hot_unpack else None
    hot_signs4096 = _signs(4096, 0) if use_hot_unpack else None
    use_sram512 = (
        mpp
        and can_trellis_global
        and rate != "mxfp4"
        and os.environ.get("LAMQ_M5_SRAM512", "0") == "1"
    )
    packed_all_direct = None
    out_cursor = 0
    if use_direct_packed:
        from .mpp_kernels import (
            copy_f16_to_packed_bf16,
            mpp_expert_tile_packed,
        )

        packed_all_direct = packed_workspace
        if packed_all_direct is None:
            packed_all_direct = mx.empty((n_routes, dim), mx.bfloat16)
        elif packed_all_direct.shape != (n_routes, dim) or packed_all_direct.dtype != mx.bfloat16:
            raise ValueError("expected a BF16 packed workspace with one row per route")
        mx.eval(packed_all_direct)
    acc = mx.zeros((n_tokens, dim), mx.float32) if (fused_sum and not use_perm_hyb) else None
    w_flat = (
        weights.astype(mx.float32).reshape(-1)
        if (fused_sum and not use_perm_hyb)
        else None
    )
    if load is None:
        sources = [(np.arange(len(experts)), records, experts)]
    else:
        sources = load(experts, counts)
    outputs, restore = [], []
    for subset, bank, refs in sources:
        trellis = can_trellis_global and not isinstance(bank, (dict, list))
        src_x = x_rot if (trellis and x_rot is not None) else x
        pre_rot = trellis and (x_rot is not None)
        sizes = counts[subset]
        starts = bases[subset]
        # Hot-expert fast path: unpack W1/W2 ONCE via 8 KiB SRAM tg_lut[4096] and run native
        # 19 TFLOP/s FP16 NAX mx.matmul with zero padding across exact token counts >= hot_thresh.
        prev_hot = None
        if (
            use_hot_unpack
            and trellis
            and pre_rot
            and isinstance(bank, tuple)
            and len(bank) >= 3
            and len(sizes) > 0
            and int(sizes.max()) >= hot_thresh
        ):
            from .mpp_kernels import (
                mpp_moe_unpack_w1_f16,
                mpp_moe_unpack_w2_f16,
                mpp_relu2_quant_hadamard4096_f16_2d,
            )

            hot_mask = sizes >= hot_thresh
            slab_b, blocks_b, rates_b = bank[0], bank[1], bank[2]
            for li in np.flatnonzero(hot_mask):
                h_cnt = int(sizes[li])
                st_i = int(starts[li])
                sl = order[st_i : st_i + h_cnt].astype(np.int32)
                e_arr = mx.array([int(refs[li])], mx.uint32)
                w1 = mpp_moe_unpack_w1_f16(
                    slab_b, blocks_b, rates_b, hot_shifts, e_arr, hot_book16
                )
                w2 = mpp_moe_unpack_w2_f16(
                    slab_b, blocks_b, rates_b, hot_shifts, e_arr, hot_book16
                )
                for s0 in range(0, h_cnt, hot_chunk):
                    s1 = min(s0 + hot_chunk, h_cnt)
                    sl_c = sl[s0:s1]
                    xe = src_x[mx.array(sl_c // top, mx.int32)]
                    p1 = mx.matmul(xe, w1.T)
                    z2 = mpp_relu2_quant_hadamard4096_f16_2d(p1, hot_signs4096)
                    if use_direct_packed:
                        o_f16 = mx.matmul(z2, w2.T)
                        done_h = copy_f16_to_packed_bf16(
                            o_f16, packed_all_direct, out_cursor
                        )
                        out_cursor += s1 - s0
                        mx.async_eval(done_h)
                        if prev_hot is not None:
                            mx.eval(prev_hot)
                        prev_hot = done_h
                        restore.append(sl_c)
                    else:
                        o = mx.matmul(z2, w2.T).astype(mx.bfloat16)
                        mx.async_eval(o)
                        if prev_hot is not None:
                            mx.eval(prev_hot)
                        prev_hot = o
                        outputs.append(o)
                        restore.append(sl_c)
                del w1, w2
            cold_mask = ~hot_mask
            if not bool(cold_mask.any()):
                if prev_hot is not None:
                    mx.eval(prev_hot)
                    prev_hot = None
                del bank
                continue
            subset = subset[cold_mask]
            refs = refs[cold_mask]
            sizes = counts[subset]
            starts = bases[subset]
        # Split remaining experts: peel exact full 512-token chunks when SRAM unpack-once is eligible,
        # and keep remaining >256 tails in <=256 chunks so peak activations stay bounded.
        indices = np.arange(len(subset))
        if trellis and sizes.max() > 256:
            if use_sram512 and sizes.max() >= 512:
                idx_list, st_list, sz_list = [], [], []
                for li in range(len(subset)):
                    rem = int(sizes[li])
                    cur = int(starts[li])
                    while rem >= 512:
                        idx_list.append(li)
                        st_list.append(cur)
                        sz_list.append(512)
                        cur += 512
                        rem -= 512
                    while rem > 256:
                        idx_list.append(li)
                        st_list.append(cur)
                        sz_list.append(256)
                        cur += 256
                        rem -= 256
                    if rem > 0:
                        idx_list.append(li)
                        st_list.append(cur)
                        sz_list.append(rem)
                indices = np.asarray(idx_list, dtype=np.intp)
                starts = np.asarray(st_list, dtype=np.intp)
                sizes = np.asarray(sz_list, dtype=np.intp)
            else:
                repeat = (sizes + 255) // 256
                indices = np.repeat(indices, repeat)
                offset = 256 * (
                    np.arange(len(indices)) - (repeat.cumsum() - repeat)[indices]
                )
                starts = starts[indices] + offset
                sizes = np.minimum(sizes[indices] - offset, 256)
        by_count = np.argsort(-sizes)
        start = 0
        buf_outputs = []
        buf_slots = []
        buf_act_bytes = 0
        prev_acc = None
        prev_perm_bufs = [prev_hot] if prev_hot is not None else None
        while start < len(indices):
            high = int(sizes[by_count[start]])
            if trellis and mpp:
                if use_sram512 and high == 512:
                    hits, floor = 512, 512
                elif high <= 16:
                    hits, floor = 16, 1
                elif high <= 32:
                    hits, floor = 32, 17
                elif high <= 64:
                    hits, floor = 64, 33
                else:
                    hits = ((high + 63) // 64) * 64
                    floor = hits - 63
            else:
                step = 8 if high <= 64 else 16 if high <= 256 else 32
                hits = (high + step - 1) // step * step
                floor = max(1, hits - step + 1)
            fused = trellis and _use_fused(hits, load is not None)
            gemv = not trellis and high <= 8
            if gemv and high <= 4:
                hits = 4
            # Bound live intermediate activations and both decoded matrices.
            # On MPP + PERM_HYB, 8 MiB keeps W1/W2 intermediates (y1+z2) inside Apple Silicon SLC.
            budget = (
                8
                if (fused and mpp and use_perm_hyb)
                else 32
                if (fused and slab_sizes is not None)
                else 40
                if fused
                else 12
                if load is not None
                else 16
            )
            limit = max(1, (budget << 20) // (hits * inter * 4))
            if use_sram512 and hits == 512:
                limit = 4 if total_ram <= (28 << 30) else 8
            if not fused and not gemv:
                limit = min(limit, max(1, (96 << 20) // (4 * dim * inter)))
            if isinstance(bank, (dict, list)):
                limit = min(limit, 16)
            end = min(start + limit, len(indices))
            while sizes[by_count[end - 1]] < floor:
                end -= 1
            group = by_count[start:end]
            pick = indices[group]
            if rate == "mixed" and mpp and isinstance(bank, tuple) and len(bank) >= 3 and len(group) > 1:
                r_arr = np.asarray(bank[2])
                r_ord = np.argsort(r_arr[refs[pick]], kind="stable")
                group = group[r_ord]
                pick = pick[r_ord]
            pos = np.arange(hits)[None, :]
            valid = pos < sizes[group, None]
            slots = order[starts[group, None] + np.where(valid, pos, 0)].astype(
                np.int32
            )
            data = bank
            if isinstance(bank, (dict, list)):
                data = [bank[int(e)] for e in refs[pick]]
                lookup = None
            else:
                lookup = mx.array(refs[pick], mx.uint64 if offsets else mx.uint32)
            tokens = mx.array(slots // top)
            if use_direct_packed and trellis and not gemv and lookup is not None:
                g_lens = sizes[group].astype(np.uint32)
                g_offs = np.empty(len(group), dtype=np.uint32)
                g_offs[0] = out_cursor
                if len(group) > 1:
                    g_offs[1:] = out_cursor + np.cumsum(g_lens[:-1], dtype=np.uint32)
                out_cursor += int(g_lens.sum())
                packed = mpp_expert_tile_packed(
                    src_x[tokens],
                    data,
                    lookup,
                    rate,
                    table,
                    inter,
                    quantize,
                    offsets,
                    packed_all_direct,
                    mx.array(g_offs, mx.uint32),
                    mx.array(g_lens, mx.uint32),
                    mixed_shifts_fn=mixed_shifts,
                    inputs_fn=_inputs,
                    signs_fn=_signs,
                    paley_fn=_paley,
                    pre_rotated=pre_rot,
                )
                vslots = (
                    slots.reshape(-1)
                    if int(sizes[group].min()) == hits
                    else slots[valid]
                )
            elif use_sram512 and hits == 512 and len(group) >= 2 and lookup is not None and pre_rot:
                out = mpp_expert_tile_sram512(
                    src_x[tokens],
                    data,
                    lookup,
                    rate,
                    table,
                    inter,
                    offsets,
                    mixed_shifts_fn=mixed_shifts,
                    signs_fn=_signs,
                )
                # All 512 slots are valid (floor == 512), so skip flatnonzero gather!
                packed = out.reshape(-1, dim)
                vslots = slots.reshape(-1)
            else:
                out = _expert_tile(
                    src_x[tokens],
                    data,
                    lookup,
                    rate,
                    table,
                    inter,
                    quantize,
                    offsets,
                    gemv,
                    fused=fused,
                    pre_rotated=pre_rot,
                )
                if int(sizes[group].min()) == hits:
                    packed = out.reshape(-1, dim)
                    vslots = slots.reshape(-1)
                else:
                    valid_rows = mx.array(np.flatnonzero(valid), mx.int32)
                    packed = out.reshape(-1, dim)[valid_rows]
                    vslots = slots[valid]
            buf_act_bytes += len(group) * hits * inter * 4
            act_cap = (
                (8 << 20)
                if (fused and mpp and use_perm_hyb)
                else (32 << 20)
                if load is not None
                else (64 << 20)
            )
            # Always decouple `mx.eval(*buf_outputs)` from `acc` so expert GEMMs run parallel
            # without serializing on `acc.at[].add` inside the group loop!
            buf_outputs.append(packed)
            if use_perm_hyb or not fused_sum:
                restore.append(vslots)
            else:
                buf_slots.append(vslots)
            if buf_act_bytes >= act_cap:
                if fused_sum and not use_perm_hyb:
                    cat_p = buf_outputs[0] if len(buf_outputs) == 1 else mx.concatenate(buf_outputs, axis=0)
                    cat_s = buf_slots[0] if len(buf_slots) == 1 else np.concatenate(buf_slots)
                    tok_idx = mx.array(cat_s // top, mx.int32)
                    w_sel = w_flat[mx.array(cat_s, mx.int32)]
                    acc = acc.at[tok_idx].add(cat_p.astype(mx.float32) * w_sel[:, None])
                    mx.eval(acc)
                    prev_acc = None
                    del cat_p, cat_s, tok_idx, w_sel
                    buf_outputs, buf_slots = [], []
                elif use_perm_hyb:
                    mx.async_eval(*buf_outputs)
                    if prev_perm_bufs is not None:
                        mx.eval(*prev_perm_bufs)
                    prev_perm_bufs = buf_outputs
                    if not use_direct_packed:
                        outputs.extend(buf_outputs)
                    buf_outputs = []
                else:
                    mx.eval(*buf_outputs)
                    outputs.extend(buf_outputs)
                    buf_outputs = []
                buf_act_bytes = 0
            start = end
        if buf_outputs:
            if fused_sum and not use_perm_hyb:
                cat_p = buf_outputs[0] if len(buf_outputs) == 1 else mx.concatenate(buf_outputs, axis=0)
                cat_s = buf_slots[0] if len(buf_slots) == 1 else np.concatenate(buf_slots)
                tok_idx = mx.array(cat_s // top, mx.int32)
                w_sel = w_flat[mx.array(cat_s, mx.int32)]
                acc = acc.at[tok_idx].add(cat_p.astype(mx.float32) * w_sel[:, None])
                mx.eval(acc)
                prev_acc = None
                del cat_p, cat_s, tok_idx, w_sel
            else:
                mx.async_eval(*buf_outputs)
                if prev_perm_bufs is not None:
                    mx.eval(*prev_perm_bufs)
                    prev_perm_bufs = None
                mx.eval(*buf_outputs)
                if not use_direct_packed:
                    outputs.extend(buf_outputs)
            buf_outputs, buf_slots = [], []
        elif prev_acc is not None:
            mx.eval(prev_acc)
            prev_acc = None
        elif prev_perm_bufs is not None:
            mx.eval(*prev_perm_bufs)
            prev_perm_bufs = None
        # Release the last streaming slab before allocating the unsorted output.
        del bank, data
    if x_rot is not None:
        del x_rot
    if use_perm_hyb:
        # O(N) inverse permutation (zero argsort!) + single fused gather-sum-RMSNorm kernel!
        restore_all = restore[0] if len(restore) == 1 else np.concatenate(restore)
        inv_np = np.empty(n_routes, dtype=np.int32)
        inv_np[restore_all] = np.arange(n_routes, dtype=np.int32)
        del restore, restore_all
        inv_perm = mx.array(inv_np.reshape(n_tokens, top), mx.int32)
        del inv_np
        if use_direct_packed:
            packed_all = packed_all_direct
            packed_all_direct = None
        else:
            packed_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)
        del outputs
        if slab_sizes is not None and norm_w is not None:
            z_full = weighted_sum_rmsnorm_perm(
                packed_all, inv_perm, weights.reshape(n_tokens, top), norm_w
            ).reshape(n_tokens, dim)
            if packed_workspace is None:
                # Drop transient packed_all early to avoid overlapping with z_slabs.
                mx.eval(z_full)
                del packed_all, inv_perm
            z_slabs = []
            pos0 = 0
            for m_len in slab_sizes:
                z_slabs.append(mx.contiguous(z_full[pos0 : pos0 + m_len][None]))
                pos0 += m_len
            # Single completion boundary: finishes every gather before workspace reuse.
            mx.eval(*z_slabs)
            del z_full
            return z_slabs
        res = weighted_sum_rmsnorm_perm(packed_all, inv_perm, weights, None)
        mx.eval(res)
        del packed_all, inv_perm
        return res.reshape(*ids.shape[:-1], dim)
    if fused_sum:
        if slab_sizes is not None and norm_w is not None:
            mx.eval(acc)
            # Release latent input & weights before materializing normalized output slabs.
            del x, w_flat
            nw_f32 = norm_w.astype(mx.float32)
            z_slabs = []
            pos0 = 0
            for m_len in slab_sizes:
                val_sl = acc[pos0 : pos0 + m_len][None].astype(out_dtype)
                z_sl = mx.fast.rms_norm(
                    val_sl.astype(mx.float32), nw_f32, norm_eps
                ).astype(out_dtype)
                mx.eval(z_sl)
                z_slabs.append(z_sl)
                pos0 += m_len
            del acc
            return z_slabs
        return acc.astype(out_dtype).reshape(*ids.shape[:-1], dim)
    restore_all = restore[0] if len(restore) == 1 else np.concatenate(restore)
    inv_np = np.empty(len(restore_all), dtype=np.int32)
    inv_np[restore_all] = np.arange(len(restore_all), dtype=np.int32)
    return mx.concatenate(outputs)[mx.array(inv_np, mx.int32)].reshape(*ids.shape, dim)


@lru_cache(None)
def _route_groups():
    # Four one-based route indices fit in one word. Only the first route
    # for an expert runs the two projections. No readback during mx.compile.
    return mx.fast.metal_kernel(
        name="nano_route_groups",
        input_names=["ids"],
        output_names=["groups"],
        source="""
            uint i = thread_position_in_grid.x;
            uint earlier = 0;
            for (uint j=0; j<i; ++j) earlier += ids[i] == ids[j];
            uint word = 0;
            if (!(earlier % 4)) {
                uint shift = 0;
                for (uint j=i; j<R && shift<32; ++j) {
                    if (ids[i] == ids[j]) {
                        word |= (j+1) << shift;
                        shift += 8;
                    }
                }
            }
            groups[i] = word;
        """,
    )


def _groups(ids):
    return _route_groups()(
        inputs=[ids],
        template=[("R", ids.size)],
        grid=(ids.size, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(ids.size,)],
        output_dtypes=[mx.uint32],
    )[0]


def mixed_pair_tables(books):
    """Build 32 KiB Cartesian-quotient De Bruijn fiber-bundle LUT (`fiber32_k2`).

    When rates 3..6 (`rtr1p75`, `rtr2`, `rtr2p25`, `rtr2p5`) share one identical
    4096-entry FP16 codebook (true for Mistral-5-Nano-24GB), returns a single
    `(1, 4096, 4)` FP16 tensor (`32 KiB`, 4x smaller than paired `pair3+pair4`).
    Otherwise returns `(4, 4096, 4)` FP16 (`32 KiB` per rate).
    """
    b_np = np.asarray(books.astype(mx.float16), dtype=np.float16)
    b_u16 = b_np.view(np.uint16)
    shared = (
        b_u16.shape[0] >= 7
        and np.array_equal(b_u16[3], b_u16[4])
        and np.array_equal(b_u16[3], b_u16[5])
        and np.array_equal(b_u16[3], b_u16[6])
    )
    v = np.arange(4096, dtype=np.int32)
    rates_idx = (3,) if shared else (3, 4, 5, 6)
    tables = [
        np.stack(
            [
                b_np[r, v >> 1],
                b_np[r, 2048 | (v >> 1)],
                b_np[r, (2 * v) & 4095],
                b_np[r, (2 * v + 1) & 4095],
            ],
            axis=-1,
        )
        for r in rates_idx
    ]
    return mx.array(np.stack(tables, axis=0))


@lru_cache(None)
def _mixed_half_gemv(
    rows, n, down, activate, streaming, grouped, sg, rps, shared_lut=True
):
    """SIMD-shuffled register-hoisted fiber32_k2 + phase-shifted periodic GEMV for mixed-rate MoE decode."""
    start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
    clamp = (
        """
        float z = float(T(16.0f * tanh(clamp(float(T(sum))/16.f, -10.f, 10.f))));
        sum = max(z, 0.0f) * max(z, 0.0f);
    """
        if activate
        else ""
    )
    mask_zero = "if (!col) bits &= (1u<<width)-1u;" if (n % 128) else ""
    r3_stride = (n * 14 + 255) // 256
    r3_start = n * ((rows * 14 + 255) // 256) + n // 2 if down else 0
    r4_stride = (n * 16 + 255) // 256
    r4_start = n * ((rows * 16 + 255) // 256) + n // 2 if down else 0
    r5_stride = (n * 18 + 255) // 256
    r5_start = n * ((rows * 18 + 255) // 256) + n // 2 if down else 0
    r6_stride = (n * 20 + 255) // 256
    r6_start = n * ((rows * 20 + 255) // 256) + n // 2 if down else 0

    def rate_body_even(stride_c, start_c, bit_w, sh0, sh1, sh2):
        if n == 768:
            b0, b1, b2 = 95 * bit_w, 63 * bit_w, 31 * bit_w
            tail_c = stride_c - 32
            single_blk = f"""
                auto vh0 = reinterpret_cast<const device half4*>(x + mk0 * 768u + lane * 8u);
                auto vh1 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 32u) * 8u);
                auto vh2 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 64u) * 8u);
                float4 x0a = float4(vh0[0]), x0b = float4(vh0[1]);
                float4 x1a = float4(vh1[0]), x1b = float4(vh1[1]);
                float4 x2a = float4(vh2[0]), x2b = float4(vh2[1]);
                uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
                uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
                uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sc = float(scale[row]);
                    if (sc == 0.0f) {{
                        if (!lane) out[idx0 * M + row] = T(0);
                        continue;
                    }}
                    auto row_data = raw + row * {stride_c}u;
                    uint w_lo = row_data[lane];
                    uint w_hi = (lane < {tail_c}u) ? row_data[32u + lane] : 0u;
                    auto get_w = [&](uint idx) {{
                        return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                           : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                    }};
                    uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                    uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                    uint bits2 = (get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u);
                    half2 p0a=get_pair(bits0>>{sh0}u), p0b=get_pair(bits0>>{sh1}u), p0c=get_pair(bits0>>{sh2}u), p0d=get_pair(bits0);
                    half2 p1a=get_pair(bits1>>{sh0}u), p1b=get_pair(bits1>>{sh1}u), p1c=get_pair(bits1>>{sh2}u), p1d=get_pair(bits1);
                    half2 p2a=get_pair(bits2>>{sh0}u), p2b=get_pair(bits2>>{sh1}u), p2c=get_pair(bits2>>{sh2}u), p2d=get_pair(bits2);
                    float acc = dot(x0a, float4(p0a.x,p0a.y,p0b.x,p0b.y)) + dot(x0b, float4(p0c.x,p0c.y,p0d.x,p0d.y))
                              + dot(x1a, float4(p1a.x,p1a.y,p1b.x,p1b.y)) + dot(x1b, float4(p1c.x,p1c.y,p1d.x,p1d.y))
                              + dot(x2a, float4(p2a.x,p2a.y,p2b.x,p2b.y)) + dot(x2b, float4(p2c.x,p2c.y,p2d.x,p2d.y));
                    float sum = simd_sum(acc) * sc;
                    if (!lane) {{
                        {clamp}
                        out[idx0 * M + row] = T(sum);
                    }}
                }}
            """
            if not grouped:
                return f"""
                auto raw = base_slab + {start_c}u;
                auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
                {single_blk}
                return;
                """
            cnt2_blk = f"""
                if ((group >> 16u) == 0u) {{
                    uint idx1 = ((group >> 8u) & 255u) - 1u;
                    uint mk1 = idx1 / REPEAT;
                    auto v00 = reinterpret_cast<const device half4*>(x + mk0 * 768u + lane * 8u);
                    auto v01 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 32u) * 8u);
                    auto v02 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 64u) * 8u);
                    auto v10 = reinterpret_cast<const device half4*>(x + mk1 * 768u + lane * 8u);
                    auto v11 = reinterpret_cast<const device half4*>(x + mk1 * 768u + (lane + 32u) * 8u);
                    auto v12 = reinterpret_cast<const device half4*>(x + mk1 * 768u + (lane + 64u) * 8u);
                    half4 a0a=v00[0], a0b=v00[1], a1a=v01[0], a1b=v01[1], a2a=v02[0], a2b=v02[1];
                    half4 b0a=v10[0], b0b=v10[1], b1a=v11[0], b1b=v11[1], b2a=v12[0], b2b=v12[1];
                    uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
                    uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
                    uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
                    #pragma unroll
                    for (uint ri = 0; ri < RPS; ++ri) {{
                        uint row = base_row + ri;
                        if (row >= M) break;
                        float sc = float(scale[row]);
                        if (sc == 0.0f) {{
                            if (!lane) {{
                                out[idx0 * M + row] = T(0);
                                out[idx1 * M + row] = T(0);
                            }}
                            continue;
                        }}
                        auto row_data = raw + row * {stride_c}u;
                        uint w_lo = row_data[lane];
                        uint w_hi = (lane < {tail_c}u) ? row_data[32u + lane] : 0u;
                        auto get_w = [&](uint idx) {{
                            return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                               : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                        }};
                        uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                        uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                        uint bits2 = (get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u);
                        half2 p0a=get_pair(bits0>>{sh0}u), p0b=get_pair(bits0>>{sh1}u), p0c=get_pair(bits0>>{sh2}u), p0d=get_pair(bits0);
                        half2 p1a=get_pair(bits1>>{sh0}u), p1b=get_pair(bits1>>{sh1}u), p1c=get_pair(bits1>>{sh2}u), p1d=get_pair(bits1);
                        half2 p2a=get_pair(bits2>>{sh0}u), p2b=get_pair(bits2>>{sh1}u), p2c=get_pair(bits2>>{sh2}u), p2d=get_pair(bits2);
                        float4 w00=float4(p0a.x,p0a.y,p0b.x,p0b.y), w01=float4(p0c.x,p0c.y,p0d.x,p0d.y);
                        float4 w10=float4(p1a.x,p1a.y,p1b.x,p1b.y), w11=float4(p1c.x,p1c.y,p1d.x,p1d.y);
                        float4 w20=float4(p2a.x,p2a.y,p2b.x,p2b.y), w21=float4(p2c.x,p2c.y,p2d.x,p2d.y);
                        float s_0 = dot(float4(a0a),w00)+dot(float4(a0b),w01)+dot(float4(a1a),w10)+dot(float4(a1b),w11)+dot(float4(a2a),w20)+dot(float4(a2b),w21);
                        float s_1 = dot(float4(b0a),w00)+dot(float4(b0b),w01)+dot(float4(b1a),w10)+dot(float4(b1b),w11)+dot(float4(b2a),w20)+dot(float4(b2b),w21);
                        float sum = simd_sum(s_0) * sc;
                        if (!lane) {{ {clamp} out[idx0 * M + row] = T(sum); }}
                        sum = simd_sum(s_1) * sc;
                        if (!lane) {{ {clamp} out[idx1 * M + row] = T(sum); }}
                    }}
                    return;
                }}
            """
            multi_blk = f"""
                uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
                uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
                uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sc = float(scale[row]);
                    if (sc == 0.0f) {{
                        if (!lane) {{
                            #pragma unroll
                            for (uint t = 0; t < B; ++t) {{
                                if (!(group >> (8*t))) break;
                                out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(0);
                            }}
                        }}
                        continue;
                    }}
                    auto row_data = raw + row * {stride_c}u;
                    uint w_lo = row_data[lane];
                    uint w_hi = (lane < {tail_c}u) ? row_data[32u + lane] : 0u;
                    auto get_w = [&](uint idx) {{
                        return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                           : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                    }};
                    uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                    uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                    uint bits2 = (get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u);
                    float acc[B] = {{0}};
                    {{
                        half2 pa=get_pair(bits0>>{sh0}u), pb=get_pair(bits0>>{sh1}u), pc=get_pair(bits0>>{sh2}u), pd=get_pair(bits0);
                        float4 w0=float4(pa.x,pa.y,pb.x,pb.y), w1=float4(pc.x,pc.y,pd.x,pd.y);
                        #pragma unroll
                        for (uint t = 0; t < B; ++t) {{
                            if (!(group >> (8*t))) break;
                            auto vh = reinterpret_cast<const device half4*>(x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * 768u + lane * 8u);
                            acc[t] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                        }}
                    }}
                    {{
                        half2 pa=get_pair(bits1>>{sh0}u), pb=get_pair(bits1>>{sh1}u), pc=get_pair(bits1>>{sh2}u), pd=get_pair(bits1);
                        float4 w0=float4(pa.x,pa.y,pb.x,pb.y), w1=float4(pc.x,pc.y,pd.x,pd.y);
                        #pragma unroll
                        for (uint t = 0; t < B; ++t) {{
                            if (!(group >> (8*t))) break;
                            auto vh = reinterpret_cast<const device half4*>(x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * 768u + (lane + 32u) * 8u);
                            acc[t] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                        }}
                    }}
                    {{
                        half2 pa=get_pair(bits2>>{sh0}u), pb=get_pair(bits2>>{sh1}u), pc=get_pair(bits2>>{sh2}u), pd=get_pair(bits2);
                        float4 w0=float4(pa.x,pa.y,pb.x,pb.y), w1=float4(pc.x,pc.y,pd.x,pd.y);
                        #pragma unroll
                        for (uint t = 0; t < B; ++t) {{
                            if (!(group >> (8*t))) break;
                            auto vh = reinterpret_cast<const device half4*>(x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * 768u + (lane + 64u) * 8u);
                            acc[t] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                        }}
                    }}
                    #pragma unroll
                    for (uint t = 0; t < B; ++t) {{
                        if (!(group >> (8*t))) break;
                        float sum = simd_sum(acc[t]) * sc;
                        if (!lane) {{
                            {clamp}
                            out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(sum);
                        }}
                    }}
                }}
            """
            return f"""
                auto raw = base_slab + {start_c}u;
                auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
                if (single) {{
                    {single_blk}
                    return;
                }}
                {cnt2_blk}
                {multi_blk}
                return;
            """
        w_span = (32 * bit_w + 31) // 32 + 2
        single_blk = f"""
            float acc[RPS] = {{0}};
            for (uint col = lane * 8u; col < N; col += 256u) {{
                auto vh = reinterpret_cast<const device half4*>(x + mk0 * N + col);
                float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                uint bit_min = {n // 8 - 1}u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                uint w_base = bit_min >> 5u;
                uint bit = {n // 8 - 1}u * {bit_w}u - (col >> 3u) * {bit_w}u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    auto row_data = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? row_data[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    half2 q0 = get_pair(bits >> {sh0}u);
                    half2 q1 = get_pair(bits >> {sh1}u);
                    half2 q2 = get_pair(bits >> {sh2}u);
                    half2 q3 = get_pair(bits);
                    acc[ri] += dot(x0, float4(q0.x, q0.y, q1.x, q1.y))
                             + dot(x1, float4(q2.x, q2.y, q3.x, q3.y));
                }}
            }}
            #pragma unroll
            for (uint ri = 0; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                float sum = simd_sum(acc[ri]) * float(scale[row]);
                if (!lane) {{
                    {clamp}
                    out[idx0 * M + row] = T(sum);
                }}
            }}
        """
        if not grouped:
            return f"""
            auto raw = base_slab + {start_c}u;
            auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
            {single_blk}
            return;
            """
        cnt2_blk = f"""
            if ((group >> 16u) == 0u) {{
                uint idx1 = ((group >> 8u) & 255u) - 1u;
                uint mk1 = idx1 / REPEAT;
                float acc0[RPS] = {{0}}, acc1[RPS] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    auto va = reinterpret_cast<const device half4*>(x + mk0 * N + col);
                    auto vb = reinterpret_cast<const device half4*>(x + mk1 * N + col);
                    float4 a0 = float4(va[0]), a1 = float4(va[1]), b0 = float4(vb[0]), b1 = float4(vb[1]);
                    uint bit_min = {n // 8 - 1}u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                    uint w_base = bit_min >> 5u;
                    uint bit = {n // 8 - 1}u * {bit_w}u - (col >> 3u) * {bit_w}u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    #pragma unroll
                    for (uint ri = 0; ri < RPS; ++ri) {{
                        uint row = base_row + ri;
                        if (row >= M) break;
                        auto row_data = raw + row * {stride_c}u;
                        uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? row_data[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, ushort(j_rel));
                        uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        half2 q0 = get_pair(bits >> {sh0}u);
                        half2 q1 = get_pair(bits >> {sh1}u);
                        half2 q2 = get_pair(bits >> {sh2}u);
                        half2 q3 = get_pair(bits);
                        float4 w0 = float4(q0.x, q0.y, q1.x, q1.y);
                        float4 w1 = float4(q2.x, q2.y, q3.x, q3.y);
                        acc0[ri] += dot(a0, w0) + dot(a1, w1);
                        acc1[ri] += dot(b0, w0) + dot(b1, w1);
                    }}
                }}
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sc = float(scale[row]);
                    float sum = simd_sum(acc0[ri]) * sc;
                    if (!lane) {{ {clamp} out[idx0 * M + row] = T(sum); }}
                    sum = simd_sum(acc1[ri]) * sc;
                    if (!lane) {{ {clamp} out[idx1 * M + row] = T(sum); }}
                }}
                return;
            }}
        """
        multi_blk = f"""
            #pragma unroll
            for (uint ri = 0; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                auto row_data = raw + row * {stride_c}u;
                float acc[B] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    uint bit_min = {n // 8 - 1}u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                    uint w_base = bit_min >> 5u;
                    uint bit = {n // 8 - 1}u * {bit_w}u - (col >> 3u) * {bit_w}u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? row_data[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    half2 q0 = get_pair(bits >> {sh0}u);
                    half2 q1 = get_pair(bits >> {sh1}u);
                    half2 q2 = get_pair(bits >> {sh2}u);
                    half2 q3 = get_pair(bits);
                    float4 w0 = float4(q0.x, q0.y, q1.x, q1.y);
                    float4 w1 = float4(q2.x, q2.y, q3.x, q3.y);
                    #pragma unroll
                    for (uint t = 0; t < B; ++t) {{
                        if (!(group >> (8*t))) break;
                        auto vh = reinterpret_cast<const device half4*>(
                            x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * N + col
                        );
                        acc[t] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                    }}
                }}
                float sc = float(scale[row]);
                #pragma unroll
                for (uint t = 0; t < B; ++t) {{
                    if (!(group >> (8*t))) break;
                    float sum = simd_sum(acc[t]) * sc;
                    if (!lane) {{
                        {clamp}
                        out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(sum);
                    }}
                }}
            }}
        """
        return f"""
            auto raw = base_slab + {start_c}u;
            auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
            if (single) {{
                {single_blk}
                return;
            }}
            {cnt2_blk}
            {multi_blk}
            return;
        """

    def rate_body_odd(stride_c, start_c, bit_w, sh_a, sh_b, sh_c, s0_shift):
        """Phase-shifted (+1 weight) periodic De Bruijn matching for rtr2p25 & rtr2p5."""
        if n == 768:
            b0, b1, b2 = 95 * bit_w - 2, 63 * bit_w - 2, 31 * bit_w - 2
            tail_c = stride_c - 32
            single_blk = f"""
                auto xp = x + mk0 * 768u;
                uint c0 = lane * 8u + 1u, c1 = (lane + 32u) * 8u + 1u, c2 = (lane + 64u) * 8u + 1u;
                float4 x0a = float4(xp[c0], xp[c0+1u], xp[c0+2u], xp[c0+3u]);
                float4 x0b = float4(xp[c0+4u], xp[c0+5u], xp[c0+6u], xp[c0+7u]);
                float4 x1a = float4(xp[c1], xp[c1+1u], xp[c1+2u], xp[c1+3u]);
                float4 x1b = float4(xp[c1+4u], xp[c1+5u], xp[c1+6u], xp[c1+7u]);
                float4 x2a = float4(xp[c2], xp[c2+1u], xp[c2+2u], xp[c2+3u]);
                float4 x2b = float4(xp[c2+4u], xp[c2+5u], xp[c2+6u], (lane < 31u) ? float(xp[c2+7u]) : 0.0f);
                float x_first = float(xp[0u]);
                uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
                uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
                uint b2 = (lane < 31u) ? ({b2}u - lane * {bit_w}u) : 0u;
                uint j2 = b2 >> 5u, o2 = b2 & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sc = float(scale[row]);
                    if (sc == 0.0f) {{
                        if (!lane) out[idx0 * M + row] = T(0);
                        continue;
                    }}
                    auto row_data = raw + row * {stride_c}u;
                    uint w_lo = row_data[lane];
                    uint w_hi = (lane < {tail_c}u) ? row_data[32u + lane] : 0u;
                    auto get_w = [&](uint idx) {{
                        return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                           : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                    }};
                    uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                    uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                    uint bits2 = (lane < 31u)
                        ? ((get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u))
                        : (simd_shuffle(w_lo, 0u) << 2u);
                    half2 p0a=get_pair(bits0>>{sh_a}u), p0b=get_pair(bits0>>{sh_b}u), p0c=get_pair(bits0>>{sh_c}u), p0d=get_pair(bits0);
                    half2 p1a=get_pair(bits1>>{sh_a}u), p1b=get_pair(bits1>>{sh_b}u), p1c=get_pair(bits1>>{sh_c}u), p1d=get_pair(bits1);
                    half2 p2a=get_pair(bits2>>{sh_a}u), p2b=get_pair(bits2>>{sh_b}u), p2c=get_pair(bits2>>{sh_c}u), p2d=get_pair(bits2);
                    float acc = dot(x0a, float4(p0a.x,p0a.y,p0b.x,p0b.y)) + dot(x0b, float4(p0c.x,p0c.y,p0d.x,p0d.y))
                              + dot(x1a, float4(p1a.x,p1a.y,p1b.x,p1b.y)) + dot(x1b, float4(p1c.x,p1c.y,p1d.x,p1d.y))
                              + dot(x2a, float4(p2a.x,p2a.y,p2b.x,p2b.y)) + dot(x2b, float4(p2c.x,p2c.y,p2d.x,p2d.y));
                    if (!lane) acc += x_first * float(lut_b[(bits0 >> {s0_shift}u) & 4095u]);
                    float sum = simd_sum(acc) * sc;
                    if (!lane) {{
                        {clamp}
                        out[idx0 * M + row] = T(sum);
                    }}
                }}
            """
            if not grouped:
                return f"""
                auto raw = base_slab + {start_c}u;
                auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
                auto lut_b = book + 4096u * r;
                {single_blk}
                return;
                """
            multi_blk = f"""
                uint c0 = lane * 8u + 1u, c1 = (lane + 32u) * 8u + 1u, c2 = (lane + 64u) * 8u + 1u;
                uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
                uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
                uint b2 = (lane < 31u) ? ({b2}u - lane * {bit_w}u) : 0u;
                uint j2 = b2 >> 5u, o2 = b2 & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sc = float(scale[row]);
                    if (sc == 0.0f) {{
                        if (!lane) {{
                            #pragma unroll
                            for (uint t = 0; t < B; ++t) {{
                                if (!(group >> (8*t))) break;
                                out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(0);
                            }}
                        }}
                        continue;
                    }}
                    auto row_data = raw + row * {stride_c}u;
                    uint w_lo = row_data[lane];
                    uint w_hi = (lane < {tail_c}u) ? row_data[32u + lane] : 0u;
                    auto get_w = [&](uint idx) {{
                        return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                           : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                    }};
                    uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                    uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                    uint bits2 = (lane < 31u)
                        ? ((get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u))
                        : (simd_shuffle(w_lo, 0u) << 2u);
                    half2 p0a=get_pair(bits0>>{sh_a}u), p0b=get_pair(bits0>>{sh_b}u), p0c=get_pair(bits0>>{sh_c}u), p0d=get_pair(bits0);
                    half2 p1a=get_pair(bits1>>{sh_a}u), p1b=get_pair(bits1>>{sh_b}u), p1c=get_pair(bits1>>{sh_c}u), p1d=get_pair(bits1);
                    half2 p2a=get_pair(bits2>>{sh_a}u), p2b=get_pair(bits2>>{sh_b}u), p2c=get_pair(bits2>>{sh_c}u), p2d=get_pair(bits2);
                    float4 w00=float4(p0a.x,p0a.y,p0b.x,p0b.y), w01=float4(p0c.x,p0c.y,p0d.x,p0d.y);
                    float4 w10=float4(p1a.x,p1a.y,p1b.x,p1b.y), w11=float4(p1c.x,p1c.y,p1d.x,p1d.y);
                    float4 w20=float4(p2a.x,p2a.y,p2b.x,p2b.y), w21=float4(p2c.x,p2c.y,p2d.x,p2d.y);
                    float w_first = (!lane) ? float(lut_b[(bits0 >> {s0_shift}u) & 4095u]) : 0.0f;
                    #pragma unroll
                    for (uint t = 0; t < B; ++t) {{
                        if (!(group >> (8*t))) break;
                        uint idxt = ((group >> (8*t)) & 255u) - 1u;
                        auto xp = x + (idxt / REPEAT) * 768u;
                        float acc = dot(float4(xp[c0], xp[c0+1u], xp[c0+2u], xp[c0+3u]), w00)
                                  + dot(float4(xp[c0+4u], xp[c0+5u], xp[c0+6u], xp[c0+7u]), w01)
                                  + dot(float4(xp[c1], xp[c1+1u], xp[c1+2u], xp[c1+3u]), w10)
                                  + dot(float4(xp[c1+4u], xp[c1+5u], xp[c1+6u], xp[c1+7u]), w11)
                                  + dot(float4(xp[c2], xp[c2+1u], xp[c2+2u], xp[c2+3u]), w20)
                                  + dot(float4(xp[c2+4u], xp[c2+5u], xp[c2+6u], (lane < 31u) ? float(xp[c2+7u]) : 0.0f), w21);
                        if (!lane) acc += float(xp[0u]) * w_first;
                        float sum = simd_sum(acc) * sc;
                        if (!lane) {{
                            {clamp}
                            out[idxt * M + row] = T(sum);
                        }}
                    }}
                }}
            """
            return f"""
                auto raw = base_slab + {start_c}u;
                auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
                auto lut_b = book + 4096u * r;
                if (single) {{
                    {single_blk}
                    return;
                }}
                {multi_blk}
                return;
            """
        w_span = (32 * bit_w + 31) // 32 + 2
        single_blk = f"""
            auto xp = x + mk0 * N;
            float acc[RPS] = {{0}};
            float x_first = float(xp[0u]);
            for (uint blk = 0u; blk < N; blk += 256u) {{
                uint col = blk + lane * 8u;
                uint c = col + 1u;
                bool is_last = (blk == N - 256u && lane == 31u);
                float4 x0 = float4(xp[c], xp[c+1u], xp[c+2u], xp[c+3u]);
                float4 x1 = float4(xp[c+4u], xp[c+5u], xp[c+6u], is_last ? 0.0f : float(xp[c+7u]));
                uint g_max = (blk + 248u) >> 3u;
                uint bit_min = (g_max < {n // 8 - 1}u) ? (({n // 8 - 1}u - g_max) * {bit_w}u - 2u) : 0u;
                uint w_base = bit_min >> 5u;
                uint g = col >> 3u;
                uint bit = (g < {n // 8 - 1}u) ? (({n // 8 - 1}u - g) * {bit_w}u - 2u) : 0u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    auto row_data = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? row_data[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = is_last ? (lo << 2u) : ((lo >> off) | (off ? hi << (32u - off) : 0u));
                    half2 q0 = get_pair(bits >> {sh_a}u);
                    half2 q1 = get_pair(bits >> {sh_b}u);
                    half2 q2 = get_pair(bits >> {sh_c}u);
                    half2 q3 = get_pair(bits);
                    acc[ri] += dot(x0, float4(q0.x, q0.y, q1.x, q1.y))
                             + dot(x1, float4(q2.x, q2.y, q3.x, q3.y));
                    if (blk == 0u && !lane) acc[ri] += x_first * float(lut_b[(bits >> {s0_shift}u) & 4095u]);
                }}
            }}
            #pragma unroll
            for (uint ri = 0; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                float sum = simd_sum(acc[ri]) * float(scale[row]);
                if (!lane) {{
                    {clamp}
                    out[idx0 * M + row] = T(sum);
                }}
            }}
        """
        if not grouped:
            return f"""
            auto raw = base_slab + {start_c}u;
            auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
            auto lut_b = book + 4096u * r;
            {single_blk}
            return;
            """
        multi_blk = f"""
            #pragma unroll
            for (uint ri = 0; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                auto row_data = raw + row * {stride_c}u;
                float acc[B] = {{0}};
                for (uint blk = 0u; blk < N; blk += 256u) {{
                    uint col = blk + lane * 8u;
                    uint c = col + 1u;
                    bool is_last = (blk == N - 256u && lane == 31u);
                    uint g_max = (blk + 248u) >> 3u;
                    uint bit_min = (g_max < {n // 8 - 1}u) ? (({n // 8 - 1}u - g_max) * {bit_w}u - 2u) : 0u;
                    uint w_base = bit_min >> 5u;
                    uint g = col >> 3u;
                    uint bit = (g < {n // 8 - 1}u) ? (({n // 8 - 1}u - g) * {bit_w}u - 2u) : 0u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? row_data[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = is_last ? (lo << 2u) : ((lo >> off) | (off ? hi << (32u - off) : 0u));
                    half2 q0 = get_pair(bits >> {sh_a}u);
                    half2 q1 = get_pair(bits >> {sh_b}u);
                    half2 q2 = get_pair(bits >> {sh_c}u);
                    half2 q3 = get_pair(bits);
                    float4 w0 = float4(q0.x, q0.y, q1.x, q1.y);
                    float4 w1 = float4(q2.x, q2.y, q3.x, q3.y);
                    float w_first = (blk == 0u && !lane) ? float(lut_b[(bits >> {s0_shift}u) & 4095u]) : 0.0f;
                    #pragma unroll
                    for (uint t = 0; t < B; ++t) {{
                        if (!(group >> (8*t))) break;
                        auto xp = x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * N;
                        float4 x0 = float4(xp[c], xp[c+1u], xp[c+2u], xp[c+3u]);
                        float4 x1 = float4(xp[c+4u], xp[c+5u], xp[c+6u], is_last ? 0.0f : float(xp[c+7u]));
                        acc[t] += dot(x0, w0) + dot(x1, w1);
                        if (blk == 0u && !lane) acc[t] += float(xp[0u]) * w_first;
                    }}
                }}
                float sc = float(scale[row]);
                #pragma unroll
                for (uint t = 0; t < B; ++t) {{
                    if (!(group >> (8*t))) break;
                    float sum = simd_sum(acc[t]) * sc;
                    if (!lane) {{
                        {clamp}
                        out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(sum);
                    }}
                }}
            }}
        """
        return f"""
            auto raw = base_slab + {start_c}u;
            auto scale = reinterpret_cast<const device half*>(raw + {rows * stride_c}u);
            auto lut_b = book + 4096u * r;
            if (single) {{
                {single_blk}
                return;
            }}
            {multi_blk}
            return;
        """

    hdr = (
        """
        uint group = groups[route];
        if (!group) return;
        bool single = (group >> 8u) == 0u;
        uint idx0 = (group & 255u) - 1u;
        uint mk0 = idx0 / REPEAT;
        """
        if grouped
        else """
        uint idx0 = route;
        uint mk0 = route / REPEAT;
        """
    )
    index = "((group >> (8*token)) & 255u) - 1u" if grouped else "route*B+token"
    mk = f"({index}) / REPEAT"
    lut_bind = (
        "auto lut_f32 = reinterpret_cast<const device half4*>(fiber32);"
        if shared_lut
        else "auto lut_f32 = reinterpret_cast<const device half4*>(fiber32) + ((r >= 3u && r <= 6u) ? (r - 3u) * 4096u : 0u);"
    )
    src = f"""
        constexpr uint N = {n}, M = {rows}, B = BATCH, SG = {sg}, RPS = {rps};
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint route = threadgroup_position_in_grid.y;
        {hdr}
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint e = {"route" if streaming else "ids[route]"};
        uint r = rates[e];
        auto base_slab = slab + {_BLOCK_WORDS};
        {lut_bind}
        auto get_pair = [&](uint w14) -> half2 {{
            half4 q = lut_f32[(w14 >> 1u) & 4095u];
            return half2((w14 & 8192u) ? q.y : q.x, (w14 & 1u) ? q.w : q.z);
        }};
        if (r == 3u) {{ {rate_body_even(r3_stride, r3_start, 14, 11, 7, 4)} }}
        if (r == 4u) {{ {rate_body_even(r4_stride, r4_start, 16, 12, 8, 4)} }}
        if (r == 5u) {{ {rate_body_odd(r5_stride, r5_start, 18, 14, 9, 5, 18)} }}
        if (r == 6u) {{ {rate_body_odd(r6_stride, r6_start, 20, 15, 10, 5, 20)} }}
        uint width = 8u + 2u * r;
        uint stride = ({n}u * width + 255u) / 256u;
        auto raw = base_slab + {start};
        auto scale = reinterpret_cast<const device half*>(raw + {rows}u * stride);
        auto lut = book + 4096u * r;
        auto sh = shifts + 8u * r;
        const uint d0=sh[0], d1=sh[1], d2=sh[2], d3=sh[3], d4=sh[4], d5=sh[5], d6=sh[6], d7=sh[7];
        #pragma unroll
        for (uint ri = 0; ri < RPS; ++ri) {{
            uint row = base_row + ri;
            if (row >= M) break;
            auto row_data = raw + row * stride;
            float acc[B] = {{0}};
            for (uint col = lane * 8u; col < N; col += 256u) {{
                uint bit = (N/8u - 1u - col/8u) * width;
                uint j = bit >> 5u, off = bit & 31u;
                uint lo = row_data[j], hi = j+1u < stride ? row_data[j+1] : 0u;
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                {mask_zero}
                float4 w0 = float4(lut[(bits >> d0) & 4095u], lut[(bits >> d1) & 4095u],
                                   lut[(bits >> d2) & 4095u], lut[(bits >> d3) & 4095u]);
                float4 w1 = float4(lut[(bits >> d4) & 4095u], lut[(bits >> d5) & 4095u],
                                   lut[(bits >> d6) & 4095u], lut[(bits >> d7) & 4095u]);
                #pragma unroll
                for (uint token = 0; token < B; ++token) {{
                    {"if (!(group >> (8*token))) break;" if grouped else ""}
                    auto vh = reinterpret_cast<const device half4*>(x + ({mk}) * N + col);
                    acc[token] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                }}
            }}
            float sc = float(scale[row]);
            #pragma unroll
            for (uint token = 0; token < B; ++token) {{
                {"if (!(group >> (8*token))) break;" if grouped else ""}
                float sum = simd_sum(acc[token]) * sc;
                if (!lane) {{
                    {clamp}
                    out[({index}) * M + row] = T(sum);
                }}
            }}
        }}
    """
    inputs = ["x", "slab", "blocks", "rates", "shifts"]
    if not streaming:
        inputs.append("ids")
    if grouped:
        inputs.append("groups")
    inputs.extend(["book", "fiber32"])
    return mx.fast.metal_kernel(
        name=f"nano_hmix_d{down}_s{int(streaming)}_g{int(grouped)}_sg{sg}_r{rps}_sl{int(shared_lut)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def build_fiber128_table(book_f16: mx.array) -> mx.array:
    """Build exact 128.0 KiB `(8192, 8)` FP16 De Bruijn `Fiber128-Triple` LUT for `(2,2)`, `(1,2)`, and `(2)` steps."""
    b = np.asarray(book_f16.astype(mx.float16), dtype=np.float16)
    idx = np.arange(8192, dtype=np.int32)
    m = idx & 4095
    t0 = idx >> 12
    f = np.stack(
        [
            b[m],
            b[(t0 << 10) | (m >> 2)],
            b[2048 | (t0 << 10) | (m >> 2)],
            b[idx >> 1],
            b[(m << 2) & 4095],
            b[((m << 2) | 1) & 4095],
            b[((m << 2) | 2) & 4095],
            b[((m << 2) | 3) & 4095],
        ],
        axis=-1,
    )
    return mx.array(f)


def build_fiber128_r1_table(book_r1: mx.array) -> mx.array:
    """Build exact 128.0 KiB `(8192, 8)` FP16 De Bruijn `Fiber128` LUT for `rtr1p25` (`(1,1)` and `(1,2)` triples)."""
    b = np.asarray(book_r1.astype(mx.float16), dtype=np.float16)
    idx = np.arange(8192, dtype=np.int32)
    m = idx & 4095
    f = np.stack(
        [
            b[m],
            b[idx >> 1],
            b[(m << 1) & 4095],
            b[((m << 1) | 1) & 4095],
            b[(m << 2) & 4095],
            b[((m << 2) | 1) & 4095],
            b[((m << 2) | 2) & 4095],
            b[((m << 2) | 3) & 4095],
        ],
        axis=-1,
    )
    return mx.array(f)


def mixed_fiber128_tables(books: mx.array) -> tuple[mx.array, mx.array] | None:
    """Return `(f128_shared, f128_r1)` (`256 KiB` total) when rates 3..6 share one codebook, else `None`."""
    b_np = np.asarray(books.astype(mx.float16), dtype=np.float16)
    b_u16 = b_np.view(np.uint16)
    if not (
        b_u16.shape[0] >= 7
        and np.array_equal(b_u16[3], b_u16[4])
        and np.array_equal(b_u16[3], b_u16[5])
        and np.array_equal(b_u16[3], b_u16[6])
    ):
        return None
    return build_fiber128_table(books[3]), build_fiber128_r1_table(books[1])


_FIBER128_HDR = """
struct Half8 { half4 lo; half4 hi; };
inline half sel4(half4 h, uint c) {
    half a = (c & 1u) ? h.y : h.x;
    half b = (c & 1u) ? h.w : h.z;
    return (c & 2u) ? b : a;
}
inline half3 dec_t22(const device Half8* F, uint w16) {
    Half8 e = F[(w16 >> 2u) & 8191u];
    return half3((w16 & 32768u) ? e.lo.z : e.lo.y, e.lo.x, sel4(e.hi, w16 & 3u));
}
inline half3 dec_t12(const device Half8* F, uint w15) {
    Half8 e = F[(w15 >> 2u) & 8191u];
    return half3(e.lo.w, e.lo.x, sel4(e.hi, w15 & 3u));
}
inline half2 dec_p2(const device Half8* F, uint w14) {
    Half8 e = F[w14 & 8191u];
    return half2((w14 & 8192u) ? e.lo.z : e.lo.y, e.lo.x);
}
inline half3 dec_r1_11(const device Half8* F, uint w14) {
    Half8 e = F[(w14 >> 1u) & 8191u];
    return half3(e.lo.y, e.lo.x, (w14 & 1u) ? e.lo.w : e.lo.z);
}
inline half3 dec_r1_12(const device Half8* F, uint w15) {
    Half8 e = F[(w15 >> 2u) & 8191u];
    return half3(e.lo.y, e.lo.x, sel4(e.hi, w15 & 3u));
}
"""


@lru_cache(None)
def _dedup_experts_kernel():
    """Single-threadgroup GPU expert deduplicator (`R_TOT <= 255`, zero CPU sync)."""
    return mx.fast.metal_kernel(
        name="nano_dedup_experts",
        input_names=["blocks", "rates"],
        output_names=["u_blocks", "u_rates", "u_cnt", "u_slots"],
        source="""
        constexpr uint R = uint(R_TOT), MM = uint(MAX_M);
        uint tid = thread_position_in_threadgroup.x;
        threadgroup uint tg_b[256];
        threadgroup uchar tg_r[256];
        if (tid < R) { tg_b[tid] = blocks[tid]; tg_r[tid] = rates[tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint nu = 0u;
            for (uint i = 0u; i < R; ++i) {
                uint bi = tg_b[i];
                uint found = 0xFFFFFFFFu;
                for (uint u = 0u; u < nu; ++u) {
                    if (u_blocks[u] == bi && u_cnt[u] < MM) { found = u; break; }
                }
                if (found == 0xFFFFFFFFu) {
                    u_blocks[nu] = bi;
                    u_rates[nu] = tg_r[i];
                    u_cnt[nu] = 1u;
                    u_slots[nu * MM + 0u] = uchar(i);
                    nu++;
                } else {
                    uint c = u_cnt[found];
                    u_slots[found * MM + c] = uchar(i);
                    u_cnt[found] = c + 1u;
                }
            }
            for (uint u = nu; u < R; ++u) {
                u_blocks[u] = 0xFFFFFFFFu;
                u_rates[u] = 0u;
                u_cnt[u] = 0u;
            }
        }
        """,
    )


def _f128_w1_rate_body(r: int) -> tuple[int, int, str, str]:
    bit_w = 8 + 2 * r
    stride_c = (768 * bit_w + 255) // 256
    if r == 1:
        load_bits = """
            uint w_lo = (lane < 30u) ? rd[lane] : 0u;
            uint bits0 = (simd_shuffle(w_lo, ushort(j0)) >> o0) | (o0 ? simd_shuffle(w_lo, ushort(j0 + 1u)) << (32u - o0) : 0u);
            uint bits1 = (simd_shuffle(w_lo, ushort(j1)) >> o1) | (o1 ? simd_shuffle(w_lo, ushort(j1 + 1u)) << (32u - o1) : 0u);
            uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
        """
        dec = """
            half3 a0 = dec_r1_11(Fr1, bits0 >> 7u); half4 e0 = Fr1[(bits0 >> 4u) & 8191u].lo; half3 c0 = dec_r1_12(Fr1, bits0);
            half3 a1 = dec_r1_11(Fr1, bits1 >> 7u); half4 e1 = Fr1[(bits1 >> 4u) & 8191u].lo; half3 c1 = dec_r1_12(Fr1, bits1);
            half3 a2 = dec_r1_11(Fr1, bits2 >> 7u); half4 e2 = Fr1[(bits2 >> 4u) & 8191u].lo; half3 c2 = dec_r1_12(Fr1, bits2);
            float4 w0a = float4(a0.x, a0.y, a0.z, e0.y), w0b = float4(e0.x, c0.x, c0.y, c0.z);
            float4 w1a = float4(a1.x, a1.y, a1.z, e1.y), w1b = float4(e1.x, c1.x, c1.y, c1.z);
            float4 w2a = float4(a2.x, a2.y, a2.z, e2.y), w2b = float4(e2.x, c2.x, c2.y, c2.z);
        """
        return bit_w, stride_c, load_bits, dec
    tail_c = stride_c - 32
    if r == 3:
        load_bits = f"""
            uint w_lo = rd[lane];
            uint w_hi = (lane < {tail_c}u) ? rd[32u + lane] : 0u;
            uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, ushort(j0)) : simd_shuffle(w_hi, ushort(j0 - 32u));
            uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, ushort(j0 + 1u))
                                       : ((j0 + 1u < {stride_c}u) ? simd_shuffle(w_hi, ushort(j0 - 31u)) : 0u);
            uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
            uint bits1 = (simd_shuffle(w_lo, ushort(j1)) >> o1) | (o1 ? simd_shuffle(w_lo, ushort(j1 + 1u)) << (32u - o1) : 0u);
            uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
        """
        dec = """
            half3 a0 = dec_t22(F, bits0 >> 9u), b0v = dec_t12(F, bits0 >> 4u); half2 c0 = dec_p2(F, bits0);
            half3 a1 = dec_t22(F, bits1 >> 9u), b1v = dec_t12(F, bits1 >> 4u); half2 c1 = dec_p2(F, bits1);
            half3 a2 = dec_t22(F, bits2 >> 9u), b2v = dec_t12(F, bits2 >> 4u); half2 c2 = dec_p2(F, bits2);
            float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
            float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
            float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
        """
    elif r == 4:
        load_bits = f"""
            uint w_lo = rd[lane];
            uint w_hi = (lane < {tail_c}u) ? rd[32u + lane] : 0u;
            auto gw = [&](uint idx) -> uint {{
                return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                   : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
            }};
            uint bits0 = (gw(j0) >> o0) | (o0 ? gw(j0 + 1u) << (32u - o0) : 0u);
            uint bits1 = (gw(j1) >> o1) | (o1 ? gw(j1 + 1u) << (32u - o1) : 0u);
            uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
        """
        dec = """
            half3 a0 = dec_t22(F, bits0 >> 10u), b0v = dec_t22(F, bits0 >> 4u); half2 c0 = dec_p2(F, bits0);
            half3 a1 = dec_t22(F, bits1 >> 10u), b1v = dec_t22(F, bits1 >> 4u); half2 c1 = dec_p2(F, bits1);
            half3 a2 = dec_t22(F, bits2 >> 10u), b2v = dec_t22(F, bits2 >> 4u); half2 c2 = dec_p2(F, bits2);
            float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, c0.x, c0.y);
            float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, c1.x, c1.y);
            float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, c2.x, c2.y);
        """
    elif r == 5:
        load_bits = f"""
            uint w_lo = rd[lane];
            uint w_hi = (lane < {tail_c}u) ? rd[32u + lane] : 0u;
            auto gw = [&](uint idx) -> uint {{
                return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                   : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
            }};
            uint bits0 = (gw(j0) >> o0) | (o0 ? gw(j0 + 1u) << (32u - o0) : 0u);
            uint bits1 = (gw(j1) >> o1) | (o1 ? gw(j1 + 1u) << (32u - o1) : 0u);
            uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
        """
        dec = """
            half3 a0 = dec_t22(F, bits0 >> 12u), b0v = dec_t22(F, bits0 >> 5u);
            half3 a1 = dec_t22(F, bits1 >> 12u), b1v = dec_t22(F, bits1 >> 5u);
            half3 a2 = dec_t22(F, bits2 >> 12u), b2v = dec_t22(F, bits2 >> 5u);
            float4 w0a = float4(a0.x, a0.y, a0.z, b0v.x), w0b = float4(b0v.y, b0v.z, lut_s[(bits0>>3u)&4095u], lut_s[bits0&4095u]);
            float4 w1a = float4(a1.x, a1.y, a1.z, b1v.x), w1b = float4(b1v.y, b1v.z, lut_s[(bits1>>3u)&4095u], lut_s[bits1&4095u]);
            float4 w2a = float4(a2.x, a2.y, a2.z, b2v.x), w2b = float4(b2v.y, b2v.z, lut_s[(bits2>>3u)&4095u], lut_s[bits2&4095u]);
        """
    else:
        load_bits = f"""
            uint w_lo = rd[lane];
            uint w_hi = (lane < {tail_c}u) ? rd[32u + lane] : 0u;
            auto gw = [&](uint idx) -> uint {{
                return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                   : ((idx < {stride_c}u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
            }};
            uint bits0 = (gw(j0) >> o0) | (o0 ? gw(j0 + 1u) << (32u - o0) : 0u);
            uint bits1 = (gw(j1) >> o1) | (o1 ? gw(j1 + 1u) << (32u - o1) : 0u);
            uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
        """
        dec = """
            half2 p0a=dec_p2(F, bits0>>13u), p0b=dec_p2(F, bits0>>8u), p0c=dec_p2(F, bits0>>3u);
            half2 p1a=dec_p2(F, bits1>>13u), p1b=dec_p2(F, bits1>>8u), p1c=dec_p2(F, bits1>>3u);
            half2 p2a=dec_p2(F, bits2>>13u), p2b=dec_p2(F, bits2>>8u), p2c=dec_p2(F, bits2>>3u);
            float4 w0a = float4(lut_s[(bits0>>18u)&4095u], p0a.x, p0a.y, p0b.x), w0b = float4(p0b.y, p0c.x, p0c.y, lut_s[bits0&4095u]);
            float4 w1a = float4(lut_s[(bits1>>18u)&4095u], p1a.x, p1a.y, p1b.x), w1b = float4(p1b.y, p1c.x, p1c.y, lut_s[bits1&4095u]);
            float4 w2a = float4(lut_s[(bits2>>18u)&4095u], p2a.x, p2a.y, p2b.x), w2b = float4(p2b.y, p2c.x, p2c.y, lut_s[bits2&4095u]);
        """
    return bit_w, stride_c, load_bits, dec


def _f128_w2_rate_body(r: int) -> tuple[int, int, int, int, str]:
    bit_w = 8 + 2 * r
    stride_c = (4096 * bit_w + 255) // 256
    start_w2 = 4096 * ((768 * bit_w + 255) // 256) + 2048
    w_span = (32 * bit_w + 31) // 32 + 2
    if r == 1:
        dec = """
            half3 a = dec_r1_11(Fr1, bits >> 7u); half4 ev = Fr1[(bits >> 4u) & 8191u].lo; half3 c = dec_r1_12(Fr1, bits);
            float4 w0 = float4(a.x, a.y, a.z, ev.y), w1 = float4(ev.x, c.x, c.y, c.z);
        """
    elif r == 3:
        dec = """
            half3 a = dec_t22(F, bits >> 9u); half3 bv = dec_t12(F, bits >> 4u); half2 c = dec_p2(F, bits);
            float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, c.x, c.y);
        """
    elif r == 4:
        dec = """
            half3 a = dec_t22(F, bits >> 10u); half3 bv = dec_t22(F, bits >> 4u); half2 c = dec_p2(F, bits);
            float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, c.x, c.y);
        """
    elif r == 5:
        dec = """
            half3 a = dec_t22(F, bits >> 12u); half3 bv = dec_t22(F, bits >> 5u);
            float4 w0 = float4(a.x, a.y, a.z, bv.x), w1 = float4(bv.y, bv.z, lut_s[(bits>>3u)&4095u], lut_s[bits&4095u]);
        """
    else:
        dec = """
            half2 pa = dec_p2(F, bits >> 13u); half2 pb = dec_p2(F, bits >> 8u); half2 pc = dec_p2(F, bits >> 3u);
            float4 w0 = float4(lut_s[(bits>>18u)&4095u], pa.x, pa.y, pb.x), w1 = float4(pb.y, pc.x, pc.y, lut_s[bits&4095u]);
        """
    return bit_w, stride_c, start_w2, w_span, dec


@lru_cache(None)
def _mixed_f128_w1_t1_kernel(sg: int = 4, rps: int = 4):
    """Zero-SRAM `Fiber128-Triple` W1 (`4096x768`, `T=1`, all 7 rates, `0.0e+00` bit-exact)."""
    blocks = []
    for r in (3, 4, 5, 6, 1):
        bit_w, stride_c, load_bits, dec = _f128_w1_rate_body(r)
        b0, b1, b2 = 95 * bit_w, 63 * bit_w, 31 * bit_w
        blocks.append(f"""
        if (r == {r}u) {{
            auto scale = reinterpret_cast<const device half*>(raw + {4096 * stride_c}u);
            uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
            uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
            uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 4096u) break;
                float sc = float(scale[row]);
                auto rd = raw + row * {stride_c}u;
                {load_bits}
                {dec}
                float sum = simd_sum(dot(x0a,w0a)+dot(x0b,w0b)+dot(x1a,w1a)+dot(x1b,w1b)+dot(x2a,w2a)+dot(x2b,w2b)) * sc;
                if (!lane) {{
                    float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                    out[route * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                }}
            }}
            return;
        }}
        """)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint route = threadgroup_position_in_grid.y;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint r = uint(rates[route]);
        auto raw = slab + ulong(blocks[route]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto Fr1 = reinterpret_cast<const device Half8*>(fiber128_r1);
        auto lut_s = book + 4096u * 3u;
        auto xb = x + (route / uint(TOP)) * 768u;
        auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
        auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
        auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
        float4 x0a=float4(vh0[0]), x0b=float4(vh0[1]), x1a=float4(vh1[0]), x1b=float4(vh1[1]), x2a=float4(vh2[0]), x2b=float4(vh2[1]);
        {''.join(blocks)}
        // Generic exact fallback for rates r=0, r=2
        uint width = 8u + 2u * r;
        uint stride = (768u * width + 255u) / 256u;
        auto scale = reinterpret_cast<const device half*>(raw + 4096u * stride);
        auto lut = book + 4096u * r;
        auto delta = shifts + 8u * r;
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri; if (row >= 4096u) break;
            auto rd = raw + row * stride;
            float acc = 0.0f;
            for (uint k = 0u; k < 3u; ++k) {{
                uint g = lane + k * 32u;
                uint bit = (95u - g) * width;
                uint j = bit >> 5u, off = bit & 31u;
                uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                float4 wa = float4(lut[(bits>>delta[0])&4095u], lut[(bits>>delta[1])&4095u], lut[(bits>>delta[2])&4095u], lut[(bits>>delta[3])&4095u]);
                float4 wb = float4(lut[(bits>>delta[4])&4095u], lut[(bits>>delta[5])&4095u], lut[(bits>>delta[6])&4095u], lut[(bits>>delta[7])&4095u]);
                auto vh = reinterpret_cast<const device half4*>(xb + g * 8u);
                acc += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
            }}
            float sum = simd_sum(acc) * float(scale[row]);
            if (!lane) {{
                float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                out[route * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_w1_t1_sg{sg}_r{rps}",
        input_names=["x", "slab", "blocks", "rates", "shifts", "book", "fiber128", "fiber128_r1"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _mixed_f128_w2_t1_kernel(sg: int = 4, rps: int = 4):
    """Zero-SRAM `Fiber128-Triple` W2 (`768x4096`, `T=1`, all 7 rates, `0.0e+00` bit-exact)."""
    blocks = []
    for r in (3, 4, 5, 6, 1):
        bit_w, stride_c, start_w2, w_span, dec = _f128_w2_rate_body(r)
        blocks.append(f"""
        if (r == {r}u) {{
            auto raw = base_slab + {start_w2}u;
            auto scale = reinterpret_cast<const device half*>(raw + {768 * stride_c}u);
            float acc[RPS] = {{0}};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                auto vh = reinterpret_cast<const device half4*>(x + route * 4096u + col);
                float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                uint w_base = bit_min >> 5u;
                uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    auto rd = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    {dec}
                    acc[ri] += dot(x0, w0) + dot(x1, w1);
                }}
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                float s = simd_sum(acc[ri]) * float(scale[row]);
                if (!lane) out[route * 768u + row] = bfloat(s);
            }}
            return;
        }}
        """)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint route = threadgroup_position_in_grid.y;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint r = uint(rates[route]);
        auto base_slab = slab + ulong(blocks[route]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto Fr1 = reinterpret_cast<const device Half8*>(fiber128_r1);
        auto lut_s = book + 4096u * 3u;
        {''.join(blocks)}
        uint width = 8u + 2u * r;
        uint stride = (4096u * width + 255u) / 256u;
        uint start_w2 = 4096u * ((768u * width + 255u) / 256u) + 2048u;
        auto raw = base_slab + start_w2;
        auto scale = reinterpret_cast<const device half*>(raw + 768u * stride);
        auto lut = book + 4096u * r;
        auto delta = shifts + 8u * r;
        float acc[RPS] = {{0}};
        for (uint col = lane * 8u; col < 4096u; col += 256u) {{
            auto vh = reinterpret_cast<const device half4*>(x + route * 4096u + col);
            float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
            uint bit = (511u - (col >> 3u)) * width;
            uint j = bit >> 5u, off = bit & 31u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                auto rd = raw + row * stride;
                uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
                uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                float4 w0 = float4(lut[(bits>>delta[0])&4095u], lut[(bits>>delta[1])&4095u], lut[(bits>>delta[2])&4095u], lut[(bits>>delta[3])&4095u]);
                float4 w1 = float4(lut[(bits>>delta[4])&4095u], lut[(bits>>delta[5])&4095u], lut[(bits>>delta[6])&4095u], lut[(bits>>delta[7])&4095u]);
                acc[ri] += dot(x0, w0) + dot(x1, w1);
            }}
        }}
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri; if (row >= 768u) break;
            float s = simd_sum(acc[ri]) * float(scale[row]);
            if (!lane) out[route * 768u + row] = bfloat(s);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_w2_t1_sg{sg}_r{rps}",
        input_names=["x", "slab", "blocks", "rates", "shifts", "book", "fiber128", "fiber128_r1"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _mixed_f128_w1_dedup_kernel(sg: int = 4, rps: int = 4, max_m: int = 4):
    """Zero-spill static-unrolled GPU-deduplicated `Fiber128-Triple` W1 (`T=2..12`, all 7 rates)."""
    blocks = []
    for r in (3, 4, 5, 6, 1):
        bit_w, stride_c, load_bits, dec = _f128_w1_rate_body(r)
        b0, b1, b2 = 95 * bit_w, 63 * bit_w, 31 * bit_w
        blocks.append(f"""
        if (r == {r}u) {{
            auto scale = reinterpret_cast<const device half*>(raw + {4096 * stride_c}u);
            uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
            uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
            uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
            if (cnt == 1u) {{
                uint s0 = uint(u_slots[u * MM]);
                auto xb = x + (s0 / uint(TOP)) * 768u;
                auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                float4 x0a=float4(vh0[0]), x0b=float4(vh0[1]), x1a=float4(vh1[0]), x1b=float4(vh1[1]), x2a=float4(vh2[0]), x2b=float4(vh2[1]);
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 4096u) break;
                    float sc = float(scale[row]);
                    auto rd = raw + row * {stride_c}u;
                    {load_bits}
                    {dec}
                    float sum = simd_sum(dot(x0a,w0a)+dot(x0b,w0b)+dot(x1a,w1a)+dot(x1b,w1b)+dot(x2a,w2a)+dot(x2b,w2b)) * sc;
                    if (!lane) {{
                        float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                        out[s0 * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                    }}
                }}
                return;
            }}
            if (cnt == 2u) {{
                uint s0 = uint(u_slots[u * MM + 0u]), s1 = uint(u_slots[u * MM + 1u]);
                auto xa = x + (s0 / uint(TOP)) * 768u, xb = x + (s1 / uint(TOP)) * 768u;
                auto v00 = reinterpret_cast<const device half4*>(xa + lane * 8u);
                auto v01 = reinterpret_cast<const device half4*>(xa + (lane + 32u) * 8u);
                auto v02 = reinterpret_cast<const device half4*>(xa + (lane + 64u) * 8u);
                auto v10 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                auto v11 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                auto v12 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                half4 a0a=v00[0],a0b=v00[1],a1a=v01[0],a1b=v01[1],a2a=v02[0],a2b=v02[1];
                half4 b0a=v10[0],b0b=v10[1],b1a=v11[0],b1b=v11[1],b2a=v12[0],b2b=v12[1];
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 4096u) break;
                    float sc = float(scale[row]);
                    auto rd = raw + row * {stride_c}u;
                    {load_bits}
                    {dec}
                    float sum0 = simd_sum(dot(float4(a0a),w0a)+dot(float4(a0b),w0b)+dot(float4(a1a),w1a)+dot(float4(a1b),w1b)+dot(float4(a2a),w2a)+dot(float4(a2b),w2b)) * sc;
                    float sum1 = simd_sum(dot(float4(b0a),w0a)+dot(float4(b0b),w0b)+dot(float4(b1a),w1a)+dot(float4(b1b),w1b)+dot(float4(b2a),w2a)+dot(float4(b2b),w2b)) * sc;
                    if (!lane) {{
                        float z0 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum0))/16.f, -10.f, 10.f))));
                        float z1 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum1))/16.f, -10.f, 10.f))));
                        out[s0 * 4096u + row] = bfloat(max(z0, 0.0f) * max(z0, 0.0f));
                        out[s1 * 4096u + row] = bfloat(max(z1, 0.0f) * max(z1, 0.0f));
                    }}
                }}
                return;
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 4096u) break;
                float sc = float(scale[row]);
                auto rd = raw + row * {stride_c}u;
                {load_bits}
                {dec}
                for (uint mi = 0u; mi < cnt; ++mi) {{
                    uint sm = uint(u_slots[u * MM + mi]);
                    auto xb = x + (sm / uint(TOP)) * 768u;
                    auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                    auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                    auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                    float sum = simd_sum(
                        dot(float4(vh0[0]),w0a)+dot(float4(vh0[1]),w0b)
                       +dot(float4(vh1[0]),w1a)+dot(float4(vh1[1]),w1b)
                       +dot(float4(vh2[0]),w2a)+dot(float4(vh2[1]),w2b)
                    ) * sc;
                    if (!lane) {{
                        float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                        out[sm * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                    }}
                }}
            }}
            return;
        }}
        """)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u, MM = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint u = threadgroup_position_in_grid.y;
        uint cnt = u_cnt[u];
        if (cnt == 0u) return;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint r = uint(u_rates[u]);
        auto raw = slab + ulong(u_blocks[u]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto Fr1 = reinterpret_cast<const device Half8*>(fiber128_r1);
        auto lut_s = book + 4096u * 3u;
        {''.join(blocks)}
        uint width = 8u + 2u * r;
        uint stride = (768u * width + 255u) / 256u;
        auto scale = reinterpret_cast<const device half*>(raw + 4096u * stride);
        auto lut = book + 4096u * r;
        auto delta = shifts + 8u * r;
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri; if (row >= 4096u) break;
            float sc = float(scale[row]);
            auto rd = raw + row * stride;
            for (uint mi = 0u; mi < cnt; ++mi) {{
                uint sm = uint(u_slots[u * MM + mi]);
                auto xb = x + (sm / uint(TOP)) * 768u;
                float acc = 0.0f;
                for (uint k = 0u; k < 3u; ++k) {{
                    uint g = lane + k * 32u;
                    uint bit = (95u - g) * width;
                    uint j = bit >> 5u, off = bit & 31u;
                    uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    float4 wa = float4(lut[(bits>>delta[0])&4095u], lut[(bits>>delta[1])&4095u], lut[(bits>>delta[2])&4095u], lut[(bits>>delta[3])&4095u]);
                    float4 wb = float4(lut[(bits>>delta[4])&4095u], lut[(bits>>delta[5])&4095u], lut[(bits>>delta[6])&4095u], lut[(bits>>delta[7])&4095u]);
                    auto vh = reinterpret_cast<const device half4*>(xb + g * 8u);
                    acc += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
                }}
                float sum = simd_sum(acc) * sc;
                if (!lane) {{
                    float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                    out[sm * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_w1_dedup_sg{sg}_r{rps}_m{max_m}",
        input_names=["x", "slab", "u_blocks", "u_rates", "u_cnt", "u_slots", "shifts", "book", "fiber128", "fiber128_r1"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _mixed_f128_w1_dedup_tok_kernel(sg: int = 4, rps: int = 4, max_m: int = 4):
    """Subset-packed `Fiber128-Triple` W1 indexed by `slot_tok[local_row]` (for split resident/pending MoE)."""
    blocks = []
    for r in (3, 4, 5, 6, 1):
        bit_w, stride_c, load_bits, dec = _f128_w1_rate_body(r)
        b0, b1, b2 = 95 * bit_w, 63 * bit_w, 31 * bit_w
        blocks.append(f"""
        if (r == {r}u) {{
            auto scale = reinterpret_cast<const device half*>(raw + {4096 * stride_c}u);
            uint b0 = {b0}u - lane * {bit_w}u, j0 = b0 >> 5u, o0 = b0 & 31u;
            uint b1 = {b1}u - lane * {bit_w}u, j1 = b1 >> 5u, o1 = b1 & 31u;
            uint b2 = {b2}u - lane * {bit_w}u, j2 = b2 >> 5u, o2 = b2 & 31u;
            if (cnt == 1u) {{
                uint s0 = uint(u_slots[u * MM]);
                auto xb = x + uint(slot_tok[s0]) * 768u;
                auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                float4 x0a=float4(vh0[0]), x0b=float4(vh0[1]), x1a=float4(vh1[0]), x1b=float4(vh1[1]), x2a=float4(vh2[0]), x2b=float4(vh2[1]);
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 4096u) break;
                    float sc = float(scale[row]);
                    auto rd = raw + row * {stride_c}u;
                    {load_bits}
                    {dec}
                    float sum = simd_sum(dot(x0a,w0a)+dot(x0b,w0b)+dot(x1a,w1a)+dot(x1b,w1b)+dot(x2a,w2a)+dot(x2b,w2b)) * sc;
                    if (!lane) {{
                        float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                        out[s0 * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                    }}
                }}
                return;
            }}
            if (cnt == 2u) {{
                uint s0 = uint(u_slots[u * MM + 0u]), s1 = uint(u_slots[u * MM + 1u]);
                auto xa = x + uint(slot_tok[s0]) * 768u, xb = x + uint(slot_tok[s1]) * 768u;
                auto v00 = reinterpret_cast<const device half4*>(xa + lane * 8u);
                auto v01 = reinterpret_cast<const device half4*>(xa + (lane + 32u) * 8u);
                auto v02 = reinterpret_cast<const device half4*>(xa + (lane + 64u) * 8u);
                auto v10 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                auto v11 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                auto v12 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                half4 a0a=v00[0],a0b=v00[1],a1a=v01[0],a1b=v01[1],a2a=v02[0],a2b=v02[1];
                half4 b0a=v10[0],b0b=v10[1],b1a=v11[0],b1b=v11[1],b2a=v12[0],b2b=v12[1];
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 4096u) break;
                    float sc = float(scale[row]);
                    auto rd = raw + row * {stride_c}u;
                    {load_bits}
                    {dec}
                    float sum0 = simd_sum(dot(float4(a0a),w0a)+dot(float4(a0b),w0b)+dot(float4(a1a),w1a)+dot(float4(a1b),w1b)+dot(float4(a2a),w2a)+dot(float4(a2b),w2b)) * sc;
                    float sum1 = simd_sum(dot(float4(b0a),w0a)+dot(float4(b0b),w0b)+dot(float4(b1a),w1a)+dot(float4(b1b),w1b)+dot(float4(b2a),w2a)+dot(float4(b2b),w2b)) * sc;
                    if (!lane) {{
                        float z0 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum0))/16.f, -10.f, 10.f))));
                        float z1 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum1))/16.f, -10.f, 10.f))));
                        out[s0 * 4096u + row] = bfloat(max(z0, 0.0f) * max(z0, 0.0f));
                        out[s1 * 4096u + row] = bfloat(max(z1, 0.0f) * max(z1, 0.0f));
                    }}
                }}
                return;
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 4096u) break;
                float sc = float(scale[row]);
                auto rd = raw + row * {stride_c}u;
                {load_bits}
                {dec}
                for (uint mi = 0u; mi < cnt; ++mi) {{
                    uint sm = uint(u_slots[u * MM + mi]);
                    auto xb = x + uint(slot_tok[sm]) * 768u;
                    auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
                    auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
                    auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
                    float sum = simd_sum(
                        dot(float4(vh0[0]),w0a)+dot(float4(vh0[1]),w0b)
                       +dot(float4(vh1[0]),w1a)+dot(float4(vh1[1]),w1b)
                       +dot(float4(vh2[0]),w2a)+dot(float4(vh2[1]),w2b)
                    ) * sc;
                    if (!lane) {{
                        float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                        out[sm * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                    }}
                }}
            }}
            return;
        }}
        """)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u, MM = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint u = threadgroup_position_in_grid.y;
        uint cnt = u_cnt[u];
        if (cnt == 0u) return;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint r = uint(u_rates[u]);
        auto raw = slab + ulong(u_blocks[u]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto Fr1 = reinterpret_cast<const device Half8*>(fiber128_r1);
        auto lut_s = book + 4096u * 3u;
        {''.join(blocks)}
        uint width = 8u + 2u * r;
        uint stride = (768u * width + 255u) / 256u;
        auto scale = reinterpret_cast<const device half*>(raw + 4096u * stride);
        auto lut = book + 4096u * r;
        auto delta = shifts + 8u * r;
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri; if (row >= 4096u) break;
            float sc = float(scale[row]);
            auto rd = raw + row * stride;
            for (uint mi = 0u; mi < cnt; ++mi) {{
                uint sm = uint(u_slots[u * MM + mi]);
                auto xb = x + uint(slot_tok[sm]) * 768u;
                float acc = 0.0f;
                for (uint k = 0u; k < 3u; ++k) {{
                    uint g = lane + k * 32u;
                    uint bit = (95u - g) * width;
                    uint j = bit >> 5u, off = bit & 31u;
                    uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    float4 wa = float4(lut[(bits>>delta[0])&4095u], lut[(bits>>delta[1])&4095u], lut[(bits>>delta[2])&4095u], lut[(bits>>delta[3])&4095u]);
                    float4 wb = float4(lut[(bits>>delta[4])&4095u], lut[(bits>>delta[5])&4095u], lut[(bits>>delta[6])&4095u], lut[(bits>>delta[7])&4095u]);
                    auto vh = reinterpret_cast<const device half4*>(xb + g * 8u);
                    acc += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
                }}
                float sum = simd_sum(acc) * sc;
                if (!lane) {{
                    float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                    out[sm * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_w1_dedup_tok_sg{sg}_r{rps}_m{max_m}",
        input_names=["x", "slab", "u_blocks", "u_rates", "u_cnt", "u_slots", "slot_tok", "shifts", "book", "fiber128", "fiber128_r1"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _mixed_f128_w2_dedup_kernel(sg: int = 4, rps: int = 4, max_m: int = 4):
    """Zero-spill static-unrolled GPU-deduplicated `Fiber128-Triple` W2 (`T=2..12`, all 7 rates)."""
    blocks = []
    for r in (3, 4, 5, 6, 1):
        bit_w, stride_c, start_w2, w_span, dec = _f128_w2_rate_body(r)
        blocks.append(f"""
        if (r == {r}u) {{
            auto raw = base_slab + {start_w2}u;
            auto scale = reinterpret_cast<const device half*>(raw + {768 * stride_c}u);
            if (cnt == 1u) {{
                uint s0 = uint(u_slots[u * MM]);
                float acc[RPS] = {{0}};
                for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                    auto vh = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                    float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                    uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                    uint w_base = bit_min >> 5u;
                    uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    #pragma unroll
                    for (uint ri = 0u; ri < RPS; ++ri) {{
                        uint row = base_row + ri; if (row >= 768u) break;
                        auto rd = raw + row * {stride_c}u;
                        uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, ushort(j_rel));
                        uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        {dec}
                        acc[ri] += dot(x0, w0) + dot(x1, w1);
                    }}
                }}
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    float s = simd_sum(acc[ri]) * float(scale[row]);
                    if (!lane) out[s0 * 768u + row] = bfloat(s);
                }}
                return;
            }}
            if (cnt == 2u) {{
                uint s0 = uint(u_slots[u * MM + 0u]), s1 = uint(u_slots[u * MM + 1u]);
                float a0[RPS] = {{0}}, a1[RPS] = {{0}};
                for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                    auto v0 = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                    auto v1 = reinterpret_cast<const device half4*>(x + s1 * 4096u + col);
                    float4 x0a=float4(v0[0]), x0b=float4(v0[1]), x1a=float4(v1[0]), x1b=float4(v1[1]);
                    uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                    uint w_base = bit_min >> 5u;
                    uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    #pragma unroll
                    for (uint ri = 0u; ri < RPS; ++ri) {{
                        uint row = base_row + ri; if (row >= 768u) break;
                        auto rd = raw + row * {stride_c}u;
                        uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, ushort(j_rel));
                        uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        {dec}
                        a0[ri] += dot(x0a, w0) + dot(x0b, w1);
                        a1[ri] += dot(x1a, w0) + dot(x1b, w1);
                    }}
                }}
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    float sc = float(scale[row]);
                    float r0 = simd_sum(a0[ri]) * sc, r1 = simd_sum(a1[ri]) * sc;
                    if (!lane) {{ out[s0 * 768u + row] = bfloat(r0); out[s1 * 768u + row] = bfloat(r1); }}
                }}
                return;
            }}
            for (uint m0 = 0u; m0 < cnt; m0 += 4u) {{
                uint rem = cnt - m0;
                uint s0 = uint(u_slots[u * MM + m0]);
                uint s1 = (rem > 1u) ? uint(u_slots[u * MM + m0 + 1u]) : s0;
                uint s2 = (rem > 2u) ? uint(u_slots[u * MM + m0 + 2u]) : s0;
                uint s3 = (rem > 3u) ? uint(u_slots[u * MM + m0 + 3u]) : s0;
                float a0[RPS]={{0}}, a1[RPS]={{0}}, a2[RPS]={{0}}, a3[RPS]={{0}};
                for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                    auto v0 = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                    auto v1 = reinterpret_cast<const device half4*>(x + s1 * 4096u + col);
                    auto v2 = reinterpret_cast<const device half4*>(x + s2 * 4096u + col);
                    auto v3 = reinterpret_cast<const device half4*>(x + s3 * 4096u + col);
                    half4 x0a=v0[0],x0b=v0[1], x1a=v1[0],x1b=v1[1], x2a=v2[0],x2b=v2[1], x3a=v3[0],x3b=v3[1];
                    uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                    uint w_base = bit_min >> 5u;
                    uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    #pragma unroll
                    for (uint ri = 0u; ri < RPS; ++ri) {{
                        uint row = base_row + ri; if (row >= 768u) break;
                        auto rd = raw + row * {stride_c}u;
                        uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, ushort(j_rel));
                        uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        {dec}
                        a0[ri] += dot(float4(x0a), w0) + dot(float4(x0b), w1);
                        a1[ri] += dot(float4(x1a), w0) + dot(float4(x1b), w1);
                        a2[ri] += dot(float4(x2a), w0) + dot(float4(x2b), w1);
                        a3[ri] += dot(float4(x3a), w0) + dot(float4(x3b), w1);
                    }}
                }}
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    float sc = float(scale[row]);
                    float r0 = simd_sum(a0[ri]) * sc;
                    float r1 = simd_sum(a1[ri]) * sc;
                    float r2 = simd_sum(a2[ri]) * sc;
                    float r3 = simd_sum(a3[ri]) * sc;
                    if (!lane) {{
                        out[s0 * 768u + row] = bfloat(r0);
                        if (rem > 1u) out[s1 * 768u + row] = bfloat(r1);
                        if (rem > 2u) out[s2 * 768u + row] = bfloat(r2);
                        if (rem > 3u) out[s3 * 768u + row] = bfloat(r3);
                    }}
                }}
            }}
            return;
        }}
        """)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u, MM = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint u = threadgroup_position_in_grid.y;
        uint cnt = u_cnt[u];
        if (cnt == 0u) return;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        uint r = uint(u_rates[u]);
        auto base_slab = slab + ulong(u_blocks[u]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto Fr1 = reinterpret_cast<const device Half8*>(fiber128_r1);
        auto lut_s = book + 4096u * 3u;
        {''.join(blocks)}
        uint width = 8u + 2u * r;
        uint stride = (4096u * width + 255u) / 256u;
        uint start_w2 = 4096u * ((768u * width + 255u) / 256u) + 2048u;
        auto raw = base_slab + start_w2;
        auto scale = reinterpret_cast<const device half*>(raw + 768u * stride);
        auto lut = book + 4096u * r;
        auto delta = shifts + 8u * r;
        for (uint mi = 0u; mi < cnt; ++mi) {{
            uint sm = uint(u_slots[u * MM + mi]);
            float acc[RPS] = {{0}};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                auto vh = reinterpret_cast<const device half4*>(x + sm * 4096u + col);
                float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                uint bit = (511u - (col >> 3u)) * width;
                uint j = bit >> 5u, off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    auto rd = raw + row * stride;
                    uint lo = rd[j], hi = (j + 1u < stride) ? rd[j + 1u] : 0u;
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    float4 w0 = float4(lut[(bits>>delta[0])&4095u], lut[(bits>>delta[1])&4095u], lut[(bits>>delta[2])&4095u], lut[(bits>>delta[3])&4095u]);
                    float4 w1 = float4(lut[(bits>>delta[4])&4095u], lut[(bits>>delta[5])&4095u], lut[(bits>>delta[6])&4095u], lut[(bits>>delta[7])&4095u]);
                    acc[ri] += dot(x0, w0) + dot(x1, w1);
                }}
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                float s = simd_sum(acc[ri]) * float(scale[row]);
                if (!lane) out[sm * 768u + row] = bfloat(s);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_w2_dedup_sg{sg}_r{rps}_m{max_m}",
        input_names=["x", "slab", "u_blocks", "u_rates", "u_cnt", "u_slots", "shifts", "book", "fiber128", "fiber128_r1"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _rtr2_f128_w1_t1_kernel(offsets: bool, sg: int = 4, rps: int = 4):
    """8-load/24w 16-bit-aligned `Fiber128-Triple` W1 for uniform `rtr2` (`mtp_rtr2`, `1.31x`)."""
    eb_words = 1 if offsets else expert_bytes(768, 4096, "rtr2") // 4
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint route = threadgroup_position_in_grid.y;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        auto raw = bank + ulong(ids[route]) * {eb_words}ul;
        auto scale = reinterpret_cast<const device half*>(raw + {4096 * 48}u);
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto vh = reinterpret_cast<const device half4*>(x + (route / uint(TOP)) * 768u + lane * 24u);
        float4 x0 = float4(vh[0]), x1 = float4(vh[1]), x2 = float4(vh[2]);
        float4 x3 = float4(vh[3]), x4 = float4(vh[4]), x5 = float4(vh[5]);
        uint u_off = (31u - lane) * 3u;
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri;
            if (row >= 4096u) break;
            float sc = float(scale[row]);
            auto us = reinterpret_cast<const device ushort*>(raw + row * 48u) + u_off;
            uint lo = uint(us[0]) | (uint(us[1]) << 16u);
            uint hi = uint(us[2]) | ((lane > 0u ? uint(us[3]) : 0u) << 16u);
            half3 t0 = dec_t22(F, hi >> 10u);
            half3 t1 = dec_t22(F, hi >> 4u);
            half3 t2 = dec_t22(F, (lo >> 30u) | (hi << 2u));
            half3 t3 = dec_t22(F, (lo >> 24u) | (hi << 8u));
            half3 t4 = dec_t22(F, (lo >> 18u) | (hi << 14u));
            half3 t5 = dec_t22(F, lo >> 12u);
            half3 t6 = dec_t22(F, lo >> 6u);
            half3 t7 = dec_t22(F, lo);
            float acc = dot(x0, float4(t0.x, t0.y, t0.z, t1.x))
                      + dot(x1, float4(t1.y, t1.z, t2.x, t2.y))
                      + dot(x2, float4(t2.z, t3.x, t3.y, t3.z))
                      + dot(x3, float4(t4.x, t4.y, t4.z, t5.x))
                      + dot(x4, float4(t5.y, t5.z, t6.x, t6.y))
                      + dot(x5, float4(t6.z, t7.x, t7.y, t7.z));
            float sum = simd_sum(acc) * sc;
            if (!lane) {{
                float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                out[route * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_rtr2_f128_w1_o{int(offsets)}_sg{sg}_r{rps}",
        input_names=["x", "bank", "ids", "fiber128"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _rtr2_f128_w2_t1_kernel(offsets: bool, sg: int = 4, rps: int = 4):
    """4-load/12w `Fiber128-Triple` W2 for uniform `rtr2` (`mtp_rtr2`)."""
    eb_words = 1 if offsets else expert_bytes(768, 4096, "rtr2") // 4
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint route = threadgroup_position_in_grid.y;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        auto raw = bank + ulong(ids[route]) * {eb_words}ul + {4096 * 48 + 2048}u;
        auto scale = reinterpret_cast<const device half*>(raw + {768 * 256}u);
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        float acc[RPS] = {{0}};
        for (uint blk = 0u; blk < 3840u; blk += 384u) {{
            uint col = blk + lane * 12u;
            auto vh = reinterpret_cast<const device half4*>(x + route * 4096u + col);
            float4 x0 = float4(vh[0]), x1 = float4(vh[1]), x2 = float4(vh[2]);
            uint bit = (4084u - col) * 2u;
            uint b_off = bit >> 3u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= 768u) break;
                auto bp = reinterpret_cast<const device uchar*>(raw + row * 256u) + b_off;
                uint lo = uint(bp[0]) | (uint(bp[1]) << 8u) | (uint(bp[2]) << 16u) | (uint(bp[3]) << 24u);
                uint hi = (col > 0u) ? uint(bp[4]) : 0u;
                if (col == 0u) lo &= 0x00FFFFFFu;
                half3 t0 = dec_t22(F, (lo >> 18u) | (hi << 14u));
                half3 t1 = dec_t22(F, lo >> 12u);
                half3 t2 = dec_t22(F, lo >> 6u);
                half3 t3 = dec_t22(F, lo);
                acc[ri] += dot(x0, float4(t0.x, t0.y, t0.z, t1.x))
                         + dot(x1, float4(t1.y, t1.z, t2.x, t2.y))
                         + dot(x2, float4(t2.z, t3.x, t3.y, t3.z));
            }}
        }}
        {{
            uint col = 3840u + lane * 8u;
            auto vh = reinterpret_cast<const device half4*>(x + route * 4096u + col);
            float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
            uint u_off = (31u - lane);
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= 768u) break;
                auto us = reinterpret_cast<const device ushort*>(raw + row * 256u) + u_off;
                uint bits = uint(us[0]) | (uint(us[1]) << 16u);
                half3 t0 = dec_t22(F, bits >> 10u);
                half3 t1 = dec_t22(F, bits >> 4u);
                half2 t2 = dec_p2(F, bits);
                acc[ri] += dot(x0, float4(t0.x, t0.y, t0.z, t1.x)) + dot(x1, float4(t1.y, t1.z, t2.x, t2.y));
            }}
        }}
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri;
            if (row >= 768u) break;
            float s = simd_sum(acc[ri]) * float(scale[row]);
            if (!lane) out[route * 768u + row] = bfloat(s);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_rtr2_f128_w2_o{int(offsets)}_sg{sg}_r{rps}",
        input_names=["x", "bank", "ids", "fiber128"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _r3_f128_w1_dedup_tok_kernel(sg: int = 4, rps: int = 4, max_m: int = 4):
    """Dedicated low-register `r == 3` (`rtr1p75`, 83.7% of Mistral 5 Nano experts) W1 (`1.74x`, `0.00e+00`)."""
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u, MM = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint u = threadgroup_position_in_grid.y;
        uint cnt = u_cnt[u];
        if (cnt == 0u) return;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        auto raw = slab + ulong(u_blocks[u]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto scale = reinterpret_cast<const device half*>(raw + {4096 * 42}u);
        uint b0 = {95 * 14}u - lane * 14u, j0 = b0 >> 5u, o0 = b0 & 31u;
        uint b1 = {63 * 14}u - lane * 14u, j1 = b1 >> 5u, o1 = b1 & 31u;
        uint b2 = {31 * 14}u - lane * 14u, j2 = b2 >> 5u, o2 = b2 & 31u;
        if (cnt == 1u) {{
            uint s0 = uint(u_slots[u * MM]);
            auto xb = x + uint(slot_tok[s0]) * 768u;
            auto vh0 = reinterpret_cast<const device half4*>(xb + lane * 8u);
            auto vh1 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
            auto vh2 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
            half4 x0a=vh0[0], x0b=vh0[1], x1a=vh1[0], x1b=vh1[1], x2a=vh2[0], x2b=vh2[1];
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 4096u) break;
                float sc = float(scale[row]);
                auto rd = raw + row * 42u;
                uint w_lo = rd[lane];
                uint w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
                float acc;
                {{
                    uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, ushort(j0)) : simd_shuffle(w_hi, ushort(j0 - 32u));
                    uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, ushort(j0 + 1u))
                                               : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, ushort(j0 - 31u)) : 0u);
                    uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
                    half3 a0 = dec_t22(F, bits0 >> 9u), b0v = dec_t12(F, bits0 >> 4u); half2 c0 = dec_p2(F, bits0);
                    acc = dot(float4(x0a), float4(a0.x, a0.y, a0.z, b0v.x)) + dot(float4(x0b), float4(b0v.y, b0v.z, c0.x, c0.y));
                }}
                {{
                    uint bits1 = (simd_shuffle(w_lo, ushort(j1)) >> o1) | (o1 ? simd_shuffle(w_lo, ushort(j1 + 1u)) << (32u - o1) : 0u);
                    half3 a1 = dec_t22(F, bits1 >> 9u), b1v = dec_t12(F, bits1 >> 4u); half2 c1 = dec_p2(F, bits1);
                    acc += dot(float4(x1a), float4(a1.x, a1.y, a1.z, b1v.x)) + dot(float4(x1b), float4(b1v.y, b1v.z, c1.x, c1.y));
                }}
                {{
                    uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
                    half3 a2 = dec_t22(F, bits2 >> 9u), b2v = dec_t12(F, bits2 >> 4u); half2 c2 = dec_p2(F, bits2);
                    acc += dot(float4(x2a), float4(a2.x, a2.y, a2.z, b2v.x)) + dot(float4(x2b), float4(b2v.y, b2v.z, c2.x, c2.y));
                }}
                float sum = simd_sum(acc) * sc;
                if (!lane) {{
                    float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                    out[s0 * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                }}
            }}
            return;
        }}
        if (cnt == 2u) {{
            uint s0 = uint(u_slots[u * MM + 0u]), s1 = uint(u_slots[u * MM + 1u]);
            auto xa = x + uint(slot_tok[s0]) * 768u, xb = x + uint(slot_tok[s1]) * 768u;
            auto v00 = reinterpret_cast<const device half4*>(xa + lane * 8u);
            auto v01 = reinterpret_cast<const device half4*>(xa + (lane + 32u) * 8u);
            auto v02 = reinterpret_cast<const device half4*>(xa + (lane + 64u) * 8u);
            auto v10 = reinterpret_cast<const device half4*>(xb + lane * 8u);
            auto v11 = reinterpret_cast<const device half4*>(xb + (lane + 32u) * 8u);
            auto v12 = reinterpret_cast<const device half4*>(xb + (lane + 64u) * 8u);
            half4 a0a=v00[0],a0b=v00[1],a1a=v01[0],a1b=v01[1],a2a=v02[0],a2b=v02[1];
            half4 b0a=v10[0],b0b=v10[1],b1a=v11[0],b1b=v11[1],b2a=v12[0],b2b=v12[1];
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 4096u) break;
                float sc = float(scale[row]);
                auto rd = raw + row * 42u;
                uint w_lo = rd[lane];
                uint w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
                float sum0, sum1;
                {{
                    uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, ushort(j0)) : simd_shuffle(w_hi, ushort(j0 - 32u));
                    uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, ushort(j0 + 1u))
                                               : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, ushort(j0 - 31u)) : 0u);
                    uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
                    half3 a0 = dec_t22(F, bits0 >> 9u), b0v = dec_t12(F, bits0 >> 4u); half2 c0 = dec_p2(F, bits0);
                    float4 wa = float4(a0.x, a0.y, a0.z, b0v.x), wb = float4(b0v.y, b0v.z, c0.x, c0.y);
                    sum0 = dot(float4(a0a), wa) + dot(float4(a0b), wb);
                    sum1 = dot(float4(b0a), wa) + dot(float4(b0b), wb);
                }}
                {{
                    uint bits1 = (simd_shuffle(w_lo, ushort(j1)) >> o1) | (o1 ? simd_shuffle(w_lo, ushort(j1 + 1u)) << (32u - o1) : 0u);
                    half3 a1 = dec_t22(F, bits1 >> 9u), b1v = dec_t12(F, bits1 >> 4u); half2 c1 = dec_p2(F, bits1);
                    float4 wa = float4(a1.x, a1.y, a1.z, b1v.x), wb = float4(b1v.y, b1v.z, c1.x, c1.y);
                    sum0 += dot(float4(a1a), wa) + dot(float4(a1b), wb);
                    sum1 += dot(float4(b1a), wa) + dot(float4(b1b), wb);
                }}
                {{
                    uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
                    half3 a2 = dec_t22(F, bits2 >> 9u), b2v = dec_t12(F, bits2 >> 4u); half2 c2 = dec_p2(F, bits2);
                    float4 wa = float4(a2.x, a2.y, a2.z, b2v.x), wb = float4(b2v.y, b2v.z, c2.x, c2.y);
                    sum0 += dot(float4(a2a), wa) + dot(float4(a2b), wb);
                    sum1 += dot(float4(b2a), wa) + dot(float4(b2b), wb);
                }}
                sum0 = simd_sum(sum0) * sc; sum1 = simd_sum(sum1) * sc;
                if (!lane) {{
                    float z0 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum0))/16.f, -10.f, 10.f))));
                    float z1 = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum1))/16.f, -10.f, 10.f))));
                    out[s0 * 4096u + row] = bfloat(max(z0, 0.0f) * max(z0, 0.0f));
                    out[s1 * 4096u + row] = bfloat(max(z1, 0.0f) * max(z1, 0.0f));
                }}
            }}
            return;
        }}
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri; if (row >= 4096u) break;
            float sc = float(scale[row]);
            auto rd = raw + row * 42u;
            uint w_lo = rd[lane];
            uint w_hi = (lane < 10u) ? rd[32u + lane] : 0u;
            float acc[MM];
            for (uint mi = 0u; mi < cnt; ++mi) acc[mi] = 0.0f;
            {{
                uint lo0 = (j0 < 32u) ? simd_shuffle(w_lo, ushort(j0)) : simd_shuffle(w_hi, ushort(j0 - 32u));
                uint hi0 = (j0 + 1u < 32u) ? simd_shuffle(w_lo, ushort(j0 + 1u))
                                           : ((j0 + 1u < 42u) ? simd_shuffle(w_hi, ushort(j0 - 31u)) : 0u);
                uint bits0 = (lo0 >> o0) | (o0 ? hi0 << (32u - o0) : 0u);
                half3 a0 = dec_t22(F, bits0 >> 9u), b0v = dec_t12(F, bits0 >> 4u); half2 c0 = dec_p2(F, bits0);
                float4 wa = float4(a0.x, a0.y, a0.z, b0v.x), wb = float4(b0v.y, b0v.z, c0.x, c0.y);
                for (uint mi = 0u; mi < cnt; ++mi) {{
                    uint sm = uint(u_slots[u * MM + mi]);
                    auto vh = reinterpret_cast<const device half4*>(x + uint(slot_tok[sm]) * 768u + lane * 8u);
                    acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
                }}
            }}
            {{
                uint bits1 = (simd_shuffle(w_lo, ushort(j1)) >> o1) | (o1 ? simd_shuffle(w_lo, ushort(j1 + 1u)) << (32u - o1) : 0u);
                half3 a1 = dec_t22(F, bits1 >> 9u), b1v = dec_t12(F, bits1 >> 4u); half2 c1 = dec_p2(F, bits1);
                float4 wa = float4(a1.x, a1.y, a1.z, b1v.x), wb = float4(b1v.y, b1v.z, c1.x, c1.y);
                for (uint mi = 0u; mi < cnt; ++mi) {{
                    uint sm = uint(u_slots[u * MM + mi]);
                    auto vh = reinterpret_cast<const device half4*>(x + uint(slot_tok[sm]) * 768u + (lane + 32u) * 8u);
                    acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
                }}
            }}
            {{
                uint bits2 = (simd_shuffle(w_lo, ushort(j2)) >> o2) | (o2 ? simd_shuffle(w_lo, ushort(j2 + 1u)) << (32u - o2) : 0u);
                half3 a2 = dec_t22(F, bits2 >> 9u), b2v = dec_t12(F, bits2 >> 4u); half2 c2 = dec_p2(F, bits2);
                float4 wa = float4(a2.x, a2.y, a2.z, b2v.x), wb = float4(b2v.y, b2v.z, c2.x, c2.y);
                for (uint mi = 0u; mi < cnt; ++mi) {{
                    uint sm = uint(u_slots[u * MM + mi]);
                    auto vh = reinterpret_cast<const device half4*>(x + uint(slot_tok[sm]) * 768u + (lane + 64u) * 8u);
                    acc[mi] += dot(float4(vh[0]), wa) + dot(float4(vh[1]), wb);
                }}
            }}
            for (uint mi = 0u; mi < cnt; ++mi) {{
                uint sm = uint(u_slots[u * MM + mi]);
                float sum = simd_sum(acc[mi]) * sc;
                if (!lane) {{
                    float z = float(bfloat(16.0f * tanh(clamp(float(bfloat(sum))/16.f, -10.f, 10.f))));
                    out[sm * 4096u + row] = bfloat(max(z, 0.0f) * max(z, 0.0f));
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_r3_w1_dedup_tok_sg{sg}_r{rps}_m{max_m}",
        input_names=["x", "slab", "u_blocks", "u_cnt", "u_slots", "slot_tok", "fiber128"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _r3_f128_w2_dedup_kernel(sg: int = 4, rps: int = 4, max_m: int = 4):
    """Dedicated low-register `r == 3` (`rtr1p75`, 83.7% of Mistral 5 Nano experts) W2 (`1.80x`, `0.00e+00`)."""
    bit_w, stride_c, start_w2, w_span, dec = _f128_w2_rate_body(3)
    src = f"""
        constexpr uint SG = {sg}u, RPS = {rps}u, MM = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, sg_id = tid >> 5u;
        uint u = threadgroup_position_in_grid.y;
        uint cnt = u_cnt[u];
        if (cnt == 0u) return;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
        auto base_slab = slab + ulong(u_blocks[u]) * 4ul;
        auto F = reinterpret_cast<const device Half8*>(fiber128);
        auto raw = base_slab + {start_w2}u;
        auto scale = reinterpret_cast<const device half*>(raw + {768 * stride_c}u);
        if (cnt == 1u) {{
            uint s0 = uint(u_slots[u * MM]);
            float acc[RPS] = {{0}};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                auto vh = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                uint w_base = bit_min >> 5u;
                uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    auto rd = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    {dec}
                    acc[ri] += dot(x0, w0) + dot(x1, w1);
                }}
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                float s = simd_sum(acc[ri]) * float(scale[row]);
                if (!lane) out[s0 * 768u + row] = bfloat(s);
            }}
            return;
        }}
        if (cnt == 2u) {{
            uint s0 = uint(u_slots[u * MM + 0u]), s1 = uint(u_slots[u * MM + 1u]);
            float a0[RPS] = {{0}}, a1[RPS] = {{0}};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                auto v0 = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                auto v1 = reinterpret_cast<const device half4*>(x + s1 * 4096u + col);
                float4 x0a=float4(v0[0]), x0b=float4(v0[1]), x1a=float4(v1[0]), x1b=float4(v1[1]);
                uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                uint w_base = bit_min >> 5u;
                uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    auto rd = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    {dec}
                    a0[ri] += dot(x0a, w0) + dot(x0b, w1);
                    a1[ri] += dot(x1a, w0) + dot(x1b, w1);
                }}
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                float sc = float(scale[row]);
                float r0 = simd_sum(a0[ri]) * sc, r1 = simd_sum(a1[ri]) * sc;
                if (!lane) {{ out[s0 * 768u + row] = bfloat(r0); out[s1 * 768u + row] = bfloat(r1); }}
            }}
            return;
        }}
        for (uint m0 = 0u; m0 < cnt; m0 += 4u) {{
            uint rem = cnt - m0;
            uint s0 = uint(u_slots[u * MM + m0]);
            uint s1 = (rem > 1u) ? uint(u_slots[u * MM + m0 + 1u]) : s0;
            uint s2 = (rem > 2u) ? uint(u_slots[u * MM + m0 + 2u]) : s0;
            uint s3 = (rem > 3u) ? uint(u_slots[u * MM + m0 + 3u]) : s0;
            float a0[RPS]={{0}}, a1[RPS]={{0}}, a2[RPS]={{0}}, a3[RPS]={{0}};
            for (uint col = lane * 8u; col < 4096u; col += 256u) {{
                auto v0 = reinterpret_cast<const device half4*>(x + s0 * 4096u + col);
                auto v1 = reinterpret_cast<const device half4*>(x + s1 * 4096u + col);
                auto v2 = reinterpret_cast<const device half4*>(x + s2 * 4096u + col);
                auto v3 = reinterpret_cast<const device half4*>(x + s3 * 4096u + col);
                half4 x0a=v0[0],x0b=v0[1], x1a=v1[0],x1b=v1[1], x2a=v2[0],x2b=v2[1], x3a=v3[0],x3b=v3[1];
                uint bit_min = 511u * {bit_w}u - ((col - lane * 8u + 248u) >> 3u) * {bit_w}u;
                uint w_base = bit_min >> 5u;
                uint bit = 511u * {bit_w}u - (col >> 3u) * {bit_w}u;
                uint j_rel = (bit >> 5u) - w_base;
                uint off = bit & 31u;
                #pragma unroll
                for (uint ri = 0u; ri < RPS; ++ri) {{
                    uint row = base_row + ri; if (row >= 768u) break;
                    auto rd = raw + row * {stride_c}u;
                    uint w_in = (lane < {w_span}u && (w_base + lane) < {stride_c}u) ? rd[w_base + lane] : 0u;
                    uint lo = simd_shuffle(w_in, ushort(j_rel));
                    uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    {dec}
                    a0[ri] += dot(float4(x0a), w0) + dot(float4(x0b), w1);
                    a1[ri] += dot(float4(x1a), w0) + dot(float4(x1b), w1);
                    a2[ri] += dot(float4(x2a), w0) + dot(float4(x2b), w1);
                    a3[ri] += dot(float4(x3a), w0) + dot(float4(x3b), w1);
                }}
            }}
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri; if (row >= 768u) break;
                float sc = float(scale[row]);
                float r0 = simd_sum(a0[ri]) * sc;
                float r1 = simd_sum(a1[ri]) * sc;
                float r2 = simd_sum(a2[ri]) * sc;
                float r3 = simd_sum(a3[ri]) * sc;
                if (!lane) {{
                    out[s0 * 768u + row] = bfloat(r0);
                    if (rem > 1u) out[s1 * 768u + row] = bfloat(r1);
                    if (rem > 2u) out[s2 * 768u + row] = bfloat(r2);
                    if (rem > 3u) out[s3 * 768u + row] = bfloat(r3);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"nano_f128_r3_w2_dedup_sg{sg}_r{rps}_m{max_m}",
        input_names=["x", "slab", "u_blocks", "u_cnt", "u_slots", "fiber128"],
        output_names=["out"],
        header=_FIBER128_HDR,
        source=src,
        compile_options={"math_mode": "fast"},
    )


def mixed_moe_r3_subset(
    z1: mx.array,
    slab: mx.array,
    u_blocks: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    slot_tok: mx.array,
    n_u: int,
    n_sub_routes: int,
    inter: int,
    *,
    max_m: int = 4,
    fiber128: tuple[mx.array, mx.array],
) -> mx.array:
    """Execute dedicated `r == 3` (`rtr1p75`) W1 -> FWHT-4096 -> W2 (`1.77x` faster, `0.00e+00`)."""
    from . import mpp_kernels as mpp

    f128_shared, _ = fiber128
    dim = 768
    sg, rps = 4, 4
    gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
    gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)
    h = _r3_f128_w1_dedup_tok_kernel(sg, rps, max_m)(
        inputs=[z1, slab, u_blocks, u_cnt, u_slots, slot_tok, f128_shared],
        grid=(gx1, n_u, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n_sub_routes, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
    return _r3_f128_w2_dedup_kernel(sg, rps, max_m)(
        inputs=[z2, slab, u_blocks, u_cnt, u_slots, f128_shared],
        grid=(gx2, n_u, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n_sub_routes, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mixed_moe_run_split_group(
    z1: mx.array,
    slab: mx.array,
    group: tuple[Any, Any],
    books: mx.array,
    inter: int,
    *,
    top: int = 10,
    max_m: int = 4,
    fiber128: tuple[mx.array, mx.array],
) -> mx.array:
    """Dispatch dedicated `r == 3` (`rtr1p75`) + generic mixed subset and concatenate (`0.00e+00`)."""
    grp_r3, grp_oth = group
    out_r3 = None
    out_oth = None
    if grp_r3 is not None:
        rb, rc, rs, rtok, n_ru, n_rr = grp_r3
        out_r3 = mixed_moe_r3_subset(
            z1,
            slab,
            rb,
            rc,
            rs,
            rtok,
            n_ru,
            n_rr,
            inter,
            max_m=max_m,
            fiber128=fiber128,
        )
    if grp_oth is not None:
        ob, or_, oc, os_, otok, n_ou, n_or = grp_oth
        out_oth = mixed_moe_dedup_subset(
            z1,
            slab,
            ob,
            or_,
            oc,
            os_,
            otok,
            n_ou,
            n_or,
            books,
            inter,
            top=top,
            max_m=max_m,
            fiber128=fiber128,
        )
    if out_r3 is not None and out_oth is not None:
        return mx.concatenate([out_r3, out_oth], axis=0)
    return out_r3 if out_r3 is not None else out_oth


def mixed_moe_rotate_input(x: mx.array) -> mx.array:
    """Apply fused E4M3 quantization + 768-point Paley-Sylvester rotation -> FP16 once per MoE layer."""
    from . import mpp_kernels as mpp

    return mpp.quant_rotate768_f16(x, _signs(768, 0), _paley(12))


def mixed_moe_dedup_subset(
    z1: mx.array,
    slab: mx.array,
    u_blocks: mx.array,
    u_rates: mx.array,
    u_cnt: mx.array,
    u_slots: mx.array,
    slot_tok: mx.array,
    n_u: int,
    n_sub_routes: int,
    books: mx.array,
    inter: int,
    *,
    top: int = 10,
    max_m: int = 4,
    fiber128: tuple[mx.array, mx.array],
) -> mx.array:
    """Execute W1 -> FWHT-4096 -> W2 over a packed subset of deduplicated experts (`0.00e+00` bit-exact)."""
    from . import mpp_kernels as mpp

    f128_shared, f128_r1 = fiber128
    dim = 768
    n_tok = z1.size // dim
    shifts = mixed_shifts()
    sg, rps = 4, 4
    gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
    gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)

    if n_tok == 1 and n_sub_routes == n_u and n_sub_routes <= top:
        h = _mixed_f128_w1_t1_kernel(sg, rps)(
            inputs=[z1, slab, u_blocks, u_rates, shifts, books, f128_shared, f128_r1],
            template=[("TOP", top)],
            grid=(gx1, n_u, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(n_sub_routes, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
        return _mixed_f128_w2_t1_kernel(sg, rps)(
            inputs=[z2, slab, u_blocks, u_rates, shifts, books, f128_shared, f128_r1],
            grid=(gx2, n_u, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(n_sub_routes, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]

    h = _mixed_f128_w1_dedup_tok_kernel(sg, rps, max_m)(
        inputs=[
            z1,
            slab,
            u_blocks,
            u_rates,
            u_cnt,
            u_slots,
            slot_tok,
            shifts,
            books,
            f128_shared,
            f128_r1,
        ],
        grid=(gx1, n_u, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n_sub_routes, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
    return _mixed_f128_w2_dedup_kernel(sg, rps, max_m)(
        inputs=[z2, slab, u_blocks, u_rates, u_cnt, u_slots, shifts, books, f128_shared, f128_r1],
        grid=(gx2, n_u, 1),
        threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n_sub_routes, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mixed_moe(x, records, ids, books, inter, *, pairs=None, fiber128=None):
    """Decode packed rows with one grid per projection and no per-rate dispatch."""
    slab, blocks, rates = records
    routes = blocks if ids is None else ids
    dim, top = x.shape[-1], routes.shape[-1]
    if routes.shape[:-1] != x.shape[:-1] or not 0 < top <= 16:
        raise ValueError("invalid mixed expert routing shape")
    n_tok = x.size // dim
    if (
        fiber128 is not None
        and dim == 768
        and inter == 4096
        and x.dtype == mx.bfloat16
        and 1 <= n_tok <= 12
        and routes.size <= 255
        and os.environ.get("LAMQ_M5_FAST_MIXED", "1") != "0"
        and os.environ.get("LAMQ_M5_FIBER128", "1") != "0"
    ):
        from . import mpp_kernels as mpp

        f128_shared, f128_r1 = fiber128
        r_blocks = blocks if ids is None else blocks[ids]
        r_rates = rates if ids is None else rates[ids]
        r_blocks_flat = r_blocks.reshape(-1)
        r_rates_flat = r_rates.reshape(-1)
        shifts = mixed_shifts()
        sg, rps = 4, 4
        gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
        gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)
        z1 = mpp.quant_rotate768_f16(x, _signs(768, 0), _paley(12))
        if n_tok == 1:
            h = _mixed_f128_w1_t1_kernel(sg, rps)(
                inputs=[z1, slab, r_blocks_flat, r_rates_flat, shifts, books, f128_shared, f128_r1],
                template=[("TOP", top)],
                grid=(gx1, routes.size, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(*routes.shape, inter)],
                output_dtypes=[mx.bfloat16],
            )[0]
            z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
            return _mixed_f128_w2_t1_kernel(sg, rps)(
                inputs=[z2, slab, r_blocks_flat, r_rates_flat, shifts, books, f128_shared, f128_r1],
                grid=(gx2, routes.size, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(*routes.shape, dim)],
                output_dtypes=[mx.bfloat16],
            )[0]
        max_m = 4 if n_tok <= 4 else (8 if n_tok <= 8 else 16)
        r_tot = int(routes.size)
        u_b, u_r, u_c, u_s = _dedup_experts_kernel()(
            inputs=[r_blocks_flat, r_rates_flat],
            template=[("R_TOT", r_tot), ("MAX_M", max_m)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(r_tot,), (r_tot,), (r_tot,), (r_tot, max_m)],
            output_dtypes=[mx.uint32, mx.uint8, mx.uint32, mx.uint8],
        )
        h = _mixed_f128_w1_dedup_kernel(sg, rps, max_m)(
            inputs=[z1, slab, u_b, u_r, u_c, u_s, shifts, books, f128_shared, f128_r1],
            template=[("TOP", top)],
            grid=(gx1, r_tot, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*routes.shape, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
        return _mixed_f128_w2_dedup_kernel(sg, rps, max_m)(
            inputs=[z2, slab, u_b, u_r, u_c, u_s, shifts, books, f128_shared, f128_r1],
            grid=(gx2, r_tot, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*routes.shape, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if n_tok > 8 or routes.size > 255:
        if ids is None:
            _, first, ids = np.unique(
                np.asarray(blocks), return_index=True, return_inverse=True
            )
            ids = ids.reshape(blocks.shape)
            locations = mx.array(first, mx.int32)
            records = slab, blocks.reshape(-1)[locations], rates.reshape(-1)[locations]
        return _prefill(x, records, ids, "mixed", books, inter, True)
    args = [slab, blocks, rates, mixed_shifts()]
    if ids is not None:
        args.append(ids)
    grouped = 2 <= x.size // dim <= 8
    if grouped:
        args.append(_groups(routes))
    if (
        dim == 768
        and inter == 4096
        and x.dtype == mx.bfloat16
        and os.environ.get("LAMQ_M5_FAST_MIXED", "1") != "0"
    ):
        from . import mpp_kernels as mpp

        streaming = ids is None
        fiber32 = (
            pairs
            if (pairs is not None and isinstance(pairs, mx.array))
            else mixed_pair_tables(books)
        )
        shared_lut = bool(fiber32.shape[0] == 1)
        sg, rps = 8, 4
        z1 = mpp.quant_rotate768_f16(x, _signs(768, 0), _paley(12))
        kw1 = _mixed_half_gemv(
            inter, dim, 0, True, streaming, grouped, sg, rps, shared_lut
        )
        gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
        h = kw1(
            inputs=[z1, *args, books, fiber32],
            template=[
                ("REPEAT", top),
                ("T", mx.bfloat16),
                ("BATCH", 4 if grouped else 1),
            ],
            grid=(gx1, routes.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*routes.shape, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
        kw2 = _mixed_half_gemv(
            dim, inter, 1, False, streaming, grouped, sg, rps, shared_lut
        )
        gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)
        return kw2(
            inputs=[z2, *args, books, fiber32],
            template=[
                ("REPEAT", 1),
                ("T", mx.bfloat16),
                ("BATCH", 4 if grouped else 1),
            ],
            grid=(gx2, routes.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*routes.shape, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    for down, rows in enumerate((inter, dim)):
        n = x.shape[-1]
        short = _fits_simd(MIXED_RATES[0], n) or (not down and n == 768)
        z = _inputs(x, MIXED_RATES[0], True, short)
        kernel = _projection(
            "mixed",
            rows,
            n,
            -2 if ids is None else -1,
            down,
            False,
            not down,
            short,
            False,
            grouped,
        )
        x = kernel(
            inputs=[z, *args, books],
            template=[
                ("REPEAT", 1 if down else top),
                ("T", x.dtype),
                ("BATCH", 4 if grouped else 1),
            ],
            grid=(rows * 32, routes.size, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(*routes.shape, rows)],
            output_dtypes=[x.dtype],
        )[0]
    return x


def _record_groups(z, records, ids):
    # Standalone record lists have a Metal binding limit. Group *experts*,
    # not tokens, then undo the permutation before the routing reduction.
    routes = {}
    for i, expert in enumerate(ids.flat):
        routes.setdefault(int(expert), []).append(i)
    groups = [
        (e, row[j : j + 4]) for e, row in routes.items() for j in range(0, len(row), 4)
    ]
    for start in range(0, len(groups), 16):
        order, batch, words = [], [], []
        for e, positions in groups[start : start + 16]:
            batch.append(records[e])
            words.append(
                sum((len(order) + k + 1) << (8 * k) for k in range(len(positions)))
            )
            order.extend(positions)
        inputs = z[mx.array([p // ids.shape[-1] for p in order])]
        yield inputs, batch, mx.array(words, mx.uint32), order


@lru_cache(None)
def _uniform_half_gemv(rate, rows, n, down, activate, paired, grouped, offsets, sg=4, rps=4):
    """Zero-SRAM col-outer register-hoisted half4 GEMV for uniform-rate trellis MoE decode."""
    period = _PERIODS[rate]
    ends = list(accumulate(period * (8 // len(period))))
    total = n // 8 * ends[-1]
    words = (total + 31) // 32
    row_bytes = 4 * words
    offset_bytes = _matrix_bytes(rate, n, rows) if down else 0
    eb_words = 1 if offsets else expert_bytes(n, rows, rate) // 4
    bit_expr = f"""
        uint bit = {total - ends[-1]}u - (col / 8u) * {ends[-1]}u;
        uint j = bit >> 5u, off = bit & 31u;
    """
    decode_tail = ""
    if total % 32:
        decode_tail += f"if (!col) bits &= {(1 << ends[-1]) - 1}u;\n"
    if ends[-1] + 12 - ends[0] > 32:
        decode_tail += "uint carry = hi >> off;\n"
        if rate == "rtr3p5":
            decode_tail += f"if (off == 28u && j + 2u < {words}u) carry |= row_data[j + 2] << 4u;\n"
    if paired:
        pair_bits = sum((period * 2)[:2])
        width = 12 + period[-1]
        mask = (1 << width) - 1
        pair_lines, vals = [], []
        for i in range(4):
            shift = (3 - i) * pair_bits
            idx = f"(bits >> {shift}u)"
            if shift + width > 32:
                idx = f"({idx} | (carry << {32 - shift}u))"
            pair_lines.append(
                f"auto p{i} = reinterpret_cast<const device half2*>(book)[{idx} & {mask}u];"
            )
            vals.extend((f"p{i}.x", f"p{i}.y"))
        decode_tail += "\n".join(pair_lines)
    else:
        vals = []
        for end in ends:
            shift = ends[-1] - end
            idx = f"(bits >> {shift}u)"
            if shift + 12 > 32:
                idx = f"({idx} | (carry << {32 - shift}u))"
            vals.append(f"book[{idx} & 4095u]")
    clamp = (
        """
        float z = float(T(16.0f * tanh(clamp(float(T(sum))/16.f, -10.f, 10.f))));
        sum = max(z, 0.0f) * max(z, 0.0f);
    """
        if activate
        else ""
    )
    if not grouped:
        if rate == "rtr2" and paired and n == 768:
            src = f"""
                constexpr uint N = 768u, M = {rows}, SG = {sg}, RPS = {rps};
                uint tid = thread_position_in_threadgroup.x;
                uint lane = tid & 31u, sg_id = tid >> 5u;
                uint route = threadgroup_position_in_grid.y;
                uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
                uint mk0 = route / REPEAT;
                auto base_ptr = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {eb_words}ul) + {offset_bytes}u;
                auto scale = reinterpret_cast<const device half*>(base_ptr + {rows * row_bytes}u);
                auto p4 = reinterpret_cast<const device half2*>(book);
                auto vh0 = reinterpret_cast<const device half4*>(x + mk0 * 768u + lane * 8u);
                auto vh1 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 32u) * 8u);
                auto vh2 = reinterpret_cast<const device half4*>(x + mk0 * 768u + (lane + 64u) * 8u);
                float4 x0a = float4(vh0[0]), x0b = float4(vh0[1]);
                float4 x1a = float4(vh1[0]), x1b = float4(vh1[1]);
                float4 x2a = float4(vh2[0]), x2b = float4(vh2[1]);
                uint b0 = 1520u - lane * 16u, j0 = b0 >> 5u, o0 = b0 & 31u;
                uint b1 = 1008u - lane * 16u, j1 = b1 >> 5u, o1 = b1 & 31u;
                uint b2 = 496u - lane * 16u,  j2 = b2 >> 5u, o2 = b2 & 31u;
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    auto row_data = reinterpret_cast<const device uint*>(base_ptr + row * {row_bytes}u);
                    uint w_lo = row_data[lane];
                    uint w_hi = (lane < 16u) ? row_data[32u + lane] : 0u;
                    auto get_w = [&](uint idx) {{
                        return (idx < 32u) ? simd_shuffle(w_lo, ushort(idx))
                                           : ((idx < 48u) ? simd_shuffle(w_hi, ushort(idx - 32u)) : 0u);
                    }};
                    uint bits0 = (get_w(j0) >> o0) | (o0 ? get_w(j0 + 1u) << (32u - o0) : 0u);
                    uint bits1 = (get_w(j1) >> o1) | (o1 ? get_w(j1 + 1u) << (32u - o1) : 0u);
                    uint bits2 = (get_w(j2) >> o2) | (o2 ? get_w(j2 + 1u) << (32u - o2) : 0u);
                    auto p0a=p4[(bits0>>12u)&16383u], p0b=p4[(bits0>>8u)&16383u], p0c=p4[(bits0>>4u)&16383u], p0d=p4[bits0&16383u];
                    auto p1a=p4[(bits1>>12u)&16383u], p1b=p4[(bits1>>8u)&16383u], p1c=p4[(bits1>>4u)&16383u], p1d=p4[bits1&16383u];
                    auto p2a=p4[(bits2>>12u)&16383u], p2b=p4[(bits2>>8u)&16383u], p2c=p4[(bits2>>4u)&16383u], p2d=p4[bits2&16383u];
                    float acc = dot(x0a, float4(p0a.x,p0a.y,p0b.x,p0b.y)) + dot(x0b, float4(p0c.x,p0c.y,p0d.x,p0d.y))
                              + dot(x1a, float4(p1a.x,p1a.y,p1b.x,p1b.y)) + dot(x1b, float4(p1c.x,p1c.y,p1d.x,p1d.y))
                              + dot(x2a, float4(p2a.x,p2a.y,p2b.x,p2b.y)) + dot(x2b, float4(p2c.x,p2c.y,p2d.x,p2d.y));
                    float sum = simd_sum(acc) * float(scale[row]);
                    if (!lane) {{
                        {clamp}
                        out[route * M + row] = T(sum);
                    }}
                }}
            """
        elif rate == "rtr2" and paired and n == 4096:
            src = f"""
                constexpr uint N = 4096u, M = {rows}, SG = {sg}, RPS = {rps};
                uint tid = thread_position_in_threadgroup.x;
                uint lane = tid & 31u, sg_id = tid >> 5u;
                uint route = threadgroup_position_in_grid.y;
                uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
                uint mk0 = route / REPEAT;
                auto base_ptr = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {eb_words}ul) + {offset_bytes}u;
                auto scale = reinterpret_cast<const device half*>(base_ptr + {rows * row_bytes}u);
                auto p4 = reinterpret_cast<const device half2*>(book);
                float acc[RPS] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    auto vh = reinterpret_cast<const device half4*>(x + mk0 * N + col);
                    float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                    uint bit_min = 511u * 16u - ((col - lane * 8u + 248u) >> 3u) * 16u;
                    uint w_base = bit_min >> 5u;
                    uint bit = 511u * 16u - (col >> 3u) * 16u;
                    uint j_rel = (bit >> 5u) - w_base;
                    uint off = bit & 31u;
                    #pragma unroll
                    for (uint ri = 0; ri < RPS; ++ri) {{
                        uint row = base_row + ri;
                        if (row >= M) break;
                        auto row_data = reinterpret_cast<const device uint*>(base_ptr + row * {row_bytes}u);
                        uint w_in = (lane < 18u && (w_base + lane) < {words}u) ? row_data[w_base + lane] : 0u;
                        uint lo = simd_shuffle(w_in, ushort(j_rel));
                        uint hi = simd_shuffle(w_in, ushort(j_rel + 1u));
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        auto q0=p4[(bits>>12u)&16383u], q1=p4[(bits>>8u)&16383u], q2=p4[(bits>>4u)&16383u], q3=p4[bits&16383u];
                        acc[ri] += dot(x0, float4(q0.x,q0.y,q1.x,q1.y))
                                 + dot(x1, float4(q2.x,q2.y,q3.x,q3.y));
                    }}
                }}
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sum = simd_sum(acc[ri]) * float(scale[row]);
                    if (!lane) {{
                        {clamp}
                        out[route * M + row] = T(sum);
                    }}
                }}
            """
        else:
            src = f"""
                constexpr uint N = {n}, M = {rows}, SG = {sg}, RPS = {rps};
                uint tid = thread_position_in_threadgroup.x;
                uint lane = tid & 31u, sg_id = tid >> 5u;
                uint route = threadgroup_position_in_grid.y;
                uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
                uint mk0 = route / REPEAT;
                auto base_ptr = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {eb_words}ul) + {offset_bytes}u;
                auto scale = reinterpret_cast<const device half*>(base_ptr + {rows * row_bytes}u);
                float acc[RPS] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    auto vh = reinterpret_cast<const device half4*>(x + mk0 * N + col);
                    float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                    {bit_expr}
                    #pragma unroll
                    for (uint ri = 0; ri < RPS; ++ri) {{
                        uint row = base_row + ri;
                        if (row >= M) break;
                        auto row_data = reinterpret_cast<const device uint*>(base_ptr + row * {row_bytes}u);
                        uint lo = row_data[j], hi = j + 1u < {words}u ? row_data[j + 1] : 0u;
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        {decode_tail}
                        acc[ri] += dot(x0, float4({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]}))
                                 + dot(x1, float4({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]}));
                    }}
                }}
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sum = simd_sum(acc[ri]) * float(scale[row]);
                    if (!lane) {{
                        {clamp}
                        out[route * M + row] = T(sum);
                    }}
                }}
            """
    else:
        src = f"""
            constexpr uint N = {n}, M = {rows}, B = BATCH, SG = {sg}, RPS = {rps};
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg_id = tid >> 5u;
            uint route = threadgroup_position_in_grid.y;
            uint group = groups[route];
            if (!group) return;
            uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
            auto base_ptr = reinterpret_cast<const device uchar*>(bank + size_t(ids[route]) * {eb_words}ul) + {offset_bytes}u;
            auto scale = reinterpret_cast<const device half*>(base_ptr + {rows * row_bytes}u);
            if ((group >> 8u) == 0u) {{
                uint idx0 = (group & 255u) - 1u;
                uint mk0 = idx0 / REPEAT;
                float acc[RPS] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    auto vh = reinterpret_cast<const device half4*>(x + mk0 * N + col);
                    float4 x0 = float4(vh[0]), x1 = float4(vh[1]);
                    {bit_expr}
                    #pragma unroll
                    for (uint ri = 0; ri < RPS; ++ri) {{
                        uint row = base_row + ri;
                        if (row >= M) break;
                        auto row_data = reinterpret_cast<const device uint*>(base_ptr + row * {row_bytes}u);
                        uint lo = row_data[j], hi = j + 1u < {words}u ? row_data[j + 1] : 0u;
                        uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                        {decode_tail}
                        acc[ri] += dot(x0, float4({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]}))
                                 + dot(x1, float4({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]}));
                    }}
                }}
                #pragma unroll
                for (uint ri = 0; ri < RPS; ++ri) {{
                    uint row = base_row + ri;
                    if (row >= M) break;
                    float sum = simd_sum(acc[ri]) * float(scale[row]);
                    if (!lane) {{
                        {clamp}
                        out[idx0 * M + row] = T(sum);
                    }}
                }}
                return;
            }}
            #pragma unroll
            for (uint ri = 0; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                auto row_data = reinterpret_cast<const device uint*>(base_ptr + row * {row_bytes}u);
                float acc[B] = {{0}};
                for (uint col = lane * 8u; col < N; col += 256u) {{
                    {bit_expr}
                    uint lo = row_data[j], hi = j + 1u < {words}u ? row_data[j + 1] : 0u;
                    uint bits = (lo >> off) | (off ? hi << (32u - off) : 0u);
                    {decode_tail}
                    float4 w0 = float4({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]});
                    float4 w1 = float4({vals[4]}, {vals[5]}, {vals[6]}, {vals[7]});
                    #pragma unroll
                    for (uint t = 0; t < B; ++t) {{
                        if (!(group >> (8*t))) break;
                        auto vh = reinterpret_cast<const device half4*>(
                            x + ((((group >> (8*t)) & 255u) - 1u) / REPEAT) * N + col
                        );
                        acc[t] += dot(float4(vh[0]), w0) + dot(float4(vh[1]), w1);
                    }}
                }}
                float sc = float(scale[row]);
                #pragma unroll
                for (uint t = 0; t < B; ++t) {{
                    if (!(group >> (8*t))) break;
                    float sum = simd_sum(acc[t]) * sc;
                    if (!lane) {{
                        {clamp}
                        out[(((group >> (8*t)) & 255u) - 1u) * M + row] = T(sum);
                    }}
                }}
            }}
        """
    inputs = ["x", "bank", "ids"]
    if grouped:
        inputs.append("groups")
    inputs.append("book")
    return mx.fast.metal_kernel(
        name=f"nano_uh_{rate}_d{down}_p{int(paired)}_g{int(grouped)}_o{int(offsets)}_sg{sg}_r{rps}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def moe(
    x,
    records,
    ids,
    rate,
    table,
    inter,
    *,
    quantize=True,
    pairs=None,
    offsets=False,
    fiber128=None,
):
    """Return one row per route, grouped by expert during prefill."""
    resident = isinstance(records, mx.array)
    if not resident:
        ids = np.asarray(ids, dtype=np.int32)
    dim, top = x.shape[-1], ids.shape[-1]
    if ids.shape[:-1] != x.shape[:-1] or not 0 < top <= 16:
        raise ValueError("invalid expert routing shape")
    if not ids.size or not dim or not inter:
        raise ValueError("empty expert input")
    if x.size // dim > 8 or (resident and ids.size > 255):
        return _prefill(x, records, ids, rate, table, inter, quantize, offsets=offsets)
    if (
        resident
        and fiber128 is not None
        and rate == "rtr2"
        and x.size // dim == 1
        and dim == 768
        and inter == 4096
        and quantize
        and x.dtype == mx.bfloat16
        and os.environ.get("LAMQ_M5_FAST_MIXED", "1") != "0"
        and os.environ.get("LAMQ_M5_FIBER128", "1") != "0"
    ):
        from . import mpp_kernels as mpp

        if records.dtype != mx.uint32 or (
            not offsets and records.shape[1] * 4 != expert_bytes(dim, inter, rate)
        ):
            raise ValueError("bad resident bank")
        sg, rps = 4, 4
        gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
        gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)
        z1 = mpp.quant_rotate768_f16(x, _signs(768, 0), _paley(12))
        flat_bank = records.reshape(-1)
        flat_ids = ids.reshape(-1)
        h = _rtr2_f128_w1_t1_kernel(offsets, sg, rps)(
            inputs=[z1, flat_bank, flat_ids, fiber128],
            template=[("TOP", top)],
            grid=(gx1, ids.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*ids.shape, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
        return _rtr2_f128_w2_t1_kernel(offsets, sg, rps)(
            inputs=[z2, flat_bank, flat_ids, fiber128],
            grid=(gx2, ids.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*ids.shape, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    if (
        resident
        and dim == 768
        and inter == 4096
        and quantize
        and x.dtype == mx.bfloat16
        and rate in _PERIODS
        and os.environ.get("LAMQ_M5_FAST_MIXED", "1") != "0"
    ):
        from . import mpp_kernels as mpp

        if records.dtype != mx.uint32 or (
            not offsets and records.shape[1] * 4 != expert_bytes(dim, inter, rate)
        ):
            raise ValueError("bad resident bank")
        use_pairs = pairs is not None
        book = (pairs if use_pairs else table).astype(mx.float16)
        expected = 4096 * (2 << _PERIODS[rate][-1]) if use_pairs else 4096
        if book.size != expected:
            raise ValueError("incorrect codebook length")
        grouped = 2 <= x.size // dim <= 8
        groups = _groups(ids) if grouped else None
        sg, rps = 8, 4
        z1 = mpp.quant_rotate768_f16(x, _signs(768, 0), _paley(12))
        kw1 = _uniform_half_gemv(rate, inter, dim, 0, True, use_pairs, grouped, offsets, sg, rps)
        gx1 = ((inter + sg * rps - 1) // (sg * rps)) * (sg * 32)
        in1 = [z1, records, ids, groups, book] if grouped else [z1, records, ids, book]
        h = kw1(
            inputs=in1,
            template=[("REPEAT", top), ("T", mx.bfloat16), ("BATCH", 4 if grouped else 1)],
            grid=(gx1, ids.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*ids.shape, inter)],
            output_dtypes=[mx.bfloat16],
        )[0]
        z2 = mpp.quant_hadamard4096_f16(h, _signs(4096, 0))
        kw2 = _uniform_half_gemv(rate, dim, inter, 1, False, use_pairs, grouped, offsets, sg, rps)
        gx2 = ((dim + sg * rps - 1) // (sg * rps)) * (sg * 32)
        in2 = [z2, records, ids, groups, book] if grouped else [z2, records, ids, book]
        return kw2(
            inputs=in2,
            template=[("REPEAT", 1), ("T", mx.bfloat16), ("BATCH", 4 if grouped else 1)],
            grid=(gx2, ids.size, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*ids.shape, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
    up = _fits_simd(rate, dim) or (
        dim == 768 and rate in _PERIODS and quantize and x.dtype == mx.bfloat16
    )
    down = _fits_simd(rate, inter)
    z = _inputs(x, rate, quantize, up).reshape(-1, dim)

    def project(inputs, batch, repeat, groups=None):
        routes = ids if resident else None
        first = _apply(
            batch,
            table,
            rate,
            inter,
            dim,
            x=inputs,
            repeat=repeat,
            activate=True,
            dtype=x.dtype,
            short=up,
            ids=routes,
            groups=groups,
            offsets=offsets,
        )
        hidden = _inputs(first, rate, quantize, down)
        return _apply(
            batch,
            table if pairs is None else pairs,
            rate,
            dim,
            inter,
            x=hidden,
            offset=_matrix_bytes(rate, inter, dim),
            dtype=x.dtype,
            short=down,
            paired=pairs is not None,
            ids=routes,
            groups=groups,
            offsets=offsets,
        )

    grouped = 2 <= len(z) <= 8
    if resident:
        groups = None
        if grouped:
            groups = _groups(ids)
        out = project(z, records, top, groups)
    elif grouped:
        parts, order = [], []
        for inputs, batch, groups, positions in _record_groups(z, records, ids):
            parts.append(project(inputs, batch, 1, groups))
            order.extend(positions)
        out = mx.concatenate(parts)[mx.array(np.argsort(order), mx.int32)]
    else:
        out = project(z, [records[int(e)] for e in ids.flat], top)
    return out.reshape(*ids.shape, dim)


@lru_cache(None)
def _plain_kernel():
    # MLX may select a different matrix multiply when verifying four
    # tokens. Match the dot product order even for FP32 router logits.
    return mx.fast.metal_kernel(
        name="nano_plain",
        input_names=["x", "w"],
        output_names=["out"],
        source="""
        uint row=thread_position_in_grid.x/32;
        uint lane=thread_position_in_grid.x%32;
        float sum[B]={0};
        for(uint j=lane*4;j<N;j+=128){
            auto p=w+row*N+j;
            float4 weight=float4(p[0],p[1],p[2],p[3]);
            #pragma unroll
            for(uint t=0;t<B;t++){
                auto a=x+t*N+j;
                sum[t]+=dot(weight,float4(a[0],a[1],a[2],a[3]));
            }
        }
        #pragma unroll
        for(uint t=0;t<B;t++){
            float y=simd_sum(sum[t]);
            if(!lane) out[t*M+row]=T(y);
        }
     """,
    )


def plain(x, w, *, router=False):
    m, n = w.shape
    dtype = mx.float32 if router else x.dtype
    if x.size // n <= 8 and n % 4 == 0:
        return _plain_kernel()(
            inputs=[x, w],
            template=[("M", m), ("N", n), ("B", x.size // n), ("T", dtype)],
            grid=(32 * m, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*x.shape[:-1], m)],
            output_dtypes=[dtype],
        )[0]
    return x.astype(dtype) @ w.astype(dtype).T


@lru_cache(None)
def _route_kernel():
    return mx.fast.metal_kernel(
        name="nano_route",
        input_names=["logits", "bias"],
        output_names=["ids", "weights"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint row = threadgroup_position_in_grid.x;
        float scores[16], ranks[16], selected[10], total=0;
        #pragma unroll
        for (uint i=0; i<16; ++i) {
            uint id=i*32+lane;
            scores[i]=1.f/(1.f+exp(-logits[row*512+id]));
            ranks[i]=scores[i]+float(bias[id]);
        }
        for (uint k=0;k<10;++k) {
            float best=ranks[0]; uint pos=0;
            #pragma unroll
            for (uint i=1;i<16;++i) {
                if (ranks[i]>best) {best=ranks[i];pos=i;}
            }
            uint id=pos*32+lane;
            uint winner=simd_min(best==simd_max(best) ? id : 512u);
            selected[k]=simd_broadcast(scores[pos],winner%32);
            total+=selected[k];
            if (id==winner) ranks[pos]=-INFINITY;
            if (lane==0) ids[row*10+k]=winner;
        }
        if (lane<10) weights[row*10+lane]=selected[lane]/total*3.16f;
        """,
    )


def routing(logits, bias, top, scale):
    if logits.shape[-1] == 512 and top == 10 and scale == 3.16:
        shape = (*logits.shape[:-1], top)
        return _route_kernel()(
            inputs=[logits, bias],
            grid=(logits.size // 512 * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[shape, shape],
            output_dtypes=[mx.uint32, mx.float32],
        )
    scores = mx.sigmoid(logits)
    ids = mx.contiguous(
        mx.argsort(-(scores + bias.astype(mx.float32)), axis=-1)[..., :top]
    )
    selected = mx.take_along_axis(scores, ids, axis=-1)
    return ids, selected / mx.sum(selected, axis=-1, keepdims=True) * scale


@lru_cache(None)
def _weighted_sum_rmsnorm_kernel():
    """Fused MoE route weighted sum + BF16 cast + RMSNorm for dim=768 (0.00e+00 bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_weighted_sum_rmsnorm",
        input_names=["outputs", "weights", "norm_w"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint D = 768u;
            uint tid = thread_position_in_threadgroup.x;
            uint row = threadgroup_position_in_grid.x;
            threadgroup float tg_w[TOP];
            if (tid < uint(TOP)) tg_w[tid] = weights[row * uint(TOP) + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            ulong base = ulong(row) * uint(TOP) * D;
            #pragma unroll
            for (uint k = 0; k < uint(TOP); ++k) {
                float wk = tg_w[k];
                ulong off = base + ulong(k) * D;
                a0 += float(outputs[off + tid]) * wk;
                a1 += float(outputs[off + tid + 256u]) * wk;
                a2 += float(outputs[off + tid + 512u]) * wk;
            }
            a0 = float(bfloat(a0));
            a1 = float(bfloat(a1));
            a2 = float(bfloat(a2));
            float sq = simd_sum(a0 * a0 + a1 * a1 + a2 * a2);
            threadgroup float red[8];
            if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((tid & 31u) < 8u ? red[tid & 31u] : 0.0f);
            float inv = rsqrt(tot * (1.0f / float(D)) + 1e-5f);
            out[ulong(row) * D + tid]        = bfloat(a0 * inv * float(norm_w[tid]));
            out[ulong(row) * D + tid + 256u] = bfloat(a1 * inv * float(norm_w[tid + 256u]));
            out[ulong(row) * D + tid + 512u] = bfloat(a2 * inv * float(norm_w[tid + 512u]));
        """,
    )


def weighted_sum_rmsnorm(outputs: mx.array, weights: mx.array, norm_w: mx.array) -> mx.array:
    """Fuse weighted sum over routed experts (`dim=768`, `bfloat16`, `eps=1e-5`) and RMSNorm."""
    rows = outputs.size // (outputs.shape[-2] * 768)
    top = int(outputs.shape[-2])
    return _weighted_sum_rmsnorm_kernel()(
        inputs=[outputs, weights, norm_w],
        template=[("TOP", top)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*outputs.shape[:-2], 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(None)
def _weighted_sum_rmsnorm_perm_kernel():
    """Fused inverse-permuted route weighted sum + BF16 cast + RMSNorm for dim=768 (0.00e+00 bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_weighted_sum_rmsnorm_perm",
        input_names=["outputs", "inv_perm", "weights", "norm_w"],
        output_names=["out"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint D = 768u;
            uint tid = thread_position_in_threadgroup.x;
            uint row = threadgroup_position_in_grid.x;
            threadgroup float tg_w[TOP];
            threadgroup uint tg_p[TOP];
            if (tid < uint(TOP)) {
                uint ridx = row * uint(TOP) + tid;
                tg_w[tid] = weights[ridx];
                tg_p[tid] = inv_perm[ridx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < uint(TOP); ++k) {
                float wk = tg_w[k];
                ulong off = ulong(tg_p[k]) * D;
                a0 += float(outputs[off + tid]) * wk;
                a1 += float(outputs[off + tid + 256u]) * wk;
                a2 += float(outputs[off + tid + 512u]) * wk;
            }
            a0 = float(bfloat(a0));
            a1 = float(bfloat(a1));
            a2 = float(bfloat(a2));
            float sq = simd_sum(a0 * a0 + a1 * a1 + a2 * a2);
            threadgroup float red[8];
            if ((tid & 31u) == 0u) red[tid >> 5u] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = simd_sum((tid & 31u) < 8u ? red[tid & 31u] : 0.0f);
            float inv = rsqrt(tot * (1.0f / float(D)) + 1e-5f);
            out[ulong(row) * D + tid]        = bfloat(a0 * inv * float(norm_w[tid]));
            out[ulong(row) * D + tid + 256u] = bfloat(a1 * inv * float(norm_w[tid + 256u]));
            out[ulong(row) * D + tid + 512u] = bfloat(a2 * inv * float(norm_w[tid + 512u]));
        """,
    )


def weighted_sum_rmsnorm_perm(
    outputs: mx.array, inv_perm: mx.array, weights: mx.array, norm_w: mx.array
) -> mx.array:
    """Fuse inverse-permutation gather + weighted sum + RMSNorm for split MoE (`0.00e+00` bit-exact)."""
    top = int(weights.shape[-1])
    rows = weights.size // top
    return _weighted_sum_rmsnorm_perm_kernel()(
        inputs=[outputs, inv_perm, weights, norm_w],
        template=[("TOP", top)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*weights.shape[:-1], 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(None)
def _read_kernel():
    """Vectorized bfloat4 3-stream hyper-connection read + RMSNorm (`0.00e+00` bit-exact with fused kernels)."""
    return mx.fast.metal_kernel(
        name="nano_residual_read_bf4",
        compile_options={"math_mode": "safe"},
        input_names=["streams", "factors", "norm"],
        output_names=["out"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        constexpr uint N4 = uint(N) >> 2u;
        constexpr uint ITERS = (N4 + 255u) / 256u;
        auto s0 = reinterpret_cast<const device bfloat4*>(streams + ulong(row) * 3ul * uint(N));
        auto s1 = s0 + N4;
        auto s2 = s0 + 2u * N4;
        auto nw = reinterpret_cast<const device bfloat4*>(norm);
        auto r_out = reinterpret_cast<device bfloat4*>(out + ulong(row) * uint(N));
        float f0 = float(factors[0]), f1 = float(factors[1]), f2 = float(factors[2]);
        threadgroup float block[8];
        float sum = 0.0f;
        float4 a[ITERS];
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                float4 f = float4(s0[i4]) * f0 + float4(s1[i4]) * f1 + float4(s2[i4]) * f2;
                float4 r = float4(bfloat4(f));
                a[j] = r;
                sum += dot(r, r);
            }
        }
        sum = simd_sum(sum);
        if ((tid & 31u) == 0u) block[tid >> 5u] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum((tid & 31u) < 8u ? block[tid & 31u] : 0.0f);
        float inv = rsqrt(total / float(N) + 1e-5f);
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                r_out[i4] = bfloat4(a[j] * inv * float4(nw[i4]));
            }
        }
        """,
    )


def read_norm(streams, factors, norm):
    n = streams.shape[-1]
    return _read_kernel()(
        inputs=[streams, factors, norm],
        template=[("N", n)],
        grid=(streams.size // (3 * n) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*streams.shape[:-2], n)],
        output_dtypes=[streams.dtype],
    )[0]


@lru_cache(None)
def _residual_write_bf4_kernel():
    """Bit-exact (`0.00e+00`) vectorized bfloat4 3-stream hyper-connection residual write."""
    return mx.fast.metal_kernel(
        name="nano_residual_write_bf4",
        compile_options={"math_mode": "safe"},
        input_names=["streams", "update", "write_w", "keep_w"],
        output_names=["out"],
        source="""
        uint gid = thread_position_in_grid.x;
        uint n4 = uint(N) >> 2u;
        uint row = gid / n4;
        uint c4 = gid - row * n4;
        if (row >= uint(ROWS)) return;
        float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
        float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        ulong s_off = ulong(row) * 3ul * uint(N) + c4 * 4u;
        ulong u_off = ulong(row) * uint(N) + c4 * 4u;
        auto up = update + u_off;
        auto sp0 = streams + s_off;
        auto sp1 = streams + s_off + uint(N);
        auto sp2 = streams + s_off + 2u * uint(N);
        float4 u = float4(float(up[0]), float(up[1]), float(up[2]), float(up[3]));
        float4 s0 = float4(float(sp0[0]), float(sp0[1]), float(sp0[2]), float(sp0[3]));
        float4 s1 = float4(float(sp1[0]), float(sp1[1]), float(sp1[2]), float(sp1[3]));
        float4 s2 = float4(float(sp2[0]), float(sp2[1]), float(sp2[2]), float(sp2[3]));
        float4 p0 = s0 * k0, q0 = u * w0;
        float4 p1 = s1 * k1, q1 = u * w1;
        float4 p2 = s2 * k2, q2 = u * w2;
        *(device bfloat4*)(out + s_off)                = bfloat4(p0 + q0);
        *(device bfloat4*)(out + s_off + uint(N))      = bfloat4(p1 + q1);
        *(device bfloat4*)(out + s_off + 2u * uint(N)) = bfloat4(p2 + q2);
        """,
    )


@mx.compile
def _residual_write_generic(streams, update, write, keep):
    return (
        streams.astype(mx.float32) * keep[:, None]
        + update.astype(mx.float32)[..., None, :] * write[:, None]
    ).astype(streams.dtype)


def residual_write(streams, update, write, keep):
    if (
        streams.ndim >= 2
        and streams.shape[-2] == 3
        and (streams.shape[-1] % 4) == 0
        and streams.dtype == mx.bfloat16
        and update.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    ):
        n = int(streams.shape[-1])
        rows = int(streams.size // (3 * n))
        return _residual_write_bf4_kernel()(
            inputs=[mx.contiguous(streams), mx.contiguous(update), write, keep],
            template=[("N", n), ("ROWS", rows)],
            grid=(((rows * (n // 4) + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[streams.shape],
            output_dtypes=[mx.bfloat16],
        )[0]
    return _residual_write_generic(streams, update, write, keep)


@lru_cache(None)
def _fused_write_read_norm_kernel():
    """Fused vectorized bfloat4 residual_write + next read_norm in ONE Metal kernel (`0.00e+00` bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_fused_write_read_norm_bf4",
        compile_options={"math_mode": "safe"},
        input_names=["streams", "update", "write_w", "keep_w", "factors", "norm"],
        output_names=["new_streams", "read_out"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        constexpr uint N4 = uint(N) >> 2u;
        constexpr uint ITERS = (N4 + 255u) / 256u;
        auto s0_in = reinterpret_cast<const device bfloat4*>(streams + ulong(row) * 3ul * uint(N));
        auto s1_in = s0_in + N4;
        auto s2_in = s0_in + 2u * N4;
        auto s0_out = reinterpret_cast<device bfloat4*>(new_streams + ulong(row) * 3ul * uint(N));
        auto s1_out = s0_out + N4;
        auto s2_out = s0_out + 2u * N4;
        auto u_in = reinterpret_cast<const device bfloat4*>(update + ulong(row) * uint(N));
        auto nw = reinterpret_cast<const device bfloat4*>(norm);
        auto r_out = reinterpret_cast<device bfloat4*>(read_out + ulong(row) * uint(N));

        float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
        float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        float f0 = float(factors[0]), f1 = float(factors[1]), f2 = float(factors[2]);

        threadgroup float block[8];
        float sum = 0.0f;
        float4 a[ITERS];
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                float4 u = float4(u_in[i4]);
                float4 p0 = float4(s0_in[i4]) * k0, q0 = u * w0;
                float4 p1 = float4(s1_in[i4]) * k1, q1 = u * w1;
                float4 p2 = float4(s2_in[i4]) * k2, q2 = u * w2;
                bfloat4 ns0 = bfloat4(p0 + q0);
                bfloat4 ns1 = bfloat4(p1 + q1);
                bfloat4 ns2 = bfloat4(p2 + q2);
                s0_out[i4] = ns0;
                s1_out[i4] = ns1;
                s2_out[i4] = ns2;
                float4 f = float4(ns0) * f0 + float4(ns1) * f1 + float4(ns2) * f2;
                float4 r = float4(bfloat4(f));
                a[j] = r;
                sum += dot(r, r);
            }
        }
        sum = simd_sum(sum);
        if ((tid & 31u) == 0u) block[tid >> 5u] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum((tid & 31u) < 8u ? block[tid & 31u] : 0.0f);
        float inv = rsqrt(total / float(N) + 1e-5f);
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                r_out[i4] = bfloat4(a[j] * inv * float4(nw[i4]));
            }
        }
        """,
    )


def fused_write_read_norm(streams, update, write_w, keep_w, factors, norm):
    n = streams.shape[-1]
    rows = streams.size // (3 * n)
    return _fused_write_read_norm_kernel()(
        inputs=[mx.contiguous(streams), mx.contiguous(update), write_w, keep_w, factors, mx.contiguous(norm)],
        template=[("N", n)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[streams.shape, (*streams.shape[:-2], n)],
        output_dtypes=[streams.dtype, streams.dtype],
    )


@lru_cache(None)
def _fused_combine_write_read_norm_kernel():
    """Fused vectorized bfloat4 (routed + shared) + residual_write + next read_norm (`0.00e+00` bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_fused_combine_write_read_norm_bf4",
        compile_options={"math_mode": "safe"},
        input_names=["streams", "routed", "shared", "write_w", "keep_w", "factors", "norm"],
        output_names=["new_streams", "read_out"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        constexpr uint N4 = uint(N) >> 2u;
        constexpr uint ITERS = (N4 + 255u) / 256u;
        auto s0_in = reinterpret_cast<const device bfloat4*>(streams + ulong(row) * 3ul * uint(N));
        auto s1_in = s0_in + N4;
        auto s2_in = s0_in + 2u * N4;
        auto s0_out = reinterpret_cast<device bfloat4*>(new_streams + ulong(row) * 3ul * uint(N));
        auto s1_out = s0_out + N4;
        auto s2_out = s0_out + 2u * N4;
        auto rt_in = reinterpret_cast<const device bfloat4*>(routed + ulong(row) * uint(N));
        auto sh_in = reinterpret_cast<const device bfloat4*>(shared + ulong(row) * uint(N));
        auto nw = reinterpret_cast<const device bfloat4*>(norm);
        auto r_out = reinterpret_cast<device bfloat4*>(read_out + ulong(row) * uint(N));

        float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
        float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        float f0 = float(factors[0]), f1 = float(factors[1]), f2 = float(factors[2]);

        threadgroup float block[8];
        float sum = 0.0f;
        float4 a[ITERS];
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                float4 u = float4(rt_in[i4]) + float4(sh_in[i4]);
                float4 p0 = float4(s0_in[i4]) * k0, q0 = u * w0;
                float4 p1 = float4(s1_in[i4]) * k1, q1 = u * w1;
                float4 p2 = float4(s2_in[i4]) * k2, q2 = u * w2;
                bfloat4 ns0 = bfloat4(p0 + q0);
                bfloat4 ns1 = bfloat4(p1 + q1);
                bfloat4 ns2 = bfloat4(p2 + q2);
                s0_out[i4] = ns0;
                s1_out[i4] = ns1;
                s2_out[i4] = ns2;
                float4 f = float4(ns0) * f0 + float4(ns1) * f1 + float4(ns2) * f2;
                float4 r = float4(bfloat4(f));
                a[j] = r;
                sum += dot(r, r);
            }
        }
        sum = simd_sum(sum);
        if ((tid & 31u) == 0u) block[tid >> 5u] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum((tid & 31u) < 8u ? block[tid & 31u] : 0.0f);
        float inv = rsqrt(total / float(N) + 1e-5f);
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                r_out[i4] = bfloat4(a[j] * inv * float4(nw[i4]));
            }
        }
        """,
    )


def fused_combine_write_read_norm(streams, routed, shared, write_w, keep_w, factors, norm):
    n = streams.shape[-1]
    rows = streams.size // (3 * n)
    return _fused_combine_write_read_norm_kernel()(
        inputs=[mx.contiguous(streams), mx.contiguous(routed), mx.contiguous(shared), write_w, keep_w, factors, mx.contiguous(norm)],
        template=[("N", n)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[streams.shape, (*streams.shape[:-2], n)],
        output_dtypes=[streams.dtype, streams.dtype],
    )


@lru_cache(None)
def _fused_combine_write_kernel():
    """Fused vectorized bfloat4 (routed + shared) + residual_write (`0.00e+00` bit-exact)."""
    return mx.fast.metal_kernel(
        name="nano_fused_combine_write_bf4",
        compile_options={"math_mode": "safe"},
        input_names=["streams", "routed", "shared", "write_w", "keep_w"],
        output_names=["new_streams"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        constexpr uint N4 = uint(N) >> 2u;
        constexpr uint ITERS = (N4 + 255u) / 256u;
        auto s0_in = reinterpret_cast<const device bfloat4*>(streams + ulong(row) * 3ul * uint(N));
        auto s1_in = s0_in + N4;
        auto s2_in = s0_in + 2u * N4;
        auto s0_out = reinterpret_cast<device bfloat4*>(new_streams + ulong(row) * 3ul * uint(N));
        auto s1_out = s0_out + N4;
        auto s2_out = s0_out + 2u * N4;
        auto rt_in = reinterpret_cast<const device bfloat4*>(routed + ulong(row) * uint(N));
        auto sh_in = reinterpret_cast<const device bfloat4*>(shared + ulong(row) * uint(N));
        float k0 = keep_w[0], k1 = keep_w[1], k2 = keep_w[2];
        float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        #pragma unroll
        for (uint j = 0u; j < ITERS; ++j) {
            uint i4 = tid + 256u * j;
            if (i4 < N4) {
                float4 u = float4(rt_in[i4]) + float4(sh_in[i4]);
                float4 p0 = float4(s0_in[i4]) * k0, q0 = u * w0;
                float4 p1 = float4(s1_in[i4]) * k1, q1 = u * w1;
                float4 p2 = float4(s2_in[i4]) * k2, q2 = u * w2;
                s0_out[i4] = bfloat4(p0 + q0);
                s1_out[i4] = bfloat4(p1 + q1);
                s2_out[i4] = bfloat4(p2 + q2);
            }
        }
        """,
    )


def fused_combine_write(streams, routed, shared, write_w, keep_w):
    n = streams.shape[-1]
    rows = streams.size // (3 * n)
    return _fused_combine_write_kernel()(
        inputs=[mx.contiguous(streams), mx.contiguous(routed), mx.contiguous(shared), write_w, keep_w],
        template=[("N", n)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[streams.shape],
        output_dtypes=[streams.dtype],
    )[0]


@lru_cache(None)
def _gdp_fused_kernel():
    # Each group advances one head. Each SIMD group retains four value
    # columns for the entire chunk. State loads/stores transpose through
    # bank-conflict-free threadgroup SRAM for coalesced float4 memory access.
    return mx.fast.metal_kernel(
        name="nano_gdp_step",
        input_names=[
            "q",
            "k",
            "v",
            "window",
            "conv",
            "decay",
            "a_log",
            "dt",
            "beta",
            "gate",
            "weight",
            "state",
        ],
        output_names=["out", "new_window", "new_state"],
        source="""
        constexpr uint K=128,V=64,W=4*K+3*V,D=H*W;
        uint tid=thread_position_in_threadgroup.x,lane=tid&31u,group=tid>>5u;
        uint bh=threadgroup_position_in_grid.x,b=bh/H,h=bh%H;
        threadgroup float work[W],z[V];
        threadgroup float st_tg[32 * 65];
        float s[4][4];
        uint ld_r = tid >> 4u;
        uint ld_c = (tid & 15u) * 4u;
        #pragma unroll
        for (uint r=0;r<4;r++) {
            auto src4 = reinterpret_cast<const device float4*>(state + (bh*K + r*32 + ld_r)*V + ld_c);
            float4 v4 = src4[0];
            uint base_tg = ld_r * 65u + ld_c;
            st_tg[base_tg + 0u] = v4.x;
            st_tg[base_tg + 1u] = v4.y;
            st_tg[base_tg + 2u] = v4.z;
            st_tg[base_tg + 3u] = v4.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c=0;c<4;c++) s[r][c]=st_tg[lane * 65u + group + 16u*c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Keep three previous inputs per channel in registers.
        float hist[2][3];
        uint columns[2];
        #pragma unroll
        for (uint u=0;u<2;u++) {
            uint j=tid+512*u;
            uint col=j<K ? h*K+j : (j<4*K ? H*K+h*3*K+j-K : 4*H*K+h*3*V+j-4*K);
            columns[u]=col;
            if(j<W) for(uint l=0;l<3;l++) hist[u][l]=float(window[(3*b+l)*D+col]);
        }
        for (uint t=0;t<L;t++) {
            uint tok=b*L+t,pos=tok*H+h;
            #pragma unroll
            for(uint u=0;u<2;u++) {
                uint j=tid+512*u, col=columns[u];
                if (j<W) {
                    float x=j<K ? float(q[tok*H*K+col]) :
                         (j<4*K ? float(k[tok*3*H*K+col-H*K]) : float(v[tok*3*H*V+col-4*H*K]));
                    float sum=0;
                    #pragma unroll
                    for (uint l=0;l<3;l++) sum+=hist[u][l]*float(conv[col*4+l]);
                    sum+=x*float(conv[col*4+3]);
                    work[j]=float(bfloat(sum/(1.f+exp(-sum))));
                    hist[u][0]=hist[u][1]; hist[u][1]=hist[u][2]; hist[u][2]=x;
                }
            }
            float d=float(decay[pos])+float(dt[h]);
            float forget=exp(-exp(float(a_log[h]))*(max(d,0.f)+log1p(exp(-abs(d)))));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r=0;r<4;r++) for (uint c=0;c<4;c++) s[r][c]*=forget;
            #pragma unroll
            for(uint step=0;step<3;step++) {
                float key[4],norm=0;
                for(uint r=0;r<4;r++) {
                    key[r]=work[(1+step)*K+32*r+lane];
                    norm+=key[r]*key[r];
                }
                float inv=rsqrt(simd_sum(norm)+1e-6f);
                for(uint r=0;r<4;r++) key[r]*=inv;
                float coef=1.f/(1.f+exp(-float(beta[pos*3+step])));
                #pragma unroll
                for(uint c=0;c<4;c++) {
                    float sum=0;
                    for(uint r=0;r<4;r++) sum+=s[r][c]*key[r];
                    float err=(work[4*K+step*V+group+16*c]-simd_sum(sum))*coef;
                    for(uint r=0;r<4;r++) s[r][c]+=key[r]*err;
                }
            }
            float norm=0;
            for(uint r=0;r<4;r++) norm+=work[32*r+lane]*work[32*r+lane];
            float inv=rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
            #pragma unroll
            for(uint c=0;c<4;c++) {
                float sum=0;
                for(uint r=0;r<4;r++) sum+=work[32*r+lane]*s[r][c];
                uint i=group+16*c;
                float y=float(bfloat(simd_sum(sum)*inv));
                float g=float(gate[pos*V+i]);
                if(!lane) z[i]=y*(g/(1.f+exp(-g)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(group==0) {
                float scale=rsqrt(simd_sum(z[lane]*z[lane]+z[32+lane]*z[32+lane])/V+1e-5f);
                for(uint i=lane;i<V;i+=32) out[pos*V+i]=bfloat(z[i]*scale*float(weight[h*V+i]));
            }
            if (SAVE || t+1==L) {
                uint dst = SAVE ? t*state_shape[0]+b : b;
                #pragma unroll
                for(uint u=0;u<2;u++) if(tid+512*u<W)
                    for(uint l=0;l<3;l++) new_window[(3*dst+l)*D+columns[u]]=bfloat(hist[u][l]);
                #pragma unroll
                for (uint r=0;r<4;r++) {
                    #pragma unroll
                    for (uint c=0;c<4;c++) st_tg[lane * 65u + group + 16u*c] = s[r][c];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint base_tg = ld_r * 65u + ld_c;
                    auto dst4 = reinterpret_cast<device float4*>(new_state + ((dst*H+h)*K + r*32 + ld_r)*V + ld_c);
                    dst4[0] = float4(st_tg[base_tg+0u], st_tg[base_tg+1u], st_tg[base_tg+2u], st_tg[base_tg+3u]);
                    if (r < 3 || L > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if(L>1) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(None)
def _gdp_step_delta_kernel():
    """Fused GDP step that logs compact rank-3 deltas instead of L full (128x64) states."""
    return mx.fast.metal_kernel(
        name="nano_gdp_step_delta",
        input_names=[
            "q",
            "k",
            "v",
            "window",
            "conv",
            "decay",
            "a_log",
            "dt",
            "beta",
            "gate",
            "weight",
            "state",
        ],
        output_names=[
            "out",
            "final_window",
            "final_state",
            "win_log",
            "f_log",
            "k_log",
            "e_log",
        ],
        source="""
        constexpr uint K=128, V=64, W=4*K+3*V, D=H*W;
        uint tid=thread_position_in_threadgroup.x, lane=tid&31u, group=tid>>5u;
        uint bh=threadgroup_position_in_grid.x, b=bh/H, h=bh%H;
        uint B=state_shape[0];
        threadgroup float work[W], z[V];
        threadgroup float st_tg[32 * 65];
        float s[4][4];
        uint ld_r = tid >> 4u;
        uint ld_c = (tid & 15u) * 4u;
        #pragma unroll
        for (uint r=0; r<4; r++) {
            auto src4 = reinterpret_cast<const device float4*>(state + (bh*K + r*32 + ld_r)*V + ld_c);
            float4 v4 = src4[0];
            uint base_tg = ld_r * 65u + ld_c;
            st_tg[base_tg + 0u] = v4.x;
            st_tg[base_tg + 1u] = v4.y;
            st_tg[base_tg + 2u] = v4.z;
            st_tg[base_tg + 3u] = v4.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c=0; c<4; c++) s[r][c] = st_tg[lane * 65u + group + 16u*c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float hist[2][3];
        uint columns[2];
        #pragma unroll
        for (uint u=0; u<2; u++) {
            uint j=tid+512*u;
            uint col=j<K ? h*K+j : (j<4*K ? H*K+h*3*K+j-K : 4*H*K+h*3*V+j-4*K);
            columns[u]=col;
            if (j<W) for (uint l=0; l<3; l++) hist[u][l]=float(window[(3*b+l)*D+col]);
        }
        for (uint t=0; t<L; t++) {
            uint tok=b*L+t, pos=tok*H+h;
            bool log_step = (t + 1 < L);
            #pragma unroll
            for (uint u=0; u<2; u++) {
                uint j=tid+512*u, col=columns[u];
                if (j<W) {
                    float x=j<K ? float(q[tok*H*K+col]) :
                         (j<4*K ? float(k[tok*3*H*K+col-H*K]) : float(v[tok*3*H*V+col-4*H*K]));
                    if (log_step) win_log[(t*B + b)*D + col] = bfloat(x);
                    float sum=0;
                    #pragma unroll
                    for (uint l=0; l<3; l++) sum+=hist[u][l]*float(conv[col*4+l]);
                    sum+=x*float(conv[col*4+3]);
                    work[j]=float(bfloat(sum/(1.f+exp(-sum))));
                    hist[u][0]=hist[u][1]; hist[u][1]=hist[u][2]; hist[u][2]=x;
                }
            }
            float d=float(decay[pos])+float(dt[h]);
            float forget=exp(-exp(float(a_log[h]))*(max(d,0.f)+log1p(exp(-abs(d)))));
            if (log_step && tid == 0) f_log[(t*B + b)*H + h] = forget;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r=0; r<4; r++) for (uint c=0; c<4; c++) s[r][c]*=forget;
            #pragma unroll
            for (uint step=0; step<3; step++) {
                float key[4], norm=0;
                for (uint r=0; r<4; r++) {
                    key[r]=work[(1+step)*K+32*r+lane];
                    norm+=key[r]*key[r];
                }
                float inv=rsqrt(simd_sum(norm)+1e-6f);
                for (uint r=0; r<4; r++) key[r]*=inv;
                if (log_step && group == 0) {
                    ulong kb = (ulong(t*B + b)*H + h)*3ul*K + step*K;
                    #pragma unroll
                    for (uint r=0; r<4; r++) k_log[kb + 32u*r + lane] = key[r];
                }
                float coef=1.f/(1.f+exp(-float(beta[pos*3+step])));
                #pragma unroll
                for (uint c=0; c<4; c++) {
                    float sum=0;
                    for (uint r=0; r<4; r++) sum+=s[r][c]*key[r];
                    float err=(work[4*K+step*V+group+16*c]-simd_sum(sum))*coef;
                    if (log_step && lane == 0) {
                        ulong eb = (ulong(t*B + b)*H + h)*3ul*V + step*V;
                        e_log[eb + group + 16u*c] = err;
                    }
                    for (uint r=0; r<4; r++) s[r][c]+=key[r]*err;
                }
            }
            float norm=0;
            for (uint r=0; r<4; r++) norm+=work[32*r+lane]*work[32*r+lane];
            float inv=rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
            #pragma unroll
            for (uint c=0; c<4; c++) {
                float sum=0;
                for (uint r=0; r<4; r++) sum+=work[32*r+lane]*s[r][c];
                uint i=group+16*c;
                float y=float(bfloat(simd_sum(sum)*inv));
                float g=float(gate[pos*V+i]);
                if (!lane) z[i]=y*(g/(1.f+exp(-g)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group==0) {
                float scale=rsqrt(simd_sum(z[lane]*z[lane]+z[32+lane]*z[32+lane])/V+1e-5f);
                for (uint i=lane; i<V; i+=32) out[pos*V+i]=bfloat(z[i]*scale*float(weight[h*V+i]));
            }
            if (t+1==L) {
                #pragma unroll
                for (uint u=0; u<2; u++) if (tid+512*u<W)
                    for (uint l=0; l<3; l++) final_window[(3*b+l)*D+columns[u]]=bfloat(hist[u][l]);
                #pragma unroll
                for (uint r=0; r<4; r++) {
                    #pragma unroll
                    for (uint c=0; c<4; c++) st_tg[lane * 65u + group + 16u*c] = s[r][c];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint base_tg = ld_r * 65u + ld_c;
                    auto dst4 = reinterpret_cast<device float4*>(final_state + (bh*K + r*32 + ld_r)*V + ld_c);
                    dst4[0] = float4(st_tg[base_tg+0u], st_tg[base_tg+1u], st_tg[base_tg+2u], st_tg[base_tg+3u]);
                    if (r < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (L>1 && t+1<L) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(None)
def _gdp_replay_deltas_kernel():
    """Bit-exact coalesced replay of `COUNT` logged GDP rank-3 deltas onto `state`."""
    return mx.fast.metal_kernel(
        name="nano_gdp_replay_deltas",
        input_names=["state", "f_log", "k_log", "e_log"],
        output_names=["out_state"],
        source="""
        constexpr uint K = 128u, V = 64u;
        uint tid = thread_position_in_threadgroup.x;
        uint bh = threadgroup_position_in_grid.x;
        uint b = bh / uint(H), h = bh % uint(H);
        uint B = state_shape[0];
        uint row0 = tid >> 4u;
        uint col4 = (tid & 15u) * 4u;

        float4 s[8];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint r = row0 + g * 16u;
            s[g] = *reinterpret_cast<const device float4*>(state + (ulong(bh) * K + r) * V + col4);
        }

        threadgroup float tg_k[3 * K];
        threadgroup float4 tg_e[3 * 16];

        for (uint t = 0u; t < uint(COUNT); ++t) {
            float forget = f_log[(t * B + b) * uint(H) + h];
            ulong kb = (ulong(t * B + b) * uint(H) + h) * 3ul * K;
            ulong eb = (ulong(t * B + b) * uint(H) + h) * 3ul * V;
            for (uint i = tid; i < 3u * K; i += 256u) tg_k[i] = k_log[kb + i];
            if (tid < 48u) tg_e[tid] = *reinterpret_cast<const device float4*>(e_log + eb + tid * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint c_idx = tid & 15u;
            float4 e0 = tg_e[0u * 16u + c_idx];
            float4 e1 = tg_e[1u * 16u + c_idx];
            float4 e2 = tg_e[2u * 16u + c_idx];
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                uint r = row0 + g * 16u;
                float4 cur = s[g] * forget;
                cur += tg_k[0u * K + r] * e0;
                cur += tg_k[1u * K + r] * e1;
                cur += tg_k[2u * K + r] * e2;
                s[g] = cur;
            }
            if (t + 1u < uint(COUNT)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint r = row0 + g * 16u;
            *reinterpret_cast<device float4*>(out_state + (ulong(bh) * K + r) * V + col4) = s[g];
        }
        """,
    )


def gdp_step_delta(
    q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state
):
    """Run fused GDP verification and emit final state plus compact rank-3 rollback deltas."""
    b, t, h = decay.shape
    channels = h * (4 * 128 + 3 * 64)
    if (
        min(b, t, h) < 1
        or state.shape != (b, h, 128, 64)
        or window.shape != (b, 3, channels)
        or conv.shape != (channels, 4)
        or q.shape != (b, t, h * 128)
        or k.shape != (b, t, h * 3 * 128)
        or v.shape != (b, t, h * 3 * 64)
        or beta.shape != (b, t, h * 3)
        or gate.shape != (b, t, h * 64)
        or a_log.shape != (h,)
        or dt.shape != (h,)
        or weight.shape != (h * 64,)
    ):
        raise ValueError("incompatible fused GDP input or batch state shape")
    slog = max(1, t - 1)
    return _gdp_step_delta_kernel()(
        inputs=[q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state],
        template=[("H", h), ("L", t)],
        grid=(b * h * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[
            gate.shape,
            window.shape,
            state.shape,
            (slog, b, channels),
            (slog, b, h),
            (slog, b, h, 3, 128),
            (slog, b, h, 3, 64),
        ],
        output_dtypes=[
            mx.bfloat16,
            mx.bfloat16,
            mx.float32,
            mx.bfloat16,
            mx.float32,
            mx.float32,
            mx.float32,
        ],
    )


def gdp_replay_deltas(
    state: mx.array,
    f_log: mx.array,
    k_log: mx.array,
    e_log: mx.array,
    count: int,
) -> mx.array:
    """Bit-exact commit of `count` accepted GDP steps from compact rank-3 deltas."""
    b, h, _, _ = state.shape
    if count <= 0:
        return state
    return _gdp_replay_deltas_kernel()(
        inputs=[state, f_log, k_log, e_log],
        template=[("H", h), ("COUNT", int(count))],
        grid=(b * h * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[state.shape],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(None)
def _gdp_replay_deltas_path_kernel():
    """Bit-exact coalesced replay of `COUNT` tree-path GDP rank-3 deltas indexed by `path[0..COUNT-1]`."""
    return mx.fast.metal_kernel(
        name="nano_gdp_replay_deltas_path",
        input_names=["state", "f_log", "k_log", "e_log", "path"],
        output_names=["out_state"],
        source="""
        constexpr uint K = 128u, V = 64u;
        uint tid = thread_position_in_threadgroup.x;
        uint bh = threadgroup_position_in_grid.x;
        uint b = bh / uint(H), h = bh % uint(H);
        uint B = state_shape[0];
        uint row0 = tid >> 4u;
        uint col4 = (tid & 15u) * 4u;

        float4 s[8];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint r = row0 + g * 16u;
            s[g] = *reinterpret_cast<const device float4*>(state + (ulong(bh) * K + r) * V + col4);
        }

        threadgroup float tg_k[3 * K];
        threadgroup float4 tg_e[3 * 16];

        for (uint step_i = 0u; step_i < uint(COUNT); ++step_i) {
            uint t = uint(path[step_i]);
            float forget = f_log[(t * B + b) * uint(H) + h];
            ulong kb = (ulong(t * B + b) * uint(H) + h) * 3ul * K;
            ulong eb = (ulong(t * B + b) * uint(H) + h) * 3ul * V;
            for (uint i = tid; i < 3u * K; i += 256u) tg_k[i] = k_log[kb + i];
            if (tid < 48u) tg_e[tid] = *reinterpret_cast<const device float4*>(e_log + eb + tid * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint c_idx = tid & 15u;
            float4 e0 = tg_e[0u * 16u + c_idx];
            float4 e1 = tg_e[1u * 16u + c_idx];
            float4 e2 = tg_e[2u * 16u + c_idx];
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                uint r = row0 + g * 16u;
                float4 cur = s[g] * forget;
                cur += tg_k[0u * K + r] * e0;
                cur += tg_k[1u * K + r] * e1;
                cur += tg_k[2u * K + r] * e2;
                s[g] = cur;
            }
            if (step_i + 1u < uint(COUNT)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            uint r = row0 + g * 16u;
            *reinterpret_cast<device float4*>(out_state + (ulong(bh) * K + r) * V + col4) = s[g];
        }
        """,
    )


def gdp_replay_deltas_path(
    state: mx.array,
    f_log: mx.array,
    k_log: mx.array,
    e_log: mx.array,
    path_indices: mx.array,
) -> mx.array:
    """Bit-exact commit of ANY accepted tree path `path_indices` from logged rank-3 deltas."""
    b, h, _, _ = state.shape
    count = int(path_indices.size)
    if count <= 0:
        return state
    return _gdp_replay_deltas_path_kernel()(
        inputs=[state, f_log, k_log, e_log, path_indices.astype(mx.int32).reshape(-1)],
        template=[("H", h), ("COUNT", count)],
        grid=(b * h * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[state.shape],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(None)
def _gdp_tree_step_delta_kernel():
    """Exact DFS-preorder branching-state GDP kernel with reusable `<=2`-slot stack (`1.69 MiB`)."""
    return mx.fast.metal_kernel(
        name="nano_gdp_tree_step_delta",
        input_names=[
            "q",
            "k",
            "v",
            "window",
            "conv",
            "decay",
            "a_log",
            "dt",
            "beta",
            "gate",
            "weight",
            "state",
            "parents",
            "child_counts",
        ],
        output_names=[
            "out",
            "win_log",
            "f_log",
            "k_log",
            "e_log",
            "stk_state",
            "stk_win",
        ],
        source="""
        constexpr uint K=128u, V=64u, W=4u*K+3u*V, D=uint(H)*W;
        uint tid=thread_position_in_threadgroup.x, lane=tid&31u, group=tid>>5u;
        uint bh=threadgroup_position_in_grid.x, b=bh/uint(H), h=bh%uint(H);
        uint B=state_shape[0];
        uint n_bh = B * uint(H);

        threadgroup float work[W], z[V];
        threadgroup float st_tg[32 * 65];
        threadgroup uchar tg_rem[16];
        if (tid < uint(L)) tg_rem[tid] = child_counts[tid];

        float s[4][4];
        uint ld_r = tid >> 4u;
        uint ld_c = (tid & 15u) * 4u;
        #pragma unroll
        for (uint r=0u; r<4u; r++) {
            auto src4 = reinterpret_cast<const device float4*>(state + (ulong(bh)*K + r*32u + ld_r)*V + ld_c);
            float4 v4 = src4[0];
            uint base_tg = ld_r * 65u + ld_c;
            st_tg[base_tg + 0u] = v4.x;
            st_tg[base_tg + 1u] = v4.y;
            st_tg[base_tg + 2u] = v4.z;
            st_tg[base_tg + 3u] = v4.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint c=0u; c<4u; c++) s[r][c] = st_tg[lane * 65u + group + 16u*c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float hist[2][3];
        uint columns[2];
        #pragma unroll
        for (uint u=0u; u<2u; u++) {
            uint j=tid+512u*u;
            uint col=j<K ? h*K+j : (j<4u*K ? uint(H)*K+h*3u*K+j-K : 4u*uint(H)*K+h*3u*V+j-4u*K);
            columns[u]=col;
            if (j<W) for (uint l=0u; l<3u; l++) hist[u][l]=float(window[(3u*b+l)*D+col]);
        }

        uint sp = 0u;
        int prev_node = -1;
        for (uint t=0u; t<uint(L); t++) {
            if (t > 0u) {
                int par = int(parents[t]);
                if (par != prev_node) {
                    // Returning from a leaf to saved branch point at top of DFS stack.
                    uint slot = sp - 1u;
                    #pragma unroll
                    for (uint u=0u; u<2u; u++) {
                        uint j = tid + 512u*u;
                        if (j < W) {
                            #pragma unroll
                            for (uint l=0u; l<3u; l++)
                                hist[u][l] = float(stk_win[((ulong(slot) * B + b) * 3ul + l) * D + columns[u]]);
                        }
                    }
                    #pragma unroll
                    for (uint r=0u; r<4u; r++) {
                        auto src4 = reinterpret_cast<const device float4*>(
                            stk_state + ((ulong(slot) * n_bh + bh) * K + r*32u + ld_r) * V + ld_c
                        );
                        float4 v4 = src4[0];
                        uint base_tg = ld_r * 65u + ld_c;
                        st_tg[base_tg + 0u] = v4.x;
                        st_tg[base_tg + 1u] = v4.y;
                        st_tg[base_tg + 2u] = v4.z;
                        st_tg[base_tg + 3u] = v4.w;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (uint c=0u; c<4u; c++) s[r][c] = st_tg[lane * 65u + group + 16u*c];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    uchar rem_after = tg_rem[par] - 1u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) tg_rem[par] = rem_after;
                    if (rem_after == 0u) sp--;
                } else {
                    // Moving down from parent to its first child: push parent iff more siblings remain.
                    uchar rem_after = tg_rem[par] - 1u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) tg_rem[par] = rem_after;
                    if (rem_after > 0u) {
                        uint slot = sp++;
                        #pragma unroll
                        for (uint u=0u; u<2u; u++) {
                            uint j = tid + 512u*u;
                            if (j < W) {
                                #pragma unroll
                                for (uint l=0u; l<3u; l++)
                                    stk_win[((ulong(slot) * B + b) * 3ul + l) * D + columns[u]] = bfloat(hist[u][l]);
                            }
                        }
                        #pragma unroll
                        for (uint r=0u; r<4u; r++) {
                            #pragma unroll
                            for (uint c=0u; c<4u; c++) st_tg[lane * 65u + group + 16u*c] = s[r][c];
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            uint base_tg = ld_r * 65u + ld_c;
                            auto dst4 = reinterpret_cast<device float4*>(
                                stk_state + ((ulong(slot) * n_bh + bh) * K + r*32u + ld_r) * V + ld_c
                            );
                            dst4[0] = float4(st_tg[base_tg+0u], st_tg[base_tg+1u], st_tg[base_tg+2u], st_tg[base_tg+3u]);
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }

            uint tok=b*uint(L)+t, pos=tok*uint(H)+h;
            #pragma unroll
            for (uint u=0u; u<2u; u++) {
                uint j=tid+512u*u, col=columns[u];
                if (j<W) {
                    float x=j<K ? float(q[tok*uint(H)*K+col]) :
                         (j<4u*K ? float(k[tok*3u*uint(H)*K+col-uint(H)*K]) : float(v[tok*3u*uint(H)*V+col-4u*uint(H)*K]));
                    win_log[(t*B + b)*D + col] = bfloat(x);
                    float sum=0.f;
                    #pragma unroll
                    for (uint l=0u; l<3u; l++) sum+=hist[u][l]*float(conv[col*4u+l]);
                    sum+=x*float(conv[col*4u+3u]);
                    work[j]=float(bfloat(sum/(1.f+exp(-sum))));
                    hist[u][0]=hist[u][1]; hist[u][1]=hist[u][2]; hist[u][2]=x;
                }
            }
            float d=float(decay[pos])+float(dt[h]);
            float forget=exp(-exp(float(a_log[h]))*(max(d,0.f)+log1p(exp(-abs(d)))));
            if (tid == 0u) f_log[(t*B + b)*uint(H) + h] = forget;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r=0u; r<4u; r++) for (uint c=0u; c<4u; c++) s[r][c]*=forget;
            #pragma unroll
            for (uint step=0u; step<3u; step++) {
                float key[4], norm=0.f;
                for (uint r=0u; r<4u; r++) {
                    key[r]=work[(1u+step)*K+32u*r+lane];
                    norm+=key[r]*key[r];
                }
                float inv=rsqrt(simd_sum(norm)+1e-6f);
                for (uint r=0u; r<4u; r++) key[r]*=inv;
                if (group == 0u) {
                    ulong kb = (ulong(t*B + b)*uint(H) + h)*3ul*K + step*K;
                    #pragma unroll
                    for (uint r=0u; r<4u; r++) k_log[kb + 32u*r + lane] = key[r];
                }
                float coef=1.f/(1.f+exp(-float(beta[pos*3u+step])));
                #pragma unroll
                for (uint c=0u; c<4u; c++) {
                    float sum=0.f;
                    for (uint r=0u; r<4u; r++) sum+=s[r][c]*key[r];
                    float err=(work[4u*K+step*V+group+16u*c]-simd_sum(sum))*coef;
                    if (lane == 0u) {
                        ulong eb = (ulong(t*B + b)*uint(H) + h)*3ul*V + step*V;
                        e_log[eb + group + 16u*c] = err;
                    }
                    for (uint r=0u; r<4u; r++) s[r][c]+=key[r]*err;
                }
            }
            float norm=0.f;
            for (uint r=0u; r<4u; r++) norm+=work[32u*r+lane]*work[32u*r+lane];
            float inv=rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
            #pragma unroll
            for (uint c=0u; c<4u; c++) {
                float sum=0.f;
                for (uint r=0u; r<4u; r++) sum+=work[32u*r+lane]*s[r][c];
                uint i=group+16u*c;
                float y=float(bfloat(simd_sum(sum)*inv));
                float g=float(gate[pos*V+i]);
                if (!lane) z[i]=y*(g/(1.f+exp(-g)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group==0u) {
                float scale=rsqrt(simd_sum(z[lane]*z[lane]+z[32u+lane]*z[32u+lane])/float(V)+1e-5f);
                for (uint i=lane; i<V; i+=32u) out[pos*V+i]=bfloat(z[i]*scale*float(weight[h*V+i]));
            }
            prev_node = int(t);
            if (uint(L)>1u && t+1u<uint(L)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


def gdp_tree_step_delta(
    q,
    k,
    v,
    window,
    conv,
    decay,
    a_log,
    dt,
    beta,
    gate,
    weight,
    state,
    parents: mx.array,
    child_counts: mx.array,
    max_stack: int = 2,
):
    """Run exact DFS branching-state GDP over a tree (`T <= 12`) and emit per-node rank-3 deltas."""
    b, t, h = decay.shape
    channels = h * (4 * 128 + 3 * 64)
    if (
        min(b, t, h) < 1
        or t > 16
        or state.shape != (b, h, 128, 64)
        or window.shape != (b, 3, channels)
        or conv.shape != (channels, 4)
        or q.shape != (b, t, h * 128)
        or k.shape != (b, t, h * 3 * 128)
        or v.shape != (b, t, h * 3 * 64)
        or beta.shape != (b, t, h * 3)
        or gate.shape != (b, t, h * 64)
        or a_log.shape != (h,)
        or dt.shape != (h,)
        or weight.shape != (h * 64,)
    ):
        raise ValueError("incompatible tree GDP input or state shape")
    stk_n = max(1, int(max_stack))
    out, wlog, flog, klog, elog, _stk_s, _stk_w = _gdp_tree_step_delta_kernel()(
        inputs=[
            q,
            k,
            v,
            window,
            conv,
            decay,
            a_log,
            dt,
            beta,
            gate,
            weight,
            state,
            parents.astype(mx.int8).reshape(-1),
            child_counts.astype(mx.uint8).reshape(-1),
        ],
        template=[("H", h), ("L", t)],
        grid=(b * h * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[
            gate.shape,
            (t, b, channels),
            (t, b, h),
            (t, b, h, 3, 128),
            (t, b, h, 3, 64),
            (stk_n, b, h, 128, 64),
            (stk_n, b, 3, channels),
        ],
        output_dtypes=[
            mx.bfloat16,
            mx.bfloat16,
            mx.float32,
            mx.float32,
            mx.float32,
            mx.float32,
            mx.bfloat16,
        ],
    )
    return out, wlog, flog, klog, elog


def gdp_step(
    q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state, save=False
):
    b, t, h = decay.shape
    channels = h * (4 * 128 + 3 * 64)
    if (
        min(b, t, h) < 1
        or state.shape != (b, h, 128, 64)
        or window.shape != (b, 3, channels)
        or conv.shape != (channels, 4)
        or q.shape != (b, t, h * 128)
        or k.shape != (b, t, h * 3 * 128)
        or v.shape != (b, t, h * 3 * 64)
        or beta.shape != (b, t, h * 3)
        or gate.shape != (b, t, h * 64)
        or a_log.shape != (h,)
        or dt.shape != (h,)
        or weight.shape != (h * 64,)
    ):
        raise ValueError("incompatible fused GDP input or batch state shape")
    lead = (t,) if save else ()
    return _gdp_fused_kernel()(
        inputs=[q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state],
        template=[("H", h), ("L", t), ("SAVE", save)],
        grid=(b * h * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[gate.shape, lead + window.shape, lead + state.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
    )


@lru_cache(None)
def _delta_kernel():
    # A SIMD group owns one value column. Its 32 lanes retain the entire
    # 128-element key axis in four registers per lane throughout the chunk.
    return mx.fast.metal_kernel(
        name="nano_delta_product",
        input_names=["q", "keys", "values", "g", "beta", "state"],
        output_names=["out", "next_state"],
        source="""
            constexpr uint R = (K+31)/32;
            uint tlen = q_shape[1];
            uint lane = thread_position_in_grid.x % 32;
            uint col = thread_position_in_grid.x / 32;
            uint vh = col / V, v = col % V;
            uint batch = vh / H, head = vh % H;
            float s[R];
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint i = r*32+lane;
                s[r] = i<K ? state[(vh*K+i)*V+v] : 0.f;
            }
            for (uint t=0; t<tlen; ++t) {
                uint pos = (batch*tlen+t)*H+head;
                float decay = exp(g[pos]);
                #pragma unroll
                for (uint r=0; r<R; ++r) s[r] *= decay;
                #pragma unroll
                for (uint step=0; step<3; ++step) {
                    uint j = pos*3+step;
                    float k[R], norm = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint i = r*32+lane;
                        k[r] = i<K ? float(keys[j*K+i]) : 0.f;
                        norm += k[r]*k[r];
                    }
                    float inv = rsqrt(simd_sum(norm)+1e-6f);
                    float dot = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        k[r] *= inv;
                        dot += s[r]*k[r];
                    }
                    float err = (float(values[j*V+v])-simd_sum(dot))*beta[j];
                    #pragma unroll
                    for (uint r=0; r<R; ++r) s[r] += k[r]*err;
                }
                float sum = 0, norm = 0;
                #pragma unroll
                for (uint r=0; r<R; ++r) {
                    uint i = r*32+lane;
                    float a = i<K ? float(q[pos*K+i]) : 0.f;
                    sum += a*s[r];
                    norm += a*a;
                }
                float y = simd_sum(sum)*rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
                if (!lane) out[pos*V+v] = T(y);
            }
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint i = r*32+lane;
                if (i<K) next_state[(vh*K+i)*V+v] = s[r];
            }
        """,
    )


@lru_cache(None)
def _conv_kernel():
    return mx.fast.metal_kernel(
        name="nano_causal_conv",
        input_names=["inputs", "filters"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint d = i % D, batch = i / (D * T);
            uint start = i + batch * (K - 1) * D;
            float sum = 0;
            #pragma unroll
            for (uint j=0; j<K; ++j)
                sum += float(inputs[start+j*D]) * float(filters[d*K+j]);
            out[i] = Out(sum / (1.f + exp(-sum)));
        """,
    )


def causal_conv(inputs, conv):
    b, n, d = inputs.shape
    t = n - conv.shape[1] + 1
    return _conv_kernel()(
        inputs=[inputs, conv],
        template=[("D", d), ("T", t), ("K", conv.shape[1]), ("Out", inputs.dtype)],
        grid=(b * t * d, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, d)],
        output_dtypes=[inputs.dtype],
    )[0]


@lru_cache(None)
def _fused_qkv_conv_kernel():
    """Zero-copy register-sliding length-4 causal conv1d + SiLU on separate (q, k, v, window)."""
    return mx.fast.metal_kernel(
        name="nano_fused_qkv_conv_k4",
        input_names=["q", "k", "v", "window", "filters"],
        output_names=["q_out", "k_out", "v_out", "new_window"],
        source="""
            constexpr uint TT = 64u;
            uint d = thread_position_in_grid.x;
            if (d >= uint(D)) return;
            uint n_t_blks = (uint(T) + TT - 1u) / TT;
            uint blk = thread_position_in_grid.y;
            uint batch = blk / n_t_blks;
            uint tb = (blk % n_t_blks) * TT;
            uint t_end = min(tb + TT, uint(T));

            uint seg = (d < uint(DQ)) ? 0u : ((d < uint(DQ + DK)) ? 1u : 2u);
            uint c_off = (seg == 0u) ? d : ((seg == 1u) ? (d - uint(DQ)) : (d - uint(DQ + DK)));
            uint seg_stride = (seg == 0u) ? uint(DQ) : ((seg == 1u) ? uint(DK) : uint(DV));
            const device Out* src_ptr = (seg == 0u) ? q : ((seg == 1u) ? k : v);
            device Out* dst_ptr = (seg == 0u) ? q_out : ((seg == 1u) ? k_out : v_out);

            float w0 = float(filters[d * 4u + 0u]);
            float w1 = float(filters[d * 4u + 1u]);
            float w2 = float(filters[d * 4u + 2u]);
            float w3 = float(filters[d * 4u + 3u]);

            ulong win_base = ulong(batch) * 3ul * uint(D) + d;
            ulong src_base = ulong(batch) * uint(T) * seg_stride + c_off;
            float x0 = (tb >= 3u)
                ? float(src_ptr[src_base + ulong(tb - 3u) * seg_stride])
                : float(window[win_base + ulong(tb + 0u) * uint(D)]);
            float x1 = (tb >= 2u)
                ? float(src_ptr[src_base + ulong(tb - 2u) * seg_stride])
                : float(window[win_base + ulong(tb + 1u) * uint(D)]);
            float x2 = (tb >= 1u)
                ? float(src_ptr[src_base + ulong(tb - 1u) * seg_stride])
                : float(window[win_base + ulong(tb + 2u) * uint(D)]);

            for (uint t = tb; t < t_end; ++t) {
                float x3 = float(src_ptr[src_base + ulong(t) * seg_stride]);
                float s = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                dst_ptr[src_base + ulong(t) * seg_stride] = Out(s / (1.0f + exp(-s)));
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
            if (t_end == uint(T)) {
                new_window[win_base + 0ul * uint(D)] = Out(x0);
                new_window[win_base + 1ul * uint(D)] = Out(x1);
                new_window[win_base + 2ul * uint(D)] = Out(x2);
            }
        """,
    )


@lru_cache(None)
def _fused_qkv_conv_packed_bf4_kernel():
    """Zero-copy strided `bfloat4` length-4 causal conv1d + SiLU directly on fused `qkv_gate` output."""
    return mx.fast.metal_kernel(
        name="nano_fused_qkv_conv_packed_bf4_k4",
        input_names=["packed", "window", "filters"],
        output_names=["q_out", "k_out", "v_out", "new_window"],
        source="""
            constexpr uint TT = 64u;
            uint d4 = thread_position_in_grid.x;
            uint d = d4 * 4u;
            if (d >= uint(D)) return;
            uint n_t_blks = (uint(T) + TT - 1u) / TT;
            uint blk = thread_position_in_grid.y;
            uint batch = blk / n_t_blks;
            uint tb = (blk % n_t_blks) * TT;
            uint t_end = min(tb + TT, uint(T));

            uint seg = (d < uint(DQ)) ? 0u : ((d < uint(DQ + DK)) ? 1u : 2u);
            uint c_off = (seg == 0u) ? d : ((seg == 1u) ? (d - uint(DQ)) : (d - uint(DQ + DK)));
            uint seg_stride = (seg == 0u) ? uint(DQ) : ((seg == 1u) ? uint(DK) : uint(DV));
            device bfloat* dst_ptr = (seg == 0u) ? q_out : ((seg == 1u) ? k_out : v_out);

            float4 f0 = float4(*(const device bfloat4*)(filters + (d + 0u) * 4u));
            float4 f1 = float4(*(const device bfloat4*)(filters + (d + 1u) * 4u));
            float4 f2 = float4(*(const device bfloat4*)(filters + (d + 2u) * 4u));
            float4 f3 = float4(*(const device bfloat4*)(filters + (d + 3u) * 4u));
            float4 w0 = float4(f0.x, f1.x, f2.x, f3.x);
            float4 w1 = float4(f0.y, f1.y, f2.y, f3.y);
            float4 w2 = float4(f0.z, f1.z, f2.z, f3.z);
            float4 w3 = float4(f0.w, f1.w, f2.w, f3.w);

            ulong win_base = ulong(batch) * 3ul * uint(D) + d;
            ulong src_base = ulong(batch) * uint(T) * uint(P_STRIDE) + d;
            ulong dst_base = ulong(batch) * uint(T) * seg_stride + c_off;

            auto ld_src = [&](uint t) -> float4 {
                return float4(*(const device bfloat4*)(packed + src_base + ulong(t) * uint(P_STRIDE)));
            };
            auto ld_win = [&](uint r) -> float4 {
                return float4(*(const device bfloat4*)(window + win_base + ulong(r) * uint(D)));
            };

            float4 x0 = (tb >= 3u) ? ld_src(tb - 3u) : ld_win(tb + 0u);
            float4 x1 = (tb >= 2u) ? ld_src(tb - 2u) : ld_win(tb + 1u);
            float4 x2 = (tb >= 1u) ? ld_src(tb - 1u) : ld_win(tb + 2u);

            for (uint t = tb; t < t_end; ++t) {
                float4 x3 = ld_src(t);
                float4 s = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                *(device bfloat4*)(dst_ptr + dst_base + ulong(t) * seg_stride) = bfloat4(s / (1.0f + exp(-s)));
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
            if (t_end == uint(T)) {
                *(device bfloat4*)(new_window + win_base + 0ul * uint(D)) = bfloat4(x0);
                *(device bfloat4*)(new_window + win_base + 1ul * uint(D)) = bfloat4(x1);
                *(device bfloat4*)(new_window + win_base + 2ul * uint(D)) = bfloat4(x2);
            }
        """,
    )


def fused_qkv_causal_conv_packed(packed, dq, dk, dv, window, conv):
    """Apply length-4 causal conv1d + SiLU directly over fused `[B, T, P_STRIDE]` `qkv_gate` output with zero copies."""
    b, t, p_stride = packed.shape
    d = dq + dk + dv
    if (
        p_stride < d
        or (p_stride % 4) != 0
        or (dq % 4) != 0
        or (dk % 4) != 0
        or (dv % 4) != 0
        or packed.dtype != mx.bfloat16
        or conv.shape != (d, 4)
        or window.shape != (b, 3, d)
    ):
        return fused_qkv_causal_conv(
            packed[..., :dq],
            packed[..., dq : dq + dk],
            packed[..., dq + dk : d],
            window,
            conv,
        )
    ny = b * ((t + 63) // 64)
    return _fused_qkv_conv_packed_bf4_kernel()(
        inputs=[mx.contiguous(packed), mx.contiguous(window), mx.contiguous(conv)],
        template=[
            ("D", d),
            ("DQ", dq),
            ("DK", dk),
            ("DV", dv),
            ("P_STRIDE", p_stride),
            ("T", t),
        ],
        grid=((((d // 4) + 255) // 256) * 256, ny, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, dq), (b, t, dk), (b, t, dv), window.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )


@lru_cache(None)
def _fused_qkv_conv_bf4_kernel():
    """Vectorized `bfloat4` length-4 causal conv1d + SiLU on separate `(q, k, v, window)`."""
    return mx.fast.metal_kernel(
        name="nano_fused_qkv_conv_bf4_k4",
        input_names=["q", "k", "v", "window", "filters"],
        output_names=["q_out", "k_out", "v_out", "new_window"],
        source="""
            constexpr uint TT = 64u;
            uint d4 = thread_position_in_grid.x;
            uint d = d4 * 4u;
            if (d >= uint(D)) return;
            uint n_t_blks = (uint(T) + TT - 1u) / TT;
            uint blk = thread_position_in_grid.y;
            uint batch = blk / n_t_blks;
            uint tb = (blk % n_t_blks) * TT;
            uint t_end = min(tb + TT, uint(T));

            uint seg = (d < uint(DQ)) ? 0u : ((d < uint(DQ + DK)) ? 1u : 2u);
            uint c_off = (seg == 0u) ? d : ((seg == 1u) ? (d - uint(DQ)) : (d - uint(DQ + DK)));
            uint seg_stride = (seg == 0u) ? uint(DQ) : ((seg == 1u) ? uint(DK) : uint(DV));
            ulong win_base = ulong(batch) * 3ul * uint(D) + d;
            ulong src_base = ulong(batch) * uint(T) * seg_stride + c_off;
            device bfloat* dst_ptr = (seg == 0u) ? q_out : ((seg == 1u) ? k_out : v_out);

            float4 w0 = float4(float(filters[(d+0u)*4u+0u]), float(filters[(d+1u)*4u+0u]), float(filters[(d+2u)*4u+0u]), float(filters[(d+3u)*4u+0u]));
            float4 w1 = float4(float(filters[(d+0u)*4u+1u]), float(filters[(d+1u)*4u+1u]), float(filters[(d+2u)*4u+1u]), float(filters[(d+3u)*4u+1u]));
            float4 w2 = float4(float(filters[(d+0u)*4u+2u]), float(filters[(d+1u)*4u+2u]), float(filters[(d+2u)*4u+2u]), float(filters[(d+3u)*4u+2u]));
            float4 w3 = float4(float(filters[(d+0u)*4u+3u]), float(filters[(d+1u)*4u+3u]), float(filters[(d+2u)*4u+3u]), float(filters[(d+3u)*4u+3u]));

            auto ld_src = [&](uint t) -> float4 {
                ulong off = src_base + ulong(t) * seg_stride;
                if (seg == 0u) return float4(float(q[off+0u]), float(q[off+1u]), float(q[off+2u]), float(q[off+3u]));
                if (seg == 1u) return float4(float(k[off+0u]), float(k[off+1u]), float(k[off+2u]), float(k[off+3u]));
                return float4(float(v[off+0u]), float(v[off+1u]), float(v[off+2u]), float(v[off+3u]));
            };
            auto ld_win = [&](uint r) -> float4 {
                auto p = window + win_base + ulong(r) * uint(D);
                return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
            };

            float4 x0 = (tb >= 3u) ? ld_src(tb - 3u) : ld_win(tb + 0u);
            float4 x1 = (tb >= 2u) ? ld_src(tb - 2u) : ld_win(tb + 1u);
            float4 x2 = (tb >= 1u) ? ld_src(tb - 1u) : ld_win(tb + 2u);

            for (uint t = tb; t < t_end; ++t) {
                float4 x3 = ld_src(t);
                float4 s = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                *(device bfloat4*)(dst_ptr + src_base + ulong(t) * seg_stride) = bfloat4(s / (1.0f + exp(-s)));
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
            if (t_end == uint(T)) {
                *(device bfloat4*)(new_window + win_base + 0ul * uint(D)) = bfloat4(x0);
                *(device bfloat4*)(new_window + win_base + 1ul * uint(D)) = bfloat4(x1);
                *(device bfloat4*)(new_window + win_base + 2ul * uint(D)) = bfloat4(x2);
            }
        """,
    )


def fused_qkv_causal_conv(q, k, v, window, conv):
    """Apply length-4 causal conv1d + SiLU directly across (q, k, v) without concat/split copies."""
    b, t, dq = q.shape
    dk, dv = k.shape[-1], v.shape[-1]
    d = dq + dk + dv
    if (
        conv.shape != (d, 4)
        or window.shape != (b, 3, d)
        or k.shape[:2] != (b, t)
        or v.shape[:2] != (b, t)
    ):
        raise ValueError("incompatible fused QKV causal conv shapes")
    ny = b * ((t + 63) // 64)
    if (
        q.dtype == mx.bfloat16
        and k.dtype == mx.bfloat16
        and v.dtype == mx.bfloat16
        and window.dtype == mx.bfloat16
        and (dq % 4) == 0
        and (dk % 4) == 0
        and (dv % 4) == 0
    ):
        return _fused_qkv_conv_bf4_kernel()(
            inputs=[
                mx.contiguous(q),
                mx.contiguous(k),
                mx.contiguous(v),
                mx.contiguous(window),
                mx.contiguous(conv),
            ],
            template=[("D", d), ("DQ", dq), ("DK", dk), ("DV", dv), ("T", t)],
            grid=((((d // 4) + 255) // 256) * 256, ny, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[q.shape, k.shape, v.shape, window.shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )
    return _fused_qkv_conv_kernel()(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(window),
            mx.contiguous(conv),
        ],
        template=[("D", d), ("DQ", dq), ("DK", dk), ("DV", dv), ("T", t), ("Out", q.dtype)],
        grid=(((d + 255) // 256) * 256, ny, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[q.shape, k.shape, v.shape, window.shape],
        output_dtypes=[q.dtype, k.dtype, v.dtype, window.dtype],
    )


@lru_cache(None)
def _wy_factors():
    # One SIMD group constructs a row of the strictly lower UT system.
    # Interleave a read-only query after each triple of reflections. The
    # fourth row reads the updated state and never contributes to an update.
    return mx.fast.metal_kernel(
        name="nano_wy_factors",
        input_names=["gram", "g", "beta"],
        output_names=["lower", "factors"],
        source="""
            uint batch = thread_position_in_grid.z, head = thread_position_in_grid.y;
            uint local = thread_position_in_grid.x;
            uint index = (batch*H+head)*C*1024 + local;
            uint chunk = index / 1024, i = local / 32 % 32, j = local % 32;
            uint t = (local/1024) * 8 + j/4;
            uint pos = (batch*T + t)*H + head;
            // A severe decay can erase later small terms in a prefix
            // sum. Multiply only the factors inside each causal interval.
            float decay = t < T ? exp(float(g[pos])) : 1.f;
            float incoming=1.f, pair=1.f, outgoing=1.f;
            #pragma unroll
            for (uint u=0; u<8; ++u) {
                float d=simd_broadcast(decay, ushort(4*u));
                if (u<=j/4) incoming*=d;
                if (j/4<u && u<=i/4) pair*=d;
                if (u>j/4) outgoing*=d;
            }
            float inv = rsqrt(gram[chunk*1024 + j*33]+1.e-6f);
            bool read = j%4==3;
            float gain = t>=T ? 0.f : read ? rsqrt(float(D)) : -float(beta[pos*3+j%4]);
            float a = simd_broadcast(gain*inv, ushort(i));
            lower[index] = j<i && !read ? a * inv * gram[index] * pair : 0.f;
            if (i==0) {
                float last = simd_broadcast(incoming, 31);
                uint offset = (chunk*32+j)*4;
                factors[offset] = read ? 0.f : -gain;
                factors[offset+1] = gain * inv * incoming;
                factors[offset+2] = read ? 0.f : inv * outgoing;
                factors[offset+3] = last;
            }
        """,
    )


@lru_cache(None)
def _wy_kernel():
    # Map an eight-token chunk (24 updates + 8 reads) to the 32 lanes.
    # Solve all RHS columns in parallel with the state held in registers.
    return mx.fast.metal_kernel(
        name="nano_wy_apply",
        input_names=["rows", "values", "lower", "factors", "state"],
        output_names=["out", "final"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint batch = thread_position_in_grid.z, head = thread_position_in_grid.y;
            uint bh = batch*H+head, v = thread_position_in_grid.x / 32;
            constexpr uint R = (D+31)/32;
            float s[R];
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint d = r*32+lane;
                s[r] = d<D ? state[(bh*D+d)*V+v] : 0.f;
            }
            for (uint c=0; c<C; ++c) {
                uint start = (bh*C+c)*32;
                auto f = factors+(start+lane)*4;
                uint t = c*8+lane/4, pos = (batch*T+t)*H+head;
                float u = 0;
                #pragma unroll
                for (uint j=0; j<32; ++j) {
                    float p = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint d = r*32+lane;
                        if (d<D) p += float(rows[(start+j)*D+d])*s[r];
                    }
                    float dot = simd_sum(p);
                    if (lane==j) u = dot*f[1];
                }
                if (lane%4!=3 && t<T)
                    u += f[0]*float(values[(pos*3+lane%4)*V+v]);
                // u = (I - lower)^-1 rhs, with query rows interleaved.
                #pragma unroll
                for (uint j=0; j<32; ++j)
                    if (j%4!=3)
                        u += lower[(start+lane)*32+j]*simd_broadcast(u, ushort(j));
                if (lane%4==3 && t<T) out[pos*V+v] = Out(u);
                float a = u*f[2];
                #pragma unroll
                for (uint r=0; r<R; ++r) s[r] *= f[3];
                #pragma unroll
                for (uint j=0; j<32; ++j) if (j%4!=3) {
                    float weight = simd_broadcast(a, ushort(j));
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint d = r*32+lane;
                        if (d<D) s[r] += weight*float(rows[(start+j)*D+d]);
                    }
                }
            }
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint d = r*32+lane;
                if (d<D) final[(bh*D+d)*V+v] = s[r];
            }
        """,
    )


@lru_cache(None)
def _wy_kernel_tg():
    """Shared-SRAM 8-SG WY recurrence kernel (1.62x faster for D=128, V%8==0, BF16)."""
    return mx.fast.metal_kernel(
        name="nano_wy_apply_tg",
        input_names=["rows", "values", "lower", "factors", "state"],
        output_names=["out", "final"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint SG = 8u, R = 4u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint batch = threadgroup_position_in_grid.z, head = threadgroup_position_in_grid.y;
            uint bh = batch * H + head;
            uint v = threadgroup_position_in_grid.x * SG + sg;
            float s[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r)
                s[r] = state[(bh * 128u + r * 32u + lane) * V + v];

            threadgroup bfloat tg_rows[32 * 128];
            threadgroup float tg_lower[32 * 32];
            threadgroup float tg_f[32 * 4];

            for (uint c = 0; c < C; ++c) {
                uint start = (bh * C + c) * 32u;
                auto r_src = reinterpret_cast<const device bfloat4*>(rows + ulong(start) * 128ul);
                auto r_dst = reinterpret_cast<threadgroup bfloat4*>(tg_rows);
                #pragma unroll
                for (uint i = tid; i < 1024u; i += SG * 32u) r_dst[i] = r_src[i];
                auto l_src = reinterpret_cast<const device float4*>(lower + ulong(start) * 32ul);
                auto l_dst = reinterpret_cast<threadgroup float4*>(tg_lower);
                l_dst[tid] = l_src[tid];
                if (tid < 128u) tg_f[tid] = factors[ulong(start) * 4ul + tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint t = c * 8u + (lane >> 2u), pos = (batch * T + t) * H + head;
                float f0 = tg_f[lane * 4u + 0u];
                float f1 = tg_f[lane * 4u + 1u];
                float f2 = tg_f[lane * 4u + 2u];
                float f3 = tg_f[lane * 4u + 3u];

                float u = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 32u; ++j) {
                    float p = float(tg_rows[j * 128u + lane]) * s[0]
                            + float(tg_rows[j * 128u + 32u + lane]) * s[1]
                            + float(tg_rows[j * 128u + 64u + lane]) * s[2]
                            + float(tg_rows[j * 128u + 96u + lane]) * s[3];
                    float dot = simd_sum(p);
                    if (lane == j) u = dot * f1;
                }
                if ((lane & 3u) != 3u && t < T)
                    u += f0 * float(values[(pos * 3u + (lane & 3u)) * V + v]);
                #pragma unroll
                for (uint j = 0; j < 32u; ++j)
                    if ((j & 3u) != 3u)
                        u += tg_lower[lane * 32u + j] * simd_broadcast(u, ushort(j));
                if ((lane & 3u) == 3u && t < T) out[pos * V + v] = Out(u);
                float a = u * f2;
                #pragma unroll
                for (uint r = 0; r < R; ++r) s[r] *= f3;
                #pragma unroll
                for (uint j = 0; j < 32u; ++j) if ((j & 3u) != 3u) {
                    float weight = simd_broadcast(a, ushort(j));
                    s[0] += weight * float(tg_rows[j * 128u + lane]);
                    s[1] += weight * float(tg_rows[j * 128u + 32u + lane]);
                    s[2] += weight * float(tg_rows[j * 128u + 64u + lane]);
                    s[3] += weight * float(tg_rows[j * 128u + 96u + lane]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint r = 0; r < R; ++r)
                final[(bh * 128u + r * 32u + lane) * V + v] = s[r];
        """,
    )


def _chunk_delta(q, k, v, g, beta, state):
    b, t, h, d = q.shape
    width, chunks = v.shape[-1], (t + 7) // 8
    rows = mx.concatenate([k, q[..., None, :]], -2).swapaxes(1, 2)
    if t % 8:
        rows = mx.pad(rows, [(0, 0), (0, 0), (0, 8 - t % 8), (0, 0), (0, 0)])
    rows = mx.contiguous(rows.reshape(b * h * chunks, 32, d))
    # The model's BF16 operands are exactly representable in TF32. Normalize
    # *after* the Gram product. Split arbitrary FP32 inputs into high and
    # residual parts to avoid reduced-precision products on M5.
    z = rows.astype(mx.float32)
    if rows.dtype == mx.float32:
        hi = (z.view(mx.uint32) & 0xFFFFE000).view(mx.float32)
        lo = z - hi
        correction = mx.matmul(lo, hi.swapaxes(-1, -2))
        gram = (
            mx.matmul(hi, hi.swapaxes(-1, -2))
            + correction
            + correction.swapaxes(-1, -2)
        )
    else:
        gram = mx.matmul(z, z.swapaxes(-1, -2))
    dims = [("C", chunks), ("T", t), ("H", h), ("D", d)]
    lower, factors = _wy_factors()(
        inputs=[gram, g, beta],
        template=dims,
        grid=(chunks * 1024, h, b),
        threadgroup=(256, 1, 1),
        output_shapes=[gram.shape, (len(rows), 32, 4)],
        output_dtypes=[mx.float32, mx.float32],
    )
    if d == 128 and width % 8 == 0 and rows.dtype == mx.bfloat16:
        return _wy_kernel_tg()(
            inputs=[rows, v, lower, factors, state],
            template=[*dims, ("V", width), ("Out", v.dtype)],
            grid=((width // 8) * 256, h, b),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, h, width), state.shape],
            output_dtypes=[v.dtype, mx.float32],
        )
    return _wy_kernel()(
        inputs=[rows, v, lower, factors, state],
        template=[*dims, ("V", width), ("Out", v.dtype)],
        grid=(width * 32, h, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, h, width), state.shape],
        output_dtypes=[v.dtype, mx.float32],
    )


def delta_product(q, k, v, g, beta, state):
    b, t, h, d = q.shape
    width = v.shape[-1]
    if (
        k.shape != (b, t, h, 3, d)
        or v.shape != (b, t, h, 3, width)
        or g.shape != (b, t, h)
        or beta.shape != (b, t, h, 3)
        or state.shape != (b, h, d, width)
    ):
        raise ValueError("invalid three-step delta product shapes")
    if t >= 16:
        if (
            mpp_enabled()
            and mx.default_device() == mx.gpu
            and d == 128
            and width == 64
            and q.dtype == mx.bfloat16
            and k.dtype == mx.bfloat16
            and v.dtype == mx.bfloat16
            and os.environ.get("LAMQ_M5_MPP_GDP", "1") != "0"
        ):
            return mpp_chunk_delta(q, k, v, g, beta, state)
        return _chunk_delta(q, k, v, g, beta, state)
    return _delta_kernel()(
        inputs=[q, k, v, g, beta, state],
        template=[("K", d), ("H", h), ("V", width), ("T", v.dtype)],
        grid=(b * h * width * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, h, width), state.shape],
        output_dtypes=[v.dtype, mx.float32],
    )


@lru_cache(None)
def _fp8_book():
    return mx.from_fp8(mx.arange(256).astype(mx.uint8), mx.float32)


def clear_constants():
    # Cached arrays retain their creating MLX stream (notably in the server).
    for constant in (_paley, _signs, _fp8_book, mixed_shifts):
        constant.cache_clear()


def _cache_args(x):
    if isinstance(x, tuple):
        return list(x)
    return [x, mx.ones((1,))]


def _read_cache(name, width):
    return f"""(FP8 ? lut[uint({name}[key*D+d])] * (E8M0 ? as_type<float>(uint({name}_scale[key*(D/{width})+d/{width}]) << 23) : float({name}_scale[key*(D/{width})+d/{width}]))
                   : float({name}[key*D+d]))"""


@lru_cache(None)
def _index_kernel():
    """Fast non-MPP DSA indexer kernel using bit-shift E4M3 decode and shared key reads for T<=8."""
    return mx.fast.metal_kernel(
        name="nano_index_scores",
        input_names=["q", "k", "k_scale", "weights", "cursor"],
        output_names=["scores"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint R = (D + 31u) / 32u;
            uint lane = thread_position_in_grid.x & 31u;
            uint j = thread_position_in_grid.x >> 5;
            uint batch = thread_position_in_grid.y;
            uint pos0 = cursor[0];
            uint count = pos0 + T;
            if (j >= count) return;
            ulong key = ulong(batch) * uint(k_shape[1]) + j;
            float ks_row = (FP8 && BLOCK == D) ? (E8M0 ? as_type<float>((uint(k_scale[key]) + 8u) << 23) : (256.0f * float(k_scale[key]))) : 1.0f;
            float kv[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                uint d = r * 32u + lane;
                if (d < uint(D)) {
                    if (FP8) {
                        ushort raw = ushort(k[key * uint(D) + d]);
                        float dec = float(as_type<half>(ushort(((raw & 127u) << 7) | ((raw & 128u) << 8))));
                        ulong sidx = key * (uint(D) / uint(BLOCK)) + d / uint(BLOCK);
                        float ks = (BLOCK == D) ? ks_row : (E8M0 ? as_type<float>((uint(k_scale[sidx]) + 8u) << 23) : (256.0f * float(k_scale[sidx])));
                        kv[r] = dec * ks;
                    } else {
                        kv[r] = float(k[key * uint(D) + d]);
                    }
                } else {
                    kv[r] = 0.0f;
                }
            }
            #pragma unroll
            for (uint tok = 0; tok < T; ++tok) {
                uint row = batch * T + tok;
                if (j > pos0 + tok) {
                    if (!lane) scores[ulong(row) * uint(STRIDE) + j] = -INFINITY;
                    continue;
                }
                float sum = 0.0f;
                for (uint h = 0; h < uint(H); ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint r = 0; r < R; ++r) {
                        uint d = r * 32u + lane;
                        if (d < uint(D)) dot += kv[r] * float(q[(ulong(row) * uint(H) + h) * uint(D) + d]);
                    }
                    sum += max(0.0f, simd_sum(dot)) * weights[ulong(row) * uint(H) + h];
                }
                if (!lane) scores[ulong(row) * uint(STRIDE) + j] = sum;
            }
        """,
    )


@lru_cache(None)
def _fast_index_u32_kernel():
    """Coalesced uint32 (4-byte/lane) threadgroup-Q FP8 indexer scorer for D=128, T<=8."""
    return mx.fast.metal_kernel(
        name="nano_fast_index_u32",
        input_names=["q", "k", "k_scale", "weights", "cursor"],
        output_names=["scores"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint KPG = 8u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint batch = threadgroup_position_in_grid.y;
            uint pos0 = cursor[0];
            uint n_keys = pos0 + T;
            uint stride = uint(STRIDE);
            uint j = threadgroup_position_in_grid.x * KPG + sg;

            threadgroup float tg_q[T * H * 128];
            threadgroup float tg_w[T * H];
            ulong q_base = ulong(batch) * T * H * 128u;
            ulong w_base = ulong(batch) * T * H;
            for (uint i = tid; i < T * H * 128u; i += KPG * 32u)
                tg_q[i] = float(q[q_base + i]);
            for (uint i = tid; i < T * H; i += KPG * 32u)
                tg_w[i] = weights[w_base + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (j >= n_keys) return;
            ulong key = ulong(batch) * uint(k_shape[1]) + j;
            float ks = E8M0 ? as_type<float>((uint(k_scale[key]) + 8u) << 23) : (256.0f * float(k_scale[key]));
            uint packed = reinterpret_cast<const device uint*>(k + key * 128ul)[lane];
            ushort b0 = ushort(packed & 255u);
            ushort b1 = ushort((packed >> 8u) & 255u);
            ushort b2 = ushort((packed >> 16u) & 255u);
            ushort b3 = ushort((packed >> 24u) & 255u);
            float4 kv = float4(
                float(as_type<half>(ushort(((b0 & 127u) << 7) | ((b0 & 128u) << 8)))),
                float(as_type<half>(ushort(((b1 & 127u) << 7) | ((b1 & 128u) << 8)))),
                float(as_type<half>(ushort(((b2 & 127u) << 7) | ((b2 & 128u) << 8)))),
                float(as_type<half>(ushort(((b3 & 127u) << 7) | ((b3 & 128u) << 8))))
            );

            #pragma unroll
            for (uint tok = 0u; tok < T; ++tok) {
                uint row = batch * T + tok;
                if (j > pos0 + tok) {
                    if (!lane) scores[ulong(row) * stride + j] = -INFINITY;
                    continue;
                }
                float sum = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < H; ++h) {
                    uint qoff = (tok * H + h) * 128u + lane * 4u;
                    float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + qoff);
                    float d = simd_sum(dot(kv, qv));
                    sum += max(0.0f, d) * tg_w[tok * H + h];
                }
                if (!lane) scores[ulong(row) * stride + j] = sum * ks;
            }
        """,
    )


@lru_cache(None)
def _radix_topk_kernel():
    """Exact 4-pass 32-bit IEEE-754 radix-histogram top-K with ascending-index tie-breaking."""
    return mx.fast.metal_kernel(
        name="nano_radix_topk_f32",
        input_names=["scores", "cursor"],
        output_names=["out_ids"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint NT = 256u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint row = threadgroup_position_in_grid.x;
            uint t_len = uint(scores_shape[1]);
            uint stride = uint(scores_shape[2]);
            uint n_keys = cursor[0] + t_len;
            if (n_keys > stride) n_keys = stride;
            const device float* row_scores = scores + ulong(row) * stride;
            device uint* row_out = out_ids + ulong(row) * uint(K);

            if (n_keys <= uint(K)) {
                for (uint j = tid; j < uint(K); j += NT)
                    row_out[j] = (j < n_keys) ? j : 0u;
                return;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint scan_buf[9];
            threadgroup uint prefix_tg;
            threadgroup uint rem_tg;
            threadgroup uint gt_count_tg;

            if (tid == 0u) {
                prefix_tg = 0u;
                rem_tg = uint(K);
                gt_count_tg = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 4u; ++pass) {
                uint shift = 24u - pass * 8u;
                uint mask_hi = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
                uint pref = prefix_tg;
                uint rem = rem_tg;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = tid; j < n_keys; j += NT) {
                    uint bits = as_type<uint>(row_scores[j]);
                    if (bits == 0x80000000u) bits = 0u;
                    uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                    if ((key & mask_hi) == pref) {
                        uint bin = (key >> shift) & 255u;
                        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint rbin = 255u - tid;
                uint c = atomic_load_explicit(&hist[rbin], memory_order_relaxed);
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
                if (exc_hi < rem && inc_hi >= rem) {
                    prefix_tg = pref | (rbin << shift);
                    rem_tg = rem - exc_hi;
                    gt_count_tg += exc_hi;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint thr = prefix_tg;
            uint n_gt = gt_count_tg;
            uint need_eq = uint(K) - n_gt;
            uint gt_so_far = 0u;
            uint eq_so_far = 0u;

            for (uint base = 0u; base < n_keys; base += NT) {
                if (gt_so_far >= n_gt && eq_so_far >= need_eq) break;
                uint j = base + tid;
                bool is_gt = false;
                bool is_eq = false;
                if (j < n_keys) {
                    uint bits = as_type<uint>(row_scores[j]);
                    if (bits == 0x80000000u) bits = 0u;
                    uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                    is_gt = (key > thr);
                    is_eq = (key == thr);
                }
                uint my_gt = (is_gt && gt_so_far < n_gt) ? 1u : 0u;
                uint my_eq = (is_eq && eq_so_far < need_eq) ? 1u : 0u;
                uint packed = my_gt | (my_eq << 16u);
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
                if (my_gt) {
                    uint rank = gt_so_far + (off & 0xFFFFu);
                    if (rank < n_gt) row_out[rank] = j;
                } else if (my_eq) {
                    uint rank = eq_so_far + (off >> 16u);
                    if (rank < need_eq) row_out[n_gt + rank] = j;
                }
                uint tot = scan_buf[8];
                gt_so_far += (tot & 0xFFFFu);
                eq_so_far += (tot >> 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
    )


@lru_cache(None)
def _topk_hist11_stage1_kernel():
    """Stage 1 of parallel top-K: P threadgroups per row build local 11-bit histograms."""
    return mx.fast.metal_kernel(
        name="nano_topk_hist11_s1",
        input_names=["scores", "cursor"],
        output_names=["part_hist"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint NT = 256u;
            uint tid = thread_position_in_threadgroup.x;
            uint p = threadgroup_position_in_grid.x;
            uint row = threadgroup_position_in_grid.y;
            uint t_len = uint(scores_shape[1]);
            uint stride = uint(scores_shape[2]);
            uint n_keys = cursor[0] + t_len;
            if (n_keys > stride) n_keys = stride;
            if (n_keys <= uint(K)) return;

            uint chunk = (n_keys + uint(P) - 1u) / uint(P);
            uint s0 = min(p * chunk, n_keys);
            uint s1 = min(s0 + chunk, n_keys);
            const device float* row_scores = scores + ulong(row) * stride;

            threadgroup atomic_uint hist[2048];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i)
                atomic_store_explicit(&hist[tid + i * NT], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = s0 + tid; j < s1; j += NT) {
                uint bits = as_type<uint>(row_scores[j]);
                if (bits == 0x80000000u) bits = 0u;
                uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                atomic_fetch_add_explicit(&hist[key >> 21u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device uint* dst = part_hist + (ulong(row) * uint(P) + p) * 2048ul;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i)
                dst[tid + i * NT] = atomic_load_explicit(&hist[tid + i * NT], memory_order_relaxed);
        """,
    )


@lru_cache(None)
def _topk_hist11_stage2_kernel():
    """Stage 2 of parallel top-K: reduce P partial histograms -> threshold bin & per-TG offsets."""
    return mx.fast.metal_kernel(
        name="nano_topk_hist11_s2",
        input_names=["part_hist", "cursor"],
        output_names=["meta", "tg_offs"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint NT = 256u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint row = threadgroup_position_in_grid.y;
            uint n_keys = cursor[0] + uint(TLEN);
            if (n_keys > uint(STRIDE)) n_keys = uint(STRIDE);

            if (n_keys <= uint(K)) {
                if (tid == 0u) {
                    meta[row * 4u + 0u] = 0u;
                    meta[row * 4u + 1u] = 0u;
                    meta[row * 4u + 2u] = 0u;
                    meta[row * 4u + 3u] = n_keys;
                }
                return;
            }

            const device uint* ph = part_hist + ulong(row) * uint(P) * 2048ul;
            threadgroup uint scan_buf[9];
            threadgroup uint thr_tg;
            threadgroup uint ngt_tg;
            threadgroup uint neq_tg;
            threadgroup uint tg_gt_cnt[P];
            threadgroup uint tg_eq_cnt[P];

            if (tid == 0u) {
                thr_tg = 0u;
                ngt_tg = 0u;
                neq_tg = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gt_acc = 0u;
            for (uint blk = 0u; blk < 8u; ++blk) {
                uint rbin = 2047u - (blk * NT + tid);
                uint c = 0u;
                for (uint p = 0u; p < uint(P); ++p) c += ph[ulong(p) * 2048ul + rbin];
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

            uint thr = thr_tg;
            uint p_idx = tid >> 3u;
            uint sub = tid & 7u;
            uint gt_part = 0u;
            if (p_idx < uint(P)) {
                const device uint* php = ph + ulong(p_idx) * 2048ul;
                for (uint b = thr + 1u + sub; b < 2048u; b += 8u) gt_part += php[b];
            }
            gt_part += simd_shuffle_xor(gt_part, 1u);
            gt_part += simd_shuffle_xor(gt_part, 2u);
            gt_part += simd_shuffle_xor(gt_part, 4u);
            if (sub == 0u && p_idx < uint(P)) {
                tg_gt_cnt[p_idx] = gt_part;
                tg_eq_cnt[p_idx] = ph[ulong(p_idx) * 2048ul + thr];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < uint(P)) {
                uint go = simd_prefix_exclusive_sum(tg_gt_cnt[tid]);
                uint eo = simd_prefix_exclusive_sum(tg_eq_cnt[tid]);
                device uint* dst = tg_offs + (ulong(row) * uint(P) + tid) * 2ul;
                dst[0] = go;
                dst[1] = eo;
            }
            if (tid == 0u) {
                meta[row * 4u + 0u] = thr;
                meta[row * 4u + 1u] = ngt_tg;
                meta[row * 4u + 2u] = neq_tg;
                meta[row * 4u + 3u] = n_keys;
            }
        """,
    )


@lru_cache(None)
def _topk_hist11_stage3_kernel():
    """Stage 3 of parallel top-K: P threadgroups scatter >thr winners and ==thr candidates deterministically."""
    return mx.fast.metal_kernel(
        name="nano_topk_hist11_s3",
        input_names=["scores", "meta", "tg_offs"],
        output_names=["gt_ids", "eq_keys", "eq_ids"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint NT = 256u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint p = threadgroup_position_in_grid.x;
            uint row = threadgroup_position_in_grid.y;
            uint stride = uint(scores_shape[2]);

            uint thr = meta[row * 4u + 0u];
            uint n_eq = meta[row * 4u + 2u];
            uint n_keys = meta[row * 4u + 3u];
            if (n_keys <= uint(K)) return;

            uint gt_base = tg_offs[(ulong(row) * uint(P) + p) * 2ul + 0u];
            uint eq_base = tg_offs[(ulong(row) * uint(P) + p) * 2ul + 1u];
            bool collect_eq = (n_eq <= uint(EQ_CAP));

            uint chunk = (n_keys + uint(P) - 1u) / uint(P);
            uint s0 = min(p * chunk, n_keys);
            uint s1 = min(s0 + chunk, n_keys);
            const device float* row_scores = scores + ulong(row) * stride;
            device uint* row_gt = gt_ids + ulong(row) * uint(K);
            device uint* row_eqk = eq_keys + ulong(row) * uint(EQ_CAP);
            device uint* row_eqi = eq_ids + ulong(row) * uint(EQ_CAP);

            threadgroup uint scan_buf[9];
            uint gt_so_far = 0u;
            uint eq_so_far = 0u;

            for (uint base = s0; base < s1; base += NT) {
                uint j = base + tid;
                uint key = 0u;
                bool is_gt = false;
                bool is_eq = false;
                if (j < s1) {
                    uint bits = as_type<uint>(row_scores[j]);
                    if (bits == 0x80000000u) bits = 0u;
                    key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                    uint bin = key >> 21u;
                    is_gt = (bin > thr);
                    is_eq = collect_eq && (bin == thr);
                }
                uint packed = (is_gt ? 1u : 0u) | (is_eq ? (1u << 16u) : 0u);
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
                    row_gt[gt_base + gt_so_far + (off & 0xFFFFu)] = j;
                } else if (is_eq) {
                    uint pos = eq_base + eq_so_far + (off >> 16u);
                    row_eqk[pos] = key;
                    row_eqi[pos] = j;
                }
                uint tot = scan_buf[8];
                gt_so_far += (tot & 0xFFFFu);
                eq_so_far += (tot >> 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
    )


@lru_cache(None)
def _topk_hist11_stage4_kernel():
    """Stage 4 of parallel top-K: exact 3x7-bit radix finish on compact pivot bin (with full fallback)."""
    return mx.fast.metal_kernel(
        name="nano_topk_hist11_s4",
        input_names=["scores", "meta", "gt_ids", "eq_keys", "eq_ids"],
        output_names=["out_ids"],
        compile_options={"math_mode": "fast"},
        source="""
            constexpr uint NT = 256u;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u, sg = tid >> 5u;
            uint row = threadgroup_position_in_grid.y;
            uint stride = uint(scores_shape[2]);

            uint thr_bin = meta[row * 4u + 0u];
            uint n_gt = meta[row * 4u + 1u];
            uint n_eq = meta[row * 4u + 2u];
            uint n_keys = meta[row * 4u + 3u];
            device uint* row_out = out_ids + ulong(row) * uint(K);

            if (n_keys <= uint(K)) {
                for (uint j = tid; j < uint(K); j += NT)
                    row_out[j] = (j < n_keys) ? j : 0u;
                return;
            }

            const device uint* row_gt = gt_ids + ulong(row) * uint(K);
            for (uint j = tid; j < n_gt; j += NT) row_out[j] = row_gt[j];

            uint need = uint(K) - n_gt;
            if (need == 0u) return;

            bool compact = (n_eq <= uint(EQ_CAP));
            const device uint* row_eqk = eq_keys + ulong(row) * uint(EQ_CAP);
            const device uint* row_eqi = eq_ids + ulong(row) * uint(EQ_CAP);
            if (compact && n_eq == need) {
                for (uint j = tid; j < need; j += NT) row_out[n_gt + j] = row_eqi[j];
                return;
            }

            const device float* row_scores = scores + ulong(row) * stride;
            threadgroup atomic_uint hist[128];
            threadgroup uint scan_buf[9];
            threadgroup uint prefix_tg;
            threadgroup uint rem_tg;
            threadgroup uint eq_gt_tg;

            if (tid == 0u) {
                prefix_tg = thr_bin << 21u;
                rem_tg = need;
                eq_gt_tg = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 3u; ++pass) {
                uint shift = 14u - pass * 7u;
                uint mask_hi = (~0u << (21u - pass * 7u));
                uint pref = prefix_tg;
                uint rem = rem_tg;
                if (tid < 128u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (compact) {
                    for (uint j = tid; j < n_eq; j += NT) {
                        uint key = row_eqk[j];
                        if ((key & mask_hi) == pref) {
                            uint bin = (key >> shift) & 127u;
                            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                        }
                    }
                } else {
                    for (uint j = tid; j < n_keys; j += NT) {
                        uint bits = as_type<uint>(row_scores[j]);
                        if (bits == 0x80000000u) bits = 0u;
                        uint key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                        if ((key & mask_hi) == pref) {
                            uint bin = (key >> shift) & 127u;
                            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
                        }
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
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint thr_key = prefix_tg;
            uint n_eq_gt = eq_gt_tg;
            uint need_tie = need - n_eq_gt;
            uint gt_so_far = 0u;
            uint tie_so_far = 0u;
            uint scan_len = compact ? n_eq : n_keys;

            for (uint base = 0u; base < scan_len; base += NT) {
                if (gt_so_far >= n_eq_gt && tie_so_far >= need_tie) break;
                uint i = base + tid;
                uint idx_val = i;
                bool is_gt = false;
                bool is_tie = false;
                if (i < scan_len) {
                    uint key;
                    if (compact) {
                        key = row_eqk[i];
                        idx_val = row_eqi[i];
                        is_gt = (key > thr_key);
                        is_tie = (key == thr_key);
                    } else {
                        uint bits = as_type<uint>(row_scores[i]);
                        if (bits == 0x80000000u) bits = 0u;
                        key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                        if ((key >> 21u) == thr_bin) {
                            is_gt = (key > thr_key);
                            is_tie = (key == thr_key);
                        }
                    }
                }
                uint my_gt = (is_gt && gt_so_far < n_eq_gt) ? 1u : 0u;
                uint my_tie = (is_tie && tie_so_far < need_tie) ? 1u : 0u;
                uint packed = my_gt | (my_tie << 16u);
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
                if (my_gt) {
                    uint rank = gt_so_far + (off & 0xFFFFu);
                    if (rank < n_eq_gt) row_out[n_gt + rank] = idx_val;
                } else if (my_tie) {
                    uint rank = tie_so_far + (off >> 16u);
                    if (rank < need_tie) row_out[n_gt + n_eq_gt + rank] = idx_val;
                }
                uint tot = scan_buf[8];
                gt_so_far += (tot & 0xFFFFu);
                tie_so_far += (tot >> 16u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
    )


def _parallel_radix_topk(scores: mx.array, cursor: mx.array, topk: int) -> mx.array:
    b, t, stride = scores.shape
    rows = b * t
    p = 32
    eq_cap = 8192
    part_hist = _topk_hist11_stage1_kernel()(
        inputs=[scores, cursor],
        template=[("K", topk), ("P", p)],
        grid=(p * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, p, 2048)],
        output_dtypes=[mx.uint32],
    )[0]
    meta, tg_offs = _topk_hist11_stage2_kernel()(
        inputs=[part_hist, cursor],
        template=[("K", topk), ("P", p), ("TLEN", t), ("STRIDE", stride)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 4), (rows, p, 2)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    gt_ids, eq_keys, eq_ids = _topk_hist11_stage3_kernel()(
        inputs=[scores, meta, tg_offs],
        template=[("K", topk), ("P", p), ("EQ_CAP", eq_cap)],
        grid=(p * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, topk), (rows, eq_cap), (rows, eq_cap)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    return _topk_hist11_stage4_kernel()(
        inputs=[scores, meta, gt_ids, eq_keys, eq_ids],
        template=[("K", topk), ("EQ_CAP", eq_cap)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, topk)],
        output_dtypes=[mx.uint32],
    )[0]


def _radix_topk(scores: mx.array, cursor: mx.array, topk: int) -> mx.array:
    b, t, stride = scores.shape
    if (
        stride >= 16384
        and topk <= 4096
        and os.environ.get("LAMQ_M5_PARALLEL_TOPK", "1") != "0"
    ):
        return _parallel_radix_topk(scores, cursor, topk)
    return _radix_topk_kernel()(
        inputs=[scores, cursor],
        template=[("K", topk)],
        grid=(b * t * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, topk)],
        output_dtypes=[mx.uint32],
    )[0]


def _prefix(cache, start, end):
    if not isinstance(cache, tuple):
        return cache[:, start:end].astype(mx.float32)
    codes, scales = (v[:, start:end] for v in cache)
    scales = _decode_scale(scales)
    values = mx.from_fp8(codes, mx.float32).reshape(*scales.shape, -1)
    return (values * scales[..., None]).reshape(codes.shape)


@lru_cache(None)
def _reduce_scores():
    return mx.fast.metal_kernel(
        name="nano_index_reduce",
        input_names=["dots", "weights", "offset"],
        output_names=["scores"],
        source="""
            uint i = thread_position_in_grid.x;
            uint n = dots_shape[3], t = dots_shape[1];
            uint key = i%n, row = i/n;
            float sum = 0;
            #pragma unroll
            for (uint h=0; h<H; ++h)
                sum += max(0.f, dots[(row*H+h)*n+key])*weights[row*H+h];
            scores[i] = key + offset[0] <= offset[1] + row%t ? sum : -INFINITY;
        """,
    )


def _index_scores_and_maxima(
    q, keys, weights, position, block_width=0, *, cursor=None, stride=None
):
    b, t, h, d = q.shape
    fp8 = isinstance(keys, tuple)
    k_args = _cache_args(keys)
    block = d // k_args[1].shape[-1] if fp8 else d
    n_stride = (
        int(stride)
        if stride is not None
        else (int(k_args[0].shape[1]) if cursor is not None else position + t)
    )
    cur = cursor if cursor is not None else mx.array([position], mx.uint32)
    e8m0 = bool(fp8 and k_args[1].dtype == mx.uint8)
    use_static_mpp = (
        mpp_enabled()
        and q.dtype == mx.bfloat16
        and fp8
        and d == 128
        and h == 4
        and block == 128
        and block_width == 0
        and 1 <= t <= 16
        and (t >= 3 or n_stride >= 32768)
    )
    if (
        fp8
        and d == 128
        and block == 128
        and 1 <= t <= 8
        and h <= 8
        and block_width == 0
        and not use_static_mpp
        and (
            (t <= 2)
            or (t >= 3 and n_stride < 16384)
            or not mpp_enabled()
        )
    ):
        scores = _fast_index_u32_kernel()(
            inputs=[q, *k_args, weights, cur],
            template=[("T", t), ("H", h), ("STRIDE", n_stride), ("E8M0", e8m0)],
            grid=(((n_stride + 7) // 8) * 256, b, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, n_stride)],
            output_dtypes=[mx.float32],
        )[0]
        return scores, None
    if (
        mpp_enabled()
        and q.dtype == mx.bfloat16
        and d % 32 == 0
        and d <= 256
        and (not fp8 or k_args[1].shape[-1] == 1)
    ):
        return mpp_index_scores(
            q,
            keys,
            weights,
            position,
            block_width=0 if cursor is not None else block_width,
            cursor=cursor,
            stride=n_stride if cursor is not None else None,
        )
    if t <= 8:
        scores = _index_kernel()(
            inputs=[q, *k_args, weights, cur],
            template=[
                ("D", d),
                ("H", h),
                ("T", t),
                ("FP8", fp8),
                ("E8M0", e8m0),
                ("BLOCK", block),
                ("STRIDE", n_stride),
            ],
            grid=(32 * n_stride, b, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, n_stride)],
            output_dtypes=[mx.float32],
        )[0]
        return scores, None
    n = position + t
    query = q.astype(mx.float32).reshape(b, t * h, d)
    # Bound both the expanded FP8 keys and the per-head dot products.
    # Mask against absolute positions, including the last ragged key tile.
    width = max(1, min(8192, (1 << 20) // (b * d), (3 << 18) // (b * t * h)))
    parts = []
    for start in range(0, n, width):
        end = min(n, start + width)
        bank = _prefix(keys, start, end)
        dots = mx.matmul(query, bank.swapaxes(1, 2)).reshape(b, t, h, end - start)
        scores = _reduce_scores()(
            inputs=[dots, weights, mx.array([start, position], mx.uint32)],
            template=[("H", h)],
            grid=(b * t * (end - start), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, end - start)],
            output_dtypes=[mx.float32],
        )[0]
        parts.append(scores)
        if n > width:
            # Bound outstanding expanded key/dot tiles, then release all
            # scratch before allocating partition indices for this query.
            mx.async_eval(scores)
            if len(parts) > 2:
                mx.eval(parts[-3])
    if len(parts) == 1:
        return parts[0], None
    mx.eval(parts[-1])
    return mx.concatenate(parts, -1), None


def _index_scores(q, keys, weights, position):
    return _index_scores_and_maxima(q, keys, weights, position)[0]


@lru_cache(None)
def _apply_tree_mask_scores_kernel():
    """Mask non-ancestor tree sibling scores to `-INFINITY` in-place (1 TG, <1 us, works on all indexers)."""
    return mx.fast.metal_kernel(
        name="nano_apply_tree_mask_scores",
        input_names=["scores", "cursor", "tree_mask"],
        output_names=["out"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint n_stride = uint(STRIDE);
        uint t = uint(T);
        uint pos = cursor[0];
        uint total = uint(B_SZ) * t * n_stride;
        // Copy all scores? No — run per-element ONLY on the T*T tree slice via scatter?
        // Using standard Metal copy-with-mask for small slice? Wait: scores can be 262K floats!
        // Instead emit ONLY the (B, T, T) masked tail slice so caller slices via slice_update!
        if (tid < uint(B_SZ) * t * t) {
            uint b = tid / (t * t);
            uint rem = tid - b * t * t;
            uint row = rem / t;
            uint col = rem - row * t;
            uint k = pos + col;
            uint m = uint(tree_mask[row]);
            float v = (k < n_stride) ? scores[(ulong(b) * t + row) * n_stride + k] : -INFINITY;
            out[tid] = ((m >> col) & 1u) ? v : -INFINITY;
        }
        """,
    )


def _mask_tree_indexer_scores(
    scores: mx.array, cursor: mx.array, tree_mask: mx.array
) -> mx.array:
    """Apply `uint16 tree_mask[T]` to `(B, T, STRIDE)` indexer scores at `[cursor : cursor + T)` in <1 us."""
    b, t, n_stride = scores.shape
    tm = tree_mask.astype(mx.uint16).reshape(-1)
    masked_slice = _apply_tree_mask_scores_kernel()(
        inputs=[scores, cursor.astype(mx.uint32), tm],
        template=[("B_SZ", b), ("T", t), ("STRIDE", n_stride)],
        grid=(((b * t * t + 31) // 32) * 32, 1, 1),
        threadgroup=(min(256, ((b * t * t + 31) // 32) * 32), 1, 1),
        output_shapes=[(b, t, t)],
        output_dtypes=[scores.dtype],
    )[0]
    return mx.slice_update(scores, masked_slice, cursor.astype(mx.uint32), axes=[2])


def index_topk(q, keys, weights, position, topk, *, cursor=None, tree_mask=None):
    """Partition only visible scores. Bound scratch across query and key axes."""
    b, t, h, d = q.shape
    data = _cache_args(keys)[0]
    if data.shape[-1] != d or weights.shape != (b, t, h):
        raise ValueError("invalid index cache shape")
    fp8 = isinstance(keys, tuple)
    k_args = _cache_args(keys)
    if cursor is not None:
        # Compiled cursor-native sparse top-K: zero host syncs and zero graph splits.
        k_cap = int(data.shape[1])
        scores, _ = _index_scores_and_maxima(
            q, keys, weights, 0, block_width=0, cursor=cursor, stride=k_cap
        )
        if tree_mask is not None:
            scores = _mask_tree_indexer_scores(scores, cursor, tree_mask)
        return _radix_topk(scores, cursor, topk)
    n = position + t
    if n <= topk:
        return None
    if data.shape[1] < n:
        raise ValueError("invalid index cache shape")
    if t <= 16 and mx.default_device() == mx.gpu:
        cur = mx.array([position], mx.uint32)
        scores, _ = _index_scores_and_maxima(
            q, keys, weights, position, block_width=0, cursor=cur, stride=n
        )
        if tree_mask is not None:
            scores = _mask_tree_indexer_scores(scores, cur, tree_mask)
        return _radix_topk(scores, cur, topk)

    use_tiled_mpp = (
        mpp_enabled()
        and mx.default_device() == mx.gpu
        and q.dtype == mx.bfloat16
        and d % 32 == 0
        and d <= 256
        and h <= 16
        and (64 % h == 0)
        and topk <= 2048
        and n >= 2560
        and (not fp8 or k_args[1].shape[-1] == 1)
        and os.environ.get("LAMQ_M5_TILED_INDEXER", "1") != "0"
    )
    if use_tiled_mpp:
        # Zero-score-buffer key-tiled MPP FlashIndexer: chunk=512 halves key DRAM & maximizes Pass-3 reuse.
        chunk_cap = int(os.environ.get("LAMQ_M5_INDEX_CHUNK", "512"))
        chunk = max(1, min(chunk_cap, chunk_cap // max(1, b)))
        parts = []
        for start in range(0, t, chunk):
            end = min(start + chunk, t)
            if position + end <= topk:
                winners = mx.broadcast_to(
                    mx.arange(topk, dtype=mx.uint32), (b, end - start, topk)
                )
            else:
                winners, ovf = mpp_index_topk_prefill(
                    q[:, start:end], keys, weights[:, start:end], position + start, topk
                )
                mx.eval(winners, ovf)
                if bool(ovf.item()):
                    sub = max(1, (3 << 18) // (b * (position + end)))
                    sub_parts = []
                    for s0 in range(start, end, sub):
                        s1 = min(s0 + sub, end)
                        scores, maxima = _index_scores_and_maxima(
                            q[:, s0:s1],
                            keys,
                            weights[:, s0:s1],
                            position + s0,
                            block_width=0,
                        )
                        order = mx.argpartition(-scores, kth=topk, axis=-1)
                        w_sub = mx.contiguous(order[..., :topk])
                        mx.eval(w_sub)
                        sub_parts.append(w_sub)
                        del scores, maxima, order
                    winners = (
                        sub_parts[0]
                        if len(sub_parts) == 1
                        else mx.concatenate(sub_parts, axis=1)
                    )
            parts.append(winners)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    # Leave room for partition indices, key tiles and FP32 reductions.
    chunk = max(1, min(128 if n <= 4096 else 64, (3 << 18) // (b * n)))
    parts = []
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        if position + end <= topk:
            winners = mx.broadcast_to(
                mx.arange(topk, dtype=mx.uint32), (b, end - start, topk)
            )
        else:
            n_chunk = position + end
            bw = block_topk_width(n_chunk, topk)
            scores, maxima = _index_scores_and_maxima(
                q[:, start:end],
                keys,
                weights[:, start:end],
                position + start,
                block_width=bw or 0,
            )
            winners = (
                block_topk_indices(
                    scores, topk, block_maxima=maxima, block_width=bw
                )
                if bw is not None
                else None
            )
            if winners is None:
                order = mx.argpartition(-scores, kth=topk, axis=-1)
                winners = mx.contiguous(order[..., :topk])
                del order
            del scores, maxima
        if t > chunk:
            mx.eval(winners)
        parts.append(winners)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


@lru_cache(None)
def _shared_attention_kernel():
    """Shared-KV MQA kernel across all 16 query heads with optional Split-K (`S >= 1`)."""

    def load_pair(name, scale_expr, d_expr):
        # Align E4M3 bits with binary16 and fold the exponent bias into
        # the hoisted block scale. Exact for all 254 finite E4M3FN codes.
        return f"""(FP8 ? float2(
            float(as_type<half>(ushort(((ushort({name}[key*D+({d_expr})])&127u)<<7) | ((ushort({name}[key*D+({d_expr})])&128u)<<8)))),
            float(as_type<half>(ushort(((ushort({name}[key*D+({d_expr})+1u])&127u)<<7) | ((ushort({name}[key*D+({d_expr})+1u])&128u)<<8))))
        ) * ({scale_expr}) : float2(float({name}[key*D+({d_expr})]), float({name}[key*D+({d_expr})+1u])))"""

    return mx.fast.metal_kernel(
        name="nano_shared_sparse_mqa",
        compile_options={"math_mode": "fast"},
        input_names=["q", "k", "k_scale", "v", "v_scale", "ids", "cursor"],
        output_names=["part_out", "part_stats"],
        source=f"""
        constexpr uint BK = G * 8u, W = D / G, R = W / 8u, HEADS = 16u / G;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u, group = tid >> 5;
        uint row = threadgroup_position_in_grid.x;
        uint split = threadgroup_position_in_grid.y;
        uint batch = row / uint(q_shape[1]), end = cursor[0] + row % uint(q_shape[1]) + 1u;
        bool ranked = SPARSE && end > uint(ids_shape[2]);
        uint count = ranked ? uint(ids_shape[2]) : end;
        // Lane coordinates of two adjacent elements in an 8x8 fragment.
        uint r = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
        uint c = ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u;

        if (split * BK >= count) {{
            if (S > 1u && !lane) {{
                #pragma unroll
                for (uint h = 0; h < HEADS; ++h) {{
                    uint head = group * HEADS + h;
                    part_stats[((row * S + split) * 16u + head) * 2u + 0u] = -1.e30f;
                    part_stats[((row * S + split) * 16u + head) * 2u + 1u] = 0.0f;
                }}
            }}
            return;
        }}

        threadgroup float query[16 * D], prob[16][BK], scale[16];
        for (uint i = tid; i < 16u * D; i += G * 32u)
            query[i] = float(q[ulong(row) * 16u * D + i]) * rsqrt(float(D));
        simdgroup_float8x8 O[2][R];
        float peak[HEADS], mass[HEADS];
        #pragma unroll
        for (uint h = 0; h < HEADS; ++h) {{
            peak[h] = -1.e30f;
            mass[h] = 0.0f;
        }}
        #pragma unroll
        for (uint h = 0; h < 2u; ++h) {{
            #pragma unroll
            for (uint i = 0; i < R; ++i)
                O[h][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = split * BK; base < count; base += S * BK) {{
            // Each SIMD group gathers eight complete keys and multiplies
            // them by both eight-head query blocks before the next load.
            uint p = base + group * 8u + r;
            uint idx = p < count ? (ranked ? ids[ulong(row) * count + p] : p) : end;
            bool valid_k = idx < end;
            ulong key = ulong(batch) * uint(k_shape[1]) + idx;
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll_count(16)
            for (uint i = 0; i < D; i += 8u) {{
                ulong ks_i = key * (D / BLOCK) + i / BLOCK;
                float ks = (FP8 && valid_k) ? (E8M0 ? as_type<float>((uint(k_scale[ks_i]) + 8u) << 23) : (256.0f * float(k_scale[ks_i]))) : 1.0f;
                simdgroup_float8x8 K;
                if (valid_k) {{
                    float2 kv = {load_pair("k", "ks", "i + c")};
                    K.thread_elements()[0] = kv.x;
                    K.thread_elements()[1] = kv.y;
                }} else {{
                    K.thread_elements()[0] = 0.0f;
                    K.thread_elements()[1] = 0.0f;
                }}
                simdgroup_float8x8 Q0, Q1;
                simdgroup_load(Q0, query + i, D, ulong2(0), true);
                simdgroup_multiply_accumulate(S0, K, Q0, S0);
                simdgroup_load(Q1, query + 8u * D + i, D, ulong2(0), true);
                simdgroup_multiply_accumulate(S1, K, Q1, S1);
            }}
            prob[c][group * 8u + r] = valid_k ? S0.thread_elements()[0] : -1.e30f;
            prob[c + 1u][group * 8u + r] = valid_k ? S0.thread_elements()[1] : -1.e30f;
            prob[8u + c][group * 8u + r] = valid_k ? S1.thread_elements()[0] : -1.e30f;
            prob[8u + c + 1u][group * 8u + r] = valid_k ? S1.thread_elements()[1] : -1.e30f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reassign whole softmax rows to SIMD groups. Keep one peak
            // and denominator per head across all selected key blocks.
            #pragma unroll
            for (uint h = 0; h < HEADS; ++h) {{
                uint head = group * HEADS + h;
                float scores[BK / 32u], next = peak[h];
                #pragma unroll
                for (uint j = 0; j < BK / 32u; ++j) {{
                    scores[j] = prob[head][lane + 32u * j];
                    next = max(next, scores[j]);
                }}
                next = simd_max(next);
                float a = mass[h] > 0.0f ? exp(peak[h] - next) : 0.0f;
                float sum = 0.0f;
                #pragma unroll
                for (uint j = 0; j < BK / 32u; ++j) {{
                    float value = scores[j] > -1.e29f ? exp(scores[j] - next) : 0.0f;
                    prob[head][lane + 32u * j] = value;
                    sum += value;
                }}
                mass[h] = mass[h] * a + simd_sum(sum);
                peak[h] = next;
                if (!lane) scale[head] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint h = 0; h < 2u; ++h) {{
                float a = scale[h * 8u + r];
                #pragma unroll
                for (uint i = 0; i < R; ++i) {{
                    O[h][i].thread_elements()[0] *= a;
                    O[h][i].thread_elements()[1] *= a;
                }}
            }}
            // Shard the value dimension across groups. Every selected
            // value is loaded once and contributes to all sixteen heads.
            #pragma clang loop unroll_count(2)
            for (uint s = 0; s < BK / 8u; ++s) {{
                uint pv = base + s * 8u + r;
                uint idxv = pv < count ? (ranked ? ids[ulong(row) * count + pv] : pv) : end;
                bool valid_v = idxv < end;
                ulong key = ulong(batch) * uint(k_shape[1]) + idxv;
                simdgroup_float8x8 P0, P1;
                simdgroup_load(P0, &prob[0][s * 8u], BK);
                simdgroup_load(P1, &prob[8][s * 8u], BK);
                #pragma unroll
                for (uint i = 0; i < R; ++i) {{
                    ulong vs_i = key * (D / BLOCK) + (group * W + i * 8u) / BLOCK;
                    float vs = (FP8 && valid_v) ? (E8M0 ? as_type<float>((uint(v_scale[vs_i]) + 8u) << 23) : (256.0f * float(v_scale[vs_i]))) : 1.0f;
                    simdgroup_float8x8 V;
                    if (valid_v) {{
                        float2 vv = {load_pair("v", "vs", "group * W + i * 8u + c")};
                        V.thread_elements()[0] = vv.x;
                        V.thread_elements()[1] = vv.y;
                    }} else {{
                        V.thread_elements()[0] = 0.0f;
                        V.thread_elements()[1] = 0.0f;
                    }}
                    simdgroup_multiply_accumulate(O[0][i], P0, V, O[0][i]);
                    simdgroup_multiply_accumulate(O[1][i], P1, V, O[1][i]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (S == 1u) {{
            if (!lane) {{
                #pragma unroll
                for (uint h = 0; h < HEADS; ++h) scale[group * HEADS + h] = 1.0f / mass[h];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong offset = (ulong(row) * 16u + r) * D + group * W + c;
            #pragma unroll
            for (uint h = 0; h < 2u; ++h) {{
                float inv = scale[h * 8u + r];
                #pragma unroll
                for (uint i = 0; i < R; ++i) {{
                    part_out[offset + h * 8u * D + i * 8u] = OutT(O[h][i].thread_elements()[0] * inv);
                    part_out[offset + h * 8u * D + i * 8u + 1u] = OutT(O[h][i].thread_elements()[1] * inv);
                }}
            }}
        }} else {{
            if (!lane) {{
                #pragma unroll
                for (uint h = 0; h < HEADS; ++h) {{
                    uint head = group * HEADS + h;
                    part_stats[((row * S + split) * 16u + head) * 2u + 0u] = peak[h];
                    part_stats[((row * S + split) * 16u + head) * 2u + 1u] = mass[h];
                }}
            }}
            ulong offset = ((ulong(row) * S + split) * 16u + r) * D + group * W + c;
            #pragma unroll
            for (uint h = 0; h < 2u; ++h) {{
                #pragma unroll
                for (uint i = 0; i < R; ++i) {{
                    part_out[offset + h * 8u * D + i * 8u] = OutT(O[h][i].thread_elements()[0]);
                    part_out[offset + h * 8u * D + i * 8u + 1u] = OutT(O[h][i].thread_elements()[1]);
                }}
            }}
        }}
        """,
    )


@lru_cache(None)
def _shared_attention_reduce_kernel():
    """Combine `S` Split-K partial softmax states for 16-head shared-KV MQA."""
    return mx.fast.metal_kernel(
        name="nano_shared_sparse_mqa_reduce",
        compile_options={"math_mode": "fast"},
        input_names=["part_out", "part_stats"],
        output_names=["out"],
        source="""
        constexpr uint R = D / 32u;
        uint head_g = thread_position_in_grid.x >> 5;
        uint lane = thread_position_in_grid.x & 31u;
        uint row = head_g >> 4, head = head_g & 15u;
        float maxval = -1.e30f;
        float peaks[S], masses[S];
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            ulong st_idx = ((ulong(row) * S + s) * 16u + head) * 2u;
            peaks[s] = part_stats[st_idx];
            masses[s] = part_stats[st_idx + 1u];
            if (masses[s] > 0.0f) maxval = max(maxval, peaks[s]);
        }
        float denom = 0.0f;
        float acc[R] = {0.0f};
        #pragma unroll
        for (uint s = 0; s < S; ++s) {
            if (masses[s] > 0.0f) {
                float a = exp(peaks[s] - maxval);
                denom += a * masses[s];
                ulong base = ((ulong(row) * S + s) * 16u + head) * D;
                #pragma unroll
                for (uint r = 0; r < R; ++r)
                    acc[r] += a * part_out[base + r * 32u + lane];
            }
        }
        float inv = 1.0f / denom;
        ulong out_base = (ulong(row) * 16u + head) * D;
        #pragma unroll
        for (uint r = 0; r < R; ++r)
            out[out_base + r * 32u + lane] = T(acc[r] * inv);
        """,
    )


@lru_cache(None)
def _attention_kernel():
    # One threadgroup per query head. Each SIMD group computes an online
    # partial softmax, then group zero combines the partials in shared memory.
    return mx.fast.metal_kernel(
        name="nano_sparse_mqa",
        input_names=["q", "k", "k_scale", "v", "v_scale", "lut", "ids", "cursor"],
        output_names=["out"],
        source=f"""
            constexpr uint R = (D+31)/32;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid%32, group = tid/32;
            uint head = threadgroup_position_in_grid.x, row = head/H;
            uint batch = row/q_shape[1], end = cursor[0] + row%q_shape[1] + 1;
            bool ranked = SPARSE && end > ids_shape[2];
            uint count = ranked ? ids_shape[2] : end;
            float query[R], acc[R] = {{0}};
            #pragma unroll
            for (uint r=0; r<R; ++r) {{
                uint d = r*32+lane;
                query[r] = d<D ? float(q[head*D+d])*rsqrt(float(D)) : 0;
            }}
            float peak = -INFINITY, mass = 0;
            for (uint p=group; p<count; p+=G) {{
                uint j = ranked ? ids[row*count+p] : p;
                if (j>=end) continue;
                uint key = batch*k_shape[1]+j;
                float dot = 0;
                #pragma unroll
                for (uint r=0; r<R; ++r) {{
                    uint d = r*32+lane;
                    if (d<D) dot += query[r] * {_read_cache("k", "BLOCK")};
                }}
                float score = simd_sum(dot), next = max(peak,score);
                float a = exp(peak-next), b = exp(score-next);
                mass = mass*a+b;
                peak = next;
                #pragma unroll
                for (uint r=0; r<R; ++r) {{
                    uint d = r*32+lane;
                    if (d<D) acc[r] = a*acc[r] + b*{_read_cache("v", "BLOCK")};
                }}
            }}
            threadgroup float partial[G][R][32];
            threadgroup float2 stats[G];
            if (!lane) stats[group] = float2(peak,mass);
            #pragma unroll
            for (uint r=0; r<R; ++r) partial[group][r][lane] = acc[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group) return;
            float maxval = stats[0].x;
            for (uint i=1; i<G; ++i) maxval = max(maxval,stats[i].x);
            float denom = 0, sum[R] = {{0}};
            for (uint i=0; i<G; ++i) {{
                float a = exp(stats[i].x-maxval);
                denom += a * stats[i].y;
                #pragma unroll
                for (uint r=0; r<R; ++r) sum[r] += a*partial[i][r][lane];
            }}
            #pragma unroll
            for (uint r=0; r<R; ++r) {{
                uint d = r*32+lane;
                if (d<D) out[head*D+d] = T(sum[r]/denom);
            }}
        """,
    )


def sparse_mqa(q, keys, values, position=0, indices=None, cursor=None, *, tree_mask=None):
    """Single K/V head, no rotary encoding. Read selected cache rows in place."""
    b, t, h, d = q.shape
    k, v = _cache_args(keys), _cache_args(values)
    fp8 = isinstance(keys, tuple)
    if (
        k[0].shape != v[0].shape
        or k[0].shape[0] != b
        or k[0].shape[-1] != d
        or k[0].shape[1] < position + t
        or fp8 != isinstance(values, tuple)
    ):
        raise ValueError("incompatible K/V cache")
    if indices is not None and indices.shape[:2] != (b, t):
        raise ValueError("incompatible sparse attention indices")
    if indices is None and tree_mask is not None:
        # Dense tree attention (`pos + t <= 2048`): exact ancestor bitmask over `[pos .. pos + t)`.
        pos_i = int(cursor.item()) if cursor is not None else int(position)
        end = pos_i + t
        query = q.swapaxes(1, 2).astype(mx.float32)
        k_t = _prefix(keys, 0, end)[:, None]
        v_t = _prefix(values, 0, end)[:, None]
        tm_bits = tree_mask.astype(mx.uint16).reshape(t, 1)
        cols = mx.arange(t, dtype=mx.uint16).reshape(1, t)
        tree_ok = ((tm_bits >> cols) & mx.array(1, dtype=mx.uint16)) != 0
        if pos_i > 0:
            full_ok = mx.concatenate([mx.ones((t, pos_i), dtype=mx.bool_), tree_ok], axis=1)
        else:
            full_ok = tree_ok
        mask_f = mx.where(full_ok, mx.array(0.0, mx.float32), mx.array(-math.inf, mx.float32))[
            None, None, :, :
        ]
        out = mx.fast.scaled_dot_product_attention(
            query, k_t, v_t, scale=d**-0.5, mask=mask_f
        )
        return out.swapaxes(1, 2).astype(q.dtype)
    block = d // k[1].shape[-1] if fp8 else d
    shared = h == 16 and d in (128, 256) and block >= 8
    if indices is None and t > 1 and cursor is None and not (shared and t <= 8):
        # MLX aligns the last query with the last key for "causal". Slice
        # away unused cache capacity, including on a resumed prompt.
        end = position + t
        query = q.swapaxes(1, 2).astype(mx.float32)
        k_t = _prefix(keys, 0, end)[:, None]
        v_t = _prefix(values, 0, end)[:, None]
        # The M5 tensor path can round FP32 operands to TF32. For FP32
        # callers request the full-precision vector path (<=32 queries per
        # KV head). The model's BF16 prefill uses the full FlashAttention tile.
        vector = q.dtype == mx.float32 and d in (64, 96, 128, 192, 256, 512)
        step = max(1, 32 // h) if vector else (256 if (t > 256 and d >= 128) else t)
        parts = []
        for start in range(0, t, step):
            stop = min(t, start + step)
            part = mx.fast.scaled_dot_product_attention(
                query[:, :, start:stop],
                k_t[:, :, : position + stop],
                v_t[:, :, : position + stop],
                scale=d**-0.5,
                mask="causal",
            )
            if not vector and t > step:
                mx.eval(part)
            parts.append(part)
        return mx.concatenate(parts, 2).swapaxes(1, 2).astype(q.dtype)
    ids = (
        mx.zeros((1, 1, 1), mx.uint32) if indices is None else indices.astype(mx.uint32)
    )
    cur = mx.array([position], mx.uint32) if cursor is None else cursor
    e8m0 = bool(fp8 and k[1].dtype == mx.uint8 and v[1].dtype == mx.uint8)
    if (
        mpp_enabled()
        and mx.default_device() == mx.gpu
        and b == 1
        and t >= 16
        and h == 16
        and d == 256
        and fp8
        and e8m0
        and block == 128
        and indices is not None
        and cursor is None
        and q.dtype == mx.bfloat16
        and int(ids.shape[2]) % 64 == 0
        and (position + t) <= 327680
        and os.environ.get("LAMQ_M5_MPP_MQA", "1") != "0"
    ):
        return mpp_sparse_mqa_prefill(q, k[0], k[1], v[0], v[1], position, ids)
    if shared:
        rows = b * t
        if indices is not None:
            est = int(ids.shape[2]) if cursor is not None else min(position + t, int(ids.shape[2]))
        else:
            est = int(k[0].shape[1]) if cursor is not None else (position + t)
        if rows >= 16 or est <= 256:
            groups, splits = 16, 1
        elif d == 128:
            groups = 8
            splits = 8 if (rows <= 4 and est > 512) else 4
        else:
            groups = 16
            splits = 4 if est >= 512 else 1
        if splits == 1:
            return _shared_attention_kernel()(
                inputs=[q, *k, *v, ids, cur],
                template=[
                    ("D", d),
                    ("G", groups),
                    ("S", 1),
                    ("SPARSE", indices is not None),
                    ("FP8", fp8),
                    ("E8M0", e8m0),
                    ("BLOCK", block),
                    ("OutT", q.dtype),
                ],
                grid=(rows * groups * 32, 1, 1),
                threadgroup=(groups * 32, 1, 1),
                output_shapes=[q.shape, (1,)],
                output_dtypes=[q.dtype, mx.float32],
            )[0]
        part_out, part_stats = _shared_attention_kernel()(
            inputs=[q, *k, *v, ids, cur],
            template=[
                ("D", d),
                ("G", groups),
                ("S", splits),
                ("SPARSE", indices is not None),
                ("FP8", fp8),
                ("E8M0", e8m0),
                ("BLOCK", block),
                ("OutT", mx.float32),
            ],
            grid=(rows * groups * 32, splits, 1),
            threadgroup=(groups * 32, 1, 1),
            output_shapes=[(rows, splits, 16, d), (rows, splits, 16, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return _shared_attention_reduce_kernel()(
            inputs=[part_out, part_stats],
            template=[("D", d), ("S", splits), ("T", q.dtype)],
            grid=(rows * 16 * 32, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]
    groups = 8 if d == 256 or position + t >= 64 else 1
    threads = groups * 32 * h
    return _attention_kernel()(
        inputs=[q, *k, *v, _fp8_book(), ids, cur],
        template=[
            ("D", d),
            ("H", h),
            ("G", groups),
            ("SPARSE", indices is not None),
            ("FP8", fp8),
            ("E8M0", e8m0),
            ("BLOCK", block),
            ("T", q.dtype),
        ],
        grid=(b * t * threads, 1, 1),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
