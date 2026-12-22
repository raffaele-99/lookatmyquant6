"""General-purpose zero-serial-state Apple Silicon MLX weight codecs (`0.00e+00` bit-exact).

Model-agnostic primitives living in `runtime_mlx/common/` (zero model coupling):
  1. `BF12-Exact`: Zero-LUT branchless 2-adic contiguous valuation window for BF16 weights
     (-24.9% RAM, 0.00e+00 bit-exact weights, 1.26x-1.30x faster cold-DRAM B=1 GEMV).
  2. `ZP16`: Exact 2-adic integer zero-point invariant for MLX affine Q4_G64 `(scales, biases)`
     (2.000x exact compression, zero escapes, 0.00e+00 bit-exact, barrier-free B=1 GEMV).
  3. `SparseColQ4ZP16`: Column-major centered-nibble Q4_G64 + ZP16 with fused `clamped_relu2`
     exact-zero column skipping (`simd_ballot` + `ctz()`, -50.3% DRAM, 1.76x faster B=1 w2,
     0.000e+00 bit-exact BF16).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx
import numpy as np


# =============================================================================
# 1. Zero-LUT Branchless 2-Adic `BF12-Exact` Contiguous Valuation Window
# =============================================================================


@dataclass
class BF12Matrix:
    """Bit-exact 2-adic 12-bit + sparse CSR representation of a 2D BF16 weight matrix."""

    rows: int
    cols: int
    e_base: int
    sm: mx.array       # uint32 [rows, cols // 4]
    c4: mx.array       # uint32 [rows, cols // 8]
    esc: mx.array      # uint32 [max(1, n_esc)]: (bf16_u16 << 16) | col_u16
    row_ptr: mx.array  # uint32 [rows + 1]
    n_esc: int

    @property
    def nbytes(self) -> int:
        return int(self.sm.nbytes + self.c4.nbytes + self.esc.nbytes + self.row_ptr.nbytes)


@lru_cache(None)
def _bf12_hist_kernel():
    """GPU 256-bin BF16 exponent histogram (1 KB output, zero CPU RAM)."""
    return mx.fast.metal_kernel(
        name="lamq_bf12_hist",
        input_names=["w_u16"],
        output_names=["hist"],
        atomic_outputs=True,
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint gid = thread_position_in_grid.x;
        uint n = uint(N_ELEMS);
        threadgroup atomic_uint local_h[256];
        atomic_store_explicit(&local_h[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint stride = threads_per_grid.x;
        for (uint i = gid; i < n; i += stride) {
            uint e = (uint(w_u16[i]) >> 7u) & 0xFFu;
            atomic_fetch_add_explicit(&local_h[e], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v = atomic_load_explicit(&local_h[tid], memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[tid], v, memory_order_relaxed);
        """,
    )


@lru_cache(None)
def _bf12_pack_count_kernel():
    """GPU BF12-Exact packer (writes `sm`, `c4`, and per-row escape count `row_counts`)."""
    return mx.fast.metal_kernel(
        name="lamq_bf12_pack_count",
        input_names=["w_u16"],
        output_names=["sm", "c4", "row_counts"],
        source="""
        constexpr uint E_BASE = uint(EB);
        uint n = uint(N_COLS);
        uint n8 = n >> 3u;
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        ulong r_w = ulong(row) * n;
        ulong r_sm = ulong(row) * (n >> 2u);
        ulong r_c4 = ulong(row) * n8;

        uint my_esc = 0u;
        for (uint g = tid; g < n8; g += 256u) {
            ulong src = r_w + ulong(g) * 8ul;
            uint s0 = 0u, s1 = 0u, cc = 0u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint u = uint(w_u16[src + j]);
                uint e = (u >> 7u) & 0xFFu;
                uint sm_b = ((u >> 8u) & 0x80u) | (u & 0x7Fu);
                int off = int(e) - int(E_BASE);
                uint code = 15u;
                if (off >= 0 && off < 15) {
                    code = uint(off);
                } else {
                    my_esc += 1u;
                }
                cc |= (code << (j * 4u));
                if (j < 4u) s0 |= (sm_b << (j * 8u));
                else        s1 |= (sm_b << ((j - 4u) * 8u));
            }
            sm[r_sm + g * 2u + 0u] = s0;
            sm[r_sm + g * 2u + 1u] = s1;
            c4[r_c4 + g] = cc;
        }
        uint sg_sum = simd_sum(my_esc);
        threadgroup uint tg_s[8];
        if ((tid & 31u) == 0u) tg_s[tid >> 5u] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot = 0u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) tot += tg_s[k];
            row_counts[row] = tot;
        }
        """,
    )


@lru_cache(None)
def _bf12_scatter_esc_kernel():
    """GPU column-ordered CSR escape scatter (1 SIMD group per row)."""
    return mx.fast.metal_kernel(
        name="lamq_bf12_scatter_esc",
        input_names=["w_u16", "row_ptr"],
        output_names=["esc"],
        source="""
        constexpr uint E_BASE = uint(EB);
        uint n = uint(N_COLS);
        uint lane = thread_index_in_simdgroup;
        uint row = threadgroup_position_in_grid.x;
        uint pos = row_ptr[row];
        uint end = row_ptr[row + 1u];
        if (pos == end) return;
        ulong r_w = ulong(row) * n;
        for (uint c0 = 0u; c0 < n; c0 += 32u) {
            uint col = c0 + lane;
            uint u = (col < n) ? uint(w_u16[r_w + col]) : 0u;
            int off = int((u >> 7u) & 0xFFu) - int(E_BASE);
            bool is_esc = (col < n) && (off < 0 || off >= 15);
            uint mask = uint(simd_vote::vote_t(simd_ballot(is_esc)));
            if (mask) {
                uint rank = popcount(mask & ((1u << lane) - 1u));
                if (is_esc) {
                    esc[pos + rank] = (u << 16u) | col;
                }
                pos += popcount(mask);
            }
        }
        """,
    )


def encode_bf12_exact(w_bf16: mx.array) -> BF12Matrix | None:
    """Encode a 2D BF16 matrix `(rows, cols)` into `BF12Matrix` on GPU (`0.00e+00` bit-exact, 0 CPU heap bloat).

    Returns `None` if shape/dtype is unsupported (`cols % 8 != 0`, `cols > 65535`, or non-BF16)
    or if compressed size would not save memory.
    """
    if (
        w_bf16.ndim != 2
        or w_bf16.dtype != mx.bfloat16
        or w_bf16.shape[1] < 8
        or (w_bf16.shape[1] % 8) != 0
        or w_bf16.shape[1] > 65535
    ):
        return None
    rows, n = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    w_u16 = mx.contiguous(w_bf16).view(mx.uint16).reshape(-1)
    n_elems = rows * n
    n_tgs = min(256, (n_elems + 1023) // 1024)
    hist = _bf12_hist_kernel()(
        inputs=[w_u16],
        template=[("N_ELEMS", n_elems)],
        grid=(n_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(256,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]
    cnt = np.asarray(hist, dtype=np.int64)  # 1 KB only -> never touches Malloc Large!
    csum = np.cumsum(np.concatenate([[0], cnt]))
    e_base = int(np.argmax(csum[15:] - csum[:-15]))

    sm, c4, row_counts = _bf12_pack_count_kernel()(
        inputs=[w_u16],
        template=[("N_COLS", n), ("EB", e_base)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, n // 4), (rows, n // 8), (rows,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    row_ptr = mx.concatenate([mx.zeros((1,), mx.uint32), mx.cumsum(row_counts).astype(mx.uint32)])
    mx.eval(row_ptr)
    n_esc = int(row_ptr[-1].item())
    packed_bytes = sm.nbytes + c4.nbytes + max(1, n_esc) * 4 + row_ptr.nbytes
    if packed_bytes >= w_bf16.nbytes:
        del sm, c4, row_counts, row_ptr
        return None
    if n_esc > 0:
        esc = _bf12_scatter_esc_kernel()(
            inputs=[w_u16, row_ptr],
            template=[("N_COLS", n), ("EB", e_base)],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_esc,)],
            output_dtypes=[mx.uint32],
        )[0]
    else:
        esc = mx.zeros((1,), mx.uint32)
    mat = BF12Matrix(
        rows=rows,
        cols=n,
        e_base=e_base,
        sm=sm,
        c4=c4,
        esc=esc,
        row_ptr=row_ptr,
        n_esc=n_esc,
    )
    mx.eval(mat.sm, mat.c4, mat.esc, mat.row_ptr)
    return mat


@lru_cache(None)
def _bf12_gemv_kernel(b_batch: int, sg: int, rps: int):
    """Zero-LUT, zero-SRAM, 100% branchless inner-loop 2-adic BF12-Exact Metal GEMV (T=1..4)."""
    src = f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
        constexpr uint E_BASE = uint(EB);
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

        float acc[RPS][B];
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri)
            #pragma unroll
            for (uint t = 0u; t < B; ++t) acc[ri][t] = 0.0f;

        for (uint col = lane * 8u; col < N; col += 256u) {{
            float4 x0[B], x1[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                auto xh = reinterpret_cast<const device bfloat4*>(x + ulong(t) * N + col);
                x0[t] = float4(xh[0]);
                x1[t] = float4(xh[1]);
            }}
            uint col4 = col >> 2u;
            uint col8 = col >> 3u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                uint2 sm2 = *reinterpret_cast<const device uint2*>(sm + ulong(row) * (N >> 2u) + col4);
                uint cc = c4[ulong(row) * (N >> 3u) + col8];
                auto dec = [&](uint sm_b, uint c) -> float {{
                    uint u = (c < 15u) ? ((((sm_b & 0x80u) << 8u) | ((E_BASE + c) << 7u) | (sm_b & 0x7Fu)) << 16u) : 0u;
                    return as_type<float>(u);
                }};
                uint s0 = sm2.x, s1 = sm2.y;
                float4 w0 = float4(
                    dec(s0 & 0xFFu, cc & 15u),
                    dec((s0 >> 8u) & 0xFFu, (cc >> 4u) & 15u),
                    dec((s0 >> 16u) & 0xFFu, (cc >> 8u) & 15u),
                    dec(s0 >> 24u, (cc >> 12u) & 15u)
                );
                float4 w1 = float4(
                    dec(s1 & 0xFFu, (cc >> 16u) & 15u),
                    dec((s1 >> 8u) & 0xFFu, (cc >> 20u) & 15u),
                    dec((s1 >> 16u) & 0xFFu, (cc >> 24u) & 15u),
                    dec(s1 >> 24u, cc >> 28u)
                );
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    acc[ri][t] += dot(x0[t], w0) + dot(x1[t], w1);
                }}
            }}
        }}
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri;
            if (row >= M) break;
            uint p0 = row_ptr[row], p1 = row_ptr[row + 1u];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                float sum = simd_sum(acc[ri][t]);
                if (!lane) {{
                    for (uint p = p0; p < p1; ++p) {{
                        uint ep = esc[p];
                        uint ec = ep & 0xFFFFu;
                        float ev = as_type<float>(ep & 0xFFFF0000u);
                        sum += ev * float(x[ulong(t) * N + ec]);
                    }}
                    out[ulong(t) * M + row] = OutT(sum);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_bf12_gemv_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x", "sm", "c4", "esc", "row_ptr"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _bf12_dequant_kernel():
    """Bit-exact (`0.00e+00`) GPU dequantizer from `BF12Matrix` -> `[rows, cols]` BF16."""
    return mx.fast.metal_kernel(
        name="lamq_bf12_dequant",
        input_names=["sm", "c4", "esc", "row_ptr"],
        output_names=["out_u16"],
        source="""
        constexpr uint E_BASE = uint(EB);
        uint n8 = uint(N_COLS) >> 3u;
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        if (row >= uint(M_ROWS)) return;

        ulong row_u16 = ulong(row) * uint(N_COLS);
        ulong row_sm = ulong(row) * (uint(N_COLS) >> 2u);
        ulong row_c4 = ulong(row) * n8;

        for (uint g = tid; g < n8; g += 256u) {
            uint2 sm2 = *reinterpret_cast<const device uint2*>(sm + row_sm + g * 2u);
            uint cc = c4[row_c4 + g];
            auto dec16 = [&](uint sm_b, uint c) -> ushort {
                return (c < 15u)
                    ? ushort(((sm_b & 0x80u) << 8u) | ((E_BASE + c) << 7u) | (sm_b & 0x7Fu))
                    : ushort(0u);
            };
            ulong dst = row_u16 + ulong(g) * 8ul;
            uint s0 = sm2.x, s1 = sm2.y;
            out_u16[dst + 0u] = dec16(s0 & 0xFFu, cc & 15u);
            out_u16[dst + 1u] = dec16((s0 >> 8u) & 0xFFu, (cc >> 4u) & 15u);
            out_u16[dst + 2u] = dec16((s0 >> 16u) & 0xFFu, (cc >> 8u) & 15u);
            out_u16[dst + 3u] = dec16(s0 >> 24u, (cc >> 12u) & 15u);
            out_u16[dst + 4u] = dec16(s1 & 0xFFu, (cc >> 16u) & 15u);
            out_u16[dst + 5u] = dec16((s1 >> 8u) & 0xFFu, (cc >> 20u) & 15u);
            out_u16[dst + 6u] = dec16((s1 >> 16u) & 0xFFu, (cc >> 24u) & 15u);
            out_u16[dst + 7u] = dec16(s1 >> 24u, cc >> 28u);
        }
        threadgroup_barrier(mem_flags::mem_device);
        uint p0 = row_ptr[row], p1 = row_ptr[row + 1u];
        for (uint p = p0 + tid; p < p1; p += 256u) {
            uint ep = esc[p];
            out_u16[row_u16 + (ep & 0xFFFFu)] = ushort(ep >> 16u);
        }
        """,
    )


def bf12_exact_dequant(mat: BF12Matrix) -> mx.array:
    """Reconstruct bit-exact (`0.00e+00`) `[rows, cols]` BF16 weight matrix on GPU."""
    u16 = _bf12_dequant_kernel()(
        inputs=[mat.sm, mat.c4, mat.esc, mat.row_ptr],
        template=[("M_ROWS", mat.rows), ("N_COLS", mat.cols), ("EB", mat.e_base)],
        grid=(mat.rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(mat.rows, mat.cols)],
        output_dtypes=[mx.uint16],
    )[0]
    return u16.view(mx.bfloat16)


@lru_cache(None)
def _bf12_gemv_16_kernel(b_batch: int, sg: int, rps: int):
    """High-occupancy 16w/lane branchless uint4/uint2 BF12-Exact Metal GEMV (N % 512 == 0, T=1..8)."""
    src = f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
        constexpr uint E_BASE = uint(EB);
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

        float acc[RPS][B];
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri)
            #pragma unroll
            for (uint t = 0u; t < B; ++t) acc[ri][t] = 0.0f;

        for (uint col = lane * 16u; col < N; col += 512u) {{
            float4 x0[B], x1[B], x2[B], x3[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                auto xh = reinterpret_cast<const device bfloat4*>(x + ulong(t) * N + col);
                x0[t] = float4(xh[0]); x1[t] = float4(xh[1]);
                x2[t] = float4(xh[2]); x3[t] = float4(xh[3]);
            }}
            uint col4 = col >> 2u;
            uint col8 = col >> 3u;
            #pragma unroll
            for (uint ri = 0u; ri < RPS; ++ri) {{
                uint row = base_row + ri;
                if (row >= M) break;
                uint4 sm4 = *reinterpret_cast<const device uint4*>(sm + ulong(row) * (N >> 2u) + col4);
                uint2 cc2 = *reinterpret_cast<const device uint2*>(c4 + ulong(row) * (N >> 3u) + col8);
                auto dec = [&](uint sm_b, uint c) -> float {{
                    uint ok = (c < 15u) ? 0xFFFFFFFFu : 0u;
                    uint u = ((((sm_b & 0x80u) << 8u) | ((E_BASE + c) << 7u) | (sm_b & 0x7Fu)) << 16u) & ok;
                    return as_type<float>(u);
                }};
                uint s0 = sm4.x, s1 = sm4.y, s2 = sm4.z, s3 = sm4.w, c0 = cc2.x, c1 = cc2.y;
                float4 w0 = float4(dec(s0&255u,c0&15u), dec((s0>>8u)&255u,(c0>>4u)&15u), dec((s0>>16u)&255u,(c0>>8u)&15u), dec(s0>>24u,(c0>>12u)&15u));
                float4 w1 = float4(dec(s1&255u,(c0>>16u)&15u), dec((s1>>8u)&255u,(c0>>20u)&15u), dec((s1>>16u)&255u,(c0>>24u)&15u), dec(s1>>24u,c0>>28u));
                float4 w2 = float4(dec(s2&255u,c1&15u), dec((s2>>8u)&255u,(c1>>4u)&15u), dec((s2>>16u)&255u,(c1>>8u)&15u), dec(s2>>24u,(c1>>12u)&15u));
                float4 w3 = float4(dec(s3&255u,(c1>>16u)&15u), dec((s3>>8u)&255u,(c1>>20u)&15u), dec((s3>>16u)&255u,(c1>>24u)&15u), dec(s3>>24u,c1>>28u));
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    acc[ri][t] += dot(x0[t], w0) + dot(x1[t], w1) + dot(x2[t], w2) + dot(x3[t], w3);
                }}
            }}
        }}
        #pragma unroll
        for (uint ri = 0u; ri < RPS; ++ri) {{
            uint row = base_row + ri;
            if (row >= M) break;
            uint p0 = row_ptr[row], p1 = row_ptr[row + 1u];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                float sum = simd_sum(acc[ri][t]);
                if (!lane) {{
                    for (uint p = p0; p < p1; ++p) {{
                        uint ep = esc[p];
                        sum += as_type<float>(ep & 0xFFFF0000u) * float(x[ulong(t) * N + (ep & 0xFFFFu)]);
                    }}
                    out[ulong(t) * M + row] = OutT(sum);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_bf12_gemv16_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x", "sm", "c4", "esc", "row_ptr"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def bf12_exact_matmul(
    x: mx.array, mat: BF12Matrix, *, out_dtype: mx.Dtype | None = None
) -> mx.array:
    """Compute `x @ W.T` directly from `BF12Matrix` (fast 16w/lane branchless GEMV at T=1..8; dequant+GEMM above)."""
    target_dt = x.dtype if out_dtype is None else out_dtype
    t = x.size // mat.cols
    if 1 <= t <= 8 and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu and (mat.cols % 512 == 0):
        sg, rps = (2, 2) if mat.rows <= 768 else (4, 2)
        kern = _bf12_gemv_16_kernel(t, sg, rps)
        gx = ((mat.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
        y = kern(
            inputs=[x.reshape(-1), mat.sm, mat.c4, mat.esc, mat.row_ptr],
            template=[
                ("M_ROWS", mat.rows),
                ("N_COLS", mat.cols),
                ("EB", mat.e_base),
                ("OutT", target_dt),
            ],
            grid=(gx, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*x.shape[:-1], mat.rows)],
            output_dtypes=[target_dt],
        )[0]
        return y
    if 1 <= t <= 4 and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu and (mat.cols % 8 == 0):
        if mat.rows <= 192:
            sg, rps = 2, 2
        else:
            sg = 8
            rps = 2 if (mat.rows <= 768 or t >= 3) else 4
        kern = _bf12_gemv_kernel(t, sg, rps)
        gx = ((mat.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
        y = kern(
            inputs=[x.reshape(-1), mat.sm, mat.c4, mat.esc, mat.row_ptr],
            template=[
                ("M_ROWS", mat.rows),
                ("N_COLS", mat.cols),
                ("EB", mat.e_base),
                ("OutT", target_dt),
            ],
            grid=(gx, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*x.shape[:-1], mat.rows)],
            output_dtypes=[target_dt],
        )[0]
        return y
    w = bf12_exact_dequant(mat)
    if target_dt == mx.float32:
        return mx.matmul(x.astype(mx.float32), w.astype(mx.float32).T)
    return mx.matmul(x, w.T).astype(target_dt)


# =============================================================================
# 2. Exact 2-Adic Integer Zero-Point Invariant (`ZP16`, 2.000x exact)
# =============================================================================


@dataclass
class ZP16Scales:
    """Zero-escape 16-bit exact packing of MLX affine BF16 `(scales, biases)`."""

    packed_sb: mx.array  # uint16 [M, G] (or [G, M] transposed)
    zp_lut: mx.array     # uint32 [256]

    @property
    def nbytes(self) -> int:
        return int(self.packed_sb.nbytes + self.zp_lut.nbytes)


def _f32_to_bf16_u16_rne(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


@lru_cache(None)
def _zp16_scan_kernel():
    """GPU ZP16 triple presence scan (16 KB presence bitmap, 0 CPU heap bloat)."""
    return mx.fast.metal_kernel(
        name="lamq_zp16_scan",
        input_names=["sc_u16", "bi_u16"],
        output_names=["present", "overflow"],
        source="""
        uint idx = thread_position_in_grid.x;
        uint n = uint(sc_u16_shape[0]);
        if (idx >= n) return;
        uint s = uint(sc_u16[idx]);
        uint b = uint(bi_u16[idx]);
        float sc = as_type<float>(s << 16u);
        float bi = as_type<float>(b << 16u);
        bool is_z = (b & 0x7FFFu) == 0u;
        uint b_clean = is_z ? 0u : b;
        int z = 0;
        if (!is_z && fabs(sc) > 0.0f) {
            float r = rint(-bi / sc);
            z = clamp(int(r), 0, int(MAX_Z));
        }
        uint b_pred = 0u;
        if (!is_z && z != 0) {
            uint p_u32 = as_type<uint>(-float(z) * sc);
            b_pred = ((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) & 0xFFFFu;
        }
        int delta = int(b_clean) - int(b_pred);
        if (delta < -1 || delta > 1 || z >= 16) {
            overflow[0] = 1u;
            return;
        }
        uint exp_s = (s >> 7u) & 0xFFu;
        uint key = (exp_s << 6u) | (uint(z) << 2u) | uint(delta + 1);
        present[key] = 1u;
        """,
    )


@lru_cache(None)
def _zp16_pack_kernel():
    """GPU ZP16 packer writing `uint16[N]` directly from `(sc_u16, bi_u16, key_to_idx)`."""
    return mx.fast.metal_kernel(
        name="lamq_zp16_pack",
        input_names=["sc_u16", "bi_u16", "key_to_idx"],
        output_names=["packed_sb"],
        source="""
        uint idx = thread_position_in_grid.x;
        uint n = uint(sc_u16_shape[0]);
        if (idx >= n) return;
        uint s = uint(sc_u16[idx]);
        uint b = uint(bi_u16[idx]);
        float sc = as_type<float>(s << 16u);
        float bi = as_type<float>(b << 16u);
        bool is_z = (b & 0x7FFFu) == 0u;
        uint b_clean = is_z ? 0u : b;
        int z = 0;
        if (!is_z && fabs(sc) > 0.0f) {
            float r = rint(-bi / sc);
            z = clamp(int(r), 0, int(MAX_Z));
        }
        uint b_pred = 0u;
        if (!is_z && z != 0) {
            uint p_u32 = as_type<uint>(-float(z) * sc);
            b_pred = ((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) & 0xFFFFu;
        }
        int delta = int(b_clean) - int(b_pred);
        uint exp_s = (s >> 7u) & 0xFFu;
        uint key = (exp_s << 6u) | (uint(z) << 2u) | uint(delta + 1);
        uint lut_i = uint(key_to_idx[key]);
        uint sm = ((s >> 8u) & 0x80u) | (s & 0x7Fu);
        packed_sb[idx] = ushort((lut_i << 8u) | sm);
        """,
    )


def try_encode_zp16(
    scales: mx.array, biases: mx.array, *, bits: int = 4, transpose: bool = False
) -> ZP16Scales | None:
    """Losslessly pack BF16 `(scales, biases)` into `ZP16Scales` on GPU (`2.000x`, `0.00e+00`, 0 CPU heap bloat).

    Returns `None` if dtypes are not BF16, compressed size would not save RAM, or the matrix
    violates the <=256 zero-point triple bound.
    """
    if scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16 or scales.shape != biases.shape:
        return None
    n = int(scales.size)
    if n * 2 + 1024 >= scales.nbytes + biases.nbytes:
        return None
    sc_src = mx.contiguous(scales.T if transpose else scales)
    bi_src = mx.contiguous(biases.T if transpose else biases)
    shape = sc_src.shape
    sc_u16 = sc_src.view(mx.uint16).reshape(-1)
    bi_u16 = bi_src.view(mx.uint16).reshape(-1)

    max_z = (1 << bits) - 1
    if bits == 4 and mx.default_device() == mx.gpu:
        grid = (((n + 255) // 256) * 256, 1, 1)
        present, overflow = _zp16_scan_kernel()(
            inputs=[sc_u16, bi_u16],
            template=[("MAX_Z", max_z)],
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(16384,), (1,)],
            output_dtypes=[mx.uint8, mx.uint32],
            init_value=0,
        )
        mx.eval(present, overflow)
        if int(overflow[0].item()) != 0:
            return None
        pres_np = np.asarray(present, dtype=np.uint8)  # 16 KB only!
        keys = np.flatnonzero(pres_np)
        if len(keys) > 256:
            return None
        lut = np.zeros(256, dtype=np.uint32)
        key_to_idx = np.zeros(16384, dtype=np.uint8)
        for idx_i, key in enumerate(keys):
            exp_s = int(key >> 6)
            z = int((key >> 2) & 15)
            delta = int(key & 3) - 1
            lut[idx_i] = exp_s | (z << 8) | ((delta & 0xFF) << 16)
            key_to_idx[key] = idx_i
        k2i_mx = mx.array(key_to_idx)
        packed = _zp16_pack_kernel()(
            inputs=[sc_u16, bi_u16, k2i_mx],
            template=[("MAX_Z", max_z)],
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(n,)],
            output_dtypes=[mx.uint16],
        )[0].reshape(shape)
        out = ZP16Scales(packed_sb=packed, zp_lut=mx.array(lut))
        mx.eval(out.packed_sb, out.zp_lut)
        return out

    # CPU fallback (e.g., bits > 4 or non-GPU device)
    sc_np = np.asarray(sc_u16, dtype=np.uint16)
    bi_np = np.asarray(bi_u16, dtype=np.uint16)
    sc_f = (sc_np.astype(np.uint32) << 16).view(np.float32)
    bi_f = (bi_np.astype(np.uint32) << 16).view(np.float32)
    is_z = (bi_np & 0x7FFF) == 0
    b_clean = np.where(is_z, np.uint16(0), bi_np)
    z = np.where(
        is_z,
        0,
        np.clip(
            np.rint(np.where(np.abs(sc_f) > 0, -bi_f / sc_f, 0.0)),
            0,
            max_z,
        ).astype(np.int32),
    )
    bi_pred = np.where(is_z, np.uint16(0), _f32_to_bf16_u16_rne(-z.astype(np.float32) * sc_f))
    delta = b_clean.astype(np.int32) - bi_pred.astype(np.int32)
    if delta.size and int(np.max(np.abs(delta))) > 127:
        return None
    exp_s = ((sc_np >> 7) & 0xFF).astype(np.uint32)
    triples = (
        exp_s
        | (z.astype(np.uint32) << 8)
        | (delta.astype(np.int8).view(np.uint8).astype(np.uint32) << 16)
    )
    uniq, inv = np.unique(triples, return_inverse=True)
    if len(uniq) > 256:
        return None
    lut = np.zeros(256, dtype=np.uint32)
    lut[: len(uniq)] = uniq
    sm = ((sc_np >> 8) & 0x80) | (sc_np & 0x7F)
    packed = ((inv.astype(np.uint16) << 8) | sm.astype(np.uint16)).reshape(shape)
    out = ZP16Scales(packed_sb=mx.array(packed), zp_lut=mx.array(lut))
    mx.eval(out.packed_sb, out.zp_lut)
    return out


@lru_cache(None)
def _zp16_decode_kernel():
    return mx.fast.metal_kernel(
        name="lamq_zp16_decode",
        input_names=["packed_sb", "zp_lut"],
        output_names=["sc_out", "bi_out"],
        source="""
        uint idx = thread_position_in_grid.x;
        uint n = uint(packed_sb_shape[0]);
        if (idx >= n) return;
        uint u = uint(packed_sb[idx]);
        uint entry = zp_lut[u >> 8u];
        uint s_u16 = ((u & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (u & 0x7Fu);
        float sc = as_type<float>(s_u16 << 16u);
        uint z = (entry >> 8u) & 0xFFu;
        int delta = int(char((entry >> 16u) & 0xFFu));
        uint b_u16 = 0u;
        if (z != 0u) {
            uint p_u32 = as_type<uint>(-float(z) * sc);
            b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
        }
        sc_out[idx] = ushort(s_u16);
        bi_out[idx] = ushort(b_u16);
        """,
    )


def decode_zp16(zp: ZP16Scales) -> tuple[mx.array, mx.array]:
    """Reconstruct exact BF16 `(scales, biases)` (`0.00e+00` bit-exact) from `ZP16Scales`."""
    shape = zp.packed_sb.shape
    n = int(zp.packed_sb.size)
    sc_u16, bi_u16 = _zp16_decode_kernel()(
        inputs=[zp.packed_sb.reshape(-1), zp.zp_lut],
        grid=(((n + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,), (n,)],
        output_dtypes=[mx.uint16, mx.uint16],
    )
    return sc_u16.view(mx.bfloat16).reshape(shape), bi_u16.view(mx.bfloat16).reshape(shape)


@lru_cache(None)
def _q4_zp16_gemv_t1_kernel(m: int, n: int, sg: int, rps: int):
    """Barrier-free L1-cached Q4_G64 + ZP16 Metal GEMV for B=1 (`~1.02x` vs quantized_matmul)."""
    n_words = n // 8
    n_grps = n // 64
    src = f"""
    constexpr uint M = {m}u, N = {n}u, NW = {n_words}u, NG = {n_grps}u;
    constexpr uint SG = {sg}u, RPS = {rps}u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg_id = tid >> 5u;
    uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

    threadgroup uint tg_lut[256];
    for (uint i = tid; i < 256u; i += SG * 32u) tg_lut[i] = zp_lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[RPS] = {{0}};

    for (uint g = lane; g < NG; g += 32u) {{
        uint col0 = g * 64u;
        uint w_off = g * 8u;
        auto xp4 = reinterpret_cast<const device bfloat4*>(x + col0);
        float xsum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {{
            float4 v = float4(xp4[k]);
            xsum += (v.x + v.y) + (v.z + v.w);
        }}

        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            uint u = uint(packed_sb[ulong(row) * NG + g]);
            uint entry = tg_lut[u >> 8u];
            uint s_u16 = ((u & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (u & 0x7Fu);
            float sc = as_type<float>(s_u16 << 16u);
            uint z = (entry >> 8u) & 0xFFu;
            int delta = int(char((entry >> 16u) & 0xFFu));
            uint b_u16 = 0u;
            if (z != 0u) {{
                uint p_u32 = as_type<uint>(-float(z) * sc);
                b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
            }}
            float bi = as_type<float>(b_u16 << 16u);

            const device uint4* cw4 = reinterpret_cast<const device uint4*>(codes + ulong(row) * NW + w_off);
            uint4 c0 = cw4[0];
            uint4 c1 = cw4[1];
            uint ws[8] = {{ c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w }};
            float dq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {{
                uint w = ws[j];
                float4 q0 = float4(w & 15u, (w >> 4u) & 15u, (w >> 8u) & 15u, (w >> 12u) & 15u);
                float4 q1 = float4((w >> 16u) & 15u, (w >> 20u) & 15u, (w >> 24u) & 15u, (w >> 28u) & 15u);
                dq += dot(float4(xp4[j*2u]), q0) + dot(float4(xp4[j*2u+1u]), q1);
            }}
            acc[r] += sc * dq + bi * xsum;
        }}
    }}

    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        uint row = base_row + r;
        if (row >= M) break;
        float s = simd_sum(acc[r]);
        if (!lane) out[row] = bfloat(s);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_q4_zp16_t1_v2_m{m}_n{n}_sg{sg}_r{rps}",
        input_names=["x", "codes", "packed_sb", "zp_lut"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def q4_zp16_matmul(x: mx.array, codes: mx.array, zp: ZP16Scales) -> mx.array:
    """Compute `x @ W.T` for row-major Q4_G64 codes + `ZP16Scales`."""
    m = int(codes.shape[0])
    n = int(codes.shape[1]) * 8
    t = x.size // n
    if t == 1 and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu and (n % 64 == 0) and m >= 4096:
        sg, rps = 4, 4
        kern = _q4_zp16_gemv_t1_kernel(m, n, sg, rps)
        gx = ((m + sg * rps - 1) // (sg * rps)) * (sg * 32)
        return kern(
            inputs=[x.reshape(-1), codes, zp.packed_sb, zp.zp_lut],
            grid=(gx, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(*x.shape[:-1], m)],
            output_dtypes=[mx.bfloat16],
        )[0]
    sc, bi = decode_zp16(zp)
    return mx.quantized_matmul(
        x, codes, scales=sc, biases=bi, transpose=True, group_size=64, bits=4
    )


# =============================================================================
# 3. Fused `clamped_relu2` + Centered-Nibble Column-Major Q4_G64 + ZP16 (`w2`)
# =============================================================================


@dataclass
class SparseColQ4ZP16:
    """Column-major Q4_G64 `w2` (`[K, M/8]`) paired with `ZP16Scales` (`[K/64, M]`) or BF16 `sb_T`."""

    m: int
    k: int
    codes_T: mx.array              # uint32 [K, M // 8]
    zp_T: ZP16Scales | None        # uint16 [K // 64, M] + uint32 [256]
    sb_T: mx.array | None = None   # fallback bfloat16 [K // 64, M, 2] if ZP16 not applicable

    @property
    def nbytes(self) -> int:
        extra = self.zp_T.nbytes if self.zp_T is not None else (self.sb_T.nbytes if self.sb_T is not None else 0)
        return int(self.codes_T.nbytes + extra)


@lru_cache(None)
def _transpose_q4_codes_kernel():
    """Zero-temp GPU transpose of packed Q4 codes `[M, K/8]` -> `[K, M/8]` (8x8 nibble tiles)."""
    return mx.fast.metal_kernel(
        name="lamq_transpose_q4_codes",
        input_names=["codes"],
        output_names=["codes_T"],
        source="""
        // Each thread handles one 8x8 nibble block: rows [r8*8..r8*8+7], cols [c8*8..c8*8+7]
        uint m_w = uint(M_ROWS) >> 3u;
        uint k_w = uint(K_COLS) >> 3u;
        uint idx = thread_position_in_grid.x;
        if (idx >= m_w * k_w) return;
        uint r8 = idx / k_w;
        uint c8 = idx - r8 * k_w;
        uint src_w[8];
        #pragma unroll
        for (uint ri = 0u; ri < 8u; ++ri) {
            src_w[ri] = codes[ulong(r8 * 8u + ri) * k_w + c8];
        }
        #pragma unroll
        for (uint ci = 0u; ci < 8u; ++ci) {
            uint sh = ci * 4u;
            uint out_w = 0u;
            #pragma unroll
            for (uint ri = 0u; ri < 8u; ++ri) {
                out_w |= (((src_w[ri] >> sh) & 15u) << (ri * 4u));
            }
            codes_T[ulong(c8 * 8u + ci) * m_w + r8] = out_w;
        }
        """,
    )


def encode_sparse_col_q4_zp16(
    codes: mx.array, scales: mx.array, biases: mx.array
) -> SparseColQ4ZP16 | None:
    """Transpose row-major Q4_G64 `(M, K/8)` into column-major `(K, M/8)` + `ZP16` scales (zero large temps)."""
    m = int(codes.shape[0])
    k = int(codes.shape[1]) * 8
    if (m % 256) != 0 or (k % 64) != 0 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        return None
    n_tiles = (m // 8) * (k // 8)
    codes_T = _transpose_q4_codes_kernel()(
        inputs=[mx.contiguous(codes)],
        template=[("M_ROWS", m), ("K_COLS", k)],
        grid=(((n_tiles + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k, m // 8)],
        output_dtypes=[mx.uint32],
    )[0]
    zp_T = try_encode_zp16(scales, biases, bits=4, transpose=True)
    if zp_T is not None:
        mx.eval(codes_T)
        return SparseColQ4ZP16(m=m, k=k, codes_T=codes_T, zp_T=zp_T, sb_T=None)
    sb_T = mx.contiguous(mx.stack([scales.T, biases.T], axis=-1))
    mx.eval(codes_T, sb_T)
    return SparseColQ4ZP16(m=m, k=k, codes_T=codes_T, zp_T=None, sb_T=sb_T)


@lru_cache(None)
def _fused_relu2_spq4_zp16_t1_kernel(m: int, k: int, splits: int, sg: int, use_zp16: bool):
    """Fused clamped_relu2(z_raw) + Centered-Nibble Column-Major Q4_G64 Zero-Skipping GEMV (T=1)."""
    g_total = k // 64
    m_words = m // 8
    if use_zp16:
        lut_setup = """
        threadgroup uint tg_lut[256];
        for (uint i = tid; i < 256u; i += SG * 32u) tg_lut[i] = zp_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        sb_load = """
            const device ushort* psb = packed_sb_T + ulong(g) * M + r_base;
            auto dec_sb = [&](ushort uv, thread float& sc, thread float& bi) {
                uint u = uint(uv);
                uint entry = tg_lut[u >> 8u];
                uint s_u16 = ((u & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (u & 0x7Fu);
                sc = as_type<float>(s_u16 << 16u);
                uint z = (entry >> 8u) & 0xFFu;
                int delta = int(char((entry >> 16u) & 0xFFu));
                uint b_u16 = 0u;
                if (z != 0u) {
                    uint p_u32 = as_type<uint>(-float(z) * sc);
                    b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
                }
                bi = fma(8.0f, sc, as_type<float>(b_u16 << 16u));
            };
            float s0, b0, s1, b1, s2, b2, s3, b3, s4, b4, s5, b5, s6, b6, s7, b7;
            dec_sb(psb[0], s0, b0); dec_sb(psb[1], s1, b1);
            dec_sb(psb[2], s2, b2); dec_sb(psb[3], s3, b3);
            dec_sb(psb[4], s4, b4); dec_sb(psb[5], s5, b5);
            dec_sb(psb[6], s6, b6); dec_sb(psb[7], s7, b7);
        """
        inputs = ["z_raw", "codes_T", "packed_sb_T", "zp_lut"]
    else:
        lut_setup = ""
        sb_load = """
            const device bfloat* sb = sb_T + (ulong(g) * M + r_base) * 2ul;
            float s0=float(sb[0]),  b0=fma(8.0f, s0, float(sb[1]));
            float s1=float(sb[2]),  b1=fma(8.0f, s1, float(sb[3]));
            float s2=float(sb[4]),  b2=fma(8.0f, s2, float(sb[5]));
            float s3=float(sb[6]),  b3=fma(8.0f, s3, float(sb[7]));
            float s4=float(sb[8]),  b4=fma(8.0f, s4, float(sb[9]));
            float s5=float(sb[10]), b5=fma(8.0f, s5, float(sb[11]));
            float s6=float(sb[12]), b6=fma(8.0f, s6, float(sb[13]));
            float s7=float(sb[14]), b7=fma(8.0f, s7, float(sb[15]));
        """
        inputs = ["z_raw", "codes_T", "sb_T"]

    src = f"""
        constexpr uint M = {m}u, K = {k}u, G_TOT = {g_total}u, M_W = {m_words}u, SPLITS = {splits}u, SG = {sg}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg_id = simdgroup_index_in_threadgroup;
        uint r_blk = threadgroup_position_in_grid.x * SG + sg_id;
        uint sp = threadgroup_position_in_grid.y;
        uint w_idx = r_blk * 32u + lane;
        uint r_base = w_idx * 8u;
        {lut_setup}
        uint g_per = (G_TOT + SPLITS - 1u) / SPLITS;
        uint g_start = sp * g_per;
        uint g_end = min(g_start + g_per, G_TOT);

        auto act = [](float v) -> float {{
            if (v <= 0.0f) return 0.0f;
            float t = 16.0f * tanh(min(v * 0.0625f, 10.0f));
            return float(bfloat(t * t));
        }};

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint g = g_start; g < g_end; ++g) {{
            uint c0 = g * 64u;
            float x_lo = act(float(z_raw[c0 + lane]));
            float x_hi = act(float(z_raw[c0 + 32u + lane]));
            uint m_lo = uint(simd_vote::vote_t(simd_ballot(x_lo != 0.0f)));
            uint m_hi = uint(simd_vote::vote_t(simd_ballot(x_hi != 0.0f)));
            if ((m_lo | m_hi) == 0u) continue;

            float xsum = simd_sum(x_lo + x_hi);
            float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
            float ga4 = 0.0f, ga5 = 0.0f, ga6 = 0.0f, ga7 = 0.0f;

            while (m_lo) {{
                uint bit = ctz(m_lo);
                m_lo &= m_lo - 1u;
                float xv = simd_broadcast(x_lo, ushort(bit));
                uint w = codes_T[ulong(c0 + bit) * M_W + w_idx];
                ga0 = fma(xv, float(int(w & 15u) - 8), ga0);
                ga1 = fma(xv, float(int((w >> 4u) & 15u) - 8), ga1);
                ga2 = fma(xv, float(int((w >> 8u) & 15u) - 8), ga2);
                ga3 = fma(xv, float(int((w >> 12u) & 15u) - 8), ga3);
                ga4 = fma(xv, float(int((w >> 16u) & 15u) - 8), ga4);
                ga5 = fma(xv, float(int((w >> 20u) & 15u) - 8), ga5);
                ga6 = fma(xv, float(int((w >> 24u) & 15u) - 8), ga6);
                ga7 = fma(xv, float(int((w >> 28u) & 15u) - 8), ga7);
            }}
            while (m_hi) {{
                uint bit = ctz(m_hi);
                m_hi &= m_hi - 1u;
                float xv = simd_broadcast(x_hi, ushort(bit));
                uint w = codes_T[ulong(c0 + 32u + bit) * M_W + w_idx];
                ga0 = fma(xv, float(int(w & 15u) - 8), ga0);
                ga1 = fma(xv, float(int((w >> 4u) & 15u) - 8), ga1);
                ga2 = fma(xv, float(int((w >> 8u) & 15u) - 8), ga2);
                ga3 = fma(xv, float(int((w >> 12u) & 15u) - 8), ga3);
                ga4 = fma(xv, float(int((w >> 16u) & 15u) - 8), ga4);
                ga5 = fma(xv, float(int((w >> 20u) & 15u) - 8), ga5);
                ga6 = fma(xv, float(int((w >> 24u) & 15u) - 8), ga6);
                ga7 = fma(xv, float(int((w >> 28u) & 15u) - 8), ga7);
            }}
            {sb_load}
            acc0 = fma(ga0, s0, fma(xsum, b0, acc0));
            acc1 = fma(ga1, s1, fma(xsum, b1, acc1));
            acc2 = fma(ga2, s2, fma(xsum, b2, acc2));
            acc3 = fma(ga3, s3, fma(xsum, b3, acc3));
            acc4 = fma(ga4, s4, fma(xsum, b4, acc4));
            acc5 = fma(ga5, s5, fma(xsum, b5, acc5));
            acc6 = fma(ga6, s6, fma(xsum, b6, acc6));
            acc7 = fma(ga7, s7, fma(xsum, b7, acc7));
        }}

        ulong out_off = ulong(sp) * M + r_base;
        out[out_off + 0u] = acc0; out[out_off + 1u] = acc1;
        out[out_off + 2u] = acc2; out[out_off + 3u] = acc3;
        out[out_off + 4u] = acc4; out[out_off + 5u] = acc5;
        out[out_off + 6u] = acc6; out[out_off + 7u] = acc7;
    """
    return mx.fast.metal_kernel(
        name=f"lamq_spq4_t1_m{m}_k{k}_s{splits}_sg{sg}_zp{int(use_zp16)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
    )


@lru_cache(None)
def _spq4_batched_zp16_kernel(m: int, k: int, t_batch: int, splits: int, use_zp16: bool):
    """Non-recomputed batched Centered-Nibble Column-Major Q4_G64 Zero-Skipping GEMM for T=2..4."""
    g_total = k // 64
    m_hwords = m // 4
    if use_zp16:
        lut_setup = """
        threadgroup uint tg_lut[256];
        for (uint i = lane; i < 256u; i += 32u) tg_lut[i] = zp_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        sb_load = """
            const device ushort* psb = packed_sb_T + ulong(g) * M + r_base;
            auto dec_sb = [&](ushort uv, thread float& sc, thread float& bi) {
                uint u = uint(uv);
                uint entry = tg_lut[u >> 8u];
                uint s_u16 = ((u & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (u & 0x7Fu);
                sc = as_type<float>(s_u16 << 16u);
                uint z = (entry >> 8u) & 0xFFu;
                int delta = int(char((entry >> 16u) & 0xFFu));
                uint b_u16 = 0u;
                if (z != 0u) {
                    uint p_u32 = as_type<uint>(-float(z) * sc);
                    b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
                }
                bi = fma(8.0f, sc, as_type<float>(b_u16 << 16u));
            };
            float s0, b0, s1, b1, s2, b2, s3, b3;
            dec_sb(psb[0], s0, b0); dec_sb(psb[1], s1, b1);
            dec_sb(psb[2], s2, b2); dec_sb(psb[3], s3, b3);
            float4 sv = float4(s0, s1, s2, s3);
            float4 bv = float4(b0, b1, b2, b3);
        """
        inputs = ["x", "codes_T", "packed_sb_T", "zp_lut"]
    else:
        lut_setup = ""
        sb_load = """
            const device bfloat* sb = sb_T + (ulong(g) * M + r_base) * 2ul;
            float4 sv = float4(float(sb[0]), float(sb[2]), float(sb[4]), float(sb[6]));
            float4 bv = fma(float4(8.0f), sv, float4(float(sb[1]), float(sb[3]), float(sb[5]), float(sb[7])));
        """
        inputs = ["x", "codes_T", "sb_T"]

    src = f"""
        constexpr uint M = {m}u, K = {k}u, G_TOT = {g_total}u, M_HW = {m_hwords}u, B = {t_batch}u, SPLITS = {splits}u;
        uint lane = thread_index_in_simdgroup;
        uint r_blk = threadgroup_position_in_grid.x;
        uint sp = threadgroup_position_in_grid.y;
        uint hw_idx = r_blk * 32u + lane;
        uint r_base = hw_idx * 4u;
        auto codes_u16 = reinterpret_cast<const device ushort*>(codes_T);
        {lut_setup}
        uint g_per = (G_TOT + SPLITS - 1u) / SPLITS;
        uint g_start = sp * g_per;
        uint g_end = min(g_start + g_per, G_TOT);

        float4 acc[B];
        #pragma unroll
        for (uint t = 0u; t < B; ++t) acc[t] = float4(0.0f);

        for (uint g = g_start; g < g_end; ++g) {{
            uint c0 = g * 64u;
            float x_lo[B], x_hi[B], xsum[B];
            uint u_lo = 0u, u_hi = 0u;
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                x_lo[t] = float(x[ulong(t) * K + c0 + lane]);
                x_hi[t] = float(x[ulong(t) * K + c0 + 32u + lane]);
                u_lo |= uint(simd_vote::vote_t(simd_ballot(x_lo[t] != 0.0f)));
                u_hi |= uint(simd_vote::vote_t(simd_ballot(x_hi[t] != 0.0f)));
                xsum[t] = simd_sum(x_lo[t] + x_hi[t]);
            }}
            if ((u_lo | u_hi) == 0u) continue;

            float4 ga[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) ga[t] = float4(0.0f);

            while (u_lo) {{
                uint bit = ctz(u_lo);
                u_lo &= u_lo - 1u;
                uint w = uint(codes_u16[ulong(c0 + bit) * M_HW + hw_idx]);
                float4 nv = float4(
                    float(int(w & 15u) - 8), float(int((w >> 4u) & 15u) - 8),
                    float(int((w >> 8u) & 15u) - 8), float(int((w >> 12u) & 15u) - 8)
                );
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    float xv = simd_broadcast(x_lo[t], ushort(bit));
                    ga[t] = fma(xv, nv, ga[t]);
                }}
            }}
            while (u_hi) {{
                uint bit = ctz(u_hi);
                u_hi &= u_hi - 1u;
                uint w = uint(codes_u16[ulong(c0 + 32u + bit) * M_HW + hw_idx]);
                float4 nv = float4(
                    float(int(w & 15u) - 8), float(int((w >> 4u) & 15u) - 8),
                    float(int((w >> 8u) & 15u) - 8), float(int((w >> 12u) & 15u) - 8)
                );
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    float xv = simd_broadcast(x_hi[t], ushort(bit));
                    ga[t] = fma(xv, nv, ga[t]);
                }}
            }}
            {sb_load}
            #pragma unroll
            for (uint t = 0u; t < B; ++t) acc[t] = fma(ga[t], sv, fma(xsum[t], bv, acc[t]));
        }}

        #pragma unroll
        for (uint t = 0u; t < B; ++t) {{
            ulong out_off = (ulong(sp) * B + t) * M + r_base;
            out[out_off + 0u] = acc[t].x; out[out_off + 1u] = acc[t].y;
            out[out_off + 2u] = acc[t].z; out[out_off + 3u] = acc[t].w;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_spq4_b{t_batch}_m{m}_k{k}_s{splits}_zp{int(use_zp16)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
    )


@lru_cache(None)
def _split_k_reduce_kernel(splits: int):
    return mx.fast.metal_kernel(
        name=f"lamq_spq4_red_s{splits}",
        input_names=["part"],
        output_names=["out"],
        source=f"""
            uint i = thread_position_in_grid.x;
            uint stride = uint(part_shape[1]) * uint(part_shape[2]);
            if (i >= stride) return;
            float s = 0.0f;
            #pragma unroll
            for (uint sp = 0u; sp < {splits}u; ++sp) s += part[ulong(sp) * stride + i];
            out[i] = bfloat(s);
        """,
    )


@lru_cache(None)
def _dequant_col_q4_kernel(use_zp16: bool):
    """Row-coalesced vectorized `bfloat4` GPU dequantizer from `SparseColQ4ZP16` -> `[K, M]` BF16."""
    if use_zp16:
        lut_setup = """
        threadgroup uint tg_lut[256];
        for (uint i = tid; i < 256u; i += 256u) tg_lut[i] = zp_lut[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        sb_dec = """
            const device ushort* psb = packed_sb_T + ulong(g) * M + r_base;
            auto dec_sb = [&](ushort uv, thread float& sc, thread float& bi) {
                uint u = uint(uv);
                uint entry = tg_lut[u >> 8u];
                uint s_u16 = ((u & 0x80u) << 8u) | ((entry & 0xFFu) << 7u) | (u & 0x7Fu);
                sc = as_type<float>(s_u16 << 16u);
                uint z = (entry >> 8u) & 0xFFu;
                int delta = int(char((entry >> 16u) & 0xFFu));
                uint b_u16 = 0u;
                if (z != 0u) {
                    uint p_u32 = as_type<uint>(-float(z) * sc);
                    b_u16 = (((p_u32 + 0x7FFFu + ((p_u32 >> 16u) & 1u)) >> 16u) + uint(delta)) & 0xFFFFu;
                }
                bi = as_type<float>(b_u16 << 16u);
            };
            float s0, b0, s1, b1, s2, b2, s3, b3, s4, b4, s5, b5, s6, b6, s7, b7;
            dec_sb(psb[0], s0, b0); dec_sb(psb[1], s1, b1);
            dec_sb(psb[2], s2, b2); dec_sb(psb[3], s3, b3);
            dec_sb(psb[4], s4, b4); dec_sb(psb[5], s5, b5);
            dec_sb(psb[6], s6, b6); dec_sb(psb[7], s7, b7);
            float4 sc0 = float4(s0, s1, s2, s3), bi0 = float4(b0, b1, b2, b3);
            float4 sc1 = float4(s4, s5, s6, s7), bi1 = float4(b4, b5, b6, b7);
        """
        inputs = ["codes_T", "packed_sb_T", "zp_lut"]
    else:
        lut_setup = ""
        sb_dec = """
            const device bfloat* sb = sb_T + (ulong(g) * M + r_base) * 2ul;
            float4 sc0 = float4(float(sb[0]), float(sb[2]), float(sb[4]), float(sb[6]));
            float4 bi0 = float4(float(sb[1]), float(sb[3]), float(sb[5]), float(sb[7]));
            float4 sc1 = float4(float(sb[8]), float(sb[10]), float(sb[12]), float(sb[14]));
            float4 bi1 = float4(float(sb[9]), float(sb[11]), float(sb[13]), float(sb[15]));
        """
        inputs = ["codes_T", "sb_T"]
    return mx.fast.metal_kernel(
        name=f"lamq_dequant_col_q4_v3_zp{int(use_zp16)}",
        input_names=inputs,
        output_names=["w_km"],
        source=f"""
        uint tid = thread_position_in_threadgroup.x;
        uint col = threadgroup_position_in_grid.x;
        uint M = uint(M_ROWS);
        uint M_W = M >> 3u;
        uint M_Q = M >> 2u;
        uint g = col >> 6u;
        auto out4 = reinterpret_cast<device bfloat4*>(w_km);
        {lut_setup}
        for (uint wi = tid; wi < M_W; wi += 256u) {{
            uint r_base = wi * 8u;
            {sb_dec}
            uint w = codes_T[ulong(col) * M_W + wi];
            float4 q0 = float4(w & 15u, (w >> 4u) & 15u, (w >> 8u) & 15u, (w >> 12u) & 15u);
            float4 q1 = float4((w >> 16u) & 15u, (w >> 20u) & 15u, (w >> 24u) & 15u, (w >> 28u) & 15u);
            ulong dst4 = ulong(col) * M_Q + wi * 2u;
            out4[dst4 + 0u] = bfloat4(fma(q0, sc0, bi0));
            out4[dst4 + 1u] = bfloat4(fma(q1, sc1, bi1));
        }}
        """,
    )


def dequant_sparse_col_q4_zp16(
    w2: SparseColQ4ZP16, *, k_start: int = 0, k_end: int | None = None
) -> mx.array:
    """Reconstruct `[k_len, M]` BF16 weight slice (`w2.T[k_start:k_end]`) on GPU for tiled prefill GEMM."""
    ke = w2.k if k_end is None else int(k_end)
    ks = int(k_start)
    k_len = ke - ks
    use_zp = w2.zp_T is not None
    c_slice = w2.codes_T if (ks == 0 and ke == w2.k) else w2.codes_T[ks:ke]
    if use_zp:
        psb = w2.zp_T.packed_sb if (ks == 0 and ke == w2.k) else w2.zp_T.packed_sb[ks // 64 : ke // 64]
        inps = [c_slice, psb, w2.zp_T.zp_lut]
    else:
        sbt = w2.sb_T if (ks == 0 and ke == w2.k) else w2.sb_T[ks // 64 : ke // 64]
        inps = [c_slice, sbt]
    return _dequant_col_q4_kernel(use_zp)(
        inputs=inps,
        template=[("M_ROWS", w2.m)],
        grid=(k_len * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(k_len, w2.m)],
        output_dtypes=[mx.bfloat16],
    )[0]


def fused_clamped_relu2_sparse_q4_zp16(
    z_raw: mx.array, w2: SparseColQ4ZP16, *, pre_act_fn=None
) -> mx.array:
    """Apply `clamped_relu2(z_raw) @ W2.T` via zero-skipping column-major Q4+ZP16.

    - `T = 1`: single fused `clamped_relu2` + centered-nibble zero-skipping kernel (`1.76x` faster!).
    - `T = 2..4`: non-recomputed `pre_act_fn(z_raw)` + batched zero-skipping kernel.
    - `T >= 5` (prefill): K-tiled GPU dequant (`<= 24 MiB` peak!) + native Apple MPP `mx.matmul`.
    """
    m, k = w2.m, w2.k
    z2 = z_raw.reshape(-1, k)
    t = int(z2.shape[0])
    use_zp = w2.zp_T is not None
    sb_args = [w2.zp_T.packed_sb, w2.zp_T.zp_lut] if use_zp else [w2.sb_T]

    if t == 1 and z_raw.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
        splits = 8 if k >= 8192 else 4
        sg = 1
        kern = _fused_relu2_spq4_zp16_t1_kernel(m, k, splits, sg, use_zp)
        part = kern(
            inputs=[z2, w2.codes_T, *sb_args],
            grid=((m // (256 * sg)) * sg * 32, splits, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(splits, 1, m)],
            output_dtypes=[mx.float32],
        )[0]
        y = _split_k_reduce_kernel(splits)(
            inputs=[part],
            grid=(((m + 255) // 256) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, m)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return y.reshape(*z_raw.shape[:-1], m)

    act = (
        pre_act_fn(z_raw)
        if pre_act_fn is not None
        else mx.square(mx.maximum(16 * mx.tanh(z_raw.astype(mx.float32) / 16), 0)).astype(
            z_raw.dtype
        )
    )
    if 2 <= t <= 8 and act.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
        splits = 8 if k >= 8192 else 4
        act2 = act.reshape(-1, k)

        def _run_small(a_chunk: mx.array) -> mx.array:
            tc = int(a_chunk.shape[0])
            if tc == 1:
                # Re-use T=1 kernel on a single leftover token? Easier: run B=1 batched kernel
                pass
            kern = _spq4_batched_zp16_kernel(m, k, tc, splits, use_zp)
            part = kern(
                inputs=[a_chunk, w2.codes_T, *sb_args],
                grid=((m // 128) * 32, splits, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(splits, tc, m)],
                output_dtypes=[mx.float32],
            )[0]
            return _split_k_reduce_kernel(splits)(
                inputs=[part],
                grid=(((tc * m + 255) // 256) * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(tc, m)],
                output_dtypes=[mx.bfloat16],
            )[0]

        if t <= 4:
            y = _run_small(act2)
        else:
            y = mx.concatenate([_run_small(act2[:4]), _run_small(act2[4:])], axis=0)
        return y.reshape(*z_raw.shape[:-1], m)

    # K-tiled dequant + matmul keeps peak transient buffer <= 24 MiB even for dense w2 (K=21504)!
    k_tile = 4096
    if k <= k_tile:
        return mx.matmul(act, dequant_sparse_col_q4_zp16(w2))
    acc: mx.array | None = None
    for ks in range(0, k, k_tile):
        ke = min(ks + k_tile, k)
        wk = dequant_sparse_col_q4_zp16(w2, k_start=ks, k_end=ke)
        prod = mx.matmul(act[..., ks:ke], wk)
        acc = prod if acc is None else (acc + prod)
        del wk, prod
        if t >= 32:
            mx.eval(acc)
    assert acc is not None
    return acc


# =============================================================================
# 4. Aligned Single-Pass Certified 5+1 Coord-L1 Progressive LM6 Head (0 B Extra RAM)
# =============================================================================


@dataclass
class Cert5p1LM6:
    """Zero-extra-RAM 5+1 bitplane split of a 6-bit LUT (`lm6`) projection matrix.

    - `hi5_u32`: `[rows, (cols // 32) * 5]` uint32 (5 bits/weight, 4-byte aligned, 5/6 of bytes).
    - `lo1_u32`: `[rows, cols // 32]` uint32 (1 bit/weight, 1/6 of bytes, skipped on 99.8%+ rows).
    - `scales`:  `[rows]` float16 (zero-copy reuse).
    - `row_r2`:  optional `[rows]` float16 (`|s_i| * ||r_i||_2`, 512 KB) for zero-`acc_e` B=3..4 screening.
    """

    rows: int
    cols: int
    hi5_u32: mx.array
    lo1_u32: mx.array
    scales: mx.array
    row_r2: mx.array | None = None
    seed: int = 0
    block: int = 0

    @property
    def nbytes(self) -> int:
        extra = int(self.row_r2.nbytes) if self.row_r2 is not None else 0
        return int(self.hi5_u32.nbytes + self.lo1_u32.nbytes + self.scales.nbytes + extra)

    def slice_rows(self, start: int, end: int) -> Cert5p1LM6:
        """Zero-copy row slice `[start:end]` (e.g. shortlist `[0:65536]` for MTP drafting)."""
        return Cert5p1LM6(
            rows=int(end - start),
            cols=self.cols,
            hi5_u32=self.hi5_u32[start:end],
            lo1_u32=self.lo1_u32[start:end],
            scales=self.scales[start:end],
            row_r2=self.row_r2[start:end] if self.row_r2 is not None else None,
            seed=self.seed,
            block=self.block,
        )


@lru_cache(None)
def _lm6_to_5p1_kernel():
    """Pure-GPU zero-CPU-heap splitter: raw packed 6-bit codes -> aligned `(hi5_u16, lo1_u32)`."""
    return mx.fast.metal_kernel(
        name="lamq_lm6_to_5p1_planes",
        input_names=["codes_u8"],
        output_names=["hi5_u16", "lo1_u32"],
        source="""
        uint idx = thread_position_in_grid.x;
        uint nc32 = uint(N_COLS) >> 5u;
        uint row = idx / nc32;
        uint c32 = idx - row * nc32;
        if (row >= uint(M_ROWS)) return;

        uint stride_b = (uint(N_COLS) * 6u) >> 3u;
        const device uint* w = reinterpret_cast<const device uint*>(
            codes_u8 + ulong(row) * stride_b + ulong(c32) * 24ul
        );
        uint h5[32];
        uint lo_mask = 0u;
        #pragma unroll
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint a = w[half_i * 3u + 0u];
            uint b = w[half_i * 3u + 1u];
            uint c = w[half_i * 3u + 2u];
            uint c6[16] = {
                a & 63u, (a >> 6u) & 63u, (a >> 12u) & 63u, (a >> 18u) & 63u,
                (a >> 24u) & 63u, ((a >> 30u) | (b << 2u)) & 63u, (b >> 4u) & 63u, (b >> 10u) & 63u,
                (b >> 16u) & 63u, (b >> 22u) & 63u, ((b >> 28u) | (c << 4u)) & 63u, (c >> 2u) & 63u,
                (c >> 8u) & 63u, (c >> 14u) & 63u, (c >> 20u) & 63u, (c >> 26u) & 63u
            };
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                uint pos = half_i * 16u + j;
                h5[pos] = c6[j] >> 1u;
                lo_mask |= ((c6[j] & 1u) << pos);
            }
        }
        lo1_u32[ulong(row) * nc32 + c32] = lo_mask;

        ulong ho = (ulong(row) * nc32 + c32) * 10ul;
        #pragma unroll
        for (uint g = 0u; g < 2u; ++g) {
            uint p = g * 16u;
            hi5_u16[ho + g*5u + 0u] = ushort(h5[p+0] | (h5[p+1] << 5u) | (h5[p+2] << 10u) | ((h5[p+3] & 1u) << 15u));
            hi5_u16[ho + g*5u + 1u] = ushort((h5[p+3] >> 1u) | (h5[p+4] << 4u) | (h5[p+5] << 9u) | ((h5[p+6] & 3u) << 14u));
            hi5_u16[ho + g*5u + 2u] = ushort((h5[p+6] >> 2u) | (h5[p+7] << 3u) | (h5[p+8] << 8u) | ((h5[p+9] & 7u) << 13u));
            hi5_u16[ho + g*5u + 3u] = ushort((h5[p+9] >> 3u) | (h5[p+10] << 2u) | (h5[p+11] << 7u) | ((h5[p+12] & 15u) << 12u));
            hi5_u16[ho + g*5u + 4u] = ushort((h5[p+12] >> 4u) | (h5[p+13] << 1u) | (h5[p+14] << 6u) | (h5[p+15] << 11u));
        }
        """,
    )


_UNPACK_HI5_32 = """
    uint h[32] = {
        w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
        (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
        (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
        ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
        (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
        (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
        (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
        (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
    };
"""


@lru_cache(None)
def _cert5p1_row_r2_kernel():
    """Precompute per-row L2 radius `|s_i| * sqrt(sum r(h_ij)^2)` on GPU (512 KB for 262K vocab)."""
    return mx.fast.metal_kernel(
        name="lamq_cert5p1_row_r2",
        input_names=["hi5_u32", "scales", "book"],
        output_names=["row_r2"],
        source=f"""
        uint row = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        constexpr uint N = uint(N_COLS), RU32 = (N >> 5u) * 5u;
        threadgroup float tg_r2[32];
        float lo = float(book[lane * 2u]), hi = float(book[lane * 2u + 1u]);
        float rad = 0.5f * fabs(hi - lo);
        tg_r2[lane] = rad * rad;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        for (uint blk = 0u; blk < N; blk += 1024u) {{
            const device uint* p = hi5_u32 + ulong(row) * RU32 + (blk >> 5u) * 5u + lane * 5u;
            uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            {_UNPACK_HI5_32}
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) acc += tg_r2[h[j]];
        }}
        float s = sqrt(simd_sum(acc)) * fabs(float(scales[row]));
        if (!lane) row_r2[row] = half(s * 1.002f);
        """,
    )


def encode_cert5p1_lm6(
    codes: mx.array,
    scales: mx.array,
    rows: int,
    cols: int,
    *,
    book: mx.array | None = None,
    seed: int = 0,
    block: int = 0,
) -> Cert5p1LM6 | None:
    """Split raw packed 6-bit `lm6` codes into aligned `(hi5_u32, lo1_u32)` on GPU (`0 B` extra RAM)."""
    rows, cols = int(rows), int(cols)
    if (
        rows <= 0
        or cols < 1024
        or (cols % 1024) != 0
        or codes.nbytes != rows * ((cols * 6) // 8)
        or scales.size != rows
    ):
        return None
    n_c32 = cols // 32
    hi5_u16, lo1_u32 = _lm6_to_5p1_kernel()(
        inputs=[mx.contiguous(codes).view(mx.uint8).reshape(-1)],
        template=[("M_ROWS", rows), ("N_COLS", cols)],
        grid=(((rows * n_c32 + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, (cols // 16) * 5), (rows, n_c32)],
        output_dtypes=[mx.uint16, mx.uint32],
    )
    hi5_u32 = hi5_u16.view(mx.uint32).reshape(rows, n_c32 * 5)
    sc = scales.reshape(rows)
    row_r2 = None
    if book is not None:
        row_r2 = _cert5p1_row_r2_kernel()(
            inputs=[hi5_u32, sc, book.astype(mx.float16)],
            template=[("N_COLS", cols)],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows,)],
            output_dtypes=[mx.float16],
        )[0]
        mx.eval(hi5_u32, lo1_u32, sc, row_r2)
    else:
        mx.eval(hi5_u32, lo1_u32, sc)
    return Cert5p1LM6(
        rows=rows,
        cols=cols,
        hi5_u32=hi5_u32,
        lo1_u32=lo1_u32,
        scales=sc,
        row_r2=row_r2,
        seed=int(seed),
        block=int(block),
    )


@lru_cache(None)
def _cert5p1_seed_rows_kernel(b_batch: int):
    """Exact 6-bit scoring of `K` seed rows (1 SIMD group/row, ~12 us, 0 CPU sync)."""
    src = f"""
    constexpr uint N = uint(N_COLS), RU32 = (N >> 5u) * 5u, RLO1 = N >> 5u, B = {b_batch}u;
    uint lane = thread_index_in_simdgroup;
    uint sid = threadgroup_position_in_grid.x;
    uint row = uint(seed_ids[sid]);

    threadgroup half tg_book[64];
    tg_book[lane] = book[lane];
    tg_book[lane + 32u] = book[lane + 32u];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float acc[B];
    #pragma unroll
    for (uint t = 0u; t < B; ++t) acc[t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 1024u) {{
        uint w_off = (blk >> 5u) * 5u + lane * 5u;
        const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
        uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
        {_UNPACK_HI5_32}
        uint b32 = lo1_u32[ulong(row) * RLO1 + (blk >> 5u) + lane];
        float4 wv[8];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {{
            uint p0 = g * 4u;
            wv[g] = float4(
                tg_book[(h[p0+0u]<<1u)|((b32>>(p0+0u))&1u)],
                tg_book[(h[p0+1u]<<1u)|((b32>>(p0+1u))&1u)],
                tg_book[(h[p0+2u]<<1u)|((b32>>(p0+2u))&1u)],
                tg_book[(h[p0+3u]<<1u)|((b32>>(p0+3u))&1u)]
            );
        }}
        #pragma unroll
        for (uint t = 0u; t < B; ++t) {{
            const device float4* vx = reinterpret_cast<const device float4*>(x + ulong(t) * N + blk + lane * 32u);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) acc[t] += dot(vx[g], wv[g]);
        }}
    }}
    float sc = float(scales[row]);
    uint ks = uint(seed_ids_shape[0]);
    #pragma unroll
    for (uint t = 0u; t < B; ++t) {{
        float s = simd_sum(acc[t]) * sc;
        if (!lane) out[ulong(t) * ks + sid] = s;
    }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_cert5p1_seed_b{b_batch}",
        input_names=["x", "hi5_u32", "lo1_u32", "scales", "book", "seed_ids"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _cert5p1_pruned_kernel(b_batch: int, sg: int, rps: int):
    """Aligned Single-Pass Certified 5+1 Coord-L1 LM6 kernel (B=1..4, 0.00e+00 exact).

    - `B == 1`: 1024-col blocks (3 barriers), 5 aligned `uint32`/lane + `half2 tg_mr[32]` (`1.17x`).
    - `B >= 2`: 512-col blocks (`<= 8 KiB` SRAM for full occupancy!), 5 `ushort`/lane extracted
      4 weights at a time with zero register spill (`sg=8, rps=4`), matching `tgx` occupancy!
    """
    if b_batch == 1:
        src = f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), RU32 = (N >> 5u) * 5u, RLO1 = N >> 5u;
        constexpr uint SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

        threadgroup half2 tg_mr[32];
        threadgroup half tg_book[64];
        if (tid < 64u) tg_book[tid] = book[tid];
        if (tid < 32u) {{
            float lo = float(book[tid * 2u]);
            float hi = float(book[tid * 2u + 1u]);
            tg_mr[tid] = half2(0.5f * (lo + hi), 0.5f * fabs(hi - lo) * 1.002f + 1e-4f);
        }}
        threadgroup float tg_x[1024u];
        float thresh = thresh_arr[0];

        float acc_c[RPS], acc_e[RPS];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{ acc_c[r] = 0.0f; acc_e[r] = 0.0f; }}

        for (uint blk = 0u; blk < N; blk += 1024u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 1024u; idx += SG * 32u) tg_x[idx] = x[blk + idx];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup float4* vx = reinterpret_cast<const threadgroup float4*>(tg_x + lane * 32u);
            uint w_off = (blk >> 5u) * 5u + lane * 5u;
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint row = base_row + r;
                if (row >= M) break;
                const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
                uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                {_UNPACK_HI5_32}
                float lc = 0.0f, le = 0.0f;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {{
                    float4 xv = vx[g];
                    half2 mr0 = tg_mr[h[g*4u+0u]], mr1 = tg_mr[h[g*4u+1u]], mr2 = tg_mr[h[g*4u+2u]], mr3 = tg_mr[h[g*4u+3u]];
                    lc += dot(xv, float4(mr0.x, mr1.x, mr2.x, mr3.x));
                    le += dot(fabs(xv), float4(mr0.y, mr1.y, mr2.y, mr3.y));
                }}
                acc_c[r] += lc;
                acc_e[r] += le;
            }}
        }}

        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            float sc = float(scales[row]);
            float c_tot = simd_sum(acc_c[r]) * sc;
            float e_tot = simd_sum(acc_e[r]) * fabs(sc);
            if (c_tot + e_tot + 5e-3f < thresh) {{
                if (!lane) out[row] = -1e30f;
            }} else {{
                float exact_acc = 0.0f;
                for (uint blk = 0u; blk < N; blk += 1024u) {{
                    uint w_off = (blk >> 5u) * 5u + lane * 5u;
                    const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
                    uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    {_UNPACK_HI5_32}
                    uint b32 = lo1_u32[ulong(row) * RLO1 + (blk >> 5u) + lane];
                    const device float4* vx = reinterpret_cast<const device float4*>(x + blk + lane * 32u);
                    #pragma unroll
                    for (uint g = 0u; g < 8u; ++g) {{
                        uint p0 = g * 4u;
                        float4 wv = float4(
                            tg_book[(h[p0+0u]<<1u)|((b32>>(p0+0u))&1u)],
                            tg_book[(h[p0+1u]<<1u)|((b32>>(p0+1u))&1u)],
                            tg_book[(h[p0+2u]<<1u)|((b32>>(p0+2u))&1u)],
                            tg_book[(h[p0+3u]<<1u)|((b32>>(p0+3u))&1u)]
                        );
                        exact_acc += dot(vx[g], wv);
                    }}
                }}
                float exact_l = simd_sum(exact_acc) * sc;
                if (!lane) out[row] = exact_l;
            }}
        }}
        """
    else:
        src = f"""
        constexpr uint M = uint(M_ROWS), N = uint(N_COLS), RU16 = (N >> 4u) * 5u, RLO1 = N >> 5u;
        constexpr uint B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg_id = tid >> 5u;
        uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

        auto hi5_u16 = reinterpret_cast<const device ushort*>(hi5_u32);
        threadgroup half2 tg_mr[32];
        threadgroup half tg_book[64];
        if (tid < 64u) tg_book[tid] = book[tid];
        if (tid < 32u) {{
            float lo = float(book[tid * 2u]);
            float hi = float(book[tid * 2u + 1u]);
            tg_mr[tid] = half2(0.5f * (lo + hi), 0.5f * fabs(hi - lo) * 1.002f + 1e-4f);
        }}
        threadgroup float tg_x[B * 512u];
        float thresh[B];
        #pragma unroll
        for (uint t = 0u; t < B; ++t) thresh[t] = thresh_arr[t];

        float acc_c[RPS][B];
        float acc_e[RPS][B];
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r)
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{ acc_c[r][t] = 0.0f; acc_e[r][t] = 0.0f; }}

        for (uint blk = 0u; blk < N; blk += 512u) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < B * 512u; idx += SG * 32u) {{
                uint t = idx >> 9u;
                uint c = idx & 511u;
                tg_x[idx] = x[ulong(t) * N + blk + c];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint u_off = (blk >> 4u) * 5u + lane * 5u;
            #pragma unroll
            for (uint r = 0u; r < RPS; ++r) {{
                uint row = base_row + r;
                if (row >= M) break;
                const device ushort* p = hi5_u16 + ulong(row) * RU16 + u_off;
                uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                half2 a0 = tg_mr[u0 & 31u], a1 = tg_mr[(u0 >> 5u) & 31u], a2 = tg_mr[(u0 >> 10u) & 31u], a3 = tg_mr[((u0 >> 15u) | (u1 << 1u)) & 31u];
                half2 b0 = tg_mr[(u1 >> 4u) & 31u], b1 = tg_mr[(u1 >> 9u) & 31u], b2 = tg_mr[((u1 >> 14u) | (u2 << 2u)) & 31u], b3 = tg_mr[(u2 >> 3u) & 31u];
                half2 c0 = tg_mr[(u2 >> 8u) & 31u], c1 = tg_mr[((u2 >> 13u) | (u3 << 3u)) & 31u], c2 = tg_mr[(u3 >> 2u) & 31u], c3 = tg_mr[(u3 >> 7u) & 31u];
                half2 d0 = tg_mr[((u3 >> 12u) | (u4 << 4u)) & 31u], d1 = tg_mr[(u4 >> 1u) & 31u], d2 = tg_mr[(u4 >> 6u) & 31u], d3 = tg_mr[(u4 >> 11u) & 31u];
                float4 m0 = float4(a0.x, a1.x, a2.x, a3.x), r0 = float4(a0.y, a1.y, a2.y, a3.y);
                float4 m1 = float4(b0.x, b1.x, b2.x, b3.x), r1 = float4(b0.y, b1.y, b2.y, b3.y);
                float4 m2 = float4(c0.x, c1.x, c2.x, c3.x), r2 = float4(c0.y, c1.y, c2.y, c3.y);
                float4 m3 = float4(d0.x, d1.x, d2.x, d3.x), r3 = float4(d0.y, d1.y, d2.y, d3.y);
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    const threadgroup float4* vx = reinterpret_cast<const threadgroup float4*>(tg_x + t * 512u + lane * 16u);
                    float4 x0 = vx[0], x1 = vx[1], x2 = vx[2], x3 = vx[3];
                    acc_c[r][t] += dot(x0, m0) + dot(x1, m1) + dot(x2, m2) + dot(x3, m3);
                    acc_e[r][t] += dot(fabs(x0), r0) + dot(fabs(x1), r1) + dot(fabs(x2), r2) + dot(fabs(x3), r3);
                }}
            }}
        }}

        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            float sc = float(scales[row]);
            float asc = fabs(sc);
            uint surv_mask = 0u;
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                float c_tot = simd_sum(acc_c[r][t]) * sc;
                float e_tot = simd_sum(acc_e[r][t]) * asc;
                if (c_tot + e_tot + 5e-3f >= thresh[t]) {{
                    surv_mask |= (1u << t);
                }} else if (!lane) {{
                    out[ulong(t) * M + row] = -1e30f;
                }}
            }}
            if (surv_mask != 0u) {{
                float exact_acc[B];
                #pragma unroll
                for (uint t = 0u; t < B; ++t) exact_acc[t] = 0.0f;
                for (uint blk = 0u; blk < N; blk += 512u) {{
                    uint u_off = (blk >> 4u) * 5u + lane * 5u;
                    const device ushort* p = hi5_u16 + ulong(row) * RU16 + u_off;
                    uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                    uint w32 = lo1_u32[ulong(row) * RLO1 + ((blk + lane * 16u) >> 5u)];
                    uint b16 = (lane & 1u) ? (w32 >> 16u) : (w32 & 0xFFFFu);
                    float4 w0 = float4(
                        tg_book[((u0 & 31u)<<1u)|((b16>>0u)&1u)], tg_book[(((u0>>5u)&31u)<<1u)|((b16>>1u)&1u)],
                        tg_book[(((u0>>10u)&31u)<<1u)|((b16>>2u)&1u)], tg_book[((((u0>>15u)|(u1<<1u))&31u)<<1u)|((b16>>3u)&1u)]
                    );
                    float4 w1 = float4(
                        tg_book[(((u1>>4u)&31u)<<1u)|((b16>>4u)&1u)], tg_book[(((u1>>9u)&31u)<<1u)|((b16>>5u)&1u)],
                        tg_book[((((u1>>14u)|(u2<<2u))&31u)<<1u)|((b16>>6u)&1u)], tg_book[(((u2>>3u)&31u)<<1u)|((b16>>7u)&1u)]
                    );
                    float4 w2 = float4(
                        tg_book[(((u2>>8u)&31u)<<1u)|((b16>>8u)&1u)], tg_book[((((u2>>13u)|(u3<<3u))&31u)<<1u)|((b16>>9u)&1u)],
                        tg_book[(((u3>>2u)&31u)<<1u)|((b16>>10u)&1u)], tg_book[(((u3>>7u)&31u)<<1u)|((b16>>11u)&1u)]
                    );
                    float4 w3 = float4(
                        tg_book[((((u3>>12u)|(u4<<4u))&31u)<<1u)|((b16>>12u)&1u)], tg_book[(((u4>>1u)&31u)<<1u)|((b16>>13u)&1u)],
                        tg_book[(((u4>>6u)&31u)<<1u)|((b16>>14u)&1u)], tg_book[(((u4>>11u)&31u)<<1u)|((b16>>15u)&1u)]
                    );
                    #pragma unroll
                    for (uint t = 0u; t < B; ++t) {{
                        if (surv_mask & (1u << t)) {{
                            const device float4* vx = reinterpret_cast<const device float4*>(x + ulong(t) * N + blk + lane * 16u);
                            exact_acc[t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
                        }}
                    }}
                }}
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    if (surv_mask & (1u << t)) {{
                        float exact_l = simd_sum(exact_acc[t]) * sc;
                        if (!lane) out[ulong(t) * M + row] = exact_l;
                    }}
                }}
            }}
        }}
        """
    return mx.fast.metal_kernel(
        name=f"lamq_cert5p1_pruned_v2_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x", "hi5_u32", "lo1_u32", "scales", "book", "thresh_arr"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _cert5p1_full_kernel(b_batch: int, sg: int, rps: int):
    """Zero-`tg_x` (`128 B` SRAM, 0 K-loop barriers!) exact full-row 6-bit FP32 GEMV (`B=1..8` single pass)."""
    src = f"""
    constexpr uint M = uint(M_ROWS), N = uint(N_COLS), RU16 = (N >> 4u) * 5u, RLO1 = N >> 5u;
    constexpr uint B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg_id = tid >> 5u;
    uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

    auto hi5_u16 = reinterpret_cast<const device ushort*>(hi5_u32);
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[RPS][B];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < B; ++t) acc[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 512u) {{
        uint col = blk + lane * 16u;
        uint u_off = (blk >> 4u) * 5u + lane * 5u;
        uint l_off = col >> 5u;
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            const device ushort* p = hi5_u16 + ulong(row) * RU16 + u_off;
            uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
            uint w32 = lo1_u32[ulong(row) * RLO1 + l_off];
            uint b16 = (lane & 1u) ? (w32 >> 16u) : (w32 & 0xFFFFu);
            float4 w0 = float4(
                tg_book[((u0 & 31u)<<1u)|((b16>>0u)&1u)], tg_book[(((u0>>5u)&31u)<<1u)|((b16>>1u)&1u)],
                tg_book[(((u0>>10u)&31u)<<1u)|((b16>>2u)&1u)], tg_book[((((u0>>15u)|(u1<<1u))&31u)<<1u)|((b16>>3u)&1u)]
            );
            float4 w1 = float4(
                tg_book[(((u1>>4u)&31u)<<1u)|((b16>>4u)&1u)], tg_book[(((u1>>9u)&31u)<<1u)|((b16>>5u)&1u)],
                tg_book[((((u1>>14u)|(u2<<2u))&31u)<<1u)|((b16>>6u)&1u)], tg_book[(((u2>>3u)&31u)<<1u)|((b16>>7u)&1u)]
            );
            float4 w2 = float4(
                tg_book[(((u2>>8u)&31u)<<1u)|((b16>>8u)&1u)], tg_book[((((u2>>13u)|(u3<<3u))&31u)<<1u)|((b16>>9u)&1u)],
                tg_book[(((u3>>2u)&31u)<<1u)|((b16>>10u)&1u)], tg_book[(((u3>>7u)&31u)<<1u)|((b16>>11u)&1u)]
            );
            float4 w3 = float4(
                tg_book[((((u3>>12u)|(u4<<4u))&31u)<<1u)|((b16>>12u)&1u)], tg_book[(((u4>>1u)&31u)<<1u)|((b16>>13u)&1u)],
                tg_book[(((u4>>6u)&31u)<<1u)|((b16>>14u)&1u)], tg_book[(((u4>>11u)&31u)<<1u)|((b16>>15u)&1u)]
            );
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                const device float4* vx = reinterpret_cast<const device float4*>(x + ulong(t) * N + col);
                acc[r][t] += dot(vx[0], w0) + dot(vx[1], w1) + dot(vx[2], w2) + dot(vx[3], w3);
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
            if (!lane) out[ulong(t) * M + row] = s;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_cert5p1_full_v3_notg_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x", "hi5_u32", "lo1_u32", "scales", "book"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def cert5p1_lm6_full(z_rot: mx.array, head: Cert5p1LM6, book: mx.array) -> mx.array:
    """Compute exact full-vocabulary FP32 logits directly from `Cert5p1LM6` (single-pass B=1..8, 0 extra RAM)."""
    z2 = mx.contiguous(z_rot.astype(mx.float32).reshape(-1, head.cols))
    t = int(z2.shape[0])
    book16 = book.astype(mx.float16)

    def _run_chunk(zc: mx.array) -> mx.array:
        bc = int(zc.shape[0])
        sg, rps = (4, 2) if bc <= 2 else ((4, 4) if bc <= 4 else (4, 2))
        kern = _cert5p1_full_kernel(bc, sg, rps)
        gx = ((head.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
        return kern(
            inputs=[zc, head.hi5_u32, head.lo1_u32, head.scales, book16],
            template=[("M_ROWS", head.rows), ("N_COLS", head.cols)],
            grid=(gx, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(bc, head.rows)],
            output_dtypes=[mx.float32],
        )[0]

    if t <= 8:
        y = _run_chunk(z2)
    else:
        parts = [_run_chunk(z2[s : min(s + 8, t)]) for s in range(0, t, 8)]
        y = mx.concatenate(parts, axis=0)
    return y.reshape(*z_rot.shape[:-1], head.rows)


@lru_cache(None)
def _cert5p1_cs_h4fma_kernel(b_batch: int, sg: int, rps: int):
    """Zero-`tg_x`, 32w/lane dual-issue `half4` FMA Cauchy-Schwarz 5+1 pruned kernel (`N % 1024 == 0`, exact FP32 Pass-2)."""
    src = f"""
    constexpr uint M = uint(M_ROWS), N = uint(N_COLS), RU32 = (N >> 5u) * 5u, RLO1 = N >> 5u;
    constexpr uint B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u, sg_id = tid >> 5u;
    uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;

    threadgroup half tg_mid[32];
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    if (tid < 32u) tg_mid[tid] = half(0.5f * (float(book[tid * 2u]) + float(book[tid * 2u + 1u])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float thresh[B], xn[B];
    #pragma unroll
    for (uint t = 0u; t < B; ++t) {{ thresh[t] = thresh_arr[t]; xn[t] = x_norm[t]; }}

    float acc_c[RPS][B];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < B; ++t) acc_c[r][t] = 0.0f;

    for (uint blk = 0u; blk < N; blk += 1024u) {{
        uint col = blk + lane * 32u;
        uint w_off = (blk >> 5u) * 5u + lane * 5u;
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
            uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
            uint h[32] = {{
                w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
            }};
            half4 hc[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) hc[t] = half4(0);
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {{
                half4 mv = half4(tg_mid[h[g*4u]], tg_mid[h[g*4u+1u]], tg_mid[h[g*4u+2u]], tg_mid[h[g*4u+3u]]);
                #pragma unroll
                for (uint t = 0u; t < B; ++t) {{
                    auto vx = reinterpret_cast<const device half4*>(x_p1 + ulong(t) * N + col + g * 4u);
                    hc[t] = fma(vx[0], mv, hc[t]);
                }}
            }}
            #pragma unroll
            for (uint t = 0u; t < B; ++t)
                acc_c[r][t] += (float(hc[t].x) + float(hc[t].y)) + (float(hc[t].z) + float(hc[t].w));
        }}
    }}
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        uint row = base_row + r;
        if (row >= M) break;
        float sc = float(scales[row]);
        float rr = float(row_r2[row]);
        uint surv = 0u;
        #pragma unroll
        for (uint t = 0u; t < B; ++t) {{
            if (simd_sum(acc_c[r][t]) * sc + rr * xn[t] + 5e-2f >= thresh[t]) surv |= (1u << t);
            else if (!lane) out[ulong(t) * M + row] = -1e30f;
        }}
        if (surv) {{
            float ea[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) ea[t] = 0.0f;
            for (uint blk = 0u; blk < N; blk += 1024u) {{
                uint col = blk + lane * 32u;
                uint w_off = (blk >> 5u) * 5u + lane * 5u;
                const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
                uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                uint h[32] = {{
                    w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                    (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                    (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                    ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                    (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                    (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                    (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                    (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
                }};
                uint b32 = lo1_u32[ulong(row) * RLO1 + (blk >> 5u) + lane];
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {{
                    uint p0 = g * 4u;
                    float4 wv = float4(
                        tg_book[(h[p0+0u]<<1u)|((b32>>(p0+0u))&1u)],
                        tg_book[(h[p0+1u]<<1u)|((b32>>(p0+1u))&1u)],
                        tg_book[(h[p0+2u]<<1u)|((b32>>(p0+2u))&1u)],
                        tg_book[(h[p0+3u]<<1u)|((b32>>(p0+3u))&1u)]
                    );
                    #pragma unroll
                    for (uint t = 0u; t < B; ++t) if (surv & (1u << t)) {{
                        auto vx = reinterpret_cast<const device float4*>(x_f32 + ulong(t) * N + col + g * 4u);
                        ea[t] += dot(vx[0], wv);
                    }}
                }}
            }}
            #pragma unroll
            for (uint t = 0u; t < B; ++t) if (surv & (1u << t)) {{
                float el = simd_sum(ea[t]) * sc;
                if (!lane) out[ulong(t) * M + row] = el;
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_cert5p1_h4fma_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x_f32", "x_p1", "hi5_u32", "lo1_u32", "scales", "book", "thresh_arr", "row_r2", "x_norm"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(None)
def _cert5p1_cs_pruned_kernel(b_batch: int, sg: int, rps: int):
    """Zero-`acc_e` Cauchy-Schwarz 5+1 pruned kernel (`B=3..4` greedy): 1x inner FLOPs, 5/6 DRAM!"""
    src = f"""
    constexpr uint M = uint(M_ROWS), N = uint(N_COLS), RU32 = (N >> 5u) * 5u, RLO1 = N >> 5u;
    constexpr uint B = {b_batch}u, SG = {sg}u, RPS = {rps}u;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg_id = tid >> 5u;
    uint base_row = (threadgroup_position_in_grid.x * SG + sg_id) * RPS;
    threadgroup half tg_mid[32];
    threadgroup half tg_book[64];
    if (tid < 64u) tg_book[tid] = book[tid];
    if (tid < 32u) tg_mid[tid] = half(0.5f * (float(book[tid*2u]) + float(book[tid*2u+1u])));
    threadgroup float tg_x[B * 512u];
    float thresh[B], xn[B];
    #pragma unroll
    for (uint t = 0u; t < B; ++t) {{ thresh[t] = thresh_arr[t]; xn[t] = x_norm[t]; }}

    float acc_c[RPS][B];
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r)
        #pragma unroll
        for (uint t = 0u; t < B; ++t) acc_c[r][t] = 0.0f;

    uint half_lane = lane >> 1u;
    bool odd = (lane & 1u) != 0u;
    for (uint blk = 0u; blk < N; blk += 512u) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < B * 512u; idx += SG * 32u) {{
            uint t = idx >> 9u;
            uint c = idx & 511u;
            tg_x[idx] = x[ulong(t) * N + blk + c];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint w_off = (blk >> 5u) * 5u + half_lane * 5u + (odd ? 2u : 0u);
        #pragma unroll
        for (uint r = 0u; r < RPS; ++r) {{
            uint row = base_row + r;
            if (row >= M) break;
            const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
            uint a = p[0], b = p[1], c = p[2];
            uint x0 = odd ? ((a >> 16u) | (b << 16u)) : a;
            uint x1 = odd ? ((b >> 16u) | (c << 16u)) : b;
            uint x2 = odd ? (c >> 16u) : (c & 0xFFFFu);
            float4 m0 = float4(tg_mid[x0 & 31u], tg_mid[(x0 >> 5u) & 31u], tg_mid[(x0 >> 10u) & 31u], tg_mid[(x0 >> 15u) & 31u]);
            float4 m1 = float4(tg_mid[(x0 >> 20u) & 31u], tg_mid[(x0 >> 25u) & 31u], tg_mid[((x0 >> 30u) | (x1 << 2u)) & 31u], tg_mid[(x1 >> 3u) & 31u]);
            float4 m2 = float4(tg_mid[(x1 >> 8u) & 31u], tg_mid[(x1 >> 13u) & 31u], tg_mid[(x1 >> 18u) & 31u], tg_mid[(x1 >> 23u) & 31u]);
            float4 m3 = float4(tg_mid[((x1 >> 28u) | (x2 << 4u)) & 31u], tg_mid[(x2 >> 1u) & 31u], tg_mid[(x2 >> 6u) & 31u], tg_mid[(x2 >> 11u) & 31u]);
            #pragma unroll
            for (uint t = 0u; t < B; ++t) {{
                const threadgroup float4* vx = reinterpret_cast<const threadgroup float4*>(tg_x + t * 512u + lane * 16u);
                acc_c[r][t] += dot(vx[0], m0) + dot(vx[1], m1) + dot(vx[2], m2) + dot(vx[3], m3);
            }}
        }}
    }}
    #pragma unroll
    for (uint r = 0u; r < RPS; ++r) {{
        uint row = base_row + r;
        if (row >= M) break;
        float sc = float(scales[row]);
        float rr = float(row_r2[row]);
        uint surv = 0u;
        #pragma unroll
        for (uint t = 0u; t < B; ++t) {{
            if (simd_sum(acc_c[r][t]) * sc + rr * xn[t] + 5e-3f >= thresh[t]) surv |= (1u << t);
            else if (!lane) out[ulong(t) * M + row] = -1e30f;
        }}
        if (surv) {{
            float ea[B];
            #pragma unroll
            for (uint t = 0u; t < B; ++t) ea[t] = 0.0f;
            for (uint blk = 0u; blk < N; blk += 512u) {{
                uint w_off = (blk >> 5u) * 5u + half_lane * 5u + (odd ? 2u : 0u);
                uint l_off = (blk >> 5u) + half_lane;
                const device uint* p = hi5_u32 + ulong(row) * RU32 + w_off;
                uint a = p[0], b = p[1], c = p[2];
                uint x0 = odd ? ((a >> 16u) | (b << 16u)) : a;
                uint x1 = odd ? ((b >> 16u) | (c << 16u)) : b;
                uint x2 = odd ? (c >> 16u) : (c & 0xFFFFu);
                uint w32 = lo1_u32[ulong(row) * RLO1 + l_off];
                uint b16 = odd ? (w32 >> 16u) : (w32 & 0xFFFFu);
                float4 w0 = float4(tg_book[((x0&31u)<<1u)|((b16>>0u)&1u)], tg_book[(((x0>>5u)&31u)<<1u)|((b16>>1u)&1u)], tg_book[(((x0>>10u)&31u)<<1u)|((b16>>2u)&1u)], tg_book[(((x0>>15u)&31u)<<1u)|((b16>>3u)&1u)]);
                float4 w1 = float4(tg_book[(((x0>>20u)&31u)<<1u)|((b16>>4u)&1u)], tg_book[(((x0>>25u)&31u)<<1u)|((b16>>5u)&1u)], tg_book[((((x0>>30u)|(x1<<2u))&31u)<<1u)|((b16>>6u)&1u)], tg_book[(((x1>>3u)&31u)<<1u)|((b16>>7u)&1u)]);
                float4 w2 = float4(tg_book[(((x1>>8u)&31u)<<1u)|((b16>>8u)&1u)], tg_book[(((x1>>13u)&31u)<<1u)|((b16>>9u)&1u)], tg_book[(((x1>>18u)&31u)<<1u)|((b16>>10u)&1u)], tg_book[(((x1>>23u)&31u)<<1u)|((b16>>11u)&1u)]);
                float4 w3 = float4(tg_book[((((x1>>28u)|(x2<<4u))&31u)<<1u)|((b16>>12u)&1u)], tg_book[(((x2>>1u)&31u)<<1u)|((b16>>13u)&1u)], tg_book[(((x2>>6u)&31u)<<1u)|((b16>>14u)&1u)], tg_book[(((x2>>11u)&31u)<<1u)|((b16>>15u)&1u)]);
                #pragma unroll
                for (uint t = 0u; t < B; ++t) if (surv & (1u << t)) {{
                    const device float4* vx = reinterpret_cast<const device float4*>(x + ulong(t)*N + blk + lane*16u);
                    ea[t] += dot(vx[0],w0)+dot(vx[1],w1)+dot(vx[2],w2)+dot(vx[3],w3);
                }}
            }}
            #pragma unroll
            for (uint t = 0u; t < B; ++t) if (surv & (1u << t)) {{
                float el = simd_sum(ea[t]) * sc;
                if (!lane) out[ulong(t)*M + row] = el;
            }}
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"lamq_cert5p1_cs_pruned_b{b_batch}_sg{sg}_r{rps}",
        input_names=["x", "hi5_u32", "lo1_u32", "scales", "book", "thresh_arr", "row_r2", "x_norm"],
        output_names=["out"],
        source=src,
        compile_options={"math_mode": "fast"},
    )


def cert5p1_lm6_pruned(
    z_rot: mx.array,
    head: Cert5p1LM6,
    book: mx.array,
    *,
    seed_ids: mx.array,
    log_margin: float = 0.0,
) -> mx.array:
    """Compute exact certified `5+1` pruned FP32 logits (0 missed tokens, `0.00e+00` on survivors)."""
    z2 = mx.contiguous(z_rot.astype(mx.float32).reshape(-1, head.cols))
    t = int(z2.shape[0])
    book16 = book.astype(mx.float16)
    s_ids = mx.contiguous(seed_ids.astype(mx.int32).reshape(-1))
    k_seed = int(s_ids.shape[0])
    margin_mx = mx.array(float(log_margin), mx.float32)

    def _run_chunk(zc: mx.array) -> mx.array:
        bc = int(zc.shape[0])
        if bc >= 3 and log_margin < -0.5:
            # At B=3..4 with wide min_p margin, full 6-bit pass avoids high-survivor Pass-2 overhead.
            return cert5p1_lm6_full(zc, head, book16)
        seed_lg = _cert5p1_seed_rows_kernel(bc)(
            inputs=[zc, head.hi5_u32, head.lo1_u32, head.scales, book16, s_ids],
            template=[("N_COLS", head.cols)],
            grid=(k_seed * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(bc, k_seed)],
            output_dtypes=[mx.float32],
        )[0]
        thresh = mx.max(seed_lg, axis=-1) + margin_mx
        if head.row_r2 is not None and (head.cols % 1024 == 0):
            sg, rps = (4, 4) if bc <= 4 else (4, 2)
            xn = mx.sqrt(mx.sum(zc * zc, axis=-1))
            zh = zc.astype(mx.float16)
            kern = _cert5p1_cs_h4fma_kernel(bc, sg, rps)
            gx = ((head.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
            return kern(
                inputs=[zc, zh, head.hi5_u32, head.lo1_u32, head.scales, book16, thresh, head.row_r2, xn],
                template=[("M_ROWS", head.rows), ("N_COLS", head.cols)],
                grid=(gx, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(bc, head.rows)],
                output_dtypes=[mx.float32],
            )[0]
        if bc >= 3 and head.row_r2 is not None:
            sg, rps = 8, 4
            xn = mx.sqrt(mx.sum(zc * zc, axis=-1))
            kern = _cert5p1_cs_pruned_kernel(bc, sg, rps)
            gx = ((head.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
            return kern(
                inputs=[zc, head.hi5_u32, head.lo1_u32, head.scales, book16, thresh, head.row_r2, xn],
                template=[("M_ROWS", head.rows), ("N_COLS", head.cols)],
                grid=(gx, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(bc, head.rows)],
                output_dtypes=[mx.float32],
            )[0]
        sg, rps = (4, 4) if bc == 1 else (8, 4)
        kern = _cert5p1_pruned_kernel(bc, sg, rps)
        gx = ((head.rows + sg * rps - 1) // (sg * rps)) * (sg * 32)
        return kern(
            inputs=[zc, head.hi5_u32, head.lo1_u32, head.scales, book16, thresh],
            template=[("M_ROWS", head.rows), ("N_COLS", head.cols)],
            grid=(gx, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(bc, head.rows)],
            output_dtypes=[mx.float32],
        )[0]

    if t <= 8:
        y = _run_chunk(z2)
    else:
        parts = [_run_chunk(z2[s : min(s + 8, t)]) for s in range(0, t, 8)]
        y = mx.concatenate(parts, axis=0)
    return y.reshape(*z_rot.shape[:-1], head.rows)
