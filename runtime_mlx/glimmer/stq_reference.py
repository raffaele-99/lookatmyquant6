"""Exact MIT Sushi `STQ PAIR1` MLX reference implementation for Muse Glimmer 1.5.

Format and PAIR1 constants: Sushi STQ, (c) 2026 Theinruj Toranavikrai (MIT).
Matches `netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-*` (`glimmer_trellis.py`)
and `runtime_mlx/common/native_metal/lamq_stq_kernels.metal` numerically across all
supported rates (`n = 24..64` even; standard `n = 32, 40, 48, 56, 64` for
`2.0, 2.5, 3.0, 3.5, 4.0` bpw).

Linear map:
    y = H_128(H_128(pad(x, K_pad) * suh) @ C) * svh, sliced to [..., :out_features]
where:
    - `trellis`: `uint32 [OP, IT, 2, N // 2]` (`OP = M_pad // 32`, `IT = K_pad // 16`)
    - `suh`: `float16` (or `float32`) `[K_pad]` (`K_pad = IT * 16`, multiple of 128)
    - `svh`: `float16` (or `float32`) `[M_pad]` (`M_pad = OP * 32`, multiple of 128)
    - `C`: decoded `[K_pad, M_pad]` code matrix with `4096.0` PAIR1 scale.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.native_metal.loader import NATIVE_METAL_DIR

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)

_A = (0x8F9A8E6E, 0x8E258FFE)
_B = (0x8E6E8F9A, 0x8E258FFE)
_C = (0x8ED78C13, 0x8ECE8C03)
_D = (0x8F408FA0, 0x8F118FC9)

# Exact MIT Sushi PAIR1 constants per rate N = 16 * bpw: (MULT, ROT, M0, M1).
STQ_PAIR1_ROWS: dict[int, tuple[int, int, int, int]] = {
    24: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    26: (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),
    28: (0x7AA2BE15, 3, *_C),
    30: (0x7B229E11, 3, *_C),
    32: (0x3B22BE15, 3, *_C),
    34: (0x46C63E17, 19, *_A),
    36: (0x46C63E17, 19, *_A),
    38: (0x46C63E17, 19, *_B),
    40: (0x46C63E17, 19, *_A),
    **{n: (0xF75D60FF, 19, *_B) for n in range(42, 56, 2)},
    56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
    58: (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),
    60: (0xE2C7FC0D, 19, *_D),
    62: (0xE2C7FC0D, 19, *_D),
    64: (0xE2C7FC0D, 19, *_D),
}

STQ_STANDARD_N: tuple[int, ...] = (32, 40, 48, 56, 64)


def stq_bpw_from_n(n: int) -> float:
    """Convert trellis word-rate `n` (`N = 2 * trellis.shape[-1]`) to bits per weight."""
    nv = int(n)
    if nv != n or nv not in STQ_PAIR1_ROWS:
        raise ValueError(f"Unsupported STQ PAIR1 rate n={n}; expected even int in 24..64")
    return float(nv) / 16.0


def stq_n_from_bpw(bpw: float) -> int:
    """Convert bits per weight (for example `2.5`, `3.0`, `3.5`, `4.0`) to trellis rate `n`."""
    if not math.isfinite(bpw):
        raise ValueError(f"Invalid STQ PAIR1 bit rate: {bpw}")
    nv = int(round(float(bpw) * 16.0))
    if abs(nv / 16.0 - float(bpw)) > 1e-6 or nv not in STQ_PAIR1_ROWS:
        raise ValueError(f"Unsupported STQ PAIR1 bit rate bpw={bpw}; expected multiple of 0.125 in [1.5, 4.0]")
    return nv


def pad_to_128(dim: int) -> int:
    """Round `dim` up to the nearest multiple of 128."""
    if dim < 0 or int(dim) != dim:
        raise ValueError(f"Invalid STQ dimension {dim}")
    return ((int(dim) + 127) // 128) * 128


def fwht128_mlx(x: mx.array) -> mx.array:
    """Exact orthonormal 128-point Fast Walsh-Hadamard transform along the last axis (`K % 128 == 0`)."""
    k = int(x.shape[-1]) if x.ndim else 0
    if not k or k % 128 != 0:
        raise ValueError(f"fwht128_mlx requires last dimension divisible by 128, got {k}")
    if not x.size:
        return x
    orig_dt = x.dtype
    lead = x.shape[:-1]
    n_blocks = k // 128
    y = x.astype(mx.float32).reshape(*lead, n_blocks, 128)
    if hasattr(mx, "hadamard_transform"):
        y = mx.hadamard_transform(y, scale=_INV_SQRT_128).reshape(*x.shape)
    else:
        h = 1
        while h < 128:
            y = y.reshape(*lead, n_blocks, 128 // (2 * h), 2, h)
            a = y[..., 0, :]
            b = y[..., 1, :]
            y = mx.concatenate([a + b, a - b], axis=-1)
            h *= 2
        y = y.reshape(*x.shape) * _INV_SQRT_128
    return y if orig_dt == mx.float32 else y.astype(orig_dt)


def _fwht128_np(x: np.ndarray) -> np.ndarray:
    """Pure NumPy orthonormal block-128 FWHT along the last axis (`K % 128 == 0`)."""
    k = int(x.shape[-1])
    if k % 128 != 0:
        raise ValueError(f"_fwht128_np requires last dimension divisible by 128, got {k}")
    lead = x.shape[:-1]
    y = np.asarray(x, dtype=np.float32).reshape(*lead, k // 128, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(*lead, k // 128, 128 // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        h *= 2
    return (y.reshape(*x.shape) * np.float32(_INV_SQRT_128)).astype(np.float32, copy=False)


def derive_stq_dims(
    trellis: mx.array,
    suh: mx.array | None = None,
    svh: mx.array | None = None,
    *,
    in_features: int | None = None,
    out_features: int | None = None,
    n: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Derive exact `(in_features, out_features, OP, IT, N)` from Sushi `.trellis/.suh/.svh`.

    Never conflates `OP = M_pad // 32` (`trellis.shape[0]`) with `out_features`!
    """
    if trellis.ndim != 4 or trellis.dtype not in (mx.uint32, mx.int32):
        raise ValueError(
            f"STQ PAIR1 trellis must be 4D uint32 [OP, IT, 2, N//2], got shape {tuple(trellis.shape)}"
        )
    op, it, p2, nw = (int(d) for d in trellis.shape)
    if p2 != 2 or min(op, it, nw) <= 0:
        raise ValueError(
            f"STQ PAIR1 trellis must have shape [OP, IT, 2, N//2], got {tuple(trellis.shape)}"
        )
    inferred_n = 2 * nw
    if n is not None and n != inferred_n:
        raise ValueError(f"STQ trellis rate mismatch: config n={n} != 2 * trellis.shape[3]={inferred_n}")
    if inferred_n not in STQ_PAIR1_ROWS:
        raise ValueError(f"Unsupported STQ PAIR1 rate n={inferred_n} (from shape {tuple(trellis.shape)})")

    k_pad = it * 16
    m_pad = op * 32
    if k_pad % 128 != 0 or m_pad % 128 != 0:
        raise ValueError(
            f"STQ padded dims must be multiples of 128 (IT%8==0, OP%4==0); got IT={it} (K_pad={k_pad}), "
            f"OP={op} (M_pad={m_pad})"
        )

    for name, scale, length in (("suh", suh, k_pad), ("svh", svh, m_pad)):
        if scale is not None and (scale.shape != (length,) or scale.dtype not in (mx.float16, mx.float32)):
            raise ValueError(f"Expected {name} to be a float16 or float32 vector of length {length}")

    din = k_pad if in_features is None else int(in_features)
    dout = m_pad if out_features is None else int(out_features)
    if din <= 0 or din > k_pad:
        raise ValueError(f"Invalid in_features={din} for K_pad={k_pad}")
    if dout <= 0 or dout > m_pad:
        raise ValueError(f"Invalid out_features={dout} for M_pad={m_pad}")
    return din, dout, op, it, inferred_n


@lru_cache(maxsize=32)
def _pair1_lut_f16(n: int) -> np.ndarray:
    """Precompute the exact 65536-entry `(v0, v1)` float16 PAIR1 codebook (scaled by `4096.0`) for rate `n`."""
    mult, rot, m0, m1 = STQ_PAIR1_ROWS[int(n)]
    w16 = np.arange(65536, dtype=np.uint32)
    with np.errstate(over="ignore"):
        prod = w16 * np.uint32(mult)
        rprod = (prod << np.uint32(rot)) | (prod >> np.uint32(32 - rot))
    a = (prod & np.uint32(m0)).view(np.float16).reshape(65536, 2)
    b = (rprod & np.uint32(m1)).view(np.float16).reshape(65536, 2)
    scale = np.float16(4096.0)
    v0 = (a[:, 0] + a[:, 1]) * scale
    v1 = (b[:, 0] + b[:, 1]) * scale
    return np.ascontiguousarray(np.stack([v0, v1], axis=-1), dtype=np.float16)


@lru_cache(maxsize=32)
def _pair1_tile_schedule(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(last_idx, prev_idx, shift, row0_idx, col_idx)` arrays of length 128 for rate `n`."""
    nw = int(n) // 2
    last_a = np.empty(128, dtype=np.int32)
    prev_a = np.empty(128, dtype=np.int32)
    sh_a = np.empty(128, dtype=np.uint64)
    row0_a = np.empty(128, dtype=np.int32)
    col_a = np.empty(128, dtype=np.int32)
    for lane in range(32):
        r = (lane & 3) * 2
        c = lane >> 2
        for j in range(4):
            idx = 4 * lane + j
            end = ((8 * lane + 2 * j + 2) * int(n)) >> 4
            last = (end - 1) >> 5
            prev = last - 1 if last > 0 else nw - 1
            sh = 32 * (last + 1) - end
            last_a[idx] = last
            prev_a[idx] = prev
            sh_a[idx] = sh
            row0_a[idx] = r + (j & 1) * 8
            col_a[idx] = c + (j >> 1) * 8
    return last_a, prev_a, sh_a, row0_a, col_a


@lru_cache(maxsize=1)
def _stq_metal_header() -> str:
    """Use the same lane decoder and matrix kernels as the native engine."""
    source = (NATIVE_METAL_DIR / "lamq_stq_kernels.metal").read_text(encoding="utf-8")
    for n, (mult, rot, m0, m1) in STQ_PAIR1_ROWS.items():
        if n not in STQ_STANDARD_N:
            source += f"""
template <> struct LamqStqPair1<{n}u> {{
    static constant constexpr uint MULT = {mult}u, ROT = {rot}u, M0 = {m0}u, M1 = {m1}u;
}};
"""
    return source


@lru_cache(maxsize=1)
def _stq_decode_dense_metal_kernel():
    return mx.fast.metal_kernel(
        name="lamq_stq_ref_dense",
        input_names=["trellis"],
        output_names=["out"],
        header=_stq_metal_header(),
        source="""
            LamqStqCfg cfg = {};
            cfg.OP = trellis_shape[0];
            cfg.IT = trellis_shape[1];
            impl_lamq_stq_decode_dense<N>(trellis, out, cfg, threadgroup_position_in_grid.xy,
                                          thread_index_in_simdgroup);
        """,
    )


@lru_cache(maxsize=1)
def _stq_gemv_kernel():
    """Fused BF16 decode with FP32 accumulation and output rotation."""
    return mx.fast.metal_kernel(
        name="lamq_stq_ref_gemv",
        input_names=["rot", "trellis", "svh"],
        output_names=["out"],
        header=_stq_metal_header(),
        source="""
            LamqStqCfg cfg = {};
            cfg.T = rot_shape[0];
            cfg.dout = DOUT;
            cfg.OP = trellis_shape[0];
            cfg.IT = trellis_shape[1];
            threadgroup float buf[4 * 128];
            impl_lamq_stq_gemv<N, 4, bfloat>(rot, trellis, svh, out, cfg, threadgroup_position_in_grid.xy,
                                             simdgroup_index_in_threadgroup, thread_index_in_simdgroup, buf);
        """,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(maxsize=1)
def _stq_gemv_f32_kernel():
    """Keep FP32 inputs and scales at full precision without materialising the dense matrix."""
    return mx.fast.metal_kernel(
        name="lamq_stq_ref_gemv_f32",
        input_names=["rot", "trellis"],
        output_names=["out"],
        header=_stq_metal_header(),
        source="""
            const uint lane = thread_index_in_simdgroup;
            const uint op = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
            const uint it = trellis_shape[1];
            const device float* x = rot + ulong(row) * it * 16 + (lane & 3u) * 2u;
            const device uint* w = trellis + ulong(op) * it * N;
            float4 acc = 0;
            for (uint i = 0; i < it; ++i, x += 16, w += N) {
                const float2 a(x[0], x[1]), b(x[8], x[9]);
                half2 v[4];
                #pragma unroll
                for (uint p = 0; p < 2; ++p) {
                    lamq_stq_lane<N>(w + p * (N / 2), lane, v);
                    acc[2*p] += dot(a, float2(v[0])) + dot(b, float2(v[1]));
                    acc[2*p+1] += dot(a, float2(v[2])) + dot(b, float2(v[3]));
                }
            }
            acc = quad_sum(acc) * 4096.0f;
            if ((lane & 3u) == 0) {
                device float* dst = out + (ulong(row) * trellis_shape[0] + op) * 32 + lane / 4;
                dst[0] = acc.x; dst[8] = acc.y; dst[16] = acc.z; dst[24] = acc.w;
            }
        """,
    )


@lru_cache(maxsize=1)
def _stq_pack_nax_kernel():
    """Rotate and pad directly into the native 16-row cooperative input layout."""
    return mx.fast.metal_kernel(
        name="lamq_stq_ref_pack_nax",
        input_names=["x", "suh"],
        output_names=["out"],
        header=_stq_metal_header(),
        source="""
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint col = threadgroup_position_in_grid.x * 128 + 4 * lane;
            float4 v = 0;
            if (row < uint(x_shape[0])) {
                for (uint j = 0; j < 4; ++j) {
                    if (col + j < uint(x_shape[1])) {
                        v[j] = float(x[ulong(row) * x_shape[1] + col + j]) * float(suh[col + j]);
                    }
                }
                lamq_fwht128(v, lane);
            }
            const ulong tile = ulong(row / 16) * (suh_shape[0] / 16) + col / 16;
            // Register bits, high to low: r2 c2 r1 r0 c1 r3 c3 c0.
            const uint base = ((row & 4) << 5) | ((col & 4) << 4) | ((row & 3) << 4)
                            | ((row & 8) >> 1) | ((col & 8) >> 2);
            device half* dst = out + tile * 256 + base;
            dst[0] = half(v.x); dst[1] = half(v.y); dst[8] = half(v.z); dst[9] = half(v.w);
        """,
        compile_options={"math_mode": "fast"},
    )


@lru_cache(maxsize=1)
def _stq_nax_kernel():
    return mx.fast.metal_kernel(
        name="lamq_stq_ref_nax",
        input_names=["packed", "trellis"],
        output_names=["out"],
        header=_stq_metal_header(),
        source="""
            LamqStqCfg cfg = {};
            cfg.OP = trellis_shape[0];
            cfg.IT = trellis_shape[1];
            threadgroup metal::vec<float, 8> buf[3 * 64];
            impl_lamq_stq_nax_f32<N, TM, 4>(packed, trellis, out, cfg, threadgroup_position_in_grid.xy,
                                             simdgroup_index_in_threadgroup, thread_index_in_simdgroup, buf);
        """,
        compile_options={"math_mode": "fast"},
    )


def _stq_nax(x: mx.array, trellis: mx.array, suh: mx.array, n: int) -> mx.array:
    rows = x.shape[0]
    op, it = trellis.shape[:2]
    tm = 1 if rows <= 16 else 2
    blocks = (rows + 16 * tm - 1) // (16 * tm)
    padded = blocks * 16 * tm
    packed = _stq_pack_nax_kernel()(
        inputs=[x, suh],
        grid=(32 * (it // 8), padded, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(padded // 16, it, 256)],
        output_dtypes=[mx.float16],
    )[0]
    return _stq_nax_kernel()(
        inputs=[packed, trellis],
        template=[("N", n), ("TM", tm)],
        grid=(128 * op, blocks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(padded, op * 32)],
        output_dtypes=[mx.float32],
    )[0][:rows]


def stq_decode_code_matrix_cpu(trellis: mx.array | np.ndarray, *, n: int | None = None) -> np.ndarray:
    """Bit-exact pure NumPy decoder: `trellis [OP, IT, 2, N//2]` uint32 -> `C [IT*16, OP*32]` float16."""
    t_arr = trellis if isinstance(trellis, np.ndarray) else np.asarray(trellis)
    if t_arr.dtype not in (np.uint32, np.int32) or t_arr.ndim != 4 or t_arr.shape[2] != 2 or not t_arr.size:
        raise ValueError(f"Expected uint32 trellis [OP, IT, 2, N//2], got {t_arr.dtype} {t_arr.shape}")
    t_arr = np.ascontiguousarray(t_arr.view(np.uint32))
    op, it, _, nw = t_arr.shape
    nv = 2 * nw
    if (n is not None and nv != n) or nv not in STQ_PAIR1_ROWS:
        raise ValueError(f"Unsupported or mismatched STQ rate n={n} for shape {t_arr.shape}")

    lut = _pair1_lut_f16(nv)
    last_a, prev_a, sh_a, row0_a, col_a = _pair1_tile_schedule(nv)

    # Bound temporary window arrays even for a full Glimmer MLP.
    out = np.empty((it, 16, op, 2, 16), dtype=np.float16)
    block = max(1, 2048 // it)
    for start in range(0, op, block):
        tiles = t_arr[start : start + block].reshape(-1, nw)
        window = tiles[:, prev_a].astype(np.uint64) << np.uint64(32)
        window |= tiles[:, last_a]
        window >>= sh_a
        pairs = lut[window.astype(np.uint16)]
        tile_mat = np.empty((len(tiles), 16, 16), dtype=np.float16)
        tile_mat[:, row0_a, col_a] = pairs[:, :, 0]
        tile_mat[:, row0_a + 1, col_a] = pairs[:, :, 1]
        out[:, :, start : start + block] = tile_mat.reshape(-1, it, 2, 16, 16).transpose(1, 3, 0, 2, 4)
    return out.reshape(it * 16, op * 32)


def stq_decode_code_matrix(
    trellis: mx.array,
    *,
    n: int | None = None,
    use_metal: bool = True,
) -> mx.array:
    """Decode `trellis [OP, IT, 2, N//2]` uint32 into coded matrix `C [IT*16, OP*32]` float16."""
    _, _, op, it, nv = derive_stq_dims(trellis, n=n)
    t_u32 = trellis if trellis.dtype == mx.uint32 else trellis.view(mx.uint32)
    if use_metal and mx.default_device() == mx.gpu:
        return _stq_decode_dense_metal_kernel()(
            inputs=[t_u32],
            template=[("N", nv)],
            grid=(32 * op, it, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(it * 16, op * 32)],
            output_dtypes=[mx.float16],
        )[0]
    mx.eval(t_u32)
    return mx.array(stq_decode_code_matrix_cpu(t_u32, n=nv))


def stq_pair1_dequant(
    trellis: mx.array,
    suh: mx.array,
    svh: mx.array,
    *,
    in_features: int | None = None,
    out_features: int | None = None,
    n: int | None = None,
    dtype: mx.Dtype = mx.float32,
    use_metal: bool = True,
) -> mx.array:
    """Materialise dense `[out_features, in_features]` weight `W` such that `y = x @ W.T`.

    Matches `glimmer_trellis.py:weight(l)` exactly:
        `W = ((H_128(H_128(C.T).T * suh[:, None]) * svh).T)[:out_features, :in_features]`.
    """
    din, dout, _, _, nv = derive_stq_dims(
        trellis, suh, svh, in_features=in_features, out_features=out_features, n=n
    )
    c_f32 = stq_decode_code_matrix(trellis, n=nv, use_metal=use_metal).astype(mx.float32)
    su_f32 = suh.astype(mx.float32)
    sv_f32 = svh.astype(mx.float32)
    # H_128 along input axis (rows of C), scale rows by suh, H_128 along output axis (cols of C), scale cols by svh.
    h_in = fwht128_mlx(c_f32.T).T * su_f32[:, None]
    w_pad_t = fwht128_mlx(h_in) * sv_f32[None, :]
    w = w_pad_t.T[:dout, :din]
    return w if dtype == mx.float32 else w.astype(dtype)


def stq_pair1_matmul(
    x: mx.array,
    trellis: mx.array,
    suh: mx.array,
    svh: mx.array,
    *,
    in_features: int | None = None,
    out_features: int | None = None,
    n: int | None = None,
    use_metal: bool = True,
) -> mx.array:
    """Exact MIT Sushi `STQ PAIR1` linear forward: `y = H_128(H_128(x * suh) @ C) * svh`."""
    if not x.ndim or x.dtype not in (mx.float16, mx.float32, mx.bfloat16):
        raise ValueError("STQ input must have a floating-point feature axis")
    din, dout, op, it, nv = derive_stq_dims(
        trellis, suh, svh, in_features=x.shape[-1] if in_features is None else in_features,
        out_features=out_features, n=n,
    )
    if x.shape[-1] != din:
        raise ValueError(f"STQ input last dim {x.shape[-1]} != in_features={din}")
    shape = (*x.shape[:-1], dout)
    if not x.size:
        return mx.zeros(shape, dtype=x.dtype)
    x2 = x.reshape(-1, din)
    rows = x2.shape[0]
    k_pad = it * 16
    gpu = use_metal and mx.default_device() == mx.gpu
    trellis = trellis if trellis.dtype == mx.uint32 else trellis.view(mx.uint32)
    if gpu:
        # LamqStqCfg supports up to 512 rows. The pack kernel indexes rows by din, not strides.
        if rows > 512:
            parts = [
                stq_pair1_matmul(x2[start : start + 512], trellis, suh, svh, out_features=dout)
                for start in range(0, rows, 512)
            ]
            return mx.concatenate(parts, axis=0).reshape(shape)
        x2 = mx.contiguous(x2)

    # Metal 4 NAX takes half activations. Never round FP32 callers through half.
    if gpu and rows > 1 and x.dtype != mx.float32 and getattr(mx.metal, "is_nax_available", lambda: False)():
        y_rot = _stq_nax(x2, trellis, suh, nv)
    else:
        x_pad = mx.pad(x2, ((0, 0), (0, k_pad - din))) if din != k_pad else x2
        rot = fwht128_mlx(x_pad.astype(mx.float32) * suh.astype(mx.float32))
        if not gpu:
            # GPU matmul may narrow both FP32 operands on NAX hardware.
            codes = stq_decode_code_matrix_cpu(trellis, n=nv)
            y_rot = mx.matmul(rot, mx.array(codes, dtype=mx.float32), stream=mx.cpu)
        elif x.dtype == mx.bfloat16 and svh.dtype == mx.float16:
            y = _stq_gemv_kernel()(
                inputs=[rot, trellis, svh],
                template=[("N", nv), ("DOUT", dout)],
                grid=(512 * (op // 4), rows, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(rows, dout)],
                output_dtypes=[mx.bfloat16],
            )[0]
            return y.reshape(shape)
        else:
            y_rot = _stq_gemv_f32_kernel()(
                inputs=[rot, trellis],
                template=[("N", nv)],
                grid=(32 * op, rows, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, op * 32)],
                output_dtypes=[mx.float32],
            )[0]
    y = fwht128_mlx(y_rot) * svh.astype(mx.float32)
    return y[:, :dout].astype(x.dtype).reshape(shape)


def _encode_tiles(pairs: np.ndarray, lut: np.ndarray, n: int) -> np.ndarray:
    """Search a small trellis beam. Close each tile by optimising both sides of the cyclic seam."""
    count = len(pairs)
    row = np.arange(count)
    beam = 4
    ends = np.arange(1, 129) * n // 8
    steps = np.diff(ends, prepend=0)
    candidates = {s: np.arange(1 << s, dtype=np.uint32) for s in set(steps)}

    def distance(p: int, windows: np.ndarray) -> np.ndarray:
        a = lut[windows, 0] - pairs[:, p, 0, None]
        b = lut[windows, 1] - pairs[:, p, 1, None]
        return a * a + b * b

    # The first window includes unknown bits from the last word. Do not assume zero.
    first = distance(0, np.arange(65536))
    state = np.argpartition(first, beam - 1, axis=1)[:, :beam].astype(np.uint32)
    cost = first[row[:, None], state]
    del first
    parents = np.empty((128, count, beam), dtype=np.uint8)
    states = np.empty((128, count, beam), dtype=np.uint16)
    states[0] = state
    for p in range(1, 128):
        step = int(steps[p])
        base = (state << step) & 0xFFFF
        windows = (base[..., None] | candidates[step]).reshape(count, -1)
        errors = distance(p, windows)
        errors.reshape(count, beam, -1)[:] += cost[..., None]
        best = np.argpartition(errors, beam - 1, axis=1)[:, :beam]
        state = windows[row[:, None], best]
        cost = errors[row[:, None], best]
        states[p] = state
        parents[p] = best >> step

    path = cost.argmin(axis=1)
    stream = np.empty((count, 16 * n), dtype=np.uint8)
    for p in range(127, -1, -1):
        end, step = int(ends[p]), int(steps[p])
        shifts = np.arange(step - 1, -1, -1, dtype=np.uint16)
        stream[:, end - step : end] = (states[p, row, path, None] >> shifts) & 1
        if p:
            path = parents[p, row, path]
    words = np.packbits(stream, axis=1).view(">u4").astype(np.uint32)

    # Try each possible tail. Only the last few pairs and windows ending before bit 16 change.
    tail_bits = 16 - int(ends[0])
    tail = words[:, -1:] & np.uint32(0xFFFFFFFF << tail_bits & 0xFFFFFFFF)
    tails = tail | np.arange(1 << tail_bits, dtype=np.uint32)
    errors = np.zeros(tails.shape, dtype=np.float32)
    for p in np.flatnonzero((ends < 16) | (ends > 16 * n - tail_bits)):
        end = int(ends[p])
        if end < 16:
            windows = (tails << end) | (words[:, :1] >> (32 - end))
        else:
            windows = tails >> (16 * n - end)
        errors += distance(p, windows & 0xFFFF)
    words[:, -1] = tails[row, errors.argmin(axis=1)]
    return words


def encode_stq_pair1(
    weight: mx.array,
    *,
    n: int | None = None,
    bits: float | None = None,
    suh: mx.array | None = None,
    svh: mx.array | None = None,
    seed: int = 0,
    scale_dtype: mx.Dtype = mx.float16,
) -> dict[str, mx.array]:
    """Reference greedy trellis encoder producing genuine Sushi `STQ PAIR1` `.trellis/.suh/.svh` tensors.

    Produces valid `uint32 [OP, IT, 2, N//2]` trellis codes plus `suh [K_pad]` and `svh [M_pad]`
    that decode identically across `stq_reference.py`, `glimmer_trellis.py`, and `lamq_stq_kernels.metal`.
    """
    if n is not None and bits is not None:
        if stq_n_from_bpw(bits) != int(n):
            raise ValueError(f"Conflicting n={n} and bits={bits}")
    if n is not None:
        nv = int(n)
        if nv not in STQ_PAIR1_ROWS:
            raise ValueError(f"Unsupported STQ PAIR1 rate n={nv}")
    elif bits is not None:
        nv = stq_n_from_bpw(bits)
    else:
        nv = 48

    if weight.ndim != 2:
        raise ValueError(f"encode_stq_pair1 expects 2D weight [out_features, in_features], got {tuple(weight.shape)}")
    dout, din = int(weight.shape[0]), int(weight.shape[1])
    m_pad = pad_to_128(dout)
    k_pad = pad_to_128(din)
    op = m_pad // 32
    it = k_pad // 16
    nw = nv // 2

    mx.eval(weight)
    w_np = np.asarray(weight.astype(mx.float32), dtype=np.float32)
    w_pad = np.zeros((m_pad, k_pad), dtype=np.float32)
    w_pad[:dout, :din] = w_np

    if suh is None:
        if seed != 0:
            rng = np.random.default_rng(int(seed))
            su_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k_pad,))
        else:
            su_np = np.ones((k_pad,), dtype=np.float32)
    else:
        mx.eval(suh)
        su_np = np.asarray(suh.astype(mx.float32), dtype=np.float32).reshape(-1)
        if su_np.shape[0] != k_pad:
            raise ValueError(f"suh length {su_np.shape[0]} != K_pad={k_pad}")
    su_safe = np.where(np.abs(su_np) > 1e-6, su_np, 1.0).astype(np.float32)

    if svh is None:
        # Match per-output-row RMS to PAIR1 codebook natural std (~1.14).
        row_rms = np.sqrt(np.mean(w_pad * w_pad, axis=-1))
        lut_std = float(np.std(_pair1_lut_f16(nv).astype(np.float32)))
        sv_np = np.where(row_rms > 1e-7, row_rms / max(lut_std, 1e-3), 1.0).astype(np.float32)
        if dout < m_pad:
            sv_np[dout:] = 1.0
    else:
        mx.eval(svh)
        sv_np = np.asarray(svh.astype(mx.float32), dtype=np.float32).reshape(-1)
        if sv_np.shape[0] != m_pad:
            raise ValueError(f"svh length {sv_np.shape[0]} != M_pad={m_pad}")
    sv_safe = np.where(np.abs(sv_np) > 1e-6, sv_np, 1.0).astype(np.float32)

    # Round su/sv through target scale_dtype so encoding matches exact quantized scale values.
    if scale_dtype == mx.float16:
        su_q = su_safe.astype(np.float16).astype(np.float32)
        sv_q = sv_safe.astype(np.float16).astype(np.float32)
    else:
        su_q = su_safe
        sv_q = sv_safe

    # Target rotated code matrix C [K_pad, M_pad]: W_pad = diag(sv) @ H @ C.T @ H @ diag(su)
    # => C = H @ (W_pad.T / (su[:, None] * sv[None, :])) @ H
    w_norm_t = (w_pad.T / (su_q[:, None] * sv_q[None, :])).astype(np.float32)
    c_target = _fwht128_np(_fwht128_np(w_norm_t.T).T)  # [K_pad, M_pad]

    # Reorder C_target into tiles [n_tiles, 16, 16] matching (OP, IT, 2, 16_r, 16_c).
    tiles_t = c_target.reshape(it, 16, op, 2, 16).transpose(2, 0, 3, 1, 4).reshape(-1, 16, 16)
    n_tiles = tiles_t.shape[0]

    lut_f32 = _pair1_lut_f16(nv).astype(np.float32)  # [65536, 2]
    _, _, _, row0_a, col_a = _pair1_tile_schedule(nv)

    # Extract target pairs in pair order p_idx = 0..127 -> [n_tiles, 128, 2].
    t_pairs = np.stack(
        [tiles_t[:, row0_a, col_a], tiles_t[:, row0_a + 1, col_a]],
        axis=-1,
    )

    # Bound beam and tail-search scratch space independently of the matrix dimensions.
    words = np.empty((n_tiles, nw), dtype=np.uint32)
    for i in range(0, n_tiles, 64):
        words[i : i + 64] = _encode_tiles(t_pairs[i : i + 64], lut_f32, nv)
    trellis_np = words.reshape(op, it, 2, nw)

    su_out = mx.array(su_q).astype(scale_dtype)
    sv_out = mx.array(sv_q).astype(scale_dtype)
    trellis_out = mx.array(trellis_np, dtype=mx.uint32)
    mx.eval(trellis_out, su_out, sv_out)
    return {
        "trellis": trellis_out,
        "suh": su_out,
        "svh": sv_out,
    }


def can_fuse_stq(
    subs: Sequence[dict[str, mx.array]],
    *,
    out_features_list: Sequence[int] | None = None,
) -> bool:
    """Return True only when STQ sub-matrices can be fused along axis 0 with zero accuracy loss.

    Requires:
    - All entries contain `.trellis`, `.suh`, `.svh` with identical `N`, `IT`, and `suh` dtype/values.
    - Every sub-matrix has zero output padding (`out_features == OP * 32`, i.e. multiple of 128)
      so `H_128` output block boundaries stay intact across concatenation!
    """
    if not subs or (out_features_list is not None and len(out_features_list) != len(subs)):
        return False
    for idx, sub in enumerate(subs):
        if not {"trellis", "suh", "svh"}.issubset(sub):
            return False
        try:
            _, _, op, it, n = derive_stq_dims(sub["trellis"], sub["suh"], sub["svh"])
        except ValueError:
            return False
        if out_features_list is not None and out_features_list[idx] != op * 32:
            return False
        su = sub["suh"]
        if idx == 0:
            ref_it, ref_n, ref_su = it, n, su
            continue
        if it != ref_it or n != ref_n or su.dtype != ref_su.dtype:
            return False
        # Compare original bits before any requested output scale conversion.
        word = mx.uint16 if su.dtype == mx.float16 else mx.uint32
        if not mx.array_equal(su.view(word), ref_su.view(word)).item():
            return False
    return True


def fuse_stq_group(
    subs: Sequence[dict[str, mx.array]],
    *,
    out_features_list: Sequence[int] | None = None,
    scale_dtype: mx.Dtype | None = None,
) -> dict[str, mx.array] | None:
    """Fuse compatible STQ PAIR1 sub-matrices along axis 0 (`OP`), or return `None` if incompatible."""
    if not can_fuse_stq(subs, out_features_list=out_features_list):
        return None
    if scale_dtype not in (None, mx.float16, mx.float32):
        raise ValueError("STQ scales require float16 or float32")
    trellis = mx.concatenate([s["trellis"].view(mx.uint32) for s in subs], axis=0)
    suh = subs[0]["suh"]
    svh_list = [s["svh"] for s in subs]
    if scale_dtype is not None:
        suh = suh.astype(scale_dtype)
        svh_list = [v.astype(scale_dtype) for v in svh_list]
    elif len({v.dtype for v in svh_list}) > 1:
        svh_list = [v.astype(mx.float32) for v in svh_list]
    svh = mx.concatenate(svh_list, axis=0)
    return {"trellis": trellis, "suh": suh, "svh": svh}


class STQLinear(nn.Module):
    """Exact MIT Sushi `STQ PAIR1` linear projection callable by `GlimmerModel` and verified against Metal 4."""

    mode: str = "stq"

    def __init__(
        self,
        trellis: mx.array,
        suh: mx.array,
        svh: mx.array,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
        n: int | None = None,
        cast_scales_f16: bool = False,
    ) -> None:
        super().__init__()
        din, dout, op, it, nv = derive_stq_dims(
            trellis, suh, svh, in_features=in_features, out_features=out_features, n=n
        )
        self.mode = "stq"
        self.trellis = trellis if trellis.dtype == mx.uint32 else trellis.view(mx.uint32)
        self.suh = suh.astype(mx.float16) if (cast_scales_f16 and suh.dtype != mx.float16) else suh
        self.svh = svh.astype(mx.float16) if (cast_scales_f16 and svh.dtype != mx.float16) else svh
        self.in_features = din
        self.out_features = dout
        self.op = op
        self.it = it
        self.n = nv
        self.bpw = float(nv) / 16.0
        self.bits = self.bpw
        self.tile_size = 128
        self._suh_f16_cache: mx.array | None = None
        self._svh_f16_cache: mx.array | None = None

    @property
    def suh_f16(self) -> mx.array:
        """Zero-copy `float16` view of `suh` (casts once lazily when loaded from F32 HF shards)."""
        if self.suh.dtype == mx.float16:
            return self.suh
        if self._suh_f16_cache is None:
            self._suh_f16_cache = self.suh.astype(mx.float16)
            mx.eval(self._suh_f16_cache)
        return self._suh_f16_cache

    @property
    def svh_f16(self) -> mx.array:
        """Zero-copy `float16` view of `svh` (casts once lazily when loaded from F32 HF shards)."""
        if self.svh.dtype == mx.float16:
            return self.svh
        if self._svh_f16_cache is None:
            self._svh_f16_cache = self.svh.astype(mx.float16)
            mx.eval(self._svh_f16_cache)
        return self._svh_f16_cache

    def decode_code_matrix(self, *, use_metal: bool = True) -> mx.array:
        """Decode the `[IT*16, OP*32]` float16 PAIR1 code matrix `C`."""
        return stq_decode_code_matrix(self.trellis, n=self.n, use_metal=use_metal)

    def dequantize_weight(self, dtype: mx.Dtype = mx.float32, *, use_metal: bool = True) -> mx.array:
        """Materialise dense `[out_features, in_features]` weight matrix."""
        return stq_pair1_dequant(
            self.trellis,
            self.suh,
            self.svh,
            in_features=self.in_features,
            out_features=self.out_features,
            n=self.n,
            dtype=dtype,
            use_metal=use_metal,
        )

    def dequantize_bf16(self) -> mx.array:
        """Materialise dense `[out_features, in_features]` BF16 weight matrix (`GlimmerLinear` parity)."""
        return self.dequantize_weight(dtype=mx.bfloat16)

    def __call__(self, x: mx.array, *, prune_margin: float | None = None) -> mx.array:
        del prune_margin
        return stq_pair1_matmul(
            x,
            self.trellis,
            self.suh,
            self.svh,
            in_features=self.in_features,
            out_features=self.out_features,
            n=self.n,
        )


__all__ = [
    "STQ_PAIR1_ROWS",
    "STQ_STANDARD_N",
    "STQLinear",
    "can_fuse_stq",
    "derive_stq_dims",
    "encode_stq_pair1",
    "fuse_stq_group",
    "fwht128_mlx",
    "pad_to_128",
    "stq_bpw_from_n",
    "stq_decode_code_matrix",
    "stq_decode_code_matrix_cpu",
    "stq_n_from_bpw",
    "stq_pair1_dequant",
    "stq_pair1_matmul",
]
