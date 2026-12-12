"""Load-time native MLX Q8/Q4 repacking and Hadamard rotation helpers for packed dense linears."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import mlx.core as mx
import numpy as np

from .format_metadata import E2M1_NP, e4m3_table_np, h16_matrix_np, is_rtr_fmt

from .. import lamq as L
from .trellis_dense import trellis_dense_matmul

_E2M1_MX: mx.array | None = None
_E4M3_MX: mx.array | None = None
_H16_MX: mx.array | None = None
_ROT_P_CACHE: dict[tuple[int, bool], tuple[int, int, mx.array]] = {}
qmm_tile_rows = ContextVar("qmm_tile_rows", default=0)


def nvfp4_luts_mx() -> tuple[mx.array, mx.array, mx.array]:
    """Return cached `(E2M1, E4M3, H16)` float32 lookup tables on MLX."""
    global _E2M1_MX, _E4M3_MX, _H16_MX
    if _E2M1_MX is None:
        _E2M1_MX = mx.array(E2M1_NP, dtype=mx.float32)
        _E4M3_MX = mx.array(e4m3_table_np(), dtype=mx.float32)
        _H16_MX = mx.array(h16_matrix_np(), dtype=mx.float32)
    return _E2M1_MX, _E4M3_MX, _H16_MX


def u32_view(arr: mx.array, m: int) -> mx.array:
    """Reinterpret packed codes as `[m, -1]` uint32 words."""
    return arr.view(mx.uint32).reshape(m, -1)


def rot_apply_vec(
    x: mx.array,
    signs: mx.array,
    transpose: bool = False,
    mask: mx.array | None = None,
) -> mx.array:
    """Single-launch Metal normalised randomised Hadamard transform (`x`: `[..., n]`)."""
    n = x.shape[-1]
    key = (n, transpose)
    ent = _ROT_P_CACHE.get(key)
    if ent is None:
        A, p = L._factor(n)
        P = np.ones((1, 1), dtype=np.float32) if p == 1 else (
            np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32) if p == 2 else L._paley(p - 1).astype(np.float32)
        )
        Pm = mx.array((P.T if transpose else P).reshape(-1))
        ent = _ROT_P_CACHE[key] = (A, p, Pm)
    A, p, Pm = ent
    return L.rot_apply(x.astype(mx.float32), signs.astype(mx.float32), Pm, A, p, transpose, mask)


def can_repack_linear_mlx(lin: Any) -> bool:
    """Return True if a packed dense linear is eligible for native MLX quantized_matmul repacking."""
    if getattr(lin, "lora_A", None) is not None or getattr(lin, "lora_B", None) is not None:
        return False
    if lin.m < 256 or lin.n < 256 or (lin.n % 64) != 0:
        return False
    return lin.fmt in ("lm5", "lm6", "lm8") or is_rtr_fmt(lin.fmt)


def decode_packed_linear_bf16(lin: Any) -> mx.array:
    """Decode a packed dense linear (`lm5`/`lm6`/`lm8`/`rtr*`/`fp16`) to unrotated BF16 `[m, n]`."""
    if lin.fmt == "fp16":
        W = lin.codes.astype(mx.float32)
    elif getattr(lin, "_stage", None) is not None:
        W = lin._stage.dequant_f16().astype(mx.float32)
    elif lin.fmt.startswith("lm"):
        cw = u32_view(lin.codes, lin.m)
        W = L.lm_dequant(
            cw, lin.lut, lin.scales.astype(mx.float16), lin.m, lin.n, int(lin.fmt[2:]), dtype=mx.float16,
        ).astype(mx.float32)
    elif is_rtr_fmt(lin.fmt) and getattr(lin, "_stage_item", None) is not None and getattr(lin, "_fast_luts", None) is not None:
        from .dense_stage import DenseStage

        st_tmp = DenseStage([lin._stage_item], lin.n, lin._fast_luts)
        W = st_tmp.dequant_f16().astype(mx.float32)
        del st_tmp
    elif is_rtr_fmt(lin.fmt):
        W = trellis_dense_matmul(
            mx.eye(lin.n, dtype=mx.float32), u32_view(lin.codes, lin.m), lin.scales.astype(mx.float16),
            lin.lut.astype(mx.float16), lin.m, lin.n, k=lin.fmt, g=1, lut_entries=4096, hash_mult=0,
        ).T
    else:
        raise ValueError(f"Cannot decode linear fmt={lin.fmt}")
    if lin.s_in is not None:
        W = rot_apply_vec(W, lin.s_in, transpose=True)
    if lin.s_out is not None:
        W = rot_apply_vec(W.T, lin.s_out, transpose=True).T
    if lin.row_scale is not None:
        W = W * lin.row_scale.astype(mx.float32)[:, None]
    return W.astype(mx.bfloat16)


def repack_packed_linear_to_mlx_q8(
    lin: Any,
    extra_rows_bf16: mx.array | None = None,
    *,
    bits: int = 8,
) -> tuple[mx.array, mx.array, mx.array]:
    """Decode a rotated linear once at load time and repack to native MLX `quantized_matmul` (`group_size=64`)."""
    W_bf = decode_packed_linear_bf16(lin)
    if extra_rows_bf16 is not None:
        W_bf = mx.concatenate([W_bf, extra_rows_bf16.astype(mx.bfloat16)], axis=0)
    wq, sc, bi = mx.quantize(W_bf, group_size=64, bits=bits)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


@contextmanager
def tile_quantized_projections(rows: int):
    """Keep the reference reduction order while building a wider verification graph."""
    token = qmm_tile_rows.set(rows)
    try:
        yield
    finally:
        qmm_tile_rows.reset(token)


def repacked_matmul(x, wq, sc, bi, bits, rows=None):
    """Use a single batched product when the tile width controls MLX rounding."""
    if rows is None:
        rows = qmm_tile_rows.get()
    if rows and x.ndim >= 2 and x.shape[-2] > rows and x.shape[-2] % rows == 0:
        # A singleton weight batch prevents MLX from flattening the row tiles.
        tiles = x.reshape(-1, rows, x.shape[-1])
        y = mx.quantized_matmul(tiles, wq[None], sc[None], bi[None], transpose=True, group_size=64, bits=bits)
        return y.reshape(*x.shape[:-1], wq.shape[-2])
    return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=bits)


class RepackedQLinearMLX:
    """Single dense linear repacked to native MLX `quantized_matmul` (zero runtime RHT overhead)."""

    def __init__(self, wq: mx.array, sc: mx.array, bi: mx.array, bits: int, m: int, n: int):
        self.wq, self.sc, self.bi = wq, sc, bi
        self.bits = bits
        self.m, self.n = m, n

    def __call__(self, x: mx.array) -> mx.array:
        return repacked_matmul(x, self.wq, self.sc, self.bi, self.bits)


class RepackedQFusedMLX:
    """Multiple same-input dense linears concatenated into one native MLX `quantized_matmul`."""

    def __init__(self, wq: mx.array, sc: mx.array, bi: mx.array, bits: int, splits: list[int], n: int):
        self.wq, self.sc, self.bi = wq, sc, bi
        self.bits = bits
        self.splits = splits
        self.n = n
        self.can_fuse = True

    def __call__(self, x: mx.array) -> list[mx.array]:
        y = repacked_matmul(x, self.wq, self.sc, self.bi, self.bits)
        outs = []
        off = 0
        for m in self.splits:
            outs.append(y[..., off : off + m])
            off += m
        return outs


def maybe_repack_linear_mlx(lin: Any, *, bits: int = 8) -> RepackedQLinearMLX | None:
    """Repack `lin` to native MLX Q8/Q4 if eligible; otherwise return None."""
    if not can_repack_linear_mlx(lin):
        return None
    use_bits = 8 if lin.fmt == "lm8" else bits
    wq, sc, bi = repack_packed_linear_to_mlx_q8(lin, bits=use_bits)
    return RepackedQLinearMLX(wq, sc, bi, use_bits, lin.m, lin.n)


def maybe_repack_fused_mlx(linears: list[Any], *, bits: int = 8) -> RepackedQFusedMLX | None:
    """Concatenate and repack same-input dense linears into one native MLX `quantized_matmul`."""
    if not linears or not all(can_repack_linear_mlx(lin) and lin.n == linears[0].n for lin in linears):
        return None
    use_bits = 8 if any(lin.fmt == "lm8" for lin in linears) else bits
    ws = [decode_packed_linear_bf16(lin) for lin in linears]
    W_all = mx.concatenate(ws, axis=0)
    del ws
    wq, sc, bi = mx.quantize(W_all, group_size=64, bits=use_bits)
    del W_all
    mx.eval(wq, sc, bi)
    return RepackedQFusedMLX(wq, sc, bi, use_bits, [lin.m for lin in linears], linears[0].n)


def repack_nvfp4r_to_mlx_q4(lin: Any) -> tuple[mx.array, mx.array, mx.array]:
    """Decode an `nvfp4r` rotated weight once at load time into native MLX 4-bit (`group_size=64`)."""
    e2m1, e4m3, H16 = nvfp4_luts_mx()
    m, n = lin.m, lin.n
    c = lin.codes.astype(mx.uint32)
    lo = e2m1[c & 0xF]
    hi = e2m1[c >> 4]
    vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
    bs = e4m3[lin.block_scales.astype(mx.uint32)]
    W_rot = (vals * bs[..., None]) * lin.outer.astype(mx.float32).reshape(1, 1, 1)
    W_eff = ((W_rot @ H16) * lin.s_blk.astype(mx.float32)[None, None, :]).reshape(m, n).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(W_eff, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi
