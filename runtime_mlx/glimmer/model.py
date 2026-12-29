"""Native Apple Silicon MLX implementation of Muse Glimmer 1.5 (`GlimmerModel`).

Matches `mlx_lm.models.muse_glimmer.Model` numerically while supporting:
- Unfused and fused `Q+K+V+G` (`qkvg_proj`) and `Gate+Up` (`gate_up_proj`) weights.
- BF16/FP32 dense, MLX affine `Q4/Q5/Q6/Q8` (`G32/G64/G128`), `ZP16`, `BF12-Exact`,
  certified progressive `Cert4p1`/`Cert5p1` `lm_head`, clean-`mmap` `HotEmbed`, and
  MIT Sushi `STQ PAIR1` trellis weights.
- INT8 NAX prefill and tiled global attention over affine or SympQ-E8 KV.
- Capturing `LayerInputs` before `target_layer_ids=[1, 13, 25, 37, 49]` for DFlash-2.
- Zero-copy native Metal 4 decode dispatch via duck-typed `GlimmerNativeDecodeEngineProtocol`.
- Vision tower stripping (`language_only=True` default).
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..common.dflash2 import DFlash2Runner, DraftShortlist
from ..common.hot_embed import HotEmbedTable
from ..common.native_metal.loader import map_readonly_weights
from ..common.safetensors_stream import ST_STR_TO_MX, open_safetensors_header, read_safetensors_tensor
from ..common.weight_codecs import (
    BF12Matrix,
    Cert5p1LM6,
    ZP16Scales,
    bf12_exact_dequant,
    bf12_exact_matmul,
    cert5p1_lm6_full,
    cert5p1_lm6_pruned,
    decode_zp16,
    q4_zp16_matmul,
)
from .bundle import (
    GLIMMER_MANIFEST_FILE,
    default_glimmer_kv_mode,
    is_glimmer_bundle,
)
from .cache import GlimmerKVCache, GlimmerSympQE8Layer, create_causal_mask, normalize_glimmer_kv_mode
from .config import GlimmerConfig
from .native.native_decode import create_glimmer_native_engine
from .native.native_prefill import get_glimmer_int8_prefill_engine, int8_prefill_enabled

_VISION_KEY_PREFIXES = (
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "multi_modal_projector",
    "model.vision_tower",
    "model.vision_adapter",
    "model.vision_projection",
    "model.multi_modal_projector",
)


def _weight_key(key: str) -> str:
    """Normalise VLM and text-only LayerFit module names to the same language model."""
    key = key.removeprefix("model.language_model.").removeprefix("language_model.")
    if key.startswith(("layers.", "norm.", "embed_tokens.")):
        return "model." + key
    return key


# =============================================================================
# Protocols (HotEmbed & Native Metal 4 Decode Engine)
# =============================================================================


@runtime_checkable
class HotEmbedProtocol(Protocol):
    """Protocol for clean-`mmap` BF16 token embedding tables (`common.hot_embed.HotEmbedTable`)."""

    vocab_size: int
    hidden_size: int

    def lookup_mlx(self, token_ids: mx.array) -> mx.array: ...
    def close(self) -> None: ...


@runtime_checkable
class GlimmerNativeDecodeEngineProtocol(Protocol):
    """Duck-typed native Metal 4 decode engine protocol (`runtime_mlx.glimmer.native.GlimmerNativeDecodeEngine`)."""

    def bind_cache(self, cache: GlimmerKVCache) -> None: ...

    def step(
        self,
        token_id: int,
        cache: GlimmerKVCache,
        *,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, dict[int, mx.array] | None]: ...

    def verify_block(
        self,
        token_ids: Sequence[int],
        cache: GlimmerKVCache,
        *,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, dict[int, mx.array] | None]: ...

    def rollback(self, cache: GlimmerKVCache, n_keep: int, start_pos: int) -> None: ...

    def suspend_residency(self) -> None: ...

    def close(self) -> None: ...


def open_hot_embed(path: str | Path, vocab_size: int, hidden_size: int, byte_offset: int = 0) -> HotEmbedTable:
    """Open a clean-`mmap` BF16 `HotEmbed` file directly via `runtime_mlx.common.hot_embed.HotEmbedTable`."""
    return HotEmbedTable(path, int(vocab_size), int(hidden_size), byte_offset=int(byte_offset))


# =============================================================================
# Block-wise FWHT-128 & MIT `STQ PAIR1` Reference Codec
# =============================================================================


try:
    from .stq_reference import (
        STQLinear,
        derive_stq_dims,
        encode_stq_pair1 as _encode_stq_pair1,
        fwht128_mlx,
        stq_pair1_dequant,
        stq_pair1_matmul,
    )
except ImportError:
    # Sushi STQ PAIR1 (c) 2026 Theinruj Toranavikrai (MIT).
    # MULT, ROT, M0, M1 match the cyclic PAIR1 windows in glimmer_prefill_int8.metal.
    _PAIR1 = {
        32: (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),
        40: (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),
        48: (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),
        56: (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),
        64: (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),
    }

    def fwht128_mlx(x: mx.array) -> mx.array:
        """Apply an orthonormal Walsh-Hadamard transform to each 128-element block."""
        if x.shape[-1] % 128:
            raise ValueError("fwht128 requires a multiple of 128 columns")
        return mx.hadamard_transform(x.astype(mx.float32).reshape(-1, 128)).reshape(x.shape).astype(x.dtype)

    def derive_stq_dims(
        trellis, suh=None, svh=None, *, in_features=None, out_features=None, n=None
    ) -> tuple[int, int, int, int, int]:
        if trellis.dtype != mx.uint32 or trellis.ndim != 4 or trellis.shape[2] != 2:
            raise ValueError("STQ requires uint32 trellis [OP, IT, 2, N/2]")
        op, it, _, words = trellis.shape
        if words * 2 not in _PAIR1 or (n is not None and n != words * 2):
            raise ValueError("Unsupported or inconsistent STQ rate")
        k_pad, m_pad = it * 16, op * 32
        if k_pad % 128 or m_pad % 128:
            raise ValueError("STQ padded extents must be multiples of 128")
        for d, extent in ((suh, k_pad), (svh, m_pad)):
            if d is not None and (d.shape != (extent,) or d.dtype not in (mx.float16, mx.float32)):
                raise ValueError(f"Expected a padded F16 or F32 STQ diagonal of length {extent}")
        din = k_pad if in_features is None else int(in_features)
        dout = m_pad if out_features is None else int(out_features)
        if not (0 < din <= k_pad and 0 < dout <= m_pad):
            raise ValueError("STQ dimensions exceed the padded trellis")
        return din, dout, op, it, words * 2

    def _pair1(windows: mx.array, n: int) -> mx.array:
        mult, rot, m0, m1 = _PAIR1[n]
        p = windows * mult
        r = (p << rot) | (p >> (32 - rot))

        def half_sum(words):
            halves = words.view(mx.float16).reshape(*words.shape, 2)
            return halves[..., 0] + halves[..., 1]

        return mx.stack([half_sum(p & m0), half_sum(r & m1)], axis=-1).astype(mx.float32) * 4096.0

    def _stq_slabs(trellis: mx.array, n: int):
        # Each 16x16 half-tile holds 128 pairs in a cyclic MSB-first stream.
        end = mx.arange(1, 129, dtype=mx.uint32) * (n // 8)
        last = (end - 1) // 32
        prev = (last + n // 2 - 1) % (n // 2)
        shift = (32 - (end & 31)) & 31
        # Bound temporary ALU storage even for the full down projection.
        for start in range(0, trellis.shape[0], 8):
            t = trellis[start:start + 8]
            bits = (t[..., last] >> shift) | ((t[..., prev] << 1) << (31 - shift))
            pairs = _pair1(bits & 0xFFFF, n)
            # Lane order: 8 rows, 4 columns, 2 row banks, 2 column banks, 2 values.
            tiles = pairs.reshape(*t.shape[:3], 8, 4, 2, 2, 2)
            yield tiles.transpose(0, 2, 5, 3, 1, 6, 4, 7).reshape(t.shape[0] * 32, t.shape[1] * 16)

    def stq_pair1_dequant(
        trellis, suh, svh, *, in_features=None, out_features=None, n=None, dtype: mx.Dtype = mx.float32
    ) -> mx.array:
        """Recover the unpadded effective weight matrix."""
        din, dout, _, _, rate = derive_stq_dims(
            trellis, suh, svh, in_features=in_features, out_features=out_features, n=n
        )
        rows = []
        for w in _stq_slabs(trellis, rate):
            slab = fwht128_mlx(fwht128_mlx(w).T).T * suh
            mx.eval(slab)
            rows.append(slab)
        out = mx.concatenate(rows)[:dout, :din] * svh[:dout, None]
        return out if out.dtype == dtype else out.astype(dtype)

    def stq_pair1_matmul(
        x, trellis, suh, svh, *, in_features=None, out_features=None, n=None
    ) -> mx.array:
        """Apply PAIR1 in the rotated basis without expanding the full matrix."""
        din, dout, _, _, rate = derive_stq_dims(
            trellis, suh, svh, in_features=x.shape[-1] if in_features is None else in_features,
            out_features=out_features, n=n
        )
        x2 = x.reshape(-1, din).astype(mx.float32)
        x_rot = fwht128_mlx(mx.pad(x2, [(0, 0), (0, suh.size - din)]) * suh)
        cols = []
        for w in _stq_slabs(trellis, rate):
            slab = fwht128_mlx(x_rot @ w.T)
            mx.eval(slab)
            cols.append(slab)
        y = mx.concatenate(cols, axis=-1)[:, :dout] * svh[:dout]
        return y.reshape(*x.shape[:-1], dout).astype(x.dtype)

    class STQLinear(nn.Module):
        """Sushi projection with logical dimensions independent of the trellis padding."""

        def __init__(
            self, trellis, suh, svh, *, in_features=None, out_features=None, n=None, cast_scales_f16: bool = False
        ):
            super().__init__()
            self.in_features, self.out_features, self.op, self.it, self.n = derive_stq_dims(
                trellis, suh, svh, in_features=in_features, out_features=out_features, n=n
            )
            self.trellis = trellis
            self.suh = suh.astype(mx.float16) if cast_scales_f16 else suh
            self.svh = svh.astype(mx.float16) if cast_scales_f16 else svh
            self.mode = "stq"
            self.bits = self.bpw = self.n / 16.0

        @property
        def suh_f16(self) -> mx.array:
            return self.suh if self.suh.dtype == mx.float16 else self.suh.astype(mx.float16)

        @property
        def svh_f16(self) -> mx.array:
            return self.svh if self.svh.dtype == mx.float16 else self.svh.astype(mx.float16)

        def __call__(self, x: mx.array) -> mx.array:
            if x.shape[-1] != self.in_features:
                raise ValueError("STQ input width does not match the projection")
            return stq_pair1_matmul(
                x, self.trellis, self.suh, self.svh, in_features=self.in_features, out_features=self.out_features
            )

        def dequantize_weight(self, dtype: mx.Dtype = mx.float32) -> mx.array:
            return stq_pair1_dequant(
                self.trellis, self.suh, self.svh,
                in_features=self.in_features, out_features=self.out_features, dtype=dtype,
            )

        def dequantize_bf16(self) -> mx.array:
            return self.dequantize_weight(mx.bfloat16)

    def _encode_stq_pair1(weight, *, n, suh, svh):
        """Greedily fit valid, tail-biting PAIR1 streams for reference checkpoints."""
        m, k = weight.shape
        mp, kp = (m + 127) // 128 * 128, (k + 127) // 128 * 128
        w = weight.astype(mx.float32)
        if suh is None:
            suh = mx.ones((kp,))
        if svh is None:
            svh = mx.sqrt(mx.mean(w * w, axis=1))
        if suh.size == k and k != kp:
            suh = mx.pad(suh, (0, kp - k))
        if svh.size == m and m != mp:
            svh = mx.pad(svh, (0, mp - m))
        for d, extent in ((suh, kp), (svh, mp)):
            if d.shape != (extent,) or d.dtype not in (mx.float16, mx.float32):
                raise ValueError("Invalid STQ encoder diagonal length or dtype")
        w = mx.pad(w, [(0, mp - m), (0, kp - k)])
        w = w / mx.where(suh == 0, 1, suh) / mx.where(svh == 0, 1, svh)[:, None]
        rot = fwht128_mlx(fwht128_mlx(w).T).T
        tiles = rot.reshape(mp // 32, 2, 2, 8, kp // 16, 2, 4, 2)
        targets = np.asarray(tiles.transpose(0, 4, 1, 3, 6, 2, 5, 7).reshape(-1, 128, 2))
        pairs = np.asarray(_pair1(mx.arange(65536, dtype=mx.uint32), n))
        step = n // 8
        choices = np.arange(1 << step, dtype=np.uint32)
        packed = np.empty((len(targets), n // 2), dtype=np.uint32)
        for start in range(0, len(targets), 512):
            batch = targets[start:start + 512]
            state = np.zeros((len(batch), 1), dtype=np.uint32)
            symbols = np.empty((len(batch), 128), dtype=np.uint8)
            for i in range(128):
                # Fix the last (16 - step) bits to match the initial zero history.
                fixed = min(step, max(0, 16 - step - (127 - i) * step))
                candidates = ((state << step) & 0xFFFF) | choices[::1 << fixed]
                delta = pairs[candidates] - batch[:, i:i + 1]
                best = np.argmin(delta[..., 0] ** 2 + delta[..., 1] ** 2, axis=1)
                state = candidates[np.arange(len(batch)), best, None]
                symbols[:, i] = state[:, 0] & (len(choices) - 1)
            bits = np.unpackbits(symbols[:, :, None], axis=-1)[..., -step:]
            packed[start:start + len(batch)] = np.packbits(bits.reshape(len(batch), -1), axis=1).view(">u4")
        trellis = mx.array(packed.reshape(mp // 32, kp // 16, 2, n // 2))
        return {"trellis": trellis, "suh": suh, "svh": svh}


def encode_stq_pair1(
    weight: mx.array, *, n: int | None = None, bits: float | None = None,
    suh: mx.array | None = None, svh: mx.array | None = None, group_size: int = 128,
) -> dict[str, mx.array]:
    """Encode an STQ PAIR1 projection at a given tile rate or bits per weight."""
    if n is None:
        n = 48 if bits is None else bits * 16
    if group_size != 128 or n not in (32, 40, 48, 56, 64) or (bits is not None and n != bits * 16):
        raise ValueError("STQ PAIR1 requires 128-point transforms and a consistent supported rate")
    return _encode_stq_pair1(weight, n=int(n), suh=suh, svh=svh)


# =============================================================================
# Certified Progressive `Cert4p1` (5-bit) and `Cert5p1` (6-bit) Affine Bitplanes
# =============================================================================


def pack_u32_bits_np(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack `[M, K]` unsigned `bits`-bit integers little-endian into `[M, (K * bits) // 32]` uint32."""
    m, k = codes.shape
    if (k * bits) % 32 != 0:
        raise ValueError(f"pack_u32_bits_np requires (K * bits) % 32 == 0, got K={k}, bits={bits}")
    if k % 32 == 0:
        nb = k // 32
        c32 = codes.astype(np.uint32, copy=False).reshape(m, nb, 32)
        words = np.zeros((m, nb, bits), dtype=np.uint32)
        mask = np.uint32((1 << bits) - 1)
        for j in range(32):
            bit_pos = j * bits
            w_idx = bit_pos // 32
            off = bit_pos % 32
            v = c32[:, :, j] & mask
            words[:, :, w_idx] |= (v << np.uint32(off)) & np.uint32(0xFFFFFFFF)
            if off + bits > 32:
                words[:, :, w_idx + 1] |= v >> np.uint32(32 - off)
        return words.reshape(m, nb * bits)
    total_words = (k * bits) // 32
    words = np.zeros((m, total_words), dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    c = codes.astype(np.uint32, copy=False)
    for j in range(k):
        bit_pos = j * bits
        w_idx = bit_pos // 32
        off = bit_pos % 32
        v = c[:, j] & mask
        words[:, w_idx] |= (v << np.uint32(off)) & np.uint32(0xFFFFFFFF)
        if off + bits > 32:
            words[:, w_idx + 1] |= v >> np.uint32(32 - off)
    return words


def unpack_u32_bits_mx(packed: mx.array, k: int, bits: int) -> mx.array:
    """Unpack little-endian `[M, (K * bits) // 32]` uint32 words into `[M, K]` uint32 codes on MLX."""
    m = int(packed.shape[0])
    w_arr = packed.view(mx.uint32).reshape(m, -1) if packed.dtype != mx.uint32 else packed.reshape(m, -1)
    mask = (1 << bits) - 1
    if k % 32 == 0:
        nb = k // 32
        w3 = w_arr.reshape(m, nb, bits)
        cols: list[mx.array] = []
        for j in range(32):
            bit_pos = j * bits
            w_idx = bit_pos // 32
            off = bit_pos % 32
            val = mx.right_shift(w3[:, :, w_idx], off)
            if off + bits > 32:
                hi = mx.left_shift(w3[:, :, w_idx + 1], 32 - off)
                val = mx.bitwise_or(val, hi)
            cols.append(mx.bitwise_and(val, mask))
        return mx.stack(cols, axis=-1).reshape(m, k)
    cols = []
    for j in range(k):
        bit_pos = j * bits
        w_idx = bit_pos // 32
        off = bit_pos % 32
        val = mx.right_shift(w_arr[:, w_idx], off)
        if off + bits > 32:
            val = mx.bitwise_or(val, mx.left_shift(w_arr[:, w_idx + 1], 32 - off))
        cols.append(mx.bitwise_and(val, mask))
    return mx.stack(cols, axis=-1)


def encode_cert_affine_bitplanes(
    weight_bf16: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    chunk_rows: int = 16384,
) -> dict[str, mx.array]:
    """Quantize `weight_bf16` to `bits` (`5` -> `Cert4p1`, `6` -> `Cert5p1`) and split `(hi, lo1)` bit-exact."""
    if bits not in (5, 6):
        raise ValueError(f"Cert affine bitplanes require bits=5 (Cert4p1) or 6 (Cert5p1), got {bits}")
    m, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if k % group_size != 0 or k % 32 != 0:
        raise ValueError(f"Cert affine bitplanes require K divisible by {group_size} and 32, got {k}")
    hi_bits = bits - 1
    hi_parts: list[mx.array] = []
    lo_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []
    r2_parts: list[mx.array] = []

    for start in range(0, m, chunk_rows):
        end = min(start + chunk_rows, m)
        w_sub = weight_bf16[start:end]
        if w_sub.dtype != mx.bfloat16:
            w_sub = w_sub.astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_sub, group_size=group_size, bits=bits)
        q_u32 = unpack_u32_bits_mx(wq, k, bits)
        hi_u32 = mx.right_shift(q_u32, 1)
        lo_u32 = mx.bitwise_and(q_u32, 1)
        mx.eval(hi_u32, lo_u32, sc, bi)

        hi_np = np.asarray(hi_u32, dtype=np.uint32)
        lo_np = np.asarray(lo_u32, dtype=np.uint32)
        hi_packed = mx.array(pack_u32_bits_np(hi_np, hi_bits))
        lo_packed = mx.array(pack_u32_bits_np(lo_np, 1))

        # Exact Cauchy-Schwarz L2 radius of the +/-0.5*scale residual vector per row.
        sc_f32 = sc.astype(mx.float32)
        row_r2 = (0.5 * mx.sqrt(mx.sum(sc_f32 * sc_f32, axis=-1) * float(group_size)) * 1.002).astype(mx.float16)
        mx.eval(hi_packed, lo_packed, row_r2)

        hi_parts.append(hi_packed)
        lo_parts.append(lo_packed)
        sc_parts.append(sc)
        bi_parts.append(bi)
        r2_parts.append(row_r2)

    return {
        "hi_codes": hi_parts[0] if len(hi_parts) == 1 else mx.concatenate(hi_parts, axis=0),
        "lo1_u32": lo_parts[0] if len(lo_parts) == 1 else mx.concatenate(lo_parts, axis=0),
        "scales": sc_parts[0] if len(sc_parts) == 1 else mx.concatenate(sc_parts, axis=0),
        "biases": bi_parts[0] if len(bi_parts) == 1 else mx.concatenate(bi_parts, axis=0),
        "row_r2": r2_parts[0] if len(r2_parts) == 1 else mx.concatenate(r2_parts, axis=0),
    }


def cert_affine_matmul(
    x: mx.array,
    hi_codes: mx.array,
    lo1_u32: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    row_r2: mx.array | None = None,
    seed_k: int = 64,
    prune_margin: float | None = None,
) -> mx.array:
    """Bit-exact (`0.00e+00`) `Cert4p1` (5-bit) / `Cert5p1` (6-bit) progressive affine linear projection."""
    m = int(hi_codes.shape[0])
    k = int(scales.shape[1]) * int(group_size)
    hi_bits = bits - 1
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, k)
    t = int(x2.shape[0])

    # Pass 1: exact high-plane contribution `sum (biases + 2 * scales * hi) * x`.
    # Compute `2 * scales` in float32 / bfloat16 matching scales dtype.
    sc_hi = (scales.astype(mx.float32) * 2.0).astype(scales.dtype)
    y_hi = mx.quantized_matmul(
        x2.astype(scales.dtype),
        hi_codes,
        scales=sc_hi,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=hi_bits,
    ).astype(mx.float32)

    # Pruned exact path for small T when `prune_margin` is given (e.g. greedy / top-k decode).
    if prune_margin is not None and row_r2 is not None and t == 1 and m > seed_k * 2:
        # Midpoint upper bound: `y_mid = y_hi + 0.5 * sum_g (scales_g * sum(x_g))`.
        x_gsum = mx.sum(x2.astype(mx.float32).reshape(t, k // group_size, group_size), axis=-1)
        half_bias = 0.5 * mx.matmul(x_gsum, scales.astype(mx.float32).T)
        y_mid = y_hi + half_bias
        x_norm = mx.sqrt(mx.sum(x2.astype(mx.float32) * x2.astype(mx.float32), axis=-1, keepdims=True))
        bound = row_r2.astype(mx.float32)[None, :] * x_norm
        # Seed threshold from top `seed_k` midpoint rows evaluated exactly.
        seed_idx = mx.argpartition(-y_mid[0], seed_k)[:seed_k]
        lo_seed = unpack_u32_bits_mx(lo1_u32[seed_idx], k, 1).astype(mx.float32)
        sc_seed = mx.repeat(scales[seed_idx].astype(mx.float32), group_size, axis=-1)
        exact_seed = y_hi[0, seed_idx] + mx.sum(lo_seed * sc_seed * x2[0:1].astype(mx.float32), axis=-1)
        thresh = mx.max(exact_seed) + float(prune_margin)
        surv_mask = (y_mid[0] + bound[0] + 1e-3) >= thresh
        mx.eval(surv_mask)
        surv_np = np.flatnonzero(np.asarray(surv_mask, dtype=bool))
        if 0 < surv_np.size < m // 2:
            surv_idx = mx.array(surv_np.astype(np.int32))
            lo_s = unpack_u32_bits_mx(lo1_u32[surv_idx], k, 1).astype(mx.float32)
            sc_s = mx.repeat(scales[surv_idx].astype(mx.float32), group_size, axis=-1)
            corr = mx.matmul(x2.astype(mx.float32), (lo_s * sc_s).T)
            out = mx.full((t, m), -1e30, dtype=mx.float32)
            out[:, surv_idx] = y_hi[:, surv_idx] + corr
            return out.reshape(*orig_shape, m).astype(x.dtype)

    # Full exact evaluation (chunked over rows for bounded peak memory on 202K vocab).
    chunk_rows = 16384
    if m <= chunk_rows:
        lo_f = unpack_u32_bits_mx(lo1_u32, k, 1).astype(mx.float32)
        sc_f = mx.repeat(scales.astype(mx.float32), group_size, axis=-1)
        lo_dot = mx.matmul(x2.astype(mx.float32), (lo_f * sc_f).T)
        out = y_hi + lo_dot
        return out.reshape(*orig_shape, m).astype(x.dtype)

    x_f = x2.astype(mx.float32)
    parts: list[mx.array] = []
    for start in range(0, m, chunk_rows):
        end = min(start + chunk_rows, m)
        lo_f = unpack_u32_bits_mx(lo1_u32[start:end], k, 1).astype(mx.float32)
        sc_f = mx.repeat(scales[start:end].astype(mx.float32), group_size, axis=-1)
        parts.append(y_hi[:, start:end] + mx.matmul(x_f, (lo_f * sc_f).T))
    return mx.concatenate(parts, axis=-1).reshape(*orig_shape, m).astype(x.dtype)


# =============================================================================
# Core Glimmer Modules (Bit-Exact Parity with `mlx_lm.models.muse_glimmer`)
# =============================================================================


class CenteredRMSNorm(nn.Module):
    """Muse Glimmer zero-centered RMSNorm: `out = rms_norm(x, 1 + weight, eps)`."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = mx.zeros((dim,), dtype=mx.float32)
        self.eps = float(eps)

    def __call__(self, x: mx.array) -> mx.array:
        w = 1.0 + self.weight
        if w.dtype != x.dtype:
            w = w.astype(x.dtype)
        return mx.fast.rms_norm(x, w, self.eps)


class GlimmerLinear(nn.Module):
    """Unified linear projection supporting BF16, MLX affine, ZP16, BF12-Exact, Cert4p1/5p1, and STQ PAIR1."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        mode: str = "bf16",
        weight: mx.array | None = None,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        bits: int = 16,
        group_size: int = 64,
        zp: ZP16Scales | None = None,
        bf12: BF12Matrix | None = None,
        hi_codes: mx.array | None = None,
        lo1_u32: mx.array | None = None,
        row_r2: mx.array | None = None,
        cert5p1: Cert5p1LM6 | None = None,
        book: mx.array | None = None,
        stq: STQLinear | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = str(mode)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self._file_backed_ptrs: set[int] = set()

        if weight is not None:
            self.weight = weight
        elif mode == "bf16":
            self.weight = mx.zeros((self.out_features, self.in_features), dtype=mx.float32)
        else:
            self.weight = None

        self.scales = scales
        self.biases = biases
        self.zp = zp
        self.bf12 = bf12
        self.hi_codes = hi_codes
        self.lo1_u32 = lo1_u32
        self.row_r2 = row_r2
        self.cert5p1 = cert5p1
        self.book = book
        self.stq = stq
        if stq is not None:
            self.n = stq.n
            self.bits = self.bpw = self.n / 16.0

    # Expose the native ABI without registering the same MLX parameters twice.
    @property
    def trellis(self) -> mx.array:
        return self.stq.trellis

    @property
    def suh(self) -> mx.array:
        return self.stq.suh

    @property
    def svh(self) -> mx.array:
        return self.stq.svh

    @classmethod
    def from_dense(cls, weight: mx.array) -> GlimmerLinear:
        return cls(int(weight.shape[1]), int(weight.shape[0]), mode="bf16", weight=weight, bits=16)

    @classmethod
    def from_affine(
        cls,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int = 64,
    ) -> GlimmerLinear:
        out_f = int(weight.shape[0])
        in_f = int(scales.shape[1]) * int(group_size)
        return cls(
            in_f,
            out_f,
            mode="affine",
            weight=weight,
            scales=scales,
            biases=biases,
            bits=bits,
            group_size=group_size,
        )

    @classmethod
    def from_zp16(cls, weight: mx.array, zp: ZP16Scales) -> GlimmerLinear:
        out_f = int(weight.shape[0])
        in_f = int(weight.shape[1]) * 8
        return cls(in_f, out_f, mode="zp16", weight=weight, zp=zp, bits=4, group_size=64)

    @classmethod
    def from_bf12(cls, bf12: BF12Matrix) -> GlimmerLinear:
        return cls(bf12.cols, bf12.rows, mode="bf12", bf12=bf12, bits=12)

    @classmethod
    def from_cert_affine(
        cls,
        hi_codes: mx.array,
        lo1_u32: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int = 64,
        row_r2: mx.array | None = None,
    ) -> GlimmerLinear:
        mode = "cert4p1" if bits == 5 else "cert5p1"
        out_f = int(hi_codes.shape[0])
        in_f = int(scales.shape[1]) * int(group_size)
        return cls(
            in_f,
            out_f,
            mode=mode,
            hi_codes=hi_codes,
            lo1_u32=lo1_u32,
            scales=scales,
            biases=biases,
            row_r2=row_r2,
            bits=bits,
            group_size=group_size,
        )

    @classmethod
    def from_cert5p1_lm6(cls, cert: Cert5p1LM6, book: mx.array) -> GlimmerLinear:
        return cls(
            cert.cols,
            cert.rows,
            mode="cert5p1",
            hi_codes=cert.hi5_u32,
            lo1_u32=cert.lo1_u32,
            scales=cert.scales,
            row_r2=cert.row_r2,
            cert5p1=cert,
            book=book,
            bits=6,
            group_size=64,
        )

    @classmethod
    def from_stq_trellis(
        cls,
        trellis: mx.array,
        suh: mx.array,
        svh: mx.array,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
        n: int | None = None,
    ) -> GlimmerLinear:
        stq = STQLinear(
            trellis, suh, svh, in_features=in_features, out_features=out_features, n=n,
        )
        return cls(stq.in_features, stq.out_features, mode="stq", group_size=128, stq=stq)

    def dequantize_bf16(self) -> mx.array:
        """Materialise a dense `[out_features, in_features]` BF16 weight matrix."""
        if self.mode == "bf16":
            assert self.weight is not None
            return self.weight if self.weight.dtype == mx.bfloat16 else self.weight.astype(mx.bfloat16)
        if self.mode == "affine":
            assert self.weight is not None and self.scales is not None and self.biases is not None
            return mx.dequantize(
                self.weight,
                self.scales,
                self.biases,
                group_size=self.group_size,
                bits=self.bits,
            ).astype(mx.bfloat16)
        if self.mode == "zp16":
            assert self.weight is not None and self.zp is not None
            sc, bi = decode_zp16(self.zp)
            return mx.dequantize(self.weight, sc, bi, group_size=64, bits=4).astype(mx.bfloat16)
        if self.mode == "bf12":
            assert self.bf12 is not None
            return bf12_exact_dequant(self.bf12)
        if self.mode in ("cert4p1", "cert5p1") and self.cert5p1 is None:
            assert self.hi_codes is not None and self.lo1_u32 is not None
            assert self.scales is not None and self.biases is not None
            hi = unpack_u32_bits_mx(self.hi_codes, self.in_features, self.bits - 1)
            lo = unpack_u32_bits_mx(self.lo1_u32, self.in_features, 1)
            q = (mx.left_shift(hi, 1) + lo).astype(mx.float32)
            sc = mx.repeat(self.scales.astype(mx.float32), self.group_size, axis=-1)
            bi = mx.repeat(self.biases.astype(mx.float32), self.group_size, axis=-1)
            return (bi + sc * q).astype(mx.bfloat16)
        if self.stq is not None:
            return self.stq.dequantize_bf16()
        raise ValueError(f"Unsupported GlimmerLinear mode {self.mode!r}")

    def __call__(self, x: mx.array, *, prune_margin: float | None = None) -> mx.array:
        if x.ndim >= 2 and math.prod(x.shape[:-1]) >= 64 and int8_prefill_enabled():
            engine = get_glimmer_int8_prefill_engine()
            if engine is not None:
                y = engine.dispatch_linear(self, x)
                if y is not None:
                    return y
        if self.mode == "bf16":
            assert self.weight is not None
            w = self.weight if self.weight.dtype == x.dtype else self.weight.astype(x.dtype)
            return mx.matmul(x, w.T)
        if self.mode == "affine":
            assert self.weight is not None and self.scales is not None and self.biases is not None
            x_in = x if x.dtype == self.scales.dtype else x.astype(self.scales.dtype)
            y = mx.quantized_matmul(
                x_in,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            return y if y.dtype == x.dtype else y.astype(x.dtype)
        if self.mode == "zp16":
            assert self.weight is not None and self.zp is not None
            x_in = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
            y = q4_zp16_matmul(x_in, self.weight, self.zp)
            return y if y.dtype == x.dtype else y.astype(x.dtype)
        if self.mode == "bf12":
            assert self.bf12 is not None
            x_in = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
            return bf12_exact_matmul(x_in, self.bf12, out_dtype=x.dtype)
        if self.mode in ("cert4p1", "cert5p1"):
            if self.cert5p1 is not None:
                assert self.book is not None
                if prune_margin is not None:
                    seeds = mx.arange(min(64, self.out_features), dtype=mx.int32)
                    y = cert5p1_lm6_pruned(x, self.cert5p1, self.book, seed_ids=seeds, log_margin=prune_margin)
                else:
                    y = cert5p1_lm6_full(x, self.cert5p1, self.book)
                return y if y.dtype == x.dtype else y.astype(x.dtype)
            assert self.hi_codes is not None and self.lo1_u32 is not None
            assert self.scales is not None and self.biases is not None
            return cert_affine_matmul(
                x,
                self.hi_codes,
                self.lo1_u32,
                self.scales,
                self.biases,
                bits=self.bits,
                group_size=self.group_size,
                row_r2=self.row_r2,
                prune_margin=prune_margin,
            )
        if self.stq is not None:
            return self.stq(x)
        raise ValueError(f"Unsupported GlimmerLinear mode {self.mode!r}")

    def shortlist_logits(self, x: mx.array, shortlist: DraftShortlist) -> mx.array:
        """Project `x` against only the rows selected by `shortlist` for fast DFlash-2 draft scoring."""
        if shortlist.shortlist_size >= self.out_features and shortlist.is_contiguous_prefix:
            return self(x)
        if shortlist.is_contiguous_prefix:
            n = int(shortlist.shortlist_size)
            if self.mode == "bf16":
                assert self.weight is not None
                w = self.weight[:n]
                w = w if w.dtype == x.dtype else w.astype(x.dtype)
                return mx.matmul(x, w.T)
            if self.mode == "affine":
                assert self.weight is not None and self.scales is not None and self.biases is not None
                x_in = x if x.dtype == self.scales.dtype else x.astype(self.scales.dtype)
                y = mx.quantized_matmul(
                    x_in,
                    self.weight[:n],
                    scales=self.scales[:n],
                    biases=self.biases[:n],
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                )
                return y if y.dtype == x.dtype else y.astype(x.dtype)
            if self.mode == "zp16":
                assert self.weight is not None and self.zp is not None
                x_in = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
                sub_zp = ZP16Scales(packed_sb=self.zp.packed_sb[:n], zp_lut=self.zp.zp_lut)
                y = q4_zp16_matmul(x_in, self.weight[:n], sub_zp)
                return y if y.dtype == x.dtype else y.astype(x.dtype)
            if self.mode in ("cert4p1", "cert5p1") and self.cert5p1 is None:
                assert self.hi_codes is not None and self.lo1_u32 is not None
                assert self.scales is not None and self.biases is not None
                return cert_affine_matmul(
                    x,
                    self.hi_codes[:n],
                    self.lo1_u32[:n],
                    self.scales[:n],
                    self.biases[:n],
                    bits=self.bits,
                    group_size=self.group_size,
                    row_r2=None if self.row_r2 is None else self.row_r2[:n],
                )
            return self(x)[..., :n]

        ids = shortlist.token_ids
        if self.mode == "bf16":
            assert self.weight is not None
            w = self.weight[ids]
            w = w if w.dtype == x.dtype else w.astype(x.dtype)
            return mx.matmul(x, w.T)
        if self.mode == "affine":
            assert self.weight is not None and self.scales is not None and self.biases is not None
            x_in = x if x.dtype == self.scales.dtype else x.astype(self.scales.dtype)
            y = mx.quantized_matmul(
                x_in,
                self.weight[ids],
                scales=self.scales[ids],
                biases=self.biases[ids],
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            return y if y.dtype == x.dtype else y.astype(x.dtype)
        if self.mode in ("cert4p1", "cert5p1") and self.cert5p1 is None:
            assert self.hi_codes is not None and self.lo1_u32 is not None
            assert self.scales is not None and self.biases is not None
            return cert_affine_matmul(
                x,
                self.hi_codes[ids],
                self.lo1_u32[ids],
                self.scales[ids],
                self.biases[ids],
                bits=self.bits,
                group_size=self.group_size,
                row_r2=None if self.row_r2 is None else self.row_r2[ids],
            )
        return self(x)[..., ids]


_AffineKV = tuple[mx.array, mx.array, mx.array]
_KV_TILE = 512
_QUERY_TILE = 128


def _affine_tiles(
    keys: _AffineKV, values: _AffineKV, group_size: int, bits: int,
) -> Iterator[tuple[mx.array, mx.array, int, int]]:
    length = keys[0].shape[2]
    for start in range(0, length, _KV_TILE):
        end = min(start + _KV_TILE, length)
        k, v = (
            mx.dequantize(*(a[:, :, start:end] for a in parts), group_size=group_size, bits=bits)
            for parts in (keys, values)
        )
        yield k, v, start, end


def _online_sdpa_step(
    q: mx.array, k: mx.array, v: mx.array,
    state: tuple[mx.array, mx.array, mx.array],
    mask: mx.array | None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Merge one key tile into the running maximum, normaliser and weighted sum."""
    b, heads, n, hd = q.shape
    nkv = k.shape[1]
    # Fold the GQA repeat axis into query rows instead of broadcasting K and V.
    scores = q.reshape(b, nkv, -1, hd) @ k.swapaxes(-1, -2)
    scores = scores.reshape(b, heads, n, -1)
    if mask is not None:
        scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask

    m, normaliser, o = state
    new_m = mx.maximum(m, mx.max(scores, axis=-1, keepdims=True))
    correction = mx.exp(m - new_m)
    p = mx.exp(scores - new_m)
    new_l = normaliser * correction + mx.sum(p, axis=-1, keepdims=True)
    weighted = p.reshape(b, nkv, -1, k.shape[2]) @ v
    new_o = o * correction + weighted.reshape(q.shape)
    # MLX is lazy. Retiring this graph here bounds scratch independently of context length.
    mx.eval(new_m, new_l, new_o)
    return new_m, new_l, new_o


def _quantized_sdpa(
    q: mx.array,
    q_keys: _AffineKV | GlimmerSympQE8Layer,
    q_values: _AffineKV | None,
    *,
    scale: float,
    mask: mx.array | str | None,
    group_size: int = 32,
    bits: int = 8,
) -> mx.array:
    """Stream each KV tile once and accumulate exact FP32 softmax over 128-row query tiles."""
    if isinstance(q_keys, GlimmerSympQE8Layer):
        kv_len = len(q_keys)
        tiles = q_keys.iter_kv_tiles(tile_size=_KV_TILE)
    else:
        assert q_values is not None
        kv_len = q_keys[0].shape[2]
        tiles = _affine_tiles(q_keys, q_values, group_size, bits)

    q_len = q.shape[2]
    offset = kv_len - q_len
    if isinstance(mask, mx.array) and mask.ndim < 2:
        mask = mx.atleast_2d(mask)
    queries = [
        q[:, :, i : i + _QUERY_TILE].astype(mx.float32) * scale
        for i in range(0, q_len, _QUERY_TILE)
    ]
    # A finite initial maximum also handles completely masked tiles without inf - inf.
    initial = (mx.array(mx.finfo(mx.float32).min), mx.array(0.0), mx.array(0.0))
    states = [initial] * len(queries)
    for k, v, start, end in tiles:
        k, v = k.astype(mx.float32), v.astype(mx.float32)
        for i, query in enumerate(queries):
            first = i * _QUERY_TILE
            stop = first + query.shape[2]
            tile_mask = None
            if isinstance(mask, str):
                if start >= offset + stop:
                    continue
                if end > offset + first + 1:
                    rows = mx.arange(offset + first, offset + stop)
                    tile_mask = rows[:, None] >= mx.arange(start, end)
            elif mask is not None:
                rows = slice(first, stop) if mask.shape[-2] > 1 else slice(None)
                cols = slice(start, end) if mask.shape[-1] > 1 else slice(None)
                tile_mask = mask[..., rows, cols]
            states[i] = _online_sdpa_step(query, k, v, states[i], tile_mask)

    outputs = [(o / mx.maximum(norm, 1.0)).astype(q.dtype) for _, norm, o in states]
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)


class GlimmerAttention(nn.Module):
    """Muse Glimmer 1.5 GQA with scaleless QK-norm, `qk_scale_factor`, conditional RoPE/NoPE, and output gate."""

    def __init__(self, cfg: GlimmerConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        dim = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.qk_scale_factor = cfg.qk_scale_factor
        self.eps = cfg.rms_norm_eps
        self.sliding_window = cfg.sliding_window

        assert cfg.layer_types is not None and cfg.layer_rope_theta is not None
        self.layer_type = cfg.layer_types[layer_idx]
        self.is_sliding = self.layer_type == "sliding_attention"
        self.rope_theta = float(cfg.layer_rope_theta[layer_idx])
        self.use_rope = bool(self.rope_theta)

        self.qkvg_proj: GlimmerLinear | None = None
        self.q_proj: GlimmerLinear | None = GlimmerLinear(dim, self.q_dim)
        self.k_proj: GlimmerLinear | None = GlimmerLinear(dim, self.kv_dim)
        self.v_proj: GlimmerLinear | None = GlimmerLinear(dim, self.kv_dim)
        self.gate_proj: GlimmerLinear | None = GlimmerLinear(dim, self.q_dim)
        self.o_proj: GlimmerLinear = GlimmerLinear(self.q_dim, dim)

        self.rope: nn.RoPE | None = (
            nn.RoPE(self.head_dim, traditional=False, base=self.rope_theta)
            if self.use_rope
            else None
        )

    def __call__(
        self,
        x: mx.array,
        cache: GlimmerKVCache | None = None,
        *,
        start_pos: int = 0,
    ) -> mx.array:
        b, seq_len, _ = (int(d) for d in x.shape)

        if self.qkvg_proj is not None:
            qkvg = self.qkvg_proj(x)
            q_end = self.q_dim
            k_end = q_end + self.kv_dim
            v_end = k_end + self.kv_dim
            q = qkvg[..., :q_end]
            k = qkvg[..., q_end:k_end]
            v = qkvg[..., k_end:v_end]
            gate = qkvg[..., v_end:]
        else:
            assert (
                self.q_proj is not None
                and self.k_proj is not None
                and self.v_proj is not None
                and self.gate_proj is not None
            )
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            gate = self.gate_proj(x)

        q = q.reshape(b, seq_len, self.n_heads, self.head_dim)
        k = k.reshape(b, seq_len, self.n_kv_heads, self.head_dim)
        v = v.reshape(b, seq_len, self.n_kv_heads, self.head_dim)

        # Scaleless RMSNorm on Q and K; Q multiplied by `qk_scale_factor` (`3.87`).
        q = mx.fast.rms_norm(q, None, self.eps) * self.qk_scale_factor
        k = mx.fast.rms_norm(k, None, self.eps)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if self.use_rope:
            assert self.rope is not None
            q = self.rope(q, offset=start_pos)
            k = self.rope(k, offset=start_pos)

        if cache is not None:
            k_attn, v_attn, mask = cache.update_and_fetch(self.layer_idx, k, v, start_pos=start_pos)
            if not self.is_sliding and cache.kv_mode != "bf16":
                out = _quantized_sdpa(
                    q,
                    k_attn,
                    v_attn,
                    scale=self.scale,
                    mask=mask,
                    group_size=cache.global_group_size,
                    bits=cache.global_bits,
                )
            else:
                out = mx.fast.scaled_dot_product_attention(q, k_attn, v_attn, scale=self.scale, mask=mask)
        else:
            if seq_len == 1:
                mask = None
            elif self.is_sliding and seq_len > self.sliding_window:
                mask = create_causal_mask(seq_len, offset=0, window_size=self.sliding_window)
            else:
                mask = "causal"
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        out = out.transpose(0, 2, 1, 3).reshape(b, seq_len, self.q_dim)
        out = out * mx.sigmoid(gate)
        return self.o_proj(out)


class GlimmerMLP(nn.Module):
    """SwiGLU feed-forward block supporting unfused (`gate_proj`, `up_proj`) or fused `gate_up_proj`."""

    def __init__(self, cfg: GlimmerConfig) -> None:
        super().__init__()
        self.intermediate_size = cfg.intermediate_size
        self.gate_up_proj: GlimmerLinear | None = None
        self.gate_proj: GlimmerLinear | None = GlimmerLinear(cfg.hidden_size, cfg.intermediate_size)
        self.up_proj: GlimmerLinear | None = GlimmerLinear(cfg.hidden_size, cfg.intermediate_size)
        self.down_proj: GlimmerLinear = GlimmerLinear(cfg.intermediate_size, cfg.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        if self.gate_up_proj is not None:
            gu = self.gate_up_proj(x)
            inter = self.intermediate_size
            return self.down_proj(nn.silu(gu[..., :inter]) * gu[..., inter:])
        assert self.gate_proj is not None and self.up_proj is not None
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class GlimmerDecoderLayer(nn.Module):
    """One Muse Glimmer 1.5 decoder layer with four `CenteredRMSNorm`s."""

    def __init__(self, cfg: GlimmerConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.self_attn = GlimmerAttention(cfg, layer_idx)
        self.mlp = GlimmerMLP(cfg)
        self.input_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.post_norm_eps)

    def __call__(
        self,
        x: mx.array,
        cache: GlimmerKVCache | None = None,
        *,
        start_pos: int = 0,
    ) -> mx.array:
        residual = x
        h = self.input_layernorm(x)
        h = self.self_attn(h, cache=cache, start_pos=start_pos)
        h = self.post_attention_layernorm(h)
        h = residual + h

        residual = h
        h = self.pre_feedforward_layernorm(h)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        return residual + h


class GlimmerModel(nn.Module):
    """Native MLX Muse Glimmer 1.5 language model with optional native Metal 4 decode hook."""

    def __init__(
        self,
        config: GlimmerConfig,
        *,
        model_path: Path | None = None,
        manifest: dict[str, Any] | None = None,
        kv_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.args = config
        self.model_type = config.model_type
        self.model_path = Path(model_path) if model_path is not None else None
        self.manifest = manifest
        self.kv_mode = normalize_glimmer_kv_mode(kv_mode or default_glimmer_kv_mode())
        self._mapped_files: list[MappedWeightFile] = []
        self.embed_eps = config.rms_norm_eps
        self.tie_word_embeddings = config.tie_word_embeddings

        self.embed_tokens: Any = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers: list[GlimmerDecoderLayer] = [
            GlimmerDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head: GlimmerLinear | None = (
            None if self.tie_word_embeddings else GlimmerLinear(config.hidden_size, config.vocab_size)
        )
        self._native_engine: GlimmerNativeDecodeEngineProtocol | None = None
        self._active_kv_mode = self.kv_mode

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def n_kv_heads(self) -> int:
        return self.config.num_key_value_heads

    @property
    def native_engine(self) -> GlimmerNativeDecodeEngineProtocol | None:
        """Do not bind a variable-length E8 stream to the rectangular Metal KV ABI."""
        return None if self._active_kv_mode == "sympq_e8" else self._native_engine

    @native_engine.setter
    def native_engine(self, engine: GlimmerNativeDecodeEngineProtocol | None) -> None:
        self._native_engine = engine

    def attach_native_engine(self, engine: GlimmerNativeDecodeEngineProtocol | None) -> None:
        """Attach or replace the optional zero-copy Metal 4 decode engine."""
        if self._native_engine is not None and self._native_engine is not engine:
            try:
                self._native_engine.close()
            except Exception:
                pass
        self.native_engine = engine

    def make_cache(self, *, kv_mode: str | None = None, max_seq: int = 2048) -> GlimmerKVCache:
        """Construct a hybrid SWA-2048 + global NoPE `GlimmerKVCache` for this model."""
        cache = GlimmerKVCache(self.config, kv_mode=kv_mode or self.kv_mode, max_seq=max_seq)
        self._attach_invalidator(cache)
        return cache

    def _attach_invalidator(self, cache: GlimmerKVCache) -> None:
        engine = self._native_engine
        if engine is not None:
            invalidate = getattr(engine, "clear_dynamic_maps", None) or getattr(engine, "invalidate_cache", None)
            if invalidate is not None:
                cache.attach_native_invalidator(invalidate)

    def _embed(self, inputs: mx.array) -> mx.array:
        if hasattr(self.embed_tokens, "lookup_mlx"):
            h = self.embed_tokens.lookup_mlx(inputs)
        else:
            h = self.embed_tokens(inputs)
        # Scaleless RMSNorm on embeddings (Muse Glimmer spec; not Gemma sqrt(d) scaling).
        return mx.fast.rms_norm(h, None, self.embed_eps)

    def _project_logits(self, h: mx.array, *, prune_margin: float | None = None) -> mx.array:
        if self.tie_word_embeddings:
            if hasattr(self.embed_tokens, "as_linear"):
                out = self.embed_tokens.as_linear(h)
            else:
                out = mx.matmul(h, self.embed_tokens.weight.T)
        else:
            assert self.lm_head is not None
            out = self.lm_head(h, prune_margin=prune_margin)
        out = out * self.config.output_multiplier
        cap = self.config.final_logit_softcapping
        if cap > 0.0:
            out = mx.tanh(out / cap) * cap
        return out

    def forward_with_taps(
        self,
        inputs: mx.array,
        cache: GlimmerKVCache | None = None,
        *,
        capture_layers: Sequence[int] | None = None,
        prune_margin: float | None = None,
    ) -> tuple[mx.array, dict[int, mx.array], mx.array]:
        """Run forward pass and return `(logits, tapped_layer_inputs, final_norm_hidden)`.

        `tapped_layer_inputs[li]` captures the exact `LayerInputs` hidden tensor entering
        `layers[li]` BEFORE `input_layernorm` (for DFlash-2 context conditioning).
        """
        if inputs.ndim == 1:
            inputs = inputs[None, :]
        seq_len = int(inputs.shape[1])
        start_pos = cache.offset if cache is not None else 0
        if cache is not None:
            self._active_kv_mode = cache.kv_mode
            self._attach_invalidator(cache)
            if start_pos + seq_len > cache.global_cap:
                cache.ensure_global_capacity(start_pos + seq_len, batch_size=inputs.shape[0])
            cache.begin_step(seq_len)

        h = self._embed(inputs)
        capture_set = set(int(i) for i in capture_layers) if capture_layers else set()
        tapped: dict[int, mx.array] = {}

        for li, layer in enumerate(self.layers):
            if li in capture_set:
                tapped[li] = h
            h = layer(h, cache=cache, start_pos=start_pos)

        norm_w = self.norm.weight
        if norm_w.dtype != h.dtype:
            norm_w = norm_w.astype(h.dtype)
        h_final = mx.fast.rms_norm(h, norm_w, self.config.rms_norm_eps)
        logits = self._project_logits(h_final, prune_margin=prune_margin)

        if cache is not None:
            cache.finish_step(seq_len)
        return logits, tapped, h_final

    def __call__(
        self,
        inputs: mx.array,
        cache: GlimmerKVCache | None = None,
        *,
        capture_layers: Sequence[int] | None = None,
        return_hidden: bool = False,
        prune_margin: float | None = None,
    ) -> Any:
        logits, tapped, h_final = self.forward_with_taps(
            inputs,
            cache=cache,
            capture_layers=capture_layers,
            prune_margin=prune_margin,
        )
        if capture_layers is not None and return_hidden:
            return logits, tapped, h_final
        if capture_layers is not None:
            return logits, tapped
        if return_hidden:
            return logits, h_final
        return logits

    @staticmethod
    def sanitize(weights: dict[str, mx.array], *, language_only: bool = True) -> dict[str, mx.array]:
        """Normalize HF/VLM/MLX weight keys and strip vision tower tensors when `language_only=True`."""
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            k = _weight_key(k)
            if language_only and k.startswith(_VISION_KEY_PREFIXES):
                continue
            out[k] = v
        return out

    def load_weights_dict(
        self, weights: dict[str, mx.array], *, language_only: bool = True,
        file_backed_ptrs: dict[str, set[int]] | None = None,
    ) -> None:
        """Load a sanitized HF / MLX / fused weight dictionary into this `GlimmerModel`."""
        clean = self.sanitize(weights, language_only=language_only)
        qcfg = self.config.quantization or {}
        rates = getattr(self.config, "trellis", None) or qcfg.get("trellis") or {}
        if isinstance(rates, dict):
            rates = rates.get("modules", rates)
        rates = {_weight_key(k): value for k, value in rates.items()} if isinstance(rates, dict) else {}

        def _build_linear(prefix: str, in_f: int, out_f: int) -> GlimmerLinear | None:
            linear = _read_linear(prefix, in_f, out_f)
            if linear is not None and file_backed_ptrs and prefix in file_backed_ptrs:
                linear._file_backed_ptrs = file_backed_ptrs[prefix]
            return linear

        def _read_linear(prefix: str, in_f: int, out_f: int) -> GlimmerLinear | None:
            if f"{prefix}.trellis" in clean:
                trellis = clean[f"{prefix}.trellis"]
                entry = rates.get(prefix)
                n = entry.get("n") if isinstance(entry, dict) else entry
                return GlimmerLinear.from_stq_trellis(
                    trellis, clean[f"{prefix}.suh"], clean[f"{prefix}.svh"],
                    in_features=in_f, out_features=out_f,
                    n=trellis.shape[-1] * 2 if n is None else int(n),
                )
            if f"{prefix}.hi_codes" in clean and f"{prefix}.lo1_u32" in clean:
                hi = clean[f"{prefix}.hi_codes"]
                lo = clean[f"{prefix}.lo1_u32"]
                sc = clean[f"{prefix}.scales"]
                bi = clean.get(f"{prefix}.biases")
                r2 = clean.get(f"{prefix}.row_r2")
                if bi is not None:
                    gs = in_f // int(sc.shape[1])
                    hi_bits = int(round((int(hi.shape[1]) * 32) / in_f))
                    return GlimmerLinear.from_cert_affine(
                        hi, lo, sc, bi, bits=hi_bits + 1, group_size=gs, row_r2=r2
                    )
                book = clean.get(f"{prefix}.book")
                if book is not None:
                    cert = Cert5p1LM6(
                        rows=out_f, cols=in_f, hi5_u32=hi, lo1_u32=lo, scales=sc, row_r2=r2
                    )
                    return GlimmerLinear.from_cert5p1_lm6(cert, book)
            if f"{prefix}.sm" in clean and f"{prefix}.c4" in clean:
                eb_arr = clean.get(f"{prefix}.e_base")
                e_base = int(eb_arr.item()) if eb_arr is not None else 120
                esc = clean[f"{prefix}.esc"]
                row_ptr = clean[f"{prefix}.row_ptr"]
                n_esc = int(row_ptr[-1].item()) if row_ptr.size > 0 else 0
                mat = BF12Matrix(
                    rows=out_f,
                    cols=in_f,
                    e_base=e_base,
                    sm=clean[f"{prefix}.sm"],
                    c4=clean[f"{prefix}.c4"],
                    esc=esc,
                    row_ptr=row_ptr,
                    n_esc=n_esc,
                )
                return GlimmerLinear.from_bf12(mat)
            if f"{prefix}.weight" in clean and f"{prefix}.packed_sb" in clean and f"{prefix}.zp_lut" in clean:
                zp = ZP16Scales(packed_sb=clean[f"{prefix}.packed_sb"], zp_lut=clean[f"{prefix}.zp_lut"])
                return GlimmerLinear.from_zp16(clean[f"{prefix}.weight"], zp)
            if f"{prefix}.weight" in clean and f"{prefix}.scales" in clean and f"{prefix}.biases" in clean:
                wq = clean[f"{prefix}.weight"]
                sc = clean[f"{prefix}.scales"]
                bi = clean[f"{prefix}.biases"]
                gs = in_f // int(sc.shape[1]) if int(sc.shape[1]) > 0 else int(qcfg.get("group_size", 64))
                bits = int(round((int(wq.shape[1]) * 32) / in_f)) if wq.dtype == mx.uint32 else int(qcfg.get("bits", 4))
                return GlimmerLinear.from_affine(wq, sc, bi, bits=bits, group_size=gs)
            if f"{prefix}.weight" in clean:
                return GlimmerLinear.from_dense(clean[f"{prefix}.weight"])
            return None

        # Embeddings
        if "model.embed_tokens.weight" in clean:
            ew = clean["model.embed_tokens.weight"]
            if "model.embed_tokens.scales" in clean and "model.embed_tokens.biases" in clean:
                sc = clean["model.embed_tokens.scales"]
                bi = clean["model.embed_tokens.biases"]
                gs = self.config.hidden_size // int(sc.shape[1])
                bits = int(round((int(ew.shape[1]) * 32) / self.config.hidden_size))
                qemb = nn.QuantizedEmbedding(
                    self.config.vocab_size, self.config.hidden_size, group_size=gs, bits=bits
                )
                qemb.weight = ew
                qemb.scales = sc
                qemb.biases = bi
                self.embed_tokens = qemb
            else:
                emb = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
                emb.weight = ew
                self.embed_tokens = emb

        # Layers
        h_dim = self.config.hidden_size
        q_dim = self.config.num_attention_heads * self.config.head_dim
        kv_dim = self.config.num_key_value_heads * self.config.head_dim
        qkvg_dim = 2 * q_dim + 2 * kv_dim
        inter = self.config.intermediate_size

        for li, layer in enumerate(self.layers):
            lp = f"model.layers.{li}"
            for norm_name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                nk = f"{lp}.{norm_name}.weight"
                if nk in clean:
                    getattr(layer, norm_name).weight = clean[nk]

            ap = f"{lp}.self_attn"
            qkvg = _build_linear(f"{ap}.qkvg_proj", h_dim, qkvg_dim)
            if qkvg is not None:
                layer.self_attn.qkvg_proj = qkvg
                layer.self_attn.q_proj = None
                layer.self_attn.k_proj = None
                layer.self_attn.v_proj = None
                layer.self_attn.gate_proj = None
            else:
                for pname, out_f in (
                    ("q_proj", q_dim),
                    ("k_proj", kv_dim),
                    ("v_proj", kv_dim),
                    ("gate_proj", q_dim),
                ):
                    lin = _build_linear(f"{ap}.{pname}", h_dim, out_f)
                    if lin is not None:
                        setattr(layer.self_attn, pname, lin)
            o_lin = _build_linear(f"{ap}.o_proj", q_dim, h_dim)
            if o_lin is not None:
                layer.self_attn.o_proj = o_lin

            mp = f"{lp}.mlp"
            gu = _build_linear(f"{mp}.gate_up_proj", h_dim, 2 * inter)
            if gu is not None:
                layer.mlp.gate_up_proj = gu
                layer.mlp.gate_proj = None
                layer.mlp.up_proj = None
            else:
                for pname in ("gate_proj", "up_proj"):
                    lin = _build_linear(f"{mp}.{pname}", h_dim, inter)
                    if lin is not None:
                        setattr(layer.mlp, pname, lin)
            d_lin = _build_linear(f"{mp}.down_proj", inter, h_dim)
            if d_lin is not None:
                layer.mlp.down_proj = d_lin

        if "model.norm.weight" in clean:
            self.norm.weight = clean["model.norm.weight"]

        if not self.tie_word_embeddings:
            head_lin = _build_linear("lm_head", h_dim, self.config.vocab_size)
            if head_lin is not None:
                self.lm_head = head_lin

    def close(self) -> None:
        """Release mmap file descriptors and any attached native Metal 4 decode engine."""
        self.attach_native_engine(None)
        if hasattr(self.embed_tokens, "close"):
            try:
                self.embed_tokens.close()
            except Exception:
                pass
        if self._mapped_files:
            # Release the model's DLPack owners first. External views retain their own lifetime.
            self.layers = []
            self.embed_tokens = self.lm_head = self.norm = None
            for mapped in self._mapped_files:
                mapped.close()
            self._mapped_files.clear()


# =============================================================================
# Streaming Checkpoint / Bundle Loader
# =============================================================================


class MappedWeightFile:
    """Keep one clean mapping per shard. DLPack retains the pages for outstanding views."""

    def __init__(self, fd: int):
        self.data: np.ndarray | None = map_readonly_weights(fd, os.fstat(fd).st_size)

    def view(self, info: dict[str, Any], base: int) -> tuple[mx.array, int] | None:
        dtype = ST_STR_TO_MX.get(info["dtype"])
        lo, hi = info["data_offsets"]
        start, stop = base + lo, base + hi
        if self.data is None or dtype is None or start % 8 or hi == lo:
            return None
        shape = tuple(info["shape"])
        if lo < 0 or stop > self.data.size or hi - lo != math.prod(shape) * dtype.size:
            raise ValueError("Invalid safetensors weight extent")
        # NumPy has no native BF16. Export its bits as uint16, then reinterpret in MLX.
        span = self.data[start:stop].view(f"u{dtype.size}").reshape(shape)
        try:
            tensor = mx.from_dlpack(span, copy=False).view(dtype)
        except (BufferError, ValueError, TypeError, RuntimeError):
            return None
        return tensor, span.ctypes.data

    def close(self) -> None:
        self.data = None


def _load_weight_shards(model: GlimmerModel, paths: list[Path], language_only: bool) -> None:
    """Join tensors by layer across shard boundaries, including split STQ diagonals."""
    with ExitStack() as stack:
        groups: dict[str, dict[str, tuple[Path, str]]] = {}
        handles = {}
        for path in paths:
            fh, header, base = open_safetensors_header(path)
            stack.callback(fh.close)
            try:
                mapped = MappedWeightFile(fh.fileno()) if hasattr(mx, "from_dlpack") else None
            except (OSError, ValueError, OverflowError):
                mapped = None
            handles[path] = fh, header, base, mapped
            for raw in header:
                key = _weight_key(raw)
                if key == "__metadata__" or (language_only and key.startswith(_VISION_KEY_PREFIXES)):
                    continue
                group = key.split(".", 3)[2] if key.startswith("model.layers.") else "other"
                groups.setdefault(group, {})[key] = path, raw

        for group in groups.values():
            weights = {}
            pointers: dict[str, set[int]] = {}
            for key, (path, raw) in group.items():
                fh, header, base, mapped = handles[path]
                result = mapped.view(header[raw], base) if mapped is not None else None
                if result is None:
                    weights[key] = read_safetensors_tensor(fh, header, base, raw)
                else:
                    weights[key], ptr = result
                    pointers.setdefault(key.rpartition(".")[0], set()).add(ptr)
                    if mapped not in model._mapped_files:
                        model._mapped_files.append(mapped)
            mx.eval(weights)
            model.load_weights_dict(weights, language_only=language_only, file_backed_ptrs=pointers)


def _iter_safetensors_files(directory: Path, manifest: dict[str, Any] | None = None) -> list[Path]:
    if manifest is not None and isinstance(manifest.get("shards"), list):
        return [directory / str(rel) for rel in manifest["shards"] if (directory / str(rel)).is_file()]
    idx_path = directory / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map") or {}
        ordered = list(dict.fromkeys(wm.values()))
        files = [directory / name for name in ordered if (directory / name).is_file()]
        if files:
            return files
    return sorted(directory.glob("*.safetensors"))


def _load_tokenizer_if_present(directory: Path) -> Any:
    """Load HF/mlx_lm tokenizer when tokenizer files exist; return None for minimal synthetic bundles."""
    has_tok = any(
        (directory / f).is_file()
        for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )
    if not has_tok:
        return None
    try:
        from mlx_lm.tokenizer_utils import load_tokenizer

        return load_tokenizer(directory)
    except Exception:
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(str(directory))
        except Exception:
            return None


def load_glimmer_model(
    path: str | Path,
    *,
    kv_mode: str | None = None,
    language_only: bool = True,
    use_native_metal: bool | None = None,
) -> GlimmerModel:
    """Load a `glimmer-lamq-1` bundle or HF/MLX `muse_glimmer` directory into `GlimmerModel`."""
    directory = Path(path).expanduser()
    manifest: dict[str, Any] | None = None
    if is_glimmer_bundle(directory):
        mp = directory / GLIMMER_MANIFEST_FILE
        if not mp.is_file():
            mp = directory / "manifest.json"
        manifest = json.loads(mp.read_text(encoding="utf-8"))

    raw = manifest if manifest and "config" in manifest else json.loads((directory / "config.json").read_text())
    cfg = GlimmerConfig.from_dict(raw)
    # Older config readers omit the LayerFit per-module rate map.
    text_cfg = raw.get("config", raw.get("text_config", raw))
    if not getattr(cfg, "trellis", None):
        cfg.trellis = text_cfg.get("trellis", raw.get("trellis"))
    model = GlimmerModel(cfg, model_path=directory, manifest=manifest, kv_mode=kv_mode)
    _load_weight_shards(model, _iter_safetensors_files(directory, manifest), language_only)

    # Attach clean-mmap BF16 HotEmbed if declared in `glimmer-lamq-1` manifest.
    if manifest is not None and isinstance(manifest.get("hot_embed"), dict):
        he = manifest["hot_embed"]
        he_path = directory / str(he["file"])
        if he_path.is_file():
            model.embed_tokens = open_hot_embed(
                he_path,
                vocab_size=int(he.get("vocab_size", cfg.vocab_size)),
                hidden_size=int(he.get("hidden_size", cfg.hidden_size)),
                byte_offset=int(he.get("byte_offset", 0)),
            )

    # The native decoder binds rectangular KV arrays and checks supported formats in `can_use_native_glimmer`.
    if use_native_metal is not False and model.kv_mode != "sympq_e8":
        try:
            eng = create_glimmer_native_engine(model)
            if eng is not None:
                model.attach_native_engine(eng)
        except Exception:
            if use_native_metal is True:
                raise

    return model


def load_glimmer(
    path_or_repo: str | Path,
    *,
    kv_mode: str | None = None,
    language_only: bool = True,
    use_native_metal: bool | None = None,
) -> tuple[GlimmerModel, Any]:
    """Load `(GlimmerModel, tokenizer)` from a local directory or Hugging Face repo ID."""
    path = Path(path_or_repo).expanduser()
    if not path.exists():
        spec = str(path_or_repo)
        if spec.count("/") == 1 and not spec.startswith((".", "/", "~")):
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=spec))
        else:
            raise FileNotFoundError(f"Glimmer model path does not exist: {path_or_repo}")
    model = load_glimmer_model(
        path,
        kv_mode=kv_mode,
        language_only=language_only,
        use_native_metal=use_native_metal,
    )
    tokenizer = _load_tokenizer_if_present(path)
    return model, tokenizer


def load_glimmer_drafter(
    path_or_repo: str | Path,
    *,
    target_model: GlimmerModel | None = None,
    linear_bits: int = 6,
    codebook_bits: int | None = None,
) -> DFlash2Runner:
    """Load a DFlash-2 drafter directly via `runtime_mlx.common.dflash2.DFlash2Runner`."""
    path = Path(path_or_repo).expanduser()
    if not path.exists():
        spec = str(path_or_repo)
        if spec.count("/") == 1 and not spec.startswith((".", "/", "~")):
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=spec))
        else:
            raise FileNotFoundError(f"Glimmer drafter path does not exist: {path_or_repo}")
    # Accept either a direct DFlash-2 directory or a `glimmer-lamq-1` bundle containing `dflash2/`.
    if not (path / "config.json").is_file() and (path / "dflash2" / "config.json").is_file():
        path = path / "dflash2"
    elif (path / GLIMMER_MANIFEST_FILE).is_file() and (path / "dflash2" / "config.json").is_file():
        path = path / "dflash2"
    return DFlash2Runner.from_pretrained(
        path,
        target=target_model,
        linear_bits=linear_bits,
        codebook_bits=codebook_bits,
    )


__all__ = [
    "CenteredRMSNorm",
    "GlimmerAttention",
    "GlimmerDecoderLayer",
    "GlimmerLinear",
    "GlimmerMLP",
    "GlimmerModel",
    "GlimmerNativeDecodeEngineProtocol",
    "HotEmbedProtocol",
    "cert_affine_matmul",
    "STQLinear",
    "derive_stq_dims",
    "stq_pair1_dequant",
    "stq_pair1_matmul",
    "encode_cert_affine_bitplanes",
    "encode_stq_pair1",
    "fwht128_mlx",
    "load_glimmer",
    "load_glimmer_drafter",
    "load_glimmer_model",
    "open_hot_embed",
    "pack_u32_bits_np",
    "unpack_u32_bits_mx",
]
