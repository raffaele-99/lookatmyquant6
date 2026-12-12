"""2-layer 4-bit `nvfp4r` Eagle-3 speculative drafter for Qwen4 on Apple Silicon MLX."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import mlx.core as mx
import mlx.nn as nn

from ..common.repack import repack_nvfp4r_to_mlx_q4 as _repack_nvfp4r_to_mlx_q4
from .cache import Qwen4DrafterCacheMLX
from .linear import PackedQwen4LinearMLX


def _drafter_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Lower-right causal attention for a chunk appended after any length of prefix."""
    b, heads, length, dim = q.shape
    end = k.shape[2]
    if length == 1 or end <= 2048:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if length > 1 else None)
    if mx.default_device() == mx.gpu:
        try:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal", force_fused=True)
        except ValueError as exc:
            if "no fused kernel" not in str(exc):
                raise

    # CPU and head sizes without a Metal flash-attention kernel. Merge key tiles
    # with online softmax so even the fallback has bounded score storage.
    kv_heads = k.shape[1]
    reps = heads // kv_heads
    outputs = []
    for i in range(0, length, 64):
        n = min(64, length - i)
        qt = q[:, :, i : i + n].astype(mx.float32).reshape(b, kv_heads, reps * n, dim)
        positions = mx.arange(end - length + i, end - length + i + n)[:, None]
        stop = end - length + i + n
        maximum = mx.full((b, kv_heads, reps * n, 1), -mx.inf)
        denom = mx.zeros_like(maximum)
        total = mx.zeros_like(qt)
        for j in range(0, stop, 2048):
            hi = min(j + 2048, stop)
            kt, vt = k[:, :, j:hi].astype(mx.float32), v[:, :, j:hi].astype(mx.float32)
            scores = (qt @ kt.swapaxes(-1, -2) * scale).reshape(b, kv_heads, reps, n, hi - j)
            scores = mx.where(mx.arange(j, hi) <= positions, scores, -mx.inf).reshape(b, kv_heads, reps * n, hi - j)
            m = mx.maximum(maximum, mx.max(scores, axis=-1, keepdims=True))
            rescale = mx.exp(maximum - m)
            weights = mx.exp(scores - m)
            total = total * rescale + weights @ vt
            denom = denom * rescale + mx.sum(weights, axis=-1, keepdims=True)
            maximum = m
            mx.eval(total, denom, maximum)
        outputs.append((total / denom).reshape(b, heads, n, dim).astype(q.dtype))
    return mx.concatenate(outputs, axis=2)


class Qwen4DrafterMLX:
    """51.9 MB 4-bit `nvfp4r` 2-layer Eagle-3 speculative drafter on Apple Silicon MLX."""

    needs_wide_hidden = False
    default_draft_steps = 2

    def __init__(self, drafter_dir: str | Path):
        p = Path(drafter_dir)
        self.packed_dir = p
        self._prefix_identity = uuid4().hex
        self.cfg = json.loads((p / "config.json").read_text())
        self.d_model = int(self.cfg["d_model"])
        self.n_heads = int(self.cfg["n_heads"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(self.cfg["n_layers"])
        st = mx.load(str(p / "drafter_4bit.safetensors"))
        use_fast_q4 = self.d_model >= 512 and (self.d_model % 64) == 0

        def _mk(nm: str):
            info = self.cfg["linears"][nm]
            td = {k[len(nm) + 1 :]: v for k, v in st.items() if k.startswith(nm + ".")}
            lin = PackedQwen4LinearMLX("nvfp4r", tuple(info["shape"]), td, {})
            if use_fast_q4 and (lin.n % 64) == 0:
                wq, sc, bi = _repack_nvfp4r_to_mlx_q4(lin)
                return lambda x, _wq=wq, _sc=sc, _bi=bi: mx.quantized_matmul(
                    x, _wq, _sc, _bi, transpose=True, group_size=64, bits=4
                )
            return lin

        self.fc_fuse = _mk("fc_fuse")
        self.norm_out = st["norm_out.weight"].astype(mx.bfloat16)
        self.blocks = []
        for i in range(self.n_layers):
            bp = f"blocks.{i}"
            self.blocks.append({
                "norm1": st[f"{bp}.norm1.weight"].astype(mx.bfloat16),
                "q_proj": _mk(f"{bp}.q_proj"),
                "k_proj": _mk(f"{bp}.k_proj"),
                "v_proj": _mk(f"{bp}.v_proj"),
                "o_proj": _mk(f"{bp}.o_proj"),
                "norm2": st[f"{bp}.norm2.weight"].astype(mx.bfloat16),
                "gate_proj": _mk(f"{bp}.gate_proj"),
                "up_proj": _mk(f"{bp}.up_proj"),
                "down_proj": _mk(f"{bp}.down_proj"),
            })

    def make_cache(self, max_seq: int = 2048) -> Qwen4DrafterCacheMLX:
        return Qwen4DrafterCacheMLX(self.n_layers, self.n_kv_heads, self.head_dim, max_seq=max_seq)

    @staticmethod
    @mx.compile
    def _rms(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype) * w

    def step(
        self,
        tok_emb: mx.array,
        h_prev: mx.array,
        kv_cache: Qwen4DrafterCacheMLX | None = None,
    ) -> mx.array:
        x = self.fc_fuse(mx.concatenate([tok_emb, h_prev], axis=-1))
        B, T, D = x.shape
        scale = self.head_dim**-0.5
        if kv_cache is not None:
            pos = kv_cache.seen
            end = pos + T
            kv_cache.ensure_capacity(end, batch_size=B)
        for bi, blk in enumerate(self.blocks):
            u = self._rms(x, blk["norm1"])
            q = blk["q_proj"](u).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = blk["k_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = blk["v_proj"](u).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            if kv_cache is not None:
                kv_cache.k[bi][:, :, pos:end, :] = k
                kv_cache.v[bi][:, :, pos:end, :] = v
                k_all = kv_cache.k[bi][:, :, :end, :]
                v_all = kv_cache.v[bi][:, :, :end, :]
            else:
                k_all, v_all = k, v
            att = _drafter_attention(q, k_all, v_all, scale)
            att = att.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + blk["o_proj"](att)
            m = self._rms(x, blk["norm2"])
            x = x + blk["down_proj"](nn.silu(blk["gate_proj"](m)) * blk["up_proj"](m))
        if kv_cache is not None:
            kv_cache.seen = end
        return self._rms(x, self.norm_out)


__all__ = ["Qwen4DrafterMLX", "_drafter_attention"]
