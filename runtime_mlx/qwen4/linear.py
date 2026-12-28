"""Packed dense projections, fused `DenseStage`, token embeddings, and 248K `lm_head` for Qwen4 MLX."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.format_metadata import CUSTOM_RTR_FORMATS
from .codec import (
    PERIODIC_RTR_KSEQ,
    decode_trellis_np,
    fwht_pow2_np,
    is_rtr_fmt,
    unpack_lm_codes_np,
)
from .embedding import StreamingEmbedding

from .. import lamq as L
from ..common.dense_stage import DenseStage, _has_mpp, _u32
from ..common.metal_ops import (
    HIGH_RAM_BYTES as _QWEN4_HIGH_RAM_BYTES,
    apple_silicon_memory_bytes,
    is_high_ram_mac,
)
from ..common.repack import (
    nvfp4_luts_mx as _nvfp4_luts_mx,
    repacked_matmul,
    rot_apply_vec as _rot_apply_vec,
    u32_view as _u32_view,
)
from ..common.trellis_dense import trellis_dense_matmul
from ..common.weight_codecs import BF12Matrix, bf12_exact_matmul, encode_bf12_exact
from .kernels import _q4_rht2048_multi_k
from .ops import _block16_rht_in_mx, _dense_linear, _projection_rows


def _qwen4_bf12_swift_enabled() -> bool:
    """Resolve whether large BF16 overlay projections pack into bit-exact `BF12-Exact` (-24.9% RAM)."""
    raw = os.environ.get("LAMQ_QWEN4_BF12", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return mx.default_device() == mx.gpu
    return mx.default_device() == mx.gpu and 0 < apple_silicon_memory_bytes() < _QWEN4_HIGH_RAM_BYTES


def _maybe_encode_bf12_dense(w: mx.array) -> BF12Matrix | None:
    """Pack a large BF16 dense weight matrix into `0.00e+00` bit-exact `BF12Matrix`."""
    if (
        not _qwen4_bf12_swift_enabled()
        or w.dtype != mx.bfloat16
        or w.ndim != 2
        or int(w.shape[0]) * int(w.shape[1]) < 4_000_000
        or (int(w.shape[1]) % 512) != 0
    ):
        return None
    return encode_bf12_exact(w)

_FAST_DENSE_FMTS = {*PERIODIC_RTR_KSEQ, "lm5", "lm6", "lm8"}


def _can_use_dense_stage_mx(fmt: str, n: int) -> bool:
    return (fmt in _FAST_DENSE_FMTS) and (n >= 256) and ((n % 256) == 0)


def _dense_stage_item(fmt: str, m: int, tensors: dict[str, Any], luts: dict[str, mx.array]) -> dict[str, Any]:
    item: dict[str, Any] = {"fmt": fmt, "m": m, "codes": tensors["codes"], "scales": tensors["scales"]}
    if fmt in ("lm5", "lm6", "lm8"):
        item["levels"] = tensors.get("lut", luts.get(fmt))
    elif "lut" in tensors:
        item["lut"] = tensors["lut"]
    return item


class _Qwen4DenseStage(DenseStage):
    """`DenseStage` subclass with optional `LAMQ_QWEN4_FAST_T4=0` short-T padding toggle."""

    def __init__(self, items, n: int, fast_luts: dict[str, mx.array]):
        super().__init__(items, n, fast_luts)
        self._pad_short_t = os.environ.get("LAMQ_QWEN4_FAST_T4", "1") == "0"

    def matmul_rotated_f16(self, x_rot_f16: mx.array, T: int, W_cached: mx.array | None = None) -> mx.array:
        # On Apple Silicon, padding T=2..8 to 16 wastes up to 4x work during MTP verification.
        if 1 < T <= 8 and self._pad_short_t:
            pad = [(0, 0)] * x_rot_f16.ndim
            pad[-2] = (0, 16 - T)
            return super().matmul_rotated_f16(mx.pad(x_rot_f16, pad), 16, W_cached)[:T]
        return super().matmul_rotated_f16(x_rot_f16, T, W_cached)


def _packed_matvec_mx(
    x: mx.array,
    fmt: str,
    codes: mx.array,
    scales: mx.array | None,
    lut: mx.array | None,
    m: int,
    n: int,
    s_in: mx.array | None = None,
    s_out: mx.array | None = None,
    block_scales: mx.array | None = None,
    outer: mx.array | None = None,
    s_blk: mx.array | None = None,
    pre_rotated: bool = False,
    dense_stage: DenseStage | None = None,
) -> mx.array:
    """Compute `x[..., n] @ W[m, n].T` on Apple Silicon Metal using `DenseStage` or `lamq` kernels."""
    orig = x.shape[:-1]
    x2 = x.reshape(-1, n)
    T = x2.shape[0]
    dt = x.dtype

    if fmt == "fp16":
        w = codes if codes.dtype == dt else codes.astype(dt)
        return _dense_linear(x2, w).reshape(*orig, m)

    if fmt == "nvfp4r":
        e2m1, e4m3, _ = _nvfp4_luts_mx()
        xr = _block16_rht_in_mx(x2, s_blk)
        c = codes.astype(mx.uint32)
        lo = e2m1[c & 0xF]
        hi = e2m1[c >> 4]
        vals = mx.stack([lo, hi], axis=-1).reshape(m, n // 16, 16)
        bs = e4m3[block_scales.astype(mx.uint32)]
        W = (vals * bs[..., None]).reshape(m, n) * outer.astype(mx.float32).reshape(1, 1)
        return _dense_linear(xr, W).astype(dt).reshape(*orig, m)

    xr = x2 if pre_rotated else _rot_apply_vec(x2, s_in, transpose=False)
    if dense_stage is not None:
        y = dense_stage.matmul_rotated_f16(xr.astype(mx.float16), T)
    elif fmt in CUSTOM_RTR_FORMATS:
        y = trellis_dense_matmul(
            xr.astype(mx.float32), _u32_view(codes, m), scales.astype(mx.float16), lut.astype(mx.float16),
            m, n, k=fmt, g=1, lut_entries=4096, hash_mult=0,
        )
    else:
        cw = _u32_view(codes, m)
        sc = scales.astype(mx.float16)
        # Keep the decoded weights and dot-product precision identical when
        # routing sends different numbers of tokens to an expert in each chunk.
        trellis = is_rtr_fmt(fmt)
        bits = PERIODIC_RTR_KSEQ[fmt][0] if trellis else int(fmt[2:])
        gemm = L.tr_gemm_few if trellis else L.lm_gemm_few
        xr = xr.astype(mx.float16)
        tiles = [gemm(xr[i : i + L.GEMM_MAX_T], cw, lut, sc, m, n, bits)
                 for i in range(0, T, L.GEMM_MAX_T)]
        y = tiles[0] if len(tiles) == 1 else mx.concatenate(tiles)

    if s_out is not None:
        y = _rot_apply_vec(y, s_out, transpose=True)
    return y.astype(dt).reshape(*orig, m)


class PackedQwen4LinearMLX:
    """Single packed Qwen4 dense linear (`fp16`, `lm*`, `rtr*`, or `nvfp4r`) with optional LoRA/row scale."""

    def __init__(
        self,
        fmt: str,
        shape: tuple[int, int],
        tensors: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array] | None = None,
        lora_A: mx.array | None = None,
        lora_B: mx.array | None = None,
        row_scale: mx.array | None = None,
        *,
        build_stage: bool = True,
    ):
        self.fmt = fmt
        self.m, self.n = int(shape[0]), int(shape[1])
        self.lut = tensors.get("lut", luts.get(fmt))
        self.codes = tensors["dense" if fmt == "fp16" else "codes"]
        self.scales = tensors.get("scales")
        self.s_in = tensors.get("s_in")
        self.s_out = tensors.get("s_out")
        self.block_scales = tensors.get("block_scales")
        self.outer = tensors.get("outer")
        self.s_blk = tensors.get("s_blk")
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.row_scale = row_scale

        self._bf12: BF12Matrix | None = None
        self._stage: DenseStage | None = None
        self._fast_luts = fast_luts
        self._stage_item = _dense_stage_item(fmt, self.m, tensors, luts) if _can_use_dense_stage_mx(fmt, self.n) else None
        if build_stage:
            self._ensure_stage()

    def try_pack_bf12(self) -> bool:
        """Pack a large dense BF16 projection (`--swift`) into bit-exact `BF12-Exact` to save 24.9% RAM."""
        if self.fmt != "fp16" or self._bf12 is not None or self.codes is None:
            return False
        mat = _maybe_encode_bf12_dense(self.codes)
        if mat is None:
            return False
        self._bf12 = mat
        self.codes = None
        return True

    def _ensure_stage(self) -> None:
        if self._stage is None and self._fast_luts is not None and self._stage_item is not None:
            self._stage = _Qwen4DenseStage([self._stage_item], self.n, self._fast_luts)
            self._use_stage_storage(self._stage.codes, self._stage.scales)

    def _use_stage_storage(self, padded_codes: mx.array, scales: mx.array) -> None:
        # Keep individual projection and Q8 repack entry points usable as views
        # of the owning stage. DenseStage appends four read-ahead words.
        words = padded_codes[:-4].reshape(self.m, -1)
        self.codes = words.view(mx.uint8) if self.codes.dtype == mx.uint8 else words
        self.scales = scales
        self._stage_item.update(codes=self.codes, scales=scales)
        if self._stage is not None:
            self._stage.codes = padded_codes
            self._stage.scales = scales

    def _post(self, y: mx.array, x: mx.array) -> mx.array:
        if self.row_scale is not None:
            y = (y.astype(mx.float32) * self.row_scale.astype(mx.float32)).astype(x.dtype)
        if self.lora_A is not None and self.lora_B is not None:
            dx = _dense_linear(x.astype(mx.float32), self.lora_A.astype(mx.float32))
            y = y + _dense_linear(dx, self.lora_B.astype(mx.float32)).astype(x.dtype)
        return y

    def __call__(self, x: mx.array) -> mx.array:
        if self._bf12 is not None:
            orig = x.shape[:-1]
            x2 = x.reshape(-1, self.n)
            y = bf12_exact_matmul(x2, self._bf12).astype(x.dtype).reshape(*orig, self.m)
            return self._post(y, x)
        y = _packed_matvec_mx(
            x, self.fmt, self.codes, self.scales, self.lut, self.m, self.n,
            s_in=self.s_in, s_out=self.s_out,
            block_scales=self.block_scales, outer=self.outer, s_blk=self.s_blk,
            dense_stage=self._stage,
        )
        return self._post(y, x)


def _make_packed_linear(
    layer_idx: int,
    sub: str,
    layer_tensors: dict[str, mx.array],
    layer_meta: dict[str, Any],
    steering: dict[str, mx.array],
    luts: dict[str, mx.array],
    fast_luts: dict[str, mx.array],
    *,
    build_stage: bool = True,
) -> PackedQwen4LinearMLX:
    """Instantiate one packed linear from `layer_tensors` / `layer_meta` / `steering`."""
    info = layer_meta["linears"][sub]
    prefix = f"lin.{sub}."
    td = {k[len(prefix) :]: v for k, v in layer_tensors.items() if k.startswith(prefix)}
    return PackedQwen4LinearMLX(
        info["fmt"],
        tuple(info["shape"]),
        td,
        luts,
        fast_luts=fast_luts,
        lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
        lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
        row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
        build_stage=build_stage,
    )


class FusedDenseStageMLX:
    """Fuses 2+ `PackedQwen4LinearMLX` modules sharing identical input width `n` into ONE Metal 4 `DenseStage` launch."""

    def __init__(self, linears: list[PackedQwen4LinearMLX], fast_luts: dict[str, mx.array]):
        self.linears = linears
        self.n = linears[0].n
        self.can_fuse = (
            len(linears) >= 2
            and all(lin._stage_item is not None and lin.n == self.n for lin in linears)
        )
        if self.can_fuse:
            items = [lin._stage_item for lin in linears]
            self.stage = _Qwen4DenseStage(items, self.n, fast_luts)
            word = 0
            for lin, (lo, hi) in zip(linears, self.stage.slices):
                n_words = lin.codes.size // 4 if lin.codes.dtype == mx.uint8 else lin.codes.size
                lin._use_stage_storage(self.stage.codes[word : word + n_words + 4], self.stage.scales[lo:hi])
                word += n_words
            self.s_in_stack = mx.stack([lin.s_in.astype(mx.float32) for lin in linears], axis=0)  # [n_mats, n]
            self.all_same_m_rot = (len({lin.m for lin in linears}) == 1) and all(lin.s_out is not None for lin in linears)
            self.s_out_stack = mx.stack([lin.s_out.astype(mx.float32) for lin in linears], axis=0) if self.all_same_m_rot else None
            mx.eval(self.s_in_stack)
            if self.s_out_stack is not None:
                mx.eval(self.s_out_stack)
        else:
            for lin in linears:
                lin._ensure_stage()
            self.stage = None
            self.s_in_stack = None
            self.all_same_m_rot = False
            self.s_out_stack = None

    def __call__(self, x: mx.array) -> list[mx.array]:
        if not self.can_fuse:
            return [lin(x) for lin in self.linears]
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.n)
        T = x2.shape[0]
        nm = len(self.linears)
        # Note: L.rot_apply indexes signs by (v % srows), so tile [T, nm, n] -> rot -> transpose [nm, T, n]
        x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.n))
        xr = _rot_apply_vec(x_tnm, self.s_in_stack, transpose=False).transpose(1, 0, 2).astype(mx.float16)
        if self.all_same_m_rot:
            m0 = self.linears[0].m
            y_all = self.stage.matmul_rotated_f16(xr, T)  # [T, nm * m0]
            yr = _rot_apply_vec(y_all.reshape(T, nm, m0), self.s_out_stack, transpose=True)
            return [lin._post(yr[:, idx, :].astype(x.dtype).reshape(*orig, m0), x) for idx, lin in enumerate(self.linears)]
        parts = self.stage.matmul_rotated_f16_parts(xr, T, out_dtype=mx.float32)
        outs = []
        for p, lin in zip(parts, self.linears):
            if lin.s_out is not None:
                p = _rot_apply_vec(p, lin.s_out, transpose=True)
            outs.append(lin._post(p.astype(x.dtype).reshape(*orig, lin.m), x))
        return outs


def default_qwen4_prefill_chunk(*, pending_bytes: int = 0, split: bool = False) -> int:
    """Choose a prompt chunk after reserving space for the requested context."""
    mem = apple_silicon_memory_bytes()
    if mem >= 24 << 30:
        working_set = int(mx.device_info().get("max_recommended_working_set_size", 0))
        if working_set and _has_mpp():
            available = working_set - mx.get_active_memory() - pending_bytes
            if split:
                # The host cache and in-flight cold batches are outside MLX.
                available -= 512 << 20
            if not split and available >= 3584 << 20:
                return 2048
            if available >= 2 << 30:
                return 1024
            if available >= 1280 << 20:
                return 512
            return 256
    return _projection_rows(mem)


def _default_qwen4_gpu_embed(gpu_resident: bool | None = None) -> bool:
    """Resolve whether Qwen4 BF16 embeddings stay GPU-resident (auto: >=28 GB unified memory)."""
    if gpu_resident is not None:
        return bool(gpu_resident)
    env = os.environ.get("LAMQ_QWEN4_GPU_EMBED")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no", "off")
    return is_high_ram_mac(_QWEN4_HIGH_RAM_BYTES)


class PackedQwen4EmbedMLX:
    """Input token embedding; defaults to GPU-resident BF16 on >=32 GB Macs and SSD-streamed on <=24 GB Macs."""

    def __init__(self, packed_dir: Path, luts_np: dict[str, np.ndarray], *, gpu_resident: bool | None = None):
        self.meta = json.loads((packed_dir / "embed_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        path = packed_dir / "embed_packed.safetensors"
        self._gpu_dense: mx.array | None = None
        self._gpu_rows: mx.array | None = None
        self._stream = StreamingEmbedding.open_if_dense(path, self.meta)
        if self._stream is not None:
            if _default_qwen4_gpu_embed(gpu_resident):
                st = mx.load(str(path))
                bucket = int(self.meta["buckets"][0].get("bucket", 0))
                self._gpu_dense = st[f"b{bucket}.dense"].astype(mx.bfloat16)
                if self._stream.local_rows is not None:
                    self._gpu_rows = mx.array(self._stream.local_rows, dtype=mx.int32)
                mx.eval(self._gpu_dense)
                self._stream.close()
                self._stream = None
            return
        st = mx.load(str(path))
        self.row_to_bucket = np.array(st["row_to_bucket"], dtype=np.uint8)
        self.row_to_local = np.array(st["row_to_local"], dtype=np.int32)
        self.buckets: list[dict[str, Any]] = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            d: dict[str, Any] = {"fmt": fmt}
            if fmt == "fp16":
                d["dense"] = np.array(st[f"b{kb}.dense"].astype(mx.float32), dtype=np.float32)
            else:
                d["codes"] = np.array(st[f"b{kb}.codes"])
                d["scales"] = np.array(st[f"b{kb}.scales"].astype(mx.float16), dtype=np.float16)
                d["s_in"] = np.array(st[f"b{kb}.s_in"], dtype=np.float32)
                key = f"b{kb}.lut"
                d["lut"] = np.array(st[key], dtype=np.float32) if key in st else luts_np[fmt]
            self.buckets.append(d)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()

    def lookup_gpu(self, ids_mx: mx.array) -> mx.array:
        """Pure-GPU gather when dense 16-bit embeddings are resident in unified memory."""
        assert self._gpu_dense is not None
        if self._gpu_rows is not None:
            ids_mx = self._gpu_rows[ids_mx]
        return self._gpu_dense[ids_mx]

    def lookup(self, ids_np: np.ndarray | mx.array) -> mx.array:
        """Decode rows, preserving the stored precision of dense 16-bit embeddings."""
        if self._gpu_dense is not None:
            ids_mx = ids_np if isinstance(ids_np, mx.array) else mx.array(np.asarray(ids_np, dtype=np.int32), dtype=mx.int32)
            return self.lookup_gpu(ids_mx)
        ids_np = np.asarray(ids_np)
        if self._stream is not None:
            return mx.array(self._stream.lookup(ids_np))
        flat = ids_np.reshape(-1)
        out_np = np.empty((len(flat), self.D), dtype=np.float32)
        b_ids = self.row_to_bucket[flat]
        locs = self.row_to_local[flat]
        for kb in np.unique(b_ids):
            mask = b_ids == kb
            pos = np.flatnonzero(mask)
            loc = locs[mask]
            bk = self.buckets[int(kb)]
            fmt = bk["fmt"]
            if fmt == "fp16":
                rows = bk["dense"][loc]
            else:
                c = bk["codes"][loc]
                s = bk["scales"][loc]
                if is_rtr_fmt(fmt):
                    Q = decode_trellis_np(c, s, bk["lut"], self.D, fmt)
                else:
                    idx = unpack_lm_codes_np(c, self.D, int(fmt[2:]))
                    Q = bk["lut"][idx] * s.astype(np.float32)[:, None]
                rows = fwht_pow2_np(Q) * bk["s_in"][None, :]
            out_np[pos] = rows
        return mx.array(out_np, dtype=mx.bfloat16).reshape(*ids_np.shape, self.D)

    def lookup_np(self, ids_np: np.ndarray) -> mx.array:
        """Return BF16 model activations `[..., D]`."""
        if self._stream is not None:
            bits = mx.array(self._stream.lookup_bits(np.asarray(ids_np)))
            if self._stream.dtype == "BF16":
                return bits.view(mx.bfloat16)
            return bits.view(mx.float16).astype(mx.bfloat16)
        return self.lookup(ids_np).astype(mx.bfloat16)

    def __call__(self, input_ids: mx.array) -> mx.array:
        return self.lookup_np(np.array(input_ids, dtype=np.int64))


_Q4_CERT4P1_REPACK_K = None
_Q4_CERT4P1_FULL_K = None


def _get_cert4p1_repack_kernel():
    global _Q4_CERT4P1_REPACK_K
    if _Q4_CERT4P1_REPACK_K is None:
        _Q4_CERT4P1_REPACK_K = mx.fast.metal_kernel(
            name="q4_cert4p1_repack_lm5_2048",
            input_names=["codes_u32", "scales_f16", "lut32_f16", "n_rows_u"],
            output_names=["hi4_u32", "lo1_u32", "r2_f16"],
            source="""
                uint row = threadgroup_position_in_grid.x;
                uint g   = thread_position_in_threadgroup.x; // 0..63 (each handles 32 cols = 5 uint32s)
                if (row >= n_rows_u[0]) return;
                threadgroup float tg_lut[32];
                threadgroup float tg_mid[16];
                if (g < 32u) tg_lut[g] = (float)lut32_f16[g];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Bound the actual FP16 midpoint used by both native tail filters.
                if (g < 16u) tg_mid[g] = (float)(half)(0.5f * (tg_lut[g * 2u] + tg_lut[g * 2u + 1u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const device uint* p = codes_u32 + (ulong)row * 320ul + (ulong)g * 5ul;
                uint w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                uint c[32] = {
                    w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u,
                    (w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u,
                    (w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u,
                    ((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u,
                    (w2 >> 16u) & 31u, (w2 >> 21u) & 31u, (w2 >> 26u) & 31u, ((w2 >> 31u) | (w3 << 1u)) & 31u,
                    (w3 >> 4u) & 31u, (w3 >> 9u) & 31u, (w3 >> 14u) & 31u, (w3 >> 19u) & 31u,
                    (w3 >> 24u) & 31u, ((w3 >> 29u) | (w4 << 3u)) & 31u, (w4 >> 2u) & 31u, (w4 >> 7u) & 31u,
                    (w4 >> 12u) & 31u, (w4 >> 17u) & 31u, (w4 >> 22u) & 31u, (w4 >> 27u) & 31u
                };
                uint lo = 0u;
                float2 sq = float2(0.0f);
                device uint* dst_hi = hi4_u32 + (ulong)row * 256ul + (ulong)g * 4ul;
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    uint h_word = 0u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        uint idx = q * 8u + i;
                        uint v = c[idx];
                        uint h4 = v >> 1u;
                        h_word |= (h4 << (i * 4u));
                        lo |= ((v & 1u) << idx);
                        const float2 terms(tg_lut[v] - tg_mid[h4], tg_mid[h4]);
                        sq = fma(terms, terms, sq);
                    }
                    dst_hi[q] = h_word;
                }
                lo1_u32[(ulong)row * 64ul + g] = lo;
                float2 s_sg = simd_sum(sq);
                threadgroup float2 red[2];
                if ((g & 31u) == 0u) red[g >> 5u] = s_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (g == 0u) {
                    // Bound the difference between two FP32 dot products.
                    // Each 2048-term sum has relative error below 0.00013
                    // times the sum of absolute products. Allow for both
                    // sums even when the midpoint residual is zero.
                    const float2 norms = sqrt(red[0] + red[1]);
                    const float radius = (1.002f * norms.x + 0.00026f * norms.y) * abs((float)scales_f16[row]);
                    half bound = half(radius);
                    if (float(bound) < radius) bound = as_type<half>(ushort(as_type<ushort>(bound) + 1u));
                    r2_f16[row] = bound;
                }
            """,
        )
    return _Q4_CERT4P1_REPACK_K


def _get_cert4p1_full_kernel():
    global _Q4_CERT4P1_FULL_K
    if _Q4_CERT4P1_FULL_K is None:
        _Q4_CERT4P1_FULL_K = mx.fast.metal_kernel(
            name="q4_cert4p1_full_2048_f32",
            input_names=["x_rot_f16", "hi4_u32", "lo1_u32", "scales_f16", "lut32_f16", "mat_ends_u", "meta_u"],
            output_names=["y_f32"],
            source="""
                // Grid: (total_rows / 4, T, 1), TG: (128, 1, 1) -> 4 SGs, 1 row/SG, 64 cols/lane!
                uint tid = thread_position_in_threadgroup.x;
                uint sg = tid >> 5u;
                uint lane = tid & 31u;
                uint row = threadgroup_position_in_grid.x * 4u + sg;
                uint t = threadgroup_position_in_grid.y;
                uint M = meta_u[0];
                uint T = meta_u[1];
                uint n_mats = meta_u[2];
                threadgroup float tg_lut[32];
                if (tid < 32u) tg_lut[tid] = (float)lut32_f16[tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (row >= M || t >= T) return;
                uint mi = 0u;
                while (mi + 1u < n_mats && row >= mat_ends_u[mi]) mi++;
                const device half4* xp = (const device half4*)(x_rot_f16 + ((ulong)mi * T + t) * 2048ul + lane * 64u);
                const device uint4* hp = (const device uint4*)(hi4_u32 + (ulong)row * 256ul) + lane * 2u;
                const uint2 lo = ((const device uint2*)(lo1_u32 + (ulong)row * 64ul))[lane];
                const uint4 ha = hp[0], hb = hp[1];
                const uint hw[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
                float4 acc = float4(0.0f);
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    uint h = hw[w];
                    uint lb = (w < 4u) ? (lo.x >> (w * 8u)) : (lo.y >> ((w - 4u) * 8u));
                    float4 w0 = float4(
                        tg_lut[((h & 15u) << 1u) | (lb & 1u)],
                        tg_lut[(((h >> 4u) & 15u) << 1u) | ((lb >> 1u) & 1u)],
                        tg_lut[(((h >> 8u) & 15u) << 1u) | ((lb >> 2u) & 1u)],
                        tg_lut[(((h >> 12u) & 15u) << 1u) | ((lb >> 3u) & 1u)]
                    );
                    float4 w1 = float4(
                        tg_lut[(((h >> 16u) & 15u) << 1u) | ((lb >> 4u) & 1u)],
                        tg_lut[(((h >> 20u) & 15u) << 1u) | ((lb >> 5u) & 1u)],
                        tg_lut[(((h >> 24u) & 15u) << 1u) | ((lb >> 6u) & 1u)],
                        tg_lut[(((h >> 28u) & 15u) << 1u) | ((lb >> 7u) & 1u)]
                    );
                    acc = fma(float4(xp[w * 2u + 0u]), w0, acc);
                    acc = fma(float4(xp[w * 2u + 1u]), w1, acc);
                }
                float res = simd_sum((acc.x + acc.y) + (acc.z + acc.w)) * (float)scales_f16[row];
                if (lane == 0u) y_f32[(ulong)t * M + row] = res;
            """,
        )
    return _Q4_CERT4P1_FULL_K


class Cert4p1TailMLX:
    """In-place 4+1 bitplane split of Qwen4 `lm5` tail buckets (`b7..b11`, 239,852 rows, 0 B extra weight RAM)."""

    def __init__(
        self,
        tail_buckets: list[dict[str, Any]],
        lut_lm5: mx.array,
        full_order: np.ndarray,
        prefix_rows: int,
    ):
        self.n_mats = len(tail_buckets)
        self.mat_rows = [int(b["m"]) for b in tail_buckets]
        self.total_rows = int(sum(self.mat_rows))
        self.prefix_rows = int(prefix_rows)
        self.lut32 = mx.contiguous(lut_lm5.reshape(-1).astype(mx.float16))
        self.s_in = mx.contiguous(mx.stack([b["s_in"].astype(mx.float32) for b in tail_buckets], axis=0))
        self.scales = mx.contiguous(mx.concatenate([b["scales"].astype(mx.float16).reshape(-1) for b in tail_buckets], axis=0))

        # Repack each tail bucket on GPU and immediately release its original 5-bit `codes` -> 0 B net extra weight RAM!
        repack_k = _get_cert4p1_repack_kernel()
        hi_parts, lo_parts, r2_parts = [], [], []
        for b in tail_buckets:
            m_b = int(b["m"])
            cw = _u32_view(b["codes"], m_b).reshape(-1)
            sc = b["scales"].astype(mx.float16).reshape(-1)
            hi_b, lo_b, r2_b = repack_k(
                inputs=[cw, sc, self.lut32, _u32(m_b)],
                grid=(m_b * 64, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(m_b, 256), (m_b, 64), (m_b,)],
                output_dtypes=[mx.uint32, mx.uint32, mx.float16],
            )
            mx.eval(hi_b, lo_b, r2_b)
            for key in ("codes", "scales", "s_in", "lut"):
                b.pop(key, None)
            hi_parts.append(hi_b)
            lo_parts.append(lo_b)
            r2_parts.append(r2_b)
        self.hi4 = mx.contiguous(mx.concatenate(hi_parts, axis=0))
        self.lo1 = mx.contiguous(mx.concatenate(lo_parts, axis=0))
        self.r2_norm = mx.contiguous(mx.concatenate(r2_parts, axis=0))
        del hi_parts, lo_parts, r2_parts

        ends = np.cumsum(self.mat_rows, dtype=np.uint32)
        self.mat_ends = mx.array(ends, dtype=mx.uint32)
        self.top_to_vocab = mx.array(full_order[:prefix_rows].astype(np.int32), dtype=mx.int32)
        self.tail_to_vocab = mx.array(full_order[prefix_rows:].astype(np.int32), dtype=mx.int32)

        # O(1) CPU-only vocab_id -> (tail_row, mat_idx) tables (0 B GPU weight RAM) for prompt-active MTP DraftHead.
        v_tot = int(full_order.size)
        self.vocab_to_tail_row = np.full(v_tot, -1, dtype=np.int32)
        self.vocab_to_tail_mat = np.full(v_tot, 0xFF, dtype=np.uint8)
        tail_order = full_order[prefix_rows:]
        if tail_order.size > 0:
            self.vocab_to_tail_row[tail_order] = np.arange(self.total_rows, dtype=np.int32)
            row_off = 0
            for mi, m_b in enumerate(self.mat_rows):
                self.vocab_to_tail_mat[tail_order[row_off : row_off + m_b]] = np.uint8(mi)
                row_off += m_b

        mx.eval(self.lut32, self.s_in, self.scales, self.hi4, self.lo1, self.r2_norm, self.mat_ends, self.top_to_vocab, self.tail_to_vocab)

    def lookup_tail_entry(self, tok_id: int, *, min_mat: int = 0) -> tuple[int, int] | None:
        """O(1) lookup returning `(tail_row, mat_idx)` if `tok_id` is in tail buckets `>= min_mat`, else `None`."""
        tid = int(tok_id)
        if tid < 0 or tid >= int(self.vocab_to_tail_mat.size):
            return None
        mi = int(self.vocab_to_tail_mat[tid])
        if mi == 0xFF or mi < int(min_mat):
            return None
        return int(self.vocab_to_tail_row[tid]), mi

    def build_prompt_tail_cands(
        self,
        token_ids: list[int] | np.ndarray,
        *,
        min_mat: int = 1,
        max_cands: int = 2048,
    ) -> tuple[np.ndarray, set[int]]:
        """Build sorted `uint32[N, 2]` `(tail_row, 1u | (mi << 16))` candidates for unique tail tokens (`< 0.1 ms`)."""
        if max_cands <= 0 or len(token_ids) == 0:
            return np.empty((0, 2), dtype=np.uint32), set()
        arr = np.asarray(token_ids, dtype=np.int64)
        v_tot = int(self.vocab_to_tail_mat.size)
        valid = arr[(arr >= 0) & (arr < v_tot)]
        if valid.size == 0:
            return np.empty((0, 2), dtype=np.uint32), set()
        mats = self.vocab_to_tail_mat[valid]
        keep = (mats != 0xFF) & (mats >= int(min_mat))
        if not np.any(keep):
            return np.empty((0, 2), dtype=np.uint32), set()
        uniq_ids = np.unique(valid[keep])
        rows = self.vocab_to_tail_row[uniq_ids].astype(np.uint32)
        u_mats = self.vocab_to_tail_mat[uniq_ids].astype(np.uint32)
        order = np.argsort(rows, kind="mergesort")
        if order.size > max_cands:
            order = order[:max_cands]
        rows = rows[order]
        u_mats = u_mats[order]
        kept_ids = uniq_ids[order]
        cands = np.empty((int(rows.size), 2), dtype=np.uint32)
        cands[:, 0] = rows
        cands[:, 1] = np.uint32(1) | (u_mats << np.uint32(16))
        return cands, set(int(x) for x in kept_ids.tolist())

    def matmul_rotated_f16(self, x_rot_f16: mx.array, T: int, n_mats: int | None = None) -> mx.array:
        """Exact 5-bit FP32 logits for the first `n_mats` tail buckets (`x_rot_f16: [n_mats, T, 2048]`)."""
        nm = self.n_mats if n_mats is None else int(n_mats)
        m_sub = int(sum(self.mat_rows[:nm]))
        k = _get_cert4p1_full_kernel()
        grid_x = ((m_sub + 3) // 4) * 128
        return k(
            inputs=[x_rot_f16, self.hi4, self.lo1, self.scales, self.lut32, self.mat_ends, _u32(m_sub, T, nm)],
            grid=(grid_x, T, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(T, m_sub)],
            output_dtypes=[mx.float32],
        )[0]


class PackedQwen4LMHeadMLX:
    """Bucketed 248K `lm_head` fused into ONE Metal 4 `DenseStage` launch (+ optional in-place `Cert4p1` tail)."""

    def __init__(self, packed_dir: Path, luts: dict[str, mx.array], fast_luts: dict[str, mx.array]):
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        self._draft_cfg: tuple[int, int, mx.array] | None = None
        self._draft_ids_np: np.ndarray | None = None
        self._repacked_q: tuple[mx.array, mx.array, mx.array, int] | None = None
        self._pre_q6: Any = None
        self._cert4p1: Cert4p1TailMLX | None = None
        self._cert4p1_start_bucket: int | None = None
        st = mx.load(str(packed_dir / "head_packed.safetensors"))
        self.buckets: list[dict[str, Any]] = []
        order_parts = []
        for bm in self.meta["buckets"]:
            kb = int(bm["bucket"])
            fmt = bm["fmt"]
            order_parts.append(np.array(st.pop(f"b{kb}.rows"), dtype=np.int64))
            d: dict[str, Any] = {"fmt": fmt, "m": int(bm["rows"])}
            if fmt == "fp16":
                d["dense"] = st.pop(f"b{kb}.dense")
            else:
                d["codes"] = st.pop(f"b{kb}.codes")
                d["scales"] = st.pop(f"b{kb}.scales")
                d["s_in"] = st.pop(f"b{kb}.s_in")
                if f"b{kb}.lut" in st:
                    d["lut"] = st.pop(f"b{kb}.lut")
            self.buckets.append(d)
        st.clear()
        del st

        full_order = np.concatenate(order_parts, axis=0)
        inv = np.empty(self.V, dtype=np.int32)
        inv[full_order] = np.arange(self.V, dtype=np.int32)
        self.inv_perm = mx.array(inv, dtype=mx.int32)

        # Optional native MLX quantized repack for lm_head (eliminates 11x RHT + inv_perm)
        head_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_HEAD", "0"))
        if head_bits in (6, 8) and (self.D % 64) == 0:
            w_parts = []
            for b in self.buckets:
                fmt = b["fmt"]
                if fmt == "fp16":
                    wb = b["dense"].astype(mx.float32)
                elif _can_use_dense_stage_mx(fmt, self.D):
                    st_tmp = DenseStage([_dense_stage_item(fmt, b["m"], b, luts)], self.D, fast_luts)
                    wb = st_tmp.dequant_f16().astype(mx.float32)
                    del st_tmp
                elif fmt.startswith("lm"):
                    cw = _u32_view(b["codes"], b["m"])
                    lut_b = b.get("lut", luts.get(fmt))
                    wb = L.lm_dequant(cw, lut_b, b["scales"].astype(mx.float16), b["m"], self.D, int(fmt[2:]), dtype=mx.float16).astype(mx.float32)
                else:
                    raise ValueError(f"Unsupported lm_head repack fmt={fmt}")
                if "s_in" in b:
                    wb = _rot_apply_vec(wb, b["s_in"].astype(mx.float32), transpose=True)
                w_parts.append(wb.astype(mx.bfloat16))
                mx.eval(w_parts[-1])
            w_all = mx.concatenate(w_parts, axis=0)[self.inv_perm]
            del w_parts
            wq, sc, bi = mx.quantize(w_all, group_size=64, bits=head_bits)
            del w_all
            mx.eval(wq, sc, bi)
            self._repacked_q = (wq, sc, bi, head_bits)
            self.buckets.clear()
            self._fast_groups = []
            return

        # Certified 4+1 in-place bitplane split on `lm5` tail buckets (`b7..b11`, 0 B extra weight RAM!):
        # Keeps buckets `b0..b6` (top 8,468 tokens, 14.1 MB Q6 prefix) in exact `DenseStage`/`pre_q6` and splits
        # tail `lm5` buckets into coalesced 4-bit `hi4` + 1-bit `lo1` + FP16 `r2_norm` (+0.46 MB, -13.6 MB net RAM).
        # Pure MLX runs unpruned `T=1`-per-TG tail passes, so default ON only when native Metal 4 is enabled.
        _cert_env = os.environ.get("LAMQ_QWEN4_CERT4P1")
        if _cert_env is None:
            from ..common.native_metal import native_metal_enabled

            _cert_want = native_metal_enabled()
        else:
            _cert_want = _cert_env.strip().lower() not in ("0", "false", "no", "off")
        _cert_start_env = os.environ.get("LAMQ_QWEN4_CERT4P1_START_BUCKET")
        if _cert_start_env is not None and _cert_start_env.strip() != "":
            cert_start = int(_cert_start_env)
        elif (
            len(self.buckets) > 8
            and self.buckets[7]["fmt"] == "lm5"
            and "lut" not in self.buckets[7]
        ):
            cert_start = 7
        else:
            cert_start = 8
        use_cert4p1 = (
            _cert_want
            and mx.default_device() == mx.gpu
            and self.D == 2048
            and 2 <= cert_start < len(self.buckets)
            and (len(self.buckets) - cert_start) <= 8
            and self.buckets[0]["fmt"] == "fp16"
            and all(_can_use_dense_stage_mx(b["fmt"], self.D) for b in self.buckets[1:])
            and all(b["fmt"] == "lm5" and "lut" not in b for b in self.buckets[cert_start:])
            and "lm5" in luts
        )
        self._cert4p1_start_bucket = cert_start if use_cert4p1 else None
        prefix_buckets = self.buckets[:cert_start] if use_cert4p1 else self.buckets
        tail_buckets = self.buckets[cert_start:] if use_cert4p1 else []

        # Fuse ALL contiguous eligible quantized prefix buckets into ONE Metal 4 DenseStage launch!
        self._fast_groups: list[dict[str, Any]] = []
        cur_q: list[dict[str, Any]] = []

        def _flush() -> None:
            if not cur_q:
                return
            items = [_dense_stage_item(b["fmt"], b["m"], b, luts) for b in cur_q]
            st_g = _Qwen4DenseStage(items, self.D, fast_luts)
            s_in_g = mx.stack([b["s_in"].astype(mx.float32) for b in cur_q], axis=0)
            mx.eval(s_in_g)
            self._fast_groups.append({
                "kind": "stage",
                "stage": st_g,
                "s_in": s_in_g,
                "n_mats": len(cur_q),
                "bucket_rows": [int(b["m"]) for b in cur_q],
            })
            for bucket in cur_q:
                # The stage owns these buckets for decode and prefill alike.
                for key in ("codes", "scales", "s_in", "lut"):
                    bucket.pop(key, None)
            cur_q.clear()

        for b in prefix_buckets:
            if _can_use_dense_stage_mx(b["fmt"], self.D):
                cur_q.append(b)
            else:
                _flush()
                self._fast_groups.append({"kind": "single", "bucket": b})
        _flush()
        if tail_buckets:
            prefix_rows = int(sum(int(b["m"]) for b in prefix_buckets))
            self._cert4p1 = Cert4p1TailMLX(tail_buckets, luts["lm5"], full_order, prefix_rows)
            use_pre_q6 = (
                os.environ.get("LAMQ_QWEN4_CERT4P1_PRE_Q6", "1").strip().lower() not in ("0", "false", "no", "off")
                and len(self._fast_groups) == 2
                and self._fast_groups[0]["kind"] == "single"
                and self._fast_groups[1]["kind"] == "stage"
                and prefix_rows >= 4096
                and (self.D % 64) == 0
            )
            if use_pre_q6:
                from ..common.repack import RepackedQLinearMLX

                g1 = self._fast_groups[1]
                w_parts = [self._fast_groups[0]["bucket"]["dense"].astype(mx.bfloat16)]
                w_st = g1["stage"].dequant_f16().astype(mx.float32)
                s_in_mat = g1["s_in"]
                off_r = 0
                for bi_idx, br in enumerate(g1["bucket_rows"]):
                    wb = _rot_apply_vec(w_st[off_r : off_r + br], s_in_mat[bi_idx], transpose=True).astype(mx.bfloat16)
                    mx.eval(wb)
                    w_parts.append(wb)
                    off_r += br
                del w_st
                w_pre = mx.concatenate(w_parts, axis=0)
                del w_parts
                wq, sc, bi = mx.quantize(w_pre, group_size=64, bits=6)
                del w_pre
                mx.eval(wq, sc, bi)
                self._pre_q6 = RepackedQLinearMLX(wq, sc, bi, 6, prefix_rows, self.D)
        mx.eval(self.inv_perm)

        def _build_draft_cfg(n_bk: int) -> tuple[int, int, mx.array, np.ndarray] | None:
            if not (
                n_bk >= 2
                and len(self._fast_groups) == 2
                and self._fast_groups[0]["kind"] == "single"
                and self._fast_groups[1]["kind"] == "stage"
                and n_bk < len(self.buckets)
            ):
                return None
            stage_mats = n_bk - 1
            if self._cert4p1 is not None:
                all_rows = self._fast_groups[1]["bucket_rows"] + self._cert4p1.mat_rows
                stage_rows = sum(all_rows[:stage_mats])
            else:
                stage_rows = sum(self._fast_groups[1]["bucket_rows"][:stage_mats])
            total_draft = int(self._fast_groups[0]["bucket"]["m"]) + stage_rows
            draft_ids_np = full_order[:total_draft].copy()
            d_ids = mx.array(draft_ids_np, dtype=mx.int32)
            mx.eval(d_ids)
            return stage_mats, stage_rows, d_ids, draft_ids_np

        # Lossless draft-only frequency-bucket pruning (0 extra weight RAM!):
        # MTP defaults to 10 buckets (65,812 rows); DFlash2 defaults to 11 buckets (131,348 rows, 0.00 AL loss).
        n_draft_bk = int(os.environ.get("LAMQ_QWEN4_DRAFT_VOCAB_BUCKETS", "10"))
        cfg_std = _build_draft_cfg(n_draft_bk)
        if cfg_std is not None:
            self._draft_cfg = cfg_std[:3]
            self._draft_ids_np = cfg_std[3]

        n_wide_bk = int(os.environ.get("LAMQ_QWEN4_DFLASH2_VOCAB_BUCKETS", "11"))
        self._wide_draft_cfg: tuple[int, int, mx.array] | None = None
        if n_wide_bk == n_draft_bk:
            self._wide_draft_cfg = self._draft_cfg
        else:
            cfg_wide = _build_draft_cfg(n_wide_bk)
            if cfg_wide is not None:
                self._wide_draft_cfg = cfg_wide[:3]

    @property
    def can_draft_vocab(self) -> bool:
        return self._draft_cfg is not None and self._repacked_q is None

    @property
    def can_wide_draft_vocab(self) -> bool:
        return self._wide_draft_cfg is not None and self._repacked_q is None

    @property
    def draft_vocab_ids_np(self) -> np.ndarray | None:
        return self._draft_ids_np if self.can_draft_vocab else None

    def lookup_cert4p1_tail(self, tok_id: int, *, min_mat: int = 0) -> tuple[int, int] | None:
        """O(1) vocab ID -> `(tail_row, mat_idx)` lookup when `Cert4p1` tail is active."""
        if self._cert4p1 is None:
            return None
        return self._cert4p1.lookup_tail_entry(tok_id, min_mat=min_mat)

    def build_prompt_tail_cands(
        self,
        token_ids: list[int] | np.ndarray,
        *,
        min_mat: int = 1,
        max_cands: int = 2048,
    ) -> tuple[np.ndarray, set[int]]:
        """Build sorted `uint32[N, 2]` prompt-active `Cert4p1` tail candidates (empty if `Cert4p1` inactive)."""
        if self._cert4p1 is None:
            return np.empty((0, 2), dtype=np.uint32), set()
        return self._cert4p1.build_prompt_tail_cands(token_ids, min_mat=min_mat, max_cands=max_cands)

    def _rht2048_multi(self, x2: mx.array, s_mat: mx.array, T: int) -> mx.array:
        nm = int(s_mat.shape[0])
        if self.D == 2048 and x2.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
            return _q4_rht2048_multi_k(
                inputs=[x2, s_mat, _u32(T)],
                grid=(nm * T * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(nm, T, 2048)],
                output_dtypes=[mx.float16],
            )[0]
        x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.D))
        return _rot_apply_vec(x_tnm, s_mat, transpose=False).transpose(1, 0, 2).astype(mx.float16)

    def draft_logits(self, x: mx.array, *, wide: bool = False) -> tuple[mx.array, mx.array]:
        """Fast small-T (`T=1..8`) draft-only logits over the top frequency buckets (zero inv_perm, zero extra weight RAM)."""
        cfg = self._wide_draft_cfg if (wide and self._wide_draft_cfg is not None) else self._draft_cfg
        assert cfg is not None
        stage_mats, stage_rows, d_ids = cfg
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = int(x2.shape[0])
        assert 1 <= T <= 8
        bk0 = self._fast_groups[0]["bucket"]
        y0 = _packed_matvec_mx(
            x2, bk0["fmt"], bk0["dense"] if bk0["fmt"] == "fp16" else bk0["codes"],
            bk0.get("scales"), bk0.get("lut", self.luts.get(bk0["fmt"])),
            bk0["m"], self.D, s_in=bk0.get("s_in"),
        )
        g1 = self._fast_groups[1]
        if self._cert4p1 is not None:
            p_mats = int(g1["n_mats"])
            n_pre = min(stage_mats, p_mats)
            n_tail = max(0, stage_mats - p_mats)
            xr_p = self._rht2048_multi(x2, g1["s_in"][:n_pre], T)
            if n_pre == p_mats:
                y1 = g1["stage"].matmul_rotated_f16(xr_p, T)
            else:
                r_pre = sum(g1["bucket_rows"][:n_pre])
                y1 = g1["stage"].matmul_rotated_f16_prefix(xr_p, n_pre, r_pre, tokens=T)
            parts = [y0.astype(mx.float32), y1]
            if n_tail > 0:
                xr_t = self._rht2048_multi(x2, self._cert4p1.s_in[:n_tail], T)
                parts.append(self._cert4p1.matmul_rotated_f16(xr_t, T, n_mats=n_tail))
            y = mx.concatenate(parts, axis=-1)
            return y.reshape(*orig, y.shape[-1]), d_ids

        xr = self._rht2048_multi(x2, g1["s_in"][:stage_mats], T)
        y1 = g1["stage"].matmul_rotated_f16_prefix(xr, stage_mats, stage_rows, tokens=T)
        y = mx.concatenate([y0.astype(mx.float32), y1], axis=-1)
        return y.reshape(*orig, y.shape[-1]), d_ids

    def __call__(self, x: mx.array) -> mx.array:
        if self._repacked_q is not None:
            wq, sc, bi, bits = self._repacked_q
            orig = x.shape[:-1]
            x2 = x.reshape(-1, self.D)
            y = repacked_matmul(x2, wq, sc, bi, bits)
            return y.astype(mx.float32).reshape(*orig, self.V)
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.D)
        T = x2.shape[0]
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                xr = self._rht2048_multi(x2, g["s_in"], T)
                parts.append(g["stage"].matmul_rotated_f16(xr, T))
            else:
                b = g["bucket"]
                yb = _packed_matvec_mx(
                    x2, b["fmt"], b["dense"] if b["fmt"] == "fp16" else b["codes"],
                    b.get("scales"), b.get("lut", self.luts.get(b["fmt"])),
                    b["m"], self.D, s_in=b.get("s_in"),
                )
                parts.append(yb.astype(mx.float32))
        if self._cert4p1 is not None:
            xr_t = self._rht2048_multi(x2, self._cert4p1.s_in, T)
            parts.append(self._cert4p1.matmul_rotated_f16(xr_t, T))
        y = mx.concatenate(parts, axis=-1)[:, self.inv_perm]
        return y.reshape(*orig, self.V)


__all__ = [
    "Cert4p1TailMLX",
    "FusedDenseStageMLX",
    "PackedQwen4EmbedMLX",
    "PackedQwen4LMHeadMLX",
    "PackedQwen4LinearMLX",
    "_FAST_DENSE_FMTS",
    "_Qwen4DenseStage",
    "_can_use_dense_stage_mx",
    "_default_qwen4_gpu_embed",
    "_dense_stage_item",
    "_make_packed_linear",
    "_maybe_encode_bf12_dense",
    "_packed_matvec_mx",
    "_qwen4_bf12_swift_enabled",
    "default_qwen4_prefill_chunk",
]
