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


class PackedQwen4LMHeadMLX:
    """Bucketed 248K `lm_head` fused into ONE Metal 4 `DenseStage` launch (+ tiny FP16 special-token slice)."""

    def __init__(self, packed_dir: Path, luts: dict[str, mx.array], fast_luts: dict[str, mx.array]):
        self.meta = json.loads((packed_dir / "head_meta.json").read_text())
        self.V, self.D = int(self.meta["shape"][0]), int(self.meta["shape"][1])
        self.luts = luts
        self._draft_cfg: tuple[int, int, mx.array] | None = None
        self._draft_ids_np: np.ndarray | None = None
        self._repacked_q: tuple[mx.array, mx.array, mx.array, int] | None = None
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

        # Fuse ALL contiguous eligible quantized buckets into ONE Metal 4 DenseStage launch!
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

        for b in self.buckets:
            if _can_use_dense_stage_mx(b["fmt"], self.D):
                cur_q.append(b)
            else:
                _flush()
                self._fast_groups.append({"kind": "single", "bucket": b})
        _flush()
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
        s_sub = g1["s_in"][:stage_mats]
        if self.D == 2048 and x2.dtype == mx.bfloat16 and mx.default_device() == mx.gpu:
            xr = _q4_rht2048_multi_k(
                inputs=[x2, s_sub, _u32(T)],
                grid=(stage_mats * T * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(stage_mats, T, 2048)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, stage_mats, self.D))
            xr = _rot_apply_vec(x_tnm, s_sub, transpose=False).transpose(1, 0, 2).astype(mx.float16)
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
        is_gpu = mx.default_device() == mx.gpu
        parts = []
        for g in self._fast_groups:
            if g["kind"] == "stage":
                nm = g["n_mats"]
                if self.D == 2048 and x2.dtype == mx.bfloat16 and is_gpu:
                    xr = _q4_rht2048_multi_k(
                        inputs=[x2, g["s_in"], _u32(T)],
                        grid=(nm * T * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(nm, T, 2048)],
                        output_dtypes=[mx.float16],
                    )[0]
                else:
                    x_tnm = mx.broadcast_to(mx.expand_dims(x2, axis=1), (T, nm, self.D))
                    xr = _rot_apply_vec(x_tnm, g["s_in"], transpose=False).transpose(1, 0, 2).astype(mx.float16)
                parts.append(g["stage"].matmul_rotated_f16(xr, T))
            else:
                b = g["bucket"]
                yb = _packed_matvec_mx(
                    x2, b["fmt"], b["dense"] if b["fmt"] == "fp16" else b["codes"],
                    b.get("scales"), b.get("lut", self.luts.get(b["fmt"])),
                    b["m"], self.D, s_in=b.get("s_in"),
                )
                parts.append(yb.astype(mx.float32))
        y = mx.concatenate(parts, axis=-1)[:, self.inv_perm]
        return y.reshape(*orig, self.V)


__all__ = [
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
