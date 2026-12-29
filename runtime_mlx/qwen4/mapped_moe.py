"""Read immutable Qwen4 expert slabs in place from the original safetensors files."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..common.dense_stage import FMT_ID, _has_mpp, _lut_inputs
from ..common.format_metadata import rtr_wpr
from ..common.moe_stage import UnifiedMoESide, _use_fiber128, build_moe_decode_luts
from ..common.native_metal.loader import map_readonly_weights
from ..common.safetensors_stream import read_safetensors_tensor
from .codec import _pread_exact

_FORMATS = {"rtr2", "rtr3", "rtr4"}


class MappedExperts:
    """Share one read-only mapping between both projections and their native bindings."""

    def __init__(self, data: np.ndarray, ranges: dict[str, tuple[int, int]]):
        self.ranges = ranges
        self.data: np.ndarray | None = data
        self.nbytes = sum(end - start for start, end in ranges.values())

    def close(self) -> None:
        self.data = None

    def span(self, start: int, end: int, dtype) -> np.ndarray:
        if self.data is None:
            raise RuntimeError("Qwen4 expert mapping is closed")
        return self.data[start:end].view(dtype)


def load_layer_tensors(path: Path, meta: dict) -> tuple[dict[str, mx.array], MappedExperts | None]:
    """Keep dense weights in MLX and map whole-pack RTR2/3/4 codes and FP16 scales."""
    em = meta["experts"]
    h, i = em["hidden_size"], em["intermediate_size"]
    if (
        meta.get("is_split") or not hasattr(mx, "from_dlpack")
        or min(h, i) <= 0 or h % 256 or i % 256
        or any(not em[k] or not set(em[k]) <= _FORMATS for k in ("gu_formats", "dn_formats"))
        or not _has_mpp()
    ):
        return mx.load(str(path)), None

    with path.open("rb") as fh:
        fd = fh.fileno()
        size = os.fstat(fd).st_size
        length = int.from_bytes(_pread_exact(fd, 8, 0), "little")
        base = 8 + length
        if length > 100_000_000 or base > size:
            raise ValueError(f"Invalid safetensors header length in {path}")
        header = json.loads(_pread_exact(fd, length, 8))
        header.pop("__metadata__", None)
        ranges = {}
        for side, rows, cols in (("gu", 2 * i, h), ("dn", h, i)):
            for fmt in em[f"{side}_formats"]:
                prefix = f"exp.{side}.{fmt}."
                count = header[prefix + "codes"]["shape"][0]
                for key, shape, itemsize, dtypes in (
                    ("codes", [count, rows, rtr_wpr(cols, fmt)], 4, ("I32", "U32")),
                    ("scales", [count, rows], 2, ("F16",)),
                ):
                    name = prefix + key
                    spec = header[name]
                    if spec["dtype"] not in dtypes:
                        return mx.load(str(path)), None
                    lo, hi = spec["data_offsets"]
                    if (
                        count <= 0 or spec["shape"] != shape or lo < 0 or base + hi > size
                        or hi - lo != math.prod(shape) * itemsize
                    ):
                        raise ValueError(f"Invalid expert tensor {name} in {path}")
                    ranges[name] = base + lo, base + hi

        if any(lo % 8 for lo, _ in ranges.values()):
            return mx.load(str(path)), None
        data = map_readonly_weights(fd, max(end for _, end in ranges.values()))
        try:
            # Older NumPy exporters cannot share read-only arrays with DLPack.
            mx.from_dlpack(data[:8], copy=False)
        except (BufferError, TypeError, ValueError):
            return mx.load(str(path)), None
        tensors = {k: read_safetensors_tensor(fh, header, base, k) for k in header if k not in ranges}
        return tensors, MappedExperts(data, ranges)


class MappedMoESide(UnifiedMoESide):
    """Use the existing grouped, single-token and MPP kernels with file-relative offsets."""

    has_nvfp4 = False
    n_rg = 1
    _periodic = False
    _stage_rtr = False

    def __init__(self, weights, side, formats, map_fid, map_loc, m_rows, n_cols, fast_luts):
        self.weights = weights
        self.m_rows, self.n_cols = m_rows, n_cols
        self.n_experts = len(map_fid)
        self.fids = tuple(sorted(FMT_ID[f] for f in formats))
        if not np.isin(map_fid, self.fids).all():
            raise ValueError(f"Unknown {side} expert format")
        self.exp_fid = self._kern_fid = mx.array(map_fid, dtype=mx.uint32)
        self.fast_luts = fast_luts
        self._fiber128 = _use_fiber128()
        self._lut_args = build_moe_decode_luts(fast_luts, self.fids, fiber128=self._fiber128)
        self._lut_args_prefill_v2 = _lut_inputs(fast_luts, staged=True)
        self._lut_args_mpp_hybrid = list(self._lut_args_prefill_v2)
        if n_cols >= 1024:
            self._lut_args_mpp_hybrid[4] = fast_luts["rtr2_g2"]

        def layout(key, itemsize):
            # Safetensors can interleave small expert ID arrays between format slabs.
            spans = {FMT_ID[f]: weights.ranges[f"exp.{side}.{f}.{key}"] for f in formats}
            start = min(lo for lo, _ in spans.values())
            end = max(hi for _, hi in spans.values())
            if (end - start) // itemsize > 1 << 32:
                raise ValueError(f"Expert offsets exceed 32 bits for {side}.{key}")
            offsets = np.empty(self.n_experts, dtype=np.uint32)
            for fmt in formats:
                fid = FMT_ID[fmt]
                lo, hi = spans[fid]
                stride = m_rows * (rtr_wpr(n_cols, fmt) if key == "codes" else 1)
                mask = map_fid == fid
                slots = map_loc[mask]
                if np.any(slots < 0) or np.any(slots >= (hi - lo) // (stride * itemsize)):
                    raise ValueError(f"Expert slot outside {side}.{fmt}.{key}")
                offsets[mask] = (lo - start) // itemsize + slots * stride
            return (start, end), mx.array(offsets)

        self.code_span, self.exp_code_off = layout("codes", 4)
        self.scale_span, self.exp_scale_off = layout("scales", 2)
        mx.eval(self.exp_fid, self.exp_code_off, self.exp_scale_off)

    def native_views(self) -> tuple[np.ndarray, np.ndarray]:
        return self.weights.span(*self.code_span, np.uint32), self.weights.span(*self.scale_span, np.float16)

    # Only the in-flight MLX graph retains DLPack wrappers. Native decode uses native_views directly.
    @property
    def codes(self) -> mx.array:
        return mx.from_dlpack(self.weights.span(*self.code_span, np.uint32), copy=False)

    @property
    def scales(self) -> mx.array:
        return mx.from_dlpack(self.weights.span(*self.scale_span, np.float16), copy=False)
