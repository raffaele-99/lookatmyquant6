"""Batched resident and disk-backed expert projections for split Qwen4 packs."""
from __future__ import annotations

from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..common.dense_stage import FMT_ID, _has_mpp, _is_m4, _u32
from ..common.format_metadata import rtr_wpr
from ..common.metal_ops import rht512_kernel, rht2048_kernel
from ..common.moe_stage import _make_moe_plan_only_kernel, _make_unified_moe_kernel
from ..common.repack import rot_apply_vec
from .codec import ID_TO_FMT, is_rtr_fmt, unpack_signs_np
from .ops import _moe_reduce_c, _pc_swiglu_c

_MAX_SLOTS = 256  # The grouped kernel packs each slot into one byte.
_MAX_COLD = 32  # Bound the number of weights in flight independently of the prompt length.


class _Weights(NamedTuple):
    codes: mx.array
    scales: mx.array
    formats: mx.array
    code_offsets: mx.array
    scale_offsets: mx.array


def _resident(slabs, formats, slots, width, signs=None):
    """Concatenate resident slabs once. Use the same compact IDs for both projections."""
    codes, scales = [], []
    offsets = np.zeros((2, len(slots)), np.uint32)
    c_base = s_base = 0
    for name, weights in slabs.items():
        ids = np.flatnonzero(formats == FMT_ID[name])
        local = slots[ids]
        codes.append(weights["codes"].view(mx.uint32).reshape(-1))
        scales.append(weights["scales"].astype(mx.float16).reshape(-1))
        offsets[0, ids] = c_base + local * weights["codes"][0].size
        offsets[1, ids] = s_base + local * width
        c_base += codes[-1].size
        s_base += scales[-1].size
        if signs is not None:
            signs[ids] = np.asarray(weights["s_in"])[local]
    if not codes:
        return None
    weights = _Weights(mx.concatenate(codes), mx.concatenate(scales), mx.array(formats), *map(mx.array, offsets))
    mx.eval(*weights)
    return weights


def _streamed(records, side, formats, width):
    parts = [r[side] for r in records]
    codes = [p["codes"].reshape(-1).view(np.uint32) for p in parts]
    offsets = np.cumsum([0] + [c.size for c in codes[:-1]], dtype=np.uint32)
    return _Weights(
        mx.array(np.concatenate(codes)),
        mx.array(np.concatenate([p["scales"].reshape(-1) for p in parts]), mx.float16),
        mx.array(formats), mx.array(offsets), mx.array(np.arange(len(parts), dtype=np.uint32) * width),
    )


def _packed_layout(layer, metadata):
    """Locate the five arrays in each standard cold record, in bytes."""
    layout = np.zeros((layer.E, 5), np.uint32)
    for expert, entry in metadata.get("cold_index", {}).items():
        i = int(expert)
        gu_bytes = 4 * 2 * layer.I * rtr_wpr(layer.H, ID_TO_FMT[int(layer.gu_fmt[i])])
        dn_bytes = 4 * layer.H * rtr_wpr(layer.I, ID_TO_FMT[int(layer.dn_fmt[i])])
        expected = (
            ("gu", "codes", gu_bytes, ("int32", "uint32")),
            ("gu", "scales", 4 * layer.I, ("float16",)),
            ("dn", "codes", dn_bytes, ("int32", "uint32")),
            ("dn", "scales", 2 * layer.H, ("float16",)),
            ("dn", "s_in_bits", layer.I // 8, ("uint8",)),
        )
        offset = 0
        if len(entry["parts"]) != len(expected) or entry["nbytes"] % 4:
            return None
        for j, (side, name, size, dtypes) in enumerate(expected):
            part = entry["parts"][j]
            if (part["side"], part["name"], part["nbytes"]) != (side, name, size) or part["dtype"] not in dtypes:
                return None
            layout[i, j] = offset
            offset += size
        if offset > entry["nbytes"]:
            return None
    return layout


def _project(stage, weights, x, ids, divisor, plan):
    # Keep the original lane reduction even for a small subset of a verification batch.
    grouped = plan is not None
    rps = 2 if grouped and _is_m4() else 4
    if _has_mpp():
        sg = 4
        rows = sg * rps * (4 if grouped else 2)
        groups = min(1024, (ids.size * stage.m + rows - 1) // rows)
    else:
        sg, groups = (4, 60) if not grouped and _is_m4() else (8, 160)
    if grouped:
        route = [plan, _u32(stage.m, divisor, groups, _MAX_SLOTS + 1)]
    else:
        route = [ids, _u32(stage.m, ids.size, divisor, groups)]
    kernel = _make_unified_moe_kernel(stage.n, stage.fids, "grouped" if grouped else "t1", rps=rps, sg=sg)
    return kernel(
        inputs=[x.reshape(-1), *weights, *stage.tables, *route],
        grid=(groups * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(ids.size, stage.m)], output_dtypes=[mx.float32],
    )[0]


def _cold_batches(ids, positions):
    # Keep all rows for an expert together across the original 32-token chunks.
    if len(positions) > _MAX_COLD:
        positions = positions[np.argsort(ids[positions], kind="stable")]
    while len(positions):
        batch = positions[:_MAX_SLOTS]
        unique, first, inverse = np.unique(ids[batch], return_index=True, return_inverse=True)
        if len(unique) > _MAX_COLD:
            stop = first[_MAX_COLD]
            batch, unique, inverse = batch[:stop], unique[:_MAX_COLD], inverse[:stop]
        yield batch, unique, inverse
        positions = positions[len(batch):]


class SplitExpertsMLX:
    """Keep hot experts on Metal and overlap their execution with bounded cold batches."""

    @staticmethod
    def supports(layer, metadata):
        if (layer.H, layer.I, layer.E) != (2048, 512, 256) or layer.cold_store is None:
            return False
        if not np.array_equal(layer.gu_slot < 0, layer.dn_slot < 0):
            return False
        for formats, slabs in ((layer.gu_fmt, layer.gu_slabs), (layer.dn_fmt, layer.dn_slabs)):
            if not all(is_rtr_fmt(ID_TO_FMT[int(f)]) for f in np.unique(formats)):
                return False
            if any("s_out" in slab for slab in slabs.values()):
                return False
        return all(part["name"] != "s_out_bits" for entry in metadata.get("cold_index", {}).values()
                   for part in entry["parts"])

    def __init__(self, layer, metadata):
        self.index = layer.layer_idx
        self.store = layer.cold_store
        self.gu, self.dn = layer._streamed_sides["gu"], layer._streamed_sides["dn"]
        self.input_signs = layer.gu_s_in
        self.cold = layer.gu_slot < 0
        self.layout = _packed_layout(layer, metadata)
        self.gu_formats, self.dn_formats = (
            np.array([FMT_ID[ID_TO_FMT[int(f)]] for f in side], dtype=np.uint32)
            for side in (layer.gu_fmt, layer.dn_fmt)
        )
        hot = np.flatnonzero(~self.cold)
        self.hot_ids = np.zeros(layer.E, np.uint32)
        self.hot_ids[hot] = np.arange(len(hot), dtype=np.uint32)
        signs = np.empty((len(hot), layer.I), np.float32)
        self.hot_gu = _resident(layer.gu_slabs, self.gu_formats[hot], layer.gu_slot[hot], self.gu.m)
        self.hot_dn = _resident(layer.dn_slabs, self.dn_formats[hot], layer.dn_slot[hot], self.dn.m, signs)
        self.hot_signs = mx.array(signs)

    def _cold_weights(self, unique):
        if self.layout is None:
            records = self.store.get_experts_raw(self.index, unique)
            gu = _streamed(records, "gu", self.gu_formats[unique], self.gu.m)
            dn = _streamed(records, "dn", self.dn_formats[unique], self.dn.m)
            bits = np.stack([r["dn"]["s_in_bits"] for r in records])
        else:
            raw, offsets = self.store.get_experts_packed(self.index, unique)
            positions = self.layout[unique] + offsets[:, None].astype(np.uint32)
            gc, gs, dc, ds, sign = positions.T
            # The two projections can address the same allocation as words or halves.
            words = getattr(mx, "from_dlpack", mx.array)(raw.view(np.uint32))
            scales = words.view(mx.float16)
            gu = _Weights(words, scales, mx.array(self.gu_formats[unique]), mx.array(gc // 4), mx.array(gs // 2))
            dn = _Weights(words, scales, mx.array(self.dn_formats[unique]), mx.array(dc // 4), mx.array(ds // 2))
            bits = raw[sign[:, None] + np.arange(self.dn.n // 8)]
        return gu, dn, mx.array(unpack_signs_np(bits, self.dn.n), mx.float32)

    def _batches(self, ids):
        cold = self.cold[ids]
        hot = np.flatnonzero(~cold)
        # Let each four-row projection reuse its expert even across slot batches.
        if len(hot) > _MAX_SLOTS:
            hot = hot[np.argsort(ids[hot], kind="stable")]
        for start in range(0, len(hot), _MAX_SLOTS):
            pos = hot[start:start + _MAX_SLOTS]
            yield pos, mx.array(self.hot_ids[ids[pos]]), self.hot_gu, self.hot_dn, self.hot_signs
        for pos, unique, inverse in _cold_batches(ids, np.flatnonzero(cold)):
            yield pos, mx.array(inverse, mx.uint32), *self._cold_weights(unique)

    def __call__(self, x, part, top_w, shared):
        n, k = part.shape
        ids = np.asarray(part).reshape(-1)
        if x.dtype == mx.bfloat16:
            xr = rht2048_kernel(
                inputs=[x, self.input_signs], grid=(n * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, 2048)], output_dtypes=[mx.float16],
            )[0]
        else:
            xr = rot_apply_vec(x, self.input_signs).astype(mx.float16)
        positions, outputs = [], []
        pending = None
        for pos, eids, gu, dn, signs in self._batches(ids):
            count = len(pos)
            plan = None
            if ids.size > 8:
                plan = _make_moe_plan_only_kernel(self.gu.fids, plan_cap=_MAX_SLOTS, n_experts=256)(
                    inputs=[eids, gu.formats, _u32(count)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1 + 2 * _MAX_SLOTS,)], output_dtypes=[mx.uint32],
                )[0]
            ordered = count == ids.size and (count <= _MAX_COLD or np.all(pos[1:] > pos[:-1]))
            rows = xr if ordered else xr[mx.array(pos // k, mx.uint32)]
            y = _project(self.gu, gu, rows, eids, k if ordered else 1, plan)
            # Split packs round the activation in MLX before the down rotation.
            mid = _pc_swiglu_c(y.astype(x.dtype), self.dn.n)
            if x.dtype == mx.bfloat16:
                rotated = rht512_kernel(
                    inputs=[mid, signs, eids], grid=(count * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(count, 512)], output_dtypes=[mx.float16],
                )[0]
            else:
                rotated = rot_apply_vec(mid, signs[eids]).astype(mx.float16)
            out = _project(self.dn, dn, rotated, eids, 1, plan)
            if ordered:
                return _moe_reduce_c(out, top_w, shared, n, k, self.dn.m)
            if pending is not None:
                mx.eval(pending)
            mx.async_eval(out)
            pending = out
            positions.append(pos)
            outputs.append(out)

        # Apply router weights in the exact original order, including repeated experts.
        order = mx.array(np.argsort(np.concatenate(positions)), mx.uint32)
        routed = mx.concatenate(outputs)[order]
        return _moe_reduce_c(routed, top_w, shared, n, k, self.dn.m)
