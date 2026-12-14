"""Batched resident and disk-backed expert projections for split Qwen4 packs."""
from __future__ import annotations

import os
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ..common.dense_stage import FMT_ID, _has_mpp, _is_m4, _u32
from ..common.format_metadata import rtr_wpr
from ..common.metal_ops import (
    rht512_bits_kernel,
    rht512_kernel,
    rht2048_kernel,
    swiglu_rht512_bits_kernel,
    swiglu_rht512_kernel,
)
from ..common.moe_stage import (
    _make_moe_plan_only_kernel,
    _make_unified_moe_kernel,
    _make_unified_moe_prefill_mpp_kernel,
)
from ..common.repack import rot_apply_vec
from .codec import ID_TO_FMT, _read_cold_into, is_rtr_fmt, unpack_signs_np
from .ops import _moe_gather_reduce_c, _moe_reduce_c, _pc_swiglu_c

_MAX_SLOTS = 256  # The grouped kernel packs each slot into one byte.
_MAX_COLD = 32  # Bound the number of cold weights in flight independently of the prompt length.
_MAX_WIDE_SLOTS = 4096  # Kept for explicit wide-sorted unit tests.
_MAX_MPP_COLD = 96  # ~90 MiB transient cold wave for streamed MPP GEMM prefill (reused & freed per prefill).
_MAX_MPP_SLOTS = 8192  # Never split a 1024-token chunk wave across duplicate expert fetches.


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
    if _has_mpp():
        if grouped:
            rps = 4
            sg = 16 if ids.size > 8 else 8
        else:
            rps = 2 if stage.n >= 1024 else 4
            sg = 8
        rows = sg * rps * (4 if grouped else 2)
        groups = max(1, min(1024, (ids.size * stage.m + rows - 1) // rows))
    else:
        rps = 2 if grouped and _is_m4() else 4
        sg, groups = (4, 60) if not grouped and _is_m4() else (8, 160)
    if grouped:
        route = [plan, _u32(stage.m, divisor, groups, _MAX_SLOTS + 1)]
        kernel = _make_unified_moe_kernel(stage.n, stage.fids, "grouped", rps=rps, sg=sg)
    else:
        route = [ids, _u32(stage.m, ids.size, divisor, groups)]
        kernel = _make_unified_moe_kernel(stage.n, stage.fids, "t1", rps=rps, sg=sg, sentinel_safe=False)
    return kernel(
        inputs=[x.reshape(-1), *weights, *stage.tables, *route],
        grid=(groups * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(ids.size, stage.m)], output_dtypes=[mx.float32],
    )[0]


def _project_t1(stage, weights, x, ids, divisor):
    return _project(stage, weights, x, ids, divisor, None)


def _project_sorted(stage, weights, x, n_slots, units_mx, n_units, slot_tok=None):
    """Run wide format-grouped expert projection using 32-bit `(eid, base, cnt)` units."""
    rps = 2 if _is_m4() else 4
    if _has_mpp():
        blocks_per_u = (stage.m + rps - 1) // rps
        sg = 32 if (n_units * blocks_per_u) >= 2048 else 16
        blocks_per_tg = sg * 4
        groups = max(1, min(1024, (n_units * blocks_per_u + blocks_per_tg - 1) // blocks_per_tg))
    else:
        sg, groups = 8, 160
    mode = "grouped_sorted_tok" if slot_tok is not None else "grouped_sorted"
    kernel = _make_unified_moe_kernel(stage.n, stage.fids, mode, rps=rps, sg=sg)
    extra = [slot_tok] if slot_tok is not None else []
    return kernel(
        inputs=[x.reshape(-1), *weights, *stage.tables, units_mx, _u32(stage.m, 1, groups, n_units), *extra],
        grid=(groups * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(n_slots, stage.m)], output_dtypes=[mx.float32],
    )[0]


def _build_sorted_units(local_ids_uniq: np.ndarray, counts: np.ndarray, tile_t: int = 4) -> tuple[mx.array, int]:
    """Pack contiguous sorted expert runs into flat `uint32[n_units * 3]` `(eid, base, cnt)` units."""
    n_units = int(((counts + (tile_t - 1)) // tile_t).sum())
    units = np.empty((n_units, 3), dtype=np.uint32)
    u = 0
    base = 0
    for eid, c in zip(local_ids_uniq.tolist(), counts.tolist()):
        rem = c
        while rem > 0:
            take = tile_t if rem >= tile_t else rem
            units[u, 0] = eid
            units[u, 1] = base
            units[u, 2] = take
            u += 1
            base += take
            rem -= take
    return mx.array(units.reshape(-1)), n_units


def _project_mpp(stage, weights, x, n_slots, units_mx, unit_count, n_units, x_div, slot_order, *, sorted_in: bool, tile_t: int):
    """Run Metal 4 MPP `matmul2d` prefill projection over format-grouped `(eid, base, cnt)` units."""
    m_tile, sg_p = 64, 4
    rblocks = (stage.m + m_tile - 1) // m_tile
    kernel = _make_unified_moe_prefill_mpp_kernel(
        stage.n, stage.fids, sorted_in=sorted_in, sorted_out=True, m_tile=m_tile, tile_t=tile_t, k_tile=32, sg=sg_p,
    )
    return kernel(
        inputs=[x.reshape(-1), *weights, *stage.tables, units_mx, unit_count, _u32(stage.m, x_div), slot_order],
        grid=(n_units * sg_p * 32, rblocks, 1),
        threadgroup=(sg_p * 32, 1, 1),
        output_shapes=[(n_slots, stage.m)],
        output_dtypes=[mx.float32],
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


def _group_sorted_runs(pos: np.ndarray, eids: np.ndarray, fmts: np.ndarray, *, max_experts: int, max_slots: int):
    """Sort slots once by `(fmt, eid)` and yield wide batches keeping complete expert runs together."""
    if len(pos) == 0:
        return
    keys = (fmts[eids].astype(np.uint32) << np.uint32(16)) | eids.astype(np.uint32)
    order = np.argsort(keys, kind="stable")
    s_pos = pos[order]
    s_eids = eids[order]
    # Find run boundaries in one C-level vectorized pass.
    change = np.empty(len(s_eids) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    if len(s_eids) > 1:
        change[1:-1] = s_eids[1:] != s_eids[:-1]
    starts = np.flatnonzero(change)
    run_eids = s_eids[starts[:-1]]
    run_counts = np.diff(starts)
    n_runs = len(run_eids)
    r = 0
    while r < n_runs:
        r_start = r
        slot_start = int(starts[r])
        slots_acc = 0
        while r < n_runs and (r - r_start) < max_experts:
            c = int(run_counts[r])
            if slots_acc > 0 and slots_acc + c > max_slots:
                break
            slots_acc += c
            r += 1
        # Handle the rare case where a single expert run exceeds max_slots.
        if r == r_start:
            c = int(run_counts[r])
            eid = run_eids[r]
            for off in range(0, c, max_slots):
                take = min(max_slots, c - off)
                sl = slice(slot_start + off, slot_start + off + take)
                yield s_pos[sl], np.array([eid], dtype=s_eids.dtype), np.array([take], dtype=np.int64)
            r += 1
        else:
            slot_end = int(starts[r])
            yield s_pos[slot_start:slot_end], run_eids[r_start:r], run_counts[r_start:r]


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

    def _cold_weights(self, unique, *, update_admission: bool = True, bit_signs: bool = True):
        if self.layout is None:
            records = self.store.get_experts_raw(self.index, unique, update_admission=update_admission)
            gu = _streamed(records, "gu", self.gu_formats[unique], self.gu.m)
            dn = _streamed(records, "dn", self.dn_formats[unique], self.dn.m)
            bits = np.stack([r["dn"]["s_in_bits"] for r in records])
            return gu, dn, mx.array(unpack_signs_np(bits, self.dn.n), mx.float32), None
        if hasattr(self.store, "read_experts_staged"):
            raw, offsets, slot = self.store.read_experts_staged(self.index, unique, wait_fn=mx.eval)
        else:
            raw, offsets = self.store.get_experts_packed(self.index, unique, update_admission=update_admission)
            slot = None
        positions = self.layout[unique] + offsets[:, None].astype(np.uint32)
        gc, gs, dc, ds, sign = positions.T
        # The two projections can address the same allocation as words or halves.
        words = getattr(mx, "from_dlpack", mx.array)(raw.view(np.uint32))
        scales = words.view(mx.float16)
        gu = _Weights(words, scales, mx.array(self.gu_formats[unique]), mx.array(gc // 4), mx.array(gs // 2))
        dn = _Weights(words, scales, mx.array(self.dn_formats[unique]), mx.array(dc // 4), mx.array(ds // 2))
        if bit_signs:
            return gu, dn, (words, mx.array(sign // 4, mx.uint32)), slot
        bits = raw[sign[:, None] + np.arange(self.dn.n // 8)]
        return gu, dn, mx.array(unpack_signs_np(bits, self.dn.n), mx.float32), slot

    def _rotate_down(self, mid, signs, eids, count, x_dtype):
        if x_dtype == mx.bfloat16:
            if isinstance(signs, tuple):
                s_bits, sign_offs = signs
                return rht512_bits_kernel(
                    inputs=[mid, s_bits, sign_offs, eids], grid=(count * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(count, 512)], output_dtypes=[mx.float16],
                )[0]
            return rht512_kernel(
                inputs=[mid, signs, eids], grid=(count * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(count, 512)], output_dtypes=[mx.float16],
            )[0]
        return rot_apply_vec(mid, signs[eids]).astype(mx.float16)

    def _batches(self, ids, cold_mask, *, bit_signs: bool = True):
        hot = np.flatnonzero(~cold_mask)
        # Let each four-row projection reuse its expert even across slot batches.
        if len(hot) > _MAX_SLOTS:
            hot = hot[np.argsort(ids[hot], kind="stable")]
        for start in range(0, len(hot), _MAX_SLOTS):
            pos = hot[start:start + _MAX_SLOTS]
            yield pos, mx.array(self.hot_ids[ids[pos]]), self.hot_gu, self.hot_dn, self.hot_signs, None
        cold = np.flatnonzero(cold_mask)
        if len(cold):
            for pos, unique, inverse in _cold_batches(ids, cold):
                yield pos, mx.array(inverse, mx.uint32), *self._cold_weights(
                    unique, update_admission=False, bit_signs=bit_signs,
                )

    def _run_wide_prefill(self, x, xr, ids, cold_mask, top_w, shared, n, k):
        hot_pos = np.flatnonzero(~cold_mask)
        cold_pos = np.flatnonzero(cold_mask)
        positions: list[np.ndarray] = []
        outputs: list[mx.array] = []
        pending: mx.array | None = None
        bit_signs = x.dtype == mx.bfloat16

        def _exec_sorted(pos, local_uniq, counts, gu, dn, signs, slot):
            nonlocal pending
            count = len(pos)
            units_mx, n_units = _build_sorted_units(local_uniq, counts)
            eids = mx.array(np.repeat(local_uniq, counts).astype(np.uint32))
            slot_tok = mx.array((pos // k).astype(np.uint32))
            y = _project_sorted(self.gu, gu, xr, count, units_mx, n_units, slot_tok=slot_tok)
            mid = _pc_swiglu_c(y.astype(x.dtype), self.dn.n)
            rotated = self._rotate_down(mid, signs, eids, count, x.dtype)
            out = _project_sorted(self.dn, dn, rotated, count, units_mx, n_units)
            if slot is not None and hasattr(self.store, "set_stage_fence"):
                self.store.set_stage_fence(slot, out)
            if pending is not None:
                mx.eval(pending)
            mx.async_eval(out)
            pending = out
            positions.append(pos)
            outputs.append(out)

        if len(hot_pos):
            hot_eids = ids[hot_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                hot_pos, hot_eids, self.gu_formats, max_experts=len(self.hot_ids), max_slots=_MAX_WIDE_SLOTS,
            ):
                _exec_sorted(pos, self.hot_ids[run_eids], run_counts, self.hot_gu, self.hot_dn, self.hot_signs, None)

        if len(cold_pos):
            cold_eids = ids[cold_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                cold_pos, cold_eids, self.gu_formats, max_experts=_MAX_COLD, max_slots=_MAX_WIDE_SLOTS,
            ):
                gu, dn, signs, slot = self._cold_weights(run_eids, update_admission=False, bit_signs=bit_signs)
                _exec_sorted(pos, np.arange(len(run_eids), dtype=np.uint32), run_counts, gu, dn, signs, slot)

        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        if len(positions) == 1 and pos_all[0] == 0 and np.all(pos_all[1:] == pos_all[:-1] + 1):
            return _moe_reduce_c(out_all, top_w, shared, n, k, self.dn.m)
        inv = np.empty(ids.size, dtype=np.uint32)
        inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
        return _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)

    def _run_mpp_prefill(self, xr, ids, cold_mask, top_w, shared, n, k):
        """Stream 64-expert waves through M5/M6 MPP `matmul2d` with ~60 MiB transient buffers."""
        hot_pos = np.flatnonzero(~cold_mask)
        cold_pos = np.flatnonzero(cold_mask)
        positions: list[np.ndarray] = []
        outputs: list[mx.array] = []
        pending: mx.array | None = None

        def _exec_wave(pos, local_uniq, counts, gu, dn, signs, slot):
            nonlocal pending
            count = len(pos)
            tile_t = 64 if count >= 2048 else 32
            units_mx, n_units = _build_sorted_units(local_uniq, counts, tile_t=tile_t)
            unit_count = _u32(n_units)
            pos_mx = mx.array(pos.astype(np.uint32))
            eids = mx.array(np.repeat(local_uniq, counts).astype(np.uint32))
            y = _project_mpp(self.gu, gu, xr, count, units_mx, unit_count, n_units, k, pos_mx, sorted_in=False, tile_t=tile_t)
            if isinstance(signs, tuple):
                s_bits, sign_offs = signs
                rotated = swiglu_rht512_bits_kernel(
                    inputs=[y, s_bits, sign_offs, eids], grid=(count * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(count, 512)], output_dtypes=[mx.float16],
                )[0]
            else:
                rotated = swiglu_rht512_kernel(
                    inputs=[y, signs, eids], grid=(count * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(count, 512)], output_dtypes=[mx.float16],
                )[0]
            out = _project_mpp(self.dn, dn, rotated, count, units_mx, unit_count, n_units, 1, pos_mx, sorted_in=True, tile_t=tile_t)
            if slot is not None and hasattr(self.store, "set_stage_fence"):
                self.store.set_stage_fence(slot, out)
            # Queue current wave on Metal before syncing the previous wave so GPU stays saturated
            # while keeping at most two transient wave buffers alive (~120 MiB peak).
            mx.async_eval(out)
            if pending is not None:
                mx.eval(pending)
            pending = out
            positions.append(pos)
            outputs.append(out)

        if len(hot_pos):
            hot_eids = ids[hot_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                hot_pos, hot_eids, self.gu_formats, max_experts=len(self.hot_ids), max_slots=_MAX_MPP_SLOTS,
            ):
                _exec_wave(pos, self.hot_ids[run_eids], run_counts, self.hot_gu, self.hot_dn, self.hot_signs, None)

        if len(cold_pos):
            cold_eids = ids[cold_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                cold_pos, cold_eids, self.gu_formats, max_experts=_MAX_MPP_COLD, max_slots=_MAX_MPP_SLOTS,
            ):
                gu, dn, signs, slot = self._cold_weights(run_eids, update_admission=False, bit_signs=True)
                _exec_wave(pos, np.arange(len(run_eids), dtype=np.uint32), run_counts, gu, dn, signs, slot)

        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        if len(positions) == 1 and pos_all[0] == 0 and np.all(pos_all[1:] == pos_all[:-1] + 1):
            return _moe_reduce_c(out_all, top_w, shared, n, k, self.dn.m)
        inv = np.empty(ids.size, dtype=np.uint32)
        inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
        return _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)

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

        cold_mask = self.cold[ids]
        if cold_mask.any() and getattr(self.store, "_admission", None):
            uniq_cold, counts_cold = np.unique(ids[cold_mask], return_counts=True)
            self.store.begin_layer(self.index, uniq_cold, counts_cold, is_prefill=(n > 8))

        # Stream large prefill chunks through M5/M6 MPP GEMM (3.9x faster MoE, FP32 matmul2d accum, low transient RAM).
        if ids.size >= 1024 and _has_mpp() and x.dtype == mx.bfloat16:
            return self._run_mpp_prefill(xr, ids, cold_mask, top_w, shared, n, k)
        # Wide 32-bit grouped-sorted batching avoids re-fetching cold experts across 256-slot boundaries during short prefills.
        if ids.size > _MAX_SLOTS:
            return self._run_wide_prefill(x, xr, ids, cold_mask, top_w, shared, n, k)

        positions, outputs = [], []
        bit_signs = x.dtype == mx.bfloat16

        # Keep hot + cold + reduce in a single Metal command buffer per layer (only one host sync at next layer's router).
        for pos, eids, gu, dn, signs, slot in self._batches(ids, cold_mask, bit_signs=bit_signs):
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
            rotated = self._rotate_down(mid, signs, eids, count, x.dtype)
            out = _project(self.dn, dn, rotated, eids, 1, plan)
            if slot is not None and hasattr(self.store, "set_stage_fence"):
                self.store.set_stage_fence(slot, out)
            if ordered:
                return _moe_reduce_c(out, top_w, shared, n, k, self.dn.m)
            positions.append(pos)
            outputs.append(out)

        # Apply router weights in the exact original slot order without materializing `[order]`.
        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        inv = np.empty(ids.size, dtype=np.uint32)
        inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
        return _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)
