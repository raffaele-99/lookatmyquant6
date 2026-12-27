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
from .kernels import _q4_moe_gather_reduce_hc_combine_norm_k
from .ops import _moe_gather_reduce_c, _moe_reduce_c, _pc_swiglu_c

_MAX_SLOTS = 256  # The grouped kernel packs each slot into one byte.
_MAX_COLD = 32  # Bound the number of cold weights in flight independently of the prompt length.
_MAX_WIDE_SLOTS = 4096  # Kept for explicit wide-sorted unit tests.
_MAX_MPP_COLD = 128  # ~115 MiB transient cold wave for streamed MPP GEMM prefill (2-slot ring, 2 cold waves/layer).
_MAX_MPP_SLOTS = 32768  # Keep up to 4096-token pebbled split windows in one cold-expert pass.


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
            rps = 2 if ids.size <= 24 else 4
            sg = 32 if ids.size >= 16 else (16 if ids.size > 8 else 8)
        else:
            periodic = getattr(stage, "periodic", stage.scalar_luts is not None)
            if periodic:
                rps = 2 if stage.n >= 1024 else 4
                sg = 8
            else:
                rps = 4
                sg = 32
        rows = sg * rps * (4 if grouped else 2)
        groups = max(1, min(1024, (ids.size * stage.m + rows - 1) // rows))
    else:
        rps = 2 if grouped and _is_m4() else 4
        sg, groups = (4, 60) if not grouped and _is_m4() else (8, 160)
    f128_kw = {} if getattr(stage, "fiber128", True) else {"fiber128": False}
    tables = getattr(stage, "decode_tables", stage.tables)
    if grouped:
        route = [plan, _u32(stage.m, divisor, groups, _MAX_SLOTS + 1)]
        kernel = _make_unified_moe_kernel(stage.n, stage.fids, "grouped", rps=rps, sg=sg, **f128_kw)
    else:
        route = [ids, _u32(stage.m, ids.size, divisor, groups)]
        kernel = _make_unified_moe_kernel(stage.n, stage.fids, "t1", rps=rps, sg=sg, sentinel_safe=False, **f128_kw)
    return kernel(
        inputs=[x.reshape(-1), *weights, *tables, *route],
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
    f128_kw = {} if getattr(stage, "fiber128", True) else {"fiber128": False}
    tables = getattr(stage, "decode_tables", stage.tables)
    kernel = _make_unified_moe_kernel(stage.n, stage.fids, mode, rps=rps, sg=sg, **f128_kw)
    extra = [slot_tok] if slot_tok is not None else []
    return kernel(
        inputs=[x.reshape(-1), *weights, *tables, units_mx, _u32(stage.m, 1, groups, n_units), *extra],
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
    mpp_tables = getattr(stage, "mpp_tables", None)
    use_scalar_rtr = mpp_tables is not None
    kernel = _make_unified_moe_prefill_mpp_kernel(
        stage.n, stage.fids, sorted_in=sorted_in, sorted_out=True, m_tile=m_tile, tile_t=tile_t, k_tile=32, sg=sg_p,
        scalar_rtr=use_scalar_rtr,
    )
    return kernel(
        inputs=[x.reshape(-1), *weights, *(mpp_tables if use_scalar_rtr else stage.tables), units_mx, unit_count, _u32(stage.m, x_div), slot_order],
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


def _allocate_dynamic_buckets(size_counts: dict[int, int], budget_bytes: int) -> dict[int, int]:
    """Partition per-layer dynamic GPU budget across cold expert byte sizes without over-allocating."""
    if budget_bytes <= 0 or not size_counts:
        return {}
    total = sum(sz * cnt for sz, cnt in size_counts.items())
    if total <= budget_bytes:
        return dict(size_counts)
    sizes = sorted(size_counts)
    if budget_bytes < sizes[0]:
        return {}
    scale = budget_bytes / total
    alloc = {sz: min(size_counts[sz], int(size_counts[sz] * scale)) for sz in sizes}
    used = sum(sz * a for sz, a in alloc.items())
    # Ensure at least 1 slot per present cold size class when budget allows, largest first
    # because larger formats cannot spill downward into smaller slots.
    for sz in reversed(sizes):
        if alloc[sz] == 0 and used + sz <= budget_bytes:
            alloc[sz] = 1
            used += sz
    if sum(sizes) <= budget_bytes:
        for sz in reversed(sizes):
            while alloc[sz] == 0:
                if budget_bytes - used >= sz:
                    alloc[sz] = 1
                    used += sz
                    break
                donors = [s for s in sizes if alloc[s] > 1]
                if not donors:
                    break
                d = max(donors, key=lambda s: (alloc[s] / size_counts[s], s))
                alloc[d] -= 1
                used -= d
    while True:
        rem = budget_bytes - used
        cand = [sz for sz in sizes if alloc[sz] < size_counts[sz] and sz <= rem]
        if not cand:
            break
        best = min(cand, key=lambda sz: (alloc[sz] / size_counts[sz], sz))
        alloc[best] += 1
        used += best
    return {sz: a for sz, a in alloc.items() if a > 0}


class _DynamicExpertPool:
    """Unified Metal buffer holding permanent hot experts plus fixed-budget dynamic LRU cold slots.

    Updates evicted slots directly in unified memory with zero whole-buffer copies and zero
    per-miss Metal buffer allocations, indexed by global expert ID (0..E-1) so hot and
    dynamically cached experts run in one unified GPU pass.
    """

    @classmethod
    def build(
        cls,
        layer,
        metadata: dict,
        layout: np.ndarray,
        cold: np.ndarray,
        gu_formats: np.ndarray,
        dn_formats: np.ndarray,
        gu_width: int,
        dn_width: int,
        budget_bytes: int,
    ) -> _DynamicExpertPool | None:
        if budget_bytes <= 0 or layout is None or not cold.any():
            return None
        cold_index = metadata.get("cold_index", {})
        cold_nbytes = np.zeros(layer.E, dtype=np.int64)
        size_counts: dict[int, int] = {}
        cold_eids = np.flatnonzero(cold).tolist()
        for e in cold_eids:
            entry = cold_index.get(str(e))
            if entry is None:
                entry = cold_index.get(e)
            if entry is None:
                return None
            nb = int(entry["nbytes"])
            if nb <= 0 or nb % 4:
                return None
            cold_nbytes[e] = nb
            size_counts[nb] = size_counts.get(nb, 0) + 1
        buckets = _allocate_dynamic_buckets(size_counts, budget_bytes)
        if not buckets:
            return None
        return cls(
            layer, layout, cold, cold_eids, cold_nbytes, buckets,
            gu_formats, dn_formats, gu_width, dn_width,
        )

    def __init__(
        self,
        layer,
        layout: np.ndarray,
        cold: np.ndarray,
        cold_eids: list[int],
        cold_nbytes: np.ndarray,
        buckets: dict[int, int],
        gu_formats: np.ndarray,
        dn_formats: np.ndarray,
        gu_width: int,
        dn_width: int,
    ):
        e_count = layer.E
        self._layout = layout
        self._cold_eids = cold_eids
        self._expert_nbytes = cold_nbytes.tolist()

        # Prepare host views of permanent hot slabs once per format.
        hot = np.flatnonzero(~cold).tolist()
        gu_slab_np: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for fmt, slab in layer.gu_slabs.items():
            sc = slab["scales"]
            sc_f16 = sc if sc.dtype == mx.float16 else sc.astype(mx.float16)
            gu_slab_np[fmt] = (np.asarray(slab["codes"]).view(np.uint32), np.asarray(sc_f16))
        dn_slab_np: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for fmt, slab in layer.dn_slabs.items():
            sc = slab["scales"]
            sc_f16 = sc if sc.dtype == mx.float16 else sc.astype(mx.float16)
            s_bits = np.packbits((np.asarray(slab["s_in"]) > 0).astype(np.uint8), axis=-1, bitorder="little")
            dn_slab_np[fmt] = (np.asarray(slab["codes"]).view(np.uint32), np.asarray(sc_f16), s_bits)

        gu_s_bytes = 2 * gu_width
        dn_s_bytes = 2 * dn_width
        sign_bytes = layer.I // 8
        hot_specs: list[tuple[int, str, int, str, int, int, int]] = []
        cursor = 0
        for e in hot:
            gf = ID_TO_FMT[int(layer.gu_fmt[e])]
            df = ID_TO_FMT[int(layer.dn_fmt[e])]
            gl = int(layer.gu_slot[e])
            dl = int(layer.dn_slot[e])
            gc_b = int(gu_slab_np[gf][0][gl].nbytes)
            dc_b = int(dn_slab_np[df][0][dl].nbytes)
            hot_specs.append((e, gf, gl, df, dl, gc_b, dc_b))
            cursor += gc_b + gu_s_bytes + dc_b + dn_s_bytes + sign_bytes
        hot_total_bytes = cursor

        # Partition dynamic slots in ascending capacity order for upward spillover.
        bucket_sizes: list[int] = []
        bucket_starts: list[int] = []
        free_by_bucket: list[list[int]] = []
        slot_byte_off: list[int] = []
        slot_cap: list[int] = []
        for sz in sorted(buckets):
            bucket_sizes.append(sz)
            bucket_starts.append(len(slot_byte_off))
            free_slots: list[int] = []
            for _ in range(buckets[sz]):
                s = len(slot_byte_off)
                slot_byte_off.append(cursor)
                slot_cap.append(sz)
                free_slots.append(s)
                cursor += sz
            free_slots.reverse()
            free_by_bucket.append(free_slots)

        self._e_count = e_count
        self._hot_total_bytes = hot_total_bytes
        self._size_counts: dict[int, int] = {}
        for e in cold_eids:
            nb = self._expert_nbytes[e]
            self._size_counts[nb] = self._size_counts.get(nb, 0) + 1
        self._buckets = dict(buckets)
        self.allocated_bytes = cursor - hot_total_bytes
        self.n_slots = len(slot_byte_off)
        self._bucket_sizes = bucket_sizes
        self._bucket_starts = bucket_starts
        self._free_by_bucket = free_by_bucket
        self._slot_byte_off = slot_byte_off
        self._slot_cap = slot_cap

        # Allocate one unified Metal uint32 buffer (+4 tail words padding) and metadata tables.
        total_words = (cursor // 4) + 4
        self.words = mx.zeros((total_words,), dtype=mx.uint32)
        mx.eval(self.words)
        self.scales = self.words.view(mx.float16)
        mx.eval(self.scales)
        pool_u32 = np.asarray(self.words)
        if not pool_u32.flags.writeable:
            raise RuntimeError("Unified dynamic GPU expert pool requires writeable shared memory")
        self._pool_u8 = pool_u32.view(np.uint8)

        self._gu_fmt = mx.array(gu_formats, dtype=mx.uint32)
        self._dn_fmt = mx.array(dn_formats, dtype=mx.uint32)
        self._gu_coff = mx.zeros((e_count,), dtype=mx.uint32)
        self._gu_soff = mx.zeros((e_count,), dtype=mx.uint32)
        self._dn_coff = mx.zeros((e_count,), dtype=mx.uint32)
        self._dn_soff = mx.zeros((e_count,), dtype=mx.uint32)
        self._sign_off = mx.zeros((e_count,), dtype=mx.uint32)
        mx.eval(
            self._gu_fmt, self._dn_fmt,
            self._gu_coff, self._gu_soff, self._dn_coff, self._dn_soff, self._sign_off,
        )
        self._gu_coff_np = np.asarray(self._gu_coff)
        self._gu_soff_np = np.asarray(self._gu_soff)
        self._dn_coff_np = np.asarray(self._dn_coff)
        self._dn_soff_np = np.asarray(self._dn_soff)
        self._sign_off_np = np.asarray(self._sign_off)

        # Populate permanent hot experts once into [0 .. hot_total_bytes).
        pos = 0
        u8 = self._pool_u8
        for e, gf, gl, df, dl, gc_b, dc_b in hot_specs:
            gc_arr, gs_arr = gu_slab_np[gf]
            dc_arr, ds_arr, sb_arr = dn_slab_np[df]
            self._gu_coff_np[e] = pos >> 2
            u8[pos : pos + gc_b] = np.ascontiguousarray(gc_arr[gl]).view(np.uint8).reshape(-1)
            pos += gc_b
            self._gu_soff_np[e] = pos >> 1
            u8[pos : pos + gu_s_bytes] = np.ascontiguousarray(gs_arr[gl]).view(np.uint8).reshape(-1)
            pos += gu_s_bytes
            self._dn_coff_np[e] = pos >> 2
            u8[pos : pos + dc_b] = np.ascontiguousarray(dc_arr[dl]).view(np.uint8).reshape(-1)
            pos += dc_b
            self._dn_soff_np[e] = pos >> 1
            u8[pos : pos + dn_s_bytes] = np.ascontiguousarray(ds_arr[dl]).view(np.uint8).reshape(-1)
            pos += dn_s_bytes
            self._sign_off_np[e] = pos >> 2
            u8[pos : pos + sign_bytes] = np.ascontiguousarray(sb_arr[dl]).reshape(-1)
            pos += sign_bytes

        self.gu = _Weights(self.words, self.scales, self._gu_fmt, self._gu_coff, self._gu_soff)
        self.dn = _Weights(self.words, self.scales, self._dn_fmt, self._dn_coff, self._dn_soff)
        self.signs = (self.words, self._sign_off)

        # Precompute minimum eligible bucket index for each expert ID.
        min_bucket = [-1] * e_count
        for e in cold_eids:
            nb = self._expert_nbytes[e]
            for bi, bsz in enumerate(bucket_sizes):
                if bsz >= nb:
                    min_bucket[e] = bi
                    break
        self._min_bucket = min_bucket

        self._slot_experts = [-1] * self.n_slots
        self._slot_ticks = [0] * self.n_slots
        # -2 = permanent hot expert, -1 = uncached cold expert, >=0 = dynamic slot index.
        resident_slot = [-2] * e_count
        for e in cold_eids:
            resident_slot[e] = -1
        self._resident_slot = resident_slot
        self.resident_mask = np.zeros(e_count, dtype=bool)
        self.resident_count = 0
        self._tick = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._pool_gen = 0

    def _acquire_slot(self, b0: int, pinned: set[int]) -> int:
        # Prefer best-fit empty slot first so smaller formats do not consume large empty slots.
        free_by_b = self._free_by_bucket
        for bi in range(b0, len(free_by_b)):
            fl = free_by_b[bi]
            if fl:
                return fl.pop()
        # Otherwise evict the globally least-recently-used unpinned slot with capacity >= expert size.
        start = self._bucket_starts[b0]
        ticks = self._slot_ticks
        best_s = -1
        best_t = 1 << 62
        for s in range(start, self.n_slots):
            if s in pinned:
                continue
            t = ticks[s]
            if t < best_t:
                best_t = t
                best_s = s
        return best_s

    def resolve_decode(self, ids_list: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
        """Update LRU metadata directly from routed expert IDs; return `(to_load[(eid, slot)], overflow_eids)`."""
        resident_slot = self._resident_slot
        slot_ticks = self._slot_ticks
        slot_experts = self._slot_experts
        pinned: set[int] = set()
        miss_seen: set[int] = set()
        misses: list[int] = []
        tick = self._tick
        hits = 0

        for e in ids_list:
            s = resident_slot[e]
            if s >= 0:
                if s not in pinned:
                    tick += 1
                    slot_ticks[s] = tick
                    pinned.add(s)
                    hits += 1
            elif s == -1 and e not in miss_seen:
                miss_seen.add(e)
                misses.append(e)

        self._tick = tick
        self.hits += hits
        if not misses:
            return [], []

        # Allocate largest misses first so they take priority on large-capacity slots.
        if len(misses) > 1:
            nbytes = self._expert_nbytes
            misses.sort(key=lambda e: nbytes[e], reverse=True)

        to_load: list[tuple[int, int]] = []
        overflow: list[int] = []
        min_bucket = self._min_bucket
        res_mask = self.resident_mask
        for e in misses:
            self.misses += 1
            b0 = min_bucket[e]
            if b0 < 0:
                overflow.append(e)
                continue
            slot = self._acquire_slot(b0, pinned)
            if slot < 0:
                overflow.append(e)
                continue
            old_e = slot_experts[slot]
            if old_e >= 0:
                resident_slot[old_e] = -1
                res_mask[old_e] = False
                self.evictions += 1
            else:
                self.resident_count += 1
            slot_experts[slot] = e
            resident_slot[e] = slot
            res_mask[e] = True
            self._tick += 1
            slot_ticks[slot] = self._tick
            pinned.add(slot)
            to_load.append((e, slot))

        return to_load, overflow

    def _patch_slot_offsets(self, to_load: list[tuple[int, int]]) -> None:
        layout = self._layout
        gu_c = self._gu_coff_np
        gu_s = self._gu_soff_np
        dn_c = self._dn_coff_np
        dn_s = self._dn_soff_np
        sg_o = self._sign_off_np
        slot_offs = self._slot_byte_off
        for e, s in to_load:
            base = slot_offs[s]
            lay = layout[e]
            gu_c[e] = (base + int(lay[0])) >> 2
            gu_s[e] = (base + int(lay[1])) >> 1
            dn_c[e] = (base + int(lay[2])) >> 2
            dn_s[e] = (base + int(lay[3])) >> 1
            sg_o[e] = (base + int(lay[4])) >> 2

    def load_slots(
        self,
        layer_idx: int,
        store,
        to_load: list[tuple[int, int]],
        *,
        prefetched: dict[int, np.ndarray] | None = None,
        direct_dma: bool = False,
    ) -> None:
        """Copy missing cold experts directly into assigned unified-memory slots and patch offsets."""
        if not to_load:
            return
        u8 = self._pool_u8
        slot_offs = self._slot_byte_off
        nbytes = self._expert_nbytes
        requests: list[tuple[int, np.ndarray]] = []
        for e, s in to_load:
            dst = u8[slot_offs[s] : slot_offs[s] + nbytes[e]]
            if prefetched is not None and e in prefetched:
                dst[:] = prefetched[e][: nbytes[e]]
            else:
                requests.append((e, dst))
        if requests:
            if hasattr(store, "read_experts_into"):
                if direct_dma:
                    try:
                        store.read_experts_into(layer_idx, requests, direct_dma=True)
                    except TypeError:
                        store.read_experts_into(layer_idx, requests)
                else:
                    store.read_experts_into(layer_idx, requests)
            else:
                raw, offsets = store.get_experts_packed(layer_idx, [e for e, _ in requests], update_admission=False)
                for i, (e, dst) in enumerate(requests):
                    o = int(offsets[i])
                    dst[:] = raw[o : o + nbytes[e]]
        self._patch_slot_offsets(to_load)

    def stage_slots(
        self,
        layer_idx: int,
        store,
        to_load: list[tuple[int, int]],
        *,
        prefetched: dict[int, np.ndarray] | None = None,
    ) -> list[tuple[int, int, np.ndarray]]:
        """Read missing cold experts into a disjoint CPU scratch buffer without touching the GPU pool."""
        if not to_load:
            return []
        nbytes = self._expert_nbytes
        total = sum(nbytes[e] for e, _ in to_load)
        if hasattr(store, "get_miss_stage_buffer"):
            buf = store.get_miss_stage_buffer(total)
        else:
            buf = np.empty(total, dtype=np.uint8)
        requests: list[tuple[int, np.ndarray]] = []
        staged: list[tuple[int, int, np.ndarray]] = []
        pos = 0
        for e, s in to_load:
            nb = nbytes[e]
            sl = buf[pos : pos + nb]
            if prefetched is not None and e in prefetched:
                sl[:] = prefetched[e][:nb]
            else:
                requests.append((e, sl))
            staged.append((e, s, sl))
            pos += nb
        if requests:
            if hasattr(store, "read_experts_into"):
                store.read_experts_into(layer_idx, requests)
            else:
                raw, offsets = store.get_experts_packed(layer_idx, [e for e, _ in requests], update_admission=False)
                for i, (e, dst) in enumerate(requests):
                    o = int(offsets[i])
                    dst[:] = raw[o : o + nbytes[e]]
        return staged

    def resize_budget(
        self,
        new_budget_bytes: int,
        layer_idx: int,
        store,
        counts: np.ndarray | None = None,
    ) -> bool:
        """Rebuild dynamic slots to a new KKT budget, reusing permanent hot and warm resident experts in RAM."""
        new_buckets = _allocate_dynamic_buckets(self._size_counts, int(new_budget_bytes))
        if not new_buckets or new_buckets == self._buckets:
            return False
        hot_total = self._hot_total_bytes
        cursor = hot_total
        bucket_sizes: list[int] = []
        bucket_starts: list[int] = []
        free_by_bucket: list[list[int]] = []
        slot_byte_off: list[int] = []
        slot_cap: list[int] = []
        for sz in sorted(new_buckets):
            bucket_sizes.append(sz)
            bucket_starts.append(len(slot_byte_off))
            free_slots: list[int] = []
            for _ in range(new_buckets[sz]):
                s = len(slot_byte_off)
                slot_byte_off.append(cursor)
                slot_cap.append(sz)
                free_slots.append(s)
                cursor += sz
            free_slots.reverse()
            free_by_bucket.append(free_slots)

        new_words = mx.zeros(((cursor // 4) + 4,), dtype=mx.uint32)
        mx.eval(new_words)
        new_scales = new_words.view(mx.float16)
        mx.eval(new_scales)
        new_u8 = np.asarray(new_words).view(np.uint8)
        old_u8 = self._pool_u8
        if hot_total > 0:
            new_u8[:hot_total] = old_u8[:hot_total]

        # Rank cold experts by prefill counts (or current LRU tick order if counts unavailable).
        if counts is not None and float(counts.max()) > 0.0:
            ranked = [e for e in self._cold_eids if float(counts[e]) > 0.0]
            ranked.sort(key=lambda e: (float(counts[e]), self._slot_ticks[self._resident_slot[e]] if self._resident_slot[e] >= 0 else -1, -e), reverse=True)
        else:
            ranked = [e for e in self._cold_eids if self._resident_slot[e] >= 0]
            ranked.sort(key=lambda e: self._slot_ticks[self._resident_slot[e]], reverse=True)

        old_res_slot = self._resident_slot
        old_slot_off = self._slot_byte_off
        n_new_slots = len(slot_byte_off)
        min_bucket = [-1] * self._e_count
        for e in self._cold_eids:
            nb = self._expert_nbytes[e]
            for bi, bsz in enumerate(bucket_sizes):
                if bsz >= nb:
                    min_bucket[e] = bi
                    break

        new_slot_experts = [-1] * n_new_slots
        new_slot_ticks = [0] * n_new_slots
        new_res_slot = [-2] * self._e_count
        for e in self._cold_eids:
            new_res_slot[e] = -1
        new_res_mask = np.zeros(self._e_count, dtype=bool)
        new_res_cnt = 0
        copied_slots: list[tuple[int, int]] = []
        to_load: list[tuple[int, int]] = []
        assigned_order: list[int] = []

        for e in ranked:
            if new_res_cnt >= n_new_slots:
                break
            b0 = min_bucket[e]
            if b0 < 0:
                continue
            slot = -1
            for bi in range(b0, len(free_by_bucket)):
                if free_by_bucket[bi]:
                    slot = free_by_bucket[bi].pop()
                    break
            if slot < 0:
                continue
            new_slot_experts[slot] = e
            new_res_slot[e] = slot
            new_res_mask[e] = True
            new_res_cnt += 1
            assigned_order.append(slot)
            old_s = old_res_slot[e]
            nb = self._expert_nbytes[e]
            if old_s >= 0:
                ob = old_slot_off[old_s]
                nb_off = slot_byte_off[slot]
                new_u8[nb_off : nb_off + nb] = old_u8[ob : ob + nb]
                copied_slots.append((e, slot))
            else:
                to_load.append((e, slot))

        tick = 0
        for s in reversed(assigned_order):
            tick += 1
            new_slot_ticks[s] = tick

        # Commit new unified Metal slab and release old buffer immediately.
        self.words = new_words
        self.scales = new_scales
        self._pool_u8 = new_u8
        self._buckets = dict(new_buckets)
        self.allocated_bytes = cursor - hot_total
        self.n_slots = n_new_slots
        self._bucket_sizes = bucket_sizes
        self._bucket_starts = bucket_starts
        self._free_by_bucket = free_by_bucket
        self._slot_byte_off = slot_byte_off
        self._slot_cap = slot_cap
        self._min_bucket = min_bucket
        self._slot_experts = new_slot_experts
        self._slot_ticks = new_slot_ticks
        self._resident_slot = new_res_slot
        self.resident_mask = new_res_mask
        self.resident_count = new_res_cnt
        self._tick = tick
        self.gu = _Weights(self.words, self.scales, self._gu_fmt, self._gu_coff, self._gu_soff)
        self.dn = _Weights(self.words, self.scales, self._dn_fmt, self._dn_coff, self._dn_soff)
        self.signs = (self.words, self._sign_off)
        if copied_slots:
            self._patch_slot_offsets(copied_slots)
        if to_load:
            self.load_slots(layer_idx, store, to_load, direct_dma=True)
        self._pool_gen += 1
        return True

    def commit_staged_slots(self, staged: list[tuple[int, int, np.ndarray]]) -> None:
        """Copy disjoint staged experts into the GPU pool and patch offsets after GPU hits finish."""
        if not staged:
            return
        u8 = self._pool_u8
        slot_offs = self._slot_byte_off
        to_load: list[tuple[int, int]] = []
        for e, s, sl in staged:
            base = slot_offs[s]
            u8[base : base + sl.size] = sl
            to_load.append((e, s))
        self._patch_slot_offsets(to_load)

    def seed_from_counts(self, layer_idx: int, store, counts: np.ndarray) -> int:
        """Seed or refresh dynamic slots with the top-K highest-count cold experts from prefill."""
        candidates = [e for e in self._cold_eids if float(counts[e]) > 0.0]
        if not candidates:
            return 0
        candidates.sort(key=lambda e: (float(counts[e]), -e), reverse=True)

        resident_slot = self._resident_slot
        slot_experts = self._slot_experts
        min_bucket = self._min_bucket
        res_mask = self.resident_mask
        pinned: set[int] = set()
        selected_rank: list[int] = []
        to_load: list[tuple[int, int]] = []

        for e in candidates:
            if len(pinned) >= self.n_slots:
                break
            s = resident_slot[e]
            if s >= 0:
                if s not in pinned:
                    pinned.add(s)
                    selected_rank.append(s)
                continue
            b0 = min_bucket[e]
            if b0 < 0:
                continue
            s = self._acquire_slot(b0, pinned)
            if s < 0:
                continue
            old_e = slot_experts[s]
            if old_e >= 0:
                resident_slot[old_e] = -1
                res_mask[old_e] = False
            else:
                self.resident_count += 1
            slot_experts[s] = e
            resident_slot[e] = s
            res_mask[e] = True
            pinned.add(s)
            selected_rank.append(s)
            to_load.append((e, s))

        # Assign ticks in reverse rank order so the hottest prompt expert is MRU.
        slot_ticks = self._slot_ticks
        for s in reversed(selected_rank):
            self._tick += 1
            slot_ticks[s] = self._tick

        if to_load:
            self.load_slots(layer_idx, store, to_load, direct_dma=True)
            self._pool_gen += 1
        return len(to_load)


class _LookaheadPrefetchRing:
    """Disjoint CPU staging ring for P1 C11 `k=+1` speculative cold-expert prefetching."""

    def __init__(self, store, *, n_slots: int = 24, slot_bytes: int = 768 << 10) -> None:
        self.store = store
        self.n_slots = int(n_slots)
        self.slot_bytes = int(slot_bytes)
        self._buf = np.empty((self.n_slots, self.slot_bytes), dtype=np.uint8)
        self._free: list[int] = list(range(self.n_slots - 1, -1, -1))
        # Active slots: (layer_idx, expert_id) -> (slot_idx, job_id, nbytes)
        self._active: dict[tuple[int, int], tuple[int, int, int]] = {}
        # Deferred still-running cancelled jobs: list of (slot_idx, job_id)
        self._deferred: list[tuple[int, int]] = []
        self.submitted = 0
        self.hits = 0
        self.cancelled = 0

    @property
    def active_count(self) -> int:
        return len(self._active) + len(self._deferred)

    def _reclaim_deferred(self) -> None:
        if not self._deferred:
            return
        keep: list[tuple[int, int]] = []
        for s_idx, jid in self._deferred:
            if self.store.cancel_lookahead_job(jid):
                self._free.append(s_idx)
            else:
                keep.append((s_idx, jid))
        self._deferred = keep

    def submit(self, layer_idx: int, expert_ids: list[int], nbytes_map: list[int]) -> int:
        """Enqueue P1 reads for `expert_ids` into disjoint CPU ring slots (never blocks)."""
        self._reclaim_deferred()
        submitted_now = 0
        for e in expert_ids:
            key = (int(layer_idx), int(e))
            if key in self._active or not self._free:
                continue
            nb = int(nbytes_map[e])
            if nb <= 0 or nb > self.slot_bytes:
                continue
            s_idx = self._free.pop()
            dst = self._buf[s_idx, :nb]
            jid = self.store.submit_lookahead_p1(layer_idx, e, dst)
            if jid < 0:
                self._free.append(s_idx)
                break
            self._active[key] = (s_idx, jid, nb)
            self.submitted += 1
            submitted_now += 1
        return submitted_now

    def consume_and_cancel(
        self,
        layer_idx: int,
        wanted_experts: list[int],
    ) -> tuple[dict[int, np.ndarray], list[int]]:
        """Return `(prefetched_map, release_slots)` for `layer_idx` and cancel all stale P1 jobs."""
        self._reclaim_deferred()
        wanted_set = set(wanted_experts)
        prefetched: dict[int, np.ndarray] = {}
        release_slots: list[int] = []

        # Cancel stale P1 jobs from other layers or unwanted experts FIRST so P0 never contends.
        stale_keys = [
            k for k in self._active
            if k[0] != layer_idx or k[1] not in wanted_set
        ]
        for k in stale_keys:
            s_idx, jid, _ = self._active.pop(k)
            if self.store.cancel_lookahead_job(jid):
                self._free.append(s_idx)
                self.cancelled += 1
            else:
                self._deferred.append((s_idx, jid))

        # Harvest matching prefetched hits for `layer_idx` (instant if done, else finish in-flight).
        for e in wanted_experts:
            key = (int(layer_idx), int(e))
            entry = self._active.pop(key, None)
            if entry is None:
                continue
            s_idx, jid, nb = entry
            self.store.wait_lookahead_job(jid)
            prefetched[int(e)] = self._buf[s_idx, :nb]
            release_slots.append(s_idx)
            self.hits += 1
        return prefetched, release_slots

    def release(self, slots: list[int]) -> None:
        if slots:
            self._free.extend(slots)

    def drain(self) -> None:
        self.store.drain_lookahead()
        for _, (s_idx, _, _) in list(self._active.items()):
            self._free.append(s_idx)
        self._active.clear()
        for s_idx, _ in self._deferred:
            self._free.append(s_idx)
        self._deferred.clear()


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

    def __init__(self, layer, metadata, *, gpu_cache_bytes: int | None = None):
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
        budget = (
            int(getattr(self.store, "gpu_expert_cache_per_layer_bytes", 0) or 0)
            if gpu_cache_bytes is None
            else max(0, int(gpu_cache_bytes))
        )
        self._dyn_pool = _DynamicExpertPool.build(
            layer, metadata, self.layout, self.cold,
            self.gu_formats, self.dn_formats, self.gu.m, self.dn.m, budget,
        )
        self._pool_fences: list[mx.array] = []
        self._in_prefill = False
        self._prefill_counts: np.ndarray | None = None
        self._prefill_chunks = 0
        self._prefill_seeded_fresh = False
        self._last_prefill_counts: np.ndarray | None = None
        self._last_prefill_miss_bytes: float = 0.0
        self._la_ring: _LookaheadPrefetchRing | None = None
        self._la_predictor: Any = None
        self._next_split: SplitExpertsMLX | None = None
        self._next_router_w: mx.array | None = None

        hot = np.flatnonzero(~self.cold)
        self.hot_ids = np.zeros(layer.E, np.uint32)
        self.hot_ids[hot] = np.arange(len(hot), dtype=np.uint32)
        if self._dyn_pool is None:
            signs = np.empty((len(hot), layer.I), np.float32)
            self.hot_gu = _resident(layer.gu_slabs, self.gu_formats[hot], layer.gu_slot[hot], self.gu.m)
            self.hot_dn = _resident(layer.dn_slabs, self.dn_formats[hot], layer.dn_slot[hot], self.dn.m, signs)
            self.hot_signs = mx.array(signs)
        else:
            self.hot_gu = None
            self.hot_dn = None
            self.hot_signs = None

    @property
    def has_gpu_cache(self) -> bool:
        return self._dyn_pool is not None

    def gpu_cache_stats(self) -> dict[str, int | float]:
        pool = self._dyn_pool
        if pool is None:
            return {
                "allocated_bytes": 0,
                "slots": 0,
                "resident": 0,
                "hits": 0,
                "misses": 0,
                "evictions": 0,
                "hit_rate": 0.0,
            }
        total = pool.hits + pool.misses
        return {
            "allocated_bytes": pool.allocated_bytes,
            "slots": pool.n_slots,
            "resident": pool.resident_count,
            "hits": pool.hits,
            "misses": pool.misses,
            "evictions": pool.evictions,
            "hit_rate": (pool.hits / total) if total > 0 else 0.0,
        }

    def begin_prefill(self) -> None:
        self._in_prefill = True
        self._prefill_counts = None
        self._prefill_chunks = 0
        self._prefill_seeded_fresh = False

    def end_prefill(self, *, commit: bool = True) -> None:
        counts = self._prefill_counts
        chunks = self._prefill_chunks
        fresh = self._prefill_seeded_fresh
        self._in_prefill = False
        self._prefill_counts = None
        self._prefill_chunks = 0
        self._prefill_seeded_fresh = False
        if not commit or self._dyn_pool is None or counts is None:
            return
        self._last_prefill_counts = counts.copy()
        # Record uncached cold tail byte-access mass for Lagrange KKT per-layer quota solving.
        pool = self._dyn_pool
        miss_mask = self.cold & (~pool.resident_mask)
        if np.any(miss_mask):
            nbytes_arr = np.asarray(pool._expert_nbytes, dtype=np.float64)
            self._last_prefill_miss_bytes = float(np.sum(counts[miss_mask].astype(np.float64) * nbytes_arr[miss_mask]))
        else:
            self._last_prefill_miss_bytes = 0.0
        if fresh and chunks <= 1:
            return
        self._sync_pool_fences()
        pool.seed_from_counts(self.index, self.store, counts)

    def _sync_pool_fences(self) -> None:
        if self._pool_fences:
            mx.eval(*self._pool_fences)
            self._pool_fences.clear()

    def _record_pool_fence(self, out: mx.array) -> None:
        if len(self._pool_fences) >= 2:
            mx.eval(*self._pool_fences)
            self._pool_fences.clear()
        self._pool_fences.append(out)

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
        if isinstance(signs, tuple):
            s_bits, sign_offs = signs
            offs = np.asarray(sign_offs)[np.asarray(eids)] * 4
            raw_u8 = np.asarray(s_bits).view(np.uint8)
            bits = raw_u8[offs[:, None] + np.arange(self.dn.n // 8)]
            return rot_apply_vec(mid, mx.array(unpack_signs_np(bits, self.dn.n), mx.float32)).astype(mx.float16)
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

    def _prepare_prefill_pool(self, ids: np.ndarray, cold_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Partition prefill slots into resident (hot + cached) vs cold without mid-wave LRU thrashing."""
        pool = self._dyn_pool
        if pool is None:
            return np.flatnonzero(~cold_mask), np.flatnonzero(cold_mask), None
        standalone_counts: np.ndarray | None = None
        cold_all = np.flatnonzero(cold_mask)
        if len(cold_all):
            chunk_counts = np.bincount(ids[cold_all], minlength=len(self.cold)).astype(np.float32)
            if pool.resident_count == 0:
                # Pre-seed an empty pool before waves so top-K cold experts are read once.
                self._sync_pool_fences()
                pool.seed_from_counts(self.index, self.store, chunk_counts)
                if self._in_prefill:
                    self._prefill_counts = chunk_counts
                    self._prefill_chunks = 1
                    self._prefill_seeded_fresh = True
            elif self._in_prefill:
                self._prefill_counts = (
                    chunk_counts if self._prefill_counts is None else self._prefill_counts * 0.5 + chunk_counts
                )
                self._prefill_chunks += 1
            else:
                standalone_counts = chunk_counts
        res_mask = (~self.cold) | pool.resident_mask
        in_pool = res_mask[ids]
        return np.flatnonzero(in_pool), np.flatnonzero(~in_pool), standalone_counts

    def _run_wide_prefill(self, x, xr, ids, cold_mask, top_w, shared, n, k):
        pool = self._dyn_pool
        hot_pos, cold_pos, standalone_counts = self._prepare_prefill_pool(ids, cold_mask)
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
            res_gu, res_dn, res_signs = (pool.gu, pool.dn, pool.signs) if pool is not None else (self.hot_gu, self.hot_dn, self.hot_signs)
            for pos, run_eids, run_counts in _group_sorted_runs(
                hot_pos, hot_eids, self.gu_formats, max_experts=len(self.hot_ids), max_slots=_MAX_WIDE_SLOTS,
            ):
                local_uniq = run_eids.astype(np.uint32) if pool is not None else self.hot_ids[run_eids]
                _exec_sorted(pos, local_uniq, run_counts, res_gu, res_dn, res_signs, None)

        if len(cold_pos):
            cold_eids = ids[cold_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                cold_pos, cold_eids, self.gu_formats, max_experts=_MAX_COLD, max_slots=_MAX_WIDE_SLOTS,
            ):
                gu, dn, signs, slot = self._cold_weights(run_eids, update_admission=False, bit_signs=bit_signs)
                _exec_sorted(pos, np.arange(len(run_eids), dtype=np.uint32), run_counts, gu, dn, signs, slot)

        if pool is not None:
            if len(hot_pos) and len(cold_pos) == 0 and pending is not None:
                mx.eval(pending)
            if standalone_counts is not None:
                self._sync_pool_fences()
                pool.seed_from_counts(self.index, self.store, standalone_counts)

        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        if len(positions) == 1 and pos_all[0] == 0 and np.all(pos_all[1:] == pos_all[:-1] + 1):
            return _moe_reduce_c(out_all, top_w, shared, n, k, self.dn.m)
        inv = np.empty(ids.size, dtype=np.uint32)
        inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
        return _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)

    def _run_mpp_prefill_waves(self, xr, ids, cold_mask, n, k):
        """Run hot + cold MPP waves and return `(positions, outputs)` without materialising concatenation."""
        pool = self._dyn_pool
        hot_pos, cold_pos, standalone_counts = self._prepare_prefill_pool(ids, cold_mask)
        positions: list[np.ndarray] = []
        outputs: list[mx.array] = []
        pending: mx.array | None = None

        def _exec_wave(pos, local_uniq, counts, gu, dn, signs, slot):
            nonlocal pending
            count = len(pos)
            tile_t = 64 if count >= 4096 else 32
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
            # Queue current wave asynchronously; only sync previous cold wave when >=2 waves are live
            # so hot + cold_0 overlap without stalling the Metal pipeline.
            mx.async_eval(out)
            if pending is not None and len(outputs) >= 2:
                mx.eval(pending)
            pending = out
            positions.append(pos)
            outputs.append(out)

        if len(hot_pos):
            hot_eids = ids[hot_pos]
            res_gu, res_dn, res_signs = (pool.gu, pool.dn, pool.signs) if pool is not None else (self.hot_gu, self.hot_dn, self.hot_signs)
            for pos, run_eids, run_counts in _group_sorted_runs(
                hot_pos, hot_eids, self.gu_formats, max_experts=len(self.hot_ids), max_slots=_MAX_MPP_SLOTS,
            ):
                local_uniq = run_eids.astype(np.uint32) if pool is not None else self.hot_ids[run_eids]
                _exec_wave(pos, local_uniq, run_counts, res_gu, res_dn, res_signs, None)

        if len(cold_pos):
            cold_eids = ids[cold_pos]
            for pos, run_eids, run_counts in _group_sorted_runs(
                cold_pos, cold_eids, self.gu_formats, max_experts=_MAX_MPP_COLD, max_slots=_MAX_MPP_SLOTS,
            ):
                gu, dn, signs, slot = self._cold_weights(run_eids, update_admission=False, bit_signs=True)
                _exec_wave(pos, np.arange(len(run_eids), dtype=np.uint32), run_counts, gu, dn, signs, slot)

        if pool is not None:
            if len(hot_pos) and len(cold_pos) == 0 and pending is not None:
                mx.eval(pending)
            if standalone_counts is not None:
                self._sync_pool_fences()
                pool.seed_from_counts(self.index, self.store, standalone_counts)

        return positions, outputs

    def _run_mpp_prefill(self, xr, ids, cold_mask, top_w, shared, n, k):
        """Stream 64-expert waves through M5/M6 MPP `matmul2d` with ~60 MiB transient buffers."""
        positions, outputs = self._run_mpp_prefill_waves(xr, ids, cold_mask, n, k)
        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        if len(positions) == 1 and pos_all[0] == 0 and np.all(pos_all[1:] == pos_all[:-1] + 1):
            return _moe_reduce_c(out_all, top_w, shared, n, k, self.dn.m)
        inv = np.empty(ids.size, dtype=np.uint32)
        inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
        return _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)

    def forward_mpp_fused_hc(
        self,
        x: mx.array,
        part: mx.array,
        top_w: mx.array,
        shared: mx.array,
        hyper_in: mx.array,
        inj: mx.array,
        next_norm_w: mx.array | None,
    ) -> tuple[mx.array, mx.array | None] | None:
        """Stream MPP waves + zero-concat multi-wave fused gather-reduce + 4-stream HC combine (+ optional norm)."""
        n, k = part.shape
        n_slots = int(n * k)
        if not (
            n_slots >= 1024
            and k == 8
            and self.dn.m == 2048
            and _has_mpp()
            and x.dtype == mx.bfloat16
            and hyper_in.dtype == mx.bfloat16
            and inj.dtype == mx.bfloat16
            and (next_norm_w is None or next_norm_w.dtype == mx.bfloat16)
        ):
            return None
        xr = rht2048_kernel(
            inputs=[x, self.input_signs], grid=(n * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(n, 2048)], output_dtypes=[mx.float16],
        )[0]
        ids = np.asarray(part).reshape(-1)
        cold_mask = self.cold[ids]
        if cold_mask.any() and getattr(self.store, "_admission", None):
            uniq_cold, counts_cold = np.unique(ids[cold_mask], return_counts=True)
            self.store.begin_layer(self.index, uniq_cold, counts_cold, is_prefill=True)
        positions, outputs = self._run_mpp_prefill_waves(xr, ids, cold_mask, n, k)
        if len(outputs) <= 4:
            inv = np.empty(ids.size, dtype=np.uint32)
            for wi, pos in enumerate(positions):
                inv[pos] = (np.uint32(wi) << np.uint32(28)) | np.arange(len(pos), dtype=np.uint32)
            dn0 = outputs[0]
            dn_bufs = [outputs[i] if i < len(outputs) else dn0 for i in range(4)]
        else:
            pos_all = np.concatenate(positions)
            out_all = mx.concatenate(outputs)
            inv = np.empty(ids.size, dtype=np.uint32)
            inv[pos_all] = np.arange(ids.size, dtype=np.uint32)
            dn_bufs = [out_all, out_all, out_all, out_all]
        with_norm = next_norm_w is not None
        nw = next_norm_w if with_norm else inj
        norm_shape = hyper_in.shape if with_norm else (1,)
        h_out, h_norm_out = _q4_moe_gather_reduce_hc_combine_norm_k(
            inputs=[*dn_bufs, mx.array(inv), top_w, shared, hyper_in, inj, nw],
            template=[("WITH_NORM", with_norm)],
            grid=(n * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hyper_in.shape, norm_shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return h_out, (h_norm_out if with_norm else None)

    def _run_decode_cached(self, x, xr, part, ids, top_w, shared, n, k, spec_next_logits: mx.array | None = None):
        """Run decode/verify step using the unified hot + dynamic LRU GPU expert pool."""
        pool = self._dyn_pool
        assert pool is not None
        la_pred = self._la_predictor
        la_ring = self._la_ring
        cold_io_likely = hasattr(self.store, "is_cold_io_likely") and self.store.is_cold_io_likely()
        la_active = (
            la_pred is not None
            and la_ring is not None
            and (cold_io_likely or os.environ.get("LAMQ_QWEN4_LOOKAHEAD") == "force")
        )
        if la_active:
            assert la_pred is not None
            la_pred.observe_truth(self.index, ids)
        to_load, overflow = pool.resolve_decode(ids.tolist())
        count = ids.size

        prefetched: dict[int, np.ndarray] | None = None
        la_release: list[int] = []
        if la_ring is not None and la_ring.active_count > 0:
            wanted = [e for e, _ in to_load]
            prefetched, la_release = la_ring.consume_and_cancel(self.index, wanted)

        def _submit_next_lookahead() -> None:
            if (
                not la_active
                or spec_next_logits is None
                or la_pred is None
                or la_ring is None
                or self._next_split is None
                or self._next_split._dyn_pool is None
            ):
                return
            nxt = self._next_split
            nxt_pool = nxt._dyn_pool
            assert nxt_pool is not None
            nxt_absent = nxt.cold & (~nxt_pool.resident_mask)
            if not np.any(nxt_absent):
                return
            lg_np = np.asarray(spec_next_logits, dtype=np.float32)
            cands = la_pred.select_candidates(
                nxt.index,
                lg_np,
                lambda top_i32, m=nxt_absent: m[top_i32],
                active_la_count=la_ring.active_count,
            )
            if cands:
                la_ring.submit(nxt.index, cands, nxt_pool._expert_nbytes)

        def _exec_subset(pos, eids_mx, gu, dn, signs, slot):
            sub_count = len(pos)
            plan = None
            if count > 8:
                plan = _make_moe_plan_only_kernel(self.gu.fids, plan_cap=_MAX_SLOTS, n_experts=256)(
                    inputs=[eids_mx, gu.formats, _u32(sub_count)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1 + 2 * _MAX_SLOTS,)], output_dtypes=[mx.uint32],
                )[0]
            rows = xr[mx.array(pos // k, mx.uint32)]
            y = _project(self.gu, gu, rows, eids_mx, 1, plan)
            mid = _pc_swiglu_c(y.astype(x.dtype), self.dn.n)
            rotated = self._rotate_down(mid, signs, eids_mx, sub_count, x.dtype)
            out = _project(self.dn, dn, rotated, eids_mx, 1, plan)
            if slot is not None and hasattr(self.store, "set_stage_fence"):
                self.store.set_stage_fence(slot, out)
            return out

        cold_io = bool(to_load) and cold_io_likely
        try:
            if cold_io and not overflow:
                if count > 8:
                    miss_lut = np.zeros(len(self.cold), dtype=bool)
                    miss_lut[[e for e, _ in to_load]] = True
                    miss_mask = miss_lut[ids]
                    hit_pos = np.flatnonzero(~miss_mask)
                    miss_pos = np.flatnonzero(miss_mask)
                else:
                    hit_pos = np.empty(0, dtype=np.intp)
                    miss_pos = hit_pos
                if len(hit_pos) >= 8:
                    hit_out = _exec_subset(hit_pos, mx.array(ids[hit_pos], mx.uint32), pool.gu, pool.dn, pool.signs, None)
                    mx.async_eval(hit_out, shared, top_w, xr)
                    if prefetched:
                        staged = pool.stage_slots(self.index, self.store, to_load, prefetched=prefetched)
                    else:
                        staged = pool.stage_slots(self.index, self.store, to_load)
                    if la_ring is not None and la_release:
                        la_ring.release(la_release)
                        la_release = []
                    # Post-Join Barrier: P0 demand reads finished -> submit P1 k=+1 lookahead now!
                    _submit_next_lookahead()
                    if self._pool_fences:
                        mx.eval(hit_out, *self._pool_fences)
                        self._pool_fences.clear()
                    else:
                        mx.eval(hit_out)
                    pool.commit_staged_slots(staged)
                    miss_out = _exec_subset(miss_pos, mx.array(ids[miss_pos], mx.uint32), pool.gu, pool.dn, pool.signs, None)
                    pos_all = np.concatenate([hit_pos, miss_pos])
                    out_all = mx.concatenate([hit_out, miss_out])
                    inv = np.empty(count, dtype=np.uint32)
                    inv[pos_all] = np.arange(count, dtype=np.uint32)
                    res = _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)
                    self._record_pool_fence(res)
                    return res
                self._sync_pool_fences()
                mx.async_eval(xr, shared, top_w)
                if prefetched:
                    pool.load_slots(self.index, self.store, to_load, prefetched=prefetched)
                else:
                    pool.load_slots(self.index, self.store, to_load)
                if la_ring is not None and la_release:
                    la_ring.release(la_release)
                    la_release = []
                _submit_next_lookahead()
            elif to_load:
                self._sync_pool_fences()
                if prefetched:
                    pool.load_slots(self.index, self.store, to_load, prefetched=prefetched)
                else:
                    pool.load_slots(self.index, self.store, to_load)
                if la_ring is not None and la_release:
                    la_ring.release(la_release)
                    la_release = []
                _submit_next_lookahead()
            else:
                _submit_next_lookahead()
        finally:
            if la_ring is not None and la_release:
                la_ring.release(la_release)

        if not overflow:
            # All routed slots (hot + cached + newly promoted misses) live in one unified GPU buffer.
            eids = part.reshape(-1).astype(mx.uint32)
            plan = None
            if count > 8:
                plan = _make_moe_plan_only_kernel(self.gu.fids, plan_cap=_MAX_SLOTS, n_experts=256)(
                    inputs=[eids, pool.gu.formats, _u32(count)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(1 + 2 * _MAX_SLOTS,)], output_dtypes=[mx.uint32],
                )[0]
            y = _project(self.gu, pool.gu, xr, eids, k, plan)
            mid = _pc_swiglu_c(y.astype(x.dtype), self.dn.n)
            rotated = self._rotate_down(mid, pool.signs, eids, count, x.dtype)
            out = _project(self.dn, pool.dn, rotated, eids, 1, plan)
            res = _moe_reduce_c(out, top_w, shared, n, k, self.dn.m)
            self._record_pool_fence(res)
            return res

        # Overflow path (tiny dynamic budget with more unique cold experts than slots):
        # run resident hot + cached slots in one pass and stream overflow misses cleanly.
        ov_lut = np.zeros(len(self.cold), dtype=bool)
        ov_lut[overflow] = True
        ov_mask = ov_lut[ids]
        res_pos = np.flatnonzero(~ov_mask)
        ov_pos = np.flatnonzero(ov_mask)
        bit_signs = x.dtype == mx.bfloat16
        positions, outputs = [], []

        if len(res_pos):
            positions.append(res_pos)
            outputs.append(_exec_subset(res_pos, mx.array(ids[res_pos], mx.uint32), pool.gu, pool.dn, pool.signs, None))
        for pos, unique, inverse in _cold_batches(ids, ov_pos):
            gu, dn, signs, slot = self._cold_weights(unique, update_admission=False, bit_signs=bit_signs)
            positions.append(pos)
            outputs.append(_exec_subset(pos, mx.array(inverse, mx.uint32), gu, dn, signs, slot))

        pos_all = positions[0] if len(positions) == 1 else np.concatenate(positions)
        out_all = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs)
        inv = np.empty(count, dtype=np.uint32)
        inv[pos_all] = np.arange(count, dtype=np.uint32)
        res = _moe_gather_reduce_c(out_all, mx.array(inv), top_w, shared, n, k, self.dn.m)
        if len(res_pos):
            self._record_pool_fence(res)
        return res

    def __call__(self, x, part, top_w, shared):
        n, k = part.shape
        n_slots = int(n * k)
        if x.dtype == mx.bfloat16:
            xr = rht2048_kernel(
                inputs=[x, self.input_signs], grid=(n * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, 2048)], output_dtypes=[mx.float16],
            )[0]
        else:
            xr = rot_apply_vec(x, self.input_signs).astype(mx.float16)

        spec_next_logits: mx.array | None = None
        if self._dyn_pool is not None and n_slots <= _MAX_SLOTS:
            # Overlap shared expert + RHT2048 + optional k=+1 speculative router matmul (only on real cold NVMe I/O).
            to_async = [part, top_w, shared, xr]
            if (
                self._la_predictor is not None
                and self._next_router_w is not None
                and n <= 8
                and (
                    (hasattr(self.store, "is_cold_io_likely") and self.store.is_cold_io_likely())
                    or os.environ.get("LAMQ_QWEN4_LOOKAHEAD") == "force"
                )
            ):
                spec_next_logits = (x.astype(self._next_router_w.dtype) @ self._next_router_w.T).astype(mx.float32)
                to_async.append(spec_next_logits)
            mx.async_eval(*to_async)
            ids = np.asarray(part).reshape(-1)
            if getattr(self.store, "_admission", None):
                cold_mask = self.cold[ids]
                if cold_mask.any():
                    uniq_cold, counts_cold = np.unique(ids[cold_mask], return_counts=True)
                    self.store.begin_layer(self.index, uniq_cold, counts_cold, is_prefill=(n > 8))
            return self._run_decode_cached(x, xr, part, ids, top_w, shared, n, k, spec_next_logits=spec_next_logits)

        ids = np.asarray(part).reshape(-1)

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
