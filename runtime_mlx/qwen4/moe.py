"""256-expert packed MoE + gated shared expert (`PackedQwen4MoEMLX`) on Apple Silicon MLX."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from .codec import (
    ColdExpertBlobStore,
    ID_TO_FMT,
    PERIODIC_RTR_KSEQ,
    Qwen4Config,
    expert_lut_overrides,
    expert_slab_formats,
    is_rtr_fmt,
    unpack_signs_np,
)

from ..common.dense_stage import (
    FMT_ID as FK_FMT_ID,
    _has_mpp,
    _is_m4,
    _lut_inputs,
    _u32,
    build_fast_luts,
)
from ..common.moe_stage import (
    UnifiedMoESide,
    _make_moe_plan_only_kernel,
    _make_unified_moe_kernel,
    _moe_kernel_fids,
    _moe_scalar_fids,
    _use_fiber128,
    build_moe_decode_luts,
    compute_moe_sorted_offsets,
)
from ..common.repack import (
    RepackedQFusedMLX as _RepackedQFusedMLX,
    maybe_repack_fused_mlx as _maybe_repack_fused_mlx,
    maybe_repack_linear_mlx as _maybe_repack_linear_mlx,
    rot_apply_vec as _rot_apply_vec,
)
from .kernels import _q4_moe_reduce_hc_combine_norm_k, _q4_rht2048_k, _q4_swiglu_rht512_k
from .linear import FusedDenseStageMLX, _make_packed_linear, _packed_matvec_mx
from .mapped_moe import MappedExperts, MappedMoESide
from .split_moe import SplitExpertsMLX
from .ops import (
    _block16_rht_in_mx,
    _fa_gate_c,
    _moe_reduce_c,
    moe_route,
    _pc_swiglu_c,
    _shared_swiglu_c,
    _steering_linear,
)

_FAST_MOE_FMTS = {*PERIODIC_RTR_KSEQ, "nvfp4r"}
_MAX_ROUTED_SLOTS = 256  # The grouped Metal kernel encodes each slot index in one byte.


def _rotate_expert_output(
    y: mx.array, eids: mx.array, signs: mx.array | None, mask: mx.array | None
) -> mx.array:
    if signs is None:
        return y
    return _rot_apply_vec(y, signs[eids], transpose=True, mask=mask[eids] if mask is not None else None)


@lru_cache(maxsize=_MAX_ROUTED_SLOTS)
def _single_expert_plan(count: int) -> mx.array:
    """The grouped prefill kernel's routing plan when every row uses slot zero."""
    plan = _make_moe_plan_only_kernel((0,), plan_cap=_MAX_ROUTED_SLOTS, n_experts=1)(
        inputs=[mx.zeros(count, mx.uint32), _u32(0), _u32(count)],
        grid=(128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1 + 2 * _MAX_ROUTED_SLOTS,)], output_dtypes=[mx.uint32],
    )[0]
    mx.eval(plan)
    return plan


class _StreamedMoESide:
    """Bind the whole-pack Metal kernel directly to one hot or streamed expert's buffers."""

    def __init__(self, formats, luts, fast_luts, m: int, n: int):
        self.m, self.n = m, n
        self.fast_luts = fast_luts
        by_id = {FK_FMT_ID[f]: f for f in formats if is_rtr_fmt(f)}
        self.fids = _moe_kernel_fids(by_id, n)
        self.tables = _lut_inputs(fast_luts)
        staged_tables = _lut_inputs(fast_luts, staged=True)
        self.mpp_tables = list(self.tables)
        self.mpp_tables[3] = staged_tables[3]
        if n < 1024:
            self.mpp_tables[4] = staged_tables[4]
        self.mpp_tables[5] = staged_tables[5]
        self.nv_tables = [fast_luts["nvfp4_e2m1"], fast_luts["nvfp4_e4m3"]]
        scalar_fids = _moe_scalar_fids(self.fids)
        self.periodic = bool(scalar_fids)
        self.scalar_luts: mx.array | None = None
        if scalar_fids:
            empty = mx.zeros(4096, mx.float16)
            self.tables[-1] = mx.concatenate([
                luts[by_id[fid]].astype(mx.float16).reshape(4096) if fid in by_id else empty
                for fid in scalar_fids
            ])
            mx.eval(self.tables[-1])
            self.scalar_luts = self.tables[-1]
            self.mpp_tables[-1] = self.scalar_luts
        self.fiber128 = _use_fiber128()
        self.decode_tables = (
            build_moe_decode_luts(fast_luts, self.fids, staged=False, fiber128=True)
            if self.fiber128
            else self.tables
        )

    def __call__(self, xr: mx.array, fmt: str, weights: dict[str, mx.array], routed_slots: int) -> mx.array:
        # Select the same accumulation order as the whole pack for the original token batch.
        count = xr.shape[0]
        x = xr.astype(mx.float16).reshape(-1)
        if fmt == "nvfp4r":
            fid = FK_FMT_ID["nvfp4"]
            fids, scales = (fid,), self.tables[0]
            extra = [x, weights["block_scales"], _u32(0), weights["outer"].reshape(1), *self.nv_tables]
        else:
            fid = FK_FMT_ID[fmt]
            fids, scales, extra = self.fids, weights["scales"].astype(mx.float16), []
        f128_kw = {} if self.fiber128 else {"fiber128": False}
        if routed_slots <= 8:
            sg, ntg = (4, 60) if _is_m4() else (8, 160)
            kernel = _make_unified_moe_kernel(self.n, fids, "t1", rps=4, sg=sg, sentinel_safe=False, **f128_kw)
            route = [mx.zeros(count, mx.uint32), _u32(self.m, count, 1, ntg)]
        else:
            sg, ntg = 8, 160
            lpr = 16 if _is_m4() and self.n == 2304 and routed_slots > 32 else 8
            kernel = _make_unified_moe_kernel(self.n, fids, "grouped", rps=2 if _is_m4() else 4, sg=sg, lpr=lpr, **f128_kw)
            plan = _single_expert_plan(count)
            route = [plan, _u32(self.m, 1, ntg, 1 + plan.size // 2)]
        return kernel(
            inputs=[x, weights["codes"].view(mx.uint32), scales, _u32(fid), _u32(0), _u32(0),
                    *self.decode_tables, *route, *extra],
            grid=(ntg * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
            output_shapes=[(count, self.m)], output_dtypes=[mx.float32],
        )[0]


class PackedQwen4MoEMLX:
    """256-expert MoE + gated shared expert with zero-eval-stall single-launch `UnifiedMoESide` on Metal 4."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
        gpu_cache_bytes: int | None = None,
        mapped: MappedExperts | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.luts = luts
        self.cold_store = cold_store
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = prefix or f"model.language_model.layers.{layer_idx}"

        raw_router = steering[f"{pref}.mlp.gate.weight"]
        use_rtr_bf16 = (
            not pref.startswith("mtp.")
            and raw_router.shape == (256, 2048)
            and os.environ.get("LAMQ_QWEN4_ROUTER_BF16", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if use_rtr_bf16:
            self.router_w = raw_router.astype(mx.bfloat16)
        else:
            self.router_w = raw_router if raw_router.dtype in (mx.bfloat16, mx.float32) else raw_router.astype(mx.float32)
        shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"]
        self.shared_gate_w = shared_gate_w if pref.startswith("mtp.") else shared_gate_w.astype(mx.bfloat16)

        dense_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_DENSE", "5"))
        # Skip throwaway per-linear DenseStage builds; FusedDenseStageMLX / repacking build once.
        self.shared_gate = _make_packed_linear(
            layer_idx, "mlp.shared_expert.gate_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.shared_up = _make_packed_linear(
            layer_idx, "mlp.shared_expert.up_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.shared_down = _make_packed_linear(
            layer_idx, "mlp.shared_expert.down_proj", layer_tensors, layer_meta, steering, luts, fast_luts,
            build_stage=(dense_bits not in (4, 5, 6, 8)),
        )
        if dense_bits in (4, 5, 6, 8):
            sh_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_SHARED", "5"))
            sh_bits = sh_bits if sh_bits in (4, 5, 6, 8) else 5
            self.shared_gu_fused = _maybe_repack_fused_mlx([self.shared_gate, self.shared_up], bits=sh_bits) or FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)
            rep_dn = _maybe_repack_linear_mlx(self.shared_down, bits=sh_bits)
            if rep_dn is not None:
                self.shared_down = rep_dn
            else:
                self.shared_down._ensure_stage()
            if isinstance(self.shared_gu_fused, _RepackedQFusedMLX):
                self.shared_gate = None
                self.shared_up = None
        else:
            self.shared_gu_fused = FusedDenseStageMLX([self.shared_gate, self.shared_up], fast_luts)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].astype(mx.float32)
        self.gu_fmt = np.array(layer_tensors["exp.gu.fmt"], dtype=np.uint8)
        self.dn_fmt = np.array(layer_tensors["exp.dn.fmt"], dtype=np.uint8)
        self.gu_slot = np.array(layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"], dtype=np.int32)
        self.dn_slot = np.array(layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"], dtype=np.int32)

        em = layer_meta["experts"]

        def _side_luts(side: str, format_ids: np.ndarray) -> dict[str, mx.array]:
            overrides = expert_lut_overrides(side, em[f"{side}_formats"], format_ids, layer_tensors, luts)
            return luts | overrides if overrides else luts

        self.gu_luts = _side_luts("gu", self.gu_fmt)
        self.dn_luts = _side_luts("dn", self.dn_fmt)

        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))
        self.gu_slabs: dict[str, dict[str, mx.array]] = {}
        self.dn_slabs: dict[str, dict[str, mx.array]] = {}

        used = {side: {ID_TO_FMT[int(i)] for i in np.unique(ids)}
                for side, ids in (("gu", self.gu_fmt), ("dn", self.dn_fmt))}
        all_formats = used["gu"] | used["dn"]
        fast_layout = self.H % 256 == 0 and self.I % 256 == 0 and all_formats <= _FAST_MOE_FMTS
        will_build_fast = (not self.is_split) and fast_layout
        self._disabled_out_rot: dict[str, set[str]] = {}
        self._streamed_sides: dict[str, _StreamedMoESide] = {}
        raw_signs_np: dict[str, dict[str, dict[str, np.ndarray]]] = {"gu": {}, "dn": {}}

        for side, slabs, fmt_ids, slots, width in (
            ("gu", self.gu_slabs, self.gu_fmt, self.gu_slot, 2 * self.I),
            ("dn", self.dn_slabs, self.dn_fmt, self.dn_slot, self.H),
        ):
            formats, self._disabled_out_rot[side] = expert_slab_formats(
                em[f"{side}_formats"], fmt_ids, slots, split=self.is_split,
            )
            if self.is_split and fast_layout:
                n = self.H if side == "gu" else self.I
                tables = self.gu_luts if side == "gu" else self.dn_luts
                side_fast_luts = fast_luts
                overrides = {f: tables[f] for f in used[side] if is_rtr_fmt(f) and tables[f] is not luts.get(f)}
                if overrides:
                    side_fast_luts = build_fast_luts(overrides, base=fast_luts)
                self._streamed_sides[side] = _StreamedMoESide(used[side], tables, side_fast_luts, width, n)
            for fmt in formats:
                ep = f"exp.{side}.{fmt}."
                d = {} if mapped is not None else {"codes": layer_tensors[ep + "codes"]}
                if fmt == "nvfp4r":
                    d["block_scales"] = layer_tensors[ep + "block_scales"]
                    d["outer"] = layer_tensors[ep + "outer"]
                    if will_build_fast:
                        raw_signs_np[side][fmt] = {"s_blk": np.array(layer_tensors[ep + "s_blk"], dtype=np.float32)}
                    else:
                        d["s_blk"] = layer_tensors[ep + "s_blk"].astype(mx.float32)
                else:
                    if mapped is None:
                        d["scales"] = layer_tensors[ep + "scales"]
                    s_dict: dict[str, np.ndarray] = {}
                    if side == "dn":
                        s_in_np = unpack_signs_np(layer_tensors[ep + "s_in_bits"], self.I)
                        if will_build_fast:
                            s_dict["s_in"] = s_in_np
                        else:
                            d["s_in"] = mx.array(s_in_np, dtype=mx.float32)
                    s_out_bits = layer_tensors.get(ep + "s_out_bits")
                    if s_out_bits is not None and fmt not in self._disabled_out_rot[side]:
                        s_out_np = unpack_signs_np(s_out_bits, width)
                        if will_build_fast:
                            s_dict["s_out"] = s_out_np
                        else:
                            d["s_out"] = mx.array(s_out_np, dtype=mx.float32)
                    if will_build_fast and s_dict:
                        raw_signs_np[side][fmt] = s_dict
                if mapped is None:
                    slabs[fmt] = d

        # Build zero-sync single-launch Metal 4 UnifiedMoESide for whole-RAM models (H%256==0, I%256==0)
        self._fast_moe = False
        self._split_experts = None
        if will_build_fast:
            self._init_fast_mlx_moe(em, fast_luts, raw_signs_np, mapped)
        elif self.is_split:
            mx.eval(self.gu_slabs, self.dn_slabs, self.gu_s_in, self.router_w)
            if self._streamed_sides and SplitExpertsMLX.supports(self, em):
                self._split_experts = SplitExpertsMLX(self, em, gpu_cache_bytes=gpu_cache_bytes)
                self.gu_slabs.clear()
                self.dn_slabs.clear()

    def _unpack_output_signs(self, side: str, fmt: str, bits, width: int) -> mx.array | None:
        if bits is None or fmt in self._disabled_out_rot[side]:
            return None
        return mx.array(unpack_signs_np(bits, width), dtype=mx.float32)

    def _init_fast_mlx_moe(
        self,
        em: dict[str, Any],
        fast_luts: dict[str, mx.array],
        raw_signs_np: dict[str, dict[str, dict[str, np.ndarray]]],
        mapped: MappedExperts | None = None,
    ) -> None:
        def _build_side(slabs_dict, signs_dict, luts, fmts, fmt_arr, slot_arr, m_dim, n_dim, has_s_in: bool):
            slabs_list = []
            nv_tup = None
            has_nv = "nvfp4r" in slabs_dict
            for f, sd in slabs_dict.items():
                if f == "nvfp4r":
                    nv_tup = (sd["codes"].view(mx.uint32), sd["block_scales"], sd["outer"])
                else:
                    fid = FK_FMT_ID[f]
                    slabs_list.append((fid, sd["codes"].view(mx.uint32), sd["scales"].astype(mx.float16), None, None))

            map_fid = np.zeros(self.E, dtype=np.int32)
            map_loc = np.zeros(self.E, dtype=np.uint32)
            s_in_np = np.ones((self.E, n_dim), dtype=np.float32) if has_s_in else None
            s_blk_np = np.ones((self.E, 16), dtype=np.float32) if has_nv else None

            # Use NumPy sign tables directly with zero intermediate MLX upload/download round-trip.
            s_out_cache = {f: sd["s_out"] for f, sd in signs_dict.items() if "s_out" in sd}
            expert_fmts = [ID_TO_FMT[int(fid)] for fid in fmt_arr]
            rotate_out = np.array([f in s_out_cache for f in expert_fmts], dtype=bool)
            s_out_np = np.ones((self.E, m_dim), dtype=np.float32) if rotate_out.any() else None
            s_in_cache = {f: sd["s_in"] for f, sd in signs_dict.items() if "s_in" in sd} if has_s_in else {}
            s_blk_cache = signs_dict["nvfp4r"]["s_blk"] if has_nv else None

            for e, f in enumerate(expert_fmts):
                loc = int(slot_arr[e])
                map_loc[e] = loc
                if f == "nvfp4r":
                    map_fid[e] = 7
                    s_blk_np[e] = s_blk_cache[loc]
                else:
                    map_fid[e] = FK_FMT_ID[f]
                    if rotate_out[e]:
                        s_out_np[e] = s_out_cache[f][loc]
                    if has_s_in:
                        s_in_np[e] = s_in_cache[f][loc]

            overrides = {f: table for f, table in luts.items() if table is not self.luts.get(f)}
            tables = build_fast_luts(overrides, base=fast_luts) if overrides else fast_luts
            if mapped is not None:
                side = MappedMoESide(
                    mapped, "dn" if has_s_in else "gu", fmts, map_fid, map_loc, m_dim, n_dim, tables,
                )
            else:
                side = UnifiedMoESide(
                    slabs_list, mx.array(map_fid), mx.array(map_loc), m_dim, n_dim, tables, nvfp4_slab=nv_tup,
                )
            s_out_mx = mx.array(s_out_np) if s_out_np is not None else None
            out_mask = mx.array(rotate_out) if s_out_np is not None and not rotate_out.all() else None
            s_in_mx = mx.array(s_in_np) if has_s_in else None
            s_blk_mx = mx.array(s_blk_np) if has_nv else None
            mx.eval([v for v in (s_out_mx, out_mask, s_in_mx, s_blk_mx) if v is not None])
            return side, s_out_mx, out_mask, s_in_mx, s_blk_mx

        (
            self._gu_side, self._gu_s_out_all, self._gu_out_mask, _, self._gu_s_blk_all,
        ) = _build_side(
            self.gu_slabs, raw_signs_np["gu"], self.gu_luts, em["gu_formats"],
            self.gu_fmt, self.gu_slot, 2 * self.I, self.H, has_s_in=False,
        )
        (
            self._dn_side, self._dn_s_out_all, self._dn_out_mask, self._dn_s_in_all, self._dn_s_blk_all,
        ) = _build_side(
            self.dn_slabs, raw_signs_np["dn"], self.dn_luts, em["dn_formats"],
            self.dn_fmt, self.dn_slot, self.H, self.I, has_s_in=True,
        )
        # Both unified buffers and their sign tables are materialized at this point.
        self.gu_slabs.clear()
        self.dn_slabs.clear()
        self._fast_moe = True

    def _run_one_expert(self, e: int, x: mx.array, xr_gu: mx.array, routed_slots: int) -> mx.array:
        gf, df = ID_TO_FMT[int(self.gu_fmt[e])], ID_TO_FMT[int(self.dn_fmt[e])]
        if self.gu_slot[e] >= 0:
            gu = {k: v[self.gu_slot[e]] for k, v in self.gu_slabs[gf].items()}
            dn = {k: v[self.dn_slot[e]] for k, v in self.dn_slabs[df].items()}
        else:
            raw = self.cold_store.get_expert_raw(self.layer_idx, e)

            def unpack(side: str, fmt: str, width: int) -> dict[str, mx.array]:
                parts = raw[side]
                weights = {k: mx.array(v) for k, v in parts.items() if k not in ("s_in_bits", "s_out_bits")}
                if "s_in_bits" in parts:
                    weights["s_in"] = mx.array(unpack_signs_np(parts["s_in_bits"], self.I), dtype=mx.float32)
                signs = self._unpack_output_signs(side, fmt, parts.get("s_out_bits"), width)
                if signs is not None:
                    weights["s_out"] = signs
                return weights

            gu = unpack("gu", gf, 2 * self.I)
            dn = unpack("dn", df, self.H)

        def project(side, fmt, weights, x_in, xr, m, n, tables):
            signs = weights.get("s_out")
            if side in self._streamed_sides:
                if fmt == "nvfp4r":
                    xr = _block16_rht_in_mx(x_in, weights["s_blk"])
                elif xr is None:
                    xr = _rot_apply_vec(x_in, weights["s_in"])
                y = self._streamed_sides[side](xr, fmt, weights, routed_slots)
                return _rot_apply_vec(y, signs, transpose=True) if signs is not None else y
            if fmt == "nvfp4r":
                return _packed_matvec_mx(x_in, fmt, weights["codes"], None, None, m, n,
                                         block_scales=weights["block_scales"], outer=weights["outer"], s_blk=weights["s_blk"])
            return _packed_matvec_mx(x_in if xr is None else xr, fmt, weights["codes"], weights["scales"], tables[fmt],
                                     m, n, s_in=weights.get("s_in"), s_out=signs, pre_rotated=xr is not None)

        gu_out = project("gu", gf, gu, x, xr_gu, 2 * self.I, self.H, self.gu_luts).astype(x.dtype)
        mid = _pc_swiglu_c(gu_out, self.I)
        return project("dn", df, dn, mid, None, self.H, self.I, self.dn_luts)

    def _fast_experts_raw(self, x: mx.array, part: mx.array, *, is_gpu: bool) -> mx.array:
        """Compute per-slot routed expert outputs `dn_out[N*k, H]` via single-launch `UnifiedMoESide`."""
        k = part.shape[1]
        eids = part.reshape(-1).astype(mx.uint32)
        n_slots = eids.shape[0]
        sorted_cache = compute_moe_sorted_offsets(eids, self.E) if n_slots > _MAX_ROUTED_SLOTS else None
        # Both projections address the same slots, even when their weight formats differ.
        plan = self._gu_side.plan_grouped(eids) if 8 < n_slots <= _MAX_ROUTED_SLOTS else None
        if self.H == 2048 and x.dtype == mx.bfloat16 and is_gpu:
            xr_gu = _q4_rht2048_k(
                inputs=[x, self.gu_s_in],
                grid=(x.shape[0] * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(x.shape[0], 2048)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            xr_gu = _rot_apply_vec(x, self.gu_s_in, transpose=False).astype(mx.float16)

        x_nv = None
        if self._gu_s_blk_all is not None:
            xr_gu = mx.repeat(xr_gu, k, axis=0)
            x_nv = _block16_rht_in_mx(mx.repeat(x, k, axis=0), self._gu_s_blk_all[eids]).astype(mx.float16)
        gu_y = self._gu_side(
            xr_gu, eids, x_div=k if x_nv is None else 1, sorted_cache=sorted_cache, plan=plan, x_raw_f16=x_nv,
            all_valid=True,
        )

        mid_nv = None
        if (
            self.I == 512
            and self._gu_s_out_all is None
            and self._dn_s_blk_all is None
            and x.dtype == mx.bfloat16
            and is_gpu
        ):
            xr_dn = _q4_swiglu_rht512_k(
                inputs=[gu_y, self._dn_s_in_all, eids],
                grid=(n_slots * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(n_slots, 512)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            gu_out = _rotate_expert_output(gu_y, eids, self._gu_s_out_all, self._gu_out_mask).astype(x.dtype)
            mid = _pc_swiglu_c(gu_out, self.I)
            xr_dn = _rot_apply_vec(mid, self._dn_s_in_all[eids], transpose=False).astype(mx.float16)
            if self._dn_s_blk_all is not None:
                mid_nv = _block16_rht_in_mx(mid, self._dn_s_blk_all[eids]).astype(mx.float16)
        dn_y = self._dn_side(
            xr_dn, eids, x_div=1, sorted_cache=sorted_cache, plan=plan, x_raw_f16=mid_nv,
            all_valid=True,
        )
        return _rotate_expert_output(dn_y, eids, self._dn_s_out_all, self._dn_out_mask)

    def _fast_experts(self, x: mx.array, part: mx.array, top_w: mx.array, sh: mx.array, *, is_gpu: bool) -> mx.array:
        """Apply routed experts via single-launch `UnifiedMoESide` (grouped <=256 slots or MPP prefill >256)."""
        dn_out = self._fast_experts_raw(x, part, is_gpu=is_gpu)
        return _moe_reduce_c(dn_out, top_w, sh, x.shape[0], part.shape[1], self.H)

    def forward_fused_hc(
        self,
        hidden_states: mx.array,
        hyper_in: mx.array,
        inj: mx.array,
        next_norm_w: mx.array | None,
        *,
        is_gpu: bool,
    ) -> tuple[mx.array, mx.array | None] | None:
        """Run fast MoE + fused FP32 reduction + 4-stream HC combine (+ optional next RMSNorm) in one pass.

        Returns `None` if ineligible so the caller falls back cleanly to unfused `mlp()` + combine.
        """
        if not (
            is_gpu
            and self.H == 2048
            and self.cfg.num_experts_per_tok == 8
            and getattr(self, "_dn_s_out_all", None) is None
            and hidden_states.dtype == mx.bfloat16
            and hyper_in.dtype == mx.bfloat16
            and inj.dtype == mx.bfloat16
            and (next_norm_w is None or next_norm_w.dtype == mx.bfloat16)
        ):
            return None
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = x.shape[0]
        k = 8
        if self._split_experts is not None:
            if not (N * k >= 1024 and _has_mpp()):
                return None
            sh_g, sh_u = self.shared_gu_fused(x)
            sh = self.shared_down(_shared_swiglu_c(sh_g, sh_u))
            sh = _fa_gate_c(sh, _steering_linear(x, self.shared_gate_w))
            part, top_w = moe_route(x, self.router_w, k, min(k, self.E - 1), self.cfg.norm_topk_prob, is_gpu=True)
            return self._split_experts.forward_mpp_fused_hc(x, part, top_w, sh, hyper_in, inj, next_norm_w)
        if not self._fast_moe:
            return None
        slots = 16384 if _has_mpp() else 4096
        if N * k > slots:
            return None

        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(_shared_swiglu_c(sh_g, sh_u))
        sh = _fa_gate_c(sh, _steering_linear(x, self.shared_gate_w))
        part, top_w = moe_route(x, self.router_w, k, min(k, self.E - 1), self.cfg.norm_topk_prob, is_gpu=True)
        dn_out = self._fast_experts_raw(x, part, is_gpu=True)

        with_norm = next_norm_w is not None
        nw = next_norm_w if with_norm else inj  # dummy non-null buffer when WITH_NORM=False
        norm_shape = hyper_in.shape if with_norm else (1,)
        h_out, h_norm_out = _q4_moe_reduce_hc_combine_norm_k(
            inputs=[dn_out, top_w, sh, hyper_in, inj, nw],
            template=[("WITH_NORM", with_norm)],
            grid=(N * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hyper_in.shape, norm_shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return h_out, (h_norm_out if with_norm else None)

    def _stream_experts(self, x: mx.array, part: mx.array, top_w: mx.array, sh: mx.array) -> mx.array:
        N, H = x.shape
        k = part.shape[1]
        # Stream one expert at a time, then restore router order for the same reduction as whole packs.
        ids = np.asarray(part).reshape(-1)
        xr_all = _rot_apply_vec(x, self.gu_s_in, transpose=False)
        positions, outputs = [], []
        for e in np.unique(ids):
            pos = np.flatnonzero(ids == e)
            tok = mx.array(pos // k, dtype=mx.int32)
            y = self._run_one_expert(e, x[tok], xr_all[tok], N * k).astype(mx.float32)
            if self.gu_slot[e] < 0:
                # Break the lazy graph's references to cold weights before staging another expert.
                mx.eval(y)
            positions.append(pos)
            outputs.append(y)
        order = mx.array(np.argsort(np.concatenate(positions)), dtype=mx.int32)
        routed = mx.concatenate(outputs)[order]
        return _moe_reduce_c(routed, top_w, sh, N, k, H)

    def __call__(self, hidden_states: mx.array, *, is_gpu: bool | None = None) -> mx.array:
        """Apply shared + top-k routed experts to `hidden_states[B, T, H]`."""
        if is_gpu is None:
            is_gpu = mx.default_device() == mx.gpu
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = x.shape[0]
        k = self.cfg.num_experts_per_tok
        kth = min(k, self.E - 1)  # argpartition needs an in-range index even when routing to every expert.

        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(_shared_swiglu_c(sh_g, sh_u))
        sh = _fa_gate_c(sh, _steering_linear(x, self.shared_gate_w))

        part, top_w = moe_route(x, self.router_w, k, kth, self.cfg.norm_topk_prob, is_gpu=is_gpu)

        if self._fast_moe:
            # The sorted MPP planner uses 32-bit slot indices; allow up to 2048-token chunks on M5/M6.
            slots = 4096 if is_gpu else _MAX_ROUTED_SLOTS
            if is_gpu and N * k > slots and _has_mpp():
                slots = 16384
            chunk_n = max(1, slots // k)
            if N <= chunk_n:
                return self._fast_experts(x, part, top_w, sh, is_gpu=is_gpu).reshape(B, T, H)
            chunks = [
                self._fast_experts(x[s : s + chunk_n], part[s : s + chunk_n], top_w[s : s + chunk_n], sh[s : s + chunk_n], is_gpu=is_gpu)
                for s in range(0, N, chunk_n)
            ]
            return mx.concatenate(chunks).reshape(B, T, H)

        if self._split_experts is not None:
            # A final single-token chunk uses the original T=1 reduction order.
            block = max(1, _MAX_ROUTED_SLOTS // k)
            tail = N % block
            if N > block and 0 < tail * k <= 8:
                main = self._split_experts(x[:-tail], part[:-tail], top_w[:-tail], sh[:-tail])
                last = self._split_experts(x[-tail:], part[-tail:], top_w[-tail:], sh[-tail:])
                return mx.concatenate([main, last]).reshape(B, T, H)
            return self._split_experts(x, part, top_w, sh).reshape(B, T, H)

        chunk_n = max(1, _MAX_ROUTED_SLOTS // k) if self._streamed_sides else N
        if N <= chunk_n:
            return self._stream_experts(x, part, top_w, sh).reshape(B, T, H)
        chunks = [
            self._stream_experts(x[s : s + chunk_n], part[s : s + chunk_n], top_w[s : s + chunk_n], sh[s : s + chunk_n])
            for s in range(0, N, chunk_n)
        ]
        return mx.concatenate(chunks).reshape(B, T, H)


__all__ = [
    "PackedQwen4MoEMLX",
    "_FAST_MOE_FMTS",
    "_MAX_ROUTED_SLOTS",
    "_StreamedMoESide",
    "_rotate_expert_output",
    "_single_expert_plan",
]
