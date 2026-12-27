"""Unified single-launch multi-format Metal 4 MoE (`UnifiedMoESide`) kernels.

Shared by Qwen4-35B-A3B (256 periodic/scalar experts) and Inkling-2-Mini (128 experts)
without importing either model package.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Iterable, Sequence

import mlx.core as mx
import numpy as np

from .format_metadata import rtr_wpr

from .dense_stage import (
    FMT_ID,
    _CANONICAL_PERIODIC_FIDS,
    _FIBER128_HDR,
    _NEW_RTR,
    _PERIODIC_FAST_SPECS,
    _RTR_ARGS,
    _RTR_FORMAT,
    _can_stage_rtr,
    _emit_decode_ch16,
    _emit_rtr_bindings,
    _emit_rtr_tables,
    _emit_scalar_mma,
    _has_mpp,
    _is_m4,
    _lut_inputs,
    _rtr_params,
    _rtr_value,
    _trellis_wpr,
    _u32,
)
from .trellis_dense import HASH_MULT_HEX, _TrellisWindow


def _use_fiber128() -> bool:
    return os.environ.get("LAMQ_QWEN4_FIBER128", "1").strip().lower() not in ("0", "false", "no", "off")


def _moe_periodic_lut_layout(fids: tuple[int, ...]) -> dict[int, tuple[str, int, int]]:
    """Map periodic scalar `fid -> (kind, offset_halfs, size_halfs)` for multi-weight decode LUTs."""
    scalar = _moe_scalar_fids(fids)
    layout: dict[int, tuple[str, int, int]] = {}
    off = 0
    for fid in scalar:
        if fid in (4, 5):
            # rtr2 and rtr3 use dedicated lut_rtr2 (Fiber128) and lut_rtr3 (rtr3_g2) bindings.
            continue
        fmt = _RTR_FORMAT[fid]
        spec = _PERIODIC_FAST_SPECS.get(fmt)
        if spec is not None:
            _, kind, _ = spec
            sz = 32768 if kind == "g2" else 65536
            layout[fid] = (kind, off, sz)
            off += sz
        else:
            layout[fid] = ("scalar", off, 4096)
            off += 4096
    return layout


def build_moe_decode_luts(
    fast_luts: dict[str, mx.array],
    fids: tuple[int, ...],
    *,
    staged: bool = False,
    fiber128: bool = True,
) -> list[mx.array]:
    """Build decode LUT argument list for `_make_unified_moe_kernel` (cached per `fast_luts`)."""
    tables = _lut_inputs(fast_luts, staged=staged)
    use_f128 = bool(fiber128) and not staged
    scalar_fids = _moe_scalar_fids(fids)
    if use_f128:
        if "rtr2_f128" in fast_luts:
            tables[4] = fast_luts["rtr2_f128"]
        if scalar_fids:
            cache = fast_luts.setdefault("_moe_f128_cache", {})
            packed = cache.get(fids)
            if packed is None:
                layout = _moe_periodic_lut_layout(fids)
                parts: list[mx.array] = []
                for fid, (kind, _, sz) in layout.items():
                    fmt = _RTR_FORMAT[fid]
                    key = _PERIODIC_FAST_SPECS[fmt][0] if kind != "scalar" else fmt
                    arr = fast_luts.get(key)
                    if arr is not None and int(arr.size) == sz:
                        parts.append(arr.reshape(sz))
                    else:
                        parts.append(mx.zeros((sz,), dtype=mx.float16))
                if parts:
                    packed = mx.concatenate(parts) if len(parts) > 1 else parts[0]
                    mx.eval(packed)
                else:
                    packed = mx.zeros((512,), dtype=mx.float16)
                    mx.eval(packed)
                cache[fids] = packed
            tables[-1] = packed
    elif scalar_fids:
        empty = mx.zeros((4096,), dtype=mx.float16)
        parts = [
            fast_luts[_RTR_FORMAT[f]].reshape(4096)
            if (_RTR_FORMAT[f] in fast_luts and int(fast_luts[_RTR_FORMAT[f]].size) == 4096)
            else empty
            for f in scalar_fids
        ]
        packed = mx.concatenate(parts) if len(parts) > 1 else parts[0]
        mx.eval(packed)
        tables[-1] = packed
    return tables


def _moe_kernel_fids(present: Iterable[int], n_cols: int) -> tuple[int, ...]:
    """Share scalar periodic shaders across layers while preserving the legacy decoders."""
    fids = set(present)
    supported = _CANONICAL_PERIODIC_FIDS | {FMT_ID["rtr5"], FMT_ID["nvfp4"]}
    if _NEW_RTR.intersection(fids) and fids <= supported:
        for fid in _CANONICAL_PERIODIC_FIDS - fids:
            try:
                # Only emit branches with whole 32-bit words per row at this width.
                rtr_wpr(n_cols, _RTR_FORMAT[fid])
            except ValueError:
                continue
            fids.add(fid)
    return tuple(sorted(fids))


def _moe_scalar_fids(fids: tuple[int, ...]) -> tuple[int, ...]:
    # Mixed periodic sides share a compact device buffer of 4096-entry tables,
    # including the fixed-rate scalar slabs. Its order also fixes shader offsets.
    return tuple(f for f in fids if f in _RTR_FORMAT) if _NEW_RTR.intersection(fids) else ()


def _moe_scalar_lut(fids: tuple[int, ...], fid: int) -> str | None:
    scalar = _moe_scalar_fids(fids)
    if fid in scalar:
        return f"(scalar_luts + {scalar.index(fid) * 4096}u)"
    return None


# ----------------------------------------------------------------------------- Unified 1-Launch Multi-Format MoE

def _build_unified_moe_metal(
    n: int,
    fids: tuple[int, ...],
    t_mode: str,
    rps: int,
    sg: int,
    n_rg: int = 1,
    lpr: int | None = None,
    stage_rtr: bool = False,
    sentinel_safe: bool = True,
    fiber128: bool = True,
) -> tuple[str, str, str, list[str]]:
    """Build MSL `(name, header, source, in_names)` for a single-launch `UnifiedMoESide` kernel."""
    if lpr is None:
        lpr = 8 if (t_mode in ("grouped", "grouped_sorted", "grouped_sorted_tok") or n == 1152) else 16
    assert n % 16 == 0
    lpr = math.gcd(n // 16, lpr)
    iters = n // (lpr * 16)
    groups_per_simd = 32 // lpr
    shift_lane = int(round(math.log2(lpr)))
    mask_lane = lpr - 1
    has_ht1 = 0 in fids
    has_ht2 = 1 in fids
    has_ht3 = 2 in fids
    has_nv = 7 in fids
    use_f128 = bool(fiber128) and not stage_rtr
    f128_layout = _moe_periodic_lut_layout(fids) if use_f128 else {}
    need_f128_hdr = use_f128 and (4 in fids or any(k == "f128" for k, _, _ in f128_layout.values()))

    def _decode_kwargs(fid: int) -> dict:
        if use_f128:
            if fid == 4:
                return {"item_lut": None, "acc_f32": bool(_moe_scalar_fids(fids)), "fiber128_rtr2": True}
            if fid == 5:
                return {"item_lut": None, "acc_f32": bool(_moe_scalar_fids(fids))}
            if fid in f128_layout:
                kind, off, _ = f128_layout[fid]
                ptr = f"(scalar_luts + {off}u)"
                if kind == "scalar":
                    return {"item_lut": ptr, "acc_f32": False}
                return {"item_lut": None, "periodic_fast_lut": (kind, ptr)}
            return {"item_lut": None, "acc_f32": False}
        return {
            "item_lut": None if (n >= 1024 and fid in (4, 5)) else _moe_scalar_lut(fids, fid),
            "acc_f32": bool(_moe_scalar_fids(fids)) and n >= 1024 and fid in (4, 5),
        }

    if t_mode in ("grouped", "grouped_sorted", "grouped_sorted_tok"):
        # Pre-planned lean half-warp mc=4 with low-register 2-pass c3/c4 and zero compaction inside MoE!
        is_sorted = t_mode != "grouped"
        has_tok_map = t_mode == "grouped_sorted_tok"
        H = [f"#define SG {sg}u\n#define RPS {rps}u\n"]
        if need_f128_hdr:
            H.append(_FIBER128_HDR)
        ha = H.append
        slot_param = "uint base" if is_sorted else "uint x_div, uint packed"
        for fid in fids:
            for c_val in (1, 2, 3, 4):
                inner_rps = (rps // 2) if (c_val >= 3 and rps >= 4) else rps
                n_passes = rps // inner_rps
                tok_param = ("".join(f"uint xr{b}, " for b in range(c_val))) if has_tok_map else ""
                if fid == 7:
                    wpr_nv, spr_nv = n // 8, n // 16
                    ha(
                        f"inline void umoe_pp7_c{c_val}("
                        "const device half* x_raw, const device uint* ecodes, const device uchar* env_scales, float eouter, "
                        "const threadgroup half2* tg_e2m1p, const threadgroup half* tg_e4m3, "
                        f"device float* y, {tok_param}uint r0, uint m_rows, uint y_stride, {slot_param}, uint hl) {{"
                    )
                    for b in range(c_val):
                        if has_tok_map:
                            ha(f"    const uint s{b} = base + {b}u;")
                            ha(f"    const device half* xp{b} = x_raw + (ulong)xr{b} * {n}u;")
                        elif is_sorted:
                            ha(f"    const uint s{b} = base + {b}u;")
                            ha(f"    const device half* xp{b} = x_raw + (ulong)s{b} * {n}u;")
                        else:
                            ha(f"    const uint s{b} = (packed >> {b * 8}u) & 0xFFu;")
                            ha(f"    const device half* xp{b} = x_raw + (ulong)((x_div == 1u) ? s{b} : ((x_div == 8u) ? (s{b} >> 3) : (s{b} / x_div))) * {n}u;")
                    if n_passes > 1:
                        ha(f"    for (uint pp = 0; pp < {n_passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner_rps}u;")
                    else:
                        ha("    { const uint rb0 = r0;")
                    for b in range(c_val):
                        ha(f"        float acc{b}[{inner_rps}]; for (uint r = 0; r < {inner_rps}u; r++) acc{b}[r] = 0.0f;")
                    ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
                    ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
                    for b in range(c_val):
                        ha(f"            half4 x{b}[4];")
                        for q in range(4):
                            ha(f"            x{b}[{q}] = *(const device half4*)(xp{b} + col0 + {q * 4}u);")
                    ha(f"            #pragma unroll\n            for (uint r = 0; r < {inner_rps}u; r++) {{")
                    ha("                const uint row = min(rb0 + r, m_rows - 1u);")
                    ha(f"                const uint2 ab = *(const device uint2*)(ecodes + (ulong)row * {wpr_nv}u + 2u * c);")
                    ha(f"                const float bsc = (float)tg_e4m3[env_scales[(ulong)row * {spr_nv}u + c]];")
                    ha("                const half4 wv0 = half4(tg_e2m1p[ab.x & 255u], tg_e2m1p[(ab.x >> 8u) & 255u]);")
                    ha("                const half4 wv1 = half4(tg_e2m1p[(ab.x >> 16u) & 255u], tg_e2m1p[ab.x >> 24u]);")
                    ha("                const half4 wv2 = half4(tg_e2m1p[ab.y & 255u], tg_e2m1p[(ab.y >> 8u) & 255u]);")
                    ha("                const half4 wv3 = half4(tg_e2m1p[(ab.y >> 16u) & 255u], tg_e2m1p[ab.y >> 24u]);")
                    for b in range(c_val):
                        ha(f"                {{ half4 s = wv0 * x{b}[0]; s = fma(wv1, x{b}[1], s); s = fma(wv2, x{b}[2], s); s = fma(wv3, x{b}[3], s); half2 s2 = s.xy + s.zw; acc{b}[r] += float(s2.x + s2.y) * bsc; }}")
                    ha("            }")
                    ha("        }")
                    ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner_rps}u; r++) {{")
                    for b in range(c_val):
                        ha(f"            float sv{b} = acc{b}[r];")
                        st = lpr // 2
                        while st >= 1:
                            ha(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                            st //= 2
                        ha(f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b} * eouter;")
                    ha("        }")
                    ha("    }")
                    ha("}")
                    continue
                ha(
                    f"inline void umoe_pp{fid}_c{c_val}("
                    "const device half* x, const device uint* ecodes, const device half* escales, "
                    "const threadgroup half4* tg_ht1, const threadgroup half4* tg_ht2, const threadgroup half2* tg_ht3, "
                    f"{_rtr_params(stage_rtr)}const device half* scalar_luts, "
                    f"device float* y, {tok_param}uint r0, uint m_rows, uint y_stride, {slot_param}, uint hl) {{"
                )
                for b in range(c_val):
                    if has_tok_map:
                        ha(f"    const uint s{b} = base + {b}u;")
                        ha(f"    const device half* xp{b} = x + (ulong)xr{b} * {n}u;")
                    elif is_sorted:
                        ha(f"    const uint s{b} = base + {b}u;")
                        ha(f"    const device half* xp{b} = x + (ulong)s{b} * {n}u;")
                    else:
                        ha(f"    const uint s{b} = (packed >> {b * 8}u) & 0xFFu;")
                        ha(f"    const device half* xp{b} = x + (ulong)(s{b} / x_div) * {n}u;")
                if n_passes > 1:
                    ha(f"    for (uint pp = 0; pp < {n_passes}u; pp++) {{ const uint rb0 = r0 + pp * {inner_rps}u;")
                else:
                    ha("    { const uint rb0 = r0;")
                for b in range(c_val):
                    ha(f"        float acc{b}[{inner_rps}]; for (uint r = 0; r < {inner_rps}u; r++) acc{b}[r] = 0.0f;")
                ha(f"        for (uint it = 0; it < {iters}u; it++) {{")
                ha(f"            const uint c = hl + {lpr}u * it, col0 = c * 16u;")
                for b in range(c_val):
                    ha(f"            half4 x{b}[4];")
                    for q in range(4):
                        ha(f"            x{b}[{q}] = *(const device half4*)(xp{b} + col0 + {q * 4}u);")
                wpr_c = _trellis_wpr(n, fid)
                ha(f"            #pragma unroll\n            for (uint r = 0; r < {inner_rps}u; r++) {{")
                ha("                const uint row = min(rb0 + r, m_rows - 1u);")
                _emit_decode_ch16(
                    ha,
                    fid,
                    n,
                    ptr_expr=f"ecodes + (ulong)row * {wpr_c}u",
                    wpr_expr=f"{wpr_c}u",
                    stage_rtr=stage_rtr,
                    mode="dot",
                    t_or_c=c_val,
                    x_expr_fn=lambda b, q: f"x{b}[{q}]",
                    acc_expr_fn=lambda b: f"acc{b}[r]",
                    **_decode_kwargs(fid),
                )
                ha("            }")
                ha("        }")
                ha(f"        #pragma unroll\n        for (uint r = 0; r < {inner_rps}u; r++) {{")
                ha("            const float sc = (float)escales[min(rb0 + r, m_rows - 1u)];")
                for b in range(c_val):
                    ha(f"            float sv{b} = acc{b}[r];")
                    st = lpr // 2
                    while st >= 1:
                        ha(f"            sv{b} += simd_shuffle_xor(sv{b}, {st}u);")
                        st //= 2
                    ha(f"            if (hl == 0u && rb0 + r < m_rows) y[(ulong)s{b} * y_stride + rb0 + r] = sv{b} * sc;")
                ha("        }")
                ha("    }")
                ha("}")

        L = []
        a = L.append
        a("const uint tg = threadgroup_position_in_grid.x;")
        a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
        a(f"const uint hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u, tid = simd * 32u + lane;")
        a("const uint m_rows = meta[0], x_div = meta[1], ntg = meta[2];")
        if n_rg > 1:
            a(f"const uint rg_sz = m_rows / {n_rg}u;")
        if has_ht1:
            a(f"threadgroup half4 tg_ht1[512]; for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht1[idx] = half4(lut_ht1[4u*idx], lut_ht1[4u*idx+1u], lut_ht1[4u*idx+2u], lut_ht1[4u*idx+3u]);")
        else:
            a("threadgroup half4 tg_ht1[1];")
        if has_ht2:
            a(f"threadgroup half4 tg_ht2[512]; for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht2[idx] = half4(lut_ht2[4u*idx], lut_ht2[4u*idx+1u], lut_ht2[4u*idx+2u], lut_ht2[4u*idx+3u]);")
        else:
            a("threadgroup half4 tg_ht2[1];")
        if has_ht3:
            a(f"threadgroup half2 tg_ht3[1024]; for (uint idx = tid; idx < 1024u; idx += {sg * 32}u) tg_ht3[idx] = half2(lut_ht3[2u*idx], lut_ht3[2u*idx+1u]);")
        else:
            a("threadgroup half2 tg_ht3[1];")
        if has_nv:
            a(f"threadgroup half2 tg_e2m1p[256]; threadgroup half tg_e4m3[256]; for (uint idx = tid; idx < 256u; idx += {sg * 32}u) {{ tg_e2m1p[idx] = half2(lut_e2m1[idx & 15u], lut_e2m1[idx >> 4u]); tg_e4m3[idx] = lut_e4m3[idx]; }}")
        _emit_rtr_bindings(a, fids, "tid", sg * 32, stage_rtr)
        if has_ht1 or has_ht2 or has_ht3 or has_nv or stage_rtr:
            a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("const uint n_act = meta[3];" if is_sorted else "const uint n_act = plan[0];")
        a("const uint blocks_per_u = (m_rows + RPS - 1u) / RPS;")
        a("const uint total_blocks = n_act * blocks_per_u;")
        a(f"const uint blocks_per_tg = SG * {groups_per_simd}u;")
        a("for (uint rb_i = tg; rb_i * blocks_per_tg < total_blocks; rb_i += ntg) {")
        a(f"    const uint gb = rb_i * blocks_per_tg + simd * {groups_per_simd}u + hw;")
        a("    if (gb >= total_blocks) continue;")
        a("    const uint u = gb / blocks_per_u, r0 = (gb - u * blocks_per_u) * RPS;")
        if is_sorted:
            a("    const uint eid = plan[u * 3u + 0u], p0 = plan[u * 3u + 1u], cnt = plan[u * 3u + 2u];")
        else:
            a("    const uint ec = plan[1u + u], eid = ec & 0xFFu, cnt = ec >> 8u, p0 = plan[meta[3] + u];")
        if has_tok_map:
            a("    const uint rx0 = slot_tok[p0];")
            a("    const uint rx1 = (cnt > 1u) ? slot_tok[p0 + 1u] : 0u;")
            a("    const uint rx2 = (cnt > 2u) ? slot_tok[p0 + 2u] : 0u;")
            a("    const uint rx3 = (cnt > 3u) ? slot_tok[p0 + 3u] : 0u;")
        if n_rg > 1:
            a(f"    const uint rg = r0 / rg_sz, r_loc = r0 - rg * rg_sz, idx_rg = eid * {n_rg}u + rg;")
            a("    const uint fid = exp_fid[idx_rg], m_grp = rg_sz;")
            a("    const device uint* ecodes = codes + exp_code_off[idx_rg];")
            a("    const device half* escales = scales + exp_scale_off[idx_rg];")
            a("    device float* y_ptr = y + rg * rg_sz;")
        else:
            a("    const uint r_loc = r0, m_grp = m_rows;")
            a("    const uint fid = exp_fid[eid];")
            a("    const device uint* ecodes = codes + exp_code_off[eid];")
            a("    const device half* escales = scales + exp_scale_off[eid];")
            a("    device float* y_ptr = y;")
        slot_arg = "p0" if is_sorted else "x_div, p0"
        def _targs(c_val: int) -> str:
            return ("".join(f"rx{b}, " for b in range(c_val))) if has_tok_map else ""
        a("    switch (fid) {")
        for fid in fids:
            a(f"        case {fid}u:")
            if fid == 7:
                a("            { const device uchar* env_s = nv_scales + exp_nv_scale_off[eid]; const float eout = nv_outer[eid];")
                a(f"              if (cnt == 1u) umoe_pp7_c1(x_raw, ecodes, env_s, eout, tg_e2m1p, tg_e4m3, y_ptr, {_targs(1)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"              else if (cnt == 2u) umoe_pp7_c2(x_raw, ecodes, env_s, eout, tg_e2m1p, tg_e4m3, y_ptr, {_targs(2)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"              else if (cnt == 3u) umoe_pp7_c3(x_raw, ecodes, env_s, eout, tg_e2m1p, tg_e4m3, y_ptr, {_targs(3)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"              else umoe_pp7_c4(x_raw, ecodes, env_s, eout, tg_e2m1p, tg_e4m3, y_ptr, {_targs(4)}r_loc, m_grp, m_rows, {slot_arg}, hl); }}")
            else:
                a(f"            if (cnt == 1u) umoe_pp{fid}_c1(x, ecodes, escales, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_ptr, {_targs(1)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"            else if (cnt == 2u) umoe_pp{fid}_c2(x, ecodes, escales, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_ptr, {_targs(2)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"            else if (cnt == 3u) umoe_pp{fid}_c3(x, ecodes, escales, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_ptr, {_targs(3)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
                a(f"            else umoe_pp{fid}_c4(x, ecodes, escales, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_ptr, {_targs(4)}r_loc, m_grp, m_rows, {slot_arg}, hl);")
            a("            break;")
        a("    }")
        a("}")
        in_names = ["x", "codes", "scales", "exp_fid", "exp_code_off", "exp_scale_off", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "plan", "meta"]
        if has_tok_map:
            in_names.append("slot_tok")
        if has_nv:
            in_names += ["x_raw", "nv_scales", "exp_nv_scale_off", "nv_outer", "lut_e2m1", "lut_e4m3"]
        tag = "_".join(str(f) for f in fids)
        nv_sfx = "_nvp2" if has_nv else ""
        mode_sfx = {"grouped": "", "grouped_sorted": "_gs", "grouped_sorted_tok": "_gst"}[t_mode]
        f128_sfx = "_f128" if use_f128 else ""
        name = f"ink_umoe_pp{mode_sfx}_n{n}_f{tag}_r{rps}_s{sg}_l{lpr}_rg{n_rg}_rtr{int(stage_rtr)}{nv_sfx}{f128_sfx}"
        return name, "\n".join(H), "\n".join(L), in_names

    # t1: ultra-fast half-warp c1 kernel (up to 8 active experts, sentinel-safe compaction)
    H = [f"#define SG {sg}u\n#define RPS {rps}u\n"]
    if need_f128_hdr:
        H.append(_FIBER128_HDR)
    ha = H.append
    for fid in fids:
        if fid == 7:
            wpr_nv, spr_nv = n // 8, n // 16
            ha(
                "inline void umoe_f7_c1("
                "const device half* x_raw, const device uint* ecodes, const device uchar* env_scales, float eouter, "
                "const threadgroup half* tg_e2m1, const threadgroup half* tg_e4m3, "
                "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint s0, uint hl) {"
            )
            ha(f"    const device half* xp0 = x_raw + (ulong)((x_div == 1u) ? s0 : (s0 / x_div)) * {n}u;")
            ha("    float acc0[RPS]; for (uint r = 0; r < RPS; r++) acc0[r] = 0.0f;")
            ha(f"    for (uint it = 0; it < {iters}u; it++) {{")
            ha(f"        const uint c = hl + {lpr}u * it;")
            ha("        const uint col0 = c * 16u;")
            ha("        float4 x0[4];")
            for q in range(4):
                ha(f"        x0[{q}] = float4(*(const device half4*)(xp0 + col0 + {q * 4}u));")
            ha("        #pragma unroll")
            ha("        for (uint r = 0; r < RPS; r++) {")
            ha("            const uint row = min(r0 + r, m_rows - 1u);")
            ha(f"            const device uint* p = ecodes + (ulong)row * {wpr_nv}u + 2u * c;")
            ha("            const uint u0 = p[0], u1 = p[1];")
            ha(f"            const float bsc = (float)tg_e4m3[env_scales[(ulong)row * {spr_nv}u + c]];")
            ha("            const float4 wv0 = float4(tg_e2m1[u0 & 15u], tg_e2m1[(u0 >> 4u) & 15u], tg_e2m1[(u0 >> 8u) & 15u], tg_e2m1[(u0 >> 12u) & 15u]);")
            ha("            const float4 wv1 = float4(tg_e2m1[(u0 >> 16u) & 15u], tg_e2m1[(u0 >> 20u) & 15u], tg_e2m1[(u0 >> 24u) & 15u], tg_e2m1[u0 >> 28u]);")
            ha("            const float4 wv2 = float4(tg_e2m1[u1 & 15u], tg_e2m1[(u1 >> 4u) & 15u], tg_e2m1[(u1 >> 8u) & 15u], tg_e2m1[(u1 >> 12u) & 15u]);")
            ha("            const float4 wv3 = float4(tg_e2m1[(u1 >> 16u) & 15u], tg_e2m1[(u1 >> 20u) & 15u], tg_e2m1[(u1 >> 24u) & 15u], tg_e2m1[u1 >> 28u]);")
            ha("            acc0[r] += (dot(wv0, x0[0]) + dot(wv1, x0[1]) + dot(wv2, x0[2]) + dot(wv3, x0[3])) * bsc;")
            ha("        }")
            ha("    }")
            ha("    #pragma unroll")
            ha("    for (uint r = 0; r < RPS; r++) {")
            ha("        float sv0 = acc0[r];")
            st = lpr // 2
            while st >= 1:
                ha(f"        sv0 += simd_shuffle_xor(sv0, {st}u);")
                st //= 2
            ha("        if (hl == 0u && r0 + r < m_rows) y[(ulong)s0 * y_stride + r0 + r] = sv0 * eouter;")
            ha("    }")
            ha("}")
            continue
        ha(
            f"inline void umoe_f{fid}_c1("
            "const device half* x, const device uint* ecodes, const device half* escales, "
            "const threadgroup half4* tg_ht1, const threadgroup half4* tg_ht2, const threadgroup half2* tg_ht3, "
            f"{_rtr_params(stage_rtr)}const device half* scalar_luts, "
            "device float* y, uint r0, uint m_rows, uint y_stride, uint x_div, uint s0, uint hl) {"
        )
        ha(f"    const device half* xp0 = x + (ulong)((x_div == 1u) ? s0 : (s0 / x_div)) * {n}u;")
        ha("    float acc0[RPS]; for (uint r = 0; r < RPS; r++) acc0[r] = 0.0f;")
        ha(f"    for (uint it = 0; it < {iters}u; it++) {{")
        ha(f"        const uint c = hl + {lpr}u * it;")
        ha("        const uint col0 = c * 16u;")
        ha("        half4 x0[4];")
        for q in range(4):
            ha(f"        x0[{q}] = *(const device half4*)(xp0 + col0 + {q * 4}u);")
        wpr_c = _trellis_wpr(n, fid)
        ha("        #pragma unroll")
        ha("        for (uint r = 0; r < RPS; r++) {")
        ha("            const uint row = min(r0 + r, m_rows - 1u);")
        _emit_decode_ch16(
            ha,
            fid,
            n,
            ptr_expr=f"ecodes + (ulong)row * {wpr_c}u",
            wpr_expr=f"{wpr_c}u",
            stage_rtr=stage_rtr,
            mode="dot",
            t_or_c=1,
            x_expr_fn=lambda b, q: f"x0[{q}]",
            acc_expr_fn=lambda b: "acc0[r]",
            **_decode_kwargs(fid),
        )
        ha("        }")
        ha("    }")
        ha("    #pragma unroll")
        ha("    for (uint r = 0; r < RPS; r++) {")
        ha("        const float sc = (float)escales[min(r0 + r, m_rows - 1u)];")
        ha("        float sv0 = acc0[r];")
        st = lpr // 2
        while st >= 1:
            ha(f"        sv0 += simd_shuffle_xor(sv0, {st}u);")
            st //= 2
        ha("        if (hl == 0u && r0 + r < m_rows) y[(ulong)s0 * y_stride + r0 + r] = sv0 * sc;")
        ha("    }")
        ha("}")

    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a(f"const uint hw = lane >> {shift_lane}u, hl = lane & {mask_lane}u;")
    a("const uint tid = simd * 32u + lane;")
    a("const uint m_rows = meta[0], n_slots = meta[1], x_div = meta[2], ntg = meta[3];")
    if n_rg > 1:
        a(f"const uint rg_sz = m_rows / {n_rg}u;")
    if has_ht1:
        a(f"threadgroup half4 tg_ht1[512]; for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht1[idx] = half4(lut_ht1[4u*idx], lut_ht1[4u*idx+1u], lut_ht1[4u*idx+2u], lut_ht1[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht1[1];")
    if has_ht2:
        a(f"threadgroup half4 tg_ht2[512]; for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht2[idx] = half4(lut_ht2[4u*idx], lut_ht2[4u*idx+1u], lut_ht2[4u*idx+2u], lut_ht2[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht2[1];")
    if has_ht3:
        a(f"threadgroup half2 tg_ht3[1024]; for (uint idx = tid; idx < 1024u; idx += {sg * 32}u) tg_ht3[idx] = half2(lut_ht3[2u*idx], lut_ht3[2u*idx+1u]);")
    else:
        a("threadgroup half2 tg_ht3[1];")
    if has_nv:
        a(f"threadgroup half tg_e2m1[16]; threadgroup half tg_e4m3[256]; if (tid < 16u) tg_e2m1[tid] = lut_e2m1[tid]; for (uint idx = tid; idx < 256u; idx += {sg * 32}u) tg_e4m3[idx] = lut_e4m3[idx];")
    _emit_rtr_bindings(a, fids, "tid", sg * 32, stage_rtr)
    if sentinel_safe:
        a("threadgroup uint tg_valid[8], tg_nv;")
        a("if (tid == 0u) { uint nv = 0u; for (uint s = 0u; s < n_slots; s++) { if (expert_ids[s] != 0xFFFFFFFFu) tg_valid[nv++] = s; } tg_nv = nv; }")
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("const uint blocks_per_u = (m_rows + RPS - 1u) / RPS;")
        a("const uint total_blocks = tg_nv * blocks_per_u;")
    else:
        if has_ht1 or has_ht2 or has_ht3 or has_nv or stage_rtr:
            a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("const uint blocks_per_u = (m_rows + RPS - 1u) / RPS;")
        a("const uint total_blocks = n_slots * blocks_per_u;")
    a(f"const uint blocks_per_tg = SG * {groups_per_simd}u;")
    a("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
    a(f"    const uint gb = rb * blocks_per_tg + simd * {groups_per_simd}u + hw;")
    a("    if (gb >= total_blocks) continue;")
    a("    const uint ui = gb / blocks_per_u;")
    a("    const uint u = tg_valid[ui];" if sentinel_safe else "    const uint u = ui;")
    a("    const uint r0 = (gb - ui * blocks_per_u) * RPS;")
    a("    const uint eid = expert_ids[u];")
    if n_rg > 1:
        a(f"    const uint rg = r0 / rg_sz, r_loc = r0 - rg * rg_sz, idx_rg = eid * {n_rg}u + rg;")
        a("    const uint fid = exp_fid[idx_rg], m_grp = rg_sz;")
        a("    const device uint* ecodes = codes + exp_code_off[idx_rg];")
        a("    const device half* escales = scales + exp_scale_off[idx_rg];")
        a("    device float* y_ptr = y + rg * rg_sz;")
    else:
        a("    const uint r_loc = r0, m_grp = m_rows;")
        a("    const uint fid = exp_fid[eid];")
        a("    const device uint* ecodes = codes + exp_code_off[eid];")
        a("    const device half* escales = scales + exp_scale_off[eid];")
        a("    device float* y_ptr = y;")
    a("    switch (fid) {")
    for fid in fids:
        if fid == 7:
            a("        case 7u: umoe_f7_c1(x_raw, ecodes, nv_scales + exp_nv_scale_off[eid], nv_outer[eid], tg_e2m1, tg_e4m3, y_ptr, r_loc, m_grp, m_rows, x_div, u, hl); break;")
        else:
            a(f"        case {fid}u: umoe_f{fid}_c1(x, ecodes, escales, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_ptr, r_loc, m_grp, m_rows, x_div, u, hl); break;")
    a("    }")
    a("}")

    in_names = ["x", "codes", "scales", "exp_fid", "exp_code_off", "exp_scale_off", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "expert_ids", "meta"]
    if has_nv:
        in_names += ["x_raw", "nv_scales", "exp_nv_scale_off", "nv_outer", "lut_e2m1", "lut_e4m3"]
    tag = "_".join(str(f) for f in fids)
    ns_sfx = "" if sentinel_safe else "_ns"
    f128_sfx = "_f128" if use_f128 else ""
    name = f"ink_umoe_t1_n{n}_f{tag}_r{rps}_s{sg}_rg{n_rg}_rtr{int(stage_rtr)}{ns_sfx}{f128_sfx}"
    return name, "\n".join(H), "\n".join(L), in_names


@lru_cache(maxsize=64)
def _make_unified_moe_kernel(
    n: int,
    fids: tuple[int, ...],
    t_mode: str,
    rps: int,
    sg: int,
    n_rg: int = 1,
    lpr: int | None = None,
    stage_rtr: bool = False,
    sentinel_safe: bool = True,
    fiber128: bool = True,
):
    """Single-launch MoE kernel for hashed, scalar (including periodic), and NVFP4 slabs."""
    name, header, source, in_names = _build_unified_moe_metal(
        n, fids, t_mode, rps, sg, n_rg=n_rg, lpr=lpr, stage_rtr=stage_rtr,
        sentinel_safe=sentinel_safe, fiber128=fiber128,
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["y"],
        header=header,
        source=source,
    )


_UMOE_BUF_TYPES: dict[str, str] = {
    "x": "const device half*",
    "codes": "const device uint*",
    "scales": "const device half*",
    "exp_fid": "const device uint*",
    "exp_code_off": "const device uint*",
    "exp_scale_off": "const device uint*",
    "lut_ht1": "const device half*",
    "lut_ht2": "const device half*",
    "lut_ht3": "const device half*",
    "lut_rtr1": "const device half*",
    "lut_rtr2": "const device half*",
    "lut_rtr3": "const device half*",
    "scalar_luts": "const device half*",
    "expert_ids": "const device uint*",
    "plan": "const device uint*",
    "meta": "constant uint*",
    "slot_tok": "const device uint*",
    "x_raw": "const device half*",
    "nv_scales": "const device uchar*",
    "exp_nv_scale_off": "const device uint*",
    "nv_outer": "const device float*",
    "lut_e2m1": "const device half*",
    "lut_e4m3": "const device half*",
}


def emit_unified_moe_metal_source(
    n: int,
    fids: tuple[int, ...],
    t_mode: str,
    rps: int,
    sg: int,
    *,
    n_rg: int = 1,
    lpr: int | None = None,
    stage_rtr: bool = False,
    sentinel_safe: bool = True,
    fiber128: bool = True,
) -> tuple[str, str]:
    """Emit standalone Metal 4 source for a `UnifiedMoESide` kernel (bit-exact with `_make_unified_moe_kernel`)."""
    name, header, body, in_names = _build_unified_moe_metal(
        n, fids, t_mode, rps, sg, n_rg=n_rg, lpr=lpr, stage_rtr=stage_rtr,
        sentinel_safe=sentinel_safe, fiber128=fiber128,
    )
    params = [f"    {_UMOE_BUF_TYPES[nm]} {nm} [[buffer({i})]]" for i, nm in enumerate(in_names)]
    params.append(f"    device float* y [[buffer({len(in_names)})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    param_str = ",\n".join(params)
    src = f"""#include <metal_stdlib>
using namespace metal;
{header}
kernel void {name}(
{param_str}
) {{
{body}
}}
"""
    return name, src


def _emit_decode_ch16_tg(a, fid: int, n: int, ptr_expr: str, out_expr: str, scalar_lut: str | None = None):
    """Emit ch=16 bit-unpack directly into threadgroup `half[16]` (unscaled — row scale applied in epilogue)."""
    if scalar_lut is not None:
        a("{")
        window = _TrellisWindow(_RTR_FORMAT[fid], n, 16)
        window.emit_base(a, "c")
        window.emit_words(a, ptr_expr)
        states = [window.extract(bit, 12) for bit in window.offsets]
        for q in range(4):
            vs = ", ".join(f"{scalar_lut}[{states[q * 4 + j]}]" for j in range(4))
            a(f"  *(threadgroup half4*)({out_expr} + {q * 4}u) = half4({vs});")
        a("}")
        return
    if fid in (0, 1):
        k = 1 if fid == 0 else 2
        wpr_c = (n * k) // 32
        a(f"    {{ const uint B = ({n}u - 16u * (c + 1u)) * {k}u, w0 = B >> 5;")
        if k == 1:
            a("      const uint o = B & 31u;")
        a(f"      const device uint* p = {ptr_expr} + w0;")
        a(f"      uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        if k == 1:
            a("      if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v >>= 16u; }")
        for q in range(4):
            bit = (15 - (q * 4 + 3)) * k
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
            a(f"      *(threadgroup half4*)({out_expr} + {q * 4}u) = tg_ht4[(({ex}) * {HASH_MULT_HEX}) >> 23u];")
        a("    }")
    elif fid == 2:
        wpr_c = (n * 3) // 32
        a(f"    {{ const uint B = ({n}u - 16u * (c + 1u)) * 3u, w0 = B >> 5, o = B & 31u;")
        a(f"      const device uint* p = {ptr_expr} + w0;")
        a(f"      uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u, w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
        a("      if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v = (w1v >> 16u) | (w2v << 16u); w2v >>= 16u; }")
        for i in range(0, 16, 2):
            bit = (15 - (i + 1)) * 3
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
            a(f"      *(threadgroup half2*)({out_expr} + {i}u) = tg_ht2[(({ex}) * {HASH_MULT_HEX}) >> 22u];")
        a("    }")
    elif fid == 3:
        wpr_c = n // 32
        a(f"    {{ const uint B = ({n}u - 16u * (c + 1u)), w0 = B >> 5, o = B & 31u;")
        a(f"      const device uint* p = {ptr_expr} + w0;")
        a(f"      uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        a("      if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v >>= 16u; }")
        for ci, (i, gg) in enumerate([(0, 3), (3, 3), (6, 3), (9, 3), (12, 3), (15, 1)]):
            bit = 15 - (i + gg - 1)
            nb = 12 + (gg - 1)
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, {nb}u)" if off + nb <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {nb-(32-off)}u)"
            a(f"      const half4 v{ci} = tv_rtr1[{ex}];")
        a(f"      *(threadgroup half4*)({out_expr} + 0u)  = half4(v0[0], v0[1], v0[2], v1[0]);")
        a(f"      *(threadgroup half4*)({out_expr} + 4u)  = half4(v1[1], v1[2], v2[0], v2[1]);")
        a(f"      *(threadgroup half4*)({out_expr} + 8u)  = half4(v2[2], v3[0], v3[1], v3[2]);")
        a(f"      *(threadgroup half4*)({out_expr} + 12u) = half4(v4[0], v4[1], v4[2], v5[2]);")
        a("    }")
    elif fid in (4, 5):
        k = 2 if fid == 4 else 3
        nb = 12 + k
        wpr_c = (n * k) // 32
        tvn = "tv_rtr2" if fid == 4 else "tv_rtr3"
        a(f"    {{ const uint B = ({n}u - 16u * (c + 1u)) * {k}u, w0 = B >> 5;")
        if k == 3:
            a("      const uint o = B & 31u;")
        a(f"      const device uint* p = {ptr_expr} + w0;")
        if k == 2:
            a(f"      const uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        else:
            a(f"      uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u, w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
            a("      if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v = (w1v >> 16u) | (w2v << 16u); w2v >>= 16u; }")
        for i in range(0, 16, 2):
            bit = (15 - (i + 1)) * k
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, {nb}u)" if off + nb <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {nb-(32-off)}u)"
            a(f"      *(threadgroup half2*)({out_expr} + {i}u) = {tvn}[{ex}];")
        a("    }")
    elif fid == 6:
        wpr_c = (n * 4) // 32
        a(f"    {{ const uint B = ({n}u - 16u * (c + 1u)) * 4u, w0 = B >> 5;")
        a(f"      const device uint* p = {ptr_expr} + w0;")
        a(f"      const uint w0v = p[0], w1v = p[1], w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
        for q in range(4):
            vs = []
            for u in range(4):
                i = q * 4 + u
                bit = (15 - i) * 4
                wi, off = bit >> 5, bit & 31
                ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
                vs.append(f"scalar_luts[{ex}]")
            a(f"      *(threadgroup half4*)({out_expr} + {q * 4}u) = half4({', '.join(vs)});")
        a("    }")
    else:
        raise ValueError(f"Unsupported MoE fid={fid}")


@lru_cache(maxsize=32)
def _make_moe_prefill_unit_planner(fids: tuple[int, ...], tile_t: int, n_experts: int):
    """Single-launch parallel GPU planner producing format-grouped `(eid, base, cnt)` prefill work units."""
    if n_experts <= 256:
        n_tg = max(32, ((n_experts + 31) // 32) * 32)
        n_simds = n_tg // 32
        L = [
            "const uint tid = thread_position_in_threadgroup.x;",
            "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;",
            f"threadgroup uint tg_wsum[{len(fids)}][{n_simds}], tg_fbase[{len(fids)}];",
            "uint off0 = 0u, off1 = 0u, my_nu = 0u, my_fid = 99u;",
            f"if (tid < {n_experts}u) {{",
            "    off0 = offsets[tid]; off1 = offsets[tid + 1u];",
            f"    if (off1 > off0) {{ my_nu = (off1 - off0 + {tile_t - 1}u) / {tile_t}u; my_fid = exp_fid[tid]; }}",
            "}",
        ]
        a = L.append
        for fi, fid in enumerate(fids):
            # All 32 lanes in every simdgroup execute the collectives uniformly; out-of-range lanes contribute 0.
            a(f"const uint u_f_{fi} = (my_fid == {fid}u) ? my_nu : 0u;")
            a(f"const uint pfx_{fi} = simd_prefix_exclusive_sum(u_f_{fi});")
            a(f"const uint ws_{fi} = simd_sum(u_f_{fi});")
            a(f"if (lane == 0u) tg_wsum[{fi}][simd] = ws_{fi};")
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a("if (tid == 0u) { uint acc = 0u;")
        for fi in range(len(fids)):
            ws_sum = " + ".join(f"tg_wsum[{fi}][{s}]" for s in range(n_simds))
            a(f"    tg_fbase[{fi}] = acc; acc += {ws_sum};")
        a("    unit_count[0] = acc; }")
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a(f"if (tid < {n_experts}u && my_nu > 0u) {{ uint dst = 0u;")
        for fi, fid in enumerate(fids):
            a(
                f"    if (my_fid == {fid}u) {{ uint wb = tg_fbase[{fi}]; "
                f"for (uint w = 0u; w < simd; w++) wb += tg_wsum[{fi}][w]; dst = wb + pfx_{fi}; }}"
            )
        a(f"    for (uint b = off0; b < off1; b += {tile_t}u) {{")
        a(f"        uint cnt = min({tile_t}u, off1 - b);")
        a("        units[dst * 3u + 0u] = tid; units[dst * 3u + 1u] = b; units[dst * 3u + 2u] = cnt; dst++;")
        a("    }")
        a("}")
    else:
        L = ["if (thread_position_in_threadgroup.x == 0u) {", "    uint u = 0u;"]
        for fid in fids:
            L += [
                f"    for (uint e = 0u; e < {n_experts}u; e++) {{",
                f"        if (exp_fid[e] != {fid}u) continue;",
                "        uint off0 = offsets[e], off1 = offsets[e + 1u];",
                f"        for (uint b = off0; b < off1; b += {tile_t}u) {{",
                f"            uint cnt = min({tile_t}u, off1 - b);",
                "            units[u * 3u + 0u] = e; units[u * 3u + 1u] = b; units[u * 3u + 2u] = cnt; u++;",
                "        }",
                "    }",
            ]
        L += ["    unit_count[0] = u;", "}"]
    tag = "_".join(str(f) for f in fids)
    return mx.fast.metal_kernel(
        name=f"ink_moe_plan_prefill_p_f{tag}_t{tile_t}_e{n_experts}",
        input_names=["offsets", "exp_fid"],
        output_names=["units", "unit_count"],
        source="\n".join(L),
    )


def plan_moe_prefill_units(
    offsets: mx.array,
    exp_fid: mx.array,
    fids: tuple[int, ...],
    n_slots: int,
    tile_t: int = 32,
) -> tuple[mx.array, mx.array, int]:
    """Build format-grouped prefill work-unit list `(units[max_u*3], unit_count[1], max_u)` on GPU in 1 launch."""
    n_experts = int(exp_fid.size)
    n_tg = max(32, ((n_experts + 31) // 32) * 32) if n_experts <= 256 else 32
    max_u = max(1, min(n_slots, n_experts + n_slots // tile_t))
    units, ucnt = _make_moe_prefill_unit_planner(fids, tile_t, n_experts)(
        inputs=[offsets.astype(mx.uint32), exp_fid.astype(mx.uint32)],
        grid=(n_tg, 1, 1),
        threadgroup=(n_tg, 1, 1),
        output_shapes=[(max_u * 3,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return units, ucnt, max_u


@lru_cache(maxsize=64)
def _make_unified_moe_prefill_mpp_kernel(
    n: int,
    fids: tuple[int, ...],
    sorted_in: bool = False,
    sorted_out: bool = False,
    m_tile: int = 64,
    tile_t: int = 32,
    k_tile: int = 32,
    sg: int = 4,
    n_rg: int = 1,
    scalar_rtr: bool = True,
):
    """M5/M6 Neural Accelerator (`mpp::tensor_ops::matmul2d`) format-homogeneous prefill MoE kernel.

    When `scalar_rtr=True` (default), `rtr1`/`rtr2`/`rtr3` decode via 8 KiB L1-resident scalar LUTs
    (`lut_rtr{1,2,3}` = 4096 halfs) instead of 64–128 KiB pair tables, avoiding L1 thrashing.
    """
    assert n % k_tile == 0 and (m_tile * k_tile) % (16 * sg * 32) == 0
    steps = n // k_tile
    n_threads = sg * 32
    ch16_per_thr = (m_tile * k_tile) // (16 * n_threads)
    has_ht = any(f in fids for f in (0, 1, 2))
    has_nv = 7 in fids
    adaptive_n = (16, 32) if tile_t == 32 else (16, 32, 64)
    rtr1_ty = "half" if scalar_rtr else "half4"
    scalar_rtr2 = scalar_rtr and (n < 1024)
    rtr2_ty = "half" if scalar_rtr2 else "half2"
    rtr3_ty = "half" if scalar_rtr else "half2"
    rtr_sig = (
        f"const device {rtr1_ty}* tv_rtr1, const device {rtr2_ty}* tv_rtr2, "
        f"const device {rtr3_ty}* tv_rtr3, const device half* scalar_luts, "
    )

    H = [
        "#include <metal_tensor>",
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
        "using namespace mpp::tensor_ops;",
        f"#define SG {sg}u",
        f"#define MTILE {m_tile}u",
        f"#define KTILE {k_tile}u",
        f"#define TILE_T {tile_t}u",
    ]
    ha = H.append
    for fid in fids:
        if fid == 7:
            wpr_nv, spr_nv = n // 8, n // 16
            ha(
                "inline void dec_mpp_f7("
                "const device uint* ecodes, const device uchar* env_scales, threadgroup half* tg_w, "
                "const threadgroup half* tg_e2m1, const threadgroup half* tg_e4m3, "
                "uint rbase, uint m_rows, uint s_step, uint tid) {"
            )
            ha(f"    constexpr uint C_PER_ROW = {k_tile // 16}u;")
            for ci in range(ch16_per_thr):
                ha(f"    {{ const uint g_ch = tid + {ci * n_threads}u;")
                ha("      const uint r_loc = g_ch / C_PER_ROW, c_loc = g_ch - r_loc * C_PER_ROW;")
                ha("      const uint row = min(rbase + r_loc, m_rows - 1u);")
                ha("      const uint c = s_step * C_PER_ROW + c_loc;")
                ha(f"      const device uint* p = ecodes + (ulong)row * {wpr_nv}u + 2u * c;")
                ha("      const uint u0 = p[0], u1 = p[1];")
                ha(f"      const half bsc = tg_e4m3[env_scales[(ulong)row * {spr_nv}u + c]];")
                ha("      threadgroup half* dst = tg_w + r_loc * KTILE + c_loc * 16u;")
                ha("      *(threadgroup half4*)(dst + 0u)  = half4(tg_e2m1[u0 & 15u], tg_e2m1[(u0 >> 4u) & 15u], tg_e2m1[(u0 >> 8u) & 15u], tg_e2m1[(u0 >> 12u) & 15u]) * bsc;")
                ha("      *(threadgroup half4*)(dst + 4u)  = half4(tg_e2m1[(u0 >> 16u) & 15u], tg_e2m1[(u0 >> 20u) & 15u], tg_e2m1[(u0 >> 24u) & 15u], tg_e2m1[u0 >> 28u]) * bsc;")
                ha("      *(threadgroup half4*)(dst + 8u)  = half4(tg_e2m1[u1 & 15u], tg_e2m1[(u1 >> 4u) & 15u], tg_e2m1[(u1 >> 8u) & 15u], tg_e2m1[(u1 >> 12u) & 15u]) * bsc;")
                ha("      *(threadgroup half4*)(dst + 12u) = half4(tg_e2m1[(u1 >> 16u) & 15u], tg_e2m1[(u1 >> 20u) & 15u], tg_e2m1[(u1 >> 24u) & 15u], tg_e2m1[u1 >> 28u]) * bsc;")
                ha("    }")
            ha("}")
            continue
        wpr_c = _trellis_wpr(n, fid)
        ha(
            f"inline void dec_mpp_f{fid}("
            "const device uint* ecodes, threadgroup half* tg_w, "
            "const threadgroup half4* tg_ht4, const threadgroup half2* tg_ht2, "
            f"{rtr_sig}"
            "uint rbase, uint m_rows, uint s_step, uint tid) {"
        )
        ha(f"    constexpr uint C_PER_ROW = {k_tile // 16}u;")
        if scalar_rtr and (fid in (3, 5) or (scalar_rtr2 and fid == 4)):
            dec_scalar_lut = f"tv_rtr{fid - 2}"
        elif fid in (4, 5):
            dec_scalar_lut = None
        else:
            dec_scalar_lut = _moe_scalar_lut(fids, fid)
        for ci in range(ch16_per_thr):
            ha(f"    {{ const uint g_ch = tid + {ci * n_threads}u;")
            ha("      const uint r_loc = g_ch / C_PER_ROW, c_loc = g_ch - r_loc * C_PER_ROW;")
            ha("      const uint row = min(rbase + r_loc, m_rows - 1u);")
            ha("      const uint c = s_step * C_PER_ROW + c_loc;")
            _emit_decode_ch16_tg(
                ha,
                fid,
                n,
                ptr_expr=f"ecodes + (ulong)row * {wpr_c}u",
                out_expr="tg_w + r_loc * KTILE + c_loc * 16u",
                scalar_lut=dec_scalar_lut,
            )
            ha("    }")
        ha("}")

    nv_sig = "const device uchar* env_scales, float eouter, const threadgroup half* tg_e2m1, const threadgroup half* tg_e4m3, " if has_nv else ""
    for n_sub in adaptive_n:
        x_h4_total = (n_sub * k_tile) // 4
        x_h4_per_thr = (x_h4_total + n_threads - 1) // n_threads
        ha(
            f"inline void umoe_mpp_n{n_sub}("
            f"const device half* x, const device uint* ecodes, const device half* escales, {nv_sig}"
            "threadgroup half* tg_w, threadgroup half* tg_x, "
            "const threadgroup half4* tg_ht4, const threadgroup half2* tg_ht2, "
            f"{rtr_sig}"
            "const threadgroup uint* tg_xrow, const threadgroup uint* tg_out_slot, device float* y, "
            "uint fid, uint rbase, uint m_rows, uint y_stride, uint cnt, uint tid) {"
        )
        ha(f"    constexpr auto desc = matmul2d_descriptor({m_tile}, {n_sub}, {k_tile}, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);")
        ha(f"    matmul2d<desc, execution_simdgroups<{sg}>> op;")
        ha(f"    auto tW = metal::tensor<threadgroup half, metal::extents<int, {k_tile}, {m_tile}>, metal::tensor_inline>(tg_w, metal::extents<int, {k_tile}, {m_tile}>());")
        ha(f"    auto tX = metal::tensor<threadgroup half, metal::extents<int, {k_tile}, {n_sub}>, metal::tensor_inline>(tg_x, metal::extents<int, {k_tile}, {n_sub}>());")
        ha("    auto cT = op.get_destination_cooperative_tensor<decltype(tW), decltype(tX), float>();")
        ha("    #pragma unroll")
        ha("    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }")
        ha(f"    for (uint s = 0; s < {steps}u; s++) {{")
        ha("        switch (fid) {")
        for fid in fids:
            if fid == 7:
                ha("            case 7u: dec_mpp_f7(ecodes, env_scales, tg_w, tg_e2m1, tg_e4m3, rbase, m_rows, s, tid); break;")
            else:
                ha(f"            case {fid}u: dec_mpp_f{fid}(ecodes, tg_w, tg_ht4, tg_ht2, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, rbase, m_rows, s, tid); break;")
        ha("        }")
        ha(f"        constexpr uint H4_PER_ROW = {k_tile // 4}u;")
        for xi in range(x_h4_per_thr):
            cond = f"if (tid + {xi * n_threads}u < {x_h4_total}u) " if (xi + 1) * n_threads > x_h4_total else ""
            ha(f"        {cond}{{ const uint idx = tid + {xi * n_threads}u, t_loc = idx / H4_PER_ROW, k4 = idx - t_loc * H4_PER_ROW;")
            ha(f"          *(threadgroup half4*)(tg_x + t_loc * KTILE + k4 * 4u) = (t_loc < cnt) ? *(const device half4*)(x + (ulong)tg_xrow[t_loc] * {n}u + s * KTILE + k4 * 4u) : half4(0.0h); }}")
        ha("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        ha("        op.run(tW, tX, cT);")
        ha("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        ha("    }")
        ha("    #pragma unroll")
        ha("    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {")
        ha("        if (cT.is_valid_element(i)) {")
        ha("            auto idx = cT.get_multidimensional_index(i);")
        ha("            const uint t_loc = (uint)idx[0], row = rbase + (uint)idx[1];")
        ha("            if (t_loc < cnt && row < m_rows) {")
        if has_nv:
            ha("                const float sc = (fid == 7u) ? eouter : (float)escales[row];")
            ha("                y[(ulong)tg_out_slot[t_loc] * y_stride + row] = cT[i] * sc;")
        else:
            ha("                y[(ulong)tg_out_slot[t_loc] * y_stride + row] = cT[i] * (float)escales[row];")
        ha("            }")
        ha("        }")
        ha("    }")
        ha("}")

    L = [
        "const uint u = threadgroup_position_in_grid.x;",
        "const uint rb_tg = threadgroup_position_in_grid.y;",
        "if (u >= unit_count[0]) return;",
        "const uint tid = thread_position_in_threadgroup.x;",
        "const uint m_rows = meta[0], x_div = meta[1];",
        "const uint eid = units[u * 3u + 0u], base = units[u * 3u + 1u], cnt = units[u * 3u + 2u];",
    ]
    if n_rg > 1:
        L += [
            f"const uint rg_sz = m_rows / {n_rg}u, r_glob = rb_tg * MTILE, rg = r_glob / rg_sz;",
            f"const uint rbase = r_glob - rg * rg_sz, m_grp = rg_sz, idx_rg = eid * {n_rg}u + rg;",
            "const uint fid = exp_fid[idx_rg];",
            "device float* y_ptr = y + rg * rg_sz;",
        ]
    else:
        L += [
            "const uint fid = exp_fid[eid], rbase = rb_tg * MTILE, m_grp = m_rows;",
            "device float* y_ptr = y;",
        ]
    L += [
        "const device half4* t_ht1 = (const device half4*)lut_ht1; const device half4* t_ht2 = (const device half4*)lut_ht2;",
        f"const device {rtr1_ty}* tv_rtr1 = (const device {rtr1_ty}*)lut_rtr1; const device {rtr2_ty}* tv_rtr2 = (const device {rtr2_ty}*)lut_rtr2; const device {rtr3_ty}* tv_rtr3 = (const device {rtr3_ty}*)lut_rtr3;",
        "threadgroup half tg_w[MTILE * KTILE];",
        "threadgroup half tg_x[TILE_T * KTILE];",
        "threadgroup half4 tg_ht4[512]; const threadgroup half2* tg_ht2 = (const threadgroup half2*)tg_ht4;" if has_ht else "threadgroup half4 tg_ht4[1]; const threadgroup half2* tg_ht2 = (const threadgroup half2*)tg_ht4;",
    ]
    if has_ht:
        L += [
            f"if (fid == 0u) {{ for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_ht4[idx] = t_ht1[idx]; }}",
            f"else if (fid == 1u) {{ for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_ht4[idx] = t_ht2[idx]; }}",
            f"else if (fid == 2u) {{ for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_ht4[idx] = ((const device half4*)lut_ht3)[idx]; }}",
        ]
    if has_nv:
        L += [
            "threadgroup half tg_e2m1[16]; threadgroup half tg_e4m3[256];",
            f"if (fid == 7u) {{ if (tid < 16u) tg_e2m1[tid] = lut_e2m1[tid]; for (uint idx = tid; idx < 256u; idx += {n_threads}u) tg_e4m3[idx] = lut_e4m3[idx]; }}",
        ]
    L += [
        "threadgroup uint tg_xrow[TILE_T], tg_out_slot[TILE_T];",
        "if (tid < cnt) {",
        "    tg_xrow[tid] = base + tid;" if sorted_in else "    const uint os = slot_order[base + tid]; tg_xrow[tid] = os / x_div;",
        "    tg_out_slot[tid] = base + tid;" if sorted_out else "    tg_out_slot[tid] = slot_order[base + tid];",
        "}",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "const device uint* ec = codes + exp_code_off[" + ("idx_rg" if n_rg > 1 else "eid") + "];",
        "const device half* es = scales + exp_scale_off[" + ("idx_rg" if n_rg > 1 else "eid") + "];",
    ]
    if has_nv:
        L.append("const device half* xin = (fid == 7u) ? x_raw : x;")
        L.append("const device uchar* env_s = nv_scales + exp_nv_scale_off[eid]; const float eout = nv_outer[eid];")
        nv_call = "env_s, eout, tg_e2m1, tg_e4m3, "
        x_arg = "xin"
    else:
        nv_call = ""
        x_arg = "x"
    for idx_n, n_sub in enumerate(adaptive_n):
        cond = f"if (cnt <= {n_sub}u)" if idx_n == 0 else (f"else if (cnt <= {n_sub}u)" if idx_n < len(adaptive_n) - 1 else "else")
        L.append(f"{cond} umoe_mpp_n{n_sub}({x_arg}, ec, es, {nv_call}tg_w, tg_x, tg_ht4, tg_ht2, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, tg_xrow, tg_out_slot, y_ptr, fid, rbase, m_grp, m_rows, cnt, tid);")
    in_names = ["x", "codes", "scales", "exp_fid", "exp_code_off", "exp_scale_off", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "units", "unit_count", "meta", "slot_order"]
    if has_nv:
        in_names += ["x_raw", "nv_scales", "exp_nv_scale_off", "nv_outer", "lut_e2m1", "lut_e4m3"]
    tag = "_".join(str(f) for f in fids)
    sr_sfx = "_sr35" if scalar_rtr else ""
    return mx.fast.metal_kernel(
        name=f"ink_umoe_prefill_mpp_n{n}_f{tag}_si{int(sorted_in)}_so{int(sorted_out)}_m{m_tile}_t{tile_t}_rg{n_rg}{sr_sfx}",
        input_names=in_names,
        output_names=["y"],
        header="\n".join(H),
        source="\n".join(L),
    )


@lru_cache(maxsize=64)
def _make_unified_moe_prefill_v2_kernel(
    n: int,
    fids: tuple[int, ...],
    sorted_in: bool = False,
    sorted_out: bool = False,
    sg: int = 8,
    rb: int = 2,
    n_rg: int = 1,
):
    """Non-MPP fallback format-homogeneous prefill MoE kernel (`SG=8, RB=2, tile_t=32`, TG SRAM X_tile + LUT)."""
    steps = n // 32
    has_ht = any(f in fids for f in (0, 1, 2))
    has_rtr = not _moe_scalar_fids(fids) and any(f in fids for f in (3, 4, 5))
    has_nv = 7 in fids
    H = [
        "#include <metal_simdgroup_matrix>\n",
        f"#define SG {sg}u\n#define RB {rb}u\n#define XSTR 36u\n",
        "#define ELEMS_H2 reinterpret_cast<thread half2&>\n",
        "#define ELEMS_F2 reinterpret_cast<thread float2&>\n",
    ]
    ha = H.append

    def _emit_mma_tg(fid: int, nb_val: int):
        wpr_c = _trellis_wpr(n, fid)
        scalar_lut = _moe_scalar_lut(fids, fid)
        if scalar_lut is None:
            k = wpr_c * 32 // n

        def mma_line(j: int):
            if nb_val == 1:
                return f"simdgroup_multiply_accumulate(Acc[i][0], Am, Xm[0][{j}], Acc[i][0]);"
            return f"\n            #pragma unroll\n            for (uint b = 0; b < {nb_val}u; b++) simdgroup_multiply_accumulate(Acc[i][b], Am, Xm[b][{j}], Acc[i][b]);"

        if scalar_lut is not None:
            _emit_scalar_mma(ha, fid, n, scalar_lut, mma_line)
        elif fid in (0, 1):
            if fid == 1:
                ha(f"            const uint w0 = pw[0]; const uint lo = (off == 0u) ? w0 : ((w0 >> 16u) | (((wi + 1u < {wpr_c}u) ? pw[1] : 0u) << 16u));")
            else:
                ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u; const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
            ha(f"            const half4 v0 = tg_ht4[((extract_bits(lo, {4 * k}u, 12u)) * {HASH_MULT_HEX}) >> 23u];")
            ha(f"            const half4 v1 = tg_ht4[((extract_bits(lo, 0u, 12u)) * {HASH_MULT_HEX}) >> 23u];")
            for j, expr in [(0, "v0.xy"), (1, "v0.zw"), (2, "v1.xy"), (3, "v1.zw")]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {expr}; {mma_line(j)}")
        elif fid == 2:
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u;")
            ha("            const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
            for j, rb_b in [(0, 18), (1, 12), (2, 6), (3, 0)]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = tg_ht2[(extract_bits(lo, {rb_b}u, 12u) * {HASH_MULT_HEX}) >> 22u]; {mma_line(j)}")
        elif fid == 3:
            ha("            const uint w0 = pw[0]; const uint lo = (off == 0u) ? w0 : ((w0 >> off) | (w_prev[i] << (32u - off))); w_prev[i] = w0;")
            for j, sh in [(0, 6), (1, 4), (2, 2), (3, 0)]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(3, 2, f'extract_bits(lo, {sh}u, 13u)')}; {mma_line(j)}")
        elif fid == 4:
            ha(f"            const uint w0 = pw[0]; const uint lo = (off == 0u) ? w0 : ((w0 >> 16u) | (((wi + 1u < {wpr_c}u) ? pw[1] : 0u) << 16u));")
            for j, rb_b in [(0, 12), (1, 8), (2, 4), (3, 0)]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(4, 2, f'extract_bits(lo, {rb_b}u, 14u)')}; {mma_line(j)}")
        elif fid == 5:
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u, w2 = (wi + 2u < {wpr_c}u) ? pw[2] : 0u;")
            ha("            const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
            ha("            const uint hi = (w1 >> off) | (off == 0u ? 0u : (w2 << (32u - off)));")
            for j, rb_b in [(0, 18), (1, 12), (2, 6), (3, 0)]:
                ex = f"extract_bits(lo, {rb_b}u, 15u)" if rb_b + 15 <= 32 else f"insert_bits(extract_bits(lo, {rb_b}u, {32 - rb_b}u), hi, {32 - rb_b}u, {15 - (32 - rb_b)}u)"
                ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(5, 2, ex)}; {mma_line(j)}")
        elif fid == 6:
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u;")
            for j, (b0, b1) in [(0, (28, 24)), (1, (20, 16)), (2, (12, 8)), (3, (4, 0))]:
                ex0 = f"extract_bits(w0, {b0}u, 12u)" if b0 + 12 <= 32 else f"insert_bits(extract_bits(w0, {b0}u, {32 - b0}u), w1, {32 - b0}u, {12 - (32 - b0)}u)"
                ex1 = f"extract_bits(w0, {b1}u, 12u)" if b1 + 12 <= 32 else f"insert_bits(extract_bits(w0, {b1}u, {32 - b1}u), w1, {32 - b1}u, {12 - (32 - b1)}u)"
                ha(f"            ELEMS_H2(Am.thread_elements()) = half2(scalar_luts[{ex0}], scalar_luts[{ex1}]); {mma_line(j)}")

    for fid in fids:
        if fid == 7:
            wpr_nv, spr_nv = n // 8, n // 16
            for nb_val in (1, 2, 4):
                max_t = 8 * nb_val
                mma_fn = (
                    lambda j: f"simdgroup_multiply_accumulate(Acc[i][0], Am, Xm[0][{j}], Acc[i][0]);"
                    if nb_val == 1
                    else f"\n            #pragma unroll\n            for (uint b = 0; b < {nb_val}u; b++) simdgroup_multiply_accumulate(Acc[i][b], Am, Xm[b][{j}], Acc[i][b]);"
                )
                ha(
                    f"inline void umoe_v2_f7_nb{nb_val}("
                    "const device half* my_xp, const device uint* ecodes, const device uchar* env_scales, float eouter, "
                    "threadgroup half* tg_x, const threadgroup half* tg_e2m1, const threadgroup half* tg_e4m3, "
                    "const threadgroup uint* tg_out_slot, device float* y, "
                    "uint rbase, uint m_rows, uint y_stride, uint cnt, uint tid, uint lane) {"
                )
                ha("    const uint tok_i = tid >> 3, vec_k = tid & 7u, vk_q = vec_k >> 1, vk_h = vec_k & 1u;")
                ha("    const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;")
                ha("    const uint q = fn / 2u, r0 = rbase + fm;")
                ha("    const device uint* p_c[RB]; const device uchar* p_s[RB];")
                ha(f"    for (uint i = 0; i < RB; i++) {{ const uint rr = min(r0 + 8u * i, m_rows - 1u); p_c[i] = ecodes + (ulong)rr * {wpr_nv}u; p_s[i] = env_scales + (ulong)rr * {spr_nv}u; }}")
                ha(f"    simdgroup_float8x8 Acc[RB][{nb_val}];")
                ha(f"    for (uint i = 0; i < RB; i++) for (uint b = 0; b < {nb_val}u; b++) Acc[i][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
                ha(f"    if (tok_i < {max_t}u) {{")
                ha("        const half4 xv = (tok_i < cnt) ? *(const device half4*)(my_xp) : half4(0.0h);")
                ha("        threadgroup half* rowp = tg_x + tok_i * XSTR;")
                ha("        *(threadgroup half2*)(rowp + (vk_h * 2u) * 8u + vk_q * 2u) = xv.xy;")
                ha("        *(threadgroup half2*)(rowp + (vk_h * 2u + 1u) * 8u + vk_q * 2u) = xv.zw;")
                ha("    }")
                ha("    threadgroup_barrier(mem_flags::mem_threadgroup);")
                ha(f"    for (uint s = 0; s < {steps}u; s++) {{")
                ha("        const uint cur_off = (s & 1u) * (32u * XSTR), nxt_off = ((s + 1u) & 1u) * (32u * XSTR);")
                ha(f"        if (s + 1u < {steps}u && tok_i < {max_t}u) {{")
                ha("            const half4 xv = (tok_i < cnt) ? *(const device half4*)(my_xp + 32u * (s + 1u)) : half4(0.0h);")
                ha("            threadgroup half* rowp = tg_x + nxt_off + tok_i * XSTR;")
                ha("            *(threadgroup half2*)(rowp + (vk_h * 2u) * 8u + vk_q * 2u) = xv.xy;")
                ha("            *(threadgroup half2*)(rowp + (vk_h * 2u + 1u) * 8u + vk_q * 2u) = xv.zw;")
                ha("        }")
                ha("        if (rbase < m_rows) {")
                ha(f"            simdgroup_half8x8 Xm[{nb_val}][4];")
                ha("            #pragma unroll")
                ha(f"            for (uint b = 0; b < {nb_val}u; b++) {{")
                ha("                #pragma unroll")
                ha("                for (uint j = 0; j < 4u; j++) simdgroup_load(Xm[b][j], tg_x + cur_off + (8u * b) * XSTR + 8u * j, XSTR, ulong2(0, 0), true);")
                ha("            }")
                ha("            #pragma unroll")
                ha("            for (uint i = 0; i < RB; i++) {")
                ha("                const uint w0 = p_c[i][4u * s + q];")
                ha("                const half bsc = tg_e4m3[p_s[i][2u * s + (q >> 1)]];")
                ha("                simdgroup_half8x8 Am;")
                for j in range(4):
                    ha(f"                ELEMS_H2(Am.thread_elements()) = half2(tg_e2m1[(w0 >> {8 * j}u) & 15u], tg_e2m1[(w0 >> {8 * j + 4}u) & 15u]) * bsc; {mma_fn(j)}")
                ha("            }")
                ha("        }")
                ha("        threadgroup_barrier(mem_flags::mem_threadgroup);")
                ha("    }")
                ha("    if (rbase < m_rows) {")
                ha("        for (uint i = 0; i < RB; i++) {")
                ha("            const uint row = r0 + 8u * i; if (row >= m_rows) continue;")
                ha("            #pragma unroll")
                ha(f"            for (uint b = 0; b < {nb_val}u; b++) {{")
                ha("                const uint ta = 8u * b + fn, tb = ta + 1u;")
                ha("                const float2 d = ELEMS_F2(Acc[i][b].thread_elements()) * eouter;")
                ha("                if (ta < cnt) y[(ulong)tg_out_slot[ta] * y_stride + row] = d.x;")
                ha("                if (tb < cnt) y[(ulong)tg_out_slot[tb] * y_stride + row] = d.y;")
                ha("            }")
                ha("        }")
                ha("    }")
                ha("}")
            continue
        wpr_c = _trellis_wpr(n, fid)
        scalar_lut = _moe_scalar_lut(fids, fid)
        if scalar_lut is None:
            k = wpr_c * 32 // n
        for nb_val in (1, 2, 4):
            max_t = 8 * nb_val
            ha(
                f"inline void umoe_v2_f{fid}_nb{nb_val}("
                "const device half* my_xp, const device uint* ecodes, const device half* escales, "
                "threadgroup half* tg_x, const threadgroup half4* tg_ht4, const threadgroup half2* tg_ht2, "
                f"{_RTR_ARGS}const device half* scalar_luts, "
                "const threadgroup uint* tg_out_slot, device float* y, "
                "uint rbase, uint m_rows, uint y_stride, uint cnt, uint tid, uint lane) {"
            )
            ha("    const uint tok_i = tid >> 3, vec_k = tid & 7u, vk_q = vec_k >> 1, vk_h = vec_k & 1u;")
            ha("    const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;")
            ha("    const uint q = fn / 2u, r0 = rbase + fm;")
            ha("    const device uint* p[RB];")
            ha(f"    for (uint i = 0; i < RB; i++) p[i] = ecodes + (ulong)min(r0 + 8u * i, m_rows - 1u) * {wpr_c}u;")
            if scalar_lut is None:
                ha(f"    const uint first = ({n}u - 8u - 8u * q) * {k}u, w_first = first >> 5, off = first & 31u;")
            ha(f"    simdgroup_float8x8 Acc[RB][{nb_val}];")
            ha(f"    for (uint i = 0; i < RB; i++) for (uint b = 0; b < {nb_val}u; b++) Acc[i][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
            if scalar_lut is None and fid == 3:
                ha("    uint w_prev[RB];")
                ha(f"    for (uint i = 0; i < RB; i++) w_prev[i] = (w_first + 1u < {wpr_c}u) ? p[i][w_first + 1u] : 0u;")
            ha(f"    if (tok_i < {max_t}u) {{")
            ha("        const half4 xv = (tok_i < cnt) ? *(const device half4*)(my_xp) : half4(0.0h);")
            ha("        threadgroup half* rowp = tg_x + tok_i * XSTR;")
            ha("        *(threadgroup half2*)(rowp + (vk_h * 2u) * 8u + vk_q * 2u) = xv.xy;")
            ha("        *(threadgroup half2*)(rowp + (vk_h * 2u + 1u) * 8u + vk_q * 2u) = xv.zw;")
            ha("    }")
            ha("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            ha(f"    for (uint s = 0; s < {steps}u; s++) {{")
            ha("        const uint cur_off = (s & 1u) * (32u * XSTR), nxt_off = ((s + 1u) & 1u) * (32u * XSTR);")
            ha(f"        if (s + 1u < {steps}u && tok_i < {max_t}u) {{")
            ha("            const half4 xv = (tok_i < cnt) ? *(const device half4*)(my_xp + 32u * (s + 1u)) : half4(0.0h);")
            ha("            threadgroup half* rowp = tg_x + nxt_off + tok_i * XSTR;")
            ha("            *(threadgroup half2*)(rowp + (vk_h * 2u) * 8u + vk_q * 2u) = xv.xy;")
            ha("            *(threadgroup half2*)(rowp + (vk_h * 2u + 1u) * 8u + vk_q * 2u) = xv.zw;")
            ha("        }")
            ha("        if (rbase < m_rows) {")
            ha(f"            simdgroup_half8x8 Xm[{nb_val}][4];")
            ha("            #pragma unroll")
            ha(f"            for (uint b = 0; b < {nb_val}u; b++) {{")
            ha("                #pragma unroll")
            ha("                for (uint j = 0; j < 4u; j++) simdgroup_load(Xm[b][j], tg_x + cur_off + (8u * b) * XSTR + 8u * j, XSTR, ulong2(0, 0), true);")
            ha("            }")
            if scalar_lut is None:
                ha(f"            const uint wi = w_first - s * {k}u;")
            ha("            #pragma unroll")
            ha("            for (uint i = 0; i < RB; i++) {")
            ha("                simdgroup_half8x8 Am;")
            if scalar_lut is None:
                ha("                const device uint* pw = p[i] + wi;")
            _emit_mma_tg(fid, nb_val)
            ha("            }")
            ha("        }")
            ha("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            ha("    }")
            ha("    if (rbase < m_rows) {")
            ha("        for (uint i = 0; i < RB; i++) {")
            ha("            const uint row = r0 + 8u * i; if (row >= m_rows) continue;")
            ha("            const float sc = (float)escales[row];")
            ha("            #pragma unroll")
            ha(f"            for (uint b = 0; b < {nb_val}u; b++) {{")
            ha("                const uint ta = 8u * b + fn, tb = ta + 1u;")
            ha("                const float2 d = ELEMS_F2(Acc[i][b].thread_elements()) * sc;")
            ha("                if (ta < cnt) y[(ulong)tg_out_slot[ta] * y_stride + row] = d.x;")
            ha("                if (tb < cnt) y[(ulong)tg_out_slot[tb] * y_stride + row] = d.y;")
            ha("            }")
            ha("        }")
            ha("    }")
            ha("}")

    L = [
        "const uint u = threadgroup_position_in_grid.x, rb_tg = threadgroup_position_in_grid.y;",
        "if (u >= unit_count[0]) return;",
        "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = simd * 32u + lane;",
        "const uint m_rows = meta[0], x_div = meta[1];",
        "const uint eid = units[u * 3u + 0u], base = units[u * 3u + 1u], cnt = units[u * 3u + 2u];",
    ]
    if n_rg > 1:
        L += [
            f"const uint rg_sz = m_rows / {n_rg}u, r_tg = rb_tg * (SG * 8u * RB), rg = r_tg / rg_sz;",
            f"const uint rbase = (r_tg - rg * rg_sz) + simd * (8u * RB), m_grp = rg_sz, idx_rg = eid * {n_rg}u + rg;",
            "const uint fid = exp_fid[idx_rg];",
            "device float* y_ptr = y + rg * rg_sz;",
        ]
    else:
        L += [
            "const uint fid = exp_fid[eid], rbase = rb_tg * (SG * 8u * RB) + simd * (8u * RB), m_grp = m_rows;",
            "device float* y_ptr = y;",
        ]
    L += [
        "const device half4* t_ht1 = (const device half4*)lut_ht1; const device half4* t_ht2 = (const device half4*)lut_ht2;",
        "threadgroup half tg_x[64 * XSTR];",
        "threadgroup half4 tg_ht4[512]; const threadgroup half2* tg_ht2 = (const threadgroup half2*)tg_ht4;" if has_ht else "threadgroup half4 tg_ht4[1]; const threadgroup half2* tg_ht2 = (const threadgroup half2*)tg_ht4;",
        "threadgroup uint tg_out_slot[32];",
    ]
    if has_ht:
        L += [
            f"if (fid == 0u) {{ for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht4[idx] = t_ht1[idx]; }}",
            f"else if (fid == 1u) {{ for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht4[idx] = t_ht2[idx]; }}",
            f"else if (fid == 2u) {{ for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht4[idx] = ((const device half4*)lut_ht3)[idx]; }}",
        ]
    if has_rtr:
        L += [
            "threadgroup half tg_rtr[4096]; const threadgroup half* tv_rtr1 = tg_rtr; const threadgroup half* tv_rtr2 = tg_rtr; const threadgroup half* tv_rtr3 = tg_rtr;",
            f"if (fid >= 3u && fid <= 5u) {{ const device half* t = (fid == 3u) ? lut_rtr1 : (fid == 4u) ? lut_rtr2 : lut_rtr3; for (uint idx = tid; idx < 4096u; idx += {sg * 32}u) tg_rtr[idx] = t[idx]; }}",
        ]
    else:
        L.append("threadgroup half tg_rtr[1]; const threadgroup half* tv_rtr1 = tg_rtr; const threadgroup half* tv_rtr2 = tg_rtr; const threadgroup half* tv_rtr3 = tg_rtr;")
    if has_nv:
        L += [
            "threadgroup half tg_e2m1[16]; threadgroup half tg_e4m3[256];",
            f"if (fid == 7u) {{ if (tid < 16u) tg_e2m1[tid] = lut_e2m1[tid]; for (uint idx = tid; idx < 256u; idx += {sg * 32}u) tg_e4m3[idx] = lut_e4m3[idx]; }}",
        ]
    L.append("if (tid < cnt) tg_out_slot[tid] = " + ("base + tid;" if sorted_out else "slot_order[base + tid];"))
    L.append("threadgroup_barrier(mem_flags::mem_threadgroup);")
    L.append("const uint tok_i = tid >> 3, vec_k = tid & 7u;")
    xbase_expr = "((fid == 7u) ? x_raw : x)" if has_nv else "x"
    if sorted_in:
        L.append(f"const device half* my_xp = (tok_i < cnt) ? ({xbase_expr} + (ulong)(base + tok_i) * {n}u + 4u * vec_k) : {xbase_expr};")
    else:
        L.append("const uint my_orig = (tok_i < cnt) ? slot_order[base + tok_i] : 0u;")
        L.append("const uint my_xrow = my_orig / x_div;")
        L.append(f"const device half* my_xp = (tok_i < cnt) ? ({xbase_expr} + (ulong)my_xrow * {n}u + 4u * vec_k) : {xbase_expr};")
    idx_expr = "idx_rg" if n_rg > 1 else "eid"
    L.append(f"const device uint* ec = codes + exp_code_off[{idx_expr}]; const device half* es = scales + exp_scale_off[{idx_expr}];")
    L.append("switch (fid) {")
    for fid in fids:
        L.append(f"    case {fid}u:")
        if fid == 7:
            L.append("        { const device uchar* env_s = nv_scales + exp_nv_scale_off[eid]; const float eout = nv_outer[eid];")
            L.append("          if (cnt <= 8u) umoe_v2_f7_nb1(my_xp, ec, env_s, eout, tg_x, tg_e2m1, tg_e4m3, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane);")
            L.append("          else if (cnt <= 16u) umoe_v2_f7_nb2(my_xp, ec, env_s, eout, tg_x, tg_e2m1, tg_e4m3, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane);")
            L.append("          else umoe_v2_f7_nb4(my_xp, ec, env_s, eout, tg_x, tg_e2m1, tg_e4m3, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane); }")
        else:
            L.append(f"        if (cnt <= 8u) umoe_v2_f{fid}_nb1(my_xp, ec, es, tg_x, tg_ht4, tg_ht2, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane);")
            L.append(f"        else if (cnt <= 16u) umoe_v2_f{fid}_nb2(my_xp, ec, es, tg_x, tg_ht4, tg_ht2, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane);")
            L.append(f"        else umoe_v2_f{fid}_nb4(my_xp, ec, es, tg_x, tg_ht4, tg_ht2, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, tg_out_slot, y_ptr, rbase, m_grp, m_rows, cnt, tid, lane);")
        L.append("        break;")
    L.append("}")
    in_names = ["x", "codes", "scales", "exp_fid", "exp_code_off", "exp_scale_off", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "units", "unit_count", "meta", "slot_order"]
    if has_nv:
        in_names += ["x_raw", "nv_scales", "exp_nv_scale_off", "nv_outer", "lut_e2m1", "lut_e4m3"]
    tag = "_".join(str(f) for f in fids)
    return mx.fast.metal_kernel(
        name=f"ink_umoe_prefill_v2_n{n}_f{tag}_si{int(sorted_in)}_so{int(sorted_out)}_rb{rb}_s{sg}_rg{n_rg}",
        input_names=in_names,
        output_names=["y"],
        header="\n".join(H),
        source="\n".join(L),
    )


@lru_cache(maxsize=2)
def _make_moe_offsets_kernel():
    src = """
    const uint e = thread_position_in_grid.x;
    const uint n_slots = meta[0];
    uint lo = 0u, hi = n_slots;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if (sorted_eids[mid] < e) lo = mid + 1u; else hi = mid;
    }
    offsets[e] = lo;
    """
    return mx.fast.metal_kernel(
        name="ink_moe_offsets",
        input_names=["sorted_eids", "meta"],
        output_names=["offsets"],
        source=src,
    )


def compute_moe_sorted_offsets(eids_flat: mx.array, n_experts: int = 128) -> tuple[mx.array, mx.array]:
    n_slots = int(eids_flat.shape[0])
    order = mx.argsort(eids_flat).astype(mx.uint32)
    sorted_eids = eids_flat[order].astype(mx.uint32)
    offsets = _make_moe_offsets_kernel()(
        inputs=[sorted_eids, _u32(n_slots)],
        grid=(n_experts + 1, 1, 1),
        threadgroup=(min(128, n_experts + 1), 1, 1),
        output_shapes=[(n_experts + 1,)],
        output_dtypes=[mx.uint32],
    )[0]
    return offsets, order


def _build_moe_plan_only_metal(fids: tuple[int, ...], plan_cap: int = 64, n_experts: int = 128) -> tuple[str, str]:
    """Build MSL `(name, body)` for single-threadgroup parallel compaction of `eids` -> `plan`."""
    n_tg = 128 if n_experts <= 128 else 256
    n_simds = n_tg // 32
    L = [
        "const uint tid = thread_position_in_threadgroup.x;",
        "const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;",
        "const uint n_slots = meta[0];",
        f"threadgroup uint tg_eids[{plan_cap}], tg_wsum[{len(fids)}][{n_simds}], tg_fbase[{len(fids)}];",
        f"for (uint idx = tid; idx < n_slots; idx += {n_tg}u) tg_eids[idx] = expert_ids[idx];",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "uint my_cnt = 0u, my_nu = 0u, my_fid = 99u;",
        f"if (tid < {n_experts}u) {{",
        "    for (uint s = 0; s < n_slots; s++) my_cnt += (tg_eids[s] == tid);",
        "    my_nu = (my_cnt + 3u) >> 2;",
        "    if (my_cnt > 0u) my_fid = exp_fid[tid];",
        "}",
    ]
    a = L.append
    for fi, fid in enumerate(fids):
        a(f"uint pfx_{fi} = 0u;")
        a(f"if (tid < {n_experts}u) {{ uint u_f = (my_fid == {fid}u) ? my_nu : 0u; pfx_{fi} = simd_prefix_exclusive_sum(u_f); uint ws = simd_sum(u_f); if (lane == 0u) tg_wsum[{fi}][simd] = ws; }} else if (lane == 0u) {{ tg_wsum[{fi}][simd] = 0u; }}")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a("if (tid == 0u) { uint acc = 0u;")
    for fi in range(len(fids)):
        ws_sum = " + ".join(f"tg_wsum[{fi}][{s}]" for s in range(n_simds))
        a(f"    tg_fbase[{fi}] = acc; acc += {ws_sum};")
    a("    plan[0] = acc; }")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a(f"if (tid < {n_experts}u && my_cnt > 0u) {{ uint dst = 0u;")
    for fi, fid in enumerate(fids):
        a(f"    if (my_fid == {fid}u) {{ uint wb = tg_fbase[{fi}]; for (uint w = 0; w < simd; w++) wb += tg_wsum[{fi}][w]; dst = wb + pfx_{fi}; }}")
    a("    uint pk = 0u, count = 0u;")
    a("    for (uint s = 0; s < n_slots; s++) {")
    a("        if (tg_eids[s] != tid) continue;")
    a("        pk |= s << (8u * count++);")
    a("        if (count == 4u || count == my_cnt) {")
    a(f"            plan[1u + dst] = tid | (count << 8u); plan[{1 + plan_cap}u + dst] = pk;")
    a("            dst++; my_cnt -= count; count = 0u; pk = 0u;")
    a("        }")
    a("    }")
    a("}")
    tag = "_".join(str(f) for f in fids)
    pc_sfx = "" if plan_cap == 64 else f"_pc{plan_cap}"
    ne_sfx = "" if n_experts == 128 else f"_e{n_experts}"
    name = f"ink_moe_plan_only_f{tag}{pc_sfx}{ne_sfx}"
    return name, "\n".join(L)


@lru_cache(maxsize=64)
def _make_moe_plan_only_kernel(fids: tuple[int, ...], plan_cap: int = 64, n_experts: int = 128):
    """Single-threadgroup parallel compaction of `eids[0..n_slots-1]` -> `plan[1 + 2 * plan_cap]`."""
    name, body = _build_moe_plan_only_metal(fids, plan_cap=plan_cap, n_experts=n_experts)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["expert_ids", "exp_fid", "meta"],
        output_names=["plan"],
        source=body,
    )


def emit_moe_plan_metal_source(fids: tuple[int, ...], *, plan_cap: int = 64, n_experts: int = 256) -> tuple[str, str]:
    """Emit standalone Metal 4 source for `_make_moe_plan_only_kernel`."""
    name, body = _build_moe_plan_only_metal(fids, plan_cap=plan_cap, n_experts=n_experts)
    src = f"""#include <metal_stdlib>
using namespace metal;
kernel void {name}(
    const device uint* expert_ids [[buffer(0)]],
    const device uint* exp_fid [[buffer(1)]],
    constant uint* meta [[buffer(2)]],
    device uint* plan [[buffer(3)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{body}
}}
"""
    return name, src


class UnifiedMoESide:
    """Packs all experts (128 Inkling, 256 Qwen4, etc.) of one MoE side (`gu` or `dn`) across ALL formats into ONE flat GPU launch."""

    def __init__(
        self,
        slabs: list,
        map_fid: mx.array,
        map_loc: mx.array,
        m_rows: int,
        n_cols: int,
        fast_luts: dict[str, mx.array],
        nvfp4_slab: tuple[mx.array, mx.array, mx.array] | None = None,
        rg_map: np.ndarray | None = None,
    ):
        self.m_rows = int(m_rows)
        self.n_cols = int(n_cols)
        self.fast_luts = fast_luts
        self.has_nvfp4 = nvfp4_slab is not None
        self.n_rg = int(rg_map.shape[1]) if rg_map is not None else 1
        rg_rows = self.m_rows // self.n_rg
        assert rg_rows * self.n_rg == self.m_rows, f"m_rows={m_rows} not divisible by n_rg={self.n_rg}"
        mf = np.array(map_fid, dtype=np.int32)
        ml = np.array(map_loc, dtype=np.uint32)
        n_exp = int(mf.shape[0])
        self.n_experts = n_exp
        slab_by_fid: dict[int, tuple[mx.array, mx.array]] = {}
        for fid, c, s, _, _ in slabs:
            c_mx = c if isinstance(c, mx.array) else mx.array(c)
            c_u32 = c_mx.view(mx.uint32) if c_mx.dtype in (mx.int32, mx.uint32) else c_mx.astype(mx.uint32)
            s_mx = (s if isinstance(s, mx.array) else mx.array(s)).astype(mx.float16)
            slab_by_fid[int(fid)] = (c_u32, s_mx)
        if self.has_nvfp4:
            c_nv, s_nv_u8, out_nv_f32 = nvfp4_slab
            c_nv_mx = c_nv if isinstance(c_nv, mx.array) else mx.array(c_nv)
            c_nv_u32 = c_nv_mx.view(mx.uint32) if c_nv_mx.dtype in (mx.int32, mx.uint32) else c_nv_mx.astype(mx.uint32)
            c_nv_u32 = mx.contiguous(c_nv_u32).reshape(-1, rg_rows, self.n_cols // 8)
            slab_by_fid[7] = (c_nv_u32, mx.zeros((1, 64), dtype=mx.float16))
        codes_parts, scales_parts = [], []
        fid_code_base, fid_scale_base, fid_wpr = {}, {}, {}
        c_off = s_off = 0
        for fid in sorted(slab_by_fid):
            c, s = slab_by_fid[fid]
            fid_code_base[fid] = c_off
            fid_scale_base[fid] = s_off
            fid_wpr[fid] = int(c.shape[2])
            codes_parts.append(c.reshape(-1))
            scales_parts.append(s.reshape(-1))
            c_off += int(c.size)
            s_off += int(s.size)
        codes_parts.append(mx.zeros((4,), dtype=mx.uint32))
        scales_parts.append(mx.zeros((64,), dtype=mx.float16))

        if self.n_rg > 1:
            assert rg_map is not None and rg_map.shape == (n_exp, self.n_rg, 2)
            rg_fid_arr = np.zeros(n_exp * self.n_rg, dtype=np.uint32)
            exp_code_off = np.zeros(n_exp * self.n_rg, dtype=np.uint32)
            exp_scale_off = np.zeros(n_exp * self.n_rg, dtype=np.uint32)
            for e in range(n_exp):
                for rg in range(self.n_rg):
                    f = int(rg_map[e, rg, 0])
                    loc = int(rg_map[e, rg, 1])
                    idx_rg = e * self.n_rg + rg
                    rg_fid_arr[idx_rg] = f
                    exp_code_off[idx_rg] = fid_code_base[f] + loc * rg_rows * fid_wpr[f]
                    exp_scale_off[idx_rg] = fid_scale_base[f] + loc * rg_rows
            self.exp_fid = mx.array(rg_map[:, 0, 0].astype(np.uint32))
            self._kern_fid = mx.array(rg_fid_arr)
            exp_nv_scale_off = np.zeros(n_exp, dtype=np.uint32)
            nv_outer_exp = np.zeros(n_exp, dtype=np.float32)
        else:
            exp_code_off = np.zeros(n_exp, dtype=np.uint32)
            exp_scale_off = np.zeros(n_exp, dtype=np.uint32)
            exp_nv_scale_off = np.zeros(n_exp, dtype=np.uint32)
            nv_outer_exp = np.zeros(n_exp, dtype=np.float32)
            spr_nv = self.n_cols // 16
            out_nv_np = np.array(nvfp4_slab[2], dtype=np.float32).reshape(-1) if self.has_nvfp4 else None
            for e in range(n_exp):
                f = int(mf[e])
                loc = int(ml[e])
                exp_code_off[e] = fid_code_base[f] + loc * self.m_rows * fid_wpr[f]
                if f == 7:
                    exp_scale_off[e] = fid_scale_base[7]
                    exp_nv_scale_off[e] = loc * self.m_rows * spr_nv
                    nv_outer_exp[e] = out_nv_np[loc]
                else:
                    exp_scale_off[e] = fid_scale_base[f] + loc * self.m_rows
            self.exp_fid = mx.array(mf.astype(np.uint32))
            self._kern_fid = self.exp_fid

        self.codes = mx.concatenate(codes_parts)
        self.scales = mx.concatenate(scales_parts)
        self.exp_code_off = mx.array(exp_code_off)
        self.exp_scale_off = mx.array(exp_scale_off)
        self.fids = _moe_kernel_fids(slab_by_fid, self.n_cols)
        ht_bytes = 4096 * sum(fid in self.fids for fid in (0, 1, 2))
        scalar_fids = _moe_scalar_fids(self.fids)
        self._periodic = bool(scalar_fids)
        self._stage_rtr = not self._periodic and _can_stage_rtr(self.fids, ht_bytes + 1024)
        self._fiber128 = (not self._stage_rtr) and _use_fiber128()
        self._lut_args_mpp = _lut_inputs(fast_luts)
        self._lut_args_prefill_v2 = _lut_inputs(fast_luts, staged=True)
        # Hybrid MPP prefill LUTs: for wide K (n>=1024, GU) keep 64 KiB rtr2_g2 while replacing
        # 128 KiB rtr1_g3/rtr3_g2 with 8 KiB L1 scalar LUTs; for narrow K (n<1024, DN) use 8 KiB
        # scalar LUTs for rtr1/rtr2/rtr3 to stay L1-resident across short tiles.
        self._lut_args_mpp_hybrid = list(self._lut_args_mpp)
        self._lut_args_mpp_hybrid[3] = self._lut_args_prefill_v2[3]
        if self.n_cols < 1024:
            self._lut_args_mpp_hybrid[4] = self._lut_args_prefill_v2[4]
        self._lut_args_mpp_hybrid[5] = self._lut_args_prefill_v2[5]
        if scalar_fids:
            # Metal embeds these offsets in each dispatch branch. An absent format may
            # have no real table in the pack, but must occupy its full slot.
            empty = mx.zeros((4096,), dtype=mx.float16)
            tables = [fast_luts[_RTR_FORMAT[f]].reshape(4096) if f in slab_by_fid else empty for f in scalar_fids]
            scalar_luts = mx.concatenate(tables) if len(tables) > 1 else tables[0]
            mx.eval(scalar_luts)
            self._lut_args_mpp[-1] = self._lut_args_prefill_v2[-1] = self._lut_args_mpp_hybrid[-1] = scalar_luts
        if self._fiber128:
            self._lut_args = build_moe_decode_luts(fast_luts, self.fids, staged=False, fiber128=True)
        else:
            self._lut_args = self._lut_args_prefill_v2 if self._stage_rtr else self._lut_args_mpp
        if self.has_nvfp4:
            s_nv_mx = nvfp4_slab[1] if isinstance(nvfp4_slab[1], mx.array) else mx.array(nvfp4_slab[1])
            self.nv_scales = mx.concatenate([s_nv_mx.astype(mx.uint8).reshape(-1), mx.zeros((64,), dtype=mx.uint8)])
            self.exp_nv_scale_off = mx.array(exp_nv_scale_off)
            self.nv_outer = mx.array(nv_outer_exp)
            self._nv_args = [
                self.nv_scales, self.exp_nv_scale_off, self.nv_outer,
                fast_luts["nvfp4_e2m1"], fast_luts["nvfp4_e4m3"],
            ]
            self._nv_tuple = tuple(self._nv_args)
            mx.eval(self.codes, self.scales, self.exp_fid, self._kern_fid, self.exp_code_off, self.exp_scale_off, self.nv_scales, self.exp_nv_scale_off, self.nv_outer)
        else:
            self._nv_args = []
            self._nv_tuple = ()
            mx.eval(self.codes, self.scales, self.exp_fid, self._kern_fid, self.exp_code_off, self.exp_scale_off)

    def plan_grouped(self, eids_flat: mx.array) -> mx.array:
        """Group up to four slots per expert. Either projection can consume the plan."""
        n_slots = eids_flat.size
        if n_slots > 256:
            raise ValueError("Grouped expert plans use 8-bit slot indices")
        plan_cap = 256 if self._periodic or n_slots > 64 else 64
        n_threads = 128 if self.n_experts <= 128 else 256
        return _make_moe_plan_only_kernel(self.fids, plan_cap=plan_cap, n_experts=self.n_experts)(
            inputs=[eids_flat.astype(mx.uint32), self.exp_fid, _u32(n_slots)],
            grid=(n_threads, 1, 1),
            threadgroup=(n_threads, 1, 1),
            output_shapes=[(1 + 2 * plan_cap,)],
            output_dtypes=[mx.uint32],
        )[0]

    def __call__(
        self,
        x_rot_f16: mx.array,
        eids_flat: mx.array,
        x_div: int,
        sorted_cache: tuple[mx.array, mx.array] | None = None,
        plan: mx.array | None = None,
        dynamic_routing: bool = False,
        sorted_in: bool = False,
        sorted_out: bool = False,
        x_raw_f16: mx.array | None = None,
        all_valid: bool = False,
    ) -> mx.array:
        n_slots = int(eids_flat.shape[0])
        nv_tail = [(x_raw_f16 if x_raw_f16 is not None else x_rot_f16).reshape(-1), *self._nv_args] if self.has_nvfp4 else []
        small_mpp = (not self.has_nvfp4) and self.n_experts == 256 and 0 < n_slots <= 256 and _has_mpp()
        if n_slots <= 8 and not sorted_in and not sorted_out:
            rps_t1 = 4
            sg, ntg = (4, 60) if _is_m4() else (8, 160)
            if small_mpp:
                if self._periodic:
                    rps_t1 = 2 if (self._fiber128 or self.n_cols >= 1024) else 4
                    sg = 8
                else:
                    # 32 simdgroups/TG saturates M5/M6 execution on integer trellis packs (rtr2/3/4).
                    rps_t1 = 4
                    sg = 32
                rows_per_tg = sg * rps_t1 * 2
                ntg = max(1, min(1024, (n_slots * self.m_rows + rows_per_tg - 1) // rows_per_tg))
            f128_kw = {} if self._fiber128 or self._stage_rtr else {"fiber128": False}
            kern = _make_unified_moe_kernel(
                self.n_cols,
                self.fids,
                "t1",
                rps=rps_t1,
                sg=sg,
                n_rg=self.n_rg,
                stage_rtr=self._stage_rtr,
                sentinel_safe=not all_valid,
                **f128_kw,
            )
            mt = _u32(self.m_rows, n_slots, x_div, ntg)
            return kern(
                inputs=[x_rot_f16.reshape(-1), self.codes, self.scales, self._kern_fid, self.exp_code_off, self.exp_scale_off, *self._lut_args, eids_flat.astype(mx.uint32), mt, *nv_tail],
                grid=(ntg * sg * 32, 1, 1),
                threadgroup=(sg * 32, 1, 1),
                output_shapes=[(n_slots, self.m_rows)],
                output_dtypes=[mx.float32],
            )[0]
        if n_slots <= 256 and not sorted_in and not sorted_out:
            # T=2..32 pre-planned lean half-warp mc=4 + low-reg c3/c4 + lpr=8 (avoids 32-token MPP tile padding!)
            if plan is None:
                plan = self.plan_grouped(eids_flat)
            if _is_m4():
                sg_g, rps_g = 8, 2
                lpr_g = 16 if (self.n_cols == 2304 and n_slots > 32) else 8
                ntg_g = 120 if (self.n_cols == 2304 and 40 < n_slots <= 56) else 160
            elif small_mpp:
                if self._fiber128 and self._periodic:
                    # rps=2 eliminates c3/c4 register spilling with multi-weight periodic LUTs on M5/M6.
                    sg_g = 16 if (self.n_cols >= 2048 or n_slots < 16) else 32
                    rps_g = 2
                    lpr_g = 16 if (self.n_cols >= 2048 and n_slots > 32) else 8
                else:
                    # 16 simdgroups/TG balances GU (n_cols>=2048) wave tails across M5/M6 cores; DN stays at 32.
                    sg_g = 16 if (self.n_cols >= 2048 or n_slots < 16) else 32
                    rps_g = 2 if n_slots <= 24 else 4
                    lpr_g = 8
                rows_per_tg = sg_g * rps_g * (32 // lpr_g)
                ntg_g = max(1, min(1024, (n_slots * self.m_rows + rows_per_tg - 1) // rows_per_tg))
            else:
                sg_g, rps_g, ntg_g, lpr_g = 8, 4, 160, 8
            f128_kw = {} if self._fiber128 or self._stage_rtr else {"fiber128": False}
            kern = _make_unified_moe_kernel(
                self.n_cols, self.fids, "grouped", rps=rps_g, sg=sg_g, lpr=lpr_g,
                n_rg=self.n_rg, stage_rtr=self._stage_rtr, **f128_kw,
            )
            # External routers can supply a compact plan. Its second array starts
            # after the count and the first equally sized array.
            mt = _u32(self.m_rows, x_div, ntg_g, 1 + plan.size // 2)
            return kern(
                inputs=[x_rot_f16.reshape(-1), self.codes, self.scales, self._kern_fid, self.exp_code_off, self.exp_scale_off, *self._lut_args, plan, mt, *nv_tail],
                grid=(ntg_g * sg_g * 32, 1, 1),
                threadgroup=(sg_g * 32, 1, 1),
                output_shapes=[(n_slots, self.m_rows)],
                output_dtypes=[mx.float32],
            )[0]
        # Larger MPP tiles amortise weight decoding for frequently selected experts.
        # The SIMD fallback has a fixed 32-token layout.
        offsets, order = sorted_cache if sorted_cache is not None else compute_moe_sorted_offsets(eids_flat, self.n_experts)
        mpp = _has_mpp()
        tile_t = 64 if mpp and self.n_experts == 256 and n_slots >= 8192 else 32
        units, ucnt, max_u = plan_moe_prefill_units(offsets, self.exp_fid, self.fids, n_slots, tile_t=tile_t)
        if mpp:
            m_tile, sg_p = 64, 4
            rblocks = (self.m_rows + m_tile - 1) // m_tile
            kern = _make_unified_moe_prefill_mpp_kernel(
                self.n_cols, self.fids, sorted_in=sorted_in, sorted_out=sorted_out, m_tile=m_tile, tile_t=tile_t, k_tile=32, sg=sg_p, n_rg=self.n_rg, scalar_rtr=True,
            )
            return kern(
                inputs=[x_rot_f16.reshape(-1), self.codes, self.scales, self._kern_fid, self.exp_code_off, self.exp_scale_off, *self._lut_args_mpp_hybrid, units, ucnt, _u32(self.m_rows, x_div), order, *nv_tail],
                grid=(max_u * sg_p * 32, rblocks, 1),
                threadgroup=(sg_p * 32, 1, 1),
                output_shapes=[(n_slots, self.m_rows)],
                output_dtypes=[mx.float32],
            )[0]
        sg_p, rb_p = 8, 2
        rows_per_tg = sg_p * 8 * rb_p
        rblocks = (self.m_rows + rows_per_tg - 1) // rows_per_tg
        kern = _make_unified_moe_prefill_v2_kernel(
            self.n_cols, self.fids, sorted_in=sorted_in, sorted_out=sorted_out, sg=sg_p, rb=rb_p, n_rg=self.n_rg,
        )
        return kern(
            inputs=[x_rot_f16.reshape(-1), self.codes, self.scales, self._kern_fid, self.exp_code_off, self.exp_scale_off, *self._lut_args_prefill_v2, units, ucnt, _u32(self.m_rows, x_div), order, *nv_tail],
            grid=(max_u * sg_p * 32, rblocks, 1),
            threadgroup=(sg_p * 32, 1, 1),
            output_shapes=[(n_slots, self.m_rows)],
            output_dtypes=[mx.float32],
        )[0]


__all__ = [
    "UnifiedMoESide",
    "_emit_decode_ch16_tg",
    "_make_moe_offsets_kernel",
    "_make_moe_plan_only_kernel",
    "_make_moe_prefill_unit_planner",
    "_make_unified_moe_kernel",
    "_make_unified_moe_prefill_mpp_kernel",
    "_make_unified_moe_prefill_v2_kernel",
    "_moe_kernel_fids",
    "_moe_periodic_lut_layout",
    "_moe_scalar_fids",
    "_moe_scalar_lut",
    "_use_fiber128",
    "build_moe_decode_luts",
    "compute_moe_sorted_offsets",
    "emit_moe_plan_metal_source",
    "emit_unified_moe_metal_source",
    "plan_moe_prefill_units",
]
