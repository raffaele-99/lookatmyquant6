"""Half-warp Apple Silicon Metal trellis matvec / dense matmul kernels.

Model-agnostic shared primitives extracted from `inkling/kernels.py` so `common/`
and `qwen4/` have zero runtime dependency on legacy `inkling/` modules.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx

from .format_metadata import PERIODIC_RTR_KSEQ, rtr_wpr

HASH_MULT_U32 = 0x9E3779B1
HASH_MULT_HEX = "0x9e3779b1u"

# Simdgroups per threadgroup, small enough for older chips such as the M1 Pro.
_SG = 8
# Threadgroup cap, scaled so the total thread count matches 80 threadgroups of 16 simdgroups.
_TG_COUNT = 80 * 16 // _SG


@lru_cache(maxsize=256)
def _meta_u32(*vals: int) -> mx.array:
    return mx.array(list(vals), dtype=mx.uint32)


class _TrellisWindow:
    """Generate word loads and constant 12-bit extracts for one reversed-stream chunk."""

    def __init__(self, k: int | str, n: int, ch: int, g: int = 1):
        seq = PERIODIC_RTR_KSEQ[k] if isinstance(k, str) else (k,)
        self.wpr = rtr_wpr(n, k) if isinstance(k, str) else n * k // 32
        assert n % ch == 0 and ch % len(seq) == 0 and ch % g == 0
        self.chunks = n // ch
        self.bits = (ch // len(seq)) * sum(seq)
        steps = seq * (ch // len(seq))
        self.offsets = [sum(steps[i + g:]) for i in range(0, ch, g)]

    def emit_base(self, a, chunk: str):
        a(f"const uint bit_base = ({self.chunks - 1}u - ({chunk})) * {self.bits}u;")
        a("const uint word_base = bit_base >> 5;")

    def emit_words(self, a, row_ptr: str) -> None:
        # Align the little-endian window once. Each state then uses constant register
        # indices and shifts. A 16-column chunk needs at most four loads, even at 5 bpw.
        span = self.offsets[0] + 12
        max_off = 32 - math.gcd(32, self.bits)
        loads = (span + max_off + 31) // 32
        a(f"const auto stream = ({row_ptr}) + word_base;")
        for i in range(loads):
            a(f"const uint raw{i} = word_base + {i}u < {self.wpr}u ? stream[{i}] : 0u;")
        for i in range((span + 31) // 32):
            val = f"raw{i}"
            if max_off:
                val += " >> (bit_base & 31u)"
                if i + 1 < loads:
                    val += f" | ((bit_base & 31u) ? raw{i + 1} << (32u - (bit_base & 31u)) : 0u)"
            a(f"const uint w{i} = {val};")

    @staticmethod
    def extract(bit: int, width: int) -> str:
        wi, off = divmod(bit, 32)
        if off + width <= 32:
            return f"extract_bits(w{wi}, {off}u, {width}u)"
        lo = 32 - off
        return f"insert_bits(extract_bits(w{wi}, {off}u, {lo}u), w{wi + 1}, {lo}u, {width - lo}u)"

    def emit_states(self, a, row_ptr: str) -> list[str]:
        self.emit_words(a, row_ptr)
        states = []
        for bit in self.offsets:
            wi, off = divmod(bit, 32)
            val = f"w{wi} >> {off}u"
            if off + 12 > 32:
                val += f" | w{wi + 1} << {32 - off}u"
            states.append(f"(({val}) & 4095u)")
        return states


@lru_cache(maxsize=64)
def make_halfwarp_trellis_kernel(
    k: int | str,
    n: int,
    g: int,
    lut_entries: int,
    hash_mult: int,
    sg: int = _SG,
    rps: int = 4,
):
    """Unified 16-lane-per-row Metal kernel for hashed and scalar (including periodic) trellises.

    Supports both:
      - Fused top-K MoE experts (`n_slots = 1..8`, `expert_ids[slot]` selects expert slab)
      - Dense matrix matvec / batched prefill (`n_slots = T`, `expert_ids = zeros(T)`, `shared_x = 0`)
    """
    ch = 16 if (n % 256 == 0 or isinstance(k, str) and n % 16 == 0) else 8
    window = _TrellisWindow(k, n, ch, g)
    iters = (window.chunks + 15) // 16
    wpr = window.wpr
    slots = 1 if g == 1 else (2 if g == 2 else 4)
    vec = "half" if slots == 1 else f"half{slots}"
    log2_K = int(round(math.log2(lut_entries)))
    shift = 32 - log2_K
    use_hash = hash_mult != 0

    header = f"#define RPS {rps}u\n#define SG {sg}u\n"
    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a("const uint hw = lane >> 4, hl = lane & 15u;")
    a("const uint tid = simd * 32u + lane;")
    a(f"const uint iters = {iters}u;")
    a(f"const uint wpr = {wpr}u;")
    a("const uint m_rows = meta[0];")
    a("const uint n_slots = meta[1];")
    a("const uint x_div = meta[2];")
    a("const uint ntg = meta[3];")
    a("bool any_valid = false;")
    a("for (uint s = 0; s < n_slots; s++) {")
    a("    if (expert_ids[s] != 0xFFFFFFFFu) { any_valid = true; break; }")
    a("}")
    a("if (!any_valid) {")
    a("    const ulong total = (ulong)n_slots * m_rows;")
    a(f"    const ulong stride = (ulong)ntg * {sg * 32}u;")
    a(f"    for (ulong i = (ulong)tg * {sg * 32}u + tid; i < total; i += stride) y[i] = 0.0f;")
    a("    return;")
    a("}")
    a(f"threadgroup {vec} tg_lut[{lut_entries}];")
    if slots == 1:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = lut[idx];")
    elif slots == 2:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
    else:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")

    # Round m_rows up to a multiple of RPS so each half-warp handles one slot cleanly!
    a("const uint blocks_per_slot = (m_rows + RPS - 1u) / RPS;")
    a("const uint total_blocks = n_slots * blocks_per_slot;")
    a("const uint blocks_per_tg = SG * 2u;")
    a("const ulong expert_code_stride = (ulong)m_rows * wpr;")
    a("for (uint rb = tg; rb * blocks_per_tg < total_blocks; rb += ntg) {")
    a("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
    a("    if (gb >= total_blocks) continue;")
    a("    const uint slot = gb / blocks_per_slot;")
    a("    const uint r0 = (gb - slot * blocks_per_slot) * RPS;")
    a("    const uint eid = expert_ids[slot];")
    a("    if (eid == 0xFFFFFFFFu) {")
    a("        if (hl == 0u) {")
    a("            #pragma unroll")
    a("            for (uint r = 0; r < RPS; r++) {")
    a("                if (r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = 0.0f;")
    a("            }")
    a("        }")
    a("        continue;")
    a("    }")
    a("    const uint x_row = (x_div == 1u) ? slot : (slot / x_div);")
    a(f"    const auto xs = x + (ulong)x_row * {n}u;")
    a("    const auto ecodes = codes + (ulong)eid * expert_code_stride;")
    a("    const auto escales = scales + (ulong)eid * m_rows;")
    a("    float acc[RPS];")
    a("    for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;")
    a("    for (uint it = 0; it < iters; it++) {")
    a("        const uint c = hl + 16u * it;")
    if window.chunks % 16:
        a(f"        if (c >= {window.chunks}u) continue;")
    a(f"        float xr[{ch}];")
    for i in range(ch):
        a(f"        xr[{i}] = xs[c * {ch}u + {i}u];")
    window.emit_base(a, "c")
    a("        #pragma unroll")
    a("        for (uint r = 0; r < RPS; r++) {")
    a("            const uint row = min(r0 + r, m_rows - 1u);")
    states = window.emit_states(a, "ecodes + (ulong)row * wpr")
    a("            float a_val = 0.0f;")
    for i, state in zip(range(0, ch, g), states):
        a(f"            {{ const uint s = {state};")
        if use_hash:
            a(f"              const uint idx = (s * {HASH_MULT_HEX}) >> {shift}u;")
        else:
            a("              const uint idx = s;")
        if slots == 1:
            a(f"              a_val += (float)tg_lut[idx] * xr[{i}]; }}")
        else:
            a(f"              const {vec} v = tg_lut[idx];")
            terms = " + ".join(f"(float)v[{t}] * xr[{i + t}]" for t in range(g))
            a(f"              a_val += {terms}; }}")
    a("            acc[r] += a_val;")
    a("        }")
    a("    }")
    a("    #pragma unroll")
    a("    for (uint r = 0; r < RPS; r++) {")
    a("        float s = acc[r];")
    a("        s += simd_shuffle_xor(s, 8u);")
    a("        s += simd_shuffle_xor(s, 4u);")
    a("        s += simd_shuffle_xor(s, 2u);")
    a("        s += simd_shuffle_xor(s, 1u);")
    a("        if (hl == 0u && r0 + r < m_rows) y[(ulong)slot * m_rows + r0 + r] = s * (float)escales[r0 + r];")
    a("    }")
    a("}")
    return mx.fast.metal_kernel(
        name=f"hw_tr_k{k}_n{n}_g{g}_E{lut_entries}_h{int(use_hash)}",
        input_names=["x", "codes", "scales", "lut", "expert_ids", "meta"],
        output_names=["y"],
        header=header,
        source="\n".join(L),
    )


def trellis_matvec(
    x_rot: mx.array,
    codes: mx.array,
    scales_f16: mx.array,
    lut_f16: mx.array,
    expert_ids: mx.array,
    m: int,
    n: int,
    k: int | str,
    g: int,
    lut_entries: int,
    hash_mult: int,
    shared_x: bool = False,
    tg_count: int = _TG_COUNT,
    x_div: int | None = None,
) -> mx.array:
    """Return float32[n_slots, m]. Pass a fixed bit width or a scalar trellis format name as k."""
    n_slots = int(expert_ids.shape[0])
    x_div_val = int(x_div) if x_div is not None else (n_slots if shared_x else 1)
    blocks_per_slot = (m + 3) // 4
    total_blocks = n_slots * blocks_per_slot
    ntg = max(1, min(tg_count, (total_blocks + 2 * _SG - 1) // (2 * _SG)))
    kern = make_halfwarp_trellis_kernel(k, n, g, lut_entries, hash_mult)
    meta = _meta_u32(m, n_slots, x_div_val, ntg)
    out = kern(
        inputs=[x_rot.astype(mx.float32).reshape(-1), codes.view(mx.uint32).reshape(-1), scales_f16.reshape(-1), lut_f16.reshape(-1), expert_ids, meta],
        grid=(ntg * _SG * 32, 1, 1),
        threadgroup=(_SG * 32, 1, 1),
        output_shapes=[(n_slots * m,)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(n_slots, m)


@lru_cache(maxsize=128)
def make_halfwarp_trellis_dense_bt_kernel(
    k: int | str,
    n: int,
    g: int,
    lut_entries: int,
    hash_mult: int,
    t_blk: int,
    sg: int = _SG,
):
    """Multi-token batched dense half-warp trellis kernel: reads each packed row ONCE for all `t_blk` tokens!

    Eliminates 8x redundant weight DRAM traffic and 8x redundant bit-unpacking/LUT lookups on
    dense attention linears & `lm_head` during DSpark block-8 verify and prefill.
    """
    ch = 16 if (n % 256 == 0 or isinstance(k, str) and n % 16 == 0) else 8
    window = _TrellisWindow(k, n, ch, g)
    iters = (window.chunks + 15) // 16
    wpr = window.wpr
    slots = 1 if g == 1 else (2 if g == 2 else 4)
    vec = "half" if slots == 1 else f"half{slots}"
    log2_K = int(round(math.log2(lut_entries)))
    shift = 32 - log2_K
    use_hash = hash_mult != 0

    header = f"#define SG {sg}u\n#define TBLK {t_blk}u\n"
    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a("const uint hw = lane >> 4, hl = lane & 15u;")
    a("const uint tid = simd * 32u + lane;")
    a(f"const uint iters = {iters}u;")
    a(f"const uint wpr = {wpr}u;")
    a("const uint m_rows = meta[0];")
    a("const uint ntg = meta[1];")
    a(f"threadgroup {vec} tg_lut[{lut_entries}];")
    if slots == 1:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = lut[idx];")
    elif slots == 2:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = half2(lut[2u * idx], lut[2u * idx + 1u]);")
    else:
        a(f"for (uint idx = tid; idx < {lut_entries}u; idx += {sg * 32}u) tg_lut[idx] = half4(lut[4u * idx], lut[4u * idx + 1u], lut[4u * idx + 2u], lut[4u * idx + 3u]);")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")

    # 1 row per half-warp -> 32 rows per threadgroup, zero register spill across TBLK tokens!
    a("const uint rows_per_tg = SG * 2u;")
    a("for (uint rb = tg; rb * rows_per_tg < m_rows; rb += ntg) {")
    a("    const uint row = rb * rows_per_tg + simd * 2u + hw;")
    a("    if (row >= m_rows) continue;")
    a("    float acc[TBLK];")
    a("    #pragma unroll")
    a("    for (uint t = 0; t < TBLK; t++) acc[t] = 0.0f;")
    a("    const auto row_codes = codes + (ulong)row * wpr;")
    a("    for (uint it = 0; it < iters; it++) {")
    a("        const uint c = hl + 16u * it;")
    if window.chunks % 16:
        a(f"        if (c >= {window.chunks}u) continue;")
    a(f"        const uint col0 = c * {ch}u;")
    window.emit_base(a, "c")
    states = window.emit_states(a, "row_codes")
    for i, state in zip(range(0, ch, g), states):
        a(f"            {{ const uint s = {state};")
        if use_hash:
            a(f"          const uint idx = (s * {HASH_MULT_HEX}) >> {shift}u;")
        else:
            a("          const uint idx = s;")
        if slots == 1:
            a("          const float v0 = (float)tg_lut[idx];")
            a("          #pragma unroll")
            a(f"          for (uint t = 0; t < TBLK; t++) acc[t] += v0 * x[(ulong)t * {n}u + col0 + {i}u]; }}")
        else:
            a(f"          const {vec} v = tg_lut[idx];")
            for u in range(g):
                a(f"          const float vf{u} = (float)v[{u}];")
            a("          #pragma unroll")
            terms = " + ".join(f"vf{u} * x[(ulong)t * {n}u + col0 + {i + u}u]" for u in range(g))
            a(f"          for (uint t = 0; t < TBLK; t++) acc[t] += {terms}; }}")
    a("    }")
    a("    const float sc = (float)scales[row];")
    a("    #pragma unroll")
    a("    for (uint t = 0; t < TBLK; t++) {")
    a("        float s = acc[t];")
    a("        s += simd_shuffle_xor(s, 8u);")
    a("        s += simd_shuffle_xor(s, 4u);")
    a("        s += simd_shuffle_xor(s, 2u);")
    a("        s += simd_shuffle_xor(s, 1u);")
    a("        if (hl == 0u) y[(ulong)t * m_rows + row] = s * sc;")
    a("    }")
    a("}")
    return mx.fast.metal_kernel(
        name=f"hw_tr_bt{t_blk}_k{k}_n{n}_g{g}_E{lut_entries}_h{int(use_hash)}",
        input_names=["x", "codes", "scales", "lut", "meta"],
        output_names=["y"],
        header=header,
        source="\n".join(L),
    )


def trellis_dense_matmul(
    x_rot: mx.array,
    codes: mx.array,
    scales_f16: mx.array,
    lut_f16: mx.array,
    m: int,
    n: int,
    k: int | str,
    g: int,
    lut_entries: int,
    hash_mult: int,
    tg_count: int = _TG_COUNT,
) -> mx.array:
    """Dense matrix multiply x_rot[T, n] @ W.T -> [T, m] reading packed weights 1x per 8-token block."""
    x2 = x_rot.astype(mx.float32).reshape(-1, n)
    T = int(x2.shape[0])
    if T == 1:
        return trellis_matvec(
            x2, codes, scales_f16, lut_f16, _meta_u32(0),
            m, n, k, g, lut_entries, hash_mult, x_div=1, tg_count=tg_count,
        )
    parts = []
    c_flat = codes.view(mx.uint32).reshape(-1)
    s_flat = scales_f16.reshape(-1)
    l_flat = lut_f16.reshape(-1)
    ntg = max(1, min(tg_count, (m + 2 * _SG - 1) // (2 * _SG)))
    meta = _meta_u32(m, ntg)
    for t0 in range(0, T, 8):
        tb = min(8, T - t0)
        if tb == 1:
            parts.append(trellis_matvec(
                x2[t0 : t0 + 1], codes, scales_f16, lut_f16, _meta_u32(0),
                m, n, k, g, lut_entries, hash_mult, x_div=1, tg_count=tg_count,
            ))
        else:
            kern = make_halfwarp_trellis_dense_bt_kernel(k, n, g, lut_entries, hash_mult, tb)
            out = kern(
                inputs=[x2[t0 : t0 + tb].reshape(-1), c_flat, s_flat, l_flat, meta],
                grid=(ntg * _SG * 32, 1, 1),
                threadgroup=(_SG * 32, 1, 1),
                output_shapes=[(tb * m,)],
                output_dtypes=[mx.float32],
            )[0]
            parts.append(out.reshape(tb, m))
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


__all__ = [
    "HASH_MULT_HEX",
    "HASH_MULT_U32",
    "_SG",
    "_TG_COUNT",
    "_TrellisWindow",
    "_meta_u32",
    "make_halfwarp_trellis_dense_bt_kernel",
    "make_halfwarp_trellis_kernel",
    "trellis_dense_matmul",
    "trellis_matvec",
]
