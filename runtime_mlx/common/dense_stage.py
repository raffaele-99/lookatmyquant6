"""Fused multi-matrix packed `DenseStage` Metal 4 / half-warp kernels and LUT preparation.

Provides `DenseStage`, `FMT_ID`, `build_fast_luts`, `_u32`, `_is_m4`, `_has_mpp`,
and the Metal 4 MPP evolved `dense_stage_matmul_evolved` kernel with zero imports
from legacy `runtime_mlx.inkling.*`.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Sequence

import mlx.core as mx
import numpy as np

from .format_metadata import (
    CUSTOM_RTR_FORMATS,
    PERIODIC_RTR_KSEQ,
    _CANONICAL_PERIODIC_SLABS,
    rtr_wpr,
)

from .repack import nvfp4_luts_mx
from .trellis_dense import HASH_MULT_HEX, _TrellisWindow

# Metal dispatch IDs are internal. Serialized Qwen4 IDs are translated by the loader.
FMT_ID = {
    "ht1": 0,
    "ht2": 1,
    "ht3": 2,
    "rtr1": 3,
    "rtr2": 4,
    "rtr3": 5,
    "rtr4": 6,
    "nvfp4": 7,
    "lm5": 9,
    "lm6": 10,
    "lm8": 11,
    "rtr1p5": 12,
    "rtr2p25": 13,
    "rtr2p5": 14,
    "rtr2p75": 15,
    "rtr3p5": 16,
    "rtr5": 17,
}

_RTR_FORMAT = {FMT_ID[fmt]: fmt for fmt in PERIODIC_RTR_KSEQ}
_NEW_RTR = {FMT_ID[fmt] for fmt in CUSTOM_RTR_FORMATS}
_CANONICAL_PERIODIC_FIDS = frozenset(FMT_ID[fmt] for fmt in _CANONICAL_PERIODIC_SLABS)


def _trellis_wpr(n: int, fid: int) -> int:
    if fid in _RTR_FORMAT:
        return rtr_wpr(n, _RTR_FORMAT[fid])
    return n * (fid + 1) // 32  # ht1..ht3


@lru_cache(maxsize=512)
def _u32(*vals: int) -> mx.array:
    return mx.array(list(vals), dtype=mx.uint32)


@lru_cache(maxsize=64)
def _f32_arr(*vals: float) -> mx.array:
    return mx.array(list(vals), dtype=mx.float32)


@lru_cache(maxsize=1)
def _is_m4() -> bool:
    if os.environ.get("LAMQ_M4_TUNE") == "0":
        return False
    arch = str(mx.device_info().get("architecture", "")).lower()
    return arch.startswith("applegpu_g16")


@lru_cache(maxsize=1)
def _has_mpp() -> bool:
    """Detect Apple M5+ MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`) Neural Accelerator support once."""
    if os.environ.get("LAMQ_FORCE_MPP") == "0":
        return False
    info = mx.device_info()
    arch = str(info.get("architecture", "")).lower()
    if any(arch.startswith(p) for p in ("applegpu_g13", "applegpu_g14", "applegpu_g15", "applegpu_g16")):
        return False
    try:
        k = mx.fast.metal_kernel(
            name="ink_mpp_probe",
            input_names=["a"],
            output_names=["b"],
            header="#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;",
            source="if (thread_position_in_grid.x == 0u) b[0] = a[0];",
        )
        out = k(
            inputs=[mx.zeros((1,), dtype=mx.float16)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.float16],
        )[0]
        mx.eval(out)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------- L1 Multi-Table LUT Preparation

def build_rtr_multitable(lut_f16: mx.array, k: int, g: int) -> mx.array:
    """Build bit-exact multi-weight L1 table for a 12-bit scalar trellis (`rtr1..rtr3`).

    Column `j` has its 12-bit state at bit `(n - 1 - j) * k`. Extracting `12 + (g - 1) * k` bits
    at `last = j + g - 1` fixes all `g` consecutive weights: column `j + t` sits at bit `(g - 1 - t) * k`.
    """
    vals = np.array(lut_f16, dtype=np.float16).reshape(4096)
    bits = 12 + (g - 1) * k
    idx = np.arange(1 << bits, dtype=np.int64)
    slots = 1 if g == 1 else (2 if g == 2 else 4)
    out = np.zeros((len(idx), slots), dtype=np.float16)
    for t in range(g):
        out[:, t] = vals[(idx >> ((g - 1 - t) * k)) & 4095]
    return mx.array(out.reshape(-1))


def build_fiber128_table(lut_f16: mx.array) -> mx.array:
    """Build exact 128.0 KiB `(8192, 8)` FP16 De Bruijn `Fiber128-Triple` LUT for `(2,2)` triples and `(2)` pairs."""
    b = np.array(lut_f16, dtype=np.float16).reshape(4096)
    idx = np.arange(8192, dtype=np.int32)
    m = idx & 4095
    t0 = idx >> 12
    f = np.stack(
        [
            b[m],
            b[(t0 << 10) | (m >> 2)],
            b[2048 | (t0 << 10) | (m >> 2)],
            b[idx >> 1],
            b[(m << 2) & 4095],
            b[((m << 2) | 1) & 4095],
            b[((m << 2) | 2) & 4095],
            b[((m << 2) | 3) & 4095],
        ],
        axis=-1,
    )
    return mx.array(f.reshape(-1))


_FIBER128_HDR = """
struct F128Half8 { half4 lo; half4 hi; };
inline half f128_sel4(half4 h, uint c) {
    half a = (c & 1u) ? h.y : h.x;
    half b = (c & 1u) ? h.w : h.z;
    return (c & 2u) ? b : a;
}
inline half3 f128_dec_t22(const device F128Half8* F, uint w16) {
    F128Half8 e = F[(w16 >> 2u) & 8191u];
    return half3((w16 & 32768u) ? e.lo.z : e.lo.y, e.lo.x, f128_sel4(e.hi, w16 & 3u));
}
"""

_PERIODIC_FAST_SPECS: dict[str, tuple[str, str, int]] = {
    "rtr1p5": ("rtr1p5_g2", "g2", 2),
    "rtr2p25": ("rtr2p25_f128", "f128", 0),
    "rtr2p5": ("rtr2p5_g3", "g3", 3),
    "rtr2p75": ("rtr2p75_g3", "g3", 3),
    "rtr3p5": ("rtr3p5_g3", "g3", 3),
}


def build_fast_luts(luts: dict[str, mx.array], *, base: dict[str, mx.array] | None = None) -> dict[str, mx.array]:
    """Prepare half tables at load time. Layer overrides share all unaffected buffers with the model."""
    raw = ("ht1", "ht2", "ht3", *PERIODIC_RTR_KSEQ)
    vectors = (("rtr1", 2), ("rtr1", 3), ("rtr2", 2), ("rtr3", 2))
    if base is None:
        dummy = mx.zeros((512,), dtype=mx.float16)
        fast = dict.fromkeys(raw, dummy)
        fast.update({f"{fmt}_g{g}": dummy for fmt, g in vectors})
        fast["rtr2_f128"] = dummy
        for key, _, _ in _PERIODIC_FAST_SPECS.values():
            fast[key] = dummy
        e2m1, e4m3 = nvfp4_luts_mx()[:2]
        fast["nvfp4_e2m1"] = e2m1.reshape(-1).astype(mx.float16)
        fast["nvfp4_e4m3"] = e4m3.reshape(-1).astype(mx.float16)
    else:
        fast = base.copy()
        fast.pop("_moe_f128_cache", None)
    for fmt in (*raw, "nvfp4_e2m1", "nvfp4_e4m3"):
        if fmt in luts:
            fast[fmt] = luts[fmt].reshape(-1).astype(mx.float16)
    for fmt, g in vectors:
        if fmt in luts:
            fast[f"{fmt}_g{g}"] = build_rtr_multitable(luts[fmt], PERIODIC_RTR_KSEQ[fmt][0], g)
    if "rtr2" in luts:
        fast["rtr2_f128"] = build_fiber128_table(luts["rtr2"])
    for fmt, (key, kind, step) in _PERIODIC_FAST_SPECS.items():
        if fmt in luts:
            fast[key] = build_fiber128_table(luts[fmt]) if kind == "f128" else build_rtr_multitable(luts[fmt], step, 2)
    mx.eval(fast)
    return fast


# =============================================================================
# Metal 4 / MPP Evolved DenseStage (`dense_stage_matmul_evolved`)
# =============================================================================

_DS_LUT = {
    0: "ht1",
    1: "ht2",
    2: "ht3",
    3: "rtr1_g3",
    4: "rtr2_g2",
    5: "rtr3_g2",
    6: "rtr4",
}
_DS_SIZE = {0: 2048, 1: 2048, 2: 2048, 6: 4096, 9: 32, 10: 64, 11: 256}


@lru_cache(maxsize=128)
def _ds_meta(width: int, nm: int, tokens: int) -> mx.array:
    return mx.array([width, nm, tokens], dtype=mx.uint32)


def _ds_decode(f: int, n: int) -> str:
    src = [
        f"""
    inline Chunk unpack{f}(device const uint *p, uint c,
                           threadgroup const half *tab,
                           device const half *pairtab) {{
        Chunk v;
    """
    ]
    if f == 11:
        src.append("uint4 a=uint4(*(device const packed_uint4*)(p+4*c));")
        for q in range(4):
            terms = [f"tab[(a[{q}]>>{8 * i})&255u]" for i in range(4)]
            src.append(f"v.q[{q}]=half4({','.join(terms)});")
    else:
        if f == 9:
            src.append("uint b=80u*c,h=b>>5,w0=p[h],w1=p[h+1u],w2=p[h+2u];")
            src.append("uint a0=(c&1u)?((w0>>16)|(w1<<16)):w0;")
            src.append("uint a1=(c&1u)?((w1>>16)|(w2<<16)):w1;")
            src.append("uint a2=(c&1u)?(w2>>16):(w2&0xFFFFu);")
        elif f == 10:
            src.append("uint a0=p[3*c],a1=p[3*c+1],a2=p[3*c+2];")
        else:
            k = f + 1 if f < 3 else f - 2
            src.append(f"uint b=({n}u-16u*(c+1u))*{k}u,h=b>>5;")
            bits = 16 * k + 12 - k
            nw = (bits + (16 if k & 1 else 0) + 31) // 32
            for j in range(nw):
                read = f"p[h+{j}u]"
                if 32 * (j + 1) > 16 * k:
                    read = f"h+{j}u<{n * k // 32}u?{read}:0u"
                src.append(f"uint w{j}={read};")
            for j in range((bits + 31) // 32):
                value = f"w{j}"
                if k & 1:
                    shifted = f"(w{j}>>16)"
                    if j + 1 < nw:
                        shifted += f"|(w{j + 1}<<16)"
                    value = f"(b&16u)?({shifted}):w{j}"
                src.append(f"uint a{j}={value};")

        def field(off: int, size: int) -> str:
            j, s = divmod(off, 32)
            expr = f"(a{j}>>{s})"
            if s + size > 32:
                expr = f"({expr}|(a{j + 1}<<{32 - s}))"
            return f"({expr}&{(1 << size) - 1}u)"

        if f == 3:
            vals = []
            for i in range(0, 16, 3):
                g = min(3, 16 - i)
                ix = field(16 - i - g, 11 + g)
                src.append(f"half4 h{i}=((device const half4*)pairtab)[{ix}];")
                vals.extend(f"h{i}[{3 - g + t}]" for t in range(g))
            for q in range(4):
                src.append(f"v.q[{q}]=half4({','.join(vals[4 * q : 4 * q + 4])});")
        else:
            for q in range(4):
                i = q * 4
                if f < 2:
                    ix = field((12 - i) * k, 12)
                    value = f"((threadgroup const half4*)tab)[({ix}*0x9E3779B1u)>>23]"
                elif f < 6:
                    values = []
                    for j in (i, i + 2):
                        if f == 2:
                            ix = field((14 - j) * k, 12)
                            values.append(
                                f"((threadgroup const half2*)tab)[({ix}*0x9E3779B1u)>>22]"
                            )
                        else:
                            ix = field((14 - j) * k, 12 + k)
                            values.append(f"((device const half2*)pairtab)[{ix}]")
                    value = "half4(" + ",".join(values) + ")"
                else:
                    fields = [
                        field(j * 5, 5) if f == 9 else (field(j * 6, 6) if f == 10 else field((15 - j) * 4, 12))
                        for j in range(i, i + 4)
                    ]
                    value = "half4(" + ",".join(f"tab[{a}]" for a in fields) + ")"
                src.append(f"v.q[{q}]={value};")
    return "\n".join(src + ["return v;", "}"])


def _ds_vector(f: int, n: int, t: int, m: int, lanes: int, rps: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    red = "\n".join(
        f"v+=simd_shuffle_xor(v,{1 << i}u);"
        for i in range(lanes.bit_length() - 2, -1, -1)
    )
    return f"""
    for(uint rb=block;rb<nb;rb+=workers) {{
        uint row0=rb*{m}u+(tid/{lanes}u)*{rps}u;
        uint sub=tid%{lanes}u;
        float4 acc[{rps}][{t}]={{}};
        for(uint c=sub;c<{n // 16}u;c+={lanes}u) {{
            float4 xx[{t}][4];
            #pragma unroll
            for(uint u=0;u<{t}u;++u) {{
                device const half4* xp=(device const half4*)(xin+u*{n}u+16*c);
                #pragma unroll
                for(uint j=0;j<4;++j) xx[u][j]=float4(xp[j]);
            }}
            #pragma unroll
            for(uint r=0;r<{rps}u;++r) {{
                uint row=min(row0+r,rows-1u);
                Chunk w=unpack{f}(code+ulong(row)*wpr,c,tab,{lut});
                #pragma unroll
                for(uint j=0;j<4;++j) {{
                    float4 ww=float4(w.q[j]);
                    #pragma unroll
                    for(uint u=0;u<{t}u;++u)
                        acc[r][u]=fma(ww,xx[u][j],acc[r][u]);
                }}
            }}
        }}
        #pragma unroll
        for(uint r=0;r<{rps}u;++r) {{
            #pragma unroll
            for(uint u=0;u<{t}u;++u) {{
                float4 a=acc[r][u];
                float v=(a.x+a.y)+(a.z+a.w);
                {red}
                if(sub==0 && row0+r<rows)
                    y[ulong(u)*width+out0+row0+r]=v*float(scale[row0+r]);
            }}
        }}
    }}
    """


def _ds_unpack_body(f: int, n: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    return f"""
    uint row=block*16u+(tid>>4);
    if(row<rows) {{
        half s=scale[row];
        for(uint c=tid&15u;c<{n // 16}u;c+=16u) {{
            Chunk w=unpack{f}(code+ulong(row)*wpr,c,tab,{lut});
            device half4* dst=(device half4*)(y+ulong(row)*{n}u+c*16u);
            #pragma unroll
            for(uint q=0;q<4;++q) dst[q]=w.q[q]*s;
        }}
    }}
    """


def _ds_tiles(m: int, t: int, k: int, sg: int) -> str:
    return f"""
    threadgroup half4 ws[{m * k // 4}],xs[{t * k // 4}];
    constexpr auto desc=matmul2d_descriptor({m},{t},{k},false,true,false,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<{sg}>> op;
    using EW=metal::extents<int,{k},{m}>;
    using EX=metal::extents<int,{k},{t}>;
    auto wt=metal::tensor<threadgroup half,EW,metal::tensor_inline>(
        (threadgroup half*)ws,EW());
    auto xt=metal::tensor<threadgroup half,EX,metal::tensor_inline>(
        (threadgroup half*)xs,EX());
    auto dst=op.get_destination_cooperative_tensor<decltype(wt),decltype(xt),float>();
    #pragma unroll
    for(uint16_t i=0;i<dst.get_capacity();++i)
        if(dst.is_valid_element(i)) dst[i]=0.f;
    uint t0=threadgroup_position_in_grid.y*{t}u,base=block*{m}u;
    """


def _ds_matrix(f: int, n: int, m: int, t: int, k: int, sg: int, splits: int) -> str:
    lut = f"lut{f}" if 3 <= f <= 5 else "levels"
    steps = n // k
    return f"""
    for(uint s=part*{steps}u/{splits}u;s<(part+1u)*{steps}u/{splits}u;++s) {{
        #pragma unroll
        for(uint j=tid;j<{m * k // 16}u;j+={32 * sg}u) {{
            uint row=min(base+j/{k // 16}u,rows-1u);
            Chunk w=unpack{f}(code+ulong(row)*wpr,s*{k // 16}u+j%{k // 16}u,tab,{lut});
            #pragma unroll
            for(uint q=0;q<4;++q) ws[4*j+q]=w.q[q];
        }}
        #pragma unroll
        for(uint j=tid;j<{t * k // 4}u;j+={32 * sg}u) {{
            uint u=t0+j/{k // 4}u;
            xs[j]=u<tokens ? *(device const half4*)(xin+ulong(u)*{n}u+
                     s*{k}u+4*(j%{k // 4}u)) : half4(0.0h);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(wt,xt,dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    """


@lru_cache(maxsize=96)
def _ds_kernel(
    mode: str,
    n: int,
    fs: tuple[int, ...],
    m: int,
    t: int,
    k: int,
    sg: int,
    lanes: int,
    rps: int,
    limit: int,
    splits: int,
):
    cap = max(4, max(_DS_SIZE.get(f, 0) for f in fs))
    assert 2 * (cap + (m + t) * k) <= 32768
    header = ""
    if mode == "mpp":
        header = (
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace mpp::tensor_ops;\n"
        )
    header += "struct Chunk { half4 q[4]; };\n"
    header += "\n".join(_ds_decode(f, n) for f in fs)
    worker = f"min(nb,{limit}u)" if limit else "nb"
    src = f"""
    uint tid=thread_position_in_threadgroup.x,block=threadgroup_position_in_grid.x;
    uint part=threadgroup_position_in_grid.z;
    uint width=meta[0],nm=meta[1],tokens=meta[2];
    uint mi=0,nb=0,workers=0;
    for(;mi<nm;++mi) {{
        nb=(dims[8*mi+1]+{m - 1}u)/{m}u;
        workers={worker};
        if(block<workers) break;
        block-=workers;
    }}
    if(mi==nm) return;
    device const uint *d=dims+8*mi,*code=codes+d[3];
    device const half *scale=scales+d[4],*xin=x+ulong(d[7])*tokens*{n}u;
    uint fid=d[0],rows=d[1],wpr=d[2],out0=d[6];
    threadgroup half4 table4[{cap // 4}];
    threadgroup half *tab=(threadgroup half*)table4;
    """
    staged = [f for f in fs if f in _DS_SIZE]
    if staged:
        src += "switch(fid){\n"
        for f in staged:
            if f < 7:
                copy = (
                    f"for(uint j=tid;j<{_DS_SIZE[f] // 4}u;j+={32 * sg}u)"
                    f" table4[j]=((device const half4*)lut{f})[j];"
                )
            else:
                copy = (
                    f"for(uint j=tid;j<{_DS_SIZE[f]}u;j+={32 * sg}u)"
                    " tab[j]=levels[d[5]+j];"
                )
            src += f"case {f}: {copy} break;\n"
        src += "}\nthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
    if mode == "mpp":
        src += _ds_tiles(m, t, k, sg)
    src += "switch(fid){\n"
    for f in fs:
        if mode == "mpp":
            body = _ds_matrix(f, n, m, t, k, sg, splits)
        elif mode == "unpack":
            body = _ds_unpack_body(f, n)
        else:
            body = _ds_vector(f, n, t, m, lanes, rps)
        src += f"case {f}: {{\n{body}\nbreak; }}\n"
    src += "}\n"
    if mode == "mpp":
        src += """
        #pragma unroll
        for(uint16_t i=0;i<dst.get_capacity();++i) {
            if(dst.is_valid_element(i)) {
                auto p=dst.get_multidimensional_index(i);
                uint u=t0+uint(p[0]),r=base+uint(p[1]);
                if(u<tokens && r<rows)
                    y[(ulong(part)*tokens+u)*width+out0+r]=dst[i]*float(scale[r]);
            }
        }
        """
    tag = "_".join(map(str, fs))
    return mx.fast.metal_kernel(
        name=(
            f"ink_se_ds_{mode}_n{n}_f{tag}_m{m}_t{t}_k{k}_s{sg}"
            f"_l{lanes}_r{rps}_p{limit}_z{splits}"
        ),
        input_names=["x", "codes", "scales", "levels", "dims", "meta"]
        + [f"lut{f}" for f in fs if f < 7],
        output_names=["y"],
        source=src,
        header=header,
    )


def dense_stage_matmul_evolved(
    x_rot_f16: mx.array,
    codes: mx.array,
    scales: mx.array,
    levels: mx.array,
    dims: mx.array,
    slices: tuple[tuple[int, int], ...],
    fids: tuple[int, ...],
    n: int,
    total_out: int,
    T: int,
    fast_luts: dict[str, mx.array],
) -> mx.array:
    """SpecEvolve M5 Metal 4 DenseStage matmul (`T==1`, `T>=9`, and large LM head `T>=5`)."""
    fs = tuple(sorted(set(fids)))
    if T == 0 or total_out == 0:
        return mx.zeros((T, total_out), dtype=mx.float32)

    large = total_out >= 32768
    limit = 0
    splits = 1
    cap = max(4, max(_DS_SIZE.get(f, 0) for f in fs))

    if (
        T >= 128
        and len(slices) == 1
        and slices[0] == (0, total_out)
        and total_out <= 16384
    ):
        mode = "unpack"
        sg, m, t, k, lanes, rps = 8, 16, 1, 0, 0, 0
    elif T <= 4:
        mode = "dot"
        sg = 4 if large else 2
        lanes = 8 if large and T == 1 else 16
        rps = 4 if large and T == 1 else (2 if T == 1 or large else 1)
        m, t, k = sg * 32 // lanes * rps, T, 0
        if large:
            limit = 640
    else:
        mode = "mpp"
        lanes = rps = 0
        t = 8 if T <= 8 else 16 if T <= 16 else 32 if T <= 64 else 64
        m = 128 if T >= 128 else 64
        sg = 8 if m == 128 else 4
        if m == 128:
            k = 64 if 2 * (cap + (m + t) * 64) <= 32768 else 32
        else:
            k = 64 if 2 * (cap + (m + t) * 64) <= 16384 else 32

    counts = [(hi - lo + m - 1) // m for lo, hi in slices]
    blocks = sum(min(c, limit) if limit else c for c in counts)
    ty = (T + t - 1) // t if mode == "mpp" else 1
    if mode == "mpp" and not large:
        groups = blocks * ty
        bound = 8 if T <= 16 else 4
        while (
            splits < bound
            and groups * splits < 240
            and total_out * T * (2 * splits) <= 4 * 1024 * 1024
            and (n // k) % (splits * 2) == 0
        ):
            splits *= 2

    run = _ds_kernel(mode, n, fs, m, t, k, sg, lanes, rps, limit, splits)
    if mode == "unpack":
        shape = (total_out, n)
        dtype = mx.float16
    else:
        shape = (T, total_out) if splits == 1 else (splits, T, total_out)
        dtype = mx.float32

    y = run(
        inputs=[
            x_rot_f16.reshape(-1),
            codes,
            scales,
            levels,
            dims,
            _ds_meta(total_out, len(slices), T),
        ]
        + [fast_luts[_DS_LUT[f]] for f in fs if f < 7],
        grid=(blocks * 32 * sg, ty, splits),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]
    if mode == "unpack":
        return (x_rot_f16.reshape(T, n) @ y.T).astype(mx.float32)
    return y if splits == 1 else mx.sum(y, axis=0)


# ----------------------------------------------------------------------------- Shared Format Decode Helpers (ch = 16)

_RTR_ARGS = "const threadgroup half* tv_rtr1, const threadgroup half* tv_rtr2, const threadgroup half* tv_rtr3, "


def _rtr_value(fid: int, g: int, ex: str, staged: bool = True) -> str:
    """The `g` weights that the `12 + (g - 1) * k` bits `ex` fix, read from the 4,096-entry table in threadgroup memory."""
    k = fid - 2
    if not staged:
        return f"tv_rtr{k}[{ex}]"
    vals = [f"tv_rtr{k}[(({ex}) >> {(g - 1 - t) * k}u) & 4095u]" for t in range(g)]
    return f"half4({', '.join(vals)}, 0.0h)" if g == 3 else f"half2({', '.join(vals)})"


def _emit_rtr_tables(a, fids, tid: str, n_threads: int):
    """Copy each `rtr1..rtr3` base table the kernel uses (8 KB each) into threadgroup memory; the caller emits the barrier."""
    for k in (1, 2, 3):
        if k + 2 in fids:
            a(f"threadgroup half tv_rtr{k}[4096]; for (uint idx = {tid}; idx < 4096u; idx += {n_threads}u) tv_rtr{k}[idx] = lut_rtr{k}[idx];")
        else:
            a(f"threadgroup half tv_rtr{k}[1];")


def _can_stage_rtr(fids: tuple[int, ...], threadgroup_bytes: int) -> bool:
    # Leave room for alignment and dummy tables under Metal's 32 KiB limit.
    count = sum(fid in fids for fid in (3, 4, 5))
    return bool(count and threadgroup_bytes + count * 8192 <= 31 * 1024 and not _has_mpp())


def _rtr_params(staged: bool, rtr1_vec: int = 4) -> str:
    if staged:
        return _RTR_ARGS
    return f"const device half{rtr1_vec}* tv_rtr1, const device half2* tv_rtr2, const device half2* tv_rtr3, "


def _emit_rtr_bindings(a, fids, tid: str, n_threads: int, staged: bool, rtr1_vec: int = 4):
    if staged:
        _emit_rtr_tables(a, fids, tid, n_threads)
    else:
        for k in (1, 2, 3):
            ty = f"half{rtr1_vec}" if k == 1 else "half2"
            a(f"const device {ty}* tv_rtr{k} = (const device {ty}*)lut_rtr{k};")


def _lut_inputs(fast_luts, *, staged: bool = False, sg8: bool = False):
    trellis = ("rtr1", "rtr2", "rtr3") if staged else (
        "rtr1_g2" if sg8 else "rtr1_g3", "rtr2_g2", "rtr3_g2"
    )
    return [fast_luts[name] for name in ("ht1", "ht2", "ht3", *trellis, "rtr4")]


def _emit_decode_ch16(
    a,
    fid: int,
    n: int,
    *,
    ptr_expr: str,
    wpr_expr: str,
    mode: str,
    t_or_c: int,
    x_expr_fn,
    acc_expr_fn,
    dequant_out_expr: str = "",
    stage_rtr: bool = False,
    item_lut: str | None = None,
    acc_f32: bool = False,
    fiber128_rtr2: bool = False,
    periodic_fast_lut: tuple[str, str] | None = None,
):
    """Decode 16 columns into a dot product or scaled half weights.

    An item-specific table holds raw entries. Scalar trellises read these entries with
    a compile-time bit schedule and accumulate in float, including fixed-rate overrides.
    """
    if periodic_fast_lut is not None and fid in _RTR_FORMAT and mode == "dot":
        kind, lut_ptr = periodic_fast_lut
        fmt_name = _RTR_FORMAT[fid]
        window = _TrellisWindow(fmt_name, n, 16)
        offs = window.offsets
        window.emit_base(a, "c")
        window.emit_words(a, ptr_expr)
        if kind == "f128":
            # rtr2p25: (0,1,2), (3,4,5), 6, (7,8,9), 10, (11,12,13), 14, 15 -> 8 loads (vs 16)
            a(f"const device F128Half8* pf = (const device F128Half8*)({lut_ptr});")
            a(f"const half3 t0 = f128_dec_t22(pf, {window.extract(offs[2], 16)});")
            a(f"const half3 t1 = f128_dec_t22(pf, {window.extract(offs[5], 16)});")
            a(f"const half fw6 = pf[{window.extract(offs[6], 12)}].lo.x;")
            a(f"const half3 t2 = f128_dec_t22(pf, {window.extract(offs[9], 16)});")
            a(f"const half fw10 = pf[{window.extract(offs[10], 12)}].lo.x;")
            a(f"const half3 t3 = f128_dec_t22(pf, {window.extract(offs[13], 16)});")
            a(f"const half fw14 = pf[{window.extract(offs[14], 12)}].lo.x;")
            a(f"const half fw15 = pf[{window.extract(offs[15], 12)}].lo.x;")
            q_exprs = (
                "half4(t0.x, t0.y, t0.z, t1.x)",
                "half4(t1.y, t1.z, fw6, t2.x)",
                "half4(t2.y, t2.z, fw10, t3.x)",
                "half4(t3.y, t3.z, fw14, fw15)",
            )
            for q, qe in enumerate(q_exprs):
                a(f"{{ const half4 v = {qe};")
                for b in range(t_or_c):
                    a(f"  {acc_expr_fn(b)} += dot(float4(v), float4({x_expr_fn(b, q)}));")
                a("}")
            return
        nb = 14 if kind == "g2" else 15
        a(f"const device half2* pp = (const device half2*)({lut_ptr});")
        if fmt_name == "rtr3p5":
            # rtr3p5: 0, (1,2), (3,4), (5,6), (7,8), (9,10), (11,12), (13,14), 15 -> 9 loads (vs 16)
            a(f"const half fw0 = pp[{window.extract(offs[0], 12)}].y;")
            for pk, col in enumerate((2, 4, 6, 8, 10, 12, 14)):
                a(f"const half2 p{pk} = pp[{window.extract(offs[col], nb)}];")
            a(f"const half fw15 = pp[{window.extract(offs[15], 12)}].y;")
            q_exprs = (
                "half4(fw0, p0.x, p0.y, p1.x)",
                "half4(p1.y, p2.x, p2.y, p3.x)",
                "half4(p3.y, p4.x, p4.y, p5.x)",
                "half4(p5.y, p6.x, p6.y, fw15)",
            )
            for q, qe in enumerate(q_exprs):
                a(f"{{ const half4 v = {qe};")
                for b in range(t_or_c):
                    a(f"  {acc_expr_fn(b)} += dot(float4(v), float4({x_expr_fn(b, q)}));")
                a("}")
            return
        # rtr1p5 (g2), rtr2p5 (g3), rtr2p75 (g3): all 8 even pairs (2k, 2k+1) -> 8 loads (vs 16)
        for q in range(4):
            e0 = window.extract(offs[q * 4 + 1], nb)
            e1 = window.extract(offs[q * 4 + 3], nb)
            a(f"{{ const half2 p0 = pp[{e0}], p1 = pp[{e1}]; const half4 v = half4(p0, p1);")
            for b in range(t_or_c):
                a(f"  {acc_expr_fn(b)} += dot(float4(v), float4({x_expr_fn(b, q)}));")
            a("}")
        return
    if item_lut is not None and fid in _RTR_FORMAT:
        window = _TrellisWindow(_RTR_FORMAT[fid], n, 16)
        window.emit_base(a, "c")
        states = window.emit_states(a, ptr_expr)
        for q in range(4):
            vals = ", ".join(f"{item_lut}[{state}]" for state in states[q * 4:q * 4 + 4])
            a(f"{{ const half4 v = half4({vals});")
            if mode == "dequant":
                a(f"*(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(v) * sc);")
            else:
                for b in range(t_or_c):
                    a(f"{acc_expr_fn(b)} += dot(float4(v), float4({x_expr_fn(b, q)}));")
            a("}")
        return
    if fid in (0, 1):  # ht1 (k=1) or ht2 (k=2): g=4, K=512 hash in tg_ht1 / tg_ht2
        k = 1 if fid == 0 else 2
        wpr_c = (n * k) // 32
        tgn = f"((const device half4*){item_lut})" if item_lut is not None else ("tg_ht1" if fid == 0 else "tg_ht2")
        a(f"            const uint B = ({n}u - 16u * (c + 1u)) * {k}u, w0 = B >> 5;")
        if k == 1:
            a("            const uint o = B & 31u;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        a(f"            uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        if k == 1:
            a("            if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v >>= 16u; }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q in range(4):
            bit = (15 - (q * 4 + 3)) * k
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
            a(f"            {{ const half4 v = {tgn}[(({ex}) * {HASH_MULT_HEX}) >> 23u];")
            if mode == "dequant":
                a(f"              *(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(v) * sc); }}")
            else:
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(v, {x_expr_fn(b, q)});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 2:  # ht3 (k=3, g=2, K=1024 hash in tg_ht3)
        wpr_c = (n * 3) // 32
        tgn = f"((const device half2*){item_lut})" if item_lut is not None else "tg_ht3"
        a(f"            const uint B = ({n}u - 16u * (c + 1u)) * 3u, w0 = B >> 5, o = B & 31u;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        a(f"            uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u, w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
        a("            if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v = (w1v >> 16u) | (w2v << 16u); w2v >>= 16u; }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for i in range(0, 16, 2):
            bit = (15 - (i + 1)) * 3
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
            a(f"            {{ const half2 v = {tgn}[(({ex}) * {HASH_MULT_HEX}) >> 22u];")
            if mode == "dequant":
                a(f"              *(device half2*)({dequant_out_expr} + {i}u) = half2(float2(v) * sc); }}")
            else:
                q = i // 4
                sub = "xy" if (i % 4 == 0) else "zw"
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(v, {x_expr_fn(b, q)}.{sub});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 3:  # rtr1 (k=1, g=3: 14 bits fix 3 weights in tv_rtr1)
        wpr_c = n // 32
        a(f"            const uint B = ({n}u - 16u * (c + 1u)), w0 = B >> 5, o = B & 31u;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        a(f"            uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        a("            if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v >>= 16u; }")
        if mode == "dequant":
            a("            {")
            for ci, (i, gg) in enumerate([(0, 3), (3, 3), (6, 3), (9, 3), (12, 3), (15, 1)]):
                bit = 15 - (i + gg - 1)
                nb = 12 + (gg - 1)
                wi, off = bit >> 5, bit & 31
                ex = f"extract_bits(w{wi}v, {off}u, {nb}u)" if off + nb <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {nb-(32-off)}u)"
                a(f"              const half4 v{ci} = {_rtr_value(3, 3, ex, stage_rtr)};")
            a(f"              *(device half4*)({dequant_out_expr} + 0u)  = half4(float4(v0[0], v0[1], v0[2], v1[0]) * sc);")
            a(f"              *(device half4*)({dequant_out_expr} + 4u)  = half4(float4(v1[1], v1[2], v2[0], v2[1]) * sc);")
            a(f"              *(device half4*)({dequant_out_expr} + 8u)  = half4(float4(v2[2], v3[0], v3[1], v3[2]) * sc);")
            a(f"              *(device half4*)({dequant_out_expr} + 12u) = half4(float4(v4[0], v4[1], v4[2], v5[2]) * sc);")
            a("            }")
        else:
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
            i = 0
            while i < 16:
                gg = min(3, 16 - i)
                bit = 15 - (i + gg - 1)
                nb = 12 + (gg - 1)
                wi, off = bit >> 5, bit & 31
                ex = f"extract_bits(w{wi}v, {off}u, {nb}u)" if off + nb <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {nb-(32-off)}u)"
                a(f"            {{ const half4 v = {_rtr_value(3, 3, ex, stage_rtr)};")
                for b in range(t_or_c):
                    terms = " + ".join(f"v[{3 - gg + t}] * ({x_expr_fn(b, (i + t) // 4)})[{(i + t) % 4}]" for t in range(gg))
                    a(f"              hs{b} += {terms};")
                a("            }")
                i += gg
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 4 and fiber128_rtr2 and not stage_rtr and mode == "dot":
        # rtr2 Fiber128-Triple: 5x dec_t22 + 1 scalar = 6 loads/16 weights (exact 128 KiB L1 fit)
        wpr_c = (n * 2) // 32
        a(f"            const uint B = ({n}u - 16u * (c + 1u)) * 2u, w0 = B >> 5;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        a(f"            const uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        a("            const device F128Half8* f2 = (const device F128Half8*)tv_rtr2;")
        def _ex2(bit: int, width: int) -> str:
            wi, off = bit >> 5, bit & 31
            if off + width <= 32:
                return f"extract_bits(w{wi}v, {off}u, {width}u)"
            lo = 32 - off
            return f"insert_bits(extract_bits(w{wi}v, {off}u, {lo}u), w{wi + 1}v, {lo}u, {width - lo}u)"
        a(f"            const half3 t0 = f128_dec_t22(f2, {_ex2(26, 16)});")
        a(f"            const half3 t1 = f128_dec_t22(f2, {_ex2(20, 16)});")
        a(f"            const half3 t2 = f128_dec_t22(f2, {_ex2(14, 16)});")
        a(f"            const half3 t3 = f128_dec_t22(f2, {_ex2(8, 16)});")
        a(f"            const half3 t4 = f128_dec_t22(f2, {_ex2(2, 16)});")
        a("            const half w15 = f2[w0v & 4095u].lo.x;")
        q_exprs = (
            "half4(t0.x, t0.y, t0.z, t1.x)",
            "half4(t1.y, t1.z, t2.x, t2.y)",
            "half4(t2.z, t3.x, t3.y, t3.z)",
            "half4(t4.x, t4.y, t4.z, w15)",
        )
        if not acc_f32:
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q, qe in enumerate(q_exprs):
            a(f"            {{ const half4 v = {qe};")
            for b in range(t_or_c):
                if acc_f32:
                    a(f"              {acc_expr_fn(b)} += dot(float4(v), float4({x_expr_fn(b, q)}));")
                else:
                    a(f"              hs{b} += dot(v, {x_expr_fn(b, q)});")
            a("            }")
        if not acc_f32:
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid in (4, 5):  # rtr2 (k=2, g=2, 14 bits) or rtr3 (k=3, g=2, 15 bits)
        k = 2 if fid == 4 else 3
        nb = 12 + k
        wpr_c = (n * k) // 32
        a(f"            const uint B = ({n}u - 16u * (c + 1u)) * {k}u, w0 = B >> 5;")
        if k == 3:
            a("            const uint o = B & 31u;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        if k == 2:
            a(f"            const uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u;")
        else:
            a(f"            uint w0v = p[0], w1v = (w0 + 1u < {wpr_c}u) ? p[1] : 0u, w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
            a("            if (o != 0u) { w0v = (w0v >> 16u) | (w1v << 16u); w1v = (w1v >> 16u) | (w2v << 16u); w2v >>= 16u; }")
        if mode == "dot" and not acc_f32:
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for i in range(0, 16, 2):
            bit = (15 - (i + 1)) * k
            wi, off = bit >> 5, bit & 31
            ex = f"extract_bits(w{wi}v, {off}u, {nb}u)" if off + nb <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {nb-(32-off)}u)"
            a(f"            {{ const half2 v = {_rtr_value(fid, 2, ex, stage_rtr)};")
            if mode == "dequant":
                a(f"              *(device half2*)({dequant_out_expr} + {i}u) = half2(float2(v) * sc); }}")
            else:
                q = i // 4
                sub = "xy" if (i % 4 == 0) else "zw"
                for b in range(t_or_c):
                    if acc_f32:
                        a(f"              {acc_expr_fn(b)} += dot(float2(v), float2({x_expr_fn(b, q)}.{sub}));")
                    else:
                        a(f"              hs{b} += dot(v, {x_expr_fn(b, q)}.{sub});")
                a("            }")
        if mode == "dot" and not acc_f32:
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 6:  # rtr4 (k=4, g=1, 8 KB scalar table)
        wpr_c = (n * 4) // 32
        a(f"            const uint B = ({n}u - 16u * (c + 1u)) * 4u, w0 = B >> 5;")
        a(f"            const device uint* p = {ptr_expr} + w0;")
        a(f"            const uint w0v = p[0], w1v = p[1], w2v = (w0 + 2u < {wpr_c}u) ? p[2] : 0u;")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q in range(4):
            a("            {")
            for u in range(4):
                i = q * 4 + u
                bit = (15 - i) * 4
                wi, off = bit >> 5, bit & 31
                ex = f"extract_bits(w{wi}v, {off}u, 12u)" if off + 12 <= 32 else f"insert_bits(extract_bits(w{wi}v, {off}u, {32-off}u), w{wi+1}v, {32-off}u, {12-(32-off)}u)"
                a(f"              const half v{u} = scalar_luts[{ex}];")
            a("              const half4 wv = half4(v0, v1, v2, v3);")
            if mode == "dequant":
                a(f"              *(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(wv) * sc); }}")
            else:
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(wv, {x_expr_fn(b, q)});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 9:  # lm5 (16 cols = 10 bytes = 2.5 uint32 words)
        a("            const uint b0 = c * 80u, odd = c & 1u;")
        a(f"            const device uint* p = {ptr_expr} + (b0 >> 5u);")
        a("            const uint w0 = p[0], w1 = p[1], w2 = p[2];")
        a("            const uint lo = odd ? ((w0 >> 16u) | (w1 << 16u)) : w0;")
        a("            const uint mid = odd ? ((w1 >> 16u) | (w2 << 16u)) : w1;")
        a("            const uint hi = odd ? (w2 >> 16u) : (w2 & 0xFFFFu);")
        a("            const uint v0 = lo & 0xFFFFFu;")
        a("            const uint v1 = (lo >> 20u) | ((mid & 0xFFu) << 12u);")
        a("            const uint v2 = (mid >> 8u) & 0xFFFFFu;")
        a("            const uint v3 = (mid >> 28u) | (hi << 4u);")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q in range(4):
            a(f"            {{ const half4 wv = half4(lv[v{q} & 31u], lv[(v{q} >> 5u) & 31u], lv[(v{q} >> 10u) & 31u], lv[(v{q} >> 15u) & 31u]);")
            if mode == "dequant":
                a(f"              *(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(wv) * sc); }}")
            else:
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(wv, {x_expr_fn(b, q)});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 10:  # lm6 (16 cols = 12 bytes = 3 uint32 words)
        a(f"            const device uint* p = {ptr_expr} + c * 3u;")
        a("            const uint u0 = p[0], u1 = p[1], u2 = p[2];")
        a("            const uint v0 = u0 & 0xFFFFFFu;")
        a("            const uint v1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);")
        a("            const uint v2 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);")
        a("            const uint v3 = u2 >> 8u;")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q in range(4):
            a(f"            {{ const half4 wv = half4(lv[v{q} & 63u], lv[(v{q} >> 6u) & 63u], lv[(v{q} >> 12u) & 63u], lv[(v{q} >> 18u) & 63u]);")
            if mode == "dequant":
                a(f"              *(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(wv) * sc); }}")
            else:
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(wv, {x_expr_fn(b, q)});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")

    elif fid == 11:  # lm8 (16 cols = 16 bytes = 4 uint32 words)
        a(f"            const device uint* p = {ptr_expr} + c * 4u;")
        a("            const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            half hs{b} = 0.0h;")
        for q in range(4):
            a(f"            {{ const half4 wv = half4(lv[u{q} & 255u], lv[(u{q} >> 8u) & 255u], lv[(u{q} >> 16u) & 255u], lv[(u{q} >> 24u) & 255u]);")
            if mode == "dequant":
                a(f"              *(device half4*)({dequant_out_expr} + {q * 4}u) = half4(float4(wv) * sc); }}")
            else:
                for b in range(t_or_c):
                    a(f"              hs{b} += dot(wv, {x_expr_fn(b, q)});")
                a("            }")
        if mode == "dot":
            for b in range(t_or_c):
                a(f"            {acc_expr_fn(b)} += (float)hs{b};")
    else:
        raise ValueError(f"Unsupported fid={fid}")


# ----------------------------------------------------------------------------- Fused Multi-Matrix DenseStage

def _build_dense_stage_metal(
    n: int,
    fids: tuple[int, ...],
    t_blk: int,
    rps: int,
    sg: int,
    stage_rtr: bool = False,
    matrix_luts: bool = False,
) -> tuple[str, str, str]:
    assert n % 16 == 0
    iters = (n + 255) // 256
    has_ht1 = not matrix_luts and 0 in fids
    has_ht2 = not matrix_luts and 1 in fids
    has_ht3 = not matrix_luts and 2 in fids
    has_rtr1 = 3 in fids
    has_rtr2 = 4 in fids
    has_rtr3 = 5 in fids

    # Small MLX scale inputs can have either constant or device address space.
    # Emit one clean inline helper per format so `switch (fid)` stays OUTSIDE the `for (it)` loop!
    H = [f"#define SG {sg}u\n#define RPS {rps}u\n#define TBLK {t_blk}u\n"]
    ha = H.append
    for fid in fids:
        ha(
            f"template <typename Scales> inline void dstage_f{fid}("
            "const device half* xin, const device uint* mcodes, Scales mscales, const device half* lv, "
            "const threadgroup half4* tg_ht1, const threadgroup half4* tg_ht2, const threadgroup half2* tg_ht3, "
            f"{_rtr_params(stage_rtr)}const device half* scalar_luts, "
            "device float* y, uint r0, uint m_rows, uint wpr, uint r_out_off, uint total_out, uint hl) {"
        )
        ha("    float acc[RPS][TBLK];")
        ha("    for (uint r = 0; r < RPS; r++) for (uint t = 0; t < TBLK; t++) acc[r][t] = 0.0f;")
        ha(f"    for (uint it = 0; it < {iters}u; it++) {{")
        ha("        const uint c = hl + 16u * it;")
        if n % 256:
            ha(f"        if (c >= {n // 16}u) continue;")
        ha("        const uint col0 = c * 16u;")
        ha("        half4 xr[TBLK][4];")
        ha("        #pragma unroll")
        ha("        for (uint t = 0; t < TBLK; t++) {")
        ha(f"            const device half* xt = xin + (ulong)t * {n}u + col0;")
        for q in range(4):
            ha(f"            xr[t][{q}] = *(const device half4*)(xt + {q * 4}u);")
        ha("        }")
        ha("        #pragma unroll")
        ha("        for (uint r = 0; r < RPS; r++) {")
        ha("            const uint row = min(r0 + r, m_rows - 1u);")
        _emit_decode_ch16(
            ha,
            fid,
            n,
            ptr_expr="mcodes + (ulong)row * wpr",
            wpr_expr="wpr",
            item_lut="lv" if matrix_luts else None,
            stage_rtr=stage_rtr,
            mode="dot",
            t_or_c=t_blk,
            x_expr_fn=lambda b, q: f"xr[{b}][{q}]",
            acc_expr_fn=lambda b: f"acc[r][{b}]",
        )
        ha("        }")
        ha("    }")
        ha("    #pragma unroll")
        ha("    for (uint r = 0; r < RPS; r++) {")
        ha("        const float sc = (float)mscales[min(r0 + r, m_rows - 1u)];")
        ha("        #pragma unroll")
        ha("        for (uint t = 0; t < TBLK; t++) {")
        ha("            float s = acc[r][t];")
        ha("            s += simd_shuffle_xor(s, 8u); s += simd_shuffle_xor(s, 4u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 1u);")
        ha("            if (hl == 0u && r0 + r < m_rows) y[(ulong)t * total_out + r_out_off + r0 + r] = s * sc;")
        ha("        }")
        ha("    }")
        ha("}")

    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a("const uint hw = lane >> 4, hl = lane & 15u;")
    a("const uint tid = simd * 32u + lane;")
    a("const uint total_out = meta[0], n_mats = meta[1], ntg = meta[2];")

    if has_ht1:
        a("threadgroup half4 tg_ht1[512];")
        a(f"for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht1[idx] = half4(lut_ht1[4u*idx], lut_ht1[4u*idx+1u], lut_ht1[4u*idx+2u], lut_ht1[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht1[1];")
    if has_ht2:
        a("threadgroup half4 tg_ht2[512];")
        a(f"for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht2[idx] = half4(lut_ht2[4u*idx], lut_ht2[4u*idx+1u], lut_ht2[4u*idx+2u], lut_ht2[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht2[1];")
    if has_ht3:
        a("threadgroup half2 tg_ht3[1024];")
        a(f"for (uint idx = tid; idx < 1024u; idx += {sg * 32}u) tg_ht3[idx] = half2(lut_ht3[2u*idx], lut_ht3[2u*idx+1u]);")
    else:
        a("threadgroup half2 tg_ht3[1];")
    _emit_rtr_bindings(a, fids, "tid", sg * 32, stage_rtr)
    a("threadgroup uint tg_mat_end[N_MATS];")
    a("if (tid == 0u) {")
    a("    uint acc = 0u;")
    a("    for (uint mi = 0u; mi < n_mats; mi++) {")
    a("        acc += (dims[mi * 8u + 1u] + RPS - 1u) / RPS;")
    a("        tg_mat_end[mi] = acc;")
    a("    }")
    a("}")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a("const uint tot_blocks = tg_mat_end[n_mats - 1u];")
    a("const uint blocks_per_tg = SG * 2u;")
    a("uint mi = 0u, blk_base = 0u;")
    a("for (uint rb = tg; rb * blocks_per_tg < tot_blocks; rb += ntg) {")
    a("    const uint gb = rb * blocks_per_tg + simd * 2u + hw;")
    a("    if (gb >= tot_blocks) continue;")
    a("    while (gb >= tg_mat_end[mi]) { blk_base = tg_mat_end[mi]; mi++; }")
    a("    const auto d = dims + mi * 8u;")
    a("    const uint fid = d[0], m_rows = d[1], wpr = d[2], c_off = d[3], s_off = d[4], l_off = d[5], r_out_off = d[6], in_idx = d[7];")
    a("    const uint r0 = (gb - blk_base) * RPS;")
    a(f"    const device half* xin = x + (ulong)in_idx * TBLK * {n}u;")
    a("    switch (fid) {")
    for fid in fids:
        a(f"        case {fid}u: dstage_f{fid}(xin, codes + c_off, scales + s_off, levels + l_off, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y, r0, m_rows, wpr, r_out_off, total_out, hl); break;")
    a("    }")
    a("}")
    tag = "_".join(str(f) for f in fids)
    name = f"ink_dstage_n{n}_f{tag}_t{t_blk}_r{rps}_s{sg}_rtr{int(stage_rtr)}_ml{int(matrix_luts)}"
    return name, "\n".join(H), "\n".join(L)


@lru_cache(maxsize=128)
def _make_dense_stage_kernel(n: int, fids: tuple[int, ...], t_blk: int, rps: int, sg: int, stage_rtr: bool = False, matrix_luts: bool = False):
    name, header, source = _build_dense_stage_metal(n, fids, t_blk, rps, sg, stage_rtr=stage_rtr, matrix_luts=matrix_luts)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "codes", "scales", "levels", "dims", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "meta"],
        output_names=["y"],
        header=header,
        source=source,
    )


def emit_dense_stage_metal_source(
    n: int,
    fids: tuple[int, ...],
    t_blk: int,
    rps: int,
    sg: int,
    *,
    stage_rtr: bool = False,
    matrix_luts: bool = False,
    n_mats_cap: int = 32,
) -> tuple[str, str]:
    """Emit standalone Metal 4 source for a `DenseStage` small-T kernel (exact parity with `_make_dense_stage_kernel`)."""
    name, header, body = _build_dense_stage_metal(n, fids, t_blk, rps, sg, stage_rtr=stage_rtr, matrix_luts=matrix_luts)
    src = f"""#include <metal_stdlib>
using namespace metal;
#define N_MATS {max(1, int(n_mats_cap))}u
{header}
kernel void {name}(
    const device half* x [[buffer(0)]],
    const device uint* codes [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* levels [[buffer(3)]],
    const device uint* dims [[buffer(4)]],
    const device half* lut_ht1 [[buffer(5)]],
    const device half* lut_ht2 [[buffer(6)]],
    const device half* lut_ht3 [[buffer(7)]],
    const device half* lut_rtr1 [[buffer(8)]],
    const device half* lut_rtr2 [[buffer(9)]],
    const device half* lut_rtr3 [[buffer(10)]],
    const device half* scalar_luts [[buffer(11)]],
    constant uint* meta [[buffer(12)]],
    device float* y [[buffer(13)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{body}
}}
"""
    return name, src


@lru_cache(maxsize=64)
def _make_dense_dequant_kernel(n: int, fids: tuple[int, ...], sg: int = 8, stage_rtr: bool = False, matrix_luts: bool = False):
    """Fast GPU dequantize of a DenseStage (or any subset of matrices) into float16[total_out, n] for T > 8 prefill GEMM!"""
    assert n % 16 == 0
    iters = (n + 255) // 256
    has_ht1 = not matrix_luts and 0 in fids
    has_ht2 = not matrix_luts and 1 in fids
    has_ht3 = not matrix_luts and 2 in fids

    H = [f"#define SG {sg}u\n"]
    ha = H.append
    for fid in fids:
        ha(
            f"template <typename Scales> inline void ddeq_f{fid}("
            "const device uint* mcodes, Scales mscales, const device half* lv, "
            "const threadgroup half4* tg_ht1, const threadgroup half4* tg_ht2, const threadgroup half2* tg_ht3, "
            f"{_rtr_params(stage_rtr)}const device half* scalar_luts, "
            "device half* W, uint row, uint wpr, uint out_row, uint hl) {"
        )
        ha("    const float sc = (float)mscales[row];")
        ha(f"    device half* wrow = W + (ulong)out_row * {n}u;")
        ha(f"    for (uint it = 0; it < {iters}u; it++) {{")
        ha("        const uint c = hl + 16u * it;")
        if n % 256:
            ha(f"        if (c >= {n // 16}u) continue;")
        _emit_decode_ch16(
            ha,
            fid,
            n,
            ptr_expr="mcodes + (ulong)row * wpr",
            wpr_expr="wpr",
            item_lut="lv" if matrix_luts else None,
            stage_rtr=stage_rtr,
            mode="dequant",
            t_or_c=0,
            x_expr_fn=None,
            acc_expr_fn=None,
            dequant_out_expr="wrow + c * 16u",
        )
        ha("    }")
        ha("}")

    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x;")
    a("const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a("const uint hw = lane >> 4, hl = lane & 15u;")
    a("const uint tid = simd * 32u + lane;")
    a("const uint total_out = meta[0], n_mats = meta[1], ntg = meta[2];")
    if has_ht1:
        a("threadgroup half4 tg_ht1[512];")
        a(f"for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht1[idx] = half4(lut_ht1[4u*idx], lut_ht1[4u*idx+1u], lut_ht1[4u*idx+2u], lut_ht1[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht1[1];")
    if has_ht2:
        a("threadgroup half4 tg_ht2[512];")
        a(f"for (uint idx = tid; idx < 512u; idx += {sg * 32}u) tg_ht2[idx] = half4(lut_ht2[4u*idx], lut_ht2[4u*idx+1u], lut_ht2[4u*idx+2u], lut_ht2[4u*idx+3u]);")
    else:
        a("threadgroup half4 tg_ht2[1];")
    if has_ht3:
        a("threadgroup half2 tg_ht3[1024];")
        a(f"for (uint idx = tid; idx < 1024u; idx += {sg * 32}u) tg_ht3[idx] = half2(lut_ht3[2u*idx], lut_ht3[2u*idx+1u]);")
    else:
        a("threadgroup half2 tg_ht3[1];")
    _emit_rtr_bindings(a, fids, "tid", sg * 32, stage_rtr)
    if has_ht1 or has_ht2 or has_ht3 or stage_rtr:
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")

    a("uint mat_row_end[N_MATS];")
    a("uint acc_r = 0u;")
    a("for (uint mi = 0; mi < n_mats; mi++) { acc_r += dims[mi * 8u + 1u]; mat_row_end[mi] = acc_r; }")
    a("const uint rows_per_tg = SG * 2u;")
    a("for (uint rb = tg; rb * rows_per_tg < total_out; rb += ntg) {")
    a("    const uint grow = rb * rows_per_tg + simd * 2u + hw;")
    a("    if (grow >= total_out) continue;")
    a("    uint mi = 0u, base_r = 0u;")
    a("    while (grow >= mat_row_end[mi]) { base_r = mat_row_end[mi]; mi++; }")
    a("    const auto d = dims + mi * 8u;")
    a("    const uint fid = d[0], wpr = d[2], c_off = d[3], s_off = d[4], l_off = d[5], r_out_off = d[6];")
    a("    const uint row = grow - base_r;")
    a("    switch (fid) {")
    for fid in fids:
        a(f"        case {fid}u: ddeq_f{fid}(codes + c_off, scales + s_off, levels + l_off, tg_ht1, tg_ht2, tg_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, W, row, wpr, r_out_off + row, hl); break;")
    a("    }")
    a("}")
    tag = "_".join(str(f) for f in fids)
    return mx.fast.metal_kernel(
        name=f"ink_ddeq_n{n}_f{tag}_s{sg}_rtr{int(stage_rtr)}_ml{int(matrix_luts)}",
        input_names=["codes", "scales", "levels", "dims", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "meta"],
        output_names=["W"],
        header="\n".join(H),
        source="\n".join(L),
    )


def _emit_scalar_mma(a, fid: int, n: int, lut: str, mac):
    window = _TrellisWindow(_RTR_FORMAT[fid], n, 8)
    window.emit_base(a, "s * 4u + q")
    states = window.emit_states(a, "p[i]")
    for j in range(4):
        a(f"ELEMS_H2(Am.thread_elements()) = half2({lut}[{states[2*j]}], {lut}[{states[2*j+1]}]);")
        a(mac(j))


@lru_cache(maxsize=64)
def _make_sg8_dense_stage_kernel(n: int, fids: tuple[int, ...], rb: int = 2, sg: int = 32, stage_rtr: bool = False, nt: int = 1, matrix_luts: bool = False):
    """DenseStage SIMD-group matrix multiply for `T <= 8 * nt` (`nt` tiles of 8 tokens, reading packed weights ONCE)."""
    assert n % 32 == 0 and 1 <= nt <= 4
    steps = n // 32
    H = [
        "#include <metal_simdgroup_matrix>\n",
        f"#define SG {sg}u\n#define RB {rb}u\n#define NT {nt}u\n",
        "#define ELEMS_H2 reinterpret_cast<thread half2&>\n",
        "#define ELEMS_F2 reinterpret_cast<thread float2&>\n",
    ]
    ha = H.append
    for fid in fids:
        scalar = matrix_luts and fid in _RTR_FORMAT
        ha(
            f"template <typename Scales> inline void sg8_f{fid}("
            "const device half* xin, const device uint* mcodes, Scales mscales, const device half* lv, "
            "const device half4* t_ht1, const device half4* t_ht2, const device half2* t_ht3, "
            f"{_rtr_params(stage_rtr, rtr1_vec=2)}const device half* scalar_luts, "
            "device float* y, uint rbase, uint m_rows, uint wpr, uint r_out_off, uint total_out, uint t_out, uint lane) {"
        )
        ha("    const uint qid = lane / 4u, fm = (qid & 4u) + ((lane / 2u) % 4u), fn = (qid & 2u) * 2u + (lane % 2u) * 2u;")
        ha("    const uint q = fn / 2u, xcol = 8u * (fm / 2u) + (fm % 2u), r0 = rbase + fm;")
        ha("    const device uint* p[RB];")
        ha("    for (uint i = 0; i < RB; i++) p[i] = mcodes + (ulong)min(r0 + 8u * i, m_rows - 1u) * wpr;")
        ha("    simdgroup_float8x8 Acc[RB][NT];")
        ha("    for (uint i = 0; i < RB; i++) for (uint ti = 0; ti < NT; ti++) Acc[i][ti] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
        if not scalar and fid in (0, 1, 2, 3, 4, 5, 6):
            k = {0: 1, 1: 2, 2: 3, 3: 1, 4: 2, 5: 3, 6: 4}[fid]
            wpr_c = (n * k) // 32
            ha(f"    const uint first = ({n}u - 8u - 8u * q) * {k}u, w_first = first >> 5, off = first & 31u;")
            if fid == 3:
                ha("    uint w_prev[RB];")
                ha(f"    for (uint i = 0; i < RB; i++) w_prev[i] = (w_first + 1u < {wpr_c}u) ? p[i][w_first + 1u] : 0u;")
        elif fid == 9:
            ha("    const uint first = 8u * q * 5u, w_first = first >> 5, off = first & 31u;")
        elif fid == 10:
            ha("    const uint first = 8u * q * 6u, w_first = first >> 5, off = first & 31u;")
        elif fid == 11:
            ha("    const uint w_first = 2u * q;")
        ha(f"    for (uint s = 0; s < {steps}u; s++) {{")
        ha("        simdgroup_half8x8 Xm[NT][4];")
        ha("        #pragma unroll")
        ha("        for (uint ti = 0; ti < NT; ti++) {")
        ha(f"            const device half* xp = xin + (ulong)(ti * {n}u + 32u * s + xcol) * 8u + fn;")
        ha("            #pragma unroll")
        ha("            for (uint j = 0; j < 4u; j++) ELEMS_H2(Xm[ti][j].thread_elements()) = half2(*(const device packed_half2*)(xp + j * 16u));")
        ha("        }")
        if not scalar and fid in (0, 1, 2, 3, 4, 5, 6):
            ha(f"        const uint wi = w_first - s * {k}u;")
        elif fid == 9:
            ha("        const uint wi = w_first + s * 5u;")
        elif fid == 10:
            ha("        const uint wi = w_first + s * 6u;")
        elif fid == 11:
            ha("        const uint wi = w_first + s * 8u;")
        ha("        #pragma unroll")
        ha("        for (uint i = 0; i < RB; i++) {")
        ha("            simdgroup_half8x8 Am;")
        if not scalar:
            ha("            const device uint* pw = p[i] + wi;")
        mac = lambda j_idx: (
            f"simdgroup_multiply_accumulate(Acc[i][0], Am, Xm[0][{j_idx}], Acc[i][0]);"
            if nt == 1
            else " ".join(f"simdgroup_multiply_accumulate(Acc[i][{ti}], Am, Xm[{ti}][{j_idx}], Acc[i][{ti}]);" for ti in range(nt))
        )
        if scalar:
            _emit_scalar_mma(ha, fid, n, "lv", mac)
        elif fid in (0, 1):
            tgn = "((const device half4*)lv)" if matrix_luts else ("t_ht1" if fid == 0 else "t_ht2")
            if fid == 1:
                ha(f"            const uint w0 = pw[0]; const uint lo = (off == 0u) ? w0 : ((w0 >> 16u) | (((wi + 1u < {wpr_c}u) ? pw[1] : 0u) << 16u));")
            else:
                ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u; const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
            ha(f"            const half4 v0 = {tgn}[((extract_bits(lo, {4*k}u, 12u)) * {HASH_MULT_HEX}) >> 23u];")
            ha(f"            const half4 v1 = {tgn}[((extract_bits(lo, 0u, 12u)) * {HASH_MULT_HEX}) >> 23u];")
            for j, expr in [(0, "v0.xy"), (1, "v0.zw"), (2, "v1.xy"), (3, "v1.zw")]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {expr}; {mac(j)}")
        elif fid == 2:
            tgn = "((const device half2*)lv)" if matrix_luts else "t_ht3"
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u;")
            ha("            const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
            for j, rb_b in [(0, 18), (1, 12), (2, 6), (3, 0)]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {tgn}[(extract_bits(lo, {rb_b}u, 12u) * {HASH_MULT_HEX}) >> 22u]; {mac(j)}")
        elif fid == 3:
            ha("            const uint w0 = pw[0]; const uint lo = (off == 0u) ? w0 : ((w0 >> off) | (w_prev[i] << (32u - off))); w_prev[i] = w0;")
            for j, sh in [(0, 6), (1, 4), (2, 2), (3, 0)]:
                ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(3, 2, f'extract_bits(lo, {sh}u, 13u)', stage_rtr)}; {mac(j)}")
        elif fid in (4, 5):
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u;")
            if k == 2:
                ha("            const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
                for j, rb_b in [(0, 12), (1, 8), (2, 4), (3, 0)]:
                    ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(fid, 2, f'extract_bits(lo, {rb_b}u, 14u)', stage_rtr)}; {mac(j)}")
            else:
                ha(f"            const uint w2 = (wi + 2u < {wpr_c}u) ? pw[2] : 0u;")
                ha("            const uint lo = (w0 >> off) | (off == 0u ? 0u : (w1 << (32u - off)));")
                ha("            const uint hi = (w1 >> off) | (off == 0u ? 0u : (w2 << (32u - off)));")
                for j, rb_b in [(0, 18), (1, 12), (2, 6), (3, 0)]:
                    ex = f"extract_bits(lo, {rb_b}u, 15u)" if rb_b + 15 <= 32 else f"insert_bits(extract_bits(lo, {rb_b}u, {32-rb_b}u), hi, {32-rb_b}u, {15-(32-rb_b)}u)"
                    ha(f"            ELEMS_H2(Am.thread_elements()) = {_rtr_value(fid, 2, ex, stage_rtr)}; {mac(j)}")
        elif fid == 6:
            ha(f"            const uint w0 = pw[0], w1 = (wi + 1u < {wpr_c}u) ? pw[1] : 0u;")
            for j, (b0, b1) in [(0, (28, 24)), (1, (20, 16)), (2, (12, 8)), (3, (4, 0))]:
                ex0 = f"extract_bits(w0, {b0}u, 12u)" if b0 + 12 <= 32 else f"insert_bits(extract_bits(w0, {b0}u, {32-b0}u), w1, {32-b0}u, {12-(32-b0)}u)"
                ex1 = f"extract_bits(w0, {b1}u, 12u)" if b1 + 12 <= 32 else f"insert_bits(extract_bits(w0, {b1}u, {32-b1}u), w1, {32-b1}u, {12-(32-b1)}u)"
                ha(f"            ELEMS_H2(Am.thread_elements()) = half2(scalar_luts[{ex0}], scalar_luts[{ex1}]); {mac(j)}")
        elif fid == 9:
            ha("            const uint w0 = pw[0], w1 = pw[1];")
            ha("            const uint lo = (off == 0u) ? w0 : ((w0 >> off) | (w1 << (32u - off)));")
            ha("            const uint hi = (off == 0u) ? w1 : (w1 >> off);")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[lo & 31u], lv[(lo >> 5u) & 31u]); {mac(0)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(lo >> 10u) & 31u], lv[(lo >> 15u) & 31u]); {mac(1)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(lo >> 20u) & 31u], lv[(lo >> 25u) & 31u]); {mac(2)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[((lo >> 30u) | (hi << 2u)) & 31u], lv[(hi >> 3u) & 31u]); {mac(3)}")
        elif fid == 10:
            ha("            const uint w0 = pw[0], w1 = pw[1];")
            ha("            const uint lo = (off == 0u) ? w0 : ((w0 >> 16u) | (w1 << 16u)), hi = (off == 0u) ? w1 : (w1 >> 16u);")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[lo & 63u], lv[(lo >> 6u) & 63u]); {mac(0)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(lo >> 12u) & 63u], lv[(lo >> 18u) & 63u]); {mac(1)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(lo >> 24u) & 63u], lv[((lo >> 30u) | (hi << 2u)) & 63u]); {mac(2)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(hi >> 4u) & 63u], lv[(hi >> 10u) & 63u]); {mac(3)}")
        elif fid == 11:
            ha("            const uint w0 = pw[0], w1 = pw[1];")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[w0 & 255u], lv[(w0 >> 8u) & 255u]); {mac(0)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(w0 >> 16u) & 255u], lv[(w0 >> 24u) & 255u]); {mac(1)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[w1 & 255u], lv[(w1 >> 8u) & 255u]); {mac(2)}")
            ha(f"            ELEMS_H2(Am.thread_elements()) = half2(lv[(w1 >> 16u) & 255u], lv[(w1 >> 24u) & 255u]); {mac(3)}")
        ha("        }")
        ha("    }")
        ha("    for (uint i = 0; i < RB; i++) {")
        ha("        const uint row = r0 + 8u * i;")
        ha("        if (row >= m_rows) continue;")
        ha("        const float sc = (float)mscales[row];")
        ha("        #pragma unroll")
        ha("        for (uint ti = 0; ti < NT; ti++) {")
        ha("            const float2 d = ELEMS_F2(Acc[i][ti].thread_elements()) * sc;")
        ha("            const uint t0 = ti * 8u + fn;")
        ha("            if (t0 < t_out) y[(ulong)t0 * total_out + r_out_off + row] = d.x;")
        ha("            if (t0 + 1u < t_out) y[(ulong)(t0 + 1u) * total_out + r_out_off + row] = d.y;")
        ha("        }")
        ha("    }")
        ha("}")

    L = []
    a = L.append
    a("const uint tg = threadgroup_position_in_grid.x, simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;")
    a("const uint total_out = meta[0], n_mats = meta[1], ntg = meta[2], t_out = meta[3];")
    a("const device half4* t_ht1 = (const device half4*)lut_ht1;")
    a("const device half4* t_ht2 = (const device half4*)lut_ht2;")
    a("const device half2* t_ht3 = (const device half2*)lut_ht3;")
    _emit_rtr_bindings(a, fids, "simd * 32u + lane", sg * 32, stage_rtr, rtr1_vec=2)
    a("threadgroup uint tg_mat_end[N_MATS];")
    a("if (simd == 0u && lane == 0u) {")
    a("    uint acc = 0u;")
    a("    for (uint mi = 0u; mi < n_mats; mi++) { acc += (dims[mi*8u+1u] + (8u*RB) - 1u) / (8u*RB); tg_mat_end[mi] = acc; }")
    a("}")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a("const uint tot_blocks = tg_mat_end[n_mats - 1u];")
    a("uint mi = 0u, blk_base = 0u;")
    a("for (uint rb = tg; rb * SG < tot_blocks; rb += ntg) {")
    a("    const uint gb = rb * SG + simd;")
    a("    if (gb >= tot_blocks) continue;")
    a("    while (gb >= tg_mat_end[mi]) { blk_base = tg_mat_end[mi]; mi++; }")
    a("    const auto d = dims + mi * 8u;")
    a("    const uint fid = d[0], m_rows = d[1], wpr = d[2], c_off = d[3], s_off = d[4], l_off = d[5], r_out_off = d[6], in_idx = d[7];")
    a("    const uint rbase = (gb - blk_base) * (8u * RB);")
    a("    const uint batch = threadgroup_position_in_grid.y;")
    a(f"    const uint token_base = batch * {nt * 8}u, batches = (t_out + {nt * 8 - 1}u) / {nt * 8}u;")
    a(f"    const device half* xin = x + ((ulong)in_idx * batches + batch) * {nt * n * 8}u;")
    a("    device float* y_tile = y + (ulong)token_base * total_out;")
    a("    switch (fid) {")
    for fid in fids:
        a(f"        case {fid}u: sg8_f{fid}(xin, codes+c_off, scales+s_off, levels+l_off, t_ht1, t_ht2, t_ht3, tv_rtr1, tv_rtr2, tv_rtr3, scalar_luts, y_tile, rbase, m_rows, wpr, r_out_off, total_out, t_out - token_base, lane); break;")
    a("    }")
    a("}")
    tag = "_".join(str(f) for f in fids)
    nt_sfx = "" if nt == 1 else f"_nt{nt}"
    return mx.fast.metal_kernel(
        name=f"ink_sg8_dstage_v2_n{n}_f{tag}_rb{rb}_sg{sg}_rtr{int(stage_rtr)}{nt_sfx}_ml{int(matrix_luts)}",
        input_names=["x", "codes", "scales", "levels", "dims", "lut_ht1", "lut_ht2", "lut_ht3", "lut_rtr1", "lut_rtr2", "lut_rtr3", "scalar_luts", "meta"],
        output_names=["y"],
        header="\n".join(H),
        source="\n".join(L),
    )


class DenseStage:
    """Packs one or more `PackedLinear` / `LMHead` bucket matrices with identical `n` into ONE GPU kernel launch."""

    def __init__(self, items: Sequence[dict], n: int, fast_luts: dict[str, mx.array]):
        self.n = int(n)
        self.fast_luts = fast_luts
        self._matrix_luts = any(
            FMT_ID[it["fmt"]] in _NEW_RTR or (it.get("lut") is not None and it["fmt"] not in ("lm5", "lm6", "lm8"))
            for it in items
        )
        codes_parts, scales_parts, levels_parts, signs_parts = [], [], [], []
        dims = []
        self.slices: list[tuple[int, int]] = []
        self.out_rots: list[tuple[int, int, mx.array]] = []
        c_off = s_off = l_off = r_off = 0
        fids = set()
        for idx, it in enumerate(items):
            fmt = it["fmt"]
            fid = FMT_ID[fmt]
            fids.add(fid)
            m_rows = int(it["m"])
            raw_codes = it["codes"] if isinstance(it["codes"], mx.array) else mx.array(it["codes"])
            if fmt in ("lm5", "lm6", "lm8"):
                if raw_codes.dtype in (mx.int32, mx.uint32):
                    c_u32 = mx.contiguous(raw_codes.view(mx.uint32)).reshape(m_rows, -1)
                else:
                    raw_u8 = mx.contiguous(raw_codes.astype(mx.uint8)).reshape(m_rows, -1)
                    assert raw_u8.shape[1] % 4 == 0
                    c_u32 = raw_u8.view(mx.uint32)
                table = it.get("lut")
                lv_src = it["levels"] if table is None else table
                lv = (lv_src if isinstance(lv_src, mx.array) else mx.array(lv_src)).astype(mx.float16).reshape(-1)
            else:
                if raw_codes.dtype in (mx.int32, mx.uint32):
                    c_u32 = mx.contiguous(raw_codes.view(mx.uint32)).reshape(m_rows, -1)
                else:
                    c_u32 = mx.contiguous(raw_codes.astype(mx.uint32)).reshape(m_rows, -1)
                if self._matrix_luts:
                    table = it.get("lut")
                    size = 4096 if fid in _RTR_FORMAT else 2048  # scalar or hashed vector LUT
                    lv_src = fast_luts[fmt] if table is None else table
                    lv = (lv_src if isinstance(lv_src, mx.array) else mx.array(lv_src)).astype(mx.float16).reshape(size)
                    if c_u32.shape[1] != _trellis_wpr(self.n, fid):
                        raise ValueError(f"{fmt} codes have the wrong row width for n={self.n}")
                else:
                    lv = None
            wpr = int(c_u32.shape[1])
            dims.append([fid, m_rows, wpr, c_off, s_off, l_off, r_off, idx])
            self.slices.append((r_off, r_off + m_rows))
            if it.get("out_rot") and it.get("signs_out") is not None:
                self.out_rots.append((r_off, r_off + m_rows, it["signs_out"]))
            codes_parts.append(c_u32.reshape(-1))
            sc_src = it["scales"] if isinstance(it["scales"], mx.array) else mx.array(it["scales"])
            scales_parts.append(sc_src.astype(mx.float16).reshape(-1))
            lv_len = int(lv.size) if lv is not None else 0
            if lv is not None and lv_len:
                levels_parts.append(lv)
            if "signs_in" in it and it["signs_in"] is not None:
                si_src = it["signs_in"] if isinstance(it["signs_in"], mx.array) else mx.array(it["signs_in"])
                signs_parts.append(si_src.astype(mx.float32).reshape(1, self.n))
            c_off += int(c_u32.size)
            s_off += m_rows
            l_off += lv_len
            r_off += m_rows
        codes_parts.append(mx.zeros((4,), dtype=mx.uint32))
        if not levels_parts:
            levels_parts.append(mx.zeros((512,), dtype=mx.float16))
        self.codes = mx.concatenate(codes_parts)
        self.scales = scales_parts[0] if len(scales_parts) == 1 else mx.concatenate(scales_parts)
        self.levels = levels_parts[0] if len(levels_parts) == 1 else mx.concatenate(levels_parts)
        self.dims = mx.array(np.array(dims, dtype=np.uint32).reshape(-1))
        self.signs_in = mx.concatenate(signs_parts, axis=0) if signs_parts else None
        self.total_out = r_off
        self.n_mats = len(items)
        self._slices_tuple = tuple(self.slices)
        self.fids = tuple(sorted(fids))
        ht_bytes = 4096 * sum(fid in self.fids for fid in (0, 1, 2))
        self._stage_rtr = not self._matrix_luts and _can_stage_rtr(self.fids, ht_bytes)
        self._stage_rtr_sg8 = not self._matrix_luts and _can_stage_rtr(self.fids, 0)
        self._lut_args = _lut_inputs(fast_luts, staged=self._stage_rtr)
        self._lut_args_sg8 = _lut_inputs(fast_luts, staged=self._stage_rtr_sg8, sg8=True)
        mx.eval(self.codes, self.scales, self.levels, self.dims)
        if self.signs_in is not None:
            mx.eval(self.signs_in)

    def dequant_f16(self, ntg: int | None = None) -> mx.array:
        if ntg is None:
            ntg = 10 if _is_m4() else 160
        sg = 8
        kern = _make_dense_dequant_kernel(self.n, self.fids, sg=sg, stage_rtr=self._stage_rtr, matrix_luts=self._matrix_luts)
        mt = _u32(self.total_out, self.n_mats, ntg)
        return kern(
            template=[("N_MATS", self.n_mats)],
            inputs=[self.codes, self.scales, self.levels, self.dims, *self._lut_args, mt],
            grid=(ntg * sg * 32, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(self.total_out, self.n)],
            output_dtypes=[mx.float16],
        )[0]

    def _pack_x_for_sg8(self, x_rot_f16: mx.array, T: int, nt: int) -> mx.array:
        x3 = x_rot_f16.reshape(self.n_mats, T, self.n)
        tiles = (T + nt * 8 - 1) // (nt * 8) * nt
        pad = tiles * 8 - T
        if pad > 0:
            x3 = mx.pad(x3, [(0, 0), (0, pad), (0, 0)])
        return x3.reshape(self.n_mats, tiles, 8, self.n).transpose(0, 1, 3, 2)

    def matmul_rotated_sg8_f16(
        self,
        x_rot_tr_f16: mx.array,
        T: int = 8,
        rb: int | None = None,
        sg: int | None = None,
        ntg: int | None = None,
        nt: int = 1,
    ) -> mx.array:
        """Multiply packed weights by batches of `nt` eight-token tiles with simdgroup_half8x8."""
        m4 = _is_m4()
        sg_limit = 32 if _has_mpp() else 8
        rb = (2 if nt <= 2 else 1) if rb is None else rb
        sg = min(sg_limit, (8 if m4 else sg_limit) if sg is None else sg)
        if ntg is None:
            ntg = (20 if self.total_out > 10000 else 30) if m4 else 80
        kern = _make_sg8_dense_stage_kernel(self.n, self.fids, rb=rb, sg=sg, stage_rtr=self._stage_rtr_sg8, nt=nt, matrix_luts=self._matrix_luts)
        mt = _u32(self.total_out, self.n_mats, ntg, T)
        return kern(
            template=[("N_MATS", self.n_mats)],
            inputs=[x_rot_tr_f16.reshape(-1), self.codes, self.scales, self.levels, self.dims, *self._lut_args_sg8, mt],
            grid=(ntg * sg * 32, (T + nt * 8 - 1) // (nt * 8), 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(T, self.total_out)],
            output_dtypes=[mx.float32],
        )[0]

    def matmul_rotated_f16(self, x_rot_f16: mx.array, T: int, W_cached: mx.array | None = None) -> mx.array:
        """Execute `x_rot_f16` (shape `[n_mats, T, n]` or `[T, n]` for n_mats==1) -> `float32[T, total_out]`."""
        if (
            not self._matrix_luts
            and _has_mpp()
            and W_cached is None
            and (self.n % 16) == 0
            and ((T == 1 and self.total_out < 32768) or T >= 9)
        ):
            return dense_stage_matmul_evolved(
                x_rot_f16,
                self.codes,
                self.scales,
                self.levels,
                self.dims,
                self._slices_tuple,
                self.fids,
                self.n,
                self.total_out,
                T,
                self.fast_luts,
            )
        if T <= 8:
            return self._matmul_small(x_rot_f16, T, self.n_mats, self.total_out)
        if W_cached is None and (self._matrix_luts or T <= 32):
            nt = min(4, (T + 7) // 8)
            return self.matmul_rotated_sg8_f16(self._pack_x_for_sg8(x_rot_f16, T, nt), T=T, nt=nt)
        # T > 32 prefill (or cached loop weights): GPU dequant to FP16 + Hardware GEMM
        W = W_cached if W_cached is not None else self.dequant_f16()
        if self.n_mats == 1:
            return (x_rot_f16.reshape(T, self.n) @ W.T).astype(mx.float32)
        x3 = x_rot_f16.reshape(self.n_mats, T, self.n)
        parts = [x3[idx] @ W[lo:hi].T for idx, (lo, hi) in enumerate(self.slices)]
        return mx.concatenate(parts, axis=-1).astype(mx.float32)

    def matmul_rotated_f16_prefix(
        self,
        x_rot_f16: mx.array,
        n_mats_sub: int,
        total_out_sub: int,
        tokens: int = 1,
    ) -> mx.array:
        """Small-T (`T=1..8`) prefix matmul over the first `n_mats_sub` matrices (`total_out_sub` rows), zero extra weight RAM."""
        return self._matmul_small(x_rot_f16, tokens, n_mats_sub, total_out_sub)

    def _matmul_small(self, x: mx.array, tokens: int, n_mats: int, rows: int) -> mx.array:
        if rows >= 131072 and _has_mpp():
            # T>=7 spills registers at rps=2; rps=1 x 640 TGs cuts T=7/T=8 lm_head latency ~20%.
            rps, sg, ntg = (1, 32, 640) if tokens >= 7 else (2, 32, 320)
        elif rows >= 65536 and _has_mpp():
            # 16 simdgroups x 640 TGs minimizes 65K draft_logits latency on M5/M6.
            rps, sg, ntg = 2, 16, 640
        elif rows >= 16384 and _has_mpp():
            # Spread smaller draft vocabulary buckets (16K-32K rows) across 640 TGs.
            rps, sg, ntg = 2, 8, 640
        elif tokens > 1:
            rps, sg, ntg = (2, 4, 40) if _is_m4() and rows <= 3072 else (1, 8, 160)
        elif _is_m4():
            rps, sg, ntg = (2, 4, 60) if rows > 10000 else ((2, 4, 160) if rows <= 3072 else (1, 4, 160))
        else:
            rps, sg, ntg = (2, 4, 160) if rows <= 3072 else (2, 8, 160)
        kern = _make_dense_stage_kernel(
            self.n, self.fids, tokens, rps=rps, sg=sg, stage_rtr=self._stage_rtr, matrix_luts=self._matrix_luts,
        )
        return kern(
            template=[("N_MATS", n_mats)],
            inputs=[x.reshape(-1), self.codes, self.scales, self.levels, self.dims, *self._lut_args, _u32(rows, n_mats, ntg)],
            grid=(ntg * sg * 32, 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(tokens, rows)],
            output_dtypes=[mx.float32],
        )[0]

    def matmul_rotated_f16_parts(
        self,
        x_rot_f16: mx.array,
        T: int,
        W_cached: mx.array | None = None,
        out_dtype=mx.float32,
    ) -> tuple[mx.array, ...]:
        """Return separate per-matrix outputs without `mx.concatenate` + re-slicing copies (supports `W_cached` reuse)."""
        if T <= 8 or (W_cached is None and (self._matrix_luts or T <= 32 or (_has_mpp() and self.n_mats > 1))):
            full = self.matmul_rotated_f16(x_rot_f16, T)
            if out_dtype != mx.float32:
                full = full.astype(out_dtype)
            return tuple(full[:, lo:hi] for lo, hi in self.slices)
        W = W_cached if W_cached is not None else self.dequant_f16()
        if self.n_mats == 1:
            y = x_rot_f16.reshape(T, self.n) @ W.T
            return (y if out_dtype == mx.float16 else y.astype(out_dtype),)
        x3 = x_rot_f16.reshape(self.n_mats, T, self.n)
        if out_dtype == mx.float16:
            return tuple(x3[idx] @ W[lo:hi].T for idx, (lo, hi) in enumerate(self.slices))
        return tuple((x3[idx] @ W[lo:hi].T).astype(out_dtype) for idx, (lo, hi) in enumerate(self.slices))


__all__ = [
    "DenseStage",
    "FMT_ID",
    "_CANONICAL_PERIODIC_FIDS",
    "_NEW_RTR",
    "_RTR_ARGS",
    "_RTR_FORMAT",
    "_can_stage_rtr",
    "_emit_decode_ch16",
    "_emit_rtr_bindings",
    "_emit_rtr_tables",
    "_emit_scalar_mma",
    "_has_mpp",
    "_is_m4",
    "_lut_inputs",
    "_make_dense_dequant_kernel",
    "_make_dense_stage_kernel",
    "_make_sg8_dense_stage_kernel",
    "_rtr_params",
    "_rtr_value",
    "_trellis_wpr",
    "_u32",
    "build_fast_luts",
    "build_rtr_multitable",
    "dense_stage_matmul_evolved",
    "emit_dense_stage_metal_source",
]
