"""Layer-streaming zero-calibration repacker (`repack_glimmer`) into clean-mmap `glimmer-lamq-1`.

Supports all real Muse Glimmer 1.5 checkpoints in `< 4 GiB` RAM:
- MIT Sushi `STQ PAIR1` (`netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-{3bit,3.5bit,4bit}` and
  custom mixed-rate `2.5b/3.0b/3.5b/4.0b` + `BF12-Exact` KV packs): exact `.trellis/.suh/.svh`
  handling without false fusion when `suh` vectors differ.
- Mixed affine (`precisit/Mixed-4.67bpw` `bits=3/4/6`, `G64/G128`) and F16-scale checkpoints
  (`smartypantsnet/INT4-MLX-4bit`): preserves `F16` scales, biases, and layernorms verbatim.
- BF16 `embed_tokens` and `lm_head` splicing from separate Meta BF16 safetensors shards
  (`bf16_embed_src`, `bf16_head_src`) via bounded row reads.
- Native DFlash-2 drafter repacking: Meta `INT4-assistant` (`fractional_q4` lossless -> `Q4_G64`
  with F16 scales/biases, zero BF16 blowup), 4-bit MLX drafters, and 3-bit `STQ PAIR1` drafters.
- Frequency/BPE-ordered 65K `shortlist.safetensors` explicitly guaranteeing Muse Glimmer EOS
  (`200001`, `200008`), BOS (`200000`), PAD (`200018`), MASK (`201818`), and all special tokens `>= 200000`.
- Clean-mmap-aligned `.safetensors` shards (`data_base` 16 KiB page-aligned, weight tensors
  64-byte aligned, contiguous standard `safetensors`) compatible with `loader.map_readonly_weights`
  and `LamqMetalContext::wrap(..., is_file_backed=true)` (`res_file_obj`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from contextlib import ExitStack
from dataclasses import dataclass
from math import gcd, prod
from pathlib import Path
from typing import Any, Iterator, Sequence
from uuid import uuid4

import mlx.core as mx
import numpy as np

from ..common.dflash2 import build_shortlist
from ..common.hot_embed import write_hot_embed
from ..common.safetensors_stream import (
    ST_DTYPE_MAP,
    ST_STR_TO_MX,
    atomic_write_json,
    open_safetensors_header,
    read_safetensors_tensor,
)
from ..common.weight_codecs import encode_bf12_exact, try_encode_zp16
from .bundle import (
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_HEADER_ALIGN,
    GLIMMER_MANIFEST_FILE,
    GLIMMER_MMAP_LAYOUT_FORMAT,
    GLIMMER_TENSOR_ALIGN,
    detect_dflash2_format,
)
from .config import (
    GLIMMER_BOS_TOKEN_ID,
    GLIMMER_EOM_TOKEN_ID,
    GLIMMER_EOS_TOKEN_IDS,
    GLIMMER_MASK_TOKEN_ID,
    GLIMMER_PAD_TOKEN_ID,
    GLIMMER_SPECIAL_TOKEN_START,
    GlimmerConfig,
    is_glimmer_vision_key,
    normalize_glimmer_module_path,
)
from .model import encode_cert_affine_bitplanes
from .stq_reference import derive_stq_dims, fuse_stq_group

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)

_STQ_TRELLIS_SUFFIXES = (".trellis", ".stq_codes", ".trellis_codes", ".pair1_codes")
_STREAM_CHUNK_ROWS = 2048
_WRITE_BUF_BYTES = 4 * 1024 * 1024


def _normalize_key(key: str) -> str:
    return normalize_glimmer_module_path(key)


def _mx_dtype_str(dt: mx.Dtype) -> str:
    info = ST_DTYPE_MAP.get(dt)
    return info[0] if info is not None else str(dt)


@dataclass
class _BF16Rows:
    """Declare a dense tensor in the header before consuming its bounded row stream."""

    shape: tuple[int, ...]
    chunks: Iterator[mx.array]
    dtype = mx.bfloat16


def _atomic_save_aligned_safetensors(
    path: Path,
    tensors: dict[str, mx.array | _BF16Rows],
    *,
    header_align_bytes: int = GLIMMER_HEADER_ALIGN,
) -> int:
    """Atomically write a standard contiguous `.safetensors` file aligned for `map_readonly_weights`.

    - Pads the JSON header with trailing spaces (`0x20`, valid standard `safetensors`) so
      `data_base = 8 + header_len` is aligned to `header_align_bytes` (default `16384`, Apple Silicon page).
    - Orders tensors so all 64-byte-multiple weight slabs precede smaller/odd-sized metadata tensors
      (for example BF12 `row_ptr`/`e_base`), keeping every weight slab at a 64-byte aligned absolute file offset.
    """
    if not tensors:
        raise ValueError("Cannot save empty tensor dictionary to safetensors")

    items = []
    for name, arr in tensors.items():
        st_dt, itemsize = ST_DTYPE_MAP[arr.dtype]
        items.append((name, arr, st_dt, prod(arr.shape) * itemsize))
    items.sort(key=lambda item: (-gcd(item[3], GLIMMER_TENSOR_ALIGN), -item[3], item[0]))

    hdr: dict[str, Any] = {}
    off = 0
    for name, arr, st_dt, nb in items:
        hdr[name] = {
            "dtype": st_dt,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [off, off + nb],
        }
        off += nb

    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    align = max(8, int(header_align_bytes))
    pad = (align - ((8 + len(hb)) % align)) % align
    if pad:
        hb = hb + (b" " * pad)

    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp.safetensors")
    try:
        with open(tmp, "wb", buffering=_WRITE_BUF_BYTES) as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for name, arr, _, nb in items:
                if nb == 0:
                    continue
                chunks = arr.chunks if isinstance(arr, _BF16Rows) else (arr,)
                written = 0
                for chunk in chunks:
                    raw = mx.contiguous(chunk.astype(arr.dtype)).view(mx.uint8)
                    written += f.write(memoryview(np.asarray(raw)))
                    del raw, chunk
                if written != nb:
                    raise ValueError(f"Expected {nb} bytes for {name}, wrote {written}")
        size = tmp.stat().st_size
        os.replace(tmp, path)
        return size
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class _StreamingCheckpointReader:
    """Read individual normalized tensors or row chunks on demand from a `.safetensors` file or directory."""

    def __init__(self, source: Path, *, language_only: bool = True, only_key: str | None = None) -> None:
        self.source = Path(source)
        self.language_only = bool(language_only)
        self._handles: dict[Path, tuple[Any, dict[str, Any], int]] = {}
        self.key_map: dict[str, tuple[Path, str]] = {}
        try:
            self._build_index(only_key)
        except Exception:
            self.close()
            raise

    def _build_index(self, only_key: str | None) -> None:
        if self.source.is_file():
            files = [self.source]
        else:
            idx_path = self.source / "model.safetensors.index.json"
            if idx_path.is_file():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wm = idx.get("weight_map") or {}
                # An incomplete download must not silently produce a partial bundle.
                # A BF16 splice needs only the shard containing the requested tensor.
                names = (
                    name for key, name in wm.items()
                    if not (self.language_only and is_glimmer_vision_key(key))
                    and (only_key is None or _normalize_key(key) in (only_key, only_key.removeprefix("model.")))
                )
                files = [self.source / name for name in dict.fromkeys(names)]
            else:
                files = sorted(self.source.glob("*.safetensors"))
                if not files:
                    files = sorted(self.source.rglob("*.safetensors"))

        for shard in files:
            fh, hdr, dbase = open_safetensors_header(shard)
            self._handles[shard] = (fh, hdr, dbase)
            for raw_key in hdr.keys():
                if raw_key == "__metadata__":
                    continue
                if self.language_only and is_glimmer_vision_key(raw_key):
                    continue
                norm = _normalize_key(raw_key)
                self.key_map[norm] = (shard, raw_key)

    def keys(self) -> list[str]:
        return list(self.key_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self.key_map

    def has_prefix(self, prefix: str) -> bool:
        p = prefix if prefix.endswith(".") else (prefix + ".")
        return any(k.startswith(p) for k in self.key_map)

    def tensor_meta(self, key: str) -> tuple[str, tuple[int, ...]]:
        shard, raw_key = self.key_map[key]
        _, hdr, _ = self._handles[shard]
        info = hdr[raw_key]
        return str(info["dtype"]), tuple(int(d) for d in info["shape"])

    def read_key(self, key: str) -> mx.array:
        shard, raw_key = self.key_map[key]
        fh, hdr, dbase = self._handles[shard]
        return read_safetensors_tensor(fh, hdr, dbase, raw_key)

    def iter_row_chunks(self, key: str, *, chunk_rows: int = _STREAM_CHUNK_ROWS) -> Iterator[mx.array]:
        """Stream `[chunk_rows, ...]` slices of a 2D+ tensor via `os.pread` without materialising the full tensor."""
        shard, raw_key = self.key_map[key]
        fh, hdr, dbase = self._handles[shard]
        info = hdr[raw_key]
        lo, hi = info["data_offsets"]
        dt = ST_STR_TO_MX[info["dtype"]]
        _, itemsize = ST_DTYPE_MAP[dt]
        shape = [int(d) for d in info["shape"]]
        if not shape:
            yield self.read_key(key)
            return
        total_rows = shape[0]
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_bytes = row_elems * itemsize
        if total_rows * row_bytes != (hi - lo):
            raise ValueError(f"Unexpected tensor byte size for {key}: {hi - lo} != {total_rows * row_bytes}")
        fd = fh.fileno()
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, total_rows)
            nbytes = (r1 - r0) * row_bytes
            offset = dbase + lo + r0 * row_bytes
            raw = os.pread(fd, nbytes, offset)
            if len(raw) != nbytes:
                raise EOFError(f"Short pread for {key} rows [{r0}:{r1}]")
            chunk_shape = (r1 - r0, *shape[1:])
            arr = mx.array(np.frombuffer(raw, dtype=np.uint8)).view(dt).reshape(chunk_shape)
            mx.eval(arr)
            yield arr

    def read_prefix(self, prefix: str) -> dict[str, mx.array]:
        p = prefix if prefix.endswith(".") else (prefix + ".")
        out: dict[str, mx.array] = {}
        for k in list(self.key_map.keys()):
            if k.startswith(p):
                out[k] = self.read_key(k)
        if out:
            mx.eval(out)
        return out

    def close(self) -> None:
        for fh, _, _ in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> _StreamingCheckpointReader:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _write_hot_embed_bf16(
    path: Path,
    chunks_or_weight: mx.array | Iterator[mx.array],
    *,
    vocab_size: int,
    hidden_size: int,
    chunk_rows: int = _STREAM_CHUNK_ROWS,
) -> dict[str, Any]:
    """Write a raw contiguous little-endian BF16 `hot_embed.bf16` table via `common.hot_embed.write_hot_embed`."""
    spec = write_hot_embed(
        path,
        chunks_or_weight,
        vocab_size=int(vocab_size),
        dim=int(hidden_size),
        chunk_rows=chunk_rows,
    )
    return {
        "file": spec.path.name,
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.dim,
        "dim": spec.dim,
        "nbytes": spec.nbytes,
        "dtype": spec.dtype,
        "byte_offset": spec.byte_offset,
    }


def _extract_linear_tensors(tensors: dict[str, mx.array], prefix: str) -> dict[str, mx.array]:
    p = prefix + "."
    return {k[len(p) :]: v for k, v in tensors.items() if k.startswith(p)}


def _is_sushi_stq_entry(sub: dict[str, mx.array]) -> bool:
    return "trellis" in sub and "suh" in sub and "svh" in sub


def _is_legacy_stq_entry(sub: dict[str, mx.array]) -> bool:
    return (not _is_sushi_stq_entry(sub)) and any(k in sub for k in ("stq_codes", "trellis_codes", "pair1_codes"))


def _is_fractional_q4_entry(sub: dict[str, mx.array]) -> bool:
    return "weight_packed" in sub and "weight_scale" in sub and "weight_offset" in sub


def _stq_legacy_code_tensor(sub: dict[str, mx.array]) -> mx.array:
    for k in ("stq_codes", "trellis_codes", "pair1_codes"):
        if k in sub:
            return sub[k]
    raise KeyError("Missing legacy STQ code tensor")


def _affine_shape_params(
    weights: tuple[int, ...], scales: tuple[int, ...], in_features: int
) -> tuple[int, int]:
    if (
        len(weights) != 2 or len(scales) != 2 or weights[0] != scales[0]
        or scales[1] <= 0 or in_features <= 0 or in_features % scales[1] or weights[1] * 32 % in_features
    ):
        raise ValueError(f"Invalid affine shapes {weights}, {scales} for K={in_features}")
    return weights[1] * 32 // in_features, in_features // scales[1]


def _infer_affine_params(sub: dict[str, mx.array], in_features: int) -> tuple[int, int] | None:
    if "weight" not in sub or sub["weight"].dtype != mx.uint32:
        return None
    if "scales" not in sub or "biases" not in sub or sub["scales"].shape != sub["biases"].shape:
        raise ValueError("Packed affine weights require matching scales and biases")
    return _affine_shape_params(sub["weight"].shape, sub["scales"].shape, in_features)


def _convert_fractional_q4_to_q4_g64(
    weight_packed: mx.array,
    weight_scale: mx.array,
    weight_offset: mx.array,
    *,
    target_group_size: int = 64,
) -> tuple[mx.array, mx.array, mx.array]:
    """Losslessly convert Meta `fractional_q4` (`U8 [N, K/2]`, `F16 [N, K/G]`) to MLX `Q4_G64` with 0 BF16 blowup.

    Bit order is identical (`low_nibble_even_col` == little-endian `uint32` MLX Q4), so `weight_packed`
    views directly as `uint32` with zero bit shuffling, while `(q + offset) * scale = q * scale + (offset * scale)`.
    """
    if (
        weight_packed.ndim != 2
        or weight_packed.dtype != mx.uint8
        or weight_scale.ndim != 2
        or weight_scale.shape[0] != weight_packed.shape[0]
        or weight_scale.shape != weight_offset.shape
        or target_group_size <= 0
    ):
        raise ValueError("Invalid fractional_q4 packed weights, scales or offsets")
    n_rows = int(weight_packed.shape[0])
    k_half = int(weight_packed.shape[1])
    in_features = k_half * 2
    src_groups = int(weight_scale.shape[1])
    if src_groups <= 0 or (in_features % src_groups) != 0:
        raise ValueError(f"Invalid fractional_q4 scale shape {tuple(weight_scale.shape)} for K={in_features}")
    src_gs = in_features // src_groups
    if (k_half % 4) != 0 or (src_gs % target_group_size) != 0:
        raise ValueError(
            f"fractional_q4 requires K%8==0 and src_gs%target_gs==0, got K={in_features}, src_gs={src_gs}"
        )
    rep = src_gs // int(target_group_size)
    wq = mx.contiguous(weight_packed).view(mx.uint32).reshape(n_rows, in_features // 8)
    scale_dt = weight_scale.dtype
    bias_src = (weight_offset.astype(mx.float32) * weight_scale.astype(mx.float32)).astype(scale_dt)
    sc = mx.repeat(weight_scale, rep, axis=-1) if rep > 1 else weight_scale
    bi = mx.repeat(bias_src, rep, axis=-1) if rep > 1 else bias_src
    return wq, sc, bi


def _cast_stq_scale(arr: mx.array, stq_scale_dtype: str) -> mx.array:
    if stq_scale_dtype == "keep":
        return arr
    if stq_scale_dtype == "float16":
        if arr.dtype == mx.float16:
            return arr
        return arr.astype(mx.float16)
    if stq_scale_dtype == "float32":
        return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)
    raise ValueError(f"Unsupported stq_scale_dtype={stq_scale_dtype!r}")


def _emit_linear(
    dst: dict[str, mx.array],
    out_prefix: str,
    sub: dict[str, mx.array],
    *,
    in_features: int,
    out_features: int,
    target_bits: int | None,
    group_size: int,
    use_zp16: bool,
    use_bf12: bool,
    stq_scale_dtype: str,
    preserve_f16: bool,
    counters: dict[str, int],
    trellis_out: dict[str, int],
    observed_bits: set[int],
    observed_gs: set[int],
    observed_scale_dtypes: set[str],
) -> None:
    """Emit one linear projection into `dst`, supporting Sushi STQ, mixed affine, F16, ZP16, and BF12-Exact."""
    # 1. Exact MIT Sushi `STQ PAIR1` (`.trellis`, `.suh`, `.svh`).
    if _is_sushi_stq_entry(sub):
        trellis = sub["trellis"]
        suh = _cast_stq_scale(sub["suh"], stq_scale_dtype)
        svh = _cast_stq_scale(sub["svh"], stq_scale_dtype)
        _, _, _, _, n_rate = derive_stq_dims(
            trellis, suh, svh, in_features=in_features, out_features=out_features
        )
        dst[f"{out_prefix}.trellis"] = trellis if trellis.dtype == mx.uint32 else trellis.view(mx.uint32)
        dst[f"{out_prefix}.suh"] = suh
        dst[f"{out_prefix}.svh"] = svh
        trellis_out[out_prefix] = int(n_rate)
        observed_scale_dtypes.update((_mx_dtype_str(suh.dtype), _mx_dtype_str(svh.dtype)))
        counters["stq"] += 1
        return

    # 2. Legacy synthetic STQ passthrough (backward compatibility for pre-merge tests).
    if _is_legacy_stq_entry(sub):
        codes = _stq_legacy_code_tensor(sub)
        dst[f"{out_prefix}.stq_codes"] = codes
        dst[f"{out_prefix}.scales"] = sub["scales"]
        for opt in ("su", "sv", "codebook"):
            if opt in sub:
                dst[f"{out_prefix}.{opt}"] = sub[opt]
        counters["stq"] += 1
        return

    # 3. Meta `fractional_q4` (`.weight_packed`, `.weight_scale`, `.weight_offset`).
    if _is_fractional_q4_entry(sub):
        wq, sc, bi = _convert_fractional_q4_to_q4_g64(
            sub["weight_packed"], sub["weight_scale"], sub["weight_offset"], target_group_size=64
        )
        dst[f"{out_prefix}.weight"] = wq
        dst[f"{out_prefix}.scales"] = sc
        dst[f"{out_prefix}.biases"] = bi
        observed_bits.add(4)
        observed_gs.add(64)
        observed_scale_dtypes.add(_mx_dtype_str(sc.dtype))
        counters["affine"] += 1
        return

    # 4. Pre-quantized MLX affine (`.weight`, `.scales`, `.biases`), incl. `precisit` bits=3/G128 & `smartypantsnet` F16.
    affine = _infer_affine_params(sub, in_features)
    if affine is not None:
        bits, gs = affine
        wq, sc, bi = sub["weight"], sub["scales"], sub["biases"]
        # ZP16 is strictly BF16-only; preserve F16 scales/biases verbatim without truncating to BF16!
        if (
            use_zp16
            and bits == 4
            and gs == 64
            and sc.dtype == mx.bfloat16
            and bi.dtype == mx.bfloat16
        ):
            zp = try_encode_zp16(sc, bi, bits=4)
            if zp is not None:
                dst[f"{out_prefix}.weight"] = wq
                dst[f"{out_prefix}.packed_sb"] = zp.packed_sb
                dst[f"{out_prefix}.zp_lut"] = zp.zp_lut
                observed_bits.add(4)
                observed_gs.add(64)
                observed_scale_dtypes.add("BF16")
                counters["zp16"] += 1
                return
        if not preserve_f16 and sc.dtype == mx.float16:
            sc = sc.astype(mx.bfloat16)
            bi = bi.astype(mx.bfloat16)
        dst[f"{out_prefix}.weight"] = wq
        dst[f"{out_prefix}.scales"] = sc
        dst[f"{out_prefix}.biases"] = bi
        observed_bits.add(int(bits))
        observed_gs.add(int(gs))
        observed_scale_dtypes.add(_mx_dtype_str(sc.dtype))
        counters["affine"] += 1
        return

    # 5. Dense weights (BF16 / F16 / F32).
    if "weight" not in sub:
        raise KeyError(
            f"Unsupported linear tensor set under {out_prefix!r}: keys={sorted(sub.keys())}"
        )
    w = sub["weight"]
    if use_bf12 and w.dtype in (mx.bfloat16, mx.float32) and (in_features % 8 == 0):
        w_bf = w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16)
        mat = encode_bf12_exact(w_bf)
        if mat is not None:
            dst[f"{out_prefix}.sm"] = mat.sm
            dst[f"{out_prefix}.c4"] = mat.c4
            dst[f"{out_prefix}.esc"] = mat.esc
            dst[f"{out_prefix}.row_ptr"] = mat.row_ptr
            dst[f"{out_prefix}.e_base"] = mx.array([mat.e_base], dtype=mx.int32)
            counters["bf12"] += 1
            return

    if target_bits in (3, 4, 5, 6, 8) and (in_features % group_size == 0):
        w_q_in = w if w.dtype in (mx.bfloat16, mx.float16) else w.astype(mx.bfloat16)
        if not preserve_f16 and w_q_in.dtype == mx.float16:
            w_q_in = w_q_in.astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_q_in, group_size=group_size, bits=int(target_bits))
        mx.eval(wq, sc, bi)
        if use_zp16 and target_bits == 4 and group_size == 64 and sc.dtype == mx.bfloat16:
            zp = try_encode_zp16(sc, bi, bits=4)
            if zp is not None:
                dst[f"{out_prefix}.weight"] = wq
                dst[f"{out_prefix}.packed_sb"] = zp.packed_sb
                dst[f"{out_prefix}.zp_lut"] = zp.zp_lut
                observed_bits.add(4)
                observed_gs.add(64)
                observed_scale_dtypes.add("BF16")
                counters["zp16"] += 1
                return
        dst[f"{out_prefix}.weight"] = wq
        dst[f"{out_prefix}.scales"] = sc
        dst[f"{out_prefix}.biases"] = bi
        observed_bits.add(int(target_bits))
        observed_gs.add(int(group_size))
        observed_scale_dtypes.add(_mx_dtype_str(sc.dtype))
        counters["affine"] += 1
        return

    dst[f"{out_prefix}.weight"] = w
    counters["bf16"] += 1


def _try_fuse_group(
    subs: list[dict[str, mx.array]],
    *,
    in_features: int,
    out_features_list: Sequence[int],
) -> dict[str, mx.array] | None:
    """Concatenate same-input projections along axis 0 only when storage formats & input scales match exactly."""
    if not subs or any(not s for s in subs):
        return None

    # Case 1: Exact Sushi `STQ PAIR1` (`.trellis`/`.suh`/`.svh`).
    # NEVER fuse when `suh` vectors differ, `N` differs, or any sub-matrix has non-128 output padding!
    if all(_is_sushi_stq_entry(s) for s in subs):
        return fuse_stq_group(subs, out_features_list=out_features_list)

    # Case 2: Legacy synthetic STQ (`.stq_codes`/`.scales`).
    if all(_is_legacy_stq_entry(s) for s in subs):
        codes_list = [_stq_legacy_code_tensor(s) for s in subs]
        if len({int(c.shape[1]) for c in codes_list}) != 1 or len({c.dtype for c in codes_list}) != 1:
            return None
        sc_list = [s["scales"] for s in subs]
        if len({s.ndim for s in sc_list}) != 1:
            return None
        if sc_list[0].ndim == 2 and len({int(s.shape[1]) for s in sc_list}) != 1:
            return None
        has_su = [s.get("su") is not None for s in subs]
        if any(has_su) and not all(has_su):
            return None
        if all(has_su):
            ref_su = subs[0]["su"]
            for s in subs[1:]:
                if s["su"].shape != ref_su.shape or not bool(mx.all(s["su"] == ref_su).item()):
                    return None
        has_cb = [s.get("codebook") is not None for s in subs]
        if any(has_cb) and not all(has_cb):
            return None
        if all(has_cb):
            ref_cb = subs[0]["codebook"]
            for s in subs[1:]:
                if s["codebook"].shape != ref_cb.shape or not bool(mx.all(s["codebook"] == ref_cb).item()):
                    return None
        out: dict[str, mx.array] = {
            "stq_codes": mx.concatenate(codes_list, axis=0),
            "scales": mx.concatenate(sc_list, axis=0),
        }
        if all(has_su):
            out["su"] = subs[0]["su"]
        if all(has_cb):
            out["codebook"] = subs[0]["codebook"]
        has_sv = [s.get("sv") is not None for s in subs]
        if all(has_sv):
            out["sv"] = mx.concatenate([s["sv"] for s in subs], axis=0)
        elif any(has_sv):
            svs = [
                s["sv"] if s.get("sv") is not None else mx.ones((int(c.shape[0]),), dtype=mx.float32)
                for s, c in zip(subs, codes_list)
            ]
            out["sv"] = mx.concatenate(svs, axis=0)
        return out

    # Case 3: All MLX affine with identical `(bits, group_size, scales.dtype, biases.dtype)`.
    aff_params = [_infer_affine_params(s, in_features) for s in subs]
    if all(p is not None for p in aff_params) and len(set(aff_params)) == 1:
        sc_dtypes = {s["scales"].dtype for s in subs}
        bi_dtypes = {s["biases"].dtype for s in subs}
        if len(sc_dtypes) == 1 and len(bi_dtypes) == 1:
            return {
                "weight": mx.concatenate([s["weight"] for s in subs], axis=0),
                "scales": mx.concatenate([s["scales"] for s in subs], axis=0),
                "biases": mx.concatenate([s["biases"] for s in subs], axis=0),
            }
        return None

    # Case 4: All dense (BF16/FP16/FP32) with matching dtype (do not silently cast F16 to BF16).
    if all(
        "weight" in s
        and "scales" not in s
        and not _is_sushi_stq_entry(s)
        and not _is_legacy_stq_entry(s)
        and not _is_fractional_q4_entry(s)
        for s in subs
    ):
        dtypes = {s["weight"].dtype for s in subs}
        if len(dtypes) == 1:
            return {"weight": mx.concatenate([s["weight"] for s in subs], axis=0)}
        return None

    return None


def _bf16_splice(
    stack: ExitStack, source: str | Path, key: str, cfg: GlimmerConfig
) -> _BF16Rows:
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Missing BF16 source: {path}")
    reader = stack.enter_context(_StreamingCheckpointReader(path, only_key=key))
    if not reader.has_key(key):
        key = key.removeprefix("model.")
    if not reader.has_key(key):
        raise KeyError(f"Could not locate {key} in BF16 source {path}")
    dtype, shape = reader.tensor_meta(key)
    expected = (cfg.vocab_size, cfg.hidden_size)
    if dtype != "BF16" or shape != expected:
        raise ValueError(f"Expected BF16 {key} shape {expected}, got {dtype} {shape}")
    return _BF16Rows(shape, reader.iter_row_chunks(key, chunk_rows=_STREAM_CHUNK_ROWS))


def _encode_cert_streaming(
    chunks: Iterator[mx.array],
    *,
    bits: int,
    group_size: int = 64,
) -> dict[str, mx.array]:
    """Encode one row chunk at a time and retain only the resulting Cert planes."""
    hi_parts: list[mx.array] = []
    lo_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []
    r2_parts: list[mx.array] = []
    for chunk in chunks:
        c_bf = chunk if chunk.dtype == mx.bfloat16 else chunk.astype(mx.bfloat16)
        planes = encode_cert_affine_bitplanes(c_bf, bits=bits, group_size=group_size, chunk_rows=int(c_bf.shape[0]))
        mx.eval(planes)
        hi_parts.append(planes["hi_codes"])
        lo_parts.append(planes["lo1_u32"])
        sc_parts.append(planes["scales"])
        bi_parts.append(planes["biases"])
        r2_parts.append(planes["row_r2"])
        del chunk, c_bf, planes
        mx.clear_cache()
    if not hi_parts:
        raise ValueError("Empty lm_head stream")
    if len(hi_parts) == 1:
        return {
            "hi_codes": hi_parts[0],
            "lo1_u32": lo_parts[0],
            "scales": sc_parts[0],
            "biases": bi_parts[0],
            "row_r2": r2_parts[0],
        }
    return {
        "hi_codes": mx.concatenate(hi_parts, axis=0),
        "lo1_u32": mx.concatenate(lo_parts, axis=0),
        "scales": mx.concatenate(sc_parts, axis=0),
        "biases": mx.concatenate(bi_parts, axis=0),
        "row_r2": mx.concatenate(r2_parts, axis=0),
    }


def _quantize_head_streaming(
    chunks: Iterator[mx.array],
    *,
    bits: int,
    group_size: int = 64,
) -> tuple[mx.array, mx.array, mx.array]:
    wq_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []
    for chunk in chunks:
        c_bf = chunk if chunk.dtype == mx.bfloat16 else chunk.astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(c_bf, group_size=group_size, bits=bits)
        mx.eval(wq, sc, bi)
        wq_parts.append(wq)
        sc_parts.append(sc)
        bi_parts.append(bi)
        del chunk, c_bf
        mx.clear_cache()
    if len(wq_parts) == 1:
        return wq_parts[0], sc_parts[0], bi_parts[0]
    return (
        mx.concatenate(wq_parts, axis=0),
        mx.concatenate(sc_parts, axis=0),
        mx.concatenate(bi_parts, axis=0),
    )


def _vocab_rows(
    reader: _StreamingCheckpointReader, prefix: str, cfg: GlimmerConfig
) -> tuple[_BF16Rows, tuple[int, int] | None]:
    """Stream dense or packed vocabulary rows, including scale planes stored in other shards."""
    key = f"{prefix}.weight"
    dtype, shape = reader.tensor_meta(key)
    expected = (cfg.vocab_size, cfg.hidden_size)
    weights = reader.iter_row_chunks(key, chunk_rows=_STREAM_CHUNK_ROWS)
    if dtype != "U32":
        if dtype not in ("BF16", "F16", "F32") or shape != expected:
            raise ValueError(f"Invalid {key}: {dtype} {shape}, expected dense {expected}")
        return _BF16Rows(expected, weights), None

    scales_key, biases_key = f"{prefix}.scales", f"{prefix}.biases"
    scale_dtype, scale_shape = reader.tensor_meta(scales_key)
    if reader.tensor_meta(biases_key) != (scale_dtype, scale_shape):
        raise ValueError(f"Inconsistent affine scales and biases for {prefix}")
    bits, gs = _affine_shape_params(shape, scale_shape, cfg.hidden_size)
    if shape[0] != cfg.vocab_size:
        raise ValueError(f"Invalid {key} row count: {shape[0]} != {cfg.vocab_size}")

    def dequantized() -> Iterator[mx.array]:
        scales = reader.iter_row_chunks(scales_key, chunk_rows=_STREAM_CHUNK_ROWS)
        biases = reader.iter_row_chunks(biases_key, chunk_rows=_STREAM_CHUNK_ROWS)
        for w, sc, bi in zip(weights, scales, biases, strict=True):
            yield mx.dequantize(w, sc, bi, group_size=gs, bits=bits).astype(mx.bfloat16)

    return _BF16Rows(expected, dequantized()), (bits, gs)


def _emit_head(
    dst: dict[str, mx.array | _BF16Rows],
    reader: _StreamingCheckpointReader,
    cfg: GlimmerConfig,
    mode: str,
    splice: _BF16Rows | None,
    preserve_f16: bool,
) -> dict[str, Any]:
    """Use one conversion path for the original head and a separate BF16 shard."""
    if mode == "auto":
        mode = "cert5p1" if cfg.hidden_size % 64 == 0 else "keep"
        if splice is None and reader.has_key("lm_head.hi_codes"):
            mode = "keep"
        elif splice is None and preserve_f16 and reader.has_key("lm_head.scales"):
            if reader.tensor_meta("lm_head.scales")[0] == "F16":
                mode = "keep"
    if mode == "keep" and splice is None:
        dst.update(reader.read_prefix("lm_head"))
        return {"mode": "keep"}

    rows, affine = (splice, None) if splice is not None else _vocab_rows(reader, "lm_head", cfg)
    if mode in ("cert4p1", "cert5p1"):
        bits = 5 if mode == "cert4p1" else 6
        planes = _encode_cert_streaming(rows.chunks, bits=bits, group_size=64)
        dst.update({f"lm_head.{key}": value for key, value in planes.items()})
        return {"mode": mode, "bits": bits, "group_size": 64}
    if mode in ("q4", "q5", "q6", "q8", "affine"):
        bits = 6 if mode == "affine" else int(mode[1:])
        if affine is not None and (mode == "affine" or affine == (bits, 64)):
            dst.update(reader.read_prefix("lm_head"))
            return {"mode": mode, "bits": affine[0], "group_size": affine[1]}
        packed = _quantize_head_streaming(rows.chunks, bits=bits, group_size=64)
        for suffix, tensor in zip(("weight", "scales", "biases"), packed, strict=True):
            dst[f"lm_head.{suffix}"] = tensor
        return {"mode": mode, "bits": bits, "group_size": 64}
    if mode in ("keep", "bf16"):
        dst["lm_head.weight"] = rows
        return {"mode": "bf16", "bits": 16}
    raise ValueError(f"Unsupported lm_head_mode={mode!r}")


def _load_shortlist_frequencies(
    freq_spec: str | Path | np.ndarray | mx.array | None,
    vocab_size: int,
) -> np.ndarray | None:
    """Load optional per-token frequency vector `[vocab_size]` from array, `.npy`, `.safetensors`, or `.json`."""
    if freq_spec is None:
        return None
    if isinstance(freq_spec, mx.array):
        mx.eval(freq_spec)
        arr = np.asarray(freq_spec, dtype=np.float64).reshape(-1)
    elif isinstance(freq_spec, np.ndarray):
        arr = np.asarray(freq_spec, dtype=np.float64).reshape(-1)
    else:
        p = Path(freq_spec).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"shortlist_frequencies file not found: {p}")
        if p.suffix == ".npy":
            arr = np.asarray(np.load(str(p)), dtype=np.float64).reshape(-1)
        elif p.suffix == ".safetensors":
            loaded = mx.load(str(p))
            chosen = None
            for cand in ("token_frequencies", "frequencies", "counts", "freq"):
                if cand in loaded:
                    chosen = loaded[cand]
                    break
            if chosen is None and loaded:
                chosen = next(iter(loaded.values()))
            if chosen is None:
                raise ValueError(f"No frequency tensor found in {p}")
            mx.eval(chosen)
            arr = np.asarray(chosen, dtype=np.float64).reshape(-1)
        elif p.suffix == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                arr = np.asarray(raw, dtype=np.float64).reshape(-1)
            elif isinstance(raw, dict):
                arr = np.zeros((vocab_size,), dtype=np.float64)
                for k, v in raw.items():
                    tid = int(k)
                    if 0 <= tid < vocab_size:
                        arr[tid] = float(v)
            else:
                raise ValueError(f"Unsupported JSON shortlist frequencies format in {p}")
        else:
            raise ValueError(f"Unsupported shortlist_frequencies file suffix: {p.suffix}")

    if arr.shape[0] != vocab_size:
        raise ValueError(f"shortlist_frequencies length {arr.shape[0]} != vocab_size {vocab_size}")
    return arr


def _collect_guaranteed_special_token_ids(
    *,
    vocab_size: int,
    cfg: GlimmerConfig,
    src_dir: Path,
    draft_cfg: dict[str, Any] | None = None,
) -> list[int]:
    """Collect guaranteed special token IDs in priority order for `shortlist.safetensors`.

    Always pins:
    1. Muse Glimmer critical control tokens (when `< vocab_size`): EOS (`200001`, `200008`),
       BOS (`200000`), PAD (`200018`), MASK (`201818`), EOM (`200007`), plus config/generation EOS/BOS/PAD/MASK.
    2. Non-reserved `added_tokens` from `tokenizer.json` / `tokenizer_config.json`.
    3. Every remaining token ID `>= 200000` (`[200000 .. vocab_size - 1]`).
    """
    priority: list[int] = []
    seen: set[int] = set()

    def _add(tid: Any) -> None:
        if isinstance(tid, bool) or not isinstance(tid, (int, np.integer)):
            return
        v = int(tid)
        if 0 <= v < vocab_size and v not in seen:
            seen.add(v)
            priority.append(v)

    def _add_many(val: Any) -> None:
        if isinstance(val, (list, tuple)):
            for x in val:
                _add(x)
        else:
            _add(val)

    # 1. Explicit Muse Glimmer EOS / BOS / PAD / MASK / EOM tokens.
    for tid in GLIMMER_EOS_TOKEN_IDS:
        _add(tid)
    _add_many(cfg.eos_token_ids)
    _add(GLIMMER_BOS_TOKEN_ID)
    _add(cfg.bos_token_id)
    _add(GLIMMER_PAD_TOKEN_ID)
    _add(cfg.pad_token_id)
    _add(GLIMMER_MASK_TOKEN_ID)
    _add(GLIMMER_EOM_TOKEN_ID)

    # Generation config & draft config special tokens.
    gen_cfg_path = src_dir / "generation_config.json"
    if gen_cfg_path.is_file():
        try:
            gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            if isinstance(gcfg, dict):
                _add_many(gcfg.get("eos_token_id"))
                _add(gcfg.get("bos_token_id"))
                _add(gcfg.get("pad_token_id"))
        except Exception:
            pass

    if isinstance(draft_cfg, dict):
        _add_many(draft_cfg.get("eos_token_id"))
        _add(draft_cfg.get("bos_token_id"))
        _add(draft_cfg.get("pad_token_id"))
        dc = draft_cfg.get("dflash_config")
        if isinstance(dc, dict):
            _add(dc.get("mask_token_id"))
        _add(draft_cfg.get("mask_token_id"))

    # 2. Named special tokens from `tokenizer.json` / `tokenizer_config.json` (non-reserved first).
    reserved: list[int] = []
    tok_json = src_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            tj = json.loads(tok_json.read_text(encoding="utf-8"))
            added = tj.get("added_tokens") if isinstance(tj, dict) else None
            if isinstance(added, list):
                for entry in added:
                    if not isinstance(entry, dict) or "id" not in entry:
                        continue
                    tid = int(entry["id"])
                    content = str(entry.get("content") or "")
                    if "reserved" in content.lower():
                        reserved.append(tid)
                    else:
                        _add(tid)
        except Exception:
            pass

    tok_cfg = src_dir / "tokenizer_config.json"
    if tok_cfg.is_file():
        try:
            tc = json.loads(tok_cfg.read_text(encoding="utf-8"))
            atd = tc.get("added_tokens_decoder") if isinstance(tc, dict) else None
            if isinstance(atd, dict):
                for k_id, entry in atd.items():
                    try:
                        tid = int(k_id)
                    except ValueError:
                        continue
                    content = str(entry.get("content") or "") if isinstance(entry, dict) else ""
                    if "reserved" in content.lower():
                        reserved.append(tid)
                    else:
                        _add(tid)
        except Exception:
            pass

    for tid in sorted(reserved):
        _add(tid)

    # 3. Explicitly guarantee ALL special token IDs >= 200000 on Muse Glimmer checkpoints.
    if vocab_size > GLIMMER_SPECIAL_TOKEN_START:
        for tid in range(GLIMMER_SPECIAL_TOKEN_START, vocab_size):
            _add(tid)

    return priority


def _repack_dflash2_companion(
    drafter_src: Path,
    dst_dir: Path,
    *,
    cfg: GlimmerConfig,
    target_src: Path,
    vocab_size: int,
    shortlist_size: int,
    use_zp16: bool,
    stq_scale_dtype: str,
    preserve_f16: bool,
    shortlist_frequencies: str | Path | np.ndarray | mx.array | None,
    header_align_bytes: int,
) -> dict[str, Any]:
    """Repack a DFlash-2 draft checkpoint (Meta `INT4-assistant`, 4-bit MLX, 3-bit STQ, or BF16) + 65K shortlist."""
    d_out = dst_dir / "dflash2"
    d_out.mkdir(parents=True, exist_ok=True)
    cfg_src = drafter_src / "config.json"
    draft_cfg: dict[str, Any] = {}
    if cfg_src.is_file():
        draft_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))

    src_info = detect_dflash2_format(drafter_src)
    d_tensors: dict[str, mx.array] = {}
    zp16_hits = 0
    fractional_q4_hits = 0
    stq_hits = 0
    affine_hits = 0
    draft_trellis: dict[str, int] = {}

    with _StreamingCheckpointReader(drafter_src, language_only=True) as dreader:
        keys = dreader.keys()
        consumed: set[str] = set()

        # 1. Identify all STQ `.trellis` prefixes (`3-bit` / custom mixed-rate STQ drafters).
        stq_prefixes = sorted({k[: -len(".trellis")] for k in keys if k.endswith(".trellis")})
        for pref in stq_prefixes:
            if not dreader.has_key(f"{pref}.suh") or not dreader.has_key(f"{pref}.svh"):
                raise ValueError(f"Incomplete STQ tensor set for {pref}")
            t_arr = dreader.read_key(f"{pref}.trellis")
            su_arr = _cast_stq_scale(dreader.read_key(f"{pref}.suh"), stq_scale_dtype)
            sv_arr = _cast_stq_scale(dreader.read_key(f"{pref}.svh"), stq_scale_dtype)
            _, _, _, _, n_rate = derive_stq_dims(t_arr, su_arr, sv_arr)
            d_tensors[f"{pref}.trellis"] = t_arr if t_arr.dtype == mx.uint32 else t_arr.view(mx.uint32)
            d_tensors[f"{pref}.suh"] = su_arr
            d_tensors[f"{pref}.svh"] = sv_arr
            draft_trellis[pref] = int(n_rate)
            stq_hits += 1
            consumed.update({f"{pref}.trellis", f"{pref}.suh", f"{pref}.svh"})

        # 2. Identify Meta `INT4-assistant` (`fractional_q4`) prefixes: lossless -> MLX `Q4_G64` (0 BF16 blowup!).
        fq4_prefixes = sorted({k[: -len(".weight_packed")] for k in keys if k.endswith(".weight_packed")})
        for pref in fq4_prefixes:
            if not dreader.has_key(f"{pref}.weight_scale") or not dreader.has_key(f"{pref}.weight_offset"):
                raise ValueError(f"Incomplete fractional_q4 tensor set for {pref}")
            wp = dreader.read_key(f"{pref}.weight_packed")
            ws = dreader.read_key(f"{pref}.weight_scale")
            wo = dreader.read_key(f"{pref}.weight_offset")
            wq, sc, bi = _convert_fractional_q4_to_q4_g64(wp, ws, wo, target_group_size=64)
            d_tensors[f"{pref}.weight"] = wq
            d_tensors[f"{pref}.scales"] = sc
            d_tensors[f"{pref}.biases"] = bi
            fractional_q4_hits += 1
            consumed.update({f"{pref}.weight_packed", f"{pref}.weight_scale", f"{pref}.weight_offset"})

        # 3. Handle standard MLX affine & dense `.weight` prefixes (preserving 4-bit MLX & F16 scales natively!).
        weight_prefixes = sorted({k[: -len(".weight")] for k in keys if k.endswith(".weight") and k not in consumed})
        for pref in weight_prefixes:
            sub = {
                suf: dreader.read_key(f"{pref}.{suf}")
                for suf in ("weight", "scales", "biases")
                if dreader.has_key(f"{pref}.{suf}") and f"{pref}.{suf}" not in consumed
            }
            if not sub:
                continue
            # Normalize `candidate_selector.{predecessor,successor}_codebook.weight` -> bare canonical key!
            if pref in (
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
                "model.candidate_selector.predecessor_codebook",
                "model.candidate_selector.successor_codebook",
            ) and "scales" not in sub:
                bare_name = pref[len("model.") :] if pref.startswith("model.") else pref
                d_tensors[bare_name] = sub["weight"]
                consumed.add(f"{pref}.weight")
                continue

            if "weight" in sub and "scales" in sub and "biases" in sub:
                wq, sc, bi = sub["weight"], sub["scales"], sub["biases"]
                if (
                    use_zp16
                    and wq.dtype == mx.uint32
                    and sc.dtype == mx.bfloat16
                    and bi.dtype == mx.bfloat16
                    and int(sc.shape[1]) * 64 == int(wq.shape[1]) * 8
                ):
                    zp = try_encode_zp16(sc, bi, bits=4)
                    if zp is not None:
                        d_tensors[f"{pref}.weight"] = wq
                        d_tensors[f"{pref}.packed_sb"] = zp.packed_sb
                        d_tensors[f"{pref}.zp_lut"] = zp.zp_lut
                        zp16_hits += 1
                        consumed.update({f"{pref}.weight", f"{pref}.scales", f"{pref}.biases"})
                        continue
                if not preserve_f16 and sc.dtype == mx.float16:
                    sc = sc.astype(mx.bfloat16)
                    bi = bi.astype(mx.bfloat16)
                d_tensors[f"{pref}.weight"] = wq
                d_tensors[f"{pref}.scales"] = sc
                d_tensors[f"{pref}.biases"] = bi
                affine_hits += 1
                consumed.update({f"{pref}.weight", f"{pref}.scales", f"{pref}.biases"})
                continue

            for suf, arr in sub.items():
                d_tensors[f"{pref}.{suf}"] = arr
                consumed.add(f"{pref}.{suf}")

        # 4. Copy any remaining unconsumed tensors (conv base_kernel, bare codebooks, norms, etc.).
        for k in keys:
            if k not in consumed and k != "shortlist_ids":
                out_k = k
                if out_k in (
                    "model.candidate_selector.predecessor_codebook",
                    "model.candidate_selector.successor_codebook",
                ):
                    out_k = out_k[len("model.") :]
                d_tensors[out_k] = dreader.read_key(k)

    # Emit updated `dflash2/config.json` reflecting exact repacked layout (STQ trellis / Q4_G64).
    if draft_cfg or draft_trellis or fractional_q4_hits > 0:
        out_draft_cfg = dict(draft_cfg)
        if draft_trellis:
            out_draft_cfg["trellis"] = draft_trellis
        if fractional_q4_hits > 0:
            out_draft_cfg["quantization"] = {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "source_quant_method": "fractional_q4",
            }
            out_draft_cfg.pop("quantization_config", None)
        atomic_write_json(d_out / "config.json", out_draft_cfg)
        cfg_out_rel: str | None = "dflash2/config.json"
    else:
        cfg_out_rel = None

    if d_tensors:
        _atomic_save_aligned_safetensors(
            d_out / "model.safetensors",
            d_tensors,
            header_align_bytes=header_align_bytes,
        )
        del d_tensors
        mx.clear_cache()

    # Build or preserve empirical 65K shortlist guaranteeing EOS (200001, 200008), PAD, MASK & >=200000.
    eff_short = max(0, min(int(shortlist_size), int(vocab_size)))
    shortlist_file: str | None = None
    preserved_shortlist = False
    freq_arr = _load_shortlist_frequencies(shortlist_frequencies, int(vocab_size))
    special_ids = _collect_guaranteed_special_token_ids(
        vocab_size=int(vocab_size),
        cfg=cfg,
        src_dir=target_src,
        draft_cfg=draft_cfg,
    )
    if eff_short > 0:
        existing_sl = drafter_src / "shortlist.safetensors"
        sl_ids: mx.array | None = None
        if freq_arr is None and existing_sl.is_file():
            loaded_sl = mx.load(str(existing_sl))
            cand = loaded_sl.get("shortlist_ids")
            if cand is not None:
                mx.eval(cand)
                arr = np.asarray(cand, dtype=np.int64).reshape(-1)
                must_have = {
                    tid for tid in (200000, 200001, 200007, 200008, 200018, 201818) if tid < int(vocab_size)
                }
                if (
                    arr.shape == (eff_short,)
                    and arr.min() >= 0
                    and arr.max() < int(vocab_size)
                    and len(np.unique(arr)) == eff_short
                    and must_have.issubset(set(arr.tolist()))
                ):
                    sl_ids = mx.array(arr.astype(np.int32))
                    preserved_shortlist = True
        if sl_ids is None:
            sl_obj = build_shortlist(
                int(vocab_size),
                shortlist_size=eff_short,
                token_frequencies=freq_arr,
                special_token_ids=special_ids,
            )
            sl_ids = sl_obj.token_ids.astype(mx.int32)
        _atomic_save_aligned_safetensors(
            d_out / "shortlist.safetensors",
            {"shortlist_ids": sl_ids},
            header_align_bytes=header_align_bytes,
        )
        shortlist_file = "dflash2/shortlist.safetensors"

    if stq_hits > 0:
        repacked_fmt = "stq"
        eff_draft_bits: float | int = min(draft_trellis.values()) / 16.0
    elif fractional_q4_hits > 0:
        repacked_fmt = "fractional_q4_to_q4_g64"
        eff_draft_bits = 4
    elif affine_hits > 0 or zp16_hits > 0:
        repacked_fmt = "affine"
        eff_draft_bits = int(src_info.get("bits", 4))
    else:
        repacked_fmt = "bf16"
        eff_draft_bits = 16

    meta: dict[str, Any] = {
        "enabled": True,
        "dir": "dflash2",
        "format": repacked_fmt,
        "source_format": src_info["format"],
        "linear_bits": eff_draft_bits,
        "weights_file": "dflash2/model.safetensors",
        "config_file": cfg_out_rel,
        "shortlist_file": shortlist_file,
        "shortlist_size": eff_short,
        "shortlist_has_frequencies": bool(freq_arr is not None or preserved_shortlist),
        "shortlist_preserved_from_drafter": preserved_shortlist,
        "shortlist_guaranteed_specials": min(len(special_ids), eff_short),
        "zp16_linears": zp16_hits,
        "affine_linears": affine_hits,
        "fractional_q4_linears": fractional_q4_hits,
        "stq_linears": stq_hits,
        "codebook_keys": [
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ],
    }
    if draft_trellis:
        meta["trellis"] = draft_trellis
        meta["stq_rates"] = sorted(set(draft_trellis.values()))
    return meta


def repack_glimmer(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    recipe: str = "auto",
    fuse_qkvg: bool = True,
    fuse_gate_up: bool = True,
    mlp_bits: int | None = None,
    attn_bits: int | None = None,
    group_size: int = 64,
    use_zp16: bool = True,
    use_bf12_attn: bool = False,
    lm_head_mode: str = "auto",
    hot_embed: bool = True,
    language_only: bool = True,
    drafter_src: str | Path | None = None,
    shortlist_size: int = 65536,
    overwrite: bool = False,
    bf16_embed_src: str | Path | None = None,
    bf16_head_src: str | Path | None = None,
    shortlist_frequencies: str | Path | np.ndarray | mx.array | None = None,
    stq_scale_dtype: str = "float16",
    preserve_f16: bool = True,
    header_align_bytes: int = GLIMMER_HEADER_ALIGN,
) -> Path:
    """Stream-repack any Muse Glimmer 1.5 checkpoint into a clean-mmap `glimmer-lamq-1` bundle (`< 4 GiB` RAM)."""
    src = Path(src_path).expanduser().resolve()
    dst = Path(dst_path).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source Glimmer checkpoint directory does not exist: {src}")
    if dst.exists():
        if not overwrite and any(dst.iterdir()):
            raise FileExistsError(f"Destination directory is not empty: {dst} (pass overwrite=True to replace)")
    dst.mkdir(parents=True, exist_ok=True)
    layers_dir = dst / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    cfg = GlimmerConfig.from_path(src)
    counters = {"bf16": 0, "affine": 0, "zp16": 0, "bf12": 0, "stq": 0}
    shards_rel: list[str] = []
    fused_qkvg_layers = 0
    fused_gate_up_layers = 0
    hot_embed_meta: dict[str, Any] | None = None
    lm_head_meta: dict[str, Any] = {"mode": "tied" if cfg.tie_word_embeddings else "keep"}
    trellis_out: dict[str, int] = {}
    observed_bits: set[int] = set()
    observed_gs: set[int] = set()
    observed_scale_dtypes: set[str] = set()
    observed_norm_dtypes: set[str] = set()
    spliced_embed = False
    spliced_head = False

    with _StreamingCheckpointReader(src, language_only=language_only) as reader, ExitStack() as splices:
        all_keys = reader.keys()
        detected_stq = cfg.has_trellis or any(k.endswith(_STQ_TRELLIS_SUFFIXES) for k in all_keys)
        raw_recipe = str(recipe).strip().lower()
        if raw_recipe == "bf12-attn":
            eff_recipe = "bf12-attn"
            use_bf12_attn = True
        elif raw_recipe == "auto":
            eff_recipe = "stq" if detected_stq else "affine"
        elif raw_recipe in ("affine", "stq"):
            eff_recipe = raw_recipe
        else:
            raise ValueError(f"Unsupported recipe {recipe!r}; expected 'auto', 'affine', 'stq', or 'bf12-attn'")

        eff_attn_bits = None if attn_bits == 16 else attn_bits
        eff_mlp_bits = None if mlp_bits == 16 else mlp_bits

        h_dim = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        qkvg_dim = 2 * q_dim + 2 * kv_dim
        inter = cfg.intermediate_size

        # 1. Stream layers 0..num_hidden_layers-1 one at a time (< 4 GiB RAM peak).
        for li in range(cfg.num_hidden_layers):
            lp = f"model.layers.{li}"
            layer_in = reader.read_prefix(lp)
            layer_out: dict[str, mx.array] = {}

            for norm_name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                nk = f"{lp}.{norm_name}.weight"
                if nk in layer_in:
                    nw = layer_in[nk]
                    if not preserve_f16 and nw.dtype == mx.float16:
                        nw = nw.astype(mx.bfloat16)
                    layer_out[nk] = nw
                    observed_norm_dtypes.add(_mx_dtype_str(nw.dtype))

            # Attention projections: optional 4->1 Q+K+V+G fusion (only when formats & `suh` match!).
            ap = f"{lp}.self_attn"
            existing_qkvg = _extract_linear_tensors(layer_in, f"{ap}.qkvg_proj")
            if existing_qkvg:
                _emit_linear(
                    layer_out,
                    f"{ap}.qkvg_proj",
                    existing_qkvg,
                    in_features=h_dim,
                    out_features=qkvg_dim,
                    target_bits=eff_attn_bits,
                    group_size=group_size,
                    use_zp16=False,
                    use_bf12=use_bf12_attn,
                    stq_scale_dtype=stq_scale_dtype,
                    preserve_f16=preserve_f16,
                    counters=counters,
                    trellis_out=trellis_out,
                    observed_bits=observed_bits,
                    observed_gs=observed_gs,
                    observed_scale_dtypes=observed_scale_dtypes,
                )
                fused_qkvg_layers += 1
            else:
                q_sub = _extract_linear_tensors(layer_in, f"{ap}.q_proj")
                k_sub = _extract_linear_tensors(layer_in, f"{ap}.k_proj")
                v_sub = _extract_linear_tensors(layer_in, f"{ap}.v_proj")
                g_sub = _extract_linear_tensors(layer_in, f"{ap}.gate_proj")
                fused = (
                    _try_fuse_group(
                        [q_sub, k_sub, v_sub, g_sub],
                        in_features=h_dim,
                        out_features_list=(q_dim, kv_dim, kv_dim, q_dim),
                    )
                    if fuse_qkvg
                    else None
                )
                if fused is not None:
                    _emit_linear(
                        layer_out,
                        f"{ap}.qkvg_proj",
                        fused,
                        in_features=h_dim,
                        out_features=qkvg_dim,
                        target_bits=eff_attn_bits,
                        group_size=group_size,
                        use_zp16=False,
                        use_bf12=use_bf12_attn,
                        stq_scale_dtype=stq_scale_dtype,
                        preserve_f16=preserve_f16,
                        counters=counters,
                        trellis_out=trellis_out,
                        observed_bits=observed_bits,
                        observed_gs=observed_gs,
                        observed_scale_dtypes=observed_scale_dtypes,
                    )
                    fused_qkvg_layers += 1
                else:
                    for pname, out_f, sub in (
                        ("q_proj", q_dim, q_sub),
                        ("k_proj", kv_dim, k_sub),
                        ("v_proj", kv_dim, v_sub),
                        ("gate_proj", q_dim, g_sub),
                    ):
                        if sub:
                            _emit_linear(
                                layer_out,
                                f"{ap}.{pname}",
                                sub,
                                in_features=h_dim,
                                out_features=out_f,
                                target_bits=eff_attn_bits,
                                group_size=group_size,
                                use_zp16=False,
                                use_bf12=use_bf12_attn,
                                stq_scale_dtype=stq_scale_dtype,
                                preserve_f16=preserve_f16,
                                counters=counters,
                                trellis_out=trellis_out,
                                observed_bits=observed_bits,
                                observed_gs=observed_gs,
                                observed_scale_dtypes=observed_scale_dtypes,
                            )

            o_sub = _extract_linear_tensors(layer_in, f"{ap}.o_proj")
            if o_sub:
                _emit_linear(
                    layer_out,
                    f"{ap}.o_proj",
                    o_sub,
                    in_features=q_dim,
                    out_features=h_dim,
                    target_bits=eff_attn_bits,
                    group_size=group_size,
                    use_zp16=False,
                    use_bf12=use_bf12_attn,
                    stq_scale_dtype=stq_scale_dtype,
                    preserve_f16=preserve_f16,
                    counters=counters,
                    trellis_out=trellis_out,
                    observed_bits=observed_bits,
                    observed_gs=observed_gs,
                    observed_scale_dtypes=observed_scale_dtypes,
                )

            # MLP projections: optional 2->1 Gate+Up fusion (only when formats & `suh` match!) + ZP16 on BF16 Q4_G64.
            mp = f"{lp}.mlp"
            existing_gu = _extract_linear_tensors(layer_in, f"{mp}.gate_up_proj")
            if existing_gu:
                _emit_linear(
                    layer_out,
                    f"{mp}.gate_up_proj",
                    existing_gu,
                    in_features=h_dim,
                    out_features=2 * inter,
                    target_bits=eff_mlp_bits,
                    group_size=group_size,
                    use_zp16=use_zp16,
                    use_bf12=False,
                    stq_scale_dtype=stq_scale_dtype,
                    preserve_f16=preserve_f16,
                    counters=counters,
                    trellis_out=trellis_out,
                    observed_bits=observed_bits,
                    observed_gs=observed_gs,
                    observed_scale_dtypes=observed_scale_dtypes,
                )
                fused_gate_up_layers += 1
            else:
                mg_sub = _extract_linear_tensors(layer_in, f"{mp}.gate_proj")
                mu_sub = _extract_linear_tensors(layer_in, f"{mp}.up_proj")
                fused_gu = (
                    _try_fuse_group(
                        [mg_sub, mu_sub],
                        in_features=h_dim,
                        out_features_list=(inter, inter),
                    )
                    if fuse_gate_up
                    else None
                )
                if fused_gu is not None:
                    _emit_linear(
                        layer_out,
                        f"{mp}.gate_up_proj",
                        fused_gu,
                        in_features=h_dim,
                        out_features=2 * inter,
                        target_bits=eff_mlp_bits,
                        group_size=group_size,
                        use_zp16=use_zp16,
                        use_bf12=False,
                        stq_scale_dtype=stq_scale_dtype,
                        preserve_f16=preserve_f16,
                        counters=counters,
                        trellis_out=trellis_out,
                        observed_bits=observed_bits,
                        observed_gs=observed_gs,
                        observed_scale_dtypes=observed_scale_dtypes,
                    )
                    fused_gate_up_layers += 1
                else:
                    for pname, sub in (("gate_proj", mg_sub), ("up_proj", mu_sub)):
                        if sub:
                            _emit_linear(
                                layer_out,
                                f"{mp}.{pname}",
                                sub,
                                in_features=h_dim,
                                out_features=inter,
                                target_bits=eff_mlp_bits,
                                group_size=group_size,
                                use_zp16=use_zp16,
                                use_bf12=False,
                                stq_scale_dtype=stq_scale_dtype,
                                preserve_f16=preserve_f16,
                                counters=counters,
                                trellis_out=trellis_out,
                                observed_bits=observed_bits,
                                observed_gs=observed_gs,
                                observed_scale_dtypes=observed_scale_dtypes,
                            )

            md_sub = _extract_linear_tensors(layer_in, f"{mp}.down_proj")
            if md_sub:
                _emit_linear(
                    layer_out,
                    f"{mp}.down_proj",
                    md_sub,
                    in_features=inter,
                    out_features=h_dim,
                    target_bits=eff_mlp_bits,
                    group_size=group_size,
                    use_zp16=use_zp16,
                    use_bf12=False,
                    stq_scale_dtype=stq_scale_dtype,
                    preserve_f16=preserve_f16,
                    counters=counters,
                    trellis_out=trellis_out,
                    observed_bits=observed_bits,
                    observed_gs=observed_gs,
                    observed_scale_dtypes=observed_scale_dtypes,
                )

            rel_shard = f"layers/layer_{li:04d}.safetensors"
            if layer_out:
                _atomic_save_aligned_safetensors(
                    dst / rel_shard,
                    layer_out,
                    header_align_bytes=header_align_bytes,
                )
                shards_rel.append(rel_shard)
            del layer_in, layer_out
            mx.clear_cache()

        # 2. Embeddings (with optional streaming Meta BF16 splice), final norm, and LM head.
        embed_head_out: dict[str, mx.array | _BF16Rows] = {}
        if bf16_embed_src is not None or reader.has_key("model.embed_tokens.weight"):
            if bf16_embed_src is not None:
                emb_rows = _bf16_splice(splices, bf16_embed_src, "model.embed_tokens.weight", cfg)
                spliced_embed = True
            elif hot_embed:
                emb_rows, _ = _vocab_rows(reader, "model.embed_tokens", cfg)
            else:
                emb_rows = None
            if emb_rows is None:
                embed_head_out.update(reader.read_prefix("model.embed_tokens"))
            elif hot_embed:
                hot_embed_meta = _write_hot_embed_bf16(
                    dst / "hot_embed.bf16", emb_rows.chunks, vocab_size=cfg.vocab_size, hidden_size=h_dim
                )
            else:
                embed_head_out["model.embed_tokens.weight"] = emb_rows

        if reader.has_key("model.norm.weight"):
            nw = reader.read_key("model.norm.weight")
            if not preserve_f16 and nw.dtype == mx.float16:
                nw = nw.astype(mx.bfloat16)
            embed_head_out["model.norm.weight"] = nw
            observed_norm_dtypes.add(_mx_dtype_str(nw.dtype))

        if not cfg.tie_word_embeddings and (bf16_head_src is not None or reader.has_prefix("lm_head")):
            head_splice = None
            if bf16_head_src is not None:
                head_splice = _bf16_splice(splices, bf16_head_src, "lm_head.weight", cfg)
                spliced_head = True
            lm_head_meta = _emit_head(
                embed_head_out, reader, cfg, lm_head_mode.strip().lower(), head_splice, preserve_f16
            )
            if spliced_head:
                lm_head_meta["spliced_bf16"] = True

        if embed_head_out:
            _atomic_save_aligned_safetensors(
                dst / "embed_head.safetensors",
                embed_head_out,
                header_align_bytes=header_align_bytes,
            )
            shards_rel.append("embed_head.safetensors")
        del embed_head_out
        mx.clear_cache()

    # 3. Optional DFlash-2 draft + guaranteed-special 65K shortlist repack.
    dflash_meta: dict[str, Any] = {"enabled": False}
    if drafter_src is not None:
        d_src = Path(drafter_src).expanduser().resolve()
        if not d_src.is_dir():
            raise FileNotFoundError(f"DFlash-2 drafter directory does not exist: {d_src}")
        dflash_meta = _repack_dflash2_companion(
            d_src,
            dst,
            cfg=cfg,
            target_src=src,
            vocab_size=cfg.vocab_size,
            shortlist_size=shortlist_size,
            use_zp16=use_zp16,
            stq_scale_dtype=stq_scale_dtype,
            preserve_f16=preserve_f16,
            shortlist_frequencies=shortlist_frequencies,
            header_align_bytes=header_align_bytes,
        )

    # 4. Copy tokenizer & config files (falling back to BF16 splice dirs when target omits them).
    tok_search_dirs: list[Path] = [src]
    for extra in (bf16_embed_src, bf16_head_src):
        if extra is not None:
            ep = Path(extra).expanduser()
            for cand in (ep if ep.is_dir() else ep.parent, ep.resolve() if ep.resolve().is_dir() else ep.resolve().parent):
                if cand.is_dir() and cand not in tok_search_dirs:
                    tok_search_dirs.append(cand)
    for fname in _TOKENIZER_FILES:
        for tdir in tok_search_dirs:
            src_f = tdir / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst / fname)
                break

    cfg_dict = cfg.to_dict()
    if language_only and cfg.quantization:
        cfg_dict["quantization"] = {k: v for k, v in cfg.quantization.items() if not is_glimmer_vision_key(k)}
    if raw_recipe == "auto" and eff_recipe == "affine" and (len(observed_bits) > 1 or len(observed_gs) > 1):
        eff_recipe = "affine_mixed"
    if trellis_out:
        cfg_dict["trellis"] = trellis_out
    else:
        cfg_dict.pop("trellis", None)
    atomic_write_json(dst / "config.json", cfg_dict)

    stq_rates = sorted(set(trellis_out.values()))
    scale_dtype_str = (
        next(iter(observed_scale_dtypes))
        if len(observed_scale_dtypes) == 1
        else (",".join(sorted(observed_scale_dtypes)) or None)
    )
    norm_dtype_str = (
        next(iter(observed_norm_dtypes))
        if len(observed_norm_dtypes) == 1
        else (",".join(sorted(observed_norm_dtypes)) or None)
    )

    manifest: dict[str, Any] = {
        "format": GLIMMER_BUNDLE_FORMAT,
        "version": 1,
        "recipe": eff_recipe,
        "language_only": bool(language_only),
        "has_stq": bool(counters["stq"] > 0 or eff_recipe == "stq"),
        "stq_rates": stq_rates,
        "quant_bits": sorted(observed_bits),
        "quant_group_sizes": sorted(observed_gs),
        "scale_dtype": scale_dtype_str,
        "norm_dtype": norm_dtype_str,
        "fused_qkvg_layers": fused_qkvg_layers,
        "fused_gate_up_layers": fused_gate_up_layers,
        "linear_counts": counters,
        "shards": shards_rel,
        "hot_embed": hot_embed_meta,
        "lm_head": lm_head_meta,
        "bf16_spliced": {
            "embed_tokens": spliced_embed,
            "lm_head": spliced_head,
        },
        "mmap_layout": {
            "format": GLIMMER_MMAP_LAYOUT_FORMAT,
            "header_align_bytes": int(header_align_bytes),
            "tensor_align_bytes": GLIMMER_TENSOR_ALIGN,
            "map_readonly_compatible": header_align_bytes > 0 and header_align_bytes % GLIMMER_HEADER_ALIGN == 0,
            "hot_embed_clean_mmap": hot_embed_meta is not None,
        },
        "dflash2": dflash_meta,
        "config": cfg_dict,
    }
    if trellis_out:
        manifest["trellis"] = trellis_out
    if dflash_meta.get("enabled") and dflash_meta.get("dir"):
        manifest["drafter_path"] = str(dflash_meta["dir"])
    atomic_write_json(dst / GLIMMER_MANIFEST_FILE, manifest)
    return dst


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI entry point supporting `--bf16-embed-src` and `--bf16-head-src` splicing."""
    p = argparse.ArgumentParser(description="Repack Muse Glimmer 1.5 into a clean-mmap glimmer-lamq-1 bundle")
    p.add_argument("source", help="Source HF/MLX/LayerFit-TCQ checkpoint directory")
    p.add_argument("output", help="Destination glimmer-lamq-1 directory")
    p.add_argument("--recipe", choices=("auto", "affine", "stq", "bf12-attn"), default="auto")
    p.add_argument("--mlp-bits", type=int, choices=(3, 4, 5, 6, 8), default=None)
    p.add_argument("--attn-bits", type=int, choices=(4, 5, 6, 8, 16), default=None)
    p.add_argument("--group-size", type=int, choices=(32, 64, 128), default=64)
    p.add_argument("--no-fuse-qkvg", action="store_true")
    p.add_argument("--no-fuse-gate-up", action="store_true")
    p.add_argument("--no-zp16", action="store_true")
    p.add_argument("--bf12-attn", action="store_true")
    p.add_argument("--lm-head-mode", choices=("auto", "cert4p1", "cert5p1", "affine", "q4", "q5", "q6", "q8", "bf16", "keep"), default="auto")
    p.add_argument("--no-hot-embed", action="store_true")
    p.add_argument("--keep-vision", action="store_true")
    p.add_argument("--bf16-embed-src", default=None, help="Optional Meta BF16 shard file or dir for embed_tokens")
    p.add_argument("--bf16-head-src", default=None, help="Optional Meta BF16 shard file or dir for lm_head")
    p.add_argument("--drafter-src", default=None, help="Optional DFlash-2 drafter directory (INT4-assistant, 4b MLX, or 3b STQ)")
    p.add_argument("--shortlist-size", type=int, default=65536)
    p.add_argument("--shortlist-frequencies", default=None, help="Optional .npy/.safetensors/.json token frequency vector")
    p.add_argument("--stq-scale-dtype", choices=("float16", "float32", "keep"), default="float16")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    out = repack_glimmer(
        args.source,
        args.output,
        recipe=args.recipe,
        fuse_qkvg=not args.no_fuse_qkvg,
        fuse_gate_up=not args.no_fuse_gate_up,
        mlp_bits=args.mlp_bits,
        attn_bits=args.attn_bits,
        group_size=args.group_size,
        use_zp16=not args.no_zp16,
        use_bf12_attn=bool(args.bf12_attn),
        lm_head_mode=args.lm_head_mode,
        hot_embed=not args.no_hot_embed,
        language_only=not args.keep_vision,
        drafter_src=args.drafter_src,
        shortlist_size=int(args.shortlist_size),
        overwrite=bool(args.overwrite),
        bf16_embed_src=args.bf16_embed_src,
        bf16_head_src=args.bf16_head_src,
        shortlist_frequencies=args.shortlist_frequencies,
        stq_scale_dtype=args.stq_scale_dtype,
    )
    print(str(out))
    return 0


__all__ = [
    "repack_glimmer",
]

if __name__ == "__main__":
    raise SystemExit(main())
