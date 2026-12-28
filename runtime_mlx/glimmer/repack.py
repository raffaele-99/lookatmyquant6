"""Layer-streaming zero-calibration repacker (`repack_glimmer`) into `glimmer-lamq-1`.

Supports both:
- Option 1B: HF BF16 or MLX affine checkpoints -> fused `QKVG` (4->1) & `Gate+Up` (2->1),
  clean-`mmap` BF16 `hot_embed.bf16`, `ZP16` on Q4_G64 MLPs, optional `BF12-Exact` on BF16
  attention, `Cert4p1`/`Cert5p1` progressive `lm_head`, vision stripping, and optional DFlash-2.
- Option 1A: MIT `LayerFit-TCQ` (`STQ PAIR1`) trellis safetensors -> direct STQ passthrough
  with vision stripping, clean-`mmap` `hot_embed.bf16`, and `Cert4p1`/`Cert5p1` `lm_head`.

Streams one decoder layer at a time (`< 4 GiB` RAM peak).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..common.safetensors_stream import (
    atomic_save_mlx,
    atomic_write_json,
    open_safetensors_header,
    read_safetensors_tensor,
)
from ..common.weight_codecs import encode_bf12_exact, try_encode_zp16
from .bundle import GLIMMER_BUNDLE_FORMAT, GLIMMER_MANIFEST_FILE
from .config import GlimmerConfig
from .model import _VISION_KEY_PREFIXES, encode_cert_affine_bitplanes

try:
    from ..common.hot_embed import write_hot_embed as _common_write_hot_embed  # type: ignore[import-not-found]
except ImportError:
    _common_write_hot_embed = None  # type: ignore[assignment]

try:
    from ..common.dflash2 import build_shortlist as _common_build_shortlist  # type: ignore[import-not-found]
except ImportError:
    _common_build_shortlist = None  # type: ignore[assignment]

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

_STQ_CODE_SUFFIXES = (".stq_codes", ".trellis_codes", ".pair1_codes")


def _normalize_key(key: str) -> str:
    if key.startswith("language_model.model."):
        return "model." + key[len("language_model.model.") :]
    if key.startswith("language_model.lm_head."):
        return "lm_head." + key[len("language_model.lm_head.") :]
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    return key


class _StreamingCheckpointReader:
    """Read individual normalized tensors on demand from single or sharded `.safetensors` directories."""

    def __init__(self, directory: Path, *, language_only: bool = True) -> None:
        self.directory = Path(directory)
        self.language_only = bool(language_only)
        self._handles: dict[Path, tuple[Any, dict[str, Any], int]] = {}
        self.key_map: dict[str, tuple[Path, str]] = {}
        self._build_index()

    def _build_index(self) -> None:
        idx_path = self.directory / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = idx.get("weight_map") or {}
            files = [self.directory / name for name in dict.fromkeys(wm.values()) if (self.directory / name).is_file()]
        else:
            files = sorted(self.directory.glob("*.safetensors"))
            if not files:
                files = sorted(self.directory.rglob("*.safetensors"))

        for shard in files:
            fh, hdr, dbase = open_safetensors_header(shard)
            self._handles[shard] = (fh, hdr, dbase)
            for raw_key in hdr.keys():
                if raw_key == "__metadata__":
                    continue
                if self.language_only and raw_key.startswith(_VISION_KEY_PREFIXES):
                    continue
                norm = _normalize_key(raw_key)
                if self.language_only and norm.startswith(_VISION_KEY_PREFIXES):
                    continue
                self.key_map[norm] = (shard, raw_key)

    def keys(self) -> list[str]:
        return list(self.key_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self.key_map

    def has_prefix(self, prefix: str) -> bool:
        p = prefix if prefix.endswith(".") else (prefix + ".")
        return any(k.startswith(p) for k in self.key_map)

    def read_key(self, key: str) -> mx.array:
        shard, raw_key = self.key_map[key]
        fh, hdr, dbase = self._handles[shard]
        return read_safetensors_tensor(fh, hdr, dbase, raw_key)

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


def _write_hot_embed_bf16(path: Path, weight: mx.array, *, chunk_rows: int = 16384) -> dict[str, Any]:
    """Write a raw contiguous little-endian BF16 `hot_embed.bf16` table in bounded row chunks."""
    vocab_size, hidden_size = int(weight.shape[0]), int(weight.shape[1])
    if _common_write_hot_embed is not None:
        try:
            _common_write_hot_embed(path, weight, vocab_size=vocab_size, dim=hidden_size)
            return {
                "file": path.name,
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "dtype": "bfloat16",
                "byte_offset": 0,
            }
        except Exception:
            pass

    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with open(tmp, "wb", buffering=4 * 1024 * 1024) as f:
            for start in range(0, vocab_size, chunk_rows):
                end = min(start + chunk_rows, vocab_size)
                sub = weight[start:end]
                if sub.dtype != mx.bfloat16:
                    sub = sub.astype(mx.bfloat16)
                u16 = mx.contiguous(sub).view(mx.uint16)
                mx.eval(u16)
                f.write(memoryview(np.asarray(u16, dtype=np.uint16)))
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "file": path.name,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "dtype": "bfloat16",
        "byte_offset": 0,
    }


def _extract_linear_tensors(tensors: dict[str, mx.array], prefix: str) -> dict[str, mx.array]:
    p = prefix + "."
    return {k[len(p) :]: v for k, v in tensors.items() if k.startswith(p)}


def _is_stq_entry(sub: dict[str, mx.array]) -> bool:
    return any(k in sub for k in ("stq_codes", "trellis_codes", "pair1_codes"))


def _stq_code_tensor(sub: dict[str, mx.array]) -> mx.array:
    for k in ("stq_codes", "trellis_codes", "pair1_codes"):
        if k in sub:
            return sub[k]
    raise KeyError("Missing STQ code tensor")


def _infer_affine_params(sub: dict[str, mx.array], in_features: int) -> tuple[int, int] | None:
    if "weight" not in sub or "scales" not in sub or "biases" not in sub:
        return None
    wq = sub["weight"]
    sc = sub["scales"]
    if wq.dtype != mx.uint32 or int(sc.shape[1]) <= 0:
        return None
    gs = in_features // int(sc.shape[1])
    bits = int(round((int(wq.shape[1]) * 32) / in_features))
    return bits, gs


def _emit_linear(
    dst: dict[str, mx.array],
    out_prefix: str,
    sub: dict[str, mx.array],
    *,
    in_features: int,
    target_bits: int | None,
    group_size: int,
    use_zp16: bool,
    use_bf12: bool,
    counters: dict[str, int],
) -> None:
    """Emit one linear projection into `dst`, applying optional quantization, ZP16, or BF12-Exact."""
    if _is_stq_entry(sub):
        codes = _stq_code_tensor(sub)
        dst[f"{out_prefix}.stq_codes"] = codes
        dst[f"{out_prefix}.scales"] = sub["scales"]
        for opt in ("su", "sv", "codebook"):
            if opt in sub:
                dst[f"{out_prefix}.{opt}"] = sub[opt]
        counters["stq"] += 1
        return

    affine = _infer_affine_params(sub, in_features)
    if affine is not None:
        bits, gs = affine
        wq, sc, bi = sub["weight"], sub["scales"], sub["biases"]
        if use_zp16 and bits == 4 and gs == 64:
            zp = try_encode_zp16(sc, bi, bits=4)
            if zp is not None:
                dst[f"{out_prefix}.weight"] = wq
                dst[f"{out_prefix}.packed_sb"] = zp.packed_sb
                dst[f"{out_prefix}.zp_lut"] = zp.zp_lut
                counters["zp16"] += 1
                return
        dst[f"{out_prefix}.weight"] = wq
        dst[f"{out_prefix}.scales"] = sc
        dst[f"{out_prefix}.biases"] = bi
        counters["affine"] += 1
        return

    w = sub["weight"]
    if target_bits is not None and target_bits in (3, 4, 5, 6, 8) and (in_features % group_size == 0):
        w_bf = w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w_bf, group_size=group_size, bits=int(target_bits))
        mx.eval(wq, sc, bi)
        if use_zp16 and target_bits == 4 and group_size == 64:
            zp = try_encode_zp16(sc, bi, bits=4)
            if zp is not None:
                dst[f"{out_prefix}.weight"] = wq
                dst[f"{out_prefix}.packed_sb"] = zp.packed_sb
                dst[f"{out_prefix}.zp_lut"] = zp.zp_lut
                counters["zp16"] += 1
                return
        dst[f"{out_prefix}.weight"] = wq
        dst[f"{out_prefix}.scales"] = sc
        dst[f"{out_prefix}.biases"] = bi
        counters["affine"] += 1
        return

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

    dst[f"{out_prefix}.weight"] = w
    counters["bf16"] += 1


def _try_fuse_group(
    subs: list[dict[str, mx.array]],
    *,
    in_features: int,
) -> dict[str, mx.array] | None:
    """Concatenate same-input projections along axis 0 when their storage formats match exactly."""
    if not subs or any(not s for s in subs):
        return None

    # Case 1: All STQ with matching bits, scales columns, su, and codebook.
    if all(_is_stq_entry(s) for s in subs):
        codes_list = [_stq_code_tensor(s) for s in subs]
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

    # Case 2: All MLX affine with identical (bits, group_size).
    aff_params = [_infer_affine_params(s, in_features) for s in subs]
    if all(p is not None for p in aff_params) and len(set(aff_params)) == 1:
        return {
            "weight": mx.concatenate([s["weight"] for s in subs], axis=0),
            "scales": mx.concatenate([s["scales"] for s in subs], axis=0),
            "biases": mx.concatenate([s["biases"] for s in subs], axis=0),
        }

    # Case 3: All dense (BF16/FP16/FP32).
    if all("weight" in s and "scales" not in s and not _is_stq_entry(s) for s in subs):
        dtypes = {s["weight"].dtype for s in subs}
        ws = [s["weight"] if len(dtypes) == 1 else s["weight"].astype(mx.bfloat16) for s in subs]
        return {"weight": mx.concatenate(ws, axis=0)}

    return None


def _repack_dflash2_companion(
    drafter_src: Path,
    dst_dir: Path,
    *,
    vocab_size: int,
    shortlist_size: int,
    use_zp16: bool,
) -> dict[str, Any]:
    """Repack a DFlash-2 draft checkpoint + 65K shortlist alongside the target bundle."""
    d_out = dst_dir / "dflash2"
    d_out.mkdir(parents=True, exist_ok=True)
    cfg_src = drafter_src / "config.json"
    draft_cfg: dict[str, Any] = {}
    if cfg_src.is_file():
        draft_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        atomic_write_json(d_out / "config.json", draft_cfg)

    d_tensors: dict[str, mx.array] = {}
    zp16_hits = 0
    with _StreamingCheckpointReader(drafter_src, language_only=True) as dreader:
        keys = dreader.keys()
        prefixes: set[str] = set()
        for k in keys:
            if k.endswith(".weight"):
                prefixes.add(k[: -len(".weight")])
        consumed: set[str] = set()
        for pref in sorted(prefixes):
            sub = {
                suf: dreader.read_key(f"{pref}.{suf}")
                for suf in ("weight", "scales", "biases")
                if dreader.has_key(f"{pref}.{suf}")
            }
            if "weight" in sub and "scales" in sub and "biases" in sub:
                wq, sc, bi = sub["weight"], sub["scales"], sub["biases"]
                in_f = int(wq.shape[1]) * 8
                if (
                    use_zp16
                    and wq.dtype == mx.uint32
                    and int(sc.shape[1]) * 64 == in_f
                    and int(wq.shape[1]) * 8 == in_f
                ):
                    zp = try_encode_zp16(sc, bi, bits=4)
                    if zp is not None:
                        d_tensors[f"{pref}.weight"] = wq
                        d_tensors[f"{pref}.packed_sb"] = zp.packed_sb
                        d_tensors[f"{pref}.zp_lut"] = zp.zp_lut
                        zp16_hits += 1
                        consumed.update({f"{pref}.weight", f"{pref}.scales", f"{pref}.biases"})
                        continue
            for suf, arr in sub.items():
                d_tensors[f"{pref}.{suf}"] = arr
                consumed.add(f"{pref}.{suf}")
        for k in keys:
            if k not in consumed:
                d_tensors[k] = dreader.read_key(k)

    if d_tensors:
        mx.eval(d_tensors)
        atomic_save_mlx(d_out / "model.safetensors", d_tensors)
        del d_tensors

    # Build frequency/prefix shortlist (`min(shortlist_size, vocab_size)` token IDs).
    eff_short = max(0, min(int(shortlist_size), int(vocab_size)))
    shortlist_file: str | None = None
    if eff_short > 0:
        if _common_build_shortlist is not None:
            try:
                sl_obj = _common_build_shortlist(vocab_size, shortlist_size=eff_short)
                sl_ids = sl_obj.token_ids if hasattr(sl_obj, "token_ids") else sl_obj
            except Exception:
                sl_ids = mx.arange(eff_short, dtype=mx.int32)
        else:
            sl_ids = mx.arange(eff_short, dtype=mx.int32)
        if not isinstance(sl_ids, mx.array):
            sl_ids = mx.array(sl_ids, dtype=mx.int32)
        atomic_save_mlx(d_out / "shortlist.safetensors", {"shortlist_ids": sl_ids.astype(mx.int32)})
        shortlist_file = "dflash2/shortlist.safetensors"

    return {
        "enabled": True,
        "dir": "dflash2",
        "weights_file": "dflash2/model.safetensors",
        "config_file": "dflash2/config.json" if cfg_src.is_file() else None,
        "shortlist_file": shortlist_file,
        "shortlist_size": eff_short,
        "zp16_linears": zp16_hits,
    }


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
) -> Path:
    """Stream-repack a Muse Glimmer 1.5 BF16, MLX affine, or MIT `STQ PAIR1` checkpoint into `glimmer-lamq-1`.

    Processes one decoder layer at a time so peak RAM stays under `4 GiB` even on 60 GB BF16 models.
    """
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

    with _StreamingCheckpointReader(src, language_only=language_only) as reader:
        all_keys = reader.keys()
        detected_stq = any(k.endswith(_STQ_CODE_SUFFIXES) for k in all_keys)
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
                    layer_out[nk] = layer_in[nk]

            # Attention projections: optional 4->1 Q+K+V+G fusion.
            ap = f"{lp}.self_attn"
            existing_qkvg = _extract_linear_tensors(layer_in, f"{ap}.qkvg_proj")
            if existing_qkvg:
                _emit_linear(
                    layer_out,
                    f"{ap}.qkvg_proj",
                    existing_qkvg,
                    in_features=h_dim,
                    target_bits=eff_attn_bits,
                    group_size=group_size,
                    use_zp16=False,
                    use_bf12=use_bf12_attn,
                    counters=counters,
                )
                fused_qkvg_layers += 1
            else:
                q_sub = _extract_linear_tensors(layer_in, f"{ap}.q_proj")
                k_sub = _extract_linear_tensors(layer_in, f"{ap}.k_proj")
                v_sub = _extract_linear_tensors(layer_in, f"{ap}.v_proj")
                g_sub = _extract_linear_tensors(layer_in, f"{ap}.gate_proj")
                fused = _try_fuse_group([q_sub, k_sub, v_sub, g_sub], in_features=h_dim) if fuse_qkvg else None
                if fused is not None:
                    _emit_linear(
                        layer_out,
                        f"{ap}.qkvg_proj",
                        fused,
                        in_features=h_dim,
                        target_bits=eff_attn_bits,
                        group_size=group_size,
                        use_zp16=False,
                        use_bf12=use_bf12_attn,
                        counters=counters,
                    )
                    fused_qkvg_layers += 1
                else:
                    for pname, sub in (("q_proj", q_sub), ("k_proj", k_sub), ("v_proj", v_sub), ("gate_proj", g_sub)):
                        if sub:
                            _emit_linear(
                                layer_out,
                                f"{ap}.{pname}",
                                sub,
                                in_features=h_dim,
                                target_bits=eff_attn_bits,
                                group_size=group_size,
                                use_zp16=False,
                                use_bf12=use_bf12_attn,
                                counters=counters,
                            )

            o_sub = _extract_linear_tensors(layer_in, f"{ap}.o_proj")
            if o_sub:
                _emit_linear(
                    layer_out,
                    f"{ap}.o_proj",
                    o_sub,
                    in_features=q_dim,
                    target_bits=eff_attn_bits,
                    group_size=group_size,
                    use_zp16=False,
                    use_bf12=use_bf12_attn,
                    counters=counters,
                )

            # MLP projections: optional 2->1 Gate+Up fusion + ZP16 on Q4_G64 MLPs.
            mp = f"{lp}.mlp"
            existing_gu = _extract_linear_tensors(layer_in, f"{mp}.gate_up_proj")
            if existing_gu:
                _emit_linear(
                    layer_out,
                    f"{mp}.gate_up_proj",
                    existing_gu,
                    in_features=h_dim,
                    target_bits=eff_mlp_bits,
                    group_size=group_size,
                    use_zp16=use_zp16,
                    use_bf12=False,
                    counters=counters,
                )
                fused_gate_up_layers += 1
            else:
                mg_sub = _extract_linear_tensors(layer_in, f"{mp}.gate_proj")
                mu_sub = _extract_linear_tensors(layer_in, f"{mp}.up_proj")
                fused_gu = _try_fuse_group([mg_sub, mu_sub], in_features=h_dim) if fuse_gate_up else None
                if fused_gu is not None:
                    _emit_linear(
                        layer_out,
                        f"{mp}.gate_up_proj",
                        fused_gu,
                        in_features=h_dim,
                        target_bits=eff_mlp_bits,
                        group_size=group_size,
                        use_zp16=use_zp16,
                        use_bf12=False,
                        counters=counters,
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
                                target_bits=eff_mlp_bits,
                                group_size=group_size,
                                use_zp16=use_zp16,
                                use_bf12=False,
                                counters=counters,
                            )

            md_sub = _extract_linear_tensors(layer_in, f"{mp}.down_proj")
            if md_sub:
                _emit_linear(
                    layer_out,
                    f"{mp}.down_proj",
                    md_sub,
                    in_features=inter,
                    target_bits=eff_mlp_bits,
                    group_size=group_size,
                    use_zp16=use_zp16,
                    use_bf12=False,
                    counters=counters,
                )

            rel_shard = f"layers/layer_{li:04d}.safetensors"
            if layer_out:
                mx.eval(layer_out)
                atomic_save_mlx(dst / rel_shard, layer_out)
                shards_rel.append(rel_shard)
            del layer_in, layer_out
            mx.clear_cache()

        # 2. Embeddings, final norm, and LM head (`embed_head.safetensors` + optional `hot_embed.bf16`).
        embed_head_out: dict[str, mx.array] = {}
        emb_sub = _extract_linear_tensors(reader.read_prefix("model.embed_tokens"), "model.embed_tokens")
        if emb_sub:
            emb_affine = _infer_affine_params(emb_sub, h_dim)
            if hot_embed and (emb_affine is None or "weight" in emb_sub):
                if emb_affine is not None:
                    e_bits, e_gs = emb_affine
                    emb_w = mx.dequantize(
                        emb_sub["weight"],
                        emb_sub["scales"],
                        emb_sub["biases"],
                        group_size=e_gs,
                        bits=e_bits,
                    ).astype(mx.bfloat16)
                else:
                    emb_w = emb_sub["weight"]
                hot_embed_meta = _write_hot_embed_bf16(dst / "hot_embed.bf16", emb_w)
                del emb_w
            else:
                for suf, arr in emb_sub.items():
                    embed_head_out[f"model.embed_tokens.{suf}"] = arr
        del emb_sub

        if reader.has_key("model.norm.weight"):
            embed_head_out["model.norm.weight"] = reader.read_key("model.norm.weight")

        if not cfg.tie_word_embeddings:
            head_sub = _extract_linear_tensors(reader.read_prefix("lm_head"), "lm_head")
            if head_sub:
                eff_head_mode = lm_head_mode.strip().lower()
                if eff_head_mode == "auto":
                    eff_head_mode = "cert5p1" if (h_dim % 64 == 0) else "keep"

                if eff_head_mode in ("cert4p1", "cert5p1"):
                    head_bits = 5 if eff_head_mode == "cert4p1" else 6
                    head_aff = _infer_affine_params(head_sub, h_dim)
                    if head_aff is not None:
                        h_b, h_g = head_aff
                        head_w = mx.dequantize(
                            head_sub["weight"],
                            head_sub["scales"],
                            head_sub["biases"],
                            group_size=h_g,
                            bits=h_b,
                        ).astype(mx.bfloat16)
                    else:
                        head_w = head_sub["weight"]
                    cert_t = encode_cert_affine_bitplanes(head_w, bits=head_bits, group_size=64)
                    del head_w
                    for k, v in cert_t.items():
                        embed_head_out[f"lm_head.{k}"] = v
                    lm_head_meta = {"mode": eff_head_mode, "bits": head_bits, "group_size": 64}
                elif eff_head_mode in ("q4", "q5", "q6", "q8", "affine"):
                    head_aff = _infer_affine_params(head_sub, h_dim)
                    if eff_head_mode == "affine" and head_aff is not None:
                        embed_head_out["lm_head.weight"] = head_sub["weight"]
                        embed_head_out["lm_head.scales"] = head_sub["scales"]
                        embed_head_out["lm_head.biases"] = head_sub["biases"]
                        lm_head_meta = {"mode": "affine", "bits": head_aff[0], "group_size": head_aff[1]}
                    else:
                        hb = 6 if eff_head_mode == "affine" else int(eff_head_mode[1:])
                        head_w = (
                            mx.dequantize(
                                head_sub["weight"],
                                head_sub["scales"],
                                head_sub["biases"],
                                group_size=head_aff[1],
                                bits=head_aff[0],
                            ).astype(mx.bfloat16)
                            if head_aff is not None
                            else head_sub["weight"].astype(mx.bfloat16)
                        )
                        wq, sc, bi = mx.quantize(head_w, group_size=64, bits=hb)
                        del head_w
                        embed_head_out["lm_head.weight"] = wq
                        embed_head_out["lm_head.scales"] = sc
                        embed_head_out["lm_head.biases"] = bi
                        lm_head_meta = {"mode": eff_head_mode, "bits": hb, "group_size": 64}
                elif eff_head_mode == "bf16":
                    head_aff = _infer_affine_params(head_sub, h_dim)
                    head_w = (
                        mx.dequantize(
                            head_sub["weight"],
                            head_sub["scales"],
                            head_sub["biases"],
                            group_size=head_aff[1],
                            bits=head_aff[0],
                        ).astype(mx.bfloat16)
                        if head_aff is not None
                        else head_sub["weight"].astype(mx.bfloat16)
                    )
                    embed_head_out["lm_head.weight"] = head_w
                    lm_head_meta = {"mode": "bf16", "bits": 16}
                else:
                    for suf, arr in head_sub.items():
                        embed_head_out[f"lm_head.{suf}"] = arr
                    lm_head_meta = {"mode": "keep"}
            del head_sub

        if embed_head_out:
            mx.eval(embed_head_out)
            atomic_save_mlx(dst / "embed_head.safetensors", embed_head_out)
            shards_rel.append("embed_head.safetensors")
        del embed_head_out
        mx.clear_cache()

    # 3. Optional DFlash-2 draft + shortlist repack.
    dflash_meta: dict[str, Any] = {"enabled": False}
    if drafter_src is not None:
        d_src = Path(drafter_src).expanduser().resolve()
        if not d_src.is_dir():
            raise FileNotFoundError(f"DFlash-2 drafter directory does not exist: {d_src}")
        dflash_meta = _repack_dflash2_companion(
            d_src,
            dst,
            vocab_size=cfg.vocab_size,
            shortlist_size=shortlist_size,
            use_zp16=use_zp16,
        )

    # 4. Copy tokenizer & config files + write atomic `lamq_glimmer_manifest.json`.
    for fname in _TOKENIZER_FILES:
        src_f = src / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst / fname)
    atomic_write_json(dst / "config.json", cfg.to_dict())

    manifest: dict[str, Any] = {
        "format": GLIMMER_BUNDLE_FORMAT,
        "version": 1,
        "recipe": eff_recipe,
        "language_only": bool(language_only),
        "has_stq": bool(counters["stq"] > 0 or eff_recipe == "stq"),
        "fused_qkvg_layers": fused_qkvg_layers,
        "fused_gate_up_layers": fused_gate_up_layers,
        "linear_counts": counters,
        "shards": shards_rel,
        "hot_embed": hot_embed_meta,
        "lm_head": lm_head_meta,
        "dflash2": dflash_meta,
        "config": cfg.to_dict(),
    }
    atomic_write_json(dst / GLIMMER_MANIFEST_FILE, manifest)
    return dst


__all__ = [
    "repack_glimmer",
]
