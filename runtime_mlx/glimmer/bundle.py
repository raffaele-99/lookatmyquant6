"""Bundle detection, metadata inspection, clean-mmap verification, and hardware defaults for Muse Glimmer 1.5."""
from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from math import gcd, prod
from pathlib import Path
from typing import Any

from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ..common.safetensors_stream import ST_DTYPE_MAP, ST_STR_TO_MX, open_safetensors_header
from .config import GlimmerConfig, is_glimmer_vision_key, normalize_glimmer_module_path

GLIMMER_BUNDLE_FORMAT = "glimmer-lamq-1"
GLIMMER_HF_FORMAT = "muse_glimmer"
GLIMMER_MANIFEST_FILE = "lamq_glimmer_manifest.json"
GLIMMER_MMAP_LAYOUT_FORMAT = "aligned-safetensors-v1"
GLIMMER_HEADER_ALIGN = 16384
GLIMMER_TENSOR_ALIGN = 64

_HF_GLIMMER_MODEL_TYPES = frozenset(("muse_glimmer", "muse_glimmer_text"))
_HF_GLIMMER_ARCHITECTURES = frozenset((
    "MuseGlimmerForConditionalGeneration",
    "MuseGlimmerForCausalLM",
    "MuseGlimmerModel",
))


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _manifest_path(directory: Path) -> Path | None:
    primary = directory / GLIMMER_MANIFEST_FILE
    if primary.is_file():
        return primary
    alt = directory / "manifest.json"
    if alt.is_file():
        data = _read_json_safe(alt)
        if data is not None and data.get("format") == GLIMMER_BUNDLE_FORMAT:
            return alt
    return None


def is_glimmer_bundle(path: str | Path) -> bool:
    """Return True if `path` is a repacked `glimmer-lamq-1` directory."""
    directory = Path(path).expanduser()
    if not directory.is_dir():
        return False
    mp = _manifest_path(directory)
    if mp is None:
        return False
    data = _read_json_safe(mp)
    return data is not None and data.get("format") == GLIMMER_BUNDLE_FORMAT


def is_hf_glimmer_dir(path: str | Path) -> bool:
    """Return True if `path` is a Hugging Face / MLX `muse_glimmer` checkpoint directory."""
    directory = Path(path).expanduser()
    if not directory.is_dir() or is_glimmer_bundle(directory):
        return False
    cfg = _read_json_safe(directory / "config.json")
    if cfg is None:
        return False
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    mtype = str(text_cfg.get("model_type") or cfg.get("model_type") or "").strip().lower()
    if mtype in _HF_GLIMMER_MODEL_TYPES:
        return True
    archs = cfg.get("architectures") or []
    if isinstance(archs, list) and any(str(a) in _HF_GLIMMER_ARCHITECTURES for a in archs):
        return True
    return False


def is_glimmer_dir(path: str | Path) -> bool:
    """Return True if `path` is either a `glimmer-lamq-1` bundle or an HF/MLX `muse_glimmer` dir."""
    return is_glimmer_bundle(path) or is_hf_glimmer_dir(path)


def default_glimmer_kv_mode(*, ram_bytes: int | None = None) -> str:
    """Choose a hardware-aware global KV cache mode (`q4_0` on <=28 GiB Macs, `q8_0` above)."""
    total = apple_silicon_memory_bytes() if ram_bytes is None else int(ram_bytes)
    return "q4_0" if total <= HIGH_RAM_BYTES else "q8_0"


def _dir_weight_bytes(directory: Path) -> int:
    total = 0
    for fp in directory.rglob("*"):
        if not fp.is_file():
            continue
        if fp.suffix in (".safetensors", ".bf16", ".bin"):
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def is_clean_mmap_safetensors(path: str | Path, *, min_align: int = 8) -> bool:
    """Check the page boundary, contiguous tensor extents and weight alignment without reading any tensor data."""
    fp = Path(path)
    if not fp.is_file() or min_align <= 0:
        return False
    try:
        fh, hdr, dbase = open_safetensors_header(fp)
        fh.close()
        if dbase % GLIMMER_HEADER_ALIGN or dbase % min_align:
            return False
        spans = []
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            itemsize = ST_DTYPE_MAP[ST_STR_TO_MX[meta["dtype"]]][1]
            nbytes = prod(meta["shape"]) * itemsize
            if hi - lo != nbytes or nbytes < 0:
                return False
            # Short tail records, such as BF12 row pointers, need only their natural alignment.
            align = GLIMMER_TENSOR_ALIGN if nbytes % GLIMMER_TENSOR_ALIGN == 0 else gcd(nbytes, min_align)
            if nbytes and (dbase + lo) % align:
                return False
            spans.append((lo, hi))
        end = 0
        for lo, hi in sorted(spans):
            if lo != end:
                return False
            end = hi
        return bool(spans) and dbase + end == fp.stat().st_size
    except (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError, struct.error):
        return False


def _probe_safetensors_metadata(directory: Path, *, max_shards: int | None = None) -> dict[str, Any]:
    """Peek into safetensors headers (0 tensor bytes read) to detect STQ, fractional_q4, F16 scales/norms."""
    idx = _read_json_safe(directory / "model.safetensors.index.json")
    all_keys: list[str] = []
    shard_paths: list[Path] = []
    if idx and isinstance(idx.get("weight_map"), dict):
        wm = idx["weight_map"]
        all_keys = [k for k in wm if not is_glimmer_vision_key(k)]
        seen: set[str] = set()
        for k in all_keys:
            name = wm[k]
            if name not in seen:
                seen.add(name)
                p = directory / name
                if p.is_file():
                    shard_paths.append(p)
    else:
        shard_paths = sorted(directory.glob("*.safetensors"))

    stq_rates: set[int] = set()
    scale_dtypes: set[str] = set()
    norm_dtypes: set[str] = set()
    has_trellis = any(k.endswith(".trellis") for k in all_keys)
    has_legacy_stq = any(k.endswith((".stq_codes", ".trellis_codes", ".pair1_codes", ".qcodes")) for k in all_keys)
    has_fractional_q4 = any(k.endswith(".weight_packed") for k in all_keys)
    affine_modules = {normalize_glimmer_module_path(k.removesuffix(".scales")) for k in all_keys if k.endswith(".scales")}
    has_weight_codebooks = any(
        k.endswith(("predecessor_codebook.weight", "successor_codebook.weight")) for k in all_keys
    )
    has_bare_codebooks = any(
        k.endswith(("predecessor_codebook", "successor_codebook")) for k in all_keys
    )

    for sp in shard_paths[:max_shards]:
        try:
            fh, hdr, _ = open_safetensors_header(sp)
        except Exception:
            continue
        try:
            for k, meta in hdr.items():
                if k == "__metadata__" or not isinstance(meta, dict):
                    continue
                if is_glimmer_vision_key(k):
                    continue
                dt = str(meta.get("dtype", ""))
                shape = meta.get("shape") or []
                if k.endswith(".trellis"):
                    has_trellis = True
                    if isinstance(shape, list) and len(shape) == 4 and int(shape[2]) == 2:
                        stq_rates.add(2 * int(shape[3]))
                elif k.endswith((".stq_codes", ".trellis_codes", ".pair1_codes", ".qcodes")):
                    has_legacy_stq = True
                elif k.endswith(".weight_packed"):
                    has_fractional_q4 = True
                elif k.endswith((".weight_scale", ".weight_offset")):
                    has_fractional_q4 = True
                    if dt:
                        scale_dtypes.add(dt)
                elif k.endswith((".scales", ".biases")):
                    affine_modules.add(normalize_glimmer_module_path(k.rsplit(".", 1)[0]))
                    if dt:
                        scale_dtypes.add(dt)
                elif k.endswith((".suh", ".svh")):
                    if dt:
                        scale_dtypes.add(dt)
                elif "layernorm.weight" in k or k.endswith(".norm.weight") or k == "norm.weight":
                    if dt:
                        norm_dtypes.add(dt)
                elif k.endswith(("predecessor_codebook.weight", "successor_codebook.weight")):
                    has_weight_codebooks = True
                elif k.endswith(("predecessor_codebook", "successor_codebook")):
                    has_bare_codebooks = True
        finally:
            fh.close()

    return {
        "has_trellis": has_trellis,
        "has_legacy_stq": has_legacy_stq,
        "has_fractional_q4": has_fractional_q4,
        "has_scales": bool(affine_modules),
        "affine_modules": affine_modules,
        "stq_rates": tuple(sorted(stq_rates)),
        "scale_dtype": (next(iter(scale_dtypes)) if len(scale_dtypes) == 1 else (",".join(sorted(scale_dtypes)) or None)),
        "norm_dtype": (next(iter(norm_dtypes)) if len(norm_dtypes) == 1 else (",".join(sorted(norm_dtypes)) or None)),
        "codebook_style": "weight_suffix" if has_weight_codebooks else ("bare" if has_bare_codebooks else None),
    }


def _extract_quant_bits_and_groups(
    cfg: GlimmerConfig, affine_modules: set[str]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Include inherited defaults on text modules, but ignore unused defaults and vision overrides."""
    qcfg = cfg.quantization or {}
    modules = {
        k for k, v in qcfg.items()
        if isinstance(v, dict) and ("bits" in v or "group_size" in v) and not is_glimmer_vision_key(k)
    }
    modules.update(affine_modules)
    if not affine_modules:
        # Configuration-only inspection has no index to identify modules using the default.
        modules.add("")
    params = {cfg.affine_quant_for(k) for k in modules}
    params.discard(None)
    return tuple(sorted({p[0] for p in params})), tuple(sorted({p[1] for p in params}))


def detect_dflash2_format(path: str | Path) -> dict[str, Any]:
    """Inspect a DFlash-2 drafter directory (Meta `INT4-assistant`, 4-bit MLX, 3-bit STQ, or BF16)."""
    directory = Path(path).expanduser()
    cfg_raw = _read_json_safe(directory / "config.json") or {}
    qcfg = cfg_raw.get("quantization") or cfg_raw.get("quantization_config") or {}
    tr_cfg = cfg_raw.get("trellis") if isinstance(cfg_raw.get("trellis"), dict) else {}
    probe = _probe_safetensors_metadata(directory)

    qmethod = str(qcfg.get("quant_method") or qcfg.get("mode") or "").strip().lower()
    trellis_rates = tuple(
        sorted(set(int(v) for v in tr_cfg.values() if isinstance(v, (int, float))) | set(probe["stq_rates"]))
    )

    if tr_cfg or probe["has_trellis"] or probe["has_legacy_stq"] or any(tok in qmethod for tok in ("stq", "trellis", "tcq")):
        fmt = "stq"
        bits: float | int = (trellis_rates[0] / 16.0) if len(trellis_rates) == 1 else (
            min(trellis_rates) / 16.0 if trellis_rates else 3.0
        )
        gs = 128
    elif qmethod == "fractional_q4" or probe["has_fractional_q4"]:
        fmt = "fractional_q4"
        bits = int(qcfg.get("bits", 4))
        gs = int(qcfg.get("group_size", 256))
    elif probe["has_scales"] or (isinstance(qcfg, dict) and qcfg.get("bits") is not None):
        fmt = "affine"
        bits = int(qcfg.get("bits", 4))
        gs = int(qcfg.get("group_size", 64))
    else:
        fmt = "bf16"
        bits = 16
        gs = 0

    return {
        "format": fmt,
        "bits": bits,
        "group_size": gs,
        "stq_rates": list(trellis_rates),
        "scale_dtype": probe["scale_dtype"],
        "norm_dtype": probe["norm_dtype"],
        "codebook_style": probe["codebook_style"],
    }


@dataclass(frozen=True)
class GlimmerBundleInfo:
    """Structured metadata for a `glimmer-lamq-1` bundle or HF `muse_glimmer` checkpoint."""

    path: str
    format: str
    manifest_format: str | None
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_sliding_layers: int
    num_global_layers: int
    vocab_size: int
    sliding_window: int
    max_position_embeddings: int
    packed_bytes: int
    weight_recipe: str
    has_hot_embed: bool
    has_dflash2: bool
    has_cert_head: bool
    has_stq: bool
    separate_lm_head: bool
    language_only: bool
    recommended_kv_mode: str
    config: dict[str, Any]
    manifest: dict[str, Any] | None = None
    stq_rates: tuple[int, ...] = ()
    quant_bits: tuple[int, ...] = ()
    quant_group_sizes: tuple[int, ...] = ()
    scale_dtype: str | None = None
    norm_dtype: str | None = None
    clean_mmap: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary compatible with `runtime_mlx.runtime.inspect_model`."""
        return asdict(self)


def _detect_hf_recipe(directory: Path, cfg: GlimmerConfig) -> dict[str, Any]:
    """Detect HF/MLX recipe across LayerFit-TCQ/mixed STQ, precisit mixed affine, smartypantsnet F16, and fractional_q4."""
    probe = _probe_safetensors_metadata(directory)
    qcfg = cfg.quantization
    trellis_rates = tuple(sorted(set(cfg.trellis_rates()) | set(probe["stq_rates"])))

    # LayerFit stores affine embedding defaults alongside the text trellis map.
    if cfg.has_trellis or probe["has_trellis"] or probe["has_legacy_stq"]:
        return {
            "recipe": "stq",
            "has_stq": True,
            "stq_rates": trellis_rates,
            "quant_bits": (),
            "quant_group_sizes": (128,),
            "scale_dtype": probe["scale_dtype"],
            "norm_dtype": probe["norm_dtype"],
        }

    if isinstance(qcfg, dict):
        mode = str(qcfg.get("mode") or qcfg.get("quant_method") or "").strip().lower()
        if any(tok in mode for tok in ("stq", "trellis", "tcq")):
            return {
                "recipe": "stq",
                "has_stq": True,
                "stq_rates": trellis_rates,
                "quant_bits": (),
                "quant_group_sizes": (128,),
                "scale_dtype": probe["scale_dtype"],
                "norm_dtype": probe["norm_dtype"],
            }
        if mode == "fractional_q4" or probe["has_fractional_q4"]:
            bits = int(qcfg.get("bits", 4))
            gs = int(qcfg.get("group_size", 256))
            return {
                "recipe": f"fractional_q{bits}_g{gs}",
                "has_stq": False,
                "stq_rates": (),
                "quant_bits": (bits,),
                "quant_group_sizes": (gs,),
                "scale_dtype": probe["scale_dtype"] or "F16",
                "norm_dtype": probe["norm_dtype"],
            }

        bits_tuple, gs_tuple = _extract_quant_bits_and_groups(cfg, probe["affine_modules"])
        if bits_tuple:
            if len(bits_tuple) > 1 or len(gs_tuple) > 1:
                recipe = "affine_mixed"
            else:
                recipe = f"affine_q{bits_tuple[0]}_g{gs_tuple[0] if gs_tuple else 64}"
            return {
                "recipe": recipe,
                "has_stq": False,
                "stq_rates": (),
                "quant_bits": bits_tuple,
                "quant_group_sizes": gs_tuple or (64,),
                "scale_dtype": probe["scale_dtype"],
                "norm_dtype": probe["norm_dtype"],
            }

    if probe["has_fractional_q4"]:
        return {
            "recipe": "fractional_q4_g256",
            "has_stq": False,
            "stq_rates": (),
            "quant_bits": (4,),
            "quant_group_sizes": (256,),
            "scale_dtype": probe["scale_dtype"] or "F16",
            "norm_dtype": probe["norm_dtype"],
        }
    if probe["has_scales"]:
        return {
            "recipe": "affine",
            "has_stq": False,
            "stq_rates": (),
            "quant_bits": (),
            "quant_group_sizes": (),
            "scale_dtype": probe["scale_dtype"],
            "norm_dtype": probe["norm_dtype"],
        }
    return {
        "recipe": "bf16",
        "has_stq": False,
        "stq_rates": (),
        "quant_bits": (),
        "quant_group_sizes": (),
        "scale_dtype": probe["scale_dtype"],
        "norm_dtype": probe["norm_dtype"],
    }


def inspect_glimmer(path_or_repo: str | Path) -> GlimmerBundleInfo | None:
    """Inspect a local `glimmer-lamq-1` bundle or HF `muse_glimmer` directory without loading GPU weights."""
    directory = Path(path_or_repo).expanduser()
    if not directory.is_dir():
        return None

    rec_kv = default_glimmer_kv_mode()

    if is_glimmer_bundle(directory):
        mp = _manifest_path(directory)
        assert mp is not None
        manifest = _read_json_safe(mp) or {}
        cfg = GlimmerConfig.from_path(directory)
        recipe = str(manifest.get("recipe") or "affine")
        hot_info = manifest.get("hot_embed")
        has_hot = bool(isinstance(hot_info, dict) and (directory / str(hot_info.get("file", ""))).is_file())
        dflash_info = manifest.get("dflash2")
        has_dflash = bool(isinstance(dflash_info, dict) and dflash_info.get("enabled"))
        lm_head_info = manifest.get("lm_head") or {}
        lm_mode = str(lm_head_info.get("mode") or "")
        has_cert = lm_mode in ("cert4p1", "cert5p1")
        has_stq = bool(manifest.get("has_stq") or recipe == "stq" or cfg.has_trellis)
        stq_rates = tuple(int(x) for x in (manifest.get("stq_rates") or cfg.trellis_rates()))
        quant_bits = tuple(int(x) for x in (manifest.get("quant_bits") or ()))
        quant_gs = tuple(int(x) for x in (manifest.get("quant_group_sizes") or ()))
        mmap_info = manifest.get("mmap_layout") or {}
        files = list(manifest.get("shards") or ())
        if has_dflash:
            files.extend(dflash_info[k] for k in ("weights_file", "shortlist_file") if dflash_info.get(k))
        clean_mmap = bool(files and mmap_info.get("map_readonly_compatible")) and all(
            is_clean_mmap_safetensors(directory / name) for name in files
        )
        return GlimmerBundleInfo(
            path=str(directory),
            format=GLIMMER_BUNDLE_FORMAT,
            manifest_format=GLIMMER_BUNDLE_FORMAT,
            model_type=cfg.model_type,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_sliding_layers=cfg.num_sliding_layers,
            num_global_layers=cfg.num_global_layers,
            vocab_size=cfg.vocab_size,
            sliding_window=cfg.sliding_window,
            max_position_embeddings=cfg.max_position_embeddings,
            packed_bytes=_dir_weight_bytes(directory),
            weight_recipe=recipe,
            has_hot_embed=has_hot,
            has_dflash2=has_dflash,
            has_cert_head=has_cert,
            has_stq=has_stq,
            separate_lm_head=not cfg.tie_word_embeddings,
            language_only=bool(manifest.get("language_only", True)),
            recommended_kv_mode=rec_kv,
            config=cfg.to_dict(),
            manifest=manifest,
            stq_rates=stq_rates,
            quant_bits=quant_bits,
            quant_group_sizes=quant_gs,
            scale_dtype=manifest.get("scale_dtype"),
            norm_dtype=manifest.get("norm_dtype"),
            clean_mmap=clean_mmap,
        )

    if is_hf_glimmer_dir(directory):
        cfg_raw = _read_json_safe(directory / "config.json") or {}
        cfg = GlimmerConfig.from_dict(cfg_raw)
        det = _detect_hf_recipe(directory, cfg)
        return GlimmerBundleInfo(
            path=str(directory),
            format=GLIMMER_HF_FORMAT,
            manifest_format=None,
            model_type=cfg.model_type,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_sliding_layers=cfg.num_sliding_layers,
            num_global_layers=cfg.num_global_layers,
            vocab_size=cfg.vocab_size,
            sliding_window=cfg.sliding_window,
            max_position_embeddings=cfg.max_position_embeddings,
            packed_bytes=_dir_weight_bytes(directory),
            weight_recipe=str(det["recipe"]),
            has_hot_embed=False,
            has_dflash2=False,
            has_cert_head=False,
            has_stq=bool(det["has_stq"]),
            separate_lm_head=not cfg.tie_word_embeddings,
            language_only=True,
            recommended_kv_mode=rec_kv,
            config=cfg.to_dict(),
            manifest=None,
            stq_rates=tuple(det["stq_rates"]),
            quant_bits=tuple(det["quant_bits"]),
            quant_group_sizes=tuple(det["quant_group_sizes"]),
            scale_dtype=det["scale_dtype"],
            norm_dtype=det["norm_dtype"],
            clean_mmap=False,
        )

    return None


def inspect_glimmer_dict(path_or_repo: str | Path) -> dict[str, Any] | None:
    """Dictionary wrapper around `inspect_glimmer` for `runtime_mlx.runtime.inspect_model`."""
    info = inspect_glimmer(path_or_repo)
    return info.to_dict() if info is not None else None


__all__ = [
    "GLIMMER_BUNDLE_FORMAT",
    "GLIMMER_HF_FORMAT",
    "GLIMMER_MANIFEST_FILE",
    "GLIMMER_MMAP_LAYOUT_FORMAT",
    "GlimmerBundleInfo",
    "default_glimmer_kv_mode",
    "detect_dflash2_format",
    "inspect_glimmer",
    "inspect_glimmer_dict",
    "is_clean_mmap_safetensors",
    "is_glimmer_bundle",
    "is_glimmer_dir",
    "is_hf_glimmer_dir",
]
