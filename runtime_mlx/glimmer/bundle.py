"""Bundle detection, metadata inspection, and hardware defaults for Muse Glimmer 1.5."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from .config import GlimmerConfig

GLIMMER_BUNDLE_FORMAT = "glimmer-lamq-1"
GLIMMER_HF_FORMAT = "muse_glimmer"
GLIMMER_MANIFEST_FILE = "lamq_glimmer_manifest.json"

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

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary compatible with `runtime_mlx.runtime.inspect_model`."""
        return asdict(self)


def _detect_hf_recipe(directory: Path, cfg_raw: dict[str, Any]) -> tuple[str, bool]:
    qcfg = cfg_raw.get("quantization") or cfg_raw.get("quantization_config")
    if isinstance(qcfg, dict):
        mode = str(qcfg.get("mode") or qcfg.get("quant_method") or "").lower()
        if "stq" in mode or "trellis" in mode or "tcq" in mode:
            return "stq", True
        bits = qcfg.get("bits")
        gs = qcfg.get("group_size")
        if bits is not None:
            return f"affine_q{bits}_g{gs or 64}", False
    # Probe safetensors index if present for LayerFit-TCQ / STQ markers.
    idx = _read_json_safe(directory / "model.safetensors.index.json")
    if idx and isinstance(idx.get("weight_map"), dict):
        keys = idx["weight_map"].keys()
        if any(
            k.endswith((".stq_codes", ".trellis_codes", ".pair1_codes", ".qcodes"))
            for k in keys
        ):
            return "stq", True
        if any(k.endswith(".scales") for k in keys):
            return "affine", False
    return "bf16", False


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
        has_stq = bool(manifest.get("has_stq") or recipe == "stq")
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
        )

    if is_hf_glimmer_dir(directory):
        cfg_raw = _read_json_safe(directory / "config.json") or {}
        cfg = GlimmerConfig.from_dict(cfg_raw)
        recipe, has_stq = _detect_hf_recipe(directory, cfg_raw)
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
            weight_recipe=recipe,
            has_hot_embed=False,
            has_dflash2=False,
            has_cert_head=False,
            has_stq=has_stq,
            separate_lm_head=not cfg.tie_word_embeddings,
            language_only=True,
            recommended_kv_mode=rec_kv,
            config=cfg.to_dict(),
            manifest=None,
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
    "GlimmerBundleInfo",
    "default_glimmer_kv_mode",
    "inspect_glimmer",
    "inspect_glimmer_dict",
    "is_glimmer_bundle",
    "is_glimmer_dir",
    "is_hf_glimmer_dir",
]
