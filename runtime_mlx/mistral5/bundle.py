"""Resolve Mistral 5 Nano manifests, weight snapshots, hardware presets, and optional companions."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..common.downloads import download_unavailable, resolve_with_hub_cache
from ..common.metal_ops import apple_silicon_memory_bytes
from . import FORMATS, MAC_PRESET, PRESETS, VARIANTS

REPO_PREFIX = "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-"
MTP_REPO = REPO_PREFIX + "mtp"
VISION_REPO = REPO_PREFIX + "vision"
AUTO_PRESETS = ("auto", *PRESETS)


def add_args(parser):
    """Register Mistral 5 Nano residency, MTP variant, and min-p CLI options."""
    parser.add_argument(
        "--preset",
        choices=AUTO_PRESETS,
        default="auto",
        help="Mistral 5 Nano expert residency preset (auto selects from Mac unified memory)",
    )
    parser.add_argument(
        "--cache-gb",
        type=float,
        default=None,
        help="Mistral 5 Nano MLX expert LRU cache in decimal GB, overriding --preset",
    )
    parser.add_argument(
        "--mtp-variant",
        choices=VARIANTS,
        default=VARIANTS[0],
        help="Mistral 5 Nano three-step draft companion (default mtp_rtr2)",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=None,
        help="sampling min-p cutoff relative to the most likely token (default: model-specific, 0.005 for Mistral 5 Nano)",
    )


def default_nano_preset(meta: dict | None = None, *, ram_bytes: int | None = None) -> str:
    """Choose a hardware-aware Mistral 5 Nano residency preset for the current Mac."""
    total_bytes = apple_silicon_memory_bytes() if ram_bytes is None else int(ram_bytes)
    ram_gb = total_bytes / float(1 << 30)
    resident_bytes = 0
    if isinstance(meta, dict):
        all_info = (meta.get("presets") or {}).get("all") or {}
        resident_bytes = int(all_info.get("resident_bytes") or 0)
        if not resident_bytes:
            expert_bytes = int(meta.get("expert_bytes") or 0)
            spine_bytes = int((meta.get("spine") or {}).get("bytes") or 0)
            resident_bytes = expert_bytes + spine_bytes
    # Keep ~8 GiB headroom for OS, KV cache, MTP, and Metal scratch when going resident.
    if resident_bytes > 0 and total_bytes >= resident_bytes + (8 << 30):
        return "all"
    if resident_bytes == 0 and ram_gb >= 36.0:
        return "all"
    if ram_gb >= 22.0:
        return MAC_PRESET
    if ram_gb >= 15.0:
        return "16gb"
    return "12gb"


def _download(repo, *, revision=None, allow_patterns=None):
    from huggingface_hub import snapshot_download

    return resolve_with_hub_cache(
        repo,
        lambda source: Path(
            snapshot_download(
                repo_id=source,
                revision=revision,
                allow_patterns=allow_patterns,
                ignore_patterns=["README.md", ".gitattributes"],
            )
        ),
        revision=revision,
        allow_patterns=allow_patterns,
    )


def is_nano(path) -> bool:
    """Return True if `path` contains a Mistral 5 Nano text checkpoint manifest."""
    manifest = Path(path) / "manifest.json"
    if not manifest.is_file():
        return False
    data = json.loads(manifest.read_bytes())
    return data.get("format") in FORMATS and "variants" not in data


def resolve_nano(source, revision=None):
    """Probe arbitrary Hub IDs by manifest without pulling another family's weights."""
    path = Path(source).expanduser()
    if path.exists():
        if not is_nano(path):
            return None
        if revision:
            raise ValueError("a revision applies only to a Hub repository")
        return path
    name = str(source)
    if name.count("/") != 1 or name.startswith((".", "/", "~")):
        return None
    if not name.lower().startswith(REPO_PREFIX.lower()):
        probe = _download(name, revision=revision, allow_patterns=["manifest.json"])
        if not is_nano(probe):
            return None
    path = _download(name, revision=revision)
    if not is_nano(path):
        raise ValueError(
            "expected a Nano text model, pass companions with --drafter or --vision"
        )
    return path


def _variant_path(source, variant, filename):
    path = Path(source).expanduser()
    if not path.exists():
        if str(source).count("/") != 1 or str(source).startswith((".", "/", "~")):
            raise FileNotFoundError(f"missing companion {source}")
        path = _download(str(source), allow_patterns=["manifest.json", f"{variant}/*"])
        manifest = path / "manifest.json"
        if (
            not (path / variant / filename).is_file()
            and manifest.is_file()
            and "variants" not in json.loads(manifest.read_bytes())
        ):
            files = ["manifest.json", filename]
            if filename == "dense.safetensors":
                files.extend(["experts.bin", "codebooks.pt"])
            path = _download(str(source), revision=path.name, allow_patterns=files)
    for candidate in (path / variant, path):
        if (candidate / filename).is_file() and (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"cannot find {variant} under {path}")


def resolve_mtp(source, variant=VARIANTS[0], *, optional: bool = False):
    """Resolve a Mistral 5 Nano MTP companion directory, returning None when disabled or unavailable if optional."""
    if source in (None, False, "none"):
        return None
    if variant not in VARIANTS:
        raise ValueError(f"unknown draft variant {variant}")
    try:
        path = _variant_path(
            MTP_REPO if source in ("auto", "mtp") else source, variant, "dense.safetensors"
        )
    except Exception as exc:
        if optional and (isinstance(exc, FileNotFoundError) or download_unavailable(exc)):
            return None
        raise
    rate = json.loads((path / "manifest.json").read_bytes())["experts"]["rate"]
    if rate != ("rtr2" if variant == "mtp_rtr2" else "mxfp4"):
        raise ValueError(f"draft rate {rate} does not match {variant}")
    return path


def resolve_vision(source):
    """Resolve a Mistral 5 Nano Pixtral vision companion directory."""
    from ..vision_common import DEFAULT_VISION_VARIANT, VISION_VARIANTS

    name = str(source)
    variant = DEFAULT_VISION_VARIANT
    if name == "auto" or name in VISION_VARIANTS:
        variant = variant if name == "auto" else name
        name = VISION_REPO
    elif ":" in name:
        name, variant = name.rsplit(":", 1)
        if variant not in VISION_VARIANTS:
            raise ValueError("unknown Pixtral variant")
    return _variant_path(name, variant, "vision.safetensors")


def inspect_nano(path_or_repo) -> dict | None:
    """Inspect a local Mistral 5 Nano checkpoint without loading GPU weights."""
    path = Path(path_or_repo).expanduser()
    if not path.is_dir() or not is_nano(path):
        return None
    meta = json.loads((path / "manifest.json").read_bytes())
    params = json.loads((path / "params.json").read_bytes()) if (path / "params.json").is_file() else {}
    return {
        "path": str(path),
        "format": meta.get("format"),
        "manifest_format": meta.get("format"),
        "model_type": "nemochonk",
        "dim": params.get("dim"),
        "hidden_size": params.get("dim"),
        "num_hidden_layers": params.get("n_layers"),
        "vocab_size": params.get("vocab_size"),
        "max_position_embeddings": params.get("max_position_embeddings"),
        "n_routed_experts": (params.get("moe") or {}).get("num_experts"),
        "num_experts_per_tok": (params.get("moe") or {}).get("num_experts_per_tok"),
        "presets": sorted((meta.get("presets") or {}).keys()),
        "recommended_preset": default_nano_preset(meta),
        "separate_lm_head": True,
    }


def load_model(path, args):
    """Validate CLI arguments and load a Mistral 5 Nano MLX runtime."""
    from .model import load_tier

    root = Path(path)
    meta = json.loads((root / "manifest.json").read_bytes())
    cache_gb = getattr(args, "cache_gb", None)
    if cache_gb is not None and (not math.isfinite(cache_gb) or cache_gb < 0):
        raise ValueError("--cache-gb must be finite and nonnegative")
    draft_steps = getattr(args, "draft_block_size", None)
    drafter_arg = getattr(args, "drafter", None)
    if draft_steps is not None and drafter_arg in (False, "none"):
        raise ValueError("--draft-steps requires enabled drafting for Nano")
    if draft_steps is not None and (type(draft_steps) is not int or not 1 <= draft_steps <= 6):
        raise ValueError("Nano --draft-steps must be an integer between 1 and 6")
    if getattr(args, "swift", False):
        raise ValueError("--swift requires a whole packed Qwen4 model")
    if getattr(args, "global_kv", None) or getattr(args, "codec", "full") != "full":
        raise ValueError("Nano uses native FP8 KV cache and does not support --global-kv or --codec")
    top_p = getattr(args, "top_p", 0.95)
    top_k = getattr(args, "top_k", 0)
    min_p = getattr(args, "min_p", 0.005)
    temp = getattr(args, "temp", 0.0)
    max_tokens = getattr(args, "max_tokens", None)
    if not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("--top-p must be in (0, 1] and --top-k must be nonnegative")
    if not 0 <= min_p <= 1 or not 0 <= temp <= 2 or (max_tokens is not None and max_tokens <= 0):
        raise ValueError("invalid sampling defaults or completion length")
    prefill_chunk = getattr(args, "prefill_chunk", None)
    if prefill_chunk is not None and prefill_chunk < -1:
        raise ValueError("invalid prefill chunk size")

    preset = getattr(args, "preset", "auto") or "auto"
    if preset == "auto":
        preset = default_nano_preset(meta)

    variant = getattr(args, "mtp_variant", VARIANTS[0]) or VARIANTS[0]
    if drafter_arg in VARIANTS:
        variant = drafter_arg
    if drafter_arg is None:
        # Auto-load local/sibling MTP companion when present without forcing offline failures.
        sibling = root / (meta.get("companions") or {}).get("mtp", "mtp/manifest.json")
        if (sibling.parent / variant / "dense.safetensors").is_file():
            draft = sibling.parent / variant
        else:
            draft = resolve_mtp("auto", variant, optional=True)
    elif drafter_arg in (False, "none"):
        draft = None
    else:
        draft = resolve_mtp("auto" if drafter_arg in VARIANTS else drafter_arg, variant)

    vision = getattr(args, "vision", None)
    if not vision and getattr(args, "image", None):
        vision = "auto"
    mode = getattr(args, "vision_mode", "auto")
    if vision and mode == "cpu":
        raise ValueError("vision mode cpu is unavailable for Mistral 5 Nano on MLX")

    options = {
        "preset": preset,
        "mtp": draft,
        "vision": resolve_vision(vision) if vision else None,
        "vision_mode": "offload" if mode == "auto" else mode,
    }
    if cache_gb is not None:
        options["cache_gb"] = cache_gb
    return load_tier(root, **options)
