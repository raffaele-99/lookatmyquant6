"""High-level Apple Silicon MLX runtime API for LookAtMyQuant models.

Supports all packed formats (`opgraph-packed-1` via `artifact.json`, including
Qwen3.5-4B and Qwen3.8-27B with or without a DSpine drafter, `inkling2-packed`
via `manifest.json` for Inkling-2-Mini 3.9GB–12.8GB with or without a 4-bit
DSpark drafter, `turbo4-packed-1` via `manifest.json` for 4-bit speculative
Qwen3.5-4B Turbo4, and `lamq.json` exports such as Gemma 4 E2B) from either a
local directory or a Hugging Face repository ID.

Drop-in `mlx_lm` integration:

    from runtime_mlx import load
    from mlx_lm import generate

    model, tokenizer = load("shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB")

Unified runtime with optional speculative decoding and streaming:

    from runtime_mlx import Runtime

    rt = Runtime.load(
        "shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB",
        drafter="shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB-drafter",
    )
    for chunk in rt.stream("What is 17 times 23? Show the steps.", max_tokens=200):
        print(chunk.text, end="", flush=True)
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Chunk:
    """One incremental piece of generated output."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


@dataclass
class GenerationResult:
    """Complete output and timing summary from a single generation call."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    finish_reason: str | None
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


def resolve_path(path_or_repo: str | Path) -> Path:
    """Return a local directory for a filesystem path or Hugging Face repo ID."""
    path = Path(path_or_repo).expanduser()
    if path.exists():
        return path
    spec = str(path_or_repo)
    if spec.count("/") == 1 and not spec.startswith((".", "/", "~")):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=spec))
    raise FileNotFoundError(f"model path does not exist: {path_or_repo}")


GLIMMER_BUNDLE_FORMAT = "glimmer-lamq-1"
GLIMMER_HF_FORMAT = "muse_glimmer"
GLIMMER_MANIFEST_FILE = "lamq_glimmer_manifest.json"
GLIMMER_FORMATS: tuple[str, ...] = (GLIMMER_BUNDLE_FORMAT, GLIMMER_HF_FORMAT)


def _is_hf_glimmer_dir(directory: Path) -> bool:
    """Return True if `directory` contains a Hugging Face or MLX `muse_glimmer` checkpoint."""
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(cfg, dict):
        return False
    mtype = str(cfg.get("model_type") or "").strip().lower()
    text_cfg = cfg.get("text_config")
    text_mtype = str(text_cfg.get("model_type") or "").strip().lower() if isinstance(text_cfg, dict) else ""
    if mtype != GLIMMER_HF_FORMAT and text_mtype != GLIMMER_HF_FORMAT:
        return False
    return (
        (directory / "model.safetensors").is_file()
        or (directory / "model.safetensors.index.json").is_file()
        or any(directory.glob("*.safetensors"))
    )


def _inspect_glimmer_fallback(directory: Path, fmt: str) -> dict[str, Any]:
    """Build lightweight Muse Glimmer 1.5 metadata when `runtime_mlx.glimmer` is unavailable."""
    manifest: dict[str, Any] = {}
    for fname in (GLIMMER_MANIFEST_FILE, "manifest.json"):
        mpath = directory / fname
        if mpath.is_file():
            try:
                raw = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    manifest = raw
                    break
            except (OSError, ValueError, TypeError):
                pass
    cfg: dict[str, Any] = {}
    cfg_path = directory / "config.json"
    if cfg_path.is_file():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                cfg = raw_cfg
        except (OSError, ValueError, TypeError):
            pass
    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
    packed_bytes = sum(
        f.stat().st_size
        for f in directory.iterdir()
        if f.is_file() and f.name != "README.md"
    )
    info: dict[str, Any] = {
        "path": str(directory),
        "format": fmt,
        "architectures": cfg.get("architectures"),
        "model_type": text_cfg.get("model_type") or cfg.get("model_type") or GLIMMER_HF_FORMAT,
        "hidden_size": text_cfg.get("hidden_size") or manifest.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers") or manifest.get("num_hidden_layers"),
        "vocab_size": text_cfg.get("vocab_size") or manifest.get("vocab_size"),
        "packed_bytes": packed_bytes,
        "separate_lm_head": text_cfg.get("tie_word_embeddings") is not True,
    }
    if manifest:
        info["manifest_format"] = manifest.get("format", fmt)
        if "recipe" in manifest:
            info["recipe"] = manifest["recipe"]
        if "drafter_path" in manifest:
            info["drafter_path"] = manifest["drafter_path"]
    return info


def _inspect_glimmer_path(path_or_repo: str | Path, *, local_fmt: str | None = None) -> dict[str, Any] | None:
    """Lazily call `runtime_mlx.glimmer.bundle.inspect_glimmer_dict` without eager package imports."""
    try:
        from .glimmer.bundle import inspect_glimmer_dict

        res = inspect_glimmer_dict(path_or_repo)
        if isinstance(res, dict):
            return res
    except ModuleNotFoundError:
        pass
    except ImportError:
        try:
            from .glimmer.bundle import inspect_glimmer

            res_obj = inspect_glimmer(path_or_repo)
            if res_obj is not None:
                return res_obj.to_dict() if hasattr(res_obj, "to_dict") else dict(res_obj)
        except ImportError:
            pass
    if local_fmt is not None:
        return _inspect_glimmer_fallback(Path(path_or_repo), local_fmt)
    return None


def detect_format(path: str | Path) -> str:
    """Identify the quantization layout inside a local model directory."""
    directory = Path(path)
    if (directory / GLIMMER_MANIFEST_FILE).is_file():
        manifest = json.loads((directory / GLIMMER_MANIFEST_FILE).read_text(encoding="utf-8"))
        mfmt = str(manifest.get("format", GLIMMER_BUNDLE_FORMAT))
        if mfmt.startswith("glimmer-lamq"):
            return GLIMMER_BUNDLE_FORMAT
    if (directory / "artifact.json").exists():
        return "opgraph-packed-1"
    if (directory / "manifest.json").exists():
        manifest = json.loads((directory / "manifest.json").read_text())
        mfmt = str(manifest.get("format", ""))
        if mfmt.startswith("glimmer-lamq"):
            return GLIMMER_BUNDLE_FORMAT
        if mfmt.startswith("inkling2-packed"):
            return "inkling2-packed"
        if mfmt.startswith("turbo4-packed"):
            return "turbo4-packed-1"
        if mfmt.startswith("qwen4-packed"):
            return "qwen4-packed-1"
        if mfmt in ("qwen4-vision-1", "qwen4-mtp-1", "qwen4-drafter-nvfp4r-1"):
            return mfmt
        if mfmt in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
            if "variants" in manifest:
                raise ValueError("Pass the packed Mistral 5 Nano text model and pass companions with --drafter or --vision")
            return mfmt
    if (directory / "lamq.json").exists():
        return "lamq"
    if (directory / "neutrino-2-mac.weights").is_file():
        return "fermion-neutrino2"
    if _is_hf_glimmer_dir(directory):
        return GLIMMER_HF_FORMAT
    from .common.mlx_lm_adapter import MLX_LM_FORMAT, is_mlx_lm_checkpoint

    if is_mlx_lm_checkpoint(directory):
        return MLX_LM_FORMAT
    raise FileNotFoundError(
        f"no artifact.json, lamq_glimmer_manifest.json, manifest.json (inkling2-packed, turbo4-packed-1, "
        f"qwen4-packed-1, mistral5-nano-lamq-*, or glimmer-lamq-1), lamq.json, or MLX config.json found in {directory}"
    )


def inspect_model(path_or_repo: str | Path) -> dict[str, Any]:
    """Read model metadata without loading weights into GPU memory."""
    local_candidate = Path(path_or_repo).expanduser()
    if local_candidate.is_dir():
        try:
            local_fmt = detect_format(local_candidate)
        except (FileNotFoundError, ValueError):
            local_fmt = None
        if local_fmt in GLIMMER_FORMATS:
            info_gl = _inspect_glimmer_path(local_candidate, local_fmt=local_fmt)
            assert info_gl is not None
            return info_gl

    from .catalog import is_glimmer_model

    if is_glimmer_model(str(path_or_repo)):
        remote_gl = _inspect_glimmer_path(path_or_repo)
        if remote_gl is not None:
            return remote_gl

    from .mistral5 import FORMATS as NANO_FORMATS
    from .mistral5.bundle import inspect_nano
    from .qwen4.inspection import inspect_qwen4

    nano = inspect_nano(path_or_repo)
    if nano is not None:
        return nano
    qwen4 = inspect_qwen4(path_or_repo)
    if qwen4 is not None:
        # Keep the Python dispatch family stable. manifest_format names the exact layout.
        if qwen4["format"].startswith("qwen4-packed"):
            return {**qwen4, "format": "qwen4-packed-1"}
        return qwen4
    directory = resolve_path(path_or_repo)
    fmt = detect_format(directory)
    if fmt in GLIMMER_FORMATS:
        info_gl = _inspect_glimmer_path(directory, local_fmt=fmt)
        assert info_gl is not None
        return info_gl
    if fmt in NANO_FORMATS:
        info_nano = inspect_nano(directory)
        assert info_nano is not None
        return info_nano
    config = json.loads((directory / "config.json").read_text())
    text_cfg = config.get("text_config", config)
    info: dict[str, Any] = {
        "path": str(directory),
        "format": fmt,
        "architectures": config.get("architectures"),
        "model_type": text_cfg.get("model_type") or config.get("model_type"),
        "hidden_size": text_cfg.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "vocab_size": text_cfg.get("vocab_size"),
    }
    if fmt == "opgraph-packed-1":
        manifest = json.loads((directory / "artifact.json").read_text())
        matrices = manifest.get("matrices", {})
        info["packed_bytes"] = manifest.get("blob_bytes")
        info["matrices"] = len(matrices)
        info["separate_lm_head"] = any(
            name.endswith("lm_head.weight") for name in matrices
        )
    elif fmt == "inkling2-packed":
        manifest = json.loads((directory / "manifest.json").read_text())
        info["manifest_format"] = manifest.get("format")
        info["packed_bytes"] = sum(
            f.stat().st_size
            for f in directory.iterdir()
            if f.is_file() and f.name != "README.md"
        )
        info["packed_text_gb"] = manifest.get("packed_text_gb")
        info["n_routed_experts"] = text_cfg.get("n_routed_experts")
        info["loop_passes"] = text_cfg.get("loop_config", {}).get("num_passes")
        info["steering_tensors"] = manifest.get("steering_tensors")
        info["luts"] = manifest.get("luts")
        info["separate_lm_head"] = True
        if (directory / "split.json").exists():
            sp = json.loads((directory / "split.json").read_text())
            info["split_format"] = sp.get("format")
            info["kept_experts"] = sp.get("kept_experts")
            info["cold_experts"] = sp.get("cold_experts")
            info["kept_bytes"] = sp.get("kept_bytes")
            info["cold_bytes"] = sp.get("cold_bytes")
            info["has_l18_memory"] = sp.get("l18") is not None
            info["has_dual_routers"] = sp.get("dual_routers") is not None
    elif fmt == "turbo4-packed-1":
        manifest = json.loads((directory / "manifest.json").read_text())
        info["manifest_format"] = manifest.get("format")
        info["base_model"] = manifest.get("base_model")
        info["bits_per_weight"] = manifest.get("bits_per_weight")
        info["packed_bytes"] = sum(
            f.stat().st_size
            for f in directory.iterdir()
            if f.is_file() and f.name != "README.md"
        )
        info["mtp_drafters"] = sorted(manifest.get("mtp_drafters", {}).keys())
        info["default_mtp_mlx"] = manifest.get("default_mtp_mlx")
        info["default_mtp_cuda"] = manifest.get("default_mtp_cuda")
        info["default_mode_mlx"] = manifest.get("default_mode_mlx")
        info["default_mode_cuda"] = manifest.get("default_mode_cuda")
        info["separate_lm_head"] = True
    elif fmt == "mlx-lm":
        info["packed_bytes"] = sum(
            f.stat().st_size for f in directory.glob("*.safetensors") if f.is_file()
        )
        info["quantization"] = config.get("quantization") or config.get("quantization_config")
        info["separate_lm_head"] = text_cfg.get("tie_word_embeddings") is False
    else:
        meta = json.loads((directory / "lamq.json").read_text())
        weights = directory / "model.safetensors"
        info["packed_bytes"] = weights.stat().st_size if weights.exists() else None
        info["matrices"] = len(meta.get("matrices", {}))
        info["separate_lm_head"] = text_cfg.get("tie_word_embeddings") is False
    return info


def _reject_split_swift_spec(path_or_repo: str | Path) -> None:
    from .catalog import lookup_variant

    variant = lookup_variant(str(path_or_repo))
    if variant is not None and variant.is_split:
        raise ValueError(
            "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
            "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
        )


def _apply_swift_overlay_if_requested(model_path: Path, fmt: str, *, swift: bool) -> Path:
    if not swift:
        return model_path
    if fmt != "qwen4-packed-1":
        raise ValueError("Swift BF16 attention overlay requires a whole packed Qwen4 model")
    from .qwen4.swift_overlay import ensure_swift_overlay

    return ensure_swift_overlay(model_path)


def load(
    path_or_repo: str | Path,
    *,
    verify: bool = True,
    kind: str | None = None,
    fuse: bool | None = None,
    fastpath: bool = True,
    codec: str = "full",
    global_kv: str | None = None,
    global_sparse_k: int | None = None,
    ane_prefill: str | None = None,
    router_mode: str | None = None,
    ple_ram_mb: float = 0.0,
    ple_table: str | Path | None = None,
    gpu_expert_cache_mb: int | None = None,
    swift: bool = False,
    preset: str = "auto",
    cache_gb: float | None = None,
):
    """Load a LookAtMyQuant model and tokenizer compatible with `mlx_lm`."""
    if global_sparse_k is not None and (
        isinstance(global_sparse_k, bool) or not isinstance(global_sparse_k, int) or not 0 <= global_sparse_k < (1 << 31)
    ):
        raise ValueError("--global-sparse-k must be an integer in [0, 2^31 - 1]")
    if ane_prefill is not None and str(ane_prefill).strip().lower() not in ("auto", "on", "off"):
        raise ValueError("--ane-prefill must be auto, on, or off")
    if swift:
        _reject_split_swift_spec(path_or_repo)
    directory = resolve_path(path_or_repo)
    fmt = detect_format(directory)
    directory = _apply_swift_overlay_if_requested(directory, fmt, swift=swift)
    if fmt in GLIMMER_FORMATS:
        from .glimmer import load_glimmer

        kv_mode = global_kv if global_kv is not None else os.environ.get("LAMQ_GLOBAL_KV")
        extra_gl: dict[str, Any] = {}
        if global_sparse_k is not None:
            extra_gl["global_sparse_k"] = global_sparse_k
        if ane_prefill is not None:
            extra_gl["ane_prefill"] = str(ane_prefill).strip().lower()
        return load_glimmer(
            directory,
            kv_mode=kv_mode,
            language_only=True,
            **extra_gl,
        )
    if global_sparse_k:
        raise ValueError("--global-sparse-k is only supported on Muse Glimmer 1.5 models")
    if ane_prefill is not None and str(ane_prefill).strip().lower() == "on":
        raise ValueError("--ane-prefill on is only supported on Muse Glimmer 1.5 models")
    if fmt in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
        from .mistral5 import Tekken, load_tier
        from .mistral5.bundle import default_nano_preset

        meta = json.loads((directory / "manifest.json").read_bytes())
        resolved_preset = default_nano_preset(meta) if preset == "auto" else preset
        kwargs: dict[str, Any] = {"preset": resolved_preset}
        if cache_gb is not None:
            kwargs["cache_gb"] = cache_gb
        return load_tier(directory, **kwargs), Tekken(directory)
    if fmt in ("qwen4-mtp-1", "qwen4-drafter-nvfp4r-1"):
        raise ValueError("Pass the packed Qwen4 text model as the model and its drafter with --drafter")
    if fmt == "qwen4-vision-1":
        raise ValueError("Pass the packed Qwen4 text model as the model and the vision bundle with --vision")
    if fmt == "mlx-lm":
        from .common.mlx_lm_adapter import load_mlx_lm_model

        model, tokenizer, _ = load_mlx_lm_model(directory)
        return model, tokenizer
    if fmt == "opgraph-packed-1":
        from .legacy.q35 import fast_q35

        return fast_q35.load(directory, kind=kind, verify=verify, fuse=fuse)

    if fmt == "inkling2-packed":
        from .legacy.inkling import load_inkling

        return load_inkling(directory, codec=codec, global_kv_mode=global_kv)

    if fmt == "turbo4-packed-1":
        from .legacy.turbo4 import load_turbo4

        return load_turbo4(directory, verify=verify)

    if fmt == "qwen4-packed-1":
        from .qwen4 import load_qwen4

        extra = {} if gpu_expert_cache_mb is None else {"gpu_expert_cache_mb": int(gpu_expert_cache_mb)}
        return load_qwen4(
            directory,
            kv_mode=global_kv if global_kv is not None else os.environ.get("LAMQ_GLOBAL_KV", "q8_0"),
            router_mode=router_mode,
            ple_ram_mb=float(ple_ram_mb or 0.0),
            ple_table=ple_table,
            **extra,
        )

    from .legacy import model as lamq_model

    model, tokenizer = lamq_model.load(directory)
    if fastpath:
        tm = (
            model.language_model.model
            if hasattr(model, "language_model")
            else getattr(model, "model", None)
        )
        layers = getattr(tm, "layers", None)
        if layers and hasattr(layers[0], "per_layer_input_gate"):
            from .legacy import fastpath as lamq_fastpath

            lamq_fastpath.install(model)
    return model, tokenizer


def _eos_ids(tokenizer) -> set[int]:
    out: set[int] = set()
    ids = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(ids, int):
        out.add(int(ids))
    elif ids:
        out.update(int(x) for x in ids)
    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, int):
        out.add(int(single))
    elif single:
        out.update(int(x) for x in single)
    return out


def _unwrap_ids(encoded) -> list[int]:
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return [int(x) for x in encoded]


def encode_messages(
    tokenizer,
    messages: Sequence[dict[str, str]],
    *,
    thinking: bool = False,
) -> list[int]:
    """Format chat messages with the tokenizer's chat template into token IDs."""
    tpl = getattr(tokenizer, "chat_template", "") or ""
    if "reasoning_effort" in tpl:
        off_eff = "off" if ("'off'" in tpl and "'none'" not in tpl) else "none"
        encoded = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="low" if thinking else off_eff,
        )
    else:
        try:
            encoded = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except TypeError:
            encoded = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
            )
    if isinstance(encoded, str):
        encoded = tokenizer.encode(encoded)
    return _unwrap_ids(encoded)


def encode_prompt(
    tokenizer,
    prompt: str | Sequence[int],
    *,
    chat: bool = True,
    system: str | None = None,
    thinking: bool = False,
) -> list[int]:
    """Encode a raw string, chat prompt, or pre-tokenized ID list."""
    if not isinstance(prompt, str):
        return _unwrap_ids(prompt)
    if chat and getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return encode_messages(tokenizer, messages, thinking=thinking)
    return _unwrap_ids(tokenizer.encode(prompt))


def _byte_level_backend(tokenizer):
    """Use the fast tokenizer directly only when decoded chunks concatenate unchanged."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or getattr(tokenizer, "clean_up_tokenization_spaces", False):
        return None
    try:
        from tokenizers.decoders import ByteLevel
    except ImportError:
        return None
    return backend if isinstance(getattr(backend, "decoder", None), ByteLevel) else None


class _IncrementalDecoder:
    """Decode emitted token IDs incrementally using mlx_lm's detokenizer when available."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._detok = getattr(tokenizer, "detokenizer", None)
        self._byte_level = _byte_level_backend(tokenizer) if self._detok is None else None
        self._tokens: list[int] = []
        self._printed = ""
        if self._detok is not None:
            self._detok.reset()

    def push(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if self._detok is not None:
            parts = []
            for tid in token_ids:
                self._detok.add_token(int(tid))
                seg = self._detok.last_segment
                if seg:
                    parts.append(seg)
            return "".join(parts)
        self._tokens.extend(int(t) for t in token_ids)
        if self._byte_level is not None:
            text = self._byte_level.decode(self._tokens, skip_special_tokens=True)
            # A token can end in the middle of a UTF-8 character. Delay the
            # chunk until the remaining bytes arrive or the stream ends.
            if text.endswith("\ufffd"):
                return ""
            self._tokens.clear()
            return text
        if self._tokenizer is None:
            return ""
        full = self._tokenizer.decode(self._tokens, skip_special_tokens=True)
        delta = full[len(self._printed) :]
        self._printed = full
        return delta

    def finalize(self) -> str:
        if self._detok is not None:
            self._detok.finalize()
            return self._detok.last_segment or ""
        if self._byte_level is not None and self._tokens:
            text = self._byte_level.decode(self._tokens, skip_special_tokens=True)
            self._tokens.clear()
            return text
        return ""


def _consume_token_stream(
    gen: Iterator[Sequence[int]],
    tokenizer,
    ids: list[int],
    eos: set[int],
    stats: dict[str, Any],
    *,
    t_start: float,
    extra_prompt_s: float = 0.0,
    use_decode_tokens_stat: bool = True,
) -> Iterator[Chunk]:
    """Incrementally decode chunked token-ID generators and emit a final timing summary chunk."""
    decoder = _IncrementalDecoder(tokenizer)
    emitted_total = 0
    stopped = False
    try:
        for raw_chunk in gen:
            kept: list[int] = []
            for tid in raw_chunk:
                tid = int(tid)
                if tid in eos:
                    stopped = True
                    break
                kept.append(tid)
            emitted_total += len(kept)
            text = decoder.push(kept)
            if kept or text:
                yield Chunk(
                    text=text,
                    token_ids=kept,
                    prompt_tokens=len(ids),
                    generation_tokens=emitted_total,
                )
            if stopped:
                break
    finally:
        gen.close()
    tail = decoder.finalize()
    prompt_s = float(stats.get("prompt_s", 0.0)) + float(stats.get("drafter_prompt_s", 0.0))
    rounds_s = float(stats.get("rounds_s", 0.0))
    if rounds_s <= 0.0:
        rounds_s = max(time.perf_counter() - t_start - prompt_s, 1e-9)
    total_prompt_s = prompt_s + extra_prompt_s
    if use_decode_tokens_stat:
        dec_toks = int(stats.get("decode_tokens", max(0, emitted_total - 1)))
        gen_tps = (dec_toks / rounds_s) if (dec_toks > 0 and rounds_s > 0) else 0.0
    else:
        gen_tps = stats.get("tokens", emitted_total) / rounds_s if rounds_s > 0 else 0.0
    yield Chunk(
        text=tail,
        token_ids=[],
        finish_reason="stop" if stopped else "length",
        prompt_tokens=len(ids),
        generation_tokens=emitted_total,
        prompt_tps=len(ids) / total_prompt_s if total_prompt_s > 0 else 0.0,
        generation_tps=gen_tps,
        tokens_per_check=stats.get("tokens_per_check"),
        stats=stats,
    )


def _merge_config_eos(eos: set[int], model_path: Path | None, filenames: tuple[str, ...]) -> set[int]:
    if model_path is None:
        return eos
    merged = set(eos)
    for fname in filenames:
        fpath = model_path / fname
        if fpath.exists():
            cfg_json = json.loads(fpath.read_text())
            cfg_eos = cfg_json.get("text_config", cfg_json).get("eos_token_id")
            if isinstance(cfg_eos, int):
                merged.add(cfg_eos)
            elif isinstance(cfg_eos, list):
                merged.update(int(x) for x in cfg_eos)
    return merged


def _resolve_glimmer_drafter_path(
    model_path: Path,
    drafter: str | Path | bool | None,
    *,
    model_spec: str | Path | None = None,
) -> Path | None:
    """Resolve an optional DFlash-2 drafter path for a Muse Glimmer 1.5 checkpoint."""
    if drafter in (False, "none"):
        return None
    if drafter == "mtp":
        raise ValueError("Muse Glimmer 1.5 uses DFlash-2 drafting (--dflash2), not MTP")
    if drafter in (None, "auto", "dflash2"):
        for fname in (GLIMMER_MANIFEST_FILE, "manifest.json"):
            mpath = model_path / fname
            if not mpath.is_file():
                continue
            try:
                meta = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            raw_d = meta.get("drafter_path") or meta.get("drafter")
            if not raw_d and isinstance(meta.get("dflash2"), dict):
                df_meta = meta["dflash2"]
                if df_meta.get("enabled") and isinstance(df_meta.get("dir"), str):
                    raw_d = df_meta["dir"]
            if isinstance(raw_d, str) and raw_d.strip():
                cand = Path(raw_d).expanduser()
                if not cand.is_absolute():
                    cand = model_path / cand
                if cand.exists():
                    return cand
        for sibling_name in ("dflash2", "drafter"):
            sibling = model_path / sibling_name
            if sibling.is_dir():
                return sibling
        if drafter != "dflash2":
            return None
        from .catalog import GLIMMER_DEFAULT_DRAFTER, lookup_glimmer_variant

        variant = lookup_glimmer_variant(str(model_spec or model_path))
        repo_id = variant.default_drafter if variant is not None else GLIMMER_DEFAULT_DRAFTER
        return resolve_path(repo_id)
    return resolve_path(drafter)


def _load_glimmer_drafter(
    model_path: Path,
    model: Any,
    drafter: str | Path | bool | None,
    *,
    model_spec: str | Path | None = None,
) -> tuple[Any, Path | None]:
    """Load an optional DFlash-2 drafter for Muse Glimmer 1.5 without eager cross-package imports."""
    drafter_path = _resolve_glimmer_drafter_path(model_path, drafter, model_spec=model_spec)
    if drafter_path is None:
        return None, None
    from . import glimmer as glimmer_mod

    loader_fn = getattr(glimmer_mod, "load_glimmer_drafter", None)
    if callable(loader_fn):
        return loader_fn(drafter_path, target_model=model), drafter_path
    from .common.dflash2 import DFlash2Runner

    return DFlash2Runner.from_pretrained(drafter_path, target=model), drafter_path


class Runtime:
    """Stateful LookAtMyQuant inference runtime for plain or speculative generation."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        block=None,
        drafter=None,
        model_path: Path | None = None,
        drafter_path: Path | None = None,
        format_name: str | None = None,
        vision: str | Path | None = None,
        vision_mode: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.block = block
        self.drafter = drafter
        self.model_path = model_path
        self.drafter_path = drafter_path
        self.format = format_name
        self.vision = None
        if format_name == "qwen4-packed-1":
            from .vision_common import VisionProjector
            self.vision = VisionProjector(model, vision, vision_mode, "mlx")

    @property
    def vision_stats(self):
        return self.vision.vision_stats if self.vision is not None else {}

    def close(self) -> None:
        for obj in (self.drafter, self.model):
            fn = getattr(obj, "close", None)
            if callable(fn):
                fn()

    @classmethod
    def load(
        cls,
        model: str | Path,
        *,
        drafter: str | Path | bool | None = None,
        verify: bool = True,
        kind: str | None = None,
        fuse: bool | None = None,
        fastpath: bool = True,
        drafter_dtype: str = "float16",
        drafter_bits: int | None = None,
        drafter_int8: bool = True,
        select: bool = False,
        full_vocab: bool = False,
        codec: str = "full",
        global_kv: str | None = None,
        global_sparse_k: int | None = None,
        ane_prefill: str | None = None,
        router_mode: str | None = None,
        ple_ram_mb: float = 0.0,
        ple_table: str | Path | None = None,
        gpu_expert_cache_mb: int | None = None,
        vision: str | Path | None = None,
        vision_mode: str = "auto",
        swift: bool = False,
        preset: str = "auto",
        cache_gb: float | None = None,
        mtp_variant: str = "mtp_rtr2",
        min_p: float | None = None,
    ) -> Runtime:
        """Load a quantized model and optional drafter. Qwen4 resolves its vision bundle on first image by default."""
        if global_sparse_k is not None and (
            isinstance(global_sparse_k, bool) or not isinstance(global_sparse_k, int) or not 0 <= global_sparse_k < (1 << 31)
        ):
            raise ValueError("--global-sparse-k must be an integer in [0, 2^31 - 1]")
        if ane_prefill is not None and str(ane_prefill).strip().lower() not in ("auto", "on", "off"):
            raise ValueError("--ane-prefill must be auto, on, or off")
        if swift:
            _reject_split_swift_spec(model)
        model_path = resolve_path(model)
        fmt = detect_format(model_path)
        model_path = _apply_swift_overlay_if_requested(model_path, fmt, swift=swift)

        if fmt in GLIMMER_FORMATS:
            if vision not in (None, False, "auto") or vision_mode != "auto":
                raise ValueError("Muse Glimmer 1.5 runs text-only in lamq6; vision input is not supported")
            from .glimmer import load_glimmer

            kv_mode = global_kv if global_kv is not None else os.environ.get("LAMQ_GLOBAL_KV")
            extra_gl: dict[str, Any] = {}
            if global_sparse_k is not None:
                extra_gl["global_sparse_k"] = global_sparse_k
            if ane_prefill is not None:
                extra_gl["ane_prefill"] = str(ane_prefill).strip().lower()
            m, tok = load_glimmer(
                model_path,
                kv_mode=kv_mode,
                language_only=True,
                **extra_gl,
            )
            try:
                draft, drafter_path = _load_glimmer_drafter(
                    model_path,
                    m,
                    drafter,
                    model_spec=model,
                )
            except BaseException:
                close_fn = getattr(m, "close", None)
                if callable(close_fn):
                    close_fn()
                raise
            return cls(
                m,
                tok,
                drafter=draft,
                model_path=model_path,
                drafter_path=drafter_path,
                format_name=fmt,
            )

        if global_sparse_k:
            raise ValueError("--global-sparse-k is only supported on Muse Glimmer 1.5 models")
        if ane_prefill is not None and str(ane_prefill).strip().lower() == "on":
            raise ValueError("--ane-prefill on is only supported on Muse Glimmer 1.5 models")

        from .mistral5 import FORMATS as NANO_FORMATS
        from .qwen4.codec import QWEN4_DFLASH2_REPO, QWEN4_MTP_REPO, load_qwen4_companion, qwen4_drafter_source

        if fmt in NANO_FORMATS:
            from .mistral5 import Tekken, VARIANTS, load_tier
            from .mistral5.bundle import default_nano_preset, resolve_mtp, resolve_vision

            meta = json.loads((model_path / "manifest.json").read_bytes())
            resolved_preset = default_nano_preset(meta) if preset == "auto" else preset
            variant = drafter if drafter in VARIANTS else (mtp_variant or VARIANTS[0])
            if drafter in (False, "none"):
                draft_path = None
            elif drafter is None:
                sibling = model_path / (meta.get("companions") or {}).get("mtp", "mtp/manifest.json")
                if (sibling.parent / variant / "dense.safetensors").is_file():
                    draft_path = sibling.parent / variant
                else:
                    draft_path = resolve_mtp("auto", variant, optional=True)
            else:
                draft_path = resolve_mtp("auto" if drafter in VARIANTS else drafter, variant)
            vis_path = resolve_vision(vision) if vision not in (None, False) else None
            vis_mode = "offload" if vision_mode == "auto" else vision_mode
            if vis_path is not None and vis_mode == "cpu":
                raise ValueError("vision mode cpu is unavailable for Mistral 5 Nano on MLX")
            kwargs_n: dict[str, Any] = {
                "preset": resolved_preset,
                "mtp": draft_path,
                "vision": vis_path,
                "vision_mode": vis_mode,
            }
            if cache_gb is not None:
                kwargs_n["cache_gb"] = cache_gb
            m = load_tier(model_path, **kwargs_n)
            tok = Tekken(model_path)
            rt = cls(
                m,
                tok,
                drafter=m.mtp,
                model_path=model_path,
                drafter_path=draft_path,
                format_name=fmt,
            )
            rt._nano_min_p = float(min_p) if min_p is not None else None
            return rt

        if drafter in ("mtp", QWEN4_MTP_REPO, "dflash2", QWEN4_DFLASH2_REPO) and fmt != "qwen4-packed-1":
            raise ValueError("Qwen4 MTP and DFlash2 drafters require a packed Qwen4 text model")
        if fmt != "qwen4-packed-1" and (vision not in (None, "auto") or vision_mode != "auto"):
            raise ValueError("Vision requires a Qwen4 or Mistral 5 Nano packed text model")
        if fmt == "turbo4-packed-1":
            from .legacy.turbo4 import load_turbo4

            if drafter is False:
                drafter = "none"
            mtp_var = str(drafter) if drafter is not None else "auto"
            m, tok = load_turbo4(model_path, verify=verify, mtp_variant=mtp_var)
            return cls(
                m,
                tok,
                drafter=m.mtp_variant if m.mtp is not None else None,
                model_path=model_path,
                format_name=fmt,
            )

        if fmt == "qwen4-packed-1":
            from .qwen4 import load_qwen4, load_qwen4_drafter_mlx

            extra = {} if gpu_expert_cache_mb is None else {"gpu_expert_cache_mb": int(gpu_expert_cache_mb)}
            m, tok = load_qwen4(
                model_path,
                kv_mode=global_kv if global_kv is not None else os.environ.get("LAMQ_GLOBAL_KV", "q8_0"),
                router_mode=router_mode,
                ple_ram_mb=float(ple_ram_mb or 0.0),
                ple_table=ple_table,
                **extra,
            )
            try:
                source = qwen4_drafter_source(drafter, m)
                draft, drafter_path = load_qwen4_companion(m, source, resolve_path, load_qwen4_drafter_mlx,
                                                          optional=drafter is None)
            except BaseException:
                m.close()
                raise
            return cls(
                m,
                tok,
                drafter=draft,
                model_path=model_path,
                drafter_path=drafter_path,
                format_name=fmt,
                vision=vision,
                vision_mode=vision_mode,
            )

        if drafter is False or drafter == "none":
            drafter = None
        if drafter is None:
            m, tok = load(
                model_path,
                verify=verify,
                kind=kind,
                fuse=fuse,
                fastpath=fastpath,
                codec=codec,
                global_kv=global_kv,
                router_mode=router_mode,
                ple_ram_mb=ple_ram_mb,
                ple_table=ple_table,
                gpu_expert_cache_mb=gpu_expert_cache_mb,
            )
            return cls(m, tok, model_path=model_path, format_name=fmt, vision=vision, vision_mode=vision_mode)

        if fmt == "inkling2-packed":
            from .legacy.inkling import DSparkDrafterMLX, load_inkling, resolve_drafter_files

            drafter_path = resolve_path(drafter)
            m, tok = load_inkling(model_path, codec=codec, global_kv_mode=global_kv)
            w_path, cfg_path = resolve_drafter_files(
                drafter_path, fallback_config=model_path / "config.json"
            )
            draft = DSparkDrafterMLX(w_path, cfg_path)
            return cls(
                m,
                tok,
                drafter=draft,
                model_path=model_path,
                drafter_path=drafter_path,
                format_name=fmt,
            )


        if fmt != "opgraph-packed-1":
            raise ValueError(
                f"speculative drafting requires an opgraph-packed-1, inkling2-packed, or qwen4-packed-1 model, got {fmt}"
            )
        import mlx.core as mx

        from .legacy.q35 import block_q35, draft_vocab_q35, drafter_q35, fast_q35

        drafter_path = resolve_path(drafter)
        m, tok = fast_q35.load(model_path, kind=kind, verify=verify, fuse=fuse)
        blk = block_q35.Block(m, tap_layers=drafter_q35.drafter_taps(drafter_path))
        dtype = (
            getattr(mx, drafter_dtype)
            if isinstance(drafter_dtype, str)
            else drafter_dtype
        )
        draft = drafter_q35.Drafter(
            drafter_path,
            blk,
            dtype=dtype,
            bits=drafter_bits or None,
            select=select,
            int8=drafter_int8,
        )
        if not full_vocab and draft.path is not True:
            draft.proposal_head = draft_vocab_q35.qwen_prefix(blk, tok)
        return cls(
            m,
            tok,
            block=blk,
            drafter=draft,
            model_path=model_path,
            drafter_path=drafter_path,
            format_name=fmt,
        )

    def encode_prompt(
        self,
        prompt: str | Sequence[int],
        *,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
    ) -> list[int]:
        if self.format in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
            if not isinstance(prompt, str):
                return _unwrap_ids(prompt)
            if not chat:
                return self.tokenizer.encode(prompt)
            messages: list[dict[str, str]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            return self.tokenizer.chat(messages, "high" if thinking else "low")
        return encode_prompt(
            self.tokenizer,
            prompt,
            chat=chat,
            system=system,
            thinking=thinking,
        )

    def encode_messages(
        self,
        messages: Sequence[dict[str, str]],
        *,
        thinking: bool = False,
    ) -> list[int]:
        if self.format in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
            return self.tokenizer.chat(list(messages), "high" if thinking else "low")
        return encode_messages(self.tokenizer, messages, thinking=thinking)

    @property
    def defaults(self) -> Any:
        """Return canonical per-model defaults (`ModelDefaults`) for this loaded runtime."""
        from .model_config import model_defaults_for_format

        return model_defaults_for_format(self.format)

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        images: Sequence[Any] | None = None,
    ) -> Iterator[Chunk]:
        """Stream generated chunks for pre-encoded prompt token IDs."""
        is_nano = self.format in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1")
        is_glimmer = self.format in GLIMMER_FORMATS
        load_min_p = getattr(self, "_nano_min_p", None) if min_p is None else min_p
        eff = self.defaults.sampling.resolve(
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=load_min_p,
        )
        temp, top_p, top_k, eff_min_p = eff.temp, eff.top_p, eff.top_k, eff.min_p
        if self.format != "qwen4-packed-1" and not is_nano and not is_glimmer and (top_k or seed is not None):
            raise ValueError("--top-k and --seed in this MLX runtime require a Qwen4, Mistral 5 Nano, or Muse Glimmer 1.5 model")
        if type(top_k) is not int or top_k < 0 or not 0 <= top_p <= 1:
            raise ValueError("top_k must be a nonnegative integer and top_p must be in [0, 1]")
        if not 0 <= temp <= 2:
            raise ValueError("temp must be in [0, 2]")
        if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
            raise ValueError("seed must be a 64-bit integer")
        if draft_steps is not None and (
            (self.format != "qwen4-packed-1" and not is_nano and not is_glimmer)
            or type(draft_steps) is not int
            or draft_steps < 1
        ):
            raise ValueError("--draft-steps on MLX requires a Qwen4, Mistral 5 Nano, or Muse Glimmer 1.5 model and a positive integer")
        ids = _unwrap_ids(prompt_ids)
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if max_tokens <= 0:
            return
        if images and self.vision is None and not is_nano:
            raise ValueError("Image input requires a Qwen4 or Mistral 5 Nano packed text model")

        if is_nano:
            import codecs
            from contextlib import closing

            chunk_sz = prefill_chunk if (prefill_chunk is not None and prefill_chunk > 0) else 512
            gen_kwargs: dict[str, Any] = dict(
                max_tokens=max_tokens,
                eos_id=self.tokenizer.eos,
                temp=temp,
                min_p=eff_min_p,
                top_p=top_p or 1.0,
                top_k=top_k,
                speculative=use_drafter and (self.drafter is not None),
                seed=seed,
                chunk_size=chunk_sz,
            )
            if draft_steps is not None:
                gen_kwargs["draft_steps"] = draft_steps
            if images:
                gen_kwargs["image"] = images
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            t_start = time.perf_counter()
            finish = "length"
            emitted = 0
            try:
                gen_n = self.model.generate(ids, **gen_kwargs)
            except TypeError:
                gen_kwargs.pop("draft_steps", None)
                gen_n = self.model.generate(ids, **gen_kwargs)
            with closing(gen_n) as tokens:
                for tok_id in tokens:
                    tok_id = int(tok_id)
                    if tok_id == self.tokenizer.eos:
                        finish = "stop"
                        break
                    emitted += 1
                    txt = decoder.decode(self.tokenizer.chunk(tok_id))
                    yield Chunk(
                        text=txt,
                        token_ids=[tok_id],
                        prompt_tokens=len(ids),
                        generation_tokens=emitted,
                    )
            tail = decoder.decode(b"", final=True)
            st = self.model.stats
            elapsed = max(time.perf_counter() - t_start - st.prefill_seconds, 1e-9)
            yield Chunk(
                text=tail,
                token_ids=[],
                finish_reason=finish,
                prompt_tokens=len(ids),
                generation_tokens=emitted,
                prompt_tps=(len(ids) - st.cached_tokens) / max(st.prefill_seconds, 1e-9),
                generation_tps=max(0, emitted - 1) / elapsed if emitted > 1 else 0.0,
                tokens_per_check=(1.0 + st.accepted / st.blocks) if st.blocks else None,
                stats={
                    "cached_tokens": st.cached_tokens,
                    "accepted": st.accepted,
                    "proposed": st.proposed,
                    "blocks": st.blocks,
                    "prefill_s": st.prefill_seconds,
                    "decode_s": st.decode_seconds,
                },
            )
            return

        eos = _eos_ids(self.tokenizer)
        if is_glimmer:
            from .glimmer import stream_glimmer

            eos = _merge_config_eos(eos, self.model_path, ("config.json", "generation_config.json"))
            stats: dict[str, Any] = {}
            t_start = time.perf_counter()
            chunk_sz = prefill_chunk if (prefill_chunk is not None and prefill_chunk > 0) else None
            gen_gl = stream_glimmer(
                self.model,
                ids,
                max_tokens=max_tokens,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                min_p=eff_min_p,
                seed=seed,
                eos_ids=eos,
                drafter=self.drafter if use_drafter else None,
                prefill_chunk=chunk_sz,
                draft_steps=draft_steps,
                stats_out=stats,
            )
            yield from _consume_token_stream(
                gen_gl,
                self.tokenizer,
                ids,
                eos,
                stats,
                t_start=t_start,
                use_decode_tokens_stat=True,
            )
            return

        if self.format == "turbo4-packed-1":
            from .legacy.turbo4 import stream_turbo4

            eos = _merge_config_eos(eos, self.model_path, ("config.json",))
            stats: dict[str, Any] = {}
            t_start = time.perf_counter()
            gen_t4 = stream_turbo4(
                self.model,
                ids,
                max_tokens=max_tokens,
                eos_ids=eos,
                mode=mode,
                use_drafter=use_drafter and adaptive,
                temp=temp,
                top_p=top_p,
                stats_out=stats,
            )
            yield from _consume_token_stream(
                gen_t4, self.tokenizer, ids, eos, stats, t_start=t_start, use_decode_tokens_stat=True,
            )
            return

        if self.format == "qwen4-packed-1":
            from .qwen4 import stream_qwen4

            visual = {}
            vision_s = 0.0
            if images:
                before_vision = time.perf_counter()
                context = self.model.config.max_position_embeddings
                prepared = self.vision.prepare(ids, images, max_length=context - max_tokens + 1)
                ids = prepared.ids
                visual = self.vision.encode(prepared)
                del prepared
                vision_s = time.perf_counter() - before_vision
            eos = _merge_config_eos(eos, self.model_path, ("config.json", "generation_config.json"))

            stats: dict[str, Any] = {}
            t_start = time.perf_counter()
            gen_q4 = stream_qwen4(
                self.model,
                ids,
                max_tokens=max_tokens,
                temp=temp,
                top_p=top_p,
                eos_ids=eos,
                drafter=self.drafter if use_drafter else None,
                top_k=top_k,
                seed=seed,
                draft_steps=draft_steps,
                stats_out=stats,
                prefill_chunk=prefill_chunk,
                **visual,
            )
            del visual
            if images:
                stats["vision_stats"] = self.vision_stats
            yield from _consume_token_stream(
                gen_q4, self.tokenizer, ids, eos, stats,
                t_start=t_start, extra_prompt_s=vision_s, use_decode_tokens_stat=True,
            )
            return

        if self.format == "inkling2-packed":
            from .legacy.inkling import stream_dspark, stream_serial

            stats: dict[str, Any] = {}
            t_start = time.perf_counter()
            if use_drafter and self.drafter is not None and temp >= 0.0:
                gen = stream_dspark(
                    self.model,
                    self.drafter,
                    ids,
                    max_tokens=max_tokens,
                    eos_ids=eos,
                    adaptive=adaptive,
                    temp=temp,
                    top_p=top_p,
                    max_thinking_tokens=max_thinking_tokens,
                    stats_out=stats,
                    prefill_chunk=prefill_chunk,
                )
            else:
                gen = stream_serial(
                    self.model,
                    ids,
                    max_tokens=max_tokens,
                    eos_ids=eos,
                    temp=temp,
                    top_p=top_p,
                    max_thinking_tokens=max_thinking_tokens,
                    stats_out=stats,
                    prefill_chunk=prefill_chunk,
                )
            yield from _consume_token_stream(
                gen, self.tokenizer, ids, eos, stats, t_start=t_start, use_decode_tokens_stat=False,
            )
            return

        if use_drafter and self.drafter is not None and temp == 0.0:
            from .legacy.q35 import drafter_q35

            stats: dict[str, Any] = {}
            t_start = time.perf_counter()
            gen_q35 = drafter_q35.stream(
                self.model,
                self.block,
                self.drafter,
                ids,
                max_tokens,
                size=block_size,
                eos=eos,
                mode=mode,
                adaptive=adaptive,
                stats_out=stats,
            )
            yield from _consume_token_stream(
                gen_q35, self.tokenizer, ids, eos, stats, t_start=t_start, use_decode_tokens_stat=False,
            )
            return

        from mlx_lm import stream_generate as mlx_stream_generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temp, top_p=top_p)
        for resp in mlx_stream_generate(
            self.model,
            self.tokenizer,
            ids,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            tid = int(resp.token)
            token_ids = [] if (resp.finish_reason == "stop" and tid in eos) else [tid]
            yield Chunk(
                text=resp.text,
                token_ids=token_ids,
                finish_reason=resp.finish_reason,
                prompt_tokens=resp.prompt_tokens,
                generation_tokens=resp.generation_tokens,
                prompt_tps=resp.prompt_tps,
                generation_tps=resp.generation_tps,
            )

    def stream(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        images: Sequence[Any] | None = None,
    ) -> Iterator[Chunk]:
        """Encode a prompt and stream output chunks."""
        nano_pixels = None
        if images and self.format in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
            from .mistral5.bundle import resolve_vision
            from .mistral5.model import VisionEncoder
            from .mistral5.vision import prepare_image
            from .vision_common import IMAGE_PLACEHOLDER

            if self.model.vision is None:
                self.model.vision = VisionEncoder(resolve_vision("auto"), "offload")
            params = json.loads((self.model_path / "params.json").read_bytes()) if self.model_path else {}
            vcfg = params.get("vision_encoder")
            if not vcfg:
                raise ValueError("Mistral 5 Nano vision_encoder config is missing")
            if isinstance(prompt, str):
                prompt_text = IMAGE_PLACEHOLDER * len(images) + prompt
                messages: list[dict[str, str]] = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt_text})
                markers = [(src,) for src in images]
                layout = self.tokenizer.chat(messages, "high" if thinking else "low", image_tokens=markers)
                ids_list: list[int] = []
                pixels_list = []
                for tok_item in layout:
                    if isinstance(tok_item, int):
                        ids_list.append(tok_item)
                    else:
                        grid, pix = prepare_image(tok_item[0], vcfg)
                        ids_list.extend(grid)
                        pixels_list.append(pix)
                ids = ids_list
                nano_pixels = pixels_list
            else:
                ids = _unwrap_ids(prompt)
        else:
            if images and isinstance(prompt, str):
                from .vision_common import image_prompt
                prompt = image_prompt(prompt, len(images))
            ids = self.encode_prompt(
                prompt,
                chat=chat,
                system=system,
                thinking=thinking,
            )
        yield from self.stream_tokens(
            ids,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            mode=mode,
            block_size=block_size,
            draft_steps=draft_steps,
            use_drafter=use_drafter,
            adaptive=adaptive,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
            images=nano_pixels if nano_pixels is not None else images,
        )

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 256,
        thinking: bool = False,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
    ) -> Iterator[Chunk]:
        """Encode a chat message list and stream output chunks."""
        ids = self.encode_messages(messages, thinking=thinking)
        yield from self.stream_tokens(
            ids,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            mode=mode,
            block_size=block_size,
            draft_steps=draft_steps,
            use_drafter=use_drafter,
            adaptive=adaptive,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
        )

    def _collect(self, chunks: Iterator[Chunk]) -> GenerationResult:
        parts: list[str] = []
        token_ids: list[int] = []
        last: Chunk | None = None
        for chunk in chunks:
            if chunk.text:
                parts.append(chunk.text)
            if chunk.token_ids:
                token_ids.extend(chunk.token_ids)
            last = chunk
        return GenerationResult(
            text="".join(parts),
            token_ids=token_ids,
            prompt_tokens=last.prompt_tokens if last else 0,
            generation_tokens=len(token_ids),
            prompt_tps=last.prompt_tps if last else 0.0,
            generation_tps=last.generation_tps if last else 0.0,
            finish_reason=last.finish_reason if last else None,
            tokens_per_check=last.tokens_per_check if last else None,
            stats=last.stats if last else None,
        )

    def generate(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        images: Sequence[Any] | None = None,
    ) -> GenerationResult:
        """Generate a complete response for a prompt string or token IDs."""
        return self._collect(
            self.stream(
                prompt,
                max_tokens=max_tokens,
                chat=chat,
                system=system,
                thinking=thinking,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                mode=mode,
                block_size=block_size,
                draft_steps=draft_steps,
                use_drafter=use_drafter,
                adaptive=adaptive,
                prefill_chunk=prefill_chunk,
                max_thinking_tokens=max_thinking_tokens,
                images=images,
            )
        )

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 256,
        thinking: bool = False,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate a complete response for a list of chat messages."""
        return self._collect(
            self.stream_chat(
                messages,
                max_tokens=max_tokens,
                thinking=thinking,
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                mode=mode,
                block_size=block_size,
                draft_steps=draft_steps,
                use_drafter=use_drafter,
                adaptive=adaptive,
                prefill_chunk=prefill_chunk,
                max_thinking_tokens=max_thinking_tokens,
            )
        )
