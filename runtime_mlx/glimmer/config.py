"""Configuration parser for Muse Glimmer 1.5 (HF, VLM nested, LayerFit-TCQ, and `glimmer-lamq-1`)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GLIMMER_DEFAULT_TARGET_LAYER_IDS: tuple[int, ...] = (1, 13, 25, 37, 49)

# Canonical Muse Glimmer 1.5 special token IDs (`vocab_size = 202048`).
GLIMMER_BOS_TOKEN_ID: int = 200000
GLIMMER_EOS_TOKEN_IDS: tuple[int, ...] = (200001, 200008)
GLIMMER_EOM_TOKEN_ID: int = 200007
GLIMMER_PAD_TOKEN_ID: int = 200018
GLIMMER_MASK_TOKEN_ID: int = 201818
GLIMMER_SPECIAL_TOKEN_START: int = 200000

_VISION_PREFIXES = ("vision_tower", "vision_adapter", "vision_projection", "multi_modal_projector")


def normalize_glimmer_module_path(path: str) -> str:
    """Normalize HF/VLM/MLX module paths to canonical `model.*` / `lm_head*` form."""
    p = str(path)
    if p.startswith("model.language_model."):
        p = p.removeprefix("model.language_model.")
        if p != "lm_head" and not p.startswith(("lm_head.", "model.")):
            return "model." + p
    if p.startswith(("language_model.model.", "language_model.lm_head.")) or p == "language_model.lm_head":
        return p.removeprefix("language_model.")
    return p


def is_glimmer_vision_key(path: str) -> bool:
    return normalize_glimmer_module_path(path).removeprefix("model.").startswith(_VISION_PREFIXES)


def _default_layer_types(num_hidden_layers: int) -> list[str]:
    pat = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    return (pat * (num_hidden_layers // 4 + 1))[:num_hidden_layers]


def _normalize_trellis_dict(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not is_glimmer_vision_key(k):
            out[normalize_glimmer_module_path(str(k))] = int(v)
    return out or None


def _merge_eos_ids(top_eos: Any, inner_eos: Any) -> int | list[int] | None:
    """Preserve multi-EOS lists (e.g. `[200001, 200008]`) when outer VLM config is richer than `text_config`."""
    def _to_list(val: Any) -> list[int]:
        if val is None:
            return []
        if isinstance(val, int) and not isinstance(val, bool):
            return [int(val)]
        if isinstance(val, (list, tuple)):
            return [int(x) for x in val if isinstance(x, int) and not isinstance(x, bool)]
        return []

    a = _to_list(top_eos)
    b = _to_list(inner_eos)
    merged: list[int] = []
    for tid in (*a, *b):
        if tid not in merged:
            merged.append(tid)
    if not merged:
        return None
    if len(merged) == 1:
        return merged[0]
    return merged


@dataclass
class GlimmerConfig:
    """Architecture configuration matching `meta-models/Muse-Glimmer-1.5-30B` and `mlx_lm`."""

    model_type: str = "muse_glimmer"
    hidden_size: int = 6656
    num_hidden_layers: int = 52
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    sliding_window: int = 2048
    qk_scale_factor: float = 3.87
    hidden_activation: str = "silu"
    max_position_embeddings: int = 131072
    rope_theta: float = 500000.0
    rope_parameters: dict[str, Any] | None = None
    layer_types: list[str] | None = None
    layer_rope_theta: list[float] | None = None
    tie_word_embeddings: bool = False
    final_logit_softcapping: float = 20.0
    output_multiplier: float = 0.19611613513818404
    eos_token_id: int | list[int] | None = None
    bos_token_id: int | None = None
    pad_token_id: int | None = None
    target_layer_ids: tuple[int, ...] | None = None
    quantization: dict[str, Any] | None = None
    trellis: dict[str, int] | None = None

    def __post_init__(self) -> None:
        self.hidden_size = int(self.hidden_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.intermediate_size = int(self.intermediate_size)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.head_dim = int(self.head_dim)
        self.vocab_size = int(self.vocab_size)
        self.rms_norm_eps = float(self.rms_norm_eps)
        self.post_norm_eps = float(self.post_norm_eps)
        self.sliding_window = int(self.sliding_window)
        self.qk_scale_factor = float(self.qk_scale_factor)
        self.max_position_embeddings = int(self.max_position_embeddings)
        self.rope_theta = float(self.rope_theta)
        self.tie_word_embeddings = bool(self.tie_word_embeddings)
        self.final_logit_softcapping = float(self.final_logit_softcapping)
        self.output_multiplier = float(self.output_multiplier)

        if self.rope_parameters and "rope_theta" in self.rope_parameters:
            self.rope_theta = float(self.rope_parameters["rope_theta"])

        if self.layer_types is None:
            self.layer_types = _default_layer_types(self.num_hidden_layers)
        else:
            self.layer_types = [str(t) for t in self.layer_types]
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
                )

        if self.layer_rope_theta is None:
            self.layer_rope_theta = [
                0.0 if t == "full_attention" else float(self.rope_theta)
                for t in self.layer_types
            ]
        else:
            self.layer_rope_theta = [float(x) for x in self.layer_rope_theta]
            if len(self.layer_rope_theta) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_rope_theta length ({len(self.layer_rope_theta)}) != num_hidden_layers ({self.num_hidden_layers})"
                )

        if self.target_layer_ids is not None:
            self.target_layer_ids = tuple(int(i) for i in self.target_layer_ids)

        if self.trellis is not None:
            self.trellis = _normalize_trellis_dict(self.trellis)
        if isinstance(self.quantization, dict):
            self.quantization = {normalize_glimmer_module_path(k): v for k, v in self.quantization.items()}

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> GlimmerConfig:
        """Parse top-level HF `config.json`, VLM nested `text_config`, LayerFit-TCQ, or `glimmer-lamq-1` manifests."""
        if not isinstance(params, dict):
            raise ValueError("GlimmerConfig.from_dict expects a dictionary")
        raw = dict(params)
        # Unwrap `lamq_glimmer_manifest.json` payloads carrying nested `config`.
        if "config" in raw and isinstance(raw["config"], dict):
            nested_cfg = dict(raw["config"])
            for carry in ("quantization", "quantization_config", "target_layer_ids", "trellis"):
                if carry in raw and not nested_cfg.get(carry):
                    nested_cfg[carry] = raw[carry]
            raw = nested_cfg
        # Meta's multimodal checkpoint nests language-model fields under `text_config`.
        if "text_config" in raw and isinstance(raw["text_config"], dict):
            top_eos = raw.get("eos_token_id")
            text_cfg = raw["text_config"]
            merged = dict(raw)
            merged.update(text_cfg)
            for carry in ("quantization", "quantization_config", "trellis"):
                if carry in raw and not merged.get(carry):
                    merged[carry] = raw[carry]
            merged_eos = _merge_eos_ids(top_eos, text_cfg.get("eos_token_id"))
            if merged_eos is not None:
                merged["eos_token_id"] = merged_eos
            raw = merged
        if not raw.get("quantization") and isinstance(raw.get("quantization_config"), dict):
            raw["quantization"] = raw["quantization_config"]
        fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in fields}
        return cls(**filtered)

    @classmethod
    def from_path(cls, path: str | Path) -> GlimmerConfig:
        """Load `GlimmerConfig` from a `glimmer-lamq-1` directory or HF `config.json`."""
        p = Path(path).expanduser()
        if p.is_file():
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        manifest_path = p / "lamq_glimmer_manifest.json"
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data.get("config"), dict):
                return cls.from_dict(data)
        cfg_path = p / "config.json"
        if cfg_path.is_file():
            return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        raise FileNotFoundError(f"No lamq_glimmer_manifest.json or config.json found in {p}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        out = asdict(self)
        if out["target_layer_ids"] is not None:
            out["target_layer_ids"] = list(out["target_layer_ids"])
        if out["trellis"] is None:
            out.pop("trellis", None)
        return out

    def is_sliding_layer(self, layer_idx: int) -> bool:
        assert self.layer_types is not None
        return self.layer_types[layer_idx] == "sliding_attention"

    def layer_uses_rope(self, layer_idx: int) -> bool:
        assert self.layer_rope_theta is not None
        return bool(self.layer_rope_theta[layer_idx])

    @property
    def sliding_layer_indices(self) -> tuple[int, ...]:
        assert self.layer_types is not None
        return tuple(i for i, t in enumerate(self.layer_types) if t == "sliding_attention")

    @property
    def global_layer_indices(self) -> tuple[int, ...]:
        assert self.layer_types is not None
        return tuple(i for i, t in enumerate(self.layer_types) if t != "sliding_attention")

    @property
    def num_sliding_layers(self) -> int:
        return len(self.sliding_layer_indices)

    @property
    def num_global_layers(self) -> int:
        return len(self.global_layer_indices)

    @property
    def effective_target_layer_ids(self) -> tuple[int, ...]:
        """DFlash-2 tapped `LayerInputs` layer indices clipped to this model's layer count."""
        if self.target_layer_ids is not None:
            valid = tuple(i for i in self.target_layer_ids if 0 <= i < self.num_hidden_layers)
            return valid
        if self.num_hidden_layers >= 50:
            return GLIMMER_DEFAULT_TARGET_LAYER_IDS
        valid = tuple(i for i in GLIMMER_DEFAULT_TARGET_LAYER_IDS if 0 <= i < self.num_hidden_layers)
        if valid:
            return valid
        return (0,) if self.num_hidden_layers > 0 else ()

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        if self.eos_token_id is None:
            return ()
        if isinstance(self.eos_token_id, int):
            return (int(self.eos_token_id),)
        return tuple(int(x) for x in self.eos_token_id)

    @property
    def has_trellis(self) -> bool:
        return bool(self.trellis)

    def trellis_n_for(self, module_path: str) -> int | None:
        """Look up Sushi STQ rate `n` (`40/48/56/64`) for a raw or normalized module path."""
        if not self.trellis:
            return None
        return self.trellis.get(normalize_glimmer_module_path(module_path))

    def trellis_rates(self) -> tuple[int, ...]:
        """Return sorted unique STQ rate integers `n` configured across this model."""
        if not self.trellis:
            return ()
        return tuple(sorted(set(int(v) for v in self.trellis.values())))

    def affine_quant_for(self, module_path: str) -> tuple[int, int] | None:
        """Look up `(bits, group_size)` override in `quantization` (for mixed affine checkpoints like `precisit`)."""
        qcfg = self.quantization
        if not isinstance(qcfg, dict):
            return None
        sub = qcfg.get(normalize_glimmer_module_path(module_path))
        if sub is False:
            return None
        override = sub if isinstance(sub, dict) else {}
        bits = override.get("bits", qcfg.get("bits"))
        if bits is None:
            return None
        return int(bits), int(override.get("group_size", qcfg.get("group_size", 64)))


__all__ = [
    "GLIMMER_BOS_TOKEN_ID",
    "GLIMMER_DEFAULT_TARGET_LAYER_IDS",
    "GLIMMER_EOM_TOKEN_ID",
    "GLIMMER_EOS_TOKEN_IDS",
    "GLIMMER_MASK_TOKEN_ID",
    "GLIMMER_PAD_TOKEN_ID",
    "GLIMMER_SPECIAL_TOKEN_START",
    "GlimmerConfig",
    "normalize_glimmer_module_path",
]
