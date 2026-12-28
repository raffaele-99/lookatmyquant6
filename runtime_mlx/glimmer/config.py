"""Configuration parser for Muse Glimmer 1.5 (HF, VLM nested, and `glimmer-lamq-1`)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GLIMMER_DEFAULT_TARGET_LAYER_IDS: tuple[int, ...] = (1, 13, 25, 37, 49)


def _default_layer_types(num_hidden_layers: int) -> list[str]:
    pat = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    return (pat * (num_hidden_layers // 4 + 1))[:num_hidden_layers]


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

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> GlimmerConfig:
        """Parse top-level HF `config.json`, VLM nested `text_config`, or `glimmer-lamq-1` manifests."""
        if not isinstance(params, dict):
            raise ValueError("GlimmerConfig.from_dict expects a dictionary")
        raw = dict(params)
        # Unwrap `lamq_glimmer_manifest.json` payloads carrying nested `config`.
        if "config" in raw and isinstance(raw["config"], dict):
            nested_cfg = dict(raw["config"])
            for carry in ("quantization", "target_layer_ids"):
                if carry in raw and carry not in nested_cfg:
                    nested_cfg[carry] = raw[carry]
            raw = nested_cfg
        # Meta's multimodal checkpoint nests language-model fields under `text_config`.
        if "text_config" in raw and isinstance(raw["text_config"], dict):
            merged = dict(raw)
            merged.update(raw["text_config"])
            if "quantization" in raw and "quantization" not in merged:
                merged["quantization"] = raw["quantization"]
            raw = merged
        if "quantization" not in raw and isinstance(raw.get("quantization_config"), dict):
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


__all__ = [
    "GLIMMER_DEFAULT_TARGET_LAYER_IDS",
    "GlimmerConfig",
]
