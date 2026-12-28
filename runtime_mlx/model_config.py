"""Per-model default configuration structs for sampling, context, and family metadata."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SamplingDefaults:
    """Recommended default decoding parameters for a model family."""

    temp: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0

    def resolve(
        self,
        *,
        temp: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
    ) -> SamplingDefaults:
        """Return effective sampling parameters with `None` fields filled from defaults."""
        return SamplingDefaults(
            temp=self.temp if temp is None else float(temp),
            top_p=self.top_p if top_p is None else float(top_p),
            top_k=self.top_k if top_k is None else int(top_k),
            min_p=self.min_p if min_p is None else float(min_p),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelDefaults:
    """Canonical per-model family defaults used by CLI, HTTP server, and Python `Runtime`."""

    family: str
    default_context: int
    sampling: SamplingDefaults
    default_reasoning_effort: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "default_context": self.default_context,
            "default_reasoning_effort": self.default_reasoning_effort,
            "sampling": self.sampling.to_dict(),
        }


# Qwen4-35B-A3B official thinking-mode sampling defaults (temp=1.0, top_p=0.95, top_k=20).
QWEN4_DEFAULTS = ModelDefaults(
    family="qwen4",
    default_context=262144,
    sampling=SamplingDefaults(temp=1.0, top_p=0.95, top_k=20, min_p=0.0),
    default_reasoning_effort="medium",
)

# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) official sampling defaults (temp=1.0, top_p=1.0, min_p=0.005).
MISTRAL5_DEFAULTS = ModelDefaults(
    family="mistral5",
    default_context=131072,
    sampling=SamplingDefaults(temp=1.0, top_p=1.0, top_k=0, min_p=0.005),
    default_reasoning_effort="medium",
)

# Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B) Apple Silicon defaults (128K default server context).
GLIMMER_DEFAULTS = ModelDefaults(
    family="glimmer",
    default_context=131072,
    sampling=SamplingDefaults(temp=0.7, top_p=0.95, top_k=0, min_p=0.0),
    default_reasoning_effort="medium",
)

# Liquid AI LFM3-1.7B official general/assistant sampling defaults (temp=0.1, top_p=1.0, top_k=50).
LFM3_DEFAULTS = ModelDefaults(
    family="lfm3",
    default_context=131072,
    sampling=SamplingDefaults(temp=0.1, top_p=1.0, top_k=50, min_p=0.0),
    default_reasoning_effort="off",
)

# Fermion Research Neutrino-2 official sampling defaults (temp=0.6, top_p=0.95, effort=medium).
NEUTRINO2_DEFAULTS = ModelDefaults(
    family="neutrino2",
    default_context=131072,
    sampling=SamplingDefaults(temp=0.6, top_p=0.95, top_k=0, min_p=0.0),
    default_reasoning_effort="medium",
)

# Generic compact MLX-LM checkpoints.
MLX_LM_DEFAULTS = ModelDefaults(
    family="mlx_lm",
    default_context=65536,
    sampling=SamplingDefaults(temp=0.7, top_p=0.95, top_k=40, min_p=0.0),
    default_reasoning_effort="off",
)

# Legacy / unrecognised checkpoints retain greedy decoding unless overridden.
LEGACY_DEFAULTS = ModelDefaults(
    family="legacy",
    default_context=32768,
    sampling=SamplingDefaults(temp=0.0, top_p=1.0, top_k=0, min_p=0.0),
    default_reasoning_effort="medium",
)

MODEL_DEFAULTS_BY_FORMAT: dict[str, ModelDefaults] = {
    "qwen4-packed-1": QWEN4_DEFAULTS,
    "qwen4-packed-1-split": QWEN4_DEFAULTS,
    "mistral5-nano-lamq-v1": MISTRAL5_DEFAULTS,
    "mistral5-nano-lamq-mixed-v1": MISTRAL5_DEFAULTS,
    "glimmer-lamq-1": GLIMMER_DEFAULTS,
    "muse_glimmer": GLIMMER_DEFAULTS,
    "mlx-lm": MLX_LM_DEFAULTS,
    "fermion-neutrino2": NEUTRINO2_DEFAULTS,
}

MODEL_DEFAULTS_BY_FAMILY: dict[str, ModelDefaults] = {
    "qwen4": QWEN4_DEFAULTS,
    "mistral5": MISTRAL5_DEFAULTS,
    "glimmer": GLIMMER_DEFAULTS,
    "muse_glimmer": GLIMMER_DEFAULTS,
    "lfm3": LFM3_DEFAULTS,
    "neutrino2": NEUTRINO2_DEFAULTS,
    "mlx_lm": MLX_LM_DEFAULTS,
    "legacy": LEGACY_DEFAULTS,
}


def model_defaults_for_format(fmt: str | None, *, model_type: str | None = None) -> ModelDefaults:
    """Return canonical `ModelDefaults` for a detected checkpoint format string."""
    if fmt == "mlx-lm" and model_type:
        by_type = MODEL_DEFAULTS_BY_FAMILY.get(model_type.strip().lower())
        if by_type is not None:
            return by_type
    if not fmt:
        return LEGACY_DEFAULTS
    return MODEL_DEFAULTS_BY_FORMAT.get(fmt, LEGACY_DEFAULTS)


def model_defaults_for_family(family: str | None) -> ModelDefaults:
    """Return canonical `ModelDefaults` for a model family (`qwen4`, `mistral5`, `glimmer`, `lfm3`, `mlx_lm`, `legacy`)."""
    if not family:
        return LEGACY_DEFAULTS
    return MODEL_DEFAULTS_BY_FAMILY.get(family.strip().lower(), LEGACY_DEFAULTS)
