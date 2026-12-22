"""Apple Silicon MLX runtime for LookAtMyQuant packed models."""

from .model_config import (
    ModelDefaults,
    SamplingDefaults,
    model_defaults_for_family,
    model_defaults_for_format,
)
from .runtime import (
    Chunk,
    GenerationResult,
    Runtime,
    detect_format,
    encode_messages,
    encode_prompt,
    inspect_model,
    load,
    resolve_path,
)

_SENTINEL_EXPORTS = (
    "AuditVerdict",
    "Sentinel",
    "TargetProfile",
    "TargetTelemetryTap",
    "TelemetryCapture",
    "attach_telemetry",
    "onboard_target",
)


def __getattr__(name: str):
    if name in _SENTINEL_EXPORTS:
        from .legacy import sentinel

        return getattr(sentinel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AuditVerdict",
    "Chunk",
    "GenerationResult",
    "ModelDefaults",
    "Runtime",
    "SamplingDefaults",
    "Sentinel",
    "TargetProfile",
    "TargetTelemetryTap",
    "TelemetryCapture",
    "attach_telemetry",
    "detect_format",
    "encode_messages",
    "encode_prompt",
    "inspect_model",
    "load",
    "model_defaults_for_family",
    "model_defaults_for_format",
    "onboard_target",
    "resolve_path",
]
