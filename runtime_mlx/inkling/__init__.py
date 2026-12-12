"""Apple Silicon MLX runtime for packed Inkling-2-Mini models and 4-bit DSpark speculative decoding."""
from __future__ import annotations

import importlib

_EXPORTS: dict[str, str] = {
    "BatchSequence": ".batch",
    "ContinuousBatchScheduler": ".batch",
    "PagedInklingPool": ".batch",
    "forward_batched": ".batch",
    "generate_batch": ".batch",
    "DSparkDrafterMLX": ".drafter",
    "quantize_mtp_to_4bit": ".drafter",
    "resolve_drafter_files": ".drafter",
    "PromptCache": ".generate",
    "generate_dspark": ".generate",
    "generate_serial": ".generate",
    "stream_dspark": ".generate",
    "stream_serial": ".generate",
    "Inkling2Cache": ".model",
    "Inkling2Config": ".model",
    "Inkling2LoopPackedMLX": ".model",
    "Inkling2MLXModel": ".model",
    "load_inkling": ".model",
    "L18FlashMemory": ".split",
    "L18State": ".split",
    "SplitStore": ".split",
}


def __getattr__(name: str):
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_EXPORTS)
