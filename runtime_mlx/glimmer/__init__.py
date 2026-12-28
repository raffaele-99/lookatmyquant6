"""Native Apple Silicon MLX runtime package for Muse Glimmer 1.5 (`glimmer-lamq-1`)."""
from __future__ import annotations

from .bundle import (
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_HF_FORMAT,
    GLIMMER_MANIFEST_FILE,
    GlimmerBundleInfo,
    default_glimmer_kv_mode,
    inspect_glimmer,
    inspect_glimmer_dict,
    is_glimmer_bundle,
    is_glimmer_dir,
    is_hf_glimmer_dir,
)
from .cache import GLIMMER_KV_MODES, GlimmerKVCache, normalize_glimmer_kv_mode
from .config import GLIMMER_DEFAULT_TARGET_LAYER_IDS, GlimmerConfig
from .generate import (
    GlimmerGenerationChunk,
    GlimmerGenerationStats,
    GlimmerGenerator,
    generate_glimmer,
    stream_glimmer,
)
from .model import (
    CenteredRMSNorm,
    GlimmerAttention,
    GlimmerDecoderLayer,
    GlimmerLinear,
    GlimmerMLP,
    GlimmerModel,
    GlimmerNativeDecodeEngineProtocol,
    HotEmbedProtocol,
    load_glimmer,
    load_glimmer_drafter,
    load_glimmer_model,
)
from .prompt_cache import GlimmerPromptCache, glimmer_disk_fingerprint
from .repack import repack_glimmer

FORMATS = (GLIMMER_BUNDLE_FORMAT, GLIMMER_HF_FORMAT)

__all__ = [
    "FORMATS",
    "GLIMMER_BUNDLE_FORMAT",
    "GLIMMER_DEFAULT_TARGET_LAYER_IDS",
    "GLIMMER_HF_FORMAT",
    "GLIMMER_KV_MODES",
    "GLIMMER_MANIFEST_FILE",
    "CenteredRMSNorm",
    "GlimmerAttention",
    "GlimmerBundleInfo",
    "GlimmerConfig",
    "GlimmerDecoderLayer",
    "GlimmerGenerationChunk",
    "GlimmerGenerationStats",
    "GlimmerGenerator",
    "GlimmerKVCache",
    "GlimmerLinear",
    "GlimmerMLP",
    "GlimmerModel",
    "GlimmerNativeDecodeEngineProtocol",
    "GlimmerPromptCache",
    "HotEmbedProtocol",
    "default_glimmer_kv_mode",
    "generate_glimmer",
    "glimmer_disk_fingerprint",
    "inspect_glimmer",
    "inspect_glimmer_dict",
    "is_glimmer_bundle",
    "is_glimmer_dir",
    "is_hf_glimmer_dir",
    "load_glimmer",
    "load_glimmer_drafter",
    "load_glimmer_model",
    "normalize_glimmer_kv_mode",
    "repack_glimmer",
    "stream_glimmer",
]
