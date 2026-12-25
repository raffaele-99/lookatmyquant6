"""Model-agnostic Objective-C++ / Metal 4 native decode runtime primitives."""
from __future__ import annotations

from .loader import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    LamqSampleCfg,
    cache_dir,
    compile_objc_dylib,
    get_common_metal_ctx,
    load_common_metal_lib,
    mlx_prefill_wired_scope,
    mx_ptr_view,
    native_metal_enabled,
)

__all__ = [
    "NATIVE_METAL_DIR",
    "LamqPtrView",
    "LamqSampleCfg",
    "cache_dir",
    "compile_objc_dylib",
    "get_common_metal_ctx",
    "load_common_metal_lib",
    "mlx_prefill_wired_scope",
    "mx_ptr_view",
    "native_metal_enabled",
]
