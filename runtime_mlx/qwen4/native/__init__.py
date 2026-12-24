"""Pure Objective-C++ / Metal 4 single-CB native decode runtime for Qwen4-35B-A3B."""
from .native_decode import Qwen4NativeEngine, can_use_native_qwen4, can_use_native_qwen4_drafters

__all__ = ["Qwen4NativeEngine", "can_use_native_qwen4", "can_use_native_qwen4_drafters"]
