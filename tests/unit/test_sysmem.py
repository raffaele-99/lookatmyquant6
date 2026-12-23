"""Tests for dependency-free macOS entire-system RAM/swap telemetry (`runtime_mlx/common/sysmem.py`)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

from runtime_mlx.common.sysmem import (
    _HOST_VM_INFO64_COUNT,
    SystemMemory,
    _read_proc_meminfo,
    _VMStatistics64,
    _XswUsage,
    read_system_memory,
)


def test_ctypes_struct_layouts_match_macos_sdk() -> None:
    assert ctypes.sizeof(_VMStatistics64) == 152
    assert _HOST_VM_INFO64_COUNT == 38
    assert ctypes.sizeof(_XswUsage) == 32


def test_read_system_memory_returns_consistent_snapshot() -> None:
    snap = read_system_memory()
    assert isinstance(snap, SystemMemory)
    d = snap.to_dict()
    expected_keys = {
        "total_bytes",
        "used_bytes",
        "app_bytes",
        "wired_bytes",
        "compressed_bytes",
        "cached_files_bytes",
        "free_bytes",
        "available_bytes",
        "swap_total_bytes",
        "swap_used_bytes",
        "swap_free_bytes",
        "pressure",
        "free_percent",
    }
    assert set(d.keys()) == expected_keys
    assert snap.total_bytes >= 0
    assert snap.used_bytes >= 0
    assert snap.available_bytes >= 0
    assert snap.swap_total_bytes >= 0
    assert snap.swap_used_bytes >= 0
    assert snap.swap_free_bytes >= 0
    assert snap.pressure in ("normal", "warning", "critical", "unknown")

    if sys.platform == "darwin":
        assert snap.total_bytes > 0
        assert snap.used_bytes > 0
        assert snap.used_bytes <= snap.total_bytes
        assert snap.available_bytes == snap.total_bytes - snap.used_bytes
        assert snap.wired_bytes > 0
        assert snap.pressure in ("normal", "warning", "critical")
        assert isinstance(snap.free_percent, int) and 0 <= snap.free_percent <= 100


def test_proc_meminfo_fallback_parser(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "\n".join([
            "MemTotal:       16777216 kB",
            "MemFree:         2097152 kB",
            "MemAvailable:    6291456 kB",
            "Buffers:          524288 kB",
            "Cached:          3670016 kB",
            "SwapTotal:       4194304 kB",
            "SwapFree:        3145728 kB",
        ]) + "\n",
        encoding="utf-8",
    )
    snap = _read_proc_meminfo(meminfo)
    assert snap is not None
    assert snap.total_bytes == 16 * (1 << 30)
    assert snap.available_bytes == 6 * (1 << 30)
    assert snap.used_bytes == 10 * (1 << 30)
    assert snap.free_bytes == 2 * (1 << 30)
    assert snap.cached_files_bytes == 4 * (1 << 30)
    assert snap.swap_total_bytes == 4 * (1 << 30)
    assert snap.swap_used_bytes == 1 * (1 << 30)
    assert snap.swap_free_bytes == 3 * (1 << 30)
    assert snap.pressure == "unknown"
    assert snap.free_percent == 38


def test_import_runtime_mlx_does_not_require_mlx() -> None:
    script = (
        "import sys; "
        "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import runtime_mlx; "
        "assert 'mlx' not in runtime_mlx.__dict__"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
