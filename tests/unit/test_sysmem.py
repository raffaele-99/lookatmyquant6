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


def test_darwin_mach_host_port_refcount_does_not_leak() -> None:
    if sys.platform != "darwin":
        return
    # Warm up one-time libSystem + host port initialization.
    snap0 = read_system_memory()
    assert snap0.total_bytes > 0

    from runtime_mlx.common import sysmem as sm

    lib = sm._load_libsystem()
    assert lib is not None and sm._MACH_HOST_PORT > 0
    lib.mach_port_get_refs.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mach_port_get_refs.restype = ctypes.c_int
    task_port = ctypes.c_uint32.in_dll(lib, "mach_task_self_").value
    refs_before = ctypes.c_uint32(0)
    assert lib.mach_port_get_refs(task_port, sm._MACH_HOST_PORT, 0, ctypes.byref(refs_before)) == 0

    for _ in range(200):
        s = read_system_memory()
        assert s.total_bytes == snap0.total_bytes

    refs_after = ctypes.c_uint32(0)
    assert lib.mach_port_get_refs(task_port, sm._MACH_HOST_PORT, 0, ctypes.byref(refs_after)) == 0
    assert refs_after.value == refs_before.value


def test_darwin_cold_init_lock_calls_mach_host_self_once() -> None:
    if sys.platform != "darwin":
        return
    import threading
    from unittest.mock import patch
    from runtime_mlx.common import sysmem as sm

    # Warm up so we know the task port and existing lib handle to restore cleanly.
    sm._load_libsystem()
    saved = (sm._LIBSYSTEM, sm._LIBSYSTEM_CHECKED, sm._MACH_HOST_PORT, sm._HW_TOTAL_BYTES, sm._HW_PAGE_SIZE)

    cdll_calls = [0]
    orig_cdll = ctypes.CDLL
    barrier = threading.Barrier(8, timeout=5.0)

    def _counting_cdll(path: str):
        cdll_calls[0] += 1
        return orig_cdll(path)

    try:
        sm._LIBSYSTEM = None
        sm._LIBSYSTEM_CHECKED = False
        sm._MACH_HOST_PORT = 0

        results: list[object] = []
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                barrier.wait()
                results.append(sm._load_libsystem())
            except BaseException as exc:
                errors.append(exc)

        with patch.object(ctypes, "CDLL", side_effect=_counting_cdll):
            threads = [threading.Thread(target=_worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

        assert not errors, errors
        assert len(results) == 8 and all(r is results[0] and r is not None for r in results)
        assert cdll_calls[0] == 1, f"expected single locked cold init, got {cdll_calls[0]}"
        assert sm._MACH_HOST_PORT > 0
        # Deallocate the one extra send right acquired by this test so process urefs stay exact.
        lib = sm._LIBSYSTEM
        lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.mach_port_deallocate.restype = ctypes.c_int
        task_port = ctypes.c_uint32.in_dll(lib, "mach_task_self_").value
        assert lib.mach_port_deallocate(task_port, sm._MACH_HOST_PORT) == 0
    finally:
        sm._LIBSYSTEM, sm._LIBSYSTEM_CHECKED, sm._MACH_HOST_PORT, sm._HW_TOTAL_BYTES, sm._HW_PAGE_SIZE = saved


def test_import_runtime_mlx_does_not_require_mlx() -> None:
    script = (
        "import sys; "
        "sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "import runtime_mlx; "
        "assert 'mlx' not in runtime_mlx.__dict__"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
