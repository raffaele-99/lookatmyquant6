"""Fast, dependency-free macOS entire-system physical RAM and swap telemetry."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Mach <mach/host_info.h> HOST_VM_INFO64 flavor.
_HOST_VM_INFO64 = 4

# XNU <sys/kern_memorystatus.h> VM pressure levels.
_PRESSURE_LEVEL_LABELS: dict[int, str] = {
    1: "normal",
    2: "warning",
    4: "critical",
}


class _VMStatistics64(ctypes.Structure):
    """macOS rev1 `vm_statistics64_data_t` (38 x uint32 = 152 bytes)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _XswUsage(ctypes.Structure):
    """macOS `<sys/sysctl.h>` `struct xsw_usage` returned by `vm.swapusage`."""

    _fields_ = [
        ("total", ctypes.c_uint64),
        ("avail", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("pagesize", ctypes.c_uint32),
        ("encrypted", ctypes.c_int32),
    ]


_HOST_VM_INFO64_COUNT = ctypes.sizeof(_VMStatistics64) // ctypes.sizeof(ctypes.c_uint32)

_LIBSYSTEM_LOCK = threading.Lock()
_LIBSYSTEM: Any = None
_LIBSYSTEM_CHECKED = False
_MACH_HOST_PORT: int = 0
_HW_TOTAL_BYTES: int = 0
_HW_PAGE_SIZE: int = 16384


def _load_libsystem() -> Any:
    global _LIBSYSTEM, _LIBSYSTEM_CHECKED, _MACH_HOST_PORT, _HW_TOTAL_BYTES, _HW_PAGE_SIZE
    if _LIBSYSTEM_CHECKED:
        return _LIBSYSTEM
    with _LIBSYSTEM_LOCK:
        if _LIBSYSTEM_CHECKED:
            return _LIBSYSTEM
        if sys.platform != "darwin":
            _LIBSYSTEM_CHECKED = True
            return None
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.mach_host_self.argtypes = []
            lib.mach_host_self.restype = ctypes.c_uint32
            lib.host_statistics64.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics64.restype = ctypes.c_int
            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int
            # Cache the host send right and immutable hardware constants once so polling
            # never leaks Mach port user references (`mach_host_self` increments urefs).
            _MACH_HOST_PORT = int(lib.mach_host_self())
            _HW_TOTAL_BYTES = _sysctl_u64(lib, b"hw.memsize")
            _HW_PAGE_SIZE = _sysctl_u64(lib, b"hw.pagesize") or 16384
            _LIBSYSTEM = lib
        except Exception:
            _LIBSYSTEM = None
        finally:
            _LIBSYSTEM_CHECKED = True
        return _LIBSYSTEM


@dataclass(frozen=True)
class SystemMemory:
    """Snapshot of entire-system physical RAM, swap, and memory pressure."""

    total_bytes: int = 0
    used_bytes: int = 0
    app_bytes: int = 0
    wired_bytes: int = 0
    compressed_bytes: int = 0
    cached_files_bytes: int = 0
    free_bytes: int = 0
    available_bytes: int = 0
    swap_total_bytes: int = 0
    swap_used_bytes: int = 0
    swap_free_bytes: int = 0
    pressure: str = "unknown"
    free_percent: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sysctl_u64(lib: Any, name: bytes) -> int:
    val = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if lib.sysctlbyname(name, ctypes.byref(val), ctypes.byref(size), None, 0) == 0:
        return int(val.value)
    return 0


def _sysctl_i32(lib: Any, name: bytes) -> int | None:
    val = ctypes.c_int32(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if lib.sysctlbyname(name, ctypes.byref(val), ctypes.byref(size), None, 0) == 0:
        return int(val.value)
    return None


def _read_darwin_memory() -> SystemMemory | None:
    lib = _load_libsystem()
    if lib is None:
        return None
    try:
        total_bytes = _HW_TOTAL_BYTES or _sysctl_u64(lib, b"hw.memsize")
        page_size = _HW_PAGE_SIZE or _sysctl_u64(lib, b"hw.pagesize") or 16384

        vm = _VMStatistics64()
        count = ctypes.c_uint32(_HOST_VM_INFO64_COUNT)
        rc_vm = lib.host_statistics64(
            _MACH_HOST_PORT,
            _HOST_VM_INFO64,
            ctypes.byref(vm),
            ctypes.byref(count),
        )
        if rc_vm != 0:
            return None

        # Activity Monitor physical RAM breakdown:
        #   App Memory   = (anonymous internal - purgeable) * page_size
        #   Wired        = wire_count * page_size
        #   Compressed   = compressor_page_count * page_size
        #   Memory Used  = App + Wired + Compressed
        #   Cached Files = (file-backed external + purgeable) * page_size
        #   Free         = (free_count - speculative_count) * page_size
        #   Available    = total - used (free + speculative + reclaimable file/purgeable)
        app_bytes = max(0, int(vm.internal_page_count) - int(vm.purgeable_count)) * page_size
        wired_bytes = int(vm.wire_count) * page_size
        compressed_bytes = int(vm.compressor_page_count) * page_size
        raw_used = app_bytes + wired_bytes + compressed_bytes
        used_bytes = min(total_bytes, raw_used) if total_bytes > 0 else raw_used
        cached_files_bytes = (int(vm.external_page_count) + int(vm.purgeable_count)) * page_size
        free_bytes = max(0, int(vm.free_count) - int(vm.speculative_count)) * page_size
        available_bytes = max(0, total_bytes - used_bytes) if total_bytes > 0 else (free_bytes + cached_files_bytes)

        xsw = _XswUsage()
        xsw_size = ctypes.c_size_t(ctypes.sizeof(xsw))
        if lib.sysctlbyname(b"vm.swapusage", ctypes.byref(xsw), ctypes.byref(xsw_size), None, 0) == 0:
            swap_total = int(xsw.total)
            swap_used = int(xsw.used)
            swap_free = int(xsw.avail)
        else:
            swap_total = swap_used = swap_free = 0

        pressure_raw = _sysctl_i32(lib, b"kern.memorystatus_vm_pressure_level")
        pressure = _PRESSURE_LEVEL_LABELS.get(pressure_raw, "unknown") if pressure_raw is not None else "unknown"

        level_raw = _sysctl_i32(lib, b"kern.memorystatus_level")
        if level_raw is not None:
            free_percent: int | None = max(0, min(100, int(level_raw)))
        elif total_bytes > 0:
            free_percent = max(0, min(100, int(round((available_bytes * 100.0) / total_bytes))))
        else:
            free_percent = None

        return SystemMemory(
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            app_bytes=app_bytes,
            wired_bytes=wired_bytes,
            compressed_bytes=compressed_bytes,
            cached_files_bytes=cached_files_bytes,
            free_bytes=free_bytes,
            available_bytes=available_bytes,
            swap_total_bytes=swap_total,
            swap_used_bytes=swap_used,
            swap_free_bytes=swap_free,
            pressure=pressure,
            free_percent=free_percent,
        )
    except Exception:
        return None


def _read_proc_meminfo(path: Path = Path("/proc/meminfo")) -> SystemMemory | None:
    if not path.is_file():
        return None
    try:
        vals: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                mult = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
                vals[key.strip()] = int(parts[0]) * mult
        total = vals.get("MemTotal", 0)
        free = vals.get("MemFree", 0)
        avail = vals.get("MemAvailable", free)
        cached = vals.get("Cached", 0) + vals.get("Buffers", 0)
        used = max(0, total - avail)
        swap_total = vals.get("SwapTotal", 0)
        swap_free = vals.get("SwapFree", 0)
        swap_used = max(0, swap_total - swap_free)
        free_pct = max(0, min(100, int(round((avail * 100.0) / total)))) if total > 0 else None
        return SystemMemory(
            total_bytes=total,
            used_bytes=used,
            app_bytes=used,
            wired_bytes=0,
            compressed_bytes=0,
            cached_files_bytes=cached,
            free_bytes=free,
            available_bytes=avail,
            swap_total_bytes=swap_total,
            swap_used_bytes=swap_used,
            swap_free_bytes=swap_free,
            pressure="unknown",
            free_percent=free_pct,
        )
    except OSError:
        return None


def _read_posix_fallback() -> SystemMemory:
    try:
        total = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        total = 0
    return SystemMemory(total_bytes=max(0, total))


def read_system_memory() -> SystemMemory:
    """Return entire-system RAM, swap, and pressure metrics with safe cross-platform fallback."""
    if sys.platform == "darwin":
        snap = _read_darwin_memory()
        if snap is not None:
            return snap
    proc_snap = _read_proc_meminfo()
    if proc_snap is not None:
        return proc_snap
    return _read_posix_fallback()
