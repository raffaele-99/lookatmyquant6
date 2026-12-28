"""Synthetic prefill policy and native Metal residency lifecycle tests."""

import ctypes
import mmap
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx.mistral5.cache import prefill_buffer_runs, prefill_packing, prefill_wired_min_seq


@pytest.mark.parametrize(
    ("pages", "width", "limit", "expected"),
    [
        ([5, 4, 3, 2, 1, 0], 2, 12, [(0, 2), (2, 4), (4, 6)]),
        ([6, 1, 3, 5, 7, 2, 9], 3, 12, [(1, 4), (5, 8)]),
        ([0, 2, 5, 6, 9, 11], 2, 12, []),
        ([0, 1, 2, 3], 1, 2, [(0, 1), (1, 2)]),
        ([0, 1, 2, 3], 1, 1, []),
    ],
)
def test_prefill_buffer_runs(pages, width, limit, expected):
    before = pages.copy()
    assert prefill_buffer_runs(pages, width, limit) == expected
    assert pages == before


def test_packed_workspace_limits_without_allocating_large_buffers(monkeypatch):
    monkeypatch.setenv("LAMQ_M5_PERM_HYB", "1")
    monkeypatch.setenv("LAMQ_M5_DIRECT_PACKED", "1")
    monkeypatch.setenv("LAMQ_M5_SRAM512", "0")

    def packing(tokens, *, mpp=True, ram=24, bf16=True):
        return prefill_packing(
            tokens, 10, 768, 4096, 1e-5, bf16=bf16, mpp=mpp, total_ram=ram << 30
        )

    max_tokens = (520 << 20) // (10 * 768 * 2)
    for tokens in (16384, 32768, max_tokens):
        assert packing(tokens) == (True, True)
    assert packing(max_tokens + 1) == (False, False)
    assert packing(16384, ram=18) == (False, False)
    assert packing(16384, bf16=False) == (False, False)
    assert packing(16384, mpp=False) == (True, False)
    monkeypatch.setenv("LAMQ_M5_DIRECT_PACKED", "0")
    assert packing(16384) == (True, False)
    monkeypatch.setenv("LAMQ_M5_DIRECT_PACKED", "1")
    monkeypatch.setenv("LAMQ_M5_SRAM512", "1")
    assert packing(16384) == (True, False)
    monkeypatch.setenv("LAMQ_M5_PERM_HYB", "0")
    assert packing(16384) == (False, False)


def test_clean_mmap_prefill_wired_min_seq(monkeypatch):
    key = "LAMQ_M5_PREFILL_WIRED_MIN_SEQ"
    monkeypatch.delenv(key, raising=False)
    arena = SimpleNamespace(_mmap_target_bytes=1)
    assert prefill_wired_min_seq(arena) == 8192
    assert prefill_wired_min_seq(None) == 8192
    assert prefill_wired_min_seq(SimpleNamespace()) == 8192
    assert prefill_wired_min_seq(SimpleNamespace(_mmap_target_bytes=0)) == 8192
    for value in ("", "invalid", "-1"):
        monkeypatch.setenv(key, value)
        assert prefill_wired_min_seq(arena) == 8192
    for value in ("0", " 16384 ", str(sys.maxsize)):
        monkeypatch.setenv(key, value)
        assert prefill_wired_min_seq(arena) == int(value)
        assert prefill_wired_min_seq(None) == 8192


def test_evict_streamed_ubc_clears_file_cache(tmp_path):
    if sys.platform != "darwin":
        pytest.skip("Darwin-only XNU UBC msync(MS_INVALIDATE) check")
    from runtime_mlx.mistral5.model import _evict_ubc_file, _mmap_is_warm, _warm_mmap_active

    path = tmp_path / "streamed_layer.bin"
    path.write_bytes(bytes(range(256)) * 2048)  # 512 KiB
    with path.open("rb") as f:
        fd = f.fileno()
        with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mm:
            _warm_mmap_active(fd, mm)
            assert _mmap_is_warm(mm, threshold=0.95) is True
            _evict_ubc_file(mm)
            assert _mmap_is_warm(mm, threshold=0.10) is False


@pytest.fixture(scope="module")
def residency_lib(tmp_path_factory):
    """Rebuild the native library and residency probes with warnings as errors."""
    if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 26:
        pytest.skip("Requires the macOS Metal 4 SDK and runtime")
    runtime = Path(__file__).resolve().parents[2] / "runtime_mlx"
    core = runtime / "common" / "native_metal"
    native = runtime / "mistral5" / "native"
    out = tmp_path_factory.mktemp("metal") / "liblamq_mistral5_metal.dylib"
    build = subprocess.run(
        [
            "clang++", "-std=c++20", "-O3", "-fobjc-arc", "-shared", "-fPIC", "-Werror",
            "-framework", "Metal", "-framework", "Foundation", "-I", str(core),
            str(core / "lamq_metal_core.mm"), str(native / "mistral5_metal.mm"),
            str(Path(__file__).with_name("metal_residency.mm")), "-o", str(out),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert build.returncode == 0, build.stderr
    assert "warning:" not in build.stderr, build.stderr
    lib = ctypes.CDLL(str(out))
    lib.test_file_residency.argtypes = []
    lib.test_file_residency.restype = ctypes.c_int
    lib.test_mapped_file_residency.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.test_mapped_file_residency.restype = ctypes.c_int
    return lib


def test_native_file_residency_lifecycle(residency_lib):
    """Check the exact Metal calls across repeated suspension, reuse and destruction."""
    line = residency_lib.test_file_residency()
    assert line == 0, f"Failed residency check at metal_residency.mm line {line}"


def test_metal4_keeps_read_only_mapping_across_suspend(residency_lib, tmp_path):
    path = tmp_path / "experts.bin"
    path.write_bytes(bytes(4 * mmap.PAGESIZE))
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        ptr = np.frombuffer(mm, dtype=np.uint32).ctypes.data
        line = residency_lib.test_mapped_file_residency(ptr, len(mm))
    if line == -1:
        pytest.skip("No Metal 4 device available")
    assert line == 0, f"Failed residency check at metal_residency.mm line {line}"
