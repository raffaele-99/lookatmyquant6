"""Zero-dependency Objective-C++ / Metal 4 runtime loader and zero-copy MLX buffer bridge.

Compiles Objective-C++ (`.mm`) sources lazily into `~/.cache/lamq6` with SHA-256 keying
and compiles Metal 4 (`.metal`) shaders via Apple's Metal framework + persistent
`MTLBinaryArchive` (zero third-party deps, zero offline MetalToolchain CLI required).
"""
from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import platform
import subprocess
import tempfile
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import numpy as np

NATIVE_METAL_DIR = Path(__file__).resolve().parent


class LamqPtrView(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_uint64), ("nbytes", ctypes.c_uint64)]


class LamqSampleCfg(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_uint32),
        ("V", ctypes.c_uint32),
        ("temp", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_parts", ctypes.c_uint32),
    ]


def native_metal_enabled() -> bool:
    """Return True when running on macOS arm64 with native Metal 4 decode enabled."""
    if os.environ.get("LAMQ_DISABLE_NATIVE_METAL", "0").strip().lower() in ("1", "true", "yes", "on"):
        return False
    return platform.system() == "Darwin" and platform.machine().lower() == "arm64"


@contextmanager
def mlx_prefill_wired_scope(
    length: int,
    *,
    total_seq: int = 0,
    native_engines: Iterable[Any] = (),
    min_wired_seq: int = 49152,
    wired_headroom_bytes: int = 0,
):
    """Hand off residency from Metal 4 queues to MLX during long prefills, then release before decode.

    Keeping MLX's wired limit active alongside `LamqMetalContext`'s `MTLResidencySet` double-counts
    shared `newBufferWithBytesNoCopy` weight pages on unified-memory Macs, causing OOMs or residency
    thrashing. Detaching Metal 4 residency sets on entry and scoping `set_wired_limit` to sequences
    `>= min_wired_seq` keeps long prefills swap-free while reserving `wired_headroom_bytes` for
    XNU UBC file cache and keeping Metal 4 decode at peak speed.
    """
    if length < 256:
        yield
        return
    for eng in native_engines:
        if eng is not None and hasattr(eng, "suspend_residency"):
            try:
                eng.suspend_residency()
            except Exception:
                pass
    if max(int(length), int(total_seq)) < int(min_wired_seq):
        yield
        return
    prev_wired = None
    try:
        ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
        wired_cap = max(0, ws - max(0, int(wired_headroom_bytes)))
        if wired_cap > 0 and hasattr(mx, "set_wired_limit"):
            mx.clear_cache()
            prev_wired = mx.set_wired_limit(wired_cap)
    except Exception:
        prev_wired = None
    try:
        yield
    finally:
        if prev_wired is not None:
            try:
                mx.set_wired_limit(prev_wired)
                if prev_wired == 0:
                    mx.clear_cache()
                    mx.eval(mx.zeros((1,), dtype=mx.float32))
            except Exception:
                pass


def cache_dir() -> Path:
    d = Path(os.environ.get("LAMQ_CACHE_DIR", str(Path.home() / ".cache" / "lamq6")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def mx_ptr_view(arr: mx.array | None) -> LamqPtrView:
    """Return a zero-copy `(ptr, nbytes)` view of an already-evaluated contiguous `mx.array`."""
    if arr is None or arr.size == 0:
        return LamqPtrView(0, 0)
    buf = (ctypes.c_char * 1).from_buffer(arr)
    return LamqPtrView(ctypes.addressof(buf), int(arr.nbytes))


def _invalidate_mapping(mapping: mmap.mmap, address: int) -> None:
    # Darwin MS_INVALIDATE releases clean UBC pages. Keep the mapping alive through msync.
    ctypes.CDLL(None).msync(ctypes.c_void_p(address), ctypes.c_size_t(len(mapping)), 2)


def map_readonly_weights(fd: int, length: int) -> np.ndarray:
    """Map clean file pages until the last NumPy, DLPack or native buffer view expires."""
    mapping = mmap.mmap(fd, length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
    data = np.frombuffer(mapping, dtype=np.uint8)
    if platform.system() == "Darwin":
        weakref.finalize(data, _invalidate_mapping, mapping, data.ctypes.data)
    return data


def compile_objc_dylib(
    name: str,
    sources: Iterable[Path],
    *,
    headers: Iterable[Path] = (),
    include_dirs: Iterable[Path] = (),
    extra_flags: Iterable[str] = (),
) -> Path | None:
    """Compile Objective-C++ / C sources into a SHA-256-keyed `.dylib` in `~/.cache/lamq6`."""
    if not native_metal_enabled():
        return None
    src_list = [Path(p).resolve() for p in sources]
    hdr_list = [Path(p).resolve() for p in headers]
    if not src_list or not all(p.is_file() for p in src_list):
        return None

    h = hashlib.sha256()
    h.update(b"lamq6_objc_metal4_v1:")
    for p in (*src_list, *hdr_list):
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
    digest = h.hexdigest()[:16]

    cdir = cache_dir()
    out_path = cdir / f"liblamq6_{name}_{digest}.dylib"
    if out_path.is_file():
        return out_path

    fd, tmp_name = tempfile.mkstemp(prefix=f".lamq6_{name}_", suffix=".dylib", dir=str(cdir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd = [
            "clang++",
            "-std=c++20",
            "-O3",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
        ]
        for inc in include_dirs:
            cmd.extend(["-I", str(Path(inc).resolve())])
        cmd.extend(extra_flags)
        for src in src_list:
            if src.suffix == ".c":
                cmd.extend(["-x", "c", str(src), "-x", "none"])
            else:
                cmd.extend(["-x", "objective-c++", str(src), "-x", "none"])
        cmd.extend(["-o", str(tmp_path)])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if res.returncode != 0 or not tmp_path.is_file():
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"clang++ failed building {name}:\n{res.stderr}")
        os.replace(tmp_path, out_path)
        return out_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


_COMMON_LIB: ctypes.CDLL | None = None
_COMMON_CTX: int | None = None


def load_common_metal_lib() -> ctypes.CDLL | None:
    """Load the core Objective-C++ Metal 4 runtime library."""
    global _COMMON_LIB
    if _COMMON_LIB is not None:
        return _COMMON_LIB
    path = compile_objc_dylib(
        "metal_core",
        [NATIVE_METAL_DIR / "lamq_metal_core.mm"],
        headers=[NATIVE_METAL_DIR / "lamq_metal_core.h"],
        include_dirs=[NATIVE_METAL_DIR],
    )
    if path is None:
        return None
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    lib.lamq_metal_create.argtypes = [ctypes.c_char_p]
    lib.lamq_metal_create.restype = vp
    lib.lamq_metal_destroy.argtypes = [vp]
    lib.lamq_metal_destroy.restype = None
    lib.lamq_metal_compile_source.argtypes = [vp, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.lamq_metal_compile_source.restype = ctypes.c_int
    lib.lamq_metal_has_kernel.argtypes = [vp, ctypes.c_char_p]
    lib.lamq_metal_has_kernel.restype = ctypes.c_int
    lib.lamq_metal_supports_metal4.argtypes = [vp]
    lib.lamq_metal_supports_metal4.restype = ctypes.c_int
    lib.lamq_metal_save_archive.argtypes = [vp]
    lib.lamq_metal_save_archive.restype = ctypes.c_int
    lib.lamq_metal_last_gpu_ms.argtypes = [vp]
    lib.lamq_metal_last_gpu_ms.restype = ctypes.c_double
    lib.lamq_metal_scratch_bytes.argtypes = [vp]
    lib.lamq_metal_scratch_bytes.restype = ctypes.c_uint64
    lib.lamq_metal_sample_logits_f32.argtypes = [
        vp,
        ctypes.POINTER(LamqSampleCfg),
        LamqPtrView,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lamq_metal_sample_logits_f32.restype = ctypes.c_int
    lib.lamq_metal_verify_sampled_f32.argtypes = [
        vp,
        ctypes.POINTER(LamqSampleCfg),
        LamqPtrView,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        LamqPtrView,
        LamqPtrView,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.lamq_metal_verify_sampled_f32.restype = ctypes.c_int
    lib.lamq_metal_test_qlinear.argtypes = [
        vp, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_qlinear.restype = ctypes.c_int
    lib.lamq_metal_test_nax_gemm.argtypes = [
        vp, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_nax_gemm.restype = ctypes.c_int
    lib.lamq_metal_test_lm_bucket.argtypes = [
        vp, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_lm_bucket.restype = ctypes.c_int
    lib.lamq_metal_test_bf12.argtypes = [
        vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_bf12.restype = ctypes.c_int
    lib.lamq_metal_test_rht2048.argtypes = [
        vp, ctypes.c_uint32, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_rht2048.restype = ctypes.c_int
    lib.lamq_metal_test_top2.argtypes = [
        vp, ctypes.c_uint32, ctypes.c_uint32, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.lamq_metal_test_top2.restype = ctypes.c_int
    _COMMON_LIB = lib
    return lib


def get_common_metal_ctx() -> tuple[ctypes.CDLL, int] | None:
    """Return `(lib, ctx_ptr)` with `lamq_common_kernels.metal` compiled and binary-archived."""
    global _COMMON_CTX
    lib = load_common_metal_lib()
    if lib is None:
        return None
    if _COMMON_CTX is None:
        src_path = NATIVE_METAL_DIR / "lamq_common_kernels.metal"
        src_bytes = src_path.read_bytes()
        arch_hash = hashlib.sha256(src_bytes).hexdigest()[:12]
        arch_path = cache_dir() / f"metal_common_{arch_hash}.metallib"
        ctx = lib.lamq_metal_create(str(arch_path).encode("utf-8"))
        if not ctx:
            return None
        err = ctypes.create_string_buffer(4096)
        rc = lib.lamq_metal_compile_source(ctx, b"common", src_bytes, err, len(err))
        if rc != 0:
            lib.lamq_metal_destroy(ctx)
            raise RuntimeError(f"Metal 4 common shader compile failed (rc={rc}): {err.value.decode('utf-8', 'replace')}")
        lib.lamq_metal_save_archive(ctx)
        _COMMON_CTX = int(ctx)
    return lib, _COMMON_CTX
