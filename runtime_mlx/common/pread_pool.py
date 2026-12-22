"""Zero-dependency C11 2-tier priority `pread` pool for Apple Silicon NVMe expert streaming.

Compiles `_pread_pool.c` lazily into `~/.cache/lamq6` with an automatic pure-Python
`os.preadv` fallback when a C compiler is unavailable. Strictly model-agnostic (`common/`).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_C_PP_LIB: ctypes.CDLL | None = None
_C_PP_TRIED = False


def load_pread_pool_lib() -> ctypes.CDLL | None:
    """Lazily compile and load `_pread_pool.c` into a cached shared library."""
    global _C_PP_LIB, _C_PP_TRIED
    if os.environ.get("LAMQ_DISABLE_C_PREAD", "0") == "1":
        return None
    if _C_PP_TRIED:
        return _C_PP_LIB
    _C_PP_TRIED = True

    src_path = Path(__file__).with_name("_pread_pool.c")
    if not src_path.is_file():
        return None
    try:
        digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
        cache_dir = Path(
            os.environ.get("LAMQ_CACHE_DIR", str(Path.home() / ".cache" / "lamq6"))
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if os.uname().sysname == "Darwin" else ".so"
        lib_path = cache_dir / f"liblamq6_pread_pool_{digest}{ext}"
        if not lib_path.is_file():
            fd, tmp_name = tempfile.mkstemp(
                prefix=".lamq6_pread_", suffix=ext, dir=str(cache_dir)
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                res = subprocess.run(
                    ["cc", "-O3", "-std=c11", "-shared", "-fPIC", "-lpthread", str(src_path), "-o", str(tmp_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                    check=False,
                )
                if res.returncode != 0 or not tmp_path.is_file():
                    tmp_path.unlink(missing_ok=True)
                    return None
                os.replace(tmp_path, lib_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                return None

        lib = ctypes.CDLL(str(lib_path))
        vp = ctypes.c_void_p
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)
        u64p = ctypes.POINTER(ctypes.c_uint64)

        lib.pp_create.argtypes = [ctypes.c_int]
        lib.pp_create.restype = vp
        lib.pp_drain_all.argtypes = [vp]
        lib.pp_drain_all.restype = None
        lib.pp_destroy.argtypes = [vp]
        lib.pp_destroy.restype = None
        lib.pp_read_batch_p0.argtypes = [vp, i32p, i64p, u64p, u64p, ctypes.c_int32]
        lib.pp_read_batch_p0.restype = ctypes.c_int
        lib.pp_submit_p1.argtypes = [vp, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64]
        lib.pp_submit_p1.restype = ctypes.c_int32
        lib.pp_poll_done.argtypes = [vp, ctypes.c_int32]
        lib.pp_poll_done.restype = ctypes.c_int
        lib.pp_wait_job.argtypes = [vp, ctypes.c_int32]
        lib.pp_wait_job.restype = ctypes.c_int
        lib.pp_try_cancel_or_reclaim.argtypes = [vp, ctypes.c_int32]
        lib.pp_try_cancel_or_reclaim.restype = ctypes.c_int
        _C_PP_LIB = lib
        return lib
    except Exception:
        return None


class CPreReadPool:
    """Persistent 8-worker C11 2-tier priority `pread` pool (P0 demand preempts P1 lookahead)."""

    def __init__(self, num_workers: int = 8) -> None:
        lib = load_pread_pool_lib()
        if lib is None:
            raise RuntimeError("C11 _pread_pool library unavailable")
        self._lib = lib
        self._ptr = lib.pp_create(max(1, min(16, int(num_workers))))
        if not self._ptr:
            raise RuntimeError("Failed to create C11 PReadPool")
        # Reusable tiny ctypes scratch arrays to avoid per-layer allocations
        self._cap = 64
        self._fds = np.empty(self._cap, dtype=np.int32)
        self._offs = np.empty(self._cap, dtype=np.int64)
        self._ptrs = np.empty(self._cap, dtype=np.uint64)
        self._lens = np.empty(self._cap, dtype=np.uint64)

    def _ensure(self, n: int) -> None:
        if n <= self._cap:
            return
        self._cap = max(n, self._cap * 2)
        self._fds = np.empty(self._cap, dtype=np.int32)
        self._offs = np.empty(self._cap, dtype=np.int64)
        self._ptrs = np.empty(self._cap, dtype=np.uint64)
        self._lens = np.empty(self._cap, dtype=np.uint64)

    def read_batch_p0(self, requests: list[tuple[int, int, np.ndarray, int]]) -> None:
        """Read `[(fd, file_off, dst_u8_array, nbytes), ...]` with P0 priority, sorted by LBA offset."""
        n = len(requests)
        if n == 0 or not self._ptr:
            return
        self._ensure(n)
        fds = self._fds
        offs = self._offs
        ptrs = self._ptrs
        lens = self._lens
        for i, (fd, off, dst, nb) in enumerate(requests):
            fds[i] = int(fd)
            offs[i] = int(off)
            ptrs[i] = int(dst.ctypes.data)
            lens[i] = int(nb)
        rc = int(
            self._lib.pp_read_batch_p0(
                self._ptr,
                fds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ptrs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                int(n),
            )
        )
        if rc != 0:
            raise OSError(-rc, f"CPreReadPool P0 pread failed with error {rc}")

    def submit_p1(self, fd: int, file_off: int, dst_u8: np.ndarray, nbytes: int) -> int:
        """Enqueue a speculative P1 lookahead read into `dst_u8`; returns `job_id >= 0` or `-1`."""
        if not self._ptr or nbytes <= 0:
            return -1
        return int(
            self._lib.pp_submit_p1(
                self._ptr,
                int(fd),
                int(file_off),
                int(dst_u8.ctypes.data),
                int(nbytes),
            )
        )

    def poll_done(self, job_id: int) -> bool:
        if not self._ptr or job_id < 0:
            return False
        return bool(self._lib.pp_poll_done(self._ptr, int(job_id)))

    def wait_job(self, job_id: int) -> None:
        if not self._ptr or job_id < 0:
            return
        rc = int(self._lib.pp_wait_job(self._ptr, int(job_id)))
        if rc != 0:
            raise OSError(-rc, f"CPreReadPool P1 pread failed with error {rc}")

    def try_cancel_or_reclaim(self, job_id: int) -> bool:
        """Return True if cancelled/reclaimed (buffer safe to reuse), False if still running."""
        if not self._ptr or job_id < 0:
            return True
        return bool(self._lib.pp_try_cancel_or_reclaim(self._ptr, int(job_id)))

    def drain(self) -> None:
        if self._ptr:
            self._lib.pp_drain_all(self._ptr)

    def close(self) -> None:
        if self._ptr:
            self._lib.pp_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
