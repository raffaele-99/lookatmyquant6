"""Propose previously seen token sequences for speculative verification.

Combines an exact Reversed SA-IS suffix array (4 B/token, 100% recall up to 1M+
tokens), an online Suffix Automaton (O(1) longest repeated generated suffix),
and an exact Reverse-KMP / Duval minimal suffix periodicity detector. Falls back
automatically to vectorized 2-Prime Coprime CRT hash tables + pure-Python
periodicity detection when a C compiler is unavailable.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from array import array
from pathlib import Path

import numpy as np

_MASK64 = 0xFFFFFFFFFFFFFFFF
_P64 = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_NP_P64 = np.uint64(_P64)
_NP_M1 = np.uint64(_M1)
_NP_M2 = np.uint64(_M2)
_NP_ONE = np.uint64(1)
_NP_S30 = np.uint64(30)
_NP_S27 = np.uint64(27)
_NP_S31 = np.uint64(31)

# Coprime primes for the pure-NumPy 2-Prime CRT fallback (p1 * p2 = 6.87e10).
_CRT_P1 = 262139
_CRT_P2 = 262147

# Build static Reversed SA-IS for prompts at or above this token count.
_SA_MIN_LEN = 4096
# Seed OnlineSAM with this many trailing prompt tokens for cross-boundary hits.
_SAM_PROMPT_TAIL = 2048
# Rebuild static SA-IS and trim OnlineSAM after this many newly pushed tokens.
_SAM_REBUILD_LIMIT = 131072
# Maximum suffix tail length compared during reversed SA-IS binary search.
_SA_QUERY_WINDOW = 64

_C_LIB_CACHE: ctypes.CDLL | None = None
_C_LIB_TRIED = False


def _load_automata_lib() -> ctypes.CDLL | None:
    """Lazily compile and load `_string_automata.c` into a cached shared library."""
    global _C_LIB_CACHE, _C_LIB_TRIED
    if os.environ.get("LAMQ_DISABLE_C_AUTOMATA", "0") == "1":
        return None
    if _C_LIB_TRIED:
        return _C_LIB_CACHE
    _C_LIB_TRIED = True

    src_path = Path(__file__).with_name("_string_automata.c")
    if not src_path.is_file():
        return None
    try:
        src_bytes = src_path.read_bytes()
        digest = hashlib.sha256(src_bytes).hexdigest()[:12]
        cache_dir = Path(
            os.environ.get("LAMQ_CACHE_DIR", str(Path.home() / ".cache" / "lamq6"))
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if os.uname().sysname == "Darwin" else ".so"
        lib_path = cache_dir / f"liblamq6_automata_{digest}{ext}"
        if not lib_path.is_file():
            fd, tmp_name = tempfile.mkstemp(
                prefix=".lamq6_automata_", suffix=ext, dir=str(cache_dir)
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = ["cc", "-O3", "-std=c11", "-shared", "-fPIC", str(src_path), "-o", str(tmp_path)]
                res = subprocess.run(
                    cmd,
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
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        lib.build_rev_sa.argtypes = [u32_p, ctypes.c_int32, i32_p]
        lib.build_rev_sa.restype = ctypes.c_int
        lib.query_rev_sa.argtypes = [
            u32_p,
            ctypes.c_int32,
            ctypes.c_int32,
            i32_p,
            u32_p,
            ctypes.c_int32,
            i32_p,
        ]
        lib.query_rev_sa.restype = ctypes.c_int32
        lib.query_rev_sa_multi.argtypes = [
            u32_p,
            ctypes.c_int32,
            ctypes.c_int32,
            i32_p,
            u32_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            i32_p,
            i32_p,
        ]
        lib.query_rev_sa_multi.restype = ctypes.c_int32
        lib.sam_create.argtypes = [ctypes.c_int32]
        lib.sam_create.restype = ctypes.c_void_p
        lib.sam_extend_bulk.argtypes = [ctypes.c_void_p, u32_p, ctypes.c_int32]
        lib.sam_extend_bulk.restype = ctypes.c_int
        lib.sam_longest_prev_suffix.argtypes = [ctypes.c_void_p, i32_p]
        lib.sam_longest_prev_suffix.restype = ctypes.c_int32
        lib.sam_free.argtypes = [ctypes.c_void_p]
        lib.sam_free.restype = None
        lib.duval_suffix_period.argtypes = [u32_p, ctypes.c_int32, i32_p]
        lib.duval_suffix_period.restype = ctypes.c_int32
        _C_LIB_CACHE = lib
        return lib
    except Exception:
        return None


def _hash_span(ids: array, start: int, end: int) -> int:
    """Scalar 64-bit SplitMix polynomial hash matching `_hash_windows_np` bit-for-bit."""
    h = (ids[start] + 1) & _MASK64
    for idx in range(start + 1, end):
        h = (h * _P64 + ids[idx]) & _MASK64
    h = ((h ^ (h >> 30)) * _M1) & _MASK64
    h = ((h ^ (h >> 27)) * _M2) & _MASK64
    return h ^ (h >> 31)


def _hash_windows_np(arr: np.ndarray, k: int, s: int, n: int) -> np.ndarray:
    """Vectorized C-speed 64-bit polynomial hashes for all `k`-grams ending in `[s, n)`."""
    h = arr[s - k : n - k].astype(np.uint64) + _NP_ONE
    with np.errstate(over="ignore"):
        for j in range(1, k):
            h = h * _NP_P64 + arr[s - k + j : n - k + j].astype(np.uint64)
        h = (h ^ (h >> _NP_S30)) * _NP_M1
        h = (h ^ (h >> _NP_S27)) * _NP_M2
    return h ^ (h >> _NP_S31)


def _duval_suffix_period_py(ids: array, n: int) -> tuple[int, int]:
    """Pure-Python Reverse-KMP exact minimal suffix periodicity over the last 256 tokens."""
    m = min(n, 256)
    if m < 2:
        return 0, 0
    base = n - m
    pi = [0] * m
    best_p = 0
    best_run = 0
    for i in range(1, m):
        j = pi[i - 1]
        cur = ids[n - 1 - i]
        while j > 0 and ids[n - 1 - j] != cur:
            j = pi[j - 1]
        if ids[n - 1 - j] == cur:
            j += 1
        pi[i] = j
        length = i + 1
        p = length - j
        if p >= 1 and length >= 2 * p and length > best_run:
            best_run = length
            best_p = p
    return best_p, best_run


class PromptLookup:
    """Index exact suffixes in a request with Reversed SA-IS + Online SAM + Duval."""

    _MATCH = 12
    _MED_MATCH = 8
    _SHORT_MATCH = 5

    def __init__(self, prompt: list[int], budget: int):
        # At most 2 MiB for the 12-token table, plus 1 MiB total for 8- and 5-token tables.
        total = len(prompt) + budget
        bits = max(10, min(19, total.bit_length() + 1))
        sub_bits = max(10, min(17, total.bit_length() + 1))
        self._positions = array("I", [0]) * (1 << bits)
        self._mask = len(self._positions) - 1
        self._med_positions = array("I", [0]) * (1 << sub_bits)
        self._short_positions = array("I", [0]) * (1 << sub_bits)
        self._sub_mask = len(self._short_positions) - 1
        self._ids = array("I")
        self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._last_match_len = 0

        # Exact C11 long-context automata state (lazy fallback to 2-Prime CRT if unavailable).
        self._lib = _load_automata_lib()
        self._sa: np.ndarray | None = None
        self._sa_len = 0
        self._sam_ptr: int | None = None
        self._sam_base = 0
        self._crt_long_p1: np.ndarray | None = None
        self._crt_long_p2: np.ndarray | None = None
        self._crt_med_p1: np.ndarray | None = None
        self._crt_med_p2: np.ndarray | None = None

        if prompt:
            self._ids.extend(prompt)
            self._rebuild_for_prompt(budget)

    def __del__(self) -> None:
        self._free_sam()

    def _free_sam(self) -> None:
        if self._sam_ptr and self._lib is not None:
            try:
                self._lib.sam_free(self._sam_ptr)
            except Exception:
                pass
        self._sam_ptr = None
        self._sam_base = 0

    def _init_sam_from_tail(self, n: int, budget: int) -> None:
        self._free_sam()
        if self._lib is None:
            return
        tail = min(n, _SAM_PROMPT_TAIL) if self._sa is not None else n
        self._sam_base = n - tail
        init_cap = max(256, tail + min(max(budget, 256), 16384))
        ptr = self._lib.sam_create(init_cap)
        if not ptr:
            return
        self._sam_ptr = ptr
        if tail > 0 and self._ids.itemsize == 4:
            arr = np.frombuffer(self._ids, dtype=np.uint32)
            sub = arr[self._sam_base : n]
            rc = self._lib.sam_extend_bulk(
                self._sam_ptr,
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(tail),
            )
            if rc != 0:
                self._free_sam()

    def _rebuild_for_prompt(self, budget: int) -> None:
        """Build exact Reversed SA-IS + Online SAM (or 2-Prime CRT fallback) on `self._ids`."""
        n = len(self._ids)
        self._sa = None
        self._sa_len = 0
        self._crt_long_p1 = None
        self._crt_long_p2 = None
        self._crt_med_p1 = None
        self._crt_med_p2 = None

        if self._lib is not None and self._ids.itemsize == 4:
            if n >= _SA_MIN_LEN:
                arr = np.frombuffer(self._ids, dtype=np.uint32)
                sa = np.empty(n, dtype=np.int32)
                rc = self._lib.build_rev_sa(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    int(n),
                    sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                if rc == 0:
                    self._sa = sa
                    self._sa_len = n
            self._init_sam_from_tail(n, budget)
            if self._sa is not None:
                return

        # Fallback (short prompt or no C compiler): populate hash tables + 2-Prime CRT for large N.
        self._index_range(self._ids, self._positions, self._mask, self._MATCH, self._MATCH, n)
        self._index_range(self._ids, self._med_positions, self._sub_mask, self._MED_MATCH, self._MED_MATCH, n)
        self._index_range(self._ids, self._short_positions, self._sub_mask, self._SHORT_MATCH, self._SHORT_MATCH, n)
        if self._lib is None and n >= 65536 and self._ids.itemsize == 4:
            self._crt_long_p1 = np.zeros(_CRT_P1, dtype=np.uint32)
            self._crt_long_p2 = np.zeros(_CRT_P2, dtype=np.uint32)
            self._crt_med_p1 = np.zeros(_CRT_P1, dtype=np.uint32)
            self._crt_med_p2 = np.zeros(_CRT_P2, dtype=np.uint32)
            self._index_crt_range(self._MED_MATCH, n)

    def _index_crt_range(self, start_end: int, n: int) -> None:
        if self._crt_med_p1 is None or self._crt_med_p2 is None:
            return
        arr = np.frombuffer(self._ids, dtype=np.uint32)
        for k, p1, p2 in (
            (self._MATCH, self._crt_long_p1, self._crt_long_p2),
            (self._MED_MATCH, self._crt_med_p1, self._crt_med_p2),
        ):
            if p1 is None or p2 is None:
                continue
            s = max(k, start_end)
            if s >= n:
                continue
            hashes = _hash_windows_np(arr, k, s, n)
            pos = np.arange(s, n, dtype=np.uint32)
            p1[(hashes % np.uint64(_CRT_P1)).astype(np.intp)] = pos
            p2[(hashes % np.uint64(_CRT_P2)).astype(np.intp)] = pos

    def _clear_crt_range(self, length: int, cur: int) -> None:
        if self._crt_med_p1 is None or self._crt_med_p2 is None:
            return
        arr = np.frombuffer(self._ids, dtype=np.uint32)
        for k, p1, p2 in (
            (self._MATCH, self._crt_long_p1, self._crt_long_p2),
            (self._MED_MATCH, self._crt_med_p1, self._crt_med_p2),
        ):
            if p1 is None or p2 is None:
                continue
            s = max(k, length)
            if s >= cur:
                continue
            hashes = _hash_windows_np(arr, k, s, cur)
            s1 = (hashes % np.uint64(_CRT_P1)).astype(np.intp)
            s2 = (hashes % np.uint64(_CRT_P2)).astype(np.intp)
            st1 = p1[s1] >= length
            if np.any(st1):
                p1[s1[st1]] = 0
            st2 = p2[s2] >= length
            if np.any(st2):
                p2[s2[st2]] = 0

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def in_cooldown(self) -> bool:
        """Return True while post-rejection cooldown is active."""
        return self._cooldown > 0

    @property
    def last_short_match_len(self) -> int:
        """Exact matched suffix length (5..11) of the most recent short proposal."""
        return self._pending_short_len

    @property
    def last_match_len(self) -> int:
        """Exact matched suffix length (or periodic run length) of the most recent long proposal."""
        return self._last_match_len

    def reset_cursor(self) -> None:
        """Clear continuation state and backoff before starting a new turn."""
        self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._last_match_len = 0

    @staticmethod
    def _index_range(ids: array, table: array, mask: int, k: int, start_end: int, n: int) -> None:
        s = max(k, start_end)
        if s >= n:
            return
        if n - s >= 32 and ids.itemsize == 4:
            arr = np.frombuffer(ids, dtype=np.uint32)
            hashes = _hash_windows_np(arr, k, s, n)
            slots = (hashes & np.uint64(mask)).astype(np.intp)
            pos_np = np.frombuffer(table, dtype=np.uint32)
            pos_np[slots] = np.arange(s, n, dtype=np.uint32)
            return
        for end in range(s, n):
            table[_hash_span(ids, end - k, end) & mask] = end

    @staticmethod
    def _clear_range(ids: array, table: array, mask: int, k: int, length: int, cur: int) -> None:
        s = max(k, length)
        if s >= cur:
            return
        if cur - s >= 64 and ids.itemsize == 4:
            arr = np.frombuffer(ids, dtype=np.uint32)
            hashes = _hash_windows_np(arr, k, s, cur)
            slots = (hashes & np.uint64(mask)).astype(np.intp)
            pos_np = np.frombuffer(table, dtype=np.uint32)
            stale = pos_np[slots] >= length
            if np.any(stale):
                pos_np[slots[stale]] = 0
            return
        for end in range(s, cur):
            slot = _hash_span(ids, end - k, end) & mask
            if table[slot] >= length:
                table[slot] = 0

    def ensure_capacity(self, total_tokens: int) -> None:
        """Grow the hash tables when the sequence crosses a larger power-of-two bucket."""
        bit_len = int(total_tokens).bit_length() + 1
        bits = max(10, min(19, bit_len))
        sub_bits = max(10, min(17, bit_len))
        grow_main = (1 << bits) > len(self._positions)
        grow_sub = (1 << sub_bits) > len(self._short_positions)
        if not grow_main and not grow_sub:
            return
        n = len(self._ids)
        if grow_main:
            pos = array("I", [0]) * (1 << bits)
            mask = len(pos) - 1
            if self._sa is None:
                self._index_range(self._ids, pos, mask, self._MATCH, self._MATCH, n)
            self._positions = pos
            self._mask = mask
        if grow_sub:
            med = array("I", [0]) * (1 << sub_bits)
            short = array("I", [0]) * (1 << sub_bits)
            sub_mask = len(short) - 1
            if self._sa is None:
                self._index_range(self._ids, med, sub_mask, self._MED_MATCH, self._MED_MATCH, n)
                self._index_range(self._ids, short, sub_mask, self._SHORT_MATCH, self._SHORT_MATCH, n)
            self._med_positions = med
            self._short_positions = short
            self._sub_mask = sub_mask

    def truncate(self, length: int) -> None:
        """Rewind indexed history to `length` tokens and clear stale tail state."""
        cur = len(self._ids)
        if length >= cur:
            return
        if length <= 0:
            self._ids = array("I")
            self._positions = array("I", [0]) * len(self._positions)
            self._med_positions = array("I", [0]) * len(self._med_positions)
            self._short_positions = array("I", [0]) * len(self._short_positions)
            self._sa = None
            self._sa_len = 0
            self._crt_long_p1 = None
            self._crt_long_p2 = None
            self._crt_med_p1 = None
            self._crt_med_p2 = None
            self._free_sam()
            self.reset_cursor()
            return
        if self._sa is None:
            self._clear_range(self._ids, self._positions, self._mask, self._MATCH, length, cur)
            self._clear_range(self._ids, self._med_positions, self._sub_mask, self._MED_MATCH, length, cur)
            self._clear_range(self._ids, self._short_positions, self._sub_mask, self._SHORT_MATCH, length, cur)
            self._clear_crt_range(length, cur)
        del self._ids[length:]
        if length < self._sa_len:
            self._sa = None
            self._sa_len = 0
            if self._lib is not None and length >= _SA_MIN_LEN and self._ids.itemsize == 4:
                arr = np.frombuffer(self._ids, dtype=np.uint32)
                sa = np.empty(length, dtype=np.int32)
                if (
                    self._lib.build_rev_sa(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        int(length),
                        sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                    == 0
                ):
                    self._sa = sa
                    self._sa_len = length
            if self._sa is None:
                self._positions = array("I", [0]) * len(self._positions)
                self._med_positions = array("I", [0]) * len(self._med_positions)
                self._short_positions = array("I", [0]) * len(self._short_positions)
                self._index_range(self._ids, self._positions, self._mask, self._MATCH, self._MATCH, length)
                self._index_range(self._ids, self._med_positions, self._sub_mask, self._MED_MATCH, self._MED_MATCH, length)
                self._index_range(self._ids, self._short_positions, self._sub_mask, self._SHORT_MATCH, self._SHORT_MATCH, length)
        if self._lib is not None:
            self._init_sam_from_tail(length, 256)
        if self._source >= length:
            self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._last_match_len = 0

    def sync_prefix(self, prompt: list[int], reused: int, budget: int) -> None:
        """Reuse the first `reused` already-indexed tokens and index only `prompt[reused:]`."""
        self.truncate(reused)
        self.ensure_capacity(len(prompt) + budget)
        added = len(prompt) - reused
        if added > 0:
            self._ids.extend(prompt[reused:])
            n = len(self._ids)
            if self._lib is not None and n >= _SA_MIN_LEN and (self._sa is None or added >= 1024):
                self._rebuild_for_prompt(budget)
            else:
                if self._sa is None:
                    self._index_range(self._ids, self._positions, self._mask, self._MATCH, reused, n)
                    self._index_range(self._ids, self._med_positions, self._sub_mask, self._MED_MATCH, reused, n)
                    self._index_range(self._ids, self._short_positions, self._sub_mask, self._SHORT_MATCH, reused, n)
                    if self._crt_med_p1 is not None:
                        self._index_crt_range(reused, n)
                    elif self._lib is None and n >= 65536 and self._ids.itemsize == 4:
                        self._crt_long_p1 = np.zeros(_CRT_P1, dtype=np.uint32)
                        self._crt_long_p2 = np.zeros(_CRT_P2, dtype=np.uint32)
                        self._crt_med_p1 = np.zeros(_CRT_P1, dtype=np.uint32)
                        self._crt_med_p2 = np.zeros(_CRT_P2, dtype=np.uint32)
                        self._index_crt_range(self._MED_MATCH, n)
                if self._lib is not None:
                    self._extend_sam(reused, n, budget)
        self.reset_cursor()

    def _extend_sam(self, prev_len: int, n: int, budget: int = 256) -> None:
        if self._lib is None or self._ids.itemsize != 4:
            return
        if self._sam_ptr is None:
            self._init_sam_from_tail(n, budget)
            return
        if n - self._sam_base > _SAM_REBUILD_LIMIT:
            self._rebuild_for_prompt(budget)
            return
        added = n - prev_len
        if added <= 0:
            return
        arr = np.frombuffer(self._ids, dtype=np.uint32)
        sub = arr[prev_len:n]
        rc = self._lib.sam_extend_bulk(
            self._sam_ptr,
            sub.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            int(added),
        )
        if rc != 0:
            self._free_sam()

    def push(self, tokens: list[int]) -> None:
        """Index only prefixes that now have at least one known successor."""
        if not tokens:
            return
        prev_len = len(self._ids)
        self._ids.extend(tokens)
        if self._source:
            self._source += len(tokens)
        n = len(self._ids)
        if self._lib is not None and self._ids.itemsize == 4:
            if self._sa is None and n >= _SA_MIN_LEN and len(tokens) >= 1024:
                self._rebuild_for_prompt(256)
                return
            self._extend_sam(prev_len, n)
            if self._sa is not None:
                return
        self._index_range(self._ids, self._positions, self._mask, self._MATCH, prev_len, n)
        self._index_range(self._ids, self._med_positions, self._sub_mask, self._MED_MATCH, prev_len, n)
        self._index_range(self._ids, self._short_positions, self._sub_mask, self._SHORT_MATCH, prev_len, n)
        if self._crt_med_p1 is not None:
            self._index_crt_range(prev_len, n)

    def _extract_span(self, end: int, limit: int) -> list[int]:
        tokens = self._ids[end : end + limit]
        if not tokens:
            return []
        if len(tokens) < limit:
            # If the suffix overlaps its source, complete the periodic sequence.
            tokens *= (limit + len(tokens) - 1) // len(tokens)
        return tokens[:limit].tolist()

    def _exact_match_len(self, end: int, n: int, max_len: int) -> int:
        ids = self._ids
        lim = min(max_len, end, n - 1)
        d = 0
        while d < lim and ids[end - 1 - d] == ids[n - 1 - d]:
            d += 1
        return d

    def _duval_period(self, n: int) -> tuple[int, int]:
        if self._lib is not None and self._ids.itemsize == 4:
            m = min(n, 256)
            if m < 2:
                return 0, 0
            arr = np.frombuffer(self._ids, dtype=np.uint32)
            tail = arr[n - m : n]
            run_out = ctypes.c_int32(0)
            p = int(
                self._lib.duval_suffix_period(
                    tail.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    int(m),
                    ctypes.byref(run_out),
                )
            )
            return p, int(run_out.value)
        return _duval_suffix_period_py(self._ids, n)

    def _query_automata(self, n: int, min_len: int) -> tuple[int, int]:
        """Return `(matched_len, end_pos)` from SA-IS + Online SAM + Duval."""
        best_len = 0
        best_end = 0

        if self._lib is not None and self._ids.itemsize == 4:
            arr = np.frombuffer(self._ids, dtype=np.uint32)
            # 1. Exact Static Reversed SA-IS over prompt (100% recall up to 1M+ tokens).
            if self._sa is not None and self._sa_len >= min_len:
                qlen = min(n, _SA_QUERY_WINDOW)
                q_tail = arr[n - qlen : n]
                sa_end = ctypes.c_int32(0)
                max_end = min(self._sa_len + 1, n)
                sa_len = int(
                    self._lib.query_rev_sa(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        int(self._sa_len),
                        int(max_end),
                        self._sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        q_tail.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        int(qlen),
                        ctypes.byref(sa_end),
                    )
                )
                ep = int(sa_end.value)
                if sa_len >= min_len and 0 < ep < n:
                    best_len = sa_len
                    best_end = ep

            # 2. Exact Online SAM over prompt tail + generated stream (O(1) lookup).
            if self._sam_ptr:
                sam_ep = ctypes.c_int32(0)
                sam_len = int(
                    self._lib.sam_longest_prev_suffix(
                        self._sam_ptr, ctypes.byref(sam_ep)
                    )
                )
                ep = self._sam_base + int(sam_ep.value)
                if sam_len >= min_len and 0 < ep < n:
                    if sam_len > best_len or (sam_len == best_len and ep > best_end):
                        best_len = sam_len
                        best_end = ep

        # 3. Exact Duval / Reverse-KMP Minimal Suffix Periodicity Detector.
        p, run_len = self._duval_period(n)
        if p >= 1 and run_len >= 2 * p:
            overlap = run_len - p
            # Require overlap >= min_len (or strong >=2x periodic run >= 12 for long proposals).
            if overlap >= min_len or (min_len >= self._MATCH and run_len >= self._MATCH and overlap >= 6):
                ep = n - p
                eff_len = run_len if run_len >= 2 * p else overlap
                if 0 < ep < n and (eff_len > best_len or (eff_len == best_len and ep > best_end)):
                    best_len = eff_len
                    best_end = ep

        return best_len, best_end

    def propose(self, limit: int) -> list[int]:
        """Return candidate IDs for long exact matches (n >= 12) or strong periodic runs."""
        self._last_match_len = 0
        if self._cooldown:
            self._cooldown -= 1
            return []
        n = len(self._ids)
        m = self._MATCH
        if n <= m or limit < 1:
            return []
        view = memoryview(self._ids)
        suffix = view[-m:]

        # Continue a verified passage before probing automata or tables again.
        end = self._source
        if m <= end < n and view[end - m : end] == suffix:
            self._last_match_len = self._exact_match_len(end, n, _SA_QUERY_WINDOW)
            return self._extract_span(end, limit)

        # Query exact SA-IS + Online SAM + Duval automata.
        best_len, best_end = self._query_automata(n, m)
        if best_len >= m and 0 < best_end < n:
            self._source = best_end
            self._last_match_len = best_len
            return self._extract_span(best_end, limit)

        # Fallback hash + 2-Prime Coprime CRT probe when SA-IS is inactive.
        if self._sa is None:
            h_long = _hash_span(self._ids, n - m, n)
            cand = self._positions[h_long & self._mask]
            if not (m <= cand < n and view[cand - m : cand] == suffix):
                cand = 0
                if self._crt_long_p1 is not None and self._crt_long_p2 is not None:
                    c1 = int(self._crt_long_p1[h_long % _CRT_P1])
                    c2 = int(self._crt_long_p2[h_long % _CRT_P2])
                    if m <= c1 < n and view[c1 - m : c1] == suffix:
                        cand = c1
                    if m <= c2 < n and view[c2 - m : c2] == suffix and c2 > cand:
                        cand = c2
            if cand:
                self._source = cand
                self._last_match_len = self._exact_match_len(cand, n, _SA_QUERY_WINDOW)
                return self._extract_span(cand, limit)

        self._source = 0
        return []

    def propose_short(self, limit: int) -> list[int]:
        """Return candidate IDs for shorter exact suffixes (n = 5..11) for MTP-1 gating."""
        self._pending_short_end = 0
        self._pending_short_len = 0
        if self._cooldown:
            return []
        if self._short_cooldown:
            self._short_cooldown -= 1
            return []
        n = len(self._ids)
        if n <= self._SHORT_MATCH or limit < 1:
            return []

        # Exact SA-IS + Online SAM + Duval finds exact longest match in [5..11] with 100% recall.
        best_len, best_end = self._query_automata(n, self._SHORT_MATCH)
        if best_len >= self._SHORT_MATCH and 0 < best_end < n:
            clamped = min(best_len, self._MATCH - 1)
            self._pending_short_end = best_end
            self._pending_short_len = clamped
            return self._extract_span(best_end, limit)

        if self._sa is not None:
            return []

        # Fallback hash tables + 2-Prime Coprime CRT when SA-IS is inactive.
        view = memoryview(self._ids)
        sub_mask = self._sub_mask
        end = 0
        matched = 0
        if n > self._MED_MATCH:
            mm = self._MED_MATCH
            suffix_m = view[-mm:]
            h_med = _hash_span(self._ids, n - mm, n)
            cand_end = self._med_positions[h_med & sub_mask]
            if mm <= cand_end < n and view[cand_end - mm : cand_end] == suffix_m:
                end = cand_end
                matched = mm
            elif self._crt_med_p1 is not None and self._crt_med_p2 is not None:
                c1 = int(self._crt_med_p1[h_med % _CRT_P1])
                c2 = int(self._crt_med_p2[h_med % _CRT_P2])
                best_c = 0
                if mm <= c1 < n and view[c1 - mm : c1] == suffix_m:
                    best_c = c1
                if mm <= c2 < n and view[c2 - mm : c2] == suffix_m and c2 > best_c:
                    best_c = c2
                if best_c:
                    end = best_c
                    matched = mm
        if not end:
            sm = self._SHORT_MATCH
            suffix_s = view[-sm:]
            cand_end = self._short_positions[_hash_span(self._ids, n - sm, n) & sub_mask]
            if sm <= cand_end < n and view[cand_end - sm : cand_end] == suffix_s:
                end = cand_end
                matched = sm
        if not end:
            return []
        max_ext = min(self._MATCH - 1, end, n - 1)
        ids = self._ids
        while matched < max_ext and ids[end - matched - 1] == ids[n - matched - 1]:
            matched += 1
        self._pending_short_end = end
        self._pending_short_len = matched
        return self._extract_span(end, limit)

    def confirm_short(self) -> None:
        """Promote the pending short match cursor after MTP step 0 confirms it."""
        if self._pending_short_end:
            self._source = self._pending_short_end
            self._short_cooldown = 0

    def reject_short(self) -> None:
        """Back off briefly from short-suffix probes after MTP step 0 disagrees."""
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._short_cooldown = 2

    def reject(self) -> None:
        """Give the learned drafter the next few attempts after a poor match."""
        self._source = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._last_match_len = 0
        self._cooldown = 4

    def set_cursor(self, end_pos: int) -> None:
        """Explicitly set the continuation cursor to a verified match end position."""
        if 0 < end_pos < len(self._ids):
            self._source = int(end_pos)
            self._short_cooldown = 0
            self._cooldown = 0

    def propose_multi(
        self,
        limit: int,
        *,
        min_len: int = 3,
        max_branches: int = 2,
    ) -> list[tuple[int, int, list[int]]]:
        """Return up to `max_branches` matches `(match_len, end_pos, span)` with distinct first tokens.

        Uses exact C11 `query_rev_sa_multi` (down to `min_len = 3`), Online SAM,
        and Duval periodicity without mutating cooldown cursors.
        """
        n = len(self._ids)
        if n <= min_len or limit < 1 or max_branches < 1:
            return []
        by_first: dict[int, tuple[int, int]] = {}

        def _consider(mlen: int, ep: int) -> None:
            if mlen < min_len or not (0 < ep < n):
                return
            nt = int(self._ids[ep])
            prev = by_first.get(nt)
            if prev is None or mlen > prev[0] or (mlen == prev[0] and ep > prev[1]):
                by_first[nt] = (mlen, ep)

        # 0. Active streak cursor first
        if self._source and min_len <= self._source < n:
            d = self._exact_match_len(self._source, n, _SA_QUERY_WINDOW)
            _consider(d, self._source)

        if self._lib is not None and self._ids.itemsize == 4:
            arr = np.frombuffer(self._ids, dtype=np.uint32)
            # 1. Exact Multi-Match Reversed SA-IS
            if self._sa is not None and self._sa_len >= min_len:
                qlen = min(n, _SA_QUERY_WINDOW)
                q_tail = arr[n - qlen : n]
                k_out = min(8, max(2, int(max_branches)))
                ends_buf = np.zeros(k_out, dtype=np.int32)
                lens_buf = np.zeros(k_out, dtype=np.int32)
                max_end = min(self._sa_len + 1, n)
                cnt = int(
                    self._lib.query_rev_sa_multi(
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        int(self._sa_len),
                        int(max_end),
                        self._sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        q_tail.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        int(qlen),
                        int(min_len),
                        int(k_out),
                        ends_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        lens_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                )
                for i in range(cnt):
                    _consider(int(lens_buf[i]), int(ends_buf[i]))

            # 2. Online SAM
            if self._sam_ptr:
                sam_ep = ctypes.c_int32(0)
                sam_len = int(
                    self._lib.sam_longest_prev_suffix(
                        self._sam_ptr, ctypes.byref(sam_ep)
                    )
                )
                _consider(sam_len, self._sam_base + int(sam_ep.value))

        # 3. Duval periodicity
        p, run_len = self._duval_period(n)
        if p >= 1 and run_len >= 2 * p:
            overlap = run_len - p
            if overlap >= min_len:
                _consider(run_len, n - p)

        # 4. Hash table fallback when SA-IS is inactive (short prompts < 4K)
        if self._sa is None:
            view = memoryview(self._ids)
            for k_len, tbl, msk in (
                (self._MATCH, self._positions, self._mask),
                (self._MED_MATCH, self._med_positions, self._sub_mask),
                (self._SHORT_MATCH, self._short_positions, self._sub_mask),
            ):
                if n > k_len and k_len >= min_len:
                    cand = tbl[_hash_span(self._ids, n - k_len, n) & msk]
                    if k_len <= cand < n and view[cand - k_len : cand] == view[-k_len:]:
                        d = self._exact_match_len(cand, n, _SA_QUERY_WINDOW)
                        _consider(d, cand)

        if not by_first:
            return []
        ranked = sorted(by_first.values(), key=lambda x: (x[0], x[1]), reverse=True)
        out: list[tuple[int, int, list[int]]] = []
        for mlen, ep in ranked[:max_branches]:
            span = self._extract_span(ep, limit)
            if span:
                out.append((mlen, ep, span))
        return out

    def propose_graft(
        self,
        extra_tok: int,
        limit: int,
        *,
        min_len: int = 5,
    ) -> tuple[int, int, list[int]]:
        """Query exact suffix `history + [extra_tok]` without mutating history (Mid-Tree SA-IS Grafting)."""
        n = len(self._ids)
        if n < min_len - 1 or limit < 1 or extra_tok < 0:
            return 0, 0, []
        if self._lib is not None and self._sa is not None and self._sa_len >= min_len and self._ids.itemsize == 4:
            arr = np.frombuffer(self._ids, dtype=np.uint32)
            tail_n = min(n, _SA_QUERY_WINDOW - 1)
            q_tail = np.empty(tail_n + 1, dtype=np.uint32)
            q_tail[:tail_n] = arr[n - tail_n : n]
            q_tail[tail_n] = np.uint32(extra_tok)
            sa_end = ctypes.c_int32(0)
            sa_len = int(
                self._lib.query_rev_sa(
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    int(self._sa_len),
                    int(self._sa_len),
                    self._sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    q_tail.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    int(tail_n + 1),
                    ctypes.byref(sa_end),
                )
            )
            ep = int(sa_end.value)
            if sa_len >= min_len and 0 < ep < n:
                span = self._extract_span(ep, limit)
                if span:
                    return sa_len, ep, span
            return 0, 0, []

        # Short-prompt hash fallback (`self._sa is None`)
        if n >= self._SHORT_MATCH - 1 and min_len <= self._SHORT_MATCH:
            k_len = self._SHORT_MATCH
            tmp = array("I", self._ids[n - (k_len - 1) : n])
            tmp.append(int(extra_tok))
            cand = self._short_positions[_hash_span(tmp, 0, k_len) & self._sub_mask]
            if k_len <= cand < n and self._ids[cand - k_len : cand] == tmp:
                span = self._extract_span(cand, limit)
                if span:
                    return k_len, cand, span
        return 0, 0, []
