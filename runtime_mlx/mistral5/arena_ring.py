"""Zero-dependency C11 FastArenaRing wrapper for Mistral 5 Nano decode streaming.

Compiles `_arena_ring.c` lazily into `~/.cache/lamq6` (same pattern as
`runtime_mlx/common/prompt_lookup.py`) and exports a drop-in replacement for
Python `_LookaheadRing` with zero-copy confirmed-LA admission, 8-worker
priority `pread` pooling, offset-sorted multi-miss reads, atomic stale-LA
cancellation, Dual-FD UBC L2 hits, and Lagrange KKT DynQuota eviction.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

_C_ARENA_LIB: ctypes.CDLL | None = None
_C_ARENA_TRIED = False


def load_arena_ring_lib() -> ctypes.CDLL | None:
    """Lazily compile and load `_arena_ring.c` into a cached shared library."""
    global _C_ARENA_LIB, _C_ARENA_TRIED
    if os.environ.get("LAMQ_DISABLE_C_ARENA", "0") == "1":
        return None
    if _C_ARENA_TRIED:
        return _C_ARENA_LIB
    _C_ARENA_TRIED = True

    src_path = Path(__file__).with_name("_arena_ring.c")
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
        lib_path = cache_dir / f"liblamq6_arena_ring_{digest}{ext}"
        if not lib_path.is_file():
            fd, tmp_name = tempfile.mkstemp(
                prefix=".lamq6_arena_ring_", suffix=ext, dir=str(cache_dir)
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = [
                    "cc",
                    "-O3",
                    "-std=c11",
                    "-shared",
                    "-fPIC",
                    "-lpthread",
                    str(src_path),
                    "-o",
                    str(tmp_path),
                ]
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
        vp = ctypes.c_void_p
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)
        f32p = ctypes.POINTER(ctypes.c_float)

        lib.arena_create.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            vp,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.arena_create.restype = vp

        lib.arena_destroy.argtypes = [vp]
        lib.arena_destroy.restype = None

        lib.arena_set_rate_spec.argtypes = [vp, ctypes.c_int, ctypes.c_uint32]
        lib.arena_set_rate_spec.restype = None

        lib.arena_register_layer.argtypes = [
            vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int32,
            u8p,
            u32p,
            i64p,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.arena_register_layer.restype = None

        lib.arena_import_free_pages.argtypes = [vp, i32p, ctypes.c_int32]
        lib.arena_import_free_pages.restype = None

        lib.arena_import_free_slots.argtypes = [vp, ctypes.c_int, u64p, ctypes.c_int32]
        lib.arena_import_free_slots.restype = None

        lib.arena_import_hot.argtypes = [
            vp,
            i32p,
            i32p,
            u64p,
            u8p,
            u8p,
            f32p,
            ctypes.c_int32,
        ]
        lib.arena_import_hot.restype = None

        lib.arena_resolve_layer.argtypes = [
            vp,
            ctypes.c_int,
            i32p,
            ctypes.c_int32,
            u32p,
            u8p,
        ]
        lib.arena_resolve_layer.restype = ctypes.c_int

        lib.arena_join_layer.argtypes = [vp]
        lib.arena_join_layer.restype = ctypes.c_int

        lib.arena_submit_candidates.argtypes = [
            vp,
            ctypes.c_int,
            i32p,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.arena_submit_candidates.restype = ctypes.c_int

        lib.arena_submit_lookahead.argtypes = [
            vp,
            ctypes.c_int,
            f32p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
        ]
        lib.arena_submit_lookahead.restype = ctypes.c_int

        lib.arena_flush_all.argtypes = [vp]
        lib.arena_flush_all.restype = None

        lib.arena_export_hot.argtypes = [
            vp,
            i32p,
            i32p,
            u64p,
            u8p,
            u8p,
            f32p,
            ctypes.c_int32,
        ]
        lib.arena_export_hot.restype = ctypes.c_int32

        lib.arena_export_free_pages.argtypes = [vp, i32p, ctypes.c_int32]
        lib.arena_export_free_pages.restype = ctypes.c_int32

        lib.arena_export_free_slots.argtypes = [vp, ctypes.c_int, u64p, ctypes.c_int32]
        lib.arena_export_free_slots.restype = ctypes.c_int32

        lib.arena_check_absent.argtypes = [
            vp,
            ctypes.c_int,
            i32p,
            ctypes.c_int32,
            u8p,
        ]
        lib.arena_check_absent.restype = None

        lib.arena_active_la_count.argtypes = [vp]
        lib.arena_active_la_count.restype = ctypes.c_int32

        lib.arena_get_stats.argtypes = [vp, u64p]
        lib.arena_get_stats.restype = None

        lib.arena_verify_invariants.argtypes = [vp]
        lib.arena_verify_invariants.restype = ctypes.c_int

        _C_ARENA_LIB = lib
        return lib
    except Exception:
        return None


class FastArenaRing:
    """C11-backed zero-copy decode arena and priority lookahead ring over `_Arena.slab`.

    Takes exclusive ownership of `_Arena`'s slab slots during decode, imports the
    warm post-prefill state in <1 ms, and exports the updated hot set + stats
    back to `_Arena` cleanly upon `close()`.
    """

    def __init__(
        self,
        arena: Any,
        bank: Any,
        *,
        ring_headroom_bytes: int | None = None,
        num_workers: int | None = None,
        dyn_quota: bool = True,
    ) -> None:
        lib = load_arena_ring_lib()
        if lib is None:
            raise RuntimeError("C11 _arena_ring library unavailable")
        self._lib = lib
        self.arena = arena
        self.bank = bank
        self._closed = False
        self._ptr: Any = None

        if arena.jobs:
            arena.join()
        if arena.transient:
            arena._unpin()

        # Map actual model layer indices (e.g. 5,7,9,...,66) to dense C slots 0..L-1
        layer_ids = sorted(bank.fds.keys())
        if len(layer_ids) > 32:
            raise ValueError(f"FastArenaRing supports at most 32 layers, got {len(layer_ids)}")
        self._layer_ids = layer_ids
        self._layer_to_idx = {lyr: idx for idx, lyr in enumerate(layer_ids)}
        self._layer_base = int(bank.layer_base)

        # Rate size mapping: size_bytes -> rate_id
        # Use bank's actual mixed rate_ids when available so rate_id matches bank._rate_np!
        rate_size_map: dict[int, int] = {}
        for lyr in layer_ids:
            rates = bank.rates[lyr]
            sizes = bank.sizes[lyr]
            for r, sz in zip(rates, sizes):
                ri = int(r)
                if ri not in rate_size_map:
                    rate_size_map[ri] = int(sz)
        self._rate_size_map = rate_size_map
        self._size_to_rate = {sz: r for r, sz in rate_size_map.items()}

        n_pages = int(arena.slab.shape[0])
        page_words = int(arena.width)
        min_words = min(sz // 4 for sz in rate_size_map.values())
        max_spp = max(1, page_words // min_words)
        max_sz = max(rate_size_map.values())

        if ring_headroom_bytes is None:
            # Reserve ~48 mixed-rate slots (~80-95 MB, zero extra RAM!) above hot_cap
            # so speculative P1 LA + pinned + transient never evict ST_HOT entries.
            ring_headroom_bytes = min(
                max(2 * page_words * 4, 48 * max_sz),
                max(0, arena.capacity - arena._bypass_headroom) // 4,
            )
        if num_workers is None:
            num_workers = int(os.environ.get("LAMQ_M5_IO_THREADS", "8"))

        slab_ptr = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(arena.host)))
        ptr = lib.arena_create(
            int(arena.capacity),
            int(arena._bypass_headroom),
            int(ring_headroom_bytes),
            ctypes.c_void_p(slab_ptr),
            int(n_pages),
            int(page_words),
            int(max_spp),
            int(num_workers),
            1 if (dyn_quota and os.environ.get("LAMQ_M5_DYN_QUOTA", "1") != "0") else 0,
            0,
        )
        if not ptr:
            raise MemoryError("arena_create failed")
        self._ptr = ptr

        for r, sz in rate_size_map.items():
            lib.arena_set_rate_spec(ptr, int(r), int(sz))

        # Register all layers using Exclusive UBC L2 fd (`ubc_fds`) for decode reads!
        ubc_fds = getattr(bank, "ubc_fds", bank.fds)
        hot_cap = max(1, arena.capacity - arena._bypass_headroom - ring_headroom_bytes)
        for idx, lyr in enumerate(layer_ids):
            rates_np = np.ascontiguousarray(bank._rate_np[lyr], dtype=np.uint8)
            sizes_np = np.ascontiguousarray(bank.sizes[lyr], dtype=np.uint32)
            offs_np = np.ascontiguousarray(bank.file_offsets[lyr], dtype=np.int64)
            akey = self._layer_base + lyr
            q = arena.layer_quota(akey)
            init_q = float(q) if q is not None else float(hot_cap) / max(1, len(layer_ids))
            # Scale quota down proportionally to ring_headroom_bytes
            if arena.capacity - arena._bypass_headroom > 0:
                init_q *= float(hot_cap) / float(arena.capacity - arena._bypass_headroom)
            mean_sz = float(sizes_np.mean()) if sizes_np.size else float(max_sz)
            weight = 1.0 + 320_000.0 / max(1.0, mean_sz)
            lib.arena_register_layer(
                ptr,
                int(idx),
                int(ubc_fds.get(lyr, bank.fds[lyr])),
                int(rates_np.size),
                rates_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sizes_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                offs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_double(init_q),
                ctypes.c_double(weight),
            )

        # Import free pages
        if arena.pages:
            fp_np = np.ascontiguousarray(arena.pages, dtype=np.int32)
            lib.arena_import_free_pages(
                ptr, fp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(fp_np.size)
            )

        # Import free slots per rate
        for sz, free_set in arena.free.items():
            if not free_set:
                continue
            r = self._size_to_rate.get(int(sz))
            if r is None:
                continue
            fs_np = np.ascontiguousarray(list(free_set), dtype=np.uint64)
            lib.arena_import_free_slots(
                ptr,
                int(r),
                fs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                int(fs_np.size),
            )

        # Import resident hot experts in exact tier order (tier 0..15, LRU head -> tail)
        h_lyrs: list[int] = []
        h_exps: list[int] = []
        h_woffs: list[int] = []
        h_tiers: list[int] = []
        h_seen: list[int] = []
        h_freqs: list[float] = []
        for t in range(16):
            for key in arena.tiers[t].keys():
                akey, e = key
                lyr = akey - self._layer_base
                idx = self._layer_to_idx.get(lyr)
                if idx is None:
                    continue
                h_lyrs.append(idx)
                h_exps.append(int(e))
                h_woffs.append(int(arena.offsets[key]))
                h_tiers.append(t)
                h_seen.append(min(15, int(arena.seen_cnt.get(key, 1))))
                h_freqs.append(float(arena.freq.get(key, 1.0)))
        if h_lyrs:
            ly_np = np.ascontiguousarray(h_lyrs, dtype=np.int32)
            ex_np = np.ascontiguousarray(h_exps, dtype=np.int32)
            wo_np = np.ascontiguousarray(h_woffs, dtype=np.uint64)
            ti_np = np.ascontiguousarray(h_tiers, dtype=np.uint8)
            se_np = np.ascontiguousarray(h_seen, dtype=np.uint8)
            fr_np = np.ascontiguousarray(h_freqs, dtype=np.float32)
            lib.arena_import_hot(
                ptr,
                ly_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ex_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                wo_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ti_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                se_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                fr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(ly_np.size),
            )

        # Baseline Python arena stats so we can add exact deltas cleanly
        self._base_hits = int(arena.hits)
        self._base_misses = int(arena.misses)
        self._base_reads = int(arena.reads)
        self._base_transferred = int(arena.transferred)
        self._base_moves = int(arena.moves)

        # Pre-allocated reusable I/O buffers (zero per-layer malloc!)
        self._out_blocks = np.empty(256, dtype=np.uint32)
        self._out_rates = np.empty(256, dtype=np.uint8)
        self._stats_buf = np.empty(12, dtype=np.uint64)
        self._absent_buf = np.empty(64, dtype=np.uint8)
        self.predictor: Any = None
        # Self-throttling LA EMA: pauses speculative P1 reads + GPU syncs when L1 hit rate >=98.5%
        # (<0.25 misses/layer) and wakes instantaneously on any layer seeing >=2 misses.
        self._ema_miss_rate: float = 3.0
        self._la_throttle_floor: float = float(
            os.environ.get("LAMQ_M5_LA_THROTTLE_MISSES", "0.25")
        )

        # Queue-budgeted lookahead knobs (Track 1 Theorem 2 defaults; overridden by Sprint 11 OCO)
        self.min_margin_t1 = float(os.environ.get("LAMQ_M5_LA_MIN_MARGIN", "0.005"))
        self.max_k_t1 = int(os.environ.get("LAMQ_M5_LA_MAX_K", "8"))
        self.max_cold_t1 = int(os.environ.get("LAMQ_M5_LA_MAX_COLD", "2"))
        self.min_margin_tm = float(os.environ.get("LAMQ_M5_LA_MIN_MARGIN_TM", "0.02"))
        self.max_cold_tm = int(os.environ.get("LAMQ_M5_LA_MAX_COLD_TM", "2"))

    def check_absent(self, layer: int, cand_ids: np.ndarray) -> np.ndarray:
        """Return boolean mask of `cand_ids` currently `ST_ABSENT` (cold) in C11 arena."""
        idx = self._layer_to_idx.get(layer)
        arr = np.ascontiguousarray(cand_ids, dtype=np.int32).reshape(-1)
        n = int(arr.size)
        if idx is None or n == 0:
            return np.zeros(n, dtype=np.bool_)
        if n > self._absent_buf.size:
            self._absent_buf = np.empty(n, dtype=np.uint8)
        self._lib.arena_check_absent(
            self._ptr,
            int(idx),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            self._absent_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return self._absent_buf[:n].astype(np.bool_, copy=True)

    @property
    def active_la_count(self) -> int:
        return int(self._lib.arena_active_la_count(self._ptr)) if self._ptr else 0

    @property
    def la_throttled(self) -> bool:
        return self._la_throttle_floor > 0.0 and self._ema_miss_rate < self._la_throttle_floor

    def resolve_layer(self, layer: int, bank: Any, ids_np: np.ndarray):
        idx = self._layer_to_idx[layer]
        ids_i32 = np.ascontiguousarray(ids_np.reshape(-1), dtype=np.int32)
        n = int(ids_i32.size)
        if n > self._out_blocks.size:
            self._out_blocks = np.empty(n, dtype=np.uint32)
            self._out_rates = np.empty(n, dtype=np.uint8)
        n_crit = self._lib.arena_resolve_layer(
            self._ptr,
            int(idx),
            ids_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            self._out_blocks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._out_rates.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if n_crit < 0:
            raise RuntimeError(f"FastArenaRing exhausted resolving layer {layer}")
        if n_crit >= 2:
            self._ema_miss_rate = max(self._ema_miss_rate, float(n_crit))
        else:
            self._ema_miss_rate = 0.96 * self._ema_miss_rate + 0.04 * float(n_crit)
        if self.predictor is not None:
            self.predictor.observe_truth(layer, ids_i32)
        blks_mx = mx.array(self._out_blocks[:n].reshape(ids_np.shape), mx.uint32)
        rt_mx = mx.array(self._out_rates[:n].reshape(ids_np.shape), mx.uint8)
        return (blks_mx, rt_mx), n_crit, None

    def join_layer(self, n_crit: Any, _unused: Any = None) -> None:
        if n_crit:
            err = self._lib.arena_join_layer(self._ptr)
            if err != 0:
                raise OSError(err, os.strerror(err))

    def submit_lookahead(
        self,
        next_layer: int,
        bank: Any,
        scores_np: np.ndarray,
        *,
        tau: float | None = None,
        max_k: int | None = None,
        is_dsa_target: bool = False,
    ) -> int:
        idx = self._layer_to_idx.get(next_layer)
        if idx is None:
            return 0
        if self.predictor is not None and tau is None and max_k is None:
            cand_ids = self.predictor.select_candidates(
                next_layer,
                scores_np,
                self,
                is_dsa_target=is_dsa_target,
            )
            if len(cand_ids) == 0:
                return 0
            return self.submit_candidates(next_layer, cand_ids, len(cand_ids))
        sc = np.ascontiguousarray(scores_np, dtype=np.float32)
        t_len = int(sc.shape[0])
        return int(
            self._lib.arena_submit_lookahead(
                self._ptr,
                int(idx),
                sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                t_len,
                ctypes.c_float(self.min_margin_t1 if tau is None else -float(tau)),
                int(self.max_k_t1 if max_k is None else max_k),
                int(self.max_cold_t1),
                ctypes.c_float(self.min_margin_tm),
                int(self.max_cold_tm),
            )
        )

    def submit_candidates(
        self,
        next_layer: int,
        cand_ids: np.ndarray | list[int],
        max_submit: int,
    ) -> int:
        """Submit pre-ranked cold expert IDs into the C11 P1 non-polluting queue."""
        idx = self._layer_to_idx.get(next_layer)
        if idx is None or max_submit <= 0:
            return 0
        arr = np.ascontiguousarray(cand_ids, dtype=np.int32).reshape(-1)
        if arr.size == 0:
            return 0
        return int(
            self._lib.arena_submit_candidates(
                self._ptr,
                int(idx),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(arr.size),
                int(max_submit),
            )
        )

    def _read_c_stats(self) -> np.ndarray:
        self._lib.arena_get_stats(
            self._ptr, self._stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        )
        return self._stats_buf

    def sync_stats_to_arena(self) -> None:
        if self._ptr is None:
            return
        st = self._read_c_stats()
        a = self.arena
        a.hits = self._base_hits + int(st[0])
        a.misses = self._base_misses + int(st[1])
        a.reads = self._base_reads + int(st[2])
        a.transferred = self._base_transferred + int(st[3])
        a.moves = self._base_moves + int(st[4])
        a.used = int(st[5])

    @property
    def la_submitted(self) -> int:
        return int(self._read_c_stats()[6]) if self._ptr else 0

    @property
    def la_hits(self) -> int:
        return int(self._read_c_stats()[7]) if self._ptr else 0

    @property
    def la_wasted(self) -> int:
        return int(self._read_c_stats()[8]) if self._ptr else 0

    @property
    def la_cancelled(self) -> int:
        return int(self._read_c_stats()[9]) if self._ptr else 0

    @property
    def zero_copy_admits(self) -> int:
        return int(self._read_c_stats()[10]) if self._ptr else 0

    @property
    def last_fb_count(self) -> int:
        return int(self._read_c_stats()[11]) if self._ptr else 0

    def verify_invariants(self) -> int:
        if self._ptr is None:
            return 0
        return int(self._lib.arena_verify_invariants(self._ptr))

    def close(self) -> None:
        if self._closed or self._ptr is None:
            return
        self._closed = True
        lib = self._lib
        ptr = self._ptr
        a = self.arena
        try:
            lib.arena_flush_all(ptr)
            self.sync_stats_to_arena()

            # Export exact updated hot set, tiers, free pages, and free slots back to `_Arena`
            max_hot = len(self._layer_ids) * 512
            out_lyrs = np.empty(max_hot, dtype=np.int32)
            out_exps = np.empty(max_hot, dtype=np.int32)
            out_woffs = np.empty(max_hot, dtype=np.uint64)
            out_tiers = np.empty(max_hot, dtype=np.uint8)
            out_seen = np.empty(max_hot, dtype=np.uint8)
            out_freqs = np.empty(max_hot, dtype=np.float32)
            n_hot = int(
                lib.arena_export_hot(
                    ptr,
                    out_lyrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_exps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_woffs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    out_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_seen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_freqs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    max_hot,
                )
            )

            n_pages = int(a.slab.shape[0])
            out_fpg = np.empty(n_pages, dtype=np.int32)
            n_fpg = int(
                lib.arena_export_free_pages(
                    ptr,
                    out_fpg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    n_pages,
                )
            )

            # Rebuild Python `_Arena` metadata cleanly from exported C state
            a.hot.clear()
            a.staged.clear()
            a.offsets.clear()
            a.block_offsets.clear()
            a.owners.clear()
            a.transient.clear()
            a.layer_used.clear()
            for t_od in a.tiers:
                t_od.clear()
            a.tier_of.clear()
            a.seen_cnt.clear()
            a._inflight.clear()
            for arr in a._layer_blocks.values():
                arr.fill(0xFFFFFFFF)

            a.pages = out_fpg[:n_fpg].tolist()
            a.free = {int(sz): set() for sz in a.free}
            for r, sz in self._rate_size_map.items():
                max_fs = n_pages * max(1, int(a.width) // (sz // 4))
                out_fs = np.empty(max_fs, dtype=np.uint64)
                n_fs = int(
                    lib.arena_export_free_slots(
                        ptr,
                        int(r),
                        out_fs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        max_fs,
                    )
                )
                a.free[int(sz)] = set(int(w) for w in out_fs[:n_fs].tolist())

            used = 0
            host = a.host
            for i in range(n_hot):
                lyr = self._layer_ids[int(out_lyrs[i])]
                akey = self._layer_base + lyr
                e = int(out_exps[i])
                key = (akey, e)
                woff = int(out_woffs[i])
                sz = int(self.bank.sizes[lyr][e])
                view = host[woff : woff + sz // 4]
                t = int(out_tiers[i])
                a.offsets[key] = woff
                blk = woff >> 2
                a.block_offsets[key] = blk
                arr = a._layer_blocks.get(akey)
                if arr is not None:
                    arr[e] = blk
                a.owners[woff] = key
                a.hot[key] = view
                a.tiers[t][key] = view
                a.tier_of[key] = t
                a.seen_cnt[key] = int(out_seen[i])
                a.freq[key] = float(out_freqs[i])
                used += sz
                a.layer_used[akey] += sz
            a.used = used
        finally:
            self._ptr = None
            lib.arena_destroy(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
