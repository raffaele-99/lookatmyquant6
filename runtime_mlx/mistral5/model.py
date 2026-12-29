"""Packed Mistral 5 Nano inference on Apple silicon."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import gc
import io
import json
import math
import mmap
import os
import pickle
import resource
import struct
import sys
import time
import weakref
import zipfile
from collections import Counter, OrderedDict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import mlx.core as mx
import numpy as np

from . import FORMAT, MAC_CACHE_BYTES, MAC_PRESET, MIXED_RATES
from ..common.weight_codecs import (
    bf12_exact_dequant,
    bf12_exact_matmul,
    cert5p1_lm6_full,
    fused_clamped_relu2_sparse_q4_zp16,
    q4_zp16_matmul,
)
from . import metal_kernels as metal
from .cache import (
    LONG_PREFILL_THRESHOLD,
    MIXER_CHUNK,
    GenerationStats,
    Prefix,
    expert_window,
    next_cache_capacity as _next_cache_capacity,
    prefill_buffer_limits,
    prefill_buffer_runs,
    prefill_cache_capacity,
    prefill_packing,
    prefill_wired_headroom_bytes,
    prefill_wired_min_seq,
    prompt_spans,
    recommend_arena_bytes,
)
from .layout import validate_affine, validate_books, validate_layers


def _json(path):
    return json.loads(Path(path).read_bytes())


def _config(params):
    g, a, m = params["gdp"], params["dsa"], params["moe"]
    w, draft = params["residual"]["wide_residual"], params["mtp"]
    pattern = params["hybrid_layer_pattern"]
    if (
        g["num_householder"] != 3
        or params["n_kv_heads"] != 1
        or params["nope"] != "nope"
        or params["squared_relu_tanh_clamp_scale"] != 16
        or not m["shortcut_moe_pos1"]
        or len(pattern) != params["n_layers"]
    ):
        raise ValueError("unsupported architecture")
    blocks = [
        (i, ch, pattern[i + 1 : i + 2]) for i, ch in enumerate(pattern) if ch in "M*"
    ]
    return SimpleNamespace(
        image_token_id=params.get("vision_encoder", {}).get("image_token_id"),
        dim=params["dim"],
        vocab_size=params["vocab_size"],
        blocks=blocks,
        heads=params["n_heads"],
        head_dim=params["head_dim"],
        norm_eps=params["norm_eps"],
        sharing=a["sharing"].split(",")
        if a.get("sharing")
        else ["full"] * len(pattern),
        index_heads=a["n_heads"],
        index_dim=a["head_dim"],
        index_topk=a["topk"],
        index_eps=a["norm_eps"],
        fp8_index=a["fp8_indexer"],
        fp8_kv=a["fp8_kv_cache"],
        linear_heads=g["n_qk_heads"],
        key_dim=g["qk_head_dim"],
        value_dim=g["v_head_dim"],
        kernel=g["conv_kernel_size"],
        decay_floor=g["decay"]["lower_bound"],
        experts=m["num_experts"],
        top_k=m["num_experts_per_tok"],
        latent=m["expert_latent_dim"],
        expert_hidden=m["expert_hidden_dim"],
        routed_scale=m["routed_scale"],
        streams=w["num_residuals"],
        max_forget=w["retention"]["max_forget"],
        max_position_embeddings=params["max_position_embeddings"],
        mtp_layers=draft["n_layers"],
        mtp_depth=draft["depth"],
        mtp_fp8_kv=(
            draft["dsa"]["fp8_kv_cache"]
            or (
                params["head_dim"] % 128 == 0
                and os.environ.get("LAMQ_M5_MTP_FP8_KV", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
        ),
    )


_lib = ctypes.CDLL(None, use_errno=True)
_pread = _lib.pread
_mincore = getattr(_lib, "mincore", None)
if _mincore is not None:
    _mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    _mincore.restype = ctypes.c_int
_msync = getattr(_lib, "msync", None)
if _msync is not None:
    _msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _msync.restype = ctypes.c_int
_MS_INVALIDATE = 2


@mx.compile
def _gdp_decay_beta_compiled(decay_raw, beta_raw, dt_bias, a_log):
    decay = decay_raw.astype(mx.float32) + dt_bias.astype(mx.float32)
    g = -mx.exp(a_log.astype(mx.float32)) * mx.logaddexp(decay, 0.0)
    beta = mx.sigmoid(beta_raw.astype(mx.float32))
    return g, beta
_pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_pread.restype = ctypes.c_ssize_t


def _read_into(fd, offset, buf):
    """CDLL releases the GIL. buf owns this shared Metal allocation until return."""
    address = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(buf)))
    pos = 0
    while pos < buf.nbytes:
        n = _pread(fd, address + pos, min(64 << 20, buf.nbytes - pos), offset + pos)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if not n:
            raise EOFError(f"short read at {offset + pos}")
        pos += n


def _mmap_is_warm(mm, threshold: float = 0.90, limit_bytes: int | None = None) -> bool:
    """Return True when >= `threshold` of `mm`'s pages are already resident in XNU UBC."""
    if sys.platform != "darwin" or mm is None or _mincore is None:
        return False
    n = len(mm) if limit_bytes is None else min(len(mm), int(limit_bytes))
    if n < 65536:
        return False
    pg = max(16384, mmap.PAGESIZE)
    npages = (n + pg - 1) // pg
    vec = (ctypes.c_ubyte * npages)()
    arr = np.frombuffer(mm, dtype=np.uint8, count=n)
    try:
        rc = _mincore(
            ctypes.c_void_p(int(arr.ctypes.data)),
            ctypes.c_size_t(n),
            ctypes.cast(vec, ctypes.c_char_p),
        )
    finally:
        del arr
    if rc != 0:
        return False
    res = int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
    return (res / npages) >= threshold


def _evict_ubc_file(mm) -> None:
    """Reclaim APFS-leaked F_NOCACHE=1 UBC pages for a streamed layer back to XNU free list."""
    if sys.platform != "darwin" or mm is None or _msync is None:
        return
    n = len(mm)
    if n < 16384:
        return
    arr = np.frombuffer(mm, dtype=np.uint8, count=n)
    try:
        _msync(ctypes.c_void_p(int(arr.ctypes.data)), ctypes.c_size_t(n), _MS_INVALIDATE)
    finally:
        del arr


def _promote_mmap_active(mm, limit_bytes: int | None = None) -> None:
    """Touch 1 byte per 16 KB page of a read-only clean-mmap to promote pages to XNU ACTIVE queue."""
    if sys.platform != "darwin" or mm is None:
        return
    n = len(mm) if limit_bytes is None else min(len(mm), int(limit_bytes))
    pg = max(16384, mmap.PAGESIZE)
    if n < pg:
        return
    arr = np.frombuffer(mm, dtype=np.uint8, count=n)
    try:
        int(arr[::pg].sum())
    finally:
        del arr


def _warm_mmap_active(fd: int, mm, limit_bytes: int | None = None) -> None:
    """Warm a clean-mmap file into XNU UBC sequentially (0 MB phys_footprint) and promote ACTIVE."""
    if sys.platform != "darwin" or mm is None:
        return
    n = len(mm) if limit_bytes is None else min(len(mm), int(limit_bytes))
    pg = max(16384, mmap.PAGESIZE)
    if n < pg:
        return
    if not _mmap_is_warm(mm, threshold=0.95, limit_bytes=n):
        chunk = 4 << 20
        pos = 0
        while pos < n:
            data = os.pread(fd, min(chunk, n - pos), pos)
            if not data:
                break
            pos += len(data)
    _promote_mmap_active(mm, limit_bytes=n)


def _advise_mmap_warm(mtp, hot_embed) -> None:
    """Restore the draft experts and hot embedding rows sequentially before decode."""
    for owner in (getattr(mtp, "bank", None), hot_embed):
        if hasattr(owner, "advise_mmap_warm"):
            owner.advise_mmap_warm()


def _want_mmap_prefill_copy(mm) -> bool:
    """Use zero-syscall parallel mmap copy when UBC-warm (58 GB/s), else pread (full SSD speed)."""
    raw = os.environ.get("LAMQ_M5_MMAP_PREFILL_COPY", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("force", "always"):
        return True
    return _mmap_is_warm(mm)


_MMAP_COPY_CHUNK_WORDS = 1 << 20  # 4 MiB uint32 slice per worker for parallel NVMe/UBC copy


def _copy_mmap_range(src_u32: np.ndarray, w0: int, dst_view: np.ndarray) -> None:
    """Copy contiguous uint32 words from clean-mmap into a Metal staging view (GIL-free)."""
    np.copyto(dst_view, src_u32[w0 : w0 + dst_view.size])


def _submit_mmap_run(
    pool,
    mm,
    src_u32: np.ndarray,
    origin: int,
    view: np.ndarray,
    *,
    advise: bool = True,
) -> list:
    """Advise XNU UBC for a contiguous mmap run and fan out parallel GIL-free copies."""
    nbytes = int(view.nbytes)
    if (
        advise
        and mm is not None
        and nbytes >= 65536
        and hasattr(mm, "madvise")
        and hasattr(mmap, "MADV_WILLNEED")
    ):
        pg = max(16384, mmap.PAGESIZE)
        a0 = origin & ~(pg - 1)
        a1 = min(len(mm), (origin + nbytes + pg - 1) & ~(pg - 1))
        if a1 > a0:
            try:
                mm.madvise(mmap.MADV_WILLNEED, a0, a1 - a0)
            except OSError:
                pass
    w0 = origin >> 2
    n_words = int(view.size)
    if n_words <= _MMAP_COPY_CHUNK_WORDS:
        return [pool.submit(_copy_mmap_range, src_u32, w0, view)]
    jobs = []
    for off in range(0, n_words, _MMAP_COPY_CHUNK_WORDS):
        end = min(n_words, off + _MMAP_COPY_CHUNK_WORDS)
        jobs.append(pool.submit(_copy_mmap_range, src_u32, w0 + off, view[off:end]))
    return jobs


_F_RDAHEAD = 45  # Darwin fcntl flag to disable speculative read-ahead on random reads


def _open(stack, path, nocache=False, *, rdahead=True):
    fd = os.open(path, os.O_RDONLY)
    stack.callback(os.close, fd)
    if nocache and hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    if not rdahead and sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, _F_RDAHEAD, 0)
        except OSError:
            pass
    return fd


def memory_report():
    # TASK_VM_INFO revision 1, 18 eight-byte fields precede phys_footprint
    # (region_count and page_size occupy one field together).
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "mlx_active_bytes": mx.get_active_memory(),
        "mlx_peak_bytes": mx.get_peak_memory(),
        "ru_maxrss_bytes": usage if sys.platform == "darwin" else usage * 1024,
    }
    if sys.platform == "darwin":
        info = (ctypes.c_uint64 * 64)()
        length = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        task = ctypes.c_uint32.in_dll(_lib, "mach_task_self_")
        status = _lib.task_info(task, 22, ctypes.byref(info), ctypes.byref(length))
        if status or length.value < 38:
            raise RuntimeError(f"TASK_VM_INFO failed ({status})")
        result["phys_footprint_bytes"] = info[18]
        if length.value >= 44:
            result["peak_footprint_bytes"] = info[21]
    return result


class _Books(pickle.Unpickler):
    """Only contiguous CPU HalfStorage vectors in the packer's ZIP archive."""

    def __init__(self, archive):
        self.archive = archive
        (name,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        self.prefix = name.removesuffix("data.pkl")
        super().__init__(io.BytesIO(archive.read(name)))

    def persistent_load(self, key):
        kind, storage, index, device, size = key
        if (
            kind != "storage"
            or storage != "F16"
            or device != "cpu"
            or not index.isdecimal()
        ):
            raise ValueError("invalid codebook storage")
        raw = self.archive.read(self.prefix + "data/" + index)
        if len(raw) != 2 * size:
            raise ValueError("invalid codebook bytes")
        return np.frombuffer(raw, "<f2")

    @staticmethod
    def _tensor(storage, offset, shape, stride, *_):
        if (
            stride != (1,)
            or len(shape) != 1
            or offset < 0
            or offset + shape[0] > len(storage)
        ):
            raise ValueError("invalid codebook layout")
        return mx.array(storage[offset : offset + shape[0]])

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "HalfStorage"): "F16",
            ("torch._utils", "_rebuild_tensor_v2"): self._tensor,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError("unsupported codebook type")
        return allowed[module, name]


def _tables(root):
    with zipfile.ZipFile(root / "codebooks.pt") as archive:
        return _Books(archive).load()


class _Safe:
    """Lazy named tensor reads. No persistent mapping of a streamed encoder."""

    _types: ClassVar = {
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "U8": mx.uint8,
        "I32": mx.int32,
        "U32": mx.uint32,
    }

    def __init__(self, stack, path):
        self.fd = _open(stack, path)
        (length,) = struct.unpack("<Q", os.pread(self.fd, 8, 0))
        self.base = 8 + length
        size = os.fstat(self.fd).st_size
        if self.base > size:
            raise EOFError("truncated safetensors header")
        self.header = json.loads(os.pread(self.fd, length, 8))
        self.header.pop("__metadata__", None)
        for item in self.header.values():
            start, end = item["data_offsets"]
            dtype = self._types[item["dtype"]]
            if (
                start < 0
                or self.base + end > size
                or end - start != math.prod(item["shape"]) * dtype.size
            ):
                raise ValueError("invalid safetensors offsets")

    def __getitem__(self, key):
        item = self.header[key]
        start, end = item["data_offsets"]
        buf = mx.zeros((end - start,), mx.uint8)
        mx.eval(buf)
        _read_into(self.fd, self.base + start, buf)
        return buf.view(self._types[item["dtype"]]).reshape(item["shape"])


class _Linears:
    _bf12_hoisted: dict[Any, mx.array] | None = None

    def __init__(self, root, info, path):
        self.tables = _tables(root)
        with ExitStack() as files:
            src = _Safe(files, root / path)
            self.weights = {
                k: src[k]
                for k in src.header
                if not k.endswith((".codes", ".scales", ".biases", ".qscale_weight"))
            }
            self.packed = {}
            self.repacked = {}
            self.fused = {}
            self.bf12 = {}
            self.zp16 = {}
            self.sparse_w2 = {}
            self.cert5p1 = {}
            self.lm6_native = {}
            self._bf12_hoisted = None
            for k, meta in info["matrices"].items():
                codes, scales = src[k + ".codes"], src[k + ".scales"]
                packed = dict(meta, codes=codes, scales=scales)
                if meta["rate"] == "q4_g64":
                    biases = src[k + ".biases"]
                    validate_affine(
                        k, meta, codes, scales, biases, mx.int32, mx.bfloat16
                    )
                    packed.update(codes=codes.view(mx.uint32), biases=biases)
                self.packed[k] = packed
        mx.eval(
            self.weights,
            self.tables,
            [
                v
                for p in self.packed.values()
                for v in p.values()
                if isinstance(v, mx.array)
            ],
        )

    def linear(self, x, name):
        key = name + ".weight"
        rep = self.repacked.get(key)
        if rep is not None:
            from .repack import call_repacked

            return call_repacked(x, rep)
        flm6 = self.lm6_native.get(key)
        if flm6 is not None:
            return metal.fused_lm6_single(x, flm6)
        zp = self.zp16.get(key)
        if zp is not None:
            return q4_zp16_matmul(x, zp[0], zp[1])
        bf12 = self.bf12.get(key)
        if bf12 is not None:
            if self._bf12_hoisted is not None and (x.size // bf12.cols) > 8:
                w = self._bf12_hoisted.get(id(bf12))
                if w is None:
                    w = bf12_exact_dequant(bf12)
                    mx.eval(w)
                    self._bf12_hoisted[id(bf12)] = w
                return mx.matmul(x, w.T).astype(x.dtype)
            return bf12_exact_matmul(x, bf12)
        c5 = self.cert5p1.get(key)
        if c5 is not None:
            z = metal.rotate(x.astype(mx.float32), c5.seed, c5.block)
            return cert5p1_lm6_full(z, c5, self.tables["lm6"])
        if key in self.packed:
            p = self.packed[key]
            if p["rate"] == "q4_g64":
                return mx.quantized_matmul(
                    x,
                    p["codes"],
                    scales=p["scales"],
                    biases=p["biases"],
                    transpose=True,
                    group_size=p["group_size"],
                    bits=p["bits"],
                )
            return metal.dense(x, p, self.tables[p["rate"]])
        return metal.plain(x, self.weights[key])


# Empirical-Bayes Dirichlet Fractional-Knapsack per-layer quota weights across
# Mistral 5 Nano's 28 MoE layers (captures the 3.13x effective-support asymmetry
# between high-entropy cheap early layers L05-L14 and Zipf-concentrated deep layers).
_KNAPSACK_LAYER_WEIGHTS: dict[int, float] = {
    5: 1.51, 7: 1.51, 9: 1.47, 12: 1.35, 14: 1.46,
    16: 1.19, 18: 1.07, 21: 0.88, 23: 1.09, 25: 0.87, 27: 0.86,
    30: 0.77, 32: 0.84, 34: 0.82, 36: 0.88, 39: 0.69, 41: 0.95, 43: 0.82, 45: 0.94,
    48: 0.88, 50: 0.96, 52: 0.75, 54: 0.83, 57: 0.82, 59: 0.84, 61: 0.93, 64: 0.96, 66: 1.11,
}
_KNAPSACK_LATENCY_BYTES = 320_000.0  # tau_lat (~120 us) * B_NVMe (~2.66 GB/s)


class _Arena:
    """Byte-bounded global LRU in one shared Metal allocation.

    Each page holds records of a single size. A free slot is just a word
    offset, so hits, evictions and reads don't create or evaluate MLX arrays.
    A layer's routed IDs fence the previous layer before we reuse its slots.
    """

    def __init__(self, stack, capacity, slots):
        io_threads = max(1, min(16, int(os.environ.get("LAMQ_M5_IO_THREADS", "8"))))
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=io_threads))
        self.capacity, self.slots = capacity, slots
        self.hot = OrderedDict()
        self.staged = OrderedDict()
        self.jobs = []
        self.used = self.hits = self.misses = self.transferred = self.reads = 0
        self.slab = None
        self.offsets = {}
        self.block_offsets = {}
        self.owners = {}
        self.transient = {}
        self.moves = 0
        self._layer_blocks = {}
        self.layer_used = Counter()
        self.layer_routes = Counter()
        self.freq = {}
        self.tiers = [OrderedDict() for _ in range(16)]
        self.tier_of = {}
        self.seen_cnt = {}
        self._steps = 0
        self._miss_since_age = 0
        self._bypass_headroom = 0
        self._inflight = set()
        self._target_layers = []
        self.num_layers = 0
        self.has_draft = False
        self._base_capacity = capacity
        self._reserve_budget = capacity
        self._reserve_spec = None
        self._lookahead_ring = None
        self._borrowed_bytes = 0
        self._last_prompt_len = 0
        self._mmap_target_bytes = 0

    def get_lookahead_ring(self, n_slots: int = 56, *, bank=None):
        """Lazily attach C11 zero-copy `FastArenaRing` (or fallback `_LookaheadRing`) over `self.slab`."""
        ring = self._lookahead_ring
        if ring is not None:
            return ring
        if (
            self.slab is None
            or self.slots is not None
            or not self.free
            or self.width <= 0
        ):
            return None
        max_sz = max(self.free)
        if self.capacity < 128 * max_sz:
            return None
        if bank is not None and getattr(bank, "mixed", False) and not self.has_draft:
            try:
                from .arena_ring import FastArenaRing, load_arena_ring_lib

                if load_arena_ring_lib() is not None:
                    ring = FastArenaRing(self, bank)
                    self._lookahead_ring = ring
                    return ring
            except Exception:
                pass
        page_bytes = self.width * 4
        per_page = page_bytes // max_sz
        if per_page <= 0:
            return None
        n_pages = max(1, (n_slots + per_page - 1) // per_page)
        reserve_bytes = (n_pages + 1) * page_bytes
        if self.capacity - self._bypass_headroom <= reserve_bytes + 2 * page_bytes:
            return None
        ring = _LookaheadRing(self, n_pages, per_page, max_sz, reserve_bytes)
        self._lookahead_ring = ring
        return ring

    def release_lookahead(self):
        """Drain and return any active lookahead ring slots back to `self`."""
        ring = self._lookahead_ring
        if ring is not None:
            self._lookahead_ring = None
            ring.close()

    def resize_for_context(
        self, prompt_len: int, *, kv_compressed: bool | str = False, before_resize=None
    ) -> bool:
        """Rebind the slab after native suspension. Restore the full budget for shorter prompts."""
        self._last_prompt_len = max(0, int(prompt_len))
        if (
            self.slots is not None
            or self._reserve_spec is None
            or (prompt_len <= 65536 and self._reserve_budget == self._base_capacity)
            or os.environ.get("LAMQ_M5_AUTO_ARENA", "1") == "0"
        ):
            return False
        from ..common.metal_ops import apple_silicon_memory_bytes

        target = recommend_arena_bytes(
            prompt_len,
            apple_silicon_memory_bytes(),
            self._base_capacity,
            kv_compressed=kv_compressed,
        )
        cur_bytes = int(self.slab.nbytes) if self.slab is not None else int(self.capacity)
        # Compare the requested budget separately from the usable record space.
        # Page padding can reduce the latter by more than 100 MB.
        if target == self._reserve_budget or cur_bytes <= target <= self._reserve_budget:
            return False
        if self._borrowed_bytes:
            raise RuntimeError("cannot resize the expert arena with borrowed prefill buffers")
        if before_resize is not None:
            before_resize()
        self.release_lookahead()
        if self.jobs:
            self.join()
        mx.synchronize()
        self._unpin()
        self.hot.clear()
        self.staged.clear()
        self.offsets.clear()
        self.block_offsets.clear()
        self.owners.clear()
        self.transient.clear()
        self.layer_used.clear()
        for t_od in self.tiers:
            t_od.clear()
        self.tier_of.clear()
        self.seen_cnt.clear()
        self._inflight.clear()
        for arr in self._layer_blocks.values():
            arr.fill(0xFFFFFFFF)
        self.used = 0
        self._bypass_headroom = 0
        self.slab = None
        self.host = None
        gc.collect()
        mx.clear_cache()
        self.capacity = target
        sizes, experts, max_routes, min_bytes, size_counts, max_per_layer, priority_counts = (
            self._reserve_spec
        )
        self.reserve(
            sizes,
            experts,
            max_routes,
            min_bytes=min_bytes,
            size_counts=size_counts,
            max_per_layer=max_per_layer,
            priority_counts=priority_counts,
        )
        self._reserve_budget = target
        return True

    def reserve(
        self,
        sizes,
        experts,
        max_routes=0,
        *,
        min_bytes=0,
        size_counts=None,
        max_per_layer=None,
        priority_counts=None,
    ):
        sizes = tuple(sizes)
        if self._reserve_spec is None:
            self._reserve_spec = (
                sizes,
                experts,
                max_routes,
                min_bytes,
                size_counts,
                max_per_layer,
                priority_counts,
            )
        if size_counts is not None:
            total_model_bytes = sum(s * c for s, c in size_counts.items())
            budget = min(self.capacity, total_model_bytes)
        else:
            budget = min(self.capacity, sum(sizes) * experts)
        if self.slots is not None:
            budget = min(budget, self.slots * max(sizes))
        sizes = set(sizes)
        # A very small (even zero) cache still needs the current verification
        # batch. Those slots are never admitted above the user's LRU limit.
        self.working_bytes = max(
            budget, min_bytes, min(experts, max_routes) * max(sizes)
        )

        # When multiple record sizes share a byte-bounded global LRU slab, keep
        # the Metal allocation strictly <= budget (saving ~250 MB of extra
        # partial-page padding) while preserving full dynamic global LRU across
        # all bitrates so hot late-layer r4/r5/r6 experts never starve.
        if (
            len(sizes) > 1
            and self.slots is None
            and budget >= min_bytes
            and budget >= (len(sizes) + 2) * max(sizes)
        ):
            best = None
            for size in sizes:
                for n in range(1, 65):
                    page = n * size
                    if page < max(sizes) or page > budget:
                        continue
                    usable = min(page // s * s for s in sizes)
                    count = budget // page
                    if count <= len(sizes):
                        continue
                    eff_cap = (count - (len(sizes) - 1)) * usable - max(sizes)
                    if eff_cap < min_bytes:
                        continue
                    cand = (eff_cap, -(page * count), page, count)
                    if best is None or cand > best:
                        best = cand
            if best is not None:
                eff_cap, _, page, count = best
                self.capacity = min(self.capacity, eff_cap)
                self.working_bytes = max(self.capacity, min_bytes)
                max_sz = max(sizes)
                if self.capacity >= 128 * max_sz:
                    # Single-request B=1 needs at most 16 bypass slots (31.6 MB vs 94.8 MB).
                    self._bypass_headroom = 16 * max_sz
                self.width = page // 4
                self.slab = mx.empty((count, self.width), mx.uint32)
                mx.eval(self.slab)
                self.host = np.asarray(self.slab).reshape(-1)
                self.pages = list(range(count))
                self.free = {s: set() for s in sizes}
                return

        # Every full page accounts for at least 'usable' bytes of records.
        # One partial page per size suffices, even if the mix changes entirely.
        # Choose the least padding among page sizes ending on a record boundary.
        def layout(page):
            usable = min(page // s * s for s in sizes)
            count = max(1, (self.working_bytes + usable - 1) // usable + len(sizes) - 1)
            return page * count, page, count

        _, page, count = min(
            layout(n * size)
            for size in sizes
            for n in range(1, 65)
            if n * size >= max(sizes)
        )
        self.width = page // 4
        self.slab = mx.empty((count, self.width), mx.uint32)
        mx.eval(self.slab)
        self.host = np.asarray(self.slab).reshape(-1)
        self.pages = list(range(count))
        self.free = {s: set() for s in sizes}

    def register_layer(self, layer, experts):
        self._layer_blocks[layer] = np.full(experts, 0xFFFFFFFF, dtype=np.uint32)
        if layer >= 0:
            self.num_layers += 1
            self._target_layers.append(layer)
        else:
            self.has_draft = True

    def layer_quota(self, akey):
        """Return Empirical-Bayes Fractional-Knapsack byte quota for target layer `akey`."""
        if akey < 0 or self.num_layers <= 1 or self.slots is not None:
            return None
        hot_cap = max(0, self._prefill_capacity())
        shares = self.num_layers + (1 if self.has_draft else 0)
        target_budget = (hot_cap * self.num_layers) // max(1, shares)
        if all(l in _KNAPSACK_LAYER_WEIGHTS for l in self._target_layers):
            w_sum = sum(_KNAPSACK_LAYER_WEIGHTS[l] for l in self._target_layers)
            return int(target_budget * (_KNAPSACK_LAYER_WEIGHTS[akey] / w_sum))
        return target_budget // max(1, self.num_layers)

    def ubc_layer_quota(self, akey):
        """Return Exclusive XNU UBC L2 byte budget for target layer `akey` (0 MB phys_footprint)."""
        if (
            akey < 0
            or self.num_layers <= 1
            or self.slots is not None
            or sys.platform != "darwin"
            or os.environ.get("LAMQ_M5_UBC_L2", "1").strip().lower()
            in ("0", "false", "no", "off")
        ):
            return 0
        raw_env = os.environ.get("LAMQ_M5_UBC_L2_BYTES")
        if raw_env is not None and raw_env.strip():
            total_ubc = max(0, int(raw_env.strip()))
        else:
            from ..common.metal_ops import apple_silicon_memory_bytes

            ram = apple_silicon_memory_bytes()
            # Keep Exclusive UBC L2 balanced with the MLX expert arena so total RAM + UBC
            # stays inside working set without inducing macOS memory compressor pressure.
            if ram <= (28 << 30):
                if int(getattr(self, "_mmap_target_bytes", 0) or 0) > 0:
                    return 0
                cap = int(getattr(self, "capacity", 0) or 0)
                total_ubc = min(
                    1_500_000_000, max(1_000_000_000, int(ram * 0.56) - cap)
                )
                if (
                    int(getattr(self, "_last_prompt_len", 0) or 0) > 196608
                    or cap <= 4_100_000_000
                ):
                    total_ubc = min(total_ubc, 1_200_000_000)
            else:
                total_ubc = min(3_500_000_000, max(0, int(ram * 0.14)))
        if total_ubc <= 0:
            return 0
        if all(l in _KNAPSACK_LAYER_WEIGHTS for l in self._target_layers):
            w_sum = sum(_KNAPSACK_LAYER_WEIGHTS[l] for l in self._target_layers)
            return int(total_ubc * (_KNAPSACK_LAYER_WEIGHTS[akey] / w_sum))
        return total_ubc // max(1, self.num_layers)

    def _tier_add(self, key, buf, tier):
        self.hot[key] = buf
        self.tiers[tier][key] = buf
        self.tier_of[key] = tier

    def _tier_remove(self, key):
        buf = self.hot.pop(key)
        b = self.tier_of.pop(key, None)
        if b is not None:
            self.tiers[b].pop(key, None)
        return buf

    def _tier_touch(self, key):
        self._steps += 1
        if self._steps % 120000 == 0:
            self._age_tiers()
        sc = self.seen_cnt.get(key, 0)
        if sc < 15:
            self.seen_cnt[key] = sc + 1
        b = self.tier_of.get(key)
        if b is not None:
            buf = self.tiers[b].pop(key)
            nb = min(15, b + 1)
            self.tiers[nb][key] = buf
            self.tier_of[key] = nb
        self.hot.move_to_end(key)

    def _min_tier(self):
        for b in range(16):
            if self.tiers[b]:
                return b
        return 16

    def _tier_pop_min(self):
        if self.slots is not None or self._bypass_headroom == 0:
            victim, buf = self.hot.popitem(last=False)
            b = self.tier_of.pop(victim, None)
            if b is not None:
                self.tiers[b].pop(victim, None)
            return victim, buf
        inflight = self._inflight
        for b in range(16):
            tb = self.tiers[b]
            if not tb:
                continue
            for victim, buf in tb.items():
                if victim not in inflight:
                    del tb[victim]
                    self.tier_of.pop(victim, None)
                    self.hot.pop(victim, None)
                    return victim, buf
        victim, buf = self.hot.popitem(last=False)
        b = self.tier_of.pop(victim, None)
        if b is not None:
            self.tiers[b].pop(victim, None)
        return victim, buf

    def _age_tiers(self):
        self._miss_since_age = 0
        new_tiers = [OrderedDict() for _ in range(16)]
        tier_of = self.tier_of
        freq = self.freq
        for b in range(16):
            base_nb = b >> 1
            for k, buf in self.tiers[b].items():
                # 2-timescale Mellin-Dirichlet floor: keep global heavy-hitters at tier >= 1.
                nb = max(1, base_nb) if (b > 0 and freq.get(k, 0.0) >= 16.0) else base_nb
                new_tiers[nb][k] = buf
                tier_of[k] = nb
        self.tiers = new_tiers
        seen = self.seen_cnt
        for k in list(seen):
            nv = seen[k] >> 1
            if nv:
                seen[k] = nv
            else:
                del seen[k]

    def decay_prefill_freq(self, factor: float = 0.5):
        """Exponentially decay prefill frequency counts between windows so late-context experts outrank Window 1."""
        if not self.freq:
            return
        for k in list(self.freq):
            nv = self.freq[k] * factor
            if nv >= 0.05:
                self.freq[k] = nv
            else:
                del self.freq[k]

    def demote_all_tiers(self):
        """Demote decode-promoted tiers back to tier 0 before a fresh full-prompt prefill."""
        t0 = self.tiers[0]
        tier_of = self.tier_of
        for b in range(1, 16):
            tb = self.tiers[b]
            if not tb:
                continue
            for k, buf in tb.items():
                t0[k] = buf
                tier_of[k] = 0
            tb.clear()
        seen = self.seen_cnt
        for k in list(seen):
            nv = seen[k] >> 1
            if nv:
                seen[k] = nv
            else:
                del seen[k]

    def replace_same_size(self, victim_key, new_key, src_words) -> bool:
        """O(1) zero-fragmentation in-place L1 slot replacement between equal-size experts in the same layer."""
        if victim_key not in self.hot or new_key in self.hot:
            return False
        buf = self.hot[victim_key]
        if buf.nbytes != src_words.nbytes:
            return False
        pos = self.offsets.pop(victim_key)
        blk = self.block_offsets.pop(victim_key, pos >> 2)
        self._tier_remove(victim_key)
        v_arr = self._layer_blocks.get(victim_key[0])
        if v_arr is not None:
            v_arr[victim_key[1]] = 0xFFFFFFFF
        buf[:] = src_words
        self.owners[pos] = new_key
        self.offsets[new_key] = pos
        self.block_offsets[new_key] = blk
        n_arr = self._layer_blocks.get(new_key[0])
        if n_arr is not None:
            n_arr[new_key[1]] = blk
        self._tier_add(new_key, buf, 0)
        return True

    def rebalance_hot(self):
        """Order prefill-tier resident experts by global Dantzig Knapsack density ascending.

        Coldest tail experts across all layers sit at the LRU head of tier 0,
        preventing an early-layer eviction cascade when decode begins.
        """
        t0 = self.tiers[0]
        if len(t0) <= 1:
            return
        freq = self.freq
        lroutes = self.layer_routes

        def _density(kv):
            k, buf = kv
            sz = max(1.0, float(buf.nbytes))
            p_hat = (freq.get(k, 0.0) + 0.5) / (lroutes.get(k[0], 0.0) + 256.0)
            return p_hat * (1.0 + _KNAPSACK_LATENCY_BYTES / sz)

        self.tiers[0] = OrderedDict(sorted(t0.items(), key=_density))

    def _reclaim(self):
        # Only another rate can have free slots when this rate needs a page.
        # Move at most one page. Reserve the whole batch before starting I/O.
        for size, free in self.free.items():
            words = size // 4
            count = self.width // words
            if len(free) < count:
                continue
            page = Counter(pos // self.width for pos in free).most_common(1)[0][0]
            start = page * self.width
            slots = range(start, start + count * words, words)
            free.difference_update(slots)
            for old in slots:
                key = self.owners.pop(old, None)
                if key is not None:
                    pos = free.pop()
                    dst = self.host[pos : pos + words]
                    dst[:] = self.host[old : old + words]
                    if key in self.hot:
                        self.hot[key] = dst
                        tb = self.tier_of.get(key)
                        if tb is not None:
                            self.tiers[tb][key] = dst
                    elif key in self.staged:
                        self.staged[key] = dst
                    self.owners[pos] = key
                    self.offsets[key] = pos
                    blk = pos >> 2
                    self.block_offsets[key] = blk
                    arr = self._layer_blocks.get(key[0])
                    if arr is not None:
                        arr[key[1]] = blk
                    self.moves += 1
            return page
        raise RuntimeError("expert arena exhausted")

    def _take(self, key, size):
        free = self.free[size]
        words = size // 4
        if not free:
            page = self.pages.pop() if self.pages else self._reclaim()
            start = page * self.width
            free.update(range(start, start + self.width // words * words, words))
        pos = free.pop()
        self.offsets[key] = pos
        blk = pos >> 2
        self.block_offsets[key] = blk
        arr = self._layer_blocks.get(key[0])
        if arr is not None:
            arr[key[1]] = blk
        self.owners[pos] = key
        return self.host[pos : pos + words]

    def _prefill_capacity(self):
        """Limit admission to the record space left after borrowing staging pages."""
        limit = self.capacity - self._bypass_headroom
        if self._borrowed_bytes:
            # A small bank can have a slab smaller than the configured cache.
            limit = min(limit, self.working_bytes) - self._borrowed_bytes
        return limit

    def borrow_prefill_bufs(
        self,
        prefill_limit,
        n_bufs: int = 2,
        *,
        allow_borrow: bool = True,
        fallback_bufs: int = 2,
    ):
        """Borrow up to `n_bufs` contiguous views, or allocate bounded standalone staging buffers."""
        n_bufs = max(2, int(n_bufs))
        fb_bufs = max(2, min(n_bufs, int(fallback_bufs)))
        self.release_lookahead()
        if allow_borrow and self.slab is not None and self.slots is None and self.width > 0:
            page_bytes = self.width * 4
            pages_per_buf = (prefill_limit + page_bytes - 1) // page_bytes
            # Account for partial pages at different rates. Admission honours the loan.
            padding = max(0, len(self.free) - 1) * page_bytes
            budget = min(
                self.slab.nbytes - self._borrowed_bytes - self.used - padding,
                self._prefill_capacity(),
            )
            n_bufs = min(n_bufs, budget // (pages_per_buf * page_bytes))
            runs = prefill_buffer_runs(self.pages, pages_per_buf, n_bufs)
            if len(runs) >= fb_bufs:
                bufs = [self.slab[a:b].reshape(-1)[: prefill_limit // 4] for a, b in runs]
                mx.eval(bufs)
                borrowed = {pg for a, b in runs for pg in range(a, b)}
                self.pages[:] = [pg for pg in self.pages if pg not in borrowed]
                self._borrowed_bytes += len(borrowed) * page_bytes

                def release():
                    self._borrowed_bytes -= len(borrowed) * page_bytes
                    self.pages.extend(sorted(borrowed))
                    borrowed.clear()

                return bufs, release
        bufs = [mx.empty(prefill_limit // 4, mx.uint32) for _ in range(fb_bufs)]
        mx.eval(bufs)
        return bufs, (lambda: None)

    def can_fit_prefill(self, miss_sizes):
        if not miss_sizes:
            return False
        total = sum(miss_sizes)
        if self.used + total > self._prefill_capacity():
            return False
        if self.slots is not None and len(self.hot) + len(miss_sizes) > self.slots:
            return False
        return True

    def try_admit(self, key, size, src_words, *, quota=None):
        if self.used + size > self._prefill_capacity() or (
            self.slots is not None and len(self.hot) >= self.slots
        ):
            return False
        if quota is not None and self.layer_used[key[0]] + size > quota:
            return False
        view = self._take(key, size)
        view[:] = src_words
        self._tier_add(key, view, 0)
        self.used += size
        self.layer_used[key[0]] += size
        return True

    def _release(self, key, size):
        pos = self.offsets.pop(key)
        self.block_offsets.pop(key, None)
        arr = self._layer_blocks.get(key[0])
        if arr is not None:
            arr[key[1]] = 0xFFFFFFFF
        del self.owners[pos]
        self.free[size].add(pos)

    def _unpin(self):
        for key, size in self.transient.items():
            self._release(key, size)
        self.transient.clear()

    def prefetch(self, layer, fd, size, sequence, file_offsets=None):
        if self._lookahead_ring is not None and not isinstance(
            self._lookahead_ring, _LookaheadRing
        ):
            self.release_lookahead()
        if self.slab is None:
            self.reserve([size], max(1, self.capacity // size))
        if self.jobs:
            self.join()
        if self.transient:
            self._unpin()
        active = {}
        staged = self.staged
        all_hits = True
        staged_bytes = 0
        mixed = file_offsets is not None
        seen_cnt = self.seen_cnt
        hot_cap = self.capacity - self._bypass_headroom
        bypass_bytes = 0
        for e in sequence:
            key = layer, e
            self._steps += 1
            if self._steps % 120000 == 0:
                self._age_tiers()
            sc = seen_cnt.get(key, 0)
            if sc < 15:
                sc += 1
                seen_cnt[key] = sc
            if key in staged:
                self.hits += 1
                staged.move_to_end(key)
                continue
            n = size[e] if mixed else size
            if key in self.hot:
                self.hits += 1
                if staged:
                    buf = self._tier_remove(key)
                    active[e] = staged[key] = buf
                    self.used -= n
                    self.layer_used[layer] -= n
                    staged_bytes += n
                else:
                    b = self.tier_of.get(key)
                    if b is not None:
                        buf = self.tiers[b].pop(key)
                        nb = min(15, b + 1)
                        self.tiers[nb][key] = buf
                        self.tier_of[key] = nb
                    self.hot.move_to_end(key)
                    active[e] = self.hot[key]
                continue
            all_hits = False
            self.misses += 1
            self._miss_since_age += 1
            if self._miss_since_age >= 4000:
                self._age_tiers()
                sc = seen_cnt.get(key, 1)
            can_cache = hot_cap >= n and self.slots != 0
            # Belady-proof Tier-LFU-Bypass: when full and the minimum occupied
            # decode tier is >= 1 with seen_cnt <= min_tier, stream transiently
            # within the Pigeonhole-reserved headroom so total resident + staged
            # + transient bytes never exceed self.capacity.
            if (
                can_cache
                and self._bypass_headroom > 0
                and self.slots is None
                and self.used + staged_bytes + n > hot_cap
                and bypass_bytes + n <= self._bypass_headroom
            ):
                min_b = self._min_tier()
                if min_b >= 1 and sc <= min_b:
                    can_cache = False
                    bypass_bytes += n
            while can_cache and (
                self.used + staged_bytes + n > hot_cap
                or (
                    self.slots is not None
                    and len(self.hot) + len(staged) >= self.slots
                )
            ):
                if not self.hot:
                    victim, _ = staged.popitem(last=False)
                    staged_bytes -= size[victim[1]] if mixed else size
                    continue
                victim, buf = self._tier_pop_min()
                self.used -= buf.nbytes
                self.layer_used[victim[0]] -= buf.nbytes
                if victim[0] != layer or victim[1] not in active:
                    self._release(victim, buf.nbytes)
            active.setdefault(e, None)
            if can_cache:
                staged[key] = active[e]
                staged_bytes += n

        # Don't submit, join, or evaluate anything on an all-hit layer.
        self._inflight = {(layer, e) for e in active}
        if all_hits:
            return active, self.jobs
        pending = []
        moves = self.moves
        try:
            for e, buf in active.items():
                key = layer, e
                n = size[e] if mixed else size
                if buf is None:
                    pending.append(e)
                if key not in staged and key not in self.hot:
                    if mixed or len(active) * n <= self.working_bytes:
                        if buf is not None:
                            self.transient[key] = n
                    elif buf is not None:
                        # Oversized uniform prefill only. Copy a pinned hit before
                        # reusing its slot, without issuing a second read.
                        active[e] = mx.array(buf)
                        self._release(key, n)
                    else:
                        active[e] = mx.array(np.empty(n // 4, np.uint32))
            for e in pending:
                key = layer, e
                n = size[e] if mixed else size
                if active[e] is None:
                    active[e] = self._take(key, n)
                    if key in staged:
                        staged[key] = active[e]
                    else:
                        self.transient[key] = n
            if mixed and moves != self.moves:
                # A later reservation can reclaim a page of a different rate.
                # Refresh all views before a worker pins a destination address.
                for e in active:
                    pos = self.offsets[layer, e]
                    active[e] = self.host[pos : pos + size[e] // 4]
            for e in pending:
                start = file_offsets[e] if mixed else e * size
                self.jobs.append(self.pool.submit(_read_into, fd, start, active[e]))
                self.reads += 1
                self.transferred += active[e].nbytes
        except BaseException:
            self.abort()
            raise
        return active, self.jobs

    def abort(self):
        self.release_lookahead()
        if self.jobs:
            wait(self.jobs)
            self.jobs.clear()
        for key, buf in self.staged.items():
            if buf is not None:
                self._release(key, buf.nbytes)
        self.staged.clear()
        self._unpin()

    def join(self):
        try:
            for job in self.jobs:
                job.result()
        except BaseException:
            self.abort()
            raise
        self.jobs.clear()
        seen_cnt = self.seen_cnt
        for key, buf in self.staged.items():
            nb = buf.nbytes
            self._tier_add(key, buf, min(15, seen_cnt.get(key, 1)))
            self.used += nb
            self.layer_used[key[0]] += nb
        self.staged.clear()

    def records(self, layer, active):
        result = {}
        for e, buf in active.items():
            if isinstance(buf, mx.array):
                result[e] = buf
            else:
                page, word = divmod(self.offsets[layer, e], self.width)
                result[e] = self.slab[page, word : word + buf.size]
        return result

    def stats(self):
        ring = self._lookahead_ring
        if ring is not None and hasattr(ring, "sync_stats_to_arena"):
            ring.sync_stats_to_arena()
        return {
            "hits": self.hits,
            "misses": self.misses,
            "prefetch_reads": self.reads,
            "bytes_transferred": self.transferred,
            "resident_bytes": self.used,
            "capacity_bytes": self.capacity,
            "slab_bytes": self.slab.nbytes if self.slab is not None else 0,
            "relocated_records": self.moves,
        }


class _LookaheadRing:
    """Zero-extra-RAM non-polluting k=+1 Neyman-Pearson lookahead ring inside `_Arena.slab`.

    Speculatively prefetches cold experts one MoE layer ahead using the wide-residual
    stream. False positives never pollute `arena.hot`; confirmed hits are admitted off
    the critical path at the start of the next layer via Belady-proof Tier-LFU.
    """

    def __init__(self, arena: _Arena, n_pages: int, per_page: int, max_sz: int, reserve_bytes: int):
        self.arena = arena
        self.max_sz = max_sz
        self.n_slots = n_pages * per_page
        self.slots: list[tuple[int, np.ndarray]] = []
        self._orig_capacity = arena.capacity
        if arena.jobs:
            arena.join()
        if arena.transient:
            arena._unpin()
        target_hot = max(0, arena.capacity - arena._bypass_headroom - reserve_bytes)
        while arena.used > target_hot and arena.hot:
            v, b = arena._tier_pop_min()
            arena.used -= b.nbytes
            arena.layer_used[v[0]] -= b.nbytes
            arena._release(v, b.nbytes)
        for s in range(self.n_slots):
            key = (-999, s)
            view = arena._take(key, max_sz)
            pos = arena.offsets.pop(key)
            arena.block_offsets.pop(key, None)
            del arena.owners[pos]
            self.slots.append((pos, view))
        arena.capacity = max(arena.used, arena.capacity - reserve_bytes)

        self.free_slots = list(range(self.n_slots))
        self.entries: dict[tuple[int, int], tuple[int, object, int]] = {}
        self.pinned_slots: set[int] = set()
        self.admit_pending: list[tuple[tuple[int, int], int, int]] = []
        self.la_hits = 0
        self.la_submitted = 0
        self.la_wasted = 0

    def _flush_previous(self, cur_layer: int):
        arena = self.arena
        if arena.jobs:
            arena.join()
        if arena.transient:
            arena._unpin()
        # Off-critical-path Confirmed-Hit Tier-LFU Admission (safe even if `_reclaim()` moves pages!).
        if self.admit_pending:
            hot_cap = arena.capacity - arena._bypass_headroom
            for key, slot_idx, nbytes in self.admit_pending:
                sc = min(15, arena.seen_cnt.get(key, 0) + 1)
                arena.seen_cnt[key] = sc
                if key in arena.hot or hot_cap < nbytes:
                    continue
                min_b = arena._min_tier()
                if arena.used + nbytes > hot_cap and min_b >= 1 and sc <= min_b:
                    continue
                while arena.used + nbytes > hot_cap and arena.hot:
                    v, b = arena._tier_pop_min()
                    arena.used -= b.nbytes
                    arena.layer_used[v[0]] -= b.nbytes
                    arena._release(v, b.nbytes)
                if arena.used + nbytes <= hot_cap:
                    _, src_view = self.slots[slot_idx]
                    dst_view = arena._take(key, nbytes)
                    dst_view[:] = src_view[: nbytes // 4]
                    arena._tier_add(key, dst_view, min(15, sc))
                    arena.used += nbytes
                    arena.layer_used[key[0]] += nbytes
            self.admit_pending.clear()
        for s in self.pinned_slots:
            self.free_slots.append(s)
        self.pinned_slots.clear()
        stale = [k for k in self.entries if k[0] != cur_layer]
        for k in stale:
            slot_idx, fut, _ = self.entries.pop(k)
            if fut is not None and not fut.done():
                fut.result()
            self.la_wasted += 1
            self.free_slots.append(slot_idx)

    def resolve_layer(self, layer: int, bank, ids_np: np.ndarray):
        arena = self.arena
        akey = bank.layer_base + layer
        self._flush_previous(akey)

        seq = ids_np.reshape(-1).tolist()
        sizes = bank.sizes[layer]
        starts = bank.file_offsets[layer]
        rates = bank._rate_np[layer]
        fd = getattr(bank, "ubc_fds", bank.fds).get(layer, bank.fds[layer])

        ring_blks: dict[int, int] = {}
        la_futs = []
        fallback_e: list[int] = []
        seen: set[int] = set()
        hot_e: list[int] = []

        for e in seq:
            if e in seen:
                continue
            seen.add(e)
            key = (akey, e)
            if key in arena.hot:
                arena.hits += 1
                arena._tier_touch(key)
                hot_e.append(e)
            elif key in self.entries:
                arena.misses += 1
                self.la_hits += 1
                slot_idx, fut, nbytes = self.entries.pop(key)
                self.pinned_slots.add(slot_idx)
                pos, _ = self.slots[slot_idx]
                ring_blks[e] = pos >> 2
                self.admit_pending.append((key, slot_idx, nbytes))
                if fut is not None:
                    la_futs.append(fut)
            else:
                fallback_e.append(e)

        # Protect ALL active hot experts of this layer during fallback eviction.
        arena._inflight = {(akey, e) for e in seen}
        if fallback_e:
            _, fb_jobs = arena.prefetch(akey, fd, sizes, fallback_e, starts)
        else:
            fb_jobs = []
        arena._inflight = {(akey, e) for e in seen}

        # Read block_offsets AFTER `arena.prefetch` so any `_reclaim()` moves are reflected!
        blks = np.empty(len(seq), dtype=np.uint32)
        for idx, e in enumerate(seq):
            rb = ring_blks.get(e)
            blks[idx] = rb if rb is not None else arena.block_offsets[(akey, e)]
        rt_ids = rates[np.asarray(seq, dtype=np.int32)]
        return (
            (
                mx.array(blks.reshape(ids_np.shape), mx.uint32),
                mx.array(rt_ids.reshape(ids_np.shape), mx.uint8),
            ),
            la_futs,
            fb_jobs,
        )

    def join_layer(self, la_futs, fb_jobs):
        for fut in la_futs:
            fut.result()
        if fb_jobs:
            self.arena.join()

    def submit_lookahead(
        self,
        next_layer: int,
        bank,
        scores_np: np.ndarray,
        *,
        tau: float = 0.015,
        max_k: int = 14,
        is_dsa_target: bool = False,
    ):
        del is_dsa_target
        arena = self.arena
        akey = bank.layer_base + next_layer
        fd = getattr(bank, "ubc_fds", bank.fds).get(next_layer, bank.fds[next_layer])
        offs = bank.file_offsets[next_layer]
        szs = bank.sizes[next_layer]
        t_len = scores_np.shape[0]
        # Tight high-precision gate (`tau=0`, top-10) on multi-token verify (`T>=2`) to avoid NVMe queue saturation.
        tau_use = tau if t_len == 1 else 0.0
        cap = max_k if t_len == 1 else min(10, bank.top_k)
        k10 = min(bank.top_k - 1, cap - 1)
        for tk in range(t_len):
            sp = scores_np[tk]
            top_c = np.argpartition(-sp, cap - 1)[:cap]
            top_c = top_c[np.argsort(-sp[top_c])]
            s10 = float(sp[top_c[k10]])
            for e in top_c.tolist():
                if float(sp[e]) < s10 - tau_use:
                    break
                key = (akey, e)
                if key in arena.hot or key in self.entries:
                    continue
                if not self.free_slots:
                    return
                slot_idx = self.free_slots.pop()
                _, view = self.slots[slot_idx]
                nbytes = szs[e]
                fut = arena.pool.submit(_read_into, fd, offs[e], view[: nbytes // 4])
                self.entries[key] = (slot_idx, fut, nbytes)
                self.la_submitted += 1
                arena.reads += 1
                arena.transferred += nbytes

    def close(self):
        for _, fut, _ in self.entries.values():
            if fut is not None and not fut.done():
                fut.result()
        self.entries.clear()
        self.admit_pending.clear()
        self.pinned_slots.clear()
        self.free_slots.clear()
        for pos, _ in self.slots:
            self.arena.free[self.max_sz].add(pos)
        self.slots.clear()
        self.arena.capacity = self._orig_capacity


class _PrefillRing:
    """Continuous FIFO cross-layer staging ring so NVMe I/O never drains idle between MoE layers.

    Priority strictly follows layer order: `streams[0]` claims free buffers until all of its
    batches are in flight; every buffer released after GPU `mx.eval` immediately feeds the
    next queued MoE layer (`streams[1]`) while the current layer finishes on GPU.
    """

    def __init__(self, buffers: list[mx.array]):
        self.free: deque[mx.array] = deque(buffers)
        self.streams: deque = deque()

    def register(self, stream) -> None:
        self.streams.append(stream)
        self.pump()

    def unregister(self, stream) -> None:
        try:
            self.streams.remove(stream)
        except ValueError:
            pass

    def pump(self) -> None:
        while self.free and self.streams:
            st = self.streams[0]
            if not st.to_submit:
                self.streams.popleft()
                continue
            if (not st.bound) and len(st.in_flight) >= st.max_unbound:
                break
            buf = self.free.popleft()
            batch, n = st.to_submit.popleft()
            jobs = st.submit(batch, buf)
            st.in_flight.append((batch, n, buf, jobs))

    def release(self, buf: mx.array) -> None:
        self.free.append(buf)
        self.pump()


class _RingStream:
    """One MoE layer's pending/in-flight batches attached to a `_PrefillRing`."""

    __slots__ = ("ring", "to_submit", "in_flight", "submit", "bound", "max_unbound")

    def __init__(self, ring: _PrefillRing, batches: list, submit_fn, *, max_unbound: int = 3):
        self.ring = ring
        self.to_submit: deque = deque(batches)
        self.in_flight: deque = deque()
        self.submit = submit_fn
        self.bound: bool = False
        self.max_unbound: int = max_unbound

    def cleanup(self) -> None:
        self.ring.unregister(self)
        self.to_submit.clear()
        while self.in_flight:
            _, _, buf, jobs = self.in_flight.popleft()
            if jobs:
                wait(jobs)
            self.ring.free.append(buf)
        self.ring.pump()


def _blocks(words):
    """Arena addresses are word offsets. Narrow only after dividing by four."""
    if words % 4 or not 0 <= words < 1 << 34:
        raise ValueError("unaligned or out-of-range expert address")
    return words // 4


def _default_mmap_target_layers(cache, *, draft: bool, mixed: bool) -> int:
    """Resolve how many top-utility MoE target layers to clean-mmap (`LAMQ_M5_MMAP_TARGET_LAYERS`)."""
    if (
        sys.platform != "darwin"
        or cache is None
        or draft
        or not mixed
        or cache.slots is not None
    ):
        return 0
    raw = os.environ.get("LAMQ_M5_MMAP_TARGET_LAYERS")
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in ("0", "false", "no", "off"):
            return 0
        return max(0, int(val))
    from ..common.metal_ops import apple_silicon_memory_bytes

    ram = apple_silicon_memory_bytes()
    # On <= 28 GiB Macs with a byte-bounded arena, clean-mmap the top 7 highest-utility
    # early MoE layers (L05..L16 + L23, ~4.98 GB clean XNU ACTIVE UBC, 0 MB MLX, 0 MB
    # phys_footprint). Promoting each mmap'd layer to XNU ACTIVE queue (~1 ms page touch)
    # protects all 7 layers + mtp_rtr2 + hot_embed (~6.0 GB) from F_NOCACHE=1 streaming
    # of L18..L66 during prefill, eliminating decode step-0 residency stalls while pinning
    # the highest-entropy early layers at 100% hit rate.
    if ram <= (28 << 30) and int(getattr(cache, "capacity", 0) or 0) >= 3_000_000_000:
        return 7
    return 0


class _Bank:
    def __init__(
        self,
        stack,
        root,
        info,
        c,
        cache,
        nocache,
        *,
        draft=False,
        sizes=None,
        defer_reserve=False,
    ):
        self.rates, self.sizes, self.slabs, self.fds, self.ubc_fds = {}, {}, {}, {}, {}
        self.mmap_slabs, self.mmap_meta = {}, {}
        self._evict_mmaps = {}
        self.file_offsets = {}
        self._rate_np = {}
        self.experts = c.experts
        self.top_k = c.top_k
        self.mixed = sizes is not None
        self.cache = cache
        self.layer_base = -100 if draft else 0
        use_ubc_l2 = (
            cache is not None
            and nocache
            and not draft
            and sys.platform == "darwin"
            and os.environ.get("LAMQ_M5_UBC_L2", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        use_mmap_mtp = (
            draft
            and cache is None
            and sys.platform == "darwin"
            and os.environ.get("LAMQ_M5_MMAP_MTP", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        # First parse & validate all layer specs so top-K clean-mmap selection can rank by utility/byte.
        parsed_layers = []
        for key, layer in info.items():
            i = int(key)
            if self.mixed:
                ids = self.rates[i] = layer["expert_rate_ids"]
                self._rate_np[i] = np.asarray(ids, dtype=np.uint8)
                offsets = self.file_offsets[i] = layer["expert_offsets"]
                self.sizes[i] = tuple(sizes[r] for r in ids)
                length = sum(self.sizes[i])
            else:
                rate = self.rates[i] = layer["rate"]
                size = self.sizes[i] = metal.expert_bytes(
                    c.latent, c.expert_hidden, rate
                )
                if size % 4 or layer.get("record_bytes", size) != size:
                    raise ValueError("invalid expert record size")
                offsets = None
                ids = None
                length = c.experts * size
            path = root / ("experts.bin" if draft else f"experts_layer_{i:02d}.bin")
            if path.stat().st_size != length:
                raise ValueError(f"invalid expert bank {path.name}")
            parsed_layers.append((i, length, path, offsets, ids))

        mmap_target_set: set[int] = set()
        mmap_k = _default_mmap_target_layers(cache, draft=draft, mixed=self.mixed)
        used_mm = 0
        if mmap_k > 0 and len(parsed_layers) > 1:
            max_mmap_bytes = int(
                os.environ.get("LAMQ_M5_MMAP_TARGET_MAX_BYTES", str(5_200_000_000))
            )
            max_k = min(mmap_k, len(parsed_layers) - 1)
            eligible = [item for item in parsed_layers if item[1] >= 16384]
            # Rank by knapsack utility per byte (tie-break by earliest layer) so the
            # highest-entropy early layers are pinned at 100% hit rate in XNU ACTIVE UBC.
            eligible.sort(
                key=lambda item: (
                    -_KNAPSACK_LAYER_WEIGHTS.get(item[0], 1.0) / max(1, item[1]),
                    item[0],
                )
            )
            for i, length, _, _, _ in eligible:
                if len(mmap_target_set) >= max_k:
                    break
                if used_mm + length <= max_mmap_bytes:
                    mmap_target_set.add(i)
                    used_mm += length
        for i, length, path, offsets, ids in parsed_layers:
            if cache is not None:
                if i in mmap_target_set:
                    fd_mm = _open(stack, path, nocache=False, rdahead=True)
                    try:
                        mm = mmap.mmap(fd_mm, length, access=mmap.ACCESS_READ)
                        arr_u32 = np.frombuffer(mm, dtype=np.uint32)
                        blocks_u32 = mx.array([off // 16 for off in offsets], mx.uint32)
                        rates_u8 = mx.array(ids, mx.uint8)
                        mx.eval(blocks_u32, rates_u8)
                        self.mmap_slabs[i] = (mm, arr_u32)
                        self.mmap_meta[i] = (blocks_u32, rates_u8)
                        self.ubc_fds[i] = fd_mm
                        continue
                    except OSError:
                        pass
                fd = _open(stack, path, nocache, rdahead=False)
                self.fds[i] = fd
                self.ubc_fds[i] = (
                    _open(stack, path, nocache=False, rdahead=False)
                    if use_ubc_l2
                    else fd
                )
                if (
                    sys.platform == "darwin"
                    and mmap_target_set
                    and not draft
                    and length >= 16384
                ):
                    try:
                        self._evict_mmaps[i] = mmap.mmap(
                            fd, length, access=mmap.ACCESS_READ
                        )
                    except OSError:
                        pass
                cache.register_layer(self.layer_base + i, c.experts)
                continue
            fd = _open(
                stack,
                path,
                nocache=False if (use_mmap_mtp and length >= 16384) else nocache,
                rdahead=True,
            )
            if use_mmap_mtp and length >= 16384:
                try:
                    mm = mmap.mmap(fd, length, access=mmap.ACCESS_READ)
                    arr_u32 = np.frombuffer(mm, dtype=np.uint32)
                    self.mmap_slabs[i] = (mm, arr_u32)
                    self.ubc_fds[i] = fd
                    if self.mixed:
                        blocks_u32 = mx.array([off // 16 for off in offsets], mx.uint32)
                        rates_u8 = mx.array(ids, mx.uint8)
                        mx.eval(blocks_u32, rates_u8)
                        self.mmap_meta[i] = (blocks_u32, rates_u8)
                    else:
                        self.mmap_meta[i] = None
                    if (
                        length >= 1_000_000
                        and os.environ.get("LAMQ_M5_WARM_MMAP_MTP", "1")
                        .strip()
                        .lower()
                        not in ("0", "false", "no", "off")
                    ):
                        _warm_mmap_active(fd, mm)
                    continue
                except OSError:
                    pass
            slab = mx.empty(length // 4, mx.uint32)
            mx.eval(slab)
            _read_into(fd, 0, slab)
            if self.mixed:
                blocks = mx.array([off // 16 for off in offsets], mx.uint32)
                self.slabs[i] = (slab, blocks, mx.array(ids, mx.uint8))
                mx.eval(self.slabs[i])
            else:
                self.slabs[i] = slab.reshape(c.experts, -1)
        if self.mmap_slabs or self._evict_mmaps:
            if cache is not None and self.mmap_slabs:
                cache._mmap_target_bytes = sum(len(mm) for mm, _ in self.mmap_slabs.values())
            if (
                self.mmap_slabs
                and self._evict_mmaps
                and os.environ.get("LAMQ_M5_EVICT_STREAMED_UBC", "1")
                .strip()
                .lower()
                not in ("0", "false", "no", "off")
            ):
                for mm_ev in self._evict_mmaps.values():
                    if len(mm_ev) >= 1_000_000:
                        _evict_ubc_file(mm_ev)
            stack.callback(self.close_mmaps)
        if cache is not None and not defer_reserve:
            self.reserve_cache()

    def close_mmaps(self):
        """Release clean-mmap views and unmap read-only expert banks."""
        mmaps = [mm for mm, _ in self.mmap_slabs.values()]
        mmaps.extend(self._evict_mmaps.values())
        self.mmap_slabs.clear()
        self.mmap_meta.clear()
        self._evict_mmaps.clear()
        if self.cache is not None and self.layer_base == 0:
            self.cache._mmap_target_bytes = 0
        for mm in mmaps:
            try:
                mm.close()
            except BufferError:
                gc.collect()
                try:
                    mm.close()
                except BufferError:
                    pass

    def evict_streamed_ubc(self, layer: int) -> None:
        """Drop APFS-leaked F_NOCACHE=1 UBC pages for streamed arena `layer`."""
        if (
            not self._evict_mmaps
            or os.environ.get("LAMQ_M5_EVICT_STREAMED_UBC", "1")
            .strip()
            .lower()
            in ("0", "false", "no", "off")
        ):
            return
        _evict_ubc_file(self._evict_mmaps.get(layer))

    def advise_mmap_warm(self) -> None:
        """Read cold slabs sequentially and promote their pages before decode."""
        for layer, (mm, _) in self.mmap_slabs.items():
            _warm_mmap_active(self.ubc_fds[layer], mm)

    def _ensure_mlx_slab(self, i):
        """Materialise an MLX slab lazily from clean-mmap only for non-native fallback paths."""
        if i in self.slabs:
            return self.slabs[i]
        entry = self.mmap_slabs.get(i)
        if entry is None:
            return None
        _, arr_u32 = entry
        slab = mx.array(arr_u32, mx.uint32)
        if self.mixed:
            blocks_u32, rates_u8 = self.mmap_meta[i]
            self.slabs[i] = (slab, blocks_u32, rates_u8)
            mx.eval(self.slabs[i])
        else:
            self.slabs[i] = slab.reshape(self.experts, -1)
            mx.eval(self.slabs[i])
        return self.slabs[i]

    def get_mlx_slab(self, i):
        """Return an MLX slab if resident or clean-mmap backed, else None for streaming."""
        if i in self.slabs:
            return self.slabs[i]
        if i in self.mmap_slabs:
            return self._ensure_mlx_slab(i)
        return None

    def gather_mmap_mixed(self, i, ids_np):
        """Gather only routed experts for a small decode batch from a clean-mmap target layer."""
        _, arr_u32 = self.mmap_slabs[i]
        flat = np.asarray(ids_np, dtype=np.int64).reshape(-1)
        unique, inv = np.unique(flat, return_inverse=True)
        offsets = self.file_offsets[i]
        sizes = self.sizes[i]
        rates = self._rate_np[i]
        total_words = sum(sizes[int(e)] // 4 for e in unique.tolist())
        buf = np.empty(total_words, dtype=np.uint32)
        u_blocks = np.empty(len(unique), dtype=np.uint32)
        pos = 0
        for idx, e in enumerate(unique.tolist()):
            w_off = offsets[e] // 4
            w_len = sizes[e] // 4
            buf[pos : pos + w_len] = arr_u32[w_off : w_off + w_len]
            u_blocks[idx] = pos >> 2
            pos += w_len
        slab_tmp = mx.array(buf, mx.uint32)
        blocks_mx = mx.array(u_blocks[inv].reshape(ids_np.shape), mx.uint32)
        rates_mx = mx.array(rates[flat].reshape(ids_np.shape), mx.uint8)
        return slab_tmp, blocks_mx, rates_mx

    def reserve_cache(self, extra_banks=()):
        cache = self.cache
        if cache is None or cache.slab is not None:
            return
        banks = (self, *extra_banks)
        size_counts = Counter()
        priority_counts = Counter()
        max_per_layer = Counter()
        scratch = 0
        for b in banks:
            mmap_set = getattr(b, "mmap_slabs", ())
            if b.mixed:
                for lyr, layer_sizes in b.sizes.items():
                    if lyr in mmap_set:
                        continue
                    lc = Counter(layer_sizes)
                    size_counts.update(lc)
                    for s, cnt in lc.items():
                        max_per_layer[s] = max(max_per_layer[s], min(cnt, 8 * b.top_k))
                    scratch = max(scratch, sum(layer_sizes))
            else:
                for lyr, s in b.sizes.items():
                    if lyr in mmap_set:
                        continue
                    size_counts[s] += b.experts
                    if b.layer_base < 0:
                        priority_counts[s] += b.experts
                    max_per_layer[s] = max(
                        max_per_layer[s], min(b.experts, 8 * b.top_k)
                    )
        if self.mixed or len(size_counts) > 1:
            # Even a zero-byte LRU needs the active records of one prefill.
            # Oversize records bypass admission, leaving earlier hits intact.
            if not scratch:
                scratch = max(size_counts) * min(self.experts, 8 * self.top_k)
            if cache.capacity < max(size_counts):
                scratch += cache.capacity
            cache.reserve(
                size_counts.keys(),
                1,
                8 * self.top_k,
                min_bytes=scratch,
                size_counts=size_counts,
                max_per_layer=max_per_layer,
                priority_counts=priority_counts,
            )
        else:
            cache.reserve(self.sizes.values(), self.experts, 8 * self.top_k)

    def prefill(self, layer, experts, counts):
        """Serve hits in place and stream misses in file order without eviction."""
        cache = self.cache
        cache.release_lookahead()
        if cache.jobs:
            cache.join()
        cache._unpin()
        akey = self.layer_base + layer
        sizes = self.sizes[layer]
        starts = self.file_offsets.get(layer)
        rates = self.rates[layer]

        def describe(subset, slab, words):
            if not self.mixed:
                return subset, slab, np.asarray(words)
            blocks = mx.array([_blocks(pos) for pos in words], mx.uint32)
            rate_ids = mx.array([rates[experts[j]] for j in subset], mx.uint8)
            return subset, (slab, blocks, rate_ids), np.arange(len(subset))

        is_mmap = layer in self.mmap_slabs
        hits, misses = [], []
        if is_mmap:
            misses = list(range(len(experts)))
        else:
            for j, e in enumerate(experts.tolist()):
                if (akey, e) in cache.hot:
                    hits.append(j)
                else:
                    misses.append(j)
        # For sparse reads that fit, the four reader threads can fill the
        # final slots directly. No staging copy or eviction is needed.
        miss_sizes = [sizes[experts[j]] if self.mixed else sizes for j in misses]
        if (
            not is_mmap
            and misses
            and len(misses) < 0.6 * self.experts
            and cache.can_fit_prefill(miss_sizes)
        ):
            cache.prefetch(akey, self.fds[layer], sizes, experts.tolist(), starts)
            cache.join()
            cache.hits += int(counts.sum()) - len(experts)
            hits = list(range(len(experts)))
            misses = []
        else:
            cache.hits += int(counts.sum()) - len(misses)
            cache.misses += len(misses)
        if hits:
            words = [cache.offsets[akey, int(experts[j])] for j in hits]
            yield describe(np.asarray(hits), cache.slab, words)
        if not misses:
            return

        # Double-buffer sequential runs. Never read a cached record to fill
        # a gap. The next read overlaps execution of the previous projection.
        from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

        limit = 32 << 20 if apple_silicon_memory_bytes() <= HIGH_RAM_BYTES else 64 << 20
        batches = []
        batch, used = [], 0
        for j in misses:
            e = int(experts[j])
            n = sizes[e] if self.mixed else sizes
            pos = starts[e] if self.mixed else e * n
            if used and used + n > limit:
                batches.append((batch, used))
                batch, used = [], 0
            batch.append((j, pos, used, n))
            used += n
        batches.append((batch, used))
        width = max(n for _, n in batches) // 4
        buffers = [mx.empty(width, mx.uint32) for _ in batches[:2]]
        mx.eval(buffers)

        # Non-uniform Empirical-Bayes Dirichlet Fractional-Knapsack admission across
        # all MoE layers: Rank-1 (top layer_quota) -> L1 Metal Arena via fd_dir (0% UBC);
        # disjoint Rank-2 (next ubc_quota) -> Exclusive XNU UBC L2 via fd_ubc (0 MB phys_footprint);
        # Rank-3 tail -> fd_dir (never evicts Rank-2 from UBC).
        if is_mmap:
            layer_quota = None
            ubc_quota = 0
            fd_dir = fd_ubc = self.ubc_fds[layer]
            admit_set: set[int] | None = set()
            ubc_set: set[int] = set()
        else:
            layer_quota = cache.layer_quota(akey)
            ubc_quota = cache.ubc_layer_quota(akey)
            fd_dir = self.fds[layer]
            fd_ubc = self.ubc_fds.get(layer, fd_dir)
            cache.layer_routes[akey] += float(counts.sum())
            admit_set = None
            ubc_set = set()
            if (layer_quota is not None and cache.layer_used[akey] < layer_quota) or (
                ubc_quota > 0 and fd_ubc != fd_dir
            ):
                order_idx = sorted(
                    range(len(experts)),
                    key=lambda j: -(
                        (float(counts[j]) + 0.5)
                        * (1.0 + _KNAPSACK_LATENCY_BYTES / (sizes[int(experts[j])] if self.mixed else sizes))
                    ),
                )
                want_admit = layer_quota is not None and cache.layer_used[akey] < layer_quota
                admit_set = set() if want_admit else None
                q_used = cache.layer_used[akey]
                u_used = 0
                for j in order_idx:
                    e = int(experts[j])
                    cache.freq[(akey, e)] = cache.freq.get((akey, e), 0.0) + float(counts[j])
                    if (akey, e) in cache.hot:
                        continue
                    sz = sizes[e] if self.mixed else sizes
                    if want_admit and q_used + sz <= layer_quota:
                        admit_set.add(e)
                        q_used += sz
                    elif fd_ubc != fd_dir and u_used + sz <= ubc_quota:
                        ubc_set.add(e)
                        u_used += sz
            else:
                for j in range(len(experts)):
                    e = int(experts[j])
                    cache.freq[(akey, e)] = cache.freq.get((akey, e), 0.0) + float(counts[j])

        use_mmap_copy = is_mmap and _want_mmap_prefill_copy(self.mmap_slabs[layer][0])
        use_mmap_advise = (
            os.environ.get("LAMQ_M5_MMAP_PREFILL_ADVISE", "0").strip().lower()
            not in ("0", "false", "no", "off")
        )
        mm_entry = self.mmap_slabs[layer] if use_mmap_copy else None

        def submit(batch, buf):
            host = np.asarray(buf)
            start = 0
            jobs = []
            for k, (j_idx, pos, dst, n) in enumerate(batch):
                cur_fd = fd_ubc if int(experts[j_idx]) in ubc_set else fd_dir
                nxt_same = False
                if k + 1 < len(batch):
                    nj, npos, _, _ = batch[k + 1]
                    nxt_fd = fd_ubc if int(experts[nj]) in ubc_set else fd_dir
                    nxt_same = (npos == pos + n) and (nxt_fd == cur_fd)
                if not nxt_same:
                    _, origin, first, _ = batch[start]
                    view = host[first // 4 : (dst + n) // 4]
                    if mm_entry is not None:
                        jobs.extend(
                            _submit_mmap_run(
                                cache.pool,
                                mm_entry[0],
                                mm_entry[1],
                                origin,
                                view,
                                advise=use_mmap_advise,
                            )
                        )
                    else:
                        jobs.append(cache.pool.submit(_read_into, cur_fd, origin, view))
                    start = k + 1
            return jobs

        pending = [submit(batches[0][0], buffers[0])]
        try:
            for k, (batch, n) in enumerate(batches):
                if k + 1 < len(batches):
                    pending.append(submit(batches[k + 1][0], buffers[(k + 1) % 2]))
                for job in pending[0]:
                    job.result()
                pending.pop(0)
                buf = buffers[k % 2]
                cache.transferred += n
                cache.reads += len(batch)
                # Fill only unused capacity up to this layer's frequency-ranked quota.
                host = np.asarray(buf)
                for j, _, dst, size in batch:
                    e = int(experts[j])
                    if admit_set is not None and e not in admit_set:
                        continue
                    cache.try_admit(
                        (akey, e),
                        size,
                        host[dst // 4 : (dst + size) // 4],
                        quota=layer_quota,
                    )
                subset = np.asarray([row[0] for row in batch])
                yield describe(subset, buf, [row[2] // 4 for row in batch])
            if is_mmap:
                _promote_mmap_active(self.mmap_slabs[layer][0])
            elif ubc_quota == 0:
                self.evict_streamed_ubc(layer)
        finally:
            wait([job for batch in pending for job in batch])

    def start_prefill(
        self,
        layer,
        ids,
        buffers,
        limit,
        *,
        is_final_window: bool = True,
        on_io_drained=None,
    ):
        """Start streaming prefill NVMe reads asynchronously so I/O overlaps the layer's mixer."""
        cache = self.cache
        cache.release_lookahead()
        if cache.jobs:
            cache.join()
        cache._unpin()
        akey = self.layer_base + layer
        flat = np.asarray(ids).reshape(-1)
        experts, counts = np.unique(flat, return_counts=True)
        sizes = self.sizes[layer]
        starts = self.file_offsets.get(layer)
        rates = self.rates[layer]

        is_mmap = layer in self.mmap_slabs
        hits, misses = [], []
        if is_mmap:
            misses = list(range(len(experts)))
        else:
            for j, e in enumerate(experts.tolist()):
                if (akey, e) in cache.hot:
                    hits.append(j)
                else:
                    misses.append(j)

        miss_sizes = [sizes[experts[j]] if self.mixed else sizes for j in misses]
        sparse_fit = (
            not is_mmap
            and bool(misses)
            and len(misses) < 0.6 * self.experts
            and cache.can_fit_prefill(miss_sizes)
        )
        if sparse_fit:
            _, sparse_jobs = cache.prefetch(
                akey, self.fds[layer], sizes, experts.tolist(), starts
            )

            def load_sparse(_experts, _counts):
                def describe(subset, slab, words):
                    if not self.mixed:
                        return subset, slab, np.asarray(words)
                    blocks = mx.array([_blocks(pos) for pos in words], mx.uint32)
                    rate_ids = mx.array([rates[experts[j]] for j in subset], mx.uint8)
                    return subset, (slab, blocks, rate_ids), np.arange(len(subset))

                cache.join()
                cache.hits += int(counts.sum()) - len(experts)
                all_idx = list(range(len(experts)))
                words = [cache.offsets[akey, int(experts[j])] for j in all_idx]
                yield describe(np.asarray(all_idx), cache.slab, words)

            return load_sparse, (lambda: cache.abort() if sparse_jobs else None)

        batches = []
        if misses:
            batch, used = [], 0
            for j in misses:
                e = int(experts[j])
                n = sizes[e] if self.mixed else sizes
                pos = starts[e] if self.mixed else e * n
                if used and used + n > limit:
                    batches.append((batch, used))
                    batch, used = [], 0
                batch.append((j, pos, used, n))
                used += n
            batches.append((batch, used))

        admit_set: set[int] = set()
        replace_map: dict[int, int] = {}
        ubc_set: set[int] = set()
        if is_mmap:
            layer_quota = None
            ubc_quota = 0
            fd_dir = fd_ubc = self.ubc_fds[layer]
        else:
            layer_quota = cache.layer_quota(akey)
            ubc_default = "final" if sys.platform == "darwin" else "0"
            ubc_env = os.environ.get("LAMQ_M5_PREFILL_UBC", ubc_default).strip().lower()
            use_ubc = (ubc_env == "1") or (ubc_env == "final" and is_final_window)
            ubc_quota = cache.ubc_layer_quota(akey) if use_ubc else 0
            fd_dir = self.fds[layer]
            fd_ubc = self.ubc_fds.get(layer, fd_dir) if use_ubc else fd_dir
            cache.layer_routes[akey] += float(counts.sum())

            for j in range(len(experts)):
                e = int(experts[j])
                cache.freq[(akey, e)] = cache.freq.get((akey, e), 0.0) + float(counts[j])
            if is_final_window:
                ids_2d = flat.reshape(-1, self.top_k)
                n_tok = int(ids_2d.shape[0])
                if n_tok >= 512:
                    t_near = np.bincount(ids_2d[-min(n_tok, 512) :].reshape(-1), minlength=self.experts)
                    t_mid = np.bincount(ids_2d[-min(n_tok, 2048) :].reshape(-1), minlength=self.experts)
                    for e_id in np.flatnonzero(t_mid):
                        ei = int(e_id)
                        cache.freq[(akey, ei)] = cache.freq.get((akey, ei), 0.0) + 2.0 * float(t_mid[ei]) + 8.0 * float(t_near[ei])

            def _dens(e_id: int) -> float:
                sz = sizes[e_id] if self.mixed else sizes
                return (cache.freq.get((akey, e_id), 0.0) + 0.5) * (1.0 + _KNAPSACK_LATENCY_BYTES / sz)

            miss_e_sorted = sorted(
                (int(experts[j]) for j in misses),
                key=lambda e_id: -_dens(e_id),
            )
            want_admit = layer_quota is not None and cache.layer_used[akey] < layer_quota
            q_used = cache.layer_used[akey]
            remaining_misses: list[int] = []
            for e in miss_e_sorted:
                sz = sizes[e] if self.mixed else sizes
                if want_admit and q_used + sz <= layer_quota:
                    admit_set.add(e)
                    q_used += sz
                else:
                    remaining_misses.append(e)

            # Late-window same-size replacement: evict stale Window-1 tier-0 L1 experts when incoming experts are hotter!
            if layer_quota is not None and remaining_misses and cache.layer_used[akey] > 0:
                res_by_sz: dict[int, list[tuple[float, int]]] = {}
                for k_hot, buf_hot in cache.hot.items():
                    if k_hot[0] == akey and cache.tier_of.get(k_hot, 0) == 0:
                        res_by_sz.setdefault(buf_hot.nbytes, []).append((_dens(k_hot[1]), k_hot[1]))
                for lst in res_by_sz.values():
                    lst.sort()  # coldest first
                still_rem: list[int] = []
                for e in remaining_misses:
                    sz = sizes[e] if self.mixed else sizes
                    cand = res_by_sz.get(sz)
                    if cand and _dens(e) > cand[0][0] * 1.02:
                        _, vic = cand.pop(0)
                        replace_map[e] = vic
                    else:
                        still_rem.append(e)
                remaining_misses = still_rem

            if ubc_quota > 0 and fd_ubc != fd_dir:
                u_used = 0
                for e in remaining_misses:
                    sz = sizes[e] if self.mixed else sizes
                    if u_used + sz <= ubc_quota:
                        ubc_set.add(e)
                        u_used += sz

        use_mmap_copy = is_mmap and _want_mmap_prefill_copy(self.mmap_slabs[layer][0])
        use_mmap_advise = (
            os.environ.get("LAMQ_M5_MMAP_PREFILL_ADVISE", "0").strip().lower()
            not in ("0", "false", "no", "off")
        )
        mm_entry = self.mmap_slabs[layer] if use_mmap_copy else None

        def submit(batch, buf):
            host = np.asarray(buf)
            start = 0
            jobs = []
            for k, (j_idx, pos, dst, n) in enumerate(batch):
                cur_fd = fd_ubc if int(experts[j_idx]) in ubc_set else fd_dir
                nxt_same = False
                if k + 1 < len(batch):
                    nj, npos, _, _ = batch[k + 1]
                    nxt_fd = fd_ubc if int(experts[nj]) in ubc_set else fd_dir
                    nxt_same = (npos == pos + n) and (nxt_fd == cur_fd)
                if not nxt_same:
                    _, origin, first, _ = batch[start]
                    view = host[first // 4 : (dst + n) // 4]
                    if mm_entry is not None:
                        jobs.extend(
                            _submit_mmap_run(
                                cache.pool,
                                mm_entry[0],
                                mm_entry[1],
                                origin,
                                view,
                                advise=use_mmap_advise,
                            )
                        )
                    else:
                        jobs.append(cache.pool.submit(_read_into, cur_fd, origin, view))
                    start = k + 1
            return jobs

        nb = len(buffers)
        pending = []
        for bi in range(min(nb, len(batches))):
            pending.append(submit(batches[bi][0], buffers[bi]))

        def cleanup():
            if pending:
                wait([job for group in pending for job in group])
                pending.clear()

        def load_stream(_experts, _counts):
            def describe(subset, slab, words):
                if not self.mixed:
                    return subset, slab, np.asarray(words)
                blocks = mx.array([_blocks(pos) for pos in words], mx.uint32)
                rate_ids = mx.array([rates[experts[j]] for j in subset], mx.uint8)
                return subset, (slab, blocks, rate_ids), np.arange(len(subset))

            cache.hits += int(counts.sum()) - len(misses)
            cache.misses += len(misses)
            if hits:
                words = [cache.offsets[akey, int(experts[j])] for j in hits]
                yield describe(np.asarray(hits), cache.slab, words)
            if not batches:
                if on_io_drained is not None:
                    on_io_drained(None)
                return
            try:
                last_k = len(batches) - 1
                for k, (batch, n) in enumerate(batches):
                    for job in pending[0]:
                        job.result()
                    pending.pop(0)
                    buf = buffers[k % nb]
                    cache.transferred += n
                    cache.reads += len(batch)
                    if admit_set or replace_map:
                        host = np.asarray(buf)
                        for j, _, dst, size in batch:
                            e = int(experts[j])
                            if e in admit_set:
                                cache.try_admit(
                                    (akey, e),
                                    size,
                                    host[dst // 4 : (dst + size) // 4],
                                    quota=layer_quota,
                                )
                            elif e in replace_map:
                                cache.replace_same_size(
                                    (akey, replace_map[e]),
                                    (akey, e),
                                    host[dst // 4 : (dst + size) // 4],
                                )
                    if k == last_k and on_io_drained is not None:
                        on_io_drained(buf)
                    subset = np.asarray([row[0] for row in batch])
                    yield describe(subset, buf, [row[2] // 4 for row in batch])
                    if k + nb < len(batches):
                        pending.append(submit(batches[k + nb][0], buf))
                if is_mmap and is_final_window:
                    _promote_mmap_active(self.mmap_slabs[layer][0])
                elif not is_mmap and ubc_quota == 0:
                    self.evict_streamed_ubc(layer)
            finally:
                cleanup()

        return load_stream, cleanup

    def start_prefill_eager(self, layer, buffers, limit, *, is_final_window: bool = True, ring: _PrefillRing | None = None):
        """Pre-kick sequential reads for all non-hot experts of `layer` before routing.

        Overlaps External NVMe streaming across the prior layer's GPU MoE tail, `combine`,
        `shared_experts`, `up_proj`, and the current layer's `mixer` + `hits`, then binds
        exact routed `(experts, counts)` cleanly.
        """
        cache = self.cache
        akey = self.layer_base + layer
        sizes = self.sizes[layer]
        starts = self.file_offsets.get(layer)
        rates = self.rates[layer]
        is_mmap = layer in self.mmap_slabs
        if is_mmap:
            fd_dir = fd_ubc = self.ubc_fds[layer]
            ubc_quota = 0
            misses = list(range(self.experts))
            ubc_set: set[int] = set()
        else:
            fd_dir = self.fds[layer]
            ubc_default = "final" if sys.platform == "darwin" else "0"
            ubc_env = os.environ.get("LAMQ_M5_PREFILL_UBC", ubc_default).strip().lower()
            use_ubc = (ubc_env == "1") or (ubc_env == "final" and is_final_window)
            ubc_quota = cache.ubc_layer_quota(akey) if use_ubc else 0
            fd_ubc = self.ubc_fds.get(layer, fd_dir) if use_ubc else fd_dir

            misses = [e for e in range(self.experts) if (akey, e) not in cache.hot]
            # On final window, seed top-density non-hot experts into exclusive Rank-2 UBC L2 at 0 extra I/O!
            ubc_set = set()
            if ubc_quota > 0 and fd_ubc != fd_dir and misses:
                ranked_m = sorted(
                    misses,
                    key=lambda e_id: -(
                        (cache.freq.get((akey, e_id), 0.0) + 0.5)
                        * (1.0 + _KNAPSACK_LATENCY_BYTES / (sizes[e_id] if self.mixed else sizes))
                    ),
                )
                u_used = 0
                for e in ranked_m:
                    sz = sizes[e] if self.mixed else sizes
                    if u_used + sz <= ubc_quota:
                        ubc_set.add(e)
                        u_used += sz
                    else:
                        break

        batches = []
        if misses:
            batch, used = [], 0
            for e in misses:
                n = sizes[e] if self.mixed else sizes
                pos = starts[e] if self.mixed else e * n
                if used and used + n > limit:
                    batches.append((batch, used))
                    batch, used = [], 0
                batch.append((e, pos, used, n))
                used += n
            batches.append((batch, used))

        use_mmap_copy = is_mmap and _want_mmap_prefill_copy(self.mmap_slabs[layer][0])
        use_mmap_advise = (
            os.environ.get("LAMQ_M5_MMAP_PREFILL_ADVISE", "0").strip().lower()
            not in ("0", "false", "no", "off")
        )
        mm_entry = self.mmap_slabs[layer] if use_mmap_copy else None

        def submit(batch, buf):
            host = np.asarray(buf)
            start = 0
            jobs = []
            for k, (e_id, pos, dst, n) in enumerate(batch):
                cur_fd = fd_ubc if e_id in ubc_set else fd_dir
                nxt_same = False
                if k + 1 < len(batch):
                    ne, npos, _, _ = batch[k + 1]
                    nxt_fd = fd_ubc if ne in ubc_set else fd_dir
                    nxt_same = (npos == pos + n) and (nxt_fd == cur_fd)
                if not nxt_same:
                    _, origin, first, _ = batch[start]
                    view = host[first // 4 : (dst + n) // 4]
                    if mm_entry is not None:
                        jobs.extend(
                            _submit_mmap_run(
                                cache.pool,
                                mm_entry[0],
                                mm_entry[1],
                                origin,
                                view,
                                advise=use_mmap_advise,
                            )
                        )
                    else:
                        jobs.append(cache.pool.submit(_read_into, cur_fd, origin, view))
                    start = k + 1
            return jobs

        rstream = None
        pending = []
        nb = 0
        if ring is not None:
            rstream = _RingStream(ring, batches, submit)
            if batches:
                ring.register(rstream)
        else:
            nb = len(buffers)
            for bi in range(min(nb, len(batches))):
                pending.append(submit(batches[bi][0], buffers[bi]))

        def cleanup():
            if rstream is not None:
                rstream.cleanup()
            elif pending:
                wait([job for group in pending for job in group])
                pending.clear()

        def bind(ids, *, on_io_drained=None):
            flat = np.asarray(ids).reshape(-1)
            experts, counts = np.unique(flat, return_counts=True)
            exp_list = experts.tolist()
            exp_to_j = {int(e): j for j, e in enumerate(exp_list)}
            hits = [] if is_mmap else [j for j, e in enumerate(exp_list) if (akey, int(e)) in cache.hot]
            n_misses_routed = len(exp_list) - len(hits)

            admit_set: set[int] = set()
            replace_map: dict[int, int] = {}
            if is_mmap:
                layer_quota = None
            else:
                layer_quota = cache.layer_quota(akey)
                cache.layer_routes[akey] += float(counts.sum())
                for j in range(len(experts)):
                    e = int(experts[j])
                    cache.freq[(akey, e)] = cache.freq.get((akey, e), 0.0) + float(counts[j])
                if is_final_window:
                    ids_2d = flat.reshape(-1, self.top_k)
                    n_tok = int(ids_2d.shape[0])
                    if n_tok >= 512:
                        t_near = np.bincount(ids_2d[-min(n_tok, 512) :].reshape(-1), minlength=self.experts)
                        t_mid = np.bincount(ids_2d[-min(n_tok, 2048) :].reshape(-1), minlength=self.experts)
                        for e_id in np.flatnonzero(t_mid):
                            ei = int(e_id)
                            cache.freq[(akey, ei)] = cache.freq.get((akey, ei), 0.0) + 2.0 * float(t_mid[ei]) + 8.0 * float(t_near[ei])

                def _dens(e_id: int) -> float:
                    sz = sizes[e_id] if self.mixed else sizes
                    return (cache.freq.get((akey, e_id), 0.0) + 0.5) * (1.0 + _KNAPSACK_LATENCY_BYTES / sz)

                routed_misses = sorted(
                    (int(e) for e in exp_list if (akey, int(e)) not in cache.hot),
                    key=lambda e_id: -_dens(e_id),
                )
                want_admit = layer_quota is not None and cache.layer_used[akey] < layer_quota
                q_used = cache.layer_used[akey]
                rem_misses: list[int] = []
                for e in routed_misses:
                    sz = sizes[e] if self.mixed else sizes
                    if want_admit and q_used + sz <= layer_quota:
                        admit_set.add(e)
                        q_used += sz
                    else:
                        rem_misses.append(e)

                # Late-window same-size replacement: evict stale Window-1 tier-0 L1 experts when late-prompt experts are hotter!
                if layer_quota is not None and rem_misses and cache.layer_used[akey] > 0:
                    res_by_sz: dict[int, list[tuple[float, int]]] = {}
                    for k_hot, buf_hot in cache.hot.items():
                        if k_hot[0] == akey and cache.tier_of.get(k_hot, 0) == 0:
                            res_by_sz.setdefault(buf_hot.nbytes, []).append((_dens(k_hot[1]), k_hot[1]))
                    for lst in res_by_sz.values():
                        lst.sort()
                    for e in rem_misses:
                        sz = sizes[e] if self.mixed else sizes
                        cand = res_by_sz.get(sz)
                        if cand and _dens(e) > cand[0][0] * 1.02:
                            _, vic = cand.pop(0)
                            replace_map[e] = vic

                # Update ubc_set for remaining unsubmitted batches using real routed counts!
                if ubc_quota > 0 and fd_ubc != fd_dir:
                    ubc_set.clear()
                    u_used = 0
                    for e in rem_misses:
                        if e in replace_map:
                            continue
                        sz = sizes[e] if self.mixed else sizes
                        if u_used + sz <= ubc_quota:
                            ubc_set.add(e)
                            u_used += sz

            # Prune dead unrouted experts from unsubmitted batches before SSD reads are issued.
            # On final window for clean-mmap layers, keep the full sequential scan so all 512
            # experts land 100% resident in XNU UBC with zero 16 KB hole faults on decode step 0.
            prune_unrouted = not (is_mmap and is_final_window)
            if rstream is not None:
                if prune_unrouted and rstream.to_submit:
                    pruned = deque()
                    p_batch, p_used = [], 0
                    for old_batch, _ in rstream.to_submit:
                        for e_id, pos, _, sz in old_batch:
                            if e_id not in exp_to_j:
                                continue
                            if p_used and p_used + sz > limit:
                                pruned.append((p_batch, p_used))
                                p_batch, p_used = [], 0
                            p_batch.append((e_id, pos, p_used, sz))
                            p_used += sz
                    if p_batch:
                        pruned.append((p_batch, p_used))
                    rstream.to_submit = pruned
                rstream.bound = True
                ring.pump()
            elif prune_unrouted and rstream is None and len(batches) > nb:
                pruned_tail = []
                p_batch, p_used = [], 0
                for old_batch, _ in batches[nb:]:
                    for e_id, pos, _, sz in old_batch:
                        if e_id not in exp_to_j:
                            continue
                        if p_used and p_used + sz > limit:
                            pruned_tail.append((p_batch, p_used))
                            p_batch, p_used = [], 0
                        p_batch.append((e_id, pos, p_used, sz))
                        p_used += sz
                if p_batch:
                    pruned_tail.append((p_batch, p_used))
                batches[nb:] = pruned_tail

            def load_stream(_experts, _counts):
                def describe(subset, slab, words):
                    if not self.mixed:
                        return subset, slab, np.asarray(words)
                    blocks = mx.array([_blocks(pos) for pos in words], mx.uint32)
                    rate_ids = mx.array([rates[experts[j]] for j in subset], mx.uint8)
                    return subset, (slab, blocks, rate_ids), np.arange(len(subset))

                cache.hits += int(counts.sum()) - n_misses_routed
                cache.misses += n_misses_routed
                if hits:
                    words = [cache.offsets[akey, int(experts[j])] for j in hits]
                    yield describe(np.asarray(hits), cache.slab, words)
                if not batches:
                    if on_io_drained is not None:
                        on_io_drained(None)
                    return
                if rstream is not None:
                    try:
                        while rstream.in_flight or rstream.to_submit:
                            ring.pump()
                            batch, n, buf, jobs = rstream.in_flight.popleft()
                            try:
                                for job in jobs:
                                    job.result()
                                cache.transferred += n
                                cache.reads += len(batch)
                                routed_rows = [
                                    (exp_to_j[e], e, dst, size)
                                    for (e, _, dst, size) in batch
                                    if e in exp_to_j
                                ]
                                if routed_rows and (admit_set or replace_map):
                                    host = np.asarray(buf)
                                    for _, e, dst, size in routed_rows:
                                        if e in admit_set:
                                            cache.try_admit(
                                                (akey, e),
                                                size,
                                                host[dst // 4 : (dst + size) // 4],
                                                quota=layer_quota,
                                            )
                                        elif e in replace_map:
                                            cache.replace_same_size(
                                                (akey, replace_map[e]),
                                                (akey, e),
                                                host[dst // 4 : (dst + size) // 4],
                                            )
                                if routed_rows:
                                    subset = np.asarray([r[0] for r in routed_rows])
                                    yield describe(subset, buf, [r[2] // 4 for r in routed_rows])
                            finally:
                                ring.release(buf)
                        if is_mmap and is_final_window:
                            _promote_mmap_active(self.mmap_slabs[layer][0])
                        elif not is_mmap and ubc_quota == 0:
                            self.evict_streamed_ubc(layer)
                    finally:
                        cleanup()
                    return
                try:
                    last_k = len(batches) - 1
                    for k, (batch, n) in enumerate(batches):
                        for job in pending[0]:
                            job.result()
                        pending.pop(0)
                        buf = buffers[k % nb]
                        cache.transferred += n
                        cache.reads += len(batch)
                        routed_rows = [
                            (exp_to_j[e], e, dst, size)
                            for (e, _, dst, size) in batch
                            if e in exp_to_j
                        ]
                        if routed_rows and (admit_set or replace_map):
                            host = np.asarray(buf)
                            for _, e, dst, size in routed_rows:
                                if e in admit_set:
                                    cache.try_admit(
                                        (akey, e),
                                        size,
                                        host[dst // 4 : (dst + size) // 4],
                                        quota=layer_quota,
                                    )
                                elif e in replace_map:
                                    cache.replace_same_size(
                                        (akey, replace_map[e]),
                                        (akey, e),
                                        host[dst // 4 : (dst + size) // 4],
                                    )
                        if k == last_k and on_io_drained is not None:
                            on_io_drained(buf if routed_rows else None)
                        if routed_rows:
                            subset = np.asarray([r[0] for r in routed_rows])
                            yield describe(subset, buf, [r[2] // 4 for r in routed_rows])
                        if k + nb < len(batches):
                            pending.append(submit(batches[k + nb][0], buf))
                    if is_mmap and is_final_window:
                        _promote_mmap_active(self.mmap_slabs[layer][0])
                    elif not is_mmap and ubc_quota == 0:
                        self.evict_streamed_ubc(layer)
                finally:
                    cleanup()

            return load_stream

        return bind, cleanup

    def advise_ubc_l2(self) -> None:
        """Hint XNU UBC L2 with top non-resident Rank-2 experts via async F_RDADVISE."""
        if (
            sys.platform != "darwin"
            or not self.mixed
            or self.cache is None
            or not self.ubc_fds
            or os.environ.get("LAMQ_M5_UBC_ADVISE", "0").strip().lower()
            in ("0", "false", "no", "off")
        ):
            return
        cache = self.cache
        cap_env = os.environ.get("LAMQ_M5_UBC_ADVISE_MB", "").strip()
        max_total = int(cap_env) * (1 << 20) if cap_env else 0
        total_sent = 0
        _F_RDADVISE = 44
        _MAX_CHUNK = 16 << 20
        for layer, sizes in self.sizes.items():
            if layer in self.mmap_slabs:
                continue
            akey = self.layer_base + layer
            ubc_quota = cache.ubc_layer_quota(akey)
            fd_ubc = self.ubc_fds.get(layer)
            starts = self.file_offsets.get(layer)
            if ubc_quota <= 0 or fd_ubc is None or starts is None:
                continue
            if max_total > 0 and total_sent >= max_total:
                break
            cands = []
            for e in range(self.experts):
                if (akey, e) in cache.hot:
                    continue
                f = cache.freq.get((akey, e), 0.0)
                if f > 0.0:
                    sz = int(sizes[e])
                    dens = (f + 0.5) * (1.0 + _KNAPSACK_LATENCY_BYTES / sz)
                    cands.append((dens, e, sz))
            if not cands:
                continue
            cands.sort(key=lambda t: -t[0])
            chosen = []
            used = 0
            for _, e, sz in cands:
                if used + sz > ubc_quota:
                    continue
                if max_total > 0 and total_sent + used + sz > max_total:
                    break
                chosen.append((int(starts[e]), sz))
                used += sz
            if not chosen:
                continue
            total_sent += used
            chosen.sort(key=lambda t: t[0])
            run_off, run_len = chosen[0]
            for off, sz in chosen[1:]:
                if off == run_off + run_len and run_len + sz <= _MAX_CHUNK:
                    run_len += sz
                else:
                    try:
                        fcntl.fcntl(fd_ubc, _F_RDADVISE, struct.pack("qi0q", run_off, run_len))
                    except OSError:
                        pass
                    run_off, run_len = off, sz
            try:
                fcntl.fcntl(fd_ubc, _F_RDADVISE, struct.pack("qi0q", run_off, run_len))
            except OSError:
                pass

    def prefetch(self, i, ids, *, offsets=False):
        if self.cache is None:
            return self._ensure_mlx_slab(i), []
        if i in self.mmap_slabs and self.mixed:
            return self.gather_mmap_mixed(i, np.asarray(ids)), ()
        cache = self.cache
        akey = self.layer_base + i
        if self.mixed and not cache.jobs and not cache.transient and not cache.staged:
            blk_arr = cache._layer_blocks.get(akey)
            if blk_arr is not None:
                seq_np = np.asarray(ids).reshape(-1)
                blks = blk_arr[seq_np]
                if (blks != 0xFFFFFFFF).all():
                    touch = cache._tier_touch
                    inflight = set()
                    for e in seq_np.tolist():
                        k = (akey, e)
                        touch(k)
                        inflight.add(k)
                    cache._inflight = inflight
                    cache.hits += len(seq_np)
                    return (
                        mx.array(blks.reshape(ids.shape)),
                        mx.array(self._rate_np[i][seq_np]),
                    ), ()
        sequence = memoryview(ids).cast("B").cast("I")
        fd = self.ubc_fds.get(i, self.fds[i])
        active, jobs = cache.prefetch(
            akey, fd, self.sizes[i], sequence, self.file_offsets.get(i)
        )
        if self.mixed:
            # Per-route descriptors point into one stable allocation, including
            # duplicate routes. No packed gather or per-record Metal allocations.
            seq_np = np.asarray(ids).reshape(-1)
            blk_arr = cache._layer_blocks.get(akey)
            if blk_arr is not None:
                return (
                    mx.array(blk_arr[seq_np].reshape(ids.shape)),
                    mx.array(self._rate_np[i][seq_np]),
                ), jobs
            blk_offs = cache.block_offsets
            layer_rates = self.rates[i]
            positions = [blk_offs[(akey, e)] for e in sequence]
            rates = [layer_rates[e] for e in sequence]
            return (
                mx.array(positions, mx.uint32).reshape(ids.shape),
                mx.array(rates, mx.uint8),
            ), jobs
        if offsets:
            positions = [cache.offsets[akey, e] for e in sequence]
            return mx.array(positions, mx.uint64).reshape(ids.shape), jobs
        return cache.records(akey, active), jobs


_GROWABLE_CACHE_SUFFIXES = (
    ".attention.k",
    ".attention.k.scale",
    ".attention.v",
    ".attention.v.scale",
    ".indexer.",
    ".indexer..scale",
)


def _suspend_native_prefill(runtime, *, release_files):
    engines = (
        getattr(runtime.target, "_native_target", None),
        getattr(getattr(runtime, "mtp", None), "_native_mtp", None),
    )
    # Fence pending native work and drop the no-copy arena wrapper before
    # replacing its backing allocation. Both engines can share one context.
    for engine in engines:
        if hasattr(engine, "suspend_residency"):
            engine.suspend_residency()
    if release_files:
        for engine in engines:
            if hasattr(engine, "release_file_residency"):
                engine.release_file_residency()


def _prepare_prefill_arena(runtime, total_seq, *, kv_compressed=False):
    """Rebind before a disk cache lookup can allocate a full set of KV buffers."""
    arena = getattr(runtime, "cache", None)
    if not hasattr(arena, "resize_for_context"):
        return False
    return arena.resize_for_context(
        total_seq,
        kv_compressed=kv_compressed,
        before_resize=lambda: _suspend_native_prefill(
            runtime, release_files=total_seq > LONG_PREFILL_THRESHOLD
        ),
    )


@contextmanager
def _prefill_scope(runtime, length, total_seq, chunk_size, *, rebound):
    """Hand native storage to MLX only when the request needs prefill work."""
    from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
    from ..common.native_metal import mlx_prefill_wired_scope

    arena = getattr(runtime, "cache", None)
    if arena is not None:
        arena._last_prompt_len = total_seq
    window = expert_window(chunk_size, arena, prompt_len=total_seq)
    if length < 256:
        yield window
        return

    ram = apple_silicon_memory_bytes()
    long_prefill = total_seq > LONG_PREFILL_THRESHOLD and 0 < ram <= HIGH_RAM_BYTES
    if not rebound:
        _suspend_native_prefill(runtime, release_files=long_prefill)
    ws = (mx.device_info() or {}).get("max_recommended_working_set_size", 0) if long_prefill else 0
    with ExitStack() as stack:
        if long_prefill and window > 8:
            # A short final slab or checkpoint can otherwise start a native
            # step and request file residency while MLX is still wired.
            for decoder in (runtime.target, getattr(runtime, "mtp", None)):
                if isinstance(decoder, _Decoder):
                    stack.callback(setattr, decoder, "_native_suspended", decoder._native_suspended)
                    decoder._native_suspended = True
        with mlx_prefill_wired_scope(
            length,
            total_seq=total_seq,
            min_wired_seq=prefill_wired_min_seq(arena),
            wired_headroom_bytes=prefill_wired_headroom_bytes(
                ram_bytes=ram, prompt_len=total_seq, working_set_bytes=int(ws or 0)
            ),
        ):
            yield window


def _resolve_live_kv_policy(prompt_len: int, prompt_cache) -> tuple[bool, str]:
    """Resolve `(enabled, mode)` for live long-context KV + split-plane indexer compression."""
    if mx.default_device() != mx.gpu:
        return False, "off"
    if prompt_cache is not None and not getattr(prompt_cache, "supports_live_kv", False):
        return False, "off"
    env = os.environ.get("LAMQ_M5_LIVE_KV_COMPRESS", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False, "off"
    if env in ("1", "true", "on", "yes", "exact", "chol4"):
        return True, "exact"
    if env in ("e8", "sympq", "e8_tight", "e8_max", "tans"):
        return True, ("e8" if env == "sympq" else env)
    from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

    ram = apple_silicon_memory_bytes()
    if ram <= (28 << 30):
        if prompt_len >= 393216:
            return True, "e8_tight"
        if prompt_len >= 327680:
            return True, "exact"
    if ram <= HIGH_RAM_BYTES and prompt_len >= 327680:
        return True, "exact"
    return False, "off"


def _resolve_live_idx_policy(prompt_len: int, use_live_kv: bool, live_kv_mode: str) -> bool:
    """Resolve whether to compress `idx_k` into `LiveSplitPlaneIndexer`.

    Compressing `idx_k` saves only 15 B/key (17.7 MB @ 128K, 35.4 MB @ 256K across 9 layers)
    while adding +24..30 ms/cycle vs raw FP8 `metal.index_topk`. Default `auto` keeps raw FP8
    up to 256K and enables split-plane indexer compression at >=384K (`LAMQ_M5_LIVE_INDEXER`).
    """
    if not use_live_kv or live_kv_mode == "tans":
        return False
    env = os.environ.get("LAMQ_M5_LIVE_INDEXER", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "on", "yes"):
        return True
    return prompt_len >= 393216


_NEXT_STATE_UID = 0


def _alloc_state_uid() -> int:
    global _NEXT_STATE_UID
    _NEXT_STATE_UID += 1
    return _NEXT_STATE_UID


@dataclass
class ModelState:
    position: int = 0
    cache: dict = field(default_factory=dict)
    journal: dict | None = None
    cursor: mx.array | None = None
    mixer_chunk: int = MIXER_CHUNK
    min_capacity: int = 0
    live_kv: dict = field(default_factory=dict)
    live_idx: dict = field(default_factory=dict)
    live_q_cov: dict = field(default_factory=dict)
    live_kv_enabled: bool = False
    live_kv_mode: str = "exact"
    live_idx_enabled: bool = True
    tree_meta: dict | None = None
    _cache_uid: int = field(default_factory=_alloc_state_uid)
    _alloc_gen: int = 0
    _needs_cow_gdp: bool = False
    _owned_keys: set = field(default_factory=set)

    def _bump_alloc_gen(self) -> None:
        self._alloc_gen += 1

    def check_batch(self, batch):
        for k, v in self.cache.items():
            if ".gpu_lru_" in k:
                continue
            if v.shape[0] != batch:
                raise ValueError("batch size does not match decoder state")
            break

    def snapshot(self):
        # Cache writes replace immutable arrays. Shallow-clone live KV wrappers so
        # subsequent block appends never mutate a stored snapshot.
        lkv = (
            {
                k: (v.shallow_clone() if hasattr(v, "shallow_clone") else v)
                for k, v in self.live_kv.items()
            }
            if self.live_kv
            else {}
        )
        self._needs_cow_gdp = True
        self._owned_keys.clear()
        return ModelState(
            self.position,
            self.cache.copy(),
            live_kv=lkv,
            live_idx=self.live_idx.copy() if self.live_idx else {},
            live_kv_enabled=self.live_kv_enabled,
            live_kv_mode=self.live_kv_mode,
            live_idx_enabled=self.live_idx_enabled,
            _needs_cow_gdp=True,
        )

    def _live_offset_for_key(self, key: str) -> int | None:
        if self.live_kv:
            for suf in (".attention.k", ".attention.k.scale", ".attention.v", ".attention.v.scale"):
                if key.endswith(suf):
                    pref = key[: -len(suf)] + ".attention."
                    store = self.live_kv.get(pref)
                    if store is not None:
                        return store.n_compressed
        if self.live_idx:
            for suf in (".attention.indexer.", ".attention.indexer..scale"):
                if key.endswith(suf):
                    pref = key[: -len(suf)] + ".attention."
                    idx = self.live_idx.get(pref)
                    if idx is not None:
                        return idx.n_compressed
        return None

    def compress_cold_kv(self, keep_tail: int = 4096) -> int:
        """Compress oldest 4096-aligned FP8 K+V and indexer blocks into 1-token GPU live stores."""
        if not self.live_kv_enabled or self.position < keep_tail + 4096:
            return 0
        mode = self.live_kv_mode
        if mode == "tans":
            from .kv_codec import LiveCompressedKV as _KVCls

            use_split_idx = False
        elif mode.startswith("e8"):
            from .live_indexer import LiveSplitPlaneIndexer
            from .live_kv import LiveSympQE8KV as _KVCls

            use_split_idx = True
        else:
            from .live_indexer import LiveSplitPlaneIndexer
            from .live_kv import LiveSchurChol4KV as _KVCls

            use_split_idx = True

        flushed_total = 0
        prefixes = sorted(
            k[:-1]
            for k in self.cache
            if k.endswith(".attention.k")
            and (k + ".scale") in self.cache
            and (k[:-1] + "v") in self.cache
            and (k[:-1] + "v.scale") in self.cache
            and self.cache[k].dtype == mx.uint8
            and self.cache[k + ".scale"].dtype == mx.uint8
            and int(self.cache[k].shape[0]) == 1
            and int(self.cache[k].shape[2]) == 256
        )
        for pref in prefixes:
            live = self.live_kv.get(pref)
            if live is None:
                if mode == "e8_tight":
                    live = _KVCls(sk=0.14, sv=0.20, lru_capacity=3072)
                elif mode == "e8_max":
                    live = _KVCls(sk=0.32, sv=0.45, lru_capacity=3072)
                elif mode == "e8":
                    live = _KVCls(sk=0.18, sv=0.26, lru_capacity=3072)
                else:
                    live = _KVCls(lru_capacity=3072)
                self.live_kv[pref] = live

            ik_key = pref + "indexer."
            has_raw_idx = (
                ik_key in self.cache
                and (ik_key + ".scale") in self.cache
                and self.cache[ik_key].dtype == mx.uint8
                and self.cache[ik_key + ".scale"].dtype == mx.uint8
                and int(self.cache[ik_key].shape[0]) == 1
                and int(self.cache[ik_key].shape[2]) == 128
            )
            compress_idx = use_split_idx and self.live_idx_enabled and has_raw_idx
            lidx = self.live_idx.get(pref) if compress_idx else None
            if compress_idx and lidx is None:
                lidx = LiveSplitPlaneIndexer()
                self.live_idx[pref] = lidx

            n_comp_before = live.n_compressed
            tail_len = self.position - n_comp_before
            n_flush = ((tail_len - keep_tail) // 4096) * 4096
            if n_flush <= 0:
                continue
            k_arr = self.cache[pref + "k"]
            ks_arr = self.cache[pref + "k.scale"]
            v_arr = self.cache[pref + "v"]
            vs_arr = self.cache[pref + "v.scale"]
            ik_arr = self.cache[ik_key] if has_raw_idx else None
            iks_arr = self.cache[ik_key + ".scale"] if has_raw_idx else None

            if ik_arr is not None and iks_arr is not None:
                if lidx is not None:
                    ik_blk = ik_arr[0, :n_flush]
                    iks_blk = iks_arr[0, :n_flush]
                    lidx.append_block(ik_blk, iks_blk)
                else:
                    # Raw FP8 indexer stays unshrunk in `self.cache`; slice at global offset `n_comp_before`!
                    ik_blk = ik_arr[0, n_comp_before : n_comp_before + n_flush]
                    iks_blk = iks_arr[0, n_comp_before : n_comp_before + n_flush]
            else:
                ik_blk = iks_blk = None

            if mode == "tans":
                live.append_block(
                    k_arr[0, :n_flush],
                    ks_arr[0, :n_flush],
                    v_arr[0, :n_flush],
                    vs_arr[0, :n_flush],
                )
            elif mode.startswith("e8"):
                q_cov_mx = self.live_q_cov.pop(pref, None)
                q_cov_np = None
                if q_cov_mx is not None:
                    mx.eval(q_cov_mx)
                    q_cov_np = np.asarray(q_cov_mx, dtype=np.float64)
                live.append_block(
                    k_arr[0, :n_flush],
                    ks_arr[0, :n_flush],
                    v_arr[0, :n_flush],
                    vs_arr[0, :n_flush],
                    ik_blk,
                    iks_blk,
                    q_cov=q_cov_np,
                )
            else:
                live.append_block(
                    k_arr[0, :n_flush],
                    ks_arr[0, :n_flush],
                    v_arr[0, :n_flush],
                    vs_arr[0, :n_flush],
                    ik_blk,
                    iks_blk,
                )

            rem = tail_len - n_flush
            new_cap = max(keep_tail + 4096, _next_cache_capacity(rem + 256))
            shrink_items: list[tuple[str, mx.array]] = [
                (pref + "k", k_arr),
                (pref + "k.scale", ks_arr),
                (pref + "v", v_arr),
                (pref + "v.scale", vs_arr),
            ]
            if lidx is not None and ik_arr is not None and iks_arr is not None:
                shrink_items.extend([(ik_key, ik_arr), (ik_key + ".scale", iks_arr)])
            for full_k, arr in shrink_items:
                tail_slice = arr[:, n_flush : n_flush + rem]
                if new_cap > rem:
                    tail_slice = mx.pad(tail_slice, [(0, 0), (0, new_cap - rem), (0, 0)])
                    self._owned_keys.add(full_k)
                else:
                    self._owned_keys.discard(full_k)
                mx.eval(tail_slice)
                self.cache[full_k] = tail_slice
            if lidx is None and hasattr(live, "init_gpu_lru_cache"):
                live.init_gpu_lru_cache(self.cache, pref)
            flushed_total += n_flush
        if flushed_total > 0:
            self._bump_alloc_gen()
            mx.clear_cache()
        return flushed_total

    def ensure_capacity(self, end: int) -> bool:
        """Pre-grow sequence-axis KV and indexer caches outside mx.compile without simultaneous peak doubling."""
        if not self.cache:
            return False
        grew = False
        target = max(_next_cache_capacity(end), self.min_capacity)
        # Snapshotting items here would keep every old allocation alive until the last pad.
        for k in self.cache:
            if not k.endswith(_GROWABLE_CACHE_SUFFIXES):
                continue
            arr = self.cache[k]
            n_comp = self._live_offset_for_key(k)
            if n_comp is not None:
                local_end = end - n_comp
                if arr.shape[1] < local_end:
                    cap = _next_cache_capacity(local_end)
                    new_arr = mx.pad(arr, [(0, 0), (0, cap - arr.shape[1]), (0, 0)])
                    self.cache[k] = new_arr
                    mx.eval(new_arr)
                    self._owned_keys.add(k)
                    del arr
                    grew = True
                continue
            if arr.shape[1] < end:
                new_arr = mx.pad(arr, [(0, 0), (0, target - arr.shape[1]), (0, 0)])
                self.cache[k] = new_arr
                # Evaluate each tensor immediately so the replaced buffer is freed before padding the next.
                mx.eval(new_arr)
                self._owned_keys.add(k)
                del arr
                grew = True
        if grew:
            self._bump_alloc_gen()
        return grew

    def append(self, name, x, fp8=False, block=128, *, commit: bool = True):
        def _ensure_owned_buf(key, b, d, dtype, loc_end, n_comp):
            old = self.cache.get(key)
            if old is None or old.shape[1] < loc_end:
                cap = (
                    _next_cache_capacity(loc_end)
                    if n_comp is not None
                    else max(_next_cache_capacity(loc_end), self.min_capacity)
                )
                if old is None:
                    buf = mx.zeros((b, cap, d), dtype)
                else:
                    buf = mx.pad(old, [(0, 0), (0, cap - old.shape[1]), (0, 0)])
                mx.eval(buf)
                self.cache[key] = buf
                self._owned_keys.add(key)
                self._bump_alloc_gen()
                return buf, True
            return old, (key in self._owned_keys)

        def store(key, data):
            b, t, d = data.shape
            n_comp = self._live_offset_for_key(key)
            loc_pos = (self.position - n_comp) if n_comp is not None else self.position
            loc_end = loc_pos + t
            if (
                self.cursor is None
                and mx.default_device() == mx.gpu
                and data.ndim == 3
                and t > 0
            ):
                buf, owned = _ensure_owned_buf(key, b, d, data.dtype, loc_end, n_comp)
                if owned and buf.dtype == data.dtype:
                    out = metal.slice_copy_inplace(data, buf, loc_pos)
                    if commit:
                        mx.eval(out)
                    self.cache[key] = out
                    return out
            old = self.cache.pop(key, None)
            if n_comp is not None:
                if old is None or old.shape[1] < loc_end:
                    cap = _next_cache_capacity(loc_end)
                    if old is None:
                        old = mx.zeros((b, cap, d), data.dtype)
                    else:
                        old = mx.pad(old, [(0, 0), (0, cap - old.shape[1]), (0, 0)])
                cur_idx = (
                    mx.array([loc_pos], mx.uint32)
                    if self.cursor is None
                    else (self.cursor - mx.array([n_comp], mx.uint32))
                )
                self.cache[key] = mx.slice_update(old, data, cur_idx, [1])
                if self.cursor is None:
                    self._owned_keys.add(key)
                return self.cache[key]
            end = self.position + t
            if old is None or old.shape[1] < end:
                cap = max(_next_cache_capacity(end), self.min_capacity)
                if old is None:
                    old = mx.zeros((b, cap, d), data.dtype)
                else:
                    old = mx.pad(old, [(0, 0), (0, cap - old.shape[1]), (0, 0)])
            self.cache[key] = mx.slice_update(
                old,
                data,
                mx.array([self.position]) if self.cursor is None else self.cursor,
                [1],
            )
            if self.cursor is None:
                self._owned_keys.add(key)
            return self.cache[key]

        if fp8:
            if (
                self.cursor is None
                and mx.default_device() == mx.gpu
                and block == 128
                and x.ndim == 3
                and x.shape[1] > 0
                and (x.shape[2] % 128) == 0
            ):
                b, t, d = x.shape
                n_blk = d // 128
                n_comp = self._live_offset_for_key(name)
                loc_pos = (self.position - n_comp) if n_comp is not None else self.position
                loc_end = loc_pos + t
                skey = name + ".scale"
                c_buf, c_own = _ensure_owned_buf(name, b, d, mx.uint8, loc_end, n_comp)
                s_buf, s_own = _ensure_owned_buf(skey, b, n_blk, mx.uint8, loc_end, n_comp)
                if c_own and s_own and c_buf.dtype == mx.uint8 and s_buf.dtype == mx.uint8:
                    c_out, s_out = metal.pack_fp8_append_inplace(x, c_buf, s_buf, loc_pos)
                    if commit:
                        mx.eval(c_out, s_out)
                    self.cache[name] = c_out
                    self.cache[skey] = s_out
                    return c_out, s_out
            codes, scale = metal.pack_fp8(x, block)
            return store(name, codes), store(name + ".scale", scale)
        return store(name, x)


def compact_dsa_tree_path(
    state: ModelState, start_pos: int, path_nodes: list[int]
) -> None:
    """Compact accepted tree path nodes `[v_0, ..., v_{c-1}]` in-place across all DSA KV & indexer tails.

    Zero-op when the primary DFS branch `[0, 1, ..., c-1]` is accepted. Respects
    `state._live_offset_for_key(k)` so compressed `live_kv` / `live_idx` stores and
    zero-sync GPU LRU caches (`< n_compressed`) remain 100% valid with zero invalidation.
    """
    c = len(path_nodes)
    state.position = start_pos + c
    if c <= 1 or path_nodes == list(range(c)):
        return
    rel_offs = mx.array(path_nodes, dtype=mx.uint32)
    for k, arr in list(state.cache.items()):
        if not k.endswith(_GROWABLE_CACHE_SUFFIXES):
            continue
        n_comp = state._live_offset_for_key(k) or 0
        loc_start = start_pos - n_comp
        if loc_start < 0:
            raise ValueError(f"tree start_pos {start_pos} precedes compressed offset {n_comp}")
        src_idx = rel_offs + mx.array(loc_start, dtype=mx.uint32)
        gathered = arr[:, src_idx, :]
        state.cache[k] = mx.slice_update(
            arr, gathered, mx.array([loc_start], dtype=mx.uint32), [1]
        )


def _norm(x, weight, eps):
    return mx.fast.rms_norm(
        x.astype(mx.float32), weight.astype(mx.float32), eps
    ).astype(x.dtype)


def _silu(x):
    return x * mx.sigmoid(x)


class _Decoder(_Linears):
    supports_tree_verify: bool = True
    _native_suspended = False

    def __init__(
        self,
        stack,
        root,
        meta,
        c,
        cache,
        nocache,
        draft=False,
        *,
        sizes=None,
        defer_reserve=False,
    ):
        self.c, self.draft = c, draft
        if draft:
            info, banks, path = (
                meta["dense"],
                {"0": meta["experts"]},
                "dense.safetensors",
            )
        else:
            info, banks, path = meta["spine"], meta["layers"], "spine.safetensors"
        super().__init__(root, info, path)
        self.bank = _Bank(
            stack,
            root,
            banks,
            c,
            cache,
            nocache,
            draft=draft,
            sizes=sizes,
            defer_reserve=defer_reserve,
        )

        # Evaluate immutable transforms once. Each stream uses the same
        # sigmoid weights at every position.
        self.pairs = {}
        self.mixed_pairs = None
        self.mixed_fiber128 = None
        self.fiber128_rtr2 = None
        if self.bank.mixed:
            validate_books(self.tables)
            self.books = mx.stack([self.tables[r] for r in MIXED_RATES])
            self.mixed_pairs = metal.mixed_pair_tables(self.books)
            self.mixed_fiber128 = metal.mixed_fiber128_tables(self.books)
            to_eval = [self.books, self.mixed_pairs, metal.mixed_shifts()]
            if self.mixed_fiber128 is not None:
                to_eval.extend(self.mixed_fiber128)
            mx.eval(*to_eval)
        else:
            for rate in set(self.bank.rates.values()):
                pair = metal.paired_table(rate, self.tables.get(rate))
                if pair is not None:
                    self.pairs[rate] = pair
                if rate == "rtr2" and self.tables.get("rtr2") is not None:
                    self.fiber128_rtr2 = metal.build_fiber128_table(self.tables["rtr2"])
                    mx.eval(self.fiber128_rtr2)
        self.readers = {}
        self.writers = {}
        self.conv = {}
        for name, w in list(self.weights.items()):
            if name.endswith(".read_logit"):
                self.readers[name.removesuffix(".read_logit")] = mx.sigmoid(
                    w.astype(mx.float32)
                ).astype(mx.bfloat16)
            if name.endswith(".write_logit"):
                p = name.removesuffix("write_logit")
                self.writers[p] = (
                    2 * mx.sigmoid(w.astype(mx.float32)),
                    1
                    - c.max_forget
                    * mx.sigmoid(
                        -self.weights[p + "discount.retention_logit"].astype(mx.float32)
                    ),
                )
            if name.endswith(".q_conv1d.weight"):
                p = name.removesuffix("q_conv1d.weight")
                self.conv[p] = mx.concatenate(
                    [self.weights.pop(p + a + "_conv1d.weight") for a in "qkv"]
                )
        mx.eval(self.readers, self.writers, self.conv, self.pairs)
        self.graphs = {}
        self._la_predictor = None
        self._la_predictor_built = False
        self._native_mtp = None
        self._native_mtp_checked = False
        self._native_target = None
        self._native_target_checked = False
        self._native_draft_head = None
        self._native_hot_embed = None
        self._native_shared_target_owner = None

    def _get_native_mtp(self):
        if not self.draft or self._native_suspended:
            return None
        if not self._native_mtp_checked:
            self._native_mtp_checked = True
            if mx.default_device() == mx.gpu:
                try:
                    from .native import Mistral5NativeMtpEngine, mistral5_native_enabled

                    if mistral5_native_enabled():
                        shared_tgt = (
                            self._native_shared_target_owner._get_native_target()
                            if self._native_shared_target_owner is not None
                            else None
                        )
                        eng = Mistral5NativeMtpEngine(
                            self,
                            draft_head=self._native_draft_head,
                            hot_embed=self._native_hot_embed,
                            shared_target=shared_tgt,
                        )
                        if eng.active:
                            self._native_mtp = eng
                except Exception:
                    self._native_mtp = None
        return self._native_mtp

    def _get_native_target(self):
        if self.draft or self._native_suspended:
            return None
        if not self._native_target_checked:
            self._native_target_checked = True
            if mx.default_device() == mx.gpu:
                try:
                    from .native import Mistral5NativeTargetEngine, mistral5_native_enabled

                    if mistral5_native_enabled():
                        eng = Mistral5NativeTargetEngine(
                            self,
                            draft_head=self._native_draft_head,
                            hot_embed=self._native_hot_embed,
                        )
                        if eng.active:
                            self._native_target = eng
                except Exception:
                    self._native_target = None
        return self._native_target

    def close_native(self):
        if self._native_mtp is not None:
            self._native_mtp.close()
            self._native_mtp = None
        if self._native_target is not None:
            self._native_target.close()
            self._native_target = None

    def norm(self, x, name):
        return _norm(x, self.weights[name + ".weight"], self.c.norm_eps)

    def _read(self, streams, key):
        factors = self.readers.get(key)
        if factors is None:
            factors = mx.sigmoid(self.weights[key + ".read_logit"].astype(mx.float32))
        factors = factors.astype(streams.dtype).astype(mx.float32)
        return mx.sum(streams.astype(mx.float32) * factors[:, None], axis=-2).astype(
            streams.dtype
        )

    def _branch(self, streams, p):
        return self._read_norm(streams, p + "_connection.reader", p + "_norm")

    def _read_norm(self, streams, key, norm):
        if (
            streams.shape[-2] == 3
            and streams.shape[-1] % 256 == 0
            and self.c.norm_eps == 1e-5
        ):
            return metal.read_norm(
                streams, self.readers[key], self.weights[norm + ".weight"]
            )
        return self.norm(self._read(streams, key), norm)

    def _write(self, streams, update, p):
        p += "_connection.writer."
        return metal.residual_write(streams, update, *self.writers[p])

    def _can_fuse_hc(self, streams):
        return (
            streams.shape[-2] == 3
            and streams.shape[-1] % 256 == 0
            and streams.dtype == mx.bfloat16
            and self.c.norm_eps == 1e-5
            and mx.default_device() == mx.gpu
        )

    def _write_read_norm(self, streams, update, wp, rkey, rnorm):
        if self._can_fuse_hc(streams) and update.dtype == mx.bfloat16:
            return metal.fused_write_read_norm(
                streams,
                update,
                *self.writers[wp + "_connection.writer."],
                self.readers[rkey],
                self.weights[rnorm + ".weight"],
            )
        new_s = self._write(streams, update, wp)
        return new_s, self._read_norm(new_s, rkey, rnorm)

    def _combine_write_read_norm(self, streams, routed, shared, p, rkey, rnorm):
        if (
            self._can_fuse_hc(streams)
            and routed.dtype == mx.bfloat16
            and shared.dtype == mx.bfloat16
        ):
            return metal.fused_combine_write_read_norm(
                streams,
                routed,
                shared,
                *self.writers[p + "ffn_connection.writer."],
                self.readers[rkey],
                self.weights[rnorm + ".weight"],
            )
        new_s = self._combine(streams, routed, shared, p)
        return new_s, self._read_norm(new_s, rkey, rnorm)

    def _combine_write(self, streams, routed, shared, p):
        if (
            self._can_fuse_hc(streams)
            and routed.dtype == mx.bfloat16
            and shared.dtype == mx.bfloat16
        ):
            return metal.fused_combine_write(
                streams,
                routed,
                shared,
                *self.writers[p + "ffn_connection.writer."],
            )
        return self._combine(streams, routed, shared, p)

    def _gdp(self, x, p, state):
        c, w, linear = self.c, self.weights, self.linear
        b, t, _ = x.shape
        h, k, v = c.linear_heads, c.key_dim, c.value_dim
        qkv_gate_entry = self.fused.get(p + "qkv_gate")
        y_qkvg = None
        if qkv_gate_entry is not None:
            from .repack import call_fused

            if (
                t > 16
                and c.kernel == 4
                and mx.default_device() == mx.gpu
                and x.dtype == mx.bfloat16
            ):
                y_qkvg, qkvg_splits = call_fused(
                    x,
                    qkv_gate_entry,
                    hoisted_bf12=self._bf12_hoisted,
                    return_raw=True,
                )
                dq_s, dk_s, dv_s = qkvg_splits[0], qkvg_splits[1], qkvg_splits[2]
                gate_proj = y_qkvg[..., dq_s + dk_s + dv_s :]
                q = kproj = vproj = None
            else:
                q, kproj, vproj, gate_proj = call_fused(
                    x, qkv_gate_entry, hoisted_bf12=self._bf12_hoisted
                )
        else:
            q, kproj, vproj = (linear(x, p + "w" + a) for a in "qkv")
            gate_proj = None
        db_entry = self.fused.get(p + "decay_beta")
        if db_entry is not None:
            from .repack import call_fused

            decay_proj, beta_proj = call_fused(
                x, db_entry, hoisted_bf12=self._bf12_hoisted
            )
        else:
            decay_proj = beta_proj = None
        conv = self.conv[p]
        key = p + "window"
        window = state.cache.get(key)
        if window is None:
            window = mx.zeros((b, c.kernel - 1, conv.shape[0]), x.dtype)
        acc = state.cache.get(p)
        if acc is None:
            acc = mx.zeros((b, h, k, v), mx.float32)
        if (k, v, c.kernel, c.norm_eps, c.decay_floor) == (
            128,
            64,
            4,
            1e-5,
            None,
        ) and t <= 16:
            save = state.journal is not None
            decay_in = (
                decay_proj if decay_proj is not None else linear(x, p + "w_decay")
            )
            beta_in = (
                beta_proj if beta_proj is not None else linear(x, p + "w_beta")
            )
            gate_in = (
                gate_proj if gate_proj is not None else linear(x, p + "wo_gate")
            )
            if state.tree_meta is not None:
                z, wlog, flog, klog, elog = metal.gdp_tree_step_delta(
                    q,
                    kproj,
                    vproj,
                    window,
                    conv,
                    decay_in,
                    w[p + "decay.A_log"],
                    w[p + "decay.dt_bias"],
                    beta_in,
                    gate_in,
                    w[p + "o_norm.weight"],
                    acc,
                    state.tree_meta["parents"],
                    state.tree_meta["child_counts"],
                    max_stack=int(state.tree_meta.get("max_stack", 2)),
                )
                if save:
                    state.journal[key] = ("tree_win_delta", window, wlog)
                    state.journal[p] = ("tree_delta", acc, flog, klog, elog)
                state.cache[key], state.cache[p] = window, acc
                return linear(z, p + "wo")
            if save and t >= 2:
                z, new_window, new_state, wlog, flog, klog, elog = metal.gdp_step_delta(
                    q,
                    kproj,
                    vproj,
                    window,
                    conv,
                    decay_in,
                    w[p + "decay.A_log"],
                    w[p + "decay.dt_bias"],
                    beta_in,
                    gate_in,
                    w[p + "o_norm.weight"],
                    acc,
                )
                state.journal[key] = ("win_delta", window, wlog)
                state.journal[p] = ("delta", acc, flog, klog, elog)
            else:
                z, new_window, new_state = metal.gdp_step(
                    q,
                    kproj,
                    vproj,
                    window,
                    conv,
                    decay_in,
                    w[p + "decay.A_log"],
                    w[p + "decay.dt_bias"],
                    beta_in,
                    gate_in,
                    w[p + "o_norm.weight"],
                    acc,
                    save,
                )
                if save:
                    state.journal[key], state.journal[p] = new_window, new_state
                    new_window, new_state = new_window[-1], new_state[-1]
            state.cache[key], state.cache[p] = new_window, new_state
            return linear(z, p + "wo")
        decay_raw = decay_proj if decay_proj is not None else linear(x, p + "w_decay")
        beta_raw = beta_proj if beta_proj is not None else linear(x, p + "w_beta")
        g, beta = _gdp_decay_beta_compiled(
            decay_raw, beta_raw, w[p + "decay.dt_bias"], w[p + "decay.A_log"]
        )
        if c.decay_floor is not None:
            g = mx.maximum(g, c.decay_floor)
        beta = beta.reshape(b, t, h, 3)
        # Project a wide block once, but advance convolution and the
        # recurrent state in 512-token slices so mpp_chunk_delta stays SLC-resident
        # with zero intermediate contiguous slicing copies even when slab_m == 1024.
        width = min(max(4, state.mixer_chunk), 512)
        parts = []
        for start in range(0, t, width):
            sl = slice(start, start + width)
            size = min(width, t - start)
            if y_qkvg is not None:
                y_sl = y_qkvg if (start == 0 and size == t) else y_qkvg[:, sl]
                query, keys, vals, window = metal.fused_qkv_causal_conv_packed(
                    y_sl, dq_s, dk_s, dv_s, window, conv
                )
            elif c.kernel == 4 and mx.default_device() == mx.gpu:
                query, keys, vals, window = metal.fused_qkv_causal_conv(
                    q[:, sl], kproj[:, sl], vproj[:, sl], window, conv
                )
            else:
                inputs = mx.concatenate(
                    [window, mx.concatenate([q[:, sl], kproj[:, sl], vproj[:, sl]], -1)], 1
                )
                window = mx.contiguous(inputs[:, size:])
                mixed = metal.causal_conv(inputs, conv)
                query, keys, vals = mx.split(mixed, [h * k, 4 * h * k], axis=-1)
            y, acc = metal.delta_product(
                query.reshape(b, size, h, k),
                keys.reshape(b, size, h, 3, k),
                vals.reshape(b, size, h, 3, v),
                g[:, sl],
                beta[:, sl],
                acc,
            )
            parts.append(y)
        state.cache[key], state.cache[p] = window, acc
        y = parts[0] if len(parts) == 1 else mx.concatenate(parts, 1)
        gate_raw = gate_proj if gate_proj is not None else linear(x, p + "wo_gate")
        if (
            mx.default_device() == mx.gpu
            and v == 64
            and x.dtype == mx.bfloat16
            and abs(c.norm_eps - 1e-5) < 1e-12
        ):
            z_bf = metal.gdp_post_gate_norm(y, gate_raw, w[p + "o_norm.weight"])
            return linear(z_bf, p + "wo")
        gate = _silu(gate_raw.astype(mx.float32)).reshape(y.shape)
        z = y.astype(mx.float32) * gate
        z = mx.fast.rms_norm(z, None, c.norm_eps).reshape(b, t, h * v) * w[
            p + "o_norm.weight"
        ].astype(mx.float32)
        return linear(z.astype(x.dtype), p + "wo")

    def _index_prep(self, x, p, state, *, need_query: bool, commit: bool = True):
        c = self.c

        def norm(a, name):
            return mx.fast.layer_norm(
                a.astype(mx.float32),
                self.weights[p + name + ".weight"].astype(mx.float32),
                self.weights[p + name + ".bias"].astype(mx.float32),
                c.index_eps,
            ).astype(x.dtype)

        k = norm(self.linear(x, p + "wk"), "k_norm")
        keys = state.append(p, k, c.fp8_index, c.index_dim, commit=commit)
        if not need_query:
            return None, keys, None
        q = self.linear(norm(x, "q_input_norm"), p + "wq_b").reshape(
            *x.shape[:2], c.index_heads, c.index_dim
        )
        if c.fp8_index:
            q = metal.fp8_round(q, c.index_dim)
        weights = (
            self.linear(x, p + "weights_proj").astype(mx.float32)
            * (c.index_dim * c.index_heads) ** -0.5
        )
        return q, keys, weights

    def _index(self, x, p, state):
        need_query = state.position + x.shape[1] > self.c.index_topk
        q, keys, weights = self._index_prep(x, p, state, need_query=need_query)
        if not need_query:
            return None
        # `p` ends with ".indexer.", parent DSA prefix is `p[:-len("indexer.")]`
        dsa_p = p[:-8] if p.endswith("indexer.") else p
        lidx = state.live_idx.get(dsa_p) if state.live_idx else None
        if lidx is not None and lidx.n_compressed > 0:
            return lidx.index_topk(q, keys, weights, state.position, self.c.index_topk)
        return metal.index_topk(q, keys, weights, state.position, self.c.index_topk)

    def _dsa_prep(self, x, p, state, mode="full", *, need_index: bool = False):
        b, t, _ = x.shape
        c = self.c
        q = self.linear(x, p + "wq").reshape(b, t, c.heads, c.head_dim)
        # Capture one lightweight 256x256 query covariance during prefill for Symplectic-Dual E8 KLT.
        if (
            b == 1
            and t >= 64
            and state.live_kv_enabled
            and state.live_kv_mode.startswith("e8")
            and p not in state.live_kv
            and p not in state.live_q_cov
        ):
            qf = q[0, -min(t, 256) :].reshape(-1, c.head_dim).astype(mx.float32)
            state.live_q_cov[p] = (qf.T @ qf) * (1.0 / float(qf.shape[0]))
        fp8 = c.mtp_fp8_kv if self.draft else c.fp8_kv
        kv_entry = self.fused.get(p + "kv")
        if kv_entry is not None:
            from .repack import call_fused

            k_raw, v_raw = call_fused(x, kv_entry, hoisted_bf12=self._bf12_hoisted)
        else:
            k_raw = self.linear(x, p + "wk")
            v_raw = self.linear(x, p + "wv")
        defer = state.cursor is None and mx.default_device() == mx.gpu
        k = state.append(p + "k", k_raw, fp8, commit=not defer)
        v = state.append(p + "v", v_raw, fp8, commit=not defer)
        iq = ikeys = iw = None
        if mode == "full":
            iq, ikeys, iw = self._index_prep(
                x, p + "indexer.", state, need_query=need_index, commit=not defer
            )
        if defer:
            # Single Metal command-buffer barrier for all in-place KV + indexer writes before
            # `index_topk` and `sparse_mqa` read the same MTLBuffers (prevents read-only RAW hazard).
            to_commit = []
            for item in (k, v, ikeys):
                if item is None:
                    continue
                if isinstance(item, tuple):
                    to_commit.extend(item)
                else:
                    to_commit.append(item)
            if to_commit:
                mx.eval(*to_commit)
        return q, k, v, iq, ikeys, iw

    def _sparse_mqa_layer(
        self, q, k, v, p, state, position, selected, cursor, *, tree_mask=None
    ):
        live = state.live_kv.get(p) if state.live_kv else None
        if live is None or live.n_compressed == 0 or selected is None:
            return metal.sparse_mqa(
                q, k, v, position, selected, cursor, tree_mask=tree_mask
            )
        lidx = state.live_idx.get(p) if state.live_idx else None
        t_q = int(q.shape[1])
        limit = position + t_q
        ik_raw = None
        if lidx is None and (p + "indexer.") in state.cache:
            ik_raw = (state.cache[p + "indexer."][0], state.cache[p + "indexer..scale"][0])
        # Zero-sync compiled GPU 8-way 4096-slot LRU fast path (`<=256K` raw FP8 `idx_k`, `T<=8`)!
        if (
            lidx is None
            and t_q <= 8
            and int(q.shape[0]) == 1
            and int(q.shape[2]) == 16
            and hasattr(live, "sparse_mqa_zerosync")
            and (p + "gpu_lru_tags") in state.cache
            and os.environ.get("LAMQ_M5_ZEROSYNC_KV", "1") != "0"
        ):
            limit_mx = (
                mx.array([limit], mx.uint32)
                if cursor is None
                else (cursor.reshape(1).astype(mx.uint32) + mx.array([t_q], mx.uint32))
            )
            return live.sparse_mqa_zerosync(
                q, k, v, selected, state.cache, p, limit_mx=limit_mx, ik_raw=ik_raw
            )
        if hasattr(live, "sparse_mqa_fused"):
            return live.sparse_mqa_fused(
                q, k, v, selected, limit=limit, indexer=lidx, ik_raw=ik_raw
            )
        # Bit-exact gather from compressed cold store (< n_comp) + raw tail (>= n_comp),
        # preserving any 0xFFFFFFFF masked sentinel slots emitted by prefill FlashIndexer.
        n_comp = live.n_compressed
        sel_np = np.asarray(selected, dtype=np.uint32)  # (1, T, K)
        valid_mask = sel_np < limit
        valid_vals = sel_np[valid_mask]
        if valid_vals.size == 0:
            return mx.zeros_like(q)
        uniq, inv_valid = np.unique(valid_vals, return_inverse=True)
        cold_mask = uniq < n_comp
        cold_ids = uniq[cold_mask]
        hot_ids = uniq[~cold_mask]
        u = int(uniq.size)
        if cold_ids.size > 0:
            if hasattr(live, "_uses_idx"):
                ik_raw = None
                if lidx is None and (p + "indexer.") in state.cache:
                    ik_raw = (state.cache[p + "indexer."][0], state.cache[p + "indexer..scale"][0])
                ck, cks, cv, cvs = live.gather_decode(
                    mx.array(cold_ids, mx.uint32),
                    indexer=lidx,
                    ik_raw=ik_raw,
                    bypass_lru=(t_q > 8),
                )
            else:
                ck, cks, cv, cvs = live.gather_decode(mx.array(cold_ids, mx.uint32))
        if hot_ids.size > 0:
            h_loc = mx.array((hot_ids - n_comp).astype(np.uint32), mx.uint32)
            hk, hks = k[0][0][h_loc], k[1][0][h_loc]
            hv, hvs = v[0][0][h_loc], v[1][0][h_loc]
        if cold_ids.size > 0 and hot_ids.size > 0:
            k_sub = (mx.concatenate([ck, hk], axis=0)[None], mx.concatenate([cks, hks], axis=0)[None])
            v_sub = (mx.concatenate([cv, hv], axis=0)[None], mx.concatenate([cvs, hvs], axis=0)[None])
        elif cold_ids.size > 0:
            k_sub = (ck[None], cks[None])
            v_sub = (cv[None], cvs[None])
        else:
            k_sub = (hk[None], hks[None])
            v_sub = (hv[None], hvs[None])
        # `uniq` is sorted, so all cold_ids (< n_comp) precede all hot_ids (>= n_comp) identically!
        k_sub = (
            mx.pad(k_sub[0], [(0, 0), (0, t_q), (0, 0)]),
            mx.pad(k_sub[1], [(0, 0), (0, t_q), (0, 0)]),
        )
        v_sub = (
            mx.pad(v_sub[0], [(0, 0), (0, t_q), (0, 0)]),
            mx.pad(v_sub[1], [(0, 0), (0, t_q), (0, 0)]),
        )
        remapped_np = np.full(sel_np.shape, 0xFFFFFFFF, dtype=np.uint32)
        remapped_np[valid_mask] = inv_valid.astype(np.uint32)
        remapped = mx.array(remapped_np, mx.uint32)
        return metal.sparse_mqa(q, k_sub, v_sub, u, remapped, None)

    def _dsa_post(self, q, k, v, p, state, selected):
        b, t = q.shape[:2]
        y = self._sparse_mqa_layer(q, k, v, p, state, state.position, selected, state.cursor)
        return self.linear(y.reshape(b, t, -1), p + "wo")

    def _dsa(self, x, p, state, mode="full", previous=None, *, force_sparse: bool | None = None):
        b, t, _ = x.shape
        c = self.c
        tree_mask = state.tree_meta["tree_mask"] if state.tree_meta is not None else None
        if force_sparse is not None:
            is_sparse = force_sparse
        elif tree_mask is not None:
            # Ensure >= topk + 1 finite-score ancestors for every tree node before sparse top-K.
            is_sparse = state.position >= c.index_topk
        else:
            is_sparse = state.position + t > c.index_topk
        need_index = mode == "full" and is_sparse
        q, k, v, iq, ikeys, iw = self._dsa_prep(
            x, p, state, mode=mode, need_index=need_index
        )
        if mode == "full":
            if need_index:
                lidx = state.live_idx.get(p) if state.live_idx else None
                if lidx is not None and lidx.n_compressed > 0:
                    indices = lidx.index_topk(
                        iq, ikeys, iw, state.position, c.index_topk, tree_mask=tree_mask
                    )
                else:
                    indices = metal.index_topk(
                        iq,
                        ikeys,
                        iw,
                        state.position,
                        c.index_topk,
                        cursor=state.cursor,
                        tree_mask=tree_mask,
                    )
            else:
                indices = None
        else:
            indices = previous
        width = max(4, state.mixer_chunk)
        selected = None if mode == "off" else indices
        if t <= width or tree_mask is not None:
            y = self._sparse_mqa_layer(
                q,
                k,
                v,
                p,
                state,
                state.position,
                selected,
                state.cursor,
                tree_mask=tree_mask,
            )
        else:
            parts = []
            for start in range(0, t, width):
                end = min(start + width, t)
                rows = None
                if selected is not None and state.position + end > c.index_topk:
                    rows = selected[:, start:end]
                parts.append(
                    self._sparse_mqa_layer(
                        q[:, start:end], k, v, p, state, state.position + start, rows, None
                    )
                )
            y = mx.concatenate(parts, 1)
        return self.linear(y.reshape(b, t, -1), p + "wo"), indices

    def _ffn(self, x, p):
        sp_w2 = self.sparse_w2.get(p + "w2.weight")
        if sp_w2 is not None:
            return fused_clamped_relu2_sparse_q4_zp16(
                self.linear(x, p + "w1"), sp_w2, pre_act_fn=metal.clamped_relu2
            )
        return self.linear(metal.clamped_relu2(self.linear(x, p + "w1")), p + "w2")

    def _gate_logits(self, x, p):
        mat = self.bf12.get(p + "gate.weight")
        if mat is not None:
            if self._bf12_hoisted is not None and (x.size // mat.cols) > 8:
                gk = (id(mat), "f32t")
                w_f32_t = self._bf12_hoisted.get(gk)
                if w_f32_t is None:
                    w_f32_t = mx.contiguous(bf12_exact_dequant(mat).astype(mx.float32).T)
                    mx.eval(w_f32_t)
                    self._bf12_hoisted[gk] = w_f32_t
                return mx.matmul(x.astype(mx.float32), w_f32_t)
            return bf12_exact_matmul(x, mat, out_dtype=mx.float32)
        return metal.plain(x, self.weights[p + "gate.weight"], router=True)

    def _gate(self, x, p):
        c = self.c
        logits = self._gate_logits(x, p)
        return metal.routing(
            logits, self.weights[p + "router_biases"], c.top_k, c.routed_scale
        )

    def _route(self, x, p, i):
        ids, weights = self._gate(x, p)
        if x.size // x.shape[-1] > 8:
            # The shortcut is independent of the mixer. Start the small
            # route readback now; consume it after submitting the mixer.
            mx.async_eval(ids, weights)
            records = (
                self.bank.get_mlx_slab(i)
                if (hasattr(self.bank, "get_mlx_slab") and self.bank.cache is None)
                else self.bank.slabs.get(i)
            )
            jobs = None
        else:
            records, jobs = self.bank.prefetch(i, ids)
        latent = self.linear(x, p + "routed_expert_down_proj")
        return latent, ids, weights, records, jobs

    def _moe(self, x, p, i, route, *, load=None):
        latent, ids, weights, records, jobs = route
        shared = self._ffn(x, p + "shared_experts.")
        # Commit the independent mixer and shared branch before joining I/O.
        if jobs is None or jobs:
            mx.async_eval(shared, latent, weights)
            if jobs:
                self.bank.cache.join()
        return self._routed(p, i, latent, ids, weights, records, load=load), shared

    def _routed_normed(self, p, i, latent, ids, weights, records, *, offsets=False, load=None):
        if records is None and not offsets:
            mixed = self.bank.mixed
            rate = "mixed" if mixed else self.bank.rates[i]
            loader = (
                load
                if load is not None
                else (lambda experts, counts: self.bank.prefill(i, experts, counts))
            )
            value = metal._prefill(
                latent,
                None,
                ids,
                rate,
                self.books if mixed else self.tables.get(rate),
                self.c.expert_hidden,
                True,
                offsets=not mixed,
                load=loader,
                weights=weights,
            )
            return self.norm(value, p + "routed_expert_norm")
        if self.bank.mixed:
            if self.bank.cache is not None:
                src = ids if offsets else records
                if isinstance(src, tuple) and len(src) == 3:
                    records, ids = src, None
                else:
                    blocks, rates = src
                    slab = records if offsets else self.bank.cache.slab
                    records, ids = (slab, blocks, rates), None
            outputs = metal.mixed_moe(
                latent,
                records,
                ids,
                self.books,
                self.c.expert_hidden,
                pairs=self.mixed_pairs,
                fiber128=self.mixed_fiber128,
            )
        else:
            rate = self.bank.rates[i]
            outputs = metal.moe(
                latent,
                records,
                ids,
                rate,
                self.tables.get(rate),
                self.c.expert_hidden,
                pairs=self.pairs.get(rate),
                offsets=offsets,
                fiber128=self.fiber128_rtr2 if rate == "rtr2" else None,
            )
        if (
            latent.shape[-1] == 768
            and latent.dtype == mx.bfloat16
            and outputs.dtype == mx.bfloat16
            and self.c.norm_eps == 1e-5
        ):
            return metal.weighted_sum_rmsnorm(
                outputs, weights, self.weights[p + "routed_expert_norm.weight"]
            )
        value = mx.sum(outputs.astype(mx.float32) * weights[..., None], axis=-2).astype(
            latent.dtype
        )
        return self.norm(value, p + "routed_expert_norm")

    def _routed_normed_slabs(
        self, p, i, latent_box, ids, weights, records, slab_sizes, *, load=None, packed_workspace=None
    ):
        """Run routed MoE prefill releasing `latent` early and returning slab-wise normalized outputs."""
        if records is None:
            mixed = self.bank.mixed
            rate = "mixed" if mixed else self.bank.rates[i]
            loader = (
                load
                if load is not None
                else (lambda experts, counts: self.bank.prefill(i, experts, counts))
            )
            return metal._prefill(
                None,
                None,
                ids,
                rate,
                self.books if mixed else self.tables.get(rate),
                self.c.expert_hidden,
                True,
                offsets=not mixed,
                load=loader,
                weights=weights,
                slab_sizes=slab_sizes,
                norm_w=self.weights[p + "routed_expert_norm.weight"],
                norm_eps=self.c.norm_eps,
                latent_box=latent_box,
                packed_workspace=packed_workspace,
            )
        latent = latent_box[0]
        latent_box[0] = None
        z_full = self._routed_normed(p, i, latent, ids, weights, records, load=load)
        mx.eval(z_full)
        del latent
        z_slabs = []
        pos0 = 0
        for m_len in slab_sizes:
            z_sl = mx.contiguous(z_full[:, pos0 : pos0 + m_len])
            mx.eval(z_sl)
            z_slabs.append(z_sl)
            pos0 += m_len
        del z_full
        return z_slabs

    def _routed(self, p, i, latent, ids, weights, records, *, offsets=False, load=None):
        z = self._routed_normed(
            p, i, latent, ids, weights, records, offsets=offsets, load=load
        )
        return self.linear(z, p + "routed_expert_up_proj")

    def _has_zerosync_live(self, state) -> bool:
        return (
            bool(state.live_kv)
            and not state.live_idx
            and os.environ.get("LAMQ_M5_ZEROSYNC_KV", "1") != "0"
            and all((pref + "gpu_lru_tags") in state.cache for pref in state.live_kv)
        )

    def _live_kv_sig(self, live_kv_ref: dict) -> tuple:
        """Identity + length signature for compiled `live_kv` closures; evicts stale prompt closures."""
        if not live_kv_ref:
            return ()
        sig = tuple((k, id(v), int(v.n_compressed)) for k, v in sorted(live_kv_ref.items()))
        prev = getattr(self, "_active_live_kv_sig", None)
        if prev is not None and prev != sig:
            for gk in [k for k in self.graphs if isinstance(k, tuple) and prev in k]:
                self.graphs.pop(gk, None)
        self._active_live_kv_sig = sig
        return sig

    def _can_compile(self, t, state):
        # Keep compiled decode active across ALL context lengths (1..1M), including
        # zero-sync GPU LRU live-KV for pinned MTP draft and resident decoders!
        end = state.position + t
        if t > 8 or not state.cache:
            return False
        if (self.draft or self.bank.cache is None) and (state.live_kv or state.live_idx):
            if not self._has_zerosync_live(state):
                return False
        state.ensure_capacity(end)
        for k, a in state.cache.items():
            if not k.endswith(_GROWABLE_CACHE_SUFFIXES):
                continue
            n_comp = state._live_offset_for_key(k)
            req = (end - n_comp) if n_comp is not None else end
            if a.shape[1] < req:
                return False
        return True

    def run(
        self,
        x,
        state,
        *,
        mrsp_probs: list[float] | None = None,
        mrsp_tau: float = 0.45,
    ):
        t = x.shape[1]
        if not self.draft and x.shape[0] == 1 and 1 <= t <= 8:
            t_eng = self._get_native_target()
            if t_eng is not None and t_eng.can_run(x, state):
                save = state.journal is not None
                start_pos = int(state.position)
                h, _ = t_eng.step(
                    x,
                    state,
                    save_delta=save,
                    mrsp_probs=mrsp_probs,
                    mrsp_tau=mrsp_tau,
                    score_mode=0,
                )
                if save:
                    state.journal["__native_target__"] = (t_eng, start_pos)
                return h
        if self.bank.cache is not None:
            try:
                if x.shape[0] == 1 and self._can_compile(t, state):
                    return self._stream_layers(
                        x, state, mrsp_probs=mrsp_probs, mrsp_tau=mrsp_tau
                    )
                return self._layers(x, state)
            except BaseException:
                # The mixer can fail between route submission and the I/O join.
                self.bank.cache.abort()
                raise
        if x.shape[0] * t > 8 or not self._can_compile(t, state):
            return self._layers(x, state)
        is_tree = state.tree_meta is not None
        sparse = (
            state.position >= self.c.index_topk
            if is_tree
            else (state.position + t > self.c.index_topk)
        )
        # Dense tree attention (`sparse=False`) slices `k_t[:, :pos + t]` with host `pos_i`;
        # run eagerly when `is_tree and not sparse` (short <= 2K contexts only).
        if is_tree and not sparse:
            return self._layers(x, state)
        # Capacity changes retrace the graph. Within a capacity bucket the
        # only varying scalar is a device cursor used by K/V, indexer, and masking.
        save = state.journal is not None
        live_kv_ref = state.live_kv if self._has_zerosync_live(state) else {}
        live_sig = self._live_kv_sig(live_kv_ref)
        tree_stk = int(state.tree_meta.get("max_stack", 2)) if is_tree else None
        gkey = ("resident_sparse" if sparse else "resident", save, live_sig, tree_stk)
        if gkey not in self.graphs:
            decoder = weakref.proxy(self)
            if tree_stk is not None:
                def walk_tree(embeddings, cache, cursor, parents, child_counts, tree_mask):
                    work = ModelState(
                        0,
                        cache.copy(),
                        {} if save else None,
                        cursor,
                        live_kv=live_kv_ref,
                        tree_meta={
                            "parents": parents,
                            "child_counts": child_counts,
                            "tree_mask": tree_mask,
                            "max_stack": tree_stk,
                        },
                    )
                    h = decoder._layers(embeddings, work, force_sparse=sparse)
                    return h, work.cache, work.journal or {}

                self.graphs[gkey] = mx.compile(walk_tree)
            else:
                def walk(embeddings, cache, cursor):
                    work = ModelState(
                        0,
                        cache.copy(),
                        {} if save else None,
                        cursor,
                        live_kv=live_kv_ref,
                    )
                    h = decoder._layers(embeddings, work, force_sparse=sparse)
                    return h, work.cache, work.journal or {}

                self.graphs[gkey] = mx.compile(walk)
        cursor = mx.array([state.position], mx.uint32)
        c_in = state.cache
        state.cache = {}
        if is_tree:
            tm = state.tree_meta
            h, state.cache, history = self.graphs[gkey](
                x, c_in, cursor, tm["parents"], tm["child_counts"], tm["tree_mask"]
            )
        else:
            h, state.cache, history = self.graphs[gkey](x, c_in, cursor)
        del c_in
        if save:
            state.journal = history
        state.position += t
        return h

    def _shortcut(self, streams, p):
        return self._read_norm(
            streams, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm"
        )

    def _mixer(self, streams, i, kind, ffn, state, indices=None, *, force_sparse: bool | None = None):
        p = f"layers.{i}.attention"
        x = self._branch(streams, p)
        if kind == "M":
            update = self._gdp(x, p + ".", state)
        else:
            update, indices = self._dsa(
                x, p + ".", state, self.c.sharing[i], indices, force_sparse=force_sparse
            )
        streams = self._write(streams, update, p)
        if ffn == "-":
            fp = f"layers.{i + 1}.ffn"
            update = self._ffn(self._branch(streams, fp), fp + ".ffn.")
            streams = self._write(streams, update, fp)
        return streams, indices

    def _combine(self, streams, routed, shared, p):
        update = routed.astype(mx.float32) + shared.astype(mx.float32)
        return self._write(streams, update, p + "ffn")

    def _stream_graph(
        self,
        i,
        kind,
        ffn,
        state,
        *,
        sparse: bool = False,
        next_moe_i: int | None = None,
        next2_moe_i: int | None = None,
        la_only_moe_i: int | None = None,
        is_last: bool = False,
        use_la: bool = False,
        live_dsa: bool = False,
        tree_max_stack: int | None = None,
        split_moe: bool = False,
    ):
        # Trace only this layer's cache entries. Passing the whole decoder
        # state through each graph would cost quadratic Python tree walks.
        p = f"layers.{i}."
        p_next = f"layers.{next_moe_i}." if next_moe_i is not None else None
        p_next2 = f"layers.{next2_moe_i}." if next2_moe_i is not None else None
        p_la_only = f"layers.{la_only_moe_i}." if la_only_moe_i is not None else None
        keys = tuple(k for k in state.cache if k.startswith(p))
        save = state.journal is not None
        decoder = weakref.proxy(self)

        def _la_scores(streams, target_p):
            la_sc = decoder._shortcut(streams, target_p)
            la_lg = decoder._gate_logits(la_sc, target_p)
            return mx.sigmoid(la_lg) + decoder.weights[target_p + "router_biases"].astype(
                mx.float32
            )

        def gate(streams):
            shortcut = decoder._shortcut(streams, p)
            ids, weights = decoder._gate(shortcut, p)
            if use_la and p_next is not None:
                return shortcut, ids, weights, _la_scores(streams, p_next)
            return shortcut, ids, weights

        if split_moe:
            def finish(streams, shared, out_all, inv_perm, weights):
                if (
                    out_all.shape[-1] == 768
                    and out_all.dtype == mx.bfloat16
                    and decoder.c.norm_eps == 1e-5
                ):
                    z = metal.weighted_sum_rmsnorm_perm(
                        out_all,
                        inv_perm,
                        weights,
                        decoder.weights[p + "routed_expert_norm.weight"],
                    )
                else:
                    gathered = mx.take(out_all, inv_perm, axis=0).reshape(
                        *weights.shape, out_all.shape[-1]
                    )
                    val = mx.sum(
                        gathered.astype(mx.float32) * weights[..., None], axis=-2
                    ).astype(out_all.dtype)
                    z = decoder.norm(val, p + "routed_expert_norm")
                routed = decoder.linear(z, p + "routed_expert_up_proj")
                streams = decoder._combine(streams, routed, shared, p)
                if p_next is not None:
                    ns = decoder._shortcut(streams, p_next)
                    nids, nw = decoder._gate(ns, p_next)
                    if use_la and p_next2 is not None:
                        return streams, (ns, nids, nw, _la_scores(streams, p_next2))
                    return streams, (ns, nids, nw)
                if use_la and p_la_only is not None:
                    return streams, (_la_scores(streams, p_la_only),)
                if is_last:
                    return decoder._read_norm(streams, "wide_residual_readout", "norm"), ()
                return streams, ()
        else:
            # A compiled closure over the slab would keep the old arena alive
            # and reuse stale records after a context resize.
            def finish(streams, shared, latent, weights, offsets, slab):
                routed = decoder._routed(
                    p, i, latent, offsets, weights, slab, offsets=True
                )
                streams = decoder._combine(streams, routed, shared, p)
                if p_next is not None:
                    ns = decoder._shortcut(streams, p_next)
                    nids, nw = decoder._gate(ns, p_next)
                    if use_la and p_next2 is not None:
                        return streams, (ns, nids, nw, _la_scores(streams, p_next2))
                    return streams, (ns, nids, nw)
                if use_la and p_la_only is not None:
                    return streams, (_la_scores(streams, p_la_only),)
                if is_last:
                    return decoder._read_norm(streams, "wide_residual_readout", "norm"), ()
                return streams, ()

        if kind == "*" and (live_dsa or (tree_max_stack is not None and not sparse)):
            def post_live(streams, shortcut):
                values = ()
                next_gate = ()
                if ffn == "E":
                    xf = decoder._branch(streams, p + "ffn")
                    shared = decoder._ffn(xf, p + "shared_experts.")
                    latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                    values = (shared, latent)
                elif p_next is not None:
                    ns = decoder._shortcut(streams, p_next)
                    nids, nw = decoder._gate(ns, p_next)
                    if use_la and p_next2 is not None:
                        next_gate = (ns, nids, nw, _la_scores(streams, p_next2))
                    else:
                        next_gate = (ns, nids, nw)
                elif use_la and p_la_only is not None:
                    next_gate = (_la_scores(streams, p_la_only),)
                elif is_last:
                    streams = decoder._read_norm(streams, "wide_residual_readout", "norm")
                return streams, values, next_gate

            return ("dsa_live", keys, mx.compile(gate), mx.compile(post_live), mx.compile(finish))

        if kind == "*" and sparse:
            attn_p = p + "attention."
            live_kv_layer = (
                {attn_p: state.live_kv[attn_p]}
                if (not live_dsa and state.live_kv and attn_p in state.live_kv)
                else {}
            )

            if tree_max_stack is not None:
                def mix_dsa_tree(
                    streams, cache, cursor, shortcut, prev_indices, parents, child_counts, tree_mask
                ):
                    work = ModelState(
                        0,
                        cache.copy(),
                        {} if save else None,
                        cursor,
                        live_kv=live_kv_layer,
                        tree_meta={
                            "parents": parents,
                            "child_counts": child_counts,
                            "tree_mask": tree_mask,
                            "max_stack": tree_max_stack,
                        },
                    )
                    cache.clear()
                    streams, new_indices = decoder._mixer(
                        streams, i, kind, ffn, work, prev_indices, force_sparse=True
                    )
                    values = ()
                    next_gate = ()
                    if ffn == "E":
                        xf = decoder._branch(streams, p + "ffn")
                        shared = decoder._ffn(xf, p + "shared_experts.")
                        latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                        values = (shared, latent)
                    elif p_next is not None:
                        ns = decoder._shortcut(streams, p_next)
                        nids, nw = decoder._gate(ns, p_next)
                        if use_la and p_next2 is not None:
                            next_gate = (ns, nids, nw, _la_scores(streams, p_next2))
                        else:
                            next_gate = (ns, nids, nw)
                    elif use_la and p_la_only is not None:
                        next_gate = (_la_scores(streams, p_la_only),)
                    elif is_last:
                        streams = decoder._read_norm(streams, "wide_residual_readout", "norm")
                    return (
                        streams,
                        work.cache,
                        work.journal or {},
                        values,
                        () if new_indices is None else new_indices,
                        next_gate,
                    )

                return ("dsa_sparse", keys, mx.compile(gate), mx.compile(mix_dsa_tree), mx.compile(finish))

            def mix_dsa(streams, cache, cursor, shortcut, prev_indices):
                work = ModelState(
                    0,
                    cache.copy(),
                    {} if save else None,
                    cursor,
                    live_kv=live_kv_layer,
                )
                cache.clear()
                streams, new_indices = decoder._mixer(
                    streams, i, kind, ffn, work, prev_indices, force_sparse=True
                )
                values = ()
                next_gate = ()
                if ffn == "E":
                    xf = decoder._branch(streams, p + "ffn")
                    shared = decoder._ffn(xf, p + "shared_experts.")
                    latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                    values = (shared, latent)
                elif p_next is not None:
                    ns = decoder._shortcut(streams, p_next)
                    nids, nw = decoder._gate(ns, p_next)
                    if use_la and p_next2 is not None:
                        next_gate = (ns, nids, nw, _la_scores(streams, p_next2))
                    else:
                        next_gate = (ns, nids, nw)
                elif use_la and p_la_only is not None:
                    next_gate = (_la_scores(streams, p_la_only),)
                elif is_last:
                    streams = decoder._read_norm(streams, "wide_residual_readout", "norm")
                return (
                    streams,
                    work.cache,
                    work.journal or {},
                    values,
                    () if new_indices is None else new_indices,
                    next_gate,
                )

            return ("dsa_sparse", keys, mx.compile(gate), mx.compile(mix_dsa), mx.compile(finish))

        if tree_max_stack is not None:
            def mix_tree(streams, cache, cursor, shortcut, parents, child_counts, tree_mask):
                work = ModelState(
                    0,
                    cache.copy(),
                    {} if save else None,
                    cursor,
                    tree_meta={
                        "parents": parents,
                        "child_counts": child_counts,
                        "tree_mask": tree_mask,
                        "max_stack": tree_max_stack,
                    },
                )
                cache.clear()
                streams, _ = decoder._mixer(streams, i, kind, ffn, work, force_sparse=False)
                values = ()
                next_gate = ()
                if ffn == "E":
                    x = decoder._branch(streams, p + "ffn")
                    shared = decoder._ffn(x, p + "shared_experts.")
                    latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                    values = (shared, latent)
                elif p_next is not None:
                    ns = decoder._shortcut(streams, p_next)
                    nids, nw = decoder._gate(ns, p_next)
                    if use_la and p_next2 is not None:
                        next_gate = (ns, nids, nw, _la_scores(streams, p_next2))
                    else:
                        next_gate = (ns, nids, nw)
                elif use_la and p_la_only is not None:
                    next_gate = (_la_scores(streams, p_la_only),)
                elif is_last:
                    streams = decoder._read_norm(streams, "wide_residual_readout", "norm")
                return streams, work.cache, work.journal or {}, values, next_gate

            return ("std", keys, mx.compile(gate), mx.compile(mix_tree), mx.compile(finish))

        def mix(streams, cache, cursor, shortcut):
            work = ModelState(0, cache.copy(), {} if save else None, cursor)
            cache.clear()
            streams, _ = decoder._mixer(streams, i, kind, ffn, work, force_sparse=False)
            values = ()
            next_gate = ()
            if ffn == "E":
                x = decoder._branch(streams, p + "ffn")
                shared = decoder._ffn(x, p + "shared_experts.")
                latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                values = (shared, latent)
            elif p_next is not None:
                ns = decoder._shortcut(streams, p_next)
                nids, nw = decoder._gate(ns, p_next)
                if use_la and p_next2 is not None:
                    next_gate = (ns, nids, nw, _la_scores(streams, p_next2))
                else:
                    next_gate = (ns, nids, nw)
            elif use_la and p_la_only is not None:
                next_gate = (_la_scores(streams, p_la_only),)
            elif is_last:
                streams = decoder._read_norm(streams, "wide_residual_readout", "norm")
            return streams, work.cache, work.journal or {}, values, next_gate

        return ("std", keys, mx.compile(gate), mx.compile(mix), mx.compile(finish))

    def _stream_layers(
        self,
        x,
        state,
        *,
        mrsp_probs: list[float] | None = None,
        mrsp_tau: float = 0.45,
    ):
        c = self.c
        save = state.journal is not None
        is_tree = state.tree_meta is not None
        tree_stk = int(state.tree_meta.get("max_stack", 2)) if is_tree else None
        sparse = (
            state.position >= c.index_topk
            if is_tree
            else (state.position + x.shape[1] > c.index_topk)
        )
        cache_arena = self.bank.cache
        want_la = (
            cache_arena is not None
            and self.bank.mixed
            and cache_arena.slots is None
            and cache_arena.capacity <= 18_000_000_000
            and os.environ.get("LAMQ_M5_LOOKAHEAD", "1") != "0"
        )
        ring = cache_arena.get_lookahead_ring(n_slots=56, bank=self.bank) if want_la else None
        use_la = ring is not None
        if use_la and hasattr(ring, "predictor") and ring.predictor is None:
            if not self._la_predictor_built:
                self._la_predictor_built = True
                from .lookahead import OnlineLookaheadPredictor

                self._la_predictor = OnlineLookaheadPredictor.from_decoder(self)
            ring.predictor = self._la_predictor
        has_live_eager = bool(state.live_idx) or (
            bool(state.live_kv)
            and (
                os.environ.get("LAMQ_M5_ZEROSYNC_KV", "1") == "0"
                or any((pref + "gpu_lru_tags") not in state.cache for pref in state.live_kv)
            )
        )
        has_live_zerosync = bool(state.live_kv) and not has_live_eager
        use_split = (
            ring is not None
            and hasattr(ring, "resolve_layer_split")
            and self.bank.mixed
            and self.mixed_fiber128 is not None
            and c.latent == 768
            and c.expert_hidden == 4096
            and x.dtype == mx.bfloat16
            and 1 <= x.shape[1] <= 12
            and x.shape[1] * c.top_k <= 255
            and os.environ.get("LAMQ_M5_FAST_MIXED", "1") != "0"
            and os.environ.get("LAMQ_M5_FIBER128", "1") != "0"
            and os.environ.get("LAMQ_M5_SPLIT_MOE", "1") != "0"
        )
        gbase = "stream_la" if use_la else "stream"
        if use_split:
            gbase += "_sp"
        live_sig = ()
        if has_live_eager:
            gbase += "_live"
        elif has_live_zerosync:
            live_sig = self._live_kv_sig(state.live_kv)
            gbase += "_zkv"
        gkey = (gbase, save, sparse, tree_stk, live_sig)
        gdp_base = "stream_gdp_la" if use_la else "stream_gdp"
        if use_split:
            gdp_base += "_sp"
        gdp_key = (gdp_base, save, tree_stk)
        if gkey not in self.graphs:
            blocks = c.blocks
            n_blocks = len(blocks)
            mmap_set = getattr(self.bank, "mmap_slabs", ())
            next_moes = [
                blocks[idx + 1][0] if (idx + 1 < n_blocks and blocks[idx + 1][2] == "E") else None
                for idx in range(n_blocks)
            ]
            next2_moes = [
                blocks[idx + 2][0]
                if (
                    idx + 2 < n_blocks
                    and blocks[idx + 1][2] == "E"
                    and blocks[idx + 2][2] == "E"
                    and blocks[idx + 2][0] not in mmap_set
                )
                else None
                for idx in range(n_blocks)
            ]
            # Unblind ALL arena-backed `*E` DSA+MoE layers by emitting k=+1
            # lookahead scores across the preceding GDP-only `M*` block.
            la_only_moes = [
                blocks[idx + 2][0]
                if (
                    use_la
                    and idx + 2 < n_blocks
                    and blocks[idx + 1][2] == "*"
                    and blocks[idx + 2][2] == "E"
                    and blocks[idx + 2][0] not in mmap_set
                )
                else None
                for idx in range(n_blocks)
            ]
            # Share compiled GDP graphs across sparse=False/True so crossing 2K doesn't recompile 32 GDP layers.
            base_gdp = self.graphs.get(gdp_key)
            if base_gdp is None:
                base_gdp = {
                    i: self._stream_graph(
                        i,
                        kind,
                        ffn,
                        state,
                        sparse=False,
                        next_moe_i=next_moes[idx],
                        next2_moe_i=next2_moes[idx],
                        la_only_moe_i=la_only_moes[idx],
                        is_last=(idx == n_blocks - 1),
                        use_la=use_la,
                        tree_max_stack=tree_stk,
                        split_moe=use_split,
                    )
                    for idx, (i, kind, ffn) in enumerate(blocks)
                    if kind == "M"
                }
                self.graphs[gdp_key] = base_gdp
            plan = []
            for idx, (i, kind, ffn) in enumerate(blocks):
                entry = (
                    base_gdp[i]
                    if kind == "M"
                    else self._stream_graph(
                        i,
                        kind,
                        ffn,
                        state,
                        sparse=sparse,
                        next_moe_i=next_moes[idx],
                        next2_moe_i=next2_moes[idx],
                        la_only_moe_i=la_only_moes[idx],
                        is_last=(idx == n_blocks - 1),
                        use_la=use_la,
                        live_dsa=has_live_eager,
                        tree_max_stack=tree_stk,
                        split_moe=use_split,
                    )
                )
                plan.append((i, ffn, next_moes[idx], la_only_moes[idx], *entry))
            self.graphs[gkey] = plan
        cursor = mx.array([state.position], mx.uint32)
        tree_args = (
            (
                state.tree_meta["parents"],
                state.tree_meta["child_counts"],
                state.tree_meta["tree_mask"],
            )
            if is_tree
            else ()
        )
        streams = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], c.streams, c.dim))
        indices = ()
        pending_gate = ()
        pending_la_only = None
        cur_mrsp = (
            list(mrsp_probs)
            if (
                not is_tree
                and mrsp_probs is not None
                and save
                and ring is not None
                and hasattr(ring, "check_absent")
                and x.shape[1] >= 3
                and len(mrsp_probs) == x.shape[1]
                and os.environ.get("LAMQ_M5_MRSP", "1") != "0"
            )
            else None
        )
        mrsp_tail_misses = 0
        for i, ffn, next_moe_i, la_only_i, tag, keys, gate, stage1, finish in self.graphs[gkey]:
            shortcut = ()
            la_scores = None
            ids_np = None
            if ffn == "E":
                if pending_gate:
                    if len(pending_gate) == 4:
                        shortcut, ids, weights, la_scores = pending_gate
                    else:
                        shortcut, ids, weights = pending_gate
                    pending_gate = ()
                else:
                    g_out = gate(streams)
                    if len(g_out) == 4:
                        shortcut, ids, weights, la_scores = g_out
                        mx.async_eval(ids, la_scores)
                    else:
                        shortcut, ids, weights = g_out
                        mx.async_eval(ids)
            pre_resolved = None
            mmap_set = getattr(self.bank, "mmap_slabs", ())
            if tag == "dsa_live":
                # Pre-mixer NVMe dispatch: `ids` are already ready, so overlap MoE SSD pread
                # with the arena-backed DSA+MoE layers' live-KV + indexer compute!
                if ffn == "E" and ring is not None and i not in mmap_set:
                    ids_np = np.asarray(ids)
                    if cur_mrsp is not None and i in (5, 7, 9) and ids_np.shape[1] >= 3:
                        prev_set = set(ids_np[0, :-1].reshape(-1).tolist())
                        tail_only = np.array(
                            [e for e in ids_np[0, -1].tolist() if e not in prev_set],
                            dtype=np.int32,
                        )
                        if tail_only.size > 0:
                            mrsp_tail_misses += int(np.sum(ring.check_absent(i, tail_only)))
                        p_tail = cur_mrsp[-1]
                        if (
                            (i == 5 and mrsp_tail_misses >= 7 and p_tail < 0.65)
                            or (
                                i == 9
                                and mrsp_tail_misses >= 16
                                and p_tail < min(0.85, mrsp_tau * 1.45)
                            )
                        ):
                            t_new = ids_np.shape[1] - 1
                            ids_np = ids_np[:, :t_new]
                            streams = streams[:, :t_new]
                            weights = weights[:, :t_new]
                            shortcut = shortcut[:, :t_new]
                            if la_scores is not None:
                                la_scores = la_scores[:, :t_new]
                            if not isinstance(indices, tuple):
                                indices = indices[:, :t_new]
                            cur_mrsp = cur_mrsp[:t_new]
                            mrsp_tail_misses = 0
                    if use_split:
                        pre_resolved = ring.resolve_layer_split(
                            i, self.bank, ids_np, top_k=c.top_k
                        )
                    else:
                        pre_resolved = ring.resolve_layer(i, self.bank, ids_np)
                prev_idx = None if isinstance(indices, tuple) else indices
                streams, new_idx = self._mixer(
                    streams, i, "*", ffn, state, prev_idx, force_sparse=sparse
                )
                indices = () if new_idx is None else new_idx
                streams, values, next_gate = stage1(streams, shortcut)
            else:
                cache = {k: state.cache.pop(k) for k in keys}
                if tag == "dsa_sparse":
                    streams, updates, history, values, indices, next_gate = stage1(
                        streams, cache, cursor, shortcut, indices, *tree_args
                    )
                else:
                    streams, updates, history, values, next_gate = stage1(
                        streams, cache, cursor, shortcut, *tree_args
                    )
                del cache
                state.cache.update(updates)
                del updates
                if save and history:
                    state.journal.update(history)
                    del history
            if ffn == "E":
                if i in mmap_set:
                    if use_split:
                        shared, latent = values
                        mx.async_eval(streams, shared, weights, latent)
                        ids_np = np.asarray(ids)
                        slab_tmp, blk_mx, rt_mx = self.bank.gather_mmap_mixed(i, ids_np)
                        out_all = metal.mixed_moe(
                            latent,
                            (slab_tmp, blk_mx, rt_mx),
                            None,
                            self.books,
                            c.expert_hidden,
                            pairs=self.mixed_pairs,
                            fiber128=self.mixed_fiber128,
                        ).reshape(-1, c.latent)
                        inv_perm_mx = mx.arange(out_all.shape[0], dtype=mx.uint32)
                        if (
                            la_scores is not None
                            and ring is not None
                            and next_moe_i is not None
                            and next_moe_i not in mmap_set
                            and not getattr(ring, "la_throttled", False)
                        ):
                            ring.submit_lookahead(
                                next_moe_i,
                                self.bank,
                                np.asarray(la_scores).reshape(-1, c.experts),
                            )
                        streams, pg = finish(streams, shared, out_all, inv_perm_mx, weights)
                    else:
                        mx.async_eval(streams, values, weights)
                        ids_np = np.asarray(ids)
                        offsets = self.bank.gather_mmap_mixed(i, ids_np)
                        if (
                            la_scores is not None
                            and ring is not None
                            and next_moe_i is not None
                            and next_moe_i not in mmap_set
                            and not getattr(ring, "la_throttled", False)
                        ):
                            ring.submit_lookahead(
                                next_moe_i,
                                self.bank,
                                np.asarray(la_scores).reshape(-1, c.experts),
                            )
                        streams, pg = finish(streams, *values, weights, offsets, cache_arena.slab)
                elif use_split:
                    shared, latent = values
                    z1 = metal.mixed_moe_rotate_input(latent)
                    mx.async_eval(streams, shared, weights, z1)
                    if pre_resolved is not None:
                        split_pack, n_crit = pre_resolved
                    else:
                        ids_np = np.asarray(ids)
                        # Mid-Flight Routing-Aware Speculative Pruning (MRSP, Track 4 Section 6):
                        # Drop cold-bomb tail tokens at L5/L9 BEFORE submitting their SSD reads!
                        if cur_mrsp is not None and i in (5, 7, 9) and ids_np.shape[1] >= 3:
                            prev_set = set(ids_np[0, :-1].reshape(-1).tolist())
                            tail_only = np.array(
                                [e for e in ids_np[0, -1].tolist() if e not in prev_set],
                                dtype=np.int32,
                            )
                            if tail_only.size > 0:
                                mrsp_tail_misses += int(
                                    np.sum(ring.check_absent(i, tail_only))
                                )
                            p_tail = cur_mrsp[-1]
                            if (
                                (i == 5 and mrsp_tail_misses >= 7 and p_tail < 0.65)
                                or (
                                    i == 9
                                    and mrsp_tail_misses >= 16
                                    and p_tail < min(0.85, mrsp_tau * 1.45)
                                )
                            ):
                                t_new = ids_np.shape[1] - 1
                                ids_np = ids_np[:, :t_new]
                                streams = streams[:, :t_new]
                                weights = weights[:, :t_new]
                                shared = shared[:, :t_new]
                                z1 = mx.contiguous(z1[:, :t_new])
                                if la_scores is not None:
                                    la_scores = la_scores[:, :t_new]
                                if not isinstance(indices, tuple):
                                    indices = indices[:, :t_new]
                                cur_mrsp = cur_mrsp[:t_new]
                                mrsp_tail_misses = 0
                        split_pack, n_crit = ring.resolve_layer_split(
                            i, self.bank, ids_np, top_k=c.top_k
                        )
                    ready, pend, inv_perm_mx, max_m = split_pack
                    out_ready = None
                    if ready is not None:
                        out_ready = metal.mixed_moe_run_split_group(
                            z1,
                            self.bank.cache.slab,
                            ready,
                            self.books,
                            c.expert_hidden,
                            top=c.top_k,
                            max_m=max_m,
                            fiber128=self.mixed_fiber128,
                        )
                        if pend is not None:
                            # Overlap Pass A (all resident + already-done LA experts) on GPU
                            # while waiting for P0 cold NVMe pread jobs in `join_layer`!
                            mx.async_eval(out_ready)
                    prepared_la = False
                    if (
                        la_scores is not None
                        and next_moe_i is not None
                        and not getattr(ring, "la_throttled", False)
                        and getattr(ring, "_c_pred_active", False)
                    ):
                        # Overlap C11 lookahead ranking (<8 us) DURING P0 I/O wait!
                        ring.prepare_lookahead(
                            next_moe_i,
                            np.asarray(la_scores).reshape(-1, c.experts),
                            is_dsa_target=False,
                        )
                        prepared_la = True
                    ring.join_layer(n_crit)
                    if prepared_la:
                        ring.commit_lookahead(next_moe_i)
                    elif (
                        la_scores is not None
                        and next_moe_i is not None
                        and not getattr(ring, "la_throttled", False)
                    ):
                        ring.submit_lookahead(
                            next_moe_i,
                            self.bank,
                            np.asarray(la_scores).reshape(-1, c.experts),
                        )
                    if pend is not None:
                        out_pend = metal.mixed_moe_run_split_group(
                            z1,
                            self.bank.cache.slab,
                            pend,
                            self.books,
                            c.expert_hidden,
                            top=c.top_k,
                            max_m=max_m,
                            fiber128=self.mixed_fiber128,
                        )
                        out_all = (
                            mx.concatenate([out_ready, out_pend], axis=0)
                            if out_ready is not None
                            else out_pend
                        )
                    else:
                        out_all = out_ready
                    streams, pg = finish(streams, shared, out_all, inv_perm_mx, weights)
                else:
                    mx.async_eval(streams, values, weights)
                    if ring is not None:
                        if pre_resolved is not None:
                            offsets, la_futs, fb_jobs = pre_resolved
                        else:
                            ids_np = np.asarray(ids)
                            # Mid-Flight Routing-Aware Speculative Pruning (MRSP, Track 4 Section 6):
                            # Drop cold-bomb tail tokens at L5/L9 BEFORE submitting their SSD reads!
                            if cur_mrsp is not None and i in (5, 7, 9) and ids_np.shape[1] >= 3:
                                prev_set = set(ids_np[0, :-1].reshape(-1).tolist())
                                tail_only = np.array(
                                    [e for e in ids_np[0, -1].tolist() if e not in prev_set],
                                    dtype=np.int32,
                                )
                                if tail_only.size > 0:
                                    mrsp_tail_misses += int(
                                        np.sum(ring.check_absent(i, tail_only))
                                    )
                                p_tail = cur_mrsp[-1]
                                if (
                                    (i == 5 and mrsp_tail_misses >= 7 and p_tail < 0.65)
                                    or (
                                        i == 9
                                        and mrsp_tail_misses >= 16
                                        and p_tail < min(0.85, mrsp_tau * 1.45)
                                    )
                                ):
                                    t_new = ids_np.shape[1] - 1
                                    ids_np = ids_np[:, :t_new]
                                    streams = streams[:, :t_new]
                                    weights = weights[:, :t_new]
                                    values = tuple(v[:, :t_new] for v in values)
                                    if la_scores is not None:
                                        la_scores = la_scores[:, :t_new]
                                    if not isinstance(indices, tuple):
                                        indices = indices[:, :t_new]
                                    cur_mrsp = cur_mrsp[:t_new]
                                    mrsp_tail_misses = 0
                            offsets, la_futs, fb_jobs = ring.resolve_layer(
                                i, self.bank, ids_np
                            )
                        # Post-Join Barrier Gating: finish P0 fallback reads before submitting P1 LA
                        # so speculative reads never steal USB bandwidth from the critical path.
                        ring.join_layer(la_futs, fb_jobs)
                        if (
                            la_scores is not None
                            and next_moe_i is not None
                            and not getattr(ring, "la_throttled", False)
                        ):
                            ring.submit_lookahead(
                                next_moe_i,
                                self.bank,
                                np.asarray(la_scores).reshape(-1, c.experts),
                            )
                    else:
                        offsets, jobs = self.bank.prefetch(i, ids, offsets=True)
                        if jobs:
                            self.bank.cache.join()
                    streams, pg = finish(streams, *values, weights, offsets, cache_arena.slab)
                if pg:
                    if len(pg) == 1:
                        pending_la_only = (la_only_i, pg[0])
                        mx.async_eval(pg[0])
                    else:
                        pending_gate = pg
                        if len(pending_gate) == 4:
                            mx.async_eval(pending_gate[1], pending_gate[3])
                        else:
                            mx.async_eval(pending_gate[1])
            elif next_gate:
                if len(next_gate) == 1:
                    pending_la_only = (la_only_i, next_gate[0])
                    mx.async_eval(next_gate[0])
                else:
                    pending_gate = next_gate
                    if len(pending_gate) == 4:
                        mx.async_eval(pending_gate[1], pending_gate[3])
                    else:
                        mx.async_eval(pending_gate[1])
                    # Inside M* block (L4,11,20,29,38,47,56,63): while M* GDP + *E DSA execute
                    # on GPU, submit calibrated P1 lookahead for the upcoming `*E` DSA+MoE layer!
                    if pending_la_only is not None and ring is not None:
                        la_lyr, la_arr = pending_la_only
                        pending_la_only = None
                        if la_lyr is not None and not getattr(ring, "la_throttled", False):
                            ring.submit_lookahead(
                                la_lyr,
                                self.bank,
                                np.asarray(la_arr).reshape(-1, c.experts),
                                is_dsa_target=True,
                            )
        state.position += streams.shape[1]
        return streams

    def run_pebble(
        self,
        t,
        state,
        *,
        x=None,
        embed_slab=None,
        on_readout_slab=None,
        last_only=False,
        is_final_window: bool = True,
    ):
        """Pebble-optimal chunked-slab eager prefill for single-request `B = 1`."""
        if self.bank.cache is not None:
            try:
                return self._layers_pebble(
                    t,
                    state,
                    x=x,
                    embed_slab=embed_slab,
                    on_readout_slab=on_readout_slab,
                    last_only=last_only,
                    is_final_window=is_final_window,
                )
            except BaseException:
                self.bank.cache.abort()
                raise
        return self._layers_pebble(
            t,
            state,
            x=x,
            embed_slab=embed_slab,
            on_readout_slab=on_readout_slab,
            last_only=last_only,
            is_final_window=is_final_window,
        )

    def _layers_pebble(
        self,
        t,
        state,
        *,
        x=None,
        embed_slab=None,
        on_readout_slab=None,
        last_only=False,
        is_final_window: bool = True,
    ):
        c = self.c
        base = state.position
        from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

        total_ram = apple_silicon_memory_bytes()
        low_ram = total_ram <= HIGH_RAM_BYTES
        prev_mixer_chunk = state.mixer_chunk
        slab_env = os.environ.get("LAMQ_M5_SLAB_M", "").strip()
        if slab_env.isdigit() and int(slab_env) >= 4:
            slab_m = int(slab_env)
        else:
            slab_m = max(4, min(state.mixer_chunk, 512))
        if slab_m > state.mixer_chunk:
            state.mixer_chunk = slab_m
        slab_ranges = [(s0, min(s0 + slab_m, t)) for s0 in range(0, t, slab_m)]
        slab_sizes = [e - s for s, e in slab_ranges]
        n_slabs = len(slab_ranges)
        slabs: list[mx.array | None] = [None] * n_slabs

        pipe_depth = 2 if os.environ.get("LAMQ_M5_PEBBLE_DEPTH", "2") == "2" else 1
        stream_prefill = t > 8 and self.bank.cache is not None
        cl_bytes, n_bufs, fb_bufs = prefill_buffer_limits(
            base + t, getattr(self.bank.cache, "_last_prompt_len", 0), total_ram
        )
        prefill_limit = (32 << 20) if low_ram else (64 << 20)
        prefill_bufs = None
        prefill_ring = None
        release_bufs = None
        if stream_prefill:
            max_rec = max(
                max(s) if isinstance(s, tuple) else s for s in self.bank.sizes.values()
            )
            page_bytes = self.bank.cache.width * 4 if self.bank.cache.width else 0
            if low_ram and page_bytes >= (24 << 20) and prefill_limit > page_bytes:
                prefill_limit = page_bytes
            prefill_limit = max(prefill_limit, max_rec)
            nb_env = os.environ.get("LAMQ_M5_PREFILL_BUFS", "").strip()
            if nb_env.isdigit() and int(nb_env) >= 2:
                n_bufs = int(nb_env)

        has_shared_idx = any(s == "share" for s in c.sharing)
        indices = [None] * n_slabs
        active_cleanup = None
        eager_next = None
        use_eager = (
            stream_prefill
            and t >= 2048
            and os.environ.get("LAMQ_M5_EAGER_PREFILL", "1") != "0"
        )
        blocks = c.blocks
        n_blocks = len(blocks)
        next_moe_layer = [None] * n_blocks
        _nxt_m = None
        for _bi in range(n_blocks - 1, -1, -1):
            next_moe_layer[_bi] = _nxt_m
            if blocks[_bi][2] == "E":
                _nxt_m = blocks[_bi][0]
        first_moe_layer = _nxt_m
        next_route = None
        packed_workspace = None

        def get_slab(j: int) -> mx.array:
            if slabs[j] is None:
                s0, s1 = slab_ranges[j]
                xj = embed_slab(s0, s1) if embed_slab is not None else x[:, s0:s1]
                return mx.contiguous(
                    mx.broadcast_to(xj[..., None, :], (*xj.shape[:-1], c.streams, c.dim))
                )
            arr = slabs[j]
            slabs[j] = None
            return arr

        prev_cache_limit = None
        self._bf12_hoisted = {}
        try:
            if low_ram and mx.default_device() == mx.gpu:
                prev_cache_limit = mx.set_cache_limit(cl_bytes)
            if stream_prefill:
                prefill_bufs, release_bufs = self.bank.cache.borrow_prefill_bufs(
                    prefill_limit, n_bufs=n_bufs, allow_borrow=True, fallback_bufs=fb_bufs
                )
                prefill_ring = _PrefillRing(prefill_bufs)
            if use_eager and first_moe_layer is not None and self.bank.slabs.get(first_moe_layer) is None:
                ebind, eclean = self.bank.start_prefill_eager(
                    first_moe_layer,
                    prefill_bufs,
                    prefill_limit,
                    is_final_window=is_final_window,
                    ring=prefill_ring,
                )
                eager_next = (first_moe_layer, ebind, eclean)
            for b_idx, (i, kind, ffn) in enumerate(blocks):
                p = f"layers.{i}."
                p_attn = f"layers.{i}.attention"
                nxt_is_moe = (b_idx + 1 < n_blocks) and (blocks[b_idx + 1][2] == "E")
                nxt_p = f"layers.{blocks[b_idx + 1][0]}." if nxt_is_moe else None
                nm_i = next_moe_layer[b_idx]

                route = None
                load_gen = None
                if ffn == "E":
                    if next_route is None:
                        lat_p, id_p, wt_p = [], [], []
                        for j in range(n_slabs):
                            sj = get_slab(j)
                            sc = self._shortcut(sj, p)
                            gi, gw = self._gate(sc, p)
                            lat_j = self.linear(sc, p + "routed_expert_down_proj")
                            mx.eval(sj, lat_j, gi, gw)
                            slabs[j] = sj
                            lat_p.append(lat_j)
                            id_p.append(gi)
                            wt_p.append(gw)
                        route = (
                            mx.concatenate(lat_p, 1),
                            mx.concatenate(id_p, 1),
                            mx.concatenate(wt_p, 1),
                            self.bank.slabs.get(i),
                            None,
                        )
                        del lat_p, id_p, wt_p
                        mx.eval(route[0], route[1], route[2])
                    else:
                        route = next_route
                        next_route = None
                    if stream_prefill and route[3] is None:
                        if eager_next is not None and eager_next[0] == i:
                            _, ebind, active_cleanup = eager_next
                            eager_next = None
                            load_gen = ebind(route[1])
                            # Pre-register next MoE layer onto the FIFO ring right now so the
                            # instant layer `i` finishes submitting its last batch, every buffer
                            # freed by layer `i`'s GPU execution immediately streams layer `nm_i`!
                            if (
                                use_eager
                                and prefill_ring is not None
                                and nm_i is not None
                                and self.bank.slabs.get(nm_i) is None
                            ):
                                eb, ec = self.bank.start_prefill_eager(
                                    nm_i,
                                    prefill_bufs,
                                    prefill_limit,
                                    is_final_window=is_final_window,
                                    ring=prefill_ring,
                                )
                                eager_next = (nm_i, eb, ec)
                        else:
                            if eager_next is not None:
                                eager_next[2]()
                                eager_next = None
                            load_gen, active_cleanup = self.bank.start_prefill(
                                i,
                                route[1],
                                prefill_bufs,
                                prefill_limit,
                                is_final_window=is_final_window,
                            )

                fuse_next_in_mixer = (ffn != "E") and nxt_is_moe
                if fuse_next_in_mixer:
                    nxt_lat_p, nxt_id_p, nxt_wt_p = [], [], []

                if kind == "M":
                    layer_cache_keys = (p_attn + ".window", p_attn + ".")
                else:
                    layer_cache_keys = (
                        p_attn + ".k",
                        p_attn + ".k.scale",
                        p_attn + ".v",
                        p_attn + ".v.scale",
                        p_attn + ".indexer.",
                        p_attn + ".indexer..scale",
                    )

                prev_eval = None
                for j, (start, end) in enumerate(slab_ranges):
                    state.position = base + start
                    sj = get_slab(j)
                    x_mix = self._branch(sj, p_attn)
                    if kind == "M":
                        upd = self._gdp(x_mix, p_attn + ".", state)
                    else:
                        upd, idx_out = self._dsa(
                            x_mix, p_attn + ".", state, c.sharing[i], indices[j]
                        )
                        indices[j] = idx_out if has_shared_idx else None
                    del x_mix
                    c_vals = tuple(
                        state.cache[ck] for ck in layer_cache_keys if ck in state.cache
                    )

                    if ffn == "-":
                        fp = f"layers.{i + 1}.ffn"
                        sj, x_ffn = self._write_read_norm(
                            sj, upd, p_attn, fp + "_connection.reader", fp + "_norm"
                        )
                        del upd
                        upd_f = self._ffn(x_ffn, fp + ".ffn.")
                        del x_ffn
                        if fuse_next_in_mixer:
                            sj, sc_nxt = self._write_read_norm(
                                sj,
                                upd_f,
                                fp,
                                nxt_p + "shortcut_moe_reader",
                                nxt_p + "shortcut_moe_pre_norm",
                            )
                            del upd_f
                            gi, gw = self._gate(sc_nxt, nxt_p)
                            lat_j = self.linear(sc_nxt, nxt_p + "routed_expert_down_proj")
                            del sc_nxt
                            cur_eval = (sj, lat_j, gi, gw, *c_vals)
                            nxt_lat_p.append(lat_j)
                            nxt_id_p.append(gi)
                            nxt_wt_p.append(gw)
                        else:
                            sj = self._write(sj, upd_f, fp)
                            del upd_f
                            cur_eval = (sj, *c_vals)
                    elif fuse_next_in_mixer:
                        sj, sc_nxt = self._write_read_norm(
                            sj,
                            upd,
                            p_attn,
                            nxt_p + "shortcut_moe_reader",
                            nxt_p + "shortcut_moe_pre_norm",
                        )
                        del upd
                        gi, gw = self._gate(sc_nxt, nxt_p)
                        lat_j = self.linear(sc_nxt, nxt_p + "routed_expert_down_proj")
                        del sc_nxt
                        cur_eval = (sj, lat_j, gi, gw, *c_vals)
                        nxt_lat_p.append(lat_j)
                        nxt_id_p.append(gi)
                        nxt_wt_p.append(gw)
                    else:
                        sj = self._write(sj, upd, p_attn)
                        del upd
                        cur_eval = (sj, *c_vals)

                    if pipe_depth == 1:
                        mx.eval(*cur_eval)
                    else:
                        mx.async_eval(*cur_eval)
                        if prev_eval is not None:
                            mx.eval(*prev_eval)
                        prev_eval = cur_eval
                    slabs[j] = sj
                    del sj
                if prev_eval is not None:
                    mx.eval(*prev_eval)
                    prev_eval = None
                self._bf12_hoisted.clear()
                if b_idx == 0 and x is not None:
                    x = None

                if fuse_next_in_mixer:
                    next_route = (
                        mx.concatenate(nxt_lat_p, 1),
                        mx.concatenate(nxt_id_p, 1),
                        mx.concatenate(nxt_wt_p, 1),
                        self.bank.slabs.get(blocks[b_idx + 1][0]),
                        None,
                    )
                    del nxt_lat_p, nxt_id_p, nxt_wt_p
                    mx.eval(next_route[0], next_route[1], next_route[2])

                if ffn == "E":
                    try:
                        latent, r_ids, r_wts, r_rec, r_jobs = route
                        route = None
                        if r_jobs:
                            self.bank.cache.join()
                        if packed_workspace is None and r_rec is None and self.bank.mixed:
                            _, direct = prefill_packing(
                                t, c.top_k, c.latent, c.expert_hidden, c.norm_eps,
                                bf16=latent.dtype == mx.bfloat16,
                                mpp=metal.mpp_enabled(),
                                total_ram=total_ram,
                            )
                            if direct:
                                packed_workspace = mx.empty((t * c.top_k, c.latent), mx.bfloat16)
                        lbox = [latent]
                        del latent
                        z_slabs = self._routed_normed_slabs(
                            p, i, lbox, r_ids, r_wts, r_rec, slab_sizes,
                            load=load_gen, packed_workspace=packed_workspace,
                        )
                        # The last gather has completed. Release its workspace
                        # before the readout allocates the MTP KV and indexer.
                        if nm_i is None:
                            packed_workspace = None
                        del r_ids, r_wts
                    finally:
                        if active_cleanup is not None:
                            active_cleanup()
                            active_cleanup = None

                    if (
                        use_eager
                        and nm_i is not None
                        and eager_next is None
                        and self.bank.slabs.get(nm_i) is None
                    ):
                        ebind, eclean = self.bank.start_prefill_eager(
                            nm_i,
                            prefill_bufs,
                            prefill_limit,
                            is_final_window=is_final_window,
                            ring=prefill_ring,
                        )
                        eager_next = (nm_i, ebind, eclean)

                    if nxt_is_moe:
                        nxt_lat_p, nxt_id_p, nxt_wt_p = [], [], []

                    final_block = (b_idx == n_blocks - 1) and (not nxt_is_moe)
                    fuse_final_ro = final_block and (on_readout_slab is not None)
                    fuse_final_last = final_block and (on_readout_slab is None) and last_only
                    if fuse_final_ro or fuse_final_last:
                        fused_final_h = None

                    prev_c = None
                    for j in range(n_slabs):
                        if fuse_final_last and j < n_slabs - 1:
                            slabs[j] = None
                            z_slabs[j] = None
                            continue
                        sj = get_slab(j)
                        zj = z_slabs[j]
                        z_slabs[j] = None
                        if fuse_final_last:
                            sj = sj[:, -1:]
                            zj = zj[:, -1:]
                        sh_j = self._ffn(
                            self._branch(sj, p + "ffn"), p + "shared_experts."
                        )
                        rt_j = self.linear(zj, p + "routed_expert_up_proj")
                        del zj
                        if nxt_is_moe:
                            sj, sc_nxt = self._combine_write_read_norm(
                                sj,
                                rt_j,
                                sh_j,
                                p,
                                nxt_p + "shortcut_moe_reader",
                                nxt_p + "shortcut_moe_pre_norm",
                            )
                            del rt_j, sh_j
                            gi, gw = self._gate(sc_nxt, nxt_p)
                            lat_j = self.linear(sc_nxt, nxt_p + "routed_expert_down_proj")
                            del sc_nxt
                            cur_c = (sj, lat_j, gi, gw)
                            nxt_lat_p.append(lat_j)
                            nxt_id_p.append(gi)
                            nxt_wt_p.append(gw)
                        elif fuse_final_ro:
                            _, hj = self._combine_write_read_norm(
                                sj,
                                rt_j,
                                sh_j,
                                p,
                                "wide_residual_readout",
                                "norm",
                            )
                            del sj, rt_j, sh_j
                            slabs[j] = None
                            s0, s1 = slab_ranges[j]
                            ro_eval = on_readout_slab(s0, s1, hj)
                            if j == n_slabs - 1:
                                fused_final_h = mx.array(hj[:, -1:])
                            del hj
                            if ro_eval is not None:
                                cur_c = ro_eval if isinstance(ro_eval, tuple) else (ro_eval,)
                            else:
                                cur_c = ()
                        elif fuse_final_last:
                            _, hj = self._combine_write_read_norm(
                                sj,
                                rt_j,
                                sh_j,
                                p,
                                "wide_residual_readout",
                                "norm",
                            )
                            del sj, rt_j, sh_j
                            slabs[j] = None
                            fused_final_h = hj
                            cur_c = (hj,)
                        else:
                            sj = self._combine_write(sj, rt_j, sh_j, p)
                            del rt_j, sh_j
                            cur_c = (sj,)
                        if cur_c:
                            if pipe_depth == 1:
                                mx.eval(*cur_c)
                            else:
                                mx.async_eval(*cur_c)
                                if prev_c is not None:
                                    mx.eval(*prev_c)
                                prev_c = cur_c
                        if not (fuse_final_ro or fuse_final_last):
                            slabs[j] = sj
                            del sj
                    if prev_c is not None:
                        mx.eval(*prev_c)
                        prev_c = None
                    self._bf12_hoisted.clear()
                    del z_slabs
                    if fuse_final_ro or fuse_final_last:
                        state.position = base + t
                        return fused_final_h
                    if nxt_is_moe:
                        next_route = (
                            mx.concatenate(nxt_lat_p, 1),
                            mx.concatenate(nxt_id_p, 1),
                            mx.concatenate(nxt_wt_p, 1),
                            self.bank.slabs.get(blocks[b_idx + 1][0]),
                            None,
                        )
                        del nxt_lat_p, nxt_id_p, nxt_wt_p
                        mx.eval(next_route[0], next_route[1], next_route[2])

            state.position = base + t
            if on_readout_slab is not None:
                last_h = None
                prev_ro = None
                for j, (s0, s1) in enumerate(slab_ranges):
                    sj = get_slab(j)
                    hj = self._read_norm(sj, "wide_residual_readout", "norm")
                    del sj
                    ro_eval = on_readout_slab(s0, s1, hj)
                    if j == n_slabs - 1:
                        last_h = mx.array(hj[:, -1:])
                    del hj
                    if ro_eval is not None:
                        cur_ro = ro_eval if isinstance(ro_eval, tuple) else (ro_eval,)
                        if pipe_depth == 1:
                            mx.eval(*cur_ro)
                        else:
                            mx.async_eval(*cur_ro)
                            if prev_ro is not None:
                                mx.eval(*prev_ro)
                            prev_ro = cur_ro
                if prev_ro is not None:
                    mx.eval(*prev_ro)
                return last_h
            if last_only:
                sj = get_slab(n_slabs - 1)
                slabs[:] = [None] * n_slabs
                return self._read_norm(sj[:, -1:], "wide_residual_readout", "norm")
            out_slabs = []
            for j in range(n_slabs):
                sj = get_slab(j)
                hj = self._read_norm(sj, "wide_residual_readout", "norm")
                mx.eval(hj)
                del sj
                out_slabs.append(hj)
            return out_slabs[0] if len(out_slabs) == 1 else mx.concatenate(out_slabs, 1)
        finally:
            del packed_workspace
            self._bf12_hoisted = None
            state.mixer_chunk = prev_mixer_chunk
            if active_cleanup is not None:
                active_cleanup()
            if eager_next is not None:
                eager_next[2]()
                eager_next = None
            del prefill_ring, prefill_bufs
            if release_bufs is not None:
                release_bufs()
            if prev_cache_limit is not None:
                mx.set_cache_limit(prev_cache_limit)

    def _layers(self, x, state, *, force_sparse: bool | None = None):
        if (
            x.shape[0] == 1
            and x.shape[1] > 8
            and force_sparse is None
            and state.tree_meta is None
            and os.environ.get("LAMQ_M5_PEBBLE_PREFILL", "1") != "0"
        ):
            return self._layers_pebble(x.shape[1], state, x=x)
        c = self.c
        streams = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], c.streams, c.dim))
        t = x.shape[1]
        base = state.position
        micro = max(4, state.mixer_chunk)
        width = micro * max(1, 2048 // micro)
        if state.tree_meta is not None and t <= 16:
            width = max(width, t)
        indices = [None] * ((t + width - 1) // width)
        stream_prefill = t > 8 and self.bank.cache is not None
        prefill_bufs = None
        from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

        prefill_limit = (
            32 << 20 if apple_silicon_memory_bytes() <= HIGH_RAM_BYTES else 64 << 20
        )
        if stream_prefill:
            max_rec = max(
                max(s) if isinstance(s, tuple) else s for s in self.bank.sizes.values()
            )
            prefill_limit = max(prefill_limit, max_rec)
            prefill_bufs = [
                mx.empty(prefill_limit // 4, mx.uint32),
                mx.empty(prefill_limit // 4, mx.uint32),
            ]
            mx.eval(prefill_bufs)
        active_cleanup = None
        has_shared_idx = any(s == "share" for s in c.sharing)
        try:
            for i, kind, ffn in c.blocks:
                p = f"layers.{i}."
                route = None
                if ffn == "E":
                    if t > 4096:
                        # Micro-chunk shortcut + gate + down_proj so 16K+ super-windows
                        # never materialize a full (1, W, 3072) shortcut tensor.
                        lat_p, id_p, wt_p = [], [], []
                        for s0 in range(0, t, 4096):
                            sc = self._shortcut(streams[:, s0 : s0 + 4096], p)
                            gi, gw = self._gate(sc, p)
                            lat_p.append(self.linear(sc, p + "routed_expert_down_proj"))
                            id_p.append(gi)
                            wt_p.append(gw)
                        latent = mx.concatenate(lat_p, 1)
                        ids_all = mx.concatenate(id_p, 1)
                        wts_all = mx.concatenate(wt_p, 1)
                        mx.async_eval(ids_all, wts_all, latent)
                        route = (latent, ids_all, wts_all, self.bank.slabs.get(i), None)
                        del lat_p, id_p, wt_p
                    else:
                        route = self._route(self._shortcut(streams, p), p, i)
                load_gen = None
                parts = []
                for j, start in enumerate(range(0, t, width)):
                    state.position = base + start
                    part = streams if t <= width else streams[:, start : start + width]
                    part, idx_out = self._mixer(
                        part, i, kind, ffn, state, indices[j], force_sparse=force_sparse
                    )
                    indices[j] = idx_out if has_shared_idx else None
                    if t > width or (stream_prefill and ffn == "E" and j == 0):
                        mx.async_eval(part, state.cache)
                    if stream_prefill and ffn == "E" and j == 0:
                        load_gen, active_cleanup = self.bank.start_prefill(
                            i, route[1], prefill_bufs, prefill_limit
                        )
                    parts.append(part)
                streams = parts[0] if len(parts) == 1 else mx.concatenate(parts, 1)
                del parts
                if ffn == "E":
                    try:
                        if t > 2048 and route[3] is None:
                            # Micro-chunk shared FFN, up_proj, and residual write in 2048-token
                            # slices to eliminate ~500 MB of peak activations on 16K+ super-windows.
                            latent, r_ids, r_wts, r_rec, r_jobs = route
                            mx.async_eval(latent, r_wts, streams)
                            if r_jobs:
                                self.bank.cache.join()
                            z_norm = self._routed_normed(
                                p, i, latent, r_ids, r_wts, r_rec, load=load_gen
                            )
                            del route, latent, r_ids, r_wts
                            out_parts = []
                            for s0 in range(0, t, 2048):
                                s1 = min(s0 + 2048, t)
                                st_sl = streams[:, s0:s1]
                                sh_sl = self._ffn(
                                    self._branch(st_sl, p + "ffn"), p + "shared_experts."
                                )
                                rt_sl = self.linear(
                                    z_norm[:, s0:s1], p + "routed_expert_up_proj"
                                )
                                comb = self._combine(st_sl, rt_sl, sh_sl, p)
                                mx.async_eval(comb)
                                out_parts.append(comb)
                            streams = mx.concatenate(out_parts, 1)
                            del out_parts, z_norm
                        else:
                            routed, shared = self._moe(
                                self._branch(streams, p + "ffn"), p, i, route, load=load_gen
                            )
                            streams = self._combine(streams, routed, shared, p)
                            del route
                    finally:
                        if active_cleanup is not None:
                            active_cleanup()
                            active_cleanup = None
                if t >= 5 and force_sparse is None:
                    mx.eval(streams, state.cache)
        finally:
            if active_cleanup is not None:
                active_cleanup()
            del prefill_bufs
        state.position = base + t
        return self._read_norm(streams, "wide_residual_readout", "norm")

    def draft_step(self, embeddings, hidden, state):
        state.check_batch(embeddings.shape[0])
        t = embeddings.shape[1]
        if embeddings.shape[0] == 1 and 1 <= t <= 8:
            eng = self._get_native_mtp()
            if eng is not None and eng.can_run(state, t):
                h_out, _ = eng.draft_step(embeddings, hidden, state, score_mode=0)
                return h_out
        if self.bank.cache is not None:
            try:
                if embeddings.shape[0] == 1 and self._can_compile(t, state):
                    return self._stream_draft(embeddings, hidden, state)
                return self._draft(embeddings, hidden, state)
            except BaseException:
                self.bank.cache.abort()
                raise
        if embeddings.shape[0] * t > 8 or not self._can_compile(t, state):
            return self._draft(embeddings, hidden, state)
        pos = state.position
        cursor = mx.array([pos], mx.uint32)
        sparse = pos + t > self.c.index_topk
        live_kv_ref = state.live_kv if self._has_zerosync_live(state) else {}
        live_sig = self._live_kv_sig(live_kv_ref)
        gkey = ("draft_sparse" if sparse else "draft", live_sig)
        if gkey not in self.graphs:
            decoder = weakref.proxy(self)

            def draft(x, h, cache, cursor):
                work = ModelState(0, cache.copy(), cursor=cursor, live_kv=live_kv_ref)
                out = decoder._draft(x, h, work, force_sparse=sparse)
                return out, work.cache

            self.graphs[gkey] = mx.compile(draft)
        c_in = state.cache
        state.cache = {}
        result, state.cache = self.graphs[gkey](
            embeddings, hidden, c_in, cursor
        )
        del c_in
        state.position += t
        return result

    def kv_only_step(self, embeddings, hidden, state, *, token_ids=None):
        """Append 1-layer MTP K/V and indexer caches without attention or 512-expert MoE.

        When `c.mtp_layers == 1` and the caller discards the hidden output (prompt
        prefill and speculative verification catchup), `draft_state.cache` depends
        exclusively on `mtp_linear`, `wk`/`wv`, and `indexer.wk`.
        """
        if self.c.mtp_layers != 1:
            if hasattr(hidden, "to_mx"):
                hidden = hidden.to_mx()
            self.draft_step(embeddings, hidden, state)
            return
        t = len(token_ids) if (embeddings is None and token_ids is not None) else embeddings.shape[1]
        if (embeddings is None or embeddings.shape[0] == 1) and 1 <= t <= 8:
            eng = self._get_native_mtp()
            if eng is not None and eng.can_run(state, t):
                if eng.kv_only_step(embeddings, hidden, state, token_ids=token_ids):
                    return
        if hasattr(hidden, "to_mx"):
            hidden = hidden.to_mx()
        state.check_batch(embeddings.shape[0])
        if embeddings.shape[0] == 1 and self._can_compile(t, state):
            live_kv_ref = state.live_kv if self._has_zerosync_live(state) else {}
            live_sig = self._live_kv_sig(live_kv_ref)
            gkey = ("draft_kv_only", live_sig)
            if gkey not in self.graphs:
                decoder = weakref.proxy(self)

                def step(emb, hid, cache, cursor):
                    work = ModelState(0, cache.copy(), cursor=cursor, live_kv=live_kv_ref)
                    decoder._kv_only_draft(emb, hid, work)
                    return work.cache

                self.graphs[gkey] = mx.compile(step)
            cursor = mx.array([state.position], mx.uint32)
            c_in = state.cache
            state.cache = {}
            state.cache = self.graphs[gkey](embeddings, hidden, c_in, cursor)
            del c_in
            state.position += t
            return
        self._kv_only_draft(embeddings, hidden, state)

    def _kv_only_draft(self, embeddings, hidden, state):
        t = embeddings.shape[1]
        p = "mtp_layers.0.attention."
        fp8 = self.c.mtp_fp8_kv
        kv_entry = self.fused.get(p + "kv")
        width = max(4, state.mixer_chunk) if t > 8 else t
        for start in range(0, t, width):
            end = min(start + width, t)
            emb_s = embeddings if t <= width else embeddings[:, start:end]
            hid_s = hidden if t <= width else hidden[:, start:end]
            pair = mx.concatenate(
                [self.norm(emb_s, "mtp_norm_e"), self.norm(hid_s, "mtp_norm_h")],
                axis=-1,
            )
            x = self.linear(pair, "mtp_linear")
            ax = self.norm(x, "mtp_layers.0.attention_norm")
            if kv_entry is not None:
                from .repack import call_fused

                k_raw, v_raw = call_fused(ax, kv_entry)
            else:
                k_raw = self.linear(ax, p + "wk")
                v_raw = self.linear(ax, p + "wv")
            state.append(p + "k", k_raw, fp8)
            state.append(p + "v", v_raw, fp8)
            self._index_prep(ax, p + "indexer.", state, need_query=False)
            state.position += end - start
            if t > width:
                mx.eval(state.cache)

    def _stream_draft(self, embeddings, hidden, state):
        c = self.c
        t = embeddings.shape[1]
        sparse = state.position + t > c.index_topk
        gkey = "draft_sparse" if sparse else "draft"
        if gkey not in self.graphs:
            decoder = weakref.proxy(self)
            plan = []
            for i in range(c.mtp_layers):
                p = f"mtp_layers.{i}."
                keys = tuple(k for k in state.cache if k.startswith(p))
                is_first = i == 0
                is_last = i == c.mtp_layers - 1

                def make_layer(p=p, i=i, is_first=is_first, is_last=is_last):
                    if is_first:
                        def gate(emb, hid):
                            pair = mx.concatenate(
                                [
                                    decoder.norm(emb, "mtp_norm_e"),
                                    decoder.norm(hid, "mtp_norm_h"),
                                ],
                                axis=-1,
                            )
                            x = decoder.linear(pair, "mtp_linear")
                            shortcut = decoder.norm(x, p + "shortcut_moe_pre_norm")
                            ids, weights = decoder._gate(shortcut, p)
                            return x, shortcut, ids, weights
                    else:
                        def gate(x):
                            shortcut = decoder.norm(x, p + "shortcut_moe_pre_norm")
                            ids, weights = decoder._gate(shortcut, p)
                            return x, shortcut, ids, weights

                    def stage1(x, shortcut, cache, cursor):
                        work = ModelState(0, cache.copy(), cursor=cursor)
                        update, _ = decoder._dsa(
                            decoder.norm(x, p + "attention_norm"),
                            p + "attention.",
                            work,
                            force_sparse=sparse,
                        )
                        x = x + update
                        shared = decoder._ffn(
                            decoder.norm(x, p + "ffn_norm"), p + "shared_experts."
                        )
                        latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                        return x, work.cache, shared, latent

                    def finish(x, shared, latent, weights, offsets, slab):
                        routed = decoder._routed(
                            p, i, latent, offsets, weights, slab, offsets=True
                        )
                        x = x + (routed + shared)
                        return decoder.norm(x, "mtp_norm") if is_last else x

                    return mx.compile(gate), mx.compile(stage1), mx.compile(finish)

                gate_fn, stage1_fn, finish_fn = make_layer()
                plan.append((i, keys, is_first, gate_fn, stage1_fn, finish_fn))
            self.graphs[gkey] = plan

        cursor = mx.array([state.position], mx.uint32)
        x = None
        for i, keys, is_first, gate_fn, stage1_fn, finish_fn in self.graphs[gkey]:
            if is_first:
                x, shortcut, ids, weights = gate_fn(embeddings, hidden)
            else:
                x, shortcut, ids, weights = gate_fn(x)
            mx.async_eval(ids)
            cache = {k: state.cache.pop(k) for k in keys}
            x, updates, shared, latent = stage1_fn(x, shortcut, cache, cursor)
            del cache
            state.cache.update(updates)
            del updates
            mx.async_eval(x, shared, latent, weights)
            offsets, jobs = self.bank.prefetch(i, ids, offsets=True)
            if jobs:
                self.bank.cache.join()
            x = finish_fn(x, shared, latent, weights, offsets, self.bank.cache.slab)
        state.position += t
        return x

    def _draft(self, embeddings, hidden, state, *, force_sparse: bool | None = None):
        pair = mx.concatenate(
            [self.norm(embeddings, "mtp_norm_e"), self.norm(hidden, "mtp_norm_h")],
            axis=-1,
        )
        x = self.linear(pair, "mtp_linear")
        for i in range(self.c.mtp_layers):
            p = f"mtp_layers.{i}."
            route = self._route(self.norm(x, p + "shortcut_moe_pre_norm"), p, i)
            update, _ = self._dsa(
                self.norm(x, p + "attention_norm"),
                p + "attention.",
                state,
                force_sparse=force_sparse,
            )
            x = x + update
            routed, shared = self._moe(self.norm(x, p + "ffn_norm"), p, i, route)
            x = x + (routed + shared)
            if x.shape[1] >= 16 and force_sparse is None:
                mx.eval(x, state.cache)
        state.position += x.shape[1]
        return self.norm(x, "mtp_norm")


def _gelu(x, approximate=False):
    z = x.astype(mx.float32)
    phi = (
        mx.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3))
        if approximate
        else mx.erf(z / math.sqrt(2))
    )
    return (0.5 * z * (1 + phi)).astype(x.dtype)


def _rope(x, h, w, base):
    d = x.shape[-1]
    freq = base ** (-mx.arange(0, d, 2, dtype=mx.float32) / d)
    pos = mx.arange(h * w)
    theta = mx.concatenate(
        [(pos // w)[:, None] * freq[::2], (pos % w)[:, None] * freq[1::2]], axis=1
    )
    z = x.astype(mx.float32)
    re, im = z[..., ::2], z[..., 1::2]
    a, b = mx.cos(theta), mx.sin(theta)
    return (
        mx.stack([re * a - im * b, re * b + im * a], axis=-1)
        .reshape(x.shape)
        .astype(x.dtype)
    )


class VisionEncoder:
    """NCHW image to language embeddings. offload releases weights after each call."""

    def __init__(self, root, mode="offload"):
        if mode not in ("resident", "stream", "offload"):
            raise ValueError("invalid vision mode")
        self.root, self.mode = Path(root), mode
        self.info = _json(self.root / "manifest.json")
        self.cache = {}
        if mode == "resident":
            with ExitStack() as stack:
                self._load(stack, self.cache)

    def _read(self, src, key):
        info = self.info.get("linears", {}).get(key, {"rate": "bf16"})
        if info["rate"] == "bf16":
            return src[key]
        p = dict(info, codes=src[key + ".codes"], scales=src[key + ".scales"])
        return metal.decode_dense_matrix(p, src["lut." + info["rate"]])

    def _load(self, stack, cache):
        src = _Safe(stack, self.root / "vision.safetensors")
        names = (
            list(src.header)
            if self.info["variant"] == "bf16"
            else self.info["kept"] + list(self.info["linears"])
        )
        for key in names:
            cache[key] = self._read(src, key)
            mx.eval(cache[key])

    def __call__(self, image):
        with ExitStack() as stack:
            if self.mode == "stream":
                src = _Safe(stack, self.root / "vision.safetensors")

                def weight(name):
                    return self._read(src, name + ".weight")
            else:
                cache = self.cache if self.mode == "resident" else {}
                if not cache:
                    self._load(stack, cache)

                def weight(name):
                    return cache[name + ".weight"]

            return self._encode(image, weight)

    def _encode(self, image, weight):
        from .vision import validate_image

        c = self.info["config"]
        validate_image(image, c)

        def norm(x, name):
            return _norm(x, weight(name), c.get("norm_eps", 1e-5))

        def linear(x, name):
            return x @ weight(name).T

        pixels = mx.array(image, dtype=mx.bfloat16).transpose(0, 2, 3, 1)
        kernel = weight("vision_encoder.patch_conv").transpose(0, 2, 3, 1)
        grid = mx.conv2d(pixels, kernel, stride=c["patch_size"])
        batch, h, w, d = grid.shape
        heads = c["num_attention_heads"]
        x = norm(grid.reshape(batch, h * w, d), "vision_encoder.ln_pre")
        for i in range(c["num_hidden_layers"]):
            p = f"vision_encoder.transformer.layers.{i}."
            z = norm(x, p + "attention_norm")
            q, k, v = (
                linear(z, p + "attention.w" + a)
                .reshape(batch, h * w, heads, -1)
                .swapaxes(1, 2)
                for a in "qkv"
            )
            q, k = (_rope(a, h, w, c.get("rope_theta", 10000.0)) for a in (q, k))
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
            x = x + linear(y.swapaxes(1, 2).reshape(x.shape), p + "attention.wo")
            y = norm(x, p + "ffn_norm")
            p += "feed_forward."
            x = x + linear(_silu(linear(y, p + "w1")) * linear(y, p + "w3"), p + "w2")
            mx.eval(x)
        grid = norm(x, "pre_mm_projector_norm").reshape(batch, h, w, d)
        s = c["spatial_merge_size"]
        nh, nw = h // s, w // s
        grid = grid.reshape(batch, nh, s, nw, s, d)
        x = grid.transpose(0, 1, 3, 5, 2, 4).reshape(batch, nh * nw, d * s * s)
        x = linear(x, "patch_merger.merging_layer")
        x = linear(x, "vision_language_adapter.w_in")
        x = linear(
            _gelu(x, c.get("projector_gelu_tanh_approximate", True)),
            "vision_language_adapter.w_out",
        )
        mx.eval(x)
        return x


def probabilities(logits, temp, min_p, top_p=1.0, top_k=0):
    """Restrict the vocabulary, then apply nucleus and relative cutoffs."""
    if temp <= 0 or not 0 <= min_p <= 1 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("invalid sampling parameters")
    z = (logits.astype(mx.float32) - mx.max(logits, axis=-1, keepdims=True)) / temp
    indices = None
    if 0 < top_k < z.shape[-1]:
        indices = mx.argpartition(-z, top_k - 1, axis=-1)[..., :top_k]
        z = mx.take_along_axis(z, indices, axis=-1)
    if top_p < 1:
        order = mx.argsort(-z, axis=-1)
        z = mx.take_along_axis(z, order, axis=-1)
        indices = (
            order if indices is None else mx.take_along_axis(indices, order, axis=-1)
        )
        prior = mx.cumsum(
            mx.softmax(z, axis=-1, precise=True), axis=-1, inclusive=False
        )
        z = mx.where(prior < top_p, z, -mx.inf)
    if min_p:
        z = mx.where(z >= math.log(min_p), z, -mx.inf)
    probs = mx.softmax(z, axis=-1, precise=True)
    if indices is None:
        return probs
    return mx.put_along_axis(
        mx.zeros(logits.shape, dtype=probs.dtype), indices, probs, axis=-1
    )


def _pick(logits, temp, min_p, top_p=1.0, top_k=0):
    if not temp:
        return mx.argmax(logits, axis=-1), None
    probs = probabilities(logits, temp, min_p, top_p, top_k)
    return mx.random.categorical(mx.log(probs)), probs


def verify_proposals(target, proposal, drafts, uniforms):
    """Speculative acceptance. Include the target bonus after a full match.

    Target has one extra row. After the first rejection sample from the
    normalized positive part of p-q. The correction token belongs to the next
    block and is never inserted into either speculative cache.
    """
    n = len(drafts)
    rows = mx.arange(n)
    idx = mx.array(drafts, mx.int32)
    q = proposal[rows, idx]
    p = target[rows, idx]
    rejected = uniforms * q >= p
    count = mx.min(mx.where(rejected, rows, n))
    diff = mx.maximum(target[count] - proposal[mx.minimum(count, n - 1)], 0)
    weights = mx.where(count == n, target[count], diff)
    return count, mx.random.categorical(mx.log(weights))


def _prefill_prompt(
    runtime, prompt, *, use_mtp, chunk_size, prompt_cache, image, checkpoint_prefix,
    embed, hot_embed, check_capacity=None,
):
    """Prefill target and draft together, with one memory policy for both generation APIs."""
    length = len(prompt)
    if not length or length > runtime.config.max_position_embeddings:
        raise ValueError("invalid prompt length")
    if use_mtp and runtime.mtp is None:
        raise ValueError("no MTP companion loaded")
    # Image token IDs alone do not identify their projected embeddings.
    if image is not None:
        prompt_cache = None

    use_live_kv, mode = _resolve_live_kv_policy(length, prompt_cache)
    use_live_idx = _resolve_live_idx_policy(length, use_live_kv, mode)
    arena = getattr(runtime, "cache", None)
    rebound = _prepare_prefill_arena(runtime, length, kv_compressed=mode if use_live_kv else False)
    cached, snapshot = 0, None
    if prompt_cache is not None:
        cached, snapshot = prompt_cache.match(prompt, (runtime, use_mtp, chunk_size))
    if snapshot is None:
        state, draft, last = ModelState(), ModelState(), None
    else:
        state, draft = snapshot.target.snapshot(), snapshot.draft.snapshot()
        last = snapshot.hidden
        del snapshot

    reserve = getattr(prompt_cache, "reserve_for_prefill", None)
    if reserve is not None and not use_live_kv and length > LONG_PREFILL_THRESHOLD and cached < length:
        from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

        if 0 < apple_silicon_memory_bytes() <= HIGH_RAM_BYTES:
            reserve(length, use_mtp=use_mtp)

    checkpoint = checkpoint_prefix if prompt_cache is not None else None
    can_store = getattr(prompt_cache, "can_store", None)
    use_pebble = hasattr(runtime.target, "run_pebble") and os.environ.get("LAMQ_M5_PEBBLE_PREFILL", "1") != "0"
    with _prefill_scope(runtime, length - cached, length, chunk_size, rebound=rebound) as window:
        features = runtime.image_prompt(prompt, image) if image is not None else None
        state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
        target_cap = prefill_cache_capacity(length, live_window=window if use_live_kv else 0)
        for cursor in (state, draft) if use_mtp else (state,):
            cursor.live_kv_enabled = use_live_kv
            cursor.live_kv_mode = mode
            cursor.live_idx_enabled = use_live_idx
            cursor.min_capacity = max(cursor.min_capacity, target_cap)
        if use_mtp:
            kv_step = getattr(runtime.mtp, "kv_only_step", None) or runtime.mtp.draft_step
        if arena is not None and cached == 0 and length >= 4096:
            if hasattr(arena, "decay_prefill_freq"):
                arena.decay_prefill_freq(0.25)
            if hasattr(arena, "demote_all_tiers"):
                arena.demote_all_tiers()
        for start, end in prompt_spans(prompt, cached, window, checkpoint=checkpoint):
            if start > cached and arena is not None and hasattr(arena, "decay_prefill_freq"):
                arena.decay_prefill_freq()
            if check_capacity is not None:
                chunk_t0 = time.perf_counter()
            span_len = end - start
            if span_len > 8 and use_pebble:
                last_box = [last]

                def _emb_slab(s0, s1, st=start):
                    if features is not None:
                        return features[:, st + s0 : st + s1]
                    return embed([prompt[st + s0 : st + s1]])

                def _on_readout(s0, s1, hj):
                    if use_mtp:
                        prev_h = last_box[0]
                        if prev_h is not None:
                            ej = _emb_slab(s0, s1)
                            h_in = mx.concatenate([prev_h, hj[:, :-1]], axis=1)
                            kv_step(ej, h_in, draft)
                            del ej, h_in
                        elif (s1 - s0) > 1:
                            ej = _emb_slab(s0 + 1, s1)
                            kv_step(ej, hj[:, :-1], draft)
                            del ej
                    last_box[0] = mx.array(hj[:, -1:])
                    return (last_box[0], draft.cache)

                runtime.target.run_pebble(
                    span_len,
                    state,
                    embed_slab=_emb_slab,
                    on_readout_slab=_on_readout,
                    last_only=True,
                    is_final_window=(end >= length),
                )
                last = last_box[0]
                mx.eval(last, state.cache, draft.cache)
            else:
                x = (
                    embed([prompt[start:end]])
                    if features is None
                    else features[:, start:end]
                )
                h = runtime.target.run(x, state)
                if use_mtp:
                    if last is not None:
                        kv_step(x, mx.concatenate([last, h[:, :-1]], axis=1), draft)
                    elif end > 1:
                        kv_step(x[:, 1:], h[:, :-1], draft)
                last = mx.array(h[:, -1:])
                mx.eval(last, state.cache, draft.cache)
            if use_live_kv:
                state.compress_cold_kv()
                if use_mtp:
                    draft.compress_cold_kv()
            if prompt_cache is not None and end in (checkpoint, length):
                if can_store is None or can_store(end, Prefix(state, last, draft)):
                    prompt_cache.store(
                        prompt[:end], Prefix(state.snapshot(), last, draft.snapshot())
                    )
            if check_capacity is not None:
                check_capacity(time.perf_counter() - chunk_t0)

    assert last is not None
    if arena is not None and length >= 64 and hasattr(arena, "rebalance_hot"):
        arena.rebalance_hot()
        bank = getattr(runtime.target, "bank", None)
        if bank is not None and hasattr(bank, "advise_ubc_l2"):
            bank.advise_ubc_l2()
    _advise_mmap_warm(runtime.mtp if use_mtp else None, hot_embed)
    return last, state, draft, cached


class M5RuntimeMLX:
    """One inference stream per runtime. Resident decode stays on the device."""

    def __init__(
        self,
        tier_dir,
        *,
        preset="all",
        cache_bytes=None,
        cache_gb=None,
        cache_slots=None,
        nocache=None,
        mtp=None,
        vision=None,
        vision_mode="offload",
    ):
        root = Path(tier_dir)
        self.meta = meta = _json(root / "manifest.json")
        if meta.get("smoke"):
            raise ValueError(
                "expected an assembled Nano tier, not a partial stock overlay"
            )
        self.config = c = _config(_json(root / "params.json"))
        sizes = validate_layers(
            meta, c, (i for i, _, f in c.blocks if f == "E"), metal.expert_bytes
        )
        if preset == "32gb" and preset not in meta["presets"]:
            preset = "32gb_5090"
        if cache_gb is not None:
            if cache_bytes is not None:
                raise ValueError("specify only one of cache_gb and cache_bytes")
            if not math.isfinite(cache_gb) or cache_gb < 0:
                raise ValueError("cache_gb must be finite and nonnegative")
            cache_bytes = round(cache_gb * 1_000_000_000)
        limit = cache_bytes
        if limit is None:
            if preset == MAC_PRESET:
                # The runtime adjusts this initial budget for the requested context.
                manifest_limit = (
                    (meta.get("presets") or {})
                    .get(preset, {})
                    .get("expert_cache_bytes")
                )
                if manifest_limit is not None or meta["format"] in (
                    FORMAT,
                    "mistral5-nano-lamq-mixed-v1",
                ):
                    limit = MAC_CACHE_BYTES
                else:
                    raise ValueError(f"unknown preset {preset}")
            elif preset in meta["presets"]:
                limit = meta["presets"][preset]["expert_cache_bytes"]
            else:
                raise ValueError(f"unknown preset {preset}")
        if limit < 0 or (cache_slots is not None and cache_slots < 0):
            raise ValueError("negative cache capacity")
        resident = preset == "all" and cache_bytes is None and cache_slots is None
        if nocache is None:
            nocache = sys.platform == "darwin" and not resident

        def companion(kind, name):
            path = Path(name)
            if path.is_dir():
                return path
            return (root / meta["companions"][kind]).parent / name

        with ExitStack() as stack:
            from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes

            cache_limit = (
                64 << 20
                if apple_silicon_memory_bytes() <= HIGH_RAM_BYTES
                else 256 << 20
            )
            previous = mx.set_cache_limit(cache_limit)
            stack.callback(mx.set_cache_limit, previous)
            self.preset = preset
            self.cache_paths = [root]
            self._embeddings = OrderedDict()
            self.fd = _open(stack, root / "embed_bf16/embed.bin")
            if os.fstat(self.fd).st_size != c.vocab_size * c.dim * 2:
                raise ValueError("wrong BF16 embedding table size")
            self.cache = None if resident else _Arena(stack, limit, cache_slots)
            self.target = _Decoder(
                stack,
                root,
                meta,
                c,
                self.cache,
                nocache,
                sizes=sizes,
                defer_reserve=True,
            )
            # Keep MTP off the target arena on macOS when clean-mmap MTP is enabled (0 MB MLX)
            # or when target capacity >= 6 GB so has_draft stays False and FastArenaRing +
            # Mistral5NativeMtpEngine remain active.
            mmap_mtp = (
                sys.platform == "darwin"
                and os.environ.get("LAMQ_M5_MMAP_MTP", "1").strip().lower()
                not in ("0", "false", "no", "off")
            )
            default_stream_mtp = (
                "0"
                if (
                    mmap_mtp
                    or (self.cache is not None and self.cache.capacity >= 6_000_000_000)
                )
                else "1"
            )
            stream_mtp = (
                self.cache is not None
                and os.environ.get("LAMQ_M5_STREAM_MTP", default_stream_mtp)
                .strip()
                .lower()
                not in ("0", "false", "no", "off")
            )
            self.mtp = None
            if mtp is not None:
                path = companion("mtp", mtp)
                self.cache_paths.append(path)
                self.mtp = _Decoder(
                    stack,
                    path,
                    _json(path / "manifest.json"),
                    c,
                    self.cache if stream_mtp else None,
                    nocache,
                    True,
                    defer_reserve=True,
                )
            self.vision = (
                VisionEncoder(companion("vision", vision), vision_mode)
                if vision
                else None
            )
            from .repack import DraftHead, HotEmbedCache, repack_decoder_linears

            self._repack_stats = {
                "target": repack_decoder_linears(self.target, is_draft=False),
                "mtp": repack_decoder_linears(self.mtp, is_draft=True)
                if self.mtp is not None
                else None,
            }
            mx.clear_cache()
            extra_banks = (
                (self.mtp.bank,) if (stream_mtp and self.mtp is not None) else ()
            )
            self.target.bank.reserve_cache(extra_banks=extra_banks)
            self.draft_head = DraftHead.from_runtime(self)
            self.hot_embed = HotEmbedCache.from_runtime(self)
            if self.hot_embed is not None:
                stack.callback(self.hot_embed.close)
            self.target._native_draft_head = self.draft_head
            self.target._native_hot_embed = self.hot_embed
            if self.mtp is not None:
                self.mtp._native_draft_head = self.draft_head
                self.mtp._native_hot_embed = self.hot_embed
                self.mtp._native_shared_target_owner = self.target
            self._resources = stack.pop_all()

    def _read_rows(self, tokens):
        width = self.config.dim * 2
        rows = {}
        start = 0
        for i, token in enumerate(tokens):
            if i + 1 < len(tokens) and tokens[i + 1] <= token + 2:
                continue
            first = tokens[start]
            size = (token + 1 - first) * width
            raw = os.pread(self.fd, size, first * width)
            if len(raw) != size:
                raise EOFError(f"incomplete embedding row {first + len(raw) // width}")
            for j in tokens[start : i + 1]:
                pos = (j - first) * width
                rows[j] = raw[pos : pos + width]
            start = i + 1
        return rows

    def _embed_cold_rows(self, ids: np.ndarray) -> mx.array:
        cache = self._embeddings
        unique, inverse = np.unique(ids, return_inverse=True)
        if not unique.size or unique[0] < 0 or unique[-1] >= self.config.vocab_size:
            raise ValueError("invalid token IDs")
        tokens = unique.tolist()
        rows = {i: cache[i] for i in tokens if i in cache}
        misses = [i for i in tokens if i not in rows]
        if self.cache is not None and len(misses) >= 64:
            batch = (len(misses) + 3) // 4
            runs = [misses[i : i + batch] for i in range(0, len(misses), batch)]
            for result in self.cache.pool.map(self._read_rows, runs):
                rows.update(result)
        else:
            rows.update(self._read_rows(misses))
        # Recency follows the prompt, independent of disk order or reader timing.
        for i in ids.ravel().tolist():
            cache[i] = rows[i]
            cache.move_to_end(i)
            if len(cache) > 4096:
                cache.popitem(last=False)
        raw = b"".join(rows[i] for i in tokens)
        data = (
            mx.array(np.frombuffer(raw, np.uint16))
            .view(mx.bfloat16)
            .reshape(len(unique), -1)
        )
        return data[mx.array(inverse.reshape(ids.shape), mx.int32)]

    def embed(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        hot = getattr(self, "hot_embed", None)
        if hot is not None and ids.size > 0:
            mm_u16 = getattr(hot, "_mm_u16", None)
            if mm_u16 is not None:
                if int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size:
                    raise ValueError("invalid token IDs")
                return mx.array(np.ascontiguousarray(mm_u16[ids])).view(mx.bfloat16)
            if hot.num_rows > 0 and hot.table is not None:
                if ids.size == 1:
                    token = int(ids.item())
                    if 0 <= token < hot.num_rows:
                        return hot.table[token].reshape(*ids.shape, self.config.dim)
                else:
                    id_min, id_max = int(ids.min()), int(ids.max())
                    if id_min >= 0 and id_max < hot.num_rows:
                        return hot.lookup_gpu(mx.array(ids, mx.int32))
                    if id_min >= 0 and id_max < self.config.vocab_size:
                        flat = ids.reshape(-1)
                        cold_mask = flat >= hot.num_rows
                        cold_pos = np.flatnonzero(cold_mask)
                        safe = np.where(cold_mask, 0, flat).astype(np.int32)
                        out = hot.table[mx.array(safe, mx.int32)]
                        if cold_pos.size:
                            cold_rows = self._embed_cold_rows(flat[cold_pos])
                            out[mx.array(cold_pos, mx.int32)] = cold_rows
                        return out.reshape(*ids.shape, self.config.dim)
        cache = self._embeddings
        if ids.size == 1 and 0 <= int(ids.item()) < self.config.vocab_size:
            token = int(ids.item())
            if token in cache:
                cache.move_to_end(token)
            else:
                cache.update(self._read_rows([token]))
                if len(cache) > 4096:
                    cache.popitem(last=False)
            return (
                mx.array(np.frombuffer(cache[token], np.uint16))
                .view(mx.bfloat16)
                .reshape(*ids.shape, self.config.dim)
            )
        return self._embed_cold_rows(ids)

    def logits(self, hidden):
        return self.target.linear(hidden.astype(mx.float32), "output")

    def image_prompt(self, ids, image):
        """Replace image placeholder IDs with the encoder's projected patches."""
        if self.vision is None or self.config.image_token_id is None:
            raise ValueError("a vision companion and image token ID are required")
        ids = np.asarray(ids).reshape(1, -1)
        positions = np.flatnonzero(ids[0] == self.config.image_token_id)
        features = (
            mx.concatenate([self.vision(item) for item in image], axis=1)
            if isinstance(image, (list, Iterator))
            else self.vision(image)
        )
        if features.shape != (1, len(positions), self.config.dim):
            raise ValueError("expected one image placeholder per projected patch")
        x = self.embed(ids)
        x[0, mx.array(positions, mx.int32)] = features[0]
        return x

    def prefill(
        self, ids, state=None, *, hidden_only=False, last_only=False, chunk_size=512
    ):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or not ids.size or chunk_size <= 0:
            raise ValueError("expected nonempty batch of token sequences")
        state = state or ModelState()
        state.check_batch(len(ids))
        state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
        total_seq = int(state.position) + int(ids.shape[1])
        if total_seq > self.config.max_position_embeddings:
            raise ValueError("context capacity exceeded")
        state.min_capacity = max(state.min_capacity, prefill_cache_capacity(total_seq))
        chunks = []
        use_pebble = os.environ.get("LAMQ_M5_PEBBLE_PREFILL", "1") != "0"
        rebound = ids.shape[1] >= 256 and _prepare_prefill_arena(self, total_seq)
        with _prefill_scope(self, ids.shape[1], total_seq, chunk_size, rebound=rebound) as window:
            if self.cache is not None and state.position == 0 and ids.shape[1] >= 4096:
                self.cache.decay_prefill_freq(0.25)
                self.cache.demote_all_tiers()
            for start, end in prompt_spans(ids[0], chunk_size=window):
                if start > 0 and self.cache is not None:
                    self.cache.decay_prefill_freq()
                span_len = end - start
                if len(ids) == 1 and span_len > 8 and use_pebble:
                    h = self.target.run_pebble(
                        span_len,
                        state,
                        embed_slab=lambda s0, s1, st=start: self.embed(
                            ids[:, st + s0 : st + s1]
                        ),
                        last_only=last_only,
                        is_final_window=(end >= ids.shape[1]),
                    )
                else:
                    h = self.target.run(self.embed(ids[:, start:end]), state)
                    if last_only and end < ids.shape[1]:
                        continue
                    if last_only:
                        h = h[:, -1:]
                if last_only and end < ids.shape[1]:
                    continue
                out = h if hidden_only else self.logits(h)
                mx.eval(out, state.cache)
                chunks.append(out)
        if self.cache is not None and ids.shape[1] >= 64:
            self.cache.rebalance_hot()
        if ids.shape[1] >= 256:
            _advise_mmap_warm(getattr(self, "mtp", None), getattr(self, "hot_embed", None))
        return (
            chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)
        ), state

    def decode(self, ids, state, *, hidden_only=False):
        return self.prefill(
            np.asarray(ids).reshape(-1, 1), state, hidden_only=hidden_only
        )

    def draft(self, hidden, first_token, state=None, depth=None):
        """Predict up to three continuations with the same MTP block and head."""
        if self.mtp is None:
            raise ValueError("load a draft companion first")
        state = state or ModelState()
        token = int(first_token)
        tokens = []
        for _ in range(self.config.mtp_depth if depth is None else depth):
            hidden = self.mtp.draft_step(self.embed([[token]]), hidden, state)
            token = mx.argmax(self.logits(hidden)).item()
            tokens.append(token)
        return tokens, state

    def _verify(self, ids, state, *, embeddings=None):
        c = self.config
        save = (c.key_dim, c.value_dim, c.kernel, c.norm_eps, c.decay_floor) == (
            128,
            64,
            4,
            1e-5,
            None,
        )
        if save:
            # Move cache ownership into `work` so DSA KV buffers keep refcount=1
            # and MLX donates them in-place instead of copying 128K-256K caches.
            work = ModelState(state.position, state.cache, journal={}, mixer_chunk=state.mixer_chunk)
            state.cache = {}
        else:
            work = state.snapshot()
        x = embeddings if embeddings is not None else self.embed([ids])
        h = self.target.run(x, work)
        return h, work

    def _commit(self, state, work, candidates, count, h):
        if count != len(candidates):
            if work.journal is None:
                h = self.target.run(self.embed([candidates[:count]]), state)
                return h, state
            nat_entry = work.journal.get("__native_target__")
            if nat_entry is not None:
                t_eng, start_pos = nat_entry
                t_eng.commit_deltas(work, start_pos, count)
                work.journal = None
                return h[:, :count], work
            # The DSA caches are append-only. Rewind their logical end,
            # and choose the GDP state and convolution window from that step.
            work.position = state.position + count
            for name, history in work.journal.items():
                if isinstance(history, tuple) and history[0] == "delta":
                    _, old_st, flog, klog, elog = history
                    if count < int(flog.shape[0]) + 1:
                        work.cache[name] = metal.gdp_replay_deltas(
                            old_st, flog, klog, elog, count
                        )
                elif isinstance(history, tuple) and history[0] == "win_delta":
                    _, old_win, wlog = history
                    if count < int(wlog.shape[0]) + 1:
                        work.cache[name] = mx.contiguous(
                            mx.concatenate(
                                [old_win, wlog[:count].swapaxes(0, 1)], axis=1
                            )[:, count:]
                        )
                elif count < len(history):
                    work.cache[name] = history[count - 1]
        work.journal = None
        return h[:, :count], work

    @staticmethod
    def save_prefix(path, snapshot):
        mx.save_safetensors(path, snapshot.tensors())

    @staticmethod
    def load_prefix(path, length, speculative):
        data = mx.load(path)
        mx.eval(data)
        return Prefix(
            ModelState(length, Prefix.unpack(data, "target")),
            data["hidden"],
            ModelState(length - 1 if speculative else 0, Prefix.unpack(data, "draft")),
        )

    def prefill_prompt(
        self,
        prompt,
        *,
        prompt_cache=None,
        image=None,
        speculative=None,
        chunk_size=512,
        checkpoint_prefix: int | None = None,
    ):
        """Return the last hidden row and independent target and draft cursors."""
        use_mtp = self.mtp is not None if speculative is None else speculative
        return _prefill_prompt(
            self, prompt, use_mtp=use_mtp, chunk_size=chunk_size,
            prompt_cache=prompt_cache, image=image, checkpoint_prefix=checkpoint_prefix,
            embed=self.embed, hot_embed=getattr(self, "hot_embed", None),
        )

    def generate(
        self,
        prompt,
        max_tokens,
        *,
        eos_id=None,
        image=None,
        temp=0.0,
        min_p=0.005,
        top_p=1.0,
        top_k=0,
        speculative=None,
        seed=None,
        prompt_cache=None,
        checkpoint_prefix: int | None = None,
        chunk_size=512,
        draft_steps: int | None = None,
        use_prompt_lookup: bool = True,
        max_lookup: int = 15,
        stats_out: dict | None = None,
    ):
        """Yield generated IDs. Greedy and sampled verification share the same state cursor."""
        if os.environ.get("LAMQ_M5_FAST_SPEC", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        ):
            from .speculative import generate_optimized

            yield from generate_optimized(
                self,
                prompt,
                max_tokens,
                eos_id=eos_id,
                image=image,
                temp=temp,
                min_p=min_p,
                top_p=top_p,
                top_k=top_k,
                speculative=speculative,
                seed=seed,
                prompt_cache=prompt_cache,
                checkpoint_prefix=checkpoint_prefix,
                chunk_size=chunk_size,
                draft_steps=draft_steps,
                use_prompt_lookup=use_prompt_lookup,
                max_lookup=max_lookup,
                stats_out=stats_out,
            )
            return
        if temp < 0 or not math.isfinite(temp) or not 0 <= min_p <= 1:
            raise ValueError("expected finite temperature >= 0 and 0 <= min_p <= 1")
        if not 0 < top_p <= 1 or type(top_k) is not int or top_k < 0:
            raise ValueError("expected 0 < top_p <= 1 and nonnegative integer top_k")
        use_mtp = self.mtp is not None if speculative is None else speculative
        if use_mtp and self.mtp is None:
            raise ValueError("no MTP companion loaded")
        prompt = np.asarray(prompt, dtype=np.int64).reshape(-1)
        if len(prompt) > self.config.max_position_embeddings:
            raise ValueError("prompt exceeds context capacity")
        self.stats = stats = GenerationStats(prompt_tokens=len(prompt))
        remaining = min(max_tokens, self.config.max_position_embeddings - len(prompt))
        if remaining <= 0:
            return
        start = time.perf_counter()
        if temp and seed is not None:
            mx.random.seed(seed % (1 << 64))
        h, state, draft_state, stats.cached_tokens = self.prefill_prompt(
            prompt,
            prompt_cache=prompt_cache,
            checkpoint_prefix=checkpoint_prefix,
            speculative=use_mtp,
            image=image,
            chunk_size=chunk_size,
        )
        root, _ = _pick(self.logits(h), temp, min_p, top_p, top_k)
        mx.eval(root, draft_state.cache)
        token = int(root.item())
        stats.prefill_seconds = time.perf_counter() - start
        stats.generated = 1
        remaining -= 1
        yield token
        while remaining and token != eos_id:
            start = time.perf_counter()
            if not use_mtp or remaining == 1:
                # Single fence after the selected token AND the updated cache.
                h = self.target.run(self.embed([[token]]), state)
                choice, _ = _pick(self.logits(h), temp, min_p, top_p, top_k)
                mx.eval(choice, state.cache)
                produced = [int(choice.item())]
            else:
                depth = min(remaining - 1, self.config.mtp_depth)
                mark = draft_state.position
                guesses, proposal = [], []
                z = h
                for _ in range(depth):
                    previous = guesses[-1] if guesses else token
                    z = self.mtp.draft_step(self.embed([[previous]]), z, draft_state)
                    choice, dist = _pick(self.logits(z)[0, 0], temp, min_p, top_p, top_k)
                    mx.eval(choice, draft_state.cache)
                    guesses.append(int(choice.item()))
                    if temp:
                        proposal.append(dist)
                    if guesses[-1] == eos_id:
                        break
                depth = len(guesses)
                candidates = [token, *guesses]
                check, work = self._verify(candidates, state)
                logits = self.logits(check)[0]
                if not temp:
                    winners = mx.argmax(logits, axis=-1)
                    mx.eval(winners, work.cache)
                    predictions = winners.tolist()
                    accepted = next(
                        (i for i, g in enumerate(guesses) if g != predictions[i]), depth
                    )
                    bonus = predictions[accepted]
                else:
                    count, choice = verify_proposals(
                        probabilities(logits, temp, min_p, top_p, top_k),
                        mx.stack(proposal),
                        guesses,
                        mx.random.uniform(shape=(depth,)),
                    )
                    mx.eval(count, choice, work.cache)
                    accepted, bonus = int(count.item()), int(choice.item())
                stats.blocks += 1
                stats.proposed += depth
                stats.accepted += accepted
                check, state = self._commit(
                    state, work, candidates, accepted + 1, check
                )
                # Root used the true preceding hidden state. Replace later
                # draft entries with accepted tokens and true target states.
                draft_state.position = mark + 1
                if accepted:
                    self.mtp.kv_only_step(
                        self.embed([guesses[:accepted]]),
                        check[:, :accepted],
                        draft_state,
                    )
                h = check[:, -1:]
                produced = guesses[:accepted] + [bonus]
            stats.decode_seconds += time.perf_counter() - start
            for token in produced:
                stats.generated += 1
                remaining -= 1
                yield token
                if token == eos_id or not remaining:
                    return

    def telemetry(self):
        info = memory_report()
        if self.cache is not None:
            info["prefetch"] = self.cache.stats()
        return info

    def close(self):
        if getattr(self, "mtp", None) is not None:
            self.mtp.close_native()
        if getattr(self, "target", None) is not None:
            self.target.close_native()
        if getattr(self, "hot_embed", None) is not None:
            self.hot_embed.close()
        if self.cache is not None:
            self.cache.release_lookahead()
            self.cache.slab = None
            self.cache.host = None
        self._resources.close()
        self._embeddings.clear()
        metal.clear_constants()
        self.draft_head = self.hot_embed = None
        self.target = self.mtp = self.vision = self.cache = self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tier(tier_dir, *, mtp=None, mtp_variant="mtp_rtr2", **kwargs):
    if mtp and Path(mtp).is_dir() and not (Path(mtp) / "dense.safetensors").is_file():
        from .bundle import resolve_mtp

        mtp = resolve_mtp(mtp, mtp_variant)
    return M5RuntimeMLX(tier_dir, mtp=mtp, **kwargs)
