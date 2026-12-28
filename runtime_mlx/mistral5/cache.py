"""Exact prompt snapshots shared by both Nano runtimes."""

import hashlib
import os
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Prefix:
    target: object
    hidden: object
    draft: object = None

    @property
    def nbytes(self):
        return self.hidden.nbytes + sum(
            tensor.nbytes
            for state in (self.target, self.draft)
            if state is not None
            for tensor in state.cache.values()
        )

    def tensors(self):
        data = {"hidden": self.hidden}
        for name, state in (("target", self.target), ("draft", self.draft)):
            if state is not None:
                data.update({name + "." + k: v for k, v in state.cache.items()})
        return data

    @staticmethod
    def unpack(data, name):
        prefix = name + "."
        return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}


def _signature(model, draft, chunk):
    # Include local file identities as well as the architecture. Two tiers
    # can have identical dimensions and token IDs but different weights.
    files = []
    for root in model.cache_paths:
        for path in sorted(root.glob("*")) + [root / "embed_bf16/embed.bin"]:
            if path.name.startswith("nano-") or not path.is_file():
                continue
            if path.suffix in (".json", ".bin", ".safetensors", ".pt"):
                stat = path.stat()
                files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    device = str(getattr(model, "device", "mlx"))
    mtp_fp8 = bool(getattr(getattr(model, "config", None), "mtp_fp8_kv", False))
    scope = ("nano-v1", type(model).__name__, device, draft, mtp_fp8, chunk, files)
    return hashlib.sha256(repr(scope).encode()).digest()


def _digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while block := stream.read(1 << 20):
            digest.update(block)
        return digest.hexdigest()


class PromptCache:
    """LRU of exact token prefixes with an optional bounded disk cache."""

    def __init__(self, max_entries=4, max_bytes=1 << 30, *, directory=None):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("negative prompt cache budget")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.directory = Path(directory).expanduser() if directory else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._trim()
        self.clear()

    def clear(self):
        self.entries = OrderedDict()
        self.nbytes = 0
        self.scope = None
        self.signature = None

    def _files(self):
        for path in self.directory.glob("nano-*-*-*.safetensors"):
            _, length, key, checksum, *extra = path.stem.split("-")
            if extra or not length.isdecimal() or len(length) > 10:
                continue
            if (
                len(key) == len(checksum) == 64
                and all(c in "0123456789abcdef" for c in key + checksum)
                and not path.is_symlink()
                and path.is_file()
            ):
                yield int(length), key, checksum, path

    def _trim(self):
        files = []
        for _, _, _, path in self._files():
            try:
                stat = path.stat()
                files.append((stat.st_mtime_ns, path, stat.st_size))
            except FileNotFoundError:
                pass
        total = sum(size for _, _, size in files)
        for _, path, size in sorted(files):
            if total <= self.max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= size

    def _key(self, tokens):
        return hashlib.sha256(
            self.signature + np.asarray(tokens, "<i8").tobytes()
        ).hexdigest()

    def _load(self, tokens, hit):
        candidates = (f for f in self._files() if hit < f[0] <= len(tokens))
        for n, key, checksum, path in sorted(candidates, reverse=True):
            prefix = tokens[:n]
            if self._key(prefix) != key:
                continue
            try:
                if path.stat().st_size > self.max_bytes or _digest(path) != checksum:
                    raise ValueError("damaged prompt snapshot")
                snapshot = self.scope[0].load_prefix(path, n, self.scope[1])
                os.utime(path, None)
                self._remember(prefix, snapshot)
                return n, snapshot
            except (OSError, ValueError, RuntimeError, KeyError):
                path.unlink(missing_ok=True)
        return None

    def _save(self, tokens, snapshot):
        # No pickle, token text, or mutable sidecar index. Rename only after
        # serialization and checksum have both succeeded.
        with tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=".safetensors", delete=False
        ) as tmp:
            path = Path(tmp.name)
        try:
            self.scope[0].save_prefix(path, snapshot)
            if path.stat().st_size <= self.max_bytes:
                key = self._key(tokens)
                dest = (
                    self.directory
                    / f"nano-{len(tokens)}-{key}-{_digest(path)}.safetensors"
                )
                os.replace(path, dest)
                self._trim()
        finally:
            path.unlink(missing_ok=True)

    def match(self, ids, scope=None):
        if self.scope != scope:
            self.clear()
            self.scope = scope
            if self.directory and scope is not None:
                self.signature = _signature(*scope)
        tokens = tuple(map(int, ids))
        key = max(
            (k for k in self.entries if tokens[: len(k)] == k), key=len, default=None
        )
        if self.signature and self.max_entries and key != tokens:
            result = self._load(tokens, len(key) if key else 0)
            if result:
                return result
        if key is None:
            return 0, None
        self.entries.move_to_end(key)
        return len(key), self.entries[key]

    def store(self, ids, snapshot):
        key = tuple(map(int, ids))
        if self._remember(key, snapshot) and self.signature:
            self._save(key, snapshot)

    def _remember(self, key, snapshot):
        size = snapshot.nbytes + 8 * len(key)
        if not self.max_entries or size > self.max_bytes:
            return False
        if key in self.entries:
            self.nbytes -= self.entries.pop(key).nbytes + 8 * len(key)
        self.entries[key] = snapshot
        self.nbytes += size
        while len(self.entries) > self.max_entries or self.nbytes > self.max_bytes:
            old, entry = self.entries.popitem(last=False)
            self.nbytes -= entry.nbytes + 8 * len(old)
        return True


MIXER_CHUNK = 512
PREFILL_WINDOW = 16384


def prefill_window(chunk_size, *, max_window=PREFILL_WINDOW):
    if max_window < 1:
        raise ValueError("invalid prefill window")
    if chunk_size <= 4:
        return chunk_size
    micro = min(chunk_size, MIXER_CHUNK, max_window)
    return (max_window // micro) * micro


def expert_window(chunk_size, cache, *, prompt_len=0):
    env_w = os.environ.get("LAMQ_M5_EXPERT_WINDOW", "").strip()
    if env_w.isdigit() and int(env_w) >= 512:
        return prefill_window(chunk_size, max_window=int(env_w))
    if cache is not None:
        from ..common.metal_ops import apple_silicon_memory_bytes

        total_ram = apple_silicon_memory_bytes()
        # Decouple W=32K/16K from 9 GB/6 GB arena thresholds so 4.1-4.6 GB arenas on
        # >18 GiB Macs keep W=32K at 24K-96K (MPP) and W=16K through 512K.
        if total_ram > (18 << 30) and cache.capacity >= 3_500_000_000:
            if 24576 <= prompt_len <= 98304:
                from .mpp_kernels import mpp_enabled

                limit = 32768 if mpp_enabled() else 16384
            elif prompt_len <= 524288:
                limit = 16384
            else:
                limit = 8192
        else:
            limit = 8192
    else:
        limit = PREFILL_WINDOW
    return prefill_window(chunk_size, max_window=limit)


def prefill_packing(
    n_tokens, top, dim, inter, norm_eps, *, bf16: bool, mpp: bool, total_ram: int
) -> tuple[bool, bool]:
    """Select permutation and direct packing for normalised MoE prefill slabs."""
    perm_hyb = (
        dim == 768
        and top <= 16
        and bf16
        and abs(norm_eps - 1e-5) < 1e-12
        and total_ram > (18 << 30)
        and n_tokens * top * dim * 2 <= (520 << 20)
        and os.environ.get("LAMQ_M5_PERM_HYB", "1" if mpp else "0") == "1"
    )
    direct = (
        perm_hyb
        and mpp
        and inter == 4096
        and os.environ.get("LAMQ_M5_SRAM512", "0") != "1"
        and os.environ.get("LAMQ_M5_DIRECT_PACKED", "1") != "0"
    )
    return perm_hyb, direct


def prefill_buffer_runs(pages, pages_per_buf: int, n_bufs: int) -> list[tuple[int, int]]:
    """Find disjoint staging ranges without consuming a partial double buffer."""
    if n_bufs < 2 or len(pages) < 2 * pages_per_buf:
        return []
    runs = []
    length = 0
    previous = -1
    for page in sorted(pages):
        length = length + 1 if page == previous + 1 else 1
        previous = page
        if length == pages_per_buf:
            runs.append((page + 1 - length, page + 1))
            if len(runs) == n_bufs:
                break
            length = 0
    return runs if len(runs) >= 2 else []


def prefill_wired_min_seq(arena) -> int:
    """Return sequence length threshold for MLX prefill wiring (`MS_INVALIDATE` protects UBC)."""
    if arena is None or getattr(arena, "_mmap_target_bytes", 0) <= 0:
        return 8192
    override = os.environ.get("LAMQ_M5_PREFILL_WIRED_MIN_SEQ", "").strip()
    return int(override) if override.isdecimal() else 8192


def prefill_wired_headroom_bytes(*, ram_bytes: int | None = None) -> int:
    """Return wired headroom reserved for clean-mmap layers and Exclusive UBC L2 during MLX prefill."""
    from ..common.metal_ops import apple_silicon_memory_bytes

    ram = apple_silicon_memory_bytes() if ram_bytes is None else int(ram_bytes)
    return 7_500_000_000 if ram <= (28 << 30) else 2_800_000_000


def recommend_arena_bytes(
    prompt_len: int,
    total_ram_bytes: int,
    base_capacity: int,
    *,
    kv_compressed: bool | str = False,
) -> int:
    """Return a safe MoE expert arena byte cap that keeps peak unified RAM inside working set.

    Calibrated on 24 GiB Apple Silicon (<=10.0 GB peak_mlx, <=10.9 GB peak_phys across 4K-256K):
    fixed spine (3.46 GB) + clean-mmap MTP/HotEmbed (0 GB) + W=16K pebble_v3 transient (0.86 GB)
    = 4.05 GiB, and 9-layer FP8 KV+indexer = 5,805 B/tok raw, ~4,335 B/tok bit-exact
    (`LiveSchurChol4KV` + raw FP8 idx <=256K), or ~3,135 B/tok zero-drift (`LiveSympQE8KV`).
    """
    if base_capacity <= 0 or prompt_len <= 65536:
        return int(base_capacity)
    # Only enforce tight headroom trimming on <= 28 GiB unified-memory machines.
    if total_ram_bytes > (28 << 30):
        return int(base_capacity)
    # Keep 4.60 GB arena through 128K and trim to 4.13 GB at 256K so peak_phys stays <=10.9 GB.
    target_peak = int(total_ram_bytes * 0.388)
    fixed_and_trans = int(4.05 * (1 << 30))
    if isinstance(kv_compressed, str):
        mode = kv_compressed.lower()
        if mode.startswith("e8"):
            kv_bpt = 3000 if prompt_len >= 393216 else 3135
        elif mode in ("exact", "chol4", "tans", "1", "true", "on"):
            kv_bpt = 4200 if prompt_len >= 393216 else 4335
        else:
            kv_bpt = 5805
    else:
        kv_bpt = (4200 if prompt_len >= 393216 else 4335) if kv_compressed else 5805
    kv_bytes = int(prompt_len) * kv_bpt
    safe_cap = max(2_600_000_000, target_peak - fixed_and_trans - kv_bytes)
    return min(int(base_capacity), safe_cap)


def prompt_spans(ids, start=0, chunk_size=512, *, checkpoint=None):
    """Stream experts once per window, splitting only at a requested snapshot."""
    if chunk_size < 1:
        raise ValueError("invalid prefill chunk size")
    while start < len(ids):
        end = min(start + chunk_size, len(ids))
        if checkpoint is not None and start < checkpoint < end:
            end = checkpoint
        yield start, end
        start = end


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated: int = 0
    prefill_seconds: float = 0
    decode_seconds: float = 0
    proposed: int = 0
    accepted: int = 0
    blocks: int = 0
