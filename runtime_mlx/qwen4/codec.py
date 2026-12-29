"""Shared format codecs, streamed PLE n-gram reader, and cold expert cache for `qwen4-packed-1`.

Pure Python + NumPy (plus MLX loader for compact PLE metadata) for Apple Silicon MLX (`lamq6`).
"""
from __future__ import annotations

import gc
import json
import math
import mmap
import os
import sys
import time
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Condition, Lock
from typing import Any

import numpy as np
from ..vision_common import MROPE_SECTION

from ..common.downloads import download_unavailable, resolve_with_hub_cache
from ..common.format_metadata import (
    E2M1_NP,
    PERIODIC_RTR_KSEQ,
    h16_matrix_np,
    is_rtr_fmt,
    normalized_hadamard,
    rtr_bit_offsets,
    rtr_wpr,
)
from ..common.pread_pool import CPreReadPool


QWEN4_FULL_TABLE_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16"
QWEN4_MTP_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp"
QWEN4_DFLASH2_REPO = "incoai/Qwen4-35B-A3B-DFlash2"


def qwen4_drafter_source(spec, target):
    """Only whole models or GPU-cached splits with a declared companion opt in implicitly."""
    if spec is False or spec == "none":
        return None
    if spec in ("dflash2", QWEN4_DFLASH2_REPO):
        return QWEN4_DFLASH2_REPO
    has_gpu_expert_cache = int(getattr(target, "gpu_expert_cache_mb", 0) or 0) > 0
    if spec is None and ((target.is_split and not has_gpu_expert_cache) or "mtp_repo" not in target.manifest):
        return None
    if spec is None or spec in ("auto", "mtp"):
        source = target.manifest.get("mtp_repo") or QWEN4_MTP_REPO
        local = target.packed_dir / source
        return local if local.is_dir() else source
    return spec


def qwen4_drafter_format(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        bundle = json.loads(manifest_path.read_text())
        fmt = bundle.get("format")
        if fmt == "qwen4-mtp-1":
            # The Hub can return a metadata-only snapshot offline. Check its
            # inventory before either backend starts allocating the layer.
            for name in bundle.get("files", ()):
                if not (directory / name).is_file():
                    raise FileNotFoundError(directory / name)
        return fmt
    cfg_path = directory / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        archs = cfg.get("architectures") or ()
        if "DFlash2DraftModel" in archs:
            weights = directory / "model.safetensors"
            if not weights.is_file():
                raise FileNotFoundError(weights)
            return "qwen4-dflash2-1"
    raise FileNotFoundError(manifest_path)


def load_qwen4_companion(target, source, resolve, load, *, optional=False, revision=None):
    if source is None:
        return None, None
    try:
        path = resolve_with_hub_cache(source, resolve, revision=revision)
        directory = path.parent if path.is_file() else path
        return load(directory, target), directory
    except Exception as error:
        if not optional or not download_unavailable(error):
            raise
        print(f"Native MTP companion {source} is unavailable. Continuing with the Qwen4 target alone. ({error})",
              file=sys.stderr)
        return None, None


class PLETableResolutionError(RuntimeError):
    """The selected table could not be retrieved from the Hub or its cache."""


def local_ple_table_meta(packed_dir: Path) -> dict[str, Any] | None:
    """Return local table metadata when the pack contains table data."""
    meta_path = packed_dir / "ple_ngram_meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if (packed_dir / "ple_ngram.bin").is_file():
        return meta
    if meta.get("format") == "bf16_sharded" and any(
        (packed_dir / shard).is_file() for shard in meta.get("shards", [])
    ):
        return meta
    return None


def resolve_ple_table_dir(
    packed_dir: Path, manifest: dict[str, Any] | None = None, ple_table: str | Path | None = None,
) -> Path | None:
    """Select an explicit table, bundled table, or manifest-declared table, in that order."""
    packed_dir = Path(packed_dir)
    if not ple_table:
        if local_ple_table_meta(packed_dir) is not None:
            return packed_dir
        if manifest is None:
            path = packed_dir / "manifest.json"
            manifest = json.loads(path.read_text()) if path.is_file() else {}
        ple_table = manifest.get("ple_table_repo")
        if not ple_table:
            return None
        # A local manifest can also refer to a sibling table using a relative path.
        local = packed_dir / ple_table
        if local.is_dir():
            return local

    local = Path(ple_table).expanduser()
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(str(ple_table)))
    except Exception as exc:
        raise PLETableResolutionError(
            f"Could not resolve PLE table {str(ple_table)!r} from Hugging Face or its local cache: {exc}"
        ) from exc


def normalize_qwen4_kv(mode: str | None, *, cuda: bool) -> str:
    """Resolve user-facing cache names before allocating any model state."""
    name = ("auto" if mode is None else mode.strip().lower())
    aliases = {"fp16": "bf16", "q8": "q8_0", "q4": "q4_0", "host": "host_q8", "q8_host": "host_q8"}
    name = aliases.get(name, name)
    if not cuda and name == "auto":
        return "bf16"
    supported = ("auto", "bf16", "q8_0", "q4_0", "host_q8") if cuda else ("bf16", "q8_0", "q4_0")
    if name not in supported:
        raise ValueError(f"Unsupported Qwen4 --global-kv {mode!r}. Supported modes are {', '.join(supported)}.")
    return name


@dataclass
class Qwen4Config:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "sigmoid"
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_kv_heads: int = 1
    indexer_n_heads: int = 4
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    eos_token_id: int = 248044
    max_position_embeddings: int = 1048576
    layer_types: tuple[str, ...] = ()
    mrope_section: tuple[int, ...] = MROPE_SECTION
    mtp_rope_theta: float | None = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Qwen4Config:
        tc = cfg.get("text_config", cfg)
        rp = tc.get("rope_parameters", {})
        eos = tc.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = int(eos[0])
        lt = tuple(tc.get("layer_types") or [
            "full_attention" if (i + 1) % int(tc.get("full_attention_interval", 4)) == 0 else "linear_attention"
            for i in range(int(tc.get("num_hidden_layers", 40)))
        ])
        return cls(
            vocab_size=int(tc.get("vocab_size", 248320)),
            hidden_size=int(tc.get("hidden_size", 2048)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", [2])),
            ple_embed_dim=int(tc.get("ple_embed_dim", 2048)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            eos_token_id=int(eos),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            layer_types=lt,
            mrope_section=tuple(rp.get("mrope_section", MROPE_SECTION)),
            mtp_rope_theta=tc.get("mtp", {}).get("rope_theta"),
        )

def read_qwen4_mtp_meta(directory: str | Path, config: Qwen4Config) -> dict:
    """Read the packed layer geometry. The packer keeps the text config in the target."""
    meta = json.loads((Path(directory) / "layer_00_meta.json").read_text())
    experts = meta["experts"]
    actual = experts["hidden_size"], experts["intermediate_size"], experts["num_experts"]
    expected = config.hidden_size, config.moe_intermediate_size, config.num_experts
    if actual != expected:
        raise ValueError(f"Packed MTP expert geometry {actual} disagrees with the target {expected}")
    return meta


FMT_TO_ID = {
    "rtr1": 0, "rtr2": 1, "rtr3": 2, "rtr4": 3,
    "lm4": 4, "lm5": 5, "lm6": 6, "lm8": 7,
    "nvfp4r": 8, "fp16": 9, "mean": 10,
    "rtr1p5": 11, "rtr2p25": 12, "rtr2p5": 13, "rtr2p75": 14, "rtr3p5": 15, "rtr5": 16,
}
ID_TO_FMT = {v: k for k, v in FMT_TO_ID.items()}
PLE_BLOCK_ROWS = 4096


def unpack_signs_np(packed: np.ndarray, n: int | None = None) -> np.ndarray:
    """Unpack bit-packed +/-1 sign array uint8[..., n//8] -> int8[..., n]."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="little")
    if n is not None:
        bits = bits[..., :n]
    return np.where(bits > 0, np.int8(1), np.int8(-1))


def expert_slab_formats(
    format_meta: dict[str, Any] | list[str], format_ids: np.ndarray, slots: np.ndarray, *, split: bool,
) -> tuple[tuple[str, ...], set[str]]:
    """Return resident formats and output-rotation exclusions for both resident and cold experts."""
    entries = format_meta.items() if isinstance(format_meta, dict) else ()
    unrotated = {"nvfp4r"}
    unrotated.update(fmt for fmt, info in entries if isinstance(info, dict) and not info.get("out_rot", True))
    # Split manifests may describe a format whose codes live entirely in the cold blob.
    if split:
        resident = tuple(ID_TO_FMT[int(fid)] for fid in np.unique(format_ids[slots >= 0]))
    else:
        resident = tuple(format_meta)
    return resident, unrotated


def expert_lut_overrides(
    side: str, format_meta: dict[str, Any] | list[str], format_ids: np.ndarray,
    layer_tensors: dict[str, Any], luts: dict[str, Any],
) -> dict[str, Any]:
    """Resolve tables for every routed format, including formats with no resident slots."""
    overrides = {}
    for fid in np.unique(format_ids):
        fmt = ID_TO_FMT[int(fid)]
        info = format_meta.get(fmt, {}) if isinstance(format_meta, dict) else {}
        key = info.get("lut_key") if isinstance(info, dict) else None
        local = f"exp.{side}.{fmt}.lut"
        if key in layer_tensors:
            overrides[fmt] = layer_tensors[key]
        elif key and key != fmt and key in luts:
            overrides[fmt] = luts[key]
        elif local in layer_tensors:
            overrides[fmt] = layer_tensors[local]
        elif key and key != fmt:
            raise KeyError(f"No {side} lookup table {key!r} for {fmt}")
    return overrides


class SplitRouters:
    """Named router weights from steering.safetensors, in the manifest's display order."""

    def __init__(self, steering: dict[str, Any], manifest: dict[str, Any], num_layers: int):
        prefix, suffix = "split.routers.", ".layer_00"
        self.weights = {k[len(prefix):]: v for k, v in steering.items() if k.startswith(prefix)}
        modes = {k[:-len(suffix)] for k in self.weights if k.endswith(suffix)}
        declared = [name for name in manifest.get("router_modes", []) if name in modes]
        self.modes = declared + sorted(modes.difference(declared))
        self.num_layers = num_layers

    def for_mode(self, mode: str) -> list[Any]:
        if mode not in self.modes:
            raise ValueError(f"Unknown router mode {mode!r}; available: {self.modes}")
        try:
            return [self.weights[f"{mode}.layer_{i:02d}"] for i in range(self.num_layers)]
        except KeyError as exc:
            raise ValueError(f"Incomplete router mode {mode!r}: missing {exc.args[0]}") from exc


def fwht_pow2_np(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform along last axis (power-of-2 n)."""
    y = np.array(x, dtype=np.float32, order="C", copy=True)
    n = y.shape[-1]
    dst = np.empty_like(y)
    h = 1
    while h < n:
        src = y.reshape(-1, 2, h)
        out = dst.reshape(-1, 2, h)
        np.add(src[:, 0], src[:, 1], out=out[:, 0])
        np.subtract(src[:, 0], src[:, 1], out=out[:, 1])
        y, dst = dst, y
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(n))
    return y


def unpack_lm_codes_np(packed: np.ndarray, n: int, bits: int) -> np.ndarray:
    """Unpack Lloyd-Max codes [..., *] -> [..., n] int64."""
    if bits == 8:
        return packed.astype(np.int64)
    if bits == 6:
        orig_shape = packed.shape[:-1]
        t = packed.astype(np.int64).reshape(*orig_shape, n // 4, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        idx = np.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 4:
        orig_shape = packed.shape[:-1]
        p = packed.astype(np.int64)
        idx = np.stack([p & 15, (p >> 4) & 15], axis=-1)
        return idx.reshape(*orig_shape, n)
    if bits == 5:
        u = np.ascontiguousarray(packed).view(np.uint32).astype(np.uint64)
        orig_shape = u.shape[:-1]
        u = np.concatenate([u, np.zeros((*orig_shape, 1), dtype=np.uint64)], axis=-1)
        bp = np.arange(n, dtype=np.int64) * 5
        wi, off = bp >> 5, bp & 31
        pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
        return ((pair >> off.astype(np.uint64)) & np.uint64(31)).astype(np.int64)
    raise ValueError(f"Unsupported lm bits={bits}")


@lru_cache(maxsize=64)
def _trellis_indices(n: int, steps: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the word indices and shift amounts across rows with the same packing."""
    bits = rtr_bit_offsets(n, steps)
    return bits >> 5, (bits & 31).astype(np.uint64)


def decode_trellis_np(
    packed_i32: np.ndarray, scales_f16: np.ndarray, lut_f32: np.ndarray, n: int,
    k_or_fmt: int | str | None = None, *, k: int | None = None,
) -> np.ndarray:
    """Decode packed row-wise trellis -> float32 [..., n] in rotated basis."""
    if k_or_fmt is None:
        k_or_fmt = k  # legacy keyword
    elif k is not None:
        raise TypeError("Pass a single trellis width or format")
    if isinstance(k_or_fmt, str):
        steps = PERIODIC_RTR_KSEQ[k_or_fmt]
        wpr = rtr_wpr(n, k_or_fmt)
    elif isinstance(k_or_fmt, (int, np.integer)) and k_or_fmt > 0:
        steps = (int(k_or_fmt),)
        wpr = (n * steps[0] + 31) // 32
    else:
        raise ValueError(f"Expected a trellis format name or positive integer width, got {k_or_fmt!r}")
    u = np.ascontiguousarray(packed_i32).view(np.uint32).astype(np.uint64)
    if u.shape[-1] != wpr:
        raise ValueError(f"Trellis row of {n} columns needs {wpr} words, got {u.shape[-1]}")
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), dtype=np.uint64)], axis=-1)
    wi, off = _trellis_indices(n, steps)
    pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
    states = ((pair >> off) & np.uint64(4095)).astype(np.int64)
    W = np.asarray(lut_f32, dtype=np.float32).reshape(4096)[states]
    return W * np.asarray(scales_f16, dtype=np.float32)[..., None]


def decode_bf16_bytes_np(raw: bytes) -> np.ndarray:
    """Decode raw little-endian bfloat16 bytes -> float32 numpy array."""
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u16 << np.uint32(16)).view(np.float32)


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly `size` bytes at `offset` via `os.pread` (handles short reads on large chunks)."""
    if size <= 0:
        return b""
    first = os.pread(fd, min(size, 1 << 28), offset)
    if len(first) == size:
        return first
    buf = bytearray(size)
    mv = memoryview(buf)
    done = len(first)
    mv[:done] = first
    del first
    while done < size:
        chunk = os.pread(fd, min(size - done, 1 << 28), offset + done)
        if not chunk:
            raise EOFError(f"short pread: got {done} of {size} bytes at offset {offset}")
        n = len(chunk)
        mv[done : done + n] = chunk
        done += n
    return bytes(buf)


class PLETableReader:
    """Read indexed compact tables or fixed-width BF16 shards with parallel pread.

    The RAM budget pins hot frequency buckets in compact tables. BF16 shards
    have no frequency index and always stream with zero pinned bytes.
    """

    def __init__(
        self,
        table_dir: Path | None = None,
        luts: dict[str, np.ndarray] | None = None,
        ram_budget_mb: float = 0.0,
        io_workers: int = 16,
        *,
        packed_dir: Path | None = None,
        luts_np: dict[str, np.ndarray] | None = None,
        ple_ram_mb: float | None = None,
        row_cache_mb: float = 0.0,
    ):
        # The keyword-only aliases keep pre-0.6.2 reader callers compatible.
        if table_dir is None:
            table_dir = packed_dir
        if table_dir is None:
            raise TypeError("PLETableReader requires a table directory")
        self.dir = Path(table_dir)
        self.meta = json.loads((self.dir / "ple_ngram_meta.json").read_text())
        self.num_rows = int(self.meta["num_rows"])
        self.dim = int(self.meta["dim"])
        budget = ram_budget_mb if ple_ram_mb is None else ple_ram_mb
        self.ple_ram_budget_bytes = max(0, int(round(float(budget) * 1e6)))
        self._explicit_row_cache_bytes = max(0, int(round(float(row_cache_mb) * 1e6)))
        self.io_workers = max(1, int(io_workers))
        self._io_pool: ThreadPoolExecutor | None = None
        self._shard_fds: list[int] = []
        self.pinned_buckets: list[int] = []
        self._const_bucket: np.ndarray | None = None
        self._row_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._row_cache_lock = Lock()
        self._row_cache_cap = 0
        self.pinned_bytes = self.ram_hits = self.disk_reads = self.disk_bytes = 0
        try:
            if self.meta.get("format") == "bf16_sharded":
                self._open_shards()
                files = self.meta["shards"]
                row_budget = max(self._explicit_row_cache_bytes, self.ple_ram_budget_bytes)
                self._row_cache_cap = row_budget // max(1, self.dim * 4)
            else:
                self.luts = luts if luts is not None else (luts_np or {})
                self._open_compact()
                files = ["ple_ngram.bin", "ple_ngram_index.bin", "ple_ngram_meta.safetensors"]
                all_pinned = all(
                    em["fmt"] in ("mean", "zero") or kb in self._pinned_mv
                    for kb, em in enumerate(self.buckets)
                )
                row_budget = self._explicit_row_cache_bytes
                if not all_pinned and self.ple_ram_budget_bytes > self.pinned_bytes:
                    row_budget = max(row_budget, self.ple_ram_budget_bytes - self.pinned_bytes)
                self._row_cache_cap = row_budget // max(1, self.dim * 4)
            # Persistent prompt snapshots include PLE activations. Identify the opened
            # table even when a local pack is replaced in-place, without scanning its data.
            stats = [(self.dir / name).stat() for name in ["ple_ngram_meta.json", *files]]
            self.cache_identity = (str(self.dir.resolve()), [(s.st_ino, s.st_size, s.st_mtime_ns) for s in stats])
            if self.io_workers > 1:
                self._io_pool = ThreadPoolExecutor(max_workers=self.io_workers, thread_name_prefix="ple-pread")
        except BaseException:
            self.close()
            raise

    def _open_shards(self) -> None:
        if self.meta.get("dtype") != "bfloat16":
            raise ValueError("bf16_sharded PLE table requires dtype 'bfloat16'")
        self.rows_per_shard = int(self.meta["rows_per_shard"])
        if min(self.num_rows, self.dim, self.rows_per_shard) <= 0:
            raise ValueError("bf16_sharded num_rows, dim and rows_per_shard must be positive")
        self.row_bytes = self.dim * 2
        total_bytes = self.num_rows * self.row_bytes
        if self.meta.get("total_bytes", total_bytes) != total_bytes:
            raise ValueError(f"bf16_sharded total_bytes must be {total_bytes}")
        count = (self.num_rows + self.rows_per_shard - 1) // self.rows_per_shard
        shards = self.meta.get("shards")
        if not isinstance(shards, list) or len(shards) != count or len(set(shards)) != count:
            raise ValueError(f"bf16_sharded table requires {count} distinct shard files")
        for i, name in enumerate(shards):
            fd = os.open(self.dir / name, os.O_RDONLY)
            self._shard_fds.append(fd)
            rows = min(self.rows_per_shard, self.num_rows - i * self.rows_per_shard)
            size = os.fstat(fd).st_size
            if size != rows * self.row_bytes:
                raise ValueError(f"PLE shard {name} has {size} bytes, expected {rows * self.row_bytes}")

    def _open_compact(self) -> None:
        self.block_rows = int(self.meta["block_rows"])
        self.n_buckets = int(self.meta["n_buckets"])
        self.buckets = self.meta["buckets"]
        self._const_bucket = np.array([em["fmt"] in ("mean", "zero") for em in self.buckets], dtype=bool)

        # Load per-bucket signs & mean vectors (~10 KB total) directly via MLX.
        meta_st_path = self.dir / "ple_ngram_meta.safetensors"
        self.bucket_s_in: dict[int, np.ndarray] = {}
        self.bucket_mean: dict[int, np.ndarray] = {}
        import mlx.core as mx

        raw_m = mx.load(str(meta_st_path))
        for k, v in raw_m.items():
            kb = int(k.split(".")[0][1:])
            if k.endswith(".s_in"):
                self.bucket_s_in[kb] = np.array(v, dtype=np.float32)
            elif k.endswith(".mean"):
                self.bucket_mean[kb] = np.array(v.astype(mx.float32), dtype=np.float32)

        # The first batch scatters hashes across most of a compact index.
        # Read ahead during model loading. Keep the multi-GB row data on demand.
        idx_path = self.dir / "ple_ngram_index.bin"
        self._idx_fd = os.open(str(idx_path), os.O_RDONLY)
        idx_size = os.fstat(self._idx_fd).st_size
        self._idx_mm = mmap.mmap(self._idx_fd, idx_size, access=mmap.ACCESS_READ)
        if idx_size <= 256 << 20 and hasattr(self._idx_mm, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
            try:
                self._idx_mm.madvise(mmap.MADV_WILLNEED)
            except OSError:
                pass
        if hasattr(self._idx_mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
            try:
                self._idx_mm.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass
        self.bucket_ids = np.frombuffer(self._idx_mm, dtype=np.uint8, count=self.num_rows, offset=0)
        n_blk = (self.num_rows + self.block_rows - 1) // self.block_rows
        self.block_prefix = np.frombuffer(
            self._idx_mm, dtype=np.uint32, count=n_blk * self.n_buckets, offset=self.num_rows
        ).reshape(n_blk, self.n_buckets)

        # Memory-map ple_ngram.bin read-only (0 private RAM; zero pread syscalls on lookups)
        bin_path = str(self.dir / "ple_ngram.bin")
        self._bin_fd = os.open(bin_path, os.O_RDONLY)
        self._bin_nocache_fd: int | None = None
        if sys.platform == "darwin":
            try:
                import fcntl

                f_nocache = getattr(fcntl, "F_NOCACHE", None)
                if f_nocache is not None:
                    nc_fd = os.open(bin_path, os.O_RDONLY)
                    try:
                        fcntl.fcntl(nc_fd, f_nocache, 1)
                        self._bin_nocache_fd = nc_fd
                    except OSError:
                        os.close(nc_fd)
            except OSError:
                pass
        bin_size = os.fstat(self._bin_fd).st_size
        self._bin_mm: mmap.mmap | None = None
        self._bin_view: np.ndarray | None = None
        self._bucket_views: dict[int, np.ndarray] = {}
        self._cold_nocache_buckets: set[int] = set()
        if bin_size > 0:
            self._bin_mm = mmap.mmap(self._bin_fd, bin_size, access=mmap.ACCESS_READ)
            if hasattr(self._bin_mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                try:
                    self._bin_mm.madvise(mmap.MADV_RANDOM)
                except OSError:
                    pass
            self._bin_view = np.frombuffer(self._bin_mm, dtype=np.uint8)
            for kb, em in enumerate(self.buckets):
                if em["fmt"] in ("mean", "zero"):
                    continue
                rb = int(em.get("row_bytes", 0))
                bo = int(em.get("byte_offset", 0))
                rows = int(em.get("rows", 0))
                nbytes = int(em.get("nbytes", rows * rb))
                if rb > 0 and nbytes >= rb and bo + nbytes <= bin_size:
                    self._bucket_views[kb] = self._bin_view[bo : bo + nbytes].reshape(nbytes // rb, rb)
                    # Large cold tail buckets (>=256 MiB) stream via F_NOCACHE pread during prefill
                    # so 128K-256K prompts never bloat process RSS by gigabytes of cold file pages.
                    if self._bin_nocache_fd is not None and nbytes >= (256 << 20):
                        self._cold_nocache_buckets.add(kb)

        # Optional hot-bucket RAM pinning: preload hottest contiguous prefix b00..bK within ple_ram_mb
        self._pinned_raw: dict[int, bytes] = {}
        self._pinned_mv: dict[int, memoryview] = {}
        if self.ple_ram_budget_bytes > 0:
            for kb, em in enumerate(self.buckets):
                fmt = em["fmt"]
                if fmt in ("mean", "zero"):
                    self.pinned_buckets.append(kb)
                    continue
                row_bytes = int(em.get("row_bytes", 0))
                rows = int(em.get("rows", 0))
                nbytes = int(em.get("nbytes", rows * row_bytes))
                if nbytes <= 0:
                    self.pinned_buckets.append(kb)
                    continue
                if self.pinned_bytes + nbytes > self.ple_ram_budget_bytes:
                    break
                raw = _pread_exact(self._bin_fd, nbytes, int(em["byte_offset"]))
                self._pinned_raw[kb] = raw
                self._pinned_mv[kb] = memoryview(raw)
                self.pinned_buckets.append(kb)
                self.pinned_bytes += nbytes

    def close(self) -> None:
        if getattr(self, "_io_pool", None) is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None
        for fd in self._shard_fds:
            os.close(fd)
        self._shard_fds.clear()
        for mv in getattr(self, "_pinned_mv", {}).values():
            mv.release()
        self._pinned_mv = {}
        self._pinned_raw = {}
        with self._row_cache_lock:
            self._row_cache.clear()
        self.bucket_ids = None
        self.block_prefix = None
        self._bucket_views = {}
        self._bin_view = None
        for attr in ("_bin_mm", "_idx_mm"):
            mm = getattr(self, attr, None)
            if mm is not None:
                setattr(self, attr, None)
                try:
                    mm.close()
                except BufferError:
                    gc.collect()
                    try:
                        mm.close()
                    except BufferError:
                        pass
        if getattr(self, "_idx_fd", None) is not None:
            os.close(self._idx_fd)
            self._idx_fd = None
        if getattr(self, "_bin_fd", None) is not None:
            os.close(self._bin_fd)
            self._bin_fd = None
        if getattr(self, "_bin_nocache_fd", None) is not None:
            os.close(self._bin_nocache_fd)
            self._bin_nocache_fd = None

    def _pread_one(self, req: tuple[int, int]) -> bytes:
        row_bytes, off = req
        return _pread_exact(self._bin_fd, row_bytes, off)

    def _pread_shard_row(self, row: int) -> bytes:
        shard, local_row = divmod(row, self.rows_per_shard)
        return _pread_exact(self._shard_fds[shard], self.row_bytes, local_row * self.row_bytes)

    def _read_rows(self, read: Callable, requests: list) -> list[bytes]:
        """Keep parallel reads in order without scheduling a Python task for every prompt row."""
        pool = self._io_pool
        if pool is None or len(requests) < 2:
            return list(map(read, requests))
        batch = min(128, math.ceil(len(requests) / (2 * self.io_workers)))
        if batch == 1:
            return list(pool.map(read, requests))

        def read_batch(start: int) -> list[bytes]:
            return list(map(read, requests[start : start + batch]))

        batches = pool.map(read_batch, range(0, len(requests), batch))
        return [row for rows in batches for row in rows]

    def lookup_rows(self, row_ids: np.ndarray) -> np.ndarray:
        """Look up arbitrary row_ids [...] -> float32 [..., dim]."""
        ids = np.asarray(row_ids)
        sharded = self.meta.get("format") == "bf16_sharded"
        if ids.size and ids.dtype.kind not in "iu":
            raise TypeError("PLE row IDs must be integers")
        ids = ids.astype(np.int64, copy=False)
        flat = ids.reshape(-1)
        if len(flat) == 0:
            return np.empty((*ids.shape, self.dim), dtype=np.float32)

        # Deduplicate row_ids within batch (common across bigrams/trigrams!)
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq[0] < 0 or uniq[-1] >= self.num_rows:
            raise IndexError(f"PLE row IDs must be in [0, {self.num_rows})")
        if sharded:
            rows = uniq.tolist()
            if self._row_cache_cap > 0:
                uniq_out = np.empty((len(rows), self.dim), dtype=np.float32)
                miss_uis: list[int] = []
                miss_rows: list[int] = []
                with self._row_cache_lock:
                    for ui, r_id in enumerate(rows):
                        cached = self._row_cache.get(r_id)
                        if cached is not None:
                            self._row_cache.move_to_end(r_id)
                            uniq_out[ui] = cached
                            self.ram_hits += 1
                        else:
                            miss_uis.append(ui)
                            miss_rows.append(r_id)
                if miss_rows:
                    raw = b"".join(self._read_rows(self._pread_shard_row, miss_rows))
                    self.disk_reads += len(miss_rows)
                    self.disk_bytes += len(raw)
                    dec = decode_bf16_bytes_np(raw).reshape(-1, self.dim)
                    uniq_out[miss_uis] = dec
                    with self._row_cache_lock:
                        cap = self._row_cache_cap
                        for j, r_id in enumerate(miss_rows):
                            self._row_cache[r_id] = dec[j].copy()
                            self._row_cache.move_to_end(r_id)
                            if len(self._row_cache) > cap:
                                self._row_cache.popitem(last=False)
                return uniq_out[inv].reshape(*ids.shape, self.dim)
            raw = b"".join(self._read_rows(self._pread_shard_row, rows))
            self.disk_reads += len(rows)
            self.disk_bytes += len(raw)
            decoded = decode_bf16_bytes_np(raw).reshape(-1, self.dim)
            return decoded[inv].reshape(*ids.shape, self.dim)
        uniq_out = np.empty((len(uniq), self.dim), dtype=np.float32)

        # Resolve constant mean/zero buckets immediately without per-row rank np.count_nonzero calls.
        uniq_kbs = self.bucket_ids[uniq]
        assert self._const_bucket is not None
        const_mask = self._const_bucket[uniq_kbs]
        if np.any(const_mask):
            for kb in np.unique(uniq_kbs[const_mask]).tolist():
                fmt = self.buckets[kb]["fmt"]
                k_mask = uniq_kbs == kb
                if fmt == "mean":
                    uniq_out[k_mask] = self.bucket_mean[kb]
                else:
                    uniq_out[k_mask] = 0.0

        # Group remaining non-constant rows by bucket (consulting optional decoded-row cache first).
        by_bucket: dict[int, list[tuple[int, int, int]]] = {}
        active_uis = np.flatnonzero(~const_mask)
        if active_uis.size:
            active_rids = uniq[active_uis].tolist()
            active_kbs = uniq_kbs[active_uis].tolist()
            active_ui_list = active_uis.tolist()
            if self._row_cache_cap > 0:
                missed_items: list[tuple[int, int, int]] = []
                with self._row_cache_lock:
                    for ui, r_id, kb in zip(active_ui_list, active_rids, active_kbs):
                        if kb not in self._pinned_mv:
                            cached = self._row_cache.get(r_id)
                            if cached is not None:
                                self._row_cache.move_to_end(r_id)
                                uniq_out[ui] = cached
                                self.ram_hits += 1
                                continue
                        missed_items.append((ui, r_id, kb))
            else:
                missed_items = list(zip(active_ui_list, active_rids, active_kbs))

            block_rows = self.block_rows
            bucket_ids = self.bucket_ids
            block_prefix = self.block_prefix
            for ui, r_id, kb in missed_items:
                bi = r_id // block_rows
                start = bi * block_rows
                prev = int(np.count_nonzero(bucket_ids[start:r_id] == kb))
                loc = int(block_prefix[bi, kb]) + prev
                by_bucket.setdefault(kb, []).append((ui, loc, r_id))

        # Pass 1: resolve RAM-pinned, mmap-backed, and F_NOCACHE cold-tail buckets.
        bucket_mats: dict[int, np.ndarray] = {}
        bucket_raw: dict[int, list[bytes | memoryview]] = {}
        cold_reqs: list[tuple[int, int]] = []
        cold_slices: list[tuple[int, int, int]] = []  # (kb, start_idx, count)
        pool = self._io_pool
        mmap_tasks: list[tuple[int, np.ndarray, np.ndarray]] = []
        nocache_tasks: list[tuple[int, int, int, np.ndarray]] = []  # (kb, base_off, row_bytes, locs)
        prefill_batch = len(active_uis) >= 512
        nocache_fd = self._bin_nocache_fd if prefill_batch else None
        for kb, triples in by_bucket.items():
            em = self.buckets[kb]
            row_bytes = int(em["row_bytes"])
            mv = self._pinned_mv.get(kb)
            if mv is not None:
                bucket_raw[kb] = [mv[loc * row_bytes : (loc + 1) * row_bytes] for _, loc, _ in triples]
                self.ram_hits += len(triples)
            elif nocache_fd is not None and kb in self._cold_nocache_buckets:
                locs = np.fromiter((loc for _, loc, _ in triples), dtype=np.int64, count=len(triples))
                nocache_tasks.append((kb, int(em["byte_offset"]), row_bytes, locs))
                self.disk_reads += len(triples)
                self.disk_bytes += len(triples) * row_bytes
            elif kb in self._bucket_views:
                locs = np.fromiter((loc for _, loc, _ in triples), dtype=np.int64, count=len(triples))
                bview = self._bucket_views[kb]
                mmap_tasks.append((kb, bview, locs))
                self.disk_reads += len(triples)
                self.disk_bytes += len(triples) * row_bytes
            else:
                base_off = int(em["byte_offset"])
                s0 = len(cold_reqs)
                for _, loc, _ in triples:
                    cold_reqs.append((row_bytes, base_off + loc * row_bytes))
                cold_slices.append((kb, s0, len(triples)))
                self.disk_reads += len(triples)
                self.disk_bytes += len(triples) * row_bytes

        if mmap_tasks or nocache_tasks:
            # Always split large buckets across all I/O workers so cold NVMe pages/preads run at
            # QD=16 instead of stalling one worker serially on a multi-gigabyte tail bucket.
            work_items: list[tuple[int, Any]] = []  # (kind: 0=mmap, 1=nocache, payload)
            for kb, bview, locs in mmap_tasks:
                n_loc = len(locs)
                mat = np.empty((n_loc, bview.shape[1]), dtype=np.uint8)
                bucket_mats[kb] = mat
                if pool is not None and n_loc > 1:
                    step = max(1, (n_loc + self.io_workers - 1) // self.io_workers)
                    for s0 in range(0, n_loc, step):
                        work_items.append((0, (bview, locs, mat, s0, min(n_loc, s0 + step))))
                else:
                    work_items.append((0, (bview, locs, mat, 0, n_loc)))
            for kb, base_off, rb, locs in nocache_tasks:
                n_loc = len(locs)
                mat = np.empty((n_loc, rb), dtype=np.uint8)
                bucket_mats[kb] = mat
                if pool is not None and n_loc > 1:
                    step = max(1, (n_loc + self.io_workers - 1) // self.io_workers)
                    for s0 in range(0, n_loc, step):
                        work_items.append((1, (nocache_fd, base_off, rb, locs, mat, s0, min(n_loc, s0 + step))))
                else:
                    work_items.append((1, (nocache_fd, base_off, rb, locs, mat, 0, n_loc)))

            def _exec_ple_chunk(item: tuple[int, Any]) -> None:
                kind, payload = item
                if kind == 0:
                    bview, locs, mat, s0, s1 = payload
                    mat[s0:s1] = bview[locs[s0:s1]]
                else:
                    fd, base_off, rb, locs, mat, s0, s1 = payload
                    mv = memoryview(mat[s0:s1]).cast("B")
                    for i, loc in enumerate(locs[s0:s1].tolist()):
                        off = base_off + loc * rb
                        data = os.pread(fd, rb, off)
                        if len(data) != rb:
                            data = _pread_exact(fd, rb, off)
                        mv[i * rb : (i + 1) * rb] = data

            if pool is not None and len(work_items) > 1:
                for _ in pool.map(_exec_ple_chunk, work_items):
                    pass
            else:
                for item in work_items:
                    _exec_ple_chunk(item)

        if cold_reqs:
            fetched = self._read_rows(self._pread_one, cold_reqs)
            for kb, s0, cnt in cold_slices:
                bucket_raw[kb] = fetched[s0 : s0 + cnt]

        # Small decode batches often touch many buckets. Transform their rows together.
        # Keep large prompt transforms bucket-local to bound scratch space.
        n_active_buckets = len(bucket_mats) + len(bucket_raw)
        combine = len(uniq) <= 256 and n_active_buckets > 1
        rotated = []
        decoded_for_cache: list[tuple[list[int], list[int]]] = []
        for kb, triples in by_bucket.items():
            em = self.buckets[kb]
            fmt = em["fmt"]
            row_bytes = int(em["row_bytes"])
            uis = [u for u, _, _ in triples]
            mat = bucket_mats.get(kb)
            if mat is None:
                buf = b"".join(bucket_raw[kb])
                if fmt == "fp16":
                    uniq_out[uis] = decode_bf16_bytes_np(buf).reshape(len(uis), self.dim)
                    if self._row_cache_cap > 0 and kb not in self._pinned_mv:
                        decoded_for_cache.append((uis, [r for _, _, r in triples]))
                    continue
                mat = np.frombuffer(buf, dtype=np.uint8).reshape(len(uis), row_bytes)
            if fmt == "fp16":
                uniq_out[uis] = decode_bf16_bytes_np(mat.tobytes()).reshape(len(uis), self.dim)
            else:
                c_bytes = np.ascontiguousarray(mat[:, :-2])
                scales = np.ascontiguousarray(mat[:, -2:]).view(np.float16).reshape(len(uis))
                if is_rtr_fmt(fmt):
                    Q = decode_trellis_np(c_bytes.view(np.int32), scales, self.luts[fmt], self.dim, fmt)
                else:
                    k = int(fmt[2:])
                    idx = unpack_lm_codes_np(c_bytes, self.dim, k)
                    Q = self.luts[fmt][idx] * scales.astype(np.float32)[:, None]
                if combine:
                    rotated.append((uis, Q, self.bucket_s_in[kb]))
                else:
                    uniq_out[uis] = fwht_pow2_np(Q) * self.bucket_s_in[kb]
            if self._row_cache_cap > 0 and kb not in self._pinned_mv:
                decoded_for_cache.append((uis, [r for _, _, r in triples]))
        if rotated:
            decoded = fwht_pow2_np(np.concatenate([q for _, q, _ in rotated]))
            start = 0
            for uis, _, signs in rotated:
                end = start + len(uis)
                uniq_out[uis] = decoded[start:end] * signs
                start = end
        if decoded_for_cache:
            with self._row_cache_lock:
                cap = self._row_cache_cap
                for uis, rids in decoded_for_cache:
                    for ui, r_id in zip(uis, rids):
                        self._row_cache[r_id] = uniq_out[ui].copy()
                        self._row_cache.move_to_end(r_id)
                        if len(self._row_cache) > cap:
                            self._row_cache.popitem(last=False)

        return uniq_out[inv].reshape(*ids.shape, self.dim)


def compute_qwen4_ngram_ids_np(
    input_ids: np.ndarray,
    prev_ctx: np.ndarray,
    layer_multipliers: np.ndarray,
    head_vocab_sizes: np.ndarray,
    head_offsets: np.ndarray,
    eos_token_id: int,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy implementation of `Qwen4MoeTextNGramEmbedding` hashing.

    Args:
      input_ids: int64 [B, T]
      prev_ctx:  int64 [B, ngram_size - 1] (eos-filled initially)
    Returns:
      (ngram_ids: int64 [B, T, (ngram_size - 1) * heads_per_ngram], new_ctx: int64 [B, ngram_size - 1])
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    ctx_len = ngram_size - 1
    hist = np.concatenate([np.asarray(prev_ctx, dtype=np.int64), ids], axis=1)
    new_ctx = hist[:, -ctx_len:].copy()
    mult = np.asarray(layer_multipliers, dtype=np.int64)
    vsizes = np.asarray(head_vocab_sizes, dtype=np.int64)
    offsets = np.asarray(head_offsets, dtype=np.int64)

    # Each longer n-gram adds one XOR term. Once a shift encounters EOS,
    # its older positions must also be EOS, including across chunk boundaries.
    result = np.empty((*ids.shape, ctx_len * heads_per_ngram), dtype=np.int64)
    mixed = ids * mult[0]
    previous = None
    for shift in range(1, ngram_size):
        earlier = hist[:, ctx_len - shift : -shift]
        previous = earlier if previous is None else np.where(previous == eos_token_id, eos_token_id, earlier)
        mixed ^= previous * mult[shift]
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        out = result[..., heads]
        np.remainder(mixed[..., None], vsizes[heads], out=out)
        out += offsets[heads]
    return result, new_ctx


@dataclass(slots=True)
class _ColdRecord:
    raw: bytes | memoryview
    parsed: dict[str, Any] | None = None

    def retain(self):
        # A view into a staging batch would keep every expert in that batch alive.
        if isinstance(self.raw, memoryview):
            self.raw = bytes(self.raw)
        return self


def _read_cold_into(fd, target, offset):
    """Fill one disjoint region in the batch, including after short reads."""
    if not hasattr(os, "preadv"):
        target[:] = _pread_exact(fd, len(target), offset)
        return
    while target:
        n = os.preadv(fd, [target], offset)
        if not n:
            raise EOFError(f"short pread at offset {offset}")
        target = target[n:]
        offset += n


_DEFAULT_READ_COLD_INTO = _read_cold_into


def adaptive_cold_cache_bytes(
    *,
    pending_kv_bytes: int = 0,
    total_cold_bytes: int = 0,
    active_bytes: int | None = None,
    working_set_bytes: int | None = None,
    scratch_reserve_bytes: int = 768 << 20,
    system_headroom_bytes: int = 2 << 30,
    min_bytes: int = 256 << 20,
    max_bytes: int | None = None,
) -> int:
    """Compute a memory-aware cold-expert residency budget from Apple Silicon working-set headroom."""
    if working_set_bytes is None or active_bytes is None:
        try:
            import mlx.core as mx

            info = mx.device_info() or {}
            if working_set_bytes is None:
                working_set_bytes = int(info.get("max_recommended_working_set_size", 0) or 0)
                if working_set_bytes <= 0:
                    mem_total = int(info.get("memory_size", 0) or 0)
                    working_set_bytes = int(mem_total * 0.75) if mem_total > 0 else 0
            if active_bytes is None:
                active_bytes = int(mx.get_active_memory())
        except Exception:
            working_set_bytes = working_set_bytes or 0
            active_bytes = active_bytes or 0
    if working_set_bytes <= 0:
        budget = int(min_bytes)
    else:
        cap = int(max_bytes) if max_bytes is not None else ((4 << 30) if working_set_bytes >= (22 << 30) else (2 << 30))
        available = int(working_set_bytes) - int(active_bytes) - int(pending_kv_bytes) - int(scratch_reserve_bytes) - int(system_headroom_bytes)
        budget = max(int(min_bytes), min(cap, int(available * 0.5))) if available > 0 else int(min_bytes)
    if total_cold_bytes > 0:
        budget = min(budget, int(total_cold_bytes))
    return max(0, budget)


class _LayerAdmission:
    """Keep frequently routed experts per layer, separating decode hotness from prefill scans."""

    def __init__(self, layer, entries, limit):
        self.layer = int(layer)
        self.sizes = {(layer, i): int(entry["nbytes"]) for i, entry in entries.items()}
        self.limit = max(0, int(limit))
        n = len(entries)
        self.decode_scores = np.zeros(n, dtype=np.float32)
        self.prefill_scores = np.zeros(n, dtype=np.float32)
        self.scores = self.decode_scores  # Alias for telemetry/tests.
        self.slots = {key: i for i, key in enumerate(self.sizes)}
        sizes_arr = np.array(list(self.sizes.values()), dtype=np.float32) if n else np.ones(1, dtype=np.float32)
        mean_sz = float(sizes_arr.mean()) if n else 1.0
        self._norm_inv = mean_sz / np.maximum(sizes_arr, 1.0)
        self.resident: dict[tuple[int, int], _ColdRecord] = {}
        self.used = 0

    def _priority(self, key: tuple[int, int]) -> tuple[int, float]:
        idx = self.slots[key]
        d = float(self.decode_scores[idx])
        p = float(self.prefill_scores[idx])
        scale = float(self._norm_inv[idx])
        if d > 1e-4:
            return (1, d * scale)
        return (0, p * scale)

    def record_routing(self, unique_ids, counts, *, is_prefill: bool) -> None:
        """Update routing frequency once per layer invocation from actual counts."""
        layer = self.layer
        slots = self.slots
        if is_prefill:
            self.prefill_scores *= 0.5
            for eid, cnt in zip(np.asarray(unique_ids).tolist(), np.asarray(counts).tolist()):
                idx = slots.get((layer, int(eid)))
                if idx is not None:
                    self.prefill_scores[idx] += float(cnt)
        else:
            self.decode_scores *= 0.625
            for eid, cnt in zip(np.asarray(unique_ids).tolist(), np.asarray(counts).tolist()):
                idx = slots.get((layer, int(eid)))
                if idx is not None:
                    self.decode_scores[idx] += float(cnt)

    def _rebalance(self, candidates: dict[tuple[int, int], _ColdRecord]) -> int:
        keep: dict[tuple[int, int], _ColdRecord] = {}
        used = 0
        limit = self.limit
        if limit > 0 and candidates:
            for key in sorted(candidates, key=self._priority, reverse=True):
                size = self.sizes[key]
                if used + size <= limit:
                    keep[key] = candidates[key].retain()
                    used += size
        delta = used - self.used
        self.used, self.resident = used, keep
        return delta

    def set_limit(self, new_limit: int) -> int:
        self.limit = max(0, int(new_limit))
        if self.used <= self.limit:
            return 0
        return self._rebalance(self.resident)

    def update(
        self,
        records: dict[tuple[int, int], _ColdRecord],
        *,
        update_scores: bool = True,
        key_counts: dict[tuple[int, int], int] | None = None,
    ) -> int:
        if update_scores and records:
            self.decode_scores *= 0.625
            if key_counts is not None:
                for key, cnt in key_counts.items():
                    idx = self.slots.get(key)
                    if idx is not None:
                        self.decode_scores[idx] += float(cnt)
            else:
                self.decode_scores[[self.slots[key] for key in records]] += 1.0
        return self._rebalance(self.resident | records)


class ColdExpertBlobStore:
    """Read aligned expert records concurrently outside cache locks with adaptive residency."""

    def __init__(
        self,
        packed_dir: Path,
        layer_metas: list[dict[str, Any]],
        max_cache_bytes: int = 256 * 1024 * 1024,
        *,
        cache_by_layer: bool = False,
        adaptive: bool = False,
    ):
        self.dir = Path(packed_dir)
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self.cache_by_layer = bool(cache_by_layer)
        self.adaptive = bool(adaptive)
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._active_reads = 0
        self._closed = False
        self._readers = ThreadPoolExecutor(max_workers=6, thread_name_prefix="cold-expert")
        self._c_pool: CPreReadPool | None = None
        if os.environ.get("LAMQ_DISABLE_C_PREAD", "0") != "1":
            try:
                self._c_pool = CPreReadPool(num_workers=int(os.environ.get("LAMQ_QWEN4_PREAD_WORKERS", "8")))
            except Exception:
                self._c_pool = None
        self.cur_bytes = 0
        self._cache: OrderedDict[tuple[int, int], _ColdRecord] = OrderedDict()
        self._fds: dict[int, int] = {}
        self._cold_paths: dict[int, str] = {}
        self._dir_fds: dict[int, int] = {}
        self._ubc_fds: dict[int, int] = {}
        self._ubc_sets: dict[int, set[int]] = {}
        self._dual_fd_enabled = os.environ.get("LAMQ_QWEN4_DUAL_FD", "1") != "0"
        self._dual_fd_configured = False
        self._mmaps: dict[int, mmap.mmap] = {}
        self._mm_views: dict[int, np.ndarray] = {}
        self._mm_sizes: dict[int, int] = {}
        self._mm_offsets: dict[int, dict[int, tuple[int, int]]] = {}
        self._page_mask = max(4096, mmap.PAGESIZE) - 1
        self._stage_bufs: list[np.ndarray | None] = [None, None]
        self._stage_fences: list[Any] = [None, None]
        self._stage_idx = 0
        self._stage_max_bytes = 28 << 20
        self._in_prefill_staging = False
        self._cold_io_hint = False
        self._io_ema_ms = 0.0
        self._rdahead_disabled = False
        self._index: dict[int, dict[int, dict[str, Any]]] = {}
        self._admission: dict[int, _LayerAdmission] = {}
        self._total_cold_bytes = 0
        self.gpu_expert_cache_per_layer_bytes = 0
        self._working_set_bytes: int | None = None
        self._io_pressure_tier = 0
        self._nocache_active = False
        self._miss_stage_buf: np.ndarray | None = None
        self.hits = 0
        self.misses = 0
        self.bytes_read = 0

        try:
            for li, m in enumerate(layer_metas):
                exp = m.get("experts", {})
                cfile = exp.get("cold_file")
                if cfile:
                    cpath = str(self.dir / cfile)
                    fd = os.open(cpath, os.O_RDONLY)
                    self._fds[li] = fd
                    self._cold_paths[li] = cpath
                    idx = {int(k): v for k, v in exp.get("cold_index", {}).items()}
                    self._index[li] = idx
                    self._mm_offsets[li] = {e: (int(v["offset"]), int(v["nbytes"])) for e, v in idx.items()}
                    self._total_cold_bytes += sum(int(v["nbytes"]) for v in idx.values())
                    st_size = os.fstat(fd).st_size
                    if st_size > 0:
                        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                        self._mmaps[li] = mm
                        self._mm_views[li] = np.frombuffer(mm, dtype=np.uint8)
                        self._mm_sizes[li] = st_size
            if cache_by_layer and self.max_cache_bytes > 0 and self._index:
                share = self.max_cache_bytes // len(self._index)
                self._admission = {li: _LayerAdmission(li, index, share) for li, index in self._index.items()}
        except Exception:
            self.close()
            raise

    def set_max_cache_bytes(self, max_cache_bytes: int) -> None:
        """Resize the cold-expert cache budget dynamically, trimming over-limit experts immediately."""
        limit = max(0, int(max_cache_bytes))
        with self._lock:
            self.max_cache_bytes = limit
            if self.cache_by_layer and self._index:
                if limit <= 0:
                    self._admission.clear()
                    self.cur_bytes = 0
                    return
                share = limit // len(self._index)
                if not self._admission:
                    self._admission = {li: _LayerAdmission(li, index, share) for li, index in self._index.items()}
                else:
                    for adm in self._admission.values():
                        self.cur_bytes += adm.set_limit(share)
            else:
                while self.cur_bytes > limit and self._cache:
                    (layer, expert), _ = self._cache.popitem(last=False)
                    self.cur_bytes -= self._index[layer][expert]["nbytes"]

    def adapt_budget(
        self,
        *,
        pending_kv_bytes: int = 0,
        active_bytes: int | None = None,
        working_set_bytes: int | None = None,
    ) -> int:
        """Recompute and apply the adaptive cold-expert cache budget for current memory headroom."""
        target = adaptive_cold_cache_bytes(
            pending_kv_bytes=pending_kv_bytes,
            total_cold_bytes=self._total_cold_bytes,
            active_bytes=active_bytes,
            working_set_bytes=working_set_bytes,
        )
        # Always shrink promptly when pressure rises; grow when headroom increases meaningfully.
        if target < self.max_cache_bytes or (target - self.max_cache_bytes) >= (64 << 20):
            self.set_max_cache_bytes(target)
        return self.max_cache_bytes

    def begin_layer(self, layer_idx: int, unique_ids, counts, *, is_prefill: bool) -> None:
        """Record full-layer routing counts once per layer invocation before batch reads."""
        with self._lock:
            adm = self._admission.get(layer_idx)
            if adm is not None:
                adm.record_routing(unique_ids, counts, is_prefill=is_prefill)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            while self._active_reads > 0:
                self._cond.wait()
            c_pool = self._c_pool
            self._c_pool = None
            readers = self._readers
            mmaps = list(self._mmaps.values())
            fds = list(self._fds.values()) + list(self._dir_fds.values()) + list(self._ubc_fds.values())
            self._mmaps.clear()
            self._mm_views.clear()
            self._mm_sizes.clear()
            self._mm_offsets.clear()
            self._stage_fences = [None, None]
            self._stage_bufs = [None, None]
            self._miss_stage_buf = None
            self._fds.clear()
            self._cold_paths.clear()
            self._dir_fds.clear()
            self._ubc_fds.clear()
            self._ubc_sets.clear()
            self._dual_fd_configured = False
            self._cache.clear()
            self._admission.clear()
            self.cur_bytes = 0
            self._io_pressure_tier = 0
            self._nocache_active = False
            self._rdahead_disabled = False
            self._io_ema_ms = 0.0
        if c_pool is not None:
            c_pool.close()
        readers.shutdown(wait=True)
        for mm in mmaps:
            try:
                mm.close()
            except BufferError:
                gc.collect()
                try:
                    mm.close()
                except BufferError:
                    pass
        for fd in fds:
            os.close(fd)

    def _memory_pressure_bytes(self) -> tuple[int, int]:
        """Return `(active_metal_bytes, working_set_bytes)` for adaptive cold-I/O pressure checks."""
        try:
            import mlx.core as mx

            if self._working_set_bytes is None:
                info = mx.device_info() or {}
                ws = int(info.get("max_recommended_working_set_size", 0) or 0)
                if ws <= 0:
                    mem_total = int(info.get("memory_size", 0) or 0)
                    ws = int(mem_total * 0.75) if mem_total > 0 else 0
                self._working_set_bytes = ws
            return int(mx.get_active_memory()), int(self._working_set_bytes)
        except Exception:
            return 0, 0

    def _release_mmap_pages(self) -> None:
        """Advise the OS kernel that resident cold-file mmap pages can be reclaimed."""
        advice = getattr(mmap, "MADV_DONTNEED", None)
        if advice is None:
            return
        for mm in self._mmaps.values():
            if hasattr(mm, "madvise"):
                try:
                    mm.madvise(advice)
                except OSError:
                    pass

    def _set_fd_nocache(self, enable: bool) -> None:
        """Toggle Darwin `F_NOCACHE` on cold file descriptors and reclaim mmap pages on activation."""
        if enable == self._nocache_active:
            return
        f_nocache = getattr(fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None) if fcntl is not None else None
        if f_nocache is not None:
            flag = 1 if enable else 0
            for fd in self._fds.values():
                try:
                    fcntl.fcntl(fd, f_nocache, flag)
                except OSError:
                    pass
        self._nocache_active = enable
        if enable:
            self._release_mmap_pages()

    def _disable_fd_rdahead(self) -> None:
        """Disable Darwin speculative kernel read-ahead on random-access cold expert files once."""
        if self._rdahead_disabled:
            return
        self._rdahead_disabled = True
        f_rdahead = getattr(fcntl, "F_RDAHEAD", 45 if sys.platform == "darwin" else None) if fcntl is not None else None
        if f_rdahead is not None:
            for fd in self._fds.values():
                try:
                    fcntl.fcntl(fd, f_rdahead, 0)
                except OSError:
                    pass

    def _ensure_dual_fd_configured(self) -> bool:
        """Lazily open Exclusive Dual-FD pair (`fd_dir` F_NOCACHE=1, `fd_ubc` F_NOCACHE=0) without mutating adaptive `_fds`."""
        if not self._dual_fd_enabled or not self._cold_paths or self.gpu_expert_cache_per_layer_bytes <= 0:
            return False
        if not self._dual_fd_configured:
            self._dual_fd_configured = True
            f_nocache = getattr(fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None) if fcntl is not None else None
            f_rdahead = getattr(fcntl, "F_RDAHEAD", 45 if sys.platform == "darwin" else None) if fcntl is not None else None
            for li, cpath in self._cold_paths.items():
                try:
                    fd_d = os.open(cpath, os.O_RDONLY)
                    fd_u = os.open(cpath, os.O_RDONLY)
                except OSError:
                    continue
                if fcntl is not None:
                    if f_nocache is not None:
                        try:
                            fcntl.fcntl(fd_d, f_nocache, 1)
                        except OSError:
                            pass
                    if f_rdahead is not None:
                        for fd_i in (fd_d, fd_u):
                            try:
                                fcntl.fcntl(fd_i, f_rdahead, 0)
                            except OSError:
                                pass
                self._dir_fds[li] = fd_d
                self._ubc_fds[li] = fd_u
        return bool(self._dir_fds and self._ubc_fds)

    def set_ubc_experts(self, layer_idx: int, expert_ids: set[int]) -> None:
        """Assign the disjoint Rank-2 warm expert set routed through `fd_ubc` for layer `layer_idx`."""
        self._ensure_dual_fd_configured()
        self._ubc_sets[int(layer_idx)] = set(expert_ids)

    def ubc_budget_bytes_per_layer(self) -> int:
        """Return safe per-layer Exclusive XNU UBC L2 budget (0 MB process phys_footprint)."""
        if not self._dual_fd_enabled or not self._cold_paths or not self._index:
            return 0
        env_mb = os.environ.get("LAMQ_QWEN4_UBC_MB")
        if env_mb is not None:
            tot_mb = max(0, int(env_mb))
            return (tot_mb << 20) // max(1, len(self._index))
        active, ws = self._memory_pressure_bytes()
        if ws <= 0:
            return 0
        # Use up to 55% of remaining working-set headroom for Rank-2 UBC L2 (never pushing into swap).
        headroom = max(0, int(ws) - int(active) - (2 << 30))
        if headroom <= (512 << 20):
            return 0
        total_ubc = min(int(headroom * 0.55), max(0, self._total_cold_bytes - self.gpu_expert_cache_per_layer_bytes * len(self._index)))
        return total_ubc // max(1, len(self._index))

    def _select_fd(self, layer_idx: int, expert_id: int, *, prefer_ubc: bool = False) -> int:
        """Route Rank-2 warm experts to `fd_ubc` and Rank-1/Rank-3 experts to `fd_dir` under memory pressure."""
        if self._io_pressure_tier >= 1:
            ubc_set = self._ubc_sets.get(layer_idx)
            if ubc_set is not None and self._dual_fd_enabled and layer_idx in self._ubc_fds and layer_idx in self._dir_fds:
                return self._ubc_fds[layer_idx] if expert_id in ubc_set else self._dir_fds[layer_idx]
        return self._fds[layer_idx]

    def submit_lookahead_p1(self, layer_idx: int, expert_id: int, dst_u8: np.ndarray) -> int:
        """Enqueue a non-blocking P1 speculative lookahead read into `dst_u8`."""
        if self._c_pool is None or self._closed:
            return -1
        offs_map = self._mm_offsets.get(layer_idx)
        if offs_map is None:
            return -1
        info = offs_map.get(int(expert_id))
        if info is None:
            return -1
        off, nb = info
        if dst_u8.size < nb:
            return -1
        fd = self._select_fd(layer_idx, int(expert_id), prefer_ubc=True)
        return self._c_pool.submit_p1(fd, off, dst_u8, nb)

    def poll_lookahead_done(self, job_id: int) -> bool:
        return self._c_pool.poll_done(job_id) if self._c_pool is not None else False

    def wait_lookahead_job(self, job_id: int) -> None:
        if self._c_pool is not None:
            self._c_pool.wait_job(job_id)

    def cancel_lookahead_job(self, job_id: int) -> bool:
        return self._c_pool.try_cancel_or_reclaim(job_id) if self._c_pool is not None else True

    def drain_lookahead(self) -> None:
        if self._c_pool is not None:
            self._c_pool.drain()

    def _update_io_pressure(self) -> int:
        """Classify unified-memory pressure for dynamic GPU caches (0=low, 1=moderate, 2=high/nocache)."""
        if self.gpu_expert_cache_per_layer_bytes <= 0 or self._total_cold_bytes <= 0:
            if self._nocache_active:
                self._set_fd_nocache(False)
            self._io_pressure_tier = 0
            return 0
        self._disable_fd_rdahead()
        active, ws = self._memory_pressure_bytes()
        if ws <= 0:
            if self._nocache_active:
                self._set_fd_nocache(False)
            self._io_pressure_tier = 0
            return 0
        if self._nocache_active:
            high = active > int(ws * 0.60)
        else:
            high = active > int(ws * 0.65)
        if high:
            tier = 2
        elif active > int(ws * 0.55) or (active + self._total_cold_bytes) > int(ws * 1.02):
            tier = 1
        else:
            tier = 0
        self._set_fd_nocache(tier == 2)
        self._io_pressure_tier = tier
        return tier

    def is_cold_io_likely(self) -> bool:
        """Return True when recent cold expert reads are hitting slow storage rather than warm RAM."""
        if self.gpu_expert_cache_per_layer_bytes <= 0:
            return False
        self._update_io_pressure()
        return self._io_ema_ms > 0.5

    def get_miss_stage_buffer(self, nbytes: int) -> np.ndarray:
        """Return a reusable CPU-only scratch buffer for overlapping NVMe reads with Metal GPU work."""
        buf = self._miss_stage_buf
        if buf is None or buf.size < nbytes:
            alloc = max(int(nbytes), 4 << 20)
            buf = np.empty(alloc, dtype=np.uint8)
            self._miss_stage_buf = buf
        return buf[:nbytes]

    @contextmanager
    def prefill_staging(self, max_bytes: int = 128 << 20, wait_fn: Callable[[Any], None] | None = None):
        """Temporarily allow 2-slot reusable staging up to `max_bytes` during prefill, then release."""
        prev = self._stage_max_bytes
        prev_in = self._in_prefill_staging
        self._stage_max_bytes = max(prev, int(max_bytes))
        self._in_prefill_staging = True
        try:
            yield
        finally:
            self._in_prefill_staging = prev_in
            for i in range(len(self._stage_bufs)):
                fence = self._stage_fences[i]
                if fence is not None:
                    if wait_fn is not None:
                        wait_fn(fence)
                    self._stage_fences[i] = None
                buf = self._stage_bufs[i]
                if buf is not None and buf.size > prev:
                    self._stage_bufs[i] = None
            self._stage_max_bytes = prev
            if self.gpu_expert_cache_per_layer_bytes > 0:
                if self._update_io_pressure() >= 1:
                    self._release_mmap_pages()

    def set_stage_fence(self, slot: int | None, fence: Any) -> None:
        """Record the MLX output array that must finish before `slot` is overwritten."""
        if slot is not None:
            self._stage_fences[slot] = fence

    def read_experts_staged(
        self,
        layer_idx: int,
        unique_ids,
        *,
        wait_fn: Callable[[Any], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int | None]:
        """Copy distinct cold experts from read-only mmap into a reusable low-RAM staging ring."""
        src = self._mm_views.get(layer_idx)
        mm = self._mmaps.get(layer_idx)
        if src is None or mm is None:
            raw, offsets = self.get_experts_packed(layer_idx, unique_ids, update_admission=False)
            return raw, offsets, None

        eids = [int(e) for e in unique_ids]
        n_exp = len(eids)
        offs_map = self._mm_offsets[layer_idx]
        offsets = np.empty(n_exp, dtype=np.int64)
        jobs: list[tuple[int, int, int]] = []
        pos = 0
        for i, e in enumerate(eids):
            off, nb = offs_map[e]
            offsets[i] = pos
            jobs.append((pos, off, nb))
            pos += nb

        total = pos
        if total <= self._stage_max_bytes:
            slot = self._stage_idx
            self._stage_idx ^= 1
            fence = self._stage_fences[slot]
            if fence is not None:
                if wait_fn is not None:
                    wait_fn(fence)
                self._stage_fences[slot] = None
            buf = self._stage_bufs[slot]
            if buf is None or buf.size < total:
                gran = (16 << 20) if total > (28 << 20) else (4 << 20)
                alloc = min(self._stage_max_bytes, ((total + gran - 1) // gran) * gran)
                buf = np.empty(max(alloc, total, 4 << 20), dtype=np.uint8)
                self._stage_bufs[slot] = buf
            dst = buf[:total]
        else:
            slot = None
            dst = np.empty(total, dtype=np.uint8)

        # Use C11 8-worker priority pread pool for Tier 2 (F_NOCACHE=1) prefill waves; keep
        # zero-syscall mmap memcpy for Tier 0/1 warm prefill waves to avoid vnode lock contention.
        tier = self._update_io_pressure() if self.gpu_expert_cache_per_layer_bytes > 0 else 0
        fd = self._fds.get(layer_idx)
        t_cp = time.perf_counter()
        use_c_pool = (
            self._c_pool is not None
            and fd is not None
            and _read_cold_into is _DEFAULT_READ_COLD_INTO
            and self.gpu_expert_cache_per_layer_bytes > 0
            and tier >= 2
        )
        if use_c_pool:
            c_jobs = [
                (self._select_fd(layer_idx, eids[i], prefer_ubc=(tier < 2)), o, dst[p : p + n], n)
                for i, (p, o, n) in enumerate(jobs)
            ]
            self._c_pool.read_batch_p0(c_jobs)
        elif tier >= 2 and fd is not None and hasattr(os, "preadv"):
            mv = memoryview(dst)
            if n_exp >= 2:
                n_workers = min(6, n_exp)
                chunk = (n_exp + n_workers - 1) // n_workers
                slices = [jobs[i : i + chunk] for i in range(0, n_exp, chunk)]

                def _pread_chunk(sub: list[tuple[int, int, int]]) -> None:
                    for p, o, n in sub:
                        _read_cold_into(fd, mv[p : p + n], o)

                for _ in self._readers.map(_pread_chunk, slices):
                    pass
            else:
                p, o, n = jobs[0]
                _read_cold_into(fd, mv[p : p + n], o)
            mv.release()
        else:
            use_pool = n_exp >= 8 or (self._cold_io_hint and n_exp >= 2)
            if use_pool:
                n_workers = min(6, n_exp)
                chunk = (n_exp + n_workers - 1) // n_workers
                slices = [jobs[i : i + chunk] for i in range(0, n_exp, chunk)]

                def _copy_chunk(sub: list[tuple[int, int, int]]) -> None:
                    for p, o, n in sub:
                        dst[p : p + n] = src[o : o + n]

                for _ in self._readers.map(_copy_chunk, slices):
                    pass
            else:
                for p, o, n in jobs:
                    dst[p : p + n] = src[o : o + n]
        dt_ms = (time.perf_counter() - t_cp) * 1000.0
        self._cold_io_hint = dt_ms > 0.5
        self._io_ema_ms = 0.5 * self._io_ema_ms + 0.5 * dt_ms

        self.misses += n_exp
        self.bytes_read += total
        return dst, offsets, slot

    def read_experts_into(
        self,
        layer_idx: int,
        requests: list[tuple[int, np.ndarray]],
        *,
        direct_dma: bool = False,
    ) -> None:
        """Copy distinct cold experts directly from Exclusive Dual-FD C11 pread pool or mmap into dst slices."""
        if not requests:
            return
        src = self._mm_views.get(layer_idx)
        offs_map = self._mm_offsets.get(layer_idx)
        if src is None or offs_map is None:
            eids = [int(e) for e, _ in requests]
            raw, offsets = self.get_experts_packed(layer_idx, eids, update_admission=False)
            index = self._index[layer_idx]
            for i, (e, dst) in enumerate(requests):
                nb = int(index[int(e)]["nbytes"])
                o = int(offsets[i])
                dst[:nb] = raw[o : o + nb]
            return

        n_exp = len(requests)
        jobs: list[tuple[int, np.ndarray, int, int]] = []
        total = 0
        for e, dst in requests:
            ei = int(e)
            off, nb = offs_map[ei]
            jobs.append((ei, dst, off, nb))
            total += nb

        tier = self._update_io_pressure()
        fd = self._fds.get(layer_idx)
        t_cp = time.perf_counter()
        use_c_pool = (
            self._c_pool is not None
            and fd is not None
            and _read_cold_into is _DEFAULT_READ_COLD_INTO
            and self.gpu_expert_cache_per_layer_bytes > 0
            and (direct_dma or tier >= 1 or n_exp >= 2)
        )
        if use_c_pool:
            if (
                direct_dma
                and self._dual_fd_enabled
                and self._ensure_dual_fd_configured()
                and layer_idx in self._dir_fds
            ):
                fd_d = self._dir_fds[layer_idx]
                c_jobs = [(fd_d, o, dst, n) for _, dst, o, n in jobs]
            else:
                c_jobs = [
                    (self._select_fd(layer_idx, ei, prefer_ubc=(tier < 2)), o, dst, n)
                    for ei, dst, o, n in jobs
                ]
            self._c_pool.read_batch_p0(c_jobs)
        else:
            use_preadv = (
                fd is not None
                and hasattr(os, "preadv")
                and (tier >= 1 or (self._cold_io_hint and n_exp >= 2))
            )
            if use_preadv:
                if n_exp >= 2:
                    n_workers = min(6, n_exp)
                    chunk = (n_exp + n_workers - 1) // n_workers
                    slices = [jobs[i : i + chunk] for i in range(0, n_exp, chunk)]

                    def _pread_chunk(sub: list[tuple[int, np.ndarray, int, int]]) -> None:
                        for _, dst, o, n in sub:
                            _read_cold_into(fd, memoryview(dst)[:n], o)

                    for _ in self._readers.map(_pread_chunk, slices):
                        pass
                else:
                    _, dst, o, n = jobs[0]
                    _read_cold_into(fd, memoryview(dst)[:n], o)
            else:
                use_pool = n_exp >= 8 or (self._cold_io_hint and n_exp >= 2)
                if use_pool:
                    n_workers = min(6, n_exp)
                    chunk = (n_exp + n_workers - 1) // n_workers
                    slices = [jobs[i : i + chunk] for i in range(0, n_exp, chunk)]

                    def _copy_chunk(sub: list[tuple[int, np.ndarray, int, int]]) -> None:
                        for _, dst, o, n in sub:
                            dst[:n] = src[o : o + n]

                    for _ in self._readers.map(_copy_chunk, slices):
                        pass
                else:
                    for _, dst, o, n in jobs:
                        dst[:n] = src[o : o + n]
        dt_ms = (time.perf_counter() - t_cp) * 1000.0
        self._cold_io_hint = dt_ms > 0.5
        self._io_ema_ms = 0.5 * self._io_ema_ms + 0.5 * dt_ms

        self.misses += n_exp
        self.bytes_read += total

    def get_expert_raw(self, layer_idx: int, expert_id: int) -> dict[str, Any]:
        """Return a parsed NumPy record for one cold expert."""
        return self.get_experts_raw(layer_idx, [expert_id])[0]

    def get_experts_raw(self, layer_idx: int, expert_ids, *, update_admission: bool = True) -> list[dict[str, Any]]:
        """Read independent misses concurrently outside cache locks and return records in router order."""
        keys = [(layer_idx, int(e)) for e in expert_ids]
        records = self._fetch(layer_idx, keys, update_admission=update_admission)
        for key, record in records.items():
            if record.parsed is None:
                record.parsed = self._parse(self._index[layer_idx][key[1]], record.raw)
        return [records[key].parsed for key in keys]

    def get_experts_packed(
        self,
        layer_idx: int,
        unique_ids,
        *,
        update_admission: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read distinct experts into one contiguous byte buffer outside cache locks."""
        keys = [(layer_idx, int(e)) for e in unique_ids]
        if len(set(keys)) != len(keys):
            raise ValueError("Packed expert IDs must be unique")
        index = self._index[layer_idx]
        offsets = np.cumsum([0] + [index[e]["nbytes"] for _, e in keys], dtype=np.int64)
        batch = np.empty(int(offsets[-1]), dtype=np.uint8)
        data = memoryview(batch)
        targets = {key: data[offsets[i]:offsets[i + 1]] for i, key in enumerate(keys)}
        self._fetch(layer_idx, keys, targets, update_admission=update_admission)
        return batch, offsets[:-1]

    def _fetch(self, layer_idx, keys, targets=None, *, update_admission: bool = True):
        key_counts: dict[tuple[int, int], int] = {}
        unique_keys: list[tuple[int, int]] = []
        for k in keys:
            if k in key_counts:
                key_counts[k] += 1
            else:
                key_counts[k] = 1
                unique_keys.append(k)

        # Phase 1: check cache hits and pin active read count under lock (no storage I/O held under lock).
        with self._lock:
            if self._closed or layer_idx not in self._fds:
                raise OSError(f"ColdExpertBlobStore is closed for layer {layer_idx}")
            fd = self._fds[layer_idx]
            index = self._index[layer_idx]
            admission = self._admission.get(layer_idx)
            cached = admission.resident if admission is not None else self._cache
            records: dict[tuple[int, int], _ColdRecord | None] = {key: cached.get(key) for key in unique_keys}
            missing = [(key, index[key[1]]) for key in unique_keys if records[key] is None]
            self._active_reads += 1

        # Phase 2: perform all pread/preadv storage I/O and memcpy completely outside self._lock.
        fetched_pairs: list[tuple[tuple[int, int], bytes | memoryview]] = []
        try:
            def read(item):
                key, entry = item
                if targets is None:
                    return _pread_exact(fd, entry["nbytes"], entry["offset"])
                _read_cold_into(fd, targets[key], entry["offset"])
                return targets[key]

            buffers = map(read, missing) if len(missing) <= 1 else self._readers.map(read, missing)
            if targets is not None:
                for key, record in records.items():
                    if record is not None:
                        targets[key][:] = record.raw
            for (key, _), raw in zip(missing, buffers, strict=True):
                fetched_pairs.append((key, raw))
        finally:
            with self._lock:
                self._active_reads -= 1
                if self._active_reads == 0 and self._closed:
                    self._cond.notify_all()

        # Phase 3: update stats and admission/LRU metadata under lock.
        with self._lock:
            for key, raw in fetched_pairs:
                self.bytes_read += len(raw)
                records[key] = _ColdRecord(raw)
            n_miss = len(fetched_pairs)
            self.misses += n_miss
            self.hits += len(keys) - n_miss
            if self._closed:
                return records
            admission = self._admission.get(layer_idx)
            if records and admission is not None:
                self.cur_bytes += admission.update(
                    records,
                    update_scores=update_admission,
                    key_counts=key_counts,
                )
                return records
            if self.max_cache_bytes > 0:
                for key in keys:
                    if key in self._cache:
                        self._cache.move_to_end(key)
                        continue
                    size = self._index[layer_idx][key[1]]["nbytes"]
                    if size > self.max_cache_bytes:
                        continue
                    rec = records[key]
                    assert rec is not None
                    self._cache[key] = rec.retain()
                    self.cur_bytes += size
                    while self.cur_bytes > self.max_cache_bytes:
                        (layer, expert), _ = self._cache.popitem(last=False)
                        self.cur_bytes -= self._index[layer][expert]["nbytes"]
            return records

    @staticmethod
    def _parse(entry, raw):
        # NumPy views retain the immutable record. Account for the entire read, including any padding.
        parsed = {"gu_fmt": entry["gu_fmt"], "dn_fmt": entry["dn_fmt"], "gu": {}, "dn": {}}
        pos = 0
        dtype_map = {"uint8": np.uint8, "int8": np.int8, "int32": np.int32, "uint32": np.uint32,
                     "float16": np.float16, "float32": np.float32}
        for part in entry["parts"]:
            nb = part["nbytes"]
            dt = dtype_map[part["dtype"]]
            arr = np.frombuffer(raw, dtype=dt, count=nb // np.dtype(dt).itemsize, offset=pos)
            parsed[part["side"]][part["name"]] = arr.reshape(part["shape"])
            pos += nb
        return parsed
