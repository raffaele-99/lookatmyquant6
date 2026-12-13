"""Local BF16 attention overlay builder and runtime validator for Swift-Qwen4-35B-A3B.

Symlinks immutable files from an existing 14.0GB LookAtMyQuant Qwen4 checkpoint and writes
only the 130 BF16 attention projections from `ukisai/Swift-Qwen4-35B-A3B`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from .codec import Qwen4Config

DEFAULT_BASE_REPO = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
DEFAULT_BASE_REVISION = "e9b9b13b8bf83208ffbc55984cbcee34e92a5602"
DEFAULT_SWIFT_REPO = "ukisai/Swift-Qwen4-35B-A3B"
DEFAULT_SWIFT_REVISION = "b4be5d497ee6c2ac6312aa32f88fdfead364422e"
OVERLAY_VERSION = 1
OVERLAY_KIND = "layer_linear_overlay"
OVERLAY_FILE_PATTERN = "layer_{layer:02d}_overlay.safetensors"
HYBRID_DESCRIPTION = (
    "Hybrid overlay: LookAtMyQuant packed Qwen4 base with BF16 attention projections "
    "from Swift-Qwen4-35B-A3B (not bit-identical to full BF16 Swift)"
)
EXPECTED_35B_TENSOR_COUNT = 130
EXPECTED_35B_TENSOR_BYTES = 2_558_525_440
PINNED_SWIFT_SHARDS: dict[str, tuple[int, str]] = {
    "model-00019-of-00033.safetensors": (3_238_003_368, "6f46c9fdb0cf1feb08752bc38d246c6693f89fde8a6de37cc57b29a494675d67"),
    "model-00027-of-00033.safetensors": (3_292_529_624, "701a14a745bdab628a2217cf15c72b61ffc750f64d7a50e8c0949efa17dc4ce9"),
    "model-00031-of-00033.safetensors": (3_990_681_312, "35d1d678d52f1dd77b041bea8ebe1342496748ae8df0b494e8556ddf2e669ec0"),
    "model-00032-of-00033.safetensors": (3_983_571_640, "51e81e7c4d586c433b4bd65843927084f93a390ade61e8770dfc1a7a8e6b23b4"),
    "model-00033-of-00033.safetensors": (1_775_812_056, "ffc018d91c15f43d8d309093a3071263cfe92c39f6b5287cbbf45129eb493d64"),
}

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_LAYER_META_RE = re.compile(r"^layer_\d+_meta\.json$")
_LAYER_OVERLAY_RE = re.compile(r"^layer_\d+_overlay\.safetensors$")
_MAX_META_BYTES = 16 << 20
_IO_CHUNK = 1 << 20
_HTTP_HEADERS = {"User-Agent": "lamq6-swift-overlay/1.0", "Accept-Encoding": "identity"}
_RETRY_CODES = frozenset({429, 500, 502, 503, 504})
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_REQUIRED_FILES = (
    "luts.safetensors", "steering.safetensors", "embed_meta.json",
    "embed_packed.safetensors", "head_meta.json", "head_packed.safetensors",
)
_ATTN_ROLE_BPW_KEYS = frozenset({
    "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
})


@dataclass(frozen=True)
class ProjectionSpec:
    layer_idx: int
    sub: str
    swift_key: str
    overlay_key: str
    shape: tuple[int, int]

    @property
    def nbytes(self) -> int:
        return self.shape[0] * self.shape[1] * 2


@dataclass(frozen=True)
class ResolvedTensorRange:
    spec: ProjectionSpec
    shard: str
    start: int
    end_inclusive: int

    @property
    def nbytes(self) -> int:
        return self.end_inclusive - self.start + 1


def _is_pos_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _safe_name(name: str, label: str) -> str:
    if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(f"Unsafe {label} filename: {name!r}")
    return name


def _check_steering(layer_idx: int, sub: str, steering_keys: set[str]) -> None:
    for key in (f"lora.{layer_idx}.{sub}.A", f"lora.{layer_idx}.{sub}.B", f"stage4_row_scale.{layer_idx}.{sub}"):
        if key in steering_keys:
            raise ValueError(f"Conflicting steering tensor {key!r} cannot be combined with BF16 overlay {sub!r}")


def expected_attention_projections(cfg: Qwen4Config) -> dict[int, list[ProjectionSpec]]:
    """Return expected BF16 attention projections per layer for `cfg`."""
    if len(cfg.layer_types) != cfg.num_hidden_layers:
        raise ValueError(f"layer_types length {len(cfg.layer_types)} != num_hidden_layers {cfg.num_hidden_layers}")
    kd, vd = cfg.linear_num_key_heads * cfg.linear_key_head_dim, cfg.linear_num_value_heads * cfg.linear_value_head_dim
    h, qd, kvd, oi = cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim * 2, cfg.num_key_value_heads * cfg.head_dim, cfg.num_attention_heads * cfg.head_dim
    gdn = (("linear_attn.in_proj_qkv", (2 * kd + vd, h)), ("linear_attn.in_proj_z", (vd, h)), ("linear_attn.out_proj", (h, vd)))
    fa = (("self_attn.q_proj", (qd, h)), ("self_attn.k_proj", (kvd, h)), ("self_attn.v_proj", (kvd, h)), ("self_attn.o_proj", (h, oi)))
    by_layer: dict[int, list[ProjectionSpec]] = {}
    for li, lt in enumerate(cfg.layer_types):
        if lt not in ("linear_attention", "full_attention"):
            raise ValueError(f"Unsupported layer_type {lt!r} at layer {li}")
        pref = f"model.language_model.layers.{li}."
        by_layer[li] = sorted(
            (ProjectionSpec(li, sub, f"{pref}{sub}.weight", f"lin.{sub}.dense", shp) for sub, shp in (gdn if lt == "linear_attention" else fa)),
            key=lambda s: s.overlay_key,
        )
    return by_layer


def _parse_header(raw_len: bytes, read_body: Callable[[int], bytes], fsize: int, label: str) -> tuple[dict[str, Any], int]:
    if len(raw_len) != 8:
        raise ValueError(f"Truncated safetensors length header in {label}")
    hlen = struct.unpack("<Q", raw_len)[0]
    if fsize < 10 or not (2 <= hlen <= min(_MAX_META_BYTES, fsize - 8)):
        raise ValueError(f"Invalid safetensors header length {hlen} for size {fsize} in {label}")
    hraw = read_body(hlen)
    if len(hraw) != hlen:
        raise ValueError(f"Truncated safetensors header in {label}: got {len(hraw)} of {hlen} bytes")
    hdr = json.loads(hraw.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {label}")
    return hdr, 8 + hlen


def _read_local_header(path: Path) -> tuple[dict[str, Any], int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing safetensors file: {path}")
    with path.open("rb") as fh:
        fsize = os.fstat(fh.fileno()).st_size
        hdr, data_base = _parse_header(fh.read(8), fh.read, fsize, path.name)
    return hdr, data_base, fsize


def _validate_bf16(hdr: dict[str, Any], key: str, shape: tuple[int, ...], data_base: int, fsize: int, label: str) -> tuple[int, int]:
    entry = hdr.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"Missing tensor {key!r} in {label}")
    if entry.get("dtype") != "BF16":
        raise ValueError(f"Expected BF16 dtype for {key!r} in {label}, got {entry.get('dtype')!r}")
    got_shape = entry.get("shape")
    if not isinstance(got_shape, list) or not all(_is_pos_int(x) for x in got_shape) or tuple(got_shape) != tuple(int(x) for x in shape):
        raise ValueError(f"Expected shape {list(shape)} for {key!r} in {label}, got {got_shape!r}")
    offsets = entry.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(v) is int for v in offsets):
        raise ValueError(f"Invalid data_offsets for {key!r} in {label}: {offsets!r}")
    lo, hi = offsets
    want = math.prod(int(x) for x in shape) * 2
    if lo < 0 or hi < lo or (hi - lo) != want or (data_base + hi) > fsize:
        raise ValueError(f"Invalid byte span [{lo}, {hi}] for {key!r} in {label} (expected {want} bytes)")
    return lo, hi


def _resolve_overlay_paths(packed_dir: Path, manifest: dict[str, Any], num_layers: int) -> list[Path] | None:
    overlay = manifest.get("weight_overlay")
    if overlay is None:
        return None
    if manifest.get("format") != "qwen4-packed-1":
        raise ValueError(f"weight_overlay requires whole 'qwen4-packed-1' format, got {manifest.get('format')!r}")
    if not isinstance(overlay, dict):
        raise ValueError("manifest.json weight_overlay must be a JSON object")
    if type(overlay.get("version")) is not int or overlay["version"] != OVERLAY_VERSION:
        raise ValueError(f"Unsupported weight_overlay version {overlay.get('version')!r}")
    if overlay.get("kind") != OVERLAY_KIND:
        raise ValueError(f"Unsupported weight_overlay kind {overlay.get('kind')!r}")
    if not _is_pos_int(num_layers):
        raise ValueError(f"weight_overlay requires positive layer count, got {num_layers!r}")
    pattern = overlay.get("layer_file_pattern")
    if not isinstance(pattern, str) or "{layer" not in pattern or "/" in pattern or "\\" in pattern or ".." in pattern:
        raise ValueError(f"Invalid weight_overlay layer_file_pattern {pattern!r}")
    try:
        names = [_safe_name(pattern.format(layer=i), "weight_overlay layer") for i in range(num_layers)]
    except Exception as exc:
        raise ValueError(f"Invalid weight_overlay layer_file_pattern {pattern!r}: {exc}") from exc
    if len(set(names)) != num_layers:
        raise ValueError(f"weight_overlay layer_file_pattern {pattern!r} must produce unique per-layer filenames")
    return [packed_dir / fname for fname in names]


def validate_weight_overlay(
    packed_dir: Path, manifest: dict[str, Any], layer_metas: list[dict[str, Any]], steering_keys: Iterable[str],
) -> list[Path] | None:
    """Validate an opt-in `weight_overlay` manifest before allocating model weights."""
    paths = _resolve_overlay_paths(packed_dir, manifest, len(layer_metas))
    if paths is None:
        return None
    overlay, steering_set = manifest["weight_overlay"], set(steering_keys)
    total_tensors = total_bytes = 0
    for li, (ov_path, meta) in enumerate(zip(paths, layer_metas, strict=True)):
        hdr, data_base, fsize = _read_local_header(ov_path)
        linears = meta.get("linears")
        if not isinstance(linears, dict):
            raise ValueError(f"layer_{li:02d}_meta.json missing linears dict")
        keys = [k for k in hdr if k != "__metadata__"]
        if not keys:
            raise ValueError(f"Overlay file {ov_path.name} contains no tensors")
        spans: list[tuple[int, int]] = []
        for key in keys:
            if not (key.startswith("lin.") and key.endswith(".dense")):
                raise ValueError(f"Unexpected overlay tensor key {key!r} in {ov_path.name}")
            sub = key.removeprefix("lin.").removesuffix(".dense")
            info = linears.get(sub)
            if not isinstance(info, dict) or info.get("fmt") != "fp16" or not isinstance(info.get("shape"), list) or len(info["shape"]) != 2:
                raise ValueError(f"Overlay tensor {key!r} incompatible with layer_{li:02d}_meta.json")
            lo, hi = _validate_bf16(hdr, key, tuple(info["shape"]), data_base, fsize, ov_path.name)
            _check_steering(li, sub, steering_set)
            spans.append((lo, hi))
            total_tensors += 1
            total_bytes += hi - lo
        cursor = 0
        for lo, hi in sorted(spans):
            if lo != cursor:
                raise ValueError(f"Non-contiguous offsets in {ov_path.name}: expected {cursor}, got {lo}")
            cursor = hi
        if data_base + cursor != fsize:
            raise ValueError(f"Overlay file {ov_path.name} size {fsize} != expected {data_base + cursor}")
    for field, actual in (("tensor_count", total_tensors), ("tensor_bytes", total_bytes)):
        if (expected := overlay.get(field)) is not None and (not _is_pos_int(expected) or actual != expected):
            raise ValueError(f"Weight overlay {field} {actual} does not match manifest {expected!r}")
    return paths


def overlay_fingerprint_parts(packed_dir: Path, manifest: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Return `(filename, size, mtime_ns)` tuples for disk prompt-cache fingerprinting."""
    if manifest.get("weight_overlay") is None:
        return []
    num_layers = manifest.get("num_layers") or manifest.get("num_hidden_layers") or 0
    if not _is_pos_int(num_layers) and (packed_dir / "config.json").is_file():
        num_layers = Qwen4Config.from_dict(json.loads((packed_dir / "config.json").read_text(encoding="utf-8"))).num_hidden_layers
    paths = _resolve_overlay_paths(packed_dir, manifest, num_layers)
    assert paths is not None
    return [(ov.name, int(st.st_size), int(st.st_mtime_ns)) for ov in paths for st in (ov.stat(),)]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _strip_etag(v: str | None) -> str | None:
    return v.strip().removeprefix("W/").strip().strip('"') or None if v else None


def _with_retry(fn: Callable[[], Any], *, retries: int = 3) -> Any:
    for attempt in range(max(1, retries)):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRY_CODES and attempt + 1 < retries:
                time.sleep(min(2.0, 0.25 * (2**attempt)))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, EOFError, OSError):
            if attempt + 1 < retries:
                time.sleep(min(2.0, 0.25 * (2**attempt)))
                continue
            raise
    raise RuntimeError("Retry loop exhausted")


class _LocalSwiftSource:
    def __init__(self, root: Path):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Local Swift directory does not exist: {root}")
        self.overlay_meta: dict[str, Any] | None = None
        if (mp := self.root / "manifest.json").is_file():
            ov = json.loads(mp.read_text(encoding="utf-8")).get("weight_overlay")
            if isinstance(ov, dict) and ov.get("kind") == OVERLAY_KIND:
                self.overlay_meta = verify_overlay_dir(self.root, check_hashes=True)

    def _shard(self, name: str) -> Path:
        p = self.root / _safe_name(name, "Swift shard")
        if not p.is_file():
            raise FileNotFoundError(f"Missing Swift shard {name!r} in {self.root}")
        return p

    def tensor_key(self, spec: ProjectionSpec) -> str:
        return spec.overlay_key if self.overlay_meta is not None else spec.swift_key

    def read_config(self) -> dict[str, Any]:
        p = self.root / "config.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing config.json in {self.root}")
        return json.loads(p.read_text(encoding="utf-8"))

    def read_weight_map(self) -> dict[str, str]:
        if self.overlay_meta is not None:
            cfg = Qwen4Config.from_dict(self.read_config())
            pat = str(self.overlay_meta["layer_file_pattern"])
            return {
                spec.swift_key: pat.format(layer=li)
                for li, specs in expected_attention_projections(cfg).items()
                for spec in specs
            }
        if (idx := self.root / "model.safetensors.index.json").is_file():
            wmap = json.loads(idx.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"Invalid weight_map in {idx}")
            return {str(k): str(v) for k, v in wmap.items()}
        if (single := self.root / "model.safetensors").is_file():
            return {k: "model.safetensors" for k in _read_local_header(single)[0] if k != "__metadata__"}
        raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {self.root}")

    def read_shard_header(self, shard: str) -> tuple[dict[str, Any], int, int]:
        return _read_local_header(self._shard(shard))

    def iter_shard_range(self, shard: str, start: int, end_inclusive: int) -> Iterator[bytes]:
        want = end_inclusive - start + 1
        if start < 0 or want <= 0:
            raise ValueError(f"Invalid byte range [{start}, {end_inclusive}] for {shard}")
        with self._shard(shard).open("rb") as fh:
            if end_inclusive >= os.fstat(fh.fileno()).st_size:
                raise ValueError(f"Byte range [{start}, {end_inclusive}] exceeds {shard} size")
            fh.seek(start)
            rem = want
            while rem > 0:
                if not (chunk := fh.read(min(_IO_CHUNK, rem))):
                    raise EOFError(f"Unexpected EOF reading {shard}")
                rem -= len(chunk)
                yield chunk


class _RemoteHFSwiftSource:
    """Public unauthenticated HTTP 206 byte-range reader against a pinned Hugging Face commit."""

    def __init__(
        self, repo_id: str, revision: str, *, base_url: str = "https://huggingface.co",
        pinned_shards: dict[str, tuple[int, str]] | None = None,
    ):
        if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError("HF_HUB_OFFLINE is enabled. Pass --swift /path/to/local/swift-dir for an offline build.")
        if not _REPO_ID_RE.match(repo_id):
            raise ValueError(f"Invalid Hugging Face repo ID: {repo_id!r}")
        if not _SHA40_RE.match(revision):
            raise ValueError(f"Remote Swift revision must be a pinned 40-character lowercase commit SHA, got {revision!r}")
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid base_url: {base_url!r}")
        self.repo_id, self.revision, self.base_url = repo_id, revision, base_url.rstrip("/")
        self._scheme, self._pinned = parsed.scheme, dict(pinned_shards or {})
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._shards: dict[str, list[Any]] = {}  # shard -> [url, size, cdn_etag]

    def _open(self, url: str, *, method: str = "GET", extra: dict[str, str] | None = None) -> tuple[int, Any, Any]:
        req = urllib.request.Request(url, method=method, headers={**_HTTP_HEADERS, **(extra or {})})
        try:
            resp = self._opener.open(req, timeout=60.0)
            return int(resp.status), resp.headers, resp
        except urllib.error.HTTPError as exc:
            if exc.code in _REDIRECT_CODES:
                return int(exc.code), exc.headers, exc
            raise

    def _origin_open(self, name: str, *, method: str = "GET") -> tuple[int, Any, Any, str]:
        url = f"{self.base_url}/{self.repo_id}/resolve/{self.revision}/{_safe_name(name, 'remote file')}"
        status, headers, resp = self._open(url, method=method)
        if (commit := headers.get("X-Repo-Commit")) is not None and commit.strip().lower() != self.revision:
            resp.close()
            raise RuntimeError(f"Commit mismatch for {name}: expected {self.revision}, got {commit!r}")
        if status in _REDIRECT_CODES:
            loc = headers.get("Location")
            if not loc:
                resp.close()
                raise RuntimeError(f"Redirect without Location for {name}")
            target = urllib.parse.urljoin(url, loc)
            p = urllib.parse.urlsplit(target)
            if p.scheme not in ("http", "https") or not p.netloc or (self._scheme == "https" and p.scheme != "https"):
                resp.close()
                raise RuntimeError(f"Refusing unsafe redirect URL for {name}")
            return status, headers, resp, target
        return status, headers, resp, url

    def _fetch_json(self, name: str) -> dict[str, Any]:
        def _once() -> dict[str, Any]:
            status, headers, resp, target = self._origin_open(name)
            try:
                if status in _REDIRECT_CODES:
                    resp.close()
                    status, headers, resp = self._open(target)
                if status != 200:
                    raise RuntimeError(f"Unexpected HTTP {status} fetching {name}")
                clen = headers.get("Content-Length")
                if clen is not None and (not str(clen).strip().isdigit() or int(clen) > _MAX_META_BYTES):
                    raise RuntimeError(f"Invalid or oversized Content-Length {clen!r} for {name}")
                buf = bytearray()
                while chunk := resp.read(min(_IO_CHUNK, _MAX_META_BYTES - len(buf) + 1)):
                    buf.extend(chunk)
                    if len(buf) > _MAX_META_BYTES:
                        raise RuntimeError(f"Metadata {name} exceeded {_MAX_META_BYTES} bytes")
            finally:
                resp.close()
            return json.loads(buf.decode("utf-8"))

        return _with_retry(_once)

    def tensor_key(self, spec: ProjectionSpec) -> str:
        return spec.swift_key

    def read_config(self) -> dict[str, Any]:
        return self._fetch_json("config.json")

    def read_weight_map(self) -> dict[str, str]:
        wmap = self._fetch_json("model.safetensors.index.json").get("weight_map")
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError("Remote model.safetensors.index.json missing valid weight_map")
        return {str(k): str(v) for k, v in wmap.items()}

    def _resolve_shard(self, shard: str, *, refresh: bool = False) -> list[Any]:
        if not refresh and shard in self._shards:
            return self._shards[shard]

        def _head() -> tuple[str, int, str | None]:
            status, headers, resp, target = self._origin_open(shard, method="HEAD")
            try:
                if status not in _REDIRECT_CODES and status != 200:
                    raise RuntimeError(f"Unexpected HTTP {status} resolving {shard}")
                oid = _strip_etag(headers.get("X-Linked-ETag") or (None if status in _REDIRECT_CODES else headers.get("ETag")))
                size_s = headers.get("X-Linked-Size") or headers.get("Content-Length")
            finally:
                resp.close()
            if size_s is None or not str(size_s).strip().isdigit() or int(size_s) <= 0:
                raise RuntimeError(f"Invalid size header for {shard}")
            return target, int(size_s), oid

        target, size, oid = _with_retry(_head)
        if (pinned := self._pinned.get(shard)) is not None:
            if size != pinned[0]:
                raise RuntimeError(f"Pinned shard size mismatch for {shard}: expected {pinned[0]}, got {size}")
            if oid is None or oid.lower() != pinned[1].lower():
                raise RuntimeError(f"Pinned shard SHA-256 OID mismatch for {shard}: expected {pinned[1]}, got {oid!r}")
        if (prev := self._shards.get(shard)) is not None and prev[1] != size:
            raise RuntimeError(f"Shard {shard} size changed ({prev[1]} -> {size})")
        self._shards[shard] = [target, size, prev[2] if prev else None]
        return self._shards[shard]

    def read_shard_header(self, shard: str) -> tuple[dict[str, Any], int, int]:
        meta = self._resolve_shard(shard)
        read_span = lambda lo, hi: _with_retry(lambda: b"".join(self.iter_shard_range(shard, lo, hi)))  # noqa: E731
        hdr, data_base = _parse_header(read_span(0, 7), lambda n: read_span(8, 8 + n - 1), meta[1], shard)
        return hdr, data_base, meta[1]

    def iter_shard_range(self, shard: str, start: int, end_inclusive: int) -> Iterator[bytes]:
        meta = self._resolve_shard(shard)
        want = end_inclusive - start + 1
        if start < 0 or want <= 0 or end_inclusive >= meta[1]:
            raise ValueError(f"Invalid byte range [{start}, {end_inclusive}] for {shard} (size={meta[1]})")
        rng = {"Range": f"bytes={start}-{end_inclusive}"}
        try:
            status, headers, resp = self._open(meta[0], extra=rng)
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403, 410):
                raise
            meta = self._resolve_shard(shard, refresh=True)
            status, headers, resp = self._open(meta[0], extra=rng)
        try:
            if status != 206:
                raise RuntimeError(f"Refusing non-partial HTTP {status} for range [{start}, {end_inclusive}] of {shard}")
            want_cr = f"bytes {start}-{end_inclusive}/{meta[1]}"
            if (headers.get("Content-Range") or "").strip() != want_cr:
                raise RuntimeError(f"Content-Range mismatch for {shard}: expected {want_cr!r}, got {headers.get('Content-Range')!r}")
            clen = headers.get("Content-Length")
            if clen is not None and (not str(clen).strip().isdigit() or int(clen) != want):
                raise RuntimeError(f"Content-Length mismatch for {shard}: expected {want}, got {clen!r}")
            if (etag := _strip_etag(headers.get("ETag"))) is not None:
                if meta[2] is None:
                    meta[2] = etag
                elif meta[2] != etag:
                    raise RuntimeError(f"ETag changed mid-download for {shard}: {meta[2]!r} -> {etag!r}")
            rem = want
            while chunk := resp.read(min(_IO_CHUNK, rem + 1)):
                if len(chunk) > rem:
                    raise RuntimeError(f"Server exceeded {want} bytes for range [{start}, {end_inclusive}] of {shard}")
                rem -= len(chunk)
                yield chunk
            if rem != 0:
                raise EOFError(f"Truncated HTTP 206 body for {shard}: missing {rem} of {want} bytes")
        finally:
            resp.close()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_symlink(target: Path, link_path: Path) -> None:
    tmp = link_path.with_name(f".{link_path.name}.{uuid4().hex[:8]}.tmplink")
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def resolve_local_base_dir(
    base: str | Path | None = None, *, base_revision: str = DEFAULT_BASE_REVISION, hf_home: str | Path | None = None,
) -> Path:
    """Resolve an existing local 14.0GB base checkpoint without triggering downloads."""
    if base is not None:
        path = Path(base).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Base checkpoint directory does not exist: {base}")
        return path
    from ..catalog import hf_hub_dir

    repo_dir = hf_hub_dir(hf_home) / ("models--" + DEFAULT_BASE_REPO.replace("/", "--"))
    pinned = repo_dir / "snapshots" / base_revision
    if pinned.is_dir() and (pinned / "manifest.json").is_file():
        return pinned
    raise FileNotFoundError(f"Cached {DEFAULT_BASE_REPO}@{base_revision} not found under {repo_dir}. Pass --base or set HF_HOME.")


def _check_output_dir(out_path: Path, base_dir: Path, *, force: bool, dry_run: bool) -> None:
    base_real, out_real = base_dir.resolve(), out_path.resolve()
    if out_real == base_real or base_real in out_real.parents or out_real in base_real.parents:
        raise ValueError("Output directory must be separate from (and not nested with) the base checkpoint directory")
    if not out_path.exists():
        return
    if not out_path.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {out_path}")
    entries = list(out_path.iterdir())
    if not entries or dry_run:
        return
    if not force:
        raise FileExistsError(f"Output directory {out_path} is not empty. Choose an empty directory or pass --force.")
    has_marker = False
    manifest_p = out_path / "manifest.json"
    if manifest_p.exists() or manifest_p.is_symlink():
        if manifest_p.is_symlink():
            raise FileExistsError(f"Refusing --force overwrite of directory with symlinked manifest.json: {out_path}")
        try:
            ov = json.loads(manifest_p.read_text(encoding="utf-8")).get("weight_overlay")
        except Exception as exc:
            raise FileExistsError(f"Refusing --force overwrite: unreadable manifest.json in {out_path}") from exc
        if not isinstance(ov, dict) or ov.get("kind") != OVERLAY_KIND:
            raise FileExistsError(f"Refusing --force overwrite of non-overlay directory {out_path}")
        has_marker = True
    for entry in entries:
        if entry.name == "manifest.json":
            continue
        if entry.is_dir() and not entry.is_symlink():
            raise FileExistsError(f"Refusing --force overwrite of directory with subdirectory {entry.name!r}")
        name = entry.name
        if not entry.is_symlink() and (_LAYER_OVERLAY_RE.match(name) or _LAYER_META_RE.match(name) or (name.startswith(".") and (".tmp" in name or name.endswith(".tmplink")))):
            has_marker = True
        elif not entry.is_symlink():
            raise FileExistsError(f"Refusing --force overwrite of directory with unrelated file {name!r}")
    if not has_marker:
        raise FileExistsError(f"Refusing --force overwrite of unrelated directory {out_path}")


def _check_required_and_metas(root: Path, num_layers: int) -> tuple[set[str], list[dict[str, Any]]]:
    for req in _REQUIRED_FILES:
        fp = root / req
        if not fp.is_file():
            raise FileNotFoundError(f"Checkpoint {root} missing required file: {req}")
        fp.resolve(strict=True)
    steering_keys = set(_read_local_header(root / "steering.safetensors")[0].keys())
    metas = []
    for i in range(num_layers):
        packed, meta_path = root / f"layer_{i:02d}_packed.safetensors", root / f"layer_{i:02d}_meta.json"
        if not packed.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Checkpoint {root} missing layer {i:02d} files")
        packed.resolve(strict=True)
        metas.append(json.loads(meta_path.read_text(encoding="utf-8")))
    return steering_keys, metas


def _validate_base(base_dir: Path) -> tuple[dict[str, Any], Qwen4Config, list[dict[str, Any]], dict[int, list[ProjectionSpec]]]:
    if not (base_dir / "manifest.json").is_file() or not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"Base directory {base_dir} must contain manifest.json and config.json")
    manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "qwen4-packed-1":
        raise ValueError(f"Base checkpoint format must be whole 'qwen4-packed-1' (not split), got {manifest.get('format')!r}")
    if manifest.get("weight_overlay") is not None:
        raise ValueError("Base checkpoint is already a weight overlay; supply the original packed base")
    cfg = Qwen4Config.from_dict(json.loads((base_dir / "config.json").read_text(encoding="utf-8")))
    projections = expected_attention_projections(cfg)
    steering_keys, layer_metas = _check_required_and_metas(base_dir, cfg.num_hidden_layers)
    for li, meta in enumerate(layer_metas):
        linears = meta.get("linears")
        if not isinstance(linears, dict):
            raise ValueError(f"Base layer_{li:02d}_meta.json missing linears dict")
        for spec in projections[li]:
            entry = linears.get(spec.sub)
            if not isinstance(entry, dict) or tuple(int(x) for x in entry.get("shape", ())) != spec.shape:
                raise ValueError(f"Base layer_{li:02d}_meta.json missing or mismatched linear {spec.sub!r}")
            _check_steering(li, spec.sub, steering_keys)
    return manifest, cfg, layer_metas, projections


def _plan_swift_ranges(
    source: _LocalSwiftSource | _RemoteHFSwiftSource, base_cfg: Qwen4Config, projections: dict[int, list[ProjectionSpec]],
) -> tuple[dict[int, list[ResolvedTensorRange]], list[str], int, int]:
    if base_cfg != Qwen4Config.from_dict(source.read_config()):
        raise ValueError("Swift config.json does not match base Qwen4 architecture")
    weight_map = source.read_weight_map()
    shard_set: set[str] = set()
    for specs in projections.values():
        for spec in specs:
            if spec.swift_key not in weight_map:
                raise KeyError(f"Swift weight_map missing {spec.swift_key!r}")
            shard_set.add(_safe_name(weight_map[spec.swift_key], "Swift shard"))
    shards = sorted(shard_set)
    headers = {s: source.read_shard_header(s) for s in shards}
    plan: dict[int, list[ResolvedTensorRange]] = {}
    total_tensors = total_bytes = 0
    for li in sorted(projections):
        layer_ranges: list[ResolvedTensorRange] = []
        for spec in projections[li]:
            shard = weight_map[spec.swift_key]
            hdr, data_base, fsize = headers[shard]
            lo, hi = _validate_bf16(hdr, source.tensor_key(spec), spec.shape, data_base, fsize, shard)
            layer_ranges.append(ResolvedTensorRange(spec, shard, data_base + lo, data_base + hi - 1))
            total_tensors += 1
            total_bytes += hi - lo
        plan[li] = layer_ranges
    if base_cfg.num_hidden_layers == 40 and base_cfg.hidden_size == 2048:
        if total_tensors != EXPECTED_35B_TENSOR_COUNT or total_bytes != EXPECTED_35B_TENSOR_BYTES:
            raise ValueError(f"Expected {EXPECTED_35B_TENSOR_COUNT} tensors ({EXPECTED_35B_TENSOR_BYTES} bytes), got {total_tensors} ({total_bytes})")
    return plan, shards, total_tensors, total_bytes


def _write_layer_overlay(
    out_path: Path, layer_idx: int, ranges: list[ResolvedTensorRange],
    source: _LocalSwiftSource | _RemoteHFSwiftSource, metadata: dict[str, str],
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    completed_before: int = 0,
    total_bytes: int = 0,
    progress_label: str = "",
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    hdr: dict[str, Any] = {"__metadata__": metadata}
    off = 0
    for item in ranges:
        hdr[item.spec.overlay_key] = {"dtype": "BF16", "shape": list(item.spec.shape), "data_offsets": [off, off + item.nbytes]}
        off += item.nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    expected_size = 8 + len(hdr_bytes) + off
    tmp = out_path.with_name(f".{out_path.name}.{uuid4().hex[:8]}.tmp")
    records: list[dict[str, Any]] = []
    retries = 3 if isinstance(source, _RemoteHFSwiftSource) else 1
    committed = completed_before
    try:
        with tmp.open("wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for item in ranges:
                if cancel_check is not None and cancel_check():
                    raise RuntimeError("Swift overlay download cancelled")
                pos = fh.tell()
                tensor_base = committed

                def _stream(it: ResolvedTensorRange = item, p: int = pos, base_done: int = tensor_base) -> str:
                    fh.seek(p)
                    fh.truncate(p)
                    hasher, written = hashlib.sha256(), 0
                    for chunk in source.iter_shard_range(it.shard, it.start, it.end_inclusive):
                        if cancel_check is not None and cancel_check():
                            raise RuntimeError("Swift overlay download cancelled")
                        fh.write(chunk)
                        hasher.update(chunk)
                        written += len(chunk)
                        if progress_cb is not None and total_bytes > 0:
                            progress_cb(base_done + written, total_bytes, progress_label)
                    if written != it.nbytes:
                        raise EOFError(f"Wrote {written} bytes for {it.spec.swift_key}, expected {it.nbytes}")
                    return hasher.hexdigest()

                records.append({
                    "layer": layer_idx, "key": item.spec.overlay_key, "shape": list(item.spec.shape),
                    "dtype": "BF16", "nbytes": item.nbytes, "sha256": _with_retry(_stream, retries=retries),
                })
                committed += item.nbytes
        if (actual := tmp.stat().st_size) != expected_size:
            raise RuntimeError(f"Overlay file {out_path.name} size {actual} != expected {expected_size}")
        os.replace(tmp, out_path)
        return actual, records
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _compute_overlay_digest(records: list[dict[str, Any]]) -> str:
    canonical = sorted(records, key=lambda r: (int(r["layer"]), str(r["key"])))
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def _infer_base_provenance(base_dir: Path, base_revision: str | None) -> tuple[str | None, str | None]:
    resolved = base_dir.resolve()
    rev = resolved.name if _SHA40_RE.match(resolved.name) else None
    repo = None
    if resolved.parent.name == "snapshots" and resolved.parent.parent.name.startswith("models--"):
        parts = resolved.parent.parent.name.removeprefix("models--").split("--", 1)
        if len(parts) == 2 and all(parts):
            repo = f"{parts[0]}/{parts[1]}"
    return repo, rev or (base_revision if base_revision and _SHA40_RE.match(base_revision) else None)


def verify_overlay_dir(overlay_dir: str | Path, *, check_hashes: bool = False) -> dict[str, Any]:
    """Verify an overlay directory's structure, symlinks, headers, and optional SHA-256."""
    root = Path(overlay_dir).expanduser()
    if not (root / "manifest.json").is_file() or not (root / "config.json").is_file():
        raise FileNotFoundError(f"Overlay directory {root} missing manifest.json or config.json")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("weight_overlay") is None:
        raise ValueError(f"Directory {root} has no weight_overlay section in manifest.json")
    cfg = Qwen4Config.from_dict(json.loads((root / "config.json").read_text(encoding="utf-8")))
    steering_keys, layer_metas = _check_required_and_metas(root, cfg.num_hidden_layers)
    overlay_paths = validate_weight_overlay(root, manifest, layer_metas, steering_keys)
    assert overlay_paths is not None

    if check_hashes:
        expected_sha = manifest["weight_overlay"].get("overlay_sha256")
        if not isinstance(expected_sha, str) or not expected_sha:
            raise ValueError("manifest.json weight_overlay missing overlay_sha256")
        records: list[dict[str, Any]] = []
        for li, ov_path in enumerate(overlay_paths):
            hdr, data_base, fsize = _read_local_header(ov_path)
            with ov_path.open("rb") as fh:
                for key in sorted(k for k in hdr if k != "__metadata__"):
                    lo, hi = hdr[key]["data_offsets"]
                    fh.seek(data_base + lo)
                    hasher, rem = hashlib.sha256(), hi - lo
                    while rem > 0:
                        if not (chunk := fh.read(min(_IO_CHUNK, rem))):
                            raise EOFError(f"Unexpected EOF hashing {ov_path.name}:{key}")
                        hasher.update(chunk)
                        rem -= len(chunk)
                    records.append({
                        "layer": li, "key": key, "shape": [int(x) for x in hdr[key]["shape"]],
                        "dtype": str(hdr[key]["dtype"]), "nbytes": hi - lo, "sha256": hasher.hexdigest(),
                    })
            if os.stat(ov_path).st_size != fsize:
                raise RuntimeError(f"Overlay file {ov_path.name} changed while hashing")
        if (actual := _compute_overlay_digest(records)) != expected_sha:
            raise ValueError(f"Overlay SHA-256 verification failed: expected {expected_sha}, got {actual}")
    return manifest["weight_overlay"]


def build_swift_overlay(
    output_dir: str | Path, *, base_dir: str | Path | None = None, base_revision: str = DEFAULT_BASE_REVISION,
    hf_home: str | Path | None = None, swift_source: str | Path = DEFAULT_SWIFT_REPO,
    swift_revision: str = DEFAULT_SWIFT_REVISION, hf_base_url: str = "https://huggingface.co",
    dry_run: bool = False, force: bool = False, quiet: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Build a storage-efficient local BF16 attention overlay for Swift-Qwen4-35B-A3B."""
    resolved_base = resolve_local_base_dir(base_dir, base_revision=base_revision, hf_home=hf_home)
    out_path = Path(output_dir).expanduser()
    _check_output_dir(out_path, resolved_base, force=force, dry_run=dry_run)
    base_manifest, base_cfg, base_layer_metas, projections = _validate_base(resolved_base)

    swift_candidate = Path(swift_source).expanduser()
    if swift_candidate.exists() or str(swift_source).startswith((".", "/", "~")):
        local_src = _LocalSwiftSource(swift_candidate)
        source_obj: _LocalSwiftSource | _RemoteHFSwiftSource = local_src
        if local_src.overlay_meta is not None:
            overlay_repo = local_src.overlay_meta.get("overlay_repo")
            overlay_rev = local_src.overlay_meta.get("overlay_revision")
            overlay_source_kind = "local_overlay"
        else:
            overlay_repo = None
            overlay_rev = swift_candidate.resolve().name if _SHA40_RE.match(swift_candidate.resolve().name) else None
            overlay_source_kind = "local"
    else:
        repo_str = str(swift_source)
        pinned = PINNED_SWIFT_SHARDS if (repo_str == DEFAULT_SWIFT_REPO and swift_revision == DEFAULT_SWIFT_REVISION) else None
        source_obj = _RemoteHFSwiftSource(repo_str, swift_revision, base_url=hf_base_url, pinned_shards=pinned)
        overlay_repo, overlay_rev, overlay_source_kind = repo_str, swift_revision, "huggingface"

    plan, shards, total_tensors, total_bytes = _plan_swift_ranges(source_obj, base_cfg, projections)
    summary: dict[str, Any] = {
        "output_dir": str(out_path), "base_layers": base_cfg.num_hidden_layers, "overlay_source": overlay_source_kind,
        "overlay_repo": overlay_repo, "overlay_revision": overlay_rev, "shards": shards,
        "tensor_count": total_tensors, "tensor_bytes": total_bytes, "dry_run": bool(dry_run),
    }
    if dry_run:
        return summary

    t0 = time.perf_counter()
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "manifest.json").unlink(missing_ok=True)
    for stale_tmp in out_path.glob(".layer_*_overlay.safetensors.*.tmp"):
        stale_tmp.unlink(missing_ok=True)
    for entry in sorted(resolved_base.iterdir(), key=lambda p: p.name):
        name = entry.name
        if entry.is_file() and not (name.startswith(".") or name in ("manifest.json", "README.md") or _LAYER_META_RE.match(name) or _LAYER_OVERLAY_RE.match(name)):
            _atomic_symlink(entry.resolve(strict=True), out_path / name)

    base_repo_meta, base_rev_meta = _infer_base_provenance(resolved_base, base_revision if base_dir is None else None)
    st_meta = {"format": "lamq6-weight-overlay", "kind": OVERLAY_KIND, "source": overlay_repo or "local", "revision": overlay_rev or "local"}
    all_records: list[dict[str, Any]] = []
    overlay_disk_bytes = replaced_base_bytes = 0
    completed_tensor_bytes = 0
    old_fmt_deltas: dict[str, int] = {}

    if progress_cb is not None:
        progress_cb(0, total_bytes, "Swift BF16 attention overlay")

    for li in range(base_cfg.num_hidden_layers):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Swift overlay download cancelled")
        layer_ranges = plan[li]
        ov_name = OVERLAY_FILE_PATTERN.format(layer=li)
        label = f"Swift overlay: {ov_name} ({li + 1}/{base_cfg.num_hidden_layers})"
        layer_bytes, layer_records = _write_layer_overlay(
            out_path / ov_name, li, layer_ranges, source_obj, {**st_meta, "layer": str(li)},
            progress_cb=progress_cb, completed_before=completed_tensor_bytes,
            total_bytes=total_bytes, progress_label=label, cancel_check=cancel_check,
        )
        completed_tensor_bytes += sum(item.nbytes for item in layer_ranges)
        overlay_disk_bytes += layer_bytes
        all_records.extend(layer_records)
        hdr = _read_local_header(resolved_base / f"layer_{li:02d}_packed.safetensors")[0]
        prefixes = tuple(f"lin.{item.spec.sub}." for item in layer_ranges)
        replaced_base_bytes += sum(int(e["data_offsets"][1]) - int(e["data_offsets"][0]) for k, e in hdr.items() if k != "__metadata__" and k.startswith(prefixes))
        new_meta = copy.deepcopy(base_layer_metas[li])
        for item in layer_ranges:
            if old_fmt := str(new_meta["linears"][item.spec.sub].get("fmt", "")):
                old_fmt_deltas[old_fmt] = old_fmt_deltas.get(old_fmt, 0) + 1
            new_meta["linears"][item.spec.sub] = {"fmt": "fp16", "shape": list(item.spec.shape), "out_rot": False}
        _atomic_write_json(out_path / f"layer_{li:02d}_meta.json", new_meta)
        if not quiet:
            print(f"[{li + 1:02d}/{base_cfg.num_hidden_layers:02d}] {ov_name} ({layer_bytes / 1e6:.1f} MB)", file=sys.stderr, flush=True)

    overlay_sha256 = _compute_overlay_digest(all_records)
    new_manifest = copy.deepcopy(base_manifest)
    new_manifest["format"] = "qwen4-packed-1"
    new_manifest["model"] = f"Swift-{base_manifest.get('model', 'Qwen4-35B-A3B')} (LookAtMyQuant hybrid)"
    if "tier" in base_manifest:
        new_manifest["tier"] = f"{base_manifest['tier']}_swift_attn_bf16"
    if isinstance(base_manifest.get("gpu_weight_bytes"), int):
        eff_gpu = int(base_manifest["gpu_weight_bytes"]) - replaced_base_bytes + total_bytes
        new_manifest["gpu_weight_bytes"], new_manifest["ram_weights_gb"] = eff_gpu, round(eff_gpu / 1e9, 9)
        if isinstance(base_manifest.get("flash_tables_gb"), (int, float)):
            new_manifest["total_weights_gb"] = round(new_manifest["ram_weights_gb"] + float(base_manifest["flash_tables_gb"]), 9)
    if isinstance(base_manifest.get("format_counts"), dict):
        fcounts = {str(k): int(v) for k, v in base_manifest["format_counts"].items()}
        for old_fmt, cnt in old_fmt_deltas.items():
            rem_cnt = fcounts.get(old_fmt, 0) - cnt
            if rem_cnt <= 0:
                fcounts.pop(old_fmt, None)
            else:
                fcounts[old_fmt] = rem_cnt
        fcounts["fp16"] = fcounts.get("fp16", 0) + total_tensors
        new_manifest["format_counts"] = fcounts
    if isinstance(base_manifest.get("per_role_avg_bpw"), dict):
        new_manifest["per_role_avg_bpw"] = {k: (16.0 if k in _ATTN_ROLE_BPW_KEYS else v) for k, v in base_manifest["per_role_avg_bpw"].items()}
    new_manifest.pop("source_gpu_memory_bytes", None)
    if isinstance(base_manifest.get("total_disk_bytes"), int):
        combined = int(base_manifest["total_disk_bytes"]) + overlay_disk_bytes
        new_manifest["total_disk_bytes"], new_manifest["total_disk_gb"] = combined, round(combined / 1e9, 9)
    new_manifest["overlay_disk_bytes"], new_manifest["overlay_disk_gb"] = overlay_disk_bytes, round(overlay_disk_bytes / 1e9, 9)
    new_manifest["weight_overlay"] = {
        "version": OVERLAY_VERSION, "kind": OVERLAY_KIND, "hybrid": True, "description": HYBRID_DESCRIPTION,
        "base_repo": base_repo_meta, "base_revision": base_rev_meta, "overlay_source": overlay_source_kind,
        "overlay_repo": overlay_repo, "overlay_revision": overlay_rev, "layer_file_pattern": OVERLAY_FILE_PATTERN,
        "tensor_count": total_tensors, "tensor_bytes": total_bytes, "replaced_base_bytes": replaced_base_bytes,
        "overlay_sha256": overlay_sha256,
    }
    _atomic_write_json(out_path / "manifest.json", new_manifest)
    verify_overlay_dir(out_path, check_hashes=False)
    summary.update({
        "overlay_disk_bytes": overlay_disk_bytes, "replaced_base_bytes": replaced_base_bytes,
        "overlay_sha256": overlay_sha256, "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    return summary


def default_swift_overlay_dir(
    base_dir: str | Path,
    *,
    hf_home: str | Path | None = None,
    swift_revision: str | None = None,
) -> Path:
    """Return a deterministic SSD-safe cache path inside `<hf_home>/lamq6-overlays/`."""
    from ..catalog import swift_overlays_dir

    rev = DEFAULT_SWIFT_REVISION if swift_revision is None else swift_revision
    resolved_base = Path(base_dir).expanduser().resolve()
    base_repo, base_rev = _infer_base_provenance(resolved_base, None)
    swift_tag = rev[:12]
    if base_repo is not None:
        rev_tag = (base_rev or resolved_base.name)[:12]
        if not re.match(r"^[A-Za-z0-9._-]+$", rev_tag):
            rev_tag = hashlib.sha256(str(resolved_base).encode("utf-8")).hexdigest()[:12]
        folder = f"swift-{base_repo.replace('/', '--')}-{rev_tag}-{swift_tag}"
    else:
        hasher = hashlib.sha256(str(resolved_base).encode("utf-8"))
        manifest_path = resolved_base / "manifest.json"
        if manifest_path.is_file():
            hasher.update(manifest_path.read_bytes())
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved_base.name).strip("-") or "qwen4"
        folder = f"swift-local-{slug}-{hasher.hexdigest()[:12]}-{swift_tag}"
    return swift_overlays_dir(hf_home) / folder


def _is_matching_overlay(
    overlay_dir: Path,
    resolved_base: Path,
    *,
    expected_repo: str | None,
    expected_revision: str | None,
) -> bool:
    if not (overlay_dir / "manifest.json").is_file():
        return False
    try:
        meta = verify_overlay_dir(overlay_dir, check_hashes=False)
    except Exception:
        return False
    if expected_repo is not None and meta.get("overlay_repo") != expected_repo:
        return False
    if expected_revision is not None and meta.get("overlay_revision") != expected_revision:
        return False
    try:
        base_l0 = (resolved_base / "layer_00_packed.safetensors").resolve(strict=True)
        ov_l0 = (overlay_dir / "layer_00_packed.safetensors").resolve(strict=True)
        return base_l0 == ov_l0
    except OSError:
        return False


def _find_reusable_sibling_overlay(
    overlays_root: Path,
    *,
    exclude_dir: Path,
    swift_repo: str,
    swift_revision: str,
) -> Path | None:
    if not overlays_root.is_dir():
        return None
    exclude_real = exclude_dir.resolve()
    for cand in sorted(overlays_root.iterdir(), key=lambda p: p.name):
        if not cand.is_dir():
            continue
        try:
            if cand.resolve() == exclude_real:
                continue
            meta = verify_overlay_dir(cand, check_hashes=False)
        except Exception:
            continue
        if meta.get("overlay_repo") == swift_repo and meta.get("overlay_revision") == swift_revision:
            return cand
    return None


def _clean_interrupted_managed_overlay(overlay_dir: Path) -> None:
    """Clean a partial managed overlay directory that failed before writing any overlay layer."""
    if not overlay_dir.is_dir() or (overlay_dir / "manifest.json").exists():
        return
    entries = list(overlay_dir.iterdir())
    if not entries:
        return
    if all(
        entry.is_symlink()
        or (not entry.is_dir() and (_LAYER_META_RE.match(entry.name) or _LAYER_OVERLAY_RE.match(entry.name) or entry.name.startswith(".")))
        for entry in entries
    ):
        for entry in entries:
            entry.unlink(missing_ok=True)


def ensure_swift_overlay(
    base_dir: str | Path,
    *,
    hf_home: str | Path | None = None,
    swift_source: str | Path | None = None,
    swift_revision: str | None = None,
    hf_base_url: str = "https://huggingface.co",
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    quiet: bool = False,
) -> Path:
    """Ensure a verified Swift BF16 attention overlay exists for `base_dir` and return its path."""
    resolved_swift_source: str | Path = DEFAULT_SWIFT_REPO if swift_source is None else swift_source
    resolved_swift_revision = DEFAULT_SWIFT_REVISION if swift_revision is None else swift_revision
    resolved_base = Path(base_dir).expanduser().resolve()
    manifest_path = resolved_base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Base directory {resolved_base} must contain manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("weight_overlay") is not None:
        verify_overlay_dir(resolved_base, check_hashes=False)
        return resolved_base
    if manifest.get("format") != "qwen4-packed-1":
        raise ValueError(
            "Swift BF16 attention overlay requires a whole Qwen4 checkpoint "
            "(18.6GB, 14.0GB, or 11.8GB); split checkpoints are not supported."
        )

    swift_candidate = Path(resolved_swift_source).expanduser()
    is_local_src = swift_candidate.exists() or str(resolved_swift_source).startswith((".", "/", "~"))
    expected_repo = None if is_local_src else str(resolved_swift_source)
    expected_rev = (
        swift_candidate.resolve().name if (is_local_src and _SHA40_RE.match(swift_candidate.resolve().name)) else None
    ) if is_local_src else resolved_swift_revision
    dir_rev = expected_rev or resolved_swift_revision

    overlay_dir = default_swift_overlay_dir(resolved_base, hf_home=hf_home, swift_revision=dir_rev)
    if _is_matching_overlay(overlay_dir, resolved_base, expected_repo=expected_repo, expected_revision=expected_rev):
        return overlay_dir

    _clean_interrupted_managed_overlay(overlay_dir)
    if not is_local_src and expected_repo is not None:
        sibling = _find_reusable_sibling_overlay(
            overlay_dir.parent,
            exclude_dir=overlay_dir,
            swift_repo=expected_repo,
            swift_revision=resolved_swift_revision,
        )
        if sibling is not None:
            try:
                build_swift_overlay(
                    overlay_dir,
                    base_dir=resolved_base,
                    swift_source=sibling,
                    swift_revision=resolved_swift_revision,
                    force=overlay_dir.exists(),
                    quiet=quiet,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                )
                return overlay_dir
            except RuntimeError as exc:
                if "cancelled" in str(exc).lower():
                    raise
                _clean_interrupted_managed_overlay(overlay_dir)
            except Exception:
                _clean_interrupted_managed_overlay(overlay_dir)

    build_swift_overlay(
        overlay_dir,
        base_dir=resolved_base,
        swift_source=resolved_swift_source,
        swift_revision=resolved_swift_revision,
        hf_base_url=hf_base_url,
        force=overlay_dir.exists(),
        quiet=quiet,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
    )
    return overlay_dir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m runtime_mlx.qwen4.swift_overlay",
        description="Build or verify a local BF16 attention overlay combining a whole LookAtMyQuant Qwen4 base with Swift-Qwen4-35B-A3B.",
    )
    ap.add_argument("-o", "--output", required=True, help="user-specified output directory for the overlay")
    ap.add_argument("--base", default=None, help=f"local whole Qwen4 directory (default: offline HF cache lookup for {DEFAULT_BASE_REPO}@{DEFAULT_BASE_REVISION})")
    ap.add_argument("--swift", default=DEFAULT_SWIFT_REPO, help=f"Swift HF repo ID (default: {DEFAULT_SWIFT_REPO}) or local directory")
    ap.add_argument("--swift-revision", default=DEFAULT_SWIFT_REVISION, help=f"pinned 40-char commit SHA for remote range reads (default: {DEFAULT_SWIFT_REVISION})")
    ap.add_argument("--dry-run", action="store_true", help="validate metadata and shard headers without writing files or downloading weights")
    ap.add_argument("--force", action="store_true", help="rebuild an existing or interrupted overlay directory")
    ap.add_argument("--verify-only", action="store_true", help="verify an existing overlay directory including SHA-256 hashes")
    ap.add_argument("--quiet", action="store_true", help="suppress per-layer progress output")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.verify_only:
            print(json.dumps({"verified": True, "weight_overlay": verify_overlay_dir(args.output, check_hashes=True)}, indent=2))
            return 0
        summary = build_swift_overlay(
            args.output, base_dir=args.base, swift_source=args.swift, swift_revision=args.swift_revision,
            dry_run=args.dry_run, force=args.force, quiet=args.quiet,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError, EOFError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DEFAULT_BASE_REPO", "DEFAULT_BASE_REVISION", "DEFAULT_SWIFT_REPO", "DEFAULT_SWIFT_REVISION",
    "EXPECTED_35B_TENSOR_BYTES", "EXPECTED_35B_TENSOR_COUNT", "OVERLAY_FILE_PATTERN", "OVERLAY_KIND",
    "OVERLAY_VERSION", "PINNED_SWIFT_SHARDS", "ProjectionSpec", "ResolvedTensorRange", "build_parser",
    "build_swift_overlay", "default_swift_overlay_dir", "ensure_swift_overlay", "expected_attention_projections",
    "main", "overlay_fingerprint_parts", "resolve_local_base_dir", "validate_weight_overlay", "verify_overlay_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())
