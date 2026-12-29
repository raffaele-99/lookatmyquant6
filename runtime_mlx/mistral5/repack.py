"""Load-time native MLX Q6/Q8 spine repacking, linear fusions, shortlist DraftHead, and GPU hot-embedding cache for Mistral 5 Nano."""
from __future__ import annotations

import ctypes
import errno
import gc
import mmap
import os
import sys
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from ..common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ..common.repack import repacked_matmul
from ..common.weight_codecs import (
    Cert5p1LM6,
    bf12_exact_dequant,
    bf12_exact_matmul,
    cert5p1_lm6_full,
    cert5p1_lm6_pruned,
    encode_bf12_exact,
    encode_cert5p1_lm6,
    encode_sparse_col_q4_zp16,
    try_encode_zp16,
)
from . import metal_kernels as metal

_REPACK_RATES = frozenset(("lm6", "lm8"))
_GROUP_SIZE = 64
_REPACK_CHUNK_ROWS = 16384
_LOW_RAM_EMBED_ROWS = 16384   # ~96 MiB at dim=3072 BF16; >95% Tekken coverage when non-mmap
_MMAP_EMBED_ROWS = 32768      # 0 MiB MLX / ~0 MiB phys_footprint via clean-mmap; >98.5% Tekken coverage
_HIGH_RAM_EMBED_ROWS = 65536  # ~384 MiB at dim=3072 BF16
_DEFAULT_DRAFT_VOCAB = 65536

_LIBC = ctypes.CDLL(None, use_errno=True)
_PREAD = _LIBC.pread
_PREAD.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_PREAD.restype = ctypes.c_ssize_t


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def repack_bits(rate: str | None = None) -> int:
    """Return target bit-width (`0`, `6`, or `8`) for spine/MTP repacking (`LAMQ_M5_REPACK`, default 1)."""
    raw = os.environ.get("LAMQ_M5_REPACK")
    if raw is None or not raw.strip():
        return 8 if rate == "lm8" else 6
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off"):
        return 0
    if val in ("6", "q6"):
        return 8 if rate == "lm8" else 6
    if val in ("8", "q8"):
        return 8
    if val in ("1", "true", "yes", "on"):
        return 8 if rate == "lm8" else 6
    raise ValueError(f"Invalid LAMQ_M5_REPACK value: {raw!r}")


def repack_enabled() -> bool:
    """Return True if load-time native MLX Q6/Q8 spine/MTP repacking is enabled (`LAMQ_M5_REPACK`, default 1)."""
    return repack_bits() > 0


def repack_lm_head_bits(rate: str | None = None) -> int:
    """Return target bit-width (`0`, `6`, or `8`) for repacking `output.weight` (`LAMQ_M5_REPACK_LM_HEAD`, default 0)."""
    raw = os.environ.get("LAMQ_M5_REPACK_LM_HEAD")
    if raw is None or not raw.strip():
        return 0
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off"):
        return 0
    if val in ("6", "q6"):
        return 6
    if val in ("8", "q8"):
        return 8
    if val in ("1", "true", "yes", "on"):
        return 8 if rate == "lm8" else 6
    raise ValueError(f"Invalid LAMQ_M5_REPACK_LM_HEAD value: {raw!r}")


def default_draft_vocab() -> int:
    """Return contiguous prefix size for MTP draft scoring (`LAMQ_M5_DRAFT_VOCAB`, default 65536; 0 = full vocab)."""
    raw = os.environ.get("LAMQ_M5_DRAFT_VOCAB")
    if raw is None or not raw.strip():
        return _DEFAULT_DRAFT_VOCAB
    val = int(raw.strip())
    return max(0, val)


def draft_head_repack_enabled() -> bool:
    """Return True if `DraftHead` should build a Q6/Q8-repacked copy of the shortlist (`LAMQ_M5_DRAFT_HEAD_Q6`, default 0)."""
    return _parse_bool_env("LAMQ_M5_DRAFT_HEAD_Q6", False)


def bf12_enabled() -> bool:
    """Return True if bit-exact `BF12-Exact` packing is enabled for large BF16 spine linears (`LAMQ_M5_BF12`, default 1)."""
    return _parse_bool_env("LAMQ_M5_BF12", True)


def zp16_enabled() -> bool:
    """Return True if bit-exact `ZP16` scale/bias packing is enabled for Q4_G64 linears (`LAMQ_M5_ZP16`, default 0)."""
    return _parse_bool_env("LAMQ_M5_ZP16", False)


def sparse_w2_enabled() -> bool:
    """Return True if fused `clamped_relu2` column-major zero-skipping Q4+ZP16 is enabled for `w2` (`LAMQ_M5_SPARSE_W2`, default 0)."""
    return _parse_bool_env("LAMQ_M5_SPARSE_W2", False)


def cert5p1_enabled() -> bool:
    """Return True if certified `5+1` progressive `lm_head` pruning is enabled (`LAMQ_M5_CERT5P1`, default 1)."""
    return _parse_bool_env("LAMQ_M5_CERT5P1", True)


def fused_lm6_enabled() -> bool:
    """Return True if zero-Q6-bloat native multi-seed fused `LM6` is enabled (`LAMQ_M5_FUSED_LM6`).

    Defaults to False when Apple Silicon Metal 4 MPP is available so spine and MTP `lm6`
    projections repack to native MLX `Q6_G64` (18.6 TFLOP/s prefill, zero 4-seed RHT
    rotation, and 0.30 ms native `kv_only_step`). Set `LAMQ_M5_FUSED_LM6=1` to opt back in.
    """
    return _parse_bool_env("LAMQ_M5_FUSED_LM6", not metal.mpp_enabled())


def mmap_embed_enabled() -> bool:
    """Return True if clean-mmap GPU hot embeddings are enabled (`LAMQ_M5_MMAP_EMBED`, default 1 on macOS)."""
    if sys.platform != "darwin":
        return False
    return _parse_bool_env("LAMQ_M5_MMAP_EMBED", True)


def default_gpu_embed_rows(vocab_size: int | None = None, *, ram_bytes: int | None = None) -> int:
    """Resolve GPU hot-embedding row count (`LAMQ_M5_GPU_EMBED_ROWS`, auto: 32768 mmap / 16384 <=28 GiB, 65536 >28 GiB)."""
    raw = os.environ.get("LAMQ_M5_GPU_EMBED_ROWS")
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        total = apple_silicon_memory_bytes() if ram_bytes is None else int(ram_bytes)
        if total > HIGH_RAM_BYTES:
            rows = _HIGH_RAM_EMBED_ROWS
        elif mmap_embed_enabled():
            rows = _MMAP_EMBED_ROWS
        else:
            rows = _LOW_RAM_EMBED_ROWS
    else:
        val = raw.strip().lower()
        if val in ("0", "false", "no", "off"):
            rows = 0
        else:
            rows = max(0, int(val))
    if vocab_size is not None:
        rows = min(rows, int(vocab_size))
    return rows


def _read_into(fd: int, offset: int, buf: mx.array) -> None:
    """Read `buf.nbytes` directly from `fd` into an evaluated MLX unified-memory buffer."""
    address = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(buf)))
    pos = 0
    total = buf.nbytes
    while pos < total:
        n = _PREAD(fd, address + pos, min(64 << 20, total - pos), offset + pos)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            raise EOFError(f"short read at offset {offset + pos}")
        pos += n


def _packed_nbytes(p: dict[str, Any]) -> int:
    return sum(v.nbytes for v in p.values() if isinstance(v, mx.array))


def _repacked_nbytes(entry: tuple[mx.array, mx.array, mx.array, int]) -> int:
    wq, sc, bi, _ = entry
    return int(wq.nbytes + sc.nbytes + bi.nbytes)


def _slice_packed_rows(p: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """Return a zero-copy row slice `[start:end]` of a packed dense matrix metadata dict."""
    rows, n = int(p["shape"][0]), int(p["shape"][1])
    codes = p["codes"]
    if codes.ndim == 1:
        codes = codes.reshape(rows, -1)
    scales = p["scales"]
    if scales.ndim == 1 and scales.shape[0] != rows:
        scales = scales.reshape(rows, -1)
    sub = dict(p)
    sub["shape"] = [end - start, n]
    sub["codes"] = codes[start:end]
    sub["scales"] = scales[start:end]
    if p.get("biases") is not None:
        sub["biases"] = p["biases"][start:end]
    return sub


def _is_repack_eligible(p: dict[str, Any], tables: dict[str, mx.array]) -> bool:
    rate = p.get("rate")
    if rate not in _REPACK_RATES or rate not in tables:
        return False
    shape = p.get("shape")
    if not shape or len(shape) != 2:
        return False
    rows, n = int(shape[0]), int(shape[1])
    return rows > 0 and n >= _GROUP_SIZE and (n % _GROUP_SIZE) == 0


def _repack_packed_matrix(
    p: dict[str, Any],
    table: mx.array,
    *,
    bits: int,
    chunk_rows: int = _REPACK_CHUNK_ROWS,
) -> tuple[mx.array, mx.array, mx.array, int]:
    """Decode a rotated `lm6`/`lm8` matrix to BF16 (chunked if large) and quantize to native MLX Q6/Q8."""
    rows = int(p["shape"][0])
    if rows <= chunk_rows:
        w_bf16 = metal.decode_dense_matrix(p, table, dtype=mx.bfloat16)
        wq, sc, bi = mx.quantize(w_bf16, group_size=_GROUP_SIZE, bits=bits)
        del w_bf16
        mx.eval(wq, sc, bi)
        return wq, sc, bi, bits

    wq_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        sub = _slice_packed_rows(p, start, end)
        w_bf16 = metal.decode_dense_matrix(sub, table, dtype=mx.bfloat16)
        wq_c, sc_c, bi_c = mx.quantize(w_bf16, group_size=_GROUP_SIZE, bits=bits)
        del w_bf16
        mx.eval(wq_c, sc_c, bi_c)
        wq_parts.append(wq_c)
        sc_parts.append(sc_c)
        bi_parts.append(bi_c)
    wq = mx.concatenate(wq_parts, axis=0)
    sc = mx.concatenate(sc_parts, axis=0)
    bi = mx.concatenate(bi_parts, axis=0)
    del wq_parts, sc_parts, bi_parts
    mx.eval(wq, sc, bi)
    return wq, sc, bi, bits


def _quantize_bf16_matrix(w: mx.array, *, bits: int) -> tuple[mx.array, mx.array, mx.array, int]:
    w_bf16 = w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w_bf16, group_size=_GROUP_SIZE, bits=bits)
    mx.eval(wq, sc, bi)
    return wq, sc, bi, bits


def _fuse_group(
    decoder: Any,
    fused_name: str,
    keys: list[str],
    *,
    allow_repack: bool,
    target_bits: int = 6,
) -> tuple[bool, int, int, int]:
    """Fuse same-input projections into `decoder.fused[fused_name]`.

    Returns `(fused_ok, num_repacked, bytes_before, bytes_after)`.
    """
    if fused_name in decoder.fused:
        return False, 0, 0, 0

    sources: list[tuple[str, str, int, int]] = []  # (key, kind, rows, n)
    for k in keys:
        if k in decoder.packed:
            p = decoder.packed[k]
            if not _is_repack_eligible(p, decoder.tables):
                return False, 0, 0, 0
            sources.append((k, p["rate"], int(p["shape"][0]), int(p["shape"][1])))
        elif k in decoder.weights:
            w = decoder.weights[k]
            if w.ndim != 2:
                return False, 0, 0, 0
            sources.append((k, "plain", int(w.shape[0]), int(w.shape[1])))
        else:
            return False, 0, 0, 0

    n = sources[0][3]
    if any(s[3] != n for s in sources):
        return False, 0, 0, 0

    splits = tuple(s[2] for s in sources)
    all_plain = all(s[1] == "plain" for s in sources)
    if all_plain:
        ws = [decoder.weights[k] for k, *_ in sources]
        bytes_before = sum(int(w.nbytes) for w in ws)
        dtype = ws[0].dtype
        if any(w.dtype != dtype for w in ws):
            ws = [w.astype(mx.bfloat16) for w in ws]
        w_cat = mx.concatenate(ws, axis=0)
        mx.eval(w_cat)
        decoder.fused[fused_name] = (w_cat, splits)
        # Point individual weights at zero-copy row views so single-linear fallback keeps working with 0 extra RAM.
        off = 0
        for (k, _, m, _) in sources:
            decoder.weights[k] = w_cat[off : off + m]
            off += m
        return True, 0, bytes_before, int(w_cat.nbytes)

    if not allow_repack or n < _GROUP_SIZE or (n % _GROUP_SIZE) != 0:
        return False, 0, 0, 0

    # Zero-Q6-bloat native multi-seed fused LM6 when all members are block-0 lm6 with n % 512 == 0!
    if (
        fused_lm6_enabled()
        and target_bits <= 6
        and n >= 512
        and (n % 512) == 0
        and all(kind == "lm6" for _, kind, _, _ in sources)
        and "lm6" in decoder.tables
    ):
        parts = [decoder.packed[k] for k, *_ in sources]
        flm6 = metal.build_fused_lm6(parts, decoder.tables["lm6"])
        if flm6 is not None:
            bytes_before = sum(_packed_nbytes(p) for p in parts)
            decoder.fused[fused_name] = ("lm6_fused", flm6)
            if not hasattr(decoder, "lm6_native") or decoder.lm6_native is None:
                decoder.lm6_native = {}
            off = 0
            for k, _, m, _ in sources:
                p_orig = decoder.packed.pop(k)
                # Zero-copy slice view into flm6.codes/scales so single-linear fallback uses 0 extra RAM!
                decoder.lm6_native[k] = flm6.slice_single(off, m, int(p_orig["seed"]))
                off += m
            return True, 0, bytes_before, flm6.nbytes

    # Mixed packed + BF16 or all packed lm6/lm8: preserve highest precision across group members.
    bits = 8 if (target_bits >= 8 or any(kind in ("lm8", "plain") for _, kind, _, _ in sources)) else 6
    wq_parts: list[mx.array] = []
    sc_parts: list[mx.array] = []
    bi_parts: list[mx.array] = []
    bytes_before = 0
    num_repacked = 0

    for k, kind, _, _ in sources:
        if kind == "plain":
            w = decoder.weights[k]
            bytes_before += int(w.nbytes)
            wq_i, sc_i, bi_i, _ = _quantize_bf16_matrix(w, bits=bits)
        else:
            p = decoder.packed[k]
            bytes_before += _packed_nbytes(p)
            wq_i, sc_i, bi_i, _ = _repack_packed_matrix(p, decoder.tables[kind], bits=bits)
            num_repacked += 1
        wq_parts.append(wq_i)
        sc_parts.append(sc_i)
        bi_parts.append(bi_i)

    wq_cat = mx.concatenate(wq_parts, axis=0)
    sc_cat = mx.concatenate(sc_parts, axis=0)
    bi_cat = mx.concatenate(bi_parts, axis=0)
    del wq_parts, sc_parts, bi_parts
    mx.eval(wq_cat, sc_cat, bi_cat)

    decoder.fused[fused_name] = (wq_cat, sc_cat, bi_cat, bits, splits)
    off = 0
    for k, kind, m, _ in sources:
        if kind == "plain":
            decoder.weights.pop(k, None)
        else:
            decoder.packed.pop(k, None)
        decoder.repacked[k] = (
            wq_cat[off : off + m],
            sc_cat[off : off + m],
            bi_cat[off : off + m],
            bits,
        )
        off += m
    bytes_after = int(wq_cat.nbytes + sc_cat.nbytes + bi_cat.nbytes)
    return True, num_repacked, bytes_before, bytes_after


def repack_decoder_linears(
    decoder: Any,
    *,
    is_draft: bool = False,
    enable_repack: bool | None = None,
    lm_head_bits: int | None = None,
    target_bits: int | None = None,
) -> dict[str, Any]:
    """Repack eligible `lm6`/`lm8` linears to native MLX Q6/Q8 and build exact same-input linear fusions.

    Populates `decoder.repacked` (`key -> (wq, sc, bi, bits)`) and `decoder.fused`
    (`name -> (wq, sc, bi, bits, splits)` or `(w_cat, splits)`), removing repacked
    entries from `decoder.packed` so unified-memory usage stays flat.
    """
    draft = bool(is_draft or getattr(decoder, "draft", False))
    env_bits = repack_bits("lm6")
    do_repack = (env_bits > 0) if enable_repack is None else bool(enable_repack)
    req_bits = (env_bits or 6) if target_bits is None else int(target_bits)
    if not hasattr(decoder, "repacked") or decoder.repacked is None:
        decoder.repacked = {}
    if not hasattr(decoder, "fused") or decoder.fused is None:
        decoder.fused = {}
    if not hasattr(decoder, "bf12") or decoder.bf12 is None:
        decoder.bf12 = {}
    if not hasattr(decoder, "zp16") or decoder.zp16 is None:
        decoder.zp16 = {}
    if not hasattr(decoder, "sparse_w2") or decoder.sparse_w2 is None:
        decoder.sparse_w2 = {}
    if not hasattr(decoder, "cert5p1") or decoder.cert5p1 is None:
        decoder.cert5p1 = {}
    if not hasattr(decoder, "lm6_native") or decoder.lm6_native is None:
        decoder.lm6_native = {}

    stats: dict[str, Any] = {
        "repacked": 0,
        "fused": 0,
        "qkv_gate_fused": 0,
        "decay_beta_fused": 0,
        "kv_fused": 0,
        "bf12_packed": 0,
        "zp16_packed": 0,
        "sparse_w2_packed": 0,
        "cert5p1_packed": 0,
        "lm6_native_packed": 0,
        "skipped": 0,
        "repack_enabled": do_repack,
        "repack_bits": req_bits if do_repack else 0,
        "lm_head_repacked": False,
        "bytes_before": 0,
        "bytes_after": 0,
    }

    c = getattr(decoder, "c", None)
    if c is not None:
        if draft:
            mtp_layers = int(getattr(c, "mtp_layers", 0))
            for i in range(mtp_layers):
                p = f"mtp_layers.{i}.attention."
                ok, n_rep, bb, ba = _fuse_group(
                    decoder,
                    p + "kv",
                    [p + "wk.weight", p + "wv.weight"],
                    allow_repack=do_repack,
                    target_bits=req_bits,
                )
                if ok:
                    stats["fused"] += 1
                    stats["kv_fused"] += 1
                    stats["repacked"] += n_rep
                    stats["bytes_before"] += bb
                    stats["bytes_after"] += ba
        else:
            for i, kind, _ in getattr(c, "blocks", ()):
                p = f"layers.{i}.attention."
                if kind == "M":
                    ok, n_rep, bb, ba = _fuse_group(
                        decoder,
                        p + "qkv_gate",
                        [
                            p + "wq.weight",
                            p + "wk.weight",
                            p + "wv.weight",
                            p + "wo_gate.weight",
                        ],
                        allow_repack=do_repack,
                        target_bits=req_bits,
                    )
                    if ok:
                        stats["fused"] += 1
                        stats["qkv_gate_fused"] += 1
                        stats["repacked"] += n_rep
                        stats["bytes_before"] += bb
                        stats["bytes_after"] += ba
                    ok, n_rep, bb, ba = _fuse_group(
                        decoder,
                        p + "decay_beta",
                        [p + "w_decay.weight", p + "w_beta.weight"],
                        allow_repack=False,
                    )
                    if ok:
                        stats["fused"] += 1
                        stats["decay_beta_fused"] += 1
                        stats["bytes_before"] += bb
                        stats["bytes_after"] += ba
                else:
                    ok, n_rep, bb, ba = _fuse_group(
                        decoder,
                        p + "kv",
                        [p + "wk.weight", p + "wv.weight"],
                        allow_repack=do_repack,
                        target_bits=req_bits,
                    )
                    if ok:
                        stats["fused"] += 1
                        stats["kv_fused"] += 1
                        stats["repacked"] += n_rep
                        stats["bytes_before"] += bb
                        stats["bytes_after"] += ba

    for key in list(decoder.packed.keys()):
        p = decoder.packed[key]
        if key == "output.weight":
            head_bits = (
                repack_lm_head_bits(p.get("rate"))
                if lm_head_bits is None
                else int(lm_head_bits)
            )
            if head_bits in (6, 8) and _is_repack_eligible(p, decoder.tables):
                bb = _packed_nbytes(p)
                entry = _repack_packed_matrix(p, decoder.tables[p["rate"]], bits=head_bits)
                decoder.repacked[key] = entry
                del decoder.packed[key]
                stats["repacked"] += 1
                stats["lm_head_repacked"] = True
                stats["bytes_before"] += bb
                stats["bytes_after"] += _repacked_nbytes(entry)
            elif (
                do_repack
                and not draft
                and cert5p1_enabled()
                and p.get("rate") == "lm6"
                and "lm6" in decoder.tables
                and int(p["shape"][1]) >= 1024
                and (int(p["shape"][1]) % 1024) == 0
            ):
                rows, cols = int(p["shape"][0]), int(p["shape"][1])
                head = encode_cert5p1_lm6(
                    p["codes"],
                    p["scales"],
                    rows,
                    cols,
                    book=decoder.tables["lm6"],
                    seed=int(p.get("seed", 0)),
                    block=int(p.get("block", 0)),
                )
                if head is not None:
                    bb = _packed_nbytes(p)
                    decoder.cert5p1[key] = head
                    del decoder.packed[key]
                    stats["cert5p1_packed"] += 1
                    stats["bytes_before"] += bb
                    stats["bytes_after"] += head.nbytes
                else:
                    stats["skipped"] += 1
            else:
                stats["skipped"] += 1
            continue

        if do_repack and _is_repack_eligible(p, decoder.tables):
            bb = _packed_nbytes(p)
            if (
                fused_lm6_enabled()
                and req_bits <= 6
                and p["rate"] == "lm6"
                and int(p["shape"][1]) >= 512
                and (int(p["shape"][1]) % 512) == 0
                and (int(p["shape"][0]) % 32) == 0
                and p.get("block", 0) == 0
            ):
                flm6 = metal.build_fused_lm6([p], decoder.tables["lm6"])
                if flm6 is not None:
                    decoder.lm6_native[key] = flm6
                    del decoder.packed[key]
                    stats["lm6_native_packed"] += 1
                    stats["bytes_before"] += bb
                    stats["bytes_after"] += flm6.nbytes
                    continue
            bits = 8 if (p["rate"] == "lm8" or req_bits >= 8) else 6
            entry = _repack_packed_matrix(p, decoder.tables[p["rate"]], bits=bits)
            decoder.repacked[key] = entry
            del decoder.packed[key]
            stats["repacked"] += 1
            stats["bytes_before"] += bb
            stats["bytes_after"] += _repacked_nbytes(entry)
        else:
            stats["skipped"] += 1

    # Repack BF16 routed_expert_down_proj / routed_expert_up_proj and DSA indexer
    # projections (whose outputs are FP8-rounded) to native MLX Q8_G64 (~142 MB RAM saved).
    if do_repack:
        for key in list(decoder.weights.keys()):
            if not key.endswith(
                (
                    "routed_expert_down_proj.weight",
                    "routed_expert_up_proj.weight",
                    "indexer.wq_b.weight",
                    "indexer.wk.weight",
                )
            ):
                continue
            w = decoder.weights[key]
            if w.ndim != 2 or w.shape[1] < _GROUP_SIZE or (w.shape[1] % _GROUP_SIZE) != 0:
                continue
            bb = int(w.nbytes)
            entry = _quantize_bf16_matrix(w, bits=8)
            decoder.repacked[key] = entry
            del decoder.weights[key]
            stats["repacked"] += 1
            stats["bytes_before"] += bb
            stats["bytes_after"] += _repacked_nbytes(entry)

        # Bit-exact SparseColQ4ZP16 for clamped_relu2 w2 (dense ffn.w2 + shared_experts.w2)
        # and bit-exact ZP16 for remaining Q4_G64 linears (w1, etc.).
        use_sp_w2 = (not draft) and sparse_w2_enabled()
        use_zp16 = zp16_enabled()
        if use_sp_w2 or use_zp16:
            for key in list(decoder.packed.keys()):
                p = decoder.packed[key]
                if p.get("rate") != "q4_g64":
                    continue
                if use_sp_w2 and key.endswith((".ffn.w2.weight", ".shared_experts.w2.weight")):
                    sp = encode_sparse_col_q4_zp16(p["codes"], p["scales"], p["biases"])
                    if sp is not None and sp.nbytes < _packed_nbytes(p):
                        bb = _packed_nbytes(p)
                        decoder.sparse_w2[key] = sp
                        del decoder.packed[key]
                        stats["sparse_w2_packed"] += 1
                        stats["bytes_before"] += bb
                        stats["bytes_after"] += sp.nbytes
                        continue
                if use_zp16:
                    zp = try_encode_zp16(p["scales"], p["biases"], bits=4)
                    if zp is not None:
                        bb = _packed_nbytes(p)
                        decoder.zp16[key] = (p["codes"], zp)
                        del decoder.packed[key]
                        stats["zp16_packed"] += 1
                        stats["bytes_before"] += bb
                        stats["bytes_after"] += int(p["codes"].nbytes + zp.nbytes)

        # Bit-exact zero-LUT 2-adic BF12-Exact for large (>=256 KiB) BF16 spine linears
        # (28x gate.weight, fused decay_beta, plain kv/wq_a, etc.; -24.9% RAM, 3.7x-4.3x faster gates).
        if bf12_enabled():
            _BF12_MIN_BYTES = 262_144
            fused_child_keys: set[str] = set()
            for fname, entry in list(decoder.fused.items()):
                if len(entry) != 2 or not isinstance(entry[0], mx.array):
                    continue
                w_cat, splits = entry
                if w_cat.ndim != 2 or w_cat.dtype != mx.bfloat16 or w_cat.nbytes < _BF12_MIN_BYTES:
                    continue
                mat = encode_bf12_exact(w_cat)
                if mat is None:
                    continue
                bb = int(w_cat.nbytes)
                decoder.fused[fname] = ("bf12", mat, splits)
                stats["bf12_packed"] += 1
                stats["bytes_before"] += bb
                stats["bytes_after"] += mat.nbytes
                # Drop parent views in decoder.weights so w_cat is genuinely freed!
                if fname.endswith(".decay_beta"):
                    pref = fname[: -len("decay_beta")]
                    fused_child_keys.update((pref + "w_decay.weight", pref + "w_beta.weight"))
                elif fname.endswith(".kv"):
                    pref = fname[: -len("kv")]
                    fused_child_keys.update((pref + "wk.weight", pref + "wv.weight"))
            for ck in fused_child_keys:
                decoder.weights.pop(ck, None)

            for key in list(decoder.weights.keys()):
                if not key.endswith(".weight"):
                    continue
                if key.endswith(
                    (
                        "norm.weight",
                        "conv1d.weight",
                        "q_conv.weight",
                        "k_conv.weight",
                        "v_conv.weight",
                        "embeddings.weight",
                        "output.weight",
                    )
                ):
                    continue
                w = decoder.weights[key]
                if w.ndim != 2 or w.dtype != mx.bfloat16 or w.nbytes < _BF12_MIN_BYTES:
                    continue
                mat = encode_bf12_exact(w)
                if mat is None:
                    continue
                bb = int(w.nbytes)
                decoder.bf12[key] = mat
                del decoder.weights[key]
                stats["bf12_packed"] += 1
                stats["bytes_before"] += bb
                stats["bytes_after"] += mat.nbytes

    graphs = getattr(decoder, "graphs", None)
    if isinstance(graphs, dict):
        graphs.clear()
    mx.clear_cache()
    return stats


def call_repacked(x: mx.array, entry: tuple[mx.array, mx.array, mx.array, int]) -> mx.array:
    """Apply a single repacked `(wq, sc, bi, bits)` linear using native MLX `quantized_matmul`."""
    wq, sc, bi, bits = entry
    return repacked_matmul(x, wq, sc, bi, bits)


def call_fused(
    x: mx.array,
    entry: tuple[Any, ...],
    *,
    hoisted_bf12: dict[int, mx.array] | None = None,
    return_raw: bool = False,
):
    """Apply a fused quantized `(wq, sc, bi, bits, splits)`, `("lm6_fused", flm6)`, `("bf12", mat, splits)`, or BF16 `(w_cat, splits)` projection."""
    if len(entry) == 2 and entry[0] == "lm6_fused":
        return metal.fused_lm6_call(x, entry[1], return_raw=return_raw)
    if len(entry) == 5:
        wq, sc, bi, bits, splits = entry
        y = repacked_matmul(x, wq, sc, bi, bits)
    elif len(entry) == 3 and entry[0] == "bf12":
        _, mat, splits = entry
        if hoisted_bf12 is not None and (x.size // mat.cols) > 8:
            w = hoisted_bf12.get(id(mat))
            if w is None:
                w = bf12_exact_dequant(mat)
                mx.eval(w)
                hoisted_bf12[id(mat)] = w
            y = mx.matmul(x, w.T).astype(x.dtype)
        else:
            y = bf12_exact_matmul(x, mat)
    elif len(entry) == 2:
        w_cat, splits = entry
        y = metal.plain(x, w_cat)
    else:
        raise ValueError(f"Unsupported fused linear entry of length {len(entry)}")
    if return_raw:
        return y, splits
    if len(splits) == 1:
        return [y]
    outs: list[mx.array] = []
    off = 0
    for m in splits:
        outs.append(y[..., off : off + m])
        off += m
    return outs


class DraftHead:
    """Frequency-ordered contiguous-prefix shortlist head for Tekken v15 MTP drafting.

    Tekken v15 orders special tokens (`0..offset-1`) followed by BPE merges strictly by
    merge rank (highest frequency first), so slicing `[0..shortlist_size)` covers the
    vast majority of generated tokens at a fraction of full-vocabulary bandwidth with
    zero extra RAM in default `lm6` slice mode.
    """

    def __init__(
        self,
        output_packed: dict[str, Any] | None,
        output_table: mx.array | None,
        output_repacked: tuple[mx.array, mx.array, mx.array, int] | None = None,
        *,
        shortlist_size: int | None = None,
        repack_shortlist: bool | None = None,
        output_weight: mx.array | None = None,
        output_cert5p1: Cert5p1LM6 | None = None,
    ) -> None:
        self._packed = output_packed
        self._table = output_table
        self._repacked = output_repacked
        self._weight = output_weight
        self._cert5p1 = output_cert5p1

        if output_repacked is not None:
            wq, sc, _, _ = output_repacked
            self.vocab_size = int(wq.shape[0])
            self.dim = int(sc.shape[1]) * _GROUP_SIZE
        elif output_cert5p1 is not None:
            self.vocab_size = int(output_cert5p1.rows)
            self.dim = int(output_cert5p1.cols)
        elif output_packed is not None:
            self.vocab_size = int(output_packed["shape"][0])
            self.dim = int(output_packed["shape"][1])
        elif output_weight is not None:
            self.vocab_size = int(output_weight.shape[0])
            self.dim = int(output_weight.shape[1])
        else:
            raise ValueError("DraftHead requires output_packed, output_repacked, output_cert5p1, or output_weight")

        req_shortlist = default_draft_vocab() if shortlist_size is None else int(shortlist_size)
        if req_shortlist <= 0 or req_shortlist >= self.vocab_size:
            self.shortlist_size = self.vocab_size
        else:
            self.shortlist_size = req_shortlist
        self.is_shortlisted = self.shortlist_size < self.vocab_size

        want_q_shortlist = draft_head_repack_enabled() if repack_shortlist is None else bool(repack_shortlist)
        self._shortlist_repacked: tuple[mx.array, mx.array, mx.array, int] | None = None
        self._shortlist_packed: dict[str, Any] | None = None
        self._shortlist_weight: mx.array | None = None
        self._shortlist_cert5p1: Cert5p1LM6 | None = None

        s = self.shortlist_size
        if self._repacked is not None:
            wq, sc, bi, bits = self._repacked
            self._shortlist_repacked = (wq[:s], sc[:s], bi[:s], bits) if self.is_shortlisted else self._repacked
        elif self._cert5p1 is not None:
            self._shortlist_cert5p1 = self._cert5p1.slice_rows(0, s) if self.is_shortlisted else self._cert5p1
        elif self._packed is not None:
            sub_p = _slice_packed_rows(self._packed, 0, s) if self.is_shortlisted else self._packed
            rate = sub_p.get("rate")
            if (
                want_q_shortlist
                and rate in _REPACK_RATES
                and self._table is not None
                and self.dim >= _GROUP_SIZE
                and (self.dim % _GROUP_SIZE) == 0
            ):
                bits = 6 if rate == "lm6" else 8
                self._shortlist_repacked = _repack_packed_matrix(sub_p, self._table, bits=bits)
            else:
                self._shortlist_packed = sub_p
        elif self._weight is not None:
            self._shortlist_weight = self._weight[:s] if self.is_shortlisted else self._weight

        self._draft_vocab_ids: mx.array | None = None
        self._default_seed_ids: mx.array | None = None
        self._shortlist_seed_ids: mx.array | None = None
        if self._cert5p1 is not None:
            # Frequent Tekken special + top-merge BPE rows for zero-sync GPU threshold seeding (~12 us).
            if self.vocab_size >= 1256:
                s_np = np.concatenate([np.arange(0, 64, dtype=np.int32), np.arange(1000, 1192, dtype=np.int32)])
            else:
                s_np = np.arange(0, min(256, self.vocab_size), dtype=np.int32)
            self._default_seed_ids = mx.array(s_np, dtype=mx.int32)
            s_sub = s_np[s_np < self.shortlist_size]
            if s_sub.size == 0:
                s_sub = np.arange(0, min(64, self.shortlist_size), dtype=np.int32)
            self._shortlist_seed_ids = mx.array(s_sub, dtype=mx.int32)
            mx.eval(self._default_seed_ids, self._shortlist_seed_ids)

    @property
    def has_repacked_shortlist(self) -> bool:
        """Return True if `draft_logits` uses native MLX Q6/Q8 `quantized_matmul`."""
        return self._shortlist_repacked is not None

    @property
    def draft_vocab_ids(self) -> mx.array:
        """Contiguous `[0..shortlist_size)` int32 token ID vector for subset rejection verification."""
        if self._draft_vocab_ids is None:
            self._draft_vocab_ids = mx.arange(self.shortlist_size, dtype=mx.int32)
            mx.eval(self._draft_vocab_ids)
        return self._draft_vocab_ids

    @classmethod
    def from_runtime(
        cls,
        runtime: Any,
        *,
        shortlist_size: int | None = None,
        repack_shortlist: bool | None = None,
    ) -> DraftHead | None:
        """Build a `DraftHead` from a `M5RuntimeMLX` target decoder, or return None if unavailable."""
        target = getattr(runtime, "target", None)
        if target is None:
            return None
        repacked = getattr(target, "repacked", None) or {}
        packed = getattr(target, "packed", None) or {}
        cert5p1 = getattr(target, "cert5p1", None) or {}
        weights = getattr(target, "weights", None) or {}
        tables = getattr(target, "tables", None) or {}

        out_rep = repacked.get("output.weight")
        out_p = packed.get("output.weight")
        out_c5 = cert5p1.get("output.weight")
        out_w = weights.get("output.weight")
        if out_rep is None and out_p is None and out_c5 is None and out_w is None:
            return None
        table = (
            tables.get("lm6")
            if out_c5 is not None
            else (tables.get(out_p["rate"]) if out_p is not None else None)
        )
        return cls(
            out_p,
            table,
            out_rep,
            shortlist_size=shortlist_size,
            repack_shortlist=repack_shortlist,
            output_weight=out_w,
            output_cert5p1=out_c5,
        )

    @staticmethod
    def _eval_packed(x_f32: mx.array, p: dict[str, Any], table: mx.array | None) -> mx.array:
        if p.get("rate") == "q4_g64":
            return mx.quantized_matmul(
                x_f32,
                p["codes"],
                scales=p["scales"],
                biases=p["biases"],
                transpose=True,
                group_size=p["group_size"],
                bits=p["bits"],
            ).astype(mx.float32)
        assert table is not None
        return metal.dense(x_f32, p, table)

    def draft_logits(
        self,
        hidden: mx.array,
        *,
        pruned: bool = False,
        log_margin: float = 0.0,
    ) -> mx.array:
        """Score only the contiguous prefix `[0..shortlist_size)` in FP32."""
        x_f32 = hidden.astype(mx.float32)
        if self._shortlist_repacked is not None:
            return call_repacked(x_f32, self._shortlist_repacked).astype(mx.float32)
        if self._shortlist_cert5p1 is not None:
            assert self._table is not None
            z = metal.rotate(x_f32, self._shortlist_cert5p1.seed, self._shortlist_cert5p1.block)
            if pruned and self._shortlist_seed_ids is not None:
                return cert5p1_lm6_pruned(
                    z,
                    self._shortlist_cert5p1,
                    self._table,
                    seed_ids=self._shortlist_seed_ids,
                    log_margin=log_margin,
                )
            return cert5p1_lm6_full(z, self._shortlist_cert5p1, self._table)
        if self._shortlist_packed is not None:
            return self._eval_packed(x_f32, self._shortlist_packed, self._table)
        assert self._shortlist_weight is not None
        return metal.plain(x_f32, self._shortlist_weight)

    def full_logits(
        self,
        hidden: mx.array,
        *,
        pruned: bool = False,
        extra_seeds: list[int] | None = None,
        log_margin: float = 0.0,
    ) -> mx.array:
        """Score the full vocabulary `[0..vocab_size)` in FP32 for target verification."""
        x_f32 = hidden.astype(mx.float32)
        if self._repacked is not None:
            return call_repacked(x_f32, self._repacked).astype(mx.float32)
        if self._cert5p1 is not None:
            assert self._table is not None
            z = metal.rotate(x_f32, self._cert5p1.seed, self._cert5p1.block)
            if pruned and self._default_seed_ids is not None:
                s_ids = self._default_seed_ids
                if extra_seeds:
                    valid = [int(i) for i in extra_seeds if 0 <= int(i) < self.vocab_size]
                    if valid:
                        s_ids = mx.concatenate([s_ids, mx.array(valid, dtype=mx.int32)], axis=0)
                return cert5p1_lm6_pruned(
                    z,
                    self._cert5p1,
                    self._table,
                    seed_ids=s_ids,
                    log_margin=log_margin,
                )
            return cert5p1_lm6_full(z, self._cert5p1, self._table)
        if self._packed is not None:
            return self._eval_packed(x_f32, self._packed, self._table)
        assert self._weight is not None
        return metal.plain(x_f32, self._weight)


class HotEmbedCache:
    """Zero-copy clean-mmap (macOS) or GPU-resident BF16 prefix table `[0..num_rows)` for MTP chaining."""

    def __init__(self, fd: Any, vocab_size: int, dim: int, num_rows: int) -> None:
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        if self.vocab_size <= 0 or self.dim <= 0:
            raise ValueError("vocab_size and dim must be positive")
        self.num_rows = max(0, min(int(num_rows), self.vocab_size))
        self.table: mx.array | None = None
        self._mm: mmap.mmap | None = None
        self._mm_u16: np.ndarray | None = None
        self._mm_fd: int | None = None
        self._total_bytes: int = self.vocab_size * self.dim * 2
        if self.num_rows == 0:
            return
        raw_fd = fd if isinstance(fd, int) else int(fd.fileno())
        nbytes = self.num_rows * self.dim * 2
        if mmap_embed_enabled() and nbytes >= 16384:
            try:
                fsize = os.fstat(raw_fd).st_size
                if fsize >= self._total_bytes >= 16384:
                    mm = mmap.mmap(raw_fd, self._total_bytes, access=mmap.ACCESS_READ)
                    self._mm = mm
                    # The caller can close its descriptor as soon as construction finishes.
                    self._mm_fd = os.dup(raw_fd)
                    self._mm_u16 = np.frombuffer(
                        mm, dtype=np.uint16, count=self.vocab_size * self.dim
                    ).reshape(self.vocab_size, self.dim)
                    if (
                        sys.platform == "darwin"
                        and nbytes >= 1_000_000
                        and os.environ.get("LAMQ_M5_WARM_MMAP_EMBED", "1")
                        .strip()
                        .lower()
                        not in ("0", "false", "no", "off")
                    ):
                        self.advise_mmap_warm()
                    return
            except OSError:
                self.close()
        buf = mx.empty((nbytes,), mx.uint8)
        mx.eval(buf)
        _read_into(raw_fd, 0, buf)
        self.table = buf.view(mx.bfloat16).reshape(self.num_rows, self.dim)
        mx.eval(self.table)

    @property
    def is_mmap(self) -> bool:
        return self._mm_u16 is not None

    @property
    def is_active(self) -> bool:
        return (self._mm_u16 is not None or self.table is not None) and self.num_rows > 0

    @property
    def nbytes(self) -> int:
        return int(self.table.nbytes) if self.table is not None else 0

    def advise_mmap_warm(self) -> None:
        """Restore only the mapped prefix that the native embedding kernel uses."""
        if self._mm is not None and self._mm_fd is not None:
            from .model import _warm_mmap_active

            _warm_mmap_active(self._mm_fd, self._mm, limit_bytes=self.num_rows * self.dim * 2)

    def gpu_ptr_view(self) -> Any:
        """Return a zero-copy `LamqPtrView` covering `[0..num_rows)` for native Metal 4 binding."""
        from ..common.native_metal import LamqPtrView, mx_ptr_view

        if self._mm_u16 is not None and self.num_rows > 0:
            raw_bytes = self.num_rows * self.dim * 2
            map_bytes = min(self._total_bytes, (raw_bytes + 16383) & ~16383)
            return LamqPtrView(int(self._mm_u16.ctypes.data), int(map_bytes))
        if self.table is not None:
            return mx_ptr_view(self.table)
        return LamqPtrView(0, 0)

    def in_cache(self, token_id: int) -> bool:
        """Return True if `token_id` is resident in the GPU hot-embedding table."""
        return self.is_active and 0 <= int(token_id) < self.num_rows

    def all_in_cache(self, token_ids: Any) -> bool:
        """Return True if every token ID in `token_ids` resides in `[0, num_rows)`."""
        if not self.is_active:
            return False
        arr = np.asarray(token_ids, dtype=np.int64)
        return bool(arr.size > 0 and arr.min() >= 0 and arr.max() < self.num_rows)

    def lookup_gpu(self, token_mx: mx.array) -> mx.array:
        """Gather BF16 embeddings on GPU (or clean-mmap fallback) for `0 <= token_mx < num_rows`."""
        if self.table is not None:
            return self.table[token_mx]
        if self._mm_u16 is not None:
            idx_np = np.asarray(token_mx, dtype=np.int64)
            return mx.array(np.ascontiguousarray(self._mm_u16[idx_np])).view(mx.bfloat16)
        raise RuntimeError("HotEmbedCache is disabled (num_rows=0)")

    def lookup_all(self, token_ids: Any) -> mx.array:
        """Gather BF16 embeddings for any token IDs in `[0, vocab_size)` directly from clean-mmap."""
        if self._mm_u16 is None:
            raise RuntimeError("HotEmbedCache is not clean-mmap backed")
        arr = np.asarray(token_ids, dtype=np.int64)
        if not arr.size or int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise ValueError("invalid token IDs")
        return mx.array(np.ascontiguousarray(self._mm_u16[arr])).view(mx.bfloat16)

    def lookup_or_fallback(self, token_ids: Any, fallback_embed: Callable[[Any], mx.array]) -> mx.array:
        """Use GPU table when all IDs fit in `[0, num_rows)`, otherwise delegate to `fallback_embed`."""
        if self.all_in_cache(token_ids):
            if self._mm_u16 is not None:
                arr = np.asarray(token_ids, dtype=np.int64)
                return mx.array(np.ascontiguousarray(self._mm_u16[arr])).view(mx.bfloat16)
            arr = np.asarray(token_ids, dtype=np.int32)
            return self.lookup_gpu(mx.array(arr, dtype=mx.int32))
        return fallback_embed(token_ids)

    def close(self) -> None:
        self._mm_u16 = None
        if self._mm_fd is not None:
            os.close(self._mm_fd)
            self._mm_fd = None
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            try:
                mm.close()
            except BufferError:
                gc.collect()
                try:
                    mm.close()
                except BufferError:
                    pass
        self.table = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def from_runtime(cls, runtime: Any, *, num_rows: int | None = None) -> HotEmbedCache | None:
        """Create a `HotEmbedCache` from a `M5RuntimeMLX` instance, or return None when disabled."""
        fd = getattr(runtime, "fd", None)
        cfg = getattr(runtime, "config", None)
        if fd is None or cfg is None:
            return None
        rows = default_gpu_embed_rows(cfg.vocab_size) if num_rows is None else min(max(0, int(num_rows)), cfg.vocab_size)
        if rows <= 0:
            return None
        return cls(fd, cfg.vocab_size, cfg.dim, rows)


__all__ = [
    "DraftHead",
    "HotEmbedCache",
    "bf12_enabled",
    "call_fused",
    "call_repacked",
    "cert5p1_enabled",
    "default_draft_vocab",
    "default_gpu_embed_rows",
    "draft_head_repack_enabled",
    "fused_lm6_enabled",
    "mmap_embed_enabled",
    "repack_bits",
    "repack_decoder_linears",
    "repack_enabled",
    "repack_lm_head_bits",
    "sparse_w2_enabled",
    "zp16_enabled",
]
