"""Synthetic parity, O(1) GDP rollback, FastArenaRing split-MoE, and cache lifecycle tests for Mistral 5 native Metal 4."""
from __future__ import annotations

import ctypes
import mmap
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.native_metal import native_metal_enabled
from runtime_mlx.mistral5 import MIXED_RATES
from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5.model import ModelState, _Arena, _Decoder
from runtime_mlx.mistral5.native import (
    Mistral5NativeMtpEngine,
    Mistral5NativeTargetEngine,
    mistral5_native_enabled,
)
from runtime_mlx.mistral5.repack import DraftHead, HotEmbedCache, repack_decoder_linears


pytestmark = pytest.mark.skipif(
    not (native_metal_enabled() and mistral5_native_enabled() and mx.default_device() == mx.gpu),
    reason="Requires Apple Silicon Metal 4 GPU and LAMQ_M5_NATIVE_METAL=1",
)


def _cos(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64).ravel()
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(af, bf) / (na * nb + 1e-12))


def _rand_bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)


def _make_lm6_packed(rng: np.random.Generator, rows: int, cols: int, seed: int) -> dict:
    row_bytes = (cols * 6) // 8
    codes = mx.array(rng.integers(0, 256, size=(rows, row_bytes), dtype=np.uint8))
    scales = mx.array((rng.uniform(0.01, 0.04, size=(rows,))).astype(np.float16))
    return {
        "rate": "lm6",
        "shape": [rows, cols],
        "seed": seed,
        "block": 0,
        "codes": codes,
        "scales": scales,
    }


def _make_q4_packed(rng: np.random.Generator, rows: int, cols: int) -> dict:
    w = _rand_bf16(rng, (rows, cols), scale=0.04)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return {
        "rate": "q4_g64",
        "shape": [rows, cols],
        "group_size": 64,
        "bits": 4,
        "codes": wq,
        "scales": sc,
        "biases": bi,
    }


def _make_books(rng: np.random.Generator) -> dict[str, mx.array]:
    lm6_book = mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float16))
    # Rates 3..6 share one codebook (matching real Mistral 5 Nano so mixed_fiber128_tables activates!)
    shared_r36 = mx.array(rng.uniform(-1.5, 1.5, size=(4096,)).astype(np.float16))
    r1_book = mx.array(rng.uniform(-1.5, 1.5, size=(4096,)).astype(np.float16))
    other_book = mx.array(rng.uniform(-1.5, 1.5, size=(4096,)).astype(np.float16))
    tables = {"lm6": lm6_book}
    for idx, rate in enumerate(MIXED_RATES):
        if idx in (3, 4, 5, 6):
            tables[rate] = shared_r36
        elif idx == 1:
            tables[rate] = r1_book
        else:
            tables[rate] = other_book
    mx.eval(tables)
    return tables


def _make_rtr2_expert_record(rng: np.random.Generator) -> np.ndarray:
    """Create one compact random `rtr2` expert record (1,582,592 bytes = 395,648 uint32 words) with small scales."""
    eb_words = metal.expert_bytes(768, 4096, "rtr2") // 4
    rec = rng.integers(0, 1 << 32, size=(eb_words,), dtype=np.uint32)
    # Clamp W1 scales (4096 halfs at word offset 4096*48) and W2 scales (768 halfs at word offset 4096*48+2048+768*256)
    w1_sc_u16 = (rng.uniform(0.005, 0.02, size=(4096,)).astype(np.float16)).view(np.uint16)
    rec[4096 * 48 : 4096 * 48 + 2048] = w1_sc_u16.view(np.uint32)
    w2_base = 4096 * 48 + 2048
    w2_sc_u16 = (rng.uniform(0.005, 0.02, size=(768,)).astype(np.float16)).view(np.uint16)
    rec[w2_base + 768 * 256 : w2_base + 768 * 256 + 384] = w2_sc_u16.view(np.uint32)
    return rec


def _make_mxfp4_expert_record(rng: np.random.Generator) -> np.ndarray:
    """Create one random MXFP4 (`mtp_stock`) expert record (3,342,336 B = 835,584 uint32 words)."""
    eb_words = metal.expert_bytes(768, 4096, "mxfp4") // 4
    rec = rng.integers(0, 1 << 32, size=(eb_words,), dtype=np.uint32)
    # W1 E8M0 scales: 4096 * 24 bytes = 24576 words at offset 4096 * 96 = 393216
    w1_e = rng.integers(118, 123, size=(4096 * 24,), dtype=np.uint8)
    rec[393216 : 393216 + 24576] = w1_e.view(np.uint32)
    # W2 E8M0 scales: 768 * 128 bytes = 24576 words at offset 417792 + 768 * 512 = 811008
    w2_e = rng.integers(118, 123, size=(768 * 128,), dtype=np.uint8)
    rec[811008 : 811008 + 24576] = w2_e.view(np.uint32)
    return rec


def _make_mixed_expert_record(rng: np.random.Generator, rate_idx: int) -> np.ndarray:
    rate = MIXED_RATES[rate_idx]
    width = 8 + 2 * rate_idx
    w1_stride = (768 * width + 255) // 256
    w2_stride = (4096 * width + 255) // 256
    eb_words = metal.expert_bytes(768, 4096, rate) // 4
    rec = rng.integers(0, 1 << 32, size=(eb_words,), dtype=np.uint32)
    w1_sc = (rng.uniform(0.005, 0.02, size=(4096,)).astype(np.float16)).view(np.uint16)
    rec[4096 * w1_stride : 4096 * w1_stride + 2048] = w1_sc.view(np.uint32)
    w2_base = 4096 * w1_stride + 2048
    w2_sc = (rng.uniform(0.005, 0.02, size=(768,)).astype(np.float16)).view(np.uint16)
    rec[w2_base + 768 * w2_stride : w2_base + 768 * w2_stride + 384] = w2_sc.view(np.uint32)
    return rec


def _build_synthetic_mtp(
    rng: np.random.Generator,
    *,
    index_topk: int = 32,
    fp8_kv: bool = True,
    vocab_size: int = 2048,
    shortlist_size: int = 1024,
    rate: str = "rtr2",
) -> tuple[_Decoder, DraftHead, HotEmbedCache, tempfile.TemporaryDirectory]:
    c = SimpleNamespace(
        dim=3072,
        vocab_size=vocab_size,
        blocks=[],
        heads=16,
        head_dim=256,
        norm_eps=1e-5,
        sharing=["full"],
        index_heads=4,
        index_dim=128,
        index_topk=index_topk,
        index_eps=1e-6,
        fp8_index=True,
        fp8_kv=fp8_kv,
        linear_heads=24,
        key_dim=128,
        value_dim=64,
        kernel=4,
        decay_floor=None,
        experts=512,
        top_k=10,
        latent=768,
        expert_hidden=4096,
        routed_scale=3.16,
        streams=3,
        max_forget=0.1,
        max_position_embeddings=8192,
        mtp_layers=1,
        mtp_depth=3,
        mtp_fp8_kv=fp8_kv,
    )
    dec = object.__new__(_Decoder)
    dec.c = c
    dec.draft = True
    dec.tables = _make_books(rng)
    dec.weights = {
        "mtp_norm_e.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_norm_h.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_norm.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.attention_norm.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.attention.wk.weight": _rand_bf16(rng, (256, 3072), 0.04),
        "mtp_layers.0.attention.wv.weight": _rand_bf16(rng, (256, 3072), 0.04),
        "mtp_layers.0.attention.indexer.k_norm.weight": _rand_bf16(rng, (128,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.attention.indexer.k_norm.bias": _rand_bf16(rng, (128,), 0.05),
        "mtp_layers.0.attention.indexer.q_input_norm.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.attention.indexer.q_input_norm.bias": _rand_bf16(rng, (3072,), 0.05),
        "mtp_layers.0.attention.indexer.wk.weight": _rand_bf16(rng, (128, 3072), 0.04),
        "mtp_layers.0.attention.indexer.wq_b.weight": _rand_bf16(rng, (512, 3072), 0.04),
        "mtp_layers.0.attention.indexer.weights_proj.weight": _rand_bf16(rng, (4, 3072), 0.04),
        "mtp_layers.0.shortcut_moe_pre_norm.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.gate.weight": _rand_bf16(rng, (512, 3072), 0.04),
        "mtp_layers.0.router_biases": mx.array(rng.standard_normal((512,)).astype(np.float32) * 0.05),
        "mtp_layers.0.routed_expert_down_proj.weight": _rand_bf16(rng, (768, 3072), 0.04),
        "mtp_layers.0.routed_expert_norm.weight": _rand_bf16(rng, (768,), 0.5) + mx.array(1.0, mx.bfloat16),
        "mtp_layers.0.routed_expert_up_proj.weight": _rand_bf16(rng, (3072, 768), 0.04),
        "mtp_layers.0.ffn_norm.weight": _rand_bf16(rng, (3072,), 0.5) + mx.array(1.0, mx.bfloat16),
    }
    dec.packed = {
        "mtp_linear.weight": _make_lm6_packed(rng, 3072, 6144, 111),
        "mtp_layers.0.attention.wq.weight": _make_lm6_packed(rng, 4096, 3072, 222),
        "mtp_layers.0.attention.wo.weight": _make_lm6_packed(rng, 3072, 4096, 333),
        "mtp_layers.0.shared_experts.w1.weight": _make_lm6_packed(rng, 4096, 3072, 444),
        "mtp_layers.0.shared_experts.w2.weight": _make_lm6_packed(rng, 3072, 4096, 555),
    }
    dec.repacked = {}
    dec.fused = {}
    dec.bf12 = {}
    dec.zp16 = {}
    dec.sparse_w2 = {}
    dec.cert5p1 = {}
    dec.lm6_native = {}
    dec.readers = {}
    dec.writers = {}
    dec.conv = {}
    dec.graphs = {}
    dec._la_predictor = None
    dec._la_predictor_built = False
    dec._native_mtp = None
    dec._native_mtp_checked = True  # control explicitly in tests
    dec._native_target = None
    dec._native_target_checked = True
    dec._native_draft_head = None
    dec._native_hot_embed = None

    bias_np = np.full((512,), -20.0, dtype=np.float32)
    bias_np[:16] = rng.uniform(0.0, 0.5, size=(16,)).astype(np.float32)
    dec.weights["mtp_layers.0.router_biases"] = mx.array(bias_np)
    mk_rec = _make_mxfp4_expert_record if rate == "mxfp4" else _make_rtr2_expert_record
    slab_np = np.stack([mk_rec(rng) for _ in range(16)], axis=0)
    slab_mx = mx.array(slab_np)
    mx.eval(slab_mx)

    dec.bank = SimpleNamespace(
        cache=None,
        mixed=False,
        rates={0: rate},
        slabs={0: slab_mx},
        sizes={0: metal.expert_bytes(768, 4096, rate)},
        layer_base=-1,
        prefetch=lambda i, ids, offsets=False: (slab_mx, []),
    )
    dec.pairs = {} if rate == "mxfp4" else {"rtr2": metal.paired_table("rtr2", dec.tables["rtr2"])}
    dec.mixed_pairs = None
    dec.mixed_fiber128 = None
    dec.fiber128_rtr2 = None if rate == "mxfp4" else metal.build_fiber128_table(dec.tables["rtr2"])
    if dec.fiber128_rtr2 is not None:
        mx.eval(dec.weights, dec.fiber128_rtr2, dec.pairs["rtr2"])
    else:
        mx.eval(dec.weights)

    repack_decoder_linears(dec, is_draft=True)

    # Build Cert5p1LM6 DraftHead + HotEmbedCache
    out_p = _make_lm6_packed(rng, vocab_size, 3072, 999)
    from runtime_mlx.common.weight_codecs import encode_cert5p1_lm6

    c5 = encode_cert5p1_lm6(
        out_p["codes"], out_p["scales"], vocab_size, 3072, book=dec.tables["lm6"], seed=999, block=0
    )
    assert c5 is not None
    dh = DraftHead(
        None, dec.tables["lm6"], output_cert5p1=c5, shortlist_size=shortlist_size, repack_shortlist=False
    )

    tmp = tempfile.TemporaryDirectory()
    emb_path = Path(tmp.name) / "embed.bin"
    emb_u16 = np.asarray(_rand_bf16(rng, (64, 3072), 0.1).view(mx.uint16))
    emb_path.write_bytes(emb_u16.tobytes())
    fd = os.open(emb_path, os.O_RDONLY)
    try:
        hot = HotEmbedCache(fd, 64, 3072, 64)
    finally:
        os.close(fd)
    return dec, dh, hot, tmp


def _build_synthetic_target(
    rng: np.random.Generator,
    *,
    index_topk: int = 32,
    use_arena: bool = False,
    stack: ExitStack | None = None,
    tmp_dir: Path | None = None,
) -> tuple[_Decoder, DraftHead]:
    # 4 blocks covering ALL 4 Mistral 5 Nano block patterns: M-, M*, *E, ME!
    blocks = [(0, "M", "-"), (2, "M", "*"), (3, "*", "E"), (5, "M", "E")]
    c = SimpleNamespace(
        dim=3072,
        vocab_size=2048,
        blocks=blocks,
        heads=16,
        head_dim=256,
        norm_eps=1e-5,
        sharing=["off", "off", "off", "full", "off", "off"],
        index_heads=4,
        index_dim=128,
        index_topk=index_topk,
        index_eps=1e-6,
        fp8_index=True,
        fp8_kv=True,
        linear_heads=24,
        key_dim=128,
        value_dim=64,
        kernel=4,
        decay_floor=None,
        experts=512,
        top_k=10,
        latent=768,
        expert_hidden=4096,
        routed_scale=3.16,
        streams=3,
        max_forget=0.1,
        max_position_embeddings=8192,
        mtp_layers=1,
        mtp_depth=3,
        mtp_fp8_kv=True,
    )
    dec = object.__new__(_Decoder)
    dec.c = c
    dec.draft = False
    dec.tables = _make_books(rng)
    dec.books = mx.stack([dec.tables[r] for r in MIXED_RATES])
    dec.mixed_pairs = metal.mixed_pair_tables(dec.books)
    dec.mixed_fiber128 = metal.mixed_fiber128_tables(dec.books)
    dec.pairs = {}
    dec.fiber128_rtr2 = None
    dec.weights = {
        "wide_residual_readout.read_logit": _rand_bf16(rng, (3,), 0.2),
        "norm.weight": _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16),
    }
    dec.packed = {"output.weight": _make_lm6_packed(rng, 2048, 3072, 7777)}
    dec.repacked = {}
    dec.fused = {}
    dec.bf12 = {}
    dec.zp16 = {}
    dec.sparse_w2 = {}
    dec.cert5p1 = {}
    dec.lm6_native = {}
    dec.readers = {}
    dec.writers = {}
    dec.conv = {}
    dec.graphs = {}
    dec._la_predictor = None
    dec._la_predictor_built = False
    dec._native_mtp = None
    dec._native_mtp_checked = True
    dec._native_target = None
    dec._native_target_checked = True
    dec._native_draft_head = None
    dec._native_hot_embed = None

    seed_cur = 1000
    for i, kind, ffn in blocks:
        p = f"layers.{i}."
        pa = p + "attention"
        dec.weights[pa + "_connection.reader.read_logit"] = _rand_bf16(rng, (3,), 0.2)
        dec.weights[pa + "_connection.writer.write_logit"] = _rand_bf16(rng, (3,), 0.2)
        dec.weights[pa + "_connection.writer.discount.retention_logit"] = _rand_bf16(rng, (3,), 0.2)
        dec.weights[pa + "_norm.weight"] = _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16)

        if kind == "M":
            pap = pa + "."
            dec.packed[pap + "wq.weight"] = _make_lm6_packed(rng, 3072, 3072, seed_cur); seed_cur += 1
            dec.packed[pap + "wk.weight"] = _make_lm6_packed(rng, 9216, 3072, seed_cur); seed_cur += 1
            dec.packed[pap + "wv.weight"] = _make_lm6_packed(rng, 4608, 3072, seed_cur); seed_cur += 1
            dec.packed[pap + "wo_gate.weight"] = _make_lm6_packed(rng, 1536, 3072, seed_cur); seed_cur += 1
            dec.packed[pap + "wo.weight"] = _make_lm6_packed(rng, 3072, 1536, seed_cur); seed_cur += 1
            dec.weights[pap + "w_decay.weight"] = _rand_bf16(rng, (24, 3072), 0.04)
            dec.weights[pap + "w_beta.weight"] = _rand_bf16(rng, (72, 3072), 0.04)
            dec.weights[pap + "decay.A_log"] = _rand_bf16(rng, (24,), 0.2)
            dec.weights[pap + "decay.dt_bias"] = _rand_bf16(rng, (24,), 0.2)
            dec.weights[pap + "o_norm.weight"] = _rand_bf16(rng, (1536,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.weights[pap + "q_conv1d.weight"] = _rand_bf16(rng, (3072, 4), 0.1)
            dec.weights[pap + "k_conv1d.weight"] = _rand_bf16(rng, (9216, 4), 0.1)
            dec.weights[pap + "v_conv1d.weight"] = _rand_bf16(rng, (4608, 4), 0.1)
        else:
            pap = pa + "."
            pip = pap + "indexer."
            dec.packed[pap + "wq.weight"] = _make_lm6_packed(rng, 4096, 3072, seed_cur); seed_cur += 1
            dec.packed[pap + "wo.weight"] = _make_lm6_packed(rng, 3072, 4096, seed_cur); seed_cur += 1
            dec.weights[pap + "wk.weight"] = _rand_bf16(rng, (256, 3072), 0.04)
            dec.weights[pap + "wv.weight"] = _rand_bf16(rng, (256, 3072), 0.04)
            dec.weights[pip + "k_norm.weight"] = _rand_bf16(rng, (128,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.weights[pip + "k_norm.bias"] = _rand_bf16(rng, (128,), 0.05)
            dec.weights[pip + "q_input_norm.weight"] = _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.weights[pip + "q_input_norm.bias"] = _rand_bf16(rng, (3072,), 0.05)
            dec.weights[pip + "wk.weight"] = _rand_bf16(rng, (128, 3072), 0.04)
            dec.weights[pip + "wq_b.weight"] = _rand_bf16(rng, (512, 3072), 0.04)
            dec.weights[pip + "weights_proj.weight"] = _rand_bf16(rng, (4, 3072), 0.04)

        if ffn == "-":
            fp = f"layers.{i + 1}.ffn"
            dec.weights[fp + "_connection.reader.read_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[fp + "_connection.writer.write_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[fp + "_connection.writer.discount.retention_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[fp + "_norm.weight"] = _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.packed[fp + ".ffn.w1.weight"] = _make_q4_packed(rng, 4096, 3072)
            dec.packed[fp + ".ffn.w2.weight"] = _make_q4_packed(rng, 3072, 4096)
        elif ffn == "E":
            dec.weights[p + "shortcut_moe_reader.read_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[p + "shortcut_moe_pre_norm.weight"] = _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.weights[p + "gate.weight"] = _rand_bf16(rng, (512, 3072), 0.04)
            # Restrict active routes to experts 0..23 so compact synthetic slab/file stays tiny (<40 MB)!
            bias_np = np.full((512,), -20.0, dtype=np.float32)
            bias_np[:24] = rng.uniform(0.0, 0.5, size=(24,)).astype(np.float32)
            dec.weights[p + "router_biases"] = mx.array(bias_np)
            dec.weights[p + "routed_expert_down_proj.weight"] = _rand_bf16(rng, (768, 3072), 0.04)
            dec.weights[p + "routed_expert_norm.weight"] = _rand_bf16(rng, (768,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.weights[p + "routed_expert_up_proj.weight"] = _rand_bf16(rng, (3072, 768), 0.04)
            dec.weights[p + "ffn_connection.reader.read_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[p + "ffn_connection.writer.write_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[p + "ffn_connection.writer.discount.retention_logit"] = _rand_bf16(rng, (3,), 0.2)
            dec.weights[p + "ffn_norm.weight"] = _rand_bf16(rng, (3072,), 0.3) + mx.array(1.0, mx.bfloat16)
            dec.packed[p + "shared_experts.w1.weight"] = _make_q4_packed(rng, 4096, 3072)
            dec.packed[p + "shared_experts.w2.weight"] = _make_q4_packed(rng, 3072, 4096)

    # Precompute readers, writers, convs identically to _Decoder.__init__
    for name, w in list(dec.weights.items()):
        if name.endswith(".read_logit"):
            dec.readers[name.removesuffix(".read_logit")] = mx.sigmoid(w.astype(mx.float32)).astype(mx.bfloat16)
        if name.endswith(".write_logit"):
            p = name.removesuffix("write_logit")
            dec.writers[p] = (
                2 * mx.sigmoid(w.astype(mx.float32)),
                1 - c.max_forget * mx.sigmoid(-dec.weights[p + "discount.retention_logit"].astype(mx.float32)),
            )
        if name.endswith(".q_conv1d.weight"):
            p = name.removesuffix("q_conv1d.weight")
            dec.conv[p] = mx.concatenate([dec.weights.pop(p + a + "_conv1d.weight") for a in "qkv"])

    # Mix rates across experts 0..23: majority r=3 (rtr1p75) + r=1, r=4, r=5, r=6 to test ALL Fiber128 & generic paths!
    rate_pattern = [3, 3, 6, 4, 3, 1, 3, 5, 3, 4, 3, 6, 3, 4, 3, 3, 5, 3, 1, 3, 4, 6, 3, 3]
    moe_layers = [3, 5]

    if not use_arena:
        slabs = {}
        rates_map = {}
        sizes_map = {}
        for lyr in moe_layers:
            recs = []
            blks = np.zeros((512,), dtype=np.uint32)
            rts = np.full((512,), 3, dtype=np.uint8)
            word_off = 0
            for e in range(24):
                ri = rate_pattern[e]
                rec = _make_mixed_expert_record(rng, ri)
                blks[e] = word_off >> 2
                rts[e] = ri
                recs.append(rec)
                word_off += rec.size
            # Unused experts 24..511 alias expert 0
            slab_mx = mx.array(np.concatenate(recs, axis=0))
            blks_mx = mx.array(blks)
            rts_mx = mx.array(rts)
            mx.eval(slab_mx, blks_mx, rts_mx)
            slabs[lyr] = (slab_mx, blks_mx, rts_mx)
            rates_map[lyr] = rts.tolist()
            sizes_map[lyr] = [metal.expert_bytes(768, 4096, MIXED_RATES[int(r)]) for r in rts]
        dec.bank = SimpleNamespace(
            cache=None,
            mixed=True,
            slabs=slabs,
            rates=rates_map,
            sizes=sizes_map,
            layer_base=0,
            prefetch=lambda i, ids, offsets=False: (slabs[i], []),
        )
    else:
        assert stack is not None and tmp_dir is not None
        # Real on-disk expert files + real _Arena + C11 FastArenaRing!
        fds = {}
        ubc_fds = {}
        rates_map = {}
        rate_np_map = {}
        sizes_map = {}
        offs_map = {}
        # Capacity >= 128 * max_rec (after eff_cap multi-rate page rounding) activates C11 FastArenaRing.
        max_rec = metal.expert_bytes(768, 4096, "rtr2p5")
        arena = _Arena(stack, capacity=180 * max_rec, slots=None)
        for lyr in moe_layers:
            fpath = tmp_dir / f"experts_layer_{lyr:02d}.bin"
            recs = []
            rts = np.full((512,), 3, dtype=np.uint8)
            szs = [metal.expert_bytes(768, 4096, "rtr1p75")] * 512
            foffs = [0] * 512
            pos_b = 0
            for e in range(24):
                ri = rate_pattern[e]
                rec = _make_mixed_expert_record(rng, ri)
                rts[e] = ri
                szs[e] = rec.nbytes
                foffs[e] = pos_b
                recs.append(rec.tobytes())
                pos_b += rec.nbytes
            fpath.write_bytes(b"".join(recs))
            fd = os.open(fpath, os.O_RDONLY)
            stack.callback(os.close, fd)
            fds[lyr] = fd
            ubc_fds[lyr] = fd
            rates_map[lyr] = rts.tolist()
            rate_np_map[lyr] = rts
            sizes_map[lyr] = szs
            offs_map[lyr] = foffs
            arena.register_layer(lyr, 512)
        unique_sizes = sorted({sz for szs in sizes_map.values() for sz in szs})
        arena.reserve(unique_sizes, 512, 8 * 10, min_bytes=16 * max_rec)
        # Keep arena hot capacity small enough that layer 3+5 have BOTH resident hits AND cold NVMe misses!
        dec.bank = SimpleNamespace(
            cache=arena,
            mixed=True,
            slabs={},
            fds=fds,
            ubc_fds=ubc_fds,
            dsa_layers=(3,),
            rates=rates_map,
            _rate_np=rate_np_map,
            sizes=sizes_map,
            file_offsets=offs_map,
            layer_base=0,
        )

    mx.eval(dec.weights, dec.books, dec.mixed_pairs, *dec.mixed_fiber128, dec.readers, dec.writers, dec.conv)
    repack_decoder_linears(dec, is_draft=False)
    dh = DraftHead.from_runtime(SimpleNamespace(target=dec))
    assert dh is not None
    return dec, dh


def test_mistral5_native_mtp_dense_sparse_kv_only_and_draft_head():
    rng = np.random.default_rng(42)
    dec, dh, hot, tmp = _build_synthetic_mtp(rng, index_topk=16, fp8_kv=True)
    try:
        eng = Mistral5NativeMtpEngine(dec, draft_head=dh, hot_embed=hot)
        assert eng.active, "Mistral5NativeMtpEngine failed to initialize"
        assert eng.has_draft_head
        assert eng.hot_embed_rows == 64

        st_mlx = ModelState()
        st_nat = ModelState()

        # 1. kv_only_step (T=4) parity: KV + indexer FP8 caches must match MLX!
        emb4 = _rand_bf16(rng, (1, 4, 3072), 0.2)
        hid4 = _rand_bf16(rng, (1, 4, 3072), 0.2)
        dec._kv_only_draft(emb4, hid4, st_mlx)
        assert eng.kv_only_step(emb4, hid4, st_nat)
        assert st_nat.position == st_mlx.position == 4
        for suf in ("k", "k.scale", "v", "v.scale", "indexer.", "indexer..scale"):
            key = "mtp_layers.0.attention." + suf
            a = np.asarray(st_mlx.cache[key][:, :4])
            b = np.asarray(st_nat.cache[key][:, :4])
            assert np.array_equal(a, b), f"kv_only cache mismatch on {key}"

        # 2. Dense draft_step (T=1, pos=4 < topk=16) + HotEmbedCache + DraftHead top2 + LookupGate!
        tok_id = 7
        emb1 = hot.lookup_gpu(mx.array([[tok_id]], mx.int32))
        hid1 = _rand_bf16(rng, (1, 1, 3072), 0.2)
        h_mlx = dec._draft(emb1, hid1, st_mlx)
        lg_mlx = dh.draft_logits(h_mlx)[0, 0]
        mx.eval(h_mlx, lg_mlx)

        lu_cands = [3, 19, 105]
        h_nat, (ids_np, pr_np, lu_np) = eng.draft_step(
            None, hid1, st_nat, token_id=tok_id, score_mode=1, lookup_cand_ids=lu_cands, lookup_inv_temp=1.0
        )
        assert st_nat.position == st_mlx.position == 5
        assert _cos(h_nat, h_mlx) > 0.9999

        lg_np = np.asarray(lg_mlx, dtype=np.float64)
        order = np.argsort(-lg_np, kind="stable")
        probs = np.exp(lg_np - lg_np.max())
        probs /= probs.sum()
        # Also cross-check fused GPU softmax/rank against exact softmax of native logits (h_nat).
        lg_nat_ref = np.asarray(dh.draft_logits(h_nat)[0, 0], dtype=np.float64)
        probs_nat_ref = np.exp(lg_nat_ref - lg_nat_ref.max())
        probs_nat_ref /= probs_nat_ref.sum()
        assert int(ids_np[0, 0]) == int(order[0])
        assert int(ids_np[0, 1]) == int(order[1])
        assert abs(float(pr_np[0, 0]) - float(probs_nat_ref[int(ids_np[0, 0])])) < 2e-4
        assert abs(float(pr_np[0, 1]) - float(probs_nat_ref[int(ids_np[0, 1])])) < 2e-4
        assert abs(float(pr_np[0, 0]) - float(probs[order[0]])) < 2e-3
        assert abs(float(pr_np[0, 1]) - float(probs[order[1]])) < 2e-3
        for ci, cid in enumerate(lu_cands):
            exp_rank = int(np.sum(lg_nat_ref > lg_nat_ref[cid]))
            assert abs(float(lu_np[ci, 0]) - float(probs_nat_ref[cid])) < 2e-4
            assert abs(float(lu_np[ci, 0]) - float(probs[cid])) < 2e-3
            assert int(round(float(lu_np[ci, 1]))) == exp_rank

        # 3. Full draft logits mode (score_mode=2) + multi-token T=3
        emb3 = _rand_bf16(rng, (1, 3, 3072), 0.2)
        hid3 = _rand_bf16(rng, (1, 3, 3072), 0.2)
        h_mlx3 = dec._draft(emb3, hid3, st_mlx)
        lg_mlx3 = dh.draft_logits(h_mlx3)
        mx.eval(h_mlx3, lg_mlx3)
        h_nat3, (lg_nat3, _) = eng.draft_step(emb3, hid3, st_nat, score_mode=2)
        assert _cos(h_nat3, h_mlx3) > 0.9999
        assert _cos(lg_nat3, lg_mlx3) > 0.9999

        # 4. Sparse mode (grow past index_topk=16, crossing cache capacity growth 64 -> 128!)
        for _ in range(15):
            ek = _rand_bf16(rng, (1, 4, 3072), 0.2)
            hk = _rand_bf16(rng, (1, 4, 3072), 0.2)
            dec._kv_only_draft(ek, hk, st_mlx)
            assert eng.kv_only_step(ek, hk, st_nat)
        assert st_nat.position == st_mlx.position == 68
        # Now run sparse draft_step (pos=68 > topk=16, cache grew from 64 -> 128!)
        emb_s = _rand_bf16(rng, (1, 2, 3072), 0.2)
        hid_s = _rand_bf16(rng, (1, 2, 3072), 0.2)
        h_mlx_s = dec._draft(emb_s, hid_s, st_mlx)
        mx.eval(h_mlx_s)
        h_nat_s, _ = eng.draft_step(emb_s, hid_s, st_nat, score_mode=0)
        assert _cos(h_nat_s, h_mlx_s) > 0.9998

        # 5. Snapshot restore lifecycle test (new ModelState UID invalidates dynamic VA maps!)
        snap_mlx = st_mlx.snapshot()
        snap_nat = st_nat.snapshot()
        e_a = _rand_bf16(rng, (1, 1, 3072), 0.2)
        h_a = _rand_bf16(rng, (1, 1, 3072), 0.2)
        out_m1 = dec._draft(e_a, h_a, st_mlx)
        out_n1, _ = eng.draft_step(e_a, h_a, st_nat, score_mode=0)
        assert _cos(out_n1, out_m1) > 0.9998
        # Now switch to snap_nat (different cache UID!)
        out_m2 = dec._draft(e_a, h_a, snap_mlx)
        out_n2, _ = eng.draft_step(e_a, h_a, snap_nat, score_mode=0)
        assert _cos(out_n2, out_m2) > 0.9998

        eng.close()
    finally:
        tmp.cleanup()


def test_mistral5_native_target_resident_sparse_delta_rollback_and_snapshot_cow():
    rng = np.random.default_rng(123)
    dec, dh = _build_synthetic_target(rng, index_topk=12, use_arena=False)
    eng = Mistral5NativeTargetEngine(dec, draft_head=dh)
    assert eng.active, "Mistral5NativeTargetEngine failed to initialize"
    assert eng.has_lm_head

    st_mlx = ModelState()
    st_nat = ModelState()

    # 1. Plain T=1 parity + fused Cert5p1LM6 argmax
    x1 = _rand_bf16(rng, (1, 1, 3072), 0.2)
    h_mlx1 = dec._layers(x1, st_mlx)
    lg_mlx1 = dh.full_logits(h_mlx1)[0, 0]
    mx.eval(h_mlx1, lg_mlx1, st_mlx.cache)

    h_nat1, am_nat1 = eng.step(x1, st_nat, save_delta=False, score_mode=1)
    assert st_nat.position == st_mlx.position == 1
    assert _cos(h_nat1, h_mlx1) > 0.9999
    assert am_nat1[0] == int(mx.argmax(lg_mlx1).item())

    # 2. Snapshot copy-on-write safety (mutating st_nat must NOT mutate snap_nat!)
    snap_mlx = st_mlx.snapshot()
    snap_nat = st_nat.snapshot()
    snap_gdp_before = np.asarray(snap_nat.cache["layers.0.attention."]).copy()

    # 3. Grow past index_topk=12 -> test sparse DSA + mixed-rate MoE (T=4) + O(1) GDP delta rollback!
    for _ in range(3):
        xk = _rand_bf16(rng, (1, 4, 3072), 0.2)
        hm = dec._layers(xk, st_mlx)
        mx.eval(hm, st_mlx.cache)
        hn, _ = eng.step(xk, st_nat, save_delta=False, score_mode=0)
        assert _cos(hn, hm) > 0.9998
    assert st_nat.position == st_mlx.position == 13
    # Verify snapshot GDP state is 100% untouched!
    assert np.array_equal(np.asarray(snap_nat.cache["layers.0.attention."]), snap_gdp_before)

    # Now at pos=13 (> index_topk=12, SPARSE mode!): verify T=4 with save_delta=True, then rollback to count=2!
    x4 = _rand_bf16(rng, (1, 4, 3072), 0.2)
    start_pos = st_nat.position
    # Ground-truth MLX sequential 2-token reference from pos=13
    st_ref = st_mlx.snapshot()
    h_ref_4 = dec._layers(x4, st_mlx)
    lg_ref_4 = dh.full_logits(h_ref_4)
    mx.eval(h_ref_4, lg_ref_4)

    h_nat4, lg_nat4 = eng.step(x4, st_nat, save_delta=True, score_mode=2)
    assert _cos(h_nat4[:, :3], h_ref_4[:, :3]) > 0.9998
    assert _cos(h_nat4, h_ref_4) > 0.9985
    assert _cos(lg_nat4, lg_ref_4) > 0.9985

    # Rollback st_nat to count=2 via 1-CB commit_deltas!
    eng.commit_deltas(st_nat, start_pos, 2)
    assert st_nat.position == start_pos + 2
    # Advance st_ref by ONLY x4[:, :2]
    h_ref_2 = dec._layers(x4[:, :2], st_ref)
    mx.eval(h_ref_2, st_ref.cache)

    # Next token after rollback MUST match st_ref bit-closely!
    x_next = _rand_bf16(rng, (1, 1, 3072), 0.2)
    h_next_ref = dec._layers(x_next, st_ref)
    mx.eval(h_next_ref)
    h_next_nat, _ = eng.step(x_next, st_nat, save_delta=False, score_mode=0)
    assert _cos(h_next_nat, h_next_ref) > 0.9998

    # Verify restored snap_nat produces identical output to snap_mlx!
    h_snap_m = dec._layers(x_next, snap_mlx)
    mx.eval(h_snap_m)
    h_snap_n, _ = eng.step(x_next, snap_nat, save_delta=False, score_mode=0)
    assert _cos(h_snap_n, h_snap_m) > 0.9998

    eng.close()


def test_mistral5_native_target_streaming_fast_arena_ring_split_moe():
    rng = np.random.default_rng(321)
    with ExitStack() as stack, tempfile.TemporaryDirectory() as td:
        dec, dh = _build_synthetic_target(rng, index_topk=12, use_arena=True, stack=stack, tmp_dir=Path(td))
        eng = Mistral5NativeTargetEngine(dec, draft_head=dh)
        assert eng.active, "Mistral5NativeTargetEngine (streaming) failed to initialize"

        # Seed 1-token prefix (populating state.cache just like real prefill before decode!)
        x0 = _rand_bf16(rng, (1, 1, 3072), 0.2)
        st_pre = ModelState()
        eng.step(x0, st_pre, save_delta=False, score_mode=0)
        assert eng.last_io_waits > 0, "Expected cold Pass B NVMe pread on initial step"
        st_mlx = st_pre.snapshot()
        st_nat = st_pre.snapshot()

        # Run 3 decode steps (T=1 cold P0 NVMe, T=4 mixed Pass A + Pass B, T=2 warm Pass A)
        # through Native C++ FastArenaRing FIRST (so Native hits real cold NVMe misses!) and MLX _stream_layers!
        saw_io_wait = False
        for t_len in (1, 4, 2):
            xt = _rand_bf16(rng, (1, t_len, 3072), 0.2)
            hn, am = eng.step(xt, st_nat, save_delta=(t_len > 1), score_mode=1)
            if eng.last_io_waits > 0:
                saw_io_wait = True
            hm = dec._stream_layers(xt, st_mlx)
            mx.eval(hm, st_mlx.cache)
            assert _cos(hn, hm) > 0.9998
            lg_m = dh.full_logits(hm)[0]
            mx.eval(lg_m)
            assert am == mx.argmax(lg_m, axis=-1).tolist()
        assert saw_io_wait, "Expected at least one cold Pass B I/O wait in FastArenaRing"

        # Verify FastArenaRing internal invariants after native C++ calls!
        ring = dec.bank.cache._lookahead_ring
        assert ring is not None
        assert ring.verify_invariants() == 0
        dec.bank.cache.release_lookahead()
        eng.close()


def test_mistral5_native_temp_sampling_mtp_and_target():
    """Verify Mistral 5 Nano Metal 4 MTP draft_step_sample + Target step_sample / step_verify_sampled."""
    from runtime_mlx.mistral5.speculative import nano_probabilities

    rng = np.random.default_rng(1337)
    dec_t, dh_t = _build_synthetic_target(rng, index_topk=16, use_arena=False)
    eng_t = Mistral5NativeTargetEngine(dec_t, draft_head=dh_t)
    assert eng_t.active and eng_t.has_lm_head

    st_mlx = ModelState()
    st_nat = ModelState()
    x1 = _rand_bf16(rng, (1, 1, 3072), 0.25)
    h_m = dec_t._layers(x1, st_mlx)
    lg_m = dh_t.full_logits(h_m)[0, 0]
    mx.eval(h_m, lg_m)
    p_ref = np.asarray(nano_probabilities(lg_m, temp=1.0, min_p=0.005, top_p=1.0, top_k=0), dtype=np.float64)

    # 1. Plain T=1 sampled target with Cert5p1 min_p pruning!
    h_n, tok_s = eng_t.step_sample(
        x1, st_nat,
        temp=1.0, min_p=0.005, top_p=1.0, top_k=0, u_val=0.23,
        cert_allow_prune=True, cert_log_margin=float(np.log(0.005)),
    )
    assert _cos(h_n, h_m) > 0.9998
    assert p_ref[tok_s] > 0.0, f"Sampled token {tok_s} has zero reference prob!"

    # 2. Target T=4 sampled verification with Cert5p1 extra_seeds + min_p pruning!
    x4 = _rand_bf16(rng, (1, 4, 3072), 0.25)
    h_m4 = dec_t._layers(x4, st_mlx)
    lg_m4 = dh_t.full_logits(h_m4)[0]
    mx.eval(h_m4, lg_m4)
    p4_ref = np.asarray(nano_probabilities(lg_m4, temp=1.0, min_p=0.005, top_p=1.0, top_k=0), dtype=np.float64)
    props = [int(np.argmax(p4_ref[j])) for j in range(3)]

    h_n4, prod, acc = eng_t.step_verify_sampled(
        x4, st_nat,
        temp=1.0, min_p=0.005, top_p=1.0, top_k=0,
        proposals=props,
        draft_q_sel=None,
        draft_mode=0,
        draft_q_cnt=None,
        draft_q_stride=0,
        draft_q_ids_np=None,
        draft_q_probs_np=None,
        u_accept=np.array([0.001, 0.001, 0.001], dtype=np.float32),
        u_final=0.37,
        save_delta=True,
        cert_allow_prune=True,
        cert_log_margin=float(np.log(0.005)),
    )
    assert _cos(h_n4, h_m4) > 0.9998
    assert len(prod) == acc + 1
    assert prod[:acc] == props[:acc]
    assert p4_ref[acc, prod[-1]] > 0.0
    eng_t.close()

    # 3. MTP draft_step_sample (ZERO 65K logits copy!)
    dec_d, dh_d, hot_d, tmp_d = _build_synthetic_mtp(rng, index_topk=16, fp8_kv=True)
    try:
        eng_d = Mistral5NativeMtpEngine(dec_d, draft_head=dh_d, hot_embed=hot_d)
        assert eng_d.active and eng_d.has_draft_head
        sd_m = ModelState()
        sd_n = ModelState()
        hid1 = _rand_bf16(rng, (1, 1, 3072), 0.25)
        emb1 = hot_d.lookup_gpu(mx.array([[5]], mx.int32))
        hm_d = dec_d._draft(emb1, hid1, sd_m)
        lg_d = dh_d.draft_logits(hm_d)[0, 0]
        mx.eval(hm_d, lg_d)
        pd_ref = np.asarray(nano_probabilities(lg_d, temp=0.9, min_p=0.05, top_p=1.0, top_k=0), dtype=np.float64)

        hn_d, tok_d, p_d, qc_d, qids_d, qprs_d, lu_d = eng_d.draft_step_sample(
            None, hid1, sd_n, token_id=5,
            temp=0.9, min_p=0.05, top_p=1.0, top_k=0, u_val=0.41,
            lookup_cand_ids=[1, 2, 3], lookup_inv_temp=1.0 / 0.9,
        )
        assert _cos(hn_d, hm_d) > 0.9998
        pd_nat_ref = np.asarray(
            nano_probabilities(dh_d.draft_logits(hn_d)[0, 0], temp=0.9, min_p=0.05, top_p=1.0, top_k=0),
            dtype=np.float64,
        )
        assert pd_nat_ref[tok_d] > 0.0
        assert abs(p_d - float(pd_nat_ref[tok_d])) < 2e-4
        assert pd_ref[tok_d] > 0.0
        assert abs(p_d - float(pd_ref[tok_d])) < 1e-2
        assert 1 <= qc_d <= 1024
        assert lu_d is not None and lu_d.shape == (3, 2)
        eng_d.close()
    finally:
        tmp_d.cleanup()


def test_mistral5_nax_lm6_and_gdp_post_prefill_parity(monkeypatch):
    """Verify direct Metal 4 NAX FusedLM6 prefill (single & multi-seed) and fused GDP post-norm parity."""
    from runtime_mlx.mistral5 import metal_kernels as metal
    from runtime_mlx.mistral5.mpp_kernels import mpp_enabled

    if not mpp_enabled() or mx.default_device() != mx.gpu:
        pytest.skip("Requires Apple M5/M6 Metal 4 NAX GPU")

    rng = np.random.default_rng(9191)
    book = mx.array(np.linspace(-2.0, 2.0, 64, dtype=np.float16))
    cols = 3072
    parts = []
    for m, seed in ((128, 11), (192, 22), (64, 33), (128, 44)):
        parts.append(
            {
                "rate": "lm6",
                "block": 0,
                "seed": seed,
                "shape": [m, cols],
                "codes": mx.array(rng.integers(0, 256, size=(m, (cols * 6) // 8), dtype=np.uint8)),
                "scales": mx.array(rng.uniform(0.02, 0.08, size=(m,)).astype(np.float16)),
            }
        )
    flm6_multi = metal.build_fused_lm6(parts, book)
    flm6_single = metal.build_fused_lm6([parts[0]], book)
    assert flm6_multi is not None and flm6_single is not None

    for flm6 in (flm6_multi, flm6_single):
        for T in (13, 32, 77):
            x = mx.array((rng.standard_normal((1, T, cols)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(x)
            monkeypatch.setenv("LAMQ_M5_NAX_LM6", "0")
            ref = metal.fused_lm6_call(x, flm6)
            mx.eval(ref)
            monkeypatch.setenv("LAMQ_M5_NAX_LM6", "1")
            got = metal.fused_lm6_call(x, flm6)
            mx.eval(got)
            assert len(ref) == len(got)
            for a, b in zip(ref, got):
                assert _cos(a, b) > 0.9999

    # Fused GDP post-norm-gate parity
    y_t = mx.array((rng.standard_normal((1, 77, 24, 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    g_t = mx.array((rng.standard_normal((1, 77, 24 * 64)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    w_t = mx.array((rng.standard_normal((24 * 64,)) * 0.5 + 1.0).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(y_t, g_t, w_t)
    got_p = metal.gdp_post_gate_norm(y_t, g_t, w_t)
    gate_r = (g_t.astype(mx.float32) * mx.sigmoid(g_t.astype(mx.float32))).reshape(y_t.shape)
    ref_p = (
        mx.fast.rms_norm(y_t.astype(mx.float32) * gate_r, None, 1e-5).reshape(1, 77, 24 * 64)
        * w_t.astype(mx.float32)
    ).astype(mx.bfloat16)
    mx.eval(got_p, ref_p)
    assert _cos(got_p, ref_p) > 0.99999


def test_mistral5_native_target_t5_t6_stage2_kernels():
    """Verify T=5..6 native target paths: indirect Cert5p1 greedy, single-pass Cert5p1 sampled, NAX8, r3 cnt>=3."""
    from runtime_mlx.mistral5.speculative import nano_probabilities

    rng = np.random.default_rng(2026)
    dec, dh = _build_synthetic_target(rng, index_topk=16, use_arena=False)
    eng = Mistral5NativeTargetEngine(dec, draft_head=dh)
    assert eng.active and eng.has_lm_head

    st_mlx = ModelState()
    st_nat = ModelState()

    # 1. T=5 greedy (exercises indirect Cert5p1 filter/refine/argmax, NAX8 T>=5, and r3_w1/w2 with cnt>=3!)
    x5 = _rand_bf16(rng, (1, 5, 3072), 0.2)
    h_m5 = dec._layers(x5, st_mlx)
    lg_m5 = dh.full_logits(h_m5)[0]
    mx.eval(h_m5, lg_m5, st_mlx.cache)
    h_n5, am_n5 = eng.step(x5, st_nat, save_delta=True, score_mode=1)
    assert st_nat.position == st_mlx.position == 5
    assert _cos(h_n5, h_m5) > 0.9998
    lg_n5 = dh.full_logits(h_n5)[0]
    mx.eval(lg_n5)
    exp_am5 = [int(mx.argmax(lg_n5[t]).item()) for t in range(5)]
    assert [int(v) for v in am_n5] == exp_am5

    # 2. T=6 sampled verification (exercises single-pass Cert5p1 T=6 score_mode=3 + raw pointer verify!)
    x6 = _rand_bf16(rng, (1, 6, 3072), 0.2)
    h_m6 = dec._layers(x6, st_mlx)
    lg_m6 = dh.full_logits(h_m6)[0]
    mx.eval(h_m6, lg_m6)
    p6_ref = np.asarray(nano_probabilities(lg_m6, temp=0.8, min_p=0.01, top_p=1.0, top_k=0), dtype=np.float64)
    props = [int(np.argmax(p6_ref[j])) for j in range(5)]
    h_n6, prod, acc = eng.step_verify_sampled(
        x6, st_nat,
        temp=0.8, min_p=0.01, top_p=1.0, top_k=0,
        proposals=props,
        draft_q_sel=None,
        draft_mode=0,
        draft_q_cnt=None,
        draft_q_stride=0,
        draft_q_ids_np=None,
        draft_q_probs_np=None,
        u_accept=np.full((5,), 0.001, dtype=np.float32),
        u_final=0.31,
        save_delta=True,
        cert_allow_prune=True,
        cert_log_margin=float(0.8 * np.log(0.01)),
    )
    assert _cos(h_n6, h_m6) > 0.9998
    assert len(prod) == acc + 1
    assert prod[:acc] == props[:acc]
    assert p6_ref[acc, prod[-1]] > 0.0
    eng.close()


def test_mistral5_native_mtp_mxfp4_stock_parity():
    """Verify native Metal 4 M5MtpEngine with pinned MXFP4 (`mtp_stock`) experts in dense & sparse regimes."""
    rng = np.random.default_rng(4242)
    dec, dh, hot, tmp_d = _build_synthetic_mtp(rng, index_topk=12, fp8_kv=True, rate="mxfp4")
    try:
        eng = Mistral5NativeMtpEngine(dec, draft_head=dh, hot_embed=hot)
        assert eng.active and eng.has_draft_head
        st_mlx = ModelState()
        st_nat = ModelState()

        # Dense T=1 (hot embed), dense T=4, and sparse T=1 / T=3 after crossing index_topk=12!
        for step_idx, t_len in enumerate((1, 4, 8, 1, 3)):
            hid = _rand_bf16(rng, (1, t_len, 3072), 0.25)
            if t_len == 1 and step_idx in (0, 3):
                tok_id = 7 if step_idx == 0 else 19
                emb = hot.lookup_gpu(mx.array([[tok_id]], mx.int32))
                mx.eval(emb, hid)
                h_m = dec._draft(emb, hid, st_mlx)
                mx.eval(h_m, st_mlx.cache)
                h_n, s_n = eng.draft_step(None, hid, st_nat, token_id=tok_id, score_mode=1)
                assert _cos(h_n, h_m) > 0.9999, f"MXFP4 step {step_idx} cos={_cos(h_n, h_m)}"
                lg_m = dh.draft_logits(h_m)[0, 0]
                mx.eval(lg_m)
                top2_ids, _, _ = s_n
                assert int(top2_ids[0, 0]) == int(mx.argmax(lg_m).item())
            else:
                emb = _rand_bf16(rng, (1, t_len, 3072), 0.25)
                mx.eval(emb, hid)
                h_m = dec._draft(emb, hid, st_mlx)
                mx.eval(h_m, st_mlx.cache)
                h_n, _ = eng.draft_step(emb, hid, st_nat, score_mode=0)
                assert _cos(h_n, h_m) > 0.9999, f"MXFP4 step {step_idx} T={t_len} cos={_cos(h_n, h_m)}"
            assert st_nat.position == st_mlx.position
        eng.close()
    finally:
        tmp_d.cleanup()


def test_mistral5_native_target_tree_verify_and_commit():
    """Verify pure Metal 4 DFS tree verification (GDP stack + DSA tree_mask + 1-CB commit_tree_path)."""
    from types import SimpleNamespace
    from runtime_mlx.mistral5.speculative import (
        _commit_verified_tree_state,
        _verify_tree,
        build_dfs_tree,
    )

    rng = np.random.default_rng(31415)
    dec, dh = _build_synthetic_target(rng, index_topk=12, use_arena=False)
    eng = Mistral5NativeTargetEngine(dec, draft_head=dh)
    assert eng.active and eng.has_lm_head

    rt_stub = SimpleNamespace(config=dec.c, target=dec)
    st_mlx = ModelState()
    st_nat = ModelState()

    # Prefill 16 tokens so DSA crosses index_topk=12 (tests sparse indexer + MQA tree_mask!).
    # Also run a dense tree first at pos=4 (< index_topk=12) to test dense MQA tree_mask!
    x_pre1 = _rand_bf16(rng, (1, 4, 3072), 0.2)
    h_m0 = dec._layers(x_pre1, st_mlx)
    mx.eval(h_m0, st_mlx.cache)
    eng.step(x_pre1, st_nat, save_delta=False, score_mode=0)
    assert st_nat.position == st_mlx.position == 4

    # 1. Dense tree (T=6: root 0 -> branch A [1,2,3] and branch B [4,5], max_stack=1)
    # Commit NON-PRIMARY alt branch [0, 4, 5] to exercise GDP delta path replay + DSA tail compaction!
    tree1 = build_dfs_tree(10, [[11, 12, 13], [21, 22]])
    assert tree1.size == 6 and tree1.max_stack == 1
    x_t1 = _rand_bf16(rng, (1, tree1.size, 3072), 0.2)

    check_m1, work_m1, has_gdp1, bak1 = _verify_tree(rt_stub, st_mlx, tree1, x_t1)
    lg_m1 = dh.full_logits(check_m1)[0]
    mx.eval(check_m1, lg_m1, work_m1.cache)
    exp_am1 = [int(mx.argmax(lg_m1[t]).item()) for t in range(tree1.size)]

    start1 = int(st_nat.position)
    check_n1, am_n1 = eng.step_tree_greedy(x_t1, st_nat, tree1)
    assert _cos(check_n1, check_m1) > 0.9998
    assert am_n1 == exp_am1

    alt_path1 = [0, 4, 5]
    cp_m1, st_mlx = _commit_verified_tree_state(
        rt_stub, st_mlx, work_m1, x_t1, alt_path1, check_m1, has_gdp=has_gdp1, gdp_backup=bak1
    )
    mx.eval(cp_m1, st_mlx.cache)
    eng.commit_tree_path(st_nat, start1, alt_path1)
    assert st_nat.position == st_mlx.position == 7

    # Advance past index_topk=12 (add 8 tokens -> pos=15) and verify follow-up linear decode matches!
    for _ in range(2):
        xf = _rand_bf16(rng, (1, 4, 3072), 0.2)
        hm = dec._layers(xf, st_mlx)
        mx.eval(hm, st_mlx.cache)
        hn, _ = eng.step(xf, st_nat, save_delta=False, score_mode=0)
        assert _cos(hn, hm) > 0.998
    assert st_nat.position == st_mlx.position == 15

    # 2. Sparse tree (pos=15 > index_topk=12, T=6: nested fork on first branch -> true max_stack=2!)
    # Commit alt branch [0, 1, 3] (exercises max_stack=2 GDP DFS + sparse indexer/MQA tree_mask + DSA compaction!)
    tree2 = build_dfs_tree(30, [[31, 32], [31, 33], [41, 42]])
    assert tree2.size == 6 and tree2.max_stack == 2
    x_t2 = _rand_bf16(rng, (1, tree2.size, 3072), 0.2)

    check_m2, work_m2, has_gdp2, bak2 = _verify_tree(rt_stub, st_mlx, tree2, x_t2)
    lg_m2 = dh.full_logits(check_m2)[0]
    mx.eval(check_m2, lg_m2, work_m2.cache)
    exp_am2 = [int(mx.argmax(lg_m2[t]).item()) for t in range(tree2.size)]

    start2 = int(st_nat.position)
    check_n2, am_n2 = eng.step_tree_greedy(x_t2, st_nat, tree2)
    assert _cos(check_n2, check_m2) > 0.998
    assert am_n2 == exp_am2

    alt_path2 = [0, 1, 3]
    cp_m2, st_mlx = _commit_verified_tree_state(
        rt_stub, st_mlx, work_m2, x_t2, alt_path2, check_m2, has_gdp=has_gdp2, gdp_backup=bak2
    )
    mx.eval(cp_m2, st_mlx.cache)
    eng.commit_tree_path(st_nat, start2, alt_path2)
    assert st_nat.position == st_mlx.position == 18

    # Final linear step after sparse alt-branch commit must still match MLX!
    x_fin = _rand_bf16(rng, (1, 1, 3072), 0.2)
    h_mf = dec._layers(x_fin, st_mlx)
    mx.eval(h_mf, st_mlx.cache)
    h_nf, _ = eng.step(x_fin, st_nat, save_delta=False, score_mode=0)
    assert _cos(h_nf, h_mf) > 0.998
    eng.close()


def test_mistral5_native_mtp_fused_kv_and_adaptive_active_rows():
    """Verify 1-CB draft_step_fused_kv (dense & sparse) and 1-pass hi5 set_active_rows + lookup_cand_ids."""
    rng = np.random.default_rng(7711)
    dec, dh, hot, tmp = _build_synthetic_mtp(rng, index_topk=12, fp8_kv=True, rate="rtr2")
    try:
        eng = Mistral5NativeMtpEngine(dec, draft_head=dh, hot_embed=hot)
        assert eng.active and eng.has_draft_head

        st_ref = ModelState()
        st_fus = ModelState()

        # 1. Dense fused KV prefix (3 tokens) + draft step (token 3) vs separate kv_only_step + draft_step!
        toks = [2, 5, 9, 14]
        hids = _rand_bf16(rng, (1, 4, 3072), 0.2)
        mx.eval(hids)

        assert eng.kv_only_step(None, hids[:, :3], st_ref, token_ids=toks[:3])
        h_ref, (ids_ref, pr_ref, lu_ref) = eng.draft_step(
            None, hids[:, 3:4], st_ref, token_id=toks[3], score_mode=1, lookup_cand_ids=[3, 19]
        )
        h_fus_ref, (ids_fus, pr_fus, lu_fus) = eng.draft_step_fused_kv(
            None, hids, st_fus, token_ids=toks, score_mode=1, lookup_cand_ids=[3, 19], return_hidden_ref=True
        )
        assert st_fus.position == st_ref.position == 4
        assert _cos(h_fus_ref.to_mx(), h_ref) > 0.9999
        assert np.array_equal(ids_fus, ids_ref)
        assert np.allclose(pr_fus, pr_ref, atol=1e-4)
        assert np.allclose(lu_fus, lu_ref, atol=1e-4)

        # 2. Advance past index_topk=12 and verify sparse fused KV+draft parity!
        for _ in range(3):
            ek = _rand_bf16(rng, (1, 4, 3072), 0.2)
            hk = _rand_bf16(rng, (1, 4, 3072), 0.2)
            assert eng.kv_only_step(ek, hk, st_ref)
            assert eng.kv_only_step(ek, hk, st_fus)
        assert st_ref.position == st_fus.position == 16

        toks_s = [1, 7, 11]
        hids_s = _rand_bf16(rng, (1, 3, 3072), 0.2)
        mx.eval(hids_s)
        assert eng.kv_only_step(None, hids_s[:, :2], st_ref, token_ids=toks_s[:2])
        h_ref_s, (ids_ref_s, pr_ref_s, _) = eng.draft_step(
            None, hids_s[:, 2:3], st_ref, token_id=toks_s[2], score_mode=1
        )
        h_fus_s, (ids_fus_s, pr_fus_s, _) = eng.draft_step_fused_kv(
            None, hids_s, st_fus, token_ids=toks_s, score_mode=1
        )
        assert st_fus.position == st_ref.position == 19
        assert _cos(h_fus_s, h_ref_s) > 0.9999
        assert np.array_equal(ids_fus_s, ids_ref_s)
        assert np.allclose(pr_fus_s, pr_ref_s, atol=1e-4)

        # 3. Adaptive 1-pass hi5 active rows over full_lm_head (set_active_rows + clear)
        if eng.has_full_hi5:
            active_rows = np.array(sorted(set(range(0, min(256, eng.full_vocab_size), 2))), dtype=np.uint32)
            assert eng.set_active_rows(active_rows) == active_rows.size
            st_ar = st_ref.snapshot()
            h_ar, (ids_ar, pr_ar, lu_ar) = eng.draft_step(
                None, hids_s[:, 2:3], st_ar, token_id=toks_s[2], score_mode=1,
                lookup_cand_ids=[int(active_rows[1]), int(active_rows[5])],
            )
            assert int(ids_ar[0, 0]) in set(active_rows.tolist())
            assert int(ids_ar[0, 1]) in set(active_rows.tolist())
            assert 0.0 < float(pr_ar[0, 0]) <= 1.0
            assert lu_ar.shape == (2, 2)
            assert eng.set_active_rows(None) == 0

        eng.close()
    finally:
        tmp.cleanup()


def test_mistral5_native_target_async_commit_and_deep_tree():
    """Verify async commit_deltas/commit_tree_path + sync() and max_stack=3 SpecTree + M5NativeHiddenRef."""
    from types import SimpleNamespace
    from runtime_mlx.mistral5.speculative import _verify_tree, build_dfs_tree

    rng = np.random.default_rng(9919)
    dec, dh = _build_synthetic_target(rng, index_topk=12, use_arena=False)
    eng = Mistral5NativeTargetEngine(dec, draft_head=dh)
    assert eng.active and eng.has_lm_head

    # 1. Async commit_deltas(wait=False) + sync() matches synchronous commit_deltas(wait=True) bit-for-bit!
    st_sync = ModelState()
    st_async = ModelState()
    x_pre = _rand_bf16(rng, (1, 4, 3072), 0.2)
    eng.step(x_pre, st_sync, save_delta=False, score_mode=0)
    eng.step(x_pre, st_async, save_delta=False, score_mode=0)

    x4 = _rand_bf16(rng, (1, 4, 3072), 0.2)
    pos0 = int(st_sync.position)
    h_s, am_s = eng.step(x4, st_sync, save_delta=True, score_mode=1, return_hidden_ref=True)
    eng.commit_deltas(st_sync, pos0, 2, wait=True)
    h_a, am_a = eng.step(x4, st_async, save_delta=True, score_mode=1, return_hidden_ref=True)
    eng.commit_deltas(st_async, pos0, 2, wait=False)
    eng.sync()
    assert am_s == am_a
    # Exercise M5NativeHiddenRef concat and gather_rows
    h_cat = h_s[:, :1].concat(h_s[:, 1:2])
    h_gath = h_s.gather_rows([0, 2])
    assert h_cat.to_mx().shape == (1, 2, 3072)
    assert h_gath.to_mx().shape == (1, 2, 3072)

    x_next = _rand_bf16(rng, (1, 1, 3072), 0.2)
    hn_s, amn_s = eng.step(x_next, st_sync, save_delta=False, score_mode=1)
    hn_a, amn_a = eng.step(x_next, st_async, save_delta=False, score_mode=1)
    assert amn_s == amn_a
    assert _cos(hn_s, hn_a) > 0.99999

    # 2. Multi-depth max_stack=3 (T=8) tree verify + async commit_tree_path(wait=False) vs MLX reference!
    rt_stub = SimpleNamespace(config=dec.c, target=dec)
    tree = build_dfs_tree(10, [[11, 12, 13], [11, 12, 14], [11, 15], [21, 22]])
    assert tree.size == 8 and tree.max_stack == 3
    x_t = _rand_bf16(rng, (1, tree.size, 3072), 0.2)
    check_m, _, _, _ = _verify_tree(rt_stub, st_sync.snapshot(), tree, x_t)
    lg_m = dh.full_logits(check_m)[0]
    mx.eval(check_m, lg_m)
    exp_am = [int(mx.argmax(lg_m[t]).item()) for t in range(tree.size)]

    pos_t = int(st_sync.position)
    check_ns, am_ns = eng.step_tree_greedy(x_t, st_sync, tree)
    eng.commit_tree_path(st_sync, pos_t, [0, 1, 2, 4], wait=True)
    check_na, am_na = eng.step_tree_greedy(x_t, st_async, tree)
    eng.commit_tree_path(st_async, pos_t, [0, 1, 2, 4], wait=False)
    eng.sync()
    lg_ns = dh.full_logits(check_ns)[0]
    mx.eval(lg_ns)
    exp_am_ns = [int(mx.argmax(lg_ns[t]).item()) for t in range(tree.size)]
    assert _cos(check_ns, check_m) > 0.9998
    assert _cos(lg_ns, lg_m) > 0.9998
    assert am_ns == exp_am_ns and am_na == am_ns

    hn2_s, amn2_s = eng.step(x_next, st_sync, save_delta=False, score_mode=1)
    hn2_a, amn2_a = eng.step(x_next, st_async, save_delta=False, score_mode=1)
    assert amn2_s == amn2_a
    assert _cos(hn2_s, hn2_a) > 0.99999
    eng.close()


def test_mistral5_native_shared_metal4_context_with_async_commit():
    """Verify M5MtpEngine sharing M5TargetEngine's Metal 4 context & residency set with async commit overlap."""
    rng = np.random.default_rng(6060)
    t_dec, dh = _build_synthetic_target(rng, index_topk=12, use_arena=False)
    m_dec, m_dh, hot, tmp = _build_synthetic_mtp(rng, index_topk=12, fp8_kv=True, rate="rtr2")
    t_eng = Mistral5NativeTargetEngine(t_dec, draft_head=dh)
    m_eng_shared = Mistral5NativeMtpEngine(m_dec, draft_head=m_dh, hot_embed=hot, shared_target=t_eng)
    m_eng_solo = Mistral5NativeMtpEngine(m_dec, draft_head=m_dh, hot_embed=hot)
    try:
        assert t_eng.active and m_eng_shared.active and m_eng_solo.active
        assert m_eng_shared._shared_target is t_eng

        st_t = ModelState()
        st_m_sh = ModelState()
        st_m_so = ModelState()

        # Run Target T=4, submit async commit_deltas(wait=False) on aux CB, and immediately run shared MTL4 MTP!
        x4 = _rand_bf16(rng, (1, 4, 3072), 0.2)
        h_t, _ = t_eng.step(x4, st_t, save_delta=True, score_mode=1, return_hidden_ref=True)
        t_eng.commit_deltas(st_t, 0, 2, wait=False)

        toks = [3, 7, 11]
        hids = _rand_bf16(rng, (1, 3, 3072), 0.2)
        mx.eval(hids)
        h_sh, (id_sh, pr_sh, _) = m_eng_shared.draft_step_fused_kv(
            None, hids, st_m_sh, token_ids=toks, score_mode=1
        )
        h_so, (id_so, pr_so, _) = m_eng_solo.draft_step_fused_kv(
            None, hids, st_m_so, token_ids=toks, score_mode=1
        )
        assert _cos(h_sh, h_so) > 0.99999
        assert np.array_equal(id_sh, id_so)
        assert np.allclose(pr_sh, pr_so, atol=1e-4)

        # Follow-up target step must wait cleanly on the async commit and succeed.
        x1 = _rand_bf16(rng, (1, 1, 3072), 0.2)
        h_next, _ = t_eng.step(x1, st_t, save_delta=False, score_mode=1)
        assert h_next.shape == (1, 1, 3072)
        m_eng_shared.suspend_residency()
        m_eng_shared.close()
        if hot.is_mmap:
            assert any(view is hot._mm_u16 for view in t_eng._owned)
        h_after, _ = t_eng.step(x1, st_t, save_delta=False, score_mode=1)
        assert h_after.shape == h_next.shape
    finally:
        m_eng_shared.close()
        m_eng_solo.close()
        t_eng.close()
        tmp.cleanup()


def test_mistral5_native_mtp_coarse_hi5_draft_head():
    """Verify 2-stage Hybrid K=1024->K=3072 MTP hi5 DraftHead matches 1-pass hi5 top-1/top-2/probs."""
    script = r"""
import os, sys
import mlx.core as mx
import numpy as np
from tests.mistral5.test_mistral5_native_metal import _build_synthetic_mtp, _rand_bf16
from runtime_mlx.mistral5.model import ModelState
from runtime_mlx.mistral5.native import Mistral5NativeMtpEngine

rng = np.random.default_rng(7711)
dec, dh, hot, tmp = _build_synthetic_mtp(rng, index_topk=12, fp8_kv=True, rate="rtr2")
try:
    eng = Mistral5NativeMtpEngine(dec, draft_head=dh, hot_embed=hot)
    assert eng.active and eng.has_full_hi5
    arows = np.arange(0, eng.full_vocab_size, dtype=np.uint32)
    assert eng.set_active_rows(arows) == arows.size
    st = ModelState()
    hid = _rand_bf16(rng, (1, 1, 3072), 0.25)
    mx.eval(hid)
    _, (ids, prs, lu) = eng.draft_step(
        None, hid, st, token_id=3, score_mode=1, lookup_cand_ids=[1, 7, 130], return_hidden=False
    )
    print(f"{int(ids[0,0])} {int(ids[0,1])} {float(prs[0,0]):.6f} {float(prs[0,1]):.6f} {float(lu[0,0]):.6f} {int(lu[0,1])}")
    eng.close()
finally:
    tmp.cleanup()
"""
    env_ref = {**os.environ, "LAMQ_M5_MTP_HI5_COARSE": "0"}
    env_crs = {**os.environ, "LAMQ_M5_MTP_HI5_COARSE": "1", "LAMQ_M5_MTP_HI5_FULL_ROWS": "64"}
    r_ref = subprocess.run([sys.executable, "-c", script], env=env_ref, capture_output=True, text=True, check=True)
    r_crs = subprocess.run([sys.executable, "-c", script], env=env_crs, capture_output=True, text=True, check=True)
    toks_ref = r_ref.stdout.strip().splitlines()[-1].split()
    toks_crs = r_crs.stdout.strip().splitlines()[-1].split()
    assert int(toks_crs[0]) == int(toks_ref[0]), f"top1 mismatch: {toks_crs} vs {toks_ref}"
    assert int(toks_crs[1]) == int(toks_ref[1]), f"top2 mismatch: {toks_crs} vs {toks_ref}"
    assert abs(float(toks_crs[2]) - float(toks_ref[2])) < 0.10
    assert 0.0 < float(toks_crs[2]) <= 1.0
    assert int(toks_crs[5]) == int(toks_ref[5])


def test_mmap_recovery_reads_only_cold_experts_and_hot_embedding_rows(tmp_path, monkeypatch):
    from runtime_mlx.mistral5 import model

    page = mmap.PAGESIZE
    expert_bytes = 260 * page
    hot_bytes = 20 * page
    bank_path = tmp_path / "experts.bin"
    embed_path = tmp_path / "embed.bin"
    bank_path.write_bytes(bytes(expert_bytes))
    embed_path.write_bytes(bytes(2 * hot_bytes))
    monkeypatch.setenv("LAMQ_M5_MMAP_EMBED", "1")
    with embed_path.open("rb") as stream:
        hot = HotEmbedCache(stream, 2 * hot_bytes // 256, 128, hot_bytes // 256)
    # Recovery must still work after the caller closes the original file descriptor.
    assert hot.is_mmap
    hot_fd = hot._mm_fd
    with ExitStack() as stack:
        stack.callback(hot.close)
        fd = stack.enter_context(bank_path.open("rb")).fileno()
        mm = stack.enter_context(mmap.mmap(fd, expert_bytes, access=mmap.ACCESS_READ))
        bank = object.__new__(model._Bank)
        bank.mmap_slabs = {0: (mm, None)}
        bank.ubc_fds = {0: fd}
        mtp = SimpleNamespace(bank=bank)
        reads, promotions = [], []
        pread = os.pread

        def mincore(addr, length, vec):
            pages = length.value // page
            ctypes.memset(vec, 1, pages * 95 // 100 - missing)
            return 0

        def read(fd, count, offset):
            reads.append((fd, count, offset))
            return pread(fd, count, offset)

        def promote(mapping, limit_bytes):
            promotions.append((mapping, limit_bytes))

        monkeypatch.setattr(model, "_mincore", mincore)
        monkeypatch.setattr(model, "_promote_mmap_active", promote)
        monkeypatch.setattr(os, "pread", read)
        missing = 1
        model._advise_mmap_warm(mtp, hot)
        assert reads == [(fd, 4 << 20, 0), (fd, expert_bytes - (4 << 20), 4 << 20), (hot_fd, hot_bytes, 0)]
        assert promotions == [(mm, expert_bytes), (hot._mm, hot_bytes)]
        missing = 0
        reads.clear()
        promotions.clear()
        model._advise_mmap_warm(mtp, hot)
        assert not reads
        assert promotions == [(mm, expert_bytes), (hot._mm, hot_bytes)]
    with pytest.raises(OSError):
        os.fstat(hot_fd)
    hot.close()


def test_mistral5_clean_mmap_mtp_bank_and_native_binding(tmp_path, monkeypatch):
    """Verify clean-mmap MTP _Bank (0 MB MLX) + lazy fallback + Mistral5NativeMtpEngine binding."""
    from runtime_mlx.mistral5.model import _Bank

    # 1. Real _Bank(draft=True, cache=None) clean-mmaps experts.bin with 0 MLX slab allocation.
    monkeypatch.delenv("LAMQ_M5_MMAP_MTP", raising=False)
    rec_bytes = metal.expert_bytes(256, 512, "rtr2")
    n_exp = 4
    total_bytes = n_exp * rec_bytes
    assert total_bytes >= 16384
    rng = np.random.default_rng(9101)
    raw_u32 = rng.integers(0, 1 << 32, size=(total_bytes // 4,), dtype=np.uint32)
    exp_path = tmp_path / "experts.bin"
    exp_path.write_bytes(raw_u32.tobytes())
    c_small = SimpleNamespace(experts=n_exp, top_k=2, latent=256, expert_hidden=512)
    info = {"0": {"rate": "rtr2", "record_bytes": rec_bytes}}

    with ExitStack() as stack:
        bank = _Bank(stack, tmp_path, info, c_small, cache=None, nocache=True, draft=True)
        assert 0 in bank.mmap_slabs
        assert 0 not in bank.slabs  # 0 bytes MLX allocated!
        mm_obj, arr_u32 = bank.mmap_slabs[0]
        assert arr_u32.dtype == np.uint32
        assert np.array_equal(arr_u32, raw_u32)

        # Lazy MLX fallback materialises slabs[0] only when requested.
        slab_mx = bank.get_mlx_slab(0)
        assert 0 in bank.slabs
        assert slab_mx.shape == (n_exp, rec_bytes // 4)
        assert np.array_equal(np.asarray(slab_mx).reshape(-1), raw_u32)
        pref, jobs = bank.prefetch(0, np.array([[0, 1]], dtype=np.uint32))
        assert pref is slab_mx and jobs == []
        del mm_obj, arr_u32

    # Tiny synthetic file (< 16384 bytes) falls back cleanly to bank.slabs[0].
    tiny_dir = tmp_path / "tiny_mtp"
    tiny_dir.mkdir()
    tiny_rec = metal.expert_bytes(64, 64, "rtr2")
    assert tiny_rec < 16384
    tiny_u32 = rng.integers(0, 1 << 32, size=(tiny_rec // 4,), dtype=np.uint32)
    (tiny_dir / "experts.bin").write_bytes(tiny_u32.tobytes())
    c_tiny = SimpleNamespace(experts=1, top_k=1, latent=64, expert_hidden=64)
    with ExitStack() as stack:
        bank_tiny = _Bank(
            stack, tiny_dir, {"0": {"rate": "rtr2", "record_bytes": tiny_rec}}, c_tiny, cache=None, nocache=True, draft=True
        )
        assert 0 not in bank_tiny.mmap_slabs
        assert 0 in bank_tiny.slabs
        assert np.array_equal(np.asarray(bank_tiny.slabs[0]).reshape(-1), tiny_u32)

    # LAMQ_M5_MMAP_MTP=0 disables clean-mmap and loads into bank.slabs[0].
    monkeypatch.setenv("LAMQ_M5_MMAP_MTP", "0")
    with ExitStack() as stack:
        bank_off = _Bank(stack, tmp_path, info, c_small, cache=None, nocache=True, draft=True)
        assert 0 not in bank_off.mmap_slabs
        assert 0 in bank_off.slabs
        assert np.array_equal(np.asarray(bank_off.slabs[0]).reshape(-1), raw_u32)
    monkeypatch.delenv("LAMQ_M5_MMAP_MTP", raising=False)

    # 2. Mistral5NativeMtpEngine binds BOTH clean-mmap experts.bin AND clean-mmap HotEmbedCache!
    dec, dh, hot, tmp_dir = _build_synthetic_mtp(rng, index_topk=12, fp8_kv=True, rate="rtr2")
    try:
        assert hot.is_mmap is True
        assert hot.table is None
        assert hot.nbytes == 0

        slab_ref = dec.bank.slabs[0]
        slab_bytes = np.ascontiguousarray(np.asarray(slab_ref, dtype=np.uint32)).tobytes()
        mtp_bin = Path(tmp_dir.name) / "mtp_experts.bin"
        mtp_bin.write_bytes(slab_bytes)
        fd = os.open(mtp_bin, os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, len(slab_bytes), access=mmap.ACCESS_READ)
            arr_mm = np.frombuffer(mm, dtype=np.uint32)
        finally:
            os.close(fd)

        # Remove MLX slab so native engine MUST bind clean-mmap bank.mmap_slabs[0].
        dec.bank.slabs = {}
        dec.bank.mmap_slabs = {0: (mm, arr_mm)}

        eng = Mistral5NativeMtpEngine(dec, draft_head=dh, hot_embed=hot)
        assert eng.active is True
        assert eng.hot_embed_rows == 64
        assert 0 not in dec.bank.slabs  # still 0 bytes MLX allocated!

        hid = _rand_bf16(rng, (1, 1, 3072), 0.25)
        mx.eval(hid)
        st_nat = ModelState()
        h_nat, (ids_nat, prs_nat, _) = eng.draft_step(None, hid, st_nat, token_id=7, score_mode=1)
        eng.suspend_residency()
        eng.release_file_residency()
        st_again = ModelState()
        h_again, (ids_again, prs_again, _) = eng.draft_step(
            None, hid, st_again, token_id=7, score_mode=1
        )
        np.testing.assert_array_equal(np.asarray(h_again.view(mx.uint16)), np.asarray(h_nat.view(mx.uint16)))
        np.testing.assert_array_equal(ids_again, ids_nat)
        np.testing.assert_array_equal(prs_again, prs_nat)

        # Compare against MLX reference with resident slab_ref.
        dec.bank.slabs = {0: slab_ref}
        st_ref = ModelState()
        emb_ref = hot.lookup_gpu(mx.array([[7]], dtype=mx.int32))
        h_ref = dec.draft_step(emb_ref, hid, st_ref)
        mx.eval(h_ref)
        assert _cos(h_nat, h_ref) > 0.99999
        assert ids_nat.shape == (1, 2)
        assert 0.0 < float(prs_nat[0, 0]) <= 1.0

        eng.suspend_residency()
        eng.close()
        assert not eng.active and not eng._owned
        dec.bank.mmap_slabs.clear()
        del arr_mm
        mm.close()
        hot.close()
        assert mm.closed and not hot.is_active
    finally:
        tmp_dir.cleanup()


def test_mistral5_native_target_mixed_clean_mmap_and_arena(tmp_path, monkeypatch):
    """Verify mixed target layers: clean-mmap (`arena_layer_idx=-1`, `res_slab!=0`) + arena (`>=0`)."""
    from runtime_mlx.mistral5.model import _Bank

    # 1. Verify _Bank top-K clean-mmap selection by utility/byte + zero arena admission during prefill.
    monkeypatch.setenv("LAMQ_M5_MMAP_TARGET_LAYERS", "1")
    mixed_sizes = [metal.expert_bytes(256, 512, r) for r in MIXED_RATES]
    rng = np.random.default_rng(6611)
    n_exp = 4
    c_bank = SimpleNamespace(experts=n_exp, top_k=2, latent=256, expert_hidden=512)
    bank_dir = tmp_path / "bank_sel"
    bank_dir.mkdir()
    info = {}
    for lyr, rate_ids in ((5, [1, 2, 1, 2]), (30, [4, 5, 4, 5])):
        offs = []
        pos = 0
        chunks = []
        for r in rate_ids:
            sz = mixed_sizes[r]
            offs.append(pos)
            pos += sz
            chunks.append(rng.integers(0, 1 << 32, size=(sz // 4,), dtype=np.uint32).tobytes())
        (bank_dir / f"experts_layer_{lyr:02d}.bin").write_bytes(b"".join(chunks))
        info[str(lyr)] = {"expert_rate_ids": rate_ids, "expert_offsets": offs}

    with ExitStack() as stack:
        arena_sel = _Arena(stack, capacity=2 * 1024 * 1024, slots=None)
        bank_sel = _Bank(
            stack,
            bank_dir,
            info,
            c_bank,
            cache=arena_sel,
            nocache=True,
            draft=False,
            sizes=mixed_sizes,
        )
        # Layer 5 (highest knapsack utility per byte) is clean-mmap'd; Layer 30 stays in arena.
        assert 5 in bank_sel.mmap_slabs and 5 not in bank_sel.fds and 5 not in bank_sel.slabs
        assert 30 in bank_sel.fds and 30 not in bank_sel.mmap_slabs
        assert arena_sel._target_layers == [30]
        assert arena_sel._mmap_target_bytes > 0

        # Prefill / start_prefill / start_prefill_eager on clean-mmap layer 5 use zero-syscall
        # mmap copy when forced or UBC-warm (ZERO pread on ubc_fds[5]!), 0 arena admission, 0 MLX slab!
        import runtime_mlx.mistral5.model as m5_model

        orig_read_into = m5_model._read_into
        mmap_fd5 = bank_sel.ubc_fds[5]
        raw_lyr5_u32 = np.frombuffer((bank_dir / "experts_layer_05.bin").read_bytes(), dtype=np.uint32)

        def _forbid_pread_on_mmap(fd, offset, buf):
            assert fd != mmap_fd5, "Expected zero-syscall mmap copy instead of pread on warm clean-mmap layer"
            return orig_read_into(fd, offset, buf)

        monkeypatch.setenv("LAMQ_M5_MMAP_PREFILL_COPY", "force")
        monkeypatch.setattr(m5_model, "_read_into", _forbid_pread_on_mmap)
        promoted = []
        monkeypatch.setattr(m5_model, "_promote_mmap_active", promoted.append)
        # Force multi-worker chunk fan-out inside _submit_mmap_run to test parallel copy!
        monkeypatch.setattr(m5_model, "_MMAP_COPY_CHUNK_WORDS", 4096)

        exp_ids = np.array([0, 1, 2, 3], dtype=np.int32)
        exp_cnt = np.array([4, 3, 2, 1], dtype=np.int64)
        yielded = list(bank_sel.prefill(5, exp_ids, exp_cnt))
        assert yielded and arena_sel.used == 0 and 5 not in bank_sel.slabs
        _, (slab_p, _, _), _ = yielded[0]
        assert np.array_equal(np.asarray(slab_p)[: raw_lyr5_u32.size], raw_lyr5_u32)

        bufs = [mx.empty(256 * 1024, mx.uint32), mx.empty(256 * 1024, mx.uint32)]
        mx.eval(bufs)
        sp_gen, sp_clean = bank_sel.start_prefill(5, np.array([[0, 1], [2, 3]], dtype=np.int32), bufs, 1024 * 1024)
        try:
            sp_out = list(sp_gen(exp_ids, exp_cnt))
            assert sp_out
            assert np.array_equal(np.asarray(sp_out[0][1][0])[: raw_lyr5_u32.size], raw_lyr5_u32)
        finally:
            sp_clean()

        ebind, eclean = bank_sel.start_prefill_eager(5, bufs, 1024 * 1024)
        try:
            gen = ebind(np.array([[0, 1], [2, 3]], dtype=np.int32))
            eg_out = list(gen(exp_ids, exp_cnt))
            assert eg_out
            assert np.array_equal(np.asarray(eg_out[0][1][0])[: raw_lyr5_u32.size], raw_lyr5_u32)
        finally:
            eclean()
        assert arena_sel.used == 0 and 5 not in bank_sel.slabs
        mm = bank_sel.mmap_slabs[5][0]
        assert promoted == [mm] * 3

        # The final window promotes each layer once, including the cross-layer ring path.
        route = np.array([[0, 1], [2, 3]], dtype=np.int32)
        for mode in ("force", "0"):
            monkeypatch.setenv("LAMQ_M5_MMAP_PREFILL_COPY", mode)
            if mode == "0":
                monkeypatch.setattr(m5_model, "_read_into", orig_read_into)
            for final in (False, True):
                promoted.clear()
                ring = m5_model._PrefillRing(bufs)
                bind, cleanup = bank_sel.start_prefill_eager(
                    5, bufs, max(mixed_sizes), is_final_window=final, ring=ring
                )
                try:
                    assert list(bind(route)(exp_ids, exp_cnt))
                finally:
                    cleanup()
                assert promoted == ([mm] if final else [])
                assert len(ring.free) == len(bufs)
        monkeypatch.undo()

    assert arena_sel._mmap_target_bytes == 0
    monkeypatch.delenv("LAMQ_M5_MMAP_TARGET_LAYERS", raising=False)

    # 2. Full Mistral5NativeTargetEngine with Layer 3 in FastArenaRing (arena_layer_idx=0)
    #    and Layer 5 clean-mmap'd (arena_layer_idx=-1, res_slab!=0) + C11 OCO predictor subset!
    ar_dir = tmp_path / "all_arena"
    mix_dir = tmp_path / "mix_order"
    ar_dir.mkdir()
    mix_dir.mkdir()
    with ExitStack() as stack:
        dec_ar, dh_ar = _build_synthetic_target(
            np.random.default_rng(7722), index_topk=16, use_arena=True, stack=stack, tmp_dir=ar_dir
        )
        eng_all_arena = Mistral5NativeTargetEngine(dec_ar, draft_head=dh_ar)
        assert eng_all_arena.active is True
        x_rng = np.random.default_rng(8833)
        x1 = _rand_bf16(x_rng, (1, 1, 3072), 0.2)
        x4 = _rand_bf16(x_rng, (1, 4, 3072), 0.2)
        mx.eval(x1, x4)
        st_arena = ModelState()
        h_ar1, lg_ar1 = eng_all_arena.step(x1, st_arena, save_delta=False, score_mode=2)
        h_ar4, lg_ar4 = eng_all_arena.step(x4, st_arena, save_delta=True, score_mode=2)
        eng_all_arena.close()
        dec_ar.bank.cache.release_lookahead()

    with ExitStack() as stack:
        dec, dh = _build_synthetic_target(
            np.random.default_rng(7722), index_topk=16, use_arena=True, stack=stack, tmp_dir=mix_dir
        )
        # Clean-mmap Layer 5 (0 MB MLX) before any decode/ring init while Layer 3 stays in FastArenaRing.
        lyr5_path = mix_dir / "experts_layer_05.bin"
        lyr5_size = lyr5_path.stat().st_size
        fd5 = os.open(lyr5_path, os.O_RDONLY)
        stack.callback(os.close, fd5)
        mm5 = mmap.mmap(fd5, lyr5_size, access=mmap.ACCESS_READ)
        arr5 = np.frombuffer(mm5, dtype=np.uint32)
        blks5 = mx.array([off // 16 for off in dec.bank.file_offsets[5]], mx.uint32)
        rts5 = mx.array(dec.bank.rates[5], mx.uint8)
        mx.eval(blks5, rts5)

        dec.bank.fds.pop(5)
        dec.bank.mmap_slabs = {5: (mm5, arr5)}
        dec.bank.mmap_meta = {5: (blks5, rts5)}
        dec.bank.gather_mmap_mixed = _Bank.gather_mmap_mixed.__get__(dec.bank, type(dec.bank))
        dec.bank.prefetch = _Bank.prefetch.__get__(dec.bank, type(dec.bank))
        dec.bank.cache._target_layers = [3]
        dec.bank.cache.num_layers = 1

        # Gather the four reference rows from a clean mapping after suspension.
        monkeypatch.setenv("LAMQ_M5_MMAP_EMBED", "1")
        embed_path = mix_dir / "embed.bin"
        embed_path.write_bytes(bytes(x4.nbytes) + np.asarray(x4.view(mx.uint16)).tobytes())
        with embed_path.open("rb") as stream:
            hot = HotEmbedCache(stream, 8, 3072, 8)
        stack.callback(hot.close)
        assert hot.is_mmap
        eng = Mistral5NativeTargetEngine(dec, draft_head=dh, hot_embed=hot)
        stack.callback(eng.close)
        assert eng.active is True
        assert 5 not in dec.bank.slabs  # 0 MB MLX for clean-mmap target layer!

        # Run T=1 and T=4 steps with save_delta=True + full logits (score_mode=2) + lookahead!
        # Step 1 populates caches via dec.run (_layers); Step 2 dispatches into dec._stream_layers!
        st_nat = ModelState()
        st_ref = ModelState()
        h_nat1, lg_nat1 = eng.step(x1, st_nat, save_delta=False, score_mode=2)
        h_ref1 = dec.run(x1, st_ref)
        lg_ref1 = dh.full_logits(h_ref1)
        mx.eval(h_ref1, lg_ref1, st_ref.cache)
        assert _cos(h_nat1, h_ar1) > 0.999999
        assert _cos(lg_nat1, lg_ar1) > 0.999999
        assert _cos(h_nat1, h_ref1) > 0.9998

        # A long prefill releases both the arena wrapper and the file residency request.
        eng.suspend_residency()
        eng.release_file_residency()
        h_nat4, lg_nat4 = eng.step(None, st_nat, token_ids=[4, 5, 6, 7], save_delta=True, score_mode=2)
        h_ref4 = dec._stream_layers(x4, st_ref)
        lg_ref4 = dh.full_logits(h_ref4)
        mx.eval(h_ref4, lg_ref4, st_ref.cache)
        assert _cos(h_nat4, h_ar4) > 0.999999
        assert _cos(lg_nat4, lg_ar4) > 0.999999
        assert _cos(h_nat4, h_ref4) > 0.9998
        assert 5 not in dec.bank.slabs

        # Verify FastArenaRing only registered Layer 3, C11 predictor activated, and invariants hold!
        ring = dec.bank.cache._lookahead_ring
        assert ring is not None
        assert ring._layer_ids == [3]
        assert ring._c_pred_active is True
        assert ring.verify_invariants() == 0

        eng.suspend_residency()
        eng.close()
        assert not eng.active and not eng._owned
        dec.bank.cache.release_lookahead()
        dec.bank.mmap_slabs.clear()
        del arr5
        mm5.close()
        assert mm5.closed

    # 3. Reverse order: Layer 3 (*E) clean-mmap'd (arena_layer_idx=-1) and Layer 5 (ME) in FastArenaRing
    #    (arena_layer_idx=0) — exercises lookahead launching across a clean-mmap block into an arena block!
    rev_ar_dir = tmp_path / "rev_ar"
    rev_dir = tmp_path / "rev_order"
    rev_ar_dir.mkdir()
    rev_dir.mkdir()
    with ExitStack() as stack:
        dec2_ar, dh2_ar = _build_synthetic_target(
            np.random.default_rng(9944), index_topk=16, use_arena=True, stack=stack, tmp_dir=rev_ar_dir
        )
        x_rng2 = np.random.default_rng(5566)
        x2_0 = _rand_bf16(x_rng2, (1, 1, 3072), 0.2)
        x2 = _rand_bf16(x_rng2, (1, 4, 3072), 0.2)
        mx.eval(x2_0, x2)
        eng_ar2 = Mistral5NativeTargetEngine(dec2_ar, draft_head=dh2_ar)
        st_ar2 = ModelState()
        eng_ar2.step(x2_0, st_ar2, save_delta=False, score_mode=0)
        st_seed2 = st_ar2.snapshot()
        h_ar2, lg_ar2 = eng_ar2.step(x2, st_ar2, save_delta=True, score_mode=2)
        eng_ar2.close()
        dec2_ar.bank.cache.release_lookahead()

    with ExitStack() as stack:
        dec2, dh2 = _build_synthetic_target(
            np.random.default_rng(9944), index_topk=16, use_arena=True, stack=stack, tmp_dir=rev_dir
        )
        lyr3_path = rev_dir / "experts_layer_03.bin"
        lyr3_size = lyr3_path.stat().st_size
        fd3 = os.open(lyr3_path, os.O_RDONLY)
        stack.callback(os.close, fd3)
        mm3 = mmap.mmap(fd3, lyr3_size, access=mmap.ACCESS_READ)
        arr3 = np.frombuffer(mm3, dtype=np.uint32)
        blks3 = mx.array([off // 16 for off in dec2.bank.file_offsets[3]], mx.uint32)
        rts3 = mx.array(dec2.bank.rates[3], mx.uint8)
        mx.eval(blks3, rts3)

        dec2.bank.fds.pop(3)
        dec2.bank.mmap_slabs = {3: (mm3, arr3)}
        dec2.bank.mmap_meta = {3: (blks3, rts3)}
        dec2.bank.gather_mmap_mixed = _Bank.gather_mmap_mixed.__get__(dec2.bank, type(dec2.bank))
        dec2.bank.prefetch = _Bank.prefetch.__get__(dec2.bank, type(dec2.bank))
        dec2.bank.cache._target_layers = [5]
        dec2.bank.cache.num_layers = 1

        eng2 = Mistral5NativeTargetEngine(dec2, draft_head=dh2)
        assert eng2.active is True
        assert 3 not in dec2.bank.slabs

        st_n2 = st_seed2.snapshot()
        st_r2 = st_seed2.snapshot()
        eng2.suspend_residency()
        h_n2, lg_n2 = eng2.step(x2, st_n2, save_delta=True, score_mode=2)
        h_r2 = dec2._stream_layers(x2, st_r2)
        lg_r2 = dh2.full_logits(h_r2)
        mx.eval(h_r2, lg_r2, st_r2.cache)
        assert _cos(h_n2, h_ar2) > 0.999999
        assert _cos(lg_n2, lg_ar2) > 0.999999
        assert _cos(h_n2, h_r2) > 0.9998
        assert 3 not in dec2.bank.slabs
        assert dec2.bank.cache._lookahead_ring._layer_ids == [5]
        assert dec2.bank.cache._lookahead_ring._c_pred_active is True
        assert dec2.bank.cache._lookahead_ring.verify_invariants() == 0

        eng2.close()
        dec2.bank.cache.release_lookahead()
        dec2.bank.mmap_slabs.clear()
        del arr3
        mm3.close()


def test_mistral5_native_dag_isolation():
    code = (
        "import sys; import runtime_mlx.mistral5.native; "
        "bad = [m for m in sys.modules if '.qwen4' in m or '.legacy' in m]; "
        "assert not bad, bad; print('OK')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in res.stdout
