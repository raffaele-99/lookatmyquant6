"""Pure-MLX unit tests for Mistral 5 Nano spine repacking, linear fusions, DraftHead, and HotEmbedCache."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5.repack import (
    DraftHead,
    HotEmbedCache,
    call_fused,
    call_repacked,
    default_draft_vocab,
    default_gpu_embed_rows,
    draft_head_repack_enabled,
    repack_bits,
    repack_decoder_linears,
    repack_enabled,
    repack_lm_head_bits,
)


def _pack_lm_matrix(w_bf16: mx.array, rate: str, seed: int) -> tuple[dict, mx.array]:
    """Synthesise an exact `lm6` or `lm8` rotated packed matrix compatible with `metal.dense`."""
    rows, n = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    bits = int(rate[2:])
    n_levels = 1 << bits
    table = mx.array(np.linspace(-3.0, 3.0, n_levels, dtype=np.float16), dtype=mx.float16)
    w_rot = metal.rotate(w_bf16.astype(mx.float32), seed)
    mx.eval(w_rot)
    w_np = np.asarray(w_rot, dtype=np.float32)
    scales_np = np.maximum(np.max(np.abs(w_np), axis=1) / 3.0, 1e-6).astype(np.float16)
    norm = w_np / scales_np.astype(np.float32)[:, None]
    tbl_np = np.asarray(table, dtype=np.float32)
    idx = np.argmin(np.abs(norm[:, :, None] - tbl_np[None, None, :]), axis=-1).astype(np.uint32)
    if bits == 8:
        codes_np = idx.astype(np.uint8)
    elif bits == 6:
        idx4 = idx.reshape(rows, n // 4, 4)
        packed24 = (
            idx4[..., 0]
            | (idx4[..., 1] << 6)
            | (idx4[..., 2] << 12)
            | (idx4[..., 3] << 18)
        )
        b0 = (packed24 & 0xFF).astype(np.uint8)
        b1 = ((packed24 >> 8) & 0xFF).astype(np.uint8)
        b2 = ((packed24 >> 16) & 0xFF).astype(np.uint8)
        codes_np = np.stack([b0, b1, b2], axis=-1).reshape(rows, n * 6 // 8)
    else:
        raise ValueError(rate)
    p = {
        "rate": rate,
        "shape": [rows, n],
        "seed": seed,
        "codes": mx.array(codes_np),
        "scales": mx.array(scales_np),
    }
    mx.eval(p["codes"], p["scales"], table)
    return p, table


def _cosine(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    x = np.asarray(a.astype(mx.float32)).ravel()
    y = np.asarray(b.astype(mx.float32)).ravel()
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def _max_abs(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _make_synthetic_decoder(*, dim: int = 256, rate: str = "lm6", mixed_qkv_bf16: bool = False):
    """Build a synthetic spine decoder with 1 GDP layer (`layers.0`) and 1 DSA layer (`layers.1`)."""
    mx.random.seed(123)
    c = SimpleNamespace(
        dim=dim,
        vocab_size=256,
        blocks=[(0, "M", "E"), (1, "*", "E")],
        mtp_layers=1,
    )
    packed: dict[str, dict] = {}
    weights: dict[str, mx.array] = {}
    tables: dict[str, mx.array] = {}

    def add_packed(key: str, rows: int, cols: int, r: str, seed: int) -> None:
        w = (mx.random.normal((rows, cols)) * 0.05).astype(mx.bfloat16)
        p, tbl = _pack_lm_matrix(w, r, seed)
        packed[key] = p
        tables[r] = tbl

    # Layer 0: GDP
    add_packed("layers.0.attention.wq.weight", 128, dim, rate, 101)
    add_packed("layers.0.attention.wk.weight", 192, dim, rate, 102)
    add_packed("layers.0.attention.wv.weight", 96, dim, rate, 103)
    if mixed_qkv_bf16:
        weights["layers.0.attention.wo_gate.weight"] = (
            mx.random.normal((64, dim)) * 0.05
        ).astype(mx.bfloat16)
    else:
        add_packed("layers.0.attention.wo_gate.weight", 64, dim, rate, 104)
    add_packed("layers.0.attention.wo.weight", dim, 128, "lm8", 105)
    weights["layers.0.attention.w_decay.weight"] = (mx.random.normal((16, dim)) * 0.05).astype(mx.bfloat16)
    weights["layers.0.attention.w_beta.weight"] = (mx.random.normal((48, dim)) * 0.05).astype(mx.bfloat16)

    # Layer 1: DSA + a q4_g64 matrix that must stay untouched
    add_packed("layers.1.attention.wq.weight", 128, dim, rate, 201)
    weights["layers.1.attention.wk.weight"] = (mx.random.normal((64, dim)) * 0.05).astype(mx.bfloat16)
    weights["layers.1.attention.wv.weight"] = (mx.random.normal((64, dim)) * 0.05).astype(mx.bfloat16)
    add_packed("layers.1.attention.wo.weight", dim, 128, rate, 202)

    q4_w = (mx.random.normal((128, dim)) * 0.05).astype(mx.bfloat16)
    q4_c, q4_s, q4_b = mx.quantize(q4_w, group_size=64, bits=4)
    packed["layers.1.shared_experts.w1.weight"] = {
        "rate": "q4_g64",
        "shape": [128, dim],
        "codes": q4_c,
        "scales": q4_s,
        "biases": q4_b,
        "group_size": 64,
        "bits": 4,
    }

    # Output head (lm6)
    add_packed("output.weight", 256, dim, "lm6", 999)
    mx.eval(weights)
    decoder = SimpleNamespace(
        c=c,
        draft=False,
        packed=packed,
        weights=weights,
        tables=tables,
        graphs={"dummy": True},
    )
    return decoder


def test_env_toggles(monkeypatch):
    for var in (
        "LAMQ_M5_REPACK",
        "LAMQ_M5_REPACK_LM_HEAD",
        "LAMQ_M5_DRAFT_VOCAB",
        "LAMQ_M5_DRAFT_HEAD_Q6",
        "LAMQ_M5_GPU_EMBED_ROWS",
        "LAMQ_M5_MMAP_EMBED",
    ):
        monkeypatch.delenv(var, raising=False)

    assert repack_enabled() is True
    assert repack_lm_head_bits("lm6") == 0
    assert default_draft_vocab() == 65536
    assert draft_head_repack_enabled() is False
    expected_low_rows = 32768 if sys.platform == "darwin" else 16384
    assert default_gpu_embed_rows(ram_bytes=24 * 1024**3) == expected_low_rows
    assert default_gpu_embed_rows(ram_bytes=28 * 1024**3) == expected_low_rows
    assert default_gpu_embed_rows(ram_bytes=32 * 1024**3) == 65536
    assert default_gpu_embed_rows(vocab_size=4096, ram_bytes=64 * 1024**3) == 4096

    monkeypatch.setenv("LAMQ_M5_MMAP_EMBED", "0")
    assert default_gpu_embed_rows(ram_bytes=24 * 1024**3) == 16384
    assert default_gpu_embed_rows(ram_bytes=28 * 1024**3) == 16384
    assert default_gpu_embed_rows(ram_bytes=32 * 1024**3) == 65536
    monkeypatch.delenv("LAMQ_M5_MMAP_EMBED", raising=False)

    monkeypatch.setenv("LAMQ_M5_REPACK", "0")
    assert repack_enabled() is False
    assert repack_bits("lm6") == 0
    monkeypatch.setenv("LAMQ_M5_REPACK", "8")
    assert repack_enabled() is True
    assert repack_bits("lm6") == 8
    assert repack_bits("lm8") == 8
    monkeypatch.setenv("LAMQ_M5_REPACK", "6")
    assert repack_bits("lm6") == 6
    assert repack_bits("lm8") == 8
    monkeypatch.setenv("LAMQ_M5_REPACK", "invalid")
    with pytest.raises(ValueError):
        repack_bits("lm6")
    monkeypatch.delenv("LAMQ_M5_REPACK", raising=False)

    monkeypatch.setenv("LAMQ_M5_REPACK_LM_HEAD", "1")
    assert repack_lm_head_bits("lm6") == 6
    assert repack_lm_head_bits("lm8") == 8
    monkeypatch.setenv("LAMQ_M5_REPACK_LM_HEAD", "8")
    assert repack_lm_head_bits("lm6") == 8
    monkeypatch.setenv("LAMQ_M5_REPACK_LM_HEAD", "bad")
    with pytest.raises(ValueError):
        repack_lm_head_bits("lm6")

    monkeypatch.setenv("LAMQ_M5_DRAFT_VOCAB", "0")
    assert default_draft_vocab() == 0
    monkeypatch.setenv("LAMQ_M5_DRAFT_VOCAB", "32768")
    assert default_draft_vocab() == 32768

    monkeypatch.setenv("LAMQ_M5_DRAFT_HEAD_Q6", "1")
    assert draft_head_repack_enabled() is True

    monkeypatch.setenv("LAMQ_M5_GPU_EMBED_ROWS", "0")
    assert default_gpu_embed_rows(ram_bytes=64 * 1024**3) == 0
    monkeypatch.setenv("LAMQ_M5_GPU_EMBED_ROWS", "8192")
    assert default_gpu_embed_rows(ram_bytes=24 * 1024**3) == 8192


@pytest.mark.parametrize("dim", [256, 384])
def test_repack_decoder_linears_accuracy_and_fusions(dim, monkeypatch):
    monkeypatch.setenv("LAMQ_M5_REPACK", "1")
    monkeypatch.setenv("LAMQ_M5_REPACK_LM_HEAD", "0")

    decoder = _make_synthetic_decoder(dim=dim, rate="lm6")
    orig_packed = {k: dict(v) for k, v in decoder.packed.items()}
    orig_weights = dict(decoder.weights)

    stats = repack_decoder_linears(decoder)

    assert stats["repack_enabled"] is True
    assert stats["lm_head_repacked"] is False
    assert stats["qkv_gate_fused"] == 1
    assert stats["decay_beta_fused"] == 1
    assert stats["kv_fused"] == 1
    assert stats["fused"] == 3
    assert decoder.graphs == {}

    # Replaced entries removed from decoder.packed; output.weight preserved and q4_g64 never Q6-repacked
    # (when large enough for ZP16 savings, q4_g64 moves into decoder.zp16 losslessly).
    assert "output.weight" in decoder.packed
    assert "layers.1.shared_experts.w1.weight" not in decoder.repacked
    assert (
        "layers.1.shared_experts.w1.weight" in decoder.packed
        or "layers.1.shared_experts.w1.weight" in decoder.zp16
    )
    assert "output.weight" not in decoder.repacked
    for k in (
        "layers.0.attention.wq.weight",
        "layers.0.attention.wk.weight",
        "layers.0.attention.wv.weight",
        "layers.0.attention.wo_gate.weight",
        "layers.0.attention.wo.weight",
        "layers.1.attention.wq.weight",
        "layers.1.attention.wo.weight",
    ):
        assert k not in decoder.packed
        assert k in decoder.repacked

    # Bit-width selection: lm6 -> 6-bit, lm8 -> 8-bit.
    assert decoder.repacked["layers.0.attention.wq.weight"][3] == 6
    assert decoder.repacked["layers.0.attention.wo.weight"][3] == 8

    # Check numerical parity vs exact metal.dense for single repacked linears.
    mx.random.seed(7)
    x = mx.random.normal((1, 3, dim)).astype(mx.bfloat16)
    x_wo = mx.random.normal((1, 3, 128)).astype(mx.bfloat16)
    for k, inp in (
        ("layers.1.attention.wq.weight", x),
        ("layers.0.attention.wo.weight", x_wo),
    ):
        p = orig_packed[k]
        y_ref = metal.dense(inp, p, decoder.tables[p["rate"]])
        y_rep = call_repacked(inp, decoder.repacked[k])
        assert _cosine(y_ref, y_rep) > 0.999
        assert _max_abs(y_ref, y_rep) < 0.08

    # Check fused GDP qkv_gate matches individual repacked slices exactly and unfused metal.dense closely.
    q, k_p, v_p, gate = call_fused(x, decoder.fused["layers.0.attention.qkv_gate"])
    for out, suf in zip((q, k_p, v_p, gate), ("wq", "wk", "wv", "wo_gate")):
        key = f"layers.0.attention.{suf}.weight"
        y_single = call_repacked(x, decoder.repacked[key])
        assert _max_abs(out, y_single) == 0.0
        p = orig_packed[key]
        y_ref = metal.dense(x, p, decoder.tables[p["rate"]])
        assert _cosine(out, y_ref) > 0.999
        assert _max_abs(out, y_ref) < 0.08

    # Check fused GDP decay_beta matches unfused BF16 bit-for-bit across T=3 and T=8.
    for t in (3, 8):
        xt = mx.random.normal((1, t, dim)).astype(mx.bfloat16)
        dec, bet = call_fused(xt, decoder.fused["layers.0.attention.decay_beta"])
        assert _max_abs(dec, metal.plain(xt, orig_weights["layers.0.attention.w_decay.weight"])) == 0.0
        assert _max_abs(bet, metal.plain(xt, orig_weights["layers.0.attention.w_beta.weight"])) == 0.0
        # Zero-copy slice fallback in decoder.weights also matches.
        assert _max_abs(dec, metal.plain(xt, decoder.weights["layers.0.attention.w_decay.weight"])) == 0.0

    # Check fused DSA kv matches unfused BF16 bit-for-bit.
    kv_k, kv_v = call_fused(x, decoder.fused["layers.1.attention.kv"])
    assert _max_abs(kv_k, metal.plain(x, orig_weights["layers.1.attention.wk.weight"])) == 0.0
    assert _max_abs(kv_v, metal.plain(x, orig_weights["layers.1.attention.wv.weight"])) == 0.0

    # Idempotent second call leaves fusions and repacked entries intact.
    stats2 = repack_decoder_linears(decoder)
    assert stats2["repacked"] == 0
    assert stats2["fused"] == 0


def test_repack_mixed_bf16_qkv_gate_and_mtp_draft_and_lm_head(monkeypatch):
    # Mixed lm6 + plain BF16 in qkv_gate upgrades fused group to 8-bit to preserve BF16 precision.
    decoder = _make_synthetic_decoder(dim=256, rate="lm6", mixed_qkv_bf16=True)
    orig_gate_w = decoder.weights["layers.0.attention.wo_gate.weight"]
    orig_out_p = dict(decoder.packed["output.weight"])
    stats = repack_decoder_linears(decoder, enable_repack=True, lm_head_bits=6)

    assert stats["qkv_gate_fused"] == 1
    assert stats["lm_head_repacked"] is True
    assert "output.weight" not in decoder.packed
    assert "output.weight" in decoder.repacked
    assert decoder.fused["layers.0.attention.qkv_gate"][3] == 8  # upgraded to Q8

    mx.random.seed(9)
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    _, _, _, gate = call_fused(x, decoder.fused["layers.0.attention.qkv_gate"])
    assert _cosine(gate, metal.plain(x, orig_gate_w)) > 0.9999

    y_out_ref = metal.dense(x.astype(mx.float32), orig_out_p, decoder.tables["lm6"])
    y_out_rep = call_repacked(x.astype(mx.float32), decoder.repacked["output.weight"])
    assert _cosine(y_out_ref, y_out_rep) > 0.999

    # MTP draft decoder fuses mtp_layers.0.attention.kv and repacks mtp_linear.
    w_lin = (mx.random.normal((256, 512)) * 0.05).astype(mx.bfloat16)
    p_lin, tbl6 = _pack_lm_matrix(w_lin, "lm6", 555)
    draft_dec = SimpleNamespace(
        c=SimpleNamespace(mtp_layers=1),
        draft=True,
        packed={"mtp_linear.weight": p_lin},
        weights={
            "mtp_layers.0.attention.wk.weight": (mx.random.normal((64, 256)) * 0.05).astype(mx.bfloat16),
            "mtp_layers.0.attention.wv.weight": (mx.random.normal((64, 256)) * 0.05).astype(mx.bfloat16),
        },
        tables={"lm6": tbl6},
    )
    orig_k = draft_dec.weights["mtp_layers.0.attention.wk.weight"]
    orig_v = draft_dec.weights["mtp_layers.0.attention.wv.weight"]
    dstats = repack_decoder_linears(draft_dec, is_draft=True, enable_repack=True)
    assert dstats["kv_fused"] == 1
    if metal.mpp_enabled():
        # On Apple Silicon MPP, default repacks mtp_linear to native MLX Q6_G64 (18.6 TFLOP/s, 0.30 ms kv_only).
        assert dstats["repacked"] == 1
        assert dstats["lm6_native_packed"] == 0
        assert "mtp_linear.weight" in draft_dec.repacked
    else:
        assert dstats["lm6_native_packed"] == 1
        assert "mtp_linear.weight" in draft_dec.lm6_native
    assert "mtp_linear.weight" not in draft_dec.packed
    dk, dv = call_fused(x, draft_dec.fused["mtp_layers.0.attention.kv"])
    assert _max_abs(dk, metal.plain(x, orig_k)) == 0.0
    assert _max_abs(dv, metal.plain(x, orig_v)) == 0.0

    # Explicit LAMQ_M5_FUSED_LM6=1 still opts back into native lm6_native packing.
    monkeypatch.setenv("LAMQ_M5_FUSED_LM6", "1")
    draft_dec_lm6 = SimpleNamespace(
        c=SimpleNamespace(mtp_layers=1),
        draft=True,
        packed={"mtp_linear.weight": p_lin},
        weights={
            "mtp_layers.0.attention.wk.weight": orig_k,
            "mtp_layers.0.attention.wv.weight": orig_v,
        },
        tables={"lm6": tbl6},
    )
    dstats_lm6 = repack_decoder_linears(draft_dec_lm6, is_draft=True, enable_repack=True)
    assert dstats_lm6["lm6_native_packed"] == 1
    assert "mtp_linear.weight" in draft_dec_lm6.lm6_native


def test_repack_disabled_preserves_packed():
    decoder = _make_synthetic_decoder(dim=256, rate="lm6")
    packed_keys_before = set(decoder.packed.keys())
    stats = repack_decoder_linears(decoder, enable_repack=False)
    assert stats["repack_enabled"] is False
    assert stats["repacked"] == 0
    assert set(decoder.packed.keys()) == packed_keys_before
    assert decoder.repacked == {}
    # Lossless BF16 fusions still available.
    assert "layers.0.attention.decay_beta" in decoder.fused
    assert "layers.1.attention.kv" in decoder.fused
    assert "layers.0.attention.qkv_gate" not in decoder.fused


def test_draft_head_exact_prefix_slice_and_optional_q6():
    mx.random.seed(21)
    vocab, dim, shortlist = 512, 256, 128
    w = (mx.random.normal((vocab, dim)) * 0.05).astype(mx.bfloat16)
    p, tbl = _pack_lm_matrix(w, "lm6", 777)
    h = mx.random.normal((1, 2, dim)).astype(mx.bfloat16)

    # Default zero-copy lm6 slice: exact 0.0 max-abs vs full_logits prefix.
    head = DraftHead(p, tbl, shortlist_size=shortlist, repack_shortlist=False)
    assert head.is_shortlisted is True
    assert head.shortlist_size == shortlist
    assert head.has_repacked_shortlist is False
    lg_draft = head.draft_logits(h)
    lg_full = head.full_logits(h)
    assert lg_draft.shape == (1, 2, shortlist)
    assert lg_full.shape == (1, 2, vocab)
    assert lg_draft.dtype == mx.float32
    assert lg_full.dtype == mx.float32
    assert _max_abs(lg_draft, lg_full[..., :shortlist]) == 0.0
    assert head.draft_vocab_ids.shape == (shortlist,)
    assert int(head.draft_vocab_ids[-1].item()) == shortlist - 1

    # shortlist_size=0 scores full vocab.
    head_full = DraftHead(p, tbl, shortlist_size=0, repack_shortlist=False)
    assert head_full.is_shortlisted is False
    assert head_full.shortlist_size == vocab
    assert _max_abs(head_full.draft_logits(h), lg_full) == 0.0

    # Optional Q6-repacked shortlist matches closely while full_logits remains exact lm6.
    head_q6 = DraftHead(p, tbl, shortlist_size=shortlist, repack_shortlist=True)
    assert head_q6.has_repacked_shortlist is True
    assert _max_abs(head_q6.full_logits(h), lg_full) == 0.0
    assert _cosine(head_q6.draft_logits(h), lg_full[..., :shortlist]) > 0.999

    # Repacked full output head slices zero-copy and matches exactly.
    w_dec = metal.decode_dense_matrix(p, tbl, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w_dec, group_size=64, bits=6)
    mx.eval(wq, sc, bi)
    head_rep = DraftHead(None, None, (wq, sc, bi, 6), shortlist_size=shortlist)
    assert _max_abs(head_rep.draft_logits(h), head_rep.full_logits(h)[..., :shortlist]) == 0.0


def test_hot_embed_cache_bit_exact_and_fallback(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    vocab, dim, num_rows = 200, 128, 64
    raw_u16 = rng.integers(0, 65536, size=(vocab, dim), dtype=np.uint16)
    # Keep finite normal BF16 patterns so every bit comparison is unambiguous.
    raw_u16 = (raw_u16 & np.uint16(0x807F)) | np.uint16(0x3F00)
    embed_path = tmp_path / "embed.bin"
    embed_path.write_bytes(raw_u16.tobytes())

    fd = os.open(embed_path, os.O_RDONLY)
    try:
        # 1. Explicit non-mmap MLX table mode (LAMQ_M5_MMAP_EMBED=0).
        monkeypatch.setenv("LAMQ_M5_MMAP_EMBED", "0")
        cache = HotEmbedCache(fd, vocab, dim, num_rows)
        assert cache.num_rows == num_rows
        assert cache.is_mmap is False
        assert cache.table is not None
        assert cache.table.shape == (num_rows, dim)
        assert cache.table.dtype == mx.bfloat16
        assert cache.nbytes == num_rows * dim * 2

        assert cache.in_cache(0) is True
        assert cache.in_cache(num_rows - 1) is True
        assert cache.in_cache(num_rows) is False
        assert cache.in_cache(-1) is False

        ids = mx.array([[0, 17, 63]], dtype=mx.int32)
        got = cache.lookup_gpu(ids).view(mx.uint16)
        mx.eval(got)
        assert np.array_equal(np.asarray(got), raw_u16[[0, 17, 63]].reshape(1, 3, dim))

        # lookup_or_fallback avoids fallback for in-cache tokens and delegates for out-of-cache tokens.
        fallback_calls = []

        def fallback(x):
            fallback_calls.append(x)
            arr = np.asarray(x, dtype=np.int64)
            return mx.array(raw_u16[arr]).view(mx.bfloat16)

        hit = cache.lookup_or_fallback([[1, 2, 63]], fallback)
        mx.eval(hit)
        assert fallback_calls == []
        assert np.array_equal(np.asarray(hit.view(mx.uint16)), raw_u16[[1, 2, 63]].reshape(1, 3, dim))

        miss = cache.lookup_or_fallback([[1, 150]], fallback)
        mx.eval(miss)
        assert len(fallback_calls) == 1
        assert np.array_equal(np.asarray(miss.view(mx.uint16)), raw_u16[[1, 150]].reshape(1, 2, dim))

        # 2. Clean-mmap mode (default on macOS): 0 MB MLX allocation, page-aligned gpu_ptr_view, bit-exact lookup.
        monkeypatch.delenv("LAMQ_M5_MMAP_EMBED", raising=False)
        mm_cache = HotEmbedCache(fd, vocab, dim, num_rows)
        if sys.platform == "darwin":
            assert mm_cache.is_mmap is True
            assert mm_cache.table is None
            assert mm_cache.nbytes == 0
            pv = mm_cache.gpu_ptr_view()
            assert pv.ptr != 0
            assert pv.ptr % 16384 == 0
            assert pv.nbytes == ((num_rows * dim * 2 + 16383) & ~16383)
            assert mm_cache.in_cache(0) is True
            assert mm_cache.in_cache(num_rows - 1) is True
            assert mm_cache.in_cache(num_rows) is False

            got_mm = mm_cache.lookup_gpu(ids).view(mx.uint16)
            mx.eval(got_mm)
            assert np.array_equal(np.asarray(got_mm), raw_u16[[0, 17, 63]].reshape(1, 3, dim))

            all_mm = mm_cache.lookup_all([[0, 63, 199]]).view(mx.uint16)
            mx.eval(all_mm)
            assert np.array_equal(np.asarray(all_mm), raw_u16[[0, 63, 199]].reshape(1, 3, dim))

            fallback_calls.clear()
            hit_mm = mm_cache.lookup_or_fallback([[1, 2, 63]], fallback)
            mx.eval(hit_mm)
            assert fallback_calls == []
            assert np.array_equal(np.asarray(hit_mm.view(mx.uint16)), raw_u16[[1, 2, 63]].reshape(1, 3, dim))

            miss_mm = mm_cache.lookup_or_fallback([[1, 150]], fallback)
            mx.eval(miss_mm)
            assert len(fallback_calls) == 1
            assert np.array_equal(np.asarray(miss_mm.view(mx.uint16)), raw_u16[[1, 150]].reshape(1, 2, dim))

            # M5RuntimeMLX.embed() slices clean-mmap directly without touching _embeddings CPU dict.
            from types import SimpleNamespace
            from runtime_mlx.mistral5.model import M5RuntimeMLX

            rt = object.__new__(M5RuntimeMLX)
            rt.config = SimpleNamespace(dim=dim, vocab_size=vocab)
            rt.hot_embed = mm_cache
            rt._embeddings = {}
            rt.fd = fd
            got_rt = rt.embed([[0, 63, 150, 199]]).view(mx.uint16)
            mx.eval(got_rt)
            assert np.array_equal(np.asarray(got_rt), raw_u16[[0, 63, 150, 199]].reshape(1, 4, dim))
            assert rt._embeddings == {}
            mm_cache.close()

        disabled = HotEmbedCache(fd, vocab, dim, 0)
        assert disabled.table is None
        assert disabled.is_mmap is False
        assert disabled.nbytes == 0
        assert disabled.in_cache(0) is False
    finally:
        os.close(fd)


def test_chunked_repack_matches_single_shot_bit_exact():
    from runtime_mlx.mistral5.repack import _repack_packed_matrix

    mx.random.seed(88)
    w = (mx.random.normal((200, 256)) * 0.05).astype(mx.bfloat16)
    p, tbl = _pack_lm_matrix(w, "lm6", 888)
    wq_all, sc_all, bi_all, b_all = _repack_packed_matrix(p, tbl, bits=6, chunk_rows=512)
    wq_chk, sc_chk, bi_chk, b_chk = _repack_packed_matrix(p, tbl, bits=6, chunk_rows=64)
    assert b_all == b_chk == 6
    assert bool(mx.array_equal(wq_all, wq_chk))
    assert bool(mx.array_equal(sc_all, sc_chk))
    assert bool(mx.array_equal(bi_all, bi_chk))


def test_repack_q8_mode_upgrades_lm6_linears_and_improves_precision(monkeypatch):
    monkeypatch.setenv("LAMQ_M5_REPACK", "8")
    decoder = _make_synthetic_decoder(dim=256, rate="lm6")
    orig_packed = {k: dict(v) for k, v in decoder.packed.items()}
    stats = repack_decoder_linears(decoder)
    assert stats["repack_bits"] == 8
    assert decoder.repacked["layers.0.attention.wq.weight"][3] == 8
    assert decoder.repacked["layers.1.attention.wq.weight"][3] == 8
    assert decoder.fused["layers.0.attention.qkv_gate"][3] == 8
    mx.random.seed(11)
    x = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    p = orig_packed["layers.1.attention.wq.weight"]
    y_ref = metal.dense(x, p, decoder.tables["lm6"])
    y_q8 = call_repacked(x, decoder.repacked["layers.1.attention.wq.weight"])
    assert _cosine(y_ref, y_q8) > 0.9999
    assert _max_abs(y_ref, y_q8) < 0.025


def test_repack_quantizes_bf16_moe_down_up_projections_to_q8():
    decoder = _make_synthetic_decoder(dim=256, rate="lm6")
    w_down = (mx.random.normal((128, 256)) * 0.05).astype(mx.bfloat16)
    w_up = (mx.random.normal((256, 128)) * 0.05).astype(mx.bfloat16)
    decoder.weights["layers.0.routed_expert_down_proj.weight"] = w_down
    decoder.weights["layers.0.routed_expert_up_proj.weight"] = w_up
    mx.eval(w_down, w_up)

    repack_decoder_linears(decoder, enable_repack=True)
    assert "layers.0.routed_expert_down_proj.weight" not in decoder.weights
    assert "layers.0.routed_expert_up_proj.weight" not in decoder.weights
    assert decoder.repacked["layers.0.routed_expert_down_proj.weight"][3] == 8
    assert decoder.repacked["layers.0.routed_expert_up_proj.weight"][3] == 8

    x = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    h = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    assert _cosine(metal.plain(x, w_down), call_repacked(x, decoder.repacked["layers.0.routed_expert_down_proj.weight"])) > 0.9999
    assert _cosine(metal.plain(h, w_up), call_repacked(h, decoder.repacked["layers.0.routed_expert_up_proj.weight"])) > 0.9999


@pytest.mark.parametrize("dim", [512, 3072])
def test_fused_native_lm6_parity_and_zero_q6_bloat(dim):
    rng = np.random.default_rng(77 + dim)
    book = mx.array(np.linspace(-2.4, 2.4, 64, dtype=np.float32))
    splits = (64, 128, 64, 32)
    parts = []
    for idx, m in enumerate(splits):
        q6 = rng.integers(0, 64, size=(m, dim), dtype=np.uint8)
        q4 = q6.reshape(m, dim // 4, 4).astype(np.uint32)
        w24 = q4[..., 0] | (q4[..., 1] << 6) | (q4[..., 2] << 12) | (q4[..., 3] << 18)
        c8 = np.empty((m, dim // 4, 3), dtype=np.uint8)
        c8[..., 0] = w24 & 0xFF
        c8[..., 1] = (w24 >> 8) & 0xFF
        c8[..., 2] = (w24 >> 16) & 0xFF
        parts.append(
            {
                "rate": "lm6",
                "shape": [m, dim],
                "seed": 100 + idx,
                "block": 0,
                "codes": mx.array(c8.reshape(m, -1)),
                "scales": mx.array(rng.uniform(0.01, 0.04, size=(m,)).astype(np.float16)),
            }
        )
    flm6 = metal.build_fused_lm6(parts, book)
    assert flm6 is not None
    if dim == 3072:
        assert flm6.signs_all is not None  # exercises single-launch Paley-12 multi-rotate12!

    for t_len in (1, 4, 16):
        x = mx.array(rng.standard_normal((1, t_len, dim)) * 0.4).astype(mx.bfloat16)
        outs = metal.fused_lm6_call(x, flm6)
        assert len(outs) == len(splits)
        for out, p in zip(outs, parts):
            ref = metal.dense(x, p, book)
            mx.eval(out, ref)
            assert _cosine(out, ref) > 0.99995, f"dim={dim} t={t_len} cos={_cosine(out, ref)}"
            assert _max_abs(out, ref) <= 0.04, f"dim={dim} t={t_len} max_abs={_max_abs(out, ref)}"

