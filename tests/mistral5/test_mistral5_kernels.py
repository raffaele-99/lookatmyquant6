"""Pure-MLX tests for Mistral 5 Nano Metal and Apple M5/M6 MPP kernels."""

from __future__ import annotations

import os
import sys

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.dense_stage import _has_mpp
from runtime_mlx.common.topk import block_topk_width
from runtime_mlx.mistral5 import MIXED_RATES, PERIODS
from runtime_mlx.mistral5 import metal_kernels as mk
from runtime_mlx.mistral5 import mpp_kernels as mpp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))
    return float((num / mx.maximum(den, 1e-12)).item())


def _ref_attention(q, keys, values, position=0, indices=None, cursor=None):
    """Run the baseline per-head `_attention_kernel` directly as reference."""
    b, t, h, d = q.shape
    k, v = mk._cache_args(keys), mk._cache_args(values)
    fp8 = isinstance(keys, tuple)
    ids = (
        mx.zeros((1, 1, 1), mx.uint32) if indices is None else indices.astype(mx.uint32)
    )
    groups = 8 if d == 256 or position + t >= 64 else 1
    block = d // k[1].shape[-1] if fp8 else d
    cur = mx.array([position], mx.uint32) if cursor is None else cursor
    e8m0 = bool(fp8 and k[1].dtype == mx.uint8 and v[1].dtype == mx.uint8)
    return mk._attention_kernel()(
        inputs=[q, *k, *v, mk._fp8_book(), ids, cur],
        template=[
            ("D", d),
            ("H", h),
            ("G", groups),
            ("SPARSE", indices is not None),
            ("FP8", fp8),
            ("E8M0", e8m0),
            ("BLOCK", block),
            ("T", q.dtype),
        ],
        grid=(b * t * groups * 32 * h, 1, 1),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def _ref_index_scores(q, keys, weights, position):
    """Pure-MLX FP32 reference for DSA indexer scores."""
    b, t, h, d = q.shape
    n = position + t
    k_f32 = mk._prefix(keys, 0, n)  # (b, n, d)
    q_f32 = q.astype(mx.float32)
    # (b, t, h, d) @ (b, 1, d, n) -> (b, t, h, n)
    dots = mx.einsum("bthd,bnd->bthn", q_f32, k_f32)
    scores = mx.sum(mx.maximum(dots, 0.0) * weights[..., None], axis=2)  # (b, t, n)
    key_pos = mx.arange(n, dtype=mx.int32)[None, None, :]
    tok_pos = (position + mx.arange(t, dtype=mx.int32))[None, :, None]
    return mx.where(key_pos <= tok_pos, scores, -mx.inf)


def _make_expert_bank(rate: str, n_exp: int, dim: int = 768, inter: int = 4096, seed: int = 0):
    """Build deterministic synthetic packed MoE bank and codebooks with finite scales."""
    rng = np.random.default_rng(seed)
    if rate == "mixed":
        books = mx.array(
            rng.standard_normal((len(MIXED_RATES), 4096)).astype(np.float16) * 0.4
        )
        e_rates_np = np.array([i % len(MIXED_RATES) for i in range(n_exp)], dtype=np.uint8)
        sizes = [mk.expert_bytes(dim, inter, r) for r in MIXED_RATES]
        offs = [0]
        for i in range(n_exp):
            offs.append(offs[-1] + sizes[int(e_rates_np[i])])
        slab_np = rng.integers(0, 1 << 32, size=(offs[-1] // 4,), dtype=np.uint32)
        u8 = slab_np.view(np.uint8)
        for i in range(n_exp):
            r = MIXED_RATES[int(e_rates_np[i])]
            base = offs[i]
            w1_code = inter * mk._row_bytes(r, dim)
            w1_tot = w1_code + inter * 2
            w2_code = dim * mk._row_bytes(r, inter)
            u8[base + w1_code : base + w1_tot].view(np.float16)[:] = rng.uniform(
                0.02, 0.08, size=inter
            ).astype(np.float16)
            u8[base + w1_tot + w2_code : offs[i + 1]].view(np.float16)[:] = rng.uniform(
                0.02, 0.08, size=dim
            ).astype(np.float16)
        bank = (
            mx.array(slab_np),
            mx.array([o // 16 for o in offs[:-1]], dtype=mx.uint32),
            mx.array(e_rates_np),
        )
        return bank, books

    eb = mk.expert_bytes(dim, inter, rate)
    bank_np = rng.integers(0, 1 << 32, size=(n_exp, eb // 4), dtype=np.uint32)
    u8 = bank_np.view(np.uint8)
    w1_code = inter * mk._row_bytes(rate, dim)
    w2_code = dim * mk._row_bytes(rate, inter)
    if rate == "mxfp4":
        w1_sc = inter * (dim // 32)
        w1_tot = w1_code + w1_sc
        # E8M0 exponents around 2^-7 .. 2^-5 (120..122)
        u8[:, w1_code:w1_tot] = rng.integers(119, 123, size=(n_exp, w1_sc), dtype=np.uint8)
        u8[:, w1_tot + w2_code :] = rng.integers(
            119, 123, size=(n_exp, dim * (inter // 32)), dtype=np.uint8
        )
        table = None
    else:
        w1_tot = w1_code + inter * 2
        u8[:, w1_code:w1_tot].view(np.float16)[:] = rng.uniform(
            0.02, 0.08, size=(n_exp, inter)
        ).astype(np.float16)
        u8[:, w1_tot + w2_code :].view(np.float16)[:] = rng.uniform(
            0.02, 0.08, size=(n_exp, dim)
        ).astype(np.float16)
        table = mx.array(rng.standard_normal((4096,)).astype(np.float16) * 0.4)
    return mx.array(bank_np), table


# ---------------------------------------------------------------------------
# 1. Shared-KV MQA Attention Parity (T=1, 2, 4, 8; FP8/BF16; Sparse/Dense)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("t", [1, 2, 4, 8])
@pytest.mark.parametrize("position", [0, 64, 2048, 8192])
def test_shared_mqa_parity(d, fp8, sparse, t, position):
    if sparse and position < 64:
        # Still test ranked=False fallback when end <= ids_shape[2]
        topk = 64
    elif sparse:
        topk = min(2048, max(32, position))
    else:
        topk = None

    cap = max(64, position + t + 16)
    mx.random.seed(42 + d + t + position + int(fp8) * 7 + int(sparse) * 13)
    q = mx.random.normal((1, t, 16, d)).astype(mx.bfloat16) * 0.5
    k_raw = mx.random.normal((1, cap, d)).astype(mx.bfloat16) * 0.5
    v_raw = mx.random.normal((1, cap, d)).astype(mx.bfloat16) * 0.5
    keys = mk.pack_fp8(k_raw, 128) if fp8 else k_raw
    vals = mk.pack_fp8(v_raw, 128) if fp8 else v_raw
    ids = (
        mx.random.randint(0, max(1, position + 1), (1, t, topk), dtype=mx.uint32)
        if sparse
        else None
    )

    out = mk.sparse_mqa(q, keys, vals, position=position, indices=ids)
    ref = _ref_attention(q, keys, vals, position=position, indices=ids)
    out_f32 = mk.sparse_mqa(q.astype(mx.float32), keys, vals, position=position, indices=ids)
    ref_f32 = _ref_attention(q.astype(mx.float32), keys, vals, position=position, indices=ids)
    mx.eval(out, ref, out_f32, ref_f32)

    assert out.shape == q.shape
    assert out.dtype == q.dtype
    max_f32 = float(mx.max(mx.abs(out_f32 - ref_f32)).item())
    assert max_f32 < 1e-5, f"MQA FP32 mismatch (d={d}, fp8={fp8}, sparse={sparse}, t={t}, pos={position}): max_f32={max_f32}"
    # BF16 outputs must match within 1 BF16 ULP (2^-7 * |x| ≈ 0.0078 * |x|)
    diff_bf = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))
    tol_bf = mx.maximum(1e-3, mx.abs(ref.astype(mx.float32)) * 0.008)
    assert bool(mx.all(diff_bf <= tol_bf).item()), (
        f"MQA BF16 >1 ULP mismatch (d={d}, fp8={fp8}, sparse={sparse}, t={t}, pos={position}): "
        f"max_abs={float(mx.max(diff_bf).item())}"
    )


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("t", [1, 4, 8])
def test_shared_mqa_dynamic_cursor(d, t):
    """Verify compiled dynamic-cursor mode (position=0 at trace, runtime cursor > 0)."""
    cap = 2048
    mx.random.seed(77 + d + t)
    q = mx.random.normal((1, t, 16, d)).astype(mx.bfloat16) * 0.5
    k_raw = mx.random.normal((1, cap, d)).astype(mx.bfloat16) * 0.5
    v_raw = mx.random.normal((1, cap, d)).astype(mx.bfloat16) * 0.5
    keys = mk.pack_fp8(k_raw, 128)
    vals = mk.pack_fp8(v_raw, 128)

    for runtime_pos in (0, 17, 513, 1536):
        cur = mx.array([runtime_pos], mx.uint32)
        out = mk.sparse_mqa(q, keys, vals, position=0, indices=None, cursor=cur)
        ref = _ref_attention(q, keys, vals, position=0, indices=None, cursor=cur)
        out_f32 = mk.sparse_mqa(q.astype(mx.float32), keys, vals, position=0, indices=None, cursor=cur)
        ref_f32 = _ref_attention(q.astype(mx.float32), keys, vals, position=0, indices=None, cursor=cur)
        mx.eval(out, ref, out_f32, ref_f32)
        max_f32 = float(mx.max(mx.abs(out_f32 - ref_f32)).item())
        assert max_f32 < 1e-5, f"Dynamic cursor FP32 mismatch at pos={runtime_pos}: {max_f32}"
        diff_bf = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))
        tol_bf = mx.maximum(1e-3, mx.abs(ref.astype(mx.float32)) * 0.008)
        assert bool(mx.all(diff_bf <= tol_bf).item()), (
            f"Dynamic cursor BF16 >1 ULP mismatch at pos={runtime_pos}: {float(mx.max(diff_bf).item())}"
        )


# ---------------------------------------------------------------------------
# 2. Fast FP8 E4M3 Decode + Long-Context DSA Indexer + Block Top-K
# ---------------------------------------------------------------------------


def test_e4m3_bitshift_exact_parity():
    """Verify E4M3-to-half bit trick matches _fp8_book() for all 254 finite codes."""
    book = np.array(mk._fp8_book(), dtype=np.float32)
    b = np.arange(256, dtype=np.uint8)
    h_bits = ((b.astype(np.uint16) & 127) << 7) | ((b.astype(np.uint16) & 128) << 8)
    decoded = h_bits.view(np.float16).astype(np.float32) * 256.0
    for code in range(256):
        if code in (0x7F, 0xFF):
            assert np.isnan(book[code])
            continue
        assert decoded[code] == book[code], f"Mismatch at E4M3 code {code:#x}"
        assert np.signbit(decoded[code]) == np.signbit(book[code])


@pytest.mark.parametrize("n,topk", [(512, 128), (4096, 512), (32768, 2048), (65536, 2048)])
@pytest.mark.parametrize("t", [1, 4, 8])
@pytest.mark.parametrize("fp8", [True, False])
def test_index_topk_exact_parity(n, topk, t, fp8, monkeypatch):
    """Verify fast indexer + block_topk_indices selects the exact top-K set."""
    h, d = 32, 128
    pos = n - t
    mx.random.seed(100 + n + t + int(fp8))
    q = mx.random.normal((1, t, h, d)).astype(mx.bfloat16) * 0.5
    k_raw = mx.random.normal((1, n, d)).astype(mx.bfloat16) * 0.5
    keys = mk.pack_fp8(k_raw, d) if fp8 else k_raw
    weights = mx.random.normal((1, t, h)).astype(mx.float32)

    ref_scores = _ref_index_scores(q, keys, weights, pos)
    mx.eval(ref_scores)
    ref_np = np.array(ref_scores)

    modes = ["1", "0"] if _has_mpp() else ["0"]
    for mpp_flag in modes:
        monkeypatch.setenv("LAMQ_M5_MPP", mpp_flag)
        scores = mk._index_scores(q, keys, weights, pos)
        ids = mk.index_topk(q, keys, weights, pos, topk)
        mx.eval(scores, ids)

        finite = mx.isfinite(ref_scores)
        assert bool(mx.all(mx.isinf(scores) == mx.isinf(ref_scores)).item())
        max_err = float(mx.max(mx.where(finite, mx.abs(scores - ref_scores), 0.0)).item())
        assert max_err < 1e-3, f"Indexer score error (mpp={mpp_flag}, n={n}, t={t}, fp8={fp8}): {max_err}"

        # Verify selected top-K indices achieve the exact kth threshold score
        ids_np = np.array(ids)
        assert ids_np.shape == (1, t, topk)
        for tok in range(t):
            sel = ids_np[0, tok]
            assert len(np.unique(sel)) == topk
            assert np.all(sel <= pos + tok)
            ref_row = ref_np[0, tok]
            kth_val = np.partition(ref_row, -topk)[-topk]
            min_sel = float(np.min(ref_row[sel]))
            # Allow tiny floating-point tie tolerance around the kth boundary
            assert min_sel >= kth_val - 5e-4, (
                f"Top-K mismatch (mpp={mpp_flag}, n={n}, t={t}, tok={tok}): "
                f"min_sel={min_sel} < kth={kth_val}"
            )


def test_index_topk_ragged_non_multiple_width():
    """Verify block_topk_indices path handles n not divisible by block_topk_width."""
    n, topk, t, h, d = 32771, 2048, 4, 64, 128
    assert block_topk_width(n, topk) is not None
    pos = n - t
    mx.random.seed(999)
    q = mx.random.normal((1, t, h, d)).astype(mx.bfloat16) * 0.5
    k_raw = mx.random.normal((1, n, d)).astype(mx.bfloat16) * 0.5
    keys = mk.pack_fp8(k_raw, d)
    weights = mx.random.normal((1, t, h)).astype(mx.float32)

    ids = mk.index_topk(q, keys, weights, pos, topk)
    ref_scores = _ref_index_scores(q, keys, weights, pos)
    mx.eval(ids, ref_scores)

    ids_np = np.array(ids)
    ref_np = np.array(ref_scores)
    for tok in range(t):
        sel = ids_np[0, tok]
        assert len(np.unique(sel)) == topk
        kth_val = np.partition(ref_np[0, tok], -topk)[-topk]
        assert float(np.min(ref_np[0, tok, sel])) >= kth_val - 5e-4


@pytest.mark.parametrize("h", [16, 96])
def test_index_and_mqa_batched_b2(h):
    """Verify b=2 batching for both indexer (including H>64) and shared-KV MQA."""
    b, t, d, n, topk = 2, 4, 128, 1024, 128
    pos = n - t
    mx.random.seed(1234 + h)
    q_idx = mx.random.normal((b, t, h, d)).astype(mx.bfloat16) * 0.5
    k_idx = mk.pack_fp8(mx.random.normal((b, n, d)).astype(mx.bfloat16) * 0.5, d)
    w_idx = mx.random.normal((b, t, h)).astype(mx.float32)

    scores = mk._index_scores(q_idx, k_idx, w_idx, pos)
    ref_scores = _ref_index_scores(q_idx, k_idx, w_idx, pos)
    mx.eval(scores, ref_scores)
    finite = mx.isfinite(ref_scores)
    assert float(mx.max(mx.where(finite, mx.abs(scores - ref_scores), 0.0)).item()) < 1e-3

    ids = mk.index_topk(q_idx, k_idx, w_idx, pos, topk)
    q_mqa = mx.random.normal((b, t, 16, d)).astype(mx.bfloat16) * 0.5
    k_mqa = mk.pack_fp8(mx.random.normal((b, n, d)).astype(mx.bfloat16) * 0.5, 128)
    v_mqa = mk.pack_fp8(mx.random.normal((b, n, d)).astype(mx.bfloat16) * 0.5, 128)
    out = mk.sparse_mqa(q_mqa.astype(mx.float32), k_mqa, v_mqa, position=pos, indices=ids)
    ref = _ref_attention(q_mqa.astype(mx.float32), k_mqa, v_mqa, position=pos, indices=ids)
    mx.eval(out, ref)
    assert float(mx.max(mx.abs(out - ref)).item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. T=5..8 Verify Block Support (gdp_step, plain, dense, moe, mixed_moe)
# ---------------------------------------------------------------------------


def test_t5_to_8_verify_kernels():
    """Ensure t=5..8 works cleanly without falling back to prefill or breaking parity."""
    mx.random.seed(2026)

    # plain (both router=True FP32 and BF16)
    for t in (5, 6, 8):
        x = mx.random.normal((1, t, 256)).astype(mx.bfloat16)
        w = mx.random.normal((512, 256)).astype(mx.bfloat16)
        for router in (False, True):
            y = mk.plain(x, w, router=router)
            ref = mx.concatenate([mk.plain(x[:, i : i + 1], w, router=router) for i in range(t)], axis=1)
            mx.eval(y, ref)
            assert float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item()) < 1e-4

    # gdp_step for t=8 with save=True and save=False
    b, t, h = 1, 8, 4
    channels = h * (4 * 128 + 3 * 64)
    q = mx.random.normal((b, t, h * 128)).astype(mx.bfloat16) * 0.1
    k = mx.random.normal((b, t, h * 3 * 128)).astype(mx.bfloat16) * 0.1
    v = mx.random.normal((b, t, h * 3 * 64)).astype(mx.bfloat16) * 0.1
    win = mx.zeros((b, 3, channels), mx.bfloat16)
    conv = mx.random.normal((channels, 4)).astype(mx.bfloat16) * 0.1
    decay = mx.random.normal((b, t, h)).astype(mx.bfloat16) * 0.1
    a_log = mx.zeros((h,), mx.float32)
    dt = mx.zeros((h,), mx.float32)
    beta = mx.random.normal((b, t, h * 3)).astype(mx.bfloat16) * 0.1
    gate = mx.random.normal((b, t, h * 64)).astype(mx.bfloat16) * 0.1
    weight = mx.ones((h * 64,), mx.bfloat16)
    state = mx.zeros((b, h, 128, 64), mx.float32)

    out8, win8, st8 = mk.gdp_step(q, k, v, win, conv, decay, a_log, dt, beta, gate, weight, state, save=True)
    # Step token-by-token reference
    cur_win, cur_st = win, state
    step_outs = []
    for i in range(t):
        o1, cur_win, cur_st = mk.gdp_step(
            q[:, i : i + 1], k[:, i : i + 1], v[:, i : i + 1], cur_win, conv,
            decay[:, i : i + 1], a_log, dt, beta[:, i : i + 1], gate[:, i : i + 1], weight, cur_st, save=False,
        )
        step_outs.append(o1)
    ref_out = mx.concatenate(step_outs, axis=1)
    mx.eval(out8, win8, st8, ref_out, cur_st)
    assert out8.shape == (b, t, h * 64)
    assert st8.shape == (t, b, h, 128, 64)
    assert float(mx.max(mx.abs(out8.astype(mx.float32) - ref_out.astype(mx.float32))).item()) < 1e-4
    assert float(mx.max(mx.abs(st8[-1] - cur_st)).item()) < 1e-5

    # moe and mixed_moe for t=5 and t=8 vs token-by-token t=1
    dim, inter, n_exp, top = 768, 4096, 16, 4
    bank, table = _make_expert_bank("rtr2", n_exp, dim, inter, seed=7)
    for t in (5, 8):
        x = mx.random.normal((1, t, dim)).astype(mx.bfloat16) * 0.2
        ids = mx.random.randint(0, n_exp, (1, t, top), dtype=mx.uint32)
        y = mk.moe(x, bank, ids, "rtr2", table, inter)
        ref = mx.concatenate(
            [mk.moe(x[:, i : i + 1], bank, ids[:, i : i + 1], "rtr2", table, inter) for i in range(t)],
            axis=1,
        )
        mx.eval(y, ref)
        assert float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0

    mbank, mbooks = _make_expert_bank("mixed", n_exp, dim, inter, seed=8)
    for t in (5, 8):
        x = mx.random.normal((1, t, dim)).astype(mx.bfloat16) * 0.2
        ids = mx.random.randint(0, n_exp, (1, t, top), dtype=mx.uint32)
        y = mk.mixed_moe(x, mbank, ids, mbooks, inter)
        ref = mx.concatenate(
            [mk.mixed_moe(x[:, i : i + 1], mbank, ids[:, i : i + 1], mbooks, inter) for i in range(t)],
            axis=1,
        )
        mx.eval(y, ref)
        assert float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Apple M5/M6 MPP MoE Prefill Parity (W1 + W2, Uniform, MXFP4, Mixed, Ragged)
# ---------------------------------------------------------------------------


def test_fused_quant_rotations_exact_parity():
    """Verify fused FP16 quantize+rotate768, quantize+hadamard4096, and fp8_round_bf16."""
    mx.random.seed(321)
    x768 = mx.random.normal((4, 33, 768)).astype(mx.bfloat16) * 0.3
    ref768 = mk._inputs(x768, "rtr2", True, short=False).astype(mx.float16)
    got768 = mpp.quant_rotate768_f16(x768, mk._signs(768, 0), mk._paley(768))
    mx.eval(ref768, got768)
    assert float(mx.max(mx.abs(got768.astype(mx.float32) - ref768.astype(mx.float32))).item()) == 0.0

    x4096 = mx.random.normal((4, 33, 4096)).astype(mx.bfloat16) * 0.3
    ref4096 = mk._inputs(x4096, "rtr2", True, short=False).astype(mx.float16)
    got4096 = mpp.quant_hadamard4096_f16(x4096, mk._signs(4096, 0))
    mx.eval(ref4096, got4096)
    assert float(mx.max(mx.abs(got4096.astype(mx.float32) - ref4096.astype(mx.float32))).item()) == 0.0

    ref_fp8 = mk.fp8_round(x768).astype(mx.bfloat16)
    got_fp8 = mpp.fp8_round_bf16(x768)
    mx.eval(ref_fp8, got_fp8)
    assert float(mx.max(mx.abs(got_fp8.astype(mx.float32) - ref_fp8.astype(mx.float32))).item()) == 0.0


@pytest.mark.skipif(not _has_mpp(), reason="Requires Apple M5+ MPP support")
@pytest.mark.parametrize("rate", ["rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "mxfp4", "mixed"])
@pytest.mark.parametrize("hits", [17, 32, 64, 128, 256])
def test_mpp_moe_prefill_parity(rate, hits, monkeypatch):
    """Verify MPP W1+W2 MoE prefill matches baseline _trellis_gemm/_expert_tile."""
    dim, inter = 768, 4096
    n_exp = 7 if rate == "mixed" else 4
    bank, table = _make_expert_bank(rate, n_exp, dim, inter, seed=10 + hits)
    refs = mx.arange(n_exp, dtype=mx.uint32)
    mx.random.seed(500 + hits)
    x = mx.random.normal((n_exp, hits, dim)).astype(mx.bfloat16) * 0.2
    mx.eval(x, bank, refs)

    monkeypatch.setenv("LAMQ_M5_MPP", "0")
    use_fused = rate != "mxfp4"
    ref = mk._expert_tile(x, bank, refs, rate, table, inter, True, False, False, fused=use_fused)
    mx.eval(ref)

    monkeypatch.setenv("LAMQ_M5_MPP", "1")
    got = mk._expert_tile(x, bank, refs, rate, table, inter, True, False, False, fused=use_fused)
    mx.eval(got)

    assert got.shape == ref.shape
    assert got.dtype == mx.bfloat16
    cos = _cosine(got, ref)
    max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert cos > 0.9999, f"MPP cosine too low (rate={rate}, hits={hits}): cos={cos:.6f}, max_abs={max_abs:.5f}"
    assert max_abs < 5e-2, f"MPP max_abs too high (rate={rate}, hits={hits}): max_abs={max_abs:.5f}, cos={cos:.6f}"


@pytest.mark.skipif(not _has_mpp(), reason="Requires Apple M5+ MPP support")
@pytest.mark.parametrize("rate", ["rtr2", "mxfp4"])
def test_mpp_moe_streaming_offsets_parity(rate, monkeypatch):
    """Verify MPP MoE works with streaming uint64 word offsets (`offsets=True`)."""
    dim, inter, n_exp, hits = 768, 4096, 4, 37
    bank, table = _make_expert_bank(rate, n_exp, dim, inter, seed=99)
    flat_slab = bank.reshape(-1)
    exp_words = bank.shape[1]
    word_offsets = mx.array([i * exp_words for i in range(n_exp)], dtype=mx.uint64)
    mx.random.seed(777)
    x = mx.random.normal((n_exp, hits, dim)).astype(mx.bfloat16) * 0.2
    mx.eval(x, flat_slab, word_offsets)

    monkeypatch.setenv("LAMQ_M5_MPP", "0")
    ref = mk._expert_tile(
        x, flat_slab, word_offsets, rate, table, inter, True, True, False, fused=(rate != "mxfp4")
    )
    mx.eval(ref)

    monkeypatch.setenv("LAMQ_M5_MPP", "1")
    got = mk._expert_tile(
        x, flat_slab, word_offsets, rate, table, inter, True, True, False, fused=(rate != "mxfp4")
    )
    mx.eval(got)

    cos = _cosine(got, ref)
    max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert cos > 0.9999 and max_abs < 5e-2, f"Streaming offset mismatch ({rate}): cos={cos:.6f} max_abs={max_abs:.5f}"


@pytest.mark.skipif(not _has_mpp(), reason="Requires Apple M5+ MPP support")
@pytest.mark.parametrize("rate", ["rtr2", "mxfp4", "mixed"])
def test_mpp_end_to_end_prefill(rate, monkeypatch):
    """Verify full `_prefill` bucketing & un-permutation with MPP enabled vs disabled."""
    dim, inter, n_exp, t, top = 768, 4096, 8, 48, 4
    bank, table = _make_expert_bank(rate, n_exp, dim, inter, seed=123)
    mx.random.seed(456)
    x = mx.random.normal((1, t, dim)).astype(mx.bfloat16) * 0.2
    ids = mx.random.randint(0, n_exp, (1, t, top), dtype=mx.uint32)
    mx.eval(x, ids)

    monkeypatch.setenv("LAMQ_M5_MPP", "0")
    ref = mk.mixed_moe(x, bank, ids, table, inter) if rate == "mixed" else mk.moe(x, bank, ids, rate, table, inter)
    mx.eval(ref)

    monkeypatch.setenv("LAMQ_M5_MPP", "1")
    got = mk.mixed_moe(x, bank, ids, table, inter) if rate == "mixed" else mk.moe(x, bank, ids, rate, table, inter)
    mx.eval(got)

    cos = _cosine(got, ref)
    max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert cos > 0.9999 and max_abs < 5e-2, f"Prefill mismatch ({rate}): cos={cos:.6f} max_abs={max_abs:.5f}"


@pytest.mark.parametrize("t", [1, 4, 8])
def test_mixed_moe_fast_half4_resident_and_streaming(t, monkeypatch):
    """Hoisted-shift half4 mixed_moe matches reference on resident and streaming slabs for T=1, 4, 8."""
    rng = np.random.default_rng(100 + t)
    latent, inter, n_exp, top_k = 768, 4096, 16, 10
    books = mx.stack([mx.array(np.linspace(-0.5, 0.5, 4096, dtype=np.float16)) for _ in MIXED_RATES])
    rids = [3 + (e % 4) for e in range(n_exp)]
    offs, cur, buf = [], 0, bytearray()
    for rid in rids:
        rate = MIXED_RATES[rid]
        nb = mk.expert_bytes(latent, inter, rate)
        raw = rng.integers(0, 256, size=(nb,), dtype=np.uint8)
        w1c = inter * mk._row_bytes(rate, latent)
        w1e = mk._matrix_bytes(rate, inter, latent)
        w2c = latent * mk._row_bytes(rate, inter)
        raw[w1c : w1c + inter * 2] = np.full(inter, 0.05, dtype="<f2").view(np.uint8)
        raw[w1e + w2c : w1e + w2c + latent * 2] = np.full(latent, 0.05, dtype="<f2").view(np.uint8)
        offs.append(cur)
        buf.extend(raw.tobytes())
        cur += nb
    slab = mx.array(np.frombuffer(bytes(buf), dtype=np.uint32))
    blocks = mx.array([o // 16 for o in offs], mx.uint32)
    rates_arr = mx.array(rids, mx.uint8)
    x = mx.array(rng.normal(0, 0.5, (1, t, latent)).astype(np.float32), dtype=mx.bfloat16)
    ids = mx.array([[[(ti * 3 + e) % n_exp for e in range(top_k)] for ti in range(t)]], mx.int32)

    monkeypatch.setenv("LAMQ_M5_FAST_MIXED", "0")
    ref_r = mk.mixed_moe(x, (slab, blocks, rates_arr), ids, books, inter)
    monkeypatch.setenv("LAMQ_M5_FAST_MIXED", "1")
    fast_r = mk.mixed_moe(x, (slab, blocks, rates_arr), ids, books, inter)

    r_blocks = blocks[ids]
    r_rates = rates_arr[ids.reshape(-1)]
    fast_s = mk.mixed_moe(x, (slab, r_blocks, r_rates), None, books, inter)
    mx.eval(ref_r, fast_r, fast_s)

    assert _cosine(fast_r, ref_r) > 0.9998
    assert float(mx.max(mx.abs(fast_r.astype(mx.float32) - fast_s.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("t", [1, 2, 3, 4, 5, 6, 7, 8])
def test_tgx_lm6_f32_bit_exact(t, monkeypatch):
    """Threadgroup-staged FP32 lm6 GEMV matches legacy nano_lm6_gemv bit-for-bit across T=1..8."""
    rng = np.random.default_rng(200 + t)
    rows, n = 1029, 1024  # non-multiple-of-32 rows + n % 512 == 0
    table = mx.array(np.linspace(-2.5, 2.5, 64, dtype=np.float16))
    codes = mx.array(rng.integers(0, 256, (rows, n * 6 // 8), dtype=np.uint8))
    scales = mx.array(rng.uniform(0.01, 0.05, (rows,)).astype(np.float16))
    p = {"rate": "lm6", "shape": [rows, n], "seed": 42, "codes": codes, "scales": scales}
    x = mx.array(rng.standard_normal((1, t, n)).astype(np.float32))
    mx.eval(table, codes, scales, x)

    monkeypatch.setenv("LAMQ_M5_FAST_LM_HEAD", "0")
    ref = mk.dense(x, p, table)
    monkeypatch.setenv("LAMQ_M5_FAST_LM_HEAD", "1")
    got = mk.dense(x, p, table)
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(got - ref)).item()) == 0.0


@pytest.mark.parametrize("rate", ["rtr2", "rtr2p5", "rtr3"])
@pytest.mark.parametrize("t", [1, 4, 8])
def test_uniform_moe_fast_half4_resident_and_streaming(rate, t, monkeypatch):
    """Uniform half4 MoE decode (with paired LUT on rtr2 W1+W2) matches reference on resident and offset slabs."""
    rng = np.random.default_rng(300 + t)
    latent, inter, n_exp, top_k = 768, 4096, 12, 10
    table = mx.array(np.linspace(-0.5, 0.5, 4096, dtype=np.float16))
    pairs = mk.paired_table(rate, table)
    nb = mk.expert_bytes(latent, inter, rate)
    w1c = inter * mk._row_bytes(rate, latent)
    w1e = mk._matrix_bytes(rate, inter, latent)
    w2c = latent * mk._row_bytes(rate, inter)
    raw = rng.integers(0, 256, size=(n_exp, nb), dtype=np.uint8)
    raw[:, w1c : w1c + inter * 2] = np.full((n_exp, inter), 0.05, dtype="<f2").view(np.uint8)
    raw[:, w1e + w2c : w1e + w2c + latent * 2] = np.full((n_exp, latent), 0.05, dtype="<f2").view(np.uint8)
    bank = mx.array(raw.view(np.uint32))
    x = mx.array(rng.normal(0, 0.5, (1, t, latent)).astype(np.float32), dtype=mx.bfloat16)
    ids = mx.array([[[(ti * 3 + e) % n_exp for e in range(top_k)] for ti in range(t)]], mx.uint32)

    monkeypatch.setenv("LAMQ_M5_FAST_MIXED", "0")
    ref_r = mk.moe(x, bank, ids, rate, table, inter, pairs=pairs)
    monkeypatch.setenv("LAMQ_M5_FAST_MIXED", "1")
    fast_r = mk.moe(x, bank, ids, rate, table, inter, pairs=pairs)

    slab = bank.reshape(-1)
    offsets_u64 = ids.astype(mx.uint64) * (nb // 4)
    fast_s = mk.moe(x, slab, offsets_u64, rate, table, inter, pairs=pairs, offsets=True)
    mx.eval(ref_r, fast_r, fast_s)

    assert _cosine(fast_r, ref_r) > 0.9998
    assert float(mx.max(mx.abs(fast_r.astype(mx.float32) - fast_s.astype(mx.float32))).item()) == 0.0


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU required")
def test_quant_hadamard4096_f16_parity():
    """Verify 1-barrier vectorised quant_hadamard4096_f16 matches pure-MLX reference."""
    rng = np.random.default_rng(77)
    x_np = rng.standard_normal((12, 4096)).astype(np.float32)
    x_np[0::2] = np.maximum(x_np[0::2], 0.0) ** 2  # sparse ReLU2 distribution
    x_np[1, :512] = 0.0  # all-zero E4M3 blocks
    x = mx.array(x_np, dtype=mx.bfloat16)
    signs = mk._signs(4096, 0)
    got = mpp.quant_hadamard4096_f16(x, signs)
    ref = mk._inputs(x, "rtr2", True, False).astype(mx.float16)
    mx.eval(got, ref)
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    assert float(mx.max(diff).item()) <= 1e-2
    assert _cosine(got, ref) > 0.999999


@pytest.mark.skipif(not _has_mpp(), reason="Apple M5/M6 MPP required")
@pytest.mark.parametrize("hits", [128, 192, 256])
def test_mpp_moe_wide_tiles_parity(monkeypatch, hits):
    """Verify asymmetric M6 NAX MoE prefill tiles match baseline 64x64 tiles for W1 and W2."""
    bank, table = _make_expert_bank("mixed", 4, dim=768, inter=4096, seed=13 + hits)
    refs = mx.arange(4, dtype=mx.uint32)
    rng = np.random.default_rng(100 + hits)
    z1 = mx.array((rng.standard_normal((4, hits, 768)) * 0.2).astype(np.float16))
    z2 = mx.array((rng.standard_normal((4, hits, 4096)) * 0.2).astype(np.float16))
    args = [*bank, mk.mixed_shifts(), refs]
    book = table.astype(mx.float16)

    for down, z, rows, n in ((False, z1, 4096, 768), (True, z2, 768, 4096)):
        monkeypatch.setenv("LAMQ_M5_MOE_WIDE_TILES", "0")
        ref = mpp.mpp_moe_projection(z, args, book, "mixed", down, rows, n, True)
        monkeypatch.setenv("LAMQ_M5_MOE_WIDE_TILES", "1")
        wide = mpp.mpp_moe_projection(z, args, book, "mixed", down, rows, n, True)
        mx.eval(ref, wide)
        assert _cosine(wide, ref) > 0.99999
        assert float(mx.max(mx.abs(wide.astype(mx.float32) - ref.astype(mx.float32))).item()) <= 1e-2


def test_no_legacy_or_torch_imports():
    """Confirm mistral5 kernels load zero PyTorch or legacy modules in a fresh interpreter."""
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, runtime_mlx.mistral5, runtime_mlx.mistral5.metal_kernels, "
                "runtime_mlx.mistral5.mpp_kernels, runtime_mlx.mistral5.model, "
                "runtime_mlx.mistral5.repack, runtime_mlx.mistral5.speculative, "
                "runtime_mlx.mistral5.prompt_cache; "
                "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('torch.', 'runtime_mlx.legacy', 'runtime_mlx.qwen4'))]; "
                "assert not bad, f'unexpected imports: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
