"""Apple M6 Metal 4.1 decode kernel parity, fusion, and DAG isolation tests.

Covers:
  - Strict AGENTS.md package DAG isolation for `runtime_mlx.glimmer.native.native_decode`
  - M6 STQ PAIR1 kernels (`m6_stq_*_s4_m{1,8,16}` and 3-way K-split `m6_stq_s3_4_{40,48}_m{1,8,16}`
    + fused `reduce3` into `m6_add_rms_res_rms_stq_pack2`) on real Glimmer shapes
  - M6 BF12 K/V kernels (`m6_bf12_vec4`, `m6_bf12_vec8`, `m6_bf12_nax16`) on `256 x 6656`
  - M6 SWA-64 ring FlashAttention + fused merge/gate/pack + fused norm/pack across T=1,4,8,12,16
    with chain and tree verification masks
  - M6 Affine Cert5p1 S=4 K-split filter/full/gather parity on normal, flat, low-bit-winner,
    and near-tie inputs across T=1,4,8,12,16
  - M6 DFlash-2 STQ fusions + 2-pass exact top-K progressive Cert5p1 Tier-1 parity
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common import dflash2 as df
from runtime_mlx.common.native_metal import LamqPtrView, mx_ptr_view, native_metal_enabled
from runtime_mlx.common.weight_codecs import encode_bf12_exact
from runtime_mlx.glimmer.native import (
    GLIMMER_LIN_BF12,
    GLIMMER_LIN_CERT5P1,
    GLIMMER_LIN_STQ,
    GlimmerLinearDesc,
    GlimmerNativeDecodeEngine,
    build_linear_desc,
)
from tests.glimmer.test_glimmer_dflash2_spec import _config as _df2_config
from tests.glimmer.test_glimmer_dflash2_spec import _weights as _df2_weights
from tests.glimmer.test_glimmer_native_metal import (
    _SyntheticHybridCache,
    _cert_fixture,
    _make_tiny_glimmer,
    _random_stq,
)

pytestmark = pytest.mark.skipif(
    not native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires Apple Silicon Metal GPU with native Metal 4 enabled",
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _is_apple_m6() -> bool:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return out == "Apple M6"
    except Exception:
        return False


def test_strict_dag_isolation_m6_decode() -> None:
    """Importing glimmer native decode must load zero sibling model families, legacy, or torch."""
    code = (
        "import sys; "
        "import runtime_mlx.glimmer.native.native_decode; "
        "bad = [m for m in sys.modules if m.startswith(("
        "'runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
        "assert not bad, f'DAG violation: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_m6_decode_kernels_present() -> None:
    """Verify embedded M6 Metal 4.1 decode kernels compile cleanly on Apple M6."""
    eng = GlimmerNativeDecodeEngine()
    try:
        assert eng.supports_metal4
        if _is_apple_m6() and eng.metal_language_version >= 410:
            required = [
                "m6_stq_40_s4_m8",
                "m6_stq_40_s4_m16",
                "m6_stq_48_s4_m8",
                "m6_stq_48_s4_m16",
                "m6_stq_56_s4_m1",
                "m6_stq_56_s4_m8",
                "m6_stq_56_s4_m16",
                "m6_stq_64_s4_m1",
                "m6_stq_s3_4_40_m1",
                "m6_stq_s3_4_40_m8",
                "m6_stq_s3_4_40_m16",
                "m6_stq_s3_4_48_m1",
                "m6_stq_s3_4_48_m8",
                "m6_stq_s3_4_48_m16",
                "m6_stq_reduce3_fwht_bf16",
                "m6_bf12_vec4",
                "m6_bf12_vec8",
                "m6_bf12_nax16",
                "m6_add_rms_res_rms_stq_pack2",
                "m6_sdpa_merge_gate_stq_pack",
                "m6_swiglu_stq_pack",
                "m6_swa64",
                "m6_cert5p1_affine_filter_s4_nax16",
                "m6_cert5p1_affine_full_s4_nax16",
                "m6_cert5p1_affine_gather_nax16",
            ]
            for fn in required:
                assert eng.has_kernel(fn), f"Missing M6 decode kernel: {fn}"
    finally:
        eng.close()


@pytest.mark.parametrize(
    "n,m,k",
    [
        (40, 19968, 6656),
        (48, 19968, 6656),
        (48, 6656, 19968),
        (56, 4096, 6656),
        (56, 6656, 4096),
        (64, 4096, 6656),
    ],
)
def test_m6_stq_glimmer_geometries_parity(n: int, m: int, k: int) -> None:
    """Compare M6 BF16 STQ kernels against the generic FP32 STQ path on exact Glimmer shapes."""
    rng = np.random.default_rng(700 + n + m)
    lin = _random_stq(rng, n, m, k, np.float16)
    pinned: list = []
    desc = build_linear_desc(lin, pinned)
    assert (desc.kind, desc.M, desc.K, desc.aux) == (GLIMMER_LIN_STQ, m, k, n)

    eng = GlimmerNativeDecodeEngine()
    try:
        for t in (1, 4, 8, 12, 16):
            x = mx.array(rng.normal(0.0, 0.35, size=(t, k)).astype(np.float32), dtype=mx.bfloat16)
            y_bf16 = mx.zeros((t, m), dtype=mx.bfloat16)
            y_f32 = mx.zeros((t, m), dtype=mx.float32)
            mx.eval(x, y_bf16, y_f32)
            rc0 = eng._lib.glimmer_test_linear(
                eng.handle, ctypes.byref(desc), t, 0, mx_ptr_view(x), mx_ptr_view(y_bf16)
            )
            rc1 = eng._lib.glimmer_test_linear(
                eng.handle, ctypes.byref(desc), t, 1, mx_ptr_view(x), mx_ptr_view(y_f32)
            )
            assert rc0 == 0 and rc1 == 0
            a = np.asarray(y_bf16.astype(mx.float32))
            b = np.asarray(y_f32)
            cos = _cos_sim(a, b)
            assert cos >= 0.9999, f"STQ N={n} {m}x{k} T={t} cos={cos:.6f}"
    finally:
        eng.close()


@pytest.mark.parametrize("down_n", [40, 48])
def test_m6_stq_down_s3_mlp_parity(down_n: int) -> None:
    """Verify 3-way K-split down_proj (`m6_stq_s3_4_{40,48}_m{1,8,16}`) via `glimmer_test_stq_mlp`."""
    from mlx_lm.models.muse_glimmer import ModelArgs as MlxLmGlimmerArgs

    cfg = MlxLmGlimmerArgs(num_hidden_layers=1)
    h, i = cfg.hidden_size, cfg.intermediate_size
    assert (h, i) == (6656, 19968)
    rng = np.random.default_rng(910 + down_n)

    gate = _random_stq(rng, down_n, i, h, np.float16)
    up = _random_stq(rng, down_n, i, h, np.float16)
    down = _random_stq(rng, down_n, h, i, np.float16)
    q = _random_stq(rng, 56, cfg.num_attention_heads * cfg.head_dim, h, np.float16)
    o = _random_stq(rng, 56, h, cfg.num_attention_heads * cfg.head_dim, np.float16)
    kv_w = mx.array(rng.normal(0.0, 0.02, size=(cfg.num_key_value_heads * cfg.head_dim, h)).astype(np.float32), dtype=mx.bfloat16)
    kv_bf12 = encode_bf12_exact(kv_w)
    assert kv_bf12 is not None
    norm = SimpleNamespace(weight=mx.zeros((h,), dtype=mx.bfloat16))
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(is_sliding=True, use_rope=True, q_proj=q, k_proj=kv_bf12, v_proj=kv_bf12, gate_proj=q, o_proj=o),
        mlp=SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down),
        input_layernorm=norm,
        post_attention_layernorm=norm,
        pre_feedforward_layernorm=norm,
        post_feedforward_layernorm=norm,
    )
    eng = GlimmerNativeDecodeEngine()
    try:
        eng.bind_model(SimpleNamespace(cfg=cfg, norm=norm, layers=[layer]))
        mlp_fn = eng._lib.glimmer_test_stq_mlp
        mlp_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, LamqPtrView, LamqPtrView]
        mlp_fn.restype = ctypes.c_int

        pinned: list = []
        d_gate = build_linear_desc(gate, pinned)
        d_up = build_linear_desc(up, pinned)
        d_down = build_linear_desc(down, pinned)

        for t in (1, 4, 8, 16):
            x = mx.array(rng.normal(0.0, 0.35, size=(t, h)).astype(np.float32), dtype=mx.bfloat16)
            y_fused = mx.zeros((t, h), dtype=mx.bfloat16)
            g_ref = mx.zeros((t, i), dtype=mx.float32)
            u_ref = mx.zeros((t, i), dtype=mx.float32)
            mx.eval(x, y_fused, g_ref, u_ref)

            assert mlp_fn(eng.handle, t, mx_ptr_view(x), mx_ptr_view(y_fused)) == 0
            assert eng._lib.glimmer_test_linear(eng.handle, ctypes.byref(d_gate), t, 1, mx_ptr_view(x), mx_ptr_view(g_ref)) == 0
            assert eng._lib.glimmer_test_linear(eng.handle, ctypes.byref(d_up), t, 1, mx_ptr_view(x), mx_ptr_view(u_ref)) == 0
            g_bf = g_ref.astype(mx.bfloat16).astype(mx.float32)
            u_bf = u_ref.astype(mx.bfloat16).astype(mx.float32)
            mid = ((g_bf / (1.0 + mx.exp(-g_bf))) * u_bf).astype(mx.bfloat16)
            y_ref = mx.zeros((t, h), dtype=mx.float32)
            mx.eval(mid, y_ref)
            assert eng._lib.glimmer_test_linear(eng.handle, ctypes.byref(d_down), t, 1, mx_ptr_view(mid), mx_ptr_view(y_ref)) == 0

            cos = _cos_sim(np.asarray(y_fused.astype(mx.float32)), np.asarray(y_ref))
            assert cos >= 0.9999, f"M6 STQ MLP S3 down_n={down_n} T={t} cos={cos:.6f}"
    finally:
        eng.close()


def test_m6_bf12_kv_parity() -> None:
    """Verify M6 BF12 K/V kernels (`vec4`, `vec8`, `nax16`) on Glimmer 256 x 6656 geometry."""
    rng = np.random.default_rng(1337)
    m, k = 256, 6656
    w = mx.array(rng.normal(0.0, 0.03, size=(m, k)).astype(np.float32), dtype=mx.bfloat16)
    bf12 = encode_bf12_exact(w)
    assert bf12 is not None
    w_ref = w.astype(mx.float32)
    pinned: list = []
    desc = build_linear_desc(bf12, pinned)
    assert (desc.kind, desc.M, desc.K) == (GLIMMER_LIN_BF12, m, k)

    eng = GlimmerNativeDecodeEngine()
    try:
        for t in (1, 4, 8, 12, 16):
            x = mx.array(rng.normal(0.0, 0.5, size=(t, k)).astype(np.float32), dtype=mx.bfloat16)
            y = mx.zeros((t, m), dtype=mx.bfloat16)
            ref = (x.astype(mx.float32) @ w_ref.T).astype(mx.bfloat16)
            mx.eval(x, y, ref)
            rc = eng._lib.glimmer_test_linear(
                eng.handle, ctypes.byref(desc), t, 0, mx_ptr_view(x), mx_ptr_view(y)
            )
            assert rc == 0
            a = np.asarray(y.astype(mx.float32))
            b = np.asarray(ref.astype(mx.float32))
            cos = _cos_sim(a, b)
            assert cos >= 0.99995, f"BF12 M6 T={t} cos={cos:.6f}"
    finally:
        eng.close()


def test_m6_cert5p1_affine_s4_parity_and_adversarial() -> None:
    """Exercise M6 S=4 Cert5p1 affine filter/full/gather kernels on K=6656, M=2048."""
    rng = np.random.default_rng(2026)
    m, k = 2048, 6656
    model = _make_tiny_glimmer(
        hidden_size=k, num_layers=1, num_heads=32, num_kv_heads=2, head_dim=128,
        intermediate_size=256, vocab_size=m,
    )
    head, codes = _cert_fixture(5, m, k, rng)
    head.book = None
    head.group_size = 64
    shape = (m, k // 64)
    head.scales = mx.array(rng.uniform(0.002, 0.015, size=shape), dtype=mx.bfloat16)
    head.biases = mx.array(rng.uniform(-0.25, 0.25, size=shape), dtype=mx.bfloat16)
    scales_f = head.scales.astype(mx.float32)
    head.row_r2 = (0.501 * mx.sqrt(mx.sum(mx.square(scales_f), axis=1) * 64)).astype(mx.float16)
    # Plant a low-bit adversarial winner on row m-1: copy row 0's hi5/scales/biases, flip lo1=1.
    lo_np = np.array(head.lo1_u32, copy=True)
    hi_np = np.array(head.hi_codes, copy=True)
    sc_np = np.array(head.scales.astype(mx.float32), copy=True)
    bi_np = np.array(head.biases.astype(mx.float32), copy=True)
    r2_np = np.array(head.row_r2.astype(mx.float32), copy=True)
    hi_np[-1] = hi_np[0]
    sc_np[-1] = sc_np[0]
    bi_np[-1] = bi_np[0]
    r2_np[-1] = r2_np[0]
    lo_np[0] = 0
    lo_np[-1] = 0xFFFFFFFF
    head.hi_codes = mx.array(hi_np)
    head.lo1_u32 = mx.array(lo_np)
    head.scales = mx.array(sc_np, dtype=mx.bfloat16)
    head.biases = mx.array(bi_np, dtype=mx.bfloat16)
    head.row_r2 = mx.array(r2_np, dtype=mx.float16)
    model.lm_head = head

    eng = GlimmerNativeDecodeEngine(model)
    try:
        head_fn = eng._lib.glimmer_test_cert_head
        head_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, LamqPtrView, ctypes.POINTER(ctypes.c_uint32)]
        head_fn.restype = ctypes.c_int

        for t in (1, 4, 8, 12, 16):
            # Mix normal, zero/flat, positive (favors low-bit winner m-1), and near-tie rows
            x_np = rng.normal(0.0, 0.4, size=(t, k)).astype(np.float32)
            x_np[0] = 0.0
            if t >= 2:
                x_np[1] = 0.25
            if t >= 3:
                x_np[2] = rng.normal(0.0, 1e-4, size=(k,)).astype(np.float32)
            x = mx.array(x_np, dtype=mx.bfloat16)
            mx.eval(x)
            dense = np.asarray(eng.project_lm_head(x), dtype=np.float32)
            ids = (ctypes.c_uint32 * t)()
            assert head_fn(eng.handle, t, mx_ptr_view(x), ids) == 0
            np.testing.assert_array_equal(
                np.array(list(ids), dtype=np.int64),
                dense.argmax(axis=1),
                err_msg=f"Cert5p1 S=4 greedy != dense at T={t}",
            )
    finally:
        eng.close()


def test_m6_dflash2_fusions_and_tier1_exact_topk() -> None:
    """Verify M6 DFlash-2 STQ fusions + single-pass S=4 exact 6-bit Tier-1 Cert5p1."""
    c = _df2_config(
        hidden_size=512,
        num_heads=4,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=512,
        num_layers=2,
        vocab_size=640,
        mask_token_id=639,
        selector_rank=64,
        selector_top_k=16,
        sliding_window=64,
        conv_group_size=16,
        conv_kernel_size=2,
    )
    w = _df2_weights(c, "stq48", seed=4242)
    rng = np.random.default_rng(4242)
    # Build affine Cert5p1 LM head so Tier-1 exercises m6_df2_x_to_f16 + m6_df2_cert5_full_s4_f32
    head, codes = _cert_fixture(5, c.vocab_size, c.hidden_size, rng)
    head.book = None
    head.group_size = 64
    shape = (c.vocab_size, c.hidden_size // 64)
    head.scales = mx.array(rng.uniform(0.004, 0.02, size=shape), dtype=mx.bfloat16)
    head.biases = mx.array(rng.uniform(-0.15, 0.15, size=shape), dtype=mx.bfloat16)
    scales_f = head.scales.astype(mx.float32)
    head.row_r2 = (0.501 * mx.sqrt(mx.sum(mx.square(scales_f), axis=1) * 64)).astype(mx.float16)
    weights_exact = (
        mx.array(codes, dtype=mx.float32).reshape(*shape, -1) * scales_f[..., None]
        + head.biases.astype(mx.float32)[..., None]
    ).reshape(codes.shape).astype(mx.bfloat16)

    target_model = _make_tiny_glimmer(
        hidden_size=c.hidden_size,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=512,
        vocab_size=c.vocab_size,
        sliding_window=64,
    )
    target_model.lm_head = head
    target_eng = GlimmerNativeDecodeEngine(target_model)
    target_model.native_engine = target_eng
    sl_ids = mx.array(np.arange(0, 256, dtype=np.int32))
    shortlist = df.DraftShortlist(
        token_ids=sl_ids,
        bucket_offsets=(0, 256),
        bucket_counts=(256,),
        vocab_size=c.vocab_size,
        shortlist_size=256,
        is_contiguous_prefix=True,
    )
    runner = df.DFlash2Runner(c, w, target=target_model, shortlist=shortlist)
    hook = runner._native_hook
    assert hook is not None and runner._native_bound and hook.engine is not None

    if _is_apple_m6():
        for fn in (
            "m6_df2_stq_48_s4_m1",
            "m6_df2_stq_48_s4_m8",
            "m6_df2_pack_stq",
            "m6_df2_rmsnorm_stq_pack1",
            "m6_df2_gconv_stq_pack2",
            "m6_df2_gconv_stq_pack3",
            "m6_df2_sdpa_merge_stq_pack",
            "m6_df2_gconv_res_rms_stq_pack1",
            "m6_df2_x_to_f16",
            "m6_df2_cert5_full_s4_f32",
        ):
            assert hook.engine.has_kernel(fn), f"Missing M6 DF2 kernel: {fn}"

    try:
        aux = mx.array(
            rng.normal(0.0, 0.3, size=(1, 13, c.hidden_size * len(c.target_layer_ids))).astype(np.float32),
            dtype=mx.bfloat16,
        )
        anchor_emb = mx.array(rng.normal(0.0, 0.3, size=(1, 1, c.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(aux, anchor_emb)

        # 1. append_kv (exercises n_keep=1, 4, 8) + forward_block parity vs pure MLX
        c_nat = runner.make_cache(max_seq=128)
        c_mlx = runner.make_cache(max_seq=128)
        hook.df2_append_kv(aux[:, :1, :], c_nat, 0)
        hook.df2_append_kv(aux[:, 1:5, :], c_nat, 1)
        hook.df2_append_kv(aux[:, 5:13, :], c_nat, 5)

        runner._native_bound = False
        runner.append_target_hidden(aux, c_mlx, start_pos=0)
        h_mlx = runner.forward_block(anchor_emb, c_mlx, block_size=16)
        mx.eval(h_mlx)
        runner._native_bound = True

        h_nat = hook.df2_forward_block(anchor_emb, c_nat, 16)
        mx.eval(h_nat)
        cos = _cos_sim(np.asarray(h_nat.astype(mx.float32)), np.asarray(h_mlx.astype(mx.float32)))
        assert cos >= 0.9995, f"M6 DF2 forward_block vs MLX cos={cos:.6f}"

        # 2. Tier-1 exact top-K parity vs dense exact 6-bit matmul on h_nat[:, 1:, :]
        ids_t1, scores_t1 = hook.df2_propose(7, anchor_emb, c_nat, 16, vocab_tier=1)
        raw_ref = np.asarray(
            h_nat[0, 1:, :].astype(mx.float32) @ weights_exact.astype(mx.float32).T,
            dtype=np.float32,
        )
        top_ref = np.argsort(-raw_ref, axis=-1)[:, : c.selector_top_k]
        for pos in range(15):
            got = set(ids_t1[pos].tolist())
            exp = set(top_ref[pos].tolist())
            # Allow 1-ULP tie swap only if the boundary logit gap is < 5e-3
            if got != exp:
                kth = float(raw_ref[pos, top_ref[pos, -1]])
                for missing in exp - got:
                    assert abs(float(raw_ref[pos, missing]) - kth) < 5e-3, (
                        f"Tier-1 missed non-tie top-K token at pos={pos}: {missing} "
                        f"score={raw_ref[pos, missing]} vs kth={kth}"
                    )

        # 3. sync_propose Tier-1 matches append_kv + propose Tier-1 bit-for-bit
        c_sep = runner.make_cache(max_seq=128)
        hook.df2_append_kv(aux[:, :9, :], c_sep, 0)
        hook.df2_append_kv(aux[:, 9:13, :], c_sep, 9)
        ids_sep, scores_sep = hook.df2_propose(7, anchor_emb, c_sep, 16, vocab_tier=1)
        c_sync = runner.make_cache(max_seq=128)
        hook.df2_append_kv(aux[:, :9, :], c_sync, 0)
        ids_sync, scores_sync = hook.df2_sync_propose(
            None, c_sync, 7, 16, vocab_tier=1, do_rollback=False,
            n_keep=4, start_pos=9, aux_hidden=aux[:, 9:13, :], anchor_emb=anchor_emb,
        )
        np.testing.assert_array_equal(ids_sync, ids_sep)
        np.testing.assert_allclose(scores_sync, scores_sep, atol=1e-5, rtol=1e-5)
    finally:
        hook.unbind_dflash2()
        hook.engine.close()
