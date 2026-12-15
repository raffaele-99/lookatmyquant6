"""Unit tests for Qwen4 output-space abliteration overlay."""
from __future__ import annotations

import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.qwen4.model import Qwen4MLXModel
from runtime_mlx.qwen4.prompt_cache import _qwen4_disk_fingerprint
from runtime_mlx.service import ServiceConfig, build_serve_argv


def test_output_projection_matches_weight_space_abliteration() -> None:
    rng = np.random.default_rng(7)
    H, D = 64, 32
    W = rng.standard_normal((H, D)).astype(np.float32)
    x = rng.standard_normal((1, 5, D)).astype(np.float32)
    r = rng.standard_normal((H,)).astype(np.float32)
    r /= np.linalg.norm(r)
    alpha = 0.85

    # Weight-space orthogonalisation: W' = (I - alpha * r r^T) W
    W_ablit = W - alpha * np.outer(r, r @ W)
    y_weight = x @ W_ablit.T

    # Output-space overlay: y <- y - (y @ u) @ v
    y_base = mx.array(x @ W.T, dtype=mx.float32)
    u = mx.array(r.reshape(H, 1), dtype=mx.float32)
    v = mx.array((alpha * r).reshape(1, H), dtype=mx.float32)
    y_out = np.asarray(y_base - (y_base @ u) @ v)

    np.testing.assert_allclose(y_out, y_weight, rtol=5e-3, atol=5e-3)


def test_apply_abliteration_and_fingerprint(tmp_path: Path) -> None:
    H = 32
    ov = tmp_path / "ablit.safetensors"
    r = np.zeros((H,), dtype=np.float32)
    r[0] = 1.0
    mx.save_safetensors(
        str(ov),
        {
            "layer.0.a.u": mx.array(r.reshape(H, 1), dtype=mx.bfloat16),
            "layer.0.a.v": mx.array((0.5 * r).reshape(1, H), dtype=mx.bfloat16),
            "layer.1.m.u": mx.array(r.reshape(H, 1), dtype=mx.bfloat16),
            "layer.1.m.v": mx.array((0.8 * r).reshape(1, H), dtype=mx.bfloat16),
        },
    )

    dummy_dir = tmp_path / "pack"
    dummy_dir.mkdir()
    (dummy_dir / "manifest.json").write_text("{}")
    (dummy_dir / "config.json").write_text("{}")

    m = Qwen4MLXModel.__new__(Qwen4MLXModel)
    m.packed_dir = dummy_dir
    m.manifest = {}
    m.active_router_mode = None
    m.kv_mode = "q8_0"
    m.ple_dir = None
    m.ple_reader = None
    m._repack_config = (8, 6, 0)
    m._disk_fp_cache = {}
    m._prefix_identity = "base"
    m._abliterate_path = None
    m._abliterate_digest = None
    m.config = types.SimpleNamespace(hidden_size=H)
    m.layers = [
        types.SimpleNamespace(_ablit_a_u=None, _ablit_a_v=None, _ablit_m_u=None, _ablit_m_v=None)
        for _ in range(2)
    ]

    fp_base = _qwen4_disk_fingerprint(m)
    attached = m.apply_abliteration(ov)
    assert attached == 2
    assert m.layers[0]._ablit_a_u is not None and m.layers[0]._ablit_m_u is None
    assert m.layers[1]._ablit_m_u is not None and m.layers[1]._ablit_a_u is None
    fp_ablit = _qwen4_disk_fingerprint(m)
    assert fp_ablit != fp_base
    assert "ablit=" in m._prefix_identity

    assert m.apply_abliteration(None) == 0
    assert m.layers[0]._ablit_a_u is None
    assert _qwen4_disk_fingerprint(m) == fp_base


def test_apply_abliteration_rejects_bad_shape(tmp_path: Path) -> None:
    ov = tmp_path / "bad.safetensors"
    mx.save_safetensors(
        str(ov),
        {
            "layer.0.a.u": mx.zeros((16, 1), dtype=mx.bfloat16),
            "layer.0.a.v": mx.zeros((1, 16), dtype=mx.bfloat16),
        },
    )
    m = Qwen4MLXModel.__new__(Qwen4MLXModel)
    m._disk_fp_cache = {}
    m._prefix_identity = "base"
    m.config = types.SimpleNamespace(hidden_size=32)
    m.layers = [types.SimpleNamespace(_ablit_a_u=None, _ablit_a_v=None, _ablit_m_u=None, _ablit_m_v=None)]
    with pytest.raises(ValueError, match="Invalid abliteration shapes"):
        m.apply_abliteration(ov)


def test_service_config_abliterate_roundtrip() -> None:
    cfg = ServiceConfig.from_dict({"model": "test-model", "abliterate": "~/ov.safetensors"})
    assert cfg.abliterate == "~/ov.safetensors"
    argv = build_serve_argv(cfg)
    assert "--abliterate" in argv
    assert argv[argv.index("--abliterate") + 1].endswith("ov.safetensors")
