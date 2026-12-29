"""Check safetensors layout decisions independently of the full model."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.qwen4 import mapped_moe


@pytest.fixture
def packed_layer(tmp_path):
    path = tmp_path / "layer_00_packed.safetensors"
    meta = {"experts": {
        "hidden_size": 256, "intermediate_size": 256,
        "gu_formats": ["rtr2"], "dn_formats": ["rtr3"],
    }}
    tensors = {
        "exp.gu.rtr2.codes": mx.arange(2 * 512 * 16).reshape(2, 512, 16),
        "exp.gu.rtr2.scales": mx.ones((2, 512), dtype=mx.float16),
        "exp.dn.rtr3.codes": mx.arange(2 * 256 * 24, dtype=mx.uint32).reshape(2, 256, 24),
        "exp.dn.rtr3.scales": mx.ones((2, 256), dtype=mx.float16),
        "exp.gu.rtr2.eids": mx.array([1, 0]),
        "lin.proj.dense": mx.arange(16, dtype=mx.bfloat16),
    }
    mx.save_safetensors(str(path), tensors)
    return path, meta, tensors


@pytest.mark.skipif(not hasattr(mx, "from_dlpack"), reason="requires DLPack imports")
def test_selective_load_keeps_only_expert_slabs_on_disk(packed_layer, monkeypatch):
    path, meta, tensors = packed_layer
    monkeypatch.setattr(mapped_moe, "_has_mpp", lambda: True)
    monkeypatch.setattr(mx, "load", lambda *_: pytest.fail("Loaded the entire layer into MLX"))
    dense, mapped = mapped_moe.load_layer_tensors(path, meta)
    assert set(dense) == {"lin.proj.dense", "exp.gu.rtr2.eids"}
    assert mapped.ranges.keys() == tensors.keys() - dense.keys()
    assert mapped.nbytes == sum(tensors[k].nbytes for k in mapped.ranges)
    for key, tensor in dense.items():
        assert tensor.dtype == tensors[key].dtype
        assert mx.array_equal(tensor, tensors[key]).item()
    for key, (lo, hi) in mapped.ranges.items():
        raw = mapped.span(lo, hi, np.uint8)
        assert not raw.flags.writeable
        np.testing.assert_array_equal(raw, np.asarray(tensors[key].view(mx.uint8)).ravel())
    mapped.close()
    with pytest.raises(RuntimeError, match="closed"):
        mapped.span(0, 8, np.uint8)


def test_mapped_loader_preserves_split_and_byte_packed_layers(packed_layer, monkeypatch):
    path, meta, tensors = packed_layer
    monkeypatch.setattr(mapped_moe, "_has_mpp", lambda: True)
    dense, mapped = mapped_moe.load_layer_tensors(path, dict(meta, is_split=True))
    assert mapped is None and dense.keys() == tensors.keys()
    key = "exp.gu.rtr2.codes"
    tensors[key] = tensors[key].view(mx.uint8)
    mx.save_safetensors(str(path), tensors)
    dense, mapped = mapped_moe.load_layer_tensors(path, meta)
    assert mapped is None and mx.array_equal(dense[key], tensors[key]).item()


def test_mapped_loader_falls_back_without_readonly_dlpack(packed_layer, monkeypatch):
    path, meta, tensors = packed_layer
    monkeypatch.setattr(mapped_moe, "_has_mpp", lambda: True)

    def reject_readonly(view, *, copy):
        assert not copy and not view.flags.writeable
        raise BufferError("Cannot export read-only array")

    monkeypatch.setattr(mx, "from_dlpack", reject_readonly, raising=False)
    resident, mapped = mapped_moe.load_layer_tensors(path, meta)
    assert mapped is None
    assert all(mx.array_equal(resident[key], tensor).item() for key, tensor in tensors.items())


@pytest.mark.skipif(not hasattr(mx, "from_dlpack"), reason="requires DLPack imports")
def test_mapped_loader_rejects_wrong_expert_stride(packed_layer, monkeypatch):
    path, meta, tensors = packed_layer
    monkeypatch.setattr(mapped_moe, "_has_mpp", lambda: True)
    tensors["exp.dn.rtr3.scales"] = mx.zeros((2, 255), dtype=mx.float16)
    mx.save_safetensors(str(path), tensors)
    with pytest.raises(ValueError, match=r"Invalid expert tensor exp\.dn\.rtr3\.scales"):
        mapped_moe.load_layer_tensors(path, meta)
