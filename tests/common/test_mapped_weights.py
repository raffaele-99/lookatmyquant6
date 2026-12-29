"""Lifetime tests for the read-only Metal weight bridge."""
from __future__ import annotations

import gc
import mmap

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.native_metal import loader


@pytest.mark.skipif(not hasattr(mx, "from_dlpack"), reason="requires DLPack imports")
def test_readonly_weights_survive_lazy_mlx_evaluation(tmp_path, monkeypatch):
    path = tmp_path / "weights.bin"
    raw = np.arange(8192, dtype=np.uint32)
    path.write_bytes(raw.tobytes())
    invalidated = []

    def record(mapping, address):
        assert not mapping.closed
        invalidated.append(address)

    monkeypatch.setattr(loader, "_invalidate_mapping", record)
    with path.open("rb") as fh:
        data = loader.map_readonly_weights(fh.fileno(), raw.nbytes)
    assert not data.flags.writeable
    assert isinstance(data.base.obj, mmap.mmap)
    address = data.ctypes.data
    view = mx.from_dlpack(data[8:].view(np.uint32), copy=False)
    assert loader.mx_ptr_view(view).ptr == address + 8
    result = view + 1
    del data, view
    gc.collect()
    assert not invalidated
    np.testing.assert_array_equal(np.asarray(result), raw[2:] + 1)
    mx.synchronize()
    gc.collect()
    assert invalidated == [address]
    assert path.read_bytes() == raw.tobytes()
