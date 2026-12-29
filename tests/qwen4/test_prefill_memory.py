"""Memory limits for automatic Qwen4 prefill scheduling."""
from dataclasses import replace

import mlx.core as mx
import pytest

from runtime_mlx.qwen4 import linear, ops
from runtime_mlx.qwen4.cache import Qwen4CacheMLX, Qwen4DrafterCacheMLX, _Qwen4RotaryMLX
from runtime_mlx.qwen4.codec import Qwen4Config
from runtime_mlx.qwen4.model import _prefill_ranges
from runtime_mlx.qwen4.mtp import Qwen4NativeMTPCacheMLX


def test_rotary_growth_preserves_values_and_stops_at_the_last_occupied_position():
    cfg = Qwen4Config()
    rope = _Qwen4RotaryMLX(cfg, cfg.rope_theta)
    for start, length, delta, capacity in (
        (0, 1, 0, 8192), (8188, 4, 0, 8192), (8190, 8, 0, 16384),
        (16372, 4, 8, 16384), (16382, 8, 1, 32768), (0, 7, 4, 32768),
    ):
        cos, sin = rope.angles(start, length, delta, None)
        pos = mx.arange(start + delta, start + delta + length, dtype=mx.float32)
        freqs = pos[:, None] * rope.inv_freq[None]
        ref = mx.concatenate([freqs, freqs], axis=-1)[None]
        assert mx.array_equal(cos, mx.cos(ref).astype(mx.bfloat16)).item()
        assert mx.array_equal(sin, mx.sin(ref).astype(mx.bfloat16)).item()
        assert rope._rope_len == capacity


@pytest.mark.parametrize(("mode", "row_bytes"), [("bf16", 2048), ("q8_0", 1152), ("q4_0", 640)])
def test_pending_cache_reservation(mode, row_bytes):
    cfg = Qwen4Config(layer_types=("linear_attention", "full_attention") * 2)
    cache = Qwen4CacheMLX(cfg, max_seq=1024, kv_mode=mode)
    layer_bytes = 1024 * (row_bytes + 64)
    assert cache.pending_kv_bytes(1024) == 2 * layer_bytes
    assert cache.pending_kv_bytes(1024, batch_size=2) == 4 * layer_bytes
    x = mx.zeros((1, 2, 8, 256), mx.bfloat16)
    for li in (1, 3):
        cache.append_kv(li, 0, x, x)
        cache.qsa_k_cmp[li] = mx.zeros((1, 256, 128), dtype=mx.bfloat16)
        stored = sum(getattr(cache, name)[li].nbytes for name in cache._kv_names if li in getattr(cache, name))
        assert stored + cache.qsa_k_cmp[li].nbytes == layer_bytes
    assert cache.pending_kv_bytes(1024) == 0
    assert cache.pending_kv_bytes(1025) == 2 * layer_bytes
    draft_default = Qwen4NativeMTPCacheMLX(replace(cfg, layer_types=("full_attention",)), max_seq=1024)
    assert draft_default.kv_mode == "q8_0"
    assert draft_default.pending_kv_bytes(1024) == 1024 * (1152 + 64 + 512)
    assert draft_default.pending_kv_bytes(1025) == 2048 * (1152 + 64 + 512)
    draft = Qwen4NativeMTPCacheMLX(replace(cfg, layer_types=("full_attention",)), max_seq=1024, kv_mode=mode)
    assert draft.pending_kv_bytes(1024) == 1024 * (row_bytes + 64 + 512)
    assert draft.pending_kv_bytes(1025) == 2048 * (row_bytes + 64 + 512)


def test_preallocated_drafter_counts_only_growth():
    cache = Qwen4DrafterCacheMLX(3, 2, 128, max_seq=1024)
    assert cache.pending_kv_bytes(1024) == 0
    assert cache.pending_kv_bytes(1025) == 1024 * 3 * 2 * 128 * 4
    assert cache.pending_kv_bytes(1024, batch_size=2) == 1024 * 3 * 2 * 128 * 4


def test_wide_chunks_keep_partial_blocks_and_the_attention_boundary():
    assert list(_prefill_ranges(595, 1024, 256, 2048)) == [(0, 512), (512, 595)]
    assert list(_prefill_ranges(2308, 1024, 256, 2037)) == [
        (0, 1024), (1024, 1792), (1792, 2304), (2304, 2308),
    ]
    assert list(_prefill_ranges(583, 512, 512, -1)) == [(0, 512), (512, 583)]
    assert list(_prefill_ranges(595, 1024, 1024, 2048)) == [(0, 595)]


def test_mapped_batches_pair_only_complete_sparse_chunks():
    ranges = list(_prefill_ranges(262080, 1024, 256, 2048, pair_sparse=True))
    assert ranges[:3] == [(0, 1024), (1024, 2048), (2048, 4096)]
    assert ranges[-3:] == [(260096, 261120), (261120, 261888), (261888, 262080)]
    assert all(b - a == 2048 for a, b in ranges[2:-3])
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert list(_prefill_ranges(4096, 1024, 256, 0, pair_sparse=True)) == [
        (0, 1024), (1024, 3072), (3072, 4096),
    ]


def test_staged_prefill_preserves_packed_kv_indexer_and_decode_capacity():
    from runtime_mlx.qwen4.model import _stage_prefill_kv

    cache = Qwen4CacheMLX(Qwen4Config(), max_seq=262609, kv_mode="q8_0")
    end, reserved = 262080, cache.cap
    _stage_prefill_kv(cache, 1024, end, reserved)
    assert cache.cap == 32768
    # One small head exercises the same six packed components without allocating a full context.
    rows = mx.arange(128).reshape(1, 1, 4, 32).astype(mx.bfloat16)
    cache.append_kv(0, 0, rows, -rows)
    cache.qsa_k_cmp[0] = mx.ones((1, cache.cap // 4, 2), dtype=mx.bfloat16)
    cache.materialize()
    reference = [mx.array(getattr(cache, key)[0][:, :, :4]) for key in cache._kv_names]
    mx.eval(reference)
    for pos in range(32768, end, 32768):
        cache.seen_tokens = pos
        _stage_prefill_kv(cache, pos + 2048, end, reserved)
        assert cache.cap == (pos + 32768 if pos + 32768 < end else reserved)
        assert cache.qsa_k_cmp[0].shape[1] == cache.cap // 4
        assert mx.all(cache.qsa_k_cmp[0][:, :8192] == 1).item()
        for key, expected in zip(cache._kv_names, reference, strict=True):
            assert mx.array_equal(getattr(cache, key)[0][:, :, :4], expected).item()
    assert cache.cap == reserved == 262612


def test_wide_prefill_keeps_router_and_hc_projection_rounding():
    rows = ops._projection_rows(linear.apple_silicon_memory_bytes())
    x = mx.random.normal((1024, 2048), dtype=mx.bfloat16)
    router = mx.random.normal((256, 2048))
    down = mx.quantize(mx.random.normal((260, 8192), dtype=mx.bfloat16), group_size=64, bits=8)
    up = mx.quantize(mx.random.normal((8192, 256), dtype=mx.bfloat16), group_size=64, bits=8)

    r_full = ops._moe_route_c(x, router, 8, 8, True)
    r_parts = [ops._moe_route_c(x[i:i + rows], router, 8, 8, True) for i in range(0, len(x), rows)]
    for full, split in zip(r_full, zip(*r_parts, strict=True), strict=True):
        assert mx.array_equal(full, mx.concatenate(split, axis=-2)).item()

    h = mx.tile(x[None], (1, 1, 4))
    hc_full = ops._hc_q_body_c(h, *down, *up, 256, 0.5, 4, 2048, 8)
    hc_parts = [ops._hc_q_body_c(h[:, i:i + rows], *down, *up, 256, 0.5, 4, 2048, 8) for i in range(0, len(x), rows)]
    for full, split in zip(hc_full, zip(*hc_parts, strict=True), strict=True):
        ref = mx.concatenate(split, axis=-2)
        assert float(mx.mean(mx.abs(full.astype(mx.float32) - ref.astype(mx.float32))).item()) < 1e-3


def test_compiled_hc_separates_wide_lookup_from_regular_eight_row_batches():
    h = mx.random.normal((1, 8, 2048), dtype=mx.bfloat16)
    down = mx.quantize(mx.random.normal((260, 2048), dtype=mx.bfloat16), group_size=64, bits=8)
    up = mx.quantize(mx.random.normal((2048, 256), dtype=mx.bfloat16), group_size=64, bits=8)

    def project(x, rows=0):
        return ops._hc_q_body_c(x, *down, *up, 256, 0.5, 4, 512, 8, rows)

    regular = project(h)
    parts = [project(h[:, :4]), project(h[:, 4:])]
    for full, split in zip(project(h, 4), zip(*parts, strict=True), strict=True):
        assert mx.array_equal(full, mx.concatenate(split, axis=1)).item()
    for first, last in zip(regular, project(h), strict=True):
        assert mx.array_equal(first, last).item()


def test_mpp_chunk_reserves_future_cache(monkeypatch):
    info = {"memory_size": 24 << 30, "max_recommended_working_set_size": 18 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14 << 30)
    monkeypatch.setattr(linear, "_has_mpp", lambda: True)
    assert linear.default_qwen4_prefill_chunk(pending_bytes=2 << 30) == 1024
    assert linear.default_qwen4_prefill_chunk(pending_bytes=(2 << 30) + 1) == 512
    assert linear.default_qwen4_prefill_chunk(pending_bytes=3 << 30) == 256
    assert linear.default_qwen4_prefill_chunk(split=True, pending_bytes=1536 << 20) == 1024
    assert linear.default_qwen4_prefill_chunk(split=True, pending_bytes=(1536 << 20) + 1) == 512
    assert linear.default_qwen4_prefill_chunk(split=True, pending_bytes=2305 << 20) == 256
    monkeypatch.setattr(linear, "_has_mpp", lambda: False)
    assert linear.default_qwen4_prefill_chunk() == 256
    assert linear.default_qwen4_prefill_chunk(split=True) == 256
    info["memory_size"] = 32 << 30
    assert linear.default_qwen4_prefill_chunk() == 512


def test_mapped_prefill_reserves_both_models_and_pending_cache(monkeypatch):
    from types import SimpleNamespace
    from runtime_mlx.qwen4 import model

    gib = 1 << 30
    working_set = 18 * gib
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": working_set})
    monkeypatch.setattr(mx, "get_active_memory", lambda: 2 * gib)
    monkeypatch.setattr(linear, "_has_mpp", lambda: True)
    monkeypatch.setattr(linear, "apple_silicon_memory_bytes", lambda: 24 * gib)
    target = SimpleNamespace(_mapped_expert_bytes=9 * gib, is_split=False)
    cache = SimpleNamespace(seen_tokens=0, pending_kv_bytes=lambda end, batch: 3 * gib)
    draft = SimpleNamespace(mapped_expert_bytes=gib // 2, pending_kv_bytes=lambda end, batch: gib // 2)
    chunk = model.Qwen4MLXModel.prefill_chunk_size
    assert chunk(target, cache, None, 262080) == 2048
    assert chunk(target, cache, draft, 262080) == 1024


def test_long_mapped_prefill_restores_allocator_limits(monkeypatch):
    from runtime_mlx.qwen4 import model

    gib = 1 << 30
    limits = {"cache": 2 * gib, "wired": 0}

    def set_limit(name, value):
        old, limits[name] = limits[name], value
        return old

    monkeypatch.setattr(model, "apple_silicon_memory_bytes", lambda: 24 * gib)
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": 18 * gib})
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: set_limit("cache", n))
    monkeypatch.setattr(mx, "set_wired_limit", lambda n: set_limit("wired", n))
    with pytest.raises(RuntimeError, match="cancel"):
        with model._prefill_buffers(262080, total_seq=262080, mapped_bytes=10 * gib):
            assert limits == {"cache": 128 << 20, "wired": 8 * gib}
            raise RuntimeError("cancel")
    assert limits == {"cache": 2 * gib, "wired": 0}


@pytest.mark.parametrize(("memory", "length", "previous", "expected"), [
    (24, 256, 2048, 512),
    (24, 1024, 128, 128),
    (24, 255, 2048, 2048),
    (32, 1024, 2048, 2048),
])
def test_prefill_buffer_limit_restored_on_error(monkeypatch, memory, length, previous, expected):
    from runtime_mlx.qwen4 import model

    limit = previous << 20

    def set_limit(value):
        nonlocal limit
        old, limit = limit, value
        return old

    monkeypatch.setattr(model, "apple_silicon_memory_bytes", lambda: memory << 30)
    monkeypatch.setattr(mx, "set_cache_limit", set_limit)
    with pytest.raises(RuntimeError, match="cancel"):
        with model._prefill_buffers(length):
            assert limit == expected << 20
            raise RuntimeError("cancel")
    assert limit == previous << 20


def test_long_context_decode_caps_and_restores_buffer_cache(monkeypatch):
    from types import SimpleNamespace
    from runtime_mlx.qwen4 import generate

    limit = 2048 << 20
    cleared = [0]

    def set_limit(value):
        nonlocal limit
        old, limit = limit, value
        return old

    class DummyCache:
        cap = 65536
        seen_tokens = 8
        prefill_chunk = 256

    class DummyModel:
        config = SimpleNamespace(eos_token_id=99, vocab_size=128)
        is_split = False

        def make_cache(self, max_seq=2048):
            return DummyCache()

        def prefill(self, *args, **kwargs):
            return mx.zeros((1, 1, 128), dtype=mx.float32), mx.zeros((1, 1, 16), dtype=mx.bfloat16)

        def __call__(self, *args, **kwargs):
            return mx.zeros((1, 1, 128), dtype=mx.float32)

    monkeypatch.setattr(generate, "apple_silicon_memory_bytes", lambda: 24 << 30)
    monkeypatch.setattr(mx, "set_cache_limit", set_limit)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 512 << 20)
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.__setitem__(0, cleared[0] + 1))

    seen_limits = []
    for _ in generate.stream_qwen4(DummyModel(), [1, 2, 3, 4], max_tokens=2, temp=0.0):
        seen_limits.append(limit)
    assert seen_limits == [256 << 20, 256 << 20]
    assert cleared[0] == 1
    assert limit == 2048 << 20
