"""CPU checks for Mistral prefill budgeting and the handoff from native decode."""

import weakref
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from runtime_mlx.mistral5 import MAC_CACHE_BYTES, MIXED_RATES
from runtime_mlx.mistral5.cache import (
    Prefix,
    PromptCache,
    expert_window,
    prefill_buffer_limits,
    prefill_cache_capacity,
    prefill_wired_headroom_bytes,
    recommend_arena_bytes,
)

RAM = 24 << 30
WORKING_SET = 19_070_000_000


def test_raw_target_and_mtp_budget_includes_rounded_capacity_and_indexers():
    def total(length):
        cap = prefill_cache_capacity(length)
        kv = 2 * cap * (256 + 2)
        indexer = cap * (128 + 1)
        return recommend_arena_bytes(length, RAM, MAC_CACHE_BYTES) + 9 * (kv + indexer)

    assert prefill_cache_capacity(262144) == 266240
    assert prefill_cache_capacity(262144, live_window=16384) == 24576
    assert total(131072) == total(262144) == 5_234_650_240
    for length in (4096, 16384, 32768, 65536, 131072):
        assert recommend_arena_bytes(length, RAM, MAC_CACHE_BYTES) == MAC_CACHE_BYTES
    for length in (131073, 196608, 261888, 262143, 262145):
        assert total(length) <= total(131072)
    assert recommend_arena_bytes(262144, RAM, 3_000_000_000) == 3_000_000_000
    assert recommend_arena_bytes(262144, 64 << 30, MAC_CACHE_BYTES) == MAC_CACHE_BYTES
    assert recommend_arena_bytes(262144, RAM, MAC_CACHE_BYTES, kv_compressed="exact") > 3_689_127_040


def test_long_prefill_limits_apply_from_window_one():
    for end in range(16384, 262145, 16384):
        assert prefill_buffer_limits(end, 262144, RAM) == (64 << 20, 10, 2)
    assert prefill_buffer_limits(16384, 131072, RAM) == (256 << 20, 12, 10)
    assert prefill_buffer_limits(32768, 32768, RAM) == (256 << 20, 12, 10)
    assert prefill_buffer_limits(65536, 65536, RAM) == (128 << 20, 12, 6)
    assert prefill_buffer_limits(131072, 131072, RAM) == (128 << 20, 12, 4)
    assert prefill_buffer_limits(16384, 262144, 16 << 30) == (64 << 20, 2, 2)
    for length, ram, headroom in (
        (131072, RAM, 7_500_000_000),
        (262144, RAM, 9_070_000_000),
        (262144, 64 << 30, 2_800_000_000),
    ):
        assert prefill_wired_headroom_bytes(
            prompt_len=length, ram_bytes=ram, working_set_bytes=WORKING_SET
        ) == headroom


@pytest.fixture
def cpu_runtime(monkeypatch):
    """Run the production control flow on NumPy views. Never allocate model-sized arrays."""
    from runtime_mlx.common import metal_ops
    from runtime_mlx.common.native_metal import loader
    from runtime_mlx.mistral5 import model

    events = []
    mx = SimpleNamespace(
        gpu="gpu", default_device=lambda: "gpu",
        device_info=lambda: {"max_recommended_working_set_size": WORKING_SET},
        set_wired_limit=lambda limit: events.append(("wired", limit)) or 123,
        clear_cache=lambda: None, synchronize=lambda: events.append("sync"),
        uint32=np.uint32, array=np.array, concatenate=np.concatenate,
        empty=lambda shape, dtype: np.broadcast_to(dtype(0), shape),
        eval=lambda *args: None,
    )
    monkeypatch.setattr(model, "mx", mx)
    monkeypatch.setattr(loader, "mx", mx)
    monkeypatch.setattr(metal_ops, "apple_silicon_memory_bytes", lambda: RAM)
    for key in (
        "AUTO_ARENA", "EXPERT_WINDOW", "LIVE_KV_COMPRESS", "PEBBLE_PREFILL",
        "PREFILL_WIRED_MIN_SEQ", "PREFILL_BUFS",
    ):
        monkeypatch.delenv("LAMQ_M5_" + key, raising=False)

    def engine(name):
        return SimpleNamespace(
            suspend_residency=lambda: events.append(("suspend", name)),
            release_file_residency=lambda: events.append(("files", name)),
        )

    def run_pebble(t, state, *, on_readout_slab=None, **kwargs):
        events.append(("window", t))
        state.position += t
        rows = np.zeros((1, t, 1), np.float32)
        if on_readout_slab is not None:
            on_readout_slab(0, t, rows)
        return rows[:, -1:]

    def kv_step(emb, hidden, draft):
        assert emb.shape == hidden.shape
        draft.position += emb.shape[1]

    with ExitStack() as stack:
        runtime = object.__new__(model.M5RuntimeMLX)
        runtime.config = SimpleNamespace(max_position_embeddings=1 << 20)
        runtime.target = SimpleNamespace(_native_target=engine("target"), run_pebble=run_pebble)
        runtime.mtp = SimpleNamespace(_native_mtp=engine("mtp"), kv_only_step=kv_step)
        runtime.embed = lambda ids: np.asarray(ids)[..., None]
        runtime.cache = model._Arena(stack, MAC_CACHE_BYTES, None)
        runtime.cache._mmap_target_bytes = 4_980_000_000
        yield runtime, events


@pytest.mark.parametrize("n_rates", [4, 7])
def test_long_arena_rebind_and_short_context_restore(cpu_runtime, n_rates):
    from runtime_mlx.mistral5 import model
    from runtime_mlx.mistral5 import metal_kernels as metal

    runtime, events = cpu_runtime
    arena = runtime.cache
    sizes = [metal.expert_bytes(768, 4096, rate) for rate in MIXED_RATES[-n_rates:]]
    arena.reserve(sizes, 4096)
    old = weakref.ref(arena.slab)
    old_host = weakref.ref(arena.host)
    allocate = model.mx.empty

    def check_release(shape, dtype):
        assert old() is None and old_host() is None
        return allocate(shape, dtype)

    model.mx.empty = check_release
    initial = arena.slab.nbytes
    assert not arena.resize_for_context(131072)
    assert arena.resize_for_context(262144)
    assert old() is None
    assert 3_500_000_000 <= arena.slab.nbytes <= recommend_arena_bytes(262144, RAM, MAC_CACHE_BYTES)
    assert expert_window(512, arena, prompt_len=262144) == 16384
    assert not arena.resize_for_context(262144)
    assert arena.resize_for_context(16384)
    assert arena.slab.nbytes == initial
    assert events == ["sync", "sync"]


def test_resize_cannot_replace_a_borrowed_slab(cpu_runtime):
    runtime, _ = cpu_runtime
    arena = runtime.cache
    arena.reserve([1385984, 1582592, 1779200, 1975808], 4096)
    buffers, release = arena.borrow_prefill_bufs(32 << 20)
    assert arena._borrowed_bytes and len(buffers) == 2
    with pytest.raises(RuntimeError, match="borrowed"):
        arena.resize_for_context(262144)
    del buffers
    release()
    assert arena.resize_for_context(262144)


def test_stream_graph_uses_current_slab_as_an_input(cpu_runtime, monkeypatch):
    from runtime_mlx.mistral5 import model

    runtime, _ = cpu_runtime
    decoder = object.__new__(model._Decoder)
    decoder.c = SimpleNamespace(expert_hidden=4)
    decoder.bank = SimpleNamespace(cache=runtime.cache, mixed=True)
    decoder.books = decoder.mixed_pairs = decoder.mixed_fiber128 = None
    decoder.linear = decoder.norm = lambda x, *args: x
    decoder._combine = lambda streams, routed, shared, p: routed
    model.mx.compile = lambda fn: fn
    model.mx.sum = np.sum
    model.mx.float32 = np.float32
    monkeypatch.setattr(model.metal, "mixed_moe", lambda x, records, *a, **kw: records[0])
    *_, finish = decoder._stream_graph(0, "M", "E", model.ModelState())
    # The traced graph must use the supplied slab, even if no arena is bound.
    assert runtime.cache.slab is None
    x = np.ones((1, 1, 1), np.float32)
    for value in (1, 2):
        slab = np.full((1, 1, 1, 1), value, np.float32)
        result, _ = finish(x, x, x, x, (None, None), slab)
        assert result.item() == value
    # A mapped layer supplies its own gathered records.
    result, _ = finish(x, x, x, x, (slab, None, None), None)
    assert result.item() == 2


@pytest.mark.parametrize(
    ("length", "window"),
    [(4096, 4096), (16384, 16384), (32768, 32768), (65536, 32768), (131072, 16384)],
)
def test_short_prefill_keeps_warm_files_and_window(cpu_runtime, monkeypatch, length, window):
    from runtime_mlx.mistral5 import mpp_kernels

    monkeypatch.setattr(mpp_kernels, "mpp_enabled", lambda: True)
    runtime, events = cpu_runtime
    runtime.cache.reserve([1385984, 1582592, 1779200, 1975808], 4096)
    slab = runtime.cache.slab
    runtime.prefill_prompt(np.zeros(length, dtype=np.int32))
    assert runtime.cache.slab is slab
    assert events[:2] == [("suspend", "target"), ("suspend", "mtp")]
    assert not any(event[0] == "files" for event in events)
    assert events.count(("window", window)) == length // window
    wired = [value for kind, value in events if kind == "wired"]
    assert wired == ([WORKING_SET - 7_500_000_000, 123] if length >= 8192 else [])


def test_live_policy_preserves_native_256k_and_explicit_compression(cpu_runtime, monkeypatch):
    from runtime_mlx.mistral5.model import _resolve_live_idx_policy, _resolve_live_kv_policy

    monkeypatch.delenv("LAMQ_M5_LIVE_INDEXER", raising=False)
    assert _resolve_live_kv_policy(262144, None) == (False, "off")
    assert _resolve_live_kv_policy(327680, None) == (True, "exact")
    assert _resolve_live_kv_policy(393216, None) == (True, "e8_tight")
    monkeypatch.setenv("LAMQ_M5_LIVE_KV_COMPRESS", "exact")
    assert _resolve_live_kv_policy(262144, None) == (True, "exact")
    assert not _resolve_live_idx_policy(262144, True, "exact")
    assert _resolve_live_kv_policy(262144, PromptCache()) == (False, "off")


@pytest.mark.parametrize("entry", ["prefill", "prefill_prompt", "speculative"])
def test_long_prefill_handoff_and_exact_cache_hit(cpu_runtime, entry):
    from runtime_mlx.mistral5.speculative import _prefill_prompt_optimized

    runtime, events = cpu_runtime
    runtime.cache.reserve([1385984, 1582592, 1779200, 1975808], 4096)
    prompt = np.zeros(262144, dtype=np.int32)
    cache = PromptCache(max_entries=1, max_bytes=2 << 30)

    def run():
        if entry == "prefill_prompt":
            return runtime.prefill_prompt(prompt, prompt_cache=cache)
        return _prefill_prompt_optimized(runtime, prompt, use_mtp=True, prompt_cache=cache)

    if entry == "prefill":
        _, state = runtime.prefill(prompt, hidden_only=True, last_only=True)
    else:
        _, state, draft, cached = run()
        assert cached == 0
        assert draft.min_capacity == 266240 and draft.position == len(prompt) - 1
    assert state.position == len(prompt) and state.min_capacity == 266240
    assert not state.live_kv_enabled and not state.live_idx
    assert events == [
        ("suspend", "target"), ("suspend", "mtp"), ("files", "target"), ("files", "mtp"),
        "sync", ("wired", 10_000_000_000), *[("window", 16384)] * 16, ("wired", 123),
    ]
    if entry != "prefill":
        events.clear()
        _, hit, _, cached = run()
        assert cached == len(prompt) and hit.position == state.position and hit is not state
        assert events == []


def test_long_prefill_restores_limits_on_failure(cpu_runtime):
    from runtime_mlx.mistral5 import model

    runtime, events = cpu_runtime
    model.mx.set_cache_limit = lambda limit: events.append(("cache", limit)) or 321
    decoder = object.__new__(model._Decoder)
    decoder.c = SimpleNamespace(sharing=[], blocks=[])
    decoder.bank = SimpleNamespace(cache=runtime.cache, sizes={0: 16})
    runtime.cache.width = 1

    def fail(limit, *, n_bufs, allow_borrow, fallback_bufs):
        assert (limit, n_bufs, allow_borrow, fallback_bufs) == (32 << 20, 10, True, 2)
        raise MemoryError("staging")

    runtime.cache.borrow_prefill_bufs = fail
    runtime.target.run_pebble = decoder.run_pebble
    with pytest.raises(MemoryError, match="staging"):
        runtime.prefill_prompt(np.zeros(262144, dtype=np.int32))
    assert events[-3:] == [("cache", 64 << 20), ("cache", 321), ("wired", 123)]


@pytest.mark.parametrize("fail", [False, True])
def test_short_final_slab_cannot_restart_native_decode_while_wired(cpu_runtime, fail):
    from runtime_mlx.mistral5.model import _Decoder

    runtime, events = cpu_runtime
    target, draft = object.__new__(_Decoder), object.__new__(_Decoder)
    target.draft, draft.draft = False, True
    target._native_target_checked = draft._native_mtp_checked = True
    target._native_target = runtime.target._native_target
    draft._native_mtp = runtime.mtp._native_mtp
    target.run_pebble = runtime.target.run_pebble
    draft.kv_only_step = runtime.mtp.kv_only_step

    def final_slab(x, state):
        assert x.shape[1] == 3 and events[-1] == ("window", 16384)
        assert target._get_native_target() is None and draft._get_native_mtp() is None
        if fail:
            raise RuntimeError("tail")
        state.position += x.shape[1]
        return x

    target.run = final_slab
    runtime.target, runtime.mtp = target, draft
    prompt = np.zeros(262147, dtype=np.int32)
    if fail:
        with pytest.raises(RuntimeError, match="tail"):
            runtime.prefill_prompt(prompt)
    else:
        _, state, _, _ = runtime.prefill_prompt(prompt)
        assert state.position == len(prompt)
    assert events[-1] == ("wired", 123)
    assert target._get_native_target() is target._native_target
    assert draft._get_native_mtp() is draft._native_mtp


def test_long_partial_hit_releases_lru_before_extension(cpu_runtime):
    from runtime_mlx.mistral5 import model

    runtime, events = cpu_runtime
    cache = PromptCache(max_entries=1, max_bytes=2 << 30)
    tokens = np.zeros(262144, dtype=np.int32)
    prefix = tokens[:131072]
    scope = (runtime, True, 512)
    cache.match(prefix, scope)
    cache.store(prefix, Prefix(model.ModelState(len(prefix)), np.zeros((1, 1, 1)), model.ModelState(len(prefix) - 1)))
    run_pebble = runtime.target.run_pebble

    def extend(*args, **kwargs):
        assert cache.nbytes == 0
        assert cache.scope == scope
        return run_pebble(*args, **kwargs)

    runtime.target.run_pebble = extend
    _, state, draft, cached = runtime.prefill_prompt(tokens, prompt_cache=cache)
    assert cached == len(prefix)
    assert state.position == len(tokens) and draft.position == len(tokens) - 1
    assert events.count(("window", 16384)) == 8
    assert cache.match(tokens, scope)[0] == len(tokens)


def test_resize_precedes_cold_prefix_restore(cpu_runtime):
    from runtime_mlx.mistral5.model import ModelState

    runtime, events = cpu_runtime
    runtime.cache.reserve([1385984, 1582592, 1779200, 1975808], 4096)

    def restore(ids, scope):
        assert runtime.cache.slab.nbytes <= recommend_arena_bytes(len(ids), RAM, MAC_CACHE_BYTES)
        assert events[-1] == "sync"
        return len(ids), Prefix(ModelState(len(ids)), np.zeros((1, 1, 1)), ModelState(len(ids) - 1))

    cache = SimpleNamespace(match=restore, supports_live_kv=True)
    _, _, _, cached = runtime.prefill_prompt(np.zeros(262144, dtype=np.int32), prompt_cache=cache)
    assert cached == 262144 and events[-1] == "sync"


@pytest.mark.parametrize("server_cache", [False, True])
def test_oversize_prefix_does_not_trigger_copy_on_write(cpu_runtime, server_cache):
    from runtime_mlx.mistral5 import model
    from runtime_mlx.mistral5.prompt_cache import Mistral5PromptCache

    runtime, _ = cpu_runtime
    cache = Mistral5PromptCache(max_entries=4) if server_cache else PromptCache()
    scope = (runtime, True, 512)
    cache.match([1], scope)
    cache.store([1], Prefix(model.ModelState(1), np.zeros((1, 1, 1)), model.ModelState()))
    assert cache.match([1], scope)[0] == 1
    run_pebble = runtime.target.run_pebble

    def run(t, state, **kwargs):
        assert cache.match([1], scope) == (0, None)
        state.cache["fp8"] = np.broadcast_to(np.uint8(0), (state.min_capacity, 5805))
        state._owned_keys.add("fp8")
        return run_pebble(t, state, **kwargs)

    runtime.target.run_pebble = run
    prompt = np.zeros(262144, dtype=np.int32)
    _, state, draft, _ = runtime.prefill_prompt(prompt, prompt_cache=cache)
    assert cache.match(prompt, scope) == (0, None)
    assert not state._needs_cow_gdp and not draft._needs_cow_gdp
    assert state._owned_keys == {"fp8"}


def test_long_reservation_preserves_pending_disk_checkpoint(cpu_runtime, tmp_path):
    from runtime_mlx.mistral5.prompt_cache import Mistral5PromptCache

    runtime, _ = cpu_runtime
    cache = Mistral5PromptCache(max_entries=1, cache_dir=tmp_path, max_ram_bytes=1, defer_disk_save=True)
    prompt = np.zeros(262144, dtype=np.int32)
    runtime.prefill_prompt(prompt, prompt_cache=cache, checkpoint_prefix=512)
    assert not len(cache)
    cache.reserve_for_prefill(len(prompt), use_mtp=True)
    for n in (512, len(prompt)):
        hit, prefix = cache.match(prompt[:n], (runtime, True, 512))
        assert hit == prefix.target.position == n
        assert prefix.draft.position == n - 1
    cache.cancel_pending_disk()
    cache.close()


def test_capacity_growth_releases_each_old_tensor(cpu_runtime):
    from runtime_mlx.mistral5 import model

    state = model.ModelState()
    keys = ["layers.5.attention." + suffix for suffix in ("k", "v", "indexer.", "indexer..scale")]
    state.cache = {key: np.zeros((1, 64, 1), np.uint8) for key in keys}
    old = [weakref.ref(arr) for arr in state.cache.values()]
    counts = []

    def pad(arr, widths):
        counts.append(sum(ref() is not None for ref in old))
        return np.pad(arr, widths)

    model.mx.pad = pad
    assert state.ensure_capacity(65)
    assert counts == [4, 3, 2, 1]
    assert all(ref() is None for ref in old)
    assert state._owned_keys == set(keys)
