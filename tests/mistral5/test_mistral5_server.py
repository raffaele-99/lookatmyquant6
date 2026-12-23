"""Pure-MLX tests for Mistral 5 Nano streaming disk prompt cache and `lamq6 serve` integration."""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import struct
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from runtime_mlx.mistral5 import FORMAT, MIXED_FORMAT, M5RuntimeMLX, ModelState, Tekken
from runtime_mlx.mistral5.cache import Prefix
from runtime_mlx.mistral5.metal_kernels import expert_bytes
from runtime_mlx.mistral5.prompt_cache import (
    MAX_MISTRAL5_DELTA_CHAIN,
    Mistral5PromptCache,
    _mistral5_disk_fingerprint,
)
from runtime_mlx.mistral5.session import NanoSession
from runtime_mlx.server import (
    MAX_REQUEST_BYTES,
    BoundedHTTPServer,
    Engine,
    ServerContext,
    ServerState,
    add_serve_args,
    clear_engine_prompt_cache,
    make_handler,
    normalize_messages,
    serve,
)

# --------------------------------------------------------------------------- Pure-NumPy/MLX synthetic Nano builder


def _write_codebooks_pt(path: Path, tables: dict[str, np.ndarray]) -> None:
    """Write a torch-compatible `codebooks.pt` ZIP archive using raw protocol-2 opcodes (zero PyTorch)."""

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return b"X" + struct.pack("<I", len(b)) + b

    def _pint(v: int) -> bytes:
        return b"J" + struct.pack("<i", v)

    # Build a protocol-2 pickle stream for:
    #   OrderedDict([(name, torch._utils._rebuild_tensor_v2(
    #       BINPERSID(("storage", torch.HalfStorage, key, "cpu", n)), 0, (n,), (1,), False, OrderedDict()
    #   )), ...])
    out = bytearray()
    out += b"\x80\x02"  # PROTO 2
    out += b"ccollections\nOrderedDict\n"  # GLOBAL collections.OrderedDict
    out += b")R"  # EMPTY_TUPLE, REDUCE -> OrderedDict()
    raw_blobs: dict[str, bytes] = {}
    for idx, (name, arr) in enumerate(tables.items()):
        f16 = np.ascontiguousarray(arr, dtype="<f2").reshape(-1)
        skey = str(idx)
        n = int(f16.size)
        raw_blobs[skey] = f16.tobytes()

        out += _pstr(name)  # dict key
        out += b"ctorch._utils\n_rebuild_tensor_v2\n"  # GLOBAL torch._utils._rebuild_tensor_v2
        # Args tuple: (storage_persid, 0, (n,), (1,), False, OrderedDict())
        out += b"("  # MARK for args tuple
        # Persistent ID tuple: ("storage", torch.HalfStorage, skey, "cpu", n)
        out += b"("  # MARK for persid tuple
        out += _pstr("storage")
        out += b"ctorch\nHalfStorage\n"
        out += _pstr(skey)
        out += _pstr("cpu")
        out += _pint(n)
        out += b"tQ"  # TUPLE, BINPERSID
        out += _pint(0)  # offset = 0
        out += _pint(n) + b"\x85"  # TUPLE1: (n,)
        out += _pint(1) + b"\x85"  # TUPLE1: (1,)
        out += b"\x89"  # NEWFALSE
        out += b"ccollections\nOrderedDict\n)R"  # OrderedDict()
        out += b"tR"  # TUPLE, REDUCE -> tensor
        out += b"s"  # SETITEM on outer OrderedDict
    out += b"."  # STOP

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", bytes(out))
        for skey, blob in raw_blobs.items():
            zf.writestr(f"archive/data/{skey}", blob)


def _write_tekken_json(path: Path, vocab_size: int = 320, num_special: int = 64) -> dict[str, int]:
    """Write a compact byte-level Tekken v15 tokenizer JSON with all control tokens."""
    special_names = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
    ]
    specials = [
        {"rank": i, "token_str": name, "is_control": True}
        for i, name in enumerate(special_names)
    ]
    for i in range(len(special_names), num_special):
        specials.append({"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True})

    n_bytes = vocab_size - num_special
    assert n_bytes == 256
    vocab = [
        {
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode("ascii"),
            "token_str": chr(i) if 32 <= i < 127 else None,
        }
        for i in range(n_bytes)
    ]
    payload = {
        "config": {
            "pattern": r".|\n",
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
        },
        "special_tokens": specials,
        "vocab": vocab,
    }
    path.write_text(json.dumps(payload))
    return {x["token_str"]: x["rank"] for x in specials}


def _build_synthetic_nano_pack(
    root: Path,
    *,
    with_mtp: bool = True,
    max_pos: int = 1024,
    seed: int = 7,
) -> Path:
    """Create a minimal valid Mistral 5 Nano MLX checkpoint (GDP + DSA + MoE + optional MTP)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)

    dim = 256
    vocab_size = 320
    heads = 2
    head_dim = 128
    index_heads = 2
    index_dim = 64
    linear_heads = 2
    key_dim = 128
    value_dim = 64
    kernel = 4
    experts = 4
    top_k = 2
    latent = 64
    expert_hidden = 64
    shared_hidden = 64
    streams = 3
    rate = "rtr2"

    params = {
        "dim": dim,
        "n_layers": 4,
        "vocab_size": vocab_size,
        "n_heads": heads,
        "n_kv_heads": 1,
        "head_dim": head_dim,
        "norm_eps": 1e-5,
        "nope": "nope",
        "squared_relu_tanh_clamp_scale": 16,
        "hybrid_layer_pattern": "ME*E",
        "max_position_embeddings": max_pos,
        "gdp": {
            "num_householder": 3,
            "n_qk_heads": linear_heads,
            "qk_head_dim": key_dim,
            "v_head_dim": value_dim,
            "conv_kernel_size": kernel,
            "decay": {"lower_bound": None},
        },
        "dsa": {
            "sharing": "full,full,full,full",
            "n_heads": index_heads,
            "head_dim": index_dim,
            "topk": 32,
            "norm_eps": 1e-5,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": experts,
            "num_experts_per_tok": top_k,
            "expert_latent_dim": latent,
            "expert_hidden_dim": expert_hidden,
            "routed_scale": 1.0,
            "shortcut_moe_pos1": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": streams,
                "retention": {"max_forget": 0.5},
            }
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "dsa": {"fp8_kv_cache": True},
        },
    }
    (root / "params.json").write_text(json.dumps(params))
    _write_tekken_json(root / "tekken.json", vocab_size=vocab_size, num_special=64)

    def bf16(shape, scale=0.02):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32), dtype=mx.bfloat16)

    def ones(shape, dtype=mx.bfloat16):
        return mx.ones(shape, dtype=dtype)

    def zeros(shape, dtype=mx.bfloat16):
        return mx.zeros(shape, dtype=dtype)

    def add_dsa(weights: dict[str, mx.array], p: str) -> None:
        weights[f"{p}wq.weight"] = bf16((heads * head_dim, dim))
        weights[f"{p}wk.weight"] = bf16((head_dim, dim))
        weights[f"{p}wv.weight"] = bf16((head_dim, dim))
        weights[f"{p}wo.weight"] = bf16((dim, heads * head_dim))
        ip = f"{p}indexer."
        weights[f"{ip}wk.weight"] = bf16((index_dim, dim))
        weights[f"{ip}k_norm.weight"] = ones((index_dim,))
        weights[f"{ip}k_norm.bias"] = zeros((index_dim,))
        weights[f"{ip}q_input_norm.weight"] = ones((dim,))
        weights[f"{ip}q_input_norm.bias"] = zeros((dim,))
        weights[f"{ip}wq_b.weight"] = bf16((index_heads * index_dim, dim))
        weights[f"{ip}weights_proj.weight"] = bf16((index_heads, dim))

    def add_moe(weights: dict[str, mx.array], p: str, *, with_wide: bool) -> None:
        if with_wide:
            weights[f"{p}shortcut_moe_reader.read_logit"] = zeros((streams,))
            weights[f"{p}ffn_connection.reader.read_logit"] = zeros((streams,))
            weights[f"{p}ffn_connection.writer.write_logit"] = zeros((streams,))
            weights[f"{p}ffn_connection.writer.discount.retention_logit"] = zeros((streams,))
        weights[f"{p}shortcut_moe_pre_norm.weight"] = ones((dim,))
        weights[f"{p}ffn_norm.weight"] = ones((dim,))
        weights[f"{p}gate.weight"] = bf16((experts, dim))
        weights[f"{p}router_biases"] = zeros((experts,), dtype=mx.float32)
        weights[f"{p}routed_expert_down_proj.weight"] = bf16((latent, dim))
        weights[f"{p}routed_expert_norm.weight"] = ones((latent,))
        weights[f"{p}routed_expert_up_proj.weight"] = bf16((dim, latent))
        weights[f"{p}shared_experts.w1.weight"] = bf16((shared_hidden, dim))
        weights[f"{p}shared_experts.w2.weight"] = bf16((dim, shared_hidden))

    spine: dict[str, mx.array] = {
        "wide_residual_readout.read_logit": zeros((streams,)),
        "norm.weight": ones((dim,)),
        "output.weight": bf16((vocab_size, dim)),
    }

    # Layer 0: GDP ('M') + MoE ('E')
    p0 = "layers.0.attention"
    spine[f"{p0}_connection.reader.read_logit"] = zeros((streams,))
    spine[f"{p0}_norm.weight"] = ones((dim,))
    spine[f"{p0}_connection.writer.write_logit"] = zeros((streams,))
    spine[f"{p0}_connection.writer.discount.retention_logit"] = zeros((streams,))
    spine[f"{p0}.wq.weight"] = bf16((linear_heads * key_dim, dim))
    spine[f"{p0}.wk.weight"] = bf16((linear_heads * 3 * key_dim, dim))
    spine[f"{p0}.wv.weight"] = bf16((linear_heads * 3 * value_dim, dim))
    spine[f"{p0}.q_conv1d.weight"] = bf16((linear_heads * key_dim, kernel))
    spine[f"{p0}.k_conv1d.weight"] = bf16((linear_heads * 3 * key_dim, kernel))
    spine[f"{p0}.v_conv1d.weight"] = bf16((linear_heads * 3 * value_dim, kernel))
    spine[f"{p0}.w_decay.weight"] = bf16((linear_heads, dim))
    spine[f"{p0}.decay.A_log"] = zeros((linear_heads,), dtype=mx.float32)
    spine[f"{p0}.decay.dt_bias"] = zeros((linear_heads,), dtype=mx.float32)
    spine[f"{p0}.w_beta.weight"] = bf16((linear_heads * 3, dim))
    spine[f"{p0}.wo_gate.weight"] = bf16((linear_heads * value_dim, dim))
    spine[f"{p0}.o_norm.weight"] = ones((linear_heads * value_dim,))
    spine[f"{p0}.wo.weight"] = bf16((dim, linear_heads * value_dim))
    add_moe(spine, "layers.0.", with_wide=True)

    # Layer 2: DSA ('*') + MoE ('E')
    p2 = "layers.2.attention"
    spine[f"{p2}_connection.reader.read_logit"] = zeros((streams,))
    spine[f"{p2}_norm.weight"] = ones((dim,))
    spine[f"{p2}_connection.writer.write_logit"] = zeros((streams,))
    spine[f"{p2}_connection.writer.discount.retention_logit"] = zeros((streams,))
    add_dsa(spine, f"{p2}.")
    add_moe(spine, "layers.2.", with_wide=True)

    mx.eval(spine)
    spine_path = root / "spine.safetensors"
    mx.save_safetensors(str(spine_path), spine)

    # Codebook + expert banks
    codebook = (rng.standard_normal(4096) * 0.05).astype(np.float16)
    _write_codebooks_pt(root / "codebooks.pt", {rate: codebook})

    rec_bytes = expert_bytes(latent, expert_hidden, rate)
    for li in (0, 2):
        # Bytes in 0..63 guarantee every 16-bit half-precision scale is finite (exponent <= 15).
        bank_bytes = rng.integers(0, 64, size=experts * rec_bytes, dtype=np.uint8)
        (root / f"experts_layer_{li:02d}.bin").write_bytes(bank_bytes.tobytes())

    # Streamed BF16 embedding table
    embed_dir = root / "embed_bf16"
    embed_dir.mkdir(exist_ok=True)
    embed_arr = mx.array((rng.standard_normal((vocab_size, dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(embed_arr)
    (embed_dir / "embed.bin").write_bytes(np.asarray(embed_arr.view(mx.uint16)).tobytes())

    manifest = {
        "format": FORMAT,
        "tier": "tier2_rtr2p5",
        "spine": {"matrices": {}, "bytes": spine_path.stat().st_size},
        "layers": {
            "0": {"rate": rate, "record_bytes": rec_bytes},
            "2": {"rate": rate, "record_bytes": rec_bytes},
        },
        "presets": {
            "all": {"expert_cache_bytes": 0, "resident_bytes": spine_path.stat().st_size + 2 * experts * rec_bytes},
            "12gb": {"expert_cache_bytes": 2 * rec_bytes},
        },
        "companions": {"mtp": "mtp/manifest.json"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))

    if with_mtp:
        mtp_root = root / "mtp" / "mtp_rtr2"
        mtp_root.mkdir(parents=True, exist_ok=True)
        dense: dict[str, mx.array] = {
            "mtp_norm_e.weight": ones((dim,)),
            "mtp_norm_h.weight": ones((dim,)),
            "mtp_linear.weight": bf16((dim, 2 * dim)),
            "mtp_norm.weight": ones((dim,)),
            "mtp_layers.0.attention_norm.weight": ones((dim,)),
        }
        add_dsa(dense, "mtp_layers.0.attention.")
        add_moe(dense, "mtp_layers.0.", with_wide=False)
        mx.eval(dense)
        mx.save_safetensors(str(mtp_root / "dense.safetensors"), dense)
        _write_codebooks_pt(mtp_root / "codebooks.pt", {rate: codebook})
        mtp_bank = rng.integers(0, 64, size=experts * rec_bytes, dtype=np.uint8)
        (mtp_root / "experts.bin").write_bytes(mtp_bank.tobytes())
        (mtp_root / "manifest.json").write_text(
            json.dumps(
                {
                    "format": FORMAT,
                    "dense": {"matrices": {}},
                    "experts": {"rate": rate, "record_bytes": rec_bytes},
                }
            )
        )
    return root


def _call(port: int, method: str, path: str, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        c.request(
            method,
            path,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json", **(headers or {})},
        )
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        c.close()


# --------------------------------------------------------------------------- Prompt Cache Tests


def test_tekken_accepts_parallel_tool_history_before_a_follow_up(tmp_path: Path) -> None:
    """Preserve both rounds of tool calls when an interrupted answer precedes a new user request."""
    _write_tekken_json(tmp_path / "tekken.json")
    tokenizer = Tekken(tmp_path)
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    messages = [{"role": "user", "content": "Read all four files."}]
    for pair in (("a", "b"), ("c", "d")):
        calls = [
            {"id": name, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": name})}}
            for name in pair
        ]
        messages.append({"role": "assistant", "content": None, "tool_calls": calls})
        messages.extend({"role": "tool", "tool_call_id": name, "content": name} for name in pair)
    messages.append({"role": "assistant", "content": "[Response interrupted before completion.]"})
    messages.append({"role": "user", "content": "try again"})

    ids = tokenizer.chat(normalize_messages(messages), effort="high", tools=tools)
    rendered = tokenizer.render(ids)
    assert rendered.count("[TOOL_CALLS]") == rendered.count("[TOOL_RESULTS]") == 4
    assert "[Response interrupted before completion.]</s>[INST]try again[/INST]" in rendered


def test_mistral5_prompt_cache_pure_disk_delta_and_restart(tmp_path: Path) -> None:
    """Verify pure-disk delta chaining, bit-exact tensor restore across restart, and generation parity."""
    model_dir = _build_synthetic_nano_pack(tmp_path / "nano", with_mtp=True)
    cache_dir = tmp_path / "disk_cache"
    assert "torch" not in sys.modules

    tok = Tekken(model_dir)
    ids1 = tok.chat([{"role": "user", "content": "Hello world!"}], "high")
    ids2 = [*ids1, *tok.encode(" Follow up turn one.")]
    ids3 = [*ids2, *tok.encode(" Follow up turn two with more tokens.")]

    with M5RuntimeMLX(model_dir, preset="all", mtp="mtp_rtr2") as m1:
        pc1 = Mistral5PromptCache(max_entries=0, cache_dir=cache_dir, max_disk_gb=1.0, defer_disk_save=False)
        try:
            # Base save (ids1), then delta1 (ids2), then delta2 (ids3)
            last1, st1, dr1, c1 = m1.prefill_prompt(ids1, prompt_cache=pc1, chunk_size=64)
            assert c1 == 0 and len(pc1) == 0

            last2, st2, dr2, c2 = m1.prefill_prompt(ids2, prompt_cache=pc1, chunk_size=64)
            assert c2 == len(ids1) and len(pc1) == 0

            last3, st3, dr3, c3 = m1.prefill_prompt(ids3, prompt_cache=pc1, chunk_size=64)
            assert c3 == len(ids2) and len(pc1) == 0

            # Verify a 3-deep delta chain formed on disk
            metas = sorted(cache_dir.glob("mistral5_*.meta.json"))
            assert len(metas) == 3
            parsed = [json.loads(p.read_text()) for p in metas]
            assert sorted(m["chain_depth"] for m in parsed) == [0, 1, 2]
            delta_entry = next(m for m in parsed if m["chain_depth"] == 2)
            assert delta_entry["target"]["delta_pos"] == len(ids2)
            assert delta_entry["draft"]["delta_pos"] == len(ids2) - 1
            assert "layers.2.attention.k" in delta_entry["target"]["grow_keys"]
            assert "layers.2.attention.indexer." in delta_entry["target"]["grow_keys"]
            assert "layers.0.attention.window" in delta_entry["target"]["fixed_keys"]
            assert "layers.0.attention." in delta_entry["target"]["fixed_keys"]
            assert "mtp_layers.0.attention.k" in delta_entry["draft"]["grow_keys"]

            # Reference uncached generation from ids3 + continuation
            ids4 = [*ids3, *tok.encode(" Final question.")]
            ref_tokens = list(m1.generate(ids4, max_tokens=6, eos_id=tok.eos, temp=0.0, chunk_size=64))
        finally:
            pc1.close()

    # Simulate a full server restart with brand-new M5RuntimeMLX + brand-new Mistral5PromptCache
    with M5RuntimeMLX(model_dir, preset="all", mtp="mtp_rtr2") as m2:
        pc2 = Mistral5PromptCache(max_entries=0, cache_dir=cache_dir, max_disk_gb=1.0, defer_disk_save=False)
        try:
            matched_len, restored = pc2.match(ids4, (m2, True, 64))
            assert matched_len == len(ids3) and restored is not None
            assert len(pc2) == 0  # pure-disk mode retains zero entries in RAM

            # Bit-exact parity across hidden, target DSA growable, target GDP fixed, and MTP draft DSA
            assert bool(mx.all(mx.isfinite(last3)).item())
            assert bool(mx.array_equal(restored.hidden, last3).item())
            assert restored.target.position == len(ids3)
            for k, orig in st3.cache.items():
                got = restored.target.cache[k]
                if k in delta_entry["target"]["grow_keys"]:
                    assert bool(mx.array_equal(got[:, : len(ids3)], orig[:, : len(ids3)]).item()), k
                else:
                    assert bool(mx.array_equal(got, orig).item()), k
            assert restored.draft.position == len(ids3) - 1
            for k, orig in dr3.cache.items():
                got = restored.draft.cache[k]
                assert bool(mx.array_equal(got[:, : len(ids3) - 1], orig[:, : len(ids3) - 1]).item()), k

            # Cached continuation generates identical tokens to uncached reference
            cached_tokens = list(
                m2.generate(ids4, max_tokens=6, eos_id=tok.eos, temp=0.0, prompt_cache=pc2, chunk_size=64)
            )
            assert m2.stats.cached_tokens == len(ids3)
            assert cached_tokens == ref_tokens

            # Different chunk_size or use_mtp produces a distinct scope fingerprint (no cross-contamination)
            assert _mistral5_disk_fingerprint(m2, True, 64) != _mistral5_disk_fingerprint(m2, False, 64)
            assert _mistral5_disk_fingerprint(m2, True, 64) != _mistral5_disk_fingerprint(m2, True, 128)
            assert pc2.match(ids4, (m2, False, 64)) == (0, None)
        finally:
            pc2.close()


def test_mistral5_prompt_cache_deferred_flush_eviction_and_clear(tmp_path: Path) -> None:
    """Verify deferred background writes, preemption, chain compaction, LRU eviction, and cache clear."""
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(99)

    def make_prefix(n_tok: int, k_full: mx.array, v_full: mx.array) -> Prefix:
        cap = max(64, 1 << (n_tok - 1).bit_length())
        k_buf = mx.zeros((1, cap, 32), dtype=mx.uint8)
        v_buf = mx.zeros((1, cap, 32), dtype=mx.uint8)
        k_buf[:, :n_tok] = k_full[:, :n_tok]
        v_buf[:, :n_tok] = v_full[:, :n_tok]
        sc_buf = mx.ones((1, cap, 1), dtype=mx.float32)
        win = mx.array(rng.standard_normal((1, 3, 16)).astype(np.float32), dtype=mx.bfloat16)
        acc = mx.array(rng.standard_normal((1, 2, 8, 8)).astype(np.float32), dtype=mx.float32)
        hid = mx.array(rng.standard_normal((1, 1, 32)).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(k_buf, v_buf, sc_buf, win, acc, hid)
        t_state = ModelState(
            n_tok,
            {
                "layers.0.attention.window": win,
                "layers.0.attention.": acc,
                "layers.2.attention.k": k_buf,
                "layers.2.attention.k.scale": sc_buf,
                "layers.2.attention.v": v_buf,
                "layers.2.attention.v.scale": sc_buf,
            },
        )
        return Prefix(t_state, hid, ModelState())

    k_full = mx.array(rng.integers(0, 255, size=(1, 128, 32), dtype=np.uint8))
    v_full = mx.array(rng.integers(0, 255, size=(1, 128, 32), dtype=np.uint8))
    mx.eval(k_full, v_full)

    fake_rt = SimpleNamespace(packed_dir=tmp_path / "fake_model", cache=None)
    scope = (fake_rt, False, 512)

    # 1. Deferred flush + preemption + in-flight pending match
    pc = Mistral5PromptCache(max_entries=0, cache_dir=cache_dir, max_disk_gb=1.0, defer_disk_save=True)
    try:
        p10 = make_prefix(10, k_full, v_full)
        pc.match(list(range(10)), scope)
        pc.store(list(range(10)), p10)
        assert len(pc._disk_index) == 0  # deferred, not written yet!
        assert len(pc) == 0

        # Preemption aborts without losing the pending job
        assert pc.flush_pending_disk(wait=False, abort_check=lambda: True) is False
        assert len(pc._disk_index) == 0

        # Rapid follow-up turn hits pending snapshot directly in RAM before disk flush
        hit_n, hit_snap = pc.match(list(range(14)), scope)
        assert hit_n == 10 and hit_snap is p10

        # Background async flush completes and empties pending queue
        assert pc.flush_pending_disk(wait=False, abort_check=lambda: False) is True
        assert pc.wait_disk_io(timeout=5.0) is True
        assert len(pc._disk_index) == 1
        assert pc._pending_disk == []
    finally:
        pc.close()

    # 2. Startup hygiene sweep + chain compaction & superseded-chain pruning
    stale_tmp = cache_dir / ".mistral5_deadbeef.tmp.safetensors"
    orphan = cache_dir / "mistral5_orphan_999.safetensors"
    stale_tmp.write_bytes(b"tmp")
    orphan.write_bytes(b"orphan")

    pc2 = Mistral5PromptCache(max_entries=0, cache_dir=cache_dir, max_disk_gb=1.0, defer_disk_save=False)
    try:
        assert not stale_tmp.exists() and not orphan.exists()
        # Add an unrelated chat that must survive compaction of chat 1
        other_ids = [500 + i for i in range(10)]
        pc2.store(other_ids, make_prefix(10, k_full, v_full), scope=scope)
        # Push chat 1 past MAX_MISTRAL5_DELTA_CHAIN to trigger base compaction
        for length in range(12, 12 + MAX_MISTRAL5_DELTA_CHAIN + 2):
            pc2.store(list(range(length)), make_prefix(length, k_full, v_full), scope=scope)
        remaining_tokens = [m["tokens"] for m in pc2._disk_index.values()]
        assert other_ids in remaining_tokens, "Unrelated conversation must survive compaction"
        assert list(range(10)) not in remaining_tokens, "Superseded strict-prefix chain should be pruned"
        assert list(range(12 + MAX_MISTRAL5_DELTA_CHAIN + 1)) in remaining_tokens

        # 3. Leaf-first LRU disk eviction under tight disk budget
        entry_bytes = next(iter(pc2._disk_index.values()))["bytes"]
        pc2.max_disk_bytes = int(entry_bytes * 1.5)
        pc2.store([900 + i for i in range(10)], make_prefix(10, k_full, v_full), scope=scope)
        total_used = sum(int(m["bytes"]) for m in pc2._disk_index.values())
        assert total_used <= pc2.max_disk_bytes
        assert len(pc2._disk_index) == 1

        # 4. clear_engine_prompt_cache deletes cache files, leaves unrelated files untouched
        keep = cache_dir / "keep_me.txt"
        keep.write_text("do not delete")
        res = clear_engine_prompt_cache(SimpleNamespace(prompt_cache=pc2, _executor=None))
        assert res["removed_files"] >= 2 and res["cleared_bytes"] > 0
        assert pc2._disk_index == {}
        assert keep.exists()
        assert list(cache_dir.glob("mistral5_*")) == []
    finally:
        pc2.close()

    # 5. Hot in-memory LRU mode (cache_dir=None, max_entries=2) + direct unbuffered streaming fallback
    pc_ram = Mistral5PromptCache(max_entries=2, cache_dir=None)
    p_a = make_prefix(8, k_full, v_full)
    p_b = make_prefix(9, k_full, v_full)
    p_c = make_prefix(10, k_full, v_full)
    pc_ram.store([1, 2, 3, 4, 5, 6, 7, 8], p_a, scope=scope)
    pc_ram.store([11, 12, 13, 14, 15, 16, 17, 18, 19], p_b, scope=scope)
    assert len(pc_ram) == 2
    assert pc_ram.match([1, 2, 3, 4, 5, 6, 7, 8, 99], scope) == (8, p_a)  # refreshes p_a in LRU
    pc_ram.store([21, 22, 23, 24, 25, 26, 27, 28, 29, 30], p_c, scope=scope)
    assert len(pc_ram) == 2
    assert pc_ram.match([11, 12, 13, 14, 15, 16, 17, 18, 19], scope) == (0, None)  # p_b evicted
    assert pc_ram.match([1, 2, 3, 4, 5, 6, 7, 8], scope) == (8, p_a)
    pc_ram.close()

    direct_dir = tmp_path / "direct_stream"
    pc_direct = Mistral5PromptCache(
        max_entries=0, cache_dir=direct_dir, max_disk_gb=1.0, defer_disk_save=True, async_stage_bytes=0
    )
    try:
        pc_direct.store(list(range(8)), p_a, scope=scope)
        assert pc_direct.flush_pending_disk(wait=False) is True
        assert len(pc_direct._disk_index) == 1
        n_hit, snap_hit = pc_direct.match(list(range(12)), scope)
        assert n_hit == 8 and snap_hit is not None
        assert bool(mx.array_equal(snap_hit.hidden, p_a.hidden).item())
    finally:
        pc_direct.close()


def test_nano_session_imports_and_round_trip(tmp_path: Path) -> None:
    """Verify `runtime_mlx/mistral5/session.py` imports cleanly from `server.protocols` and runs."""
    model_dir = _build_synthetic_nano_pack(tmp_path / "nano_sess", with_mtp=False)
    cache_dir = tmp_path / "sess_cache"
    args = SimpleNamespace(
        preset="all",
        cache_gb=None,
        drafter=False,
        mtp_variant="mtp_rtr2",
        vision=None,
        vision_mode="auto",
        prefill_chunk=64,
        context=None,
        max_tokens=4,
        temp=0.0,
        top_p=0.95,
        top_k=20,
        min_p=0.005,
        seed=None,
        reasoning_effort="low",
        prompt_cache=0,
        prompt_cache_dir=str(cache_dir),
        prompt_cache_gb=1.0,
    )
    sess = NanoSession(model_dir, args)
    try:
        assert sess.context == 1024
        assert isinstance(sess.cache, Mistral5PromptCache)
        job = sess.prepare({"messages": [{"role": "user", "content": "Hi"}]})
        events: list[tuple] = []
        usage, finish = sess.run(job, lambda k, v: events.append((k, v)), lambda: False)
        assert usage["completion_tokens"] >= 1
        assert finish in ("stop", "length", "tool_calls")
    finally:
        sess.close()


# --------------------------------------------------------------------------- Server & HTTP Integration Tests


def test_serve_args_and_mistral5_validation() -> None:
    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args(["fake-nano"])
    assert args.preset == "auto"
    assert args.cache_gb is None
    assert args.mtp_variant == "mtp_rtr2"
    assert args.temp is None
    assert args.top_p is None
    assert args.top_k is None
    assert args.min_p is None

    for bad_argv in (
        ["fake-nano", "--cache-gb", "-1"],
        ["fake-nano", "--min-p", "1.5"],
    ):
        bad_args = p.parse_args(bad_argv)
        try:
            serve(bad_args)
            raise AssertionError(f"Expected ValueError for {bad_argv}")
        except ValueError:
            pass

    # Max request body allows image payloads for both Nano formats
    for fmt in (FORMAT, MIXED_FORMAT):
        assert ServerContext.max_body_for(SimpleNamespace(fmt=fmt)) > MAX_REQUEST_BYTES


def test_mistral5_serve_end_to_end_http_and_endpoints(tmp_path: Path) -> None:
    """End-to-end `Engine` + `BoundedHTTPServer` test across all OpenAI, Anthropic, and control routes."""
    model_dir = _build_synthetic_nano_pack(tmp_path / "nano_srv", with_mtp=True, max_pos=1024)
    cache_dir = tmp_path / "srv_cache"

    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args([
        str(model_dir),
        "--preset", "12gb",  # exercises streaming _Arena LRU slab stats!
        "--prompt-cache-dir", str(cache_dir),
        "--prompt-cache", "0",
        "--reasoning-effort", "medium",
        "--prefill-chunk", "64",
    ])
    eng = Engine(args)
    assert args.temp == 1.0
    assert args.top_p == 1.0
    assert args.top_k == 0
    assert args.min_p == 0.005
    state = ServerState(
        model=str(model_dir),
        model_id="Mistral-5-Nano-Test",
        host="127.0.0.1",
        port=0,
        phase="ready",
        engine=eng,
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(eng, "Mistral-5-Nano-Test", state=state))
    state.port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port

    try:
        # Context defaulted to min(131072, max_position_embeddings=1024)
        assert eng.fmt == FORMAT
        assert eng.args.context == 1024
        assert eng.drafter is eng.m.mtp and eng.drafter is not None
        assert isinstance(eng.prompt_cache, Mistral5PromptCache)
        assert eng.prompt_cache.max_entries == 0 and eng.prompt_cache.defer_disk_save is True

        # 1. GET /v1/models
        st, _, raw = _call(port, "GET", "/v1/models")
        assert st == 200
        models = json.loads(raw)["data"]
        assert [m["id"] for m in models] == ["Mistral-5-Nano-Test", "Mistral5-Nano"]
        for m in models:
            assert m["context_length"] == 1024
            assert m["reasoning"] is True
            assert m["reasoning_efforts"] == ["low", "high", "max"]
            assert m["default_reasoning_effort"] == "high"

        # 2. GET /v1/status (streaming expert arena + fp8 kv + stream embed + mtp + disk prompt cache)
        st, _, raw = _call(port, "GET", "/v1/status")
        assert st == 200
        snap = json.loads(raw)
        assert snap["status"] == "ready"
        assert snap["format"] == FORMAT
        assert snap["kv_mode"] == "fp8"
        assert snap["embed_mode"] == "stream"
        assert snap["mtp_enabled"] is True
        assert snap["preset"] == "12gb"
        assert snap["drafter"] == "mtp_rtr2"
        assert snap["prompt_cache"]["enabled"] is True
        assert snap["prompt_cache"]["dir"] == str(cache_dir)
        assert snap["prompt_cache"]["memory_entries"] == 0
        assert isinstance(snap["gpu_expert_cache"], dict)
        assert "capacity_bytes" in snap["gpu_expert_cache"] and "slab_bytes" in snap["gpu_expert_cache"]

        # 3. Utility endpoints: /apply-template and /tokenize
        st, _, raw = _call(port, "POST", "/apply-template", {"messages": [{"role": "user", "content": "Hello"}]})
        assert st == 200
        prompt_str = json.loads(raw)["prompt"]
        assert "[INST]" in prompt_str and "Hello" in prompt_str and "[MODEL_SETTINGS]" in prompt_str

        st, _, raw = _call(port, "POST", "/tokenize", {"content": "abc", "add_special": True})
        assert st == 200
        toks = json.loads(raw)["tokens"]
        assert toks[0] == eng.tok.bos and len(toks) == 4

        # 4. Real MLX generation + deferred disk cache flush + prefix cache reuse on Turn 2
        st, _, raw = _call(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "Mistral5-Nano",
                "messages": [{"role": "user", "content": "Say hello cleanly."}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert st == 200, raw
        r1 = json.loads(raw)
        assert r1["model"] == "Mistral5-Nano"
        assert r1["usage"]["completion_tokens"] >= 1
        assert eng.last_generation_tps is not None and eng.last_generation_tps > 0

        # Wait briefly for deferred background flush to commit to disk
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not eng.prompt_cache._disk_index:
            time.sleep(0.02)
        eng.prompt_cache.wait_disk_io(timeout=5.0)
        assert len(eng.prompt_cache._disk_index) >= 1

        # Turn 2 extends Turn 1 -> gets real cached_tokens > 0 from disk cache!
        st, _, raw = _call(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "Say hello cleanly."},
                    {"role": "assistant", "content": "Hi"},
                    {"role": "user", "content": "And now?"},
                ],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert st == 200, raw
        r2 = json.loads(raw)
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

        # Confirm /v1/status reflects expert cache hits and disk prompt cache bytes
        snap2 = json.loads(_call(port, "GET", "/v1/status")[2])
        assert snap2["prompt_cache"]["snapshot_count"] >= 1
        assert snap2["prompt_cache"]["used_bytes"] > 0
        assert snap2["gpu_expert_cache"]["hits"] + snap2["gpu_expert_cache"]["misses"] > 0
        assert snap2["last_generation_tps"] is not None

        # 5. /v1/capacity GET & POST + live pacing
        assert json.loads(_call(port, "GET", "/v1/capacity")[2]) == {"capacity": 100}
        st, _, raw = _call(port, "POST", "/v1/capacity", {"capacity": 60})
        assert st == 200 and json.loads(raw) == {"capacity": 60}
        assert eng.capacity_controller.capacity == 60
        pace_calls: list[float] = []
        orig_pace = eng.capacity_controller.pace

        def _spy_pace(active_s: float, **kw) -> float:
            pace_calls.append(active_s)
            return 0.0

        with patch.object(eng.capacity_controller, "pace", side_effect=_spy_pace):
            st, _, _ = _call(
                port,
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "Pace check"}], "max_tokens": 4, "cache_prompt": False},
            )
            assert st == 200
            assert len(pace_calls) >= 1
        assert _call(port, "POST", "/v1/capacity", {"capacity": 100})[0] == 200

        # 6. Deterministic Tekken reasoning + tool-call parsing across OpenAI Chat, Anthropic Messages, and OpenAI Responses
        s = eng.tok.special
        tool_stream = [
            s["[THINK]"],
            *eng.tok.encode("Check file"),
            s["[/THINK]"],
            s["[TOOL_CALLS]"],
            *eng.tok.encode("read"),
            s["[ARGS]"],
            *eng.tok.encode('{"path":"a.py"}'),
            eng.tok.eos,
        ]
        text_stream = [
            s["[THINK]"],
            *eng.tok.encode("Think"),
            s["[/THINK]"],
            *eng.tok.encode("Done!"),
            eng.tok.eos,
        ]

        def _fake_gen(seq):
            def _gen(prompt, max_tokens, **_kw):
                eng.m.stats.cached_tokens = 5
                eng.m.stats.prefill_seconds = 0.01
                eng.m.stats.decode_seconds = 0.02
                for t in seq[:max_tokens]:
                    yield t
            return _gen

        tool_decl = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]

        # 6a. /v1/chat/completions non-streaming (reasoning + tool call)
        with patch.object(eng.m, "generate", side_effect=_fake_gen(tool_stream)):
            st, _, raw = _call(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "inspect a.py"}],
                    "tools": tool_decl,
                    "max_tokens": 64,
                },
            )
            assert st == 200, raw
            body = json.loads(raw)
            msg = body["choices"][0]["message"]
            assert body["choices"][0]["finish_reason"] == "tool_calls"
            assert msg["reasoning_content"] == "Check file"
            assert msg["tool_calls"][0]["function"]["name"] == "read"
            assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}
            assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] == len(eng.tok.encode("Check file"))

        # 6b. /v1/chat/completions streaming SSE with usage
        with patch.object(eng.m, "generate", side_effect=_fake_gen(text_stream)):
            st, ctype, raw = _call(
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 64,
                },
            )
            assert st == 200 and ctype == "text/event-stream"
            lines = [ln[6:] for ln in raw.decode().split("\n") if ln.startswith("data: ")]
            assert lines[-1] == "[DONE]"
            evs = [json.loads(x) for x in lines[:-1]]
            r_txt = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in evs if e["choices"])
            c_txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e["choices"])
            assert r_txt == "Think" and c_txt == "Done!"
            assert evs[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 5

        # 6c. /v1/messages (Anthropic non-streaming & streaming)
        with patch.object(eng.m, "generate", side_effect=_fake_gen(tool_stream)):
            st, _, raw = _call(
                port,
                "POST",
                "/v1/messages",
                {
                    "messages": [{"role": "user", "content": "inspect a.py"}],
                    "tools": [{"name": "read", "input_schema": {"type": "object"}}],
                    "max_tokens": 64,
                },
            )
            assert st == 200, raw
            ab = json.loads(raw)
            assert ab["type"] == "message" and ab["stop_reason"] == "tool_use"
            assert ab["content"][0] == {"type": "thinking", "thinking": "Check file"}
            assert ab["content"][1]["type"] == "tool_use" and ab["content"][1]["input"] == {"path": "a.py"}
            assert ab["usage"]["cache_read_input_tokens"] == 5

        with patch.object(eng.m, "generate", side_effect=_fake_gen(text_stream)):
            st, ctype, raw = _call(
                port,
                "POST",
                "/v1/messages",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": True},
            )
            assert st == 200 and ctype == "text/event-stream"
            txt = raw.decode()
            assert "event: message_start" in txt and "event: message_stop" in txt
            assert "thinking_delta" in txt and "text_delta" in txt

        # 6d. /v1/responses (OpenAI Responses non-streaming & streaming)
        with patch.object(eng.m, "generate", side_effect=_fake_gen(tool_stream)):
            st, _, raw = _call(
                port,
                "POST",
                "/v1/responses",
                {
                    "input": "inspect a.py",
                    "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
                    "max_output_tokens": 64,
                },
            )
            assert st == 200, raw
            rb = json.loads(raw)
            assert rb["object"] == "response" and rb["status"] == "completed"
            assert [it["type"] for it in rb["output"]] == ["reasoning", "function_call"]
            assert rb["output"][1]["name"] == "read"
            assert rb["usage"]["input_tokens_details"]["cached_tokens"] == 5

        with patch.object(eng.m, "generate", side_effect=_fake_gen(text_stream)):
            st, ctype, raw = _call(
                port,
                "POST",
                "/v1/responses",
                {"input": "hi", "max_output_tokens": 64, "stream": True},
            )
            assert st == 200 and ctype == "text/event-stream"
            txt = raw.decode()
            assert "event: response.created" in txt and "event: response.completed" in txt
            assert "response.reasoning_summary_text.delta" in txt and "response.output_text.delta" in txt

        # 7. Repetition guard appends transient nudge on stuck tool loops
        loop_msgs = [{"role": "user", "content": "fix bug"}]
        for i in range(6):
            loop_msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": f'{{"cmd":"ls {i}"}}'}}
                    ],
                }
            )
            loop_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
        job_guarded = eng.prepare({"messages": loop_msgs})
        rendered_guarded = eng.tok.render(job_guarded["ids"])
        assert "6 times in a row" in rendered_guarded

        # 7b. Image input without Pixtral vision companion returns clean HTTP 400
        st_img, _, raw_img = _call(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is this?"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                        ],
                    }
                ]
            },
        )
        assert st_img == 400 and "Pixtral" in json.loads(raw_img)["error"]["message"]

        # 7c. Client disconnect mid-generation raises ClientGone cleanly
        from runtime_mlx.server import ClientGone

        cancel_job = eng.prepare({"messages": [{"role": "user", "content": "Cancel test"}], "max_tokens": 8})
        seen_toks = [0]

        def _gone_after_one() -> bool:
            return seen_toks[0] >= 1

        try:
            eng.run(
                cancel_job,
                lambda _k, _v: seen_toks.__setitem__(0, seen_toks[0] + 1),
                _gone_after_one,
            )
        except ClientGone:
            pass
        else:
            # If the synthetic model emitted EOS on token 1 before disconnect check, force a multi-token stream:
            with patch.object(eng.m, "generate", side_effect=_fake_gen(text_stream)):
                seen_toks[0] = 0
                try:
                    eng.run(
                        cancel_job,
                        lambda _k, _v: seen_toks.__setitem__(0, seen_toks[0] + 1),
                        _gone_after_one,
                    )
                    raise AssertionError("Expected ClientGone on disconnect")
                except ClientGone:
                    pass

        # 8. POST /v1/cache/clear empties disk cache cleanly
        st, _, raw = _call(port, "POST", "/v1/cache/clear")
        assert st == 200, raw
        cleared = json.loads(raw)
        assert cleared["removed_files"] >= 2 and cleared["cleared_bytes"] > 0
        snap_after = json.loads(_call(port, "GET", "/v1/status")[2])
        assert snap_after["prompt_cache"]["snapshot_count"] == 0
        assert snap_after["prompt_cache"]["used_bytes"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
        eng.close()

    # Resident preset + --no-mtp reports mtp_enabled=False, gpu_expert_cache=None, and warmup succeeds
    res_args = p.parse_args([str(model_dir), "--preset", "all", "--no-mtp", "--prefill-chunk", "64"])
    eng_res = Engine(res_args)
    try:
        eng_res.warmup()
        st_res = ServerState(model=str(model_dir), model_id="nano-res", engine=eng_res)
        snap_res = st_res.snapshot()
        assert snap_res["kv_mode"] == "fp8"
        assert snap_res["embed_mode"] == "stream"
        assert snap_res["mtp_enabled"] is False
        assert snap_res["preset"] == "all"
        assert snap_res["drafter"] == "none"
        assert snap_res["gpu_expert_cache"] is None
    finally:
        eng_res.close()

    assert "torch" not in sys.modules
