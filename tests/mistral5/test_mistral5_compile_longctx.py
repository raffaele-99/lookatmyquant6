"""Pure-MLX tests verifying compiled decode, streaming, and MTP stay active past index_topk."""
from __future__ import annotations

import base64
import io
import json
import pickle
import zipfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from runtime_mlx.mistral5 import FORMAT, MIXED_FORMAT, MIXED_RATES, M5RuntimeMLX
from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5.model import ModelState


def _write_codebooks_pt(path: Path, tables: dict[str, np.ndarray]) -> None:
    """Write a minimal PyTorch zip archive readable by `model._Books` without PyTorch."""
    import struct

    def _short_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return b"U" + bytes([len(b)]) + b

    def _int(n: int) -> bytes:
        if 0 <= n < 256:
            return b"K" + bytes([n])
        return b"J" + struct.pack("<i", n)

    out = bytearray(b"\x80\x02}")  # PROTO 2, EMPTY_DICT
    blobs: dict[str, bytes] = {}
    for idx, (name, arr) in enumerate(tables.items()):
        arr_f16 = np.asarray(arr, dtype="<f2")
        key = str(idx)
        blobs[key] = arr_f16.tobytes()
        # key
        out += _short_str(name)
        # value: torch._utils._rebuild_tensor_v2(BINPERSID(("storage", torch.HalfStorage, key, "cpu", size)), 0, (size,), (1,), False, {})
        out += b"ctorch._utils\n_rebuild_tensor_v2\n"
        out += b"("  # MARK for _rebuild_tensor_v2 args
        # BINPERSID tuple: ("storage", torch.HalfStorage, key, "cpu", size)
        out += b"("
        out += _short_str("storage")
        out += b"ctorch\nHalfStorage\n"
        out += _short_str(key)
        out += _short_str("cpu")
        out += _int(arr_f16.size)
        out += b"tQ"  # TUPLE, BINPERSID
        out += _int(0)  # offset
        out += _int(arr_f16.size) + b"\x85"  # TUPLE1 (size,)
        out += _int(1) + b"\x85"  # TUPLE1 (1,)
        out += b"\x89"  # NEWFALSE
        out += b"}"  # EMPTY_DICT
        out += b"tR"  # TUPLE, REDUCE
        out += b"s"  # SETITEM
    out += b"."  # STOP

    prefix = "archive/"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(prefix + "data.pkl", bytes(out))
        for key, raw in blobs.items():
            zf.writestr(prefix + "data/" + key, raw)


def _bf16(arr: np.ndarray) -> np.ndarray:
    """Encode float32 array as bfloat16 uint16 bytes for safetensors? Use ml_dtypes or MLX save_safetensors."""
    return arr.astype(np.float32)


def build_tiny_nano_pack(
    root: Path,
    *,
    mixed: bool = False,
    index_topk: int = 16,
    with_mtp: bool = True,
) -> tuple[Path, Path | None]:
    """Create a tiny valid Mistral 5 Nano checkpoint (with real GDP, DSA, Shortcut MoE, and optional MTP)."""
    rng = np.random.default_rng(42 if not mixed else 1337)
    root.mkdir(parents=True, exist_ok=True)
    dim = 256
    heads = 16
    head_dim = 128
    lin_heads = 2
    key_dim = 128
    val_dim = 64
    experts = 8
    top_k = 2
    latent = 128
    inter = 256
    vocab = 320
    # Pattern: M- (GDP+dense), *E (DSA+MoE), ME (GDP+MoE), *E (DSA+MoE)
    # 7 sublayers: 0=M, 1=-, 2=*, 3=E, 4=M, 5=E, 6=*, 7=E -> length 8
    pattern = "M-*EME*E"
    sharing = ["off", "off", "full", "off", "off", "off", "full", "off"]

    params = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": 256,
        "n_heads": heads,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": vocab,
        "max_position_embeddings": 2048,
        "nope": "nope",
        "hybrid_layer_pattern": pattern,
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16,
        "dsa": {
            "topk": index_topk,
            "n_heads": 4,
            "head_dim": 64,
            "norm_eps": 1e-6,
            "sharing": ",".join(sharing),
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "gdp": {
            "n_qk_heads": lin_heads,
            "n_v_heads": lin_heads,
            "qk_head_dim": key_dim,
            "v_head_dim": val_dim,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": None},
        },
        "moe": {
            "num_experts": experts,
            "num_experts_per_tok": top_k,
            "expert_latent_dim": latent,
            "expert_hidden_dim": inter,
            "routed_scale": 1.0,
            "shortcut_moe_pos1": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "dsa": {"fp8_kv_cache": False},
        },
    }
    (root / "params.json").write_text(json.dumps(params))

    # Minimal tekken.json
    symbols = {
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
        38: "[AVAILABLE_TOOLS]",
        39: "[/AVAILABLE_TOOLS]",
        40: "[TOOL_CALLS]",
        41: "[ARGS]",
        42: "[TOOL_RESULTS]",
        43: "[/TOOL_RESULTS]",
    }
    pieces = [bytes([i]) for i in range(256)]
    tekken = {
        "config": {
            "default_num_special_tokens": 64,
            "default_vocab_size": vocab,
            "pattern": "(?s).+",
        },
        "special_tokens": [{"rank": k, "token_str": v} for k, v in symbols.items()],
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(v).decode()} for i, v in enumerate(pieces)],
    }
    (root / "tekken.json").write_text(json.dumps(tekken))

    # Embed table (BF16 raw bytes)
    embed_dir = root / "embed_bf16"
    embed_dir.mkdir(exist_ok=True)
    emb = mx.array(rng.normal(0, 0.05, (vocab, dim)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(emb)
    (embed_dir / "embed.bin").write_bytes(np.asarray(emb.view(mx.uint16)).tobytes())

    # Codebooks
    if mixed:
        books = {r: np.linspace(-0.5, 0.5, 4096, dtype=np.float16) for r in MIXED_RATES}
        books["lm6"] = np.linspace(-0.5, 0.5, 64, dtype=np.float16)
    else:
        books = {"rtr2": np.linspace(-0.5, 0.5, 4096, dtype=np.float16), "lm6": np.linspace(-0.5, 0.5, 64, dtype=np.float16)}
    _write_codebooks_pt(root / "codebooks.pt", books)

    def rand_bf16(*shape, scale=0.04):
        return mx.array(rng.normal(0, scale, shape).astype(np.float32), dtype=mx.bfloat16)

    def rand_f32(*shape, scale=0.04):
        return mx.array(rng.normal(0, scale, shape).astype(np.float32), dtype=mx.float32)

    spine: dict[str, mx.array] = {}
    spine["wide_residual_readout.read_logit"] = rand_f32(3, scale=0.1)
    spine["norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
    spine["output.weight"] = rand_bf16(vocab, dim)

    def add_rw(prefix: str):
        spine[prefix + "_connection.reader.read_logit"] = rand_f32(3, scale=0.1)
        spine[prefix + "_connection.writer.write_logit"] = rand_f32(3, scale=0.1)
        spine[prefix + "_connection.writer.discount.retention_logit"] = rand_f32(3, scale=0.1)
        spine[prefix + "_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)

    def add_gdp(i: int):
        p = f"layers.{i}.attention"
        add_rw(p)
        p += "."
        spine[p + "wq.weight"] = rand_bf16(lin_heads * key_dim, dim)
        spine[p + "wk.weight"] = rand_bf16(3 * lin_heads * key_dim, dim)
        spine[p + "wv.weight"] = rand_bf16(3 * lin_heads * val_dim, dim)
        spine[p + "wo_gate.weight"] = rand_bf16(lin_heads * val_dim, dim)
        spine[p + "wo.weight"] = rand_bf16(dim, lin_heads * val_dim)
        spine[p + "w_decay.weight"] = rand_bf16(lin_heads, dim)
        spine[p + "w_beta.weight"] = rand_bf16(3 * lin_heads, dim)
        spine[p + "decay.A_log"] = rand_f32(lin_heads, scale=0.1)
        spine[p + "decay.dt_bias"] = rand_f32(lin_heads, scale=0.1)
        spine[p + "o_norm.weight"] = mx.ones((lin_heads * val_dim,), dtype=mx.bfloat16)
        spine[p + "q_conv1d.weight"] = rand_bf16(lin_heads * key_dim, 4)
        spine[p + "k_conv1d.weight"] = rand_bf16(3 * lin_heads * key_dim, 4)
        spine[p + "v_conv1d.weight"] = rand_bf16(3 * lin_heads * val_dim, 4)

    def add_dsa(prefix: str, *, with_rw: bool = True, with_indexer: bool = True):
        if with_rw:
            add_rw(prefix)
        p = prefix + "."
        spine[p + "wq.weight"] = rand_bf16(heads * head_dim, dim)
        spine[p + "wk.weight"] = rand_bf16(head_dim, dim)
        spine[p + "wv.weight"] = rand_bf16(head_dim, dim)
        spine[p + "wo.weight"] = rand_bf16(dim, heads * head_dim)
        if with_indexer:
            ip = p + "indexer."
            spine[ip + "wk.weight"] = rand_bf16(64, dim)
            spine[ip + "k_norm.weight"] = mx.ones((64,), dtype=mx.bfloat16)
            spine[ip + "k_norm.bias"] = mx.zeros((64,), dtype=mx.bfloat16)
            spine[ip + "q_input_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
            spine[ip + "q_input_norm.bias"] = mx.zeros((dim,), dtype=mx.bfloat16)
            spine[ip + "wq_b.weight"] = rand_bf16(4 * 64, dim)
            spine[ip + "weights_proj.weight"] = rand_bf16(4, dim)

    def add_moe(i: int):
        p = f"layers.{i}."
        spine[p + "shortcut_moe_reader.read_logit"] = rand_f32(3, scale=0.1)
        spine[p + "shortcut_moe_pre_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        spine[p + "gate.weight"] = rand_bf16(experts, dim)
        spine[p + "router_biases"] = rand_f32(experts, scale=0.05)
        spine[p + "routed_expert_down_proj.weight"] = rand_bf16(latent, dim)
        spine[p + "routed_expert_norm.weight"] = mx.ones((latent,), dtype=mx.bfloat16)
        spine[p + "routed_expert_up_proj.weight"] = rand_bf16(dim, latent)
        add_rw(p + "ffn")
        spine[p + "shared_experts.w1.weight"] = rand_bf16(256, dim)
        spine[p + "shared_experts.w2.weight"] = rand_bf16(dim, 256)

    add_gdp(0)
    # Dense FFN at layer 1
    add_rw("layers.1.ffn")
    spine["layers.1.ffn.ffn.w1.weight"] = rand_bf16(256, dim)
    spine["layers.1.ffn.ffn.w2.weight"] = rand_bf16(dim, 256)
    add_dsa("layers.2.attention", with_rw=True, with_indexer=True)
    add_moe(2)
    add_gdp(4)
    add_moe(4)
    add_dsa("layers.6.attention", with_rw=True, with_indexer=True)
    add_moe(6)

    mx.save_safetensors(str(root / "spine.safetensors"), spine)

    def make_expert_record(rate: str) -> bytes:
        nbytes = metal.expert_bytes(latent, inter, rate)
        raw = rng.integers(0, 256, size=(nbytes,), dtype=np.uint8)
        # Fill scale regions with small safe fp16 values (0.05) so activations don't explode.
        w1_code = inter * metal._row_bytes(rate, latent)
        w1_scale = inter * 2
        w1_end = metal._matrix_bytes(rate, inter, latent)
        w2_code = latent * metal._row_bytes(rate, inter)
        w2_scale = latent * 2
        raw[w1_code : w1_code + w1_scale] = np.full(inter, 0.05, dtype="<f2").view(np.uint8)
        raw[w1_end + w2_code : w1_end + w2_code + w2_scale] = np.full(latent, 0.05, dtype="<f2").view(np.uint8)
        return raw.tobytes()

    moe_layers = [2, 4, 6]
    layers_meta = {}
    total_exp_bytes = 0
    if mixed:
        rec_sizes = {r: metal.expert_bytes(latent, inter, r) for r in MIXED_RATES}
        for li in moe_layers:
            rate_ids = [int((li + e) % len(MIXED_RATES)) for e in range(experts)]
            offsets = []
            buf = bytearray()
            for rid in rate_ids:
                offsets.append(len(buf))
                buf.extend(make_expert_record(MIXED_RATES[rid]))
            (root / f"experts_layer_{li:02d}.bin").write_bytes(bytes(buf))
            total_exp_bytes += len(buf)
            layers_meta[str(li)] = {"expert_offsets": offsets, "expert_rate_ids": rate_ids}
        manifest = {
            "format": MIXED_FORMAT,
            "expert_rate_table": list(MIXED_RATES),
            "expert_record_bytes": rec_sizes,
            "expert_offset_unit": "bytes",
            "expert_offset_dtype": "uint32",
            "expert_rate_id_dtype": "uint8",
            "expert_alignment": 16,
            "expert_index_bytes": 5 * experts * len(moe_layers),
            "expert_bytes": total_exp_bytes,
            "spine": {"matrices": {}},
            "layers": layers_meta,
            "presets": {
                "all": {"expert_cache_bytes": total_exp_bytes},
                "24gb_mac": {"expert_cache_bytes": max(total_exp_bytes // 2, 1)},
                "16gb": {"expert_cache_bytes": max(total_exp_bytes // 3, 1)},
                "12gb": {"expert_cache_bytes": max(total_exp_bytes // 4, 1)},
            },
            "companions": {"mtp": "mtp/manifest.json"},
        }
    else:
        rec_bytes = metal.expert_bytes(latent, inter, "rtr2")
        for li in moe_layers:
            buf = b"".join(make_expert_record("rtr2") for _ in range(experts))
            (root / f"experts_layer_{li:02d}.bin").write_bytes(buf)
            total_exp_bytes += len(buf)
            layers_meta[str(li)] = {"rate": "rtr2", "record_bytes": rec_bytes}
        manifest = {
            "format": FORMAT,
            "tier": "tier2_rtr2p5",
            "expert_bytes": total_exp_bytes,
            "spine": {"matrices": {}},
            "layers": layers_meta,
            "presets": {
                "all": {"expert_cache_bytes": total_exp_bytes},
                "24gb_mac": {"expert_cache_bytes": max(total_exp_bytes // 2, 1)},
                "16gb": {"expert_cache_bytes": max(total_exp_bytes // 3, 1)},
                "12gb": {"expert_cache_bytes": max(total_exp_bytes // 4, 1)},
            },
            "companions": {"mtp": "mtp/manifest.json"},
        }
    (root / "manifest.json").write_text(json.dumps(manifest))

    mtp_dir = None
    if with_mtp:
        mtp_dir = root / "mtp" / "mtp_rtr2"
        mtp_dir.mkdir(parents=True, exist_ok=True)
        _write_codebooks_pt(mtp_dir / "codebooks.pt", {"rtr2": np.linspace(-0.5, 0.5, 4096, dtype=np.float16)})
        dense: dict[str, mx.array] = {
            "mtp_norm_e.weight": mx.ones((dim,), dtype=mx.bfloat16),
            "mtp_norm_h.weight": mx.ones((dim,), dtype=mx.bfloat16),
            "mtp_linear.weight": rand_bf16(dim, 2 * dim),
            "mtp_norm.weight": mx.ones((dim,), dtype=mx.bfloat16),
        }
        mp = "mtp_layers.0."
        dense[mp + "shortcut_moe_pre_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        dense[mp + "gate.weight"] = rand_bf16(experts, dim)
        dense[mp + "router_biases"] = rand_f32(experts, scale=0.05)
        dense[mp + "routed_expert_down_proj.weight"] = rand_bf16(latent, dim)
        dense[mp + "routed_expert_norm.weight"] = mx.ones((latent,), dtype=mx.bfloat16)
        dense[mp + "routed_expert_up_proj.weight"] = rand_bf16(dim, latent)
        dense[mp + "attention_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        dense[mp + "attention.wq.weight"] = rand_bf16(heads * head_dim, dim)
        dense[mp + "attention.wk.weight"] = rand_bf16(head_dim, dim)
        dense[mp + "attention.wv.weight"] = rand_bf16(head_dim, dim)
        dense[mp + "attention.wo.weight"] = rand_bf16(dim, heads * head_dim)
        ip = mp + "attention.indexer."
        dense[ip + "wk.weight"] = rand_bf16(64, dim)
        dense[ip + "k_norm.weight"] = mx.ones((64,), dtype=mx.bfloat16)
        dense[ip + "k_norm.bias"] = mx.zeros((64,), dtype=mx.bfloat16)
        dense[ip + "q_input_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        dense[ip + "q_input_norm.bias"] = mx.zeros((dim,), dtype=mx.bfloat16)
        dense[ip + "wq_b.weight"] = rand_bf16(4 * 64, dim)
        dense[ip + "weights_proj.weight"] = rand_bf16(4, dim)
        dense[mp + "ffn_norm.weight"] = mx.ones((dim,), dtype=mx.bfloat16)
        dense[mp + "shared_experts.w1.weight"] = rand_bf16(256, dim)
        dense[mp + "shared_experts.w2.weight"] = rand_bf16(dim, 256)
        mx.save_safetensors(str(mtp_dir / "dense.safetensors"), dense)
        buf = b"".join(make_expert_record("rtr2") for _ in range(experts))
        (mtp_dir / "experts.bin").write_bytes(buf)
        (mtp_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "dense": {"matrices": {}},
                    "experts": {"rate": "rtr2", "record_bytes": metal.expert_bytes(latent, inter, "rtr2")},
                }
            )
        )
    return root, mtp_dir


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_compiled_decode_and_mtp_past_index_topk(tmp_path, mixed, streaming):
    pack, mtp_dir = build_tiny_nano_pack(tmp_path / "pack", mixed=mixed, index_topk=16, with_mtp=True)
    kwargs = {"mtp": mtp_dir}
    if streaming:
        kwargs["preset"] = "24gb_mac"
    with M5RuntimeMLX(pack, **kwargs) as rt:
        # Prompt of length 24 > index_topk (16) so decode immediately enters sparse mode,
        # and decoding 16 steps crosses the 32->64 KV cache capacity doubling boundary.
        prompt = [1] + [64 + (i % 100) for i in range(23)]
        h_comp, st_comp, draft_comp, _ = rt.prefill_prompt(prompt, speculative=True, chunk_size=16)
        mx.eval(h_comp, st_comp.cache, draft_comp.cache)

        # Clone states for eager reference comparison (force _layers / _draft directly).
        st_ref = ModelState(st_comp.position, {k: mx.array(v) for k, v in st_comp.cache.items()})
        draft_ref = ModelState(draft_comp.position, {k: mx.array(v) for k, v in draft_comp.cache.items()})
        mx.eval(st_ref.cache, draft_ref.cache)

        tok = int(mx.argmax(rt.logits(h_comp)).item())
        h_ref = h_comp
        for step in range(12):
            emb = rt.embed([[tok]])
            assert rt.target._can_compile(1, st_comp)
            out_comp = rt.target.run(emb, st_comp)
            out_ref = rt.target._layers(emb, st_ref)
            mx.eval(out_comp, out_ref)
            diff = float(mx.max(mx.abs(out_comp.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            assert diff < 1e-2, f"step={step} pos={st_comp.position} diff={diff}"

            # Verify compiled sparse MTP draft_step matches eager _draft past index_topk!
            assert rt.mtp._can_compile(1, draft_comp)
            d_comp = rt.mtp.draft_step(emb, h_ref, draft_comp)
            d_ref = rt.mtp._draft(emb, h_ref, draft_ref)
            mx.eval(d_comp, d_ref)
            ddiff = float(mx.max(mx.abs(d_comp.astype(mx.float32) - d_ref.astype(mx.float32))).item())
            assert ddiff < 1e-2, f"MTP step={step} pos={draft_comp.position} ddiff={ddiff}"

            h_ref = out_ref
            tok = int(mx.argmax(rt.logits(out_comp)).item())

        # Verify sparse compiled graphs were actually built and executed!
        if streaming:
            assert any(
                isinstance(k, tuple)
                and isinstance(k[0], str)
                and k[0] in ("stream", "stream_la")
                and len(k) >= 3
                and k[1] is False
                and k[2] is True
                for k in rt.target.graphs
            ), f"missing compiled sparse stream graph in {list(rt.target.graphs)}"
        else:
            assert any(
                isinstance(k, tuple) and k[0] == "resident_sparse" and k[1] is False
                for k in rt.target.graphs
            ), f"missing compiled sparse resident graph in {list(rt.target.graphs)}"
        assert any(
            k == "draft_sparse" or (isinstance(k, tuple) and k[0] == "draft_sparse")
            for k in rt.mtp.graphs
        ), f"missing compiled sparse draft graph in {list(rt.mtp.graphs)}"

        # Verify speculative MTP generate() matches serial generate() bit-for-bit across >index_topk!
        serial_toks = list(rt.generate(prompt, 14, eos_id=2, speculative=False, chunk_size=16))
        mtp_toks = list(rt.generate(prompt, 14, eos_id=2, speculative=True, chunk_size=16))
        assert mtp_toks == serial_toks
