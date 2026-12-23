"""Tests for the pure-MLX LFM3 and compact `mlx-lm` adapter, catalog, and server lifecycle."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from runtime_mlx.catalog import (
    SMALL_MLX_CATALOG,
    MlxLmVariant,
    lookup_mlx_lm_variant,
    mlx_lm_fit_rating,
    resolve_variant_shorthand,
    scan_local_models,
)
from runtime_mlx.common.mlx_lm_adapter import (
    MLX_LM_FORMAT,
    MlxLmPrefixCache,
    detect_mlx_lm_model_type,
    is_mlx_lm_checkpoint,
    read_default_repetition_penalty,
)
from runtime_mlx.model_config import (
    GEMMA4_DEFAULTS,
    LFM3_DEFAULTS,
    MLX_LM_DEFAULTS,
    model_defaults_for_family,
    model_defaults_for_format,
)
from runtime_mlx.runtime import detect_format, inspect_model
from runtime_mlx.server.app import ServerState
from runtime_mlx.server.management import (
    ModelLifecycleManager,
    _available_efforts_for_engine,
    _normalize_effort_for_engine,
    build_catalog_payload,
)
from runtime_mlx.server.parsers import Gemma4OutputParser
from runtime_mlx.server.protocols import RequestError
from runtime_mlx.service import ServiceConfig, build_serve_argv


class _DummyCache:
    def __init__(self, offset: int) -> None:
        self.offset = offset


class TestMlxLmAdapterUnit(unittest.TestCase):
    def test_lazy_import_hygiene(self) -> None:
        code_top = (
            "import sys; "
            "import runtime_mlx; "
            "import runtime_mlx.catalog; "
            "import runtime_mlx.model_config; "
            "assert 'mlx' not in sys.modules and 'mlx_lm' not in sys.modules and 'torch' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code_top], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        code_adapter = (
            "import sys; "
            "import runtime_mlx.common.mlx_lm_adapter; "
            "assert 'mlx_lm' not in sys.modules and 'torch' not in sys.modules"
        )
        proc2 = subprocess.run([sys.executable, "-c", code_adapter], capture_output=True, text=True)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)

    def test_catalog_and_defaults(self) -> None:
        self.assertTrue(SMALL_MLX_CATALOG)
        v = lookup_mlx_lm_variant("LiquidAI/LFM3-1.7B-MLX-8bit")
        self.assertIsInstance(v, MlxLmVariant)
        assert v is not None
        self.assertEqual(resolve_variant_shorthand("lfm3"), v)
        self.assertEqual(resolve_variant_shorthand("LFM3-1.7B-MLX-8bit"), v)
        self.assertEqual(v.defaults, LFM3_DEFAULTS)
        self.assertEqual(model_defaults_for_family("lfm3"), LFM3_DEFAULTS)
        self.assertEqual(model_defaults_for_format(MLX_LM_FORMAT, model_type="lfm3"), LFM3_DEFAULTS)
        self.assertEqual(model_defaults_for_format(MLX_LM_FORMAT), MLX_LM_DEFAULTS)
        self.assertEqual(mlx_lm_fit_rating(v, 24.0), "ideal")
        self.assertEqual(mlx_lm_fit_rating(v, 6.0), "fits")

    def test_detect_format_and_inspect_mlx_lm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "lfm3",
                        "architectures": ["Lfm3ForCausalLM"],
                        "hidden_size": 2048,
                        "num_hidden_layers": 24,
                        "vocab_size": 128000,
                        "tie_word_embeddings": True,
                        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
                    }
                ),
                encoding="utf-8",
            )
            # Without safetensors weights it must not be detected as an MLX checkpoint.
            self.assertFalse(is_mlx_lm_checkpoint(d))
            with self.assertRaises(FileNotFoundError):
                detect_format(d)

            (d / "model.safetensors").write_bytes(b"12345678")
            self.assertTrue(is_mlx_lm_checkpoint(d))
            self.assertEqual(detect_mlx_lm_model_type(d), "lfm3")
            self.assertEqual(detect_format(d), MLX_LM_FORMAT)
            self.assertAlmostEqual(read_default_repetition_penalty(d, "lfm3"), 1.1)

            info = inspect_model(d)
            self.assertEqual(info["format"], MLX_LM_FORMAT)
            self.assertEqual(info["model_type"], "lfm3")
            self.assertEqual(info["packed_bytes"], 8)
            self.assertFalse(info["separate_lm_head"])

            # Explicit LAMQ manifest always takes precedence over config.json.
            (d / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}), encoding="utf-8")
            self.assertFalse(is_mlx_lm_checkpoint(d))
            self.assertEqual(detect_format(d), "qwen4-packed-1")

    def test_scan_local_models_detects_cached_mlx_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hf_home = Path(td)
            snap = hf_home / "hub" / "models--LiquidAI--LFM3-1.7B-MLX-8bit" / "snapshots" / "abc123"
            blobs = hf_home / "hub" / "models--LiquidAI--LFM3-1.7B-MLX-8bit" / "blobs"
            snap.mkdir(parents=True)
            blobs.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"model_type": "lfm3"}), encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"0" * 16)
            (blobs / "blob0").write_bytes(b"0" * 1024)

            scanned = scan_local_models(hf_home)
            entry = scanned["LiquidAI/LFM3-1.7B-MLX-8bit"]
            self.assertTrue(entry["downloaded"])
            self.assertEqual(entry["size_bytes"], 1024)
            self.assertEqual(entry["snapshot_path"], str(snap))

    def test_prefix_cache_exact_match_and_invalidation(self) -> None:
        pc = MlxLmPrefixCache()
        self.assertEqual(pc.memory_entries, 0)
        cache_obj = [_DummyCache(3)]
        pc.store([1, 2, 3], cache_obj)
        self.assertEqual(pc.memory_entries, 1)

        # Offset mismatch must be rejected.
        pc_bad = MlxLmPrefixCache()
        pc_bad.store([1, 2, 3], [_DummyCache(4)])
        self.assertEqual(pc_bad.memory_entries, 0)

        # Exact strict prefix claims cache.
        taken, reused = pc.take_exact_prefix([1, 2, 3, 4, 5])
        self.assertIs(taken, cache_obj)
        self.assertEqual(reused, 3)
        self.assertEqual(pc.memory_entries, 0)

        # Diverged prefix drops cached state cleanly.
        pc.store([1, 2, 3], cache_obj)
        taken2, reused2 = pc.take_exact_prefix([1, 9, 3, 4])
        self.assertIsNone(taken2)
        self.assertEqual(reused2, 0)
        self.assertEqual(pc.memory_entries, 0)

    def test_management_catalog_efforts_and_preflight(self) -> None:
        class _FakeLfm3Engine:
            fmt = MLX_LM_FORMAT
            model_type = "lfm3"

        eng = _FakeLfm3Engine()
        self.assertEqual(_available_efforts_for_engine(eng), ["off", "high"])
        self.assertEqual(_normalize_effort_for_engine("none", eng), "off")
        self.assertEqual(_normalize_effort_for_engine("off", eng), "off")
        self.assertEqual(_normalize_effort_for_engine("low", eng), "high")
        self.assertEqual(_normalize_effort_for_engine("medium", eng), "high")

        with tempfile.TemporaryDirectory() as td:
            hf_home = Path(td)
            snap = hf_home / "hub" / "models--LiquidAI--LFM3-1.7B-MLX-8bit" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"model_type": "lfm3"}), encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"0" * 16)

            state = ServerState(model="LiquidAI/LFM3-1.7B-MLX-8bit", model_id="LFM3-1.7B-MLX-8bit", phase="ready")
            cat = build_catalog_payload(state, hf_home=hf_home)
            lfm = next((m for m in cat["models"] if m["id"] == "LiquidAI/LFM3-1.7B-MLX-8bit"), None)
            self.assertIsNotNone(lfm)
            assert lfm is not None
            self.assertTrue(lfm["downloaded"])
            self.assertTrue(lfm["active"])
            self.assertEqual(lfm["family"], "lfm3")

            base_args = argparse.Namespace(
                model="LiquidAI/LFM3-1.7B-MLX-8bit",
                model_id=None,
                swift=False,
                global_kv="q8_0",
                router_mode="balanced",
                drafter="dflash2",
                preset="24gb_mac",
                context=262144,
                prompt_cache_dir=None,
                prompt_cache_gb=20.0,
            )
            mgr = ModelLifecycleManager(
                state=state,
                base_args=base_args,
                engine_factory=lambda _a: eng,
                hf_home=str(hf_home),
            )
            plan = mgr._preflight_load({"model": "lfm3"})
            self.assertTrue(plan["is_mlx_lm"])
            load_args = mgr._build_load_args(plan, "LFM3-1.7B-MLX-8bit")
            self.assertIsNone(load_args.global_kv)
            self.assertFalse(load_args.swift)
            self.assertFalse(load_args.drafter)
            self.assertIsNone(load_args.router_mode)

            with self.assertRaises(RequestError):
                mgr._preflight_load({"model": "lfm3", "swift": True})
            with self.assertRaises(RequestError):
                mgr._preflight_load({"model": "lfm3", "global_kv": "q8_0"})

    def test_service_build_argv_skips_qwen4_flags_for_lfm3(self) -> None:
        cfg = ServiceConfig(
            model="LiquidAI/LFM3-1.7B-MLX-8bit",
            global_kv="q8_0",
            swift_overlay=True,
            drafter="dflash2",
            router_mode="balanced",
        )
        argv = build_serve_argv(cfg)
        self.assertNotIn("--global-kv", argv)
        self.assertNotIn("--swift", argv)
        self.assertNotIn("--drafter", argv)
        self.assertNotIn("--router-mode", argv)

    def test_synthetic_lfm3_forward_sanitize_and_prefix_cache(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")

        from runtime_mlx.common.mlx_lm_adapter import _build_lfm3_classes, stream_mlx_lm

        lfm3_cls, lfm3_args = _build_lfm3_classes()
        args = lfm3_args(
            model_type="lfm3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
            norm_eps=1e-5,
            conv_bias=False,
            conv_L_cache=7,
            layer_types=["conv", "sliding_attention", "full_attention"],
            sliding_window=16,
            rope_parameters={
                "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
            use_sandwich_norm=True,
            tie_word_embeddings=True,
        )
        model = lfm3_cls(args)
        mx.eval(model.parameters())

        # Verify sanitize renames/strips/transposes properly.
        raw_w = {
            "language_model.model.layers.0.conv.conv.weight": mx.zeros((32, 1, 7)),
            "language_model.model.layers.1.self_attn.g_proj.weight": mx.zeros((4, 32)),
            "language_model.lm_head.weight": mx.zeros((64, 32)),
        }
        cleaned = model.sanitize(raw_w)
        self.assertIn("model.layers.0.conv.conv.weight", cleaned)
        self.assertEqual(cleaned["model.layers.0.conv.conv.weight"].shape, (32, 7, 1))
        self.assertIn("model.layers.1.self_attn.gate_proj.weight", cleaned)
        self.assertNotIn("lm_head.weight", cleaned)

        # Verify exact prefix-cache greedy parity with uncached continuation.
        mx.random.seed(0)
        pc = MlxLmPrefixCache()
        ids1 = [1, 5, 9, 12]
        gen1 = list(stream_mlx_lm(model, ids1, max_tokens=4, eos_ids=set(), temp=0.0, prompt_cache=pc))
        self.assertEqual(len(gen1), 4)
        self.assertEqual(pc.memory_entries, 1)

        ids2 = ids1 + gen1 + [7, 8]
        stats_cached: dict[str, object] = {}
        gen2_cached = list(
            stream_mlx_lm(model, ids2, max_tokens=4, eos_ids=set(), temp=0.0, prompt_cache=pc, stats_out=stats_cached)
        )
        self.assertEqual(stats_cached["prompt_cached_tokens"], len(ids1) + len(gen1))

        gen2_fresh = list(stream_mlx_lm(model, ids2, max_tokens=4, eos_ids=set(), temp=0.0, prompt_cache=None))
        self.assertEqual(gen2_cached, gen2_fresh)

    def test_gemma4_catalog_defaults_and_output_parser(self) -> None:
        v = lookup_mlx_lm_variant("mlx-community/gemma-4-e4b-it-4bit")
        self.assertIsInstance(v, MlxLmVariant)
        assert v is not None
        self.assertEqual(resolve_variant_shorthand("gemma4"), v)
        self.assertEqual(resolve_variant_shorthand("e4b"), v)
        self.assertEqual(v.defaults, GEMMA4_DEFAULTS)
        self.assertEqual(model_defaults_for_format(MLX_LM_FORMAT, model_type="gemma4"), GEMMA4_DEFAULTS)

        class _FakeGemma4Engine:
            fmt = MLX_LM_FORMAT
            model_type = "gemma4"

        self.assertEqual(_available_efforts_for_engine(_FakeGemma4Engine()), ["off", "high"])
        self.assertEqual(_normalize_effort_for_engine("low", _FakeGemma4Engine()), "high")
        self.assertEqual(_normalize_effort_for_engine("off", _FakeGemma4Engine()), "off")

        # Streaming Gemma 4 parser handles split tags, thinking, balanced-brace args, and <turn|>.
        chunks = [
            "<|chan",
            "nel>thought\nPlan ",
            "search.<chan",
            "nel|><|tool_",
            'call>call:web_search{count:5,query:<|"|>Sydney {CBD} cafes<|"|>}<tool_',
            "call|><|tool_call>call:unknown_fn{x:1}<tool_call|>Done!<tur",
            "n|>",
        ]

        class _Tok:
            def decode(self, toks, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "".join(chunks[t] for t in toks)

        parser = Gemma4OutputParser(_Tok(), eos_ids={999}, tool_names={"web_search"})
        events: list[tuple[str, object]] = []
        for idx in range(len(chunks)):
            events.extend(parser.feed(idx))
            if parser.done:
                break
        events.extend(parser.close())

        self.assertTrue(parser.done)
        self.assertEqual(parser.finish, "tool_calls")
        reasoning = "".join(str(p) for k, p in events if k == "reasoning")
        content = "".join(str(p) for k, p in events if k == "content")
        tools = [p for k, p in events if k == "tool"]
        self.assertEqual(reasoning, "Plan search.")
        self.assertEqual(content, "Done!")
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["function"]["name"], "web_search")
        self.assertEqual(
            json.loads(tools[0]["function"]["arguments"]),
            {"count": 5, "query": "Sydney {CBD} cafes"},
        )


if __name__ == "__main__":
    unittest.main()
