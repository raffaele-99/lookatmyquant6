"""Shared `lamq6` MLX CLI routing, validation, and formatting without loading model weights."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest.mock import patch

from runtime_mlx.cli import main
from runtime_mlx.runtime import Chunk


class CLITests(unittest.TestCase):
    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_non_mlx_device_points_to_upstream(self):
        for cmd in (
            ("generate", "model", "--device", "cuda", "-p", "hello"),
            ("generate", "model", "--device", "cuda:0", "-p", "hello"),
            ("chat", "model", "--device", "cuda"),
            ("benchmark", "model", "--device", "cuda", "--tokens", "42"),
            ("generate", "model", "--device", "cpu", "-p", "hello"),
        ):
            with self.subTest(cmd=cmd):
                code, _, err = self.invoke(*cmd)
                self.assertEqual(code, 2)
                self.assertIn("Apple Silicon MLX", err)
                self.assertIn("ShinMegamiBoson/lookatmyquant", err)

    def test_serve_non_mlx_device_points_to_upstream(self):
        code, _, err = self.invoke("serve", "model", "--device", "cuda")
        self.assertNotEqual(code, 0)
        # SystemExit(str) writes to stderr when handled outside unittest or stores message in SystemExit.code
        message = str(code) if isinstance(code, str) else err
        self.assertIn("Apple Silicon MLX", message)
        self.assertIn("ShinMegamiBoson/lookatmyquant", message)

    def test_mlx_flag_validation(self):
        for args in (
            ["generate", "model", "--top-p", "1.1", "-p", "hi"],
            ["generate", "model", "--top-k", "-1", "-p", "hi"],
            ["generate", "model", "--seed", str(1 << 64), "-p", "hi"],
            ["generate", "model", "--draft-block-size", "0", "-p", "hi"],
            ["generate", "model", "--no-mtp", "--draft-steps", "2", "-p", "hi"],
        ):
            with self.subTest(args=args):
                code, _, _ = self.invoke(*args)
                self.assertEqual(code, 2)

    def test_mlx_generate_preserves_defaults(self):
        class Runtime:
            model = None

            def stream(self, prompt, **kwargs):
                self_test.assertEqual(prompt, "input")
                self_test.assertEqual((kwargs["mode"], kwargs["block_size"], kwargs["prefill_chunk"]), ("linear", 8, -1))
                yield Chunk(text="output", prompt_tokens=1, generation_tokens=1, finish_reason="length")

        self_test = self
        with patch("runtime_mlx.cli._load_from_args", return_value=Runtime()):
            code, out, err = self.invoke("generate", "model", "-p", "input", "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["text"], "output")

    def test_qwen4_router_and_ple_flags_forwarded(self):
        captured = {}

        class FakeRuntime:
            model = None

            def stream(self, prompt, **kwargs):
                captured["prefill_chunk"] = kwargs["prefill_chunk"]
                yield Chunk(text="391", prompt_tokens=3, generation_tokens=1, finish_reason="stop")

        def fake_load(model, **kwargs):
            captured["model"] = model
            captured.update(kwargs)
            return FakeRuntime()

        with patch("runtime_mlx.cli.Runtime.load", side_effect=fake_load):
            code, out, err = self.invoke(
                "generate", "qwen4-split", "--router-mode", "fast", "--ple-ram-mb", "128", "-p", "17*23", "--json",
                "--global-kv", "q4_0", "--prefill-chunk", "13",
            )
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["text"], "391")
        self.assertEqual(captured["router_mode"], "fast")
        self.assertEqual(captured["ple_ram_mb"], 128.0)
        self.assertEqual((captured["global_kv"], captured["prefill_chunk"]), ("q4_0", 13))

    def test_gpu_expert_cache_mb_cli_forwarding_and_validation(self):
        captured: dict = {}

        class FakeRuntime:
            model = None

            def stream(self, prompt, **kwargs):
                yield Chunk(text="ok", prompt_tokens=1, generation_tokens=1, finish_reason="stop")

        def fake_load(model, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return FakeRuntime()

        with patch("runtime_mlx.cli.Runtime.load", side_effect=fake_load):
            # Omitted flag does not pass gpu_expert_cache_mb (falls back to env/default).
            code, _, err = self.invoke("generate", "qwen4-split", "-p", "hi", "--json")
            self.assertEqual((code, err), (0, ""))
            self.assertNotIn("gpu_expert_cache_mb", captured)

            # Positive value forwards integer MiB budget.
            code, _, err = self.invoke(
                "generate", "qwen4-split", "--gpu-expert-cache-mb", "4096", "-p", "hi", "--json"
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(captured["gpu_expert_cache_mb"], 4096)

            # Explicit 0 forwards 0 so CLI can override LAMQ_QWEN4_GPU_EXPERT_CACHE_MB.
            code, _, err = self.invoke(
                "generate", "qwen4-split", "--gpu-expert-cache-mb", "0", "-p", "hi", "--json"
            )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(captured["gpu_expert_cache_mb"], 0)

        for bad_cmd in (
            ("generate", "qwen4-split", "--gpu-expert-cache-mb", "-1", "-p", "hi"),
            ("chat", "qwen4-split", "--gpu-expert-cache-mb", "-1"),
            ("benchmark", "qwen4-split", "--tokens", "1", "--gpu-expert-cache-mb", "-1"),
            ("serve", "qwen4-split", "--gpu-expert-cache-mb", "-1"),
        ):
            with self.subTest(cmd=bad_cmd):
                code, _, err = self.invoke(*bad_cmd)
                self.assertEqual(code, 2)
                self.assertIn("--gpu-expert-cache-mb", err)

    def test_runtime_load_forwards_gpu_expert_cache_mb_only_when_set(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from runtime_mlx.runtime import Runtime, load

        calls: list[dict] = []

        def fake_load_qwen4(directory, **kwargs):
            calls.append(dict(kwargs))
            return SimpleNamespace(close=lambda: None, is_split=True), SimpleNamespace()

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1-split"}))
            with (
                patch("runtime_mlx.qwen4.load_qwen4", side_effect=fake_load_qwen4),
                patch("runtime_mlx.qwen4.codec.qwen4_drafter_source", return_value=None),
                patch("runtime_mlx.qwen4.codec.load_qwen4_companion", return_value=(None, None)),
            ):
                load(d)
                self.assertNotIn("gpu_expert_cache_mb", calls[-1])

                load(d, gpu_expert_cache_mb=4096)
                self.assertEqual(calls[-1]["gpu_expert_cache_mb"], 4096)

                Runtime.load(d, drafter=False)
                self.assertNotIn("gpu_expert_cache_mb", calls[-1])

                Runtime.load(d, drafter=False, gpu_expert_cache_mb=3072)
                self.assertEqual(calls[-1]["gpu_expert_cache_mb"], 3072)

                Runtime.load(d, drafter=False, gpu_expert_cache_mb=0)
                self.assertEqual(calls[-1]["gpu_expert_cache_mb"], 0)

    def test_sampling_defaults_top_p_and_top_k(self):
        from runtime_mlx import cli
        from runtime_mlx.catalog import MISTRAL5_CATALOG, QWEN4_CATALOG
        from runtime_mlx.model_config import (
            LEGACY_DEFAULTS,
            MISTRAL5_DEFAULTS,
            QWEN4_DEFAULTS,
            model_defaults_for_family,
            model_defaults_for_format,
        )

        parser = cli.build_parser()
        for argv in (
            ["generate", "m", "-p", "hi"],
            ["chat", "m"],
            ["serve", "m"],
        ):
            args = parser.parse_args(argv)
            self.assertIsNone(args.temp)
            self.assertIsNone(args.top_p)
            self.assertIsNone(args.top_k)
            self.assertIsNone(args.min_p)

        bench_args = parser.parse_args(["benchmark", "m", "--tokens", "1"])
        self.assertEqual(bench_args.temperature, 0.0)
        self.assertIsNone(bench_args.top_p)
        self.assertIsNone(bench_args.top_k)
        self.assertIsNone(bench_args.min_p)

        args_override = parser.parse_args(
            ["serve", "m", "--temp", "0", "--top-p", "0.8", "--top-k", "40", "--min-p", "0.02"]
        )
        self.assertEqual(args_override.temp, 0.0)
        self.assertAlmostEqual(args_override.top_p, 0.8)
        self.assertEqual(args_override.top_k, 40)
        self.assertAlmostEqual(args_override.min_p, 0.02)

        # Canonical per-model defaults structs
        self.assertEqual(model_defaults_for_format("qwen4-packed-1"), QWEN4_DEFAULTS)
        self.assertEqual(QWEN4_DEFAULTS.sampling.temp, 1.0)
        self.assertAlmostEqual(QWEN4_DEFAULTS.sampling.top_p, 0.95)
        self.assertEqual(QWEN4_DEFAULTS.sampling.top_k, 20)
        self.assertEqual(QWEN4_DEFAULTS.sampling.min_p, 0.0)
        self.assertEqual(QWEN4_DEFAULTS.default_context, 262144)

        self.assertEqual(model_defaults_for_format("mistral5-nano-lamq-mixed-v1"), MISTRAL5_DEFAULTS)
        self.assertEqual(model_defaults_for_format("mistral5-nano-lamq-v1"), MISTRAL5_DEFAULTS)
        self.assertEqual(MISTRAL5_DEFAULTS.sampling.temp, 1.0)
        self.assertAlmostEqual(MISTRAL5_DEFAULTS.sampling.top_p, 1.0)
        self.assertEqual(MISTRAL5_DEFAULTS.sampling.top_k, 0)
        self.assertAlmostEqual(MISTRAL5_DEFAULTS.sampling.min_p, 0.005)
        self.assertEqual(MISTRAL5_DEFAULTS.default_context, 131072)

        self.assertEqual(model_defaults_for_format("inkling2-packed"), LEGACY_DEFAULTS)
        self.assertEqual(LEGACY_DEFAULTS.sampling.temp, 0.0)
        self.assertEqual(model_defaults_for_family("qwen4"), QWEN4_DEFAULTS)
        self.assertEqual(model_defaults_for_family("mistral5"), MISTRAL5_DEFAULTS)
        self.assertEqual(QWEN4_CATALOG[0].defaults, QWEN4_DEFAULTS)
        self.assertEqual(MISTRAL5_CATALOG[0].defaults, MISTRAL5_DEFAULTS)

        # Explicit 0.0 overrides non-zero default
        greedy = QWEN4_DEFAULTS.sampling.resolve(temp=0.0)
        self.assertEqual(greedy.temp, 0.0)
        self.assertAlmostEqual(greedy.top_p, 0.95)
        self.assertEqual(greedy.top_k, 20)


if __name__ == "__main__":
    unittest.main()
