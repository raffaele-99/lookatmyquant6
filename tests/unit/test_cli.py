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


if __name__ == "__main__":
    unittest.main()
