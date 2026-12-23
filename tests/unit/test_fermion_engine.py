"""Unit tests for the zero-dependency Fermion Research Neutrino-2 subprocess proxy engine."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from runtime_mlx.catalog import MlxLmVariant, lookup_mlx_lm_variant, resolve_variant_shorthand, scan_local_models
from runtime_mlx.model_config import NEUTRINO2_DEFAULTS, model_defaults_for_format
from runtime_mlx.runtime import detect_format
from runtime_mlx.server.app import ServerState, clear_engine_prompt_cache
from runtime_mlx.server.fermion_engine import (
    FERMION_NEUTRINO2_FORMAT,
    FermionNeutrino2Engine,
    find_fermion_binary,
    find_neutrino2_draft_weights,
    is_neutrino2_checkpoint,
    normalize_neutrino2_effort,
)
from runtime_mlx.server.management import (
    SUPPORTED_SERVE_FORMATS,
    _available_efforts_for_engine,
    _normalize_effort_for_engine,
    build_catalog_payload,
)
from runtime_mlx.server.protocols import ClientGone


class _MockFermionServer:
    """In-process OpenAI SSE mock matching `fermion serve neutrino-2` wire format."""

    def __init__(self, *, slow_stream: bool = False) -> None:
        self.slow_stream = slow_stream
        self.received_bodies: list[dict] = []
        self.reset_calls = 0

        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ready"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                clen = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                if self.path == "/api/reset":
                    parent.reset_calls += 1
                    body = b'{"ok":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/chat/completions":
                    parent.received_bodies.append(json.loads(raw.decode("utf-8")))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunks = [
                        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "Check local stores."}, "finish_reason": None}]},
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_n2_1",
                                                "type": "function",
                                                "function": {"name": "web_search", "arguments": '{"query":"Macquarie Centre"}'},
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_n2_bad",
                                                "type": "function",
                                                "function": {"name": "unknown_tool", "arguments": "{}"},
                                            },
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ]
                        },
                        {"choices": [{"index": 0, "delta": {"content": "Searching now."}, "finish_reason": None}]},
                        {
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {
                                "prompt_tokens": 42,
                                "completion_tokens": 18,
                                "total_tokens": 60,
                                "prompt_tokens_details": {"cached_tokens": 12},
                            },
                            "fermion_stats": {"decode_tok_s": 96.4},
                        },
                    ]
                    for ch in chunks:
                        if parent.slow_stream:
                            time.sleep(0.15)
                        try:
                            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            return
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestFermionNeutrino2Engine(unittest.TestCase):
    def test_catalog_detection_efforts_and_discovery(self) -> None:
        v = lookup_mlx_lm_variant("FermionResearch/Neutrino-2")
        self.assertIsInstance(v, MlxLmVariant)
        assert v is not None
        self.assertEqual(resolve_variant_shorthand("neutrino2"), v)
        self.assertEqual(resolve_variant_shorthand("neutrino-2"), v)
        self.assertEqual(v.defaults, NEUTRINO2_DEFAULTS)
        self.assertEqual(model_defaults_for_format(FERMION_NEUTRINO2_FORMAT), NEUTRINO2_DEFAULTS)
        self.assertIn(FERMION_NEUTRINO2_FORMAT, SUPPORTED_SERVE_FORMATS)

        class _FakeN2:
            fmt = FERMION_NEUTRINO2_FORMAT
            model_type = "neutrino2"

        self.assertEqual(_available_efforts_for_engine(_FakeN2()), ["off", "low", "medium", "high", "xhigh"])
        self.assertEqual(_normalize_effort_for_engine("none", _FakeN2()), "off")
        self.assertEqual(_normalize_effort_for_engine("max", _FakeN2()), "xhigh")
        self.assertEqual(_normalize_effort_for_engine("minimal", _FakeN2()), "low")
        self.assertEqual(normalize_neutrino2_effort("medium"), "medium")

        with TemporaryDirectory() as td:
            root = Path(td)
            hf_home = root / "huggingface"
            snap = hf_home / "hub" / "models--FermionResearch--Neutrino-2" / "snapshots" / "rev1"
            snap.mkdir(parents=True)
            (snap / "neutrino-2-mac.weights").write_bytes(b"weights")
            draft_snap = hf_home / "hub" / "models--FermionResearch--Neutrino-2-Draft" / "snapshots" / "rev1"
            draft_snap.mkdir(parents=True)
            (draft_snap / "neutrino-2-draft-mac.weights").write_bytes(b"draft")

            self.assertTrue(is_neutrino2_checkpoint(snap))
            self.assertEqual(detect_format(snap), FERMION_NEUTRINO2_FORMAT)
            self.assertEqual(find_neutrino2_draft_weights(hf_home=hf_home), draft_snap / "neutrino-2-draft-mac.weights")

            scanned = scan_local_models(hf_home)
            self.assertTrue(scanned["FermionResearch/Neutrino-2"]["downloaded"])
            self.assertEqual(scanned["FermionResearch/Neutrino-2"]["snapshot_path"], str(snap))

            # Binary discovery finds sibling `<hf_home>/../venvs/fermion/bin/fermion`.
            fbin = root / "venvs" / "fermion" / "bin" / "fermion"
            fbin.parent.mkdir(parents=True)
            fbin.write_text("#!/bin/sh\nexit 0\n")
            fbin.chmod(0o755)
            with patch.dict(os.environ, {"LAMQ_FERMION_BIN": ""}, clear=False), patch("shutil.which", return_value=None):
                self.assertEqual(find_fermion_binary(hf_home), fbin)

            # Catalog hides Neutrino-2 when neither weights nor fermion binary exist.
            empty_hf = root / "empty_hf"
            empty_hf.mkdir()
            state = ServerState(model="", model_id="", phase="unloaded")
            with patch.dict(os.environ, {"LAMQ_FERMION_BIN": ""}, clear=False), patch(
                "runtime_mlx.server.fermion_engine.find_fermion_binary", return_value=None
            ):
                cat_hidden = build_catalog_payload(state, hf_home=empty_hf)
            self.assertFalse(any(m["id"] == "FermionResearch/Neutrino-2" for m in cat_hidden["models"]))

            # Catalog includes Neutrino-2 as downloaded when weights are present.
            cat_shown = build_catalog_payload(state, hf_home=hf_home)
            n2_entries = [m for m in cat_shown["models"] if m["id"] == "FermionResearch/Neutrino-2"]
            self.assertEqual(len(n2_entries), 1)
            self.assertTrue(n2_entries[0]["downloaded"])

    def test_streaming_proxy_tools_cache_reset_and_cancel(self) -> None:
        mock = _MockFermionServer(slow_stream=False)
        try:
            with TemporaryDirectory() as td:
                mdir = Path(td)
                (mdir / "neutrino-2-mac.weights").write_bytes(b"w")
                args = argparse.Namespace(
                    model=str(mdir),
                    model_id="Neutrino-2",
                    context=None,
                    temp=None,
                    top_p=None,
                    top_k=None,
                    min_p=None,
                    reasoning_effort=None,
                    max_tokens=None,
                    seed=None,
                    capacity=100,
                )
                eng = FermionNeutrino2Engine(args, base_url=mock.base_url)
                self.assertEqual(eng.args.context, 131072)
                self.assertEqual(eng.args.temp, 0.6)
                self.assertEqual(eng.args.top_p, 0.95)
                self.assertEqual(eng.args.reasoning_effort, "medium")

                job = eng.prepare({
                    "messages": [{"role": "user", "content": "Check Macquarie Centre stores."}],
                    "reasoning_effort": "off",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "description": "Search web",
                                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                            },
                        }
                    ],
                })
                self.assertEqual(job["payload"]["reasoning_effort"], "none")

                events: list[tuple[str, object]] = []
                usage, fin = eng.run(job, lambda k, v: events.append((k, v)), lambda: False)
                self.assertEqual(fin, "tool_calls")
                self.assertEqual(usage["prompt_tokens"], 42)
                self.assertEqual(usage["completion_tokens"], 18)
                self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 12)
                self.assertAlmostEqual(eng.last_generation_tps or 0.0, 96.4, places=1)
                self.assertEqual([v for k, v in events if k == "reasoning"], ["Check local stores."])
                self.assertEqual([v for k, v in events if k == "content"], ["Searching now."])
                tool_evs = [v for k, v in events if k == "tool"]
                self.assertEqual(len(tool_evs), 1)
                self.assertEqual(tool_evs[0]["function"]["name"], "web_search")

                # Clear cache forwards to `/api/reset`.
                clear_engine_prompt_cache(eng)
                self.assertEqual(mock.reset_calls, 1)
                eng.close()
        finally:
            mock.close()

        # Cancellation mid-stream raises ClientGone cleanly.
        slow = _MockFermionServer(slow_stream=True)
        try:
            with TemporaryDirectory() as td:
                mdir = Path(td)
                (mdir / "neutrino-2-mac.weights").write_bytes(b"w")
                args = argparse.Namespace(
                    model=str(mdir),
                    model_id="Neutrino-2",
                    context=None,
                    temp=None,
                    top_p=None,
                    top_k=None,
                    min_p=None,
                    reasoning_effort=None,
                    max_tokens=None,
                    seed=None,
                    capacity=100,
                )
                eng = FermionNeutrino2Engine(args, base_url=slow.base_url)
                job = eng.prepare({"messages": [{"role": "user", "content": "hi"}]})
                seen = 0

                def _emit(_k, _v):
                    nonlocal seen
                    seen += 1

                with self.assertRaises(ClientGone):
                    eng.run(job, _emit, lambda: seen >= 1)
                eng.close()
        finally:
            slow.close()


if __name__ == "__main__":
    unittest.main()
