"""Tests for `lamq serve` (runtime_mlx/server.py) that need no model weights."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_mlx.server import (
    MAX_REQUEST_BYTES, SPECIAL, BoundedHTTPServer, Engine, OutputParser, RequestError,
    anthropic_to_openai, apply_repetition_guard, make_handler, normalize_messages, responses_to_openai,
)  # noqa: E402

IDS = {k: 1000 + i for i, k in enumerate(SPECIAL)}
NAMES = {v: SPECIAL[k] for k, v in IDS.items()}


class ByteTokenizer:
    """Ids < 256 are raw bytes (so a multi-byte character can split across tokens); 1000+ are specials."""

    def encode(self, s: str) -> list[int]:
        out, i = [], 0
        while i < len(s):
            for k, name in SPECIAL.items():
                if s.startswith(name, i):
                    out.append(IDS[k])
                    i += len(name)
                    break
            else:
                out.extend(s[i].encode())
                i += 1
        return out

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) -> str:
        out, buf = [], b""
        for t in ids:
            if t in NAMES:
                out.append(buf.decode(errors="replace") + NAMES[t])
                buf = b""
            else:
                buf += bytes([t])
        return "".join(out) + buf.decode(errors="replace")


def parse(text: str, tool_names=()):
    tok = ByteTokenizer()
    p = OutputParser(tok, IDS, tool_names)
    events = []
    for t in tok.encode(text):
        events += p.feed(t)
        if p.done:
            break
    events += p.close()
    reasoning = "".join(e[1] for e in events if e[0] == "reasoning")
    content = "".join(e[1] for e in events if e[0] == "content")
    tools = [e[1]["function"] for e in events if e[0] == "tool"]
    return reasoning, content, tools, p.finish


def test_output_parser() -> None:
    r, c, t, f = parse("<|message_model|><|content_thinking|>First.<|end_message|><|message_model|><|content_thinking|>Second."
                       "<|end_message|><|message_model|><|content_text|>café ☕ 日本 🎉<|end_message|><|content_model_end_sampling|>")
    assert (r, c, t, f) == ("First.\n\nSecond.", "café ☕ 日本 🎉", [], "stop"), (r, c, t, f)

    r, c, t, f = parse('<|message_model|><|content_thinking|>Read it.<|end_message|><|message_model|>read<|content_invoke_tool_json|>'
                       '{"name":"read","args":{"path":"a b/ü.py"}}<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{}', {"read"})
    assert r == "Read it." and c == "" and f == "tool_calls"
    assert t == [{"name": "read", "arguments": '{"path": "a b/ü.py"}'}], "stops after the first tool call"

    assert parse("bare text, no header<|content_model_end_sampling|>")[1] == "bare text, no header"
    assert parse("<|message_model|><|content_text|>hi<|end_message|><|message_user|>imagined turn")[1] == "hi"


def test_tool_calls_require_a_complete_declared_json_frame() -> None:
    model, tool, end, eos = (SPECIAL[k] for k in ("model", "tool_json", "end", "eos"))
    text = model + SPECIAL["text"] + "Continuing normally." + end + eos
    declared = {"read", "list"}
    for header, body in (
        ("read", '{"path":"x"}'),
        ("read", '{"name":"read","args":{"path":"x"}}'),
        ("read", '{"arguments":{"path":"x"}}'),
        ("", '{"name":"read","arguments":{"path":"x"}}'),
    ):
        r, c, calls, finish = parse(model + header + tool + body + end, declared)
        assert (r, c, calls, finish) == ("", "", [{"name": "read", "arguments": '{"path": "x"}'}], "tool_calls")

    for header, body, marker, names in (
        ("read", '{"path":"x"}', tool, set()),
        ("other", '{"path":"x"}', tool, declared),
        ("read", '{"name":"list","args":{}}', tool, declared),
        ("read", "not JSON", tool, declared),
        ("read", '{"name":"read","args":{}', tool, declared),
        ("read", '["x"]', tool, declared),
        ("read", '{"name":"read","args":null}', tool, declared),
        ("read", '{"name":"read","args":[]}', tool, declared),
        ("read", '{"value":NaN}', tool, declared),
        ("read", '{"value":1e400}', tool, declared),
        ("read", r'{"value":"\ud800"}', tool, declared),
        ("read", '{"path":"x"}', SPECIAL["tool_text"], declared),
    ):
        assert parse(model + header + marker + body + end + text, names) == ("", "Continuing normally.", [], "stop")
    incomplete = model + "read" + tool + '{"path":"x"}'
    assert parse(incomplete, declared)[2:] == ([], "stop")
    assert parse(incomplete + eos, declared)[2:] == ([], "stop")
    assert parse(incomplete + text, declared)[1:] == ("Continuing normally.", [], "stop")


def test_prepare_carries_only_declared_tool_names() -> None:
    engine = Engine.__new__(Engine)
    engine.args = SimpleNamespace(context=64, max_tokens=16, reasoning_effort="none", temp=0.0, top_p=1.0)
    engine.tok = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    engine.m = SimpleNamespace(lm_head=SimpleNamespace(order_mx=SimpleNamespace(size=1024)))
    req = {"messages": [{"role": "user", "content": "Hello."}]}
    assert engine.prepare(req)["tool_names"] == set()
    assert engine.prepare(dict(req, tools=[{"type": "function", "function": {"name": "read"}}]))["tool_names"] == {"read"}
    for tools in ({}, [{}], [{"type": "function", "function": {"name": []}}]):
        try:
            engine.prepare(dict(req, tools=tools))
        except RequestError as e:
            assert e.status == 400
        else:
            raise AssertionError("invalid tool declaration")


def test_normalize_messages() -> None:
    out = normalize_messages([
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None, "reasoning_content": "think",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "x"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "data"},
    ])
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1]["content"] == "ab"
    assert out[2]["content"] == "" and out[2]["reasoning_content"] == "think"
    assert out[2]["tool_calls"][0]["function"]["arguments"] == {"path": "x"}
    assert out[3] == {"role": "tool", "content": "data", "tool_call_id": "c1"}
    for bad in ([], [{"role": "wizard", "content": "x"}]):
        try:
            normalize_messages(bad)
            raise AssertionError("expected RequestError")
        except RequestError as e:
            assert e.status == 400


class FakeEngine:
    args = SimpleNamespace(context=4096)

    def prepare(self, req):
        if req.get("messages") == "too long":
            raise RequestError(400, "the request exceeds the available context size, try increasing it", "exceed_context_size_error")
        return {"want_tool": bool(req.get("tools"))}

    def render(self, req):
        return req["messages"][0]["content"]

    def tokenize(self, content, add_special):
        return list(content.encode()) + ([999] if add_special else [])

    def run(self, job, emit, gone):
        emit("reasoning", "thinking")
        if job["want_tool"]:
            emit("tool", {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "x"}'}})
            finish = "tool_calls"
        else:
            emit("content", "Hello")
            emit("content", " world")
            finish = "stop"
        return {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 4}}, finish


def test_http_round_trip() -> None:
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), "inkling-test"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method, path, body=None, headers=None):
        return _call(port, method, path, body, headers)

    try:
        assert json.loads(call("GET", "/health")[2]) == {"status": "ok"}
        models = json.loads(call("GET", "/v1/models")[2])
        assert models["data"][0]["id"] == "inkling-test" and models["data"][0]["context_length"] == 4096
        assert call("GET", "/nope")[0] == 404
        assert call("GET", "/v1/models", headers={"Origin": "https://example.invalid"})[0] == 403
        assert call("GET", "/v1/models", headers={"Host": "example.invalid"})[0] == 403
        assert call("POST", "/tokenize", {"content": "hi"}, headers={"Content-Type": "text/plain"})[0] == 415
        assert call("POST", "/tokenize", {}, headers={"Content-Length": str(MAX_REQUEST_BYTES + 1)})[0] == 413
        assert call("POST", "/tokenize", {"content": []})[0] == 400
        assert json.loads(call("POST", "/tokenize", {"content": "abc", "add_special": True})[2]) == {"tokens": [97, 98, 99, 999]}
        assert json.loads(call("POST", "/apply-template", {"messages": [{"content": "hello"}]})[2]) == {"prompt": "hello"}

        st, _, data = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        r = json.loads(data)
        msg = r["choices"][0]["message"]
        assert st == 200 and msg["content"] == "Hello world" and msg["reasoning_content"] == "thinking"
        assert r["choices"][0]["finish_reason"] == "stop" and r["usage"]["prompt_tokens_details"]["cached_tokens"] == 4

        st, ctype, data = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "read"}}],
                                                                "stream": True, "stream_options": {"include_usage": True}})
        assert st == 200 and ctype == "text/event-stream"
        lines = [ln[6:] for ln in data.decode().split("\n") if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        events = [json.loads(x) for x in lines[:-1]]
        deltas = [e["choices"][0]["delta"] for e in events if e["choices"]]
        assert deltas[0] == {"role": "assistant", "content": ""}
        assert {"reasoning_content": "thinking"} in deltas
        tc = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
        assert tc == [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "x"}'}, "index": 0}]
        assert [e["choices"][0]["finish_reason"] for e in events if e["choices"]][-1] == "tool_calls"
        assert events[-1]["choices"] == [] and events[-1]["usage"]["total_tokens"] == 13

        st, _, data = call("POST", "/v1/chat/completions", {"messages": "too long", "stream": True})
        err = json.loads(data)["error"]
        assert st == 400 and err["type"] == "exceed_context_size_error" and "exceeds the available context size" in err["message"]
    finally:
        srv.shutdown()
        srv.server_close()


def _call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request(method, path, None if body is None else json.dumps(body),
                  {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()
    finally:
        c.close()


def test_qwen4_alias_follows_the_current_model() -> None:
    messages = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32}
    for primary, context, effort, expected in (
        ("qwen4-35b", 4096, "medium", "high"),
        ("Swift-Qwen4", 262144, "max", "xhigh"),
        ("Qwen4", 8192, "none", "off"),
    ):
        engine = FakeEngine()
        engine.fmt = "qwen4-packed-1"
        engine.args = SimpleNamespace(context=context, reasoning_effort=effort)
        with BoundedHTTPServer(("127.0.0.1", 0), make_handler(engine, primary, ui=True)) as srv:
            threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
            port = srv.server_port
            origin = {"Origin": f"http://127.0.0.1:{port}"}
            try:
                for path in ("/models", "/v1/models"):
                    models = json.loads(_call(port, "GET", path)[2])["data"]
                    ids = [primary] if primary == "Qwen4" else [primary, "Qwen4"]
                    assert [m["id"] for m in models] == ids
                    for model in models:
                        assert model["context_length"] == context
                        assert model["reasoning"] is True
                        assert model["reasoning_efforts"] == ["off", "low", "high", "xhigh"]
                        assert model["default_reasoning_effort"] == expected

                for route, body in (("chat/completions", messages), ("messages", messages), ("responses", {"input": "hi"})):
                    path = f"/v1/{route}"
                    req = dict(body, model="Qwen4")
                    status, _, raw = _call(port, "POST", path, req, origin)
                    assert status == 200 and json.loads(raw)["model"] == "Qwen4"
                    status, _, raw = _call(port, "POST", path, dict(req, stream=True), origin)
                    assert status == 200
                    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: {")]
                    first = events[0]
                    assert first.get("response", first.get("message", first))["model"] == "Qwen4"

                # The alias is request-local. Other clients still see the primary ID.
                for name in (primary, "unknown"):
                    status, _, raw = _call(port, "POST", "/v1/chat/completions", dict(messages, model=name))
                    assert status == 200 and json.loads(raw)["model"] == primary
                assert _call(port, "POST", "/v1/chat/completions", dict(messages, model="stale"), origin)[0] == 409
            finally:
                srv.shutdown()


def test_network_auth_and_generation_admission():
    entered, release = threading.Event(), threading.Event()

    class BlockingEngine(FakeEngine):
        def run(self, job, emit, gone):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test timed out")
            return super().run(job, emit, gone)

    engine = BlockingEngine()
    try:
        make_handler(engine, "test", loopback=False)
    except ValueError:
        pass
    else:
        raise AssertionError("network listener must require a key")

    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(engine, "test", api_key="test-key", loopback=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    auth = {"Authorization": "Bearer test-key"}
    job = {"messages": [{"role": "user", "content": "hello"}]}
    responses = []
    worker = threading.Thread(target=lambda: responses.append(_call(port, "POST", "/v1/chat/completions", job, auth)))
    try:
        assert _call(port, "GET", "/health")[0] == 401
        assert _call(port, "GET", "/health", headers=auth)[0] == 200
        assert _call(port, "POST", "/tokenize", {"content": "abc"})[0] == 401
        worker.start()
        assert entered.wait(5)
        assert _call(port, "POST", "/v1/chat/completions", job, auth)[0] == 503
        release.set()
        worker.join()
        assert responses[0][0] == 200
        assert _call(port, "POST", "/v1/chat/completions", job, auth)[0] == 200
    finally:
        release.set()
        if worker.ident is not None:
            worker.join()
        srv.shutdown()
        srv.server_close()


def test_ui_page_and_same_origin_requests(tmp_path):
    from runtime_mlx.server import UI_DIR, UI_PAGE

    job = {"messages": [{"role": "user", "content": "hi"}]}
    if UI_PAGE.is_file():
        ui_dir = UI_DIR
    else:
        ui_dir = tmp_path / "ui"
        ui_dir.mkdir()
        (ui_dir / "index.html").write_text(
            '<!doctype html><html><head></head><body><script type="module" src="/ui/app.js"></script></body></html>',
            encoding="utf-8",
        )
        (ui_dir / "app.js").write_text("export const ok = true;\n", encoding="utf-8")

    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), "test", ui_dir=ui_dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    own = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
    try:
        # Without --ui nothing changes: no page, no /ui assets, and even this server's own origin is refused.
        assert _call(port, "GET", "/")[0] == 404
        assert _call(port, "GET", "/ui/app.js")[0] == 404
        assert _call(port, "POST", "/v1/chat/completions", job, own)[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()

    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), "test", ui=True, ui_dir=ui_dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    own = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
    try:
        st, ctype, page = _call(port, "GET", "/")
        assert st == 200 and ctype == "text/html; charset=utf-8" and b"/ui/app.js" in page
        st_js, ctype_js, _ = _call(port, "GET", "/ui/app.js", headers=own)
        assert st_js == 200 and ctype_js == "application/javascript; charset=utf-8"
        # Verify UI page uses Referrer-Policy: same-origin and strict script-src 'self' CSP.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/")
            resp = conn.getresponse()
            resp.read()
            assert resp.getheader("Referrer-Policy") == "same-origin"
            csp = resp.getheader("Content-Security-Policy") or ""
            assert "script-src 'self'" in csp and "unsafe-inline" not in csp
        finally:
            conn.close()
        assert _call(port, "GET", "/", headers={"Host": "example.invalid"})[0] == 403

        st, _, data = _call(port, "POST", "/v1/chat/completions", job, own)
        assert st == 200 and json.loads(data)["choices"][0]["message"]["content"] == "Hello world"
        # Safari/WebKit same-origin POST fallback when Origin is stripped to "null" alongside unforgeable Sec-Fetch-Site: same-origin
        assert _call(port, "POST", "/v1/chat/completions", job, {"Origin": "null", "Sec-Fetch-Site": "same-origin"})[0] == 200
        assert _call(port, "POST", "/v1/chat/completions", job, {"Origin": "null", "Sec-Fetch-Site": "Same-Origin"})[0] == 200
        assert _call(port, "POST", "/v1/chat/completions", {**job, "model": "test"}, own)[0] == 200
        old_chat = {**job, "model": "previous-model"}
        st, _, data = _call(port, "POST", "/v1/chat/completions", old_chat, own)
        assert st == 409 and json.loads(data)["error"]["type"] == "model_changed"
        assert _call(port, "POST", "/v1/chat/completions", old_chat)[0] == 200
        assert _call(port, "GET", "/v1/models", headers={"Origin": f"http://127.0.0.1:{port}"})[0] == 200
        ipv6 = {"Host": f"[::1]:{port}", "Origin": f"http://[::1]:{port}"}
        assert _call(port, "GET", "/v1/models", headers=ipv6)[0] == 200

        refused = [
            {"Origin": "https://example.invalid"},
            {"Origin": "null"},
            {"Origin": "null", "Sec-Fetch-Site": "cross-site"},
            {"Origin": "null", "Sec-Fetch-Site": "same-site"},
            {"Origin": "null", "Sec-Fetch-Site": "none"},
            {"Origin": f"https://127.0.0.1:{port}"},
            {"Origin": f"http://localhost:{port}"},  # does not name the Host the request was sent to
            {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "cross-site"},
            {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-site"},
            # A rebinding name: Origin and Host agree, but the Host is not loopback.
            {"Origin": f"http://rebind.example.invalid:{port}", "Host": f"rebind.example.invalid:{port}"},
        ]
        for headers in refused:
            assert _call(port, "POST", "/v1/chat/completions", job, headers)[0] == 403, headers
    finally:
        srv.shutdown()
        srv.server_close()

    # On a network listener the page loads without the key, but its API calls still need it.
    srv = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(FakeEngine(), "test", api_key="test-key", loopback=False, ui=True, ui_dir=ui_dir),
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    own = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
    try:
        assert _call(port, "GET", "/")[0] == 200
        assert _call(port, "POST", "/v1/chat/completions", job, own)[0] == 401
        assert _call(port, "POST", "/v1/chat/completions", job, {**own, "Authorization": "Bearer test-key"})[0] == 200
        assert _call(port, "GET", "/health", headers={"Origin": "https://example.invalid", "Authorization": "Bearer test-key"})[0] == 403

        # A TLS proxy preserves the browser's Host while forwarding HTTP to the backend.
        public = {"Host": "chat.example.test:8443", "Origin": "https://chat.example.test:8443",
                  "Sec-Fetch-Site": "same-origin"}
        auth = {"Authorization": "Bearer test-key"}
        assert _call(port, "GET", "/", headers={"Host": public["Host"]})[0] == 200
        assert _call(port, "POST", "/v1/chat/completions", job, public)[0] == 401
        assert _call(port, "POST", "/v1/chat/completions", job, {**public, **auth})[0] == 200
        default_tls = {"Host": "chat.example.test:443", "Origin": "https://chat.example.test"}
        assert _call(port, "GET", "/v1/models", headers={**default_tls, **auth})[0] == 200
        for origin in ("http://chat.example.test:8443", "https://chat.example.test", "https://other.example.test:8443"):
            assert _call(port, "POST", "/v1/chat/completions", job, {**public, **auth, "Origin": origin})[0] == 403
        assert _call(port, "GET", "/health", headers={"Host": public["Host"], **auth})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_engine_keeps_a_model_thread_across_clients():
    class ThreadEngine(Engine):
        def _load(self, args):
            self.model_thread = threading.current_thread()

        def _run(self, job, emit, gone):
            return threading.current_thread()

    engine = ThreadEngine(None)
    threads = []
    try:
        for _ in range(2):
            client = threading.Thread(target=lambda: threads.append(engine.run(None, None, None)))
            client.start()
            client.join()
        assert threads == [engine.model_thread, engine.model_thread]
    finally:
        engine.close()
    assert not engine.model_thread.is_alive()


def test_anthropic_messages_endpoint() -> None:
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), "inkling-test", api_key="secret", loopback=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    hdr = {"x-api-key": "secret"}
    try:
        # Translation check: system blocks, tool_use, mixed tool_result + text user turn
        oai = anthropic_to_openai({
            "system": [{"type": "text", "text": "Be terse."}],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "tool_use", "id": "tu_1", "name": "read", "input": {"path": "a.py"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "print(1)"},
                    {"type": "text", "text": "now explain"},
                ]},
            ],
            "tools": [{"name": "read", "description": "read file", "input_schema": {"type": "object"}}],
            "thinking": {"type": "disabled"},
            "max_tokens": 64,
        })
        assert oai["messages"][0] == {"role": "system", "content": "Be terse."}
        assert oai["messages"][2]["reasoning_content"] == "plan"
        assert oai["messages"][3] == {"role": "tool", "tool_call_id": "tu_1", "content": "print(1)"}
        assert oai["messages"][4] == {"role": "user", "content": "now explain"}
        assert oai["reasoning_effort"] == "none"
        assert oai["tools"][0]["function"]["name"] == "read"

        # Auth check: rejected without key, accepted with x-api-key
        assert _call(port, "POST", "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})[0] == 401
        st, _, data = _call(port, "POST", "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32}, hdr)
        assert st == 200
        body = json.loads(data)
        assert body["type"] == "message" and body["stop_reason"] == "end_turn"
        assert body["content"] == [{"type": "thinking", "thinking": "thinking"}, {"type": "text", "text": "Hello world"}]
        assert body["usage"] == {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 4}

        # Streaming with tool_use
        st, ctype, data = _call(port, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "read", "input_schema": {"type": "object"}}],
            "stream": True,
        }, hdr)
        assert st == 200 and ctype == "text/event-stream"
        ev_names = [ln[7:] for ln in data.decode().splitlines() if ln.startswith("event: ")]
        assert ev_names[0] == "message_start" and ev_names[-1] == "message_stop"
        assert "content_block_start" in ev_names and "message_delta" in ev_names
        assert '"tool_use"' in data.decode() and '"input_json_delta"' in data.decode()
    finally:
        srv.shutdown()
        srv.server_close()


def test_openai_responses_endpoint() -> None:
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine(), "inkling-test"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    try:
        oai = responses_to_openai({
            "instructions": "Use tools carefully.",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "inspect"}]},
                {"type": "reasoning", "summary": [{"text": "checking"}]},
                {"type": "function_call", "call_id": "fc_1", "name": "read", "arguments": '{"path":"x"}'},
                {"type": "function_call_output", "call_id": "fc_1", "output": "ok"},
            ],
            "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
            "reasoning": {"effort": "low"},
            "max_output_tokens": 128,
        })
        assert oai["messages"][0] == {"role": "system", "content": "Use tools carefully."}
        assert oai["messages"][2]["tool_calls"][0]["function"]["name"] == "read"
        assert oai["messages"][2]["reasoning_content"] == "checking"
        assert oai["messages"][3] == {"role": "tool", "tool_call_id": "fc_1", "content": "ok"}
        assert oai["reasoning_effort"] == "low" and oai["max_tokens"] == 128

        st, _, data = _call(port, "POST", "/v1/responses", {"input": "hi"})
        assert st == 200
        body = json.loads(data)
        assert body["object"] == "response" and body["status"] == "completed" and body["output_text"] == "Hello world"
        assert [it["type"] for it in body["output"]] == ["reasoning", "message"]
        assert body["usage"]["input_tokens_details"]["cached_tokens"] == 4

        st, ctype, data = _call(port, "POST", "/v1/responses", {
            "input": "hi",
            "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}],
            "stream": True,
        })
        assert st == 200 and ctype == "text/event-stream"
        txt = data.decode()
        assert "event: response.created" in txt and "event: response.completed" in txt
        assert "event: response.function_call_arguments.delta" in txt
    finally:
        srv.shutdown()
        srv.server_close()


def test_repetition_guard() -> None:
    def make_loop(n, *, result="ok", vary_cmd=False):
        msgs = [{"role": "user", "content": "fix bug"}]
        for i in range(n):
            cmd = f"step_{i}_unique_{chr(97 + i)}" if vary_cmd else f"echo end{i}"
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": {"cmd": cmd}}}],
            })
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": result})
        return msgs

    # 5 calls -> no trigger
    m5 = make_loop(5)
    out5, info5 = apply_repetition_guard(m5)
    assert info5 is None and out5 is m5

    # 6 near-identical calls (digits ignored) + short output -> triggers without mutating input
    m6 = make_loop(6)
    out6, info6 = apply_repetition_guard(m6, endpoint="messages")
    assert info6 == {"tool": "bash", "streak": 6, "endpoint": "messages"}
    assert len(m6) == 13 and len(out6) == 14
    assert out6[-1]["role"] == "user" and "bash" in out6[-1]["content"] and "6 times" in out6[-1]["content"]

    # Long tool result (> 200 chars) -> no trigger
    m_long = make_loop(6, result="x" * 201)
    assert apply_repetition_guard(m_long)[1] is None

    # Distinct non-digit args -> no trigger
    m_var = make_loop(6, vary_cmd=True)
    assert apply_repetition_guard(m_var)[1] is None


def test_disk_prompt_cache_delta_round_trip() -> None:
    import tempfile
    import mlx.core as mx
    from runtime_mlx.legacy.inkling.model import Inkling2Cache, Inkling2Config
    from runtime_mlx.legacy.inkling.prompt_cache import DiskPromptCache

    class TinyModel:
        def __init__(self, tmp: Path):
            self.packed_dir = tmp / "model"
            self.packed_dir.mkdir(exist_ok=True)
            (self.packed_dir / "manifest.json").write_text('{"v":1}')
            self.cfg = Inkling2Config(
                hidden_size=16, num_hidden_layers=2, vocab_size=64, unpadded_vocab_size=64,
                num_attention_heads=2, num_key_value_heads=2, head_dim=8, d_rel=4, rel_extent=8,
                local_layer_ids=(0,), sliding_window_size=4, n_layers_per_attn_res_block=2,
                n_routed_experts=2, num_experts_per_tok=1, intermediate_size=8,
                loop_start=1, loop_end=1, loop_passes=1,
            )

        def make_cache(self):
            return Inkling2Cache(self.cfg)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        model = TinyModel(root)
        slot_dir = root / "slots"
        dc = DiskPromptCache(slot_dir, max_entries=1, min_tokens=4, max_disk_gb=1.0)
        dc._owner = (model, None)

        # Save base snapshot at 6 tokens
        c1 = model.make_cache()
        c1.seq_len = 6
        c1.kv_is_sliding = [True, False]
        c1.keys = [mx.arange(2 * 4 * 8, dtype=mx.float32).reshape(1, 2, 4, 8),
                   mx.arange(2 * 6 * 8, dtype=mx.float32).reshape(1, 2, 6, 8)]
        c1.values = [c1.keys[0] + 1.0, c1.keys[1] + 2.0]
        c1.conv_states[0][0] = mx.ones((1, 3, 16), dtype=mx.float32)
        dc._store([1, 2, 3, 4, 5, 6], c1, None)

        # Save delta extension at 9 tokens
        c2 = model.make_cache()
        c2.seq_len = 9
        c2.kv_is_sliding = [True, False]
        k_tail = mx.arange(2 * 3 * 8, dtype=mx.float32).reshape(1, 2, 3, 8) + 100.0
        v_tail = k_tail + 5.0
        c2.keys = [c1.keys[0] + 10.0, mx.concatenate([c1.keys[1], k_tail], axis=2)]
        c2.values = [c1.values[0] + 10.0, mx.concatenate([c1.values[1], v_tail], axis=2)]
        c2.conv_states[0][0] = mx.ones((1, 3, 16), dtype=mx.float32) * 3.0
        dc._store([1, 2, 3, 4, 5, 6, 7, 8, 9], c2, None)

        metas = sorted(slot_dir.glob("*.meta.json"))
        assert len(metas) == 2
        m_list = [json.loads(p.read_text()) for p in metas]
        assert any(m["parent_id"] is not None and m["delta_starts"] == [0, 6] for m in m_list)

        # Simulate server restart with a brand new DiskPromptCache
        dc2 = DiskPromptCache(slot_dir, max_entries=2, min_tokens=4, max_disk_gb=1.0)
        dc2._owner = (model, None)
        hit = dc2._match([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], drafting=False)
        assert hit is not None and hit["tokens"] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        rc = hit["cache"]
        assert rc.seq_len == 9
        assert float(mx.abs(rc.keys[1] - c2.keys[1]).max()) == 0.0
        assert float(mx.abs(rc.values[1] - c2.values[1]).max()) == 0.0
        assert float(mx.abs(rc.keys[0] - c2.keys[0]).max()) == 0.0
        assert float(mx.abs(rc.conv_states[0][0] - c2.conv_states[0][0]).max()) == 0.0


def test_continuous_batch_server_wiring() -> None:
    import argparse
    import queue as _queue
    from runtime_mlx.server import add_serve_args

    ap = argparse.ArgumentParser()
    add_serve_args(ap)
    d0 = ap.parse_args(["fake_model"])
    assert (d0.max_batch, d0.prefill_step, d0.dspark_max_batch, d0.no_prefix_cache) == (32, 512, 4, False)
    d1 = ap.parse_args(["fake_model", "--max-batch", "16", "--prefill-step", "256", "--dspark-max-batch", "2", "--no-prefix-cache"])
    assert (d1.max_batch, d1.prefill_step, d1.dspark_max_batch, d1.no_prefix_cache) == (16, 256, 2, True)

    engine = Engine.__new__(Engine)
    engine.args = SimpleNamespace(
        context=128, max_tokens=32, reasoning_effort="medium",
        temp=0.0, top_p=1.0, prefill_chunk=-1, no_repeat_guard=True,
    )
    engine.tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2, 3])
    engine.hf = ByteTokenizer()
    engine.ids = dict(IDS)
    engine.m = SimpleNamespace(cfg=SimpleNamespace(loop_passes=3), lm_head=SimpleNamespace(order_mx=SimpleNamespace(size=1024)))
    engine.drafter = None
    engine.prompt_cache = None

    class FakeScheduler:
        def __init__(self):
            self.submitted = []

        def submit(self, job, gone):
            self.submitted.append(job)
            q: _queue.Queue = _queue.Queue()
            q.put(("meta", {"prompt_cached_tokens": 64, "prefill_s": 0.01}))
            for tok in engine.hf.encode(SPECIAL["model"] + SPECIAL["text"] + "batched" + SPECIAL["end"] + SPECIAL["eos"]):
                q.put(("tok", tok))
            q.put(("done", {"prompt_cached_tokens": 64, "prefill_s": 0.01, "aborted": False}))
            return q

    engine.scheduler = FakeScheduler()
    job = engine.prepare({"messages": [{"role": "user", "content": "Hello."}]})
    emitted: list[tuple] = []
    usage, finish = engine.run(job, lambda k, v: emitted.append((k, v)), lambda: False)
    assert finish == "stop" and "".join(v for k, v in emitted if k == "content") == "batched"
    assert usage["prompt_tokens_details"]["cached_tokens"] == 64

    # Concurrent HTTP admission: max_concurrent=4 admits 4 simultaneous requests with HTTP 200 and 503s the 5th
    entered_count = [0]
    all_entered = threading.Event()
    release = threading.Event()
    mu = threading.Lock()

    class ConcurrentFakeEngine(FakeEngine):
        max_concurrent = 4

        def run(self, job, emit, gone):
            with mu:
                entered_count[0] += 1
                if entered_count[0] == 4:
                    all_entered.set()
            if not release.wait(10):
                raise RuntimeError("timed out waiting for concurrent barrier")
            return super().run(job, emit, gone)

    srv = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(ConcurrentFakeEngine(), "inkling-batch"),
        max_connections=24,
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    job_body = {"messages": [{"role": "user", "content": "hi"}]}
    results: list[int] = [0] * 4
    threads = []
    try:
        for i in range(4):
            def _run_i(idx=i):
                results[idx] = _call(port, "POST", "/v1/chat/completions", job_body)[0]
            t = threading.Thread(target=_run_i)
            t.start()
            threads.append(t)
        assert all_entered.wait(5), f"expected 4 concurrent requests admitted, got {entered_count[0]}"
        assert _call(port, "POST", "/v1/chat/completions", job_body)[0] == 503
        release.set()
        for t in threads:
            t.join()
        assert results == [200, 200, 200, 200], results
    finally:
        release.set()
        for t in threads:
            t.join()
        srv.shutdown()
        srv.server_close()


def test_qwen4_output_parser_and_effort() -> None:
    from runtime_mlx.server import Qwen4OutputParser, _qwen4_effort

    # Reasoning effort mapping for Qwen4 chat template (off, low, high, xhigh)
    assert _qwen4_effort("none") == "off"
    assert _qwen4_effort("off") == "off"
    assert _qwen4_effort("minimal") == "low"
    assert _qwen4_effort("low") == "low"
    assert _qwen4_effort("medium") == "high"
    assert _qwen4_effort("high") == "high"
    assert _qwen4_effort("xhigh") == "xhigh"
    assert _qwen4_effort("max") == "xhigh"
    assert _qwen4_effort(0.0) == "off"
    assert _qwen4_effort(0.25) == "low"
    assert _qwen4_effort(0.7) == "high"
    assert _qwen4_effort(0.95) == "xhigh"

    class Q4Tok:
        def __init__(self):
            self.vocab = {
                1: "plan ", 2: "step", 3: "Answer: ", 4: "391",
                5: "<function=add>\n<parameter=a>\n17\n</parameter>\n<parameter=b>\n23\n</parameter>\n</function>",
                6: "</thi", 7: "nk>hi",
                248046: "<|im_end|>", 248058: "<tool_call>", 248059: "</tool_call>",
                248068: "<think>", 248069: "</think>",
            }
            self.rev = {v: k for k, v in self.vocab.items()}

        def convert_tokens_to_ids(self, s):
            return self.rev.get(s, -1)

        def decode(self, ids, **_kw):
            return "".join(self.vocab[i] for i in ids)

    tok = Q4Tok()
    # 1. Thinking pre-opened by template, special token </think>, then content, then EOS
    p = Qwen4OutputParser(tok, {248046}, set(), starts_in_think=True)
    evs = []
    for t in [1, 2, 248069, 3, 4, 248046]:
        evs.extend(p.feed(t))
    evs.extend(p.close())
    assert p.done and p.finish == "stop", (p.done, p.finish)
    assert "".join(v for k, v in evs if k == "reasoning") == "plan step", evs
    assert "".join(v for k, v in evs if k == "content") == "Answer: 391", evs

    # 2. Effort=off (starts outside think), XML tool call with typed JSON args
    p2 = Qwen4OutputParser(tok, {248046}, {"add"}, starts_in_think=False)
    evs2 = []
    for t in [248058, 5, 248059, 248046]:
        evs2.extend(p2.feed(t))
    evs2.extend(p2.close())
    assert p2.done and p2.finish == "tool_calls", (p2.done, p2.finish)
    tools = [v for k, v in evs2 if k == "tool"]
    assert len(tools) == 1, tools
    assert tools[0]["function"]["name"] == "add"
    assert json.loads(tools[0]["function"]["arguments"]) == {"a": 17, "b": 23}

    # 3. Partial </think> split across text chunks
    p3 = Qwen4OutputParser(tok, {248046}, set(), starts_in_think=True)
    evs3 = []
    for t in [1, 6, 7, 248046]:
        evs3.extend(p3.feed(t))
    evs3.extend(p3.close())
    assert "".join(v for k, v in evs3 if k == "reasoning") == "plan ", evs3
    assert "".join(v for k, v in evs3 if k == "content") == "hi", evs3


def test_qwen4_streams_partial_tags_and_large_tool_arguments() -> None:
    from runtime_mlx.server import Qwen4OutputParser

    class Tokens:
        pieces = ('1 < 2 <<thi', 'nk>plan</th', 'ink><tool_', 'call>', '{"name":"count","arguments":{"text":"',
                  '🍏', '"}}', '</tool_call>', 'done<', '<tool_call>')

        def convert_tokens_to_ids(self, token):
            return self.pieces.index(token) if token in self.pieces else -1

        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)

    parser = Qwen4OutputParser(Tokens(), {100}, {"count"}, starts_in_think=False)
    ids = [0, 1, 2, 3, 4] + [5] * 8192 + [6, 7, 9, 4, 5, 6, 7, 8, 100]
    events = [event for i in ids for event in parser.feed(i)] + parser.close()
    assert "".join(v for k, v in events if k == "content") == "1 < 2 <done<"
    assert "".join(v for k, v in events if k == "reasoning") == "plan"
    args = [json.loads(v["function"]["arguments"]) for k, v in events if k == "tool"]
    assert args == [{"text": "🍏" * 8192}, {"text": "🍏"}]


def test_qwen4_serve_args_and_engine_wiring() -> None:
    import argparse
    from unittest.mock import patch
    from runtime_mlx.server import Engine, add_serve_args

    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args([
        "qwen4-split", "--router-mode", "fast", "--ple-ram-mb", "128", "--reasoning-effort", "off",
    ])
    assert args.router_mode == "fast"
    assert args.ple_ram_mb == 128.0
    assert args.reasoning_effort == "off"

    # Verify Engine._load + prepare + _run + HTTP round-trip on a qwen4-packed-1-split model
    class FakeQ4Tok:
        eos_token_id = 248046
        chat_template = "{% if reasoning_effort not in ('xhigh','high','low','off') %}{{ raise_exception('bad') }}{% endif %}"

        def __init__(self):
            self.vocab = {10: "thought", 11: "OK", 248069: "</think>", 248046: "<|im_end|>"}
            self.rev = {v: k for k, v in self.vocab.items()}
            self.seen_efforts = []

        def convert_tokens_to_ids(self, s):
            return self.rev.get(s, -1)

        def decode(self, ids, **_kw):
            return "".join(self.vocab[i] for i in ids)

        def apply_chat_template(self, messages, **kw):
            eff = kw.get("reasoning_effort")
            assert eff in ("xhigh", "high", "low", "off"), eff
            self.seen_efforts.append(eff)
            return [1, 2, 3] if kw.get("tokenize") else "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"

    fake_tok = FakeQ4Tok()
    fake_model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=256, eos_token_id=248044),
        is_split=True,
        active_router_mode="fast",
        close=lambda: None,
    )
    fake_rt = SimpleNamespace(model=fake_model, tokenizer=fake_tok, drafter=None)

    def fake_stream_qwen4(model, ids, *, max_tokens, temp, top_p, top_k, eos_ids, drafter,
                          stats_out, prompt_cache, prefill_chunk, draft_steps, seed):
        assert model is fake_model
        assert draft_steps is None
        assert seed is None
        assert 248046 in eos_ids
        assert prompt_cache is eng.prompt_cache and prompt_cache is not None
        assert prefill_chunk == 13
        stats_out.update(prompt_s=0.01, rounds_s=0.01, decode_tokens=3, prompt_cached_tokens=2)
        yield [10]
        yield [248069]
        yield [11, 248046]

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1-split", "router_modes": ["stock", "fast"]}))
        (d / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": 248044}}))
        (d / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044]}))
        sargs = p.parse_args([str(d), "--router-mode", "fast", "--ple-ram-mb", "64", "--gpu-expert-cache-mb", "4096",
                              "--reasoning-effort", "medium", "--global-kv", "q8_0", "--prefill-chunk", "13", "--prompt-cache", "1"])
        with (
            patch("runtime_mlx.runtime.Runtime.load", return_value=fake_rt) as mock_load,
            patch("runtime_mlx.qwen4.stream_qwen4", side_effect=fake_stream_qwen4),
        ):
            eng = Engine(sargs)
            try:
                assert eng.fmt == "qwen4-packed-1"
                assert eng.scheduler is None
                assert eng.eos_ids == {248044, 248046}
                mock_load.assert_called_once()
                _, kw = mock_load.call_args
                assert kw["router_mode"] == "fast" and kw["ple_ram_mb"] == 64.0
                assert kw["gpu_expert_cache_mb"] == 4096
                assert kw["global_kv"] == "q8_0"

                srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(eng, "qwen4-3.5-10.6gb"))
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                try:
                    status, _, raw = _call(
                        srv.server_port,
                        "POST",
                        "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
                    )
                    assert status == 200, (status, raw)
                    body = json.loads(raw)
                    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
                    msg = body["choices"][0]["message"]
                    assert msg["reasoning_content"] == "thought", msg
                    assert msg["content"] == "OK", msg
                    assert body["choices"][0]["finish_reason"] == "stop"
                    assert fake_tok.seen_efforts[-1] == "high"
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                eng.close()


def test_qwen4_disk_prompt_cache_delta_and_restart() -> None:
    import tempfile
    import numpy as np
    import mlx.core as mx
    from runtime_mlx.qwen4.codec import Qwen4Config
    from runtime_mlx.qwen4.model import Qwen4CacheMLX, Qwen4PromptCache
    from runtime_mlx.qwen4.mtp import Qwen4NativeMTPCacheMLX

    cfg = Qwen4Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        ngram_size=3,
    )
    mtp_cfg = Qwen4Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=1,
        layer_types=("full_attention",),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
    )

    rng = np.random.default_rng(123)

    def make_snap(kv_mode: str, n_tok: int, k_full, v_full, cmp_full, rh_full):
        c = Qwen4CacheMLX(cfg, max_seq=max(64, n_tok), kv_mode=kv_mode)
        c.ensure_capacity(n_tok)
        c.append_kv(1, 0, k_full[:, :, :n_tok], v_full[:, :, :n_tok])
        g = n_tok // 4
        c.qsa_k_cmp[1] = cmp_full[:, :g]
        c.qsa_k_raw[1] = mx.array(rng.standard_normal((1, 8, 16)).astype(np.float32), dtype=mx.bfloat16)
        c.gdn_conv[0] = mx.array(rng.standard_normal((1, 3, 32)).astype(np.float32), dtype=mx.bfloat16)
        c.gdn_rec[0] = mx.array(rng.standard_normal((1, 4, 16, 16)).astype(np.float32), dtype=mx.float32)
        c.ple_conv[0] = mx.array(rng.standard_normal((1, 2, 16)).astype(np.float32), dtype=mx.bfloat16)
        c.ple_ctx[0] = np.array([[n_tok - 2, n_tok - 1]], dtype=np.int64)
        c.seen_tokens = n_tok

        d = Qwen4NativeMTPCacheMLX(mtp_cfg, max_seq=max(64, n_tok))
        d.ensure_capacity(n_tok)
        d.append_kv(0, 0, k_full[:, :, :n_tok], v_full[:, :, :n_tok])
        d.qsa_k_cmp[0] = cmp_full[:, :g]
        d.qsa_k_raw[0] = mx.array(rng.standard_normal((1, 8, 16)).astype(np.float32), dtype=mx.bfloat16)
        d.raw_history = rh_full[:, :n_tok]
        d.last_hidden = mx.array(rng.standard_normal((1, 1, 256)).astype(np.float32), dtype=mx.bfloat16)
        d.seen_tokens = n_tok
        return {"target": c.snapshot_cpu(), "drafter": d.snapshot_cpu()}

    for kv_mode in ("bf16", "q8_0"):
        k_full = mx.array(rng.standard_normal((1, 1, 40, 64)).astype(np.float32), dtype=mx.bfloat16)
        v_full = mx.array(rng.standard_normal((1, 1, 40, 64)).astype(np.float32), dtype=mx.bfloat16)
        cmp_full = mx.array(rng.standard_normal((1, 10, 16)).astype(np.float32), dtype=mx.bfloat16)
        rh_full = mx.array(rng.standard_normal((1, 40, 16)).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(k_full, v_full, cmp_full, rh_full)

        with tempfile.TemporaryDirectory() as td:
            pc = Qwen4PromptCache(max_entries=1, min_tokens=4, cache_dir=td, max_disk_gb=1.0)
            dkey = f"stable_{kv_mode}"

            # Base save (12 tok), delta +2 tok (same qsa_k_cmp groups=3!), delta +10 tok (groups=6)
            s1 = make_snap(kv_mode, 12, k_full, v_full, cmp_full, rh_full)
            pc.store(list(range(12)), s1, model_key="run1", disk_key=dkey)
            s2 = make_snap(kv_mode, 14, k_full, v_full, cmp_full, rh_full)
            pc.store(list(range(14)), s2, model_key="run1", disk_key=dkey)
            s3 = make_snap(kv_mode, 24, k_full, v_full, cmp_full, rh_full)
            pc.store(list(range(24)), s3, model_key="run1", disk_key=dkey)

            # Verify delta chain actually formed on disk
            metas = sorted((Path(td)).glob("qwen4_*.meta.json"))
            assert len(metas) == 3
            chain_depths = sorted(json.loads(m.read_text())["chain_depth"] for m in metas)
            assert chain_depths == [0, 1, 2], chain_depths

            # Simulate server restart with pure-disk mode (max_entries=0) and new model_key uuid
            pc2 = Qwen4PromptCache(max_entries=0, min_tokens=4, cache_dir=td, max_disk_gb=1.0)
            hit = pc2.match(list(range(30)), model_key="run2_different_uuid", disk_key=dkey)
            assert hit is not None
            toks, restored = hit
            assert toks == list(range(24))
            assert len(pc2) == 0  # pure-disk mode holds 0 entries in RAM

            # Bit-exact parity across target & native MTP drafter caches
            c_rest = Qwen4CacheMLX(cfg, max_seq=64, kv_mode=kv_mode)
            c_rest.restore_from_snapshot(restored["target"])
            assert c_rest.seen_tokens == 24
            for name in Qwen4CacheMLX._kv_names:
                for li, arr in s3["target"][name].items():
                    got = getattr(c_rest, name)[li][:, :, :24]
                    assert bool(mx.array_equal(got, arr).item()), f"{kv_mode} mismatch on {name}[{li}]"
            assert bool(mx.array_equal(c_rest.qsa_k_cmp[1][:, :6], s3["target"]["qsa_k_cmp"][1]).item())
            assert bool(mx.array_equal(c_rest.gdn_rec[0], s3["target"]["gdn_rec"][0]).item())
            assert bool(mx.array_equal(c_rest.gdn_conv[0], s3["target"]["gdn_conv"][0]).item())
            assert np.array_equal(c_rest.ple_ctx[0], s3["target"]["ple_ctx"][0])

            d_rest = Qwen4NativeMTPCacheMLX(mtp_cfg, max_seq=64)
            d_rest.restore_from_snapshot(restored["drafter"])
            assert d_rest.seen == 24
            assert bool(mx.array_equal(d_rest.k_cache[0][:, :, :24], s3["drafter"]["k_cache"][0]).item())
            assert bool(mx.array_equal(d_rest.raw_history[:, :24], s3["drafter"]["raw_history"]).item())
            assert bool(mx.array_equal(d_rest.last_hidden, s3["drafter"]["last_hidden"]).item())

            # Cross-compat streaming restore (match_into_caches on existing files) + streaming save (store_from_caches)
            c_stream = Qwen4CacheMLX(cfg, max_seq=64, kv_mode=kv_mode)
            d_stream = Qwen4NativeMTPCacheMLX(mtp_cfg, max_seq=64)
            reused = pc2.match_into_caches(list(range(30)), c_stream, d_stream, model_key="run3", disk_key=dkey)
            assert reused == 24
            assert c_stream.seen_tokens == 24 and d_stream.seen == 24
            for name in Qwen4CacheMLX._kv_names:
                for li, arr in s3["target"][name].items():
                    assert bool(mx.array_equal(getattr(c_stream, name)[li][:, :, :24], arr).item())
            assert bool(mx.array_equal(d_stream.raw_history[:, :24], s3["drafter"]["raw_history"]).item())

            # Extend in-place to 32 tokens and stream-save directly from live caches (no snapshot_cpu!)
            c_stream.append_kv(1, 24, k_full[:, :, 24:32], v_full[:, :, 24:32])
            c_stream.qsa_k_cmp[1][:, 6:8] = cmp_full[:, 6:8]
            c_stream.seen_tokens = 32
            d_stream.append_kv(0, 24, k_full[:, :, 24:32], v_full[:, :, 24:32])
            d_stream.qsa_k_cmp[0][:, 6:8] = cmp_full[:, 6:8]
            d_stream.raw_history[:, 24:32] = rh_full[:, 24:32]
            d_stream.seen_tokens = 32
            pc2.store_from_caches(list(range(32)), c_stream, d_stream, model_key="run3", disk_key=dkey)

            # Reload in brand-new cache via match_into_caches and check bit-exact 32-tok parity!
            pc3 = Qwen4PromptCache(max_entries=0, min_tokens=4, cache_dir=td, max_disk_gb=1.0)
            c_final = Qwen4CacheMLX(cfg, max_seq=64, kv_mode=kv_mode)
            d_final = Qwen4NativeMTPCacheMLX(mtp_cfg, max_seq=64)
            assert pc3.match_into_caches(list(range(36)), c_final, d_final, model_key="run4", disk_key=dkey) == 32
            for name in Qwen4CacheMLX._kv_names:
                for li, arr in getattr(c_stream, name).items():
                    assert bool(mx.array_equal(getattr(c_final, name)[li][:, :, :32], arr[:, :, :32]).item())
            assert bool(mx.array_equal(c_final.qsa_k_cmp[1][:, :8], cmp_full[:, :8]).item())
            assert bool(mx.array_equal(d_final.raw_history[:, :32], rh_full[:, :32]).item())

            # Verify startup sweeps stale .tmp and orphan .safetensors files
            stale_tmp = Path(td) / ".qwen4_deadbeef.tmp.safetensors"
            orphan_st = Path(td) / "qwen4_orphan_1234.safetensors"
            stale_tmp.write_bytes(b"junk")
            orphan_st.write_bytes(b"junk")
            pc_clean = Qwen4PromptCache(max_entries=0, min_tokens=4, cache_dir=td, max_disk_gb=1.0)
            assert not stale_tmp.exists() and not orphan_st.exists()

            # Verify superseded-chain pruning when compacting to a new base while keeping distinct chats intact
            other_toks = [100 + i for i in range(12)]
            pc_clean.store(other_toks, s1, model_key="other", disk_key=dkey)
            # Push first conversation past MAX_QWEN4_DELTA_CHAIN (currently depth 3 at 32 tok -> extend up to 40)
            for n_t in (33, 34, 35, 36, 37, 38):
                pc_clean.store(list(range(n_t)), make_snap(kv_mode, n_t, k_full, v_full, cmp_full, rh_full), model_key="c", disk_key=dkey)
            # After compacting at depth 8 (n_t=37), older superseded chain (12..36) is pruned, while `other_toks` survives!
            remaining = [m["tokens"] for m in pc_clean._disk_index.values()]
            assert other_toks in remaining, "Unrelated conversation should never be pruned"
            assert list(range(12)) not in remaining, "Superseded old chain should be pruned on base compaction"
            assert list(range(38)) in remaining


def test_qwen4_hardware_aware_defaults() -> None:
    import argparse
    import os
    import tempfile
    from unittest.mock import patch
    import mlx.core as mx
    from runtime_mlx.qwen4.model import _default_qwen4_gpu_embed, default_qwen4_prefill_chunk
    from runtime_mlx.server import Engine, add_serve_args

    # 24 GB Mac: SSD-streamed embeddings + 256-tok prefill chunk
    with (
        patch.dict(os.environ, {}, clear=False),
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(mx, "device_info", return_value={"memory_size": 24 * 1024**3}),
    ):
        os.environ.pop("LAMQ_QWEN4_GPU_EMBED", None)
        assert _default_qwen4_gpu_embed() is False
        assert default_qwen4_prefill_chunk() == 256
        # Explicit env override still works on 24 GB Macs
        os.environ["LAMQ_QWEN4_GPU_EMBED"] = "1"
        assert _default_qwen4_gpu_embed() is True

    # 32 GB Mac: GPU-resident embeddings + 512-tok prefill chunk
    with (
        patch.dict(os.environ, {}, clear=False),
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(mx, "device_info", return_value={"memory_size": 32 * 1024**3}),
    ):
        os.environ.pop("LAMQ_QWEN4_GPU_EMBED", None)
        assert _default_qwen4_gpu_embed() is True
        assert default_qwen4_prefill_chunk() == 512
        # Explicit env override still works on 32 GB Macs
        os.environ["LAMQ_QWEN4_GPU_EMBED"] = "0"
        assert _default_qwen4_gpu_embed() is False

    # Server --context defaults to 262144 for Qwen4 MLX when omitted (and respects explicit --context)
    p = argparse.ArgumentParser()
    add_serve_args(p)
    assert p.parse_args(["model"]).context is None
    assert p.parse_args(["model", "--context", "65536"]).context == 65536

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}))
        (d / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": 248044}}))
        fake_model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=256, eos_token_id=248044),
            is_split=False,
            kv_mode="q8_0",
            close=lambda: None,
        )
        fake_rt = SimpleNamespace(model=fake_model, tokenizer=SimpleNamespace(eos_token_id=248044), drafter=None)
        sargs = p.parse_args([str(d)])
        with patch("runtime_mlx.runtime.Runtime.load", return_value=fake_rt):
            eng = Engine(sargs)
            try:
                assert eng.args.context == 262144
            finally:
                eng.close()

    # Runtime.load defaults Qwen4 MLX kv_mode to q8_0 when LAMQ_GLOBAL_KV is unset
    from runtime_mlx.runtime import Runtime
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}))
        fake_m = SimpleNamespace(close=lambda: None, manifest={}, is_split=False)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("runtime_mlx.qwen4.load_qwen4", return_value=(fake_m, SimpleNamespace())) as mock_lq,
            patch("runtime_mlx.qwen4.codec.qwen4_drafter_source", return_value=None),
            patch("runtime_mlx.qwen4.codec.load_qwen4_companion", return_value=(None, None)),
        ):
            os.environ.pop("LAMQ_GLOBAL_KV", None)
            rt = Runtime.load(d)
            assert rt.model is fake_m
            assert mock_lq.call_args.kwargs["kv_mode"] == "q8_0"


def test_responses_input_image_preserved() -> None:
    req = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Describe this"},
                    {"type": "input_image", "image_url": "https://example.com/chart.png"},
                ],
            }
        ]
    }
    oai = responses_to_openai(req)
    imgs: list[str] = []
    norm = normalize_messages(oai["messages"], images=imgs)
    assert imgs == ["https://example.com/chart.png"], imgs
    assert "Describe this" in norm[0]["content"]


def test_status_lifecycle_and_cache_clear() -> None:
    import tempfile
    from runtime_mlx.server import ServerState

    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td)
        f1 = cache_dir / "qwen4_1_aaaa.safetensors"
        f2 = cache_dir / "qwen4_1_aaaa.meta.json"
        f3 = cache_dir / ".qwen4_stale.tmp"
        keep = cache_dir / "unrelated.txt"
        f1.write_bytes(b"0" * 1024)
        f2.write_text("{}")
        f3.write_bytes(b"tmp")
        keep.write_text("keep")

        entered = threading.Event()
        release = threading.Event()

        class StatusEngine(FakeEngine):
            fmt = "qwen4-packed-1"
            drafter = object()
            last_generation_tps = 48.5
            effective_prefill_chunk = 256
            m = SimpleNamespace(packed_dir=Path("/tmp/model"), kv_mode="q8_0", embed=SimpleNamespace(_gpu_dense=None))
            prompt_cache = SimpleNamespace(
                cache_dir=cache_dir,
                max_disk_bytes=20 * (1 << 30),
                max_entries=0,
                _entries=[],
                _disk_index={"qwen4_1_aaaa": {"bytes": 1024}},
            )

            def run(self, job, emit, gone):
                if job.get("block"):
                    entered.set()
                    release.wait(5)
                return super().run(job, emit, gone)

            def prepare(self, req):
                d = super().prepare(req)
                d["block"] = req.get("messages", [{}])[0].get("content") == "hold"
                return d

        state = ServerState(
            model="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
            model_id="qwen4-test",
            host="127.0.0.1",
            port=0,
            ui_enabled=True,
            phase="downloading",
        )
        state.set_download(active=True, completed_bytes=500, total_bytes=1000, current_file="shard-0.safetensors")

        srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(None, "qwen4-test", ui=True, state=state))
        state.port = srv.server_port
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_port
        try:
            # While downloading: /health returns 503, /v1/status returns 200 with progress, inference returns 503
            st, _, raw = _call(port, "GET", "/health")
            assert st == 503 and json.loads(raw)["phase"] == "downloading"

            st, _, raw = _call(port, "GET", "/v1/status")
            assert st == 200
            snap = json.loads(raw)
            assert snap["status"] == "loading" and snap["phase"] == "downloading"
            assert snap["download"] == {
                "active": True,
                "completed_bytes": 500,
                "total_bytes": 1000,
                "current_file": "shard-0.safetensors",
            }
            assert _call(port, "GET", "/v1/models")[0] == 503
            assert _call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})[0] == 503

            # Transition to ready
            eng = StatusEngine()
            state.attach_engine(eng)
            state.set_phase("ready")

            st, _, raw = _call(port, "GET", "/health")
            assert st == 200 and json.loads(raw) == {"status": "ok"}

            st, _, raw = _call(port, "GET", "/v1/models")
            assert st == 200 and json.loads(raw)["data"][0]["owned_by"] == "lamq6"

            st, _, raw = _call(port, "GET", "/v1/status")
            assert st == 200
            snap = json.loads(raw)
            assert snap["status"] == "ready" and snap["phase"] == "ready"
            assert snap["context_length"] == 4096 and snap["kv_mode"] == "q8_0" and snap["embed_mode"] == "stream"
            assert snap["mtp_enabled"] is True and snap["last_generation_tps"] == 48.5
            assert snap["prompt_cache"]["enabled"] is True
            assert snap["prompt_cache"]["used_bytes"] == 1024 and snap["prompt_cache"]["snapshot_count"] == 1

            # Busy request blocks /v1/cache/clear with HTTP 409
            holder = threading.Thread(
                target=lambda: _call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hold"}]})
            )
            holder.start()
            assert entered.wait(5)
            st_busy, _, _ = _call(port, "POST", "/v1/cache/clear")
            assert st_busy == 409
            release.set()
            holder.join(timeout=5)

            # Batched engine (max_concurrent > 1) still blocks /v1/cache/clear with HTTP 409 when active_requests > 0
            eng.max_concurrent = 4
            state.begin_request()
            try:
                assert _call(port, "POST", "/v1/cache/clear")[0] == 409
            finally:
                state.end_request(served=False)
                eng.max_concurrent = 1

            # Idle /v1/cache/clear removes cache files and preserves unrelated files
            st, _, raw = _call(port, "POST", "/v1/cache/clear")
            assert st == 200
            cleared = json.loads(raw)
            assert cleared["removed_files"] == 3 and cleared["cleared_bytes"] >= 1024
            assert not f1.exists() and not f2.exists() and not f3.exists() and keep.exists()
            assert eng.prompt_cache._disk_index == {}
        finally:
            release.set()
            srv.shutdown()
            srv.server_close()

        # Non-loopback /v1/cache/clear must be rejected with 403
        srv_net = BoundedHTTPServer(
            ("127.0.0.1", 0),
            make_handler(FakeEngine(), "net-test", api_key="secret", loopback=False),
        )
        threading.Thread(target=srv_net.serve_forever, daemon=True).start()
        try:
            st, _, _ = _call(srv_net.server_port, "POST", "/v1/cache/clear", headers={"Authorization": "Bearer secret"})
            assert st == 403
        finally:
            srv_net.shutdown()
            srv_net.server_close()


def test_serve_sigterm_closes_engine_cleanly() -> None:
    import argparse
    import os
    import signal
    import tempfile
    import time
    from unittest.mock import patch
    from runtime_mlx.server import add_serve_args, serve

    closed = threading.Event()
    ready_port: list[int] = []

    class DummyEngine:
        max_concurrent = 1

        def __init__(self, args):
            self.args = args
            self.args.context = 4096
            self.scheduler = None

        def warmup(self):
            pass

        def close(self):
            closed.set()

    with tempfile.TemporaryDirectory() as td:
        model_dir = Path(td)
        p = argparse.ArgumentParser()
        add_serve_args(p)
        args = p.parse_args([str(model_dir), "--port", "0", "--no-warmup"])

        def _send_sigterm():
            for _ in range(100):
                if ready_port:
                    break
                time.sleep(0.02)
            time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

        orig_init = BoundedHTTPServer.__init__

        def _capture_port(self, *a, **kw):
            orig_init(self, *a, **kw)
            ready_port.append(self.server_port)

        killer = threading.Thread(target=_send_sigterm, daemon=True)
        killer.start()
        with (
            patch("runtime_mlx.server.Engine", DummyEngine),
            patch.object(BoundedHTTPServer, "__init__", _capture_port),
        ):
            rc = serve(args)
        assert rc == 0
        assert closed.is_set(), "engine.close() must run on SIGTERM"


def test_hf_progress_tqdm_compatibility_and_no_double_count() -> None:
    import logging
    from huggingface_hub._snapshot_download import _create_progress_bar
    from huggingface_hub.utils._xet_progress_reporting import _set_aggregate_rate_postfix
    from runtime_mlx.server import ServerState, _make_hf_progress_tqdm

    state = ServerState(model="org/model", model_id="model", phase="downloading")
    cls = _make_hf_progress_tqdm(state, "org/model", total_bytes=0)

    transfer = _create_progress_bar(
        cls=cls,
        log_level=logging.INFO,
        name="huggingface_hub.snapshot_download.transfer",
        desc="Downloading bytes",
        total=0,
        initial=0,
        unit="B",
        unit_scale=True,
    )
    reconstruct = _create_progress_bar(
        cls=cls,
        log_level=logging.INFO,
        name="huggingface_hub.snapshot_download",
        desc="Reconstructing",
        total=0,
        initial=0,
        unit="B",
        unit_scale=True,
    )
    try:
        reconstruct.total = 4096
        transfer.total = 4096
        reconstruct.refresh()
        transfer.update(1024)
        reconstruct.update(1024)
        _set_aggregate_rate_postfix(reconstruct)
        _set_aggregate_rate_postfix(transfer)
        transfer.set_description_str("Download complete")
        reconstruct.set_description("Reconstruction complete")
    finally:
        transfer.close()
        reconstruct.close()

    snap = state.snapshot()["download"]
    assert snap["total_bytes"] == 4096
    assert snap["completed_bytes"] == 1024, f"expected 1024 (no double counting), got {snap['completed_bytes']}"


def test_sse_keepalive_during_prefill_and_silent_tool_buffering() -> None:
    import io
    import time
    from runtime_mlx.server.sse import SSEWriter, stream_chat_completion

    class _FakeHandler:
        def __init__(self) -> None:
            self.wfile = io.BytesIO()
            self.headers_sent: list[tuple[str, str]] = []
            self.status: int | None = None
            self.close_connection = False

        def send_response(self, code: int) -> None:
            self.status = code

        def send_header(self, k: str, v: str) -> None:
            self.headers_sent.append((k, v))

        def end_headers(self) -> None:
            pass

        def _gone(self) -> bool:
            return False

    class _SlowToolEngine:
        def run(self, job, emit, gone):
            # Simulate prefill pause before first token -> expect ": prefilling"
            time.sleep(0.12)
            emit("reasoning", "planning")
            # Simulate long silent tool_call buffering AFTER first token -> expect ": keepalive"
            time.sleep(0.14)
            emit("tool", {"id": "call_1", "type": "function", "function": {"name": "write", "arguments": "{}"}})
            return {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, "tool_calls"

    h = _FakeHandler()
    writer = SSEWriter(h, keepalive_interval=0.04)
    stream_chat_completion(writer, _SlowToolEngine(), "Qwen4", {}, {"ids": [1, 2]})
    wire = h.wfile.getvalue().decode("utf-8")
    assert ": prefilling\n\n" in wire, wire
    assert ": keepalive\n\n" in wire, wire
    assert wire.endswith("data: [DONE]\n\n\r\n0\r\n\r\n"), repr(wire[-40:])
    assert wire.index(": prefilling\n\n") < wire.index("planning") < wire.index(": keepalive\n\n") < wire.index("call_1")


def test_responses_sse_reopened_blocks_do_not_repeat_previous_text() -> None:
    import io
    from runtime_mlx.server.sse import SSEWriter, stream_responses_api

    class _FakeHandler:
        def __init__(self) -> None:
            self.wfile = io.BytesIO()
            self.close_connection = False

        def send_response(self, _code: int) -> None:
            pass

        def send_header(self, _k: str, _v: str) -> None:
            pass

        def end_headers(self) -> None:
            pass

        def _gone(self) -> bool:
            return False

    class _InterleavedEngine:
        def run(self, job, emit, gone):
            emit("reasoning", "Think 1")
            emit("content", "Part 1")
            emit("tool", {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}})
            emit("content", "Part 2")
            emit("reasoning", "Think 2")
            return {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}, "stop"

    h = _FakeHandler()
    writer = SSEWriter(h, keepalive_interval=0.0)
    stream_responses_api(writer, _InterleavedEngine(), "Qwen4", {}, {"ids": [1, 2]})
    raw = h.wfile.getvalue().decode("utf-8")
    completed = None
    for line in raw.splitlines():
        if line.startswith("data: "):
            obj = json.loads(line[6:])
            if obj.get("type") == "response.completed":
                completed = obj["response"]
    assert completed is not None
    items = completed["output"]
    assert [it["type"] for it in items] == ["reasoning", "message", "function_call", "message", "reasoning"]
    assert items[0]["summary"][0]["text"] == "Think 1"
    assert items[1]["content"][0]["text"] == "Part 1"
    assert items[3]["content"][0]["text"] == "Part 2"
    assert items[4]["summary"][0]["text"] == "Think 2"
    assert completed["output_text"] == "Part 1Part 2"


def test_qwen4_parser_textual_tool_close_tag_emits_immediately() -> None:
    from runtime_mlx.server import Qwen4OutputParser

    class _TextOnlyToolTok:
        # No special token ID for </tool_call> — emitted as split plain text chunks.
        pieces = {
            1: "<tool_call>",
            2: '{"name":"read","arguments":{"path":"x.py"}}',
            3: "</tool_",
            4: "call>",
            5: "After tool.",
            6: '<tool_call>{"name":"read","arguments":{"path":"y.py"}}</tool_call>Done.',
            99: "<|im_end|>",
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 1 if tok == "<tool_call>" else (99 if tok == "<|im_end|>" else -1)

        def decode(self, ids, **_kw) -> str:
            return "".join(self.pieces[i] for i in ids)

    p = Qwen4OutputParser(_TextOnlyToolTok(), {99}, {"read"}, starts_in_think=False)
    assert p.feed(1) == []
    assert p.feed(2) == []
    assert p.buf == ""
    assert p.feed(3) == []
    # Closing text arrives while self.buf is empty: must emit tool IMMEDIATELY before EOS.
    ev4 = p.feed(4)
    assert len(ev4) == 1 and ev4[0][0] == "tool"
    assert json.loads(ev4[0][1]["function"]["arguments"]) == {"path": "x.py"}
    # Following text emits immediately as content, not swallowed by tool_buf.
    assert p.feed(5) == [("content", "After tool.")]
    # Second textual tool call + trailing text in one chunk also drains cleanly.
    ev6 = p.feed(6)
    assert ev6[0][0] == "tool" and json.loads(ev6[0][1]["function"]["arguments"]) == {"path": "y.py"}
    assert ev6[1] == ("content", "Done.")
    assert p.feed(99) == [] and p.done is True


def test_verified_boundary_template_prefix_cache_correctness() -> None:
    class _ChatBpeTok:
        chat_template = "v1"

        def __init__(self) -> None:
            self.encode_calls: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.encode_calls.append(text)
            out: list[int] = []
            i = 0
            while i < len(text):
                if text.startswith("<|im_start|>", i):
                    out.append(1000)
                    i += len("<|im_start|>")
                elif text.startswith("<|im_end|>", i):
                    out.append(1001)
                    i += len("<|im_end|>")
                else:
                    out.append(ord(text[i]))
                    i += 1
            return out

        def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=True, reasoning_effort="high", tools=None):
            parts = [f"<|im_start|>system\ntpl={self.chat_template}|tools={json.dumps(tools or [], sort_keys=True)}<|im_end|>\n"]
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                parts.append(f"<|im_start|>assistant\neffort={reasoning_effort}\n")
            rendered = "".join(parts)
            return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    tok = _ChatBpeTok()
    eng = Engine.__new__(Engine)
    eng.fmt = "qwen4-packed-1"
    eng.args = SimpleNamespace(context=4096, max_tokens=64, reasoning_effort="high", temp=0.0, top_p=1.0, no_repeat_guard=False)
    eng.tok = tok
    eng.m = SimpleNamespace(config=SimpleNamespace(vocab_size=2048))

    def direct_ids(req: dict) -> list[int]:
        from runtime_mlx.server import _qwen4_effort
        from runtime_mlx.server.protocols import request_tools

        msgs = normalize_messages(req["messages"])
        msgs, _ = apply_repetition_guard(msgs)
        tools, _ = request_tools(req)
        eff = _qwen4_effort(req.get("reasoning_effort", eng.args.reasoning_effort))
        kw = dict(tokenize=True, add_generation_prompt=True, reasoning_effort=eff)
        if tools:
            kw["tools"] = tools
        return tok.apply_chat_template(msgs, **kw)

    req1 = {"messages": [{"role": "user", "content": "A" * 200}]}
    j1 = eng.prepare(req1)
    assert j1["ids"] == direct_ids(req1)

    # Turn 2 appends assistant + user: prefix must NOT be re-encoded.
    tok.encode_calls.clear()
    req2 = {
        "messages": [
            {"role": "user", "content": "A" * 200},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "next"},
        ]
    }
    j2 = eng.prepare(req2)
    assert all("A" * 200 not in s for s in tok.encode_calls), tok.encode_calls
    assert j2["ids"] == direct_ids(req2)

    # Changing reasoning_effort still matches exact direct tokenization and reuses prefix before assistant header.
    tok.encode_calls.clear()
    req3 = dict(req2, reasoning_effort="off")
    j3 = eng.prepare(req3)
    assert all("A" * 200 not in s for s in tok.encode_calls), tok.encode_calls
    assert j3["ids"] == direct_ids(req3)

    # Changing tools invalidates system prefix cleanly (zero stale prompt).
    req4 = dict(req2, tools=[{"type": "function", "function": {"name": "read"}}])
    j4 = eng.prepare(req4)
    assert j4["ids"] == direct_ids(req4) and j4["ids"] != j2["ids"]

    # Repetition guard transient nudge changes prompt accurately without corrupting later non-guarded turns.
    loop_msgs = [{"role": "user", "content": "fix"}]
    for i in range(6):
        loop_msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}]})
        loop_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "ok"})
    j_guard = eng.prepare({"messages": loop_msgs})
    assert j_guard["ids"] == direct_ids({"messages": loop_msgs})

    # Template mutation invalidates cached prefixes cleanly.
    tok.chat_template = "v2"
    j_v2 = eng.prepare(req2)
    assert j_v2["ids"] == direct_ids(req2) and j_v2["ids"] != j2["ids"]


def test_pressure_aware_post_request_cleanup_and_flush_preemption() -> None:
    import gc
    from unittest.mock import patch
    import mlx.core as mx

    eng = Engine.__new__(Engine)
    eng.fmt = "qwen4-packed-1"
    eng.args = SimpleNamespace(prefill_chunk=-1, draft_block_size=None)
    eng.m = SimpleNamespace()
    eng.drafter = None
    eng.eos_ids = {2}
    eng.hf = SimpleNamespace(convert_tokens_to_ids=lambda _s: -1, decode=lambda ids, **_kw: "ok")
    eng.prompt_cache = None
    eng.capacity_controller = None
    eng._working_set_bytes = 16 * (1 << 30)
    eng._waiting_lock = threading.Lock()
    eng._waiting_requests = 0

    def fake_stream(reused_val):
        def _gen(*_a, stats_out=None, **_kw):
            stats_out.update(prompt_s=0.01, prompt_cached_tokens=reused_val, prefill_chunk=256)
            yield [2]
        return _gen

    base_job = {
        "ids": list(range(10000)),
        "effort": "off",
        "tool_names": set(),
        "max_tokens": 4,
        "temp": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": None,
        "use_cache": False,
        "vision": None,
        "bypass_capacity": True,
    }
    # Hot-cache hit (uncached < 8192) under low memory pressure skips gc.collect().
    with (
        patch("runtime_mlx.qwen4.stream_qwen4", side_effect=fake_stream(9900)),
        patch.object(gc, "collect") as mock_gc,
        patch.object(mx, "get_cache_memory", return_value=64 << 20),
        patch.object(mx, "get_active_memory", return_value=4 << 30),
    ):
        eng._run(base_job, lambda *_a: None, lambda: False)
        assert mock_gc.call_count == 0

    # Large uncached prefill (>= 8192) triggers gc.collect() + mx.clear_cache().
    with (
        patch("runtime_mlx.qwen4.stream_qwen4", side_effect=fake_stream(0)),
        patch.object(gc, "collect") as mock_gc,
        patch.object(mx, "clear_cache") as mock_clear,
        patch.object(mx, "get_cache_memory", return_value=64 << 20),
        patch.object(mx, "get_active_memory", return_value=4 << 30),
    ):
        eng._run(base_job, lambda *_a: None, lambda: False)
        assert mock_gc.call_count == 1 and mock_clear.call_count == 1

    # Waiting request preempts deferred background cache flush immediately.
    flushed = []
    eng.prompt_cache = SimpleNamespace(flush_pending_disk=lambda **kw: flushed.append(kw))
    eng._waiting_requests = 1
    eng._flush_prompt_cache()
    assert flushed == []
    eng._waiting_requests = 0
    eng._flush_prompt_cache()
    assert len(flushed) == 1 and flushed[0]["wait"] is False


def test_gpu_expert_cache_status_telemetry() -> None:
    from runtime_mlx.server import ServerState

    stats = {
        "budget_mb": 4096,
        "allocated_bytes": 4_000_000_000,
        "slots": 5120,
        "resident": 2400,
        "hits": 950,
        "misses": 50,
        "evictions": 12,
        "hit_rate": 0.95,
    }
    eng_active = SimpleNamespace(
        m=SimpleNamespace(gpu_expert_cache_mb=4096, gpu_expert_cache_stats=lambda: dict(stats)),
        args=SimpleNamespace(context=262144),
        fmt="qwen4-packed-1",
        drafter=None,
        prompt_cache=None,
    )
    st_active = ServerState(model="split", model_id="split", engine=eng_active)
    assert st_active.snapshot()["gpu_expert_cache"] == stats

    eng_off = SimpleNamespace(
        m=SimpleNamespace(gpu_expert_cache_mb=0, gpu_expert_cache_stats=lambda: {"budget_mb": 0}),
        args=SimpleNamespace(context=262144),
        fmt="qwen4-packed-1",
        drafter=None,
        prompt_cache=None,
    )
    st_off = ServerState(model="split", model_id="split", engine=eng_off)
    assert st_off.snapshot()["gpu_expert_cache"] is None


def test_engine_gen_tps_excludes_gen_close_snapshot_save():
    import time as _time
    from unittest.mock import patch
    import mlx.core as mx
    from runtime_mlx.server.engine import Engine

    eng = Engine.__new__(Engine)
    eng.fmt = "qwen4-packed-1"
    eng.args = SimpleNamespace(prefill_chunk=-1, draft_block_size=None)
    eng.m = SimpleNamespace()
    eng.drafter = None
    eng.eos_ids = {2}
    eng.hf = SimpleNamespace(convert_tokens_to_ids=lambda _s: -1, decode=lambda ids, **_kw: "ok")
    eng.prompt_cache = None
    eng.capacity_controller = None
    eng._working_set_bytes = 16 * (1 << 30)
    eng._waiting_lock = threading.Lock()
    eng._waiting_requests = 0

    def slow_close_gen(*_a, stats_out=None, **_kw):
        try:
            stats_out.update(prompt_s=0.0, prompt_cached_tokens=0, prefill_chunk=256)
            yield [10, 11, 12, 2]
        finally:
            _time.sleep(0.15)

    job = {
        "ids": [1, 2, 3],
        "effort": "off",
        "tool_names": set(),
        "max_tokens": 8,
        "temp": 0.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": None,
        "use_cache": False,
        "vision": None,
        "bypass_capacity": True,
    }
    with (
        patch("runtime_mlx.qwen4.stream_qwen4", side_effect=slow_close_gen),
        patch.object(mx, "get_cache_memory", return_value=0),
        patch.object(mx, "get_active_memory", return_value=0),
    ):
        eng._run(job, lambda *_a: None, lambda: False)
    # 4 tokens generated well before the 0.15s close delay -> >> 4 / 0.15 = 26.7 tok/s.
    assert eng.last_generation_tps > 80.0, eng.last_generation_tps


def test_prepare_omitted_max_tokens_defaults_to_remaining_context() -> None:
    import argparse
    from runtime_mlx.server import add_serve_args

    parser = argparse.ArgumentParser()
    add_serve_args(parser)
    parsed = parser.parse_args(["fake-model"])
    assert parsed.max_tokens is None

    eng = Engine.__new__(Engine)
    eng.fmt = "qwen4-packed-1"
    eng.args = SimpleNamespace(
        context=262144,
        max_tokens=None,
        reasoning_effort="high",
        temp=0.0,
        top_p=0.95,
        top_k=20,
        seed=None,
        no_repeat_guard=True,
    )
    eng.m = SimpleNamespace(config=SimpleNamespace(vocab_size=248320))
    eng.rt = SimpleNamespace(vision=None)
    eng.tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2, 3, 4])

    job_auto = eng.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert job_auto["max_tokens"] == 262144 - 4

    job_req = eng.prepare({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 512})
    assert job_req["max_tokens"] == 512

    eng.args.max_tokens = 1024
    job_srv = eng.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert job_srv["max_tokens"] == 1024


def test_per_model_sampling_defaults_in_prepare() -> None:
    """Engine.prepare resolves per-model sampling defaults when CLI/request fields are omitted."""
    # Qwen4 defaults: temp=1.0, top_p=0.95, top_k=20
    q4 = Engine.__new__(Engine)
    q4.fmt = "qwen4-packed-1"
    q4.args = SimpleNamespace(
        context=262144,
        max_tokens=64,
        reasoning_effort="medium",
        temp=None,
        top_p=None,
        top_k=None,
        min_p=None,
        seed=None,
        no_repeat_guard=True,
    )
    q4.m = SimpleNamespace(config=SimpleNamespace(vocab_size=248320))
    q4.rt = SimpleNamespace(vision=None)
    q4.tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2, 3])
    j_q4 = q4.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert j_q4["temp"] == 1.0
    assert j_q4["top_p"] == 0.95
    assert j_q4["top_k"] == 20
    # Explicit greedy override works
    j_q4_greedy = q4.prepare({"messages": [{"role": "user", "content": "hi"}], "temperature": 0})
    assert j_q4_greedy["temp"] == 0.0

    # Mistral 5 Nano defaults: temp=1.0, top_p=1.0, top_k=0, min_p=0.005
    m5 = Engine.__new__(Engine)
    m5.fmt = "mistral5-nano-lamq-mixed-v1"
    m5.args = SimpleNamespace(
        context=131072,
        max_tokens=64,
        reasoning_effort="medium",
        temp=None,
        top_p=None,
        top_k=None,
        min_p=None,
        seed=None,
    )
    m5.m = SimpleNamespace(config=SimpleNamespace(vocab_size=262144))
    m5.tok = SimpleNamespace(chat=lambda *a, **kw: [1, 2, 3], special={})
    m5.prompt_cache = None
    j_m5 = m5.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert j_m5["temp"] == 1.0
    assert j_m5["top_p"] == 1.0
    assert j_m5["top_k"] == 0
    assert j_m5["min_p"] == 0.005
    j_m5_greedy = m5.prepare({"messages": [{"role": "user", "content": "hi"}], "temperature": 0})
    assert j_m5_greedy["temp"] == 0.0

    # Legacy Inkling defaults remain greedy (temp=0.0, top_p=1.0, top_k=0)
    ink = Engine.__new__(Engine)
    ink.fmt = "inkling2-packed"
    ink.args = SimpleNamespace(
        context=32768,
        max_tokens=64,
        reasoning_effort="medium",
        temp=None,
        top_p=None,
        top_k=None,
        min_p=None,
        seed=None,
        no_repeat_guard=True,
    )
    ink.m = SimpleNamespace(lm_head=SimpleNamespace(order_mx=SimpleNamespace(size=65536)))
    ink.rt = SimpleNamespace(vision=None)
    ink.tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2, 3])
    j_ink = ink.prepare({"messages": [{"role": "user", "content": "hi"}]})
    assert j_ink["temp"] == 0.0
    assert j_ink["top_p"] == 1.0
    assert j_ink["top_k"] == 0


def test_qwen4_parser_tool_call_edge_cases() -> None:
    from runtime_mlx.server import Qwen4OutputParser, normalize_messages

    class _Q4Tok:
        def __init__(self) -> None:
            self.vocab = {
                1: "Need ",
                2: "to call ",
                3: " soon.",
                4: "Prose ",
                5: " example.",
                6: "<function=web_search>\n<parameter=query>\n1984\n</parameter>\n<parameter=count>\n5\n</parameter>\n</function>",
                7: (
                    "<function=web_search>\n<parameter=query>\ntrue\n</parameter>\n</function>\n"
                    "<function=web_fetch>\n<parameter=url>\nhttps://example.com\n</parameter>\n</function>"
                ),
                8: "<tool_call>literal</tool_call>",
                248046: "<|im_end|>",
                248058: "<tool_call>",
                248059: "</tool_call>",
                248068: "<think>",
                248069: "</think>",
            }
            self.rev = {v: k for k, v in self.vocab.items()}

        def convert_tokens_to_ids(self, s: str) -> int:
            return self.rev.get(s, -1)

        def decode(self, ids, **_kw) -> str:
            return "".join(self.vocab[i] for i in ids)

    tok = _Q4Tok()
    schemas = {
        "web_search": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "count": {"type": "integer"},
            },
        },
        "web_fetch": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
        },
    }

    # 1. Special <tool_call> inside <think> stays reasoning, and string schema preserves "1984" as str (count as int).
    p = Qwen4OutputParser(tok, {248046}, {"web_search", "web_fetch"}, starts_in_think=True, tool_schemas=schemas)
    evs = [e for tid in [1, 2, 248058, 3, 248069, 248058, 6, 248059, 248046] for e in p.feed(tid)] + p.close()
    assert p.done and p.finish == "tool_calls"
    assert "".join(v for k, v in evs if k == "reasoning") == "Need to call <tool_call> soon."
    tools = [v for k, v in evs if k == "tool"]
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "web_search"
    assert json.loads(tools[0]["function"]["arguments"]) == {"query": "1984", "count": 5}

    # 2. Multiple <function=...> blocks inside one <tool_call> all emit, preserving "true" as string.
    p2 = Qwen4OutputParser(tok, {248046}, {"web_search", "web_fetch"}, starts_in_think=False, tool_schemas=schemas)
    evs2 = [e for tid in [248058, 7, 248059, 248046] for e in p2.feed(tid)] + p2.close()
    tools2 = [v for k, v in evs2 if k == "tool"]
    assert [t["function"]["name"] for t in tools2] == ["web_search", "web_fetch"]
    assert json.loads(tools2[0]["function"]["arguments"]) == {"query": "true"}
    assert json.loads(tools2[1]["function"]["arguments"]) == {"url": "https://example.com"}

    # 3. When tools are disabled (tool_names empty), neither special nor textual <tool_call> is swallowed.
    p3 = Qwen4OutputParser(tok, {248046}, set(), starts_in_think=False)
    evs3 = [e for tid in [4, 248058, 5, 8, 248046] for e in p3.feed(tid)] + p3.close()
    assert p3.done and p3.finish == "stop"
    assert "".join(v for k, v in evs3 if k == "content") == "Prose <tool_call> example.<tool_call>literal</tool_call>"

    # 4. normalize_messages normalizes omitted/null tool_call arguments to {}.
    norm = normalize_messages([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": None}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "ping", "content": "pong"},
    ])
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {}
    assert norm[2] == {"role": "tool", "content": "pong", "tool_call_id": "c1", "name": "ping"}


def test_streaming_tool_calls_round_trip_qwen4_and_mistral5() -> None:
    import base64
    import tempfile
    from unittest.mock import patch
    from runtime_mlx.mistral5.tokenizer import Tekken
    from runtime_mlx.server import BoundedHTTPServer, Engine, make_handler

    tool_decls = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search web",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "count": {"type": "integer"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch URL",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
            },
        },
    ]

    def _parse_sse(raw: bytes) -> list[dict]:
        lines = [ln[6:] for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
        assert lines and lines[-1] == "[DONE]", lines
        return [json.loads(x) for x in lines[:-1]]

    # --- A. Qwen4 streaming tool_calls + follow-up role:tool ---
    class _FakeQ4Tok:
        def __init__(self) -> None:
            self.vocab = {
                1: "Searching",
                2: "<function=web_search>\n<parameter=query>\n2026\n</parameter>\n</function>",
                3: "<function=web_fetch>\n<parameter=url>\nhttps://example.com\n</parameter>\n</function>",
                4: "Found it!",
                248046: "<|im_end|>",
                248058: "<tool_call>",
                248059: "</tool_call>",
                248069: "</think>",
            }
            self.rev = {v: k for k, v in self.vocab.items()}
            self.seen_messages: list[list[dict]] = []

        def convert_tokens_to_ids(self, s: str) -> int:
            return self.rev.get(s, -1)

        def decode(self, ids, **_kw) -> str:
            return "".join(self.vocab[i] for i in ids)

        def apply_chat_template(self, messages, **_kw):
            self.seen_messages.append(messages)
            return [10, 11, 12]

    q4_tok = _FakeQ4Tok()
    q4 = Engine.__new__(Engine)
    q4.fmt = "qwen4-packed-1"
    q4.args = SimpleNamespace(
        context=8192, max_tokens=64, reasoning_effort="high", temp=0.0, top_p=1.0, top_k=0,
        min_p=0.0, seed=None, prefill_chunk=512, no_repeat_guard=True,
    )
    q4.m = SimpleNamespace(config=SimpleNamespace(vocab_size=250000))
    q4.rt = SimpleNamespace(vision=None)
    q4.tok = q4_tok
    q4.hf = q4_tok
    q4.eos_ids = {248046}
    q4.drafter = None
    q4.prompt_cache = None
    q4.scheduler = None
    q4.max_concurrent = 1
    q4.capacity_controller = None
    q4._waiting_lock = threading.Lock()
    q4._waiting_requests = 0
    from concurrent.futures import ThreadPoolExecutor
    q4._executor = ThreadPoolExecutor(max_workers=1)

    q4_turn = [0]

    def _fake_stream_qwen4(_m, _ids, *, stats_out=None, **_kw):
        if stats_out is not None:
            stats_out.update(prompt_s=0.01, prompt_cached_tokens=0)
        q4_turn[0] += 1
        if q4_turn[0] == 1:
            yield [1, 248069, 248058, 2, 248059, 248058, 3, 248059, 248046]
        else:
            yield [248069, 4, 248046]

    srv_q4 = BoundedHTTPServer(("127.0.0.1", 0), make_handler(q4, "qwen4-test"))
    threading.Thread(target=srv_q4.serve_forever, daemon=True).start()
    try:
        with patch("runtime_mlx.qwen4.stream_qwen4", side_effect=_fake_stream_qwen4):
            st, ctype, raw = _call(
                srv_q4.server_port,
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "check 2026"}], "tools": tool_decls, "stream": True},
            )
            assert st == 200 and ctype == "text/event-stream"
            evs = _parse_sse(raw)
            tc_chunks = [
                tc
                for e in evs
                if e["choices"] and "tool_calls" in e["choices"][0]["delta"]
                for tc in e["choices"][0]["delta"]["tool_calls"]
            ]
            assert [tc["index"] for tc in tc_chunks] == [0, 1]
            assert all(tc["type"] == "function" and tc["id"].startswith("call_") for tc in tc_chunks)
            assert tc_chunks[0]["function"]["name"] == "web_search"
            assert json.loads(tc_chunks[0]["function"]["arguments"]) == {"query": "2026"}
            assert tc_chunks[1]["function"]["name"] == "web_fetch"
            assert json.loads(tc_chunks[1]["function"]["arguments"]) == {"url": "https://example.com"}
            assert [e["choices"][0]["finish_reason"] for e in evs if e["choices"]][-1] == "tool_calls"

            # Follow-up turn with assistant tool_calls + role:tool messages
            st2, _, raw2 = _call(
                srv_q4.server_port,
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [
                        {"role": "user", "content": "check 2026"},
                        {"role": "assistant", "content": None, "tool_calls": [
                            {"id": tc_chunks[0]["id"], "type": "function", "function": tc_chunks[0]["function"]},
                            {"id": tc_chunks[1]["id"], "type": "function", "function": tc_chunks[1]["function"]},
                        ]},
                        {"role": "tool", "tool_call_id": tc_chunks[0]["id"], "name": "web_search", "content": "[]"},
                        {"role": "tool", "tool_call_id": tc_chunks[1]["id"], "name": "web_fetch", "content": "ok"},
                    ],
                    "tools": tool_decls,
                    "stream": True,
                },
            )
            assert st2 == 200
            evs2 = _parse_sse(raw2)
            assert "".join(e["choices"][0]["delta"].get("content", "") for e in evs2 if e["choices"]) == "Found it!"
            assert [e["choices"][0]["finish_reason"] for e in evs2 if e["choices"]][-1] == "stop"
            assert q4_tok.seen_messages[-1][2]["role"] == "tool"
            assert q4_tok.seen_messages[-1][1]["tool_calls"][0]["function"]["arguments"] == {"query": "2026"}
    finally:
        srv_q4.shutdown()
        srv_q4.server_close()
        q4._executor.shutdown(wait=True)

    # --- B. Mistral 5 Nano streaming tool_calls + follow-up role:tool ---
    special_names = [
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]",
    ]
    tekken_data = {
        "config": {"pattern": r".", "default_num_special_tokens": len(special_names), "default_vocab_size": len(special_names) + 256},
        "special_tokens": [{"rank": i, "token_str": s} for i, s in enumerate(special_names)],
        "vocab": [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode()} for b in range(256)],
    }
    with tempfile.TemporaryDirectory() as td:
        tekken_path = Path(td) / "tekken.json"
        tekken_path.write_text(json.dumps(tekken_data), encoding="utf-8")
        tok_m5 = Tekken(tekken_path)
    sp = tok_m5.special

    m5 = Engine.__new__(Engine)
    m5.fmt = "mistral5-nano-lamq-v1"
    m5.args = SimpleNamespace(
        context=8192, max_tokens=128, reasoning_effort="high", temp=0.0, top_p=1.0, top_k=0,
        min_p=0.005, seed=None, prefill_chunk=512, no_repeat_guard=True,
    )
    m5.tok = tok_m5
    m5.hf = tok_m5
    m5.prompt_cache = None
    m5.scheduler = None
    m5.max_concurrent = 1
    m5.capacity_controller = None
    m5.effective_prefill_chunk = 512
    m5._waiting_lock = threading.Lock()
    m5._waiting_requests = 0
    m5._executor = ThreadPoolExecutor(max_workers=1)
    seen_m5_prompts: list[str] = []

    m5_turn1_seq = [
        sp["[THINK]"], *tok_m5.encode("plan"), sp["[/THINK]"],
        sp["[TOOL_CALLS]"], *tok_m5.encode("web_search"), sp["[ARGS]"], *tok_m5.encode('{"query":"MLX"}'),
        sp["[TOOL_CALLS]"], *tok_m5.encode("web_fetch"), sp["[ARGS]"], *tok_m5.encode('{"url":"https://example.com"}'),
        tok_m5.eos,
    ]
    m5_turn2_seq = [sp["[THINK]"], *tok_m5.encode("done"), sp["[/THINK]"], *tok_m5.encode("Answer!"), tok_m5.eos]

    def _m5_gen(ids, **_kw):
        seen_m5_prompts.append(tok_m5.render(ids))
        seq = m5_turn1_seq if len(seen_m5_prompts) == 1 else m5_turn2_seq
        for t in seq:
            yield t

    m5.m = SimpleNamespace(
        config=SimpleNamespace(vocab_size=1024),
        stats=SimpleNamespace(cached_tokens=0, prefill_seconds=0.01, decode_seconds=0.01),
        generate=_m5_gen,
    )

    srv_m5 = BoundedHTTPServer(("127.0.0.1", 0), make_handler(m5, "nano-test"))
    threading.Thread(target=srv_m5.serve_forever, daemon=True).start()
    try:
        st, ctype, raw = _call(
            srv_m5.server_port,
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "search MLX"}], "tools": tool_decls, "stream": True},
        )
        assert st == 200 and ctype == "text/event-stream"
        evs = _parse_sse(raw)
        assert "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in evs if e["choices"]) == "plan"
        tc_chunks = [
            tc
            for e in evs
            if e["choices"] and "tool_calls" in e["choices"][0]["delta"]
            for tc in e["choices"][0]["delta"]["tool_calls"]
        ]
        assert [tc["index"] for tc in tc_chunks] == [0, 1]
        assert [tc["function"]["name"] for tc in tc_chunks] == ["web_search", "web_fetch"]
        assert json.loads(tc_chunks[0]["function"]["arguments"]) == {"query": "MLX"}
        assert json.loads(tc_chunks[1]["function"]["arguments"]) == {"url": "https://example.com"}
        assert [e["choices"][0]["finish_reason"] for e in evs if e["choices"]][-1] == "tool_calls"

        # Follow-up turn with role:tool results
        st2, _, raw2 = _call(
            srv_m5.server_port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "search MLX"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": tc_chunks[0]["id"], "type": "function", "function": tc_chunks[0]["function"]},
                        {"id": tc_chunks[1]["id"], "type": "function", "function": tc_chunks[1]["function"]},
                    ]},
                    {"role": "tool", "tool_call_id": tc_chunks[1]["id"], "name": "web_fetch", "content": "PAGE"},
                    {"role": "tool", "tool_call_id": tc_chunks[0]["id"], "name": "web_search", "content": "SEARCH"},
                ],
                "tools": tool_decls,
                "stream": True,
            },
        )
        assert st2 == 200
        evs2 = _parse_sse(raw2)
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in evs2 if e["choices"]) == "Answer!"
        assert [e["choices"][0]["finish_reason"] for e in evs2 if e["choices"]][-1] == "stop"
        # Verify Tekken reordered parallel tool results to match call order (SEARCH before PAGE).
        assert "[TOOL_RESULTS]SEARCH[/TOOL_RESULTS][TOOL_RESULTS]PAGE[/TOOL_RESULTS]" in seen_m5_prompts[-1]
    finally:
        srv_m5.shutdown()
        srv_m5.server_close()
        m5._executor.shutdown(wait=True)


def test_zero_thread_deadline_and_polling_efficiency() -> None:
    import socket as _socket
    import time
    from unittest.mock import patch
    from runtime_mlx.server import BoundedHTTPServer, ServerState, make_handler
    from runtime_mlx.server import handlers as srv_handlers
    from runtime_mlx.server import management as srv_mgmt

    eng = SimpleNamespace(
        args=SimpleNamespace(context=8192, reasoning_effort="medium", no_repeat_guard=False),
        fmt="qwen4-packed-1",
        drafter=None,
        m=None,
        prompt_cache=None,
        close=lambda: None,
    )
    state = ServerState(model="qwen4", model_id="qwen4", phase="ready", engine=eng)
    handler = make_handler(eng, "qwen4", state=state)
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        # 1. Sustained /v1/status polling must spawn ZERO threading.Timer threads and expose reasoning efforts.
        with patch.object(threading, "Timer", side_effect=AssertionError("Timer thread must not be spawned")):
            threads_before = threading.active_count()
            for _ in range(30):
                st, _, raw = _call(port, "GET", "/v1/status")
                assert st == 200
            snap = json.loads(raw)
            assert snap["reasoning_effort"] == "high"
            assert snap["available_reasoning_efforts"] == ["off", "low", "high", "xhigh"]
            # Allow brief worker thread unwind; thread count stays flat.
            deadline = time.monotonic() + 2.0
            while threading.active_count() > threads_before + 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert threading.active_count() <= threads_before + 1

        # 2. GET /v1/settings must NOT call state.snapshot() or read_system_memory().
        with patch.object(state, "snapshot", side_effect=AssertionError("settings must not call state.snapshot()")):
            st_set, _, raw_set = _call(port, "GET", "/v1/settings")
            assert st_set == 200
            assert json.loads(raw_set)["reasoning_effort"] == "high"

        # 3. GET /v1/catalog must NOT call state.snapshot() and must cache hardware profile (no repeat sysctl).
        hw_calls = [0]
        orig_hw = srv_mgmt.detect_hardware

        def _counting_hw(*a, **kw):
            hw_calls[0] += 1
            return orig_hw(*a, **kw)

        with patch.object(srv_mgmt, "detect_hardware", side_effect=_counting_hw), \
             patch.object(state, "snapshot", side_effect=AssertionError("catalog must not call state.snapshot()")):
            srv_mgmt._HW_PROFILE_CACHE = None
            assert _call(port, "GET", "/v1/catalog")[0] == 200
            assert _call(port, "GET", "/v1/catalog")[0] == 200
            assert _call(port, "GET", "/v1/catalog")[0] == 200
            assert hw_calls[0] == 1

        # 4. Slowloris partial header times out cleanly at wall-clock deadline with zero Timer threads.
        orig_timeout = handler.timeout
        handler.timeout = 0.25
        try:
            s = _socket.create_connection(("127.0.0.1", port), timeout=3.0)
            try:
                s.sendall(b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n")
                # Drip bytes slowly past the 0.25s total deadline.
                t0 = time.monotonic()
                closed = False
                for _ in range(10):
                    time.sleep(0.06)
                    try:
                        s.sendall(b"X-Pad: a\r\n")
                    except OSError:
                        closed = True
                        break
                    s.settimeout(0.02)
                    try:
                        chunk = s.recv(16)
                        if chunk == b"":
                            closed = True
                            break
                    except _socket.timeout:
                        pass
                    except OSError:
                        closed = True
                        break
                assert closed or (time.monotonic() - t0) < 2.0
                # Server must still answer normally right after the timed-out connection.
                assert _call(port, "GET", "/v1/status")[0] == 200
            finally:
                s.close()
        finally:
            handler.timeout = orig_timeout
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    test_output_parser()
    test_tool_calls_require_a_complete_declared_json_frame()
    test_prepare_carries_only_declared_tool_names()
    test_normalize_messages()
    test_http_round_trip()
    test_network_auth_and_generation_admission()
    test_ui_page_and_same_origin_requests()
    test_engine_keeps_a_model_thread_across_clients()
    test_anthropic_messages_endpoint()
    test_openai_responses_endpoint()
    test_repetition_guard()
    test_disk_prompt_cache_delta_round_trip()
    test_continuous_batch_server_wiring()
    test_qwen4_output_parser_and_effort()
    test_qwen4_serve_args_and_engine_wiring()
    test_qwen4_disk_prompt_cache_delta_and_restart()
    test_qwen4_hardware_aware_defaults()
    test_responses_input_image_preserved()
    test_status_lifecycle_and_cache_clear()
    test_serve_sigterm_closes_engine_cleanly()
    test_hf_progress_tqdm_compatibility_and_no_double_count()
    test_sse_keepalive_during_prefill_and_silent_tool_buffering()
    test_gpu_expert_cache_status_telemetry()
    test_per_model_sampling_defaults_in_prepare()
    test_qwen4_parser_tool_call_edge_cases()
    test_streaming_tool_calls_round_trip_qwen4_and_mistral5()
    test_zero_thread_deadline_and_polling_efficiency()
    print("ALL LAMQ6 SERVE TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
