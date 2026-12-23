"""HTTP integration, security, persistence, and leak tests for `/v1/conversations*`."""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from runtime_mlx.server import BoundedHTTPServer, ServerState, make_handler
from runtime_mlx.server.conversations import ConversationStore


def _req(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        payload = raw_body
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _open_fd_count() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return 0


def _start_server(
    store: ConversationStore,
    *,
    phase: str = "unloaded",
    engine: object | None = None,
    ui: bool = False,
    api_key: str | None = None,
    loopback: bool = True,
) -> BoundedHTTPServer:
    state = ServerState(
        model=None if phase == "unloaded" else "qwen4-test",
        model_id=None if phase == "unloaded" else "qwen4-test",
        host="127.0.0.1" if loopback else "0.0.0.0",
        ui_enabled=ui,
        phase=phase,
        engine=engine,
        management_enabled=loopback,
    )
    handler = make_handler(
        engine,
        "qwen4-test",
        api_key=api_key,
        loopback=loopback,
        ui=ui,
        state=state,
        conversation_store=store,
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_conversations_crud_search_and_validation(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "chats.sqlite3")
    srv = _start_server(store, phase="unloaded")
    try:
        port = srv.server_port

        # Empty list works even when no model is loaded.
        st, _, raw = _req(port, "GET", "/v1/conversations")
        assert st == 200
        listing = json.loads(raw)
        assert listing == {"object": "list", "data": [], "total": 0, "limit": 50, "offset": 0}

        # Empty POST body creates an untitled conversation (201).
        st_empty, _, raw_empty = _req(port, "POST", "/v1/conversations")
        assert st_empty == 201
        c_empty = json.loads(raw_empty)
        assert c_empty["id"] and c_empty["messages"] == [] and c_empty["message_count"] == 0
        assert isinstance(c_empty["created_at"], (int, float))

        # Explicit Content-Length: 0 also creates a conversation cleanly.
        st_zero, _, raw_zero = _req(port, "POST", "/conversations", raw_body=b"", headers={"Content-Length": "0"})
        assert st_zero == 201
        c_zero = json.loads(raw_zero)
        # Advance clock past 1ms timestamp rounding so the 3rd conversation sorts deterministically newest.
        time.sleep(0.005)

        # Create with messages (reasoning + tool calls + role:tool + usage), auto-titled from first user message.
        rich_msgs = [
            {"role": "user", "content": "Check latest MLX 100%_release notes"},
            {
                "role": "assistant",
                "content": None,
                "reasoning": "Need to search first",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"MLX"}'}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "web_search",
                "content": '[{"title":"MLX","url":"https://example.com"}]',
                "details": {"query": "MLX", "result_count": 1, "truncated": False, "backend": "brave_api"},
            },
            {
                "role": "assistant",
                "content": "Here are the latest MLX notes.",
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                "state": "complete",
            },
        ]
        st_c, _, raw_c = _req(
            port,
            "POST",
            "/v1/conversations",
            body={
                "model_id": "Qwen4-14.0GB",
                "reasoning_effort": "high",
                "system_prompt": "Be concise.",
                "tools_enabled": True,
                "messages": rich_msgs,
            },
        )
        assert st_c == 201, raw_c
        created = json.loads(raw_c)
        cid = created["id"]
        assert created["title_locked"] is False
        assert "MLX" in created["title"]
        assert created["model_id"] == "Qwen4-14.0GB"
        assert created["reasoning_effort"] == "high"
        assert created["system_prompt"] == "Be concise."
        assert created["tools_enabled"] is True
        assert created["messages"] == rich_msgs
        assert created["message_count"] == 4

        # List summaries omit heavy messages and system_prompt blobs.
        st_l, _, raw_l = _req(port, "GET", "/v1/conversations?limit=10&offset=0")
        assert st_l == 200
        l_body = json.loads(raw_l)
        assert l_body["total"] == 3
        first = l_body["data"][0]
        assert first["id"] == cid
        assert "messages" not in first and "system_prompt" not in first
        assert first["message_count"] == 4

        # Search query with SQL LIKE wildcards (% and _) must match literally.
        st_q, _, raw_q = _req(port, "GET", "/v1/conversations?q=100%25_release")
        assert st_q == 200
        q_body = json.loads(raw_q)
        assert q_body["total"] == 1 and q_body["data"][0]["id"] == cid

        # GET by ID restores full transcript including reasoning and tool calls.
        st_g, _, raw_g = _req(port, "GET", f"/v1/conversations/{cid}")
        assert st_g == 200
        fetched = json.loads(raw_g)
        assert fetched["messages"] == rich_msgs and fetched["system_prompt"] == "Be concise."

        # PATCH updates title (locking it) and metadata; rejects unknown keys.
        st_p, _, raw_p = _req(
            port,
            "PATCH",
            f"/v1/conversations/{cid}",
            body={"title": "MLX Notes", "reasoning_effort": "xhigh", "tools_enabled": False},
        )
        assert st_p == 200, raw_p
        patched = json.loads(raw_p)
        assert patched["title"] == "MLX Notes" and patched["title_locked"] is True
        assert patched["reasoning_effort"] == "xhigh" and patched["tools_enabled"] is False

        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"unknown_field": 1})[0] == 400

        # Invalid query parameters and missing IDs return clean 400/404.
        assert _req(port, "GET", "/v1/conversations?limit=0")[0] == 400
        assert _req(port, "GET", "/v1/conversations?limit=201")[0] == 400
        assert _req(port, "GET", "/v1/conversations?limit=abc")[0] == 400
        assert _req(port, "GET", "/v1/conversations?offset=-1")[0] == 400
        assert _req(port, "GET", "/v1/conversations/nonexistent-id-123")[0] == 404
        assert _req(port, "PATCH", "/v1/conversations/nonexistent-id-123", body={"title": "x"})[0] == 404
        assert _req(port, "DELETE", "/v1/conversations/nonexistent-id-123")[0] == 404
        assert _req(port, "GET", "/v1/conversations/bad%2Fid")[0] == 400

        # DELETE removes conversation cleanly and is reported as 404 afterwards.
        st_d, _, raw_d = _req(port, "DELETE", f"/conversations/{cid}")
        assert st_d == 200 and json.loads(raw_d) == {"deleted": True, "id": cid}
        assert _req(port, "GET", f"/v1/conversations/{cid}")[0] == 404
        assert _req(port, "DELETE", f"/v1/conversations/{cid}")[0] == 404

        # Clean up other created conversations.
        assert _req(port, "DELETE", f"/v1/conversations/{c_empty['id']}")[0] == 200
        assert _req(port, "DELETE", f"/v1/conversations/{c_zero['id']}")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_conversations_persist_across_server_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.sqlite3"
    srv1 = _start_server(ConversationStore(db_path), phase="unloaded")
    try:
        st, _, raw = _req(
            srv1.server_port,
            "POST",
            "/v1/conversations",
            body={
                "title": "Cross-device session",
                "model_id": "Mistral5-Nano",
                "messages": [
                    {"role": "user", "content": "Hello from phone"},
                    {"role": "assistant", "content": "Hi there!", "reasoning": "Greeting"},
                ],
            },
        )
        assert st == 201
        cid = json.loads(raw)["id"]
    finally:
        srv1.shutdown()
        srv1.server_close()

    # Restart a fresh server pointed at the same SQLite DB and verify full history restores.
    srv2 = _start_server(ConversationStore(db_path), phase="unloaded")
    try:
        st, _, raw = _req(srv2.server_port, "GET", f"/v1/conversations/{cid}")
        assert st == 200
        got = json.loads(raw)
        assert got["title"] == "Cross-device session"
        assert got["model_id"] == "Mistral5-Nano"
        assert len(got["messages"]) == 2
        assert got["messages"][1]["reasoning"] == "Greeting"
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_conversations_security_tailscale_origin_and_api_key(tmp_path: Path) -> None:
    # 1. Loopback + UI: Tailscale Serve same-origin allowed; cross-origin / spoofed blocked.
    srv = _start_server(ConversationStore(tmp_path / "sec1.sqlite3"), ui=True, loopback=True)
    try:
        port = srv.server_port
        ts_base = {
            "Host": "mac-mini.tail1234.ts.net",
            "X-Forwarded-Proto": "https",
            "Tailscale-User-Login": "user@example.com",
        }
        ts_same = {**ts_base, "Origin": "https://mac-mini.tail1234.ts.net", "Sec-Fetch-Site": "same-origin"}
        safari_same = {**ts_base, "Origin": "null", "Sec-Fetch-Site": "same-origin"}
        evil_origin = {**ts_base, "Origin": "https://evil.example.com", "Sec-Fetch-Site": "cross-site"}
        evil_site = {**ts_base, "Sec-Fetch-Site": "cross-site"}
        spoofed_ts = {"Host": "mac-mini.tail1234.ts.net"}

        st_c, _, raw_c = _req(port, "POST", "/v1/conversations", body={"title": "TS Chat"}, headers=ts_same)
        assert st_c == 201
        cid = json.loads(raw_c)["id"]

        assert _req(port, "GET", "/v1/conversations", headers=ts_same)[0] == 200
        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "Safari Edit"}, headers=safari_same)[0] == 200

        # Blocked cross-origin, cross-site, and unforwarded .ts.net requests.
        for bad_hdrs in (evil_origin, evil_site, spoofed_ts):
            assert _req(port, "GET", "/v1/conversations", headers=bad_hdrs)[0] == 403
            assert _req(port, "POST", "/v1/conversations", body={}, headers=bad_hdrs)[0] == 403
            assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "x"}, headers=bad_hdrs)[0] == 403
            assert _req(port, "DELETE", f"/v1/conversations/{cid}", headers=bad_hdrs)[0] == 403

        assert _req(port, "DELETE", f"/v1/conversations/{cid}", headers=ts_same)[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Off-loopback server enforces API key on every conversation method.
    srv_net = _start_server(
        ConversationStore(tmp_path / "sec2.sqlite3"),
        ui=True,
        loopback=False,
        api_key="conv-secret",
    )
    try:
        port = srv_net.server_port
        auth = {"Authorization": "Bearer conv-secret"}
        xkey = {"x-api-key": "conv-secret"}

        assert _req(port, "GET", "/v1/conversations")[0] == 401
        assert _req(port, "POST", "/v1/conversations", body={})[0] == 401

        st, _, raw = _req(port, "POST", "/v1/conversations", body={"title": "Authed"}, headers=auth)
        assert st == 201
        cid = json.loads(raw)["id"]

        assert _req(port, "GET", f"/v1/conversations/{cid}")[0] == 401
        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "x"})[0] == 401
        assert _req(port, "DELETE", f"/v1/conversations/{cid}")[0] == 401

        assert _req(port, "GET", f"/v1/conversations/{cid}", headers=xkey)[0] == 200
        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "Updated"}, headers=auth)[0] == 200
        assert _req(port, "DELETE", f"/v1/conversations/{cid}", headers=xkey)[0] == 200
    finally:
        srv_net.shutdown()
        srv_net.server_close()


def test_conversations_non_blocking_and_zero_fd_or_thread_leak(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    class _BlockingEngine:
        fmt = "qwen4-packed-1"
        max_concurrent = 1
        args = SimpleNamespace(context=4096, reasoning_effort="medium", no_repeat_guard=True)

        def prepare(self, req: dict) -> dict:
            return {"req": req}

        def run(self, _job: dict, emit, _gone):
            entered.set()
            release.wait(5.0)
            emit("content", "done")
            return {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"

        def close(self) -> None:
            pass

    srv = _start_server(ConversationStore(tmp_path / "leak.sqlite3"), phase="ready", engine=_BlockingEngine())
    try:
        port = srv.server_port
        # Hold the single model generation semaphore and confirm conversations stay responsive.
        holder = threading.Thread(
            target=lambda: _req(port, "POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "hi"}]})
        )
        holder.start()
        assert entered.wait(5.0)

        st, _, raw = _req(port, "POST", "/v1/conversations", body={"title": "During Gen"})
        assert st == 201
        cid = json.loads(raw)["id"]
        assert _req(port, "GET", f"/v1/conversations/{cid}")[0] == 200
        assert _req(port, "DELETE", f"/v1/conversations/{cid}")[0] == 200

        release.set()
        holder.join(timeout=5.0)

        # Warm up and verify sustained CRUD cycles leave thread and FD counts flat.
        fd_before = _open_fd_count()
        threads_before = threading.active_count()
        for i in range(40):
            s_c, _, r_c = _req(port, "POST", "/v1/conversations", body={"messages": [{"role": "user", "content": f"msg {i}"}]})
            assert s_c == 201
            cur_id = json.loads(r_c)["id"]
            assert _req(port, "PATCH", f"/v1/conversations/{cur_id}", body={"title": f"Chat {i}"})[0] == 200
            assert _req(port, "GET", "/v1/conversations")[0] == 200
            assert _req(port, "DELETE", f"/v1/conversations/{cur_id}")[0] == 200

        deadline = time.monotonic() + 2.0
        while threading.active_count() > threads_before + 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert threading.active_count() <= threads_before + 1
        fd_after = _open_fd_count()
        if fd_before > 0:
            assert fd_after <= fd_before + 2, f"FD leak detected: before={fd_before}, after={fd_after}"
    finally:
        srv.shutdown()
        srv.server_close()
