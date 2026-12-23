"""HTTP integration, concurrency, disconnect-cancellation, SSRF, and security tests for `/v1/tools*`."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from runtime_mlx.server import BoundedHTTPServer, RequestError, ServerState, make_handler
from runtime_mlx.server.connectors import ConnectorManager
from runtime_mlx.server.web_tools import WebToolExecutor, WebToolsConfig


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


def _start_server(
    tool_executor: object,
    *,
    phase: str = "unloaded",
    engine: object | None = None,
    ui: bool = False,
    api_key: str | None = None,
    loopback: bool = True,
    connector_manager: object | None = None,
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
        tool_executor=tool_executor,
        connector_manager=connector_manager,
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_tools_list_validation_and_ssrf_returns_200_error_result(tmp_path: Path) -> None:
    cfg = WebToolsConfig(env={"LAMQ_SEARCH_NO_BX_CONFIG": "1"}, which=lambda _name: None)
    executor = WebToolExecutor(config=cfg)
    conn_mgr = ConnectorManager(config_path=tmp_path / "integrations.json", env={})
    srv = _start_server(executor, phase="unloaded", connector_manager=conn_mgr)
    try:
        port = srv.server_port

        # GET /v1/tools and /tools work even while model is unloaded.
        for path in ("/v1/tools", "/tools"):
            st, _, raw = _req(port, "GET", path)
            assert st == 200
            data = json.loads(raw)
            assert data["object"] == "list"
            assert data["web_search_ready"] is False
            names = [t["name"] for t in data["tools"]]
            assert names == [
                "web_search",
                "web_fetch",
                "mail_list_folders",
                "mail_search",
                "mail_read",
                "files_search",
                "files_read",
            ]
            assert [t["connector"] for t in data["tools"]] == [
                "web",
                "web",
                "mail",
                "mail",
                "mail",
                "folders",
                "folders",
            ]
            assert set(data["connectors"]) == {"web", "mail", "folders"}
            assert data["connectors"]["mail"]["enabled"] is False
            assert data["connectors"]["folders"]["enabled"] is False
            # Only available tools (web_fetch) appear in openai_tools.
            assert [t["function"]["name"] for t in data["openai_tools"]] == ["web_fetch"]

        # Envelope validation errors -> 400 / 404 / 413.
        assert _req(port, "POST", "/v1/tools/execute", body={})[0] == 400
        assert _req(port, "POST", "/v1/tools/execute", body={"name": ""})[0] == 400
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_fetch", "call_id": 123})[0] == 400
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_fetch", "extra": True})[0] == 400
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "nonexistent_tool", "arguments": {}})[0] == 404
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_fetch", "arguments": "{bad json"})[0] == 400

        oversized = json.dumps({"name": "web_fetch", "arguments": {"url": "https://example.com/" + ("a" * 70000)}}).encode()
        assert _req(port, "POST", "/v1/tools/execute", raw_body=oversized, headers={"Content-Type": "application/json"})[0] == 413

        # Runtime SSRF block returns HTTP 200 with ok=False and pi-formatted role:tool content.
        for blocked_url in ("http://127.0.0.1:1/", "http://169.254.169.254/latest/meta-data/"):
            st_ssrf, _, raw_ssrf = _req(
                port,
                "POST",
                "/v1/tools/execute",
                body={"name": "web_fetch", "arguments": {"url": blocked_url}, "call_id": "call_ssrf"},
            )
            assert st_ssrf == 200, raw_ssrf
            res = json.loads(raw_ssrf)
            assert res["call_id"] == "call_ssrf"
            assert res["name"] == "web_fetch"
            assert res["ok"] is False
            assert res["content"].startswith("web_fetch failed:")
    finally:
        srv.shutdown()
        srv.server_close()


def test_tools_run_outside_model_semaphore_with_bounded_concurrency() -> None:
    gen_entered = threading.Event()
    gen_release = threading.Event()
    entered_lock = threading.Lock()
    entered_count = [0]
    both_entered = threading.Event()
    tool_release = threading.Event()

    class _BlockingEngine:
        fmt = "qwen4-packed-1"
        max_concurrent = 1
        args = SimpleNamespace(context=4096, reasoning_effort="medium", no_repeat_guard=True)

        def prepare(self, req: dict) -> dict:
            return {"req": req}

        def run(self, _job: dict, emit, _gone):
            gen_entered.set()
            gen_release.wait(5.0)
            emit("content", "done")
            return {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"

        def close(self) -> None:
            pass

    class _StubToolExecutor:
        max_concurrent = 2

        def describe(self) -> dict:
            return {"object": "list", "tools": [], "openai_tools": [], "web_search_ready": True}

        def execute(self, name: str, arguments, *, call_id=None, cancel_event=None) -> dict:
            if name == "fast":
                return {"call_id": call_id, "name": name, "ok": True, "content": "fast-ok", "error": None, "details": {}}
            if name != "slow":
                raise RequestError(404, f"unknown tool: {name}")
            with entered_lock:
                entered_count[0] += 1
                if entered_count[0] >= 2:
                    both_entered.set()
            tool_release.wait(5.0)
            return {"call_id": call_id, "name": name, "ok": True, "content": "slow-ok", "error": None, "details": {}}

    srv = _start_server(_StubToolExecutor(), phase="ready", engine=_BlockingEngine())
    try:
        port = srv.server_port
        # 1. Hold generation semaphore; tool execution must NOT block or deadlock.
        gen_thread = threading.Thread(
            target=lambda: _req(port, "POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "hi"}]})
        )
        gen_thread.start()
        assert gen_entered.wait(5.0)

        st_fast, _, raw_fast = _req(port, "POST", "/v1/tools/execute", body={"name": "fast", "arguments": {}, "call_id": "c0"})
        assert st_fast == 200 and json.loads(raw_fast)["content"] == "fast-ok"

        gen_release.set()
        gen_thread.join(timeout=5.0)

        # 2. Saturate max_concurrent=2 -> 3rd concurrent request gets HTTP 429 immediately with zero extra worker thread.
        results: list[int] = []
        workers = [
            threading.Thread(
                target=lambda idx=i: results.append(
                    _req(port, "POST", "/v1/tools/execute", body={"name": "slow", "arguments": {}, "call_id": f"c{idx}"})[0]
                )
            )
            for i in range(2)
        ]
        for w in workers:
            w.start()
        assert both_entered.wait(5.0)

        st_429, _, raw_429 = _req(port, "POST", "/v1/tools/execute", body={"name": "fast", "arguments": {}})
        assert st_429 == 429, raw_429
        assert json.loads(raw_429)["error"]["type"] == "rate_limit_error"

        tool_release.set()
        for w in workers:
            w.join(timeout=5.0)
        assert results == [200, 200]
    finally:
        tool_release.set()
        gen_release.set()
        srv.shutdown()
        srv.server_close()


def test_tools_execute_disconnect_sets_cancel_event_and_reaps_worker() -> None:
    started = threading.Event()
    cancelled = threading.Event()

    class _CancellableExecutor:
        max_concurrent = 2

        def describe(self) -> dict:
            return {"object": "list", "tools": [], "openai_tools": [], "web_search_ready": True}

        def execute(self, name: str, arguments, *, call_id=None, cancel_event=None) -> dict:
            started.set()
            assert cancel_event is not None
            if cancel_event.wait(5.0):
                cancelled.set()
            return {"call_id": call_id, "name": name, "ok": False, "content": "cancelled", "error": "cancelled", "details": {}}

    srv = _start_server(_CancellableExecutor(), phase="unloaded")
    try:
        port = srv.server_port
        threads_before = threading.active_count()
        body = json.dumps({"name": "web_fetch", "arguments": {"url": "https://example.com"}}).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(
            f"POST /v1/tools/execute HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
            + body
        )
        assert started.wait(5.0)
        # Abruptly disconnect client (simulates Stop button / AbortController.abort()).
        sock.close()
        assert cancelled.wait(3.0), "server did not propagate client disconnect to tool cancel_event"

        deadline = time.monotonic() + 2.0
        while threading.active_count() > threads_before + 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert threading.active_count() <= threads_before + 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_tools_execute_slow_disconnect_holds_semaphore_until_worker_exits() -> None:
    from unittest.mock import patch
    from runtime_mlx.server import handlers as srv_handlers

    started = threading.Event()
    unblock = threading.Event()
    exited = threading.Event()

    class _UninterruptibleSlowExecutor:
        max_concurrent = 1

        def describe(self) -> dict:
            return {"object": "list", "tools": [], "openai_tools": [], "web_search_ready": True}

        def execute(self, name: str, arguments, *, call_id=None, cancel_event=None) -> dict:
            if name == "fast":
                return {"call_id": call_id, "name": name, "ok": True, "content": "ok", "error": None, "details": {}}
            started.set()
            try:
                # Simulate a blocking syscall that ignores cancel_event until unblock fires.
                unblock.wait(5.0)
                return {"call_id": call_id, "name": name, "ok": True, "content": "slow", "error": None, "details": {}}
            finally:
                exited.set()

    srv = _start_server(_UninterruptibleSlowExecutor(), phase="unloaded")
    try:
        port = srv.server_port
        with patch.object(srv_handlers, "_TOOL_DISCONNECT_JOIN_TIMEOUT", 0.05):
            body = json.dumps({"name": "slow", "arguments": {}}).encode("utf-8")
            sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            sock.sendall(
                f"POST /v1/tools/execute HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            assert started.wait(5.0)
            # Disconnect client; handler's 0.05s join times out while worker is still blocked.
            sock.close()
            time.sleep(0.3)
            assert not exited.is_set()

            # Semaphore MUST still be held (429) while the orphaned worker is alive — zero drift!
            st_429, _, raw_429 = _req(port, "POST", "/v1/tools/execute", body={"name": "fast", "arguments": {}})
            assert st_429 == 429, raw_429

            # Once the slow worker finally exits, the slot must be cleanly released (200).
            unblock.set()
            assert exited.wait(5.0)
            deadline = time.monotonic() + 2.0
            st_ok = 429
            while time.monotonic() < deadline:
                st_ok, _, _ = _req(port, "POST", "/v1/tools/execute", body={"name": "fast", "arguments": {}})
                if st_ok == 200:
                    break
                time.sleep(0.02)
            assert st_ok == 200
    finally:
        unblock.set()
        srv.shutdown()
        srv.server_close()


def test_tools_security_tailscale_origin_and_api_key() -> None:
    class _EchoExecutor:
        max_concurrent = 2

        def describe(self) -> dict:
            return {"object": "list", "tools": [], "openai_tools": [], "web_search_ready": True}

        def execute(self, name: str, arguments, *, call_id=None, cancel_event=None) -> dict:
            return {"call_id": call_id, "name": name, "ok": True, "content": "ok", "error": None, "details": {}}

    # 1. Loopback + UI: Tailscale Serve same-origin works; cross-origin/spoofed blocked.
    srv = _start_server(_EchoExecutor(), ui=True, loopback=True)
    try:
        port = srv.server_port
        ts_base = {"Host": "mac-mini.tail1234.ts.net", "X-Forwarded-Proto": "https"}
        ts_same = {**ts_base, "Origin": "https://mac-mini.tail1234.ts.net", "Sec-Fetch-Site": "same-origin"}
        evil = {**ts_base, "Origin": "https://evil.example.com", "Sec-Fetch-Site": "cross-site"}
        evil_site = {**ts_base, "Sec-Fetch-Site": "cross-site"}
        spoofed = {"Host": "mac-mini.tail1234.ts.net"}

        assert _req(port, "GET", "/v1/tools", headers=ts_same)[0] == 200
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_search", "arguments": {"query": "hi"}}, headers=ts_same)[0] == 200

        for bad in (evil, evil_site, spoofed):
            assert _req(port, "GET", "/v1/tools", headers=bad)[0] == 403
            assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_search", "arguments": {}}, headers=bad)[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Off-loopback server enforces API key.
    srv_net = _start_server(_EchoExecutor(), ui=True, loopback=False, api_key="tools-secret")
    try:
        port = srv_net.server_port
        assert _req(port, "GET", "/v1/tools")[0] == 401
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_search", "arguments": {}})[0] == 401

        auth = {"Authorization": "Bearer tools-secret"}
        assert _req(port, "GET", "/v1/tools", headers=auth)[0] == 200
        assert _req(port, "POST", "/v1/tools/execute", body={"name": "web_search", "arguments": {}}, headers=auth)[0] == 200
    finally:
        srv_net.shutdown()
        srv_net.server_close()


def test_web_search_quota_tracker_and_integrations_api(tmp_path: Path) -> None:
    """Verify monthly Brave search quota persistence, header capture, rollover, and `/v1/integrations` PATCH."""
    from runtime_mlx.server.web_tools import SearchQuotaTracker, WebToolExecutor, WebToolsConfig

    usage_file = tmp_path / "web_usage.json"
    clock = [1798000000.0]  # 2026-12-23 UTC
    tracker = SearchQuotaTracker(path=usage_file, default_limit=1000, now_fn=lambda: clock[0])
    snap0 = tracker.snapshot()
    assert snap0["used"] == 0
    assert snap0["limit"] == 1000
    assert snap0["remaining"] == 1000
    assert snap0["source"] == "tracked"

    # Simulated metered Brave headers (`monthly_limit == 0`) keep local tracked budget while capturing reset_at.
    snap1 = tracker.record_search(
        {"X-RateLimit-Limit": "50, 0", "X-RateLimit-Remaining": "49, 0", "X-RateLimit-Reset": "1, 700000"}
    )
    assert snap1["used"] == 1
    assert snap1["remaining"] == 999
    assert snap1["source"] == "tracked"
    assert snap1["reset_at"] == int(clock[0]) + 700000
    assert (usage_file.stat().st_mode & 0o777) == 0o600

    # Reload from disk preserves persisted count & limit.
    reloaded = SearchQuotaTracker(path=usage_file, default_limit=1000, now_fn=lambda: clock[0])
    assert reloaded.snapshot()["used"] == 1

    # Capped Brave headers (`monthly_limit > 0`) report exact live Brave counts.
    snap2 = reloaded.record_search(
        {"X-RateLimit-Limit": "1, 2000", "X-RateLimit-Remaining": "0, 1750", "X-RateLimit-Reset": "1, 500000"}
    )
    assert snap2["source"] == "brave_headers"
    assert snap2["limit"] == 2000
    assert snap2["remaining"] == 1750
    assert snap2["used"] == 250

    # Calendar month rollover resets usage while preserving configured monthly_limit.
    reloaded.update({"monthly_limit": 1500, "used": 40})
    clock[0] = 1798761700.0  # 2027-01-01 UTC
    snap_new_month = reloaded.snapshot()
    assert snap_new_month["month"] == "2027-01"
    assert snap_new_month["used"] == 0
    assert snap_new_month["limit"] == 1500
    assert snap_new_month["remaining"] == 1500

    # End-to-end `/v1/integrations` GET + PATCH `web` + `/v1/tools` quota exposure.
    exec_obj = WebToolExecutor(WebToolsConfig(env={"LAMQ_WEB_USAGE_PATH": str(tmp_path / "srv_usage.json")}, which=lambda _: None))
    srv = _start_server(exec_obj, ui=True, loopback=True)
    try:
        port = srv.server_port
        st_g, _, raw_g = _req(port, "GET", "/v1/integrations")
        assert st_g == 200
        data_g = json.loads(raw_g)
        assert data_g["web"]["quota"]["limit"] == 1000
        assert data_g["web"]["quota"]["remaining"] == 1000

        st_p, _, raw_p = _req(port, "PATCH", "/v1/integrations", body={"web": {"monthly_limit": 2000, "used": 85}})
        assert st_p == 200, raw_p
        data_p = json.loads(raw_p)
        assert data_p["web"]["quota"]["used"] == 85
        assert data_p["web"]["quota"]["limit"] == 2000
        assert data_p["web"]["quota"]["remaining"] == 1915

        st_r, _, raw_r = _req(port, "PATCH", "/v1/integrations", body={"web": {"reset": True}})
        assert st_r == 200
        assert json.loads(raw_r)["web"]["quota"]["used"] == 0
        assert json.loads(raw_r)["web"]["quota"]["remaining"] == 2000

        st_bad, _, _ = _req(port, "PATCH", "/v1/integrations", body={"web": {"monthly_limit": -5}})
        assert st_bad == 400

        st_t, _, raw_t = _req(port, "GET", "/v1/tools")
        assert st_t == 200
        tools_data = json.loads(raw_t)
        assert tools_data["web_search_quota"]["limit"] == 2000
        assert tools_data["connectors"]["web"]["quota"]["remaining"] == 2000
    finally:
        srv.shutdown()
        srv.server_close()
