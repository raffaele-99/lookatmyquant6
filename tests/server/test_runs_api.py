"""Integration, resumability, cancellation, lifecycle-guard, security, and leak tests for server-managed runs."""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from runtime_mlx.mistral5.tokenizer import Tekken
from runtime_mlx.server import (
    MAX_TOOL_ROUNDS,
    BoundedHTTPServer,
    ClientGone,
    ModelLifecycleManager,
    RequestError,
    RunManager,
    RuntimeSettings,
    ServerState,
    add_serve_args,
    make_handler,
)
from runtime_mlx.server.connectors import ConnectorManager
from runtime_mlx.server.conversations import MAX_CONVERSATION_BYTES, ConversationStore
from runtime_mlx.server.parsers import Qwen4OutputParser
from runtime_mlx.server.protocols import normalize_messages, request_tools
from runtime_mlx.server.runs import (
    MAX_TEXT_ATTACHMENT_BYTES,
    _TOOL_LIMIT_NOTICE,
    _TOOL_LIMIT_REJECT_CONTENT,
    _build_history_messages,
    engine_vision_supported,
)


def _req(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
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


def _parse_sse_stream(
    resp: http.client.HTTPResponse,
    *,
    stop_after: int | None = None,
    include_comments: bool = False,
) -> list[dict[str, Any]]:
    """Read framed SSE events incrementally from an open chunked HTTPResponse."""
    events: list[dict[str, Any]] = []
    cur_id: int | None = None
    cur_event: str | None = None
    cur_data: list[str] = []

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if cur_event is not None or cur_data:
                raw_json = "\n".join(cur_data)
                data = json.loads(raw_json) if raw_json else {}
                events.append({"id": cur_id, "event": cur_event, "data": data})
                cur_id = None
                cur_event = None
                cur_data = []
                if stop_after is not None and len(events) >= stop_after:
                    break
            continue
        if line.startswith(":"):
            if include_comments:
                events.append({"id": None, "event": "comment", "data": line[1:].strip()})
                if stop_after is not None and len(events) >= stop_after:
                    break
            continue
        if line.startswith("id:"):
            raw_id = line[3:].strip()
            cur_id = int(raw_id) if raw_id.isdigit() else None
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].lstrip())
    return events


def _open_sse(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path, headers=dict(headers or {}))
    resp = conn.getresponse()
    return conn, resp


def _read_all_sse(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    include_comments: bool = False,
) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
    conn, resp = _open_sse(port, path, headers=headers)
    try:
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            resp.read()
            return resp.status, hdrs, []
        evs = _parse_sse_stream(resp, include_comments=include_comments)
        return resp.status, hdrs, evs
    finally:
        conn.close()


def _wait_run_terminal(
    port: int,
    run_id: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st, _, raw = _req(port, "GET", f"/v1/runs/{run_id}", headers=headers)
        assert st == 200, raw
        last = json.loads(raw)
        if last.get("status") != "running":
            return last
        time.sleep(0.015)
    raise AssertionError(f"run {run_id} did not terminate in {timeout}s; last={last}")


def _open_fd_count() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return 0


class _ScriptedEngine:
    """Thread-safe scripted stub engine supporting multi-round tool loops, gates, and cancellation."""

    def __init__(self, round_fn, *, prepare_fn=None) -> None:
        self._round_fn = round_fn
        self._prepare_fn = prepare_fn
        self.fmt = "qwen4-packed-1"
        self.max_concurrent = 1
        self.last_generation_tps = 42.5
        self.args = SimpleNamespace(context=8192, reasoning_effort="medium", no_repeat_guard=True)
        self.prepared_reqs: list[dict[str, Any]] = []
        self._call_idx = 0
        self._lock = threading.Lock()
        self.closed = False

    def prepare(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.prepared_reqs.append(req)
            idx = self._call_idx
            self._call_idx += 1
        if self._prepare_fn is not None:
            return self._prepare_fn(idx, req)
        return {"round_call": idx, "req": req}

    def run(self, job: dict[str, Any], emit, gone):
        return self._round_fn(job, emit, gone)

    def close(self) -> None:
        self.closed = True


class _StubToolExecutor:
    """Scripted tool executor returning OpenAI tool schemas and executing tools with cancel support."""

    def __init__(self, exec_fn=None, *, max_concurrent: int = 4) -> None:
        self._exec_fn = exec_fn
        self.max_concurrent = max_concurrent
        self.calls: list[tuple[str, Any, str | None]] = []
        self._lock = threading.Lock()

    def describe(self) -> dict[str, Any]:
        return {
            "web_search_ready": True,
            "openai_tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "web_fetch",
                        "description": "Fetch a URL",
                        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                    },
                },
            ],
        }

    def execute(self, name: str, arguments: Any, *, call_id: str | None = None, cancel_event: threading.Event | None = None):
        with self._lock:
            self.calls.append((name, arguments, call_id))
        if self._exec_fn is not None:
            return self._exec_fn(name, arguments, call_id=call_id, cancel_event=cancel_event)
        return {
            "call_id": call_id,
            "name": name,
            "ok": True,
            "content": f"result:{name}:{arguments}",
            "error": None,
            "details": {"stub": True},
        }


def _start_server(
    tmp_path: Path,
    *,
    engine: Any,
    tool_executor: Any = None,
    connector_manager: Any = None,
    run_manager: RunManager | None = None,
    phase: str = "ready",
    ui: bool = False,
    api_key: str | None = None,
    loopback: bool = True,
    lifecycle: ModelLifecycleManager | None = None,
    state: ServerState | None = None,
) -> tuple[BoundedHTTPServer, ConversationStore, RunManager]:
    store = ConversationStore(tmp_path / "runs.sqlite3")
    mgr = run_manager or RunManager(poll_interval=0.02)
    t_exec = tool_executor or _StubToolExecutor()
    c_mgr = connector_manager or ConnectorManager(config_path=tmp_path / "integrations.json", env={})
    if state is None:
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
        lifecycle=lifecycle,
        conversation_store=store,
        tool_executor=t_exec,
        connector_manager=c_mgr,
        run_manager=mgr,
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, store, mgr


def test_disconnect_mid_stream_completes_multi_round_tools_and_persists(tmp_path: Path) -> None:
    """Disconnecting SSE mid-stream NEVER cancels the run; full tool loop completes & saves to SQLite."""
    round0_first_delta = threading.Event()
    round0_continue = threading.Event()
    tool_entered = threading.Event()
    tool_release = threading.Event()
    saw_gone_false = []

    def round_fn(job: dict[str, Any], emit, gone):
        call_num = job["round_call"]
        if call_num == 0:
            emit("reasoning", "Plan search. ")
            round0_first_delta.set()
            assert round0_continue.wait(5.0)
            saw_gone_false.append(not gone())
            emit("reasoning", "Call tools.")
            emit(
                "tool",
                {"id": "call_s1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"MLX"}'}},
            )
            emit(
                "tool",
                {"id": "call_f1", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.com"}'}},
            )
            return {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42, "prompt_tokens_details": {"cached_tokens": 10}}, "tool_calls"
        if call_num == 1:
            saw_gone_false.append(not gone())
            emit("reasoning", "Synthesizing tool results.")
            emit("content", "MLX ")
            emit("content", "is ready!")
            return {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95, "prompt_tokens_details": {"cached_tokens": 40}}, "stop"
        # Follow-up turn (call_num == 2) verifies completed history is sent back to model.
        emit("content", "Follow-up confirmed.")
        return {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}, "stop"

    def exec_tool(name: str, arguments: Any, *, call_id: str | None = None, cancel_event: threading.Event | None = None):
        tool_entered.set()
        assert tool_release.wait(5.0)
        assert cancel_event is not None and not cancel_event.is_set()
        return {
            "call_id": call_id,
            "name": name,
            "ok": True,
            "content": f"ok:{name}",
            "error": None,
            "details": {"source": name, "elapsed_ms": 5},
        }

    engine = _ScriptedEngine(round_fn)
    tools = _StubToolExecutor(exec_tool)
    srv, _store, _mgr = _start_server(tmp_path, engine=engine, tool_executor=tools)
    try:
        port = srv.server_port
        st, _, raw = _req(port, "POST", "/v1/conversations", body={"system_prompt": "Be concise."})
        assert st == 201
        cid = json.loads(raw)["id"]

        # Start background run -> 202 Accepted.
        st_r, _, raw_r = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "Check MLX"})
        assert st_r == 202, raw_r
        snap0 = json.loads(raw_r)
        run_id = snap0["run_id"]
        assert snap0["conversation_id"] == cid
        assert snap0["status"] == "running"
        assert snap0["seq"] == 1

        # Connect SSE, read until first delta, then forcibly drop the client TCP socket!
        assert round0_first_delta.wait(5.0)
        conn, resp = _open_sse(port, f"/v1/runs/{run_id}/events")
        assert resp.status == 200
        first_evs = _parse_sse_stream(resp, stop_after=1)
        assert len(first_evs) == 1
        # Hard-drop client socket mid-stream (simulating iPhone lock / app background).
        raw_sock = getattr(getattr(resp.fp, "raw", None), "_sock", None) or conn.sock
        if raw_sock is not None:
            try:
                raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
            except OSError:
                pass
        resp.close()
        conn.close()

        # Let round 0 finish and enter parallel tool execution.
        round0_continue.set()
        assert tool_entered.wait(5.0)

        # Wait briefly for semaphore release after round 0 ends.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            _, _, st_raw = _req(port, "GET", "/v1/status")
            if json.loads(st_raw)["active_requests"] == 0:
                break
            time.sleep(0.02)

        # During tool I/O: GPU semaphore is FREE (active_requests == 0), /v1/conversations stays responsive,
        # concurrent title rename works, while unload / cache-clear / second run / delete are rejected with 409!
        st_s, _, raw_s = _req(port, "GET", "/v1/status")
        assert st_s == 200 and json.loads(raw_s)["active_requests"] == 0

        st_l, _, raw_l = _req(port, "GET", "/v1/conversations")
        assert st_l == 200
        l_item = json.loads(raw_l)["data"][0]
        assert l_item["id"] == cid and l_item["has_active_run"] is True and l_item["active_run_id"] == run_id

        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "Renamed Mid-Run"})[0] == 200
        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"messages": []})[0] == 409
        assert _req(port, "DELETE", f"/v1/conversations/{cid}")[0] == 409
        assert _req(port, "POST", "/v1/model/unload")[0] == 409
        assert _req(port, "POST", "/v1/cache/clear")[0] == 409
        st_dup, _, raw_dup = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "second"})
        assert st_dup == 409 and json.loads(raw_dup)["error"]["type"] == "run_active"

        # Release tools -> round 1 finishes completely in the background with ZERO subscribers!
        tool_release.set()
        final_run = _wait_run_terminal(port, run_id)
        assert final_run["status"] == "completed"
        assert final_run["answer"] == "MLX is ready!"
        assert final_run["reasoning"] == "Plan search. Call tools.\n\nSynthesizing tool results."
        assert final_run["final_reasoning"] == "Synthesizing tool results."
        assert len(final_run["steps"]) == 1
        assert len(final_run["steps"][0]["results"]) == 2
        assert final_run["usage"]["prompt_tokens"] == 80
        assert final_run["usage"]["cached_tokens"] == 40
        assert saw_gone_false == [True, True]

        # Verify SQLite persisted full canonical message schema AND preserved concurrent title edit!
        st_c, _, raw_c = _req(port, "GET", f"/v1/conversations/{cid}")
        assert st_c == 200
        conv = json.loads(raw_c)
        assert conv["title"] == "Renamed Mid-Run"
        assert conv["active_run"] is None
        msgs = conv["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool", "assistant"]
        assert msgs[0]["content"] == "Check MLX"
        assert msgs[1]["reasoning"] == "Plan search. Call tools."
        assert len(msgs[1]["tool_calls"]) == 2
        assert {msgs[2]["name"], msgs[3]["name"]} == {"web_search", "web_fetch"}
        assert msgs[2]["details"]["ok"] is True
        assert msgs[4]["content"] == "MLX is ready!"
        assert msgs[4]["reasoning"] == "Synthesizing tool results."
        assert msgs[4]["state"] == "complete"
        assert msgs[4]["usage"]["completion_tokens"] == 15

        # Follow-up run includes full completed prior turn in model prompt history.
        st_r2, _, raw_r2 = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "And next?"})
        assert st_r2 == 202
        r2_id = json.loads(raw_r2)["run_id"]
        r2_done = _wait_run_terminal(port, r2_id)
        assert r2_done["status"] == "completed" and r2_done["answer"] == "Follow-up confirmed."
        r2_req_msgs = engine.prepared_reqs[2]["messages"]
        assert [m["role"] for m in r2_req_msgs] == ["system", "user", "assistant", "tool", "tool", "assistant", "user"]
        assert r2_req_msgs[0]["content"] == "Be concise."
        assert r2_req_msgs[-1]["content"] == "And next?"
    finally:
        srv.shutdown()
        srv.server_close()


def test_reconnect_after_seq_and_last_event_id_zero_loss_zero_dupes(tmp_path: Path) -> None:
    """Reconnecting with `?after=<seq>` and `Last-Event-ID` replays missed deltas with zero loss or duplicates."""
    gate1 = threading.Event()
    gate2 = threading.Event()
    emitted_part1 = threading.Event()
    emitted_part2 = threading.Event()

    def round_fn(_job, emit, _gone):
        emit("reasoning", "R1 ")
        emit("reasoning", "R2")
        emit("content", "A1 ")
        emitted_part1.set()
        assert gate1.wait(5.0)
        emit("content", "A2 ")
        emit("content", "A3 ")
        emitted_part2.set()
        assert gate2.wait(5.0)
        emit("content", "A4")
        return {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}, "stop"

    srv, _store, _mgr = _start_server(tmp_path, engine=_ScriptedEngine(round_fn))
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        snap0 = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "stream test", "tools_enabled": False})[2])
        run_id = snap0["run_id"]

        assert emitted_part1.wait(5.0)
        # Client 1 connects with after=1 (replays exact deltas emitted so far: seq 2, 3, 4), then disconnects.
        conn1, resp1 = _open_sse(port, f"/v1/runs/{run_id}/events?after=1")
        assert resp1.status == 200
        evs1 = _parse_sse_stream(resp1, stop_after=3)
        conn1.close()
        assert [e["id"] for e in evs1] == [2, 3, 4]
        last_seq = evs1[-1]["id"]

        # Emit part 2 while client is offline!
        gate1.set()
        assert emitted_part2.wait(5.0)

        # Client 2 reconnects via `Last-Event-ID` header mid-stream, reads missed part 2 (seq 5, 6), then disconnects.
        conn2, resp2 = _open_sse(port, f"/v1/runs/{run_id}/events", headers={"Last-Event-ID": str(last_seq)})
        assert resp2.status == 200
        evs2 = _parse_sse_stream(resp2, stop_after=2)
        conn2.close()
        assert [e["id"] for e in evs2] == [5, 6]

        # Client 3 reconnects via `?after=6`, releases gate2, and consumes remaining delta + usage + done!
        gate2.set()
        st3, _, evs3 = _read_all_sse(port, f"/v1/runs/{run_id}/events?after=6")
        assert st3 == 200
        assert evs3[-1]["event"] == "done"
        assert evs3[-1]["data"]["status"] == "completed"

        all_evs = evs1 + evs2 + evs3
        all_ids = [e["id"] for e in all_evs]
        assert all_ids == list(range(2, all_ids[-1] + 1))

        reasoning_text = "".join(e["data"]["text"] for e in all_evs if e["event"] == "delta" and e["data"]["channel"] == "reasoning")
        answer_text = "".join(e["data"]["text"] for e in all_evs if e["event"] == "delta" and e["data"]["channel"] == "content")
        assert reasoning_text == "R1 R2"
        assert answer_text == "A1 A2 A3 A4"
    finally:
        srv.shutdown()
        srv.server_close()


def test_reconnect_after_zero_mid_stream_and_ring_overflow_emits_snapshot(tmp_path: Path) -> None:
    """Attaching with `after=0` mid-stream OR falling behind bounded ring emits `snapshot` + remaining deltas."""
    mid_ready = threading.Event()
    release_tail = threading.Event()

    def round_fn(job, emit, _gone):
        if job["round_call"] == 0:
            emit("reasoning", "Step one thinking.")
            emit("tool", {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"q"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, "tool_calls"
        # Round 1: emit 25 deltas (exceeds small ring maxlen=12) then pause before emitting tail!
        for i in range(25):
            emit("content", f"t{i} ")
        mid_ready.set()
        assert release_tail.wait(5.0)
        emit("content", "TAIL-1 ")
        emit("content", "TAIL-2")
        return {"prompt_tokens": 25, "completion_tokens": 27, "total_tokens": 52}, "stop"

    mgr = RunManager(max_event_ring=12, keepalive_interval=0.06, poll_interval=0.02)
    srv, _store, _ = _start_server(tmp_path, engine=_ScriptedEngine(round_fn), run_manager=mgr)
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        snap0 = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "long gen"})[2])
        run_id = snap0["run_id"]
        assert mid_ready.wait(5.0)

        # Cross-device lookup via GET /v1/conversations/{id}/runs/active and GET /v1/conversations/{id}.
        st_act, _, raw_act = _req(port, "GET", f"/v1/conversations/{cid}/runs/active")
        assert st_act == 200
        active = json.loads(raw_act)["active_run"]
        assert active["run_id"] == run_id and active["status"] == "running"
        assert len(active["steps"]) == 1

        st_cg, _, raw_cg = _req(port, "GET", f"/v1/conversations/{cid}")
        assert st_cg == 200 and json.loads(raw_cg)["active_run"]["run_id"] == run_id

        # 1. Subscriber A attaches with `after=0` mid-stream -> receives `snapshot` + keepalive + remaining deltas + `done`.
        res_a: list[dict[str, Any]] = []
        res_b: list[dict[str, Any]] = []

        def _consume_a() -> None:
            st, _, evs = _read_all_sse(port, f"/v1/runs/{run_id}/events?after=0", include_comments=True)
            assert st == 200
            res_a.extend(evs)

        # 2. Subscriber B attaches with `after=2` (fallen behind maxlen=12 ring!) -> also gets `snapshot` + remaining deltas!
        def _consume_b() -> None:
            st, _, evs = _read_all_sse(port, f"/v1/runs/{run_id}/events?after=2")
            assert st == 200
            res_b.extend(evs)

        ta = threading.Thread(target=_consume_a)
        tb = threading.Thread(target=_consume_b)
        ta.start()
        tb.start()

        # Let keepalive fire at least once while paused, then release tail.
        time.sleep(0.15)
        release_tail.set()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)

        assert any(e["event"] == "comment" and e["data"] == "keepalive" for e in res_a)
        non_comment_a = [e for e in res_a if e["event"] != "comment"]
        assert non_comment_a[0]["event"] == "snapshot"
        assert res_b[0]["event"] == "snapshot"

        expected_answer = "".join(f"t{i} " for i in range(25)) + "TAIL-1 TAIL-2"
        for label, evs in (("after=0", non_comment_a), ("overflow after=2", res_b)):
            snap_ans = evs[0]["data"]["answer"]
            snap_steps = evs[0]["data"]["steps"]
            assert len(snap_steps) == 1, label
            tail_ans = "".join(e["data"]["text"] for e in evs[1:] if e["event"] == "delta" and e["data"]["channel"] == "content")
            assert snap_ans + tail_ans == expected_answer, label
            assert evs[-1]["event"] == "done"
    finally:
        srv.shutdown()
        srv.server_close()


def test_explicit_cancel_stops_prefill_decode_and_inflight_tools(tmp_path: Path) -> None:
    """POST /v1/runs/{id}/cancel stops inference AND in-flight tool execution cleanly and persists cancelled."""
    # Subtest A: Cancel during model inference (prefill/decode loop checking `gone()`).
    gen_entered = threading.Event()
    gen_saw_cancel = threading.Event()

    def round_cancel_gen(_job, emit, gone):
        emit("reasoning", "Thinking before cancel")
        gen_entered.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if gone():
                gen_saw_cancel.set()
                raise ClientGone()
            time.sleep(0.01)
        emit("content", "should not reach")
        return {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}, "stop"

    srv, _store, _mgr = _start_server(tmp_path / "a", engine=_ScriptedEngine(round_cancel_gen))
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "cancel gen"})[2])["run_id"]
        assert gen_entered.wait(5.0)

        sse_out: list[dict[str, Any]] = []
        sse_t = threading.Thread(target=lambda: sse_out.extend(_read_all_sse(port, f"/v1/runs/{run_id}/events")[2]))
        sse_t.start()
        time.sleep(0.03)

        st_c, _, raw_c = _req(port, "POST", f"/v1/runs/{run_id}/cancel")
        assert st_c == 200
        cancel_body = json.loads(raw_c)
        assert cancel_body["run_id"] == run_id and cancel_body["cancelled"] is True
        assert gen_saw_cancel.wait(2.0)

        sse_t.join(timeout=5.0)
        assert sse_out[-1]["event"] == "cancelled"
        assert sse_out[-1]["data"]["status"] == "cancelled"

        # Idempotent cancel after finish.
        st_c2, _, raw_c2 = _req(port, "POST", f"/v1/runs/{run_id}/cancel", body={})
        assert st_c2 == 200 and json.loads(raw_c2) == {"run_id": run_id, "status": "cancelled", "cancelled": True}

        # SQLite persisted `cancelled` state.
        conv = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv["active_run"] is None
        assert conv["messages"][-1]["role"] == "assistant"
        assert conv["messages"][-1]["state"] == "cancelled"
        assert conv["messages"][-1]["reasoning"] == "Thinking before cancel"
    finally:
        srv.shutdown()
        srv.server_close()

    # Subtest B: Cancel during in-flight tool execution (round 1 must NEVER start).
    tool_started = threading.Event()
    tool_saw_cancel = threading.Event()
    round1_called = threading.Event()

    def round_cancel_tool(job, emit, _gone):
        if job["round_call"] == 0:
            emit("tool", {"id": "call_t1", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.com"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        round1_called.set()
        emit("content", "should never run")
        return {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}, "stop"

    def slow_tool(name, arguments, *, call_id=None, cancel_event=None):
        tool_started.set()
        assert cancel_event is not None
        if cancel_event.wait(5.0):
            tool_saw_cancel.set()
            return {"call_id": call_id, "name": name, "ok": False, "content": f"{name} failed: aborted", "error": "aborted", "details": {"aborted": True}}
        return {"call_id": call_id, "name": name, "ok": True, "content": "late", "error": None, "details": {}}

    srv2, _store2, mgr2 = _start_server(tmp_path / "b", engine=_ScriptedEngine(round_cancel_tool), tool_executor=_StubToolExecutor(slow_tool))
    try:
        port = srv2.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "cancel tool"})[2])["run_id"]
        assert tool_started.wait(5.0)

        st_c, _, raw_c = _req(port, "POST", f"/v1/runs/{run_id}/cancel")
        assert st_c == 200 and json.loads(raw_c)["cancelled"] is True
        assert tool_saw_cancel.wait(2.0)

        done_snap = _wait_run_terminal(port, run_id)
        assert done_snap["status"] == "cancelled"
        assert not round1_called.is_set()
        assert not mgr2.has_active_run()

        conv = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv["messages"][-1]["state"] == "cancelled"
    finally:
        srv2.shutdown()
        srv2.server_close()


def _write_compact_tekken(path: Path) -> Tekken:
    """Write a compact byte-level Tekken v15 tokenizer JSON for real alternation validation."""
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
    num_special = 32
    specials = [{"rank": i, "token_str": name, "is_control": True} for i, name in enumerate(special_names)]
    for i in range(len(special_names), num_special):
        specials.append({"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True})
    vocab = [
        {
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode("ascii"),
            "token_str": chr(i) if 32 <= i < 127 else None,
        }
        for i in range(256)
    ]
    path.write_text(
        json.dumps({
            "config": {
                "pattern": r".|\n",
                "default_vocab_size": num_special + 256,
                "default_num_special_tokens": num_special,
            },
            "special_tokens": specials,
            "vocab": vocab,
        }),
        encoding="utf-8",
    )
    return Tekken(path)


class _SimplePieceTokenizer:
    """Minimal token-ID codec for driving real `Qwen4OutputParser` in unit tests."""

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = list(pieces)
        self._to_id = {p: i for i, p in enumerate(self._pieces)}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._to_id.get(token, -1)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._pieces[i] for i in ids)


def test_max_tool_rounds_preserves_tools_notice_and_blocks_stray_xml(tmp_path: Path) -> None:
    """Tools stay identical across all rounds (preserving KV cache), tool-limit notice is injected, and stray XML never leaks."""
    assert MAX_TOOL_ROUNDS == 8

    # Subtest A: Happy synthesis on Round M sees identical `tools` + tool-limit notice (not stored in SQLite).
    def round_happy(job, emit, _gone):
        if job["round_call"] < 2:
            emit("tool", {"id": f"c_{job['round_call']}", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"loop"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        emit("content", "Final synthesis.")
        return {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44}, "stop"

    eng = _ScriptedEngine(round_happy)
    tools = _StubToolExecutor()
    mgr = RunManager(max_tool_rounds=2, poll_interval=0.02)
    srv, _, _ = _start_server(tmp_path / "happy", engine=eng, tool_executor=tools, run_manager=mgr)
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "loop"})[2])["run_id"]
        done = _wait_run_terminal(port, run_id)
        assert done["status"] == "completed"
        assert done["answer"] == "Final synthesis."
        assert len(done["steps"]) == 2
        assert len(eng.prepared_reqs) == 3
        # `tools` MUST remain identical across every round so KV prefix cache never invalidates!
        assert eng.prepared_reqs[0]["tools"] == eng.prepared_reqs[1]["tools"] == eng.prepared_reqs[2]["tools"]
        assert eng.prepared_reqs[0]["tool_choice"] == eng.prepared_reqs[2]["tool_choice"] == "auto"
        # Round 1 tool result has NO limit notice; Round 2's last tool result DOES carry the limit notice.
        assert _TOOL_LIMIT_NOTICE not in eng.prepared_reqs[1]["messages"][-1]["content"]
        assert eng.prepared_reqs[2]["messages"][-1]["role"] == "tool"
        assert eng.prepared_reqs[2]["messages"][-1]["content"].endswith(_TOOL_LIMIT_NOTICE)
        # SQLite persisted tool output stays clean without synthetic model instructions.
        conv = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        stored_tool_msgs = [m for m in conv["messages"] if m["role"] == "tool"]
        assert len(stored_tool_msgs) == 2
        assert all(_TOOL_LIMIT_NOTICE not in m["content"] for m in stored_tool_msgs)
    finally:
        srv.shutdown()
        srv.server_close()

    # Subtest B: Real Qwen4OutputParser intercepts stray `<tool_call>` on Round M because `tools` stayed intact;
    # stray call is NOT executed, synthetic rejection triggers 1 recovery synthesis pass, and ZERO raw XML leaks!
    xml_pieces = [
        "<think>",
        "Need one more lookup.",
        "</think>",
        "<tool_call>",
        "\n<function=web_search>\n<parameter=query>extra</parameter>\n</function>\n",
        "</tool_call>",
        "<|im_end|>",
    ]
    piece_tok = _SimplePieceTokenizer(xml_pieces)

    def _run_qwen4_xml_through_parser(req: dict[str, Any], emit) -> str:
        _, tool_names = request_tools(req)
        parser = Qwen4OutputParser(piece_tok, {6}, tool_names, starts_in_think=False)
        for tid in range(len(xml_pieces)):
            for kind, payload in parser.feed(tid):
                emit(kind, payload)
        for kind, payload in parser.close():
            emit(kind, payload)
        return parser.finish

    def round_stray_recovered(job, emit, _gone):
        call_num = job["round_call"]
        if call_num < 2:
            emit("tool", {"id": f"c_{call_num}", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"step"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        if call_num == 2:
            # Emit real Qwen4 `<tool_call>` tokens on final synthesis round.
            finish = _run_qwen4_xml_through_parser(job["req"], emit)
            return {"prompt_tokens": 50, "completion_tokens": 6, "total_tokens": 56}, finish
        emit("content", "Recovered direct answer.")
        return {"prompt_tokens": 70, "completion_tokens": 4, "total_tokens": 74}, "stop"

    eng_b = _ScriptedEngine(round_stray_recovered)
    tools_b = _StubToolExecutor()
    mgr_b = RunManager(max_tool_rounds=2, poll_interval=0.02)
    srv_b, _, _ = _start_server(tmp_path / "recover", engine=eng_b, tool_executor=tools_b, run_manager=mgr_b)
    try:
        port = srv_b.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "search deep"})[2])["run_id"]
        done = _wait_run_terminal(port, run_id)
        assert done["status"] == "completed"
        assert done["answer"] == "Recovered direct answer."
        assert "<tool_call>" not in done["answer"]
        assert len(done["steps"]) == 2
        assert len(tools_b.calls) == 2  # Stray Round-2 tool call was NEVER executed!
        assert len(eng_b.prepared_reqs) == 4
        # `tools` stayed identical across ALL 4 rounds (including recovery pass).
        assert (
            eng_b.prepared_reqs[0]["tools"]
            == eng_b.prepared_reqs[1]["tools"]
            == eng_b.prepared_reqs[2]["tools"]
            == eng_b.prepared_reqs[3]["tools"]
        )
        # Round 3 received the synthetic rejection tool message.
        last_tool_msg = eng_b.prepared_reqs[3]["messages"][-1]
        assert last_tool_msg["role"] == "tool"
        assert last_tool_msg["content"] == _TOOL_LIMIT_REJECT_CONTENT
    finally:
        srv_b.shutdown()
        srv_b.server_close()

    # Subtest C: If model STILL emits stray `<tool_call>` (or empty text) on recovery pass, surface clean error & zero XML!
    def round_stray_exhausted(job, emit, _gone):
        call_num = job["round_call"]
        if call_num < 2:
            emit("tool", {"id": f"c_{call_num}", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"step"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        finish = _run_qwen4_xml_through_parser(job["req"], emit)
        return {"prompt_tokens": 60, "completion_tokens": 6, "total_tokens": 66}, finish

    eng_c = _ScriptedEngine(round_stray_exhausted)
    tools_c = _StubToolExecutor()
    mgr_c = RunManager(max_tool_rounds=2, poll_interval=0.02)
    srv_c, _, _ = _start_server(tmp_path / "exhausted", engine=eng_c, tool_executor=tools_c, run_manager=mgr_c)
    try:
        port = srv_c.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "infinite tool loop"})[2])["run_id"]
        done = _wait_run_terminal(port, run_id)
        assert done["status"] == "error"
        assert "Tool limit reached" in (done["error"] or "")
        assert done["answer"] == ""
        assert "<tool_call>" not in done["answer"]
        assert len(tools_c.calls) == 2
        conv_c = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_c["messages"][-1]["state"] == "error"
        assert "<tool_call>" not in (conv_c["messages"][-1]["content"] or "")
    finally:
        srv_c.shutdown()
        srv_c.server_close()


def test_lifecycle_guards_errors_validation_and_chat_completions_untouched(tmp_path: Path) -> None:
    """Verify 409 lifecycle guards, 503 unloaded, 404/400 validation, and untouched `/v1/chat/completions`."""
    # Create a real local dummy checkpoint for ModelLifecycleManager preflight.
    model_dir = tmp_path / "model-a"
    model_dir.mkdir()
    (model_dir / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}), encoding="utf-8")

    tool_entered = threading.Event()
    tool_release = threading.Event()

    def round_fn(job, emit, _gone):
        req_text = job["req"]["messages"][-1]["content"]
        if req_text == "tool-hold" and job["round_call"] == 0:
            emit("tool", {"id": "c_hold", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"hold"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        emit("content", f"echo:{req_text}")
        return {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}, "stop"

    def prepare_fn(idx, req):
        if req["messages"][-1]["content"] == "too-long":
            raise RequestError(400, "prompt 9000 tokens, context 8192", "exceed_context_size_error")
        return {"round_call": idx, "req": req}

    def hold_tool(name, arguments, *, call_id=None, cancel_event=None):
        tool_entered.set()
        tool_release.wait(5.0)
        return {"call_id": call_id, "name": name, "ok": True, "content": "held", "error": None, "details": {}}

    p = argparse.ArgumentParser()
    add_serve_args(p)
    base_args = p.parse_args([str(model_dir), "--no-warmup"])
    eng = _ScriptedEngine(round_fn, prepare_fn=prepare_fn)
    state = ServerState(
        model=str(model_dir),
        model_id="qwen4-test",
        host="127.0.0.1",
        phase="ready",
        engine=eng,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
    )
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=lambda _a: _ScriptedEngine(round_fn),
    )
    srv, _, _ = _start_server(
        tmp_path,
        engine=eng,
        tool_executor=_StubToolExecutor(hold_tool),
        lifecycle=lifecycle,
        state=state,
        ui=True,
    )
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]

        # Standard OpenAI `/v1/chat/completions` stays 100% untouched.
        st_oai, _, raw_oai = _req(
            port,
            "POST",
            "/v1/chat/completions",
            body={"messages": [{"role": "user", "content": "direct"}]},
        )
        assert st_oai == 200
        assert json.loads(raw_oai)["choices"][0]["message"]["content"] == "echo:direct"

        # Validation errors: 404 missing conversation, 404 unknown run, 400 bad prompt/unknown keys/bad after, 400 context limit.
        assert _req(port, "POST", "/v1/conversations/no_such_conv/runs", body={"prompt": "hi"})[0] == 404
        assert _req(port, "GET", "/v1/conversations/no_such_conv/runs/active")[0] == 404
        assert _req(port, "GET", "/v1/runs/run_missing")[0] == 404
        assert _req(port, "GET", "/v1/runs/run_missing/events")[0] == 404
        assert _req(port, "POST", "/v1/runs/run_missing/cancel")[0] == 404
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "   "})[0] == 400
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "bogus": 1})[0] == 400
        assert _req(port, "GET", "/v1/runs/run_missing/events?after=-5")[0] == 400

        # Origin header + mismatched model -> 409 model_changed.
        same_origin = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
        st_mc, _, raw_mc = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "hi", "model": "OldModel"},
            headers=same_origin,
        )
        assert st_mc == 409 and json.loads(raw_mc)["error"]["type"] == "model_changed"

        # Round-0 context overflow fails cleanly with 400 and persists ZERO messages!
        st_ctx, _, raw_ctx = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "too-long"})
        assert st_ctx == 400 and json.loads(raw_ctx)["error"]["type"] == "exceed_context_size_error"
        assert json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])["messages"] == []

        # Start tool-holding run; while inside tool execution (sem free!), model unload & load MUST return 409!
        eng._call_idx = 0
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "tool-hold"})[2])["run_id"]
        assert tool_entered.wait(5.0)

        st_un, _, raw_un = _req(port, "POST", "/v1/model/unload")
        assert st_un == 409 and json.loads(raw_un)["error"]["type"] == "run_active"
        st_ld, _, raw_ld = _req(port, "POST", "/v1/model/load", body={"model": str(model_dir)})
        assert st_ld == 409 and json.loads(raw_ld)["error"]["type"] == "run_active"

        tool_release.set()
        _wait_run_terminal(port, run_id)

        # After run finishes, unload succeeds and subsequent run returns 503 model_unloaded.
        assert _req(port, "POST", "/v1/model/unload")[0] == 200
        st_ul, _, raw_ul = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "after unload"})
        assert st_ul == 503 and json.loads(raw_ul)["error"]["type"] == "model_unloaded"
    finally:
        lifecycle.close_all()
        srv.shutdown()
        srv.server_close()


def test_direct_chat_busy_rejection_length_and_error_states(tmp_path: Path) -> None:
    """Verify 409 while direct chat holds GPU, `length` -> `limit` persistence, and clean recovery after errors."""
    direct_entered = threading.Event()
    direct_release = threading.Event()

    def round_fn(job, emit, _gone):
        prompt = job["req"]["messages"][-1]["content"]
        if prompt == "hold-direct":
            direct_entered.set()
            assert direct_release.wait(5.0)
            emit("content", "direct-ok")
            return {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}, "stop"
        if prompt == "hit-length":
            emit("content", "partial reply")
            return {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}, "length"
        if prompt == "boom":
            raise RuntimeError("synthetic decode fault")
        emit("content", "recovered")
        return {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}, "stop"

    srv, _, mgr = _start_server(tmp_path, engine=_ScriptedEngine(round_fn))
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]

        # 1. Direct `/v1/chat/completions` holding semaphore rejects new run with 409 server_overloaded.
        holder = threading.Thread(
            target=lambda: _req(port, "POST", "/v1/chat/completions", body={"messages": [{"role": "user", "content": "hold-direct"}]})
        )
        holder.start()
        assert direct_entered.wait(5.0)
        st_busy, _, raw_busy = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "blocked", "tools_enabled": False})
        assert st_busy == 409 and json.loads(raw_busy)["error"]["type"] == "server_overloaded"
        direct_release.set()
        holder.join(timeout=5.0)

        # 2. `finish_reason == "length"` -> status `"length"`, SSE `done`, SQLite `state == "limit"`.
        rid_len = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hit-length", "tools_enabled": False})[2])["run_id"]
        st_ev, _, evs_len = _read_all_sse(port, f"/v1/runs/{rid_len}/events")
        assert st_ev == 200
        assert evs_len[-1]["event"] == "done"
        assert evs_len[-1]["data"]["status"] == "length"
        assert evs_len[-1]["data"]["finish_reason"] == "length"
        conv_len = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_len["messages"][-1]["state"] == "limit"

        # 3. Inference error -> status `"error"`, SSE `error`, SQLite `state == "error"`, and clean recovery!
        rid_err = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "boom", "tools_enabled": False})[2])["run_id"]
        st_err, _, evs_err = _read_all_sse(port, f"/v1/runs/{rid_err}/events")
        assert st_err == 200
        assert evs_err[-1]["event"] == "error"
        assert evs_err[-1]["data"]["status"] == "error"
        assert "synthetic decode fault" in (evs_err[-1]["data"]["error"] or "")
        assert not mgr.has_active_run()
        conv_err = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_err["messages"][-1]["state"] == "error"

        # Next run succeeds cleanly after error (zero semaphore leak).
        rid_ok = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "after-error", "tools_enabled": False})[2])["run_id"]
        done_ok = _wait_run_terminal(port, rid_ok)
        assert done_ok["status"] == "completed" and done_ok["answer"] == "recovered"
    finally:
        srv.shutdown()
        srv.server_close()


def test_runs_security_tailscale_origin_and_api_key(tmp_path: Path) -> None:
    """All run routes enforce Tailscale/Origin/Sec-Fetch-Site and LAMQ_API_KEY authorization."""
    def simple_round(_job, emit, _gone):
        emit("content", "secure ok")
        return {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}, "stop"

    # 1. Loopback + UI: Tailscale Serve same-origin & Safari null same-origin allowed; cross-site/spoofed blocked 403.
    srv, _, _ = _start_server(tmp_path / "ts", engine=_ScriptedEngine(simple_round), ui=True, loopback=True)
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

        cid = json.loads(_req(port, "POST", "/v1/conversations", body={}, headers=ts_same)[2])["id"]
        st_start, _, raw_start = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi"}, headers=safari_same)
        assert st_start == 202
        run_id = json.loads(raw_start)["run_id"]
        _wait_run_terminal(port, run_id)

        assert _req(port, "GET", f"/v1/conversations/{cid}/runs/active", headers=ts_same)[0] == 200
        assert _req(port, "GET", f"/v1/runs/{run_id}", headers=ts_same)[0] == 200
        st_ev, _, _ = _read_all_sse(port, f"/v1/runs/{run_id}/events", headers=ts_same)
        assert st_ev == 200
        assert _req(port, "POST", f"/v1/runs/{run_id}/cancel", headers=safari_same)[0] == 200

        for bad in (evil_origin, evil_site, spoofed_ts):
            assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "x"}, headers=bad)[0] == 403
            assert _req(port, "GET", f"/v1/conversations/{cid}/runs/active", headers=bad)[0] == 403
            assert _req(port, "GET", f"/v1/runs/{run_id}", headers=bad)[0] == 403
            assert _req(port, "GET", f"/v1/runs/{run_id}/events", headers=bad)[0] == 403
            assert _req(port, "POST", f"/v1/runs/{run_id}/cancel", headers=bad)[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Off-loopback enforces LAMQ_API_KEY (`Bearer` / `x-api-key`) on every run route.
    srv_net, _, _ = _start_server(
        tmp_path / "net",
        engine=_ScriptedEngine(simple_round),
        ui=True,
        loopback=False,
        api_key="run-secret",
    )
    try:
        port = srv_net.server_port
        auth = {"Authorization": "Bearer run-secret"}
        xkey = {"x-api-key": "run-secret"}

        cid = json.loads(_req(port, "POST", "/v1/conversations", body={}, headers=auth)[2])["id"]
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi"})[0] == 401
        assert _req(port, "GET", f"/v1/conversations/{cid}/runs/active")[0] == 401

        st_start, _, raw_start = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi"}, headers=auth)
        assert st_start == 202
        run_id = json.loads(raw_start)["run_id"]
        _wait_run_terminal(port, run_id, headers=auth)

        assert _req(port, "GET", f"/v1/runs/{run_id}")[0] == 401
        assert _req(port, "GET", f"/v1/runs/{run_id}/events")[0] == 401
        assert _req(port, "POST", f"/v1/runs/{run_id}/cancel")[0] == 401

        assert _req(port, "GET", f"/v1/runs/{run_id}", headers=xkey)[0] == 200
        assert _read_all_sse(port, f"/v1/runs/{run_id}/events", headers=auth)[0] == 200
        assert _req(port, "POST", f"/v1/runs/{run_id}/cancel", headers=xkey)[0] == 200
    finally:
        srv_net.shutdown()
        srv_net.server_close()


def test_eviction_delta_compaction_shutdown_and_zero_thread_fd_leak(tmp_path: Path) -> None:
    """Stress-test eviction (<=8 finished), raw delta buffer compaction, shutdown cleanup, and zero FD/thread leaks."""
    def burst_round(_job, emit, _gone):
        for i in range(40):
            emit("content", f"tok{i} ")
        return {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52}, "stop"

    mgr = RunManager(max_finished_runs=8, poll_interval=0.02)
    srv, _, _ = _start_server(tmp_path, engine=_ScriptedEngine(burst_round), run_manager=mgr)
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]

        # Warm up 1 run before baseline counts.
        warm_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "warm", "tools_enabled": False})[2])["run_id"]
        _wait_run_terminal(port, warm_id)

        fd_before = _open_fd_count()
        threads_before = threading.active_count()

        run_ids: list[str] = []
        for idx in range(14):
            st, _, raw = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": f"run {idx}", "tools_enabled": False})
            assert st == 202
            rid = json.loads(raw)["run_id"]
            run_ids.append(rid)
            # Half the runs attach + consume full SSE; half run detached.
            if idx % 2 == 0:
                st_s, _, evs = _read_all_sse(port, f"/v1/runs/{rid}/events")
                assert st_s == 200 and evs[-1]["event"] == "done"
            else:
                _wait_run_terminal(port, rid)

        # At most 8 finished runs retained; oldest runs evicted cleanly (404).
        assert len(mgr._runs) <= 8
        assert _req(port, "GET", f"/v1/runs/{run_ids[0]}")[0] == 404
        assert _req(port, "GET", f"/v1/runs/{run_ids[-1]}")[0] == 200

        # Every retained finished run dropped its raw token-delta buffer (`event_buffer_len == 0`).
        for retained in list(mgr._runs.values()):
            assert retained.event_buffer_len == 0

        # Reconnecting to a compacted finished run with `after=0` or `after=5` still yields `snapshot` + `done`!
        st_comp, _, evs_comp = _read_all_sse(port, f"/v1/runs/{run_ids[-1]}/events?after=5")
        assert st_comp == 200
        assert [e["event"] for e in evs_comp] == ["snapshot", "done"]
        assert evs_comp[0]["data"]["answer"] == "".join(f"tok{i} " for i in range(40))

        # Reconnecting with `after == final_seq` closes immediately with 0 events.
        final_seq = evs_comp[-1]["id"]
        st_caught, _, evs_caught = _read_all_sse(port, f"/v1/runs/{run_ids[-1]}/events?after={final_seq}")
        assert st_caught == 200 and evs_caught == []

        deadline = time.monotonic() + 2.0
        while threading.active_count() > threads_before + 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert threading.active_count() <= threads_before + 1
        fd_after = _open_fd_count()
        if fd_before > 0:
            assert fd_after <= fd_before + 2, f"FD leak: before={fd_before}, after={fd_after}"
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify RunManager.close() cancels an active run and joins its worker thread cleanly on shutdown!
    entered = threading.Event()
    cancelled = threading.Event()

    def hanging_round(_job, _emit, gone):
        entered.set()
        while not gone():
            time.sleep(0.01)
        cancelled.set()
        raise ClientGone()

    srv_close, _, mgr_close = _start_server(tmp_path / "close", engine=_ScriptedEngine(hanging_round))
    try:
        port = srv_close.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st, _, _ = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hang", "tools_enabled": False})
        assert st == 202
        assert entered.wait(5.0)
    finally:
        srv_close.shutdown()
        srv_close.server_close()
    assert cancelled.is_set()
    assert not mgr_close.has_active_run()


def test_interrupted_multi_tool_turn_retained_and_tekken_safe(tmp_path: Path) -> None:
    """Interrupted/stopped/cancelled/error/limit/reloaded turns stay in history with valid Tekken/Qwen4 alternation."""
    tekken = _write_compact_tekken(tmp_path / "tekken.json")
    stub_tools = _StubToolExecutor().describe()["openai_tools"]

    def simple_round(_job, emit, _gone):
        emit("content", "Retried with full context.")
        return {"prompt_tokens": 90, "completion_tokens": 5, "total_tokens": 95}, "stop"

    eng = _ScriptedEngine(simple_round)
    srv, _, _ = _start_server(tmp_path / "srv", engine=eng)
    try:
        port = srv.server_port

        # Production regression: Turn 0 completed 4 web tool calls (2 rounds of 2) then was interrupted with empty content.
        interrupted_turn0 = [
            {"role": "user", "content": "Find latest MLX release and benchmark numbers"},
            {
                "role": "assistant",
                "content": None,
                "reasoning": "Search MLX releases first.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"mlx release"}'}},
                    {"id": "call_2", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"mlx benchmark"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "web_search", "content": "MLX v0.25 release notes", "details": {"ok": True}},
            {"role": "tool", "tool_call_id": "call_2", "name": "web_search", "content": "M4 Max 546 GB/s", "details": {"ok": True}},
            {
                "role": "assistant",
                "content": None,
                "reasoning": "Fetch both pages.",
                "tool_calls": [
                    {"id": "call_3", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.com/1"}'}},
                    {"id": "call_4", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.com/2"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_3", "name": "web_fetch", "content": "Release page details", "details": {"ok": True}},
            {"role": "tool", "tool_call_id": "call_4", "name": "web_fetch", "content": "Benchmark page details", "details": {"ok": True}},
            {"role": "assistant", "content": "", "state": "interrupted"},
        ]
        st_c, _, raw_c = _req(port, "POST", "/v1/conversations", body={"messages": interrupted_turn0})
        assert st_c == 201
        cid = json.loads(raw_c)["id"]

        # Follow-up "try again" MUST receive full Turn 0 prompt, all 4 tool pairs, factual placeholder, and "try again"!
        st_r, _, raw_r = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "try again"})
        assert st_r == 202
        done = _wait_run_terminal(port, json.loads(raw_r)["run_id"])
        assert done["status"] == "completed"

        sent_msgs = eng.prepared_reqs[0]["messages"]
        assert [m["role"] for m in sent_msgs] == [
            "user",
            "assistant",
            "tool",
            "tool",
            "assistant",
            "tool",
            "tool",
            "assistant",
            "user",
        ]
        assert sent_msgs[0]["content"] == "Find latest MLX release and benchmark numbers"
        assert [tc["id"] for tc in sent_msgs[1]["tool_calls"]] == ["call_1", "call_2"]
        assert [tc["id"] for tc in sent_msgs[4]["tool_calls"]] == ["call_3", "call_4"]
        assert sent_msgs[7]["content"] == "[Response interrupted before completion.]"
        assert sent_msgs[8]["content"] == "try again"

        # Verify Mistral 5 Nano `Tekken.chat` and OpenAI `normalize_messages` accept the exact history without error.
        norm_msgs = normalize_messages(sent_msgs)
        token_ids = tekken.chat(norm_msgs, effort="high", tools=stub_tools)
        rendered = tekken.render(token_ids)
        assert "[Response interrupted before completion.]</s>[INST]try again[/INST]" in rendered
        assert rendered.count("[TOOL_CALLS]") == 4
        assert rendered.count("[TOOL_RESULTS]") == 4
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify placeholders, partial content retention, missing final assistant, active waiting skip, and empty prompt skip.
    stored_mixed = [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "orphan broken turn", "state": "complete"},
        {"role": "user", "content": "q-reloaded"},
        {"role": "assistant", "content": "", "state": "reloaded"},
        {"role": "user", "content": "q-stopped-empty"},
        {"role": "assistant", "content": "", "state": "stopped"},
        {"role": "user", "content": "q-cancelled-partial"},
        {"role": "assistant", "content": "Partial answer before cancel.", "state": "cancelled"},
        {"role": "user", "content": "q-error"},
        {"role": "assistant", "content": "", "state": "error", "error": "boom"},
        {"role": "user", "content": "q-limit-empty"},
        {"role": "assistant", "content": "", "state": "limit"},
        {"role": "user", "content": "q-limit-partial"},
        {"role": "assistant", "content": "Partial reply at limit.", "state": "limit"},
        {"role": "user", "content": "q-no-final-asst"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c_ok", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"x"}'}}],
        },
        {"role": "tool", "tool_call_id": "c_ok", "name": "web_search", "content": "ok"},
        {"role": "user", "content": "q-active-waiting"},
        {"role": "assistant", "content": "", "state": "waiting"},
    ]
    hist = _build_history_messages(stored_mixed, None)
    assert [m["role"] for m in hist] == [
        "system",
        "user", "assistant",  # reloaded
        "user", "assistant",  # stopped empty
        "user", "assistant",  # cancelled partial
        "user", "assistant",  # error
        "user", "assistant",  # limit empty
        "user", "assistant",  # limit partial
        "user", "assistant", "tool", "assistant",  # missing final assistant -> placeholder
    ]
    assert hist[2]["content"] == "[Response interrupted before completion.]"
    assert hist[4]["content"] == "[Response stopped by user.]"
    assert hist[6]["content"] == "Partial answer before cancel."
    assert hist[8]["content"] == "[Response ended with an error.]"
    assert hist[10]["content"] == "[Response reached length limit.]"
    assert hist[12]["content"] == "Partial reply at limit."
    assert hist[16]["content"] == "[Response interrupted before completion.]"
    assert all(m.get("content") != "q-active-waiting" for m in hist)

    # Confirm Mistral 5 Nano `Tekken.chat` encodes the whole mixed history cleanly before a new user turn.
    full_for_model = [*hist, {"role": "user", "content": "continue"}]
    ids = tekken.chat(normalize_messages(full_for_model), effort="high", tools=stub_tools)
    assert len(ids) > 10


def test_dangling_and_running_tool_calls_stripped_in_history(tmp_path: Path) -> None:
    """Unmatched, running, or orphaned tool calls are stripped so Tekken and Qwen4 never see dangling calls."""
    tekken = _write_compact_tekken(tmp_path / "tekken.json")
    stub_tools = _StubToolExecutor().describe()["openai_tools"]

    stored = [
        {"role": "user", "content": "Research topic"},
        # Step 1: call_1 completed, call_2 missing (dangling), plus an extra orphan tool message.
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"a"}'}},
                {"id": "call_2", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://a.example"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "web_search", "content": "found A", "details": {"ok": True}},
        {"role": "tool", "tool_call_id": "call_orphan", "name": "web_search", "content": "stray"},
        # Step 2: call_3 completed, call_4 still marked running -> only call_3 kept!
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_3", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"b"}'}},
                {"id": "call_4", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://b.example"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_3", "name": "web_search", "content": "found B", "details": {"ok": True}},
        {"role": "tool", "tool_call_id": "call_4", "name": "web_fetch", "content": "", "details": {"status": "running"}},
        # Step 3: call_5 has ZERO matching tool results -> entire assistant(tool_calls) step dropped!
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_5", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"c"}'}},
            ],
        },
        {"role": "assistant", "content": "", "state": "interrupted"},
    ]

    hist = _build_history_messages(stored, None)
    assert [m["role"] for m in hist] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [tc["id"] for tc in hist[1]["tool_calls"]] == ["call_1"]
    assert hist[2]["tool_call_id"] == "call_1"
    assert [tc["id"] for tc in hist[3]["tool_calls"]] == ["call_3"]
    assert hist[4]["tool_call_id"] == "call_3"
    assert hist[5]["content"] == "[Response interrupted before completion.]"

    # Verify Tekken encodes cleanly with exact 1-to-1 tool call / result counts.
    full_msgs = [*hist, {"role": "user", "content": "try again"}]
    rendered = tekken.render(tekken.chat(normalize_messages(full_msgs), effort="high", tools=stub_tools))
    assert rendered.count("[TOOL_CALLS]") == 2
    assert rendered.count("[TOOL_RESULTS]") == 2


def test_rewind_to_turn_atomic_truncation_validation_and_auto_title(tmp_path: Path) -> None:
    """Verify `rewind_to_turn=0`, `rewind_to_turn=k`, validation 400s, preflight atomicity, and auto-title refresh."""
    def round_fn(job, emit, _gone):
        prompt = job["req"]["messages"][-1]["content"]
        emit("content", f"reply:{prompt}")
        return {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}, "stop"

    def prepare_fn(idx, req):
        if req["messages"][-1]["content"] == "preflight-overflow":
            raise RequestError(400, "prompt exceeds context", "exceed_context_size_error")
        return {"round_call": idx, "req": req}

    eng = _ScriptedEngine(round_fn, prepare_fn=prepare_fn)
    srv, _, _ = _start_server(tmp_path, engine=eng)
    try:
        port = srv.server_port

        # Seed untitled conversation with leading system message + 3 turns (Turn 1 includes a tool step).
        seed_msgs = [
            {"role": "system", "content": "Inline system rule"},
            {"role": "user", "content": "Original Turn Zero Prompt"},
            {"role": "assistant", "content": "Answer zero", "state": "complete"},
            {"role": "user", "content": "Original Turn One Prompt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"q"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "res1", "details": {"ok": True}},
            {"role": "assistant", "content": "Answer one", "state": "complete"},
            {"role": "user", "content": "Original Turn Two Prompt"},
            {"role": "assistant", "content": "Answer two", "state": "complete"},
        ]
        st_c, _, raw_c = _req(port, "POST", "/v1/conversations", body={"messages": seed_msgs})
        assert st_c == 201
        created = json.loads(raw_c)
        cid = created["id"]
        assert created["title"] == "Original Turn Zero Prompt"
        assert created["title_locked"] is False

        # Invalid `rewind_to_turn` values return 400 and leave stored messages untouched.
        for bad_val in (-1, 4, "0", True, 1.5):
            st_bad, _, _ = _req(
                port,
                "POST",
                f"/v1/conversations/{cid}/runs",
                body={"prompt": "nope", "rewind_to_turn": bad_val, "tools_enabled": False},
            )
            assert st_bad == 400, f"expected 400 for rewind_to_turn={bad_val!r}"
        assert len(json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])["messages"]) == len(seed_msgs)

        # `rewind_to_turn == len(existing_turns)` (3) is valid and appends Turn 3 without dropping prior turns.
        st_r3, _, raw_r3 = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Turn Three Prompt", "rewind_to_turn": 3, "tools_enabled": False},
        )
        assert st_r3 == 202
        _wait_run_terminal(port, json.loads(raw_r3)["run_id"])
        conv_after_3 = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert [m["content"] for m in conv_after_3["messages"] if m["role"] == "user"] == [
            "Original Turn Zero Prompt",
            "Original Turn One Prompt",
            "Original Turn Two Prompt",
            "Turn Three Prompt",
        ]

        # `rewind_to_turn=1` keeps leading system + Turn 0 and atomically replaces Turns 1..3!
        st_r1, _, raw_r1 = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Edited Turn One", "rewind_to_turn": 1, "tools_enabled": False},
        )
        assert st_r1 == 202
        _wait_run_terminal(port, json.loads(raw_r1)["run_id"])
        req_r1_msgs = eng.prepared_reqs[-1]["messages"]
        assert req_r1_msgs == [
            {"role": "system", "content": "Inline system rule"},
            {"role": "user", "content": "Original Turn Zero Prompt"},
            {"role": "assistant", "content": "Answer zero"},
            {"role": "user", "content": "Edited Turn One"},
        ]
        conv_r1 = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_r1["title"] == "Original Turn Zero Prompt"
        assert conv_r1["title_locked"] is False
        assert [(m["role"], m["content"]) for m in conv_r1["messages"]] == [
            ("system", "Inline system rule"),
            ("user", "Original Turn Zero Prompt"),
            ("assistant", "Answer zero"),
            ("user", "Edited Turn One"),
            ("assistant", "reply:Edited Turn One"),
        ]

        # Preflight failure on `rewind_to_turn=0` MUST leave SQLite messages completely untouched (atomicity)!
        st_ovf, _, _ = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "preflight-overflow", "rewind_to_turn": 0, "tools_enabled": False},
        )
        assert st_ovf == 400
        assert json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])["messages"] == conv_r1["messages"]

        # `rewind_to_turn=0` truncates ALL prior turns, preserves leading `system`, and refreshes unlocked auto-title!
        st_r0, _, raw_r0 = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Fresh Turn Zero Prompt", "rewind_to_turn": 0, "tools_enabled": False},
        )
        assert st_r0 == 202
        _wait_run_terminal(port, json.loads(raw_r0)["run_id"])
        req_r0_msgs = eng.prepared_reqs[-1]["messages"]
        assert req_r0_msgs == [
            {"role": "system", "content": "Inline system rule"},
            {"role": "user", "content": "Fresh Turn Zero Prompt"},
        ]
        conv_r0 = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_r0["title"] == "Fresh Turn Zero Prompt"
        assert conv_r0["title_locked"] is False
        assert [(m["role"], m["content"]) for m in conv_r0["messages"]] == [
            ("system", "Inline system rule"),
            ("user", "Fresh Turn Zero Prompt"),
            ("assistant", "reply:Fresh Turn Zero Prompt"),
        ]

        # When `title_locked` is True, `rewind_to_turn=0` MUST preserve the user's locked title!
        assert _req(port, "PATCH", f"/v1/conversations/{cid}", body={"title": "Pinned Title"})[0] == 200
        st_r0_locked, _, raw_r0_locked = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Another Turn Zero", "rewind_to_turn": 0, "tools_enabled": False},
        )
        assert st_r0_locked == 202
        _wait_run_terminal(port, json.loads(raw_r0_locked)["run_id"])
        conv_locked = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv_locked["title"] == "Pinned Title"
        assert conv_locked["title_locked"] is True
        assert [m["content"] for m in conv_locked["messages"] if m["role"] == "user"] == ["Another Turn Zero"]

        # Empty conversation with leading `developer` message: `rewind_to_turn=0` succeeds, `rewind_to_turn=1` returns 400.
        cid_dev = json.loads(
            _req(port, "POST", "/v1/conversations", body={"messages": [{"role": "developer", "content": "Dev policy"}]})[2]
        )["id"]
        assert _req(port, "POST", f"/v1/conversations/{cid_dev}/runs", body={"prompt": "hi", "rewind_to_turn": 1})[0] == 400
        st_dev, _, raw_dev = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_dev}/runs",
            body={"prompt": "First prompt", "rewind_to_turn": 0, "tools_enabled": False},
        )
        assert st_dev == 202
        _wait_run_terminal(port, json.loads(raw_dev)["run_id"])
        conv_dev = json.loads(_req(port, "GET", f"/v1/conversations/{cid_dev}")[2])
        assert conv_dev["messages"][0] == {"role": "developer", "content": "Dev policy"}
        assert conv_dev["title"] == "First prompt"
    finally:
        srv.shutdown()
        srv.server_close()


def test_chronological_step_reasoning_and_timestamps(tmp_path: Path) -> None:
    """Verify exact per-round reasoning attribution, chronological SSE events, and step/run timestamps."""
    def round_fn(job, emit, _gone):
        idx = job["round_call"]
        if idx == 0:
            emit("reasoning", "R0-think-a ")
            emit("reasoning", "R0-think-b")
            emit("tool", {"id": "c0", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"q0"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, "tool_calls"
        if idx == 1:
            emit("reasoning", "R1-think")
            emit("tool", {"id": "c1", "type": "function", "function": {"name": "web_fetch", "arguments": '{"url":"https://example.com"}'}})
            return {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}, "tool_calls"
        emit("reasoning", "R2-final-think")
        emit("content", "Chronological answer.")
        return {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36}, "stop"

    srv, _, _ = _start_server(tmp_path, engine=_ScriptedEngine(round_fn))
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st_r, _, raw_r = _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "timeline check"})
        assert st_r == 202
        snap0 = json.loads(raw_r)
        run_id = snap0["run_id"]
        assert isinstance(snap0["started_at"], float)
        assert isinstance(snap0["elapsed_ms"], int) and snap0["elapsed_ms"] >= 0

        st_ev, _, evs = _read_all_sse(port, f"/v1/runs/{run_id}/events")
        assert st_ev == 200
        # Verify chronological event sequence (snapshot or run_started + ordered round deltas/tools + done).
        if evs[0]["event"] == "run_started":
            assert isinstance(evs[0]["data"]["started_at"], float)
            timeline = [
                (e["event"], e["data"].get("round"), e["data"].get("channel"))
                for e in evs
                if e["event"] in ("delta", "tool_start", "tool_result")
            ]
            assert timeline == [
                ("delta", 0, "reasoning"),
                ("delta", 0, "reasoning"),
                ("tool_start", 0, None),
                ("tool_result", 0, None),
                ("delta", 1, "reasoning"),
                ("tool_start", 1, None),
                ("tool_result", 1, None),
                ("delta", 2, "reasoning"),
                ("delta", 2, "content"),
            ]

        final_snap = _wait_run_terminal(port, run_id)
        assert final_snap["status"] == "completed"
        assert isinstance(final_snap["finished_at"], float)
        assert isinstance(final_snap["elapsed_ms"], int) and final_snap["elapsed_ms"] >= 0
        assert len(final_snap["steps"]) == 2
        assert final_snap["steps"][0]["reasoning"] == "R0-think-a R0-think-b"
        assert final_snap["steps"][1]["reasoning"] == "R1-think"
        assert final_snap["final_reasoning"] == "R2-final-think"
        assert final_snap["reasoning"] == "R0-think-a R0-think-b\n\nR1-think\n\nR2-final-think"
        for step in final_snap["steps"]:
            assert isinstance(step["started_at"], float)
            assert isinstance(step["round_elapsed_ms"], int) and step["round_elapsed_ms"] >= 0
            assert isinstance(step["results"][0]["finished_at"], float)

        # Verify SQLite keeps each round's reasoning attached strictly to its own message.
        conv = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        msgs = conv["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
        assert msgs[1]["reasoning"] == "R0-think-a R0-think-b"
        assert msgs[3]["reasoning"] == "R1-think"
        assert msgs[5]["reasoning"] == "R2-final-think"
        assert msgs[5]["content"] == "Chronological answer."
    finally:
        srv.shutdown()
        srv.server_close()


def test_vision_supported_status_and_models_across_engines(tmp_path: Path) -> None:
    """Verify `vision_supported` accuracy across Qwen4, Mistral 5 Nano (with/without Pixtral), Inkling, and unloaded."""
    assert engine_vision_supported(None) is False
    assert engine_vision_supported(SimpleNamespace(fmt="qwen4-packed-1", rt=SimpleNamespace(vision=object()))) is True
    assert engine_vision_supported(SimpleNamespace(fmt="qwen4-packed-1", rt=SimpleNamespace(vision=None))) is False
    assert engine_vision_supported(SimpleNamespace(fmt="mistral5-nano-lamq-v1", m=SimpleNamespace(vision=None), _nano_vision_config={})) is False
    assert engine_vision_supported(SimpleNamespace(fmt="mistral5-nano-lamq-v1", m=SimpleNamespace(vision=object()), _nano_vision_config={})) is True
    assert engine_vision_supported(SimpleNamespace(fmt="inkling2-packed")) is False

    # 1. Vision-capable Qwen4 server reports `vision_supported: True` on both `/v1/status` and `/v1/models`.
    eng_vis = _ScriptedEngine(lambda _j, emit, _g: (emit("content", "ok"), ({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"))[1])
    srv_vis, _, _ = _start_server(tmp_path / "vis", engine=eng_vis)
    try:
        port = srv_vis.server_port
        status_vis = json.loads(_req(port, "GET", "/v1/status")[2])
        models_vis = json.loads(_req(port, "GET", "/v1/models")[2])
        assert status_vis["vision_supported"] is True
        assert all(m["vision_supported"] is True for m in models_vis["data"])
    finally:
        srv_vis.shutdown()
        srv_vis.server_close()

    # 2. Non-vision Mistral 5 Nano (no Pixtral companion) reports `vision_supported: False` on `/v1/status` & `/v1/models`.
    eng_novis = _ScriptedEngine(lambda _j, emit, _g: (emit("content", "ok"), ({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"))[1])
    eng_novis.fmt = "mistral5-nano-lamq-v1"
    eng_novis.m = SimpleNamespace(vision=None)
    eng_novis._nano_vision_config = {}
    srv_novis, _, _ = _start_server(tmp_path / "novis", engine=eng_novis)
    try:
        port = srv_novis.server_port
        status_nv = json.loads(_req(port, "GET", "/v1/status")[2])
        models_nv = json.loads(_req(port, "GET", "/v1/models")[2])
        assert status_nv["vision_supported"] is False
        assert all(m["vision_supported"] is False for m in models_nv["data"])
    finally:
        srv_novis.shutdown()
        srv_novis.server_close()

    # 3. Unloaded server reports `vision_supported: False` on `/v1/status`.
    srv_un, _, _ = _start_server(tmp_path / "unloaded", engine=None, phase="unloaded")
    try:
        status_un = json.loads(_req(srv_un.server_port, "GET", "/v1/status")[2])
        assert status_un["vision_supported"] is False
    finally:
        srv_un.shutdown()
        srv_un.server_close()


def test_multimodal_and_text_attachments_runs_history_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify image/text attachments, empty-prompt turns, history reconstruction, vision guard, and 16 MiB budget."""
    assert MAX_CONVERSATION_BYTES == 16 * 1024 * 1024
    # Minimal valid 1x1 PNG encoded as base64 data URL.
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    png_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    img_att = {"kind": "image", "name": "diagram.png", "mime_type": "image/png", "data_url": png_url, "size_bytes": len(png_bytes)}
    txt_att = {"kind": "text", "name": "notes.py", "mime_type": "text/x-python", "text": "value = 42\n", "size_bytes": 11}

    def round_fn(job, emit, _gone):
        call_num = job["round_call"]
        if call_num == 0 and job["req"].get("tools"):
            emit("tool", {"id": "c_att", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"diagram"}'}})
            return {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45}, "tool_calls"
        emit("content", f"seen-{call_num}")
        return {"prompt_tokens": 60, "completion_tokens": 4, "total_tokens": 64}, "stop"

    eng = _ScriptedEngine(round_fn)
    srv, _, _ = _start_server(tmp_path / "vis", engine=eng)
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]

        # 1. Combined prompt + text file + image attachment across a 2-round tool loop.
        st_r, _, raw_r = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Inspect both", "attachments": [txt_att, img_att]},
        )
        assert st_r == 202, raw_r
        snap0 = json.loads(raw_r)
        assert len(snap0["attachments"]) == 2
        done = _wait_run_terminal(port, snap0["run_id"])
        assert done["status"] == "completed"

        # Round 0 AND Round 1 received the exact same multimodal + `<file>` user content!
        expected_user_content = [
            {"type": "text", "text": 'Inspect both\n\n<file name="notes.py">\nvalue = 42\n</file>'},
            {"type": "image_url", "image_url": {"url": png_url}},
        ]
        assert eng.prepared_reqs[0]["messages"][-1] == {"role": "user", "content": expected_user_content}
        assert eng.prepared_reqs[1]["messages"][0] == {"role": "user", "content": expected_user_content}
        extracted_imgs: list[str] = []
        norm_check = normalize_messages(eng.prepared_reqs[0]["messages"], images=extracted_imgs)
        assert extracted_imgs == [png_url] and '<file name="notes.py">' in norm_check[0]["content"]

        # SQLite keeps stored `user.content` as clean prompt text + structured `attachments` metadata.
        conv = json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])
        assert conv["messages"][0]["content"] == "Inspect both"
        assert [a["name"] for a in conv["messages"][0]["attachments"]] == ["notes.py", "diagram.png"]

        # 2. Turn 1 follow-up reconstructs Turn 0's multimodal `image_url` + `<file>` blocks in history!
        st_r2, _, raw_r2 = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Follow up", "tools_enabled": False},
        )
        assert st_r2 == 202
        _wait_run_terminal(port, json.loads(raw_r2)["run_id"])
        turn1_msgs = eng.prepared_reqs[-1]["messages"]
        assert turn1_msgs[0] == {"role": "user", "content": expected_user_content}
        assert turn1_msgs[-1] == {"role": "user", "content": "Follow up"}

        # 3. Attachment-only turns (empty `prompt: ""` for image; omitted `prompt` for text) succeed and auto-title!
        cid_img_only = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st_io, _, raw_io = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_img_only}/runs",
            body={"prompt": "", "attachments": [img_att], "tools_enabled": False},
        )
        assert st_io == 202, raw_io
        _wait_run_terminal(port, json.loads(raw_io)["run_id"])
        assert eng.prepared_reqs[-1]["messages"][-1] == {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": png_url}}],
        }
        conv_io = json.loads(_req(port, "GET", f"/v1/conversations/{cid_img_only}")[2])
        assert conv_io["title"] == "diagram.png"
        assert conv_io["messages"][0]["content"] == ""
        assert len(conv_io["messages"][0]["attachments"]) == 1

        # Follow-up after image-only Turn 0 retains Turn 0 (not skipped as empty prompt!).
        st_io2, _, raw_io2 = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_img_only}/runs",
            body={"prompt": "What color?", "tools_enabled": False},
        )
        assert st_io2 == 202
        _wait_run_terminal(port, json.loads(raw_io2)["run_id"])
        assert eng.prepared_reqs[-1]["messages"][0] == {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": png_url}}],
        }

        cid_txt_only = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st_to, _, raw_to = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_txt_only}/runs",
            body={"attachments": [txt_att], "tools_enabled": False},
        )
        assert st_to == 202, raw_to
        _wait_run_terminal(port, json.loads(raw_to)["run_id"])
        assert eng.prepared_reqs[-1]["messages"][-1] == {
            "role": "user",
            "content": '<file name="notes.py">\nvalue = 42\n</file>',
        }
        conv_to = json.loads(_req(port, "GET", f"/v1/conversations/{cid_txt_only}")[2])
        assert conv_to["title"] == "notes.py"

        # 4. Payload validation errors (all return 400).
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "", "attachments": []})[0] == 400
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [txt_att] * 9})[0] == 400
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [{"kind": "pdf", "name": "a.pdf", "mime_type": "application/pdf"}]})[0] == 400
        bad_svg = {**img_att, "mime_type": "image/svg+xml", "data_url": "data:image/svg+xml;base64,PHN2Zz4="}
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [bad_svg]})[0] == 400
        bad_b64 = {**img_att, "data_url": "data:image/png;base64,!!!not-base64!!!"}
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [bad_b64]})[0] == 400
        too_big_txt = {**txt_att, "text": "a" * (MAX_TEXT_ATTACHMENT_BYTES + 1)}
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [too_big_txt]})[0] == 400

        import runtime_mlx.vision_common as vc

        monkeypatch.setattr(vc, "MAX_IMAGE_BYTES", 16)
        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "hi", "attachments": [img_att]})[0] == 400
        monkeypatch.undo()

        # 5. Image payload > 4 MiB (< 16 MiB) persists cleanly in SQLite without false 413!
        big_raw = b"\x00" * (4 * 1024 * 1024)
        big_url = "data:image/jpeg;base64," + base64.b64encode(big_raw).decode("ascii")
        big_img = {"kind": "image", "name": "large.jpg", "mime_type": "image/jpeg", "data_url": big_url}
        cid_big = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st_big, _, raw_big = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_big}/runs",
            body={"prompt": "large photo", "attachments": [big_img], "tools_enabled": False},
        )
        assert st_big == 202, raw_big
        _wait_run_terminal(port, json.loads(raw_big)["run_id"])
        conv_big = json.loads(_req(port, "GET", f"/v1/conversations/{cid_big}")[2])
        assert conv_big["messages"][0]["attachments"][0]["size_bytes"] == len(big_raw)
    finally:
        srv.shutdown()
        srv.server_close()

    # 6. Non-vision model rejects image attachments with 400 `vision_not_supported`, accepts text attachments,
    #    and degrades historical image attachments safely on text-only follow-ups!
    eng_nv = _ScriptedEngine(lambda _j, emit, _g: (emit("content", "nv-ok"), ({"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, "stop"))[1])
    eng_nv.fmt = "inkling2-packed"
    srv_nv, _, _ = _start_server(tmp_path / "novis", engine=eng_nv)
    try:
        port = srv_nv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]

        st_rej, _, raw_rej = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "see image", "attachments": [img_att], "tools_enabled": False},
        )
        assert st_rej == 400
        assert json.loads(raw_rej)["error"]["type"] == "vision_not_supported"
        assert json.loads(_req(port, "GET", f"/v1/conversations/{cid}")[2])["messages"] == []

        # Text attachment still works on non-vision model!
        st_txt, _, raw_txt = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "read code", "attachments": [txt_att], "tools_enabled": False},
        )
        assert st_txt == 202
        _wait_run_terminal(port, json.loads(raw_txt)["run_id"])

        # Seed a conversation whose Turn 0 had an image attachment and verify non-vision follow-up degrades cleanly.
        cid_hist = json.loads(
            _req(
                port,
                "POST",
                "/v1/conversations",
                body={
                    "messages": [
                        {"role": "user", "content": "Look at this", "attachments": [img_att]},
                        {"role": "assistant", "content": "It is a diagram.", "state": "complete"},
                    ]
                },
            )[2]
        )["id"]
        st_f, _, raw_f = _req(
            port,
            "POST",
            f"/v1/conversations/{cid_hist}/runs",
            body={"prompt": "Summarize text only", "tools_enabled": False},
        )
        assert st_f == 202
        _wait_run_terminal(port, json.loads(raw_f)["run_id"])
        hist_user = eng_nv.prepared_reqs[-1]["messages"][0]
        assert isinstance(hist_user["content"], str)
        assert "[Attached image: diagram.png]" in hist_user["content"]
    finally:
        srv_nv.shutdown()
        srv_nv.server_close()


def test_conversation_pinned_sorting_and_legacy_db_migration(tmp_path: Path) -> None:
    """Verify `pinned` boolean on conversations, top-first ordering, validation, and safe ALTER TABLE migration."""
    import sqlite3

    # 1. Create a legacy SQLite DB lacking the `pinned` column and confirm safe migration!
    legacy_db = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                title_locked INTEGER NOT NULL DEFAULT 0,
                model_id TEXT,
                reasoning_effort TEXT,
                system_prompt TEXT,
                tools_enabled INTEGER NOT NULL DEFAULT 1,
                messages_json TEXT NOT NULL DEFAULT '[]',
                message_count INTEGER NOT NULL DEFAULT 0,
                preview TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            INSERT INTO conversations (id, title, title_locked, messages_json, message_count, preview, created_at, updated_at)
            VALUES ('chat_legacy_old', 'Legacy Chat', 1, '[]', 0, '', 100.0, 100.0);
            """
        )

    store = ConversationStore(legacy_db)
    try:
        migrated = store.get_conversation("chat_legacy_old")
        assert migrated["pinned"] is False

        # Create two newer chats and verify pinning `chat_legacy_old` keeps it at the top of list summaries!
        c_mid = store.create_conversation({"title": "Middle Chat"})
        time.sleep(0.005)
        c_new = store.create_conversation({"title": "Newest Chat"})

        assert [c["id"] for c in store.list_conversations()["data"]] == [c_new["id"], c_mid["id"], "chat_legacy_old"]

        pinned_rec = store.update_conversation("chat_legacy_old", {"pinned": True})
        assert pinned_rec["pinned"] is True
        listing = store.list_conversations()["data"]
        assert [c["id"] for c in listing] == ["chat_legacy_old", c_new["id"], c_mid["id"]]
        assert [c["pinned"] for c in listing] == [True, False, False]

        # Pinning via PATCH /v1/conversations/{id} and unpinning via HTTP works + rejects non-bool 400.
        eng = _ScriptedEngine(lambda _j, emit, _g: (emit("content", "ok"), ({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "stop"))[1])
        handler = make_handler(
            eng,
            "qwen4-test",
            conversation_store=store,
            run_manager=RunManager(poll_interval=0.02),
            tool_executor=_StubToolExecutor(),
        )
        srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            port = srv.server_port
            assert _req(port, "PATCH", f"/v1/conversations/{c_mid['id']}", body={"pinned": "yes"})[0] == 400
            st_p, _, raw_p = _req(port, "PATCH", f"/v1/conversations/{c_mid['id']}", body={"pinned": True})
            assert st_p == 200 and json.loads(raw_p)["pinned"] is True

            # Both pinned chats appear ahead of unpinned newest chat (newest pinned first).
            ids = [c["id"] for c in json.loads(_req(port, "GET", "/v1/conversations")[2])["data"]]
            assert ids == [c_mid["id"], "chat_legacy_old", c_new["id"]]

            # Unpinning restores recency order.
            st_u, _, raw_u = _req(port, "PATCH", f"/v1/conversations/{c_mid['id']}", body={"pinned": False})
            assert st_u == 200 and json.loads(raw_u)["pinned"] is False
            ids2 = [c["id"] for c in json.loads(_req(port, "GET", "/v1/conversations")[2])["data"]]
            assert ids2 == ["chat_legacy_old", c_new["id"], c_mid["id"]]
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        store.close()


def test_integrations_api_tools_merge_and_run_dispatch(tmp_path: Path) -> None:
    """Verify `/v1/integrations*`, merged `/v1/tools`, `/v1/tools/execute`, `enabled_connectors`, and loopback/auth guards."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    (notes_dir / "roadmap.md").write_text("# Roadmap\nLaunch local connectors cleanly.\n", encoding="utf-8")

    def round_fn(job, emit, _gone):
        req = job["req"]
        tool_names = [t["function"]["name"] for t in (req.get("tools") or [])]
        if job["round_call"] == 0 and "files_search" in tool_names:
            emit("tool", {"id": "c_fs", "type": "function", "function": {"name": "files_search", "arguments": '{"query":"connectors"}'}})
            return {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}, "tool_calls"
        if job["round_call"] == 1 and "files_read" in tool_names:
            emit("tool", {"id": "c_fr", "type": "function", "function": {"name": "files_read", "arguments": json.dumps({"path": str(notes_dir / "roadmap.md")})}})
            return {"prompt_tokens": 35, "completion_tokens": 5, "total_tokens": 40}, "tool_calls"
        emit("content", f"tools={','.join(tool_names)}")
        return {"prompt_tokens": 50, "completion_tokens": 4, "total_tokens": 54}, "stop"

    eng = _ScriptedEngine(round_fn)
    conn_mgr = ConnectorManager(config_path=tmp_path / "integrations.json", env={})
    srv, _, _ = _start_server(tmp_path / "loop", engine=eng, connector_manager=conn_mgr, ui=True, loopback=True)
    try:
        port = srv.server_port

        # 1. GET /v1/integrations returns disabled defaults with password masked.
        st_g, _, raw_g = _req(port, "GET", "/v1/integrations")
        assert st_g == 200
        init_cfg = json.loads(raw_g)
        assert init_cfg["mail"]["enabled"] is False and init_cfg["mail"]["has_password"] is False
        assert "password" not in init_cfg["mail"]
        assert init_cfg["folders"]["enabled"] is False and init_cfg["folders"]["folders"] == []

        # 2. PATCH /v1/integrations enables Local Folders & saves masked Mail password (never echoed back!).
        st_p, _, raw_p = _req(
            port,
            "PATCH",
            "/v1/integrations",
            body={
                "folders": {"enabled": True, "folders": [str(notes_dir)]},
                "mail": {"enabled": False, "host": "127.0.0.1", "port": 1143, "username": "me@example.com", "password": "secret-bridge-pw"},
            },
        )
        assert st_p == 200, raw_p
        patched = json.loads(raw_p)
        assert patched["folders"]["enabled"] is True and patched["folders"]["available"] is True
        assert patched["mail"]["has_password"] is True and "password" not in patched["mail"]
        assert b"secret-bridge-pw" not in raw_p

        # 3. POST /v1/integrations/test validates Local Folders (saved and override) and rejects invalid connector.
        st_tf, _, raw_tf = _req(port, "POST", "/v1/integrations/test", body={"connector": "folders"})
        assert st_tf == 200 and json.loads(raw_tf)["ok"] is True
        st_tfo, _, raw_tfo = _req(
            port,
            "POST",
            "/v1/integrations/test",
            body={"connector": "folders", "config": {"folders": [str(tmp_path / "missing_dir")]}},
        )
        assert st_tfo == 200 and json.loads(raw_tfo)["ok"] is False
        assert _req(port, "POST", "/v1/integrations/test", body={"connector": "unknown"})[0] == 400

        # 4. GET /v1/tools merges web + connector tools with `connector` labels & `connectors` summary.
        st_tl, _, raw_tl = _req(port, "GET", "/v1/tools")
        assert st_tl == 200
        tools_body = json.loads(raw_tl)
        assert set(tools_body["connectors"]) == {"web", "mail", "folders"}
        assert tools_body["connectors"]["folders"]["available"] is True
        assert tools_body["connectors"]["mail"]["available"] is False
        oai_names = [t["function"]["name"] for t in tools_body["openai_tools"]]
        assert oai_names == ["web_search", "web_fetch", "files_search", "files_read"]

        # 5. POST /v1/tools/execute dispatches local connector tools cleanly!
        st_ex, _, raw_ex = _req(
            port,
            "POST",
            "/v1/tools/execute",
            body={"name": "files_search", "arguments": {"query": "connectors"}, "call_id": "c_exec"},
        )
        assert st_ex == 200, raw_ex
        ex_res = json.loads(raw_ex)
        assert ex_res["ok"] is True and ex_res["name"] == "files_search" and "roadmap.md" in ex_res["content"]

        # 6. Run with `enabled_connectors: ["files"]` (alias for `"folders"`) scopes tools strictly to files_* and executes multi-round!
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        st_r, _, raw_r = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Read my roadmap", "enabled_connectors": ["files"]},
        )
        assert st_r == 202, raw_r
        done = _wait_run_terminal(port, json.loads(raw_r)["run_id"])
        assert done["status"] == "completed"
        assert done["answer"] == "tools=files_search,files_read"
        assert len(done["steps"]) == 2
        assert done["steps"][0]["results"][0]["ok"] is True
        assert "Launch local connectors cleanly." in done["steps"][1]["results"][0]["content"]
        assert [t["function"]["name"] for t in eng.prepared_reqs[0]["tools"]] == ["files_search", "files_read"]

        # 7. `enabled_connectors: ["web"]` excludes files_*; `enabled_connectors: []` disables tools; bogus -> 400.
        st_w, _, raw_w = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "Web only", "enabled_connectors": ["web"]},
        )
        assert st_w == 202
        done_w = _wait_run_terminal(port, json.loads(raw_w)["run_id"])
        assert done_w["answer"] == "tools=web_search,web_fetch"

        st_none, _, raw_none = _req(
            port,
            "POST",
            f"/v1/conversations/{cid}/runs",
            body={"prompt": "No tools", "enabled_connectors": []},
        )
        assert st_none == 202
        done_none = _wait_run_terminal(port, json.loads(raw_none)["run_id"])
        assert done_none["answer"] == "tools="
        assert "tools" not in eng.prepared_reqs[-1]

        assert _req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "x", "enabled_connectors": ["bogus"]})[0] == 400

        # 8. Tailscale Serve same-origin allowed; cross-site/spoofed blocked 403 on `/v1/integrations*`.
        ts_base = {"Host": "mac-mini.tail1234.ts.net", "X-Forwarded-Proto": "https", "Tailscale-User-Login": "user@example.com"}
        ts_same = {**ts_base, "Origin": "https://mac-mini.tail1234.ts.net", "Sec-Fetch-Site": "same-origin"}
        evil = {**ts_base, "Origin": "https://evil.example.com", "Sec-Fetch-Site": "cross-site"}
        assert _req(port, "GET", "/v1/integrations", headers=ts_same)[0] == 200
        assert _req(port, "PATCH", "/v1/integrations", body={"folders": {"enabled": True}}, headers=ts_same)[0] == 200
        assert _req(port, "POST", "/v1/integrations/test", body={"connector": "folders"}, headers=ts_same)[0] == 200
        assert _req(port, "GET", "/v1/integrations", headers=evil)[0] == 403
        assert _req(port, "PATCH", "/v1/integrations", body={"folders": {"enabled": False}}, headers=evil)[0] == 403
        assert _req(port, "POST", "/v1/integrations/test", body={"connector": "folders"}, headers=evil)[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()

    # 9. Off-loopback server enforces API key on GET and blocks PATCH / test with 403!
    srv_net, _, _ = _start_server(
        tmp_path / "net",
        engine=_ScriptedEngine(round_fn),
        connector_manager=ConnectorManager(config_path=tmp_path / "net_integrations.json", env={}),
        ui=True,
        loopback=False,
        api_key="int-secret",
    )
    try:
        port = srv_net.server_port
        auth = {"Authorization": "Bearer int-secret"}
        assert _req(port, "GET", "/v1/integrations")[0] == 401
        assert _req(port, "GET", "/v1/integrations", headers=auth)[0] == 200
        assert _req(port, "PATCH", "/v1/integrations", body={"folders": {"enabled": True}}, headers=auth)[0] == 403
        assert _req(port, "POST", "/v1/integrations/test", body={"connector": "folders"}, headers=auth)[0] == 403
    finally:
        srv_net.shutdown()
        srv_net.server_close()
