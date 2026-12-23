"""Integration, resumability, cancellation, lifecycle-guard, security, and leak tests for server-managed runs."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from runtime_mlx.server import (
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
from runtime_mlx.server.conversations import ConversationStore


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


def test_max_tool_rounds_forces_final_synthesis_without_tools(tmp_path: Path) -> None:
    """After MAX_TOOL_ROUNDS tool rounds, final round omits `tools` so model synthesizes an answer."""
    def round_fn(job, emit, _gone):
        if job["req"].get("tools"):
            emit("tool", {"id": f"c_{job['round_call']}", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"loop"}'}})
            return {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}, "tool_calls"
        emit("content", "Final synthesis.")
        return {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44}, "stop"

    eng = _ScriptedEngine(round_fn)
    mgr = RunManager(max_tool_rounds=2, poll_interval=0.02)
    srv, _, _ = _start_server(tmp_path, engine=eng, run_manager=mgr)
    try:
        port = srv.server_port
        cid = json.loads(_req(port, "POST", "/v1/conversations")[2])["id"]
        run_id = json.loads(_req(port, "POST", f"/v1/conversations/{cid}/runs", body={"prompt": "loop"})[2])["run_id"]
        done = _wait_run_terminal(port, run_id)
        assert done["status"] == "completed"
        assert done["answer"] == "Final synthesis."
        assert len(done["steps"]) == 2
        assert len(eng.prepared_reqs) == 3
        assert "tools" in eng.prepared_reqs[0]
        assert "tools" in eng.prepared_reqs[1]
        assert "tools" not in eng.prepared_reqs[2]
    finally:
        srv.shutdown()
        srv.server_close()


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
