"""Chunked Server-Sent Events (SSE) writers for OpenAI Chat, Anthropic Messages, and OpenAI Responses."""

from __future__ import annotations

from collections import deque
import json
import threading
import time
import traceback
import uuid
from typing import Any, Callable

from .protocols import ClientGone, server_log


class SSEWriter:
    """Thread-safe chunked HTTP SSE transport with prefill and silent-period keepalive comments."""

    KEEPALIVE_INTERVAL = 10.0

    def __init__(self, handler: Any, *, keepalive_interval: float | None = None) -> None:
        self._handler = handler
        self._wlock = threading.Lock()
        self._q_cond = threading.Condition()
        self._q: deque[bytes] = deque()
        self._q_active = False
        self._q_stop = False
        self._writer: threading.Thread | None = None
        self.started = threading.Event()
        self._done = threading.Event()
        self.broken = threading.Event()
        self._keepalive_interval = self.KEEPALIVE_INTERVAL if keepalive_interval is None else float(keepalive_interval)
        self._last_write = time.monotonic()
        self._keepalive: threading.Thread | None = (
            threading.Thread(target=self._keepalive_loop, daemon=True) if self._keepalive_interval > 0 else None
        )
        handler.send_response(200)
        for key, val in (
            ("Content-Type", "text/event-stream"),
            ("Cache-Control", "no-cache"),
            ("Transfer-Encoding", "chunked"),
            ("Connection", "close"),
        ):
            handler.send_header(key, val)
        handler.end_headers()

    def _write_direct(self, raw: bytes) -> None:
        with self._wlock:
            try:
                self._handler.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
                self._handler.wfile.flush()
                self._last_write = time.monotonic()
            except OSError:
                self.broken.set()
                raise ClientGone()

    def _writer_loop(self) -> None:
        while True:
            with self._q_cond:
                while not self._q and not self._q_stop:
                    self._q_cond.wait(timeout=0.5)
                if not self._q and self._q_stop:
                    return
                chunks = list(self._q)
                self._q.clear()
            if self.broken.is_set():
                return
            merged = b"".join(chunks) if len(chunks) > 1 else chunks[0]
            try:
                self._write_direct(merged)
            except ClientGone:
                return

    def _start_writer(self) -> None:
        with self._q_cond:
            self._q_stop = False
            self._q_active = True
        self._writer = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer.start()

    def _stop_writer(self, *, drain: bool = True) -> None:
        with self._q_cond:
            if not drain:
                self._q.clear()
            self._q_active = False
            self._q_stop = True
            self._q_cond.notify_all()
        w = self._writer
        if w is not None and w.ident is not None:
            w.join(timeout=5.0)
        self._writer = None

    def write(self, raw: bytes) -> None:
        """Write one HTTP/1.1 chunked frame (non-blocking coalesced queue while streaming)."""
        if self.broken.is_set():
            raise ClientGone()
        if self._q_active:
            with self._q_cond:
                if self._q_active:
                    self._q.append(raw)
                    self._q_cond.notify()
                    return
        self._write_direct(raw)

    def write_event(self, event_name: str, payload: dict[str, Any]) -> None:
        """Write a named SSE event frame."""
        raw = f"event: {event_name}\ndata: ".encode() + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n"
        self.write(raw)

    def _stop_keepalive(self) -> None:
        self._done.set()
        ka = self._keepalive
        if ka is not None and ka.ident is not None:
            ka.join(timeout=5.0)
        self._keepalive = None

    def _keepalive_loop(self) -> None:
        interval = self._keepalive_interval
        if interval <= 0:
            return
        while True:
            with self._wlock:
                elapsed = time.monotonic() - self._last_write
            wait_s = max(0.01, interval - elapsed)
            if self._done.wait(wait_s):
                return
            with self._wlock:
                if self._done.is_set():
                    return
                if time.monotonic() - self._last_write < interval:
                    continue
                comment = b": keepalive\n\n" if self.started.is_set() else b": prefilling\n\n"
                try:
                    self._handler.wfile.write(b"%x\r\n%s\r\n" % (len(comment), comment))
                    self._handler.wfile.flush()
                    self._last_write = time.monotonic()
                except OSError:
                    self.broken.set()
                    return

    def run(
        self,
        eng: Any,
        job: dict[str, Any],
        *,
        on_start: Callable[[], None],
        emit: Callable[[str, Any], None],
        on_finish: Callable[[dict[str, Any], str], None],
        on_error: Callable[[], None],
    ) -> None:
        """Drive `eng.run` with keepalive, disconnect handling, and clean teardown."""
        try:
            on_start()
            self._start_writer()
            if self._keepalive is not None:
                self._keepalive.start()
            usage, finish = eng.run(job, emit, lambda: self.broken.is_set() or self._handler._gone())
            self.started.set()
            self._stop_writer(drain=True)
            self._stop_keepalive()
            on_finish(usage, finish)
        except ClientGone:
            server_log("client disconnected; generation stopped")
            self._handler.close_connection = True
        except Exception:
            traceback.print_exc()
            self._stop_writer(drain=False)
            self._stop_keepalive()
            try:
                on_error()
            except ClientGone:
                pass
        finally:
            self.started.set()
            self._stop_writer(drain=False)
            self._stop_keepalive()
            flush_fn = getattr(eng, "schedule_cache_flush", None)
            if callable(flush_fn):
                flush_fn()


def stream_chat_completion(
    writer: SSEWriter,
    eng: Any,
    model_id: str,
    req: dict[str, Any],
    job: dict[str, Any],
) -> None:
    """Stream OpenAI `/v1/chat/completions` SSE chunks."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
    include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
    n_tools = [0]

    def chunk(delta, finish=None, usage=None) -> None:
        obj: dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage is not None:
            obj["usage"] = usage
        writer.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def emit(kind: str, payload: Any) -> None:
        writer.started.set()
        if kind == "tool":
            chunk({"tool_calls": [dict(payload, index=n_tools[0])]})
            n_tools[0] += 1
        else:
            chunk({"reasoning_content" if kind == "reasoning" else "content": payload})

    def on_finish(usage: dict[str, Any], finish: str) -> None:
        chunk({}, finish)
        if include_usage:
            chunk(None, usage=usage)
        writer.write(b"data: [DONE]\n\n")
        writer.write(b"")

    def on_error() -> None:
        err = {"error": {"message": "server error", "type": "server_error", "code": 500}}
        writer.write(b"data: " + json.dumps(err).encode() + b"\n\n")
        writer.write(b"data: [DONE]\n\n")
        writer.write(b"")

    writer.run(
        eng,
        job,
        on_start=lambda: chunk({"role": "assistant", "content": ""}),
        emit=emit,
        on_finish=on_finish,
        on_error=on_error,
    )


def stream_anthropic_message(
    writer: SSEWriter,
    eng: Any,
    model_id: str,
    req: dict[str, Any],
    job: dict[str, Any],
) -> None:
    """Stream Anthropic `/v1/messages` SSE events."""
    mid = "msg_" + uuid.uuid4().hex[:24]
    cur_kind: list[str | None] = [None]
    cur_idx = [-1]

    def close_block() -> None:
        if cur_kind[0] is not None:
            writer.write_event("content_block_stop", {"type": "content_block_stop", "index": cur_idx[0]})
            cur_kind[0] = None

    def emit_tool(payload: dict[str, Any]) -> None:
        close_block()
        cur_idx[0] += 1
        fn = payload["function"]
        writer.write_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": cur_idx[0],
                "content_block": {"type": "tool_use", "id": payload["id"], "name": fn["name"], "input": {}},
            },
        )
        writer.write_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": cur_idx[0],
                "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]},
            },
        )
        writer.write_event("content_block_stop", {"type": "content_block_stop", "index": cur_idx[0]})

    def emit(kind: str, payload: Any) -> None:
        writer.started.set()
        if kind == "tool":
            emit_tool(payload)
            return
        btype = "thinking" if kind == "reasoning" else "text"
        if cur_kind[0] != btype:
            close_block()
            cur_idx[0] += 1
            cur_kind[0] = btype
            blk = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
            writer.write_event("content_block_start", {"type": "content_block_start", "index": cur_idx[0], "content_block": blk})
        delta = (
            {"type": "thinking_delta", "thinking": payload}
            if btype == "thinking"
            else {"type": "text_delta", "text": payload}
        )
        writer.write_event("content_block_delta", {"type": "content_block_delta", "index": cur_idx[0], "delta": delta})

    def on_start() -> None:
        writer.write_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(job.get("ids") or ()), "output_tokens": 0},
                },
            },
        )

    def on_finish(usage: dict[str, Any], finish: str) -> None:
        close_block()
        stop_reason = {"tool_calls": "tool_use", "length": "max_tokens"}.get(finish, "end_turn")
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        writer.write_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": int(usage.get("prompt_tokens", 0)),
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                    "cache_read_input_tokens": cached,
                },
            },
        )
        writer.write_event("message_stop", {"type": "message_stop"})
        writer.write(b"")

    def on_error() -> None:
        writer.write_event("error", {"type": "error", "error": {"type": "api_error", "message": "server error"}})
        writer.write(b"")

    writer.run(eng, job, on_start=on_start, emit=emit, on_finish=on_finish, on_error=on_error)


def stream_responses_api(
    writer: SSEWriter,
    eng: Any,
    model_id: str,
    req: dict[str, Any],
    job: dict[str, Any],
) -> None:
    """Stream OpenAI `/v1/responses` SSE events."""
    rid, created = "resp_" + uuid.uuid4().hex[:24], int(time.time())
    output_items: list[dict[str, Any]] = []
    all_text: list[str] = []
    open_item: list[dict[str, Any] | None] = [None]

    def send_ev(ev_type: str, data: dict[str, Any]) -> None:
        writer.write_event(ev_type, {"type": ev_type, **data})

    def close_open() -> None:
        it = open_item[0]
        if it is None:
            return
        idx = it["index"]
        full = "".join(it["buf"])
        if it["kind"] == "reasoning":
            item = {"id": it["id"], "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": full}]}
            send_ev("response.reasoning_summary_text.done", {"item_id": it["id"], "output_index": idx, "summary_index": 0, "text": full})
            send_ev("response.output_item.done", {"output_index": idx, "item": item})
            output_items.append(item)
        else:
            part = {"type": "output_text", "text": full, "annotations": []}
            item = {"id": it["id"], "type": "message", "status": "completed", "role": "assistant", "content": [part]}
            send_ev("response.output_text.done", {"item_id": it["id"], "output_index": idx, "content_index": 0, "text": full})
            send_ev("response.content_part.done", {"item_id": it["id"], "output_index": idx, "content_index": 0, "part": part})
            send_ev("response.output_item.done", {"output_index": idx, "item": item})
            output_items.append(item)
        open_item[0] = None

    def open_block(kind: str) -> dict[str, Any]:
        close_open()
        idx = len(output_items)
        if kind == "reasoning":
            item_id = "rs_" + uuid.uuid4().hex[:24]
            open_item[0] = {"kind": "reasoning", "id": item_id, "index": idx, "buf": []}
            send_ev("response.output_item.added", {"output_index": idx, "item": {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": []}})
            return open_item[0]
        item_id = "msg_" + uuid.uuid4().hex[:24]
        open_item[0] = {"kind": "content", "id": item_id, "index": idx, "buf": []}
        send_ev("response.output_item.added", {"output_index": idx, "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}})
        send_ev("response.content_part.added", {"item_id": item_id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
        return open_item[0]

    def emit_tool(payload: dict[str, Any]) -> None:
        close_open()
        idx = len(output_items)
        fn = payload["function"]
        fc_id = "fc_" + uuid.uuid4().hex[:24]
        item_start = {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": payload["id"], "name": fn["name"], "arguments": ""}
        send_ev("response.output_item.added", {"output_index": idx, "item": item_start})
        send_ev("response.function_call_arguments.delta", {"item_id": fc_id, "output_index": idx, "delta": fn["arguments"]})
        send_ev("response.function_call_arguments.done", {"item_id": fc_id, "output_index": idx, "arguments": fn["arguments"]})
        item_done = {**item_start, "status": "completed", "arguments": fn["arguments"]}
        send_ev("response.output_item.done", {"output_index": idx, "item": item_done})
        output_items.append(item_done)

    def emit(kind: str, payload: Any) -> None:
        writer.started.set()
        if kind == "tool":
            emit_tool(payload)
            return
        it = open_item[0] if (open_item[0] is not None and open_item[0]["kind"] == kind) else open_block(kind)
        it["buf"].append(payload)
        if kind == "reasoning":
            send_ev("response.reasoning_summary_text.delta", {"item_id": it["id"], "output_index": it["index"], "summary_index": 0, "delta": payload})
        else:
            all_text.append(payload)
            send_ev("response.output_text.delta", {"item_id": it["id"], "output_index": it["index"], "content_index": 0, "delta": payload})

    base_resp = {"id": rid, "object": "response", "created_at": created, "status": "in_progress", "model": model_id, "output": []}

    def on_start() -> None:
        send_ev("response.created", {"response": base_resp})
        send_ev("response.in_progress", {"response": base_resp})

    def on_finish(usage: dict[str, Any], finish: str) -> None:
        close_open()
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        final_resp = {
            **base_resp,
            "status": "incomplete" if finish == "length" else "completed",
            "output": output_items,
            "output_text": "".join(all_text),
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "input_tokens_details": {"cached_tokens": cached},
            },
        }
        send_ev("response.completed", {"response": final_resp})
        writer.write(b"")

    def on_error() -> None:
        send_ev("error", {"message": "server error", "code": 500})
        writer.write(b"")

    writer.run(eng, job, on_start=on_start, emit=emit, on_finish=on_finish, on_error=on_error)
