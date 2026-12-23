"""Server-managed resumable multi-round agent runs for `lamq6 serve`.

Pure Python stdlib (zero MLX imports at module load, zero UI coupling, zero
background leaks). Decouples multi-round inference and tool execution from
client HTTP/SSE sockets, persists every stage to `ConversationStore` (SQLite),
and supports lossless SSE replay via `after=<seq>` / `Last-Event-ID` with
strictly O(1) bounded memory.
"""

from __future__ import annotations

import base64
import binascii
import copy
import json
import math
import re
import secrets
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..mistral5 import FORMATS as NANO_FORMATS
from .conversations import MAX_SYSTEM_PROMPT_CHARS, _validate_id
from .management import TRANSITION_PHASES
from .protocols import EFFORTS, ClientGone, RequestError, request_tools, server_log

MAX_TOOL_ROUNDS = 8
MAX_EVENT_RING = 2048
MAX_FINISHED_RUNS = 8
MAX_PROMPT_CHARS = 512 * 1024
MAX_ATTACHMENTS_PER_TURN = 8
MAX_TEXT_ATTACHMENT_BYTES = 256 * 1024
MAX_ATTACHMENT_NAME_CHARS = 256
MAX_ATTACHMENT_MIME_CHARS = 128
SSE_KEEPALIVE_INTERVAL = 10.0
SSE_POLL_INTERVAL = 0.25

TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "length", "cancelled", "error"})
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ATT_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_ALLOWED_IMAGE_MIMES: frozenset[str] = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
})
_ALLOWED_IMAGE_DATA_HEADERS: dict[str, str] = {
    f"data:{mime};base64": mime for mime in _ALLOWED_IMAGE_MIMES
}
_VALID_CONNECTORS: frozenset[str] = frozenset({"web", "mail", "folders"})
_RUN_REQUEST_KEYS: frozenset[str] = frozenset({
    "prompt",
    "model",
    "reasoning_effort",
    "max_tokens",
    "system_prompt",
    "tools_enabled",
    "use_tools",
    "tools",
    "enabled_connectors",
    "attachments",
    "rewind_to_turn",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
})
_TURN_STATE_PLACEHOLDERS: dict[str, str] = {
    "interrupted": "[Response interrupted before completion.]",
    "reloaded": "[Response interrupted before completion.]",
    "stopped": "[Response stopped by user.]",
    "cancelled": "[Response stopped by user.]",
    "error": "[Response ended with an error.]",
    "limit": "[Response reached length limit.]",
    "empty": "[No response produced.]",
}
_TOOL_LIMIT_NOTICE = (
    "\n\n[Tool limit reached. Do not call any more tools. "
    "Answer the user directly now using the information gathered above.]"
)
_TOOL_LIMIT_REJECT_CONTENT = (
    "Tool call rejected: tool limit reached. "
    "Provide your final answer directly now without calling any tools."
)
_TOOL_LIMIT_EXHAUSTED_ERROR = "Tool limit reached without a final text response."


def validate_run_id(run_id: Any) -> str:
    """Validate a run identifier against the safe URL token grammar."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise RequestError(400, "invalid run id")
    return run_id


def engine_vision_supported(engine: Any) -> bool:
    """Return True when the loaded engine can process multimodal image inputs."""
    if engine is None:
        return False
    explicit = getattr(engine, "vision_supported", None)
    if isinstance(explicit, bool):
        return explicit
    fmt = getattr(engine, "fmt", None)
    if fmt == "qwen4-packed-1" or getattr(engine, "is_qwen4", False):
        rt = getattr(engine, "rt", None)
        if rt is not None:
            return getattr(rt, "vision", None) is not None
        return True
    if fmt in NANO_FORMATS:
        model_obj = getattr(engine, "m", None)
        return (
            getattr(model_obj, "vision", None) is not None
            and getattr(engine, "_nano_vision_config", None) is not None
        )
    return False


def _validate_attachments(raw: Any) -> list[dict[str, Any]]:
    """Validate optional multimodal image and text file attachments for a turn."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise RequestError(400, "attachments must be an array or null")
    if len(raw) > MAX_ATTACHMENTS_PER_TURN:
        raise RequestError(400, f"attachments cannot exceed {MAX_ATTACHMENTS_PER_TURN} items")

    from ..vision_common import MAX_IMAGE_BYTES

    max_b64_chars = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RequestError(400, f"attachments[{idx}] must be an object")
        kind = item.get("kind")
        if kind not in ("image", "text"):
            raise RequestError(400, f"attachments[{idx}].kind must be 'image' or 'text'")

        raw_name = item.get("name")
        if not isinstance(raw_name, str):
            raise RequestError(400, f"attachments[{idx}].name must be a non-empty string")
        clean_name = _ATT_CTRL_RE.sub(" ", raw_name).strip()
        if not clean_name:
            raise RequestError(400, f"attachments[{idx}].name must be a non-empty string")
        if len(clean_name) > MAX_ATTACHMENT_NAME_CHARS:
            raise RequestError(400, f"attachments[{idx}].name exceeds {MAX_ATTACHMENT_NAME_CHARS} characters")

        raw_mime = item.get("mime_type")
        if not isinstance(raw_mime, str):
            raise RequestError(400, f"attachments[{idx}].mime_type must be a non-empty string")
        clean_mime = _ATT_CTRL_RE.sub("", raw_mime).strip().lower()
        if not clean_mime:
            raise RequestError(400, f"attachments[{idx}].mime_type must be a non-empty string")
        if len(clean_mime) > MAX_ATTACHMENT_MIME_CHARS:
            raise RequestError(400, f"attachments[{idx}].mime_type exceeds {MAX_ATTACHMENT_MIME_CHARS} characters")

        if "size_bytes" in item and item["size_bytes"] is not None:
            raw_sz = item["size_bytes"]
            if isinstance(raw_sz, bool) or not isinstance(raw_sz, int) or raw_sz < 0:
                raise RequestError(400, f"attachments[{idx}].size_bytes must be a non-negative integer")

        if kind == "image":
            if clean_mime not in _ALLOWED_IMAGE_MIMES:
                raise RequestError(
                    400,
                    f"attachments[{idx}].mime_type must be one of image/png, image/jpeg, image/webp, image/gif",
                )
            data_url = item.get("data_url")
            if not isinstance(data_url, str) or not data_url:
                raise RequestError(400, f"attachments[{idx}].data_url must be a non-empty base64 image data URL")
            header, sep, b64_payload = data_url.partition(",")
            hdr_mime = _ALLOWED_IMAGE_DATA_HEADERS.get(header.lower()) if sep == "," else None
            if hdr_mime is None:
                raise RequestError(
                    400,
                    f"attachments[{idx}].data_url must start with data:image/(png|jpeg|jpg|webp|gif);base64,",
                )
            if not b64_payload:
                raise RequestError(400, f"attachments[{idx}].data_url has empty base64 payload")
            if len(b64_payload) > max_b64_chars:
                raise RequestError(400, f"attachments[{idx}] image exceeds {MAX_IMAGE_BYTES} bytes")
            try:
                raw_bytes = base64.b64decode(b64_payload, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise RequestError(400, f"attachments[{idx}].data_url has invalid base64 image data") from exc
            if not raw_bytes:
                raise RequestError(400, f"attachments[{idx}].data_url has empty image data")
            if len(raw_bytes) > MAX_IMAGE_BYTES:
                raise RequestError(400, f"attachments[{idx}] image exceeds {MAX_IMAGE_BYTES} bytes")
            validated.append({
                "kind": "image",
                "name": clean_name,
                "mime_type": clean_mime,
                "data_url": data_url,
                "size_bytes": len(raw_bytes),
            })
        else:
            text_val = item.get("text")
            if not isinstance(text_val, str):
                raise RequestError(400, f"attachments[{idx}].text must be a string")
            try:
                encoded = text_val.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise RequestError(400, f"attachments[{idx}].text must be valid UTF-8") from exc
            if len(encoded) > MAX_TEXT_ATTACHMENT_BYTES:
                raise RequestError(400, f"attachments[{idx}] text exceeds {MAX_TEXT_ATTACHMENT_BYTES} bytes")
            validated.append({
                "kind": "text",
                "name": clean_name,
                "mime_type": clean_mime,
                "text": text_val,
                "size_bytes": len(encoded),
            })
    return validated


def _format_file_block(name: str, text: str) -> str:
    safe_name = _ATT_CTRL_RE.sub(" ", name).replace('"', "'").strip() or "attachment.txt"
    body = text if not text or text.endswith("\n") else f"{text}\n"
    return f'<file name="{safe_name}">\n{body}</file>'


def _build_user_model_content(
    prompt: Any,
    attachments: list[dict[str, Any]] | None,
    *,
    allow_images: bool = True,
) -> Any:
    """Build OpenAI model-input `content` combining user text, `<file>` blocks, and `image_url` parts."""
    att_list = [a for a in (attachments or ()) if isinstance(a, dict)]
    if not att_list:
        return copy.deepcopy(prompt)

    file_blocks: list[str] = []
    image_atts: list[dict[str, Any]] = []
    for att in att_list:
        kind = att.get("kind")
        if kind == "text" and isinstance(att.get("text"), str):
            name = str(att.get("name") or "attachment.txt")
            file_blocks.append(_format_file_block(name, att["text"]))
        elif kind == "image" and isinstance(att.get("data_url"), str) and att["data_url"]:
            image_atts.append(att)

    if isinstance(prompt, list):
        parts = copy.deepcopy(prompt)
        if file_blocks:
            parts.append({"type": "text", "text": "\n\n".join(file_blocks)})
        for att in image_atts:
            if allow_images:
                parts.append({"type": "image_url", "image_url": {"url": att["data_url"]}})
            else:
                name = str(att.get("name") or "image")
                parts.append({"type": "text", "text": f"[Attached image: {name}]"})
        return parts

    base_text = prompt if isinstance(prompt, str) else ""
    text_segments: list[str] = []
    if base_text.strip():
        text_segments.append(base_text)
    text_segments.extend(file_blocks)

    if not image_atts:
        return "\n\n".join(text_segments) if text_segments else base_text

    if not allow_images:
        for att in image_atts:
            name = str(att.get("name") or "image")
            text_segments.append(f"[Attached image: {name}]")
        return "\n\n".join(text_segments)

    parts_out: list[dict[str, Any]] = []
    if text_segments:
        parts_out.append({"type": "text", "text": "\n\n".join(text_segments)})
    for att in image_atts:
        parts_out.append({"type": "image_url", "image_url": {"url": att["data_url"]}})
    return parts_out


def _validate_optional_float(
    payload: dict[str, Any],
    key: str,
    *,
    low: float,
    high: float,
) -> float | None:
    if key not in payload or payload[key] is None:
        return None
    val = payload[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise RequestError(400, f"{key} must be a finite number or null")
    fval = float(val)
    if not low <= fval <= high:
        raise RequestError(400, f"{key} must be in [{low}, {high}]")
    return fval


def _validate_optional_int(
    payload: dict[str, Any],
    key: str,
    *,
    low: int,
    high: int | None = None,
) -> int | None:
    if key not in payload or payload[key] is None:
        return None
    val = payload[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise RequestError(400, f"{key} must be an integer or null")
    if val < low or (high is not None and val > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise RequestError(400, f"{key} must be {bound}")
    return val


def _partition_stored_messages(
    stored_messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split stored messages into leading `system`/`developer` messages and user-anchored turns."""
    leading_system: list[dict[str, Any]] = []
    turns: list[list[dict[str, Any]]] = []
    current_turn: list[dict[str, Any]] | None = None
    for msg in stored_messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            if not turns and current_turn is None:
                leading_system.append(msg)
            elif current_turn is not None:
                current_turn.append(msg)
            continue
        if role == "user":
            if current_turn is not None:
                turns.append(current_turn)
            current_turn = [msg]
        elif current_turn is not None and role in ("assistant", "tool"):
            current_turn.append(msg)
    if current_turn is not None:
        turns.append(current_turn)
    return leading_system, turns


def _truncate_messages_to_turn(
    stored_messages: list[dict[str, Any]],
    rewind_to_turn: int,
) -> list[dict[str, Any]]:
    """Validate `rewind_to_turn` against user-anchored turns and return truncated messages."""
    leading_system, turns = _partition_stored_messages(stored_messages)
    if rewind_to_turn < 0 or rewind_to_turn > len(turns):
        raise RequestError(400, f"rewind_to_turn must be in [0, {len(turns)}]")
    truncated: list[dict[str, Any]] = copy.deepcopy(leading_system)
    for turn in turns[:rewind_to_turn]:
        truncated.extend(copy.deepcopy(turn))
    return truncated


def _has_non_empty_content(content: Any) -> bool:
    """Return True when message content contains non-whitespace text or image parts."""
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict):
                if item.get("type") in ("image", "image_url", "input_image"):
                    return True
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    return True
    return False


def _is_valid_tool_call(tc: Any) -> bool:
    if not isinstance(tc, dict):
        return False
    fn = tc.get("function")
    return isinstance(fn, dict) and isinstance(fn.get("name"), str) and bool(fn["name"].strip())


def _is_completed_tool_msg(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "tool":
        return False
    details = msg.get("details")
    if isinstance(details, dict) and details.get("status") == "running":
        return False
    return True


def _match_tool_step(
    tool_calls: list[Any],
    tool_msgs: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair valid tool calls with matching completed `role: 'tool'` results, dropping dangling calls."""
    completed = [m for m in tool_msgs if _is_completed_tool_msg(m)]
    used: set[int] = set()
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for tc in tool_calls:
        if not _is_valid_tool_call(tc):
            continue
        tc_id = tc.get("id")
        tc_name = tc["function"]["name"]
        match_idx: int | None = None
        if isinstance(tc_id, str) and tc_id:
            for idx, tmsg in enumerate(completed):
                if idx not in used and tmsg.get("tool_call_id") == tc_id:
                    match_idx = idx
                    break
        else:
            for idx, tmsg in enumerate(completed):
                if idx in used or tmsg.get("tool_call_id"):
                    continue
                tname = tmsg.get("name")
                if not tname or tname == tc_name:
                    match_idx = idx
                    break
        if match_idx is not None:
            used.add(match_idx)
            matched.append((tc, completed[match_idx]))
    return matched


def _build_history_messages(
    stored_messages: list[dict[str, Any]],
    system_prompt: str | None,
    *,
    allow_images: bool = True,
) -> list[dict[str, Any]]:
    """Build clean OpenAI model-history messages from stored conversation messages."""
    history: list[dict[str, Any]] = []
    has_explicit_sys = isinstance(system_prompt, str) and bool(system_prompt)
    if has_explicit_sys:
        history.append({"role": "system", "content": system_prompt})

    leading_system, turns = _partition_stored_messages(stored_messages)
    if not has_explicit_sys:
        for msg in leading_system:
            content = msg.get("content")
            if isinstance(content, str) and content:
                history.append({"role": "system", "content": content})

    for turn in turns:
        user_msg = turn[0]
        user_content = user_msg.get("content")
        raw_atts = user_msg.get("attachments")
        user_atts = raw_atts if isinstance(raw_atts, list) else []
        if not _has_non_empty_content(user_content) and not user_atts:
            continue

        body = turn[1:]
        final_assistant: dict[str, Any] | None = None
        for msg in reversed(body):
            if msg.get("role") == "assistant" and not msg.get("tool_calls"):
                final_assistant = msg
                break

        if final_assistant is not None:
            turn_state = final_assistant.get("state")
            if turn_state == "waiting":
                continue
        else:
            turn_state = "interrupted"

        model_user_content = _build_user_model_content(
            user_content,
            user_atts,
            allow_images=allow_images,
        )
        history.append({"role": "user", "content": model_user_content})

        idx = 0
        n_body = len(body)
        while idx < n_body:
            msg = body[idx]
            role = msg.get("role")
            tcalls = msg.get("tool_calls")
            if role == "assistant" and isinstance(tcalls, list) and tcalls:
                j = idx + 1
                following_tools: list[dict[str, Any]] = []
                while j < n_body and body[j].get("role") == "tool":
                    following_tools.append(body[j])
                    j += 1
                matched = _match_tool_step(tcalls, following_tools)
                if matched:
                    out_m: dict[str, Any] = {
                        "role": "assistant",
                        "content": copy.deepcopy(msg["content"]) if msg.get("content") is not None else "",
                        "tool_calls": [copy.deepcopy(tc) for tc, _ in matched],
                    }
                    rc = msg.get("reasoning_content") or msg.get("reasoning")
                    if isinstance(rc, str) and rc:
                        out_m["reasoning_content"] = rc
                    history.append(out_m)
                    for _, tmsg in matched:
                        out_t: dict[str, Any] = {
                            "role": "tool",
                            "content": tmsg.get("content") if isinstance(tmsg.get("content"), str) else "",
                        }
                        if tmsg.get("tool_call_id"):
                            out_t["tool_call_id"] = tmsg["tool_call_id"]
                        if tmsg.get("name"):
                            out_t["name"] = tmsg["name"]
                        history.append(out_t)
                idx = j
                continue
            idx += 1

        raw_final = final_assistant.get("content") if final_assistant is not None else None
        if _has_non_empty_content(raw_final):
            final_content: Any = copy.deepcopy(raw_final)
        elif turn_state in (None, "", "complete"):
            final_content = raw_final if isinstance(raw_final, str) else ""
        else:
            final_content = _TURN_STATE_PLACEHOLDERS.get(
                str(turn_state),
                "[Response interrupted before completion.]",
            )

        final_out: dict[str, Any] = {
            "role": "assistant",
            "content": final_content,
        }
        if final_assistant is not None:
            rc = final_assistant.get("reasoning_content") or final_assistant.get("reasoning")
            if isinstance(rc, str) and rc:
                final_out["reasoning_content"] = rc
        history.append(final_out)

    return history


def _steps_to_stored_messages(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize multi-round tool steps into canonical `conversations.py` / `lib/sse.js` messages."""
    out: list[dict[str, Any]] = []
    for step in steps:
        tool_calls = step.get("tool_calls") or []
        if not tool_calls:
            continue
        step_msg: dict[str, Any] = {
            "role": "assistant",
            "content": step.get("content") if step.get("content") else None,
            "tool_calls": copy.deepcopy(tool_calls),
        }
        if step.get("reasoning"):
            step_msg["reasoning"] = step["reasoning"]
        out.append(step_msg)

        for res in step.get("results") or ():
            if res.get("status") == "running":
                continue
            det: dict[str, Any] = {}
            raw_det = res.get("details")
            if isinstance(raw_det, dict):
                det.update(copy.deepcopy(raw_det))
            det["ok"] = bool(res.get("ok", True))
            if res.get("error"):
                det["error"] = str(res["error"])
            out.append({
                "role": "tool",
                "tool_call_id": str(res.get("call_id") or ""),
                "name": str(res.get("name") or ""),
                "content": res.get("content") if isinstance(res.get("content"), str) else "",
                "details": det,
            })
    return out


def _build_turn_stored_messages(
    prompt: str,
    steps: list[dict[str, Any]],
    answer: str,
    final_reasoning: str,
    usage: dict[str, Any] | None,
    state: str,
    error: str | None,
    attachments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build canonical OpenAI-compatible stored messages for one agent turn."""
    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
    if attachments:
        user_msg["attachments"] = copy.deepcopy(attachments)
    messages: list[dict[str, Any]] = [user_msg]
    messages.extend(_steps_to_stored_messages(steps))
    final_msg: dict[str, Any] = {
        "role": "assistant",
        "content": answer,
        "state": state,
    }
    if final_reasoning:
        final_msg["reasoning"] = final_reasoning
    if usage is not None:
        final_msg["usage"] = copy.deepcopy(usage)
    if error:
        final_msg["error"] = error
    messages.append(final_msg)
    return messages


def _format_usage(
    raw_usage: dict[str, Any] | None,
    *,
    started_mono: float,
    first_token_mono: float | None,
    round_first_mono: float | None,
    round_last_mono: float | None,
    engine_tps: float | None,
) -> dict[str, Any] | None:
    """Enrich OpenAI usage dict with cached_tokens, TTFT, total latency, and decode tok/s."""
    if not isinstance(raw_usage, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = raw_usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
    for details_key in ("prompt_tokens_details", "completion_tokens_details"):
        det = raw_usage.get(details_key)
        if isinstance(det, dict):
            out[details_key] = copy.deepcopy(det)

    prompt_toks = out.get("prompt_tokens")
    cached = (out.get("prompt_tokens_details") or {}).get("cached_tokens")
    if (
        isinstance(cached, int)
        and not isinstance(cached, bool)
        and cached > 0
        and (prompt_toks is None or cached <= prompt_toks)
    ):
        out["cached_tokens"] = cached

    now_mono = time.monotonic()
    if first_token_mono is not None:
        out["ttft_ms"] = max(0, int(round((first_token_mono - started_mono) * 1000.0)))
    out["total_ms"] = max(0, int(round((now_mono - started_mono) * 1000.0)))

    comp_toks = out.get("completion_tokens")
    tps: float | None = None
    if isinstance(engine_tps, (int, float)) and not isinstance(engine_tps, bool) and math.isfinite(engine_tps) and engine_tps > 0:
        tps = round(float(engine_tps), 1)
    elif (
        isinstance(comp_toks, int)
        and comp_toks > 1
        and round_first_mono is not None
        and round_last_mono is not None
    ):
        interval = round_last_mono - round_first_mono
        if interval >= 0.05:
            cand = (comp_toks - 1) / interval
            if math.isfinite(cand) and cand > 0:
                tps = round(cand, 1)
    if tps is not None:
        out["tps"] = tps
    return out if out else None


class AgentRun:
    """Thread-safe state, bounded event ring, and subscriber coordination for one run."""

    def __init__(
        self,
        *,
        conversation_id: str,
        model_id: str,
        prompt: str,
        attachments: list[dict[str, Any]] | None = None,
        max_event_ring: int = MAX_EVENT_RING,
    ) -> None:
        self.run_id = f"run_{secrets.token_hex(12)}"
        self.conversation_id = conversation_id
        self.model_id = model_id
        self.prompt = prompt
        self.attachments: list[dict[str, Any]] = copy.deepcopy(attachments) if attachments else []
        self.started_at = round(time.time(), 3)
        self.started_mono = time.monotonic()
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._status = "running"
        self._finish_reason: str | None = None
        self._error: str | None = None
        self._finished_at: float | None = None
        self._finished_mono: float | None = None
        self._round = 0
        self._round_reasonings: list[str] = []
        self._cur_round_reasoning = ""
        self._pending_reasoning_sep = False
        self._answer = ""
        self._steps: list[dict[str, Any]] = []
        self._usage: dict[str, Any] | None = None

        self._next_seq = 0
        self._events: deque[tuple[int, str, dict[str, Any]]] = deque(maxlen=max(8, int(max_event_ring)))
        self._terminal_event: tuple[int, str, dict[str, Any]] | None = None
        self._subscribers = 0
        self._compacted = False

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def seq(self) -> int:
        with self._lock:
            return self._next_seq

    @property
    def event_buffer_len(self) -> int:
        with self._lock:
            return len(self._events)

    def _combined_reasoning_locked(self) -> str:
        parts = [p for p in self._round_reasonings if p]
        if self._cur_round_reasoning:
            parts.append(self._cur_round_reasoning)
        return "\n\n".join(parts)

    def _snapshot_locked(self) -> dict[str, Any]:
        end_mono = self._finished_mono if self._finished_mono is not None else time.monotonic()
        return {
            "run_id": self.run_id,
            "conversation_id": self.conversation_id,
            "model_id": self.model_id,
            "status": self._status,
            "seq": self._next_seq,
            "round": self._round,
            "prompt": self.prompt,
            "attachments": copy.deepcopy(self.attachments),
            "reasoning": self._combined_reasoning_locked(),
            "final_reasoning": self._cur_round_reasoning,
            "answer": self._answer,
            "steps": copy.deepcopy(self._steps),
            "usage": copy.deepcopy(self._usage),
            "finish_reason": self._finish_reason,
            "error": self._error,
            "started_at": self.started_at,
            "finished_at": self._finished_at,
            "elapsed_ms": max(0, int(round((end_mono - self.started_mono) * 1000.0))),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def persistence_parts(self) -> tuple[list[dict[str, Any]], str, str, dict[str, Any] | None]:
        """Return consistent `(steps, answer, final_reasoning, usage)` copies for SQLite writes."""
        with self._lock:
            return (
                copy.deepcopy(self._steps),
                self._answer,
                self._cur_round_reasoning,
                copy.deepcopy(self._usage),
            )

    def _append_event_locked(self, event_type: str, data: dict[str, Any], *, is_terminal: bool = False) -> int:
        self._next_seq += 1
        seq = self._next_seq
        ev = (seq, event_type, data)
        self._events.append(ev)
        if is_terminal:
            self._terminal_event = ev
        return seq

    def _compact_locked(self) -> None:
        self._events.clear()
        self._compacted = True

    def emit_started(self) -> int:
        with self._cond:
            seq = self._append_event_locked(
                "run_started",
                {
                    "run_id": self.run_id,
                    "conversation_id": self.conversation_id,
                    "model_id": self.model_id,
                    "started_at": self.started_at,
                },
            )
            self._cond.notify_all()
            return seq

    def add_delta(self, round_idx: int, channel: str, text: str) -> int:
        with self._cond:
            self._round = round_idx
            if channel == "reasoning":
                if self._pending_reasoning_sep and self._cur_round_reasoning:
                    self._cur_round_reasoning += "\n\n"
                self._pending_reasoning_sep = False
                self._cur_round_reasoning += text
            else:
                self._answer += text
            seq = self._append_event_locked(
                "delta",
                {"round": round_idx, "channel": channel, "text": text},
            )
            self._cond.notify_all()
            return seq

    def begin_tool_step(
        self,
        round_idx: int,
        round_content: str,
        round_reasoning: str,
        calls: list[dict[str, Any]],
        *,
        round_elapsed_ms: int | None = None,
    ) -> int:
        with self._cond:
            self._round = round_idx
            if round_reasoning:
                self._round_reasonings.append(round_reasoning)
            self._cur_round_reasoning = ""
            self._pending_reasoning_sep = False
            self._answer = ""
            step_index = len(self._steps)
            step_started_at = round(time.time(), 3)
            step: dict[str, Any] = {
                "round": round_idx,
                "step_index": step_index,
                "started_at": step_started_at,
                "content": round_content,
                "reasoning": round_reasoning,
                "tool_calls": copy.deepcopy(calls),
                "results": [
                    {
                        "call_id": c["id"],
                        "name": c["function"]["name"],
                        "arguments": c["function"]["arguments"],
                        "status": "running",
                        "ok": True,
                        "content": "",
                        "error": None,
                        "details": None,
                    }
                    for c in calls
                ],
            }
            if round_elapsed_ms is not None:
                step["round_elapsed_ms"] = max(0, int(round_elapsed_ms))
            self._steps.append(step)
            for c in calls:
                self._append_event_locked(
                    "tool_start",
                    {
                        "round": round_idx,
                        "step_index": step_index,
                        "started_at": step_started_at,
                        "call_id": c["id"],
                        "name": c["function"]["name"],
                        "arguments": c["function"]["arguments"],
                    },
                )
            self._cond.notify_all()
            return step_index

    def record_tool_result(
        self,
        round_idx: int,
        step_index: int,
        result_idx: int,
        result: dict[str, Any],
    ) -> None:
        with self._cond:
            finished_at = round(time.time(), 3)
            if 0 <= step_index < len(self._steps):
                results = self._steps[step_index]["results"]
                if 0 <= result_idx < len(results):
                    target = results[result_idx]
                    target["status"] = "done"
                    target["ok"] = bool(result.get("ok", False))
                    target["content"] = str(result.get("content", ""))
                    target["error"] = result.get("error")
                    target["details"] = copy.deepcopy(result.get("details"))
                    target["finished_at"] = finished_at
            self._append_event_locked(
                "tool_result",
                {
                    "round": round_idx,
                    "step_index": step_index,
                    "finished_at": finished_at,
                    "call_id": str(result.get("call_id") or ""),
                    "name": str(result.get("name") or ""),
                    "ok": bool(result.get("ok", False)),
                    "content": str(result.get("content", "")),
                    "error": result.get("error"),
                    "details": copy.deepcopy(result.get("details")),
                },
            )
            self._cond.notify_all()

    def record_usage(self, round_idx: int, usage: dict[str, Any]) -> None:
        with self._cond:
            self._usage = copy.deepcopy(usage)
            self._append_event_locked(
                "usage",
                {"round": round_idx, "usage": copy.deepcopy(usage)},
            )
            self._cond.notify_all()

    def reset_round_buffers(self, round_idx: int, _round_reasoning: str = "") -> None:
        """Clear partial answer buffer and mark reasoning separator before a recovery synthesis pass."""
        with self._lock:
            self._round = round_idx
            self._pending_reasoning_sep = bool(self._cur_round_reasoning)
            self._answer = ""

    def finalize_running_tools(self, reason: str) -> None:
        """Mark any still-running tool placeholders as terminated before persisting cancellation/error."""
        with self._lock:
            for step in self._steps:
                for res in step.get("results") or ():
                    if res.get("status") == "running":
                        res["status"] = "done"
                        res["ok"] = False
                        res["error"] = reason
                        if not res.get("content"):
                            res["content"] = f"{res.get('name', 'tool')} failed: {reason}"

    def finish(
        self,
        status: str,
        *,
        finish_reason: str | None,
        error: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        with self._cond:
            if self._status in TERMINAL_STATUSES:
                return
            self._status = status
            self._finish_reason = finish_reason
            self._error = error
            self._finished_at = round(time.time(), 3)
            self._finished_mono = time.monotonic()
            if usage is not None:
                self._usage = copy.deepcopy(usage)

            term_event_name = (
                "done"
                if status in ("completed", "length")
                else ("cancelled" if status == "cancelled" else "error")
            )
            payload = {
                "run_id": self.run_id,
                "status": status,
                "finish_reason": finish_reason,
                "error": error,
                "conversation_id": self.conversation_id,
                "usage": copy.deepcopy(self._usage),
            }
            self._append_event_locked(term_event_name, payload, is_terminal=True)
            if self._subscribers == 0:
                self._compact_locked()
            self._cond.notify_all()
        self.done_event.set()

    def attach_subscriber(self, after: int) -> tuple[list[tuple[int, str, dict[str, Any]]], int, bool]:
        """Register an SSE subscriber and return `(initial_events, cursor_seq, is_done)` atomically."""
        with self._cond:
            self._subscribers += 1
            cur_seq = self._next_seq
            is_terminal = self._status in TERMINAL_STATUSES

            if is_terminal and after >= cur_seq:
                return [], cur_seq, True

            ring = self._events
            oldest_seq = ring[0][0] if ring else None

            if after == 0:
                need_snapshot = cur_seq > 1 or is_terminal
            elif after == cur_seq:
                need_snapshot = False
            elif oldest_seq is not None and (oldest_seq - 1) <= after < cur_seq:
                need_snapshot = False
            else:
                need_snapshot = True

            if need_snapshot:
                snap = self._snapshot_locked()
                initial: list[tuple[int, str, dict[str, Any]]] = [(cur_seq, "snapshot", snap)]
                if is_terminal and self._terminal_event is not None:
                    initial.append(self._terminal_event)
                return initial, cur_seq, is_terminal

            replayed = [ev for ev in ring if ev[0] > after]
            return replayed, cur_seq, is_terminal

    def wait_events(self, cursor: int, timeout: float) -> tuple[list[tuple[int, str, dict[str, Any]]], int, bool]:
        """Block until events with `seq > cursor` arrive, the run finishes, or `timeout` expires."""
        with self._cond:
            if self._next_seq <= cursor and self._status not in TERMINAL_STATUSES:
                self._cond.wait(timeout=timeout)
            cur_seq = self._next_seq
            is_terminal = self._status in TERMINAL_STATUSES
            if cur_seq <= cursor:
                return [], cursor, is_terminal

            ring = self._events
            oldest_seq = ring[0][0] if ring else None
            if oldest_seq is not None and (oldest_seq - 1) <= cursor:
                events = [ev for ev in ring if ev[0] > cursor]
                return events, cur_seq, is_terminal

            snap = self._snapshot_locked()
            out: list[tuple[int, str, dict[str, Any]]] = [(cur_seq, "snapshot", snap)]
            if is_terminal and self._terminal_event is not None:
                out.append(self._terminal_event)
            return out, cur_seq, is_terminal

    def detach_subscriber(self) -> None:
        """Unregister an SSE subscriber without cancelling the run; compact if finished."""
        with self._cond:
            self._subscribers = max(0, self._subscribers - 1)
            if self._subscribers == 0 and self._status in TERMINAL_STATUSES:
                self._compact_locked()


class RunManager:
    """Single-active-run coordinator managing background multi-round inference and SSE replay."""

    def __init__(
        self,
        *,
        max_event_ring: int = MAX_EVENT_RING,
        max_finished_runs: int = MAX_FINISHED_RUNS,
        keepalive_interval: float = SSE_KEEPALIVE_INTERVAL,
        poll_interval: float = SSE_POLL_INTERVAL,
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        self._max_event_ring = max(8, int(max_event_ring))
        self._max_finished_runs = max(1, int(max_finished_runs))
        self.keepalive_interval = max(0.0, float(keepalive_interval))
        self.poll_interval = max(0.01, float(poll_interval))
        self._max_tool_rounds = max(0, int(max_tool_rounds))

        self._lock = threading.Lock()
        self._active_run: AgentRun | None = None
        self._active_thread: threading.Thread | None = None
        self._runs: dict[str, AgentRun] = {}
        self._finished_order: deque[str] = deque()
        self._closed = False

    def has_active_run(self) -> bool:
        with self._lock:
            return self._active_run is not None

    def active_run_id_for(self, conversation_id: str) -> str | None:
        with self._lock:
            run = self._active_run
            if run is not None and run.conversation_id == conversation_id:
                return run.run_id
            return None

    def active_run_snapshot_for(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            run = self._active_run
            if run is None or run.conversation_id != conversation_id:
                return None
        return run.snapshot()

    def get_run(self, run_id: str) -> AgentRun | None:
        rid = validate_run_id(run_id)
        with self._lock:
            return self._runs.get(rid)

    def get_run_snapshot(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise RequestError(404, f"run not found: {run_id}")
        return run.snapshot()

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        """Explicitly cancel an active run (idempotent if already finished)."""
        run = self.get_run(run_id)
        if run is None:
            raise RequestError(404, f"run not found: {run_id}")
        cur = run.status
        if cur in TERMINAL_STATUSES:
            return {"run_id": run.run_id, "status": cur, "cancelled": cur == "cancelled"}
        run.cancel_event.set()
        run.done_event.wait(timeout=0.05)
        after_status = run.status
        reported_status = "cancelling" if after_status == "running" else after_status
        return {
            "run_id": run.run_id,
            "status": reported_status,
            "cancelled": reported_status in ("cancelling", "cancelled"),
        }

    def close(self, timeout: float = 5.0) -> None:
        """Cancel any active run and join its worker thread cleanly on server shutdown."""
        with self._lock:
            self._closed = True
            run = self._active_run
            thread = self._active_thread
        if run is not None:
            run.cancel_event.set()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _validate_start_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise RequestError(400, "request body must be a JSON object")
        unknown = sorted(set(payload) - _RUN_REQUEST_KEYS)
        if unknown:
            raise RequestError(400, f"unknown run field(s): {', '.join(unknown)}")

        attachments = _validate_attachments(payload.get("attachments"))

        raw_prompt = payload.get("prompt")
        if raw_prompt is None:
            if not attachments:
                raise RequestError(400, "prompt must be a non-empty string")
            prompt = ""
        elif not isinstance(raw_prompt, str):
            raise RequestError(400, "prompt must be a string")
        else:
            prompt = raw_prompt.strip()
            if not prompt and not attachments:
                raise RequestError(400, "prompt must be a non-empty string")
            if len(prompt) > MAX_PROMPT_CHARS:
                raise RequestError(413, f"prompt exceeds {MAX_PROMPT_CHARS} characters")

        req_model = payload.get("model")
        if req_model is not None and (not isinstance(req_model, str) or not req_model.strip()):
            raise RequestError(400, "model must be a non-empty string or null")
        req_model = req_model.strip() if isinstance(req_model, str) else None

        req_effort = payload.get("reasoning_effort")
        if req_effort is not None:
            if not isinstance(req_effort, str) or req_effort.strip().lower() not in EFFORTS:
                raise RequestError(400, f"reasoning_effort must be one of: {', '.join(EFFORTS)}")
            req_effort = req_effort.strip().lower()

        max_tokens = _validate_optional_int(payload, "max_tokens", low=1)

        has_sys = "system_prompt" in payload
        req_sys = payload.get("system_prompt")
        if has_sys and req_sys is not None:
            if not isinstance(req_sys, str):
                raise RequestError(400, "system_prompt must be a string or null")
            if len(req_sys) > MAX_SYSTEM_PROMPT_CHARS:
                raise RequestError(400, f"system_prompt exceeds {MAX_SYSTEM_PROMPT_CHARS} characters")

        raw_te = payload.get("tools_enabled") if "tools_enabled" in payload else None
        raw_ut = payload.get("use_tools") if "use_tools" in payload else None
        if raw_te is not None and type(raw_te) is not bool:
            raise RequestError(400, "tools_enabled must be a boolean or null")
        if raw_ut is not None and type(raw_ut) is not bool:
            raise RequestError(400, "use_tools must be a boolean or null")
        if raw_te is not None and raw_ut is not None and raw_te != raw_ut:
            raise RequestError(400, "tools_enabled and use_tools disagree")
        req_tools_enabled = raw_te if raw_te is not None else raw_ut

        has_explicit_tools = "tools" in payload and payload["tools"] is not None
        validated_tools: list[dict[str, Any]] | None = None
        if has_explicit_tools:
            validated_tools, _ = request_tools({"tools": payload["tools"]})

        raw_ec = payload.get("enabled_connectors") if "enabled_connectors" in payload else None
        enabled_connectors: list[str] | None = None
        if raw_ec is not None:
            if not isinstance(raw_ec, list):
                raise RequestError(400, "enabled_connectors must be an array of connector names or null")
            normalized_ec: list[str] = []
            for idx, item in enumerate(raw_ec):
                if not isinstance(item, str):
                    raise RequestError(400, f"enabled_connectors[{idx}] must be a string")
                key = item.strip().lower()
                if key == "files":
                    key = "folders"
                if key not in _VALID_CONNECTORS:
                    raise RequestError(400, f"enabled_connectors[{idx}] must be one of: web, mail, folders")
                if key not in normalized_ec:
                    normalized_ec.append(key)
            enabled_connectors = normalized_ec

        rewind_to_turn = _validate_optional_int(payload, "rewind_to_turn", low=0)

        sampling: dict[str, Any] = {}
        temp = _validate_optional_float(payload, "temperature", low=0.0, high=2.0)
        if temp is not None:
            sampling["temperature"] = temp
        top_p = _validate_optional_float(payload, "top_p", low=0.0, high=1.0)
        if top_p is not None:
            sampling["top_p"] = top_p
        top_k = _validate_optional_int(payload, "top_k", low=0)
        if top_k is not None:
            sampling["top_k"] = top_k
        min_p = _validate_optional_float(payload, "min_p", low=0.0, high=1.0)
        if min_p is not None:
            sampling["min_p"] = min_p
        seed = _validate_optional_int(payload, "seed", low=-(1 << 63), high=(1 << 64) - 1)
        if seed is not None:
            sampling["seed"] = seed

        return {
            "prompt": prompt,
            "attachments": attachments,
            "model": req_model,
            "reasoning_effort": req_effort,
            "max_tokens": max_tokens,
            "has_system_prompt": has_sys,
            "system_prompt": req_sys,
            "tools_enabled": req_tools_enabled,
            "has_explicit_tools": has_explicit_tools,
            "tools": validated_tools,
            "enabled_connectors": enabled_connectors,
            "rewind_to_turn": rewind_to_turn,
            "sampling": sampling,
        }

    def _build_round_request(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        effort: str | None,
        max_tokens: int | None,
        sampling: dict[str, Any],
        tools: list[dict[str, Any]],
        loopback: bool,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "_endpoint": "chat",
            "_remote_image_client": not loopback,
        }
        if effort:
            req["reasoning_effort"] = effort
        if max_tokens is not None:
            req["max_tokens"] = max_tokens
        req.update(sampling)
        if tools:
            req["tools"] = tools
            req["tool_choice"] = "auto"
        return req

    def start_run(
        self,
        *,
        conversation_id: str,
        payload: dict[str, Any],
        state: Any,
        model_id: str,
        model_ids: tuple[str, ...],
        has_origin: bool,
        loopback: bool,
        get_semaphore: Callable[[], threading.BoundedSemaphore],
        conversation_store: Any,
        tool_executor: Any,
        get_tool_semaphore: Callable[[], threading.BoundedSemaphore],
        connector_manager: Any = None,
        describe_tools_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Validate, preflight round 0, persist user turn, and spawn the background run worker."""
        cid = _validate_id(conversation_id)
        parsed = self._validate_start_payload(payload)
        conv = conversation_store.get_conversation(cid)
        if parsed["rewind_to_turn"] is not None:
            _truncate_messages_to_turn(conv.get("messages") or [], parsed["rewind_to_turn"])

        if state.phase == "unloaded":
            raise RequestError(503, "no model loaded", "model_unloaded")
        if state.phase == "error":
            raise RequestError(503, state.error or "model failed to load", "server_error")

        has_image_attachments = any(a["kind"] == "image" for a in parsed["attachments"])
        if has_image_attachments and state.is_ready and state.engine is not None and not engine_vision_supported(state.engine):
            raise RequestError(400, "active model does not support image attachments", "vision_not_supported")

        resolved_model_id = parsed["model"] or model_id
        if resolved_model_id not in model_ids:
            if has_origin:
                raise RequestError(409, "the served model has changed", "model_changed")
            resolved_model_id = model_id

        conv_effort = conv.get("reasoning_effort")
        eff_effort = parsed["reasoning_effort"]
        if eff_effort is None and isinstance(conv_effort, str) and conv_effort.strip().lower() in EFFORTS:
            eff_effort = conv_effort.strip().lower()

        eff_sys = parsed["system_prompt"] if parsed["has_system_prompt"] else conv.get("system_prompt")
        req_connectors = parsed["enabled_connectors"]
        if parsed["tools_enabled"] is not None:
            eff_tools_enabled = bool(parsed["tools_enabled"])
        elif req_connectors is not None:
            eff_tools_enabled = bool(req_connectors)
        else:
            eff_tools_enabled = bool(conv.get("tools_enabled", True))

        if not eff_tools_enabled:
            eff_tools: list[dict[str, Any]] = []
        elif parsed["has_explicit_tools"]:
            eff_tools = list(parsed["tools"] or [])
        else:
            desc = describe_tools_fn() if callable(describe_tools_fn) else tool_executor.describe()
            desc_dict = desc if isinstance(desc, dict) else {}
            if req_connectors is not None:
                allowed_conns = set(req_connectors)
                raw_entries = desc_dict.get("tools")
                if isinstance(raw_entries, list):
                    eff_tools = [
                        entry["schema"]
                        for entry in raw_entries
                        if isinstance(entry, dict)
                        and entry.get("available")
                        and entry.get("connector", "web") in allowed_conns
                        and isinstance(entry.get("schema"), dict)
                    ]
                else:
                    raw_oai = desc_dict.get("openai_tools")
                    eff_tools = list(raw_oai) if ("web" in allowed_conns and isinstance(raw_oai, list)) else []
            else:
                raw_tools = desc_dict.get("openai_tools")
                eff_tools = list(raw_tools) if isinstance(raw_tools, list) else []
        allowed_tool_names: frozenset[str] = frozenset(
            str(t["function"]["name"])
            for t in eff_tools
            if isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and isinstance(t["function"].get("name"), str)
            and t["function"]["name"]
        )

        # Atomically check server readiness, single active run, and acquire generation semaphore.
        sem: threading.BoundedSemaphore | None = None
        eng: Any = None
        run: AgentRun | None = None
        req_begun = False

        with self._lock:
            if self._closed:
                raise RequestError(503, "server is shutting down", "server_error")
            if self._active_run is not None:
                raise RequestError(409, "another run is already active", "run_active")
            if state.phase == "unloaded":
                raise RequestError(503, "no model loaded", "model_unloaded")
            if state.phase == "error":
                raise RequestError(503, state.error or "model failed to load", "server_error")
            if state.phase in TRANSITION_PHASES or not state.is_ready or state.engine is None:
                raise RequestError(409, "model transition in progress", "server_overloaded")
            if state.active_requests > 0:
                raise RequestError(409, "model is busy", "server_overloaded")

            sem = get_semaphore()
            if not sem.acquire(blocking=False):
                raise RequestError(409, "model is busy", "server_overloaded")

            if state.phase == "unloaded":
                sem.release()
                raise RequestError(503, "no model loaded", "model_unloaded")
            if state.phase in TRANSITION_PHASES or not state.is_ready or state.engine is None or state.active_requests > 0:
                sem.release()
                raise RequestError(409, "model is busy", "server_overloaded")
            if has_image_attachments and not engine_vision_supported(state.engine):
                sem.release()
                raise RequestError(400, "active model does not support image attachments", "vision_not_supported")

            eng = state.engine
            run = AgentRun(
                conversation_id=cid,
                model_id=resolved_model_id,
                prompt=parsed["prompt"],
                attachments=parsed["attachments"],
                max_event_ring=self._max_event_ring,
            )
            self._active_run = run
            self._runs[run.run_id] = run
            state.begin_request()
            req_begun = True

        # Preflight round 0, persist user turn, and spawn worker (roll back cleanly on any error).
        try:
            # Re-read under active-run exclusivity so message truncation is race-free and atomic.
            conv = conversation_store.get_conversation(cid)
            stored_messages = conv.get("messages") or []
            if parsed["rewind_to_turn"] is not None:
                prefix_messages = _truncate_messages_to_turn(stored_messages, parsed["rewind_to_turn"])
            else:
                prefix_messages = copy.deepcopy(stored_messages)
            allow_images = engine_vision_supported(eng)
            base_history = _build_history_messages(prefix_messages, eff_sys, allow_images=allow_images)
            turn_user_content = _build_user_model_content(
                parsed["prompt"],
                parsed["attachments"],
                allow_images=allow_images,
            )
            round0_msgs = [*base_history, {"role": "user", "content": turn_user_content}]
            round_tools = eff_tools if self._max_tool_rounds > 0 else []
            round0_req = self._build_round_request(
                model_id=resolved_model_id,
                messages=round0_msgs,
                effort=eff_effort,
                max_tokens=parsed["max_tokens"],
                sampling=parsed["sampling"],
                tools=round_tools,
                loopback=loopback,
            )
            round0_job = eng.prepare(round0_req)

            init_messages = prefix_messages + _build_turn_stored_messages(
                parsed["prompt"],
                [],
                "",
                "",
                None,
                "waiting",
                None,
                attachments=parsed["attachments"],
            )
            start_patch: dict[str, Any] = {
                "model_id": resolved_model_id,
                "messages": init_messages,
            }
            if parsed["reasoning_effort"] is not None:
                start_patch["reasoning_effort"] = parsed["reasoning_effort"]
            if parsed["has_system_prompt"]:
                start_patch["system_prompt"] = parsed["system_prompt"]
            if parsed["tools_enabled"] is not None:
                start_patch["tools_enabled"] = parsed["tools_enabled"]
            conversation_store.update_conversation(cid, start_patch)

            run.emit_started()
            initial_snap = run.snapshot()

            worker = threading.Thread(
                target=self._run_worker,
                kwargs={
                    "run": run,
                    "eng": eng,
                    "state": state,
                    "sem": sem,
                    "round0_job": round0_job,
                    "prefix_messages": prefix_messages,
                    "base_history": base_history,
                    "turn_user_content": turn_user_content,
                    "effort": eff_effort,
                    "max_tokens": parsed["max_tokens"],
                    "sampling": parsed["sampling"],
                    "tools": round_tools,
                    "loopback": loopback,
                    "conversation_store": conversation_store,
                    "tool_executor": tool_executor,
                    "connector_manager": connector_manager,
                    "allowed_tool_names": allowed_tool_names,
                    "get_tool_semaphore": get_tool_semaphore,
                },
                name=f"lamq6-run-{run.run_id[-8:]}",
                daemon=True,
            )
            with self._lock:
                self._active_thread = worker
            worker.start()
            return initial_snap
        except BaseException:
            if req_begun:
                state.end_request(served=False)
            if sem is not None:
                sem.release()
            with self._lock:
                if self._active_run is run:
                    self._active_run = None
                    self._active_thread = None
                if run is not None:
                    self._runs.pop(run.run_id, None)
            raise

    def _persist_run_state(
        self,
        conversation_store: Any,
        conversation_id: str,
        prefix_messages: list[dict[str, Any]],
        run: AgentRun,
        *,
        state_label: str,
        error: str | None = None,
    ) -> None:
        """Persist current run progress to SQLite without overwriting concurrent title edits."""
        steps, answer, final_reasoning, usage = run.persistence_parts()
        msgs = prefix_messages + _build_turn_stored_messages(
            run.prompt,
            steps,
            answer,
            final_reasoning,
            usage,
            state_label,
            error,
            attachments=run.attachments,
        )
        try:
            conversation_store.update_conversation(conversation_id, {"messages": msgs})
        except RequestError as exc:
            if exc.status != 404:
                server_log(f"run {run.run_id} persistence warning: {exc.message}")
        except Exception as exc:
            server_log(f"run {run.run_id} persistence error: {exc}")

    def _execute_round_tools(
        self,
        *,
        run: AgentRun,
        round_idx: int,
        step_index: int,
        calls: list[dict[str, Any]],
        tool_executor: Any,
        connector_manager: Any = None,
        allowed_tool_names: frozenset[str] | None = None,
        get_tool_semaphore: Callable[[], threading.BoundedSemaphore],
    ) -> list[dict[str, Any]]:
        """Execute a round's tool calls with bounded parallelism and cooperative cancellation."""
        tool_sem = get_tool_semaphore()

        def _exec_one(idx: int, call: dict[str, Any]) -> dict[str, Any]:
            call_id = call["id"]
            name = call["function"]["name"]
            args_str = call["function"]["arguments"]
            acquired = False
            try:
                if allowed_tool_names is not None and name not in allowed_tool_names:
                    raw_res: Any = {
                        "call_id": call_id,
                        "name": name,
                        "ok": False,
                        "content": f"{name} failed: tool is not enabled for this run",
                        "error": "tool is not enabled for this run",
                        "details": {},
                    }
                else:
                    while not run.cancel_event.is_set():
                        if tool_sem.acquire(timeout=0.05):
                            acquired = True
                            break
                    if not acquired:
                        raw_res = {
                            "call_id": call_id,
                            "name": name,
                            "ok": False,
                            "content": f"{name} failed: aborted",
                            "error": "aborted",
                            "details": {"aborted": True},
                        }
                    elif connector_manager is not None and connector_manager.has_tool(name):
                        raw_res = connector_manager.execute(
                            name,
                            args_str,
                            call_id=call_id,
                            cancel_event=run.cancel_event,
                        )
                    else:
                        raw_res = tool_executor.execute(
                            name,
                            args_str,
                            call_id=call_id,
                            cancel_event=run.cancel_event,
                        )
            except RequestError as exc:
                raw_res = {
                    "call_id": call_id,
                    "name": name,
                    "ok": False,
                    "content": f"{name} failed: {exc.message}",
                    "error": exc.message,
                    "details": {},
                }
            except Exception as exc:
                msg = str(exc) or "tool execution failed"
                raw_res = {
                    "call_id": call_id,
                    "name": name,
                    "ok": False,
                    "content": f"{name} failed: {msg}",
                    "error": msg,
                    "details": {},
                }
            finally:
                if acquired:
                    tool_sem.release()

            norm_res = {
                "call_id": call_id,
                "name": name,
                "ok": bool(raw_res.get("ok", False)) if isinstance(raw_res, dict) else False,
                "content": str(raw_res.get("content", "")) if isinstance(raw_res, dict) else "",
                "error": (
                    str(raw_res["error"])
                    if isinstance(raw_res, dict) and raw_res.get("error") is not None
                    else None
                ),
                "details": (
                    dict(raw_res["details"])
                    if isinstance(raw_res, dict) and isinstance(raw_res.get("details"), dict)
                    else {}
                ),
            }
            run.record_tool_result(round_idx, step_index, idx, norm_res)
            return norm_res

        if len(calls) == 1:
            return [_exec_one(0, calls[0])]

        raw_mc = getattr(tool_executor, "max_concurrent", None)
        if raw_mc is None:
            raw_mc = getattr(tool_executor, "_max_concurrent", 4)
        workers = min(len(calls), max(1, int(raw_mc or 4)))
        ordered: list[dict[str, Any] | None] = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lamq6-run-tool") as pool:
            futs = {pool.submit(_exec_one, idx, call): idx for idx, call in enumerate(calls)}
            for fut, idx in futs.items():
                ordered[idx] = fut.result()
        return [r for r in ordered if r is not None]

    def _run_worker(
        self,
        *,
        run: AgentRun,
        eng: Any,
        state: Any,
        sem: threading.BoundedSemaphore,
        round0_job: dict[str, Any],
        prefix_messages: list[dict[str, Any]],
        base_history: list[dict[str, Any]],
        turn_user_content: Any,
        effort: str | None,
        max_tokens: int | None,
        sampling: dict[str, Any],
        tools: list[dict[str, Any]],
        loopback: bool,
        conversation_store: Any,
        tool_executor: Any,
        connector_manager: Any = None,
        allowed_tool_names: frozenset[str] | None = None,
        get_tool_semaphore: Callable[[], threading.BoundedSemaphore],
    ) -> None:
        sem_held = True
        req_begun = True
        first_token_mono: list[float | None] = [None]
        round_oai_messages: list[dict[str, Any]] = []
        current_job: dict[str, Any] = round0_job

        try:
            max_total_rounds = self._max_tool_rounds + 2 if self._max_tool_rounds > 0 else 1
            for round_idx in range(max_total_rounds):
                round_started_mono = run.started_mono if round_idx == 0 else time.monotonic()
                if round_idx > 0:
                    if run.cancel_event.is_set():
                        raise ClientGone()
                    round_msgs = [*base_history, {"role": "user", "content": copy.deepcopy(turn_user_content)}, *round_oai_messages]
                    # Keep `tools` identical on every round so the KV prefix cache stays warm
                    # and output parsers still intercept any stray tool calls.
                    round_req = self._build_round_request(
                        model_id=run.model_id,
                        messages=round_msgs,
                        effort=effort,
                        max_tokens=max_tokens,
                        sampling=sampling,
                        tools=tools,
                        loopback=loopback,
                    )
                    current_job = eng.prepare(round_req)

                    while not sem.acquire(timeout=0.05):
                        if run.cancel_event.is_set():
                            raise ClientGone()
                    sem_held = True
                    state.begin_request()
                    req_begun = True

                served_round = False
                round_calls: list[dict[str, Any]] = []
                round_content_parts: list[str] = []
                round_reasoning_parts: list[str] = []
                round_first_mono: list[float | None] = [None]
                round_last_mono: list[float | None] = [None]

                def _emit(kind: str, item: Any, _r: int = round_idx) -> None:
                    now_m = time.monotonic()
                    if kind == "tool":
                        if isinstance(item, dict):
                            round_calls.append(item)
                        return
                    if not isinstance(item, str) or not item:
                        return
                    if first_token_mono[0] is None:
                        first_token_mono[0] = now_m
                    if round_first_mono[0] is None:
                        round_first_mono[0] = now_m
                    round_last_mono[0] = now_m
                    if kind == "reasoning":
                        round_reasoning_parts.append(item)
                        run.add_delta(_r, "reasoning", item)
                    else:
                        round_content_parts.append(item)
                        run.add_delta(_r, "content", item)

                try:
                    if run.cancel_event.is_set():
                        raise ClientGone()
                    raw_usage, finish = eng.run(current_job, _emit, run.cancel_event.is_set)
                    served_round = True
                finally:
                    eng_tps = getattr(eng, "last_generation_tps", None)
                    if req_begun:
                        state.end_request(served=served_round, tps=eng_tps)
                        req_begun = False
                    if sem_held:
                        sem.release()
                        sem_held = False
                    flush_fn = getattr(eng, "schedule_cache_flush", None)
                    if callable(flush_fn):
                        try:
                            flush_fn()
                        except Exception:
                            pass

                if run.cancel_event.is_set():
                    raise ClientGone()

                formatted_usage = _format_usage(
                    raw_usage,
                    started_mono=run.started_mono,
                    first_token_mono=first_token_mono[0],
                    round_first_mono=round_first_mono[0],
                    round_last_mono=round_last_mono[0],
                    engine_tps=eng_tps,
                )
                if formatted_usage is not None:
                    run.record_usage(round_idx, formatted_usage)

                normalized_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(round_calls):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = str(fn.get("name") or "").strip()
                    if not name:
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        args_str = raw_args
                    elif raw_args is None:
                        args_str = "{}"
                    else:
                        args_str = json.dumps(raw_args, ensure_ascii=False)
                    call_id = str(tc.get("id") or f"call_{round_idx}_{idx}")
                    normalized_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })

                round_content = "".join(round_content_parts)
                round_reasoning = "".join(round_reasoning_parts)
                is_recovery_pass = round_idx > self._max_tool_rounds

                if is_recovery_pass:
                    if round_content.strip():
                        term_status = "length" if finish == "length" else "completed"
                        msg_state = "limit" if finish == "length" else "complete"
                        self._persist_run_state(
                            conversation_store,
                            run.conversation_id,
                            prefix_messages,
                            run,
                            state_label=msg_state,
                        )
                        run.finish(term_status, finish_reason=finish, usage=formatted_usage)
                        return
                    self._persist_run_state(
                        conversation_store,
                        run.conversation_id,
                        prefix_messages,
                        run,
                        state_label="error",
                        error=_TOOL_LIMIT_EXHAUSTED_ERROR,
                    )
                    run.finish(
                        "error",
                        finish_reason="error",
                        error=_TOOL_LIMIT_EXHAUSTED_ERROR,
                        usage=formatted_usage,
                    )
                    return

                has_tool_calls = bool(normalized_calls) and (finish == "tool_calls" or not round_content.strip())
                if not has_tool_calls:
                    term_status = "length" if finish == "length" else "completed"
                    msg_state = (
                        "limit"
                        if finish == "length"
                        else ("complete" if round_content.strip() else "empty")
                    )
                    self._persist_run_state(
                        conversation_store,
                        run.conversation_id,
                        prefix_messages,
                        run,
                        state_label=msg_state,
                    )
                    run.finish(term_status, finish_reason=finish, usage=formatted_usage)
                    return

                if round_idx == self._max_tool_rounds:
                    # Stray tool call on the final synthesis round: reject without executing
                    # and run one recovery synthesis pass so raw XML never leaks into `answer`.
                    if self._max_tool_rounds == 0:
                        self._persist_run_state(
                            conversation_store,
                            run.conversation_id,
                            prefix_messages,
                            run,
                            state_label="error",
                            error=_TOOL_LIMIT_EXHAUSTED_ERROR,
                        )
                        run.finish(
                            "error",
                            finish_reason="error",
                            error=_TOOL_LIMIT_EXHAUSTED_ERROR,
                            usage=formatted_usage,
                        )
                        return
                    run.reset_round_buffers(round_idx, round_reasoning)
                    rejected_step_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": round_content or "",
                        "tool_calls": copy.deepcopy(normalized_calls),
                    }
                    if round_reasoning:
                        rejected_step_msg["reasoning_content"] = round_reasoning
                    round_oai_messages.append(rejected_step_msg)
                    for call in normalized_calls:
                        round_oai_messages.append({
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": call["function"]["name"],
                            "content": _TOOL_LIMIT_REJECT_CONTENT,
                        })
                    continue

                step_elapsed_ms = max(0, int(round((time.monotonic() - round_started_mono) * 1000.0)))
                step_index = run.begin_tool_step(
                    round_idx,
                    round_content,
                    round_reasoning,
                    normalized_calls,
                    round_elapsed_ms=step_elapsed_ms,
                )
                results = self._execute_round_tools(
                    run=run,
                    round_idx=round_idx,
                    step_index=step_index,
                    calls=normalized_calls,
                    tool_executor=tool_executor,
                    connector_manager=connector_manager,
                    allowed_tool_names=allowed_tool_names,
                    get_tool_semaphore=get_tool_semaphore,
                )

                if run.cancel_event.is_set():
                    raise ClientGone()

                assistant_step_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": round_content or "",
                    "tool_calls": copy.deepcopy(normalized_calls),
                }
                if round_reasoning:
                    assistant_step_msg["reasoning_content"] = round_reasoning
                round_oai_messages.append(assistant_step_msg)
                is_last_tool_round = round_idx == self._max_tool_rounds - 1
                for res_idx, res in enumerate(results):
                    tool_content = res["content"]
                    if is_last_tool_round and res_idx == len(results) - 1:
                        tool_content = f"{tool_content}{_TOOL_LIMIT_NOTICE}"
                    round_oai_messages.append({
                        "role": "tool",
                        "tool_call_id": res["call_id"],
                        "name": res["name"],
                        "content": tool_content,
                    })

                self._persist_run_state(
                    conversation_store,
                    run.conversation_id,
                    prefix_messages,
                    run,
                    state_label="waiting",
                )
        except ClientGone:
            run.finalize_running_tools("cancelled")
            self._persist_run_state(
                conversation_store,
                run.conversation_id,
                prefix_messages,
                run,
                state_label="cancelled",
            )
            run.finish("cancelled", finish_reason="cancelled")
        except RequestError as exc:
            run.finalize_running_tools(exc.message)
            self._persist_run_state(
                conversation_store,
                run.conversation_id,
                prefix_messages,
                run,
                state_label="error",
                error=exc.message,
            )
            run.finish("error", finish_reason="error", error=exc.message)
        except Exception as exc:
            traceback.print_exc()
            err_msg = str(exc) or "server error"
            run.finalize_running_tools(err_msg)
            self._persist_run_state(
                conversation_store,
                run.conversation_id,
                prefix_messages,
                run,
                state_label="error",
                error=err_msg,
            )
            run.finish("error", finish_reason="error", error=err_msg)
        finally:
            if req_begun:
                state.end_request(served=False)
            if sem_held:
                sem.release()
            if run.status not in TERMINAL_STATUSES:
                run.finish("error", finish_reason="error", error="run terminated unexpectedly")
            with self._lock:
                if self._active_run is run:
                    self._active_run = None
                    self._active_thread = None
                self._finished_order.append(run.run_id)
                while len(self._finished_order) > self._max_finished_runs:
                    old_id = self._finished_order.popleft()
                    if old_id != run.run_id:
                        self._runs.pop(old_id, None)


__all__ = [
    "AgentRun",
    "MAX_ATTACHMENTS_PER_TURN",
    "MAX_EVENT_RING",
    "MAX_FINISHED_RUNS",
    "MAX_PROMPT_CHARS",
    "MAX_TEXT_ATTACHMENT_BYTES",
    "MAX_TOOL_ROUNDS",
    "RunManager",
    "SSE_KEEPALIVE_INTERVAL",
    "SSE_POLL_INTERVAL",
    "TERMINAL_STATUSES",
    "engine_vision_supported",
    "validate_run_id",
]
