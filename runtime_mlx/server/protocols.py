"""HTTP request translators, response formatters, and protocol helpers for `lamq6 serve`."""

from __future__ import annotations

import ipaddress
import json
import math
import re
import sys
import time
import uuid
from typing import Any, Callable

EFFORTS = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")

_DIGITS_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")
REPEAT_GUARD_MIN_STREAK = 6
REPEAT_GUARD_MAX_RESULT_CHARS = 200


def server_log(msg: str) -> None:
    """Emit a timestamped log line via `runtime_mlx.server.log` when loaded (preserves mock patches)."""
    srv_mod = sys.modules.get("runtime_mlx.server")
    fn = getattr(srv_mod, "log", None)
    if callable(fn):
        fn(msg)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


class ClientGone(Exception):
    """The HTTP client disconnected."""


class RequestError(Exception):
    """Structured HTTP 4xx request validation error."""

    def __init__(self, status: int, message: str, etype: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.etype = status, message, etype


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _number(req, name, default, *, low, high=math.inf, integer=False):
    val = req.get(name)
    if val is None:
        return default
    valid_type = type(val) is int if integer else type(val) in (int, float)
    if not valid_type or not low <= val <= high or val == math.inf:
        raise RequestError(400, f"invalid {name}")
    return val


def _qwen4_effort(effort: Any) -> str:
    """Normalize an OpenAI/CLI reasoning_effort value to Qwen4's chat template choices (off, low, high, xhigh)."""
    if isinstance(effort, str):
        e = effort.strip().lower()
        if e in ("none", "off"):
            return "off"
        if e in ("minimal", "low"):
            return "low"
        if e in ("medium", "high"):
            return "high"
        if e in ("xhigh", "max"):
            return "xhigh"
        raise RequestError(400, "unknown reasoning_effort")
    if isinstance(effort, (int, float)):
        if effort <= 0:
            return "off"
        if effort < 0.5:
            return "low"
        if effort < 0.85:
            return "high"
        return "xhigh"
    return "high"


def request_tools(req: dict) -> tuple[list, set[str]]:
    """Select the tools shown to the model and the names accepted in its response."""
    if req.get("functions") is not None or req.get("function_call") is not None:
        raise RequestError(400, "use tools and tool_choice for function calls")
    tools = req.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise RequestError(400, "tools must be an array")
    tool_names: set[str] = set()
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool, dict) and tool.get("type") == "function" else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            raise RequestError(400, "each tool must declare a named function")
        tool_names.add(name)
    choice = req.get("tool_choice")
    if choice == "none":
        return [], set()
    if choice is not None and choice != "auto":
        raise RequestError(400, "supported tool_choice values are 'auto' and 'none'")
    return tools or [], tool_names


def tool_parameter_schemas(tools: Any) -> dict[str, dict[str, Any]]:
    """Extract `{function_name: parameters_schema}` mapping from validated OpenAI tool declarations."""
    schemas: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return schemas
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name and isinstance(params, dict):
            schemas[name] = params
    return schemas


def _image_source(part: dict[str, Any]) -> str:
    source = part.get("source")
    if isinstance(source, dict) and source.get("type") == "base64":
        mime, data = source.get("media_type"), source.get("data")
        if not isinstance(mime, str) or not mime.startswith("image/") or not isinstance(data, str):
            raise RequestError(400, "A base64 image requires an image media_type and data")
        return f"data:{mime};base64,{data}"
    url = source.get("url") if isinstance(source, dict) else part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        raise RequestError(400, "An image part requires an image URL, path or base64 source")
    return url


def _prepare_vision(projector, ids, images, context, req):
    from ..vision_common import VisionContextError

    try:
        return projector.prepare(
            ids,
            images,
            max_length=context - 1,
            public_only=req.get("_remote_image_client", False),
        )
    except VisionContextError as exc:
        raise RequestError(400, str(exc), "exceed_context_size_error") from exc
    except (ValueError, OSError) as exc:
        raise RequestError(400, f"Could not prepare image input: {exc}") from exc


def _normalize_content(content: Any, images: list | None) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text"):
            part = p.get("text")
            if not isinstance(part, str):
                raise RequestError(400, "text content parts require a string")
            parts.append(part)
        elif isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
            if images is None:
                parts.append("[image omitted: this server is text-only]")
            else:
                from ..vision_common import IMAGE_PLACEHOLDER

                images.append(_image_source(p))
                parts.append(IMAGE_PLACEHOLDER)
    return "".join(parts)


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if raw_calls is None:
        return []
    if not isinstance(raw_calls, list):
        raise RequestError(400, "tool_calls must be an array")
    calls: list[dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
            raise RequestError(400, "each tool call requires a function object")
        fn = tc["function"]
        args = fn.get("arguments")
        if args is None:
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except (ValueError, RecursionError):
                args = {"input": args}
        if not isinstance(args, dict):
            args = {"input": args}
        calls.append({
            "id": tc.get("id"),
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": args},
        })
    return calls


def normalize_messages(msgs: Any, *, images: list | None = None) -> list[dict]:
    """Convert OpenAI chat messages into the shape the chat template expects."""
    if not isinstance(msgs, list) or not msgs:
        raise RequestError(400, "messages must be a non-empty list")
    out: list[dict[str, Any]] = []
    for m in msgs:
        if not isinstance(m, dict):
            raise RequestError(400, "each message must be an object")
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise RequestError(400, f"unsupported role: {m.get('role')!r}")
        nm: dict[str, Any] = {"role": role, "content": _normalize_content(m.get("content"), images)}
        if role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning") or m.get("reasoning_text")
            if isinstance(rc, str) and rc.strip():
                nm["reasoning_content"] = rc
            calls = _normalize_tool_calls(m.get("tool_calls"))
            if calls:
                nm["tool_calls"] = calls
        elif role == "tool":
            if m.get("tool_call_id"):
                nm["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                nm["name"] = m["name"]
        out.append(nm)
    return out


def _canon_tool_args(args: Any) -> str:
    """Canonical argument signature ignoring digits and whitespace (Kintsugi rule 1)."""
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            pass
    raw = json.dumps(args, sort_keys=True, ensure_ascii=False) if isinstance(args, (dict, list)) else str(args)
    return _WS_RE.sub(" ", _DIGITS_RE.sub("", raw)).strip()


def apply_repetition_guard(
    messages: list[dict],
    *,
    endpoint: str = "chat",
    min_streak: int = REPEAT_GUARD_MIN_STREAK,
    max_result_chars: int = REPEAT_GUARD_MAX_RESULT_CHARS,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict | None]:
    """Detect stuck agent tool loops and append a single transient nudge for this request only."""
    if len(messages) < 2 * min_streak:
        return messages, None
    streak = 0
    tool_name: str | None = None
    arg_sig: str | None = None
    i = len(messages) - 1
    while i >= 1:
        m_tool, m_asst = messages[i], messages[i - 1]
        if m_tool.get("role") != "tool" or m_asst.get("role") != "assistant":
            break
        calls = m_asst.get("tool_calls") or []
        if len(calls) != 1 or len(str(m_tool.get("content") or "").strip()) > max_result_chars:
            break
        fn = calls[0].get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            break
        sig = _canon_tool_args(fn.get("arguments", {}))
        if tool_name is None:
            tool_name, arg_sig = name, sig
        elif name != tool_name or sig != arg_sig:
            break
        streak += 1
        i -= 2
    if streak < min_streak or tool_name is None:
        return messages, None
    note = (
        f"You have made nearly the same {tool_name} call {streak} times in a row. "
        "Try a different step or give your answer."
    )
    info = {"tool": tool_name, "streak": streak, "endpoint": endpoint}
    (log_fn or server_log)(f"WARN repetition guard ({endpoint}): {streak} calls to {tool_name!r} in a row")
    return [*messages, {"role": "user", "content": note}], info


# --------------------------------------------------------------------------- Anthropic translator


def _anthropic_content(content: Any):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[Any] = []
    for blk in content:
        if isinstance(blk, str):
            parts.append(blk)
        elif isinstance(blk, dict) and blk.get("type") == "text":
            parts.append(str(blk.get("text", "")))
        elif isinstance(blk, dict) and blk.get("type") == "image":
            parts.append(blk)
    return parts if any(isinstance(p, dict) for p in parts) else "".join(parts)


def _convert_anthropic_assistant_blocks(blocks: list[Any]) -> dict[str, Any]:
    texts: list[Any] = []
    thinks: list[str] = []
    calls: list[dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            raise RequestError(400, "content blocks must be objects")
        btype = blk.get("type")
        if btype == "text":
            texts.append(str(blk.get("text", "")))
        elif btype == "image":
            texts.append(blk)
        elif btype == "thinking":
            thinks.append(str(blk.get("thinking", "")))
        elif btype == "tool_use":
            name = blk.get("name")
            if not isinstance(name, str) or not name:
                raise RequestError(400, "tool_use block requires a name")
            inp = blk.get("input")
            if not isinstance(inp, dict):
                inp = {} if inp is None else {"input": inp}
            calls.append({
                "id": blk.get("id") or ("call_" + uuid.uuid4().hex[:24]),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(inp, ensure_ascii=False)},
            })
    msg: dict[str, Any] = {"role": "assistant", "content": _anthropic_content(texts)}
    if thinks:
        msg["reasoning_content"] = "\n\n".join(t for t in thinks if t)
    if calls:
        msg["tool_calls"] = calls
    return msg


def _convert_anthropic_user_blocks(blocks: list[Any], out_msgs: list[dict[str, Any]]) -> None:
    user_parts: list[Any] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            raise RequestError(400, "content blocks must be objects")
        btype = blk.get("type")
        if btype == "tool_result":
            if user_parts:
                out_msgs.append({"role": "user", "content": _anthropic_content(user_parts)})
                user_parts = []
            out_msgs.append({
                "role": "tool",
                "tool_call_id": str(blk.get("tool_use_id") or ""),
                "content": _anthropic_content(blk.get("content", "")),
            })
        elif btype == "text":
            user_parts.append(str(blk.get("text", "")))
        elif btype == "image":
            user_parts.append(blk)
    if user_parts or not out_msgs or out_msgs[-1]["role"] != "tool":
        out_msgs.append({"role": "user", "content": _anthropic_content(user_parts)})


def _parse_anthropic_effort(req: dict[str, Any]) -> Any:
    effort = req.get("reasoning_effort")
    if effort is None and isinstance(req.get("output_config"), dict):
        effort = req["output_config"].get("effort")
    thinking = req.get("thinking")
    if effort is not None or not isinstance(thinking, dict):
        return effort
    ttype = thinking.get("type")
    if ttype == "disabled":
        return "none"
    if ttype != "enabled":
        return None
    budget = thinking.get("budget_tokens")
    if not isinstance(budget, int):
        return None
    if budget <= 0:
        return "none"
    if budget <= 1024:
        return "low"
    return "medium" if budget <= 4096 else "high"


def _parse_anthropic_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        raise RequestError(400, "tools must be an array")
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
            raise RequestError(400, "each Anthropic tool requires a name")
        fn: dict[str, Any] = {"name": t["name"]}
        if t.get("description") is not None:
            fn["description"] = t["description"]
        if t.get("input_schema") is not None:
            fn["parameters"] = t["input_schema"]
        tools.append({"type": "function", "function": fn})
    return tools


def _parse_anthropic_tool_choice(tc: Any) -> str:
    if isinstance(tc, str):
        return tc
    if isinstance(tc, dict) and tc.get("type") in ("auto", "none"):
        return tc["type"]
    raise RequestError(400, "supported tool_choice values are 'auto' and 'none'")


def anthropic_to_openai(req: dict) -> dict:
    """Translate an Anthropic `/v1/messages` request into an OpenAI-shaped request dict."""
    if not isinstance(req, dict):
        raise RequestError(400, "request body must be a JSON object")
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise RequestError(400, "messages must be a non-empty list")
    out_msgs: list[dict[str, Any]] = []
    if req.get("system") is not None:
        sys_text = _anthropic_content(req["system"])
        if sys_text:
            out_msgs.append({"role": "system", "content": sys_text})
    for m in raw_msgs:
        if not isinstance(m, dict):
            raise RequestError(400, "each message must be an object")
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise RequestError(400, f"unsupported Anthropic role: {role!r}")
        if isinstance(content, str) or content is None:
            out_msgs.append({"role": role, "content": content or ""})
        elif not isinstance(content, list):
            raise RequestError(400, "message content must be a string or block array")
        elif role == "assistant":
            out_msgs.append(_convert_anthropic_assistant_blocks(content))
        else:
            _convert_anthropic_user_blocks(content, out_msgs)

    oai: dict[str, Any] = {"messages": out_msgs, "_endpoint": "messages"}
    for key in ("max_tokens", "temperature", "top_p", "top_k", "seed", "stream", "cache_prompt"):
        if key in req:
            oai[key] = req[key]
    effort = _parse_anthropic_effort(req)
    if effort is not None:
        oai["reasoning_effort"] = effort
    if req.get("tools") is not None:
        oai["tools"] = _parse_anthropic_tools(req["tools"])
    if req.get("tool_choice") is not None:
        oai["tool_choice"] = _parse_anthropic_tool_choice(req["tool_choice"])
    return oai


# --------------------------------------------------------------------------- Responses API translator


def _extract_reasoning_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for s in item.get("summary") or ():
        if isinstance(s, dict) and isinstance(s.get("text"), str):
            parts.append(s["text"])
        elif isinstance(s, str):
            parts.append(s)
    if isinstance(item.get("content"), str):
        parts.append(item["content"])
    return "\n".join(parts)


def _convert_responses_message_content(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    norm_parts: list[dict[str, Any]] = []
    for p in content:
        if isinstance(p, str):
            norm_parts.append({"type": "text", "text": p})
        elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text", "output_text"):
            norm_parts.append({"type": "text", "text": str(p.get("text", ""))})
        elif isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
            # Preserve image_url / source fields so vision inputs survive translation.
            norm_parts.append(dict(p))
    return norm_parts


def _convert_responses_item(
    item: Any,
    out_msgs: list[dict[str, Any]],
    pending_reasoning: list[str],
) -> None:
    if isinstance(item, str):
        out_msgs.append({"role": "user", "content": item})
        return
    if not isinstance(item, dict):
        raise RequestError(400, "each input item must be an object or string")
    itype = item.get("type")
    if itype == "reasoning":
        text = _extract_reasoning_text(item)
        if text:
            pending_reasoning.append(text)
        return
    if itype == "function_call":
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise RequestError(400, "function_call item requires a name")
        call = {
            "id": str(item.get("call_id") or item.get("id") or ("call_" + uuid.uuid4().hex[:24])),
            "type": "function",
            "function": {"name": name, "arguments": item.get("arguments", "{}")},
        }
        if out_msgs and out_msgs[-1]["role"] == "assistant" and not out_msgs[-1].get("tool_calls"):
            out_msgs[-1]["tool_calls"] = [call]
            if pending_reasoning:
                prev = out_msgs[-1].get("reasoning_content", "")
                out_msgs[-1]["reasoning_content"] = "\n\n".join(x for x in [prev, *pending_reasoning] if x)
                pending_reasoning.clear()
        else:
            am: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [call]}
            if pending_reasoning:
                am["reasoning_content"] = "\n\n".join(pending_reasoning)
                pending_reasoning.clear()
            out_msgs.append(am)
        return
    if itype == "function_call_output":
        out_val = item.get("output", "")
        if not isinstance(out_val, str):
            out_val = json.dumps(out_val, ensure_ascii=False)
        out_msgs.append({"role": "tool", "tool_call_id": str(item.get("call_id") or ""), "content": out_val})
        return
    role = item.get("role", "user")
    msg: dict[str, Any] = {"role": role, "content": _convert_responses_message_content(item.get("content", ""))}
    if role == "assistant" and pending_reasoning:
        msg["reasoning_content"] = "\n\n".join(pending_reasoning)
        pending_reasoning.clear()
    out_msgs.append(msg)


def _parse_responses_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        raise RequestError(400, "tools must be an array")
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            raise RequestError(400, "each tool must be an object")
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            tools.append(t)
        elif t.get("type") == "function" and isinstance(t.get("name"), str) and t["name"]:
            fn: dict[str, Any] = {"name": t["name"]}
            if t.get("description") is not None:
                fn["description"] = t["description"]
            if t.get("parameters") is not None:
                fn["parameters"] = t["parameters"]
            tools.append({"type": "function", "function": fn})
        else:
            raise RequestError(400, "each tool must declare a named function")
    return tools


def responses_to_openai(req: dict) -> dict:
    """Translate an OpenAI `/v1/responses` request (used by Codex CLI) into `/v1/chat/completions` shape."""
    if not isinstance(req, dict):
        raise RequestError(400, "request body must be a JSON object")
    out_msgs: list[dict[str, Any]] = []
    instructions = req.get("instructions")
    if isinstance(instructions, str) and instructions:
        out_msgs.append({"role": "system", "content": instructions})
    inp = req.get("input")
    if isinstance(inp, str):
        out_msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        pending_reasoning: list[str] = []
        for item in inp:
            _convert_responses_item(item, out_msgs, pending_reasoning)
    else:
        raise RequestError(400, "input must be a string or list of items")
    if not out_msgs:
        raise RequestError(400, "input produced no messages")

    oai: dict[str, Any] = {"messages": out_msgs, "_endpoint": "responses"}
    if req.get("max_output_tokens") is not None:
        oai["max_tokens"] = req["max_output_tokens"]
    elif req.get("max_tokens") is not None:
        oai["max_tokens"] = req["max_tokens"]
    for k in ("temperature", "top_p", "top_k", "stream", "cache_prompt", "seed"):
        if k in req:
            oai[k] = req[k]
    if isinstance(req.get("reasoning"), dict) and req["reasoning"].get("effort") is not None:
        oai["reasoning_effort"] = req["reasoning"]["effort"]
    elif req.get("reasoning_effort") is not None:
        oai["reasoning_effort"] = req["reasoning_effort"]
    if req.get("tools") is not None:
        oai["tools"] = _parse_responses_tools(req["tools"])
    if req.get("tool_choice") is not None:
        oai["tool_choice"] = req["tool_choice"]
    return oai


# --------------------------------------------------------------------------- non-streaming response formatters


def format_chat_completion(
    model_id: str,
    text: dict[str, list[str]],
    calls: list[dict[str, Any]],
    usage: dict[str, Any],
    finish: str,
) -> dict[str, Any]:
    """Build an OpenAI `/v1/chat/completions` JSON response."""
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text["content"]) or (None if calls else "")}
    if text["reasoning"]:
        msg["reasoning_content"] = "".join(text["reasoning"])
    if calls:
        msg["tool_calls"] = calls
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": usage,
    }


def format_anthropic_message(
    model_id: str,
    text: dict[str, list[str]],
    calls: list[dict[str, Any]],
    usage: dict[str, Any],
    finish: str,
) -> dict[str, Any]:
    """Build an Anthropic `/v1/messages` JSON response."""
    blocks: list[dict[str, Any]] = []
    if text["reasoning"]:
        blocks.append({"type": "thinking", "thinking": "".join(text["reasoning"])})
    body = "".join(text["content"])
    if body or (not blocks and not calls):
        blocks.append({"type": "text", "text": body})
    for tc in calls:
        fn = tc["function"]
        try:
            inp = json.loads(fn["arguments"])
        except ValueError:
            inp = {}
        blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": inp})
    stop_reason = {"tool_calls": "tool_use", "length": "max_tokens"}.get(finish, "end_turn")
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "cache_read_input_tokens": cached,
        },
    }


def format_responses_object(
    model_id: str,
    text: dict[str, list[str]],
    calls: list[dict[str, Any]],
    usage: dict[str, Any],
    finish: str,
) -> dict[str, Any]:
    """Build an OpenAI `/v1/responses` JSON response."""
    rid = "resp_" + uuid.uuid4().hex[:24]
    output: list[dict[str, Any]] = []
    if text["reasoning"]:
        output.append({
            "id": "rs_" + uuid.uuid4().hex[:24],
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": "".join(text["reasoning"])}],
        })
    body = "".join(text["content"])
    if body or not calls:
        output.append({
            "id": "msg_" + uuid.uuid4().hex[:24],
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": body, "annotations": []}],
        })
    for tc in calls:
        fn = tc["function"]
        output.append({
            "id": "fc_" + uuid.uuid4().hex[:24],
            "type": "function_call",
            "status": "completed",
            "call_id": tc["id"],
            "name": fn["name"],
            "arguments": fn["arguments"],
        })
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    return {
        "id": rid,
        "object": "response",
        "created_at": int(time.time()),
        "status": "incomplete" if finish == "length" else "completed",
        "model": model_id,
        "output": output,
        "output_text": body,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "input_tokens_details": {"cached_tokens": cached},
        },
    }
