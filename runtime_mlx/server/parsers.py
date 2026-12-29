"""Streaming token-level output parsers for `lamq6 serve` (Inkling and Qwen4)."""

from __future__ import annotations

import json
import re
import uuid
from io import StringIO
from typing import Any

SPECIAL = {
    "user": "<|message_user|>",
    "model": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
    "text": "<|content_text|>",
    "thinking": "<|content_thinking|>",
    "eos": "<|content_model_end_sampling|>",
    "end": "<|end_message|>",
    "tool_json": "<|content_invoke_tool_json|>",
    "tool_text": "<|content_invoke_tool_text|>",
}

_QWEN4_FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_THINK_END_TAGS = ("</think>",)
_TEXT_OPEN_TAGS = ("<think>", "<tool_call>")
_TEXT_OPEN_TAGS_NO_TOOLS = ("<think>",)


def _reject_json_constant(value: str):
    """Reject NaN/Infinity constants during JSON decoding."""
    raise ValueError(f"{value} is not a JSON number")


def _decode_tokens(tokenizer: Any, toks: list[int]) -> str:
    """Decode token IDs without stripping special tokens or mangling whitespace."""
    try:
        return tokenizer.decode(toks, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(toks, skip_special_tokens=False)


def _make_tool_call_event(
    name: Any,
    args: Any,
    tool_names: set[str] | frozenset[str],
) -> tuple[str, dict[str, Any]] | None:
    """Validate and serialize a parsed tool call into a server event tuple."""
    if not isinstance(name, str) or name not in tool_names or not isinstance(args, dict):
        return None
    try:
        arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
        arguments.encode("utf-8")  # Reject unpaired surrogates before writing SSE.
    except (ValueError, RecursionError):
        return None
    return (
        "tool",
        {
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        },
    )


def _trailing_partial_tag_len(buf: str, tags: tuple[str, ...]) -> int:
    """Only the last '<' can open an incomplete Qwen4 tag."""
    start = buf.rfind("<")
    if start < 0:
        return 0
    suffix = buf[start:]
    return len(suffix) if any(len(suffix) < len(t) and t.startswith(suffix) for t in tags) else 0


class OutputParser:
    """Token-level parser for Inkling's output grammar.

        <|message_model|><|content_thinking|>...<|end_message|>                -> reasoning
        <|message_model|><|content_text|>...<|end_message|>                    -> content
        <|message_model|>NAME<|content_invoke_tool_json|>{json}<|end_message|> -> one tool call
        <|content_model_end_sampling|>                                         -> end of turn
    """

    def __init__(self, tokenizer, ids: dict[str, int], tool_names=()):
        self.tok = tokenizer
        self.tool_names = frozenset(tool_names)
        self.I = ids
        self.other_roles = {ids["user"], ids["system"], ids["tool"]}
        self.state = "between"
        self.header: list[int] = []
        self.pending: list[int] = []
        self.tool_tokens: list[int] = []
        self.tool_name = ""
        self.new_segment = False
        self.seen = {"reasoning": False, "content": False}
        self.done = False
        self.finish = "stop"

    def _dec(self, toks: list[int]) -> str:
        return _decode_tokens(self.tok, toks)

    def _enter(self, state: str) -> None:
        self.state, self.new_segment = state, True

    def _emit(self, s: str, out: list) -> None:
        kind = "reasoning" if self.state == "thinking" else "content"
        if self.new_segment and self.seen[kind]:
            s = "\n\n" + s  # Consecutive thinking (or text) messages.
        self.new_segment = False
        self.seen[kind] = True
        out.append((kind, s))

    def _push(self, t: int, out: list) -> None:
        self.pending.append(t)
        s = self._dec(self.pending)
        if s and not s.endswith("\ufffd"):  # Hold back incomplete UTF-8 sequences.
            self.pending = []
            self._emit(s, out)

    def _flush(self, out: list) -> None:
        if not self.pending:
            return
        s = self._dec(self.pending).replace("\ufffd", "")
        self.pending = []
        if s:
            self._emit(s, out)

    def _finish_tool(self, out: list) -> None:
        try:
            obj = json.loads(self._dec(self.tool_tokens), parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            return
        if not isinstance(obj, dict):
            return
        name: Any = self.tool_name
        if not name or ("name" in obj and ("args" in obj or "arguments" in obj)):
            name = obj.get("name")
            if self.tool_name and name != self.tool_name:
                return
            args = obj.get("args", obj.get("arguments"))
        else:
            args = obj.get("arguments", obj)
        event = _make_tool_call_event(name, args, self.tool_names)
        if event is None:
            return
        out.append(event)
        self.done, self.finish = True, "tool_calls"

    def _feed_between(self, t: int, out: list) -> None:
        I = self.I
        if t == I["model"]:
            self.state, self.header = "header", []
        elif t in (I["thinking"], I["text"]):
            self._enter("thinking" if t == I["thinking"] else "text")
        elif t != I["end"]:
            self._enter("text")
            self._push(t, out)

    def _feed_header(self, t: int, out: list) -> None:
        I = self.I
        if t in (I["thinking"], I["text"]):
            self._enter("thinking" if t == I["thinking"] else "text")
        elif t in (I["tool_json"], I["tool_text"]):
            self.state = "tool" if t == I["tool_json"] and self.tool_names else "discard_tool"
            self.tool_tokens = []
            self.tool_name = self._dec(self.header).strip()
        elif t == I["end"]:
            self.state = "between"
        else:
            self.header.append(t)
            if len(self.header) > 64:  # Not a tool header after all.
                self._enter("text")
                for h in self.header:
                    self._push(h, out)

    def _feed_body(self, t: int, out: list) -> None:
        I = self.I
        if t == I["end"]:
            self._flush(out)
            self.state = "between"
        elif t == I["model"]:
            self._flush(out)
            self.state, self.header = "header", []
        elif t in (I["thinking"], I["text"]):
            self._flush(out)
            self._enter("thinking" if t == I["thinking"] else "text")
        else:
            self._push(t, out)

    def _feed_tool(self, t: int, out: list) -> None:
        I = self.I
        if t == I["end"]:
            if self.state == "tool":
                self._finish_tool(out)
            self.state = "between"
        elif t == I["model"]:
            self.state, self.header = "header", []
        elif t in (I["text"], I["thinking"]):
            self._enter("thinking" if t == I["thinking"] else "text")
        elif self.state == "tool":
            self.tool_tokens.append(t)

    def feed(self, t: int) -> list:
        """Consume one generated token ID and return parsed events."""
        out: list = []
        if self.done:
            return out
        if t == self.I["eos"] or t in self.other_roles:
            if self.state in ("thinking", "text"):
                self._flush(out)
            self.done = True
            return out
        if self.state == "between":
            self._feed_between(t, out)
        elif self.state == "header":
            self._feed_header(t, out)
        elif self.state in ("thinking", "text"):
            self._feed_body(t, out)
        elif self.state in ("tool", "discard_tool"):
            self._feed_tool(t, out)
        return out

    def close(self) -> list:
        """Flush any buffered text at stream completion."""
        out: list = []
        if self.state in ("thinking", "text"):
            self._flush(out)
        return out


class Qwen4OutputParser:
    """Streaming parser for Qwen4 `<think>...</think>` reasoning and `<tool_call>` blocks."""

    def __init__(
        self,
        tokenizer,
        eos_ids: set[int],
        tool_names: set[str],
        *,
        starts_in_think: bool = True,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ):
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.tool_names = set(tool_names)
        self.tool_schemas = dict(tool_schemas) if tool_schemas else {}
        self.state = "thinking" if starts_in_think else "text"
        self.pending: list[int] = []
        self.buf = ""
        self.tool_buf = StringIO()
        self._tool_tail = ""
        self._tool_has_close = False
        self.done = False
        self.finish = "stop"
        self.think_start_id = self._special_id("<think>")
        self.think_end_id = self._special_id("</think>")
        self.tool_start_id = self._special_id("<tool_call>")
        self.tool_end_id = self._special_id("</tool_call>")

    def _special_id(self, tok_str: str) -> int | None:
        fn = getattr(self.tok, "convert_tokens_to_ids", None)
        if fn is None:
            return None
        tid = fn(tok_str)
        if not isinstance(tid, int) or tid < 0:
            return None
        unk = getattr(self.tok, "unk_token_id", None)
        return None if (unk is not None and tid == unk) else tid

    def _dec(self, toks: list[int]) -> str:
        return _decode_tokens(self.tok, toks)

    def _write_tool_text(self, text: str) -> None:
        if not text:
            return
        self.tool_buf.write(text)
        window = self._tool_tail + text
        if "</tool_call>" in window:
            self._tool_has_close = True
        self._tool_tail = window[-11:]

    def _append_decoded(self, text: str) -> None:
        if self.state == "tool":
            self._write_tool_text(text)
        else:
            self.buf += text

    def _flush_pending_to_buf(self) -> None:
        if not self.pending:
            return
        s = self._dec(self.pending).replace("\ufffd", "")
        self.pending = []
        if s:
            self._append_decoded(s)

    def _param_is_string(self, func_name: str, param_name: str) -> bool:
        schema = self.tool_schemas.get(func_name)
        if not isinstance(schema, dict):
            return False
        params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else schema
        props = params.get("properties") if isinstance(params, dict) else None
        prop = props.get(param_name) if isinstance(props, dict) else None
        return isinstance(prop, dict) and prop.get("type") == "string"

    def _parse_tool_body(self, body: str, out: list) -> None:
        if not self.tool_names:
            return
        body_s = body.strip()
        if not body_s:
            return
        matches = list(_QWEN4_FUNC_RE.finditer(body_s))
        if matches:
            for match in matches:
                name, args = self._parse_xml_tool(match)
                event = _make_tool_call_event(name, args, self.tool_names)
                if event is not None:
                    out.append(event)
                    self.finish = "tool_calls"
            return
        parsed = self._parse_json_tool(body_s)
        if parsed is None:
            return
        name, args = parsed
        event = _make_tool_call_event(name, args, self.tool_names)
        if event is None:
            return
        out.append(event)
        self.finish = "tool_calls"

    def _parse_xml_tool(self, match: re.Match[str]) -> tuple[str, dict[str, Any]]:
        name = match.group(1).strip()
        args: dict[str, Any] = {}
        for pm in _QWEN4_PARAM_RE.finditer(match.group(2)):
            key = pm.group(1).strip()
            raw_val = pm.group(2)
            if self._param_is_string(name, key):
                val: Any = raw_val
            else:
                try:
                    val = json.loads(raw_val, parse_constant=_reject_json_constant)
                except (ValueError, RecursionError):
                    val = raw_val
            args[key] = val
        return name, args

    @staticmethod
    def _parse_json_tool(body_s: str) -> tuple[Any, Any] | None:
        try:
            obj = json.loads(body_s, parse_constant=_reject_json_constant)
            if not isinstance(obj, dict):
                return None
            name = obj.get("name")
            args = obj.get("arguments", obj.get("args", {}))
            if isinstance(args, str):
                args = json.loads(args, parse_constant=_reject_json_constant)
            return name, args
        except (ValueError, RecursionError):
            return None

    def _drain_thinking(self, out: list, *, final: bool) -> bool:
        idx = self.buf.find("</think>")
        if idx != -1:
            if idx > 0:
                out.append(("reasoning", self.buf[:idx]))
            self.buf = self.buf[idx + 8 :]
            self.state = "text"
            return True
        hold = 0 if final else _trailing_partial_tag_len(self.buf, _THINK_END_TAGS)
        emit_s = self.buf[: len(self.buf) - hold]
        if emit_s:
            out.append(("reasoning", emit_s))
        self.buf = self.buf[len(self.buf) - hold :]
        return False

    def _drain_text(self, out: list, *, final: bool) -> bool:
        t_idx = self.buf.find("<think>")
        tc_idx = self.buf.find("<tool_call>") if self.tool_names else -1
        candidates = [(i, tag) for i, tag in ((t_idx, "<think>"), (tc_idx, "<tool_call>")) if i != -1]
        if candidates:
            idx, tag = min(candidates, key=lambda x: x[0])
            if idx > 0:
                out.append(("content", self.buf[:idx]))
            self.buf = self.buf[idx + len(tag) :]
            if tag == "<think>":
                self.state = "thinking"
            else:
                self.state = "tool"
            return True
        open_tags = _TEXT_OPEN_TAGS if self.tool_names else _TEXT_OPEN_TAGS_NO_TOOLS
        hold = 0 if final else _trailing_partial_tag_len(self.buf, open_tags)
        emit_s = self.buf[: len(self.buf) - hold]
        if emit_s:
            out.append(("content", emit_s))
        self.buf = self.buf[len(self.buf) - hold :]
        return False

    def _finish_tool(self, body: str, out: list) -> None:
        self._parse_tool_body(body, out)
        self.tool_buf = StringIO()
        self._tool_tail = ""
        self._tool_has_close = False
        self.state = "text"

    def _drain_tool(self, out: list, *, final: bool) -> bool:
        if self.buf:
            self._write_tool_text(self.buf)
            self.buf = ""
        if not self._tool_has_close and not final:
            return False
        body, end, self.buf = self.tool_buf.getvalue().partition("</tool_call>")
        if end or final:
            self._finish_tool(body, out)
        return bool(end)

    def _drain(self, out: list, *, final: bool = False) -> None:
        while self.buf or (self.state == "tool" and (final or self._tool_has_close)):
            if self.state == "thinking":
                if not self._drain_thinking(out, final=final):
                    return
            elif self.state == "text":
                if not self._drain_text(out, final=final):
                    return
            elif self.state == "tool":
                if not self._drain_tool(out, final=final):
                    return

    def _handle_special_token(self, t: int, out: list) -> bool:
        if t in self.eos_ids:
            self._flush_pending_to_buf()
            self._drain(out, final=True)
            self.done = True
            return True
        if self.think_end_id is not None and t == self.think_end_id:
            self._flush_pending_to_buf()
            self._drain(out, final=True)
            self.state = "text"
            return True
        if self.think_start_id is not None and t == self.think_start_id:
            self._flush_pending_to_buf()
            self._drain(out, final=True)
            self.state = "thinking"
            return True
        if self.tool_start_id is not None and t == self.tool_start_id:
            if not self.tool_names or self.state == "thinking":
                return False
            self._flush_pending_to_buf()
            self._drain(out, final=True)
            self.state = "tool"
            return True
        if self.tool_end_id is not None and t == self.tool_end_id:
            if self.state != "tool":
                return False
            self._flush_pending_to_buf()
            self._finish_tool(self.tool_buf.getvalue(), out)
            return True
        return False

    def feed(self, t: int) -> list:
        """Consume one generated token ID and return parsed events."""
        out: list = []
        if self.done or self._handle_special_token(t, out):
            return out
        self.pending.append(t)
        s = self._dec(self.pending)
        if s and not s.endswith("\ufffd"):
            self.pending = []
            self._append_decoded(s)
            self._drain(out, final=False)
        return out

    def close(self) -> list:
        """Flush any buffered text at stream completion."""
        out: list = []
        self._flush_pending_to_buf()
        self._drain(out, final=True)
        return out


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)


class GlimmerOutputParser:
    """Streaming parser for Muse Glimmer 1.5 recipient channels (`to=self`, `to=user`, `<atem:function_calls>`)."""

    def __init__(
        self,
        tokenizer,
        eos_ids: set[int],
        tool_names: set[str],
        *,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ):
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.tool_names = set(tool_names)
        self.tool_schemas = dict(tool_schemas) if tool_schemas else {}
        self.start_id = self._special_id("<|start|>")
        self.message_id = self._special_id("<|message|>")
        self.eom_id = self._special_id("<|eom|>")
        self.state = "header" if self.message_id is not None else "content"
        self.pending: list[int] = []
        self.header_buf = ""
        self.tool_buf = StringIO()
        self.done = False
        self.finish = "stop"

    def _special_id(self, tok_str: str) -> int | None:
        fn = getattr(self.tok, "convert_tokens_to_ids", None)
        if fn is None:
            return None
        tid = fn(tok_str)
        if not isinstance(tid, int) or tid < 0:
            return None
        unk = getattr(self.tok, "unk_token_id", None)
        return None if (unk is not None and tid == unk) else tid

    def _dec(self, toks: list[int]) -> str:
        return _decode_tokens(self.tok, toks)

    def _param_is_string(self, func_name: str, param_name: str) -> bool:
        schema = self.tool_schemas.get(func_name)
        if not isinstance(schema, dict):
            return False
        params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else schema
        props = params.get("properties") if isinstance(params, dict) else None
        prop = props.get(param_name) if isinstance(props, dict) else None
        return isinstance(prop, dict) and prop.get("type") == "string"

    def _parse_atem_tools(self, body: str, out: list) -> None:
        if not self.tool_names:
            return
        for inv in _ATEM_INVOKE_RE.finditer(body):
            name = inv.group(1).strip()
            args: dict[str, Any] = {}
            for pm in _ATEM_PARAM_RE.finditer(inv.group(2)):
                pk, pv = pm.group(1), pm.group(2)
                if self._param_is_string(name, pk):
                    args[pk] = pv
                else:
                    s = pv.strip()
                    try:
                        args[pk] = json.loads(s, parse_constant=_reject_json_constant)
                    except (ValueError, RecursionError):
                        args[pk] = pv
            event = _make_tool_call_event(name, args, self.tool_names)
            if event is not None:
                out.append(event)
                self.finish = "tool_calls"

    def _flush_pending(self, out: list) -> None:
        if not self.pending:
            return
        s = self._dec(self.pending).replace("\ufffd", "")
        self.pending = []
        if not s:
            return
        self._emit_text(s, out)

    def _emit_text(self, s: str, out: list) -> None:
        if self.state == "header":
            self.header_buf += s
            stripped = self.header_buf.lstrip()
            if len(self.header_buf) > 48 and not stripped.startswith(("to=", "assistant")):
                out.append(("content", self.header_buf))
                self.header_buf = ""
                self.state = "content"
        elif self.state == "reasoning":
            out.append(("reasoning", s))
        elif self.state == "tool":
            self.tool_buf.write(s)
        else:
            out.append(("content", s))

    def _finish_segment(self, out: list) -> None:
        self._flush_pending(out)
        if self.state == "tool":
            body = self.tool_buf.getvalue()
            self.tool_buf = StringIO()
            self._parse_atem_tools(body, out)
        elif self.state == "header" and self.header_buf:
            stripped = self.header_buf.lstrip()
            if not stripped.startswith(("to=", "assistant")):
                out.append(("content", self.header_buf))
            self.header_buf = ""

    def _enter_message(self) -> None:
        header = self.header_buf.strip()
        self.header_buf = ""
        recipient = "user"
        if "to=" in header:
            recipient = header.split("to=", 1)[1].strip().split()[0]
        if recipient == "self":
            self.state = "reasoning"
        elif recipient in ("user", "commentary", ""):
            self.state = "content"
        elif self.tool_names:
            self.state = "tool"
            self.tool_buf = StringIO()
        else:
            self.state = "content"

    def feed(self, t: int) -> list:
        """Consume one generated token ID and return parsed events."""
        out: list = []
        if self.done:
            return out
        if t in self.eos_ids:
            self._finish_segment(out)
            self.done = True
            return out
        if self.message_id is not None and t == self.message_id:
            self._flush_pending(out)
            self._enter_message()
            return out
        if self.eom_id is not None and t == self.eom_id:
            self._finish_segment(out)
            self.state = "header"
            return out
        if self.start_id is not None and t == self.start_id:
            self._finish_segment(out)
            self.state = "header"
            return out
        self.pending.append(t)
        s = self._dec(self.pending)
        if s and not s.endswith("\ufffd"):
            self.pending = []
            self._emit_text(s, out)
        return out

    def close(self) -> list:
        """Flush any buffered text or tool body at stream completion."""
        out: list = []
        self._finish_segment(out)
        return out
