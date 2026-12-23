"""Token-minimizing `web_search` and `web_fetch` tools with strict SSRF protection for `lamq6 serve`.

Re-implements the compact output heuristics of the `pi` web extensions and `bxs`
in pure Python stdlib with zero temp-file or socket/FD leaks, DNS pinning,
strict IP/redirect validation, streaming decompression caps, and cooperative
cancellation.
"""

from __future__ import annotations

import errno
import html
import http.client
import ipaddress
import json
import os
import re
import selectors
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

from .protocols import RequestError

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
MAX_FETCH_BYTES = 5 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 10 * 1024 * 1024
MAX_HTML_PARSE_CHARS = 2 * 1024 * 1024
MAX_SUBPROCESS_STDOUT_BYTES = 2 * 1024 * 1024
MAX_SUBPROCESS_STDERR_BYTES = 64 * 1024
MAX_SEARCH_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 10.0
READ_TIMEOUT_SECONDS = 10.0
CANCEL_POLL_SECONDS = 0.05
SOCKET_CANCEL_SLICE_SECONDS = 0.25
MAX_REDIRECTS = 5
MAX_QUERY_CHARS = 2048
MAX_URL_CHARS = 4096
MAX_SITES_COUNT = 20
DEFAULT_SEARCH_COUNT = 20
MAX_SEARCH_COUNT = 20
MAX_ERROR_SNIPPET_CHARS = 1000
DEFAULT_MAX_CONCURRENT_TOOLS = 4
SEMAPHORE_ACQUIRE_TIMEOUT = 5.0
DEFAULT_BRAVE_BASE_URL = "https://api.search.brave.com"
DEFAULT_BRAVE_MONTHLY_LIMIT = 1000
MAX_MONTHLY_SEARCH_LIMIT = 10_000_000

TOOL_NAMES: tuple[str, ...] = ("web_search", "web_fetch")

BLOCKED_HOSTS: frozenset[str] = frozenset({
    "routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com",
})

BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home.arpa",
    ".ts.net",
)

_BLOCKED_V4_NETS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT / Tailscale
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("169.254.0.0/16"),  # Link-local / cloud IMDS
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("192.88.99.0/24"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("224.0.0.0/4"),  # Multicast
    ipaddress.IPv4Network("240.0.0.0/4"),  # Reserved + broadcast
)

_BLOCKED_V6_NETS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/96"),  # Unspecified, loopback ::1, and deprecated IPv4-compatible IPv6
    ipaddress.IPv6Network("::/128"),
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64 well-known
    ipaddress.IPv6Network("64:ff9b:1::/48"),  # NAT64 local-use
    ipaddress.IPv6Network("100::/64"),  # Discard
    ipaddress.IPv6Network("2001:db8::/32"),  # Documentation
    ipaddress.IPv6Network("fc00::/7"),  # ULA
    ipaddress.IPv6Network("fe80::/10"),  # Link-local
    ipaddress.IPv6Network("fec0::/10"),  # Deprecated site-local
    ipaddress.IPv6Network("ff00::/8"),  # Multicast
)

_STRIPPED_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset({
    "LAMQ_API_KEY",
    "BXS_SERVE_TOKEN",
})

_DOMAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
_TAG_RE = re.compile(r"<[^>]+>")
_ANY_TAG_RE = re.compile(r"<[^>]*>")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CTRL_KEEP_NEWLINE_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_WS_RE = re.compile(r"\s+")
_GITHUB_BLOB_RE = re.compile(r"^https://github\.com/([^/]+/[^/]+)/blob/")
_STRIP_ELEMENT_OPEN_RE = re.compile(r"<(script|style|noscript|svg|template)\b[^>]*>", re.IGNORECASE)
_PRE_OPEN_RE = re.compile(r"<pre\b[^>]*>", re.IGNORECASE)
_PRE_CLOSE_RE = re.compile(r"</pre\s*>", re.IGNORECASE)
_HEADING_OPEN_RE = re.compile(r"<h([1-6])\b[^>]*>", re.IGNORECASE)
_LI_OPEN_RE = re.compile(r"<li\b[^>]*>", re.IGNORECASE)
_TD_CLOSE_RE = re.compile(r"</t[dh]>", re.IGNORECASE)
_CODE_TAG_RE = re.compile(r"</?code\b[^>]*>", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:title|p|div|br|hr|tr|ul|ol|dl|dt|dd|table|section|article|header|footer|nav|main|aside|"
    r"blockquote|figure|figcaption|details|summary|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)
_A_OPEN_RE = re.compile(r"<a\b([^>]*)>", re.IGNORECASE)
_A_CLOSE_RE = re.compile(r"</a\s*>", re.IGNORECASE)
_HREF_ATTR_RE = re.compile(
    r"""(?:^|\s)href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""",
    re.IGNORECASE,
)
_SPACE_AROUND_NL_RE = re.compile(r" *\n *")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_PRE_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
_CHARSET_RE = re.compile(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE)

_BINARY_MIME_PREFIXES = ("image/", "audio/", "video/", "font/")
_BINARY_EXACT_MIMES = frozenset({
    "application/octet-stream",
    "application/pdf",
    "application/zip",
    "application/gzip",
    "application/x-gzip",
    "application/x-tar",
    "application/x-bzip2",
    "application/x-xz",
    "application/x-7z-compressed",
    "application/x-rar-compressed",
    "application/wasm",
    "application/java-archive",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
})
_TEXT_LIKE_MIMES = frozenset({
    "application/json",
    "application/ld+json",
    "application/xml",
    "application/xhtml+xml",
    "application/rss+xml",
    "application/atom+xml",
    "application/javascript",
    "application/x-javascript",
    "application/ecmascript",
    "application/yaml",
    "application/x-yaml",
    "application/toml",
    "application/csv",
})

_UNSET: Any = object()
_USER_AGENT = "lamq6-web-tools/1.0"


class _ToolRuntimeError(Exception):
    """Expected tool execution error returned cleanly as `ok: false`."""


class _ToolCancelledError(Exception):
    """Tool execution cancelled via `cancel_event`."""


@dataclass(frozen=True)
class TruncationResult:
    """Head-truncation metadata matching `pi-coding-agent`'s `truncateHead`."""

    content: str
    truncated: bool
    truncated_by: str | None
    total_lines: int
    total_bytes: int
    output_lines: int
    output_bytes: int
    first_line_exceeds_limit: bool
    max_lines: int
    max_bytes: int


@dataclass(frozen=True)
class SearchBackendInfo:
    """Discovered `web_search` backend configuration (never exposes raw secrets)."""

    available: bool
    backend: str | None
    reason: str | None = None
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    serve_url: str | None = None
    serve_token: str | None = field(default=None, repr=False)
    binary_path: str | None = None


@dataclass(frozen=True)
class ToolExecutionResult:
    """Structured result of executing a web tool."""

    name: str
    ok: bool
    content: str
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, call_id: str | None = None) -> dict[str, Any]:
        return {
            "call_id": call_id,
            "name": self.name,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class WebToolsConfig:
    """Injectable runtime configuration for `WebToolExecutor` and backend detection."""

    env: Mapping[str, str] | None = None
    which: Callable[[str], str | None] = shutil.which
    bx_config_path: Any = _UNSET
    resolve_fn: Callable[..., list[Any]] | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    connect_timeout_seconds: float = CONNECT_TIMEOUT_SECONDS
    read_timeout_seconds: float = READ_TIMEOUT_SECONDS
    max_fetch_bytes: int = MAX_FETCH_BYTES
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES
    max_redirects: int = MAX_REDIRECTS
    max_lines: int = DEFAULT_MAX_LINES
    max_bytes: int = DEFAULT_MAX_BYTES
    usage_path: Any = _UNSET
    ssl_context: ssl.SSLContext | None = None


def format_size(num_bytes: int) -> str:
    """Format a byte count using `pi`'s exact `B` / `1-decimal KB` / `1-decimal MB` style."""
    if num_bytes < 1024:
        return f"{num_bytes}B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f}KB"
    return f"{num_bytes / (1024 * 1024):.1f}MB"


def _split_lines_for_counting(content: str) -> list[str]:
    if not content:
        return []
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    return lines


def _utf8_head_slice(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    end = max_bytes
    while end > 0 and (raw[end] & 0xC0) == 0x80:
        end -= 1
    return raw[:end].decode("utf-8", errors="ignore")


def truncate_head(
    content: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> TruncationResult:
    """Keep the head of `content` within `max_lines` and `max_bytes` (whichever hits first)."""
    total_bytes = len(content.encode("utf-8"))
    lines = _split_lines_for_counting(content)
    total_lines = len(lines)

    if total_lines <= max_lines and total_bytes <= max_bytes:
        return TruncationResult(
            content=content,
            truncated=False,
            truncated_by=None,
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=total_lines,
            output_bytes=total_bytes,
            first_line_exceeds_limit=False,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    first_line_bytes = len(lines[0].encode("utf-8")) if lines else 0
    if first_line_bytes > max_bytes:
        return TruncationResult(
            content="",
            truncated=True,
            truncated_by="bytes",
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=0,
            output_bytes=0,
            first_line_exceeds_limit=True,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    out_lines: list[str] = []
    out_bytes = 0
    truncated_by = "lines"
    for i, line in enumerate(lines):
        if i >= max_lines:
            truncated_by = "lines"
            break
        line_bytes = len(line.encode("utf-8")) + (1 if i > 0 else 0)
        if out_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            break
        out_lines.append(line)
        out_bytes += line_bytes

    if len(out_lines) >= max_lines and out_bytes <= max_bytes:
        truncated_by = "lines"

    out_text = "\n".join(out_lines)
    final_bytes = len(out_text.encode("utf-8"))
    return TruncationResult(
        content=out_text,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(out_lines),
        output_bytes=final_bytes,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


def _strip_html_comments(text: str) -> str:
    """Remove `<!-- ... -->` comments in strict O(n) worst-case time."""
    if "<!--" not in text:
        return text
    out: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        start = text.find("<!--", pos)
        if start == -1:
            out.append(text[pos:])
            break
        end = text.find("-->", start + 4)
        if end == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        pos = end + 3
    return "".join(out)


def _strip_non_content_elements(text: str) -> str:
    """Remove `<script|style|noscript|svg|template>...</...>` blocks in O(n) worst-case time."""
    out: list[str] = []
    pos = 0
    length = len(text)
    missing_closes: set[str] = set()
    close_res: dict[str, re.Pattern[str]] = {}

    while pos < length:
        m = _STRIP_ELEMENT_OPEN_RE.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        tag = m.group(1).lower()
        if tag in missing_closes:
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        close_re = close_res.get(tag)
        if close_re is None:
            close_re = re.compile(rf"</{tag}\s*>", re.IGNORECASE)
            close_res[tag] = close_re
        close_m = close_re.search(text, m.end())
        if close_m is None:
            missing_closes.add(tag)
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        out.append(text[pos : m.start()])
        pos = close_m.end()
    return "".join(out)


def _extract_pre_blocks(text: str) -> tuple[str, list[str]]:
    """Replace `<pre>...</pre>` blocks with NUL placeholders in O(n) worst-case time."""
    pres: list[str] = []
    out: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        m = _PRE_OPEN_RE.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        close_m = _PRE_CLOSE_RE.search(text, m.end())
        if close_m is None:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        idx = len(pres)
        pres.append(text[m.end() : close_m.start()])
        out.append(f"\x00{idx}\x00")
        pos = close_m.end()
    return "".join(out), pres


def _convert_anchors(text: str) -> str:
    """Convert `<a href=...>inner</a>` tags to markdown links in O(n) worst-case time."""
    out: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        m = _A_OPEN_RE.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        close_m = _A_CLOSE_RE.search(text, m.end())
        if close_m is None:
            out.append(text[pos:])
            break
        attrs = m.group(1)
        href_m = _HREF_ATTR_RE.search(attrs)
        if href_m is None:
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        href = next((g for g in href_m.groups() if g is not None), "")
        inner = text[m.end() : close_m.start()]
        label = _WS_RE.sub(" ", _ANY_TAG_RE.sub("", inner)).strip()
        out.append(text[pos : m.start()])
        out.append(f"[{label}]({href})")
        pos = close_m.end()
    return "".join(out)


def html_to_markdown(html_text: str) -> str:
    """Convert HTML into token-compact markdown matching `pi/extensions/web/web-fetch.ts`."""
    if not html_text:
        return ""
    if len(html_text) > MAX_HTML_PARSE_CHARS:
        html_text = html_text[:MAX_HTML_PARSE_CHARS]
    text = html_text.replace("\x00", "")
    text = _strip_html_comments(text)
    text = _strip_non_content_elements(text)
    text, pres = _extract_pre_blocks(text)

    text = _WS_RE.sub(" ", text)
    text = _HEADING_OPEN_RE.sub(lambda m: f"\n\n{'#' * int(m.group(1))} ", text)
    text = _LI_OPEN_RE.sub("\n- ", text)
    text = _TD_CLOSE_RE.sub(" | ", text)
    text = _CODE_TAG_RE.sub("`", text)
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _convert_anchors(text)
    text = _ANY_TAG_RE.sub("", text)
    text = _SPACE_AROUND_NL_RE.sub("\n", text)
    text = _MULTI_NL_RE.sub("\n\n", text)

    if pres:
        def _restore_pre(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            if idx < 0 or idx >= len(pres):
                return ""
            code = _ANY_TAG_RE.sub("", pres[idx])
            code = re.sub(r"^\r?\n|\r?\n$", "", code)
            return f"\n```\n{code}\n```\n"

        text = _PRE_PLACEHOLDER_RE.sub(_restore_pre, text)

    text = html.unescape(text).replace("\u00a0", " ")
    text = _CTRL_KEEP_NEWLINE_RE.sub("", text)
    return text.strip()


def _clean_search_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    stripped = _TAG_RE.sub("", value)
    decoded = html.unescape(stripped).replace("\u00a0", " ")
    no_ctrl = _CTRL_CHARS_RE.sub(" ", decoded)
    return _WS_RE.sub(" ", no_ctrl).strip()


def _clean_url_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return _CTRL_CHARS_RE.sub("", value).strip()


def reduce_brave_web_results(raw_payload: bytes | str | dict[str, Any] | list[Any]) -> list[dict[str, str]]:
    """Reduce Brave Search or `bxs` payloads into minimal `{title, url, description?}` entries."""
    if isinstance(raw_payload, bytes):
        parsed = json.loads(raw_payload.decode("utf-8", errors="replace"))
    elif isinstance(raw_payload, str):
        parsed = json.loads(raw_payload)
    else:
        parsed = raw_payload

    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        web = parsed.get("web")
        raw_items = web.get("results") if isinstance(web, dict) else parsed.get("results")
        if raw_items is None:
            raw_items = []
        if not isinstance(raw_items, list):
            raise ValueError("unexpected Brave search response shape")
    else:
        raise ValueError("unexpected Brave search response shape")

    reduced: list[dict[str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = _clean_search_text(item.get("title", ""))
        url = _clean_url_text(item.get("url", ""))
        desc = _clean_search_text(item.get("description", ""))
        if not title and not url:
            continue
        entry: dict[str, str] = {"title": title, "url": url}
        if desc:
            entry["description"] = desc
        reduced.append(entry)
    return reduced


def _serialize_search_results(
    results: list[dict[str, str]],
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, bool, int, int]:
    """Serialize search results as compact JSON bounded to `max_bytes` / `max_lines`."""
    if not results:
        return "No results found", False, 0, 0

    full_json = json.dumps(results, ensure_ascii=False, separators=(",", ":"))
    total_bytes = len(full_json.encode("utf-8"))
    if total_bytes <= max_bytes and len(_split_lines_for_counting(full_json)) <= max_lines:
        return full_json, False, total_bytes, total_bytes

    kept: list[dict[str, str]] = []
    current_bytes = 2  # "[]"
    for item in results:
        encoded = json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        extra = len(encoded) + (1 if kept else 0)
        if current_bytes + extra > max_bytes:
            break
        kept.append(item)
        current_bytes += extra

    if kept:
        kept_json = json.dumps(kept, ensure_ascii=False, separators=(",", ":"))
        out_bytes = len(kept_json.encode("utf-8"))
        notice = (
            f"\n\n[Output truncated: showing {len(kept)} of {len(results)} results "
            f"({format_size(out_bytes)} of {format_size(total_bytes)}).]"
        )
        return kept_json + notice, True, out_bytes, total_bytes

    sliced = _utf8_head_slice(full_json, max_bytes)
    out_bytes = len(sliced.encode("utf-8"))
    notice = (
        f"\n\n[Output truncated: showing {format_size(out_bytes)} of {format_size(total_bytes)}.]"
    )
    return sliced + notice, True, out_bytes, total_bytes


def _default_bx_config_path(env: Mapping[str, str]) -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "brave-search" / "config.json"
    xdg = (env.get("XDG_CONFIG_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "brave-search" / "config.json"


def _read_bx_config_api_key(config_path: Path) -> tuple[str | None, str | None]:
    """Read `api_key` and optional `base_url` from a standard `bx` config file (never logged)."""
    try:
        if not config_path.is_file():
            return None, None
        raw = config_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None, None
        key = data.get("api_key")
        base_url = data.get("base_url")
        key_str = key.strip() if isinstance(key, str) and key.strip() else None
        base_str = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        return key_str, base_str
    except Exception:
        return None, None


def detect_search_backend(config: WebToolsConfig | None = None) -> SearchBackendInfo:
    """Resolve the active `web_search` backend cleanly from env vars, PATH, or standard `bx` config."""
    cfg = config or WebToolsConfig()
    env = cfg.env if cfg.env is not None else os.environ
    mode = (env.get("LAMQ_SEARCH_BACKEND") or "auto").strip().lower()
    if mode not in ("auto", "brave_api", "bxs_http", "bxs_cli", "bx_cli"):
        return SearchBackendInfo(
            available=False,
            backend=None,
            reason=f"unknown LAMQ_SEARCH_BACKEND: {mode}",
        )

    env_api_key = (env.get("BRAVE_SEARCH_API_KEY") or env.get("BRAVE_API_KEY") or "").strip() or None
    env_base_url = (env.get("BRAVE_SEARCH_BASE_URL") or "").strip() or None
    serve_url = (env.get("BXS_SERVE_URL") or "").strip() or None
    serve_token = (env.get("BXS_SERVE_TOKEN") or "").strip() or None

    def _from_bx_config() -> tuple[str | None, str | None]:
        no_cfg = (env.get("LAMQ_SEARCH_NO_BX_CONFIG") or "").strip().lower() in ("1", "true", "yes")
        if no_cfg or cfg.bx_config_path is None:
            return None, None
        path = _default_bx_config_path(env) if cfg.bx_config_path is _UNSET else Path(cfg.bx_config_path)
        return _read_bx_config_api_key(path)

    if mode == "brave_api":
        key = env_api_key
        base_url = env_base_url
        if not key:
            cfg_key, cfg_base = _from_bx_config()
            key = cfg_key
            base_url = base_url or cfg_base
        if key:
            return SearchBackendInfo(
                available=True,
                backend="brave_api",
                api_key=key,
                base_url=base_url or DEFAULT_BRAVE_BASE_URL,
            )
        return SearchBackendInfo(
            available=False,
            backend=None,
            reason="BRAVE_SEARCH_API_KEY is not set",
        )

    if mode == "bxs_http":
        if serve_url:
            return SearchBackendInfo(
                available=True,
                backend="bxs_http",
                serve_url=serve_url,
                serve_token=serve_token,
            )
        return SearchBackendInfo(
            available=False,
            backend=None,
            reason="BXS_SERVE_URL is not set",
        )

    if mode == "bxs_cli":
        bxs_path = cfg.which("bxs")
        if bxs_path:
            return SearchBackendInfo(available=True, backend="bxs_cli", binary_path=bxs_path)
        return SearchBackendInfo(available=False, backend=None, reason="bxs not found on PATH")

    if mode == "bx_cli":
        bx_path = cfg.which("bx")
        if bx_path:
            return SearchBackendInfo(available=True, backend="bx_cli", binary_path=bx_path)
        return SearchBackendInfo(available=False, backend=None, reason="bx not found on PATH")

    # Auto priority: env Brave API key -> bxs HTTP -> bxs CLI -> bx CLI -> standard bx config file
    if env_api_key:
        return SearchBackendInfo(
            available=True,
            backend="brave_api",
            api_key=env_api_key,
            base_url=env_base_url or DEFAULT_BRAVE_BASE_URL,
        )
    if serve_url:
        return SearchBackendInfo(
            available=True,
            backend="bxs_http",
            serve_url=serve_url,
            serve_token=serve_token,
        )
    bxs_path = cfg.which("bxs")
    if bxs_path:
        return SearchBackendInfo(available=True, backend="bxs_cli", binary_path=bxs_path)
    bx_path = cfg.which("bx")
    if bx_path:
        return SearchBackendInfo(available=True, backend="bx_cli", binary_path=bx_path)
    cfg_key, cfg_base = _from_bx_config()
    if cfg_key:
        return SearchBackendInfo(
            available=True,
            backend="brave_api",
            api_key=cfg_key,
            base_url=env_base_url or cfg_base or DEFAULT_BRAVE_BASE_URL,
        )
    return SearchBackendInfo(
        available=False,
        backend=None,
        reason="Set BRAVE_SEARCH_API_KEY, BXS_SERVE_URL, or install bxs/bx on PATH",
    )


def web_search_schema() -> dict[str, Any]:
    """Return the OpenAI function tool schema for `web_search`."""
    return {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web via Brave Search. Returns a JSON array of "
                "{title, url, description}; to read a result's page, use web_fetch. "
                f"Output is truncated to {DEFAULT_MAX_LINES} lines or {format_size(DEFAULT_MAX_BYTES)} "
                "(whichever is hit first)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_SEARCH_COUNT,
                        "description": f"Number of results (default {DEFAULT_SEARCH_COUNT})",
                    },
                    "include_sites": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Only return results from these domains; exclusive with exclude_sites",
                    },
                    "exclude_sites": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Drop results from these domains; exclusive with include_sites",
                    },
                    "operators": {
                        "type": "boolean",
                        "description": "Interpret search operators in the query (site:, intitle:, filetype:, etc.)",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def web_fetch_schema() -> dict[str, Any]:
    """Return the OpenAI function tool schema for `web_fetch`."""
    return {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Fetch a web page over HTTP(S). HTML is converted to compact markdown; "
                f"output is truncated to {DEFAULT_MAX_LINES} lines or {format_size(DEFAULT_MAX_BYTES)} "
                "(whichever is hit first). Use this to read pages found with web_search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "http(s) URL to fetch",
                    },
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    }


def describe_tools(config: WebToolsConfig | None = None) -> dict[str, Any]:
    """Build the `GET /v1/tools` capability and OpenAI tool schema payload."""
    search_info = detect_search_backend(config)
    ws_schema = web_search_schema()
    wf_schema = web_fetch_schema()

    tools = [
        {
            "name": "web_search",
            "available": search_info.available,
            "backend": search_info.backend,
            "reason": search_info.reason,
            "schema": ws_schema,
        },
        {
            "name": "web_fetch",
            "available": True,
            "backend": "builtin_http",
            "reason": None,
            "schema": wf_schema,
        },
    ]
    openai_tools = [entry["schema"] for entry in tools if entry["available"]]
    return {
        "object": "list",
        "tools": tools,
        "openai_tools": openai_tools,
        "web_search_ready": search_info.available,
    }


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True strictly for globally routable public unicast IPv4/IPv6 addresses."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None and not _is_public_ip(ip.sixtofour):
            return False
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if not _is_public_ip(server_ip) or not _is_public_ip(client_ip):
                return False
        for net in _BLOCKED_V6_NETS:
            if ip in net:
                return False
    else:
        for net in _BLOCKED_V4_NETS:
            if ip in net:
                return False

    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _rewrite_github_blob_url(url: str) -> str:
    return _GITHUB_BLOB_RE.sub(r"https://raw.githubusercontent.com/\1/", url)


def _format_host_header(scheme: str, hostname: str, port: int) -> str:
    default_port = 443 if scheme == "https" else 80
    host_part = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    if port != default_port:
        return f"{host_part}:{port}"
    return host_part


def validate_public_url(
    url: str,
    *,
    resolve_fn: Callable[..., list[Any]] | None = None,
) -> tuple[str, str, int, str]:
    """Validate URL scheme/host/DNS against SSRF rules and return `(scheme, hostname, port, pinned_ip)`."""
    if not isinstance(url, str):
        raise _ToolRuntimeError("url must be a string")
    cleaned = url.strip()
    if not cleaned:
        raise _ToolRuntimeError("url is required")
    if len(cleaned) > MAX_URL_CHARS:
        raise _ToolRuntimeError(f"url exceeds {MAX_URL_CHARS} characters")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise _ToolRuntimeError("url contains invalid whitespace or control characters")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise _ToolRuntimeError("only http and https URLs are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise _ToolRuntimeError("credentials in URL are not allowed")

    raw_host = parsed.hostname
    if not raw_host:
        raise _ToolRuntimeError("url is missing a hostname")
    hostname = raw_host.lower().rstrip(".")
    if not hostname:
        raise _ToolRuntimeError("url is missing a hostname")

    if hostname in BLOCKED_HOSTS:
        raise _ToolRuntimeError("do not try to make requests to this domain")
    if hostname == "localhost" or any(hostname.endswith(suffix) for suffix in BLOCKED_HOST_SUFFIXES):
        raise _ToolRuntimeError(f"blocked private or local host: {hostname}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise _ToolRuntimeError(f"invalid port: {exc}") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise _ToolRuntimeError("port out of range")

    # Fast-path IP literal check before DNS lookup.
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise _ToolRuntimeError(f"blocked non-public IP address: {literal_ip}")
        return scheme, hostname, port, str(literal_ip)

    resolver = resolve_fn or socket.getaddrinfo
    try:
        addrinfos = resolver(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise _ToolRuntimeError(f"DNS lookup failed for {hostname}: {exc}") from exc

    if not addrinfos:
        raise _ToolRuntimeError(f"DNS lookup returned no addresses for {hostname}")

    validated_ips: list[str] = []
    for info in addrinfos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise _ToolRuntimeError(f"invalid resolved IP address: {raw_ip}") from exc
        if not _is_public_ip(ip_obj):
            raise _ToolRuntimeError(f"blocked non-public IP address for {hostname}: {ip_obj}")
        validated_ips.append(str(ip_obj))

    if not validated_ips:
        raise _ToolRuntimeError(f"DNS lookup returned no usable addresses for {hostname}")
    return scheme, hostname, port, validated_ips[0]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP/HTTPS connection pinned to a pre-validated IP with SNI/cert verification."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        tls_hostname: str,
        port: int,
        use_tls: bool,
        connect_timeout: float,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(host=tls_hostname, port=port, timeout=connect_timeout)
        self._pinned_ip = pinned_ip
        self._tls_hostname = tls_hostname
        self._use_tls = use_tls
        self._ssl_context = ssl_context

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), timeout=self.timeout)
        if not self._use_tls:
            self.sock = raw_sock
            return
        try:
            ctx = self._ssl_context
            if ctx is None:
                ctx = ssl.create_default_context()
                ctx.check_hostname = True
                ctx.verify_mode = ssl.CERT_REQUIRED
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=self._tls_hostname)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _ToolCancelledError("aborted")


def _wait_socket_readable(
    sock: socket.socket | None,
    *,
    deadline: float,
    read_timeout: float,
    cancel_event: threading.Event | None,
) -> None:
    """Wait until `sock` has bytes ready to read while polling `cancel_event` every 50ms."""
    if sock is None:
        return
    pending = getattr(sock, "pending", None)
    if callable(pending):
        try:
            if pending() > 0:
                return
        except OSError:
            return
    wait_until = min(deadline, time.monotonic() + read_timeout)
    if cancel_event is None:
        return
    sel = selectors.DefaultSelector()
    try:
        sel.register(sock, selectors.EVENT_READ)
        while True:
            _check_cancelled(cancel_event)
            rem = wait_until - time.monotonic()
            if rem <= 0:
                raise _ToolRuntimeError("request timed out")
            if sel.select(timeout=min(CANCEL_POLL_SECONDS, rem)):
                return
    finally:
        sel.close()


def _read_bounded_response(
    resp: http.client.HTTPResponse,
    conn: http.client.HTTPConnection,
    *,
    max_wire_bytes: int,
    max_decompressed_bytes: int,
    read_timeout: float,
    deadline: float,
    cancel_event: threading.Event | None,
) -> bytes:
    """Read an HTTP response body with wire + streaming decompression caps and cooperative cancellation."""
    cl_header = resp.getheader("Content-Length")
    if cl_header is not None:
        try:
            cl_val = int(cl_header.strip())
        except ValueError:
            cl_val = -1
        if cl_val > max_wire_bytes:
            raise _ToolRuntimeError(
                f"response Content-Length ({format_size(cl_val)}) exceeds limit ({format_size(max_wire_bytes)})"
            )

    encoding = (resp.getheader("Content-Encoding") or "").strip().lower()
    decompressor: Any = None
    is_deflate = False
    if encoding in ("gzip", "x-gzip"):
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif encoding == "deflate":
        decompressor = zlib.decompressobj(zlib.MAX_WBITS)
        is_deflate = True
    elif encoding not in ("", "identity"):
        raise _ToolRuntimeError(f"unsupported Content-Encoding: {encoding}")

    wire_total = 0
    out_chunks: list[bytes] = []
    out_total = 0
    last_activity = time.monotonic()
    sock = conn.sock

    while True:
        _check_cancelled(cancel_event)
        now = time.monotonic()
        rem_wall = deadline - now
        rem_idle = read_timeout - (now - last_activity)
        rem = min(rem_wall, rem_idle)
        if rem <= 0:
            raise _ToolRuntimeError("request timed out")

        if sock is not None:
            slice_timeout = min(rem, SOCKET_CANCEL_SLICE_SECONDS) if cancel_event is not None else rem
            try:
                sock.settimeout(max(0.01, slice_timeout))
            except OSError:
                pass

        try:
            chunk = resp.read1(65536)
        except TimeoutError:
            if (
                cancel_event is not None
                and (time.monotonic() < deadline)
                and ((time.monotonic() - last_activity) < read_timeout)
            ):
                continue
            raise _ToolRuntimeError("request timed out") from None

        if not chunk:
            break

        last_activity = time.monotonic()
        wire_total += len(chunk)
        if wire_total > max_wire_bytes:
            raise _ToolRuntimeError(f"response exceeds wire size limit ({format_size(max_wire_bytes)})")

        if decompressor is None:
            out_total += len(chunk)
            if out_total > max_decompressed_bytes:
                raise _ToolRuntimeError(
                    f"response exceeds size limit ({format_size(max_decompressed_bytes)})"
                )
            out_chunks.append(chunk)
            continue

        remaining_decomp = max_decompressed_bytes - out_total
        try:
            piece = decompressor.decompress(chunk, remaining_decomp + 1)
        except zlib.error:
            if is_deflate and out_total == 0:
                # Some servers send raw RFC1951 deflate without zlib header.
                decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                is_deflate = False
                try:
                    piece = decompressor.decompress(chunk, remaining_decomp + 1)
                except zlib.error as exc2:
                    raise _ToolRuntimeError(f"failed to decompress response: {exc2}") from exc2
            else:
                raise _ToolRuntimeError("failed to decompress response") from None

        if len(piece) > remaining_decomp or decompressor.unconsumed_tail:
            raise _ToolRuntimeError(
                f"decompressed response exceeds size limit ({format_size(max_decompressed_bytes)})"
            )
        out_total += len(piece)
        if piece:
            out_chunks.append(piece)

    if decompressor is not None:
        remaining_decomp = max_decompressed_bytes - out_total
        try:
            tail = decompressor.flush(remaining_decomp + 1)
        except zlib.error as exc:
            raise _ToolRuntimeError(f"failed to decompress response: {exc}") from exc
        if len(tail) > remaining_decomp:
            raise _ToolRuntimeError(
                f"decompressed response exceeds size limit ({format_size(max_decompressed_bytes)})"
            )
        if tail:
            out_chunks.append(tail)

    return b"".join(out_chunks)


def _is_binary_content(content_type: str, body: bytes) -> str | None:
    """Return MIME type string if response is binary and unsuitable for text context."""
    mime = content_type.split(";", 1)[0].strip().lower()
    if any(mime.startswith(prefix) for prefix in _BINARY_MIME_PREFIXES) or mime in _BINARY_EXACT_MIMES:
        return mime
    if mime.startswith("text/") or mime in _TEXT_LIKE_MIMES or mime.endswith("+json") or mime.endswith("+xml"):
        return None
    if b"\x00" in body[:4096]:
        return mime or "application/octet-stream"
    return None


def _decode_body(body: bytes, content_type: str) -> str:
    m = _CHARSET_RE.search(content_type)
    charset = m.group(1) if m else "utf-8"
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _http_request_direct(
    *,
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout_seconds: float,
    connect_timeout_seconds: float,
    read_timeout_seconds: float,
    max_wire_bytes: int,
    max_decompressed_bytes: int,
    cancel_event: threading.Event | None,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[int, str, dict[str, str], bytes]:
    """Perform a bounded HTTP(S) request for admin-configured search backends (never leaks sockets)."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise _ToolRuntimeError(f"unsupported backend URL scheme: {scheme or 'empty'}")
    hostname = parsed.hostname
    if not hostname:
        raise _ToolRuntimeError("backend URL is missing a hostname")
    port = parsed.port or (443 if scheme == "https" else 80)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    deadline = time.monotonic() + timeout_seconds
    _check_cancelled(cancel_event)

    conn: http.client.HTTPConnection
    if scheme == "https":
        ctx = ssl_context
        if ctx is None:
            ctx = ssl.create_default_context()
            ctx.check_hostname = True
            ctx.verify_mode = ssl.CERT_REQUIRED
        conn = http.client.HTTPSConnection(
            hostname,
            port=port,
            timeout=min(connect_timeout_seconds, timeout_seconds),
            context=ctx,
        )
    else:
        conn = http.client.HTTPConnection(
            hostname,
            port=port,
            timeout=min(connect_timeout_seconds, timeout_seconds),
        )

    resp: http.client.HTTPResponse | None = None
    try:
        conn.putrequest(method, target_path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", _format_host_header(scheme, hostname, port))
        conn.putheader("Connection", "close")
        for key, value in headers.items():
            conn.putheader(key, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)

        rem = deadline - time.monotonic()
        if rem <= 0:
            raise _ToolRuntimeError("request timed out")
        _wait_socket_readable(
            conn.sock,
            deadline=deadline,
            read_timeout=read_timeout_seconds,
            cancel_event=cancel_event,
        )
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise _ToolRuntimeError("request timed out")
        if conn.sock is not None:
            conn.sock.settimeout(max(0.01, min(read_timeout_seconds, rem)))
        resp = conn.getresponse()
        raw_body = _read_bounded_response(
            resp,
            conn,
            max_wire_bytes=max_wire_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
            read_timeout=read_timeout_seconds,
            deadline=deadline,
            cancel_event=cancel_event,
        )
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp.reason or "", resp_headers, raw_body
    except (_ToolRuntimeError, _ToolCancelledError):
        raise
    except TimeoutError:
        raise _ToolRuntimeError("request timed out") from None
    except (OSError, http.client.HTTPException) as exc:
        raise _ToolRuntimeError(str(exc)) from exc
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _sanitized_subprocess_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Return a child process env stripped of server secrets (`LAMQ_API_KEY`, `BXS_SERVE_TOKEN`)."""
    source = os.environ if env is None else env
    return {k: v for k, v in source.items() if k not in _STRIPPED_SUBPROCESS_ENV_KEYS}


def _run_subprocess_cancellable(
    argv: list[str],
    *,
    timeout: float,
    cancel_event: threading.Event | None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, bytes, bytes]:
    """Run a subprocess with selector-based pipe draining, 50ms cancel polling, and zero extra threads."""
    _check_cancelled(cancel_event)
    proc_env = _sanitized_subprocess_env(env)
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=proc_env,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise _ToolRuntimeError(f"{argv[0]} not found on PATH") from exc
    except OSError as exc:
        raise _ToolRuntimeError(f"failed to start {argv[0]}: {exc}") from exc

    assert proc.stdout is not None and proc.stderr is not None
    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)

    sel = selectors.DefaultSelector()
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_cap_hit = False
    deadline = time.monotonic() + timeout

    try:
        sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        while sel.get_map():
            if cancel_event is not None and cancel_event.is_set():
                _kill_process_group(proc)
                raise _ToolCancelledError("aborted")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(proc)
                raise _ToolRuntimeError(f"{argv[0]} timed out after {int(timeout)}s")

            events = sel.select(timeout=min(CANCEL_POLL_SECONDS, remaining))
            for key, _ in events:
                stream = key.fileobj
                tag = key.data
                try:
                    chunk = os.read(stream.fileno(), 65536)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    chunk = b""

                if not chunk:
                    sel.unregister(stream)
                    continue

                if tag == "stdout":
                    if len(stdout_buf) + len(chunk) > MAX_SUBPROCESS_STDOUT_BYTES:
                        stdout_cap_hit = True
                        _kill_process_group(proc)
                        raise _ToolRuntimeError(
                            f"{argv[0]} output exceeds limit ({format_size(MAX_SUBPROCESS_STDOUT_BYTES)})"
                        )
                    stdout_buf.extend(chunk)
                else:
                    room = MAX_SUBPROCESS_STDERR_BYTES - len(stderr_buf)
                    if room > 0:
                        stderr_buf.extend(chunk[:room])

        while True:
            rc = proc.poll()
            if rc is not None:
                return rc, bytes(stdout_buf), bytes(stderr_buf)
            if cancel_event is not None and cancel_event.is_set():
                _kill_process_group(proc)
                raise _ToolCancelledError("aborted")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(proc)
                raise _ToolRuntimeError(f"{argv[0]} timed out after {int(timeout)}s")
            try:
                rc = proc.wait(timeout=min(CANCEL_POLL_SECONDS, remaining))
                return rc, bytes(stdout_buf), bytes(stderr_buf)
            except subprocess.TimeoutExpired:
                continue
    finally:
        sel.close()
        if proc.poll() is None:
            _kill_process_group(proc)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except Exception:
                pass
        _ = stdout_cap_hit


def _validate_search_params(params: dict[str, Any]) -> tuple[str, int | None, list[str], list[str], bool | None]:
    unknown = sorted(set(params) - {"query", "count", "include_sites", "exclude_sites", "operators"})
    if unknown:
        raise _ToolRuntimeError(f"unknown parameters: {', '.join(unknown)}")

    raw_query = params.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        raise _ToolRuntimeError("query must be a non-empty string")
    query = raw_query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise _ToolRuntimeError(f"query exceeds {MAX_QUERY_CHARS} characters")

    raw_count = params.get("count")
    count: int | None = None
    if raw_count is not None:
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or not (1 <= raw_count <= MAX_SEARCH_COUNT):
            raise _ToolRuntimeError(f"count must be an integer between 1 and {MAX_SEARCH_COUNT}")
        count = raw_count

    def _parse_sites(key: str) -> list[str]:
        val = params.get(key)
        if val is None:
            return []
        if not isinstance(val, list):
            raise _ToolRuntimeError(f"{key} must be a list of domains")
        if len(val) > MAX_SITES_COUNT:
            raise _ToolRuntimeError(f"{key} cannot exceed {MAX_SITES_COUNT} domains")
        out: list[str] = []
        for item in val:
            if not isinstance(item, str):
                raise _ToolRuntimeError(f"{key} entries must be strings")
            site = item.strip()
            if not _DOMAIN_RE.fullmatch(site):
                raise _ToolRuntimeError(f"{key}: invalid domain {site!r}")
            out.append(site)
        return out

    include_sites = _parse_sites("include_sites")
    exclude_sites = _parse_sites("exclude_sites")
    if include_sites and exclude_sites:
        raise _ToolRuntimeError("include_sites and exclude_sites cannot be used together")

    raw_ops = params.get("operators")
    operators: bool | None = None
    if raw_ops is not None:
        if not isinstance(raw_ops, bool):
            raise _ToolRuntimeError("operators must be a boolean")
        operators = raw_ops

    return query, count, include_sites, exclude_sites, operators


def _build_brave_goggles(include_sites: list[str], exclude_sites: list[str]) -> str | None:
    if include_sites:
        rules = ["$discard", *(f"$site={site}" for site in include_sites)]
        return "\n".join(rules)
    if exclude_sites:
        return "\n".join(f"$discard,site={site}" for site in exclude_sites)
    return None


def default_web_usage_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the default private JSON file storing monthly Brave search quota counts."""
    eff_env = os.environ if env is None else env
    override = (eff_env.get("LAMQ_WEB_USAGE_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LookAtMyQuant-6" / "web_usage.json"
    xdg = (eff_env.get("XDG_CONFIG_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "lamq6" / "web_usage.json"


def _utc_month_key(now: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if now is None else now, tz=timezone.utc)
    return f"{dt.year:04d}-{dt.month:02d}"


def _next_month_reset_epoch(now: float | None = None) -> int:
    dt = datetime.fromtimestamp(time.time() if now is None else now, tz=timezone.utc)
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())


def _parse_brave_monthly_header_int(headers: Mapping[str, str] | None, name: str) -> int | None:
    """Extract the monthly (second) integer from Brave `X-RateLimit-*` headers (`per_sec, per_month`)."""
    if not headers:
        return None
    raw = None
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            raw = str(v)
            break
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) < 2:
        return None
    try:
        val = int(parts[1])
        return val if val >= 0 else None
    except ValueError:
        return None


class SearchQuotaTracker:
    """Thread-safe persistent monthly Brave search counter with optional live header sync."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        default_limit: int = DEFAULT_BRAVE_MONTHLY_LIMIT,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._path = path
        self._now = now_fn
        self._lock = threading.Lock()
        self._month = _utc_month_key(self._now())
        self._monthly_limit = max(0, int(default_limit))
        self._used = 0
        self._brave_limit: int | None = None
        self._brave_remaining: int | None = None
        self._brave_reset_at: int | None = None
        self._updated_at: int | None = None
        self._load_locked()

    def _load_locked(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        ml = data.get("monthly_limit")
        if isinstance(ml, int) and not isinstance(ml, bool) and 0 <= ml <= MAX_MONTHLY_SEARCH_LIMIT:
            self._monthly_limit = ml
        saved_month = data.get("month")
        if saved_month == self._month:
            used = data.get("used")
            if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
                self._used = used
            bl = data.get("brave_limit")
            br = data.get("brave_remaining")
            bx = data.get("brave_reset_at")
            if isinstance(bl, int) and not isinstance(bl, bool) and bl > 0:
                self._brave_limit = bl
            if isinstance(br, int) and not isinstance(br, bool) and br >= 0:
                self._brave_remaining = br
            if isinstance(bx, int) and not isinstance(bx, bool) and bx > 0:
                self._brave_reset_at = bx
            ua = data.get("updated_at")
            if isinstance(ua, int) and not isinstance(ua, bool) and ua > 0:
                self._updated_at = ua

    def _rollover_locked(self) -> bool:
        cur = _utc_month_key(self._now())
        if cur == self._month:
            return False
        self._month = cur
        self._used = 0
        self._brave_limit = None
        self._brave_remaining = None
        self._brave_reset_at = None
        return True

    def _save_locked(self) -> None:
        if self._path is None:
            return
        payload = {
            "month": self._month,
            "monthly_limit": self._monthly_limit,
            "used": self._used,
            "brave_limit": self._brave_limit,
            "brave_remaining": self._brave_remaining,
            "brave_reset_at": self._brave_reset_at,
            "updated_at": self._updated_at,
        }
        try:
            parent = self._path.parent
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
            tmp = self._path.with_name(f".{self._path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            os.replace(tmp, self._path)
            try:
                os.chmod(self._path, 0o600)
            except OSError:
                pass
        except OSError:
            pass

    def record_search(self, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Record one completed web search and optionally sync Brave rate-limit headers."""
        with self._lock:
            self._rollover_locked()
            now_s = int(self._now())
            self._used += 1
            self._updated_at = now_s
            hdr_limit = _parse_brave_monthly_header_int(headers, "x-ratelimit-limit")
            hdr_rem = _parse_brave_monthly_header_int(headers, "x-ratelimit-remaining")
            hdr_reset = _parse_brave_monthly_header_int(headers, "x-ratelimit-reset")
            if hdr_reset is not None and hdr_reset > 0:
                self._brave_reset_at = now_s + hdr_reset
            if hdr_limit is not None and hdr_limit > 0 and hdr_rem is not None:
                self._brave_limit = hdr_limit
                self._brave_remaining = min(hdr_rem, hdr_limit)
            self._save_locked()
            return self._snapshot_locked()

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply user updates (`monthly_limit`, `used`, `reset`)."""
        if not isinstance(patch, dict):
            raise RequestError(400, "web quota patch must be a JSON object")
        allowed = {"monthly_limit", "used", "reset"}
        unknown = [k for k in patch if k not in allowed]
        if unknown:
            raise RequestError(400, f"unknown web field(s): {', '.join(sorted(unknown))}")

        new_limit: int | None = None
        if "monthly_limit" in patch:
            raw_lim = patch["monthly_limit"]
            if isinstance(raw_lim, bool) or not isinstance(raw_lim, int) or not (0 <= raw_lim <= MAX_MONTHLY_SEARCH_LIMIT):
                raise RequestError(400, f"monthly_limit must be an integer in [0, {MAX_MONTHLY_SEARCH_LIMIT}]")
            new_limit = raw_lim

        new_used: int | None = None
        if "used" in patch:
            raw_used = patch["used"]
            if isinstance(raw_used, bool) or not isinstance(raw_used, int) or not (0 <= raw_used <= MAX_MONTHLY_SEARCH_LIMIT):
                raise RequestError(400, f"used must be an integer in [0, {MAX_MONTHLY_SEARCH_LIMIT}]")
            new_used = raw_used

        do_reset = False
        if "reset" in patch:
            if type(patch["reset"]) is not bool:
                raise RequestError(400, "reset must be a boolean")
            do_reset = patch["reset"]

        with self._lock:
            self._rollover_locked()
            if new_limit is not None:
                self._monthly_limit = new_limit
            if do_reset:
                self._used = 0
                self._brave_limit = None
                self._brave_remaining = None
            if new_used is not None:
                self._used = new_used
                self._brave_limit = None
                self._brave_remaining = None
            self._updated_at = int(self._now())
            self._save_locked()
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        now = self._now()
        reset_at = self._brave_reset_at if (self._brave_reset_at and self._brave_reset_at > now) else _next_month_reset_epoch(now)
        if self._brave_limit is not None and self._brave_limit > 0 and self._brave_remaining is not None:
            limit_val: int | None = self._brave_limit
            remaining_val: int | None = max(0, self._brave_remaining)
            used_val = max(0, self._brave_limit - remaining_val)
            source = "brave_headers"
        else:
            limit_val = self._monthly_limit if self._monthly_limit > 0 else None
            used_val = self._used
            remaining_val = max(0, limit_val - used_val) if limit_val is not None else None
            source = "tracked"
        return {
            "month": self._month,
            "used": used_val,
            "limit": limit_val,
            "remaining": remaining_val,
            "source": source,
            "reset_at": reset_at,
            "monthly_limit": self._monthly_limit,
            "tracked_used": self._used,
            "updated_at": self._updated_at,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return current monthly usage and remaining quota."""
        with self._lock:
            if self._rollover_locked():
                self._save_locked()
            return self._snapshot_locked()


class WebToolExecutor:
    """Bounded, leak-free executor for `web_search` and `web_fetch`."""

    def __init__(
        self,
        config: WebToolsConfig | None = None,
        *,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT_TOOLS,
    ) -> None:
        self._config = config or WebToolsConfig()
        self._max_concurrent = max(1, int(max_concurrent))
        self._sem = threading.BoundedSemaphore(self._max_concurrent)
        if self._config.usage_path is _UNSET:
            # Persist to disk by default unless a synthetic test passed an isolated `env` dict without an explicit path.
            if self._config.env is None:
                resolved_usage: Path | None = default_web_usage_path(None)
            elif (self._config.env.get("LAMQ_WEB_USAGE_PATH") or "").strip():
                resolved_usage = default_web_usage_path(self._config.env)
            else:
                resolved_usage = None
        elif self._config.usage_path is None:
            resolved_usage = None
        else:
            resolved_usage = Path(self._config.usage_path).expanduser()
        self._quota = SearchQuotaTracker(path=resolved_usage)

    def quota_snapshot(self) -> dict[str, Any]:
        """Return current monthly Brave search usage and remaining quota."""
        return self._quota.snapshot()

    def update_search_quota(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Update monthly Brave search limit or reset/adjust tracked usage."""
        return self._quota.update(patch)

    def describe(self) -> dict[str, Any]:
        """Return the `GET /v1/tools` descriptor payload."""
        desc = describe_tools(self._config)
        desc["web_search_quota"] = self._quota.snapshot()
        return desc

    def _acquire_slot(self, cancel_event: threading.Event | None) -> bool:
        deadline = time.monotonic() + SEMAPHORE_ACQUIRE_TIMEOUT
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise _ToolCancelledError("aborted")
            if self._sem.acquire(blocking=False):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if self._sem.acquire(blocking=True, timeout=min(CANCEL_POLL_SECONDS, remaining)):
                return True

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str | None,
        *,
        call_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Validate envelope, acquire bounded concurrency slot, execute tool, and return JSON dict."""
        if not isinstance(name, str) or name not in TOOL_NAMES:
            raise RequestError(404, f"unknown tool: {name}")

        parsed_args: dict[str, Any]
        if arguments is None:
            parsed_args = {}
        elif isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                parsed_args = {}
            else:
                try:
                    loaded = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise RequestError(400, f"arguments must be valid JSON: {exc.msg}") from exc
                if not isinstance(loaded, dict):
                    raise RequestError(400, "arguments must be a JSON object")
                parsed_args = loaded
        elif isinstance(arguments, dict):
            parsed_args = arguments
        else:
            raise RequestError(400, "arguments must be a JSON object or JSON string")

        try:
            acquired = self._acquire_slot(cancel_event)
        except _ToolCancelledError:
            return ToolExecutionResult(
                name=name,
                ok=False,
                content=f"{name} failed: aborted",
                error="aborted",
                details={"aborted": True},
            ).to_dict(call_id=call_id)

        if not acquired:
            raise RequestError(429, "too many concurrent tool calls", "rate_limit_error")

        try:
            if name == "web_search":
                res = self.web_search(parsed_args, cancel_event=cancel_event)
            else:
                res = self.web_fetch(parsed_args, cancel_event=cancel_event)
            return res.to_dict(call_id=call_id)
        finally:
            self._sem.release()

    def _run_brave_api_search(
        self,
        backend: SearchBackendInfo,
        *,
        query: str,
        count: int | None,
        include_sites: list[str],
        exclude_sites: list[str],
        operators: bool | None,
        cancel_event: threading.Event | None,
    ) -> list[dict[str, str]]:
        assert backend.api_key is not None
        base = (backend.base_url or DEFAULT_BRAVE_BASE_URL).rstrip("/")
        params: dict[str, str] = {
            "q": query,
            "result_filter": "web",
            "count": str(count if count is not None else DEFAULT_SEARCH_COUNT),
            "text_decorations": "false",
        }
        if operators is not None:
            params["operators"] = "true" if operators else "false"
        goggles = _build_brave_goggles(include_sites, exclude_sites)
        if goggles is not None:
            params["goggles"] = goggles

        url = f"{base}/res/v1/web/search?{urlencode(params)}"
        status, reason, hdrs, raw_body = _http_request_direct(
            method="GET",
            url=url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip, deflate",
                "User-Agent": _USER_AGENT,
                "X-Subscription-Token": backend.api_key,
            },
            body=None,
            timeout_seconds=self._config.timeout_seconds,
            connect_timeout_seconds=self._config.connect_timeout_seconds,
            read_timeout_seconds=self._config.read_timeout_seconds,
            max_wire_bytes=MAX_SEARCH_RESPONSE_BYTES,
            max_decompressed_bytes=MAX_SEARCH_RESPONSE_BYTES * 2,
            cancel_event=cancel_event,
            ssl_context=self._config.ssl_context,
        )
        if status >= 400:
            snippet = raw_body.decode("utf-8", errors="replace").strip()[:300]
            msg = f"Brave Search API HTTP {status} {reason}".strip()
            if snippet and "<html" not in snippet.lower():
                msg = f"{msg}: {snippet}"
            raise _ToolRuntimeError(msg)
        self._quota.record_search(hdrs)
        try:
            return reduce_brave_web_results(raw_body)
        except Exception as exc:
            raise _ToolRuntimeError(f"invalid Brave Search API response: {exc}") from exc

    def _run_bxs_http_search(
        self,
        backend: SearchBackendInfo,
        *,
        query: str,
        count: int | None,
        include_sites: list[str],
        exclude_sites: list[str],
        operators: bool | None,
        cancel_event: threading.Event | None,
    ) -> list[dict[str, str]]:
        assert backend.serve_url is not None
        payload: dict[str, Any] = {"query": query}
        if count is not None:
            payload["count"] = count
        if include_sites:
            payload["include_sites"] = include_sites
        if exclude_sites:
            payload["exclude_sites"] = exclude_sites
        if operators is not None:
            payload["operators"] = operators

        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        }
        if backend.serve_token:
            headers["Authorization"] = f"Bearer {backend.serve_token}"

        status, reason, _hdrs, raw_body = _http_request_direct(
            method="POST",
            url=backend.serve_url,
            headers=headers,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout_seconds=self._config.timeout_seconds,
            connect_timeout_seconds=self._config.connect_timeout_seconds,
            read_timeout_seconds=self._config.read_timeout_seconds,
            max_wire_bytes=MAX_SEARCH_RESPONSE_BYTES,
            max_decompressed_bytes=MAX_SEARCH_RESPONSE_BYTES * 2,
            cancel_event=cancel_event,
            ssl_context=self._config.ssl_context,
        )
        if status >= 400:
            snippet = raw_body.decode("utf-8", errors="replace").strip()[:300]
            msg = f"bxs serve HTTP {status} {reason}".strip()
            if snippet and "<html" not in snippet.lower():
                msg = f"{msg}: {snippet}"
            raise _ToolRuntimeError(msg)
        self._quota.record_search()
        try:
            return reduce_brave_web_results(raw_body)
        except Exception as exc:
            raise _ToolRuntimeError(f"invalid bxs serve response: {exc}") from exc

    def _run_cli_search(
        self,
        backend: SearchBackendInfo,
        *,
        query: str,
        count: int | None,
        include_sites: list[str],
        exclude_sites: list[str],
        operators: bool | None,
        cancel_event: threading.Event | None,
    ) -> list[dict[str, str]]:
        assert backend.binary_path is not None
        if backend.backend == "bxs_cli":
            argv = [backend.binary_path, "search"]
            if count is not None:
                argv.append(f"--count={count}")
            for site in include_sites:
                argv.append(f"--include-site={site}")
            for site in exclude_sites:
                argv.append(f"--exclude-site={site}")
            if operators is not None:
                argv.append(f"--operators={'true' if operators else 'false'}")
            argv.extend(["--", query])
        else:
            argv = [backend.binary_path, "web", "--result-filter", "web"]
            if count is not None:
                argv.extend(["--count", str(count)])
            for site in include_sites:
                argv.extend(["--include-site", site])
            for site in exclude_sites:
                argv.extend(["--exclude-site", site])
            if operators is not None:
                argv.extend(["--operators", "true" if operators else "false"])
            argv.extend(["--", query])

        rc, stdout_bytes, stderr_bytes = _run_subprocess_cancellable(
            argv,
            timeout=self._config.timeout_seconds,
            cancel_event=cancel_event,
            env=self._config.env,
        )
        if rc != 0:
            err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise _ToolRuntimeError(err_text or f"{backend.backend} exited with status {rc}")
        self._quota.record_search()
        if not stdout_bytes.strip():
            return []
        try:
            return reduce_brave_web_results(stdout_bytes)
        except Exception as exc:
            raise _ToolRuntimeError(f"invalid search CLI JSON output: {exc}") from exc

    def web_search(
        self,
        params: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecutionResult:
        """Execute `web_search` and return compact `{title, url, description}` JSON."""
        t0 = time.monotonic()
        raw_query = params.get("query") if isinstance(params, dict) else ""
        query_label = raw_query.strip() if isinstance(raw_query, str) else ""
        backend = detect_search_backend(self._config)

        try:
            query, count, include_sites, exclude_sites, operators = _validate_search_params(params)
            query_label = query
            if not backend.available or backend.backend is None:
                raise _ToolRuntimeError(backend.reason or "web_search backend is not configured")

            if backend.backend == "brave_api":
                results = self._run_brave_api_search(
                    backend,
                    query=query,
                    count=count,
                    include_sites=include_sites,
                    exclude_sites=exclude_sites,
                    operators=operators,
                    cancel_event=cancel_event,
                )
            elif backend.backend == "bxs_http":
                results = self._run_bxs_http_search(
                    backend,
                    query=query,
                    count=count,
                    include_sites=include_sites,
                    exclude_sites=exclude_sites,
                    operators=operators,
                    cancel_event=cancel_event,
                )
            else:
                results = self._run_cli_search(
                    backend,
                    query=query,
                    count=count,
                    include_sites=include_sites,
                    exclude_sites=exclude_sites,
                    operators=operators,
                    cancel_event=cancel_event,
                )
        except _ToolCancelledError:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return ToolExecutionResult(
                name="web_search",
                ok=False,
                content="web_search failed: aborted",
                error="aborted",
                details={
                    "query": query_label,
                    "result_count": 0,
                    "truncated": False,
                    "backend": backend.backend,
                    "aborted": True,
                    "elapsed_ms": elapsed_ms,
                },
            )
        except _ToolRuntimeError as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            msg = str(exc)
            return ToolExecutionResult(
                name="web_search",
                ok=False,
                content=f"web_search failed: {msg}",
                error=msg,
                details={
                    "query": query_label,
                    "result_count": 0,
                    "truncated": False,
                    "backend": backend.backend,
                    "elapsed_ms": elapsed_ms,
                },
            )

        text, truncated, out_bytes, total_bytes = _serialize_search_results(
            results,
            max_lines=self._config.max_lines,
            max_bytes=self._config.max_bytes,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return ToolExecutionResult(
            name="web_search",
            ok=True,
            content=text,
            error=None,
            details={
                "query": query,
                "result_count": len(results),
                "truncated": truncated,
                "backend": backend.backend,
                "output_bytes": out_bytes,
                "total_bytes": total_bytes,
                "elapsed_ms": elapsed_ms,
            },
        )

    def web_fetch(
        self,
        params: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecutionResult:
        """Fetch an HTTP(S) URL with strict SSRF protection and convert HTML to compact markdown."""
        t0 = time.monotonic()
        raw_url = params.get("url") if isinstance(params, dict) else ""
        url_label = raw_url.strip() if isinstance(raw_url, str) else ""

        try:
            unknown = sorted(set(params) - {"url"})
            if unknown:
                raise _ToolRuntimeError(f"unknown parameters: {', '.join(unknown)}")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise _ToolRuntimeError("url must be a non-empty string")

            current_url = _rewrite_github_blob_url(raw_url.strip())
            deadline = time.monotonic() + self._config.timeout_seconds
            redirects = 0
            status_code = 0
            reason_phrase = ""
            content_type = ""
            body_bytes = b""

            while True:
                _check_cancelled(cancel_event)
                scheme, hostname, port, pinned_ip = validate_public_url(
                    current_url,
                    resolve_fn=self._config.resolve_fn,
                )
                parsed = urlsplit(current_url)
                target_path = parsed.path or "/"
                if parsed.query:
                    target_path = f"{target_path}?{parsed.query}"

                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise _ToolRuntimeError("request timed out")

                conn = _PinnedHTTPConnection(
                    pinned_ip=pinned_ip,
                    tls_hostname=hostname,
                    port=port,
                    use_tls=(scheme == "https"),
                    connect_timeout=min(self._config.connect_timeout_seconds, rem),
                    ssl_context=self._config.ssl_context,
                )
                resp: http.client.HTTPResponse | None = None
                try:
                    conn.putrequest("GET", target_path, skip_host=True, skip_accept_encoding=True)
                    conn.putheader("Host", _format_host_header(scheme, hostname, port))
                    conn.putheader("User-Agent", _USER_AGENT)
                    conn.putheader(
                        "Accept",
                        "text/html, application/xhtml+xml, application/json, text/plain;q=0.9, */*;q=0.1",
                    )
                    conn.putheader("Accept-Encoding", "gzip, deflate")
                    conn.putheader("Connection", "close")
                    conn.endheaders()

                    rem_after_req = deadline - time.monotonic()
                    if rem_after_req <= 0:
                        raise _ToolRuntimeError("request timed out")
                    _wait_socket_readable(
                        conn.sock,
                        deadline=deadline,
                        read_timeout=self._config.read_timeout_seconds,
                        cancel_event=cancel_event,
                    )
                    rem_after_req = deadline - time.monotonic()
                    if rem_after_req <= 0:
                        raise _ToolRuntimeError("request timed out")
                    if conn.sock is not None:
                        conn.sock.settimeout(
                            max(0.01, min(self._config.read_timeout_seconds, rem_after_req))
                        )
                    resp = conn.getresponse()
                    status_code = resp.status
                    reason_phrase = resp.reason or ""
                    content_type = resp.getheader("Content-Type") or ""

                    if status_code in (301, 302, 303, 307, 308):
                        location = resp.getheader("Location")
                        if not location:
                            raise _ToolRuntimeError(f"HTTP {status_code} redirect without Location header")
                        if redirects >= self._config.max_redirects:
                            raise _ToolRuntimeError(f"too many redirects (max {self._config.max_redirects})")
                        redirects += 1
                        current_url = _rewrite_github_blob_url(urljoin(current_url, location.strip()))
                        continue

                    body_bytes = _read_bounded_response(
                        resp,
                        conn,
                        max_wire_bytes=self._config.max_fetch_bytes,
                        max_decompressed_bytes=self._config.max_decompressed_bytes,
                        read_timeout=self._config.read_timeout_seconds,
                        deadline=deadline,
                        cancel_event=cancel_event,
                    )
                    break
                except (_ToolRuntimeError, _ToolCancelledError):
                    raise
                except TimeoutError:
                    raise _ToolRuntimeError("request timed out") from None
                except ssl.SSLError as exc:
                    raise _ToolRuntimeError(f"TLS error: {exc}") from exc
                except (OSError, http.client.HTTPException) as exc:
                    raise _ToolRuntimeError(str(exc)) from exc
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except Exception:
                            pass
                    try:
                        conn.close()
                    except Exception:
                        pass

            is_html = "html" in content_type.lower()
            if status_code >= 400:
                reason = f"HTTP {status_code} {reason_phrase}".strip()
                if not is_html and _is_binary_content(content_type, body_bytes) is None:
                    snippet = _decode_body(body_bytes, content_type).strip()[:MAX_ERROR_SNIPPET_CHARS]
                    if snippet:
                        reason = f"{reason}\n{snippet}"
                raise _ToolRuntimeError(reason)

            binary_mime = _is_binary_content(content_type, body_bytes)
            if binary_mime is not None:
                raise _ToolRuntimeError(f"unsupported binary content-type: {binary_mime}")

            decoded = _decode_body(body_bytes, content_type)
            raw_bytes = len(body_bytes)
            raw_chars = len(decoded)
            converted = html_to_markdown(decoded) if is_html else decoded
            trunc = truncate_head(
                converted,
                max_lines=self._config.max_lines,
                max_bytes=self._config.max_bytes,
            )

            if trunc.first_line_exceeds_limit:
                sliced = _utf8_head_slice(converted, self._config.max_bytes)
                sliced_bytes = len(sliced.encode("utf-8"))
                out_text = (
                    f"{sliced}\n\n"
                    f"[Output truncated: showing {format_size(sliced_bytes)} "
                    f"of {format_size(trunc.total_bytes)}.]"
                )
                out_bytes = len(out_text.encode("utf-8"))
                truncated = True
            elif trunc.truncated:
                omitted_lines = trunc.total_lines - trunc.output_lines
                omitted_bytes = trunc.total_bytes - trunc.output_bytes
                out_text = (
                    f"{trunc.content}\n\n"
                    f"[Output truncated: showing {trunc.output_lines} of {trunc.total_lines} lines "
                    f"({format_size(trunc.output_bytes)} of {format_size(trunc.total_bytes)}). "
                    f"{omitted_lines} lines ({format_size(omitted_bytes)}) omitted.]"
                )
                out_bytes = len(out_text.encode("utf-8"))
                truncated = True
            else:
                out_text = trunc.content
                out_bytes = trunc.output_bytes
                truncated = False

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return ToolExecutionResult(
                name="web_fetch",
                ok=True,
                content=out_text,
                error=None,
                details={
                    "url": url_label,
                    "final_url": current_url,
                    "status_code": status_code,
                    "content_type": content_type,
                    "raw_bytes": raw_bytes,
                    "raw_chars": raw_chars,
                    "output_bytes": out_bytes,
                    "output_chars": len(out_text),
                    "truncated": truncated,
                    "elapsed_ms": elapsed_ms,
                },
            )
        except _ToolCancelledError:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return ToolExecutionResult(
                name="web_fetch",
                ok=False,
                content="web_fetch failed: aborted",
                error="aborted",
                details={
                    "url": url_label,
                    "final_url": url_label,
                    "content_type": "",
                    "raw_bytes": 0,
                    "output_bytes": 0,
                    "truncated": False,
                    "aborted": True,
                    "elapsed_ms": elapsed_ms,
                },
            )
        except _ToolRuntimeError as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            msg = str(exc)
            return ToolExecutionResult(
                name="web_fetch",
                ok=False,
                content=f"web_fetch failed: {msg}",
                error=msg,
                details={
                    "url": url_label,
                    "final_url": url_label,
                    "content_type": "",
                    "raw_bytes": 0,
                    "output_bytes": 0,
                    "truncated": False,
                    "elapsed_ms": elapsed_ms,
                },
            )


__all__ = [
    "BLOCKED_HOSTS",
    "CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_BRAVE_BASE_URL",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_CONCURRENT_TOOLS",
    "DEFAULT_MAX_LINES",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_DECOMPRESSED_BYTES",
    "MAX_FETCH_BYTES",
    "MAX_HTML_PARSE_CHARS",
    "MAX_REDIRECTS",
    "READ_TIMEOUT_SECONDS",
    "SearchBackendInfo",
    "TOOL_NAMES",
    "ToolExecutionResult",
    "TruncationResult",
    "WebToolExecutor",
    "WebToolsConfig",
    "describe_tools",
    "detect_search_backend",
    "format_size",
    "html_to_markdown",
    "reduce_brave_web_results",
    "truncate_head",
    "validate_public_url",
    "web_fetch_schema",
    "web_search_schema",
]
