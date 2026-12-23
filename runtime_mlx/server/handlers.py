"""HTTP request handler and server context for `lamq6 serve`."""

from __future__ import annotations

import hmac
import io
import json
import re
import select
import socket
import threading
import time
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

from ..common.capacity import normalize_capacity
from ..common.sysmem import read_system_memory
from ..mistral5 import FORMATS as NANO_FORMATS
from .management import TRANSITION_PHASES, _release_engine_memory, build_catalog_payload
from .protocols import (
    EFFORTS,
    ClientGone,
    RequestError,
    _is_loopback,
    _qwen4_effort,
    anthropic_to_openai,
    format_anthropic_message,
    format_chat_completion,
    format_responses_object,
    responses_to_openai,
    server_log,
)
from .runs import engine_vision_supported
from .sse import SSEWriter, stream_anthropic_message, stream_chat_completion, stream_responses_api
from .static_ui import UI_DIR, UI_HEADERS, UI_PAGE, read_ui_asset

MAX_REQUEST_BYTES = 1 << 20
MAX_TOOL_REQUEST_BYTES = 64 * 1024
MAX_CONVERSATION_REQUEST_BYTES = 16 * 1024 * 1024
MAX_CONNECTIONS = 64
REQUEST_TIMEOUT = 15
_TOOL_DISCONNECT_JOIN_TIMEOUT = 2.0
_TOOL_EXECUTE_KEYS: frozenset[str] = frozenset({"name", "arguments", "call_id"})
MODEL_ALIAS = "Qwen4"
NANO_MODEL_ALIAS = "Mistral5-Nano"
_HTTP_AUTHORITY = re.compile(r"(?:[A-Za-z0-9._-]+|\[[A-Fa-f0-9:.]+\])(?::[0-9]+)?")

_UTILITY_ROUTES = {"/apply-template": "render", "/tokenize": "tokenize"}
_API_ROUTES = {
    "/v1/chat/completions": "chat",
    "/chat/completions": "chat",
    "/v1/messages": "messages",
    "/messages": "messages",
    "/v1/responses": "responses",
    "/responses": "responses",
}
_COMPLETE_FORMATTERS = {
    "chat": format_chat_completion,
    "messages": format_anthropic_message,
    "responses": format_responses_object,
}
_STREAM_WRITERS = {
    "chat": stream_chat_completion,
    "messages": stream_anthropic_message,
    "responses": stream_responses_api,
}


def _is_tailscale_host(hostname: str | None) -> bool:
    """Return True if `hostname` is a well-formed multi-label Tailscale MagicDNS (`*.ts.net`) host."""
    if not hostname or not hostname.endswith(".ts.net"):
        return False
    if hostname.startswith(".") or ".." in hostname:
        return False
    labels = hostname.split(".")
    if len(labels) < 3:
        return False
    return all(bool(lbl) and not lbl.startswith("-") and not lbl.endswith("-") for lbl in labels)


def _parse_conversation_subroute(raw_path: str) -> tuple[str | None, str | None]:
    """Extract `(conversation_id, subroute)` for `/v1/conversations/{id}[/runs[/active]]`."""
    cleaned = raw_path[:-1] if raw_path.endswith("/") and len(raw_path) > 1 else raw_path
    for prefix in ("/v1/conversations/", "/conversations/"):
        if not cleaned.startswith(prefix):
            continue
        tail = cleaned[len(prefix) :]
        if not tail:
            return None, None
        parts = tail.split("/")
        decoded = unquote(parts[0])
        if not decoded or "/" in decoded or "\x00" in decoded:
            raise RequestError(400, "invalid conversation id")
        if len(parts) == 1:
            return decoded, ""
        sub = "/".join(parts[1:])
        if sub in ("runs", "runs/active"):
            return decoded, sub
        return None, None
    return None, None


def _parse_conversation_item_id(raw_path: str) -> str | None:
    """Extract `{id}` from `/v1/conversations/{id}` or `/conversations/{id}`, returning `None` if not an item route."""
    cid, sub = _parse_conversation_subroute(raw_path)
    return cid if sub == "" else None


def _parse_run_route(raw_path: str) -> tuple[str | None, str | None]:
    """Extract `(run_id, subroute)` for `/v1/runs/{run_id}[/events|/cancel]`."""
    cleaned = raw_path[:-1] if raw_path.endswith("/") and len(raw_path) > 1 else raw_path
    for prefix in ("/v1/runs/", "/runs/"):
        if not cleaned.startswith(prefix):
            continue
        tail = cleaned[len(prefix) :]
        if not tail:
            return None, None
        parts = tail.split("/")
        decoded = unquote(parts[0])
        if not decoded or "/" in decoded or "\x00" in decoded:
            raise RequestError(400, "invalid run id")
        if len(parts) == 1:
            return decoded, ""
        if len(parts) == 2 and parts[1] in ("events", "cancel"):
            return decoded, parts[1]
        return None, None
    return None, None


def _parse_after_seq(query: str, last_event_id: str | None) -> int:
    """Parse non-negative SSE resume cursor from `?after=<int>` or `Last-Event-ID` header."""
    qs = parse_qs(query, keep_blank_values=True)
    if "after" in qs:
        raw = qs["after"][0].strip()
        if not raw or not raw.isascii() or not raw.isdigit():
            raise RequestError(400, "after must be a non-negative integer")
        return int(raw)
    if last_event_id is not None:
        raw_hdr = last_event_id.strip()
        if raw_hdr:
            if not raw_hdr.isascii() or not raw_hdr.isdigit():
                raise RequestError(400, "Last-Event-ID must be a non-negative integer")
            return int(raw_hdr)
    return 0


class _DeadlineSocketIO(io.RawIOBase):
    """Raw socket reader enforcing a total wall-clock request deadline with zero Timer threads."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        self._sock = sock
        self._deadline: float | None = deadline

    def readable(self) -> bool:
        return True

    def disarm(self, socket_timeout: float | None = REQUEST_TIMEOUT) -> None:
        self._deadline = None
        try:
            self._sock.settimeout(socket_timeout)
        except OSError:
            pass

    def readinto(self, b: Any) -> int:
        dl = self._deadline
        if dl is not None:
            rem = dl - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("request deadline exceeded")
            self._sock.settimeout(rem)
        try:
            return self._sock.recv_into(b)
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutError("request deadline exceeded") from exc


@dataclass
class ServerContext:
    """Immutable configuration and shared admission state bound to a `RequestHandler` class."""

    state: Any
    model_id: str
    loopback: bool
    ui: bool
    ui_dir: Path
    expected_auth: bytes | None
    expected_xkey: bytes | None
    clear_cache_fn: Callable[[Any], dict[str, int]]
    lifecycle: Any = None
    hf_home: str | None = None
    conversation_store: Any = None
    tool_executor: Any = None
    connector_manager: Any = None
    run_manager: Any = None
    _sem_lock: threading.Lock = field(default_factory=threading.Lock)
    _sem_holder: list[tuple[int, threading.BoundedSemaphore]] = field(default_factory=list)
    _aux_lock: threading.Lock = field(default_factory=threading.Lock)
    _tool_sem_holder: list[tuple[int, threading.BoundedSemaphore]] = field(default_factory=list)

    @property
    def current_model_id(self) -> str:
        sid = getattr(self.state, "model_id", None)
        return str(sid) if sid else self.model_id

    @property
    def model_ids(self) -> tuple[str, ...]:
        """Keep the primary ID first for clients that track checkpoint changes."""
        mid = self.current_model_id
        eng = getattr(self.state, "engine", None)
        alias = NANO_MODEL_ALIAS if getattr(eng, "fmt", None) in NANO_FORMATS else MODEL_ALIAS
        return (mid,) if mid == alias else (mid, alias)

    def get_semaphore(self) -> threading.BoundedSemaphore:
        """Return the generation concurrency semaphore sized to the attached engine."""
        eng = self.state.engine
        mc = max(1, int(getattr(eng, "max_concurrent", 1))) if eng is not None else 1
        with self._sem_lock:
            if not self._sem_holder or self._sem_holder[0][0] != mc:
                self._sem_holder[:] = [(mc, threading.BoundedSemaphore(mc))]
            return self._sem_holder[0][1]

    def get_conversation_store(self) -> Any:
        """Lazily initialize the SQLite conversation store on first `/v1/conversations` request."""
        if self.conversation_store is not None:
            return self.conversation_store
        with self._aux_lock:
            if self.conversation_store is None:
                from .conversations import ConversationStore

                self.conversation_store = ConversationStore()
            return self.conversation_store

    def get_tool_executor(self) -> Any:
        """Lazily initialize the web tool executor on first `/v1/tools` request."""
        if self.tool_executor is not None:
            return self.tool_executor
        with self._aux_lock:
            if self.tool_executor is None:
                from .web_tools import WebToolExecutor

                self.tool_executor = WebToolExecutor()
            return self.tool_executor

    def get_connector_manager(self) -> Any:
        """Lazily initialize the read-only local connector manager."""
        if self.connector_manager is not None:
            return self.connector_manager
        with self._aux_lock:
            if self.connector_manager is None:
                from .connectors import ConnectorManager

                self.connector_manager = ConnectorManager()
            return self.connector_manager

    def describe_all_tools(self) -> dict[str, Any]:
        """Merge web tool descriptors with local connector tools and availability summary."""
        web_desc = self.get_tool_executor().describe()
        web_desc_dict = web_desc if isinstance(web_desc, dict) else {}
        raw_web_tools = web_desc_dict.get("tools")
        web_search_ready = bool(web_desc_dict.get("web_search_ready", False))

        merged_tools: list[dict[str, Any]] = []
        if isinstance(raw_web_tools, list):
            for entry in raw_web_tools:
                if isinstance(entry, dict):
                    item = dict(entry)
                    item.setdefault("connector", "web")
                    merged_tools.append(item)
        else:
            for schema in web_desc_dict.get("openai_tools") or ():
                if not isinstance(schema, dict):
                    continue
                fn = schema.get("function") if isinstance(schema.get("function"), dict) else {}
                name = str(fn.get("name") or "")
                if not name:
                    continue
                merged_tools.append({
                    "name": name,
                    "connector": "web",
                    "available": True,
                    "backend": "stub",
                    "reason": None,
                    "schema": schema,
                })

        conn_mgr = self.get_connector_manager()
        for entry in conn_mgr.connector_tool_entries():
            if isinstance(entry, dict):
                merged_tools.append(dict(entry))

        openai_tools = [
            entry["schema"]
            for entry in merged_tools
            if entry.get("available") and isinstance(entry.get("schema"), dict)
        ]
        conn_status = conn_mgr.connector_status()
        web_avail = any(
            entry.get("connector") == "web" and entry.get("available")
            for entry in merged_tools
        )
        web_quota = web_desc_dict.get("web_search_quota")
        connectors_summary: dict[str, Any] = {
            "web": {
                "enabled": True,
                "available": web_avail,
                "web_search_ready": web_search_ready,
                "reason": None if web_avail else "Web tools are unavailable",
                "quota": web_quota if isinstance(web_quota, dict) else None,
            },
            "mail": conn_status.get(
                "mail",
                {"enabled": False, "available": False, "reason": "Mail connector is disabled"},
            ),
            "folders": conn_status.get(
                "folders",
                {"enabled": False, "available": False, "reason": "Local Folders connector is disabled"},
            ),
        }
        return {
            "object": "list",
            "tools": merged_tools,
            "openai_tools": openai_tools,
            "web_search_ready": web_search_ready,
            "web_search_quota": web_quota if isinstance(web_quota, dict) else None,
            "connectors": connectors_summary,
        }

    def execute_tool(
        self,
        name: str,
        arguments: Any,
        *,
        call_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Dispatch a tool execution to the local connector manager or web tool executor."""
        conn_mgr = self.get_connector_manager()
        if conn_mgr.has_tool(name):
            return conn_mgr.execute(
                name,
                arguments,
                call_id=call_id,
                cancel_event=cancel_event,
            )
        return self.get_tool_executor().execute(
            name,
            arguments,
            call_id=call_id,
            cancel_event=cancel_event,
        )

    def get_tool_semaphore(self) -> threading.BoundedSemaphore:
        """Return the bounded tool concurrency semaphore (completely independent of model generation)."""
        executor = self.get_tool_executor()
        raw_mc = getattr(executor, "max_concurrent", None)
        if raw_mc is None:
            raw_mc = getattr(executor, "_max_concurrent", 4)
        mc = max(1, int(raw_mc or 4))
        with self._aux_lock:
            if not self._tool_sem_holder or self._tool_sem_holder[0][0] != mc:
                self._tool_sem_holder[:] = [(mc, threading.BoundedSemaphore(mc))]
            return self._tool_sem_holder[0][1]

    def get_run_manager(self) -> Any:
        """Lazily initialize the server-managed resumable run coordinator."""
        if self.run_manager is not None:
            return self.run_manager
        with self._aux_lock:
            if self.run_manager is None:
                from .runs import RunManager

                self.run_manager = RunManager()
            return self.run_manager

    def has_active_run(self) -> bool:
        mgr = self.run_manager
        return bool(mgr is not None and mgr.has_active_run())

    def active_run_id_for(self, conversation_id: str) -> str | None:
        mgr = self.run_manager
        return mgr.active_run_id_for(conversation_id) if mgr is not None else None

    def active_run_snapshot_for(self, conversation_id: str) -> dict[str, Any] | None:
        mgr = self.run_manager
        return mgr.active_run_snapshot_for(conversation_id) if mgr is not None else None

    def close_runs(self) -> None:
        """Cancel any active background run and join its worker thread cleanly."""
        with self._aux_lock:
            mgr = self.run_manager
        if mgr is not None:
            close_fn = getattr(mgr, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def close(self) -> None:
        """Close optional auxiliary resources cleanly on server shutdown."""
        self.close_runs()
        with self._aux_lock:
            store = self.conversation_store
        if store is not None:
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    @staticmethod
    def max_body_for(eng: Any) -> int:
        max_body = MAX_REQUEST_BYTES
        fmt = getattr(eng, "fmt", None) if eng is not None else None
        if eng is not None and (getattr(eng, "is_qwen4", False) or fmt == "qwen4-packed-1" or fmt in NANO_FORMATS):
            from ..vision_common import MAX_IMAGE_BYTES

            max_body += 4 * ((MAX_IMAGE_BYTES + 2) // 3)
        return max_body


class RequestHandler(BaseHTTPRequestHandler):
    """Top-level HTTP/1.1 request handler for inference, utility, status, and UI routes."""

    protocol_version = "HTTP/1.1"
    server_version = "lamq6-serve"
    timeout = REQUEST_TIMEOUT
    ctx: ServerContext  # Bound on per-server subclass by `make_handler`.

    def setup(self) -> None:
        super().setup()
        old_rfile = self.rfile
        try:
            old_rfile.close()
        except Exception:
            pass
        self._deadline_io = _DeadlineSocketIO(
            self.connection,
            time.monotonic() + float(self.timeout or REQUEST_TIMEOUT),
        )
        buf_sz = self.rbufsize if self.rbufsize > 0 else io.DEFAULT_BUFFER_SIZE
        self.rfile = io.BufferedReader(self._deadline_io, buffer_size=buf_sz)

    def _disarm_deadline(self, socket_timeout: float | None = REQUEST_TIMEOUT) -> None:
        dio = getattr(self, "_deadline_io", None)
        if dio is not None:
            dio.disarm(socket_timeout)

    def handle(self) -> None:
        try:
            self.handle_one_request()
        except (TimeoutError, socket.timeout, OSError):
            pass
        finally:
            self._disarm_deadline()
            self.close_connection = True

    def log_message(self, fmt, *a) -> None:
        pass

    def _json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, etype: str = "invalid_request_error") -> None:
        self._json(status, {"error": {"message": message, "type": etype, "code": status}})

    def _gone(self) -> bool:
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _check_host_and_origin(self, require_key: bool, *, is_ui_asset: bool = False) -> bool:
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        sites = [s.strip().lower() for s in self.headers.get_all("Sec-Fetch-Site", [])]
        if origins and not self.ctx.ui:
            self._error(403, "browser origins are disabled")
            return False
        if not (self.ctx.loopback or origins or not require_key or sites):
            return True
        try:
            if len(hosts) != 1 or not _HTTP_AUTHORITY.fullmatch(hosts[0]):
                raise ValueError
            authority = urlsplit("//" + hosts[0].lower())
            hostname, port = authority.hostname, authority.port
        except ValueError:
            self._error(403, "a valid Host is required")
            return False
        local_host = _is_loopback(hostname or "")
        client_ip = (self.client_address[0] if getattr(self, "client_address", None) else "") or ""
        tailscale_forwarded = (
            _is_tailscale_host(hostname)
            and _is_loopback(client_ip)
            and (
                bool((self.headers.get("Tailscale-User-Login") or "").strip())
                or (self.headers.get("X-Forwarded-Proto") or "").strip().lower() == "https"
            )
        )
        if self.ctx.loopback and not (local_host or tailscale_forwarded):
            self._error(403, "local requests require a loopback Host")
            return False
        if not origins:
            # On API routes, block browser cross-site / same-site subresource requests even when Origin is omitted.
            if not is_ui_asset and sites and any(s not in ("same-origin", "none") for s in sites):
                self._error(403, "cross-site requests are not allowed")
                return False
            return True
        scheme, default_port = ("http", 80) if local_host else ("https", 443)
        host = f"[{hostname}]" if ":" in (hostname or "") else (hostname or "")
        if port is not None and port != default_port:
            host += f":{port}"
        if sites and sites != ["same-origin"]:
            self._error(403, "chat requests require the page's own origin")
            return False
        expected_origin = f"{scheme}://{host}"
        origin_val = origins[0].lower() if len(origins) == 1 else ""
        # WebKit/Safari may send `Origin: null` on same-origin POSTs when a tab or extension applies `no-referrer`;
        # Fetch Metadata `Sec-Fetch-Site: same-origin` is browser-enforced and never sent by cross-site/sandboxed origins.
        safari_same_origin_null = origin_val == "null" and sites == ["same-origin"]
        if len(origins) != 1 or (origin_val != expected_origin and not safari_same_origin_null):
            self._error(403, "chat requests require the page's own origin")
            return False
        return True

    def _check_api_key(self) -> bool:
        if self.ctx.expected_auth is None:
            return True
        auth = self.headers.get_all("Authorization", [])
        xkey = self.headers.get_all("x-api-key", [])
        ok_bearer = len(auth) == 1 and hmac.compare_digest(auth[0].encode(), self.ctx.expected_auth)
        ok_xkey = (
            self.ctx.expected_xkey is not None
            and len(xkey) == 1
            and hmac.compare_digest(xkey[0].encode(), self.ctx.expected_xkey)
        )
        if ok_bearer or ok_xkey:
            return True
        self._error(401, "valid bearer authentication required", "authentication_error")
        return False

    def _authorized(self, require_key: bool = True, *, is_ui_asset: bool = False) -> bool:
        if not self._check_host_and_origin(require_key, is_ui_asset=is_ui_asset):
            return False
        return self._check_api_key() if require_key else True

    def handle_expect_100(self) -> bool:
        if self._authorized():
            self._error(417, "Expect is not supported")
        return False

    def do_OPTIONS(self) -> None:
        if self._authorized():
            self._error(405, "OPTIONS is not supported")

    def _serve_ui_asset(self, rel_path: str) -> None:
        asset = read_ui_asset(self.ctx.ui_dir, rel_path)
        if asset is None:
            self._error(404, f"not found: {self.path}")
            return
        body, content_type = asset
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in UI_HEADERS.items():
            self.send_header(name, value)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        raw_path, _, query = self.path.partition("?")
        path = raw_path.rstrip("/")
        if self.ctx.ui:
            if path in ("", "/ui"):
                if self._authorized(require_key=False, is_ui_asset=True):
                    self._serve_ui_asset("index.html")
                return
            if raw_path.startswith("/ui/"):
                if self._authorized(require_key=False, is_ui_asset=True):
                    self._serve_ui_asset(raw_path[4:])
                return
        if not self._authorized():
            return
        state = self.ctx.state
        if path in ("/health", "/v1/health"):
            if state.is_ready:
                self._json(200, {"status": "ok"})
            else:
                snap = state.snapshot()
                body: dict[str, Any] = {"status": snap["status"], "phase": snap["phase"]}
                if snap["error"]:
                    body["error"] = snap["error"]
                self._json(503, body)
        elif path in ("/v1/status", "/status"):
            self._json(200, state.snapshot())
        elif path in ("/v1/capacity", "/capacity"):
            self._json(200, {"capacity": state.capacity})
        elif path in ("/v1/settings", "/settings"):
            self._json(200, state.settings.snapshot(state))
        elif path in ("/v1/tools", "/tools"):
            self._handle_tools_list()
        elif path in ("/v1/integrations", "/integrations"):
            self._handle_integrations_get()
        elif path in ("/v1/conversations", "/conversations"):
            self._handle_conversations_list(query)
        elif raw_path.startswith(("/v1/conversations/", "/conversations/")):
            self._handle_conversation_get_route(raw_path)
        elif raw_path.startswith(("/v1/runs/", "/runs/")):
            self._handle_run_get_route(raw_path, query)
        elif path in ("/v1/catalog", "/catalog"):
            qs = parse_qs(query, keep_blank_values=False)
            dl_only_vals = qs.get("downloaded_only", [])
            downloaded_only = bool(dl_only_vals and dl_only_vals[0].strip().lower() in ("1", "true", "yes"))
            hf_home = self.ctx.hf_home
            extra_paths: list[str] = []
            if self.ctx.lifecycle is not None:
                hf_home = self.ctx.lifecycle._effective_hf_home()
                extra_paths = list(self.ctx.lifecycle.known_local_paths)
            payload = build_catalog_payload(
                state,
                hf_home=hf_home,
                downloaded_only=downloaded_only,
                extra_local_paths=extra_paths,
            )
            self._json(200, payload)
        elif path in ("/v1/models", "/models"):
            if state.phase == "unloaded":
                self._json(200, {"object": "list", "data": []})
                return
            if not state.is_ready or state.engine is None:
                if state.phase == "error":
                    self._error(503, state.error or "model failed to load", "server_error")
                else:
                    self._error(503, "model is loading", "server_loading")
                return
            eng = state.engine
            info = {
                "object": "model",
                "created": int(time.time()),
                "owned_by": "lamq6",
                "context_length": eng.args.context,
                "vision_supported": engine_vision_supported(eng),
            }
            eng_fmt = getattr(eng, "fmt", None)
            if eng_fmt == "qwen4-packed-1":
                info.update(
                    reasoning=True,
                    reasoning_efforts=list(dict.fromkeys(map(_qwen4_effort, EFFORTS))),
                    default_reasoning_effort=_qwen4_effort(getattr(eng.args, "reasoning_effort", "medium")),
                )
            elif eng_fmt in NANO_FORMATS:
                from ..mistral5.tokenizer import normalize_effort

                raw_eff = getattr(eng.args, "reasoning_effort", "medium")
                try:
                    def_eff = normalize_effort(raw_eff)
                except ValueError:
                    def_eff = "high"
                info.update(
                    reasoning=True,
                    reasoning_efforts=["low", "high", "max"],
                    default_reasoning_effort=def_eff,
                )
            models = [{"id": name, **info} for name in self.ctx.model_ids]
            self._json(200, {"object": "list", "data": models})
        else:
            self._error(404, f"not found: {self.path}")

    def _handle_cache_clear(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "cache management is available on loopback only")
            return
        state = self.ctx.state
        if state.phase == "unloaded":
            cfg_dir = getattr(state, "prompt_cache_dir", None)
            if cfg_dir:
                from ..service import clear_disk_cache_offline

                self._json(200, clear_disk_cache_offline(Path(cfg_dir)))
            else:
                self._json(200, {"cleared_bytes": 0, "removed_files": 0})
            return
        if not state.is_ready or state.engine is None:
            self._error(503, "model is loading", "server_loading")
            return
        if self.ctx.has_active_run():
            self._error(409, "cannot clear prompt cache while a run is active", "run_active")
            return
        if state.active_requests > 0:
            self._error(409, "cannot clear prompt cache while generation is active", "server_busy")
            return
        sem = self.ctx.get_semaphore()
        if not sem.acquire(blocking=False):
            self._error(409, "cannot clear prompt cache while generation is active", "server_busy")
            return
        try:
            if self.ctx.has_active_run():
                self._error(409, "cannot clear prompt cache while a run is active", "run_active")
                return
            if state.active_requests > 0:
                self._error(409, "cannot clear prompt cache while generation is active", "server_busy")
                return
            result = self.ctx.clear_cache_fn(state.engine)
        finally:
            sem.release()
        self._json(200, result)

    def _handle_capacity(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "capacity management is available on loopback only")
            return
        req = self._read_json_body(4096)
        if req is None:
            return
        self._disarm_deadline()
        if "capacity" not in req:
            self._error(400, "missing required field: capacity")
            return
        try:
            cap = normalize_capacity(req["capacity"])
        except ValueError as exc:
            self._error(400, str(exc))
            return
        applied = self.ctx.state.set_capacity(cap)
        server_log(f"capacity set to {applied}%")
        self._json(200, {"capacity": applied})

    def _handle_settings_patch(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "settings management is available on loopback only")
            return
        req = self._read_json_body(16384)
        if req is None:
            return
        self._disarm_deadline()
        try:
            updated = self.ctx.state.settings.patch(self.ctx.state, req)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        self._json(200, updated)

    def _handle_model_unload(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "model management is available on loopback only")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding"):
            self._error(400, "Transfer-Encoding is not supported")
            return
        if lengths:
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                self._error(400, "invalid Content-Length")
                return
            if int(lengths[0]) > 0:
                req = self._read_json_body(4096)
                if req is None:
                    return
        self._disarm_deadline()
        sem = self.ctx.get_semaphore()
        if self.ctx.lifecycle is not None:
            try:
                res = self.ctx.lifecycle.unload(
                    acquire_sem=lambda: sem.acquire(blocking=False),
                    release_sem=sem.release,
                    has_active_run=self.ctx.has_active_run,
                )
            except RequestError as exc:
                self._error(exc.status, exc.message, exc.etype)
                return
            self._json(200, res)
            return

        # Fallback unload path for standalone `make_handler` servers without a `ModelLifecycleManager`.
        state = self.ctx.state
        if state.phase in TRANSITION_PHASES:
            self._error(409, "model transition already in progress", "model_busy")
            return
        if self.ctx.has_active_run():
            self._error(409, "cannot unload model while a run is active", "run_active")
            return
        if state.active_requests > 0 or not sem.acquire(blocking=False):
            self._error(409, "cannot unload model while generation is active", "server_busy")
            return
        try:
            if self.ctx.has_active_run():
                self._error(409, "cannot unload model while a run is active", "run_active")
                return
            if state.active_requests > 0:
                self._error(409, "cannot unload model while generation is active", "server_busy")
                return
            from .app import _mlx_telemetry

            if state.phase == "unloaded" and state.engine is None:
                _, mem = _mlx_telemetry()
                self._json(
                    200,
                    {
                        "status": "unloaded",
                        "phase": "unloaded",
                        "already_unloaded": True,
                        "freed_mlx_bytes": 0,
                        "memory": mem,
                        "system_memory": read_system_memory().to_dict(),
                    },
                )
                return
            eng = state.detach_engine()
            state.set_phase("unloading")
            freed = _release_engine_memory(eng)
            eng = None
            state.set_unloaded()
            _, mem = _mlx_telemetry()
            self._json(
                200,
                {
                    "status": "unloaded",
                    "phase": "unloaded",
                    "already_unloaded": False,
                    "freed_mlx_bytes": int(freed),
                    "memory": mem,
                    "system_memory": read_system_memory().to_dict(),
                },
            )
        finally:
            sem.release()

    def _handle_model_load(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "model management is available on loopback only")
            return
        req = self._read_json_body(16384)
        if req is None:
            return
        self._disarm_deadline()
        if self.ctx.lifecycle is None:
            self._error(501, "model loading lifecycle is not configured on this server", "not_implemented")
            return
        sem = self.ctx.get_semaphore()
        try:
            res = self.ctx.lifecycle.start_load(
                req,
                acquire_sem=lambda: sem.acquire(blocking=False),
                release_sem=sem.release,
                has_active_run=self.ctx.has_active_run,
            )
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        self._json(202, res)

    def _handle_tools_list(self) -> None:
        self._disarm_deadline()
        try:
            payload = self.ctx.describe_all_tools()
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, payload)

    def _describe_web_integration(self) -> dict[str, Any]:
        exec_obj = self.ctx.get_tool_executor()
        desc = exec_obj.describe() if hasattr(exec_obj, "describe") else {}
        desc_dict = desc if isinstance(desc, dict) else {}
        ws_entry = next(
            (t for t in (desc_dict.get("tools") or ()) if isinstance(t, dict) and t.get("name") == "web_search"),
            {},
        )
        quota_fn = getattr(exec_obj, "quota_snapshot", None)
        quota = quota_fn() if callable(quota_fn) else desc_dict.get("web_search_quota")
        return {
            "available": bool(desc_dict.get("web_search_ready", False)),
            "backend": ws_entry.get("backend"),
            "reason": ws_entry.get("reason"),
            "quota": quota if isinstance(quota, dict) else None,
        }

    def _handle_integrations_get(self) -> None:
        self._disarm_deadline()
        try:
            payload = dict(self.ctx.get_connector_manager().describe_integrations())
            payload["web"] = self._describe_web_integration()
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, payload)

    def _handle_integrations_patch(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "integrations management is available on loopback only")
            return
        req = self._read_json_body(16384)
        if req is None:
            return
        self._disarm_deadline()
        try:
            web_patch = req.get("web") if "web" in req else None
            conn_patch = {k: v for k, v in req.items() if k != "web"}
            if web_patch is not None:
                exec_obj = self.ctx.get_tool_executor()
                upd_fn = getattr(exec_obj, "update_search_quota", None)
                if not callable(upd_fn):
                    raise RequestError(400, "web quota updates are unavailable")
                upd_fn(web_patch)
            if conn_patch:
                updated = dict(self.ctx.get_connector_manager().update_integrations(conn_patch))
            else:
                updated = dict(self.ctx.get_connector_manager().describe_integrations())
            updated["web"] = self._describe_web_integration()
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, updated)

    def _handle_integrations_test(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "integrations management is available on loopback only")
            return
        req = self._read_json_body(16384)
        if req is None:
            return
        self._disarm_deadline()
        connector = req.get("connector")
        if not isinstance(connector, str) or not connector.strip():
            self._error(400, "connector must be 'mail' or 'folders'")
            return
        override: dict[str, Any] | None
        if "config" in req:
            raw_cfg = req["config"]
            if raw_cfg is not None and not isinstance(raw_cfg, dict):
                self._error(400, "config must be an object or null")
                return
            extra = [k for k in req if k not in ("connector", "config")]
            if extra:
                self._error(400, f"unknown test field(s): {', '.join(sorted(extra))}")
                return
            override = raw_cfg
        else:
            rest = {k: v for k, v in req.items() if k != "connector"}
            override = rest if rest else None
        try:
            result = self.ctx.get_connector_manager().test_integration(connector.strip(), override=override)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, result)

    def _handle_tool_execute(self) -> None:
        req = self._read_json_body(MAX_TOOL_REQUEST_BYTES)
        if req is None:
            return
        self._disarm_deadline()
        unknown = [k for k in req if k not in _TOOL_EXECUTE_KEYS]
        if unknown:
            self._error(400, f"unknown tool execution field(s): {', '.join(sorted(unknown))}")
            return
        name = req.get("name")
        if not isinstance(name, str) or not name.strip():
            self._error(400, "name must be a non-empty string")
            return
        call_id = req.get("call_id")
        if call_id is not None and not isinstance(call_id, str):
            self._error(400, "call_id must be a string or null")
            return
        arguments = req.get("arguments")

        tool_sem = self.ctx.get_tool_semaphore()
        if not tool_sem.acquire(blocking=False):
            self._error(429, "too many concurrent tool executions", "rate_limit_error")
            return

        cancel_event = threading.Event()
        done = threading.Event()
        outcome: list[Any] = [None, None]  # [result, exc]

        def _run_tool() -> None:
            try:
                outcome[0] = self.ctx.execute_tool(
                    name.strip(),
                    arguments,
                    call_id=call_id,
                    cancel_event=cancel_event,
                )
            except BaseException as exc:
                outcome[1] = exc
            finally:
                # Release semaphore only when the worker actually exits so slow
                # non-interruptible syscalls never cause semaphore drift on disconnect.
                tool_sem.release()
                done.set()

        worker = threading.Thread(target=_run_tool, name="lamq6-tool-exec", daemon=True)
        try:
            worker.start()
        except BaseException:
            tool_sem.release()
            raise

        while not done.wait(0.15):
            if self._gone():
                cancel_event.set()
                worker.join(timeout=_TOOL_DISCONNECT_JOIN_TIMEOUT)
                self.close_connection = True
                return
        worker.join()

        exc = outcome[1]
        if exc is not None:
            if isinstance(exc, RequestError):
                self._error(exc.status, exc.message, exc.etype)
            else:
                traceback.print_exc()
                self._error(500, "server error", "server_error")
            return
        self._json(200, outcome[0])

    def _handle_conversations_list(self, query: str) -> None:
        self._disarm_deadline()
        qs = parse_qs(query, keep_blank_values=False)
        limit = 50
        offset = 0
        q: str | None = None
        if "limit" in qs:
            raw_limit = qs["limit"][0].strip()
            try:
                limit = int(raw_limit)
            except ValueError:
                self._error(400, "limit must be an integer between 1 and 200")
                return
            if limit < 1 or limit > 200:
                self._error(400, "limit must be an integer between 1 and 200")
                return
        if "offset" in qs:
            raw_offset = qs["offset"][0].strip()
            try:
                offset = int(raw_offset)
            except ValueError:
                self._error(400, "offset must be a non-negative integer")
                return
            if offset < 0:
                self._error(400, "offset must be a non-negative integer")
                return
        if "q" in qs:
            q = qs["q"][0]
        try:
            payload = self.ctx.get_conversation_store().list_conversations(limit=limit, offset=offset, q=q)
            for item in payload.get("data", ()):
                active_id = self.ctx.active_run_id_for(item["id"])
                item["active_run_id"] = active_id
                item["has_active_run"] = active_id is not None
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, payload)

    def _handle_conversation_create(self) -> None:
        req = self._read_optional_json_body(MAX_CONVERSATION_REQUEST_BYTES)
        if req is None:
            return
        self._disarm_deadline()
        try:
            created = self.ctx.get_conversation_store().create_conversation(req)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(201, created)

    def _handle_conversation_get_route(self, raw_path: str) -> None:
        self._disarm_deadline()
        try:
            cid, sub = _parse_conversation_subroute(raw_path)
            if cid is None or sub not in ("", "runs/active"):
                self._error(404, f"not found: {self.path}")
                return
            payload = self.ctx.get_conversation_store().get_conversation(cid)
            active_run = self.ctx.active_run_snapshot_for(cid)
            if sub == "runs/active":
                self._json(200, {"active_run": active_run})
                return
            payload["active_run"] = active_run
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, payload)

    def _handle_conversation_patch(self, raw_path: str) -> None:
        try:
            cid = _parse_conversation_item_id(raw_path)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        if cid is None:
            self._error(404, "endpoint not found")
            return
        req = self._read_json_body(MAX_CONVERSATION_REQUEST_BYTES)
        if req is None:
            return
        self._disarm_deadline()
        if "messages" in req and self.ctx.active_run_id_for(cid) is not None:
            self._error(409, "cannot overwrite messages while a run is active", "run_active")
            return
        try:
            updated = self.ctx.get_conversation_store().update_conversation(cid, req)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, updated)

    def _handle_conversation_delete(self, raw_path: str) -> None:
        self._disarm_deadline()
        try:
            cid = _parse_conversation_item_id(raw_path)
            if cid is None:
                self._error(404, "endpoint not found")
                return
            if self.ctx.active_run_id_for(cid) is not None:
                self._error(409, "cannot delete conversation while a run is active", "run_active")
                return
            deleted = self.ctx.get_conversation_store().delete_conversation(cid)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, deleted)

    def _handle_run_create(self, cid: str) -> None:
        req = self._read_json_body(MAX_CONVERSATION_REQUEST_BYTES)
        if req is None:
            return
        self._disarm_deadline()
        try:
            snap = self.ctx.get_run_manager().start_run(
                conversation_id=cid,
                payload=req,
                state=self.ctx.state,
                model_id=self.ctx.current_model_id,
                model_ids=self.ctx.model_ids,
                has_origin=bool(self.headers.get("Origin")),
                loopback=self.ctx.loopback,
                get_semaphore=self.ctx.get_semaphore,
                conversation_store=self.ctx.get_conversation_store(),
                tool_executor=self.ctx.get_tool_executor(),
                connector_manager=self.ctx.get_connector_manager(),
                describe_tools_fn=self.ctx.describe_all_tools,
                get_tool_semaphore=self.ctx.get_tool_semaphore,
            )
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(202, snap)

    def _handle_run_get_route(self, raw_path: str, query: str) -> None:
        self._disarm_deadline()
        try:
            run_id, sub = _parse_run_route(raw_path)
            if run_id is None or sub not in ("", "events"):
                self._error(404, f"not found: {self.path}")
                return
            if sub == "":
                snap = self.ctx.get_run_manager().get_run_snapshot(run_id)
                self._json(200, snap)
                return
            after = _parse_after_seq(query, self.headers.get("Last-Event-ID"))
            mgr = self.ctx.get_run_manager()
            run = mgr.get_run(run_id)
            if run is None:
                self._error(404, f"run not found: {run_id}")
                return
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._stream_run_events(mgr, run, after)

    def _stream_run_events(self, mgr: Any, run: Any, after: int) -> None:
        """Stream ordered resumable SSE events; subscriber disconnect never cancels the run."""
        self.send_response(200)
        for key, val in (
            ("Content-Type", "text/event-stream"),
            ("Cache-Control", "no-cache"),
            ("X-Accel-Buffering", "no"),
            ("Transfer-Encoding", "chunked"),
            ("Connection", "close"),
        ):
            self.send_header(key, val)
        self.end_headers()

        def _write_chunk(raw: bytes) -> bool:
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
                self.wfile.flush()
                return True
            except OSError:
                self.close_connection = True
                return False

        def _write_sse(seq: int, ev_type: str, payload: dict[str, Any]) -> bool:
            raw = (
                f"id: {seq}\nevent: {ev_type}\ndata: "
                + json.dumps(payload, ensure_ascii=False)
                + "\n\n"
            ).encode("utf-8")
            return _write_chunk(raw)

        initial_events, cursor, is_done = run.attach_subscriber(after)
        try:
            last_write = time.monotonic()
            for seq, ev_type, payload in initial_events:
                if not _write_sse(seq, ev_type, payload):
                    return
                last_write = time.monotonic()

            while not is_done:
                if self._gone():
                    self.close_connection = True
                    return
                events, cursor, is_done = run.wait_events(cursor, timeout=mgr.poll_interval)
                if events:
                    for seq, ev_type, payload in events:
                        if not _write_sse(seq, ev_type, payload):
                            return
                        last_write = time.monotonic()
                elif not is_done:
                    if self._gone():
                        self.close_connection = True
                        return
                    if mgr.keepalive_interval > 0 and (time.monotonic() - last_write) >= mgr.keepalive_interval:
                        if not _write_chunk(b": keepalive\n\n"):
                            return
                        last_write = time.monotonic()

            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                self.close_connection = True
        finally:
            run.detach_subscriber()

    def _handle_run_cancel(self, run_id: str) -> None:
        req = self._read_optional_json_body(4096)
        if req is None:
            return
        self._disarm_deadline()
        try:
            result = self.ctx.get_run_manager().cancel_run(run_id)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, result)

    def do_PATCH(self) -> None:
        if not self._authorized():
            return
        raw_path = self.path.split("?", 1)[0]
        path = raw_path.rstrip("/")
        if path in ("/v1/settings", "/settings"):
            self._handle_settings_patch()
            return
        if path in ("/v1/integrations", "/integrations"):
            self._handle_integrations_patch()
            return
        if raw_path.startswith(("/v1/conversations/", "/conversations/")):
            self._handle_conversation_patch(raw_path)
            return
        self._error(404, "endpoint not found")

    def do_DELETE(self) -> None:
        if not self._authorized():
            return
        raw_path = self.path.split("?", 1)[0]
        if raw_path.startswith(("/v1/conversations/", "/conversations/")):
            self._handle_conversation_delete(raw_path)
            return
        self._error(404, "endpoint not found")

    def _read_optional_json_body(self, max_bytes: int) -> dict[str, Any] | None:
        if self.headers.get_all("Transfer-Encoding"):
            self._error(400, "Transfer-Encoding is not supported")
            return None
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            return {}
        if len(lengths) == 1 and lengths[0].isascii() and lengths[0].isdigit() and int(lengths[0]) == 0:
            return {}
        return self._read_json_body(max_bytes)

    def _read_json_body(self, max_bytes: int) -> dict[str, Any] | None:
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(lengths) != 1:
            self._error(400, "one Content-Length header is required")
            return None
        try:
            length = int(lengths[0])
        except ValueError:
            length = 0
        if length <= 0 or not lengths[0].isascii() or not lengths[0].isdigit():
            self._error(400, "invalid Content-Length")
            return None
        if length > max_bytes:
            self._error(413, "request body is too large")
            return None
        if self.headers.get_content_type() != "application/json":
            self._error(415, "Content-Type must be application/json")
            return None
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError("request body must be a JSON object")
            return req
        except (ValueError, RecursionError):
            self._error(400, "invalid JSON request body")
            return None
        except OSError:
            return None

    def do_POST(self) -> None:
        if not self._authorized():
            return
        raw_path = self.path.split("?", 1)[0]
        path = raw_path.rstrip("/")
        if path in ("/v1/cache/clear", "/cache/clear"):
            self._disarm_deadline()
            self._handle_cache_clear()
            return
        if path in ("/v1/capacity", "/capacity"):
            self._handle_capacity()
            return
        if path in ("/v1/settings", "/settings"):
            self._handle_settings_patch()
            return
        if path in ("/v1/integrations", "/integrations"):
            self._handle_integrations_patch()
            return
        if path in ("/v1/integrations/test", "/integrations/test"):
            self._handle_integrations_test()
            return
        if path in ("/v1/model/unload", "/model/unload"):
            self._handle_model_unload()
            return
        if path in ("/v1/model/load", "/model/load"):
            self._handle_model_load()
            return
        if path in ("/v1/tools/execute", "/tools/execute"):
            self._handle_tool_execute()
            return
        if path in ("/v1/conversations", "/conversations"):
            self._handle_conversation_create()
            return
        if raw_path.startswith(("/v1/conversations/", "/conversations/")):
            try:
                cid, sub = _parse_conversation_subroute(raw_path)
            except RequestError as exc:
                self._error(exc.status, exc.message, exc.etype)
                return
            if cid is not None and sub == "runs":
                self._handle_run_create(cid)
                return
            self._error(404, "endpoint not found")
            return
        if raw_path.startswith(("/v1/runs/", "/runs/")):
            try:
                run_id, sub = _parse_run_route(raw_path)
            except RequestError as exc:
                self._error(exc.status, exc.message, exc.etype)
                return
            if run_id is not None and sub == "cancel":
                self._handle_run_cancel(run_id)
                return
            self._error(404, "endpoint not found")
            return

        utility = _UTILITY_ROUTES.get(path)
        api_kind = _API_ROUTES.get(path)
        if utility is None and api_kind is None:
            self._error(404, "endpoint not found")
            return

        state = self.ctx.state
        if state.phase == "unloaded":
            self._error(503, "no model loaded", "model_unloaded")
            return
        if not state.is_ready or state.engine is None:
            self._error(503, "model is loading", "server_loading")
            return
        eng = state.engine

        operation = getattr(eng, utility, None) if utility is not None else None
        if utility is not None and operation is None:
            self._error(404, "endpoint not found")
            return

        req = self._read_json_body(MAX_REQUEST_BYTES if utility is not None else self.ctx.max_body_for(eng))
        if req is None:
            return
        self._disarm_deadline()

        model_id = req.get("model", self.ctx.current_model_id)
        if model_id not in self.ctx.model_ids:
            if utility is None and self.headers.get("Origin"):
                self._error(409, "the served model has changed", "model_changed")
                return
            model_id = self.ctx.current_model_id

        sem = self.ctx.get_semaphore()
        if not sem.acquire(blocking=False):
            self._error(503, "model is busy", "server_overloaded")
            return
        state.begin_request()
        served = False
        try:
            if utility is None:
                self._generate(eng, req, api_kind or "chat", model_id)
                served = True
            else:
                self._tokenizer_response(utility, operation, req)
        finally:
            state.end_request(served=served, tps=getattr(eng, "last_generation_tps", None))
            sem.release()

    def _tokenizer_response(self, utility: str, operation: Callable, req: dict[str, Any]) -> None:
        try:
            if utility == "render":
                result: dict[str, Any] = {"prompt": operation(req)}
            else:
                content, add_special = req.get("content"), req.get("add_special", False)
                if not isinstance(content, str) or type(add_special) is not bool:
                    raise RequestError(400, "tokenize requires string content and boolean add_special")
                result = {"tokens": operation(content, add_special)}
        except RequestError as e:
            self._error(e.status, e.message, e.etype)
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
        else:
            self._json(200, result)

    def _generate(self, eng: Any, req: dict[str, Any], api_kind: str, model_id: str) -> None:
        try:
            if "stream" in req and type(req["stream"]) is not bool:
                raise RequestError(400, "stream must be a boolean")
            if api_kind == "chat":
                if req.get("stream_options") is not None and not isinstance(req["stream_options"], dict):
                    raise RequestError(400, "stream_options must be an object")
                oai_req = req
            elif api_kind == "messages":
                oai_req = anthropic_to_openai(req)
            else:
                oai_req = responses_to_openai(req)
            oai_req["_remote_image_client"] = not self.ctx.loopback
            job = eng.prepare(oai_req)
        except RequestError as e:
            self._error(e.status, e.message, e.etype)
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return

        if req.get("stream"):
            writer = SSEWriter(self)
            _STREAM_WRITERS[api_kind](writer, eng, model_id, req, job)
        else:
            self._run_complete(eng, job, _COMPLETE_FORMATTERS[api_kind], model_id)

    def _run_complete(self, eng: Any, job: dict[str, Any], formatter: Callable[..., dict[str, Any]], model_id: str) -> None:
        text: dict[str, list[str]] = {"reasoning": [], "content": []}
        calls: list[dict[str, Any]] = []

        def emit(kind: str, payload: Any) -> None:
            (calls if kind == "tool" else text[kind]).append(payload)

        try:
            usage, finish = eng.run(job, emit, self._gone)
        except ClientGone:
            return
        except Exception:
            traceback.print_exc()
            self._error(500, "server error", "server_error")
            return
        self._json(200, formatter(model_id, text, calls, usage, finish))
        flush_fn = getattr(eng, "schedule_cache_flush", None)
        if callable(flush_fn):
            flush_fn()


def make_handler(
    engine: Any,
    model_id: str,
    *,
    api_key: str | None = None,
    loopback: bool = True,
    ui: bool = False,
    state: Any = None,
    ui_dir: Path | None = None,
    lifecycle: Any = None,
    hf_home: str | None = None,
    conversation_store: Any = None,
    tool_executor: Any = None,
    connector_manager: Any = None,
    run_manager: Any = None,
):
    """Bind HTTP transport to an engine (or early-bind `ServerState` whose engine attaches after load)."""
    if not loopback and not api_key:
        raise ValueError("network listening requires an API key")
    from .app import ServerState, clear_engine_prompt_cache

    if state is None:
        state = ServerState(
            model=str(getattr(getattr(engine, "args", None), "model", model_id)),
            model_id=model_id,
            host="127.0.0.1" if loopback else "0.0.0.0",
            ui_enabled=ui,
            phase="ready" if engine is not None else "starting",
            engine=engine,
            management_enabled=loopback,
        )
    elif engine is not None and state.engine is None:
        state.attach_engine(engine)

    context = ServerContext(
        state=state,
        model_id=model_id,
        loopback=loopback,
        ui=ui,
        ui_dir=Path(ui_dir) if ui_dir is not None else UI_DIR,
        expected_auth=f"Bearer {api_key}".encode() if api_key else None,
        expected_xkey=api_key.encode() if api_key else None,
        clear_cache_fn=clear_engine_prompt_cache,
        lifecycle=lifecycle,
        hf_home=hf_home,
        conversation_store=conversation_store,
        tool_executor=tool_executor,
        connector_manager=connector_manager,
        run_manager=run_manager,
    )
    if state.engine is not None:
        context.get_semaphore()

    class BoundHandler(RequestHandler):
        ctx = context

    return BoundHandler
