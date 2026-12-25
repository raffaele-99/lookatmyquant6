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
from .management import TRANSITION_PHASES, _release_engine_memory, build_catalog_payload, engine_vision_supported
from .profiles import (
    apply_profile_payload,
    delete_profile_payload,
    list_profiles_payload,
    upsert_profile_payload,
)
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
from .sse import SSEWriter, stream_anthropic_message, stream_chat_completion, stream_responses_api

MAX_REQUEST_BYTES = 1 << 20
MAX_CONNECTIONS = 64
REQUEST_TIMEOUT = 15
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
    expected_auth: bytes | None
    expected_xkey: bytes | None
    clear_cache_fn: Callable[[Any], dict[str, int]]
    lifecycle: Any = None
    hf_home: str | None = None
    config_path: Path | None = None
    _sem_lock: threading.Lock = field(default_factory=threading.Lock)
    _sem_holder: list[tuple[int, threading.BoundedSemaphore]] = field(default_factory=list)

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

    @staticmethod
    def max_body_for(eng: Any) -> int:
        max_body = MAX_REQUEST_BYTES
        fmt = getattr(eng, "fmt", None) if eng is not None else None
        if eng is not None and (getattr(eng, "is_qwen4", False) or fmt == "qwen4-packed-1" or fmt in NANO_FORMATS):
            from ..vision_common import MAX_IMAGE_BYTES

            max_body += 4 * ((MAX_IMAGE_BYTES + 2) // 3)
        return max_body


class RequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 request handler for inference, utilities, and server management."""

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

    def _check_host_and_origin(self) -> bool:
        if self.headers.get_all("Origin"):
            self._error(403, "browser origins are disabled")
            return False
        sites = self.headers.get_all("Sec-Fetch-Site", [])
        if any(site.strip().lower() not in ("same-origin", "none") for site in sites):
            self._error(403, "cross-site requests are not allowed")
            return False
        if not self.ctx.loopback and not sites:
            return True
        hosts = self.headers.get_all("Host", [])
        try:
            if len(hosts) != 1 or not _HTTP_AUTHORITY.fullmatch(hosts[0]):
                raise ValueError
            authority = urlsplit("//" + hosts[0].lower())
            hostname = authority.hostname
            _ = authority.port  # Validate the optional port.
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

    def _authorized(self) -> bool:
        return self._check_host_and_origin() and self._check_api_key()

    def handle_expect_100(self) -> bool:
        if self._authorized():
            self._error(417, "Expect is not supported")
        return False

    def do_OPTIONS(self) -> None:
        if self._authorized():
            self._error(405, "OPTIONS is not supported")

    def do_GET(self) -> None:
        raw_path, _, query = self.path.partition("?")
        path = raw_path.rstrip("/")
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
        elif path in ("/v1/profiles", "/profiles"):
            self._json(200, list_profiles_payload(state, config_path=self.ctx.config_path))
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
        if state.active_requests > 0:
            self._error(409, "cannot clear prompt cache while generation is active", "server_busy")
            return
        sem = self.ctx.get_semaphore()
        if not sem.acquire(blocking=False):
            self._error(409, "cannot clear prompt cache while generation is active", "server_busy")
            return
        try:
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
        if state.active_requests > 0 or not sem.acquire(blocking=False):
            self._error(409, "cannot unload model while generation is active", "server_busy")
            return
        try:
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
            )
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        self._json(202, res)

    def _handle_profiles_upsert(self) -> None:
        if not self.ctx.loopback:
            self._error(403, "profile management is available on loopback only")
            return
        req = self._read_json_body(16384)
        if req is None:
            return
        self._disarm_deadline()
        try:
            res = upsert_profile_payload(self.ctx.state, req, config_path=self.ctx.config_path)
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        self._json(200, res)

    def _handle_profiles_apply(self, profile_id: str | None = None) -> None:
        if not self.ctx.loopback:
            self._error(403, "profile management is available on loopback only")
            return
        allow_download = False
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
                if profile_id is None:
                    raw_id = req.get("id") or req.get("profile")
                    if not isinstance(raw_id, str) or not raw_id.strip():
                        self._error(400, "missing required field: id")
                        return
                    profile_id = raw_id.strip()
                raw_dl = req.get("allow_download", False)
                if type(raw_dl) is not bool:
                    self._error(400, "allow_download must be a boolean")
                    return
                allow_download = raw_dl
        if not profile_id:
            self._error(400, "missing required field: id")
            return
        self._disarm_deadline()
        sem = self.ctx.get_semaphore()
        try:
            res = apply_profile_payload(
                self.ctx.state,
                self.ctx.lifecycle,
                profile_id,
                acquire_sem=lambda: sem.acquire(blocking=False),
                release_sem=sem.release,
                allow_download=allow_download,
                config_path=self.ctx.config_path,
            )
        except RequestError as exc:
            self._error(exc.status, exc.message, exc.etype)
            return
        self._json(202, res)

    def _parse_profile_route(self, path: str) -> tuple[str | None, bool]:
        """Parse `/v1/profiles/<id>` or `/v1/profiles/<id>/apply` returning `(id, is_apply)`."""
        for prefix in ("/v1/profiles/", "/profiles/"):
            if path.startswith(prefix):
                rest = path[len(prefix) :]
                if rest == "apply":
                    return None, True
                if rest.endswith("/apply"):
                    pid = unquote(rest[: -len("/apply")]).strip("/")
                    return (pid or None), True
                if "/" not in rest:
                    pid = unquote(rest).strip("/")
                    return (pid or None), False
        return None, False

    def do_DELETE(self) -> None:
        if not self._authorized():
            return
        path = self.path.partition("?")[0].rstrip("/")
        pid, is_apply = self._parse_profile_route(path)
        if pid is not None and not is_apply:
            if not self.ctx.loopback:
                self._error(403, "profile management is available on loopback only")
                return
            self._disarm_deadline()
            try:
                res = delete_profile_payload(self.ctx.state, pid, config_path=self.ctx.config_path)
            except RequestError as exc:
                self._error(exc.status, exc.message, exc.etype)
                return
            self._json(200, res)
            return
        self._error(404, "endpoint not found")

    def do_PATCH(self) -> None:
        if not self._authorized():
            return
        path = self.path.partition("?")[0].rstrip("/")
        if path in ("/v1/settings", "/settings"):
            self._handle_settings_patch()
            return
        self._error(404, "endpoint not found")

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
        path = self.path.partition("?")[0].rstrip("/")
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
        if path in ("/v1/model/unload", "/model/unload"):
            self._handle_model_unload()
            return
        if path in ("/v1/model/load", "/model/load"):
            self._handle_model_load()
            return
        if path in ("/v1/profiles", "/profiles"):
            self._handle_profiles_upsert()
            return
        prof_id, prof_apply = self._parse_profile_route(path)
        if prof_apply:
            self._handle_profiles_apply(prof_id)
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
    state: Any = None,
    lifecycle: Any = None,
    hf_home: str | None = None,
    config_path: Path | None = None,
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
        expected_auth=f"Bearer {api_key}".encode() if api_key else None,
        expected_xkey=api_key.encode() if api_key else None,
        clear_cache_fn=clear_engine_prompt_cache,
        lifecycle=lifecycle,
        hf_home=hf_home,
        config_path=config_path,
    )
    if state.engine is not None:
        context.get_semaphore()

    class BoundHandler(RequestHandler):
        ctx = context

    return BoundHandler
