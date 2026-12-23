"""Zero-dependency subprocess proxy engine for Fermion Research Neutrino-2.

Keeps `lamq6` pure Apple Silicon MLX with zero PyTorch or third-party runtime
imports: when a user selects a local `FermionResearch/Neutrino-2` checkpoint
and an external `fermion` CLI binary is installed, this module spawns a loopback
`fermion serve neutrino-2` child process, streams OpenAI SSE events into the
standard `lamq6` `Engine` contract, and terminates the child cleanly on switch
or unload so zero GPU memory remains occupied.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..catalog import hf_home_dir, hf_hub_dir
from ..common.capacity import CapacityController, DEFAULT_CAPACITY, normalize_capacity
from ..model_config import NEUTRINO2_DEFAULTS, model_defaults_for_family
from .protocols import EFFORTS, ClientGone, RequestError, _number, normalize_messages, request_tools, server_log

FERMION_NEUTRINO2_FORMAT = "fermion-neutrino2"
NEUTRINO2_REPO_ID = "FermionResearch/Neutrino-2"
NEUTRINO2_DRAFT_REPO_ID = "FermionResearch/Neutrino-2-Draft"
NEUTRINO2_MAC_WEIGHTS = "neutrino-2-mac.weights"
NEUTRINO2_DRAFT_MAC_WEIGHTS = "neutrino-2-draft-mac.weights"
NEUTRINO2_EFFORTS: tuple[str, ...] = ("off", "low", "medium", "high", "xhigh")


def is_neutrino2_checkpoint(path: str | Path) -> bool:
    """Return True if `path` is a Fermion Research Neutrino-2 Mac weights directory or file."""
    p = Path(path).expanduser()
    if p.is_file():
        return p.name == NEUTRINO2_MAC_WEIGHTS
    if not p.is_dir():
        return False
    return (p / NEUTRINO2_MAC_WEIGHTS).is_file()


def find_fermion_binary(hf_home: str | Path | None = None) -> Path | None:
    """Locate an installed external `fermion` CLI binary without hardcoding personal paths."""
    env_bin = os.environ.get("LAMQ_FERMION_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    which_bin = shutil.which("fermion")
    if which_bin:
        return Path(which_bin)
    candidates = [
        Path.home() / ".local" / "bin" / "fermion",
        hf_home_dir(hf_home).parent / "venvs" / "fermion" / "bin" / "fermion",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def find_neutrino2_draft_weights(
    model_dir: Path | None = None,
    hf_home: str | Path | None = None,
) -> Path | None:
    """Locate `neutrino-2-draft-mac.weights` beside the model or inside the HF hub cache."""
    if model_dir is not None:
        sibling = (model_dir if model_dir.is_dir() else model_dir.parent) / NEUTRINO2_DRAFT_MAC_WEIGHTS
        if sibling.is_file():
            return sibling
    snaps = hf_hub_dir(hf_home) / "models--FermionResearch--Neutrino-2-Draft" / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            cand = child / NEUTRINO2_DRAFT_MAC_WEIGHTS
            if cand.is_file():
                return cand
    return None


def normalize_neutrino2_effort(raw: Any, default: str = "medium") -> str:
    """Map canonical `lamq6` effort labels to Neutrino-2's supported set."""
    if raw is None:
        raw = default
    if isinstance(raw, dict):
        raw = raw.get("effort", default)
    if isinstance(raw, str):
        e = raw.strip().lower()
        if e not in EFFORTS:
            raise RequestError(400, "unknown reasoning_effort")
        if e in ("off", "none"):
            return "off"
        if e == "minimal":
            return "low"
        if e == "max":
            return "xhigh"
        return e
    val = _number({"reasoning_effort": raw}, "reasoning_effort", 0.5, low=0, high=1)
    if val <= 0.0:
        return "off"
    if val < 0.35:
        return "low"
    if val < 0.65:
        return "medium"
    if val < 0.9:
        return "high"
    return "xhigh"


def _effort_to_wire(effort: str) -> str:
    return "none" if effort in ("off", "none") else effort


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serialize_messages_for_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize normalized messages back to strict OpenAI JSON wire format."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        entry: dict[str, Any] = {"role": role}
        content = msg.get("content")
        if content is not None or role != "assistant" or not msg.get("tool_calls"):
            entry["content"] = "" if content is None else content
        if msg.get("tool_calls"):
            wire_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    args_str = raw_args
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                wire_calls.append({
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {"name": str(fn.get("name") or ""), "arguments": args_str},
                })
            entry["tool_calls"] = wire_calls
        if role == "tool":
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                entry["name"] = str(msg["name"])
        out.append(entry)
    return out


def _terminate_process_group(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _atexit_cleanup(ref: weakref.ReferenceType[FermionNeutrino2Engine]) -> None:
    eng = ref()
    if eng is not None:
        eng.close()


@dataclass
class _Neutrino2ModelConfig:
    vocab_size: int = 131072
    max_position_embeddings: int = 131072
    model_type: str = "neutrino2"


class _Neutrino2ModelHandle:
    """Lightweight metadata holder matching the `ServerState` telemetry contract."""

    def __init__(self, packed_dir: Path, max_ctx: int) -> None:
        self.packed_dir = packed_dir
        self.kv_mode = "fermion-kv"
        self.config = _Neutrino2ModelConfig(max_position_embeddings=max_ctx)


class _Neutrino2DrafterHandle:
    """Sentinel exposing the active speculative draft head name to telemetry."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.is_dflash2 = False


class FermionNeutrino2Engine:
    """Subprocess-backed `Engine` adapter for Fermion Research `Neutrino-2`."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        fermion_bin: Path | None = None,
        base_url: str | None = None,
    ) -> None:
        self.args = args
        self.fmt = FERMION_NEUTRINO2_FORMAT
        self.model_type = "neutrino2"
        self.model_defaults = model_defaults_for_family("neutrino2")
        self.default_repetition_penalty = 1.05
        self.scheduler = None
        self.max_concurrent = 1
        self.last_generation_tps: float | None = None
        self.effective_prefill_chunk: int | None = None
        self.prompt_cache = None
        self.capacity_controller = CapacityController(
            normalize_capacity(getattr(args, "capacity", DEFAULT_CAPACITY))
        )
        self._run_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_tail: collections.deque[str] = collections.deque(maxlen=80)
        self._reader_thread: threading.Thread | None = None

        raw_ctx = getattr(args, "context", None)
        max_ctx = NEUTRINO2_DEFAULTS.default_context
        args.context = min(int(raw_ctx), max_ctx) if isinstance(raw_ctx, int) and raw_ctx >= 2 else max_ctx
        eff_sampling = self.model_defaults.sampling.resolve(
            temp=getattr(args, "temp", None),
            top_p=getattr(args, "top_p", None),
            top_k=getattr(args, "top_k", None),
            min_p=getattr(args, "min_p", None),
        )
        args.temp = eff_sampling.temp
        args.top_p = eff_sampling.top_p
        args.top_k = eff_sampling.top_k
        args.min_p = eff_sampling.min_p
        args.reasoning_effort = normalize_neutrino2_effort(
            getattr(args, "reasoning_effort", None),
            default=self.model_defaults.default_reasoning_effort,
        )

        model_path = Path(str(args.model)).expanduser()
        model_dir = model_path if model_path.is_dir() else model_path.parent
        mac_weights = model_path if model_path.is_file() else (model_dir / NEUTRINO2_MAC_WEIGHTS)
        self.m = _Neutrino2ModelHandle(packed_dir=model_dir, max_ctx=args.context)
        self.drafter: Any = None

        if base_url is not None:
            # Test hook: attach directly to a mock loopback OpenAI server without spawning a subprocess.
            host_port = base_url.removeprefix("http://").split("/", 1)[0]
            h_part, p_part = host_port.rsplit(":", 1)
            self._host = h_part
            self._port = int(p_part)
            return

        if not mac_weights.is_file():
            raise FileNotFoundError(f"Neutrino-2 weights not found: {mac_weights}")

        bin_path = fermion_bin or find_fermion_binary()
        if bin_path is None:
            raise RuntimeError(
                "Fermion CLI binary (`fermion`) was not found. Install `fermion-research` in an isolated venv "
                "or set `LAMQ_FERMION_BIN`."
            )

        draft_weights = find_neutrino2_draft_weights(model_dir=model_dir)
        self._host = "127.0.0.1"
        self._port = _pick_free_loopback_port()
        ctx_arg = "131k" if args.context >= 131072 else ("65k" if args.context >= 65536 else str(args.context))

        cmd = [
            str(bin_path),
            "serve",
            "neutrino-2",
            "--host",
            self._host,
            "--port",
            str(self._port),
            "--kv",
            "auto",
            "--ctx",
            ctx_arg,
            "--effort",
            _effort_to_wire(args.reasoning_effort),
            "--temperature",
            str(args.temp),
            "--top-p",
            str(args.top_p),
            "--served-model-name",
            str(getattr(args, "model_id", None) or "Neutrino-2"),
        ]
        if draft_weights is not None:
            cmd.extend(["--spec", str(draft_weights)])
            self.drafter = _Neutrino2DrafterHandle("neutrino-2-draft")

        env = dict(os.environ)
        env.setdefault("PYTHONUNBUFFERED", "1")
        env["FERMION_MODEL_DIR"] = str(model_dir)
        t0 = time.perf_counter()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            self._reader_thread = threading.Thread(
                target=self._drain_output,
                args=(self._proc.stdout,),
                name="lamq6-fermion-log",
                daemon=True,
            )
            self._reader_thread.start()
            self._wait_until_healthy(timeout_s=90.0)
            atexit.register(_atexit_cleanup, weakref.ref(self))
            draft_label = "neutrino-2-draft" if self.drafter is not None else "none"
            server_log(
                f"loaded {model_dir} (fermion-neutrino2, kv=fermion-kv, ctx={args.context}, "
                f"drafter={draft_label}) in {time.perf_counter() - t0:.1f}s"
            )
        except BaseException:
            self.close()
            raise

    def _drain_output(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._log_tail.append(line)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _wait_until_healthy(self, *, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = "\n".join(list(self._log_tail)[-12:])
                raise RuntimeError(
                    f"fermion serve exited with code {self._proc.returncode}"
                    + (f":\n{tail}" if tail else "")
                )
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(self._host, self._port, timeout=1.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return
            except OSError:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
            time.sleep(0.15)
        tail = "\n".join(list(self._log_tail)[-12:])
        raise TimeoutError(
            f"timed out waiting for fermion serve on {self._host}:{self._port}"
            + (f":\n{tail}" if tail else "")
        )

    def set_capacity(self, value: int) -> int:
        return self.capacity_controller.set_capacity(value)

    def schedule_cache_flush(self) -> None:
        return None

    def clear_cache(self) -> dict[str, int]:
        """Reset Neutrino-2's active KV cache via `POST /api/reset`."""
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=5.0)
            conn.request("POST", "/api/reset", body=b"{}", headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
        except OSError:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
        return {"cleared_bytes": 0, "removed_files": 0}

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            self._proc = None
        _terminate_process_group(proc)

    def warmup(self) -> None:
        # Subprocess already loaded weights & warmed Metal kernels before `/health` returned 200.
        return None

    def render(self, req: dict) -> str:
        messages = normalize_messages(req.get("messages"))
        return json.dumps(messages, ensure_ascii=False)

    def tokenize(self, content: str, add_special: bool = False) -> list[int]:
        del add_special
        # Approximate word/byte token count only if `/v1/tokenize` is explicitly queried.
        return list(content.encode("utf-8"))

    def prepare(self, req: dict) -> dict:
        """Validate OpenAI request fields and build the upstream Neutrino-2 payload."""
        messages = normalize_messages(req.get("messages"))
        tools, tool_names = request_tools(req)
        effort = normalize_neutrino2_effort(
            req.get("reasoning_effort"),
            default=getattr(self.args, "reasoning_effort", self.model_defaults.default_reasoning_effort),
        )
        max_tokens = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if max_tokens is None:
            max_tokens = _number(req, "max_tokens", getattr(self.args, "max_tokens", None), low=1, integer=True)
        if max_tokens is None:
            max_tokens = min(16384, self.args.context)
        max_tokens = min(int(max_tokens), int(self.args.context))

        sdef = self.model_defaults.sampling.resolve(
            temp=getattr(self.args, "temp", None),
            top_p=getattr(self.args, "top_p", None),
            top_k=getattr(self.args, "top_k", None),
            min_p=getattr(self.args, "min_p", None),
        )
        temp = float(_number(req, "temperature", sdef.temp, low=0.0, high=2.0))
        top_p = float(_number(req, "top_p", sdef.top_p, low=0.01, high=1.0))
        seed = _number(req, "seed", getattr(self.args, "seed", None), low=-(1 << 63), high=(1 << 64) - 1, integer=True)

        payload: dict[str, Any] = {
            "model": str(getattr(self.args, "model_id", None) or "Neutrino-2"),
            "messages": _serialize_messages_for_openai(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": _effort_to_wire(effort),
            "max_tokens": max_tokens,
            "temperature": temp,
            "top_p": top_p,
        }
        if tools:
            payload["tools"] = tools
        if seed is not None:
            payload["seed"] = int(seed)
        if req.get("stop") is not None:
            payload["stop"] = req["stop"]

        return {
            "payload": payload,
            "effort": effort,
            "temp": temp,
            "tool_names": tool_names,
            "ids": [],
        }

    def run(self, job: dict, emit: Callable[[str, Any], None], gone: Callable[[], bool]) -> tuple[dict, str]:
        """Stream a prepared completion from loopback `fermion serve` into `emit`."""
        with self._run_lock:
            if self._closed or (self._proc is not None and self._proc.poll() is not None):
                raise RequestError(503, "Neutrino-2 backend process is not running", "server_error")
            if gone():
                raise ClientGone()

            body = json.dumps(job["payload"], ensure_ascii=False).encode("utf-8")
            tool_names: set[str] = set(job.get("tool_names") or ())
            t0 = time.perf_counter()
            first_token_at: float | None = None
            finish_reason = "stop"
            usage: dict[str, Any] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            fermion_stats: dict[str, Any] = {}
            conn = http.client.HTTPConnection(self._host, self._port, timeout=600.0)
            done_ev = threading.Event()
            cancelled = [False]

            def _watch_cancel() -> None:
                while not done_ev.wait(0.15):
                    try:
                        is_gone = bool(gone())
                    except Exception:
                        is_gone = True
                    if is_gone:
                        cancelled[0] = True
                        sock = getattr(conn, "sock", None)
                        if sock is not None:
                            try:
                                sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        try:
                            conn.close()
                        except OSError:
                            pass
                        return

            watcher = threading.Thread(target=_watch_cancel, name="lamq6-fermion-cancel", daemon=True)
            watcher.start()
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                )
                resp = conn.getresponse()
                if resp.status != 200:
                    err_raw = resp.read().decode("utf-8", errors="replace")
                    err_msg = err_raw
                    try:
                        parsed = json.loads(err_raw)
                        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                            err_msg = str(parsed["error"].get("message") or err_raw)
                    except ValueError:
                        pass
                    raise RequestError(
                        400 if 400 <= resp.status < 500 else 502,
                        f"Neutrino-2 error ({resp.status}): {err_msg}",
                    )

                while True:
                    if cancelled[0] or gone():
                        raise ClientGone()
                    raw_line = resp.fp.readline()  # type: ignore[union-attr]
                    if not raw_line:
                        if cancelled[0] or gone():
                            raise ClientGone()
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if isinstance(chunk.get("error"), dict):
                        err_info = chunk["error"]
                        raise RequestError(500, str(err_info.get("message") or "Neutrino-2 stream failed"))
                    if isinstance(chunk.get("usage"), dict):
                        usage = dict(chunk["usage"])
                    if isinstance(chunk.get("fermion_stats"), dict):
                        fermion_stats = dict(chunk["fermion_stats"])
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice0 = choices[0] if isinstance(choices[0], dict) else {}
                    fin = choice0.get("finish_reason")
                    if isinstance(fin, str) and fin:
                        finish_reason = fin
                    delta = choice0.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        emit("reasoning", rc)
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        emit("content", content)
                    tcalls = delta.get("tool_calls")
                    if isinstance(tcalls, list):
                        for tc in tcalls:
                            if not isinstance(tc, dict):
                                continue
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                            name = fn.get("name")
                            if not isinstance(name, str) or not name:
                                continue
                            if tool_names and name not in tool_names:
                                continue
                            raw_args = fn.get("arguments", "{}")
                            if not isinstance(raw_args, str):
                                raw_args = json.dumps(raw_args, ensure_ascii=False)
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            emit(
                                "tool",
                                {
                                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:24]}"),
                                    "type": "function",
                                    "function": {"name": name, "arguments": raw_args},
                                },
                            )
            except OSError:
                if cancelled[0] or gone():
                    raise ClientGone()
                raise
            finally:
                done_ev.set()
                try:
                    conn.close()
                except OSError:
                    pass
                watcher.join(timeout=1.0)

            now = time.perf_counter()
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
            decode_s = max(1e-6, now - (first_token_at or t0))
            tps = fermion_stats.get("decode_tok_s") or fermion_stats.get("tok_s")
            if not isinstance(tps, (int, float)) or tps <= 0:
                tps = (ct / decode_s) if ct > 0 else 0.0
            if tps > 0:
                self.last_generation_tps = float(tps)
            usage = {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            server_log(
                f"prompt {pt} tok (cached {cached}) | gen {ct} tok ({tps:.1f} tok/s) | "
                f"effort {job['effort']} temp {job['temp']} | {finish_reason} | fermion-neutrino2"
            )
            return usage, finish_reason
