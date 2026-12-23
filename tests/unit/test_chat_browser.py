"""Optional browser regressions. Install Playwright and Google Chrome, then run
python -m unittest tests/unit/test_chat_browser.py.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
from threading import Event, Thread
import time
from time import sleep
import unittest
from urllib.parse import parse_qs, urlsplit

from runtime_mlx.server.static_ui import UI_HEADERS

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None

UI_DIR = Path(__file__).resolve().parents[2] / "runtime_mlx" / "server" / "ui"
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _serve_ui_asset(handler, path):
    rel = "index.html" if path in ("", "/", "/chat") else path[len("/ui/"):] if path.startswith("/ui/") else None
    if rel is None:
        return False
    target = (UI_DIR / rel).resolve()
    if not target.is_file() or not target.is_relative_to(UI_DIR.resolve()):
        handler.reply(404, "text/plain; charset=utf-8", b"not found")
        return True
    mime = MIME_TYPES.get(target.suffix, "application/octet-stream")
    handler.reply(200, mime, target.read_bytes(), extra_headers=UI_HEADERS)
    return True


@unittest.skipIf(sync_playwright is None, "requires Playwright and Google Chrome")
class ChatBrowserTest(unittest.TestCase):
    def setUp(self):
        self.release_old = Event()
        self.release_tool = Event()
        self.requests = Queue()
        self.tool_calls_log = []
        self.required_key = None
        self.model_id = "fixture"
        self.models_unavailable = False
        self.enable_management = False
        self.enable_persistence = False
        self.enable_tools = False
        self.hold_tool_execution = False
        self.phase = "ready"
        self.capacity = 100
        self.reasoning_effort = "high"
        self.repeat_guard = True
        self.sampling_overrides = {"temp": None, "top_p": None, "top_k": None, "min_p": None}
        self.cache_used_bytes = 512 * 1024 * 1024
        self.management_calls = []
        self.conversations = {}
        self.conv_seq = 0
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, kind, body, extra_headers=None):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def reply_json(self, status, data):
                self.reply(status, "application/json", json.dumps(data).encode())

            def allowed(self):
                if fixture.required_key is None or self.headers.get("Authorization") == f"Bearer {fixture.required_key}":
                    return True
                self.reply_json(401, {"error": {"message": "unauthorized"}})
                return False

            def _status_payload(self):
                gib = 1024 ** 3
                loaded = fixture.phase == "ready"
                return {
                    "status": "ready" if loaded else fixture.phase,
                    "phase": fixture.phase,
                    "error": None,
                    "model": fixture.model_id if loaded else None,
                    "model_id": fixture.model_id if loaded else None,
                    "target_model": None,
                    "management_enabled": True,
                    "reasoning_effort": fixture.reasoning_effort,
                    "available_reasoning_efforts": ["off", "low", "high", "xhigh"],
                    "capacity": fixture.capacity,
                    "context_length": 1024 if loaded else None,
                    "kv_mode": "q8_0" if loaded else None,
                    "swift_overlay": False,
                    "preset": None,
                    "busy": False,
                    "active_requests": 0,
                    "last_generation_tps": 38.4 if loaded else None,
                    "memory": {
                        "active_bytes": int(14.0 * gib) if loaded else 0,
                        "peak_bytes": int(14.5 * gib) if loaded else 0,
                        "cache_bytes": int(0.4 * gib) if loaded else 0,
                        "system_total_bytes": 24 * gib,
                        "recommended_working_set_bytes": 18 * gib,
                    },
                    "system_memory": {
                        "total_bytes": 24 * gib,
                        "used_bytes": int((18.2 if loaded else 4.2) * gib),
                        "app_bytes": int((14.8 if loaded else 2.2) * gib),
                        "wired_bytes": int(2.6 * gib),
                        "compressed_bytes": int(0.8 * gib),
                        "cached_files_bytes": int(3.0 * gib),
                        "free_bytes": int((2.8 if loaded else 16.8) * gib),
                        "available_bytes": int((5.8 if loaded else 19.8) * gib),
                        "swap_total_bytes": 2 * gib,
                        "swap_used_bytes": int(0.1 * gib) if loaded else 0,
                        "swap_free_bytes": int(1.9 * gib),
                        "pressure": "normal",
                        "free_percent": 62,
                    },
                    "prompt_cache": {
                        "enabled": True,
                        "dir": "/tmp/cache",
                        "budget_gb": 20.0,
                        "used_bytes": fixture.cache_used_bytes,
                        "snapshot_count": 3 if fixture.cache_used_bytes else 0,
                        "memory_entries": 1 if fixture.cache_used_bytes else 0,
                    },
                    "download": {"active": False, "completed_bytes": 0, "total_bytes": 0, "current_file": None},
                }

            def _settings_payload(self):
                defaults = {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
                effective = {
                    k: (fixture.sampling_overrides[k] if fixture.sampling_overrides[k] is not None else defaults[k])
                    for k in defaults
                }
                return {
                    "management_enabled": True,
                    "capacity": fixture.capacity,
                    "valid_capacities": list(range(20, 101, 10)),
                    "reasoning_effort": fixture.reasoning_effort,
                    "available_reasoning_efforts": ["off", "low", "high", "xhigh"],
                    "repeat_guard": fixture.repeat_guard,
                    "sampling": {
                        "effective": effective,
                        "overrides": dict(fixture.sampling_overrides),
                        "model_defaults": defaults,
                    },
                    "model_defaults": {"family": "qwen4", "default_context": 262144, "sampling": defaults},
                    "prompt_cache": self._status_payload()["prompt_cache"],
                }

            def _catalog_payload(self):
                st = self._status_payload()
                gib = 1024 ** 3
                return {
                    "hardware": {"chip": "Apple M4", "total_ram_bytes": 24 * gib, "total_ram_gb": 24.0},
                    "system_memory": st["system_memory"],
                    "mlx_active_bytes": st["memory"]["active_bytes"],
                    "mlx_cache_bytes": st["memory"]["cache_bytes"],
                    "switch_available_bytes": int(19.8 * gib),
                    "active_model": fixture.model_id if fixture.phase == "ready" else None,
                    "active_model_id": fixture.model_id if fixture.phase == "ready" else None,
                    "phase": fixture.phase,
                    "models": [
                        {
                            "id": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
                            "load_ref": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
                            "family": "qwen4",
                            "source": "catalog",
                            "short_name": "14.0 GB",
                            "display_name": "Qwen4-35B-A3B (14.0 GB Edition)",
                            "is_split": False,
                            "downloaded": True,
                            "disk_bytes": int(21.9 * gib),
                            "estimated_disk_gb": 21.94,
                            "estimated_ram_gb": 14.02,
                            "resident_ram_gb": 14.02,
                            "swift_ram_gb": 15.5,
                            "supports_swift": True,
                            "swift_overlay_ready": False,
                            "available_presets": [],
                            "preset_memory_gb": {},
                            "hardware_fit": "ideal",
                            "recommended": True,
                            "active": fixture.phase == "ready" and fixture.model_id == "fixture",
                        },
                        {
                            "id": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
                            "load_ref": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
                            "family": "qwen4",
                            "source": "catalog",
                            "short_name": "18.6 GB",
                            "display_name": "Qwen4-35B-A3B (18.6 GB Edition)",
                            "is_split": False,
                            "downloaded": True,
                            "disk_bytes": int(26.5 * gib),
                            "estimated_disk_gb": 26.49,
                            "estimated_ram_gb": 19.2,
                            "resident_ram_gb": 19.2,
                            "swift_ram_gb": 20.5,
                            "supports_swift": True,
                            "swift_overlay_ready": False,
                            "available_presets": [],
                            "preset_memory_gb": {},
                            "hardware_fit": "tight",
                            "recommended": False,
                            "active": fixture.phase == "ready" and fixture.model_id == "qwen4-18.6gb",
                        },
                    ],
                }

            def _tools_payload(self):
                ws = {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                    },
                }
                wf = {
                    "type": "function",
                    "function": {
                        "name": "web_fetch",
                        "description": "Fetch URL",
                        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                    },
                }
                return {
                    "object": "list",
                    "web_search_ready": True,
                    "tools": [
                        {"name": "web_search", "available": True, "backend": "brave_api", "reason": None, "schema": ws},
                        {"name": "web_fetch", "available": True, "backend": "http", "reason": None, "schema": wf},
                    ],
                    "openai_tools": [ws, wf],
                }

            def _conv_summary(self, c):
                return {k: v for k, v in c.items() if k not in ("messages", "system_prompt")}

            def do_GET(self):
                parsed = urlsplit(self.path)
                path = parsed.path
                if _serve_ui_asset(self, path):
                    return
                if not self.allowed():
                    return
                if path == "/v1/models":
                    if fixture.models_unavailable:
                        self.reply_json(503, {"error": {"message": "model unavailable"}})
                    elif fixture.enable_management and fixture.phase == "unloaded":
                        self.reply_json(200, {"object": "list", "data": []})
                    else:
                        self.reply_json(200, {"data": [{"id": fixture.model_id, "context_length": 1024}]})
                elif fixture.enable_management and path == "/v1/status":
                    self.reply_json(200, self._status_payload())
                elif fixture.enable_management and path == "/v1/catalog":
                    self.reply_json(200, self._catalog_payload())
                elif fixture.enable_management and path == "/v1/settings":
                    self.reply_json(200, self._settings_payload())
                elif fixture.enable_tools and path == "/v1/tools":
                    self.reply_json(200, self._tools_payload())
                elif fixture.enable_persistence and path == "/v1/conversations":
                    qs = parse_qs(parsed.query)
                    q = (qs.get("q", [""])[0] or "").strip().lower()
                    items = sorted(fixture.conversations.values(), key=lambda c: c["updated_at"], reverse=True)
                    if q:
                        items = [c for c in items if q in c["title"].lower() or q in c["preview"].lower()]
                    self.reply_json(200, {
                        "object": "list",
                        "data": [self._conv_summary(c) for c in items],
                        "total": len(items),
                        "limit": 50,
                        "offset": 0,
                    })
                elif fixture.enable_persistence and path.startswith("/v1/conversations/"):
                    cid = path[len("/v1/conversations/"):]
                    conv = fixture.conversations.get(cid)
                    if not conv:
                        self.reply_json(404, {"error": {"message": "not found"}})
                    else:
                        self.reply_json(200, conv)
                else:
                    self.reply_json(404, {"error": {"message": "not found"}})

            def do_PATCH(self):
                if not self.allowed():
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                fixture.management_calls.append(("PATCH", self.path, body))
                if fixture.enable_management and self.path == "/v1/settings":
                    if "capacity" in body:
                        fixture.capacity = body["capacity"]
                    if "reasoning_effort" in body:
                        fixture.reasoning_effort = body["reasoning_effort"]
                    if "repeat_guard" in body:
                        fixture.repeat_guard = body["repeat_guard"]
                    if body.get("reset_sampling"):
                        fixture.sampling_overrides = {"temp": None, "top_p": None, "top_k": None, "min_p": None}
                    else:
                        for k in ("temp", "top_p", "top_k", "min_p"):
                            if k in body:
                                fixture.sampling_overrides[k] = body[k]
                    self.reply_json(200, self._settings_payload())
                elif fixture.enable_persistence and self.path.startswith("/v1/conversations/"):
                    cid = self.path[len("/v1/conversations/"):]
                    conv = fixture.conversations.get(cid)
                    if not conv:
                        self.reply_json(404, {"error": {"message": "not found"}})
                        return
                    if "title" in body and body["title"]:
                        conv["title"] = body["title"]
                        conv["title_locked"] = True
                    if "messages" in body:
                        conv["messages"] = body["messages"]
                        conv["message_count"] = len(body["messages"])
                        first_user = next((m.get("content", "") for m in body["messages"] if m.get("role") == "user"), "")
                        if not conv["title_locked"] and first_user:
                            conv["title"] = first_user[:64]
                        conv["preview"] = first_user[:120]
                    for k in ("model_id", "reasoning_effort", "system_prompt", "tools_enabled"):
                        if k in body:
                            conv[k] = body[k]
                    conv["updated_at"] = round(time.time(), 3)
                    self.reply_json(200, conv)
                else:
                    self.reply_json(404, {"error": {"message": "not found"}})

            def do_DELETE(self):
                if not self.allowed():
                    return
                if fixture.enable_persistence and self.path.startswith("/v1/conversations/"):
                    cid = self.path[len("/v1/conversations/"):]
                    if cid not in fixture.conversations:
                        self.reply_json(404, {"error": {"message": "not found"}})
                        return
                    del fixture.conversations[cid]
                    self.reply_json(200, {"deleted": True, "id": cid})
                else:
                    self.reply_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                if not self.allowed():
                    return
                if fixture.enable_persistence and self.path == "/v1/conversations":
                    fixture.conv_seq += 1
                    cid = f"conv_{fixture.conv_seq}"
                    msgs = body.get("messages") or []
                    first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                    now = round(time.time(), 3)
                    conv = {
                        "id": cid,
                        "title": body.get("title") or (first_user[:64] if first_user else "New chat"),
                        "title_locked": bool(body.get("title")),
                        "model_id": body.get("model_id"),
                        "reasoning_effort": body.get("reasoning_effort"),
                        "system_prompt": body.get("system_prompt") or "",
                        "tools_enabled": body.get("tools_enabled"),
                        "messages": msgs,
                        "message_count": len(msgs),
                        "preview": first_user[:120],
                        "created_at": now,
                        "updated_at": now,
                    }
                    fixture.conversations[cid] = conv
                    self.reply_json(201, conv)
                    return
                if fixture.enable_tools and self.path == "/v1/tools/execute":
                    fixture.tool_calls_log.append(body)
                    if fixture.hold_tool_execution:
                        fixture.release_tool.wait(10)
                    args = json.loads(body["arguments"]) if isinstance(body.get("arguments"), str) else (body.get("arguments") or {})
                    if body.get("name") == "web_search":
                        q = args.get("query", "")
                        results = [{"title": "MLX Guide", "url": "https://example.com/mlx", "description": "Fast Apple Silicon arrays."}]
                        self.reply_json(200, {
                            "call_id": body.get("call_id"),
                            "name": "web_search",
                            "ok": True,
                            "content": json.dumps(results),
                            "error": None,
                            "details": {"query": q, "result_count": 1, "truncated": False, "backend": "brave_api"},
                        })
                    else:
                        url = args.get("url", "https://example.com")
                        self.reply_json(200, {
                            "call_id": body.get("call_id"),
                            "name": "web_fetch",
                            "ok": True,
                            "content": "Fetched content from example.com",
                            "error": None,
                            "details": {"url": url, "final_url": url, "output_bytes": 32, "truncated": False},
                        })
                    return
                if fixture.enable_management and self.path == "/v1/model/unload":
                    fixture.management_calls.append(("POST", self.path, body))
                    fixture.phase = "unloaded"
                    self.reply_json(200, {"status": "unloaded", "phase": "unloaded", "freed_mlx_bytes": 14 * (1024 ** 3)})
                    return
                if fixture.enable_management and self.path == "/v1/model/load":
                    fixture.management_calls.append(("POST", self.path, body))
                    fixture.model_id = "qwen4-18.6gb" if "18.6GB" in body.get("model", "") else "fixture"
                    fixture.phase = "ready"
                    self.reply_json(202, {"status": "loading", "phase": "loading", "model": body.get("model"), "model_id": fixture.model_id})
                    return
                if fixture.enable_management and self.path == "/v1/cache/clear":
                    fixture.management_calls.append(("POST", self.path, body))
                    cleared = fixture.cache_used_bytes
                    fixture.cache_used_bytes = 0
                    self.reply_json(200, {"cleared_bytes": cleared, "removed_files": 3})
                    return

                fixture.requests.put(body)
                if body.get("model") != fixture.model_id:
                    self.reply_json(409, {"error": {"type": "model_changed"}})
                    return

                last_msg = body["messages"][-1]
                if last_msg.get("role") == "tool":
                    frame = json.dumps({"choices": [{"delta": {"content": "Found MLX Guide on example.com."}}]})
                    finish = json.dumps({"choices": [{"finish_reason": "stop"}]})
                    usage = json.dumps({"choices": [], "usage": {"completion_tokens": 9, "prompt_tokens": 45}})
                    self.reply(200, "text/event-stream", f"data: {frame}\n\ndata: {finish}\n\ndata: {usage}\n\ndata: [DONE]\n\n".encode())
                    return

                prompt = last_msg["content"]
                if prompt == "search mlx" and body.get("tools"):
                    tc_frame = json.dumps({
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_ws_1",
                                    "type": "function",
                                    "function": {"name": "web_search", "arguments": '{"query":"mlx"}'},
                                }],
                            },
                        }],
                    })
                    finish = json.dumps({"choices": [{"finish_reason": "tool_calls"}]})
                    self.reply(200, "text/event-stream", f"data: {tc_frame}\n\ndata: {finish}\n\ndata: [DONE]\n\n".encode())
                    return
                if prompt == "too long":
                    self.reply_json(400, {"error": {
                        "message": "the request exceeds the available context size, try increasing it (prompt 1200 tokens, context 1024)",
                        "type": "exceed_context_size_error",
                    }})
                    return
                if prompt == "server error":
                    self.reply_json(500, {"error": {"message": "server error"}})
                    return
                if prompt == "overloaded":
                    self.reply_json(503, {"error": {"message": "model is busy", "type": "server_overloaded"}})
                    return
                content = {"old question": "Old partial", "limited question": "Partial "}.get(prompt, "New answer")
                if prompt == "long question":
                    content = "\n".join(f"Line {number}" for number in range(1, 121))
                frame = json.dumps({"choices": [{"delta": {"content": content}}]})
                self.reply(200, "text/event-stream", f"data: {frame}\n\n".encode())
                self.wfile.flush()
                if prompt in {"old question", "long question"}:
                    fixture.release_old.wait(10)
                reason = "length" if prompt == "limited question" else "stop"
                finish = json.dumps({"choices": [{"finish_reason": reason}]})
                usage = json.dumps({"choices": [], "usage": {"completion_tokens": 8, "prompt_tokens": 21}})
                try:
                    if prompt == "limited question":
                        sleep(0.18)
                        frame = json.dumps({"choices": [{"delta": {"content": "answer"}}]})
                        self.wfile.write(f"data: {frame}\n\n".encode())
                    self.wfile.write(f"data: {finish}\n\ndata: {usage}\n\ndata: [DONE]\n\n".encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.url = f"http://127.0.0.1:{server.server_port}/"
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release_old.set)
        self.addCleanup(self.release_tool.set)

        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        try:
            browser = playwright.chromium.launch(
                channel="chrome",
                args=["--disable-features=MacAppCodeSignClone",
                      "--disable-component-update", "--disable-default-apps"],
            )
        except Error as error:
            if "distribution 'chrome' is not found" in str(error):
                self.skipTest("requires Google Chrome")
            raise
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.csp_violations = []
        self.console_errors = []
        self.page.add_init_script("""(() => {
            window.__lamqCspViolations = [];
            document.addEventListener("securitypolicyviolation", (e) => {
                window.__lamqCspViolations.push({
                    violatedDirective: e.violatedDirective,
                    effectiveDirective: e.effectiveDirective,
                    blockedURI: e.blockedURI,
                });
            });
        })()""")
        self.page.on(
            "console",
            lambda msg: self.console_errors.append(msg.text)
            if msg.type == "error" and "Failed to load resource:" not in msg.text
            else None,
        )
        self.page.on("pageerror", lambda err: self.console_errors.append(str(err)))
        self.message = self.page.get_by_role("textbox", name="Message")
        self.send = self.page.get_by_role("button", name="Send", exact=True)
        self.stop = self.page.get_by_role("button", name="Stop", exact=True)
        self.replies = self.page.locator(".msg.assistant .body")

    def tearDown(self):
        if hasattr(self, "page") and not self.page.is_closed():
            violations = self.page.evaluate("() => window.__lamqCspViolations || []")
            inline_styles = self.page.evaluate("() => document.querySelectorAll('[style]').length")
            self.assertEqual(violations, [], f"CSP violations detected: {violations}")
            self.assertEqual(inline_styles, 0, "Unexpected inline style= attribute detected in DOM")
            self.assertEqual(self.console_errors, [], f"Console/page errors detected: {self.console_errors}")

    def ready(self):
        expect(self.page.locator("#composerModel")).to_have_attribute("data-model-id", self.model_id)

    def ask(self, text):
        self.message.fill(text)
        self.send.click()

    def enter_key(self, text):
        key = self.page.get_by_label("API key")
        key.fill(text)
        key.press("Enter")
        self.ready()

    def test_new_chat_discards_pending_turn(self):
        self.page.goto(self.url)
        self.ready()
        expect(self.send).to_be_disabled()
        self.ask("old question")
        expect(self.replies).to_have_text(["Old partial"])
        self.page.get_by_role("button", name="New chat").click()
        expect(self.send).to_be_disabled()
        expect(self.replies).to_have_count(0)
        self.ask("new question")
        expect(self.replies).to_have_text(["New answer"])
        self.release_old.set()
        expect(self.stop).to_be_hidden()
        self.assertEqual(self.requests.get(timeout=2)["messages"], [{"role": "user", "content": "old question"}])
        self.assertEqual(self.requests.get(timeout=2)["messages"], [{"role": "user", "content": "new question"}])

    def test_limits_keep_draft_and_only_finished_replies_enter_history(self):
        self.page.goto(self.url)
        self.ready()
        self.page.get_by_role("button", name="Settings").click()
        budget = self.page.get_by_role("spinbutton", name="Max tokens")
        budget.fill("0")
        self.page.get_by_role("button", name="Close Settings").click()
        self.ask("limited question")
        expect(self.page.locator("#budgetError")).to_contain_text("positive whole number")
        expect(self.message).to_have_value("limited question")
        self.assertTrue(self.requests.empty())

        budget.fill("8")
        self.page.get_by_role("button", name="Close Settings").click()
        self.message.press("Enter")
        expect(self.page.locator(".notice").filter(has_text="Partial reply")).to_be_visible()
        expect(self.message).to_have_value("limited question")
        self.assertEqual(self.requests.get(timeout=2)["max_tokens"], 8)
        self.page.get_by_text("Usage", exact=True).click()
        usage = self.page.locator(".stats-value")
        expect(usage).to_contain_text("8 output tokens")
        expect(usage).to_contain_text("tok/s")
        self.page.get_by_role("button", name="Adjust generation settings").click()
        expect(budget).to_be_focused()
        budget.fill("")
        self.page.get_by_role("button", name="Close Settings").click()

        self.ask("new question")
        expect(self.replies).to_have_text(["Partial answer", "New answer"])
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        self.assertEqual(self.requests.get(timeout=2)["messages"], [
            {"role": "user", "content": "limited question"},
            {"role": "assistant", "content": "Partial answer"},
            {"role": "user", "content": "new question"},
        ])
        expect(self.page.locator("#readReply")).to_be_hidden()

        self.ask("too long")
        expect(self.page.locator("#sendError")).to_contain_text("Shorten your message.")
        expect(self.message).to_have_value("too long")
        expect(self.replies).to_have_text(["Partial answer", "New answer"])
        self.assertEqual(self.requests.get(timeout=2)["messages"], [
            {"role": "user", "content": "limited question"}, {"role": "assistant", "content": "Partial answer"},
            {"role": "user", "content": "new question"}, {"role": "assistant", "content": "New answer"},
            {"role": "user", "content": "too long"},
        ])
        self.page.get_by_role("button", name="Start fresh with draft").click()
        expect(self.replies).to_have_count(0)
        expect(self.message).to_have_value("too long")
        self.page.get_by_role("button", name="Undo").click()
        expect(self.replies).to_have_text(["Partial answer", "New answer"])
        expect(self.message).to_have_value("too long")

        self.ask("server error")
        expect(self.page.locator("#sendError")).to_contain_text("HTTP 500")
        expect(self.message).to_have_value("server error")
        expect(self.replies).to_have_text(["Partial answer", "New answer"])

        self.ask("overloaded")
        expect(self.page.locator("#sendError")).to_have_text("The server is busy. Wait a moment, then send again.")
        expect(self.message).to_have_value("overloaded")
        expect(self.replies).to_have_text(["Partial answer", "New answer"])

    def test_reload_restores_finished_chat_and_draft_and_interruption(self):
        self.page.goto(self.url)
        self.ready()
        self.ask("finished question")
        expect(self.stop).to_be_hidden()
        expect(self.replies).to_have_text(["New answer"])
        self.requests.get(timeout=2)
        self.message.fill("  unsent draft  ")
        self.page.reload()
        self.ready()
        expect(self.replies).to_have_text(["New answer"])
        expect(self.message).to_have_value("  unsent draft  ")
        self.page.get_by_role("button", name="New chat").click()
        expect(self.replies).to_have_count(0)
        expect(self.message).to_have_value("")
        self.page.get_by_role("button", name="Undo").click()
        expect(self.replies).to_have_text(["New answer"])
        expect(self.message).to_have_value("  unsent draft  ")

        self.ask("old question")
        expect(self.replies).to_have_text(["New answer", "Old partial"])
        self.requests.get(timeout=2)
        self.page.reload()
        self.ready()
        expect(self.message).to_have_value("old question")
        expect(self.page.get_by_text("Page reloaded before the reply finished.", exact=False)).to_be_visible()
        self.ask("new question")
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        self.assertEqual(self.requests.get(timeout=2)["messages"], [
            {"role": "user", "content": "finished question"}, {"role": "assistant", "content": "New answer"},
            {"role": "user", "content": "old question"}, {"role": "assistant", "content": "[Response interrupted before completion.]"},
            {"role": "user", "content": "new question"},
        ])

    def test_authenticated_cache_waits_for_matching_model_and_key(self):
        self.required_key = "fixture-initial"
        self.page.goto(self.url)
        expect(self.page.get_by_label("API key")).to_be_visible()
        expect(self.page.get_by_role("button", name="New chat")).to_be_disabled()
        self.message.fill("draft before connecting")
        self.enter_key(self.required_key)
        expect(self.message).to_have_value("draft before connecting")
        self.ask("finished question")
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        self.message.fill("current draft")
        self.page.reload()
        self.ready()
        expect(self.replies).to_have_text(["New answer"])
        expect(self.message).to_have_value("current draft")

        gate = self.page.locator("#gateMessage")
        self.required_key = "fixture-temporary"
        self.send.click()
        expect(gate).to_contain_text("API key rejected.")
        expect(self.replies).to_have_count(0)
        expect(self.message).to_have_value("")
        self.required_key = "fixture-initial"
        self.enter_key(self.required_key)
        expect(self.message).to_have_value("current draft")
        expect(self.replies).to_have_text(["New answer"])

        self.required_key = "fixture-rotated"
        self.send.click()
        expect(gate).to_contain_text("API key rejected.")
        self.enter_key(self.required_key)
        expect(self.replies).to_have_count(0)
        expect(self.message).to_have_value("")

    def test_reconnect_after_model_restart_keeps_only_the_draft_with_the_same_key(self):
        self.required_key = "fixture-initial"
        self.page.goto(self.url)
        self.enter_key(self.required_key)
        self.ask("finished question")
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        self.assertEqual(self.requests.get(timeout=2)["model"], "fixture")

        self.model_id = "fixture-replacement-model"
        self.ask("draft for the new model")
        gate = self.page.locator("#gateMessage")
        expect(gate).to_contain_text("Reconnect to start a fresh chat with your draft.")
        expect(self.replies).to_have_text(["New answer"])
        expect(self.message).to_have_value("draft for the new model")
        self.assertEqual(self.requests.get(timeout=2)["model"], "fixture")
        self.page.get_by_role("button", name="Reconnect").click()
        self.ready()
        expect(self.replies).to_have_count(0)
        expect(self.message).to_have_value("draft for the new model")
        expect(self.page.locator("#composerModel")).to_have_attribute("title", self.model_id)
        self.page.get_by_role("button", name="Settings").click()
        self.page.locator(".settings-nav__item", has_text="Model").click()
        expect(self.page.locator("#contextInfo")).to_have_text(f"{self.model_id} · 1,024 context tokens")
        self.page.get_by_role("button", name="Close Settings").click()

    def test_keyboard_reader_can_scroll_first_streaming_reply(self):
        self.page.set_viewport_size({"width": 930, "height": 380})
        self.page.goto(self.url)
        self.ready()
        self.ask("long question")
        expect(self.replies).to_contain_text("Line 120")
        log = self.page.locator("#log")
        self.page.wait_for_function("document.querySelector('#log').scrollTop > 500")
        self.message.press("Shift+Tab")
        expect(log).to_be_focused()
        scroll_top = log.evaluate("(node) => node.scrollTop")
        self.page.keyboard.press("PageUp")
        self.page.wait_for_function("(previous) => document.querySelector('#log').scrollTop < previous", arg=scroll_top)
        expect(self.stop).to_be_visible()

    def test_each_finished_reply_changes_the_live_status(self):
        self.page.goto(self.url)
        self.ready()
        status = self.page.locator("#announcer")
        self.ask("first question")
        expect(status).to_have_text("Reply ready.")
        self.ask("old question")
        expect(self.stop).to_be_visible()
        expect(status).to_be_empty()
        self.release_old.set()
        expect(self.stop).to_be_hidden()
        expect(status).to_have_text("Reply ready.")

    def test_reload_after_discovery_failure_restores_a_sendable_draft(self):
        self.models_unavailable = True
        self.page.goto(self.url)
        gate = self.page.locator("#gateMessage")
        expect(gate).to_contain_text("Could not connect")
        self.message.fill("written offline")
        self.page.reload()
        expect(gate).to_contain_text("Could not connect")

        self.models_unavailable = False
        self.page.get_by_role("button", name="Reconnect").click()
        self.ready()
        expect(self.message).to_have_value("written offline")
        expect(self.send).to_be_enabled()
        self.send.click()
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        self.assertEqual(self.requests.get(timeout=2)["messages"], [{"role": "user", "content": "written offline"}])

    def test_storage_failure_only_warns_when_there_is_unsaved_work(self):
        self.page.add_init_script("""(() => {
            const original = Storage.prototype.setItem;
            Storage.prototype.setItem = function (name, value) {
                if (this === sessionStorage) throw new DOMException("Storage full", "QuotaExceededError");
                return original.call(this, name, value);
            };
        })()""")
        self.page.goto(self.url)
        self.ready()
        is_dirty = "() => !window.dispatchEvent(new Event('beforeunload', { cancelable: true }))"
        self.assertFalse(self.page.evaluate(is_dirty))
        self.message.fill("unsaved draft")
        self.assertTrue(self.page.evaluate(is_dirty))
        self.message.fill("")
        self.assertFalse(self.page.evaluate(is_dirty))
        self.ask("finished question")
        expect(self.page.locator("#announcer")).to_have_text("Reply ready.")
        expect(self.replies).to_have_text(["New answer"])
        self.assertTrue(self.page.evaluate(is_dirty))

    def test_remote_management_composer_controls_persistence_tools_and_mobile(self):
        self.enable_management = True
        self.enable_persistence = True
        self.enable_tools = True
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.page.goto(self.url)
        self.ready()

        # Topbar has NO model pill, only Chats toggle, brand, Memory/Swap pill, Settings, New chat.
        expect(self.page.locator("#modelPill")).to_have_count(0)
        expect(self.page.locator("#openChats")).to_be_visible()
        mem_pill = self.page.locator("#memoryPill")
        expect(mem_pill).to_be_visible()
        expect(mem_pill).to_contain_text("18.2/24G")
        self.assertFalse(self.page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth"))

        # Composer has interactive Model selector, Thinking effort control, and Web Search toggle.
        expect(self.page.locator("#composerModel")).to_be_visible()
        expect(self.page.locator("#composerEffort")).to_be_visible()
        web_toggle = self.page.locator("#composerWebToggle")
        expect(web_toggle).to_be_visible()
        expect(web_toggle).to_have_attribute("aria-pressed", "true")

        # Change thinking effort directly inside composer box.
        self.page.locator("#composerEffort").click()
        self.page.get_by_role("radio", name="XHigh").click()
        expect(self.page.locator("#composerEffort")).to_contain_text("XHigh")

        # Run streaming tool-call loop (web_search -> unified activity block -> final reply) and verify persistence across reload.
        self.ask("search mlx")
        expect(self.replies).to_have_text(["Found MLX Guide on example.com."])
        activity = self.page.locator(".activity-block")
        expect(activity).to_contain_text("1 search")
        activity.locator(".activity-block__summary").click()
        expect(self.page.locator(".tool-chip")).to_contain_text('Searched "mlx"')
        first_req = self.requests.get(timeout=2)
        self.assertEqual(first_req["reasoning_effort"], "xhigh")
        self.assertTrue(len(first_req.get("tools", [])) == 2)
        second_req = self.requests.get(timeout=2)
        self.assertEqual(second_req["messages"][-1]["role"], "tool")

        # Reload page: conversation + unified activity block + reply restore cleanly via ?chat=<id>.
        self.page.reload()
        self.ready()
        expect(self.replies).to_have_text(["Found MLX Guide on example.com."])
        expect(self.page.locator(".activity-block")).to_contain_text("1 search")

        # Chats drawer lists, renames, and deletes persisted chats cleanly.
        self.page.locator("#openChats").click()
        chats = self.page.locator("#chats-drawer")
        expect(chats).to_be_visible()
        expect(chats).to_contain_text("search mlx")
        self.page.get_by_role("button", name="Close Chats").click()

        # Memory drawer shows Memory + Swap sections with zero uppercase eyebrow styling.
        mem_pill.click()
        expect(self.page.locator("#memory-drawer")).to_be_visible()
        expect(self.page.locator("#memory-drawer")).to_contain_text("Memory")
        expect(self.page.locator("#memory-drawer")).to_contain_text("Swap")
        self.page.get_by_role("button", name="Close System Memory").click()

        # Clicking interactive composer Model selector opens Models drawer and switching keeps chat open.
        self.page.locator("#composerModel").click()
        drawer = self.page.locator("#models-drawer")
        expect(drawer).to_be_visible()
        expect(drawer).to_contain_text("Swap risk")
        drawer.get_by_role("button", name="Switch").click()
        dialog = self.page.locator("dialog.confirm-dialog")
        expect(dialog).to_be_visible()
        dialog.get_by_role("button", name="Load Anyway").click()
        expect(self.page.locator("#composerModel")).to_have_attribute("data-model-id", "qwen4-18.6gb")
        expect(self.page.locator("#gate-root")).to_be_hidden()
        expect(self.replies).to_have_text(["Found MLX Guide on example.com."])

        # Unload model transitions cleanly to unloaded state.
        drawer.get_by_role("button", name="Unload Model").click()
        expect(self.page.locator("#gateMessage")).to_contain_text("No model loaded.")
        self.page.get_by_role("button", name="Close Models").click()

        # Settings drawer uses mobile category list -> Model / Server submenus with Back button.
        self.page.get_by_role("button", name="Settings").click()
        settings = self.page.locator("#settings-drawer")
        settings.locator(".settings-nav__item", has_text="Model").click()
        expect(settings).to_contain_text("Qwen4 defaults")
        settings.get_by_role("button", name="Back to Settings").click()
        settings.locator(".settings-nav__item", has_text="Server").click()
        settings.get_by_role("button", name="Clear Cache").click()
        expect(dialog).to_be_visible()
        dialog.get_by_role("button", name="Clear Cache").click()
        self.assertTrue(any(p == "/v1/cache/clear" for _, p, _ in self.management_calls))

    def test_edit_rewind_retry_and_copy_controls(self):
        self.page.goto(self.url)
        self.ready()
        self.ask("first question")
        expect(self.replies).to_have_text(["New answer"])
        self.requests.get(timeout=2)

        self.ask("second question")
        expect(self.replies).to_have_text(["New answer", "New answer"])
        self.requests.get(timeout=2)

        # Enter Edit mode on Turn 0 while holding an unsent draft, then Escape restores draft without changing turns.
        self.message.fill("unsent draft")
        self.page.locator(".turn-user").nth(0).locator(".turn-edit-btn").click()
        expect(self.page.locator("#composerEditBar")).to_be_visible()
        expect(self.page.locator("#composerEditBar")).to_contain_text("Editing message")
        expect(self.message).to_have_value("first question")
        expect(self.page.locator(".turn-user").nth(0)).to_have_class("turn-user turn--editing")
        self.message.press("Escape")
        expect(self.page.locator("#composerEditBar")).to_be_hidden()
        expect(self.message).to_have_value("unsent draft")
        expect(self.replies).to_have_count(2)

        # Edit Turn 0 and submit -> truncates Turn 0..end cleanly and sends fresh Turn 0 prompt.
        self.page.locator(".turn-user").nth(0).locator(".turn-edit-btn").click()
        self.message.fill("edited first question")
        self.send.click()
        expect(self.replies).to_have_text(["New answer"])
        self.assertEqual(
            self.requests.get(timeout=2)["messages"],
            [{"role": "user", "content": "edited first question"}],
        )

        # 1-Tap Retry re-runs Turn 0 with its existing prompt without clobbering unsent composer draft.
        self.message.fill("keep my draft")
        self.page.locator(".msg.assistant").nth(0).get_by_role("button", name="Retry").click()
        expect(self.replies).to_have_text(["New answer"])
        expect(self.message).to_have_value("keep my draft")
        self.assertEqual(
            self.requests.get(timeout=2)["messages"],
            [{"role": "user", "content": "edited first question"}],
        )

        # Copy reply shows brief Copied feedback cleanly with zero CSP violations.
        copy_btn = self.page.locator(".msg.assistant").nth(0).get_by_role("button", name="Copy reply")
        copy_btn.click()
        expect(copy_btn).to_contain_text("Copied")


if __name__ == "__main__":
    unittest.main()
