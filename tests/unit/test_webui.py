"""Static, security, architecture, anti-slop, and JavaScriptCore unit tests for the modular Web UI."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "runtime_mlx" / "server" / "ui"
JSC_PATH = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")

ALLOWED_UI_SUBDIRS = {"", "styles", "lib", "primitives", "views"}
ALLOWED_EXTENSIONS = {".html", ".js", ".css", ".svg"}


def _all_ui_files() -> list[Path]:
    return sorted(p for p in UI_DIR.rglob("*") if p.is_file())


def _js_files() -> list[Path]:
    return sorted(UI_DIR.rglob("*.js"))


def _css_files() -> list[Path]:
    return sorted((UI_DIR / "styles").glob("*.css"))


class WebUIStaticArchitectureTest(unittest.TestCase):
    def test_directory_layout_matches_package_data_globs(self):
        self.assertTrue(UI_DIR.is_dir(), "runtime_mlx/server/ui/ must exist")
        files = _all_ui_files()
        self.assertGreaterEqual(len(files), 24)
        for path in files:
            rel = path.relative_to(UI_DIR)
            parent = "" if len(rel.parts) == 1 else "/".join(rel.parts[:-1])
            self.assertIn(
                parent,
                ALLOWED_UI_SUBDIRS,
                f"Unexpected UI subdirectory {parent!r} for {rel} (must match pyproject.toml globs)",
            )
            self.assertIn(path.suffix, ALLOWED_EXTENSIONS, f"Unexpected asset extension: {rel}")

    def test_index_html_strict_csp_and_local_assets(self):
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        self.assertNotRegex(html, r"<style\b", "index.html must not contain inline <style>")
        self.assertNotRegex(html, r"\bstyle\s*=", "index.html must not contain inline style= attributes")
        script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.S | re.I)
        self.assertEqual(len(script_tags), 1, "index.html should load one ES module entrypoint")
        attrs, body = script_tags[0]
        self.assertIn('type="module"', attrs)
        self.assertIn('src="/ui/app.js"', attrs)
        self.assertEqual(body.strip(), "", "inline <script> body violates script-src 'self'")

        refs = re.findall(r'(?:href|src)="/ui/([^"]+)"', html)
        self.assertTrue(refs)
        for ref in refs:
            self.assertTrue((UI_DIR / ref).is_file(), f"Missing asset referenced by index.html: /ui/{ref}")

    def test_zero_external_urls_personal_paths_innerhtml_or_inline_styles(self):
        forbidden_patterns = [
            (re.compile(r"\binnerHTML\b|\bblob:", re.I), "HTML injection or blob URL"),
            (re.compile(r"https?://", re.I), "external URL (must work 100% offline/LAN/Tailscale)"),
            (re.compile(r"(?:/Users/|/Volumes/)"), "personal filesystem path"),
            (re.compile(r"\.(?:innerHTML|outerHTML)\b|insertAdjacentHTML|document\.write"), "unsafe HTML injection"),
            (re.compile(r"""["']style["']\s*:|\bsetAttribute\s*\(\s*["']style["']|\.style\."""), "inline style mutation"),
            (re.compile(r"\bcommitStyles\s*\("), "WAAPI commitStyles() writes inline style= attribute"),
        ]
        for path in _all_ui_files():
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT)
            for pattern, reason in forbidden_patterns:
                if reason.startswith("external URL"):
                    cleaned = text.replace("http://www.w3.org/2000/svg", "")
                    self.assertIsNone(pattern.search(cleaned), f"{rel} contains {reason}")
                else:
                    self.assertIsNone(pattern.search(text), f"{rel} contains {reason}")

    def test_zero_uppercase_eyebrows_and_zero_filler_prose(self):
        for css_path in _css_files():
            css = css_path.read_text(encoding="utf-8")
            self.assertNotRegex(
                css,
                r"text-transform\s*:\s*uppercase",
                f"{css_path.name} must not use text-transform: uppercase eyebrow styling",
            )

        forbidden_filler = [
            "Enter to send",
            "Loaded and ready for chat",
            "Limit GPU/CPU duty cycle",
            "Stops runaway token repetition",
            "Connect to a lamq6 server to inspect",
            "Later replies use only finished turns",
            "Deletes cached prompt snapshots only",
            "Disk prompt caching is off",
            "No swap in use. Model fits cleanly",
            "Preparing model weights in unified memory",
            "Generation in progress",
        ]
        for path in _js_files():
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(UI_DIR)
            for phrase in forbidden_filler:
                self.assertNotIn(phrase, text, f"{rel} contains removed filler prose: {phrase!r}")

    def test_single_centralized_fetch_client(self):
        fetch_callers = []
        for path in _js_files():
            text = path.read_text(encoding="utf-8")
            if re.search(r"\bfetch\s*\(", text):
                fetch_callers.append(path.relative_to(UI_DIR).as_posix())
        self.assertEqual(fetch_callers, ["lib/api.js"], "All fetch() calls must go through lib/api.js")

    def test_es_module_imports_resolve_and_primitives_are_reused(self):
        import_re = re.compile(r"""import\s+[\s\S]*?from\s+["'](\.[^"']+)["']""")
        for path in _js_files():
            text = path.read_text(encoding="utf-8")
            for rel_spec in import_re.findall(text):
                target = (path.parent / rel_spec).resolve()
                self.assertTrue(target.is_file(), f"Broken ES import {rel_spec!r} in {path.relative_to(UI_DIR)}")

        primitives_index = (UI_DIR / "primitives" / "index.js").read_text(encoding="utf-8")
        for prim in sorted((UI_DIR / "primitives").glob("*.js")):
            if prim.name == "index.js":
                continue
            self.assertIn(f"./{prim.name}", primitives_index, f"{prim.name} not exported from primitives/index.js")

        views_using_primitives = [
            p.name
            for p in sorted((UI_DIR / "views").glob("*.js"))
            if "../primitives/index.js" in p.read_text(encoding="utf-8")
        ]
        self.assertGreaterEqual(len(views_using_primitives), 7, "Views should compose shared UI primitives")

    def test_css_supports_light_dark_mobile_and_accessibility(self):
        tokens = (UI_DIR / "styles" / "tokens.css").read_text(encoding="utf-8")
        primitives = (UI_DIR / "styles" / "primitives.css").read_text(encoding="utf-8")
        layout = (UI_DIR / "styles" / "layout.css").read_text(encoding="utf-8")
        self.assertIn("prefers-color-scheme: dark", tokens)
        self.assertIn('data-theme="dark"', tokens)
        self.assertIn("--tap: 44px", tokens)
        self.assertIn("--control-edge:", tokens)
        self.assertIn("--selected-edge:", tokens)
        self.assertIn("--placeholder:", tokens)
        self.assertIn("prefers-reduced-motion: reduce", tokens)
        self.assertIn("env(safe-area-inset-bottom)", primitives)
        self.assertIn("-webkit-backdrop-filter", primitives)
        self.assertNotIn("#readReply", primitives)
        self.assertIn(":where(", primitives)
        self.assertIn(".field__switch", primitives)
        self.assertIn("grid-template-columns: 1.4fr 1fr 0.75fr;", primitives)
        self.assertIn("grid-template-rows: auto auto minmax(0, 1fr) auto;", primitives)
        self.assertIn("min-height: 0;", primitives)
        self.assertIn("env(safe-area-inset-bottom)", layout)
        self.assertIn("forced-colors: active", layout)
        self.assertIn("field-sizing: content", layout)
        self.assertIn(".turn-edit-btn", layout)
        self.assertIn(".turn--editing", layout)
        self.assertIn(".composer__edit-bar", layout)
        self.assertIn(".turn-footer", layout)
        self.assertIn(".md-table-wrap", layout)
        self.assertIn(".rich-reply a", layout)
        self.assertIn(".rich-reply blockquote", layout)
        self.assertIn(".rich-reply del", layout)
        self.assertIn(".md-task-checkbox", layout)
        self.assertIn(".composer__attachments", layout)
        self.assertIn(".composer__queue-bar", layout)
        self.assertIn(".activity-block", primitives)
        self.assertIn(".settings-shell", primitives)
        favicon = (UI_DIR / "favicon.svg").read_text(encoding="utf-8")
        self.assertIn('viewBox="0 0 112 108"', favicon)
        self.assertIn("<clipPath", favicon)
        self.assertNotIn("<style", favicon)


@unittest.skipUnless(JSC_PATH.is_file(), "requires macOS JavaScriptCore (jsc)")
class WebUIJavaScriptUnitTest(unittest.TestCase):
    def _run_jsc_module(self, source: str) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "test_runner.mjs"
            script_path.write_text(source, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), "-m", str(script_path)],
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                timeout=10,
            )
        if proc.returncode != 0:
            self.fail(f"jsc failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_all_library_primitive_and_view_modules_parse_and_link(self):
        non_boot = [p for p in _js_files() if p.name != "app.js"]
        imports = "\n".join(f'import * as m{i} from "{p.as_posix()}";' for i, p in enumerate(non_boot))
        exports_count = ", ".join(f"Object.keys(m{i}).length" for i in range(len(non_boot)))
        result = self._run_jsc_module(f"{imports}\nprint(JSON.stringify({{ count: [{exports_count}] }}));\n")
        self.assertEqual(len(result["count"]), len(non_boot))
        self.assertTrue(all(c > 0 for c in result["count"]))

    def test_format_ram_fit_relative_time_and_url_safety(self):
        fmt_mod = (UI_DIR / "lib" / "format.js").as_posix()
        script = f"""
import {{
  assessRamFit,
  extractHostname,
  fmtBytes,
  fmtContext,
  fmtEffortLabel,
  fmtPhase,
  fmtRelativeTime,
  formatUsageLine,
  memoryTone,
  normalizeEffortForModel,
  safeHttpUrl,
  shortModelName,
  swapTone,
}} from "{fmt_mod}";

const GiB = 1024 ** 3;
const mac24 = {{
  total_bytes: 24 * GiB,
  used_bytes: Math.round(18.5 * GiB),
  available_bytes: Math.round(5.5 * GiB),
  swap_used_bytes: 0,
  pressure: "normal",
}};
const switchAvail = Math.round(19.5 * GiB);
const nowMs = 1_750_000_000_000;
const nowSec = nowMs / 1000;

print(JSON.stringify({{
  fit11: assessRamFit(11.85, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "fits" }}).level,
  fit14: assessRamFit(14.02, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "ideal" }}).level,
  fit18: assessRamFit(18.57, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "tight" }}).level,
  fit38: assessRamFit(38.4, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "too_large" }}).level,
  swapNormal: swapTone(mac24),
  memNormal: memoryTone(mac24),
  shortQ4: shortModelName("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"),
  shortM5: shortModelName("shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"),
  ctx256k: fmtContext(262144),
  dlPhase: fmtPhase("downloading", {{ completed_bytes: 500, total_bytes: 1000 }}),
  bytesText: fmtBytes(1536 * 1024 * 1024),
  relNow: fmtRelativeTime(nowSec - 15, nowMs),
  relMin: fmtRelativeTime(nowSec - 300, nowMs),
  relHr: fmtRelativeTime(nowSec - 7200, nowMs),
  relYday: fmtRelativeTime(nowSec - 90000, nowMs),
  effortQ4: normalizeEffortForModel("medium", ["off", "low", "high", "xhigh"]),
  effortM5: normalizeEffortForModel("xhigh", ["low", "high", "max"]),
  effortCompact: fmtEffortLabel("xhigh", {{ compact: true }}),
  safeOk: safeHttpUrl("https://docs.example.com/a?b=1"),
  safeJs: safeHttpUrl("javascript:alert(1)"),
  safeData: safeHttpUrl("data:text/html,hi"),
  host: extractHostname("https://www.example.com/foo/bar"),
  usageStr: formatUsageLine({{ ttft_ms: 420, completion_tokens: 120, tps: 41.2, prompt_tokens: 200, cached_tokens: 150, total_ms: 3100 }}),
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["fit11"], "comfortable")
        self.assertEqual(res["fit14"], "comfortable")
        self.assertEqual(res["fit18"], "swap_risk")
        self.assertEqual(res["fit38"], "swap_risk")
        self.assertEqual(res["swapNormal"], "neutral")
        self.assertEqual(res["memNormal"], "ok")
        self.assertEqual(res["shortQ4"], "Qwen4 14.0GB")
        self.assertEqual(res["shortM5"], "Mistral 5 24GB")
        self.assertEqual(res["ctx256k"], "256K")
        self.assertEqual(res["dlPhase"], "Downloading 50%")
        self.assertEqual(res["bytesText"], "1.5 GB")
        self.assertEqual(res["relNow"], "Just now")
        self.assertEqual(res["relMin"], "5m ago")
        self.assertEqual(res["relHr"], "2h ago")
        self.assertEqual(res["relYday"], "Yesterday")
        self.assertEqual(res["effortQ4"], "high")
        self.assertEqual(res["effortM5"], "max")
        self.assertEqual(res["effortCompact"], "XHigh")
        self.assertEqual(res["safeOk"], "https://docs.example.com/a?b=1")
        self.assertIsNone(res["safeJs"])
        self.assertIsNone(res["safeData"])
        self.assertEqual(res["host"], "example.com")
        self.assertIn("41.2 tok/s", res["usageStr"])
        self.assertIn("150 cached", res["usageStr"])

    def test_store_storage_auth_transport_and_api_client(self):
        store_mod = (UI_DIR / "lib" / "store.js").as_posix()
        storage_mod = (UI_DIR / "lib" / "storage.js").as_posix()
        api_mod = (UI_DIR / "lib" / "api.js").as_posix()
        script = f"""
import {{ createStore }} from "{store_mod}";
import {{ canSendAuthKey, readChatIdFromUrl, sameIdentity }} from "{storage_mod}";
import {{ ApiError, createApiClient }} from "{api_mod}";

const s = createStore({{ a: 1, b: "x" }});
let calls = 0;
const unsub = s.subscribe(() => {{ calls++; }});
s.set({{ a: 1 }});
s.set({{ a: 2 }});
unsub();
s.set({{ a: 3 }});

const captured = [];
globalThis.fetch = async (path, init) => {{
  captured.push({{ path, method: init.method, headers: init.headers, body: init.body, mode: init.mode }});
  if (path === "/v1/model/unload") {{
    return {{
      ok: false,
      status: 409,
      headers: {{ get: () => "application/json" }},
      json: async () => ({{ error: {{ message: "generation active", type: "server_busy" }} }}),
    }};
  }}
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => ({{ status: "ok", id: "conv_1", deleted: true }}),
  }};
}};

const api = createApiClient({{ getAuthKey: () => "secret-token", canSendKey: true }});
await api.patchSettings({{ capacity: 80 }});
await api.getTools();
await api.executeTool({{ name: "web_search", arguments: {{ query: "mlx" }}, call_id: "c1" }});
await api.listConversations({{ limit: 20, offset: 5, q: "hello" }});
await api.createConversation({{ title: "Test" }});
await api.getConversation("conv_1");
await api.updateConversation("conv_1", {{ title: "Renamed" }});
await api.deleteConversation("conv_1");
await api.startRun("conv_1", {{ prompt: "Hi" }});
await api.getActiveRun("conv_1");
await api.getRun("run_1");
await api.streamRunEvents("run_1", {{ after: 4 }});
await api.cancelRun("run_1");

let errInfo = null;
try {{
  await api.unloadModel();
}} catch (err) {{
  errInfo = {{ isApiError: err instanceof ApiError, status: err.status, type: err.type }};
}}

print(JSON.stringify({{
  storeVal: s.get().a,
  storeCalls: calls,
  httpsTailscale: canSendAuthKey({{ protocol: "https:", hostname: "mac.tailnet.ts.net" }}),
  httpLoopback: canSendAuthKey({{ protocol: "http:", hostname: "127.0.0.1" }}),
  httpLanBlocked: canSendAuthKey({{ protocol: "http:", hostname: "192.168.1.20" }}),
  chatIdValid: readChatIdFromUrl({{ search: "?chat=abc_123-XYZ" }}),
  chatIdInvalid: readChatIdFromUrl({{ search: "?chat=../bad" }}),
  sameId: sameIdentity({{ model: "m", auth: "a" }}, {{ model: "m", auth: "a" }}),
  diffId: sameIdentity({{ model: "m", auth: "a" }}, {{ model: "n", auth: "a" }}),
  routes: captured.map((c) => `${{c.method}} ${{c.path}}`),
  authHeader: captured[0].headers.Authorization,
  errInfo,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["storeVal"], 3)
        self.assertEqual(res["storeCalls"], 1)
        self.assertTrue(res["httpsTailscale"])
        self.assertTrue(res["httpLoopback"])
        self.assertFalse(res["httpLanBlocked"])
        self.assertEqual(res["chatIdValid"], "abc_123-XYZ")
        self.assertEqual(res["chatIdInvalid"], "")
        self.assertTrue(res["sameId"])
        self.assertFalse(res["diffId"])
        self.assertEqual(res["authHeader"], "Bearer secret-token")
        self.assertEqual(
            res["routes"],
            [
                "PATCH /v1/settings",
                "GET /v1/tools",
                "POST /v1/tools/execute",
                "GET /v1/conversations?limit=20&offset=5&q=hello",
                "POST /v1/conversations",
                "GET /v1/conversations/conv_1",
                "PATCH /v1/conversations/conv_1",
                "DELETE /v1/conversations/conv_1",
                "POST /v1/conversations/conv_1/runs",
                "GET /v1/conversations/conv_1/runs/active",
                "GET /v1/runs/run_1",
                "GET /v1/runs/run_1/events?after=4",
                "POST /v1/runs/run_1/cancel",
                "POST /v1/model/unload",
            ],
        )
        self.assertEqual(res["errInfo"], {"isApiError": True, "status": 409, "type": "server_busy"})

    def test_sse_tool_accumulator_and_conversation_round_trip(self):
        sse_mod = (UI_DIR / "lib" / "sse.js").as_posix()
        script = f"""
import {{
  buildConversationHistory,
  completedTurnState,
  createToolCallAccumulator,
  messagesToTurns,
  readRunEventStream,
  readSSEStream,
  turnsToMessages,
}} from "{sse_mod}";

const acc = createToolCallAccumulator();
acc.addDelta([{{ index: 0, id: "call_1", type: "function", function: {{ name: "web_search", arguments: '{{"query":' }} }}]);
acc.addDelta([{{ index: 0, function: {{ arguments: '"mlx"}}' }} }}]);
acc.addDelta([{{ index: 1, id: "call_2", type: "function", function: {{ name: "web_fetch", arguments: '{{"url":"https://example.com"}}' }} }}]);
const finalized = acc.finalize();
const withoutIndices = createToolCallAccumulator();
withoutIndices.addDelta([{{ id: "a", function: {{ name: "web_search", arguments: "{{" }} }}]);
withoutIndices.addDelta([{{ function: {{ arguments: "}}" }} }}]);
withoutIndices.addDelta([{{ id: "b", function: {{ name: "web_fetch", arguments: "{{" }} }}]);
withoutIndices.addDelta([{{ function: {{ arguments: "}}" }} }}]);

const turns = [
  {{
    prompt: "Find mlx release",
    answer: "MLX 0.25 is out.",
    reasoning: "Plan search\\n\\nSynthesize",
    finalReasoning: "Synthesize",
    steps: [
      {{
        content: "",
        reasoning: "Plan search",
        tool_calls: finalized,
        results: [
          {{
            call_id: "call_1",
            name: "web_search",
            arguments: '{{"query":"mlx"}}',
            status: "done",
            ok: true,
            content: '[{{"title":"MLX","url":"https://example.com/mlx","description":"Fast arrays"}}]',
            error: null,
            details: {{ query: "mlx", result_count: 1 }},
          }},
          {{
            call_id: "call_2",
            name: "web_fetch",
            arguments: '{{"url":"https://example.com"}}',
            status: "done",
            ok: true,
            content: "# MLX Release",
            error: null,
            details: {{ url: "https://example.com", output_bytes: 13 }},
          }},
        ],
      }},
    ],
    state: "complete",
    error: "",
    usageRaw: {{ prompt_tokens: 100, completion_tokens: 20, cached_tokens: 80, tps: 42.5 }},
  }},
];

const stored = turnsToMessages(turns, {{ forStorage: true }});
const restored = messagesToTurns(stored);
const apiHistory = buildConversationHistory(restored, "Be concise.");

const interruptedReload = messagesToTurns([
  {{ role: "user", content: "in flight" }},
  {{
    role: "assistant",
    content: null,
    tool_calls: [{{ id: "tc_open", type: "function", function: {{ name: "web_search", arguments: '{{"query":"pending"}}' }} }}],
  }},
  {{ role: "assistant", content: "", state: "waiting" }},
]);
const runningToolReload = messagesToTurns([
  {{ role: "user", content: "in flight 2" }},
  {{
    role: "assistant",
    content: null,
    tool_calls: [{{ id: "tc_run", type: "function", function: {{ name: "web_fetch", arguments: '{{"url":"https://example.com"}}' }} }}],
  }},
  {{ role: "tool", tool_call_id: "tc_run", name: "web_fetch", content: "", details: {{ status: "running", ok: false }} }},
  {{ role: "assistant", content: "", state: "waiting" }},
]);

const chunks = [
  'data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"c1","type":"function","function":{{"name":"web_search","arguments":"{{\\\\\\"query\\\\\\":\\\\\\"hi\\\\\\"}}"}}}}]}}}}]}}\\n\\n',
  'data: {{"choices":[{{"delta":{{}},"finish_reason":"tool_calls"}}]}}\\n\\ndata: [DONE]\\n\\n',
];
let idx = 0;
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
const fakeResp = {{
  headers: {{ get: () => "text/event-stream; charset=utf-8" }},
  body: {{
    getReader: () => ({{
      read: async () => (idx < chunks.length ? {{ value: chunks[idx++], done: false }} : {{ value: undefined, done: true }}),
      cancel: async () => {{}},
    }}),
  }},
}};
const streamAcc = createToolCallAccumulator();
let reason = null;
const outcome = await readSSEStream(fakeResp, {{
  onEvent: (evt) => {{
    const c = evt.choices?.[0];
    if (c?.finish_reason) reason = c.finish_reason;
    streamAcc.addDelta(c?.delta?.tool_calls);
  }},
  onDone: () => {{}},
}});

const livePreserved = messagesToTurns(
  [
    {{ role: "user", content: "live turn" }},
    {{ role: "assistant", content: "", state: "waiting" }},
  ],
  {{ preserveActiveWaiting: true }},
);

const runChunks = [
  ': keepalive\\n\\n',
  'id: 2\\nevent: delta\\ndata: {{"round":0,"channel":"content","text":"Hel"}}\\n\\n',
  'id: 3\\nevent: delta\\ndata: {{"round":0,"channel":"content","text":"lo"}}\\n\\n',
  'id: 4\\nevent: done\\ndata: {{"run_id":"r1","status":"completed","finish_reason":"stop"}}\\n\\n',
];
let rIdx = 0;
const fakeRunResp = {{
  headers: {{ get: () => "text/event-stream; charset=utf-8" }},
  body: {{
    getReader: () => ({{
      read: async () => (rIdx < runChunks.length ? {{ value: runChunks[rIdx++], done: false }} : {{ value: undefined, done: true }}),
      cancel: async () => {{}},
    }}),
  }},
}};
const runEvents = [];
const runOutcome = await readRunEventStream(fakeRunResp, {{
  onEvent: (evt) => runEvents.push(evt),
}});

print(JSON.stringify({{
  finalized,
  withoutIndices: withoutIndices.finalize(),
  storedRoles: stored.map((m) => m.role),
  restoredCount: restored.length,
  restoredSteps: restored[0].steps.length,
  restoredResults: restored[0].steps[0].results.map((r) => ({{ name: r.name, ok: r.ok, call_id: r.call_id }})),
  restoredAnswer: restored[0].answer,
  restoredReasoning: restored[0].reasoning,
  restoredUsage: restored[0].usage,
  apiHistoryRoles: apiHistory.map((m) => m.role),
  outcome,
  reason,
  streamCalls: streamAcc.finalize(),
  toolCallsState: completedTurnState({{ answer: "" }}, "tool_calls"),
  reloadedState: interruptedReload[0]?.state,
  reloadedToolRes: interruptedReload[0]?.steps?.[0]?.results?.[0],
  runningToolState: runningToolReload[0]?.state,
  runningToolRes: runningToolReload[0]?.steps?.[0]?.results?.[0],
  livePreservedState: livePreserved[0]?.state,
  runOutcome,
  runEvents,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(len(res["finalized"]), 2)
        self.assertEqual([tc["id"] for tc in res["withoutIndices"]], ["a", "b"])
        self.assertEqual([tc["function"]["arguments"] for tc in res["withoutIndices"]], ["{}", "{}"])
        self.assertEqual(res["finalized"][0]["function"], {"name": "web_search", "arguments": '{"query":"mlx"}'})
        self.assertEqual(res["storedRoles"], ["user", "assistant", "tool", "tool", "assistant"])
        self.assertEqual(res["restoredCount"], 1)
        self.assertEqual(res["restoredSteps"], 1)
        self.assertEqual(res["restoredAnswer"], "MLX 0.25 is out.")
        self.assertEqual(res["restoredReasoning"], "Plan search\n\nSynthesize")
        self.assertIn("42.5 tok/s", res["restoredUsage"])
        self.assertEqual(res["apiHistoryRoles"], ["system", "user", "assistant", "tool", "tool", "assistant"])
        self.assertEqual(res["outcome"], "done")
        self.assertEqual(res["reason"], "tool_calls")
        self.assertEqual(res["streamCalls"][0]["function"]["name"], "web_search")
        self.assertEqual(res["toolCallsState"], "tool_calls")
        self.assertEqual(res["reloadedState"], "reloaded")
        self.assertEqual(res["reloadedToolRes"]["status"], "done")
        self.assertFalse(res["reloadedToolRes"]["ok"])
        self.assertEqual(res["reloadedToolRes"]["error"], "Interrupted.")
        self.assertEqual(res["runningToolState"], "reloaded")
        self.assertEqual(res["runningToolRes"]["status"], "done")
        self.assertFalse(res["runningToolRes"]["ok"])
        self.assertEqual(res["runningToolRes"]["error"], "Interrupted.")
        self.assertEqual(res["livePreservedState"], "waiting")
        self.assertEqual(res["runOutcome"], "done")
        self.assertEqual([e["event"] for e in res["runEvents"]], ["delta", "delta", "done"])
        self.assertEqual([e["id"] for e in res["runEvents"]], [2, 3, 4])

    def test_tool_disclosure_security_and_popover_listener_cleanup(self):
        td_mod = (UI_DIR / "primitives" / "tool_disclosure.js").as_posix()
        pop_mod = (UI_DIR / "primitives" / "popover.js").as_posix()
        script = f"""
class FakeNode {{
  constructor(tag, text = null) {{
    this.localName = tag ? tag.toLowerCase() : null;
    this.tagName = tag;
    this.text = text;
    this.attrs = {{}};
    this.children = [];
    this.className = "";
    this.hidden = false;
    this.isConnected = true;
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  focus() {{}}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof FakeNode && c.contains(t)); }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof FakeNode) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(new FakeNode("#text", String(item)));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  collectLinks(out = []) {{
    if (this.localName === "a") out.push({{ href: this.attrs.href, rel: this.attrs.rel, target: this.attrs.target }});
    for (const c of this.children) if (c instanceof FakeNode) c.collectLinks(out);
    return out;
  }}
  textDump() {{
    const parts = [];
    if (this.text) parts.push(this.text);
    for (const c of this.children) parts.push(c instanceof FakeNode ? c.textDump() : String(c));
    return parts.join(" ");
  }}
}}

let docListeners = 0;
let winListeners = 0;
globalThis.Node = FakeNode;
globalThis.document = {{
  createElement: (t) => new FakeNode(t),
  createElementNS: (_ns, t) => new FakeNode(t),
  createTextNode: (s) => new FakeNode("#text", String(s)),
  addEventListener: () => {{ docListeners++; }},
  removeEventListener: () => {{ docListeners--; }},
}};
globalThis.window = {{
  addEventListener: () => {{ winListeners++; }},
  removeEventListener: () => {{ winListeners--; }},
}};

import {{ ToolDisclosure }} from "{td_mod}";
import {{ createPopover }} from "{pop_mod}";

const searchChip = ToolDisclosure({{
  name: "web_search",
  argumentsText: '{{"query":"apple silicon"}}',
  status: "done",
  ok: true,
  content: JSON.stringify([
    {{ title: "Safe Doc", url: "https://example.com/guide", description: "Good result" }},
    {{ title: "Evil XSS", url: "javascript:alert(1)", description: "Blocked scheme" }},
  ]),
  details: {{ query: "apple silicon", result_count: 2 }},
}});
const searchLinks = searchChip.collectLinks();
const searchText = searchChip.textDump();

const fetchChip = ToolDisclosure({{
  name: "web_fetch",
  argumentsText: '{{"url":"https://docs.example.com/page"}}',
  status: "done",
  ok: true,
  content: "Clean article text",
  details: {{ url: "https://docs.example.com/page", output_bytes: 18 }},
}});
const fetchLinks = fetchChip.collectLinks();
const fetchText = fetchChip.textDump();

const truncSearchChip = ToolDisclosure({{
  name: "web_search",
  argumentsText: '{{"query":"big query"}}',
  status: "done",
  ok: true,
  content: JSON.stringify([{{ title: "First Hit", url: "https://example.com/1", description: "Compact" }}]) + "\\n\\n[Output truncated: showing 1 of 20 results (50.0KB limit)]",
  details: {{ query: "big query", result_count: 1, truncated: true }},
}});
const truncSearchLinks = truncSearchChip.collectLinks();
const truncSearchText = truncSearchChip.textDump();

const failedFetchChip = ToolDisclosure({{
  name: "web_fetch",
  argumentsText: '{{"url":"http://169.254.169.254/latest/meta-data/"}}',
  status: "done",
  ok: false,
  content: "web_fetch failed: blocked private IP",
  error: "blocked private IP",
  details: {{ url: "http://169.254.169.254/latest/meta-data/" }},
}});
const failedFetchLinks = failedFetchChip.collectLinks();
const failedFetchText = failedFetchChip.textDump();

const trigger = new FakeNode("button");
const pop = createPopover({{ id: "p1", triggerEl: trigger }});
pop.open();
const duringOpen = {{ doc: docListeners, win: winListeners, expanded: trigger.attrs["aria-expanded"] }};
pop.close();
const afterClose = {{ doc: docListeners, win: winListeners, expanded: trigger.attrs["aria-expanded"] }};

print(JSON.stringify({{
  searchLinks,
  searchText,
  fetchLinks,
  fetchText,
  truncSearchLinks,
  truncSearchText,
  failedFetchLinks,
  failedFetchText,
  duringOpen,
  afterClose,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(
            res["searchLinks"],
            [{"href": "https://example.com/guide", "rel": "noopener noreferrer", "target": "_blank"}],
        )
        self.assertIn('Searched "apple silicon"', res["searchText"])
        self.assertIn("2 results", res["searchText"])
        self.assertIn("Evil XSS", res["searchText"])
        self.assertNotIn('{"title":', res["searchText"])
        self.assertEqual(
            res["fetchLinks"],
            [{"href": "https://docs.example.com/page", "rel": "noopener noreferrer", "target": "_blank"}],
        )
        self.assertIn("Fetched docs.example.com", res["fetchText"])
        self.assertEqual(
            res["truncSearchLinks"],
            [{"href": "https://example.com/1", "rel": "noopener noreferrer", "target": "_blank"}],
        )
        self.assertIn("First Hit", res["truncSearchText"])
        self.assertIn("Truncated", res["truncSearchText"])
        self.assertNotIn('{"title":', res["truncSearchText"])
        self.assertEqual(res["failedFetchLinks"], [])
        self.assertIn("blocked private IP", res["failedFetchText"])
        self.assertEqual(res["duringOpen"], {"doc": 1, "win": 1, "expanded": "true"})
        self.assertEqual(res["afterClose"], {"doc": 0, "win": 0, "expanded": "false"})

    def test_meter_and_markdown_primitives_with_dom_stub(self):
        meter_mod = (UI_DIR / "primitives" / "meter.js").as_posix()
        md_mod = (UI_DIR / "lib" / "markdown.js").as_posix()
        script = f"""
class FakeNode {{
  constructor(tag, text = null) {{
    this.localName = tag ? tag.toLowerCase() : null;
    this.tagName = tag;
    this.text = text;
    this.attrs = {{}};
    this.children = [];
    this.classList = {{ add: (c) => {{ this.className = (this.className ? this.className + " " : "") + c; }} }};
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof FakeNode) {{
        if (item.localName === "#fragment") this.children.push(...item.children);
        else this.children.push(item);
      }} else {{
        this.children.push(new FakeNode("#text", String(item)));
      }}
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
}}

globalThis.Node = FakeNode;
globalThis.document = {{
  createElement: (tag) => new FakeNode(tag),
  createElementNS: (_ns, tag) => new FakeNode(tag),
  createTextNode: (t) => new FakeNode("#text", String(t)),
  createDocumentFragment: () => new FakeNode("#fragment"),
  getElementById: () => null,
}};

import {{ MeterBar }} from "{meter_mod}";
import {{ renderReply }} from "{md_mod}";

const bar = MeterBar({{
  label: "RAM",
  valueText: "18 / 24 GB",
  max: 24,
  showLegend: true,
  segments: [
    {{ value: 12, tone: "app", label: "App", text: "12 GB" }},
    {{ value: 4, tone: "wired", label: "Wired", text: "4 GB" }},
    {{ value: 2, tone: "compressed", label: "Compressed", text: "2 GB" }},
  ],
}});
const svg = bar.children.find((c) => c.localName === "svg");
const widths = svg.children.map((r) => Number(r.attrs.width));

const body = new FakeNode("div");
renderReply(body, "# Safe <img src=x onerror=alert(1)>\\n\\nHello **world** and `code`.\\n```py\\nprint(1)\\n```");
const tags = body.children.map((c) => c.localName);
const headingText = body.children[0].children.map((c) => c.text).join("");

print(JSON.stringify({{
  valuenow: svg.attrs["aria-valuenow"],
  rectCount: svg.children.length,
  widths,
  tags,
  xssEscapedAsText: headingText.includes("<img src=x onerror=alert(1)>"),
  hasInlineStyle: JSON.stringify(bar).includes('"style"'),
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["valuenow"], "75")
        self.assertEqual(res["rectCount"], 4)
        self.assertEqual(res["widths"][0], 100)
        self.assertAlmostEqual(res["widths"][1], 50.0)
        self.assertEqual(res["tags"], ["h2", "p", "figure"])
        self.assertTrue(res["xssEscapedAsText"])
        self.assertFalse(res["hasInlineStyle"])

    def test_app_bootstrap_topbar_composer_chats_and_adaptive_polling(self):
        app_mod = (UI_DIR / "app.js").as_posix()
        script = f"""
class StubEl {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.validity = {{ valid: true }};
    this.valueAsNumber = NaN;
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 400;
    this.classList = {{ add: () => {{}}, toggle: () => {{}} }};
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  get childElementCount() {{ return this.children.length; }}
  get isConnected() {{ return true; }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
    if (k === "class") this.className = String(v);
    if (k === "id") {{
      this.id = String(v);
      byId.set(this.id, this);
    }}
  }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  remove() {{
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode = null;
    this.removed = true;
  }}
  insertBefore(node, ref) {{
    if (node instanceof StubEl) {{
      if (node.parentNode) node.remove();
      node.parentNode = this;
    }}
    const idx = this.children.indexOf(ref);
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
  }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  close() {{ this.open = false; }}
  showModal() {{ this.open = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof StubEl && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#")) return byId.get(sel.slice(1)) || null;
    for (const c of this.children) {{
      if (c instanceof StubEl) {{
        if (sel.startsWith(".") && c.className.split(" ").includes(sel.slice(1))) return c;
        const nested = c.querySelector(sel);
        if (nested) return nested;
      }}
    }}
    return null;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof StubEl) {{
        if (item.parentNode) item.remove();
        item.parentNode = this;
        this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{
    for (const c of this.children) if (c instanceof StubEl) c.parentNode = null;
    this.children = [];
    this.append(...items);
  }}
  textDump() {{
    const parts = [];
    if (this.textContent) parts.push(this.textContent);
    for (const c of this.children) parts.push(c instanceof StubEl ? c.textDump() : String(c));
    return parts.join(" ");
  }}
}}

const byId = new Map();
for (const id of ["app", "topbar-root", "gate-root", "log", "composer-root", "overlays-root", "toast-root", "announcer"]) {{
  byId.set(id, new StubEl("div", id));
}}

const docListeners = {{}};
const scheduledDelays = [];
globalThis.Node = StubEl;
globalThis.HTMLElement = StubEl;
globalThis.window = {{
  location: {{ protocol: "https:", hostname: "mac-mini.tailnet.ts.net", href: "https://mac-mini.tailnet.ts.net/", search: "" }},
  history: {{ replaceState: () => {{}} }},
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
globalThis.document = {{
  documentElement: new StubEl("html"),
  hidden: false,
  activeElement: null,
  getElementById: (id) => byId.get(id) || null,
  createElement: (tag) => new StubEl(tag),
  createElementNS: (_ns, tag) => new StubEl(tag),
  createTextNode: (t) => String(t),
  createDocumentFragment: () => new StubEl("#fragment"),
  addEventListener: (t, fn) => {{ (docListeners[t] ||= []).push(fn); }},
  removeEventListener: () => {{}},
}};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};
globalThis.sessionStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.localStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.setTimeout = (_fn, ms) => {{ scheduledDelays.push(ms); return scheduledDelays.length; }};
globalThis.clearTimeout = () => {{}};
globalThis.queueMicrotask = (fn) => fn();

const GiB = 1024 ** 3;
globalThis.fetch = async (path) => {{
  const sysMem = {{
    total_bytes: 24 * GiB,
    used_bytes: Math.round(18.2 * GiB),
    app_bytes: 14 * GiB,
    wired_bytes: 3 * GiB,
    compressed_bytes: Math.round(1.2 * GiB),
    cached_files_bytes: 2 * GiB,
    free_bytes: Math.round(3.8 * GiB),
    available_bytes: Math.round(5.8 * GiB),
    swap_used_bytes: Math.round(0.3 * GiB),
    swap_total_bytes: 2 * GiB,
    swap_free_bytes: Math.round(1.7 * GiB),
    pressure: "normal",
    free_percent: 62,
  }};
  let payload;
  if (path === "/v1/status") {{
    payload = {{
      status: "ready",
      phase: "ready",
      model: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
      model_id: "Qwen4-14.0GB",
      management_enabled: true,
      reasoning_effort: "high",
      available_reasoning_efforts: ["off", "low", "high", "xhigh"],
      capacity: 100,
      last_generation_tps: 41.2,
      memory: {{ active_bytes: 14 * GiB, peak_bytes: 14 * GiB, cache_bytes: 0, system_total_bytes: 24 * GiB, recommended_working_set_bytes: 18 * GiB }},
      system_memory: sysMem,
      prompt_cache: {{ enabled: true, budget_gb: 20, used_bytes: 512 * 1024 ** 2, snapshot_count: 2, memory_entries: 1 }},
      download: {{ active: false, completed_bytes: 0, total_bytes: 0, current_file: null }},
    }};
  }} else if (path === "/v1/tools") {{
    payload = {{
      object: "list",
      web_search_ready: true,
      tools: [
        {{ name: "web_search", available: true, backend: "brave_api", reason: null, schema: {{ type: "function", function: {{ name: "web_search" }} }} }},
        {{ name: "web_fetch", available: true, backend: "http", reason: null, schema: {{ type: "function", function: {{ name: "web_fetch" }} }} }},
      ],
      openai_tools: [
        {{ type: "function", function: {{ name: "web_search" }} }},
        {{ type: "function", function: {{ name: "web_fetch" }} }},
      ],
    }};
  }} else if (path.startsWith("/v1/conversations")) {{
    payload = {{
      object: "list",
      data: [
        {{ id: "c_1", title: "Apple Silicon MLX notes", model_id: "Qwen4-14.0GB", updated_at: 1750000000, message_count: 2, preview: "MLX", has_active_run: true, active_run_id: "run_1" }},
      ],
      total: 1,
      limit: 50,
      offset: 0,
    }};
  }} else if (path === "/v1/catalog") {{
    payload = {{
      hardware: {{ chip: "Apple M4", total_ram_bytes: 24 * GiB, total_ram_gb: 24.0 }},
      system_memory: sysMem,
      mlx_active_bytes: 14 * GiB,
      mlx_cache_bytes: 0,
      switch_available_bytes: Math.round(19.8 * GiB),
      active_model_id: "Qwen4-14.0GB",
      phase: "ready",
      models: [
        {{
          id: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
          load_ref: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
          family: "qwen4",
          source: "catalog",
          short_name: "14.0 GB",
          display_name: "Qwen4-35B-A3B (14.0 GB Edition)",
          downloaded: true,
          disk_bytes: Math.round(21.9 * GiB),
          estimated_disk_gb: 21.94,
          estimated_ram_gb: 14.02,
          supports_swift: true,
          swift_ram_gb: 15.5,
          swift_overlay_ready: false,
          available_presets: [],
          preset_memory_gb: {{}},
          hardware_fit: "ideal",
          recommended: true,
          active: true,
        }},
      ],
    }};
  }} else if (path === "/v1/settings") {{
    payload = {{
      management_enabled: true,
      capacity: 80,
      reasoning_effort: "medium",
      available_reasoning_efforts: ["off", "low", "high", "xhigh"],
      repeat_guard: true,
      sampling: {{
        effective: {{ temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 }},
        overrides: {{ temp: null, top_p: null, top_k: null, min_p: null }},
        model_defaults: {{ temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 }},
      }},
      model_defaults: {{ family: "qwen4", default_context: 262144 }},
      prompt_cache: {{ enabled: true, budget_gb: 20, used_bytes: 512 * 1024 ** 2, snapshot_count: 2, memory_entries: 1 }},
    }};
  }} else {{
    payload = {{ data: [{{ id: "Qwen4-14.0GB", context_length: 262144 }}] }};
  }}
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => payload,
  }};
}};

await import("{app_mod}");
for (let i = 0; i < 12; i++) await Promise.resolve();

const idlePollDelay = scheduledDelays[scheduledDelays.length - 1];

const click = (el) => {{ for (const fn of (el?.listeners?.click || [])) fn({{ target: el, preventDefault() {{}}, stopPropagation() {{}} }}); }};

// Opening Memory drawer switches poll interval to 3500ms.
click(byId.get("memoryPill"));
for (let i = 0; i < 6; i++) await Promise.resolve();
const memPollDelay = scheduledDelays[scheduledDelays.length - 1];
const memDrawerText = byId.get("memory-drawer")?.textDump() || "";

// Clicking interactive Model selector inside composer opens Models drawer.
click(byId.get("composerModel"));
for (let i = 0; i < 8; i++) await Promise.resolve();
const modelsDrawerOpen = !byId.get("models-drawer")?.hidden;
const modelsDrawerText = byId.get("models-drawer")?.textDump() || "";

// Opening Chats drawer lists server conversations.
click(byId.get("openChats"));
for (let i = 0; i < 8; i++) await Promise.resolve();
const chatsDrawerText = byId.get("chats-drawer")?.textDump() || "";

// Opening Settings drawer loads settings.
click(byId.get("openSettings"));
for (let i = 0; i < 8; i++) await Promise.resolve();
const settingsDrawerText = byId.get("settings-drawer")?.textDump() || "";
const serverEffortValue = byId.get("serverEffort")?.value;

// Hiding document stops scheduling any new polls.
const countBeforeHide = scheduledDelays.length;
document.hidden = true;
for (const fn of (docListeners.visibilitychange || [])) fn();
const countAfterHide = scheduledDelays.length;

// Verify synchronous #send enable/disable on draft input.
const inputEl = byId.get("input");
const sendEl = byId.get("send");
const disabledBefore = sendEl.disabled;
inputEl.value = "hello";
for (const fn of (inputEl.listeners.input || [])) fn({{ target: inputEl }});
const disabledAfterType = sendEl.disabled;
inputEl.value = "   ";
for (const fn of (inputEl.listeners.input || [])) fn({{ target: inputEl }});
const disabledAfterClear = sendEl.disabled;

print(JSON.stringify({{
  hasTopbarModelPill: byId.has("modelPill"),
  hasTopbarOpenModels: byId.has("openModels"),
  hasTopbarChats: byId.has("openChats"),
  chatsBtnHidden: byId.get("openChats")?.hidden,
  memHidden: byId.get("memoryPill")?.hidden,
  memText: byId.get("memoryPill")?.textDump(),
  composerModelText: byId.get("composerModel")?.textDump(),
  composerModelTitle: byId.get("composerModel")?.title || byId.get("composerModel")?.attrs?.title,
  emptyText: byId.get("empty")?.textDump().trim(),
  emptyHasBrand: Boolean(byId.get("empty")?.querySelector(".empty-brand")),
  brandViewBox: byId.get("empty")?.querySelector(".empty-brand")?.attrs?.viewBox,
  hasDrawerBackdrop: Boolean(byId.get("chats-drawer")?.querySelector(".drawer-backdrop")),
  composerEffortText: byId.get("composerEffort")?.textDump(),
  webToggleHidden: byId.get("composerWebToggle")?.hidden,
  webTogglePressed: byId.get("composerWebToggle")?.attrs?.["aria-pressed"],
  readReplyHidden: byId.get("readReply")?.hidden,
  idlePollDelay,
  memPollDelay,
  pollsScheduledOnHide: countAfterHide - countBeforeHide,
  memDrawerText,
  modelsDrawerOpen,
  modelsDrawerText,
  chatsDrawerText,
  settingsDrawerText,
  serverEffortValue,
  disabledBefore,
  disabledAfterType,
  disabledAfterClear,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertFalse(res["hasTopbarModelPill"])
        self.assertFalse(res["hasTopbarOpenModels"])
        self.assertTrue(res["hasTopbarChats"])
        self.assertFalse(res["chatsBtnHidden"])
        self.assertFalse(res["memHidden"])
        self.assertIn("18.2/24G", res["memText"])
        self.assertIn("Qwen4-14.0GB", res["composerModelText"])
        self.assertEqual(res["composerModelTitle"], "Qwen4-14.0GB")
        self.assertEqual(res["emptyText"], "")
        self.assertTrue(res["emptyHasBrand"])
        self.assertEqual(res["brandViewBox"], "0 0 112 108")
        self.assertTrue(res["hasDrawerBackdrop"])
        self.assertIn("High", res["composerEffortText"])
        self.assertFalse(res["webToggleHidden"])
        self.assertEqual(res["webTogglePressed"], "true")
        self.assertTrue(res["readReplyHidden"])
        self.assertEqual(res["idlePollDelay"], 10000)
        self.assertEqual(res["memPollDelay"], 3500)
        self.assertEqual(res["pollsScheduledOnHide"], 0)
        self.assertIn("Memory", res["memDrawerText"])
        self.assertIn("Swap", res["memDrawerText"])
        self.assertTrue(res["modelsDrawerOpen"])
        self.assertIn("Qwen4-35B-A3B (14.0 GB Edition)", res["modelsDrawerText"])
        self.assertIn("Apple Silicon MLX notes", res["chatsDrawerText"])
        self.assertIn("Qwen4 defaults", res["settingsDrawerText"])
        self.assertIn("Prompt cache", res["settingsDrawerText"])
        self.assertEqual(res["serverEffortValue"], "high")
        self.assertTrue(res["disabledBefore"])
        self.assertFalse(res["disabledAfterType"])
        self.assertTrue(res["disabledAfterClear"])

    def test_toast_cap_dedup_and_effort_normalization(self):
        toast_mod = (UI_DIR / "primitives" / "toast.js").as_posix()
        settings_mod = (UI_DIR / "views" / "settings_drawer.js").as_posix()
        script = f"""
class El {{
  constructor(tag) {{ this.tag = tag; this.children = []; }}
  setAttribute() {{}}
  addEventListener() {{}}
  append(...items) {{ for (const i of items) {{ this.children.push(i); if (i && typeof i === "object") i.parent = this; }} }}
  remove() {{
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
  }}
}}
globalThis.Node = El;
globalThis.document = {{
  createElement: (t) => new El(t),
  createTextNode: (s) => String(s),
  getElementById: () => null,
}};
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {{}};

import {{ createToastHost }} from "{toast_mod}";
import {{ normalizeServerEffort }} from "{settings_mod}";

const root = new El("div");
const toasts = createToastHost(root);
toasts.show("First");
toasts.show("Second");
toasts.show("Third");
const afterThree = root.children.map((c) => c.children.join(""));
toasts.show("Third");
const afterDup = root.children.map((c) => c.children.join(""));

print(JSON.stringify({{
  afterThree,
  afterDup,
  q4Medium: normalizeServerEffort("medium", ["off", "low", "high", "xhigh"]),
  m5Medium: normalizeServerEffort("medium", ["low", "high", "max"]),
  m5Xhigh: normalizeServerEffort("xhigh", ["low", "high", "max"]),
  q4Max: normalizeServerEffort("max", ["off", "low", "high", "xhigh"]),
  unknownFallback: normalizeServerEffort("bogus", ["low", "high"]),
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["afterThree"], ["Second", "Third"])
        self.assertEqual(res["afterDup"], ["Second", "Third"])
        self.assertEqual(res["q4Medium"], "high")
        self.assertEqual(res["m5Medium"], "high")
        self.assertEqual(res["m5Xhigh"], "max")
        self.assertEqual(res["q4Max"], "xhigh")
        self.assertEqual(res["unknownFallback"], "low")

    def test_chat_controller_streaming_tool_loop_and_mid_tool_abort(self):
        ctrl_mod = (UI_DIR / "lib" / "chat_session.js").as_posix()
        script = f"""
class El {{
  constructor(tag) {{
    this.localName = tag;
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 200;
    this.classList = {{ add() {{}}, toggle() {{}} }};
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  remove() {{}}
  focus() {{}}
  append(...items) {{ this.children.push(...items); }}
  replaceChildren(...items) {{ this.children = [...items]; }}
}}
globalThis.Node = El;
globalThis.document = {{
  activeElement: null,
  getElementById: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
}};
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.sessionStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};

import {{ createChatController }} from "{ctrl_mod}";

function makeSseResponse(lines) {{
  let idx = 0;
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "text/event-stream" }},
    body: {{
      getReader: () => ({{
        read: async () => (idx < lines.length ? {{ value: lines[idx++], done: false }} : {{ value: undefined, done: true }}),
        cancel: async () => {{}},
      }}),
    }},
  }};
}}

let chatCalls = [];
let toolCalls = [];
let settledCount = 0;
let holdResolve = null;
let holdMode = false;
let abortedSignalSeen = false;

const api = {{
  async streamChat(req) {{
    chatCalls.push(req);
    const last = req.messages[req.messages.length - 1];
    if (last.role === "tool") {{
      return makeSseResponse([
        'data: {{"choices":[{{"delta":{{"content":"Final grounded answer."}}}}]}}\\n\\n',
        'data: {{"choices":[{{"finish_reason":"stop"}}],"usage":{{"prompt_tokens":40,"completion_tokens":5}}}}\\n\\ndata: [DONE]\\n\\n',
      ]);
    }}
    return makeSseResponse([
      'data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"tc1","type":"function","function":{{"name":"web_search","arguments":"{{\\\\\\"query\\\\\\":\\\\\\"mlx\\\\\\"}}"}}}}]}}}}]}}\\n\\n',
      'data: {{"choices":[{{"finish_reason":"tool_calls"}}]}}\\n\\ndata: [DONE]\\n\\n',
    ]);
  }},
  async executeTool(payload, {{ signal }}) {{
    toolCalls.push(payload);
    if (holdMode) {{
      await new Promise((resolve) => {{ holdResolve = resolve; }});
      abortedSignalSeen = Boolean(signal?.aborted);
      throw Object.assign(new Error("aborted"), {{ name: "AbortError" }});
    }}
    return {{
      call_id: payload.call_id,
      name: payload.name,
      ok: true,
      content: '[{{"title":"MLX","url":"https://example.com/mlx","description":"Docs"}}]',
      error: null,
      details: {{ query: "mlx", result_count: 1 }},
    }};
  }},
}};

const logEl = new El("main");
const msgsEl = new El("div");
const chatView = {{
  logEl,
  msgsEl,
  updateScroll: (fn) => fn(),
  appendTurn: () => ({{ prompt: new El("article"), reply: new El("article") }}),
  paintProgress: () => {{}},
  paintSettled: () => {{}},
  renderAll: () => {{}},
  clearLatestReply: () => {{}},
}};
let draftVal = "";
const composer = {{
  input: new El("textarea"),
  sendBtn: new El("button"),
  stopBtn: new El("button"),
  getValue: () => draftVal,
  setValue: (v) => {{ draftVal = v || ""; }},
  focus: () => {{}},
  renderIssue: () => {{}},
}};

const ctrl = createChatController({{
  api,
  chatView,
  composer,
  authGate: {{ getKeyValue: () => "", keyInput: new El("input"), reconnectBtn: new El("button") }},
  settingsDrawer: {{ validateBudget: () => true, getChatOptions: () => ({{ maxTokens: null, systemPrompt: "" }}) }},
  canSendKey: true,
  getConnection: () => "ready",
  getGateMessage: () => "",
  isAuthSaved: () => true,
  isConversationsAvailable: () => true,
  getActiveEffort: () => "high",
  getActiveTools: () => [{{ type: "function", function: {{ name: "web_search" }} }}],
  onSync: () => {{}},
  onRequireKey: () => {{}},
  onConnectionChange: () => {{}},
  onTurnStart: () => {{}},
  onTurnProgress: () => {{}},
  onTurnSettled: () => {{ settledCount++; }},
  onConversationCleared: () => {{}},
  onOpenBudget: () => {{}},
}});

ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "");
draftVal = "check mlx";
ctrl.submit();
for (let i = 0; i < 20; i++) await Promise.resolve();

const firstTurn = ctrl.getTurns()[0];
const storedMsgs = ctrl.getStoredMessages();

// Test Stop button aborting mid-tool execution cleanly.
holdMode = true;
draftVal = "abort mid tool";
ctrl.submit();
for (let i = 0; i < 10; i++) await Promise.resolve();
const streamingBeforeStop = ctrl.isStreaming();
ctrl.stop();
if (holdResolve) holdResolve();
for (let i = 0; i < 10; i++) await Promise.resolve();

print(JSON.stringify({{
  chatCallCount: chatCalls.length,
  toolCallCount: toolCalls.length,
  firstToolName: toolCalls[0]?.name,
  secondReqHasToolMsg: chatCalls[1]?.messages?.some((m) => m.role === "tool" && m.tool_call_id === "tc1"),
  firstAnswer: firstTurn?.answer,
  firstState: firstTurn?.state,
  storedRoles: storedMsgs.map((m) => m.role),
  streamingBeforeStop,
  streamingAfterStop: ctrl.isStreaming(),
  secondTurnState: ctrl.getTurns()[1]?.state,
  abortedSignalSeen,
  settledCount,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["chatCallCount"], 3)
        self.assertEqual(res["toolCallCount"], 2)
        self.assertEqual(res["firstToolName"], "web_search")
        self.assertTrue(res["secondReqHasToolMsg"])
        self.assertEqual(res["firstAnswer"], "Final grounded answer.")
        self.assertEqual(res["firstState"], "complete")
        self.assertEqual(res["storedRoles"], ["user", "assistant", "tool", "assistant"])
        self.assertTrue(res["streamingBeforeStop"])
        self.assertFalse(res["streamingAfterStop"])
        self.assertEqual(res["secondTurnState"], "stopped")
        self.assertTrue(res["abortedSignalSeen"])
        self.assertEqual(res["settledCount"], 2)

    def test_chat_controller_resumable_runs_reconnect_and_cancel(self):
        ctrl_mod = (UI_DIR / "lib" / "chat_session.js").as_posix()
        script = f"""
class El {{
  constructor(tag) {{
    this.localName = tag;
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 200;
    this.classList = {{ add() {{}}, toggle() {{}} }};
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  remove() {{}}
  focus() {{}}
  append(...items) {{ this.children.push(...items); }}
  replaceChildren(...items) {{ this.children = [...items]; }}
}}
globalThis.Node = El;
globalThis.document = {{
  hidden: false,
  activeElement: null,
  getElementById: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
}};
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.sessionStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
const timers = [];
globalThis.setTimeout = (fn) => {{ timers.push(fn); return timers.length; }};
globalThis.clearTimeout = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};

import {{ createChatController }} from "{ctrl_mod}";

function makeStream(chunks) {{
  let idx = 0;
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "text/event-stream" }},
    body: {{
      getReader: () => ({{
        read: async () => (idx < chunks.length ? {{ value: chunks[idx++], done: false }} : {{ value: undefined, done: true }}),
        cancel: async () => {{}},
      }}),
    }},
  }};
}}

const streamAfters = [];
const cancelledRuns = [];
const runStateEvents = [];
let streamCallNum = 0;

const api = {{
  async startRun(convId, payload) {{
    return {{
      run_id: "run_100",
      conversation_id: convId,
      model_id: payload.model,
      status: "running",
      seq: 1,
      round: 0,
      prompt: payload.prompt,
      reasoning: "",
      final_reasoning: "",
      answer: "",
      steps: [],
      usage: null,
    }};
  }},
  async streamRunEvents(runId, {{ after }}) {{
    streamAfters.push({{ runId, after }});
    streamCallNum++;
    if (streamCallNum === 1) {{
      // Simulates iPhone locking mid-stream (EOF before terminal event).
      return makeStream([
        'id: 2\\nevent: delta\\ndata: {{"round":0,"channel":"reasoning","text":"Check."}}\\n\\n',
      ]);
    }}
    if (streamCallNum === 2) {{
      return makeStream([
        'id: 2\\nevent: delta\\ndata: {{"round":0,"channel":"reasoning","text":"Check."}}\\n\\n',
        'id: 3\\nevent: tool_start\\ndata: {{"step_index":0,"call_id":"w","name":"web_search","arguments":{{"query":"test"}}}}\\n\\n',
        'id: 4\\nevent: tool_result\\ndata: {{"step_index":0,"call_id":"w","ok":true,"content":"Found."}}\\n\\n',
        'id: 5\\nevent: delta\\ndata: {{"round":1,"channel":"content","text":"Part 1 "}}\\n\\n',
        'id: 6\\nevent: delta\\ndata: {{"round":1,"channel":"content","text":"Part 2."}}\\n\\n',
        'id: 7\\nevent: done\\ndata: {{"run_id":"run_100","status":"completed","finish_reason":"stop","usage":{{"prompt_tokens":10,"completion_tokens":4,"tps":40.0}}}}\\n\\n',
      ]);
    }}
    // Third stream (attached active run) stays open until explicit stop/cancel.
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "text/event-stream" }},
      body: {{
        getReader: () => ({{
          read: () => new Promise(() => {{}}),
          cancel: async () => {{}},
        }}),
      }},
    }};
  }},
  async cancelRun(runId) {{
    cancelledRuns.push(runId);
    return {{ run_id: runId, status: "cancelled", cancelled: true }};
  }},
}};

const logEl = new El("main");
const msgsEl = new El("div");
const chatView = {{
  logEl,
  msgsEl,
  updateScroll: (fn) => fn(),
  appendTurn: () => ({{ prompt: new El("article"), reply: new El("article") }}),
  paintProgress: () => {{}},
  paintSettled: () => {{}},
  renderAll: () => ({{ prompt: new El("article"), reply: new El("article") }}),
  scrollToBottom: () => {{}},
  clearLatestReply: () => {{}},
}};
let draftVal = "";
const composer = {{
  input: new El("textarea"),
  sendBtn: new El("button"),
  stopBtn: new El("button"),
  getValue: () => draftVal,
  setValue: (v) => {{ draftVal = v || ""; }},
  focus: () => {{}},
  renderIssue: () => {{}},
}};

const ctrl = createChatController({{
  api,
  chatView,
  composer,
  authGate: {{ getKeyValue: () => "", keyInput: new El("input"), reconnectBtn: new El("button") }},
  settingsDrawer: {{ validateBudget: () => true, getChatOptions: () => ({{ maxTokens: null, systemPrompt: "" }}) }},
  canSendKey: true,
  getConnection: () => "ready",
  getGateMessage: () => "",
  isAuthSaved: () => true,
  isConversationsAvailable: () => true,
  isRunsAvailable: () => true,
  ensureConversation: async () => "conv_42",
  onRunStateChange: (e) => runStateEvents.push(e),
  getActiveEffort: () => "high",
  getActiveTools: () => [],
  getToolsEnabled: () => false,
  onSync: () => {{}},
  onRequireKey: () => {{}},
  onConnectionChange: () => {{}},
  onTurnStart: () => {{}},
  onTurnProgress: () => {{}},
  onTurnSettled: () => {{}},
  onConversationCleared: () => {{}},
  onOpenBudget: () => {{}},
}});

ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "");
draftVal = "resumable question";
ctrl.submit();
for (let i = 0; i < 16; i++) await Promise.resolve();
// Trigger scheduled reconnect timer after EOF.
while (timers.length) timers.shift()();
for (let i = 0; i < 16; i++) await Promise.resolve();

const firstTurn = ctrl.getTurns()[0];
const stored = ctrl.getStoredMessages();

// Cross-device attach -> detachActiveStream must NOT cancel server run.
ctrl.attachActiveRun(
  {{ id: "conv_99", messages: [{{ role: "user", content: "other device" }}, {{ role: "assistant", content: "", state: "waiting" }}] }},
  {{ run_id: "run_99", conversation_id: "conv_99", status: "running", seq: 5, round: 0, prompt: "other device", answer: "Streaming...", reasoning: "", steps: [] }},
);
for (let i = 0; i < 8; i++) await Promise.resolve();
ctrl.detachActiveStream();
const cancelledAfterDetach = cancelledRuns.length;

// Explicit Stop MUST call cancelRun on server.
ctrl.attachActiveRun(
  {{ id: "conv_99", messages: [{{ role: "user", content: "other device" }}, {{ role: "assistant", content: "", state: "waiting" }}] }},
  {{ run_id: "run_99", conversation_id: "conv_99", status: "running", seq: 5, round: 0, prompt: "other device", answer: "Streaming...", reasoning: "", steps: [] }},
);
for (let i = 0; i < 8; i++) await Promise.resolve();
ctrl.stop();
for (let i = 0; i < 8; i++) await Promise.resolve();

print(JSON.stringify({{
  streamAfters,
  stored,
  answer: firstTurn?.answer,
  state: firstTurn?.state,
  usage: firstTurn?.usage,
  cancelledAfterDetach,
  cancelledRuns,
  stoppedState: ctrl.getTurns()[0]?.state,
  runStateEvents,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["streamAfters"][:2], [{"runId": "run_100", "after": 1}, {"runId": "run_100", "after": 2}])
        self.assertEqual(res["answer"], "Part 1 Part 2.")
        stored = res["stored"]
        self.assertEqual([m["role"] for m in stored], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(stored[1]["reasoning"], "Check.")
        self.assertEqual(stored[1]["tool_calls"][0]["id"], "w")
        self.assertEqual(stored[2]["tool_call_id"], "w")
        self.assertEqual(stored[2]["content"], "Found.")
        self.assertNotIn("reasoning", stored[3])
        self.assertEqual(res["state"], "complete")
        self.assertIn("40.0 tok/s", res["usage"])
        self.assertEqual(res["cancelledAfterDetach"], 0)
        self.assertEqual(res["cancelledRuns"], ["run_99"])
        self.assertEqual(res["stoppedState"], "cancelled")

    def test_iteration2_tool_diff_settings_dirty_chats_light_cleanup_and_bfcache(self):
        td_mod = (UI_DIR / "primitives" / "tool_disclosure.js").as_posix()
        settings_mod = (UI_DIR / "views" / "settings_drawer.js").as_posix()
        chats_mod = (UI_DIR / "views" / "chats_drawer.js").as_posix()
        script = f"""
let createdNodes = 0;
let liveAnims = 0;

class FakeNode {{
  constructor(tag, text = null) {{
    createdNodes++;
    this.localName = tag ? tag.toLowerCase() : null;
    this.tagName = tag;
    this.text = text;
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this.validity = {{ valid: true }};
    this.valueAsNumber = NaN;
    this.isConnected = true;
    this.classList = {{
      toggle: (cls, force) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        const has = parts.has(cls);
        const want = force === undefined ? !has : Boolean(force);
        if (want) parts.add(cls); else parts.delete(cls);
        this.className = [...parts].join(" ");
      }},
    }};
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  get childElementCount() {{ return this.children.length; }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
    if (k === "id") this.id = String(v);
    if (k === "class") this.className = String(v);
  }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  remove() {{ this.removed = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof FakeNode && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#") && this.id === sel.slice(1)) return this;
    if (sel.startsWith(".") && this.className.split(" ").includes(sel.slice(1))) return this;
    for (const c of this.children) {{
      if (c instanceof FakeNode) {{
        const found = c.querySelector(sel);
        if (found) return found;
      }}
    }}
    return null;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof FakeNode) {{
        item.parentNode = this;
        this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(new FakeNode("#text", String(item)));
      }}
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  animate() {{
    liveAnims++;
    let cancelled = false;
    return {{
      cancel: () => {{ if (!cancelled) {{ cancelled = true; liveAnims--; }} }},
      finished: Promise.resolve(),
    }};
  }}
  textDump() {{
    const parts = [];
    if (this.text) parts.push(this.text);
    if (this.textContent) parts.push(this.textContent);
    for (const c of this.children) parts.push(c instanceof FakeNode ? c.textDump() : String(c));
    return parts.join(" ");
  }}
}}

globalThis.Node = FakeNode;
globalThis.HTMLElement = FakeNode;
globalThis.document = {{
  activeElement: null,
  getElementById: () => null,
  querySelector: () => null,
  createElement: (t) => new FakeNode(t),
  createElementNS: (_ns, t) => new FakeNode(t),
  createTextNode: (s) => new FakeNode("#text", String(s)),
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
globalThis.window = {{
  matchMedia: () => ({{ matches: false }}),
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
globalThis.queueMicrotask = (fn) => fn();
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {{}};

import {{ ToolDisclosure, updateToolDisclosure }} from "{td_mod}";
import {{ createSettingsDrawer }} from "{settings_mod}";
import {{ createChatsDrawer }} from "{chats_mod}";

// 1. ToolDisclosure diffs inputs before building DOM + detects equal-length changes.
const baseProps = {{
  name: "web_search",
  argumentsText: '{{"query":"mlx"}}',
  status: "done",
  ok: true,
  content: '[{{"title":"Alpha","url":"https://example.com/a","description":"One"}}]',
  details: {{ query: "mlx", result_count: 1 }},
}};
const chip = ToolDisclosure(baseProps);
const createdAfterFirst = createdNodes;
for (let i = 0; i < 20; i++) updateToolDisclosure(chip, {{ ...baseProps }});
const createdDuringNoop = createdNodes - createdAfterFirst;
updateToolDisclosure(chip, {{
  ...baseProps,
  content: '[{{"title":"Bravo","url":"https://example.com/b","description":"Two"}}]',
}});
const updatedToolText = chip.textDump();

// 2. Settings drawer switch role, sampling Reset enable on edit, and preservation across refresh.
const settingsDrawer = createSettingsDrawer({{
  initialPrefs: {{ theme: "system", maxTokens: "", systemPrompt: "" }},
  confirmDialog: {{ confirm: async () => true }},
  onPatchSettings: async () => {{}},
  onClearCache: async () => {{}},
  onPrefsChange: () => {{}},
  onClose: () => {{}},
}});
const baseSettingsState = {{
  connection: "ready",
  identity: {{ model: "Qwen4-14.0GB" }},
  modelContext: 262144,
  managementAvailable: true,
  status: {{ management_enabled: true }},
  settings: {{
    management_enabled: true,
    capacity: 100,
    reasoning_effort: "high",
    available_reasoning_efforts: ["off", "low", "high", "xhigh"],
    repeat_guard: true,
    sampling: {{
      effective: {{ temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 }},
      overrides: {{ temp: null, top_p: null, top_k: null, min_p: null }},
      model_defaults: {{ temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0 }},
    }},
    model_defaults: {{ family: "qwen4" }},
    prompt_cache: {{ enabled: false }},
  }},
}};
settingsDrawer.open({{ immediate: true }});
settingsDrawer.render(baseSettingsState);
const rgEl = settingsDrawer.el.querySelector("#serverRepeatGuard");
const hasSwitchVisual = Boolean(settingsDrawer.el.querySelector(".field__switch"));
const tempInput = settingsDrawer.el.querySelector("#sampTemp");
const findBtn = (root, lbl) => {{
  if (root.localName === "button" && root.textDump().trim() === lbl) return root;
  for (const c of root.children) {{
    if (c instanceof FakeNode) {{
      const hit = findBtn(c, lbl);
      if (hit) return hit;
    }}
  }}
  return null;
}};
const resetBtn = findBtn(settingsDrawer.el, "Reset");
const resetDisabledBefore = resetBtn.disabled;
tempInput.value = "0.7";
for (const fn of (tempInput.listeners.input || [])) fn({{ target: tempInput }});
const resetDisabledAfterInput = resetBtn.disabled;
// Unrelated telemetry refresh (while tempInput NOT focused) must keep unsaved "0.7".
settingsDrawer.render({{ ...baseSettingsState, status: {{ management_enabled: true, busy: false }} }});
const tempAfterRefresh = tempInput.value;

// 3. Chats drawer preview cancel & close stop row ActivityLight animations cleanly (0 leaks).
const chatsDrawer = createChatsDrawer({{
  confirmDialog: {{ confirm: async () => true }},
  onSelectChat: () => {{}},
  onNewChat: () => {{}},
  onRenameChat: async () => {{}},
  onDeleteChat: async () => {{}},
  onSearch: () => {{}},
  onLoadMore: () => {{}},
  onClose: () => {{}},
}});
const chatsState = {{
  connection: "ready",
  concealed: false,
  conversations: [
    {{ id: "c1", title: "Running chat", model_id: "Qwen4-14.0GB", updated_at: 1750000000, has_active_run: true }},
  ],
  conversationsTotal: 1,
  conversationsLoading: false,
  activeConversationId: "c1",
}};
chatsDrawer.preview(chatsState);
const animsDuringPreview = liveAnims;
chatsDrawer.cancelPreview();
const animsAfterCancelPreview = liveAnims;
chatsDrawer.open({{ immediate: true }});
chatsDrawer.render(chatsState);
const animsDuringOpen = liveAnims;
chatsDrawer.close({{ silent: true, immediate: true }});
const animsAfterSilentClose = liveAnims;

print(JSON.stringify({{
  createdDuringNoop,
  updatedToolText,
  rgRole: rgEl?.attrs?.role,
  hasSwitchVisual,
  resetDisabledBefore,
  resetDisabledAfterInput,
  tempAfterRefresh,
  animsDuringPreview,
  animsAfterCancelPreview,
  animsDuringOpen,
  animsAfterSilentClose,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["createdDuringNoop"], 0)
        self.assertIn("Bravo", res["updatedToolText"])
        self.assertNotIn("Alpha", res["updatedToolText"])
        self.assertEqual(res["rgRole"], "switch")
        self.assertTrue(res["hasSwitchVisual"])
        self.assertTrue(res["resetDisabledBefore"])
        self.assertFalse(res["resetDisabledAfterInput"])
        self.assertEqual(res["tempAfterRefresh"], "0.7")
        self.assertGreaterEqual(res["animsDuringPreview"], 1)
        self.assertEqual(res["animsAfterCancelPreview"], 0)
        self.assertGreaterEqual(res["animsDuringOpen"], 1)
        self.assertEqual(res["animsAfterSilentClose"], 0)

    def test_bfcache_persisted_pagehide_pageshow_reattaches_active_run(self):
        app_mod = (UI_DIR / "app.js").as_posix()
        script = f"""
class StubEl {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.validity = {{ valid: true }};
    this.valueAsNumber = NaN;
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 400;
    this.classList = {{ add: () => {{}}, toggle: () => {{}} }};
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  get childElementCount() {{ return this.children.length; }}
  get isConnected() {{ return true; }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
    if (k === "class") this.className = String(v);
    if (k === "id") {{ this.id = String(v); byId.set(this.id, this); }}
  }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  remove() {{
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode = null;
    this.removed = true;
  }}
  insertBefore(node, ref) {{
    if (node instanceof StubEl) {{
      if (node.parentNode) node.remove();
      node.parentNode = this;
    }}
    const idx = this.children.indexOf(ref);
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
  }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  close() {{ this.open = false; }}
  showModal() {{ this.open = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof StubEl && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#")) return byId.get(sel.slice(1)) || null;
    for (const c of this.children) {{
      if (c instanceof StubEl) {{
        if (sel.startsWith(".") && c.className.split(" ").includes(sel.slice(1))) return c;
        const nested = c.querySelector(sel);
        if (nested) return nested;
      }}
    }}
    return null;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof StubEl) {{
        if (item.parentNode) item.remove();
        item.parentNode = this;
        this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{
    for (const c of this.children) if (c instanceof StubEl) c.parentNode = null;
    this.children = [];
    this.append(...items);
  }}
}}

const byId = new Map();
for (const id of ["app", "topbar-root", "gate-root", "log", "composer-root", "overlays-root", "toast-root", "announcer"]) {{
  byId.set(id, new StubEl("div", id));
}}

const winListeners = {{}};
globalThis.Node = StubEl;
globalThis.HTMLElement = StubEl;
globalThis.window = {{
  location: {{ protocol: "https:", hostname: "mac.tailnet.ts.net", href: "https://mac.tailnet.ts.net/?chat=c_live", search: "?chat=c_live" }},
  history: {{ replaceState: () => {{}} }},
  addEventListener: (t, fn) => {{ (winListeners[t] ||= []).push(fn); }},
  removeEventListener: () => {{}},
}};
globalThis.document = {{
  documentElement: new StubEl("html"),
  hidden: false,
  activeElement: null,
  getElementById: (id) => byId.get(id) || null,
  querySelector: () => null,
  createElement: (tag) => new StubEl(tag),
  createElementNS: (_ns, tag) => new StubEl(tag),
  createTextNode: (t) => String(t),
  createDocumentFragment: () => new StubEl("#fragment"),
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};
globalThis.sessionStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.localStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {{}};
globalThis.queueMicrotask = (fn) => fn();
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};

const fetched = [];
let eventAttachCount = 0;
globalThis.fetch = async (path, init = {{}}) => {{
  fetched.push(`${{init.method || "GET"}} ${{path}}`);
  if (path.startsWith("/v1/runs/run_live/events")) {{
    eventAttachCount++;
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "text/event-stream" }},
      body: {{
        getReader: () => ({{
          read: () => new Promise(() => {{}}),
          cancel: async () => {{}},
        }}),
      }},
    }};
  }}
  let payload;
  if (path === "/v1/status") {{
    payload = {{ status: "ready", phase: "ready", model: "Qwen4-14.0GB", model_id: "Qwen4-14.0GB", management_enabled: true }};
  }} else if (path === "/v1/models") {{
    payload = {{ data: [{{ id: "Qwen4-14.0GB", context_length: 262144 }}] }};
  }} else if (path === "/v1/tools") {{
    payload = {{ object: "list", web_search_ready: false, tools: [], openai_tools: [] }};
  }} else if (path === "/v1/settings") {{
    payload = {{ management_enabled: true, capacity: 100, reasoning_effort: "high", available_reasoning_efforts: ["off", "low", "high", "xhigh"] }};
  }} else if (path.startsWith("/v1/conversations?")) {{
    payload = {{
      object: "list",
      data: [{{ id: "c_live", title: "Live run", updated_at: 1750000000, has_active_run: true, active_run_id: "run_live" }}],
      total: 1,
    }};
  }} else if (path === "/v1/conversations/c_live") {{
    payload = {{
      id: "c_live",
      title: "Live run",
      updated_at: 1750000000,
      messages: [{{ role: "user", content: "hi" }}, {{ role: "assistant", content: "", state: "waiting" }}],
      active_run: {{ run_id: "run_live", conversation_id: "c_live", status: "running", seq: 3, round: 0, prompt: "hi", answer: "working", reasoning: "", steps: [] }},
    }};
  }} else {{
    payload = {{}};
  }}
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => payload,
  }};
}};

await import("{app_mod}");
for (let i = 0; i < 20; i++) await Promise.resolve();
const attachBeforeHide = eventAttachCount;

// Safari bfcache persisted pagehide -> persisted pageshow must reattach WITHOUT cancelling.
for (const fn of (winListeners.pagehide || [])) fn({{ persisted: true }});
for (let i = 0; i < 6; i++) await Promise.resolve();
for (const fn of (winListeners.pageshow || [])) fn({{ persisted: true }});
for (let i = 0; i < 20; i++) await Promise.resolve();

print(JSON.stringify({{
  attachBeforeHide,
  attachAfterPageshow: eventAttachCount,
  cancelCalls: fetched.filter((r) => r.includes("/cancel")).length,
  stopHiddenAfterPageshow: byId.get("stop")?.hidden,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["attachBeforeHide"], 1)
        self.assertEqual(res["attachAfterPageshow"], 2)
        self.assertEqual(res["cancelCalls"], 0)
        self.assertFalse(res["stopHiddenAfterPageshow"])

    def test_interrupted_turn_history_parity_and_dangling_tool_filtering(self):
        sse_mod = (UI_DIR / "lib" / "sse.js").as_posix()
        script = f"""
import {{ buildConversationHistory, messagesToTurns, turnsToMessages }} from "{sse_mod}";

const turns = [
  {{
    prompt: "Find Apple Silicon benchmarks",
    answer: "",
    reasoning: "",
    finalReasoning: "",
    state: "interrupted",
    steps: [
      {{
        content: "",
        reasoning: "Need search",
        tool_calls: [
          {{ id: "tc_1", type: "function", function: {{ name: "web_search", arguments: '{{"query":"m4"}}' }} }},
          {{ id: "tc_2", type: "function", function: {{ name: "web_fetch", arguments: '{{"url":"https://example.com"}}' }} }},
        ],
        results: [
          {{ call_id: "tc_1", name: "web_search", status: "done", ok: true, content: "M4 results" }},
          {{ call_id: "tc_2", name: "web_fetch", status: "running", ok: true, content: "" }},
        ],
      }},
      {{
        content: "",
        reasoning: "",
        tool_calls: [
          {{ id: "tc_3", type: "function", function: {{ name: "web_search", arguments: '{{"query":"dangling"}}' }} }},
        ],
        results: [],
      }},
    ],
  }},
  {{ prompt: "Stopped question", answer: "", state: "stopped", steps: [] }},
  {{ prompt: "Cancelled question", answer: "Partial stopped reply", state: "cancelled", steps: [] }},
  {{ prompt: "Error question", answer: "", state: "error", steps: [] }},
  {{ prompt: "Limit empty", answer: "", state: "limit", steps: [] }},
  {{ prompt: "Limit partial", answer: "Halfway done", state: "limit", steps: [] }},
  {{ prompt: "Active live turn", answer: "typing", state: "waiting", steps: [] }},
  {{ prompt: "   ", answer: "broken", state: "complete", steps: [] }},
];

const history = buildConversationHistory(turns, "System.");
const reloadedTurns = messagesToTurns([
  {{ role: "user", content: "Reloaded tool prompt" }},
  {{
    role: "assistant",
    content: null,
    tool_calls: [
      {{ id: "done_1", type: "function", function: {{ name: "web_search", arguments: '{{"query":"ok"}}' }} }},
      {{ id: "miss_2", type: "function", function: {{ name: "web_fetch", arguments: '{{"url":"https://example.com"}}' }} }},
    ],
  }},
  {{ role: "tool", tool_call_id: "done_1", name: "web_search", content: "found", details: {{ ok: true }} }},
  {{ role: "assistant", content: "", state: "waiting" }},
]);
const reloadedHistory = turnsToMessages(reloadedTurns, {{ forStorage: false }});

print(JSON.stringify({{
  history,
  reloadedHistory,
}}));
"""
        res = self._run_jsc_module(script)
        history = res["history"]
        self.assertEqual(history[0], {"role": "system", "content": "System."})
        # Turn 0: interrupted with 1 completed tool call (tc_1), 1 running (tc_2) stripped, 1 unmatched step (tc_3) stripped.
        self.assertEqual(history[1], {"role": "user", "content": "Find Apple Silicon benchmarks"})
        self.assertEqual(history[2]["role"], "assistant")
        self.assertEqual([c["id"] for c in history[2]["tool_calls"]], ["tc_1"])
        self.assertEqual(history[3], {"role": "tool", "tool_call_id": "tc_1", "name": "web_search", "content": "M4 results"})
        self.assertEqual(history[4], {"role": "assistant", "content": "[Response interrupted before completion.]"})
        # Turn 1: stopped empty -> factual placeholder
        self.assertEqual(history[5], {"role": "user", "content": "Stopped question"})
        self.assertEqual(history[6], {"role": "assistant", "content": "[Response stopped by user.]"})
        # Turn 2: cancelled with partial answer -> keeps partial answer
        self.assertEqual(history[7], {"role": "user", "content": "Cancelled question"})
        self.assertEqual(history[8], {"role": "assistant", "content": "Partial stopped reply"})
        # Turn 3: error empty -> factual placeholder
        self.assertEqual(history[9], {"role": "user", "content": "Error question"})
        self.assertEqual(history[10], {"role": "assistant", "content": "[Response ended with an error.]"})
        # Turn 4 & 5: limit empty + limit partial
        self.assertEqual(history[11], {"role": "user", "content": "Limit empty"})
        self.assertEqual(history[12], {"role": "assistant", "content": "[Response reached length limit.]"})
        self.assertEqual(history[13], {"role": "user", "content": "Limit partial"})
        self.assertEqual(history[14], {"role": "assistant", "content": "Halfway done"})
        # Waiting turn and blank-prompt turn are skipped.
        self.assertEqual(len(history), 15)

        # Reloaded turn keeps done_1 tool pair, drops missing miss_2, and emits placeholder.
        rel = res["reloadedHistory"]
        self.assertEqual([m["role"] for m in rel], ["user", "assistant", "tool", "assistant"])
        self.assertEqual([c["id"] for c in rel[1]["tool_calls"]], ["done_1"])
        self.assertEqual(rel[2]["tool_call_id"], "done_1")
        self.assertEqual(rel[3]["content"], "[Response interrupted before completion.]")

    def test_edit_rewind_retry_copy_and_state_guards(self):
        chat_view_mod = (UI_DIR / "views" / "chat_view.js").as_posix()
        composer_mod = (UI_DIR / "views" / "composer.js").as_posix()
        ctrl_mod = (UI_DIR / "lib" / "chat_session.js").as_posix()
        api_mod = (UI_DIR / "lib" / "api.js").as_posix()
        script = f"""
class El {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.readOnly = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 300;
    this.parentNode = null;
    this.isConnected = true;
    this.classList = {{
      add: (...cls) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        for (const c of cls) parts.add(c);
        this.className = [...parts].join(" ");
      }},
      remove: (...cls) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        for (const c of cls) parts.delete(c);
        this.className = [...parts].join(" ");
      }},
      toggle: (cls, force) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        const want = force === undefined ? !parts.has(cls) : Boolean(force);
        if (want) parts.add(cls); else parts.delete(cls);
        this.className = [...parts].join(" ");
      }},
      contains: (cls) => this.className.split(" ").includes(cls),
    }};
  }}
  get firstElementChild() {{ return this.children.find((c) => c instanceof El) || null; }}
  get lastElementChild() {{ return [...this.children].reverse().find((c) => c instanceof El) || null; }}
  get textContent() {{ return this.textDump(); }}
  set textContent(v) {{ this.children = v === "" || v === null || v === undefined ? [] : [String(v)]; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "id") this.id = String(v); if (k === "class") this.className = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener(type, fn) {{
    if (this.listeners[type]) this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
  }}
  focus() {{ document.activeElement = this; }}
  setSelectionRange(a, b) {{ this.selectionStart = a; this.selectionEnd = b; }}
  requestSubmit() {{ for (const fn of (this.listeners.submit || [])) fn({{ preventDefault() {{}} }}); }}
  remove() {{
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode = null;
    this.isConnected = false;
  }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof El && c.contains(t)); }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) {{
        if (item.localName === "#frag") {{
          for (const ch of item.children) {{ ch.parentNode = this; this.children.push(ch); }}
        }} else {{
          item.parentNode = this;
          this.children.push(item);
        }}
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{
    for (const c of this.children) if (c instanceof El) c.parentNode = null;
    this.children = [];
    this.append(...items);
  }}
  querySelectorAll(cls) {{
    const out = [];
    const name = cls.startsWith(".") ? cls.slice(1) : cls;
    const walk = (n) => {{
      for (const c of n.children) {{
        if (c instanceof El) {{
          if (c.className.split(" ").includes(name)) out.push(c);
          walk(c);
        }}
      }}
    }};
    walk(this);
    return out;
  }}
  textDump() {{
    const parts = [];
    for (const c of this.children) parts.push(c instanceof El ? c.textDump() : String(c));
    return parts.filter(Boolean).join(" ");
  }}
}}

const announcer = new El("div", "announcer");
const copiedTexts = [];
const timers = new Map();
let timerSeq = 0;

globalThis.Node = El;
globalThis.HTMLElement = El;
globalThis.navigator = {{
  clipboard: {{
    writeText: async (text) => {{ copiedTexts.push(text); }},
  }},
}};
globalThis.document = {{
  hidden: false,
  activeElement: null,
  body: new El("body"),
  getElementById: (id) => (id === "announcer" ? announcer : null),
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.window = {{
  matchMedia: () => ({{ matches: false }}),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.sessionStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.setTimeout = (fn) => {{ const id = ++timerSeq; timers.set(id, fn); return id; }};
globalThis.clearTimeout = (id) => {{ timers.delete(id); }};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};

import {{ ApiError }} from "{api_mod}";
import {{ createChatView }} from "{chat_view_mod}";
import {{ createComposer }} from "{composer_mod}";
import {{ createChatController }} from "{ctrl_mod}";

function makeRunStream(answerText) {{
  const chunks = [
    `id: 2\\nevent: delta\\ndata: ${{JSON.stringify({{ round: 0, channel: "content", text: answerText }})}}\\n\\n`,
    `id: 3\\nevent: done\\ndata: ${{JSON.stringify({{ run_id: "r_x", status: "completed", finish_reason: "stop", usage: {{ prompt_tokens: 12, completion_tokens: 4, tps: 35.0 }} }})}}\\n\\n`,
  ];
  let idx = 0;
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "text/event-stream" }},
    body: {{
      getReader: () => ({{
        read: async () => (idx < chunks.length ? {{ value: chunks[idx++], done: false }} : {{ value: undefined, done: true }}),
        cancel: async () => {{}},
      }}),
    }},
  }};
}}

function makeLegacyStream(answerText) {{
  const chunks = [
    `data: ${{JSON.stringify({{ choices: [{{ delta: {{ content: answerText }} }}] }})}}\\n\\n`,
    `data: ${{JSON.stringify({{ choices: [{{ finish_reason: "stop" }}], usage: {{ prompt_tokens: 10, completion_tokens: 3 }} }})}}\\n\\ndata: [DONE]\\n\\n`,
  ];
  let idx = 0;
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "text/event-stream" }},
    body: {{
      getReader: () => ({{
        read: async () => (idx < chunks.length ? {{ value: chunks[idx++], done: false }} : {{ value: undefined, done: true }}),
        cancel: async () => {{}},
      }}),
    }},
  }};
}}

const startRunCalls = [];
const legacyChatCalls = [];
let rejectNextRun = false;
let useRuns = true;
let connection = "ready";
let actionInFlight = false;
let latestSync = {{}};

const api = {{
  async startRun(convId, payload) {{
    startRunCalls.push({{ convId, payload }});
    if (rejectNextRun) {{
      rejectNextRun = false;
      throw new ApiError("Server busy", {{ status: 503, type: "server_overloaded", body: {{ error: {{ type: "server_overloaded", message: "Server busy" }} }} }});
    }}
    return {{
      run_id: `run_${{startRunCalls.length}}`,
      conversation_id: convId,
      model_id: payload.model,
      status: "running",
      seq: 1,
      round: 0,
      prompt: payload.prompt,
      reasoning: "",
      final_reasoning: "",
      answer: "",
      steps: [],
      usage: null,
    }};
  }},
  async streamRunEvents() {{
    return makeRunStream(`Fresh answer #${{startRunCalls.length}}`);
  }},
  async cancelRun() {{ return {{ cancelled: true }}; }},
  async streamChat(req) {{
    legacyChatCalls.push(req);
    return makeLegacyStream(`Legacy answer #${{legacyChatCalls.length}}`);
  }},
}};

const logEl = new El("main", "log");
const composerRoot = new El("div", "composer-root");
let ctrl;

const chatView = createChatView(logEl, {{
  onStartFreshWithDraft: () => {{}},
  onOpenBudget: () => {{}},
  onEditTurn: (idx) => ctrl.beginEditTurn(idx),
  onRetryTurn: (idx) => ctrl.retryTurn(idx),
}});

const composer = createComposer(composerRoot, {{
  onSubmit: () => ctrl.submit(),
  onInput: () => ctrl.onDraftInput(),
  onStop: () => ctrl.stop(),
  onReadReply: () => {{}},
  onStartFreshWithDraft: () => {{}},
  onOpenModels: () => {{}},
  onEffortChange: () => {{}},
  onToggleTools: () => {{}},
  onCancelEdit: () => ctrl.cancelEdit({{ restoreDraft: true, focusInput: true, announceCancel: true }}),
}});

function renderUI() {{
  composer.renderControls({{
    connection,
    status: {{ phase: connection === "ready" ? "ready" : connection, model_id: "Qwen4-14.0GB" }},
    identity: ctrl.getIdentity(),
    managementAvailable: true,
    availableEfforts: ["off", "low", "high", "xhigh"],
    activeEffort: "high",
    serverDefaultEffort: "high",
    toolsAvailable: false,
    toolsInfo: null,
    toolsEnabled: false,
    isStreaming: Boolean(latestSync.isStreaming),
    concealed: Boolean(latestSync.concealed),
    showReadReply: false,
    editingTurnIndex: latestSync.editingTurnIndex ?? null,
    turnCount: latestSync.turnCount,
    actionInFlight,
  }});
  chatView.syncActionState({{
    disabled: Boolean(latestSync.isStreaming) || connection !== "ready" || Boolean(latestSync.concealed) || actionInFlight,
  }});
}}

ctrl = createChatController({{
  api,
  chatView,
  composer,
  authGate: {{ getKeyValue: () => "", keyInput: new El("input"), reconnectBtn: new El("button") }},
  settingsDrawer: {{ validateBudget: () => true, getChatOptions: () => ({{ maxTokens: null, systemPrompt: "" }}) }},
  canSendKey: true,
  getConnection: () => connection,
  getGateMessage: () => "",
  isAuthSaved: () => true,
  isActionInFlight: () => actionInFlight,
  isConversationsAvailable: () => useRuns,
  isRunsAvailable: () => useRuns,
  ensureConversation: async () => "conv_1",
  getActiveEffort: () => "xhigh",
  getActiveTools: () => [],
  getToolsEnabled: () => false,
  onSync: (s) => {{ latestSync = s; renderUI(); }},
  onRequireKey: () => {{}},
  onConnectionChange: () => {{}},
  onTurnStart: () => {{}},
  onTurnProgress: () => {{}},
  onTurnSettled: () => {{}},
  onConversationCleared: () => {{}},
  onOpenBudget: () => {{}},
}});

ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "scope-1");
ctrl.loadConversation({{
  id: "conv_1",
  messages: [
    {{ role: "user", content: "Original Q0" }},
    {{ role: "assistant", content: "**Markdown** answer 0", state: "complete", usage: {{ prompt_tokens: 10, completion_tokens: 5, tps: 40.0 }} }},
    {{ role: "user", content: "Original Q1" }},
    {{ role: "assistant", content: "", state: "interrupted", error: "Connection dropped." }},
  ],
}});

const click = (el) => {{ for (const fn of (el?.listeners?.click || [])) fn({{ target: el, preventDefault() {{}} }}); }};

// 1. Verify Copy copies clean raw markdown & shows checkmark feedback.
const copyBtns = logEl.querySelectorAll(".turn-copy-btn");
click(copyBtns[0]);
for (let i = 0; i < 4; i++) await Promise.resolve();
const copiedText = copiedTexts[0];
const copyLabelDuringFeedback = copyBtns[0].textDump().trim();
const copyBtnHasCopiedClass = copyBtns[0].classList.contains("turn-action-btn--copied");

// 2. Verify interrupted Turn 1 has inline notice Retry button (and footer Retry hidden to avoid duplicates).
const replies = logEl.querySelectorAll(".assistant");
const turn1NoticeRetries = replies[1].querySelectorAll(".notice__retry");
const turn1FooterRetries = replies[1].querySelectorAll(".turn-action-btn").filter((b) => b.classList.contains("turn-retry-btn"));
const turn1FooterRetryHidden = turn1FooterRetries[0]?.hidden;

// 3. Enter Edit mode on Turn 0 while an unsent draft exists, then Escape cancels & restores draft.
composer.setValue("My unsent draft");
const editBtns = logEl.querySelectorAll(".turn-edit-btn");
click(editBtns[0]);
const inputWhileEditing = composer.getValue();
const editBarVisible = !composer.editBarEl.hidden;
const rewindLabel = composer.sendBtn.title;
const composerEditingAttr = composer.composerEl.dataset.editing;
const userRows = logEl.querySelectorAll(".turn-user");
const turn0EditingClass = userRows[0].classList.contains("turn--editing");
const turn1WillRewindClass = userRows[1].classList.contains("turn--will-rewind");

// Escape key on composer cancels Edit mode & restores prior draft without touching turns.
for (const fn of (composer.composerEl.listeners.keydown || [])) fn({{ key: "Escape", preventDefault() {{}} }});
const draftAfterCancel = composer.getValue();
const editBarHiddenAfterCancel = composer.editBarEl.hidden;
const turn0EditingAfterCancel = userRows[0].classList.contains("turn--editing");
const turnsAfterCancel = ctrl.getTurnCount();

// 4. Re-enter Edit on Turn 0, trigger 503 rejection -> rollback preserves both turns & edit text.
click(editBtns[0]);
composer.setValue("Edited Q0");
rejectNextRun = true;
ctrl.submit();
for (let i = 0; i < 12; i++) await Promise.resolve();
const turnsAfterRejectedRewind = ctrl.getTurnCount();
const inputAfterRejectedRewind = composer.getValue();
const stillEditingAfterReject = ctrl.isEditing();

// 5. Submit Edit on Turn 0 -> sends rewind_to_turn: 0, truncates turns, generates fresh reply.
ctrl.submit();
for (let i = 0; i < 16; i++) await Promise.resolve();
const rewindCall = startRunCalls[1];
const turnsAfterRewind = ctrl.getTurns().map((t) => ({{ prompt: t.prompt, answer: t.answer, state: t.state }}));

// 6. 1-Tap Retry on Turn 0 while composer has a separate draft -> keeps draft untouched, sends rewind_to_turn: 0.
composer.setValue("Keep my draft safe");
const retryBtnsNow = logEl.querySelectorAll(".turn-retry-btn").filter((b) => !b.hidden);
click(retryBtnsNow[0]);
for (let i = 0; i < 16; i++) await Promise.resolve();
const retryCall = startRunCalls[2];
const draftAfterRetry = composer.getValue();
const answerAfterRetry = ctrl.getTurns()[0]?.answer;

// 7. State guards: actionInFlight & offline disable Edit/Retry & block beginEditTurn/retryTurn; conceal cancels Edit.
actionInFlight = true;
renderUI();
const editBlockedInFlight = ctrl.beginEditTurn(0);
const retryBlockedInFlight = ctrl.retryTurn(0);
const editDisabledInFlight = logEl.querySelectorAll(".turn-edit-btn")[0].disabled;
actionInFlight = false;
renderUI();
ctrl.beginEditTurn(0);
const editingBeforeConceal = ctrl.isEditing();
ctrl.concealIfAuthenticated();
const editingAfterConceal = ctrl.isEditing();

// 8. Legacy /v1/chat/completions fallback mode rewind truncates local history cleanly.
useRuns = false;
ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "");
ctrl.loadConversation({{
  id: "legacy",
  messages: [
    {{ role: "user", content: "L0" }},
    {{ role: "assistant", content: "A0", state: "complete" }},
    {{ role: "user", content: "L1" }},
    {{ role: "assistant", content: "A1", state: "complete" }},
  ],
}});
ctrl.beginEditTurn(1);
composer.setValue("L1 edited");
ctrl.submit();
for (let i = 0; i < 16; i++) await Promise.resolve();
const legacyRewindMessages = legacyChatCalls[0]?.messages;
const legacyTurnsAfter = ctrl.getTurns().map((t) => ({{ prompt: t.prompt, answer: t.answer }}));

// A lost connection before the rewind is accepted must preserve later messages.
api.streamChat = async () => {{ throw new TypeError("Connection failed"); }};
ctrl.beginEditTurn(0);
composer.setValue("Edited offline");
ctrl.submit();
for (let i = 0; i < 8; i++) await Promise.resolve();
const offlineEdit = [ctrl.getTurnCount(), ctrl.getEditingTurnIndex(), composer.getValue()];
ctrl.cancelEdit();

// Late image loads follow the latest reply unless the reader scrolled up.
const preview = new El("img");
preview.classList.add("turn-att-img");
const loadPreview = () => {{
  for (const fn of chatView.msgsEl.listeners.load || []) fn({{ target: preview }});
}};
chatView.scrollToBottom();
logEl.scrollHeight = 1600;
loadPreview();
const followedPreview = logEl.scrollTop;
logEl.scrollTop = 50;
chatView.syncScrollState();
loadPreview();
const stayedUp = logEl.scrollTop;

// An outstanding clipboard promise must not schedule feedback after teardown.
click(logEl.querySelectorAll(".turn-copy-btn")[0]);
chatView.destroy();
composer.destroy();
for (let i = 0; i < 4; i++) await Promise.resolve();
const remainingTimers = timers.size;

print(JSON.stringify({{
  copiedText,
  copyLabelDuringFeedback,
  copyBtnHasCopiedClass,
  turn1NoticeRetryCount: turn1NoticeRetries.length,
  turn1FooterRetryHidden,
  inputWhileEditing,
  editBarVisible,
  rewindLabel,
  offlineEdit,
  followedPreview, stayedUp, remainingLoadListeners: chatView.msgsEl.listeners.load.length,
  composerEditingAttr,
  turn0EditingClass,
  turn1WillRewindClass,
  draftAfterCancel,
  editBarHiddenAfterCancel,
  turn0EditingAfterCancel,
  turnsAfterCancel,
  turnsAfterRejectedRewind,
  inputAfterRejectedRewind,
  stillEditingAfterReject,
  rewindPayload: rewindCall?.payload,
  turnsAfterRewind,
  retryPayload: retryCall?.payload,
  draftAfterRetry,
  answerAfterRetry,
  editBlockedInFlight,
  retryBlockedInFlight,
  editDisabledInFlight,
  editingBeforeConceal,
  editingAfterConceal,
  legacyRewindMessages,
  legacyTurnsAfter,
  remainingTimers,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["copiedText"], "**Markdown** answer 0")
        self.assertEqual(res["copyLabelDuringFeedback"], "Copied")
        self.assertTrue(res["copyBtnHasCopiedClass"])
        self.assertEqual(res["turn1NoticeRetryCount"], 1)
        self.assertTrue(res["turn1FooterRetryHidden"])
        self.assertEqual(res["inputWhileEditing"], "Original Q0")
        self.assertTrue(res["editBarVisible"])
        self.assertEqual(res["rewindLabel"], "Rewind and send")
        self.assertEqual(res["offlineEdit"], [2, 0, "Edited offline"])
        self.assertEqual(res["followedPreview"], 1600)
        self.assertEqual(res["stayedUp"], 50)
        self.assertEqual(res["remainingLoadListeners"], 0)
        self.assertEqual(res["composerEditingAttr"], "true")
        self.assertTrue(res["turn0EditingClass"])
        self.assertTrue(res["turn1WillRewindClass"])
        self.assertEqual(res["draftAfterCancel"], "My unsent draft")
        self.assertTrue(res["editBarHiddenAfterCancel"])
        self.assertFalse(res["turn0EditingAfterCancel"])
        self.assertEqual(res["turnsAfterCancel"], 2)
        self.assertEqual(res["turnsAfterRejectedRewind"], 2)
        self.assertEqual(res["inputAfterRejectedRewind"], "Edited Q0")
        self.assertTrue(res["stillEditingAfterReject"])
        self.assertEqual(res["rewindPayload"]["rewind_to_turn"], 0)
        self.assertEqual(res["rewindPayload"]["prompt"], "Edited Q0")
        self.assertEqual(res["rewindPayload"]["reasoning_effort"], "xhigh")
        self.assertEqual(res["turnsAfterRewind"], [{"prompt": "Edited Q0", "answer": "Fresh answer #2", "state": "complete"}])
        self.assertEqual(res["retryPayload"]["rewind_to_turn"], 0)
        self.assertEqual(res["retryPayload"]["prompt"], "Edited Q0")
        self.assertEqual(res["draftAfterRetry"], "Keep my draft safe")
        self.assertEqual(res["answerAfterRetry"], "Fresh answer #3")
        self.assertFalse(res["editBlockedInFlight"])
        self.assertFalse(res["retryBlockedInFlight"])
        self.assertTrue(res["editDisabledInFlight"])
        self.assertTrue(res["editingBeforeConceal"])
        self.assertFalse(res["editingAfterConceal"])
        self.assertEqual(
            res["legacyRewindMessages"],
            [
                {"role": "user", "content": "L0"},
                {"role": "assistant", "content": "A0"},
                {"role": "user", "content": "L1 edited"},
            ],
        )
        self.assertEqual(
            res["legacyTurnsAfter"],
            [{"prompt": "L0", "answer": "A0"}, {"prompt": "L1 edited", "answer": "Legacy answer #1"}],
        )
        self.assertEqual(res["remainingTimers"], 0)

    def test_legacy_agent_loop_preserves_tools_and_handles_max_tool_rounds(self):
        ctrl_mod = (UI_DIR / "lib" / "chat_session.js").as_posix()
        script = f"""
class El {{
  constructor(tag) {{
    this.localName = tag;
    this.children = [];
    this.attrs = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 200;
    this.classList = {{ add() {{}}, toggle() {{}} }};
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  remove() {{}}
  focus() {{}}
  append(...items) {{ this.children.push(...items); }}
  replaceChildren(...items) {{ this.children = [...items]; }}
}}
globalThis.Node = El;
globalThis.document = {{
  activeElement: null,
  getElementById: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
}};
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.sessionStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};

import {{ createChatController }} from "{ctrl_mod}";

function makeSseResponse(lines) {{
  let idx = 0;
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "text/event-stream" }},
    body: {{
      getReader: () => ({{
        read: async () => (idx < lines.length ? {{ value: lines[idx++], done: false }} : {{ value: undefined, done: true }}),
        cancel: async () => {{}},
      }}),
    }},
  }};
}}

const toolsSpec = [{{ type: "function", function: {{ name: "web_search" }} }}];
const chatRequests = [];
const executedTools = [];

const api = {{
  async streamChat(req) {{
    const callIdx = chatRequests.length;
    chatRequests.push(req);
    // Emit tool calls on rounds 0..7 (8 allowed rounds) AND a stray tool call on round 8.
    // On round 9 (after synthetic rejection), emit the clean final answer.
    if (callIdx <= 8) {{
      return makeSseResponse([
        `data: ${{JSON.stringify({{ choices: [{{ delta: {{ tool_calls: [{{ index: 0, id: `tc_${{callIdx}}`, type: "function", function: {{ name: "web_search", arguments: JSON.stringify({{ query: `q_${{callIdx}}` }}) }} }}] }} }}] }})}}\\n\\n`,
        'data: {{"choices":[{{"finish_reason":"tool_calls"}}]}}\\n\\ndata: [DONE]\\n\\n',
      ]);
    }}
    return makeSseResponse([
      'data: {{"choices":[{{"delta":{{"content":"Clean synthesized answer."}}}}]}}\\n\\n',
      'data: {{"choices":[{{"finish_reason":"stop"}}],"usage":{{"prompt_tokens":100,"completion_tokens":10}}}}\\n\\ndata: [DONE]\\n\\n',
    ]);
  }},
  async executeTool(payload) {{
    executedTools.push(payload);
    return {{
      call_id: payload.call_id,
      name: payload.name,
      ok: true,
      content: `result_${{executedTools.length}}`,
      error: null,
      details: {{}},
    }};
  }},
}};

const chatView = {{
  logEl: new El("main"),
  msgsEl: new El("div"),
  updateScroll: (fn) => fn(),
  appendTurn: () => ({{ prompt: new El("article"), reply: new El("article") }}),
  paintProgress: () => {{}},
  paintSettled: () => {{}},
  renderAll: () => {{}},
  clearLatestReply: () => {{}},
}};
let draftVal = "deep research";
const composer = {{
  input: new El("textarea"),
  sendBtn: new El("button"),
  stopBtn: new El("button"),
  getValue: () => draftVal,
  setValue: (v) => {{ draftVal = v || ""; }},
  focus: () => {{}},
  renderIssue: () => {{}},
}};

const ctrl = createChatController({{
  api,
  chatView,
  composer,
  authGate: {{ getKeyValue: () => "", keyInput: new El("input"), reconnectBtn: new El("button") }},
  settingsDrawer: {{ validateBudget: () => true, getChatOptions: () => ({{ maxTokens: null, systemPrompt: "" }}) }},
  canSendKey: true,
  getConnection: () => "ready",
  getGateMessage: () => "",
  isAuthSaved: () => true,
  isConversationsAvailable: () => false,
  getActiveEffort: () => "high",
  getActiveTools: () => toolsSpec,
  onSync: () => {{}},
  onRequireKey: () => {{}},
  onConnectionChange: () => {{}},
  onTurnStart: () => {{}},
  onTurnProgress: () => {{}},
  onTurnSettled: () => {{}},
  onConversationCleared: () => {{}},
  onOpenBudget: () => {{}},
}});

ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "");
draftVal = "deep research";
ctrl.submit();
for (let i = 0; i < 80; i++) await Promise.resolve();

const turn = ctrl.getTurns()[0];
const round8LastMsg = chatRequests[8]?.messages?.at(-1);
const round9LastMsg = chatRequests[9]?.messages?.at(-1);
const allRoundsKeptTools = chatRequests.every(
  (r) => JSON.stringify(r.tools) === JSON.stringify(toolsSpec) && r.tool_choice === "auto",
);
const storedLastStepContent = turn?.steps?.[7]?.results?.[0]?.content;

print(JSON.stringify({{
  requestCount: chatRequests.length,
  executedCount: executedTools.length,
  allRoundsKeptTools,
  round8LastMsg,
  round9LastMsg,
  storedLastStepContent,
  finalAnswer: turn?.answer,
  finalState: turn?.state,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["requestCount"], 10)
        self.assertEqual(res["executedCount"], 8)
        self.assertTrue(res["allRoundsKeptTools"])
        self.assertIn("[Tool limit reached.", res["round8LastMsg"]["content"])
        self.assertIn("Tool call rejected: tool limit reached.", res["round9LastMsg"]["content"])
        self.assertEqual(res["storedLastStepContent"], "result_8")
        self.assertEqual(res["finalAnswer"], "Clean synthesized answer.")
        self.assertEqual(res["finalState"], "complete")

    def test_unified_activity_block_chronological_timeline_and_connectors(self):
        act_mod = (UI_DIR / "primitives" / "activity_block.js").as_posix()
        td_mod = (UI_DIR / "primitives" / "tool_disclosure.js").as_posix()
        script = f"""
let liveAnims = 0;
class FakeNode {{
  constructor(tag, text = null) {{
    this.localName = tag ? tag.toLowerCase() : null;
    this.tagName = tag;
    this.text = text;
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.className = "";
    this.hidden = false;
    this.isConnected = true;
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  get textContent() {{ return this.textDump(); }}
  set textContent(v) {{ this.text = null; this.children = v ? [new FakeNode("#text", String(v))] : []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "class") this.className = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener() {{}}
  remove() {{
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
  }}
  insertBefore(node, ref) {{
    node.remove();
    node.parentNode = this;
    this.children.splice(this.children.indexOf(ref), 0, node);
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof FakeNode) {{
        item.parentNode = this;
        this.children.push(item);
      }}
      else if (item !== null && item !== undefined) this.children.push(new FakeNode("#text", String(item)));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  animate() {{
    liveAnims++;
    let cancelled = false;
    return {{
      cancel: () => {{ if (!cancelled) {{ cancelled = true; liveAnims--; }} }},
      finished: Promise.resolve(),
    }};
  }}
  textDump() {{
    const parts = [];
    if (this.text) parts.push(this.text);
    for (const c of this.children) parts.push(c instanceof FakeNode ? c.textDump() : String(c));
    return parts.filter(Boolean).join(" ");
  }}
}}

globalThis.Node = FakeNode;
globalThis.document = {{
  createElement: (t) => new FakeNode(t),
  createElementNS: (_ns, t) => new FakeNode(t),
  createTextNode: (s) => new FakeNode("#text", String(s)),
}};
globalThis.window = {{ matchMedia: () => ({{ matches: false }}) }};

import {{
  ActivityBlock,
  buildActivityTimeline,
  destroyActivityBlock,
  extractLiveThinkingSnippet,
  formatActivitySummary,
  updateActivityBlock,
}} from "{act_mod}";
import {{ ToolDisclosure }} from "{td_mod}";

const liveThinkingTurn = {{
  state: "waiting",
  answer: "",
  steps: [],
  finalReasoning: "First checking location.\\n- Checking North Turramurra ratings for Farina Pizzeria",
  reasoning: "First checking location.\\n- Checking North Turramurra ratings for Farina Pizzeria",
}};

const block = ActivityBlock();
updateActivityBlock(block, liveThinkingTurn);
const liveSummaryText = block.firstElementChild.textDump();
const animsWhileWorking = liveAnims;

const liveSearchTurn = {{
  state: "waiting",
  answer: "",
  steps: [
    {{
      reasoning: "Round 0 thought",
      results: [{{ call_id: "c1", name: "web_search", arguments: '{{"query":"Farina Pizzeria Turramurra"}}', status: "running", ok: true }}],
    }},
  ],
  finalReasoning: "",
}};
updateActivityBlock(block, liveSearchTurn);
const liveToolText = block.firstElementChild.textDump();

const chronologicalTurn = {{
  state: "complete",
  answer: "Final answer.",
  thinkingDurationMs: 3400,
  steps: [
    {{
      reasoning: "Round 0 plan",
      results: [{{ call_id: "w1", name: "web_search", arguments: '{{"query":"pizza"}}', status: "done", ok: true, content: "[]", details: {{ query: "pizza", result_count: 2 }} }}],
    }},
    {{
      reasoning: "Round 1 check mail and notes",
      results: [
        {{ call_id: "m1", name: "mail_search", arguments: '{{"query":"invoice"}}', status: "done", ok: true, content: '[{{"uid":"1","subject":"March Invoice","from":"billing@example.com","date":"Today","unread":true}}]', details: {{ query: "invoice", result_count: 1 }} }},
        {{ call_id: "f1", name: "files_read", arguments: '{{"path":"notes/todo.md"}}', status: "done", ok: true, content: "1: Buy milk", details: {{ path: "notes/todo.md" }} }},
      ],
    }},
  ],
  finalReasoning: "Final synthesis thought",
}};

const timeline = buildActivityTimeline(chronologicalTurn);
updateActivityBlock(block, chronologicalTurn);
const renderedSteps = block.lastElementChild.children.length;
const finishedSummary = block.firstElementChild.textDump();
const animsAfterSettled = liveAnims;

const thinkOnlySummary = formatActivitySummary(
  {{ state: "complete", answer: "42", thinkingDurationMs: 3420, steps: [], finalReasoning: "Compute 6*7" }},
  [{{ kind: "thinking", key: "think:final:0", text: "Compute 6*7" }}],
);

const mailReadChip = ToolDisclosure({{
  name: "mail_read",
  argumentsText: '{{"uid":"7"}}',
  status: "done",
  ok: true,
  content: "Subject: Flight Confirmation\\nFrom: airline@example.com\\n\\nBoarding at 9am.",
  details: {{ uid: "7", subject: "Flight Confirmation" }},
}});
const filesSearchChip = ToolDisclosure({{
  name: "files_search",
  argumentsText: '{{"query":"mlx"}}',
  status: "done",
  ok: true,
  content: '[{{"path":"docs/notes.md","line":12,"snippet":"MLX kv cache"}}]',
  details: {{ query: "mlx", result_count: 1 }},
}});

destroyActivityBlock(block);
const animsAfterDestroy = liveAnims;

print(JSON.stringify({{
  snippet: extractLiveThinkingSnippet(liveThinkingTurn.finalReasoning),
  liveSummaryText,
  liveToolText,
  animsWhileWorking,
  timelineOrder: timeline.map((i) => `${{i.kind}}:${{i.kind === "thinking" ? i.text : i.result.name}}`),
  finishedSummary,
  renderedSteps,
  animsAfterSettled,
  thinkOnlyLead: thinkOnlySummary.lead,
  mailReadText: mailReadChip.textDump(),
  filesSearchText: filesSearchChip.textDump(),
  animsAfterDestroy,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertIn("Checking North Turramurra ratings", res["snippet"])
        self.assertIn("Thinking", res["liveSummaryText"])
        self.assertIn("Checking North Turramurra ratings", res["liveSummaryText"])
        self.assertIn('Searching "Farina Pizzeria Turramurra"', res["liveToolText"])
        self.assertGreaterEqual(res["animsWhileWorking"], 1)
        self.assertEqual(
            res["timelineOrder"],
            [
                "thinking:Round 0 plan",
                "tool:web_search",
                "thinking:Round 1 check mail and notes",
                "tool:mail_search",
                "tool:files_read",
                "thinking:Final synthesis thought",
            ],
        )
        self.assertIn("Thought", res["finishedSummary"])
        self.assertEqual(res["renderedSteps"], 6)
        self.assertIn("1 search", res["finishedSummary"])
        self.assertIn("1 email", res["finishedSummary"])
        self.assertIn("1 file", res["finishedSummary"])
        self.assertEqual(res["animsAfterSettled"], 0)
        self.assertEqual(res["thinkOnlyLead"], "Thought for 3.4s")
        self.assertIn('Read email "Flight Confirmation"', res["mailReadText"])
        self.assertIn('Searched files "mlx"', res["filesSearchText"])
        self.assertIn("docs/notes.md:12", res["filesSearchText"])
        self.assertEqual(res["animsAfterDestroy"], 0)

    def test_attachments_processing_multimodal_format_and_vision_guard(self):
        att_mod = (UI_DIR / "lib" / "attachments.js").as_posix()
        sse_mod = (UI_DIR / "lib" / "sse.js").as_posix()
        script = f"""
import {{
  computeFitDimensions,
  estimateDataUrlBytes,
  formatAttachmentUserContent,
  isSafeImageDataUrl,
  processFiles,
}} from "{att_mod}";
import {{ messagesToTurns, turnsToMessages }} from "{sse_mod}";

const imgDataUrl = "data:image/png;base64,iVBORw0KGgo=";
const fit = computeFitDimensions(4032, 3024, 1568);
const smallFit = computeFitDimensions(800, 600, 1568);

const fakeTextFile = {{ name: "notes.py", type: "text/x-python", size: 20, text: async () => "print('hello mlx')" }};
const fakeBinFile = {{ name: "raw.txt", type: "text/plain", size: 5, text: async () => "ab\\0cd" }};
const fakeHugeText = {{ name: "big.txt", type: "text/plain", size: 300 * 1024, text: async () => "x".repeat(300 * 1024) }};
const fakeImgFile = {{ name: "photo.jpg", type: "image/jpeg", size: 100 }};

const nonVisionRes = await processFiles([fakeImgFile, fakeTextFile, fakeBinFile, fakeHugeText], {{
  existingCount: 0,
  visionSupported: false,
}});

const formatted = formatAttachmentUserContent("Explain both", [
  {{ kind: "text", name: "notes.py", mime_type: "text/x-python", text: "x = 1" }},
  {{ kind: "image", name: "shot.png", mime_type: "image/png", data_url: imgDataUrl }},
]);

const turns = [
  {{
    prompt: "",
    attachments: [{{ kind: "image", name: "shot.png", mime_type: "image/png", data_url: imgDataUrl, size_bytes: 8 }}],
    answer: "Looks like a tiny PNG.",
    state: "complete",
    steps: [],
  }},
];
const stored = turnsToMessages(turns, {{ forStorage: true }});
const restored = messagesToTurns(stored);
const apiMsgs = turnsToMessages(restored, {{ forStorage: false }});
const images = messagesToTurns([
  {{ role: "user", attachments: [], content: [
    {{ type: "image_url", image_url: {{ url: imgDataUrl }} }},
    {{ type: "image_url", image_url: {{ url: imgDataUrl }} }},
  ] }},
])[0].attachments;

print(JSON.stringify({{
  fit,
  smallFit,
  safePng: isSafeImageDataUrl(imgDataUrl),
  restoredMimes: images.map((a) => a.mime_type),
  unsafeSvg: isSafeImageDataUrl("data:image/svg+xml;base64,PHN2Zz4="),
  unsafeBlob: isSafeImageDataUrl("blob:https://example.com/123"),
  estBytes: estimateDataUrlBytes(imgDataUrl),
  nonVisionAdded: nonVisionRes.added.map((a) => ({{ kind: a.kind, name: a.name }})),
  nonVisionWarnings: nonVisionRes.warnings,
  formatted,
  storedUser: stored[0],
  restoredAttCount: restored[0]?.attachments?.length,
  apiUserContent: apiMsgs[0]?.content,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["fit"], {"width": 1568, "height": 1176, "scaled": True})
        self.assertEqual(res["smallFit"], {"width": 800, "height": 600, "scaled": False})
        self.assertTrue(res["safePng"])
        self.assertEqual(res["restoredMimes"], ["image/png", "image/png"])
        self.assertFalse(res["unsafeSvg"])
        self.assertFalse(res["unsafeBlob"])
        self.assertEqual(res["estBytes"], 8)
        self.assertEqual(res["nonVisionAdded"], [{"kind": "text", "name": "notes.py"}])
        self.assertTrue(any("does not support images" in w for w in res["nonVisionWarnings"]))
        self.assertTrue(any("binary" in w for w in res["nonVisionWarnings"]))
        self.assertTrue(any("256 KB" in w for w in res["nonVisionWarnings"]))
        self.assertIsInstance(res["formatted"], list)
        self.assertIn('<file name="notes.py">', res["formatted"][0]["text"])
        self.assertEqual(res["formatted"][1]["type"], "image_url")
        self.assertEqual(res["storedUser"]["content"], "")
        self.assertEqual(len(res["storedUser"]["attachments"]), 1)
        self.assertEqual(res["restoredAttCount"], 1)
        self.assertEqual(res["apiUserContent"][0]["type"], "image_url")

    def test_categorised_settings_integrations_and_composer_tools_popover(self):
        settings_mod = (UI_DIR / "views" / "settings_drawer.js").as_posix()
        composer_mod = (UI_DIR / "views" / "composer.js").as_posix()
        script = f"""
class El {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this.validity = {{ valid: true }};
    this.valueAsNumber = NaN;
    this.isConnected = true;
    this.classList = {{
      toggle: (cls, force) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        const want = force === undefined ? !parts.has(cls) : Boolean(force);
        if (want) parts.add(cls); else parts.delete(cls);
        this.className = [...parts].join(" ");
      }},
      contains: (cls) => this.className.split(" ").includes(cls),
    }};
  }}
  get firstElementChild() {{ return this.children.find((c) => c instanceof El) || null; }}
  get lastElementChild() {{ return [...this.children].reverse().find((c) => c instanceof El) || null; }}
  get textContent() {{ return this.textDump(); }}
  set textContent(v) {{ this.children = v ? [String(v)] : []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "id") this.id = String(v); if (k === "class") this.className = String(v); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  remove() {{ this.removed = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof El && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#") && this.id === sel.slice(1)) return this;
    if (sel.startsWith(".") && this.className.split(" ").includes(sel.slice(1))) return this;
    for (const c of this.children) {{
      if (c instanceof El) {{
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }}
    }}
    return null;
  }}
  querySelectorAll(sel) {{
    const out = [];
    const name = sel.startsWith(".") ? sel.slice(1) : sel;
    const walk = (n) => {{
      for (const c of n.children) {{
        if (c instanceof El) {{
          if (c.className.split(" ").includes(name)) out.push(c);
          walk(c);
        }}
      }}
    }};
    walk(this);
    return out;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(String(item));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  textDump() {{
    const parts = [];
    for (const c of this.children) parts.push(c instanceof El ? c.textDump() : String(c));
    return parts.filter(Boolean).join(" ");
  }}
}}

let mobileMatches = true;
globalThis.Node = El;
globalThis.HTMLElement = El;
globalThis.document = {{
  activeElement: null,
  getElementById: () => null,
  querySelector: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.window = {{
  matchMedia: (q) => ({{ matches: q.includes("767px") ? mobileMatches : false }}),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.queueMicrotask = (fn) => fn();

import {{ createSettingsDrawer }} from "{settings_mod}";
import {{ createComposer }} from "{composer_mod}";

const patchedIntegrations = [];
const testedIntegrations = [];
const settings = createSettingsDrawer({{
  initialPrefs: {{ theme: "dark", maxTokens: "", systemPrompt: "" }},
  confirmDialog: {{ confirm: async () => true }},
  onPatchSettings: async () => {{}},
  onClearCache: async () => {{}},
  onPatchIntegrations: async (p) => {{ patchedIntegrations.push(p); return true; }},
  onTestIntegration: async (p) => {{ testedIntegrations.push(p); return {{ ok: true, message: "INBOX ready (12 messages)" }}; }},
  onOpenModels: () => {{}},
  onExportChat: () => {{}},
  onPrefsChange: () => {{}},
  onClose: () => {{}},
}});

const state = {{
  connection: "ready",
  identity: {{ model: "Qwen4-14.0GB" }},
  modelContext: 262144,
  turnCount: 2,
  managementAvailable: true,
  toolsAvailable: true,
  toolsInfo: {{ web_search_ready: true, tools: [{{ name: "web_search", backend: "brave_api" }}] }},
  integrationsAvailable: true,
  integrations: {{
    mail: {{ enabled: true, available: true, host: "127.0.0.1", port: 1143, tls: "starttls", username: "me@proton.me", has_password: true }},
    folders: {{ enabled: false, available: false, folders: [] }},
  }},
  status: {{ management_enabled: true, capacity: 90, reasoning_effort: "high" }},
  settings: {{
    management_enabled: true,
    capacity: 90,
    reasoning_effort: "high",
    available_reasoning_efforts: ["off", "low", "high", "xhigh"],
    repeat_guard: true,
    sampling: {{ effective: {{}}, overrides: {{}}, model_defaults: {{}} }},
    model_defaults: {{ family: "qwen4" }},
    prompt_cache: {{ enabled: false }},
  }},
}};

settings.open({{ immediate: true }});
settings.render(state);
const shell = settings.el.querySelector(".settings-shell");
const mobileViewInitial = shell.dataset.mobileView;
const navButtons = settings.el.querySelectorAll(".settings-nav__item");
const navLabels = navButtons.map((b) => b.textDump());

// Tap Integrations category on mobile -> slides to detail with Back button.
const click = (el) => {{ for (const fn of (el?.listeners?.click || [])) fn({{ target: el, preventDefault() {{}} }}); }};
click(navButtons[3]);
const mobileViewAfterTap = shell.dataset.mobileView;
const backHiddenInDetail = settings.el.querySelector(".settings-back").hidden;
const mailPwdPlaceholder = settings.el.querySelector("#mailPassword").attrs.placeholder;
const mailNotePresent = settings.el.textDump().includes("Requires Proton Mail Bridge on this Mac.");

// Save Mail without typing password -> payload must omit password so server preserves saved one.
const intPane = settings.el.querySelectorAll(".settings-pane")[3];
const findBtn = (root, lbl) => {{
  if (root.hidden) return null;
  if (root.localName === "button" && root.textDump().trim() === lbl) return root;
  for (const c of root.children) if (c instanceof El) {{ const h = findBtn(c, lbl); if (h) return h; }}
  return null;
}};
click(findBtn(intPane, "Save"));
click(findBtn(intPane, "Test"));
for (let i = 0; i < 6; i++) await Promise.resolve();

// Tap Back on mobile -> returns to category list.
click(settings.el.querySelector(".settings-back"));
const mobileViewAfterBack = shell.dataset.mobileView;

// Composer Tools Pill: single web toggle vs multi-connector popover.
const composerRoot = new El("div");
const toggledConns = [];
const composer = createComposer(composerRoot, {{
  onSubmit: () => {{}},
  onInput: () => {{}},
  onStop: () => {{}},
  onReadReply: () => {{}},
  onStartFreshWithDraft: () => {{}},
  onOpenModels: () => {{}},
  onEffortChange: () => {{}},
  onToggleTools: () => {{}},
  onToggleConnector: (c) => toggledConns.push(c),
}});
const baseControls = {{
  connection: "ready",
  status: {{ phase: "ready", model_id: "Qwen4-14.0GB" }},
  identity: {{ model: "Qwen4-14.0GB" }},
  managementAvailable: true,
  availableEfforts: ["off", "low", "high", "xhigh"],
  activeEffort: "high",
  serverDefaultEffort: "high",
  toolsAvailable: true,
  toolsInfo: {{ web_search_ready: true, openai_tools: [{{ type: "function", function: {{ name: "web_search" }} }}] }},
  toolsEnabled: true,
  isStreaming: false,
  concealed: false,
  showReadReply: false,
}};
composer.renderControls({{ ...baseControls, availableConnectors: ["web"], enabledConnectors: ["web"] }});
const singleLabel = composer.webToggleBtn.textDump().trim();
const singleHasPopup = Boolean(composer.webToggleBtn.attrs["aria-haspopup"]);

composer.renderControls({{ ...baseControls, availableConnectors: ["web", "mail", "folders"], enabledConnectors: ["web", "mail"] }});
const multiLabel = composer.webToggleBtn.textDump().trim();
const multiHasPopup = composer.webToggleBtn.attrs["aria-haspopup"];
click(composer.webToggleBtn);
const toolsPopOpen = composer.toolsPopover.isOpen();
const toolsPopText = composer.toolsPopover.panel.textDump();
const firstSwitch = composer.toolsPopover.panel.querySelector("#composerTool_web");
const multi = {{ ...baseControls, availableConnectors: ["web", "mail", "folders"], enabledConnectors: ["mail"] }};
composer.renderControls(multi);
const retainedSwitch = firstSwitch === composer.toolsPopover.panel.querySelector("#composerTool_web") && !firstSwitch.checked;
composer.renderControls({{ ...multi, isStreaming: true }});
const closedWhileStreaming = !composer.toolsPopover.isOpen();
const password = settings.el.querySelector("#mailPassword");
password.value = "unsaved";
settings.close({{ immediate: true }});
const clearedPassword = !password.value;
settings.destroy();
composer.destroy();

print(JSON.stringify({{
  mobileViewInitial,
  navLabels,
  mobileViewAfterTap,
  backHiddenInDetail,
  mailPwdPlaceholder,
  mailNotePresent,
  patchedMail: patchedIntegrations[0]?.mail,
  testedConnector: testedIntegrations[0]?.connector,
  mobileViewAfterBack,
  singleLabel,
  singleHasPopup,
  multiLabel,
  multiHasPopup,
  toolsPopOpen,
  toolsPopText,
  retainedSwitch, closedWhileStreaming, clearedPassword,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["mobileViewInitial"], "list")
        self.assertEqual(len(res["navLabels"]), 4)
        self.assertIn("Integrations", res["navLabels"][3])
        self.assertIn("Web · Mail", res["navLabels"][3])
        self.assertEqual(res["mobileViewAfterTap"], "detail")
        self.assertFalse(res["backHiddenInDetail"])
        self.assertIn("Saved", res["mailPwdPlaceholder"])
        self.assertTrue(res["mailNotePresent"])
        self.assertNotIn("password", res["patchedMail"])
        self.assertEqual(res["patchedMail"]["host"], "127.0.0.1")
        self.assertEqual(res["patchedMail"]["port"], 1143)
        self.assertEqual(res["testedConnector"], "mail")
        self.assertEqual(res["mobileViewAfterBack"], "list")
        self.assertEqual(res["singleLabel"], "Search")
        self.assertFalse(res["singleHasPopup"])
        self.assertEqual(res["multiLabel"], "Tools · 2")
        self.assertEqual(res["multiHasPopup"], "dialog")
        self.assertTrue(res["toolsPopOpen"])
        self.assertIn("Web", res["toolsPopText"])
        self.assertIn("Mail", res["toolsPopText"])
        self.assertIn("Files", res["toolsPopText"])
        self.assertTrue(res["retainedSwitch"])
        self.assertTrue(res["closedWhileStreaming"])
        self.assertTrue(res["clearedPassword"])

    def test_qol_queue_up_arrow_tables_export_and_usage(self):
        md_mod = (UI_DIR / "lib" / "markdown.js").as_posix()
        fmt_mod = (UI_DIR / "lib" / "format.js").as_posix()
        ctrl_mod = (UI_DIR / "lib" / "chat_session.js").as_posix()
        script = f"""
class El {{
  constructor(tag) {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 200;
    this.classList = {{
      add: (c) => {{ this.className = (this.className ? this.className + " " : "") + c; }},
      toggle: () => {{}},
    }};
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  remove() {{}}
  focus() {{}}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) {{
        if (item.localName === "#frag") this.children.push(...item.children);
        else this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  textDump() {{
    const parts = [];
    for (const c of this.children) parts.push(c instanceof El ? c.textDump() : String(c));
    return parts.join(" ");
  }}
}}

globalThis.Node = El;
globalThis.document = {{
  hidden: false,
  activeElement: null,
  getElementById: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
}};
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.sessionStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};

import {{ renderReply }} from "{md_mod}";
import {{ exportConversationMarkdown, formatUsageLine }} from "{fmt_mod}";
import {{ createChatController }} from "{ctrl_mod}";

const body = new El("div");
renderReply(body, "| Model | Tok/s |\\n| --- | ---: |\\n| Qwen4 | 41.2 |\\n\\n```py\\nprint(1)\\n```");
const tableWrap = body.children[0];
const codeBlock = body.children[1];
const usageCtx = formatUsageLine(
  {{ prompt_tokens: 15400, cached_tokens: 13200, completion_tokens: 120, tps: 22.0 }},
  {{ contextLength: 262144 }},
);
const exportedMd = exportConversationMarkdown(
  [{{ prompt: "Hi", answer: "Hello **world**", attachments: [{{ name: "doc.md" }}] }}],
  {{ title: "Test chat", modelId: "Qwen4-14.0GB" }},
);

// Queue follow-up while generating + auto-send on settle + beginEditLastTurn.
let finishFirstStream = null;
const sentPrompts = [];
const api = {{
  async streamChat(req) {{
    const p = req.messages.at(-1).content;
    sentPrompts.push(p);
    let idx = 0;
    const lines = [
      `data: ${{JSON.stringify({{ choices: [{{ delta: {{ content: `Reply to ${{p}}` }} }}] }})}}\\n\\n`,
      'data: {{"choices":[{{"finish_reason":"stop"}}],"usage":{{"prompt_tokens":10,"completion_tokens":4}}}}\\n\\ndata: [DONE]\\n\\n',
    ];
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "text/event-stream" }},
      body: {{
        getReader: () => ({{
          read: async () => {{
            if (p === "first" && idx === 1) {{
              await new Promise((r) => {{ finishFirstStream = r; }});
            }}
            return idx < lines.length ? {{ value: lines[idx++], done: false }} : {{ value: undefined, done: true }};
          }},
          cancel: async () => {{}},
        }}),
      }},
    }};
  }},
}};

let draftVal = "";
const ctrl = createChatController({{
  api,
  chatView: {{
    logEl: new El("main"),
    msgsEl: new El("div"),
    updateScroll: (fn) => fn(),
    appendTurn: () => ({{ prompt: new El("article"), reply: new El("article") }}),
    paintProgress: () => {{}},
    paintSettled: () => {{}},
    renderAll: () => {{}},
    setEditingTurn: () => {{}},
    clearLatestReply: () => {{}},
  }},
  composer: {{
    input: new El("textarea"),
    sendBtn: new El("button"),
    stopBtn: new El("button"),
    getValue: () => draftVal,
    setValue: (v) => {{ draftVal = v || ""; }},
    focus: () => {{}},
    renderIssue: () => {{}},
  }},
  authGate: {{ getKeyValue: () => "", keyInput: new El("input"), reconnectBtn: new El("button") }},
  settingsDrawer: {{ validateBudget: () => true, getChatOptions: () => ({{ maxTokens: null, systemPrompt: "" }}) }},
  canSendKey: true,
  getConnection: () => "ready",
  getGateMessage: () => "",
  isAuthSaved: () => true,
  isConversationsAvailable: () => false,
  getActiveEffort: () => "high",
  getActiveTools: () => [],
  onSync: () => {{}},
  onRequireKey: () => {{}},
  onConnectionChange: () => {{}},
  onTurnStart: () => {{}},
  onTurnProgress: () => {{}},
  onTurnSettled: () => {{}},
  onConversationCleared: () => {{}},
  onOpenBudget: () => {{}},
}});

ctrl.adoptModel({{ id: "Qwen4-14.0GB", context_length: 262144 }}, "");
draftVal = "first";
ctrl.submit();
for (let i = 0; i < 12; i++) await Promise.resolve();

// Queue second message while first is streaming.
draftVal = "queued follow up";
const queuedOk = ctrl.queueCurrentDraft();
const queuedSnap = ctrl.getQueuedMessage()?.prompt;
draftVal = "third draft";
const overwritten = ctrl.queueCurrentDraft();
const clobbered = ctrl.editQueuedMessage();
finishFirstStream();
for (let i = 0; i < 30; i++) await Promise.resolve();

const preservedDraft = draftVal;
const editLastOk = ctrl.beginEditLastTurn();
const editingIdx = ctrl.getEditingTurnIndex();
const draftDuringEditLast = draftVal;
const turnCount = ctrl.getTurnCount();
ctrl.cancelEdit();
const file = {{ name: "a.txt", type: "text/plain", text: async () => "x" }};
await Promise.all([ctrl.addAttachments(Array(6).fill(file)), ctrl.addAttachments(Array(6).fill(file))]);
const fileCount = ctrl.getAttachments().length;
ctrl.startNewChat();
ctrl.restoreUndo();
const undoCount = ctrl.getAttachments().length;
ctrl.clearAttachments();
const reading = ctrl.addAttachments([file]);
ctrl.startNewChat();
await reading;
const lateCount = ctrl.getAttachments().length;

print(JSON.stringify({{
  tableClass: tableWrap?.className,
  tableScrollX: tableWrap?.dataset?.scrollX,
  tableText: tableWrap?.textDump(),
  codeHeadText: codeBlock?.children?.[0]?.textDump(),
  usageCtx,
  exportedMd,
  queuedOk,
  queuedSnap,
  overwritten, clobbered, preservedDraft, fileCount, undoCount, lateCount,
  sentPrompts,
  turnCount,
  editLastOk,
  editingIdx,
  draftDuringEditLast,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["tableClass"], "md-table-wrap")
        self.assertEqual(res["tableScrollX"], "true")
        self.assertIn("Qwen4", res["tableText"])
        self.assertIn("41.2", res["tableText"])
        self.assertIn("Save", res["codeHeadText"])
        self.assertIn("Copy", res["codeHeadText"])
        self.assertIn("15.4K / 256K prompt", res["usageCtx"])
        self.assertIn("13,200 cached · 86%", res["usageCtx"])
        self.assertIn("22.0 tok/s", res["usageCtx"])
        self.assertIn("# Test chat", res["exportedMd"])
        self.assertIn("Attachments: doc.md", res["exportedMd"])
        self.assertTrue(res["queuedOk"])
        self.assertEqual(res["queuedSnap"], "queued follow up")
        self.assertFalse(res["overwritten"])
        self.assertFalse(res["clobbered"])
        self.assertEqual(res["preservedDraft"], "third draft")
        self.assertEqual(res["fileCount"], 8)
        self.assertEqual(res["undoCount"], 8)
        self.assertEqual(res["lateCount"], 0)
        self.assertEqual(res["sentPrompts"], ["first", "queued follow up"])
        self.assertEqual(res["turnCount"], 2)
        self.assertTrue(res["editLastOk"])
        self.assertEqual(res["editingIdx"], 1)
        self.assertEqual(res["draftDuringEditLast"], "queued follow up")

    def test_live_tab_title_transitions_across_thinking_tools_answering_and_background_ready(self):
        app_mod = (UI_DIR / "app.js").as_posix()
        script = f"""
class StubEl {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.readOnly = false;
    this.value = "";
    this.validity = {{ valid: true }};
    this.valueAsNumber = NaN;
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 400;
    this.classList = {{ add: () => {{}}, toggle: () => {{}} }};
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  get childElementCount() {{ return this.children.length; }}
  get isConnected() {{ return true; }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
    if (k === "class") this.className = String(v);
    if (k === "id") {{ this.id = String(v); byId.set(this.id, this); }}
  }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  remove() {{
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
    this.parentNode = null;
    this.removed = true;
  }}
  insertBefore(node, ref) {{
    if (node instanceof StubEl) {{
      if (node.parentNode) node.remove();
      node.parentNode = this;
    }}
    const idx = this.children.indexOf(ref);
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
  }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  close() {{ this.open = false; }}
  showModal() {{ this.open = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof StubEl && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#")) return byId.get(sel.slice(1)) || null;
    for (const c of this.children) {{
      if (c instanceof StubEl) {{
        if (sel.startsWith(".") && c.className.split(" ").includes(sel.slice(1))) return c;
        const nested = c.querySelector(sel);
        if (nested) return nested;
      }}
    }}
    return null;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof StubEl) {{
        if (item.parentNode) item.remove();
        item.parentNode = this;
        this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{
    for (const c of this.children) if (c instanceof StubEl) c.parentNode = null;
    this.children = [];
    this.append(...items);
  }}
}}

const byId = new Map();
for (const id of ["app", "topbar-root", "gate-root", "log", "composer-root", "overlays-root", "toast-root", "announcer"]) {{
  byId.set(id, new StubEl("div", id));
}}

const docListeners = {{}};
const titleHistory = [];
let rawTitle = "lamq6";

globalThis.Node = StubEl;
globalThis.HTMLElement = StubEl;
globalThis.window = {{
  location: {{ protocol: "https:", hostname: "mac.tailnet.ts.net", href: "https://mac.tailnet.ts.net/", search: "" }},
  history: {{ replaceState: () => {{}} }},
  addEventListener: () => {{}},
  removeEventListener: () => {{}},
}};
globalThis.document = {{
  documentElement: new StubEl("html"),
  hidden: false,
  activeElement: null,
  get title() {{ return rawTitle; }},
  set title(v) {{
    rawTitle = String(v);
    if (titleHistory[titleHistory.length - 1] !== rawTitle) titleHistory.push(rawTitle);
  }},
  getElementById: (id) => byId.get(id) || null,
  querySelector: () => null,
  createElement: (tag) => new StubEl(tag),
  createElementNS: (_ns, tag) => new StubEl(tag),
  createTextNode: (t) => String(t),
  createDocumentFragment: () => new StubEl("#fragment"),
  addEventListener: (t, fn) => {{ (docListeners[t] ||= []).push(fn); }},
  removeEventListener: () => {{}},
}};
globalThis.AbortController = class {{
  constructor() {{ this.signal = {{ aborted: false }}; }}
  abort() {{ this.signal.aborted = true; }}
}};
globalThis.sessionStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.localStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};
globalThis.setTimeout = () => 1;
globalThis.clearTimeout = () => {{}};
globalThis.queueMicrotask = (fn) => fn();
globalThis.performance = {{ now: () => 1000 }};
globalThis.requestAnimationFrame = (fn) => {{ fn(); return 1; }};
globalThis.cancelAnimationFrame = () => {{}};
globalThis.TextDecoder = class {{ decode(v) {{ return v; }} }};

const streamQueue = [];
let streamWaiter = null;
function pushFrame(text) {{
  if (streamWaiter) {{
    const resolve = streamWaiter;
    streamWaiter = null;
    resolve({{ value: text, done: false }});
  }} else {{
    streamQueue.push(text);
  }}
}}

globalThis.fetch = async (path, init = {{}}) => {{
  const method = init.method || "GET";
  if (path.startsWith("/v1/runs/run_title/events")) {{
    return {{
      ok: true,
      status: 200,
      headers: {{ get: () => "text/event-stream" }},
      body: {{
        getReader: () => ({{
          read: () => {{
            if (streamQueue.length) return Promise.resolve({{ value: streamQueue.shift(), done: false }});
            return new Promise((resolve) => {{ streamWaiter = resolve; }});
          }},
          cancel: async () => {{}},
        }}),
      }},
    }};
  }}
  let payload;
  if (path === "/v1/status") {{
    payload = {{ status: "ready", phase: "ready", model: "Qwen4-14.0GB", model_id: "Qwen4-14.0GB", management_enabled: true }};
  }} else if (path === "/v1/models") {{
    payload = {{ data: [{{ id: "Qwen4-14.0GB", context_length: 262144 }}] }};
  }} else if (path === "/v1/tools") {{
    payload = {{ object: "list", web_search_ready: true, tools: [], openai_tools: [] }};
  }} else if (path === "/v1/settings") {{
    payload = {{ management_enabled: true, capacity: 100, reasoning_effort: "high", available_reasoning_efforts: ["off", "low", "high", "xhigh"] }};
  }} else if (path === "/v1/integrations") {{
    payload = {{ mail: {{ enabled: false }}, folders: {{ enabled: false, folders: [] }} }};
  }} else if (path.startsWith("/v1/conversations?")) {{
    payload = {{ object: "list", data: [], total: 0 }};
  }} else if (path === "/v1/conversations" && method === "POST") {{
    payload = {{ id: "c_title", title: "Turramurra pizza", updated_at: 1750000000, messages: [], has_active_run: false }};
  }} else if (path === "/v1/conversations/c_title/runs" && method === "POST") {{
    payload = {{ run_id: "run_title", conversation_id: "c_title", status: "running", seq: 0, round: 0, prompt: "Best pizza?", answer: "", reasoning: "", final_reasoning: "", steps: [] }};
  }} else if (path === "/v1/conversations/c_title") {{
    payload = {{ id: "c_title", title: "Turramurra pizza", updated_at: 1750000001, messages: [], has_active_run: false }};
  }} else {{
    payload = {{}};
  }}
  return {{
    ok: true,
    status: 200,
    headers: {{ get: () => "application/json" }},
    json: async () => payload,
  }};
}};

await import("{app_mod}");
for (let i = 0; i < 20; i++) await Promise.resolve();

const inputEl = byId.get("input");
inputEl.value = "Best pizza?";
for (const fn of (inputEl.listeners.input || [])) fn({{ target: inputEl }});
const formEl = byId.get("form");
for (const fn of (formEl.listeners.submit || [])) fn({{ preventDefault() {{}} }});
for (let i = 0; i < 16; i++) await Promise.resolve();

// Round 0 reasoning delta -> ● Thinking · lamq6
pushFrame('id: 1\\nevent: delta\\ndata: {{"round":0,"channel":"reasoning","text":"Checking local ratings"}}\\n\\n');
for (let i = 0; i < 8; i++) await Promise.resolve();
const titleWhileThinking = document.title;

// Tool start -> ● Searching · lamq6
pushFrame(`id: 2\\nevent: tool_start\\ndata: ${{JSON.stringify({{ step_index: 0, call_id: "tc_1", name: "web_search", arguments: '{{"query":"pizza"}}' }})}}\\n\\n`);
for (let i = 0; i < 8; i++) await Promise.resolve();
const titleWhileSearching = document.title;

// Tool finish + Round 1 reasoning -> ● Thinking · lamq6
pushFrame('id: 3\\nevent: tool_result\\ndata: {{"step_index":0,"call_id":"tc_1","name":"web_search","ok":true,"content":"[]"}}\\n\\n');
pushFrame('id: 4\\nevent: delta\\ndata: {{"round":1,"channel":"reasoning","text":"Comparing results"}}\\n\\n');
for (let i = 0; i < 8; i++) await Promise.resolve();
const titleWhileThinkingAgain = document.title;

// First content delta -> ● Working · lamq6
pushFrame('id: 5\\nevent: delta\\ndata: {{"round":1,"channel":"content","text":"Farina Pizzeria is top rated."}}\\n\\n');
for (let i = 0; i < 8; i++) await Promise.resolve();
const titleWhileAnswering = document.title;

// Settle while backgrounded -> ✓ Ready · lamq6, then visibilitychange -> Turramurra pizza · lamq6
document.hidden = true;
pushFrame('id: 6\\nevent: done\\ndata: {{"run_id":"run_title","status":"completed","finish_reason":"stop"}}\\n\\n');
for (let i = 0; i < 12; i++) await Promise.resolve();
const titleWhenBackgroundReady = document.title;

document.hidden = false;
for (const fn of (docListeners.visibilitychange || [])) fn();
for (let i = 0; i < 8; i++) await Promise.resolve();
const titleAfterVisible = document.title;

print(JSON.stringify({{
  titleWhileThinking,
  titleWhileSearching,
  titleWhileThinkingAgain,
  titleWhileAnswering,
  titleWhenBackgroundReady,
  titleAfterVisible,
  titleHistory,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["titleWhileThinking"], "● Thinking · lamq6")
        self.assertEqual(res["titleWhileSearching"], "● Searching · lamq6")
        self.assertEqual(res["titleWhileThinkingAgain"], "● Thinking · lamq6")
        self.assertEqual(res["titleWhileAnswering"], "● Working · lamq6")
        self.assertEqual(res["titleWhenBackgroundReady"], "✓ Ready · lamq6")
        self.assertEqual(res["titleAfterVisible"], "Turramurra pizza · lamq6")

    def test_markdown_gfm_links_formatting_blockquotes_tasks_and_xss(self):
        md_mod = (UI_DIR / "lib" / "markdown.js").as_posix()
        script = f"""
class FakeNode {{
  constructor(tag, text = null) {{
    this.localName = tag ? tag.toLowerCase() : null;
    this.tagName = tag;
    this.text = text;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.checked = false;
    this.disabled = false;
    this.classList = {{
      contains: (c) => this.className.split(/\\s+/).includes(c),
      add: (...cs) => {{
        const cur = new Set(this.className ? this.className.split(/\\s+/) : []);
        for (const c of cs) if (c) cur.add(c);
        this.className = Array.from(cur).join(" ");
      }},
    }};
  }}
  get childNodes() {{ return this.children; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener() {{}}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof FakeNode) {{
        if (item.localName === "#fragment") this.children.push(...item.children);
        else this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(new FakeNode("#text", String(item)));
      }}
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  findAll(tag, out = []) {{
    if (this.localName === tag) out.push(this);
    for (const c of this.children) if (c instanceof FakeNode) c.findAll(tag, out);
    return out;
  }}
  textDump() {{
    if (this.localName === "#text") return this.text || "";
    return this.children.map((c) => (c instanceof FakeNode ? c.textDump() : String(c))).join("");
  }}
  hasStyleAttr() {{
    if ("style" in this.attrs) return true;
    return this.children.some((c) => c instanceof FakeNode && c.hasStyleAttr());
  }}
}}

globalThis.Node = FakeNode;
globalThis.document = {{
  createElement: (tag) => new FakeNode(tag),
  createElementNS: (_ns, tag) => new FakeNode(tag),
  createTextNode: (t) => new FakeNode("#text", String(t)),
  createDocumentFragment: () => new FakeNode("#fragment"),
  getElementById: () => null,
}};

import {{ renderReply }} from "{md_mod}";

function render(md) {{
  const el = new FakeNode("div");
  renderReply(el, md);
  return el;
}}

// 1. Links (balanced parens, title, inline formatting in label, mailto, http, XSS blocking)
const linksRoot = render([
  '[Source: Ku-ring-gai Living](https://www.kuringgailiving.com.au/events)',
  '[Wiki](https://en.wikipedia.org/wiki/Foo_(bar) "Foo article")',
  '[Deep](https://en.wikipedia.org/wiki/A_(b_(c)))',
  '[**Bold** *italic* `code`](https://example.com/fmt)',
  '[Mail](mailto:team@example.com?subject=Hi)',
  '[Local](http://localhost:8080/chat)',
].join("\\n\\n"));

const renderedLinks = linksRoot.findAll("a").map((a) => ({{
  href: a.attrs.href,
  target: a.attrs.target,
  rel: a.attrs.rel,
  title: a.attrs.title || null,
  text: a.textDump(),
  childTags: a.children.map((c) => c.localName),
}}));

const xssRoot = render([
  '[js1](javascript:alert(1))',
  '[js2](JAVASCRIPT:alert(1))',
  '[data1](data:text/html,<script>alert(1)</script>)',
  '[vbs1](vbscript:msgbox(1))',
  "[sneaky](javascript:alert('https://example.com'))",
  '<javascript:alert(1)>',
  '[title-attr](https://example.com/safe "x\\\\" onclick=\\\\"alert(1)")',
].join("\\n\\n"));
const xssLinks = xssRoot.findAll("a").map((a) => ({{
  href: a.attrs.href,
  attrs: Object.keys(a.attrs).sort(),
  title: a.attrs.title || null,
}}));

// 2. Angle autolinks & bare URLs (smart punctuation + balanced parens + ignored in code spans)
const autoRoot = render([
  'Angle <https://example.com/angle> and <mailto:hello@example.com>.',
  'Bare https://example.com/end., (see https://en.wikipedia.org/wiki/Foo_(bar)), and http://example.org/q?a=1!',
  'Wrapped **https://example.com/bold** and _https://example.com/foo_bar_ and ~~https://example.com/del~~.',
  'In code: `https://ignored.example.com` and `[ignored](https://ignored.example.com)`.',
].join("\\n\\n"));
const autoLinks = autoRoot.findAll("a").map((a) => ({{
  href: a.attrs.href,
  text: a.textDump(),
  target: a.attrs.target,
  rel: a.attrs.rel,
}}));
const autoParagraphs = autoRoot.children.map((p) => p.textDump());

// 3. Emphasis, bold-italic, snake_case guard, strikethrough, escapes
const fmtRoot = render([
  '***bold italic***, **bold**, __also bold__, *italic*, _also italic_, ~~struck~~.',
  'Nested **bold with *italic*** and ***bold** and italic* and ***italic* and bold**.',
  'Keep snake_case_names, foo_bar_baz, my_var_1, foo__bar__baz, 2 * 3 * 4, and ~14 GB plain.',
  'Escaped: \\\\[not\\\\](https://example.com), \\\\*a\\\\*, \\\\_b\\\\_, \\\\~\\\\~c\\\\~\\\\~, \\\\`d\\\\`, \\\\\\\\.',
].join("\\n\\n"));
const fmtEms = fmtRoot.findAll("em").map((n) => n.textDump());
const fmtStrongs = fmtRoot.findAll("strong").map((n) => n.textDump());
const fmtDels = fmtRoot.findAll("del").map((n) => n.textDump());
const fmtCodes = fmtRoot.findAll("code").map((n) => n.textDump());
const snakePara = fmtRoot.children[2];
const snakeHasFormat = snakePara.findAll("em").length + snakePara.findAll("strong").length + snakePara.findAll("del").length;
const escapePara = fmtRoot.children[3];
const escapeText = escapePara.textDump();
const escapeHasFormat = escapePara.findAll("em").length + escapePara.findAll("del").length + escapePara.findAll("code").length;

// 4. Blockquotes (merged consecutive lines + nested blocks)
const quoteRoot = render([
  '> First line with [link](https://example.com/q)',
  '> second line with **bold**',
  '>',
  '> - quoted item 1',
  '> - quoted item 2',
  '>',
  '> > nested quote',
  '',
  'Outside paragraph.',
].join("\\n"));
const bqs = quoteRoot.findAll("blockquote");

// 5. Task lists (checked, unchecked, uppercase X, nested, and bullet link not misparsed)
const taskRoot = render([
  '- [ ] Buy **milk**',
  '- [x] Ship [fix](https://example.com/pr)',
  '- [X] Verify docs',
  '  - [x] Nested done',
  '',
  '- [x](https://example.com/not-a-task)',
].join("\\n"));
const taskCheckboxes = taskRoot.findAll("input").map((inp) => ({{
  type: inp.attrs.type,
  checked: inp.checked,
  disabled: inp.disabled,
  ariaLabel: inp.attrs["aria-label"],
  className: inp.className,
}}));
const taskLists = taskRoot.findAll("ul").map((ul) => ul.className);
const taskItems = taskRoot.findAll("li").map((li) => ({{
  className: li.className,
  text: li.textDump(),
}}));

// 6. Safe incremental streaming fragments (unclosed fence, partial table, partial link, partial emphasis)
const streamFence = render("```py\\ndef hello():\\n    return 1");
const streamPartialTable = render("| Model | Tok/s |\\n| --- |");
const streamReadyTable = render("| Model | Tok/s |\\n| --- | ---: |\\n| Qwen4 | 41.2");
const streamPartialLink = render("See [Source: Ku-ring-gai](https://example.com/in-prog");
const streamPartialFormats = render("**unclosed *italic ~~strike `code\\n> ");

print(JSON.stringify({{
  renderedLinks,
  xssLinks,
  xssText: xssRoot.textDump(),
  autoLinks,
  autoParagraphs,
  autoStrongCount: autoRoot.findAll("strong").length,
  autoEmCount: autoRoot.findAll("em").length,
  autoDelCount: autoRoot.findAll("del").length,
  fmtEms,
  fmtStrongs,
  fmtDels,
  fmtCodes,
  snakeHasFormat,
  snakeText: snakePara.textDump(),
  escapeText,
  escapeHasFormat,
  quoteTopTags: quoteRoot.children.map((c) => c.localName),
  quoteCount: bqs.length,
  outerQuoteChildTags: bqs[0]?.children.map((c) => c.localName),
  outerQuoteLinks: bqs[0]?.findAll("a").length,
  innerQuoteText: bqs[1]?.textDump(),
  taskCheckboxes,
  taskLists,
  taskItems,
  taskHasStyle: taskRoot.hasStyleAttr(),
  streamFenceTags: streamFence.children.map((c) => c.localName),
  streamPartialTableTags: streamPartialTable.children.map((c) => c.localName),
  streamReadyTableTags: streamReadyTable.children.map((c) => c.localName),
  streamPartialLinkAnchors: streamPartialLink.findAll("a").length,
  streamPartialLinkText: streamPartialLink.textDump(),
  streamPartialFormatsOk: streamPartialFormats.children.length >= 1,
}}));
"""
        res = self._run_jsc_module(script)

        # Links
        self.assertEqual(len(res["renderedLinks"]), 6)
        self.assertEqual(res["renderedLinks"][0]["href"], "https://www.kuringgailiving.com.au/events")
        self.assertEqual(res["renderedLinks"][0]["text"], "Source: Ku-ring-gai Living")
        self.assertEqual(res["renderedLinks"][0]["target"], "_blank")
        self.assertEqual(res["renderedLinks"][0]["rel"], "noopener noreferrer")
        self.assertEqual(res["renderedLinks"][1]["href"], "https://en.wikipedia.org/wiki/Foo_(bar)")
        self.assertEqual(res["renderedLinks"][1]["title"], "Foo article")
        self.assertEqual(res["renderedLinks"][2]["href"], "https://en.wikipedia.org/wiki/A_(b_(c))")
        self.assertEqual(res["renderedLinks"][3]["href"], "https://example.com/fmt")
        self.assertEqual(res["renderedLinks"][3]["childTags"], ["strong", "#text", "em", "#text", "code"])
        self.assertEqual(res["renderedLinks"][4]["href"], "mailto:team@example.com?subject=Hi")
        self.assertEqual(res["renderedLinks"][5]["href"], "http://localhost:8080/chat")

        # XSS safety: only the safe https link renders; javascript:/data:/vbscript: stay plain text
        self.assertEqual(len(res["xssLinks"]), 1)
        self.assertEqual(res["xssLinks"][0]["href"], "https://example.com/safe")
        self.assertEqual(res["xssLinks"][0]["attrs"], ["href", "rel", "target", "title"])
        self.assertEqual(res["xssLinks"][0]["title"], 'x" onclick="alert(1)')
        self.assertIn("javascript:alert(1)", res["xssText"])
        self.assertIn("data:text/html", res["xssText"])
        self.assertIn("vbscript:msgbox(1)", res["xssText"])

        # Angle autolinks & bare URLs (code spans excluded)
        self.assertEqual(
            [a["href"] for a in res["autoLinks"]],
            [
                "https://example.com/angle",
                "mailto:hello@example.com",
                "https://example.com/end",
                "https://en.wikipedia.org/wiki/Foo_(bar)",
                "http://example.org/q?a=1",
                "https://example.com/bold",
                "https://example.com/foo_bar",
                "https://example.com/del",
            ],
        )
        self.assertTrue(all(a["target"] == "_blank" and a["rel"] == "noopener noreferrer" for a in res["autoLinks"]))
        self.assertEqual(res["autoStrongCount"], 1)
        self.assertEqual(res["autoEmCount"], 1)
        self.assertEqual(res["autoDelCount"], 1)
        self.assertIn("https://ignored.example.com", res["autoParagraphs"][3])

        # Emphasis, snake_case guard, strikethrough, escapes
        self.assertIn("bold italic", res["fmtEms"])
        self.assertIn("bold italic", res["fmtStrongs"])
        self.assertIn("bold", res["fmtStrongs"])
        self.assertIn("also bold", res["fmtStrongs"])
        self.assertIn("italic", res["fmtEms"])
        self.assertIn("also italic", res["fmtEms"])
        self.assertIn("bold with italic", res["fmtStrongs"])
        self.assertIn("bold and italic", res["fmtEms"])
        self.assertIn("italic and bold", res["fmtStrongs"])
        self.assertEqual(res["fmtDels"], ["struck"])
        self.assertEqual(res["snakeHasFormat"], 0)
        self.assertIn("snake_case_names", res["snakeText"])
        self.assertIn("~14 GB", res["snakeText"])
        self.assertEqual(res["escapeHasFormat"], 0)
        self.assertIn("*a*", res["escapeText"])
        self.assertIn("_b_", res["escapeText"])
        self.assertIn("~~c~~", res["escapeText"])
        self.assertIn("`d`", res["escapeText"])
        self.assertIn("\\.", res["escapeText"])

        # Blockquotes
        self.assertEqual(res["quoteTopTags"], ["blockquote", "p"])
        self.assertEqual(res["quoteCount"], 2)
        self.assertEqual(res["outerQuoteChildTags"], ["p", "ul", "blockquote"])
        self.assertEqual(res["outerQuoteLinks"], 1)
        self.assertEqual(res["innerQuoteText"], "nested quote")

        # Task lists
        self.assertFalse(res["taskHasStyle"])
        self.assertEqual(len(res["taskCheckboxes"]), 4)
        self.assertEqual([c["checked"] for c in res["taskCheckboxes"]], [False, True, True, True])
        self.assertTrue(all(c["disabled"] and c["type"] == "checkbox" for c in res["taskCheckboxes"]))
        self.assertEqual(res["taskCheckboxes"][0]["ariaLabel"], "Not completed")
        self.assertEqual(res["taskCheckboxes"][1]["ariaLabel"], "Completed")
        self.assertEqual(res["taskItems"][-1]["className"], "")
        self.assertEqual(res["taskItems"][-1]["text"], "x")

        # Safe incremental streaming fragments
        self.assertEqual(res["streamFenceTags"], ["figure"])
        self.assertEqual(res["streamPartialTableTags"], ["p"])
        self.assertEqual(res["streamReadyTableTags"], ["div"])
        self.assertEqual(res["streamPartialLinkAnchors"], 0)
        self.assertIn("https://example.com/in-prog", res["streamPartialLinkText"])
        self.assertTrue(res["streamPartialFormatsOk"])

    def test_chat_view_live_streaming_markdown_memoization_and_cleanup(self):
        chat_view_mod = (UI_DIR / "views" / "chat_view.js").as_posix()
        script = f"""
const timers = new Map();
let timerSeq = 0;

class El {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.isConnected = true;
    this.scrollTop = 0;
    this.scrollHeight = 800;
    this.clientHeight = 200;
    this.replaceCount = 0;
    this.classList = {{
      contains: (c) => this.className.split(/\\s+/).includes(c),
      add: (...cs) => {{
        const cur = new Set(this.className ? this.className.split(/\\s+/) : []);
        for (const c of cs) if (c) cur.add(c);
        this.className = Array.from(cur).join(" ");
      }},
      toggle: (c, force) => {{
        const cur = new Set(this.className ? this.className.split(/\\s+/) : []);
        const want = force === undefined ? !cur.has(c) : Boolean(force);
        if (want) cur.add(c);
        else cur.delete(c);
        this.className = Array.from(cur).join(" ");
      }},
    }};
  }}
  get childNodes() {{ return this.children; }}
  get firstElementChild() {{ return this.children.find((c) => c instanceof El) || null; }}
  get textContent() {{ return this.textDump(); }}
  set textContent(val) {{ this.children = val ? [String(val)] : []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  remove() {{ this.isConnected = false; }}
  focus() {{}}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) {{
        if (item.localName === "#frag") this.children.push(...item.children);
        else this.children.push(item);
      }} else if (item !== null && item !== undefined) {{
        this.children.push(String(item));
      }}
    }}
  }}
  replaceChildren(...items) {{
    this.replaceCount++;
    this.children = [];
    this.append(...items);
  }}
  findAll(pred, out = []) {{
    if (pred(this)) out.push(this);
    for (const c of this.children) if (c instanceof El) c.findAll(pred, out);
    return out;
  }}
  textDump() {{
    return this.children.map((c) => (c instanceof El ? c.textDump() : String(c))).join("");
  }}
}}

globalThis.Node = El;
globalThis.navigator = {{
  clipboard: {{ writeText: async () => {{}} }},
}};
globalThis.document = {{
  hidden: false,
  getElementById: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  createDocumentFragment: () => new El("#frag"),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.window = {{
  matchMedia: () => ({{ matches: false }}),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.setTimeout = (fn) => {{
  const id = ++timerSeq;
  timers.set(id, fn);
  return id;
}};
globalThis.clearTimeout = (id) => {{
  timers.delete(id);
}};

import {{ createChatView }} from "{chat_view_mod}";

const logEl = new El("main", "log");
const chatView = createChatView(logEl, {{
  onStartFreshWithDraft: () => {{}},
  onOpenBudget: () => {{}},
}});

const turn = {{
  prompt: "What is on in Ku-ring-gai?",
  answer: "",
  reasoning: "",
  finalReasoning: "",
  steps: [],
  state: "waiting",
  error: "",
  usage: "",
}};

const view = chatView.appendTurn(turn, false, 0);
const initialHidden = view.body.hidden;
const initialReplaces = view.body.replaceCount;

// 1. Mid-stream partial link while waiting: renders live without crashing or link flicker.
turn.answer = "Check [Source: Ku-ring-gai Living](https://example.com/lo";
chatView.paintProgress(turn, view);
const partialRichClass = view.body.classList.contains("rich-reply");
const partialAnchors = view.body.findAll((n) => n.localName === "a").length;
const replacesAfterPartial = view.body.replaceCount;

// 2. Complete link, formatting, blockquote, task list, and code block WHILE state === "waiting"!
turn.answer = [
  "Check [Source: Ku-ring-gai Living](https://example.com/news) with **bold**, _italic_, and snake_case_names.",
  "",
  "> Live quoted line",
  "",
  "- [x] Live checked task",
  "",
  "```py",
  "print(42)",
  "```",
].join("\\n");
chatView.paintProgress(turn, view);
const waitingAnchors = view.body.findAll((n) => n.localName === "a").map((a) => ({{
  href: a.attrs.href,
  text: a.textDump(),
  target: a.attrs.target,
  rel: a.attrs.rel,
}}));
const waitingStrongs = view.body.findAll((n) => n.localName === "strong").map((n) => n.textDump());
const waitingEms = view.body.findAll((n) => n.localName === "em").map((n) => n.textDump());
const waitingBlockquotes = view.body.findAll((n) => n.localName === "blockquote").length;
const waitingCheckboxes = view.body.findAll((n) => n.localName === "input").length;
const replacesAfterStreaming = view.body.replaceCount;

// 3. Memoization: repeated paintProgress with identical answer does NOT re-render body.
turn.reasoning = "Updating reasoning only";
chatView.paintProgress(turn, view);
const replacesAfterNoopProgress = view.body.replaceCount;

// Click Copy on streamed code block -> creates reset timer.
const copyBtn1 = view.body.findAll((n) => n.classList.contains("code-copy"))[0];
for (const fn of (copyBtn1.listeners.click || [])) fn();
for (let i = 0; i < 4; i++) await Promise.resolve();
const timersAfterCopy1 = timers.size;

// 4. Streaming update cleans up previous clearCodeFeedback timer before re-rendering.
turn.answer += "\\n\\nTail paragraph.";
chatView.paintProgress(turn, view);
const timersAfterStreamUpdate = timers.size;
const replacesBeforeSettle = view.body.replaceCount;

// 5. Memoization across paintProgress -> paintSettled with identical answer: ZERO redundant re-render!
turn.state = "complete";
chatView.paintSettled(turn, view, true);
const replacesAfterSettle = view.body.replaceCount;

// 6. Scroll-follow stability: follows when near bottom, stays put when user scrolled up.
logEl.scrollTop = 600;
logEl.scrollHeight = 800;
logEl.clientHeight = 200;
chatView.updateScroll(() => {{
  logEl.scrollHeight = 920;
}});
const scrollAfterFollow = logEl.scrollTop;

logEl.scrollTop = 120;
chatView.updateScroll(() => {{
  logEl.scrollHeight = 1040;
}});
const scrollWhenScrolledUp = logEl.scrollTop;

// 7. Turn disposal clears active code feedback timer.
const copyBtn2 = view.body.findAll((n) => n.classList.contains("code-copy"))[0];
for (const fn of (copyBtn2.listeners.click || [])) fn();
for (let i = 0; i < 4; i++) await Promise.resolve();
const timersAfterCopy2 = timers.size;
chatView.removeTurnView(view);
const timersAfterDispose = timers.size;

print(JSON.stringify({{
  initialHidden,
  initialReplaces,
  partialRichClass,
  partialAnchors,
  replacesAfterPartial,
  waitingAnchors,
  waitingStrongs,
  waitingEms,
  waitingBlockquotes,
  waitingCheckboxes,
  replacesAfterStreaming,
  replacesAfterNoopProgress,
  timersAfterCopy1,
  timersAfterStreamUpdate,
  replacesBeforeSettle,
  replacesAfterSettle,
  scrollAfterFollow,
  scrollWhenScrolledUp,
  timersAfterCopy2,
  timersAfterDispose,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertTrue(res["initialHidden"])
        self.assertEqual(res["initialReplaces"], 0)
        self.assertTrue(res["partialRichClass"])
        self.assertEqual(res["partialAnchors"], 0)
        self.assertEqual(res["replacesAfterPartial"], 1)
        self.assertEqual(
            res["waitingAnchors"],
            [{
                "href": "https://example.com/news",
                "text": "Source: Ku-ring-gai Living",
                "target": "_blank",
                "rel": "noopener noreferrer",
            }],
        )
        self.assertEqual(res["waitingStrongs"], ["bold"])
        self.assertEqual(res["waitingEms"], ["italic"])
        self.assertEqual(res["waitingBlockquotes"], 1)
        self.assertEqual(res["waitingCheckboxes"], 1)
        self.assertEqual(res["replacesAfterStreaming"], 2)
        self.assertEqual(res["replacesAfterNoopProgress"], 2)
        self.assertEqual(res["timersAfterCopy1"], 1)
        self.assertEqual(res["timersAfterStreamUpdate"], 0)
        self.assertEqual(res["replacesBeforeSettle"], 3)
        self.assertEqual(res["replacesAfterSettle"], 3)
        self.assertEqual(res["scrollAfterFollow"], 920)
        self.assertEqual(res["scrollWhenScrolledUp"], 120)
        self.assertEqual(res["timersAfterCopy2"], 1)
        self.assertEqual(res["timersAfterDispose"], 0)

    def test_phone_photos_picker_lfm3_label_and_web_quota_ui(self) -> None:
        """Phone touch attach button uses `image/*` for iOS Photos picker, LFM3 formats cleanly, and Web quota updates."""
        fmt_mod = (UI_DIR / "lib" / "format.js").as_posix()
        composer_mod = (UI_DIR / "views" / "composer.js").as_posix()
        settings_mod = (UI_DIR / "views" / "settings_drawer.js").as_posix()
        script = f"""
class El {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this.accept = "";
    this.validity = {{ valid: true }};
    this.isConnected = true;
    this.classList = {{
      toggle: (cls, force) => {{
        const parts = new Set(this.className.split(" ").filter(Boolean));
        const want = force === undefined ? !parts.has(cls) : Boolean(force);
        if (want) parts.add(cls); else parts.delete(cls);
        this.className = [...parts].join(" ");
      }},
      contains: (cls) => this.className.split(" ").includes(cls),
    }};
  }}
  get firstElementChild() {{ return this.children.find((c) => c instanceof El) || null; }}
  get lastElementChild() {{ return [...this.children].reverse().find((c) => c instanceof El) || null; }}
  get textContent() {{ return this.textDump(); }}
  set textContent(v) {{ this.children = v ? [String(v)] : []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "id") this.id = String(v); if (k === "class") this.className = String(v); if (k === "accept") this.accept = String(v); }}
  getAttribute(k) {{ return k === "accept" ? (this.accept || this.attrs[k] || null) : (this.attrs[k] ?? null); }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  removeEventListener() {{}}
  focus() {{}}
  remove() {{ this.removed = true; }}
  contains(t) {{ return t === this || this.children.some((c) => c instanceof El && c.contains(t)); }}
  querySelector(sel) {{
    if (sel.startsWith("#") && this.id === sel.slice(1)) return this;
    if (sel.startsWith(".") && this.className.split(" ").includes(sel.slice(1))) return this;
    for (const c of this.children) {{
      if (c instanceof El) {{
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }}
    }}
    return null;
  }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(String(item));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  textDump() {{
    const parts = [];
    for (const c of this.children) parts.push(c instanceof El ? c.textDump() : String(c));
    return parts.filter(Boolean).join(" ");
  }}
}}

let coarse = true;
globalThis.Node = El;
globalThis.HTMLElement = El;
globalThis.document = {{
  activeElement: null,
  getElementById: () => null,
  querySelector: () => null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.window = {{
  matchMedia: (q) => ({{
    matches: q.includes("pointer: coarse") ? coarse : false,
    media: q,
    addEventListener() {{}},
    removeEventListener() {{}},
  }}),
  addEventListener() {{}},
  removeEventListener() {{}},
}};
globalThis.queueMicrotask = (fn) => fn();

import {{ shortModelName }} from "{fmt_mod}";
import {{ createComposer }} from "{composer_mod}";
import {{ createSettingsDrawer }} from "{settings_mod}";

const click = (el) => {{ for (const fn of (el?.listeners?.click || [])) fn({{ target: el, preventDefault() {{}} }}); }};
const fireInput = (el) => {{ for (const fn of (el?.listeners?.input || [])) fn({{ target: el }}); }};

// 1. Short model label formatting for LFM3.
const labels = {{
  lfm3: shortModelName("LFM3-1.7B-MLX-8bit"),
}};

// 2. Coarse pointer (iPhone Safari) forces accept="image/*" for native Photos picker.
const composerRoot = new El("div");
const comp = createComposer(composerRoot, {{
  onSubmit() {{}},
  onInput() {{}},
  onStop() {{}},
  onReadReply() {{}},
  onStartFreshWithDraft() {{}},
  onOpenModels() {{}},
  onEffortChange() {{}},
  onToggleTools() {{}},
  onAttachFiles() {{}},
}});
const baseCtrl = {{
  connection: "ready",
  identity: {{ model: "LFM3-1.7B-MLX-8bit" }},
  managementAvailable: true,
  availableEfforts: ["off", "high"],
  activeEffort: "off",
  serverDefaultEffort: "off",
  toolsAvailable: false,
  toolsInfo: null,
  toolsEnabled: false,
  isStreaming: false,
  concealed: false,
  showReadReply: false,
}};
comp.renderControls({{ ...baseCtrl, status: {{ phase: "ready", model_id: "LFM3-1.7B-MLX-8bit", vision_supported: false }}, visionSupported: false }});
const phoneAcceptNonVision = comp.fileInput.accept;
const phoneAriaLabel = comp.attachBtn.attrs["aria-label"];

// Desktop (pointer: fine) preserves text-only / all accept switching.
coarse = false;
comp.renderControls({{ ...baseCtrl, status: {{ phase: "ready", model_id: "LFM3-1.7B-MLX-8bit", vision_supported: false }}, visionSupported: false }});
const desktopAcceptNonVision = comp.fileInput.accept;
comp.renderControls({{ ...baseCtrl, status: {{ phase: "ready", model_id: "Qwen4-11.8GB", vision_supported: true }}, visionSupported: true }});
const desktopAcceptVision = comp.fileInput.accept;

// 3. Settings -> Integrations -> Web monthly Brave search quota card & Save/Reset.
const patched = [];
const settings = createSettingsDrawer({{
  initialPrefs: {{ theme: "system", maxTokens: "", systemPrompt: "" }},
  confirmDialog: {{ confirm: async () => true }},
  onPatchSettings: async () => true,
  onClearCache: async () => {{}},
  onPatchIntegrations: async (p) => {{ patched.push(p); return true; }},
  onTestIntegration: async () => ({{ ok: true, message: "OK" }}),
  onPrefsChange() {{}},
  onClose() {{}},
}});
settings.open({{ immediate: true }});
settings.render({{
  connection: "ready",
  identity: {{ model: "LFM3-1.7B-MLX-8bit" }},
  modelContext: 262144,
  turnCount: 0,
  managementAvailable: true,
  integrationsAvailable: true,
  toolsAvailable: true,
  availableConnectors: ["web"],
  toolsInfo: {{
    web_search_ready: true,
    tools: [{{ name: "web_search", available: true, backend: "bxs_cli" }}],
  }},
  integrations: {{
    web: {{
      available: true,
      backend: "bxs_cli",
      quota: {{
        month: "2026-12",
        used: 42,
        limit: 1000,
        remaining: 958,
        monthly_limit: 1000,
        source: "tracked",
        reset_at: 1798761600,
      }},
    }},
    mail: {{ enabled: false, available: false, host: "127.0.0.1", port: 1143, tls: "starttls", username: "", has_password: false }},
    folders: {{ enabled: false, available: false, folders: [] }},
  }},
  status: {{ phase: "ready", management_enabled: true }},
  settings: {{
    management_enabled: true,
    model_defaults: {{ family: "lfm3", sampling: {{ temp: 0.1, top_p: 1.0, top_k: 0, min_p: 0 }} }},
    sampling: {{ effective: {{}}, overrides: {{}}, model_defaults: {{}} }},
  }},
}});

const fullText = settings.el.textDump();
const usedInput = settings.el.querySelector("#webQuotaUsed");
const limitInput = settings.el.querySelector("#webQuotaLimit");
usedInput.value = "120";
fireInput(usedInput);
limitInput.value = "2000";
fireInput(limitInput);

click(settings.el.querySelector("#saveWebQuotaBtn"));
for (let i = 0; i < 6; i++) await Promise.resolve();
click(settings.el.querySelector("#resetWebQuotaBtn"));
for (let i = 0; i < 6; i++) await Promise.resolve();

settings.destroy();
comp.destroy();

print(JSON.stringify({{
  labels,
  phoneAcceptNonVision,
  phoneAriaLabel,
  desktopAcceptNonVision,
  desktopAcceptVision,
  hasQuotaText: fullText.includes("Monthly searches") && fullText.includes("42 / 1,000") && fullText.includes("958 left"),
  hasLfm3Badge: fullText.includes("LFM3 defaults"),
  patched,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["labels"], {"lfm3": "LFM3 1.7B"})
        self.assertEqual(res["phoneAcceptNonVision"], "image/*")
        self.assertEqual(res["phoneAriaLabel"], "Attach photos")
        self.assertNotIn("image/*", res["desktopAcceptNonVision"])
        self.assertIn("image/*", res["desktopAcceptVision"])
        self.assertIn(".md", res["desktopAcceptVision"])
        self.assertTrue(res["hasQuotaText"])
        self.assertTrue(res["hasLfm3Badge"])
        self.assertEqual(
            res["patched"],
            [
                {"web": {"used": 120, "monthly_limit": 2000}},
                {"web": {"reset": True}},
            ],
        )

    def test_auth_gate_hidden_when_unloaded_on_managed_server(self) -> None:
        """Unloaded state on a managed server does not cover the chat with a floating banner."""
        gate_mod = (UI_DIR / "views" / "auth_gate.js").as_posix()
        script = f"""
class El {{
  constructor(tag, id = "") {{
    this.localName = tag ? tag.toLowerCase() : "";
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.attrs = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
  }}
  get textContent() {{ return this.textDump(); }}
  set textContent(v) {{ this.children = v ? [String(v)] : []; }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); if (k === "id") this.id = String(v); if (k === "class") this.className = String(v); }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
  append(...items) {{
    for (const item of items) {{
      if (item instanceof El) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(String(item));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
  querySelector(sel) {{
    if (sel.startsWith("#") && this.id === sel.slice(1)) return this;
    for (const c of this.children) {{
      if (c instanceof El) {{ const h = c.querySelector(sel); if (h) return h; }}
    }}
    return null;
  }}
  textDump() {{
    const parts = [];
    for (const c of this.children) parts.push(c instanceof El ? c.textDump() : String(c));
    return parts.filter(Boolean).join(" ");
  }}
}}
globalThis.Node = El;
globalThis.HTMLElement = El;
globalThis.document = {{
  activeElement: null,
  createElement: (t) => new El(t),
  createElementNS: (_ns, t) => new El(t),
  createTextNode: (s) => String(s),
}};
import {{ createAuthGate }} from "{gate_mod}";

const root = new El("div", "gate");
const gate = createAuthGate(root, {{
  canSendKey: true,
  initialKey: "",
  onKeyInput() {{}},
  onReconnect() {{}},
  onOpenModels() {{}},
}});
gate.render({{ connection: "unloaded", gateMessage: "No model loaded.", showKeyInput: false, status: {{ phase: "unloaded" }}, managementAvailable: true }});
const hiddenWhenManagedUnloaded = root.hidden;

gate.render({{ connection: "unloaded", gateMessage: "No model loaded.", showKeyInput: false, status: {{ phase: "unloaded" }}, managementAvailable: false }});
const hiddenWhenUnmanagedUnloaded = root.hidden;

gate.render({{ connection: "error", gateMessage: "Load failed.", showKeyInput: false, status: {{ phase: "error" }}, managementAvailable: true }});
const hiddenWhenError = root.hidden;
const chooseVisibleOnError = !root.querySelector("#gateChooseModel").hidden;

gate.render({{ connection: "loading", gateMessage: "Loading…", showKeyInput: false, status: {{ phase: "loading" }}, managementAvailable: true }});
const hiddenWhenLoading = root.hidden;

print(JSON.stringify({{
  hiddenWhenManagedUnloaded,
  hiddenWhenUnmanagedUnloaded,
  hiddenWhenError,
  chooseVisibleOnError,
  hiddenWhenLoading,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertTrue(res["hiddenWhenManagedUnloaded"])
        self.assertFalse(res["hiddenWhenUnmanagedUnloaded"])
        self.assertFalse(res["hiddenWhenError"])
        self.assertTrue(res["chooseVisibleOnError"])
        self.assertFalse(res["hiddenWhenLoading"])


if __name__ == "__main__":
    unittest.main()
