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
  remove() {{ this.removed = true; }}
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
      if (item instanceof StubEl) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(String(item));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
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
  emptyHasPrism: Boolean(byId.get("empty")?.querySelector(".empty-prism")),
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
        self.assertTrue(res["emptyHasPrism"])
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
        'id: 2\\nevent: delta\\ndata: {{"round":0,"channel":"content","text":"Part 1 "}}\\n\\n',
      ]);
    }}
    if (streamCallNum === 2) {{
      return makeStream([
        'id: 3\\nevent: delta\\ndata: {{"round":0,"channel":"content","text":"Part 2."}}\\n\\n',
        'id: 4\\nevent: done\\ndata: {{"run_id":"run_100","status":"completed","finish_reason":"stop","usage":{{"prompt_tokens":10,"completion_tokens":4,"tps":40.0}}}}\\n\\n',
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
  remove() {{ this.removed = true; }}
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
      if (item instanceof StubEl) this.children.push(item);
      else if (item !== null && item !== undefined) this.children.push(String(item));
    }}
  }}
  replaceChildren(...items) {{ this.children = []; this.append(...items); }}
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


if __name__ == "__main__":
    unittest.main()
