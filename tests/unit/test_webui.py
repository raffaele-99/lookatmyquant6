"""Static, security, architecture, and JavaScriptCore unit tests for the modular Web UI."""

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


class WebUIStaticArchitectureTest(unittest.TestCase):
    def test_directory_layout_matches_package_data_globs(self):
        self.assertTrue(UI_DIR.is_dir(), "runtime_mlx/server/ui/ must exist")
        files = _all_ui_files()
        self.assertGreaterEqual(len(files), 20)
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
        # Strict CSP: zero inline scripts, zero inline style blocks, zero inline style= attributes.
        self.assertNotRegex(html, r"<style\b", "index.html must not contain inline <style>")
        self.assertNotRegex(html, r"\bstyle\s*=", "index.html must not contain inline style= attributes")
        script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.S | re.I)
        self.assertEqual(len(script_tags), 1, "index.html should load one ES module entrypoint")
        attrs, body = script_tags[0]
        self.assertIn('type="module"', attrs)
        self.assertIn('src="/ui/app.js"', attrs)
        self.assertEqual(body.strip(), "", "inline <script> body violates script-src 'self'")

        # Every /ui/... asset referenced in index.html must exist on disk.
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
        ]
        for path in _all_ui_files():
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT)
            for pattern, reason in forbidden_patterns:
                if reason.startswith("external URL"):
                    # Allow standard W3C XML namespace URI required by createElementNS / SVG.
                    cleaned = text.replace("http://www.w3.org/2000/svg", "")
                    self.assertIsNone(pattern.search(cleaned), f"{rel} contains {reason}")
                else:
                    self.assertIsNone(pattern.search(text), f"{rel} contains {reason}")

    def test_single_centralized_fetch_client(self):
        fetch_callers = []
        for path in _js_files():
            text = path.read_text(encoding="utf-8")
            if re.search(r"\bfetch\s*\(", text):
                fetch_callers.append(path.relative_to(UI_DIR).as_posix())
        self.assertEqual(fetch_callers, ["lib/api.js"], "All fetch() calls must go through lib/api.js")

    def test_es_module_imports_resolve_and_primitives_are_reused(self):
        import_re = re.compile(r"""import\s+[\s\S]*?from\s+["'](\.[^"']+)["']""")
        imported_modules: set[str] = set()
        for path in _js_files():
            text = path.read_text(encoding="utf-8")
            for rel_spec in import_re.findall(text):
                target = (path.parent / rel_spec).resolve()
                self.assertTrue(target.is_file(), f"Broken ES import {rel_spec!r} in {path.relative_to(UI_DIR)}")
                imported_modules.add(target.relative_to(UI_DIR).as_posix())

        # Every primitive module must be exported by primitives/index.js and primitives must be used across views.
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
        self.assertGreaterEqual(len(views_using_primitives), 6, "Views should compose shared UI primitives")

    def test_css_supports_light_dark_mobile_and_accessibility(self):
        tokens = (UI_DIR / "styles" / "tokens.css").read_text(encoding="utf-8")
        primitives = (UI_DIR / "styles" / "primitives.css").read_text(encoding="utf-8")
        layout = (UI_DIR / "styles" / "layout.css").read_text(encoding="utf-8")
        self.assertIn("prefers-color-scheme: dark", tokens)
        self.assertIn('data-theme="dark"', tokens)
        self.assertIn("--tap: 44px", tokens)
        self.assertIn("env(safe-area-inset-bottom)", primitives)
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
        # Every module except app.js (which boots DOM on load) must cleanly parse & link as an ES module.
        non_boot = [p for p in _js_files() if p.name != "app.js"]
        imports = "\n".join(
            f'import * as m{i} from "{p.as_posix()}";'
            for i, p in enumerate(non_boot)
        )
        exports_count = ", ".join(f"Object.keys(m{i}).length" for i in range(len(non_boot)))
        result = self._run_jsc_module(f"{imports}\nprint(JSON.stringify({{ count: [{exports_count}] }}));\n")
        self.assertEqual(len(result["count"]), len(non_boot))
        self.assertTrue(all(c > 0 for c in result["count"]))

    def test_format_and_24gb_mac_mini_ram_fit_logic(self):
        fmt_mod = (UI_DIR / "lib" / "format.js").as_posix()
        script = f"""
import {{
  assessRamFit,
  fmtBytes,
  fmtContext,
  fmtPhase,
  memoryTone,
  shortModelName,
  swapTone,
}} from "{fmt_mod}";

const GiB = 1024 ** 3;
// 24 GB Mac mini running Qwen4 14.0 GB (14 GB active, 18.5 GB total used, 5.5 GB avail, 0 swap).
const mac24 = {{
  total_bytes: 24 * GiB,
  used_bytes: Math.round(18.5 * GiB),
  available_bytes: Math.round(5.5 * GiB),
  swap_used_bytes: 0,
  pressure: "normal",
}};
// Headroom after unloading active 14.0 GB model = 5.5 + 14.0 = 19.5 GB.
const switchAvail = Math.round(19.5 * GiB);

const fit11 = assessRamFit(11.85, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "fits" }});
const fit14 = assessRamFit(14.02, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "ideal" }});
const fit18 = assessRamFit(18.57, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "tight" }});
const fit38 = assessRamFit(38.4, {{ systemMemory: mac24, switchAvailableBytes: switchAvail, hardwareFit: "too_large" }});

const swapping = {{ ...mac24, swap_used_bytes: Math.round(1.4 * GiB), pressure: "critical" }};
const idleHistoricalSwap = {{
  total_bytes: 24 * GiB,
  used_bytes: Math.round(8.6 * GiB),
  available_bytes: Math.round(15.4 * GiB),
  swap_used_bytes: Math.round(1.7 * GiB),
  pressure: "normal",
}};
const tightSwapping = {{
  total_bytes: 24 * GiB,
  used_bytes: Math.round(20.0 * GiB),
  available_bytes: Math.round(4.0 * GiB),
  swap_used_bytes: Math.round(0.6 * GiB),
  pressure: "normal",
}};
const nearFullSwapping = {{
  total_bytes: 24 * GiB,
  used_bytes: Math.round(22.0 * GiB),
  available_bytes: Math.round(2.0 * GiB),
  swap_used_bytes: Math.round(0.5 * GiB),
  pressure: "normal",
}};
const fitIdleSwapSmall = assessRamFit(3.5, {{
  systemMemory: idleHistoricalSwap,
  switchAvailableBytes: idleHistoricalSwap.available_bytes,
  hardwareFit: "ideal",
}});
const fitDownsizeUnderPressure = assessRamFit(3.5, {{
  systemMemory: {{ ...nearFullSwapping, pressure: "warning" }},
  switchAvailableBytes: Math.round(15.0 * GiB),
  hardwareFit: "fits",
}});

print(JSON.stringify({{
  fit11: fit11.level,
  fit14: fit14.level,
  fit18: fit18.level,
  fit38: fit38.level,
  fit18HasWarning: Boolean(fit18.warning),
  fitIdleSwapSmall: fitIdleSwapSmall.level,
  fitDownsizeUnderPressure: fitDownsizeUnderPressure.level,
  swapNormal: swapTone(mac24),
  swapIdleHist: swapTone(idleHistoricalSwap),
  memIdleHist: memoryTone(idleHistoricalSwap),
  swapTight: swapTone(tightSwapping),
  memTight: memoryTone(tightSwapping),
  swapNearFull: swapTone(nearFullSwapping),
  memNearFull: memoryTone(nearFullSwapping),
  swapCrit: swapTone(swapping),
  memCrit: memoryTone(swapping),
  shortQ4: shortModelName("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"),
  shortM5: shortModelName("shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"),
  ctx256k: fmtContext(262144),
  dlPhase: fmtPhase("downloading", {{ completed_bytes: 500, total_bytes: 1000 }}),
  bytesText: fmtBytes(1536 * 1024 * 1024),
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["fit11"], "comfortable")
        self.assertEqual(res["fit14"], "comfortable")
        self.assertEqual(res["fit18"], "swap_risk")
        self.assertTrue(res["fit18HasWarning"])
        self.assertEqual(res["fit38"], "swap_risk")
        self.assertEqual(res["fitIdleSwapSmall"], "comfortable")
        self.assertEqual(res["fitDownsizeUnderPressure"], "comfortable")
        self.assertEqual(res["swapNormal"], "neutral")
        self.assertEqual(res["swapIdleHist"], "neutral")
        self.assertEqual(res["memIdleHist"], "ok")
        self.assertEqual(res["swapTight"], "warn")
        self.assertEqual(res["memTight"], "warn")
        self.assertEqual(res["swapNearFull"], "danger")
        self.assertEqual(res["memNearFull"], "danger")
        self.assertEqual(res["swapCrit"], "danger")
        self.assertEqual(res["memCrit"], "danger")
        self.assertEqual(res["shortQ4"], "Qwen4 14.0GB")
        self.assertEqual(res["shortM5"], "Mistral 5 24GB")
        self.assertEqual(res["ctx256k"], "256K")
        self.assertEqual(res["dlPhase"], "Downloading 50%")
        self.assertEqual(res["bytesText"], "1.5 GB")

    def test_store_storage_auth_transport_and_api_client(self):
        store_mod = (UI_DIR / "lib" / "store.js").as_posix()
        storage_mod = (UI_DIR / "lib" / "storage.js").as_posix()
        api_mod = (UI_DIR / "lib" / "api.js").as_posix()
        script = f"""
import {{ createStore }} from "{store_mod}";
import {{ canSendAuthKey, sameIdentity }} from "{storage_mod}";
import {{ ApiError, createApiClient }} from "{api_mod}";

const s = createStore({{ a: 1, b: "x" }});
let calls = 0;
const unsub = s.subscribe(() => {{ calls++; }});
s.set({{ a: 1 }}); // no-op
s.set({{ a: 2 }}); // triggers
unsub();
s.set({{ a: 3 }}); // unsubscribed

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
    json: async () => ({{ status: "ok", capacity: 80 }}),
  }};
}};

const api = createApiClient({{ getAuthKey: () => "secret-token", canSendKey: true }});
const patched = await api.patchSettings({{ capacity: 80 }});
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
  sameId: sameIdentity({{ model: "m", auth: "a" }}, {{ model: "m", auth: "a" }}),
  diffId: sameIdentity({{ model: "m", auth: "a" }}, {{ model: "n", auth: "a" }}),
  patchedCap: patched.capacity,
  captured,
  errInfo,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["storeVal"], 3)
        self.assertEqual(res["storeCalls"], 1)
        self.assertTrue(res["httpsTailscale"])
        self.assertTrue(res["httpLoopback"])
        self.assertFalse(res["httpLanBlocked"])
        self.assertTrue(res["sameId"])
        self.assertFalse(res["diffId"])
        self.assertEqual(res["patchedCap"], 80)
        self.assertEqual(res["captured"][0]["method"], "PATCH")
        self.assertEqual(res["captured"][0]["path"], "/v1/settings")
        self.assertEqual(res["captured"][0]["headers"]["Authorization"], "Bearer secret-token")
        self.assertEqual(res["captured"][0]["mode"], "same-origin")
        self.assertEqual(res["errInfo"], {"isApiError": True, "status": 409, "type": "server_busy"})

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
  replaceChildren(...items) {{
    this.children = [];
    this.append(...items);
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
        self.assertEqual(res["rectCount"], 4)  # track + 3 segments
        self.assertEqual(res["widths"][0], 100)
        self.assertAlmostEqual(res["widths"][1], 50.0)
        self.assertEqual(res["tags"], ["h2", "p", "figure"])
        self.assertTrue(res["xssEscapedAsText"])
        self.assertFalse(res["hasInlineStyle"])

    def test_sse_stream_reader_and_history_builder(self):
        sse_mod = (UI_DIR / "lib" / "sse.js").as_posix()
        script = f"""
import {{ buildConversationHistory, completedTurnState, readSSEStream }} from "{sse_mod}";

const history = buildConversationHistory(
  [
    {{ prompt: "hi", answer: "hello", reasoning: "think", state: "complete" }},
    {{ prompt: "aborted", answer: "half", reasoning: "", state: "stopped" }},
  ],
  "Be brief.",
);

const chunks = [
  'data: {{"choices":[{{"delta":{{"content":"Hel"}}}}]}}\\n\\n',
  'data: {{"choices":[{{"delta":{{"content":"lo"}},"finish_reason":"stop"}}]}}\\n\\ndata: [DONE]\\n\\n',
];
let idx = 0;
globalThis.TextDecoder = class {{
  decode(v) {{ return v; }}
}};
const fakeResponse = {{
  headers: {{ get: () => "text/event-stream; charset=utf-8" }},
  body: {{
    getReader: () => ({{
      read: async () => (idx < chunks.length ? {{ value: chunks[idx++], done: false }} : {{ value: undefined, done: true }}),
      cancel: async () => {{}},
    }}),
  }},
}};

let text = "";
let doneCalled = false;
const outcome = await readSSEStream(fakeResponse, {{
  onEvent: (evt) => {{ text += evt.choices?.[0]?.delta?.content || ""; }},
  onDone: () => {{ doneCalled = true; }},
}});

print(JSON.stringify({{
  history,
  outcome,
  text,
  doneCalled,
  completeState: completedTurnState({{ answer: "ok" }}, "stop"),
  emptyState: completedTurnState({{ answer: "   " }}, "stop"),
  limitState: completedTurnState({{ answer: "half" }}, "length"),
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(len(res["history"]), 3)
        self.assertEqual(res["history"][0], {"role": "system", "content": "Be brief."})
        self.assertEqual(res["history"][2]["reasoning_content"], "think")
        self.assertEqual(res["outcome"], "done")
        self.assertEqual(res["text"], "Hello")
        self.assertTrue(res["doneCalled"])
        self.assertEqual(res["completeState"], "complete")
        self.assertEqual(res["emptyState"], "empty")
        self.assertEqual(res["limitState"], "limit")

    def test_app_bootstrap_mounts_and_renders_with_dom_stub(self):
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
    this.classList = {{
      add: () => {{}},
      toggle: () => {{}},
    }};
  }}
  get firstElementChild() {{ return this.children[0] || null; }}
  get childElementCount() {{ return this.children.length; }}
  get isConnected() {{ return true; }}
  setAttribute(k, v) {{
    this.attrs[k] = String(v);
    if (k === "id") {{
      this.id = String(v);
      byId.set(this.id, this);
    }}
  }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  remove() {{ this.removed = true; }}
  addEventListener(type, fn) {{
    (this.listeners[type] ||= []).push(fn);
  }}
  removeEventListener() {{}}
  focus() {{}}
  close() {{ this.open = false; }}
  showModal() {{ this.open = true; }}
  contains() {{ return false; }}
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
  replaceChildren(...items) {{
    this.children = [];
    this.append(...items);
  }}
  textDump() {{
    const parts = [];
    if (this.textContent) parts.push(this.textContent);
    for (const c of this.children) {{
      parts.push(c instanceof StubEl ? c.textDump() : String(c));
    }}
    return parts.join(" ");
  }}
}}

const byId = new Map();
for (const id of ["topbar-root", "gate-root", "log", "composer-root", "overlays-root", "toast-root", "announcer"]) {{
  byId.set(id, new StubEl("div", id));
}}

globalThis.Node = StubEl;
globalThis.HTMLElement = StubEl;
globalThis.window = {{
  location: {{ protocol: "https:", hostname: "mac-mini.tailnet.ts.net" }},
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
  addEventListener: () => {{}},
}};
globalThis.sessionStorage = {{
  getItem: () => null,
  setItem: () => {{}},
  removeItem: () => {{}},
}};
globalThis.setTimeout = () => 1;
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
      capacity: 100,
      last_generation_tps: 41.2,
      memory: {{ active_bytes: 14 * GiB, peak_bytes: 14 * GiB, cache_bytes: 0, system_total_bytes: 24 * GiB, recommended_working_set_bytes: 18 * GiB }},
      system_memory: sysMem,
      prompt_cache: {{ enabled: true, budget_gb: 20, used_bytes: 512 * 1024 ** 2, snapshot_count: 2, memory_entries: 1 }},
      download: {{ active: false, completed_bytes: 0, total_bytes: 0, current_file: null }},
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
          summary: "Balanced quality and speed.",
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
        {{
          id: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
          load_ref: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
          family: "mistral5",
          source: "catalog",
          short_name: "Nano 24 GB",
          display_name: "Mistral 5 Nano (24 GB Edition)",
          summary: "Compact 95B checkpoint.",
          downloaded: false,
          disk_bytes: 0,
          estimated_disk_gb: 25.7,
          estimated_ram_gb: 10.8,
          supports_swift: false,
          available_presets: ["auto", "24gb_mac", "16gb", "12gb", "all"],
          recommended_preset: "24gb_mac",
          preset_memory_gb: {{ "24gb_mac": 10.8, "16gb": 13.3, "12gb": 10.3, all: 24.0 }},
          hardware_fit: "ideal",
          recommended: true,
          active: false,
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
for (let i = 0; i < 8; i++) await Promise.resolve();

const click = (el) => {{ for (const fn of (el?.listeners?.click || [])) fn({{ target: el, preventDefault() {{}} }}); }};
click(byId.get("memoryPill"));
for (let i = 0; i < 4; i++) await Promise.resolve();
const memDrawerText = byId.get("memory-drawer")?.textDump() || "";

click(byId.get("openModels"));
for (let i = 0; i < 8; i++) await Promise.resolve();
const modelsDrawerText = byId.get("models-drawer")?.textDump() || "";

click(byId.get("openSettings"));
for (let i = 0; i < 8; i++) await Promise.resolve();
const settingsDrawerText = byId.get("settings-drawer")?.textDump() || "";
const serverEffortValue = byId.get("serverEffort")?.value;

// Verify synchronous #send enable/disable on draft input with zero polling.
const inputEl = byId.get("input");
const sendEl = byId.get("send");
const disabledBefore = sendEl.disabled;
inputEl.value = "hello";
for (const fn of (inputEl.listeners.input || [])) fn({{ target: inputEl }});
const disabledAfterType = sendEl.disabled;
inputEl.value = "   ";
for (const fn of (inputEl.listeners.input || [])) fn({{ target: inputEl }});
const disabledAfterClear = sendEl.disabled;

const statusEl = byId.get("status");
const memPill = byId.get("memoryPill");
const modelPill = byId.get("modelPill");
const gateEl = byId.get("gate-root");

print(JSON.stringify({{
  statusText: statusEl?.textContent,
  gateHidden: gateEl?.hidden,
  memHidden: memPill?.hidden,
  memText: memPill?.textDump(),
  modelText: modelPill?.textDump(),
  memDrawerText,
  modelsDrawerText,
  settingsDrawerText,
  serverEffortValue,
  disabledBefore,
  disabledAfterType,
  disabledAfterClear,
}}));
"""
        res = self._run_jsc_module(script)
        self.assertEqual(res["statusText"], "Qwen4-14.0GB")
        self.assertTrue(res["gateHidden"])
        self.assertFalse(res["memHidden"])
        self.assertIn("18.2/24G", res["memText"])
        self.assertIn("Qwen4-14.0GB", res["modelText"])
        self.assertIn("Entire Mac Memory", res["memDrawerText"])
        self.assertIn("macOS Swap", res["memDrawerText"])
        self.assertIn("Qwen4-35B-A3B (14.0 GB Edition)", res["modelsDrawerText"])
        self.assertIn("Headroom after unload", res["modelsDrawerText"])
        self.assertIn("Qwen4 defaults", res["settingsDrawerText"])
        self.assertIn("Disk Prompt Cache", res["settingsDrawerText"])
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


if __name__ == "__main__":
    unittest.main()
