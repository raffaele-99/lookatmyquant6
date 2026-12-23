"""Static CSP, physics, gesture arbitration, drawer/row swipe, and viewport controller tests."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UI_DIR = REPO_ROOT / "runtime_mlx" / "server" / "ui"
GESTURES_JS = UI_DIR / "lib" / "gestures.js"
VIEWPORT_JS = UI_DIR / "lib" / "viewport.js"
JSC_PATH = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


class WebUIGesturesStaticTest(unittest.TestCase):
    def test_files_exist_and_comply_with_strict_csp_and_repo_rules(self):
        self.assertTrue(VIEWPORT_JS.is_file(), "runtime_mlx/server/ui/lib/viewport.js must exist")
        self.assertTrue(GESTURES_JS.is_file(), "runtime_mlx/server/ui/lib/gestures.js must exist")

        forbidden = [
            (re.compile(r"https?://", re.I), "external URL"),
            (re.compile(r"(?:/Users/|/Volumes/)"), "personal filesystem path"),
            (re.compile(r"\.(?:innerHTML|outerHTML)\b|insertAdjacentHTML|document\.write"), "HTML injection"),
            (re.compile(r"""["']style["']\s*:|\bsetAttribute\s*\(\s*["']style["']|\.style\."""), "inline style mutation"),
            (re.compile(r"\bcommitStyles\s*\("), "WAAPI commitStyles() writes inline style attributes"),
            (re.compile(r"<style\b", re.I), "inline <style> element"),
            (re.compile(r"\bfetch\s*\("), "fetch() outside lib/api.js"),
        ]

        for path in (VIEWPORT_JS, GESTURES_JS):
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT)
            for pattern, reason in forbidden:
                self.assertIsNone(pattern.search(text), f"{rel} violates rule: {reason}")


@unittest.skipUnless(JSC_PATH.is_file(), "requires macOS JavaScriptCore (jsc)")
class WebUIGesturesJSCUnitTest(unittest.TestCase):
    def _run_jsc(self, source: str) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "gesture_test.mjs"
            script_path.write_text(source, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), "-m", str(script_path)],
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                timeout=15,
            )
        if proc.returncode != 0:
            self.fail(f"jsc failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def _dom_harness_js(self) -> str:
        return """
class MockAnimation {
  constructor(el, keyframes, options) {
    this.el = el;
    this.keyframes = keyframes;
    this.options = options || {};
    this.paused = false;
    this.cancelled = false;
    this.finishedFlag = false;
    this.currentTime = 0;
    this.onfinish = null;
    this.oncancel = null;
    this._reject = null;
    this._resolve = null;
    this.finished = new Promise((res, rej) => {
      this._resolve = res;
      this._reject = rej;
    });
    this.effect = {
      setKeyframes: (next) => {
        if (el._noSetKeyframes) throw new Error("unsupported");
        this.keyframes = next;
        el._setKeyframesCalls++;
      },
    };
    if (el._noSetKeyframes) {
      this.effect = {};
    }
    el._liveAnims.add(this);
    el._animHistory.push(this);
  }
  pause() {
    this.paused = true;
  }
  finish() {
    if (this.cancelled || this.finishedFlag) return;
    this.finishedFlag = true;
    this._resolve?.(this);
    const cb = this.onfinish;
    if (typeof cb === "function") cb();
  }
  cancel() {
    if (this.cancelled) return;
    this.cancelled = true;
    this.el._liveAnims.delete(this);
    if (!this.finishedFlag) {
      this._reject?.(new Error("AbortError"));
    }
    const cb = this.oncancel;
    if (typeof cb === "function") cb();
  }
}

class MockTarget {
  constructor() {
    this._listeners = [];
  }
  addEventListener(type, fn, opts = false) {
    const capture = typeof opts === "boolean" ? opts : Boolean(opts?.capture);
    const passive = typeof opts === "object" && opts !== null ? opts.passive : undefined;
    const entry = { type, fn, capture, passive };
    this._listeners.push(entry);
    if (opts && typeof opts === "object" && opts.signal && typeof opts.signal.addEventListener === "function") {
      opts.signal.addEventListener("abort", () => this.removeEventListener(type, fn, capture));
    }
  }
  removeEventListener(type, fn, opts = false) {
    const capture = typeof opts === "boolean" ? opts : Boolean(opts?.capture);
    this._listeners = this._listeners.filter((e) => !(e.type === type && e.fn === fn && e.capture === capture));
  }
  listenerCount(type = null) {
    if (!type) return this._listeners.length;
    return this._listeners.filter((e) => e.type === type).length;
  }
  dispatch(type, event = {}) {
    const evt = {
      type,
      target: event.target || this,
      defaultPrevented: false,
      propagationStopped: false,
      cancelable: event.cancelable ?? true,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this.propagationStopped = true; },
      ...event,
    };
    const snapshot = [...this._listeners];
    for (const entry of snapshot) {
      if (entry.type === type) entry.fn(evt);
    }
    return evt;
  }
}

class MockElement extends MockTarget {
  constructor(tag = "div", { id = "", classes = [], attrs = {}, ownerDocument = null } = {}) {
    super();
    this.localName = tag.toLowerCase();
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = classes.join(" ");
    this.attrs = { ...attrs };
    this.children = [];
    this.parentNode = null;
    this.ownerDocument = ownerDocument;
    this.hidden = false;
    this.disabled = false;
    this.inert = false;
    this.scrollTop = 0;
    this.scrollWidth = 300;
    this.clientWidth = 300;
    this.scrollHeight = 400;
    this.clientHeight = 400;
    this.rows = 1;
    this.value = "";
    this._rect = { left: 0, top: 0, right: 390, bottom: 844, width: 390, height: 740 };
    this._liveAnims = new Set();
    this._animHistory = [];
    this._setKeyframesCalls = 0;
    this._noSetKeyframes = false;
    this._captures = new Set();
  }
  append(...kids) {
    for (const k of kids) {
      k.parentNode = this;
      if (!k.ownerDocument && this.ownerDocument) k.ownerDocument = this.ownerDocument;
      this.children.push(k);
    }
    return this;
  }
  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode || null;
    }
    return false;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  removeAttribute(k) { delete this.attrs[k]; }
  getBoundingClientRect() { return { ...this._rect }; }
  animate(keyframes, options) { return new MockAnimation(this, keyframes, options); }
  getAnimations() { return Array.from(this._liveAnims); }
  setPointerCapture(pid) { this._captures.add(pid); }
  hasPointerCapture(pid) { return this._captures.has(pid); }
  releasePointerCapture(pid) { this._captures.delete(pid); }
  matches(selectorList) {
    const parts = selectorList.split(",").map((s) => s.trim()).filter(Boolean);
    for (const sel of parts) {
      if (this._matchesSingle(sel)) return true;
    }
    return false;
  }
  _matchesSingle(sel) {
    if (sel.startsWith("#")) return this.id === sel.slice(1);
    if (sel.startsWith(".")) return this.className.split(/\\s+/).includes(sel.slice(1));
    if (sel.startsWith("[") && sel.endsWith("]")) {
      const inner = sel.slice(1, -1);
      const eq = inner.indexOf("=");
      if (eq === -1) return this.hasAttribute(inner);
      const k = inner.slice(0, eq).trim();
      const v = inner.slice(eq + 1).trim().replace(/^["']|["']$/g, "");
      return this.getAttribute(k) === v;
    }
    const bracket = sel.indexOf("[");
    if (bracket > 0) {
      return this._matchesSingle(sel.slice(0, bracket)) && this._matchesSingle(sel.slice(bracket));
    }
    return this.localName === sel.toLowerCase();
  }
  closest(selectorList) {
    let cur = this;
    while (cur) {
      if (typeof cur.matches === "function" && cur.matches(selectorList)) return cur;
      cur = cur.parentNode || null;
    }
    return null;
  }
  querySelector(selectorList) {
    for (const c of this.children) {
      if (typeof c.matches === "function" && c.matches(selectorList)) return c;
      const nested = typeof c.querySelector === "function" ? c.querySelector(selectorList) : null;
      if (nested) return nested;
    }
    return null;
  }
  finishAllAnimations() {
    for (const anim of Array.from(this._liveAnims)) {
      anim.finish();
    }
  }
}

class MockCSSStyleSheet {
  constructor() { this.text = ""; }
  replaceSync(css) { this.text = String(css); }
}

class MockResizeObserver {
  constructor(cb) {
    this.cb = cb;
    this.observed = new Set();
    this.disconnected = false;
    MockResizeObserver.instances.push(this);
  }
  observe(el) { this.observed.add(el); }
  disconnect() { this.disconnected = true; this.observed.clear(); }
  trigger() { if (!this.disconnected) this.cb([]); }
}
MockResizeObserver.instances = [];

function createMockEnv({ width = 390, height = 844, dpr = 3, reduced = false, fieldSizing = true } = {}) {
  let clock = 1000;
  let rafSeq = 0;
  const rafQueue = new Map();
  const mqListeners = new Map();

  const vv = new MockTarget();
  vv.height = height;
  vv.width = width;
  vv.offsetTop = 0;
  vv.scale = 1;

  const doc = new MockTarget();
  doc.documentElement = { clientHeight: height, clientWidth: width };
  doc.adoptedStyleSheets = [];
  doc.activeElement = null;
  doc._openDialog = false;
  doc.querySelector = (sel) => (sel === "dialog[open]" && doc._openDialog ? { open: true } : null);

  const win = new MockTarget();
  win.document = doc;
  win.innerWidth = width;
  win.innerHeight = height;
  win.devicePixelRatio = dpr;
  win.visualViewport = vv;
  win.CSSStyleSheet = MockCSSStyleSheet;
  win.ResizeObserver = MockResizeObserver;
  win.CSS = { supports: (prop, val) => fieldSizing && prop === "field-sizing" && val === "content" };
  win.performance = { now: () => clock };
  win._selectionText = "";
  win.getSelection = () => ({
    isCollapsed: win._selectionText.length === 0,
    toString: () => win._selectionText,
  });
  win.getComputedStyle = (el) => ({
    paddingBottom: el._paddingBottom || "0px",
    transform: el._computedTransform || "none",
    opacity: el._computedOpacity ?? "1",
  });
  win.requestAnimationFrame = (cb) => {
    const id = ++rafSeq;
    rafQueue.set(id, cb);
    return id;
  };
  win.cancelAnimationFrame = (id) => { rafQueue.delete(id); };
  win._reduced = reduced;
  win._finePointer = false;
  win.matchMedia = (q) => {
    if (!mqListeners.has(q)) mqListeners.set(q, new Set());
    const set = mqListeners.get(q);
    return {
      get matches() {
        if (q.includes("prefers-reduced-motion")) return win._reduced;
        if (q.includes("pointer: fine")) return win._finePointer;
        return false;
      },
      addEventListener(_t, fn) { set.add(fn); },
      removeEventListener(_t, fn) { set.delete(fn); },
    };
  };
  doc.defaultView = win;

  return {
    win,
    doc,
    vv,
    advance(ms) { clock += ms; return clock; },
    now() { return clock; },
    flushRaf() {
      const batch = Array.from(rafQueue.entries());
      rafQueue.clear();
      for (const [, cb] of batch) cb(clock);
    },
    setReduced(next) {
      win._reduced = next;
      const set = mqListeners.get("(prefers-reduced-motion: reduce)");
      if (set) for (const fn of set) fn({ matches: next });
    },
    setFinePointer(next) {
      win._finePointer = next;
      const set = mqListeners.get("(hover: hover) and (pointer: fine)");
      if (set) for (const fn of set) fn({ matches: next });
    },
    mqListenerCount(q) { return mqListeners.get(q)?.size || 0; },
    el(tag, opts = {}) { return new MockElement(tag, { ...opts, ownerDocument: doc }); },
  };
}
"""

    def test_modules_import_cleanly_without_browser_globals(self):
        script = f"""
import * as vp from "{VIEWPORT_JS.as_posix()}";
import * as g from "{GESTURES_JS.as_posix()}";
print(JSON.stringify({{
  vpExports: Object.keys(vp).sort(),
  gExports: Object.keys(g).sort(),
  reducedNoWin: vp.prefersReducedMotion(undefined),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(
            res["vpExports"],
            [
                "computeDockOffset",
                "createMotionSlot",
                "createViewportController",
                "estimateTextareaRows",
                "observeReducedMotion",
                "prefersReducedMotion",
                "syncTextareaRows",
            ],
        )
        self.assertEqual(
            res["gExports"],
            [
                "attachDrawerGestures",
                "attachSwipeRow",
                "attachTactilePress",
                "createGestureRouter",
                "createSwipeRowGroup",
                "measureVelocity",
                "rubberBand",
                "springProgress",
            ],
        )
        self.assertFalse(res["reducedNoWin"])

    def test_pure_physics_and_dock_offset(self):
        script = f"""
import {{ computeDockOffset }} from "{VIEWPORT_JS.as_posix()}";
import {{ measureVelocity, rubberBand, springProgress }} from "{GESTURES_JS.as_posix()}";

const res = {{
  rb0: rubberBand(0, 24),
  rbNeg: rubberBand(-15, 24),
  rb10_24: Number(rubberBand(10, 24).toFixed(2)),
  rb30_24: Number(rubberBand(30, 24).toFixed(2)),
  rb60_24: Number(rubberBand(60, 24).toFixed(2)),
  rb120_24: Number(rubberBand(120, 24).toFixed(2)),
  rb10_16: Number(rubberBand(10, 16).toFixed(2)),
  rbHuge: rubberBand(1e6, 24),
  sp0: springProgress(0, 0),
  sp125: Number(springProgress(0.125, 0).toFixed(3)),
  sp250: Number(springProgress(0.25, 0).toFixed(3)),
  sp500: Number(springProgress(0.5, 0).toFixed(3)),
  sp750: Number(springProgress(0.75, 0).toFixed(3)),
  sp1: springProgress(1, 0),
  spFastVsRest: springProgress(0.2, 6) > springProgress(0.2, 0),
  velNormal: Number(measureVelocity([{{ position: 0, time: 100 }}, {{ position: 40, time: 140 }}], 145).toFixed(2)),
  velPosKey: Number(measureVelocity([{{ pos: 0, time: 100 }}, {{ pos: 20, time: 120 }}], 125).toFixed(2)),
  velTooShort: measureVelocity([{{ position: 0, time: 100 }}, {{ position: 50, time: 105 }}], 106),
  velExpired: measureVelocity([{{ position: 0, time: 100 }}, {{ position: 50, time: 140 }}], 200),
  velClampedHigh: measureVelocity([{{ position: 0, time: 100 }}, {{ position: 500, time: 120 }}], 120),
  velClampedLow: measureVelocity([{{ position: 500, time: 100 }}, {{ position: 0, time: 120 }}], 120),
  velWindowSlice: Number(measureVelocity([
    {{ position: 0, time: 0 }},
    {{ position: 100, time: 100 }},
    {{ position: 120, time: 140 }},
  ], 145).toFixed(2)),
  velReversal: Number(measureVelocity([
    {{ position: 28, time: 0 }},
    {{ position: 180, time: 20 }},
    {{ position: 228, time: 40 }},
    {{ position: 200, time: 60 }},
  ], 65).toFixed(2)),
  velTinyLiftJitter: measureVelocity([
    {{ position: 0, time: 0 }},
    {{ position: 100, time: 40 }},
    {{ position: 99, time: 44 }},
  ], 45) > 2.0,
  dock0: computeDockOffset({{ layoutHeight: 844, shellBottom: 844, visualHeight: 844, offsetTop: 0, bottomPadding: 34 }}),
  dockIosOffset: computeDockOffset({{ layoutHeight: 844, shellBottom: 844, visualHeight: 501, offsetTop: 43, bottomPadding: 34 }}),
  dockIosZeroTop: computeDockOffset({{ layoutHeight: 844, shellBottom: 844, visualHeight: 501, offsetTop: 0, bottomPadding: 34 }}),
  dockAndroidResized: computeDockOffset({{ layoutHeight: 501, shellBottom: 501, visualHeight: 501, offsetTop: 0, bottomPadding: 10 }}),
  dockOverscroll: computeDockOffset({{ layoutHeight: 844, shellBottom: 844, visualHeight: 844, offsetTop: -12, bottomPadding: 34 }}),
}};
print(JSON.stringify(res));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["rb0"], 0)
        self.assertEqual(res["rbNeg"], 0)
        self.assertAlmostEqual(res["rb10_24"], 3.68, places=2)
        self.assertAlmostEqual(res["rb30_24"], 9.44, places=2)
        self.assertAlmostEqual(res["rb60_24"], 15.17, places=2)
        self.assertAlmostEqual(res["rb120_24"], 20.75, places=2)
        self.assertAlmostEqual(res["rb10_16"], 3.54, places=2)
        self.assertLessEqual(res["rbHuge"], 24)
        self.assertEqual(res["sp0"], 0)
        self.assertAlmostEqual(res["sp125"], 0.265, places=3)
        self.assertAlmostEqual(res["sp250"], 0.596, places=3)
        self.assertAlmostEqual(res["sp500"], 0.911, places=3)
        self.assertAlmostEqual(res["sp750"], 0.986, places=3)
        self.assertEqual(res["sp1"], 1)
        self.assertTrue(res["spFastVsRest"])
        self.assertAlmostEqual(res["velNormal"], 1.0, places=2)
        self.assertAlmostEqual(res["velPosKey"], 1.0, places=2)
        self.assertEqual(res["velTooShort"], 0)
        self.assertEqual(res["velExpired"], 0)
        self.assertEqual(res["velClampedHigh"], 2.5)
        self.assertEqual(res["velClampedLow"], -2.5)
        self.assertAlmostEqual(res["velWindowSlice"], 0.5, places=2)
        self.assertAlmostEqual(res["velReversal"], -1.4, places=2)
        self.assertTrue(res["velTinyLiftJitter"])
        self.assertEqual(res["dock0"], 0)
        self.assertEqual(res["dockIosOffset"], 276)
        self.assertEqual(res["dockIosZeroTop"], 319)
        self.assertEqual(res["dockAndroidResized"], 0)
        self.assertEqual(res["dockOverscroll"], 0)

    def test_motion_slot_lifecycle_and_generation_guard(self):
        script = f"""
{self._dom_harness_js()}
import {{ createMotionSlot }} from "{VIEWPORT_JS.as_posix()}";

const env = createMockEnv();
const box = env.el("div");
const slot = createMotionSlot(box);

// 1. Paused 2-keyframe hold + setKeyframes reuse keeps getAnimations().length === 1
slot.hold({{ transform: "translate3d(10px, 0, 0)" }});
slot.hold({{ transform: "translate3d(20px, 0, 0)" }});
slot.hold({{ transform: "translate3d(30px, 0, 0)" }});
const holdCount = box.getAnimations().length;
const holdReused = box._setKeyframesCalls;
const holdPaused = box.getAnimations()[0].paused;
const holdDuration = box.getAnimations()[0].options.duration;

// 2. Fallback when setKeyframes is unsupported still cancels previous anim
const fbBox = env.el("div");
fbBox._noSetKeyframes = true;
const fbSlot = createMotionSlot(fbBox);
fbSlot.hold({{ transform: "translate3d(5px, 0, 0)" }});
fbSlot.hold({{ transform: "translate3d(15px, 0, 0)" }});
const fbCount = fbBox.getAnimations().length;
fbSlot.destroy();
const fbAfterDestroy = fbBox.getAnimations().length;

// 3. Stale finish callback invalidated by generation counter
let staleCalls = 0;
let freshCalls = 0;
let finishRanBeforeCancel = false;
slot.play([{{ opacity: 1 }}, {{ opacity: 0 }}], {{ duration: 200 }}, () => {{ staleCalls++; }});
const staleAnim = box.getAnimations()[0];
slot.play([{{ opacity: 0 }}, {{ opacity: 1 }}], {{ duration: 200 }}, () => {{
  freshCalls++;
  finishRanBeforeCancel = box.getAnimations().length === 1;
}});
const freshAnim = box.getAnimations()[0];
staleAnim.finish(); // Should NOT fire staleCalls
freshAnim.finish(); // Should fire freshCalls then cancel itself
const afterFreshFinish = box.getAnimations().length;

// 4. 100 rapid toggles leave 0 leaked animations
for (let i = 0; i < 100; i++) {{
  slot.hold({{ transform: `translate3d(${{i}}px, 0, 0)` }});
  slot.play([{{ opacity: 0 }}, {{ opacity: 1 }}], {{ duration: 150 }});
  if (i % 2 === 0) box.finishAllAnimations();
  else slot.cancel();
}}
const afterStress = box.getAnimations().length;
slot.destroy();
slot.destroy(); // idempotent

print(JSON.stringify({{
  holdCount,
  holdReused,
  holdPaused,
  holdDuration,
  fbCount,
  fbAfterDestroy,
  staleCalls,
  freshCalls,
  finishRanBeforeCancel,
  afterFreshFinish,
  afterStress,
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["holdCount"], 1)
        self.assertEqual(res["holdReused"], 2)
        self.assertTrue(res["holdPaused"])
        self.assertEqual(res["holdDuration"], 1)
        self.assertEqual(res["fbCount"], 1)
        self.assertEqual(res["fbAfterDestroy"], 0)
        self.assertEqual(res["staleCalls"], 0)
        self.assertEqual(res["freshCalls"], 1)
        self.assertTrue(res["finishRanBeforeCancel"])
        self.assertEqual(res["afterFreshFinish"], 0)
        self.assertEqual(res["afterStress"], 0)

    def test_router_axis_locking_code_scroll_and_teardown(self):
        script = f"""
{self._dom_harness_js()}
import {{ createGestureRouter }} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv();
const router = createGestureRouter({{ doc: env.doc }});

const log = env.el("main", {{ id: "log" }});
const preOverflow = env.el("pre");
preOverflow.scrollWidth = 640;
preOverflow.clientWidth = 320;
const codeInside = env.el("code");
preOverflow.append(codeInside);
const preFits = env.el("pre");
preFits.scrollWidth = 200;
preFits.clientWidth = 320;
const inputEl = env.el("input");
const plainBtn = env.el("button");
const rowMain = env.el("button", {{ classes: ["list-item__main"] }});
log.append(preOverflow, preFits, inputEl, plainBtn, rowMain);

const events = [];
const unregX = router.register({{
  priority: 50,
  allowMouse: false,
  allowRowMain: false,
  accepts: () => true,
  lock: (ctx) => ctx.axis === "x" && (events.push("lock-x"), true),
  move: (ctx) => events.push(`move-x:${{ctx.dx}}`),
  release: (ctx) => events.push(`rel-x:${{ctx.dx}}`),
  cancel: (r) => events.push(`cancel-x:${{r}}`),
}});

function swipe(target, pts, pointerType = "touch", pointerId = 1) {{
  env.doc.dispatch("pointerdown", {{ target, clientX: pts[0][0], clientY: pts[0][1], pointerType, pointerId, isPrimary: true, timeStamp: env.advance(10) }});
  for (let i = 1; i < pts.length; i++) {{
    env.doc.dispatch("pointermove", {{ target, clientX: pts[i][0], clientY: pts[i][1], pointerType, pointerId, timeStamp: env.advance(16) }});
    env.flushRaf();
  }}
  env.doc.dispatch("pointerup", {{ target, clientX: pts[pts.length - 1][0], clientY: pts[pts.length - 1][1], pointerType, pointerId, timeStamp: env.advance(16) }});
}}

// 1. Sub-slop tap (dx=7, dy=2) never locks
swipe(log, [[20, 200], [27, 202]]);
const afterTap = events.length;

// 2. Vertical drag (dx=20, dy=35) does not hijack horizontal recognizer
swipe(log, [[20, 200], [40, 235]]);
const afterVertical = events.length;

// 3. Ambiguous diagonal (dx=12, dy=12 -> hypot=16.97 >= 16) bails out cleanly
swipe(log, [[20, 200], [32, 212], [90, 212]]);
const afterAmbiguous = events.length;

// 4. Overflowing <pre><code> preserves horizontal code scroll
swipe(codeInside, [[20, 200], [70, 203]]);
const afterOverflowCode = events.length;

// 5. Exempt controls (<input>, ordinary <button>) are untouched
swipe(inputEl, [[20, 200], [80, 200]]);
swipe(plainBtn, [[20, 200], [80, 200]]);
const afterExempt = events.length;

// 6. Active text selection blocks gesture
env.win._selectionText = "selected text";
swipe(log, [[20, 200], [80, 200]]);
env.win._selectionText = "";
const afterSelection = events.length;

// 7. Non-overflowing <pre> allows horizontal gesture + click suppression
swipe(preFits, [[20, 200], [60, 203]]);
const ptrClick = env.doc.dispatch("click", {{ target: preFits, clientX: 60, clientY: 203, detail: 1 }});
const kbClick = env.doc.dispatch("click", {{ target: preFits, clientX: 60, clientY: 203, detail: 0 }});

// 8. Second finger cancels active gesture immediately
env.doc.dispatch("pointerdown", {{ target: log, clientX: 20, clientY: 200, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: log, clientX: 45, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(16) }});
env.flushRaf();
env.doc.dispatch("pointerdown", {{ target: log, clientX: 120, clientY: 220, pointerType: "touch", pointerId: 2, isPrimary: false, timeStamp: env.advance(10) }});
env.doc.dispatch("pointerup", {{ target: log, clientX: 45, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(10) }});

// 9. Destroy removes every listener
unregX();
router.destroy();
router.destroy();

print(JSON.stringify({{
  afterTap,
  afterVertical,
  afterAmbiguous,
  afterOverflowCode,
  afterExempt,
  afterSelection,
  events,
  ptrClickSuppressed: ptrClick.defaultPrevented && ptrClick.propagationStopped,
  kbClickPreserved: !kbClick.defaultPrevented && !kbClick.propagationStopped,
  docListenersAfterDestroy: env.doc.listenerCount(),
  winListenersAfterDestroy: env.win.listenerCount(),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["afterTap"], 0)
        self.assertEqual(res["afterVertical"], 0)
        self.assertEqual(res["afterAmbiguous"], 0)
        self.assertEqual(res["afterOverflowCode"], 0)
        self.assertEqual(res["afterExempt"], 0)
        self.assertEqual(res["afterSelection"], 0)
        self.assertIn("lock-x", res["events"])
        self.assertIn("rel-x:40", res["events"])
        self.assertIn("cancel-x:multitouch", res["events"])
        self.assertTrue(res["ptrClickSuppressed"])
        self.assertTrue(res["kbClickPreserved"])
        self.assertEqual(res["docListenersAfterDestroy"], 0)
        self.assertEqual(res["winListenersAfterDestroy"], 0)

    def test_left_edge_swipe_chats_drawer(self):
        script = f"""
{self._dom_harness_js()}
import {{ attachDrawerGestures, createGestureRouter }} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844 }});
const router = createGestureRouter({{ doc: env.doc }});
const log = env.el("main", {{ id: "log" }});
const layer = env.el("div", {{ id: "chats-drawer" }});
const backdrop = env.el("div", {{ classes: ["drawer-backdrop"] }});
const panel = env.el("div", {{ classes: ["drawer-panel", "drawer-panel--left"] }});
panel._rect = {{ left: 0, top: 100, right: 390, bottom: 844, width: 390, height: 744 }};
const handle = env.el("div", {{ classes: ["drawer-handle"] }});
const header = env.el("div", {{ classes: ["drawer-header"] }});
const body = env.el("div", {{ classes: ["drawer-body"] }});
panel.append(handle, header, body);
layer.append(backdrop, panel);

let open = false;
let prepares = 0;
let commits = 0;
let cancels = 0;

const gestures = attachDrawerGestures({{
  router,
  layer,
  panel,
  backdrop,
  handle,
  header,
  body,
  side: "left",
  isSheet: () => true,
  isOpen: () => open,
  requestClose: () => {{
    open = false;
    gestures.closeAnimated({{ onFinish: () => {{ layer.hidden = true; }} }});
  }},
  edge: {{
    root: log,
    canStart: () => !open,
    prepare: () => {{ prepares++; layer.hidden = false; }},
    commit: () => {{
      commits++;
      open = true;
      gestures.openAnimated();
    }},
    cancel: () => {{ cancels++; layer.hidden = true; }},
  }},
}});

function edgeDrag(startX, steps, dtEach = 100, endWait = 60) {{
  env.doc.dispatch("pointerdown", {{ target: log, clientX: startX, clientY: 300, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
  let lastX = startX;
  for (const x of steps) {{
    lastX = x;
    env.doc.dispatch("pointermove", {{ target: log, clientX: x, clientY: 300, pointerType: "touch", pointerId: 1, timeStamp: env.advance(dtEach) }});
    env.flushRaf();
  }}
  env.doc.dispatch("pointerup", {{ target: log, clientX: lastX, clientY: 300, pointerType: "touch", pointerId: 1, timeStamp: env.advance(endWait) }});
}}

// 1. Outside edge zone (x=50) ignored
edgeDrag(50, [200]);
const afterOutside = {{ prepares, commits, cancels, open }};

// 2. Worked Astra example: startX=28 (D=338), slow 128px cancels
edgeDrag(28, [50, 156], 100, 60);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const after128 = {{ prepares, commits, cancels, open, anims: panel.getAnimations().length + backdrop.getAnimations().length }};

// 3. Slow 129px commits open (exact 38% threshold of 338 = 128.44)
edgeDrag(28, [50, 157], 100, 60);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const after129 = {{ prepares, commits, cancels, open, anims: panel.getAnimations().length + backdrop.getAnimations().length }};
open = false;
gestures.reset(false);

// 4. CDP scenario: startX=8 -> 40 slow springs back closed
edgeDrag(8, [20, 40], 80, 60);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterCdpShort = {{ commits, cancels, open }};

// 5. CDP scenario: startX=8 -> 240 commits open
edgeDrag(8, [40, 140, 240], 20, 10);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterCdpOpen = {{ commits, cancels, open }};
open = false;
gestures.reset(false);

// 6. Fast flick (60px at +0.8 px/ms) commits open
edgeDrag(28, [48, 88], 25, 10);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterFastFlick = {{ commits, open }};
open = false;
gestures.reset(false);

// 7. Reversed flick cancels even past 38% distance
edgeDrag(28, [180, 228, 200], 20, 10);
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterReverse = {{ commits, cancels, open }};

// 8. Overtravel past D=338 rubber-bands panel X (~6.77px) and clamps backdrop opacity to 1
env.doc.dispatch("pointerdown", {{ target: log, clientX: 28, clientY: 300, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: log, clientX: 388, clientY: 300, pointerType: "touch", pointerId: 1, timeStamp: env.advance(30) }});
env.flushRaf();
const overtravelPanelFrame = panel.getAnimations()[0]?.keyframes?.[0];
const overtravelBackdropFrame = backdrop.getAnimations()[0]?.keyframes?.[0];
const hasTrackingAttr = panel.hasAttribute("data-gesture-tracking");
env.doc.dispatch("pointerup", {{ target: log, clientX: 388, clientY: 300, pointerType: "touch", pointerId: 1, timeStamp: env.advance(60) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const trackingAfterSettle = panel.hasAttribute("data-gesture-tracking");

// 9. Reduced motion settles synchronously with 0 animations
open = false;
gestures.reset(false);
env.setReduced(true);
edgeDrag(8, [40, 240], 20, 10);
const reducedOpenAnims = panel.getAnimations().length + backdrop.getAnimations().length;
const reducedOpen = open;

gestures.destroy();
router.destroy();

print(JSON.stringify({{
  afterOutside,
  after128,
  after129,
  afterCdpShort,
  afterCdpOpen,
  afterFastFlick,
  afterReverse,
  overtravelPanelFrame,
  overtravelBackdropFrame,
  hasTrackingAttr,
  trackingAfterSettle,
  reducedOpenAnims,
  reducedOpen,
  leakedAnims: panel.getAnimations().length + backdrop.getAnimations().length,
  leakedListeners: env.doc.listenerCount() + body.listenerCount(),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["afterOutside"], {"prepares": 0, "commits": 0, "cancels": 0, "open": False})
        self.assertEqual(res["after128"], {"prepares": 1, "commits": 0, "cancels": 1, "open": False, "anims": 0})
        self.assertEqual(res["after129"], {"prepares": 2, "commits": 1, "cancels": 1, "open": True, "anims": 0})
        self.assertEqual(res["afterCdpShort"], {"commits": 1, "cancels": 2, "open": False})
        self.assertEqual(res["afterCdpOpen"], {"commits": 2, "cancels": 2, "open": True})
        self.assertEqual(res["afterFastFlick"], {"commits": 3, "open": True})
        self.assertEqual(res["afterReverse"], {"commits": 3, "cancels": 3, "open": False})
        match = re.match(r"^translate3d\(([-0-9.]+)px, 0, 0\)$", res["overtravelPanelFrame"]["transform"])
        self.assertIsNotNone(match)
        self.assertAlmostEqual(float(match.group(1)), 6.77, places=2)
        self.assertEqual(res["overtravelBackdropFrame"]["opacity"], 1)
        self.assertTrue(res["hasTrackingAttr"])
        self.assertFalse(res["trackingAfterSettle"])
        self.assertEqual(res["reducedOpenAnims"], 0)
        self.assertTrue(res["reducedOpen"])
        self.assertEqual(res["leakedAnims"], 0)
        self.assertEqual(res["leakedListeners"], 0)

    def test_sheet_and_slide_over_dismiss(self):
        script = f"""
{self._dom_harness_js()}
import {{ attachDrawerGestures, createGestureRouter }} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844 }});
const router = createGestureRouter({{ doc: env.doc }});

let sheetMode = true;
let open = false;
let closeCount = 0;

const layer = env.el("div");
const backdrop = env.el("div");
const panel = env.el("div");
panel._rect = {{ left: 0, top: 100, right: 390, bottom: 844, width: 390, height: 744 }};
const handle = env.el("div");
const header = env.el("div");
const body = env.el("div");
const innerContent = env.el("div");
body.append(innerContent);
panel.append(handle, header, body);
layer.append(backdrop, panel);

const gestures = attachDrawerGestures({{
  router,
  layer,
  panel,
  backdrop,
  handle,
  header,
  body,
  side: "right",
  isSheet: () => sheetMode,
  isOpen: () => open,
  requestClose: () => {{
    closeCount++;
    open = false;
    gestures.closeAnimated({{ onFinish: () => {{ layer.hidden = true; }} }});
  }},
}});

// Scoped touch listener must be 0 when closed
const bodyListenersClosed = body.listenerCount();

// Open sheet
open = true;
gestures.openAnimated({{ instant: true }});
const bodyListenersOpen = body.listenerCount();

// 1. Scrolled body (scrollTop=80) must NOT falsely dismiss on downward swipe
body.scrollTop = 80;
const scrolledTouchStart = body.dispatch("touchstart", {{
  target: innerContent,
  touches: [{{ identifier: 1, clientX: 195, clientY: 300, target: innerContent }}],
  changedTouches: [{{ identifier: 1, clientX: 195, clientY: 300, target: innerContent }}],
  timeStamp: env.advance(20),
}});
const scrolledTouchMove = body.dispatch("touchmove", {{
  target: innerContent,
  touches: [{{ identifier: 1, clientX: 195, clientY: 540, target: innerContent }}],
  changedTouches: [{{ identifier: 1, clientX: 195, clientY: 540, target: innerContent }}],
  timeStamp: env.advance(60),
}});
env.flushRaf();
body.dispatch("touchend", {{
  target: innerContent,
  touches: [],
  changedTouches: [{{ identifier: 1, clientX: 195, clientY: 540, target: innerContent }}],
  timeStamp: env.advance(20),
}});
const afterScrolledBody = {{ open, closeCount, prevented: scrolledTouchMove.defaultPrevented }};

// 2. Body at scrollTop=0 dragging UP does NOT dismiss or hijack scroll
body.scrollTop = 0;
body.dispatch("touchstart", {{
  target: innerContent,
  touches: [{{ identifier: 2, clientX: 195, clientY: 400, target: innerContent }}],
  changedTouches: [{{ identifier: 2, clientX: 195, clientY: 400, target: innerContent }}],
  timeStamp: env.advance(20),
}});
const upMove = body.dispatch("touchmove", {{
  target: innerContent,
  touches: [{{ identifier: 2, clientX: 195, clientY: 260, target: innerContent }}],
  changedTouches: [{{ identifier: 2, clientX: 195, clientY: 260, target: innerContent }}],
  timeStamp: env.advance(40),
}});
body.dispatch("touchend", {{
  target: innerContent,
  touches: [],
  changedTouches: [{{ identifier: 2, clientX: 195, clientY: 260, target: innerContent }}],
  timeStamp: env.advance(20),
}});
const afterUpBody = {{ open, closeCount, prevented: upMove.defaultPrevented }};

// 3. Body at scrollTop=0 dragging DOWN (with Chrome dual pointer+touch dedup) dismisses smoothly!
env.doc.dispatch("pointerdown", {{ target: innerContent, clientX: 195, clientY: 240, pointerType: "touch", pointerId: 9, isPrimary: true, timeStamp: env.advance(20) }});
body.dispatch("touchstart", {{
  target: innerContent,
  touches: [{{ identifier: 3, clientX: 195, clientY: 240, target: innerContent }}],
  changedTouches: [{{ identifier: 3, clientX: 195, clientY: 240, target: innerContent }}],
  timeStamp: env.now(),
}});
const earlyDown = body.dispatch("touchmove", {{
  target: innerContent,
  touches: [{{ identifier: 3, clientX: 195, clientY: 245, target: innerContent }}],
  changedTouches: [{{ identifier: 3, clientX: 195, clientY: 245, target: innerContent }}],
  timeStamp: env.advance(16),
}});
const lockedDown = body.dispatch("touchmove", {{
  target: innerContent,
  touches: [{{ identifier: 3, clientX: 195, clientY: 460, target: innerContent }}],
  changedTouches: [{{ identifier: 3, clientX: 195, clientY: 460, target: innerContent }}],
  timeStamp: env.advance(80),
}});
env.flushRaf();
body.dispatch("touchend", {{
  target: innerContent,
  touches: [],
  changedTouches: [{{ identifier: 3, clientX: 195, clientY: 460, target: innerContent }}],
  timeStamp: env.advance(20),
}});
env.doc.dispatch("pointerup", {{ target: innerContent, clientX: 195, clientY: 460, pointerType: "touch", pointerId: 9, timeStamp: env.now() }});
// Finish backdrop BEFORE panel to prove zero-flash hold & clean cancel!
backdrop.finishAllAnimations();
const backdropHeldAtZero = backdrop.getAnimations()[0]?.keyframes?.[0]?.opacity === 0;
panel.finishAllAnimations();
const afterBodyDismiss = {{
  open,
  closeCount,
  earlyPrevented: earlyDown.defaultPrevented,
  lockedPrevented: lockedDown.defaultPrevented,
  backdropHeldAtZero,
  animsAfterClose: panel.getAnimations().length + backdrop.getAnimations().length,
  bodyListenersAfterClose: body.listenerCount(),
}};

// 4. Handle upward drag rubber-bands within -24px and snaps back
open = true;
gestures.openAnimated({{ instant: true }});
env.doc.dispatch("pointerdown", {{ target: handle, clientX: 195, clientY: 120, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: handle, clientX: 195, clientY: 20, pointerType: "touch", pointerId: 1, timeStamp: env.advance(40) }});
env.flushRaf();
const handleUpFrame = panel.getAnimations()[0]?.keyframes?.[0]?.transform;
env.doc.dispatch("pointerup", {{ target: handle, clientX: 195, clientY: 20, pointerType: "touch", pointerId: 1, timeStamp: env.advance(60) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterHandleUp = {{ open, handleUpFrame }};

// 5. Desktop right slide-over dismiss (>=768px)
sheetMode = false;
panel._rect = {{ left: 850, top: 0, right: 1280, bottom: 800, width: 430, height: 800 }};
env.doc.dispatch("pointerdown", {{ target: header, clientX: 900, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: header, clientX: 1080, clientY: 32, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(50) }});
env.flushRaf();
env.doc.dispatch("pointerup", {{ target: header, clientX: 1080, clientY: 32, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(16) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const afterSlideRight = {{ open, closeCount, anims: panel.getAnimations().length + backdrop.getAnimations().length }};

gestures.destroy();
router.destroy();

print(JSON.stringify({{
  bodyListenersClosed,
  bodyListenersOpen,
  afterScrolledBody,
  afterUpBody,
  afterBodyDismiss,
  afterHandleUp,
  afterSlideRight,
  leakedListeners: env.doc.listenerCount() + body.listenerCount(),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["bodyListenersClosed"], 0)
        self.assertGreater(res["bodyListenersOpen"], 0)
        self.assertEqual(res["afterScrolledBody"], {"open": True, "closeCount": 0, "prevented": False})
        self.assertEqual(res["afterUpBody"], {"open": True, "closeCount": 0, "prevented": False})
        self.assertEqual(res["afterBodyDismiss"], {
            "open": False,
            "closeCount": 1,
            "earlyPrevented": True,
            "lockedPrevented": True,
            "backdropHeldAtZero": True,
            "animsAfterClose": 0,
            "bodyListenersAfterClose": 0,
        })
        self.assertTrue(res["afterHandleUp"]["open"])
        self.assertIn("translate3d(0, -19.4", res["afterHandleUp"]["handleUpFrame"])
        self.assertEqual(res["afterSlideRight"], {"open": False, "closeCount": 2, "anims": 0})
        self.assertEqual(res["leakedListeners"], 0)

    def test_swipe_row_group_and_desktop_inert(self):
        script = f"""
{self._dom_harness_js()}
import {{ attachSwipeRow, createGestureRouter, createSwipeRowGroup }} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844 }});
const router = createGestureRouter({{ doc: env.doc }});
const scrollEl = env.el("div", {{ classes: ["drawer-body"] }});
const host = env.el("div", {{ classes: ["chats-list"] }});
scrollEl.append(host);

let swipeEnabled = true;
const group = createSwipeRowGroup({{ router, host, scrollEl, revealWidth: 104 }});

function makeRow(name) {{
  const row = env.el("div", {{ classes: ["list-item"] }});
  const actions = env.el("div", {{ classes: ["list-item__actions"] }});
  const front = env.el("div", {{ classes: ["list-item__front"] }});
  const mainBtn = env.el("button", {{ classes: ["list-item__main"] }});
  const toggle = env.el("button", {{ classes: ["list-item__more"] }});
  front.append(mainBtn, toggle);
  row.append(actions, front);
  host.append(row);
  let selects = 0;
  mainBtn.addEventListener("click", () => {{ selects++; }});
  const ctrl = attachSwipeRow({{ group, row, front, actions, toggle, enabled: () => swipeEnabled }});
  return {{ name, row, actions, front, mainBtn, toggle, ctrl, getSelects: () => selects }};
}}

const rowA = makeRow("A");
const rowB = makeRow("B");

const initialInertTouch = rowA.actions.inert;

function dragRow(target, dx, dt = 40, endWait = 60) {{
  env.doc.dispatch("pointerdown", {{ target, clientX: 280, clientY: 200, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
  env.doc.dispatch("pointermove", {{ target, clientX: 280 + dx, clientY: 202, pointerType: "touch", pointerId: 1, timeStamp: env.advance(dt) }});
  env.flushRaf();
  env.doc.dispatch("pointerup", {{ target, clientX: 280 + dx, clientY: 202, pointerType: "touch", pointerId: 1, timeStamp: env.advance(endWait) }});
  rowA.front.finishAllAnimations();
  rowB.front.finishAllAnimations();
}}

// 1. Short slow swipe (-30px) snaps closed
dragRow(rowA.mainBtn, -30, 120, 60);
const afterShort = {{ openA: rowA.ctrl.isOpen(), inertA: rowA.actions.inert }};

// 2. Swipe left -64px opens row A
dragRow(rowA.mainBtn, -64, 100, 60);
const afterOpenA = {{
  openA: rowA.ctrl.isOpen(),
  revealedA: rowA.row.hasAttribute("data-revealed"),
  inertA: rowA.actions.inert,
  expandedA: rowA.toggle.getAttribute("aria-expanded"),
  animsA: rowA.front.getAnimations().length,
}};

// 3. Tapping exposed row A front closes tray WITHOUT selecting chat
const frontTap = rowA.front.dispatch("click", {{ target: rowA.mainBtn, detail: 1 }});
rowA.front.finishAllAnimations();
const afterTapExposed = {{
  openA: rowA.ctrl.isOpen(),
  tapStopped: frontTap.defaultPrevented && frontTap.propagationStopped,
  selectsA: rowA.getSelects(),
}};

// 4. Fast flick left (-25px in 30ms => -0.83 px/ms) opens row A, then opening row B closes row A (singleton)
dragRow(rowA.mainBtn, -25, 30, 10);
const flickOpenedA = rowA.ctrl.isOpen();
dragRow(rowB.mainBtn, -70, 80, 60);
const singletonState = {{ openA: rowA.ctrl.isOpen(), openB: rowB.ctrl.isOpen() }};

// 5. Scroll closes row B
scrollEl.dispatch("scroll");
rowB.front.finishAllAnimations();
const afterScroll = rowB.ctrl.isOpen();

// 6. Toggle opens row B, Escape closes it
rowB.toggle.dispatch("click");
rowB.front.finishAllAnimations();
const toggleOpenedB = rowB.ctrl.isOpen();
env.win.dispatch("keydown", {{ key: "Escape" }});
rowB.front.finishAllAnimations();
const escClosedB = !rowB.ctrl.isOpen();

// 7. Overswipe left past 104px rubber-bands within 114px (never auto-deletes)
env.doc.dispatch("pointerdown", {{ target: rowA.mainBtn, clientX: 300, clientY: 200, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: rowA.mainBtn, clientX: 50, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(40) }});
env.flushRaf();
const overswipeTransform = rowA.front.getAnimations()[0]?.keyframes?.[0]?.transform;
env.doc.dispatch("pointerup", {{ target: rowA.mainBtn, clientX: 50, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(60) }});
rowA.front.finishAllAnimations();

// 8. Fine-pointer desktop mode (enabled() === false) keeps actions.inert === false!
swipeEnabled = false;
env.setFinePointer(true);
const desktopInertA = rowA.actions.inert;
const desktopInertB = rowB.actions.inert;
const desktopOpenA = rowA.ctrl.isOpen();
rowA.ctrl.reset();
const desktopInertAfterReset = rowA.actions.inert;

group.destroy();
router.destroy();

print(JSON.stringify({{
  initialInertTouch,
  afterShort,
  afterOpenA,
  afterTapExposed,
  flickOpenedA,
  singletonState,
  afterScroll,
  toggleOpenedB,
  escClosedB,
  overswipeTransform,
  desktopInertA,
  desktopInertB,
  desktopOpenA,
  desktopInertAfterReset,
  leakedListeners: env.doc.listenerCount() + env.win.listenerCount() + scrollEl.listenerCount() + rowA.front.listenerCount() + rowA.toggle.listenerCount(),
  leakedAnims: rowA.front.getAnimations().length + rowB.front.getAnimations().length,
}}));
"""
        res = self._run_jsc(script)
        self.assertTrue(res["initialInertTouch"])
        self.assertEqual(res["afterShort"], {"openA": False, "inertA": True})
        self.assertEqual(res["afterOpenA"], {
            "openA": True,
            "revealedA": True,
            "inertA": False,
            "expandedA": "true",
            "animsA": 0,
        })
        self.assertEqual(res["afterTapExposed"], {"openA": False, "tapStopped": True, "selectsA": 0})
        self.assertTrue(res["flickOpenedA"])
        self.assertEqual(res["singletonState"], {"openA": False, "openB": True})
        self.assertFalse(res["afterScroll"])
        self.assertTrue(res["toggleOpenedB"])
        self.assertTrue(res["escClosedB"])
        self.assertRegex(res["overswipeTransform"], r"^translate3d\(-113\.9\d*px, 0, 0\)$")
        self.assertFalse(res["desktopInertA"])
        self.assertFalse(res["desktopInertB"])
        self.assertFalse(res["desktopOpenA"])
        self.assertFalse(res["desktopInertAfterReset"])
        self.assertEqual(res["leakedListeners"], 0)
        self.assertEqual(res["leakedAnims"], 0)

    def test_viewport_controller_and_tactile_press(self):
        script = f"""
{self._dom_harness_js()}
import {{ createViewportController, observeReducedMotion }} from "{VIEWPORT_JS.as_posix()}";
import {{ attachTactilePress }} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844, dpr: 3, fieldSizing: false }});
const shell = env.el("div", {{ id: "app" }});
const log = env.el("main", {{ id: "log" }});
log.scrollHeight = 1200;
log.clientHeight = 500;
log.scrollTop = 690; // gap=10 < 32 => pinned at bottom
const tail = env.el("div", {{ classes: ["chat-tail"] }});
const dock = env.el("div", {{ id: "composer-root" }});
dock._paddingBottom = "34px";
const form = env.el("form", {{ id: "form" }});
const input = env.el("textarea", {{ id: "input" }});
input.clientWidth = 270;
const sendBtn = env.el("button", {{ id: "send", classes: ["btn", "btn--primary", "btn--round"] }});
const disabledBtn = env.el("button", {{ classes: ["btn"] }});
disabledBtn.disabled = true;
const pillBtn = env.el("button", {{ classes: ["composer-pill"] }});
form.append(input, sendBtn, disabledBtn, pillBtn);
dock.append(form);
shell.append(log, dock);

const observedMotion = [];
const unsubMotion = observeReducedMotion((m) => observedMotion.push(m), env.win);

const vp = createViewportController({{
  win: env.win,
  shell,
  dock,
  form,
  input,
  log,
  tail,
}});

// Initial state: 0 animations, 1 adopted sheet
const initialAnims = dock.getAnimations().length + tail.getAnimations().length;
const initialSheets = env.doc.adoptedStyleSheets.length;

// 1. iPhone software keyboard appears (V=501, offsetTop=43 => lift=276)
env.doc.activeElement = input;
env.vv.height = 501;
env.vv.offsetTop = 43;
env.vv.dispatch("resize");
env.flushRaf();
const kbOffset = vp.getOffset();
const kbOpenAttr = shell.hasAttribute("data-keyboard-open");
const dockFrame = dock.getAnimations()[0]?.keyframes?.[0]?.transform;
const tailFrame = tail.getAnimations()[0]?.keyframes?.[0]?.transform;
const sheetCss = env.doc.adoptedStyleSheets[0]?.text || "";
const logPinned = log.scrollTop === log.scrollHeight;

// 2. Deadband (< 0.5px jitter) does NOT churn setKeyframes
const prevDockUpdates = dock._setKeyframesCalls;
env.vv.offsetTop = 43.2;
env.vv.dispatch("scroll");
env.flushRaf();
const deadbandSkipped = dock._setKeyframesCalls === prevDockUpdates;

// 3. Pinch-zoom freezes offset
env.vv.scale = 1.5;
env.vv.height = 320;
env.vv.dispatch("resize");
env.flushRaf();
const pinchFrozenOffset = vp.getOffset();
env.vv.scale = 1;

// 4. Compact viewport (<360px) sets data-compact-viewport and caps rows fallback at 3
env.vv.height = 320;
env.vv.offsetTop = 0;
input.value = "a\\nb\\nc\\nd\\ne";
input.dispatch("input");
env.flushRaf();
const compactAttr = shell.hasAttribute("data-compact-viewport");
const compactRows = input.rows;

// 5. Keyboard dismisses -> 2 zero-offset frames cancel WAAPI animations cleanly
env.doc.activeElement = null;
env.vv.height = 844;
env.vv.offsetTop = 0;
env.vv.dispatch("resize");
env.flushRaf(); // frame 1 (offset 0, schedules follow-up frame 2)
env.flushRaf(); // frame 2 -> cancels animations!
const afterDismissAnims = dock.getAnimations().length + tail.getAnimations().length;
const afterDismissOffset = vp.getOffset();
const afterDismissKbAttr = shell.hasAttribute("data-keyboard-open");

// 6. Tactile press micro-scale, disabled skip, drag cancel, reduced motion skip
const press = attachTactilePress({{ root: shell }});
env.doc.dispatch("pointerdown", {{ target: sendBtn, clientX: 10, clientY: 10, pointerType: "touch", pointerId: 1, isPrimary: true }});
// root is shell, dispatch on shell for pointerdown
shell.dispatch("pointerdown", {{ target: sendBtn, clientX: 10, clientY: 10, pointerType: "touch", pointerId: 1, isPrimary: true }});
const sendDownScale = sendBtn.getAnimations()[0]?.keyframes?.[1]?.transform;
sendBtn.finishAllAnimations();
env.doc.dispatch("pointerup", {{ target: sendBtn, clientX: 10, clientY: 10, pointerType: "touch", pointerId: 1 }});
sendBtn.finishAllAnimations();
const sendAfterUpAnims = sendBtn.getAnimations().length;

// Drag > 8px cancels press
shell.dispatch("pointerdown", {{ target: pillBtn, clientX: 50, clientY: 50, pointerType: "touch", pointerId: 1, isPrimary: true }});
const pillPressed = pillBtn.getAnimations().length === 1;
env.doc.dispatch("pointermove", {{ target: pillBtn, clientX: 70, clientY: 50, pointerType: "touch", pointerId: 1 }});
const pillCancelledOnDrag = pillBtn.getAnimations().length === 0;

// Disabled button ignored
shell.dispatch("pointerdown", {{ target: disabledBtn, clientX: 20, clientY: 20, pointerType: "touch", pointerId: 1, isPrimary: true }});
const disabledAnims = disabledBtn.getAnimations().length;

// Reduced motion observer & press skip
env.setReduced(true);
shell.dispatch("pointerdown", {{ target: sendBtn, clientX: 10, clientY: 10, pointerType: "touch", pointerId: 1, isPrimary: true }});
const reducedPressAnims = sendBtn.getAnimations().length;
unsubMotion();
env.setReduced(false);

// Full teardown leaves 0 leaks
press.destroy();
press.destroy();
vp.destroy();
vp.destroy();

print(JSON.stringify({{
  initialAnims,
  initialSheets,
  kbOffset,
  kbOpenAttr,
  dockFrame,
  tailFrame,
  sheetCss,
  logPinned,
  deadbandSkipped,
  pinchFrozenOffset,
  compactAttr,
  compactRows,
  afterDismissAnims,
  afterDismissOffset,
  afterDismissKbAttr,
  sendDownScale,
  sendAfterUpAnims,
  pillPressed,
  pillCancelledOnDrag,
  disabledAnims,
  reducedPressAnims,
  observedMotion,
  sheetsAfterDestroy: env.doc.adoptedStyleSheets.length,
  roDisconnected: MockResizeObserver.instances.every((ro) => ro.disconnected),
  leakedListeners: env.win.listenerCount() + env.doc.listenerCount() + env.vv.listenerCount() + shell.listenerCount() + input.listenerCount() + env.mqListenerCount("(prefers-reduced-motion: reduce)"),
  leakedAnims: dock.getAnimations().length + tail.getAnimations().length + sendBtn.getAnimations().length + pillBtn.getAnimations().length,
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["initialAnims"], 0)
        self.assertEqual(res["initialSheets"], 1)
        self.assertEqual(res["kbOffset"], 276)
        self.assertTrue(res["kbOpenAttr"])
        self.assertEqual(res["dockFrame"], "translate3d(0, -276px, 0)")
        self.assertEqual(res["tailFrame"], "translate3d(0, 276px, 0)")
        self.assertIn("--kb-offset: 276px", res["sheetCss"])
        self.assertIn("--vvh: 501px", res["sheetCss"])
        self.assertTrue(res["logPinned"])
        self.assertTrue(res["deadbandSkipped"])
        self.assertEqual(res["pinchFrozenOffset"], 276)
        self.assertTrue(res["compactAttr"])
        self.assertEqual(res["compactRows"], 3)
        self.assertEqual(res["afterDismissAnims"], 0)
        self.assertEqual(res["afterDismissOffset"], 0)
        self.assertFalse(res["afterDismissKbAttr"])
        self.assertEqual(res["sendDownScale"], "scale(0.9)")
        self.assertEqual(res["sendAfterUpAnims"], 0)
        self.assertTrue(res["pillPressed"])
        self.assertTrue(res["pillCancelledOnDrag"])
        self.assertEqual(res["disabledAnims"], 0)
        self.assertEqual(res["reducedPressAnims"], 0)
        self.assertEqual(res["observedMotion"], [True])
        self.assertEqual(res["sheetsAfterDestroy"], 0)
        self.assertTrue(res["roDisconnected"])
        self.assertEqual(res["leakedListeners"], 0)
        self.assertEqual(res["leakedAnims"], 0)

    def test_mobile_sheet_body_and_swipe_row_touch_arbitration_and_left_slide(self):
        script = f"""
{self._dom_harness_js()}
import {{
  attachDrawerGestures,
  attachSwipeRow,
  createGestureRouter,
  createSwipeRowGroup,
}} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844 }});
const router = createGestureRouter({{ doc: env.doc }});

let sheetMode = true;
let open = true;
let closeCount = 0;

const layer = env.el("div", {{ id: "chats-drawer" }});
const backdrop = env.el("div");
const panel = env.el("div");
panel._rect = {{ left: 0, top: 100, right: 390, bottom: 844, width: 390, height: 744 }};
const handle = env.el("div");
const header = env.el("div");
const body = env.el("div");
const host = env.el("div");
const row = env.el("div", {{ classes: ["list-item"] }});
const actions = env.el("div", {{ classes: ["list-item__actions"] }});
const front = env.el("div", {{ classes: ["list-item__front"] }});
const mainBtn = env.el("button", {{ classes: ["list-item__main"] }});
front.append(mainBtn);
row.append(actions, front);
host.append(row);
body.append(host);
panel.append(handle, header, body);
layer.append(backdrop, panel);

const drawerGestures = attachDrawerGestures({{
  router,
  layer,
  panel,
  backdrop,
  handle,
  header,
  body,
  side: "left",
  isSheet: () => sheetMode,
  isOpen: () => open,
  requestClose: () => {{
    closeCount++;
    open = false;
    drawerGestures.closeAnimated({{ onFinish: () => {{ layer.hidden = true; }} }});
  }},
}});

const group = createSwipeRowGroup({{ router, host, scrollEl: body, revealWidth: 104 }});
const rowCtrl = attachSwipeRow({{ group, row, front, actions, enabled: () => true }});

function touchBody(target, pts, dt = 30) {{
  env.doc.dispatch("pointerdown", {{ target, clientX: pts[0][0], clientY: pts[0][1], pointerType: "touch", pointerId: 5, isPrimary: true, timeStamp: env.advance(10) }});
  body.dispatch("touchstart", {{
    target,
    touches: [{{ identifier: 5, clientX: pts[0][0], clientY: pts[0][1], target }}],
    changedTouches: [{{ identifier: 5, clientX: pts[0][0], clientY: pts[0][1], target }}],
    timeStamp: env.now(),
  }});
  for (let i = 1; i < pts.length; i++) {{
    body.dispatch("touchmove", {{
      target,
      touches: [{{ identifier: 5, clientX: pts[i][0], clientY: pts[i][1], target }}],
      changedTouches: [{{ identifier: 5, clientX: pts[i][0], clientY: pts[i][1], target }}],
      timeStamp: env.advance(dt),
    }});
    env.flushRaf();
  }}
  const last = pts[pts.length - 1];
  body.dispatch("touchend", {{
    target,
    touches: [],
    changedTouches: [{{ identifier: 5, clientX: last[0], clientY: last[1], target }}],
    timeStamp: env.advance(60),
  }});
  env.doc.dispatch("pointerup", {{ target, clientX: last[0], clientY: last[1], pointerType: "touch", pointerId: 5, timeStamp: env.now() }});
  front.finishAllAnimations();
  panel.finishAllAnimations();
  backdrop.finishAllAnimations();
}}

// 1. Horizontal touch swipe left on .list-item__main inside mobile sheet body reveals row (priority 80) without dismissing sheet
touchBody(mainBtn, [[280, 260], [210, 262]]);
const afterRowReveal = {{ rowOpen: rowCtrl.isOpen(), sheetOpen: open, closeCount }};

// 2. Horizontal touch swipe right on open row (priority 90) closes row tray cleanly
touchBody(mainBtn, [[180, 260], [250, 262]]);
const afterRowClose = {{ rowOpen: rowCtrl.isOpen(), sheetOpen: open, closeCount }};

// 3. Vertical touch swipe down on .list-item__main at scrollTop=0 dismisses mobile sheet (priority 60)
body.scrollTop = 0;
touchBody(mainBtn, [[200, 260], [202, 500]]);
const afterRowVerticalDismiss = {{ rowOpen: rowCtrl.isOpen(), sheetOpen: open, closeCount }};

// 4. Desktop left slide-over drawer: swipe right rubber-bands <= 18px, swipe left dismisses
sheetMode = false;
open = true;
panel._rect = {{ left: 0, top: 0, right: 340, bottom: 800, width: 340, height: 800 }};
drawerGestures.openAnimated({{ instant: true }});
env.doc.dispatch("pointerdown", {{ target: header, clientX: 160, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: header, clientX: 280, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(40) }});
env.flushRaf();
const inwardTransform = panel.getAnimations()[0]?.keyframes?.[0]?.transform;
env.doc.dispatch("pointerup", {{ target: header, clientX: 280, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(60) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const stillOpenAfterInward = open;

env.doc.dispatch("pointerdown", {{ target: header, clientX: 220, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, isPrimary: true, timeStamp: env.advance(20) }});
env.doc.dispatch("pointermove", {{ target: header, clientX: 80, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(40) }});
env.flushRaf();
env.doc.dispatch("pointerup", {{ target: header, clientX: 80, clientY: 30, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(16) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const closedAfterLeftSwipe = !open;

group.destroy();
drawerGestures.destroy();
router.destroy();

print(JSON.stringify({{
  afterRowReveal,
  afterRowClose,
  afterRowVerticalDismiss,
  inwardTransform,
  stillOpenAfterInward,
  closedAfterLeftSwipe,
  leakedAnims: panel.getAnimations().length + backdrop.getAnimations().length + front.getAnimations().length,
  leakedListeners: env.doc.listenerCount() + env.win.listenerCount() + body.listenerCount(),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["afterRowReveal"], {"rowOpen": True, "sheetOpen": True, "closeCount": 0})
        self.assertEqual(res["afterRowClose"], {"rowOpen": False, "sheetOpen": True, "closeCount": 0})
        self.assertEqual(res["afterRowVerticalDismiss"], {"rowOpen": False, "sheetOpen": False, "closeCount": 1})
        match = re.match(r"^translate3d\(([-0-9.]+)px, 0, 0\)$", res["inwardTransform"])
        self.assertIsNotNone(match)
        self.assertGreater(float(match.group(1)), 0)
        self.assertLessEqual(float(match.group(1)), 18.0)
        self.assertTrue(res["stillOpenAfterInward"])
        self.assertTrue(res["closedAfterLeftSwipe"])
        self.assertEqual(res["leakedAnims"], 0)
        self.assertEqual(res["leakedListeners"], 0)

    def test_fast_release_before_raf_commits_without_dropping_position(self):
        script = f"""
{self._dom_harness_js()}
import {{
  attachDrawerGestures,
  attachSwipeRow,
  createGestureRouter,
  createSwipeRowGroup,
}} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 1280, height: 800 }});
const router = createGestureRouter({{ doc: env.doc }});

// 1. 160px wide right drawer dismissal released BEFORE rAF flush
let wideOpen = true;
let wideClosed = 0;
const wideLayer = env.el("div");
const widePanel = env.el("div");
widePanel._rect = {{ left: 850, top: 0, right: 1280, bottom: 800, width: 430, height: 800 }};
const wideHeader = env.el("div");
const wideBody = env.el("div");
widePanel.append(wideHeader, wideBody);
wideLayer.append(widePanel);
const wideGestures = attachDrawerGestures({{
  router,
  layer: wideLayer,
  panel: widePanel,
  header: wideHeader,
  body: wideBody,
  side: "right",
  isSheet: () => false,
  isOpen: () => wideOpen,
  requestClose: () => {{ wideClosed++; wideOpen = false; wideGestures.closeAnimated(); }},
}});

// Lock at dx=+10, then jump to dx=+160 and release immediately WITHOUT flushRaf()
env.doc.dispatch("pointerdown", {{ target: wideHeader, clientX: 900, clientY: 20, pointerType: "mouse", button: 0, pointerId: 1, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: wideHeader, clientX: 910, clientY: 20, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(60) }});
env.doc.dispatch("pointermove", {{ target: wideHeader, clientX: 1060, clientY: 20, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(80) }});
env.doc.dispatch("pointerup", {{ target: wideHeader, clientX: 1060, clientY: 20, pointerType: "mouse", button: 0, pointerId: 1, timeStamp: env.advance(60) }});
widePanel.finishAllAnimations();
const wideDismissedBeforeRaf = !wideOpen && wideClosed === 1;

// pointercancel must NEVER commit even at 160px
wideOpen = true;
wideGestures.openAnimated({{ instant: true }});
env.doc.dispatch("pointerdown", {{ target: wideHeader, clientX: 900, clientY: 20, pointerType: "mouse", button: 0, pointerId: 2, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: wideHeader, clientX: 910, clientY: 20, pointerType: "mouse", button: 0, pointerId: 2, timeStamp: env.advance(60) }});
env.doc.dispatch("pointermove", {{ target: wideHeader, clientX: 1060, clientY: 20, pointerType: "mouse", button: 0, pointerId: 2, timeStamp: env.advance(60) }});
env.doc.dispatch("pointercancel", {{ target: wideHeader, clientX: 1060, clientY: 20, pointerType: "mouse", button: 0, pointerId: 2, timeStamp: env.advance(10) }});
widePanel.finishAllAnimations();
const cancelDidNotCommit = wideOpen && wideClosed === 1;

// 2. 200px mobile sheet dismissal released BEFORE rAF flush
let sheetOpen = true;
let sheetClosed = 0;
const sheetLayer = env.el("div");
const sheetPanel = env.el("div");
sheetPanel._rect = {{ left: 0, top: 100, right: 390, bottom: 844, width: 390, height: 744 }};
const sheetHandle = env.el("div");
const sheetBody = env.el("div");
sheetPanel.append(sheetHandle, sheetBody);
sheetLayer.append(sheetPanel);
const sheetGestures = attachDrawerGestures({{
  router,
  layer: sheetLayer,
  panel: sheetPanel,
  handle: sheetHandle,
  body: sheetBody,
  isSheet: () => true,
  isOpen: () => sheetOpen,
  requestClose: () => {{ sheetClosed++; sheetOpen = false; sheetGestures.closeAnimated(); }},
}});

env.doc.dispatch("pointerdown", {{ target: sheetHandle, clientX: 195, clientY: 120, pointerType: "touch", pointerId: 3, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: sheetHandle, clientX: 195, clientY: 130, pointerType: "touch", pointerId: 3, timeStamp: env.advance(60) }});
env.doc.dispatch("pointermove", {{ target: sheetHandle, clientX: 195, clientY: 320, pointerType: "touch", pointerId: 3, timeStamp: env.advance(80) }});
env.doc.dispatch("pointerup", {{ target: sheetHandle, clientX: 195, clientY: 320, pointerType: "touch", pointerId: 3, timeStamp: env.advance(60) }});
sheetPanel.finishAllAnimations();
const sheetDismissedBeforeRaf = !sheetOpen && sheetClosed === 1;

// 3. 70px Chats row reveal released BEFORE rAF flush
const host = env.el("div");
const row = env.el("div", {{ classes: ["list-item"] }});
const actions = env.el("div", {{ classes: ["list-item__actions"] }});
const front = env.el("div", {{ classes: ["list-item__front"] }});
const mainBtn = env.el("button", {{ classes: ["list-item__main"] }});
front.append(mainBtn);
row.append(actions, front);
host.append(row);
const group = createSwipeRowGroup({{ router, host, revealWidth: 104 }});
const rowCtrl = attachSwipeRow({{ group, row, front, actions, enabled: () => true }});

env.doc.dispatch("pointerdown", {{ target: mainBtn, clientX: 280, clientY: 200, pointerType: "touch", pointerId: 4, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: mainBtn, clientX: 270, clientY: 200, pointerType: "touch", pointerId: 4, timeStamp: env.advance(60) }});
env.doc.dispatch("pointermove", {{ target: mainBtn, clientX: 210, clientY: 200, pointerType: "touch", pointerId: 4, timeStamp: env.advance(80) }});
env.doc.dispatch("pointerup", {{ target: mainBtn, clientX: 210, clientY: 200, pointerType: "touch", pointerId: 4, timeStamp: env.advance(60) }});
front.finishAllAnimations();
const rowOpenedBeforeRaf = rowCtrl.isOpen();

group.destroy();
sheetGestures.destroy();
wideGestures.destroy();
router.destroy();

print(JSON.stringify({{
  wideDismissedBeforeRaf,
  cancelDidNotCommit,
  sheetDismissedBeforeRaf,
  rowOpenedBeforeRaf,
}}));
"""
        res = self._run_jsc(script)
        self.assertTrue(res["wideDismissedBeforeRaf"])
        self.assertTrue(res["cancelDidNotCommit"])
        self.assertTrue(res["sheetDismissedBeforeRaf"])
        self.assertTrue(res["rowOpenedBeforeRaf"])

    def test_viewport_orientation_vvt_and_padding_reconciliation(self):
        script = f"""
{self._dom_harness_js()}
import {{ createViewportController, syncTextareaRows }} from "{VIEWPORT_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844, dpr: 3, fieldSizing: false }});
const shell = env.el("div", {{ id: "app" }});
const dock = env.el("div", {{ id: "composer-root" }});
dock._paddingBottom = "34px";
const form = env.el("form");
const input = env.el("textarea");
input.clientWidth = 260;
const tail = env.el("div");
form.append(input);
dock.append(form);
shell.append(dock);

// Simulate CSS collapsing dock padding to 10px when data-keyboard-open is set
const origSetAttr = shell.setAttribute.bind(shell);
const origRemAttr = shell.removeAttribute.bind(shell);
shell.setAttribute = (k, v) => {{
  origSetAttr(k, v);
  if (k === "data-keyboard-open") dock._paddingBottom = "10px";
}};
shell.removeAttribute = (k) => {{
  origRemAttr(k);
  if (k === "data-keyboard-open") dock._paddingBottom = "34px";
}};

const vp = createViewportController({{ win: env.win, shell, dock, form, input, tail }});

// Keyboard opens with offsetTop=43: padding collapses 34->10, lift recomputes to 300 (zero 14px under-lift!)
env.doc.activeElement = input;
env.vv.height = 501;
env.vv.offsetTop = 43;
env.vv.dispatch("resize");
env.flushRaf();
const liftAfterCollapse = vp.getOffset();
const cssWithVvt = env.doc.adoptedStyleSheets[0]?.text || "";

// Orientation change WHILE focused (portrait 844 -> landscape 390, no keyboard occlusion)
env.doc.documentElement.clientHeight = 390;
env.win.innerHeight = 390;
shell._rect = {{ left: 0, top: 0, right: 844, bottom: 390, width: 844, height: 390 }};
env.vv.height = 390;
env.vv.offsetTop = 0;
env.win.dispatch("orientationchange");
env.flushRaf();
env.flushRaf();
const afterRotateKbOpen = vp.isKeyboardOpen();
const afterRotateOffset = vp.getOffset();

// Standalone syncTextareaRows export
input.value = "line1\\nline2\\nline3\\nline4";
syncTextareaRows(input, {{ compact: false, win: env.win }});
const standaloneRows = input.rows;

vp.destroy();
print(JSON.stringify({{
  liftAfterCollapse,
  cssWithVvt,
  afterRotateKbOpen,
  afterRotateOffset,
  standaloneRows,
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["liftAfterCollapse"], 300)
        self.assertIn("--kb-offset: 300px", res["cssWithVvt"])
        self.assertIn("--vvh: 501px", res["cssWithVvt"])
        self.assertIn("--vvt: 43px", res["cssWithVvt"])
        self.assertFalse(res["afterRotateKbOpen"])
        self.assertEqual(res["afterRotateOffset"], 0)
        self.assertEqual(res["standaloneRows"], 4)

    def test_interrupted_swipe_continuity_and_immediate_inert(self):
        script = f"""
{self._dom_harness_js()}
import {{
  attachDrawerGestures,
  attachSwipeRow,
  createGestureRouter,
  createSwipeRowGroup,
}} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 390, height: 844 }});
const router = createGestureRouter({{ doc: env.doc }});

// 1. Row immediate inert on close start + smooth mid-close interruption at 50% (-52px)
const host = env.el("div");
const row = env.el("div", {{ classes: ["list-item"] }});
const actions = env.el("div", {{ classes: ["list-item__actions"] }});
const front = env.el("div", {{ classes: ["list-item__front"] }});
const mainBtn = env.el("button", {{ classes: ["list-item__main"] }});
front.append(mainBtn);
row.append(actions, front);
host.append(row);
const group = createSwipeRowGroup({{ router, host, revealWidth: 104 }});
const rowCtrl = attachSwipeRow({{ group, row, front, actions, enabled: () => true }});

rowCtrl.openAnimated({{ instant: true }});
const inertWhenOpen = actions.inert;
rowCtrl.closeAnimated(); // starts closing animation (not finished yet!)
const inertImmediatelyOnClose = actions.inert;

// Simulate rendered mid-close transform at -52px and grab left by -20px
front._computedTransform = "matrix(1, 0, 0, 1, -52, 0)";
env.doc.dispatch("pointerdown", {{ target: mainBtn, clientX: 240, clientY: 200, pointerType: "touch", pointerId: 1, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: mainBtn, clientX: 220, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(30) }});
env.flushRaf();
const interruptedRowFrame = front.getAnimations()[0]?.keyframes?.[0]?.transform;
env.doc.dispatch("pointerup", {{ target: mainBtn, clientX: 220, clientY: 200, pointerType: "touch", pointerId: 1, timeStamp: env.advance(60) }});
front.finishAllAnimations();
const rowReopenedSmoothly = rowCtrl.isOpen();

// 2. Drawer interrupted mid-open at 50% (y=372px) continues from 372px without jumping to 0
let open = true;
const layer = env.el("div");
const backdrop = env.el("div");
const panel = env.el("div");
panel._rect = {{ left: 0, top: 100, right: 390, bottom: 844, width: 390, height: 744 }};
const handle = env.el("div");
panel.append(handle);
layer.append(backdrop, panel);
const drawerGestures = attachDrawerGestures({{
  router,
  layer,
  panel,
  backdrop,
  handle,
  isSheet: () => true,
  isOpen: () => open,
  requestClose: () => {{ open = false; drawerGestures.closeAnimated(); }},
}});

drawerGestures.openAnimated();
panel._computedTransform = "matrix(1, 0, 0, 1, 0, 372)";
env.doc.dispatch("pointerdown", {{ target: handle, clientX: 195, clientY: 480, pointerType: "touch", pointerId: 2, isPrimary: true, timeStamp: env.advance(10) }});
env.doc.dispatch("pointermove", {{ target: handle, clientX: 195, clientY: 500, pointerType: "touch", pointerId: 2, timeStamp: env.advance(30) }});
env.flushRaf();
const interruptedDrawerFrame = panel.getAnimations()[0]?.keyframes?.[0]?.transform;
env.doc.dispatch("pointerup", {{ target: handle, clientX: 195, clientY: 500, pointerType: "touch", pointerId: 2, timeStamp: env.advance(60) }});
panel.finishAllAnimations();
backdrop.finishAllAnimations();
const drawerDismissedFromMidAir = !open;

group.destroy();
drawerGestures.destroy();
router.destroy();

print(JSON.stringify({{
  inertWhenOpen,
  inertImmediatelyOnClose,
  interruptedRowFrame,
  rowReopenedSmoothly,
  interruptedDrawerFrame,
  drawerDismissedFromMidAir,
}}));
"""
        res = self._run_jsc(script)
        self.assertFalse(res["inertWhenOpen"])
        self.assertTrue(res["inertImmediatelyOnClose"])
        self.assertEqual(res["interruptedRowFrame"], "translate3d(-72px, 0, 0)")
        self.assertTrue(res["rowReopenedSmoothly"])
        self.assertEqual(res["interruptedDrawerFrame"], "translate3d(0, 392px, 0)")
        self.assertTrue(res["drawerDismissedFromMidAir"])

    def test_webkit_breakpoint_dialog_escape_label_press_and_live_reduced_motion(self):
        script = f"""
{self._dom_harness_js()}
import {{
  attachDrawerGestures,
  attachSwipeRow,
  attachTactilePress,
  createGestureRouter,
  createSwipeRowGroup,
}} from "{GESTURES_JS.as_posix()}";

const env = createMockEnv({{ width: 1280, height: 800 }});
const router = createGestureRouter({{ doc: env.doc }});

// 1. Wide desktop (>=768px) mounts 0 non-passive touch listeners on .drawer-body; crossing 767/768 reconciles
let isSheet = false;
let open = true;
const layer = env.el("div");
const panel = env.el("div");
const body = env.el("div");
const inner = env.el("div");
body.append(inner);
panel.append(body);
layer.append(panel);

const gestures = attachDrawerGestures({{
  router,
  layer,
  panel,
  body,
  side: "right",
  isSheet: () => isSheet,
  isOpen: () => open,
  requestClose: () => {{ open = false; gestures.closeAnimated(); }},
}});

const wideBodyTouchListeners = body.listenerCount("touchmove");
isSheet = true;
env.win.dispatch("resize");
const mobileBodyTouchListeners = body.listenerCount("touchmove");

// Recheck scrollTop on lock (if scrollTop becomes >0 after touchstart, body dismiss refuses to lock)
body.scrollTop = 0;
body.dispatch("touchstart", {{
  target: inner,
  touches: [{{ identifier: 7, clientX: 195, clientY: 200, target: inner }}],
  changedTouches: [{{ identifier: 7, clientX: 195, clientY: 200, target: inner }}],
  timeStamp: env.advance(10),
}});
body.scrollTop = 25;
body.dispatch("touchmove", {{
  target: inner,
  touches: [{{ identifier: 7, clientX: 195, clientY: 320, target: inner }}],
  changedTouches: [{{ identifier: 7, clientX: 195, clientY: 320, target: inner }}],
  timeStamp: env.advance(40),
}});
body.dispatch("touchend", {{
  target: inner,
  touches: [],
  changedTouches: [{{ identifier: 7, clientX: 195, clientY: 320, target: inner }}],
  timeStamp: env.advance(20),
}});
const scrolledMidGestureDidNotDismiss = open;

isSheet = false;
env.win.dispatch("resize");
const wideAfterReturnListeners = body.listenerCount("touchmove");

// 2. Open dialog[open] prevents swipe-row capture Escape from stealing Escape
const host = env.el("div");
const row = env.el("div", {{ classes: ["list-item"] }});
const actions = env.el("div", {{ classes: ["list-item__actions"] }});
const front = env.el("div", {{ classes: ["list-item__front"] }});
const mainBtn = env.el("button", {{ classes: ["list-item__main"] }});
front.append(mainBtn);
row.append(actions, front);
host.append(row);
const group = createSwipeRowGroup({{ router, host, revealWidth: 104 }});
const rowCtrl = attachSwipeRow({{ group, row, front, actions, enabled: () => true }});
rowCtrl.openAnimated({{ instant: true }});

env.doc._openDialog = true;
const escWithDialog = env.win.dispatch("keydown", {{ key: "Escape" }});
const rowStillOpenWithDialog = rowCtrl.isOpen() && !escWithDialog.defaultPrevented;
env.doc._openDialog = false;

// 3. Tactile press targets .effort-label / .seg-tab__label without distorting outer button rect
const root = env.el("div");
const effortBtn = env.el("button", {{ classes: ["effort-step"] }});
const effortLabel = env.el("span", {{ classes: ["effort-label"] }});
effortBtn.append(effortLabel);
root.append(effortBtn);
const press = attachTactilePress({{ root }});
root.dispatch("pointerdown", {{ target: effortBtn, clientX: 40, clientY: 40, pointerType: "touch", pointerId: 1, isPrimary: true }});
const outerBtnAnims = effortBtn.getAnimations().length;
const innerLabelAnims = effortLabel.getAnimations().length;

// 4. Live prefers-reduced-motion settles active drawer & row animations + cancels press
let drawerFinishCount = 0;
gestures.closeAnimated({{ onFinish: () => {{ drawerFinishCount++; }} }});
rowCtrl.closeAnimated();
env.setReduced(true);
const afterLiveReduced = {{
  drawerFinishCount,
  rowClosed: !rowCtrl.isOpen(),
  remainingAnims: panel.getAnimations().length + front.getAnimations().length + effortLabel.getAnimations().length,
}};

press.destroy();
group.destroy();
gestures.destroy();
router.destroy();

print(JSON.stringify({{
  wideBodyTouchListeners,
  mobileBodyTouchListeners,
  scrolledMidGestureDidNotDismiss,
  wideAfterReturnListeners,
  rowStillOpenWithDialog,
  outerBtnAnims,
  innerLabelAnims,
  afterLiveReduced,
  leakedListeners: env.doc.listenerCount() + env.win.listenerCount() + body.listenerCount() + env.mqListenerCount("(prefers-reduced-motion: reduce)") + env.mqListenerCount("(max-width: 767px)"),
}}));
"""
        res = self._run_jsc(script)
        self.assertEqual(res["wideBodyTouchListeners"], 0)
        self.assertEqual(res["mobileBodyTouchListeners"], 1)
        self.assertTrue(res["scrolledMidGestureDidNotDismiss"])
        self.assertEqual(res["wideAfterReturnListeners"], 0)
        self.assertTrue(res["rowStillOpenWithDialog"])
        self.assertEqual(res["outerBtnAnims"], 0)
        self.assertEqual(res["innerLabelAnims"], 1)
        self.assertEqual(res["afterLiveReduced"], {
            "drawerFinishCount": 1,
            "rowClosed": True,
            "remainingAnims": 0,
        })
        self.assertEqual(res["leakedListeners"], 0)


if __name__ == "__main__":
    unittest.main()
