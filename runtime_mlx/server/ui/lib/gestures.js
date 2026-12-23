/**
 * Zero-dependency, 60/120fps, strict-CSP mobile gesture arbitration, drawer physics,
 * swipe-to-reveal row trays, and tactile press feedback.
 * Zero top-level browser global reads so module evaluation stays safe in JSC.
 */

import { createMotionSlot, observeReducedMotion, prefersReducedMotion } from "./viewport.js";

const SLOP_PX = 8;
const AXIS_RATIO = 1.5;
const AMBIGUOUS_LIMIT_PX = 16;
const VELOCITY_WINDOW_MS = 80;
const VELOCITY_MIN_SPAN_MS = 8;
const VELOCITY_EXPIRY_MS = 50;
const VELOCITY_CLAMP = 2.5;
const MAX_SAMPLES = 12;
const CLICK_SUPPRESS_MS = 350;
const CLICK_SUPPRESS_RADIUS_PX = 24;
const SPRING_SAMPLES = 33;

const EDGE_MAX_START_X = 44;
const EDGE_OPPOSITE_RESERVE = 24;
const EDGE_COMMIT_RATIO = 0.38;
const EDGE_FLICK_VELOCITY = 0.55;
const EDGE_FLICK_MIN_PX = 16;
const EDGE_OVERTRAVEL_LIMIT = 16;
const EDGE_FADE_PX = 36;

const SHEET_COMMIT_RATIO = 0.28;
const SHEET_COMMIT_MAX_PX = 168;
const SHEET_FLICK_VELOCITY = 0.65;
const SHEET_FLICK_MIN_PX = 20;
const SHEET_UP_RESIST_LIMIT = 24;

const SLIDE_COMMIT_RATIO = 0.32;
const SLIDE_FLICK_VELOCITY = 0.6;
const SLIDE_FLICK_MIN_PX = 16;
const SLIDE_INWARD_LIMIT = 18;

const REVERSE_CANCEL_VELOCITY = -0.55;

const ROW_DEFAULT_REVEAL_PX = 104;
const ROW_OPEN_COMMIT_PX = 56;
const ROW_CLOSE_THRESHOLD_PX = 48;
const ROW_FLICK_VELOCITY = 0.45;
const ROW_FLICK_MIN_PX = 12;
const ROW_OVERTRAVEL_LIMIT = 10;

const DURATION_DRAWER_OPEN = 300;
const DURATION_DRAWER_CLOSE = 230;
const DURATION_DRAWER_CANCEL = 260;
const DURATION_ROW_OPEN = 210;
const DURATION_ROW_CLOSE = 180;
const DURATION_MIN_SETTLE = 140;

const EASE_PRESS_DOWN = "cubic-bezier(0.20, 0, 0, 1)";
const EASE_SPRING = "cubic-bezier(0.20, 0.88, 0.22, 1.08)";

const CONTROL_SELECTOR = [
  "input",
  "textarea",
  "select",
  "option",
  "a[href]",
  "summary",
  "[contenteditable]",
  "[role=slider]",
  "[role=radio]",
  "[role=tab]",
  ".list-item__actions",
  ".popover-panel",
  ".confirm-dialog",
  "[data-gesture-ignore]",
].join(",");

const PRESS_SPECS = [
  { selector: "#send, #stop", scale: 0.9, down: 75, up: 190 },
  { selector: ".btn--icon, .btn--round", scale: 0.91, down: 75, up: 170 },
  { selector: ".composer-pill, .pill-trigger", scale: 0.965, down: 80, up: 170 },
  { selector: ".effort-step, .seg-tab", scale: 0.96, down: 70, up: 150 },
  { selector: ".btn", scale: 0.97, down: 80, up: 160 },
];

const PRESS_ALL_SELECTOR = PRESS_SPECS.map((s) => s.selector).join(", ");

function clamp(n, low, high) {
  return Math.min(high, Math.max(low, n));
}

function nowMs(win) {
  if (typeof win?.performance?.now === "function") return win.performance.now();
  return Date.now();
}

function getEventPath(event, target) {
  if (typeof event?.composedPath === "function") {
    const path = event.composedPath();
    if (Array.isArray(path) && path.length) return path;
  }
  const path = [];
  let cur = target || event?.target || null;
  while (cur) {
    path.push(cur);
    cur = cur.parentNode || cur.parentElement || null;
  }
  return path;
}

function matchesSelector(node, selector) {
  return typeof node?.matches === "function" ? node.matches(selector) : false;
}

function closestMatch(node, selector) {
  if (typeof node?.closest === "function") return node.closest(selector);
  let cur = node;
  while (cur) {
    if (matchesSelector(cur, selector)) return cur;
    cur = cur.parentNode || cur.parentElement || null;
  }
  return null;
}

function containsNode(parent, child) {
  if (!parent || !child) return false;
  if (parent === child) return true;
  if (typeof parent.contains === "function") return parent.contains(child);
  let cur = child.parentNode || null;
  while (cur) {
    if (cur === parent) return true;
    cur = cur.parentNode || null;
  }
  return false;
}

function hasHorizontalScroller(path, boundary) {
  for (const node of path) {
    if (!node || node === boundary) break;
    if (matchesSelector(node, "[data-scroll-x]")) return true;
    if (matchesSelector(node, "pre, code")) {
      const box = closestMatch(node, "pre") || node;
      if (Number.isFinite(box.scrollWidth) && Number.isFinite(box.clientWidth) && box.scrollWidth > box.clientWidth + 1) {
        return true;
      }
    }
  }
  return false;
}

function isExemptTarget(path, boundary, { allowRowMain = false } = {}) {
  for (const node of path) {
    if (!node || node === boundary) break;
    if (matchesSelector(node, CONTROL_SELECTOR)) return true;
    if (matchesSelector(node, "button")) {
      if (allowRowMain && matchesSelector(node, ".list-item__main")) {
        if (node.disabled || node.getAttribute?.("aria-disabled") === "true") return true;
        continue;
      }
      return true;
    }
  }
  return false;
}

function hasExpandedTextSelection(win) {
  try {
    const sel = win?.getSelection?.();
    return Boolean(sel && !sel.isCollapsed && String(sel).length > 0);
  } catch {
    return false;
  }
}

function hasScrolledAncestor(target, boundary) {
  let cur = target;
  while (cur) {
    if (Number.isFinite(cur.scrollTop) && cur.scrollTop > 0) return true;
    if (cur === boundary) break;
    cur = cur.parentNode || cur.parentElement || null;
  }
  return false;
}

function sampleTranslate(el, win) {
  if (!el || typeof win?.getComputedStyle !== "function") return null;
  try {
    const tf = win.getComputedStyle(el)?.transform;
    if (!tf || tf === "none") return { x: 0, y: 0 };
    const MatrixCtor = win?.DOMMatrixReadOnly || globalThis.DOMMatrixReadOnly;
    if (typeof MatrixCtor === "function") {
      const m = new MatrixCtor(tf);
      if (Number.isFinite(m.m41) && Number.isFinite(m.m42)) {
        return { x: m.m41, y: m.m42 };
      }
    }
    const m3d = tf.match(/^matrix3d\(([^)]+)\)$/);
    if (m3d) {
      const parts = m3d[1].split(",").map(Number);
      if (parts.length === 16 && Number.isFinite(parts[12]) && Number.isFinite(parts[13])) {
        return { x: parts[12], y: parts[13] };
      }
    }
    const m2d = tf.match(/^matrix\(([^)]+)\)$/);
    if (m2d) {
      const parts = m2d[1].split(",").map(Number);
      if (parts.length === 6 && Number.isFinite(parts[4]) && Number.isFinite(parts[5])) {
        return { x: parts[4], y: parts[5] };
      }
    }
  } catch {
    // Fall back to tracked logical state.
  }
  return null;
}

function sampleOpacity(el, win, fallback) {
  if (!el || typeof win?.getComputedStyle !== "function") return fallback;
  try {
    const raw = parseFloat(win.getComputedStyle(el)?.opacity);
    if (Number.isFinite(raw)) return clamp(raw, 0, 1);
  } catch {
    // Fall back to tracked opacity.
  }
  return fallback;
}

function addManagedListener(cleanups, ac, target, type, fn, opts = false) {
  if (!target || typeof target.addEventListener !== "function") return;
  const capture = typeof opts === "boolean" ? opts : Boolean(opts?.capture);
  const listenerOpts = ac
    ? (typeof opts === "object" && opts !== null ? { ...opts, signal: ac.signal } : { capture, signal: ac.signal })
    : opts;
  target.addEventListener(type, fn, listenerOpts);
  cleanups.push(() => {
    try {
      target.removeEventListener(type, fn, capture);
    } catch {
      // Ignore cleanup failures on stubs.
    }
  });
}

function computeSettleDuration(base, remainingFraction, velocity) {
  const rem = clamp(Number.isFinite(remainingFraction) ? remainingFraction : 1, 0, 1);
  const speed = Math.min(Math.abs(Number.isFinite(velocity) ? velocity : 0), 1);
  return clamp(base * (0.55 + 0.45 * rem) - 36 * speed, DURATION_MIN_SETTLE, base);
}

/**
 * Asymptotic rubber-band resistance (initial slope 0.4, bounded by `limit`).
 */
export function rubberBand(distance, limit = 24) {
  const d = Number.isFinite(distance) ? Math.max(0, distance) : 0;
  const lim = Number.isFinite(limit) && limit > 0 ? limit : 24;
  if (d === 0) return 0;
  return lim * (1 - Math.exp((-0.4 * d) / lim));
}

/**
 * Normalised critically damped spring progress `t in [0, 1]` with velocity factor `b in [0, 8]`.
 */
export function springProgress(t, velocityFactor = 0) {
  const u = Number.isFinite(t) ? clamp(t, 0, 1) : 0;
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  const b = Number.isFinite(velocityFactor) ? clamp(velocityFactor, 0, 8) : 0;
  const response = (x) => 1 - (1 + (8 - b) * x) * Math.exp(-8 * x);
  const denom = response(1);
  return denom > 0 ? response(u) / denom : u;
}

/**
 * Computes recent pointer velocity in CSS px/ms over an 80ms sliding window.
 * Returns 0 when sample span < 8ms or last movement expired (> 50ms before `now`).
 */
export function measureVelocity(samples, now) {
  if (!Array.isArray(samples) || samples.length < 2) return 0;
  const getPos = (s) => (Number.isFinite(s?.position) ? s.position : (Number.isFinite(s?.pos) ? s.pos : s?.value));
  const last = samples[samples.length - 1];
  if (!last || !Number.isFinite(last.time) || !Number.isFinite(getPos(last))) return 0;

  const refNow = Number.isFinite(now) ? now : last.time;
  if (refNow - last.time > VELOCITY_EXPIRY_MS) return 0;

  const minTime = last.time - VELOCITY_WINDOW_MS;
  const lastPos = getPos(last);
  let first = last;
  let firstPos = lastPos;
  let trailingDir = 0;

  for (let i = samples.length - 2; i >= 0; i--) {
    const s = samples[i];
    if (!s || !Number.isFinite(s.time) || !Number.isFinite(getPos(s))) continue;
    if (s.time < minTime) break;
    const sPos = getPos(s);
    const stepDelta = firstPos - sPos;
    const stepDir = stepDelta > 0 ? 1 : (stepDelta < 0 ? -1 : 0);

    if (trailingDir !== 0 && stepDir !== 0 && stepDir !== trailingDir) {
      if (last.time - first.time >= VELOCITY_MIN_SPAN_MS && Math.abs(lastPos - firstPos) >= 4) {
        break;
      }
      trailingDir = stepDir;
    } else if (trailingDir === 0 && stepDir !== 0) {
      trailingDir = stepDir;
    }

    first = s;
    firstPos = sPos;
  }

  const dt = last.time - first.time;
  if (dt < VELOCITY_MIN_SPAN_MS) return 0;
  const dp = lastPos - firstPos;
  return clamp(dp / dt, -VELOCITY_CLAMP, VELOCITY_CLAMP);
}

function buildSpringKeyframes({ from, to, velocity = 0, duration = 260, frameFor }) {
  const delta = to - from;
  const factor = Math.abs(delta) < 1 || duration <= 0
    ? 0
    : clamp((velocity * duration) / delta, 0, 8);
  const frames = [];
  for (let i = 0; i < SPRING_SAMPLES; i++) {
    const offset = i / (SPRING_SAMPLES - 1);
    const p = springProgress(offset, factor);
    const value = from + delta * p;
    frames.push({ offset, ...frameFor(value, p) });
  }
  return frames;
}

function pushSample(samples, position, time) {
  const last = samples[samples.length - 1];
  if (last && Math.abs(position - last.position) < 0.25 && time - last.time < VELOCITY_WINDOW_MS) {
    return;
  }
  samples.push({ position, time });
  if (samples.length > MAX_SAMPLES) {
    samples.shift();
  }
}

/**
 * Single-active-gesture arbitration router across Pointer Events and scoped mobile Touch surfaces.
 */
export function createGestureRouter({
  doc = globalThis.document,
  blocked = () => false,
  reducedMotion = null,
} = {}) {
  const win = doc?.defaultView || globalThis.window || null;
  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];
  const recognizers = new Set();
  const touchSurfaces = new Set();
  const activePointerIds = new Set();
  const reducedListeners = new Set();

  let destroyed = false;
  let phase = "idle"; // "idle" | "pending" | "tracking"
  let source = null; // "pointer" | "touch"
  let activeId = null;
  let captureEl = null;
  let releasingCapture = false;
  let activeRec = null;
  let candidates = [];

  let startX = 0;
  let startY = 0;
  let lastX = 0;
  let lastY = 0;
  let startTime = 0;
  let startTarget = null;
  let startPath = [];
  let startPointerType = "touch";
  let lockedAxis = null;
  let samplesX = [];
  let samplesY = [];

  let rafId = null;
  let pendingMoveCtx = null;
  let suppressClick = null;

  function isReduced() {
    if (typeof reducedMotion === "function") return Boolean(reducedMotion());
    return prefersReducedMotion(win);
  }

  function cancelRaf() {
    if (rafId !== null && typeof win?.cancelAnimationFrame === "function") {
      win.cancelAnimationFrame(rafId);
    }
    rafId = null;
    pendingMoveCtx = null;
  }

  function releaseCapture() {
    if (!captureEl || activeId === null) {
      captureEl = null;
      return;
    }
    const el = captureEl;
    const pid = activeId;
    captureEl = null;
    releasingCapture = true;
    try {
      if (typeof el.hasPointerCapture !== "function" || el.hasPointerCapture(pid)) {
        el.releasePointerCapture?.(pid);
      }
    } catch {
      // Ignore capture errors when element detached or pointer already released.
    } finally {
      releasingCapture = false;
    }
  }

  function clearSession() {
    cancelRaf();
    releaseCapture();
    phase = "idle";
    source = null;
    activeId = null;
    activeRec = null;
    candidates = [];
    startTarget = null;
    startPath = [];
    lockedAxis = null;
    samplesX = [];
    samplesY = [];
  }

  function isInsideActiveTouchSurface(target) {
    for (const surface of touchSurfaces) {
      if (surface.isActive() && containsNode(surface.element, target)) {
        return true;
      }
    }
    return false;
  }

  function buildContext({ x, y, time, event, axis = lockedAxis, includeVelocity = false }) {
    const dx = x - startX;
    const dy = y - startY;
    const ctx = {
      startX,
      startY,
      x,
      y,
      dx,
      dy,
      axis,
      time,
      startTime,
      target: startTarget,
      path: startPath,
      pointerType: startPointerType,
      source,
      event,
      reducedMotion: isReduced(),
    };
    if (includeVelocity) {
      ctx.vx = measureVelocity(samplesX, time);
      ctx.vy = measureVelocity(samplesY, time);
    }
    return ctx;
  }

  function beginCandidateSession({ inputSource, id, x, y, target, path, pointerType, button, event }) {
    if (destroyed || blocked() || hasExpandedTextSelection(win)) return;
    if (phase !== "idle") return;

    const time = Number.isFinite(event?.timeStamp) && event.timeStamp >= 0 ? event.timeStamp : nowMs(win);
    const ordered = Array.from(recognizers).sort((a, b) => (b.priority || 0) - (a.priority || 0));
    const matched = [];

    const probeCtx = {
      startX: x,
      startY: y,
      x,
      y,
      dx: 0,
      dy: 0,
      axis: null,
      time,
      startTime: time,
      target,
      path,
      pointerType,
      source: inputSource,
      event,
      reducedMotion: isReduced(),
    };

    for (const rec of ordered) {
      if (pointerType === "mouse" && (!rec.allowMouse || (Number.isFinite(button) && button !== 0))) {
        continue;
      }
      if (isExemptTarget(path, doc, { allowRowMain: Boolean(rec.allowRowMain) })) {
        continue;
      }
      if (typeof rec.accepts === "function" && rec.accepts(probeCtx)) {
        matched.push(rec);
      }
    }

    if (!matched.length) return;

    phase = "pending";
    source = inputSource;
    activeId = id;
    candidates = matched;
    startX = x;
    startY = y;
    lastX = x;
    lastY = y;
    startTime = time;
    startTarget = target;
    startPath = path;
    startPointerType = pointerType;
    lockedAxis = null;
    samplesX = [{ position: x, time }];
    samplesY = [{ position: y, time }];
  }

  function flushMove() {
    rafId = null;
    const ctx = pendingMoveCtx;
    pendingMoveCtx = null;
    if (phase === "tracking" && activeRec && ctx) {
      activeRec.move?.(ctx);
    }
  }

  function scheduleMove(ctx) {
    pendingMoveCtx = ctx;
    if (typeof win?.requestAnimationFrame !== "function") {
      flushMove();
      return;
    }
    if (rafId === null) {
      rafId = win.requestAnimationFrame(flushMove);
    }
  }

  function handleMove({ x, y, event, isTouch }) {
    const time = Number.isFinite(event?.timeStamp) && event.timeStamp >= 0 ? event.timeStamp : nowMs(win);
    lastX = x;
    lastY = y;
    pushSample(samplesX, x, time);
    pushSample(samplesY, y, time);

    if (phase === "pending") {
      if (isTouch && event?.cancelable === false) {
        clearSession();
        return;
      }

      const dx = x - startX;
      const dy = y - startY;
      const ax = Math.abs(dx);
      const ay = Math.abs(dy);

      const horizontal = ax >= SLOP_PX && ax >= ay * AXIS_RATIO;
      const vertical = ay >= SLOP_PX && ay >= ax * AXIS_RATIO;

      if (!horizontal && !vertical) {
        if (isTouch && event?.cancelable) {
          const preCtx = buildContext({ x, y, time, event, axis: null });
          for (const rec of candidates) {
            if (typeof rec.reserveTouchMove === "function" && rec.reserveTouchMove(preCtx)) {
              event.preventDefault();
              break;
            }
          }
        }
        if (Math.hypot(dx, dy) >= AMBIGUOUS_LIMIT_PX) {
          clearSession();
        }
        return;
      }

      const axis = horizontal ? "x" : "y";
      if (axis === "x" && hasHorizontalScroller(startPath, doc)) {
        clearSession();
        return;
      }

      const lockCtx = buildContext({ x, y, time, event, axis });
      for (const rec of candidates) {
        const res = typeof rec.lock === "function" ? rec.lock(lockCtx) : true;
        if (res !== false) {
          phase = "tracking";
          lockedAxis = axis;
          activeRec = rec;
          candidates = [];

          if (isTouch) {
            if (event?.cancelable) event.preventDefault();
          } else if (startTarget && typeof startTarget.setPointerCapture === "function") {
            try {
              startTarget.setPointerCapture(activeId);
              captureEl = startTarget;
            } catch {
              captureEl = null;
            }
          }

          activeRec.move?.(lockCtx);
          return;
        }
      }

      clearSession();
      return;
    }

    if (phase === "tracking" && activeRec) {
      if (isTouch) {
        if (event?.cancelable === false) {
          cancelActive("browser-scroll");
          return;
        }
        event?.preventDefault?.();
      }
      const moveCtx = buildContext({ x, y, time, event, axis: lockedAxis });
      scheduleMove(moveCtx);
    }
  }

  function handleRelease({ x, y, event }) {
    const time = Number.isFinite(event?.timeStamp) && event.timeStamp >= 0 ? event.timeStamp : nowMs(win);
    lastX = x;
    lastY = y;
    pushSample(samplesX, x, time);
    pushSample(samplesY, y, time);

    if (phase === "tracking" && activeRec) {
      const rec = activeRec;
      const releaseCtx = buildContext({ x, y, time, event, axis: lockedAxis, includeVelocity: true });
      cancelRaf();
      rec.move?.(releaseCtx);
      suppressClick = { time: nowMs(win), x, y };
      clearSession();
      rec.release?.(releaseCtx);
      return;
    }

    clearSession();
  }

  function cancelActive(reason = "cancel") {
    if (phase === "tracking" && activeRec) {
      const rec = activeRec;
      suppressClick = { time: nowMs(win), x: lastX, y: lastY };
      clearSession();
      rec.cancel?.(reason);
      return;
    }
    clearSession();
  }

  function onPointerDown(event) {
    if (destroyed) return;
    if (event.pointerType === "touch" && isInsideActiveTouchSurface(event.target)) {
      return;
    }
    if (event.isPrimary === false) {
      cancelActive("multitouch");
      return;
    }
    const pid = event.pointerId ?? 0;
    if (phase === "idle" && event.pointerType === "mouse") {
      activePointerIds.clear();
    }
    activePointerIds.add(pid);
    if (activePointerIds.size > 1) {
      cancelActive("multitouch");
      return;
    }
    const path = getEventPath(event, event.target);
    beginCandidateSession({
      inputSource: "pointer",
      id: pid,
      x: event.clientX,
      y: event.clientY,
      target: event.target,
      path,
      pointerType: event.pointerType || "touch",
      button: event.button,
      event,
    });
  }

  function onPointerMove(event) {
    if (source !== "pointer" || phase === "idle") return;
    const pid = event.pointerId ?? 0;
    if (pid !== activeId) return;
    handleMove({ x: event.clientX, y: event.clientY, event, isTouch: false });
  }

  function onPointerUp(event) {
    const pid = event.pointerId ?? 0;
    activePointerIds.delete(pid);
    if (source !== "pointer" || phase === "idle" || pid !== activeId) return;
    handleRelease({ x: event.clientX, y: event.clientY, event });
  }

  function onPointerCancel(event) {
    const pid = event.pointerId ?? 0;
    activePointerIds.delete(pid);
    if (source !== "pointer" || phase === "idle" || pid !== activeId) return;
    cancelActive("pointercancel");
  }

  function onLostPointerCapture(event) {
    if (releasingCapture) return;
    const pid = event.pointerId ?? 0;
    if (source === "pointer" && phase === "tracking" && pid === activeId) {
      activePointerIds.delete(pid);
      cancelActive("lostpointercapture");
    }
  }

  function onWindowBlur() {
    activePointerIds.clear();
    cancelActive("blur");
  }

  function onClickCapture(event) {
    if (!suppressClick) return;
    if (event.detail === 0) return;
    const elapsed = nowMs(win) - suppressClick.time;
    if (elapsed > CLICK_SUPPRESS_MS) {
      suppressClick = null;
      return;
    }
    const dist = Math.hypot((event.clientX ?? suppressClick.x) - suppressClick.x, (event.clientY ?? suppressClick.y) - suppressClick.y);
    if (dist <= CLICK_SUPPRESS_RADIUS_PX) {
      suppressClick = null;
      event.preventDefault();
      event.stopPropagation();
    }
  }

  if (doc) {
    addManagedListener(cleanups, ac, doc, "pointerdown", onPointerDown, { passive: true });
    addManagedListener(cleanups, ac, doc, "pointermove", onPointerMove, { passive: true });
    addManagedListener(cleanups, ac, doc, "pointerup", onPointerUp, { passive: true });
    addManagedListener(cleanups, ac, doc, "pointercancel", onPointerCancel, { passive: true });
    addManagedListener(cleanups, ac, doc, "lostpointercapture", onLostPointerCapture, true);
    addManagedListener(cleanups, ac, doc, "click", onClickCapture, true);
  }
  if (win) {
    addManagedListener(cleanups, ac, win, "blur", onWindowBlur, { passive: true });
    addManagedListener(cleanups, ac, win, "pagehide", onWindowBlur, { passive: true });
    const unsubReduced = observeReducedMotion((matches) => {
      if (destroyed) return;
      if (matches) {
        cancelActive("reduced-motion");
      }
      for (const cb of Array.from(reducedListeners)) {
        try {
          cb(matches);
        } catch {
          // Isolate subscriber errors.
        }
      }
    }, win);
    cleanups.push(unsubReduced);
  }

  function attachTouchSurface(element, isActive) {
    if (!element) return () => {};
    const entry = { element, isActive };
    touchSurfaces.add(entry);
    const localAc = typeof AbortController === "function" ? new AbortController() : null;
    const localCleanups = [];

    function findTouch(list, id) {
      if (!list) return null;
      for (let i = 0; i < list.length; i++) {
        if (list[i].identifier === id) return list[i];
      }
      return null;
    }

    function onTouchStart(event) {
      if (destroyed || !isActive()) return;
      if ((event.touches?.length || 0) > 1) {
        cancelActive("multitouch");
        return;
      }
      const touch = event.changedTouches?.[0] || event.touches?.[0];
      if (!touch) return;
      const target = touch.target || event.target;
      const path = getEventPath(event, target);
      beginCandidateSession({
        inputSource: "touch",
        id: touch.identifier ?? 0,
        x: touch.clientX,
        y: touch.clientY,
        target,
        path,
        pointerType: "touch",
        button: 0,
        event,
      });
    }

    function onTouchMove(event) {
      if (source !== "touch" || phase === "idle") return;
      if ((event.touches?.length || 0) > 1) {
        cancelActive("multitouch");
        return;
      }
      const touch = findTouch(event.touches, activeId) || findTouch(event.changedTouches, activeId);
      if (!touch) return;
      handleMove({ x: touch.clientX, y: touch.clientY, event, isTouch: true });
    }

    function onTouchEnd(event) {
      if (source !== "touch" || phase === "idle") return;
      const touch = findTouch(event.changedTouches, activeId);
      if (!touch) return;
      handleRelease({ x: touch.clientX, y: touch.clientY, event });
    }

    function onTouchCancel(event) {
      if (source !== "touch" || phase === "idle") return;
      const touch = findTouch(event.changedTouches, activeId);
      if (!touch && (event.touches?.length || 0) > 0) return;
      cancelActive("touchcancel");
    }

    addManagedListener(localCleanups, localAc, element, "touchstart", onTouchStart, { passive: true });
    addManagedListener(localCleanups, localAc, element, "touchmove", onTouchMove, { passive: false });
    addManagedListener(localCleanups, localAc, element, "touchend", onTouchEnd, { passive: true });
    addManagedListener(localCleanups, localAc, element, "touchcancel", onTouchCancel, { passive: true });

    let detached = false;
    return () => {
      if (detached) return;
      detached = true;
      touchSurfaces.delete(entry);
      if (source === "touch" && containsNode(element, startTarget)) {
        cancelActive("surface-unmount");
      }
      if (localAc) {
        try {
          localAc.abort();
        } catch {
          // Ignore abort errors.
        }
      }
      while (localCleanups.length) {
        const fn = localCleanups.pop();
        fn();
      }
    };
  }

  function register(recognizer) {
    if (!recognizer || destroyed) return () => {};
    recognizers.add(recognizer);
    return () => {
      recognizers.delete(recognizer);
      if (activeRec === recognizer) {
        cancelActive("unregistered");
      }
    };
  }

  function reset() {
    activePointerIds.clear();
    suppressClick = null;
    cancelActive("reset");
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    reset();
    recognizers.clear();
    touchSurfaces.clear();
    reducedListeners.clear();
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
  }

  return {
    register,
    reset,
    isTracking: () => phase === "tracking",
    destroy,
    _doc: doc,
    _win: win,
    _isReduced: isReduced,
    _attachTouchSurface: attachTouchSurface,
    _onReducedMotionChange(cb) {
      if (typeof cb !== "function" || destroyed) return () => {};
      reducedListeners.add(cb);
      return () => {
        reducedListeners.delete(cb);
      };
    },
  };
}

/**
 * Attaches interactive open/close animations and swipe gestures to a Drawer / Bottom Sheet.
 */
export function attachDrawerGestures({
  router,
  layer,
  panel,
  backdrop = null,
  handle = null,
  header = null,
  body = null,
  side = "right",
  isSheet = () => false,
  isOpen = () => false,
  requestClose = () => {},
  edge = null,
} = {}) {
  const doc = layer?.ownerDocument || panel?.ownerDocument || router?._doc || globalThis.document || null;
  const win = doc?.defaultView || router?._win || globalThis.window || null;

  const panelMotion = createMotionSlot(panel);
  const backdropMotion = backdrop ? createMotionSlot(backdrop) : null;

  let destroyed = false;
  let trackingMode = null; // "edge-open" | "sheet-dismiss" | "slide-dismiss" | null
  let settlingAxis = null; // "x" | "y" | null
  let currentPos = 0;
  let dragOriginOffset = 0;
  let currentPanelOpacity = 1;
  let currentBackdropOpacity = 1;
  let travelDist = 0;
  let measuredWidth = 0;
  let measuredHeight = 0;
  let pendingCommitPose = null;
  let pendingDismissPose = null;
  let detachBodyTouch = null;

  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];
  const unregisters = [];

  function isReduced() {
    return router?._isReduced ? router._isReduced() : prefersReducedMotion(win);
  }

  function setTrackingAttr(active) {
    if (!panel) return;
    if (active) panel.setAttribute?.("data-gesture-tracking", "");
    else panel.removeAttribute?.("data-gesture-tracking");
  }

  function measurePanel() {
    const rect = typeof panel?.getBoundingClientRect === "function" ? panel.getBoundingClientRect() : null;
    const vw = Number.isFinite(win?.innerWidth) && win.innerWidth > 0 ? win.innerWidth : 390;
    const vh = Number.isFinite(win?.innerHeight) && win.innerHeight > 0 ? win.innerHeight : 844;
    const fallbackW = isSheet() ? vw : (side === "left" ? 340 : 430);
    const fallbackH = isSheet() ? Math.min(Math.round(vh * 0.88), 760) : vh;
    const w = Number.isFinite(rect?.width) && rect.width > 0 ? rect.width : fallbackW;
    const h = Number.isFinite(rect?.height) && rect.height > 0 ? rect.height : fallbackH;
    return { w, h, vw, vh };
  }

  function syncBodyTouchSurface(open = Boolean(isOpen())) {
    const wantTouch = !destroyed && Boolean(open) && Boolean(isSheet());
    if (wantTouch && body && router?._attachTouchSurface) {
      if (!detachBodyTouch) {
        detachBodyTouch = router._attachTouchSurface(body, () => !destroyed && Boolean(isOpen()) && Boolean(isSheet()));
      }
    } else if (detachBodyTouch) {
      detachBodyTouch();
      detachBodyTouch = null;
    }
  }

  function runSpringSettle({
    axis,
    from,
    to,
    fromPanelOpacity = 1,
    toPanelOpacity = 1,
    fromBackdropOpacity,
    toBackdropOpacity,
    velocity = 0,
    duration,
    instant = false,
    onFinish = null,
  }) {
    if (instant || isReduced() || duration <= 0) {
      settlingAxis = null;
      panelMotion.cancel();
      backdropMotion?.cancel();
      setTrackingAttr(false);
      if (typeof onFinish === "function") onFinish();
      return;
    }

    settlingAxis = axis;
    setTrackingAttr(true);
    const panelFrames = buildSpringKeyframes({
      from,
      to,
      velocity,
      duration,
      frameFor: (val, p) => {
        const frame = {
          transform: axis === "y" ? `translate3d(0, ${val}px, 0)` : `translate3d(${val}px, 0, 0)`,
        };
        if (fromPanelOpacity !== toPanelOpacity) {
          frame.opacity = fromPanelOpacity + (toPanelOpacity - fromPanelOpacity) * p;
        }
        return frame;
      },
    });

    if (backdropMotion && Number.isFinite(fromBackdropOpacity) && Number.isFinite(toBackdropOpacity)) {
      const holdZeroAfter = toBackdropOpacity === 0;
      backdropMotion.play(
        [{ opacity: fromBackdropOpacity }, { opacity: toBackdropOpacity }],
        { duration: Math.min(duration, 240), easing: "cubic-bezier(0.16, 1, 0.30, 1)" },
        holdZeroAfter ? () => {
          if (!destroyed) backdropMotion.hold({ opacity: 0 });
        } : null,
      );
    }

    panelMotion.play(
      panelFrames,
      { duration, easing: "linear" },
      () => {
        settlingAxis = null;
        setTrackingAttr(false);
        try {
          if (typeof onFinish === "function") onFinish();
        } finally {
          backdropMotion?.cancel();
        }
      },
    );
  }

  function openAnimated({ instant = false, onFinish = null } = {}) {
    if (destroyed) return;
    pendingDismissPose = null;
    syncBodyTouchSurface(true);

    const pose = pendingCommitPose;
    pendingCommitPose = null;

    if (pose) {
      const rem = pose.travelDist > 0 ? Math.abs(pose.fromX) / pose.travelDist : 1;
      const dur = computeSettleDuration(DURATION_DRAWER_OPEN, rem, pose.velocity);
      runSpringSettle({
        axis: "x",
        from: pose.fromX,
        to: 0,
        fromPanelOpacity: pose.fromPanelOpacity,
        toPanelOpacity: 1,
        fromBackdropOpacity: pose.fromBackdropOpacity,
        toBackdropOpacity: 1,
        velocity: pose.velocity,
        duration: dur,
        instant,
        onFinish,
      });
      return;
    }

    if (instant || isReduced()) {
      settlingAxis = null;
      panelMotion.cancel();
      backdropMotion?.cancel();
      setTrackingAttr(false);
      if (typeof onFinish === "function") onFinish();
      return;
    }

    const { w, h } = measurePanel();
    const sheet = Boolean(isSheet());
    const axis = sheet ? "y" : "x";
    const restingFrom = sheet ? h : (side === "left" ? -w : w);
    const sampled = settlingAxis === axis ? sampleTranslate(panel, win) : null;
    const fromPos = sampled ? (axis === "y" ? sampled.y : sampled.x) : restingFrom;
    const fromBackdrop = settlingAxis === axis ? sampleOpacity(backdrop, win, 0) : 0;
    const rem = Math.abs(restingFrom) > 0 ? Math.abs(fromPos) / Math.abs(restingFrom) : 1;
    const dur = sampled ? computeSettleDuration(DURATION_DRAWER_OPEN, rem, 0) : DURATION_DRAWER_OPEN;

    runSpringSettle({
      axis,
      from: fromPos,
      to: 0,
      fromBackdropOpacity: fromBackdrop,
      toBackdropOpacity: 1,
      velocity: 0,
      duration: dur,
      instant: false,
      onFinish,
    });
  }

  function closeAnimated({ instant = false, onFinish = null } = {}) {
    if (destroyed) return;
    pendingCommitPose = null;
    syncBodyTouchSurface(false);

    const pose = pendingDismissPose;
    pendingDismissPose = null;

    if (pose) {
      const rem = pose.travelDist > 0 ? Math.abs(pose.to - pose.from) / pose.travelDist : 1;
      const dur = computeSettleDuration(DURATION_DRAWER_CLOSE, rem, pose.velocity);
      runSpringSettle({
        axis: pose.axis,
        from: pose.from,
        to: pose.to,
        fromBackdropOpacity: pose.fromBackdropOpacity,
        toBackdropOpacity: 0,
        velocity: pose.velocity,
        duration: dur,
        instant,
        onFinish,
      });
      return;
    }

    if (instant || isReduced()) {
      settlingAxis = null;
      panelMotion.cancel();
      backdropMotion?.cancel();
      setTrackingAttr(false);
      if (typeof onFinish === "function") onFinish();
      return;
    }

    const { w, h } = measurePanel();
    const sheet = Boolean(isSheet());
    const axis = sheet ? "y" : "x";
    const toPos = sheet ? h : (side === "left" ? -w : w);
    const sampled = settlingAxis === axis ? sampleTranslate(panel, win) : null;
    const fromPos = sampled ? (axis === "y" ? sampled.y : sampled.x) : 0;
    const fromBackdrop = settlingAxis === axis ? sampleOpacity(backdrop, win, 1) : 1;
    const rem = Math.abs(toPos) > 0 ? Math.abs(toPos - fromPos) / Math.abs(toPos) : 1;
    const dur = sampled ? computeSettleDuration(DURATION_DRAWER_CLOSE, rem, 0) : DURATION_DRAWER_CLOSE;

    runSpringSettle({
      axis,
      from: fromPos,
      to: toPos,
      fromBackdropOpacity: fromBackdrop,
      toBackdropOpacity: 0,
      velocity: 0,
      duration: dur,
      instant: false,
      onFinish,
    });
  }

  function reset(open = Boolean(isOpen())) {
    trackingMode = null;
    settlingAxis = null;
    pendingCommitPose = null;
    pendingDismissPose = null;
    currentPos = 0;
    dragOriginOffset = 0;
    currentPanelOpacity = 1;
    currentBackdropOpacity = open ? 1 : 0;
    panelMotion.cancel();
    backdropMotion?.cancel();
    setTrackingAttr(false);
    syncBodyTouchSurface(Boolean(open));
  }

  // 1. Left-edge swipe to open (Chats drawer only)
  if (edge && edge.root && router) {
    const cancelEdgeDrag = (instant = false) => {
      const targetX = -travelDist;
      const targetPanelOpacity = travelDist < measuredWidth ? 0 : 1;
      const rem = travelDist > 0 ? Math.abs(currentPos - targetX) / travelDist : 1;
      const dur = computeSettleDuration(DURATION_DRAWER_CANCEL, rem, 0);
      trackingMode = null;
      runSpringSettle({
        axis: "x",
        from: currentPos,
        to: targetX,
        fromPanelOpacity: currentPanelOpacity,
        toPanelOpacity: targetPanelOpacity,
        fromBackdropOpacity: currentBackdropOpacity,
        toBackdropOpacity: 0,
        velocity: 0,
        duration: dur,
        instant,
        onFinish: () => {
          edge.cancel?.();
        },
      });
    };

    unregisters.push(router.register({
      priority: 50,
      allowMouse: false,
      allowRowMain: false,
      accepts(ctx) {
        if (destroyed || isOpen()) return false;
        if (ctx.startX < 0 || ctx.startX > EDGE_MAX_START_X) return false;
        if (!containsNode(edge.root, ctx.target)) return false;
        return typeof edge.canStart === "function" ? Boolean(edge.canStart()) : true;
      },
      lock(ctx) {
        if (ctx.axis !== "x" || ctx.dx <= 0) return false;
        if (isOpen()) return false;
        if (typeof edge.canStart === "function" && !edge.canStart()) return false;

        const wasSettling = settlingAxis === "x";
        const sampled = wasSettling ? sampleTranslate(panel, win) : null;
        settlingAxis = null;
        edge.prepare?.();
        const { w, vw } = measurePanel();
        measuredWidth = w;
        travelDist = Math.max(40, Math.min(w, vw - ctx.startX - EDGE_OPPOSITE_RESERVE));
        dragOriginOffset = sampled && sampled.x > -travelDist && sampled.x < 0
          ? clamp(travelDist + sampled.x, 0, travelDist)
          : 0;
        trackingMode = "edge-open";
        currentPos = dragOriginOffset - travelDist;
        currentPanelOpacity = travelDist < measuredWidth ? clamp(dragOriginOffset / EDGE_FADE_PX, 0, 1) : 1;
        currentBackdropOpacity = clamp(dragOriginOffset / travelDist, 0, 1);
        setTrackingAttr(true);
        return true;
      },
      move(ctx) {
        if (trackingMode !== "edge-open") return;
        const d = Math.max(0, dragOriginOffset + ctx.dx);
        const p = clamp(d / travelDist, 0, 1);
        const x = Math.min(d, travelDist) - travelDist + rubberBand(Math.max(0, d - travelDist), EDGE_OVERTRAVEL_LIMIT);
        const panelOpacity = travelDist < measuredWidth ? clamp(d / EDGE_FADE_PX, 0, 1) : 1;
        currentPos = x;
        currentPanelOpacity = panelOpacity;
        currentBackdropOpacity = p;
        panelMotion.hold({
          transform: `translate3d(${x}px, 0, 0)`,
          opacity: panelOpacity,
        });
        backdropMotion?.hold({ opacity: p });
      },
      release(ctx) {
        if (trackingMode !== "edge-open") return;
        const d = Math.max(0, dragOriginOffset + ctx.dx);
        const v = ctx.vx || 0;
        const allowed = typeof edge.canStart === "function" ? Boolean(edge.canStart()) : true;
        const shouldCommit = allowed && v > REVERSE_CANCEL_VELOCITY && (
          d >= EDGE_COMMIT_RATIO * travelDist ||
          (d >= EDGE_FLICK_MIN_PX && v >= EDGE_FLICK_VELOCITY)
        );
        trackingMode = null;

        if (shouldCommit) {
          pendingCommitPose = {
            fromX: currentPos,
            fromPanelOpacity: currentPanelOpacity,
            fromBackdropOpacity: currentBackdropOpacity,
            travelDist,
            velocity: Math.max(0, v),
          };
          edge.commit?.();
          if (pendingCommitPose) {
            if (isOpen()) {
              openAnimated();
            } else {
              pendingCommitPose = null;
              cancelEdgeDrag(true);
            }
          }
          return;
        }

        const targetX = -travelDist;
        const targetPanelOpacity = travelDist < measuredWidth ? 0 : 1;
        const rem = travelDist > 0 ? Math.abs(currentPos - targetX) / travelDist : 1;
        const dur = computeSettleDuration(DURATION_DRAWER_CANCEL, rem, Math.abs(v));
        runSpringSettle({
          axis: "x",
          from: currentPos,
          to: targetX,
          fromPanelOpacity: currentPanelOpacity,
          toPanelOpacity: targetPanelOpacity,
          fromBackdropOpacity: currentBackdropOpacity,
          toBackdropOpacity: 0,
          velocity: Math.min(0, v),
          duration: dur,
          onFinish: () => {
            edge.cancel?.();
          },
        });
      },
      cancel(reason) {
        if (trackingMode !== "edge-open") return;
        cancelEdgeDrag(reason === "blur" || reason === "reset" || reason === "unregistered");
      },
    }));
  }

  // 2. Mobile bottom-sheet & desktop slide-over dismissal
  if (router && panel) {
    function finishDismiss(axis, to, from, dist, velocity) {
      pendingDismissPose = {
        axis,
        from,
        to,
        fromBackdropOpacity: currentBackdropOpacity,
        travelDist: dist,
        velocity,
      };
      requestClose();
      if (pendingDismissPose) {
        closeAnimated();
      }
    }

    function cancelDismiss(axis, velocity, instant = false) {
      const rem = travelDist > 0 ? Math.abs(currentPos) / travelDist : 1;
      const dur = computeSettleDuration(DURATION_DRAWER_CANCEL, rem, Math.abs(velocity));
      runSpringSettle({
        axis,
        from: currentPos,
        to: 0,
        fromBackdropOpacity: currentBackdropOpacity,
        toBackdropOpacity: 1,
        velocity,
        duration: dur,
        instant,
      });
    }

    function createDismissRecognizer({ priority, fromBody }) {
      const signForSide = () => (side === "left" ? -1 : 1);

      return {
        priority,
        allowMouse: !fromBody,
        allowRowMain: fromBody,
        accepts(ctx) {
          if (destroyed || !isOpen()) return false;
          if (fromBody) {
            if (!body || !containsNode(body, ctx.target)) return false;
            if (isSheet() && hasScrolledAncestor(ctx.target, body)) return false;
            return true;
          }
          const inHandle = handle && containsNode(handle, ctx.target);
          const inHeader = header && containsNode(header, ctx.target);
          return Boolean(inHandle || inHeader);
        },
        reserveTouchMove(ctx) {
          if (!fromBody || !isSheet()) return false;
          return ctx.dy > 2 && ctx.dy >= Math.abs(ctx.dx) * AXIS_RATIO;
        },
        lock(ctx) {
          if (!isOpen()) return false;
          const sheet = Boolean(isSheet());
          if (sheet) {
            if (ctx.axis !== "y") return false;
            if (fromBody && hasScrolledAncestor(ctx.target, body)) return false;
            const sampled = settlingAxis === "y" ? sampleTranslate(panel, win) : null;
            const originY = sampled ? Math.max(0, sampled.y) : 0;
            if (fromBody && originY <= 0 && ctx.dy <= 0) return false;
            settlingAxis = null;
            const { h } = measurePanel();
            measuredHeight = h;
            travelDist = h;
            dragOriginOffset = originY;
            trackingMode = "sheet-dismiss";
            currentPos = originY;
            currentBackdropOpacity = clamp(1 - originY / Math.max(1, h), 0, 1);
            setTrackingAttr(true);
            return true;
          }

          if (ctx.axis !== "x") return false;
          const sign = signForSide();
          const sampled = settlingAxis === "x" ? sampleTranslate(panel, win) : null;
          const originX = sampled ? sampled.x : 0;
          if (fromBody && sign * originX <= 0 && sign * ctx.dx <= 0) return false;
          settlingAxis = null;
          const { w } = measurePanel();
          measuredWidth = w;
          travelDist = w;
          dragOriginOffset = originX;
          trackingMode = "slide-dismiss";
          currentPos = originX;
          currentBackdropOpacity = clamp(1 - Math.max(0, sign * originX) / Math.max(1, w), 0, 1);
          setTrackingAttr(true);
          return true;
        },
        move(ctx) {
          if (trackingMode === "sheet-dismiss") {
            const rawY = dragOriginOffset + ctx.dy;
            const y = rawY >= 0
              ? Math.min(rawY, measuredHeight)
              : (fromBody ? 0 : -rubberBand(-rawY, SHEET_UP_RESIST_LIMIT));
            const p = clamp(y / measuredHeight, 0, 1);
            currentPos = y;
            currentBackdropOpacity = 1 - p;
            panelMotion.hold({ transform: `translate3d(0, ${y}px, 0)` });
            backdropMotion?.hold({ opacity: 1 - p });
            return;
          }

          if (trackingMode === "slide-dismiss") {
            const sign = signForSide();
            const outward = sign * (dragOriginOffset + ctx.dx);
            const distance = outward >= 0
              ? Math.min(outward, measuredWidth)
              : (fromBody ? 0 : -rubberBand(-outward, SLIDE_INWARD_LIMIT));
            const x = sign * distance;
            const p = clamp(distance / measuredWidth, 0, 1);
            currentPos = x;
            currentBackdropOpacity = 1 - p;
            panelMotion.hold({ transform: `translate3d(${x}px, 0, 0)` });
            backdropMotion?.hold({ opacity: 1 - p });
          }
        },
        release(ctx) {
          const mode = trackingMode;
          trackingMode = null;

          if (mode === "sheet-dismiss") {
            const y = Math.max(0, currentPos);
            const v = ctx.vy || 0;
            const threshold = Math.min(SHEET_COMMIT_MAX_PX, measuredHeight * SHEET_COMMIT_RATIO);
            const shouldDismiss = v > REVERSE_CANCEL_VELOCITY && (
              y >= threshold ||
              (y >= SHEET_FLICK_MIN_PX && v >= SHEET_FLICK_VELOCITY)
            );
            if (shouldDismiss) {
              finishDismiss("y", measuredHeight, currentPos, measuredHeight, Math.max(0, v));
            } else {
              cancelDismiss("y", v);
            }
            return;
          }

          if (mode === "slide-dismiss") {
            const sign = signForSide();
            const distance = Math.max(0, sign * currentPos);
            const v = sign * (ctx.vx || 0);
            const shouldDismiss = v > REVERSE_CANCEL_VELOCITY && (
              distance >= measuredWidth * SLIDE_COMMIT_RATIO ||
              (distance >= SLIDE_FLICK_MIN_PX && v >= SLIDE_FLICK_VELOCITY)
            );
            if (shouldDismiss) {
              finishDismiss("x", sign * measuredWidth, currentPos, measuredWidth, sign * Math.max(0, v));
            } else {
              cancelDismiss("x", ctx.vx || 0);
            }
          }
        },
        cancel(reason) {
          const mode = trackingMode;
          trackingMode = null;
          if (!mode) return;
          const instant = reason === "blur" || reason === "reset" || reason === "unregistered";
          cancelDismiss(mode === "sheet-dismiss" ? "y" : "x", 0, instant);
        },
      };
    }

    if (handle || header) {
      unregisters.push(router.register(createDismissRecognizer({ priority: 70, fromBody: false })));
    }
    if (body) {
      unregisters.push(router.register(createDismissRecognizer({ priority: 60, fromBody: true })));
    }
  }

  if (win) {
    const reconcileBreakpoint = () => {
      if (!destroyed) syncBodyTouchSurface(Boolean(isOpen()));
    };
    addManagedListener(cleanups, ac, win, "resize", reconcileBreakpoint, { passive: true });
    try {
      const mq = win.matchMedia?.("(max-width: 767px)");
      if (mq && typeof mq.addEventListener === "function") {
        mq.addEventListener("change", reconcileBreakpoint);
        cleanups.push(() => mq.removeEventListener("change", reconcileBreakpoint));
      }
    } catch {
      // Ignore matchMedia errors in stubs.
    }
  }

  if (router?._onReducedMotionChange) {
    unregisters.push(router._onReducedMotionChange((matches) => {
      if (matches && !destroyed) {
        settlingAxis = null;
        panelMotion.finish();
        backdropMotion?.cancel();
        setTrackingAttr(false);
      }
    }));
  }

  if (isOpen()) {
    syncBodyTouchSurface(true);
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    trackingMode = null;
    settlingAxis = null;
    pendingCommitPose = null;
    pendingDismissPose = null;
    syncBodyTouchSurface(false);
    while (unregisters.length) {
      const fn = unregisters.pop();
      fn();
    }
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
    panelMotion.destroy();
    backdropMotion?.destroy();
    setTrackingAttr(false);
  }

  return {
    openAnimated,
    closeAnimated,
    reset,
    isTracking: () => trackingMode !== null,
    destroy,
  };
}

/**
 * Singleton manager for swipe-to-reveal row trays inside a scrollable list (e.g. Chats).
 */
export function createSwipeRowGroup({
  router,
  host = null,
  scrollEl = null,
  revealWidth = ROW_DEFAULT_REVEAL_PX,
} = {}) {
  const doc = host?.ownerDocument || scrollEl?.ownerDocument || router?._doc || globalThis.document || null;
  const win = doc?.defaultView || router?._win || globalThis.window || null;
  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];
  const rows = new Set();

  let destroyed = false;
  let openRow = null;

  function closeAll({ instant = false } = {}) {
    const target = openRow;
    openRow = null;
    if (target) {
      target.closeAnimated({ instant });
    }
  }

  function closeExcept(rowHandle) {
    if (openRow && openRow !== rowHandle) {
      const prev = openRow;
      openRow = null;
      prev.closeAnimated();
    }
  }

  function reset() {
    openRow = null;
    for (const row of rows) {
      row.reset();
    }
  }

  function syncAllModes() {
    for (const row of rows) {
      row._syncMode();
    }
  }

  function onOutsideInteract(event) {
    if (!openRow) return;
    if (!openRow._contains(event.target)) {
      closeAll();
    }
  }

  function hasOpenDialog() {
    try {
      return Boolean(doc?.querySelector?.("dialog[open]"));
    } catch {
      return false;
    }
  }

  function onKeyDown(event) {
    if (event.key === "Escape" && openRow) {
      if (hasOpenDialog()) return;
      event.preventDefault();
      event.stopPropagation();
      closeAll();
    }
  }

  if (scrollEl) {
    addManagedListener(cleanups, ac, scrollEl, "scroll", () => closeAll(), { passive: true });
  }
  if (doc) {
    addManagedListener(cleanups, ac, doc, "pointerdown", onOutsideInteract, { capture: true, passive: true });
    addManagedListener(cleanups, ac, doc, "touchstart", onOutsideInteract, { capture: true, passive: true });
  }
  if (win) {
    addManagedListener(cleanups, ac, win, "keydown", onKeyDown, true);
    addManagedListener(cleanups, ac, win, "resize", syncAllModes, { passive: true });
    try {
      const mq = win.matchMedia?.("(hover: hover) and (pointer: fine)");
      if (mq && typeof mq.addEventListener === "function") {
        mq.addEventListener("change", syncAllModes);
        cleanups.push(() => mq.removeEventListener("change", syncAllModes));
      }
    } catch {
      // Ignore matchMedia errors in stubs.
    }
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    openRow = null;
    for (const row of Array.from(rows)) {
      row.destroy();
    }
    rows.clear();
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
  }

  return {
    closeAll,
    closeExcept,
    reset,
    destroy,
    _router: router,
    _revealWidth: Number.isFinite(revealWidth) && revealWidth > 0 ? revealWidth : ROW_DEFAULT_REVEAL_PX,
    _register(rowHandle) {
      rows.add(rowHandle);
    },
    _unregister(rowHandle) {
      rows.delete(rowHandle);
      if (openRow === rowHandle) openRow = null;
    },
    _setOpen(rowHandle) {
      if (openRow && openRow !== rowHandle) {
        openRow.closeAnimated();
      }
      openRow = rowHandle;
    },
    _clearOpen(rowHandle) {
      if (openRow === rowHandle) openRow = null;
    },
  };
}

/**
 * Attaches swipe-left quick-action reveal to a single Chats list row.
 * Keeps `actions.inert = false` whenever `enabled()` is false (fine-pointer desktop inline actions).
 */
export function attachSwipeRow({
  group,
  row,
  front,
  actions = null,
  toggle = null,
  enabled = () => true,
} = {}) {
  const router = group?._router || null;
  const doc = row?.ownerDocument || front?.ownerDocument || router?._doc || globalThis.document || null;
  const win = doc?.defaultView || router?._win || globalThis.window || null;
  const revealWidth = group?._revealWidth || ROW_DEFAULT_REVEAL_PX;

  const frontMotion = createMotionSlot(front);
  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];

  let destroyed = false;
  let open = false;
  let tracking = false;
  let settling = false;
  let currentReveal = 0;
  let dragStartReveal = 0;

  function isEnabled() {
    return typeof enabled === "function" ? Boolean(enabled()) : Boolean(enabled);
  }

  function isReduced() {
    return router?._isReduced ? router._isReduced() : prefersReducedMotion(win);
  }

  function setTrackingAttr(active) {
    if (!front) return;
    if (active) front.setAttribute?.("data-gesture-tracking", "");
    else front.removeAttribute?.("data-gesture-tracking");
  }

  function syncA11y() {
    const swipeMode = isEnabled();
    if (actions) {
      actions.inert = swipeMode && !open;
    }
    if (toggle) {
      toggle.setAttribute?.("aria-expanded", String(open));
    }
    if (row) {
      if (open) row.setAttribute?.("data-revealed", "");
      else row.removeAttribute?.("data-revealed");
    }
  }

  function sampleCurrentReveal() {
    if (settling) {
      const t = sampleTranslate(front, win);
      if (t) {
        return clamp(-t.x, 0, revealWidth + ROW_OVERTRAVEL_LIMIT);
      }
    }
    return currentReveal;
  }

  function settleTo(shouldOpen, { fromReveal = currentReveal, velocity = 0, instant = false } = {}) {
    if (destroyed) return;
    const targetReveal = shouldOpen ? revealWidth : 0;
    const baseDur = shouldOpen ? DURATION_ROW_OPEN : DURATION_ROW_CLOSE;
    const rem = revealWidth > 0 ? Math.abs(targetReveal - fromReveal) / revealWidth : 1;
    const dur = computeSettleDuration(baseDur, rem, Math.abs(velocity));

    open = shouldOpen;
    if (actions) {
      actions.inert = shouldOpen ? false : isEnabled();
    }
    if (shouldOpen) {
      group?._setOpen(handle);
    } else {
      group?._clearOpen(handle);
    }

    const finalize = () => {
      settling = false;
      currentReveal = targetReveal;
      setTrackingAttr(false);
      syncA11y();
    };

    if (instant || isReduced() || Math.abs(targetReveal - fromReveal) < 0.5) {
      settling = false;
      frontMotion.cancel();
      finalize();
      return;
    }

    settling = true;
    setTrackingAttr(true);
    const frames = buildSpringKeyframes({
      from: -fromReveal,
      to: -targetReveal,
      velocity,
      duration: dur,
      frameFor: (x) => ({ transform: `translate3d(${x}px, 0, 0)` }),
    });

    frontMotion.play(frames, { duration: dur, easing: "linear" }, finalize);
  }

  function openAnimated({ instant = false } = {}) {
    if (destroyed || !isEnabled()) return;
    group?.closeExcept(handle);
    const fromReveal = sampleCurrentReveal();
    if (actions) actions.inert = false;
    settleTo(true, { fromReveal, velocity: 0, instant });
  }

  function closeAnimated({ instant = false } = {}) {
    if (destroyed) return;
    const fromReveal = sampleCurrentReveal();
    if (!open && !tracking && !settling && fromReveal === 0) {
      syncA11y();
      return;
    }
    settleTo(false, { fromReveal, velocity: 0, instant });
  }

  function reset() {
    tracking = false;
    settling = false;
    open = false;
    currentReveal = 0;
    dragStartReveal = 0;
    frontMotion.cancel();
    setTrackingAttr(false);
    group?._clearOpen(handle);
    syncA11y();
  }

  function syncMode() {
    if (!isEnabled() && (open || tracking || currentReveal > 0)) {
      reset();
      return;
    }
    syncA11y();
  }

  if (toggle) {
    addManagedListener(cleanups, ac, toggle, "click", (event) => {
      event.stopPropagation();
      if (!isEnabled()) return;
      if (open) closeAnimated();
      else openAnimated();
    });
  }

  if (front) {
    addManagedListener(cleanups, ac, front, "click", (event) => {
      if (!open) return;
      if (toggle && containsNode(toggle, event.target)) return;
      event.preventDefault();
      event.stopPropagation();
      closeAnimated();
    }, true);
  }

  let unregister = null;
  if (router && front) {
    unregister = router.register({
      get priority() {
        return open || settling ? 90 : 80;
      },
      allowMouse: false,
      allowRowMain: true,
      accepts(ctx) {
        if (destroyed || !isEnabled()) return false;
        return containsNode(front, ctx.target);
      },
      reserveTouchMove(ctx) {
        if (!isEnabled()) return false;
        const ax = Math.abs(ctx.dx);
        const ay = Math.abs(ctx.dy);
        return ax > 2 && ax >= ay * AXIS_RATIO && (open || settling || ctx.dx < 0);
      },
      lock(ctx) {
        if (!isEnabled() || ctx.axis !== "x") return false;
        const sampled = settling ? sampleTranslate(front, win) : null;
        const initialReveal = sampled
          ? clamp(-sampled.x, 0, revealWidth + ROW_OVERTRAVEL_LIMIT)
          : (open ? revealWidth : 0);
        if (!open && initialReveal <= 0 && ctx.dx >= 0) return false;
        group?.closeExcept(handle);
        settling = false;
        tracking = true;
        dragStartReveal = initialReveal;
        currentReveal = initialReveal;
        if (actions) actions.inert = false;
        setTrackingAttr(true);
        if (sampled) {
          frontMotion.hold({ transform: `translate3d(${-initialReveal}px, 0, 0)` });
        }
        return true;
      },
      move(ctx) {
        if (!tracking) return;
        const raw = dragStartReveal - ctx.dx;
        const reveal = raw > revealWidth
          ? revealWidth + rubberBand(raw - revealWidth, ROW_OVERTRAVEL_LIMIT)
          : Math.max(0, raw);
        currentReveal = reveal;
        frontMotion.hold({ transform: `translate3d(${-reveal}px, 0, 0)` });
      },
      release(ctx) {
        if (!tracking) return;
        tracking = false;
        const v = ctx.vx || 0;
        const dist = Math.abs(ctx.dx);
        let shouldOpen;
        if (!open) {
          if (v <= -ROW_FLICK_VELOCITY && dist >= ROW_FLICK_MIN_PX) shouldOpen = true;
          else if (v >= ROW_FLICK_VELOCITY && dist >= ROW_FLICK_MIN_PX) shouldOpen = false;
          else shouldOpen = currentReveal >= ROW_OPEN_COMMIT_PX;
        } else {
          if (v >= ROW_FLICK_VELOCITY && dist >= ROW_FLICK_MIN_PX) shouldOpen = false;
          else if (v <= -ROW_FLICK_VELOCITY && dist >= ROW_FLICK_MIN_PX) shouldOpen = true;
          else shouldOpen = currentReveal >= ROW_CLOSE_THRESHOLD_PX;
        }
        settleTo(shouldOpen, { fromReveal: currentReveal, velocity: v });
      },
      cancel(reason) {
        if (!tracking) return;
        tracking = false;
        const instant = reason === "blur" || reason === "reset" || reason === "unregistered";
        settleTo(open, { fromReveal: currentReveal, velocity: 0, instant });
      },
    });
  }

  let unsubReduced = null;
  if (router?._onReducedMotionChange) {
    unsubReduced = router._onReducedMotionChange((matches) => {
      if (matches && !destroyed && settling) {
        frontMotion.finish();
      }
    });
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    reset();
    if (unregister) {
      unregister();
      unregister = null;
    }
    if (unsubReduced) {
      unsubReduced();
      unsubReduced = null;
    }
    group?._unregister(handle);
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
    frontMotion.destroy();
  }

  const handle = {
    openAnimated,
    closeAnimated,
    reset,
    isOpen: () => open,
    destroy,
    _contains: (node) => containsNode(row, node),
    _syncMode: syncMode,
  };

  group?._register(handle);
  syncA11y();

  return handle;
}

function findPressSpec(el) {
  for (const spec of PRESS_SPECS) {
    if (matchesSelector(el, spec.selector)) return spec;
  }
  return null;
}

/**
 * Delegated WAAPI tactile press micro-scale feedback.
 * Cancels immediately on drag/scroll (>8px), disabled controls, or reduced motion.
 */
export function attachTactilePress({
  root = globalThis.document,
  reducedMotion = null,
} = {}) {
  const doc = root?.ownerDocument || root || globalThis.document || null;
  const win = doc?.defaultView || globalThis.window || null;
  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];

  const releasingSlots = new Map();
  let destroyed = false;
  let activeEl = null;
  let activeSlot = null;
  let activeSpec = null;
  let activePointerId = null;
  let startX = 0;
  let startY = 0;

  function isReduced() {
    if (typeof reducedMotion === "function") return Boolean(reducedMotion());
    return prefersReducedMotion(win);
  }

  function clearReleasingFor(el) {
    const existing = releasingSlots.get(el);
    if (existing) {
      releasingSlots.delete(el);
      existing.destroy();
    }
  }

  function cancelPress() {
    if (activeSlot) {
      activeSlot.destroy();
      activeSlot = null;
    }
    activeEl = null;
    activeSpec = null;
    activePointerId = null;
  }

  function releasePress() {
    if (!activeSlot || !activeSpec || !activeEl) {
      cancelPress();
      return;
    }
    const el = activeEl;
    const slot = activeSlot;
    const spec = activeSpec;
    activeEl = null;
    activeSlot = null;
    activeSpec = null;
    activePointerId = null;

    if (isReduced()) {
      slot.destroy();
      return;
    }
    clearReleasingFor(el);
    releasingSlots.set(el, slot);
    slot.play(
      [{ transform: `scale(${spec.scale})` }, { transform: "scale(1)" }],
      { duration: spec.up, easing: EASE_SPRING },
      () => {
        if (releasingSlots.get(el) === slot) releasingSlots.delete(el);
        slot.destroy();
      },
    );
  }

  function onPointerDown(event) {
    if (destroyed || isReduced()) return;
    if (event.isPrimary === false) return;
    if (event.pointerType === "mouse" && event.button !== 0) return;

    const target = closestMatch(event.target, PRESS_ALL_SELECTOR);
    if (!target) return;
    if (target.disabled || target.getAttribute?.("aria-disabled") === "true") return;
    if (target.hasAttribute?.("data-gesture-tracking") || target.hasAttribute?.("data-gesture-ignore")) return;
    if (target.id === "readReply") return;

    const spec = findPressSpec(target);
    if (!spec) return;

    const animTarget = matchesSelector(target, ".effort-step, .seg-tab")
      ? (target.querySelector?.(".effort-label, .seg-tab__label") || target)
      : target;
    if (typeof animTarget.animate !== "function") return;

    cancelPress();
    clearReleasingFor(animTarget);
    activeEl = animTarget;
    activeSpec = spec;
    activePointerId = event.pointerId ?? 0;
    startX = event.clientX ?? 0;
    startY = event.clientY ?? 0;

    activeSlot = createMotionSlot(animTarget);
    activeSlot.play(
      [{ transform: "scale(1)" }, { transform: `scale(${spec.scale})` }],
      { duration: spec.down, easing: EASE_PRESS_DOWN },
      () => {
        if (activeEl === animTarget && activeSlot) {
          activeSlot.hold({ transform: `scale(${spec.scale})` });
        }
      },
    );
  }

  function onPointerMove(event) {
    if (!activeEl) return;
    if ((event.pointerId ?? 0) !== activePointerId) return;
    if (Math.hypot((event.clientX ?? startX) - startX, (event.clientY ?? startY) - startY) > SLOP_PX) {
      cancelPress();
    }
  }

  function onPointerUp(event) {
    if (!activeEl) return;
    if ((event.pointerId ?? 0) !== activePointerId) return;
    releasePress();
  }

  function onPointerCancel(event) {
    if (!activeEl) return;
    if (event && (event.pointerId ?? 0) !== activePointerId) return;
    cancelPress();
  }

  if (root) {
    addManagedListener(cleanups, ac, root, "pointerdown", onPointerDown, { passive: true });
  }
  const moveTarget = doc || root;
  if (moveTarget) {
    addManagedListener(cleanups, ac, moveTarget, "pointermove", onPointerMove, { passive: true });
    addManagedListener(cleanups, ac, moveTarget, "pointerup", onPointerUp, { passive: true });
    addManagedListener(cleanups, ac, moveTarget, "pointercancel", onPointerCancel, { passive: true });
  }
  if (win) {
    addManagedListener(cleanups, ac, win, "blur", cancelPress, { passive: true });
    cleanups.push(observeReducedMotion((matches) => {
      if (matches && !destroyed) {
        cancelPress();
        for (const slot of releasingSlots.values()) {
          slot.destroy();
        }
        releasingSlots.clear();
      }
    }, win));
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    cancelPress();
    for (const slot of releasingSlots.values()) {
      slot.destroy();
    }
    releasingSlots.clear();
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort errors.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
  }

  return { destroy };
}
