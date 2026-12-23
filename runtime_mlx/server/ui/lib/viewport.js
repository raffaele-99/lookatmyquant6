/**
 * Visual viewport keyboard compensation, reduced-motion helpers, and CSP-safe WAAPI motion slots.
 * Zero top-level browser global reads so module evaluation stays safe in non-DOM runtimes (JSC).
 */

const KEYBOARD_DELTA_PX = 80;
const COMPACT_VIEWPORT_PX = 360;
const DEADBAND_PX = 0.5;
const FOLLOW_GAP_PX = 32;
const PINCH_MIN_SCALE = 0.99;
const PINCH_MAX_SCALE = 1.01;
const MIN_TEXTAREA_ROWS = 1;
const MAX_TEXTAREA_ROWS = 6;
const COMPACT_TEXTAREA_ROWS = 3;

function clamp(n, low, high) {
  return Math.min(high, Math.max(low, n));
}

/**
 * Returns true when the user prefers reduced motion.
 */
export function prefersReducedMotion(win = globalThis.window) {
  try {
    return Boolean(win?.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches);
  } catch {
    return false;
  }
}

/**
 * Observes changes to `(prefers-reduced-motion: reduce)` and returns an idempotent unsubscribe fn.
 */
export function observeReducedMotion(callback, win = globalThis.window) {
  if (typeof callback !== "function") return () => {};
  let mq = null;
  try {
    mq = win?.matchMedia?.("(prefers-reduced-motion: reduce)") || null;
  } catch {
    mq = null;
  }
  if (!mq) return () => {};

  let active = true;
  const onChange = (event) => {
    if (!active) return;
    const matches = typeof event?.matches === "boolean" ? event.matches : Boolean(mq.matches);
    callback(matches);
  };

  if (typeof mq.addEventListener === "function") {
    mq.addEventListener("change", onChange);
  } else if (typeof mq.addListener === "function") {
    mq.addListener(onChange);
  }

  return () => {
    if (!active) return;
    active = false;
    if (typeof mq.removeEventListener === "function") {
      mq.removeEventListener("change", onChange);
    } else if (typeof mq.removeListener === "function") {
      mq.removeListener(onChange);
    }
  };
}

/**
 * Single-owner CSP-safe WAAPI slot.
 * Uses paused 2-keyframe animations for 1:1 tracking (fallback: zero-duration fill)
 * and cancels finished animations cleanly after `onFinish` so zero animations leak.
 */
export function createMotionSlot(element) {
  let active = null;
  let holding = false;
  let gen = 0;
  let destroyed = false;

  function clearActive() {
    if (!active) return;
    const anim = active;
    active = null;
    holding = false;
    anim.onfinish = null;
    anim.oncancel = null;
    try {
      anim.cancel();
    } catch {
      // Ignore cancellation errors on detached/stubbed targets.
    }
  }

  function swallowRejection(anim) {
    if (anim?.finished && typeof anim.finished.catch === "function") {
      anim.finished.catch(() => {});
    }
  }

  function hold(frame) {
    if (destroyed || !element || typeof element.animate !== "function" || !frame) return;
    gen++;

    if (active && holding && active.effect && typeof active.effect.setKeyframes === "function") {
      try {
        active.effect.setKeyframes([frame, frame]);
        // Nudge currentTime within [0, 1] so WebKit/Safari flushes compositor cache for paused [f, f] frames.
        try {
          active.currentTime = active.currentTime === 0 ? 0.5 : 0;
        } catch {
          // Ignore when currentTime is read-only.
        }
        return;
      } catch {
        // Recreate below if updating keyframes fails.
      }
    }

    clearActive();

    try {
      const anim = element.animate([frame, frame], { duration: 1, fill: "both" });
      if (anim) {
        swallowRejection(anim);
        if (typeof anim.pause === "function") {
          anim.pause();
          try {
            anim.currentTime = 0;
          } catch {
            // Some minimal environments disallow setting currentTime.
          }
          active = anim;
          holding = true;
          return;
        }
        try {
          anim.cancel();
        } catch {
          // Proceed to zero-duration fallback.
        }
      }
    } catch {
      // Fall through to zero-duration fallback.
    }

    try {
      const fallback = element.animate([frame, frame], { duration: 0, fill: "forwards" });
      if (fallback) {
        swallowRejection(fallback);
        active = fallback;
        holding = true;
      }
    } catch {
      // No-op when animation creation fails.
    }
  }

  function play(keyframes, options = {}, onFinish = null) {
    const myGen = ++gen;
    clearActive();
    if (destroyed) return;

    const duration = Number.isFinite(options?.duration) ? Math.max(0, options.duration) : 0;
    const infinite = options?.iterations === Infinity;
    if (
      !element ||
      typeof element.animate !== "function" ||
      !Array.isArray(keyframes) ||
      keyframes.length === 0 ||
      (!infinite && duration <= 0)
    ) {
      if (myGen === gen && typeof onFinish === "function") onFinish();
      return;
    }

    const opts = {
      fill: infinite ? "none" : "forwards",
      ...options,
      duration,
    };

    let anim = null;
    try {
      anim = element.animate(keyframes, opts);
    } catch {
      anim = null;
    }
    if (!anim) {
      if (myGen === gen && typeof onFinish === "function") onFinish();
      return;
    }

    swallowRejection(anim);
    active = anim;
    holding = false;
    if (infinite) return;

    anim.onfinish = () => {
      if (myGen !== gen) return;
      if (active === anim) {
        active = null;
        holding = false;
      }
      anim.onfinish = null;
      anim.oncancel = null;
      try {
        if (typeof onFinish === "function") onFinish();
      } finally {
        try {
          anim.cancel();
        } catch {
          // Ignore cancel errors after completion.
        }
      }
    };
  }

  function cancel() {
    gen++;
    clearActive();
  }

  function destroy() {
    destroyed = true;
    gen++;
    clearActive();
  }

  return {
    hold,
    play,
    cancel,
    destroy,
  };
}

/**
 * Pure keyboard dock lift calculation (in CSS px).
 * Prevents double-lifting when `interactive-widget=resizes-content` resizes the layout viewport.
 */
export function computeDockOffset({
  layoutHeight = 0,
  shellBottom = layoutHeight,
  visualHeight = layoutHeight,
  offsetTop = 0,
  bottomPadding = 0,
} = {}) {
  const H = Number.isFinite(layoutHeight) ? Math.max(0, layoutHeight) : 0;
  if (H <= 0) return 0;

  const V = Number.isFinite(visualHeight) ? clamp(visualHeight, 0, H) : H;
  const top = Number.isFinite(offsetTop) ? clamp(offsetTop, 0, Math.max(0, H - V)) : 0;
  const bottom = Number.isFinite(shellBottom) ? clamp(shellBottom, 0, H) : H;
  const occlusion = Math.max(0, bottom - top - V);
  const pad = Number.isFinite(bottomPadding) ? bottomPadding : 0;
  const sparePadding = Math.max(0, pad - 10);

  return Math.max(0, occlusion - sparePadding);
}

function estimateTextareaRows(input, maxRows) {
  const value = typeof input?.value === "string" ? input.value : "";
  if (!value) return MIN_TEXTAREA_ROWS;
  const explicitLines = value.split("\n");
  const cols = Number.isFinite(input.clientWidth) && input.clientWidth > 0
    ? Math.max(16, Math.floor(input.clientWidth / 8.5))
    : 38;
  let total = 0;
  for (const line of explicitLines) {
    total += Math.max(1, Math.ceil(line.length / cols));
  }
  return clamp(total, MIN_TEXTAREA_ROWS, maxRows);
}

/**
 * Tracks `window.visualViewport` resize/scroll on iOS Safari & Android Chrome.
 * Lifts `#composer-root` (`dock`) and shifts `.chat-tail` (`tail`) via WAAPI motion slots,
 * mirrors `--kb-offset` and `--vvh` via CSP-safe `adoptedStyleSheets`, and manages
 * `data-keyboard-open` / `data-compact-viewport` attributes with complete teardown.
 */
export function createViewportController({
  win = globalThis.window,
  shell = null,
  dock = null,
  form = null,
  input = null,
  log = null,
  tail = null,
  popover = null,
  updateScroll = null,
} = {}) {
  const doc = shell?.ownerDocument || dock?.ownerDocument || win?.document || null;
  const vv = win?.visualViewport || null;
  const dockMotion = dock ? createMotionSlot(dock) : null;
  const tailMotion = tail ? createMotionSlot(tail) : null;

  const ac = typeof AbortController === "function" ? new AbortController() : null;
  const cleanups = [];
  let resizeObserver = null;
  let adoptedSheet = null;
  let lastCssRule = "";
  let rafId = null;
  let destroyed = false;

  let cachedBottomPadding = null;
  let baselineVisualHeight = 0;
  let currentOffset = 0;
  let zeroFrames = 0;
  let keyboardOpen = false;
  let compactViewport = false;

  const supportsFieldSizing = Boolean(win?.CSS?.supports?.("field-sizing", "content"));

  function on(target, type, fn, opts = false) {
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
        // Ignore removal errors on stubs.
      }
    });
  }

  function ensureAdoptedSheet() {
    if (adoptedSheet) return adoptedSheet;
    const SheetCtor = win?.CSSStyleSheet || globalThis.CSSStyleSheet;
    const sheets = doc?.adoptedStyleSheets;
    if (!sheets || typeof sheets[Symbol.iterator] !== "function" || typeof SheetCtor !== "function") {
      return null;
    }
    try {
      const sheet = new SheetCtor();
      if (typeof sheet.replaceSync !== "function") return null;
      sheet.replaceSync("");
      doc.adoptedStyleSheets = [...sheets, sheet];
      adoptedSheet = sheet;
      return sheet;
    } catch {
      return null;
    }
  }

  function updateCssVars(offset, visualHeight) {
    const sheet = ensureAdoptedSheet();
    if (!sheet) return;
    const rule = visualHeight > 0
      ? `:root { --kb-offset: ${offset}px; --vvh: ${visualHeight}px; }`
      : `:root { --kb-offset: ${offset}px; }`;
    if (rule === lastCssRule) return;
    lastCssRule = rule;
    try {
      sheet.replaceSync(rule);
    } catch {
      // Ignore stylesheet update failure in constrained environments.
    }
  }

  function readBottomPadding() {
    if (cachedBottomPadding !== null) return cachedBottomPadding;
    if (!dock || typeof win?.getComputedStyle !== "function") {
      cachedBottomPadding = 0;
      return 0;
    }
    try {
      const val = parseFloat(win.getComputedStyle(dock).paddingBottom);
      cachedBottomPadding = Number.isFinite(val) ? Math.max(0, val) : 0;
    } catch {
      cachedBottomPadding = 0;
    }
    return cachedBottomPadding;
  }

  function isComposerFocused() {
    const activeEl = doc?.activeElement || null;
    if (!activeEl) return false;
    if (input && activeEl === input) return true;
    if (dock && typeof dock.contains === "function" && dock.contains(activeEl)) return true;
    if (form && typeof form.contains === "function" && form.contains(activeEl)) return true;
    if (popover && typeof popover.contains === "function" && popover.contains(activeEl)) return true;
    return false;
  }

  function syncTextareaRows() {
    if (supportsFieldSizing || !input || input.localName !== "textarea") return;
    const maxRows = compactViewport ? COMPACT_TEXTAREA_ROWS : MAX_TEXTAREA_ROWS;
    const nextRows = estimateTextareaRows(input, maxRows);
    if (input.rows !== nextRows) {
      input.rows = nextRows;
    }
  }

  function setShellAttr(name, present) {
    if (!shell) return;
    if (present) {
      shell.setAttribute?.(name, "");
    } else {
      shell.removeAttribute?.(name);
    }
  }

  function cancelRaf() {
    if (rafId !== null && typeof win?.cancelAnimationFrame === "function") {
      win.cancelAnimationFrame(rafId);
    }
    rafId = null;
  }

  function scheduleSync() {
    if (destroyed) return;
    if (typeof win?.requestAnimationFrame !== "function") {
      sync();
      return;
    }
    if (rafId !== null) return;
    rafId = win.requestAnimationFrame(() => {
      rafId = null;
      if (!destroyed) sync();
    });
  }

  function applyLift(nextLift, cancelMotion = false) {
    const applyNodes = () => {
      if (cancelMotion) {
        dockMotion?.cancel();
        tailMotion?.cancel();
      } else {
        dockMotion?.hold({ transform: `translate3d(0, ${-nextLift}px, 0)` });
        tailMotion?.hold({ transform: `translate3d(0, ${nextLift}px, 0)` });
      }
    };

    if (typeof updateScroll === "function") {
      updateScroll(applyNodes);
      return;
    }

    const wasAtBottom = Boolean(
      log &&
      Number.isFinite(log.scrollHeight) &&
      Number.isFinite(log.clientHeight) &&
      Number.isFinite(log.scrollTop) &&
      log.scrollHeight - log.clientHeight - log.scrollTop < FOLLOW_GAP_PX,
    );
    applyNodes();
    if (wasAtBottom && log) {
      log.scrollTop = log.scrollHeight;
    }
  }

  function sync() {
    if (destroyed) return;

    const scale = Number.isFinite(vv?.scale) ? vv.scale : 1;
    if (scale < PINCH_MIN_SCALE || scale > PINCH_MAX_SCALE) {
      return;
    }

    const layoutHeight = Number.isFinite(doc?.documentElement?.clientHeight) && doc.documentElement.clientHeight > 0
      ? doc.documentElement.clientHeight
      : (Number.isFinite(win?.innerHeight) ? win.innerHeight : 0);

    const visualHeight = Number.isFinite(vv?.height) && vv.height > 0 ? vv.height : layoutHeight;
    const offsetTop = Number.isFinite(vv?.offsetTop) ? vv.offsetTop : 0;

    let shellBottom = layoutHeight;
    if (shell && typeof shell.getBoundingClientRect === "function") {
      const rect = shell.getBoundingClientRect();
      if (Number.isFinite(rect?.bottom) && rect.bottom > 0) {
        shellBottom = rect.bottom;
      }
    }

    if (!isComposerFocused() || baselineVisualHeight <= 0 || visualHeight > baselineVisualHeight) {
      baselineVisualHeight = Math.max(visualHeight, layoutHeight > 0 ? Math.min(layoutHeight, visualHeight) : visualHeight);
    }

    const rawOffset = computeDockOffset({
      layoutHeight,
      shellBottom,
      visualHeight,
      offsetTop,
      bottomPadding: readBottomPadding(),
    });

    const ratio = Number.isFinite(win?.devicePixelRatio) && win.devicePixelRatio > 0 ? win.devicePixelRatio : 1;
    const lift = Math.round(rawOffset * ratio) / ratio;

    const heightDrop = baselineVisualHeight > 0 ? baselineVisualHeight - visualHeight : 0;
    const nextKeyboardOpen = heightDrop >= KEYBOARD_DELTA_PX || lift >= KEYBOARD_DELTA_PX;
    const nextCompact = visualHeight > 0 && visualHeight < COMPACT_VIEWPORT_PX;

    if (nextKeyboardOpen !== keyboardOpen) {
      keyboardOpen = nextKeyboardOpen;
      setShellAttr("data-keyboard-open", keyboardOpen);
    }
    if (nextCompact !== compactViewport) {
      compactViewport = nextCompact;
      setShellAttr("data-compact-viewport", compactViewport);
    }

    syncTextareaRows();

    const roundedVvh = Math.round(visualHeight * ratio) / ratio;

    if (lift <= 0) {
      zeroFrames++;
      if (currentOffset !== 0) {
        currentOffset = 0;
        updateCssVars(0, roundedVvh);
        if (zeroFrames >= 2) {
          applyLift(0, true);
        } else {
          applyLift(0, false);
          if (typeof win?.requestAnimationFrame === "function") {
            scheduleSync();
          } else {
            applyLift(0, true);
          }
        }
      } else if (zeroFrames >= 2) {
        dockMotion?.cancel();
        tailMotion?.cancel();
        updateCssVars(0, roundedVvh);
      } else {
        updateCssVars(0, roundedVvh);
      }
      return;
    }

    zeroFrames = 0;
    if (currentOffset > 0 && Math.abs(lift - currentOffset) < DEADBAND_PX) {
      updateCssVars(currentOffset, roundedVvh);
      return;
    }

    currentOffset = lift;
    updateCssVars(lift, roundedVvh);
    applyLift(lift, false);
  }

  function reset() {
    cancelRaf();
    currentOffset = 0;
    zeroFrames = 0;
    if (keyboardOpen) {
      keyboardOpen = false;
      setShellAttr("data-keyboard-open", false);
    }
    if (compactViewport) {
      compactViewport = false;
      setShellAttr("data-compact-viewport", false);
    }
    dockMotion?.cancel();
    tailMotion?.cancel();
    if (adoptedSheet) {
      lastCssRule = "";
      try {
        adoptedSheet.replaceSync("");
      } catch {
        // Ignore clear error.
      }
    }
  }

  function onLayoutResize() {
    cachedBottomPadding = null;
    if (!isComposerFocused()) {
      baselineVisualHeight = 0;
    }
    scheduleSync();
  }

  if (vv) {
    on(vv, "resize", scheduleSync, { passive: true });
    on(vv, "scroll", scheduleSync, { passive: true });
  }
  if (win) {
    on(win, "resize", onLayoutResize, { passive: true });
    on(win, "orientationchange", onLayoutResize, { passive: true });
  }
  if (doc) {
    on(doc, "focusin", scheduleSync, { passive: true });
    on(doc, "focusout", scheduleSync, { passive: true });
  }
  if (input) {
    on(input, "input", () => {
      syncTextareaRows();
      scheduleSync();
    }, { passive: true });
  }

  const ResizeObserverCtor = win?.ResizeObserver || globalThis.ResizeObserver;
  if (typeof ResizeObserverCtor === "function" && (form || dock)) {
    try {
      resizeObserver = new ResizeObserverCtor(() => scheduleSync());
      if (form) resizeObserver.observe(form);
      if (dock && dock !== form) resizeObserver.observe(dock);
    } catch {
      resizeObserver = null;
    }
  }

  sync();

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    reset();
    if (ac) {
      try {
        ac.abort();
      } catch {
        // Ignore abort error.
      }
    }
    while (cleanups.length) {
      const fn = cleanups.pop();
      fn();
    }
    if (resizeObserver) {
      try {
        resizeObserver.disconnect();
      } catch {
        // Ignore disconnect error.
      }
      resizeObserver = null;
    }
    dockMotion?.destroy();
    tailMotion?.destroy();
    if (adoptedSheet && doc?.adoptedStyleSheets && typeof doc.adoptedStyleSheets[Symbol.iterator] === "function") {
      doc.adoptedStyleSheets = [...doc.adoptedStyleSheets].filter((s) => s !== adoptedSheet);
      adoptedSheet = null;
    }
  }

  return {
    sync,
    reset,
    getOffset: () => currentOffset,
    isKeyboardOpen: () => keyboardOpen,
    destroy,
  };
}
