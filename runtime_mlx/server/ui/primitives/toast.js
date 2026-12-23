import { announce, h } from "../lib/dom.js";
import { prefersReducedMotion } from "../lib/viewport.js";

const MAX_VISIBLE_TOASTS = 2;

function isMobileToastViewport() {
  return typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    Boolean(window.matchMedia("(max-width: 767px)").matches);
}

export function createToastHost(rootEl) {
  const active = [];
  const exiting = new Set();

  function cancelAnim(entry) {
    if (entry.anim) {
      try {
        entry.anim.cancel();
      } catch {
        // Ignore.
      }
      entry.anim = null;
    }
  }

  function removeEntry(entry, { immediate = false } = {}) {
    if (entry.removed) return;
    const idx = active.indexOf(entry);
    if (idx !== -1) active.splice(idx, 1);
    clearTimeout(entry.timer);
    cancelAnim(entry);

    if (immediate || prefersReducedMotion() || typeof entry.node.animate !== "function") {
      entry.removed = true;
      entry.node.remove();
      return;
    }

    entry.removed = true;
    const dy = isMobileToastViewport() ? -8 : 8;
    try {
      const anim = entry.node.animate(
        [
          { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
          { opacity: 0, transform: `translate3d(0, ${dy}px, 0) scale(0.98)` },
        ],
        { duration: 140, easing: "cubic-bezier(0.20, 0, 0, 1)", fill: "both" },
      );
      entry.anim = anim;
      exiting.add(entry);
      anim.onfinish = () => {
        exiting.delete(entry);
        entry.anim = null;
        try {
          anim.cancel();
        } catch {
          // Ignore.
        }
        entry.node.remove();
      };
    } catch {
      entry.node.remove();
    }
  }

  function show(message, { tone = "neutral", duration = 3600, screenReader = true } = {}) {
    if (!message) return;
    if (screenReader) announce(message);
    if (!rootEl) return;

    // Deduplicate/replace any currently visible toast with the same message synchronously.
    const existing = active.find((item) => item.message === message);
    if (existing) removeEntry(existing, { immediate: true });

    // Cap visible toasts so rapid actions never obscure mobile controls.
    while (active.length >= MAX_VISIBLE_TOASTS) {
      removeEntry(active[0], { immediate: true });
    }

    const classes = ["toast"];
    if (tone && tone !== "neutral") classes.push(`toast--${tone}`);
    const node = h("div", { className: classes.join(" "), role: "status" }, message);
    const entry = { message, node, timer: null, anim: null, removed: false };
    entry.timer = setTimeout(() => removeEntry(entry), duration);
    node.addEventListener("click", () => removeEntry(entry), { once: true });

    active.push(entry);
    rootEl.append(node);

    if (!prefersReducedMotion() && typeof node.animate === "function") {
      const dy = isMobileToastViewport() ? -10 : 10;
      try {
        const anim = node.animate(
          [
            { opacity: 0, transform: `translate3d(0, ${dy}px, 0) scale(0.98)` },
            { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
          ],
          { duration: 200, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" },
        );
        entry.anim = anim;
        anim.onfinish = () => {
          if (entry.anim !== anim) return;
          entry.anim = null;
          try {
            anim.cancel();
          } catch {
            // Ignore.
          }
        };
      } catch {
        entry.anim = null;
      }
    }
  }

  function destroy() {
    while (active.length) {
      removeEntry(active[0], { immediate: true });
    }
    for (const entry of exiting) {
      cancelAnim(entry);
      entry.node.remove();
    }
    exiting.clear();
  }

  return { show, destroy };
}
