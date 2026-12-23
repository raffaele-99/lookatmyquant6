import { h } from "../lib/dom.js";
import { createMotionSlot, prefersReducedMotion } from "../lib/viewport.js";

const ENTER_FRAMES = [
  { opacity: 0, transform: "translate3d(0, 5px, 0) scale(0.985)" },
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
];

const EXIT_FRAMES = [
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
  { opacity: 0, transform: "translate3d(0, 4px, 0) scale(0.985)" },
];

/**
 * Reusable CSS-anchored Popover with compositor-only WAAPI enter/exit choreography
 * and strict immediate listener teardown on close.
 */
export function createPopover({
  id,
  triggerEl,
  placement = "top-start",
  detachedPanel = false,
  ariaLabel = "Options",
  onOpen = null,
  onClose = null,
  onStateChange = null,
} = {}) {
  let openState = false;
  let animGen = 0;

  const panel = h("div", {
    id,
    className: `popover-panel popover-panel--${placement}`,
    role: "dialog",
    "aria-label": ariaLabel,
    hidden: true,
  });

  const motion = createMotionSlot(panel);

  const anchor = detachedPanel
    ? h("span", { className: "popover-anchor popover-anchor--detached" }, triggerEl)
    : h("span", { className: "popover-anchor" }, triggerEl, panel);

  if (triggerEl) {
    triggerEl.setAttribute("aria-haspopup", "dialog");
    triggerEl.setAttribute("aria-expanded", "false");
    if (id) triggerEl.setAttribute("aria-controls", id);
  }

  function onDocPointerDown(event) {
    if (!openState) return;
    if (!anchor.isConnected || !panel.isConnected) {
      close();
      return;
    }
    const target = event.target;
    if (!anchor.contains(target) && !panel.contains(target)) {
      close();
    }
  }

  function onKeyDown(event) {
    if (event.key === "Escape" && openState) {
      event.preventDefault();
      event.stopPropagation();
      close({ restoreFocus: true });
    }
  }

  function open(meta = {}) {
    if (openState) return;
    const gen = ++animGen;
    openState = true;
    panel.hidden = false;
    panel.inert = false;
    if (triggerEl) triggerEl.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onDocPointerDown, true);
    window.addEventListener("keydown", onKeyDown);

    if (!prefersReducedMotion() && typeof panel.animate === "function") {
      motion.play(
        ENTER_FRAMES,
        { duration: 150, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" },
        () => {
          if (gen !== animGen) return;
        },
      );
    } else {
      motion.cancel();
    }

    if (typeof onStateChange === "function") onStateChange(true, meta);
    if (typeof onOpen === "function") onOpen(meta);
  }

  function close({ restoreFocus = false, silent = false, immediate = false } = {}) {
    if (!openState) {
      if (immediate && !panel.hidden) motion.finish();
      return;
    }
    const gen = ++animGen;
    openState = false;
    if (triggerEl) triggerEl.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onDocPointerDown, true);
    window.removeEventListener("keydown", onKeyDown);

    if (typeof onStateChange === "function") onStateChange(false, { silent });
    if (!silent && typeof onClose === "function") onClose();
    if (restoreFocus && triggerEl?.isConnected) {
      triggerEl.focus({ preventScroll: true });
    }

    if (immediate || prefersReducedMotion() || typeof panel.animate !== "function") {
      motion.cancel();
      panel.hidden = true;
      panel.inert = false;
      return;
    }

    panel.inert = true;
    motion.play(
      EXIT_FRAMES,
      { duration: 120, easing: "cubic-bezier(0.20, 0, 0, 1)", fill: "both" },
      () => {
        if (gen !== animGen || openState) return;
        panel.hidden = true;
        panel.inert = false;
      },
    );
  }

  function toggle(meta = {}) {
    if (openState) close();
    else open(meta);
  }

  function destroy() {
    ++animGen;
    const wasOpen = openState;
    if (openState) {
      openState = false;
      document.removeEventListener("pointerdown", onDocPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
    }
    motion.destroy();
    panel.hidden = true;
    panel.inert = false;
    if (triggerEl) triggerEl.setAttribute("aria-expanded", "false");
    if (wasOpen && typeof onStateChange === "function") onStateChange(false, { silent: true });
  }

  return {
    el: anchor,
    panel,
    open,
    close,
    toggle,
    destroy,
    isOpen: () => openState,
  };
}
