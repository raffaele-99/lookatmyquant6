import { h } from "../lib/dom.js";

/**
 * Reusable CSS-anchored Popover (zero inline styles, strict listener teardown on close).
 * When `detachedPanel` is true, caller mounts `panel` inside a higher relative container
 * (e.g. `.composer`) so the popover floats cleanly above multi-line input areas.
 */
export function createPopover({
  id,
  triggerEl,
  placement = "top-start",
  detachedPanel = false,
  ariaLabel = "Options",
  onOpen = null,
  onClose = null,
} = {}) {
  let openState = false;

  const panel = h("div", {
    id,
    className: `popover-panel popover-panel--${placement}`,
    role: "dialog",
    "aria-label": ariaLabel,
    hidden: true,
  });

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

  function open() {
    if (openState) return;
    openState = true;
    panel.hidden = false;
    if (triggerEl) triggerEl.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onDocPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    if (typeof onOpen === "function") onOpen();
  }

  function close({ restoreFocus = false, silent = false } = {}) {
    if (!openState) return;
    openState = false;
    panel.hidden = true;
    if (triggerEl) triggerEl.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onDocPointerDown, true);
    window.removeEventListener("keydown", onKeyDown);
    if (!silent && typeof onClose === "function") onClose();
    if (restoreFocus && triggerEl?.isConnected) {
      triggerEl.focus({ preventScroll: true });
    }
  }

  function toggle() {
    if (openState) close();
    else open();
  }

  return {
    el: anchor,
    panel,
    open,
    close,
    toggle,
    isOpen: () => openState,
  };
}
