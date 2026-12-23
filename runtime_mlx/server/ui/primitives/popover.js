import { h } from "../lib/dom.js";

/**
 * Reusable CSS-anchored Popover (zero inline styles, strict listener teardown on close).
 */
export function createPopover({
  id,
  triggerEl,
  placement = "top-start",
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

  const anchor = h("span", { className: "popover-anchor" }, triggerEl, panel);

  if (triggerEl) {
    triggerEl.setAttribute("aria-haspopup", "dialog");
    triggerEl.setAttribute("aria-expanded", "false");
    if (id) triggerEl.setAttribute("aria-controls", id);
  }

  function onDocPointerDown(event) {
    if (!openState) return;
    if (!anchor.isConnected) {
      close();
      return;
    }
    if (!anchor.contains(event.target)) {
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
