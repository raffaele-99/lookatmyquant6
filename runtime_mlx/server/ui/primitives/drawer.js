import { h } from "../lib/dom.js";
import { Button } from "./button.js";

/**
 * Accessible slide-over Drawer (desktop >=768px, right or left) / Bottom Sheet (mobile <768px).
 */
export function createDrawer({ id, title = "", side = "right", headerActions = null, onClose = null } = {}) {
  let opener = null;
  let openState = false;

  const titleEl = h("h2", { id: `${id}-title`, className: "drawer-title" }, title);
  const closeBtn = Button({
    iconName: "close",
    variant: "ghost",
    size: "sm",
    ariaLabel: `Close ${title || "panel"}`,
    onClick: () => close(),
  });
  const headerControls = h("div", { className: "drawer-header__actions" }, headerActions, closeBtn);
  const body = h("div", { className: "drawer-body" });
  const footer = h("div", { className: "drawer-footer" });
  const panel = h(
    "div",
    {
      className: side === "left" ? "drawer-panel drawer-panel--left" : "drawer-panel",
      role: "dialog",
      "aria-modal": "true",
      "aria-labelledby": `${id}-title`,
      tabIndex: -1,
    },
    h("div", { className: "drawer-handle", "aria-hidden": "true" }),
    h("div", { className: "drawer-header" }, titleEl, headerControls),
    body,
    footer,
  );

  const layer = h(
    "div",
    {
      id,
      className: side === "left" ? "drawer-layer drawer-layer--left" : "drawer-layer",
      hidden: true,
      onClick: (event) => {
        if (event.target === layer) close();
      },
    },
    panel,
  );

  function onKeyDown(event) {
    if (event.key === "Escape" && openState) {
      event.preventDefault();
      close();
    }
  }

  function open({ focusEl = null } = {}) {
    if (!openState) {
      opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      openState = true;
      layer.hidden = false;
      window.addEventListener("keydown", onKeyDown);
    }
    const target = focusEl || closeBtn;
    queueMicrotask(() => {
      if (openState && target && typeof target.focus === "function") {
        target.focus({ preventScroll: true });
      }
    });
  }

  function close({ silent = false } = {}) {
    if (!openState) return;
    openState = false;
    layer.hidden = true;
    window.removeEventListener("keydown", onKeyDown);
    if (!silent && typeof onClose === "function") onClose();
    if (opener && opener.isConnected) {
      opener.focus({ preventScroll: true });
    }
    opener = null;
  }

  return {
    el: layer,
    body,
    footer,
    setTitle(next) {
      titleEl.textContent = next;
      closeBtn.setAttribute("aria-label", `Close ${next || "panel"}`);
    },
    open,
    close,
    isOpen: () => openState,
  };
}
