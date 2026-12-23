import { h } from "../lib/dom.js";
import { attachDrawerGestures } from "../lib/gestures.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { Button } from "./button.js";

let openDrawerCount = 0;

function setAppInert(inert) {
  const appEl = typeof document !== "undefined" ? document.getElementById("app") : null;
  if (appEl && "inert" in appEl) {
    appEl.inert = Boolean(inert);
  }
}

function getFocusableElements(container) {
  if (!container || typeof container.querySelectorAll !== "function") return [];
  const selector = [
    "a[href]",
    "button:not([disabled])",
    "input:not([disabled]):not([type='hidden'])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    "summary",
    "[tabindex]:not([tabindex='-1'])",
  ].join(",");
  const nodes = [...container.querySelectorAll(selector)];
  const getStyle = typeof window !== "undefined" && typeof window.getComputedStyle === "function"
    ? window.getComputedStyle
    : null;
  return nodes.filter((node) => {
    if (node.hidden || node.inert) return false;
    // Mobile Settings hides the whole category rail or pane through CSS.
    if (node.getClientRects && !node.getClientRects().length) return false;
    if (typeof node.tabIndex === "number" && node.tabIndex < 0) return false;
    if (typeof node.closest === "function" && node.closest("[hidden],[inert]")) return false;
    if (getStyle) {
      try {
        const cs = getStyle(node);
        if (cs.display === "none" || cs.visibility === "hidden") return false;
      } catch {
        // Ignore stub elements.
      }
    }
    return true;
  });
}

function hasOpenModalDialog() {
  return typeof document !== "undefined" &&
    typeof document.querySelector === "function" &&
    Boolean(document.querySelector("dialog[open]"));
}

function isMobileSheetViewport() {
  return typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    Boolean(window.matchMedia("(max-width: 767px)").matches);
}

/**
 * Accessible slide-over Drawer (desktop >=768px, right or left) / Bottom Sheet (mobile <768px)
 * with separated optical backdrop, focus trap, explicit lifecycle phases, unconditional
 * deactivation hooks, and 1:1 gesture support.
 */
export function createDrawer({
  id,
  title = "",
  side = "right",
  headerActions = null,
  onClose = null,
  onDeactivate = null,
} = {}) {
  let opener = null;
  let phase = "closed"; // closed | preview | opening | open | closing
  let lifecycleGen = 0;
  let countedOpen = false;
  let gestures = null;

  const titleEl = h("h2", { id: `${id}-title`, className: "drawer-title" }, title);
  const closeBtn = Button({
    iconName: "close",
    variant: "ghost",
    size: "sm",
    ariaLabel: `Close ${title || "panel"}`,
    onClick: () => close(),
  });
  const headerControls = h("div", { className: "drawer-header__actions" }, headerActions, closeBtn);
  const handle = h("div", { className: "drawer-handle", "aria-hidden": "true" });
  const header = h("div", { className: "drawer-header" }, titleEl, headerControls);
  const body = h("div", { className: "drawer-body" });
  const footer = h("div", { className: "drawer-footer" });
  const backdrop = h("div", { className: "drawer-backdrop", "aria-hidden": "true" });

  const panel = h(
    "div",
    {
      className: side === "left" ? "drawer-panel drawer-panel--left" : "drawer-panel",
      role: "dialog",
      "aria-modal": "true",
      "aria-labelledby": `${id}-title`,
      tabIndex: -1,
    },
    handle,
    header,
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
        if ((event.target === layer || event.target === backdrop) && isOpen()) {
          close();
        }
      },
    },
    backdrop,
    panel,
  );

  function isOpen() {
    return phase === "opening" || phase === "open";
  }

  function isActive() {
    return phase !== "closed";
  }

  function releaseOpenCount() {
    if (!countedOpen) return;
    countedOpen = false;
    openDrawerCount = Math.max(0, openDrawerCount - 1);
    setAppInert(openDrawerCount > 0);
  }

  function onKeyDown(event) {
    if (!isOpen()) return;
    if (hasOpenModalDialog()) return;

    if (event.key === "Escape") {
      event.preventDefault();
      close();
      return;
    }

    if (event.key === "Tab") {
      const focusables = getFocusableElements(panel);
      if (!focusables.length) {
        event.preventDefault();
        panel.focus({ preventScroll: true });
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement;
      if (event.shiftKey) {
        if (active === panel || active === first || !panel.contains(active)) {
          event.preventDefault();
          last.focus();
        }
      } else if (active === panel) {
        event.preventDefault();
        first.focus();
      } else if (active === last || !panel.contains(active)) {
        event.preventDefault();
        first.focus();
      }
    }
  }

  function preview() {
    if (phase !== "closed") return;
    ++lifecycleGen;
    phase = "preview";
    layer.hidden = false;
    layer.inert = true;
    layer.setAttribute("aria-hidden", "true");
  }

  function cancelPreview() {
    if (phase !== "preview") return;
    ++lifecycleGen;
    phase = "closed";
    layer.hidden = true;
    layer.inert = false;
    layer.removeAttribute("aria-hidden");
    gestures?.reset(false);
    if (typeof onDeactivate === "function") onDeactivate();
  }

  function open({ focusEl = null, immediate = false } = {}) {
    const wasOpen = isOpen();
    const gen = ++lifecycleGen;

    if (!wasOpen) {
      opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (!countedOpen) {
        countedOpen = true;
        openDrawerCount += 1;
        setAppInert(true);
      }
      window.addEventListener("keydown", onKeyDown);
    }

    layer.inert = false;
    layer.removeAttribute("aria-hidden");
    layer.hidden = false;

    const instant = Boolean(immediate || prefersReducedMotion() || typeof panel.animate !== "function" || !gestures);
    if (instant) {
      gestures?.reset(true);
      phase = "open";
    } else if (!wasOpen) {
      phase = "opening";
      gestures.openAnimated({
        instant: false,
        onFinish: () => {
          if (gen === lifecycleGen && phase === "opening") {
            phase = "open";
          }
        },
      });
    }

    const target = focusEl ?? panel;
    queueMicrotask(() => {
      if (gen !== lifecycleGen || !isOpen()) return;
      if (target && target.isConnected && typeof target.focus === "function") {
        target.focus({ preventScroll: true });
      }
    });
  }

  function close({ silent = false, immediate = false, restoreFocus = true } = {}) {
    if (phase === "closed") return;
    if (phase === "preview") {
      cancelPreview();
      return;
    }

    const wasOpen = isOpen();
    const gen = ++lifecycleGen;

    if (wasOpen) {
      window.removeEventListener("keydown", onKeyDown);
      releaseOpenCount();
    }

    layer.inert = true;
    const savedOpener = opener;
    opener = null;

    if (typeof onDeactivate === "function") {
      onDeactivate();
    }
    if (wasOpen && !silent && typeof onClose === "function") {
      onClose();
    }
    if (wasOpen && restoreFocus && savedOpener && savedOpener.isConnected) {
      savedOpener.focus({ preventScroll: true });
    }

    const instant = Boolean(
      immediate ||
      !gestures ||
      prefersReducedMotion() ||
      typeof panel.animate !== "function",
    );

    if (instant) {
      gestures?.reset(false);
      phase = "closed";
      layer.hidden = true;
      layer.inert = false;
      return;
    }

    phase = "closing";
    gestures.closeAnimated({
      instant: false,
      onFinish: () => {
        if (gen !== lifecycleGen || phase !== "closing") return;
        phase = "closed";
        layer.hidden = true;
        layer.inert = false;
      },
    });
  }

  function attachGestures({ router, edge = null } = {}) {
    if (gestures) {
      gestures.destroy();
      gestures = null;
    }
    if (!router) return;
    gestures = attachDrawerGestures({
      router,
      layer,
      panel,
      backdrop,
      handle,
      header,
      body,
      side,
      isSheet: isMobileSheetViewport,
      isOpen,
      requestClose: () => close(),
      edge,
    });
  }

  function destroy() {
    ++lifecycleGen;
    window.removeEventListener("keydown", onKeyDown);
    releaseOpenCount();
    if (typeof onDeactivate === "function") {
      onDeactivate();
    }
    if (gestures) {
      gestures.destroy();
      gestures = null;
    }
    phase = "closed";
    layer.hidden = true;
    layer.inert = false;
    layer.removeAttribute("aria-hidden");
    opener = null;
  }

  return {
    el: layer,
    backdrop,
    panel,
    handle,
    header,
    body,
    footer,
    setTitle(next) {
      titleEl.textContent = next;
      closeBtn.setAttribute("aria-label", `Close ${next || "panel"}`);
    },
    preview,
    cancelPreview,
    open,
    close,
    isOpen,
    isActive,
    attachGestures,
    destroy,
  };
}
