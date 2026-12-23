import { h, icon } from "../lib/dom.js";
import { fmtEffortLabel, normalizeEffortForModel } from "../lib/format.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { createPopover } from "./popover.js";

const THUMB_EASING = "cubic-bezier(0.20, 0.88, 0.22, 1.08)";
const THUMB_DURATION_MS = 200;
const POPOVER_DESKTOP_WIDTH = 260;

/**
 * Interactive Thinking / Effort pill + single-surface glass popover with FLIP sliding thumb
 * and desktop anchor alignment (CSS Anchor Positioning + CSP-safe adoptedStyleSheets fallback).
 */
export function createEffortControl({
  id = "composerEffort",
  detachedPanel = false,
  onChange = null,
  onOpenChange = null,
} = {}) {
  const labelEl = h("span", { className: "composer-pill__text" }, "High");
  const triggerBtn = h(
    "button",
    {
      id,
      type: "button",
      className: "composer-pill composer-pill--effort",
      "aria-label": "Thinking effort",
      title: "Thinking effort",
      onClick: (event) => popover.toggle({ fromKeyboard: event?.detail === 0 }),
    },
    icon("spark", "icon--sm"),
    labelEl,
  );

  let thumbAnim = null;
  let thumbGen = 0;
  let lastOptionsKey = "";
  let currentOptions = [];
  let currentValue = "";
  let stepButtons = [];
  let anchorSheet = null;

  function supportsCssAnchor() {
    try {
      return typeof CSS !== "undefined" &&
        typeof CSS.supports === "function" &&
        CSS.supports("left", "anchor(--effort center)");
    } catch {
      return false;
    }
  }

  function removeAnchorSheet() {
    if (!anchorSheet || typeof document === "undefined") return;
    try {
      if (Array.isArray(document.adoptedStyleSheets)) {
        document.adoptedStyleSheets = document.adoptedStyleSheets.filter((s) => s !== anchorSheet);
      }
    } catch {
      // Ignore in stubbed environments.
    }
    anchorSheet = null;
  }

  function updateDesktopAnchorPosition() {
    if (!detachedPanel || supportsCssAnchor()) return;
    if (typeof CSSStyleSheet !== "function" || typeof document === "undefined") return;
    if (typeof triggerBtn.getBoundingClientRect !== "function") return;
    const formEl = popover.panel.parentElement;
    if (!formEl || typeof formEl.getBoundingClientRect !== "function") return;

    const formRect = formEl.getBoundingClientRect();
    const trigRect = triggerBtn.getBoundingClientRect();
    if (!formRect.width || !trigRect.width) return;

    const center = (trigRect.left - formRect.left) + trigRect.width / 2;
    const maxLeft = Math.max(0, formRect.width - POPOVER_DESKTOP_WIDTH);
    const leftPx = Math.round(Math.max(0, Math.min(maxLeft, center - POPOVER_DESKTOP_WIDTH / 2)));

    try {
      if (!anchorSheet) {
        anchorSheet = new CSSStyleSheet();
        if (Array.isArray(document.adoptedStyleSheets)) {
          document.adoptedStyleSheets = [...document.adoptedStyleSheets, anchorSheet];
        }
      }
      anchorSheet.replaceSync(`:root { --effort-pop-left: ${leftPx}px; }`);
    } catch {
      // Ignore if adoptedStyleSheets unsupported.
    }
  }

  function cancelThumbAnim() {
    ++thumbGen;
    if (thumbAnim) {
      const anim = thumbAnim;
      thumbAnim = null;
      anim.onfinish = null;
      try {
        anim.cancel();
      } catch {
        // Ignore already cancelled animation.
      }
    }
  }

  const popover = createPopover({
    id: `${id}-popover`,
    triggerEl: triggerBtn,
    placement: detachedPanel ? "composer-top" : "top-start",
    detachedPanel,
    ariaLabel: "Thinking effort",
    onOpen: ({ fromKeyboard = false } = {}) => {
      updateDesktopAnchorPosition();
      if (fromKeyboard) {
        const checkedBtn = stepButtons.find((b) => b.getAttribute("aria-checked") === "true") || stepButtons[0];
        queueMicrotask(() => {
          if (popover.isOpen() && checkedBtn?.isConnected) {
            checkedBtn.focus({ preventScroll: true });
          }
        });
      }
    },
    onStateChange: (isOpen) => {
      if (!isOpen) cancelThumbAnim();
      if (typeof onOpenChange === "function") onOpenChange(isOpen);
    },
  });

  const thumbEl = h("span", { className: "effort-thumb", "aria-hidden": "true" });
  const groupEl = h("div", {
    className: "effort-steps",
    role: "radiogroup",
    "aria-label": "Thinking effort",
  });
  popover.panel.replaceChildren(h("div", { className: "effort-menu" }, groupEl));

  function moveThumb(nextBtn, animate, onLanded = null) {
    if (!nextBtn) {
      if (typeof onLanded === "function") onLanded();
      return;
    }
    const alreadyInPlace = thumbEl.parentNode === nextBtn;
    if (alreadyInPlace && !animate) {
      if (typeof onLanded === "function") onLanded();
      return;
    }

    const canMeasure = typeof thumbEl.getBoundingClientRect === "function" &&
      typeof nextBtn.getBoundingClientRect === "function";
    const hadParent = Boolean(thumbEl.parentNode);
    const first = animate && canMeasure && hadParent ? thumbEl.getBoundingClientRect() : null;

    cancelThumbAnim();
    if (!alreadyInPlace) {
      nextBtn.append(thumbEl);
    }

    if (
      !animate ||
      !first ||
      !first.width ||
      typeof thumbEl.animate !== "function" ||
      prefersReducedMotion() ||
      popover.panel.hidden
    ) {
      if (typeof onLanded === "function") onLanded();
      return;
    }

    const last = thumbEl.getBoundingClientRect();
    if (!last.width) {
      if (typeof onLanded === "function") onLanded();
      return;
    }

    const dx = first.left - last.left;
    const dy = first.top - last.top;
    const scaleX = first.width / last.width;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(scaleX - 1) < 0.005) {
      if (typeof onLanded === "function") onLanded();
      return;
    }

    const gen = ++thumbGen;
    try {
      const anim = thumbEl.animate(
        [
          { transform: `translate3d(${dx}px, ${dy}px, 0) scaleX(${scaleX})` },
          { transform: "translate3d(0, 0, 0) scaleX(1)" },
        ],
        {
          duration: THUMB_DURATION_MS,
          easing: THUMB_EASING,
          fill: "both",
        },
      );
      thumbAnim = anim;
      anim.onfinish = () => {
        if (gen !== thumbGen || thumbAnim !== anim) return;
        thumbAnim = null;
        try {
          anim.cancel();
        } catch {
          // Ignore.
        }
        if (typeof onLanded === "function") onLanded();
      };
    } catch {
      thumbAnim = null;
      if (typeof onLanded === "function") onLanded();
    }
  }

  function syncSelection(activeValue, { animate = false, onLanded = null } = {}) {
    let activeBtn = null;
    for (let i = 0; i < stepButtons.length; i++) {
      const btn = stepButtons[i];
      const opt = currentOptions[i];
      const checked = opt === activeValue;
      btn.setAttribute("aria-checked", String(checked));
      btn.tabIndex = checked ? 0 : -1;
      if (checked) activeBtn = btn;
    }
    if (activeBtn) {
      moveThumb(activeBtn, animate, onLanded);
    } else if (typeof onLanded === "function") {
      onLanded();
    }
  }

  function selectValue(val, { closeAfter = true } = {}) {
    const changed = val !== currentValue;
    currentValue = val;
    if (!changed) {
      if (closeAfter) popover.close({ restoreFocus: true });
      return;
    }

    const onLanded = closeAfter
      ? () => {
        if (popover.isOpen()) popover.close({ restoreFocus: true });
      }
      : null;

    syncSelection(val, { animate: true, onLanded });
    if (typeof onChange === "function") onChange(val);
  }

  function stepKeyboardTo(nextIdx) {
    const targetBtn = stepButtons[nextIdx];
    const targetOpt = currentOptions[nextIdx];
    if (!targetBtn || targetOpt === undefined) return;
    targetBtn.focus({ preventScroll: true });
    selectValue(targetOpt, { closeAfter: false });
  }

  function rebuildSteps(options, activeValue) {
    cancelThumbAnim();
    stepButtons = options.map((opt, idx) =>
      h(
        "button",
        {
          type: "button",
          role: "radio",
          className: "effort-step",
          "aria-checked": String(opt === activeValue),
          tabIndex: opt === activeValue ? 0 : -1,
          dataset: { effort: opt },
          onClick: () => selectValue(opt, { closeAfter: true }),
          onKeydown: (e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowDown") {
              e.preventDefault();
              stepKeyboardTo((idx + 1) % stepButtons.length);
            } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
              e.preventDefault();
              stepKeyboardTo((idx - 1 + stepButtons.length) % stepButtons.length);
            } else if (e.key === "Home") {
              e.preventDefault();
              stepKeyboardTo(0);
            } else if (e.key === "End") {
              e.preventDefault();
              stepKeyboardTo(stepButtons.length - 1);
            }
          },
        },
        h("span", { className: "effort-label" }, fmtEffortLabel(opt, { compact: true })),
      ),
    );
    groupEl.replaceChildren(...stepButtons);
    syncSelection(activeValue, { animate: false });
  }

  function update({ available = [], value = "", serverDefault = "high", disabled = false } = {}) {
    const opts = Array.isArray(available) && available.length
      ? available
      : ["off", "low", "high", "xhigh"];
    const effective = normalizeEffortForModel(value || serverDefault || opts[0], opts);
    const prevValue = currentValue;
    currentOptions = opts;
    currentValue = effective;

    const compactLabel = fmtEffortLabel(effective, { compact: true });
    labelEl.textContent = compactLabel;
    const isThinkingActive = effective !== "off" && effective !== "none";
    triggerBtn.className = `composer-pill composer-pill--effort${isThinkingActive ? " composer-pill--active" : ""}`;
    triggerBtn.disabled = Boolean(disabled);
    triggerBtn.setAttribute("aria-label", `Thinking effort: ${fmtEffortLabel(effective)}`);
    triggerBtn.title = `Thinking: ${fmtEffortLabel(effective)}`;

    if (disabled && popover.isOpen()) {
      popover.close({ silent: true, immediate: true });
    }

    const optionsKey = opts.join("\u001f");
    if (optionsKey !== lastOptionsKey) {
      lastOptionsKey = optionsKey;
      rebuildSteps(opts, effective);
    } else if (effective !== prevValue) {
      syncSelection(effective, { animate: popover.isOpen() });
    }
  }

  function destroy() {
    cancelThumbAnim();
    removeAnchorSheet();
    popover.destroy();
  }

  return {
    el: popover.el,
    panel: popover.panel,
    triggerBtn,
    update,
    close: (opts) => popover.close(opts),
    destroy,
    isOpen: () => popover.isOpen(),
    getOptions: () => currentOptions,
  };
}
