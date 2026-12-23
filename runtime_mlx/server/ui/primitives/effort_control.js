import { h, icon } from "../lib/dom.js";
import { fmtEffortLabel, normalizeEffortForModel } from "../lib/format.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { createPopover } from "./popover.js";

const THUMB_EASING = "cubic-bezier(0.20, 0.88, 0.22, 1.08)";
const THUMB_DURATION_MS = 200;

/**
 * Interactive Thinking / Effort pill + upward popover with persistent FLIP sliding thumb.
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
      onClick: () => popover.toggle(),
    },
    icon("spark", "icon--sm"),
    labelEl,
  );

  let closeTimer = null;
  let thumbAnim = null;
  let lastOptionsKey = "";
  let currentOptions = [];
  let currentValue = "";
  let stepButtons = [];

  function clearCloseTimer() {
    if (closeTimer !== null) {
      clearTimeout(closeTimer);
      closeTimer = null;
    }
  }

  function cancelThumbAnim() {
    if (thumbAnim) {
      try {
        thumbAnim.cancel();
      } catch {
        // Ignore already cancelled animation.
      }
      thumbAnim = null;
    }
  }

  const popover = createPopover({
    id: `${id}-popover`,
    triggerEl: triggerBtn,
    placement: detachedPanel ? "composer-top" : "top-start",
    detachedPanel,
    ariaLabel: "Thinking effort",
    onOpen: () => {
      clearCloseTimer();
      if (typeof onOpenChange === "function") onOpenChange(true);
    },
    onClose: () => {
      clearCloseTimer();
      cancelThumbAnim();
      if (typeof onOpenChange === "function") onOpenChange(false);
    },
  });

  const thumbEl = h("span", { className: "effort-thumb", "aria-hidden": "true" });
  const groupEl = h("div", {
    className: "effort-steps",
    role: "radiogroup",
    "aria-label": "Thinking effort",
  });
  popover.panel.replaceChildren(h("div", { className: "effort-menu" }, groupEl));

  function moveThumb(nextBtn, animate) {
    if (!nextBtn) return;
    const canMeasure = typeof thumbEl.getBoundingClientRect === "function" &&
      typeof nextBtn.getBoundingClientRect === "function";
    const hadParent = Boolean(thumbEl.parentNode);
    const first = animate && canMeasure && hadParent ? thumbEl.getBoundingClientRect() : null;

    cancelThumbAnim();
    if (thumbEl.parentNode !== nextBtn) {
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
      return;
    }

    const last = thumbEl.getBoundingClientRect();
    if (!last.width) return;

    const dx = first.left - last.left;
    const dy = first.top - last.top;
    const scaleX = first.width / last.width;
    if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(scaleX - 1) < 0.005) {
      return;
    }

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
        if (thumbAnim !== anim) return;
        thumbAnim = null;
        try {
          anim.cancel();
        } catch {
          // Ignore.
        }
      };
    } catch {
      thumbAnim = null;
    }
  }

  function syncSelection(activeValue, { animate = false } = {}) {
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
      moveThumb(activeBtn, animate);
    }
  }

  function selectValue(val) {
    clearCloseTimer();
    const changed = val !== currentValue;
    currentValue = val;
    if (!changed) {
      popover.close({ restoreFocus: true });
      return;
    }

    syncSelection(val, { animate: true });
    if (typeof onChange === "function") onChange(val);

    const shouldWait = !prefersReducedMotion() && typeof thumbEl.animate === "function";
    if (!shouldWait) {
      popover.close({ restoreFocus: true });
      return;
    }
    closeTimer = setTimeout(() => {
      closeTimer = null;
      popover.close({ restoreFocus: true });
    }, THUMB_DURATION_MS);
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
          onClick: () => selectValue(opt),
          onKeydown: (e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowDown") {
              e.preventDefault();
              const next = stepButtons[(idx + 1) % stepButtons.length];
              next?.focus();
            } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
              e.preventDefault();
              const prev = stepButtons[(idx - 1 + stepButtons.length) % stepButtons.length];
              prev?.focus();
            } else if (e.key === "Home") {
              e.preventDefault();
              stepButtons[0]?.focus();
            } else if (e.key === "End") {
              e.preventDefault();
              stepButtons[stepButtons.length - 1]?.focus();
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
    clearCloseTimer();
    cancelThumbAnim();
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
