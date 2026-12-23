import { h, icon } from "../lib/dom.js";
import { fmtEffortLabel, normalizeEffortForModel } from "../lib/format.js";
import { createPopover } from "./popover.js";

/**
 * Interactive Thinking / Effort pill + upward popover step selector for the composer toolbar.
 */
export function createEffortControl({ id = "composerEffort", detachedPanel = false, onChange } = {}) {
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

  const popover = createPopover({
    id: `${id}-popover`,
    triggerEl: triggerBtn,
    placement: detachedPanel ? "composer-top" : "top-start",
    detachedPanel,
    ariaLabel: "Thinking effort",
  });

  const groupEl = h("div", {
    className: "effort-steps",
    role: "radiogroup",
    "aria-label": "Thinking effort",
  });
  popover.panel.replaceChildren(
    h("div", { className: "effort-menu" }, h("span", { className: "effort-menu__title" }, "Thinking"), groupEl),
  );

  let lastKey = "";
  let currentOptions = [];
  let currentValue = "";

  function selectValue(val) {
    if (val === currentValue) {
      popover.close({ restoreFocus: true });
      return;
    }
    currentValue = val;
    if (typeof onChange === "function") onChange(val);
    popover.close({ restoreFocus: true });
  }

  function renderSteps(options, activeValue) {
    const buttons = options.map((opt, idx) =>
      h(
        "button",
        {
          type: "button",
          role: "radio",
          className: "effort-step",
          "aria-checked": String(opt === activeValue),
          dataset: { effort: opt },
          onClick: () => selectValue(opt),
          onKeydown: (e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowDown") {
              e.preventDefault();
              const next = buttons[(idx + 1) % buttons.length];
              next?.focus();
            } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
              e.preventDefault();
              const prev = buttons[(idx - 1 + buttons.length) % buttons.length];
              prev?.focus();
            }
          },
        },
        fmtEffortLabel(opt, { compact: true }),
      ),
    );
    groupEl.replaceChildren(...buttons);
  }

  function update({ available = [], value = "", serverDefault = "high", disabled = false } = {}) {
    const opts = Array.isArray(available) && available.length
      ? available
      : ["off", "low", "high", "xhigh"];
    const effective = normalizeEffortForModel(value || serverDefault || opts[0], opts);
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
      popover.close({ silent: true });
    }

    const key = `${opts.join(",")}|${effective}`;
    if (key !== lastKey) {
      lastKey = key;
      renderSteps(opts, effective);
    }
  }

  return {
    el: popover.el,
    panel: popover.panel,
    triggerBtn,
    update,
    close: (opts) => popover.close(opts),
    isOpen: () => popover.isOpen(),
    getOptions: () => currentOptions,
  };
}
