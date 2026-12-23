import { h } from "../lib/dom.js";
import { prefersReducedMotion } from "../lib/viewport.js";

const SEG_THUMB_EASING = "cubic-bezier(0.20, 0.88, 0.22, 1.08)";
const SEG_THUMB_DURATION_MS = 200;

export function Field({ id, label, meta = "", hint = "", error = "", errorId = null, control, className = "" } = {}) {
  const head = label || meta
    ? h(
      "div",
      { className: "field__row" },
      label ? h("label", { className: "field__label", for: id }, label) : null,
      meta ? h("span", { className: "field__meta" }, meta) : null,
    )
    : null;
  const errNode = h(
    "p",
    { id: errorId, className: "field__error", hidden: !error },
    error || "",
  );
  const hintNode = hint ? h("p", { className: "field__hint" }, hint) : null;
  return h("div", { className: className ? `field ${className}` : "field" }, head, control, errNode, hintNode);
}

export function SelectField({
  id,
  label,
  value = "",
  options = [],
  hint = "",
  disabled = false,
  onChange = null,
} = {}) {
  let optionsKey = "";
  const select = h("select", {
    id,
    className: "field__control",
    disabled,
    onChange: onChange ? (e) => onChange(e.target.value, e) : null,
  });

  function setOptions(nextOptions, nextValue) {
    const key = (nextOptions || [])
      .map((o) => (typeof o === "string" ? o : `${o.value}\u001f${o.label}`))
      .join("\u001e");
    if (key !== optionsKey) {
      optionsKey = key;
      select.replaceChildren(
        ...(nextOptions || []).map((opt) => {
          const val = typeof opt === "string" ? opt : opt.value;
          const text = typeof opt === "string" ? opt : opt.label;
          return h("option", { value: val, selected: String(val) === String(nextValue) }, text);
        }),
      );
    }
    if (nextValue !== undefined) {
      select.value = String(nextValue);
    }
  }

  setOptions(options, value);

  return {
    root: Field({ id, label, hint, control: select }),
    control: select,
    setOptions,
    setValue(nextValue) {
      select.value = String(nextValue);
    },
    setDisabled(nextDisabled) {
      select.disabled = Boolean(nextDisabled);
    },
  };
}

export function SliderField({
  id,
  label,
  value = 100,
  min = 0,
  max = 100,
  step = 1,
  formatValue = (v) => String(v),
  hint = "",
  disabled = false,
  onInput = null,
  onCommit = null,
} = {}) {
  const metaEl = h("span", { className: "field__meta" }, formatValue(value));
  const input = h("input", {
    id,
    type: "range",
    className: "field__range",
    min,
    max,
    step,
    value,
    disabled,
    onInput: (e) => {
      const next = Number(e.target.value);
      metaEl.textContent = formatValue(next);
      if (onInput) onInput(next, e);
    },
    onChange: (e) => {
      const next = Number(e.target.value);
      metaEl.textContent = formatValue(next);
      if (onCommit) onCommit(next, e);
    },
  });
  const head = h("div", { className: "field__row" }, h("label", { className: "field__label", for: id }, label), metaEl);
  const root = h("div", { className: "field" }, head, input, hint ? h("p", { className: "field__hint" }, hint) : null);
  return {
    root,
    control: input,
    setValue(v) {
      input.value = String(v);
      metaEl.textContent = formatValue(v);
    },
    setDisabled(nextDisabled) {
      input.disabled = Boolean(nextDisabled);
    },
  };
}

export function NumberField({
  id,
  label,
  value = "",
  min = null,
  max = null,
  step = "any",
  inputMode = null,
  placeholder = "",
  hint = "",
  errorId = null,
  disabled = false,
  onInput = null,
  onChange = null,
} = {}) {
  const input = h("input", {
    id,
    type: "number",
    className: "field__control tabular",
    min,
    max,
    step,
    inputmode: inputMode || null,
    value,
    placeholder,
    disabled,
    "aria-describedby": errorId || null,
    onInput: onInput ? (e) => onInput(e.target.value, e) : null,
    onChange: onChange ? (e) => onChange(e.target.value, e) : null,
  });
  const root = Field({ id, label, hint, errorId, control: input });
  return {
    root,
    control: input,
    errorEl: errorId ? root.querySelector(`#${errorId}`) : root.querySelector(".field__error"),
    setValue(val) {
      input.value = val === null || val === undefined ? "" : String(val);
    },
    setPlaceholder(val) {
      input.setAttribute("placeholder", String(val ?? ""));
    },
    setDisabled(nextDisabled) {
      input.disabled = Boolean(nextDisabled);
    },
  };
}

export function TextAreaField({
  id,
  label,
  value = "",
  placeholder = "",
  hint = "",
  rows = 3,
  disabled = false,
  onInput = null,
  onChange = null,
} = {}) {
  const area = h("textarea", {
    id,
    rows,
    className: "field__control field__control--textarea",
    placeholder,
    disabled,
    onInput: onInput ? (e) => onInput(e.target.value, e) : null,
    onChange: onChange ? (e) => onChange(e.target.value, e) : null,
  });
  area.value = value;
  return { root: Field({ id, label, hint, control: area }), control: area };
}

export function ToggleField({
  id,
  label,
  checked = false,
  hint = "",
  disabled = false,
  onChange = null,
} = {}) {
  const box = h("input", {
    id,
    type: "checkbox",
    role: "switch",
    className: "field__checkbox sr-only",
    checked,
    disabled,
    onChange: onChange ? (e) => onChange(Boolean(e.target.checked), e) : null,
  });
  const switchVisual = h("span", { className: "field__switch", "aria-hidden": "true" });
  const row = h(
    "label",
    { className: "field__toggle", for: id },
    h("span", { className: "field__label" }, label),
    box,
    switchVisual,
  );
  const root = h("div", { className: "field" }, row, hint ? h("p", { className: "field__hint" }, hint) : null);
  return {
    root,
    control: box,
    setChecked(nextChecked) {
      box.checked = Boolean(nextChecked);
    },
    setDisabled(nextDisabled) {
      box.disabled = Boolean(nextDisabled);
    },
  };
}

function animateSegThumb(state, nextBtn, animate) {
  const { thumb } = state;
  if (!thumb || !nextBtn) return;
  const canMeasure = typeof thumb.getBoundingClientRect === "function" &&
    typeof nextBtn.getBoundingClientRect === "function";
  const hadParent = Boolean(thumb.parentNode);
  const first = animate && canMeasure && hadParent ? thumb.getBoundingClientRect() : null;

  if (state.anim) {
    try {
      state.anim.cancel();
    } catch {
      // Ignore.
    }
    state.anim = null;
  }

  if (thumb.parentNode !== nextBtn) {
    nextBtn.append(thumb);
  }

  if (!animate || !first || !first.width || typeof thumb.animate !== "function" || prefersReducedMotion()) {
    return;
  }

  const last = thumb.getBoundingClientRect();
  if (!last.width) return;

  const dx = first.left - last.left;
  const dy = first.top - last.top;
  const scaleX = first.width / last.width;
  if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5 && Math.abs(scaleX - 1) < 0.005) {
    return;
  }

  try {
    const anim = thumb.animate(
      [
        { transform: `translate3d(${dx}px, ${dy}px, 0) scaleX(${scaleX})` },
        { transform: "translate3d(0, 0, 0) scaleX(1)" },
      ],
      {
        duration: SEG_THUMB_DURATION_MS,
        easing: SEG_THUMB_EASING,
        fill: "both",
      },
    );
    state.anim = anim;
    anim.onfinish = () => {
      if (state.anim !== anim) return;
      state.anim = null;
      try {
        anim.cancel();
      } catch {
        // Ignore.
      }
    };
  } catch {
    state.anim = null;
  }
}

function renderSegButtons(root, state, options, active, animate) {
  const valuesKey = options.map((o) => o.value).join("\u001f");
  if (valuesKey !== state.valuesKey) {
    state.valuesKey = valuesKey;
    state.buttons = options.map((opt, idx) => {
      const labelSpan = h("span", { className: "seg-tab__label" }, opt.label);
      const btn = h(
        "button",
        {
          type: "button",
          role: "tab",
          className: "seg-tab",
          "aria-selected": String(opt.value === active),
          "aria-controls": state.controlsId || null,
          tabIndex: opt.value === active ? 0 : -1,
          dataset: { value: opt.value },
          onClick: () => {
            if (state.onChange) state.onChange(opt.value);
          },
          onKeydown: (e) => {
            const btns = state.buttons;
            if (e.key === "ArrowRight") {
              e.preventDefault();
              const next = btns[(idx + 1) % btns.length];
              next?.focus();
              if (state.onChange && next?.dataset?.value) state.onChange(next.dataset.value);
            } else if (e.key === "ArrowLeft") {
              e.preventDefault();
              const prev = btns[(idx - 1 + btns.length) % btns.length];
              prev?.focus();
              if (state.onChange && prev?.dataset?.value) state.onChange(prev.dataset.value);
            } else if (e.key === "Home") {
              e.preventDefault();
              btns[0]?.focus();
              if (state.onChange && btns[0]?.dataset?.value) state.onChange(btns[0].dataset.value);
            } else if (e.key === "End") {
              e.preventDefault();
              const last = btns[btns.length - 1];
              last?.focus();
              if (state.onChange && last?.dataset?.value) state.onChange(last.dataset.value);
            }
          },
        },
        labelSpan,
      );
      btn._labelSpan = labelSpan;
      return btn;
    });
    root.replaceChildren(...state.buttons);
    animate = false;
  } else {
    for (let i = 0; i < options.length; i++) {
      const btn = state.buttons[i];
      if (btn?._labelSpan && btn._labelSpan.textContent !== options[i].label) {
        btn._labelSpan.textContent = options[i].label;
      }
    }
  }

  let activeBtn = null;
  for (let i = 0; i < state.buttons.length; i++) {
    const btn = state.buttons[i];
    const isSel = options[i]?.value === active;
    btn.setAttribute("aria-selected", String(isSel));
    btn.tabIndex = isSel ? 0 : -1;
    if (isSel) activeBtn = btn;
  }

  const changed = state.active !== active;
  state.active = active;
  if (activeBtn && (changed || state.thumb.parentNode !== activeBtn)) {
    animateSegThumb(state, activeBtn, Boolean(animate && changed));
  }
}

export function SegmentedTabs({
  options = [],
  active = "",
  ariaLabel = "Filter",
  controlsId = null,
  onChange = null,
} = {}) {
  const thumb = h("span", { className: "seg-thumb", "aria-hidden": "true" });
  const root = h("div", { className: "seg-tabs", role: "tablist", "aria-label": ariaLabel });
  const state = {
    thumb,
    anim: null,
    valuesKey: "",
    active: "",
    buttons: [],
    controlsId,
    onChange,
  };
  root._segState = state;
  renderSegButtons(root, state, options, active, false);
  return root;
}

export function updateSegmentedTabs(element, { options = [], active = "", animate = true } = {}) {
  const state = element?._segState;
  if (!state) return;
  renderSegButtons(element, state, options, active, animate);
}
