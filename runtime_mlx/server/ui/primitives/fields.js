import { h } from "../lib/dom.js";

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
  const select = h(
    "select",
    {
      id,
      className: "field__control",
      disabled,
      onChange: onChange ? (e) => onChange(e.target.value, e) : null,
    },
    options.map((opt) => {
      const val = typeof opt === "string" ? opt : opt.value;
      const text = typeof opt === "string" ? opt : opt.label;
      return h("option", { value: val, selected: String(val) === String(value) }, text);
    }),
  );
  select.value = String(value);
  return { root: Field({ id, label, hint, control: select }), control: select };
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
  };
}

export function NumberField({
  id,
  label,
  value = "",
  min = null,
  max = null,
  step = "any",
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
    value,
    placeholder,
    disabled,
    "aria-describedby": errorId || null,
    onInput: onInput ? (e) => onInput(e.target.value, e) : null,
    onChange: onChange ? (e) => onChange(e.target.value, e) : null,
  });
  const root = Field({ id, label, hint, errorId, control: input });
  return { root, control: input, errorEl: errorId ? root.querySelector(`#${errorId}`) : root.querySelector(".field__error") };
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
    className: "field__checkbox",
    checked,
    disabled,
    onChange: onChange ? (e) => onChange(Boolean(e.target.checked), e) : null,
  });
  const row = h("label", { className: "field__toggle", for: id }, h("span", { className: "field__label" }, label), box);
  const root = h("div", { className: "field" }, row, hint ? h("p", { className: "field__hint" }, hint) : null);
  return { root, control: box };
}

export function SegmentedTabs({ options = [], active = "", ariaLabel = "Filter", onChange = null } = {}) {
  return h(
    "div",
    { className: "seg-tabs", role: "tablist", "aria-label": ariaLabel },
    options.map((opt) =>
      h(
        "button",
        {
          type: "button",
          role: "tab",
          className: "seg-tab",
          "aria-selected": String(opt.value === active),
          onClick: () => {
            if (onChange) onChange(opt.value);
          },
        },
        opt.label,
      ),
    ),
  );
}
