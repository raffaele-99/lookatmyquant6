import { h } from "../lib/dom.js";

export function Section({ title = "", action = null, children = [], className = "" } = {}) {
  const head = title || action
    ? h("div", { className: "ui-section__head" }, title ? h("h3", { className: "ui-section__title" }, title) : null, action)
    : null;
  return h(
    "section",
    { className: className ? `ui-section ${className}` : "ui-section" },
    head,
    h("div", { className: "ui-section__body" }, children),
  );
}

export function Card({
  title = "",
  subtitle = "",
  action = null,
  active = false,
  tone = null,
  children = [],
  className = "",
} = {}) {
  const classes = ["ui-card"];
  if (active) classes.push("ui-card--active");
  if (tone === "warn") classes.push("ui-card--warn");
  if (tone === "danger") classes.push("ui-card--danger");
  if (className) classes.push(className);

  const hasHead = Boolean(title || subtitle || action);
  const head = hasHead
    ? h(
      "div",
      { className: "ui-card__head" },
      h(
        "div",
        { className: "ui-card__titles" },
        title ? h("h4", { className: "ui-card__title" }, title) : null,
        subtitle ? h("p", { className: "ui-card__subtitle" }, subtitle) : null,
      ),
      action,
    )
    : null;

  const list = Array.isArray(children) ? children : [children];
  const body = list.filter(Boolean).length ? h("div", { className: "ui-card__body" }, list) : null;
  return h("article", { className: classes.join(" ") }, head, body);
}

export function KeyValueGrid(items = []) {
  return h(
    "div",
    { className: "kv-grid" },
    items.map(({ label, value, mono = false }) =>
      h(
        "div",
        { className: "kv-item" },
        h("span", { className: "kv-item__label" }, label),
        h("span", { className: mono ? "kv-item__value mono" : "kv-item__value" }, value),
      ),
    ),
  );
}
