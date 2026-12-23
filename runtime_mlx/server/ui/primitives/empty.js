import { h, icon } from "../lib/dom.js";

export function EmptyState({ iconName = "models", title = "", body = "", action = null } = {}) {
  return h(
    "div",
    { className: "empty-state" },
    iconName ? icon(iconName, "icon--lg") : null,
    title ? h("h3", { className: "empty-state__title" }, title) : null,
    body ? h("p", { className: "empty-state__body" }, body) : null,
    action,
  );
}
