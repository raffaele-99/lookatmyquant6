import { h } from "../lib/dom.js";

/**
 * Reusable selectable list row for navigation drawers (e.g. Chats list),
 * supporting active highlight, meta tags, trailing icon actions, and inline rename.
 */
export function ListItem({
  title = "",
  meta = [],
  active = false,
  editing = false,
  onSelect = null,
  onCommitEdit = null,
  onCancelEdit = null,
  actions = [],
} = {}) {
  const classes = ["list-item"];
  if (active) classes.push("list-item--active");
  if (editing) classes.push("list-item--editing");

  if (editing) {
    let settled = false;
    const input = h("input", {
      type: "text",
      className: "field__control list-item__input",
      value: title,
      maxLength: 200,
      "aria-label": "Rename chat",
      onKeydown: (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          if (settled) return;
          settled = true;
          const next = input.value.trim();
          if (next && next !== title && typeof onCommitEdit === "function") onCommitEdit(next);
          else if (typeof onCancelEdit === "function") onCancelEdit();
        } else if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          if (settled) return;
          settled = true;
          if (typeof onCancelEdit === "function") onCancelEdit();
        }
      },
      onBlur: () => {
        if (settled) return;
        settled = true;
        const next = input.value.trim();
        if (next && next !== title && typeof onCommitEdit === "function") onCommitEdit(next);
        else if (typeof onCancelEdit === "function") onCancelEdit();
      },
    });
    queueMicrotask(() => {
      if (input.isConnected) {
        input.focus({ preventScroll: true });
        if (typeof input.select === "function") input.select();
      }
    });
    return h("div", { className: classes.join(" ") }, input);
  }

  const cleanMeta = meta.filter(Boolean);
  const mainBtn = h(
    "button",
    {
      type: "button",
      className: "list-item__main",
      "aria-current": active ? "true" : null,
      onClick: onSelect,
    },
    h("span", { className: "list-item__title" }, title || "Untitled"),
    cleanMeta.length
      ? h(
        "span",
        { className: "list-item__meta" },
        cleanMeta.map((part, i) => [
          i > 0 ? h("span", { className: "list-item__sep", "aria-hidden": "true" }, "·") : null,
          h("span", null, part),
        ]),
      )
      : null,
  );

  const actionNodes = actions.filter(Boolean);
  return h(
    "div",
    { className: classes.join(" ") },
    mainBtn,
    actionNodes.length ? h("div", { className: "list-item__actions" }, actionNodes) : null,
  );
}
