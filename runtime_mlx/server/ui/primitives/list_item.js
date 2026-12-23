import { createActivityLight, h, icon } from "../lib/dom.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { Button } from "./button.js";

function renderMetaChildren(metaEl, meta) {
  const cleanMeta = (meta || []).filter(Boolean);
  metaEl.hidden = cleanMeta.length === 0;
  if (!cleanMeta.length) {
    metaEl.replaceChildren();
    return;
  }
  const nodes = [];
  for (let i = 0; i < cleanMeta.length; i++) {
    if (i > 0) nodes.push(h("span", { className: "list-item__sep", "aria-hidden": "true" }, "·"));
    nodes.push(h("span", null, cleanMeta[i]));
  }
  metaEl.replaceChildren(...nodes);
}

/**
 * Reusable selectable list row for navigation drawers (e.g. Chats list),
 * supporting opaque swipe front over trailing actions, active run breathing light,
 * accessible overflow button, desktop inline actions, and inline rename.
 */
export function ListItem({
  id = "",
  title = "",
  meta = [],
  active = false,
  activeRun = false,
  pinned = false,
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
        if (e.isComposing || e.keyCode === 229) return;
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

  const actionsId = id ? `chat-actions-${id}` : null;
  const activityLight = createActivityLight({
    className: "list-item__light",
    period: 1600,
    ariaLabel: "Running",
  });
  activityLight.el.hidden = !activeRun;
  activityLight.setActive(Boolean(activeRun), { reducedMotion: prefersReducedMotion() });

  const pinEl = h(
    "span",
    { className: "list-item__pin", hidden: !pinned, "aria-label": "Pinned", title: "Pinned" },
    icon("pin", "icon--sm"),
  );
  const titleEl = h("span", { className: "list-item__title" }, title || "Untitled");
  const metaEl = h("span", { className: "list-item__meta" });
  renderMetaChildren(metaEl, meta);

  const mainBtn = h(
    "button",
    {
      type: "button",
      className: "list-item__main",
      "aria-current": active ? "true" : null,
      onClick: onSelect,
    },
    h("span", { className: "list-item__title-row" }, activityLight.el, pinEl, titleEl),
    metaEl,
  );

  const actionNodes = actions.filter(Boolean);
  const hasActions = actionNodes.length > 0;
  const moreBtn = hasActions
    ? Button({
      iconName: "more",
      variant: "ghost",
      size: "sm",
      className: "list-item__more",
      ariaLabel: `Actions for ${title || "chat"}`,
      title: "Actions",
    })
    : null;
  if (moreBtn) {
    moreBtn.setAttribute("aria-expanded", "false");
    if (actionsId) moreBtn.setAttribute("aria-controls", actionsId);
  }

  const actionsEl = hasActions
    ? h("div", { id: actionsId, className: "list-item__actions" }, actionNodes)
    : null;
  const frontEl = h("div", { className: "list-item__front" }, mainBtn, moreBtn);
  const rowEl = h("div", { className: classes.join(" ") }, actionsEl, frontEl);

  rowEl._listRefs = {
    front: frontEl,
    actions: actionsEl,
    toggle: moreBtn,
    main: mainBtn,
    pinEl,
    titleEl,
    metaEl,
    activityLight,
  };

  return rowEl;
}

/**
 * In-place metadata update for a keyed ListItem row (preserves DOM identity & active swipe tray).
 */
export function updateListItem(rowEl, { title = "", meta = [], active = false, activeRun = false, pinned = false } = {}) {
  const refs = rowEl?._listRefs;
  if (!refs) return;

  rowEl.classList.toggle("list-item--active", Boolean(active));
  if (active) refs.main.setAttribute("aria-current", "true");
  else refs.main.removeAttribute("aria-current");

  const nextTitle = title || "Untitled";
  if (refs.titleEl.textContent !== nextTitle) {
    refs.titleEl.textContent = nextTitle;
  }
  if (refs.pinEl) {
    refs.pinEl.hidden = !pinned;
  }
  if (refs.toggle) {
    refs.toggle.setAttribute("aria-label", `Actions for ${nextTitle}`);
  }

  refs.activityLight.el.hidden = !activeRun;
  refs.activityLight.setActive(Boolean(activeRun), { reducedMotion: prefersReducedMotion() });
  renderMetaChildren(refs.metaEl, meta);
}

export function destroyListItem(rowEl) {
  rowEl?._listRefs?.activityLight?.destroy();
}
