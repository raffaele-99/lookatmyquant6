import { announce, h } from "../lib/dom.js";

const MAX_VISIBLE_TOASTS = 2;

export function createToastHost(rootEl) {
  const active = [];

  function removeEntry(entry) {
    const idx = active.indexOf(entry);
    if (idx !== -1) active.splice(idx, 1);
    clearTimeout(entry.timer);
    entry.node.remove();
  }

  function show(message, { tone = "neutral", duration = 3600, screenReader = true } = {}) {
    if (!message) return;
    if (screenReader) announce(message);
    if (!rootEl) return;

    // Deduplicate/replace any currently visible toast with the same message.
    const existing = active.find((item) => item.message === message);
    if (existing) removeEntry(existing);

    // Cap visible toasts so rapid actions never obscure mobile controls.
    while (active.length >= MAX_VISIBLE_TOASTS) {
      removeEntry(active[0]);
    }

    const classes = ["toast"];
    if (tone && tone !== "neutral") classes.push(`toast--${tone}`);
    const node = h("div", { className: classes.join(" "), role: "status" }, message);
    const entry = { message, node, timer: null };
    entry.timer = setTimeout(() => removeEntry(entry), duration);
    node.addEventListener("click", () => removeEntry(entry), { once: true });

    active.push(entry);
    rootEl.append(node);
  }

  return { show };
}
