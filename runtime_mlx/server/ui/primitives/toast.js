import { announce, h } from "../lib/dom.js";

export function createToastHost(rootEl) {
  function show(message, { tone = "neutral", duration = 3600, screenReader = true } = {}) {
    if (!message) return;
    if (screenReader) announce(message);
    if (!rootEl) return;

    const classes = ["toast"];
    if (tone && tone !== "neutral") classes.push(`toast--${tone}`);
    const node = h("div", { className: classes.join(" "), role: "status" }, message);
    rootEl.append(node);

    const dismiss = () => {
      node.remove();
    };
    node.addEventListener("click", dismiss, { once: true });
    setTimeout(dismiss, duration);
  }

  return { show };
}
