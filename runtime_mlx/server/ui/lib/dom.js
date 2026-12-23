const SVG_NS = "http://www.w3.org/2000/svg";

const ICONS = {
  send: [{ tag: "path", d: "M10 15V5m-4 4 4-4 4 4" }],
  stop: [{ tag: "rect", x: "5.5", y: "5.5", width: "9", height: "9", rx: "1.6", fill: "currentColor", stroke: "none" }],
  compose: [{ tag: "path", d: "M7 2.75H4a1.25 1.25 0 0 0-1.25 1.25v8A1.25 1.25 0 0 0 4 13.25h8A1.25 1.25 0 0 0 13.25 12V9m-1.2-6.7 1.65 1.65-5.25 5.25-2.1.45.45-2.1z" }],
  chats: [
    { tag: "rect", x: "2.25", y: "3", width: "11.5", height: "10", rx: "1.8" },
    { tag: "path", d: "M6 3v10" },
  ],
  models: [
    { tag: "path", d: "M8 2.2 13.5 5.3v5.4L8 13.8 2.5 10.7V5.3L8 2.2Z" },
    { tag: "path", d: "M8 8v5.8M8 8l5.5-2.7M8 8 2.5 5.3" },
  ],
  settings: [
    { tag: "path", d: "M2.5 4.5h11M2.5 8h11M2.5 11.5h11" },
    { tag: "circle", cx: "5.5", cy: "4.5", r: "1.4", fill: "var(--surface)" },
    { tag: "circle", cx: "10.5", cy: "8", r: "1.4", fill: "var(--surface)" },
    { tag: "circle", cx: "6.5", cy: "11.5", r: "1.4", fill: "var(--surface)" },
  ],
  memory: [
    { tag: "rect", x: "3", y: "4", width: "10", height: "8", rx: "1.5" },
    { tag: "path", d: "M5.5 2v2M8 2v2M10.5 2v2M5.5 12v2M8 12v2M10.5 12v2" },
  ],
  globe: [
    { tag: "circle", cx: "8", cy: "8", r: "5.5" },
    { tag: "path", d: "M2.6 8h10.8M8 2.5a8 8 0 0 1 0 11M8 2.5a8 8 0 0 0 0 11" },
  ],
  search: [
    { tag: "circle", cx: "7.2", cy: "7.2", r: "4.2" },
    { tag: "path", d: "M10.4 10.4 13.5 13.5" },
  ],
  spark: [
    { tag: "path", d: "M8 2.2 9.4 6.2 13.4 7.6 9.4 9 8 13 6.6 9 2.6 7.6 6.6 6.2Z" },
  ],
  edit: [
    { tag: "path", d: "M10.8 2.8 13.2 5.2 6.2 12.2 3.5 12.8 4.1 10.1Z" },
  ],
  link: [
    { tag: "path", d: "M6.5 9.5 9.5 6.5M5.3 6.8 4 8.1a2.5 2.5 0 0 0 3.5 3.5l1.3-1.3M10.7 9.2 12 7.9a2.5 2.5 0 0 0-3.5-3.5L7.2 5.7" },
  ],
  arrowDown: [
    { tag: "path", d: "M8 3.2v9.6m0 0-3.4-3.4M8 12.8l3.4-3.4" },
  ],
  more: [
    { tag: "circle", cx: "4", cy: "8", r: "1.1", fill: "currentColor", stroke: "none" },
    { tag: "circle", cx: "8", cy: "8", r: "1.1", fill: "currentColor", stroke: "none" },
    { tag: "circle", cx: "12", cy: "8", r: "1.1", fill: "currentColor", stroke: "none" },
  ],
  close: [{ tag: "path", d: "M4.5 4.5l7 7M11.5 4.5l-7 7" }],
  refresh: [{ tag: "path", d: "M13 8a5 5 0 1 1-1.4-3.5M13 2.8v2.7h-2.7" }],
  undo: [{ tag: "path", d: "M4.5 6.5H10a3.25 3.25 0 1 1 0 6.5H7.5M4.5 6.5 7 4M4.5 6.5 7 9" }],
  trash: [{ tag: "path", d: "M3 4.5h10M6 4.5V3.2h4v1.3M4.5 4.5l.6 8.3h5.8l.6-8.3" }],
  download: [{ tag: "path", d: "M8 2.8v7.4m0 0-2.8-2.8M8 10.2l2.8-2.8M3 12.8h10" }],
  eject: [{ tag: "path", d: "M8 3.5 12.5 9h-9L8 3.5ZM3.5 12h9" }],
  alert: [
    { tag: "path", d: "M8 2.5 14 13H2L8 2.5Z" },
    { tag: "path", d: "M8 6.4v3.2M8 11.4h.01" },
  ],
  check: [{ tag: "path", d: "M3.5 8.5 6.6 11.6 12.6 4.8" }],
  chevron: [{ tag: "path", d: "m4.5 6 3.5 3.5L11.5 6" }],
};

const ICON_VIEWBOX = {
  send: "0 0 20 20",
  stop: "0 0 20 20",
};

const BREATHING_FRAMES = [
  { offset: 0, opacity: 0.32, transform: "scale(0.82)" },
  { offset: 0.5, opacity: 0.90, transform: "scale(1.18)" },
  { offset: 1, opacity: 0.32, transform: "scale(0.82)" },
];

export function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === null || val === undefined || val === false) continue;
    node.setAttribute(key, String(val));
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child);
    }
  }
  return node;
}

export function icon(name, extraClass = "") {
  const shapes = ICONS[name] || ICONS.models;
  const viewBox = ICON_VIEWBOX[name] || "0 0 16 16";
  const cls = extraClass ? `icon ${extraClass}` : "icon";
  return svgEl(
    "svg",
    { class: cls, viewBox, "aria-hidden": "true", focusable: "false" },
    shapes.map(({ tag, ...attrs }) => svgEl(tag, attrs)),
  );
}

/**
 * 3-facet optical prism brand mark (adapts to Obsidian / Porcelain tokens via CSS).
 */
export function prismMark(extraClass = "") {
  const cls = extraClass ? `prism-mark ${extraClass}` : "prism-mark";
  return svgEl(
    "svg",
    { class: cls, viewBox: "0 0 32 32", fill: "none", "aria-hidden": "true", focusable: "false" },
    svgEl("path", { class: "prism-mark__left", d: "M16 3 3 25 14 19Z" }),
    svgEl("path", { class: "prism-mark__right", d: "M16 3 29 25 14 19Z" }),
    svgEl("path", { class: "prism-mark__base", d: "M3 25 14 19 29 25Z" }),
  );
}

/**
 * Stable luminous breathing point (6px core + WAAPI-animated 12px halo, zero leaked animations).
 */
export function createActivityLight({ className = "", period = 1600, ariaLabel = null } = {}) {
  const halo = h("span", { className: "activity-light__halo", "aria-hidden": "true" });
  const core = h("span", { className: "activity-light__core", "aria-hidden": "true" });
  const el = h(
    "span",
    {
      className: className ? `activity-light ${className}` : "activity-light",
      "aria-hidden": ariaLabel ? null : "true",
      "aria-label": ariaLabel || null,
      role: ariaLabel ? "status" : null,
    },
    halo,
    core,
  );

  let anim = null;
  let active = false;

  function stopAnim() {
    if (anim) {
      try {
        anim.cancel();
      } catch {
        // Ignore already-cancelled animations.
      }
      anim = null;
    }
  }

  function setActive(next, { reducedMotion = false } = {}) {
    const want = Boolean(next);
    if (!want) {
      active = false;
      stopAnim();
      return;
    }
    if (reducedMotion || typeof halo.animate !== "function") {
      active = true;
      stopAnim();
      return;
    }
    if (active && anim) return;
    active = true;
    stopAnim();
    try {
      anim = halo.animate(BREATHING_FRAMES, {
        duration: period,
        easing: "ease-in-out",
        iterations: Infinity,
      });
    } catch {
      anim = null;
    }
  }

  function destroy() {
    active = false;
    stopAnim();
  }

  return { el, setActive, destroy };
}

export function appendChildren(parent, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) {
      appendChildren(parent, child);
    } else if (child instanceof Node) {
      parent.append(child);
    } else {
      parent.append(document.createTextNode(String(child)));
    }
  }
  return parent;
}

export function h(tag, props = null, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const [key, val] of Object.entries(props)) {
      if (val === null || val === undefined || val === false) continue;
      if (key === "className" || key === "class") {
        node.className = String(val);
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (
        key === "checked" ||
        key === "disabled" ||
        key === "hidden" ||
        key === "inert" ||
        key === "readOnly" ||
        key === "required" ||
        key === "open" ||
        key === "selected"
      ) {
        node[key] = Boolean(val);
      } else if (key === "value" || key === "tabIndex") {
        node[key] = val;
      } else if (val === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  appendChildren(node, children);
  return node;
}

export function announce(text) {
  const node = document.getElementById("announcer");
  if (!node) return;
  node.replaceChildren(document.createTextNode(text || ""));
}
