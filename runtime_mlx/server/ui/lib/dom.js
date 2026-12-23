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
  copy: [
    { tag: "rect", x: "5.5", y: "5.5", width: "7.5", height: "8", rx: "1.4" },
    { tag: "path", d: "M3.8 10.5H3.5A1.3 1.3 0 0 1 2.2 9.2V3.5A1.3 1.3 0 0 1 3.5 2.2h5.7a1.3 1.3 0 0 1 1.3 1.3v.3" },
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
  chevronRight: [{ tag: "path", d: "m6 4.5 3.5 3.5L6 11.5" }],
  chevronLeft: [{ tag: "path", d: "m10 4.5-3.5 3.5L10 11.5" }],
  plus: [{ tag: "path", d: "M8 3.2v9.6M3.2 8h9.6" }],
  tools: [
    { tag: "path", d: "M2 5h2m4 0h6M2 11h6m4 0h2" },
    { tag: "circle", cx: "6", cy: "5", r: "2" },
    { tag: "circle", cx: "10", cy: "11", r: "2" },
  ],
  paperclip: [
    { tag: "path", d: "M12.2 7.3 7.1 12.4a3.1 3.1 0 0 1-4.4-4.4l5.8-5.8a2.1 2.1 0 0 1 3 3L6 10.7a1.1 1.1 0 0 1-1.6-1.6l4.8-4.8" },
  ],
  file: [
    { tag: "path", d: "M4 2.2h5.2L12.5 5.5v8.3H4Z" },
    { tag: "path", d: "M9 2.2v3.5h3.5" },
  ],
  fork: [
    { tag: "circle", cx: "5", cy: "3.8", r: "1.6" },
    { tag: "circle", cx: "11", cy: "3.8", r: "1.6" },
    { tag: "circle", cx: "5", cy: "12.2", r: "1.6" },
    { tag: "path", d: "M5 5.4v5.2M11 5.4v1.1a2.5 2.5 0 0 1-2.5 2.5H5" },
  ],
  pin: [
    { tag: "path", d: "m9.8 2.6 3.6 3.6-1.5 1.5-1.1-.4-2.5 2.5.4 1.6-1.2 1.2-2.6-2.6-2.3 2.3L2 13.7l1.4-2.6 2.3-2.3-2.6-2.6 1.2-1.2 1.6.4 2.5-2.5-.4-1.1Z" },
  ],
  mail: [
    { tag: "rect", x: "2.2", y: "3.5", width: "11.6", height: "9", rx: "1.6" },
    { tag: "path", d: "m2.8 4.4 5.2 4.1 5.2-4.1" },
  ],
  folder: [
    { tag: "path", d: "M2.2 4.2a1.4 1.4 0 0 1 1.4-1.4h3l1.3 1.5h4.5a1.4 1.4 0 0 1 1.4 1.4v6.1a1.4 1.4 0 0 1-1.4 1.4H3.6a1.4 1.4 0 0 1-1.4-1.4Z" },
  ],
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

export function svgEl(tag, attrs = null, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === null || val === undefined || val === false) continue;
      node.setAttribute(key, String(val));
    }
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

let brandClipSeq = 0;
const BRAND_BANDS_PATH =
  "M0 0h100v15H0z M0 18h100v14H0z M0 35h100v13.5H0z M0 51.5h100V65H0z M0 68h100v14H0z M0 85h100v15H0z";

/**
 * Official LamQ6 banded-ring Q brand mark (viewBox="0 0 112 108", currentColor).
 * Uses a unique clipPath ID per instance so hiding one SVG never breaks another in Safari/WebKit.
 */
export function brandMark(extraClass = "") {
  const clipId = `lamq6-bands-${++brandClipSeq}`;
  const cls = extraClass ? `brand-mark ${extraClass}` : "brand-mark";
  return svgEl(
    "svg",
    { class: cls, viewBox: "0 0 112 108", fill: "none", "aria-hidden": "true", focusable: "false" },
    svgEl("defs", null, svgEl("clipPath", { id: clipId }, svgEl("path", { d: BRAND_BANDS_PATH }))),
    svgEl(
      "g",
      { fill: "currentColor", transform: "translate(2 3)" },
      svgEl("circle", {
        cx: "50",
        cy: "50",
        r: "36",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "28",
        "clip-path": `url(#${clipId})`,
      }),
      svgEl("path", { d: "M61 78h23l24 24H85z" }),
    ),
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

/**
 * Copy plain/markdown text to the clipboard without mutating inline styles (strict CSP safe).
 */
export async function copyTextToClipboard(text) {
  const value = String(text ?? "");
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch {
      // Fall back to execCommand on non-HTTPS LAN origins or restricted contexts.
    }
  }
  if (typeof document === "undefined" || !document.body || typeof document.execCommand !== "function") {
    return false;
  }
  const prevFocus = document.activeElement;
  const area = h("textarea", { className: "sr-only", readOnly: true, tabIndex: -1, "aria-hidden": "true" });
  area.value = value;
  document.body.append(area);
  try {
    area.focus?.({ preventScroll: true });
    area.select?.();
    area.setSelectionRange?.(0, value.length);
    return Boolean(document.execCommand("copy"));
  } catch {
    return false;
  } finally {
    area.remove();
    prevFocus?.focus?.({ preventScroll: true });
  }
}

const pendingDownloads = new Map();

export function releaseDownloads() {
  for (const [url, timer] of pendingDownloads) {
    clearTimeout(timer);
    URL.revokeObjectURL(url);
  }
  pendingDownloads.clear();
}

export function downloadTextFile(filename, text, mimeType = "text/plain;charset=utf-8") {
  if (typeof Blob !== "function" || typeof globalThis.URL?.createObjectURL !== "function" || !globalThis.document?.body) {
    return false;
  }
  const safeName = String(filename || "export.txt").replace(/[/\\:*?"<>|\r\n\0]+/g, "_").slice(0, 120) || "export.txt";
  const blob = new Blob([String(text ?? "")], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = h("a", { href: url, download: safeName, className: "sr-only", tabIndex: -1, "aria-hidden": "true" });
  document.body?.append(link);
  try {
    link.click?.();
    return true;
  } catch {
    return false;
  } finally {
    link.remove();
    // Safari needs the URL to survive the click task.
    pendingDownloads.set(url, setTimeout(() => {
      pendingDownloads.delete(url);
      URL.revokeObjectURL(url);
    }, 1000));
  }
}
