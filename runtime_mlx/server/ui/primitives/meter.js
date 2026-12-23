import { h, svgEl } from "../lib/dom.js";

/**
 * Reusable single- or multi-segment progress/memory bar rendered with SVG geometry
 * (strictly zero inline style attributes for CSP `style-src 'self'`).
 */
export function MeterBar({
  label = "",
  valueText = "",
  max = 100,
  segments = [],
  compact = false,
  showLegend = false,
  note = "",
  ariaLabel = "",
} = {}) {
  const safeMax = Number.isFinite(max) && max > 0 ? max : 100;
  let offset = 0;
  const rects = [
    svgEl("rect", { class: "meter__track", x: 0, y: 0, width: 100, height: 8 }),
  ];

  let totalVal = 0;
  for (const seg of segments) {
    const val = Math.max(0, Number(seg.value) || 0);
    totalVal += val;
    const rawWidth = (val / safeMax) * 100;
    const clamped = Math.max(0, Math.min(100 - offset, rawWidth));
    if (clamped > 0.05) {
      rects.push(
        svgEl("rect", {
          class: `meter__seg--${seg.tone || "accent"}`,
          x: offset.toFixed(2),
          y: 0,
          width: clamped.toFixed(2),
          height: 8,
        }),
      );
      offset += clamped;
    }
  }

  const pct = Math.min(100, Math.round((totalVal / safeMax) * 100));
  const bar = svgEl(
    "svg",
    {
      class: "meter__svg",
      viewBox: "0 0 100 8",
      preserveAspectRatio: "none",
      role: "progressbar",
      "aria-label": ariaLabel || label || "Usage",
      "aria-valuemin": 0,
      "aria-valuemax": 100,
      "aria-valuenow": pct,
    },
    rects,
  );

  if (compact) {
    return h("span", { className: "meter meter--compact" }, bar);
  }

  const head = label || valueText
    ? h(
      "div",
      { className: "meter__head" },
      h("span", { className: "meter__label" }, label),
      h("span", { className: "meter__value" }, valueText),
    )
    : null;

  const legend = showLegend && segments.length
    ? h(
      "div",
      { className: "meter__legend" },
      segments
        .filter((s) => s.label)
        .map((s) =>
          h(
            "span",
            { className: "meter__legend-item" },
            h("span", { className: `meter__swatch meter__swatch--${s.tone || "accent"}`, "aria-hidden": "true" }),
            s.text ? `${s.label} ${s.text}` : s.label,
          ),
        ),
    )
    : null;

  const noteNode = note ? h("p", { className: "meter__note" }, note) : null;
  return h("div", { className: "meter" }, head, bar, legend, noteNode);
}
