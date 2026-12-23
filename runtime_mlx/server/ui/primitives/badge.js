import { h, icon } from "../lib/dom.js";

export function StatusDot({ tone = "neutral", pulse = false, className = "" } = {}) {
  const classes = ["status-dot", `status-dot--${tone}`];
  if (pulse) classes.push("status-dot--pulse");
  if (className) classes.push(className);
  return h("span", { className: classes.join(" "), "aria-hidden": "true" });
}

export function Badge({
  label = "",
  tone = "neutral",
  iconName = null,
  dot = false,
  dotPulse = false,
  title = null,
  className = "",
} = {}) {
  const classes = ["badge"];
  if (tone && tone !== "neutral") classes.push(`badge--${tone}`);
  if (className) classes.push(className);

  const children = [];
  if (dot) children.push(StatusDot({ tone, pulse: dotPulse }));
  if (iconName) children.push(icon(iconName, "icon--sm"));
  if (label) children.push(label);

  return h("span", { className: classes.join(" "), title }, children);
}
