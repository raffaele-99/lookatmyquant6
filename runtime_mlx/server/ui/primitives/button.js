import { h, icon } from "../lib/dom.js";

export function Button({
  id = null,
  label = "",
  iconName = null,
  variant = "secondary",
  size = "md",
  round = false,
  disabled = false,
  hidden = false,
  type = "button",
  ariaLabel = null,
  title = null,
  hideLabelXs = false,
  className = "",
  onClick = null,
} = {}) {
  const classes = ["btn", `btn--${variant}`];
  if (size === "sm") classes.push("btn--sm");
  if (round) classes.push("btn--round");
  else if (iconName && !label) classes.push("btn--icon");
  if (className) classes.push(className);

  const children = [];
  if (iconName) children.push(icon(iconName, round ? "icon--lg" : ""));
  if (label) {
    children.push(
      hideLabelXs ? h("span", { className: "btn__label--hide-xs" }, label) : label,
    );
  }

  return h(
    "button",
    {
      id,
      type,
      className: classes.join(" "),
      disabled,
      hidden,
      "aria-label": ariaLabel || (label ? null : title),
      title: title || ariaLabel || null,
      onClick,
    },
    children,
  );
}
