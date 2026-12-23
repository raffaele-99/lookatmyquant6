import { h } from "../lib/dom.js";
import { Button } from "./button.js";

/**
 * Reusable accessible confirmation dialog backed by native <dialog>.
 */
export function createConfirmDialog() {
  let resolver = null;

  const titleEl = h("h3", { className: "confirm-dialog__title" });
  const bodyEl = h("p", { className: "confirm-dialog__body" });
  const cancelBtn = Button({
    label: "Cancel",
    variant: "secondary",
    onClick: () => finish(false),
  });
  const confirmBtn = Button({
    label: "Confirm",
    variant: "primary",
    onClick: () => finish(true),
  });

  const dialog = h(
    "dialog",
    {
      className: "confirm-dialog",
      onCancel: (e) => {
        e.preventDefault();
        finish(false);
      },
      onClick: (e) => {
        if (e.target === dialog) finish(false);
      },
    },
    h(
      "div",
      { className: "confirm-dialog__inner" },
      titleEl,
      bodyEl,
      h("div", { className: "confirm-dialog__actions" }, cancelBtn, confirmBtn),
    ),
  );

  function finish(accepted) {
    if (dialog.open) dialog.close();
    const resolve = resolver;
    resolver = null;
    if (resolve) resolve(Boolean(accepted));
  }

  function confirm({
    title = "Confirm action",
    body = "",
    confirmLabel = "Confirm",
    cancelLabel = "Cancel",
    tone = "primary",
  } = {}) {
    if (resolver) finish(false);
    titleEl.textContent = title;
    bodyEl.textContent = body;
    cancelBtn.textContent = cancelLabel;
    confirmBtn.textContent = confirmLabel;
    confirmBtn.className = `btn ${tone === "danger" ? "btn--danger-solid" : "btn--primary"}`;

    return new Promise((resolve) => {
      resolver = resolve;
      if (typeof dialog.showModal === "function") {
        dialog.showModal();
      } else {
        dialog.setAttribute("open", "");
      }
      confirmBtn.focus({ preventScroll: true });
    });
  }

  return { el: dialog, confirm };
}
