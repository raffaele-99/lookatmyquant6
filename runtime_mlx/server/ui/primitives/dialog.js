import { h } from "../lib/dom.js";
import { createMotionSlot, prefersReducedMotion } from "../lib/viewport.js";
import { Button } from "./button.js";

const DIALOG_ENTER = [
  { opacity: 0, transform: "translate3d(0, 8px, 0) scale(0.975)" },
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
];

const DIALOG_EXIT = [
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
  { opacity: 0, transform: "translate3d(0, 6px, 0) scale(0.98)" },
];

/**
 * Reusable accessible confirmation dialog backed by native <dialog>,
 * with WAAPI entrance/exit choreography and safe destructive focus defaults.
 */
export function createConfirmDialog() {
  let resolver = null;
  let animGen = 0;

  const titleEl = h("h3", { id: "confirm-dialog-title", className: "confirm-dialog__title" });
  const bodyEl = h("p", { id: "confirm-dialog-body", className: "confirm-dialog__body" });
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
      "aria-labelledby": "confirm-dialog-title",
      "aria-describedby": "confirm-dialog-body",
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

  const motion = createMotionSlot(dialog);

  function closeDialogElement() {
    if (dialog.open) {
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
    }
  }

  function finish(accepted, { immediate = false } = {}) {
    const resolve = resolver;
    resolver = null;
    if (resolve) resolve(Boolean(accepted));

    const gen = ++animGen;
    if (immediate || !dialog.open || prefersReducedMotion() || typeof dialog.animate !== "function") {
      motion.cancel();
      closeDialogElement();
      return;
    }

    motion.play(
      DIALOG_EXIT,
      { duration: 130, easing: "cubic-bezier(0.20, 0, 0, 1)", fill: "both" },
      () => {
        if (gen !== animGen) return;
        closeDialogElement();
      },
    );
  }

  function confirm({
    title = "Confirm action",
    body = "",
    confirmLabel = "Confirm",
    cancelLabel = "Cancel",
    tone = "primary",
  } = {}) {
    if (resolver) finish(false, { immediate: true });
    const gen = ++animGen;
    titleEl.textContent = title;
    bodyEl.textContent = body;
    bodyEl.hidden = !body;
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

      if (!prefersReducedMotion() && typeof dialog.animate === "function") {
        motion.play(
          DIALOG_ENTER,
          { duration: 190, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" },
          () => {
            if (gen !== animGen) return;
          },
        );
      } else {
        motion.cancel();
      }

      const initialFocus = tone === "danger" ? cancelBtn : confirmBtn;
      initialFocus.focus({ preventScroll: true });
    });
  }

  function destroy() {
    ++animGen;
    if (resolver) finish(false, { immediate: true });
    else closeDialogElement();
    motion.destroy();
  }

  return { el: dialog, confirm, destroy };
}
