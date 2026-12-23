import { h } from "../lib/dom.js";
import { Button } from "../primitives/index.js";

export function createComposer(rootEl, {
  onSubmit,
  onInput,
  onStop,
  onReadReply,
  onStartFreshWithDraft,
}) {
  const input = h("textarea", {
    id: "input",
    rows: 1,
    className: "composer__input",
    placeholder: "Message…",
    "aria-describedby": "keyboardHint",
    autocomplete: "off",
    onInput: (e) => onInput(e.target.value),
    onKeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        if (!sendBtn.disabled) form.requestSubmit();
      }
    },
  });

  const sendErrorEl = h("p", { id: "sendError", className: "composer__error", hidden: true });
  const keyboardHint = h("span", { id: "keyboardHint", className: "composer__hint" }, "Enter to send · Shift+Enter for a new line");
  const readReplyBtn = Button({
    id: "readReply",
    label: "Latest reply",
    variant: "ghost",
    size: "sm",
    hidden: true,
    onClick: (e) => {
      e.preventDefault();
      onReadReply();
    },
  });
  const statusEl = h("span", { id: "status", className: "composer__status" });

  const sendBtn = Button({
    id: "send",
    type: "submit",
    iconName: "send",
    variant: "primary",
    round: true,
    disabled: true,
    ariaLabel: "Send",
    title: "Send",
  });

  const stopBtn = Button({
    id: "stop",
    type: "button",
    iconName: "stop",
    variant: "primary",
    round: true,
    hidden: true,
    ariaLabel: "Stop",
    title: "Stop",
    onClick: onStop,
  });

  const form = h(
    "form",
    {
      id: "form",
      novalidate: true,
      onSubmit: (e) => {
        e.preventDefault();
        onSubmit();
      },
    },
    h(
      "div",
      { className: "column composer" },
      h("label", { className: "sr-only", for: "input" }, "Message"),
      input,
      sendErrorEl,
      h(
        "div",
        { className: "composer__bar" },
        h("div", { className: "composer__left" }, keyboardHint),
        h("div", { className: "composer__right" }, readReplyBtn, statusEl, sendBtn, stopBtn),
      ),
    ),
  );
  form.noValidate = true;
  rootEl.replaceChildren(form);

  function renderIssue(issue, { concealed, hasCompleteTurns }) {
    sendErrorEl.replaceChildren();
    sendErrorEl.hidden = !issue || Boolean(concealed);
    if (sendErrorEl.hidden) return;
    sendErrorEl.append(issue.message);
    if (issue.context && hasCompleteTurns) {
      sendErrorEl.append(
        h(
          "span",
          { className: "composer__error-actions" },
          Button({
            label: "Start fresh with draft",
            variant: "secondary",
            size: "sm",
            onClick: onStartFreshWithDraft,
          }),
        ),
      );
    }
  }

  function renderControls({ connection, statusText, isStreaming, concealed, hasLatestReply }) {
    sendBtn.hidden = isStreaming;
    stopBtn.hidden = !isStreaming;
    sendBtn.disabled = isStreaming || connection !== "ready" || !input.value.trim();
    input.readOnly = isStreaming || Boolean(concealed);
    readReplyBtn.hidden = !hasLatestReply;
    statusEl.textContent = connection === "ready" ? (statusText || "") : "";
    statusEl.title = statusEl.textContent;
  }

  return {
    form,
    input,
    sendBtn,
    stopBtn,
    getValue: () => input.value,
    setValue(text) {
      input.value = text || "";
    },
    focus() {
      input.focus({ preventScroll: true });
    },
    renderIssue,
    renderControls,
  };
}
