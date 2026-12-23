import { h, icon } from "../lib/dom.js";
import { fmtPhase, isTransitionPhase, shortModelName } from "../lib/format.js";
import { Button, StatusDot, createEffortControl } from "../primitives/index.js";

function modelToneFor(connection, status) {
  const phase = status?.phase;
  if (connection === "offline" || connection === "key" || phase === "error") return "danger";
  if (connection === "checking" || connection === "loading" || isTransitionPhase(phase)) return "warn";
  if (connection === "unloaded" || phase === "unloaded") return "neutral";
  if (connection === "model-changed") return "warn";
  if (connection === "ready") return "ok";
  return "neutral";
}

export function createComposer(rootEl, {
  onSubmit,
  onInput,
  onStop,
  onReadReply,
  onStartFreshWithDraft,
  onOpenModels,
  onEffortChange,
  onToggleTools,
}) {
  const input = h("textarea", {
    id: "input",
    rows: 1,
    className: "composer__input",
    placeholder: "Message…",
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

  const modelDotHost = h("span", { className: "composer-pill__dot" });
  const modelLabelEl = h("span", { className: "composer-pill__text" }, "Connecting…");
  const modelChevron = icon("chevron", "icon--sm composer-pill__chevron");
  const modelBtn = h(
    "button",
    {
      id: "composerModel",
      type: "button",
      className: "composer-pill composer-pill--model",
      "aria-label": "Select model",
      title: "Select model",
      onClick: () => {
        effortControl.close({ silent: true });
        if (typeof onOpenModels === "function") onOpenModels();
      },
    },
    modelDotHost,
    modelLabelEl,
    modelChevron,
  );

  const effortControl = createEffortControl({
    id: "composerEffort",
    detachedPanel: true,
    onChange: (val) => {
      if (typeof onEffortChange === "function") onEffortChange(val);
    },
  });

  const webToggleLabelEl = h("span", { className: "composer-pill__label--hide-xs" }, "Search");
  const webToggleBtn = h(
    "button",
    {
      id: "composerWebToggle",
      type: "button",
      className: "composer-pill composer-pill--toggle",
      "aria-pressed": "false",
      "aria-label": "Web search",
      title: "Web search",
      hidden: true,
      onClick: () => {
        if (typeof onToggleTools === "function") onToggleTools();
      },
    },
    icon("globe", "icon--sm"),
    webToggleLabelEl,
  );

  const readReplyBtn = Button({
    id: "readReply",
    label: "Latest reply",
    iconName: "arrowDown",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Latest reply",
    hideLabelXs: true,
    hidden: true,
    onClick: (e) => {
      e.preventDefault();
      onReadReply();
    },
  });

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
        effortControl.close({ silent: true });
        onSubmit();
      },
    },
    h(
      "div",
      { className: "column composer" },
      effortControl.panel,
      h("label", { className: "sr-only", for: "input" }, "Message"),
      input,
      sendErrorEl,
      h(
        "div",
        { className: "composer__bar" },
        h("div", { className: "composer__left" }, modelBtn, effortControl.el, webToggleBtn),
        h("div", { className: "composer__right" }, readReplyBtn, sendBtn, stopBtn),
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

  function renderControls({
    connection,
    status,
    identity,
    managementAvailable,
    availableEfforts,
    activeEffort,
    serverDefaultEffort,
    toolsAvailable,
    toolsInfo,
    toolsEnabled,
    isStreaming,
    concealed,
    showReadReply,
  }) {
    const phase = status?.phase;
    const tone = modelToneFor(connection, status);
    const pulse = isTransitionPhase(phase) || connection === "checking";

    let modelLabel = "Connecting…";
    let fullModelId = "";
    if (isTransitionPhase(phase)) {
      const target = status?.target_model ? ` · ${shortModelName(status.target_model)}` : "";
      modelLabel = `${fmtPhase(phase, status?.download)}${target}`;
      fullModelId = status?.target_model || status?.model_id || "";
    } else if (connection === "unloaded" || phase === "unloaded") {
      modelLabel = "Unloaded";
    } else if (connection === "ready" && (status?.model_id || identity?.model)) {
      fullModelId = status?.model_id || identity?.model || "";
      modelLabel = shortModelName(fullModelId, status?.model);
    } else if (connection === "key") {
      modelLabel = "Auth required";
    } else if (connection === "offline") {
      modelLabel = "Offline";
    } else if (connection === "model-changed") {
      modelLabel = "Model changed";
    } else if (phase === "error") {
      modelLabel = "Load error";
    }

    modelDotHost.replaceChildren(StatusDot({ tone, pulse }));
    modelLabelEl.textContent = modelLabel;
    modelBtn.title = fullModelId || modelLabel;
    modelBtn.dataset.modelId = fullModelId;
    modelBtn.setAttribute("aria-label", managementAvailable ? `Model: ${modelLabel}` : modelLabel);
    modelBtn.disabled = !managementAvailable || connection === "key";
    modelChevron.hidden = !managementAvailable;

    effortControl.update({
      available: availableEfforts,
      value: activeEffort,
      serverDefault: serverDefaultEffort,
      disabled: isStreaming || Boolean(concealed) || connection === "key",
    });

    const openaiTools = Array.isArray(toolsInfo?.openai_tools) ? toolsInfo.openai_tools : [];
    const hasTools = Boolean(toolsAvailable && openaiTools.length > 0 && connection !== "key");
    webToggleBtn.hidden = !hasTools;
    if (hasTools) {
      const active = Boolean(toolsEnabled);
      const searchReady = Boolean(toolsInfo?.web_search_ready);
      webToggleLabelEl.textContent = searchReady ? "Search" : "Fetch";
      webToggleBtn.setAttribute("aria-pressed", String(active));
      webToggleBtn.className = `composer-pill composer-pill--toggle${active ? " composer-pill--active" : ""}`;
      webToggleBtn.disabled = isStreaming || Boolean(concealed);
      const tip = searchReady
        ? (active ? "Web search: On" : "Web search: Off")
        : (active ? "Web fetch: On (search backend unconfigured)" : "Web fetch: Off (search backend unconfigured)");
      webToggleBtn.title = tip;
      webToggleBtn.setAttribute("aria-label", searchReady ? "Web search" : "Web fetch");
    }

    sendBtn.hidden = isStreaming;
    stopBtn.hidden = !isStreaming;
    sendBtn.disabled = isStreaming || connection !== "ready" || !input.value.trim();
    input.readOnly = isStreaming || Boolean(concealed);
    readReplyBtn.hidden = !showReadReply;
  }

  return {
    form,
    input,
    modelBtn,
    effortControl,
    webToggleBtn,
    sendBtn,
    stopBtn,
    getValue: () => input.value,
    setValue(text) {
      input.value = text || "";
    },
    focus() {
      input.focus({ preventScroll: true });
    },
    closePopovers() {
      effortControl.close({ silent: true });
    },
    renderIssue,
    renderControls,
  };
}
