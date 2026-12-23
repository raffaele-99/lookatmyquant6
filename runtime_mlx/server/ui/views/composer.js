import { h, icon } from "../lib/dom.js";
import { fmtPhase, isTransitionPhase, shortModelName } from "../lib/format.js";
import { createMotionSlot, prefersReducedMotion } from "../lib/viewport.js";
import { Button, StatusDot, createEffortControl } from "../primitives/index.js";

const HALO_STREAMING_FRAMES = [
  { offset: 0, opacity: 0.55 },
  { offset: 0.5, opacity: 0.90 },
  { offset: 1, opacity: 0.55 },
];

const READ_REPLY_ENTER = [
  { opacity: 0, transform: "translate3d(0, 9px, 0) scale(0.91)" },
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
];

const READ_REPLY_EXIT = [
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
  { opacity: 0, transform: "translate3d(0, 6px, 0) scale(0.96)" },
];

const ACTION_MORPH_ENTER = [
  { opacity: 0, transform: "scale(0.76)" },
  { opacity: 1, transform: "scale(1)" },
];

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
  const supportsFieldSizing = typeof CSS !== "undefined" &&
    typeof CSS.supports === "function" &&
    CSS.supports("field-sizing", "content");

  function syncFallbackRows() {
    if (supportsFieldSizing) return;
    const text = input.value || "";
    const lines = text ? text.split(/\r?\n/) : [""];
    let est = 0;
    const cols = Math.max(24, Math.floor((input.clientWidth || 320) / 8.5));
    for (const line of lines) {
      est += Math.max(1, Math.ceil((line.length || 1) / cols));
    }
    input.rows = Math.max(1, Math.min(6, est));
  }

  const input = h("textarea", {
    id: "input",
    rows: 1,
    className: "composer__input",
    placeholder: "Message",
    autocomplete: "off",
    onInput: (e) => {
      syncFallbackRows();
      onInput(e.target.value);
    },
    onKeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        if (!sendBtn.disabled) form.requestSubmit();
      }
    },
  });

  const sendErrorEl = h("p", { id: "sendError", className: "composer__error", hidden: true });
  const haloEl = h("span", { className: "composer__halo", "aria-hidden": "true" });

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

  let wantReadReply = false;
  let readReplyVisible = false;
  let readReplyGen = 0;

  const effortControl = createEffortControl({
    id: "composerEffort",
    detachedPanel: true,
    onChange: (val) => {
      if (typeof onEffortChange === "function") onEffortChange(val);
    },
    onOpenChange: () => {
      syncReadReplyVisibility();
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

  const composerEl = h(
    "div",
    { className: "composer" },
    haloEl,
    h("label", { className: "sr-only", for: "input" }, "Message"),
    input,
    sendErrorEl,
    h(
      "div",
      { className: "composer__bar" },
      h("div", { className: "composer__left" }, modelBtn, effortControl.el, webToggleBtn),
      h("div", { className: "composer__right" }, sendBtn, stopBtn),
    ),
  );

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
    composerEl,
    effortControl.panel,
    readReplyBtn,
  );
  form.noValidate = true;
  rootEl.replaceChildren(form);

  const readReplyMotion = createMotionSlot(readReplyBtn);
  const sendMotion = createMotionSlot(sendBtn);
  const stopMotion = createMotionSlot(stopBtn);

  let haloAnim = null;
  let haloMode = "idle";
  let focused = false;
  let streaming = false;
  let lastStreamingRendered = null;

  function cancelHaloAnim() {
    if (haloAnim) {
      try {
        haloAnim.cancel();
      } catch {
        // Ignore.
      }
      haloAnim = null;
    }
  }

  function syncHalo() {
    const nextMode = streaming ? "streaming" : (focused ? "focused" : "idle");
    if (nextMode === haloMode) return;
    const prevMode = haloMode;
    haloMode = nextMode;

    if (streaming) composerEl.dataset.streaming = "true";
    else delete composerEl.dataset.streaming;

    if (prefersReducedMotion() || typeof haloEl.animate !== "function") {
      cancelHaloAnim();
      return;
    }

    cancelHaloAnim();
    try {
      if (nextMode === "streaming") {
        haloAnim = haloEl.animate(HALO_STREAMING_FRAMES, {
          duration: 2400,
          easing: "ease-in-out",
          iterations: Infinity,
        });
      } else if (nextMode === "focused") {
        const anim = haloEl.animate(
          [{ opacity: prevMode === "idle" ? 0 : 0.7 }, { opacity: 1 }],
          { duration: 180, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" },
        );
        haloAnim = anim;
        anim.onfinish = () => {
          if (haloAnim !== anim) return;
          haloAnim = null;
          try {
            anim.cancel();
          } catch {
            // Ignore.
          }
        };
      } else {
        const anim = haloEl.animate(
          [{ opacity: 1 }, { opacity: 0 }],
          { duration: 160, easing: "cubic-bezier(0.20, 0, 0, 1)", fill: "both" },
        );
        haloAnim = anim;
        anim.onfinish = () => {
          if (haloAnim !== anim) return;
          haloAnim = null;
          try {
            anim.cancel();
          } catch {
            // Ignore.
          }
        };
      }
    } catch {
      haloAnim = null;
    }
  }

  function onFocusIn() {
    focused = true;
    syncHalo();
  }

  function onFocusOut(event) {
    if (!composerEl.contains(event.relatedTarget)) {
      focused = false;
      syncHalo();
    }
  }

  composerEl.addEventListener("focusin", onFocusIn);
  composerEl.addEventListener("focusout", onFocusOut);

  function syncReadReplyVisibility() {
    const shouldShow = Boolean(wantReadReply && !effortControl.isOpen());
    if (shouldShow === readReplyVisible) return;
    readReplyVisible = shouldShow;
    const gen = ++readReplyGen;

    const canAnimate = !prefersReducedMotion() && typeof readReplyBtn.animate === "function";

    if (shouldShow) {
      readReplyBtn.hidden = false;
      readReplyBtn.inert = false;
      if (canAnimate) {
        readReplyMotion.play(
          READ_REPLY_ENTER,
          { duration: 220, easing: "cubic-bezier(0.20, 0.88, 0.22, 1.08)", fill: "both" },
          () => {
            if (gen !== readReplyGen) return;
          },
        );
      } else {
        readReplyMotion.cancel();
      }
      return;
    }

    readReplyBtn.inert = true;
    if (!canAnimate) {
      readReplyMotion.cancel();
      readReplyBtn.hidden = true;
      readReplyBtn.inert = false;
      return;
    }

    readReplyMotion.play(
      READ_REPLY_EXIT,
      { duration: 120, easing: "cubic-bezier(0.20, 0, 0, 1)", fill: "both" },
      () => {
        if (gen !== readReplyGen || readReplyVisible) return;
        readReplyBtn.hidden = true;
        readReplyBtn.inert = false;
      },
    );
  }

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

    const nextStreaming = Boolean(isStreaming);
    const streamingChanged = lastStreamingRendered !== null && lastStreamingRendered !== nextStreaming;
    lastStreamingRendered = nextStreaming;

    sendBtn.hidden = nextStreaming;
    stopBtn.hidden = !nextStreaming;
    sendBtn.disabled = nextStreaming || connection !== "ready" || !input.value.trim();
    input.readOnly = nextStreaming || Boolean(concealed);

    if (streamingChanged && !prefersReducedMotion()) {
      const incoming = nextStreaming ? stopMotion : sendMotion;
      const incomingBtn = nextStreaming ? stopBtn : sendBtn;
      if (typeof incomingBtn.animate === "function") {
        incoming.play(ACTION_MORPH_ENTER, {
          duration: 160,
          easing: "cubic-bezier(0.16, 1, 0.30, 1)",
          fill: "both",
        });
      }
    }

    streaming = nextStreaming;
    syncHalo();

    wantReadReply = Boolean(showReadReply);
    syncReadReplyVisibility();
  }

  function destroy() {
    composerEl.removeEventListener("focusin", onFocusIn);
    composerEl.removeEventListener("focusout", onFocusOut);
    cancelHaloAnim();
    effortControl.destroy();
    readReplyMotion.destroy();
    sendMotion.destroy();
    stopMotion.destroy();
  }

  return {
    form,
    composerEl,
    input,
    modelBtn,
    effortControl,
    effortPanel: effortControl.panel,
    webToggleBtn,
    sendBtn,
    stopBtn,
    readReplyBtn,
    getValue: () => input.value,
    setValue(text) {
      input.value = text || "";
      syncFallbackRows();
    },
    focus() {
      input.focus({ preventScroll: true });
    },
    closePopovers() {
      effortControl.close({ silent: true, immediate: true });
    },
    renderIssue,
    renderControls,
    destroy,
  };
}
