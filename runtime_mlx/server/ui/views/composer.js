import { ALL_ACCEPT_ATTR, IMAGE_ACCEPT_ATTR, TEXT_ACCEPT_ATTR, isSafeImageDataUrl } from "../lib/attachments.js";
import { h, icon } from "../lib/dom.js";
import { fmtBytes, fmtPhase, isTransitionPhase, shortModelName } from "../lib/format.js";
import { createMotionSlot, prefersReducedMotion } from "../lib/viewport.js";
import { Button, StatusDot, ToggleField, createEffortControl, createPopover } from "../primitives/index.js";

const HALO_STREAMING_FRAMES = [
  { offset: 0, opacity: 0.55 },
  { offset: 0.5, opacity: 0.90 },
  { offset: 1, opacity: 0.55 },
];

const READ_REPLY_ENTER = [
  { opacity: 0, transform: "translate3d(0, 7px, 0) scale(0.97)" },
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
];

const READ_REPLY_EXIT = [
  { opacity: 1, transform: "translate3d(0, 0, 0) scale(1)" },
  { opacity: 0, transform: "translate3d(0, 5px, 0) scale(0.97)" },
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

function extractPastedFiles(clipboardData) {
  if (!clipboardData) return [];
  const files = [];
  if (clipboardData.items && clipboardData.items.length) {
    for (const item of Array.from(clipboardData.items)) {
      if (item.kind === "file" && typeof item.getAsFile === "function") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
  }
  if (!files.length && clipboardData.files && clipboardData.files.length) {
    files.push(...Array.from(clipboardData.files));
  }
  return files;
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
  onToggleConnector = null,
  onCancelEdit = null,
  onEditLastTurn = null,
  onQueueSubmit = null,
  onEditQueued = null,
  onClearQueued = null,
  onAttachFiles = null,
  onRemoveAttachment = null,
  onProgrammaticValue = null,
}) {
  const input = h("textarea", {
    id: "input",
    rows: 1,
    className: "composer__input",
    placeholder: "Message",
    autocomplete: "off",
    onInput: (e) => onInput(e.target.value),
    onPaste: (e) => {
      if (typeof onAttachFiles !== "function") return;
      const files = extractPastedFiles(e.clipboardData);
      if (!files.length) return;
      const hasPlainText = Boolean(e.clipboardData?.getData?.("text/plain"));
      if (!hasPlainText) e.preventDefault();
      onAttachFiles(files);
    },
    onKeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        if (streaming) {
          if (!queueBtn.hidden && !queueBtn.disabled && typeof onQueueSubmit === "function") {
            onQueueSubmit();
          }
        } else if (!sendBtn.disabled) {
          form.requestSubmit();
        }
        return;
      }
      if (
        e.key === "ArrowUp" &&
        !e.isComposing && e.keyCode !== 229 &&
        !e.shiftKey && !e.altKey && !e.metaKey && !e.ctrlKey &&
        !input.value && attachmentsEl.hidden &&
        !editing &&
        !streaming
      ) {
        if (typeof onEditLastTurn === "function" && onEditLastTurn()) {
          e.preventDefault();
        }
      }
    },
  });

  function isTouchPhone() {
    try {
      return Boolean(window.matchMedia?.("(pointer: coarse)")?.matches);
    } catch {
      return false;
    }
  }

  const fileInput = h("input", {
    id: "composerFileInput",
    type: "file",
    className: "sr-only",
    multiple: true,
    accept: isTouchPhone() ? IMAGE_ACCEPT_ATTR : ALL_ACCEPT_ATTR,
    tabIndex: -1,
    "aria-hidden": "true",
    onChange: (e) => {
      const files = e.target?.files ? Array.from(e.target.files) : [];
      if (e.target) e.target.value = "";
      if (files.length && typeof onAttachFiles === "function") {
        onAttachFiles(files);
      }
    },
  });

  const attachBtn = h(
    "button",
    {
      id: "composerAttach",
      type: "button",
      className: "composer-pill composer-pill--attach",
      "aria-label": "Attach files",
      title: "Attach files",
      onClick: () => {
        if (attachBtn.disabled) return;
        effortControl.close({ silent: true });
        toolsPopover.close({ silent: true });
        fileInput.click?.();
      },
    },
    icon("plus", "icon--sm"),
  );

  const attachmentsEl = h("div", {
    id: "composerAttachments",
    className: "composer__attachments",
    hidden: true,
  });

  const sendErrorEl = h("p", { id: "sendError", className: "composer__error", hidden: true });
  const haloEl = h("span", { className: "composer__halo", "aria-hidden": "true" });

  const modelDotHost = h("span", { className: "composer-pill__dot" });
  const shortLabelEl = h("span", { className: "composer-pill__model-short", hidden: true });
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
    shortLabelEl,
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
    onOpenChange: (open) => {
      if (open) toolsPopover.close({ silent: true, immediate: true });
      syncReadReplyVisibility();
    },
  });

  const webToggleIconHost = h("span", { className: "composer-pill__dot", "aria-hidden": "true" }, icon("globe", "icon--sm"));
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
      onClick: (event) => {
        effortControl.close({ silent: true, immediate: true });
        if (multiConnectorMode) {
          toolsPopover.toggle({ fromKeyboard: event?.detail === 0 });
        } else if (typeof onToggleTools === "function") {
          onToggleTools();
        }
      },
    },
    webToggleIconHost,
    webToggleLabelEl,
  );

  let multiConnectorMode = false;
  const toolsPopover = createPopover({
    id: "composerToolsPopover",
    triggerEl: webToggleBtn,
    placement: "composer-top",
    detachedPanel: true,
    ariaLabel: "Tools",
    onOpen: ({ fromKeyboard }) => {
      if (fromKeyboard) toolsListHost.querySelector?.("input:enabled")?.focus({ preventScroll: true });
    },
    onStateChange: () => {
      syncReadReplyVisibility();
    },
  });
  toolsPopover.panel.classList.toggle("tools-popover", true);
  const toolsListHost = h("div", { className: "tools-menu" });
  toolsPopover.panel.replaceChildren(toolsListHost);
  const toolSwitches = new Map();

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

  const queueBtn = h(
    "button",
    {
      id: "queueSend",
      type: "button",
      className: "composer-pill composer-pill--queue",
      hidden: true,
      "aria-label": "Queue message",
      title: "Queue next message",
      onClick: () => {
        if (typeof onQueueSubmit === "function") onQueueSubmit();
      },
    },
    "Queue",
  );

  const queueTextEl = h("span", { className: "composer__queue-text" });
  const editQueueBtn = Button({
    id: "editQueued",
    label: "Edit",
    variant: "ghost",
    size: "sm",
    className: "composer__queue-btn",
    onClick: () => {
      if (typeof onEditQueued === "function") onEditQueued();
    },
  });
  const clearQueueBtn = Button({
    id: "clearQueued",
    iconName: "close",
    variant: "ghost",
    size: "sm",
    className: "composer__queue-btn",
    ariaLabel: "Cancel queued message",
    title: "Cancel queued message",
    onClick: () => {
      if (typeof onClearQueued === "function") onClearQueued();
    },
  });
  const queueBarEl = h(
    "div",
    {
      id: "composerQueueBar",
      className: "composer__queue-bar",
      hidden: true,
    },
    queueTextEl,
    h("div", { className: "composer__queue-actions" }, editQueueBtn, clearQueueBtn),
  );

  const cancelEditBtn = Button({
    id: "cancelEdit",
    label: "Cancel",
    variant: "ghost",
    size: "sm",
    className: "composer__edit-cancel",
    onClick: () => {
      if (typeof onCancelEdit === "function") onCancelEdit();
    },
  });

  const editLabel = h("span", null, "Editing message");
  const editBarEl = h(
    "div",
    {
      id: "composerEditBar",
      className: "composer__edit-bar",
      hidden: true,
    },
    h(
      "span",
      { className: "composer__edit-label" },
      icon("edit", "icon--sm"),
      editLabel,
    ),
    cancelEditBtn,
  );

  const composerEl = h(
    "div",
    { className: "composer" },
    haloEl,
    editBarEl,
    queueBarEl,
    attachmentsEl,
    fileInput,
    h("label", { className: "sr-only", for: "input" }, "Message"),
    input,
    sendErrorEl,
    h(
      "div",
      { className: "composer__bar" },
      h("div", { className: "composer__left" }, attachBtn, modelBtn, effortControl.el, toolsPopover.el),
      h("div", { className: "composer__actions-right" }, queueBtn, h("div", { className: "composer__right" }, sendBtn, stopBtn)),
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
        toolsPopover.close({ silent: true });
        onSubmit();
      },
    },
    composerEl,
    effortControl.panel,
    toolsPopover.panel,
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
  let editing = false;
  let lastStreamingRendered = null;
  let lastAttachmentsSig = "";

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

  function syncHalo(force = false) {
    const nextMode = streaming ? "streaming" : (focused ? "focused" : "idle");
    if (nextMode === haloMode && (!force || nextMode === "idle")) return;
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

  function onComposerKeydown(event) {
    if (event.key === "Escape" && editing && !effortControl.isOpen() && !toolsPopover.isOpen()) {
      event.preventDefault();
      if (typeof onCancelEdit === "function") onCancelEdit();
    }
  }

  composerEl.addEventListener("focusin", onFocusIn);
  composerEl.addEventListener("focusout", onFocusOut);
  composerEl.addEventListener("keydown", onComposerKeydown);

  function syncReadReplyVisibility() {
    const shouldShow = Boolean(wantReadReply && !effortControl.isOpen() && !toolsPopover.isOpen());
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
          { duration: 170, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" },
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

  function renderAttachments(attachments, { disabled = false, visionSupported = null } = {}) {
    const list = Array.isArray(attachments) ? attachments : [];
    const sig = `${disabled ? "1" : "0"}:${visionSupported === false ? "0" : "1"}:` +
      list.map((a) => `${a.id || a.name}:${a.kind}:${a.size_bytes || 0}`).join("|");
    if (sig === lastAttachmentsSig) return;
    lastAttachmentsSig = sig;

    if (!list.length) {
      attachmentsEl.hidden = true;
      attachmentsEl.replaceChildren();
      return;
    }

    attachmentsEl.hidden = false;
    const chips = list.map((att, idx) => {
      const unsupported = att.kind === "image" && visionSupported === false;
      const removeBtn = h(
        "button",
        {
          type: "button",
          className: "att-chip__remove",
          disabled,
          "aria-label": `Remove ${att.name || "attachment"}`,
          title: `Remove ${att.name || "attachment"}`,
          onClick: () => {
            if (typeof onRemoveAttachment === "function") onRemoveAttachment(att.id || idx);
          },
        },
        icon("close", "icon--sm"),
      );

      if (att.kind === "image" && isSafeImageDataUrl(att.data_url)) {
        return h(
          "div",
          {
            className: unsupported ? "att-chip att-chip--image att-chip--warn" : "att-chip att-chip--image",
            title: unsupported ? `${att.name} (images unsupported by active model)` : att.name,
          },
          h("img", { className: "att-chip__thumb", src: att.data_url, alt: att.name || "Image attachment" }),
          removeBtn,
        );
      }

      const sizeText = Number.isFinite(att.size_bytes) && att.size_bytes > 0 ? fmtBytes(att.size_bytes, 0) : "";
      return h(
        "div",
        { className: "att-chip att-chip--file", title: att.name || "File" },
        icon("file", "icon--sm"),
        h("span", { className: "att-chip__name" }, att.name || "file.txt"),
        sizeText ? h("span", { className: "att-chip__meta" }, sizeText) : null,
        removeBtn,
      );
    });

    attachmentsEl.replaceChildren(...chips);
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
    availableConnectors = null,
    enabledConnectors = null,
    visionSupported = null,
    attachments = [],
    readingAttachments = false,
    queuedMessage = null,
    isStreaming,
    concealed,
    showReadReply,
    editingTurnIndex = null,
    turnCount = 0,
    actionInFlight = false,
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
    const family = /^(Qwen4|Mistral 5|LFM3|Gemma 4)\b/i.exec(modelLabel)?.[1];
    shortLabelEl.hidden = !family;
    shortLabelEl.textContent = family || "";
    modelBtn.title = fullModelId || modelLabel;
    modelBtn.dataset.modelId = fullModelId;
    modelBtn.setAttribute("aria-label", managementAvailable ? `Model: ${modelLabel}` : modelLabel);
    modelBtn.disabled = !managementAvailable || connection === "key";
    if (managementAvailable) modelChevron.removeAttribute("hidden");
    else modelChevron.setAttribute("hidden", "");

    effortControl.update({
      available: availableEfforts,
      value: activeEffort,
      serverDefault: serverDefaultEffort,
      disabled: isStreaming || Boolean(concealed) || connection === "key",
    });

    const openaiTools = Array.isArray(toolsInfo?.openai_tools) ? toolsInfo.openai_tools : [];
    const availConn = Array.isArray(availableConnectors)
      ? availableConnectors
      : (toolsAvailable && openaiTools.length > 0 ? ["web"] : []);
    const hasTools = Boolean(availConn.length > 0 && connection !== "key");
    webToggleBtn.hidden = !hasTools;
    toolsPopover.el.hidden = !hasTools;
    const multi = hasTools && (availConn.length > 1 || availConn[0] !== "web");
    if (multiConnectorMode !== multi) {
      multiConnectorMode = multi;
      webToggleIconHost.replaceChildren(icon(multi ? "tools" : "globe", "icon--sm"));
    }
    webToggleBtn.disabled = Boolean(isStreaming || concealed || actionInFlight);
    if (!multi || webToggleBtn.disabled) toolsPopover.close({ silent: true, immediate: true });

    if (!multiConnectorMode) {
      webToggleBtn.removeAttribute("aria-haspopup");
      webToggleBtn.removeAttribute("aria-expanded");
      webToggleBtn.removeAttribute("aria-controls");
    } else {
      webToggleBtn.setAttribute("aria-haspopup", "dialog");
      webToggleBtn.setAttribute("aria-controls", "composerToolsPopover");
      webToggleBtn.setAttribute("aria-expanded", String(toolsPopover.isOpen()));
    }

    if (hasTools) {
      if (!multiConnectorMode) {
        const active = Boolean(toolsEnabled);
        const searchReady = Boolean(toolsInfo?.web_search_ready);
        webToggleLabelEl.textContent = searchReady ? "Search" : "Fetch";
        webToggleBtn.setAttribute("aria-pressed", String(active));
        webToggleBtn.className = `composer-pill composer-pill--toggle${active ? " composer-pill--active" : ""}`;
        const tip = searchReady
          ? (active ? "Web search: On" : "Web search: Off")
          : (active ? "Web fetch: On (search backend unconfigured)" : "Web fetch: Off (search backend unconfigured)");
        webToggleBtn.title = tip;
        webToggleBtn.setAttribute("aria-label", searchReady ? "Web search" : "Web fetch");
      } else {
        const enabledSet = new Set(Array.isArray(enabledConnectors) ? enabledConnectors : []);
        const activeCount = availConn.filter((c) => enabledSet.has(c)).length;
        const active = activeCount > 0;
        webToggleLabelEl.textContent = activeCount > 0 ? `Tools · ${activeCount}` : "Tools";
        webToggleBtn.removeAttribute("aria-pressed");
        webToggleBtn.className = `composer-pill composer-pill--toggle${active ? " composer-pill--active" : ""}`;
        webToggleBtn.title = activeCount > 0 ? `Tools enabled (${activeCount})` : "Tools";
        webToggleBtn.setAttribute("aria-label", "Tools");

        // Preserve focus and the switch transition when only the checked state changes.
        if ([...toolSwitches.keys()].join(",") !== availConn.join(",")) {
          toolSwitches.clear();
          const labels = { web: "Web", mail: "Mail", folders: "Files" };
          const icons = { web: "globe", mail: "mail", folders: "folder" };
          toolsListHost.replaceChildren(
            ...availConn.map((connKey) => {
              const toggle = ToggleField({
                id: `composerTool_${connKey}`,
                label: labels[connKey] || connKey,
                onChange: () => {
                  if (typeof onToggleConnector === "function") onToggleConnector(connKey);
                },
              });
              toolSwitches.set(connKey, toggle);
              const rowLabel = toggle.root.querySelector?.(".field__label");
              if (rowLabel) {
                rowLabel.replaceChildren(icon(icons[connKey] || "link", "icon--sm"), " ", labels[connKey] || connKey);
                rowLabel.className = "field__label tools-menu__label";
              }
              return toggle.root;
            }),
          );
        }
        for (const [key, toggle] of toolSwitches) {
          toggle.setChecked(enabledSet.has(key));
          toggle.setDisabled(webToggleBtn.disabled);
        }
      }
    }

    const nextStreaming = Boolean(isStreaming);
    const streamingChanged = lastStreamingRendered !== null && lastStreamingRendered !== nextStreaming;
    lastStreamingRendered = nextStreaming;

    const attachDisabled = Boolean(concealed) || connection !== "ready" || Boolean(actionInFlight);
    const phonePicker = isTouchPhone();
    attachBtn.disabled = attachDisabled;
    attachBtn.title = phonePicker
      ? "Attach photos"
      : (visionSupported === false ? "Attach text or code file" : "Attach image or file");
    attachBtn.setAttribute(
      "aria-label",
      phonePicker ? "Attach photos" : (visionSupported === false ? "Attach file" : "Attach files"),
    );
    fileInput.setAttribute(
      "accept",
      phonePicker ? IMAGE_ACCEPT_ATTR : (visionSupported === false ? TEXT_ACCEPT_ATTR : ALL_ACCEPT_ATTR),
    );

    const visibleAttachments = concealed ? [] : (Array.isArray(attachments) ? attachments : []);
    renderAttachments(visibleAttachments, { disabled: Boolean(actionInFlight), visionSupported });

    const hasUnsupportedImage =
      visionSupported === false && visibleAttachments.some((a) => a?.kind === "image");

    editing = Number.isInteger(editingTurnIndex) && editingTurnIndex >= 0 && !nextStreaming && !concealed;
    editBarEl.hidden = !editing;
    const rewinds = editing && editingTurnIndex + 1 < turnCount;
    editLabel.textContent = rewinds ? "Editing message · Rewinds chat" : "Editing message";
    sendBtn.title = rewinds ? "Rewind and send" : "Send";
    sendBtn.setAttribute("aria-label", sendBtn.title);
    if (editing) composerEl.dataset.editing = "true";
    else delete composerEl.dataset.editing;

    const showQueued = Boolean(queuedMessage && !concealed);
    queueBarEl.hidden = !showQueued;
    if (showQueued) {
      const qText = String(queuedMessage.prompt || "").replace(/\s+/g, " ").trim();
      const qAtts = Array.isArray(queuedMessage.attachments) ? queuedMessage.attachments.length : 0;
      const snippet = qText.length > 58 ? `${qText.slice(0, 57).trimEnd()}…` : qText;
      queueTextEl.textContent = snippet
        ? `Queued: "${snippet}"${qAtts ? ` (+${qAtts})` : ""}`
        : `Queued: ${qAtts} ${qAtts === 1 ? "attachment" : "attachments"}`;
    }

    const hasSubmittable = Boolean(input.value.trim()) || visibleAttachments.length > 0;
    editQueueBtn.disabled = hasSubmittable || readingAttachments || Boolean(actionInFlight) || editing;
    queueBtn.hidden = !nextStreaming || !hasSubmittable || Boolean(concealed) || connection !== "ready";
    queueBtn.disabled = Boolean(actionInFlight || queuedMessage || readingAttachments) || hasUnsupportedImage;
    if (queueBtn.hidden) delete composerEl.dataset.queueing;
    else composerEl.dataset.queueing = "true";

    sendBtn.hidden = nextStreaming;
    stopBtn.hidden = !nextStreaming;
    sendBtn.disabled =
      nextStreaming ||
      readingAttachments ||
      connection !== "ready" ||
      Boolean(actionInFlight) ||
      !hasSubmittable ||
      hasUnsupportedImage;
    input.readOnly = Boolean(concealed);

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

  function setDragOver(active) {
    if (active) composerEl.dataset.dragover = "true";
    else delete composerEl.dataset.dragover;
  }

  function setReducedMotion(reduced) {
    if (reduced) {
      cancelHaloAnim();
      if (typeof readReplyMotion.finish === "function") readReplyMotion.finish();
      else readReplyMotion.cancel();
      if (typeof sendMotion.finish === "function") sendMotion.finish();
      else sendMotion.cancel();
      if (typeof stopMotion.finish === "function") stopMotion.finish();
      else stopMotion.cancel();
    } else {
      syncHalo(true);
    }
  }

  function destroy() {
    composerEl.removeEventListener("focusin", onFocusIn);
    composerEl.removeEventListener("focusout", onFocusOut);
    composerEl.removeEventListener("keydown", onComposerKeydown);
    cancelHaloAnim();
    effortControl.destroy();
    toolsPopover.destroy();
    readReplyMotion.destroy();
    sendMotion.destroy();
    stopMotion.destroy();
  }

  return {
    form,
    composerEl,
    editBarEl,
    cancelEditBtn,
    queueBarEl,
    queueBtn,
    editQueueBtn,
    clearQueueBtn,
    attachmentsEl,
    attachBtn,
    fileInput,
    input,
    modelBtn,
    effortControl,
    effortPanel: effortControl.panel,
    toolsPopover,
    webToggleBtn,
    sendBtn,
    stopBtn,
    readReplyBtn,
    getValue: () => input.value,
    setValue(text) {
      input.value = text || "";
      if (typeof onProgrammaticValue === "function") onProgrammaticValue();
    },
    setDragOver,
    focus({ moveCursorToEnd = false } = {}) {
      input.focus({ preventScroll: true });
      if (moveCursorToEnd && typeof input.setSelectionRange === "function") {
        const len = input.value.length;
        try {
          input.setSelectionRange(len, len);
        } catch {
          // Ignore on stub inputs.
        }
      }
    },
    closePopovers() {
      effortControl.close({ silent: true, immediate: true });
      toolsPopover.close({ silent: true, immediate: true });
    },
    hasOpenPopover: () => effortControl.isOpen() || toolsPopover.isOpen(),
    setReducedMotion,
    renderIssue,
    renderControls,
    destroy,
  };
}
