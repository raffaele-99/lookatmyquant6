import { h } from "../lib/dom.js";
import { fmtBytes, fmtPhase, shortModelName } from "../lib/format.js";
import { Button, MeterBar } from "../primitives/index.js";

export function createAuthGate(rootEl, {
  canSendKey,
  initialKey,
  onKeyInput,
  onReconnect,
  onOpenModels,
}) {
  const messageEl = h("p", { id: "gateMessage", className: "gate-message" }, "Connecting…");
  const progressHost = h("div", { hidden: true });

  const keyInput = h("input", {
    id: "key",
    type: "password",
    className: "field__control",
    autocomplete: "off",
    spellcheck: "false",
    value: initialKey || "",
    onInput: (e) => onKeyInput(e.target.value),
    onKeydown: (e) => {
      if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        onReconnect();
      }
    },
  });

  const keyLabel = h(
    "label",
    { id: "keyLabel", for: "key", className: "field gate-key-field", hidden: true },
    h("span", { className: "field__label" }, "API key"),
    keyInput,
  );

  const reconnectBtn = Button({
    id: "reconnect",
    label: "Reconnect",
    variant: "primary",
    hidden: true,
    onClick: onReconnect,
  });

  const chooseModelBtn = Button({
    id: "gateChooseModel",
    label: "Choose model",
    iconName: "models",
    variant: "primary",
    hidden: true,
    onClick: onOpenModels,
  });

  const controls = h("div", { className: "gate-controls" }, keyLabel, reconnectBtn, chooseModelBtn);
  const card = h("div", { className: "column gate-card" }, messageEl, progressHost, controls);
  rootEl.replaceChildren(card);

  function render(state) {
    const { connection, gateMessage, showKeyInput, status, managementAvailable } = state;

    if (connection === "ready" || (connection === "unloaded" && managementAvailable)) {
      rootEl.hidden = true;
      return;
    }

    rootEl.hidden = false;
    messageEl.textContent = gateMessage || "Connecting…";

    const isErrorTone = connection === "offline" || connection === "error" || (connection === "key" && gateMessage.includes("rejected"));
    const isWarnTone = connection === "model-changed" || connection === "loading";
    card.className = `column gate-card${isErrorTone ? " gate-card--danger" : isWarnTone ? " gate-card--warn" : ""}`;

    const showKey = Boolean(showKeyInput && canSendKey);
    keyLabel.hidden = !showKey;

    const dl = status?.download;
    if (connection === "loading" && dl?.active) {
      progressHost.hidden = false;
      const total = dl.total_bytes || 0;
      const completed = dl.completed_bytes || 0;
      const target = status?.target_model ? shortModelName(status.target_model) : "Model";
      progressHost.replaceChildren(
        MeterBar({
          label: `${fmtPhase(status.phase, dl)} · ${target}`,
          valueText: total > 0 ? `${fmtBytes(completed)} / ${fmtBytes(total)}` : fmtBytes(completed),
          max: total > 0 ? total : Math.max(completed, 1),
          segments: [{ value: completed, tone: "accent" }],
          note: dl.current_file || "",
        }),
      );
    } else {
      progressHost.hidden = true;
      progressHost.replaceChildren();
    }

    const showChoose = managementAvailable && (connection === "unloaded" || connection === "error");
    chooseModelBtn.hidden = !showChoose;

    const hideReconnect =
      connection === "unloaded" ||
      connection === "loading" ||
      (connection === "key" && !canSendKey) ||
      (connection === "checking" && reconnectBtn.hidden);
    reconnectBtn.hidden = hideReconnect;
    reconnectBtn.setAttribute("aria-disabled", String(connection === "checking"));
    if (connection !== "checking") {
      reconnectBtn.textContent = showKey ? "Connect" : "Reconnect";
    }
  }

  return {
    render,
    keyInput,
    reconnectBtn,
    getKeyValue: () => (canSendKey ? keyInput.value.trim() : ""),
    setKeyValue(val) {
      keyInput.value = val || "";
    },
    isGateFocused: () => [keyInput, reconnectBtn].includes(document.activeElement),
  };
}
