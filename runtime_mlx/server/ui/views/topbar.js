import { h } from "../lib/dom.js";
import {
  bytesToGB,
  fmtBytes,
  fmtPhase,
  fmtTps,
  isTransitionPhase,
  memoryTone,
  shortModelName,
  swapTone,
} from "../lib/format.js";
import { Badge, Button, MeterBar, StatusDot } from "../primitives/index.js";

function statusToneFor(connection, status) {
  const phase = status?.phase;
  if (connection === "offline" || connection === "key" || phase === "error") return "danger";
  if (connection === "checking" || connection === "loading" || isTransitionPhase(phase)) return "warn";
  if (connection === "unloaded" || phase === "unloaded") return "neutral";
  if (connection === "model-changed") return "warn";
  if (connection === "ready") return "ok";
  return "neutral";
}

export function createTopbar(rootEl, {
  onOpenModels,
  onOpenMemory,
  onOpenSettings,
  onNewChat,
  onUndo,
}) {
  const modelPill = h("button", {
    id: "modelPill",
    type: "button",
    className: "pill-trigger pill-trigger--model",
    title: "Manage models",
    onClick: onOpenModels,
  });

  const memoryPill = h("button", {
    id: "memoryPill",
    type: "button",
    className: "pill-trigger pill-trigger--memory",
    title: "Inspect system memory and swap",
    hidden: true,
    onClick: onOpenMemory,
  });

  const undoBtn = Button({
    id: "undo",
    label: "Undo",
    iconName: "undo",
    variant: "ghost",
    size: "sm",
    hidden: true,
    onClick: onUndo,
  });

  const modelsBtn = Button({
    id: "openModels",
    label: "Models",
    iconName: "models",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Models",
    onClick: onOpenModels,
  });

  const settingsBtn = Button({
    id: "openSettings",
    label: "Settings",
    iconName: "settings",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Settings",
    onClick: onOpenSettings,
  });

  const clearBtn = Button({
    id: "clear",
    label: "New chat",
    iconName: "compose",
    variant: "ghost",
    size: "sm",
    ariaLabel: "New chat",
    hideLabelXs: true,
    onClick: onNewChat,
  });

  rootEl.replaceChildren(
    h(
      "div",
      { className: "topbar__brand" },
      h("h1", { className: "topbar__title" }, "lamq6"),
    ),
    h("div", { className: "topbar__telemetry" }, modelPill, memoryPill),
    h("div", { className: "topbar__actions" }, undoBtn, modelsBtn, settingsBtn, clearBtn),
  );

  function render(state) {
    const { connection, status, identity, canUndo, isStreaming, concealed, managementAvailable } = state;
    const phase = status?.phase;
    const dotTone = statusToneFor(connection, status);
    const pulse = isTransitionPhase(phase) || connection === "checking" || isStreaming;

    let modelLabel;
    if (isTransitionPhase(phase)) {
      const target = status?.target_model ? ` · ${shortModelName(status.target_model)}` : "";
      modelLabel = `${fmtPhase(phase, status?.download)}${target}`;
    } else if (connection === "unloaded" || phase === "unloaded") {
      modelLabel = "Unloaded";
    } else if (connection === "ready" && (status?.model_id || identity?.model)) {
      const name = shortModelName(status?.model_id || identity?.model, status?.model);
      const tps = fmtTps(status?.last_generation_tps);
      modelLabel = tps ? `${name} · ${tps}` : name;
    } else if (connection === "key") {
      modelLabel = "Auth required";
    } else if (connection === "offline") {
      modelLabel = "Offline";
    } else {
      modelLabel = fmtPhase(phase, status?.download);
    }

    modelPill.replaceChildren(
      StatusDot({ tone: dotTone, pulse }),
      h("span", { className: "pill-trigger__text" }, modelLabel),
    );
    modelPill.hidden = !managementAvailable;

    const sysMem = status?.system_memory;
    const totalBytes = sysMem?.total_bytes || status?.memory?.system_total_bytes || 0;
    if (totalBytes > 0 && sysMem) {
      const usedGb = bytesToGB(sysMem.used_bytes || 0);
      const totalGb = bytesToGB(totalBytes);
      const mTone = memoryTone(sysMem);
      const sTone = swapTone(sysMem);
      const swapBytes = sysMem.swap_used_bytes || 0;

      memoryPill.hidden = false;
      memoryPill.className = `pill-trigger pill-trigger--memory${
        mTone === "danger" ? " pill-trigger--danger" : mTone === "warn" ? " pill-trigger--warn" : ""
      }`;

      const miniBar = MeterBar({
        compact: true,
        max: totalBytes,
        ariaLabel: `System memory ${usedGb.toFixed(1)} of ${totalGb.toFixed(0)} GB`,
        segments: [
          { value: sysMem.app_bytes || 0, tone: "app" },
          { value: sysMem.wired_bytes || 0, tone: "wired" },
          { value: sysMem.compressed_bytes || 0, tone: "compressed" },
        ],
      });

      const parts = [
        h("span", { className: "tabular" }, `${usedGb.toFixed(1)}/${Math.round(totalGb)}G`),
        miniBar,
      ];
      if (swapBytes >= 64 * 1024 * 1024 || sTone === "warn" || sTone === "danger") {
        parts.push(
          Badge({
            label: `Swap ${fmtBytes(swapBytes, 1)}`,
            tone: sTone === "danger" ? "danger" : sTone === "warn" ? "warn" : "neutral",
          }),
        );
      }
      memoryPill.replaceChildren(...parts);
    } else {
      memoryPill.hidden = true;
    }

    modelsBtn.hidden = !managementAvailable;
    undoBtn.hidden = !canUndo || isStreaming || Boolean(concealed);
    clearBtn.disabled = !identity || Boolean(concealed);
  }

  return { render };
}
