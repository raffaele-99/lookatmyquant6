import { brandMark, h } from "../lib/dom.js";
import { bytesToGB, fmtBytes, memoryTone, swapTone } from "../lib/format.js";
import { Badge, Button, MeterBar } from "../primitives/index.js";

export function createTopbar(rootEl, {
  onOpenChats,
  onOpenMemory,
  onOpenSettings,
  onNewChat,
  onUndo,
}) {
  const chatsBtn = Button({
    id: "openChats",
    iconName: "chats",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Chats",
    title: "Chats",
    hidden: true,
    onClick: onOpenChats,
  });

  const memoryPill = h("button", {
    id: "memoryPill",
    type: "button",
    className: "pill-trigger pill-trigger--memory",
    title: "System memory and swap",
    hidden: true,
    onClick: onOpenMemory,
  });

  const undoBtn = Button({
    id: "undo",
    label: "Undo",
    iconName: "undo",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Undo",
    hideLabelXs: true,
    hidden: true,
    onClick: onUndo,
  });

  const settingsBtn = Button({
    id: "openSettings",
    label: "Settings",
    iconName: "settings",
    variant: "ghost",
    size: "sm",
    ariaLabel: "Settings",
    hideLabelXs: true,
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
      chatsBtn,
      brandMark("topbar__mark"),
      h("h1", { className: "topbar__title" }, "lamq6"),
    ),
    h("div", { className: "topbar__telemetry" }, memoryPill),
    h("div", { className: "topbar__actions" }, undoBtn, settingsBtn, clearBtn),
  );

  function render(state) {
    const {
      connection,
      status,
      identity,
      canUndo,
      isStreaming,
      concealed,
      conversationsAvailable,
      activeConversationId,
    } = state;

    chatsBtn.hidden = !conversationsAvailable || connection === "key" || Boolean(concealed);

    const sysMem = status?.system_memory;
    const totalBytes = sysMem?.total_bytes || status?.memory?.system_total_bytes || 0;
    if (totalBytes > 0 && sysMem && connection !== "key") {
      const usedGb = bytesToGB(sysMem.used_bytes || 0);
      const totalGb = bytesToGB(totalBytes);
      const mTone = memoryTone(sysMem);
      const sTone = swapTone(sysMem);
      const swapBytes = sysMem.swap_used_bytes || 0;

      memoryPill.hidden = false;
      memoryPill.className = `pill-trigger pill-trigger--memory${
        mTone === "danger" ? " pill-trigger--danger" : mTone === "warn" ? " pill-trigger--warn" : ""
      }`;

      const showSwap = swapBytes >= 64 * 1024 * 1024 || sTone === "warn" || sTone === "danger";
      const swapDesc = showSwap ? `, swap ${fmtBytes(swapBytes, 1)}` : "";
      memoryPill.setAttribute(
        "aria-label",
        `System memory ${usedGb.toFixed(1)} of ${Math.round(totalGb)} GB${swapDesc}`,
      );

      const miniBar = MeterBar({
        compact: true,
        max: totalBytes,
        ariaLabel: `Memory ${usedGb.toFixed(1)} of ${totalGb.toFixed(0)} GB`,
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
      if (showSwap) {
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

    undoBtn.hidden = !canUndo || isStreaming || Boolean(concealed);
    clearBtn.disabled = (!identity && !activeConversationId) || Boolean(concealed || state.actionInFlight) || connection === "key";
  }

  return { render };
}
