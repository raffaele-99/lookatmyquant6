import { isSafeImageDataUrl } from "../lib/attachments.js";
import { announce, brandMark, copyTextToClipboard, createActivityLight, h, icon } from "../lib/dom.js";
import { fmtBytes } from "../lib/format.js";
import { renderReply } from "../lib/markdown.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import {
  ActivityBlock,
  Button,
  destroyActivityBlock,
  setActivityBlockReducedMotion,
  updateActivityBlock,
} from "../primitives/index.js";

const SCROLL_SHOW_THRESHOLD = 48;
const SCROLL_HIDE_THRESHOLD = 32;
const COPY_FEEDBACK_MS = 1800;
const INLINE_RETRY_STATES = new Set(["interrupted", "error", "cancelled", "stopped", "reloaded", "empty"]);

function hasRunningTool(turn) {
  if (!Array.isArray(turn?.steps)) return false;
  return turn.steps.some((s) => Array.isArray(s.results) && s.results.some((r) => r.status === "running"));
}

export function describeTurn(turn) {
  switch (turn.state) {
    case "waiting":
      if (hasRunningTool(turn)) return "";
      return turn.reasoning || turn.finalReasoning ? "Thinking…" : "Waiting…";
    case "limit":
      if (turn.contextLimit) return "Context limit reached.";
      return turn.answer.trim() ? "Partial reply — token limit reached." : "Token limit reached before reply.";
    case "stopped":
    case "cancelled":
      return "Stopped.";
    case "reloaded":
      return "Page reloaded before the reply finished.";
    case "empty":
      return "No reply returned.";
    case "interrupted":
    case "error":
      return turn.error || "Connection interrupted.";
    default:
      return "";
  }
}

function buildUserAttachments(attachments) {
  if (!Array.isArray(attachments) || !attachments.length) return null;
  const items = [];
  for (const att of attachments) {
    if (!att || typeof att !== "object") continue;
    if (att.kind === "image" && isSafeImageDataUrl(att.data_url)) {
      items.push(h("img", {
        className: "turn-att-img",
        src: att.data_url,
        alt: att.name || "Attached image",
        loading: "lazy",
      }));
    } else if (att.kind === "text") {
      const sizeText = Number.isFinite(att.size_bytes) && att.size_bytes > 0 ? fmtBytes(att.size_bytes, 0) : "";
      items.push(
        h(
          "span",
          { className: "turn-att-file", title: att.name || "File" },
          icon("file", "icon--sm"),
          h("span", { className: "turn-att-file__name" }, att.name || "file.txt"),
          sizeText ? h("span", { className: "turn-att-file__size" }, sizeText) : null,
        ),
      );
    }
  }
  if (!items.length) return null;
  return h("div", { className: "turn-attachments" }, items);
}

export function createChatView(logEl, {
  onStartFreshWithDraft,
  onOpenBudget,
  onEditTurn = null,
  onRetryTurn = null,
  onForkTurn = null,
  onScrollStateChange = null,
}) {
  const emptyEl = h(
    "div",
    { id: "empty", className: "column chat-empty-wrap", hidden: true },
    brandMark("empty-brand"),
  );
  const msgsEl = h("div", { id: "msgs", className: "column chat-messages" });
  const tailEl = h("div", { className: "chat-tail", "aria-hidden": "true" });
  logEl.replaceChildren(emptyEl, msgsEl, tailEl);

  let latestReplyEl = null;
  let scrolledUp = false;
  let actionsDisabled = false;
  let canForkTurns = false;
  let editingTurnIndex = null;
  const views = [];

  function clearCopyTimer(view) {
    if (view?.copyResetTimer !== null && view?.copyResetTimer !== undefined) {
      clearTimeout(view.copyResetTimer);
      view.copyResetTimer = null;
    }
  }

  function destroyTurnView(view) {
    if (!view) return;
    ++view.copyVersion;
    view.clearCodeFeedback?.();
    view.clearCodeFeedback = null;
    view.renderedAnswer = "";
    clearCopyTimer(view);
    view.turnLight?.destroy();
    destroyActivityBlock(view.activityBlock);
  }

  function destroyAllTurnViews() {
    while (views.length) {
      destroyTurnView(views.pop());
    }
  }

  function recomputeLatestReply() {
    latestReplyEl = null;
    for (let i = views.length - 1; i >= 0; i--) {
      const v = views[i];
      if (v?.turn?.answer) {
        latestReplyEl = v.reply;
        break;
      }
    }
  }

  function applyEditingClasses() {
    const active = Number.isInteger(editingTurnIndex) && editingTurnIndex >= 0;
    for (const view of views) {
      const isEditing = active && view.turnIndex === editingTurnIndex;
      const willRewindReply = active && view.turnIndex >= editingTurnIndex;
      const willRewindPrompt = active && view.turnIndex > editingTurnIndex;
      view.userRow.classList.toggle("turn--editing", isEditing);
      view.userRow.classList.toggle("turn--will-rewind", willRewindPrompt);
      view.reply.classList.toggle("turn--will-rewind", willRewindReply);
    }
  }

  function syncViewActionButtons(view) {
    if (!view) return;
    if (view.editBtn) view.editBtn.disabled = actionsDisabled;
    if (view.retryBtn) view.retryBtn.disabled = actionsDisabled;
    if (view.forkBtn) {
      view.forkBtn.disabled = actionsDisabled;
      view.forkBtn.hidden = !canForkTurns;
    }
    if (view.noticeRetryBtn) view.noticeRetryBtn.disabled = actionsDisabled;
    if (view.actions && view.copyBtn && view.retryBtn && view.forkBtn) {
      view.actions.hidden = view.copyBtn.hidden && view.retryBtn.hidden && view.forkBtn.hidden;
    }
    if (view.footer && view.stats && view.actions && view.turn?.state !== "waiting") {
      view.footer.hidden = view.stats.hidden && view.actions.hidden;
    }
  }

  function computeScrolledUp() {
    if (!latestReplyEl) return false;
    const gap = logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop;
    if (!scrolledUp) return gap > SCROLL_SHOW_THRESHOLD;
    return gap >= SCROLL_HIDE_THRESHOLD;
  }

  function syncScrollState() {
    const next = computeScrolledUp();
    if (next !== scrolledUp) {
      scrolledUp = next;
      if (typeof onScrollStateChange === "function") onScrollStateChange(scrolledUp);
    }
  }

  // Lazy previews acquire their height after the conversation has scrolled into place.
  function onAttachmentLoad(event) {
    if (!scrolledUp && event.target.classList?.contains("turn-att-img")) scrollToBottom();
  }

  msgsEl.addEventListener("load", onAttachmentLoad, true);
  logEl.addEventListener("scroll", syncScrollState, { passive: true });
  window.addEventListener("resize", syncScrollState, { passive: true });

  function updateScroll(change) {
    const follow = logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop < SCROLL_HIDE_THRESHOLD;
    change();
    if (follow) logEl.scrollTop = logEl.scrollHeight;
    syncScrollState();
  }

  function resetCopyButton(view) {
    clearCopyTimer(view);
    if (!view?.copyBtn) return;
    view.copyBtn.classList.toggle("turn-action-btn--copied", false);
    view.copyIconHost.replaceChildren(icon("copy", "icon--sm"));
    view.copyLabelEl.textContent = "Copy";
  }

  function syncReplyBody(view, answer) {
    const next = answer || "";
    if (!next) {
      if (view.renderedAnswer !== "" || view.clearCodeFeedback) {
        view.clearCodeFeedback?.();
        view.clearCodeFeedback = null;
        view.body.replaceChildren();
        view.renderedAnswer = "";
      }
      view.body.hidden = true;
      return false;
    }
    view.body.hidden = false;
    if (view.renderedAnswer !== next) {
      view.clearCodeFeedback?.();
      view.clearCodeFeedback = renderReply(view.body, next);
      view.renderedAnswer = next;
    }
    latestReplyEl = view.reply;
    return true;
  }

  function paintProgress(turn, view) {
    view.turn = turn;
    const reduced = prefersReducedMotion();
    const isWaiting = turn.state === "waiting";
    const hasActivity = updateActivityBlock(view.activityBlock, turn, { reducedMotion: reduced });

    view.reply.classList.toggle("streaming", isWaiting);
    if (isWaiting) {
      view.reply.classList.toggle("partial", false);
      view.reply.classList.toggle("error", false);
    }
    const hasAnswer = syncReplyBody(view, turn.answer);

    const showWaitingIndicator = isWaiting && !hasAnswer && !hasActivity;
    view.activity.hidden = !showWaitingIndicator;
    view.turnLight.setActive(showWaitingIndicator, { reducedMotion: reduced });
    view.activityText.textContent = showWaitingIndicator ? "Waiting…" : "";

    view.noticeRetryBtn = null;
    view.notice.hidden = true;
    view.notice.textContent = "";
    view.stats.hidden = true;
    view.footer.hidden = true;
  }

  function paintSettled(turn, view, hasCompleteTurns) {
    paintProgress(turn, view);
    view.activity.hidden = true;
    view.turnLight.setActive(false);

    const note = describeTurn(turn);
    view.notice.replaceChildren();
    view.notice.hidden = !note;
    view.noticeRetryBtn = null;
    if (note) {
      view.notice.append(h("span", { className: "notice__text" }, note));
      const actions = [];
      if (turn.state === "limit") {
        if (turn.contextLimit && hasCompleteTurns) {
          actions.push(Button({
            label: "Start fresh with draft",
            variant: "secondary",
            size: "sm",
            onClick: onStartFreshWithDraft,
          }));
        } else if (!turn.contextLimit) {
          actions.push(Button({
            label: "Adjust generation settings",
            variant: "secondary",
            size: "sm",
            onClick: onOpenBudget,
          }));
        }
      } else if (INLINE_RETRY_STATES.has(turn.state)) {
        const noticeRetryBtn = Button({
          label: "Retry",
          iconName: "refresh",
          variant: "secondary",
          size: "sm",
          disabled: actionsDisabled,
          className: "turn-retry-btn notice__retry",
          ariaLabel: "Retry",
          title: "Retry",
          onClick: () => {
            if (typeof onRetryTurn === "function") onRetryTurn(view.turnIndex);
          },
        });
        view.noticeRetryBtn = noticeRetryBtn;
        actions.push(noticeRetryBtn);
      }
      if (actions.length) {
        view.notice.append(h("div", { className: "notice-actions" }, actions));
      }
    }
    view.reply.classList.toggle("partial", Boolean(note && turn.answer.trim()));
    view.reply.classList.toggle(
      "error",
      turn.state === "interrupted" || turn.state === "error" || turn.state === "empty",
    );

    const hasUsage = Boolean(turn.usage);
    const hasAnswerText = Boolean(turn.answer && turn.answer.trim());
    const showFooterRetry = !view.noticeRetryBtn;
    view.statsValue.textContent = turn.usage || "";
    view.stats.hidden = !hasUsage;
    view.copyBtn.hidden = !hasAnswerText;
    view.retryBtn.hidden = !showFooterRetry;
    view.forkBtn.hidden = !canForkTurns;
    view.actions.hidden = view.copyBtn.hidden && view.retryBtn.hidden && view.forkBtn.hidden;
    view.footer.hidden = view.stats.hidden && view.actions.hidden;
    syncViewActionButtons(view);
    syncScrollState();
  }

  function appendTurn(turn, hasCompleteTurns, turnIndex = views.length) {
    const view = {
      turn,
      turnIndex,
      userRow: null,
      editBtn: null,
      prompt: null,
      reply: null,
      activityBlock: null,
      body: null,
      activity: null,
      turnLight: null,
      activityText: null,
      notice: null,
      noticeRetryBtn: null,
      footer: null,
      actions: null,
      copyBtn: null,
      copyIconHost: null,
      copyLabelEl: null,
      copyResetTimer: null,
      copyVersion: 0,
      clearCodeFeedback: null,
      renderedAnswer: "",
      retryBtn: null,
      forkBtn: null,
      stats: null,
      statsValue: null,
    };

    const editBtn = Button({
      iconName: "edit",
      variant: "ghost",
      size: "sm",
      disabled: actionsDisabled,
      className: "turn-edit-btn",
      ariaLabel: "Edit message",
      title: "Edit message",
      onClick: () => {
        if (typeof onEditTurn === "function") onEditTurn(view.turnIndex);
      },
    });

    const attNodes = buildUserAttachments(turn.attachments);
    const promptChildren = [];
    if (attNodes) promptChildren.push(attNodes);
    if (turn.prompt) promptChildren.push(h("div", { className: "msg__prompt-text" }, turn.prompt));
    const prompt = h(
      "article",
      {
        className: attNodes ? "msg user msg--with-attachments" : "msg user",
        "aria-label": "You",
      },
      promptChildren,
    );

    const userRow = h(
      "div",
      { className: "turn-user", dataset: { turnIndex: String(turnIndex) } },
      editBtn,
      prompt,
    );

    const activityBlock = ActivityBlock();
    const body = h("div", { className: "body" });
    const turnLight = createActivityLight({ period: 1600 });
    const activityText = h("span", { className: "turn-activity__text" });
    const activity = h("div", { className: "turn-activity", hidden: true }, turnLight.el, activityText);
    const notice = h("div", { className: "notice" });

    const statsValue = h("div", { className: "stats-value" });
    const stats = h(
      "details",
      { className: "stats" },
      h("summary", null, "Usage", icon("chevron", "icon--sm disclosure__chevron")),
      statsValue,
    );

    const copyIconHost = h("span", { className: "turn-action-btn__icon", "aria-hidden": "true" }, icon("copy", "icon--sm"));
    const copyLabelEl = h("span", null, "Copy");
    const copyBtn = h(
      "button",
      {
        type: "button",
        className: "btn btn--ghost btn--sm turn-action-btn turn-copy-btn",
        "aria-label": "Copy reply",
        title: "Copy reply",
        onClick: async () => {
          const text = view.turn?.answer || "";
          if (!text.trim()) return;
          const version = ++view.copyVersion;
          const ok = await copyTextToClipboard(text);
          if (version !== view.copyVersion) return;
          clearCopyTimer(view);
          if (ok) {
            copyBtn.classList.toggle("turn-action-btn--copied", true);
            copyIconHost.replaceChildren(icon("check", "icon--sm"));
            copyLabelEl.textContent = "Copied";
            announce("Reply copied.");
          } else {
            copyBtn.classList.toggle("turn-action-btn--copied", false);
            copyIconHost.replaceChildren(icon("copy", "icon--sm"));
            copyLabelEl.textContent = "Copy failed";
            announce("Could not copy reply.");
          }
          view.copyResetTimer = setTimeout(() => {
            view.copyResetTimer = null;
            if (copyBtn.isConnected) resetCopyButton(view);
          }, COPY_FEEDBACK_MS);
        },
      },
      copyIconHost,
      copyLabelEl,
    );

    const retryBtn = h(
      "button",
      {
        type: "button",
        className: "btn btn--ghost btn--sm turn-action-btn turn-retry-btn",
        disabled: actionsDisabled,
        "aria-label": "Retry",
        title: "Retry",
        onClick: () => {
          if (typeof onRetryTurn === "function") onRetryTurn(view.turnIndex);
        },
      },
      icon("refresh", "icon--sm"),
      h("span", null, "Retry"),
    );

    const forkBtn = h(
      "button",
      {
        type: "button",
        className: "btn btn--ghost btn--sm turn-action-btn turn-fork-btn",
        disabled: actionsDisabled,
        hidden: !canForkTurns,
        "aria-label": "Fork chat from here",
        title: "Fork chat from here",
        onClick: () => {
          if (typeof onForkTurn === "function") onForkTurn(view.turnIndex);
        },
      },
      icon("fork", "icon--sm"),
      h("span", null, "Fork"),
    );

    const actions = h("div", { className: "turn-actions" }, copyBtn, retryBtn, forkBtn);
    const footer = h("div", { className: "turn-footer", hidden: true }, stats, actions);

    const reply = h(
      "article",
      {
        className: "msg assistant",
        "aria-label": "Assistant",
        dataset: { turnIndex: String(turnIndex) },
        tabIndex: -1,
      },
      activityBlock,
      body,
      activity,
      notice,
      footer,
    );

    Object.assign(view, {
      userRow,
      editBtn,
      prompt,
      reply,
      activityBlock,
      body,
      activity,
      turnLight,
      activityText,
      notice,
      footer,
      actions,
      copyBtn,
      copyIconHost,
      copyLabelEl,
      retryBtn,
      forkBtn,
      stats,
      statsValue,
    });

    msgsEl.append(userRow, reply);
    views.push(view);
    if (turn.state === "waiting") paintProgress(turn, view);
    else paintSettled(turn, view, hasCompleteTurns);
    if (editingTurnIndex !== null) applyEditingClasses();
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
    return view;
  }

  function syncEmpty({ connection, turnCount }) {
    emptyEl.hidden = connection !== "ready" || turnCount !== 0;
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
  }

  function renderAll(turns, { connection }) {
    destroyAllTurnViews();
    msgsEl.replaceChildren();
    latestReplyEl = null;
    if (editingTurnIndex !== null && editingTurnIndex >= turns.length) {
      editingTurnIndex = null;
    }
    const hasComplete = turns.some((t) => t.state === "complete");
    let lastView = null;
    for (let i = 0; i < turns.length; i++) {
      lastView = appendTurn(turns[i], hasComplete, i);
    }
    syncEmpty({ connection, turnCount: turns.length });
    applyEditingClasses();
    syncScrollState();
    return lastView;
  }

  function truncateFrom(turnIndex) {
    const start = Number.isInteger(turnIndex) && turnIndex >= 0 ? turnIndex : views.length;
    if (start >= views.length) return;
    const removed = views.splice(start);
    for (const view of removed) {
      destroyTurnView(view);
      view.userRow?.remove();
      view.reply?.remove();
    }
    if (editingTurnIndex !== null && editingTurnIndex >= views.length) {
      editingTurnIndex = null;
    }
    recomputeLatestReply();
    applyEditingClasses();
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
    syncScrollState();
  }

  function removeTurnView(view) {
    if (!view) return;
    const idx = views.indexOf(view);
    if (idx >= 0) views.splice(idx, 1);
    destroyTurnView(view);
    if (view.userRow) view.userRow.remove();
    else view.prompt?.remove();
    view.reply?.remove();
    for (let i = 0; i < views.length; i++) {
      views[i].turnIndex = i;
      if (views[i].userRow?.dataset) views[i].userRow.dataset.turnIndex = String(i);
      if (views[i].reply?.dataset) views[i].reply.dataset.turnIndex = String(i);
    }
    recomputeLatestReply();
    applyEditingClasses();
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
    syncScrollState();
  }

  function setEditingTurn(turnIndex) {
    const next = Number.isInteger(turnIndex) && turnIndex >= 0 && turnIndex < views.length
      ? turnIndex
      : null;
    editingTurnIndex = next;
    applyEditingClasses();
  }

  function syncActionState({ disabled = false, canFork = undefined } = {}) {
    const nextDisabled = Boolean(disabled);
    const nextCanFork = canFork === undefined ? canForkTurns : Boolean(canFork);
    if (nextDisabled === actionsDisabled && nextCanFork === canForkTurns) return;
    actionsDisabled = nextDisabled;
    canForkTurns = nextCanFork;
    for (const view of views) {
      syncViewActionButtons(view);
    }
  }

  function scrollToBottom() {
    logEl.scrollTop = logEl.scrollHeight;
    syncScrollState();
  }

  function scrollToLatestReply() {
    if (!latestReplyEl) return;
    const canMeasure = typeof latestReplyEl.getBoundingClientRect === "function" &&
      typeof logEl.getBoundingClientRect === "function";
    if (canMeasure) {
      const replyTop = latestReplyEl.getBoundingClientRect().top;
      const logTop = logEl.getBoundingClientRect().top;
      if (replyTop < logTop + 4) {
        logEl.scrollTop = logEl.scrollHeight;
        latestReplyEl.focus({ preventScroll: true });
        syncScrollState();
        return;
      }
    }
    latestReplyEl.scrollIntoView({ block: "start" });
    latestReplyEl.focus({ preventScroll: true });
    syncScrollState();
  }

  function setReducedMotion(reduced) {
    for (const view of views) {
      view.turnLight?.setActive(!view.activity.hidden, { reducedMotion: reduced });
      setActivityBlockReducedMotion(view.activityBlock, reduced);
    }
  }

  return {
    logEl,
    msgsEl,
    tailEl,
    updateScroll,
    appendTurn,
    paintProgress,
    paintSettled,
    renderAll,
    truncateFrom,
    removeTurnView,
    setEditingTurn,
    syncActionState,
    syncEmpty,
    syncScrollState,
    scrollToBottom,
    scrollToLatestReply,
    setReducedMotion,
    hasLatestReply: () => latestReplyEl !== null,
    isScrolledUp: () => scrolledUp,
    clearLatestReply() {
      latestReplyEl = null;
      syncScrollState();
    },
    suspend() {
      for (const view of views) {
        ++view.copyVersion;
        if (view.copyResetTimer !== null) resetCopyButton(view);
        view.clearCodeFeedback?.();
      }
      setReducedMotion(true);
    },
    destroy() {
      destroyAllTurnViews();
      msgsEl.removeEventListener("load", onAttachmentLoad, true);
      logEl.removeEventListener("scroll", syncScrollState);
      window.removeEventListener("resize", syncScrollState);
    },
  };
}
