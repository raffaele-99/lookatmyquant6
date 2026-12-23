import { h } from "../lib/dom.js";
import { renderReply } from "../lib/markdown.js";
import { Button } from "../primitives/index.js";

export function describeTurn(turn) {
  switch (turn.state) {
    case "waiting":
      return turn.reasoning ? "Preparing the reply…" : "Waiting for the model…";
    case "limit": {
      const opening = turn.answer.trim() ? "Partial reply. " : "The model reached a limit before replying. ";
      return opening + (turn.contextLimit
        ? "The chat filled the context. Shorten your message or start fresh."
        : "Increase Max tokens or lower Reasoning, then send again.");
    }
    case "stopped":
      return "Reply stopped. Send again to retry.";
    case "reloaded":
      return "Page reloaded before the reply finished. Send again to retry.";
    case "empty":
      return "The model sent no reply. Send again to retry.";
    case "interrupted":
      return turn.error || "Connection ended before the reply finished. Send again to retry.";
    default:
      return "";
  }
}

export function createChatView(logEl, { onStartFreshWithDraft, onOpenBudget }) {
  const emptyEl = h("div", { id: "empty", className: "column chat-empty-wrap", hidden: true });
  const msgsEl = h("div", { id: "msgs", className: "column chat-messages" });
  logEl.replaceChildren(emptyEl, msgsEl);

  let latestReplyEl = null;

  function updateScroll(change) {
    const follow = logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop < 32;
    change();
    if (follow) logEl.scrollTop = logEl.scrollHeight;
  }

  function paintProgress(turn, view) {
    view.think.hidden = !turn.reasoning;
    view.reasoning.textContent = turn.reasoning;
    view.reply.classList.toggle("streaming", turn.state === "waiting");
    view.body.hidden = !turn.answer;
    view.body.textContent = turn.answer;
    view.notice.hidden = Boolean(turn.answer);
    view.notice.textContent = describeTurn(turn);
    view.stats.hidden = true;
  }

  function paintSettled(turn, view, hasCompleteTurns) {
    paintProgress(turn, view);
    if (turn.answer) {
      renderReply(view.body, turn.answer);
      latestReplyEl = view.reply;
    }
    const note = describeTurn(turn);
    view.notice.replaceChildren();
    view.notice.hidden = !note;
    if (note) {
      view.notice.append(note);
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
      }
      if (actions.length) {
        view.notice.append(h("div", { className: "notice-actions" }, actions));
      }
      view.notice.append(h("div", null, "Later replies use only finished turns."));
    }
    view.reply.classList.toggle("partial", Boolean(note && turn.answer.trim()));
    view.reply.classList.toggle("error", turn.state === "interrupted" || turn.state === "empty");
    view.statsValue.textContent = turn.usage || "";
    view.stats.hidden = !turn.usage;
  }

  function appendTurn(turn, hasCompleteTurns) {
    const prompt = h("article", { className: "msg user", "aria-label": "You" }, turn.prompt);
    const reasoning = h("div", { className: "reasoning-text" });
    const think = h("details", { className: "think" }, h("summary", null, "Reasoning"), reasoning);
    const body = h("div", { className: "body" });
    const notice = h("div", { className: "notice" });
    const statsValue = h("div", { className: "stats-value" });
    const stats = h("details", { className: "stats" }, h("summary", null, "Usage"), statsValue);
    const reply = h("article", { className: "msg assistant", "aria-label": "Assistant", tabIndex: -1 }, think, body, notice, stats);

    msgsEl.append(prompt, reply);
    const view = { prompt, reply, think, reasoning, body, notice, stats, statsValue };
    if (turn.state === "waiting") paintProgress(turn, view);
    else paintSettled(turn, view, hasCompleteTurns);
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
    return view;
  }

  function renderAll(turns, { connection }) {
    msgsEl.replaceChildren();
    latestReplyEl = null;
    const hasComplete = turns.some((t) => t.state === "complete");
    for (const turn of turns) appendTurn(turn, hasComplete);
    emptyEl.hidden = connection !== "ready" || turns.length !== 0;
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
  }

  function syncEmpty({ connection, turnCount }) {
    emptyEl.hidden = connection !== "ready" || turnCount !== 0;
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
  }

  function scrollToBottom() {
    logEl.scrollTop = logEl.scrollHeight;
  }

  function scrollToLatestReply() {
    if (!latestReplyEl) return;
    latestReplyEl.scrollIntoView({ block: "start" });
    latestReplyEl.focus({ preventScroll: true });
  }

  return {
    logEl,
    msgsEl,
    updateScroll,
    appendTurn,
    paintProgress,
    paintSettled,
    renderAll,
    syncEmpty,
    scrollToBottom,
    scrollToLatestReply,
    hasLatestReply: () => latestReplyEl !== null,
    clearLatestReply() {
      latestReplyEl = null;
    },
  };
}
