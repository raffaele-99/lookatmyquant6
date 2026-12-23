import { h, icon } from "../lib/dom.js";
import { renderReply } from "../lib/markdown.js";
import { Button, ToolDisclosure, updateToolDisclosure } from "../primitives/index.js";

const SCROLL_UP_THRESHOLD = 48;

function hasRunningTool(turn) {
  if (!Array.isArray(turn?.steps)) return false;
  return turn.steps.some((s) => Array.isArray(s.results) && s.results.some((r) => r.status === "running"));
}

export function describeTurn(turn) {
  switch (turn.state) {
    case "waiting":
      if (hasRunningTool(turn)) return "";
      return turn.reasoning ? "Thinking…" : "Waiting…";
    case "limit":
      if (turn.contextLimit) return "Context limit reached.";
      return turn.answer.trim() ? "Partial reply — token limit reached." : "Token limit reached before reply.";
    case "stopped":
      return "Stopped.";
    case "reloaded":
      return "Page reloaded before the reply finished.";
    case "empty":
      return "No reply returned.";
    case "interrupted":
      return turn.error || "Connection interrupted.";
    default:
      return "";
  }
}

export function createChatView(logEl, { onStartFreshWithDraft, onOpenBudget, onScrollStateChange = null }) {
  const emptyEl = h("div", { id: "empty", className: "column chat-empty-wrap", hidden: true });
  const msgsEl = h("div", { id: "msgs", className: "column chat-messages" });
  logEl.replaceChildren(emptyEl, msgsEl);

  let latestReplyEl = null;
  let scrolledUp = false;

  function computeScrolledUp() {
    if (!latestReplyEl) return false;
    return logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop > SCROLL_UP_THRESHOLD;
  }

  function syncScrollState() {
    const next = computeScrolledUp();
    if (next !== scrolledUp) {
      scrolledUp = next;
      if (typeof onScrollStateChange === "function") onScrollStateChange(scrolledUp);
    }
  }

  logEl.addEventListener("scroll", syncScrollState, { passive: true });
  window.addEventListener("resize", syncScrollState, { passive: true });

  function updateScroll(change) {
    const follow = logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop < 32;
    change();
    if (follow) logEl.scrollTop = logEl.scrollHeight;
    syncScrollState();
  }

  function syncTools(turn, view) {
    const steps = Array.isArray(turn.steps) ? turn.steps : [];
    const seen = new Set();
    let count = 0;

    for (let si = 0; si < steps.length; si++) {
      const results = Array.isArray(steps[si]?.results) ? steps[si].results : [];
      for (let ri = 0; ri < results.length; ri++) {
        const res = results[ri];
        const key = `${si}:${res.call_id || ri}`;
        seen.add(key);
        count++;
        const props = {
          name: res.name,
          argumentsText: res.arguments,
          status: res.status || "done",
          ok: res.ok !== false,
          content: res.content || "",
          error: res.error || null,
          details: res.details || null,
        };
        let chip = view.toolChips.get(key);
        if (!chip) {
          chip = ToolDisclosure(props);
          view.toolChips.set(key, chip);
          view.tools.append(chip);
        } else {
          updateToolDisclosure(chip, props);
        }
      }
    }

    for (const [key, chip] of view.toolChips.entries()) {
      if (!seen.has(key)) {
        chip.remove();
        view.toolChips.delete(key);
      }
    }
    view.tools.hidden = count === 0;
  }

  function paintProgress(turn, view) {
    view.think.hidden = !turn.reasoning;
    view.reasoning.textContent = turn.reasoning || "";
    syncTools(turn, view);
    view.reply.classList.toggle("streaming", turn.state === "waiting");
    view.body.hidden = !turn.answer;
    view.body.textContent = turn.answer || "";
    const note = turn.answer ? "" : describeTurn(turn);
    view.notice.hidden = !note;
    view.notice.textContent = note;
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
    }
    view.reply.classList.toggle("partial", Boolean(note && turn.answer.trim()));
    view.reply.classList.toggle("error", turn.state === "interrupted" || turn.state === "empty");
    view.statsValue.textContent = turn.usage || "";
    view.stats.hidden = !turn.usage;
    syncScrollState();
  }

  function appendTurn(turn, hasCompleteTurns) {
    const prompt = h("article", { className: "msg user", "aria-label": "You" }, turn.prompt);
    const reasoning = h("div", { className: "reasoning-text" });
    const think = h(
      "details",
      { className: "think" },
      h("summary", null, "Reasoning", icon("chevron", "icon--sm disclosure__chevron")),
      reasoning,
    );
    const tools = h("div", { className: "tool-list", hidden: true });
    const body = h("div", { className: "body" });
    const notice = h("div", { className: "notice" });
    const statsValue = h("div", { className: "stats-value" });
    const stats = h(
      "details",
      { className: "stats" },
      h("summary", null, "Usage", icon("chevron", "icon--sm disclosure__chevron")),
      statsValue,
    );
    const reply = h(
      "article",
      { className: "msg assistant", "aria-label": "Assistant", tabIndex: -1 },
      think,
      tools,
      body,
      notice,
      stats,
    );

    msgsEl.append(prompt, reply);
    const view = { prompt, reply, think, reasoning, tools, toolChips: new Map(), body, notice, stats, statsValue };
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
    syncScrollState();
  }

  function syncEmpty({ connection, turnCount }) {
    emptyEl.hidden = connection !== "ready" || turnCount !== 0;
    logEl.tabIndex = msgsEl.firstElementChild ? 0 : -1;
  }

  function scrollToBottom() {
    logEl.scrollTop = logEl.scrollHeight;
    syncScrollState();
  }

  function scrollToLatestReply() {
    if (!latestReplyEl) return;
    latestReplyEl.scrollIntoView({ block: "start" });
    latestReplyEl.focus({ preventScroll: true });
    syncScrollState();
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
    isScrolledUp: () => scrolledUp,
    clearLatestReply() {
      latestReplyEl = null;
      syncScrollState();
    },
    destroy() {
      logEl.removeEventListener("scroll", syncScrollState);
      window.removeEventListener("resize", syncScrollState);
    },
  };
}
