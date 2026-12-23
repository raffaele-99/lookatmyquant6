import { createActivityLight, h, icon, prismMark } from "../lib/dom.js";
import { renderReply } from "../lib/markdown.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import {
  Button,
  ToolDisclosure,
  destroyToolDisclosure,
  updateToolDisclosure,
} from "../primitives/index.js";

const SCROLL_SHOW_THRESHOLD = 48;
const SCROLL_HIDE_THRESHOLD = 32;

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

export function createChatView(logEl, { onStartFreshWithDraft, onOpenBudget, onScrollStateChange = null }) {
  const emptyEl = h(
    "div",
    { id: "empty", className: "column chat-empty-wrap", hidden: true },
    prismMark("empty-prism"),
  );
  const msgsEl = h("div", { id: "msgs", className: "column chat-messages" });
  const tailEl = h("div", { className: "chat-tail", "aria-hidden": "true" });
  logEl.replaceChildren(emptyEl, msgsEl, tailEl);

  let latestReplyEl = null;
  let scrolledUp = false;
  const activeViews = new Set();

  function destroyTurnView(view) {
    if (!view) return;
    activeViews.delete(view);
    view.thinkLight?.destroy();
    view.turnLight?.destroy();
    if (view.toolChips) {
      for (const chip of view.toolChips.values()) {
        destroyToolDisclosure(chip);
      }
      view.toolChips.clear();
    }
  }

  function destroyAllTurnViews() {
    for (const view of [...activeViews]) {
      destroyTurnView(view);
    }
    activeViews.clear();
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

  logEl.addEventListener("scroll", syncScrollState, { passive: true });
  window.addEventListener("resize", syncScrollState, { passive: true });

  function updateScroll(change) {
    const follow = logEl.scrollHeight - logEl.clientHeight - logEl.scrollTop < SCROLL_HIDE_THRESHOLD;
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
        destroyToolDisclosure(chip);
        chip.remove();
        view.toolChips.delete(key);
      }
    }
    view.tools.hidden = count === 0;
  }

  function paintProgress(turn, view) {
    const reduced = prefersReducedMotion();
    const isWaiting = turn.state === "waiting";
    const runningTools = hasRunningTool(turn);
    const hasReasoning = Boolean(turn.reasoning);
    const hasAnswer = Boolean(turn.answer);

    view.think.hidden = !hasReasoning;
    view.reasoning.textContent = turn.reasoning || "";

    const activeThinking = isWaiting && hasReasoning && !hasAnswer && !runningTools;
    if (activeThinking) {
      view.think.dataset.thinking = "true";
    } else {
      delete view.think.dataset.thinking;
    }
    view.thinkLight.el.hidden = !activeThinking;
    view.thinkLight.setActive(activeThinking, { reducedMotion: reduced });

    syncTools(turn, view);
    view.reply.classList.toggle("streaming", isWaiting);
    view.body.hidden = !hasAnswer;
    view.body.textContent = turn.answer || "";
    if (hasAnswer) {
      latestReplyEl = view.reply;
    }

    const showWaitingIndicator = isWaiting && !hasAnswer && !runningTools && !activeThinking;
    view.activity.hidden = !showWaitingIndicator;
    view.turnLight.setActive(showWaitingIndicator, { reducedMotion: reduced });
    view.activityText.textContent = showWaitingIndicator ? "Waiting…" : "";

    view.notice.hidden = true;
    view.notice.textContent = "";
    view.stats.hidden = true;
  }

  function paintSettled(turn, view, hasCompleteTurns) {
    paintProgress(turn, view);
    delete view.think.dataset.thinking;
    view.thinkLight.el.hidden = true;
    view.thinkLight.setActive(false);
    view.activity.hidden = true;
    view.turnLight.setActive(false);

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
    view.reply.classList.toggle(
      "error",
      turn.state === "interrupted" || turn.state === "error" || turn.state === "empty",
    );
    view.statsValue.textContent = turn.usage || "";
    view.stats.hidden = !turn.usage;
    syncScrollState();
  }

  function appendTurn(turn, hasCompleteTurns) {
    const prompt = h("article", { className: "msg user", "aria-label": "You" }, turn.prompt);
    const reasoning = h("div", { className: "reasoning-text" });
    const thinkLight = createActivityLight({ className: "think-light", period: 2000 });
    thinkLight.el.hidden = true;
    const think = h(
      "details",
      { className: "think" },
      h("summary", null, thinkLight.el, "Reasoning", icon("chevron", "icon--sm disclosure__chevron")),
      reasoning,
    );
    const tools = h("div", { className: "tool-list", hidden: true });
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
    const reply = h(
      "article",
      { className: "msg assistant", "aria-label": "Assistant", tabIndex: -1 },
      think,
      tools,
      body,
      activity,
      notice,
      stats,
    );

    msgsEl.append(prompt, reply);
    const view = {
      prompt,
      reply,
      think,
      thinkLight,
      reasoning,
      tools,
      toolChips: new Map(),
      body,
      activity,
      turnLight,
      activityText,
      notice,
      stats,
      statsValue,
    };
    activeViews.add(view);
    if (turn.state === "waiting") paintProgress(turn, view);
    else paintSettled(turn, view, hasCompleteTurns);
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
    const hasComplete = turns.some((t) => t.state === "complete");
    let lastView = null;
    for (const turn of turns) {
      lastView = appendTurn(turn, hasComplete);
    }
    syncEmpty({ connection, turnCount: turns.length });
    syncScrollState();
    return lastView;
  }

  function removeTurnView(view) {
    if (!view) return;
    destroyTurnView(view);
    view.prompt?.remove();
    view.reply?.remove();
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
    for (const view of activeViews) {
      view.thinkLight?.setActive(!view.thinkLight.el.hidden, { reducedMotion: reduced });
      view.turnLight?.setActive(!view.activity.hidden, { reducedMotion: reduced });
      if (view.toolChips) {
        for (const chip of view.toolChips.values()) {
          chip._toolState?.light?.setActive(chip.className.includes("tool-chip--running"), {
            reducedMotion: reduced,
          });
        }
      }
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
    removeTurnView,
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
    destroy() {
      destroyAllTurnViews();
      logEl.removeEventListener("scroll", syncScrollState);
      window.removeEventListener("resize", syncScrollState);
    },
  };
}
