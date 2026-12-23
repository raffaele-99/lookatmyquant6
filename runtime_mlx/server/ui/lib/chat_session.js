import { ApiError } from "./api.js";
import { announce } from "./dom.js";
import { buildUsageRecord, formatUsageLine } from "./format.js";
import {
  buildConversationHistory,
  completedTurnState,
  createToolCallAccumulator,
  messagesToTurns,
  readRunEventStream,
  readSSEStream,
  turnsToMessages,
} from "./sse.js";
import {
  CHAT_KEY,
  DRAFT_KEY,
  createDirtyGuard,
  readSessionJSON,
  sameIdentity,
  writeSessionJSON,
} from "./storage.js";
import { describeTurn } from "../views/chat_view.js";

const MAX_TOOL_ROUNDS = 6;
const RECONNECT_DELAYS_MS = [350, 800, 1600, 3000, 5000];

/**
 * Manages chat turns, server-managed resumable agent runs (with SSE replay &
 * automatic reconnect), fallback `/v1/chat/completions` streaming tool loops,
 * undo, sessionStorage fallback, and 401 concealment.
 */
export function createChatController({
  api,
  chatView,
  composer,
  authGate,
  settingsDrawer,
  canSendKey,
  getConnection,
  getGateMessage,
  isAuthSaved,
  isConversationsAvailable,
  isRunsAvailable = () => false,
  ensureConversation = null,
  onRunsUnsupported = null,
  onRunStateChange = null,
  onReloadConversation = null,
  getActiveEffort,
  getActiveTools,
  getToolsEnabled = () => false,
  onSync,
  onRequireKey,
  onConnectionChange,
  onTurnStart,
  onTurnProgress,
  onTurnSettled,
  onConversationCleared,
  onOpenBudget,
}) {
  const dirtyGuard = createDirtyGuard();
  let savedChat = readSessionJSON(CHAT_KEY);
  let savedDraft = readSessionJSON(DRAFT_KEY);

  let turns = [];
  let activeReply = null;
  let undoState = null;
  let sendIssue = null;
  let identity = null;
  let modelContext = null;
  let concealed = null;
  let reconnectForModel = false;
  let draftEdited = false;

  function sync() {
    onSync({
      identity,
      modelContext,
      isStreaming: activeReply !== null,
      canUndo: undoState !== null,
      concealed: concealed !== null,
      turnCount: turns.length,
      hasDraft: Boolean(composer.getValue().trim()),
    });
  }

  function saveChat() {
    if (!identity) return;
    if (isConversationsAvailable()) {
      dirtyGuard.setChatDirty(false);
      return;
    }
    const settled = activeReply ? turns.slice(0, -1) : turns;
    const pending = activeReply ? activeReply.draft : null;
    const ok = writeSessionJSON(CHAT_KEY, { identity, turns: settled, pending, undo: undoState, issue: sendIssue });
    dirtyGuard.setChatDirty(!(ok && isAuthSaved()) && Boolean(turns.length || undoState || sendIssue));
  }

  function saveDraft() {
    const text = concealed?.draft ?? composer.getValue();
    const ok = (identity || !savedDraft?.identity) &&
      writeSessionJSON(DRAFT_KEY, { identity, text, reconnectForModel });
    dirtyGuard.setDraftDirty(!(ok && isAuthSaved()) && Boolean(text));
  }

  function setIssue(next) {
    sendIssue = next;
    composer.renderIssue(sendIssue, {
      concealed,
      hasCompleteTurns: turns.some((t) => t.state === "complete"),
    });
  }

  function clearReconnectTimer(reply) {
    if (reply && reply.reconnectTimer !== null && reply.reconnectTimer !== undefined) {
      clearTimeout(reply.reconnectTimer);
      reply.reconnectTimer = null;
    }
  }

  /**
   * Detach local SSE reader & timers WITHOUT cancelling a server-managed run.
   * Used on pagehide, switching conversations, and 401 concealment.
   */
  function detachActiveStream() {
    const old = activeReply;
    activeReply = null;
    if (old) {
      old.detached = true;
      clearReconnectTimer(old);
      cancelAnimationFrame(old.frame);
      if (old.abort) old.abort.abort();
    }
  }

  function abortActive() {
    detachActiveStream();
  }

  function concealIfAuthenticated() {
    detachActiveStream();
    if (identity?.auth && !concealed) {
      concealed = { draft: composer.getValue(), scroll: chatView.logEl.scrollTop };
      chatView.msgsEl.replaceChildren();
      chatView.clearLatestReply();
      composer.setValue("");
      setIssue(sendIssue);
    }
    sync();
  }

  function restoreSaved() {
    const draftIdentity = savedDraft?.identity;
    const migrateDraft = savedDraft?.reconnectForModel && draftIdentity?.auth === identity.auth;
    if (!draftEdited && (!draftIdentity || sameIdentity(draftIdentity, identity) || migrateDraft)) {
      composer.setValue(savedDraft?.text || "");
    }
    if (!isConversationsAvailable() && sameIdentity(savedChat?.identity, identity)) {
      turns = Array.isArray(savedChat.turns) ? savedChat.turns : [];
      undoState = draftEdited ? null : (savedChat.undo || null);
      sendIssue = draftEdited ? null : (savedChat.issue || null);
      if (savedChat.pending) {
        turns.push({
          prompt: savedChat.pending.trim(),
          answer: "",
          reasoning: "",
          finalReasoning: "",
          steps: [],
          state: "reloaded",
        });
        if (!draftEdited) composer.setValue(savedChat.pending);
      }
      chatView.renderAll(turns, { connection: getConnection() });
      chatView.scrollToBottom();
      setIssue(sendIssue);
    }
    savedChat = null;
    savedDraft = null;
    sync();
  }

  function adoptModel(model, authScope, { keepDraftOnSwitch = false, keepConversationOnSwitch = false } = {}) {
    const prior = identity;
    identity = { model: model.id, auth: authScope || "" };
    modelContext = Number.isSafeInteger(model.context_length) && model.context_length > 0
      ? model.context_length
      : null;

    if (prior && !sameIdentity(prior, identity)) {
      const sameAuth = prior.auth === identity.auth;
      if (sameAuth && keepConversationOnSwitch) {
        if (concealed) {
          const { draft, scroll } = concealed;
          concealed = null;
          composer.setValue(draft);
          chatView.renderAll(turns, { connection: "ready" });
          setIssue(sendIssue);
          chatView.logEl.scrollTop = scroll;
        }
      } else {
        const keepDraft = (reconnectForModel || keepDraftOnSwitch) && sameAuth;
        const draft = keepDraft ? (concealed?.draft ?? composer.getValue()) : "";
        concealed = null;
        turns = [];
        undoState = null;
        composer.setValue(draft);
        setIssue(null);
        chatView.renderAll(turns, { connection: "ready" });
      }
    } else if (concealed) {
      const { draft, scroll } = concealed;
      concealed = null;
      composer.setValue(draft);
      chatView.renderAll(turns, { connection: "ready" });
      setIssue(sendIssue);
      chatView.logEl.scrollTop = scroll;
    }

    reconnectForModel = false;
    if (!prior) restoreSaved();
    sync();
    saveChat();
    saveDraft();
  }

  function mapRunSteps(rawSteps) {
    if (!Array.isArray(rawSteps)) return [];
    return rawSteps.map((s) => ({
      content: typeof s.content === "string" ? s.content : "",
      reasoning: typeof s.reasoning === "string" ? s.reasoning : "",
      tool_calls: Array.isArray(s.tool_calls) ? s.tool_calls : [],
      results: Array.isArray(s.results)
        ? s.results.map((r) => ({
          call_id: r.call_id || "",
          name: r.name || "tool",
          arguments: typeof r.arguments === "string" ? r.arguments : JSON.stringify(r.arguments || {}),
          status: r.status === "running" ? "running" : "done",
          ok: r.ok !== false,
          content: typeof r.content === "string" ? r.content : "",
          error: typeof r.error === "string" ? r.error : null,
          details: r.details && typeof r.details === "object" ? r.details : null,
        }))
        : [],
    }));
  }

  function applyRunSnapshot(reply, snap) {
    if (!snap || typeof snap !== "object") return;
    if (typeof snap.prompt === "string" && snap.prompt && !reply.turn.prompt) {
      reply.turn.prompt = snap.prompt;
    }
    if (typeof snap.reasoning === "string") reply.turn.reasoning = snap.reasoning;
    if (typeof snap.final_reasoning === "string") reply.turn.finalReasoning = snap.final_reasoning;
    if (typeof snap.answer === "string") reply.turn.answer = snap.answer;
    if (Array.isArray(snap.steps)) reply.turn.steps = mapRunSteps(snap.steps);
    if (snap.usage && typeof snap.usage === "object") {
      reply.usage = snap.usage;
      reply.turn.usageRaw = snap.usage;
      reply.turn.usage = formatUsageLine(snap.usage);
    }
    const round = Number.isInteger(snap.round) ? snap.round : 0;
    reply.currentRound = round;
    if (reply.turn.reasoning) reply.lastReasoningRound = round;
    if (reply.turn.answer) reply.lastContentRound = round;
    if (Number.isInteger(snap.seq) && snap.seq > reply.lastSeq) {
      reply.lastSeq = snap.seq;
    }
  }

  function terminalStateFromRun(status, finishReason, answer) {
    if (status === "cancelled" || finishReason === "cancelled") return "cancelled";
    if (status === "error" || finishReason === "error") return "error";
    if (status === "length" || finishReason === "length") return "limit";
    return String(answer || "").trim() ? "complete" : "empty";
  }

  function loadConversation(conversation, { connection = null, preserveScrollTop = null } = {}) {
    detachActiveStream();
    concealed = null;
    turns = messagesToTurns(conversation?.messages || []);
    undoState = null;
    setIssue(null);
    chatView.renderAll(turns, { connection: connection || getConnection() });
    if (Number.isFinite(preserveScrollTop)) {
      chatView.logEl.scrollTop = preserveScrollTop;
      if (typeof chatView.syncScrollState === "function") chatView.syncScrollState();
    } else {
      chatView.scrollToBottom();
    }
    sync();
  }

  function attachActiveRun(conversation, activeRun, { connection = null, preserveScrollTop = null } = {}) {
    if (!activeRun || activeRun.status !== "running") {
      loadConversation(conversation, { connection, preserveScrollTop });
      return;
    }
    detachActiveStream();
    concealed = null;
    turns = messagesToTurns(conversation?.messages || [], { preserveActiveWaiting: true });
    undoState = null;
    setIssue(null);

    let liveTurn = turns.length ? turns[turns.length - 1] : null;
    if (!liveTurn || liveTurn.state !== "waiting") {
      liveTurn = {
        prompt: activeRun.prompt || "",
        answer: "",
        reasoning: "",
        finalReasoning: "",
        steps: [],
        state: "waiting",
        error: "",
        usage: "",
        usageRaw: null,
      };
      turns.push(liveTurn);
    }

    const reply = {
      serverManaged: true,
      runId: activeRun.run_id,
      conversationId: activeRun.conversation_id || conversation?.id || null,
      lastSeq: Number.isInteger(activeRun.seq) ? activeRun.seq : 0,
      currentRound: 0,
      lastReasoningRound: null,
      lastContentRound: -1,
      roundReasoning: "",
      cancelRequested: false,
      detached: false,
      streamActive: false,
      reconnectAttempts: 0,
      reconnectTimer: null,
      abort: new AbortController(),
      turn: liveTurn,
      view: null,
      draft: liveTurn.prompt || "",
      started: performance.now(),
      first: null,
      last: null,
      frame: 0,
      usage: activeRun.usage || null,
    };

    applyRunSnapshot(reply, activeRun);
    const lastView = chatView.renderAll(turns, { connection: connection || getConnection() });
    reply.view = lastView;
    if (Number.isFinite(preserveScrollTop)) {
      chatView.logEl.scrollTop = preserveScrollTop;
      if (typeof chatView.syncScrollState === "function") chatView.syncScrollState();
    } else {
      chatView.scrollToBottom();
    }

    activeReply = reply;
    sync();
    if (typeof onRunStateChange === "function") {
      onRunStateChange({ conversationId: reply.conversationId, runId: reply.runId, active: true });
    }
    connectRunStream(reply);
  }

  function clearForFreshChat({ keepDraft = false } = {}) {
    detachActiveStream();
    const draft = composer.getValue();
    turns = [];
    undoState = null;
    composer.setValue(keepDraft ? draft : "");
    setIssue(null);
    chatView.renderAll(turns, { connection: getConnection() });
    sync();
    saveDraft();
    composer.focus();
  }

  function schedulePaint(reply) {
    if (reply.frame) return;
    reply.frame = requestAnimationFrame(() => {
      reply.frame = 0;
      if (activeReply === reply && reply.view) {
        chatView.updateScroll(() => chatView.paintProgress(reply.turn, reply.view));
      }
    });
  }

  function paintNow(reply) {
    if (reply.frame) {
      cancelAnimationFrame(reply.frame);
      reply.frame = 0;
    }
    if (activeReply === reply && reply.view) {
      chatView.updateScroll(() => chatView.paintProgress(reply.turn, reply.view));
    }
  }

  function settleReply(reply, state, error = "") {
    if (activeReply !== reply) return;
    const stopWasFocused = document.activeElement === composer.stopBtn;
    activeReply = null;
    clearReconnectTimer(reply);
    cancelAnimationFrame(reply.frame);

    const { turn, view } = reply;
    turn.state = state;
    turn.error = error;
    for (const step of turn.steps || []) {
      for (const res of step.results || []) {
        if (res.status === "running") {
          res.status = "done";
          res.ok = false;
          res.error = (state === "stopped" || state === "cancelled") ? "Stopped." : (error || "Interrupted.");
        }
      }
    }
    if (reply.serverManaged && turn.usageRaw && typeof turn.usageRaw === "object") {
      turn.usage = formatUsageLine(turn.usageRaw);
    } else {
      turn.usageRaw = buildUsageRecord(reply);
      turn.usage = formatUsageLine(turn.usageRaw);
    }
    if (state === "limit" && modelContext !== null) {
      const u = reply.usage || turn.usageRaw;
      turn.contextLimit = Number.isSafeInteger(u?.prompt_tokens) &&
        Number.isSafeInteger(u?.completion_tokens) &&
        u.prompt_tokens + u.completion_tokens >= modelContext;
    }

    const hasComplete = turns.some((t) => t.state === "complete");
    chatView.updateScroll(() => {
      if (view) chatView.paintSettled(turn, view, hasComplete);
      if (state !== "complete" && !reply.serverManaged) composer.setValue(reply.draft);
      else if ((state === "cancelled" || state === "stopped") && !turn.answer.trim()) composer.setValue(reply.draft);
      sync();
    });

    if (reply.serverManaged && typeof onRunStateChange === "function") {
      onRunStateChange({ conversationId: reply.conversationId, runId: reply.runId, active: false });
    }

    saveChat();
    saveDraft();
    announce(state === "complete" ? "Reply ready." : describeTurn(turn));
    if (stopWasFocused) composer.focus();
    if (typeof onTurnSettled === "function") {
      onTurnSettled(turns, turn, { serverManaged: Boolean(reply.serverManaged) });
    }
  }

  function handleRejectedSubmission(reply, { status, detail }) {
    if (activeReply !== reply) return;

    const focused = document.activeElement;
    activeReply = null;
    clearReconnectTimer(reply);
    cancelAnimationFrame(reply.frame);
    turns.pop();
    chatView.updateScroll(() => {
      if (typeof chatView.removeTurnView === "function") {
        chatView.removeTurnView(reply.view);
      } else {
        reply.view?.prompt?.remove();
        reply.view?.reply?.remove();
      }
    });
    composer.setValue(reply.draft);

    let nextIssue = null;
    let recovery = composer.input;
    if (status === 401) {
      onRequireKey(Boolean(authGate.getKeyValue()));
      if (canSendKey) recovery = authGate.keyInput;
    } else if (status === 409 && detail?.type === "model_changed") {
      reconnectForModel = true;
      onConnectionChange("model-changed", "The server switched models. Reconnect to start a fresh chat with your draft.");
      recovery = authGate.reconnectBtn;
    } else if (status === 503 && detail?.type === "model_unloaded") {
      onConnectionChange("unloaded", "No model loaded.");
    } else if (detail?.type === "exceed_context_size_error") {
      const counts = /prompt (\d+) tokens, context (\d+)/.exec(detail.message || "");
      const breakdown = counts
        ? ` (${Number(counts[1]).toLocaleString()} / ${Number(counts[2]).toLocaleString()} tokens)`
        : "";
      nextIssue = { context: true, message: `Exceeds context limit${breakdown}. Shorten your message.` };
    } else if (status === 413) {
      nextIssue = { message: "Message too large. Shorten it and try again." };
    } else if (
      status === 429 ||
      (status === 409 && (detail?.type === "run_active" || detail?.type === "server_overloaded")) ||
      (status === 503 && detail?.type === "server_overloaded")
    ) {
      nextIssue = { message: "The server is busy. Wait a moment, then send again." };
    } else if (status >= 500) {
      nextIssue = { message: `Server error (HTTP ${status}). Send again to retry.` };
    } else {
      nextIssue = {
        message: `Request rejected (HTTP ${status}). ${detail?.message || ""}`.trim(),
      };
    }

    setIssue(nextIssue);
    sync();
    saveChat();
    saveDraft();
    announce(nextIssue?.message || getGateMessage());
    if (focused === composer.stopBtn || (focused === composer.input && recovery !== composer.input)) {
      recovery.focus({ preventScroll: true });
    }
  }

  async function rejectRequest(reply, response) {
    let detail = null;
    try {
      detail = (await response.json()).error;
    } catch {
      detail = null;
    }
    handleRejectedSubmission(reply, { status: response.status, detail });
  }

  function handleRunEvent(reply, { id, event, data }) {
    if (activeReply !== reply || reply.detached) return;
    if (Number.isInteger(id) && id > reply.lastSeq) {
      reply.lastSeq = id;
    }
    if (!data || typeof data !== "object") return;

    if (event === "snapshot") {
      applyRunSnapshot(reply, data);
      if (data.status && data.status !== "running") {
        settleReply(
          reply,
          terminalStateFromRun(data.status, data.finish_reason, reply.turn.answer),
          data.error || "",
        );
      } else {
        paintNow(reply);
      }
      return;
    }

    if (event === "delta") {
      const round = Number.isInteger(data.round) ? data.round : reply.currentRound;
      if (data.channel === "reasoning" && typeof data.text === "string") {
        if (reply.lastReasoningRound !== null && round > reply.lastReasoningRound && reply.turn.reasoning) {
          reply.turn.reasoning += "\n\n";
        }
        reply.lastReasoningRound = round;
        reply.turn.reasoning += data.text;
        if (round !== reply.currentRound) {
          reply.roundReasoning = data.text;
          reply.currentRound = round;
        } else {
          reply.roundReasoning += data.text;
        }
        reply.last = performance.now();
        if (reply.first === null) reply.first = reply.last;
        schedulePaint(reply);
      } else if (data.channel === "content" && typeof data.text === "string") {
        if (round > reply.lastContentRound) {
          reply.turn.answer = "";
          reply.lastContentRound = round;
        }
        reply.currentRound = round;
        reply.turn.answer += data.text;
        reply.last = performance.now();
        if (reply.first === null) reply.first = reply.last;
        schedulePaint(reply);
      }
      return;
    }

    if (event === "tool_start") {
      const stepIdx = Number.isInteger(data.step_index) ? data.step_index : reply.turn.steps.length;
      while (reply.turn.steps.length <= stepIdx) {
        reply.turn.steps.push({ content: "", reasoning: "", tool_calls: [], results: [] });
      }
      const step = reply.turn.steps[stepIdx];
      const callId = data.call_id || `call_${step.results.length}`;
      const argsStr = typeof data.arguments === "string" ? data.arguments : JSON.stringify(data.arguments || {});
      let target = step.results.find((r) => r.call_id === callId);
      if (!target) {
        target = {
          call_id: callId,
          name: data.name || "tool",
          arguments: argsStr,
          status: "running",
          ok: true,
          content: "",
          error: null,
          details: null,
        };
        step.results.push(target);
      } else {
        target.status = "running";
        target.name = data.name || target.name;
        target.arguments = argsStr;
      }
      reply.turn.answer = "";
      paintNow(reply);
      return;
    }

    if (event === "tool_result") {
      const stepIdx = Number.isInteger(data.step_index) ? data.step_index : Math.max(0, reply.turn.steps.length - 1);
      while (reply.turn.steps.length <= stepIdx) {
        reply.turn.steps.push({ content: "", reasoning: "", tool_calls: [], results: [] });
      }
      const step = reply.turn.steps[stepIdx];
      const callId = data.call_id || "";
      let target = step.results.find((r) => r.call_id === callId);
      if (!target) {
        target = {
          call_id: callId || `call_${step.results.length}`,
          name: data.name || "tool",
          arguments: "{}",
          status: "done",
          ok: Boolean(data.ok),
          content: "",
          error: null,
          details: null,
        };
        step.results.push(target);
      }
      target.status = "done";
      target.ok = Boolean(data.ok);
      target.content = typeof data.content === "string" ? data.content : "";
      target.error = typeof data.error === "string" ? data.error : null;
      target.details = data.details && typeof data.details === "object" ? data.details : null;
      paintNow(reply);
      return;
    }

    if (event === "usage" && data.usage && typeof data.usage === "object") {
      reply.usage = data.usage;
      reply.turn.usageRaw = data.usage;
      reply.turn.usage = formatUsageLine(data.usage);
      return;
    }

    if (event === "done" || event === "cancelled" || event === "error") {
      if (data.usage && typeof data.usage === "object") {
        reply.usage = data.usage;
        reply.turn.usageRaw = data.usage;
      }
      if (reply.roundReasoning) {
        reply.turn.finalReasoning = reply.roundReasoning;
      }
      const finalState = terminalStateFromRun(
        event === "done" ? data.status : event,
        data.finish_reason,
        reply.turn.answer,
      );
      settleReply(reply, finalState, typeof data.error === "string" ? data.error : "");
    }
  }

  function scheduleRunReconnect(reply) {
    if (activeReply !== reply || reply.detached || reply.cancelRequested) return;
    clearReconnectTimer(reply);
    if (typeof document !== "undefined" && document.hidden) {
      // Wait quietly until tab/phone wakes via visibilitychange -> reattachActiveRun().
      return;
    }
    if (reply.reconnectAttempts >= RECONNECT_DELAYS_MS.length) {
      return;
    }
    const delay = RECONNECT_DELAYS_MS[reply.reconnectAttempts++];
    reply.reconnectTimer = setTimeout(() => {
      reply.reconnectTimer = null;
      if (activeReply === reply && !reply.detached && !reply.cancelRequested) {
        connectRunStream(reply);
      }
    }, delay);
  }

  async function connectRunStream(reply) {
    if (activeReply !== reply || reply.detached || reply.cancelRequested || reply.streamActive) return;
    reply.streamActive = true;
    const ctrl = new AbortController();
    reply.abort = ctrl;

    try {
      const response = await api.streamRunEvents(reply.runId, {
        after: reply.lastSeq,
        signal: ctrl.signal,
      });
      if (activeReply !== reply || reply.detached || ctrl.signal.aborted) return;

      if (response.status === 401) {
        reply.streamActive = false;
        detachActiveStream();
        onRequireKey(Boolean(authGate.getKeyValue()));
        return;
      }

      if (response.status === 404) {
        // Evicted run or server restart: reload persisted conversation snapshot from SQLite.
        reply.streamActive = false;
        if (reply.conversationId && typeof onReloadConversation === "function") {
          const conv = await onReloadConversation(reply.conversationId);
          if (conv && activeReply === reply) {
            if (conv.active_run && conv.active_run.status === "running") {
              attachActiveRun(conv, conv.active_run);
            } else {
              loadConversation(conv);
              if (typeof onRunStateChange === "function") {
                onRunStateChange({ conversationId: reply.conversationId, runId: reply.runId, active: false });
              }
            }
            return;
          }
        }
        settleReply(reply, "interrupted");
        return;
      }

      if (!response.ok) {
        reply.streamActive = false;
        scheduleRunReconnect(reply);
        return;
      }

      reply.reconnectAttempts = 0;
      const outcome = await readRunEventStream(response, {
        isCancelled: () => activeReply !== reply || reply.detached || ctrl.signal.aborted,
        onEvent: (evt) => handleRunEvent(reply, evt),
      });

      reply.streamActive = false;
      if (activeReply !== reply || reply.detached || reply.cancelRequested) return;
      if (outcome === "eof") {
        scheduleRunReconnect(reply);
      }
    } catch (err) {
      reply.streamActive = false;
      if (activeReply !== reply || reply.detached || reply.cancelRequested || err?.name === "AbortError") {
        return;
      }
      scheduleRunReconnect(reply);
    }
  }

  function reattachActiveRun() {
    const reply = activeReply;
    if (!reply || !reply.serverManaged || reply.detached || reply.cancelRequested) return;
    if (reply.streamActive) return;
    clearReconnectTimer(reply);
    reply.reconnectAttempts = 0;
    connectRunStream(reply);
  }

  async function startServerManagedRun(reply, { priorTurns, prompt, systemPrompt, maxTokens, effort, openaiTools }) {
    try {
      const convId = typeof ensureConversation === "function" ? await ensureConversation() : null;
      if (activeReply !== reply || reply.detached || reply.cancelRequested) return;
      if (!convId) {
        await runAgentLoop(reply, { priorTurns, prompt, systemPrompt, maxTokens, effort, openaiTools });
        return;
      }

      const payload = {
        prompt,
        model: identity.model,
        tools_enabled: Boolean(getToolsEnabled()),
      };
      if (effort) payload.reasoning_effort = effort;
      if (Number.isSafeInteger(maxTokens) && maxTokens > 0) payload.max_tokens = maxTokens;
      if (systemPrompt) payload.system_prompt = systemPrompt;
      if (!payload.tools_enabled) payload.tools = [];

      const snap = await api.startRun(convId, payload, { signal: reply.abort.signal });
      if (activeReply !== reply || reply.detached || reply.cancelRequested) {
        if (reply.cancelRequested && snap?.run_id) {
          api.cancelRun(snap.run_id).catch(() => {});
        }
        return;
      }

      reply.serverManaged = true;
      reply.runId = snap.run_id;
      reply.conversationId = snap.conversation_id || convId;
      reply.lastSeq = 0;
      applyRunSnapshot(reply, snap);
      if (typeof onRunStateChange === "function") {
        onRunStateChange({ conversationId: reply.conversationId, runId: reply.runId, active: true });
      }
      connectRunStream(reply);
    } catch (err) {
      if (activeReply !== reply || reply.detached || reply.cancelRequested || err?.name === "AbortError") {
        return;
      }
      if (err instanceof ApiError && (err.status === 404 || err.status === 501)) {
        // Server does not implement `/runs`: gracefully fall back to `/v1/chat/completions`.
        if (typeof onRunsUnsupported === "function") onRunsUnsupported();
        reply.serverManaged = false;
        if (typeof onTurnStart === "function") onTurnStart(turns);
        await runAgentLoop(reply, { priorTurns, prompt, systemPrompt, maxTokens, effort, openaiTools });
        return;
      }
      if (err instanceof ApiError) {
        handleRejectedSubmission(reply, {
          status: err.status,
          detail: err.body?.error || { type: err.type, message: err.message },
        });
        return;
      }
      if (err instanceof TypeError) {
        onConnectionChange("offline", "Lost connection to server.");
        settleReply(reply, "interrupted", "Could not reach server.");
        return;
      }
      settleReply(reply, "interrupted", err?.message || "");
    }
  }

  async function runAgentLoop(reply, { priorTurns, prompt, systemPrompt, maxTokens, effort, openaiTools }) {
    const roundMessages = [];
    let accumulatedReasoning = "";
    let anyStreamStarted = false;

    try {
      for (let round = 0; round <= MAX_TOOL_ROUNDS; round++) {
        if (activeReply !== reply || reply.abort.signal.aborted) return;

        const baseHistory = buildConversationHistory(priorTurns, systemPrompt);
        const request = {
          model: identity.model,
          messages: [...baseHistory, { role: "user", content: prompt }, ...roundMessages],
          stream: true,
          stream_options: { include_usage: true },
        };
        if (effort) request.reasoning_effort = effort;
        if (Number.isSafeInteger(maxTokens) && maxTokens > 0) request.max_tokens = maxTokens;
        if (Array.isArray(openaiTools) && openaiTools.length > 0 && round < MAX_TOOL_ROUNDS) {
          request.tools = openaiTools;
          request.tool_choice = "auto";
        }

        const response = await api.streamChat(request, { signal: reply.abort.signal });
        if (activeReply !== reply || reply.abort.signal.aborted) return;

        if (!response.ok) {
          if (round === 0) {
            await rejectRequest(reply, response);
          } else if (response.status === 401) {
            activeReply = null;
            cancelAnimationFrame(reply.frame);
            onRequireKey(Boolean(authGate.getKeyValue()));
          } else {
            let detail = null;
            try {
              detail = (await response.json()).error;
            } catch {
              detail = null;
            }
            settleReply(reply, "interrupted", detail?.message || `HTTP ${response.status}`);
          }
          return;
        }

        anyStreamStarted = true;
        let roundContent = "";
        let roundReasoning = "";
        let roundReason = null;
        let doneReceived = false;
        const toolAcc = createToolCallAccumulator();

        const outcome = await readSSEStream(response, {
          isCancelled: () => activeReply !== reply || reply.abort.signal.aborted,
          onEvent: (event) => {
            if (event.error) throw new Error(event.error.message || "Generation error.");
            if (event.usage) reply.usage = event.usage;
            for (const choice of event.choices || []) {
              if (choice.finish_reason) roundReason = choice.finish_reason;
              const delta = choice.delta || {};
              if (Array.isArray(delta.tool_calls)) {
                toolAcc.addDelta(delta.tool_calls);
              }
              const content = delta.content;
              const reasoning = delta.reasoning_content ?? delta.reasoning;
              if (typeof content === "string") {
                roundContent += content;
                reply.turn.answer = roundContent;
              }
              if (typeof reasoning === "string") {
                roundReasoning += reasoning;
                reply.turn.reasoning = accumulatedReasoning
                  ? `${accumulatedReasoning}\n\n${roundReasoning}`
                  : roundReasoning;
              }
              if (!content && !reasoning) continue;
              reply.last = performance.now();
              if (reply.first === null) reply.first = reply.last;
              schedulePaint(reply);
            }
          },
          onDone: () => {
            doneReceived = true;
          },
        });

        if (activeReply !== reply || reply.abort.signal.aborted || outcome === "cancelled") return;
        if (outcome === "interrupted" || !doneReceived) {
          settleReply(reply, "interrupted");
          return;
        }

        const calls = toolAcc.finalize();
        const wantsTools = calls.length > 0 &&
          (roundReason === "tool_calls" || !roundContent.trim()) &&
          round < MAX_TOOL_ROUNDS;

        if (!wantsTools) {
          reply.turn.finalReasoning = roundReasoning;
          reply.turn.answer = roundContent;
          settleReply(reply, completedTurnState(reply.turn, roundReason));
          return;
        }

        if (roundReasoning) {
          accumulatedReasoning = accumulatedReasoning
            ? `${accumulatedReasoning}\n\n${roundReasoning}`
            : roundReasoning;
          reply.turn.reasoning = accumulatedReasoning;
        }

        const step = {
          content: roundContent,
          reasoning: roundReasoning,
          tool_calls: calls,
          results: calls.map((c) => ({
            call_id: c.id,
            name: c.function.name,
            arguments: c.function.arguments,
            status: "running",
            ok: true,
            content: "",
            error: null,
            details: null,
          })),
        };
        reply.turn.steps.push(step);
        reply.turn.answer = "";
        paintNow(reply);

        let authRejected = false;
        await Promise.all(
          calls.map(async (call, idx) => {
            if (activeReply !== reply || reply.abort.signal.aborted) return;
            const target = step.results[idx];
            try {
              const res = await api.executeTool(
                {
                  name: call.function.name,
                  arguments: call.function.arguments,
                  call_id: call.id,
                },
                { signal: reply.abort.signal },
              );
              if (activeReply !== reply || reply.abort.signal.aborted) return;
              target.status = "done";
              target.ok = Boolean(res?.ok);
              target.content = typeof res?.content === "string" ? res.content : "";
              target.error = typeof res?.error === "string" ? res.error : null;
              target.details = res?.details && typeof res.details === "object" ? res.details : null;
            } catch (err) {
              if (err?.name === "AbortError" || activeReply !== reply || reply.abort.signal.aborted) return;
              if (err instanceof ApiError && err.status === 401) {
                authRejected = true;
                return;
              }
              const errMsg = err?.message || "Tool execution failed.";
              target.status = "done";
              target.ok = false;
              target.content = `${call.function.name} failed: ${errMsg}`;
              target.error = errMsg;
              target.details = null;
            }
            paintNow(reply);
          }),
        );

        if (activeReply !== reply || reply.abort.signal.aborted) return;
        if (authRejected) {
          activeReply = null;
          cancelAnimationFrame(reply.frame);
          onRequireKey(Boolean(authGate.getKeyValue()));
          return;
        }

        const assistantStepMsg = {
          role: "assistant",
          content: roundContent || null,
          tool_calls: calls,
        };
        if (roundReasoning) assistantStepMsg.reasoning_content = roundReasoning;
        roundMessages.push(assistantStepMsg);
        for (const res of step.results) {
          roundMessages.push({
            role: "tool",
            tool_call_id: res.call_id,
            name: res.name,
            content: res.content,
          });
        }

        if (typeof onTurnProgress === "function") onTurnProgress(turns);
      }
    } catch (error) {
      if (activeReply !== reply || reply.abort.signal.aborted) return;
      if (error?.name === "AbortError") return;
      if (!anyStreamStarted && error instanceof TypeError) {
        onConnectionChange("offline", "Lost connection to server.");
        settleReply(reply, "interrupted", "Could not reach server.");
      } else {
        const msg = error instanceof SyntaxError || error instanceof TypeError ? "" : error.message;
        settleReply(reply, "interrupted", msg);
      }
    }
  }

  function submit() {
    const text = composer.getValue().trim();
    if (!text || activeReply || getConnection() !== "ready" || !identity) return;
    if (!settingsDrawer.validateBudget()) {
      onOpenBudget();
      return;
    }

    announce("");
    const { maxTokens, systemPrompt } = settingsDrawer.getChatOptions();
    const effort = typeof getActiveEffort === "function" ? getActiveEffort() : "";
    const openaiTools = typeof getActiveTools === "function" ? getActiveTools() : [];
    const priorTurns = turns.slice();

    const sendWasFocused = document.activeElement === composer.sendBtn;
    const turn = {
      prompt: text,
      answer: "",
      reasoning: "",
      finalReasoning: "",
      steps: [],
      state: "waiting",
      error: "",
      usage: "",
      usageRaw: null,
    };
    const draft = composer.getValue();
    const hasComplete = turns.some((t) => t.state === "complete");
    let view;
    chatView.updateScroll(() => {
      view = chatView.appendTurn(turn, hasComplete);
    });
    turns.push(turn);

    const useRuns = Boolean(isConversationsAvailable() && isRunsAvailable() && typeof ensureConversation === "function");
    activeReply = {
      serverManaged: useRuns,
      runId: null,
      conversationId: null,
      lastSeq: 0,
      currentRound: 0,
      lastReasoningRound: null,
      lastContentRound: -1,
      roundReasoning: "",
      cancelRequested: false,
      detached: false,
      streamActive: false,
      reconnectAttempts: 0,
      reconnectTimer: null,
      abort: new AbortController(),
      turn,
      view,
      draft,
      started: performance.now(),
      first: null,
      last: null,
      frame: 0,
      usage: null,
    };

    undoState = null;
    setIssue(null);
    composer.setValue("");
    sync();
    saveChat();
    saveDraft();
    if (sendWasFocused) composer.stopBtn.focus({ preventScroll: true });

    if (useRuns) {
      startServerManagedRun(activeReply, { priorTurns, prompt: text, systemPrompt, maxTokens, effort, openaiTools });
    } else {
      if (typeof onTurnStart === "function") onTurnStart(turns);
      runAgentLoop(activeReply, { priorTurns, prompt: text, systemPrompt, maxTokens, effort, openaiTools });
    }
  }

  function stop() {
    const reply = activeReply;
    if (!reply) return;
    reply.cancelRequested = true;
    clearReconnectTimer(reply);

    if (reply.serverManaged && reply.runId) {
      api.cancelRun(reply.runId).catch(() => {});
      if (reply.abort) reply.abort.abort();
      settleReply(reply, "cancelled");
      return;
    }

    if (reply.abort) reply.abort.abort();
    settleReply(reply, "stopped");
  }

  function startNewChat(keepDraft = false) {
    if (isConversationsAvailable()) {
      clearForFreshChat({ keepDraft });
      if (typeof onConversationCleared === "function") onConversationCleared();
      announce("New chat.");
      return;
    }
    if (turns.length === 0 && !composer.getValue() && !sendIssue) return;
    const draft = activeReply ? activeReply.draft : composer.getValue();
    const before = activeReply ? turns.slice(0, -1).concat({ ...activeReply.turn, state: "stopped" }) : turns;
    undoState = { turns: before, draft, issue: sendIssue, scroll: chatView.logEl.scrollTop };
    detachActiveStream();
    turns = [];
    composer.setValue(keepDraft ? draft : "");
    setIssue(null);
    chatView.renderAll(turns, { connection: getConnection() });
    sync();
    saveChat();
    saveDraft();
    composer.focus();
    announce("New chat. Undo is available.");
  }

  function restoreUndo() {
    if (!undoState) return;
    turns = undoState.turns;
    composer.setValue(undoState.draft);
    setIssue(undoState.issue);
    const pos = undoState.scroll;
    undoState = null;
    chatView.renderAll(turns, { connection: getConnection() });
    chatView.logEl.scrollTop = pos;
    sync();
    saveChat();
    saveDraft();
    composer.focus();
    announce("Chat restored.");
  }

  function onDraftInput() {
    draftEdited = true;
    if (undoState || sendIssue) {
      undoState = null;
      setIssue(null);
      saveChat();
    }
    sync();
    saveDraft();
  }

  return {
    adoptModel,
    concealIfAuthenticated,
    loadConversation,
    attachActiveRun,
    reattachActiveRun,
    clearForFreshChat,
    detachActiveStream,
    abortActive,
    submit,
    stop,
    startNewChat,
    restoreUndo,
    onDraftInput,
    getIdentity: () => identity,
    getTurns: () => turns,
    getStoredMessages: () => turnsToMessages(turns, { forStorage: true }),
    getTurnCount: () => turns.length,
    isStreaming: () => activeReply !== null,
  };
}
