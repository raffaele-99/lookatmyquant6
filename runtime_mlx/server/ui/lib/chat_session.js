import { announce } from "./dom.js";
import { formatUsageLine } from "./format.js";
import { buildConversationHistory, completedTurnState, readSSEStream } from "./sse.js";
import {
  CHAT_KEY,
  DRAFT_KEY,
  createDirtyGuard,
  readSessionJSON,
  sameIdentity,
  writeSessionJSON,
} from "./storage.js";
import { describeTurn } from "../views/chat_view.js";

/**
 * Manages chat turns, SSE streaming, undo, draft/chat sessionStorage persistence,
 * and 401 concealment independently from server management views.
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
  onSync,
  onRequireKey,
  onConnectionChange,
  onTurnSettled,
  onStreamStart,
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

  function concealIfAuthenticated() {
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
    if (sameIdentity(savedChat?.identity, identity)) {
      turns = Array.isArray(savedChat.turns) ? savedChat.turns : [];
      undoState = draftEdited ? null : (savedChat.undo || null);
      sendIssue = draftEdited ? null : (savedChat.issue || null);
      if (savedChat.pending) {
        turns.push({ prompt: savedChat.pending.trim(), answer: "", reasoning: "", state: "reloaded" });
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

  function adoptModel(model, authScope, { keepDraftOnSwitch = false } = {}) {
    const prior = identity;
    identity = { model: model.id, auth: authScope || "" };
    modelContext = Number.isSafeInteger(model.context_length) && model.context_length > 0
      ? model.context_length
      : null;

    if (prior && !sameIdentity(prior, identity)) {
      const keepDraft = (reconnectForModel || keepDraftOnSwitch) && prior.auth === identity.auth;
      const draft = keepDraft ? (concealed?.draft ?? composer.getValue()) : "";
      concealed = null;
      turns = [];
      undoState = null;
      composer.setValue(draft);
      setIssue(null);
      chatView.renderAll(turns, { connection: "ready" });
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

  function settleReply(reply, state, error = "") {
    if (activeReply !== reply) return;
    const stopWasFocused = document.activeElement === composer.stopBtn;
    activeReply = null;
    cancelAnimationFrame(reply.frame);

    const { turn, view } = reply;
    turn.state = state;
    turn.error = error;
    turn.usage = formatUsageLine(reply);
    if (state === "limit" && modelContext !== null) {
      const u = reply.usage;
      turn.contextLimit = Number.isSafeInteger(u?.prompt_tokens) &&
        Number.isSafeInteger(u?.completion_tokens) &&
        u.prompt_tokens + u.completion_tokens >= modelContext;
    }

    const hasComplete = turns.some((t) => t.state === "complete");
    chatView.updateScroll(() => {
      chatView.paintSettled(turn, view, hasComplete);
      if (state !== "complete") composer.setValue(reply.draft);
      sync();
    });

    saveChat();
    saveDraft();
    announce(state === "complete" ? "Reply ready." : describeTurn(turn));
    if (stopWasFocused) composer.focus();
    onTurnSettled();
  }

  async function rejectRequest(reply, response) {
    let detail = null;
    try {
      detail = (await response.json()).error;
    } catch {
      detail = null;
    }
    if (activeReply !== reply) return;

    const focused = document.activeElement;
    activeReply = null;
    turns.pop();
    const { prompt, reply: assistant } = reply.view;
    chatView.updateScroll(() => {
      prompt.remove();
      assistant.remove();
    });
    composer.setValue(reply.draft);

    let nextIssue = null;
    let recovery = composer.input;
    if (response.status === 401) {
      onRequireKey(Boolean(authGate.getKeyValue()));
      if (canSendKey) recovery = authGate.keyInput;
    } else if (response.status === 409 && detail?.type === "model_changed") {
      reconnectForModel = true;
      onConnectionChange("model-changed", "The server switched models. Reconnect to start a fresh chat with your draft.");
      recovery = authGate.reconnectBtn;
    } else if (response.status === 503 && detail?.type === "model_unloaded") {
      onConnectionChange("unloaded", "No model is loaded. Choose a model to start chatting.");
    } else if (detail?.type === "exceed_context_size_error") {
      const counts = /prompt (\d+) tokens, context (\d+)/.exec(detail.message || "");
      const breakdown = counts
        ? ` The request uses ${Number(counts[1]).toLocaleString()} tokens and the model has room for ${Number(counts[2]).toLocaleString()}.`
        : "";
      nextIssue = { context: true, message: `This chat exceeds the context limit. Shorten your message.${breakdown}` };
    } else if (response.status === 413) {
      nextIssue = { message: "This message is too large. Shorten it and send again." };
    } else if (response.status === 429 || (response.status === 503 && detail?.type === "server_overloaded")) {
      nextIssue = { message: "The server is busy. Wait a moment, then send again." };
    } else if (response.status >= 500) {
      nextIssue = { message: `The server could not start the reply (HTTP ${response.status}). Send again to retry.` };
    } else {
      nextIssue = {
        message: `The server rejected the message (HTTP ${response.status}). ${detail?.message || "Review your message and settings."}`,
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

  function applyChunk(reply, event) {
    if (event.error) throw new Error("The server stopped generating the reply. Send again to retry.");
    if (event.usage) reply.usage = event.usage;
    for (const choice of event.choices || []) {
      if (choice.finish_reason) reply.reason = choice.finish_reason;
      const { content, reasoning_content: reasoning } = choice.delta || {};
      if (typeof content === "string") reply.turn.answer += content;
      if (typeof reasoning === "string") reply.turn.reasoning += reasoning;
      if (!content && !reasoning) continue;
      reply.last = performance.now();
      if (reply.first === null) reply.first = reply.last;
      if (reply.frame) continue;
      reply.frame = requestAnimationFrame(() => {
        reply.frame = 0;
        if (activeReply === reply) {
          chatView.updateScroll(() => chatView.paintProgress(reply.turn, reply.view));
        }
      });
    }
  }

  async function streamReply(reply, request) {
    let streamStarted = false;
    try {
      const response = await api.streamChat(request, { signal: reply.abort.signal });
      if (activeReply !== reply) return;
      if (!response.ok) {
        await rejectRequest(reply, response);
        return;
      }
      streamStarted = true;
      const outcome = await readSSEStream(response, {
        isCancelled: () => activeReply !== reply,
        onEvent: (evt) => applyChunk(reply, evt),
        onDone: () => settleReply(reply, completedTurnState(reply.turn, reply.reason)),
      });
      if (outcome === "interrupted" && activeReply === reply) {
        settleReply(reply, "interrupted");
      }
    } catch (error) {
      if (activeReply !== reply) return;
      if (!streamStarted && error instanceof TypeError) {
        onConnectionChange("offline", "Lost the connection to the model. Reconnect to send again.");
        settleReply(reply, "interrupted", "Could not reach the model. Reconnect to send again.");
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
    const { effort, maxTokens, systemPrompt } = settingsDrawer.getChatOptions();
    const request = {
      model: identity.model,
      messages: [...buildConversationHistory(turns, systemPrompt), { role: "user", content: text }],
      stream: true,
      stream_options: { include_usage: true },
    };
    if (effort) request.reasoning_effort = effort;
    if (Number.isSafeInteger(maxTokens) && maxTokens > 0) request.max_tokens = maxTokens;

    const sendWasFocused = document.activeElement === composer.sendBtn;
    const turn = { prompt: text, answer: "", reasoning: "", state: "waiting" };
    const draft = composer.getValue();
    const hasComplete = turns.some((t) => t.state === "complete");
    let view;
    chatView.updateScroll(() => {
      view = chatView.appendTurn(turn, hasComplete);
    });
    turns.push(turn);
    activeReply = {
      abort: new AbortController(),
      turn,
      view,
      draft,
      started: performance.now(),
      first: null,
      last: null,
      frame: 0,
      usage: null,
      reason: null,
    };
    undoState = null;
    setIssue(null);
    composer.setValue("");
    sync();
    saveChat();
    saveDraft();
    if (sendWasFocused) composer.stopBtn.focus({ preventScroll: true });
    onStreamStart();
    streamReply(activeReply, request);
  }

  function stop() {
    const reply = activeReply;
    if (!reply) return;
    reply.abort.abort();
    settleReply(reply, "stopped");
  }

  function startNewChat(keepDraft = false) {
    if (turns.length === 0 && !composer.getValue() && !sendIssue) return;
    const draft = activeReply ? activeReply.draft : composer.getValue();
    const before = activeReply ? turns.slice(0, -1).concat({ ...activeReply.turn, state: "stopped" }) : turns;
    undoState = { turns: before, draft, issue: sendIssue, scroll: chatView.logEl.scrollTop };
    const old = activeReply;
    activeReply = null;
    if (old) {
      cancelAnimationFrame(old.frame);
      old.abort.abort();
    }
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
    submit,
    stop,
    startNewChat,
    restoreUndo,
    onDraftInput,
    getIdentity: () => identity,
    getTurnCount: () => turns.length,
    isStreaming: () => activeReply !== null,
  };
}
