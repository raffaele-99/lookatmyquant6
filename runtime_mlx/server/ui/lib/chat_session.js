import { ApiError } from "./api.js";
import { announce } from "./dom.js";
import { buildUsageRecord, formatUsageLine } from "./format.js";
import {
  buildConversationHistory,
  completedTurnState,
  createToolCallAccumulator,
  messagesToTurns,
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

/**
 * Manages chat turns, SSE streaming, bounded abortable tool-call execution loops,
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
  getActiveEffort,
  getActiveTools,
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

  function abortActive() {
    const old = activeReply;
    activeReply = null;
    if (old) {
      cancelAnimationFrame(old.frame);
      old.abort.abort();
    }
  }

  function concealIfAuthenticated() {
    abortActive();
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

  function loadConversation(conversation, { connection = null } = {}) {
    abortActive();
    concealed = null;
    turns = messagesToTurns(conversation?.messages || []);
    undoState = null;
    setIssue(null);
    chatView.renderAll(turns, { connection: connection || getConnection() });
    chatView.scrollToBottom();
    sync();
  }

  function clearForFreshChat({ keepDraft = false } = {}) {
    abortActive();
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
      if (activeReply === reply) {
        chatView.updateScroll(() => chatView.paintProgress(reply.turn, reply.view));
      }
    });
  }

  function paintNow(reply) {
    if (reply.frame) {
      cancelAnimationFrame(reply.frame);
      reply.frame = 0;
    }
    if (activeReply === reply) {
      chatView.updateScroll(() => chatView.paintProgress(reply.turn, reply.view));
    }
  }

  function settleReply(reply, state, error = "") {
    if (activeReply !== reply) return;
    const stopWasFocused = document.activeElement === composer.stopBtn;
    activeReply = null;
    cancelAnimationFrame(reply.frame);

    const { turn, view } = reply;
    turn.state = state;
    turn.error = error;
    for (const step of turn.steps || []) {
      for (const res of step.results || []) {
        if (res.status === "running") {
          res.status = "done";
          res.ok = false;
          res.error = state === "stopped" ? "Stopped." : (error || "Interrupted.");
        }
      }
    }
    turn.usageRaw = buildUsageRecord(reply);
    turn.usage = formatUsageLine(turn.usageRaw);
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
    if (typeof onTurnSettled === "function") onTurnSettled(turns, turn);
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
    cancelAnimationFrame(reply.frame);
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
      onConnectionChange("unloaded", "No model loaded.");
    } else if (detail?.type === "exceed_context_size_error") {
      const counts = /prompt (\d+) tokens, context (\d+)/.exec(detail.message || "");
      const breakdown = counts
        ? ` (${Number(counts[1]).toLocaleString()} / ${Number(counts[2]).toLocaleString()} tokens)`
        : "";
      nextIssue = { context: true, message: `Exceeds context limit${breakdown}. Shorten your message.` };
    } else if (response.status === 413) {
      nextIssue = { message: "Message too large. Shorten it and try again." };
    } else if (response.status === 429 || (response.status === 503 && detail?.type === "server_overloaded")) {
      nextIssue = { message: "The server is busy. Wait a moment, then send again." };
    } else if (response.status >= 500) {
      nextIssue = { message: `Server error (HTTP ${response.status}). Send again to retry.` };
    } else {
      nextIssue = {
        message: `Request rejected (HTTP ${response.status}). ${detail?.message || ""}`.trim(),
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
    };
    undoState = null;
    setIssue(null);
    composer.setValue("");
    sync();
    saveChat();
    saveDraft();
    if (sendWasFocused) composer.stopBtn.focus({ preventScroll: true });
    if (typeof onTurnStart === "function") onTurnStart(turns);
    runAgentLoop(activeReply, { priorTurns, prompt: text, systemPrompt, maxTokens, effort, openaiTools });
  }

  function stop() {
    const reply = activeReply;
    if (!reply) return;
    reply.abort.abort();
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
    abortActive();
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
    clearForFreshChat,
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
