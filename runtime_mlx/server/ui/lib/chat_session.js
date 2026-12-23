import { ApiError } from "./api.js";
import {
  MAX_ATTACHMENTS,
  formatAttachmentUserContent,
  normalizeStoredAttachments,
  processFiles,
  sanitizeAttachmentForSend,
} from "./attachments.js";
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

const MAX_TOOL_ROUNDS = 8;
const FINAL_TOOL_ROUND_NOTICE =
  "\n\n[Tool limit reached. Do not call any more tools. Answer the user directly now using the information gathered above.]";
const TOOL_LIMIT_REJECTED_CONTENT =
  "Tool call rejected: tool limit reached. Provide your final answer directly now without calling any tools.";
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
  isActionInFlight = () => false,
  getVisionSupported = () => null,
  onAttachmentWarning = null,
  isConversationsAvailable,
  isRunsAvailable = () => false,
  ensureConversation = null,
  onRunsUnsupported = null,
  onRunStateChange = null,
  onReloadConversation = null,
  getActiveEffort,
  getActiveTools,
  getToolsEnabled = () => false,
  getEnabledConnectors = null,
  onSync,
  onRequireKey,
  onConnectionChange,
  onTurnStart,
  onTurnProgress,
  onActivityChange = null,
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
  let editingState = null;
  let pendingAttachments = [];
  let attachmentGeneration = 0;
  let pendingReads = 0;
  let queuedMessage = null;
  let identity = null;
  let modelContext = null;
  let concealed = null;
  let reconnectForModel = false;
  let draftEdited = false;

  function formatTurnUsage(usageRaw) {
    return formatUsageLine(usageRaw, { contextLength: modelContext });
  }

  function computeReplyPhase(turn) {
    if (!turn || turn.state !== "waiting") return "";
    const steps = Array.isArray(turn.steps) ? turn.steps : [];
    for (let i = steps.length - 1; i >= 0; i--) {
      const results = Array.isArray(steps[i]?.results) ? steps[i].results : [];
      for (let j = results.length - 1; j >= 0; j--) {
        if (results[j]?.status === "running") return `tool:${results[j].name || ""}`;
      }
    }
    if (!turn.answer && (turn.reasoning || turn.finalReasoning)) return "thinking";
    return "working";
  }

  function notifyActivityPhase(reply) {
    if (!reply || activeReply !== reply) return;
    const nextPhase = computeReplyPhase(reply.turn);
    if (nextPhase === reply.lastActivityPhase) return;
    reply.lastActivityPhase = nextPhase;
    if (typeof onActivityChange === "function") onActivityChange(nextPhase, reply.turn);
  }

  function sync() {
    onSync({
      identity,
      modelContext,
      isStreaming: activeReply !== null,
      canUndo: undoState !== null,
      concealed: concealed !== null,
      turnCount: turns.length,
      hasDraft: Boolean(composer.getValue().trim()) || pendingAttachments.length > 0,
      editingTurnIndex: editingState ? editingState.turnIndex : null,
      attachments: pendingAttachments.slice(),
      readingAttachments: pendingReads > 0,
      queuedMessage: queuedMessage ? { prompt: queuedMessage.prompt, attachments: queuedMessage.attachments.slice() } : null,
    });
  }

  function saveChat() {
    if (!identity) return;
    if (isConversationsAvailable()) {
      dirtyGuard.setChatDirty(false);
      return;
    }
    const settled = activeReply ? turns.slice(0, -1) : turns;
    const pending = activeReply?.draft ?? null;
    const pendingFiles = activeReply?.attachments || [];
    const ok = writeSessionJSON(CHAT_KEY, { identity, turns: settled, pending, pendingFiles, undo: undoState, issue: sendIssue });
    dirtyGuard.setChatDirty(!(ok && isAuthSaved()) && Boolean(turns.length || undoState || sendIssue));
  }

  function saveDraft() {
    const text = concealed?.draft ?? (editingState ? editingState.savedDraft : composer.getValue());
    const ok = (identity || !savedDraft?.identity) &&
      writeSessionJSON(DRAFT_KEY, { identity, text, reconnectForModel });
    dirtyGuard.setDraftDirty(!(ok && isAuthSaved()) && Boolean(text));
  }

  function cancelEdit({ restoreDraft = true, focusInput = false, announceCancel = false } = {}) {
    if (!editingState) return false;
    invalidateFileReads();
    const { savedDraft: prevDraft, savedAttachments: prevAttachments } = editingState;
    editingState = null;
    if (typeof chatView.setEditingTurn === "function") {
      chatView.setEditingTurn(null);
    }
    if (restoreDraft) {
      pendingAttachments = Array.isArray(prevAttachments) ? prevAttachments.slice() : [];
      composer.setValue(prevDraft);
      saveDraft();
    }
    sync();
    if (focusInput) composer.focus();
    if (announceCancel) announce("Edit cancelled.");
    return true;
  }

  function beginEditTurn(turnIndex) {
    if (activeReply || concealed || pendingReads || getConnection() !== "ready" || isActionInFlight()) return false;
    if (!Number.isInteger(turnIndex) || turnIndex < 0 || turnIndex >= turns.length) return false;
    if (editingState && editingState.turnIndex === turnIndex) {
      composer.focus({ moveCursorToEnd: true });
      return true;
    }
    const prevDraft = editingState ? editingState.savedDraft : composer.getValue();
    const prevAttachments = editingState ? editingState.savedAttachments : pendingAttachments.slice();
    const turn = turns[turnIndex];
    const promptText = turn?.prompt || "";
    editingState = {
      turnIndex,
      originalPrompt: promptText,
      savedDraft: prevDraft,
      savedAttachments: prevAttachments,
    };
    pendingAttachments = normalizeStoredAttachments(turn?.attachments);
    setIssue(null);
    composer.setValue(promptText);
    if (typeof chatView.setEditingTurn === "function") {
      chatView.setEditingTurn(turnIndex);
    }
    sync();
    composer.focus({ moveCursorToEnd: true });
    announce("Editing message.");
    return true;
  }

  function beginEditLastTurn() {
    if (!turns.length) return false;
    return beginEditTurn(turns.length - 1);
  }

  function invalidateFileReads() {
    ++attachmentGeneration;
    pendingReads = 0;
  }

  async function addAttachments(fileList) {
    if (concealed || getConnection() !== "ready" || isActionInFlight()) return [];
    const generation = attachmentGeneration;
    pendingReads++;
    sync();
    try {
      const { added, warnings } = await processFiles(fileList, {
        existingCount: pendingAttachments.length,
        visionSupported: getVisionSupported() !== false,
      });
      if (generation !== attachmentGeneration || concealed || getConnection() !== "ready") return [];
      // A paste, drop or file picker may have completed during this batch.
      const accepted = added.slice(0, Math.max(0, MAX_ATTACHMENTS - pendingAttachments.length));
      if (accepted.length < added.length) warnings.push(`Up to ${MAX_ATTACHMENTS} attachments per message.`);
      if (accepted.length) {
        pendingAttachments.push(...accepted);
        undoState = null;
        setIssue(null);
      }
      if (warnings.length) onAttachmentWarning?.(warnings[0]);
      return accepted;
    } finally {
      if (generation === attachmentGeneration) {
        pendingReads--;
        sync();
      }
    }
  }

  function removeAttachment(idOrIdx) {
    const before = pendingAttachments.length;
    if (typeof idOrIdx === "number") {
      pendingAttachments = pendingAttachments.filter((_, idx) => idx !== idOrIdx);
    } else {
      pendingAttachments = pendingAttachments.filter((a) => a.id !== idOrIdx);
    }
    if (pendingAttachments.length !== before) {
      sync();
    }
  }

  function clearAttachments() {
    if (!pendingAttachments.length && !pendingReads) return;
    invalidateFileReads();
    pendingAttachments = [];
    sync();
  }

  function queueCurrentDraft() {
    if (!activeReply || queuedMessage || pendingReads || concealed || getConnection() !== "ready" || isActionInFlight()) return false;
    const promptText = composer.getValue().trim();
    const atts = pendingAttachments.slice();
    if (!promptText && !atts.length) return false;
    const visionSupported = typeof getVisionSupported === "function" ? getVisionSupported() : null;
    if (visionSupported === false && atts.some((a) => a.kind === "image")) {
      if (typeof onAttachmentWarning === "function") onAttachmentWarning("Active model does not support images.");
      return false;
    }
    queuedMessage = { prompt: promptText, attachments: atts };
    activeReply.queued = queuedMessage;
    pendingAttachments = [];
    composer.setValue("");
    sync();
    saveDraft();
    announce("Message queued.");
    return true;
  }

  function editQueuedMessage() {
    if (!queuedMessage || concealed || editingState || pendingReads || isActionInFlight() ||
        composer.getValue().trim() || pendingAttachments.length) return false;
    const item = queuedMessage;
    queuedMessage = null;
    pendingAttachments = item.attachments.slice();
    composer.setValue(item.prompt);
    saveDraft();
    sync();
    composer.focus({ moveCursorToEnd: true });
    return true;
  }

  function clearQueuedMessage() {
    if (!queuedMessage) return false;
    queuedMessage = null;
    sync();
    announce("Queued message cancelled.");
    return true;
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

  function interruptActiveStream() {
    const reply = activeReply;
    if (!reply) return;
    detachActiveStream();
    reply.turn.state = "interrupted";
    finishRunningTools(reply.turn, "Interrupted.");
    chatView.paintSettled(reply.turn, reply.view, turns.some((turn) => turn.state === "complete"));
  }

  function suspend(persisted) {
    invalidateFileReads();
    if (!persisted) {
      detachActiveStream();
      dirtyGuard.setChatDirty(false);
      dirtyGuard.setDraftDirty(false);
      return;
    }
    // A cached page can return offline, without a replacement run snapshot.
    interruptActiveStream();
    sync();
  }

  function concealIfAuthenticated() {
    invalidateFileReads();
    interruptActiveStream();
    cancelEdit({ restoreDraft: true, focusInput: false, announceCancel: false });
    queuedMessage = null;
    if (identity?.auth && !concealed) {
      concealed = {
        draft: composer.getValue(),
        attachments: pendingAttachments.slice(),
        scroll: chatView.logEl.scrollTop,
      };
      pendingAttachments = [];
      chatView.renderAll([], { connection: "key" });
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
      const files = normalizeStoredAttachments(savedChat.pendingFiles);
      if (savedChat.pending || files.length) {
        turns.push({
          prompt: (savedChat.pending || "").trim(),
          attachments: files,
          answer: "",
          reasoning: "",
          finalReasoning: "",
          steps: [],
          state: "reloaded",
        });
        if (!draftEdited && !composer.getValue()) {
          composer.setValue(savedChat.pending);
          pendingAttachments = files.slice();
        }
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
      invalidateFileReads();
      const sameAuth = prior.auth === identity.auth;
      if (sameAuth && keepConversationOnSwitch) {
        if (concealed) {
          const { draft, attachments: hiddenAtts, scroll } = concealed;
          concealed = null;
          pendingAttachments = Array.isArray(hiddenAtts) ? hiddenAtts : [];
          composer.setValue(draft);
          chatView.renderAll(turns, { connection: "ready" });
          setIssue(sendIssue);
          chatView.logEl.scrollTop = scroll;
        }
      } else {
        cancelEdit({ restoreDraft: true, focusInput: false, announceCancel: false });
        queuedMessage = null;
        const keepDraft = (reconnectForModel || keepDraftOnSwitch) && sameAuth;
        const draft = keepDraft ? (concealed?.draft ?? composer.getValue()) : "";
        pendingAttachments = keepDraft ? (concealed?.attachments ?? pendingAttachments) : [];
        concealed = null;
        turns = [];
        undoState = null;
        composer.setValue(draft);
        setIssue(null);
        chatView.renderAll(turns, { connection: "ready" });
      }
    } else if (concealed) {
      const { draft, attachments: hiddenAtts, scroll } = concealed;
      concealed = null;
      pendingAttachments = Array.isArray(hiddenAtts) ? hiddenAtts : [];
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
    if (Array.isArray(snap.attachments) && snap.attachments.length && !reply.turn.attachments?.length) {
      reply.turn.attachments = normalizeStoredAttachments(snap.attachments);
    }
    if (Array.isArray(snap.steps)) reply.turn.steps = mapRunSteps(snap.steps);
    if (typeof snap.final_reasoning === "string") reply.turn.finalReasoning = snap.final_reasoning;
    if (typeof snap.reasoning === "string") reply.turn.reasoning = snap.reasoning;
    if (typeof snap.answer === "string") reply.turn.answer = snap.answer;
    if (snap.usage && typeof snap.usage === "object") {
      reply.usage = snap.usage;
      reply.turn.usageRaw = snap.usage;
      reply.turn.usage = formatTurnUsage(snap.usage);
    }
    if (!reply.roundReasonings) reply.roundReasonings = new Map();
    reply.roundReasonings.clear();
    for (let i = 0; i < reply.turn.steps.length; i++) {
      if (reply.turn.steps[i].reasoning) reply.roundReasonings.set(i, reply.turn.steps[i].reasoning);
    }
    const round = Number.isInteger(snap.round) ? snap.round : reply.turn.steps.length;
    if (reply.turn.finalReasoning) {
      reply.roundReasonings.set(Math.max(round, reply.turn.steps.length), reply.turn.finalReasoning);
    }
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

  function resetConversationDraft() {
    invalidateFileReads();
    cancelEdit({ restoreDraft: true });
    pendingAttachments = [];
    queuedMessage = null;
    concealed = null;
  }

  function loadConversation(conversation, { connection = null, preserveScrollTop = null, resume = false } = {}) {
    detachActiveStream();
    if (!resume) resetConversationDraft();
    turns = messagesToTurns(conversation?.messages || []);
    for (const t of turns) {
      if (t.usageRaw) t.usage = formatTurnUsage(t.usageRaw);
    }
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

  function attachActiveRun(conversation, activeRun, { connection = null, preserveScrollTop = null, resume = false } = {}) {
    if (!activeRun || activeRun.status !== "running") {
      loadConversation(conversation, { connection, preserveScrollTop, resume });
      return;
    }
    detachActiveStream();
    if (!resume) resetConversationDraft();
    turns = messagesToTurns(conversation?.messages || [], { preserveActiveWaiting: true });
    for (const t of turns) {
      if (t.usageRaw) t.usage = formatTurnUsage(t.usageRaw);
    }
    undoState = null;
    setIssue(null);

    let liveTurn = turns.length ? turns[turns.length - 1] : null;
    if (!liveTurn || liveTurn.state !== "waiting") {
      liveTurn = {
        prompt: activeRun.prompt || "",
        attachments: normalizeStoredAttachments(activeRun.attachments),
        answer: "",
        reasoning: "",
        finalReasoning: "",
        steps: [],
        state: "waiting",
        error: "",
        usage: "",
        usageRaw: null,
        thinkingDurationMs: null,
      };
      turns.push(liveTurn);
    }

    const reply = {
      serverManaged: true,
      queued: queuedMessage,
      fromComposer: false,
      runId: activeRun.run_id,
      conversationId: activeRun.conversation_id || conversation?.id || null,
      lastSeq: Number.isInteger(activeRun.seq) ? activeRun.seq : 0,
      currentRound: 0,
      lastReasoningRound: null,
      lastContentRound: -1,
      roundReasoning: "",
      roundReasonings: new Map(),
      thinkingStarted: null,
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
    notifyActivityPhase(reply);
    if (typeof onRunStateChange === "function") {
      onRunStateChange({ conversationId: reply.conversationId, runId: reply.runId, active: true });
    }
    connectRunStream(reply);
  }

  function clearForFreshChat({ keepDraft = false } = {}) {
    invalidateFileReads();
    detachActiveStream();
    cancelEdit({ restoreDraft: false, focusInput: false, announceCancel: false });
    queuedMessage = null;
    const draft = composer.getValue();
    if (!keepDraft) pendingAttachments = [];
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

  function finishRunningTools(turn, message) {
    for (const step of turn.steps || []) {
      for (const result of step.results || []) {
        if (result.status === "running") {
          Object.assign(result, { status: "done", ok: false, unmatched: true, error: message });
        }
      }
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
    finishRunningTools(turn, state === "stopped" || state === "cancelled" ? "Stopped." : (error || "Interrupted."));
    if (reply.serverManaged && turn.usageRaw && typeof turn.usageRaw === "object") {
      turn.usage = formatTurnUsage(turn.usageRaw);
    } else {
      turn.usageRaw = buildUsageRecord(reply);
      turn.usage = formatTurnUsage(turn.usageRaw);
    }
    if (turn.thinkingDurationMs == null && !turn.answer && (turn.reasoning || turn.finalReasoning) && Number.isFinite(reply.thinkingStarted)) {
      turn.thinkingDurationMs = Math.max(0, Math.round(performance.now() - reply.thinkingStarted));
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
      if (reply.fromComposer !== false && !composer.getValue() && !pendingAttachments.length && !pendingReads) {
        const restore = (state !== "complete" && !reply.serverManaged) ||
          ((state === "cancelled" || state === "stopped") && !turn.answer.trim());
        if (restore) {
          composer.setValue(reply.draft);
          pendingAttachments = reply.attachments.slice();
        } else if (reply.priorEditing) {
          composer.setValue(reply.priorEditing.savedDraft);
          pendingAttachments = reply.priorEditing.savedAttachments.slice();
        }
      }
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

    if (state === "complete" && queuedMessage && queuedMessage === reply.queued) {
      executeSubmission({
        prompt: queuedMessage.prompt,
        draft: queuedMessage.prompt,
        attachments: queuedMessage.attachments,
        fromComposer: false,
        fromQueue: true,
      });
    }
  }

  function handleRejectedSubmission(reply, { status, detail }) {
    if (activeReply !== reply) return;

    const focused = document.activeElement;
    activeReply = null;
    clearReconnectTimer(reply);
    cancelAnimationFrame(reply.frame);

    const draftFree = !composer.getValue() && !pendingAttachments.length && !pendingReads;
    const canRestoreEdit = draftFree && status !== 401 && !(status === 409 && detail?.type === "model_changed");
    if (Array.isArray(reply.rollbackTurns)) {
      turns = reply.rollbackTurns;
      chatView.renderAll(turns, { connection: getConnection() });
      if (canRestoreEdit && reply.priorEditing && reply.priorEditing.turnIndex < turns.length) {
        editingState = { ...reply.priorEditing };
        if (typeof chatView.setEditingTurn === "function") {
          chatView.setEditingTurn(editingState.turnIndex);
        }
      }
    } else {
      turns.pop();
      chatView.updateScroll(() => {
        if (typeof chatView.removeTurnView === "function") {
          chatView.removeTurnView(reply.view);
        } else {
          reply.view?.prompt?.remove();
          reply.view?.reply?.remove();
        }
      });
    }
    if ((reply.fromComposer || reply.fromQueue) && draftFree) {
      composer.setValue(reply.draft);
      pendingAttachments = reply.attachments.slice();
    } else if ((reply.fromQueue || reply.fromComposer) && !draftFree && !queuedMessage) {
      queuedMessage = { prompt: reply.draft, attachments: reply.attachments.slice() };
    }

    let nextIssue = null;
    let recovery = composer.input;
    if (status === 0) {
      onConnectionChange("offline", "Lost connection to server.");
      recovery = authGate.reconnectBtn;
    } else if (status === 401) {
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
    } else if (detail?.type === "vision_not_supported") {
      nextIssue = { message: detail?.message || "Active model does not support images." };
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

  function handleConnectionFailure(reply) {
    // Until the server accepts a rewind, the original messages are still authoritative.
    if (reply.rollbackTurns) {
      handleRejectedSubmission(reply, { status: 0 });
      return;
    }
    onConnectionChange("offline", "Lost connection to server.");
    settleReply(reply, "interrupted", "Could not reach server.");
  }

  function handleRunEvent(reply, { id, event, data }) {
    if (activeReply !== reply || reply.detached) return;
    if (!data || typeof data !== "object") return;
    if (Number.isInteger(id) && id <= reply.lastSeq &&
        (event === "delta" || event === "tool_start" || event === "tool_result")) return;
    if (Number.isInteger(id) && id > reply.lastSeq) {
      reply.lastSeq = id;
      reply.reconnectAttempts = 0;
    }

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
        notifyActivityPhase(reply);
      }
      return;
    }

    if (event === "delta") {
      const round = Number.isInteger(data.round) ? data.round : reply.currentRound;
      if (data.channel === "reasoning" && typeof data.text === "string") {
        if (!reply.roundReasonings) reply.roundReasonings = new Map();
        if (reply.thinkingStarted == null) reply.thinkingStarted = performance.now();
        const prevRoundText = reply.roundReasonings.get(round) || "";
        const nextRoundText = prevRoundText + data.text;
        reply.roundReasonings.set(round, nextRoundText);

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
        if (round < reply.turn.steps.length) {
          reply.turn.steps[round].reasoning = nextRoundText;
        } else {
          reply.turn.finalReasoning = nextRoundText;
        }
        reply.last = performance.now();
        if (reply.first === null) reply.first = reply.last;
        notifyActivityPhase(reply);
        schedulePaint(reply);
      } else if (data.channel === "content" && typeof data.text === "string") {
        if (data.text && reply.turn.thinkingDurationMs == null && reply.thinkingStarted != null && (reply.turn.reasoning || reply.turn.finalReasoning)) {
          reply.turn.thinkingDurationMs = Math.max(0, Math.round(performance.now() - reply.thinkingStarted));
        }
        if (round > reply.lastContentRound) {
          reply.turn.answer = "";
          reply.lastContentRound = round;
        }
        reply.currentRound = round;
        reply.turn.answer += data.text;
        reply.last = performance.now();
        if (reply.first === null) reply.first = reply.last;
        notifyActivityPhase(reply);
        schedulePaint(reply);
      }
      return;
    }

    if (event === "tool_start") {
      const stepIdx = Number.isInteger(data.step_index) ? data.step_index : reply.turn.steps.length;
      if (stepIdx < 0 || stepIdx > reply.turn.steps.length) return;
      const createdNewStep = stepIdx >= reply.turn.steps.length;
      while (reply.turn.steps.length <= stepIdx) {
        const idx = reply.turn.steps.length;
        const stepReasoning = reply.roundReasonings?.get(idx) || (idx === stepIdx ? (reply.turn.finalReasoning || "") : "");
        reply.turn.steps.push({ content: "", reasoning: stepReasoning, tool_calls: [], results: [] });
      }
      if (createdNewStep) {
        reply.turn.steps[stepIdx].content = reply.turn.answer;
        reply.turn.finalReasoning = "";
        reply.roundReasoning = "";
      }
      const step = reply.turn.steps[stepIdx];
      const callId = data.call_id || `call_${step.results.length}`;
      const argsStr = typeof data.arguments === "string" ? data.arguments : JSON.stringify(data.arguments || {});
      if (!step.tool_calls.some((call) => call.id === callId)) {
        step.tool_calls.push({
          id: callId,
          type: "function",
          function: { name: data.name || "tool", arguments: argsStr },
        });
      }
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
      notifyActivityPhase(reply);
      onTurnProgress?.(turns, { serverManaged: true });
      return;
    }

    if (event === "tool_result") {
      const stepIdx = Number.isInteger(data.step_index) ? data.step_index : Math.max(0, reply.turn.steps.length - 1);
      if (stepIdx < 0 || stepIdx > reply.turn.steps.length) return;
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
      notifyActivityPhase(reply);
      onTurnProgress?.(turns, { serverManaged: true });
      return;
    }

    if (event === "usage" && data.usage && typeof data.usage === "object") {
      reply.usage = data.usage;
      reply.turn.usageRaw = data.usage;
      reply.turn.usage = formatTurnUsage(data.usage);
      return;
    }

    if (event === "done" || event === "cancelled" || event === "error") {
      if (data.usage && typeof data.usage === "object") {
        reply.usage = data.usage;
        reply.turn.usageRaw = data.usage;
      }
      if (reply.currentRound >= reply.turn.steps.length) {
        const trailing = reply.roundReasonings?.get(reply.currentRound) || reply.roundReasoning || "";
        if (trailing) reply.turn.finalReasoning = trailing;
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
      settleReply(reply, "interrupted", "Lost connection to the reply.");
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
    if (activeReply !== reply || !reply.runId || reply.detached || reply.cancelRequested || reply.streamActive) return;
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
        interruptActiveStream();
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
              attachActiveRun(conv, conv.active_run, { resume: true });
            } else {
              loadConversation(conv, { resume: true });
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

  async function startServerManagedRun(reply, { priorTurns, prompt, attachments = [], systemPrompt, maxTokens, effort, openaiTools, rewindToTurn = null }) {
    try {
      const convId = typeof ensureConversation === "function" ? await ensureConversation() : null;
      if (activeReply !== reply || reply.detached || reply.cancelRequested) return;
      if (!convId) {
        reply.serverManaged = false;
        await runAgentLoop(reply, { priorTurns, prompt, attachments, systemPrompt, maxTokens, effort, openaiTools });
        return;
      }

      const enabledConns = typeof getEnabledConnectors === "function" ? getEnabledConnectors() : null;
      const payload = {
        prompt,
        model: identity.model,
        tools_enabled: Array.isArray(enabledConns) ? enabledConns.length > 0 : Boolean(getToolsEnabled()),
      };
      if (Array.isArray(enabledConns)) payload.enabled_connectors = enabledConns;
      const cleanAtts = (attachments || []).map(sanitizeAttachmentForSend).filter(Boolean);
      if (cleanAtts.length) payload.attachments = cleanAtts;
      if (Number.isInteger(rewindToTurn) && rewindToTurn >= 0) {
        payload.rewind_to_turn = rewindToTurn;
      }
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
      if (snap.status && snap.status !== "running") {
        settleReply(reply, terminalStateFromRun(snap.status, snap.finish_reason, reply.turn.answer), snap.error || "");
        return;
      }
      paintNow(reply);
      notifyActivityPhase(reply);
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
        await runAgentLoop(reply, { priorTurns, prompt, attachments, systemPrompt, maxTokens, effort, openaiTools });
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
        handleConnectionFailure(reply);
        return;
      }
      settleReply(reply, "interrupted", err?.message || "");
    }
  }

  async function runAgentLoop(reply, { priorTurns, prompt, attachments = [], systemPrompt, maxTokens, effort, openaiTools }) {
    const roundMessages = [];
    let accumulatedReasoning = "";
    let anyStreamStarted = false;
    const userContent = formatAttachmentUserContent(prompt, attachments);

    try {
      for (let round = 0; round <= MAX_TOOL_ROUNDS + 1; round++) {
        if (activeReply !== reply || reply.abort.signal.aborted) return;

        const baseHistory = buildConversationHistory(priorTurns, systemPrompt);
        const request = {
          model: identity.model,
          messages: [...baseHistory, { role: "user", content: userContent }, ...roundMessages],
          stream: true,
          stream_options: { include_usage: true },
        };
        if (effort) request.reasoning_effort = effort;
        if (Number.isSafeInteger(maxTokens) && maxTokens > 0) request.max_tokens = maxTokens;
        // Keep `tools` identical on every round so KV prefix caching stays warm
        // and server parsers still intercept any stray final-round tool call.
        if (Array.isArray(openaiTools) && openaiTools.length > 0) {
          request.tools = openaiTools;
          request.tool_choice = "auto";
        }

        const response = await api.streamChat(request, { signal: reply.abort.signal });
        if (activeReply !== reply || reply.abort.signal.aborted) return;

        if (!response.ok) {
          if (round === 0) {
            await rejectRequest(reply, response);
          } else if (response.status === 401) {
            interruptActiveStream();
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

        if (!anyStreamStarted) onTurnStart?.(turns);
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
              if (typeof content === "string" && content) {
                if (reply.turn.thinkingDurationMs == null && reply.thinkingStarted != null && (reply.turn.reasoning || reply.turn.finalReasoning)) {
                  reply.turn.thinkingDurationMs = Math.max(0, Math.round(performance.now() - reply.thinkingStarted));
                }
                roundContent += content;
                reply.turn.answer = roundContent;
              }
              if (typeof reasoning === "string" && reasoning) {
                if (reply.thinkingStarted == null) reply.thinkingStarted = performance.now();
                roundReasoning += reasoning;
                reply.turn.finalReasoning = roundReasoning;
                reply.turn.reasoning = accumulatedReasoning
                  ? `${accumulatedReasoning}\n\n${roundReasoning}`
                  : roundReasoning;
              }
              if (!content && !reasoning) continue;
              reply.last = performance.now();
              if (reply.first === null) reply.first = reply.last;
              notifyActivityPhase(reply);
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
        const emittedTools = calls.length > 0 && (roundReason === "tool_calls" || !roundContent.trim());

        if (!emittedTools) {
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

        if (round >= MAX_TOOL_ROUNDS) {
          reply.turn.answer = "";
          if (round === MAX_TOOL_ROUNDS) {
            const rejectedStepMsg = {
              role: "assistant",
              content: roundContent || null,
              tool_calls: calls,
            };
            if (roundReasoning) rejectedStepMsg.reasoning_content = roundReasoning;
            roundMessages.push(rejectedStepMsg);
            for (const call of calls) {
              roundMessages.push({
                role: "tool",
                tool_call_id: call.id,
                name: call.function.name,
                content: TOOL_LIMIT_REJECTED_CONTENT,
              });
            }
            paintNow(reply);
            continue;
          }
          settleReply(reply, "error", "Tool limit reached before a final answer was produced.");
          return;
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
        reply.turn.finalReasoning = "";
        reply.turn.answer = "";
        paintNow(reply);
        notifyActivityPhase(reply);

        let authRejected = false;
        await Promise.all(
          calls.map(async (call, idx) => {
            if (activeReply !== reply || reply.abort.signal.aborted) return;
            const target = step.results[idx];
            try {
              if (!openaiTools?.some((tool) => tool?.function?.name === call.function.name)) {
                throw new Error("Tool is disabled for this message.");
              }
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
            notifyActivityPhase(reply);
          }),
        );

        if (activeReply !== reply || reply.abort.signal.aborted) return;
        if (authRejected) {
          interruptActiveStream();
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
        const isLastAllowedToolRound = round === MAX_TOOL_ROUNDS - 1;
        for (let ri = 0; ri < step.results.length; ri++) {
          const res = step.results[ri];
          const isFinalToolMsg = isLastAllowedToolRound && ri === step.results.length - 1;
          roundMessages.push({
            role: "tool",
            tool_call_id: res.call_id,
            name: res.name,
            content: isFinalToolMsg ? `${res.content}${FINAL_TOOL_ROUND_NOTICE}` : res.content,
          });
        }

        if (typeof onTurnProgress === "function") onTurnProgress(turns);
      }
    } catch (error) {
      if (activeReply !== reply || reply.abort.signal.aborted) return;
      if (error?.name === "AbortError") return;
      if (!anyStreamStarted && error instanceof TypeError) {
        handleConnectionFailure(reply);
      } else {
        const msg = error instanceof SyntaxError || error instanceof TypeError ? "" : error.message;
        settleReply(reply, "interrupted", msg);
      }
    }
  }

  function executeSubmission({
    prompt,
    draft,
    attachments = [],
    rewindToTurn = null,
    fromComposer = true,
    fromQueue = false,
    priorEditing = null,
  }) {
    const text = String(prompt || "").trim();
    const cleanAtts = normalizeStoredAttachments(attachments);
    if ((!text && !cleanAtts.length) || activeReply || concealed || (fromComposer && pendingReads) ||
        getConnection() !== "ready" || !identity || isActionInFlight()) return false;
    const visionSupported = typeof getVisionSupported === "function" ? getVisionSupported() : null;
    if (visionSupported === false && cleanAtts.some((a) => a.kind === "image")) {
      setIssue({ message: "Active model does not support images." });
      return false;
    }
    if (!settingsDrawer.validateBudget()) {
      onOpenBudget();
      return false;
    }

    const isRewind = Number.isInteger(rewindToTurn);
    if (isRewind && (rewindToTurn < 0 || rewindToTurn > turns.length)) return false;
    if (fromQueue) queuedMessage = null;

    announce("");
    const { maxTokens, systemPrompt } = settingsDrawer.getChatOptions();
    const effort = typeof getActiveEffort === "function" ? getActiveEffort() : "";
    const openaiTools = typeof getActiveTools === "function" ? getActiveTools() : [];
    const rollbackTurns = isRewind ? turns.slice() : null;
    const priorTurns = isRewind ? turns.slice(0, rewindToTurn) : turns.slice();

    if (editingState) {
      editingState = null;
      if (typeof chatView.setEditingTurn === "function") {
        chatView.setEditingTurn(null);
      }
    }

    const sendWasFocused = document.activeElement === composer.sendBtn;
    const turn = {
      prompt: text,
      attachments: cleanAtts,
      answer: "",
      reasoning: "",
      finalReasoning: "",
      steps: [],
      state: "waiting",
      error: "",
      usage: "",
      usageRaw: null,
      thinkingDurationMs: null,
    };
    const hasComplete = priorTurns.some((t) => t.state === "complete");
    let view;
    chatView.updateScroll(() => {
      if (isRewind) {
        if (typeof chatView.truncateFrom === "function") {
          chatView.truncateFrom(rewindToTurn);
        } else {
          chatView.renderAll(priorTurns, { connection: getConnection() });
        }
      }
      view = chatView.appendTurn(turn, hasComplete, priorTurns.length);
    });
    if (isRewind) {
      turns = priorTurns.concat(turn);
    } else {
      turns.push(turn);
    }

    const useRuns = Boolean(isConversationsAvailable() && isRunsAvailable() && typeof ensureConversation === "function");
    activeReply = {
      serverManaged: useRuns,
      runId: null,
      conversationId: null,
      rewindToTurn: isRewind ? rewindToTurn : null,
      rollbackTurns,
      fromComposer,
      fromQueue,
      priorEditing,
      attachments: cleanAtts,
      lastSeq: 0,
      currentRound: 0,
      lastReasoningRound: null,
      lastContentRound: -1,
      roundReasoning: "",
      roundReasonings: new Map(),
      thinkingStarted: null,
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
    if (fromComposer) {
      pendingAttachments = [];
      composer.setValue("");
    }
    sync();
    saveChat();
    saveDraft();
    if (sendWasFocused) composer.stopBtn.focus({ preventScroll: true });

    if (useRuns) {
      startServerManagedRun(activeReply, {
        priorTurns,
        prompt: text,
        attachments: cleanAtts,
        systemPrompt,
        maxTokens,
        effort,
        openaiTools,
        rewindToTurn: isRewind ? rewindToTurn : null,
      });
    } else {
      runAgentLoop(activeReply, {
        priorTurns,
        prompt: text,
        attachments: cleanAtts,
        systemPrompt,
        maxTokens,
        effort,
        openaiTools,
      });
    }
    return true;
  }

  function submit() {
    const draft = composer.getValue();
    const text = draft.trim();
    const atts = pendingAttachments.slice();
    if ((!text && !atts.length) || activeReply || getConnection() !== "ready" || !identity || isActionInFlight()) return;
    const priorEditing = editingState ? { ...editingState } : null;
    const rewindToTurn = priorEditing ? priorEditing.turnIndex : null;
    executeSubmission({
      prompt: text,
      draft,
      attachments: atts,
      rewindToTurn,
      fromComposer: true,
      priorEditing,
    });
  }

  function retryTurn(turnIndex) {
    if (activeReply || concealed || getConnection() !== "ready" || !identity || isActionInFlight()) return false;
    if (!Number.isInteger(turnIndex) || turnIndex < 0 || turnIndex >= turns.length) return false;
    if (editingState) {
      cancelEdit({ restoreDraft: true, focusInput: false, announceCancel: false });
    }
    const target = turns[turnIndex];
    const promptText = target?.prompt || "";
    const targetAtts = normalizeStoredAttachments(target?.attachments);
    if (!promptText.trim() && !targetAtts.length) return false;
    return executeSubmission({
      prompt: promptText,
      draft: promptText,
      attachments: targetAtts,
      rewindToTurn: turnIndex,
      fromComposer: false,
      priorEditing: null,
    });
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

    // An in-flight start request must return its ID before we can cancel the run.
    if (!reply.serverManaged) reply.abort?.abort();
    settleReply(reply, "stopped");
  }

  function startNewChat(keepDraft = false) {
    if (concealed || isActionInFlight()) return;
    if (isConversationsAvailable()) {
      clearForFreshChat({ keepDraft });
      if (typeof onConversationCleared === "function") onConversationCleared();
      announce("New chat.");
      return;
    }
    if (turns.length === 0 && !composer.getValue() && !pendingAttachments.length && !pendingReads && !sendIssue) return;
    invalidateFileReads();
    if (editingState) {
      cancelEdit({ restoreDraft: false, focusInput: false, announceCancel: false });
    }
    queuedMessage = null;
    const restoreReply = activeReply && !composer.getValue() && !pendingAttachments.length;
    const draft = restoreReply ? activeReply.draft : composer.getValue();
    const attachments = restoreReply ? activeReply.attachments || [] : pendingAttachments;
    const before = activeReply ? turns.slice(0, -1).concat({ ...activeReply.turn, state: "stopped" }) : turns;
    if (activeReply) finishRunningTools(before.at(-1), "Stopped.");
    undoState = { turns: before, draft, attachments, issue: sendIssue, scroll: chatView.logEl.scrollTop };
    detachActiveStream();
    pendingAttachments = keepDraft ? attachments.slice() : [];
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
    invalidateFileReads();
    cancelEdit({ restoreDraft: false, focusInput: false, announceCancel: false });
    turns = undoState.turns;
    pendingAttachments = normalizeStoredAttachments(undoState.attachments);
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
    suspend,
    abortActive,
    beginEditTurn,
    beginEditLastTurn,
    cancelEdit,
    addAttachments,
    removeAttachment,
    clearAttachments,
    queueCurrentDraft,
    editQueuedMessage,
    clearQueuedMessage,
    retryTurn,
    submit,
    stop,
    startNewChat,
    restoreUndo,
    onDraftInput,
    getIdentity: () => identity,
    getTurns: () => turns,
    getAttachments: () => pendingAttachments.slice(),
    getQueuedMessage: () => queuedMessage,
    getStoredMessages: () => turnsToMessages(turns, { forStorage: true }),
    getTurnCount: () => turns.length,
    isStreaming: () => activeReply !== null,
    isEditing: () => editingState !== null,
    getEditingTurnIndex: () => (editingState ? editingState.turnIndex : null),
  };
}
