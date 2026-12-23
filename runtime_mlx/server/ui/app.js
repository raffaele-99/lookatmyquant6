import { ApiError, createApiClient } from "./lib/api.js";
import { createChatController } from "./lib/chat_session.js";
import { downloadTextFile, releaseDownloads } from "./lib/dom.js";
import {
  exportConversationMarkdown,
  fmtBytes,
  fmtPhase,
  isTransitionPhase,
  normalizeEffortForModel,
  shortModelName,
} from "./lib/format.js";
import { attachTactilePress, createGestureRouter } from "./lib/gestures.js";
import { turnsToMessages } from "./lib/sse.js";
import {
  AUTH_KEY,
  LEGACY_AUTH_KEY,
  applyTheme,
  canSendAuthKey,
  loadPrefs,
  readActiveChatId,
  readSession,
  readSessionJSON,
  saveActiveChatId,
  savePrefs,
  writeSession,
} from "./lib/storage.js";
import { createStore } from "./lib/store.js";
import { createViewportController, observeReducedMotion, prefersReducedMotion } from "./lib/viewport.js";
import { createConfirmDialog, createToastHost } from "./primitives/index.js";
import { createAuthGate } from "./views/auth_gate.js";
import { createChatView } from "./views/chat_view.js";
import { createChatsDrawer } from "./views/chats_drawer.js";
import { createComposer } from "./views/composer.js";
import { createMemoryDrawer } from "./views/memory_drawer.js";
import { createModelsDrawer } from "./views/models_drawer.js";
import { createSettingsDrawer } from "./views/settings_drawer.js";
import { createTopbar } from "./views/topbar.js";

const POLL_TRANSITION_MS = 700;
const POLL_TELEMETRY_MS = 3500;
const POLL_IDLE_MS = 10000;
const CONVERSATIONS_PAGE_SIZE = 50;

const canSendKey = canSendAuthKey();
let acceptedAuth = canSendKey ? readSessionJSON(AUTH_KEY) : null;
let authSaved = true;
let prefs = loadPrefs();
applyTheme(prefs.theme);

let checkNonce = 0;
const refreshVersions = { tools: 0, integrations: 0, settings: 0 };
let plannedSwitch = false;
let pollTimer = null;
let pollAbort = null;
let searchAbort = null;
let sysPromptTimer = null;
let convSessionNonce = 0;
let persistChain = Promise.resolve();
let runsSupported = null; // null = probe/auto, true = supported, false = fallback

let gestureRouter = null;
let viewportController = null;
let tactilePress = null;
let unsubReducedMotion = null;
let dropCleanups = [];
let backgroundReady = false;
let suspended = false;
let persistedResumeChatId = null;
let persistedScrollTop = null;

const appShellEl = document.getElementById("app");
const composerRootEl = document.getElementById("composer-root");

const store = createStore({
  connection: "checking",
  gateMessage: "Connecting…",
  showKeyInput: false,
  status: null,
  catalog: null,
  catalogLoading: false,
  catalogError: null,
  settings: null,
  managementAvailable: false,
  toolsInfo: null,
  toolsAvailable: false,
  toolsEnabled: typeof prefs.toolsEnabled === "boolean" ? prefs.toolsEnabled : false,
  enabledConnectors: prefs.enabledConnectors,
  integrations: null,
  integrationsAvailable: false,
  visionSupported: null,
  activeEffort: prefs.effort || "",
  conversationsAvailable: false,
  conversations: [],
  conversationsTotal: 0,
  conversationsLoading: false,
  activeConversationId: null,
  identity: null,
  modelContext: null,
  isStreaming: false,
  canUndo: false,
  concealed: false,
  turnCount: 0,
  hasDraft: false,
  editingTurnIndex: null,
  attachments: [],
  queuedMessage: null,
  showReadReply: false,
  actionInFlight: false,
});

const confirmDialog = createConfirmDialog();
const toasts = createToastHost(document.getElementById("toast-root"));

const authGate = createAuthGate(document.getElementById("gate-root"), {
  canSendKey,
  initialKey: canSendKey ? (acceptedAuth?.key || readSession(LEGACY_AUTH_KEY)) : "",
  onKeyInput: () => {
    ++checkNonce;
    stopPolling();
    abortSearch();
    setConnection("key", "Enter your API key to connect.", true);
  },
  onReconnect: () => {
    if (store.get().connection !== "checking") connect();
  },
  onOpenModels: () => openDrawer("models"),
});

const api = createApiClient({
  getAuthKey: () => authGate.getKeyValue(),
  canSendKey,
});

const chatView = createChatView(document.getElementById("log"), {
  onStartFreshWithDraft: () => chat.startNewChat(true),
  onOpenBudget: () => openSettingsBudget(),
  onEditTurn: (turnIndex) => chat.beginEditTurn(turnIndex),
  onRetryTurn: (turnIndex) => chat.retryTurn(turnIndex),
  onForkTurn: (turnIndex) => handleForkConversation(turnIndex),
  onScrollStateChange: (scrolledUp) => store.set({ showReadReply: scrolledUp }),
});

const composer = createComposer(composerRootEl, {
  onSubmit: () => chat.submit(),
  onInput: () => {
    chat.onDraftInput();
    viewportController?.sync();
  },
  onStop: () => chat.stop(),
  onReadReply: () => chatView.scrollToLatestReply(),
  onStartFreshWithDraft: () => chat.startNewChat(true),
  onOpenModels: () => openDrawer("models"),
  onEffortChange: (effort) => handleEffortChange(effort),
  onToggleTools: () => handleToggleTools(),
  onToggleConnector: (name) => handleToggleConnector(name),
  onCancelEdit: () => chat.cancelEdit({ restoreDraft: true, focusInput: true, announceCancel: true }),
  onEditLastTurn: () => chat.beginEditLastTurn(),
  onQueueSubmit: () => chat.queueCurrentDraft(),
  onEditQueued: () => chat.editQueuedMessage(),
  onClearQueued: () => chat.clearQueuedMessage(),
  onAttachFiles: (files) => chat.addAttachments(files),
  onRemoveAttachment: (id) => chat.removeAttachment(id),
  onProgrammaticValue: () => viewportController?.sync(),
});

const topbar = createTopbar(document.getElementById("topbar-root"), {
  onOpenChats: () => openDrawer("chats"),
  onOpenMemory: () => openDrawer("memory"),
  onOpenSettings: () => openDrawer("settings"),
  onNewChat: () => chat.startNewChat(false),
  onUndo: () => chat.restoreUndo(),
});

const chatsDrawer = createChatsDrawer({
  confirmDialog,
  onSelectChat: (id) => handleSelectConversation(id),
  onNewChat: () => chat.startNewChat(false),
  onPinChat: (id, pinned) => handlePinConversation(id, pinned),
  onRenameChat: (id, title) => handleRenameConversation(id, title),
  onDeleteChat: (id) => handleDeleteConversation(id),
  onSearch: (q) => refreshConversations({ q, offset: 0, append: false }),
  onLoadMore: (q) => refreshConversations({ q, offset: store.get().conversations.length, append: true }),
  onClose: () => abortSearch(),
});

const memoryDrawer = createMemoryDrawer({
  onUnload: () => handleUnloadModel(),
  onOpenModels: () => openDrawer("models"),
  onRefresh: () => pollStatusOnce(),
  onClose: () => scheduleNextPoll(),
});

const modelsDrawer = createModelsDrawer({
  confirmDialog,
  onLoadModel: (payload, displayName) => handleLoadModel(payload, displayName),
  onUnloadModel: () => handleUnloadModel(),
  onRefreshCatalog: () => refreshCatalog(),
  onOpenMemory: () => openDrawer("memory"),
  onClose: () => scheduleNextPoll(),
});

const settingsDrawer = createSettingsDrawer({
  initialPrefs: prefs,
  confirmDialog,
  onPatchSettings: (patch) => handlePatchSettings(patch),
  onClearCache: () => handleClearCache(),
  onPatchIntegrations: (patch) => handlePatchIntegrations(patch),
  onTestIntegration: (payload) => handleTestIntegration(payload),
  onOpenModels: () => openDrawer("models"),
  onExportChat: () => handleExportConversation(),
  onPrefsChange: (partial) => {
    prefs = { ...prefs, ...partial };
    if ("theme" in partial) applyTheme(prefs.theme);
    savePrefs(prefs);
    if ("systemPrompt" in partial) {
      scheduleSystemPromptPatch(partial.systemPrompt);
    }
  },
  onClose: () => {},
});

document.getElementById("overlays-root").replaceChildren(
  chatsDrawer.el,
  memoryDrawer.el,
  modelsDrawer.el,
  settingsDrawer.el,
  confirmDialog.el,
);

function anyOtherDrawerActiveForEdge() {
  return chatsDrawer.isOpen() ||
    memoryDrawer.isActive() ||
    modelsDrawer.isActive() ||
    settingsDrawer.isActive();
}

function mountInteractiveControllers() {
  if (!gestureRouter) {
    gestureRouter = createGestureRouter({
      doc: document,
      blocked: () => Boolean(confirmDialog.el.open),
      reducedMotion: () => prefersReducedMotion(),
    });
  }

  chatsDrawer.attachGestures({
    router: gestureRouter,
    edge: {
      root: chatView.logEl,
      canStart: () => {
        const state = store.get();
        return state.conversationsAvailable &&
          state.connection !== "key" &&
          !state.concealed &&
          !confirmDialog.el.open &&
          !composer.hasOpenPopover() &&
          !anyOtherDrawerActiveForEdge();
      },
      prepare: () => chatsDrawer.preview(store.get()),
      commit: () => openDrawer("chats"),
      cancel: () => chatsDrawer.cancelPreview(),
    },
  });
  memoryDrawer.attachGestures({ router: gestureRouter });
  modelsDrawer.attachGestures({ router: gestureRouter });
  settingsDrawer.attachGestures({ router: gestureRouter });

  if (!viewportController) {
    viewportController = createViewportController({
      win: window,
      shell: appShellEl,
      dock: composerRootEl,
      form: composer.form,
      input: composer.input,
      log: chatView.logEl,
      tail: chatView.tailEl,
      popover: composer.effortPanel,
      updateScroll: (fn) => chatView.updateScroll(fn),
    });
  }

  if (!tactilePress) {
    tactilePress = attachTactilePress({
      root: document,
      reducedMotion: () => prefersReducedMotion(),
    });
  }

  if (!unsubReducedMotion && typeof observeReducedMotion === "function") {
    unsubReducedMotion = observeReducedMotion((reduced) => {
      if (reduced) {
        gestureRouter?.reset();
      }
      chatView.setReducedMotion(Boolean(reduced));
      composer.setReducedMotion(Boolean(reduced));
      chatsDrawer.setReducedMotion(Boolean(reduced));
    });
  }

  if (appShellEl && !dropCleanups.length) {
    let dragDepth = 0;
    const canDrop = () => {
      const state = store.get();
      return state.connection === "ready" &&
        !state.concealed &&
        !state.actionInFlight &&
        !confirmDialog.el.open &&
        !anyOtherDrawerActiveForEdge();
    };
    const hasFiles = (e) => {
      const types = e.dataTransfer?.types;
      return Boolean(types && Array.from(types).includes("Files"));
    };
    const onDragEnter = (e) => {
      if (!hasFiles(e) || !canDrop()) return;
      e.preventDefault();
      dragDepth++;
      composer.setDragOver(true);
    };
    const onDragOver = (e) => {
      if (!hasFiles(e) || !canDrop()) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    };
    const onDragLeave = (e) => {
      if (!dragDepth) return;
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) composer.setDragOver(false);
    };
    const onDrop = (e) => {
      dragDepth = 0;
      composer.setDragOver(false);
      if (!canDrop()) return;
      const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
      if (!files.length) return;
      e.preventDefault();
      chat.addAttachments(files);
    };
    appShellEl.addEventListener("dragenter", onDragEnter);
    appShellEl.addEventListener("dragover", onDragOver);
    appShellEl.addEventListener("dragleave", onDragLeave);
    appShellEl.addEventListener("drop", onDrop);
    dropCleanups.push(() => {
      composer.setDragOver(false);
      appShellEl.removeEventListener("dragenter", onDragEnter);
      appShellEl.removeEventListener("dragover", onDragOver);
      appShellEl.removeEventListener("dragleave", onDragLeave);
      appShellEl.removeEventListener("drop", onDrop);
    });
  }
}

function unmountInteractiveControllers() {
  while (dropCleanups.length) {
    dropCleanups.pop()();
  }
  if (unsubReducedMotion) {
    unsubReducedMotion();
    unsubReducedMotion = null;
  }
  if (tactilePress) {
    tactilePress.destroy();
    tactilePress = null;
  }
  if (viewportController) {
    viewportController.destroy();
    viewportController = null;
  }
  chatsDrawer.destroy();
  memoryDrawer.destroy();
  modelsDrawer.destroy();
  settingsDrawer.destroy();
  if (gestureRouter) {
    gestureRouter.destroy();
    gestureRouter = null;
  }
}

function getAvailableEfforts(state = store.get()) {
  if (Array.isArray(state.status?.available_reasoning_efforts) && state.status.available_reasoning_efforts.length) {
    return state.status.available_reasoning_efforts;
  }
  if (Array.isArray(state.settings?.available_reasoning_efforts) && state.settings.available_reasoning_efforts.length) {
    return state.settings.available_reasoning_efforts;
  }
  return ["off", "low", "high", "xhigh"];
}

function getServerDefaultEffort(state = store.get()) {
  return state.status?.reasoning_effort || state.settings?.reasoning_effort || "high";
}

function resolveRequestEffort() {
  const state = store.get();
  if (!state.activeEffort) return "";
  return normalizeEffortForModel(state.activeEffort, getAvailableEfforts(state));
}

function connectorForToolEntry(entry) {
  if (typeof entry?.connector === "string" && entry.connector) return entry.connector;
  const name = String(entry?.name || entry?.function?.name || "");
  if (name.startsWith("mail_")) return "mail";
  if (name.startsWith("files_")) return "folders";
  return "web";
}

function getAvailableConnectors(state = store.get()) {
  const info = state.toolsInfo;
  if (!state.toolsAvailable || !info) return [];
  const entries = Array.isArray(info.tools) && info.tools.length ? info.tools : info.openai_tools;
  return ["web", "mail", "folders"].filter((key) => {
    const entry = info.connectors?.[key];
    if (typeof entry === "boolean") return entry;
    if (typeof entry?.available === "boolean") return entry.available;
    return entries.some((t) => t && t.available !== false && connectorForToolEntry(t) === key);
  });
}

function getEnabledConnectors(state = store.get()) {
  const avail = getAvailableConnectors(state);
  if (!avail.length) return [];
  if (avail.length === 1 && avail[0] === "web") {
    return state.toolsEnabled ? ["web"] : [];
  }
  if (Array.isArray(state.enabledConnectors)) {
    return avail.filter((c) => state.enabledConnectors.includes(c));
  }
  const out = [];
  if (avail.includes("web") && state.toolsEnabled) out.push("web");
  if (avail.includes("mail")) out.push("mail");
  if (avail.includes("folders")) out.push("folders");
  return out;
}

function resolveActiveTools() {
  const state = store.get();
  if (!state.toolsAvailable) return [];
  const enabled = new Set(getEnabledConnectors(state));
  if (!enabled.size) return [];
  const entries = Array.isArray(state.toolsInfo?.tools) ? state.toolsInfo.tools : [];
  return state.toolsInfo.openai_tools.filter((schema) => {
    const entry = entries.find((t) => t?.name === schema?.function?.name);
    return schema && entry?.available !== false && enabled.has(connectorForToolEntry(entry || schema));
  });
}

function resolveVisionSupported(state = store.get()) {
  if (typeof state.status?.vision_supported === "boolean") return state.status.vision_supported;
  if (typeof state.visionSupported === "boolean") return state.visionSupported;
  return null;
}

function sortConversations(list) {
  return [...list].sort((a, b) => {
    const pinDiff = (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0);
    if (pinDiff !== 0) return pinDiff;
    const updDiff = (Number(b.updated_at) || 0) - (Number(a.updated_at) || 0);
    if (updDiff !== 0) return updDiff;
    return String(b.id || "").localeCompare(String(a.id || ""));
  });
}

function syncDocumentTitle(state = store.get()) {
  if (typeof document === "undefined") return;
  if (state.concealed || state.connection === "key") {
    document.title = "lamq6";
    return;
  }
  if (state.isStreaming) {
    const turns = chat.getTurns();
    const activeTurn = turns.length ? turns[turns.length - 1] : null;
    let statusLabel = "Working";
    if (activeTurn && Array.isArray(activeTurn.steps)) {
      let running = null;
      for (const s of activeTurn.steps) {
        for (const r of s.results || []) {
          if (r.status === "running") running = r;
        }
      }
      if (running) {
        if (running.name === "web_search") statusLabel = "Searching";
        else if (running.name === "web_fetch") statusLabel = "Fetching";
        else if (String(running.name || "").startsWith("mail_")) statusLabel = "Reading mail";
        else if (String(running.name || "").startsWith("files_")) statusLabel = "Searching files";
      } else if (!activeTurn.answer && (activeTurn.reasoning || activeTurn.finalReasoning)) {
        statusLabel = "Thinking";
      }
    }
    document.title = `● ${statusLabel} · lamq6`;
    return;
  }
  if (backgroundReady) {
    document.title = "✓ Ready · lamq6";
    return;
  }
  const activeConv = state.activeConversationId
    ? state.conversations.find((c) => c.id === state.activeConversationId)
    : null;
  const rawTitle = String(activeConv?.title || "").trim();
  if (rawTitle && rawTitle !== "New chat") {
    const clipped = rawTitle.length > 42 ? `${rawTitle.slice(0, 41).trimEnd()}…` : rawTitle;
    document.title = `${clipped} · lamq6`;
  } else {
    document.title = "lamq6";
  }
}

function updateConversationRunFlag(conversationId, runId, active) {
  if (!conversationId) return;
  const current = store.get().conversations;
  let changed = false;
  const next = current.map((conv) => {
    if (conv.id !== conversationId) return conv;
    changed = true;
    return {
      ...conv,
      has_active_run: Boolean(active),
      active_run_id: active ? (runId || conv.active_run_id || null) : null,
    };
  });
  if (changed) {
    store.set({ conversations: next });
  }
}

async function ensureActiveConversation() {
  const state = store.get();
  if (!state.conversationsAvailable || state.connection === "key") return null;
  if (state.activeConversationId) return state.activeConversationId;

  const sessionNonce = convSessionNonce;
  const { systemPrompt } = settingsDrawer.getChatOptions();
  const created = await api.createConversation({
    model_id: state.identity?.model || state.status?.model_id || null,
    reasoning_effort: resolveRequestEffort() || null,
    system_prompt: systemPrompt || "",
    tools_enabled: getEnabledConnectors(state).length > 0,
    messages: [],
  });
  if (sessionNonce !== convSessionNonce) return null;
  store.set({ activeConversationId: created.id });
  saveActiveChatId(created.id);
  upsertConversationSummary(created);
  return created.id;
}

const chat = createChatController({
  api,
  chatView,
  composer,
  authGate,
  settingsDrawer,
  canSendKey,
  getConnection: () => store.get().connection,
  getGateMessage: () => store.get().gateMessage,
  isAuthSaved: () => authSaved,
  isActionInFlight: () => Boolean(store.get().actionInFlight),
  getVisionSupported: () => resolveVisionSupported(store.get()),
  onAttachmentWarning: (msg) => toasts.show(msg, { tone: "warn" }),
  isConversationsAvailable: () => store.get().conversationsAvailable,
  isRunsAvailable: () => store.get().conversationsAvailable && runsSupported !== false,
  ensureConversation: () => ensureActiveConversation(),
  onRunsUnsupported: () => {
    runsSupported = false;
  },
  onRunStateChange: ({ conversationId, runId, active }) => {
    updateConversationRunFlag(conversationId, runId, active);
    if (!active && settingsDrawer.isOpen() && store.get().integrationsAvailable) {
      refreshIntegrations();
    }
    if (!active && conversationId && store.get().conversationsAvailable) {
      const sessionNonce = convSessionNonce;
      api.getConversation(conversationId)
        .then((conv) => {
          if (sessionNonce === convSessionNonce && !chat.isStreaming()) upsertConversationSummary(conv);
        })
        .catch(() => {});
    }
  },
  onReloadConversation: async (conversationId) => {
    const sessionNonce = convSessionNonce;
    try {
      const conv = await api.getConversation(conversationId);
      if (sessionNonce !== convSessionNonce) return null;
      upsertConversationSummary(conv);
      return conv;
    } catch {
      return null;
    }
  },
  getActiveEffort: () => resolveRequestEffort(),
  getActiveTools: () => resolveActiveTools(),
  getToolsEnabled: () => getEnabledConnectors(store.get()).length > 0,
  getEnabledConnectors: () => {
    const avail = getAvailableConnectors(store.get());
    return avail.length ? getEnabledConnectors(store.get()) : null;
  },
  onSync: (chatState) => store.set(chatState),
  onRequireKey: (attempted) => requireKey(attempted),
  onConnectionChange: (conn, msg) => setConnection(conn, msg, false),
  onTurnStart: (turns) => enqueuePersistConversation(turns, { createIfMissing: true }),
  onTurnProgress: (turns, { serverManaged = false } = {}) => {
    syncDocumentTitle(store.get());
    if (!serverManaged) enqueuePersistConversation(turns, { createIfMissing: false });
  },
  onActivityChange: () => syncDocumentTitle(store.get()),
  onTurnSettled: (turns, _turn, meta = {}) => {
    if (document.hidden) {
      backgroundReady = true;
    }
    syncDocumentTitle(store.get());
    if (!meta.serverManaged) {
      enqueuePersistConversation(turns, { createIfMissing: true });
    }
    if (store.get().managementAvailable) pollStatusOnce();
  },
  onConversationCleared: () => {
    clearSystemPromptTimer();
    ++convSessionNonce;
    store.set({ activeConversationId: null, enabledConnectors: prefs.enabledConnectors });
    saveActiveChatId("");
  },
  onOpenBudget: () => openSettingsBudget(),
});

const unsubscribe = store.subscribe((state) => {
  topbar.render(state);
  authGate.render(state);
  chatsDrawer.render(state);
  memoryDrawer.render(state);
  modelsDrawer.render(state);
  const availableConnectors = getAvailableConnectors(state);
  settingsDrawer.render({ ...state, availableConnectors });
  const enabledConnectors = getEnabledConnectors(state);
  composer.renderControls({
    connection: state.connection,
    status: state.status,
    identity: state.identity,
    managementAvailable: state.managementAvailable,
    availableEfforts: getAvailableEfforts(state),
    activeEffort: state.activeEffort,
    serverDefaultEffort: getServerDefaultEffort(state),
    toolsAvailable: state.toolsAvailable,
    toolsInfo: state.toolsInfo,
    toolsEnabled: state.toolsEnabled,
    availableConnectors,
    enabledConnectors,
    visionSupported: resolveVisionSupported(state),
    attachments: state.attachments,
    readingAttachments: state.readingAttachments,
    queuedMessage: state.queuedMessage,
    isStreaming: state.isStreaming,
    concealed: state.concealed,
    showReadReply: state.showReadReply,
    editingTurnIndex: state.editingTurnIndex,
    turnCount: state.turnCount,
    actionInFlight: state.actionInFlight,
  });
  chatView.syncActionState({
    disabled:
      state.isStreaming ||
      state.connection !== "ready" ||
      Boolean(state.concealed) ||
      Boolean(state.actionInFlight),
    canFork: Boolean(state.conversationsAvailable && !state.concealed && state.connection !== "key"),
  });
  chatView.syncEmpty({ connection: state.connection, turnCount: state.turnCount });
  syncDocumentTitle(state);
});

function closeAllDrawers(except = null, { immediate = false } = {}) {
  composer.closePopovers();
  const opts = { silent: true, immediate, restoreFocus: false };
  if (except !== "chats") chatsDrawer.close(opts);
  if (except !== "memory") memoryDrawer.close(opts);
  if (except !== "models") modelsDrawer.close(opts);
  if (except !== "settings") settingsDrawer.close(opts);
}

function openDrawer(name) {
  closeAllDrawers(name, { immediate: true });
  if (name === "chats") {
    chatsDrawer.open();
    chatsDrawer.render(store.get());
    refreshConversations({ q: chatsDrawer.getQuery(), offset: 0, append: false });
  } else if (name === "memory") {
    memoryDrawer.open();
    memoryDrawer.render(store.get());
    pollStatusOnce();
  } else if (name === "models") {
    modelsDrawer.open();
    modelsDrawer.render(store.get());
    refreshCatalog();
    scheduleNextPoll();
  } else if (name === "settings") {
    settingsDrawer.resetCacheKey();
    settingsDrawer.open();
    settingsDrawer.render({ ...store.get(), availableConnectors: getAvailableConnectors() });
    if (store.get().managementAvailable) {
      refreshSettings();
      refreshIntegrations();
    }
  }
}

function openSettingsBudget() {
  closeAllDrawers("settings", { immediate: true });
  settingsDrawer.resetCacheKey();
  settingsDrawer.openBudget();
  settingsDrawer.render({ ...store.get(), availableConnectors: getAvailableConnectors() });
  if (store.get().managementAvailable) refreshSettings();
}

function setConnection(connection, gateMessage, showKeyInput = false) {
  store.set({ connection, gateMessage, showKeyInput });
}

function persistAuthKey(authKey) {
  if (authKey && (acceptedAuth?.key !== authKey || typeof acceptedAuth.scope !== "string")) {
    const scope = crypto.getRandomValues(new Uint32Array(4)).join("-");
    acceptedAuth = { key: authKey, scope };
  }
  if (authKey) {
    const serialized = JSON.stringify(acceptedAuth);
    authSaved = writeSession(AUTH_KEY, serialized) || readSession(AUTH_KEY) === serialized;
  } else {
    acceptedAuth = null;
    authSaved = true;
    writeSession(AUTH_KEY, "");
  }
  writeSession(LEGACY_AUTH_KEY, "");
}

function requireKey(attempted) {
  ++checkNonce;
  ++convSessionNonce;
  stopPolling();
  abortSearch();
  clearSystemPromptTimer();
  closeAllDrawers(null, { immediate: true });
  chat.concealIfAuthenticated();
  store.set({
    conversations: [], conversationsTotal: 0, conversationsLoading: false,
    activeConversationId: null, conversationsAvailable: false,
    integrations: null, integrationsAvailable: false, toolsInfo: null, toolsAvailable: false,
    settings: null, status: null, managementAvailable: false,
  });
  const note = attempted ? "API key rejected. Enter a key to connect." : "Enter your API key to connect.";
  setConnection("key", canSendKey ? note : "Use HTTPS to connect with an API key.", canSendKey);
}

function acceptModel(model, authKey, { keepDraftOnSwitch = false } = {}) {
  persistAuthKey(authKey);
  const gateWasFocused = authGate.isGateFocused();
  plannedSwitch = false;
  store.set({ visionSupported: typeof model.vision_supported === "boolean" ? model.vision_supported : null });
  setConnection("ready", model.id, false);
  chat.adoptModel(model, authKey ? acceptedAuth.scope : "", {
    keepDraftOnSwitch,
    keepConversationOnSwitch: store.get().conversationsAvailable,
  });
  if (gateWasFocused) composer.focus();
}

async function fetchActiveModel(authKey, signal) {
  const payload = await api.getModels({ authKey, signal });
  const model = payload?.data?.[0];
  return typeof model?.id === "string" && model.id ? model : null;
}

function upsertConversationSummary(conv) {
  if (!conv || !conv.id) return;
  const activeRunId = conv.active_run?.status === "running"
    ? conv.active_run.run_id
    : (conv.active_run_id ?? null);
  const hasActiveRun = Boolean(
    conv.has_active_run || (conv.active_run && conv.active_run.status === "running"),
  );
  const summary = {
    id: conv.id,
    title: conv.title,
    title_locked: conv.title_locked,
    pinned: Boolean(conv.pinned),
    model_id: conv.model_id,
    reasoning_effort: conv.reasoning_effort,
    tools_enabled: conv.tools_enabled,
    message_count: conv.message_count,
    preview: conv.preview,
    created_at: conv.created_at,
    updated_at: conv.updated_at,
    active_run_id: activeRunId,
    has_active_run: hasActiveRun,
  };
  const current = store.get().conversations;
  const exists = current.some((c) => c.id === summary.id);
  const next = sortConversations([summary, ...current.filter((c) => c.id !== summary.id)]);
  const total = exists ? store.get().conversationsTotal : store.get().conversationsTotal + 1;
  store.set({ conversations: next, conversationsTotal: total });
}

function enqueuePersistConversation(turnsSnapshot, { createIfMissing = false } = {}) {
  if (!store.get().conversationsAvailable) return;
  const sessionNonce = convSessionNonce;
  const messages = turnsToMessages(turnsSnapshot, { forStorage: true });
  const { systemPrompt } = settingsDrawer.getChatOptions();

  persistChain = persistChain
    .catch(() => {})
    .then(async () => {
      if (sessionNonce !== convSessionNonce) return;
      const state = store.get();
      if (!state.conversationsAvailable || state.connection === "key") return;

      const payload = {
        model_id: state.identity?.model || state.status?.model_id || null,
        reasoning_effort: resolveRequestEffort() || null,
        system_prompt: systemPrompt || "",
        tools_enabled: getEnabledConnectors(state).length > 0,
        messages,
      };

      const activeId = state.activeConversationId;
      try {
        if (!activeId) {
          if (!createIfMissing || !messages.length) return;
          const created = await api.createConversation(payload);
          if (sessionNonce !== convSessionNonce) return;
          store.set({ activeConversationId: created.id });
          saveActiveChatId(created.id);
          upsertConversationSummary(created);
        } else {
          const updated = await api.updateConversation(activeId, payload);
          if (sessionNonce !== convSessionNonce) return;
          upsertConversationSummary(updated);
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          requireKey(Boolean(authGate.getKeyValue()));
        } else if (err instanceof ApiError && err.status === 404 && activeId) {
          if (sessionNonce === convSessionNonce) {
            store.set({ activeConversationId: null });
            saveActiveChatId("");
          }
        }
      }
    });
}

function patchActiveConversationMeta(patch) {
  const state = store.get();
  const activeId = state.activeConversationId;
  if (!state.conversationsAvailable || !activeId) return;
  const sessionNonce = convSessionNonce;
  persistChain = persistChain
    .catch(() => {})
    .then(async () => {
      if (sessionNonce !== convSessionNonce || store.get().activeConversationId !== activeId) return;
      try {
        const updated = await api.updateConversation(activeId, patch);
        if (sessionNonce === convSessionNonce) upsertConversationSummary(updated);
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          requireKey(Boolean(authGate.getKeyValue()));
        }
      }
    });
}

function clearSystemPromptTimer() {
  if (sysPromptTimer !== null) {
    clearTimeout(sysPromptTimer);
    sysPromptTimer = null;
  }
}

function scheduleSystemPromptPatch(rawPrompt) {
  clearSystemPromptTimer();
  const state = store.get();
  if (!state.conversationsAvailable || !state.activeConversationId) return;
  const activeId = state.activeConversationId;
  const sessionNonce = convSessionNonce;
  const trimmed = String(rawPrompt || "").trim();
  sysPromptTimer = setTimeout(() => {
    sysPromptTimer = null;
    if (sessionNonce !== convSessionNonce || store.get().activeConversationId !== activeId) return;
    patchActiveConversationMeta({ system_prompt: trimmed });
  }, 450);
}

function handleEffortChange(effort) {
  const normalized = normalizeEffortForModel(effort, getAvailableEfforts());
  prefs = { ...prefs, effort: normalized };
  savePrefs(prefs);
  store.set({ activeEffort: normalized });
  patchActiveConversationMeta({ reasoning_effort: normalized });
}

function handleToggleTools() {
  const next = !store.get().toolsEnabled;
  const enabledConnectors = next ? ["web"] : [];
  prefs = { ...prefs, toolsEnabled: next, enabledConnectors };
  savePrefs(prefs);
  store.set({ toolsEnabled: next, enabledConnectors });
  patchActiveConversationMeta({ tools_enabled: next });
}

function handleToggleConnector(name) {
  const state = store.get();
  const current = new Set(getEnabledConnectors(state));
  if (current.has(name)) current.delete(name);
  else current.add(name);
  const nextList = [...current];
  const webOn = current.has("web");
  prefs = { ...prefs, toolsEnabled: webOn, enabledConnectors: nextList };
  savePrefs(prefs);
  store.set({ enabledConnectors: nextList, toolsEnabled: webOn });
  patchActiveConversationMeta({ tools_enabled: nextList.length > 0 });
}

async function handlePinConversation(id, pinned) {
  try {
    const updated = await api.updateConversation(id, { pinned: Boolean(pinned) });
    upsertConversationSummary(updated);
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    toasts.show(err.message || "Could not update pin.", { tone: "danger" });
  }
}

async function handleForkConversation(turnIndex) {
  const state = store.get();
  if (!state.conversationsAvailable || state.connection !== "ready" || state.isStreaming || state.actionInFlight || state.concealed) return;
  const sessionNonce = convSessionNonce;
  const allTurns = chat.getTurns();
  if (!Number.isInteger(turnIndex) || turnIndex < 0 || turnIndex >= allTurns.length) return;

  const sliced = allTurns.slice(0, turnIndex + 1);
  const messages = turnsToMessages(sliced, { forStorage: true });
  const activeConv = state.activeConversationId
    ? state.conversations.find((c) => c.id === state.activeConversationId)
    : null;
  const baseTitle = String(activeConv?.title || sliced[0]?.prompt || "Chat").trim().slice(0, 52);
  const branchTitle = `${baseTitle} (branch)`;
  const { systemPrompt } = settingsDrawer.getChatOptions();

  store.set({ actionInFlight: true });
  try {
    const created = await api.createConversation({
      title: branchTitle,
      model_id: state.identity?.model || state.status?.model_id || null,
      reasoning_effort: resolveRequestEffort() || null,
      system_prompt: systemPrompt || "",
      tools_enabled: getEnabledConnectors(state).length > 0,
      messages,
    });
    if (sessionNonce !== convSessionNonce) return;
    clearSystemPromptTimer();
    ++convSessionNonce;
    store.set({ activeConversationId: created.id });
    saveActiveChatId(created.id);
    upsertConversationSummary(created);
    chat.loadConversation(created, { connection: store.get().connection });
    toasts.show("Chat forked.", { tone: "ok", duration: 2000 });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    toasts.show(err.message || "Could not branch chat.", { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
  }
}

function handleExportConversation() {
  const state = store.get();
  const turns = chat.getTurns();
  if (!turns.length || state.concealed) return;
  const activeConv = state.activeConversationId
    ? state.conversations.find((c) => c.id === state.activeConversationId)
    : null;
  const title = activeConv?.title || turns[0]?.prompt?.slice(0, 48) || "chat";
  const slug = String(title).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 48) || "chat";
  const md = exportConversationMarkdown(turns, {
    title,
    modelId: state.identity?.model || state.status?.model_id || "",
  });
  if (downloadTextFile(`${slug}.md`, md, "text/markdown;charset=utf-8")) {
    toasts.show("Exported Markdown.", { tone: "ok", duration: 2000 });
  }
}

function abortSearch({ replacing = false } = {}) {
  if (searchAbort) {
    searchAbort.abort();
    searchAbort = null;
    if (!replacing) store.set({ conversationsLoading: false });
  }
}

async function refreshConversations({ q = "", offset = 0, append = false, authKey = null } = {}) {
  abortSearch({ replacing: true });
  const ctrl = new AbortController();
  searchAbort = ctrl;
  store.set({ conversationsLoading: true });
  try {
    const res = await api.listConversations(
      { limit: CONVERSATIONS_PAGE_SIZE, offset, q },
      { authKey, signal: ctrl.signal },
    );
    if (searchAbort !== ctrl) return false;
    searchAbort = null;
    const rows = Array.isArray(res?.data) ? res.data : [];
    if (rows.length && "has_active_run" in rows[0]) {
      runsSupported = true;
    }
    const merged = sortConversations(append
      ? new Map([...store.get().conversations, ...rows].map((row) => [row.id, row])).values()
      : rows);
    store.set({
      conversationsAvailable: true,
      conversations: merged,
      conversationsTotal: Number.isInteger(res?.total) ? res.total : merged.length,
      conversationsLoading: false,
    });
    return true;
  } catch (err) {
    if (searchAbort !== ctrl || err?.name === "AbortError") return false;
    searchAbort = null;
    store.set({ conversationsLoading: false });
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey ?? authGate.getKeyValue()));
      return false;
    }
    if (err instanceof ApiError && (err.status === 404 || err.status === 501)) {
      store.set({ conversationsAvailable: false, conversations: [], conversationsTotal: 0 });
    }
    return false;
  }
}

async function handleSelectConversation(id, { silentMissing = false, authKey = null, preserveScrollTop = null, resume = false } = {}) {
  if (!id) return false;
  clearSystemPromptTimer();
  const sessionNonce = ++convSessionNonce;
  try {
    const conv = await api.getConversation(id, { authKey });
    if (sessionNonce !== convSessionNonce) return false;
    if ("active_run" in conv) runsSupported = true;

    const nextPatch = { activeConversationId: conv.id };
    if (typeof conv.reasoning_effort === "string" && conv.reasoning_effort) {
      nextPatch.activeEffort = conv.reasoning_effort;
    }
    if (!resume) {
      const selected = Array.isArray(conv.enabled_connectors) ? conv.enabled_connectors : prefs.enabledConnectors;
      nextPatch.enabledConnectors = conv.tools_enabled === false ? [] : selected;
      nextPatch.toolsEnabled = nextPatch.enabledConnectors?.includes("web") ?? conv.tools_enabled ?? store.get().toolsEnabled;
    }
    if (typeof conv.system_prompt === "string") {
      settingsDrawer.setSystemPrompt(conv.system_prompt);
    }
    store.set(nextPatch);
    saveActiveChatId(conv.id);

    if (conv.active_run && conv.active_run.status === "running") {
      chat.attachActiveRun(conv, conv.active_run, {
        connection: store.get().connection,
        preserveScrollTop,
        resume,
      });
    } else {
      chat.loadConversation(conv, {
        connection: store.get().connection,
        preserveScrollTop,
        resume,
      });
    }
    upsertConversationSummary(conv);
    return true;
  } catch (err) {
    if (sessionNonce !== convSessionNonce) return false;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey ?? authGate.getKeyValue()));
      return false;
    }
    if (err instanceof ApiError && err.status === 404) {
      saveActiveChatId("");
      if (!silentMissing) toasts.show("Chat not found.", { tone: "warn" });
      return false;
    }
    if (!silentMissing) toasts.show(err.message || "Could not open chat.", { tone: "danger" });
    return false;
  }
}

async function handleRenameConversation(id, title) {
  try {
    const updated = await api.updateConversation(id, { title });
    upsertConversationSummary(updated);
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    toasts.show(err.message || "Could not rename chat.", { tone: "danger" });
  }
}

async function handleDeleteConversation(id) {
  try {
    await api.deleteConversation(id);
    const remaining = store.get().conversations.filter((c) => c.id !== id);
    const nextTotal = Math.max(0, store.get().conversationsTotal - 1);
    store.set({ conversations: remaining, conversationsTotal: nextTotal });
    if (store.get().activeConversationId === id) {
      clearSystemPromptTimer();
      ++convSessionNonce;
      store.set({ activeConversationId: null });
      saveActiveChatId("");
      chat.clearForFreshChat({ keepDraft: false });
    }
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    if (err instanceof ApiError && err.status === 409) {
      toasts.show("Stop the active reply before deleting this chat.", { tone: "warn" });
      return;
    }
    toasts.show(err.message || "Could not delete chat.", { tone: "danger" });
  }
}

// A delayed read must not overwrite a newer refresh, a save or a new session.
function beginRefresh(key) {
  const session = checkNonce;
  const version = ++refreshVersions[key];
  return () => session === checkNonce && version === refreshVersions[key] && !pageEvents.signal.aborted;
}

async function refreshTools(authKey = null) {
  const current = beginRefresh("tools");
  try {
    const info = await api.getTools({ authKey });
    if (!current() || !Array.isArray(info?.openai_tools)) return;
    const available = info.openai_tools.length > 0;
    const next = { toolsInfo: info, toolsAvailable: available };
    if (prefs.toolsEnabled === null && !store.get().activeConversationId) {
      next.toolsEnabled = Boolean(info.web_search_ready);
    }
    store.set(next);
  } catch (err) {
    if (!current()) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey ?? authGate.getKeyValue()));
      return;
    }
    if (err instanceof ApiError && (err.status === 404 || err.status === 501)) {
      store.set({ toolsAvailable: false, toolsInfo: null });
    }
  }
}

async function refreshIntegrations(authKey = null) {
  const current = beginRefresh("integrations");
  try {
    const data = await api.getIntegrations({ authKey });
    if (!current() || !data || typeof data !== "object") return;
    store.set({ integrations: data, integrationsAvailable: true });
  } catch (err) {
    if (!current()) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey ?? authGate.getKeyValue()));
      return;
    }
    if (err instanceof ApiError && (err.status === 404 || err.status === 501)) {
      store.set({ integrationsAvailable: false, integrations: null });
    }
  }
}

async function handlePatchIntegrations(patch) {
  const session = checkNonce;
  try {
    const updated = await api.patchIntegrations(patch);
    if (session !== checkNonce || pageEvents.signal.aborted) return false;
    ++refreshVersions.integrations;
    store.set({ integrations: updated, integrationsAvailable: true });
    toasts.show("Integrations saved.", { tone: "ok", duration: 2200 });
    await refreshTools();
    return true;
  } catch (err) {
    if (session !== checkNonce || pageEvents.signal.aborted) return false;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return false;
    }
    toasts.show(err.message || "Could not update integrations.", { tone: "danger" });
    return false;
  }
}

async function handleTestIntegration(payload) {
  try {
    return await api.testIntegration(payload);
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return { ok: false, message: "Authentication required." };
    }
    return { ok: false, message: err.message || "Connection test failed." };
  }
}

async function bootstrapAuxiliary(authKey, nonce) {
  const [, , , convOk] = await Promise.all([
    refreshTools(authKey),
    store.get().managementAvailable ? refreshSettings(authKey) : Promise.resolve(),
    store.get().managementAvailable ? refreshIntegrations(authKey) : Promise.resolve(),
    refreshConversations({ limit: CONVERSATIONS_PAGE_SIZE, offset: 0, authKey }),
  ]);
  if (nonce !== checkNonce || !convOk) return;
  const savedId = readActiveChatId();
  if (savedId && store.get().activeConversationId !== savedId) {
    await handleSelectConversation(savedId, { silentMissing: true, authKey });
  }
}

async function connect() {
  const nonce = ++checkNonce;
  stopPolling();
  const authKey = authGate.getKeyValue();
  const showKey = store.get().showKeyInput;
  setConnection("checking", "Connecting…", showKey);

  try {
    let status = null;
    try {
      const candidate = await api.getStatus({ authKey });
      if (candidate && typeof candidate.phase === "string") status = candidate;
    } catch (err) {
      if (nonce !== checkNonce) return;
      if (err instanceof ApiError && err.status === 401) {
        requireKey(Boolean(authKey));
        return;
      }
    }
    if (nonce !== checkNonce) return;

    if (status) {
      persistAuthKey(authKey);
      store.set({ status, managementAvailable: true });
      scheduleNextPoll();
      bootstrapAuxiliary(authKey, nonce);

      if (status.phase === "unloaded") {
        setConnection("unloaded", "No model loaded.", false);
        return;
      }
      if (isTransitionPhase(status.phase)) {
        const target = status.target_model ? ` ${shortModelName(status.target_model)}` : "";
        setConnection("loading", `${fmtPhase(status.phase, status.download)}${target}`, false);
        return;
      }
      if (status.phase === "error") {
        setConnection("error", status.error || "Model failed to load.", false);
        return;
      }
    }

    const model = await fetchActiveModel(authKey);
    if (nonce !== checkNonce) return;
    if (model) {
      acceptModel(model, authKey);
      if (!status) bootstrapAuxiliary(authKey, nonce);
    } else if (status) {
      setConnection("unloaded", "No model loaded.", false);
    } else {
      setConnection("offline", "No model available.", showKey);
    }
  } catch (err) {
    if (nonce !== checkNonce) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey));
      return;
    }
    setConnection("offline", "Could not connect to server.", showKey);
  }
}

function pollDelayMs(state) {
  if (isTransitionPhase(state.status?.phase) || state.actionInFlight) return POLL_TRANSITION_MS;
  if (memoryDrawer.isOpen() || modelsDrawer.isOpen()) return POLL_TELEMETRY_MS;
  return POLL_IDLE_MS;
}

function stopPolling() {
  if (pollTimer !== null) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  if (pollAbort) {
    pollAbort.abort();
    pollAbort = null;
  }
}

function scheduleNextPoll() {
  if (pollTimer !== null) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  const state = store.get();
  if (suspended || !state.managementAvailable || document.hidden || state.connection === "key") return;
  pollTimer = setTimeout(() => {
    pollTimer = null;
    pollStatusOnce();
  }, pollDelayMs(state));
}

async function pollStatusOnce() {
  const state = store.get();
  if (suspended || !state.managementAvailable || document.hidden || state.connection === "key") return;
  if (pollAbort) {
    pollAbort.abort();
    pollAbort = null;
  }
  const ctrl = new AbortController();
  pollAbort = ctrl;
  const authKey = authGate.getKeyValue();
  const prevPhase = state.status?.phase;

  try {
    const status = await api.getStatus({ authKey, signal: ctrl.signal });
    if (pollAbort !== ctrl) return;
    if (!status || typeof status.phase !== "string") return;
    store.set({ status });

    const phase = status.phase;
    if (isTransitionPhase(phase)) {
      const target = status.target_model ? ` ${shortModelName(status.target_model)}` : "";
      setConnection("loading", `${fmtPhase(phase, status.download)}${target}`, false);
    } else if (phase === "unloaded") {
      if (store.get().connection !== "unloaded") {
        setConnection("unloaded", "No model loaded.", false);
        if (modelsDrawer.isOpen()) refreshCatalog();
      }
    } else if (phase === "error") {
      plannedSwitch = false;
      setConnection("error", status.error || "Model failed to load.", false);
      if (modelsDrawer.isOpen()) refreshCatalog();
    } else if (phase === "ready") {
      const curModel = chat.getIdentity()?.model;
      const modelChanged = Boolean(status.model_id && status.model_id !== curModel);
      const recovering = store.get().connection !== "ready" || isTransitionPhase(prevPhase) || plannedSwitch;

      if ((modelChanged || recovering) && !chat.isStreaming()) {
        const model = await fetchActiveModel(authKey, ctrl.signal);
        if (pollAbort !== ctrl || chat.isStreaming()) return;
        if (model) {
          const wasPlanned = plannedSwitch;
          acceptModel(model, authKey, { keepDraftOnSwitch: true });
          if (wasPlanned || isTransitionPhase(prevPhase)) {
            toasts.show(`Ready: ${shortModelName(model.id, status.model)}`, { tone: "ok" });
          }
          refreshSettings(authKey);
          if (modelsDrawer.isOpen()) refreshCatalog();
        }
      }
    }
  } catch (err) {
    if (pollAbort !== ctrl || err?.name === "AbortError") return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey));
      return;
    }
  } finally {
    if (pollAbort === ctrl) {
      pollAbort = null;
      scheduleNextPoll();
    }
  }
}

async function refreshCatalog() {
  store.set({ catalogLoading: true, catalogError: null });
  try {
    const catalog = await api.getCatalog();
    store.set({ catalog, catalogLoading: false, catalogError: null });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    store.set({ catalogLoading: false, catalogError: err.message || "Failed to load catalog." });
  }
}

async function refreshSettings(authKey = null) {
  const current = beginRefresh("settings");
  try {
    const settings = await api.getSettings({ authKey });
    if (current()) store.set({ settings });
  } catch (err) {
    if (!current()) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey ?? authGate.getKeyValue()));
    }
  }
}

async function handleLoadModel(payload, displayName) {
  if (chat.isStreaming()) {
    toasts.show("Stop the current reply before switching models.", { tone: "warn" });
    return;
  }
  store.set({ actionInFlight: true });
  plannedSwitch = true;
  try {
    await api.loadModel(payload);
    toasts.show(`Loading ${displayName || payload.model}…`, { tone: "neutral" });
    await pollStatusOnce();
    if (modelsDrawer.isOpen()) refreshCatalog();
  } catch (err) {
    plannedSwitch = false;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    const msg = err instanceof ApiError && err.status === 409
      ? "Server busy."
      : (err.message || "Could not load model.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
    scheduleNextPoll();
  }
}

async function handleUnloadModel() {
  if (chat.isStreaming()) {
    toasts.show("Stop the current reply before unloading.", { tone: "warn" });
    return;
  }
  store.set({ actionInFlight: true });
  try {
    const res = await api.unloadModel();
    const freed = res?.freed_mlx_bytes > 0 ? ` (${fmtBytes(res.freed_mlx_bytes)} freed)` : "";
    toasts.show(`Model unloaded${freed}.`, { tone: "ok" });
    setConnection("unloaded", "No model loaded.", false);
    await pollStatusOnce();
    if (modelsDrawer.isOpen()) refreshCatalog();
    if (settingsDrawer.isOpen()) refreshSettings();
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    const msg = err instanceof ApiError && err.status === 409
      ? "Server busy."
      : (err.message || "Could not unload model.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
    scheduleNextPoll();
  }
}

async function handlePatchSettings(patch) {
  const session = checkNonce;
  try {
    const updated = await api.patchSettings(patch);
    if (session !== checkNonce || pageEvents.signal.aborted) return;
    ++refreshVersions.settings;
    store.set({ settings: updated });
    toasts.show("Settings saved.", { tone: "ok", duration: 2200 });
    pollStatusOnce();
  } catch (err) {
    if (session !== checkNonce || pageEvents.signal.aborted) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    toasts.show(err.message || "Could not update settings.", { tone: "danger" });
    refreshSettings();
  }
}

async function handleClearCache() {
  store.set({ actionInFlight: true });
  try {
    const res = await api.clearCache();
    const freed = res?.cleared_bytes > 0 ? fmtBytes(res.cleared_bytes) : "0 MB";
    toasts.show(`Cache cleared (${freed}).`, { tone: "ok" });
    await pollStatusOnce();
    if (settingsDrawer.isOpen()) refreshSettings();
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    const msg = err instanceof ApiError && err.status === 409
      ? "Cannot clear cache while busy."
      : (err.message || "Could not clear cache.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
  }
}

const pageEvents = new AbortController();
const pageListener = { signal: pageEvents.signal };

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.defaultPrevented) return;
  if (!chat.isEditing()) return;
  if (confirmDialog.el.open || composer.hasOpenPopover() || anyOtherDrawerActiveForEdge()) return;
  event.preventDefault();
  chat.cancelEdit({ restoreDraft: true, focusInput: true, announceCancel: true });
}, pageListener);

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopPolling();
  } else {
    if (backgroundReady) {
      backgroundReady = false;
      syncDocumentTitle(store.get());
    }
    if (store.get().managementAvailable && store.get().connection !== "key") {
      pollStatusOnce();
    }
    if (store.get().connection !== "key") {
      chat.reattachActiveRun();
    }
  }
}, pageListener);

window.addEventListener("focus", () => {
  if (backgroundReady) {
    backgroundReady = false;
    syncDocumentTitle(store.get());
  }
}, pageListener);

window.addEventListener("online", () => {
  if (store.get().connection !== "key") {
    chat.reattachActiveRun();
  }
}, pageListener);

window.addEventListener("pageshow", (event) => {
  if (event?.persisted) {
    suspended = false;
    mountInteractiveControllers();
    composer.setReducedMotion(prefersReducedMotion());
    chatView.setReducedMotion(prefersReducedMotion());
    const resumeId = persistedResumeChatId;
    const savedScroll = persistedScrollTop;
    persistedResumeChatId = null;
    persistedScrollTop = null;
    if (store.get().connection !== "key") {
      if (resumeId && store.get().conversationsAvailable) {
        handleSelectConversation(resumeId, {
          silentMissing: true,
          preserveScrollTop: savedScroll,
          resume: true,
        });
      } else {
        chat.reattachActiveRun();
      }
      if (store.get().managementAvailable && !document.hidden) pollStatusOnce();
    }
  }
}, pageListener);

window.addEventListener("pagehide", (event) => {
  suspended = true;
  if (event?.persisted) {
    persistedResumeChatId = chat.isEditing() ? null : store.get().activeConversationId;
    persistedScrollTop = chatView.isScrolledUp() ? chatView.logEl.scrollTop : null;
  } else {
    persistedResumeChatId = null;
    persistedScrollTop = null;
  }
  stopPolling();
  abortSearch();
  clearSystemPromptTimer();
  releaseDownloads();
  composer.closePopovers();
  chat.suspend(Boolean(event?.persisted));
  chatView.suspend();
  composer.setReducedMotion(true);
  unmountInteractiveControllers();
  toasts.destroy();
  if (!event?.persisted) {
    pageEvents.abort();
    unsubscribe();
    composer.destroy();
    confirmDialog.destroy();
    chatView.destroy();
  }
}, pageListener);

mountInteractiveControllers();
settingsDrawer.validateBudget();
connect();
