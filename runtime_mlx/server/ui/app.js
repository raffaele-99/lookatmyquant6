import { ApiError, createApiClient } from "./lib/api.js";
import { createChatController } from "./lib/chat_session.js";
import { fmtBytes, fmtPhase, isTransitionPhase, shortModelName } from "./lib/format.js";
import {
  AUTH_KEY,
  LEGACY_AUTH_KEY,
  applyTheme,
  canSendAuthKey,
  loadPrefs,
  readSession,
  readSessionJSON,
  savePrefs,
  writeSession,
} from "./lib/storage.js";
import { createStore } from "./lib/store.js";
import { createConfirmDialog, createToastHost } from "./primitives/index.js";
import { createAuthGate } from "./views/auth_gate.js";
import { createChatView } from "./views/chat_view.js";
import { createComposer } from "./views/composer.js";
import { createMemoryDrawer } from "./views/memory_drawer.js";
import { createModelsDrawer } from "./views/models_drawer.js";
import { createSettingsDrawer } from "./views/settings_drawer.js";
import { createTopbar } from "./views/topbar.js";

const canSendKey = canSendAuthKey();
let acceptedAuth = canSendKey ? readSessionJSON(AUTH_KEY) : null;
let authSaved = true;
let prefs = loadPrefs();
applyTheme(prefs.theme);

let checkNonce = 0;
let plannedSwitch = false;
let pollTimer = null;

const store = createStore({
  connection: "checking",
  gateMessage: "Connecting to the server…",
  showKeyInput: false,
  status: null,
  catalog: null,
  catalogLoading: false,
  catalogError: null,
  settings: null,
  managementAvailable: false,
  identity: null,
  modelContext: null,
  isStreaming: false,
  canUndo: false,
  concealed: false,
  turnCount: 0,
  hasDraft: false,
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
});

const composer = createComposer(document.getElementById("composer-root"), {
  onSubmit: () => chat.submit(),
  onInput: () => chat.onDraftInput(),
  onStop: () => chat.stop(),
  onReadReply: () => chatView.scrollToLatestReply(),
  onStartFreshWithDraft: () => chat.startNewChat(true),
});

const topbar = createTopbar(document.getElementById("topbar-root"), {
  onOpenModels: () => openDrawer("models"),
  onOpenMemory: () => openDrawer("memory"),
  onOpenSettings: () => openDrawer("settings"),
  onNewChat: () => chat.startNewChat(false),
  onUndo: () => chat.restoreUndo(),
});

const memoryDrawer = createMemoryDrawer({
  onUnload: () => handleUnloadModel(),
  onOpenModels: () => openDrawer("models"),
  onRefresh: () => pollStatusOnce(),
  onClose: () => {},
});

const modelsDrawer = createModelsDrawer({
  confirmDialog,
  onLoadModel: (payload, displayName) => handleLoadModel(payload, displayName),
  onUnloadModel: () => handleUnloadModel(),
  onRefreshCatalog: () => refreshCatalog(),
  onOpenMemory: () => openDrawer("memory"),
  onClose: () => {},
});

const settingsDrawer = createSettingsDrawer({
  initialPrefs: prefs,
  confirmDialog,
  onPatchSettings: (patch) => handlePatchSettings(patch),
  onClearCache: () => handleClearCache(),
  onPrefsChange: (partial) => {
    prefs = { ...prefs, ...partial };
    if ("theme" in partial) applyTheme(prefs.theme);
    savePrefs(prefs);
  },
  onClose: () => {},
});

document.getElementById("overlays-root").replaceChildren(
  memoryDrawer.el,
  modelsDrawer.el,
  settingsDrawer.el,
  confirmDialog.el,
);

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
  onSync: (chatState) => store.set(chatState),
  onRequireKey: (attempted) => requireKey(attempted),
  onConnectionChange: (conn, msg) => setConnection(conn, msg, false),
  onTurnSettled: () => {
    if (store.get().managementAvailable) pollStatusOnce();
  },
  onStreamStart: () => scheduleNextPoll(),
  onOpenBudget: () => openSettingsBudget(),
});

store.subscribe((state) => {
  topbar.render(state);
  authGate.render(state);
  memoryDrawer.render(state);
  modelsDrawer.render(state);
  settingsDrawer.render(state);
  composer.renderControls({
    connection: state.connection,
    statusText: state.identity?.model || "",
    isStreaming: state.isStreaming,
    concealed: state.concealed,
    hasLatestReply: chatView.hasLatestReply(),
  });
  chatView.syncEmpty({ connection: state.connection, turnCount: state.turnCount });
});

function closeAllDrawers(except = null) {
  if (except !== "memory") memoryDrawer.close({ silent: true });
  if (except !== "models") modelsDrawer.close({ silent: true });
  if (except !== "settings") settingsDrawer.close({ silent: true });
}

function openDrawer(name) {
  closeAllDrawers(name);
  if (name === "memory") {
    memoryDrawer.open();
    memoryDrawer.render(store.get());
    pollStatusOnce();
  } else if (name === "models") {
    modelsDrawer.open();
    modelsDrawer.render(store.get());
    refreshCatalog();
  } else if (name === "settings") {
    settingsDrawer.resetCacheKey();
    settingsDrawer.open();
    settingsDrawer.render(store.get());
    if (store.get().managementAvailable) refreshSettings();
  }
}

function openSettingsBudget() {
  closeAllDrawers("settings");
  settingsDrawer.resetCacheKey();
  settingsDrawer.openBudget();
  settingsDrawer.render(store.get());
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
  stopPolling();
  chat.concealIfAuthenticated();
  const note = attempted ? "API key rejected. Enter a key to connect." : "Enter your API key to connect.";
  setConnection("key", canSendKey ? note : "Use HTTPS to connect with an API key.", canSendKey);
}

function acceptModel(model, authKey, { keepDraftOnSwitch = false } = {}) {
  persistAuthKey(authKey);
  const gateWasFocused = authGate.isGateFocused();
  plannedSwitch = false;
  setConnection("ready", model.id, false);
  chat.adoptModel(model, authKey ? acceptedAuth.scope : "", { keepDraftOnSwitch });
  if (gateWasFocused) composer.focus();
}

async function fetchActiveModel(authKey) {
  const payload = await api.getModels({ authKey });
  const model = payload?.data?.[0];
  return typeof model?.id === "string" && model.id ? model : null;
}

async function connect() {
  const nonce = ++checkNonce;
  const authKey = authGate.getKeyValue();
  const showKey = store.get().showKeyInput;
  setConnection("checking", "Connecting to the server…", showKey);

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

      if (status.phase === "unloaded") {
        setConnection("unloaded", "No model is loaded. Choose a model to start chatting.", false);
        return;
      }
      if (isTransitionPhase(status.phase)) {
        const target = status.target_model ? ` ${shortModelName(status.target_model)}` : "";
        setConnection("loading", `${fmtPhase(status.phase, status.download)}${target}`, false);
        return;
      }
      if (status.phase === "error") {
        setConnection("error", status.error || "Model failed to load. Choose another model or reconnect.", false);
        return;
      }
    }

    const model = await fetchActiveModel(authKey);
    if (nonce !== checkNonce) return;
    if (model) {
      acceptModel(model, authKey);
    } else if (status) {
      setConnection("unloaded", "No model is loaded. Choose a model to start chatting.", false);
    } else {
      setConnection("offline", "No model is available. Reconnect when the model is running.", showKey);
    }
  } catch (err) {
    if (nonce !== checkNonce) return;
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey));
      return;
    }
    setConnection("offline", "Could not connect to the model. Try reconnecting.", showKey);
  }
}

function stopPolling() {
  if (pollTimer !== null) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
}

function scheduleNextPoll() {
  stopPolling();
  const state = store.get();
  if (!state.managementAvailable || document.hidden || state.connection === "key") return;
  const fast = isTransitionPhase(state.status?.phase) || state.isStreaming || state.actionInFlight;
  pollTimer = setTimeout(() => {
    pollTimer = null;
    pollStatusOnce();
  }, fast ? 650 : 3500);
}

async function pollStatusOnce() {
  const state = store.get();
  if (!state.managementAvailable || state.connection === "key") return;
  const authKey = authGate.getKeyValue();
  const prevPhase = state.status?.phase;

  try {
    const status = await api.getStatus({ authKey });
    if (!status || typeof status.phase !== "string") return;
    store.set({ status });

    const phase = status.phase;
    if (isTransitionPhase(phase)) {
      const target = status.target_model ? ` ${shortModelName(status.target_model)}` : "";
      setConnection("loading", `${fmtPhase(phase, status.download)}${target}`, false);
    } else if (phase === "unloaded") {
      if (store.get().connection !== "unloaded") {
        setConnection("unloaded", "No model is loaded. Choose a model to start chatting.", false);
        if (modelsDrawer.isOpen()) refreshCatalog();
      }
    } else if (phase === "error") {
      plannedSwitch = false;
      setConnection("error", status.error || "Model failed to load. Choose another model or retry.", false);
      if (modelsDrawer.isOpen()) refreshCatalog();
    } else if (phase === "ready") {
      const curModel = chat.getIdentity()?.model;
      const modelChanged = Boolean(status.model_id && status.model_id !== curModel);
      const recovering = store.get().connection !== "ready" || isTransitionPhase(prevPhase) || plannedSwitch;

      if (plannedSwitch || (recovering && (modelChanged || store.get().connection !== "ready"))) {
        const model = await fetchActiveModel(authKey);
        if (model) {
          const wasPlanned = plannedSwitch;
          acceptModel(model, authKey, { keepDraftOnSwitch: true });
          if (wasPlanned || isTransitionPhase(prevPhase)) {
            toasts.show(`Model ready: ${shortModelName(model.id, status.model)}`, { tone: "ok" });
          }
          if (modelsDrawer.isOpen()) refreshCatalog();
          if (settingsDrawer.isOpen()) refreshSettings();
        }
      }
    }
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authKey));
      return;
    }
  } finally {
    scheduleNextPoll();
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

async function refreshSettings() {
  try {
    const settings = await api.getSettings();
    store.set({ settings });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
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
      ? "Server is busy. Wait for generation or transition to finish."
      : (err.message || "Could not start model load.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
    scheduleNextPoll();
  }
}

async function handleUnloadModel() {
  if (chat.isStreaming()) {
    toasts.show("Stop the current reply before unloading the model.", { tone: "warn" });
    return;
  }
  store.set({ actionInFlight: true });
  try {
    const res = await api.unloadModel();
    const freed = res?.freed_mlx_bytes > 0 ? ` (${fmtBytes(res.freed_mlx_bytes)} freed)` : "";
    toasts.show(`Model unloaded${freed}.`, { tone: "ok" });
    setConnection("unloaded", "No model is loaded. Choose a model to start chatting.", false);
    await pollStatusOnce();
    if (modelsDrawer.isOpen()) refreshCatalog();
    if (settingsDrawer.isOpen()) refreshSettings();
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    const msg = err instanceof ApiError && err.status === 409
      ? "Cannot unload while generation or model transition is active."
      : (err.message || "Could not unload model.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
    scheduleNextPoll();
  }
}

async function handlePatchSettings(patch) {
  try {
    const updated = await api.patchSettings(patch);
    store.set({ settings: updated });
    toasts.show("Server settings updated.", { tone: "ok", duration: 2200 });
    pollStatusOnce();
  } catch (err) {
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
    toasts.show(`Prompt cache cleared (${freed}).`, { tone: "ok" });
    await pollStatusOnce();
    if (settingsDrawer.isOpen()) refreshSettings();
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      requireKey(Boolean(authGate.getKeyValue()));
      return;
    }
    const msg = err instanceof ApiError && err.status === 409
      ? "Cannot clear prompt cache while generation is active."
      : (err.message || "Could not clear prompt cache.");
    toasts.show(msg, { tone: "danger" });
  } finally {
    store.set({ actionInFlight: false });
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopPolling();
  } else if (store.get().managementAvailable) {
    pollStatusOnce();
  }
});

settingsDrawer.validateBudget();
connect();
