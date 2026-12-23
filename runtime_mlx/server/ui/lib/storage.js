export const CHAT_KEY = "lamq-chat-v1";
export const DRAFT_KEY = "lamq-draft-v1";
export const AUTH_KEY = "lamq-key-v1";
export const LEGACY_AUTH_KEY = "lamq-key";
export const PREFS_KEY = "lamq-prefs-v1";
export const ACTIVE_CHAT_KEY = "lamq-active-chat-v1";
export const THEME_LOCAL_KEY = "lamq-theme-v1";

export function canSendAuthKey(loc = window.location) {
  return (
    loc.protocol === "https:" ||
    (loc.protocol === "http:" &&
      (["localhost", "[::1]"].includes(loc.hostname) || /^127(?:\.\d{1,3}){3}$/.test(loc.hostname)))
  );
}

export function sameIdentity(a, b) {
  return Boolean(a && b) && a.model === b.model && a.auth === b.auth;
}

export function readSession(name) {
  try {
    return sessionStorage.getItem(name) || "";
  } catch {
    return "";
  }
}

export function writeSession(name, value) {
  try {
    if (value) sessionStorage.setItem(name, value);
    else sessionStorage.removeItem(name);
    return true;
  } catch {
    return false;
  }
}

export function readSessionJSON(name) {
  try {
    const raw = readSession(name);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function writeSessionJSON(name, obj) {
  if (obj === null || obj === undefined) return writeSession(name, "");
  return writeSession(name, JSON.stringify(obj));
}

export function readLocal(name) {
  try {
    return localStorage.getItem(name) || "";
  } catch {
    return "";
  }
}

export function writeLocal(name, value) {
  try {
    if (value) localStorage.setItem(name, value);
    else localStorage.removeItem(name);
    return true;
  } catch {
    return false;
  }
}

export function readChatIdFromUrl(loc = window.location) {
  try {
    const search = String(loc?.search || "").replace(/^\?/, "");
    if (!search) return "";
    for (const pair of search.split("&")) {
      const eq = pair.indexOf("=");
      const key = eq >= 0 ? pair.slice(0, eq) : pair;
      if (key !== "chat") continue;
      const raw = decodeURIComponent(eq >= 0 ? pair.slice(eq + 1) : "").trim();
      return /^[A-Za-z0-9_-]{1,128}$/.test(raw) ? raw : "";
    }
    return "";
  } catch {
    return "";
  }
}

export function writeChatIdToUrl(chatId) {
  try {
    if (typeof window === "undefined" || !window.history?.replaceState || !window.location) return;
    const url = new URL(window.location.href);
    if (chatId) url.searchParams.set("chat", chatId);
    else url.searchParams.delete("chat");
    const next = `${url.pathname}${url.search}${url.hash}`;
    window.history.replaceState(null, "", next);
  } catch {
    // Ignore history API errors in sandboxed/stubbed environments.
  }
}

export function readActiveChatId(loc = window.location) {
  return readChatIdFromUrl(loc) || readLocal(ACTIVE_CHAT_KEY);
}

export function saveActiveChatId(chatId) {
  const clean = typeof chatId === "string" ? chatId.trim() : "";
  writeLocal(ACTIVE_CHAT_KEY, clean);
  writeChatIdToUrl(clean);
}

export function loadPrefs() {
  const saved = readSessionJSON(PREFS_KEY);
  const localTheme = readLocal(THEME_LOCAL_KEY);
  const rawTheme = saved?.theme || localTheme;
  return {
    systemPrompt: typeof saved?.systemPrompt === "string" ? saved.systemPrompt : "",
    maxTokens: typeof saved?.maxTokens === "string" ? saved.maxTokens : "",
    effort: typeof saved?.effort === "string" ? saved.effort : "",
    toolsEnabled: typeof saved?.toolsEnabled === "boolean" ? saved.toolsEnabled : null,
    enabledConnectors: Array.isArray(saved?.enabledConnectors) ? saved.enabledConnectors : null,
    theme: ["system", "light", "dark"].includes(rawTheme) ? rawTheme : "system",
  };
}

export function savePrefs(prefs) {
  if (prefs?.theme) writeLocal(THEME_LOCAL_KEY, prefs.theme);
  return writeSessionJSON(PREFS_KEY, prefs);
}

export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {
    root.dataset.theme = theme;
  } else {
    delete root.dataset.theme;
  }
}

export function createDirtyGuard() {
  let active = false;
  let chatDirty = false;
  let draftDirty = false;

  function onBeforeUnload(event) {
    event.preventDefault();
    event.returnValue = true;
  }

  function sync() {
    const needed = chatDirty || draftDirty;
    if (needed === active) return;
    if (needed) window.addEventListener("beforeunload", onBeforeUnload);
    else window.removeEventListener("beforeunload", onBeforeUnload);
    active = needed;
  }

  return {
    setChatDirty(val) {
      chatDirty = Boolean(val);
      sync();
    },
    setDraftDirty(val) {
      draftDirty = Boolean(val);
      sync();
    },
  };
}
