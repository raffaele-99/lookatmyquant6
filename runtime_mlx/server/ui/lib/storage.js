export const CHAT_KEY = "lamq-chat-v1";
export const DRAFT_KEY = "lamq-draft-v1";
export const AUTH_KEY = "lamq-key-v1";
export const LEGACY_AUTH_KEY = "lamq-key";
export const PREFS_KEY = "lamq-prefs-v1";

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

export function loadPrefs() {
  const saved = readSessionJSON(PREFS_KEY);
  return {
    systemPrompt: typeof saved?.systemPrompt === "string" ? saved.systemPrompt : "",
    maxTokens: typeof saved?.maxTokens === "string" ? saved.maxTokens : "",
    effort: typeof saved?.effort === "string" ? saved.effort : "",
    theme: ["system", "light", "dark"].includes(saved?.theme) ? saved.theme : "system",
  };
}

export function savePrefs(prefs) {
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
