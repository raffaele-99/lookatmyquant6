import { h, icon } from "../lib/dom.js";
import { fmtBytes, fmtEffortLabel, fmtGB, normalizeEffortForModel, shortModelName } from "../lib/format.js";
import { createMotionSlot, prefersReducedMotion } from "../lib/viewport.js";
import {
  Badge,
  Button,
  Card,
  KeyValueGrid,
  MeterBar,
  NumberField,
  Section,
  SelectField,
  SliderField,
  TextAreaField,
  ToggleField,
  createDrawer,
} from "../primitives/index.js";

const PANE_SLIDE_IN = [
  { opacity: 0.4, transform: "translate3d(14px, 0, 0)" },
  { opacity: 1, transform: "translate3d(0, 0, 0)" },
];

const LIST_SLIDE_IN = [
  { opacity: 0.4, transform: "translate3d(-14px, 0, 0)" },
  { opacity: 1, transform: "translate3d(0, 0, 0)" },
];

const CATEGORIES = [
  { id: "chat", title: "Chat", iconName: "compose" },
  { id: "model", title: "Model", iconName: "models" },
  { id: "server", title: "Server", iconName: "settings" },
  { id: "integrations", title: "Integrations", iconName: "link" },
];

export function normalizeServerEffort(value, available) {
  return normalizeEffortForModel(value, available);
}

function parseOptionalNumber(raw, { min = -Infinity, max = Infinity, integer = false } = {}) {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) return { ok: true, value: null };
  const num = Number(trimmed);
  if (!Number.isFinite(num) || (integer && !Number.isSafeInteger(num)) || num < min || num > max) {
    return { ok: false, value: null };
  }
  return { ok: true, value: num };
}

function isMobileViewport() {
  return typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    Boolean(window.matchMedia("(max-width: 767px)").matches);
}

function capitalizeTheme(val) {
  if (val === "dark") return "Dark";
  if (val === "light") return "Light";
  return "System";
}

export function createSettingsDrawer({
  initialPrefs,
  confirmDialog,
  onPatchSettings,
  onClearCache,
  onPatchIntegrations = null,
  onTestIntegration = null,
  onOpenModels = null,
  onExportChat = null,
  onPrefsChange,
  onClose,
}) {
  const backBtn = h(
    "button",
    {
      type: "button",
      className: "btn btn--ghost btn--sm settings-back",
      hidden: true,
      "aria-label": "Back to Settings",
      onClick: () => showMobileList({ animate: true }),
    },
    icon("chevronLeft", "icon--sm"),
    h("span", null, "Settings"),
  );

  const drawer = createDrawer({
    id: "settings-drawer",
    title: "Settings",
    onClose,
    onDeactivate: () => {
      window.removeEventListener("resize", onViewportResize);
      navMotion.cancel();
      panesMotion.cancel();
      mailPasswordInput.value = "";
      folderInput.value = "";
      ++mailRevision;
      ++foldersRevision;
      ++webQuotaRevision;
    },
  });
  drawer.panel.classList.toggle("drawer-panel--wide", true);
  drawer.body.classList.toggle("settings-drawer__body", true);

  // Insert mobile Back button cleanly into drawer header while keeping Close button's aria-label "Close Settings".
  const drawerTitleEl = drawer.header.firstElementChild;
  const headerLeading = h("div", { className: "settings-header__leading" }, backBtn, drawerTitleEl);
  drawer.header.replaceChildren(headerLeading, drawer.header.lastElementChild);

  let activeCategory = "chat";
  let mobileView = "list"; // "list" | "detail"
  let samplingDirty = false;
  let latestCanManage = false;
  let latestHasOverrides = false;
  let latestManagementAvailable = false;
  let latestIntegrationsAvailable = false;
  let mailDirty = false;
  let foldersDirty = false;
  let webQuotaDirty = false;
  let mailRevision = 0;
  let foldersRevision = 0;
  let webQuotaRevision = 0;
  const pendingActions = new Set();
  let mailHasPassword = false;
  let folderPaths = [];

  // --- Chat controls (persistent DOM refs for validation & focus) ---
  const themeField = SelectField({
    id: "themeSelect",
    label: "Theme",
    value: initialPrefs.theme || "system",
    options: [
      { value: "system", label: "System" },
      { value: "light", label: "Light" },
      { value: "dark", label: "Dark" },
    ],
    onChange: (val) => {
      onPrefsChange({ theme: val });
      syncNavPreviews(lastState);
    },
  });

  const systemPromptField = TextAreaField({
    id: "systemPrompt",
    label: "System prompt",
    value: initialPrefs.systemPrompt || "",
    rows: 3,
    onInput: (val) => onPrefsChange({ systemPrompt: val }),
  });

  const maxTokensField = NumberField({
    id: "maxTokens",
    label: "Max tokens",
    value: initialPrefs.maxTokens || "",
    min: 1,
    step: 1,
    inputMode: "numeric",
    placeholder: "Default",
    errorId: "budgetError",
    onInput: (val) => {
      validateBudget();
      onPrefsChange({ maxTokens: val });
      syncNavPreviews(lastState);
    },
  });

  const exportChatBtn = Button({
    label: "Export Markdown",
    iconName: "download",
    variant: "secondary",
    size: "sm",
    disabled: true,
    onClick: () => {
      if (typeof onExportChat === "function") onExportChat();
    },
  });

  const chatPane = h(
    "div",
    { className: "settings-pane", dataset: { category: "chat" } },
    Section({
      title: "Chat",
      children: [
        Card({
          children: [
            themeField.root,
            systemPromptField.root,
            maxTokensField.root,
            typeof onExportChat === "function"
              ? h("div", { className: "action-row action-row--end" }, exportChatBtn)
              : null,
          ],
        }),
      ],
    }),
  );

  // --- Model controls (active model summary + Manage Models + Sampling) ---
  const activeModelTitleEl = h("p", { className: "settings-model__name" }, "No model loaded");
  const contextInfoEl = h("p", { id: "contextInfo", className: "muted-note" });
  const manageModelsBtn = Button({
    label: "Manage models",
    iconName: "models",
    variant: "secondary",
    size: "sm",
    hidden: true,
    onClick: () => {
      if (typeof onOpenModels === "function") onOpenModels();
    },
  });

  const samplingHost = h("div", { className: "ui-section", hidden: true });
  const samplingBadgeHost = h("span");
  const samplingErr = h("p", { className: "field__error", hidden: true });

  function syncSamplingActions() {
    applySamplingBtn.disabled = !latestCanManage;
    resetSamplingBtn.disabled = !latestCanManage || (!latestHasOverrides && !samplingDirty);
  }

  function onSamplingInput() {
    samplingDirty = true;
    samplingErr.hidden = true;
    syncSamplingActions();
  }

  const tempField = NumberField({
    id: "sampTemp",
    label: "Temperature",
    value: "",
    min: 0,
    max: 2,
    step: 0.05,
    inputMode: "decimal",
    placeholder: "0",
    onInput: onSamplingInput,
  });

  const topPField = NumberField({
    id: "sampTopP",
    label: "Top P",
    value: "",
    min: 0,
    max: 1,
    step: 0.01,
    inputMode: "decimal",
    placeholder: "1",
    onInput: onSamplingInput,
  });

  const topKField = NumberField({
    id: "sampTopK",
    label: "Top K",
    value: "",
    min: 0,
    step: 1,
    inputMode: "numeric",
    placeholder: "0",
    onInput: onSamplingInput,
  });

  const minPField = NumberField({
    id: "sampMinP",
    label: "Min P",
    value: "",
    min: 0,
    max: 1,
    step: 0.005,
    inputMode: "decimal",
    placeholder: "0",
    onInput: onSamplingInput,
  });

  const applySamplingBtn = Button({
    label: "Apply",
    variant: "primary",
    size: "sm",
    disabled: true,
    onClick: async () => {
      const t = parseOptionalNumber(tempField.control.value, { min: 0, max: 2 });
      const p = parseOptionalNumber(topPField.control.value, { min: 0, max: 1 });
      const k = parseOptionalNumber(topKField.control.value, { min: 0, integer: true });
      const m = parseOptionalNumber(minPField.control.value, { min: 0, max: 1 });
      if (!t.ok || !p.ok || !k.ok || !m.ok) {
        samplingErr.textContent = "Ranges: temp 0–2, top_p/min_p 0–1, top_k integer >= 0.";
        samplingErr.hidden = false;
        return;
      }
      samplingErr.hidden = true;
      samplingDirty = false;
      syncSamplingActions();
      await onPatchSettings({ temp: t.value, top_p: p.value, top_k: k.value, min_p: m.value });
    },
  });

  const resetSamplingBtn = Button({
    label: "Reset",
    variant: "secondary",
    size: "sm",
    disabled: true,
    onClick: async () => {
      samplingErr.hidden = true;
      samplingDirty = false;
      tempField.setValue("");
      topPField.setValue("");
      topKField.setValue("");
      minPField.setValue("");
      syncSamplingActions();
      if (latestHasOverrides) {
        await onPatchSettings({ reset_sampling: true });
      }
    },
  });

  samplingHost.replaceChildren(
    Card({
      title: "Sampling",
      action: samplingBadgeHost,
      children: [
        h("div", { className: "sampling-grid" }, tempField.root, topPField.root, topKField.root, minPField.root),
        samplingErr,
        h("div", { className: "action-row" }, applySamplingBtn, resetSamplingBtn),
      ],
    }),
  );

  const modelPane = h(
    "div",
    { className: "settings-pane", dataset: { category: "model" }, hidden: true },
    Section({
      title: "Model",
      children: [
        Card({
          children: [
            h(
              "div",
              { className: "settings-model__row" },
              h("div", { className: "settings-model__info" }, activeModelTitleEl, contextInfoEl),
              manageModelsBtn,
            ),
          ],
        }),
        samplingHost,
      ],
    }),
  );

  // --- Server controls (Capacity, Default effort, Repeat guard, Prompt cache) ---
  const serverReadOnlyHost = h("span");
  const serverControlsHost = h("div", { className: "ui-section settings-server-controls", hidden: true });
  const cacheHost = h("div", { className: "ui-section", hidden: true });

  const capacitySlider = SliderField({
    id: "serverCapacity",
    label: "Capacity",
    value: 100,
    min: 20,
    max: 100,
    step: 10,
    formatValue: (v) => `${v}%`,
    onCommit: (val) => onPatchSettings({ capacity: val }),
  });

  const serverEffort = SelectField({
    id: "serverEffort",
    label: "Default effort",
    value: "high",
    options: ["off", "low", "high", "xhigh"].map((e) => ({ value: e, label: fmtEffortLabel(e) })),
    onChange: (val) => onPatchSettings({ reasoning_effort: val }),
  });

  const repeatGuard = ToggleField({
    id: "serverRepeatGuard",
    label: "Repeat guard",
    checked: false,
    onChange: (checked) => onPatchSettings({ repeat_guard: checked }),
  });

  serverControlsHost.replaceChildren(
    Section({
      title: "Server",
      action: serverReadOnlyHost,
      children: [
        Card({
          children: [capacitySlider.root, serverEffort.root, repeatGuard.root],
        }),
      ],
    }),
  );

  const serverPane = h(
    "div",
    { className: "settings-pane", dataset: { category: "server" }, hidden: true },
    serverControlsHost,
    cacheHost,
  );

  // --- Integrations controls (Web status + Brave monthly quota, Mail Proton Bridge/IMAP, Local Folders) ---
  const webBadgeHost = h("span");
  const webSummaryHost = h("div");
  const webQuotaMeterHost = h("div");
  const webQuotaErrEl = h("p", { className: "field__error", hidden: true });

  function markWebQuotaDirty() {
    ++webQuotaRevision;
    webQuotaDirty = true;
    webQuotaErrEl.hidden = true;
  }

  const webUsedField = NumberField({
    id: "webQuotaUsed",
    label: "Used",
    value: "0",
    min: 0,
    max: 10000000,
    step: 1,
    inputMode: "numeric",
    placeholder: "0",
    onInput: markWebQuotaDirty,
  });

  const webLimitField = NumberField({
    id: "webQuotaLimit",
    label: "Monthly limit",
    value: "1000",
    min: 0,
    max: 10000000,
    step: 1,
    inputMode: "numeric",
    placeholder: "1000",
    onInput: markWebQuotaDirty,
  });

  const saveWebQuotaBtn = Button({
    id: "saveWebQuotaBtn",
    label: "Save",
    variant: "primary",
    size: "sm",
    disabled: true,
    onClick: () => runAction(saveWebQuotaBtn, async () => {
      if (typeof onPatchIntegrations !== "function") return;
      const usedVal = parseInt(String(webUsedField.control.value || "").trim(), 10);
      const limitVal = parseInt(String(webLimitField.control.value || "").trim(), 10);
      if (!Number.isInteger(usedVal) || usedVal < 0 || usedVal > 10000000) {
        webQuotaErrEl.textContent = "Used must be a whole number (0 or higher).";
        webQuotaErrEl.hidden = false;
        return;
      }
      if (!Number.isInteger(limitVal) || limitVal < 0 || limitVal > 10000000) {
        webQuotaErrEl.textContent = "Monthly limit must be a whole number (0 disables cap).";
        webQuotaErrEl.hidden = false;
        return;
      }
      webQuotaErrEl.hidden = true;
      const revision = webQuotaRevision;
      const ok = await onPatchIntegrations({ web: { used: usedVal, monthly_limit: limitVal } });
      if (ok && revision === webQuotaRevision) webQuotaDirty = false;
    }),
  });

  const resetWebQuotaBtn = Button({
    id: "resetWebQuotaBtn",
    label: "Reset",
    variant: "ghost",
    size: "sm",
    disabled: true,
    onClick: () => runAction(resetWebQuotaBtn, async () => {
      if (typeof onPatchIntegrations !== "function") return;
      webQuotaErrEl.hidden = true;
      const revision = webQuotaRevision;
      const ok = await onPatchIntegrations({ web: { reset: true } });
      if (ok && revision === webQuotaRevision) webQuotaDirty = false;
    }),
  });

  const webQuotaControlsHost = h(
    "div",
    { className: "ui-stack", hidden: true },
    h("div", { className: "field-row" }, webUsedField.root, webLimitField.root),
    webQuotaErrEl,
    h("div", { className: "action-row" }, saveWebQuotaBtn, resetWebQuotaBtn),
  );

  const webCardHost = h(
    "div",
    { className: "ui-section" },
    Card({
      title: "Web",
      action: webBadgeHost,
      children: [webSummaryHost, webQuotaMeterHost, webQuotaControlsHost],
    }),
  );

  function fmtQuotaResetDate(epochSec) {
    const n = Number(epochSec);
    if (!Number.isFinite(n) || n <= 0) return "";
    try {
      const dt = new Date(n * 1000);
      return dt.toLocaleDateString(undefined, { month: "short", day: "numeric" });
    } catch {
      return "";
    }
  }

  const mailBadgeHost = h("span");
  const mailTestResultEl = h("p", { className: "integrations-result", hidden: true });
  const mailPasswordNote = h("span", { className: "field__meta", hidden: true }, "Saved");

  function markMailDirty() {
    ++mailRevision;
    mailDirty = true;
    mailTestResultEl.hidden = true;
  }

  function markFoldersDirty() {
    ++foldersRevision;
    foldersDirty = true;
    foldersTestResultEl.hidden = true;
  }

  async function runAction(button, action) {
    if (pendingActions.has(button) || !latestCanManage) return;
    pendingActions.add(button);
    button.disabled = true;
    try {
      await action();
    } finally {
      pendingActions.delete(button);
      button.disabled = !latestCanManage;
    }
  }

  const mailEnabledToggle = ToggleField({
    id: "mailEnabled",
    label: "Enable read-only Mail",
    checked: false,
    onChange: markMailDirty,
  });

  const mailHostInput = h("input", {
    id: "mailHost",
    type: "text",
    className: "field__control",
    placeholder: "127.0.0.1",
    autocomplete: "off",
    onInput: markMailDirty,
  });
  const mailHostField = h(
    "div",
    { className: "field" },
    h("label", { className: "field__label", for: "mailHost" }, "Host"),
    mailHostInput,
  );

  const mailPortField = NumberField({
    id: "mailPort",
    label: "Port",
    value: "1143",
    min: 1,
    max: 65535,
    step: 1,
    inputMode: "numeric",
    placeholder: "1143",
    onInput: markMailDirty,
  });

  const mailTlsField = SelectField({
    id: "mailTls",
    label: "TLS",
    value: "starttls",
    options: [
      { value: "starttls", label: "STARTTLS" },
      { value: "ssl", label: "SSL" },
      { value: "none", label: "None (loopback)" },
    ],
    onChange: markMailDirty,
  });

  const mailUserInput = h("input", {
    id: "mailUser",
    type: "text",
    className: "field__control",
    autocomplete: "username",
    placeholder: "name@proton.me",
    onInput: markMailDirty,
  });
  const mailUserField = h(
    "div",
    { className: "field" },
    h("label", { className: "field__label", for: "mailUser" }, "Username"),
    mailUserInput,
  );

  const mailPasswordInput = h("input", {
    id: "mailPassword",
    type: "password",
    className: "field__control",
    autocomplete: "current-password",
    placeholder: "Bridge password",
    onInput: markMailDirty,
  });
  const mailPasswordField = h(
    "div",
    { className: "field" },
    h("div", { className: "field__row" }, h("label", { className: "field__label", for: "mailPassword" }, "Password"), mailPasswordNote),
    mailPasswordInput,
  );

  function buildMailPayload() {
    const port = mailPortField.control;
    const portNum = Number(port.value || 1143);
    if (!port.validity.valid || !Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      showIntegrationResult(mailTestResultEl, { ok: false, message: "Enter a port from 1 to 65535." });
      port.focus();
      return null;
    }
    const out = {
      enabled: Boolean(mailEnabledToggle.control.checked),
      host: mailHostInput.value.trim() || "127.0.0.1",
      port: portNum,
      tls: mailTlsField.control.value || "starttls",
      username: mailUserInput.value.trim(),
    };
    if (mailPasswordInput.value) out.password = mailPasswordInput.value;
    return out;
  }

  function showIntegrationResult(el, res) {
    if (!res) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.className = res.ok ? "integrations-result integrations-result--ok" : "integrations-result integrations-result--danger";
    el.textContent = res.message || (res.ok ? "Connected." : "Connection failed.");
  }

  const saveMailBtn = Button({
    label: "Save",
    variant: "primary",
    size: "sm",
    disabled: true,
    onClick: () => runAction(saveMailBtn, async () => {
      if (typeof onPatchIntegrations !== "function") return;
      const mail = buildMailPayload();
      if (!mail) return;
      const revision = mailRevision;
      const ok = await onPatchIntegrations({ mail });
      if (ok && revision === mailRevision) {
        mailDirty = false;
        mailPasswordInput.value = "";
      }
    }),
  });

  const testMailBtn = Button({
    label: "Test",
    variant: "secondary",
    size: "sm",
    disabled: true,
    onClick: () => runAction(testMailBtn, async () => {
      if (typeof onTestIntegration !== "function") return;
      const config = buildMailPayload();
      if (!config) return;
      const revision = mailRevision;
      showIntegrationResult(mailTestResultEl, null);
      const res = await onTestIntegration({ connector: "mail", config });
      if (revision === mailRevision) showIntegrationResult(mailTestResultEl, res);
    }),
  });

  const clearMailPwdBtn = Button({
    label: "Clear password",
    variant: "ghost",
    size: "sm",
    hidden: true,
    onClick: () => runAction(clearMailPwdBtn, async () => {
      if (typeof onPatchIntegrations !== "function") return;
      const revision = mailRevision;
      const ok = await onPatchIntegrations({ mail: { clear_password: true } });
      if (ok && revision === mailRevision) {
        ++mailRevision;
        mailTestResultEl.hidden = true;
        mailPasswordInput.value = "";
      }
    }),
  });

  const mailCardHost = h(
    "div",
    { className: "ui-section", hidden: true },
    Card({
      title: "Mail",
      action: mailBadgeHost,
      children: [
        h("p", { className: "muted-note" }, "Requires Proton Mail Bridge on this Mac."),
        mailEnabledToggle.root,
        h("div", { className: "sampling-grid" }, mailHostField, mailPortField.root),
        mailTlsField.root,
        mailUserField,
        mailPasswordField,
        mailTestResultEl,
        h("div", { className: "action-row" }, saveMailBtn, testMailBtn, clearMailPwdBtn),
      ],
    }),
  );

  // Local Folders card
  const foldersBadgeHost = h("span");
  const foldersTestResultEl = h("p", { className: "integrations-result", hidden: true });
  const foldersListEl = h("div", { className: "folders-list" });
  const folderInput = h("input", {
    id: "folderPathInput",
    type: "text",
    className: "field__control",
    placeholder: "~/Documents/Notes",
    autocomplete: "off",
    "aria-label": "Folder path",
    onKeydown: (e) => {
      if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        addFolderFromInput();
      }
    },
  });

  function renderFolderList() {
    if (!folderPaths.length) {
      foldersListEl.replaceChildren(h("p", { className: "muted-note" }, "No folders allowed."));
      return;
    }
    foldersListEl.replaceChildren(
      ...folderPaths.map((p, idx) =>
        h(
          "div",
          { className: "folder-row" },
          h("span", { className: "folder-row__path mono", title: p }, p),
          Button({
            iconName: "close",
            variant: "ghost",
            size: "sm",
            disabled: !latestCanManage,
            ariaLabel: `Remove ${p}`,
            onClick: () => {
              folderPaths = folderPaths.filter((_, i) => i !== idx);
              markFoldersDirty();
              renderFolderList();
            },
          }),
        ),
      ),
    );
  }

  function addFolderFromInput() {
    const val = folderInput.value.trim();
    if (!val) return;
    if (!folderPaths.includes(val)) {
      folderPaths = [...folderPaths, val];
      markFoldersDirty();
      renderFolderList();
    }
    folderInput.value = "";
  }

  const addFolderBtn = Button({
    label: "Add",
    variant: "secondary",
    size: "sm",
    disabled: true,
    onClick: () => addFolderFromInput(),
  });

  const foldersEnabledToggle = ToggleField({
    id: "foldersEnabled",
    label: "Enable read-only Local Folders",
    checked: false,
    onChange: markFoldersDirty,
  });

  const saveFoldersBtn = Button({
    label: "Save",
    variant: "primary",
    size: "sm",
    disabled: true,
    onClick: () => runAction(saveFoldersBtn, async () => {
      if (typeof onPatchIntegrations !== "function") return;
      const revision = foldersRevision;
      const ok = await onPatchIntegrations({
        folders: { enabled: Boolean(foldersEnabledToggle.control.checked), folders: folderPaths.slice() },
      });
      if (ok && revision === foldersRevision) foldersDirty = false;
    }),
  });

  const testFoldersBtn = Button({
    label: "Test",
    variant: "secondary",
    size: "sm",
    disabled: true,
    onClick: () => runAction(testFoldersBtn, async () => {
      if (typeof onTestIntegration !== "function") return;
      const revision = foldersRevision;
      showIntegrationResult(foldersTestResultEl, null);
      const res = await onTestIntegration({
        connector: "folders",
        config: { enabled: Boolean(foldersEnabledToggle.control.checked), folders: folderPaths.slice() },
      });
      if (revision === foldersRevision) showIntegrationResult(foldersTestResultEl, res);
    }),
  });

  const foldersCardHost = h(
    "div",
    { className: "ui-section", hidden: true },
    Card({
      title: "Local Folders",
      action: foldersBadgeHost,
      children: [
        foldersEnabledToggle.root,
        foldersListEl,
        h("div", { className: "folder-add-row" }, folderInput, addFolderBtn),
        foldersTestResultEl,
        h("div", { className: "action-row" }, saveFoldersBtn, testFoldersBtn),
      ],
    }),
  );

  const integrationsPane = h(
    "div",
    { className: "settings-pane", dataset: { category: "integrations" }, hidden: true },
    Section({
      title: "Integrations",
      children: [webCardHost, mailCardHost, foldersCardHost],
    }),
  );

  const panesByCategory = {
    chat: chatPane,
    model: modelPane,
    server: serverPane,
    integrations: integrationsPane,
  };

  // --- Category navigation rail (desktop) / category list (mobile) ---
  const navItems = new Map();
  const navButtons = CATEGORIES.map((cat) => {
    const previewEl = h("span", { className: "settings-nav__preview" });
    const btn = h(
      "button",
      {
        type: "button",
        className: "settings-nav__item",
        dataset: { category: cat.id },
        "aria-current": cat.id === activeCategory ? "page" : null,
        onClick: () => selectCategory(cat.id, { enterDetail: true, animate: true }),
      },
      h("span", { className: "settings-nav__icon", "aria-hidden": "true" }, icon(cat.iconName, "icon--sm")),
      h(
        "span",
        { className: "settings-nav__text" },
        h("span", { className: "settings-nav__title" }, cat.title),
        previewEl,
      ),
      icon("chevronRight", "icon--sm settings-nav__chevron"),
    );
    navItems.set(cat.id, { btn, previewEl, meta: cat });
    return btn;
  });

  const navEl = h("nav", { className: "settings-nav", "aria-label": "Settings categories" }, navButtons);
  const panesWrap = h("div", { className: "settings-panes" }, chatPane, modelPane, serverPane, integrationsPane);
  const shellEl = h(
    "div",
    { className: "settings-shell", dataset: { mobileView: "list" } },
    navEl,
    panesWrap,
  );
  drawer.body.replaceChildren(shellEl);

  const navMotion = createMotionSlot(navEl);
  const panesMotion = createMotionSlot(panesWrap);

  let lastState = null;

  function syncHeaderAndView() {
    const mobile = isMobileViewport();
    const inMobileDetail = mobile && mobileView === "detail";
    shellEl.dataset.mobileView = mobileView;
    backBtn.hidden = !inMobileDetail;
    const catMeta = CATEGORIES.find((c) => c.id === activeCategory);
    if (drawerTitleEl) {
      drawerTitleEl.textContent = inMobileDetail && catMeta ? catMeta.title : "Settings";
    }
    for (const [id, pane] of Object.entries(panesByCategory)) {
      pane.hidden = id !== activeCategory;
    }
    for (const [id, entry] of navItems.entries()) {
      const selected = id === activeCategory;
      entry.btn.classList.toggle("settings-nav__item--active", selected);
      if (selected) entry.btn.setAttribute("aria-current", "page");
      else entry.btn.removeAttribute("aria-current");
    }
  }

  function showMobileList({ animate = false } = {}) {
    mobileView = "list";
    panesMotion.cancel();
    syncHeaderAndView();
    drawer.body.scrollTop = 0;
    if (animate && isMobileViewport() && !prefersReducedMotion()) {
      navMotion.play(LIST_SLIDE_IN, { duration: 170, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" });
    }
    navItems.get(activeCategory)?.btn?.focus?.({ preventScroll: true });
  }

  function selectCategory(id, { enterDetail = false, animate = false } = {}) {
    if (!panesByCategory[id]) return;
    if (id === "server" && !latestManagementAvailable) return;
    if (id === "integrations" && !latestIntegrationsAvailable) return;
    activeCategory = id;
    if (enterDetail) mobileView = "detail";
    navMotion.cancel();
    syncHeaderAndView();
    if (enterDetail && isMobileViewport()) backBtn.focus({ preventScroll: true });
    if (animate && !prefersReducedMotion()) {
      const frames = isMobileViewport() ? PANE_SLIDE_IN : [{ opacity: 0.6 }, { opacity: 1 }];
      panesMotion.play(frames, { duration: 160, easing: "cubic-bezier(0.16, 1, 0.30, 1)", fill: "both" });
    }
    if (drawer.body) drawer.body.scrollTop = 0;
  }

  function syncNavPreviews(state) {
    const themeLabel = capitalizeTheme(themeField.control.value || "system");
    const maxTok = maxTokensField.control.value ? `${Number(maxTokensField.control.value).toLocaleString()} tok` : "";
    navItems.get("chat").previewEl.textContent = maxTok ? `${themeLabel} · ${maxTok}` : themeLabel;

    const modelId = state?.status?.model_id || state?.identity?.model || "";
    const modelPreview = state?.connection === "ready" && modelId
      ? shortModelName(modelId, state?.status?.model)
      : (state?.connection === "unloaded" ? "Unloaded" : "Not loaded");
    navItems.get("model").previewEl.textContent = latestHasOverrides ? `${modelPreview} · Custom` : modelPreview;

    const serverEntry = navItems.get("server");
    const showServer = Boolean(state?.managementAvailable);
    latestManagementAvailable = showServer;
    serverEntry.btn.hidden = !showServer;
    if (showServer) {
      const cap = state?.settings?.capacity ?? state?.status?.capacity ?? 100;
      const eff = state?.settings?.reasoning_effort || state?.status?.reasoning_effort || "high";
      serverEntry.previewEl.textContent = `${cap}% · ${fmtEffortLabel(eff, { compact: true })}`;
    } else if (activeCategory === "server") {
      activeCategory = "chat";
      syncHeaderAndView();
    }

    const intEntry = navItems.get("integrations");
    const showIntegrations = Boolean(state?.integrationsAvailable || state?.toolsAvailable);
    latestIntegrationsAvailable = showIntegrations;
    intEntry.btn.hidden = !showIntegrations;
    if (showIntegrations) {
      const enabledParts = [];
      if (state?.availableConnectors?.includes("web") ?? state?.toolsAvailable) enabledParts.push("Web");
      if (state?.integrations?.mail?.enabled) enabledParts.push("Mail");
      if (state?.integrations?.folders?.enabled) enabledParts.push("Files");
      intEntry.previewEl.textContent = enabledParts.length ? enabledParts.join(" · ") : "Off";
    } else if (activeCategory === "integrations") {
      activeCategory = "chat";
      syncHeaderAndView();
    }
  }

  function validateBudget() {
    const input = maxTokensField.control;
    const valid = input.validity.valid && (input.value === "" || Number.isSafeInteger(input.valueAsNumber));
    const errEl = maxTokensField.errorEl;
    if (errEl) {
      errEl.hidden = valid;
      errEl.textContent = valid ? "" : "Enter a positive whole number or leave blank.";
    }
    if (valid) input.removeAttribute("aria-invalid");
    else input.setAttribute("aria-invalid", "true");
    return valid;
  }

  function renderServerSection(state) {
    const { settings, status, managementAvailable } = state;
    if (!managementAvailable || !settings) {
      serverControlsHost.hidden = true;
      samplingHost.hidden = true;
      latestCanManage = false;
      latestHasOverrides = false;
      return;
    }

    serverControlsHost.hidden = false;
    samplingHost.hidden = false;
    const canManage = Boolean(settings.management_enabled ?? status?.management_enabled);
    latestCanManage = canManage;

    if (canManage) serverReadOnlyHost.replaceChildren();
    else serverReadOnlyHost.replaceChildren(Badge({ label: "Read-only", tone: "warn" }));

    if (document.activeElement !== capacitySlider.control) {
      capacitySlider.setValue(settings.capacity ?? 100);
    }
    capacitySlider.setDisabled(!canManage);

    const serverEfforts = settings.available_reasoning_efforts?.length
      ? settings.available_reasoning_efforts
      : ["off", "low", "high", "xhigh"];
    const normalizedEffort = normalizeServerEffort(settings.reasoning_effort || "high", serverEfforts);
    serverEffort.setOptions(
      serverEfforts.map((e) => ({ value: e, label: fmtEffortLabel(e) })),
      normalizedEffort,
    );
    serverEffort.setDisabled(!canManage);

    repeatGuard.setChecked(Boolean(settings.repeat_guard));
    repeatGuard.setDisabled(!canManage);

    const md = settings.sampling?.model_defaults || settings.model_defaults?.sampling || {};
    const ov = settings.sampling?.overrides || {};
    const fam = settings.model_defaults?.family;
    const familyLabel = fam === "mistral5"
      ? "Mistral 5 defaults"
      : fam === "qwen4"
        ? "Qwen4 defaults"
        : fam === "lfm3"
          ? "LFM3 defaults"
          : fam === "neutrino2"
            ? "Neutrino-2 defaults"
            : fam === "mlx_lm"
              ? "MLX defaults"
              : "Defaults";
    const hasOverrides = ov.temp != null || ov.top_p != null || ov.top_k != null || ov.min_p != null;
    latestHasOverrides = hasOverrides;

    samplingBadgeHost.replaceChildren(
      hasOverrides ? Badge({ label: "Custom", tone: "accent" }) : Badge({ label: familyLabel }),
    );

    tempField.setPlaceholder(String(md.temp ?? 0));
    topPField.setPlaceholder(String(md.top_p ?? 1));
    topKField.setPlaceholder(String(md.top_k ?? 0));
    minPField.setPlaceholder(String(md.min_p ?? 0));

    tempField.setDisabled(!canManage);
    topPField.setDisabled(!canManage);
    topKField.setDisabled(!canManage);
    minPField.setDisabled(!canManage);

    if (!samplingDirty) {
      tempField.setValue(ov.temp ?? "");
      topPField.setValue(ov.top_p ?? "");
      topKField.setValue(ov.top_k ?? "");
      minPField.setValue(ov.min_p ?? "");
    }

    syncSamplingActions();
  }

  function renderCacheSection(state) {
    const { status, settings, isStreaming, actionInFlight, managementAvailable } = state;
    const pc = settings?.prompt_cache || status?.prompt_cache;
    if (!managementAvailable || !pc) {
      cacheHost.hidden = true;
      cacheHost.replaceChildren();
      return;
    }
    cacheHost.hidden = false;
    const canManage = Boolean(settings?.management_enabled ?? status?.management_enabled);
    const budgetBytes = Math.max(1, (pc.budget_gb || 0) * (1024 ** 3));
    const usedBytes = pc.used_bytes || 0;
    const canClear = canManage && !isStreaming && !actionInFlight && !status?.busy && (usedBytes > 0 || (pc.memory_entries || 0) > 0);

    const children = [];
    if (pc.enabled) {
      children.push(
        MeterBar({
          label: "Usage",
          valueText: pc.budget_gb > 0 ? `${fmtBytes(usedBytes)} / ${fmtGB(pc.budget_gb, 0)}` : fmtBytes(usedBytes),
          max: budgetBytes,
          segments: [{ value: usedBytes, tone: usedBytes / budgetBytes > 0.85 ? "warn" : "accent" }],
          note: `${pc.snapshot_count || 0} disk · ${pc.memory_entries || 0} RAM`,
        }),
      );
      children.push(
        h(
          "div",
          { className: "action-row action-row--end" },
          Button({
            label: "Clear Cache",
            iconName: "trash",
            variant: "danger",
            size: "sm",
            disabled: !canClear,
            onClick: async () => {
              const ok = await confirmDialog.confirm({
                title: "Clear Prompt Cache?",
                body: "Removes cached prompt snapshots.",
                confirmLabel: "Clear Cache",
                tone: "danger",
              });
              if (ok) onClearCache();
            },
          }),
        ),
      );
    } else {
      children.push(KeyValueGrid([{ label: "Flag", value: "--prompt-cache-dir", mono: true }]));
    }

    cacheHost.replaceChildren(
      Section({
        title: "Prompt cache",
        action: Badge({ label: pc.enabled ? "Enabled" : "Off", tone: pc.enabled ? "ok" : "neutral" }),
        children: [Card({ children })],
      }),
    );
  }

  function renderIntegrationsSection(state) {
    const { toolsAvailable, toolsInfo, integrations, integrationsAvailable, settings, status } = state;
    const canManage = Boolean(settings?.management_enabled ?? status?.management_enabled ?? integrationsAvailable);
    latestCanManage = canManage;

    if (state.availableConnectors?.includes("web") ?? toolsAvailable) {
      const searchReady = Boolean(toolsInfo?.web_search_ready);
      const wsEntry = (toolsInfo?.tools || []).find((t) => t.name === "web_search");
      const quota = integrations?.web?.quota || toolsInfo?.web_search_quota || toolsInfo?.connectors?.web?.quota || null;
      webCardHost.hidden = false;
      webBadgeHost.replaceChildren(
        Badge({ label: searchReady ? "Ready" : "Fetch only", tone: searchReady ? "ok" : "neutral" }),
      );
      webSummaryHost.replaceChildren(
        KeyValueGrid([
          { label: "Search", value: searchReady ? (wsEntry?.backend || "Enabled") : "Unconfigured" },
          { label: "Fetch", value: "HTTP" },
        ]),
      );

      if (quota && typeof quota === "object") {
        const used = Math.max(0, Number(quota.used ?? 0) || 0);
        const limit = quota.limit != null && Number(quota.limit) > 0 ? Number(quota.limit) : null;
        const remaining = limit !== null ? Math.max(0, Number(quota.remaining ?? (limit - used))) : null;
        const ratio = limit ? used / limit : 0;
        const tone = ratio >= 0.95 ? "danger" : (ratio >= 0.80 ? "warn" : "accent");
        const resetLabel = fmtQuotaResetDate(quota.reset_at);
        const noteParts = [];
        if (quota.source === "brave_headers") noteParts.push("Brave live");
        if (remaining !== null) noteParts.push(`${remaining.toLocaleString()} left`);
        else noteParts.push("No monthly cap");
        if (resetLabel) noteParts.push(`Resets ${resetLabel}`);

        webQuotaMeterHost.hidden = false;
        webQuotaMeterHost.replaceChildren(
          MeterBar({
            label: "Monthly searches",
            valueText: limit !== null ? `${used.toLocaleString()} / ${limit.toLocaleString()}` : `${used.toLocaleString()} used`,
            max: limit || Math.max(1, used),
            segments: [{ value: used, tone }],
            note: noteParts.join(" · "),
          }),
        );

        const showQuotaControls = Boolean(integrationsAvailable);
        webQuotaControlsHost.hidden = !showQuotaControls;
        if (showQuotaControls) {
          if (!webQuotaDirty) {
            webUsedField.setValue(used);
            webLimitField.setValue(quota.monthly_limit ?? limit ?? 1000);
          }
          webUsedField.setDisabled(!canManage);
          webLimitField.setDisabled(!canManage);
          saveWebQuotaBtn.disabled = !canManage || pendingActions.has(saveWebQuotaBtn);
          resetWebQuotaBtn.disabled = !canManage || pendingActions.has(resetWebQuotaBtn);
        }
      } else {
        webQuotaMeterHost.hidden = true;
        webQuotaMeterHost.replaceChildren();
        webQuotaControlsHost.hidden = true;
      }
    } else {
      webCardHost.hidden = true;
      webQuotaMeterHost.replaceChildren();
      webQuotaControlsHost.hidden = true;
    }

    if (!integrationsAvailable || !integrations) {
      mailCardHost.hidden = true;
      foldersCardHost.hidden = true;
      return;
    }

    const mail = integrations.mail || {};
    mailCardHost.hidden = false;
    mailHasPassword = Boolean(mail.has_password);
    mailBadgeHost.replaceChildren(
      !canManage
        ? Badge({ label: "Read-only", tone: "warn" })
        : Badge({
            label: mail.available ? "Ready" : (mail.enabled ? "Setup needed" : "Off"),
            tone: mail.available ? "ok" : (mail.enabled ? "warn" : "neutral"),
          }),
    );
    mailPasswordNote.hidden = !mailHasPassword;
    mailPasswordInput.setAttribute("placeholder", mailHasPassword ? "Saved (leave blank to keep)" : "Bridge password");
    clearMailPwdBtn.hidden = !mailHasPassword || !canManage;

    if (!mailDirty) {
      mailEnabledToggle.setChecked(Boolean(mail.enabled));
      mailHostInput.value = mail.host || "127.0.0.1";
      mailPortField.setValue(mail.port ?? 1143);
      mailTlsField.control.value = mail.tls || "starttls";
      mailUserInput.value = mail.username || "";
    }
    mailEnabledToggle.setDisabled(!canManage);
    mailHostInput.disabled = !canManage;
    mailPortField.setDisabled(!canManage);
    mailTlsField.setDisabled(!canManage);
    mailUserInput.disabled = !canManage;
    mailPasswordInput.disabled = !canManage;

    const folders = integrations.folders || {};
    foldersCardHost.hidden = false;
    foldersBadgeHost.replaceChildren(
      !canManage
        ? Badge({ label: "Read-only", tone: "warn" })
        : Badge({
            label: folders.available ? "Ready" : (folders.enabled ? "No folders" : "Off"),
            tone: folders.available ? "ok" : (folders.enabled ? "warn" : "neutral"),
          }),
    );
    if (!foldersDirty) {
      foldersEnabledToggle.setChecked(Boolean(folders.enabled));
      const paths = Array.isArray(folders.folders) ? folders.folders : [];
      if (!foldersListEl.firstElementChild || paths.length !== folderPaths.length ||
          paths.some((path, i) => path !== folderPaths[i])) {
        folderPaths = paths.slice();
        renderFolderList();
      }
    }
    for (const button of foldersListEl.querySelectorAll?.("button") || []) button.disabled = !canManage;
    foldersEnabledToggle.setDisabled(!canManage);
    folderInput.disabled = !canManage;
    addFolderBtn.disabled = !canManage;
    for (const button of [saveMailBtn, testMailBtn, clearMailPwdBtn, saveFoldersBtn, testFoldersBtn]) {
      button.disabled = !canManage || pendingActions.has(button);
    }
  }

  function render(state) {
    lastState = state;
    const { connection, identity, modelContext, status, managementAvailable, turnCount = 0, concealed = false } = state;
    exportChatBtn.disabled = !turnCount || Boolean(concealed);
    if (connection === "ready" && identity?.model) {
      activeModelTitleEl.textContent = shortModelName(identity.model, status?.model);
      const ctxPart = Number.isSafeInteger(modelContext) ? ` · ${modelContext.toLocaleString()} context tokens` : "";
      contextInfoEl.textContent = `${identity.model}${ctxPart}`;
    } else {
      activeModelTitleEl.textContent = connection === "unloaded" ? "No model loaded" : "Not connected";
      contextInfoEl.textContent = "";
    }
    manageModelsBtn.hidden = !managementAvailable || typeof onOpenModels !== "function";

    if (!drawer.isOpen()) return;
    renderServerSection(state);
    renderCacheSection(state);
    renderIntegrationsSection(state);
    syncNavPreviews(state);
    syncHeaderAndView();
  }

  function onViewportResize() {
    if (drawer.isOpen()) syncHeaderAndView();
  }
  function openView(view, opts) {
    mobileView = view;
    syncHeaderAndView();
    window.addEventListener("resize", onViewportResize, { passive: true });
    drawer.open(opts);
    drawer.body.scrollTop = 0;
  }

  syncHeaderAndView();

  return {
    ...drawer,
    open(opts = {}) {
      openView("list", opts);
    },
    selectCategory,
    showMobileList,
    render,
    validateBudget,
    getChatOptions() {
      return {
        maxTokens: maxTokensField.control.value ? maxTokensField.control.valueAsNumber : null,
        systemPrompt: systemPromptField.control.value.trim(),
      };
    },
    setSystemPrompt(value) {
      systemPromptField.control.value = typeof value === "string" ? value : "";
    },
    openBudget() {
      activeCategory = "chat";
      openView("detail", { focusEl: maxTokensField.control });
    },
    resetCacheKey() {
      samplingDirty = false;
      samplingErr.hidden = true;
      mailDirty = false;
      foldersDirty = false;
      webQuotaDirty = false;
      webQuotaErrEl.hidden = true;
      mailTestResultEl.hidden = true;
      foldersTestResultEl.hidden = true;
    },
  };
}
