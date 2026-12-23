import { h } from "../lib/dom.js";
import { fmtBytes, fmtGB } from "../lib/format.js";
import {
  Badge,
  Button,
  Card,
  MeterBar,
  NumberField,
  Section,
  SelectField,
  SliderField,
  TextAreaField,
  ToggleField,
  createDrawer,
} from "../primitives/index.js";

const EFFORT_LABELS = {
  "": "Server default",
  off: "Off",
  none: "None",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Maximum",
};

const ALL_CHAT_EFFORTS = ["", "none", "minimal", "low", "medium", "high", "xhigh", "max"];

export function normalizeServerEffort(value, available) {
  if (!Array.isArray(available) || !available.length) return value || "medium";
  if (available.includes(value)) return value;
  const fallbackMap = {
    none: ["off", "low"],
    minimal: ["low", "off"],
    medium: ["high", "low"],
    xhigh: ["max", "high"],
    max: ["xhigh", "high"],
  };
  for (const candidate of fallbackMap[value] || []) {
    if (available.includes(candidate)) return candidate;
  }
  return available[0];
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

export function createSettingsDrawer({
  initialPrefs,
  confirmDialog,
  onPatchSettings,
  onClearCache,
  onPrefsChange,
  onClose,
}) {
  const drawer = createDrawer({ id: "settings-drawer", title: "Settings", onClose });

  const serverHost = h("div", { className: "ui-section" });
  const cacheHost = h("div", { className: "ui-section" });

  // Persistent Chat Defaults controls (never recreated so focus & test selectors stay stable).
  const effortField = SelectField({
    id: "effort",
    label: "Reasoning",
    value: initialPrefs.effort || "",
    options: ALL_CHAT_EFFORTS.map((v) => ({ value: v, label: EFFORT_LABELS[v] || v })),
    onChange: (val) => onPrefsChange({ effort: val }),
  });

  const maxTokensField = NumberField({
    id: "maxTokens",
    label: "Max tokens",
    value: initialPrefs.maxTokens || "",
    min: 1,
    step: 1,
    placeholder: "Default",
    errorId: "budgetError",
    onInput: (val) => {
      validateBudget();
      onPrefsChange({ maxTokens: val });
    },
  });

  const systemPromptField = TextAreaField({
    id: "systemPrompt",
    label: "System prompt",
    value: initialPrefs.systemPrompt || "",
    placeholder: "Optional instructions sent at the start of every chat…",
    rows: 3,
    onInput: (val) => onPrefsChange({ systemPrompt: val }),
  });

  const themeField = SelectField({
    id: "themeSelect",
    label: "Theme",
    value: initialPrefs.theme || "system",
    options: [
      { value: "system", label: "System" },
      { value: "light", label: "Light" },
      { value: "dark", label: "Dark" },
    ],
    onChange: (val) => onPrefsChange({ theme: val }),
  });

  const contextInfoEl = h("p", { id: "contextInfo", className: "muted-note" });

  const chatSection = Section({
    title: "Chat Defaults",
    children: [
      Card({
        children: [
          effortField.root,
          maxTokensField.root,
          systemPromptField.root,
          themeField.root,
          contextInfoEl,
        ],
      }),
    ],
  });

  drawer.body.replaceChildren(serverHost, cacheHost, chatSection);

  function validateBudget() {
    const input = maxTokensField.control;
    const valid = input.validity.valid && (input.value === "" || Number.isSafeInteger(input.valueAsNumber));
    const errEl = maxTokensField.errorEl;
    if (errEl) {
      errEl.hidden = valid;
      errEl.textContent = valid ? "" : "Enter a positive whole number, or leave Max tokens blank.";
    }
    if (valid) input.removeAttribute("aria-invalid");
    else input.setAttribute("aria-invalid", "true");
    return valid;
  }

  let samplingDirty = false;
  let lastSettingsKey = "";

  function renderServerSection(state) {
    const { settings, status, managementAvailable } = state;
    if (!managementAvailable || !settings) {
      serverHost.hidden = true;
      serverHost.replaceChildren();
      return;
    }

    // Do not clobber sampling inputs while user is actively editing them.
    if (samplingDirty && serverHost.contains(document.activeElement)) return;

    const canManage = Boolean(settings.management_enabled ?? status?.management_enabled);
    const snapKey = JSON.stringify({
      canManage,
      cap: settings.capacity,
      eff: settings.reasoning_effort,
      availEff: settings.available_reasoning_efforts,
      rg: settings.repeat_guard,
      samp: settings.sampling,
      fam: settings.model_defaults?.family,
    });
    if (snapKey === lastSettingsKey && serverHost.childElementCount > 0) return;
    lastSettingsKey = snapKey;

    serverHost.hidden = false;
    const capacitySlider = SliderField({
      id: "serverCapacity",
      label: "Capacity",
      value: settings.capacity ?? 100,
      min: 20,
      max: 100,
      step: 10,
      formatValue: (v) => `${v}%`,
      hint: "Limit GPU/CPU duty cycle (20%–100%) for quieter background inference.",
      disabled: !canManage,
      onCommit: (val) => onPatchSettings({ capacity: val }),
    });

    const serverEfforts = settings.available_reasoning_efforts?.length
      ? settings.available_reasoning_efforts
      : ["off", "low", "medium", "high", "xhigh"];
    const normalizedEffort = normalizeServerEffort(settings.reasoning_effort || "medium", serverEfforts);
    const serverEffort = SelectField({
      id: "serverEffort",
      label: "Server reasoning default",
      value: normalizedEffort,
      options: serverEfforts.map((e) => ({ value: e, label: EFFORT_LABELS[e] || e })),
      disabled: !canManage,
      onChange: (val) => onPatchSettings({ reasoning_effort: val }),
    });

    const repeatGuard = ToggleField({
      id: "serverRepeatGuard",
      label: "Repeat guard",
      checked: Boolean(settings.repeat_guard),
      hint: "Stops runaway token repetition loops automatically.",
      disabled: !canManage,
      onChange: (checked) => onPatchSettings({ repeat_guard: checked }),
    });

    const md = settings.sampling?.model_defaults || settings.model_defaults?.sampling || {};
    const ov = settings.sampling?.overrides || {};
    const familyLabel = settings.model_defaults?.family === "mistral5"
      ? "Mistral 5 defaults"
      : settings.model_defaults?.family === "qwen4"
        ? "Qwen4 defaults"
        : "Model defaults";
    const defaultsSummary = `${familyLabel}: temp ${md.temp ?? 0} · top_p ${md.top_p ?? 1} · top_k ${md.top_k ?? 0} · min_p ${md.min_p ?? 0}`;

    const samplingErr = h("p", { className: "field__error", hidden: true });
    const tempField = NumberField({
      id: "sampTemp",
      label: "Temperature",
      value: ov.temp ?? "",
      min: 0,
      max: 2,
      step: 0.05,
      placeholder: String(md.temp ?? 0),
      disabled: !canManage,
      onInput: () => { samplingDirty = true; },
    });
    const topPField = NumberField({
      id: "sampTopP",
      label: "Top P",
      value: ov.top_p ?? "",
      min: 0,
      max: 1,
      step: 0.01,
      placeholder: String(md.top_p ?? 1),
      disabled: !canManage,
      onInput: () => { samplingDirty = true; },
    });
    const topKField = NumberField({
      id: "sampTopK",
      label: "Top K",
      value: ov.top_k ?? "",
      min: 0,
      step: 1,
      placeholder: String(md.top_k ?? 0),
      disabled: !canManage,
      onInput: () => { samplingDirty = true; },
    });
    const minPField = NumberField({
      id: "sampMinP",
      label: "Min P",
      value: ov.min_p ?? "",
      min: 0,
      max: 1,
      step: 0.005,
      placeholder: String(md.min_p ?? 0),
      disabled: !canManage,
      onInput: () => { samplingDirty = true; },
    });

    const hasOverrides = ov.temp != null || ov.top_p != null || ov.top_k != null || ov.min_p != null;

    const applySamplingBtn = Button({
      label: "Apply sampling",
      variant: "primary",
      size: "sm",
      disabled: !canManage,
      onClick: async () => {
        const t = parseOptionalNumber(tempField.control.value, { min: 0, max: 2 });
        const p = parseOptionalNumber(topPField.control.value, { min: 0, max: 1 });
        const k = parseOptionalNumber(topKField.control.value, { min: 0, integer: true });
        const m = parseOptionalNumber(minPField.control.value, { min: 0, max: 1 });
        if (!t.ok || !p.ok || !k.ok || !m.ok) {
          samplingErr.textContent = "Check sampling ranges: temp 0–2, top_p/min_p 0–1, top_k >= 0 integer.";
          samplingErr.hidden = false;
          return;
        }
        samplingErr.hidden = true;
        samplingDirty = false;
        lastSettingsKey = "";
        await onPatchSettings({ temp: t.value, top_p: p.value, top_k: k.value, min_p: m.value });
      },
    });

    const resetSamplingBtn = Button({
      label: "Reset to defaults",
      variant: "secondary",
      size: "sm",
      disabled: !canManage || (!hasOverrides && !samplingDirty),
      onClick: async () => {
        samplingErr.hidden = true;
        samplingDirty = false;
        lastSettingsKey = "";
        await onPatchSettings({ reset_sampling: true });
      },
    });

    const cards = [
      Card({
        children: [capacitySlider.root, serverEffort.root, repeatGuard.root],
      }),
      Card({
        title: "Sampling overrides",
        subtitle: defaultsSummary,
        action: hasOverrides ? Badge({ label: "Custom", tone: "accent" }) : Badge({ label: "Defaults" }),
        children: [
          h("div", { className: "sampling-grid" }, tempField.root, topPField.root, topKField.root, minPField.root),
          samplingErr,
          h("div", { className: "action-row" }, applySamplingBtn, resetSamplingBtn),
        ],
      }),
    ];

    serverHost.replaceChildren(
      Section({
        title: "Live Server",
        action: canManage ? null : Badge({ label: "Read-only", tone: "warn" }),
        children: cards,
      }),
    );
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
          label: "Disk usage",
          valueText: pc.budget_gb > 0 ? `${fmtBytes(usedBytes)} / ${fmtGB(pc.budget_gb, 0)}` : fmtBytes(usedBytes),
          max: budgetBytes,
          segments: [{ value: usedBytes, tone: usedBytes / budgetBytes > 0.85 ? "warn" : "accent" }],
          note: `${pc.snapshot_count || 0} disk snapshots · ${pc.memory_entries || 0} in-memory entries`,
        }),
      );
      children.push(
        h(
          "div",
          { className: "action-row action-row--between" },
          h("span", { className: "muted-note" }, "Deletes cached prompt snapshots only. Models and settings are kept."),
          Button({
            label: "Clear Cache",
            iconName: "trash",
            variant: "danger",
            size: "sm",
            disabled: !canClear,
            onClick: async () => {
              const ok = await confirmDialog.confirm({
                title: "Clear Disk Prompt Cache?",
                body: "Deletes cached prompt snapshots from disk and memory. Models and settings are kept.",
                confirmLabel: "Clear Cache",
                tone: "danger",
              });
              if (ok) onClearCache();
            },
          }),
        ),
      );
    } else {
      children.push(h("p", { className: "muted-note" }, "Disk prompt caching is off. Start lamq6 with --prompt-cache-dir on an external SSD to enable it."));
    }

    cacheHost.replaceChildren(
      Section({
        title: "Disk Prompt Cache",
        action: Badge({ label: pc.enabled ? "Enabled" : "Off", tone: pc.enabled ? "ok" : "neutral" }),
        children: [Card({ children })],
      }),
    );
  }

  function render(state) {
    const { connection, identity, modelContext } = state;
    if (connection === "ready" && identity?.model) {
      const ctxPart = modelContext !== null ? ` · ${modelContext.toLocaleString()} context tokens` : "";
      contextInfoEl.textContent = `${identity.model}${ctxPart}`;
    } else {
      contextInfoEl.textContent = "";
    }

    if (!drawer.isOpen()) return;
    renderServerSection(state);
    renderCacheSection(state);
  }

  return {
    ...drawer,
    render,
    validateBudget,
    getChatOptions() {
      return {
        effort: effortField.control.value,
        maxTokens: maxTokensField.control.value ? maxTokensField.control.valueAsNumber : null,
        systemPrompt: systemPromptField.control.value.trim(),
      };
    },
    openBudget() {
      drawer.open({ focusEl: maxTokensField.control });
    },
    resetCacheKey() {
      lastSettingsKey = "";
      samplingDirty = false;
    },
  };
}
