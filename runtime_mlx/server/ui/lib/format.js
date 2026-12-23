const GIB = 1024 ** 3;
const MIB = 1024 ** 2;
const KIB = 1024;

const EFFORT_LABELS = {
  "": "Default",
  off: "Off",
  none: "Off",
  minimal: "Min",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "XHigh",
  max: "Max",
};

const EFFORT_COMPACT = {
  "": "Auto",
  off: "Off",
  none: "Off",
  minimal: "Min",
  low: "Low",
  medium: "Med",
  high: "High",
  xhigh: "XHigh",
  max: "Max",
};

export function bytesToGB(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return 0;
  return bytes / GIB;
}

export function fmtBytes(bytes, decimals = 1) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(decimals)} GB`;
  if (bytes >= MIB) return `${Math.round(bytes / MIB)} MB`;
  if (bytes >= KIB) return `${Math.round(bytes / KIB)} KB`;
  return `${Math.round(bytes)} B`;
}

export function fmtGB(gb, decimals = 1) {
  if (!Number.isFinite(gb) || gb <= 0) return "0 GB";
  return `${gb.toFixed(decimals)} GB`;
}

export function fmtContext(tokens) {
  if (!Number.isSafeInteger(tokens) || tokens <= 0) return "";
  if (tokens >= 1024 && tokens % 1024 === 0) return `${tokens / 1024}K`;
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K`;
  return String(tokens);
}

export function fmtTps(tps) {
  if (!Number.isFinite(tps) || tps <= 0) return "";
  return `${tps.toFixed(1)} tok/s`;
}

export function fmtEffortLabel(effort, { compact = false } = {}) {
  const key = String(effort ?? "").toLowerCase();
  const map = compact ? EFFORT_COMPACT : EFFORT_LABELS;
  return map[key] || (key ? key.charAt(0).toUpperCase() + key.slice(1) : map[""]);
}

export function normalizeEffortForModel(value, available) {
  if (!Array.isArray(available) || !available.length) return value || "medium";
  const key = String(value || "").toLowerCase();
  if (available.includes(key)) return key;
  const fallbackMap = {
    "": ["high", "medium", "low"],
    none: ["off", "low"],
    off: ["none", "low"],
    minimal: ["low", "off"],
    medium: ["high", "low"],
    xhigh: ["max", "high"],
    max: ["xhigh", "high"],
  };
  for (const candidate of fallbackMap[key] || []) {
    if (available.includes(candidate)) return candidate;
  }
  return available[0];
}

export function fmtRelativeTime(epochSeconds, nowMs = Date.now()) {
  const num = Number(epochSeconds);
  if (!Number.isFinite(num) || num <= 0) return "";
  const ms = num > 1e12 ? num : num * 1000;
  const diffSec = Math.max(0, Math.floor((nowMs - ms) / 1000));
  if (diffSec < 60) return "Just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay === 1) return "Yesterday";
  if (diffDay < 7) return `${diffDay}d ago`;
  const dt = new Date(ms);
  try {
    return dt.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  } catch {
    return dt.toISOString().slice(0, 10);
  }
}

export function safeHttpUrl(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || /[\s\u0000-\u001f]/.test(trimmed)) return null;
  if (typeof URL === "function") {
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
      return null;
    } catch {
      return null;
    }
  }
  const lower = trimmed.toLowerCase();
  const sep = ":" + "/" + "/";
  const isHttp = lower.startsWith("http" + sep);
  const isHttps = lower.startsWith("https" + sep);
  if (!isHttp && !isHttps) return null;
  const rest = trimmed.slice(isHttps ? 8 : 7);
  const authority = rest.split(/[/?#]/, 1)[0];
  return authority && !authority.includes("@") ? trimmed : null;
}

export function extractHostname(raw) {
  const href = safeHttpUrl(raw);
  if (!href) {
    const clean = String(raw || "").trim();
    return clean.length > 32 ? `${clean.slice(0, 31)}…` : (clean || "page");
  }
  if (typeof URL === "function") {
    try {
      return new URL(href).hostname.replace(/^www\./i, "");
    } catch {
      return "page";
    }
  }
  const sepIdx = href.indexOf(":" + "/" + "/");
  const rest = sepIdx >= 0 ? href.slice(sepIdx + 3) : href;
  const authority = rest.split(/[/?#]/, 1)[0];
  const host = authority.replace(/:\d+$/, "").replace(/^www\./i, "");
  return host || "page";
}

export function fmtPhase(phase, download) {
  switch (phase) {
    case "ready": return "Ready";
    case "unloaded": return "Unloaded";
    case "unloading": return "Unloading…";
    case "starting": return "Starting…";
    case "downloading": {
      if (download && download.total_bytes > 0) {
        const pct = Math.min(100, Math.round((download.completed_bytes / download.total_bytes) * 100));
        return `Downloading ${pct}%`;
      }
      return "Downloading…";
    }
    case "loading": return "Loading…";
    case "warming_up": return "Warming up…";
    case "error": return "Error";
    default: return "Connecting…";
  }
}

export function isTransitionPhase(phase) {
  return phase === "starting" || phase === "downloading" || phase === "loading" || phase === "warming_up" || phase === "unloading";
}

export function shortModelName(modelId, modelSpec) {
  const raw = String(modelId || modelSpec || "").trim();
  if (!raw) return "Unloaded";
  const leaf = raw.includes("/") ? raw.slice(raw.lastIndexOf("/") + 1) : raw;
  return leaf
    .replace(/^Qwen4-35B-A3B-LookAtMyQuant-/, "Qwen4 ")
    .replace(/^Mistral-5-Nano-LookAtMyQuant-/, "Mistral 5 ")
    .replace(/^LFM3-([0-9.]+B)(?:-MLX)?(?:-(?:4|6|8)bit)?$/i, "LFM3 $1")
    .replace(/^gemma-4-([a-z0-9-]+?)(?:-it)?(?:-(?:OptiQ|qat))?(?:-(?:4|8)bit)?$/i, (_, sz) => `Gemma 4 ${sz.toUpperCase()}`)
    .replace(/-FullTable$/, " FT");
}

export function formatPresetLabel(preset) {
  if (!preset || preset === "auto") return "Auto";
  if (preset === "all") return "Resident";
  if (preset === "24gb_mac") return "24 GB Mac";
  if (preset === "32gb_5090") return "32 GB";
  return preset.toUpperCase();
}

export function swapTone(sysMem) {
  if (!sysMem) return "neutral";
  const swapMb = (sysMem.swap_used_bytes || 0) / MIB;
  const total = sysMem.total_bytes || 0;
  const usedRatio = total > 0 ? (sysMem.used_bytes || 0) / total : 0;
  const pressure = sysMem.pressure || "normal";

  if (pressure === "critical") return "danger";
  if (usedRatio >= 0.90 && swapMb >= 256) return "danger";
  if (pressure === "warning" && swapMb >= 1024) return "danger";

  if (pressure === "warning") return "warn";
  if (usedRatio >= 0.80 && swapMb >= 256) return "warn";
  return "neutral";
}

export function memoryTone(sysMem) {
  if (!sysMem || !sysMem.total_bytes) return "neutral";
  const usedRatio = (sysMem.used_bytes || 0) / sysMem.total_bytes;
  const pressure = sysMem.pressure || "normal";
  const sTone = swapTone(sysMem);
  if (pressure === "critical" || sTone === "danger" || usedRatio >= 0.92) return "danger";
  if (pressure === "warning" || sTone === "warn" || usedRatio >= 0.82) return "warn";
  return "ok";
}

/**
 * Assess live fit of a model (estimated RAM in GB) against current Mac RAM headroom.
 * Uses server `switch_available_bytes` (free/reclaimable + currently loaded MLX model)
 * so switching models accurately reflects memory freed during unload-before-load.
 */
export function assessRamFit(modelRamGb, { systemMemory, switchAvailableBytes, mlxActiveBytes = 0, hardwareFit = null } = {}) {
  const est = Number(modelRamGb);
  if (!Number.isFinite(est) || est <= 0) {
    return { level: "unknown", label: "Unknown", tone: "neutral", headroomGb: null, marginGb: null, warning: null };
  }

  let availBytes = Number(switchAvailableBytes);
  if (!Number.isFinite(availBytes) || availBytes <= 0) {
    if (systemMemory && systemMemory.total_bytes > 0) {
      const baseAvail = Number(systemMemory.available_bytes) || 0;
      availBytes = Math.min(systemMemory.total_bytes, baseAvail + Math.max(0, Number(mlxActiveBytes) || 0));
    }
  }

  if (!Number.isFinite(availBytes) || availBytes <= 0) {
    const map = {
      ideal: { level: "comfortable", label: "Fits", tone: "ok", warning: null },
      fits: { level: "comfortable", label: "Fits", tone: "ok", warning: null },
      tight: { level: "tight", label: "Tight", tone: "warn", warning: "Tight RAM budget." },
      too_large: { level: "swap_risk", label: "Swap risk", tone: "danger", warning: "Exceeds recommended RAM." },
    };
    const fallback = map[hardwareFit] || { level: "unknown", label: "Check RAM", tone: "neutral", warning: null };
    return { ...fallback, headroomGb: null, marginGb: null };
  }

  const headroomGb = bytesToGB(availBytes);
  const marginGb = headroomGb - est;

  if (marginGb < 1.0 || hardwareFit === "too_large") {
    return {
      level: "swap_risk",
      label: "Swap risk",
      tone: "danger",
      headroomGb,
      marginGb,
      warning: `Needs ${fmtGB(est)} RAM (${fmtGB(headroomGb)} available after unload). Likely to swap.`,
    };
  }

  if (marginGb < 3.0) {
    return {
      level: "tight",
      label: "Tight fit",
      tone: "warn",
      headroomGb,
      marginGb,
      warning: `Needs ${fmtGB(est)} RAM (~${fmtGB(Math.max(0, marginGb))} margin after unload).`,
    };
  }

  return {
    level: "comfortable",
    label: "Fits",
    tone: "ok",
    headroomGb,
    marginGb,
    warning: null,
  };
}

export function buildUsageRecord(reply) {
  if (!reply) return null;
  const now = typeof performance !== "undefined" ? performance.now() : 0;
  const { started, first, last, usage } = reply;
  const record = {};
  if (Number.isFinite(started) && Number.isFinite(first) && first !== null) {
    record.ttft_ms = Math.max(0, Math.round(first - started));
  }
  if (Number.isFinite(started) && now >= started) {
    record.total_ms = Math.max(0, Math.round(now - started));
  }
  if (Number.isSafeInteger(usage?.completion_tokens) && usage.completion_tokens >= 0) {
    record.completion_tokens = usage.completion_tokens;
    const interval = first !== null && Number.isFinite(last) ? (last - first) / 1000 : 0;
    if (first !== null && interval >= 0.1 && usage.completion_tokens > 1) {
      record.tps = Number(((usage.completion_tokens - 1) / interval).toFixed(1));
    }
  }
  if (Number.isSafeInteger(usage?.prompt_tokens) && usage.prompt_tokens >= 0) {
    record.prompt_tokens = usage.prompt_tokens;
    const cached = usage.prompt_tokens_details?.cached_tokens ?? usage.cached_tokens;
    if (Number.isSafeInteger(cached) && cached > 0 && cached <= usage.prompt_tokens) {
      record.cached_tokens = cached;
    }
  }
  return Object.keys(record).length ? record : null;
}

function fmtCompactTokens(count) {
  if (!Number.isSafeInteger(count) || count < 0) return "";
  if (count >= 1000) return `${(count / 1000).toFixed(1)}K`;
  return count.toLocaleString();
}

export function formatUsageLine(input, { contextLength = null } = {}) {
  if (!input) return "";
  if (typeof input === "string") return input;
  const rec = "started" in input ? buildUsageRecord(input) : input;
  if (!rec || typeof rec !== "object") return "";

  const parts = [];
  if (Number.isSafeInteger(rec.prompt_tokens) && rec.prompt_tokens >= 0) {
    const cached = rec.cached_tokens ?? rec.prompt_tokens_details?.cached_tokens;
    const ctxCap = Number.isSafeInteger(contextLength) && contextLength > 0
      ? contextLength
      : (Number.isSafeInteger(rec.context_length) && rec.context_length > 0 ? rec.context_length : null);
    const promptPart = ctxCap
      ? `${fmtCompactTokens(rec.prompt_tokens)} / ${fmtContext(ctxCap)} prompt`
      : `${rec.prompt_tokens.toLocaleString()} prompt`;
    if (Number.isSafeInteger(cached) && cached > 0 && cached <= rec.prompt_tokens) {
      const pct = Math.round((cached / rec.prompt_tokens) * 100);
      parts.push(`${promptPart} (${cached.toLocaleString()} cached · ${pct}%)`);
    } else {
      parts.push(promptPart);
    }
  }
  if (Number.isSafeInteger(rec.completion_tokens) && rec.completion_tokens >= 0) {
    parts.push(`${rec.completion_tokens.toLocaleString()} output tokens`);
  }
  if (Number.isFinite(rec.tps) && rec.tps > 0) {
    parts.push(`${rec.tps.toFixed(1)} tok/s`);
  }
  if (Number.isFinite(rec.ttft_ms)) {
    parts.push(`${(rec.ttft_ms / 1000).toFixed(2)}s TTFT`);
  }
  if (Number.isFinite(rec.total_ms)) {
    parts.push(`${(rec.total_ms / 1000).toFixed(1)}s`);
  }
  return parts.join(" · ");
}

/**
 * Format conversation turns into clean standalone Markdown for 1-tap export.
 */
export function exportConversationMarkdown(turns, { title = "", modelId = "" } = {}) {
  const heading = String(title || "").trim() || "Chat export";
  const lines = [`# ${heading}`];
  if (modelId) lines.push("", `Model: ${modelId}`);
  for (const turn of turns || []) {
    if (!turn || typeof turn !== "object") continue;
    lines.push("", "## You", "");
    if (Array.isArray(turn.attachments) && turn.attachments.length) {
      const names = turn.attachments.map((a) => a?.name || a?.kind || "attachment").join(", ");
      lines.push(`Attachments: ${names}`, "");
    }
    if (turn.prompt) lines.push(String(turn.prompt));
    if (turn.answer) {
      lines.push("", "## Assistant", "", String(turn.answer));
    }
  }
  return `${lines.join("\n").trimEnd()}\n`;
}
