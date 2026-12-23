const GIB = 1024 ** 3;
const MIB = 1024 ** 2;
const KIB = 1024;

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
      ideal: { level: "comfortable", label: "Fits well", tone: "ok", warning: null },
      fits: { level: "comfortable", label: "Fits", tone: "ok", warning: null },
      tight: { level: "tight", label: "Tight fit", tone: "warn", warning: "Tight memory budget for this Mac." },
      too_large: { level: "swap_risk", label: "Swap risk", tone: "danger", warning: "Exceeds recommended RAM for this Mac and may trigger heavy swap." },
    };
    const fallback = map[hardwareFit] || { level: "unknown", label: "Check RAM", tone: "neutral", warning: null };
    return { ...fallback, headroomGb: null, marginGb: null };
  }

  const headroomGb = bytesToGB(availBytes);
  const marginGb = headroomGb - est;
  const pressure = systemMemory?.pressure || "normal";
  const totalBytes = systemMemory?.total_bytes || 0;
  const usedRatio = totalBytes > 0 ? (systemMemory?.used_bytes || 0) / totalBytes : 0;
  const swapUsedGb = bytesToGB(systemMemory?.swap_used_bytes || 0);

  if (marginGb < 1.0 || hardwareFit === "too_large") {
    return {
      level: "swap_risk",
      label: "Swap risk",
      tone: "danger",
      headroomGb,
      marginGb,
      warning: `Estimated ${fmtGB(est)} RAM vs ${fmtGB(headroomGb)} available after unload. Loading this model is likely to push macOS into swap.`,
    };
  }

  const activeSwapPressure = pressure === "warning" || pressure === "critical" || (usedRatio >= 0.80 && swapUsedGb >= 0.5);
  if (marginGb < 3.0 || activeSwapPressure) {
    const extra = activeSwapPressure && swapUsedGb >= 0.25 ? ` macOS is under memory pressure with ${fmtGB(swapUsedGb)} swap.` : "";
    return {
      level: "tight",
      label: "Tight fit",
      tone: "warn",
      headroomGb,
      marginGb,
      warning: `Estimated ${fmtGB(est)} RAM leaves ~${fmtGB(Math.max(0, marginGb))} headroom (${fmtGB(headroomGb)} available after unload).${extra}`,
    };
  }

  return {
    level: "comfortable",
    label: "Fits comfortably",
    tone: "ok",
    headroomGb,
    marginGb,
    warning: null,
  };
}

export function formatUsageLine(reply) {
  const parts = [];
  const { started, first, last, usage } = reply;
  if (first !== null) {
    parts.push(`First output in ${((first - started) / 1000).toFixed(2)} s`);
  }
  if (Number.isSafeInteger(usage?.completion_tokens) && usage.completion_tokens >= 0) {
    parts.push(`${usage.completion_tokens.toLocaleString()} output tokens`);
    const interval = (last - first) / 1000;
    if (first !== null && interval >= 0.1 && usage.completion_tokens > 1) {
      const rate = (usage.completion_tokens - 1) / interval;
      parts.push(`About ${rate.toFixed(1)} tok/s observed`);
    }
  }
  if (Number.isSafeInteger(usage?.prompt_tokens) && usage.prompt_tokens >= 0) {
    const cached = usage.prompt_tokens_details?.cached_tokens;
    const count = `${usage.prompt_tokens.toLocaleString()} prompt tokens`;
    parts.push(
      Number.isSafeInteger(cached) && cached > 0 && cached <= usage.prompt_tokens
        ? `${count} (${cached.toLocaleString()} cached)`
        : count,
    );
  }
  parts.push(`${((performance.now() - started) / 1000).toFixed(1)} s total`);
  return parts.join(" · ");
}
