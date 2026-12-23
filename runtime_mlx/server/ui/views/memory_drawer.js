import { h } from "../lib/dom.js";
import {
  bytesToGB,
  fmtBytes,
  fmtGB,
  fmtPhase,
  isTransitionPhase,
  memoryTone,
  shortModelName,
  swapTone,
} from "../lib/format.js";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  KeyValueGrid,
  MeterBar,
  Section,
  createDrawer,
} from "../primitives/index.js";

function pressureBadge(sysMem) {
  const level = sysMem?.pressure || "unknown";
  if (level === "critical") return Badge({ label: "Critical pressure", tone: "danger" });
  if (level === "warning") return Badge({ label: "Memory pressure", tone: "warn" });
  if (level === "normal") return Badge({ label: "Normal", tone: "ok" });
  return Badge({ label: "Unknown", tone: "neutral" });
}

export function createMemoryDrawer({ onUnload, onOpenModels, onRefresh, onClose }) {
  const drawer = createDrawer({ id: "memory-drawer", title: "System Memory", onClose });

  function render(state) {
    if (!drawer.isOpen()) return;
    const { status, isStreaming, actionInFlight } = state;
    const sysMem = status?.system_memory;
    const mlx = status?.memory;
    const gpuCache = status?.gpu_expert_cache;
    const canManage = Boolean(status?.management_enabled);
    const phase = status?.phase;
    const isLoaded = phase === "ready";
    const transitioning = isTransitionPhase(phase) || actionInFlight;

    const nodes = [];

    if (!sysMem || !sysMem.total_bytes) {
      nodes.push(
        EmptyState({
          iconName: "memory",
          title: "Memory telemetry unavailable",
          body: "Connect to a lamq6 server to inspect entire-system RAM, swap, and MLX usage.",
          action: Button({ label: "Refresh", iconName: "refresh", onClick: onRefresh }),
        }),
      );
      drawer.body.replaceChildren(...nodes);
      return;
    }

    const mTone = memoryTone(sysMem);
    const sTone = swapTone(sysMem);
    const swapUsed = sysMem.swap_used_bytes || 0;
    const swapTotal = sysMem.swap_total_bytes || 0;

    if (mTone === "danger" || mTone === "warn") {
      const unloadAction = isLoaded && canManage
        ? Button({
          label: "Unload Model",
          iconName: "eject",
          variant: "danger",
          size: "sm",
          disabled: transitioning || isStreaming || Boolean(status?.busy),
          onClick: onUnload,
        })
        : null;
      nodes.push(
        Card({
          title: mTone === "danger" ? "High memory pressure" : "Memory usage elevated",
          subtitle: mTone === "danger"
            ? "macOS is under heavy memory pressure. Unload the model or switch to a smaller split to avoid slow disk swapping."
            : "Unified memory headroom is getting tight. Watch available RAM before switching to a larger model.",
          tone: mTone === "danger" ? "danger" : "warn",
          action: unloadAction,
        }),
      );
    }

    const totalBytes = sysMem.total_bytes;
    const usedBytes = sysMem.used_bytes || 0;
    const availableBytes = sysMem.available_bytes || 0;
    const switchHeadroomBytes = Math.min(
      totalBytes,
      availableBytes + (mlx?.active_bytes || 0) + (mlx?.cache_bytes || 0),
    );

    nodes.push(
      Section({
        title: "Entire Mac Memory",
        action: pressureBadge(sysMem),
        children: [
          Card({
            children: [
              MeterBar({
                label: "Physical RAM",
                valueText: `${fmtBytes(usedBytes)} / ${fmtBytes(totalBytes)}`,
                max: totalBytes,
                showLegend: true,
                segments: [
                  { value: sysMem.app_bytes || 0, tone: "app", label: "App", text: fmtBytes(sysMem.app_bytes || 0) },
                  { value: sysMem.wired_bytes || 0, tone: "wired", label: "Wired", text: fmtBytes(sysMem.wired_bytes || 0) },
                  { value: sysMem.compressed_bytes || 0, tone: "compressed", label: "Compressed", text: fmtBytes(sysMem.compressed_bytes || 0) },
                ],
              }),
              KeyValueGrid([
                { label: "Available now", value: fmtBytes(availableBytes) },
                { label: "Free pages", value: fmtBytes(sysMem.free_bytes || 0) },
                { label: "Cached files", value: fmtBytes(sysMem.cached_files_bytes || 0) },
                {
                  label: "Headroom after unload",
                  value: fmtBytes(switchHeadroomBytes),
                },
              ]),
            ],
          }),
        ],
      }),
    );

    const swapMax = Math.max(swapTotal, swapUsed, 1024 ** 3);
    nodes.push(
      Section({
        title: "macOS Swap",
        action: Badge({
          label: swapUsed > 0 ? fmtBytes(swapUsed) : "0 MB",
          tone: sTone === "neutral" ? (swapUsed > 0 ? "neutral" : "ok") : sTone,
        }),
        children: [
          Card({
            children: [
              MeterBar({
                label: "Swap used",
                valueText: swapTotal > 0 ? `${fmtBytes(swapUsed)} / ${fmtBytes(swapTotal)}` : fmtBytes(swapUsed),
                max: swapMax,
                segments: [
                  { value: swapUsed, tone: sTone === "danger" ? "danger" : sTone === "warn" ? "warn" : "swap" },
                ],
                note: swapUsed === 0
                  ? "No swap in use. Model fits cleanly in unified RAM."
                  : sTone === "neutral"
                    ? `Free swap: ${fmtBytes(sysMem.swap_free_bytes || 0)}. Memory pressure is normal; macOS keeps idle swap pages on disk until needed.`
                    : `Free swap: ${fmtBytes(sysMem.swap_free_bytes || 0)}. Keep swap near zero for steady tok/s.`,
              }),
            ],
          }),
        ],
      }),
    );

    if (mlx) {
      const wsDenom = mlx.recommended_working_set_bytes > 0 ? mlx.recommended_working_set_bytes : totalBytes;
      const mlxRatio = wsDenom > 0 ? (mlx.active_bytes || 0) / wsDenom : 0;
      const mlxTone = mlxRatio >= 0.95 ? "danger" : mlxRatio >= 0.8 ? "warn" : "accent";
      const modelTitle = isLoaded
        ? shortModelName(status?.model_id, status?.model)
        : fmtPhase(phase, status?.download);

      const mlxChildren = [
        MeterBar({
          label: "MLX active vs working set",
          valueText: `${fmtBytes(mlx.active_bytes || 0)} / ${fmtBytes(wsDenom)}`,
          max: wsDenom,
          segments: [{ value: mlx.active_bytes || 0, tone: mlxTone }],
        }),
        KeyValueGrid([
          { label: "MLX active", value: fmtBytes(mlx.active_bytes || 0) },
          { label: "MLX peak", value: fmtBytes(mlx.peak_bytes || 0) },
          { label: "Metal cache", value: fmtBytes(mlx.cache_bytes || 0) },
          { label: "Recommended limit", value: fmtBytes(wsDenom) },
        ]),
      ];

      if (gpuCache && gpuCache.budget_mb > 0) {
        const budgetBytes = gpuCache.budget_mb * 1024 * 1024;
        const hitPct = Number.isFinite(gpuCache.hit_rate) ? `${Math.round(gpuCache.hit_rate * 100)}% hit rate` : "";
        mlxChildren.push(
          MeterBar({
            label: "GPU expert cache",
            valueText: `${fmtBytes(gpuCache.allocated_bytes || 0)} / ${fmtGB(gpuCache.budget_mb / 1024)}`,
            max: budgetBytes,
            segments: [{ value: gpuCache.allocated_bytes || 0, tone: "ok" }],
            note: hitPct,
          }),
        );
      }

      if (isLoaded && canManage) {
        mlxChildren.push(
          h(
            "div",
            { className: "action-row action-row--between" },
            h(
              "span",
              { className: "muted-note" },
              `Unloading frees ~${fmtGB(bytesToGB((mlx.active_bytes || 0) + (mlx.cache_bytes || 0)))} unified RAM immediately.`,
            ),
            Button({
              label: "Unload Model",
              iconName: "eject",
              variant: "danger",
              size: "sm",
              disabled: transitioning || isStreaming || Boolean(status?.busy),
              onClick: onUnload,
            }),
          ),
        );
      }

      nodes.push(
        Section({
          title: "MLX Engine",
          action: Badge({ label: modelTitle, tone: isLoaded ? "accent" : "neutral" }),
          children: [Card({ children: mlxChildren })],
        }),
      );
    }

    drawer.body.replaceChildren(...nodes);
    drawer.footer.replaceChildren(
      Button({ label: "Refresh", iconName: "refresh", variant: "secondary", size: "sm", onClick: onRefresh }),
      Button({ label: "Switch Model", iconName: "models", variant: "primary", size: "sm", onClick: onOpenModels }),
    );
  }

  return { ...drawer, render };
}
