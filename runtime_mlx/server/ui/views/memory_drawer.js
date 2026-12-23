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
  if (level === "critical") return Badge({ label: "Critical", tone: "danger" });
  if (level === "warning") return Badge({ label: "Warning", tone: "warn" });
  if (level === "normal") return Badge({ label: "Normal", tone: "ok" });
  return Badge({ label: "Unknown", tone: "neutral" });
}

export function createMemoryDrawer({ onUnload, onOpenModels, onRefresh, onClose }) {
  const drawer = createDrawer({ id: "memory-drawer", title: "System Memory", onClose });
  drawer.footer.replaceChildren(
    Button({ label: "Refresh", iconName: "refresh", variant: "secondary", size: "sm", onClick: onRefresh }),
    Button({ label: "Switch Model", iconName: "models", variant: "primary", size: "sm", onClick: onOpenModels }),
  );
  drawer.footer.hidden = true;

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
          action: Button({ label: "Refresh", iconName: "refresh", onClick: onRefresh }),
        }),
      );
      drawer.body.replaceChildren(...nodes);
      drawer.footer.hidden = true;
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
          title: mTone === "danger" ? "High memory pressure" : "Memory headroom low",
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
        title: "Memory",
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
                { label: "Available", value: fmtBytes(availableBytes) },
                { label: "Free", value: fmtBytes(sysMem.free_bytes || 0) },
                { label: "Cached files", value: fmtBytes(sysMem.cached_files_bytes || 0) },
                { label: "After unload", value: fmtBytes(switchHeadroomBytes) },
              ]),
            ],
          }),
        ],
      }),
    );

    const swapMax = Math.max(swapTotal, swapUsed, 1024 ** 3);
    nodes.push(
      Section({
        title: "Swap",
        action: sTone === "danger"
          ? Badge({ label: "Pressure", tone: "danger" })
          : sTone === "warn"
            ? Badge({ label: "Elevated", tone: "warn" })
            : null,
        children: [
          Card({
            children: [
              MeterBar({
                label: "Used",
                valueText: swapTotal > 0 ? `${fmtBytes(swapUsed)} / ${fmtBytes(swapTotal)}` : fmtBytes(swapUsed),
                max: swapMax,
                segments: [
                  { value: swapUsed, tone: sTone === "danger" ? "danger" : sTone === "warn" ? "warn" : "cached" },
                ],
                note: swapUsed > 0 && sysMem.swap_free_bytes > 0 ? `${fmtBytes(sysMem.swap_free_bytes)} free` : "",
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
          label: "Active / Working set",
          valueText: `${fmtBytes(mlx.active_bytes || 0)} / ${fmtBytes(wsDenom)}`,
          max: wsDenom,
          segments: [{ value: mlx.active_bytes || 0, tone: mlxTone }],
        }),
        KeyValueGrid([
          { label: "Active", value: fmtBytes(mlx.active_bytes || 0) },
          { label: "Peak", value: fmtBytes(mlx.peak_bytes || 0) },
          { label: "Metal cache", value: fmtBytes(mlx.cache_bytes || 0) },
          { label: "Working set", value: fmtBytes(wsDenom) },
        ]),
      ];

      if (gpuCache && gpuCache.budget_mb > 0) {
        const budgetBytes = gpuCache.budget_mb * 1024 * 1024;
        const hitPct = Number.isFinite(gpuCache.hit_rate) ? `${Math.round(gpuCache.hit_rate * 100)}% hit` : "";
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
              { className: "muted-note tabular" },
              `Frees ~${fmtGB(bytesToGB((mlx.active_bytes || 0) + (mlx.cache_bytes || 0)))}`,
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
          title: "MLX",
          action: Badge({ label: modelTitle, tone: isLoaded ? "accent" : "neutral" }),
          children: [Card({ children: mlxChildren })],
        }),
      );
    }

    drawer.body.replaceChildren(...nodes);
    drawer.footer.hidden = false;
  }

  return { ...drawer, render };
}
