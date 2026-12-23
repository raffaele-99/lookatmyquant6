import { h } from "../lib/dom.js";
import {
  assessRamFit,
  fmtBytes,
  fmtContext,
  fmtGB,
  fmtPhase,
  fmtTps,
  formatPresetLabel,
  isTransitionPhase,
  memoryTone,
  shortModelName,
} from "../lib/format.js";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  MeterBar,
  Section,
  SegmentedTabs,
  createDrawer,
} from "../primitives/index.js";

export function createModelsDrawer({
  confirmDialog,
  onLoadModel,
  onUnloadModel,
  onRefreshCatalog,
  onOpenMemory,
  onClose,
}) {
  const drawer = createDrawer({ id: "models-drawer", title: "Models", onClose });
  let filter = "auto";
  const selectedPresets = new Map();
  const selectedSwift = new Map();

  function effectiveRamFor(model, { presetVal = null, useSwift = false } = {}) {
    if (model.available_presets?.length) {
      const chosen = presetVal || "auto";
      const targetPreset = chosen === "auto" ? (model.recommended_preset || "24gb_mac") : chosen;
      const mapped = model.preset_memory_gb?.[targetPreset];
      if (Number.isFinite(mapped) && mapped > 0) return mapped;
    }
    if (model.supports_swift && useSwift && Number.isFinite(model.swift_ram_gb)) {
      return model.swift_ram_gb;
    }
    return model.estimated_ram_gb || model.resident_ram_gb || 0;
  }

  function renderActiveCard(state) {
    const { status, isStreaming, actionInFlight } = state;
    const phase = status?.phase;
    const canManage = Boolean(status?.management_enabled);
    const transitioning = isTransitionPhase(phase) || actionInFlight;

    if (isTransitionPhase(phase)) {
      const target = status?.target_model ? shortModelName(status.target_model) : shortModelName(status?.model_id, status?.model);
      const dl = status?.download;
      const children = [];
      if (dl?.active) {
        const total = dl.total_bytes || 0;
        const completed = dl.completed_bytes || 0;
        children.push(
          MeterBar({
            label: fmtPhase(phase, dl),
            valueText: total > 0 ? `${fmtBytes(completed)} / ${fmtBytes(total)}` : fmtBytes(completed),
            max: total > 0 ? total : Math.max(completed, 1),
            segments: [{ value: completed, tone: "accent" }],
            note: dl.current_file || "",
          }),
        );
      } else {
        children.push(h("p", { className: "muted-note" }, "Preparing model weights in unified memory…"));
      }
      return Card({
        title: target || "Transitioning model",
        subtitle: fmtPhase(phase, dl),
        action: Badge({ label: fmtPhase(phase, dl), tone: "warn", dot: true, dotPulse: true }),
        tone: "warn",
        children,
      });
    }

    if (phase === "ready") {
      const badges = [];
      if (status.context_length) badges.push(Badge({ label: `${fmtContext(status.context_length)} ctx` }));
      if (status.kv_mode) badges.push(Badge({ label: status.kv_mode.toUpperCase() }));
      if (status.preset) badges.push(Badge({ label: formatPresetLabel(status.preset) }));
      if (status.swift_overlay) badges.push(Badge({ label: "Swift BF16", tone: "accent" }));
      const tps = fmtTps(status.last_generation_tps);
      if (tps) badges.push(Badge({ label: tps, tone: "ok" }));
      if (status.memory?.active_bytes > 0) {
        badges.push(Badge({ label: `${fmtBytes(status.memory.active_bytes)} MLX` }));
      }

      const unloadBtn = canManage
        ? Button({
          label: "Unload Model",
          iconName: "eject",
          variant: "danger",
          size: "sm",
          disabled: transitioning || isStreaming || Boolean(status.busy),
          onClick: onUnloadModel,
        })
        : null;

      return Card({
        title: shortModelName(status.model_id, status.model),
        subtitle: status.busy ? "Generation in progress — wait or stop reply before switching." : "Loaded and ready for chat.",
        active: true,
        action: unloadBtn,
        children: [h("div", { className: "badge-row" }, badges)],
      });
    }

    if (phase === "error") {
      return Card({
        title: "Model failed to load",
        subtitle: status?.error || "Choose a downloaded model below to recover.",
        tone: "danger",
        action: Badge({ label: "Error", tone: "danger" }),
      });
    }

    const avail = status?.system_memory?.available_bytes;
    return EmptyState({
      iconName: "models",
      title: "No model loaded",
      body: avail
        ? `Unified RAM is free (${fmtBytes(avail)} available). Choose a downloaded model below to load.`
        : "Choose a downloaded model below to load.",
    });
  }

  function renderModelCard(model, state) {
    const { catalog, status, isStreaming, actionInFlight } = state;
    const sysMem = catalog?.system_memory || status?.system_memory;
    const canManage = Boolean(status?.management_enabled);
    const transitioning = isTransitionPhase(status?.phase) || actionInFlight;
    const isLoaded = status?.phase === "ready";
    const statusPresetValid = Boolean(
      model.active && status?.preset && model.available_presets?.includes(status.preset),
    );
    const presetVal = model.available_presets?.length
      ? (selectedPresets.get(model.id) || (statusPresetValid ? status.preset : "auto"))
      : null;
    const useSwift = model.supports_swift
      ? (selectedSwift.has(model.id) ? selectedSwift.get(model.id) : Boolean(model.active && status?.swift_overlay))
      : false;
    const estRamGb = effectiveRamFor(model, { presetVal, useSwift });

    const fit = assessRamFit(estRamGb, {
      systemMemory: sysMem,
      switchAvailableBytes: catalog?.switch_available_bytes,
      mlxActiveBytes: catalog?.mlx_active_bytes ?? status?.memory?.active_bytes ?? 0,
      hardwareFit: model.hardware_fit,
    });

    const effectivePreset = presetVal
      ? (presetVal === "auto" ? (model.recommended_preset || null) : presetVal)
      : null;
    const samePreset = !presetVal ||
      (status?.preset == null ? presetVal === "auto" : effectivePreset === status.preset);
    const isSameActive = Boolean(model.active) &&
      (!model.supports_swift || useSwift === Boolean(status?.swift_overlay)) &&
      samePreset;

    const needsDownload = !model.downloaded || (useSwift && !model.swift_overlay_ready);

    const badges = [];
    if (model.active) badges.push(Badge({ label: "Active", tone: "accent", dot: true }));
    if (model.recommended) badges.push(Badge({ label: "Recommended", tone: "ok" }));
    badges.push(Badge({ label: fit.label, tone: fit.tone, title: fit.warning || undefined }));
    if (model.downloaded) {
      badges.push(Badge({ label: model.source === "local" ? "Local folder" : "Downloaded", tone: "ok" }));
    } else {
      badges.push(Badge({ label: `Download ${fmtGB(model.estimated_disk_gb)}`, iconName: "download" }));
    }

    const metaParts = [
      h("span", null, `Est. RAM: ${fmtGB(estRamGb)}`),
      h(
        "span",
        null,
        model.downloaded && model.disk_bytes > 0
          ? `On disk: ${fmtBytes(model.disk_bytes)}`
          : `Disk: ${fmtGB(model.estimated_disk_gb)}`,
      ),
    ];
    if (model.is_split) metaParts.push(h("span", null, "Disk-streaming split"));
    if (model.swift_overlay_ready) metaParts.push(h("span", null, "Swift overlay cached"));

    const optionControls = [];
    if (model.available_presets?.length) {
      const select = h(
        "select",
        {
          className: "field__control",
          "aria-label": `Residency preset for ${model.short_name}`,
          disabled: transitioning,
          onChange: (e) => {
            selectedPresets.set(model.id, e.target.value);
            render(state);
          },
        },
        model.available_presets.map((p) =>
          h("option", { value: p, selected: p === presetVal }, formatPresetLabel(p)),
        ),
      );
      select.value = presetVal;
      optionControls.push(h("label", { className: "model-inline-select" }, "Residency", select));
    } else if (model.supports_swift) {
      const chk = h("input", {
        type: "checkbox",
        className: "field__checkbox",
        checked: useSwift,
        disabled: transitioning,
        onChange: (e) => {
          selectedSwift.set(model.id, Boolean(e.target.checked));
          render(state);
        },
      });
      optionControls.push(h("label", { className: "model-inline-select" }, chk, "Swift BF16"));
    }

    let actionLabel = "Load";
    let actionVariant = "primary";
    if (isSameActive) {
      actionLabel = "Active";
      actionVariant = "secondary";
    } else if (needsDownload) {
      actionLabel = "Download & Load";
      actionVariant = "secondary";
    } else if (isLoaded) {
      actionLabel = "Switch";
      actionVariant = fit.level === "swap_risk" ? "danger" : "primary";
    } else if (fit.level === "swap_risk") {
      actionVariant = "danger";
    }

    const actionBtn = Button({
      label: actionLabel,
      variant: actionVariant,
      size: "sm",
      disabled: !canManage || isSameActive || transitioning || isStreaming || Boolean(status?.busy),
      onClick: async () => {
        const warnings = [];
        if (fit.warning) warnings.push(fit.warning);
        if (needsDownload) {
          const dlDesc = !model.downloaded
            ? `This checkpoint is not cached locally and will download ~${fmtGB(model.estimated_disk_gb)} from Hugging Face.`
            : "Swift BF16 attention weights (~2.6 GB) will be downloaded and linked.";
          warnings.push(dlDesc);
        }

        if (warnings.length) {
          const ok = await confirmDialog.confirm({
            title: fit.level === "swap_risk" ? "Swap Risk — Load Model?" : `Load ${model.short_name}?`,
            body: warnings.join("\n\n"),
            confirmLabel: needsDownload ? "Download & Load" : "Load Anyway",
            tone: fit.level === "swap_risk" ? "danger" : "primary",
          });
          if (!ok) return;
        }

        const payload = {
          model: model.load_ref || model.id,
          allow_download: needsDownload,
        };
        if (model.supports_swift) payload.swift = useSwift;
        if (presetVal) payload.preset = presetVal === "auto" ? null : presetVal;
        onLoadModel(payload, model.display_name || model.short_name);
      },
    });

    const cardChildren = [
      h("div", { className: "badge-row" }, badges),
      h("div", { className: "model-meta" }, metaParts),
    ];
    if (fit.level === "swap_risk" && fit.warning) {
      cardChildren.push(h("p", { className: "field__error" }, fit.warning));
    }
    cardChildren.push(
      h("div", { className: "model-controls" }, h("div", { className: "action-row" }, optionControls), actionBtn),
    );

    return Card({
      title: model.display_name || model.short_name || model.id,
      subtitle: model.summary || "",
      active: Boolean(model.active),
      children: cardChildren,
    });
  }

  function render(state) {
    if (!drawer.isOpen()) return;
    const { catalog, catalogLoading, catalogError, status } = state;
    const nodes = [];

    nodes.push(Section({ title: "Active Model", children: [renderActiveCard(state)] }));

    const sysMem = catalog?.system_memory || status?.system_memory;
    if (sysMem?.total_bytes > 0) {
      const availForSwitch = catalog?.switch_available_bytes ??
        Math.min(sysMem.total_bytes, (sysMem.available_bytes || 0) + (status?.memory?.active_bytes || 0) + (status?.memory?.cache_bytes || 0));
      const mTone = memoryTone(sysMem);
      nodes.push(
        Card({
          tone: mTone === "danger" ? "danger" : mTone === "warn" ? "warn" : null,
          children: [
            h(
              "div",
              { className: "action-row action-row--between" },
              h(
                "span",
                { className: "muted-note tabular" },
                `Headroom after unload: ${fmtBytes(availForSwitch)} · Swap: ${fmtBytes(sysMem.swap_used_bytes || 0)}`,
              ),
              Button({ label: "Memory", iconName: "memory", variant: "ghost", size: "sm", onClick: onOpenMemory }),
            ),
          ],
        }),
      );
    }

    if (catalogLoading && !catalog) {
      nodes.push(h("p", { className: "muted-note" }, "Loading local model catalog…"));
    } else if (catalogError) {
      nodes.push(
        Card({
          title: "Could not load model catalog",
          subtitle: catalogError,
          tone: "danger",
          action: Button({ label: "Retry", iconName: "refresh", size: "sm", onClick: onRefreshCatalog }),
        }),
      );
    } else if (catalog?.models) {
      const models = catalog.models;
      const downloaded = models.filter((m) => m.downloaded);
      const notDownloaded = models.filter((m) => !m.downloaded);

      const effectiveFilter = filter === "auto"
        ? (downloaded.length > 0 ? "downloaded" : "all")
        : filter;

      nodes.push(
        SegmentedTabs({
          ariaLabel: "Model availability filter",
          active: effectiveFilter,
          options: [
            { value: "downloaded", label: `Downloaded (${downloaded.length})` },
            { value: "catalog", label: `Catalog (${notDownloaded.length})` },
            { value: "all", label: `All (${models.length})` },
          ],
          onChange: (next) => {
            filter = next;
            render(state);
          },
        }),
      );

      if (!status?.management_enabled) {
        nodes.push(
          Card({
            title: "Read-only mode",
            subtitle: "Model switching is restricted to loopback and Tailscale Serve connections.",
            tone: "warn",
          }),
        );
      }

      const visible = effectiveFilter === "downloaded"
        ? downloaded
        : effectiveFilter === "catalog"
          ? notDownloaded
          : models;

      if (!visible.length) {
        nodes.push(
          EmptyState({
            iconName: "models",
            title: effectiveFilter === "downloaded" ? "No downloaded models found" : "No catalog models",
            body: effectiveFilter === "downloaded"
              ? "Switch to the Catalog tab to download a model, or run `lamq6 serve` with your checkpoint."
              : "All catalog editions are already cached locally.",
            action: effectiveFilter === "downloaded"
              ? Button({
                label: "Browse Catalog",
                variant: "primary",
                size: "sm",
                onClick: () => {
                  filter = "catalog";
                  render(state);
                },
              })
              : null,
          }),
        );
      } else {
        const families = [
          { key: "local", label: "Local Checkpoints", items: visible.filter((m) => m.source === "local") },
          { key: "qwen4", label: "Qwen4-35B-A3B", items: visible.filter((m) => m.source !== "local" && m.family === "qwen4") },
          { key: "mistral5", label: "Mistral 5 Nano (95B)", items: visible.filter((m) => m.source !== "local" && m.family === "mistral5") },
          { key: "other", label: "Other", items: visible.filter((m) => m.source !== "local" && m.family !== "qwen4" && m.family !== "mistral5") },
        ];
        for (const group of families) {
          if (!group.items.length) continue;
          nodes.push(
            Section({
              title: group.label,
              children: group.items.map((m) => renderModelCard(m, state)),
            }),
          );
        }
      }
    }

    drawer.body.replaceChildren(...nodes);
    drawer.footer.replaceChildren(
      Button({ label: "Rescan Disk", iconName: "refresh", variant: "secondary", size: "sm", onClick: onRefreshCatalog }),
    );
  }

  return { ...drawer, render };
}
