import AppKit
import LookAtMyQuantCore
import SwiftUI

struct ModelsTab: View {
    @ObservedObject var serverManager: ServerManager

    private let contextOptions = [32_768, 65_536, 131_072, 262_144]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Qwen4-35B-A3B Checkpoints")
                            .font(.headline)
                        Text("Hardware: \(serverManager.hardware.summaryLabel)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Choose Local Folder…") { chooseLocalModelFolder() }
                    Button {
                        serverManager.refreshOfflineCacheAndDownloads()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .help("Rescan local Hugging Face cache")
                }

                // Custom local model indicator if active model is not a catalog tier
                if ModelCatalog.tier(matching: serverManager.config.model) == nil {
                    HStack {
                        Image(systemName: "folder.fill")
                            .foregroundStyle(.tint)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Custom Model Active")
                                .font(.caption.weight(.semibold))
                            Text(serverManager.config.model)
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .padding(10)
                    .background(.tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }

                VStack(spacing: 8) {
                    ForEach(ModelCatalog.allTiers) { tier in
                        tierRow(tier)
                    }
                }

                Divider()

                // Inference & Precision Presets
                VStack(alignment: .leading, spacing: 12) {
                    Text("Inference Presets")
                        .font(.headline)

                    // FullTable toggle with 41 GB warning
                    VStack(alignment: .leading, spacing: 4) {
                        Toggle("Use FullTable BF16 N-Gram Edition (--full-table)", isOn: Binding(
                            get: { serverManager.config.fullTable },
                            set: { enabled in
                                serverManager.config.fullTable = enabled
                                if let currentTier = ModelCatalog.tier(matching: serverManager.config.model) {
                                    serverManager.config.model = currentTier.effectiveRepoId(fullTable: enabled)
                                }
                                serverManager.saveConfig()
                            }
                        ))
                        Text("Requires an extra ~41 GB of disk space for the shared BF16 n-gram table (same runtime RAM, slightly better factual recall).")
                            .font(.caption)
                            .foregroundStyle(serverManager.config.fullTable ? .orange : .secondary)
                    }

                    HStack(spacing: 18) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Reasoning Effort")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Picker("", selection: Binding(
                                get: { serverManager.config.reasoningEffort },
                                set: { value in
                                    serverManager.config.reasoningEffort = value
                                    serverManager.saveConfig()
                                }
                            )) {
                                Text("Off").tag("off")
                                Text("Low").tag("low")
                                Text("Medium").tag("medium")
                                Text("High").tag("high")
                                Text("XHigh").tag("xhigh")
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("KV Cache Precision")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Picker("", selection: Binding(
                                get: { serverManager.config.globalKv },
                                set: { value in
                                    serverManager.config.globalKv = value
                                    serverManager.saveConfig()
                                }
                            )) {
                                Text("Q8 Default").tag("q8_0")
                                Text("Q4 Compact").tag("q4_0")
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                        }
                    }

                    HStack(spacing: 18) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Context Window")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Picker("", selection: Binding(
                                get: { serverManager.config.context },
                                set: { value in
                                    serverManager.config.context = value
                                    serverManager.saveConfig()
                                }
                            )) {
                                ForEach(contextOptions, id: \.self) { ctx in
                                    Text(Formatting.contextLength(ctx)).tag(ctx)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                        }

                        if ModelCatalog.tier(matching: serverManager.config.model)?.kind == .split {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Split Router Mode")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                Picker("", selection: Binding(
                                    get: { serverManager.config.routerMode ?? "balanced" },
                                    set: { value in
                                        serverManager.config.routerMode = value
                                        serverManager.saveConfig()
                                    }
                                )) {
                                    Text("Stock").tag("stock")
                                    Text("Balanced").tag("balanced")
                                    Text("Fast").tag("fast")
                                }
                                .labelsHidden()
                                .pickerStyle(.segmented)
                            }
                        }
                    }

                    if serverManager.uiState.isRunningOrTransitioning {
                        HStack {
                            Text("Restart the server to apply updated model or KV presets.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("Restart Server") {
                                Task { await serverManager.restartServer() }
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                    }
                }
            }
            .padding(20)
        }
    }

    private func tierRow(_ tier: ModelTier) -> some View {
        let fit = serverManager.recommendation.fit(for: tier)
        let isActive = serverManager.config.model == tier.repoId || serverManager.config.model == tier.fullTableRepoId
        let dlStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded
        let diskGB = tier.diskGB(fullTable: serverManager.config.fullTable)

        return HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(tier.displayName)
                        .font(.subheadline.weight(.semibold))
                    FitBadgeView(fit: fit)
                    switch dlStatus {
                    case .downloaded(let bytes), .localFolder(let bytes):
                        MetricChipView(text: "Downloaded · \(Formatting.bytes(bytes))", tint: .green)
                    case .notDownloaded:
                        MetricChipView(text: "Not Downloaded", tint: .secondary)
                    }
                }
                Text("\(Formatting.gigabytes(tier.ramGB, decimals: 2)) RAM · \(Formatting.gigabytes(diskGB, decimals: 2)) disk · \(tier.tagline)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer()
            if isActive {
                Label("Selected", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.green)
            } else {
                Button("Use") {
                    let repo = tier.effectiveRepoId(fullTable: serverManager.config.fullTable)
                    Task {
                        await serverManager.switchModel(
                            to: repo,
                            routerMode: tier.recommendedRouterMode(for: serverManager.hardware)
                        )
                    }
                }
                .controlSize(.small)
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(isActive ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06))
        )
    }

    private func chooseLocalModelFolder() {
        let panel = NSOpenPanel()
        panel.title = "Choose Local Model Directory"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            Task { await serverManager.switchModel(to: url.path) }
        }
    }
}
