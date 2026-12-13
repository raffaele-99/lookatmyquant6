import AppKit
import LookAtMyQuantCore
import SwiftUI

struct ModelsTab: View {
    @ObservedObject var serverManager: ServerManager

    private let contextOptions = [32_768, 65_536, 131_072, 262_144]

    private var isCustomLocalOverlay: Bool {
        ModelCatalog.tier(matching: serverManager.config.model) == nil
            && ModelCatalog.isLocalOverlayDirectory(serverManager.config.model)
    }

    var body: some View {
        Form {
            Section {
                Picker("Model Variant", selection: Binding(
                    get: { serverManager.config.swiftOverlay },
                    set: { enabled in
                        serverManager.config.swiftOverlay = enabled
                        if enabled,
                           let currentTier = ModelCatalog.tier(matching: serverManager.config.model),
                           !currentTier.supportsSwiftOverlay
                        {
                            let recTier = serverManager.swiftRecommendation.primaryTier
                            serverManager.config.model = recTier.effectiveRepoId(fullTable: serverManager.config.fullTable)
                            serverManager.config.routerMode = nil
                        }
                        serverManager.saveConfig()
                    }
                )) {
                    Text("Stock").tag(false)
                    Text("Swift (BF16 Attention)").tag(true)
                }
                .pickerStyle(.segmented)
                .disabled(isCustomLocalOverlay)
            } header: {
                Text("Variant")
            } footer: {
                if isCustomLocalOverlay {
                    Text("Selected local folder already includes a Swift BF16 attention overlay.")
                } else if serverManager.config.swiftOverlay {
                    Text("Adds 2.56 GB BF16 attention weights from ukisai/Swift-Qwen4-35B-A3B (+~1.5 GB RAM). Whole checkpoints only.")
                } else {
                    Text("Standard quantised LookAtMyQuant checkpoints. Supports whole and disk-streaming split models.")
                }
            }

            Section {
                if ModelCatalog.tier(matching: serverManager.config.model) == nil {
                    LabeledContent("Custom") {
                        Text(serverManager.config.model)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }

                ForEach(ModelCatalog.allTiers) { tier in
                    tierRow(tier)
                }
            } header: {
                HStack {
                    Text("Model")
                    Spacer()
                    Button("Local Folder…") { chooseLocalModelFolder() }
                        .controlSize(.small)
                    Button {
                        serverManager.refreshOfflineCacheAndDownloads()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .controlSize(.small)
                    .help("Rescan local cache")
                }
            }

            Section {
                Toggle("FullTable n-gram table", isOn: Binding(
                    get: { serverManager.config.fullTable },
                    set: { enabled in
                        serverManager.config.fullTable = enabled
                        if let currentTier = ModelCatalog.tier(matching: serverManager.config.model) {
                            serverManager.config.model = currentTier.effectiveRepoId(fullTable: enabled)
                        }
                        serverManager.saveConfig()
                    }
                ))

                Picker("Reasoning Effort", selection: Binding(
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

                Picker("KV Cache", selection: Binding(
                    get: { serverManager.config.globalKv },
                    set: { value in
                        serverManager.config.globalKv = value
                        serverManager.saveConfig()
                    }
                )) {
                    Text("Q8").tag("q8_0")
                    Text("Q4").tag("q4_0")
                }

                Picker("Context Length", selection: Binding(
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

                if ModelCatalog.tier(matching: serverManager.config.model)?.kind == .split {
                    Picker("Split Router", selection: Binding(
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
                }

                if serverManager.uiState.isRunningOrTransitioning {
                    HStack {
                        Text("Reload model to apply changes.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Reload Model") {
                            Task { await serverManager.reloadModel() }
                        }
                        .controlSize(.small)
                    }
                }
            } header: {
                Text("Options")
            } footer: {
                Text("FullTable adds ~41 GB of disk space.")
            }
        }
        .formStyle(.grouped)
    }

    private func tierRow(_ tier: ModelTier) -> some View {
        let useSwift = serverManager.config.swiftOverlay
        let isDisabledForSwift = useSwift && !tier.supportsSwiftOverlay
        let isSelected = ModelCatalog.tier(matching: serverManager.config.model)?.repoId == tier.repoId
        let activeRec = serverManager.recommendation(swiftOverlay: useSwift)
        let isPrimary = !isDisabledForSwift
            && activeRec.primaryTier.repoId == tier.repoId
            && activeRec.fit(for: tier) == .ideal
        let fit = activeRec.fit(for: tier)
        let baseStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded
        let swiftStatus = serverManager.swiftOverlayStatuses[tier.repoId] ?? .notDownloaded
        let ramGB = tier.ramGB(swiftOverlay: useSwift)
        let diskGB = tier.diskGB(fullTable: serverManager.config.fullTable, swiftOverlay: useSwift)

        return Button {
            let repo = tier.effectiveRepoId(fullTable: serverManager.config.fullTable)
            serverManager.config.model = repo
            serverManager.config.routerMode = tier.recommendedRouterMode(for: serverManager.hardware)
            if !tier.supportsSwiftOverlay {
                serverManager.config.swiftOverlay = false
            }
            serverManager.saveConfig()
        } label: {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(tier.displayName(swiftOverlay: useSwift))
                            .font(.body.weight(isSelected ? .medium : .regular))
                            .foregroundStyle(isDisabledForSwift ? .secondary : .primary)

                        if isDisabledForSwift {
                            Text("Stock only")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else if isPrimary {
                            Text("Recommended")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(Color.accentColor)
                        } else if fit == .tight {
                            Text("Tight")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        } else if fit == .tooLarge {
                            Text("Too large")
                                .font(.caption)
                                .foregroundStyle(.red)
                        }
                    }

                    Text(detailLine(
                        tier: tier,
                        useSwift: useSwift,
                        ramGB: ramGB,
                        diskGB: diskGB,
                        baseStatus: baseStatus,
                        swiftStatus: swiftStatus
                    ))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                Spacer()
            }
            .contentShape(Rectangle())
            .padding(.vertical, 2)
        }
        .buttonStyle(.plain)
        .disabled(isDisabledForSwift)
    }

    private func detailLine(
        tier: ModelTier,
        useSwift: Bool,
        ramGB: Double,
        diskGB: Double,
        baseStatus: LocalDownloadStatus,
        swiftStatus: LocalDownloadStatus
    ) -> String {
        if useSwift && !tier.supportsSwiftOverlay {
            return "Requires whole checkpoint (18.6 GB, 14.0 GB, or 11.8 GB)"
        }
        let ram = "\(Formatting.gigabytes(ramGB)) RAM"
        let disk = Formatting.gigabytes(diskGB)
        if useSwift {
            if baseStatus.isAvailableLocally && swiftStatus.isAvailableLocally {
                return "\(ram) · \(disk) · Downloaded"
            }
            if baseStatus.isAvailableLocally {
                let extra = serverManager.hasReusableSwiftOverlay
                    ? "Local Swift weights"
                    : "+\(Formatting.gigabytes(ModelCatalog.swiftOverlayDiskGB)) Swift"
                return "\(ram) · Base cached · \(extra)"
            }
            return "\(ram) · \(disk)"
        }
        if baseStatus.isAvailableLocally {
            return "\(ram) · \(disk) · Downloaded"
        }
        return "\(ram) · \(disk)"
    }

    private func chooseLocalModelFolder() {
        let panel = NSOpenPanel()
        panel.title = "Choose Local Model Folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            serverManager.config.model = url.path
            if ModelCatalog.isLocalOverlayDirectory(url.path) {
                serverManager.config.swiftOverlay = false
            }
            serverManager.saveConfig()
        }
    }
}
