import AppKit
import LookAtMyQuantCore
import SwiftUI

struct ModelsTab: View {
    @ObservedObject var serverManager: ServerManager

    private let contextOptions = [32_768, 65_536, 131_072, 262_144]

    var body: some View {
        Form {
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
                        Text("Restart to apply changes.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Restart Server") {
                            Task { await serverManager.restartServer() }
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
        let isSelected = ModelCatalog.tier(matching: serverManager.config.model)?.repoId == tier.repoId
        let isPrimary = serverManager.recommendation.primaryTier.repoId == tier.repoId
        let fit = serverManager.recommendation.fit(for: tier)
        let status = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded
        let diskGB = tier.diskGB(fullTable: serverManager.config.fullTable)

        return Button {
            let repo = tier.effectiveRepoId(fullTable: serverManager.config.fullTable)
            serverManager.config.model = repo
            serverManager.config.routerMode = tier.recommendedRouterMode(for: serverManager.hardware)
            serverManager.saveConfig()
        } label: {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(tier.displayName)
                            .font(.body.weight(isSelected ? .medium : .regular))
                            .foregroundStyle(.primary)

                        if isPrimary {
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

                    Text(detailLine(ramGB: tier.ramGB, diskGB: diskGB, status: status))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                Spacer()
            }
            .contentShape(Rectangle())
            .padding(.vertical, 2)
        }
        .buttonStyle(.plain)
    }

    private func detailLine(ramGB: Double, diskGB: Double, status: LocalDownloadStatus) -> String {
        let ram = "\(Formatting.gigabytes(ramGB)) RAM"
        let disk = Formatting.gigabytes(diskGB)
        if status.isAvailableLocally {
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
            serverManager.saveConfig()
        }
    }
}
