import AppKit
import LookAtMyQuantCore
import SwiftUI

struct StorageTab: View {
    @ObservedObject var serverManager: ServerManager

    private var promptCacheEnabled: Bool {
        serverManager.config.promptCacheDir != nil
    }

    private var isReusingExistingExternalCache: Bool {
        guard let hfHome = serverManager.config.hfHome,
              let extRoot = VolumeInspector.externalVolumeRoot(for: hfHome)
        else {
            return false
        }
        let existing = VolumeInspector.existingHuggingFaceHome(
            onVolume: URL(fileURLWithPath: extRoot.mountRoot, isDirectory: true)
        )
        return existing == URL(fileURLWithPath: hfHome).resolvingSymlinksInPath().standardizedFileURL.path
    }

    var body: some View {
        Form {
            Section {
                if serverManager.externalVolumes.isEmpty {
                    Text("No external drives mounted.")
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(serverManager.externalVolumes) { volume in
                        HStack(spacing: 10) {
                            Image(systemName: "externaldrive.fill")
                                .foregroundStyle(.secondary)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(volume.name)
                                Text("\(Formatting.bytes(volume.availableBytes)) free")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button("Models") {
                                serverManager.config.hfHome = volume.resolvedHuggingFacePath()
                                serverManager.saveConfig()
                            }
                            .controlSize(.small)
                            Button("Cache") {
                                serverManager.config.promptCacheDir = volume.suggestedPromptCachePath
                                serverManager.saveConfig()
                            }
                            .controlSize(.small)
                        }
                    }
                }
            } header: {
                HStack {
                    Text("External Drives")
                    Spacer()
                    Button("Refresh") {
                        serverManager.refreshVolumes()
                    }
                    .controlSize(.small)
                }
            }

            Section("Model Weights") {
                LabeledContent("Folder") {
                    HStack(spacing: 8) {
                        VStack(alignment: .trailing, spacing: 2) {
                            Text(serverManager.config.hfHome ?? "~/.cache/huggingface")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            if isReusingExistingExternalCache {
                                Text("Using existing cache")
                                    .font(.caption)
                                    .foregroundStyle(.green)
                            }
                        }
                        Button("Choose…") {
                            chooseDirectory(title: "Choose Model Cache Folder") { path in
                                serverManager.config.hfHome = path
                                serverManager.saveConfig()
                            }
                        }
                        .controlSize(.small)
                        if serverManager.config.hfHome != nil {
                            Button("Default") {
                                serverManager.config.hfHome = nil
                                serverManager.saveConfig()
                            }
                            .controlSize(.small)
                        }
                    }
                }
            }

            Section {
                Toggle("Disk Prompt Cache", isOn: Binding(
                    get: { promptCacheEnabled },
                    set: { enabled in
                        if enabled {
                            if let extVol = serverManager.externalVolumes.first(where: { !$0.isLikelyBackupVolume && !$0.isReadOnly }) {
                                serverManager.config.promptCacheDir = extVol.suggestedPromptCachePath
                                serverManager.saveConfig()
                            } else {
                                // Require explicit user folder selection rather than silently defaulting to internal SSD.
                                chooseDirectory(title: "Choose Prompt Cache Folder") { path in
                                    serverManager.config.promptCacheDir = path
                                    serverManager.saveConfig()
                                }
                            }
                        } else {
                            serverManager.config.promptCacheDir = nil
                            serverManager.saveConfig()
                        }
                    }
                ))

                if let cacheDir = serverManager.config.promptCacheDir {
                    LabeledContent("Folder") {
                        HStack(spacing: 8) {
                            Text(cacheDir)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Button("Change…") {
                                chooseDirectory(title: "Choose Prompt Cache Folder") { path in
                                    serverManager.config.promptCacheDir = path
                                    serverManager.saveConfig()
                                }
                            }
                            .controlSize(.small)
                        }
                    }

                    LabeledContent("Limit") {
                        HStack(spacing: 8) {
                            Slider(
                                value: Binding(
                                    get: { serverManager.config.promptCacheGb },
                                    set: { value in
                                        serverManager.config.promptCacheGb = value.rounded()
                                        serverManager.saveConfig()
                                    }
                                ),
                                in: 5...50,
                                step: 1
                            )
                            .frame(width: 140)
                            Text(Formatting.gigabytes(serverManager.config.promptCacheGb, decimals: 0))
                                .font(.caption.monospacedDigit())
                                .frame(width: 44, alignment: .trailing)
                        }
                    }

                    let live = serverManager.serverStatus?.promptCache
                    let usedBytes = live?.usedBytes ?? serverManager.offlinePromptCacheStats.usedBytes

                    LabeledContent("Usage") {
                        HStack(spacing: 8) {
                            Text(Formatting.bytes(usedBytes))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Button("Clear") {
                                Task { await serverManager.clearPromptCache() }
                            }
                            .controlSize(.small)
                            .disabled(serverManager.isActionInFlight || usedBytes == 0)
                        }
                    }
                }
            } header: {
                Text("Prompt Cache")
            } footer: {
                Text("Off by default. External SSD recommended.")
            }

            Section {
                Toggle("Require external drive on launch", isOn: Binding(
                    get: { serverManager.config.requireExternalVolume },
                    set: { value in
                        serverManager.config.requireExternalVolume = value
                        serverManager.saveConfig()
                    }
                ))

                if let warning = serverManager.storageGuard.userMessage {
                    Label(warning, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
            } footer: {
                Text("Blocks launch if the external drive is disconnected.")
            }
        }
        .formStyle(.grouped)
    }

    private func chooseDirectory(title: String, onSelect: (String) -> Void) {
        let panel = NSOpenPanel()
        panel.title = title
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            onSelect(url.path)
        }
    }
}
