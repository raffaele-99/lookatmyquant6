import AppKit
import LookAtMyQuantCore
import SwiftUI

struct StorageTab: View {
    @ObservedObject var serverManager: ServerManager

    private var promptCacheEnabled: Bool {
        serverManager.config.promptCacheDir != nil
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // External drives quick bar
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Mounted External Drives")
                            .font(.headline)
                        Spacer()
                        Button {
                            serverManager.refreshVolumes()
                        } label: {
                            Label("Refresh", systemImage: "arrow.clockwise")
                        }
                        .controlSize(.small)
                    }

                    if serverManager.externalVolumes.isEmpty {
                        Text("No writable external drives mounted under /Volumes/.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    } else {
                        ForEach(serverManager.externalVolumes) { volume in
                            HStack(spacing: 10) {
                                Image(systemName: "externaldrive.fill")
                                    .foregroundStyle(volume.isLikelyBackupVolume ? .secondary : Color.accentColor)
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(volume.name)
                                        .font(.subheadline.weight(.semibold))
                                    Text("\(Formatting.bytes(volume.availableBytes)) free / \(Formatting.bytes(volume.totalBytes))")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button("Use for Models") {
                                    serverManager.config.hfHome = volume.suggestedHuggingFacePath
                                    serverManager.saveConfig()
                                }
                                .controlSize(.small)
                                Button("Use for Prompt Cache") {
                                    serverManager.config.promptCacheDir = volume.suggestedPromptCachePath
                                    serverManager.saveConfig()
                                }
                                .controlSize(.small)
                            }
                            .padding(10)
                            .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                    }
                }

                Divider()

                // HF_HOME
                VStack(alignment: .leading, spacing: 6) {
                    Text("Model Downloads (HF_HOME)")
                        .font(.headline)
                    HStack {
                        Text(serverManager.config.hfHome ?? "~/.cache/huggingface (Internal SSD default)")
                            .font(.caption.monospaced())
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button("Choose…") { chooseDirectory(title: "Choose Hugging Face Cache Folder") { path in
                            serverManager.config.hfHome = path
                            serverManager.saveConfig()
                        } }
                        if serverManager.config.hfHome != nil {
                            Button("Default") {
                                serverManager.config.hfHome = nil
                                serverManager.saveConfig()
                            }
                        }
                    }
                }

                Divider()

                // Disk Prompt Cache
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Toggle("Enable Disk Prompt Cache (--prompt-cache-dir)", isOn: Binding(
                            get: { promptCacheEnabled },
                            set: { enabled in
                                if enabled {
                                    if let extVol = serverManager.externalVolumes.first(where: { !$0.isLikelyBackupVolume }) {
                                        serverManager.config.promptCacheDir = extVol.suggestedPromptCachePath
                                        serverManager.saveConfig()
                                    } else {
                                        // Force explicit user folder selection rather than silently defaulting to internal SSD.
                                        chooseDirectory(title: "Choose Disk Prompt Cache Folder (External SSD Recommended)") { path in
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
                        .font(.headline)
                    }

                    Text("Off by default to prevent wear on the internal SSD. Best enabled on a Thunderbolt or USB-C external NVMe drive.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    if let cacheDir = serverManager.config.promptCacheDir {
                        HStack {
                            Text(cacheDir)
                                .font(.caption.monospaced())
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer()
                            Button("Change…") {
                                chooseDirectory(title: "Choose Disk Prompt Cache Folder") { path in
                                    serverManager.config.promptCacheDir = path
                                    serverManager.saveConfig()
                                }
                            }
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("Cache Budget")
                                    .font(.caption.weight(.semibold))
                                Spacer()
                                Text(Formatting.gigabytes(serverManager.config.promptCacheGb, decimals: 0))
                                    .font(.caption.monospacedDigit())
                            }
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
                        }

                        let live = serverManager.serverStatus?.promptCache
                        let usedBytes = live?.usedBytes ?? serverManager.offlinePromptCacheStats.usedBytes
                        let snapshots = live?.snapshotCount ?? serverManager.offlinePromptCacheStats.snapshotCount

                        HStack {
                            Text("Used: \(Formatting.bytes(usedBytes)) (\(snapshots) snapshot\(snapshots == 1 ? "" : "s"))")
                                .font(.caption.monospacedDigit())
                            Spacer()
                            Button("Clear Prompt Cache") {
                                Task { await serverManager.clearPromptCache() }
                            }
                            .buttonStyle(.bordered)
                        }
                    }
                }

                Divider()

                // Unplugged External Drive Guard
                VStack(alignment: .leading, spacing: 6) {
                    Toggle("Protect internal SSD if external drive is unplugged", isOn: Binding(
                        get: { serverManager.config.requireExternalVolume },
                        set: { value in
                            serverManager.config.requireExternalVolume = value
                            serverManager.saveConfig()
                        }
                    ))
                    .font(.subheadline.weight(.semibold))

                    Text("Blocks server startup when configured storage paths are not on a currently mounted external volume under /Volumes/.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    if let warning = serverManager.storageGuard.userMessage {
                        Label(warning, systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    } else if serverManager.config.requireExternalVolume {
                        Label("External volume guard active and verified.", systemImage: "checkmark.shield.fill")
                            .font(.caption)
                            .foregroundStyle(.green)
                    }
                }
            }
            .padding(20)
        }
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
