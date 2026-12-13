import AppKit
import LookAtMyQuantCore
import SwiftUI

struct StorageStepView: View {
    @ObservedObject var serverManager: ServerManager
    let selectedTier: ModelTier
    let useSwiftOverlay: Bool
    @Binding var storageChoice: OnboardingStorageChoice
    @Binding var externalHFHomePath: String?
    @Binding var confirmedInternalSSD: Bool
    @Binding var enablePromptCache: Bool
    @Binding var promptCacheGB: Double
    @Binding var requireExternalVolume: Bool

    private var requiredDiskGB: Double {
        selectedTier.diskGB(fullTable: false, swiftOverlay: useSwiftOverlay)
    }

    private func existingCachePath(for volume: StorageVolume) -> String? {
        VolumeInspector.existingHuggingFaceHome(
            onVolume: URL(fileURLWithPath: volume.mountPath, isDirectory: true)
        )
    }

    var body: some View {
        Form {
            Section {
                ForEach(serverManager.externalVolumes) { volume in
                    volumeRow(
                        choice: .external(volume),
                        name: volume.name,
                        systemImage: "externaldrive.fill",
                        freeBytes: volume.availableBytes,
                        warning: externalWarning(for: volume),
                        disabled: volume.isReadOnly
                    )
                }

                if let internalVol = serverManager.internalVolume {
                    volumeRow(
                        choice: .internalSSD,
                        name: internalVol.name,
                        systemImage: "internaldrive",
                        freeBytes: internalVol.availableBytes,
                        warning: internalVol.availableGB < requiredDiskGB + 5.0 ? "Low free space" : nil,
                        disabled: false
                    )
                } else {
                    volumeRow(
                        choice: .internalSSD,
                        name: "Internal SSD",
                        systemImage: "internaldrive",
                        freeBytes: nil,
                        warning: nil,
                        disabled: false
                    )
                }

                if case .internalSSD = storageChoice {
                    Toggle(
                        "Store ~\(Formatting.gigabytes(requiredDiskGB, decimals: 0)) model on internal SSD",
                        isOn: $confirmedInternalSSD
                    )
                }

                if case .external(let volume) = storageChoice {
                    let activePath = externalHFHomePath ?? volume.resolvedHuggingFacePath()
                    let reusingExisting = existingCachePath(for: volume) == activePath
                        || FileManager.default.fileExists(atPath: URL(fileURLWithPath: activePath).appendingPathComponent("hub").path)

                    LabeledContent("Model Cache") {
                        HStack(spacing: 8) {
                            VStack(alignment: .trailing, spacing: 2) {
                                Text(activePath)
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                if reusingExisting {
                                    Text("Using existing cache")
                                        .font(.caption)
                                        .foregroundStyle(.green)
                                }
                            }
                            Button("Choose…") {
                                chooseDirectory(
                                    title: "Choose Model Cache Folder",
                                    initialDirectory: URL(fileURLWithPath: volume.mountPath, isDirectory: true)
                                ) { path in
                                    externalHFHomePath = path
                                }
                            }
                            .controlSize(.small)
                        }
                    }

                    Toggle("Require external drive on launch", isOn: $requireExternalVolume)
                }
            } header: {
                HStack {
                    Text("Model Storage")
                    Spacer()
                    Button("Refresh") {
                        serverManager.refreshVolumes()
                    }
                    .controlSize(.small)
                }
            } footer: {
                if case .internalSSD = storageChoice {
                    Text("An external SSD avoids using internal storage for large model weights.")
                }
            }

            Section {
                Toggle("Disk Prompt Cache", isOn: $enablePromptCache)

                if enablePromptCache {
                    Picker("Cache Limit", selection: $promptCacheGB) {
                        Text("10 GB").tag(10.0)
                        Text("20 GB").tag(20.0)
                        Text("30 GB").tag(30.0)
                        Text("50 GB").tag(50.0)
                    }
                }
            } header: {
                Text("Prompt Cache")
            } footer: {
                if enablePromptCache, case .internalSSD = storageChoice {
                    Text("Disk prompt caching on the internal SSD increases disk wear.")
                        .foregroundStyle(.orange)
                } else {
                    Text("Off by default. External SSD recommended.")
                }
            }
        }
        .formStyle(.grouped)
        .onChange(of: storageChoice) { _, newChoice in
            switch newChoice {
            case .external(let vol):
                externalHFHomePath = vol.resolvedHuggingFacePath()
                requireExternalVolume = true
            case .internalSSD:
                externalHFHomePath = nil
                requireExternalVolume = false
            }
        }
    }

    private func externalWarning(for volume: StorageVolume) -> String? {
        if volume.isReadOnly {
            return "Read-only"
        }
        if volume.isLikelyBackupVolume {
            return "Backup volume"
        }
        if volume.availableGB < requiredDiskGB + 5.0 {
            return "Low free space"
        }
        return nil
    }

    private func volumeRow(
        choice: OnboardingStorageChoice,
        name: String,
        systemImage: String,
        freeBytes: Int64?,
        warning: String?,
        disabled: Bool
    ) -> some View {
        let isSelected = storageChoice == choice
        return Button {
            guard !disabled else { return }
            storageChoice = choice
        } label: {
            HStack(spacing: 10) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)

                Image(systemName: systemImage)
                    .foregroundStyle(.secondary)
                    .frame(width: 18)

                VStack(alignment: .leading, spacing: 2) {
                    Text(name)
                        .foregroundStyle(disabled ? .secondary : .primary)
                    if let warning {
                        Text(warning)
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                Spacer()

                if let freeBytes {
                    Text("\(Formatting.bytes(freeBytes)) free")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .contentShape(Rectangle())
            .padding(.vertical, 2)
        }
        .buttonStyle(.plain)
        .disabled(disabled)
    }

    private func chooseDirectory(
        title: String,
        initialDirectory: URL?,
        onSelect: (String) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.title = title
        panel.directoryURL = initialDirectory
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            onSelect(url.path)
        }
    }
}
