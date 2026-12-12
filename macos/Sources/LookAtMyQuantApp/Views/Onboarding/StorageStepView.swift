import LookAtMyQuantCore
import SwiftUI

struct StorageStepView: View {
    @ObservedObject var serverManager: ServerManager
    let selectedTier: ModelTier
    @Binding var storageTarget: OnboardingStorageTarget
    @Binding var confirmedInternalSSD: Bool
    @Binding var enablePromptCache: Bool
    @Binding var protectExternalDrive: Bool

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Where should checkpoints be stored?")
                            .font(.subheadline.weight(.semibold))
                        Text("Using an external NVMe SSD avoids heavy wear on your Mac's internal drive and leaves room for large caches.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        serverManager.refreshVolumes()
                    } label: {
                        Label("Refresh Drives", systemImage: "arrow.clockwise")
                    }
                    .controlSize(.small)
                }

                // External volumes section
                VStack(alignment: .leading, spacing: 8) {
                    Text("Mounted External Drives (/Volumes)")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)

                    if serverManager.externalVolumes.isEmpty {
                        HStack(spacing: 10) {
                            Image(systemName: "externaldrive")
                                .foregroundStyle(.secondary)
                            Text("No writable external drives detected. Connect a Thunderbolt or USB-C SSD and click Refresh Drives, or choose Internal SSD below.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    } else {
                        ForEach(serverManager.externalVolumes) { volume in
                            externalVolumeRow(volume)
                        }
                    }
                }

                // Internal SSD option
                VStack(alignment: .leading, spacing: 8) {
                    Text("Internal Storage")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)

                    let isInternalSelected = (storageTarget == .internalSSD)
                    Button {
                        storageTarget = .internalSSD
                        protectExternalDrive = false
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: isInternalSelected ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(isInternalSelected ? Color.accentColor : Color.secondary)
                                .font(.title3)
                            Image(systemName: "internaldrive")
                                .font(.title3)
                                .foregroundStyle(.secondary)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(serverManager.internalVolume?.name ?? "Internal SSD")
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.primary)
                                if let internalVol = serverManager.internalVolume {
                                    Text("\(Formatting.bytes(internalVol.availableBytes)) free of \(Formatting.bytes(internalVol.totalBytes)) · ~/.cache/huggingface")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Spacer()
                        }
                        .padding(12)
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(isInternalSelected ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(isInternalSelected ? Color.accentColor : Color.clear, lineWidth: 1.5)
                        )
                    }
                    .buttonStyle(.plain)

                    if isInternalSelected {
                        Toggle(isOn: $confirmedInternalSSD) {
                            Text("I confirm storing the ~\(Formatting.gigabytes(selectedTier.compactDiskGB, decimals: 0)) model checkpoint on my internal SSD.")
                                .font(.caption)
                        }
                        .padding(.leading, 8)
                    }
                }

                Divider()

                // Disk Prompt Cache (OFF by default)
                VStack(alignment: .leading, spacing: 8) {
                    Toggle(isOn: $enablePromptCache) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text("Enable Disk Prompt Cache")
                                    .font(.subheadline.weight(.semibold))
                                MetricChipView(text: "Off by Default", tint: .secondary)
                            }
                            Text("Caches multi-turn KV state to disk for instant follow-up turns. Recommended on an external SSD; off by default to protect internal SSD lifespan.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }

                    if enablePromptCache {
                        switch storageTarget {
                        case .external(let vol):
                            Label("Prompt cache will be stored at \(vol.suggestedPromptCachePath) (20 GB budget).", systemImage: "externaldrive.fill")
                                .font(.caption)
                                .foregroundStyle(.teal)
                        case .internalSSD:
                            Label("Caution: Disk prompt caching writes gigabytes per session. We strongly recommend using an external SSD instead.", systemImage: "exclamationmark.triangle.fill")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }
                    }

                    if case .external(let vol) = storageTarget {
                        Toggle(isOn: $protectExternalDrive) {
                            Text("Protect internal SSD if \"\(vol.name)\" is unplugged")
                                .font(.caption)
                        }
                    }
                }
            }
            .padding(20)
        }
    }

    private func externalVolumeRow(_ volume: StorageVolume) -> some View {
        let isSelected: Bool = {
            if case .external(let chosen) = storageTarget { return chosen.mountPath == volume.mountPath }
            return false
        }()
        let enoughSpace = volume.availableGB >= selectedTier.compactDiskGB + 2.0

        return Button {
            storageTarget = .external(volume)
            protectExternalDrive = true
        } label: {
            HStack(spacing: 10) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                    .font(.title3)
                Image(systemName: "externaldrive.fill")
                    .font(.title3)
                    .foregroundStyle(volume.isLikelyBackupVolume ? .secondary : Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(volume.name)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.primary)
                        if !volume.isLikelyBackupVolume && enoughSpace {
                            MetricChipView(text: "Recommended", tint: .green)
                        }
                        if volume.isLikelyBackupVolume {
                            MetricChipView(text: "Backup Volume", tint: .orange)
                        }
                        if !enoughSpace {
                            MetricChipView(text: "Low Space", tint: .red)
                        }
                    }
                    Text("\(Formatting.bytes(volume.availableBytes)) free of \(Formatting.bytes(volume.totalBytes)) · \(volume.mountPath)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(12)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(isSelected ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(isSelected ? Color.accentColor : Color.clear, lineWidth: 1.5)
            )
        }
        .buttonStyle(.plain)
    }
}
