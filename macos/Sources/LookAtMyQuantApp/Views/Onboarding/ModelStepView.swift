import LookAtMyQuantCore
import SwiftUI

struct ModelStepView: View {
    @ObservedObject var serverManager: ServerManager
    @Binding var selectedTier: ModelTier
    @Binding var useSwiftOverlay: Bool

    var body: some View {
        let activeRec = serverManager.recommendation(swiftOverlay: useSwiftOverlay)

        Form {
            Section {
                Picker("Model Variant", selection: Binding(
                    get: { useSwiftOverlay },
                    set: { enabled in
                        useSwiftOverlay = enabled
                        if enabled && !selectedTier.supportsSwiftOverlay {
                            selectedTier = serverManager.swiftRecommendation.primaryTier
                        }
                    }
                )) {
                    Text("Stock").tag(false)
                    Text("Swift (BF16 Attention)").tag(true)
                }
                .pickerStyle(.segmented)
            } header: {
                Text("Variant")
            } footer: {
                if useSwiftOverlay {
                    Text("Adds 2.56 GB BF16 attention weights from ukisai/Swift-Qwen4-35B-A3B (+~1.5 GB RAM). Whole checkpoints only.")
                } else {
                    Text("Standard quantised LookAtMyQuant checkpoints. Supports whole and disk-streaming split models.")
                }
            }

            Section {
                ForEach(ModelCatalog.allTiers) { tier in
                    let isDisabledForSwift = useSwiftOverlay && !tier.supportsSwiftOverlay
                    let isSelected = selectedTier.repoId == tier.repoId
                    let isPrimary = !isDisabledForSwift
                        && activeRec.primaryTier.repoId == tier.repoId
                        && activeRec.fit(for: tier) == .ideal
                    let fit = activeRec.fit(for: tier)
                    let baseStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded
                    let swiftStatus = serverManager.swiftOverlayStatuses[tier.repoId] ?? .notDownloaded

                    Button {
                        selectedTier = tier
                        if !tier.supportsSwiftOverlay {
                            useSwiftOverlay = false
                        }
                    } label: {
                        HStack(alignment: .center, spacing: 10) {
                            Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)

                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 8) {
                                    Text(tier.displayName(swiftOverlay: useSwiftOverlay))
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

                                Text(specLine(for: tier, baseStatus: baseStatus, swiftStatus: swiftStatus))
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
            } header: {
                Text(serverManager.hardware.summaryLabel)
            }
        }
        .formStyle(.grouped)
    }

    private func specLine(
        for tier: ModelTier,
        baseStatus: LocalDownloadStatus,
        swiftStatus: LocalDownloadStatus
    ) -> String {
        if useSwiftOverlay && !tier.supportsSwiftOverlay {
            return "Requires whole checkpoint (18.6 GB, 14.0 GB, or 11.8 GB)"
        }
        let ram = "\(Formatting.gigabytes(tier.ramGB(swiftOverlay: useSwiftOverlay))) RAM"
        let diskGB = tier.diskGB(fullTable: false, swiftOverlay: useSwiftOverlay)
        let disk: String
        if useSwiftOverlay {
            if baseStatus.isAvailableLocally && swiftStatus.isAvailableLocally {
                disk = "Downloaded"
            } else if baseStatus.isAvailableLocally {
                disk = serverManager.hasReusableSwiftOverlay
                    ? "Base cached · local Swift weights"
                    : "Base cached · +\(Formatting.gigabytes(ModelCatalog.swiftOverlayDiskGB)) Swift"
            } else {
                disk = "\(Formatting.gigabytes(diskGB)) download"
            }
        } else if baseStatus.isAvailableLocally {
            disk = "Downloaded"
        } else {
            disk = "\(Formatting.gigabytes(diskGB)) download"
        }
        return "\(ram) · \(disk)"
    }
}
