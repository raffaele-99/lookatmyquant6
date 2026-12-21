import LookAtMyQuantCore
import SwiftUI

struct ModelStepView: View {
    @ObservedObject var serverManager: ServerManager
    @Binding var selectedTier: ModelTier
    @Binding var useSwiftOverlay: Bool
    @Binding var selectedPreset: String?

    private var selectedFamily: ModelFamily {
        selectedTier.family
    }

    var body: some View {
        Form {
            Section {
                Picker("Model Family", selection: Binding(
                    get: { selectedFamily },
                    set: { newFamily in
                        switch newFamily {
                        case .qwen4:
                            if selectedTier.family != .qwen4 {
                                selectedTier = serverManager.recommendation(swiftOverlay: useSwiftOverlay).primaryTier
                            }
                        case .mistral5:
                            if selectedTier.family != .mistral5 {
                                selectedTier = serverManager.mistral5Recommendation.primaryTier
                                useSwiftOverlay = false
                            }
                        }
                    }
                )) {
                    ForEach(ModelFamily.allCases) { family in
                        Text(family.displayName).tag(family)
                    }
                }
                .pickerStyle(.segmented)
            } header: {
                Text("Family")
            }

            if selectedFamily == .qwen4 {
                qwen4Sections
            } else {
                mistral5Sections
            }
        }
        .formStyle(.grouped)
    }

    // MARK: - Qwen4 Sections

    @ViewBuilder
    private var qwen4Sections: some View {
        let activeRec = serverManager.recommendation(swiftOverlay: useSwiftOverlay)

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

                            Text(qwen4SpecLine(for: tier, baseStatus: baseStatus, swiftStatus: swiftStatus))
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

    // MARK: - Mistral 5 Nano Sections

    @ViewBuilder
    private var mistral5Sections: some View {
        let rec = serverManager.mistral5Recommendation
        let autoPreset = selectedTier.recommendedPreset(for: serverManager.hardware) ?? "24gb_mac"
        let autoRam = selectedTier.effectiveRamGB(for: serverManager.hardware, preset: nil)
        let autoLabel = autoPreset == "all" ? "Resident (all)" : autoPreset

        Section {
            ForEach(ModelCatalog.mistral5Tiers) { tier in
                let isSelected = selectedTier.repoId == tier.repoId
                let fit = rec.fit(for: tier)
                let isPrimary = rec.primaryTier.repoId == tier.repoId && fit == .ideal
                let baseStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded

                Button {
                    selectedTier = tier
                    useSwiftOverlay = false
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

                            Text(mistral5SpecLine(for: tier, baseStatus: baseStatus))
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
        } header: {
            Text(serverManager.hardware.summaryLabel)
        }

        Section {
            Picker("Residency", selection: Binding(
                get: { Mistral5Preset.fromConfig(selectedPreset) },
                set: { newPreset in
                    selectedPreset = newPreset.configValue
                }
            )) {
                ForEach(Mistral5Preset.allCases) { preset in
                    Text(preset.label).tag(preset)
                }
            }
        } header: {
            Text("Residency")
        } footer: {
            Text("Auto selects \(autoLabel) (\(Formatting.gigabytes(autoRam)) peak RAM) on this \(serverManager.hardware.memoryRoundedGB) GB Mac. Uses native FP8 KV cache.")
        }
    }

    private func qwen4SpecLine(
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

    private func mistral5SpecLine(
        for tier: ModelTier,
        baseStatus: LocalDownloadStatus
    ) -> String {
        let effectiveRam = tier.effectiveRamGB(for: serverManager.hardware, preset: selectedPreset)
        let presetLabel = tier.effectivePresetLabel(for: serverManager.hardware, preset: selectedPreset) ?? "Resident"
        let ram = "\(Formatting.gigabytes(effectiveRam)) RAM (\(presetLabel))"
        let disk = baseStatus.isAvailableLocally
            ? "Downloaded"
            : "\(Formatting.gigabytes(tier.compactDiskGB)) download"
        return "\(ram) · \(disk)"
    }
}
