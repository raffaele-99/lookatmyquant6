import AppKit
import LookAtMyQuantCore
import SwiftUI

struct ModelsTab: View {
    @ObservedObject var serverManager: ServerManager
    @State private var selectedFamily: ModelFamily
    @State private var newProfileName = ""

    private let contextOptions = [32_768, 65_536, 131_072, 262_144]

    init(serverManager: ServerManager) {
        self.serverManager = serverManager
        _selectedFamily = State(initialValue: ModelCatalog.family(for: serverManager.config.model))
    }

    private var isCustomLocalOverlay: Bool {
        selectedFamily == .qwen4
            && ModelCatalog.tier(matching: serverManager.config.model) == nil
            && ModelCatalog.isLocalOverlayDirectory(serverManager.config.model)
    }

    var body: some View {
        Form {
            profilesSection

            Section {
                Picker("Model Family", selection: Binding(
                    get: { selectedFamily },
                    set: { newFamily in
                        selectedFamily = newFamily
                        switchFamily(to: newFamily)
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
                qwen4VariantSection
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

                if selectedFamily == .qwen4 {
                    ForEach(ModelCatalog.allTiers) { tier in
                        qwen4TierRow(tier)
                    }
                } else {
                    ForEach(ModelCatalog.mistral5Tiers) { tier in
                        mistral5TierRow(tier)
                    }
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

            if selectedFamily == .qwen4 {
                qwen4OptionsSection
            } else {
                mistral5OptionsSection
            }
        }
        .formStyle(.grouped)
        .onChange(of: serverManager.config.model) { _, newModel in
            let detected = ModelCatalog.family(for: newModel)
            if selectedFamily != detected {
                selectedFamily = detected
            }
        }
    }

    // MARK: - Saved Profiles

    private var activeProfileId: String? {
        serverManager.serverStatus?.activeProfile ?? serverManager.config.activeProfile
    }

    private var profilesSection: some View {
        Section {
            ForEach(serverManager.config.profiles) { profile in
                let isActive = activeProfileId == profile.id
                HStack(alignment: .center, spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(profile.name)
                                .font(.body.weight(isActive ? .semibold : .regular))
                            if isActive {
                                Text("Active")
                                    .font(.caption2.weight(.medium))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(Color.accentColor.opacity(0.15))
                                    .foregroundStyle(Color.accentColor)
                                    .clipShape(Capsule())
                            }
                        }
                        Text(profile.summaryText)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                    Spacer(minLength: 6)
                    Button("Apply") {
                        Task { await serverManager.applyProfile(profile) }
                    }
                    .controlSize(.small)
                    .disabled(serverManager.isActionInFlight)

                    Button("Update") {
                        serverManager.updateProfileFromCurrent(profile)
                    }
                    .controlSize(.small)
                    .help("Overwrite this profile with the settings below")

                    Button(role: .destructive) {
                        serverManager.deleteProfile(id: profile.id)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                    .help("Delete profile")
                }
            }

            HStack(spacing: 8) {
                TextField("New profile name (e.g. Chat, Coding)", text: $newProfileName)
                    .textFieldStyle(.roundedBorder)
                Button("Save Current") {
                    let trimmed = newProfileName.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty else { return }
                    serverManager.saveCurrentAsProfile(name: trimmed)
                    newProfileName = ""
                }
                .controlSize(.small)
                .disabled(newProfileName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        } header: {
            Text("Profiles")
        } footer: {
            Text("Applying a profile switches model, drafter, residency, reasoning effort, and default sampling, then reloads the server.")
        }
    }

    // MARK: - Qwen4 Sections

    private var qwen4VariantSection: some View {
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
    }

    private var qwen4OptionsSection: some View {
        Section {
            Toggle("FullTable n-gram table", isOn: Binding(
                get: { serverManager.config.fullTable },
                set: { enabled in
                    serverManager.config.fullTable = enabled
                    if let currentTier = ModelCatalog.tier(matching: serverManager.config.model),
                       currentTier.supportsFullTable
                    {
                        serverManager.config.model = currentTier.effectiveRepoId(fullTable: enabled)
                    }
                    serverManager.saveConfig()
                }
            ))

            Picker("Speculative Decoding", selection: Binding(
                get: { serverManager.config.drafter ?? "auto" },
                set: { value in
                    serverManager.config.drafter = (value == "auto") ? nil : value
                    serverManager.saveConfig()
                }
            )) {
                Text("Auto").tag("auto")
                Text("MTP").tag("mtp")
                Text("DFlash2").tag("dflash2")
                Text("Off").tag("none")
            }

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

            reloadBannerIfRunning
        } header: {
            Text("Options")
        } footer: {
            Text("FullTable adds ~41 GB of disk space.")
        }
    }

    // MARK: - Mistral 5 Nano Options

    private var mistral5OptionsSection: some View {
        let activeTier = ModelCatalog.tier(matching: serverManager.config.model) ?? ModelCatalog.nano24
        let autoPreset = activeTier.recommendedPreset(for: serverManager.hardware) ?? "24gb_mac"
        let autoRam = activeTier.effectiveRamGB(for: serverManager.hardware, preset: nil)
        let autoName = autoPreset == "all" ? "Resident (all)" : autoPreset
        let mistralDrafterSelection: String = {
            switch serverManager.config.drafter {
            case nil, "", "auto", "dflash2":
                return "auto"
            case let value?:
                return value
            }
        }()

        return Section {
            Picker("Residency", selection: Binding(
                get: { Mistral5Preset.fromConfig(serverManager.config.preset) },
                set: { newPreset in
                    serverManager.config.preset = newPreset.configValue
                    serverManager.saveConfig()
                }
            )) {
                ForEach(Mistral5Preset.allCases) { preset in
                    Text(preset.label).tag(preset)
                }
            }

            LabeledContent("KV Cache", value: "FP8 (Native)")

            Picker("Speculative Decoding", selection: Binding(
                get: { mistralDrafterSelection },
                set: { value in
                    serverManager.config.drafter = (value == "auto") ? nil : value
                    serverManager.saveConfig()
                }
            )) {
                Text("Auto (MTP)").tag("auto")
                Text("MTP (RTR2)").tag("mtp_rtr2")
                Text("MTP (Stock)").tag("mtp_stock")
                Text("Off").tag("none")
            }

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

            reloadBannerIfRunning
        } header: {
            Text("Options")
        } footer: {
            Text("Auto selects \(autoName) (\(Formatting.gigabytes(autoRam)) peak RAM) on this \(serverManager.hardware.memoryRoundedGB) GB Mac.")
        }
    }

    @ViewBuilder
    private var reloadBannerIfRunning: some View {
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
    }

    // MARK: - Tier Rows

    private func qwen4TierRow(_ tier: ModelTier) -> some View {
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

                    Text(qwen4DetailLine(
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

    private func mistral5TierRow(_ tier: ModelTier) -> some View {
        let isSelected = ModelCatalog.tier(matching: serverManager.config.model)?.repoId == tier.repoId
        let rec = serverManager.mistral5Recommendation
        let fit = rec.fit(for: tier)
        let isPrimary = rec.primaryTier.repoId == tier.repoId && fit == .ideal
        let baseStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded
        let effectiveRam = tier.effectiveRamGB(
            for: serverManager.hardware,
            preset: serverManager.config.preset
        )
        let presetLabel = tier.effectivePresetLabel(
            for: serverManager.hardware,
            preset: serverManager.config.preset
        ) ?? "Resident"
        let disk = Formatting.gigabytes(tier.compactDiskGB)
        let ramText = "\(Formatting.gigabytes(effectiveRam)) RAM (\(presetLabel))"
        let detail = baseStatus.isAvailableLocally ? "\(ramText) · \(disk) · Downloaded" : "\(ramText) · \(disk)"

        return Button {
            serverManager.config.model = tier.repoId
            serverManager.config.fullTable = false
            serverManager.config.swiftOverlay = false
            serverManager.config.routerMode = nil
            if serverManager.config.drafter == "dflash2" {
                serverManager.config.drafter = nil
            }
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

                    Text(detail)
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

    private func qwen4DetailLine(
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

    private func switchFamily(to family: ModelFamily) {
        switch family {
        case .mistral5:
            guard !ModelCatalog.isMistral5Model(serverManager.config.model) else { return }
            let tier = serverManager.mistral5Recommendation.primaryTier
            serverManager.config.model = tier.repoId
            serverManager.config.fullTable = false
            serverManager.config.swiftOverlay = false
            serverManager.config.routerMode = nil
            if serverManager.config.drafter == "dflash2" {
                serverManager.config.drafter = nil
            }
            serverManager.saveConfig()
        case .qwen4:
            guard ModelCatalog.isMistral5Model(serverManager.config.model) else { return }
            let tier = serverManager.recommendation(swiftOverlay: false).primaryTier
            serverManager.config.model = tier.effectiveRepoId(fullTable: serverManager.config.fullTable)
            serverManager.config.routerMode = tier.recommendedRouterMode(for: serverManager.hardware)
            serverManager.saveConfig()
        }
    }

    private func chooseLocalModelFolder() {
        let panel = NSOpenPanel()
        panel.title = "Choose Local Model Folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            serverManager.config.model = url.path
            if ModelCatalog.isMistral5Model(url.path) {
                selectedFamily = .mistral5
                serverManager.config.swiftOverlay = false
                serverManager.config.fullTable = false
                serverManager.config.routerMode = nil
                if serverManager.config.drafter == "dflash2" {
                    serverManager.config.drafter = nil
                }
            } else {
                selectedFamily = .qwen4
                if ModelCatalog.isLocalOverlayDirectory(url.path) {
                    serverManager.config.swiftOverlay = false
                }
            }
            serverManager.saveConfig()
        }
    }
}
