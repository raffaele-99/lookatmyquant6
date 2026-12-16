import LookAtMyQuantCore
import SwiftUI

struct PopoverView: View {
    @ObservedObject var serverManager: ServerManager
    let openSettings: (SettingsTab) -> Void
    let quitApp: () -> Void

    @State private var copiedAPI = false
    @State private var copiedTailscaleURL = false
    @State private var confirmClearCache = false

    private var isCustomLocalOverlay: Bool {
        ModelCatalog.tier(matching: serverManager.config.model) == nil
            && ModelCatalog.isLocalOverlayDirectory(serverManager.config.model)
    }

    private var activeSwiftOverlay: Bool {
        if let status = serverManager.serverStatus {
            return status.swiftOverlay
        }
        if let tier = ModelCatalog.tier(matching: serverManager.config.model) {
            return tier.effectiveSwiftOverlay(serverManager.config.swiftOverlay)
        }
        return serverManager.config.swiftOverlay || isCustomLocalOverlay
    }

    private var activeModelDisplay: String {
        if let statusModel = serverManager.serverStatus?.model,
           let tier = ModelCatalog.tier(matching: statusModel)
        {
            return tier.displayName(swiftOverlay: activeSwiftOverlay)
        }
        if let modelId = serverManager.serverStatus?.modelId, !modelId.isEmpty {
            return ModelCatalog.displayName(for: modelId, swiftOverlay: activeSwiftOverlay)
        }
        return ModelCatalog.displayName(for: serverManager.config.model, swiftOverlay: activeSwiftOverlay)
    }

    private var activeStatsLine: String? {
        guard serverManager.uiState.isReadyOrBusy else { return nil }
        var parts: [String] = []
        if let tps = serverManager.serverStatus?.lastGenerationTps, tps > 0 {
            parts.append(Formatting.tokensPerSecond(tps))
        }
        let ctx = serverManager.serverStatus?.contextLength ?? serverManager.config.context
        parts.append("\(Formatting.contextLength(ctx)) ctx")
        let kv = (serverManager.serverStatus?.kvMode ?? serverManager.config.globalKv).uppercased()
        parts.append(kv == "Q8_0" ? "Q8" : (kv == "Q4_0" ? "Q4" : kv))
        return parts.joined(separator: " · ")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerSection

            if let banner = activeBanner {
                banner
            }

            Divider()

            modelAndControlsSection

            Divider()

            resourcesSection

            Divider()

            quickActionsSection

            Divider()

            footerSection
        }
        .padding(14)
        .frame(width: 324)
        .onAppear {
            serverManager.syncConfigIfChangedExternally()
            Task { await serverManager.refreshTailscaleState() }
        }
        .confirmationDialog(
            "Clear Disk Prompt Cache?",
            isPresented: $confirmClearCache,
            titleVisibility: .visible
        ) {
            Button("Clear Cache", role: .destructive) {
                Task { await serverManager.clearPromptCache() }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Deletes cached prompt snapshots from disk. Models and settings are kept.")
        }
    }

    // MARK: - Header

    private var headerSection: some View {
        HStack(alignment: .center, spacing: 8) {
            Text("LookAtMyQuant-6")
                .font(.headline)
                .lineLimit(1)
            Spacer()
            StatusPillView(state: serverManager.uiState)
        }
    }

    // MARK: - Contextual Banner (only shown when actionable)

    private var activeBanner: AnyView? {
        if case .downloading(let progress, let completed, let total, let file) = serverManager.uiState {
            return AnyView(
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Downloading")
                            .font(.subheadline.weight(.medium))
                        Spacer()
                        if total > 0 {
                            Text("\(Formatting.bytes(completed)) / \(Formatting.bytes(total))")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    if let progress {
                        ProgressView(value: progress)
                            .progressViewStyle(.linear)
                    } else {
                        ProgressView()
                            .progressViewStyle(.linear)
                    }
                    if let file, !file.isEmpty {
                        Text(file)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
            )
        } else if case .driveUnplugged(let volumeName, _) = serverManager.uiState {
            return AnyView(
                HStack(spacing: 8) {
                    Image(systemName: "externaldrive.badge.xmark")
                        .foregroundStyle(.orange)
                    Text("\(volumeName) disconnected")
                        .font(.subheadline)
                        .lineLimit(1)
                    Spacer()
                    Button("Settings…") { openSettings(.storage) }
                        .controlSize(.small)
                }
            )
        } else if case .error(let message) = serverManager.uiState {
            return AnyView(
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    Spacer(minLength: 4)
                    Button("Logs") { openSettings(.logs) }
                        .controlSize(.small)
                }
            )
        } else if serverManager.discoveredExecutable == nil {
            return AnyView(
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.circle.fill")
                        .foregroundStyle(.orange)
                    Text("lamq6 CLI not found")
                        .font(.subheadline)
                    Spacer()
                    Button("Settings…") { openSettings(.general) }
                        .controlSize(.small)
                }
            )
        } else if let notice = serverManager.transientNotice {
            return AnyView(
                Text(notice)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            )
        } else {
            return nil
        }
    }

    // MARK: - Model & Controls

    private var modelAndControlsSection: some View {
        let useSwift = serverManager.config.swiftOverlay
        let activeRec = serverManager.recommendation(swiftOverlay: useSwift)

        return VStack(alignment: .leading, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(alignment: .center, spacing: 6) {
                    Text(activeModelDisplay)
                        .font(.subheadline.weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 6)
                    Menu("Model") {
                        ForEach(ModelCatalog.allTiers) { tier in
                            let isCurrent = ModelCatalog.tier(matching: serverManager.config.model)?.repoId == tier.repoId
                            let isRecommended = activeRec.primaryTier.repoId == tier.repoId
                                && (!useSwift || tier.supportsSwiftOverlay)
                            let suffix: String = {
                                if useSwift && !tier.supportsSwiftOverlay {
                                    return " (Stock)"
                                }
                                return isRecommended ? " (Recommended)" : ""
                            }()
                            let title = "\(tier.shortName)\(suffix)"
                            Button {
                                Task {
                                    let router = tier.recommendedRouterMode(for: serverManager.hardware)
                                    let targetSwift = tier.effectiveSwiftOverlay(useSwift)
                                    await serverManager.switchModel(
                                        to: tier.effectiveRepoId(fullTable: serverManager.config.fullTable),
                                        routerMode: router,
                                        swiftOverlay: targetSwift
                                    )
                                }
                            } label: {
                                if isCurrent {
                                    Label(title, systemImage: "checkmark")
                                } else {
                                    Text(title)
                                }
                            }
                        }
                        Divider()
                        Button("Model Settings…") {
                            openSettings(.models)
                        }
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }

                if let stats = activeStatsLine {
                    Text(stats)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            if !isCustomLocalOverlay {
                Picker("Variant", selection: Binding(
                    get: { serverManager.config.swiftOverlay },
                    set: { enabled in
                        Task { await serverManager.setSwiftOverlay(enabled) }
                    }
                )) {
                    Text("Stock").tag(false)
                    Text("Swift").tag(true)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.small)
                .disabled(serverManager.isActionInFlight)
                .help("Choose Stock quantised weights or Swift BF16 attention overlay (whole checkpoints).")
            }

            HStack(spacing: 8) {
                if serverManager.uiState.isRunningOrTransitioning {
                    Button {
                        Task { await serverManager.unloadModel() }
                    } label: {
                        Text("Unload Model")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(serverManager.isActionInFlight)

                    Button {
                        Task { await serverManager.reloadModel() }
                    } label: {
                        Text("Reload")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(serverManager.isActionInFlight)
                } else {
                    Button {
                        Task { await serverManager.loadModel() }
                    } label: {
                        Text("Load Model")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(serverManager.isActionInFlight || !serverManager.storageGuard.isOK || serverManager.discoveredExecutable == nil)
                }
            }
        }
    }

    // MARK: - Memory & Prompt Cache

    private var resourcesSection: some View {
        let totalMemBytes = serverManager.serverStatus?.memory?.systemTotalBytes
            ?? Int64(serverManager.hardware.physicalMemoryBytes)
        let activeMemBytes = serverManager.serverStatus?.memory?.activeBytes ?? 0
        let memFraction = totalMemBytes > 0
            ? min(1.0, max(0.0, Double(activeMemBytes) / Double(totalMemBytes)))
            : 0.0

        let cacheEnabled = (serverManager.serverStatus?.promptCache?.enabled ?? false)
            || (serverManager.config.promptCacheDir != nil)
        let cacheUsedBytes = serverManager.serverStatus?.promptCache?.usedBytes
            ?? serverManager.offlinePromptCacheStats.usedBytes
        let cacheBudgetGB = serverManager.serverStatus?.promptCache?.budgetGb
            ?? serverManager.config.promptCacheGb
        let cacheBudgetBytes = Int64(max(1.0, cacheBudgetGB) * 1_073_741_824.0)
        let cacheFraction = min(1.0, max(0.0, Double(cacheUsedBytes) / Double(cacheBudgetBytes)))
        let displayedCapacity = AppConfig.normalizedCapacity(serverManager.config.capacity)

        return VStack(alignment: .leading, spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Memory")
                        .font(.subheadline)
                    Spacer()
                    if activeMemBytes > 0 {
                        Text("\(Formatting.bytes(activeMemBytes)) / \(Formatting.bytes(totalMemBytes))")
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Unloaded")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                if activeMemBytes > 0 {
                    ProgressView(value: memFraction)
                        .progressViewStyle(.linear)
                        .tint(memFraction > 0.85 ? .orange : .accentColor)
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text("Prompt Cache")
                        .font(.subheadline)
                    Spacer()
                    if cacheEnabled {
                        Text("\(Formatting.bytes(cacheUsedBytes)) / \(Formatting.gigabytes(cacheBudgetGB, decimals: 0))")
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Button("Clear") {
                            confirmClearCache = true
                        }
                        .controlSize(.mini)
                        .disabled(serverManager.isActionInFlight || cacheUsedBytes == 0)
                    } else {
                        Text("Off")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                if cacheEnabled {
                    ProgressView(value: cacheFraction)
                        .progressViewStyle(.linear)
                        .tint(.secondary)
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Capacity")
                        .font(.subheadline)
                    Spacer()
                    Text("\(displayedCapacity)%")
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(displayedCapacity < AppConfig.maxCapacity ? .orange : .secondary)
                }
                Slider(
                    value: Binding(
                        get: { Double(AppConfig.normalizedCapacity(serverManager.config.capacity)) },
                        set: { newValue in
                            serverManager.updateCapacity(Int(newValue.rounded()), commit: false)
                        }
                    ),
                    in: Double(AppConfig.minCapacity)...Double(AppConfig.maxCapacity),
                    step: Double(AppConfig.capacityStep),
                    onEditingChanged: { editing in
                        serverManager.isEditingCapacity = editing
                        if !editing {
                            serverManager.updateCapacity(serverManager.config.capacity, commit: true)
                        }
                    }
                )
                .controlSize(.small)
                .help("Limit GPU and CPU duty cycle (20%–100%) for quieter background inference without changing output quality.")
            }

            if serverManager.tailscaleState.installed && serverManager.tailscaleState.running {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Tailscale")
                            .font(.subheadline)
                        Spacer()
                        Toggle(
                            "Serve over Tailscale",
                            isOn: Binding(
                                get: { serverManager.tailscaleState.isServing },
                                set: { enabled in
                                    Task { await serverManager.toggleTailscaleServe(enabled) }
                                }
                            )
                        )
                        .labelsHidden()
                        .toggleStyle(.switch)
                        .controlSize(.mini)
                        .disabled(serverManager.isTailscaleActionInFlight)
                        .help("Expose this server privately over HTTPS to your Tailscale tailnet while keeping prompt caching enabled.")
                    }

                    if serverManager.tailscaleState.isServing, let apiURL = serverManager.tailscaleState.apiBaseURL {
                        HStack(spacing: 6) {
                            Text(apiURL)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 4)
                            Button(copiedTailscaleURL ? "Copied" : "Copy") {
                                serverManager.copyTailscaleAPIURL()
                                copiedTailscaleURL = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                                    copiedTailscaleURL = false
                                }
                            }
                            .controlSize(.mini)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Quick Actions

    private var quickActionsSection: some View {
        HStack(spacing: 8) {
            Button {
                serverManager.openChatInBrowser()
            } label: {
                Text("Open Chat")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(!serverManager.config.ui || !serverManager.uiState.isReadyOrBusy)

            Button {
                serverManager.copyAPIURL()
                copiedAPI = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                    copiedAPI = false
                }
            } label: {
                Text(copiedAPI ? "Copied" : "Copy API URL")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
        }
    }

    // MARK: - Footer

    private var footerSection: some View {
        HStack(spacing: 12) {
            Button("Settings…") {
                openSettings(.general)
            }
            .buttonStyle(.plain)
            .font(.subheadline)
            .foregroundStyle(.secondary)

            Button("Logs") {
                openSettings(.logs)
            }
            .buttonStyle(.plain)
            .font(.subheadline)
            .foregroundStyle(.secondary)

            Spacer()

            Button("Quit") {
                quitApp()
            }
            .buttonStyle(.plain)
            .font(.subheadline)
            .foregroundStyle(.secondary)
        }
    }
}
