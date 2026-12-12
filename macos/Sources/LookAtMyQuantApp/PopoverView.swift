import LookAtMyQuantCore
import SwiftUI

struct PopoverView: View {
    @ObservedObject var serverManager: ServerManager
    let openSettings: (SettingsTab) -> Void
    let openOnboarding: () -> Void
    let quitApp: () -> Void

    private var activeModelDisplay: String {
        if let statusModel = serverManager.serverStatus?.model, !statusModel.isEmpty {
            return ModelCatalog.displayName(for: statusModel)
        }
        return ModelCatalog.displayName(for: serverManager.config.model)
    }

    private var activeModelId: String {
        serverManager.serverStatus?.modelId ?? serverManager.config.effectiveServedModelId
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerSection
            controlButtonsSection
            bannerContent
            modelCardSection
            memorySection
            promptCacheSection
            quickActionsSection

            if let notice = serverManager.transientNotice {
                Text(notice)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.quaternary.opacity(0.6), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            }

            Divider()
            footerSection
        }
        .padding(14)
        .frame(width: 356)
        .onAppear {
            serverManager.refreshEnvironment()
        }
    }

    // MARK: - Header

    private var headerSection: some View {
        HStack(alignment: .center, spacing: 8) {
            Image(systemName: "cube.fill")
                .font(.title3)
                .foregroundStyle(.tint)
            VStack(alignment: .leading, spacing: 1) {
                Text("LookAtMyQuant-6")
                    .font(.headline)
                Text(serverManager.hardware.summaryLabel)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 4)
            StatusPillView(state: serverManager.uiState)
        }
    }

    // MARK: - Controls

    private var controlButtonsSection: some View {
        HStack(spacing: 8) {
            if serverManager.uiState.isRunningOrTransitioning {
                Button {
                    Task { await serverManager.stopServer() }
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(serverManager.isActionInFlight)

                Button {
                    Task { await serverManager.restartServer() }
                } label: {
                    Label("Restart", systemImage: "arrow.clockwise")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(serverManager.isActionInFlight)
            } else {
                Button {
                    Task { await serverManager.startServer() }
                } label: {
                    Label("Start Server", systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(serverManager.isActionInFlight)
            }
        }
        .controlSize(.regular)
    }

    // MARK: - Status Banner (Download / Unplugged / Error)

    @ViewBuilder
    private var bannerContent: some View {
        switch serverManager.uiState {
        case .downloading(let progress, let completed, let total, let currentFile):
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("Downloading Checkpoint")
                        .font(.caption.weight(.semibold))
                    Spacer()
                    if total > 0 {
                        Text("\(Formatting.bytes(completed)) / \(Formatting.bytes(total))")
                            .font(.caption2.monospacedDigit())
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
                if let currentFile, !currentFile.isEmpty {
                    Text(currentFile)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            .padding(10)
            .background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 8, style: .continuous))

        case .driveUnplugged(let volumeName, let detail):
            VStack(alignment: .leading, spacing: 6) {
                Label("Drive \"\(volumeName)\" Unplugged", systemImage: "externaldrive.badge.xmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.orange)
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    Button("Refresh") { serverManager.refreshVolumes() }
                        .controlSize(.small)
                    Button("Storage Settings…") { openSettings(.storage) }
                        .controlSize(.small)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8, style: .continuous))

        case .error(let message):
            VStack(alignment: .leading, spacing: 6) {
                Label("Server Error", systemImage: "exclamationmark.triangle.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.red)
                Text(message)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    Button("Open Logs") { openSettings(.logs) }
                        .controlSize(.small)
                    if serverManager.discoveredExecutable == nil {
                        Button("Locate lamq6…") { openSettings(.general) }
                            .controlSize(.small)
                    }
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 8, style: .continuous))

        default:
            EmptyView()
        }
    }

    // MARK: - Active Model Card & Switcher

    private var modelCardSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("Model")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if let tps = serverManager.serverStatus?.lastGenerationTps, tps > 0 {
                    Label(Formatting.tokensPerSecond(tps), systemImage: "bolt.fill")
                        .font(.caption.monospacedDigit().weight(.semibold))
                        .foregroundStyle(.green)
                } else if let uptime = serverManager.serverStatus?.uptimeSeconds, uptime > 0 {
                    Text("Up \(Formatting.uptime(uptime))")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            HStack(alignment: .center, spacing: 6) {
                Text(activeModelDisplay)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 4)
                modelSwitcherMenu
            }

            HStack(spacing: 5) {
                let ctx = serverManager.serverStatus?.contextLength ?? serverManager.config.context
                let kv = (serverManager.serverStatus?.kvMode ?? serverManager.config.globalKv).uppercased()
                MetricChipView(text: Formatting.contextLength(ctx))
                MetricChipView(text: "KV \(kv)")
                if let mtp = serverManager.serverStatus?.mtpEnabled {
                    MetricChipView(text: mtp ? "MTP ON" : "MTP OFF", tint: mtp ? .green : .secondary)
                }
                if serverManager.config.fullTable {
                    MetricChipView(text: "FullTable", tint: .blue)
                }
                if serverManager.isLaunchAgentLoaded {
                    MetricChipView(text: "BG", tint: .blue)
                }
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private var modelSwitcherMenu: some View {
        Menu {
            ForEach(ModelCatalog.allTiers) { tier in
                let fit = serverManager.recommendation.fit(for: tier)
                let isSelected = serverManager.config.model == tier.repoId
                    || serverManager.config.model == tier.fullTableRepoId
                Button {
                    let target = serverManager.config.fullTable ? tier.fullTableRepoId : tier.repoId
                    Task {
                        await serverManager.switchModel(
                            to: target,
                            routerMode: tier.recommendedRouterMode(for: serverManager.hardware)
                        )
                    }
                } label: {
                    HStack {
                        if isSelected {
                            Image(systemName: "checkmark")
                        }
                        Text("\(tier.shortName) · \(fit.label) (\(Formatting.gigabytes(tier.ramGB)) RAM)")
                    }
                }
            }
            Divider()
            Button("Manage Models…") {
                openSettings(.models)
            }
        } label: {
            Text("Switch")
                .font(.caption.weight(.medium))
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
    }

    // MARK: - Unified / GPU Memory Bar

    private var memorySection: some View {
        let mem = serverManager.serverStatus?.memory
        let activeBytes = mem?.activeBytes ?? 0
        let peakBytes = mem?.peakBytes ?? 0
        let budgetBytes = (mem?.recommendedWorkingSetBytes ?? 0) > 0
            ? (mem?.recommendedWorkingSetBytes ?? 0)
            : Int64(serverManager.hardware.physicalMemoryBytes)
        let fraction = budgetBytes > 0 ? Double(activeBytes) / Double(budgetBytes) : 0.0
        let barColor: Color = fraction > 0.92 ? .red : (fraction > 0.80 ? .orange : .accentColor)

        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Unified / GPU Memory")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if mem != nil {
                    Text("\(Formatting.bytes(activeBytes)) / \(Formatting.bytes(budgetBytes))")
                        .font(.caption.monospacedDigit())
                } else {
                    Text("Idle · \(serverManager.hardware.memoryRoundedGB) GB total")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            MeterBarView(fraction: mem != nil ? fraction : 0, tint: barColor)
            if peakBytes > 0 {
                Text("Peak \(Formatting.bytes(peakBytes)) · Working set \(Formatting.bytes(budgetBytes))")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Disk Prompt Cache

    private var promptCacheSection: some View {
        let liveCache = serverManager.serverStatus?.promptCache
        let enabled = liveCache?.enabled ?? (serverManager.config.promptCacheDir != nil)
        let usedBytes = liveCache?.usedBytes ?? serverManager.offlinePromptCacheStats.usedBytes
        let snapshots = liveCache?.snapshotCount ?? serverManager.offlinePromptCacheStats.snapshotCount
        let budgetGb = liveCache?.budgetGb ?? serverManager.config.promptCacheGb
        let budgetBytes = Int64(max(1.0, budgetGb) * 1_073_741_824.0)
        let ratio = budgetBytes > 0 ? Double(usedBytes) / Double(budgetBytes) : 0.0

        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Disk Prompt Cache")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if enabled {
                    Text("\(Formatting.bytes(usedBytes)) / \(Formatting.gigabytes(budgetGb, decimals: 0))")
                        .font(.caption.monospacedDigit())
                    Button("Clear") {
                        Task { await serverManager.clearPromptCache() }
                    }
                    .controlSize(.mini)
                    .buttonStyle(.bordered)
                    .disabled(usedBytes == 0 && snapshots == 0)
                } else {
                    Text("Off")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Configure…") {
                        openSettings(.storage)
                    }
                    .controlSize(.mini)
                    .buttonStyle(.link)
                }
            }
            if enabled {
                MeterBarView(fraction: ratio, tint: ratio > 0.9 ? .orange : .teal)
                Text("\(snapshots) snapshot\(snapshots == 1 ? "" : "s")")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Quick Actions

    private var quickActionsSection: some View {
        HStack(spacing: 8) {
            Button {
                serverManager.openChatInBrowser()
            } label: {
                Label("Open Chat", systemImage: "bubble.left.and.bubble.right")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .disabled(!serverManager.config.ui || !serverManager.uiState.isReadyOrBusy)

            CopyConfirmationButton(label: "Copy API URL") {
                serverManager.copyAPIURL()
            }
            .buttonStyle(.bordered)
            .frame(maxWidth: .infinity)
        }
        .controlSize(.regular)
        .help("API endpoint: \(serverManager.config.apiBaseURLString) · Model: \(activeModelId)")
    }

    // MARK: - Footer

    private var footerSection: some View {
        HStack(spacing: 10) {
            Button {
                openSettings(.general)
            } label: {
                Label("Settings…", systemImage: "gearshape")
            }
            .buttonStyle(.borderless)

            Button {
                openSettings(.logs)
            } label: {
                Label("Logs", systemImage: "doc.plaintext")
            }
            .buttonStyle(.borderless)

            if !serverManager.config.onboardingCompleted {
                Button("Setup…") {
                    openOnboarding()
                }
                .buttonStyle(.borderless)
            }

            Spacer()

            Button("Quit") {
                quitApp()
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.secondary)
        }
        .font(.caption)
    }
}
