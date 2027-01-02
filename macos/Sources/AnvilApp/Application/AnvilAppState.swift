import AnvilCore
import AppKit
import Foundation
import Observation
import ServiceManagement
import SwiftUI

/// Severity tone for transient in-app notification banners.
public enum BannerTone: Equatable, Sendable {
    /// Neutral informational confirmation.
    case info
    /// Actionable warning (such as an unplugged drive or missing binary).
    case warning
    /// Operation failure or server error.
    case error
}

/// Non-intrusive banner displayed at the top of the desktop window.
public struct AppBannerMessage: Equatable, Identifiable, Sendable {
    /// Stable identifier for SwiftUI transitions.
    public let id: UUID
    /// Semantic severity tone.
    public let tone: BannerTone
    /// Short title or summary.
    public let title: String
    /// Optional detail explanation.
    public let detail: String?

    /// Creates a banner message.
    public init(id: UUID = UUID(), tone: BannerTone, title: String, detail: String? = nil) {
        self.id = id
        self.tone = tone
        self.title = title
        self.detail = detail
    }
}

/// Severity filter for the bounded live `server.log` inspector.
public enum LogFilter: String, CaseIterable, Identifiable, Sendable {
    /// Display all tailed lines.
    case all = "All"
    /// Display only error lines.
    case errors = "Errors"
    /// Display only warning lines.
    case warnings = "Warnings"
    /// Display only inference request lines.
    case requests = "Requests"

    /// Stable identifier matching the filter title.
    public var id: String { rawValue }

    /// Evaluates whether `entry` matches this filter.
    public func matches(_ entry: LogEntry) -> Bool {
        switch self {
        case .all: return true
        case .errors: return entry.level == .error
        case .warnings: return entry.level == .warning
        case .requests: return entry.level == .request
        }
    }
}

/// Single `@MainActor @Observable` application state shared across the main desktop window,
/// menu bar companion popover, quick switcher, onboarding wizard, and Settings window.
///
/// Runs one adaptive polling loop with strict single in-flight HTTP discipline so background
/// companion idle usage stays under 50 MB RAM and 0.5% CPU.
@MainActor
@Observable
public final class AnvilAppState {
    // MARK: - Core Configuration & Hardware

    /// Persisted `config.json` model.
    public var configuration: AnvilConfiguration {
        didSet {
            if oldValue.promptCacheDir != configuration.promptCacheDir {
                offlinePromptCacheStats = nil
                if bannerMessage?.id == cacheNoticeID { clearBanner() }
            }
            if oldValue.host != configuration.host || oldValue.port != configuration.port ||
                oldValue.model != configuration.model || oldValue.modelId != configuration.modelId ||
                oldValue.swiftOverlay != configuration.swiftOverlay {
                lastProbeResult = nil
                chat.clear()
            }
            if oldValue.hfHome != configuration.hfHome || oldValue.fullTable != configuration.fullTable {
                localDownloadStatuses.removeAll()
                refreshCheckpoints(restart: true)
                Task { await refreshLocalDownloadStatuses() }
            }
        }
    }

    /// Detected Apple Silicon chip and unified memory profile.
    public let hardware: HardwareProfile

    /// Discovered native `anvil` CLI executable, if found.
    public var executableDiscovery: ExecutableLocator.DiscoveryResult?

    // MARK: - Live Server & Telemetry State

    let chat = ChatSession()
    @ObservationIgnored private var lastReadyModel: (model: String?, id: String?, swiftOverlay: Bool)?

    /// Most recent `GET /v1/status` response, or `nil` when unreachable.
    public var serverStatus: ServerStatus? {
        didSet {
            // A model can also change outside the app, including between successful polls.
            if let status = serverStatus, status.phase == .ready {
                let model = (status.model, status.modelId, status.swiftOverlay)
                if let lastReadyModel, lastReadyModel != model { chat.clear() }
                lastReadyModel = model
                chat.updateReasoning(for: status, family: activeModelFamily, configuredEffort: configuration.reasoningEffort)
            } else if serverStatus != nil || !isServerRunning {
                chat.stop()
            }
            AnvilMetalHeroCoordinator.isInferenceActive = isInferenceActive
        }
    }

    public var isInferenceActive: Bool {
        chat.isStreaming || serverStatus?.busy == true || (serverStatus?.activeRequests ?? 0) > 0
    }

    /// Most recent `launchctl` status for `com.anvil.server`.
    public var launchAgentStatus: LaunchAgentStatus?

    /// Whether a foreground child `anvil` process is currently running.
    public var foregroundProcessRunning: Bool = false

    /// Bounded 15-minute time-series telemetry history for native `Charts`.
    public var telemetryHistory = TelemetryHistory()

    /// Selected chart window (`1m`, `5m`, or `15m`).
    public var telemetryWindow: TelemetryWindow = .fiveMinutes

    /// Live GPU duty-cycle capacity percentage synchronized with `/v1/capacity`.
    public var liveCapacity: Int

    /// Consecutive unreachable poll count used for exponential backoff.
    public private(set) var consecutiveFailures: Int = 0

    // MARK: - Storage & Download State

    /// Validation result for configured external storage paths.
    public var storageGuard: StorageGuardResult = .ok

    /// Detected internal boot volume.
    public var internalVolume: StorageVolume?

    /// Detected writable external volumes under `/Volumes/`.
    public var externalVolumes: [StorageVolume] = []

    /// Offline disk prompt cache usage when the server is stopped.
    public var offlinePromptCacheStats: DiskPromptCacheStats?

    /// Local download availability keyed by model repository ID.
    public var localDownloadStatuses: [String: LocalDownloadStatus] = [:]

    var checkpointLibrary = CheckpointScan()
    public var discoveredCheckpoints: [DiscoveredCheckpoint] { checkpointLibrary.checkpoints }
    var checkpointScan: Task<CheckpointScan, Never>?
    var isScanningCheckpoints: Bool { checkpointScan != nil }
    @ObservationIgnored var chosenFolders: Set<String> = []

    // MARK: - Clients, Tailscale & Logs State

    /// Most recent `/v1/models` connection probe result.
    public var lastProbeResult: ModelsProbeResult?

    /// Indicates whether a `/v1/models` connection probe is in progress.
    public var isProbing: Bool = false

    /// Live Tailscale CLI and `tailscale serve` state.
    public var tailscaleState: TailscaleServeState = .unavailable

    /// Indicates whether a Tailscale Serve mutation is in progress.
    public var isUpdatingTailscale: Bool = false

    /// Bounded tail of `~/Library/Logs/Anvil/server.log`.
    public var logEntries: [LogEntry] = []

    /// Indicates whether live log tailing is enabled while viewing Logs.
    public var followLogs: Bool = true

    /// Active severity filter in the Logs view.
    public var logFilter: LogFilter = .all

    /// Active search query in the Logs view.
    public var logSearchQuery: String = ""

    /// Pending `⌘L` request to focus the Logs search field.
    public var logSearchFocusToken: Int = 0

    // MARK: - Navigation & UI State

    /// Active sidebar section (`⌘1`–`⌘6`).
    public var selectedSection: NavigationSection = .overview

    /// Indicates whether the main desktop window is currently visible on screen.
    public var isMainWindowVisible: Bool = false {
        didSet {
            if isMainWindowVisible != oldValue {
                if !isMainWindowVisible { chat.stop() }
                scheduleImmediatePollIfNeeded()
            }
        }
    }

    /// Indicates whether the compact menu bar popover is currently open.
    public var isMenuBarPopoverOpen: Bool = false {
        didSet {
            if isMenuBarPopoverOpen != oldValue {
                scheduleImmediatePollIfNeeded()
            }
        }
    }

    /// Controls presentation of the `⌘K` Quick Model & Profile Switcher sheet.
    public var showQuickSwitcher: Bool = false

    /// Controls presentation of the first-launch Onboarding sheet.
    public var showOnboarding: Bool = false

    /// Indicates whether a server lifecycle or storage action is currently running.
    public var isPerformingAction: Bool = false

    /// Transient notification banner shown in the desktop window.
    public var bannerMessage: AppBannerMessage?

    // MARK: - Lifecycle Callbacks (Wired by AppDelegate)

    /// Invoked whenever `menuBarState` changes so `AppDelegate` updates `NSStatusItem`.
    public var onMenuBarStateChange: (@MainActor (AnvilMenuBarState) -> Void)?

    /// Invoked to open or bring the main desktop window to the front.
    public var onOpenMainWindow: (@MainActor () -> Void)?

    /// Invoked to open the native Settings window (`⌘,`).
    public var onOpenSettings: (@MainActor () -> Void)?

    /// Invoked to open the About Anvil window.
    public var onOpenAbout: (@MainActor () -> Void)?

    /// Invoked to quit Anvil cleanly.
    public var onRequestQuit: (@MainActor () -> Void)?

    // MARK: - Private Services & Polling State

    private let configStore: ConfigurationStore
    private let serverClient: ServerClient
    private let launchAgentManager: LaunchAgentManager
    private let processController: ServerProcessController
    private let logTailer: LogTailer
    private var savedConfiguration: AnvilConfiguration

    private var monitoringTask: Task<Void, Never>?
    private var isPollingInFlight: Bool = false
    private var lastConfigModDate: Date?
    private var cacheNoticeID: UUID?
    private var lastMenuBarState: AnvilMenuBarState?
    private var capacityDebounceTask: Task<Void, Never>?

    // MARK: - Initialization

    /// Creates the shared application state and loads persisted configuration synchronously.
    public init(
        configStore: ConfigurationStore = ConfigurationStore(),
        serverClient: ServerClient = ServerClient(timeout: 3.0),
        launchAgentManager: LaunchAgentManager = LaunchAgentManager(),
        processController: ServerProcessController = ServerProcessController(),
        logTailer: LogTailer = LogTailer()
    ) {
        self.configStore = configStore
        self.serverClient = serverClient
        self.launchAgentManager = launchAgentManager
        self.processController = processController
        self.logTailer = logTailer

        let detectedHardware = HardwareProfile.current()
        self.hardware = detectedHardware

        // Initial synchronous load so the first frame renders without flicker.
        let initialConfig: AnvilConfiguration
        if let decoded = try? configStore.readSnapshot() {
            initialConfig = decoded
        } else {
            let recommendation = ModelCatalog.recommend(for: detectedHardware)
            initialConfig = AnvilConfiguration(
                model: recommendation.primaryTier.repoId,
                routerMode: recommendation.recommendedRouterMode
            )
        }

        self.configuration = initialConfig
        self.savedConfiguration = initialConfig
        self.liveCapacity = initialConfig.capacity
        self.storageGuard = VolumeInspector.validateStorage(for: initialConfig)
        self.executableDiscovery = ExecutableLocator.locate(
            configuredPath: initialConfig.anvilBin,
            includeLoginShell: false
        )
        self.showOnboarding = !initialConfig.onboardingCompleted
        chat.onStreamingChange = { [weak self] in
            guard let self else { return }
            AnvilMetalHeroCoordinator.isInferenceActive = self.isInferenceActive
            if !self.chat.isStreaming && !self.isPerformingAction { self.scheduleImmediatePollIfNeeded() }
        }
    }

    // MARK: - Derived Status Properties

    /// Current monochrome menu bar glyph state.
    public var menuBarState: AnvilMenuBarState {
        BrandBridge.menuBarState(status: serverStatus, storageGuard: storageGuard)
    }

    /// Indicates whether the server is reachable over HTTP.
    public var isServerReachable: Bool {
        serverStatus != nil
    }

    /// Indicates whether the server is running via either foreground process, LaunchAgent, or reachable HTTP.
    public var isServerRunning: Bool {
        isServerReachable || foregroundProcessRunning || (launchAgentStatus?.running ?? false)
    }

    /// Human-readable status string for pills and headers.
    public var statusLabel: String {
        if !storageGuard.isOK {
            return "Drive Warning"
        }
        guard let status = serverStatus else {
            if foregroundProcessRunning || launchAgentStatus?.running == true {
                return "Starting"
            }
            return "Stopped"
        }
        if isInferenceActive {
            return "Generating"
        }
        switch status.phase {
        case .starting: return "Starting"
        case .downloading: return "Downloading"
        case .loading: return "Loading"
        case .warmingUp: return "Warming Up"
        case .ready: return "Ready"
        case .unloading: return "Unloading"
        case .unloaded: return "Unloaded"
        case .error: return "Error"
        case .unknown: return status.status.capitalized
        }
    }

    /// Semantic dot color matching `statusLabel`.
    public var statusDotColor: Color {
        if !storageGuard.isOK {
            return AnvilTheme.statusWarning
        }
        guard let status = serverStatus else {
            return (foregroundProcessRunning || launchAgentStatus?.running == true)
                ? AnvilTheme.accent
                : AnvilTheme.statusInactive
        }
        if status.phase == .error || status.status == "error" {
            return AnvilTheme.statusError
        }
        if status.busy || status.phase == .ready || status.status == "ready" {
            return AnvilTheme.statusReady
        }
        if status.phase.isTransitioning {
            return AnvilTheme.accent
        }
        return AnvilTheme.statusInactive
    }

    /// Display name of the active (or configured) model.
    public var activeModelDisplayName: String {
        let ref = serverStatus?.model ?? configuration.model
        let swift = serverStatus?.swiftOverlay ?? configuration.swiftOverlay
        return modelTitle(for: ref, swiftOverlay: swift)
    }

    /// Active model family inferred from live status or persisted configuration.
    public var activeModelFamily: ModelFamily {
        if let format = serverStatus?.format {
            if ModelCatalog.glimmerManifestFormats.contains(format) { return .glimmer }
            if format.hasPrefix("mistral5-nano-lamq-") { return .mistral5 }
            if format.hasPrefix("qwen4-packed-") { return .qwen4 }
        }
        return family(for: serverStatus?.model ?? configuration.model)
    }

    /// Effective served `/v1/models` identifier.
    public var activeServedModelId: String {
        if let liveId = serverStatus?.modelId, !liveId.isEmpty {
            return liveId
        }
        return configuration.effectiveServedModelId
    }

    /// Currently active `ServerProfile`, if matched.
    public var activeProfileObject: ServerProfile? {
        guard let activeId = serverStatus?.activeProfile ?? configuration.activeProfile else {
            return nil
        }
        return configuration.findProfile(activeId)
    }

    /// All mounted volumes (external volumes first, followed by internal boot disk).
    public var allVolumes: [StorageVolume] {
        var result = externalVolumes
        if let internalVolume {
            result.append(internalVolume)
        }
        return result
    }

    /// Resolved Hugging Face cache directory URL.
    public var resolvedHFHomeURL: URL {
        ModelCatalog.resolvedHuggingFaceHome(configuredHfHome: configuration.hfHome)
    }

    /// Filtered log entries matching the current severity filter and search query.
    public var filteredLogEntries: [LogEntry] {
        let query = logSearchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        return logEntries.filter { entry in
            guard logFilter.matches(entry) else { return false }
            guard !query.isEmpty else { return true }
            return entry.rawLine.localizedCaseInsensitiveContains(query)
        }
    }

    // MARK: - Monitoring Loop

    /// Starts the single adaptive background monitoring loop.
    public func startMonitoring() {
        guard monitoringTask == nil else { return }
        notifyMenuBarStateIfNeeded()

        refreshCheckpoints()
        monitoringTask = Task { [weak self] in
            guard let self else { return }
            await self.refreshEnvironmentMetadata()
            await self.performSinglePollCycle()

            // Optional auto-start on launch when configured and storage guard is green.
            if self.configuration.onboardingCompleted && self.configuration.autoStartServer && !self.isServerRunning && self.storageGuard.isOK {
                await self.startServer()
            }

            while !Task.isCancelled {
                let interval = self.currentPollInterval()
                try? await Task.sleep(for: .milliseconds(Int(interval * 1000)))
                if Task.isCancelled { break }
                await self.performSinglePollCycle()
            }
        }
    }

    /// Stops the adaptive monitoring loop.
    public func stopMonitoring() {
        checkpointScan?.cancel()
        checkpointScan = nil
        monitoringTask?.cancel()
        monitoringTask = nil
        capacityDebounceTask?.cancel()
        capacityDebounceTask = nil
    }

    /// Triggers an immediate poll if no request is already in flight.
    public func refreshNow() {
        Task { [weak self] in
            await self?.performSinglePollCycle()
        }
    }

    /// Computes the adaptive polling interval based on visibility, activity, and reachability.
    private func currentPollInterval() -> TimeInterval {
        let isOverviewOrPopoverVisible =
            (isMainWindowVisible && selectedSection == .overview) || isMenuBarPopoverOpen
        let isAnySurfaceVisible = isMainWindowVisible || isMenuBarPopoverOpen

        if let status = serverStatus {
            if isOverviewOrPopoverVisible && (status.busy || status.activeRequests > 0 || status.phase.isTransitioning) {
                return 0.5
            }
            if isAnySurfaceVisible {
                return 2.0
            }
            return 5.0
        }

        // Exponential backoff when server is unreachable: 5s -> 10s -> 20s -> 30s.
        if isAnySurfaceVisible && (foregroundProcessRunning || launchAgentStatus?.running == true) {
            return 1.0
        }
        let step = min(3, max(0, consecutiveFailures))
        let backedOff = min(30.0, 5.0 * pow(2.0, Double(step)))
        return isAnySurfaceVisible ? min(backedOff, 10.0) : backedOff
    }

    private func scheduleImmediatePollIfNeeded() {
        guard monitoringTask != nil, !isPollingInFlight else { return }
        Task { [weak self] in
            await self?.performSinglePollCycle()
        }
    }

    private func performSinglePollCycle() async {
        guard !isPollingInFlight else { return }
        isPollingInFlight = true
        defer { isPollingInFlight = false }

        // Reload config if modified externally by CLI.
        await reloadConfigIfExternallyModified()

        // Validate storage guard quickly.
        storageGuard = VolumeInspector.validateStorage(for: configuration)

        // Check local process & LaunchAgent status.
        let wasRunning = foregroundProcessRunning
        foregroundProcessRunning = await processController.isRunning
        launchAgentStatus = await launchAgentManager.status()

        // Single in-flight HTTP poll to /v1/status.
        do {
            let status = try await serverClient.fetchStatus(from: configuration)
            let finishedDownload = serverStatus?.download?.active == true && status.download?.active != true
            let modelBecameReady = status.phase == .ready && serverStatus?.phase != .ready
            serverStatus = status
            consecutiveFailures = 0
            if let cap = status.capacity {
                liveCapacity = cap
            }
            // The shared recorder falls back to system RAM when no model is loaded.
            if status.memory != nil { telemetryHistory.record(status: status) }
            if finishedDownload || modelBecameReady {
                refreshCheckpoints()
                await refreshLocalDownloadStatuses()
            }
        } catch {
            serverStatus = nil
            consecutiveFailures = min(consecutiveFailures + 1, 10)
            if wasRunning && !foregroundProcessRunning && !isPerformingAction {
                lastProbeResult = nil
                showBanner(.error, title: "The server stopped unexpectedly",
                           detail: "Open Logs to check the last server message.")
            }
        }

        // Refresh logs ONLY when the Logs section is visible and Follow is enabled.
        if isMainWindowVisible && selectedSection == .logs && followLogs {
            logEntries = await logTailer.readTail()
        }

        // Refresh volumes & offline cache stats when Storage is visible.
        if isMainWindowVisible && selectedSection == .storage {
            await refreshStorageSnapshot()
        }

        notifyMenuBarStateIfNeeded()
    }

    /// Refreshes mounted volumes, local download cache scan, executable discovery, and Tailscale status.
    public func refreshEnvironmentMetadata() async {
        let configuredBin = configuration.anvilBin
        let hfHomeURL = resolvedHFHomeURL
        let port = configuration.port

        let discovery = await Task.detached(priority: .utility) {
            ExecutableLocator.locate(configuredPath: configuredBin, includeLoginShell: true)
        }.value
        executableDiscovery = discovery

        await refreshStorageSnapshot()
        await refreshLocalDownloadStatuses(hfHome: hfHomeURL)

        tailscaleState = await TailscaleService.queryState(targetPort: port)
    }

    /// Refreshes mounted volumes and offline prompt-cache stats off the main actor.
    public func refreshStorageSnapshot() async {
        let promptCacheDir = configuration.promptCacheDir
        let snapshot = await Task.detached(priority: .utility) {
            let discovered = VolumeInspector.discoverVolumes()
            let cacheStats = promptCacheDir.map { VolumeInspector.inspectPromptCacheDirectory(at: $0) }
            return (discovered.internalVolume, discovered.externalVolumes, cacheStats)
        }.value

        internalVolume = snapshot.0
        externalVolumes = snapshot.1
        if configuration.promptCacheDir == promptCacheDir {
            offlinePromptCacheStats = snapshot.2
        }
        storageGuard = VolumeInspector.validateStorage(for: configuration)

        notifyMenuBarStateIfNeeded()
    }

    /// Scans local Hugging Face cache availability for every curated tier.
    public func refreshLocalDownloadStatuses(hfHome: URL? = nil) async {
        let targetHFHome = hfHome ?? resolvedHFHomeURL
        let fullTable = configuration.fullTable

        let results = await Task.detached(priority: .utility) {
            var map: [String: LocalDownloadStatus] = [:]
            for tier in ModelCatalog.allCatalogTiers {
                let ref = tier.effectiveRepoId(fullTable: fullTable)
                map[tier.repoId] = ModelCatalog.localDownloadStatus(for: ref, hfHome: targetHFHome)
            }
            return map
        }.value
        guard targetHFHome == resolvedHFHomeURL, fullTable == configuration.fullTable else { return }
        localDownloadStatuses = results
    }

    /// Reads the bounded tail of `server.log` immediately.
    public func refreshLogsNow() async {
        logEntries = await logTailer.readTail()
    }

    // MARK: - Configuration Persistence

    /// Persists the current `AnvilConfiguration` atomically to `config.json`.
    @discardableResult
    public func saveConfiguration() async -> Bool {
        await persist(configuration)
    }

    /// Setup uses a draft so cancelling or failing a save leaves the running configuration intact.
    private func persist(_ next: AnvilConfiguration, applyDraft: Bool = false) async -> Bool {
        do {
            try await configStore.save(next)
            savedConfiguration = next
            if applyDraft { configuration = next }
            lastConfigModDate = await configStore.modificationDate()
            storageGuard = VolumeInspector.validateStorage(for: configuration)
            notifyMenuBarStateIfNeeded()
            return true
        } catch {
            if !applyDraft, configuration == next {
                configuration = savedConfiguration
                liveCapacity = configuration.capacity
            }
            showBanner(.error, title: "Failed to save configuration", detail: error.localizedDescription)
            return false
        }
    }

    private func reloadConfigIfExternallyModified() async {
        guard let modDate = await configStore.modificationDate() else { return }
        if let lastConfigModDate, modDate <= lastConfigModDate {
            return
        }
        lastConfigModDate = modDate
        let loaded = await configStore.load()
        savedConfiguration = loaded
        if loaded != configuration {
            configuration = loaded
            liveCapacity = loaded.capacity
        }
    }

    // MARK: - Server Lifecycle Actions

    public func startServer() async {
        await launchServer(reloading: false)
    }

    public func reloadServer() async {
        await launchServer(reloading: true)
    }

    private func launchServer(reloading: Bool) async {
        guard !isPerformingAction, !showOnboarding else { return }
        isPerformingAction = true
        defer { isPerformingAction = false }

        storageGuard = VolumeInspector.validateStorage(for: configuration)
        guard storageGuard.isOK else {
            selectedSection = .storage
            return
        }
        if let path = configuration.promptCacheDir, let issue = VolumeInspector.cacheFolderIssue(at: path) {
            selectedSection = .storage
            showBanner(.warning, title: "Check the disk prompt cache", detail: issue)
            cacheNoticeID = bannerMessage?.id
            return
        }
        guard await checkDownloadLocation(), await saveConfiguration() else { return }
        guard let binary = locateExecutableSync() else {
            showBanner(.error, title: "Anvil executable missing", detail: "Choose the anvil executable in Settings.")
            return
        }

        if reloading { chat.stop() }
        do {
            if configuration.keepRunningInBackground {
                await processController.stop()
                // Opening the app at login is independent of starting a server.
                var serviceConfig = configuration
                serviceConfig.startOnLogin = configuration.startOnLogin && configuration.autoStartServer
                try await launchAgentManager.install(
                    configuration: serviceConfig,
                    anvilExecutablePath: binary.path,
                    configURL: configStore.fileURL,
                    startImmediately: true
                )
            } else {
                let agent = await launchAgentManager.status()
                if agent.loaded { try await launchAgentManager.bootout() }
                if reloading { await processController.stop() }
                try await processController.start(
                    executablePath: binary.path,
                    configuration: configuration,
                    configURL: configStore.fileURL
                )
                foregroundProcessRunning = await processController.isRunning
            }
            lastProbeResult = nil
            telemetryHistory.clear()
            consecutiveFailures = 0
            clearBanner()
            await performSinglePollCycle()
            if !configuration.keepRunningInBackground && !foregroundProcessRunning && !isServerReachable {
                showBanner(.error, title: "The server could not start", detail: "Open Logs to check the last server message.")
            }
        } catch {
            showBanner(.error, title: reloading ? "Reload failed" : "Could not start server", detail: error.localizedDescription)
        }
    }

    /// Stops any active foreground child server and unloads the `com.anvil.server` LaunchAgent.
    public func stopServer() async {
        guard !isPerformingAction else { return }
        isPerformingAction = true
        defer { isPerformingAction = false }

        chat.stop()
        await processController.stop()
        let agent = await launchAgentManager.status()
        if agent.loaded {
            try? await launchAgentManager.bootout()
        }
        serverStatus = nil
        lastProbeResult = nil
        telemetryHistory.clear()
        foregroundProcessRunning = false
        launchAgentStatus = await launchAgentManager.status()
        notifyMenuBarStateIfNeeded()
    }

    /// Unloads the active model from unified memory without stopping the HTTP server.
    public func unloadModel() async {
        guard isServerReachable else { return }
        chat.stop()
        do {
            try await serverClient.unloadModel(on: configuration)
            await performSinglePollCycle()
        } catch {
            showBanner(.error, title: "Failed to unload model", detail: error.localizedDescription)
        }
    }

    /// Updates live GPU duty-cycle capacity (`20%...100%`) with debounced HTTP application.
    public func setCapacity(_ rawValue: Int) {
        let normalized = AnvilConfiguration.normalizedCapacity(rawValue)
        liveCapacity = normalized
        configuration.capacity = normalized

        capacityDebounceTask?.cancel()
        capacityDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(180))
            guard !Task.isCancelled, let self else { return }
            await self.saveConfiguration()
            if self.isServerReachable {
                do {
                    let response = try await self.serverClient.setCapacity(normalized, on: self.configuration)
                    self.liveCapacity = response.capacity
                } catch {
                    self.showBanner(.warning, title: "Capacity update failed", detail: error.localizedDescription)
                }
            }
        }
    }

    // MARK: - Models & Profiles

    /// Applies a saved profile, hot-swapping over `/v1/profiles/<id>/apply` when reachable.
    public func applyProfile(_ profile: ServerProfile, allowDownload: Bool = false) async {
        var next = configuration
        next.applyProfile(profile)
        let guardResult = VolumeInspector.validateStorage(for: next)
        guard guardResult.isOK else {
            showBanner(.warning, title: "Cannot use profile", detail: guardResult.userMessage)
            return
        }
        chat.stop()
        configuration = next
        guard await saveConfiguration() else { return }

        if isServerReachable {
            do {
                try await serverClient.applyProfile(
                    id: profile.id,
                    on: configuration,
                    allowDownload: allowDownload
                )
                await performSinglePollCycle()
                return
            } catch {
                // Fall back to full restart if hot-swap endpoint rejects or isn't enabled.
                await reloadServer()
                return
            }
        } else if isServerRunning {
            await reloadServer()
        }
    }

    /// Captures the current model configuration as a named profile and persists it.
    public func saveCurrentAsProfile(named name: String) async {
        guard let profile = configuration.captureProfile(name: name) else {
            showBanner(.warning, title: "Invalid profile name", detail: "Enter a non-empty name for the profile.")
            return
        }
        configuration.upsertProfile(profile)
        configuration.activeProfile = profile.id
        await saveConfiguration()
    }

    /// Deletes a saved profile by ID and persists the change.
    public func deleteProfile(id: String) async {
        configuration.deleteProfile(id: id)
        await saveConfiguration()
    }

    // MARK: - Storage & Safe Disconnect

    /// Clears disk and hot memory prompt caches via HTTP if running, or safely offline on disk.
    public func clearPromptCache() async {
        if let path = serverStatus?.promptCache?.dir ?? configuration.promptCacheDir,
           let issue = VolumeInspector.cacheFolderIssue(at: path) {
            showBanner(.warning, title: "Cannot clear the disk prompt cache", detail: issue)
            cacheNoticeID = bannerMessage?.id
            return
        }
        if isServerReachable {
            do {
                let response = try await serverClient.clearPromptCache(on: configuration)
                showBanner(
                    .info,
                    title: "Prompt cache cleared",
                    detail: "Removed \(response.removedFiles) files (\(AnvilFormatting.bytes(response.clearedBytes)))."
                )
                await performSinglePollCycle()
                await refreshStorageSnapshot()
                return
            } catch {
                showBanner(.error, title: "Failed to clear prompt cache", detail: error.localizedDescription)
                return
            }
        }

        guard let cacheDir = configuration.promptCacheDir, !cacheDir.isEmpty else {
            showBanner(.info, title: "Disk prompt cache is off")
            return
        }
        do {
            let response = try VolumeInspector.clearPromptCacheDirectory(at: cacheDir)
            showBanner(
                .info,
                title: "Prompt cache cleared",
                detail: "Removed \(response.removedFiles) files (\(AnvilFormatting.bytes(response.clearedBytes)))."
            )
            await refreshStorageSnapshot()
        } catch {
            showBanner(.error, title: "Failed to clear prompt cache", detail: error.localizedDescription)
        }
    }

    /// Checks whether any active configuration path (`HF_HOME`, prompt cache, or local model) resides on `volume`.
    public func dependentPaths(on volume: StorageVolume, includePaths: Bool = true) -> [String] {
        var paths = Set<String>()
        func add(_ title: String, _ path: String?) {
            guard let path, path.hasPrefix("/") || path.hasPrefix("~") else { return }
            let resolved = resolvedCheckpointPath(path)
            if resolved == volume.mountPath || resolved.hasPrefix(volume.mountPath + "/") {
                paths.insert(includePaths ? "\(title) (\(resolved))" : title)
            }
        }
        add("Downloads", resolvedHFHomeURL.path)
        add("Disk Prompt Cache", configuration.promptCacheDir)
        add("Disk Prompt Cache", serverStatus?.promptCache?.dir)
        add("Model", configuration.model)
        add("Model", serverStatus?.model)
        add("Model", serverStatus?.modelPath)
        add("Drafter", configuration.drafter)
        return paths.sorted()
    }

    /// Prepares an external volume for safe disconnection by unloading models and stopping dependent services.
    public func prepareToDisconnect(volume: StorageVolume, ejectAfterStopping: Bool = false) async {
        guard volume.isExternal, !isPerformingAction else { return }
        let deps = dependentPaths(on: volume)

        if !deps.isEmpty && isServerRunning {
            chat.stop()
            if isServerReachable {
                try? await serverClient.unloadModel(on: configuration)
                try? await Task.sleep(for: .milliseconds(250))
            }
            await stopServer()
        }

        if ejectAfterStopping {
            checkpointScan?.cancel()
            checkpointScan = nil
            let volumeURL = URL(fileURLWithPath: volume.mountPath, isDirectory: true)
            do {
                try NSWorkspace.shared.unmountAndEjectDevice(at: volumeURL)
                showBanner(.info, title: "Ejected “\(volume.name)”")
            } catch {
                showBanner(
                    .warning,
                    title: "Could not eject “\(volume.name)”",
                    detail: error.localizedDescription
                )
            }
            await refreshStorageSnapshot()
        } else {
            showBanner(.info, title: "Ready to eject “\(volume.name)”")
        }
    }

    // MARK: - Clients & Tailscale

    /// Probes `GET /v1/models` and records latency and served model IDs.
    public func probeConnection() async {
        guard !isProbing else { return }
        isProbing = true
        defer { isProbing = false }
        lastProbeResult = await serverClient.probeModels(from: configuration)
    }

    /// Queries live Tailscale daemon and `tailscale serve` state.
    public func refreshTailscaleState() async {
        tailscaleState = await TailscaleService.queryState(targetPort: configuration.port)
    }

    /// Enables or disables `tailscale serve` private HTTPS proxy for Anvil's local port.
    public func setTailscaleServe(enabled: Bool) async {
        guard !isUpdatingTailscale else { return }
        isUpdatingTailscale = true
        defer { isUpdatingTailscale = false }

        let result = await TailscaleService.setServe(
            enabled: enabled,
            localPort: configuration.port
        )
        tailscaleState = result.state
        if let error = result.errorMessage {
            showBanner(.warning, title: "Tailscale Serve", detail: error)
        } else {
            clearBanner()
        }
    }

    // MARK: - Login Item & Shutdown

    public func setStartOnLogin(_ enabled: Bool) async {
        configuration.startOnLogin = enabled
        guard await saveConfiguration() else { return }
        await syncLoginItem(enabled)
    }

    private func syncLoginItem(_ enabled: Bool) async {
        do {
            if enabled {
                try SMAppService.mainApp.register()
            } else {
                try await SMAppService.mainApp.unregister()
            }
        } catch {
            configuration.startOnLogin = SMAppService.mainApp.status == .enabled
            await saveConfiguration()
            showBanner(.warning, title: "Check Login Items in System Settings", detail: error.localizedDescription)
        }
    }

    /// Updates the explicit `anvil` CLI path override and re-runs discovery.
    public func updateAnvilBinPath(_ rawPath: String?) async {
        let trimmed = rawPath?.trimmingCharacters(in: .whitespacesAndNewlines)
        configuration.anvilBin = (trimmed?.isEmpty == false) ? trimmed : nil
        await saveConfiguration()
        executableDiscovery = ExecutableLocator.locate(
            configuredPath: configuration.anvilBin,
            includeLoginShell: true
        )
    }

    /// Save all setup choices together, before changing login items or launching the server.
    public func completeOnboarding(
        startServerNow: Bool,
        configuration draft: AnvilConfiguration? = nil
    ) async {
        var next = draft ?? configuration
        next.onboardingCompleted = true
        let loginChanged = next.startOnLogin != configuration.startOnLogin
        guard await persist(next, applyDraft: true) else { return }
        showOnboarding = false
        clearBanner()
        if startServerNow && !isServerRunning {
            selectedSection = .overview
            await startServer()
        }
        if loginChanged { await syncLoginItem(next.startOnLogin) }
    }

    /// Performs graceful cleanup when `Anvil.app` terminates.
    public func handleApplicationWillTerminate() async {
        stopMonitoring()
        chat.stop()
        await processController.stop()
    }

    // MARK: - Utilities & Banners

    /// Copies plain text to the macOS general pasteboard.
    public func copyToClipboard(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }

    /// Reveals a filesystem path in Finder.
    public func revealInFinder(path: String) {
        let expanded = AnvilPaths.expandPath(path)
        let url = URL(fileURLWithPath: expanded)
        if FileManager.default.fileExists(atPath: expanded) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } else {
            let parent = url.deletingLastPathComponent()
            if FileManager.default.fileExists(atPath: parent.path) {
                NSWorkspace.shared.open(parent)
            }
        }
    }

    /// Displays a transient banner inside the desktop window.
    public func showBanner(_ tone: BannerTone, title: String, detail: String? = nil) {
        bannerMessage = AppBannerMessage(tone: tone, title: title, detail: detail)
    }

    /// Dismisses any visible banner.
    public func clearBanner() {
        bannerMessage = nil
    }

    // MARK: - Private Helpers

    private func locateExecutableSync() -> ExecutableLocator.DiscoveryResult? {
        if let discovery = ExecutableLocator.locate(
            configuredPath: configuration.anvilBin,
            includeLoginShell: false
        ) {
            executableDiscovery = discovery
            return discovery
        }
        let withShell = ExecutableLocator.locate(
            configuredPath: configuration.anvilBin,
            includeLoginShell: true
        )
        executableDiscovery = withShell
        return withShell
    }

    private func notifyMenuBarStateIfNeeded() {
        let current = menuBarState
        if current != lastMenuBarState {
            lastMenuBarState = current
            onMenuBarStateChange?(current)
        }
    }
}
