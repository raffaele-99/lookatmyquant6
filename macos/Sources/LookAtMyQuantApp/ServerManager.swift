import Darwin
import Foundation
import LookAtMyQuantCore
import OSLog

/// High-level state rendered by the menu bar icon, popover, onboarding, and settings.
public enum ServerUIState: Equatable, Sendable {
    case stopped
    case starting
    case downloading(progress: Double?, completedBytes: Int64, totalBytes: Int64, currentFile: String?)
    case loading
    case warmingUp
    case ready
    case busy(activeRequests: Int)
    case driveUnplugged(volumeName: String, detail: String)
    case error(message: String)

    public var pillLabel: String {
        switch self {
        case .stopped:
            return "Unloaded"
        case .starting:
            return "Starting…"
        case .downloading(let progress, _, _, _):
            if let progress {
                return String(format: "Downloading %d%%", Int((progress * 100.0).rounded()))
            }
            return "Downloading…"
        case .loading:
            return "Loading…"
        case .warmingUp:
            return "Warming Up…"
        case .ready:
            return "Ready"
        case .busy(let count):
            return count > 1 ? "Busy (\(count))" : "Busy"
        case .driveUnplugged:
            return "Drive Unplugged"
        case .error:
            return "Error"
        }
    }

    public var isRunningOrTransitioning: Bool {
        switch self {
        case .starting, .downloading, .loading, .warmingUp, .ready, .busy:
            return true
        case .stopped, .driveUnplugged, .error:
            return false
        }
    }

    public var isReadyOrBusy: Bool {
        switch self {
        case .ready, .busy:
            return true
        default:
            return false
        }
    }

    public var menuBarSymbolName: String {
        switch self {
        case .stopped:
            return "cube.transparent"
        case .starting, .loading, .warmingUp:
            return "cube.transparent.fill"
        case .downloading:
            return "arrow.down.circle"
        case .ready:
            return "cube.fill"
        case .busy:
            return "bolt.fill"
        case .driveUnplugged:
            return "externaldrive.badge.xmark"
        case .error:
            return "exclamationmark.triangle"
        }
    }
}

struct CommandRunResult: Sendable {
    let exitCode: Int32
    let stdout: String
    let stderr: String
}

/// Coordinates config persistence, storage safety guards, `lamq6` lifecycle (managed process or LaunchAgent),
/// `/v1/status` polling, cache clearing, and log tailing.
@MainActor
public final class ServerManager: ObservableObject {
    @Published public var config: AppConfig
    @Published public private(set) var hardware: HardwareProfile
    @Published public private(set) var recommendation: ModelRecommendation
    @Published public private(set) var swiftRecommendation: ModelRecommendation
    @Published public private(set) var mistral5Recommendation: ModelRecommendation
    @Published public internal(set) var serverStatus: ServerStatus?
    @Published public internal(set) var uiState: ServerUIState = .stopped
    @Published public internal(set) var storageGuard: StorageGuardResult = .ok
    @Published public internal(set) var discoveredExecutable: ExecutableLocator.DiscoveryResult?
    @Published public private(set) var internalVolume: StorageVolume?
    @Published public private(set) var externalVolumes: [StorageVolume] = []
    @Published public private(set) var downloadStatuses: [String: LocalDownloadStatus] = [:]
    @Published public private(set) var swiftOverlayStatuses: [String: LocalDownloadStatus] = [:]
    @Published public private(set) var hasReusableSwiftOverlay = false
    @Published public private(set) var offlinePromptCacheStats = DiskPromptCacheStats(usedBytes: 0, snapshotCount: 0)
    @Published public private(set) var isLaunchAgentLoaded = false
    @Published public internal(set) var tailscaleState = TailscaleServeState.unavailable
    @Published public internal(set) var isTailscaleActionInFlight = false
    @Published public internal(set) var isActionInFlight = false
    @Published public internal(set) var transientNotice: String?
    @Published public internal(set) var logLines: [String] = []
    @Published public internal(set) var isManagingOwnProcess = false

    public var onUIStateChange: ((ServerUIState) -> Void)?

    private let configStore: ConfigStore
    private let logger = Logger(subsystem: AppPaths.bundleIdentifier, category: "ServerManager")
    let urlSession: URLSession

    var managedProcess: Process?
    var managedLogHandle: FileHandle?
    var intentionalStop = false
    var pollingTask: Task<Void, Never>?
    var noticeTask: Task<Void, Never>?
    var capacityUpdateTask: Task<Void, Never>?
    var isEditingCapacity = false
    var lastConfigModDate: Date?
    var serviceRunSupportCache: [String: Bool] = [:]
    var launchGraceDeadline: Date?

    public init(configStore: ConfigStore = ConfigStore()) {
        self.configStore = configStore
        let loadedConfig = configStore.load()
        let detectedHardware = HardwareProfile.current()
        let rec = ModelCatalog.recommend(for: detectedHardware, swiftOverlay: false)
        let swiftRec = ModelCatalog.recommend(for: detectedHardware, swiftOverlay: true)
        let m5Rec = ModelCatalog.recommendMistral5(for: detectedHardware)

        self.config = loadedConfig
        self.lastConfigModDate = configStore.modificationDate()
        self.hardware = detectedHardware
        self.recommendation = rec
        self.swiftRecommendation = swiftRec
        self.mistral5Recommendation = m5Rec

        let sessionConfig = URLSessionConfiguration.ephemeral
        sessionConfig.timeoutIntervalForRequest = 1.5
        sessionConfig.timeoutIntervalForResource = 3.0
        sessionConfig.waitsForConnectivity = false
        self.urlSession = URLSession(configuration: sessionConfig)
    }

    /// Initializes hardware/volume/cache state, starts adaptive polling, and optionally auto-starts the server.
    public func bootstrap() {
        refreshEnvironment()
        startPollingLoop()

        Task {
            await pollStatusOnce()
            await refreshLaunchAgentState()
            await refreshTailscaleState()
            if config.onboardingCompleted && config.autoStartServer && !uiState.isRunningOrTransitioning {
                if storageGuard.isOK && discoveredExecutable != nil {
                    await loadModel()
                }
            }
        }
    }

    // MARK: - Config & Environment

    public func saveConfig() {
        do {
            try configStore.save(config)
            lastConfigModDate = configStore.modificationDate()
        } catch {
            logger.error("Failed to save config.json: \(error.localizedDescription, privacy: .public)")
            showNotice("Could not save config: \(error.localizedDescription)")
        }
        evaluateStorageGuard()
        refreshExecutable()
        refreshOfflineCacheAndDownloads()
    }

    public func reloadConfigFromDisk() {
        config = configStore.load()
        lastConfigModDate = configStore.modificationDate()
        refreshEnvironment()
    }

    /// Reloads `config.json` if an external CLI command updated it on disk.
    public func syncConfigIfChangedExternally() {
        guard !isEditingCapacity, !isActionInFlight, capacityUpdateTask == nil else {
            return
        }
        guard let diskDate = configStore.modificationDate() else { return }
        if lastConfigModDate == nil || diskDate > lastConfigModDate! {
            let loaded = configStore.load()
            lastConfigModDate = diskDate
            if loaded != config {
                config = loaded
                evaluateStorageGuard()
                refreshOfflineCacheAndDownloads()
            }
        }
    }

    public func refreshEnvironment() {
        refreshVolumes()
        evaluateStorageGuard()
        refreshExecutable()
        refreshOfflineCacheAndDownloads()
        Task {
            await refreshLaunchAgentState()
        }
    }

    public func refreshVolumes() {
        let discovered = VolumeInspector.discoverVolumes()
        internalVolume = discovered.internalVolume
        externalVolumes = discovered.externalVolumes
        evaluateStorageGuard()
    }

    public func evaluateStorageGuard() {
        let result = VolumeInspector.validateStorage(for: config)
        storageGuard = result
        if !uiState.isRunningOrTransitioning {
            switch result {
            case .ok:
                if case .driveUnplugged = uiState {
                    updateUIState(.stopped)
                }
            case .driveUnplugged(let volumeName, _):
                updateUIState(.driveUnplugged(volumeName: volumeName, detail: result.userMessage ?? "External drive unplugged."))
            case .internalDiskBlocked:
                break
            }
        }
    }

    public func refreshExecutable() {
        let configured = config.lamq6Bin
        Task.detached(priority: .utility) {
            let found = ExecutableLocator.locate(configuredPath: configured)
            await MainActor.run { [weak self] in
                self?.discoveredExecutable = found
            }
        }
    }

    public func recommendation(swiftOverlay: Bool) -> ModelRecommendation {
        swiftOverlay ? swiftRecommendation : recommendation
    }

    public func recommendation(for family: ModelFamily, swiftOverlay: Bool = false) -> ModelRecommendation {
        switch family {
        case .qwen4:
            return recommendation(swiftOverlay: swiftOverlay)
        case .mistral5:
            return mistral5Recommendation
        }
    }

    public func isTierDownloaded(_ tier: ModelTier, swiftOverlay: Bool) -> Bool {
        guard downloadStatuses[tier.repoId]?.isAvailableLocally == true else {
            return false
        }
        if tier.effectiveSwiftOverlay(swiftOverlay) {
            return swiftOverlayStatuses[tier.repoId]?.isAvailableLocally == true
        }
        return true
    }

    public func refreshOfflineCacheAndDownloads() {
        let hfHomeURL = ModelCatalog.resolvedHuggingFaceHome(configuredHfHome: config.hfHome)
        let configuredModel = config.model
        let fullTable = config.fullTable
        let cacheDir = config.promptCacheDir

        Task.detached(priority: .utility) {
            var statuses: [String: LocalDownloadStatus] = [:]
            var swiftStatuses: [String: LocalDownloadStatus] = [:]
            for tier in ModelCatalog.allCatalogTiers {
                let effectiveRepo = tier.effectiveRepoId(fullTable: fullTable)
                let status = ModelCatalog.localDownloadStatus(for: effectiveRepo, hfHome: hfHomeURL)
                statuses[tier.repoId] = status
                if effectiveRepo != tier.repoId && !status.isAvailableLocally {
                    // Also check compact repo if FullTable isn't downloaded yet.
                    statuses[effectiveRepo] = status
                }
                if tier.supportsSwiftOverlay {
                    swiftStatuses[tier.repoId] = ModelCatalog.localSwiftOverlayStatus(for: effectiveRepo, hfHome: hfHomeURL)
                }
            }
            if !configuredModel.isEmpty && statuses[configuredModel] == nil {
                statuses[configuredModel] = ModelCatalog.localDownloadStatus(for: configuredModel, hfHome: hfHomeURL)
            }
            let reusableSwift = ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: hfHomeURL)

            let cacheStats: DiskPromptCacheStats
            if let cacheDir, !cacheDir.isEmpty {
                let expanded = AppPaths.expandPath(cacheDir)
                if let ext = VolumeInspector.externalVolumeRoot(for: expanded),
                   !VolumeInspector.isMountPointMounted(ext.mountRoot)
                {
                    cacheStats = DiskPromptCacheStats(usedBytes: 0, snapshotCount: 0)
                } else {
                    cacheStats = VolumeInspector.inspectPromptCacheDirectory(at: expanded)
                }
            } else {
                cacheStats = DiskPromptCacheStats(usedBytes: 0, snapshotCount: 0)
            }

            await MainActor.run { [weak self] in
                self?.downloadStatuses = statuses
                self?.swiftOverlayStatuses = swiftStatuses
                self?.hasReusableSwiftOverlay = reusableSwift
                self?.offlinePromptCacheStats = cacheStats
            }
        }
    }

    public func refreshLaunchAgentState() async {
        let uid = getuid()
        let label = AppPaths.launchAgentLabel
        let result = await Self.runCommand(
            executablePath: "/bin/launchctl",
            arguments: ["print", "gui/\(uid)/\(label)"]
        )
        isLaunchAgentLoaded = (result.exitCode == 0)
    }
}
