import AnvilCore
import AnvilEngine
import Darwin
import Foundation

// MARK: - Live Settings Models

/// Partial live settings update accepted by `PATCH /v1/settings` and `POST /v1/settings`.
public struct SettingsPatch: Sendable {
    /// Optional GPU duty-cycle capacity override (`20...100`).
    public let capacity: Int?

    /// Optional default reasoning effort level.
    public let reasoningEffort: String?

    /// Optional repetition-guard toggle.
    public let repeatGuard: Bool?

    /// Clears all four sampling overrides when `true`.
    public let resetSampling: Bool

    /// Optional temperature update (`.some(nil)` clears to default).
    public let temp: Double??

    /// Optional `top_p` update (`.some(nil)` clears to default).
    public let topP: Double??

    /// Optional `top_k` update (`.some(nil)` clears to default).
    public let topK: Int??

    /// Optional `min_p` update (`.some(nil)` clears to default).
    public let minP: Double??

    /// Optional default max completion tokens (`.some(nil)` clears to default).
    public let maxTokens: Int??

    /// Optional default RNG seed (`.some(nil)` clears to default).
    public let seed: UInt64??

    /// Optional runtime context length override.
    public let contextLength: Int?

    /// Creates a `SettingsPatch`.
    public init(
        capacity: Int? = nil,
        reasoningEffort: String? = nil,
        repeatGuard: Bool? = nil,
        resetSampling: Bool = false,
        temp: Double?? = nil,
        topP: Double?? = nil,
        topK: Int?? = nil,
        minP: Double?? = nil,
        maxTokens: Int?? = nil,
        seed: UInt64?? = nil,
        contextLength: Int? = nil
    ) {
        self.capacity = capacity
        self.reasoningEffort = reasoningEffort
        self.repeatGuard = repeatGuard
        self.resetSampling = resetSampling
        self.temp = temp
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.maxTokens = maxTokens
        self.seed = seed
        self.contextLength = contextLength
    }
}

/// JSON payload returned by `GET /v1/settings` and `PATCH /v1/settings`.
public struct LiveSettingsSnapshot: Codable, Equatable, Sendable {
    public let capacity: Int
    public let reasoningEffort: String
    public let repeatGuard: Bool
    public let temp: Double?
    public let topP: Double?
    public let topK: Int?
    public let minP: Double?
    public let maxTokens: Int?
    public let seed: UInt64?
    public let contextLength: Int

    enum CodingKeys: String, CodingKey {
        case capacity
        case reasoningEffort = "reasoning_effort"
        case repeatGuard = "repeat_guard"
        case temp
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case maxTokens = "max_tokens"
        case seed
        case contextLength = "context_length"
    }

    /// Creates a live settings snapshot.
    public init(
        capacity: Int,
        reasoningEffort: String,
        repeatGuard: Bool,
        temp: Double?,
        topP: Double?,
        topK: Int?,
        minP: Double?,
        maxTokens: Int?,
        seed: UInt64?,
        contextLength: Int
    ) {
        self.capacity = capacity
        self.reasoningEffort = reasoningEffort
        self.repeatGuard = repeatGuard
        self.temp = temp
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.maxTokens = maxTokens
        self.seed = seed
        self.contextLength = contextLength
    }
}

/// Active inference defaults snapshotted when beginning a generation request.
public struct InferenceDefaults: Sendable {
    public let reasoningEffort: String
    public let temp: Float
    public let topP: Float
    public let topK: Int
    public let minP: Float
    public let maxTokens: Int
    public let seed: UInt64?
    public let usePromptCache: Bool

    public init(
        reasoningEffort: String,
        temp: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        maxTokens: Int,
        seed: UInt64?,
        usePromptCache: Bool
    ) {
        self.reasoningEffort = reasoningEffort
        self.temp = temp
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.maxTokens = maxTokens
        self.seed = seed
        self.usePromptCache = usePromptCache
    }
}

// MARK: - Server State Actor

/// Actor coordinating Anvil server lifecycle, active inference backend, settings, profiles, and telemetry.
public actor ServerState {
    /// Non-content telemetry ring buffer.
    public let telemetry: TelemetryRecorder

    /// Whether mutating management routes are enabled on this server instance.
    public let managementEnabled: Bool

    /// Whether prompt caching is permitted (disabled when auth is required or bound non-loopback).
    public let promptCachingAllowed: Bool

    private let startedAt: ContinuousClock.Instant
    private let configurationStore: ConfigurationStore?
    private let systemMemoryProvider: @Sendable () -> SystemMemoryStatus
    private let maxConcurrentInference: Int

    private var phase: ServerPhase
    private var lastError: String?
    private var targetModel: String?
    private var backend: (any InferenceBackend)?
    private var configuration: AnvilConfiguration
    private var downloadStatus: DownloadStatus
    private var boundHost: String
    private var boundPort: Int
    private var repeatGuard: Bool = true
    private var minP: Double?
    private var defaultMaxTokens: Int?
    private var defaultSeed: UInt64?
    private var activeInferenceSlots: Int = 0

    /// Creates a `ServerState` actor.
    public init(
        configuration: AnvilConfiguration,
        configurationStore: ConfigurationStore? = nil,
        telemetry: TelemetryRecorder = TelemetryRecorder(),
        managementEnabled: Bool = true,
        promptCachingAllowed: Bool = true,
        maxConcurrentInference: Int = 1,
        initialPhase: ServerPhase = .starting,
        systemMemoryProvider: @escaping @Sendable () -> SystemMemoryStatus = SystemMemoryMonitor.snapshot
    ) {
        self.configuration = configuration
        self.configurationStore = configurationStore
        self.telemetry = telemetry
        self.managementEnabled = managementEnabled
        self.promptCachingAllowed = promptCachingAllowed
        self.maxConcurrentInference = max(1, maxConcurrentInference)
        self.phase = initialPhase
        self.downloadStatus = DownloadStatus()
        self.boundHost = configuration.host
        self.boundPort = configuration.port
        self.startedAt = ContinuousClock.now
        self.systemMemoryProvider = systemMemoryProvider
    }

    // MARK: - Lifecycle & Binding

    /// Records the actual bound socket host and port after `HTTPTransport.start()`.
    public func setBoundAddress(_ address: ServerAddress) {
        self.boundHost = address.host
        self.boundPort = address.port
    }

    /// Returns the current lifecycle phase.
    public func currentPhase() -> ServerPhase {
        phase
    }

    /// Returns the current `AnvilConfiguration`.
    public func currentConfiguration() -> AnvilConfiguration {
        configuration
    }

    /// Returns the currently loaded `InferenceBackend`, if any.
    public func activeBackend() -> (any InferenceBackend)? {
        backend
    }

    /// Returns `true` if a model transition or generation request is currently in flight.
    public func isBusyOrTransitioning() -> Bool {
        activeInferenceSlots > 0 || phase.isTransitioning
    }

    /// Updates lifecycle phase, optional error string, and optional target model name.
    public func setPhase(
        _ newPhase: ServerPhase,
        error: String? = nil,
        targetModel: String? = nil
    ) {
        self.phase = newPhase
        self.lastError = error
        self.targetModel = targetModel
        if newPhase != .downloading {
            self.downloadStatus = DownloadStatus()
        }
    }

    /// Updates live checkpoint download progress and sets phase to `.downloading` when active.
    public func updateDownload(_ status: DownloadStatus) {
        self.downloadStatus = status
        if status.active && phase != .downloading {
            self.phase = .downloading
        }
    }

    /// Installs a freshly loaded `InferenceBackend` and transitions the server to `.ready`.
    public func installBackend(
        _ newBackend: any InferenceBackend,
        configuration updatedConfiguration: AnvilConfiguration
    ) async {
        let previous = self.backend
        self.backend = newBackend
        self.configuration = updatedConfiguration
        self.downloadStatus = DownloadStatus()
        self.targetModel = nil
        self.lastError = nil
        self.phase = .ready
        _ = await newBackend.setCapacity(updatedConfiguration.capacity)
        if let previous, previous !== newBackend {
            await previous.close()
        }
    }

    /// Unloads the currently loaded backend and transitions the server to `.unloaded`.
    public func unloadBackend() async throws -> Int64 {
        guard !isBusyOrTransitioning() else {
            throw AnvilEngineError.serverBusy
        }
        guard let existing = backend else {
            phase = .unloaded
            return 0
        }
        phase = .unloading
        let beforeMemory = await existing.memoryStatus()
        self.backend = nil
        await existing.close()
        phase = .unloaded
        targetModel = nil
        lastError = nil
        return beforeMemory.activeBytes
    }

    // MARK: - Inference Slot Coordination

    /// Acquires an inference slot and returns the active backend plus current generation defaults.
    public func acquireInference() async throws -> (backend: any InferenceBackend, defaults: InferenceDefaults) {
        if phase == .unloaded {
            throw AnvilEngineError.engineUnloaded
        }
        if phase != .ready {
            throw AnvilEngineError.serverBusy
        }
        guard let backend else {
            throw AnvilEngineError.engineUnloaded
        }
        guard activeInferenceSlots < maxConcurrentInference else {
            throw AnvilEngineError.serverBusy
        }

        activeInferenceSlots += 1
        await telemetry.beginRequest()

        let defaults = InferenceDefaults(
            reasoningEffort: configuration.reasoningEffort,
            temp: Float(configuration.temp ?? 0.0),
            topP: Float(configuration.topP ?? 1.0),
            topK: configuration.topK ?? 0,
            minP: Float(minP ?? 0.0),
            maxTokens: defaultMaxTokens ?? 1024,
            seed: defaultSeed,
            usePromptCache: promptCachingAllowed
        )
        return (backend, defaults)
    }

    /// Releases an inference slot and records optional non-content `RequestMetric` telemetry.
    public func releaseInference(metric: RequestMetric?) async {
        activeInferenceSlots = max(0, activeInferenceSlots - 1)
        await telemetry.endRequest()
        if let metric {
            await telemetry.record(metric)
        }
    }

    // MARK: - Capacity, Cache, Settings & Profiles

    /// Returns the active GPU duty-cycle capacity percentage.
    public func currentCapacity() async -> Int {
        if let backend {
            return await backend.currentCapacity()
        }
        return configuration.capacity
    }

    /// Updates live GPU duty-cycle capacity (`20...100` snapped to 10% increments) and persists config.
    public func setCapacity(_ requested: Int) async -> Int {
        let normalized = AnvilConfiguration.normalizedCapacity(requested)
        configuration.capacity = normalized
        let applied: Int
        if let backend {
            applied = await backend.setCapacity(normalized)
        } else {
            applied = normalized
        }
        configuration.capacity = applied
        try? await configurationStore?.save(configuration)
        return applied
    }

    /// Clears disk and in-memory prompt caches via the active backend or offline directory inspection.
    public func clearPromptCache() async throws -> CacheClearResponse {
        guard activeInferenceSlots == 0 else {
            throw AnvilEngineError.serverBusy
        }
        if let backend {
            return try await backend.clearPromptCache()
        }
        if let dir = configuration.promptCacheDir, !dir.isEmpty {
            return try VolumeInspector.clearPromptCacheDirectory(at: dir)
        }
        return CacheClearResponse(clearedBytes: 0, removedFiles: 0)
    }

    /// Returns current live settings without reloading model weights.
    public func settingsSnapshot() async -> LiveSettingsSnapshot {
        let cap = await currentCapacity()
        return LiveSettingsSnapshot(
            capacity: cap,
            reasoningEffort: configuration.reasoningEffort,
            repeatGuard: repeatGuard,
            temp: configuration.temp,
            topP: configuration.topP,
            topK: configuration.topK,
            minP: minP,
            maxTokens: defaultMaxTokens,
            seed: defaultSeed,
            contextLength: backend?.contextLength ?? configuration.context
        )
    }

    /// Applies partial live settings updates without unloading weights.
    public func applySettingsPatch(_ patch: SettingsPatch) async throws -> LiveSettingsSnapshot {
        if let cap = patch.capacity {
            _ = await setCapacity(cap)
        }
        if let effort = patch.reasoningEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !effort.isEmpty
        {
            configuration.reasoningEffort = effort
        }
        if let guardFlag = patch.repeatGuard {
            repeatGuard = guardFlag
        }
        if patch.resetSampling {
            configuration.temp = nil
            configuration.topP = nil
            configuration.topK = nil
            minP = nil
        }
        if let tempUpdate = patch.temp {
            configuration.temp = tempUpdate
        }
        if let topPUpdate = patch.topP {
            configuration.topP = topPUpdate
        }
        if let topKUpdate = patch.topK {
            configuration.topK = topKUpdate
        }
        if let minPUpdate = patch.minP {
            minP = minPUpdate
        }
        if let maxTokensUpdate = patch.maxTokens {
            defaultMaxTokens = maxTokensUpdate.map { max(1, $0) }
        }
        if let seedUpdate = patch.seed {
            defaultSeed = seedUpdate
        }
        if let ctx = patch.contextLength, ctx > 0 {
            configuration.context = ctx
        }
        try? await configurationStore?.save(configuration)
        return await settingsSnapshot()
    }

    /// Lists saved profiles and the currently active profile ID.
    public func listProfiles() -> (profiles: [ServerProfile], activeProfile: String?) {
        (configuration.profiles, configuration.activeProfile)
    }

    /// Inserts or replaces a profile and persists shared configuration when a store is attached.
    public func upsertProfile(_ profile: ServerProfile) async throws -> ServerProfile {
        configuration.upsertProfile(profile)
        try await configurationStore?.save(configuration)
        return profile
    }

    /// Deletes a saved profile by slug ID, returning `true` if a profile was removed.
    public func deleteProfile(id: String) async throws -> Bool {
        guard !isBusyOrTransitioning() else {
            throw AnvilEngineError.serverBusy
        }
        let slug = ServerProfile.normalizeId(id)
        let existed = configuration.profiles.contains { $0.id == slug }
        guard existed else { return false }
        configuration.deleteProfile(id: slug)
        try await configurationStore?.save(configuration)
        return true
    }

    /// Applies a saved profile to `configuration` and returns the updated configuration.
    public func applyProfileToConfiguration(id: String) async throws -> (profile: ServerProfile, config: AnvilConfiguration)? {
        guard !isBusyOrTransitioning() else {
            throw AnvilEngineError.serverBusy
        }
        guard let profile = configuration.findProfile(id) else {
            return nil
        }
        configuration.applyProfile(profile)
        try await configurationStore?.save(configuration)
        return (profile, configuration)
    }

    /// Updates the stored configuration directly (used before initiating a model load).
    public func updateConfiguration(_ updated: AnvilConfiguration) async {
        configuration = updated
        try? await configurationStore?.save(updated)
    }

    // MARK: - Status Payload Builder

    /// Builds the exact `AnvilCore.ServerStatus` payload returned by `GET /v1/status`.
    public func buildServerStatus() async -> ServerStatus {
        let elapsed = startedAt.duration(to: .now)
        let uptimeSeconds = Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18

        let telemetrySnap = await telemetry.snapshot()
        let activeBackendRef = backend
        let currentCap = await currentCapacity()

        let memoryStatus: MemoryStatus?
        let promptCacheStatus: PromptCacheStatus
        let aneDispatches: Int?

        if let activeBackendRef {
            memoryStatus = await activeBackendRef.memoryStatus()
            promptCacheStatus = await activeBackendRef.promptCacheStatus()
            aneDispatches = await activeBackendRef.aneDispatchCount()
        } else {
            memoryStatus = nil
            aneDispatches = nil
            if let dir = configuration.promptCacheDir, !dir.isEmpty {
                let offlineStats = VolumeInspector.inspectPromptCacheDirectory(at: dir)
                promptCacheStatus = PromptCacheStatus(
                    enabled: promptCachingAllowed,
                    dir: dir,
                    budgetGb: configuration.promptCacheGb,
                    usedBytes: offlineStats.usedBytes,
                    snapshotCount: offlineStats.snapshotCount,
                    memoryEntries: 0
                )
            } else {
                promptCacheStatus = PromptCacheStatus(
                    enabled: false,
                    dir: nil,
                    budgetGb: configuration.promptCacheGb
                )
            }
        }

        let coarseStatus: String = {
            switch phase {
            case .ready: return "ready"
            case .unloaded: return "unloaded"
            case .error: return "error"
            case .starting, .downloading, .loading, .warmingUp, .unloading, .unknown:
                return "loading"
            }
        }()

        let family = activeBackendRef?.family ?? configuration.modelFamily
        let availableEfforts: [String] = {
            switch family {
            case .qwen4: return ["off", "low", "medium", "high", "xhigh"]
            case .mistral5: return ["low", "high", "max"]
            case .glimmer: return ["low", "medium", "high", "xhigh"]
            }
        }()

        let resolvedDrafter = activeBackendRef?.drafterName ?? configuration.drafter
        let mtpEnabled: Bool = {
            guard let resolvedDrafter, !resolvedDrafter.isEmpty else { return false }
            return resolvedDrafter.lowercased() != "none"
        }()

        let servedModelId: String? = {
            if let activeBackendRef {
                return activeBackendRef.modelId
            }
            return phase == .unloaded ? nil : configuration.effectiveServedModelId
        }()

        return ServerStatus(
            status: coarseStatus,
            phase: phase,
            error: lastError,
            pid: Int(getpid()),
            uptimeSeconds: (uptimeSeconds * 100.0).rounded() / 100.0,
            model: activeBackendRef?.modelRef ?? configuration.model,
            modelId: servedModelId,
            modelPath: activeBackendRef?.modelPath,
            targetModel: targetModel,
            activeProfile: configuration.activeProfile,
            format: activeBackendRef?.format,
            swiftOverlay: configuration.swiftOverlay,
            preset: configuration.preset,
            routerMode: configuration.routerMode,
            drafter: resolvedDrafter,
            reasoningEffort: configuration.reasoningEffort,
            availableReasoningEfforts: availableEfforts,
            visionSupported: false,
            managementEnabled: managementEnabled,
            deviceName: activeBackendRef?.deviceName ?? HardwareProfile.current().chipName,
            host: boundHost,
            port: boundPort,
            contextLength: activeBackendRef?.contextLength ?? configuration.context,
            kvMode: activeBackendRef?.kvMode ?? configuration.globalKv,
            embedMode: nil,
            prefillChunk: nil,
            mtpEnabled: mtpEnabled,
            capacity: currentCap,
            busy: telemetrySnap.activeRequests > 0,
            activeRequests: telemetrySnap.activeRequests,
            requestsServed: telemetrySnap.requestsServed,
            lastGenerationTps: telemetrySnap.lastGenerationTps,
            lastPrefillTps: telemetrySnap.lastPrefillTps,
            aneDispatches: aneDispatches,
            memory: memoryStatus,
            systemMemory: systemMemoryProvider(),
            promptCache: promptCacheStatus,
            download: downloadStatus,
            recentRequests: telemetrySnap.recentRequests
        )
    }
}
