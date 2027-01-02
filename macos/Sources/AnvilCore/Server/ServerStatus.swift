import Foundation

/// Lifecycle phases returned by `GET /v1/status`.
public enum ServerPhase: String, Codable, Equatable, Sendable, CaseIterable {
    /// Server process is initializing.
    case starting
    /// Model or companion files are downloading from Hugging Face.
    case downloading
    /// Weights are loading into unified memory.
    case loading
    /// Initial Metal kernels or caches are warming up.
    case warmingUp = "warming_up"
    /// Server is ready to accept inference requests.
    case ready
    /// Model is being unloaded from unified memory.
    case unloading
    /// Server is running with no model loaded in memory.
    case unloaded
    /// Startup or model load encountered an error.
    case error
    /// Unrecognized phase value from a newer server version.
    case unknown

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = (try? container.decode(String.self)) ?? ""
        self = ServerPhase(rawValue: raw) ?? .unknown
    }

    /// Returns `true` when the server is in an active lifecycle transition.
    public var isTransitioning: Bool {
        switch self {
        case .starting, .downloading, .loading, .warmingUp, .unloading:
            return true
        case .ready, .unloaded, .error, .unknown:
            return false
        }
    }
}

/// MLX unified memory telemetry reported inside `GET /v1/status`.
public struct MemoryStatus: Codable, Equatable, Sendable {
    /// Currently active MLX array allocations in bytes.
    public let activeBytes: Int64

    /// Peak MLX memory allocation since server start in bytes.
    public let peakBytes: Int64

    /// Cached MLX buffer pool memory in bytes.
    public let cacheBytes: Int64

    /// Total physical unified memory reported by MLX in bytes.
    public let systemTotalBytes: Int64

    /// Metal recommended maximum working set size in bytes.
    public let recommendedWorkingSetBytes: Int64

    /// Creates an MLX memory telemetry snapshot.
    public init(
        activeBytes: Int64 = 0,
        peakBytes: Int64 = 0,
        cacheBytes: Int64 = 0,
        systemTotalBytes: Int64 = 0,
        recommendedWorkingSetBytes: Int64 = 0
    ) {
        self.activeBytes = activeBytes
        self.peakBytes = peakBytes
        self.cacheBytes = cacheBytes
        self.systemTotalBytes = systemTotalBytes
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
    }

    enum CodingKeys: String, CodingKey {
        case activeBytes = "active_bytes"
        case peakBytes = "peak_bytes"
        case cacheBytes = "cache_bytes"
        case systemTotalBytes = "system_total_bytes"
        case recommendedWorkingSetBytes = "recommended_working_set_bytes"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.activeBytes = try container.decodeIfPresent(Int64.self, forKey: .activeBytes) ?? 0
        self.peakBytes = try container.decodeIfPresent(Int64.self, forKey: .peakBytes) ?? 0
        self.cacheBytes = try container.decodeIfPresent(Int64.self, forKey: .cacheBytes) ?? 0
        self.systemTotalBytes = try container.decodeIfPresent(Int64.self, forKey: .systemTotalBytes) ?? 0
        self.recommendedWorkingSetBytes = try container.decodeIfPresent(Int64.self, forKey: .recommendedWorkingSetBytes) ?? 0
    }

    /// Fraction of the recommended working set (or total system memory if unavailable) currently active.
    public var workingSetUtilization: Double {
        let denominator = recommendedWorkingSetBytes > 0 ? recommendedWorkingSetBytes : systemTotalBytes
        guard denominator > 0 else { return 0 }
        return min(1.0, max(0.0, Double(activeBytes) / Double(denominator)))
    }
}

/// Host-wide macOS RAM, swap, and VM pressure snapshot matching `GET /v1/status` `system_memory`.
public struct SystemMemoryStatus: Codable, Equatable, Sendable {
    /// Total physical RAM in bytes.
    public let totalBytes: Int64

    /// Used RAM in bytes (App + Wired + Compressed).
    public let usedBytes: Int64

    /// Anonymous internal application memory in bytes.
    public let appBytes: Int64

    /// Wired kernel and GPU memory in bytes.
    public let wiredBytes: Int64

    /// Compressed memory footprint in bytes.
    public let compressedBytes: Int64

    /// File-backed cached and purgeable memory in bytes.
    public let cachedFilesBytes: Int64

    /// Free physical memory in bytes.
    public let freeBytes: Int64

    /// Reclaimable plus free available memory in bytes.
    public let availableBytes: Int64

    /// Total allocated swap capacity in bytes.
    public let swapTotalBytes: Int64

    /// Currently used swap space in bytes.
    public let swapUsedBytes: Int64

    /// Free swap space in bytes.
    public let swapFreeBytes: Int64

    /// XNU memory pressure level (`"normal"`, `"warning"`, `"critical"`, or `"unknown"`).
    public let pressure: String

    /// XNU memory status free percentage (`0...100`), when available.
    public let freePercent: Int?

    /// Creates a system memory telemetry snapshot.
    public init(
        totalBytes: Int64 = 0,
        usedBytes: Int64 = 0,
        appBytes: Int64 = 0,
        wiredBytes: Int64 = 0,
        compressedBytes: Int64 = 0,
        cachedFilesBytes: Int64 = 0,
        freeBytes: Int64 = 0,
        availableBytes: Int64 = 0,
        swapTotalBytes: Int64 = 0,
        swapUsedBytes: Int64 = 0,
        swapFreeBytes: Int64 = 0,
        pressure: String = "unknown",
        freePercent: Int? = nil
    ) {
        self.totalBytes = totalBytes
        self.usedBytes = usedBytes
        self.appBytes = appBytes
        self.wiredBytes = wiredBytes
        self.compressedBytes = compressedBytes
        self.cachedFilesBytes = cachedFilesBytes
        self.freeBytes = freeBytes
        self.availableBytes = availableBytes
        self.swapTotalBytes = swapTotalBytes
        self.swapUsedBytes = swapUsedBytes
        self.swapFreeBytes = swapFreeBytes
        self.pressure = pressure
        self.freePercent = freePercent
    }

    enum CodingKeys: String, CodingKey {
        case totalBytes = "total_bytes"
        case usedBytes = "used_bytes"
        case appBytes = "app_bytes"
        case wiredBytes = "wired_bytes"
        case compressedBytes = "compressed_bytes"
        case cachedFilesBytes = "cached_files_bytes"
        case freeBytes = "free_bytes"
        case availableBytes = "available_bytes"
        case swapTotalBytes = "swap_total_bytes"
        case swapUsedBytes = "swap_used_bytes"
        case swapFreeBytes = "swap_free_bytes"
        case pressure
        case freePercent = "free_percent"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.totalBytes = try container.decodeIfPresent(Int64.self, forKey: .totalBytes) ?? 0
        self.usedBytes = try container.decodeIfPresent(Int64.self, forKey: .usedBytes) ?? 0
        self.appBytes = try container.decodeIfPresent(Int64.self, forKey: .appBytes) ?? 0
        self.wiredBytes = try container.decodeIfPresent(Int64.self, forKey: .wiredBytes) ?? 0
        self.compressedBytes = try container.decodeIfPresent(Int64.self, forKey: .compressedBytes) ?? 0
        self.cachedFilesBytes = try container.decodeIfPresent(Int64.self, forKey: .cachedFilesBytes) ?? 0
        self.freeBytes = try container.decodeIfPresent(Int64.self, forKey: .freeBytes) ?? 0
        self.availableBytes = try container.decodeIfPresent(Int64.self, forKey: .availableBytes) ?? 0
        self.swapTotalBytes = try container.decodeIfPresent(Int64.self, forKey: .swapTotalBytes) ?? 0
        self.swapUsedBytes = try container.decodeIfPresent(Int64.self, forKey: .swapUsedBytes) ?? 0
        self.swapFreeBytes = try container.decodeIfPresent(Int64.self, forKey: .swapFreeBytes) ?? 0
        self.pressure = try container.decodeIfPresent(String.self, forKey: .pressure) ?? "unknown"
        self.freePercent = try container.decodeIfPresent(Int.self, forKey: .freePercent)
    }

    /// Fraction of physical RAM currently in use (`0.0...1.0`).
    public var usedFraction: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedBytes) / Double(totalBytes)))
    }

    /// Returns `true` when the system has non-zero swap usage.
    public var hasSwap: Bool {
        swapUsedBytes > 0
    }
}

/// Disk and in-memory prompt-cache telemetry reported inside `GET /v1/status`.
public struct PromptCacheStatus: Codable, Equatable, Sendable {
    /// Whether prompt caching is active.
    public let enabled: Bool

    /// Optional directory path backing the disk prompt cache.
    public let dir: String?

    /// Configured maximum disk prompt-cache budget in GB.
    public let budgetGb: Double

    /// Bytes currently occupied on disk by saved prompt-cache snapshots.
    public let usedBytes: Int64

    /// Number of saved snapshot files on disk.
    public let snapshotCount: Int

    /// Number of hot prefix cache entries retained in RAM.
    public let memoryEntries: Int

    /// Creates a prompt-cache telemetry snapshot.
    public init(
        enabled: Bool = false,
        dir: String? = nil,
        budgetGb: Double = 20.0,
        usedBytes: Int64 = 0,
        snapshotCount: Int = 0,
        memoryEntries: Int = 0
    ) {
        self.enabled = enabled
        self.dir = dir
        self.budgetGb = budgetGb
        self.usedBytes = usedBytes
        self.snapshotCount = snapshotCount
        self.memoryEntries = memoryEntries
    }

    enum CodingKeys: String, CodingKey {
        case enabled
        case dir
        case budgetGb = "budget_gb"
        case usedBytes = "used_bytes"
        case snapshotCount = "snapshot_count"
        case memoryEntries = "memory_entries"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        self.dir = try container.decodeIfPresent(String.self, forKey: .dir)
        self.budgetGb = try container.decodeIfPresent(Double.self, forKey: .budgetGb) ?? 20.0
        self.usedBytes = try container.decodeIfPresent(Int64.self, forKey: .usedBytes) ?? 0
        self.snapshotCount = try container.decodeIfPresent(Int.self, forKey: .snapshotCount) ?? 0
        self.memoryEntries = try container.decodeIfPresent(Int.self, forKey: .memoryEntries) ?? 0
    }

    /// Configured disk prompt-cache budget expressed in bytes.
    public var budgetBytes: Int64 {
        Int64(max(0.0, budgetGb) * 1_073_741_824.0)
    }

    /// Fraction of the disk prompt-cache budget currently used (`0.0...1.0`).
    public var utilization: Double {
        guard budgetBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedBytes) / Double(budgetBytes)))
    }
}

/// Active Hugging Face checkpoint download progress reported inside `GET /v1/status`.
public struct DownloadStatus: Codable, Equatable, Sendable {
    /// Whether a download is actively transferring bytes.
    public let active: Bool

    /// Bytes downloaded so far.
    public let completedBytes: Int64

    /// Total expected bytes for the download, or `0` if unknown.
    public let totalBytes: Int64

    /// Name of the file currently downloading, if reported.
    public let currentFile: String?

    /// Creates a download status snapshot.
    public init(
        active: Bool = false,
        completedBytes: Int64 = 0,
        totalBytes: Int64 = 0,
        currentFile: String? = nil
    ) {
        self.active = active
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
        self.currentFile = currentFile
    }

    enum CodingKeys: String, CodingKey {
        case active
        case completedBytes = "completed_bytes"
        case totalBytes = "total_bytes"
        case currentFile = "current_file"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.active = try container.decodeIfPresent(Bool.self, forKey: .active) ?? false
        self.completedBytes = try container.decodeIfPresent(Int64.self, forKey: .completedBytes) ?? 0
        self.totalBytes = try container.decodeIfPresent(Int64.self, forKey: .totalBytes) ?? 0
        self.currentFile = try container.decodeIfPresent(String.self, forKey: .currentFile)
    }

    /// Fractional download completion (`0.0...1.0`), or `nil` when `totalBytes` is unknown.
    public var progress: Double? {
        guard totalBytes > 0 else { return nil }
        return min(1.0, max(0.0, Double(completedBytes) / Double(totalBytes)))
    }
}

/// Per-request inference telemetry entry returned in `ServerStatus.recentRequests`.
public struct RequestMetric: Codable, Equatable, Identifiable, Sendable {
    /// Completion Unix timestamp in seconds since 1970.
    public let timestamp: Double

    /// Total prompt token count processed.
    public let promptTokens: Int

    /// Prompt tokens satisfied from the prefix or disk prompt cache.
    public let cachedTokens: Int

    /// Output tokens generated for the request.
    public let genTokens: Int

    /// Prompt prefill throughput in tokens per second, if measured.
    public let prefillTps: Double?

    /// Output decode throughput in tokens per second, if measured.
    public let decodeTps: Double?

    /// Time to first token in milliseconds, if measured.
    public let ttftMs: Double?

    /// End-to-end request duration in milliseconds, if measured.
    public let totalMs: Double?

    /// Indicates whether the request reused cached prompt KV state.
    public let cacheHit: Bool

    /// Stable identifier derived from request timestamp and token counts.
    public var id: String {
        "\(timestamp)-\(promptTokens)-\(genTokens)"
    }

    /// Completion date converted from `timestamp`.
    public var date: Date {
        Date(timeIntervalSince1970: timestamp)
    }

    /// Creates a request telemetry metric entry.
    public init(
        timestamp: Double,
        promptTokens: Int = 0,
        cachedTokens: Int = 0,
        genTokens: Int = 0,
        prefillTps: Double? = nil,
        decodeTps: Double? = nil,
        ttftMs: Double? = nil,
        totalMs: Double? = nil,
        cacheHit: Bool = false
    ) {
        self.timestamp = timestamp
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.genTokens = genTokens
        self.prefillTps = prefillTps
        self.decodeTps = decodeTps
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        self.cacheHit = cacheHit
    }

    enum CodingKeys: String, CodingKey {
        case timestamp
        case promptTokens = "prompt_tokens"
        case cachedTokens = "cached_tokens"
        case genTokens = "gen_tokens"
        case prefillTps = "prefill_tps"
        case decodeTps = "decode_tps"
        case ttftMs = "ttft_ms"
        case totalMs = "total_ms"
        case cacheHit = "cache_hit"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.timestamp = try container.decodeIfPresent(Double.self, forKey: .timestamp) ?? 0
        self.promptTokens = try container.decodeIfPresent(Int.self, forKey: .promptTokens) ?? 0
        self.cachedTokens = try container.decodeIfPresent(Int.self, forKey: .cachedTokens) ?? 0
        self.genTokens = try container.decodeIfPresent(Int.self, forKey: .genTokens) ?? 0
        self.prefillTps = try container.decodeIfPresent(Double.self, forKey: .prefillTps)
        self.decodeTps = try container.decodeIfPresent(Double.self, forKey: .decodeTps)
        self.ttftMs = try container.decodeIfPresent(Double.self, forKey: .ttftMs)
        self.totalMs = try container.decodeIfPresent(Double.self, forKey: .totalMs)
        self.cacheHit = try container.decodeIfPresent(Bool.self, forKey: .cacheHit) ?? false
    }
}

/// Decoded payload from `GET http://<host>:<port>/v1/status`.
public struct ServerStatus: Codable, Equatable, Sendable {
    /// Coarse status string (`"ready"`, `"loading"`, `"unloaded"`, or `"error"`).
    public let status: String

    /// Fine-grained lifecycle phase.
    public let phase: ServerPhase

    /// Last startup or model-load error message, if any.
    public let error: String?

    /// Operating system process ID of the server.
    public let pid: Int?

    /// Elapsed server uptime in seconds.
    public let uptimeSeconds: Double

    /// Configured or active model repository ID or local path.
    public let model: String?

    /// Advertised model identifier served over `/v1/models`.
    public let modelId: String?

    /// Resolved local filesystem path of the active checkpoint.
    public let modelPath: String?

    /// Target model being loaded during a hot-swap transition.
    public let targetModel: String?

    /// Active profile identifier, if any.
    public let activeProfile: String?

    /// Internal checkpoint format identifier (for example, `qwen4-packed-1`, `glimmer-lamq-1`).
    public let format: String?

    /// Indicates whether the Qwen4 Swift BF16 attention overlay is active.
    public let swiftOverlay: Bool

    /// Active Mistral 5 Nano residency preset, if applicable.
    public let preset: String?

    /// Active split Qwen4 router mode, if applicable.
    public let routerMode: String?

    /// Active speculative drafter identifier (`mtp`, `dflash2`, `none`, etc.).
    public let drafter: String?

    /// Active default reasoning effort level.
    public let reasoningEffort: String?

    /// Supported reasoning effort choices for the currently loaded engine.
    public let availableReasoningEfforts: [String]

    /// Whether the currently loaded engine accepts multimodal image inputs.
    public let visionSupported: Bool

    /// Whether mutating management endpoints are enabled (loopback-only by default).
    public let managementEnabled: Bool

    /// Apple Silicon device name reported by MLX.
    public let deviceName: String?

    /// Server bind host address.
    public let host: String?

    /// Server bind port.
    public let port: Int?

    /// Active context length limit in tokens.
    public let contextLength: Int?

    /// Active KV cache quantisation mode (`q8_0`, `q4_0`, `fp8`, `bf16`, `sympq_e8`).
    public let kvMode: String?

    /// Active embedding residency mode (`gpu` or `stream`).
    public let embedMode: String?

    /// Effective prefill chunk size in tokens.
    public let prefillChunk: Int?

    /// Whether speculative drafting (MTP / DFlash-2) is enabled.
    public let mtpEnabled: Bool?

    /// Current GPU duty-cycle capacity percentage (`20...100`).
    public let capacity: Int?

    /// Whether at least one inference request is currently executing.
    public let busy: Bool

    /// Number of currently active requests.
    public let activeRequests: Int

    /// Cumulative number of completed requests since server start.
    public let requestsServed: Int

    /// Decode throughput (tok/s) of the most recent completed generation.
    public let lastGenerationTps: Double?

    /// Prefill throughput (tok/s) of the most recent completed prompt evaluation.
    public let lastPrefillTps: Double?

    /// Cumulative count of Apple Neural Engine (ANE) split-prefill dispatches on Muse Glimmer 1.5.
    public let aneDispatches: Int?

    /// MLX unified memory telemetry.
    public let memory: MemoryStatus?

    /// Host-wide macOS RAM, swap, and VM pressure telemetry.
    public let systemMemory: SystemMemoryStatus?

    /// Disk and memory prompt-cache telemetry.
    public let promptCache: PromptCacheStatus?

    /// Active checkpoint download progress.
    public let download: DownloadStatus?

    /// Recent per-request timing and token metrics.
    public let recentRequests: [RequestMetric]

    /// Creates a `ServerStatus` snapshot.
    public init(
        status: String = "unknown",
        phase: ServerPhase = .unknown,
        error: String? = nil,
        pid: Int? = nil,
        uptimeSeconds: Double = 0,
        model: String? = nil,
        modelId: String? = nil,
        modelPath: String? = nil,
        targetModel: String? = nil,
        activeProfile: String? = nil,
        format: String? = nil,
        swiftOverlay: Bool = false,
        preset: String? = nil,
        routerMode: String? = nil,
        drafter: String? = nil,
        reasoningEffort: String? = nil,
        availableReasoningEfforts: [String] = [],
        visionSupported: Bool = false,
        managementEnabled: Bool = false,
        deviceName: String? = nil,
        host: String? = nil,
        port: Int? = nil,
        contextLength: Int? = nil,
        kvMode: String? = nil,
        embedMode: String? = nil,
        prefillChunk: Int? = nil,
        mtpEnabled: Bool? = nil,
        capacity: Int? = nil,
        busy: Bool = false,
        activeRequests: Int = 0,
        requestsServed: Int = 0,
        lastGenerationTps: Double? = nil,
        lastPrefillTps: Double? = nil,
        aneDispatches: Int? = nil,
        memory: MemoryStatus? = nil,
        systemMemory: SystemMemoryStatus? = nil,
        promptCache: PromptCacheStatus? = nil,
        download: DownloadStatus? = nil,
        recentRequests: [RequestMetric] = []
    ) {
        self.status = status
        self.phase = phase
        self.error = error
        self.pid = pid
        self.uptimeSeconds = uptimeSeconds
        self.model = model
        self.modelId = modelId
        self.modelPath = modelPath
        self.targetModel = targetModel
        self.activeProfile = activeProfile
        self.format = format
        self.swiftOverlay = swiftOverlay
        self.preset = preset
        self.routerMode = routerMode
        self.drafter = drafter
        self.reasoningEffort = reasoningEffort
        self.availableReasoningEfforts = availableReasoningEfforts
        self.visionSupported = visionSupported
        self.managementEnabled = managementEnabled
        self.deviceName = deviceName
        self.host = host
        self.port = port
        self.contextLength = contextLength
        self.kvMode = kvMode
        self.embedMode = embedMode
        self.prefillChunk = prefillChunk
        self.mtpEnabled = mtpEnabled
        self.capacity = capacity
        self.busy = busy
        self.activeRequests = activeRequests
        self.requestsServed = requestsServed
        self.lastGenerationTps = lastGenerationTps
        self.lastPrefillTps = lastPrefillTps
        self.aneDispatches = aneDispatches
        self.memory = memory
        self.systemMemory = systemMemory
        self.promptCache = promptCache
        self.download = download
        self.recentRequests = recentRequests
    }

    enum CodingKeys: String, CodingKey {
        case status
        case phase
        case error
        case pid
        case uptimeSeconds = "uptime_seconds"
        case model
        case modelId = "model_id"
        case modelPath = "model_path"
        case targetModel = "target_model"
        case activeProfile = "active_profile"
        case format
        case swiftOverlay = "swift_overlay"
        case preset
        case routerMode = "router_mode"
        case drafter
        case reasoningEffort = "reasoning_effort"
        case availableReasoningEfforts = "available_reasoning_efforts"
        case visionSupported = "vision_supported"
        case managementEnabled = "management_enabled"
        case deviceName = "device_name"
        case host
        case port
        case contextLength = "context_length"
        case kvMode = "kv_mode"
        case embedMode = "embed_mode"
        case prefillChunk = "prefill_chunk"
        case mtpEnabled = "mtp_enabled"
        case capacity
        case busy
        case activeRequests = "active_requests"
        case requestsServed = "requests_served"
        case lastGenerationTps = "last_generation_tps"
        case lastPrefillTps = "last_prefill_tps"
        case aneDispatches = "ane_dispatches"
        case memory
        case systemMemory = "system_memory"
        case promptCache = "prompt_cache"
        case download
        case recentRequests = "recent_requests"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedStatus = try container.decodeIfPresent(String.self, forKey: .status) ?? "unknown"
        self.status = decodedStatus
        if let explicitPhase = try container.decodeIfPresent(ServerPhase.self, forKey: .phase) {
            self.phase = explicitPhase
        } else {
            self.phase = ServerPhase(rawValue: decodedStatus) ?? .unknown
        }
        self.error = try container.decodeIfPresent(String.self, forKey: .error)
        self.pid = try container.decodeIfPresent(Int.self, forKey: .pid)
        self.uptimeSeconds = try container.decodeIfPresent(Double.self, forKey: .uptimeSeconds) ?? 0
        self.model = try container.decodeIfPresent(String.self, forKey: .model)
        self.modelId = try container.decodeIfPresent(String.self, forKey: .modelId)
        self.modelPath = try container.decodeIfPresent(String.self, forKey: .modelPath)
        self.targetModel = try container.decodeIfPresent(String.self, forKey: .targetModel)
        self.activeProfile = try container.decodeIfPresent(String.self, forKey: .activeProfile)
        self.format = try container.decodeIfPresent(String.self, forKey: .format)
        self.swiftOverlay = try container.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? false
        self.preset = try container.decodeIfPresent(String.self, forKey: .preset)
        self.routerMode = try container.decodeIfPresent(String.self, forKey: .routerMode)
        self.drafter = try container.decodeIfPresent(String.self, forKey: .drafter)
        self.reasoningEffort = try container.decodeIfPresent(String.self, forKey: .reasoningEffort)
        self.availableReasoningEfforts = try container.decodeIfPresent([String].self, forKey: .availableReasoningEfforts) ?? []
        self.visionSupported = try container.decodeIfPresent(Bool.self, forKey: .visionSupported) ?? false
        self.managementEnabled = try container.decodeIfPresent(Bool.self, forKey: .managementEnabled) ?? false
        self.deviceName = try container.decodeIfPresent(String.self, forKey: .deviceName)
        self.host = try container.decodeIfPresent(String.self, forKey: .host)
        self.port = try container.decodeIfPresent(Int.self, forKey: .port)
        self.contextLength = try container.decodeIfPresent(Int.self, forKey: .contextLength)
        self.kvMode = try container.decodeIfPresent(String.self, forKey: .kvMode)
        self.embedMode = try container.decodeIfPresent(String.self, forKey: .embedMode)
        self.prefillChunk = try container.decodeIfPresent(Int.self, forKey: .prefillChunk)
        self.mtpEnabled = try container.decodeIfPresent(Bool.self, forKey: .mtpEnabled)
        self.capacity = try container.decodeIfPresent(Int.self, forKey: .capacity)
        self.busy = try container.decodeIfPresent(Bool.self, forKey: .busy) ?? false
        self.activeRequests = try container.decodeIfPresent(Int.self, forKey: .activeRequests) ?? 0
        self.requestsServed = try container.decodeIfPresent(Int.self, forKey: .requestsServed) ?? 0
        self.lastGenerationTps = try container.decodeIfPresent(Double.self, forKey: .lastGenerationTps)
        self.lastPrefillTps = try container.decodeIfPresent(Double.self, forKey: .lastPrefillTps)
        self.aneDispatches = try container.decodeIfPresent(Int.self, forKey: .aneDispatches)
        self.memory = try container.decodeIfPresent(MemoryStatus.self, forKey: .memory)
        self.systemMemory = try container.decodeIfPresent(SystemMemoryStatus.self, forKey: .systemMemory)
        self.promptCache = try container.decodeIfPresent(PromptCacheStatus.self, forKey: .promptCache)
        self.download = try container.decodeIfPresent(DownloadStatus.self, forKey: .download)
        self.recentRequests = try container.decodeIfPresent([RequestMetric].self, forKey: .recentRequests) ?? []
    }
}

/// Decoded payload from `POST http://<host>:<port>/v1/cache/clear`.
public struct CacheClearResponse: Codable, Equatable, Sendable {
    /// Total bytes removed from the disk prompt cache.
    public let clearedBytes: Int64

    /// Number of cache files deleted.
    public let removedFiles: Int

    /// Creates a cache-clear response payload.
    public init(clearedBytes: Int64, removedFiles: Int) {
        self.clearedBytes = clearedBytes
        self.removedFiles = removedFiles
    }

    enum CodingKeys: String, CodingKey {
        case clearedBytes = "cleared_bytes"
        case removedFiles = "removed_files"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.clearedBytes = try container.decodeIfPresent(Int64.self, forKey: .clearedBytes) ?? 0
        self.removedFiles = try container.decodeIfPresent(Int.self, forKey: .removedFiles) ?? 0
    }
}

/// Decoded payload from `GET`/`POST http://<host>:<port>/v1/capacity`.
public struct CapacityResponse: Codable, Equatable, Sendable {
    /// Active GPU duty-cycle capacity percentage (`20...100`).
    public let capacity: Int

    /// Creates a capacity response payload.
    public init(capacity: Int) {
        self.capacity = capacity
    }
}

/// Result of probing `GET http://<host>:<port>/v1/models`.
public struct ModelsProbeResult: Codable, Equatable, Sendable {
    /// Whether the endpoint responded with HTTP 2xx and a valid model list.
    public let isReachable: Bool

    /// Advertised model IDs returned in the OpenAI `/v1/models` `data` array.
    public let modelIds: [String]

    /// Round-trip HTTP latency in milliseconds, when the server responded.
    public let latencyMs: Double?

    /// Diagnostic error message when the probe failed.
    public let errorMessage: String?

    /// Creates a models probe result.
    public init(
        isReachable: Bool,
        modelIds: [String] = [],
        latencyMs: Double? = nil,
        errorMessage: String? = nil
    ) {
        self.isReachable = isReachable
        self.modelIds = modelIds
        self.latencyMs = latencyMs
        self.errorMessage = errorMessage
    }
}
