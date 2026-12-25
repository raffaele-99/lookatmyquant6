import Foundation

/// Lifecycle phases returned by `GET /v1/status`.
public enum ServerPhase: String, Codable, Equatable, Sendable, CaseIterable {
    case starting
    case downloading
    case loading
    case warmingUp = "warming_up"
    case ready
    case unloading
    case unloaded
    case error
    case unknown

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = (try? container.decode(String.self)) ?? ""
        self = ServerPhase(rawValue: raw) ?? .unknown
    }
}

public struct MemoryStatus: Codable, Equatable, Sendable {
    public let activeBytes: Int64
    public let peakBytes: Int64
    public let cacheBytes: Int64
    public let systemTotalBytes: Int64
    public let recommendedWorkingSetBytes: Int64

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
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.activeBytes = try c.decodeIfPresent(Int64.self, forKey: .activeBytes) ?? 0
        self.peakBytes = try c.decodeIfPresent(Int64.self, forKey: .peakBytes) ?? 0
        self.cacheBytes = try c.decodeIfPresent(Int64.self, forKey: .cacheBytes) ?? 0
        self.systemTotalBytes = try c.decodeIfPresent(Int64.self, forKey: .systemTotalBytes) ?? 0
        self.recommendedWorkingSetBytes = try c.decodeIfPresent(Int64.self, forKey: .recommendedWorkingSetBytes) ?? 0
    }

    /// Fraction of recommended working set (or total system memory if unavailable) currently active.
    public var workingSetUtilization: Double {
        let denom = recommendedWorkingSetBytes > 0 ? recommendedWorkingSetBytes : systemTotalBytes
        guard denom > 0 else { return 0 }
        return min(1.0, max(0.0, Double(activeBytes) / Double(denom)))
    }
}

public struct PromptCacheStatus: Codable, Equatable, Sendable {
    public let enabled: Bool
    public let dir: String?
    public let budgetGb: Double
    public let usedBytes: Int64
    public let snapshotCount: Int
    public let memoryEntries: Int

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
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        self.dir = try c.decodeIfPresent(String.self, forKey: .dir)
        self.budgetGb = try c.decodeIfPresent(Double.self, forKey: .budgetGb) ?? 20.0
        self.usedBytes = try c.decodeIfPresent(Int64.self, forKey: .usedBytes) ?? 0
        self.snapshotCount = try c.decodeIfPresent(Int.self, forKey: .snapshotCount) ?? 0
        self.memoryEntries = try c.decodeIfPresent(Int.self, forKey: .memoryEntries) ?? 0
    }

    public var budgetBytes: Int64 {
        Int64(max(0.0, budgetGb) * 1_073_741_824.0)
    }

    public var utilization: Double {
        guard budgetBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedBytes) / Double(budgetBytes)))
    }
}

public struct DownloadStatus: Codable, Equatable, Sendable {
    public let active: Bool
    public let completedBytes: Int64
    public let totalBytes: Int64
    public let currentFile: String?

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
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.active = try c.decodeIfPresent(Bool.self, forKey: .active) ?? false
        self.completedBytes = try c.decodeIfPresent(Int64.self, forKey: .completedBytes) ?? 0
        self.totalBytes = try c.decodeIfPresent(Int64.self, forKey: .totalBytes) ?? 0
        self.currentFile = try c.decodeIfPresent(String.self, forKey: .currentFile)
    }

    public var progress: Double? {
        guard totalBytes > 0 else { return nil }
        return min(1.0, max(0.0, Double(completedBytes) / Double(totalBytes)))
    }
}

/// Decoded payload from `GET http://<host>:<port>/v1/status`.
public struct ServerStatus: Codable, Equatable, Sendable {
    public let status: String
    public let phase: ServerPhase
    public let error: String?
    public let pid: Int?
    public let uptimeSeconds: Double
    public let model: String?
    public let modelId: String?
    public let modelPath: String?
    public let activeProfile: String?
    public let format: String?
    public let swiftOverlay: Bool
    public let preset: String?
    public let drafter: String?
    public let deviceName: String?
    public let host: String?
    public let port: Int?
    public let contextLength: Int?
    public let kvMode: String?
    public let embedMode: String?
    public let prefillChunk: Int?
    public let mtpEnabled: Bool?
    public let capacity: Int?
    public let busy: Bool
    public let activeRequests: Int
    public let requestsServed: Int
    public let lastGenerationTps: Double?
    public let memory: MemoryStatus?
    public let promptCache: PromptCacheStatus?
    public let download: DownloadStatus?

    public init(
        status: String = "unknown",
        phase: ServerPhase = .unknown,
        error: String? = nil,
        pid: Int? = nil,
        uptimeSeconds: Double = 0,
        model: String? = nil,
        modelId: String? = nil,
        modelPath: String? = nil,
        activeProfile: String? = nil,
        format: String? = nil,
        swiftOverlay: Bool = false,
        preset: String? = nil,
        drafter: String? = nil,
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
        memory: MemoryStatus? = nil,
        promptCache: PromptCacheStatus? = nil,
        download: DownloadStatus? = nil
    ) {
        self.status = status
        self.phase = phase
        self.error = error
        self.pid = pid
        self.uptimeSeconds = uptimeSeconds
        self.model = model
        self.modelId = modelId
        self.modelPath = modelPath
        self.activeProfile = activeProfile
        self.format = format
        self.swiftOverlay = swiftOverlay
        self.preset = preset
        self.drafter = drafter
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
        self.memory = memory
        self.promptCache = promptCache
        self.download = download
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
        case activeProfile = "active_profile"
        case format
        case swiftOverlay = "swift_overlay"
        case preset
        case drafter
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
        case memory
        case promptCache = "prompt_cache"
        case download
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedStatus = try c.decodeIfPresent(String.self, forKey: .status) ?? "unknown"
        self.status = decodedStatus
        if let explicitPhase = try c.decodeIfPresent(ServerPhase.self, forKey: .phase) {
            self.phase = explicitPhase
        } else {
            self.phase = ServerPhase(rawValue: decodedStatus) ?? .unknown
        }
        self.error = try c.decodeIfPresent(String.self, forKey: .error)
        self.pid = try c.decodeIfPresent(Int.self, forKey: .pid)
        self.uptimeSeconds = try c.decodeIfPresent(Double.self, forKey: .uptimeSeconds) ?? 0
        self.model = try c.decodeIfPresent(String.self, forKey: .model)
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId)
        self.modelPath = try c.decodeIfPresent(String.self, forKey: .modelPath)
        self.activeProfile = try c.decodeIfPresent(String.self, forKey: .activeProfile)
        self.format = try c.decodeIfPresent(String.self, forKey: .format)
        self.swiftOverlay = try c.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? false
        self.preset = try c.decodeIfPresent(String.self, forKey: .preset)
        self.drafter = try c.decodeIfPresent(String.self, forKey: .drafter)
        self.deviceName = try c.decodeIfPresent(String.self, forKey: .deviceName)
        self.host = try c.decodeIfPresent(String.self, forKey: .host)
        self.port = try c.decodeIfPresent(Int.self, forKey: .port)
        self.contextLength = try c.decodeIfPresent(Int.self, forKey: .contextLength) ?? nil
        self.kvMode = try c.decodeIfPresent(String.self, forKey: .kvMode)
        self.embedMode = try c.decodeIfPresent(String.self, forKey: .embedMode)
        self.prefillChunk = try c.decodeIfPresent(Int.self, forKey: .prefillChunk)
        self.mtpEnabled = try c.decodeIfPresent(Bool.self, forKey: .mtpEnabled)
        self.capacity = try c.decodeIfPresent(Int.self, forKey: .capacity)
        self.busy = try c.decodeIfPresent(Bool.self, forKey: .busy) ?? false
        self.activeRequests = try c.decodeIfPresent(Int.self, forKey: .activeRequests) ?? 0
        self.requestsServed = try c.decodeIfPresent(Int.self, forKey: .requestsServed) ?? 0
        self.lastGenerationTps = try c.decodeIfPresent(Double.self, forKey: .lastGenerationTps)
        self.memory = try c.decodeIfPresent(MemoryStatus.self, forKey: .memory)
        self.promptCache = try c.decodeIfPresent(PromptCacheStatus.self, forKey: .promptCache)
        self.download = try c.decodeIfPresent(DownloadStatus.self, forKey: .download)
    }
}

/// Decoded payload from `POST http://<host>:<port>/v1/cache/clear`.
public struct CacheClearResponse: Codable, Equatable, Sendable {
    public let clearedBytes: Int64
    public let removedFiles: Int

    public init(clearedBytes: Int64, removedFiles: Int) {
        self.clearedBytes = clearedBytes
        self.removedFiles = removedFiles
    }

    enum CodingKeys: String, CodingKey {
        case clearedBytes = "cleared_bytes"
        case removedFiles = "removed_files"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.clearedBytes = try c.decodeIfPresent(Int64.self, forKey: .clearedBytes) ?? 0
        self.removedFiles = try c.decodeIfPresent(Int.self, forKey: .removedFiles) ?? 0
    }
}

/// Decoded payload from `GET`/`POST http://<host>:<port>/v1/capacity`.
public struct CapacityResponse: Codable, Equatable, Sendable {
    public let capacity: Int

    public init(capacity: Int) {
        self.capacity = capacity
    }
}
