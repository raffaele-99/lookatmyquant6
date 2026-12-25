import Foundation

/// Shared configuration schema stored at `~/Library/Application Support/LookAtMyQuant-6/config.json`.
/// Field names and defaults match Python `runtime_mlx/service.py` exactly.
public struct AppConfig: Codable, Equatable, Sendable {
    public static let currentSchemaVersion = 1
    public static let defaultModel = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
    public static let defaultPort = 5267
    public static let minCapacity = 20
    public static let maxCapacity = 100
    public static let capacityStep = 10
    public static let defaultCapacity = 100

    /// Clamps a capacity percentage to `20...100` and snaps it to the nearest `10%` step.
    public static func normalizedCapacity(_ value: Int) -> Int {
        let clamped = min(maxCapacity, max(minCapacity, value))
        let snapped = Int((Double(clamped) / Double(capacityStep)).rounded()) * capacityStep
        return min(maxCapacity, max(minCapacity, snapped))
    }

    public var schemaVersion: Int
    public var onboardingCompleted: Bool
    public var model: String
    public var modelId: String?
    public var host: String
    public var port: Int
    public var context: Int
    public var globalKv: String
    public var reasoningEffort: String
    public var routerMode: String?
    public var gpuExpertCacheMb: Int
    public var drafter: String?
    public var fullTable: Bool
    public var swiftOverlay: Bool
    public var preset: String?
    public var cacheGb: Double?
    public var capacity: Int
    public var temp: Double?
    public var topP: Double?
    public var topK: Int?
    public var hfHome: String?
    /// Disk prompt cache directory. MUST default to `nil` (OFF) so internal SSD is never written without opt-in.
    public var promptCacheDir: String?
    public var promptCacheGb: Double
    public var requireExternalVolume: Bool
    public var startOnLogin: Bool
    public var autoStartServer: Bool
    public var keepRunningInBackground: Bool
    public var lamq6Bin: String?
    public var activeProfile: String?
    public var profiles: [ServerProfile]

    public init(
        schemaVersion: Int = AppConfig.currentSchemaVersion,
        onboardingCompleted: Bool = false,
        model: String = AppConfig.defaultModel,
        modelId: String? = nil,
        host: String = "127.0.0.1",
        port: Int = AppConfig.defaultPort,
        context: Int = 262_144,
        globalKv: String = "q8_0",
        reasoningEffort: String = "medium",
        routerMode: String? = nil,
        gpuExpertCacheMb: Int = 0,
        drafter: String? = nil,
        fullTable: Bool = false,
        swiftOverlay: Bool = false,
        preset: String? = nil,
        cacheGb: Double? = nil,
        capacity: Int = AppConfig.defaultCapacity,
        temp: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        hfHome: String? = nil,
        promptCacheDir: String? = nil,
        promptCacheGb: Double = 20.0,
        requireExternalVolume: Bool = false,
        startOnLogin: Bool = false,
        autoStartServer: Bool = false,
        keepRunningInBackground: Bool = false,
        lamq6Bin: String? = nil,
        activeProfile: String? = nil,
        profiles: [ServerProfile]? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.onboardingCompleted = onboardingCompleted
        self.model = model
        self.modelId = modelId
        self.host = host
        self.port = port
        self.context = context
        self.globalKv = globalKv
        self.reasoningEffort = reasoningEffort
        self.routerMode = routerMode
        self.gpuExpertCacheMb = max(0, gpuExpertCacheMb)
        self.drafter = Self.normalizedOptionalPath(drafter)
        self.fullTable = fullTable
        self.swiftOverlay = swiftOverlay
        self.preset = Self.normalizedPreset(preset)
        self.cacheGb = Self.normalizedCacheGb(cacheGb)
        self.capacity = Self.normalizedCapacity(capacity)
        self.temp = temp
        self.topP = topP
        self.topK = topK
        self.hfHome = hfHome
        self.promptCacheDir = promptCacheDir
        self.promptCacheGb = promptCacheGb
        self.requireExternalVolume = requireExternalVolume
        self.startOnLogin = startOnLogin
        self.autoStartServer = autoStartServer
        self.keepRunningInBackground = keepRunningInBackground
        self.lamq6Bin = lamq6Bin
        let resolvedProfiles = profiles ?? ServerProfile.defaultProfiles(model: model, routerMode: routerMode)
        self.profiles = resolvedProfiles
        if let rawActive = Self.normalizedOptionalPath(activeProfile) {
            let norm = ServerProfile.normalizeId(rawActive)
            self.activeProfile = resolvedProfiles.contains(where: { $0.id == norm }) ? norm : nil
        } else {
            self.activeProfile = nil
        }
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case onboardingCompleted = "onboarding_completed"
        case model
        case modelId = "model_id"
        case host
        case port
        case context
        case globalKv = "global_kv"
        case reasoningEffort = "reasoning_effort"
        case routerMode = "router_mode"
        case gpuExpertCacheMb = "gpu_expert_cache_mb"
        case drafter
        case fullTable = "full_table"
        case swiftOverlay = "swift_overlay"
        case preset
        case cacheGb = "cache_gb"
        case capacity
        case temp
        case topP = "top_p"
        case topK = "top_k"
        case hfHome = "hf_home"
        case promptCacheDir = "prompt_cache_dir"
        case promptCacheGb = "prompt_cache_gb"
        case requireExternalVolume = "require_external_volume"
        case startOnLogin = "start_on_login"
        case autoStartServer = "auto_start_server"
        case keepRunningInBackground = "keep_running_in_background"
        case lamq6Bin = "lamq6_bin"
        case activeProfile = "active_profile"
        case profiles
    }

    /// Defensive decoding: any missing or null field falls back to its sensible default.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = AppConfig()
        self.schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? defaults.schemaVersion
        self.onboardingCompleted = try c.decodeIfPresent(Bool.self, forKey: .onboardingCompleted) ?? defaults.onboardingCompleted
        self.model = try c.decodeIfPresent(String.self, forKey: .model) ?? defaults.model
        self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId)
        self.host = try c.decodeIfPresent(String.self, forKey: .host) ?? defaults.host
        self.port = try c.decodeIfPresent(Int.self, forKey: .port) ?? defaults.port
        self.context = try c.decodeIfPresent(Int.self, forKey: .context) ?? defaults.context
        self.globalKv = try c.decodeIfPresent(String.self, forKey: .globalKv) ?? defaults.globalKv
        self.reasoningEffort = try c.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? defaults.reasoningEffort
        self.routerMode = try c.decodeIfPresent(String.self, forKey: .routerMode)
        self.gpuExpertCacheMb = max(0, try c.decodeIfPresent(Int.self, forKey: .gpuExpertCacheMb) ?? defaults.gpuExpertCacheMb)
        self.drafter = Self.normalizedOptionalPath(try c.decodeIfPresent(String.self, forKey: .drafter))
        self.fullTable = try c.decodeIfPresent(Bool.self, forKey: .fullTable) ?? defaults.fullTable
        self.swiftOverlay = try c.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? defaults.swiftOverlay
        self.preset = Self.normalizedPreset(try c.decodeIfPresent(String.self, forKey: .preset))
        self.cacheGb = Self.normalizedCacheGb(try c.decodeIfPresent(Double.self, forKey: .cacheGb))
        self.capacity = Self.normalizedCapacity(try c.decodeIfPresent(Int.self, forKey: .capacity) ?? defaults.capacity)
        self.temp = try c.decodeIfPresent(Double.self, forKey: .temp)
        self.topP = try c.decodeIfPresent(Double.self, forKey: .topP)
        self.topK = try c.decodeIfPresent(Int.self, forKey: .topK)
        self.hfHome = Self.normalizedOptionalPath(try c.decodeIfPresent(String.self, forKey: .hfHome))
        self.promptCacheDir = Self.normalizedOptionalPath(try c.decodeIfPresent(String.self, forKey: .promptCacheDir))
        self.promptCacheGb = try c.decodeIfPresent(Double.self, forKey: .promptCacheGb) ?? defaults.promptCacheGb
        self.requireExternalVolume = try c.decodeIfPresent(Bool.self, forKey: .requireExternalVolume) ?? defaults.requireExternalVolume
        self.startOnLogin = try c.decodeIfPresent(Bool.self, forKey: .startOnLogin) ?? defaults.startOnLogin
        self.autoStartServer = try c.decodeIfPresent(Bool.self, forKey: .autoStartServer) ?? defaults.autoStartServer
        self.keepRunningInBackground = try c.decodeIfPresent(Bool.self, forKey: .keepRunningInBackground) ?? defaults.keepRunningInBackground
        self.lamq6Bin = Self.normalizedOptionalPath(try c.decodeIfPresent(String.self, forKey: .lamq6Bin))
        let decodedProfiles = try c.decodeIfPresent([ServerProfile].self, forKey: .profiles)
            ?? ServerProfile.defaultProfiles(model: self.model, routerMode: self.routerMode)
        var deduped: [ServerProfile] = []
        var seenIds = Set<String>()
        for prof in decodedProfiles where !seenIds.contains(prof.id) {
            seenIds.insert(prof.id)
            deduped.append(prof)
        }
        self.profiles = deduped
        if let rawActive = Self.normalizedOptionalPath(try c.decodeIfPresent(String.self, forKey: .activeProfile)) {
            let norm = ServerProfile.normalizeId(rawActive)
            self.activeProfile = seenIds.contains(norm) ? norm : nil
        } else {
            self.activeProfile = nil
        }
    }

    /// Encodes all keys explicitly (including `null` optionals) to match Python `service.py` JSON layout.
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schemaVersion, forKey: .schemaVersion)
        try c.encode(onboardingCompleted, forKey: .onboardingCompleted)
        try c.encode(model, forKey: .model)
        try c.encode(modelId, forKey: .modelId)
        try c.encode(host, forKey: .host)
        try c.encode(port, forKey: .port)
        try c.encode(context, forKey: .context)
        try c.encode(globalKv, forKey: .globalKv)
        try c.encode(reasoningEffort, forKey: .reasoningEffort)
        try c.encode(routerMode, forKey: .routerMode)
        try c.encode(max(0, gpuExpertCacheMb), forKey: .gpuExpertCacheMb)
        try c.encode(Self.normalizedOptionalPath(drafter), forKey: .drafter)
        try c.encode(fullTable, forKey: .fullTable)
        try c.encode(swiftOverlay, forKey: .swiftOverlay)
        try c.encode(Self.normalizedPreset(preset), forKey: .preset)
        try c.encode(Self.normalizedCacheGb(cacheGb), forKey: .cacheGb)
        try c.encode(Self.normalizedCapacity(capacity), forKey: .capacity)
        try c.encode(temp, forKey: .temp)
        try c.encode(topP, forKey: .topP)
        try c.encode(topK, forKey: .topK)
        try c.encode(Self.normalizedOptionalPath(hfHome), forKey: .hfHome)
        try c.encode(Self.normalizedOptionalPath(promptCacheDir), forKey: .promptCacheDir)
        try c.encode(promptCacheGb, forKey: .promptCacheGb)
        try c.encode(requireExternalVolume, forKey: .requireExternalVolume)
        try c.encode(startOnLogin, forKey: .startOnLogin)
        try c.encode(autoStartServer, forKey: .autoStartServer)
        try c.encode(keepRunningInBackground, forKey: .keepRunningInBackground)
        try c.encode(Self.normalizedOptionalPath(lamq6Bin), forKey: .lamq6Bin)
        try c.encode(activeProfile, forKey: .activeProfile)
        try c.encode(profiles, forKey: .profiles)
    }

    private static func normalizedOptionalPath(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func normalizedPreset(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "auto" {
            return nil
        }
        return trimmed
    }

    private static func normalizedCacheGb(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value >= 0 else { return nil }
        return value
    }

    public var isMistral5Model: Bool {
        ModelCatalog.isMistral5Model(model)
    }

    /// Normalizes a server bind host into a client-connectable host authority (`0.0.0.0` -> `127.0.0.1`, `::` -> `[::1]`, IPv6 bracketed).
    public static func normalizedClientHost(for host: String) -> String {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "0.0.0.0" {
            return "127.0.0.1"
        }
        if trimmed == "::" {
            return "[::1]"
        }
        if trimmed.contains(":") && !trimmed.hasPrefix("[") {
            return "[\(trimmed)]"
        }
        return trimmed
    }

    /// Base URL for loopback connections (normalizes `0.0.0.0` / `::` and brackets IPv6 literals).
    public var localBaseURL: URL {
        let formattedHost = Self.normalizedClientHost(for: host)
        return URL(string: "http://\(formattedHost):\(port)") ?? URL(string: "http://127.0.0.1:\(AppConfig.defaultPort)")!
    }

    public var apiBaseURLString: String {
        "\(localBaseURL.absoluteString)/v1"
    }

    public var statusURL: URL {
        localBaseURL.appendingPathComponent("v1/status")
    }

    public var cacheClearURL: URL {
        localBaseURL.appendingPathComponent("v1/cache/clear")
    }

    public var capacityURL: URL {
        localBaseURL.appendingPathComponent("v1/capacity")
    }

    public var profilesURL: URL {
        localBaseURL.appendingPathComponent("v1/profiles")
    }

    public func applyProfileURL(id: String) -> URL {
        localBaseURL
            .appendingPathComponent("v1/profiles")
            .appendingPathComponent(id)
            .appendingPathComponent("apply")
    }

    public func findProfile(_ idOrName: String) -> ServerProfile? {
        let slug = ServerProfile.normalizeId(idOrName)
        let lowered = idOrName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return profiles.first { $0.id == slug || $0.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == lowered }
    }

    public mutating func upsertProfile(_ profile: ServerProfile) {
        if let idx = profiles.firstIndex(where: { $0.id == profile.id }) {
            profiles[idx] = profile
        } else {
            profiles.append(profile)
        }
    }

    public mutating func deleteProfile(id: String) {
        let slug = ServerProfile.normalizeId(id)
        profiles.removeAll { $0.id == slug }
        if activeProfile == slug {
            activeProfile = nil
        }
    }

    public mutating func applyProfile(_ profile: ServerProfile) {
        model = profile.model
        modelId = profile.modelId
        if let ctx = profile.context {
            context = ctx
        }
        globalKv = profile.globalKv
        reasoningEffort = profile.reasoningEffort
        routerMode = profile.routerMode
        gpuExpertCacheMb = max(0, profile.gpuExpertCacheMb)
        drafter = profile.drafter
        fullTable = profile.fullTable
        swiftOverlay = profile.swiftOverlay
        preset = profile.preset
        cacheGb = profile.cacheGb
        temp = profile.temp
        topP = profile.topP
        topK = profile.topK
        activeProfile = profile.id
    }

    public func captureProfile(name: String, id: String? = nil) -> ServerProfile? {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let slug = ServerProfile.normalizeId(id ?? trimmed)
        guard !slug.isEmpty else { return nil }
        return ServerProfile(
            id: slug,
            name: trimmed.isEmpty ? slug.capitalized : trimmed,
            model: model,
            modelId: modelId,
            context: context,
            globalKv: globalKv,
            reasoningEffort: reasoningEffort,
            routerMode: routerMode,
            gpuExpertCacheMb: gpuExpertCacheMb,
            drafter: drafter,
            fullTable: fullTable,
            swiftOverlay: swiftOverlay,
            preset: preset,
            cacheGb: cacheGb,
            temp: temp,
            topP: topP,
            topK: topK
        )
    }

    /// Effective display model ID served over `/v1/models` when `modelId` is not overridden.
    public var effectiveServedModelId: String {
        if let modelId, !modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return modelId
        }
        let cleaned = model.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let leaf: String
        if let last = cleaned.split(separator: "/").last {
            leaf = String(last)
        } else {
            leaf = cleaned.isEmpty ? "Qwen4-35B-A3B-LookAtMyQuant-14.0GB" : cleaned
        }
        if ModelCatalog.isMistral5Model(model) {
            return leaf
        }
        let tier = ModelCatalog.tier(matching: model)
        let activeSwift = tier?.effectiveSwiftOverlay(swiftOverlay) ?? swiftOverlay
        guard activeSwift, !leaf.lowercased().hasPrefix("swift-") else {
            return leaf
        }
        if leaf.hasPrefix("Qwen4-") {
            return "Swift-\(leaf)"
        }
        return "\(leaf)-swift"
    }

    /// Builds direct `lamq6 serve ...` CLI arguments as a resilient fallback when `lamq6 service run` is unavailable.
    public func buildServeArguments() -> [String] {
        let isNano = ModelCatalog.isMistral5Model(model)
        var args = [
            "serve",
            model,
            "--host", host,
            "--port", String(port),
            "--context", String(context),
        ]
        if !isNano {
            args.append(contentsOf: ["--global-kv", globalKv])
        }
        args.append(contentsOf: ["--reasoning-effort", reasoningEffort])
        if let modelId, !modelId.isEmpty {
            args.append(contentsOf: ["--model-id", modelId])
        }
        if isNano {
            if let preset = Self.normalizedPreset(preset) {
                args.append(contentsOf: ["--preset", preset])
            }
            if let cacheGb = Self.normalizedCacheGb(cacheGb) {
                args.append(contentsOf: ["--cache-gb", String(cacheGb)])
            }
        } else {
            if let routerMode, !routerMode.isEmpty {
                args.append(contentsOf: ["--router-mode", routerMode])
            }
            if gpuExpertCacheMb > 0 {
                args.append(contentsOf: ["--gpu-expert-cache-mb", String(gpuExpertCacheMb)])
            }
        }
        if let drafter = Self.normalizedOptionalPath(drafter) {
            if drafter == "none" {
                args.append("--no-mtp")
            } else {
                args.append(contentsOf: ["--drafter", drafter])
            }
        }
        if !isNano {
            if fullTable {
                args.append("--full-table")
            }
            if swiftOverlay {
                args.append("--swift")
            }
        }
        let normalizedCap = Self.normalizedCapacity(capacity)
        if normalizedCap != AppConfig.defaultCapacity {
            args.append(contentsOf: ["--capacity", String(normalizedCap)])
        }
        if let temp {
            args.append(contentsOf: ["--temp", String(temp)])
        }
        if let topP {
            args.append(contentsOf: ["--top-p", String(topP)])
        }
        if let topK {
            args.append(contentsOf: ["--top-k", String(topK)])
        }
        if let promptCacheDir, !promptCacheDir.isEmpty {
            args.append(contentsOf: [
                "--prompt-cache", "0",
                "--prompt-cache-dir", promptCacheDir,
                "--prompt-cache-gb", String(format: "%.1f", promptCacheGb),
            ])
        }
        return args
    }
}
