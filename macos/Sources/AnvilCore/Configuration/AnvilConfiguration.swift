import Foundation

/// Shared JSON configuration stored at `~/Library/Application Support/Anvil/config.json`.
///
/// Uses canonical snake_case JSON keys shared between `Anvil.app` and the native `anvil` CLI.
public struct AnvilConfiguration: Codable, Equatable, Sendable {
    /// Current configuration schema version.
    public static let currentSchemaVersion = 1

    /// Default Hugging Face model repository when none is configured.
    public static let defaultModel = ModelCatalog.tier11_8.repoId

    /// Default loopback bind address.
    public static let defaultHost = "127.0.0.1"

    /// Default local HTTP server port.
    public static let defaultPort = 5267

    /// Default context window length in tokens.
    public static let defaultContext = 262_144

    /// Minimum allowed GPU duty-cycle capacity percentage.
    public static let minCapacity = 20

    /// Maximum allowed GPU duty-cycle capacity percentage.
    public static let maxCapacity = 100

    /// Step increment for GPU duty-cycle capacity percentages.
    public static let capacityStep = 10

    /// Default GPU duty-cycle capacity percentage.
    public static let defaultCapacity = 100

    // MARK: - Stored Properties

    /// Configuration schema version.
    public var schemaVersion: Int

    /// Indicates whether the user completed initial onboarding.
    public var onboardingCompleted: Bool

    /// Hugging Face repository ID or local checkpoint directory path.
    public var model: String

    /// Optional advertised `/v1/models` identifier override.
    public var modelId: String?

    /// Server bind address (defaults to `127.0.0.1`).
    public var host: String

    /// Server bind port (defaults to `5267`).
    public var port: Int

    /// Context window length in tokens.
    public var context: Int

    /// Global KV cache quantisation dtype (`q8_0`, `q4_0`, `bf16`, or `sympq_e8`).
    public var globalKv: String

    /// Default reasoning effort level.
    public var reasoningEffort: String

    /// Optional split Qwen4 router mode.
    public var routerMode: String?

    /// Dynamic GPU LRU expert cache budget in MiB for split Qwen4 checkpoints.
    public var gpuExpertCacheMb: Int

    /// Optional speculative drafter preset or path (`mtp`, `dflash2`, `mtp_rtr2`, `mtp_stock`, `none`).
    public var drafter: String?

    /// Enables the Qwen4 full 16-bit n-gram fact table when `true`.
    public var fullTable: Bool

    /// Enables the Qwen4 Swift BF16 attention overlay when `true`.
    public var swiftOverlay: Bool

    /// Optional Mistral 5 Nano residency preset (`all`, `24gb_mac`, `16gb`, `12gb`).
    public var preset: String?

    /// Optional Mistral 5 Nano expert streaming cache budget in GB.
    public var cacheGb: Double?

    /// Optional Muse Glimmer 1.5 Apple Neural Engine FFN split prefill mode (`nil` for auto, `"auto"`, `"on"`, `"off"`).
    public var anePrefill: String?

    /// Optional Muse Glimmer 1.5 global sparse token budget above 16K context (`nil` for default 8192, `0` exact dense).
    public var globalSparseK: Int?

    /// Live GPU duty-cycle capacity percentage (`20...100` in 10% increments).
    public var capacity: Int

    /// Optional sampling temperature override.
    public var temp: Double?

    /// Optional nucleus sampling `top_p` override.
    public var topP: Double?

    /// Optional top-k vocabulary sampling limit override.
    public var topK: Int?

    /// Optional explicit Hugging Face cache directory (`HF_HOME`).
    public var hfHome: String?

    /// Optional disk prompt cache directory.
    ///
    /// Always defaults to `nil` (OFF) so the internal SSD is never written without explicit user opt-in.
    public var promptCacheDir: String?

    /// Maximum disk budget in GB for the disk prompt cache when enabled.
    public var promptCacheGb: Double

    /// When `true`, blocks server startup if configured storage targets the internal SSD.
    public var requireExternalVolume: Bool

    /// Launches the background service at macOS login when `true`.
    public var startOnLogin: Bool

    /// Starts the inference server automatically when `Anvil.app` opens when `true`.
    public var autoStartServer: Bool

    /// Keeps the server running via LaunchAgent after quitting `Anvil.app` when `true`.
    public var keepRunningInBackground: Bool

    /// Optional explicit path to the `anvil` executable.
    public var anvilBin: String?

    /// Active profile identifier, if a saved profile is currently selected.
    public var activeProfile: String?

    /// Saved named server profiles.
    public var profiles: [ServerProfile]

    // MARK: - Initialization

    /// Creates a new `AnvilConfiguration` with safe hardware-friendly defaults.
    public init(
        schemaVersion: Int = AnvilConfiguration.currentSchemaVersion,
        onboardingCompleted: Bool = false,
        model: String = AnvilConfiguration.defaultModel,
        modelId: String? = nil,
        host: String = AnvilConfiguration.defaultHost,
        port: Int = AnvilConfiguration.defaultPort,
        context: Int = AnvilConfiguration.defaultContext,
        globalKv: String = "q8_0",
        reasoningEffort: String = "medium",
        routerMode: String? = nil,
        gpuExpertCacheMb: Int = 0,
        drafter: String? = nil,
        fullTable: Bool = false,
        swiftOverlay: Bool = false,
        preset: String? = nil,
        cacheGb: Double? = nil,
        anePrefill: String? = nil,
        globalSparseK: Int? = nil,
        capacity: Int = AnvilConfiguration.defaultCapacity,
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
        anvilBin: String? = nil,
        activeProfile: String? = nil,
        profiles: [ServerProfile]? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.onboardingCompleted = onboardingCompleted
        self.model = model
        self.modelId = Self.normalizedOptionalString(modelId)
        self.host = host
        self.port = port
        self.context = context
        self.globalKv = globalKv
        self.reasoningEffort = reasoningEffort
        self.routerMode = Self.normalizedOptionalString(routerMode)
        self.gpuExpertCacheMb = max(0, gpuExpertCacheMb)
        let normalizedDrafter = Self.normalizedOptionalString(drafter)
        self.drafter = (normalizedDrafter == "auto") ? nil : normalizedDrafter
        self.fullTable = fullTable
        self.swiftOverlay = swiftOverlay
        self.preset = Self.normalizedPreset(preset)
        self.cacheGb = Self.normalizedCacheGb(cacheGb)
        self.anePrefill = ServerProfile.normalizedAnePrefill(anePrefill)
        self.globalSparseK = Self.normalizedGlobalSparseK(globalSparseK)
        self.capacity = Self.normalizedCapacity(capacity)
        self.temp = temp
        self.topP = topP
        self.topK = topK
        self.hfHome = Self.normalizedOptionalString(hfHome)
        self.promptCacheDir = Self.normalizedOptionalString(promptCacheDir)
        self.promptCacheGb = promptCacheGb
        self.requireExternalVolume = requireExternalVolume
        self.startOnLogin = startOnLogin
        self.autoStartServer = autoStartServer
        self.keepRunningInBackground = keepRunningInBackground
        self.anvilBin = Self.normalizedOptionalString(anvilBin)
        let resolvedProfiles = profiles ?? ServerProfile.defaultProfiles(model: model, routerMode: routerMode)
        self.profiles = resolvedProfiles
        if let rawActive = Self.normalizedOptionalString(activeProfile) {
            let norm = ServerProfile.normalizeId(rawActive)
            self.activeProfile = resolvedProfiles.contains(where: { $0.id == norm }) ? norm : nil
        } else {
            self.activeProfile = nil
        }
    }

    // MARK: - Codable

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
        case anePrefill = "ane_prefill"
        case globalSparseK = "global_sparse_k"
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
        case anvilBin = "anvil_bin"
        case activeProfile = "active_profile"
        case profiles
    }

    /// Defensive decoder that safely falls back to defaults for any missing or null field.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = AnvilConfiguration()
        self.schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? defaults.schemaVersion
        self.onboardingCompleted = try container.decodeIfPresent(Bool.self, forKey: .onboardingCompleted) ?? defaults.onboardingCompleted
        let decodedModel = try container.decodeIfPresent(String.self, forKey: .model)?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.model = (decodedModel?.isEmpty == false) ? decodedModel! : defaults.model
        self.modelId = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .modelId))
        self.host = try container.decodeIfPresent(String.self, forKey: .host) ?? defaults.host
        self.port = try container.decodeIfPresent(Int.self, forKey: .port) ?? defaults.port
        self.context = try container.decodeIfPresent(Int.self, forKey: .context) ?? defaults.context
        self.globalKv = try container.decodeIfPresent(String.self, forKey: .globalKv) ?? defaults.globalKv
        self.reasoningEffort = try container.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? defaults.reasoningEffort
        self.routerMode = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .routerMode))
        self.gpuExpertCacheMb = max(0, try container.decodeIfPresent(Int.self, forKey: .gpuExpertCacheMb) ?? defaults.gpuExpertCacheMb)
        let rawDrafter = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .drafter))
        self.drafter = (rawDrafter == "auto") ? nil : rawDrafter
        self.fullTable = try container.decodeIfPresent(Bool.self, forKey: .fullTable) ?? defaults.fullTable
        self.swiftOverlay = try container.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? defaults.swiftOverlay
        self.preset = Self.normalizedPreset(try container.decodeIfPresent(String.self, forKey: .preset))
        self.cacheGb = Self.normalizedCacheGb(try container.decodeIfPresent(Double.self, forKey: .cacheGb))
        self.anePrefill = ServerProfile.normalizedAnePrefill(try container.decodeIfPresent(String.self, forKey: .anePrefill))
        self.globalSparseK = Self.normalizedGlobalSparseK(try container.decodeIfPresent(Int.self, forKey: .globalSparseK))
        self.capacity = Self.normalizedCapacity(try container.decodeIfPresent(Int.self, forKey: .capacity) ?? defaults.capacity)
        self.temp = try container.decodeIfPresent(Double.self, forKey: .temp)
        self.topP = try container.decodeIfPresent(Double.self, forKey: .topP)
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK)
        self.hfHome = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .hfHome))
        self.promptCacheDir = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .promptCacheDir))
        self.promptCacheGb = try container.decodeIfPresent(Double.self, forKey: .promptCacheGb) ?? defaults.promptCacheGb
        self.requireExternalVolume = try container.decodeIfPresent(Bool.self, forKey: .requireExternalVolume) ?? defaults.requireExternalVolume
        self.startOnLogin = try container.decodeIfPresent(Bool.self, forKey: .startOnLogin) ?? defaults.startOnLogin
        self.autoStartServer = try container.decodeIfPresent(Bool.self, forKey: .autoStartServer) ?? defaults.autoStartServer
        self.keepRunningInBackground = try container.decodeIfPresent(Bool.self, forKey: .keepRunningInBackground) ?? defaults.keepRunningInBackground
        self.anvilBin = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .anvilBin))

        let decodedProfiles = try container.decodeIfPresent([ServerProfile].self, forKey: .profiles)
            ?? ServerProfile.defaultProfiles(model: self.model, routerMode: self.routerMode)
        var deduped: [ServerProfile] = []
        var seenIds = Set<String>()
        for profile in decodedProfiles where seenIds.insert(profile.id).inserted {
            deduped.append(profile)
        }
        self.profiles = deduped

        if let rawActive = Self.normalizedOptionalString(try container.decodeIfPresent(String.self, forKey: .activeProfile)) {
            let normalized = ServerProfile.normalizeId(rawActive)
            self.activeProfile = seenIds.contains(normalized) ? normalized : nil
        } else {
            self.activeProfile = nil
        }
    }

    /// Encodes every key explicitly, including `null` optionals, for deterministic JSON layout.
    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(onboardingCompleted, forKey: .onboardingCompleted)
        try container.encode(model, forKey: .model)
        try container.encode(Self.normalizedOptionalString(modelId), forKey: .modelId)
        try container.encode(host, forKey: .host)
        try container.encode(port, forKey: .port)
        try container.encode(context, forKey: .context)
        try container.encode(globalKv, forKey: .globalKv)
        try container.encode(reasoningEffort, forKey: .reasoningEffort)
        try container.encode(Self.normalizedOptionalString(routerMode), forKey: .routerMode)
        try container.encode(max(0, gpuExpertCacheMb), forKey: .gpuExpertCacheMb)
        let normalizedDrafter = Self.normalizedOptionalString(drafter)
        try container.encode(normalizedDrafter == "auto" ? nil : normalizedDrafter, forKey: .drafter)
        try container.encode(fullTable, forKey: .fullTable)
        try container.encode(swiftOverlay, forKey: .swiftOverlay)
        try container.encode(Self.normalizedPreset(preset), forKey: .preset)
        try container.encode(Self.normalizedCacheGb(cacheGb), forKey: .cacheGb)
        try container.encode(ServerProfile.normalizedAnePrefill(anePrefill), forKey: .anePrefill)
        try container.encode(Self.normalizedGlobalSparseK(globalSparseK), forKey: .globalSparseK)
        try container.encode(Self.normalizedCapacity(capacity), forKey: .capacity)
        try container.encode(temp, forKey: .temp)
        try container.encode(topP, forKey: .topP)
        try container.encode(topK, forKey: .topK)
        try container.encode(Self.normalizedOptionalString(hfHome), forKey: .hfHome)
        try container.encode(Self.normalizedOptionalString(promptCacheDir), forKey: .promptCacheDir)
        try container.encode(promptCacheGb, forKey: .promptCacheGb)
        try container.encode(requireExternalVolume, forKey: .requireExternalVolume)
        try container.encode(startOnLogin, forKey: .startOnLogin)
        try container.encode(autoStartServer, forKey: .autoStartServer)
        try container.encode(keepRunningInBackground, forKey: .keepRunningInBackground)
        try container.encode(Self.normalizedOptionalString(anvilBin), forKey: .anvilBin)
        try container.encode(activeProfile, forKey: .activeProfile)
        try container.encode(profiles, forKey: .profiles)
    }

    // MARK: - Normalization & Host Helpers

    /// Clamps `value` into `20...100` and snaps it to the nearest 10% step.
    public static func normalizedCapacity(_ value: Int) -> Int {
        let clamped = min(maxCapacity, max(minCapacity, value))
        let snapped = Int((Double(clamped) / Double(capacityStep)).rounded()) * capacityStep
        return min(maxCapacity, max(minCapacity, snapped))
    }

    /// Normalizes a server bind host into a client-connectable host authority.
    ///
    /// Converts `""` and `"0.0.0.0"` to `"127.0.0.1"`, `"::"` to `"[::1]"`, and brackets raw IPv6 literals.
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

    // MARK: - Model Family & URLs

    /// Detected `ModelFamily` for the currently configured `model`.
    public var modelFamily: ModelFamily {
        ModelCatalog.family(for: model)
    }

    /// Returns `true` when `model` resolves to a Mistral 5 Nano checkpoint.
    public var isMistral5Model: Bool {
        modelFamily == .mistral5
    }

    /// Returns `true` when `model` resolves to a Muse Glimmer 1.5 checkpoint.
    public var isGlimmerModel: Bool {
        modelFamily == .glimmer
    }

    /// Base loopback URL for local HTTP requests (`http://<normalizedHost>:<port>`).
    public var localBaseURL: URL {
        let authority = Self.normalizedClientHost(for: host)
        return URL(string: "http://\(authority):\(port)")
            ?? URL(string: "http://127.0.0.1:\(AnvilConfiguration.defaultPort)")!
    }

    /// OpenAI-compatible API base URL string (`http://<normalizedHost>:<port>/v1`).
    public var apiBaseURLString: String {
        "\(localBaseURL.absoluteString)/v1"
    }

    /// Endpoint URL for `GET /v1/status`.
    public var statusURL: URL {
        localBaseURL.appendingPathComponent("v1/status")
    }

    /// Endpoint URL for `GET /v1/models`.
    public var modelsURL: URL {
        localBaseURL.appendingPathComponent("v1/models")
    }

    /// Endpoint URL for `POST /v1/model/unload`.
    public var modelUnloadURL: URL {
        localBaseURL.appendingPathComponent("v1/model/unload")
    }

    /// Endpoint URL for `POST /v1/cache/clear`.
    public var cacheClearURL: URL {
        localBaseURL.appendingPathComponent("v1/cache/clear")
    }

    /// Endpoint URL for `GET`/`POST /v1/capacity`.
    public var capacityURL: URL {
        localBaseURL.appendingPathComponent("v1/capacity")
    }

    /// Endpoint URL for `GET`/`POST /v1/profiles`.
    public var profilesURL: URL {
        localBaseURL.appendingPathComponent("v1/profiles")
    }

    /// Endpoint URL for `POST /v1/profiles/<id>/apply`.
    public func applyProfileURL(id: String) -> URL {
        localBaseURL
            .appendingPathComponent("v1/profiles")
            .appendingPathComponent(id)
            .appendingPathComponent("apply")
    }

    /// Effective model identifier served over `/v1/models` when `modelId` is not overridden.
    public var effectiveServedModelId: String {
        if let modelId, !modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return modelId
        }
        let leaf = model.split(separator: "/").last.map(String.init)
            ?? (Self.defaultModel as NSString).lastPathComponent
        guard modelFamily == .qwen4 else {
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

    // MARK: - Profile Management

    /// Finds a saved profile by slug ID or case-insensitive display name.
    public func findProfile(_ idOrName: String) -> ServerProfile? {
        let slug = ServerProfile.normalizeId(idOrName)
        let lowered = idOrName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return profiles.first {
            $0.id == slug || $0.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == lowered
        }
    }

    /// Inserts `profile` or replaces an existing profile with the same `id`.
    public mutating func upsertProfile(_ profile: ServerProfile) {
        if let index = profiles.firstIndex(where: { $0.id == profile.id }) {
            profiles[index] = profile
        } else {
            profiles.append(profile)
        }
    }

    /// Removes the profile matching `id` and clears `activeProfile` if it was active.
    public mutating func deleteProfile(id: String) {
        let slug = ServerProfile.normalizeId(id)
        profiles.removeAll { $0.id == slug }
        if activeProfile == slug {
            activeProfile = nil
        }
    }

    /// Copies all model, KV, drafter, residency, Glimmer, and sampling fields from `profile`.
    public mutating func applyProfile(_ profile: ServerProfile) {
        model = profile.model
        modelId = profile.modelId
        if let context = profile.context {
            self.context = context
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
        anePrefill = profile.anePrefill
        globalSparseK = profile.globalSparseK
        temp = profile.temp
        topP = profile.topP
        topK = profile.topK
        activeProfile = profile.id
    }

    /// Captures the current configuration into a new `ServerProfile`, returning `nil` if `name` yields an empty slug.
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
            anePrefill: anePrefill,
            globalSparseK: globalSparseK,
            temp: temp,
            topP: topP,
            topK: topK
        )
    }

    // MARK: - CLI Argument Construction

    /// Builds `anvil serve ...` arguments tailored to Qwen4, Mistral 5 Nano, or Muse Glimmer 1.5.
    public func buildServeArguments() -> [String] {
        let family = modelFamily
        var args = [
            "serve",
            model,
            "--host", host,
            "--port", String(port),
            "--context", String(context),
        ]

        if family == .qwen4 || family == .glimmer {
            args.append(contentsOf: ["--global-kv", globalKv])
        }

        args.append(contentsOf: ["--reasoning-effort", reasoningEffort])

        if let modelId = Self.normalizedOptionalString(modelId) {
            args.append(contentsOf: ["--model-id", modelId])
        }

        switch family {
        case .qwen4:
            if let routerMode = Self.normalizedOptionalString(routerMode) {
                args.append(contentsOf: ["--router-mode", routerMode])
            }
            if gpuExpertCacheMb > 0 {
                args.append(contentsOf: ["--gpu-expert-cache-mb", String(gpuExpertCacheMb)])
            }
            if let drafter = Self.normalizedOptionalString(drafter), drafter != "auto" {
                if drafter == "none" {
                    args.append("--no-mtp")
                } else {
                    args.append(contentsOf: ["--drafter", drafter])
                }
            }
            if fullTable {
                args.append("--full-table")
            }
            if swiftOverlay {
                args.append("--swift")
            }

        case .mistral5:
            if let preset = Self.normalizedPreset(preset) {
                args.append(contentsOf: ["--preset", preset])
            }
            if let cacheGb = Self.normalizedCacheGb(cacheGb) {
                args.append(contentsOf: ["--cache-gb", String(cacheGb)])
            }
            if let drafter = Self.normalizedOptionalString(drafter), drafter != "auto" {
                if drafter == "none" {
                    args.append("--no-mtp")
                } else {
                    args.append(contentsOf: ["--drafter", drafter])
                }
            }

        case .glimmer:
            if let drafter = Self.normalizedOptionalString(drafter), drafter != "auto" {
                if drafter == "dflash2" {
                    args.append("--dflash2")
                } else if drafter == "none" {
                    args.append("--no-mtp")
                } else {
                    args.append(contentsOf: ["--drafter", drafter])
                }
            }
            if let anePrefill = ServerProfile.normalizedAnePrefill(anePrefill) {
                args.append(contentsOf: ["--ane-prefill", anePrefill])
            }
            if let globalSparseK = Self.normalizedGlobalSparseK(globalSparseK) {
                args.append(contentsOf: ["--global-sparse-k", String(globalSparseK)])
            }
        }

        let normalizedCap = Self.normalizedCapacity(capacity)
        if normalizedCap != AnvilConfiguration.defaultCapacity {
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
        if let promptCacheDir = Self.normalizedOptionalString(promptCacheDir) {
            args.append(contentsOf: [
                "--prompt-cache", "0",
                "--prompt-cache-dir", promptCacheDir,
                "--prompt-cache-gb", String(format: "%.1f", promptCacheGb),
            ])
        }

        return args
    }

    // MARK: - Private Normalization

    private static func normalizedOptionalString(_ value: String?) -> String? {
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

    private static func normalizedGlobalSparseK(_ value: Int?) -> Int? {
        guard let value, value >= 0 else { return nil }
        return value
    }
}
