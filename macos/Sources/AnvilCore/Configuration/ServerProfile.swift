import Foundation

/// Named server preset persisted alongside `AnvilConfiguration` in `config.json`.
public struct ServerProfile: Codable, Identifiable, Equatable, Sendable {
    /// Normalized lowercase URL-safe profile slug.
    public var id: String

    /// Human-readable profile name.
    public var name: String

    /// Hugging Face repository ID or local model directory path.
    public var model: String

    /// Optional advertised `/v1/models` identifier override.
    public var modelId: String?

    /// Optional context window length override in tokens.
    public var context: Int?

    /// Global KV cache quantisation dtype (`q8_0`, `q4_0`, `bf16`, or `sympq_e8`).
    public var globalKv: String

    /// Default reasoning effort level (`off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
    public var reasoningEffort: String

    /// Optional split Qwen4 router mode (`balanced`, `fast`, etc.).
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

    /// Optional sampling temperature override.
    public var temp: Double?

    /// Optional nucleus sampling `top_p` override.
    public var topP: Double?

    /// Optional top-k vocabulary sampling limit override.
    public var topK: Int?

    /// Creates a `ServerProfile`, normalizing identifiers and sanitizing numeric bounds.
    public init(
        id: String,
        name: String,
        model: String,
        modelId: String? = nil,
        context: Int? = 262_144,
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
        temp: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil
    ) {
        let normalizedId = Self.normalizeId(id.isEmpty ? name : id)
        self.id = normalizedId.isEmpty ? "profile" : normalizedId
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        self.name = trimmedName.isEmpty ? self.id.capitalized : trimmedName
        self.model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        self.modelId = Self.normalizedOptionalString(modelId)
        self.context = context
        let kvTrimmed = globalKv.trimmingCharacters(in: .whitespacesAndNewlines)
        self.globalKv = kvTrimmed.isEmpty ? "q8_0" : kvTrimmed
        let effortTrimmed = reasoningEffort.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.reasoningEffort = effortTrimmed.isEmpty ? "medium" : effortTrimmed
        self.routerMode = Self.normalizedOptionalString(routerMode)
        self.gpuExpertCacheMb = max(0, gpuExpertCacheMb)
        let normalizedDrafter = Self.normalizedOptionalString(drafter)
        self.drafter = (normalizedDrafter == "auto") ? nil : normalizedDrafter
        self.fullTable = fullTable
        self.swiftOverlay = swiftOverlay
        let normalizedPreset = Self.normalizedOptionalString(preset)
        self.preset = (normalizedPreset == "auto") ? nil : normalizedPreset
        if let cacheGb, cacheGb.isFinite, cacheGb >= 0 {
            self.cacheGb = cacheGb
        } else {
            self.cacheGb = nil
        }
        self.anePrefill = Self.normalizedAnePrefill(anePrefill)
        if let globalSparseK, globalSparseK >= 0 {
            self.globalSparseK = globalSparseK
        } else {
            self.globalSparseK = nil
        }
        self.temp = temp
        self.topP = topP
        self.topK = topK
    }

    // MARK: - Codable

    enum CodingKeys: String, CodingKey {
        case id
        case name
        case model
        case modelId = "model_id"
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
        case temp
        case topP = "top_p"
        case topK = "top_k"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let rawName = try container.decodeIfPresent(String.self, forKey: .name) ?? ""
        let rawId = try container.decodeIfPresent(String.self, forKey: .id) ?? rawName
        let model = try container.decodeIfPresent(String.self, forKey: .model) ?? AnvilConfiguration.defaultModel
        self.init(
            id: rawId,
            name: rawName,
            model: model,
            modelId: try container.decodeIfPresent(String.self, forKey: .modelId),
            context: try container.decodeIfPresent(Int.self, forKey: .context) ?? AnvilConfiguration.defaultContext,
            globalKv: try container.decodeIfPresent(String.self, forKey: .globalKv) ?? "q8_0",
            reasoningEffort: try container.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? "medium",
            routerMode: try container.decodeIfPresent(String.self, forKey: .routerMode),
            gpuExpertCacheMb: try container.decodeIfPresent(Int.self, forKey: .gpuExpertCacheMb) ?? 0,
            drafter: try container.decodeIfPresent(String.self, forKey: .drafter),
            fullTable: try container.decodeIfPresent(Bool.self, forKey: .fullTable) ?? false,
            swiftOverlay: try container.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? false,
            preset: try container.decodeIfPresent(String.self, forKey: .preset),
            cacheGb: try container.decodeIfPresent(Double.self, forKey: .cacheGb),
            anePrefill: try container.decodeIfPresent(String.self, forKey: .anePrefill),
            globalSparseK: try container.decodeIfPresent(Int.self, forKey: .globalSparseK),
            temp: try container.decodeIfPresent(Double.self, forKey: .temp),
            topP: try container.decodeIfPresent(Double.self, forKey: .topP),
            topK: try container.decodeIfPresent(Int.self, forKey: .topK)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(name, forKey: .name)
        try container.encode(model, forKey: .model)
        try container.encode(modelId, forKey: .modelId)
        try container.encode(context, forKey: .context)
        try container.encode(globalKv, forKey: .globalKv)
        try container.encode(reasoningEffort, forKey: .reasoningEffort)
        try container.encode(routerMode, forKey: .routerMode)
        try container.encode(max(0, gpuExpertCacheMb), forKey: .gpuExpertCacheMb)
        try container.encode(drafter, forKey: .drafter)
        try container.encode(fullTable, forKey: .fullTable)
        try container.encode(swiftOverlay, forKey: .swiftOverlay)
        try container.encode(preset, forKey: .preset)
        try container.encode(cacheGb, forKey: .cacheGb)
        try container.encode(Self.normalizedAnePrefill(anePrefill), forKey: .anePrefill)
        try container.encode(globalSparseK.flatMap { $0 >= 0 ? $0 : nil }, forKey: .globalSparseK)
        try container.encode(temp, forKey: .temp)
        try container.encode(topP, forKey: .topP)
        try container.encode(topK, forKey: .topK)
    }

    // MARK: - Helpers

    /// Normalizes a profile name or identifier into a lowercase URL-safe slug (up to 64 characters).
    public static func normalizeId(_ raw: String) -> String {
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var output = ""
        var previousWasDash = false
        for scalar in lower.unicodeScalars {
            let isAllowed = (scalar.value >= 97 && scalar.value <= 122) || (scalar.value >= 48 && scalar.value <= 57)
            if isAllowed {
                output.unicodeScalars.append(scalar)
                previousWasDash = false
            } else if !previousWasDash && !output.isEmpty {
                output.append("-")
                previousWasDash = true
            }
        }
        while output.hasSuffix("-") {
            output.removeLast()
        }
        return String(output.prefix(64))
    }

    /// Chat and Coding use the default Qwen4 checkpoint unless setup selects another model.
    public static func defaultProfiles(
        model: String = AnvilConfiguration.defaultModel,
        routerMode: String? = nil
    ) -> [ServerProfile] {
        let isSplit = ModelCatalog.tier(matching: model)?.kind == .split
        let codingDrafter = isSplit ? "mtp" : "dflash2"
        return [
            ServerProfile(
                id: "chat",
                name: "Chat",
                model: model,
                reasoningEffort: "high",
                routerMode: routerMode,
                drafter: "mtp",
                temp: 0.7,
                topP: 0.95,
                topK: 20
            ),
            ServerProfile(
                id: "coding",
                name: "Coding",
                model: model,
                reasoningEffort: "off",
                routerMode: routerMode,
                drafter: codingDrafter,
                temp: 0.0,
                topP: nil,
                topK: nil
            ),
        ]
    }

    /// Compact human-readable subtitle for popover rows and Settings lists.
    public var summaryText: String {
        var parts: [String] = []
        if let tier = ModelCatalog.tier(matching: model) {
            parts.append(tier.shortName)
        } else {
            let leaf = model.split(separator: "/").last.map(String.init) ?? model
            parts.append(leaf)
        }
        let family = ModelCatalog.family(for: model)
        if family == .mistral5, let preset, !preset.isEmpty {
            parts.append(preset == "all" ? "Resident" : preset)
        }
        if family == .glimmer, let anePrefill, !anePrefill.isEmpty {
            parts.append("ANE \(anePrefill)")
        }
        let drafterLabel: String = {
            switch drafter {
            case nil, "", "auto": return "Auto"
            case "mtp": return "MTP"
            case "dflash2": return "DFlash2"
            case "mtp_rtr2": return "MTP (RTR2)"
            case "mtp_stock": return "MTP (Stock)"
            case "none": return "No drafter"
            case let custom?: return custom
            }
        }()
        parts.append(drafterLabel)
        parts.append("effort \(reasoningEffort)")
        if let temp {
            parts.append(String(format: "temp %.1f", temp))
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - Private Normalization

    private static func normalizedOptionalString(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    internal static func normalizedAnePrefill(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard trimmed == "auto" || trimmed == "on" || trimmed == "off" else {
            return nil
        }
        return trimmed
    }
}
