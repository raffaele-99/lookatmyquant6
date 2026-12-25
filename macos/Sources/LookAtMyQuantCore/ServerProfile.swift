import Foundation

/// Named server preset stored in shared `config.json` alongside `AppConfig`.
/// Field names and semantics match Python `runtime_mlx/service.py:ServerProfile` exactly.
public struct ServerProfile: Codable, Identifiable, Equatable, Sendable {
    public var id: String
    public var name: String
    public var model: String
    public var modelId: String?
    public var context: Int?
    public var globalKv: String
    public var reasoningEffort: String
    public var routerMode: String?
    public var gpuExpertCacheMb: Int
    public var drafter: String?
    public var fullTable: Bool
    public var swiftOverlay: Bool
    public var preset: String?
    public var cacheGb: Double?
    public var temp: Double?
    public var topP: Double?
    public var topK: Int?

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
        temp: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil
    ) {
        let normId = Self.normalizeId(id.isEmpty ? name : id)
        self.id = normId.isEmpty ? "profile" : normId
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        self.name = trimmedName.isEmpty ? self.id.capitalized : trimmedName
        self.model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        self.modelId = Self.normalizedOptionalString(modelId)
        self.context = context
        let kvTrim = globalKv.trimmingCharacters(in: .whitespacesAndNewlines)
        self.globalKv = kvTrim.isEmpty ? "q8_0" : kvTrim
        let effTrim = reasoningEffort.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.reasoningEffort = effTrim.isEmpty ? "medium" : effTrim
        self.routerMode = Self.normalizedOptionalString(routerMode)
        self.gpuExpertCacheMb = max(0, gpuExpertCacheMb)
        let normDrafter = Self.normalizedOptionalString(drafter)
        self.drafter = (normDrafter == "auto") ? nil : normDrafter
        self.fullTable = fullTable
        self.swiftOverlay = swiftOverlay
        let normPreset = Self.normalizedOptionalString(preset)
        self.preset = (normPreset == "auto") ? nil : normPreset
        if let cacheGb, cacheGb.isFinite, cacheGb >= 0 {
            self.cacheGb = cacheGb
        } else {
            self.cacheGb = nil
        }
        self.temp = temp
        self.topP = topP
        self.topK = topK
    }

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
        case temp
        case topP = "top_p"
        case topK = "top_k"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rawName = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        let rawId = try c.decodeIfPresent(String.self, forKey: .id) ?? rawName
        let model = try c.decodeIfPresent(String.self, forKey: .model) ?? AppConfig.defaultModel
        self.init(
            id: rawId,
            name: rawName,
            model: model,
            modelId: try c.decodeIfPresent(String.self, forKey: .modelId),
            context: try c.decodeIfPresent(Int.self, forKey: .context) ?? 262_144,
            globalKv: try c.decodeIfPresent(String.self, forKey: .globalKv) ?? "q8_0",
            reasoningEffort: try c.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? "medium",
            routerMode: try c.decodeIfPresent(String.self, forKey: .routerMode),
            gpuExpertCacheMb: try c.decodeIfPresent(Int.self, forKey: .gpuExpertCacheMb) ?? 0,
            drafter: try c.decodeIfPresent(String.self, forKey: .drafter),
            fullTable: try c.decodeIfPresent(Bool.self, forKey: .fullTable) ?? false,
            swiftOverlay: try c.decodeIfPresent(Bool.self, forKey: .swiftOverlay) ?? false,
            preset: try c.decodeIfPresent(String.self, forKey: .preset),
            cacheGb: try c.decodeIfPresent(Double.self, forKey: .cacheGb),
            temp: try c.decodeIfPresent(Double.self, forKey: .temp),
            topP: try c.decodeIfPresent(Double.self, forKey: .topP),
            topK: try c.decodeIfPresent(Int.self, forKey: .topK)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(name, forKey: .name)
        try c.encode(model, forKey: .model)
        try c.encode(modelId, forKey: .modelId)
        try c.encode(context, forKey: .context)
        try c.encode(globalKv, forKey: .globalKv)
        try c.encode(reasoningEffort, forKey: .reasoningEffort)
        try c.encode(routerMode, forKey: .routerMode)
        try c.encode(max(0, gpuExpertCacheMb), forKey: .gpuExpertCacheMb)
        try c.encode(drafter, forKey: .drafter)
        try c.encode(fullTable, forKey: .fullTable)
        try c.encode(swiftOverlay, forKey: .swiftOverlay)
        try c.encode(preset, forKey: .preset)
        try c.encode(cacheGb, forKey: .cacheGb)
        try c.encode(temp, forKey: .temp)
        try c.encode(topP, forKey: .topP)
        try c.encode(topK, forKey: .topK)
    }

    /// Normalizes a profile name or ID into a lowercase URL-safe slug matching Python `normalize_profile_id`.
    public static func normalizeId(_ raw: String) -> String {
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var out = ""
        var prevDash = false
        for scalar in lower.unicodeScalars {
            let isAllowed = (scalar.value >= 97 && scalar.value <= 122) || (scalar.value >= 48 && scalar.value <= 57)
            if isAllowed {
                out.unicodeScalars.append(scalar)
                prevDash = false
            } else if !prevDash && !out.isEmpty {
                out.append("-")
                prevDash = true
            }
        }
        while out.hasSuffix("-") {
            out.removeLast()
        }
        return String(out.prefix(64))
    }

    private static func normalizedOptionalString(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Default Chat and Coding profiles matching Python `default_profiles_for_hardware`.
    public static func defaultProfiles(
        model: String = AppConfig.defaultModel,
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

    /// Compact human-readable subtitle for popover and Settings rows.
    public var summaryText: String {
        var parts: [String] = []
        if let tier = ModelCatalog.tier(matching: model) {
            parts.append(tier.shortName)
        } else {
            let leaf = model.split(separator: "/").last.map(String.init) ?? model
            parts.append(leaf)
        }
        let isNano = ModelCatalog.isMistral5Model(model)
        if isNano, let preset, !preset.isEmpty {
            parts.append(preset == "all" ? "Resident" : preset)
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
}
