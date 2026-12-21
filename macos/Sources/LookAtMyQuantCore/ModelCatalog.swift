import Foundation

public enum ModelFamily: String, Codable, CaseIterable, Identifiable, Sendable {
    case qwen4
    case mistral5

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .qwen4: return "Qwen4-35B-A3B"
        case .mistral5: return "Mistral 5 Nano (95B)"
        }
    }

    public var shortName: String {
        switch self {
        case .qwen4: return "Qwen4 35B"
        case .mistral5: return "Mistral 5 Nano"
        }
    }
}

public enum Mistral5Preset: String, CaseIterable, Identifiable, Sendable {
    case auto
    case all
    case mac24GB = "24gb_mac"
    case gb16 = "16gb"
    case gb12 = "12gb"

    public var id: String { rawValue }

    /// Config value persisted in `config.json` (`nil` for `auto`).
    public var configValue: String? {
        self == .auto ? nil : rawValue
    }

    public static func fromConfig(_ raw: String?) -> Mistral5Preset {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty,
              trimmed != "auto"
        else {
            return .auto
        }
        return Mistral5Preset(rawValue: trimmed) ?? .auto
    }

    public var label: String {
        switch self {
        case .auto: return "Auto"
        case .all: return "Resident (all)"
        case .mac24GB: return "24gb_mac (10.8 GB RAM)"
        case .gb16: return "16gb (13.3 GB RAM)"
        case .gb12: return "12gb (10.3 GB RAM)"
        }
    }

    public var shortLabel: String {
        switch self {
        case .auto: return "Auto"
        case .all: return "Resident"
        case .mac24GB: return "24gb_mac"
        case .gb16: return "16gb"
        case .gb12: return "12gb"
        }
    }
}

public enum ModelDistributionKind: String, Codable, Sendable {
    case whole
    case split
}

public enum HardwareFit: String, Codable, Sendable, Comparable {
    case ideal
    case fits
    case tight
    case tooLarge

    private var rank: Int {
        switch self {
        case .ideal: return 0
        case .fits: return 1
        case .tight: return 2
        case .tooLarge: return 3
        }
    }

    public static func < (lhs: HardwareFit, rhs: HardwareFit) -> Bool {
        lhs.rank < rhs.rank
    }

    public var label: String {
        switch self {
        case .ideal: return "Recommended"
        case .fits: return "Fits"
        case .tight: return "Tight"
        case .tooLarge: return "Too large"
        }
    }
}

public struct ModelTier: Identifiable, Equatable, Sendable {
    public let id: String
    public let family: ModelFamily
    public let repoId: String
    public let fullTableRepoId: String
    public let shortName: String
    public let displayName: String
    public let tagline: String
    public let ramGB: Double
    public let swiftRamGB: Double?
    public let compactDiskGB: Double
    public let fullTableDiskGB: Double
    public let kind: ModelDistributionKind
    public let defaultRouterMode: String?
    public let streaming24GBRamGB: Double?
    public let streaming16GBRamGB: Double?
    public let streaming12GBRamGB: Double?

    public init(
        repoId: String,
        fullTableRepoId: String,
        shortName: String,
        displayName: String,
        tagline: String,
        ramGB: Double,
        swiftRamGB: Double? = nil,
        compactDiskGB: Double,
        fullTableDiskGB: Double,
        kind: ModelDistributionKind,
        defaultRouterMode: String?,
        family: ModelFamily = .qwen4,
        streaming24GBRamGB: Double? = nil,
        streaming16GBRamGB: Double? = nil,
        streaming12GBRamGB: Double? = nil
    ) {
        self.id = repoId
        self.family = family
        self.repoId = repoId
        self.fullTableRepoId = fullTableRepoId
        self.shortName = shortName
        self.displayName = displayName
        self.tagline = tagline
        self.ramGB = ramGB
        self.swiftRamGB = swiftRamGB
        self.compactDiskGB = compactDiskGB
        self.fullTableDiskGB = fullTableDiskGB
        self.kind = kind
        self.defaultRouterMode = defaultRouterMode
        self.streaming24GBRamGB = streaming24GBRamGB
        self.streaming16GBRamGB = streaming16GBRamGB
        self.streaming12GBRamGB = streaming12GBRamGB
    }

    public var supportsSwiftOverlay: Bool {
        family == .qwen4 && kind == .whole
    }

    public var supportsFullTable: Bool {
        family == .qwen4
    }

    public func effectiveSwiftOverlay(_ requested: Bool) -> Bool {
        requested && supportsSwiftOverlay
    }

    public func ramGB(swiftOverlay: Bool) -> Double {
        if family == .qwen4, swiftOverlay, let swiftRamGB {
            return swiftRamGB
        }
        return ramGB
    }

    public func diskGB(fullTable: Bool, swiftOverlay: Bool = false) -> Double {
        let base = (supportsFullTable && fullTable) ? fullTableDiskGB : compactDiskGB
        return base + (effectiveSwiftOverlay(swiftOverlay) ? ModelCatalog.swiftOverlayDiskGB : 0.0)
    }

    public func displayName(swiftOverlay: Bool) -> String {
        if effectiveSwiftOverlay(swiftOverlay) {
            return "Swift-Qwen4-35B-A3B · \(shortName)"
        }
        return displayName
    }

    public func effectiveRepoId(fullTable: Bool) -> String {
        (supportsFullTable && fullTable) ? fullTableRepoId : repoId
    }

    public func recommendedRouterMode(for hardware: HardwareProfile) -> String? {
        guard family == .qwen4, kind == .split else { return nil }
        if repoId.hasSuffix("-3.5-17.1GB") {
            return hardware.memoryGB >= 15.0 ? "balanced" : "fast"
        }
        return defaultRouterMode ?? "balanced"
    }

    public func recommendedPreset(for hardware: HardwareProfile) -> String? {
        guard family == .mistral5 else { return nil }
        if hardware.memoryGB >= ramGB + 8.0 {
            return "all"
        }
        if hardware.memoryGB >= 22.0 {
            return "24gb_mac"
        }
        if hardware.memoryGB >= 15.0 {
            return "16gb"
        }
        return "12gb"
    }

    public func effectiveRamGB(
        for hardware: HardwareProfile,
        preset: String? = nil,
        swiftOverlay: Bool = false
    ) -> Double {
        guard family == .mistral5 else {
            return ramGB(swiftOverlay: swiftOverlay)
        }
        let resolved: String
        if let preset = preset?.trimmingCharacters(in: .whitespacesAndNewlines),
           !preset.isEmpty,
           preset != "auto"
        {
            resolved = preset
        } else {
            resolved = recommendedPreset(for: hardware) ?? "all"
        }
        switch resolved {
        case "all":
            return ramGB
        case "24gb_mac":
            return streaming24GBRamGB ?? 10.8
        case "16gb":
            return streaming16GBRamGB ?? 13.3
        case "12gb":
            return streaming12GBRamGB ?? 10.3
        case "24gb":
            return min(ramGB, 20.5)
        case "32gb_5090":
            return min(ramGB, 26.5)
        default:
            return ramGB
        }
    }

    public func effectivePresetLabel(for hardware: HardwareProfile, preset: String? = nil) -> String? {
        guard family == .mistral5 else { return nil }
        let resolved: String
        if let preset = preset?.trimmingCharacters(in: .whitespacesAndNewlines),
           !preset.isEmpty,
           preset != "auto"
        {
            resolved = preset
        } else {
            resolved = recommendedPreset(for: hardware) ?? "all"
        }
        return resolved == "all" ? "Resident" : resolved
    }
}

public struct ModelRecommendation: Equatable, Sendable {
    public let primaryTier: ModelTier
    public let recommendedRouterMode: String?
    public let reason: String
    public let fitsByRepoId: [String: HardwareFit]

    public func fit(for tier: ModelTier) -> HardwareFit {
        fitsByRepoId[tier.repoId] ?? .fits
    }
}

public enum LocalDownloadStatus: Equatable, Sendable {
    case notDownloaded
    case downloaded(sizeBytes: Int64)
    case localFolder(sizeBytes: Int64)

    public var isAvailableLocally: Bool {
        switch self {
        case .notDownloaded: return false
        case .downloaded, .localFolder: return true
        }
    }

    public var sizeBytes: Int64? {
        switch self {
        case .notDownloaded: return nil
        case .downloaded(let bytes), .localFolder(let bytes): return bytes
        }
    }
}

/// Curated Qwen4-35B-A3B model catalog, hardware-fit recommender, and local Hugging Face cache scanner.
public enum ModelCatalog {
    public static let swiftOverlayDiskGB: Double = 2.56
    public static let swiftOverlayRevisionPrefix = "b4be5d497ee6"

    public static let tier18_6 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable",
        shortName: "18.6 GB",
        displayName: "Qwen4-35B-A3B · 18.6 GB",
        tagline: "Whole checkpoint (32 GB+ RAM)",
        ramGB: 18.57,
        swiftRamGB: 19.85,
        compactDiskGB: 26.49,
        fullTableDiskGB: 60.57,
        kind: .whole,
        defaultRouterMode: nil
    )

    public static let tier14_0 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-FullTable",
        shortName: "14.0 GB",
        displayName: "Qwen4-35B-A3B · 14.0 GB",
        tagline: "Whole checkpoint (24 GB+ RAM)",
        ramGB: 14.02,
        swiftRamGB: 15.50,
        compactDiskGB: 21.94,
        fullTableDiskGB: 56.03,
        kind: .whole,
        defaultRouterMode: nil
    )

    public static let tier11_8 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB-FullTable",
        shortName: "11.8 GB",
        displayName: "Qwen4-35B-A3B · 11.8 GB",
        tagline: "Compact whole checkpoint",
        ramGB: 11.85,
        swiftRamGB: 13.38,
        compactDiskGB: 19.77,
        fullTableDiskGB: 53.86,
        kind: .whole,
        defaultRouterMode: nil
    )

    public static let tier5_3 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-51.6GB-FullTable",
        shortName: "5.3 GB Split",
        displayName: "Qwen4-35B-A3B · 5.3+17.5 GB Split",
        tagline: "Split checkpoint (5.3 GB in RAM)",
        ramGB: 5.30,
        compactDiskGB: 22.09,
        fullTableDiskGB: 56.18,
        kind: .split,
        defaultRouterMode: "balanced"
    )

    public static let tier3_5 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-51.2GB-FullTable",
        shortName: "3.5 GB Split",
        displayName: "Qwen4-35B-A3B · 3.5+17.1 GB Split",
        tagline: "Split checkpoint (3.5 GB in RAM)",
        ramGB: 3.50,
        compactDiskGB: 19.93,
        fullTableDiskGB: 54.01,
        kind: .split,
        defaultRouterMode: "balanced"
    )

    public static let allTiers: [ModelTier] = [
        tier18_6,
        tier14_0,
        tier11_8,
        tier5_3,
        tier3_5,
    ]

    public static let qwen4Tiers: [ModelTier] = allTiers

    public static let nano38 = ModelTier(
        repoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        fullTableRepoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB",
        shortName: "Nano 38 GB",
        displayName: "Mistral 5 Nano · 38 GB",
        tagline: "95B-A7B checkpoint (48 GB+ resident, streams at 10.8 GB on 24 GB Mac)",
        ramGB: 38.4,
        compactDiskGB: 40.0,
        fullTableDiskGB: 40.0,
        kind: .whole,
        defaultRouterMode: nil,
        family: .mistral5,
        streaming24GBRamGB: 10.8,
        streaming16GBRamGB: 13.3,
        streaming12GBRamGB: 10.3
    )

    public static let nano32 = ModelTier(
        repoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        fullTableRepoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB",
        shortName: "Nano 32 GB",
        displayName: "Mistral 5 Nano · 32 GB",
        tagline: "95B-A7B checkpoint (48 GB+ resident, streams at 10.8 GB on 24 GB Mac)",
        ramGB: 32.5,
        compactDiskGB: 34.1,
        fullTableDiskGB: 34.1,
        kind: .whole,
        defaultRouterMode: nil,
        family: .mistral5,
        streaming24GBRamGB: 10.8,
        streaming16GBRamGB: 13.3,
        streaming12GBRamGB: 10.3
    )

    public static let nano24 = ModelTier(
        repoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        fullTableRepoId: "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        shortName: "Nano 24 GB",
        displayName: "Mistral 5 Nano · 24 GB",
        tagline: "95B-A7B checkpoint (32 GB+ resident, streams down to 10.3 GB)",
        ramGB: 24.0,
        compactDiskGB: 25.7,
        fullTableDiskGB: 25.7,
        kind: .whole,
        defaultRouterMode: nil,
        family: .mistral5,
        streaming24GBRamGB: 10.8,
        streaming16GBRamGB: 13.3,
        streaming12GBRamGB: 10.3
    )

    public static let mistral5Tiers: [ModelTier] = [
        nano38,
        nano32,
        nano24,
    ]

    public static let allCatalogTiers: [ModelTier] = allTiers + mistral5Tiers

    public static func tiers(for family: ModelFamily) -> [ModelTier] {
        switch family {
        case .qwen4: return allTiers
        case .mistral5: return mistral5Tiers
        }
    }

    public static let mistral5ManifestFormats: Set<String> = [
        "mistral5-nano-lamq-v1",
        "mistral5-nano-lamq-mixed-v1",
    ]

    public static func tier(matching modelRef: String) -> ModelTier? {
        let normalized = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        let unwrapped = normalized.hasPrefix("Swift-") ? String(normalized.dropFirst("Swift-".count)) : normalized
        return allCatalogTiers.first { tier in
            let repoLeaf = String(tier.repoId.split(separator: "/").last ?? "")
            let fullLeaf = String(tier.fullTableRepoId.split(separator: "/").last ?? "")
            return tier.repoId == normalized
                || tier.fullTableRepoId == normalized
                || unwrapped == repoLeaf
                || unwrapped == fullLeaf
                || normalized.hasSuffix("/" + repoLeaf)
                || normalized.hasSuffix("/" + fullLeaf)
        }
    }

    /// Detects whether `modelRef` is a Mistral 5 Nano (NemoChonk) checkpoint by catalog match, local manifest, or repo name.
    public static func isMistral5Model(_ modelRef: String) -> Bool {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if tier(matching: trimmed)?.family == .mistral5 {
            return true
        }
        let expanded = AppPaths.expandPath(trimmed)
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix(".") || FileManager.default.fileExists(atPath: expanded) {
            let manifestURL = URL(fileURLWithPath: expanded, isDirectory: true)
                .appendingPathComponent("manifest.json")
            if let data = try? Data(contentsOf: manifestURL),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let format = obj["format"] as? String
            {
                return mistral5ManifestFormats.contains(format) || format.hasPrefix("mistral5-nano-lamq-")
            }
        }
        let lowered = trimmed.lowercased()
        return lowered.contains("mistral-5-nano")
            || lowered.contains("mistral5-nano")
            || lowered.contains("nemochonk")
    }

    public static func family(for modelRef: String) -> ModelFamily {
        isMistral5Model(modelRef) ? .mistral5 : .qwen4
    }

    public static func displayName(for modelRef: String, swiftOverlay: Bool = false) -> String {
        let isNano = isMistral5Model(modelRef)
        let isPrefixedSwift = !isNano && (modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(separator: "/")
            .last
            .map { $0.lowercased().hasPrefix("swift-") } ?? false)
        let effectiveSwift = !isNano && (swiftOverlay || isPrefixedSwift)
        if let tier = tier(matching: modelRef) {
            return tier.displayName(swiftOverlay: effectiveSwift)
        }
        let trimmed = modelRef.trimmingCharacters(in: CharacterSet(charactersIn: "/ "))
        let leaf: String
        if let last = trimmed.split(separator: "/").last {
            leaf = String(last)
        } else {
            leaf = trimmed.isEmpty ? "Unknown Model" : trimmed
        }
        if effectiveSwift && !leaf.lowercased().contains("swift") {
            return "Swift-\(leaf)"
        }
        return leaf
    }

    /// Recommends the best Qwen4-35B-A3B checkpoint and classifies every catalog tier for the given Mac hardware.
    public static func recommend(for hardware: HardwareProfile, swiftOverlay: Bool = false) -> ModelRecommendation {
        let ramGB = hardware.memoryGB

        if swiftOverlay {
            if ramGB >= 32.0 {
                return ModelRecommendation(
                    primaryTier: tier18_6,
                    recommendedRouterMode: nil,
                    reason: "BF16 attention overlay fits in \(hardware.memoryRoundedGB) GB RAM.",
                    fitsByRepoId: [
                        tier18_6.repoId: .ideal,
                        tier14_0.repoId: .ideal,
                        tier11_8.repoId: .fits,
                        tier5_3.repoId: .tooLarge,
                        tier3_5.repoId: .tooLarge,
                    ]
                )
            }

            if ramGB >= 22.0 {
                return ModelRecommendation(
                    primaryTier: tier11_8,
                    recommendedRouterMode: nil,
                    reason: "Fits in \(hardware.memoryRoundedGB) GB RAM with BF16 attention and 256K KV cache.",
                    fitsByRepoId: [
                        tier18_6.repoId: .tooLarge,
                        tier14_0.repoId: .fits,
                        tier11_8.repoId: .ideal,
                        tier5_3.repoId: .tooLarge,
                        tier3_5.repoId: .tooLarge,
                    ]
                )
            }

            return ModelRecommendation(
                primaryTier: tier11_8,
                recommendedRouterMode: nil,
                reason: "Swift BF16 attention requires a whole checkpoint (24 GB+ RAM recommended).",
                fitsByRepoId: [
                    tier18_6.repoId: .tooLarge,
                    tier14_0.repoId: .tooLarge,
                    tier11_8.repoId: .tooLarge,
                    tier5_3.repoId: .tooLarge,
                    tier3_5.repoId: .tooLarge,
                ]
            )
        }

        if ramGB >= 32.0 {
            return ModelRecommendation(
                primaryTier: tier18_6,
                recommendedRouterMode: nil,
                reason: "Fits in \(hardware.memoryRoundedGB) GB RAM.",
                fitsByRepoId: [
                    tier18_6.repoId: .ideal,
                    tier14_0.repoId: .ideal,
                    tier11_8.repoId: .fits,
                    tier5_3.repoId: .fits,
                    tier3_5.repoId: .fits,
                ]
            )
        }

        if ramGB >= 22.0 {
            return ModelRecommendation(
                primaryTier: tier14_0,
                recommendedRouterMode: nil,
                reason: "Fits in \(hardware.memoryRoundedGB) GB RAM with 256K KV cache.",
                fitsByRepoId: [
                    tier18_6.repoId: .tight,
                    tier14_0.repoId: .ideal,
                    tier11_8.repoId: .fits,
                    tier5_3.repoId: .fits,
                    tier3_5.repoId: .fits,
                ]
            )
        }

        if ramGB >= 15.0 {
            return ModelRecommendation(
                primaryTier: tier3_5,
                recommendedRouterMode: "balanced",
                reason: "3.5 GB resident in RAM; remaining weights load from disk.",
                fitsByRepoId: [
                    tier18_6.repoId: .tooLarge,
                    tier14_0.repoId: .tooLarge,
                    tier11_8.repoId: .tight,
                    tier5_3.repoId: .fits,
                    tier3_5.repoId: .ideal,
                ]
            )
        }

        return ModelRecommendation(
            primaryTier: tier3_5,
            recommendedRouterMode: "fast",
            reason: "3.5 GB resident in RAM with fast routing.",
            fitsByRepoId: [
                tier18_6.repoId: .tooLarge,
                tier14_0.repoId: .tooLarge,
                tier11_8.repoId: .tooLarge,
                tier5_3.repoId: .tight,
                tier3_5.repoId: .ideal,
            ]
        )
    }

    /// Recommends the best Mistral 5 Nano (95B-A7B) edition and classifies all 3 editions for the given Mac hardware.
    public static func recommendMistral5(for hardware: HardwareProfile) -> ModelRecommendation {
        let ramGB = hardware.memoryGB

        if ramGB >= 46.5 {
            return ModelRecommendation(
                primaryTier: nano38,
                recommendedRouterMode: nil,
                reason: "Runs fully resident in \(hardware.memoryRoundedGB) GB RAM.",
                fitsByRepoId: [
                    nano38.repoId: .ideal,
                    nano32.repoId: .ideal,
                    nano24.repoId: .fits,
                ]
            )
        }

        if ramGB >= 40.5 {
            return ModelRecommendation(
                primaryTier: nano32,
                recommendedRouterMode: nil,
                reason: "Runs fully resident in \(hardware.memoryRoundedGB) GB RAM.",
                fitsByRepoId: [
                    nano38.repoId: .fits,
                    nano32.repoId: .ideal,
                    nano24.repoId: .ideal,
                ]
            )
        }

        if ramGB >= 32.0 {
            return ModelRecommendation(
                primaryTier: nano24,
                recommendedRouterMode: nil,
                reason: "Runs fully resident in \(hardware.memoryRoundedGB) GB RAM.",
                fitsByRepoId: [
                    nano38.repoId: .fits,
                    nano32.repoId: .fits,
                    nano24.repoId: .ideal,
                ]
            )
        }

        if ramGB >= 22.0 {
            return ModelRecommendation(
                primaryTier: nano24,
                recommendedRouterMode: nil,
                reason: "Streams at 10.8 GB peak RAM via 24gb_mac preset.",
                fitsByRepoId: [
                    nano38.repoId: .fits,
                    nano32.repoId: .fits,
                    nano24.repoId: .ideal,
                ]
            )
        }

        if ramGB >= 15.0 {
            return ModelRecommendation(
                primaryTier: nano24,
                recommendedRouterMode: nil,
                reason: "Streams at 13.3 GB peak RAM via 16gb preset.",
                fitsByRepoId: [
                    nano38.repoId: .tight,
                    nano32.repoId: .tight,
                    nano24.repoId: .ideal,
                ]
            )
        }

        if ramGB >= 11.0 {
            return ModelRecommendation(
                primaryTier: nano24,
                recommendedRouterMode: nil,
                reason: "Streams at 10.3 GB peak RAM via 12gb preset.",
                fitsByRepoId: [
                    nano38.repoId: .tooLarge,
                    nano32.repoId: .tooLarge,
                    nano24.repoId: .tight,
                ]
            )
        }

        return ModelRecommendation(
            primaryTier: nano24,
            recommendedRouterMode: nil,
            reason: "Mistral 5 Nano requires at least 12 GB unified memory.",
            fitsByRepoId: [
                nano38.repoId: .tooLarge,
                nano32.repoId: .tooLarge,
                nano24.repoId: .tooLarge,
            ]
        )
    }

    public static func fit(for tier: ModelTier, hardware: HardwareProfile, swiftOverlay: Bool = false) -> HardwareFit {
        if tier.family == .mistral5 {
            return recommendMistral5(for: hardware).fit(for: tier)
        }
        return recommend(for: hardware, swiftOverlay: swiftOverlay).fit(for: tier)
    }

    /// Directory inside `hfHome` where auto-built Swift overlays are stored.
    public static func swiftOverlaysDirectory(hfHome: URL) -> URL {
        let base = hfHome.lastPathComponent == "hub" ? hfHome.deletingLastPathComponent() : hfHome
        return base.appendingPathComponent("lamq6-overlays", isDirectory: true)
    }

    /// Checks whether a local model folder path is already a built weight-overlay checkpoint.
    public static func isLocalOverlayDirectory(_ modelRef: String) -> Bool {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") || trimmed.hasPrefix("~") else { return false }
        let manifestURL = URL(fileURLWithPath: AppPaths.expandPath(trimmed), isDirectory: true)
            .appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let overlay = obj["weight_overlay"] as? [String: Any]
        else {
            return false
        }
        return !overlay.isEmpty
    }

    /// Checks whether a completed Swift overlay exists in `<hfHome>/lamq6-overlays/` for `repoId`.
    public static func localSwiftOverlayStatus(
        for repoId: String,
        hfHome: URL
    ) -> LocalDownloadStatus {
        let fm = FileManager.default
        let overlaysDir = swiftOverlaysDirectory(hfHome: hfHome)
        guard let entries = try? fm.contentsOfDirectory(
            at: overlaysDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return .notDownloaded
        }
        let prefix = "swift-" + repoId.replacingOccurrences(of: "/", with: "--") + "-"
        let suffix = "-\(swiftOverlayRevisionPrefix)"
        for entry in entries {
            let name = entry.lastPathComponent
            guard name.hasPrefix(prefix), name.hasSuffix(suffix) else { continue }
            let manifestURL = entry.appendingPathComponent("manifest.json")
            guard let vals = try? manifestURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
                  vals.isRegularFile == true,
                  vals.isSymbolicLink != true
            else {
                continue
            }
            let bytes = directoryLogicalSize(at: entry, skipIncomplete: true)
            if bytes > 0 {
                return .downloaded(sizeBytes: bytes)
            }
        }
        return .notDownloaded
    }

    /// Returns true if any completed Swift overlay exists in `<hfHome>/lamq6-overlays/` and can be reused offline.
    public static func hasAnyReusableSwiftOverlay(hfHome: URL) -> Bool {
        let fm = FileManager.default
        let overlaysDir = swiftOverlaysDirectory(hfHome: hfHome)
        guard let entries = try? fm.contentsOfDirectory(
            at: overlaysDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        let suffix = "-\(swiftOverlayRevisionPrefix)"
        return entries.contains { entry in
            let name = entry.lastPathComponent
            guard name.hasPrefix("swift-"), name.hasSuffix(suffix) else { return false }
            let manifestURL = entry.appendingPathComponent("manifest.json")
            guard let vals = try? manifestURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else {
                return false
            }
            return vals.isRegularFile == true && vals.isSymbolicLink != true
        }
    }

    /// Resolves the effective Hugging Face cache home directory (`config.hfHome` -> `HF_HOME` env -> `~/.cache/huggingface`).
    public static func resolvedHuggingFaceHome(
        configuredHfHome: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AppPaths.homeDirectory()
    ) -> URL {
        if let configuredHfHome, !configuredHfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: AppPaths.expandPath(configuredHfHome, home: home), isDirectory: true)
        }
        if let envHf = environment["HF_HOME"], !envHf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: AppPaths.expandPath(envHf, home: home), isDirectory: true)
        }
        return AppPaths.defaultHuggingFaceHome(home: home)
    }

    /// Inspects whether a Hugging Face repo ID or local model directory is already available on disk.
    public static func localDownloadStatus(
        for modelRef: String,
        hfHome: URL
    ) -> LocalDownloadStatus {
        let fm = FileManager.default
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .notDownloaded }

        // Check direct local directory first.
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") {
            let expanded = AppPaths.expandPath(trimmed)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
                let bytes = directoryLogicalSize(at: URL(fileURLWithPath: expanded, isDirectory: true))
                return .localFolder(sizeBytes: bytes)
            }
            return .notDownloaded
        }

        // Hugging Face Hub cache folder format: models--<org>--<repo>
        let cacheFolderName = "models--" + trimmed.replacingOccurrences(of: "/", with: "--")
        let candidateRoots = [
            hfHome.appendingPathComponent("hub", isDirectory: true).appendingPathComponent(cacheFolderName, isDirectory: true),
            hfHome.appendingPathComponent(cacheFolderName, isDirectory: true),
        ]

        for repoCacheDir in candidateRoots {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: repoCacheDir.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            let snapshotsDir = repoCacheDir.appendingPathComponent("snapshots", isDirectory: true)
            guard let revisions = try? fm.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }

            let hasCompleteSnapshot = revisions.contains { revDir in
                guard let entries = try? fm.contentsOfDirectory(atPath: revDir.path), !entries.isEmpty else {
                    return false
                }
                return entries.contains { name in
                    name == "config.json"
                        || name == "manifest.json"
                        || name.hasSuffix(".safetensors")
                        || name.hasSuffix(".bin")
                        || name.hasSuffix(".json")
                }
            }

            if hasCompleteSnapshot {
                let blobsDir = repoCacheDir.appendingPathComponent("blobs", isDirectory: true)
                var blobsIsDir: ObjCBool = false
                let totalBytes: Int64
                if fm.fileExists(atPath: blobsDir.path, isDirectory: &blobsIsDir), blobsIsDir.boolValue {
                    totalBytes = directoryLogicalSize(at: blobsDir, skipIncomplete: true)
                } else {
                    totalBytes = directoryLogicalSize(at: snapshotsDir, skipIncomplete: true)
                }
                if totalBytes > 0 {
                    return .downloaded(sizeBytes: totalBytes)
                }
            }
        }

        return .notDownloaded
    }

    /// Computes total file bytes under a directory without double-counting hardlinked/symlinked blobs.
    public static func directoryLogicalSize(at url: URL, skipIncomplete: Bool = false) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .fileResourceIdentifierKey],
            options: [.skipsPackageDescendants]
        ) else {
            return 0
        }

        var seenIds = Set<Data>()
        var total: Int64 = 0

        for case let fileURL as URL in enumerator {
            if skipIncomplete && fileURL.lastPathComponent.hasSuffix(".incomplete") {
                continue
            }
            guard let values = try? fileURL.resourceValues(forKeys: [
                .isRegularFileKey,
                .isSymbolicLinkKey,
                .fileSizeKey,
                .fileResourceIdentifierKey,
            ]) else {
                continue
            }
            // Skip symlinks (snapshots point into blobs/; counting regular files avoids duplicates).
            if values.isSymbolicLink == true {
                continue
            }
            guard values.isRegularFile == true else { continue }
            if let idObj = values.fileResourceIdentifier as? NSObject {
                let key = Data(idObj.description.utf8)
                if !seenIds.insert(key).inserted {
                    continue
                }
            }
            total += Int64(values.fileSize ?? 0)
        }
        return total
    }
}
