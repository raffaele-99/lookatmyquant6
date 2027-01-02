import Foundation

/// Curated checkpoint entry across Qwen4-35B-A3B, Mistral 5 Nano, and Muse Glimmer 1.5.
public struct ModelTier: Identifiable, Equatable, Sendable {
    /// Unique identifier matching `repoId`.
    public let id: String

    /// Model family this tier belongs to.
    public let family: ModelFamily

    /// Primary Hugging Face repository ID.
    public let repoId: String

    /// Full n-gram table Hugging Face repository ID (identical to `repoId` when unsupported).
    public let fullTableRepoId: String

    /// Short display label (for example, `"11.8 GB"` or `"Glimmer TCQ 4-bit"`).
    public let shortName: String

    /// Full display label for cards and pickers.
    public let displayName: String

    /// Concise hardware-fit description.
    public let tagline: String

    /// Estimated peak unified memory in GB under default configuration.
    public let ramGB: Double

    /// Estimated peak unified memory in GB when the Qwen4 Swift BF16 overlay is active.
    public let swiftRamGB: Double?

    /// Disk footprint in GB for the standard checkpoint.
    public let compactDiskGB: Double

    /// Disk footprint in GB when paired with the full 16-bit n-gram table.
    public let fullTableDiskGB: Double

    /// Whole or split weight distribution layout.
    public let kind: ModelDistributionKind

    /// Default split router mode for split Qwen4 checkpoints.
    public let defaultRouterMode: String?

    /// Peak RAM in GB under Mistral 5 Nano's `24gb_mac` preset.
    public let streaming24GBRamGB: Double?

    /// Peak RAM in GB under Mistral 5 Nano's `16gb` preset.
    public let streaming16GBRamGB: Double?

    /// Peak RAM in GB under Mistral 5 Nano's `12gb` preset.
    public let streaming12GBRamGB: Double?

    /// Default global KV cache quantisation mode (used by Muse Glimmer 1.5 tiers).
    public let defaultGlobalKv: String?

    /// Default companion speculative drafter repo ID or preset (for example, DFlash-2 on Glimmer).
    public let defaultDrafter: String?

    /// Quantisation recipe identifier (for example, `"stq-4bit"`, `"affine-mixed-4.67bpw"`).
    public let quantRecipe: String?

    /// Creates a curated model tier specification.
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
        streaming12GBRamGB: Double? = nil,
        defaultGlobalKv: String? = nil,
        defaultDrafter: String? = nil,
        quantRecipe: String? = nil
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
        self.defaultGlobalKv = defaultGlobalKv
        self.defaultDrafter = defaultDrafter
        self.quantRecipe = quantRecipe
    }

    // MARK: - Capabilities & Computed Specs

    /// Indicates whether this tier supports the Qwen4 Swift BF16 attention overlay.
    public var supportsSwiftOverlay: Bool {
        family == .qwen4 && kind == .whole
    }

    /// Indicates whether this tier supports the Qwen4 full 16-bit n-gram table.
    public var supportsFullTable: Bool {
        family == .qwen4
    }

    /// Indicates whether this tier supports DFlash-2 speculative drafting.
    public var supportsDFlash2: Bool {
        (family == .qwen4 && kind == .whole) || family == .glimmer
    }

    /// Resolves whether the Swift overlay is active given a user request.
    public func effectiveSwiftOverlay(_ requested: Bool) -> Bool {
        requested && supportsSwiftOverlay
    }

    /// Returns peak unified memory in GB, accounting for the Swift overlay when applicable.
    public func ramGB(swiftOverlay: Bool) -> Double {
        if family == .qwen4, swiftOverlay, let swiftRamGB {
            return swiftRamGB
        }
        return ramGB
    }

    /// Returns total disk footprint in GB for the selected table and overlay options.
    public func diskGB(fullTable: Bool, swiftOverlay: Bool = false) -> Double {
        let base = (supportsFullTable && fullTable) ? fullTableDiskGB : compactDiskGB
        return base + (effectiveSwiftOverlay(swiftOverlay) ? ModelCatalog.swiftOverlayDiskGB : 0.0)
    }

    /// Returns the display title reflecting whether the Swift overlay is active.
    public func displayName(swiftOverlay: Bool) -> String {
        if effectiveSwiftOverlay(swiftOverlay) {
            return "Swift-Qwen4-35B-A3B · \(shortName)"
        }
        return displayName
    }

    /// Returns the Hugging Face repo ID matching the requested n-gram table setting.
    public func effectiveRepoId(fullTable: Bool) -> String {
        (supportsFullTable && fullTable) ? fullTableRepoId : repoId
    }

    /// Returns the recommended split router mode for `hardware`, or `nil` for non-split tiers.
    public func recommendedRouterMode(for hardware: HardwareProfile) -> String? {
        guard family == .qwen4, kind == .split else { return nil }
        if repoId.hasSuffix("-3.5-17.1GB") {
            return hardware.memoryGB >= 15.0 ? "balanced" : "fast"
        }
        return defaultRouterMode ?? "balanced"
    }

    /// Returns the hardware-aware Mistral 5 Nano residency preset, or `nil` for other families.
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

    /// Returns the hardware-aware global KV cache mode for Muse Glimmer 1.5, or `nil` for other families.
    public func recommendedGlobalKv(for hardware: HardwareProfile) -> String? {
        guard family == .glimmer else { return nil }
        return ModelCatalog.recommendGlimmerGlobalKv(for: hardware)
    }

    /// Returns estimated peak unified memory in GB for `hardware` and active residency or overlay options.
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

    /// Returns a compact label for the active Mistral 5 Nano residency preset, or `nil` for other families.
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

/// Hardware-aware model recommendation and per-tier fit matrix for a single family.
public struct ModelRecommendation: Equatable, Sendable {
    /// Best default checkpoint for the host Mac.
    public let primaryTier: ModelTier

    /// Recommended split router mode when `primaryTier` is a split Qwen4 edition.
    public let recommendedRouterMode: String?

    /// Recommended global KV cache mode when recommending Muse Glimmer 1.5.
    public let recommendedGlobalKv: String?

    /// Short explanation of why `primaryTier` was chosen.
    public let reason: String

    /// Fit ratings keyed by `ModelTier.repoId`.
    public let fitsByRepoId: [String: HardwareFit]

    /// Creates a recommendation summary.
    public init(
        primaryTier: ModelTier,
        recommendedRouterMode: String? = nil,
        recommendedGlobalKv: String? = nil,
        reason: String,
        fitsByRepoId: [String: HardwareFit]
    ) {
        self.primaryTier = primaryTier
        self.recommendedRouterMode = recommendedRouterMode
        self.recommendedGlobalKv = recommendedGlobalKv
        self.reason = reason
        self.fitsByRepoId = fitsByRepoId
    }

    /// Returns the fit rating for `tier`.
    public func fit(for tier: ModelTier) -> HardwareFit {
        fitsByRepoId[tier.repoId] ?? .fits
    }
}

/// Local disk availability state for a Hugging Face repository or local checkpoint folder.
public enum LocalDownloadStatus: Equatable, Sendable {
    /// Checkpoint is not present in the inspected cache or directory.
    case notDownloaded
    /// Checkpoint exists in the local Hugging Face cache with `sizeBytes` logical bytes.
    case downloaded(sizeBytes: Int64)
    /// Checkpoint exists as a standalone local folder with `sizeBytes` logical bytes.
    case localFolder(sizeBytes: Int64)

    /// Indicates whether weights are already available locally without downloading.
    public var isAvailableLocally: Bool {
        switch self {
        case .notDownloaded: return false
        case .downloaded, .localFolder: return true
        }
    }

    /// Logical size in bytes on disk when locally available.
    public var sizeBytes: Int64? {
        switch self {
        case .notDownloaded: return nil
        case .downloaded(let bytes), .localFolder(let bytes): return bytes
        }
    }
}

/// Curated Qwen4-35B-A3B, Mistral 5 Nano, and Muse Glimmer 1.5 catalog, hardware recommender, and cache scanner.
public enum ModelCatalog {
    /// Additional disk footprint in GB for the Swift BF16 attention overlay.
    public static let swiftOverlayDiskGB: Double = 2.56

    /// Revision prefix identifying compatible Swift BF16 overlays on disk.
    public static let swiftOverlayRevisionPrefix = "b4be5d497ee6"

    /// Manifest filename emitted by `repack-glimmer` for `glimmer-lamq-1` bundles.
    public static let glimmerManifestFile = "lamq_glimmer_manifest.json"

    /// Default DFlash-2 drafter repository paired with Muse Glimmer 1.5.
    public static let glimmerDefaultDrafter = "netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"

    /// Manifest `format` strings identifying Mistral 5 Nano bundles.
    public static let mistral5ManifestFormats: Set<String> = [
        "mistral5-nano-lamq-v1",
        "mistral5-nano-lamq-mixed-v1",
    ]

    /// Manifest `format` strings identifying Muse Glimmer 1.5 bundles.
    public static let glimmerManifestFormats: Set<String> = [
        "glimmer-lamq-1",
        "muse_glimmer",
    ]

    // MARK: - Qwen4-35B-A3B Tiers

    /// Qwen4-35B-A3B 11.8 GB whole edition.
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

    /// Qwen4-35B-A3B 3.5 GB split edition.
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

    /// Qwen4-35B-A3B tiers for Macs with up to 24 GB of unified memory.
    public static let qwen4Tiers: [ModelTier] = [tier11_8, tier3_5]

    // MARK: - Mistral 5 Nano Tiers

    /// Mistral 5 Nano 38 GB edition.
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

    /// Mistral 5 Nano 32 GB edition.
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

    /// Mistral 5 Nano 24 GB edition.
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

    /// All 3 published Mistral 5 Nano tiers.
    public static let mistral5Tiers: [ModelTier] = [
        nano38,
        nano32,
        nano24,
    ]

    // MARK: - Muse Glimmer 1.5 Tiers

    /// Muse Glimmer 1.5 LayerFit TCQ 4-bit edition.
    public static let glimmerTCQ4 = ModelTier(
        repoId: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        fullTableRepoId: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        shortName: "Glimmer TCQ 4-bit",
        displayName: "Muse Glimmer 1.5 · TCQ 4-bit",
        tagline: "STQ trellis 4-bit build (13.5 GB RAM, DFlash-2)",
        ramGB: 13.5,
        compactDiskGB: 16.15,
        fullTableDiskGB: 16.15,
        kind: .whole,
        defaultRouterMode: nil,
        family: .glimmer,
        defaultGlobalKv: "q4_0",
        defaultDrafter: "netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        quantRecipe: "stq-4bit"
    )

    /// Muse Glimmer 1.5 LayerFit TCQ 3-bit edition.
    public static let glimmerTCQ3 = ModelTier(
        repoId: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit",
        fullTableRepoId: "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit",
        shortName: "Glimmer TCQ 3-bit",
        displayName: "Muse Glimmer 1.5 · TCQ 3-bit",
        tagline: "Compact STQ trellis 3-bit build (10.2 GB RAM, DFlash-2)",
        ramGB: 10.2,
        compactDiskGB: 12.68,
        fullTableDiskGB: 12.68,
        kind: .whole,
        defaultRouterMode: nil,
        family: .glimmer,
        defaultGlobalKv: "q8_0",
        defaultDrafter: "netprojects/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        quantRecipe: "stq-3bit"
    )

    /// Muse Glimmer 1.5 Mixed 4.67 bpw affine edition.
    public static let glimmerMixed467 = ModelTier(
        repoId: "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw",
        fullTableRepoId: "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw",
        shortName: "Glimmer Mixed 4.67bpw",
        displayName: "Muse Glimmer 1.5 · Mixed 4.67 bpw",
        tagline: "Calibrated mixed-precision affine build (15.3 GB RAM)",
        ramGB: 15.3,
        compactDiskGB: 17.39,
        fullTableDiskGB: 17.39,
        kind: .whole,
        defaultRouterMode: nil,
        family: .glimmer,
        defaultGlobalKv: "q4_0",
        defaultDrafter: "precisit/Muse-Glimmer-1.5-30B-assistant-MLX-4bit",
        quantRecipe: "affine-mixed-4.67bpw"
    )

    /// Muse Glimmer 1.5 Text QAD INT4 edition.
    public static let glimmerQADInt4 = ModelTier(
        repoId: "smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit",
        fullTableRepoId: "smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit",
        shortName: "Glimmer QAD INT4",
        displayName: "Muse Glimmer 1.5 · QAD INT4",
        tagline: "Text-only Meta QAD INT4 build (15.7 GB RAM)",
        ramGB: 15.7,
        compactDiskGB: 15.67,
        fullTableDiskGB: 15.67,
        kind: .whole,
        defaultRouterMode: nil,
        family: .glimmer,
        defaultGlobalKv: "q4_0",
        defaultDrafter: "seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit",
        quantRecipe: "affine-qad-4bit"
    )

    /// All 4 curated Muse Glimmer 1.5 tiers.
    public static let glimmerTiers: [ModelTier] = [
        glimmerTCQ4,
        glimmerTCQ3,
        glimmerMixed467,
        glimmerQADInt4,
    ]

    /// All curated tiers across Qwen4, Mistral 5 Nano, and Muse Glimmer 1.5.
    public static let allCatalogTiers: [ModelTier] = qwen4Tiers + mistral5Tiers + glimmerTiers

    /// Returns all curated tiers belonging to `family`.
    public static func tiers(for family: ModelFamily) -> [ModelTier] {
        switch family {
        case .qwen4: return qwen4Tiers
        case .mistral5: return mistral5Tiers
        case .glimmer: return glimmerTiers
        }
    }

    // MARK: - Lookup & Family Detection

    /// Extract the owner and repository only from a Hub snapshot directory.
    public static func hubSnapshotRepoId(for path: String) -> String? {
        guard path.contains("/snapshots/") else { return nil }
        let parts = path.split(separator: "/").suffix(3)
        guard parts.count == 3, parts.dropFirst().first == "snapshots",
              let repository = parts.first, repository.hasPrefix("models--"),
              parts.last != ".", parts.last != ".." else { return nil }
        let fields = repository.components(separatedBy: "--")
        guard fields.count == 3, !fields[1].isEmpty, !fields[2].isEmpty else { return nil }
        return "\(fields[1])/\(fields[2])"
    }

    /// Match the owner as well as the repository. Forks can have identical leaf names.
    public static func tier(forRepoId repoId: String) -> ModelTier? {
        allCatalogTiers.first {
            $0.repoId.caseInsensitiveCompare(repoId) == .orderedSame
                || $0.fullTableRepoId.caseInsensitiveCompare(repoId) == .orderedSame
        }
    }

    /// Resolves a catalogue tier from a Hub snapshot, repository ID, leaf name or `Swift-` prefixed ID.
    public static func tier(matching modelRef: String) -> ModelTier? {
        let normalized = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !normalized.isEmpty else { return nil }
        if let repoId = hubSnapshotRepoId(for: normalized) {
            return tier(forRepoId: repoId)
        }
        let unwrapped = normalized.hasPrefix("Swift-")
            ? String(normalized.dropFirst("Swift-".count))
            : normalized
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

    /// Detects whether `modelRef` refers to a Mistral 5 Nano checkpoint by catalog match, local manifest, or name.
    public static func isMistral5Model(_ modelRef: String) -> Bool {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if tier(matching: trimmed)?.family == .mistral5 {
            return true
        }
        let expanded = AnvilPaths.expandPath(trimmed)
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

    /// Detects whether `modelRef` refers to a Muse Glimmer 1.5 bundle or checkpoint.
    ///
    /// Inspects catalog matches, local `lamq_glimmer_manifest.json` / `manifest.json` format markers
    /// (`glimmer-lamq-1`, `muse_glimmer`), local `config.json` `model_type == "muse_glimmer"`,
    /// and repository/folder names containing `"glimmer"`.
    public static func isGlimmerModel(_ modelRef: String) -> Bool {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if tier(matching: trimmed)?.family == .glimmer {
            return true
        }
        let expanded = AnvilPaths.expandPath(trimmed)
        var isDir: ObjCBool = false
        if (trimmed.hasPrefix("/") || trimmed.hasPrefix("~") || trimmed.hasPrefix(".") || FileManager.default.fileExists(atPath: expanded)),
           FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir),
           isDir.boolValue
        {
            let dirURL = URL(fileURLWithPath: expanded, isDirectory: true)
            for manifestName in [glimmerManifestFile, "manifest.json"] {
                let manifestURL = dirURL.appendingPathComponent(manifestName)
                if let data = try? Data(contentsOf: manifestURL),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let format = obj["format"] as? String
                {
                    if glimmerManifestFormats.contains(format) || format.hasPrefix("glimmer-lamq") {
                        return true
                    }
                }
            }
            let configURL = dirURL.appendingPathComponent("config.json")
            if let data = try? Data(contentsOf: configURL),
               let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            {
                let topType = (cfg["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let textConfig = cfg["text_config"] as? [String: Any]
                let textType = (textConfig?["model_type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if topType == "muse_glimmer" || textType == "muse_glimmer" {
                    return true
                }
            }
        }
        return trimmed.lowercased().contains("glimmer")
    }

    /// Resolves the `ModelFamily` for `modelRef`, defaulting to `.qwen4` for unrecognized refs.
    public static func family(for modelRef: String) -> ModelFamily {
        if isGlimmerModel(modelRef) {
            return .glimmer
        }
        if isMistral5Model(modelRef) {
            return .mistral5
        }
        return .qwen4
    }

    /// Returns a human-readable display name for `modelRef`.
    public static func displayName(for modelRef: String, swiftOverlay: Bool = false) -> String {
        let modelFamily = family(for: modelRef)
        let supportsSwift = modelFamily == .qwen4
        let isPrefixedSwift = supportsSwift && (modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(separator: "/")
            .last
            .map { $0.lowercased().hasPrefix("swift-") } ?? false)
        let effectiveSwift = supportsSwift && (swiftOverlay || isPrefixedSwift)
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

    // MARK: - Hardware Recommendations

    /// Recommends the best Qwen4-35B-A3B checkpoint and classifies every Qwen4 tier for `hardware`.
    public static func recommend(for hardware: HardwareProfile, swiftOverlay: Bool = false) -> ModelRecommendation {
        if hardware.memoryGB >= 20.0 {
            return ModelRecommendation(
                primaryTier: tier11_8,
                reason: swiftOverlay
                    ? "Fits in \(hardware.memoryRoundedGB) GB RAM with BF16 attention."
                    : "Fits in \(hardware.memoryRoundedGB) GB RAM.",
                fitsByRepoId: [
                    tier11_8.repoId: .ideal,
                    tier3_5.repoId: swiftOverlay ? .tooLarge : .fits,
                ]
            )
        }

        // Selecting the split checkpoint disables the whole-only Swift overlay.
        return ModelRecommendation(
            primaryTier: tier3_5,
            recommendedRouterMode: tier3_5.recommendedRouterMode(for: hardware),
            reason: "Qwen4 keeps 3.5 GB in RAM and loads the remaining weights from disk.",
            fitsByRepoId: [
                tier11_8.repoId: hardware.memoryGB >= 15.0 && !swiftOverlay ? .tight : .tooLarge,
                tier3_5.repoId: .ideal,
            ]
        )
    }

    /// Recommends the best Mistral 5 Nano edition and classifies all 3 editions for `hardware`.
    public static func recommendMistral5(for hardware: HardwareProfile) -> ModelRecommendation {
        let ramGB = hardware.memoryGB

        if ramGB >= 46.5 {
            return ModelRecommendation(
                primaryTier: nano38,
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
            reason: "Mistral 5 Nano requires at least 12 GB unified memory.",
            fitsByRepoId: [
                nano38.repoId: .tooLarge,
                nano32.repoId: .tooLarge,
                nano24.repoId: .tooLarge,
            ]
        )
    }

    /// Returns the hardware-aware global KV cache mode for Muse Glimmer 1.5 (`q8_0` above 28 GiB, `q4_0` at or below).
    public static func recommendGlimmerGlobalKv(for hardware: HardwareProfile) -> String {
        hardware.memoryGB > 28.0 ? "q8_0" : "q4_0"
    }

    /// Recommends the best Muse Glimmer 1.5 edition and classifies all 4 editions for `hardware`.
    public static func recommendGlimmer(for hardware: HardwareProfile) -> ModelRecommendation {
        let ramGB = hardware.memoryGB
        let kvMode = recommendGlimmerGlobalKv(for: hardware)

        if ramGB >= 32.0 {
            return ModelRecommendation(
                primaryTier: glimmerTCQ4,
                recommendedGlobalKv: kvMode,
                reason: "Runs in \(hardware.memoryRoundedGB) GB RAM with DFlash-2 and \(kvMode) global KV.",
                fitsByRepoId: [
                    glimmerTCQ4.repoId: .ideal,
                    glimmerTCQ3.repoId: .fits,
                    glimmerMixed467.repoId: .ideal,
                    glimmerQADInt4.repoId: .ideal,
                ]
            )
        }
        if ramGB >= 22.0 {
            return ModelRecommendation(
                primaryTier: glimmerTCQ4,
                recommendedGlobalKv: kvMode,
                reason: "Fits in \(hardware.memoryRoundedGB) GB RAM with DFlash-2 and \(kvMode) global KV.",
                fitsByRepoId: [
                    glimmerTCQ4.repoId: .ideal,
                    glimmerTCQ3.repoId: .ideal,
                    glimmerMixed467.repoId: .fits,
                    glimmerQADInt4.repoId: .fits,
                ]
            )
        }
        if ramGB >= 15.0 {
            return ModelRecommendation(
                primaryTier: glimmerTCQ3,
                recommendedGlobalKv: kvMode,
                reason: "TCQ 3-bit fits tightly in \(hardware.memoryRoundedGB) GB RAM with \(kvMode) global KV.",
                fitsByRepoId: [
                    glimmerTCQ4.repoId: .tooLarge,
                    glimmerTCQ3.repoId: .tight,
                    glimmerMixed467.repoId: .tooLarge,
                    glimmerQADInt4.repoId: .tooLarge,
                ]
            )
        }
        return ModelRecommendation(
            primaryTier: glimmerTCQ3,
            recommendedGlobalKv: kvMode,
            reason: "Muse Glimmer 1.5 requires at least 16 GB unified memory.",
            fitsByRepoId: [
                glimmerTCQ4.repoId: .tooLarge,
                glimmerTCQ3.repoId: .tooLarge,
                glimmerMixed467.repoId: .tooLarge,
                glimmerQADInt4.repoId: .tooLarge,
            ]
        )
    }

    /// Classifies how well `tier` fits on `hardware`.
    public static func fit(for tier: ModelTier, hardware: HardwareProfile, swiftOverlay: Bool = false) -> HardwareFit {
        switch tier.family {
        case .qwen4:
            return recommend(for: hardware, swiftOverlay: swiftOverlay).fit(for: tier)
        case .mistral5:
            return recommendMistral5(for: hardware).fit(for: tier)
        case .glimmer:
            return recommendGlimmer(for: hardware).fit(for: tier)
        }
    }

    // MARK: - Local Cache & Overlay Scanning

    /// Directory inside `hfHome` where auto-built Swift BF16 overlays are stored.
    public static func swiftOverlaysDirectory(hfHome: URL) -> URL {
        let base = hfHome.lastPathComponent == "hub" ? hfHome.deletingLastPathComponent() : hfHome
        return base.appendingPathComponent("lamq6-overlays", isDirectory: true)
    }

    /// Checks whether a local model folder path is already a built weight-overlay checkpoint.
    public static func isLocalOverlayDirectory(_ modelRef: String) -> Bool {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") || trimmed.hasPrefix("~") else { return false }
        let manifestURL = URL(fileURLWithPath: AnvilPaths.expandPath(trimmed), isDirectory: true)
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
    public static func localSwiftOverlayStatus(for repoId: String, hfHome: URL) -> LocalDownloadStatus {
        let fileManager = FileManager.default
        let overlaysDir = swiftOverlaysDirectory(hfHome: hfHome)
        guard let entries = try? fileManager.contentsOfDirectory(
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
            guard let values = try? manifestURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
                  values.isRegularFile == true,
                  values.isSymbolicLink != true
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

    /// Returns `true` if any completed Swift overlay exists in `<hfHome>/lamq6-overlays/` and can be reused offline.
    public static func hasAnyReusableSwiftOverlay(hfHome: URL) -> Bool {
        let fileManager = FileManager.default
        let overlaysDir = swiftOverlaysDirectory(hfHome: hfHome)
        guard let entries = try? fileManager.contentsOfDirectory(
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
            guard let values = try? manifestURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]) else {
                return false
            }
            return values.isRegularFile == true && values.isSymbolicLink != true
        }
    }

    /// Resolves the effective Hugging Face cache home (`configuredHfHome` -> `HF_HOME` -> `~/.cache/huggingface`).
    public static func resolvedHuggingFaceHome(
        configuredHfHome: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AnvilPaths.homeDirectory()
    ) -> URL {
        if let configuredHfHome, !configuredHfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: AnvilPaths.expandPath(configuredHfHome, home: home), isDirectory: true)
        }
        if let envHf = environment["HF_HOME"], !envHf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: AnvilPaths.expandPath(envHf, home: home), isDirectory: true)
        }
        return AnvilPaths.defaultHuggingFaceHome(home: home)
    }

    /// Inspects whether a Hugging Face repo ID or local model directory is already available on disk.
    public static func localDownloadStatus(for modelRef: String, hfHome: URL) -> LocalDownloadStatus {
        let fileManager = FileManager.default
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .notDownloaded }

        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") {
            let expanded = AnvilPaths.expandPath(trimmed)
            var isDir: ObjCBool = false
            if fileManager.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
                let bytes = directoryLogicalSize(at: URL(fileURLWithPath: expanded, isDirectory: true))
                return .localFolder(sizeBytes: bytes)
            }
            return .notDownloaded
        }

        let cacheFolderName = "models--" + trimmed.replacingOccurrences(of: "/", with: "--")
        let candidateRoots = [
            hfHome.appendingPathComponent("hub", isDirectory: true).appendingPathComponent(cacheFolderName, isDirectory: true),
            hfHome.appendingPathComponent(cacheFolderName, isDirectory: true),
        ]

        for repoCacheDir in candidateRoots {
            var isDir: ObjCBool = false
            guard fileManager.fileExists(atPath: repoCacheDir.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            let snapshotsDir = repoCacheDir.appendingPathComponent("snapshots", isDirectory: true)
            guard let revisions = try? fileManager.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }

            let hasCompleteSnapshot = revisions.contains { revDir in
                guard let entries = try? fileManager.contentsOfDirectory(atPath: revDir.path), !entries.isEmpty else {
                    return false
                }
                return entries.contains { name in
                    name == "config.json"
                        || name == "manifest.json"
                        || name == glimmerManifestFile
                        || name.hasSuffix(".safetensors")
                        || name.hasSuffix(".bin")
                        || name.hasSuffix(".json")
                }
            }

            if hasCompleteSnapshot {
                let blobsDir = repoCacheDir.appendingPathComponent("blobs", isDirectory: true)
                var blobsIsDir: ObjCBool = false
                let totalBytes: Int64
                if fileManager.fileExists(atPath: blobsDir.path, isDirectory: &blobsIsDir), blobsIsDir.boolValue {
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

    /// Computes total logical file bytes under `url` without double-counting hardlinked or symlinked blobs.
    public static func directoryLogicalSize(at url: URL, skipIncomplete: Bool = false) -> Int64 {
        let fileManager = FileManager.default
        guard let enumerator = fileManager.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .fileResourceIdentifierKey],
            options: [.skipsPackageDescendants]
        ) else {
            return 0
        }

        var seenIdentifiers = Set<Data>()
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
            if values.isSymbolicLink == true {
                continue
            }
            guard values.isRegularFile == true else { continue }
            if let identifier = values.fileResourceIdentifier as? NSObject {
                let key = Data(identifier.description.utf8)
                if !seenIdentifiers.insert(key).inserted {
                    continue
                }
            }
            total += Int64(values.fileSize ?? 0)
        }
        return total
    }
}
