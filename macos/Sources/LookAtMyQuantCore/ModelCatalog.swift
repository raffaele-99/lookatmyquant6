import Foundation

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
        defaultRouterMode: String?
    ) {
        self.id = repoId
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
    }

    public var supportsSwiftOverlay: Bool {
        kind == .whole
    }

    public func effectiveSwiftOverlay(_ requested: Bool) -> Bool {
        requested && supportsSwiftOverlay
    }

    public func ramGB(swiftOverlay: Bool) -> Double {
        if swiftOverlay, let swiftRamGB {
            return swiftRamGB
        }
        return ramGB
    }

    public func diskGB(fullTable: Bool, swiftOverlay: Bool = false) -> Double {
        let base = fullTable ? fullTableDiskGB : compactDiskGB
        return base + (effectiveSwiftOverlay(swiftOverlay) ? ModelCatalog.swiftOverlayDiskGB : 0.0)
    }

    public func displayName(swiftOverlay: Bool) -> String {
        if effectiveSwiftOverlay(swiftOverlay) {
            return "Swift-Qwen4-35B-A3B · \(shortName)"
        }
        return displayName
    }

    public func effectiveRepoId(fullTable: Bool) -> String {
        fullTable ? fullTableRepoId : repoId
    }

    public func recommendedRouterMode(for hardware: HardwareProfile) -> String? {
        guard kind == .split else { return nil }
        if repoId.hasSuffix("-3.5-17.1GB") {
            return hardware.memoryGB >= 15.0 ? "balanced" : "fast"
        }
        return defaultRouterMode ?? "balanced"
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

    public static func tier(matching modelRef: String) -> ModelTier? {
        let normalized = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        let unwrapped = normalized.hasPrefix("Swift-") ? String(normalized.dropFirst("Swift-".count)) : normalized
        return allTiers.first { tier in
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

    public static func displayName(for modelRef: String, swiftOverlay: Bool = false) -> String {
        let isPrefixedSwift = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(separator: "/")
            .last
            .map { $0.lowercased().hasPrefix("swift-") } ?? false
        let effectiveSwift = swiftOverlay || isPrefixedSwift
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

    public static func fit(for tier: ModelTier, hardware: HardwareProfile, swiftOverlay: Bool = false) -> HardwareFit {
        recommend(for: hardware, swiftOverlay: swiftOverlay).fit(for: tier)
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
