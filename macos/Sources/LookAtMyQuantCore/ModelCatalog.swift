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
        case .tight: return "Tight Fit"
        case .tooLarge: return "Too Large"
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
        self.compactDiskGB = compactDiskGB
        self.fullTableDiskGB = fullTableDiskGB
        self.kind = kind
        self.defaultRouterMode = defaultRouterMode
    }

    public func diskGB(fullTable: Bool) -> Double {
        fullTable ? fullTableDiskGB : compactDiskGB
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
    public static let tier18_6 = ModelTier(
        repoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB",
        fullTableRepoId: "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB-FullTable",
        shortName: "18.6 GB",
        displayName: "Qwen4-35B-A3B · 18.6 GB",
        tagline: "Highest precision whole checkpoint for 32 GB+ Macs",
        ramGB: 18.57,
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
        tagline: "Sweet spot for 24 GB Macs with 256K Q8 context headroom",
        ramGB: 14.02,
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
        tagline: "Compact whole checkpoint leaving extra RAM for multitasking",
        ramGB: 11.85,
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
        tagline: "Disk-streaming split with 1,956 hot experts resident in RAM",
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
        tagline: "Ultra-low-RAM disk-streaming split for 8–18 GB Macs",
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
        return allTiers.first { tier in
            tier.repoId == normalized
                || tier.fullTableRepoId == normalized
                || normalized.hasSuffix("/" + tier.repoId.split(separator: "/").last!)
                || normalized.hasSuffix("/" + tier.fullTableRepoId.split(separator: "/").last!)
        }
    }

    public static func displayName(for modelRef: String) -> String {
        if let tier = tier(matching: modelRef) {
            return tier.displayName
        }
        let trimmed = modelRef.trimmingCharacters(in: CharacterSet(charactersIn: "/ "))
        if let last = trimmed.split(separator: "/").last {
            return String(last)
        }
        return trimmed.isEmpty ? "Unknown Model" : trimmed
    }

    /// Recommends the best Qwen4-35B-A3B checkpoint and classifies every catalog tier for the given Mac hardware.
    public static func recommend(for hardware: HardwareProfile) -> ModelRecommendation {
        let ramGB = hardware.memoryGB

        if ramGB >= 32.0 {
            return ModelRecommendation(
                primaryTier: tier18_6,
                recommendedRouterMode: nil,
                reason: "With \(hardware.memoryRoundedGB) GB unified memory, the 18.6 GB whole checkpoint runs entirely in RAM with full 256K KV headroom.",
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
                reason: "On a \(hardware.memoryRoundedGB) GB Mac, the 14.0 GB whole checkpoint fits inside Metal's working set alongside a 256K Q8 KV cache without swap.",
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
                reason: "On a \(hardware.memoryRoundedGB) GB Mac, the 3.5 GB split checkpoint streams cold experts smoothly from SSD while keeping macOS responsive.",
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
            reason: "On a \(hardware.memoryRoundedGB) GB Mac, the 3.5 GB split checkpoint with fast routing keeps memory pressure low.",
            fitsByRepoId: [
                tier18_6.repoId: .tooLarge,
                tier14_0.repoId: .tooLarge,
                tier11_8.repoId: .tooLarge,
                tier5_3.repoId: .tight,
                tier3_5.repoId: .ideal,
            ]
        )
    }

    public static func fit(for tier: ModelTier, hardware: HardwareProfile) -> HardwareFit {
        recommend(for: hardware).fit(for: tier)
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
