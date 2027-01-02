import Darwin
import Foundation

/// Metadata describing a mounted macOS internal or external storage volume.
public struct StorageVolume: Identifiable, Equatable, Sendable {
    /// Unique identifier matching `mountPath`.
    public let id: String

    /// Human-readable volume name (for example, `"Macintosh HD"` or `"WorkSSD"`).
    public let name: String

    /// Standardized mount path (for example, `"/"` or `"/Volumes/WorkSSD"`).
    public let mountPath: String

    /// Available writable capacity in bytes.
    public let availableBytes: Int64

    /// Total volume capacity in bytes.
    public let totalBytes: Int64

    /// Indicates whether the volume is an external or non-root mounted volume.
    public let isExternal: Bool

    /// Indicates whether the volume is mounted read-only.
    public let isReadOnly: Bool

    /// Indicates whether the volume appears to be a Time Machine backup drive.
    public let isLikelyBackupVolume: Bool

    /// Creates a volume descriptor.
    public init(
        name: String,
        mountPath: String,
        availableBytes: Int64,
        totalBytes: Int64,
        isExternal: Bool,
        isReadOnly: Bool = false,
        isLikelyBackupVolume: Bool = false
    ) {
        self.id = mountPath
        self.name = name
        self.mountPath = mountPath
        self.availableBytes = availableBytes
        self.totalBytes = totalBytes
        self.isExternal = isExternal
        self.isReadOnly = isReadOnly
        self.isLikelyBackupVolume = isLikelyBackupVolume
    }

    /// Available capacity in GiB.
    public var availableGB: Double {
        Double(availableBytes) / 1_073_741_824.0
    }

    /// Total capacity in GiB.
    public var totalGB: Double {
        Double(totalBytes) / 1_073_741_824.0
    }

    /// Suggested Hugging Face storage path on this volume (`<mountPath>/Anvil/huggingface`).
    public var suggestedHuggingFacePath: String {
        VolumeInspector.suggestedHuggingFaceHome(on: self)
    }

    /// Reuses an existing Hugging Face cache on this volume if `HF_HOME` or `~/.cache/huggingface`
    /// already points here; otherwise falls back to `suggestedHuggingFacePath`.
    public func resolvedHuggingFacePath(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AnvilPaths.homeDirectory()
    ) -> String {
        VolumeInspector.existingHuggingFaceHome(
            onVolume: URL(fileURLWithPath: mountPath, isDirectory: true),
            environment: environment,
            home: home
        ) ?? suggestedHuggingFacePath
    }

    /// Suggested disk prompt cache path on this volume (`<mountPath>/Anvil/prompt-cache`).
    public var suggestedPromptCachePath: String {
        VolumeInspector.suggestedPromptCacheDirectory(on: self)
    }
}

/// Result of validating configured storage paths before server launch.
public enum StorageGuardResult: Equatable, Sendable {
    /// All configured storage paths are mounted and satisfy external-volume rules.
    case ok
    /// One or more paths target an unmounted `/Volumes/<Name>` drive.
    case driveUnplugged(volumeName: String, affectedPaths: [String])
    /// External-drive protection is enabled, but storage targets the internal SSD.
    case internalDiskBlocked(reason: String)

    /// Returns `true` when storage validation passed.
    public var isOK: Bool {
        if case .ok = self { return true }
        return false
    }

    /// User-facing diagnostic message when validation blocks startup.
    public var userMessage: String? {
        switch self {
        case .ok:
            return nil
        case .driveUnplugged(let volumeName, _):
            return "Reconnect “\(volumeName)” or choose a different location before starting the server."
        case .internalDiskBlocked(let reason):
            return reason
        }
    }
}

/// Offline disk prompt-cache usage statistics.
public struct DiskPromptCacheStats: Equatable, Sendable {
    /// Total bytes consumed by prompt-cache artifacts in the directory.
    public let usedBytes: Int64

    /// Number of `.safetensors` snapshot files present.
    public let snapshotCount: Int

    /// Creates offline prompt-cache usage statistics.
    public init(usedBytes: Int64, snapshotCount: Int) {
        self.usedBytes = usedBytes
        self.snapshotCount = snapshotCount
    }
}

/// Inspects mounted macOS volumes, enforces the external-volume mount guard, and manages offline prompt-cache files.
public enum VolumeInspector {
    /// Extracts the mount root `/Volumes/<VolumeName>` when `path` targets a mounted volume path.
    public static func externalVolumeRoot(for path: String) -> (mountRoot: String, volumeName: String)? {
        let standardized = URL(fileURLWithPath: path).standardizedFileURL.path
        let prefix = "/Volumes/"
        guard standardized.hasPrefix(prefix) else { return nil }
        let remainder = standardized.dropFirst(prefix.count)
        guard let volumeName = remainder.split(separator: "/").first, !volumeName.isEmpty else {
            return nil
        }
        return (mountRoot: "\(prefix)\(volumeName)", volumeName: String(volumeName))
    }

    /// Checks whether a `/Volumes/<Name>` mount root is genuinely mounted on a distinct volume from `/`.
    public static func isMountPointMounted(_ mountRoot: String) -> Bool {
        let rootURL = URL(fileURLWithPath: "/", isDirectory: true)
        let targetURL = URL(fileURLWithPath: mountRoot, isDirectory: true)
        guard
            let rootValues = try? rootURL.resourceValues(forKeys: [.volumeIdentifierKey]),
            let targetValues = try? targetURL.resourceValues(forKeys: [.volumeIdentifierKey, .isDirectoryKey]),
            targetValues.isDirectory == true,
            let rootId = rootValues.volumeIdentifier,
            let targetId = targetValues.volumeIdentifier
        else {
            return false
        }
        return !rootId.isEqual(targetId)
    }

    /// Returns the suggested Hugging Face storage path on `volume` (`<mountPath>/Anvil/huggingface`).
    public static func suggestedHuggingFaceHome(on volume: StorageVolume) -> String {
        URL(fileURLWithPath: volume.mountPath, isDirectory: true)
            .appendingPathComponent(AnvilPaths.appName, isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .path
    }

    /// Returns the suggested disk prompt cache path on `volume` (`<mountPath>/Anvil/prompt-cache`).
    public static func suggestedPromptCacheDirectory(on volume: StorageVolume) -> String {
        URL(fileURLWithPath: volume.mountPath, isDirectory: true)
            .appendingPathComponent(AnvilPaths.appName, isDirectory: true)
            .appendingPathComponent("prompt-cache", isDirectory: true)
            .path
    }

    /// Checks whether an existing Hugging Face cache (`HF_HOME` or `~/.cache/huggingface`, following symlinks)
    /// already resides on `volumeURL`.
    public static func existingHuggingFaceHome(
        onVolume volumeURL: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AnvilPaths.homeDirectory()
    ) -> String? {
        let fileManager = FileManager.default
        let resolvedVolume = volumeURL.resolvingSymlinksInPath().standardizedFileURL
        guard let targetVolumeId = try? resolvedVolume.resourceValues(forKeys: [.volumeIdentifierKey]).volumeIdentifier else {
            return nil
        }

        var candidates: [URL] = []
        if let envHF = environment["HF_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines), !envHF.isEmpty {
            candidates.append(URL(fileURLWithPath: AnvilPaths.expandPath(envHF, home: home), isDirectory: true))
        }
        candidates.append(AnvilPaths.defaultHuggingFaceHome(home: home))

        let volumePrefix = resolvedVolume.path.hasSuffix("/") ? resolvedVolume.path : resolvedVolume.path + "/"

        for candidate in candidates {
            let resolved = candidate.resolvingSymlinksInPath().standardizedFileURL
            var isDir: ObjCBool = false
            guard fileManager.fileExists(atPath: resolved.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            guard let candidateVolumeId = try? resolved.resourceValues(forKeys: [.volumeIdentifierKey]).volumeIdentifier else {
                continue
            }
            guard candidateVolumeId.isEqual(targetVolumeId) else {
                continue
            }
            if resolvedVolume.path == "/" || resolved.path == resolvedVolume.path || resolved.path.hasPrefix(volumePrefix) {
                return resolved.path
            }
        }
        return nil
    }

    /// Lists writable external volumes mounted under `/Volumes/`, alongside the internal boot volume.
    public static func discoverVolumes() -> (internalVolume: StorageVolume?, externalVolumes: [StorageVolume]) {
        let fileManager = FileManager.default
        let keys: [URLResourceKey] = [
            .volumeNameKey,
            .volumeIsInternalKey,
            .volumeIsRemovableKey,
            .volumeIsEjectableKey,
            .volumeIsRootFileSystemKey,
            .volumeIsReadOnlyKey,
            .volumeIsLocalKey,
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
            .volumeTotalCapacityKey,
        ]

        let urls = fileManager.mountedVolumeURLs(includingResourceValuesForKeys: keys, options: [.skipHiddenVolumes]) ?? []
        var internalVolume: StorageVolume?
        var externalVolumes: [StorageVolume] = []

        for url in urls {
            guard let values = try? url.resourceValues(forKeys: Set(keys)) else { continue }
            let path = url.standardizedFileURL.path
            let name = values.volumeName ?? url.lastPathComponent
            let isRoot = values.volumeIsRootFileSystem ?? (path == "/")
            let isReadOnly = values.volumeIsReadOnly ?? false
            let isLocal = values.volumeIsLocal ?? true
            let available: Int64 = {
                if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 {
                    return important
                }
                return Int64(values.volumeAvailableCapacity ?? 0)
            }()
            let total = Int64(values.volumeTotalCapacity ?? 0)

            if isRoot {
                internalVolume = StorageVolume(
                    name: name.isEmpty ? "Internal SSD" : name,
                    mountPath: path,
                    availableBytes: available,
                    totalBytes: total,
                    isExternal: false,
                    isReadOnly: isReadOnly
                )
                continue
            }

            guard path.hasPrefix("/Volumes/"), !isReadOnly, isLocal else { continue }
            let isInternalFlag = values.volumeIsInternal ?? false
            let isRemovableOrEjectable = (values.volumeIsRemovable ?? false) || (values.volumeIsEjectable ?? false)
            let isBackup = isLikelyTimeMachineVolume(at: url, name: name)
            let volume = StorageVolume(
                name: name,
                mountPath: path,
                availableBytes: available,
                totalBytes: total,
                isExternal: !isInternalFlag || isRemovableOrEjectable || path.hasPrefix("/Volumes/"),
                isReadOnly: isReadOnly,
                isLikelyBackupVolume: isBackup
            )
            externalVolumes.append(volume)
        }

        externalVolumes.sort { lhs, rhs in
            if lhs.isLikelyBackupVolume != rhs.isLikelyBackupVolume {
                return !lhs.isLikelyBackupVolume
            }
            return lhs.availableBytes > rhs.availableBytes
        }

        return (internalVolume, externalVolumes)
    }

    /// Validates storage paths before starting the server so unplugged drives never trigger internal SSD writes.
    public static func validateStorage(
        for configuration: AnvilConfiguration,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultHfHome: URL = AnvilPaths.defaultHuggingFaceHome(),
        isMounted: (String) -> Bool = isMountPointMounted
    ) -> StorageGuardResult {
        func resolved(_ path: String?) -> String? {
            guard let path, !path.isEmpty else { return nil }
            let expanded = AnvilPaths.expandPath(path)
            if let linkTarget = try? FileManager.default.destinationOfSymbolicLink(atPath: expanded) {
                let targetURL = URL(
                    fileURLWithPath: linkTarget,
                    relativeTo: URL(fileURLWithPath: expanded).deletingLastPathComponent()
                ).standardizedFileURL
                if FileManager.default.fileExists(atPath: targetURL.path) {
                    return targetURL.resolvingSymlinksInPath().path
                }
                return targetURL.path
            }
            return URL(fileURLWithPath: expanded, isDirectory: true)
                .resolvingSymlinksInPath().path
        }
        let local = configuration.model.hasPrefix("/") || configuration.model.hasPrefix("~")
        let model = local ? resolved(configuration.model) : nil
        let envHome = environment["HF_HOME"].flatMap { $0.isEmpty ? nil : $0 }
        let home = configuration.hfHome ?? (local ? nil : (envHome ?? defaultHfHome.path))
        let downloads = resolved(home)
        let cache = resolved(configuration.promptCacheDir)

        var missingByVolume: [String: [String]] = [:]
        for path in [downloads, cache, model].compactMap({ $0 }) {
            if let external = externalVolumeRoot(for: path) {
                if !isMounted(external.mountRoot) {
                    missingByVolume[external.volumeName, default: []].append(path)
                }
            }
        }

        if let firstMissing = missingByVolume.sorted(by: { $0.key < $1.key }).first {
            return .driveUnplugged(volumeName: firstMissing.key, affectedPaths: firstMissing.value)
        }

        if configuration.requireExternalVolume {
            if externalVolumeRoot(for: downloads ?? model ?? "/") == nil {
                return .internalDiskBlocked(
                    reason: "Choose an external drive for downloads or turn off Require External Storage."
                )
            }
            if let cache, externalVolumeRoot(for: cache) == nil {
                return .internalDiskBlocked(
                    reason: "Choose an external drive for the disk prompt cache or turn off Require External Storage."
                )
            }
        }

        return .ok
    }

    /// Inspects disk prompt-cache artifacts inside `path` when the server is stopped.
    public static func inspectPromptCacheDirectory(at path: String) -> DiskPromptCacheStats {
        let fileManager = FileManager.default
        let url = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true)
        guard let entries = try? fileManager.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsSubdirectoryDescendants]
        ) else {
            return DiskPromptCacheStats(usedBytes: 0, snapshotCount: 0)
        }

        var usedBytes: Int64 = 0
        var snapshotCount = 0
        for fileURL in entries {
            let name = fileURL.lastPathComponent
            guard isPromptCacheArtifact(filename: name) else { continue }
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true
            else {
                continue
            }
            usedBytes += Int64(values.fileSize ?? 0)
            if name.hasSuffix(".safetensors") {
                snapshotCount += 1
            }
        }
        return DiskPromptCacheStats(usedBytes: usedBytes, snapshotCount: snapshotCount)
    }

    /// Safely clears only Anvil prompt-cache artifacts inside `path` while preserving unrelated files.
    public static func clearPromptCacheDirectory(
        at path: String,
        isMounted: (String) -> Bool = isMountPointMounted
    ) throws -> CacheClearResponse {
        let expanded = AnvilPaths.expandPath(path)
        if let external = externalVolumeRoot(for: expanded), !isMounted(external.mountRoot) {
            throw NSError(
                domain: "com.anvil.storage",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "External drive \"\(external.volumeName)\" is not mounted."]
            )
        }

        let fileManager = FileManager.default
        let url = URL(fileURLWithPath: expanded, isDirectory: true)
        guard fileManager.fileExists(atPath: url.path) else {
            return CacheClearResponse(clearedBytes: 0, removedFiles: 0)
        }

        let entries = try fileManager.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsSubdirectoryDescendants]
        )

        var clearedBytes: Int64 = 0
        var removedFiles = 0

        for fileURL in entries {
            let name = fileURL.lastPathComponent
            guard isPromptCacheArtifact(filename: name) else { continue }
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true
            else {
                continue
            }
            let fileSize = Int64(values.fileSize ?? 0)
            try fileManager.removeItem(at: fileURL)
            clearedBytes += fileSize
            removedFiles += 1
        }

        return CacheClearResponse(clearedBytes: clearedBytes, removedFiles: removedFiles)
    }

    // MARK: - Private Helpers

    private static func isLikelyTimeMachineVolume(at url: URL, name: String) -> Bool {
        let fileManager = FileManager.default
        if fileManager.fileExists(atPath: url.appendingPathComponent("Backups.backupdb").path)
            || fileManager.fileExists(atPath: url.appendingPathComponent("backup_manifest.plist").path)
        {
            return true
        }
        return name.localizedCaseInsensitiveContains("Time Machine")
    }

    private static func isPromptCacheArtifact(filename: String) -> Bool {
        filename.hasSuffix(".safetensors")
            || filename.hasSuffix(".meta.json")
            || filename.hasPrefix(".qwen4_")
            || filename.hasPrefix(".glimmer_")
            || filename.hasPrefix(".anvil_")
            || filename == "index.json"
    }
}
