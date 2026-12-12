import Darwin
import Foundation

public struct StorageVolume: Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let mountPath: String
    public let availableBytes: Int64
    public let totalBytes: Int64
    public let isExternal: Bool
    public let isReadOnly: Bool
    public let isLikelyBackupVolume: Bool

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

    public var availableGB: Double {
        Double(availableBytes) / 1_073_741_824.0
    }

    public var totalGB: Double {
        Double(totalBytes) / 1_073_741_824.0
    }

    /// Suggested subdirectory under this volume for Hugging Face checkpoints.
    public var suggestedHuggingFacePath: String {
        URL(fileURLWithPath: mountPath, isDirectory: true)
            .appendingPathComponent("LookAtMyQuant-6", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .path
    }

    /// Reuses an existing Hugging Face cache on this volume if `HF_HOME` or `~/.cache/huggingface`
    /// already points here; otherwise falls back to `suggestedHuggingFacePath`.
    public func resolvedHuggingFacePath(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AppPaths.homeDirectory()
    ) -> String {
        VolumeInspector.existingHuggingFaceHome(
            onVolume: URL(fileURLWithPath: mountPath, isDirectory: true),
            environment: environment,
            home: home
        ) ?? suggestedHuggingFacePath
    }

    /// Suggested subdirectory under this volume for the streaming disk prompt cache.
    public var suggestedPromptCachePath: String {
        URL(fileURLWithPath: mountPath, isDirectory: true)
            .appendingPathComponent("LookAtMyQuant-6", isDirectory: true)
            .appendingPathComponent("prompt-cache", isDirectory: true)
            .path
    }
}

public enum StorageGuardResult: Equatable, Sendable {
    case ok
    case driveUnplugged(volumeName: String, affectedPaths: [String])
    case internalDiskBlocked(reason: String)

    public var isOK: Bool {
        if case .ok = self { return true }
        return false
    }

    public var userMessage: String? {
        switch self {
        case .ok:
            return nil
        case .driveUnplugged(let volumeName, _):
            return "External drive \"\(volumeName)\" is not mounted. Reconnect it before starting the server so writes do not fall back to the internal SSD."
        case .internalDiskBlocked(let reason):
            return reason
        }
    }
}

public struct DiskPromptCacheStats: Equatable, Sendable {
    public let usedBytes: Int64
    public let snapshotCount: Int

    public init(usedBytes: Int64, snapshotCount: Int) {
        self.usedBytes = usedBytes
        self.snapshotCount = snapshotCount
    }
}

/// Inspects mounted macOS volumes, enforces the external-volume mount guard, and manages offline prompt-cache files.
public enum VolumeInspector {
    /// Extracts the mount root `/Volumes/<VolumeName>` if `path` targets a mounted volume path.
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

    /// Checks whether a `/Volumes/<Name>` mount root is genuinely mounted (distinct volume from `/`).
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

    /// Checks whether an existing Hugging Face cache (`HF_HOME` or `~/.cache/huggingface`, following symlinks)
    /// already resides on `volumeURL`. Returns the resolved existing directory path so callers can reuse
    /// downloaded weights instead of creating a duplicate cache directory.
    public static func existingHuggingFaceHome(
        onVolume volumeURL: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AppPaths.homeDirectory()
    ) -> String? {
        let fm = FileManager.default
        let resolvedVolume = volumeURL.resolvingSymlinksInPath().standardizedFileURL
        guard let targetVolumeId = try? resolvedVolume.resourceValues(forKeys: [.volumeIdentifierKey]).volumeIdentifier else {
            return nil
        }

        var candidates: [URL] = []
        if let envHF = environment["HF_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines), !envHF.isEmpty {
            candidates.append(URL(fileURLWithPath: AppPaths.expandPath(envHF, home: home), isDirectory: true))
        }
        candidates.append(AppPaths.defaultHuggingFaceHome(home: home))

        let volumePrefix = resolvedVolume.path.hasSuffix("/") ? resolvedVolume.path : resolvedVolume.path + "/"

        for candidate in candidates {
            let resolved = candidate.resolvingSymlinksInPath().standardizedFileURL
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: resolved.path, isDirectory: &isDir), isDir.boolValue else {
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

    /// Lists writable external volumes mounted under `/Volumes/`, plus the internal boot volume.
    public static func discoverVolumes() -> (internalVolume: StorageVolume?, externalVolumes: [StorageVolume]) {
        let fm = FileManager.default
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

        let urls = fm.mountedVolumeURLs(includingResourceValuesForKeys: keys, options: [.skipHiddenVolumes]) ?? []
        var internalVol: StorageVolume?
        var externalVols: [StorageVolume] = []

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
                internalVol = StorageVolume(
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
            // Treat mounted non-root local volumes under /Volumes/ as external candidates unless explicitly non-removable internal system partitions.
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
            externalVols.append(volume)
        }

        // Put non-backup writable drives first, sorted by largest free space.
        externalVols.sort { lhs, rhs in
            if lhs.isLikelyBackupVolume != rhs.isLikelyBackupVolume {
                return !lhs.isLikelyBackupVolume
            }
            return lhs.availableBytes > rhs.availableBytes
        }

        return (internalVol, externalVols)
    }

    private static func isLikelyTimeMachineVolume(at url: URL, name: String) -> Bool {
        let fm = FileManager.default
        if fm.fileExists(atPath: url.appendingPathComponent("Backups.backupdb").path)
            || fm.fileExists(atPath: url.appendingPathComponent("backup_manifest.plist").path)
        {
            return true
        }
        return name.localizedCaseInsensitiveContains("Time Machine")
    }

    /// Validates storage paths before launching the server so unplugged external drives never cause silent writes to the internal SSD.
    public static func validateStorage(
        for config: AppConfig,
        isMounted: (String) -> Bool = isMountPointMounted
    ) -> StorageGuardResult {
        var configuredPaths: [String] = []
        if let hfHome = config.hfHome, !hfHome.isEmpty {
            configuredPaths.append(hfHome)
        }
        if let promptCacheDir = config.promptCacheDir, !promptCacheDir.isEmpty {
            configuredPaths.append(promptCacheDir)
        }
        if config.model.hasPrefix("/") || config.model.hasPrefix("~") {
            configuredPaths.append(AppPaths.expandPath(config.model))
        }

        // First: ANY explicitly configured `/Volumes/<Name>` path must be mounted, even if `requireExternalVolume` is false,
        // because creating files under an unmounted `/Volumes/<Name>` stub silently writes to the internal root SSD.
        var missingByVolume: [String: [String]] = [:]
        var hasExternalPath = false

        for path in configuredPaths {
            if let ext = externalVolumeRoot(for: path) {
                hasExternalPath = true
                if !isMounted(ext.mountRoot) {
                    missingByVolume[ext.volumeName, default: []].append(path)
                }
            }
        }

        if let firstMissing = missingByVolume.sorted(by: { $0.key < $1.key }).first {
            return .driveUnplugged(volumeName: firstMissing.key, affectedPaths: firstMissing.value)
        }

        // Second: when the user enabled "Protect internal SSD if external drive is unplugged",
        // require that model downloads (`hfHome`) and any enabled `promptCacheDir` actually live on an external volume.
        if config.requireExternalVolume {
            if config.hfHome == nil && !(config.model.hasPrefix("/Volumes/")) {
                return .internalDiskBlocked(
                    reason: "External-drive protection is enabled, but Hugging Face storage is set to the internal SSD. Select an external drive in Storage & Cache or turn off the guard."
                )
            }
            if let hfHome = config.hfHome, externalVolumeRoot(for: hfHome) == nil {
                return .internalDiskBlocked(
                    reason: "External-drive protection is enabled, but Hugging Face storage (\(hfHome)) points to the internal SSD."
                )
            }
            if let promptCacheDir = config.promptCacheDir, externalVolumeRoot(for: promptCacheDir) == nil {
                return .internalDiskBlocked(
                    reason: "External-drive protection is enabled, but Disk Prompt Cache (\(promptCacheDir)) points to the internal SSD."
                )
            }
            if !hasExternalPath {
                return .internalDiskBlocked(
                    reason: "External-drive protection is enabled, but no external volume storage path is configured."
                )
            }
        }

        return .ok
    }

    /// Inspects disk prompt cache files when the server is stopped.
    public static func inspectPromptCacheDirectory(at path: String) -> DiskPromptCacheStats {
        let fm = FileManager.default
        let url = URL(fileURLWithPath: AppPaths.expandPath(path), isDirectory: true)
        guard let entries = try? fm.contentsOfDirectory(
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

    /// Safely clears only LookAtMyQuant prompt cache artifacts inside `path` when the server is stopped.
    public static func clearPromptCacheDirectory(
        at path: String,
        isMounted: (String) -> Bool = isMountPointMounted
    ) throws -> CacheClearResponse {
        let expanded = AppPaths.expandPath(path)
        if let ext = externalVolumeRoot(for: expanded), !isMounted(ext.mountRoot) {
            throw NSError(
                domain: "com.lookatmyquant.storage",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "External drive \"\(ext.volumeName)\" is not mounted."]
            )
        }

        let fm = FileManager.default
        let url = URL(fileURLWithPath: expanded, isDirectory: true)
        guard fm.fileExists(atPath: url.path) else {
            return CacheClearResponse(clearedBytes: 0, removedFiles: 0)
        }

        let entries = try fm.contentsOfDirectory(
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
            try fm.removeItem(at: fileURL)
            clearedBytes += fileSize
            removedFiles += 1
        }

        return CacheClearResponse(clearedBytes: clearedBytes, removedFiles: removedFiles)
    }

    private static func isPromptCacheArtifact(filename: String) -> Bool {
        filename.hasSuffix(".safetensors")
            || filename.hasSuffix(".meta.json")
            || filename.hasPrefix(".qwen4_")
            || filename == "index.json"
    }
}
