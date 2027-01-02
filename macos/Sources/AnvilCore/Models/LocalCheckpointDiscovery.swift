import Darwin
import Foundation

/// A packed checkpoint identified by its canonical directory, independent of the catalogue.
public struct DiscoveredCheckpoint: Identifiable, Hashable, Sendable {
    public var id: String { path }
    public let path: String
    public let name: String
    public let family: ModelFamily
    public let format: String
    public let drafterPath: String?
    public var hasDrafter: Bool { drafterPath != nil }
    public let diskBytes: Int64
    public let volumeName: String
    public let isExternal: Bool
    public let hubRepoId: String?

    public var catalogTier: ModelTier? {
        hubRepoId.flatMap(ModelCatalog.tier(forRepoId:))
    }
}

extension VolumeInspector {
    /// Includes read-only model sources alongside the writable locations offered for storage.
    public static func mountedVolumes() -> [StorageVolume] {
        let volumes = discoverVolumes()
        var result = volumes.externalVolumes + [volumes.internalVolume].compactMap { $0 }
        let keys: Set<URLResourceKey> = [
            .volumeIsLocalKey, .volumeIsReadOnlyKey, .volumeNameKey, .volumeTotalCapacityKey,
        ]
        let manager = FileManager.default
        let mounts = manager.mountedVolumeURLs(includingResourceValuesForKeys: Array(keys), options: .skipHiddenVolumes)
        for url in mounts ?? [] where url.path.hasPrefix("/Volumes/") {
            guard let values = try? url.resourceValues(forKeys: keys),
                  values.volumeIsLocal == true, values.volumeIsReadOnly == true
            else { continue }
            let name = values.volumeName ?? url.lastPathComponent
            let backup = name.localizedCaseInsensitiveContains("Time Machine")
                || manager.fileExists(atPath: url.appending(path: "Backups.backupdb").path)
                || manager.fileExists(atPath: url.appending(path: "backup_manifest.plist").path)
            result.append(StorageVolume(
                name: name, mountPath: url.path, availableBytes: 0,
                totalBytes: Int64(values.volumeTotalCapacity ?? 0), isExternal: true,
                isReadOnly: true, isLikelyBackupVolume: backup
            ))
        }
        return result
    }
}

/// Reads manifests and file metadata only. Run discovery off the main actor.
public enum LocalCheckpointDiscovery {
    /// Return custom folders and non-catalogue repositories. Report catalogue downloads separately.
    public static func discover(
        volumes: [StorageVolume] = VolumeInspector.mountedVolumes(),
        configuredHfHome: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AnvilPaths.homeDirectory(),
        onCatalogSnapshot: (DiscoveredCheckpoint) -> Void = { _ in }
    ) -> [DiscoveredCheckpoint] {
        var scan = Scan(volumes: volumes)
        let external = volumes.filter { $0.isExternal && !$0.isLikelyBackupVolume }
        scan.searchCache(AnvilPaths.defaultHuggingFaceHome(home: home))
        for path in [environment["HF_HOME"], configuredHfHome].compactMap({ $0 }) {
            let expanded = AnvilPaths.expandPath(path, home: home)
            if !expanded.isEmpty {
                scan.searchCache(URL(fileURLWithPath: expanded, isDirectory: true))
            }
        }
        for volume in external {
            scan.searchCache(URL(fileURLWithPath: volume.suggestedHuggingFacePath, isDirectory: true))
            let root = URL(fileURLWithPath: volume.mountPath, isDirectory: true)
            scan.searchModels(in: root)
            scan.search(root)
        }
        scan.searchModels(in: home)
        for snapshot in scan.catalogSnapshots {
            onCatalogSnapshot(snapshot)
        }
        return scan.found.sorted {
            if $0.isExternal != $1.isExternal { return $0.isExternal }
            if ($0.hubRepoId == nil) != ($1.hubRepoId == nil) { return $0.hubRepoId == nil }
            let order = $0.name.localizedStandardCompare($1.name)
            return order == .orderedSame ? $0.path < $1.path : order == .orderedAscending
        }
    }

    /// Checks a folder selected in the open panel without scanning neighbouring folders.
    public static func inspect(at url: URL) -> DiscoveredCheckpoint? {
        guard url.isFileURL else { return nil }
        return checkpoint(at: url.resolvingSymlinksInPath().standardizedFileURL, volume: nil)
    }

    private static let excluded: Set<String> = [
        "applications", "backups.backupdb", "library", "system", "system volume information",
        "lost+found", "$recycle.bin", "node_modules",
    ]

    private struct Scan {
        let volumes: [StorageVolume]
        var found: [DiscoveredCheckpoint] = []
        var catalogSnapshots: [DiscoveredCheckpoint] = []
        // Match case aliases and symbolic links. A named search root may have more levels left.
        var visited: [FileID: Int] = [:]

        init(volumes: [StorageVolume]) {
            self.volumes = volumes.sorted { $0.mountPath.count > $1.mountPath.count }
        }

        mutating func searchModels(in root: URL) {
            for name in ["models", "Models", "ai/models", "ai/local-splits"] {
                search(root.appending(path: name, directoryHint: .isDirectory))
            }
        }

        mutating func searchCache(_ cache: URL) {
            search(cache.appending(path: "hub", directoryHint: .isDirectory), cacheRoot: true)
            search(cache, cacheRoot: true)
        }

        mutating func search(_ url: URL, remaining: Int = 2, cacheRoot: Bool = false) {
            guard !Task.isCancelled else { return }
            let directory = url.resolvingSymlinksInPath().standardizedFileURL
            let path = directory.path
            var info = stat()
            guard path != "/", path != "/Users", path != "/Volumes",
                  !directory.pathComponents.contains(where: {
                      excluded.contains($0.lowercased()) || ($0.hasPrefix(".") && $0 != ".cache")
                  }),
                  stat(path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR
            else { return }
            let id = FileID(device: info.st_dev, inode: info.st_ino)
            guard visited[id, default: -1] < remaining else { return }
            let volume = volumes.first {
                $0.mountPath == "/" || path == $0.mountPath || path.hasPrefix($0.mountPath + "/")
            }
            guard volume?.isLikelyBackupVolume != true else { return }
            if visited[id] == nil, let model = checkpoint(at: directory, volume: volume) {
                if model.catalogTier != nil {
                    catalogSnapshots.append(model)
                } else {
                    found.append(model)
                }
                visited[id] = 2
                return
            }
            visited[id] = remaining
            guard remaining > 0 else { return }
            let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey, .isPackageKey]
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles
            ) else { return }
            for child in entries {
                guard !Task.isCancelled else { return }
                guard let values = try? child.resourceValues(forKeys: keys), values.isPackage != true else { continue }
                if values.isSymbolicLink == true {
                    // Inspect direct aliases without letting a link expand the search tree.
                    search(child, remaining: 0)
                } else if values.isDirectory == true {
                    let repository = child.lastPathComponent.hasPrefix("models--")
                    if cacheRoot && repository {
                        // Prefer the active refs/main snapshot; fall back to scanning snapshots/ only if refs/main is absent.
                        let snapshots = child.appending(path: "snapshots", directoryHint: .isDirectory)
                        if let mainSnapshot = Self.mainSnapshot(in: child, snapshots: snapshots) {
                            search(mainSnapshot, remaining: 0)
                        } else {
                            search(snapshots, remaining: 1)
                        }
                    }
                    search(child, remaining: repository ? 0 : remaining - 1)
                }
            }
        }

        private static func mainSnapshot(in repository: URL, snapshots: URL) -> URL? {
            let refFile = repository.appending(path: "refs/main", directoryHint: .notDirectory)
            guard let raw = try? String(contentsOf: refFile, encoding: .utf8) else { return nil }
            let revision = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !revision.isEmpty, !revision.contains("/"), revision != ".", revision != ".." else {
                return nil
            }
            let target = snapshots.appending(path: revision, directoryHint: .isDirectory)
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: target.path, isDirectory: &isDirectory),
                  isDirectory.boolValue
            else { return nil }
            return target
        }
    }

    private struct Manifest: Decodable {
        private enum Key: String, CodingKey {
            case format, variants, dense, layers, spine
        }

        let format: String
        let isMistralCompanion: Bool

        init(from decoder: any Decoder) throws {
            let fields = try decoder.container(keyedBy: Key.self)
            format = try fields.decode(String.self, forKey: .format)
            // Mistral MTP packages and their dense variants can share the target format.
            isMistralCompanion = (fields.contains(.variants) || fields.contains(.dense))
                && !fields.contains(.layers) && !fields.contains(.spine)
        }

        var family: ModelFamily? {
            switch format {
            case "glimmer-lamq-1", "muse_glimmer": .glimmer
            case "qwen4-packed-1", "qwen4-packed-1-split": .qwen4
            case let value where value.hasPrefix("mistral5-nano-lamq-") && value != "mistral5-nano-lamq-":
                isMistralCompanion ? nil : .mistral5
            default: nil
            }
        }
    }

    private static func checkpoint(at directory: URL, volume: StorageVolume?) -> DiscoveredCheckpoint? {
        let repoId = ModelCatalog.hubSnapshotRepoId(for: directory.path)
        let tier = repoId.flatMap(ModelCatalog.tier(forRepoId:))
        // Retired Qwen4 downloads stay on disk, outside both lists.
        if let repoId, tier == nil,
           repoId.lowercased().hasPrefix("shinmegamiboson/qwen4-35b-a3b-lookatmyquant-") {
            return nil
        }
        for filename in [ModelCatalog.glimmerManifestFile, "manifest.json"] {
            let file = directory.appending(path: filename, directoryHint: .notDirectory)
            var info = stat()
            guard stat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                  info.st_size > 0, info.st_size <= 32 * 1_024 * 1_024,
                  let data = try? Data(contentsOf: file, options: .mappedIfSafe),
                  let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
                  let family = manifest.family
            else { continue }

            let names = family == .glimmer ? ["dflash2", "mtp"] : ["mtp", "mtp_rtr2", "dflash2"]
            let drafter = names.lazy.map { directory.appending(path: $0, directoryHint: .isDirectory) }.first {
                var isDirectory: ObjCBool = false
                return FileManager.default.fileExists(atPath: $0.path, isDirectory: &isDirectory) && isDirectory.boolValue
            }
            let name = volume?.name ?? (try? directory.resourceValues(forKeys: [.volumeNameKey]).volumeName)
            let external = volume?.isExternal ?? (VolumeInspector.externalVolumeRoot(for: directory.path) != nil)
            let snapshot = repoId.map { "\(($0 as NSString).lastPathComponent) · \(directory.lastPathComponent.prefix(8))" }
            return DiscoveredCheckpoint(
                path: directory.path, name: tier?.displayName ?? snapshot ?? directory.lastPathComponent, family: family,
                format: manifest.format, drafterPath: drafter?.path, diskBytes: logicalSize(of: directory),
                volumeName: name ?? "", isExternal: external, hubRepoId: repoId
            )
        }
        return nil
    }

    private struct FileID: Hashable {
        let device: dev_t
        let inode: ino_t
    }

    private static func logicalSize(of directory: URL) -> Int64 {
        guard let entries = FileManager.default.enumerator(
            at: directory, includingPropertiesForKeys: [], options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return 0 }
        var seen = Set<FileID>()
        var bytes: Int64 = 0
        for case let file as URL in entries {
            if Task.isCancelled { break }
            if entries.level > 2 || excluded.contains(file.lastPathComponent.lowercased()) {
                entries.skipDescendants()
            }
            // Follow file links into Hub blobs, counting each inode once.
            var info = stat()
            guard !file.lastPathComponent.hasSuffix(".incomplete"),
                  stat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                  seen.insert(FileID(device: info.st_dev, inode: info.st_ino)).inserted
            else { continue }
            bytes += info.st_size
        }
        return bytes
    }
}
