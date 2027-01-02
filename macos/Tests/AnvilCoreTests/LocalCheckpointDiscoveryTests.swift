import AnvilCore
import Foundation
import Testing

@Suite("Local checkpoint discovery")
struct LocalCheckpointDiscoveryTests {
    private let root = FileManager.default.temporaryDirectory
        .resolvingSymlinksInPath().standardizedFileURL
        .appending(path: UUID().uuidString, directoryHint: .isDirectory)

    private var home: URL { root.appending(path: "home") }
    private var disk: URL { root.appending(path: "disk") }

    private func volume(_ url: URL, backup: Bool = false) -> StorageVolume {
        StorageVolume(
            name: url.lastPathComponent, mountPath: url.path, availableBytes: 0,
            totalBytes: 0, isExternal: true, isLikelyBackupVolume: backup
        )
    }

    @discardableResult
    private func manifest(_ directory: URL, _ format: String, glimmer: Bool = false) throws -> Data {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(path: glimmer ? ModelCatalog.glimmerManifestFile : "manifest.json")
        let data = try JSONEncoder().encode(["format": format])
        try data.write(to: file)
        return data
    }

    @Test("Discovers supported formats at the disk root, named roots and user model directories")
    func searchRoots() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        try manifest(disk.appending(path: "custom"), "glimmer-lamq-1", glimmer: true)
        try manifest(disk.appending(path: "other/nano"), "mistral5-nano-lamq-mixed-v1")
        try manifest(disk.appending(path: "models/vendor/whole"), "qwen4-packed-1")
        try manifest(disk.appending(path: "ai/models/vendor/variant"), "mistral5-nano-lamq-v2")
        try manifest(disk.appending(path: "ai/local-splits/split"), "qwen4-packed-1-split")
        try manifest(home.appending(path: "Models/local"), "muse_glimmer")
        let found = LocalCheckpointDiscovery.discover(volumes: [volume(disk)], environment: [:], home: home)
        #expect(found.map(\.name) == ["custom", "nano", "split", "variant", "whole", "local"])
        #expect(found.map(\.family) == [.glimmer, .mistral5, .qwen4, .mistral5, .qwen4, .glimmer])
        #expect(found.prefix(5).allSatisfy { $0.volumeName == disk.lastPathComponent && $0.isExternal })
        #expect(found.last?.isExternal == false)
        #expect(found.allSatisfy { !$0.hasDrafter && $0.id == $0.path })
    }

    @Test("Skips malformed and unrelated manifests, hidden directories, backups and paths beyond two levels")
    func exclusions() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        for path in [
            ".Spotlight-V100", ".Trashes", ".private", "Backups.backupdb", "System", "Library",
            "Applications", "first/second", "models/group/nested", "ai/local-splits/group/nested",
            "models--owner--other/snapshots",
        ] {
            try manifest(disk.appending(path: "\(path)/ignored"), "qwen4-packed-1")
        }
        let backup = root.appending(path: "backup")
        try manifest(backup.appending(path: "models/ignored"), "muse_glimmer")
        try manifest(disk.appending(path: "glimmer-misleading-name"), "unknown", glimmer: true)
        try manifest(disk.appending(path: "not-a-model"), "qwen4-mtp-1")
        try manifest(disk.appending(path: "incomplete-format"), "mistral5-nano-lamq-")
        try Data("{".utf8).write(to: disk.appending(path: "manifest.json"))
        try FileManager.default.createSymbolicLink(
            at: disk.appending(path: "alias"), withDestinationURL: disk.appending(path: "System/ignored")
        )
        let found = LocalCheckpointDiscovery.discover(
            volumes: [volume(disk), volume(backup, backup: true)], environment: [:], home: home
        )
        #expect(found.isEmpty)
        #expect(LocalCheckpointDiscovery.inspect(at: disk) == nil)
    }

    @Test("Canonicalises direct links and overlapping roots without listing companion folders")
    func aliasesAndCompanions() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let model = disk.appending(path: "models/custom")
        let alias = disk.appending(path: "alias")
        let other = disk.appending(path: "models/other")
        try manifest(model, "glimmer-lamq-1", glimmer: true)
        try manifest(model.appending(path: "dflash2"), "muse_glimmer")
        try manifest(other, "qwen4-packed-1")
        try manifest(other.appending(path: "mtp"), "qwen4-mtp-1")
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: model)
        try FileManager.default.createSymbolicLink(at: disk.appending(path: "loop"), withDestinationURL: disk)
        let found = LocalCheckpointDiscovery.discover(
            volumes: [volume(disk)], environment: ["HF_HOME": disk.appending(path: "models").path], home: home
        )
        #expect(found.map(\.name) == ["custom", "other"])
        #expect(found.allSatisfy { $0.hasDrafter })
        #expect(found.first?.drafterPath == model.appending(path: "dflash2").path)
        #expect(found.last?.drafterPath == other.appending(path: "mtp").path)
        let selected = try #require(LocalCheckpointDiscovery.inspect(at: alias))
        #expect(selected.id == found.first?.id)
        #expect(selected.name == "custom")
        #expect(selected.format == "glimmer-lamq-1")
    }

    @Test("Distinguishes Mistral targets from standalone MTP packages with the same format")
    func mistralCompanions() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        func write(_ folder: URL, fields: [String: Any]) throws {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            var object = fields
            object["format"] = "mistral5-nano-lamq-v1"
            try JSONSerialization.data(withJSONObject: object).write(to: folder.appending(path: "manifest.json"))
        }
        let package = disk.appending(path: "models/companion")
        let variant = package.appending(path: "mtp_rtr2")
        let target = disk.appending(path: "models/target")
        try write(package, fields: ["count": 1, "dim": 16, "inter": 32, "variants": ["mtp_rtr2"]])
        try write(variant, fields: ["dense": ["matrices": [:]], "experts": ["rate": "rtr2"]])
        try write(target, fields: ["layers": [], "spine": [:], "variants": []])
        try FileManager.default.createSymbolicLink(at: target.appending(path: "mtp"), withDestinationURL: package)
        let found = LocalCheckpointDiscovery.discover(volumes: [volume(disk)], environment: [:], home: home)
        #expect(found.map(\.name) == ["target"])
        #expect(found.first?.family == .mistral5)
        #expect(found.first?.hasDrafter == true)
        #expect(LocalCheckpointDiscovery.inspect(at: package) == nil)
        #expect(LocalCheckpointDiscovery.inspect(at: variant) == nil)
    }

    @Test("Keeps distinct copies on two drives and accepts a manual folder outside the search roots")
    func distinctCopiesAndPicker() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let other = root.appending(path: "other")
        let readOnly = StorageVolume(
            name: other.lastPathComponent, mountPath: other.path, availableBytes: 0,
            totalBytes: 0, isExternal: true, isReadOnly: true
        )
        let manual = home.appending(path: "work/exports/revisions/chosen")
        try manifest(disk.appending(path: "model"), "qwen4-packed-1")
        try manifest(other.appending(path: "model"), "qwen4-packed-1")
        try manifest(manual, "glimmer-lamq-1", glimmer: true)
        let found = LocalCheckpointDiscovery.discover(volumes: [readOnly, volume(disk)], environment: [:], home: home)
        #expect(found.map(\.name) == ["model", "model"])
        #expect(Set(found.map(\.id)).count == 2)
        #expect(found.map(\.volumeName) == [disk.lastPathComponent, other.lastPathComponent])
        #expect(LocalCheckpointDiscovery.inspect(at: manual)?.name == "chosen")
    }

    @Test("Searches configured and environment caches and counts linked Hub blobs once")
    func hfCache() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let repo = home.appending(path: "cache/hub/models--owner--example")
        let snapshot = repo.appending(path: "snapshots/1234567890")
        let data = try manifest(snapshot, "mistral5-nano-lamq-v1")
        let blob = repo.appending(path: "blobs/weights")
        try FileManager.default.createDirectory(at: blob.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 1, count: 1_024).write(to: blob)
        try manifest(repo.appending(path: "blobs"), "qwen4-packed-1")
        for name in ["a.bin", "b.bin"] {
            try FileManager.default.createSymbolicLink(at: snapshot.appending(path: name), withDestinationURL: blob)
        }
        try Data(repeating: 1, count: 32).write(to: snapshot.appending(path: "download.incomplete"))
        try Data().write(to: snapshot.appending(path: "mtp"))
        try manifest(home.appending(path: "configured/custom"), "qwen4-packed-1")
        try manifest(AnvilPaths.defaultHuggingFaceHome(home: home).appending(path: "other"), "muse_glimmer")
        let cache = URL(fileURLWithPath: volume(disk).suggestedHuggingFacePath, isDirectory: true)
        try manifest(cache.appending(path: "hub/models--owner--cached/snapshots/abcdef"), "qwen4-packed-1")
        try manifest(disk.appending(path: "packed"), "glimmer-lamq-1", glimmer: true)
        let found = LocalCheckpointDiscovery.discover(
            volumes: [volume(disk)], configuredHfHome: "~/configured", environment: ["HF_HOME": "~/cache"], home: home
        )
        #expect(found.map(\.name) == ["packed", "cached · abcdef", "custom", "other", "example · 12345678"])
        let revision = try #require(found.first { $0.path == snapshot.path })
        #expect(revision.diskBytes == Int64(data.count + 1_024))
        #expect(!revision.hasDrafter)
    }

    @Test("Catalogue downloads and retired Qwen4 snapshots stay out of the local folder list")
    func catalogDownloads() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = home.appending(path: "cache")
        func snapshot(_ repoId: String) -> URL {
            let folder = repoId.replacingOccurrences(of: "/", with: "--")
            return cache.appending(path: "hub/models--\(folder)/snapshots/1234567890")
        }
        var expected = Set<String>()
        for tier in ModelCatalog.allCatalogTiers {
            let format = switch tier.family {
            case .qwen4: tier.kind == .split ? "qwen4-packed-1-split" : "qwen4-packed-1"
            case .mistral5: "mistral5-nano-lamq-v1"
            case .glimmer: "glimmer-lamq-1"
            }
            for repo in Set([tier.repoId, tier.fullTableRepoId]) {
                let url = snapshot(repo)
                try manifest(url, format, glimmer: tier.family == .glimmer)
                expected.insert(repo)
                #expect(ModelCatalog.tier(matching: url.path + "/") == tier)
                #expect(ModelCatalog.localDownloadStatus(for: repo, hfHome: cache).isAvailableLocally)
            }
        }
        for version in ["18.6GB", "14.0GB", "5.3-17.5GB", "5.3-51.6GB-FullTable"] {
            let url = snapshot("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-\(version)")
            try manifest(url, "qwen4-packed-1")
            #expect(ModelCatalog.tier(matching: url.path) == nil)
        }
        try manifest(home.appending(path: "models/glimmer-custom-lamq1"), "glimmer-lamq-1", glimmer: true)
        try manifest(home.appending(path: "models/Unbound"), "qwen4-packed-1")
        try FileManager.default.createSymbolicLink(
            at: home.appending(path: "models/alias"), withDestinationURL: snapshot(ModelCatalog.tier11_8.repoId)
        )
        var downloads: [DiscoveredCheckpoint] = []
        let local = LocalCheckpointDiscovery.discover(
            volumes: [], configuredHfHome: cache.path, environment: [:], home: home
        ) { downloads.append($0) }
        #expect(local.map(\.name) == ["glimmer-custom-lamq1", "Unbound"])
        #expect(downloads.count == expected.count)
        #expect(Set(downloads.compactMap(\.hubRepoId)) == expected)
        #expect(downloads.allSatisfy { $0.name == $0.catalogTier?.displayName })
    }

    @Test("A matching folder or fork name alone does not identify a catalogue download")
    func customCopies() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let name = (ModelCatalog.nano24.repoId as NSString).lastPathComponent
        let custom = home.appending(path: "models/\(name)")
        let fork = home.appending(path: "hub/models--custom--\(name)/snapshots/abcdef")
        try manifest(custom, "mistral5-nano-lamq-v1")
        try manifest(fork, "mistral5-nano-lamq-v1")
        let local = LocalCheckpointDiscovery.discover(
            volumes: [], configuredHfHome: home.appending(path: "hub").path, environment: [:], home: home
        )
        #expect(local.map(\.path) == [custom.path, fork.path])
        #expect(local.allSatisfy { $0.catalogTier == nil })
        #expect(ModelCatalog.tier(matching: fork.path) == nil)
    }

    @Test("Shows only the active refs/main snapshot when a Hub repo has older revisions")
    func hfCacheMainRefOnly() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let repo = disk.appending(path: "Anvil/huggingface/hub/models--owner--qwen4")
        let older = repo.appending(path: "snapshots/aaaa1111bbbb")
        let latest = repo.appending(path: "snapshots/cccc2222dddd")
        try manifest(older, "qwen4-packed-1")
        try manifest(latest, "qwen4-packed-1")
        let refsDir = repo.appending(path: "refs", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: refsDir, withIntermediateDirectories: true)
        try Data("cccc2222dddd\n".utf8).write(to: refsDir.appending(path: "main"))

        let found = LocalCheckpointDiscovery.discover(volumes: [volume(disk)], environment: [:], home: home)
        #expect(found.count == 1)
        #expect(found.first?.path == latest.path)
        #expect(found.first?.name == "qwen4 · cccc2222")
    }
}
