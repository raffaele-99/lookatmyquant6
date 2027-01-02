import AnvilCore
import Foundation
import Testing

@Suite("VolumeInspector and Disk Prompt Cache")
struct VolumeAndStorageTests {
    @Test("External volume root extraction and suggested paths use Anvil directory")
    func volumePathsAndExtraction() {
        let ext = VolumeInspector.externalVolumeRoot(for: "/Volumes/WorkSSD/Anvil/huggingface")
        #expect(ext?.mountRoot == "/Volumes/WorkSSD")
        #expect(ext?.volumeName == "WorkSSD")
        #expect(VolumeInspector.externalVolumeRoot(for: "/tmp/local") == nil)
        #expect(VolumeInspector.externalVolumeRoot(for: "/Volumes/") == nil)

        let volume = StorageVolume(
            name: "WorkSSD",
            mountPath: "/Volumes/WorkSSD",
            availableBytes: 500_000_000_000,
            totalBytes: 1_000_000_000_000,
            isExternal: true
        )
        #expect(VolumeInspector.suggestedHuggingFaceHome(on: volume) == "/Volumes/WorkSSD/Anvil/huggingface")
        #expect(VolumeInspector.suggestedPromptCacheDirectory(on: volume) == "/Volumes/WorkSSD/Anvil/prompt-cache")
    }

    @Test("Storage mount guard catches unplugged drives and internal-SSD violations")
    func mountGuardValidation() {
        var config = AnvilConfiguration()
        config.hfHome = "/Volumes/WorkSSD/Anvil/huggingface"
        config.promptCacheDir = "/Volumes/WorkSSD/Anvil/prompt-cache"
        config.requireExternalVolume = true

        let unplugged = VolumeInspector.validateStorage(for: config, isMounted: { _ in false })
        #expect(
            unplugged == .driveUnplugged(
                volumeName: "WorkSSD",
                affectedPaths: [
                    "/Volumes/WorkSSD/Anvil/huggingface",
                    "/Volumes/WorkSSD/Anvil/prompt-cache",
                ]
            )
        )
        #expect(!unplugged.isOK)

        let mounted = VolumeInspector.validateStorage(for: config, isMounted: { $0 == "/Volumes/WorkSSD" })
        #expect(mounted == .ok)
        #expect(mounted.isOK)

        var internalConfig = AnvilConfiguration()
        internalConfig.requireExternalVolume = true
        let internalDefaultHF = URL(fileURLWithPath: "/tmp/anvil-internal-hf-cache", isDirectory: true)
        let blocked = VolumeInspector.validateStorage(
            for: internalConfig,
            environment: [:],
            defaultHfHome: internalDefaultHF,
            isMounted: { _ in true }
        )
        if case .internalDiskBlocked = blocked {
            // Expected.
        } else {
            Issue.record("Expected internalDiskBlocked, got \(blocked)")
        }

        // Symlinked default HF_HOME pointing onto an external volume satisfies Require External Storage when mounted
        // and triggers driveUnplugged when disconnected.
        let fm = FileManager.default
        let symlinkRoot = fm.temporaryDirectory.appendingPathComponent("anvil-symlink-hf-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: symlinkRoot) }
        try? fm.createDirectory(at: symlinkRoot, withIntermediateDirectories: true)
        let symlinkHF = symlinkRoot.appendingPathComponent("huggingface")
        try? fm.createSymbolicLink(atPath: symlinkHF.path, withDestinationPath: "/Volumes/WorkSSD/ai/huggingface")
        let symlinkMounted = VolumeInspector.validateStorage(
            for: internalConfig,
            environment: [:],
            defaultHfHome: symlinkHF,
            isMounted: { $0 == "/Volumes/WorkSSD" }
        )
        #expect(symlinkMounted == .ok)
        let symlinkUnplugged = VolumeInspector.validateStorage(
            for: internalConfig,
            environment: [:],
            defaultHfHome: symlinkHF,
            isMounted: { _ in false }
        )
        #expect(
            symlinkUnplugged == .driveUnplugged(
                volumeName: "WorkSSD",
                affectedPaths: ["/Volumes/WorkSSD/ai/huggingface"]
            )
        )

        // Unmounted external drive is blocked even when requireExternalVolume is false.
        var unguardedConfig = AnvilConfiguration()
        unguardedConfig.hfHome = "/Volumes/FastDrive/hf"
        unguardedConfig.requireExternalVolume = false
        let stillBlocked = VolumeInspector.validateStorage(for: unguardedConfig, isMounted: { _ in false })
        if case .driveUnplugged(let name, _) = stillBlocked {
            #expect(name == "FastDrive")
        } else {
            Issue.record("Expected driveUnplugged, got \(stillBlocked)")
        }
    }

    @Test("Setup checks the download location and cache drive independently")
    func storageChoices() {
        let environment = ["HF_HOME": "/Volumes/Storage/huggingface"]
        var draft = AnvilConfiguration(requireExternalVolume: true)
        func checkStorage() -> StorageGuardResult {
            VolumeInspector.validateStorage(for: draft, environment: environment, isMounted: { $0 == "/Volumes/Storage" })
        }
        #expect(checkStorage() == .ok)
        draft.promptCacheDir = "/tmp/test-cache"
        #expect(!checkStorage().isOK)
        draft.promptCacheDir = "/Volumes/Disconnected/prompt-cache"
        #expect(checkStorage() == .driveUnplugged(
            volumeName: "Disconnected", affectedPaths: ["/Volumes/Disconnected/prompt-cache"]
        ))
        draft.promptCacheDir = nil
        #expect(checkStorage().isOK)
        draft.hfHome = "/tmp/downloads"
        #expect(!checkStorage().isOK)
    }

    @Test("Choosing a cache folder makes no writes and rejects checkpoints and unrelated files")
    func cacheFolderSelection() throws {
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: UUID().uuidString)
        try manager.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: root) }

        let proposed = root.appending(path: "Anvil/prompt-cache")
        #expect(VolumeInspector.cacheFolderIssue(at: proposed.path) == nil)
        #expect(!manager.fileExists(atPath: proposed.path))
        #expect(VolumeInspector.cacheFolderIssue(at: "") != nil)
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) == nil)

        let checkpoint = root.appending(path: "manifest.json")
        try Data().write(to: checkpoint)
        #expect(VolumeInspector.folderIssue(at: checkpoint.path) != nil)
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) != nil)
        try manager.removeItem(at: checkpoint)

        let weights = root.appending(path: "model.safetensors")
        try Data().write(to: weights)
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) != nil)
        #expect(manager.fileExists(atPath: weights.path))
        try manager.removeItem(at: weights)

        let native = root.appending(path: "anvil_glimmer_v1-model-12-digest.safetensors")
        try Data().write(to: native)
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) == nil)
        try Data().write(to: root.appending(path: "index.json"))
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) != nil)
        try Data().write(to: root.appending(path: "legacy.safetensors"))
        try Data().write(to: root.appending(path: "legacy.meta.json"))
        #expect(VolumeInspector.cacheFolderIssue(at: root.path) == nil)
    }

    @Test("Offline prompt-cache cleaner removes only cache artifacts and keeps user files")
    func offlinePromptCacheCleaner() throws {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("anvil-pcache-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempDir) }
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)

        let snap = tempDir.appendingPathComponent("snap1.safetensors")
        let meta = tempDir.appendingPathComponent("snap1.meta.json")
        let tmp = tempDir.appendingPathComponent(".glimmer_partial.tmp")
        let userFile = tempDir.appendingPathComponent("notes.txt")

        try Data(repeating: 1, count: 4000).write(to: snap)
        try Data(repeating: 2, count: 500).write(to: meta)
        try Data(repeating: 3, count: 250).write(to: tmp)
        try Data("keep".utf8).write(to: userFile)

        let before = VolumeInspector.inspectPromptCacheDirectory(at: tempDir.path)
        #expect(before.usedBytes == 4750)
        #expect(before.snapshotCount == 1)

        let cleared = try VolumeInspector.clearPromptCacheDirectory(at: tempDir.path)
        #expect(cleared.clearedBytes == 4750)
        #expect(cleared.removedFiles == 3)
        #expect(!fm.fileExists(atPath: snap.path))
        #expect(!fm.fileExists(atPath: meta.path))
        #expect(!fm.fileExists(atPath: tmp.path))
        #expect(fm.fileExists(atPath: userFile.path))
    }

    @Test("existingHuggingFaceHome reuses symlinked HF cache on the selected volume")
    func reusesSymlinkedHuggingFaceHome() throws {
        let fm = FileManager.default
        let rootDir = fm.temporaryDirectory
            .appendingPathComponent("anvil-hf-reuse-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: rootDir) }

        let fakeHome = rootDir.appendingPathComponent("home", isDirectory: true)
        let fakeCacheParent = fakeHome.appendingPathComponent(".cache", isDirectory: true)
        let fakeVolume = rootDir.appendingPathComponent("ExternalVolume", isDirectory: true)
        let existingHF = fakeVolume.appendingPathComponent("models/huggingface", isDirectory: true)

        try fm.createDirectory(at: fakeCacheParent, withIntermediateDirectories: true)
        try fm.createDirectory(at: existingHF, withIntermediateDirectories: true)
        try fm.createSymbolicLink(
            at: fakeCacheParent.appendingPathComponent("huggingface"),
            withDestinationURL: existingHF
        )

        let expected = existingHF.resolvingSymlinksInPath().standardizedFileURL.path
        let detected = VolumeInspector.existingHuggingFaceHome(onVolume: fakeVolume, environment: [:], home: fakeHome)
        #expect(detected == expected)
    }
}
