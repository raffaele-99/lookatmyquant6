import Foundation
import LookAtMyQuantCore
import XCTest

final class VolumeAndCacheTests: XCTestCase {
    func testExternalVolumeRootExtraction() {
        let ext = VolumeInspector.externalVolumeRoot(for: "/Volumes/WorkSSD/LookAtMyQuant-6/huggingface")
        XCTAssertEqual(ext?.mountRoot, "/Volumes/WorkSSD")
        XCTAssertEqual(ext?.volumeName, "WorkSSD")

        XCTAssertNil(VolumeInspector.externalVolumeRoot(for: "/tmp/local-cache"))
        XCTAssertNil(VolumeInspector.externalVolumeRoot(for: "/Volumes/"))
    }

    func testMountGuardDetectsUnpluggedExternalDrive() {
        var config = AppConfig()
        config.hfHome = "/Volumes/WorkSSD/LookAtMyQuant-6/huggingface"
        config.promptCacheDir = "/Volumes/WorkSSD/LookAtMyQuant-6/prompt-cache"
        config.requireExternalVolume = true

        let unplugged = VolumeInspector.validateStorage(for: config, isMounted: { _ in false })
        XCTAssertEqual(
            unplugged,
            .driveUnplugged(
                volumeName: "WorkSSD",
                affectedPaths: [
                    "/Volumes/WorkSSD/LookAtMyQuant-6/huggingface",
                    "/Volumes/WorkSSD/LookAtMyQuant-6/prompt-cache",
                ]
            )
        )
        XCTAssertFalse(unplugged.isOK)

        let mounted = VolumeInspector.validateStorage(for: config, isMounted: { $0 == "/Volumes/WorkSSD" })
        XCTAssertEqual(mounted, .ok)
        XCTAssertTrue(mounted.isOK)
    }

    func testMountGuardBlocksInternalSSDWhenRequireExternalIsEnabled() {
        var config = AppConfig()
        config.hfHome = nil
        config.promptCacheDir = nil
        config.requireExternalVolume = true

        let result = VolumeInspector.validateStorage(for: config, isMounted: { _ in true })
        if case .internalDiskBlocked = result {
            // expected
        } else {
            XCTFail("Expected internalDiskBlocked, got \(result)")
        }
    }

    func testMountGuardBlocksUnmountedExternalEvenWhenRequireFlagIsOff() {
        var config = AppConfig()
        config.hfHome = "/Volumes/FastDrive/hf"
        config.requireExternalVolume = false

        let result = VolumeInspector.validateStorage(for: config, isMounted: { _ in false })
        if case .driveUnplugged(let volumeName, _) = result {
            XCTAssertEqual(volumeName, "FastDrive")
        } else {
            XCTFail("Expected driveUnplugged, got \(result)")
        }
    }

    func testLocalHuggingFaceCacheDetectionWithoutDoubleCountingSymlinks() throws {
        let fm = FileManager.default
        let tempHF = fm.temporaryDirectory
            .appendingPathComponent("lamq6-hf-cache-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempHF) }

        let repoId = ModelCatalog.tier14_0.repoId
        let repoCacheDir = tempHF
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-14.0GB", isDirectory: true)
        let blobsDir = repoCacheDir.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoCacheDir
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("abcdef1234", isDirectory: true)

        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)

        // Write a real blob + an incomplete blob + symlink inside snapshots/
        let blob1 = blobsDir.appendingPathComponent("blob_config")
        let blob2 = blobsDir.appendingPathComponent("blob_weights")
        let incompleteBlob = blobsDir.appendingPathComponent("blob_partial.incomplete")
        try Data(repeating: 0x41, count: 1024).write(to: blob1)
        try Data(repeating: 0x42, count: 8192).write(to: blob2)
        try Data(repeating: 0x43, count: 4096).write(to: incompleteBlob)

        try fm.createSymbolicLink(at: snapDir.appendingPathComponent("config.json"), withDestinationURL: blob1)
        try fm.createSymbolicLink(at: snapDir.appendingPathComponent("model.safetensors"), withDestinationURL: blob2)

        let status = ModelCatalog.localDownloadStatus(for: repoId, hfHome: tempHF)
        XCTAssertEqual(status, .downloaded(sizeBytes: 9216))

        let missingStatus = ModelCatalog.localDownloadStatus(for: ModelCatalog.tier18_6.repoId, hfHome: tempHF)
        XCTAssertEqual(missingStatus, .notDownloaded)
    }

    func testSafeOfflinePromptCacheCleanerPreservesUnrelatedFiles() throws {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("lamq6-pcache-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempDir) }
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)

        let snap = tempDir.appendingPathComponent("abc123.safetensors")
        let meta = tempDir.appendingPathComponent("abc123.meta.json")
        let tmp = tempDir.appendingPathComponent(".qwen4_partial.tmp")
        let userFile = tempDir.appendingPathComponent("keep-my-notes.txt")

        try Data(repeating: 1, count: 4000).write(to: snap)
        try Data(repeating: 2, count: 500).write(to: meta)
        try Data(repeating: 3, count: 250).write(to: tmp)
        try Data("important".utf8).write(to: userFile)

        let before = VolumeInspector.inspectPromptCacheDirectory(at: tempDir.path)
        XCTAssertEqual(before.usedBytes, 4750)
        XCTAssertEqual(before.snapshotCount, 1)

        let cleared = try VolumeInspector.clearPromptCacheDirectory(at: tempDir.path)
        XCTAssertEqual(cleared.clearedBytes, 4750)
        XCTAssertEqual(cleared.removedFiles, 3)

        XCTAssertFalse(fm.fileExists(atPath: snap.path))
        XCTAssertFalse(fm.fileExists(atPath: meta.path))
        XCTAssertFalse(fm.fileExists(atPath: tmp.path))
        XCTAssertTrue(fm.fileExists(atPath: userFile.path), "Unrelated user files must never be deleted")
    }
}
