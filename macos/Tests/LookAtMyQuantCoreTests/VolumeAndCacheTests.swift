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

        // Verify Mistral 5 Nano repo cache detection via manifest.json
        let nanoRepoId = ModelCatalog.nano24.repoId
        let nanoCacheDir = tempHF
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--shinmegamiboson--Mistral-5-Nano-LookAtMyQuant-24GB", isDirectory: true)
        let nanoBlobs = nanoCacheDir.appendingPathComponent("blobs", isDirectory: true)
        let nanoSnap = nanoCacheDir
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("feedface", isDirectory: true)
        try fm.createDirectory(at: nanoBlobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: nanoSnap, withIntermediateDirectories: true)

        let nanoManifestBlob = nanoBlobs.appendingPathComponent("blob_manifest")
        try Data(#"{"format":"mistral5-nano-lamq-v1"}"#.utf8).write(to: nanoManifestBlob)
        try fm.createSymbolicLink(at: nanoSnap.appendingPathComponent("manifest.json"), withDestinationURL: nanoManifestBlob)

        let nanoStatus = ModelCatalog.localDownloadStatus(for: nanoRepoId, hfHome: tempHF)
        XCTAssertTrue(nanoStatus.isAvailableLocally)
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

    func testExistingHuggingFaceHomeReusesSymlinkedCacheOnSelectedVolume() throws {
        let fm = FileManager.default
        let rootDir = fm.temporaryDirectory
            .appendingPathComponent("lamq6-hf-reuse-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: rootDir) }

        let fakeHome = rootDir.appendingPathComponent("home", isDirectory: true)
        let fakeCacheParent = fakeHome.appendingPathComponent(".cache", isDirectory: true)
        let fakeVolume = rootDir.appendingPathComponent("ExternalVolume", isDirectory: true)
        let otherVolume = rootDir.appendingPathComponent("OtherVolume", isDirectory: true)
        let existingHF = fakeVolume.appendingPathComponent("models/huggingface", isDirectory: true)

        try fm.createDirectory(at: fakeCacheParent, withIntermediateDirectories: true)
        try fm.createDirectory(at: existingHF, withIntermediateDirectories: true)
        try fm.createDirectory(at: otherVolume, withIntermediateDirectories: true)

        let defaultHFSymlink = fakeCacheParent.appendingPathComponent("huggingface")
        try fm.createSymbolicLink(at: defaultHFSymlink, withDestinationURL: existingHF)

        let expectedPath = existingHF.resolvingSymlinksInPath().standardizedFileURL.path
        let detected = VolumeInspector.existingHuggingFaceHome(
            onVolume: fakeVolume,
            environment: [:],
            home: fakeHome
        )
        XCTAssertEqual(detected, expectedPath)

        // Unrelated volume should not falsely reuse the symlinked cache.
        let otherDetected = VolumeInspector.existingHuggingFaceHome(
            onVolume: otherVolume,
            environment: [:],
            home: fakeHome
        )
        XCTAssertNil(otherDetected)

        // StorageVolume.resolvedHuggingFacePath() should return the existing path instead of suggestedHuggingFacePath.
        let volume = StorageVolume(
            name: "ExternalVolume",
            mountPath: fakeVolume.path,
            availableBytes: 500_000_000_000,
            totalBytes: 1_000_000_000_000,
            isExternal: true
        )
        XCTAssertEqual(
            volume.resolvedHuggingFacePath(environment: [:], home: fakeHome),
            expectedPath
        )

        // Explicit HF_HOME env pointing to another existing cache on the same volume takes precedence.
        let envHF = fakeVolume.appendingPathComponent("custom-hf", isDirectory: true)
        try fm.createDirectory(at: envHF, withIntermediateDirectories: true)
        let expectedEnvPath = envHF.resolvingSymlinksInPath().standardizedFileURL.path
        let envDetected = VolumeInspector.existingHuggingFaceHome(
            onVolume: fakeVolume,
            environment: ["HF_HOME": envHF.path],
            home: fakeHome
        )
        XCTAssertEqual(envDetected, expectedEnvPath)
    }

    func testLocalSwiftOverlayDetectionAndLocalOverlayDirectoryCheck() throws {
        let fm = FileManager.default
        let tempHF = fm.temporaryDirectory
            .appendingPathComponent("lamq6-swift-ov-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempHF) }

        let repoId = ModelCatalog.tier11_8.repoId
        XCTAssertEqual(ModelCatalog.localSwiftOverlayStatus(for: repoId, hfHome: tempHF), .notDownloaded)
        XCTAssertFalse(ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: tempHF))

        let overlayDir = ModelCatalog.swiftOverlaysDirectory(hfHome: tempHF)
            .appendingPathComponent(
                "swift-shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-11.8GB-abcdef123456-\(ModelCatalog.swiftOverlayRevisionPrefix)",
                isDirectory: true
            )
        try fm.createDirectory(at: overlayDir, withIntermediateDirectories: true)
        try Data(repeating: 0x55, count: 4096).write(to: overlayDir.appendingPathComponent("layer_00_overlay.safetensors"))

        // Without manifest.json, partial overlay must not count as downloaded.
        XCTAssertEqual(ModelCatalog.localSwiftOverlayStatus(for: repoId, hfHome: tempHF), .notDownloaded)
        XCTAssertFalse(ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: tempHF))
        XCTAssertFalse(ModelCatalog.isLocalOverlayDirectory(overlayDir.path))

        let manifestJSON = #"{"format":"qwen4-packed-1","weight_overlay":{"kind":"layer_linear_overlay"}}"#
        try Data(manifestJSON.utf8).write(to: overlayDir.appendingPathComponent("manifest.json"))

        let status = ModelCatalog.localSwiftOverlayStatus(for: repoId, hfHome: tempHF)
        XCTAssertTrue(status.isAvailableLocally)
        XCTAssertGreaterThan(status.sizeBytes ?? 0, 4096)
        XCTAssertTrue(ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: tempHF))
        XCTAssertTrue(ModelCatalog.isLocalOverlayDirectory(overlayDir.path))
    }
}
