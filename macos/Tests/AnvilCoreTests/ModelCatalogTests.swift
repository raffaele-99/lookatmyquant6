import AnvilCore
import Foundation
import Testing

@Suite("HardwareProfile and ModelCatalog")
struct ModelCatalogTests {
    @Test("HardwareProfile detects current host and builds simulated profiles")
    func hardwareProfile() {
        let current = HardwareProfile.current()
        #expect(!current.chipName.isEmpty)
        #expect(current.physicalMemoryBytes > 0)
        #expect(current.cpuCoreCount > 0)

        let sim = HardwareProfile.simulated(ramGB: 24, chipName: "Apple M4 Pro", cpuCoreCount: 14)
        #expect(sim.memoryRoundedGB == 24)
        #expect(sim.summaryLabel == "Apple M4 Pro · 14 cores · 24 GB RAM")
    }

    @Test("Qwen4 recommendations match unified memory tiers and Swift overlay specs")
    func qwen4Recommendations() {
        let whole = ModelCatalog.tier11_8
        let split = ModelCatalog.tier3_5
        #expect(ModelCatalog.qwen4Tiers == [whole, split])
        #expect(ModelCatalog.allCatalogTiers.filter { $0.family == .qwen4 } == [whole, split])

        for ram in [20, 24, 32, 64] {
            let hardware = HardwareProfile.simulated(ramGB: ram)
            let recommendation = ModelCatalog.recommend(for: hardware)
            #expect(recommendation.primaryTier == whole)
            #expect(recommendation.recommendedRouterMode == nil)
            #expect(recommendation.fitsByRepoId == [whole.repoId: .ideal, split.repoId: .fits])

            let overlay = ModelCatalog.recommend(for: hardware, swiftOverlay: true)
            #expect(overlay.primaryTier == whole)
            #expect(overlay.fitsByRepoId == [whole.repoId: .ideal, split.repoId: .tooLarge])
        }

        for ram in [8, 12, 16] {
            let hardware = HardwareProfile.simulated(ramGB: ram)
            let recommendation = ModelCatalog.recommend(for: hardware)
            #expect(recommendation.primaryTier == split)
            #expect(recommendation.recommendedRouterMode == (ram == 16 ? "balanced" : "fast"))
            #expect(recommendation.fit(for: whole) == (ram == 16 ? .tight : .tooLarge))
            #expect(recommendation.fit(for: split) == .ideal)

            let overlay = ModelCatalog.recommend(for: hardware, swiftOverlay: true)
            #expect(overlay.primaryTier == split)
            #expect(overlay.fitsByRepoId == [whole.repoId: .tooLarge, split.repoId: .ideal])
        }
    }

    @Test("Mistral 5 Nano recommendations and presets match RAM sizes")
    func mistral5Recommendations() {
        #expect(ModelCatalog.mistral5Tiers.count == 3)
        let hw64 = HardwareProfile.simulated(ramGB: 64)
        #expect(ModelCatalog.recommendMistral5(for: hw64).primaryTier == ModelCatalog.nano38)
        #expect(ModelCatalog.nano38.recommendedPreset(for: hw64) == "all")

        let hw24 = HardwareProfile.simulated(ramGB: 24)
        #expect(ModelCatalog.recommendMistral5(for: hw24).primaryTier == ModelCatalog.nano24)
        #expect(ModelCatalog.nano24.recommendedPreset(for: hw24) == "24gb_mac")
        #expect(abs(ModelCatalog.nano24.effectiveRamGB(for: hw24) - 10.8) < 0.01)

        let hw16 = HardwareProfile.simulated(ramGB: 16)
        #expect(ModelCatalog.nano24.recommendedPreset(for: hw16) == "16gb")
        #expect(abs(ModelCatalog.nano24.effectiveRamGB(for: hw16) - 13.3) < 0.01)

        let hw12 = HardwareProfile.simulated(ramGB: 12)
        #expect(ModelCatalog.nano24.recommendedPreset(for: hw12) == "12gb")
        #expect(ModelCatalog.recommendMistral5(for: hw12).fit(for: ModelCatalog.nano24) == .tight)
    }

    @Test("Muse Glimmer 1.5 catalog, recommendations, and bundle detection match specifications")
    func glimmerCatalogAndDetection() throws {
        #expect(ModelCatalog.glimmerTiers.count == 4)
        #expect(ModelCatalog.allCatalogTiers.count == 9)

        #expect(ModelCatalog.glimmerTCQ4.repoId == "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit")
        #expect(abs(ModelCatalog.glimmerTCQ4.ramGB - 13.5) < 0.01)
        #expect(abs(ModelCatalog.glimmerTCQ4.compactDiskGB - 16.15) < 0.01)
        #expect(ModelCatalog.glimmerTCQ4.defaultGlobalKv == "q4_0")
        #expect(ModelCatalog.glimmerTCQ4.supportsDFlash2)
        #expect(!ModelCatalog.glimmerTCQ4.supportsSwiftOverlay)

        #expect(ModelCatalog.glimmerTCQ3.repoId == "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit")
        #expect(abs(ModelCatalog.glimmerTCQ3.ramGB - 10.2) < 0.01)
        #expect(abs(ModelCatalog.glimmerTCQ3.compactDiskGB - 12.68) < 0.01)
        #expect(ModelCatalog.glimmerTCQ3.defaultGlobalKv == "q8_0")

        #expect(ModelCatalog.glimmerMixed467.repoId == "precisit/Muse-Glimmer-1.5-30B-MLX-Mixed-4.67bpw")
        #expect(abs(ModelCatalog.glimmerMixed467.ramGB - 15.3) < 0.01)
        #expect(abs(ModelCatalog.glimmerMixed467.compactDiskGB - 17.39) < 0.01)

        #expect(ModelCatalog.glimmerQADInt4.repoId == "smartypantsnet/Muse-Glimmer-1.5-30B-INT4-MLX-4bit")
        #expect(abs(ModelCatalog.glimmerQADInt4.ramGB - 15.7) < 0.01)
        #expect(abs(ModelCatalog.glimmerQADInt4.compactDiskGB - 15.67) < 0.01)

        // Hardware recommendations & KV mode selection
        let rec32 = ModelCatalog.recommendGlimmer(for: .simulated(ramGB: 32))
        #expect(rec32.primaryTier == ModelCatalog.glimmerTCQ4)
        #expect(rec32.recommendedGlobalKv == "q8_0")
        #expect(rec32.fit(for: ModelCatalog.glimmerTCQ4) == .ideal)
        #expect(rec32.fit(for: ModelCatalog.glimmerTCQ3) == .fits)

        let rec24 = ModelCatalog.recommendGlimmer(for: .simulated(ramGB: 24))
        #expect(rec24.primaryTier == ModelCatalog.glimmerTCQ4)
        #expect(rec24.recommendedGlobalKv == "q4_0")
        #expect(rec24.fit(for: ModelCatalog.glimmerTCQ4) == .ideal)
        #expect(rec24.fit(for: ModelCatalog.glimmerTCQ3) == .ideal)
        #expect(rec24.fit(for: ModelCatalog.glimmerMixed467) == .fits)

        let rec16 = ModelCatalog.recommendGlimmer(for: .simulated(ramGB: 16))
        #expect(rec16.primaryTier == ModelCatalog.glimmerTCQ3)
        #expect(rec16.fit(for: ModelCatalog.glimmerTCQ3) == .tight)
        #expect(rec16.fit(for: ModelCatalog.glimmerTCQ4) == .tooLarge)

        // Detection by repo ID, local glimmer manifest, local config.json, and name
        #expect(ModelCatalog.isGlimmerModel(ModelCatalog.glimmerTCQ4.repoId))
        #expect(ModelCatalog.family(for: ModelCatalog.glimmerTCQ4.repoId) == .glimmer)
        #expect(ModelCatalog.isGlimmerModel("custom-org/my-glimmer-checkpoint"))
        #expect(!ModelCatalog.isGlimmerModel(ModelCatalog.tier11_8.repoId))

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-glimmer-detect-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let manifestDir = tempRoot.appendingPathComponent("bundle-a", isDirectory: true)
        try FileManager.default.createDirectory(at: manifestDir, withIntermediateDirectories: true)
        try Data(#"{"format":"glimmer-lamq-1"}"#.utf8)
            .write(to: manifestDir.appendingPathComponent(ModelCatalog.glimmerManifestFile))
        #expect(ModelCatalog.isGlimmerModel(manifestDir.path))

        let configDir = tempRoot.appendingPathComponent("bundle-b", isDirectory: true)
        try FileManager.default.createDirectory(at: configDir, withIntermediateDirectories: true)
        try Data(#"{"text_config":{"model_type":"muse_glimmer"}}"#.utf8)
            .write(to: configDir.appendingPathComponent("config.json"))
        #expect(ModelCatalog.isGlimmerModel(configDir.path))
    }

    @Test("Local Hugging Face cache scanner avoids symlink double-counting and detects Swift overlays")
    func localCacheAndOverlayScanning() throws {
        let fm = FileManager.default
        let tempHF = fm.temporaryDirectory
            .appendingPathComponent("anvil-hf-scan-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempHF) }

        let repoId = ModelCatalog.glimmerTCQ4.repoId
        let repoCacheDir = tempHF
            .appendingPathComponent("hub/models--netprojects--Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit", isDirectory: true)
        let blobsDir = repoCacheDir.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoCacheDir.appendingPathComponent("snapshots/rev1", isDirectory: true)
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)

        let blob1 = blobsDir.appendingPathComponent("blob_manifest")
        let blob2 = blobsDir.appendingPathComponent("blob_weights")
        let partial = blobsDir.appendingPathComponent("blob_part.incomplete")
        try Data(repeating: 0x11, count: 512).write(to: blob1)
        try Data(repeating: 0x22, count: 4096).write(to: blob2)
        try Data(repeating: 0x33, count: 2048).write(to: partial)

        try fm.createSymbolicLink(at: snapDir.appendingPathComponent(ModelCatalog.glimmerManifestFile), withDestinationURL: blob1)
        try fm.createSymbolicLink(at: snapDir.appendingPathComponent("model.safetensors"), withDestinationURL: blob2)

        #expect(ModelCatalog.localDownloadStatus(for: repoId, hfHome: tempHF) == .downloaded(sizeBytes: 4608))
        #expect(ModelCatalog.localDownloadStatus(for: ModelCatalog.tier11_8.repoId, hfHome: tempHF) == .notDownloaded)

        // Swift overlay detection
        #expect(!ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: tempHF))
        let overlayDir = ModelCatalog.swiftOverlaysDirectory(hfHome: tempHF)
            .appendingPathComponent(
                "swift-shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-11.8GB-abcdef123456-\(ModelCatalog.swiftOverlayRevisionPrefix)",
                isDirectory: true
            )
        try fm.createDirectory(at: overlayDir, withIntermediateDirectories: true)
        try Data(#"{"format":"qwen4-packed-1","weight_overlay":{"kind":"layer_linear_overlay"}}"#.utf8)
            .write(to: overlayDir.appendingPathComponent("manifest.json"))

        #expect(ModelCatalog.localSwiftOverlayStatus(for: ModelCatalog.tier11_8.repoId, hfHome: tempHF).isAvailableLocally)
        #expect(ModelCatalog.hasAnyReusableSwiftOverlay(hfHome: tempHF))
        #expect(ModelCatalog.isLocalOverlayDirectory(overlayDir.path))
    }
}
