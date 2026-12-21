import Foundation
import LookAtMyQuantCore
import XCTest

final class HardwareRecommenderTests: XCTestCase {
    func test64GBMacRecommends18_6GB() {
        let hw = HardwareProfile.simulated(ramGB: 64)
        let rec = ModelCatalog.recommend(for: hw)
        XCTAssertEqual(rec.primaryTier.repoId, ModelCatalog.tier18_6.repoId)
        XCTAssertNil(rec.recommendedRouterMode)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier18_6), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier14_0), .ideal)
    }

    func test32GBMacRecommends18_6GB() {
        let hw = HardwareProfile.simulated(ramGB: 32)
        let rec = ModelCatalog.recommend(for: hw)
        XCTAssertEqual(rec.primaryTier.repoId, ModelCatalog.tier18_6.repoId)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier18_6), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier14_0), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier11_8), .fits)
    }

    func test24GBMacRecommends14_0GB() {
        let hw = HardwareProfile.simulated(ramGB: 24)
        let rec = ModelCatalog.recommend(for: hw)
        XCTAssertEqual(rec.primaryTier.repoId, ModelCatalog.tier14_0.repoId)
        XCTAssertNil(rec.recommendedRouterMode)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier14_0), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier11_8), .fits)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier18_6), .tight)
    }

    func test16GBMacRecommends3_5SplitBalanced() {
        let hw = HardwareProfile.simulated(ramGB: 16)
        let rec = ModelCatalog.recommend(for: hw)
        XCTAssertEqual(rec.primaryTier.repoId, ModelCatalog.tier3_5.repoId)
        XCTAssertEqual(rec.recommendedRouterMode, "balanced")
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier3_5), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier5_3), .fits)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier11_8), .tight)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier14_0), .tooLarge)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier18_6), .tooLarge)
        XCTAssertEqual(ModelCatalog.tier3_5.recommendedRouterMode(for: hw), "balanced")
    }

    func test8GBMacRecommends3_5SplitFast() {
        let hw = HardwareProfile.simulated(ramGB: 8)
        let rec = ModelCatalog.recommend(for: hw)
        XCTAssertEqual(rec.primaryTier.repoId, ModelCatalog.tier3_5.repoId)
        XCTAssertEqual(rec.recommendedRouterMode, "fast")
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier3_5), .ideal)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier5_3), .tight)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier11_8), .tooLarge)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier14_0), .tooLarge)
        XCTAssertEqual(rec.fit(for: ModelCatalog.tier18_6), .tooLarge)
        XCTAssertEqual(ModelCatalog.tier3_5.recommendedRouterMode(for: hw), "fast")
    }

    func testCatalogMetadataMatchesSpecification() {
        XCTAssertEqual(ModelCatalog.allTiers.count, 5)
        XCTAssertEqual(ModelCatalog.tier18_6.ramGB, 18.57, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier18_6.compactDiskGB, 26.49, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier18_6.fullTableDiskGB, 60.57, accuracy: 0.001)

        XCTAssertEqual(ModelCatalog.tier14_0.ramGB, 14.02, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier14_0.compactDiskGB, 21.94, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier14_0.fullTableDiskGB, 56.03, accuracy: 0.001)

        XCTAssertEqual(ModelCatalog.tier11_8.ramGB, 11.85, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier11_8.compactDiskGB, 19.77, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier11_8.fullTableDiskGB, 53.86, accuracy: 0.001)

        XCTAssertEqual(ModelCatalog.tier5_3.ramGB, 5.30, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier5_3.compactDiskGB, 22.09, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier5_3.fullTableDiskGB, 56.18, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier5_3.kind, .split)

        XCTAssertEqual(ModelCatalog.tier3_5.ramGB, 3.50, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier3_5.compactDiskGB, 19.93, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier3_5.fullTableDiskGB, 54.01, accuracy: 0.001)
        XCTAssertEqual(ModelCatalog.tier3_5.kind, .split)
    }

    func testSwiftOverlayRecommendationsAndSpecs() {
        let hw32 = HardwareProfile.simulated(ramGB: 32)
        let rec32 = ModelCatalog.recommend(for: hw32, swiftOverlay: true)
        XCTAssertEqual(rec32.primaryTier.repoId, ModelCatalog.tier18_6.repoId)
        XCTAssertEqual(rec32.fit(for: ModelCatalog.tier18_6), .ideal)
        XCTAssertEqual(rec32.fit(for: ModelCatalog.tier14_0), .ideal)
        XCTAssertEqual(rec32.fit(for: ModelCatalog.tier11_8), .fits)
        XCTAssertEqual(rec32.fit(for: ModelCatalog.tier3_5), .tooLarge)

        let hw24 = HardwareProfile.simulated(ramGB: 24)
        let rec24 = ModelCatalog.recommend(for: hw24, swiftOverlay: true)
        XCTAssertEqual(rec24.primaryTier.repoId, ModelCatalog.tier11_8.repoId)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.tier11_8), .ideal)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.tier14_0), .fits)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.tier18_6), .tooLarge)

        let hw16 = HardwareProfile.simulated(ramGB: 16)
        let rec16 = ModelCatalog.recommend(for: hw16, swiftOverlay: true)
        XCTAssertEqual(rec16.fit(for: ModelCatalog.tier11_8), .tooLarge)

        XCTAssertTrue(ModelCatalog.tier11_8.supportsSwiftOverlay)
        XCTAssertFalse(ModelCatalog.tier3_5.supportsSwiftOverlay)
        XCTAssertEqual(ModelCatalog.tier11_8.ramGB(swiftOverlay: true), 13.38, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.tier14_0.ramGB(swiftOverlay: true), 15.50, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.tier11_8.diskGB(fullTable: false, swiftOverlay: true), 22.33, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.tier11_8.displayName(swiftOverlay: true), "Swift-Qwen4-35B-A3B · 11.8 GB")
        XCTAssertEqual(
            ModelCatalog.displayName(for: "Swift-Qwen4-35B-A3B-LookAtMyQuant-11.8GB"),
            "Swift-Qwen4-35B-A3B · 11.8 GB"
        )
    }

    func testMistral5CatalogSpecsRecommendationsAndDetection() throws {
        XCTAssertEqual(ModelCatalog.allTiers.count, 5)
        XCTAssertEqual(ModelCatalog.mistral5Tiers.count, 3)
        XCTAssertEqual(ModelCatalog.allCatalogTiers.count, 8)

        XCTAssertEqual(ModelCatalog.nano38.family, .mistral5)
        XCTAssertEqual(ModelCatalog.nano38.ramGB, 38.4, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.nano38.compactDiskGB, 40.0, accuracy: 0.01)
        XCTAssertFalse(ModelCatalog.nano38.supportsSwiftOverlay)
        XCTAssertFalse(ModelCatalog.nano38.supportsFullTable)

        XCTAssertEqual(ModelCatalog.nano32.family, .mistral5)
        XCTAssertEqual(ModelCatalog.nano32.ramGB, 32.5, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.nano32.compactDiskGB, 34.1, accuracy: 0.01)

        XCTAssertEqual(ModelCatalog.nano24.family, .mistral5)
        XCTAssertEqual(ModelCatalog.nano24.ramGB, 24.0, accuracy: 0.01)
        XCTAssertEqual(ModelCatalog.nano24.compactDiskGB, 25.7, accuracy: 0.01)

        // Hardware recommendations and presets
        let hw64 = HardwareProfile.simulated(ramGB: 64)
        let rec64 = ModelCatalog.recommendMistral5(for: hw64)
        XCTAssertEqual(rec64.primaryTier.repoId, ModelCatalog.nano38.repoId)
        XCTAssertEqual(rec64.fit(for: ModelCatalog.nano38), .ideal)
        XCTAssertEqual(ModelCatalog.nano38.recommendedPreset(for: hw64), "all")
        XCTAssertEqual(ModelCatalog.nano38.effectiveRamGB(for: hw64), 38.4, accuracy: 0.01)

        let hw32 = HardwareProfile.simulated(ramGB: 32)
        let rec32 = ModelCatalog.recommendMistral5(for: hw32)
        XCTAssertEqual(rec32.primaryTier.repoId, ModelCatalog.nano24.repoId)
        XCTAssertEqual(rec32.fit(for: ModelCatalog.nano24), .ideal)
        XCTAssertEqual(ModelCatalog.nano24.recommendedPreset(for: hw32), "all")
        XCTAssertEqual(ModelCatalog.nano38.recommendedPreset(for: hw32), "24gb_mac")

        let hw24 = HardwareProfile.simulated(ramGB: 24)
        let rec24 = ModelCatalog.recommendMistral5(for: hw24)
        XCTAssertEqual(rec24.primaryTier.repoId, ModelCatalog.nano24.repoId)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.nano24), .ideal)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.nano32), .fits)
        XCTAssertEqual(rec24.fit(for: ModelCatalog.nano38), .fits)
        XCTAssertEqual(ModelCatalog.nano24.recommendedPreset(for: hw24), "24gb_mac")
        XCTAssertEqual(ModelCatalog.nano24.effectiveRamGB(for: hw24), 10.8, accuracy: 0.01)

        let hw16 = HardwareProfile.simulated(ramGB: 16)
        let rec16 = ModelCatalog.recommendMistral5(for: hw16)
        XCTAssertEqual(rec16.primaryTier.repoId, ModelCatalog.nano24.repoId)
        XCTAssertEqual(rec16.fit(for: ModelCatalog.nano24), .ideal)
        XCTAssertEqual(rec16.fit(for: ModelCatalog.nano38), .tight)
        XCTAssertEqual(ModelCatalog.nano24.recommendedPreset(for: hw16), "16gb")
        XCTAssertEqual(ModelCatalog.nano24.effectiveRamGB(for: hw16), 13.3, accuracy: 0.01)

        let hw12 = HardwareProfile.simulated(ramGB: 12)
        let rec12 = ModelCatalog.recommendMistral5(for: hw12)
        XCTAssertEqual(rec12.fit(for: ModelCatalog.nano24), .tight)
        XCTAssertEqual(rec12.fit(for: ModelCatalog.nano32), .tooLarge)
        XCTAssertEqual(ModelCatalog.nano24.recommendedPreset(for: hw12), "12gb")
        XCTAssertEqual(ModelCatalog.nano24.effectiveRamGB(for: hw12), 10.3, accuracy: 0.01)

        let hw8 = HardwareProfile.simulated(ramGB: 8)
        let rec8 = ModelCatalog.recommendMistral5(for: hw8)
        XCTAssertEqual(rec8.fit(for: ModelCatalog.nano24), .tooLarge)

        // Detection by repo ID, NemoChonk name, and local manifest
        XCTAssertTrue(ModelCatalog.isMistral5Model(ModelCatalog.nano24.repoId))
        XCTAssertTrue(ModelCatalog.isMistral5Model("org/NemoChonk-Nano-95B-A7B"))
        XCTAssertFalse(ModelCatalog.isMistral5Model(ModelCatalog.tier14_0.repoId))
        XCTAssertEqual(ModelCatalog.tier(matching: ModelCatalog.nano32.repoId), ModelCatalog.nano32)
        XCTAssertEqual(
            ModelCatalog.displayName(for: ModelCatalog.nano24.repoId, swiftOverlay: true),
            "Mistral 5 Nano · 24 GB"
        )

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lamq6-m5-detect-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try Data(#"{"format":"mistral5-nano-lamq-mixed-v1"}"#.utf8)
            .write(to: tempDir.appendingPathComponent("manifest.json"))
        XCTAssertTrue(ModelCatalog.isMistral5Model(tempDir.path))
    }
}
