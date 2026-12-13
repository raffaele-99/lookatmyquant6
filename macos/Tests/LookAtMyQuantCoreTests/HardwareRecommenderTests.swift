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
}
