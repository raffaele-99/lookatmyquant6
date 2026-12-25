import Foundation
import LookAtMyQuantCore
import XCTest

final class AppConfigTests: XCTestCase {
    func testDefaultsNeverEnableInternalPromptCache() {
        let config = AppConfig()
        XCTAssertEqual(config.schemaVersion, 1)
        XCTAssertFalse(config.onboardingCompleted)
        XCTAssertEqual(config.model, "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
        XCTAssertNil(config.modelId)
        XCTAssertEqual(config.host, "127.0.0.1")
        XCTAssertEqual(config.port, 5267)
        XCTAssertEqual(AppConfig.defaultPort, 5267)
        XCTAssertEqual(config.apiBaseURLString, "http://127.0.0.1:5267/v1")
        XCTAssertEqual(config.context, 262_144)
        XCTAssertEqual(config.globalKv, "q8_0")
        XCTAssertEqual(config.reasoningEffort, "medium")
        XCTAssertNil(config.routerMode)
        XCTAssertEqual(config.gpuExpertCacheMb, 0)
        XCTAssertNil(config.drafter)
        XCTAssertFalse(config.fullTable)
        XCTAssertFalse(config.swiftOverlay)
        XCTAssertNil(config.preset)
        XCTAssertNil(config.cacheGb)
        XCTAssertEqual(config.capacity, 100)
        XCTAssertEqual(AppConfig.minCapacity, 20)
        XCTAssertEqual(AppConfig.maxCapacity, 100)
        XCTAssertEqual(AppConfig.capacityStep, 10)
        XCTAssertEqual(config.capacityURL.absoluteString, "http://127.0.0.1:5267/v1/capacity")
        XCTAssertNil(config.hfHome)
        XCTAssertNil(config.promptCacheDir, "prompt_cache_dir must default to nil (OFF)")
        XCTAssertEqual(config.promptCacheGb, 20.0, accuracy: 0.001)
        XCTAssertFalse(config.requireExternalVolume)
        XCTAssertFalse(config.startOnLogin)
        XCTAssertFalse(config.autoStartServer, "auto_start_server must default to false so the menu bar app does not load weights on launch")
        XCTAssertFalse(config.keepRunningInBackground)
        XCTAssertNil(config.lamq6Bin)
    }

    func testRoundTripAndSnakeCaseSchemaMatchPythonContract() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lamq6-config-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let configURL = tempDir.appendingPathComponent("config.json")
        let store = ConfigStore(fileURL: configURL)

        var original = AppConfig()
        original.onboardingCompleted = true
        original.model = ModelCatalog.tier18_6.repoId
        original.gpuExpertCacheMb = 4096
        original.drafter = "dflash2"
        original.swiftOverlay = true
        original.preset = "24gb_mac"
        original.cacheGb = 11.5
        original.capacity = 60
        original.port = 9090
        original.globalKv = "q4_0"
        original.reasoningEffort = "high"
        original.hfHome = "/Volumes/SampleSSD/huggingface"
        original.promptCacheDir = "/Volumes/SampleSSD/prompt-cache"
        original.promptCacheGb = 35.0
        original.requireExternalVolume = true
        original.keepRunningInBackground = true
        original.temp = 0.7
        original.topP = 0.9
        original.topK = 40

        try store.save(original)
        let loaded = try store.loadStrict()
        XCTAssertEqual(loaded, original)

        // Verify exact snake_case keys and explicit nulls in emitted JSON.
        let rawData = try Data(contentsOf: configURL)
        let rawObject = try XCTUnwrap(try JSONSerialization.jsonObject(with: rawData) as? [String: Any])
        let expectedKeys: Set<String> = [
            "schema_version",
            "onboarding_completed",
            "model",
            "model_id",
            "host",
            "port",
            "context",
            "global_kv",
            "reasoning_effort",
            "router_mode",
            "gpu_expert_cache_mb",
            "drafter",
            "full_table",
            "swift_overlay",
            "preset",
            "cache_gb",
            "capacity",
            "temp",
            "top_p",
            "top_k",
            "hf_home",
            "prompt_cache_dir",
            "prompt_cache_gb",
            "require_external_volume",
            "start_on_login",
            "auto_start_server",
            "keep_running_in_background",
            "lamq6_bin",
            "active_profile",
            "profiles",
        ]
        XCTAssertEqual(Set(rawObject.keys), expectedKeys)
        XCTAssertTrue(rawObject["model_id"] is NSNull)
        XCTAssertTrue(rawObject["lamq6_bin"] is NSNull)
        XCTAssertTrue(rawObject["active_profile"] is NSNull)
        let emittedProfiles = try XCTUnwrap(rawObject["profiles"] as? [[String: Any]])
        XCTAssertEqual(emittedProfiles.count, 2)
    }

    func testServerProfilesRoundTripApplyAndCapture() throws {
        var config = AppConfig()
        XCTAssertEqual(config.profiles.map(\.id), ["chat", "coding"])
        XCTAssertEqual(config.profiles[0].drafter, "mtp")
        XCTAssertEqual(config.profiles[0].temp, 0.7)
        XCTAssertEqual(config.profiles[1].drafter, "dflash2")
        XCTAssertEqual(config.profiles[1].temp, 0.0)
        XCTAssertEqual(config.profiles[1].reasoningEffort, "off")
        XCTAssertNil(config.activeProfile)

        let coding = try XCTUnwrap(config.findProfile("Coding"))
        config.applyProfile(coding)
        XCTAssertEqual(config.activeProfile, "coding")
        XCTAssertEqual(config.drafter, "dflash2")
        XCTAssertEqual(config.temp, 0.0)
        XCTAssertEqual(config.reasoningEffort, "off")

        config.model = ModelCatalog.nano24.repoId
        config.preset = "12gb"
        config.drafter = "mtp_rtr2"
        config.temp = 0.7
        let fox = try XCTUnwrap(config.captureProfile(name: "Mr Fox!!"))
        XCTAssertEqual(fox.id, "mr-fox")
        XCTAssertEqual(fox.preset, "12gb")
        config.upsertProfile(fox)
        config.applyProfile(fox)
        XCTAssertEqual(config.activeProfile, "mr-fox")

        let data = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(AppConfig.self, from: data)
        XCTAssertEqual(decoded, config)
        XCTAssertEqual(decoded.applyProfileURL(id: "mr-fox").absoluteString, "http://127.0.0.1:5267/v1/profiles/mr-fox/apply")

        var mutable = decoded
        mutable.deleteProfile(id: "mr-fox")
        XCTAssertNil(mutable.activeProfile)
        XCTAssertNil(mutable.findProfile("mr-fox"))
    }

    func testLegacyConfigPreservesServerSettingsAndDropsRetiredKey() throws {
        for value in [true, false] {
            let json = """
            {"ui": \(value), "port": 8123, "model_id": "local", "onboarding_completed": true}
            """
            let config = try JSONDecoder().decode(AppConfig.self, from: Data(json.utf8))
            XCTAssertEqual(config, AppConfig(onboardingCompleted: true, modelId: "local", port: 8123))
            XCTAssertEqual(config.buildServeArguments(), [
                "serve", AppConfig.defaultModel, "--host", "127.0.0.1", "--port", "8123",
                "--context", "262144", "--global-kv", "q8_0", "--reasoning-effort", "medium",
                "--model-id", "local",
            ])
            let data = try JSONEncoder().encode(config)
            let saved = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
            XCTAssertNil(saved["ui"])
        }
    }

    func testDefensiveDecodingMissingAndExtraKeys() throws {
        let partialJSON = """
        {
          "port": 8123,
          "future_unknown_field": "ignored"
        }
        """
        let decoded = try JSONDecoder().decode(AppConfig.self, from: Data(partialJSON.utf8))
        XCTAssertEqual(decoded.schemaVersion, 1)
        XCTAssertEqual(decoded.port, 8123)
        XCTAssertEqual(decoded.host, "127.0.0.1")
        XCTAssertEqual(decoded.context, 262_144)
        XCTAssertEqual(decoded.globalKv, "q8_0")
        XCTAssertNil(decoded.promptCacheDir)
        XCTAssertFalse(decoded.swiftOverlay)
        XCTAssertEqual(decoded.gpuExpertCacheMb, 0)
        XCTAssertNil(decoded.drafter)
        XCTAssertEqual(decoded.capacity, 100)
        XCTAssertFalse(decoded.autoStartServer)

        XCTAssertEqual(AppConfig.normalizedCapacity(5), 20)
        XCTAssertEqual(AppConfig.normalizedCapacity(24), 20)
        XCTAssertEqual(AppConfig.normalizedCapacity(26), 30)
        XCTAssertEqual(AppConfig.normalizedCapacity(70), 70)
        XCTAssertEqual(AppConfig.normalizedCapacity(150), 100)

        let outOfRangeJSON = #"{"capacity": 13, "gpu_expert_cache_mb": -512, "preset": "auto", "cache_gb": -3.5}"#
        let snapped = try JSONDecoder().decode(AppConfig.self, from: Data(outOfRangeJSON.utf8))
        XCTAssertEqual(snapped.capacity, 20)
        XCTAssertEqual(snapped.gpuExpertCacheMb, 0)
        XCTAssertNil(snapped.preset)
        XCTAssertNil(snapped.cacheGb)
    }

    func testMissingAndCorruptConfigFilesFallbackSafely() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lamq6-corrupt-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let configURL = tempDir.appendingPathComponent("config.json")
        let store = ConfigStore(fileURL: configURL)
        XCTAssertEqual(store.load(), AppConfig())

        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try Data("{not valid json".utf8).write(to: configURL)
        XCTAssertEqual(store.load(), AppConfig())
    }

    func testBuildServeArgumentsOmitsPromptCacheWhenNil() {
        var config = AppConfig()
        let argsWithoutCache = config.buildServeArguments()
        XCTAssertFalse(argsWithoutCache.contains("--prompt-cache-dir"))
        XCTAssertFalse(argsWithoutCache.contains("--swift"))
        XCTAssertFalse(argsWithoutCache.contains("--gpu-expert-cache-mb"))
        XCTAssertFalse(argsWithoutCache.contains("--drafter"))
        XCTAssertFalse(argsWithoutCache.contains("--capacity"))
        XCTAssertTrue(argsWithoutCache.contains("q8_0"))
        XCTAssertEqual(config.effectiveServedModelId, "Qwen4-35B-A3B-LookAtMyQuant-14.0GB")

        config.promptCacheDir = "/Volumes/SampleSSD/cache"
        config.promptCacheGb = 25.0
        config.fullTable = true
        config.swiftOverlay = true
        config.capacity = 40
        config.routerMode = "balanced"
        config.gpuExpertCacheMb = 4096
        config.drafter = "dflash2"
        let argsWithCache = config.buildServeArguments()
        XCTAssertTrue(argsWithCache.contains("--prompt-cache-dir"))
        XCTAssertTrue(argsWithCache.contains("/Volumes/SampleSSD/cache"))
        XCTAssertTrue(argsWithCache.contains("--full-table"))
        XCTAssertTrue(argsWithCache.contains("--swift"))
        XCTAssertTrue(argsWithCache.contains("--capacity"))
        XCTAssertTrue(argsWithCache.contains("40"))
        XCTAssertTrue(argsWithCache.contains("--router-mode"))
        XCTAssertTrue(argsWithCache.contains("--gpu-expert-cache-mb"))
        XCTAssertTrue(argsWithCache.contains("4096"))
        XCTAssertTrue(argsWithCache.contains("--drafter"))
        XCTAssertTrue(argsWithCache.contains("dflash2"))
        XCTAssertEqual(config.effectiveServedModelId, "Swift-Qwen4-35B-A3B-LookAtMyQuant-14.0GB")

        config.modelId = "custom-id"
        XCTAssertEqual(config.effectiveServedModelId, "custom-id")

        config.modelId = nil
        config.model = ModelCatalog.tier3_5.repoId
        XCTAssertEqual(config.effectiveServedModelId, "Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB")
    }

    func testBuildServeArgumentsForMistral5NanoOmitsQwen4OnlyFlags() throws {
        var config = AppConfig()
        config.model = ModelCatalog.nano24.repoId
        config.modelId = "nano-24"
        config.context = 131_072
        config.globalKv = "q4_0"
        config.reasoningEffort = "high"
        config.routerMode = "balanced"
        config.gpuExpertCacheMb = 4096
        config.fullTable = true
        config.swiftOverlay = true
        config.drafter = "mtp_rtr2"
        config.capacity = 80
        config.temp = 0.2
        config.topP = 0.9
        config.topK = 40
        config.promptCacheDir = "/Volumes/SampleSSD/cache"
        config.promptCacheGb = 25.0

        // Auto preset (nil) omits --preset and --cache-gb as well as all Qwen4-only flags
        let argsAuto = config.buildServeArguments()
        XCTAssertTrue(config.isMistral5Model)
        XCTAssertEqual(argsAuto[0], "serve")
        XCTAssertEqual(argsAuto[1], ModelCatalog.nano24.repoId)
        for forbidden in ["--global-kv", "--full-table", "--swift", "--router-mode", "--gpu-expert-cache-mb", "--preset", "--cache-gb"] {
            XCTAssertFalse(argsAuto.contains(forbidden), "Unexpected Qwen4/auto flag \(forbidden) in \(argsAuto)")
        }
        XCTAssertTrue(argsAuto.contains("--model-id"))
        XCTAssertTrue(argsAuto.contains("nano-24"))
        XCTAssertTrue(argsAuto.contains("--context"))
        XCTAssertTrue(argsAuto.contains("131072"))
        XCTAssertTrue(argsAuto.contains("--reasoning-effort"))
        XCTAssertTrue(argsAuto.contains("high"))
        XCTAssertTrue(argsAuto.contains("--drafter"))
        XCTAssertTrue(argsAuto.contains("mtp_rtr2"))
        XCTAssertTrue(argsAuto.contains("--capacity"))
        XCTAssertTrue(argsAuto.contains("80"))
        XCTAssertTrue(argsAuto.contains("--prompt-cache-dir"))

        // Effective served model ID never prepends Swift- for Mistral 5 Nano
        config.modelId = nil
        XCTAssertEqual(config.effectiveServedModelId, "Mistral-5-Nano-LookAtMyQuant-24GB")

        // Explicit preset, cacheGb, and drafter="none" -> --no-mtp
        config.preset = "24gb_mac"
        config.cacheGb = 11.5
        config.drafter = "none"
        config.promptCacheDir = nil
        let argsExplicit = config.buildServeArguments()
        XCTAssertTrue(argsExplicit.contains("--preset"))
        XCTAssertTrue(argsExplicit.contains("24gb_mac"))
        XCTAssertTrue(argsExplicit.contains("--cache-gb"))
        XCTAssertTrue(argsExplicit.contains("11.5"))
        XCTAssertTrue(argsExplicit.contains("--no-mtp"))
        XCTAssertFalse(argsExplicit.contains("--drafter"))
        XCTAssertFalse(argsExplicit.contains("--prompt-cache-dir"))

        // Local directory with Mistral 5 Nano manifest.json also omits Qwen4-only flags
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lamq6-nano-local-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try Data(#"{"format":"mistral5-nano-lamq-v1"}"#.utf8)
            .write(to: tempDir.appendingPathComponent("manifest.json"))

        var localCfg = AppConfig()
        localCfg.model = tempDir.path
        localCfg.fullTable = true
        localCfg.swiftOverlay = true
        localCfg.routerMode = "fast"
        localCfg.gpuExpertCacheMb = 2048
        let localArgs = localCfg.buildServeArguments()
        XCTAssertTrue(localCfg.isMistral5Model)
        for forbidden in ["--global-kv", "--full-table", "--swift", "--router-mode", "--gpu-expert-cache-mb"] {
            XCTAssertFalse(localArgs.contains(forbidden))
        }
    }
}
