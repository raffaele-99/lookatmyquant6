import AnvilCore
import Foundation
import Testing

@Suite("AnvilPaths and AnvilConfiguration")
struct AnvilConfigurationTests {
    @Test("Paths honor environment overrides and rotate oversized logs")
    func pathsAndLogRotation() throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-paths-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let fakeHome = tempRoot.appendingPathComponent("home", isDirectory: true)
        let defaultCfg = AnvilPaths.configFileURL(home: fakeHome, environment: [:])
        #expect(defaultCfg.path == fakeHome.appendingPathComponent("Library/Application Support/Anvil/config.json").path)

        let defaultLog = AnvilPaths.serverLogURL(home: fakeHome, environment: [:])
        #expect(defaultLog.path == fakeHome.appendingPathComponent("Library/Logs/Anvil/server.log").path)

        let defaultPlist = AnvilPaths.launchAgentPlistURL(home: fakeHome, environment: [:])
        #expect(defaultPlist.path == fakeHome.appendingPathComponent("Library/LaunchAgents/com.anvil.server.plist").path)

        let customEnv: [String: String] = [
            "ANVIL_CONFIG_PATH": "~/custom/my-config.json",
            "ANVIL_LOG_DIR": "~/custom/logs",
            "ANVIL_LAUNCH_AGENTS_DIR": "~/custom/agents",
        ]
        #expect(AnvilPaths.configFileURL(home: fakeHome, environment: customEnv).path == fakeHome.appendingPathComponent("custom/my-config.json").path)
        #expect(AnvilPaths.serverLogURL(home: fakeHome, environment: customEnv).path == fakeHome.appendingPathComponent("custom/logs/server.log").path)
        #expect(AnvilPaths.launchAgentPlistURL(home: fakeHome, environment: customEnv).path == fakeHome.appendingPathComponent("custom/agents/com.anvil.server.plist").path)

        let dirEnv = ["ANVIL_CONFIG_DIR": "~/dir-override"]
        #expect(AnvilPaths.configFileURL(home: fakeHome, environment: dirEnv).path == fakeHome.appendingPathComponent("dir-override/config.json").path)

        // Log rotation behavior
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        let logURL = tempRoot.appendingPathComponent("server.log")
        try Data(repeating: 0x41, count: 128).write(to: logURL)
        #expect(!AnvilPaths.rotateLogIfNeeded(logURL: logURL, maxBytes: 256))
        #expect(AnvilPaths.rotateLogIfNeeded(logURL: logURL, maxBytes: 64))
        #expect(!FileManager.default.fileExists(atPath: logURL.path))
        #expect(FileManager.default.fileExists(atPath: logURL.appendingPathExtension("1").path))
    }

    @Test("Defaults never enable internal disk prompt cache or auto-start")
    func defaultsAreSafe() {
        let config = AnvilConfiguration()
        #expect(config.schemaVersion == 1)
        #expect(!config.onboardingCompleted)
        #expect(config.model == "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB")
        #expect(AnvilConfiguration(model: "").effectiveServedModelId == "Qwen4-35B-A3B-LookAtMyQuant-11.8GB")
        #expect(config.modelId == nil)
        #expect(config.host == "127.0.0.1")
        #expect(config.port == 5267)
        #expect(config.apiBaseURLString == "http://127.0.0.1:5267/v1")
        #expect(config.modelsURL.absoluteString == "http://127.0.0.1:5267/v1/models")
        #expect(config.context == 262_144)
        #expect(config.globalKv == "q8_0")
        #expect(config.reasoningEffort == "medium")
        #expect(config.routerMode == nil)
        #expect(config.gpuExpertCacheMb == 0)
        #expect(config.drafter == nil)
        #expect(!config.fullTable)
        #expect(!config.swiftOverlay)
        #expect(config.preset == nil)
        #expect(config.cacheGb == nil)
        #expect(config.anePrefill == nil)
        #expect(config.globalSparseK == nil)
        #expect(config.capacity == 100)
        #expect(config.hfHome == nil)
        #expect(config.promptCacheDir == nil)
        #expect(abs(config.promptCacheGb - 20.0) < 0.001)
        #expect(!config.requireExternalVolume)
        #expect(!config.startOnLogin)
        #expect(!config.autoStartServer)
        #expect(!config.keepRunningInBackground)
        #expect(config.anvilBin == nil)
        #expect(config.activeProfile == nil)
        #expect(config.profiles == ServerProfile.defaultProfiles())
        #expect(config.profiles.map(\.model) == [config.model, config.model])
    }

    @Test("Atomic JSON round-trip emits exact snake_case keys and explicit nulls")
    func roundTripAndSnakeCaseSchema() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-config-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let configURL = tempDir.appendingPathComponent("config.json")
        let store = ConfigurationStore(fileURL: configURL)

        var original = AnvilConfiguration()
        original.onboardingCompleted = true
        original.model = ModelCatalog.glimmerTCQ4.repoId
        original.gpuExpertCacheMb = 4096
        original.drafter = "dflash2"
        original.swiftOverlay = false
        original.preset = "24gb_mac"
        original.cacheGb = 11.5
        original.anePrefill = "on"
        original.globalSparseK = 4096
        original.capacity = 60
        original.port = 9090
        original.globalKv = "q4_0"
        original.reasoningEffort = "high"
        original.hfHome = "/Volumes/SampleSSD/Anvil/huggingface"
        original.promptCacheDir = "/Volumes/SampleSSD/Anvil/prompt-cache"
        original.promptCacheGb = 35.0
        original.requireExternalVolume = true
        original.keepRunningInBackground = true
        original.temp = 0.7
        original.topP = 0.9
        original.topK = 40

        try await store.save(original)
        #expect(await store.exists())
        #expect(await store.modificationDate() != nil)
        let loaded = try await store.loadStrict()
        #expect(loaded == original)

        let rawData = try Data(contentsOf: configURL)
        let rawObject = try #require(JSONSerialization.jsonObject(with: rawData) as? [String: Any])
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
            "ane_prefill",
            "global_sparse_k",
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
            "anvil_bin",
            "active_profile",
            "profiles",
        ]
        #expect(Set(rawObject.keys) == expectedKeys)
        #expect(rawObject["model_id"] is NSNull)
        #expect(rawObject["anvil_bin"] is NSNull)
        #expect(rawObject["active_profile"] is NSNull)
        #expect(rawObject["ane_prefill"] as? String == "on")
        #expect(rawObject["global_sparse_k"] as? Int == 4096)
    }

    @Test("Defensive decoding handles missing keys, unknown keys, and corrupt files")
    func defensiveDecodingAndCorruptFallback() async throws {
        let partialJSON = #"{"port": 8123, "capacity": 13, "gpu_expert_cache_mb": -512, "preset": "auto", "cache_gb": -2.0, "global_sparse_k": -1, "ane_prefill": "invalid", "future_field": true}"#
        let decoded = try JSONDecoder().decode(AnvilConfiguration.self, from: Data(partialJSON.utf8))
        #expect(decoded.port == 8123)
        #expect(decoded.capacity == 20)
        #expect(decoded.gpuExpertCacheMb == 0)
        #expect(decoded.preset == nil)
        #expect(decoded.cacheGb == nil)
        #expect(decoded.globalSparseK == nil)
        #expect(decoded.anePrefill == nil)
        #expect(decoded.promptCacheDir == nil)

        #expect(AnvilConfiguration.normalizedCapacity(5) == 20)
        #expect(AnvilConfiguration.normalizedCapacity(24) == 20)
        #expect(AnvilConfiguration.normalizedCapacity(26) == 30)
        #expect(AnvilConfiguration.normalizedCapacity(150) == 100)

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-corrupt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let configURL = tempDir.appendingPathComponent("config.json")
        let store = ConfigurationStore(fileURL: configURL)
        #expect(await store.load() == AnvilConfiguration())

        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        try Data("{corrupt".utf8).write(to: configURL)
        #expect(await store.load() == AnvilConfiguration())
    }

    @Test("ServerProfile round-trip, apply, capture, and deletion work across all 3 families")
    func profilesApplyAndCapture() throws {
        var config = AnvilConfiguration()
        #expect(config.profiles.map(\.id) == ["chat", "coding"])

        let coding = try #require(config.findProfile("Coding"))
        config.applyProfile(coding)
        #expect(config.activeProfile == "coding")
        #expect(config.drafter == "dflash2")
        #expect(config.reasoningEffort == "off")

        config.model = ModelCatalog.glimmerTCQ4.repoId
        config.globalKv = "q4_0"
        config.anePrefill = "on"
        config.globalSparseK = 0
        config.drafter = "dflash2"
        config.temp = 0.6

        let glimmerProfile = try #require(config.captureProfile(name: "Glimmer Dense!!"))
        #expect(glimmerProfile.id == "glimmer-dense")
        #expect(glimmerProfile.anePrefill == "on")
        #expect(glimmerProfile.globalSparseK == 0)
        #expect(glimmerProfile.summaryText.contains("ANE on"))

        config.upsertProfile(glimmerProfile)
        config.applyProfile(glimmerProfile)
        #expect(config.activeProfile == "glimmer-dense")

        let data = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(AnvilConfiguration.self, from: data)
        #expect(decoded == config)
        #expect(decoded.applyProfileURL(id: "glimmer-dense").absoluteString == "http://127.0.0.1:5267/v1/profiles/glimmer-dense/apply")

        var mutable = decoded
        mutable.deleteProfile(id: "glimmer-dense")
        #expect(mutable.activeProfile == nil)
        #expect(mutable.findProfile("glimmer-dense") == nil)
    }

    @Test("buildServeArguments generates exact family-specific flags for Qwen4, Mistral 5 Nano, and Glimmer")
    func buildServeArgumentsAcrossFamilies() {
        // 1. Qwen4
        var qwen = AnvilConfiguration()
        qwen.routerMode = "balanced"
        qwen.gpuExpertCacheMb = 4096
        qwen.fullTable = true
        qwen.swiftOverlay = true
        qwen.drafter = "dflash2"
        qwen.capacity = 70
        let qwenArgs = qwen.buildServeArguments()
        #expect(qwenArgs.contains("--global-kv"))
        #expect(qwenArgs.contains("--router-mode"))
        #expect(qwenArgs.contains("--gpu-expert-cache-mb"))
        #expect(qwenArgs.contains("--full-table"))
        #expect(qwenArgs.contains("--swift"))
        #expect(qwenArgs.contains("--drafter"))
        #expect(qwenArgs.contains("dflash2"))
        #expect(qwenArgs.contains("--capacity"))
        #expect(qwenArgs.contains("70"))
        #expect(!qwenArgs.contains("--prompt-cache-dir"))
        #expect(qwen.effectiveServedModelId == "Swift-Qwen4-35B-A3B-LookAtMyQuant-11.8GB")

        // 2. Mistral 5 Nano
        var nano = AnvilConfiguration()
        nano.model = ModelCatalog.nano24.repoId
        nano.preset = "24gb_mac"
        nano.cacheGb = 11.5
        nano.routerMode = "balanced"
        nano.gpuExpertCacheMb = 2048
        nano.fullTable = true
        nano.swiftOverlay = true
        nano.drafter = "none"
        let nanoArgs = nano.buildServeArguments()
        #expect(nano.isMistral5Model)
        for forbidden in ["--global-kv", "--router-mode", "--gpu-expert-cache-mb", "--full-table", "--swift", "--ane-prefill", "--global-sparse-k"] {
            #expect(!nanoArgs.contains(forbidden))
        }
        #expect(nanoArgs.contains("--preset"))
        #expect(nanoArgs.contains("24gb_mac"))
        #expect(nanoArgs.contains("--cache-gb"))
        #expect(nanoArgs.contains("11.5"))
        #expect(nanoArgs.contains("--no-mtp"))
        #expect(nano.effectiveServedModelId == "Mistral-5-Nano-LookAtMyQuant-24GB")

        // 3. Muse Glimmer 1.5
        var glimmer = AnvilConfiguration()
        glimmer.model = ModelCatalog.glimmerTCQ4.repoId
        glimmer.globalKv = "q4_0"
        glimmer.routerMode = "balanced"
        glimmer.gpuExpertCacheMb = 4096
        glimmer.fullTable = true
        glimmer.swiftOverlay = true
        glimmer.preset = "24gb_mac"
        glimmer.cacheGb = 8.0
        glimmer.drafter = "dflash2"
        glimmer.anePrefill = "on"
        glimmer.globalSparseK = 0
        glimmer.promptCacheDir = "/Volumes/SampleSSD/Anvil/prompt-cache"
        let glimmerArgs = glimmer.buildServeArguments()
        #expect(glimmer.isGlimmerModel)
        for forbidden in ["--router-mode", "--gpu-expert-cache-mb", "--full-table", "--swift", "--preset", "--cache-gb", "--drafter"] {
            #expect(!glimmerArgs.contains(forbidden))
        }
        #expect(glimmerArgs.contains("--global-kv"))
        #expect(glimmerArgs.contains("q4_0"))
        #expect(glimmerArgs.contains("--dflash2"))
        #expect(glimmerArgs.contains("--ane-prefill"))
        #expect(glimmerArgs.contains("on"))
        #expect(glimmerArgs.contains("--global-sparse-k"))
        #expect(glimmerArgs.contains("0"))
        #expect(glimmerArgs.contains("--prompt-cache-dir"))
        #expect(glimmer.effectiveServedModelId == "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit")

        // Glimmer with drafter == "none" -> --no-mtp
        glimmer.drafter = "none"
        let glimmerNoMtp = glimmer.buildServeArguments()
        #expect(glimmerNoMtp.contains("--no-mtp"))
        #expect(!glimmerNoMtp.contains("--dflash2"))
    }
}
