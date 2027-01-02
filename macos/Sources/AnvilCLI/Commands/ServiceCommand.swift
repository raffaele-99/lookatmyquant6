import AnvilCore
import Darwin
import Foundation

/// Implements `anvil service [install|uninstall|start|stop|restart|run|status|config|logs|cache-clean|profile|capacity|tailscale|hardware]`.
enum ServiceCommand {
    static func run(args: [String]) async throws {
        guard let subcommand = args.first else {
            printHelp()
            return
        }
        if subcommand == "--help" || subcommand == "-h" || subcommand == "help" {
            printHelp()
            return
        }

        let rest = Array(args.dropFirst())
        switch subcommand {
        case "install":
            try await handleInstall(args: rest)
        case "uninstall":
            try await handleUninstall()
        case "start":
            try await handleStart(args: rest)
        case "stop":
            try await handleStop()
        case "restart":
            try await handleRestart(args: rest)
        case "run":
            try await handleRun(args: rest)
        case "status":
            try await StatusCommand.run(args: rest)
        case "config":
            try await handleConfig(args: rest)
        case "logs":
            try await handleLogs(args: rest)
        case "cache-clean":
            try await handleCacheClean(args: rest)
        case "profile":
            try await handleProfile(args: rest)
        case "capacity":
            try await handleCapacity(args: rest)
        case "tailscale":
            try await handleTailscale(args: rest)
        case "hardware":
            try handleHardware(args: rest)
        default:
            throw CLIError.usage("Unknown service action '\(subcommand)'. Run 'anvil service --help'.")
        }
    }

    // MARK: - LaunchAgent Lifecycle

    private static func handleInstall(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("start"),
            OptionSpec("config", takesValue: true),
            OptionSpec("anvil-bin", takesValue: true),
        ])
        let configURL = resolveConfigURL(parsed.string("config"))
        let store = ConfigurationStore(fileURL: configURL)
        let config = await store.load()
        if !(await store.exists()) {
            try await store.save(config)
        }

        let binaryPath = resolveAnvilExecutable(explicit: parsed.string("anvil-bin") ?? config.anvilBin)
        let manager = LaunchAgentManager()
        try await manager.install(
            configuration: config,
            anvilExecutablePath: binaryPath,
            configURL: configURL,
            logURL: AnvilPaths.serverLogURL(),
            startImmediately: parsed.hasFlag("start")
        )
        let label = await manager.label
        let plistPath = await manager.plistURL.path
        print("Installed LaunchAgent \(label) at \(plistPath)")
        print("Executable: \(binaryPath)")
    }

    private static func handleUninstall() async throws {
        let manager = LaunchAgentManager()
        try await manager.uninstall()
        let label = await manager.label
        print("Uninstalled LaunchAgent \(label).")
    }

    private static func handleStart(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("config", takesValue: true),
        ])
        let configURL = resolveConfigURL(parsed.string("config"))
        let store = ConfigurationStore(fileURL: configURL)
        let config = await store.load()
        try enforceStorageGuard(config)

        let manager = LaunchAgentManager()
        let status = await manager.status()
        if !status.loaded {
            if !status.plistExists {
                let binaryPath = resolveAnvilExecutable(explicit: config.anvilBin)
                try await manager.install(
                    configuration: config,
                    anvilExecutablePath: binaryPath,
                    configURL: configURL,
                    startImmediately: true
                )
            } else {
                try await manager.bootstrap()
                try await manager.kickstart(killExisting: false)
            }
        } else {
            try await manager.kickstart(killExisting: false)
        }
        let label = await manager.label
        print("Started \(label).")
    }

    private static func handleStop() async throws {
        let manager = LaunchAgentManager()
        let status = await manager.status()
        let label = await manager.label
        if status.loaded {
            try await manager.bootout()
            print("Stopped \(label).")
        } else {
            print("\(label) is not loaded.")
        }
    }

    private static func handleRestart(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("config", takesValue: true),
        ])
        let configURL = resolveConfigURL(parsed.string("config"))
        let store = ConfigurationStore(fileURL: configURL)
        let config = await store.load()
        try enforceStorageGuard(config)

        let manager = LaunchAgentManager()
        let status = await manager.status()
        if status.loaded {
            try await manager.kickstart(killExisting: true)
        } else {
            let binaryPath = resolveAnvilExecutable(explicit: config.anvilBin)
            try await manager.install(
                configuration: config,
                anvilExecutablePath: binaryPath,
                configURL: configURL,
                startImmediately: true
            )
        }
        let label = await manager.label
        print("Restarted \(label).")
    }

    /// Invoked by launchd via `anvil service run --config <path>`.
    private static func handleRun(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("config", takesValue: true),
            OptionSpec("api-key", takesValue: true),
        ])
        let configURL = resolveConfigURL(parsed.string("config"))
        let store = ConfigurationStore(fileURL: configURL)
        let config = await store.load()

        _ = AnvilPaths.rotateLogIfNeeded()

        let apiKey = parsed.string("api-key")
            ?? ProcessInfo.processInfo.environment["ANVIL_API_KEY"]

        try await ServeCommand.runServer(
            configuration: config,
            configurationStore: store,
            apiKey: apiKey
        )
    }

    // MARK: - Config Management

    private static func handleConfig(args: [String]) async throws {
        let action = args.first ?? "show"
        let rest = Array(args.dropFirst())
        let store = ConfigurationStore()

        switch action {
        case "path":
            print(await store.fileURL.path)
        case "show":
            let config = await store.load()
            try printJSON(config)
        case "reset":
            let defaults = AnvilConfiguration()
            try await store.save(defaults)
            let path = await store.fileURL.path
            print("Reset configuration at \(path)")
        case "set":
            guard rest.count >= 2 else {
                throw CLIError.usage("Usage: anvil service config set <key> <value>")
            }
            let key = rest[0]
            let rawValue = rest[1]
            var config = await store.load()
            try applyConfigKeyValue(&config, key: key, value: rawValue)
            try await store.save(config)
            print("Updated \(key) = \(rawValue)")
        default:
            throw CLIError.usage("Unknown config action '\(action)'. Use show, set, path, or reset.")
        }
    }

    private static func applyConfigKeyValue(_ config: inout AnvilConfiguration, key: String, value: String) throws {
        let isNull = value.lowercased() == "null" || value.lowercased() == "none"
        switch key {
        case "model":
            config.model = value
        case "model_id":
            config.modelId = isNull ? nil : value
        case "host":
            config.host = value
        case "port":
            guard let port = Int(value), (1...65535).contains(port) else {
                throw CLIError.usage("Invalid port '\(value)'.")
            }
            config.port = port
        case "context":
            guard let ctx = Int(value), ctx > 0 else {
                throw CLIError.usage("Invalid context '\(value)'.")
            }
            config.context = ctx
        case "global_kv":
            config.globalKv = value
        case "reasoning_effort":
            config.reasoningEffort = value
        case "drafter":
            config.drafter = isNull ? nil : value
        case "ane_prefill":
            config.anePrefill = isNull ? nil : value
        case "global_sparse_k":
            if isNull {
                config.globalSparseK = nil
            } else if let k = Int(value), k >= 0 {
                config.globalSparseK = k
            } else {
                throw CLIError.usage("Invalid global_sparse_k '\(value)'.")
            }
        case "capacity":
            guard let cap = Int(value) else {
                throw CLIError.usage("Invalid capacity '\(value)'.")
            }
            config.capacity = AnvilConfiguration.normalizedCapacity(cap)
        case "hf_home":
            config.hfHome = isNull ? nil : AnvilPaths.expandPath(value)
        case "prompt_cache_dir":
            config.promptCacheDir = isNull ? nil : AnvilPaths.expandPath(value)
        case "prompt_cache_gb":
            guard let gb = Double(value), gb > 0 else {
                throw CLIError.usage("Invalid prompt_cache_gb '\(value)'.")
            }
            config.promptCacheGb = gb
        case "require_external_volume":
            config.requireExternalVolume = parseBool(value)
        case "start_on_login":
            config.startOnLogin = parseBool(value)
        case "auto_start_server":
            config.autoStartServer = parseBool(value)
        case "keep_running_in_background":
            config.keepRunningInBackground = parseBool(value)
        case "preset":
            config.preset = isNull ? nil : value
        case "router_mode":
            config.routerMode = isNull ? nil : value
        case "swift_overlay":
            config.swiftOverlay = parseBool(value)
        case "full_table":
            config.fullTable = parseBool(value)
        default:
            throw CLIError.usage("Unknown configuration key '\(key)'.")
        }
    }

    // MARK: - Logs

    private static func handleLogs(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("lines", short: "n", takesValue: true),
            OptionSpec("follow", short: "f"),
        ])
        let lineLimit = try parsed.int("lines") ?? 100
        let follow = parsed.hasFlag("follow")
        let logURL = AnvilPaths.serverLogURL()
        let tailer = LogTailer(fileURL: logURL, maxLines: max(1, lineLimit))

        let initial = await tailer.readTail()
        for entry in initial {
            print(entry.rawLine)
        }

        guard follow else { return }

        var lastLineCount = initial.count
        var lastRawLine = initial.last?.rawLine

        let followTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                let entries = await tailer.readTail()
                if entries.count > lastLineCount {
                    for entry in entries.dropFirst(lastLineCount) {
                        print(entry.rawLine)
                    }
                    lastLineCount = entries.count
                    lastRawLine = entries.last?.rawLine
                } else if let latest = entries.last?.rawLine, latest != lastRawLine {
                    print(latest)
                    lastLineCount = entries.count
                    lastRawLine = latest
                }
            }
        }

        _ = await SignalWaiter.waitForTerminationSignal()
        followTask.cancel()
        await followTask.value
    }

    // MARK: - Cache Clean

    private static func handleCacheClean(args: [String]) async throws {
        let parsed = try ArgumentParser.parse(args, options: [
            OptionSpec("config", takesValue: true),
            OptionSpec("api-key", takesValue: true),
        ])
        let store = ConfigurationStore(fileURL: resolveConfigURL(parsed.string("config")))
        let config = await store.load()
        let apiKey = parsed.string("api-key") ?? ProcessInfo.processInfo.environment["ANVIL_API_KEY"]
        let client = ServerClient(timeout: 5.0, apiKey: apiKey)

        if let response = try? await client.clearPromptCache(on: config) {
            print("Cleared \(AnvilFormatting.bytes(response.clearedBytes)) across \(response.removedFiles) files (live server).")
            return
        }

        guard let cacheDir = config.promptCacheDir, !cacheDir.isEmpty else {
            print("Disk prompt cache is disabled; nothing to clean.")
            return
        }
        let offline = try VolumeInspector.clearPromptCacheDirectory(at: cacheDir)
        print("Cleared \(AnvilFormatting.bytes(offline.clearedBytes)) across \(offline.removedFiles) files (offline).")
    }

    // MARK: - Profiles

    private static func handleProfile(args: [String]) async throws {
        let action = args.first ?? "list"
        let rest = Array(args.dropFirst())
        let store = ConfigurationStore()
        var config = await store.load()

        switch action {
        case "list":
            for profile in config.profiles {
                let marker = (config.activeProfile == profile.id) ? "*" : " "
                print("\(marker) \(profile.id)  (\(profile.name)) — \(profile.summaryText)")
            }
        case "show":
            guard let id = rest.first, let profile = config.findProfile(id) else {
                throw CLIError.runtime("Profile not found.")
            }
            try printJSON(profile)
        case "save":
            guard let name = rest.first, let captured = config.captureProfile(name: name) else {
                throw CLIError.usage("Usage: anvil service profile save <name>")
            }
            config.upsertProfile(captured)
            try await store.save(config)
            print("Saved profile '\(captured.id)' (\(captured.name)).")
        case "apply":
            guard let id = rest.first, let profile = config.findProfile(id) else {
                throw CLIError.runtime("Profile not found.")
            }
            config.applyProfile(profile)
            try await store.save(config)
            let client = ServerClient(timeout: 5.0, apiKey: ProcessInfo.processInfo.environment["ANVIL_API_KEY"])
            if (try? await client.applyProfile(id: profile.id, on: config)) != nil {
                print("Applied profile '\(profile.id)' on running server.")
            } else {
                print("Applied profile '\(profile.id)' in configuration (server offline).")
            }
        case "delete":
            guard let id = rest.first else {
                throw CLIError.usage("Usage: anvil service profile delete <id>")
            }
            config.deleteProfile(id: id)
            try await store.save(config)
            print("Deleted profile '\(ServerProfile.normalizeId(id))'.")
        default:
            throw CLIError.usage("Unknown profile action '\(action)'. Use list, show, save, apply, or delete.")
        }
    }

    // MARK: - Capacity

    private static func handleCapacity(args: [String]) async throws {
        let store = ConfigurationStore()
        var config = await store.load()
        let client = ServerClient(timeout: 3.0, apiKey: ProcessInfo.processInfo.environment["ANVIL_API_KEY"])

        guard let valueArg = args.first, valueArg != "get" else {
            if let status = try? await client.fetchStatus(from: config), let liveCap = status.capacity {
                print("\(liveCap)% (live)")
            } else {
                print("\(config.capacity)% (configured)")
            }
            return
        }

        guard let requested = Int(valueArg) else {
            throw CLIError.usage("Usage: anvil service capacity [20..100]")
        }
        let normalized = AnvilConfiguration.normalizedCapacity(requested)
        config.capacity = normalized
        try await store.save(config)

        if let response = try? await client.setCapacity(normalized, on: config) {
            print("Capacity updated to \(response.capacity)% (live + saved).")
        } else {
            print("Capacity saved as \(normalized)% (server offline).")
        }
    }

    // MARK: - Tailscale

    private static func handleTailscale(args: [String]) async throws {
        let action = args.first ?? "status"
        let store = ConfigurationStore()
        let config = await store.load()

        switch action {
        case "status":
            let state = await TailscaleService.queryState(targetPort: config.port)
            if !state.installed {
                print("Tailscale: not installed")
            } else if !state.running {
                print("Tailscale: installed, daemon stopped")
            } else if state.isServing, let url = state.serveURL {
                print("Tailscale: serving \(url) -> 127.0.0.1:\(config.port)")
            } else {
                print("Tailscale: connected (\(state.nodeDNSName ?? "unknown")), not serving port \(config.port)")
            }
        case "on":
            let (state, error) = await TailscaleService.setServe(enabled: true, localPort: config.port)
            if let error {
                throw CLIError.runtime(error)
            }
            print("Tailscale Serve enabled: \(state.serveURL ?? "active")")
        case "off":
            let (_, error) = await TailscaleService.setServe(enabled: false, localPort: config.port)
            if let error {
                throw CLIError.runtime(error)
            }
            print("Tailscale Serve disabled for port \(config.port).")
        default:
            throw CLIError.usage("Usage: anvil service tailscale [status|on|off]")
        }
    }

    // MARK: - Hardware

    private static func handleHardware(args: [String]) throws {
        let emitJSON = args.contains("--json")
        let hardware = HardwareProfile.current()
        let qwen4Rec = ModelCatalog.recommend(for: hardware)
        let mistralRec = ModelCatalog.recommendMistral5(for: hardware)
        let glimmerRec = ModelCatalog.recommendGlimmer(for: hardware)

        if emitJSON {
            struct HardwareReport: Encodable {
                let chipName: String
                let modelIdentifier: String
                let cpuCoreCount: Int
                let memoryBytes: UInt64
                let memoryGb: Int
                let recommendedQwen4: String
                let recommendedMistral5: String
                let recommendedGlimmer: String

                enum CodingKeys: String, CodingKey {
                    case chipName = "chip_name"
                    case modelIdentifier = "model_identifier"
                    case cpuCoreCount = "cpu_core_count"
                    case memoryBytes = "memory_bytes"
                    case memoryGb = "memory_gb"
                    case recommendedQwen4 = "recommended_qwen4"
                    case recommendedMistral5 = "recommended_mistral5"
                    case recommendedGlimmer = "recommended_glimmer"
                }
            }
            try printJSON(
                HardwareReport(
                    chipName: hardware.chipName,
                    modelIdentifier: hardware.modelIdentifier,
                    cpuCoreCount: hardware.cpuCoreCount,
                    memoryBytes: hardware.physicalMemoryBytes,
                    memoryGb: hardware.memoryRoundedGB,
                    recommendedQwen4: qwen4Rec.primaryTier.repoId,
                    recommendedMistral5: mistralRec.primaryTier.repoId,
                    recommendedGlimmer: glimmerRec.primaryTier.repoId
                )
            )
            return
        }

        print("Hardware:     \(hardware.summaryLabel) (\(hardware.modelIdentifier))")
        print("Qwen4:        \(qwen4Rec.primaryTier.shortName) — \(qwen4Rec.reason)")
        print("Mistral 5:    \(mistralRec.primaryTier.shortName) — \(mistralRec.reason)")
        print("Glimmer 1.5:  \(glimmerRec.primaryTier.shortName) — \(glimmerRec.reason)")
    }

    // MARK: - Helpers

    private static func resolveConfigURL(_ overridePath: String?) -> URL {
        if let overridePath {
            return URL(fileURLWithPath: AnvilPaths.expandPath(overridePath), isDirectory: false)
        }
        return AnvilPaths.configFileURL()
    }

    private static func resolveAnvilExecutable(explicit: String?) -> String {
        if let located = ExecutableLocator.locate(configuredPath: explicit, includeLoginShell: false) {
            return located.path
        }
        let argv0 = CommandLine.arguments.first ?? "/usr/local/bin/anvil"
        return URL(fileURLWithPath: argv0).standardizedFileURL.path
    }

    private static func enforceStorageGuard(_ config: AnvilConfiguration) throws {
        let result = VolumeInspector.validateStorage(for: config)
        if !result.isOK {
            throw CLIError.runtime(result.userMessage ?? "Storage guard blocked startup.")
        }
    }

    private static func parseBool(_ raw: String) -> Bool {
        let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return lower == "true" || lower == "1" || lower == "yes" || lower == "on"
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil service <action> [options]

        ACTIONS:
            install [--start]               Install and load the com.anvil.server LaunchAgent
            uninstall                       Unload and remove the LaunchAgent plist
            start                           Start the background LaunchAgent server
            stop                            Stop the background LaunchAgent server
            restart                         Restart the background LaunchAgent server
            run [--config <path>]           Run the server in-process (LaunchAgent target)
            status [-w] [--json]            Show server, LaunchAgent, and Tailscale status
            config [show|set|path|reset]    Inspect or update shared config.json
            logs [-n <lines>] [-f]          View or follow server.log
            cache-clean                     Clear live or offline disk prompt cache files
            profile [list|show|save|apply|delete]
                                            Manage saved server profiles
            capacity [20..100]              Get or set live GPU duty-cycle capacity
            tailscale [status|on|off]       Inspect or toggle private Tailscale Serve proxy
            hardware [--json]               Display Apple Silicon specs and model recommendations
        """)
    }
}
