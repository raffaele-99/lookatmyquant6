import AnvilCore
import AnvilEngine
import AnvilServer
import Foundation

/// Implements `anvil serve <model> [options]`.
enum ServeCommand {
    static let optionSpecs: [OptionSpec] = [
        OptionSpec("help", short: "h"),
        OptionSpec("config", takesValue: true),
        OptionSpec("host", takesValue: true),
        OptionSpec("port", takesValue: true),
        OptionSpec("context", takesValue: true),
        OptionSpec("global-kv", takesValue: true),
        OptionSpec("dflash2"),
        OptionSpec("no-mtp"),
        OptionSpec("drafter", takesValue: true),
        OptionSpec("ane-prefill", takesValue: true),
        OptionSpec("global-sparse-k", takesValue: true),
        OptionSpec("prompt-cache", takesValue: true),
        OptionSpec("prompt-cache-dir", takesValue: true),
        OptionSpec("prompt-cache-gb", takesValue: true),
        OptionSpec("capacity", takesValue: true),
        OptionSpec("reasoning-effort", takesValue: true),
        OptionSpec("model-id", takesValue: true),
        OptionSpec("api-key", takesValue: true),
        OptionSpec("temp", takesValue: true),
        OptionSpec("top-p", takesValue: true),
        OptionSpec("top-k", takesValue: true),
        OptionSpec("preset", takesValue: true),
        OptionSpec("cache-gb", takesValue: true),
        OptionSpec("router-mode", takesValue: true),
        OptionSpec("gpu-expert-cache-mb", takesValue: true),
        OptionSpec("full-table"),
        OptionSpec("swift"),
    ]

    static func run(args: [String]) async throws {
        if args.contains("--help") || args.contains("-h") {
            printHelp()
            return
        }

        let parsed = try ArgumentParser.parse(args, options: optionSpecs)
        guard let model = parsed.positionals.first, !model.isEmpty else {
            throw CLIError.usage("Missing required <model> argument. Usage: anvil serve <model> [options]")
        }

        let configURL: URL = {
            if let explicit = parsed.string("config") {
                return URL(fileURLWithPath: AnvilPaths.expandPath(explicit), isDirectory: false)
            }
            return AnvilPaths.configFileURL()
        }()
        let store = ConfigurationStore(fileURL: configURL)
        var config = await store.load()
        config.model = model

        if let host = parsed.string("host") { config.host = host }
        if let port = try parsed.int("port") { config.port = port }
        if let context = try parsed.int("context") { config.context = context }
        if let globalKv = parsed.string("global-kv") { config.globalKv = globalKv }
        if parsed.hasFlag("dflash2") { config.drafter = "dflash2" }
        if parsed.hasFlag("no-mtp") { config.drafter = "none" }
        if let drafter = parsed.string("drafter") {
            config.drafter = (drafter == "auto") ? nil : drafter
        }
        if let anePrefill = parsed.string("ane-prefill") { config.anePrefill = anePrefill }
        if let sparseK = try parsed.int("global-sparse-k") { config.globalSparseK = sparseK }
        if let promptCacheDir = parsed.string("prompt-cache-dir") {
            config.promptCacheDir = AnvilPaths.expandPath(promptCacheDir)
        }
        if let promptCacheGb = try parsed.double("prompt-cache-gb") { config.promptCacheGb = promptCacheGb }
        if let capacity = try parsed.int("capacity") {
            config.capacity = AnvilConfiguration.normalizedCapacity(capacity)
        }
        if let effort = parsed.string("reasoning-effort") { config.reasoningEffort = effort }
        if let modelId = parsed.string("model-id") { config.modelId = modelId }
        if let temp = try parsed.double("temp") { config.temp = temp }
        if let topP = try parsed.double("top-p") { config.topP = topP }
        if let topK = try parsed.int("top-k") { config.topK = topK }
        if let preset = parsed.string("preset") { config.preset = preset }
        if let cacheGb = try parsed.double("cache-gb") { config.cacheGb = cacheGb }
        if let routerMode = parsed.string("router-mode") { config.routerMode = routerMode }
        if let expertMb = try parsed.int("gpu-expert-cache-mb") { config.gpuExpertCacheMb = expertMb }
        if parsed.hasFlag("full-table") { config.fullTable = true }
        if parsed.hasFlag("swift") { config.swiftOverlay = true }

        let apiKey = parsed.string("api-key")
            ?? ProcessInfo.processInfo.environment["ANVIL_API_KEY"]

        try await runServer(
            configuration: config,
            configurationStore: store,
            apiKey: apiKey
        )
    }

    /// Runs `AnvilHTTPServer` until `SIGINT` or `SIGTERM` is received.
    static func runServer(
        configuration: AnvilConfiguration,
        configurationStore: ConfigurationStore,
        apiKey: String?
    ) async throws {
        let storageCheck = VolumeInspector.validateStorage(for: configuration)
        if !storageCheck.isOK {
            throw CLIError.runtime(storageCheck.userMessage ?? "Storage validation failed.")
        }

        let isLoopback = SecurityMiddleware.isLoopbackHostname(configuration.host)
        if !isLoopback && (apiKey?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true) {
            throw CLIError.usage(
                "Binding to non-loopback address '\(configuration.host)' requires --api-key or ANVIL_API_KEY."
            )
        }

        let server = AnvilHTTPServer(
            configuration: configuration,
            configurationStore: configurationStore,
            apiKey: apiKey,
            backendLoader: { cfg, onProgress in
                try await CLIBackendHook.loadBackend(
                    configuration: cfg,
                    onDownloadProgress: onProgress
                )
            }
        )

        let address = try await server.start(loadInBackground: true)
        writeStderr("\(AnvilPaths.appName) \(AnvilCLI.version) listening on \(address.baseURLString)")
        writeStderr("Model: \(configuration.model) (context \(AnvilFormatting.contextLength(configuration.context)), kv \(configuration.globalKv))")

        let signal = await SignalWaiter.waitForTerminationSignal()
        writeStderr("Received signal \(signal), shutting down...")
        await server.stop()
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil serve <model> [options]

        OPTIONS:
            --host <addr>               Bind host address (default: 127.0.0.1)
            --port <port>               Bind TCP port (default: 5267)
            --context <tokens>          Context window length (default: 262144)
            --global-kv <dtype>         Global KV quantisation (q8_0, q4_0, bf16, sympq_e8)
            --dflash2                   Enable DFlash-2 speculative drafting
            --drafter <name|path>       Speculative drafter preset or path (mtp, dflash2, none)
            --no-mtp                    Disable speculative drafting
            --ane-prefill <mode>        ANE prefill offload for Glimmer and Qwen4 (auto, on, off)
            --global-sparse-k <k>       Muse Glimmer sparse attention token budget
            --prompt-cache-dir <path>   Enable disk prompt cache in explicit directory
            --prompt-cache-gb <gb>      Disk prompt cache size limit in GiB (default: 20.0)
            --capacity <20..100>        GPU duty-cycle capacity in 10% increments
            --reasoning-effort <lvl>    Default reasoning effort (off, low, medium, high, xhigh)
            --model-id <id>             Override advertised /v1/models identifier
            --api-key <secret>          Require Bearer / x-api-key authentication
            --temp <float>              Override sampling temperature
            --top-p <float>             Override nucleus sampling top_p
            --top-k <int>               Override top_k sampling
            --preset <name>             Mistral 5 Nano residency preset (all, 24gb_mac, 16gb, 12gb)
            --cache-gb <gb>             Mistral 5 Nano streaming cache budget in GB
            --router-mode <mode>        Split Qwen4 router mode (balanced, fast)
            --gpu-expert-cache-mb <mb>  Split Qwen4 GPU LRU expert cache budget in MiB
            --full-table                Enable Qwen4 full 16-bit n-gram table
            --swift                     Enable Qwen4 Swift BF16 attention overlay
            --config <path>             Shared config.json path override
            -h, --help                  Show this help message
        """)
    }
}
