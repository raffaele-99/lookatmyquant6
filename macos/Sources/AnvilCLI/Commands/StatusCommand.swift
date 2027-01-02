import AnvilCore
import Foundation

/// Implements `anvil status [-w|--watch] [--json]`.
enum StatusCommand {
    static let optionSpecs: [OptionSpec] = [
        OptionSpec("help", short: "h"),
        OptionSpec("watch", short: "w"),
        OptionSpec("json"),
        OptionSpec("config", takesValue: true),
        OptionSpec("host", takesValue: true),
        OptionSpec("port", takesValue: true),
        OptionSpec("api-key", takesValue: true),
    ]

    static func run(args: [String]) async throws {
        if args.contains("--help") || args.contains("-h") {
            printHelp()
            return
        }

        let parsed = try ArgumentParser.parse(args, options: optionSpecs)
        let watch = parsed.hasFlag("watch")
        let emitJSON = parsed.hasFlag("json")

        let configURL: URL = {
            if let explicit = parsed.string("config") {
                return URL(fileURLWithPath: AnvilPaths.expandPath(explicit), isDirectory: false)
            }
            return AnvilPaths.configFileURL()
        }()
        let store = ConfigurationStore(fileURL: configURL)
        var config = await store.load()
        if let host = parsed.string("host") { config.host = host }
        if let port = try parsed.int("port") { config.port = port }

        let apiKey = parsed.string("api-key")
            ?? ProcessInfo.processInfo.environment["ANVIL_API_KEY"]

        let client = ServerClient(timeout: 3.0, apiKey: apiKey)
        let launchAgent = LaunchAgentManager()

        if !watch {
            try await renderOnce(
                config: config,
                client: client,
                launchAgent: launchAgent,
                emitJSON: emitJSON
            )
            return
        }

        let watchTask = Task {
            while !Task.isCancelled {
                if !emitJSON {
                    writeStdout("\u{001B}[2J\u{001B}[H")
                }
                try? await renderOnce(
                    config: config,
                    client: client,
                    launchAgent: launchAgent,
                    emitJSON: emitJSON
                )
                try? await Task.sleep(for: .seconds(1))
            }
        }

        _ = await SignalWaiter.waitForTerminationSignal()
        watchTask.cancel()
        await watchTask.value
    }

    // MARK: - Snapshot & Formatting

    private struct CombinedStatusReport: Encodable {
        struct LaunchAgentReport: Encodable {
            let label: String
            let plistPath: String
            let plistExists: Bool
            let loaded: Bool
            let running: Bool
            let pid: Int?
            let lastExitStatus: Int?

            enum CodingKeys: String, CodingKey {
                case label
                case plistPath = "plist_path"
                case plistExists = "plist_exists"
                case loaded
                case running
                case pid
                case lastExitStatus = "last_exit_status"
            }
        }

        struct TailscaleReport: Encodable {
            let installed: Bool
            let running: Bool
            let serving: Bool
            let url: String?
            let nodeDnsName: String?

            enum CodingKeys: String, CodingKey {
                case installed
                case running
                case serving
                case url
                case nodeDnsName = "node_dns_name"
            }
        }

        let endpoint: String
        let reachable: Bool
        let server: ServerStatus?
        let serverError: String?
        let launchAgent: LaunchAgentReport
        let tailscale: TailscaleReport

        enum CodingKeys: String, CodingKey {
            case endpoint
            case reachable
            case server
            case serverError = "server_error"
            case launchAgent = "launch_agent"
            case tailscale
        }
    }

    static func renderOnce(
        config: AnvilConfiguration,
        client: ServerClient,
        launchAgent: LaunchAgentManager,
        emitJSON: Bool
    ) async throws {
        async let agentStatusTask = launchAgent.status()
        async let tailscaleTask = TailscaleService.queryState(targetPort: config.port)

        let serverStatus: ServerStatus?
        let serverError: String?
        do {
            serverStatus = try await client.fetchStatus(from: config)
            serverError = nil
        } catch {
            serverStatus = nil
            serverError = error.localizedDescription
        }

        let agentStatus = await agentStatusTask
        let tsStatus = await tailscaleTask

        if emitJSON {
            let report = CombinedStatusReport(
                endpoint: config.localBaseURL.absoluteString,
                reachable: serverStatus != nil,
                server: serverStatus,
                serverError: serverError,
                launchAgent: .init(
                    label: agentStatus.label,
                    plistPath: agentStatus.plistURL.path,
                    plistExists: agentStatus.plistExists,
                    loaded: agentStatus.loaded,
                    running: agentStatus.running,
                    pid: agentStatus.pid,
                    lastExitStatus: agentStatus.lastExitStatus
                ),
                tailscale: .init(
                    installed: tsStatus.installed,
                    running: tsStatus.running,
                    serving: tsStatus.isServing,
                    url: tsStatus.serveURL,
                    nodeDnsName: tsStatus.nodeDNSName
                )
            )
            try printJSON(report)
            return
        }

        print("\(AnvilPaths.appName) Status  (\(config.localBaseURL.absoluteString))")
        print(String(repeating: "-", count: 60))

        if let s = serverStatus {
            let pidPart = s.pid.map { "pid \($0)" } ?? "pid ?"
            print("Server:       \(s.phase.rawValue) (\(pidPart), uptime \(AnvilFormatting.uptime(s.uptimeSeconds)))")
            if let model = s.modelId ?? s.model {
                print("Model:        \(model)")
            }
            if let ctx = s.contextLength {
                let kv = s.kvMode ?? config.globalKv
                let cap = s.capacity.map { "\($0)%" } ?? "100%"
                print("Runtime:      context \(AnvilFormatting.contextLength(ctx)) · kv \(kv) · capacity \(cap)")
            }
            if let prefill = s.lastPrefillTps, let decode = s.lastGenerationTps {
                print("Throughput:   prefill \(AnvilFormatting.tokensPerSecond(prefill)) · decode \(AnvilFormatting.tokensPerSecond(decode))")
            } else if let decode = s.lastGenerationTps {
                print("Throughput:   decode \(AnvilFormatting.tokensPerSecond(decode))")
            }
            print("Requests:     \(s.requestsServed) served (\(s.activeRequests) active)")
            if let mem = s.memory {
                print("Engine RAM:   \(AnvilFormatting.bytes(mem.activeBytes)) active / \(AnvilFormatting.bytes(mem.peakBytes)) peak")
            }
            if let sys = s.systemMemory {
                print("System RAM:   \(AnvilFormatting.bytes(sys.usedBytes)) / \(AnvilFormatting.bytes(sys.totalBytes)) (pressure: \(sys.pressure), swap: \(AnvilFormatting.bytes(sys.swapUsedBytes)))")
            }
            if let ane = s.aneDispatches {
                print("ANE:          \(ane) dispatches")
            }
        } else {
            print("Server:       offline (\(serverError ?? "unreachable"))")
        }

        let agentSummary: String = {
            if agentStatus.running {
                return "running (pid \(agentStatus.pid.map(String.init) ?? "?"))"
            }
            if agentStatus.loaded {
                return "loaded (idle)"
            }
            if agentStatus.plistExists {
                return "installed (not loaded)"
            }
            return "not installed"
        }()
        print("LaunchAgent:  \(agentStatus.label) — \(agentSummary)")

        let tsSummary: String = {
            if !tsStatus.installed { return "not installed" }
            if !tsStatus.running { return "stopped" }
            if tsStatus.isServing, let url = tsStatus.serveURL {
                return "serving \(url)"
            }
            return "connected (not serving port \(config.port))"
        }()
        print("Tailscale:    \(tsSummary)")
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil status [options]

        OPTIONS:
            -w, --watch         Refresh status continuously every second
            --json              Output combined status as JSON
            --config <path>     Shared config.json path override
            --host <addr>       Override server host to query
            --port <port>       Override server port to query
            --api-key <secret>  API key for authenticated servers
            -h, --help          Show this help message
        """)
    }
}
