import Foundation

/// Snapshot of local Tailscale availability and active `tailscale serve` proxy state.
public struct TailscaleServeState: Equatable, Sendable {
    /// Whether the Tailscale CLI binary was found on this Mac.
    public let installed: Bool

    /// Whether the Tailscale daemon reports `BackendState == "Running"`.
    public let running: Bool

    /// Whether `tailscale serve` currently proxies Anvil's local port.
    public let isServing: Bool

    /// Active HTTPS port on which `tailscale serve` exposes Anvil, when serving.
    public let activeHTTPSPort: Int?

    /// Tailnet HTTPS base URL (`https://<node>.ts.net[:port]`) when serving.
    public let serveURL: String?

    /// Local Tailscale MagicDNS hostname without a trailing dot.
    public let nodeDNSName: String?

    /// Path to the discovered Tailscale CLI executable.
    public let cliPath: String?

    /// Set of HTTPS ports currently occupied by any `tailscale serve` rule.
    public let occupiedHTTPSPorts: Set<Int>

    /// Creates a `TailscaleServeState` snapshot.
    public init(
        installed: Bool,
        running: Bool,
        isServing: Bool,
        activeHTTPSPort: Int? = nil,
        serveURL: String? = nil,
        nodeDNSName: String? = nil,
        cliPath: String? = nil,
        occupiedHTTPSPorts: Set<Int> = []
    ) {
        self.installed = installed
        self.running = running
        self.isServing = isServing
        self.activeHTTPSPort = activeHTTPSPort
        self.serveURL = serveURL
        self.nodeDNSName = nodeDNSName
        self.cliPath = cliPath
        self.occupiedHTTPSPorts = occupiedHTTPSPorts
    }

    /// Convenience state representing an environment without Tailscale installed.
    public static let unavailable = TailscaleServeState(
        installed: false,
        running: false,
        isServing: false
    )

    /// OpenAI-compatible API base URL (`https://<node>.ts.net[:port]/v1`) when serving.
    public var apiBaseURL: String? {
        guard let serveURL, !serveURL.isEmpty else { return nil }
        return "\(serveURL)/v1"
    }
}

/// Native Swift Tailscale CLI discovery, JSON status parser, and `tailscale serve` controller.
public enum TailscaleService {
    /// Standard HTTPS ports supported by `tailscale serve`, in preference order.
    public static let candidateHTTPSPorts = [443, 8443, 10000]

    /// Standard macOS install paths for the Tailscale CLI.
    public static func defaultCandidatePaths() -> [String] {
        [
            "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
            "/opt/homebrew/bin/tailscale",
            "/usr/local/bin/tailscale",
        ]
    }

    /// Locates an executable Tailscale CLI binary if installed.
    public static func discoverCLI(
        candidates: [String] = defaultCandidatePaths(),
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> String? {
        for path in candidates where fileManager.isExecutableFile(atPath: path) {
            return path
        }
        if let pathEnv = environment["PATH"] {
            for directory in pathEnv.split(separator: ":") {
                let candidate = URL(fileURLWithPath: String(directory), isDirectory: true)
                    .appendingPathComponent("tailscale")
                    .path
                if fileManager.isExecutableFile(atPath: candidate) {
                    return candidate
                }
            }
        }
        return nil
    }

    // MARK: - Pure JSON Parsers & Argument Builders

    /// Parses `tailscale status --json` to extract daemon running state and MagicDNS hostname.
    public static func parseStatusJSON(_ data: Data) -> (running: Bool, dnsName: String?) {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return (false, nil)
        }
        let backendState = (root["BackendState"] as? String) ?? ""
        let running = backendState == "Running"
        let selfNode = root["Self"] as? [String: Any]
        let rawDNS = (selfNode?["DNSName"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "."))
        let dnsName = (rawDNS?.isEmpty == false) ? rawDNS : nil
        return (running, dnsName)
    }

    /// Parses `tailscale serve status --json` and checks whether `targetPort` is being proxied.
    public static func parseServeStatusJSON(
        _ data: Data,
        targetPort: Int
    ) -> (isServing: Bool, activeHTTPSPort: Int?, serveURL: String?, occupiedHTTPSPorts: Set<Int>) {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return (false, nil, nil, [])
        }
        let web = root["Web"] as? [String: Any] ?? [:]
        var occupied: Set<Int> = []
        var matchedPort: Int?
        var matchedURL: String?

        let targetProxies = [
            "http://127.0.0.1:\(targetPort)",
            "http://localhost:\(targetPort)",
            "http://[::1]:\(targetPort)",
        ]

        for (hostPortKey, entryAny) in web.sorted(by: { $0.key < $1.key }) {
            guard let (host, httpsPort) = splitHostPort(hostPortKey) else { continue }
            occupied.insert(httpsPort)
            guard matchedPort == nil,
                  let entry = entryAny as? [String: Any],
                  let handlers = entry["Handlers"] as? [String: Any],
                  let rootHandler = handlers["/"] as? [String: Any],
                  let proxy = (rootHandler["Proxy"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            else {
                continue
            }

            let normalizedProxy = proxy.hasSuffix("/") ? String(proxy.dropLast()) : proxy
            if targetProxies.contains(normalizedProxy) {
                matchedPort = httpsPort
                matchedURL = httpsPort == 443 ? "https://\(host)" : "https://\(host):\(httpsPort)"
            }
        }

        return (matchedPort != nil, matchedPort, matchedURL, occupied)
    }

    /// Selects the cleanest unoccupied HTTPS port for `tailscale serve` (preferring 443).
    public static func preferredHTTPSPort(occupiedHTTPSPorts: Set<Int>) -> Int {
        for port in candidateHTTPSPorts where !occupiedHTTPSPorts.contains(port) {
            return port
        }
        return 443
    }

    /// Builds `tailscale` CLI arguments to proxy `localPort` over private tailnet HTTPS.
    public static func enableArguments(localPort: Int, occupiedHTTPSPorts: Set<Int> = []) -> [String] {
        let httpsPort = preferredHTTPSPort(occupiedHTTPSPorts: occupiedHTTPSPorts)
        if httpsPort == 443 {
            return ["serve", "--bg", "\(localPort)"]
        }
        return ["serve", "--bg", "--https=\(httpsPort)", "http://127.0.0.1:\(localPort)"]
    }

    /// Builds `tailscale` CLI arguments to disable `tailscale serve` on `httpsPort`.
    public static func disableArguments(httpsPort: Int) -> [String] {
        ["serve", "--https=\(httpsPort)", "off"]
    }

    // MARK: - Native Async CLI Controller

    /// Queries local Tailscale availability and whether `targetPort` is actively served over HTTPS.
    public static func queryState(
        targetPort: Int,
        cliPath: String? = nil
    ) async -> TailscaleServeState {
        guard let cli = cliPath ?? discoverCLI() else {
            return .unavailable
        }

        guard let statusResult = try? await ProcessRunner.run(
            executablePath: cli,
            arguments: ["status", "--json"],
            timeout: 5.0
        ), statusResult.succeeded else {
            return TailscaleServeState(
                installed: true,
                running: false,
                isServing: false,
                cliPath: cli
            )
        }

        let (running, dnsName) = parseStatusJSON(Data(statusResult.stdout.utf8))
        guard running else {
            return TailscaleServeState(
                installed: true,
                running: false,
                isServing: false,
                nodeDNSName: dnsName,
                cliPath: cli
            )
        }

        let serveOutput: Data
        if let serveResult = try? await ProcessRunner.run(
            executablePath: cli,
            arguments: ["serve", "status", "--json"],
            timeout: 5.0
        ), serveResult.succeeded {
            serveOutput = Data(serveResult.stdout.utf8)
        } else {
            serveOutput = Data()
        }

        let parsed = parseServeStatusJSON(serveOutput, targetPort: targetPort)
        return TailscaleServeState(
            installed: true,
            running: true,
            isServing: parsed.isServing,
            activeHTTPSPort: parsed.activeHTTPSPort,
            serveURL: parsed.serveURL,
            nodeDNSName: dnsName,
            cliPath: cli,
            occupiedHTTPSPorts: parsed.occupiedHTTPSPorts
        )
    }

    /// Enables or disables `tailscale serve` for `localPort`, returning the updated state and optional error message.
    public static func setServe(
        enabled: Bool,
        localPort: Int,
        cliPath: String? = nil
    ) async -> (state: TailscaleServeState, errorMessage: String?) {
        let current = await queryState(targetPort: localPort, cliPath: cliPath)
        guard current.installed, let cli = current.cliPath else {
            return (current, "Tailscale CLI not found.")
        }
        guard current.running else {
            return (current, "Tailscale is installed but not running.")
        }
        if enabled && current.isServing {
            return (current, nil)
        }
        if !enabled && !current.isServing {
            return (current, nil)
        }

        let arguments = enabled
            ? enableArguments(localPort: localPort, occupiedHTTPSPorts: current.occupiedHTTPSPorts)
            : disableArguments(httpsPort: current.activeHTTPSPort ?? 443)

        let result: ProcessResult
        do {
            result = try await ProcessRunner.run(
                executablePath: cli,
                arguments: arguments,
                timeout: 10.0
            )
        } catch {
            return (current, "Tailscale Serve failed: \(error.localizedDescription)")
        }

        let updated = await queryState(targetPort: localPort, cliPath: cli)
        guard result.succeeded else {
            let detail = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            let fallback = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            let message = !detail.isEmpty
                ? detail
                : (!fallback.isEmpty ? fallback : "Tailscale Serve exited with code \(result.exitCode).")
            return (updated, message)
        }
        return (updated, nil)
    }

    // MARK: - Private Helpers

    private static func splitHostPort(_ hostPort: String) -> (String, Int)? {
        guard let index = hostPort.lastIndex(of: ":") else { return nil }
        let host = String(hostPort[..<index])
        let portString = String(hostPort[hostPort.index(after: index)...])
        guard !host.isEmpty, let port = Int(portString) else { return nil }
        return (host, port)
    }
}
