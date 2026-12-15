import Foundation

/// Snapshot of local Tailscale availability and active `tailscale serve` proxy state.
public struct TailscaleServeState: Equatable, Sendable {
    public let installed: Bool
    public let running: Bool
    public let isServing: Bool
    public let activeHTTPSPort: Int?
    public let serveURL: String?
    public let nodeDNSName: String?
    public let cliPath: String?
    public let occupiedHTTPSPorts: Set<Int>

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

/// Pure discovery, JSON parsing, and argument construction for `tailscale serve`.
public enum TailscaleService {
    /// Standard HTTPS ports supported by `tailscale serve`.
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
        fileManager: FileManager = .default
    ) -> String? {
        for path in candidates where fileManager.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    /// Parses `tailscale status --json` to extract running state and MagicDNS hostname.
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

    /// Parses `tailscale serve status --json` and detects whether `targetPort` is being proxied.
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

        let targetSuffixes = [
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
            else { continue }

            let normalizedProxy = proxy.hasSuffix("/") ? String(proxy.dropLast()) : proxy
            if targetSuffixes.contains(normalizedProxy) {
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

    /// Builds arguments to enable `tailscale serve` in the background for `localPort`.
    public static func enableArguments(localPort: Int, occupiedHTTPSPorts: Set<Int> = []) -> [String] {
        let httpsPort = preferredHTTPSPort(occupiedHTTPSPorts: occupiedHTTPSPorts)
        if httpsPort == 443 {
            return ["serve", "--bg", "\(localPort)"]
        }
        return ["serve", "--bg", "--https=\(httpsPort)", "http://127.0.0.1:\(localPort)"]
    }

    /// Builds arguments to disable `tailscale serve` for `httpsPort`.
    public static func disableArguments(httpsPort: Int) -> [String] {
        ["serve", "--https=\(httpsPort)", "off"]
    }

    private static func splitHostPort(_ hostPort: String) -> (String, Int)? {
        guard let idx = hostPort.lastIndex(of: ":") else { return nil }
        let host = String(hostPort[..<idx])
        let portStr = String(hostPort[hostPort.index(after: idx)...])
        guard !host.isEmpty, let port = Int(portStr) else { return nil }
        return (host, port)
    }
}
