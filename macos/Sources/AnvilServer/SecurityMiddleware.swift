import Foundation

/// Security policy governing host validation, origin checks, CORS preflight, and API-key auth.
public struct SecurityConfiguration: Equatable, Sendable {
    /// Optional API key required via `Authorization: Bearer <key>` or `x-api-key: <key>`.
    public let apiKey: String?

    /// Indicates whether the server is bound exclusively to a loopback interface.
    public let isLoopbackBind: Bool

    /// Additional explicitly permitted `Host` hostnames (lowercased, without port).
    public let additionalAllowedHosts: Set<String>

    /// Additional explicitly permitted `Origin` strings (lowercased, scheme + authority).
    public let additionalAllowedOrigins: Set<String>

    /// Creates a security configuration.
    public init(
        apiKey: String? = nil,
        isLoopbackBind: Bool = true,
        additionalAllowedHosts: Set<String> = [],
        additionalAllowedOrigins: Set<String> = []
    ) {
        let trimmed = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.apiKey = (trimmed?.isEmpty == false) ? trimmed : nil
        self.isLoopbackBind = isLoopbackBind
        self.additionalAllowedHosts = Set(additionalAllowedHosts.map { $0.lowercased() })
        self.additionalAllowedOrigins = Set(additionalAllowedOrigins.map { $0.lowercased() })
    }
}

/// Outcome returned by `SecurityMiddleware.evaluate(_:)`.
public enum SecurityDecision: Sendable {
    /// Request passed all security checks and may proceed with optional response headers.
    case allow(corsHeaders: [(String, String)])
    /// Request was answered immediately (for example, CORS `OPTIONS` preflight or 401/403 rejection).
    case respond(HTTPResponse)
}

/// Validates HTTP `Host`, `Origin`, `Sec-Fetch-Site`, CORS `OPTIONS` preflight, and API-key auth.
public struct SecurityMiddleware: Sendable {
    /// Active security configuration.
    public let configuration: SecurityConfiguration

    /// Creates a security middleware instance.
    public init(configuration: SecurityConfiguration = SecurityConfiguration()) {
        self.configuration = configuration
    }

    /// Evaluates an incoming `HTTPRequest` against DNS-rebinding, Origin, CORS, and auth policies.
    public func evaluate(_ request: HTTPRequest) -> SecurityDecision {
        // 1. Validate Host header against loopback, forwarded Tailscale *.ts.net, and explicit hosts.
        if let rawHost = request.header("host") {
            guard isAllowedHost(rawHost, request: request) else {
                return .respond(
                    .error(
                        status: 403,
                        type: "forbidden",
                        message: "Disallowed Host header."
                    )
                )
            }
        }

        // 2. Reject cross-site browser requests via Sec-Fetch-Site when present.
        if let fetchSite = request.header("sec-fetch-site")?.lowercased() {
            if fetchSite != "same-origin" && fetchSite != "none" {
                return .respond(
                    .error(
                        status: 403,
                        type: "forbidden",
                        message: "Cross-site request blocked by Sec-Fetch-Site policy."
                    )
                )
            }
        }

        // 3. Validate Origin header when present.
        var corsHeaders: [(String, String)] = []
        let rawOrigin = request.header("origin")
        if let rawOrigin {
            guard isAllowedOrigin(rawOrigin) else {
                return .respond(
                    .error(
                        status: 403,
                        type: "forbidden",
                        message: "Disallowed Origin header."
                    )
                )
            }
            corsHeaders = [
                ("Access-Control-Allow-Origin", rawOrigin),
                ("Vary", "Origin"),
            ]
        }

        // 4. Handle CORS OPTIONS preflight after Host and Origin validation.
        if request.method == "OPTIONS" {
            var preflightHeaders = corsHeaders
            preflightHeaders.append(contentsOf: [
                ("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS"),
                ("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, Anthropic-Version"),
                ("Access-Control-Max-Age", "600"),
            ])
            return .respond(HTTPResponse(statusCode: 204, headers: preflightHeaders))
        }

        // 5. Enforce Bearer / x-api-key authentication when configured.
        if let expectedKey = configuration.apiKey {
            guard isAuthorized(request: request, expectedKey: expectedKey) else {
                return .respond(
                    .error(
                        status: 401,
                        type: "authentication_error",
                        message: "Invalid or missing API key.",
                        extraHeaders: [("WWW-Authenticate", "Bearer")]
                    )
                )
            }
        }

        return .allow(corsHeaders: corsHeaders)
    }

    // MARK: - Host & Origin Validation

    /// Returns `true` when `rawHost` is a valid loopback, Tailscale `.ts.net`, or explicitly allowed host.
    public func isAllowedHost(_ rawHost: String, request: HTTPRequest) -> Bool {
        guard let hostname = extractHostname(fromHostHeader: rawHost) else {
            return false
        }
        if Self.isLoopbackHostname(hostname) {
            return true
        }
        if configuration.additionalAllowedHosts.contains(hostname) {
            return true
        }
        if Self.isValidTailscaleHostname(hostname) {
            if !configuration.isLoopbackBind {
                return true
            }
            // Loopback servers accept forwarded *.ts.net hosts from a loopback Tailscale proxy.
            let hasTailscaleUser = request.header("tailscale-user-login")?.isEmpty == false
            let hasForwardedHTTPS = request.header("x-forwarded-proto")?.lowercased() == "https"
            return request.isLoopbackPeer && (hasTailscaleUser || hasForwardedHTTPS)
        }
        return false
    }

    /// Returns `true` when `rawOrigin` targets an allowed loopback, `.ts.net`, or configured origin.
    public func isAllowedOrigin(_ rawOrigin: String) -> Bool {
        let trimmed = rawOrigin.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.lowercased() != "null" else {
            return false
        }
        let lowered = trimmed.lowercased()
        if configuration.additionalAllowedOrigins.contains(lowered) {
            return true
        }
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.lowercased(),
              !host.isEmpty,
              components.path.isEmpty,
              components.query == nil,
              components.fragment == nil
        else {
            return false
        }
        if (scheme == "http" || scheme == "https") && Self.isLoopbackHostname(host) {
            return true
        }
        if scheme == "https" && Self.isValidTailscaleHostname(host) {
            return true
        }
        return false
    }

    /// Returns `true` if `hostname` represents a loopback address (`localhost`, `127.0.0.1`, `::1`).
    public static func isLoopbackHostname(_ hostname: String) -> Bool {
        switch hostname.lowercased() {
        case "localhost", "127.0.0.1", "::1", "[::1]":
            return true
        default:
            return false
        }
    }

    /// Returns `true` if `hostname` is a well-formed Tailscale MagicDNS hostname ending in `.ts.net`.
    public static func isValidTailscaleHostname(_ hostname: String) -> Bool {
        let lowered = hostname.lowercased()
        guard lowered.hasSuffix(".ts.net"), lowered.count <= 253 else {
            return false
        }
        let labels = lowered.split(separator: ".", omittingEmptySubsequences: false)
        // Must have at least 3 labels: <node>.<tailnet>.ts.net or <node>.ts.net
        guard labels.count >= 3 else { return false }
        for label in labels {
            guard !label.isEmpty, label.count <= 63 else { return false }
            guard !label.hasPrefix("-"), !label.hasSuffix("-") else { return false }
            for scalar in label.unicodeScalars {
                let isLowerAlpha = scalar.value >= 97 && scalar.value <= 122
                let isDigit = scalar.value >= 48 && scalar.value <= 57
                let isDash = scalar.value == 45
                if !(isLowerAlpha || isDigit || isDash) {
                    return false
                }
            }
        }
        return true
    }

    // MARK: - Private Helpers

    private func extractHostname(fromHostHeader rawHost: String) -> String? {
        let trimmed = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return nil }
        // Reject whitespace or path injection inside Host header.
        if trimmed.contains("/") || trimmed.contains("\\") || trimmed.contains("@") || trimmed.contains(" ") {
            return nil
        }
        if trimmed.hasPrefix("[") {
            guard let closeBracket = trimmed.firstIndex(of: "]") else { return nil }
            let ipv6 = String(trimmed[trimmed.index(after: trimmed.startIndex)..<closeBracket])
            let after = trimmed[trimmed.index(after: closeBracket)...]
            if !after.isEmpty {
                guard after.hasPrefix(":"), let port = Int(after.dropFirst()), (1...65535).contains(port) else {
                    return nil
                }
            }
            return ipv6
        }
        let parts = trimmed.split(separator: ":", omittingEmptySubsequences: false)
        if parts.count == 1 {
            return String(parts[0])
        }
        if parts.count == 2, let port = Int(parts[1]), (1...65535).contains(port) {
            return String(parts[0])
        }
        return nil
    }

    private func isAuthorized(request: HTTPRequest, expectedKey: String) -> Bool {
        if let auth = request.header("authorization") {
            let prefix = "bearer "
            if auth.lowercased().hasPrefix(prefix) {
                let token = String(auth.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
                if Self.constantTimeEquals(token, expectedKey) {
                    return true
                }
            }
        }
        if let apiKeyHeader = request.header("x-api-key") {
            let token = apiKeyHeader.trimmingCharacters(in: .whitespaces)
            if Self.constantTimeEquals(token, expectedKey) {
                return true
            }
        }
        return false
    }

    private static func constantTimeEquals(_ lhs: String, _ rhs: String) -> Bool {
        let a = Array(lhs.utf8)
        let b = Array(rhs.utf8)
        guard a.count == b.count else { return false }
        var diff: UInt8 = 0
        for index in 0..<a.count {
            diff |= a[index] ^ b[index]
        }
        return diff == 0
    }
}
