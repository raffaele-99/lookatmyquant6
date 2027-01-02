import Foundation

/// Errors thrown by `ServerClient` when communicating with the local Anvil HTTP server.
public enum ServerClientError: Error, LocalizedError, Equatable, Sendable {
    /// The transport did not return an HTTP response.
    case invalidResponse
    /// The server returned a non-2xx HTTP status code.
    case httpError(statusCode: Int, message: String?)
    /// The response body could not be decoded into the expected schema.
    case decodingFailed(String)
    /// The underlying network request failed.
    case transportFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidResponse:
            return "The server returned an invalid HTTP response."
        case .httpError(let statusCode, let message):
            if let message, !message.isEmpty {
                return "Server returned HTTP \(statusCode): \(message)"
            }
            return "Server returned HTTP \(statusCode)."
        case .decodingFailed(let detail):
            return "Failed to decode server response: \(detail)"
        case .transportFailed(let detail):
            return "Network request failed: \(detail)"
        }
    }
}

/// Concurrency-safe HTTP client actor for Anvil's local inference and management endpoints.
public actor ServerClient {
    private let session: URLSession
    private let timeout: TimeInterval
    private let apiKey: String?
    private let decoder = JSONDecoder()

    /// Creates an Anvil HTTP client.
    ///
    /// - Parameters:
    ///   - session: Optional `URLSession` instance (defaults to an ephemeral session with no disk caching).
    ///   - timeout: Per-request timeout interval in seconds.
    ///   - apiKey: Optional Bearer token sent in the `Authorization` header.
    public init(
        session: URLSession? = nil,
        timeout: TimeInterval = 5.0,
        apiKey: String? = nil
    ) {
        if let session {
            self.session = session
        } else {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.timeoutIntervalForRequest = timeout
            configuration.timeoutIntervalForResource = timeout * 2
            configuration.urlCache = nil
            configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            self.session = URLSession(configuration: configuration)
        }
        self.timeout = timeout
        self.apiKey = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Status & Discovery

    /// Fetches `GET /v1/status` using the server URL from `configuration`.
    public func fetchStatus(from configuration: AnvilConfiguration) async throws -> ServerStatus {
        try await fetchStatus(url: configuration.statusURL)
    }

    /// Fetches and decodes `GET /v1/status` from an explicit `url`.
    public func fetchStatus(url: URL) async throws -> ServerStatus {
        let data = try await performRequest(url: url, method: "GET", body: nil)
        return try decode(ServerStatus.self, from: data)
    }

    /// Probes `GET /v1/models` using the server URL from `configuration`.
    public func probeModels(from configuration: AnvilConfiguration) async -> ModelsProbeResult {
        await probeModels(url: configuration.modelsURL)
    }

    /// Probes `GET /v1/models` and reports reachability, advertised model IDs, and round-trip latency.
    public func probeModels(url: URL) async -> ModelsProbeResult {
        let start = ContinuousClock.now
        do {
            let data = try await performRequest(url: url, method: "GET", body: nil)
            let elapsed = start.duration(to: .now)
            let latencyMs = Double(elapsed.components.seconds) * 1000.0
                + Double(elapsed.components.attoseconds) / 1e15
            let list = try decode(OpenAIModelsList.self, from: data)
            return ModelsProbeResult(
                isReachable: true,
                modelIds: list.data.map(\.id),
                latencyMs: (latencyMs * 100.0).rounded() / 100.0,
                errorMessage: nil
            )
        } catch {
            return ModelsProbeResult(
                isReachable: false,
                modelIds: [],
                latencyMs: nil,
                errorMessage: error.localizedDescription
            )
        }
    }

    // MARK: - Runtime Controls

    /// Updates live GPU duty-cycle capacity via `POST /v1/capacity`.
    public func setCapacity(
        _ capacity: Int,
        on configuration: AnvilConfiguration
    ) async throws -> CapacityResponse {
        try await setCapacity(capacity, url: configuration.capacityURL)
    }

    /// Updates live GPU duty-cycle capacity at an explicit `/v1/capacity` URL.
    public func setCapacity(_ capacity: Int, url: URL) async throws -> CapacityResponse {
        let normalized = AnvilConfiguration.normalizedCapacity(capacity)
        let body = try JSONEncoder().encode(["capacity": normalized])
        let data = try await performRequest(url: url, method: "POST", body: body)
        return try decode(CapacityResponse.self, from: data)
    }

    /// Clears disk and hot in-memory prompt caches via `POST /v1/cache/clear`.
    public func clearPromptCache(on configuration: AnvilConfiguration) async throws -> CacheClearResponse {
        try await clearPromptCache(url: configuration.cacheClearURL)
    }

    /// Clears disk and hot in-memory prompt caches at an explicit `/v1/cache/clear` URL.
    public func clearPromptCache(url: URL) async throws -> CacheClearResponse {
        let data = try await performRequest(url: url, method: "POST", body: Data("{}".utf8))
        return try decode(CacheClearResponse.self, from: data)
    }

    /// Applies a saved server profile via `POST /v1/profiles/<id>/apply`.
    public func applyProfile(
        id: String,
        on configuration: AnvilConfiguration,
        allowDownload: Bool = false
    ) async throws {
        try await applyProfile(
            url: configuration.applyProfileURL(id: id),
            allowDownload: allowDownload
        )
    }

    /// Applies a saved server profile at an explicit `/v1/profiles/<id>/apply` URL.
    public func applyProfile(url: URL, allowDownload: Bool = false) async throws {
        let body = try JSONEncoder().encode(["allow_download": allowDownload])
        _ = try await performRequest(url: url, method: "POST", body: body)
    }

    /// Unloads the active model from unified memory via `POST /v1/model/unload`.
    public func unloadModel(on configuration: AnvilConfiguration) async throws {
        try await unloadModel(url: configuration.modelUnloadURL)
    }

    /// Unloads the active model from unified memory at an explicit `/v1/model/unload` URL.
    public func unloadModel(url: URL) async throws {
        _ = try await performRequest(url: url, method: "POST", body: Data("{}".utf8))
    }

    // MARK: - Private HTTP Helpers

    private func performRequest(url: URL, method: String, body: Data?) async throws -> Data {
        var request = URLRequest(url: url, timeoutInterval: timeout)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch {
            throw ServerClientError.transportFailed(error.localizedDescription)
        }

        guard let httpResponse = response as? HTTPURLResponse else {
            throw ServerClientError.invalidResponse
        }

        guard (200...299).contains(httpResponse.statusCode) else {
            let message = extractErrorMessage(from: data)
            throw ServerClientError.httpError(statusCode: httpResponse.statusCode, message: message)
        }

        return data
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try decoder.decode(type, from: data)
        } catch {
            throw ServerClientError.decodingFailed(error.localizedDescription)
        }
    }

    private func extractErrorMessage(from data: Data) -> String? {
        guard !data.isEmpty else { return nil }
        if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let errorDict = object["error"] as? [String: Any], let msg = errorDict["message"] as? String {
                return msg
            }
            if let errorString = object["error"] as? String {
                return errorString
            }
            if let detail = object["detail"] as? String {
                return detail
            }
        }
        let text = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }
}

private struct OpenAIModelsList: Decodable {
    struct Entry: Decodable {
        let id: String
    }

    let data: [Entry]
}
