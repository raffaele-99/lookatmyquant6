import AnvilCore
import AnvilEngine
import Foundation

/// Top-level zero-dependency Swift 6 HTTP/1.1 + SSE inference and management server actor.
public actor AnvilHTTPServer {
    /// Injectable model loader closure used for initial startup and live model swaps.
    public typealias BackendLoader = @Sendable (
        AnvilConfiguration,
        @Sendable (DownloadStatus) async -> Void
    ) async throws -> any InferenceBackend

    /// Live server state actor exposed for direct inspection and testing.
    public let state: ServerState

    /// Active security middleware policy.
    public let security: SecurityMiddleware

    private let host: String
    private let port: Int
    private let maxConcurrentConnections: Int
    private let maxRequestBodyBytes: Int
    private let backendLoader: BackendLoader?

    private var transport: HTTPTransport?
    private var loadTask: Task<Void, Never>?

    /// Creates an `AnvilHTTPServer`.
    ///
    /// - Parameters:
    ///   - configuration: Initial `AnvilConfiguration` specifying host, port, model, and runtime defaults.
    ///   - configurationStore: Optional persistence store updated when profiles, capacity, or settings change.
    ///   - apiKey: Optional API key enforced via `Authorization: Bearer` or `x-api-key`.
    ///   - managementEnabled: Override for management endpoint access; defaults to `true` on loopback binds.
    ///   - maxConcurrentConnections: Upper bound on simultaneous TCP connections.
    ///   - maxRequestBodyBytes: Upper bound on incoming HTTP request body bytes.
    ///   - systemMemoryProvider: Injectable host memory sampler (defaults to Darwin Mach `SystemMemoryMonitor.snapshot`).
    ///   - backendLoader: Injectable async backend loader for model initialization and hot swaps.
    public init(
        configuration: AnvilConfiguration,
        configurationStore: ConfigurationStore? = nil,
        apiKey: String? = nil,
        managementEnabled: Bool? = nil,
        maxConcurrentConnections: Int = 64,
        maxRequestBodyBytes: Int = 4 * 1024 * 1024,
        systemMemoryProvider: @escaping @Sendable () -> SystemMemoryStatus = SystemMemoryMonitor.snapshot,
        backendLoader: BackendLoader? = nil
    ) {
        let isLoopback = SecurityMiddleware.isLoopbackHostname(configuration.host)
        let resolvedManagement = managementEnabled ?? isLoopback
        let trimmedKey = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasAPIKey = (trimmedKey?.isEmpty == false)
        let promptCachingAllowed = isLoopback && !hasAPIKey

        self.host = configuration.host
        self.port = configuration.port
        self.maxConcurrentConnections = maxConcurrentConnections
        self.maxRequestBodyBytes = maxRequestBodyBytes
        self.backendLoader = backendLoader
        self.security = SecurityMiddleware(
            configuration: SecurityConfiguration(
                apiKey: trimmedKey,
                isLoopbackBind: isLoopback
            )
        )
        self.state = ServerState(
            configuration: configuration,
            configurationStore: configurationStore,
            managementEnabled: resolvedManagement,
            promptCachingAllowed: promptCachingAllowed,
            initialPhase: backendLoader == nil ? .unloaded : .starting,
            systemMemoryProvider: systemMemoryProvider
        )
    }

    // MARK: - Lifecycle

    /// Starts listening on the configured host and port, optionally installing an initial backend or loading asynchronously.
    @discardableResult
    public func start(
        initialBackend: (any InferenceBackend)? = nil,
        loadInBackground: Bool = true
    ) async throws -> ServerAddress {
        if let transport, let address = await transport.address() {
            return address
        }

        let capturedState = state
        let capturedSecurity = security
        let reloadHandler: ManagementRoutes.ModelReloadHandler? = if backendLoader == nil {
            nil
        } else {
            { @Sendable [weak self] config in
                _ = await self?.scheduleModelLoad(configuration: config)
            }
        }

        let httpTransport = HTTPTransport(
            host: host,
            port: port,
            maxConcurrentConnections: maxConcurrentConnections,
            maxRequestBodyBytes: maxRequestBodyBytes
        ) { request, sseWriter in
            await Self.routeRequest(
                request,
                state: capturedState,
                security: capturedSecurity,
                sseWriter: sseWriter,
                onModelReload: reloadHandler
            )
        }

        let address = try await httpTransport.start()
        self.transport = httpTransport
        await state.setBoundAddress(address)

        if let initialBackend {
            let config = await state.currentConfiguration()
            await state.installBackend(initialBackend, configuration: config)
        } else if backendLoader != nil {
            let config = await state.currentConfiguration()
            if loadInBackground {
                scheduleModelLoad(configuration: config)
            } else {
                await performModelLoad(configuration: config)
            }
        }

        return address
    }

    /// Returns the actual bound address when running, or `nil` when stopped.
    public func boundAddress() async -> ServerAddress? {
        await transport?.address()
    }

    /// Gracefully stops the HTTP transport, cancels any in-flight model load, and closes the active backend.
    public func stop() async {
        loadTask?.cancel()
        loadTask = nil

        if let transport {
            await transport.stop()
            self.transport = nil
        }

        if let backend = await state.activeBackend() {
            await backend.close()
        }
    }

    /// Schedules an asynchronous model load/swap, cancelling any prior in-flight load.
    public func scheduleModelLoad(configuration: AnvilConfiguration) {
        loadTask?.cancel()
        loadTask = Task { [weak self] in
            await self?.performModelLoad(configuration: configuration)
        }
    }

    // MARK: - Internal Model Loading

    private func performModelLoad(configuration: AnvilConfiguration) async {
        guard let backendLoader else { return }

        await state.setPhase(.loading, error: nil, targetModel: configuration.model)
        let capturedState = state
        do {
            let loaded = try await backendLoader(configuration) { progress in
                await capturedState.updateDownload(progress)
            }
            if Task.isCancelled {
                await loaded.close()
                return
            }
            await state.installBackend(loaded, configuration: configuration)
        } catch {
            if !Task.isCancelled {
                await state.setPhase(.error, error: error.localizedDescription, targetModel: nil)
            }
        }
    }

    // MARK: - HTTP Router

    private static func routeRequest(
        _ request: HTTPRequest,
        state: ServerState,
        security: SecurityMiddleware,
        sseWriter: SSEStreamWriter,
        onModelReload: ManagementRoutes.ModelReloadHandler?
    ) async -> HTTPHandlerResult {
        let corsHeaders: [(String, String)]
        switch security.evaluate(request) {
        case .respond(let immediate):
            return .response(immediate)
        case .allow(let headers):
            corsHeaders = headers
        }

        let method = request.method
        let path = normalizePath(request.path)

        // Inference & Tokenization Routes
        if method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") {
            let result = await OpenAIProtocol.handleChatCompletions(
                request: request,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
            return appendCORS(result, headers: corsHeaders)
        }

        if method == "POST" && (path == "/v1/responses" || path == "/responses") {
            let result = await OpenAIProtocol.handleResponses(
                request: request,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
            return appendCORS(result, headers: corsHeaders)
        }

        if method == "POST" && (path == "/v1/messages" || path == "/messages") {
            let result = await AnthropicProtocol.handleMessages(
                request: request,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
            return appendCORS(result, headers: corsHeaders)
        }

        if method == "GET" && path == "/v1/models" {
            let response = await OpenAIProtocol.handleModels(state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if method == "POST" && (path == "/tokenize" || path == "/v1/tokenize") {
            let response = await ManagementRoutes.handleTokenize(request: request, state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if method == "POST" && (path == "/detokenize" || path == "/v1/detokenize") {
            let response = await ManagementRoutes.handleDetokenize(request: request, state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        // Health, Telemetry & Management Routes
        if method == "GET" && path == "/health" {
            let response = await ManagementRoutes.handleHealth(state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if method == "GET" && path == "/v1/status" {
            let response = await ManagementRoutes.handleStatus(state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if path == "/v1/capacity" {
            if method == "GET" {
                return .response((await ManagementRoutes.handleGetCapacity(state: state)).appendingHeaders(corsHeaders))
            }
            if method == "POST" {
                return .response((await ManagementRoutes.handlePostCapacity(request: request, state: state)).appendingHeaders(corsHeaders))
            }
            return .response(methodNotAllowed().appendingHeaders(corsHeaders))
        }

        if method == "POST" && path == "/v1/cache/clear" {
            let response = await ManagementRoutes.handleClearCache(state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if path == "/v1/settings" {
            if method == "GET" {
                return .response((await ManagementRoutes.handleGetSettings(state: state)).appendingHeaders(corsHeaders))
            }
            if method == "PATCH" || method == "POST" {
                return .response((await ManagementRoutes.handlePatchSettings(request: request, state: state)).appendingHeaders(corsHeaders))
            }
            return .response(methodNotAllowed().appendingHeaders(corsHeaders))
        }

        if method == "POST" && (path == "/v1/models/load" || path == "/v1/model/load") {
            let response = await ManagementRoutes.handleModelLoad(
                request: request,
                state: state,
                onModelReload: onModelReload
            )
            return .response(response.appendingHeaders(corsHeaders))
        }

        if method == "POST" && (path == "/v1/models/unload" || path == "/v1/model/unload") {
            let response = await ManagementRoutes.handleModelUnload(state: state)
            return .response(response.appendingHeaders(corsHeaders))
        }

        if path == "/v1/profiles" {
            if method == "GET" {
                return .response((await ManagementRoutes.handleGetProfiles(state: state)).appendingHeaders(corsHeaders))
            }
            if method == "POST" {
                return .response((await ManagementRoutes.handlePostProfiles(request: request, state: state)).appendingHeaders(corsHeaders))
            }
            return .response(methodNotAllowed().appendingHeaders(corsHeaders))
        }

        if path.hasPrefix("/v1/profiles/") {
            let suffix = String(path.dropFirst("/v1/profiles/".count))
            if suffix.hasSuffix("/apply") {
                let rawId = String(suffix.dropLast("/apply".count))
                let decodedId = rawId.removingPercentEncoding ?? rawId
                if method == "POST" && !decodedId.isEmpty && !decodedId.contains("/") {
                    let response = await ManagementRoutes.handleApplyProfile(
                        id: decodedId,
                        state: state,
                        onModelReload: onModelReload
                    )
                    return .response(response.appendingHeaders(corsHeaders))
                }
            } else if !suffix.isEmpty && !suffix.contains("/") {
                let decodedId = suffix.removingPercentEncoding ?? suffix
                if method == "DELETE" {
                    let response = await ManagementRoutes.handleDeleteProfile(id: decodedId, state: state)
                    return .response(response.appendingHeaders(corsHeaders))
                }
            }
        }

        return .response(
            HTTPResponse.error(
                status: 404,
                type: "not_found",
                message: "No route matches \(method) \(path)."
            ).appendingHeaders(corsHeaders)
        )
    }

    private static func normalizePath(_ rawPath: String) -> String {
        guard rawPath.count > 1, rawPath.hasSuffix("/") else {
            return rawPath
        }
        return String(rawPath.dropLast())
    }

    private static func appendCORS(_ result: HTTPHandlerResult, headers: [(String, String)]) -> HTTPHandlerResult {
        switch result {
        case .response(let response):
            return .response(response.appendingHeaders(headers))
        case .streamed:
            return .streamed
        }
    }

    private static func methodNotAllowed() -> HTTPResponse {
        .error(status: 405, type: "method_not_allowed", message: "HTTP method not allowed for this endpoint.")
    }
}
