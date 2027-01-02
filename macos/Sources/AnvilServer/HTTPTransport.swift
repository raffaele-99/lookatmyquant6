import Darwin
import Foundation

// MARK: - HTTP Request & Response Models

/// Parsed HTTP/1.1 request received by `HTTPTransport`.
public struct HTTPRequest: Sendable {
    /// Uppercased HTTP method (for example, `"GET"`, `"POST"`, `"DELETE"`).
    public let method: String

    /// Raw request target including optional query string (for example, `"/v1/status?foo=1"`).
    public let target: String

    /// Path component without query string (for example, `"/v1/status"`).
    public let path: String

    /// Decoded query parameters extracted from `target`.
    public let queryItems: [String: String]

    /// HTTP protocol version string (for example, `"HTTP/1.1"`).
    public let version: String

    /// Lowercased HTTP header map.
    public let headers: [String: String]

    /// Request body payload bytes.
    public let body: Data

    /// Remote peer IP address string.
    public let remoteAddress: String

    /// Returns `true` when the TCP peer connected over a loopback interface (`127.0.0.1` or `::1`).
    public let isLoopbackPeer: Bool

    /// Creates an `HTTPRequest`.
    public init(
        method: String,
        target: String,
        path: String,
        queryItems: [String: String] = [:],
        version: String = "HTTP/1.1",
        headers: [String: String] = [:],
        body: Data = Data(),
        remoteAddress: String = "127.0.0.1",
        isLoopbackPeer: Bool = true
    ) {
        self.method = method
        self.target = target
        self.path = path
        self.queryItems = queryItems
        self.version = version
        self.headers = headers
        self.body = body
        self.remoteAddress = remoteAddress
        self.isLoopbackPeer = isLoopbackPeer
    }

    /// Case-insensitive header lookup.
    public func header(_ name: String) -> String? {
        headers[name.lowercased()]
    }
}

/// Complete HTTP/1.1 response serialized by `HTTPTransport`.
public struct HTTPResponse: Sendable {
    /// HTTP status code (for example, `200`, `404`, `503`).
    public let statusCode: Int

    /// Additional response headers.
    public let headers: [(String, String)]

    /// Response payload bytes.
    public let body: Data

    /// Creates an `HTTPResponse`.
    public init(
        statusCode: Int,
        headers: [(String, String)] = [],
        body: Data = Data()
    ) {
        self.statusCode = statusCode
        self.headers = headers
        self.body = body
    }

    /// Returns a copy of this response with `extraHeaders` appended.
    public func appendingHeaders(_ extraHeaders: [(String, String)]) -> HTTPResponse {
        guard !extraHeaders.isEmpty else { return self }
        return HTTPResponse(
            statusCode: statusCode,
            headers: headers + extraHeaders,
            body: body
        )
    }

    /// Builds a JSON HTTP response from any `Encodable` value.
    public static func json<T: Encodable>(
        status: Int = 200,
        _ value: T,
        extraHeaders: [(String, String)] = []
    ) -> HTTPResponse {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        do {
            let data = try encoder.encode(value)
            return jsonData(status: status, data: data, extraHeaders: extraHeaders)
        } catch {
            return .error(status: 500, type: "internal_error", message: "JSON encoding failed: \(error.localizedDescription)")
        }
    }

    /// Builds a JSON HTTP response from already-serialized JSON bytes.
    public static func jsonData(
        status: Int = 200,
        data: Data,
        extraHeaders: [(String, String)] = []
    ) -> HTTPResponse {
        var hdrs: [(String, String)] = [("Content-Type", "application/json; charset=utf-8")]
        hdrs.append(contentsOf: extraHeaders)
        return HTTPResponse(statusCode: status, headers: hdrs, body: data)
    }

    /// Builds a structured JSON error response compatible with OpenAI and Anthropic clients.
    public static func error(
        status: Int,
        type: String,
        message: String,
        extraHeaders: [(String, String)] = []
    ) -> HTTPResponse {
        let payload: [String: Any] = [
            "type": "error",
            "error": [
                "type": type,
                "message": message,
            ],
        ]
        let data = (try? JSONSerialization.data(withJSONObject: payload, options: [.withoutEscapingSlashes]))
            ?? Data("{\"error\":{\"type\":\"\(type)\",\"message\":\"\(message)\"}}".utf8)
        return jsonData(status: status, data: data, extraHeaders: extraHeaders)
    }

    /// Standard HTTP/1.1 reason phrase for common status codes.
    public static func reasonPhrase(for statusCode: Int) -> String {
        switch statusCode {
        case 200: return "OK"
        case 201: return "Created"
        case 202: return "Accepted"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 409: return "Conflict"
        case 413: return "Payload Too Large"
        case 429: return "Too Many Requests"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 503: return "Service Unavailable"
        default: return "OK"
        }
    }
}

/// Outcome of handling an `HTTPRequest`: either a buffered response or a completed SSE stream.
public enum HTTPHandlerResult: Sendable {
    /// Transport writes the complete buffered HTTP response.
    case response(HTTPResponse)
    /// Handler streamed directly to the `SSEStreamWriter`.
    case streamed
}

/// Bound network endpoint returned when `HTTPTransport` starts listening.
public struct ServerAddress: Equatable, Sendable {
    /// Bound host string.
    public let host: String

    /// Actual listening TCP port (useful when binding ephemeral port `0`).
    public let port: Int

    /// Base loopback/local HTTP URL string.
    public var baseURLString: String {
        let formattedHost = host.contains(":") && !host.hasPrefix("[") ? "[\(host)]" : host
        return "http://\(formattedHost):\(port)"
    }

    /// Creates a bound server address.
    public init(host: String, port: Int) {
        self.host = host
        self.port = port
    }
}

/// Errors thrown by `HTTPTransport` during socket setup or bind.
public enum HTTPTransportError: Error, LocalizedError, Equatable, Sendable {
    /// Creating a POSIX socket failed.
    case socketCreationFailed(errnoCode: Int32, reason: String)
    /// Binding to the requested host and port failed.
    case bindFailed(host: String, port: Int, errnoCode: Int32, reason: String)
    /// Calling `listen(2)` failed.
    case listenFailed(errnoCode: Int32, reason: String)
    /// The provided bind host address could not be parsed.
    case invalidBindHost(String)

    public var errorDescription: String? {
        switch self {
        case .socketCreationFailed(let code, let reason):
            return "Failed to create socket (errno \(code)): \(reason)"
        case .bindFailed(let host, let port, let code, let reason):
            return "Failed to bind \(host):\(port) (errno \(code)): \(reason)"
        case .listenFailed(let code, let reason):
            return "Failed to listen on socket (errno \(code)): \(reason)"
        case .invalidBindHost(let host):
            return "Invalid bind host address: \(host)"
        }
    }
}

// MARK: - SSE Stream Writer

/// Actor managing immediate, flushed Server-Sent Events (SSE) writes directly over a POSIX socket.
public actor SSEStreamWriter {
    private let fd: Int32
    private var headersSent: Bool = false
    private var clientDisconnected: Bool = false

    internal init(fd: Int32) {
        self.fd = fd
    }

    /// Returns `true` after a peer disconnect (`EPIPE` / `ECONNRESET` / `POLLHUP`) is observed.
    public var isDisconnected: Bool {
        clientDisconnected
    }

    /// Sends the HTTP/1.1 SSE response headers once with `text/event-stream` and no-buffering headers.
    @discardableResult
    public func sendHeaders(
        statusCode: Int = 200,
        extraHeaders: [(String, String)] = []
    ) -> Bool {
        guard !headersSent, !clientDisconnected else { return !clientDisconnected }
        headersSent = true

        var headerText = "HTTP/1.1 \(statusCode) \(HTTPResponse.reasonPhrase(for: statusCode))\r\n"
        headerText += "Content-Type: text/event-stream; charset=utf-8\r\n"
        headerText += "Cache-Control: no-cache, no-transform\r\n"
        headerText += "Connection: close\r\n"
        headerText += "X-Accel-Buffering: no\r\n"
        for (key, value) in extraHeaders {
            headerText += "\(key): \(value)\r\n"
        }
        headerText += "\r\n"

        return writeRaw(Data(headerText.utf8))
    }

    /// Emits a single unnamed SSE data frame (`data: <payload>\n\n`).
    @discardableResult
    public func sendData(_ payload: String) -> Bool {
        if !headersSent {
            guard sendHeaders() else { return false }
        }
        guard !clientDisconnected else { return false }
        let frame = "data: \(payload)\n\n"
        return writeRaw(Data(frame.utf8))
    }

    /// Emits a named SSE event frame (`event: <event>\ndata: <payload>\n\n`).
    @discardableResult
    public func sendEvent(event: String, data payload: String) -> Bool {
        if !headersSent {
            guard sendHeaders() else { return false }
        }
        guard !clientDisconnected else { return false }
        let frame = "event: \(event)\ndata: \(payload)\n\n"
        return writeRaw(Data(frame.utf8))
    }

    /// Emits an SSE keepalive comment (`: <comment>\n\n`).
    @discardableResult
    public func sendComment(_ comment: String) -> Bool {
        if !headersSent {
            guard sendHeaders() else { return false }
        }
        guard !clientDisconnected else { return false }
        let frame = ": \(comment)\n\n"
        return writeRaw(Data(frame.utf8))
    }

    /// Writes raw bytes directly to the socket, handling `EINTR`, `EAGAIN`, and peer disconnect.
    @discardableResult
    public func writeRaw(_ data: Data) -> Bool {
        guard !clientDisconnected else { return false }
        let ok = SocketIO.writeAll(fd: fd, data: data)
        if !ok {
            clientDisconnected = true
        }
        return ok
    }
}

// MARK: - Pure Swift 6 POSIX BSD Socket HTTP/1.1 Transport

/// High-performance, zero-dependency Swift 6 HTTP/1.1 + SSE server built directly on Darwin POSIX sockets.
public actor HTTPTransport {
    /// Request handler closure invoked for every parsed HTTP request.
    public typealias RequestHandler = @Sendable (HTTPRequest, SSEStreamWriter) async -> HTTPHandlerResult

    /// Configured bind host address.
    public let host: String

    /// Configured bind port (`0` selects an ephemeral OS port).
    public let requestedPort: Int

    /// Maximum number of simultaneous active TCP connections.
    public let maxConcurrentConnections: Int

    /// Maximum allowed HTTP request body size in bytes.
    public let maxRequestBodyBytes: Int

    /// Maximum allowed HTTP header block size in bytes.
    public static let maxHeaderBytes = 64 * 1024

    private let handler: RequestHandler
    private var listenFD: Int32 = -1
    private var wakeupReadFD: Int32 = -1
    private var wakeupWriteFD: Int32 = -1
    private var boundAddress: ServerAddress?
    private var acceptTask: Task<Void, Never>?
    private var activeConnections: Int = 0
    private var isRunning: Bool = false

    /// Creates an `HTTPTransport` server.
    public init(
        host: String = "127.0.0.1",
        port: Int = 5267,
        maxConcurrentConnections: Int = 64,
        maxRequestBodyBytes: Int = 4 * 1024 * 1024,
        handler: @escaping RequestHandler
    ) {
        self.host = host
        self.requestedPort = port
        self.maxConcurrentConnections = max(1, maxConcurrentConnections)
        self.maxRequestBodyBytes = max(1024, maxRequestBodyBytes)
        self.handler = handler
    }

    /// Binds the listening socket and starts the asynchronous accept loop.
    @discardableResult
    public func start() throws -> ServerAddress {
        if let boundAddress, isRunning {
            return boundAddress
        }

        // Ignore SIGPIPE process-wide in addition to SO_NOSIGPIPE on each socket.
        _ = Darwin.signal(SIGPIPE, SIG_IGN)

        let (fd, actualPort) = try Self.createAndBindListenSocket(host: host, port: requestedPort)

        var pipeFDs: [Int32] = [-1, -1]
        if Darwin.pipe(&pipeFDs) == 0 {
            Self.setNonBlocking(pipeFDs[0])
            Self.setNonBlocking(pipeFDs[1])
            wakeupReadFD = pipeFDs[0]
            wakeupWriteFD = pipeFDs[1]
        }

        listenFD = fd
        isRunning = true
        let address = ServerAddress(host: host, port: actualPort)
        boundAddress = address

        let capturedListenFD = fd
        let capturedWakeupReadFD = wakeupReadFD

        acceptTask = Task.detached(priority: .userInitiated) { [weak self] in
            await Self.runAcceptLoop(
                transport: self,
                listenFD: capturedListenFD,
                wakeupReadFD: capturedWakeupReadFD
            )
        }

        return address
    }

    /// Returns the actual bound address if the transport is running.
    public func address() -> ServerAddress? {
        boundAddress
    }

    /// Gracefully stops accepting new connections and closes the listening socket.
    public func stop() async {
        guard isRunning else { return }
        isRunning = false

        // Wake the blocking poll(2) accept loop immediately.
        if wakeupWriteFD >= 0 {
            var byte: UInt8 = 1
            _ = Darwin.write(wakeupWriteFD, &byte, 1)
        }

        let task = acceptTask
        acceptTask = nil
        await task?.value

        if listenFD >= 0 {
            Darwin.close(listenFD)
            listenFD = -1
        }
        if wakeupReadFD >= 0 {
            Darwin.close(wakeupReadFD)
            wakeupReadFD = -1
        }
        if wakeupWriteFD >= 0 {
            Darwin.close(wakeupWriteFD)
            wakeupWriteFD = -1
        }
        boundAddress = nil
    }

    // MARK: - Connection Slot Accounting

    private func tryAcquireConnectionSlot() -> Bool {
        guard isRunning, activeConnections < maxConcurrentConnections else {
            return false
        }
        activeConnections += 1
        return true
    }

    private func releaseConnectionSlot() {
        activeConnections = max(0, activeConnections - 1)
    }

    private func acceptConnection(clientFD: Int32, remoteAddress: String, isLoopbackPeer: Bool) {
        guard tryAcquireConnectionSlot() else {
            let busyResponse = HTTPResponse.error(
                status: 503,
                type: "server_busy",
                message: "Maximum concurrent connections exceeded."
            )
            _ = SocketIO.writeResponse(fd: clientFD, response: busyResponse)
            Darwin.close(clientFD)
            return
        }

        let requestHandler = handler
        let maxBody = maxRequestBodyBytes

        Task.detached(priority: .userInitiated) { [weak self] in
            defer {
                Darwin.close(clientFD)
            }
            await Self.handleClientConnection(
                clientFD: clientFD,
                remoteAddress: remoteAddress,
                isLoopbackPeer: isLoopbackPeer,
                maxBodyBytes: maxBody,
                handler: requestHandler
            )
            await self?.releaseConnectionSlot()
        }
    }

    // MARK: - Accept & Connection Loops

    private static func runAcceptLoop(
        transport: HTTPTransport?,
        listenFD: Int32,
        wakeupReadFD: Int32
    ) async {
        while !Task.isCancelled {
            guard let transport else { break }

            var pollFDs: [pollfd] = [
                pollfd(fd: listenFD, events: Int16(POLLIN), revents: 0),
            ]
            if wakeupReadFD >= 0 {
                pollFDs.append(pollfd(fd: wakeupReadFD, events: Int16(POLLIN), revents: 0))
            }

            let ready = pollFDs.withUnsafeMutableBufferPointer { buffer -> Int32 in
                guard let base = buffer.baseAddress else { return 0 }
                return Darwin.poll(base, nfds_t(buffer.count), 250)
            }

            if ready < 0 {
                if errno == EINTR {
                    continue
                }
                break
            }

            if pollFDs.count > 1 && (pollFDs[1].revents & Int16(POLLIN | POLLHUP | POLLERR)) != 0 {
                break
            }

            if ready == 0 {
                let stillRunning = await transport.isRunning
                if !stillRunning {
                    break
                }
                continue
            }

            if (pollFDs[0].revents & Int16(POLLERR | POLLHUP | POLLNVAL)) != 0 {
                break
            }

            if (pollFDs[0].revents & Int16(POLLIN)) != 0 {
                while true {
                    var storage = sockaddr_storage()
                    var storageLen = socklen_t(MemoryLayout<sockaddr_storage>.size)
                    let clientFD = withUnsafeMutablePointer(to: &storage) { ptr in
                        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                            Darwin.accept(listenFD, addrPtr, &storageLen)
                        }
                    }

                    if clientFD < 0 {
                        if errno == EAGAIN || errno == EWOULDBLOCK {
                            break
                        }
                        if errno == EINTR {
                            continue
                        }
                        break
                    }

                    configureClientSocket(clientFD)
                    let (peerAddr, isLoopback) = extractPeerAddress(storage)
                    await transport.acceptConnection(
                        clientFD: clientFD,
                        remoteAddress: peerAddr,
                        isLoopbackPeer: isLoopback
                    )
                }
            }
        }
    }

    private static func handleClientConnection(
        clientFD: Int32,
        remoteAddress: String,
        isLoopbackPeer: Bool,
        maxBodyBytes: Int,
        handler: RequestHandler
    ) async {
        switch SocketIO.readHTTPRequest(
            fd: clientFD,
            remoteAddress: remoteAddress,
            isLoopbackPeer: isLoopbackPeer,
            maxHeaderBytes: maxHeaderBytes,
            maxBodyBytes: maxBodyBytes
        ) {
        case .success(let request):
            let sseWriter = SSEStreamWriter(fd: clientFD)
            let result = await handler(request, sseWriter)
            switch result {
            case .response(let response):
                _ = SocketIO.writeResponse(fd: clientFD, response: response)
            case .streamed:
                break
            }

        case .failure(let parseError):
            switch parseError {
            case .closed:
                break
            case .payloadTooLarge:
                _ = SocketIO.writeResponse(
                    fd: clientFD,
                    response: .error(
                        status: 413,
                        type: "payload_too_large",
                        message: "Request body exceeds maximum allowed size."
                    )
                )
            case .malformed(let detail):
                _ = SocketIO.writeResponse(
                    fd: clientFD,
                    response: .error(
                        status: 400,
                        type: "invalid_request_error",
                        message: detail
                    )
                )
            }
        }
    }

    // MARK: - Socket Setup Helpers

    private static func createAndBindListenSocket(host: String, port: Int) throws -> (Int32, Int) {
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedHost = (trimmed.isEmpty || trimmed == "localhost") ? "127.0.0.1" : trimmed
        let strippedIPv6 = resolvedHost.hasPrefix("[") && resolvedHost.hasSuffix("]")
            ? String(resolvedHost.dropFirst().dropLast())
            : resolvedHost

        var ipv4Addr = in_addr()
        var ipv6Addr = in6_addr()

        if inet_pton(AF_INET, strippedIPv6, &ipv4Addr) == 1 {
            let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard fd >= 0 else {
                let code = errno
                throw HTTPTransportError.socketCreationFailed(errnoCode: code, reason: String(cString: strerror(code)))
            }

            configureListenSocket(fd)

            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = UInt16(clamping: port).bigEndian
            addr.sin_addr = ipv4Addr

            let bindResult = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                    Darwin.bind(fd, addrPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            if bindResult != 0 {
                let code = errno
                Darwin.close(fd)
                throw HTTPTransportError.bindFailed(
                    host: host,
                    port: port,
                    errnoCode: code,
                    reason: String(cString: strerror(code))
                )
            }

            if Darwin.listen(fd, 128) != 0 {
                let code = errno
                Darwin.close(fd)
                throw HTTPTransportError.listenFailed(errnoCode: code, reason: String(cString: strerror(code)))
            }

            var bound = sockaddr_in()
            var boundLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            _ = withUnsafeMutablePointer(to: &bound) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                    Darwin.getsockname(fd, addrPtr, &boundLen)
                }
            }
            return (fd, Int(UInt16(bigEndian: bound.sin_port)))
        }

        if inet_pton(AF_INET6, strippedIPv6, &ipv6Addr) == 1 {
            let fd = Darwin.socket(AF_INET6, SOCK_STREAM, 0)
            guard fd >= 0 else {
                let code = errno
                throw HTTPTransportError.socketCreationFailed(errnoCode: code, reason: String(cString: strerror(code)))
            }

            configureListenSocket(fd)

            var addr = sockaddr_in6()
            addr.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            addr.sin6_family = sa_family_t(AF_INET6)
            addr.sin6_port = UInt16(clamping: port).bigEndian
            addr.sin6_addr = ipv6Addr

            let bindResult = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                    Darwin.bind(fd, addrPtr, socklen_t(MemoryLayout<sockaddr_in6>.size))
                }
            }
            if bindResult != 0 {
                let code = errno
                Darwin.close(fd)
                throw HTTPTransportError.bindFailed(
                    host: host,
                    port: port,
                    errnoCode: code,
                    reason: String(cString: strerror(code))
                )
            }

            if Darwin.listen(fd, 128) != 0 {
                let code = errno
                Darwin.close(fd)
                throw HTTPTransportError.listenFailed(errnoCode: code, reason: String(cString: strerror(code)))
            }

            var bound = sockaddr_in6()
            var boundLen = socklen_t(MemoryLayout<sockaddr_in6>.size)
            _ = withUnsafeMutablePointer(to: &bound) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { addrPtr in
                    Darwin.getsockname(fd, addrPtr, &boundLen)
                }
            }
            return (fd, Int(UInt16(bigEndian: bound.sin6_port)))
        }

        throw HTTPTransportError.invalidBindHost(host)
    }

    private static func configureListenSocket(_ fd: Int32) {
        var one: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        setNonBlocking(fd)
    }

    private static func configureClientSocket(_ fd: Int32) {
        let flags = fcntl(fd, F_GETFL, 0)
        if flags >= 0 {
            _ = fcntl(fd, F_SETFL, flags & ~O_NONBLOCK)
        }
        var one: Int32 = 1
        _ = setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        var timeout = timeval(tv_sec: 30, tv_usec: 0)
        _ = setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    }

    private static func setNonBlocking(_ fd: Int32) {
        let flags = fcntl(fd, F_GETFL, 0)
        if flags >= 0 {
            _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        }
    }

    private static func extractPeerAddress(_ storage: sockaddr_storage) -> (String, Bool) {
        var copy = storage
        var buffer = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))

        if Int32(copy.ss_family) == AF_INET {
            let ip: String = withUnsafePointer(to: &copy) { ptr in
                ptr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { inPtr in
                    var addr = inPtr.pointee.sin_addr
                    guard inet_ntop(AF_INET, &addr, &buffer, socklen_t(buffer.count)) != nil else {
                        return "unknown"
                    }
                    let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                    return String(decoding: bytes, as: UTF8.self)
                }
            }
            return (ip, ip == "127.0.0.1")
        }

        if Int32(copy.ss_family) == AF_INET6 {
            let ip: String = withUnsafePointer(to: &copy) { ptr in
                ptr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { in6Ptr in
                    var addr = in6Ptr.pointee.sin6_addr
                    guard inet_ntop(AF_INET6, &addr, &buffer, socklen_t(buffer.count)) != nil else {
                        return "unknown"
                    }
                    let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                    return String(decoding: bytes, as: UTF8.self)
                }
            }
            let loopback = ip == "::1" || ip == "::ffff:127.0.0.1"
            return (ip, loopback)
        }

        return ("unknown", false)
    }
}

// MARK: - Low-Level Socket HTTP Parser & Writer

private enum HTTPParseError: Error {
    case closed
    case payloadTooLarge
    case malformed(String)
}

private enum SocketIO {
    private static let headerDelimiter = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n

    static func writeResponse(fd: Int32, response: HTTPResponse) -> Bool {
        var headerText = "HTTP/1.1 \(response.statusCode) \(HTTPResponse.reasonPhrase(for: response.statusCode))\r\n"
        var hasContentLength = false
        var hasConnection = false
        for (key, value) in response.headers {
            let lower = key.lowercased()
            if lower == "content-length" { hasContentLength = true }
            if lower == "connection" { hasConnection = true }
            headerText += "\(key): \(value)\r\n"
        }
        if !hasContentLength {
            headerText += "Content-Length: \(response.body.count)\r\n"
        }
        if !hasConnection {
            headerText += "Connection: close\r\n"
        }
        headerText += "\r\n"

        var wire = Data(headerText.utf8)
        wire.append(response.body)
        return writeAll(fd: fd, data: wire)
    }

    static func writeAll(fd: Int32, data: Data) -> Bool {
        guard !data.isEmpty else { return true }
        return data.withUnsafeBytes { rawBuffer -> Bool in
            guard let baseAddress = rawBuffer.baseAddress else { return true }
            var offset = 0
            let total = rawBuffer.count

            while offset < total {
                let written = Darwin.write(fd, baseAddress.advanced(by: offset), total - offset)
                if written > 0 {
                    offset += written
                    continue
                }
                if written == 0 {
                    return false
                }
                let code = errno
                if code == EINTR {
                    continue
                }
                if code == EAGAIN || code == EWOULDBLOCK {
                    var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                    let ready = Darwin.poll(&pfd, 1, 5000)
                    if ready <= 0 || (pfd.revents & Int16(POLLERR | POLLHUP | POLLNVAL)) != 0 {
                        return false
                    }
                    continue
                }
                return false
            }
            return true
        }
    }

    static func readHTTPRequest(
        fd: Int32,
        remoteAddress: String,
        isLoopbackPeer: Bool,
        maxHeaderBytes: Int,
        maxBodyBytes: Int
    ) -> Result<HTTPRequest, HTTPParseError> {
        var buffer = Data()
        buffer.reserveCapacity(4096)
        var chunk = [UInt8](repeating: 0, count: 16_384)
        var headerEndRange: Range<Data.Index>?

        // 1. Read until \r\n\r\n header terminator.
        while headerEndRange == nil {
            let bytesRead = readChunk(fd: fd, into: &chunk)
            if bytesRead == 0 {
                return buffer.isEmpty ? .failure(.closed) : .failure(.malformed("Unexpected EOF before HTTP headers completed."))
            }
            if bytesRead < 0 {
                return .failure(.closed)
            }
            buffer.append(contentsOf: chunk.prefix(bytesRead))
            if let range = buffer.range(of: headerDelimiter) {
                headerEndRange = range
                break
            }
            if buffer.count > maxHeaderBytes {
                return .failure(.malformed("HTTP headers exceed maximum size."))
            }
        }

        guard let headerEnd = headerEndRange else {
            return .failure(.malformed("Missing HTTP header terminator."))
        }

        let headerData = buffer[..<headerEnd.lowerBound]
        guard let headerString = String(data: headerData, encoding: .utf8) else {
            return .failure(.malformed("Invalid UTF-8 in HTTP headers."))
        }

        let lines = headerString.components(separatedBy: "\r\n")
        guard let requestLine = lines.first, !requestLine.isEmpty else {
            return .failure(.malformed("Empty HTTP request line."))
        }

        let requestParts = requestLine.split(separator: " ", omittingEmptySubsequences: false)
        guard requestParts.count == 3 else {
            return .failure(.malformed("Malformed HTTP request line."))
        }

        let method = String(requestParts[0]).uppercased()
        let target = String(requestParts[1])
        let version = String(requestParts[2])
        guard version.hasPrefix("HTTP/") else {
            return .failure(.malformed("Unsupported HTTP version."))
        }

        var headers: [String: String] = [:]
        for line in lines.dropFirst() where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                return .failure(.malformed("Malformed HTTP header line."))
            }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if let existing = headers[key] {
                headers[key] = "\(existing), \(value)"
            } else {
                headers[key] = value
            }
        }

        var bodyBuffer = Data(buffer[headerEnd.upperBound...])

        // 2. Read body according to Transfer-Encoding: chunked or Content-Length.
        let body: Data
        if let transferEncoding = headers["transfer-encoding"]?.lowercased(),
           transferEncoding.contains("chunked")
        {
            switch readChunkedBody(fd: fd, initial: bodyBuffer, maxBodyBytes: maxBodyBytes) {
            case .success(let decoded):
                body = decoded
            case .failure(let err):
                return .failure(err)
            }
        } else if let contentLengthRaw = headers["content-length"] {
            guard let contentLength = Int(contentLengthRaw), contentLength >= 0 else {
                return .failure(.malformed("Invalid Content-Length header."))
            }
            if contentLength > maxBodyBytes {
                return .failure(.payloadTooLarge)
            }
            while bodyBuffer.count < contentLength {
                let bytesRead = readChunk(fd: fd, into: &chunk)
                if bytesRead <= 0 {
                    return .failure(.malformed("Unexpected EOF while reading request body."))
                }
                bodyBuffer.append(contentsOf: chunk.prefix(bytesRead))
                if bodyBuffer.count > maxBodyBytes {
                    return .failure(.payloadTooLarge)
                }
            }
            body = Data(bodyBuffer.prefix(contentLength))
        } else {
            body = Data()
        }

        let (path, queryItems) = parseTarget(target)

        return .success(
            HTTPRequest(
                method: method,
                target: target,
                path: path,
                queryItems: queryItems,
                version: version,
                headers: headers,
                body: body,
                remoteAddress: remoteAddress,
                isLoopbackPeer: isLoopbackPeer
            )
        )
    }

    private static func readChunk(fd: Int32, into buffer: inout [UInt8]) -> Int {
        while true {
            let n = buffer.withUnsafeMutableBytes { raw -> ssize_t in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.read(fd, base, raw.count)
            }
            if n < 0 {
                let code = errno
                if code == EINTR {
                    continue
                }
                if code == EAGAIN || code == EWOULDBLOCK {
                    var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                    let ready = Darwin.poll(&pfd, 1, 30_000)
                    if ready > 0 && (pfd.revents & Int16(POLLIN)) != 0 {
                        continue
                    }
                    return -1
                }
            }
            return Int(n)
        }
    }

    private static func readChunkedBody(
        fd: Int32,
        initial: Data,
        maxBodyBytes: Int
    ) -> Result<Data, HTTPParseError> {
        var raw = initial
        var decoded = Data()
        var chunk = [UInt8](repeating: 0, count: 16_384)
        let crlf = Data([0x0D, 0x0A])

        func ensureBytes(_ needed: Int) -> Bool {
            while raw.count < needed {
                let n = readChunk(fd: fd, into: &chunk)
                if n <= 0 { return false }
                raw.append(contentsOf: chunk.prefix(n))
            }
            return true
        }

        while true {
            var lineRange = raw.range(of: crlf)
            while lineRange == nil {
                let n = readChunk(fd: fd, into: &chunk)
                if n <= 0 {
                    return .failure(.malformed("Incomplete chunked transfer encoding."))
                }
                raw.append(contentsOf: chunk.prefix(n))
                lineRange = raw.range(of: crlf)
            }

            guard let foundLine = lineRange else {
                return .failure(.malformed("Malformed chunk size line."))
            }

            let sizeLine = String(decoding: raw[..<foundLine.lowerBound], as: UTF8.self)
            let hexPart = sizeLine.split(separator: ";").first?.trimmingCharacters(in: .whitespaces) ?? ""
            guard let chunkSize = Int(hexPart, radix: 16), chunkSize >= 0 else {
                return .failure(.malformed("Invalid chunk size in chunked body."))
            }

            raw.removeSubrange(raw.startIndex..<foundLine.upperBound)

            if chunkSize == 0 {
                return .success(decoded)
            }

            if decoded.count + chunkSize > maxBodyBytes {
                return .failure(.payloadTooLarge)
            }

            guard ensureBytes(chunkSize + 2) else {
                return .failure(.malformed("Unexpected EOF in chunked body."))
            }

            decoded.append(raw.prefix(chunkSize))
            raw.removeSubrange(raw.startIndex..<(raw.startIndex + chunkSize + 2))
        }
    }

    private static func parseTarget(_ target: String) -> (path: String, queryItems: [String: String]) {
        guard let question = target.firstIndex(of: "?") else {
            return (target, [:])
        }
        let path = String(target[..<question])
        let queryString = String(target[target.index(after: question)...])
        var items: [String: String] = [:]
        for pair in queryString.split(separator: "&") {
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            guard let rawKey = parts.first, !rawKey.isEmpty else { continue }
            let key = String(rawKey).removingPercentEncoding ?? String(rawKey)
            let rawVal = parts.count > 1 ? String(parts[1]) : ""
            let val = rawVal.removingPercentEncoding ?? rawVal
            items[key] = val
        }
        return (path, items)
    }
}
