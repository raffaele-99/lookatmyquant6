import AnvilCore
import Darwin
import Foundation
import os

/// Resolves local models and downloads immutable Hub snapshots directly to configured storage.
public struct HuggingFaceDownloader: Sendable {
    /// Receives cumulative file progress on the download queue.
    public typealias ProgressHandler = @Sendable (DownloadStatus) -> Void

    private static let origin = URL(string: "https://huggingface.co")!
    private let session: URLSession
    private let token: String?
    private let home: String?

    /// Creates a downloader with optional Hub credentials from `HF_TOKEN`.
    public init(
        session: URLSession = URLSession(configuration: .ephemeral),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        self.session = session
        token = environment["HF_TOKEN"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        home = environment["HF_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Resolves a local directory or a cached Hub snapshot before starting a new download.
    ///
    /// Downloads require an explicit cache location in the configuration or `HF_HOME`.
    public func resolve(
        config: AnvilConfiguration,
        onDownloadProgress: ProgressHandler? = nil
    ) async throws -> URL {
        try Task.checkCancellation()
        let model = config.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let path = AnvilPaths.expandPath(model)
        var directory: ObjCBool = false
        if FileManager.default.fileExists(atPath: path, isDirectory: &directory) {
            guard directory.boolValue else { throw AnvilEngineError.checkpointNotFound(path) }
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        let explicit = (config.hfHome ?? home ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let cache = ModelCatalog.resolvedHuggingFaceHome(configuredHfHome: explicit, environment: [:])
        let repository = try Self.repository(model, in: cache)
        if let snapshot = Self.cachedSnapshot(in: repository) {
            return snapshot
        }
        guard !explicit.isEmpty else {
            throw AnvilEngineError.internalError(
                "Configure Hugging Face storage or HF_HOME before downloading \(model).")
        }
        return try await download(repoID: model, hfHome: cache, onDownloadProgress: onDownloadProgress)
    }

    /// Delivers progress in order without blocking URLSession while the caller updates its actor.
    ///
    /// Coalesce pending updates for slow observers. Drain the final status before returning.
    func resolveWithProgress(
        config: AnvilConfiguration,
        onDownloadProgress: @Sendable (DownloadStatus) async -> Void
    ) async throws -> URL {
        let (updates, continuation) = AsyncStream<DownloadStatus>.makeStream(bufferingPolicy: .bufferingNewest(1))
        @Sendable func resolveDirectory() async throws -> URL {
            defer { continuation.finish() }
            return try await resolve(config: config) { continuation.yield($0) }
        }
        async let directory = resolveDirectory()
        for await status in updates {
            await onDownloadProgress(status)
        }
        return try await directory
    }

    /// Downloads one revision and publishes its reference after all files arrive.
    ///
    /// A repeated call resumes interrupted files from their last written byte.
    public func download(
        repoID: String,
        hfHome: URL,
        revision: String = "main",
        onDownloadProgress: ProgressHandler? = nil
    ) async throws -> URL {
        let repository = try Self.repository(repoID, in: hfHome)
        guard Self.validName(revision), hfHome.isFileURL else { throw URLError(.badURL) }
        if let volume = VolumeInspector.externalVolumeRoot(for: hfHome.path),
            !VolumeInspector.isMountPointMounted(volume.mountRoot)
        {
            throw AnvilEngineError.internalError("Mount the configured Hugging Face storage volume before downloading.")
        }

        let api = Self.origin.appending(path: "api/models/\(repoID)")
        let (info, _) = try await metadata(at: api.appending(path: "revision/\(revision)"))
        let commit = try JSONDecoder().decode(Revision.self, from: info).sha
        guard Self.validCommit(commit) else { throw URLError(.badServerResponse) }
        let files = try await tree(at: api.appending(path: "tree/\(commit)"))
        let total = try files.reduce(Int64.zero) { sum, file in
            guard file.size >= 0, file.size <= .max - sum else { throw URLError(.badServerResponse) }
            return sum + file.size
        }
        let snapshot = repository.appending(path: "snapshots/\(commit)", directoryHint: .isDirectory)
        let source = Self.origin.appending(path: "\(repoID)/resolve/\(commit)")
        let manager = FileManager.default
        try manager.createDirectory(at: hfHome, withIntermediateDirectories: true)
        try Self.createDirectory(snapshot, under: hfHome)
        var completed: Int64 = 0
        defer {
            onDownloadProgress?(DownloadStatus(active: false, completedBytes: completed, totalBytes: total))
        }
        for file in files {
            try Task.checkCancellation()
            let destination = snapshot.appending(path: file.path)
            let progress: @Sendable (Int64) -> Void = { [completed] bytes in
                onDownloadProgress?(
                    DownloadStatus(
                        active: true,
                        completedBytes: completed + bytes,
                        totalBytes: total,
                        currentFile: file.path
                    ))
            }
            try Self.createDirectory(destination.deletingLastPathComponent(), under: snapshot)
            if Self.fileSize(destination) != file.size {
                let partial = destination.appendingPathExtension("incomplete")
                do {
                    try await transfer(
                        from: source.appending(path: file.path), to: partial,
                        expected: file.size, progress: progress
                    )
                    try Task.checkCancellation()
                    // Both paths share the snapshot directory, so rename is atomic.
                    guard rename(partial.path, destination.path) == 0 else {
                        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                    }
                } catch {
                    completed += min(Self.fileSize(partial) ?? 0, file.size)
                    throw error
                }
            }
            progress(file.size)
            completed += file.size
        }
        try Task.checkCancellation()
        let refs = repository.appending(path: "refs", directoryHint: .isDirectory)
        try Self.createDirectory(refs, under: hfHome)
        try Data(commit.utf8).write(to: refs.appending(path: revision), options: .atomic)
        return snapshot
    }

    private struct Revision: Decodable {
        let sha: String
    }

    private struct Entry: Decodable {
        let type: String
        let path: String
        let size: Int64
    }

    private func request(_ url: URL) -> URLRequest {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        if let token, !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    private func metadata(at url: URL) async throws -> (Data, HTTPURLResponse) {
        let (data, response) = try await session.data(for: request(url))
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        guard http.statusCode == 200 else { throw Self.httpError(http) }
        return (data, http)
    }

    private func tree(at endpoint: URL) async throws -> [Entry] {
        var page: URL? = endpoint.appending(queryItems: [URLQueryItem(name: "recursive", value: "true")])
        var visited = Set<URL>()
        var names = Set<String>()
        var files: [Entry] = []
        while let url = page {
            guard visited.insert(url).inserted else { throw URLError(.badServerResponse) }
            let (data, http) = try await metadata(at: url)
            for file in try JSONDecoder().decode([Entry].self, from: data) where file.type == "file" {
                let components = file.path.split(separator: "/", omittingEmptySubsequences: false)
                guard components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }),
                    !file.path.contains("\\"), !file.path.utf8.contains(0),
                    !file.path.lowercased().hasSuffix(".incomplete"),
                    names.insert(file.path.lowercased()).inserted
                else {
                    throw AnvilEngineError.invalidManifest("Unsafe or duplicate Hub path")
                }
                files.append(file)
            }
            page = nil
            for link in (http.value(forHTTPHeaderField: "Link") ?? "").split(separator: ",")
            where link.contains("rel=\"next\"") {
                guard let start = link.firstIndex(of: "<"), let end = link.firstIndex(of: ">"), start < end,
                    let next = URL(string: String(link[link.index(after: start)..<end]), relativeTo: url)?.absoluteURL,
                    next.scheme == endpoint.scheme, next.host == endpoint.host, next.port == endpoint.port,
                    next.user == nil, next.password == nil, next.path == endpoint.path
                else { throw URLError(.badServerResponse) }
                page = next
            }
        }
        guard !files.isEmpty else { throw URLError(.zeroByteResource) }
        return files
    }

    fileprivate static func httpError(_ response: HTTPURLResponse) -> AnvilEngineError {
        let guidance = [401, 403].contains(response.statusCode) ? " Check repository access and HF_TOKEN." : ""
        return .internalError("Hugging Face returned HTTP \(response.statusCode).\(guidance)")
    }

    private static func validName(_ name: String) -> Bool {
        !name.isEmpty && !name.hasPrefix(".") && !name.contains("..") && !name.contains("--")
            && name.utf8.allSatisfy { byte in
                (48...57).contains(byte) || (65...90).contains(byte) || (97...122).contains(byte)
                    || byte == 45 || byte == 46 || byte == 95
            }
    }

    private static func validCommit(_ name: String) -> Bool {
        (name.count == 40 || name.count == 64) && name.allSatisfy(\.isHexDigit)
    }

    private static func repository(_ id: String, in home: URL) throws -> URL {
        let parts = id.components(separatedBy: "/")
        guard parts.count == 2, parts.allSatisfy(validName) else {
            throw AnvilEngineError.checkpointNotFound(id)
        }
        let hub = home.lastPathComponent == "hub" ? home : home.appending(path: "hub")
        return hub.appending(path: "models--" + parts.joined(separator: "--"), directoryHint: .isDirectory)
    }

    private static func cachedSnapshot(in repository: URL) -> URL? {
        guard let ref = try? String(contentsOf: repository.appending(path: "refs/main"), encoding: .utf8),
            validCommit(ref.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return nil }
        let commit = ref.trimmingCharacters(in: .whitespacesAndNewlines)
        let snapshot = repository.appending(path: "snapshots/\(commit)", directoryHint: .isDirectory)
        let manifest = snapshot.appending(path: ModelCatalog.glimmerManifestFile)
        if let data = try? Data(contentsOf: manifest),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let shards = json["shards"] as? [String]
        {
            var required = shards + ["config.json", "tokenizer.json"]
            if let hot = (json["hot_embed"] as? [String: Any])?["file"] as? String {
                required.append(hot)
            }
            if let draft = json["dflash2"] as? [String: Any], draft["enabled"] as? Bool == true {
                required += ["config_file", "weights_file", "shortlist_file"].compactMap { draft[$0] as? String }
            }
            guard required.allSatisfy({ fileSize(snapshot.appending(path: $0)) != nil }) else { return nil }
        } else {
            guard let paths = try? FileManager.default.contentsOfDirectory(atPath: snapshot.path),
                paths.contains("config.json") || paths.contains("manifest.json"),
                paths.contains(where: { $0.hasSuffix(".safetensors") })
            else { return nil }
        }
        return snapshot
    }

    private static func fileSize(_ url: URL) -> Int64? {
        var info = stat()
        guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
        return info.st_size
    }

    private static func createDirectory(_ directory: URL, under root: URL) throws {
        var current = root
        for component in directory.pathComponents.dropFirst(root.pathComponents.count) {
            current.append(component: component, directoryHint: .isDirectory)
            var info = stat()
            if lstat(current.path, &info) == 0 {
                guard info.st_mode & S_IFMT == S_IFDIR else { throw CocoaError(.fileWriteNoPermission) }
            } else {
                try FileManager.default.createDirectory(at: current, withIntermediateDirectories: false)
            }
        }
    }

    private func transfer(
        from source: URL, to partial: URL, expected: Int64,
        progress: @escaping @Sendable (Int64) -> Void
    ) async throws {
        let flags = O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_EXLOCK | O_NONBLOCK
        let descriptor = open(partial.path, flags, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1 else {
            throw CocoaError(.fileWriteNoPermission)
        }
        if info.st_size > expected { try handle.truncate(atOffset: 0) }
        let offset = Int64(try handle.seekToEnd())
        progress(offset)
        guard offset < expected else { return }
        var request = request(source)
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset > 0 {
            request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }
        let task = session.dataTask(with: request)
        let sink = HubFileSink(handle: handle, expected: expected, offset: offset, progress: progress)
        task.delegate = sink
        try await sink.run(task)
    }
}

/// Streams URLSession chunks to the target volume without staging a second copy in system temporary storage.
private final class HubFileSink: NSObject, URLSessionDataDelegate {
    private struct State {
        var continuation: CheckedContinuation<Void, Error>?
        var error: Error?
        var received: Int64
    }

    private let handle: FileHandle
    private let expected: Int64
    private let progress: @Sendable (Int64) -> Void
    private let state: OSAllocatedUnfairLock<State>

    init(handle: FileHandle, expected: Int64, offset: Int64, progress: @escaping @Sendable (Int64) -> Void) {
        self.handle = handle
        self.expected = expected
        self.progress = progress
        state = OSAllocatedUnfairLock(initialState: State(received: offset))
    }

    func run(_ task: URLSessionDataTask) async throws {
        do {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                    state.withLock { state in
                        guard !Task.isCancelled else {
                            task.cancel()
                            continuation.resume(throwing: CancellationError())
                            return
                        }
                        state.continuation = continuation
                        task.resume()
                    }
                }
            } onCancel: {
                if self.state.withLock({ $0.continuation != nil }) { task.cancel() }
            }
        } catch {
            try Task.checkCancellation()
            throw error
        }
    }

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
    ) {
        do {
            guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
            try state.withLock { state in
                switch http.statusCode {
                case 200:
                    // A server can ignore Range and send the entire file.
                    try handle.truncate(atOffset: 0)
                    try handle.seek(toOffset: 0)
                    state.received = 0
                case 206:
                    let range = "bytes \(state.received)-\(expected - 1)/\(expected)"
                    guard http.value(forHTTPHeaderField: "Content-Range") == range else {
                        throw URLError(.badServerResponse)
                    }
                default:
                    throw HuggingFaceDownloader.httpError(http)
                }
            }
            completionHandler(.allow)
        } catch {
            state.withLock { $0.error = error }
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do {
            let count = try state.withLock { state in
                if let error = state.error { throw error }
                guard Int64(data.count) <= expected - state.received else { throw URLError(.dataLengthExceedsMaximum) }
                try handle.write(contentsOf: data)
                state.received += Int64(data.count)
                return state.received
            }
            progress(count)
        } catch {
            state.withLock { $0.error = error }
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let result = state.withLock { state in
            defer { state.continuation = nil }
            return (state.continuation, state.error ?? error, state.received)
        }
        if let error = result.1 {
            result.0?.resume(throwing: error)
        } else if result.2 != expected {
            result.0?.resume(throwing: URLError(.networkConnectionLost))
        } else {
            result.0?.resume()
        }
    }
}
