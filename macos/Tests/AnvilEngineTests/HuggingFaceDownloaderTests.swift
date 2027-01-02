import AnvilCore
import Foundation
import Testing
import os

@testable import AnvilEngine

/// An isolated Hub fixture. Every response depends only on its request.
private final class HubFixture: URLProtocol {
    static let commit = String(repeating: "a", count: 40)

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url, let client else { return }
        let path = url.path
        let sha = Self.commit
        var headers: [String: String] = [:]
        var status = 200
        let body: String
        if request.value(forHTTPHeaderField: "Authorization") != "Bearer fixture" {
            status = 401
            body = ""
        } else if path.hasSuffix("/revision/main") {
            body = #"{"sha":"\#(sha)"}"#
        } else if path.contains("/tree/") {
            if path.contains("/unsafe/") {
                body = #"[{"type":"file","path":"../outside","size":2}]"#
            } else if url.query()?.contains("cursor=") == true {
                body = #"[{"type":"file","path":"layers/shard 1.safetensors","size":6}]"#
            } else {
                headers["Link"] = "<\(url.absoluteString)&cursor=second>; rel=\"next\""
                body = """
                    [{"type":"directory","path":"layers","size":0},
                     {"type":"file","path":"config.json","size":2}]
                    """
            }
        } else if path.hasSuffix("/resolve/\(sha)/config.json") {
            body = "{}"
        } else if path.hasSuffix("/resolve/\(sha)/layers/shard 1.safetensors") {
            let range = request.value(forHTTPHeaderField: "Range")
            if path.contains("/restart/"), range == "bytes=3-" {
                body = "abcdef"
            } else if path.contains("/short/") {
                body = "abc"
            } else if range == "bytes=3-" {
                status = 206
                headers["Content-Range"] = path.contains("/wrong/") ? "bytes 2-5/6" : "bytes 3-5/6"
                body = "def"
            } else {
                status = 400
                body = ""
            }
        } else {
            status = 404
            body = ""
        }

        let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: headers)!
        client.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client.urlProtocol(self, didLoad: Data(body.utf8))
        client.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite
struct HuggingFaceDownloaderTests {
    private func downloader() -> HuggingFaceDownloader {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [HubFixture.self]
        return HuggingFaceDownloader(session: URLSession(configuration: config), environment: ["HF_TOKEN": "fixture"])
    }

    @Test(arguments: ["resume", "restart"])
    func resumesOrRestartsAndReportsProgress(scenario: String) async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let repository = root.appending(path: "hub/models--org--\(scenario)")
        let snapshot = repository.appending(path: "snapshots/\(HubFixture.commit)")
        try FileManager.default.createDirectory(
            at: snapshot.appending(path: "layers"), withIntermediateDirectories: true)
        let file = snapshot.appending(path: "layers/shard 1.safetensors")
        let partial = file.appendingPathExtension("incomplete")
        try Data("abc".utf8).write(to: partial)

        let updates = OSAllocatedUnfairLock(initialState: [DownloadStatus]())
        let destination = try await downloader().resolve(
            config: AnvilConfiguration(model: "org/\(scenario)", hfHome: root.path)
        ) { status in
            updates.withLock { $0.append(status) }
        }
        #expect(destination.path == snapshot.path)
        #expect(try Data(contentsOf: file) == Data("abcdef".utf8))
        #expect(!FileManager.default.fileExists(atPath: partial.path))
        #expect(try String(contentsOf: repository.appending(path: "refs/main"), encoding: .utf8) == HubFixture.commit)
        let events = updates.withLock { $0 }
        #expect(
            events.contains { $0.active && $0.completedBytes == 5 && $0.currentFile == "layers/shard 1.safetensors" })
        #expect(events.last == DownloadStatus(active: false, completedBytes: 8, totalBytes: 8))
    }

    @Test
    func awaitsFinalProgressBeforeReturning() async throws {
        actor Observer {
            var last: DownloadStatus?

            func record(_ status: DownloadStatus) async {
                await Task.yield()
                last = status
            }
        }
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let snapshot = root.appending(path: "hub/models--org--resume/snapshots/\(HubFixture.commit)")
        let layers = snapshot.appending(path: "layers")
        try FileManager.default.createDirectory(at: layers, withIntermediateDirectories: true)
        try Data("abc".utf8).write(to: layers.appending(path: "shard 1.safetensors.incomplete"))

        let observer = Observer()
        let resolved = try await downloader().resolveWithProgress(
            config: AnvilConfiguration(model: "org/resume", hfHome: root.path)
        ) { status in
            await observer.record(status)
        }
        #expect(resolved.path == snapshot.path)
        #expect(await observer.last == DownloadStatus(active: false, completedBytes: 8, totalBytes: 8))
    }

    @Test(arguments: ["wrong", "short"])
    func doesNotPublishInvalidResponse(scenario: String) async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let repository = root.appending(path: "hub/models--org--\(scenario)")
        let layers = repository.appending(path: "snapshots/\(HubFixture.commit)/layers")
        try FileManager.default.createDirectory(at: layers, withIntermediateDirectories: true)
        let file = layers.appending(path: "shard 1.safetensors")
        let partial = file.appendingPathExtension("incomplete")
        if scenario == "wrong" { try Data("abc".utf8).write(to: partial) }
        await #expect(throws: URLError.self) {
            try await downloader().download(repoID: "org/\(scenario)", hfHome: root)
        }
        #expect(!FileManager.default.fileExists(atPath: file.path))
        #expect(!FileManager.default.fileExists(atPath: repository.appending(path: "refs/main").path))
        #expect(try Data(contentsOf: partial) == Data("abc".utf8))
    }

    @Test
    func rejectsTraversalBeforeWritingFiles() async {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        await #expect(throws: AnvilEngineError.self) {
            try await downloader().download(repoID: "org/unsafe", hfHome: root)
        }
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test
    func resolvesCachedSnapshotOffline() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let repository = root.appending(path: "hub/models--org--offline")
        let snapshot = repository.appending(path: "snapshots/\(HubFixture.commit)")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: repository.appending(path: "refs"), withIntermediateDirectories: true)
        try Data(HubFixture.commit.utf8).write(to: repository.appending(path: "refs/main"))
        try Data("{}".utf8).write(to: snapshot.appending(path: "config.json"))
        try Data([1]).write(to: snapshot.appending(path: "model.safetensors"))
        let model = try await downloader().resolve(config: AnvilConfiguration(model: "org/offline", hfHome: root.path))
        #expect(model.path == snapshot.path)
    }
}
