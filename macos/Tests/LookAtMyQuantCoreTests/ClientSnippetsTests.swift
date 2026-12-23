import Foundation
import LookAtMyQuantCore
import XCTest

final class ClientSnippetsTests: XCTestCase {
    func testGeneratesAllClientSnippetsWithExpectedEndpoints() {
        let snippets = ClientSnippets.all(
            host: "127.0.0.1",
            port: AppConfig.defaultPort,
            modelId: "Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
        )
        let ids = Set(snippets.map(\.id))
        XCTAssertEqual(ids, ["claude-code", "codex-cli", "openai-python", "curl"])

        let claude = snippets.first { $0.id == "claude-code" }
        XCTAssertTrue(claude?.code.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:5267") == true)
        XCTAssertTrue(claude?.code.contains("Qwen4-35B-A3B-LookAtMyQuant-14.0GB") == true)

        let codex = snippets.first { $0.id == "codex-cli" }
        XCTAssertTrue(codex?.code.contains("http://127.0.0.1:5267/v1") == true)
        XCTAssertTrue(codex?.code.contains("wire_api = \"responses\"") == true)

        let openai = snippets.first { $0.id == "openai-python" }
        XCTAssertTrue(openai?.code.contains("base_url=\"http://127.0.0.1:5267/v1\"") == true)

        let curl = snippets.first { $0.id == "curl" }
        XCTAssertTrue(curl?.code.hasPrefix("curl http://127.0.0.1:5267/v1/chat/completions ") == true)
    }

    func testNormalizesWildcardHostToLoopback() {
        for (host, loopback) in [("0.0.0.0", "127.0.0.1"), ("::", "[::1]"), ("::1", "[::1]")] {
            let config = AppConfig(host: host, port: 9100)
            let base = "http://\(loopback):9100"
            XCTAssertEqual(config.apiBaseURLString, "\(base)/v1")
            let snippets = ClientSnippets.all(host: host, port: config.port, modelId: "test-model")
            for snippet in snippets {
                let expected = snippet.id == "claude-code" ? base : config.apiBaseURLString
                XCTAssertTrue(snippet.code.contains(expected), "\(snippet.id) should use \(expected)")
            }
        }
    }

    func testExecutableLocatorFindsConfiguredExecutable() throws {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("lamq6-exec-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempDir) }
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)

        let fakeBin = tempDir.appendingPathComponent("lamq6")
        try Data("#!/bin/sh\necho ok\n".utf8).write(to: fakeBin)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeBin.path)

        let found = ExecutableLocator.locate(
            configuredPath: fakeBin.path,
            bundleURL: nil,
            environment: [:],
            home: tempDir,
            includeLoginShell: false
        )
        XCTAssertEqual(found?.path, fakeBin.path)
        XCTAssertEqual(found?.source, "Configured")
    }
}
