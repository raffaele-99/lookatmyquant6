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
        XCTAssertEqual(ids, ["claude-code", "codex-cli", "openai-python", "curl", "browser-chat"])

        let claude = snippets.first { $0.id == "claude-code" }
        XCTAssertTrue(claude?.code.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:5267") == true)
        XCTAssertTrue(claude?.code.contains("Qwen4-35B-A3B-LookAtMyQuant-14.0GB") == true)

        let codex = snippets.first { $0.id == "codex-cli" }
        XCTAssertTrue(codex?.code.contains("http://127.0.0.1:5267/v1") == true)
        XCTAssertTrue(codex?.code.contains("wire_api = \"responses\"") == true)

        let openai = snippets.first { $0.id == "openai-python" }
        XCTAssertTrue(openai?.code.contains("base_url=\"http://127.0.0.1:5267/v1\"") == true)

        let browser = snippets.first { $0.id == "browser-chat" }
        XCTAssertEqual(browser?.code, "http://127.0.0.1:5267/")
    }

    func testNormalizesWildcardHostToLoopback() {
        let snippets = ClientSnippets.all(host: "0.0.0.0", port: 9100, modelId: "test-model")
        let browser = snippets.first { $0.id == "browser-chat" }
        XCTAssertEqual(browser?.code, "http://127.0.0.1:9100/")

        let ipv6Wildcard = ClientSnippets.all(host: "::", port: 9100, modelId: "test-model")
        XCTAssertEqual(ipv6Wildcard.first { $0.id == "browser-chat" }?.code, "http://[::1]:9100/")

        let ipv6Loopback = ClientSnippets.all(host: "::1", port: 9100, modelId: "test-model")
        XCTAssertEqual(ipv6Loopback.first { $0.id == "browser-chat" }?.code, "http://[::1]:9100/")
        XCTAssertTrue(ipv6Loopback.first { $0.id == "codex-cli" }?.code.contains("http://[::1]:9100/v1") == true)

        var cfg = AppConfig(host: "::", port: 9100)
        XCTAssertEqual(cfg.apiBaseURLString, "http://[::1]:9100/v1")
        cfg.host = "::1"
        XCTAssertEqual(cfg.apiBaseURLString, "http://[::1]:9100/v1")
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
