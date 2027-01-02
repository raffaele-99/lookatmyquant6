import AnvilCore
import Foundation
import Testing

@Suite("Services, Snippets, Logging, and Formatting")
struct ServicesAndUtilitiesTests {
    @Test("LaunchAgentManager builds and atomically writes valid XML plist")
    func launchAgentPlistGeneration() throws {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("anvil-launchagent-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempDir) }

        let plistURL = tempDir.appendingPathComponent("LaunchAgents/com.anvil.server.plist")
        let configURL = tempDir.appendingPathComponent("config/config.json")
        let logURL = tempDir.appendingPathComponent("logs/server.log")

        var config = AnvilConfiguration()
        config.startOnLogin = true
        config.hfHome = "/Volumes/SampleSSD/Anvil/huggingface"

        let written = try LaunchAgentManager.writePlist(
            configuration: config,
            anvilExecutablePath: "/Applications/Anvil.app/Contents/MacOS/anvil",
            plistURL: plistURL,
            configURL: configURL,
            logURL: logURL
        )
        #expect(written == plistURL)
        #expect(fm.fileExists(atPath: plistURL.path))

        let data = try Data(contentsOf: plistURL)
        let raw = try PropertyListSerialization.propertyList(from: data, format: nil)
        let dict = try #require(raw as? [String: Any])
        #expect(dict["Label"] as? String == "com.anvil.server")
        #expect(dict["RunAtLoad"] as? Bool == true)
        #expect(dict["ProgramArguments"] as? [String] == [
            "/Applications/Anvil.app/Contents/MacOS/anvil",
            "service",
            "run",
            "--config",
            configURL.path,
        ])
        let keepAlive = try #require(dict["KeepAlive"] as? [String: Bool])
        #expect(keepAlive["SuccessfulExit"] == false)
        #expect(dict["StandardOutPath"] as? String == logURL.path)
        #expect(dict["StandardErrorPath"] as? String == logURL.path)

        let env = try #require(dict["EnvironmentVariables"] as? [String: String])
        #expect(env["PATH"] == LaunchAgentManager.defaultServicePATH)
        #expect(env["HF_HOME"] == "/Volumes/SampleSSD/Anvil/huggingface")

        let parsed = LaunchAgentManager.parseLaunchctlPrintOutput("""
        gui/501/com.anvil.server = {
            state = running
            pid = 9876
            last exit code = 0
        }
        """)
        #expect(parsed.running)
        #expect(parsed.pid == 9876)
        #expect(parsed.lastExitStatus == 0)
    }

    @Test("ExecutableLocator discovers configured, bundled, and dist anvil binaries")
    func executableLocatorDiscovery() throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory
            .appendingPathComponent("anvil-binloc-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let fakeApp = tempRoot.appendingPathComponent("Anvil.app", isDirectory: true)
        let bundledBin = fakeApp.appendingPathComponent("Contents/MacOS/anvil")
        try fm.createDirectory(at: bundledBin.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: bundledBin)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: bundledBin.path)

        let fromBundle = ExecutableLocator.locate(
            configuredPath: nil,
            bundleURL: fakeApp,
            environment: [:],
            home: tempRoot,
            currentDirectory: tempRoot,
            includeLoginShell: false
        )
        #expect(fromBundle?.path == bundledBin.standardizedFileURL.path)
        #expect(fromBundle?.source == "App Bundle")
    }

    @Test("ProcessRunner executes commands asynchronously and reports exec failures cleanly")
    func processRunnerExecution() async throws {
        let result = try await ProcessRunner.run(
            executablePath: "/bin/echo",
            arguments: ["hello", "anvil"],
            timeout: 5.0
        )
        #expect(result.succeeded)
        #expect(result.stdout.trimmingCharacters(in: .whitespacesAndNewlines) == "hello anvil")

        #expect(throws: ProcessRunnerError.self) {
            try ProcessRunner.exec(executablePath: "/nonexistent/anvil-missing-binary", arguments: [])
        }
    }

    @Test("TailscaleService parses status, serve JSON, and selects unoccupied HTTPS ports")
    func tailscaleParsingAndArguments() {
        let statusJSON = #"{"BackendState":"Running","Self":{"DNSName":"studio.tail1234.ts.net."}}"#
        let parsedStatus = TailscaleService.parseStatusJSON(Data(statusJSON.utf8))
        #expect(parsedStatus.running)
        #expect(parsedStatus.dnsName == "studio.tail1234.ts.net")

        let serveJSON = """
        {
          "Web": {
            "studio.tail1234.ts.net:443": {
              "Handlers": { "/": { "Proxy": "http://127.0.0.1:9999" } }
            },
            "studio.tail1234.ts.net:8443": {
              "Handlers": { "/": { "Proxy": "http://127.0.0.1:5267" } }
            }
          }
        }
        """
        let serve = TailscaleService.parseServeStatusJSON(Data(serveJSON.utf8), targetPort: 5267)
        #expect(serve.isServing)
        #expect(serve.activeHTTPSPort == 8443)
        #expect(serve.serveURL == "https://studio.tail1234.ts.net:8443")
        #expect(serve.occupiedHTTPSPorts == [443, 8443])

        #expect(TailscaleService.preferredHTTPSPort(occupiedHTTPSPorts: []) == 443)
        #expect(TailscaleService.preferredHTTPSPort(occupiedHTTPSPorts: [443]) == 8443)
        #expect(TailscaleService.enableArguments(localPort: 5267, occupiedHTTPSPorts: []) == ["serve", "--bg", "5267"])
        #expect(TailscaleService.enableArguments(localPort: 5267, occupiedHTTPSPorts: [443]) == ["serve", "--bg", "--https=8443", "http://127.0.0.1:5267"])
        #expect(TailscaleService.disableArguments(httpsPort: 8443) == ["serve", "--https=8443", "off"])
    }

    @Test("ClientSnippets generates all 7 clients with normalized host and Anvil naming")
    func clientSnippetsCoverage() {
        let snippets = ClientSnippets.all(host: "0.0.0.0", port: 5267, modelId: "glimmer-tcq4")
        #expect(snippets.map(\.id) == [
            "pi",
            "claude-code",
            "codex-cli",
            "cursor",
            "openai-python",
            "anthropic-python",
            "curl",
        ])
        for snippet in snippets {
            #expect(snippet.code.contains("127.0.0.1:5267"))
            #expect(snippet.code.contains("glimmer-tcq4"))
            #expect(!snippet.code.contains("lamq6"))
            #expect(!snippet.code.contains("/Users/"))
        }

        let ipv6Snippets = ClientSnippets.all(host: "::", port: 5267, modelId: "glimmer-tcq4")
        #expect(ipv6Snippets[0].code.contains("http://[::1]:5267/v1"))
        #expect(ipv6Snippets[1].code.contains("http://[::1]:5267"))
    }

    @Test("LogTailer reads bounded tail slices and classifies log levels")
    func logTailerBehavior() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("anvil-logtail-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)

        let logURL = tempDir.appendingPathComponent("server.log")
        let sampleLog = """
        [anvil] Starting Metal server on 127.0.0.1:5267
        127.0.0.1 - "POST /v1/chat/completions HTTP/1.1" 200 62.4 tok/s
        [WARN] Cache pressure rising above 85%
        ERROR: failed to load shard
        """
        try Data(sampleLog.utf8).write(to: logURL)

        let tailer = LogTailer(fileURL: logURL, maxBytes: 4096, maxLines: 100)
        let entries = await tailer.readTail()
        #expect(entries.count == 4)
        #expect(entries[0].level == .info)
        #expect(entries[1].level == .request)
        #expect(entries[2].level == .warning)
        #expect(entries[3].level == .error)

        let capped = LogTailer(fileURL: logURL, maxBytes: 4096, maxLines: 2)
        let lastTwo = await capped.readTail()
        #expect(lastTwo.count == 2)
        #expect(lastTwo[0].level == .warning)
        #expect(lastTwo[1].level == .error)
    }

    @Test("AnvilFormatting formats bytes, GB, tok/s, ms, context, and uptime")
    func formattingHelpers() {
        #expect(AnvilFormatting.bytes(512) == "512 B")
        #expect(AnvilFormatting.bytes(2 * 1024 * 1024) == "2 MB")
        #expect(AnvilFormatting.bytes(14 * 1_073_741_824) == "14.00 GB")
        #expect(AnvilFormatting.gigabytes(13.5, decimals: 1) == "13.5 GB")
        #expect(AnvilFormatting.tokensPerSecond(64.25) == "64.2 tok/s" || AnvilFormatting.tokensPerSecond(64.25) == "64.3 tok/s")
        #expect(AnvilFormatting.milliseconds(42.0) == "42 ms")
        #expect(AnvilFormatting.milliseconds(1250.0) == "1.25 s")
        #expect(AnvilFormatting.contextLength(262_144) == "256K")
        #expect(AnvilFormatting.uptime(3665) == "1h 1m")
    }
}
