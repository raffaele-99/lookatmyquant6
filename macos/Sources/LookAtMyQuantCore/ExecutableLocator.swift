import Foundation

/// Locates the `lamq6` executable across configured, repo-local, user-local, Homebrew, and shell PATH locations.
public enum ExecutableLocator {
    public struct DiscoveryResult: Equatable, Sendable {
        public let path: String
        public let source: String

        public init(path: String, source: String) {
            self.path = path
            self.source = source
        }
    }

    public static func locate(
        configuredPath: String?,
        bundleURL: URL? = Bundle.main.bundleURL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AppPaths.homeDirectory(),
        includeLoginShell: Bool = true
    ) -> DiscoveryResult? {
        // 1. Explicit user-configured path in config.json
        if let configuredPath, !configuredPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let expanded = AppPaths.expandPath(configuredPath, home: home)
            if isExecutable(at: expanded) {
                return DiscoveryResult(path: expanded, source: "Configured")
            }
        }

        // 2. Sibling or parent repository `.venv/bin/lamq6` relative to bundle / executable
        for candidate in relativeVenvCandidates(startingAt: bundleURL) {
            if isExecutable(at: candidate) {
                return DiscoveryResult(path: candidate, source: "Local .venv")
            }
        }

        // 3. Standard macOS installation prefixes (never hardcoding user names)
        let standardCandidates: [(path: String, source: String)] = [
            (home.appendingPathComponent(".local/bin/lamq6").path, "~/.local/bin"),
            ("/opt/homebrew/bin/lamq6", "Homebrew"),
            ("/usr/local/bin/lamq6", "/usr/local/bin"),
        ]
        for candidate in standardCandidates {
            if isExecutable(at: candidate.path) {
                return DiscoveryResult(path: candidate.path, source: candidate.source)
            }
        }

        // 4. Process PATH entries
        if let pathEnv = environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let candidate = URL(fileURLWithPath: String(dir), isDirectory: true)
                    .appendingPathComponent("lamq6")
                    .path
                if isExecutable(at: candidate) {
                    return DiscoveryResult(path: candidate, source: "PATH")
                }
            }
        }

        // 5. Login-shell fallback (`zsh -lc 'command -v lamq6'`)
        if includeLoginShell, let shellPath = locateViaLoginShell(), isExecutable(at: shellPath) {
            return DiscoveryResult(path: shellPath, source: "Login Shell")
        }

        return nil
    }

    public static func isExecutable(at path: String) -> Bool {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir), !isDir.boolValue else {
            return false
        }
        return FileManager.default.isExecutableFile(atPath: path)
    }

    /// Walks up from `bundleURL` (and current working directory) looking for `.venv/bin/lamq6`.
    public static func relativeVenvCandidates(startingAt bundleURL: URL?) -> [String] {
        var candidates: [String] = []
        var visited = Set<String>()

        func appendParents(of startURL: URL) {
            var current = startURL.standardizedFileURL
            for _ in 0..<6 {
                let venvBin = current
                    .appendingPathComponent(".venv", isDirectory: true)
                    .appendingPathComponent("bin", isDirectory: true)
                    .appendingPathComponent("lamq6", isDirectory: false)
                    .path
                if visited.insert(venvBin).inserted {
                    candidates.append(venvBin)
                }
                let parent = current.deletingLastPathComponent()
                if parent.path == current.path {
                    break
                }
                current = parent
            }
        }

        if let bundleURL {
            appendParents(of: bundleURL)
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        appendParents(of: cwd)
        return candidates
    }

    private static func locateViaLoginShell() -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/zsh")
        process.arguments = ["-lc", "command -v lamq6"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()

        do {
            try process.run()
        } catch {
            return nil
        }

        let deadline = Date().addingTimeInterval(2.0)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if process.isRunning {
            process.terminate()
            return nil
        }
        guard process.terminationStatus == 0 else { return nil }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let output = String(decoding: data, as: UTF8.self)
            .split(whereSeparator: \.isNewline)
            .last
            .map(String.init)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let output, output.hasPrefix("/") else { return nil }
        return output
    }
}
