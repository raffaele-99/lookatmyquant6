import Foundation

/// Locates the compiled native `anvil` CLI executable across configured, app-bundle, dist, user, Homebrew, and PATH locations.
public enum ExecutableLocator {
    /// Name of the native Anvil CLI executable.
    public static let executableName = "anvil"

    /// Located executable path paired with a human-readable discovery source label.
    public struct DiscoveryResult: Equatable, Sendable {
        /// Standardized filesystem path to the executable.
        public let path: String

        /// Label identifying where the binary was discovered (for example, `"App Bundle"` or `"Configured"`).
        public let source: String

        /// Creates a discovery result.
        public init(path: String, source: String) {
            self.path = path
            self.source = source
        }
    }

    /// Searches candidate locations in priority order for an executable `anvil` binary.
    public static func locate(
        configuredPath: String?,
        bundleURL: URL? = Bundle.main.bundleURL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = AnvilPaths.homeDirectory(),
        currentDirectory: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true),
        includeLoginShell: Bool = true
    ) -> DiscoveryResult? {
        // 1. Explicit user-configured path in config.json.
        if let configuredPath, !configuredPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let expanded = AnvilPaths.expandPath(configuredPath, home: home)
            if isExecutable(at: expanded) {
                return DiscoveryResult(path: expanded, source: "Configured")
            }
        }

        // 2. Embedded companion binary inside `Anvil.app/Contents/MacOS/anvil`.
        if let bundleURL {
            let bundled = bundleURL
                .appendingPathComponent("Contents", isDirectory: true)
                .appendingPathComponent("MacOS", isDirectory: true)
                .appendingPathComponent(executableName, isDirectory: false)
                .standardizedFileURL
                .path
            if isExecutable(at: bundled) {
                return DiscoveryResult(path: bundled, source: "App Bundle")
            }
        }

        // 3. Local build output (`macos/dist/anvil` or `.build/.../anvil`) relative to bundle or working directory.
        for candidate in relativeDistCandidates(startingAt: bundleURL, currentDirectory: currentDirectory) {
            if isExecutable(at: candidate) {
                return DiscoveryResult(path: candidate, source: "Local Build")
            }
        }

        // 4. Standard macOS installation prefixes and installed `Anvil.app` bundles.
        let standardCandidates: [(path: String, source: String)] = [
            (home.appendingPathComponent(".local/bin/\(executableName)").path, "~/.local/bin"),
            (home.appendingPathComponent("Applications/\(AnvilPaths.appBundleName)/Contents/MacOS/\(executableName)").path, "~/Applications/Anvil.app"),
            ("/Applications/\(AnvilPaths.appBundleName)/Contents/MacOS/\(executableName)", "/Applications/Anvil.app"),
            ("/opt/homebrew/bin/\(executableName)", "Homebrew"),
            ("/usr/local/bin/\(executableName)", "/usr/local/bin"),
        ]
        for candidate in standardCandidates where isExecutable(at: candidate.path) {
            return DiscoveryResult(path: candidate.path, source: candidate.source)
        }

        // 5. Process PATH entries.
        if let pathEnv = environment["PATH"] {
            for directory in pathEnv.split(separator: ":") {
                let candidate = URL(fileURLWithPath: String(directory), isDirectory: true)
                    .appendingPathComponent(executableName)
                    .path
                if isExecutable(at: candidate) {
                    return DiscoveryResult(path: candidate, source: "PATH")
                }
            }
        }

        // 6. Login-shell fallback (`zsh -lc 'command -v anvil'`).
        if includeLoginShell, let shellPath = locateViaLoginShell(), isExecutable(at: shellPath) {
            return DiscoveryResult(path: shellPath, source: "Login Shell")
        }

        return nil
    }

    /// Returns `true` when `path` points to a regular executable file (not a directory).
    public static func isExecutable(at path: String) -> Bool {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory), !isDirectory.boolValue else {
            return false
        }
        return FileManager.default.isExecutableFile(atPath: path)
    }

    /// Walks up from `bundleURL` and `currentDirectory` looking for `macos/dist/anvil` or `dist/anvil`.
    public static func relativeDistCandidates(
        startingAt bundleURL: URL?,
        currentDirectory: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
    ) -> [String] {
        var candidates: [String] = []
        var visited = Set<String>()

        func appendParents(of startURL: URL) {
            var current = startURL.standardizedFileURL
            for _ in 0..<6 {
                let paths = [
                    current.appendingPathComponent("dist/\(executableName)").path,
                    current.appendingPathComponent("macos/dist/\(executableName)").path,
                ]
                for path in paths where visited.insert(path).inserted {
                    candidates.append(path)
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
        appendParents(of: currentDirectory)
        return candidates
    }

    // MARK: - Private Login Shell Fallback

    private static func locateViaLoginShell() -> String? {
        guard let result = try? ProcessRunner.runSync(
            executablePath: "/bin/zsh",
            arguments: ["-lc", "command -v \(executableName)"],
            timeout: 2.0
        ), result.succeeded else {
            return nil
        }
        let output = result.stdout
            .split(whereSeparator: \.isNewline)
            .last
            .map(String.init)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let output, output.hasPrefix("/") else { return nil }
        return output
    }
}
