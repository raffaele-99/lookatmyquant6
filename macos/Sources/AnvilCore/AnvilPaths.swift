import Foundation

/// Standard macOS paths, bundle identifiers, and environment overrides shared between `Anvil.app` and `anvil service`.
public enum AnvilPaths {
    /// Human-readable application name.
    public static let appName = "Anvil"

    /// macOS application bundle filename.
    public static let appBundleName = "Anvil.app"

    /// Main executable name inside `Anvil.app/Contents/MacOS/`.
    public static let executableName = "AnvilApp"

    /// Bundle identifier for `Anvil.app`.
    public static let bundleIdentifier = "com.anvil.app"

    /// LaunchAgent label used by `anvil service`.
    public static let launchAgentLabel = "com.anvil.server"

    /// Application tagline displayed in UI headers and About surfaces.
    public static let tagline = "Yeah I be bangin Metal"

    /// Maximum log size in bytes (20 MiB) before `server.log` is rotated to `server.log.1`.
    public static let maxLogBytesBeforeRotate: Int64 = 20 * 1024 * 1024

    // MARK: - Directories & Files

    /// Returns the current user's home directory URL.
    public static func homeDirectory() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
    }

    /// Returns the configuration directory (`ANVIL_CONFIG_DIR` or `~/Library/Application Support/Anvil`).
    public static func applicationSupportDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = trimmedNonEmpty(environment["ANVIL_CONFIG_DIR"]) {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("Application Support", isDirectory: true)
            .appendingPathComponent(appName, isDirectory: true)
    }

    /// Returns the shared JSON configuration file path (`ANVIL_CONFIG_PATH`, `ANVIL_CONFIG_DIR/config.json`, or default).
    public static func configFileURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let explicit = trimmedNonEmpty(environment["ANVIL_CONFIG_PATH"]) {
            return URL(fileURLWithPath: expandPath(explicit, home: home), isDirectory: false)
        }
        return applicationSupportDirectory(home: home, environment: environment)
            .appendingPathComponent("config.json", isDirectory: false)
    }

    /// Returns the log directory (`ANVIL_LOG_DIR` or `~/Library/Logs/Anvil`).
    public static func logsDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = trimmedNonEmpty(environment["ANVIL_LOG_DIR"]) {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("Logs", isDirectory: true)
            .appendingPathComponent(appName, isDirectory: true)
    }

    /// Returns the server log file path (`<logsDirectory>/server.log`).
    public static func serverLogURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        logsDirectory(home: home, environment: environment)
            .appendingPathComponent("server.log", isDirectory: false)
    }

    /// Returns the LaunchAgents directory (`ANVIL_LAUNCH_AGENTS_DIR` or `~/Library/LaunchAgents`).
    public static func launchAgentsDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = trimmedNonEmpty(environment["ANVIL_LAUNCH_AGENTS_DIR"]) {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true)
    }

    /// Returns the LaunchAgent plist file path (`<launchAgentsDirectory>/com.anvil.server.plist`).
    public static func launchAgentPlistURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        launchAgentsDirectory(home: home, environment: environment)
            .appendingPathComponent("\(launchAgentLabel).plist", isDirectory: false)
    }

    /// Returns the default Hugging Face cache home (`~/.cache/huggingface`).
    public static func defaultHuggingFaceHome(home: URL = homeDirectory()) -> URL {
        home
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
    }

    // MARK: - Path & Log Helpers

    /// Expands a leading `~` against `home` and returns a standardized filesystem path.
    public static func expandPath(_ raw: String, home: URL = homeDirectory()) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed == "~" {
            return home.standardizedFileURL.path
        }
        if trimmed.hasPrefix("~/") {
            let suffix = String(trimmed.dropFirst(2))
            return home.appendingPathComponent(suffix).standardizedFileURL.path
        }
        return URL(fileURLWithPath: trimmed).standardizedFileURL.path
    }

    /// Rotates `logURL` to `<logURL>.1` when its size reaches or exceeds `maxBytes`.
    ///
    /// - Returns: `true` if the log file was rotated; `false` otherwise.
    @discardableResult
    public static func rotateLogIfNeeded(
        logURL: URL = serverLogURL(),
        maxBytes: Int64 = maxLogBytesBeforeRotate
    ) -> Bool {
        let fileManager = FileManager.default
        guard
            let attributes = try? fileManager.attributesOfItem(atPath: logURL.path),
            let size = attributes[.size] as? NSNumber,
            size.int64Value >= maxBytes
        else {
            return false
        }
        let backupURL = logURL.appendingPathExtension("1")
        try? fileManager.removeItem(at: backupURL)
        do {
            try fileManager.moveItem(at: logURL, to: backupURL)
            return true
        } catch {
            return false
        }
    }

    // MARK: - Private Helpers

    private static func trimmedNonEmpty(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}
