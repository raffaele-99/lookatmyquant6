import Foundation

/// Standard macOS paths and identifiers shared between the Menu Bar App and `lamq6 service`.
public enum AppPaths {
    public static let appName = "LookAtMyQuant-6"
    public static let bundleIdentifier = "com.lookatmyquant.app"
    public static let launchAgentLabel = "com.lookatmyquant.lamq6"
    public static let maxLogBytesBeforeRotate: Int64 = 20 * 1024 * 1024

    public static func homeDirectory() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
    }

    public static func applicationSupportDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = environment["LAMQ_CONFIG_DIR"], !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("Application Support", isDirectory: true)
            .appendingPathComponent(appName, isDirectory: true)
    }

    public static func configFileURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        applicationSupportDirectory(home: home, environment: environment)
            .appendingPathComponent("config.json", isDirectory: false)
    }

    public static func logsDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = environment["LAMQ_LOG_DIR"], !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("Logs", isDirectory: true)
            .appendingPathComponent(appName, isDirectory: true)
    }

    public static func serverLogURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        logsDirectory(home: home, environment: environment)
            .appendingPathComponent("server.log", isDirectory: false)
    }

    public static func launchAgentsDirectory(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = environment["LAMQ_LAUNCH_AGENTS_DIR"], !override.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return URL(fileURLWithPath: expandPath(override, home: home), isDirectory: true)
        }
        return home
            .appendingPathComponent("Library", isDirectory: true)
            .appendingPathComponent("LaunchAgents", isDirectory: true)
    }

    public static func launchAgentPlistURL(
        home: URL = homeDirectory(),
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        launchAgentsDirectory(home: home, environment: environment)
            .appendingPathComponent("\(launchAgentLabel).plist", isDirectory: false)
    }

    public static func defaultHuggingFaceHome(home: URL = homeDirectory()) -> URL {
        home
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
    }

    /// Expands `~` in user-supplied paths and standardizes the resulting path.
    public static func expandPath(_ raw: String, home: URL = homeDirectory()) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed == "~" {
            return home.path
        }
        if trimmed.hasPrefix("~/") {
            let suffix = String(trimmed.dropFirst(2))
            return home.appendingPathComponent(suffix).standardizedFileURL.path
        }
        return URL(fileURLWithPath: trimmed).standardizedFileURL.path
    }

    /// Rotates `server.log` to `server.log.1` if it exceeds `maxBytes`.
    public static func rotateLogIfNeeded(
        logURL: URL = serverLogURL(),
        maxBytes: Int64 = maxLogBytesBeforeRotate
    ) {
        let fm = FileManager.default
        guard
            let attrs = try? fm.attributesOfItem(atPath: logURL.path),
            let size = attrs[.size] as? NSNumber,
            size.int64Value >= maxBytes
        else {
            return
        }
        let backupURL = logURL.appendingPathExtension("1")
        try? fm.removeItem(at: backupURL)
        try? fm.moveItem(at: logURL, to: backupURL)
    }
}
