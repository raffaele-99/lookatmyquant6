import Darwin
import Foundation

/// Live LaunchAgent registration and process state for `com.anvil.server`.
public struct LaunchAgentStatus: Equatable, Sendable {
    /// LaunchAgent label (for example, `"com.anvil.server"`).
    public let label: String

    /// Filesystem URL of the LaunchAgent XML plist.
    public let plistURL: URL

    /// Whether the plist file exists on disk.
    public let plistExists: Bool

    /// Whether the service is currently loaded in the user's `launchd` GUI domain.
    public let loaded: Bool

    /// Whether the `launchd` job currently has an active running process.
    public let running: Bool

    /// Active process ID reported by `launchctl print`, if running.
    public let pid: Int?

    /// Most recent exit status reported by `launchctl print`, if available.
    public let lastExitStatus: Int?

    /// Creates a LaunchAgent status snapshot.
    public init(
        label: String,
        plistURL: URL,
        plistExists: Bool,
        loaded: Bool,
        running: Bool,
        pid: Int? = nil,
        lastExitStatus: Int? = nil
    ) {
        self.label = label
        self.plistURL = plistURL
        self.plistExists = plistExists
        self.loaded = loaded
        self.running = running
        self.pid = pid
        self.lastExitStatus = lastExitStatus
    }
}

/// Errors thrown by `LaunchAgentManager`.
public enum LaunchAgentError: Error, LocalizedError, Equatable, Sendable {
    /// Serializing the LaunchAgent dictionary to XML plist data failed.
    case serializationFailed(String)
    /// Writing or atomically replacing the plist file failed.
    case writeFailed(path: String, reason: String)
    /// A `launchctl` command returned a non-zero exit code.
    case launchctlFailed(command: String, exitCode: Int32, stderr: String)

    public var errorDescription: String? {
        switch self {
        case .serializationFailed(let detail):
            return "Failed to serialize LaunchAgent plist: \(detail)"
        case .writeFailed(let path, let reason):
            return "Failed to write LaunchAgent plist at \(path): \(reason)"
        case .launchctlFailed(let command, let exitCode, let stderr):
            let detail = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            if detail.isEmpty {
                return "`launchctl \(command)` failed with exit code \(exitCode)."
            }
            return "`launchctl \(command)` failed (exit \(exitCode)): \(detail)"
        }
    }
}

/// Native Swift `launchd` LaunchAgent manager for `com.anvil.server`.
///
/// Builds XML property lists with `PropertyListSerialization` and controls service lifecycle
/// directly via `/bin/launchctl` (`bootstrap`, `bootout`, `kickstart`, and `print`).
public actor LaunchAgentManager {
    /// Standard default `PATH` exported to the background `anvil` service.
    public static let defaultServicePATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    /// Path to macOS `launchctl`.
    public static let launchctlPath = "/bin/launchctl"

    /// LaunchAgent label managed by this instance.
    public let label: String

    /// Filesystem URL of the managed LaunchAgent plist.
    public let plistURL: URL

    /// Target user ID for the `gui/<uid>` `launchd` domain.
    public let uid: uid_t

    /// Creates a LaunchAgent manager for `label` and `plistURL`.
    public init(
        label: String = AnvilPaths.launchAgentLabel,
        plistURL: URL = AnvilPaths.launchAgentPlistURL(),
        uid: uid_t = getuid()
    ) {
        self.label = label
        self.plistURL = plistURL
        self.uid = uid
    }

    // MARK: - Pure Plist Builders & Parsers

    /// Returns the `launchctl` user GUI domain string (`"gui/<uid>"`).
    public static func domainTarget(uid: uid_t = getuid()) -> String {
        "gui/\(uid)"
    }

    /// Returns the fully qualified `launchctl` service target (`"gui/<uid>/<label>"`).
    public static func serviceTarget(
        label: String = AnvilPaths.launchAgentLabel,
        uid: uid_t = getuid()
    ) -> String {
        "\(domainTarget(uid: uid))/\(label)"
    }

    /// Builds the macOS LaunchAgent property-list dictionary for `com.anvil.server`.
    public static func buildPlistDictionary(
        configuration: AnvilConfiguration,
        anvilExecutablePath: String,
        configURL: URL = AnvilPaths.configFileURL(),
        logURL: URL = AnvilPaths.serverLogURL(),
        label: String = AnvilPaths.launchAgentLabel,
        home: URL = AnvilPaths.homeDirectory()
    ) -> [String: Any] {
        var environment: [String: String] = [
            "PATH": defaultServicePATH,
        ]
        if let hfHome = configuration.hfHome, !hfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            environment["HF_HOME"] = AnvilPaths.expandPath(hfHome, home: home)
        }

        return [
            "Label": label,
            "ProgramArguments": [
                anvilExecutablePath,
                "service",
                "run",
                "--config",
                configURL.path,
            ],
            "RunAtLoad": configuration.startOnLogin,
            "KeepAlive": ["SuccessfulExit": false],
            "ThrottleInterval": 10,
            "ProcessType": "Interactive",
            "StandardOutPath": logURL.path,
            "StandardErrorPath": logURL.path,
            "EnvironmentVariables": environment,
        ]
    }

    /// Serializes the LaunchAgent property-list dictionary to XML plist `Data`.
    public static func serializePlist(
        configuration: AnvilConfiguration,
        anvilExecutablePath: String,
        configURL: URL = AnvilPaths.configFileURL(),
        logURL: URL = AnvilPaths.serverLogURL(),
        label: String = AnvilPaths.launchAgentLabel,
        home: URL = AnvilPaths.homeDirectory()
    ) throws -> Data {
        let dictionary = buildPlistDictionary(
            configuration: configuration,
            anvilExecutablePath: anvilExecutablePath,
            configURL: configURL,
            logURL: logURL,
            label: label,
            home: home
        )
        do {
            return try PropertyListSerialization.data(
                fromPropertyList: dictionary,
                format: .xml,
                options: 0
            )
        } catch {
            throw LaunchAgentError.serializationFailed(error.localizedDescription)
        }
    }

    /// Atomically writes the LaunchAgent XML plist to `plistURL` and ensures parent directories exist.
    @discardableResult
    public static func writePlist(
        configuration: AnvilConfiguration,
        anvilExecutablePath: String,
        plistURL: URL = AnvilPaths.launchAgentPlistURL(),
        configURL: URL = AnvilPaths.configFileURL(),
        logURL: URL = AnvilPaths.serverLogURL(),
        label: String = AnvilPaths.launchAgentLabel,
        home: URL = AnvilPaths.homeDirectory()
    ) throws -> URL {
        let fileManager = FileManager.default
        let plistDirectory = plistURL.deletingLastPathComponent()
        let logDirectory = logURL.deletingLastPathComponent()
        do {
            try fileManager.createDirectory(at: plistDirectory, withIntermediateDirectories: true)
            try fileManager.createDirectory(at: logDirectory, withIntermediateDirectories: true)
        } catch {
            throw LaunchAgentError.writeFailed(path: plistURL.path, reason: error.localizedDescription)
        }

        let data = try serializePlist(
            configuration: configuration,
            anvilExecutablePath: anvilExecutablePath,
            configURL: configURL,
            logURL: logURL,
            label: label,
            home: home
        )

        let tempURL = plistDirectory.appendingPathComponent(".\(plistURL.lastPathComponent).\(UUID().uuidString).tmp")
        do {
            try data.write(to: tempURL, options: .withoutOverwriting)
            try? fileManager.setAttributes([.posixPermissions: 0o644], ofItemAtPath: tempURL.path)
        } catch {
            throw LaunchAgentError.writeFailed(path: plistURL.path, reason: error.localizedDescription)
        }

        let rc = Darwin.rename(tempURL.path, plistURL.path)
        if rc != 0 {
            let errCode = errno
            try? fileManager.removeItem(at: tempURL)
            throw LaunchAgentError.writeFailed(
                path: plistURL.path,
                reason: String(cString: strerror(errCode))
            )
        }
        return plistURL
    }

    /// Parses `launchctl print gui/<uid>/<label>` output into running state, PID, and last exit status.
    public static func parseLaunchctlPrintOutput(_ output: String) -> (running: Bool, pid: Int?, lastExitStatus: Int?) {
        var running = false
        var pid: Int?
        var lastExitStatus: Int?

        for rawLine in output.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.hasPrefix("state =") {
                let value = line.dropFirst("state =".count).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if value == "running" {
                    running = true
                }
            } else if line.hasPrefix("pid =") {
                let value = line.dropFirst("pid =".count).trimmingCharacters(in: .whitespacesAndNewlines)
                if let parsed = Int(value), parsed > 0 {
                    pid = parsed
                    running = true
                }
            } else if line.hasPrefix("last exit code =") {
                let value = line.dropFirst("last exit code =".count).trimmingCharacters(in: .whitespacesAndNewlines)
                if let parsed = Int(value) {
                    lastExitStatus = parsed
                }
            }
        }
        return (running, pid, lastExitStatus)
    }

    // MARK: - Live launchctl Control

    /// Queries the current registration and process state via `launchctl print`.
    public func status() async -> LaunchAgentStatus {
        let exists = FileManager.default.fileExists(atPath: plistURL.path)
        let target = Self.serviceTarget(label: label, uid: uid)
        guard let result = try? await ProcessRunner.run(
            executablePath: Self.launchctlPath,
            arguments: ["print", target],
            timeout: 5.0
        ), result.succeeded else {
            return LaunchAgentStatus(
                label: label,
                plistURL: plistURL,
                plistExists: exists,
                loaded: false,
                running: false
            )
        }

        let parsed = Self.parseLaunchctlPrintOutput(result.stdout)
        return LaunchAgentStatus(
            label: label,
            plistURL: plistURL,
            plistExists: exists,
            loaded: true,
            running: parsed.running,
            pid: parsed.pid,
            lastExitStatus: parsed.lastExitStatus
        )
    }

    /// Loads the LaunchAgent plist into the user's `launchd` GUI domain via `launchctl bootstrap`.
    public func bootstrap() async throws {
        let domain = Self.domainTarget(uid: uid)
        let result = try await ProcessRunner.run(
            executablePath: Self.launchctlPath,
            arguments: ["bootstrap", domain, plistURL.path],
            timeout: 10.0
        )
        guard result.succeeded else {
            throw LaunchAgentError.launchctlFailed(
                command: "bootstrap",
                exitCode: result.exitCode,
                stderr: result.stderr
            )
        }
    }

    /// Unloads the LaunchAgent from the user's `launchd` GUI domain via `launchctl bootout`.
    public func bootout() async throws {
        let target = Self.serviceTarget(label: label, uid: uid)
        let result = try await ProcessRunner.run(
            executablePath: Self.launchctlPath,
            arguments: ["bootout", target],
            timeout: 10.0
        )
        guard result.succeeded else {
            throw LaunchAgentError.launchctlFailed(
                command: "bootout",
                exitCode: result.exitCode,
                stderr: result.stderr
            )
        }
    }

    /// Starts or restarts the loaded LaunchAgent via `launchctl kickstart`.
    public func kickstart(killExisting: Bool = true) async throws {
        let target = Self.serviceTarget(label: label, uid: uid)
        var arguments = ["kickstart"]
        if killExisting {
            arguments.append("-k")
        }
        arguments.append(target)
        let result = try await ProcessRunner.run(
            executablePath: Self.launchctlPath,
            arguments: arguments,
            timeout: 10.0
        )
        guard result.succeeded else {
            throw LaunchAgentError.launchctlFailed(
                command: "kickstart",
                exitCode: result.exitCode,
                stderr: result.stderr
            )
        }
    }

    /// Writes the LaunchAgent plist, replaces any existing loaded registration, and optionally starts the service.
    public func install(
        configuration: AnvilConfiguration,
        anvilExecutablePath: String,
        configURL: URL = AnvilPaths.configFileURL(),
        logURL: URL = AnvilPaths.serverLogURL(),
        startImmediately: Bool = false
    ) async throws {
        let current = await status()
        if current.loaded {
            try? await bootout()
        }
        _ = try Self.writePlist(
            configuration: configuration,
            anvilExecutablePath: anvilExecutablePath,
            plistURL: plistURL,
            configURL: configURL,
            logURL: logURL,
            label: label
        )
        try await bootstrap()
        if startImmediately {
            try await kickstart(killExisting: false)
        }
    }

    /// Unloads the LaunchAgent if loaded and removes the plist file from disk.
    public func uninstall() async throws {
        let current = await status()
        if current.loaded {
            try await bootout()
        }
        if FileManager.default.fileExists(atPath: plistURL.path) {
            try FileManager.default.removeItem(at: plistURL)
        }
    }
}
