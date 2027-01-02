import AnvilCore
import Darwin
import Foundation

/// Errors thrown when launching or stopping a foreground managed `anvil` server process.
public enum ServerProcessError: Error, LocalizedError, Sendable {
    /// Failed to spawn the `anvil` executable.
    case launchFailed(String)

    public var errorDescription: String? {
        switch self {
        case .launchFailed(let message):
            return "Failed to launch Anvil server: \(message)"
        }
    }
}

/// Concurrency-safe actor managing a foreground child `anvil service run` process
/// when the user disables background LaunchAgent persistence.
public actor ServerProcessController {
    private var process: Process?
    private var logHandle: FileHandle?

    /// Creates a new foreground server process controller.
    public init() {}

    /// Indicates whether a foreground child process is currently running.
    public var isRunning: Bool {
        process?.isRunning ?? false
    }

    /// Process identifier of the running foreground child process, if active.
    public var pid: Int? {
        guard let process, process.isRunning else { return nil }
        return Int(process.processIdentifier)
    }

    /// Starts `anvil service run --config <configURL>` with stdout/stderr appended to `logURL`.
    public func start(
        executablePath: String,
        configuration: AnvilConfiguration,
        configURL: URL = AnvilPaths.configFileURL(),
        logURL: URL = AnvilPaths.serverLogURL()
    ) throws {
        if let existing = process, existing.isRunning {
            return
        }

        AnvilPaths.rotateLogIfNeeded(logURL: logURL)
        let logDir = logURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }

        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()

        let child = Process()
        child.executableURL = URL(fileURLWithPath: executablePath)
        child.arguments = ["service", "run", "--config", configURL.path]

        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = LaunchAgentManager.defaultServicePATH
        if let hfHome = configuration.hfHome, !hfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            environment["HF_HOME"] = AnvilPaths.expandPath(hfHome)
        }
        child.environment = environment
        child.standardOutput = handle
        child.standardError = handle

        do {
            try child.run()
        } catch {
            try? handle.close()
            throw ServerProcessError.launchFailed(error.localizedDescription)
        }

        self.logHandle = handle
        self.process = child
    }

    /// Stops the managed foreground child process gracefully with `SIGTERM`, escalating to `SIGKILL` after 4 seconds.
    public func stop() async {
        guard let child = process else {
            closeLogHandle()
            return
        }
        process = nil

        if child.isRunning {
            child.terminate()
            let deadline = ContinuousClock.now + .seconds(4)
            while child.isRunning && ContinuousClock.now < deadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
            if child.isRunning {
                kill(child.processIdentifier, SIGKILL)
            }
        }
        closeLogHandle()
    }

    private func closeLogHandle() {
        try? logHandle?.close()
        logHandle = nil
    }
}
