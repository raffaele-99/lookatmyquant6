import Darwin
import Foundation

/// Output captured from a completed subprocess invocation.
public struct ProcessResult: Equatable, Sendable {
    /// Process termination exit code (`0` indicates success).
    public let exitCode: Int32

    /// UTF-8 decoded standard output.
    public let stdout: String

    /// UTF-8 decoded standard error.
    public let stderr: String

    /// Indicates whether the process was terminated because it exceeded its timeout.
    public let timedOut: Bool

    /// Creates a subprocess result snapshot.
    public init(exitCode: Int32, stdout: String, stderr: String, timedOut: Bool = false) {
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
        self.timedOut = timedOut
    }

    /// Returns `true` when the subprocess exited cleanly with status `0` and did not time out.
    public var succeeded: Bool {
        !timedOut && exitCode == 0
    }
}

/// Errors thrown by `ProcessRunner`.
public enum ProcessRunnerError: Error, LocalizedError, Equatable, Sendable {
    /// The executable could not be spawned.
    case launchFailed(path: String, reason: String)
    /// POSIX `execv(2)` failed to replace the current process image.
    case execFailed(path: String, errnoCode: Int32, reason: String)

    public var errorDescription: String? {
        switch self {
        case .launchFailed(let path, let reason):
            return "Failed to launch \(path): \(reason)"
        case .execFailed(let path, let errnoCode, let reason):
            return "Failed to exec \(path) (errno \(errnoCode)): \(reason)"
        }
    }
}

/// Concurrency-safe subprocess execution and zero-overhead POSIX `execv` handoff helpers.
public enum ProcessRunner {
    /// Runs an executable asynchronously, capturing `stdout` and `stderr` without pipe deadlocks.
    ///
    /// - Parameters:
    ///   - executablePath: Absolute filesystem path to the executable.
    ///   - arguments: Command-line arguments excluding `argv[0]`.
    ///   - environment: Optional full environment dictionary; inherits the current process environment when `nil`.
    ///   - currentDirectoryURL: Optional working directory for the child process.
    ///   - timeout: Maximum wall-clock duration in seconds before terminating the process.
    /// - Returns: A `ProcessResult` containing exit code, output streams, and timeout flag.
    public static func run(
        executablePath: String,
        arguments: [String] = [],
        environment: [String: String]? = nil,
        currentDirectoryURL: URL? = nil,
        timeout: TimeInterval = 15.0
    ) async throws -> ProcessResult {
        try await Task.detached(priority: .userInitiated) {
            try runSync(
                executablePath: executablePath,
                arguments: arguments,
                environment: environment,
                currentDirectoryURL: currentDirectoryURL,
                timeout: timeout
            )
        }.value
    }

    /// Runs an executable synchronously, multiplexing `stdout` and `stderr` via `poll(2)` with timeout enforcement.
    public static func runSync(
        executablePath: String,
        arguments: [String] = [],
        environment: [String: String]? = nil,
        currentDirectoryURL: URL? = nil,
        timeout: TimeInterval = 15.0
    ) throws -> ProcessResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executablePath)
        process.arguments = arguments
        if let environment {
            process.environment = environment
        }
        if let currentDirectoryURL {
            process.currentDirectoryURL = currentDirectoryURL
        }

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        do {
            try process.run()
        } catch {
            throw ProcessRunnerError.launchFailed(path: executablePath, reason: error.localizedDescription)
        }

        // Close parent-side write ends so EOF is delivered cleanly when the child exits.
        try? stdoutPipe.fileHandleForWriting.close()
        try? stderrPipe.fileHandleForWriting.close()

        let outFD = stdoutPipe.fileHandleForReading.fileDescriptor
        let errFD = stderrPipe.fileHandleForReading.fileDescriptor
        var outOpen = outFD >= 0
        var errOpen = errFD >= 0
        var stdoutData = Data()
        var stderrData = Data()
        var readBuffer = [UInt8](repeating: 0, count: 16_384)

        var didTimeOut = false
        let deadline = Date().addingTimeInterval(max(0.1, timeout))

        while outOpen || errOpen || process.isRunning {
            if !didTimeOut && Date() >= deadline && process.isRunning {
                didTimeOut = true
                process.terminate()
                let graceDeadline = Date().addingTimeInterval(1.0)
                while process.isRunning && Date() < graceDeadline {
                    Thread.sleep(forTimeInterval: 0.02)
                }
                if process.isRunning {
                    kill(process.processIdentifier, SIGKILL)
                }
            }

            if !outOpen && !errOpen {
                if process.isRunning {
                    Thread.sleep(forTimeInterval: 0.01)
                    continue
                }
                break
            }

            var pollFDs: [pollfd] = []
            if outOpen {
                pollFDs.append(pollfd(fd: outFD, events: Int16(POLLIN), revents: 0))
            }
            if errOpen {
                pollFDs.append(pollfd(fd: errFD, events: Int16(POLLIN), revents: 0))
            }

            let remainingMs = max(1, min(50, Int32(deadline.timeIntervalSinceNow * 1000.0)))
            let ready = pollFDs.withUnsafeMutableBufferPointer { buffer -> Int32 in
                guard let base = buffer.baseAddress else { return 0 }
                return Darwin.poll(base, nfds_t(buffer.count), didTimeOut ? 10 : remainingMs)
            }

            if ready > 0 {
                for entry in pollFDs where entry.revents != 0 {
                    if (entry.revents & Int16(POLLIN | POLLHUP | POLLERR)) != 0 {
                        let bytesRead = readBuffer.withUnsafeMutableBytes { rawBuffer -> ssize_t in
                            guard let base = rawBuffer.baseAddress else { return 0 }
                            return Darwin.read(entry.fd, base, rawBuffer.count)
                        }
                        if bytesRead > 0 {
                            if entry.fd == outFD {
                                stdoutData.append(contentsOf: readBuffer.prefix(Int(bytesRead)))
                            } else {
                                stderrData.append(contentsOf: readBuffer.prefix(Int(bytesRead)))
                            }
                        } else if bytesRead == 0 || (bytesRead < 0 && errno != EINTR && errno != EAGAIN) {
                            if entry.fd == outFD {
                                outOpen = false
                            } else {
                                errOpen = false
                            }
                        }
                    }
                }
            } else if ready == 0 && !process.isRunning {
                // Child exited and no more bytes are pending.
                break
            }
        }

        process.waitUntilExit()
        try? stdoutPipe.fileHandleForReading.close()
        try? stderrPipe.fileHandleForReading.close()

        return ProcessResult(
            exitCode: process.terminationStatus,
            stdout: String(decoding: stdoutData, as: UTF8.self),
            stderr: String(decoding: stderrData, as: UTF8.self),
            timedOut: didTimeOut
        )
    }

    /// Replaces the current process image via POSIX `execv(2)` with zero wrapper overhead.
    ///
    /// - Parameters:
    ///   - executablePath: Absolute path to the target executable.
    ///   - arguments: Arguments passed after `argv[0]`.
    ///   - environmentOverrides: Environment variables applied via `setenv(3)` prior to `execv(2)`.
    /// - Throws: `ProcessRunnerError.execFailed` if `execv(2)` fails.
    public static func exec(
        executablePath: String,
        arguments: [String],
        environmentOverrides: [String: String] = [:]
    ) throws -> Never {
        for (key, value) in environmentOverrides {
            setenv(key, value, 1)
        }

        let argvStrings = [executablePath] + arguments
        var cArgs: [UnsafeMutablePointer<CChar>?] = argvStrings.map { strdup($0) }
        cArgs.append(nil)

        Darwin.execv(executablePath, &cArgs)
        let errorCode = errno
        for pointer in cArgs {
            if let pointer {
                free(pointer)
            }
        }
        throw ProcessRunnerError.execFailed(
            path: executablePath,
            errnoCode: errorCode,
            reason: String(cString: strerror(errorCode))
        )
    }
}
