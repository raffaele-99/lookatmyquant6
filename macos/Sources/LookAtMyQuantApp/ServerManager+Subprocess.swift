import AppKit
import Darwin
import Foundation
import LookAtMyQuantCore

extension ServerManager {
    // MARK: - Managed Subprocess

    func launchManagedProcess(executablePath: String, arguments: [String]) throws {
        let fm = FileManager.default
        let logsDir = AppPaths.logsDirectory()
        try fm.createDirectory(at: logsDir, withIntermediateDirectories: true)
        let logURL = AppPaths.serverLogURL()
        AppPaths.rotateLogIfNeeded(logURL: logURL)

        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil)
        }

        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        let stamp = ISO8601DateFormatter().string(from: Date())
        let banner = "\n=== [\(stamp)] LookAtMyQuant-6 App starting: \(executablePath) \(arguments.joined(separator: " ")) ===\n"
        if let bannerData = banner.data(using: .utf8) {
            try? handle.write(contentsOf: bannerData)
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: executablePath)
        process.arguments = arguments

        var env = ProcessInfo.processInfo.environment
        let execDir = URL(fileURLWithPath: executablePath).deletingLastPathComponent().path
        let localBin = AppPaths.homeDirectory().appendingPathComponent(".local/bin").path
        let extraPath = [execDir, localBin, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
        let existingPath = env["PATH"] ?? ""
        env["PATH"] = (extraPath + (existingPath.isEmpty ? [] : [existingPath])).joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        if let hfHome = config.hfHome, !hfHome.isEmpty {
            env["HF_HOME"] = AppPaths.expandPath(hfHome)
        }
        process.environment = env
        process.standardOutput = handle
        process.standardError = handle

        process.terminationHandler = { [weak self] terminated in
            let exitStatus = terminated.terminationStatus
            let exitReason = terminated.terminationReason
            Task { @MainActor [weak self] in
                self?.handleManagedProcessExit(status: exitStatus, reason: exitReason)
            }
        }

        try process.run()
        self.managedLogHandle = handle
        self.managedProcess = process
        self.isManagingOwnProcess = true
    }

    private func handleManagedProcessExit(status: Int32, reason: Process.TerminationReason) {
        try? managedLogHandle?.close()
        managedLogHandle = nil
        managedProcess = nil
        isManagingOwnProcess = false
        launchGraceDeadline = nil

        if intentionalStop {
            intentionalStop = false
            serverStatus = nil
            updateUIState(.stopped)
            return
        }

        if status != 0 || reason == .uncaughtSignal {
            let tail = Self.readTailLines(from: AppPaths.serverLogURL(), maxBytes: 8192, maxLines: 12)
            let lastNonEmpty = tail.reversed().first { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            let detail = lastNonEmpty ?? "Server exited with code \(status)."
            serverStatus = nil
            updateUIState(.error(message: detail))
            refreshLogs()
        } else {
            serverStatus = nil
            updateUIState(.stopped)
        }
    }

    func stopManagedProcessOnly() async {
        guard let proc = managedProcess else { return }
        if proc.isRunning {
            proc.terminate()
            for _ in 0..<50 {
                if !proc.isRunning { break }
                try? await Task.sleep(for: .milliseconds(100))
            }
            if proc.isRunning {
                Darwin.kill(proc.processIdentifier, SIGKILL)
            }
        }
        try? managedLogHandle?.close()
        managedLogHandle = nil
        managedProcess = nil
        isManagingOwnProcess = false
    }

    func checkSupportsServiceRun(lamq6Path: String) async -> Bool {
        if let cached = serviceRunSupportCache[lamq6Path] {
            return cached
        }
        let res = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "--help"])
        let supported = (res.exitCode == 0)
        serviceRunSupportCache[lamq6Path] = supported
        return supported
    }

    nonisolated static func runCommand(
        executablePath: String,
        arguments: [String],
        timeoutSeconds: Double = 15.0
    ) async -> CommandRunResult {
        await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: executablePath)
            process.arguments = arguments

            var env = ProcessInfo.processInfo.environment
            let execDir = URL(fileURLWithPath: executablePath).deletingLastPathComponent().path
            let localBin = AppPaths.homeDirectory().appendingPathComponent(".local/bin").path
            let pathPieces = [execDir, localBin, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", env["PATH"] ?? ""]
                .filter { !$0.isEmpty }
            env["PATH"] = pathPieces.joined(separator: ":")
            process.environment = env

            let outPipe = Pipe()
            let errPipe = Pipe()
            process.standardOutput = outPipe
            process.standardError = errPipe

            do {
                try process.run()
            } catch {
                return CommandRunResult(exitCode: -1, stdout: "", stderr: error.localizedDescription)
            }

            let deadline = Date().addingTimeInterval(timeoutSeconds)
            while process.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
            if process.isRunning {
                process.terminate()
                return CommandRunResult(exitCode: -2, stdout: "", stderr: "Timed out after \(Int(timeoutSeconds))s")
            }

            let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            return CommandRunResult(
                exitCode: process.terminationStatus,
                stdout: String(decoding: outData, as: UTF8.self),
                stderr: String(decoding: errData, as: UTF8.self)
            )
        }.value
    }

    static func compactError(_ result: CommandRunResult) -> String {
        let candidate = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if !candidate.isEmpty {
            return String(candidate.split(whereSeparator: \.isNewline).last ?? Substring(candidate))
        }
        let out = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        if !out.isEmpty {
            return String(out.split(whereSeparator: \.isNewline).last ?? Substring(out))
        }
        return "exit code \(result.exitCode)"
    }

    nonisolated static func readTailLines(from url: URL, maxBytes: UInt64, maxLines: Int) -> [String] {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            return []
        }
        defer { try? handle.close() }
        guard let fileSize = try? handle.seekToEnd() else {
            return []
        }
        let startOffset = fileSize > maxBytes ? (fileSize - maxBytes) : 0
        try? handle.seek(toOffset: startOffset)
        guard let data = try? handle.readToEnd(), !data.isEmpty else {
            return []
        }
        var text = String(decoding: data, as: UTF8.self)
        if startOffset > 0, let firstNewline = text.firstIndex(of: "\n") {
            text = String(text[text.index(after: firstNewline)...])
        }
        let lines = text.components(separatedBy: .newlines)
        if lines.count > maxLines {
            return Array(lines.suffix(maxLines))
        }
        return lines
    }

    // MARK: - Actions & Utilities

    public func openChatInBrowser() {
        NSWorkspace.shared.open(config.chatURL)
    }

    public func copyAPIURL() {
        copyToPasteboard(config.apiBaseURLString, notice: "Copied \(config.apiBaseURLString)")
    }

    public func copyToPasteboard(_ text: String, notice: String? = nil) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        if let notice {
            showNotice(notice)
        }
    }

    public func revealLogInFinder() {
        let logURL = AppPaths.serverLogURL()
        if FileManager.default.fileExists(atPath: logURL.path) {
            NSWorkspace.shared.activateFileViewerSelecting([logURL])
        } else {
            let dir = AppPaths.logsDirectory()
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            NSWorkspace.shared.open(dir)
        }
    }

    public func refreshLogs() {
        let logURL = AppPaths.serverLogURL()
        Task.detached(priority: .utility) {
            let lines = Self.readTailLines(from: logURL, maxBytes: 256 * 1024, maxLines: 800)
            await MainActor.run { [weak self] in
                self?.logLines = lines
            }
        }
    }

    public func showNotice(_ message: String) {
        transientNotice = message
        noticeTask?.cancel()
        noticeTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(4))
            guard !Task.isCancelled else { return }
            self?.transientNotice = nil
        }
    }
}
