import Foundation

/// Severity or category inferred for a single server log line.
public enum LogLevel: String, Codable, CaseIterable, Equatable, Sendable {
    /// Informational lifecycle or diagnostic message.
    case info
    /// Non-fatal warning or client 4xx condition.
    case warning
    /// Failure, exception, traceback, or server 5xx condition.
    case error
    /// HTTP inference request or throughput telemetry line.
    case request
}

/// Parsed line returned by `LogTailer`.
public struct LogEntry: Identifiable, Equatable, Sendable {
    /// Zero-based sequential position within the tailed slice.
    public let id: Int

    /// Original log line text without trailing newline characters.
    public let rawLine: String

    /// Classified severity or request category.
    public let level: LogLevel

    /// Creates a parsed log entry.
    public init(id: Int, rawLine: String, level: LogLevel) {
        self.id = id
        self.rawLine = rawLine
        self.level = level
    }
}

/// Bounded asynchronous log-file tail reader actor capping both byte I/O and retained line count.
public actor LogTailer {
    /// Default maximum tail read size (256 KiB).
    public static let defaultMaxBytes = 256 * 1024

    /// Default maximum number of lines returned from a tail read.
    public static let defaultMaxLines = 5_000

    /// Filesystem URL of the log file being tailed.
    public let fileURL: URL

    /// Maximum bytes read from the end of `fileURL`.
    public let maxBytes: Int

    /// Maximum lines retained in the returned tail slice.
    public let maxLines: Int

    /// Creates a bounded log tailer for `fileURL`.
    public init(
        fileURL: URL = AnvilPaths.serverLogURL(),
        maxBytes: Int = LogTailer.defaultMaxBytes,
        maxLines: Int = LogTailer.defaultMaxLines
    ) {
        self.fileURL = fileURL
        self.maxBytes = max(1024, maxBytes)
        self.maxLines = max(1, maxLines)
    }

    /// Reads and classifies the trailing lines of `fileURL` without loading the entire file into memory.
    public func readTail() -> [LogEntry] {
        guard let handle = try? FileHandle(forReadingFrom: fileURL) else {
            return []
        }
        defer { try? handle.close() }

        let fileSize: UInt64
        do {
            fileSize = try handle.seekToEnd()
        } catch {
            return []
        }
        guard fileSize > 0 else { return [] }

        let bytesToRead = min(fileSize, UInt64(maxBytes))
        let startOffset = fileSize - bytesToRead

        let data: Data
        do {
            try handle.seek(toOffset: startOffset)
            data = try handle.read(upToCount: Int(bytesToRead)) ?? Data()
        } catch {
            return []
        }
        guard !data.isEmpty else { return [] }

        var text = String(decoding: data, as: UTF8.self)
        if startOffset > 0, let firstNewline = text.firstIndex(of: "\n") {
            // Drop any partial UTF-8 line sliced mid-line at the seek boundary.
            text = String(text[text.index(after: firstNewline)...])
        }

        let rawLines = text
            .split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
            .map { line -> String in
                if line.hasSuffix("\r") {
                    return String(line.dropLast())
                }
                return String(line)
            }

        var trimmedLines = rawLines
        if trimmedLines.last?.isEmpty == true {
            trimmedLines.removeLast()
        }
        let boundedSlice = trimmedLines.suffix(maxLines)

        return boundedSlice.enumerated().map { index, line in
            LogEntry(
                id: index,
                rawLine: line,
                level: Self.classifyLevel(for: line)
            )
        }
    }

    /// Classifies a single log line into `.error`, `.warning`, `.request`, or `.info`.
    public static func classifyLevel(for line: String) -> LogLevel {
        let lower = line.lowercased()
        if lower.contains("error")
            || lower.contains("traceback")
            || lower.contains("exception")
            || lower.contains("fatal")
            || lower.contains("critical")
            || lower.contains("failed")
            || lower.contains("\" 500 ")
            || lower.contains("\" 502 ")
            || lower.contains("\" 503 ")
        {
            return .error
        }
        if lower.contains("warning")
            || lower.contains("[warn]")
            || lower.contains("warn:")
            || lower.contains("deprecated")
            || lower.contains("\" 400 ")
            || lower.contains("\" 404 ")
            || lower.contains("\" 429 ")
        {
            return .warning
        }
        if lower.contains("\"post /v1/")
            || lower.contains("\"get /v1/")
            || lower.contains("http/1.1")
            || lower.contains("tok/s")
            || (lower.contains("prefill") && lower.contains("decode"))
        {
            return .request
        }
        return .info
    }
}
