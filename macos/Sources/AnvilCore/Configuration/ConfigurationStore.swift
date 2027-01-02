import Darwin
import Foundation

/// Concurrency-safe atomic JSON persistence actor for `AnvilConfiguration`.
public actor ConfigurationStore {
    /// Target filesystem URL of the persisted `config.json` file.
    public let fileURL: URL

    /// Creates a configuration store backed by `fileURL`.
    public init(fileURL: URL = AnvilPaths.configFileURL()) {
        self.fileURL = fileURL
    }

    /// Loads `AnvilConfiguration` from disk, returning safe defaults if missing or corrupt.
    public func load() -> AnvilConfiguration {
        (try? readSnapshot()) ?? AnvilConfiguration()
    }

    /// Loads `AnvilConfiguration` from disk and propagates read or JSON decoding errors.
    public func loadStrict() throws -> AnvilConfiguration {
        try readSnapshot()
    }

    /// Read the initial window state before the asynchronous monitoring loop starts.
    public nonisolated func readSnapshot() throws -> AnvilConfiguration {
        let data = try Data(contentsOf: fileURL)
        return try JSONDecoder().decode(AnvilConfiguration.self, from: data)
    }

    /// Atomically writes `configuration` to disk using a temporary sibling file and `rename(2)`.
    public func save(_ configuration: AnvilConfiguration) throws {
        let fileManager = FileManager.default
        let directoryURL = fileURL.deletingLastPathComponent()
        try fileManager.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        var data = try encoder.encode(configuration)
        data.append(0x0A)

        let tempURL = directoryURL.appendingPathComponent(".\(fileURL.lastPathComponent).\(UUID().uuidString).tmp")
        try data.write(to: tempURL, options: .withoutOverwriting)

        do {
            try fileManager.setAttributes([.posixPermissions: 0o644], ofItemAtPath: tempURL.path)
        } catch {
            // Non-fatal if the underlying filesystem ignores POSIX permissions.
        }

        let result = Darwin.rename(tempURL.path, fileURL.path)
        if result != 0 {
            let errorCode = errno
            try? fileManager.removeItem(at: tempURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(errorCode),
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to atomically replace \(fileURL.path): \(String(cString: strerror(errorCode)))",
                ]
            )
        }
    }

    /// Returns `true` when the configuration file exists on disk.
    public func exists() -> Bool {
        FileManager.default.fileExists(atPath: fileURL.path)
    }

    /// Returns the filesystem modification timestamp of `config.json` for external-edit detection.
    public func modificationDate() -> Date? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: fileURL.path) else {
            return nil
        }
        return attributes[.modificationDate] as? Date
    }
}
