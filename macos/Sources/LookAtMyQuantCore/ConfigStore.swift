import Darwin
import Foundation

/// Atomic JSON persistence for `AppConfig`.
public final class ConfigStore: Sendable {
    public let fileURL: URL

    public init(fileURL: URL = AppPaths.configFileURL()) {
        self.fileURL = fileURL
    }

    /// Loads `AppConfig` from disk. Missing files return defaults; corrupt JSON returns defaults safely.
    public func load() -> AppConfig {
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            return AppConfig()
        }
        do {
            let data = try Data(contentsOf: fileURL)
            let decoder = JSONDecoder()
            return try decoder.decode(AppConfig.self, from: data)
        } catch {
            return AppConfig()
        }
    }

    /// Loads `AppConfig`, throwing on read/decode errors (useful for tests & diagnostics).
    public func loadStrict() throws -> AppConfig {
        let data = try Data(contentsOf: fileURL)
        return try JSONDecoder().decode(AppConfig.self, from: data)
    }

    /// Atomically writes `config` to disk via a temporary sibling file + `rename(2)`.
    public func save(_ config: AppConfig) throws {
        let fm = FileManager.default
        let dirURL = fileURL.deletingLastPathComponent()
        try fm.createDirectory(at: dirURL, withIntermediateDirectories: true)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        var data = try encoder.encode(config)
        data.append(0x0A) // trailing newline for tidy diffs & CLI inspection

        let tempURL = dirURL.appendingPathComponent(".\(fileURL.lastPathComponent).\(UUID().uuidString).tmp")
        try data.write(to: tempURL, options: .withoutOverwriting)

        do {
            try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: tempURL.path)
        } catch {
            // Non-fatal if filesystem ignores POSIX permission attributes.
        }

        let rc = Darwin.rename(tempURL.path, fileURL.path)
        if rc != 0 {
            let errCode = errno
            try? fm.removeItem(at: tempURL)
            throw NSError(
                domain: NSPOSIXErrorDomain,
                code: Int(errCode),
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to atomically replace \(fileURL.path): \(String(cString: strerror(errCode)))",
                ]
            )
        }
    }

    public func exists() -> Bool {
        FileManager.default.fileExists(atPath: fileURL.path)
    }

    /// Returns the filesystem modification date of `config.json` for external-edit detection.
    public func modificationDate() -> Date? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: fileURL.path) else {
            return nil
        }
        return attrs[.modificationDate] as? Date
    }
}
