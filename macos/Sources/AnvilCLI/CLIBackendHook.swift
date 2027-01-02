import AnvilCore
import AnvilEngine
import Foundation

/// Connects `AnvilCLI` to `AnvilEngine` for model loading and local checkpoint inspection.
enum CLIBackendHook {
    /// Loads a native `InferenceBackend` for `configuration`, reporting download progress.
    static func loadBackend(
        configuration: AnvilConfiguration,
        onDownloadProgress: @Sendable (DownloadStatus) async -> Void
    ) async throws -> any InferenceBackend {
        try await AnvilEngineFactory.load(
            config: configuration,
            onDownloadProgress: onDownloadProgress
        )
    }

    /// Inspects a local checkpoint directory or cached model repository without loading weight tensors.
    static func inspectCheckpoint(at modelRef: String, hfHome: String? = nil) throws -> CheckpointInspection {
        let resolvedURL = try resolveLocalCheckpointURL(modelRef: modelRef, hfHome: hfHome)
        return try CheckpointInspector.inspect(at: resolvedURL)
    }

    // MARK: - Private Inspection Helpers

    private static func resolveLocalCheckpointURL(modelRef: String, hfHome: String?) throws -> URL {
        let trimmed = modelRef.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw AnvilEngineError.checkpointNotFound(modelRef)
        }

        let fileManager = FileManager.default
        let expanded = AnvilPaths.expandPath(trimmed)
        var isDir: ObjCBool = false
        if fileManager.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            return URL(fileURLWithPath: expanded, isDirectory: true)
        }

        // Check local Hugging Face cache hub snapshot if modelRef looks like org/repo.
        if trimmed.contains("/") {
            let repoFolder = "models--" + trimmed.replacingOccurrences(of: "/", with: "--")
            let cacheRoot: URL
            if let hfHome, !hfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                cacheRoot = URL(fileURLWithPath: AnvilPaths.expandPath(hfHome), isDirectory: true)
            } else if let envHF = ProcessInfo.processInfo.environment["HF_HOME"], !envHF.isEmpty {
                cacheRoot = URL(fileURLWithPath: AnvilPaths.expandPath(envHF), isDirectory: true)
            } else {
                cacheRoot = AnvilPaths.defaultHuggingFaceHome()
            }

            let snapshotsDir = cacheRoot
                .appendingPathComponent("hub", isDirectory: true)
                .appendingPathComponent(repoFolder, isDirectory: true)
                .appendingPathComponent("snapshots", isDirectory: true)

            if let entries = try? fileManager.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) {
                let directories = entries.filter { url in
                    (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
                }
                if let latest = directories.sorted(by: { lhs, rhs in
                    let lDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    let rDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    return lDate > rDate
                }).first {
                    return latest
                }
            }
        }

        throw AnvilEngineError.checkpointNotFound(trimmed)
    }
}
