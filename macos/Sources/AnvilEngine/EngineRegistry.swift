import AnvilCore
import Foundation

/// Resolves checkpoints and selects the matching native Metal 4.1 backend.
public enum AnvilEngineFactory {
    /// Opens a local checkpoint or resolves a Hub repository in the configured cache.
    public static func load(
        config: AnvilConfiguration,
        onDownloadProgress: @Sendable (DownloadStatus) async -> Void = { _ in }
    ) async throws -> any InferenceBackend {
        let storage = VolumeInspector.validateStorage(for: config)
        if let reason = storage.userMessage {
            throw AnvilEngineError.internalError(reason)
        }

        let directory = try await HuggingFaceDownloader().resolveWithProgress(
            config: config, onDownloadProgress: onDownloadProgress
        )
        try Task.checkCancellation()
        let info = try CheckpointInspector.inspect(at: directory)

        do {
            switch info.family {
            case .glimmer:
                return try GlimmerBackend(config: config, directory: directory, inspection: info)
            case .qwen4:
                return try Qwen4Backend(config: config, directory: directory, inspection: info)
            case .mistral5:
                var effective = config
                if effective.globalKv.lowercased() == "q4_0" || effective.globalKv.lowercased() == "q4" {
                    effective.globalKv = "auto"
                }
                return try Mistral5Backend(config: effective, directory: directory, inspection: info)
            }
        } catch let error as DecodingError {
            throw AnvilEngineError.invalidManifest(
                "Cannot decode \(info.family.displayName) metadata (\(error))"
            )
        }
    }
}
