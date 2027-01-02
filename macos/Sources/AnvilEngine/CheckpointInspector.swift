import AnvilCore
import Darwin
import Foundation

/// Reads checkpoint metadata and file sizes without opening any weight files.
public enum CheckpointInspector {
    private typealias Metadata = [String: Any]

    /// Inspects a local path after expanding the home directory.
    public static func inspect(at path: String) throws -> CheckpointInspection {
        try inspect(at: URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true))
    }

    /// Reads the local manifest, language configuration and companion declarations.
    ///
    /// Missing dimensions have value zero. The backend validates dimensions before allocating any buffers.
    public static func inspect(at directory: URL) throws -> CheckpointInspection {
        let root = directory.standardizedFileURL
        var isDirectory: ObjCBool = false
        guard root.isFileURL, FileManager.default.fileExists(atPath: root.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else {
            throw AnvilEngineError.checkpointNotFound(root.path)
        }

        let manifest =
            try metadata(at: root.appending(path: ModelCatalog.glimmerManifestFile))
            ?? metadata(at: root.appending(path: "manifest.json")) ?? [:]
        let config = try metadata(at: root.appending(path: "config.json")) ?? [:]
        let format = manifest["format"] as? String
        var fields = manifest
        func merge(_ values: Metadata?) {
            guard let values else { return }
            fields.merge(values) { _, new in new }
            if let text = values["text_config"] as? Metadata {
                fields.merge(text) { _, new in new }
            }
        }
        merge(manifest["text_config"] as? Metadata)
        merge(config)
        merge(manifest["config"] as? Metadata)
        if format?.hasPrefix("mistral5-nano-lamq-") == true {
            merge(try metadata(at: root.appending(path: "params.json")))
        }

        let architectures = fields["architectures"] as? [String] ?? []
        let modelType = fields["model_type"] as? String
        let family: ModelFamily
        let defaultArchitecture: String
        switch format {
        case "glimmer-lamq-1", "muse_glimmer":
            family = .glimmer
            defaultArchitecture = "muse_glimmer"
        case "qwen4-packed-1", "qwen4-packed-1-split":
            family = .qwen4
            defaultArchitecture = "qwen4"
        case let format? where format.hasPrefix("mistral5-nano-lamq-"):
            family = .mistral5
            defaultArchitecture = "nemochonk"
        case nil
        where ["muse_glimmer", "muse_glimmer_text"].contains(modelType?.lowercased() ?? "")
            || architectures.contains(where: { $0.hasPrefix("MuseGlimmer") }):
            family = .glimmer
            defaultArchitecture = "muse_glimmer"
        default:
            let name = format ?? modelType ?? architectures.first ?? "unknown"
            throw AnvilEngineError.unsupportedModel("\(name). Select a glimmer-lamq-1 checkpoint")
        }

        func dimension(_ keys: String...) throws -> Int {
            for key in keys {
                guard let value = fields[key], !(value is NSNull) else { continue }
                guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                    let integer = value as? Int, integer > 0
                else {
                    throw AnvilEngineError.invalidManifest("Expected a positive integer for \(key)")
                }
                return integer
            }
            return 0
        }

        return try CheckpointInspection(
            path: root.path,
            family: family,
            format: format ?? "muse_glimmer",
            architecture: architectures.first ?? fields["architecture"] as? String ?? modelType ?? defaultArchitecture,
            numLayers: dimension("num_hidden_layers", "num_layers", "n_layers"),
            hiddenSize: dimension("hidden_size", "dim"),
            vocabSize: dimension("vocab_size"),
            maxContext: dimension("max_position_embeddings", "max_seq_len", "max_context"),
            hasDrafter: hasDrafter(in: root, manifest: manifest),
            diskBytes: logicalSize(of: root)
        )
    }

    private static func metadata(at file: URL) throws -> Metadata? {
        guard FileManager.default.fileExists(atPath: file.path) else { return nil }
        let data = try Data(contentsOf: file, options: .mappedIfSafe)
        guard let object = try? JSONSerialization.jsonObject(with: data) as? Metadata else {
            throw AnvilEngineError.invalidManifest("Expected a JSON object in \(file.lastPathComponent)")
        }
        return object
    }

    private static func hasDrafter(in root: URL, manifest: Metadata) -> Bool {
        for key in ["dflash2", "mtp", "drafter"] {
            if (manifest[key] as? Metadata)?["enabled"] as? Bool == true || manifest[key] as? Bool == true {
                return true
            }
            var directory: ObjCBool = false
            if FileManager.default.fileExists(atPath: root.appending(path: key).path, isDirectory: &directory),
                directory.boolValue
            {
                return true
            }
        }
        return false
    }

    private struct FileID: Hashable {
        let device: dev_t
        let inode: ino_t
    }

    private static func logicalSize(of directory: URL) throws -> Int64 {
        guard let entries = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: []) else {
            throw AnvilEngineError.checkpointNotFound(directory.path)
        }
        var seen = Set<FileID>()
        var bytes: Int64 = 0
        for case let file as URL in entries where !file.lastPathComponent.hasSuffix(".incomplete") {
            // Standard Hub snapshots link to blobs outside the snapshot. Count each blob once.
            var info = stat()
            guard stat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                seen.insert(FileID(device: info.st_dev, inode: info.st_ino)).inserted
            else { continue }
            bytes += info.st_size
        }
        return bytes
    }
}
