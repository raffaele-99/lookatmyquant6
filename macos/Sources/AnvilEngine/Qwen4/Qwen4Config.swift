import AnvilCore
import Foundation

/// The fixed dimensions used by the Qwen4 Metal kernels and the checkpoint's text settings.
struct Qwen4Config {
    let directory: URL
    let tableDirectory: URL
    let manifest: [String: Any]
    let format: String
    let routerMode: String?
    let gpuExpertCacheMb: Int
    let hasOverlay: Bool
    let numLayers = 40
    let hiddenSize = 2048
    let vocabSize = 248_320
    let numExperts = 256
    let indexerBudget = 2048
    let indexerGroupSize = 4
    let gdnGateSigmoid: Bool
    let ropeTheta: Double
    let mtpRopeTheta: Double
    let maxContext: Int
    /// The checkpoint numbers PLE layers from one.
    let pleLayerIDs: [Int]
    /// The n-gram table uses the text EOS ID for missing history.
    let eosTokenID: Int
    /// Generation can stop at several distinct tokens.
    let eosTokenIDs: [Int]

    var isSplit: Bool { format == "qwen4-packed-1-split" }
    /// The split expert staging arena holds at most eight rows.
    var prefillChunkSize: Int { isSplit ? 8 : 16 }

    func isFullAttention(_ layer: Int) -> Bool { layer % 4 == 3 }

    /// Validates architectural constraints before mapping weights or creating a Metal context.
    init(
        directory: URL, routerMode: String? = nil, gpuExpertCacheMb: Int = 0,
        fullTable: Bool = false, hfHome: String? = nil
    ) throws {
        func object(_ name: String, optional: Bool = false) throws -> [String: Any] {
            let url = directory.appending(path: name)
            if optional && !FileManager.default.fileExists(atPath: url.path) { return [:] }
            let data = try Data(contentsOf: url)
            guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw AnvilEngineError.invalidManifest("Invalid \(name)")
            }
            return json
        }

        self.directory = directory
        let manifest = try object("manifest.json")
        self.manifest = manifest
        guard let format = manifest["format"] as? String,
            ["qwen4-packed-1", "qwen4-packed-1-split"].contains(format)
        else { throw AnvilEngineError.unsupportedModel("Expected a Qwen4 packed checkpoint") }
        self.format = format
        guard (0...Int.max / 1_048_576).contains(gpuExpertCacheMb) else {
            throw AnvilEngineError.invalidManifest("Invalid GPU expert cache size")
        }
        self.gpuExpertCacheMb = gpuExpertCacheMb
        if let routerMode, routerMode != "auto" {
            let modes = manifest["router_modes"] as? [String] ?? ["stock"]
            guard format == "qwen4-packed-1-split", modes.contains(routerMode) else {
                throw AnvilEngineError.unsupportedModel("Unknown Qwen4 split router \(routerMode)")
            }
            self.routerMode = routerMode
        } else {
            self.routerMode = manifest["default_router_mode"] as? String
        }
        guard manifest["num_layers"] as? Int == numLayers else {
            throw AnvilEngineError.invalidManifest("Qwen4 requires 40 layers")
        }
        hasOverlay = manifest["weight_overlay"] != nil
        if hasOverlay {
            guard format == "qwen4-packed-1",
                let overlay = manifest["weight_overlay"] as? [String: Any],
                overlay["version"] as? Int == 1,
                overlay["kind"] as? String == "layer_linear_overlay",
                overlay["layer_file_pattern"] as? String == "layer_{layer:02d}_overlay.safetensors"
            else { throw AnvilEngineError.invalidManifest("Unsupported Swift attention overlay") }
        }
        let config = try object("config.json")
        guard let text = (config["text_config"] ?? config) as? [String: Any] else {
            throw AnvilEngineError.invalidManifest("Invalid Qwen4 text configuration")
        }
        let dimensions = [
            "num_hidden_layers": numLayers, "hidden_size": hiddenSize, "vocab_size": vocabSize,
            "num_experts": numExperts, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "hc_count": 4, "hc_lowrank": 256,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "indexer_budget": indexerBudget,
            "indexer_compress_ratio": indexerGroupSize, "indexer_head_dim": 128, "indexer_kv_heads": 1,
            "indexer_n_heads": 4, "ple_embed_dim": 2048, "ple_conv_kernel_size": 4, "ngram_size": 3,
            "heads_per_ngram": 8, "full_attention_interval": 4,
        ]
        for (key, expected) in dimensions where text[key] != nil {
            guard text[key] as? Int == expected else {
                throw AnvilEngineError.invalidManifest("Qwen4 requires \(key) = \(expected)")
            }
        }
        if let types = text["layer_types"] {
            let expected = (0..<numLayers).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
            guard types as? [String] == expected else {
                throw AnvilEngineError.invalidManifest("Expected one QSA layer after every three GDN layers")
            }
        }
        guard let ids = (text["ple_layer_ids"] ?? [2]) as? [Int], ids == [2] || ids.isEmpty else {
            throw AnvilEngineError.invalidManifest("Unsupported PLE layer IDs")
        }
        pleLayerIDs = ids
        let declared = manifest["ple_table_repo"] as? String
        if ids.isEmpty || (!fullTable && declared == nil) {
            tableDirectory = directory
        } else {
            let repo = declared ?? "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-ngram-bf16"
            let candidates =
                [directory, directory.appending(path: repo)]
                + Self.snapshots(of: repo, near: directory, hfHome: hfHome)
            guard
                let table = candidates.first(where: { url in
                    let file = url.appending(path: "ple_ngram_meta.json")
                    guard let data = try? Data(contentsOf: file),
                        let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                    else { return false }
                    if meta["format"] as? String == "bf16_sharded" {
                        guard let name = (meta["shards"] as? [String])?.first, !name.contains("/") else { return false }
                        return FileManager.default.isReadableFile(atPath: url.appending(path: name).path)
                    }
                    return !fullTable
                        && FileManager.default.isReadableFile(atPath: url.appending(path: "ple_ngram.bin").path)
                })
            else { throw AnvilEngineError.checkpointNotFound("Qwen4 n-gram table \(repo)") }
            tableDirectory = table
        }
        let gate = text["output_gate_type"] as? String ?? "sigmoid"
        guard ["sigmoid", "silu"].contains(gate) else {
            throw AnvilEngineError.invalidManifest("Unknown GDN gate")
        }
        gdnGateSigmoid = gate == "sigmoid"
        let rope = text["rope_parameters"] as? [String: Any] ?? [:]
        let mtp = text["mtp"] as? [String: Any]
        ropeTheta = (rope["rope_theta"] ?? text["rope_theta"]) as? Double ?? 10_000_000
        mtpRopeTheta = mtp?["rope_theta"] as? Double ?? ropeTheta
        let factor = (rope["partial_rotary_factor"] ?? text["partial_rotary_factor"]) as? Double ?? 0.25
        maxContext = min(262_144, text["max_position_embeddings"] as? Int ?? 262_144)
        guard factor == 0.25, ropeTheta > 0, mtpRopeTheta > 0, maxContext > 0 else {
            throw AnvilEngineError.invalidManifest("Invalid Qwen4 context or rotary embedding settings")
        }

        func eos(_ value: Any?, fallback: [Int]) throws -> [Int] {
            guard let value else { return fallback }
            let ids = (value as? Int).map { [$0] } ?? value as? [Int] ?? []
            guard !ids.isEmpty, ids.allSatisfy({ (0..<248_320).contains($0) }) else {
                throw AnvilEngineError.invalidManifest("Invalid Qwen4 EOS tokens")
            }
            return ids
        }
        let textEOS = try eos(text["eos_token_id"], fallback: [248_044])
        eosTokenID = textEOS[0]
        let generation = try object("generation_config.json", optional: true)
        eosTokenIDs = try eos(generation["eos_token_id"], fallback: textEOS + [248_046])
    }

    /// Finds installed companions in the configured Hub or in the base checkpoint's Hub.
    static func snapshots(of repo: String, near directory: URL, hfHome: String?) -> [URL] {
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else { return [] }
        var hubs: [URL] = []
        if let home = hfHome ?? ProcessInfo.processInfo.environment["HF_HOME"], !home.isEmpty {
            let root = URL(filePath: AnvilPaths.expandPath(home), directoryHint: .isDirectory)
            hubs.append(root.lastPathComponent == "hub" ? root : root.appending(path: "hub"))
        }
        // A Swift overlay can link its configuration to a cached base checkpoint.
        for source in [directory, directory.appending(path: "config.json")] {
            let checkout = source.resolvingSymlinksInPath().deletingLastPathComponent()
            guard ["snapshots", "blobs"].contains(checkout.lastPathComponent) else { continue }
            let base = checkout.deletingLastPathComponent()
            let hub = base.deletingLastPathComponent()
            if base.lastPathComponent.hasPrefix("models--"), !hubs.contains(hub) { hubs.append(hub) }
        }
        return hubs.compactMap { hub in
            let root = hub.appending(path: "models--" + parts.joined(separator: "--"))
            guard let ref = try? String(contentsOf: root.appending(path: "refs/main"), encoding: .utf8)
            else { return nil }
            let revision = ref.trimmingCharacters(in: .whitespacesAndNewlines)
            guard [40, 64].contains(revision.count), revision.allSatisfy(\.isHexDigit) else { return nil }
            return root.appending(path: "snapshots/\(revision)")
        }
    }
}
