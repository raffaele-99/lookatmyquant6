import AnvilCore
import CAnvilGlimmer
import CAnvilMetalCore
import CryptoKit
import Foundation

/// Loads a text configuration from a text-only or multimodal Glimmer checkpoint.
struct GlimmerConfiguration: Decodable {
    let hiddenSize: Int
    let numHiddenLayers: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let vocabSize: Int
    let slidingWindow: Int
    let rmsNormEps: Float
    let postNormEps: Float?
    let qkScaleFactor: Float?
    let outputMultiplier: Float?
    let finalLogitSoftcapping: Float?
    let layerTypes: [String]?
    let layerRopeTheta: [Float]?
    let ropeTheta: Float?
    let tieWordEmbeddings: Bool?
    let bosTokenId: Int?

    func sliding(_ index: Int) -> Bool {
        if let layerTypes { return layerTypes[index] == "sliding_attention" }
        return index % 4 != 3
    }

    func validate() throws {
        guard hiddenSize == 6656, intermediateSize == 19968, numAttentionHeads == 32,
            numKeyValueHeads == 2, headDim == 128, numHiddenLayers == 52,
            slidingWindow == 2048, (1...1_048_576).contains(vocabSize),
            layerTypes?.count ?? 52 == 52, layerRopeTheta?.count ?? 52 == 52,
            rmsNormEps > 0, (postNormEps ?? 1e-8) > 0,
            (0..<52).filter(sliding).count == 39
        else { throw AnvilEngineError.invalidManifest("Expected Muse Glimmer 1.5 30B geometry") }
    }
}

private struct GlimmerManifest: Decodable {
    struct HotEmbedding: Decodable {
        let file: String
        let byteOffset: Int?
    }

    let format: String
    let shards: [String]
    let hotEmbed: HotEmbedding?
}

/// Retains the file mappings for every descriptor used by the native engine.
final class GlimmerModel {
    let runtime: MetalRuntime
    let engine: OpaquePointer
    let config: GlimmerConfiguration
    let eos: Set<Int>
    let embeddings: GlimmerEmbeddings
    let decodeInput: ManagedMetalBuffer?
    let lmHead: GlimmerLinearDesc
    let finalNormView: LamqPtrView
    let finalNormType: Int32
    let fingerprint: String
    private let weights: GlimmerWeights
    private var frequencies: [Float: ManagedMetalBuffer] = [:]
    private(set) var prefillLayers: [GlimmerPrefillLayerDesc] = []

    init(directory: URL, format: String, runtime: MetalRuntime) throws {
        guard let engine = runtime.glimmerEngine else {
            throw AnvilEngineError.metalInitializationFailed("Missing Glimmer decoder")
        }
        self.runtime = runtime
        self.engine = engine

        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        var digest = SHA256()
        digest.update(data: data)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw AnvilEngineError.invalidManifest("Expected a Glimmer configuration")
        }
        let text = root.merging(root["text_config"] as? [String: Any] ?? [:]) { _, value in value }
        let cfg = try decoder.decode(GlimmerConfiguration.self, from: JSONSerialization.data(withJSONObject: text))
        try cfg.validate()
        config = cfg
        let generation = directory.appending(path: "generation_config.json")
        var stopIDs = Set<Int>()
        func addStops(_ value: Any?) {
            if let ids = value as? [Int] { stopIDs.formUnion(ids) }
            if let id = value as? Int { stopIDs.insert(id) }
        }
        addStops(root["eos_token_id"])
        addStops(text["eos_token_id"])
        if FileManager.default.fileExists(atPath: generation.path) {
            let values = try JSONSerialization.jsonObject(with: Data(contentsOf: generation)) as? [String: Any]
            addStops(values?["eos_token_id"])
        }
        eos = stopIDs

        func file(_ name: String) throws -> URL {
            guard !name.isEmpty, !name.hasPrefix("/"), !name.split(separator: "/").contains(".."),
                !name.contains("\0")
            else { throw AnvilEngineError.invalidManifest("Invalid shard path") }
            let url = directory.appending(path: name)
            let info = try url.resolvingSymlinksInPath().resourceValues(forKeys: [
                .fileSizeKey, .contentModificationDateKey,
            ])
            digest.update(
                data: Data(
                    "\(name)|\(info.fileSize ?? 0)|\(info.contentModificationDate?.timeIntervalSince1970 ?? 0)".utf8))
            return url
        }

        var manifest: GlimmerManifest?
        let urls: [URL]
        if format == "glimmer-lamq-1" {
            let primary = directory.appending(path: ModelCatalog.glimmerManifestFile)
            let manifestURL =
                FileManager.default.fileExists(atPath: primary.path)
                ? primary : directory.appending(path: "manifest.json")
            let data = try Data(contentsOf: manifestURL)
            digest.update(data: data)
            let bundle = try decoder.decode(GlimmerManifest.self, from: data)
            guard bundle.format == format, !bundle.shards.isEmpty else {
                throw AnvilEngineError.invalidManifest("Invalid Glimmer bundle")
            }
            manifest = bundle
            urls = try bundle.shards.map(file)
        } else {
            let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
            urls = try names.filter { $0.hasSuffix(".safetensors") }.sorted().map(file)
        }
        let weights = try GlimmerWeights(files: urls, runtime: runtime, languageOnly: true)
        self.weights = weights
        let h = cfg.hiddenSize
        let v = cfg.vocabSize
        if let table = manifest?.hotEmbed {
            embeddings = try GlimmerEmbeddings(hot: file(table.file), offset: table.byteOffset ?? 0, rows: v, width: h)
        } else {
            embeddings = try GlimmerEmbeddings(weights: weights, rows: v, width: h)
        }
        decodeInput = embeddings.gpuTable == nil ? try runtime.allocate(byteCount: 16 * h * 2) : nil
        fingerprint = digest.finalize().map { String(format: "%02x", $0) }.joined()
        lmHead = try weights.linear(
            cfg.tieWordEmbeddings == true ? "model.embed_tokens" : "lm_head", input: h, output: v)
        let norm = try weights.tensor("model.norm.weight", ["BF16", "F32", "F16"], [h])
        finalNormView = norm.view
        finalNormType = Self.normType(norm)
        try bind()
    }

    private func bind() throws {
        let c = config
        var model = GlimmerModelDesc()
        model.hidden_size = UInt32(c.hiddenSize)
        model.intermediate_size = UInt32(c.intermediateSize)
        model.num_hidden_layers = UInt32(c.numHiddenLayers)
        model.num_attention_heads = UInt32(c.numAttentionHeads)
        model.num_key_value_heads = UInt32(c.numKeyValueHeads)
        model.head_dim = UInt32(c.headDim)
        model.vocab_size = UInt32(c.vocabSize)
        model.sliding_window = UInt32(c.slidingWindow)
        model.rms_norm_eps = c.rmsNormEps
        model.post_norm_eps = c.postNormEps ?? 1e-8
        model.qk_scale_factor = c.qkScaleFactor ?? 3.87
        model.output_multiplier = c.outputMultiplier ?? 0.196116135
        model.final_logit_softcapping = c.finalLogitSoftcapping ?? 20
        if let table = embeddings.gpuTable {
            model.has_gpu_embed = 1
            model.embed_table = table
        }
        model.final_norm_w = finalNormView
        model.final_norm_w_is_f32 = finalNormType
        model.file_mask = 3
        model.lm_head = lmHead

        let layers = try (0..<c.numHiddenLayers).map(layer)
        if prefillLayers.count != layers.count { prefillLayers.removeAll() }
        let result = layers.withUnsafeBufferPointer {
            model.layers = $0.baseAddress
            return glimmer_engine_bind_model(engine, &model)
        }
        try checkGlimmer(result, "model binding")
    }

    private static func normType(_ w: TensorSlice) -> Int32 {
        switch w.dtype {
        case "F32": return 1
        case "F16": return 2
        default: return 0
        }
    }

    private func layer(_ index: Int) throws -> GlimmerLayerDesc {
        let prefix = "model.layers.\(index)."
        let h = config.hiddenSize
        let q = config.numAttentionHeads * config.headDim
        let kv = config.numKeyValueHeads * config.headDim
        let i = config.intermediateSize
        let sliding = config.sliding(index)
        var d = GlimmerLayerDesc()
        d.layer_idx = Int32(index)
        d.is_sliding = sliding ? 1 : 0
        d.rope_theta = config.layerRopeTheta?[index] ?? (sliding ? config.ropeTheta ?? 500_000 : 0)
        d.use_rope = d.rope_theta > 0 ? 1 : 0
        let norms = try ["input", "post_attention", "pre_feedforward", "post_feedforward"].map {
            try weights.tensor(prefix + $0 + "_layernorm.weight", ["BF16", "F32", "F16"], [h])
        }
        d.input_ln_w = norms[0].view
        d.post_attn_ln_w = norms[1].view
        d.pre_ffn_ln_w = norms[2].view
        d.post_ffn_ln_w = norms[3].view
        d.norm_w_is_f32 = Self.normType(norms[0])
        d.norm_flags = 15
        for (j, norm) in norms.enumerated() {
            d.norm_flags |= UInt32(Self.normType(norm)) << (8 + j * 2)
        }

        func projection(_ name: String, _ k: Int, _ m: Int) throws -> GlimmerLinearDesc {
            try weights.linear(prefix + name + "_proj", input: k, output: m)
        }
        func fused(_ name: String) -> Bool {
            ["weight", "trellis", "sm"].contains { weights.contains(prefix + name + "_proj." + $0) }
        }
        if fused("self_attn.qkvg") {
            d.qkvg_proj = try projection("self_attn.qkvg", h, 2 * (q + kv))
        } else {
            d.q_proj = try projection("self_attn.q", h, q)
            d.k_proj = try projection("self_attn.k", h, kv)
            d.v_proj = try projection("self_attn.v", h, kv)
            d.gate_proj = try projection("self_attn.gate", h, q)
        }
        d.o_proj = try projection("self_attn.o", q, h)
        if fused("mlp.gate_up") {
            d.gate_up_proj = try projection("mlp.gate_up", h, 2 * i)
        } else {
            d.mlp_gate_proj = try projection("mlp.gate", h, i)
            d.mlp_up_proj = try projection("mlp.up", h, i)
        }
        d.down_proj = try projection("mlp.down", i, h)
        let mlp =
            d.gate_up_proj.kind == 0
            ? [d.mlp_gate_proj, d.mlp_up_proj, d.down_proj] : [d.gate_up_proj, d.down_proj]
        let projections = [d.q_proj, d.k_proj, d.v_proj, d.gate_proj, d.o_proj] + mlp
        var p = projections.compactMap(\.prefill)
        if p.count == projections.count, !norms.contains(where: { $0.dtype == "F16" }) {
            var layer = GlimmerPrefillLayerDesc()
            layer.mlp_count = UInt32(mlp.count)
            layer.sliding = UInt32(d.is_sliding)
            if p.count == 7 { p.append(GlimmerProjection()) }
            layer.proj = (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7])
            layer.norm = (norms[0].view, norms[1].view, norms[2].view, norms[3].view)
            for j in norms.indices where norms[j].dtype == "F32" { layer.norm_f32_mask |= 1 << j }
            if d.use_rope != 0 {
                if frequencies[d.rope_theta] == nil {
                    let buffer = try runtime.allocate(byteCount: 64 * MemoryLayout<Float>.stride, dynamic: false)
                    let values = buffer.pointer.assumingMemoryBound(to: Float.self)
                    for j in 0..<64 { values[j] = Float(pow(Double(d.rope_theta), -Double(j) / 64)) }
                    frequencies[d.rope_theta] = buffer
                }
                if let freq = frequencies[d.rope_theta] { layer.inv_freq = freq.view }
            }
            prefillLayers.append(layer)
        }
        return d
    }
}

/// Converts native status codes into errors at the Swift boundary.
func checkGlimmer(_ status: Int32, _ operation: String) throws {
    guard status == 0 else {
        throw AnvilEngineError.internalError("Glimmer \(operation) failed with status \(status)")
    }
}
