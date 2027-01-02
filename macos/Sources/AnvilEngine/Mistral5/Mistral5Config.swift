import Foundation

/// Validated Nano geometry and streaming policy. Reading this metadata never maps a weight file.
struct Mistral5Config: Sendable {
    /// Checkpoint layer numbers differ from native block numbers and dense arena slots.
    struct Block: Sendable {
        let layerIndex: Int
        let isDSA: Bool
        let ffnKind: Int32
        let arenaIndex: Int32
        let nextMoEBlock: Int32
        let lookaheadBlock: Int32
    }

    /// Validated records in the order expected by the C11 arena.
    struct Bank: Sendable {
        let block: Block
        let rates: [UInt8]
        let offsets: [Int64]
        let byteCount: Int
    }

    static let contextLimit = 262_144
    static let rates = ["rtr1", "rtr1p25", "rtr1p5", "rtr1p75", "rtr2", "rtr2p25", "rtr2p5"]

    /// Both expert matrices have 3,145,728 elements. Each output row has one half-precision scale.
    static let recordBytes: [UInt32] = rates.indices.map {
        UInt32(2 * 768 * 4096 / 32 * (4 + $0) + 2 * (768 + 4096))
    }

    let directory: URL
    let format: String
    let preset: String
    let arenaBytes: Int
    let maxContext: Int
    let dim = 3072
    let vocabSize = 262_144
    let streams = 3
    let heads = 16
    let headDim = 256
    let linearHeads = 24
    let indexHeads = 4
    let indexDim = 128
    let indexTopK = 2048
    let experts = 512
    let topK = 10
    let latent = 768
    let expertHidden = 4096
    let normEps: Float
    let indexEps: Float
    let maxForget: Float
    let fp8KV: Bool
    let fp8Index = true
    let mtpFP8KV: Bool
    let mtpFP8Index = true
    let blocks: [Block]
    let banks: [Bank]

    /// Reads native parameters in preference to equivalent Hugging Face configuration fields.
    init(
        directory: URL,
        preset: String? = nil,
        cacheGB: Double? = nil,
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory,
        fp8KV: Bool? = nil
    ) throws {
        self.directory = directory
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appending(path: "manifest.json"), options: .mappedIfSafe)
        let manifest = try decoder.decode(Manifest.self, from: data)
        guard ["mistral5-nano-lamq-mixed-v1", "mistral5-nano-lamq-v1"].contains(manifest.format),
            manifest.smoke != true
        else { throw AnvilEngineError.unsupportedModel("Expected an assembled Mistral 5 Nano checkpoint") }
        format = manifest.format
        let parameters = try Self.parameters(in: directory, decoder: decoder)
        guard (parameters.dim ?? parameters.hiddenSize) == dim, parameters.vocabSize == vocabSize,
            (parameters.nHeads ?? parameters.numAttentionHeads ?? heads) == heads,
            (parameters.headDim ?? headDim) == headDim, (parameters.nKvHeads ?? 1) == 1,
            (parameters.nope ?? "nope") == "nope", (parameters.squaredReluTanhClampScale ?? 16) == 16,
            (parameters.gdp?.nQkHeads ?? linearHeads) == linearHeads,
            (parameters.gdp?.nVHeads ?? linearHeads) == linearHeads,
            (parameters.gdp?.qkHeadDim ?? 128) == 128, (parameters.gdp?.vHeadDim ?? 64) == 64,
            (parameters.gdp?.convKernelSize ?? 4) == 4, (parameters.gdp?.numHouseholder ?? 3) == 3,
            parameters.gdp?.decay?.lowerBound == nil,
            (parameters.dsa?.nHeads ?? indexHeads) == indexHeads,
            (parameters.dsa?.headDim ?? indexDim) == indexDim,
            (parameters.dsa?.topk ?? indexTopK) == indexTopK, parameters.dsa?.fp8Indexer != false,
            (parameters.moe?.numExperts ?? experts) == experts,
            (parameters.moe?.numExpertsPerTok ?? topK) == topK,
            (parameters.moe?.expertLatentDim ?? latent) == latent,
            (parameters.moe?.expertHiddenDim ?? expertHidden) == expertHidden,
            parameters.moe?.shortcutMoePos1 != false,
            (parameters.residual?.wideResidual?.numResiduals ?? streams) == streams
        else { throw AnvilEngineError.invalidManifest("Unsupported Mistral 5 Nano dimensions or attention layout") }

        maxContext = min(Self.contextLimit, parameters.maxPositionEmbeddings ?? Self.contextLimit)
        normEps = parameters.normEps ?? 1e-5
        indexEps = parameters.dsa?.normEps ?? 1e-6
        maxForget = parameters.residual?.wideResidual?.retention?.maxForget ?? 0.1
        guard maxContext > 0, normEps > 0, indexEps > 0, (0...1).contains(maxForget) else {
            throw AnvilEngineError.invalidManifest("Invalid Nano context, normalisation or residual parameters")
        }
        if let mtp = parameters.mtp {
            guard (mtp.nLayers ?? 1) == 1, (mtp.depth ?? 3) == 3,
                (mtp.dsa?.nHeads ?? indexHeads) == indexHeads, (mtp.dsa?.headDim ?? indexDim) == indexDim,
                (mtp.dsa?.topk ?? indexTopK) == indexTopK, (mtp.dsa?.normEps ?? indexEps) == indexEps,
                mtp.dsa?.fp8Indexer != false
            else { throw AnvilEngineError.invalidManifest("Unsupported Mistral 5 MTP layout") }
        }
        self.fp8KV = fp8KV ?? parameters.dsa?.fp8KvCache ?? true
        // The native drafter can also use FP8 for the stock BF16 companion.
        mtpFP8KV = self.fp8KV
        blocks = try Self.makeBlocks(parameters)
        banks = try Self.makeBanks(manifest, blocks: blocks, experts: experts)
        let indexedBytes = banks.reduce(0) { $0 + $1.byteCount }
        let maximumBytes = 28 * experts * Int(Self.recordBytes[Self.rates.count - 1])
        let totalBytes = manifest.expertBytes ?? (banks.isEmpty ? maximumBytes : indexedBytes)
        guard (1...maximumBytes).contains(totalBytes), banks.isEmpty || totalBytes == indexedBytes else {
            throw AnvilEngineError.invalidManifest("Incorrect total expert bank size")
        }
        let policy = try Self.policy(
            preset: preset, physicalMemory: physicalMemory, cacheGB: cacheGB,
            totalBytes: totalBytes, presets: manifest.presets ?? [:])
        self.preset = policy.name
        arenaBytes = policy.bytes
    }

    private static func parameters(in directory: URL, decoder: JSONDecoder) throws -> Parameters {
        typealias Object = [String: Any]
        var fields = Object()
        for name in ["config.json", "params.json"] {
            let file = directory.appending(path: name)
            guard FileManager.default.fileExists(atPath: file.path) else { continue }
            guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? Object else {
                throw AnvilEngineError.invalidManifest("Invalid \(name)")
            }
            fields.merge(object) { _, new in new }
            if let text = object["text_config"] as? Object {
                fields.merge(text) { _, new in new }
            }
        }
        return try decoder.decode(Parameters.self, from: JSONSerialization.data(withJSONObject: fields))
    }

    /// The 72 checkpoint positions include the dense and routed FFNs of the preceding mixer.
    private static func makeBlocks(_ parameters: Parameters) throws -> [Block] {
        let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        guard (parameters.hybridLayerPattern ?? pattern) == pattern,
            (parameters.nLayers ?? pattern.count) == pattern.count
        else { throw AnvilEngineError.invalidManifest("Expected the 40-block Nano hybrid layer pattern") }
        let layers = Array(pattern)
        let mixers = layers.indices.filter { layers[$0] == "M" || layers[$0] == "*" }
        var arenaIndex: Int32 = 0
        return mixers.enumerated().map { i, layer in
            let ffn = layers[layer + 1]
            let next = i + 1 < mixers.count ? layers[mixers[i + 1] + 1] : nil
            let later = i + 2 < mixers.count ? layers[mixers[i + 2] + 1] : nil
            defer { if ffn == "E" { arenaIndex += 1 } }
            return Block(
                layerIndex: layer, isDSA: layers[layer] == "*",
                ffnKind: ffn == "E" ? 2 : (ffn == "-" ? 1 : 0),
                arenaIndex: ffn == "E" ? arenaIndex : -1,
                nextMoEBlock: next == "E" ? Int32(i + 1) : -1,
                lookaheadBlock: next == "*" && later == "E" ? Int32(i + 2) : -1)
        }
    }

    private static func makeBanks(_ manifest: Manifest, blocks: [Block], experts: Int) throws -> [Bank] {
        // Metadata-only inspection can omit the index. The arena always requires all 28 layers.
        guard let layers = manifest.layers else { return [] }
        let routed = blocks.filter { $0.arenaIndex >= 0 }
        guard layers.count == routed.count else {
            throw AnvilEngineError.invalidManifest("Expected 28 Nano expert banks")
        }
        let mixed = manifest.format == "mistral5-nano-lamq-mixed-v1"
        if mixed {
            let indexBytes = routed.count * experts * 5
            guard manifest.expertRateTable == rates,
                manifest.expertRecordBytes == Dictionary(uniqueKeysWithValues: zip(rates, recordBytes)),
                manifest.expertOffsetUnit == "bytes", manifest.expertOffsetDtype == "uint32",
                manifest.expertRateIdDtype == "uint8", manifest.expertAlignment == 16,
                (manifest.expertIndexBytes ?? indexBytes) == indexBytes
            else { throw AnvilEngineError.invalidManifest("Invalid mixed-rate expert layout") }
        }
        return try routed.map { block in
            let layer = block.layerIndex
            guard let info = layers[String(layer)] else {
                throw AnvilEngineError.invalidManifest("Missing expert layer \(layer)")
            }
            let ids: [UInt8]
            if mixed {
                guard let values = info.expertRateIds, values.count == experts, info.expertOffsets?.count == experts
                else { throw AnvilEngineError.invalidManifest("Invalid expert index length for layer \(layer)") }
                ids = values
            } else {
                guard let rate = info.rate, let id = rates.firstIndex(of: rate),
                    (info.recordBytes ?? recordBytes[id]) == recordBytes[id]
                else { throw AnvilEngineError.unsupportedModel("Unsupported Nano trellis rate in layer \(layer)") }
                ids = Array(repeating: UInt8(id), count: experts)
            }
            var end = 0
            var offsets = [Int64]()
            for (i, id) in ids.enumerated() {
                guard Int(id) < rates.count, !mixed || info.expertOffsets?[i] == end else {
                    throw AnvilEngineError.invalidManifest("Invalid expert \(i) in layer \(layer)")
                }
                offsets.append(Int64(end))
                end += Int(recordBytes[Int(id)])
            }
            return Bank(block: block, rates: ids, offsets: offsets, byteCount: end)
        }
    }

    /// Treats the preset name as unified memory in GiB and the cache override as decimal GB.
    private static func policy(
        preset: String?, physicalMemory: UInt64, cacheGB: Double?, totalBytes: Int, presets: [String: Manifest.Preset]
    ) throws -> (name: String, bytes: Int) {
        var name = preset?.lowercased() ?? "auto"
        let memory = physicalMemory >> 30
        if name.isEmpty || name == "auto" {
            let tiers: [UInt64] = [96, 64, 48, 32, 24, 16]
            let tier: UInt64 = tiers.first(where: { memory >= $0 }) ?? 12
            name = "\(tier)gb"
        }
        if name == "24gb_mac" { name = "24gb" }
        let bytes: Int
        switch name {
        case "12gb": bytes = 1_000_000_000
        case "16gb": bytes = 2_600_000_000
        case "24gb": bytes = 4_450_000_000
        case "32gb": bytes = presets[name]?.expertCacheBytes ?? 12_500_000_000
        case "48gb", "64gb", "96gb", "all": bytes = presets[name]?.expertCacheBytes ?? totalBytes
        default: throw AnvilEngineError.invalidManifest("Unknown Nano streaming preset \(name)")
        }
        var budget = bytes
        if let cacheGB {
            guard cacheGB.isFinite, cacheGB >= 0 else {
                throw AnvilEngineError.invalidManifest("Expected a finite nonnegative expert cache budget")
            }
            budget = Int(min(cacheGB * 1_000_000_000, Double(totalBytes)).rounded())
        }
        guard budget >= 0 else { throw AnvilEngineError.invalidManifest("Negative expert cache budget") }
        return (name, min(totalBytes, budget))
    }
}

private struct Manifest: Decodable {
    struct Layer: Decodable {
        let expertRateIds: [UInt8]?
        let expertOffsets: [Int]?
        let rate: String?
        let recordBytes: UInt32?
    }
    struct Preset: Decodable { let expertCacheBytes: Int? }

    let format: String
    let smoke: Bool?
    let expertBytes: Int?
    let expertRateTable: [String]?
    let expertRecordBytes: [String: UInt32]?
    let expertOffsetUnit: String?
    let expertOffsetDtype: String?
    let expertRateIdDtype: String?
    let expertAlignment: Int?
    let expertIndexBytes: Int?
    let layers: [String: Layer]?
    let presets: [String: Preset]?
}

private struct Parameters: Decodable {
    struct GDP: Decodable {
        struct Decay: Decodable { let lowerBound: Float? }
        let nQkHeads, nVHeads, qkHeadDim, vHeadDim, convKernelSize, numHouseholder: Int?
        let decay: Decay?
    }
    struct DSA: Decodable {
        let nHeads, headDim, topk: Int?
        let normEps: Float?
        let fp8Indexer, fp8KvCache: Bool?
    }
    struct MTP: Decodable {
        let nLayers, depth: Int?
        let dsa: DSA?
    }
    struct MoE: Decodable {
        let numExperts, numExpertsPerTok, expertLatentDim, expertHiddenDim: Int?
        let shortcutMoePos1: Bool?
    }
    struct Residual: Decodable {
        struct Wide: Decodable {
            struct Retention: Decodable { let maxForget: Float? }
            let numResiduals: Int?
            let retention: Retention?
        }
        let wideResidual: Wide?
    }

    let dim, hiddenSize, vocabSize, nLayers, nHeads, numAttentionHeads, headDim, nKvHeads, maxPositionEmbeddings: Int?
    let normEps, squaredReluTanhClampScale: Float?
    let hybridLayerPattern, nope: String?
    let gdp: GDP?
    let dsa: DSA?
    let mtp: MTP?
    let moe: MoE?
    let residual: Residual?
}
