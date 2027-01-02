import CAnvilGlimmer
import CAnvilMetalCore
import CryptoKit
import Foundation

/// Resolves the companion's nested options before their older top-level equivalents.
private struct DraftConfiguration: Decodable {
    let hiddenSize: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let numHiddenLayers: Int
    let vocabSize: Int
    let blockSize: Int
    let slidingWindow: Int
    let isCausal: Bool
    let rmsNormEps: Float
    let ropeTheta: Float
    let outputMultiplier: Float
    let softcap: Float
    let maskTokenId: Int
    let convGroupSize: Int
    let selectorRank: Int
    let selectorTopK: Int
    let targetLayerIds: [Int]

    private enum Key: String, CodingKey {
        case hiddenSize, intermediateSize, numAttentionHeads, numHeads, numKeyValueHeads, numKvHeads
        case headDim, numHiddenLayers, numLayers, vocabSize, slidingWindow, isCausal, rmsNormEps
        case ropeParameters, ropeTheta, outputMultiplier, finalLogitSoftcapping, draftSoftcap
        case dflashConfig, maskTokenId, convGroupSize, convKernelSize, selectorRank, selectorTopK
        case targetLayerIds, blockSize
    }

    init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: Key.self)
        let options =
            try root.contains(.dflashConfig) && !root.decodeNil(forKey: .dflashConfig)
            ? root.nestedContainer(keyedBy: Key.self, forKey: .dflashConfig) : root

        func option<T: Decodable>(_ key: Key, default fallback: T) throws -> T {
            try options.decodeIfPresent(T.self, forKey: key) ?? root.decodeIfPresent(T.self, forKey: key) ?? fallback
        }

        hiddenSize = try root.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try root.decode(Int.self, forKey: .intermediateSize)
        numAttentionHeads =
            try root.decodeIfPresent(Int.self, forKey: .numAttentionHeads)
            ?? root.decode(Int.self, forKey: .numHeads)
        numKeyValueHeads =
            try root.decodeIfPresent(Int.self, forKey: .numKeyValueHeads)
            ?? root.decode(Int.self, forKey: .numKvHeads)
        numHiddenLayers =
            try root.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
            ?? root.decode(Int.self, forKey: .numLayers)
        headDim = try option(.headDim, default: 128)
        vocabSize = try root.decode(Int.self, forKey: .vocabSize)
        slidingWindow = try option(.slidingWindow, default: 2048)
        blockSize = try option(.blockSize, default: 8)
        isCausal = try option(.isCausal, default: true)
        rmsNormEps = try option(.rmsNormEps, default: Float(1e-6))
        if let theta = try root.decodeIfPresent(Float.self, forKey: .ropeTheta) {
            ropeTheta = theta
        } else if root.contains(.ropeParameters), try !root.decodeNil(forKey: .ropeParameters) {
            let rope = try root.nestedContainer(keyedBy: Key.self, forKey: .ropeParameters)
            ropeTheta = try rope.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000
        } else {
            ropeTheta = 10_000_000
        }
        outputMultiplier = try option(.outputMultiplier, default: Float(1))
        let cap = try option(.finalLogitSoftcapping, default: Float(0))
        softcap = try option(.draftSoftcap, default: cap > 0) ? max(0, cap) : 0
        maskTokenId = try option(.maskTokenId, default: 0)
        targetLayerIds = try option(.targetLayerIds, default: [Int]())
        selectorRank = try option(.selectorRank, default: 256)
        selectorTopK = try option(.selectorTopK, default: 16)
        switch try option(.convKernelSize, default: 0) {
        case 0: convGroupSize = 0
        case 2:
            convGroupSize = try option(.convGroupSize, default: 16)
            guard convGroupSize == 16 else {
                throw AnvilEngineError.invalidManifest("Unsupported DFlash-2 convolution group size")
            }
        default:
            throw AnvilEngineError.invalidManifest("Unsupported DFlash-2 convolution kernel size")
        }
    }

    func validate(target: GlimmerConfiguration) throws {
        let taps = targetLayerIds
        guard hiddenSize == target.hiddenSize, vocabSize == target.vocabSize,
            intermediateSize == target.intermediateSize, headDim == 128, numAttentionHeads == 32,
            numKeyValueHeads == 8, numHiddenLayers == 5, slidingWindow == 2048,
            (2...16).contains(blockSize), (0..<vocabSize).contains(maskTokenId),
            rmsNormEps > 0, ropeTheta > 0, selectorRank == 256,
            (1...32).contains(selectorTopK), taps.count == 5, Set(taps).sorted() == taps,
            taps.allSatisfy({ (0..<target.numHiddenLayers).contains($0) })
        else { throw AnvilEngineError.invalidManifest("Incompatible Glimmer DFlash-2 companion") }
    }
}

extension LamqPtrView {
    fileprivate var draft: GlimmerDF2Tensor { GlimmerDF2Tensor(data: self, is_file_backed: ptr == 0 ? 0 : 1) }
}

extension GlimmerLinearDesc {
    fileprivate func draft() throws -> GlimmerDF2Linear {
        var d = GlimmerDF2Linear()
        d.M = M
        d.K = K
        d.flags = flags & 1
        d.w = (w0.draft, w1.draft, w2.draft, w3.draft, w4.draft, w6.draft)
        switch kind {
        case GLIMMER_LIN_BF16.rawValue: d.kind = 16
        case GLIMMER_LIN_ZP16.rawValue: d.kind = 17
        case GLIMMER_LIN_STQ.rawValue:
            d.kind = aux
            d.flags = flags & 3
            d.w.1 = w2.draft
            d.w.2 = w3.draft
        case GLIMMER_LIN_CERT5P1.rawValue, GLIMMER_LIN_CERT4P1.rawValue:
            d.kind = kind == GLIMMER_LIN_CERT5P1.rawValue ? 105 : 104
            if aux2 & 1 != 0 {
                guard aux == 64 else { throw AnvilEngineError.invalidManifest("DFlash-2 requires groups of 64") }
                d.flags = 1 | ((flags & 1) << 1)
            } else {
                d.flags = (w6.ptr == 0 ? 0 : 8) | (aux2 & 2 == 0 ? 0 : 16)
            }
        case GLIMMER_LIN_Q4.rawValue, GLIMMER_LIN_Q6.rawValue, GLIMMER_LIN_Q8.rawValue:
            guard aux == 64 else { throw AnvilEngineError.invalidManifest("DFlash-2 requires groups of 64") }
            d.kind = UInt32(w0.nbytes * 8 / UInt64(M) / UInt64(K))
        default: throw AnvilEngineError.invalidManifest("Unsupported DFlash-2 linear kind \(kind)")
        }
        return d
    }
}

extension GlimmerDF2Linear {
    /// Builds lossless shortlist tiles while retaining the full head for vocabulary misses.
    fileprivate func compact(
        rows: UnsafeBufferPointer<UInt32>, runtime: MetalRuntime, owners: inout [ManagedMetalBuffer]
    ) throws -> Self {
        let count = rows.count
        let width = Int(K)
        var result = Self()
        result.M = UInt32(count)
        result.K = K
        result.kind = kind
        func allocate(_ bytes: Int) throws -> ManagedMetalBuffer {
            let buffer = try runtime.allocate(byteCount: bytes, dynamic: false)
            owners.append(buffer)
            return buffer
        }
        if (kind == 104 || kind == 105), flags & 1 != 0, count.isMultiple(of: 64) {
            // The native bind pass gathers both Cert planes and metadata in register order.
            result.flags = flags | 64
            let wordsPerLane = kind == 104 ? 11 : 13
            let buffer = try allocate(count * width * wordsPerLane / 16)
            result.w.0 = GlimmerDF2Tensor(data: buffer.view, is_file_backed: 0)
            return result
        }
        guard kind == 4 || kind == 17, count.isMultiple(of: 32), width.isMultiple(of: 256) else {
            // Other head formats retain the native indexed gather.
            return Self()
        }
        result.flags = flags | 4
        let groups = width / 64
        func tile(_ source: GlimmerDF2Tensor, codes: Bool = false) throws -> GlimmerDF2Tensor {
            let stride = codes ? 32 : 2
            guard let input = UnsafeRawPointer(bitPattern: UInt(source.data.ptr)),
                source.data.nbytes >= UInt64(Int(M) * groups * stride)
            else { throw AnvilEngineError.invalidManifest("Truncated DFlash-2 head") }
            let output = try allocate(count * groups * stride)
            let destination = output.pointer
            for (i, row) in rows.enumerated() {
                let lane = i % 32
                for group in 0..<groups {
                    let source = input + (Int(row) * groups + group) * stride
                    let tile = destination + (i / 32 * groups + group) * 32 * stride
                    if codes {
                        // [2, 2, 8, 4, 2] -> [2, 8, 4, 2, 2] packed UInt32 words per tile.
                        let base = (lane / 16 * 8 + lane % 8) * 64 + (lane / 8 % 2) * 8
                        for pair in 0..<4 {
                            memcpy(tile + base + pair * 16, source + pair * 8, 8)
                        }
                    } else {
                        memcpy(tile + lane * 2, source, 2)
                    }
                }
            }
            return GlimmerDF2Tensor(data: output.view, is_file_backed: 0)
        }
        result.w.0 = try tile(w.0, codes: true)
        result.w.1 = try tile(w.1)
        result.w.2 = kind == 17 ? w.2 : try tile(w.2)
        return result
    }

    /// Reuses the K and V rows of a fused QKV projection during target cache updates.
    fileprivate func droppingQueryRows(_ count: Int) throws -> Self {
        let total = UInt64(M)
        guard count > 0, count < M, count.isMultiple(of: 128), M.isMultiple(of: 128) else {
            throw AnvilEngineError.invalidManifest("Misaligned DFlash-2 QKV projection")
        }
        func suffix(_ tensor: GlimmerDF2Tensor) throws -> GlimmerDF2Tensor {
            guard tensor.data.ptr != 0, tensor.data.nbytes.isMultiple(of: total) else {
                throw AnvilEngineError.invalidManifest("Inconsistent DFlash-2 QKV rows")
            }
            let offset = (tensor.data.nbytes / total) * UInt64(count)
            var result = tensor
            result.data.ptr += offset
            result.data.nbytes -= offset
            return result
        }

        var result = self
        result.M -= UInt32(count)
        result.w.0 = try suffix(w.0)
        switch kind {
        case 16: break
        case 17: result.w.1 = try suffix(w.1)  // ZP16 shares the lookup table.
        case 4, 6, 8:
            result.w.1 = try suffix(w.1)
            result.w.2 = try suffix(w.2)
        case 32, 40, 48, 56, 64:
            result.w.2 = try suffix(w.2)  // PAIR1 shares the input scale vector.
        default:
            throw AnvilEngineError.invalidManifest("Unsupported fused DFlash-2 projection")
        }
        return result
    }
}

/// Conditions the companion on committed target layers and proposes a speculative tree.
final class GlimmerDrafter {
    let fingerprint: String
    let taps: [Int]
    let tapMask: UInt64
    let regions: [GlimmerCacheRegion]
    let window: Int
    let shortlist: [Bool]
    private let compactBuffers: [ManagedMetalBuffer]
    private let slidingMask: UInt64
    private let candidateCount: Int
    private let useRingTiles: Bool
    // The native ABI requires both lattice outputs even when Metal expands the tree.
    private var candidates: [Int32]
    private var scores: [Float]
    private let target: GlimmerModel
    private let weights: GlimmerWeights
    private let handle: OpaquePointer
    private let config: DraftConfiguration
    private let mask: ManagedMetalBuffer
    private let anchorRow: ManagedMetalBuffer?
    private let buffers: [ManagedMetalBuffer]
    private let kViews: [LamqPtrView]
    private let vViews: [LamqPtrView]

    init(directory: URL, target: GlimmerModel) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        let c = try decoder.decode(DraftConfiguration.self, from: data)
        try c.validate(target: target.config)
        let runtime = target.runtime
        let files = try FileManager.default.contentsOfDirectory(atPath: directory.path)
            .filter { $0.hasSuffix(".safetensors") }.sorted().map { directory.appending(path: $0) }
        var digest = SHA256()
        digest.update(data: data)
        for file in files {
            let values = try file.resolvingSymlinksInPath().resourceValues(forKeys: [
                .fileSizeKey, .contentModificationDateKey,
            ])
            guard let size = values.fileSize, let date = values.contentModificationDate else {
                throw AnvilEngineError.invalidManifest("Missing file metadata for \(file.lastPathComponent)")
            }
            digest.update(data: Data("\(file.lastPathComponent)|\(size)|\(date.timeIntervalSince1970)\n".utf8))
        }
        fingerprint = digest.finalize().map { String(format: "%02x", $0) }.joined()
        let w = try GlimmerWeights(files: files, runtime: runtime)
        let h = c.hiddenSize
        let v = c.vocabSize
        let rank = c.selectorRank
        self.target = target
        weights = w
        config = c
        candidateCount = min(16, c.selectorTopK)
        useRingTiles = runtime.deviceName == "Apple M6" && glimmer_engine_metal_language_version(target.engine) == 410
        candidates = Array(repeating: 0, count: (c.blockSize - 1) * candidateCount)
        scores = Array(repeating: 0, count: (c.blockSize - 1) * candidateCount * candidateCount)
        taps = c.targetLayerIds
        tapMask = taps.reduce(0) { $0 | (1 << $1) }
        window = c.slidingWindow
        slidingMask = (0..<target.config.numHiddenLayers).filter(target.config.sliding)
            .reduce(0) { $0 | (1 << $1) }

        // Repacked shards can retain the Hugging Face model prefix on individual tensors.
        func resolve(_ key: String, suffixes: [String] = [""]) -> String? {
            [key, "model." + key].first { base in suffixes.contains { w.contains(base + $0) } }
        }
        func tensor(_ key: String, _ shape: [Int]) throws -> GlimmerDF2Tensor {
            try w.tensor(resolve(key) ?? key, ["BF16"], shape).view.draft
        }
        func projection(_ key: String) -> String? {
            resolve(key, suffixes: [".weight", ".trellis"])
        }
        func linear(_ key: String, _ k: Int, _ m: Int) throws -> GlimmerDF2Linear {
            try w.linear(projection(key) ?? key, input: k, output: m).draft()
        }
        func table(_ key: String) throws -> GlimmerDF2Linear {
            guard resolve(key) != nil else { return try linear(key, rank, v) }
            var t = GlimmerDF2Linear()
            t.kind = 16
            t.M = UInt32(v)
            t.K = UInt32(rank)
            t.w.0 = try tensor(key, [v, rank])
            return t
        }

        var model = GlimmerDF2Model()
        model.H = UInt32(h)
        model.Q = UInt32(c.numAttentionHeads)
        model.KV = UInt32(c.numKeyValueHeads)
        model.D = UInt32(c.headDim)
        model.I = UInt32(c.intermediateSize)
        model.layers = UInt32(c.numHiddenLayers)
        model.window = UInt32(window)
        model.causal = c.isCausal ? 1 : 0
        model.conv_group = UInt32(c.convGroupSize)
        model.rank = UInt32(rank)
        // The Metal tree lattice holds at most 16 candidates per position.
        model.top_k = UInt32(candidateCount)
        model.vocab = UInt32(v)
        model.shortlist = model.vocab
        model.max_block = UInt32(c.blockSize)
        model.eps = c.rmsNormEps
        model.theta = c.ropeTheta
        model.out_mult = c.outputMultiplier
        model.softcap = c.softcap
        model.hidden_norm = try tensor("hidden_norm.weight", [h])
        model.norm = try tensor("norm.weight", [h])
        mask = try runtime.allocate(byteCount: 2 * h, dynamic: false)
        try target.embeddings.copyRow(c.maskTokenId, to: mask.pointer)
        model.mask = GlimmerDF2Tensor(data: mask.view, is_file_backed: 0)
        anchorRow = target.embeddings.gpuTable == nil ? try runtime.allocate(byteCount: 2 * h) : nil
        model.head = try target.lmHead.draft()
        var compact: [ManagedMetalBuffer] = []
        var present: [Bool] = []
        if let key = resolve("shortlist_ids") {
            let ids = try w.tensor(key, ["I32", "U32"])
            let count = ids.byteLength / 4
            let values = UnsafeBufferPointer(start: ids.pointer.assumingMemoryBound(to: UInt32.self), count: count)
            guard count <= v, count >= c.selectorTopK, values.allSatisfy({ $0 < v }) else {
                throw AnvilEngineError.invalidManifest("Invalid DFlash-2 shortlist")
            }
            model.ids = ids.view.draft
            model.shortlist = UInt32(count)
            if count < v {
                present = Array(repeating: false, count: v)
                for id in values {
                    guard !present[Int(id)] else {
                        throw AnvilEngineError.invalidManifest("Duplicate DFlash-2 shortlist ID")
                    }
                    present[Int(id)] = true
                }
                if count <= 65_536, ProcessInfo.processInfo.physicalMemory >= 20 << 30 {
                    model.shortlist_head = try model.head.compact(rows: values, runtime: runtime, owners: &compact)
                }
            }
        }
        shortlist = present
        compactBuffers = compact
        model.fc = try linear("fc", h * taps.count, h)
        model.selector = try linear("candidate_selector.hidden_projection", h, rank)
        model.pred = try table("candidate_selector.predecessor_codebook")
        model.succ = try table("candidate_selector.successor_codebook")

        let layers = try (0..<c.numHiddenLayers).map { index in
            let p = "layers.\(index)."
            var layer = GlimmerDF2Layer()
            layer.input_ln = try tensor(p + "input_layernorm.weight", [h])
            layer.post_ln = try tensor(p + "post_attention_layernorm.weight", [h])
            layer.q_norm = try tensor(p + "self_attn.q_norm.weight", [c.headDim])
            layer.k_norm = try tensor(p + "self_attn.k_norm.weight", [c.headDim])
            let q = c.numAttentionHeads * c.headDim
            let kv = c.numKeyValueHeads * c.headDim
            if projection(p + "self_attn.qkv_proj") != nil {
                layer.qkv = try linear(p + "self_attn.qkv_proj", h, q + 2 * kv)
                layer.kv = try layer.qkv.droppingQueryRows(q)
            } else {
                layer.q = try linear(p + "self_attn.q_proj", h, q)
                layer.k = try linear(p + "self_attn.k_proj", h, kv)
                layer.v = try linear(p + "self_attn.v_proj", h, kv)
            }
            layer.o = try linear(p + "self_attn.o_proj", q, h)
            if projection(p + "mlp.gate_up_proj") != nil {
                layer.gate_up = try linear(p + "mlp.gate_up_proj", h, 2 * c.intermediateSize)
            } else {
                layer.gate = try linear(p + "mlp.gate_proj", h, c.intermediateSize)
                layer.up = try linear(p + "mlp.up_proj", h, c.intermediateSize)
            }
            layer.down = try linear(p + "mlp.down_proj", c.intermediateSize, h)
            if c.convGroupSize != 0 {
                layer.att_base = try tensor(p + "attention_conv.base_kernel", [2, 2, h])
                layer.mlp_base = try tensor(p + "mlp_conv.base_kernel", [2, 2, h])
                let channels = 4 * h / c.convGroupSize
                layer.att_conv = try linear(p + "attention_conv.kernel_projection", h, channels)
                layer.mlp_conv = try linear(p + "mlp_conv.kernel_projection", h, channels)
            }
            return layer
        }

        let capacity = c.slidingWindow + 32
        var owners: [ManagedMetalBuffer] = []
        var regions: [GlimmerCacheRegion] = []
        for side in ["k", "v"] {
            for layer in layers.indices {
                let bytes = 2 * c.headDim
                let b = try runtime.allocate(byteCount: bytes * c.numKeyValueHeads * capacity)
                owners.append(b)
                regions.append(
                    GlimmerCacheRegion(
                        name: "draft.\(layer).\(side)", pointer: b.pointer,
                        heads: c.numKeyValueHeads, capacity: capacity, bytesPerRow: bytes, ring: true
                    ))
            }
        }
        self.regions = regions
        buffers = owners
        kViews = owners.prefix(layers.count).map(\.view)
        vViews = owners.suffix(layers.count).map(\.view)
        var error = [CChar](repeating: 0, count: 4096)
        let result = layers.withUnsafeBufferPointer {
            model.layer = $0.baseAddress
            return glimmer_df2_create(runtime.context, &model, &error, 4096)
        }
        guard let result else {
            let detail = error.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw AnvilEngineError.metalInitializationFailed("DFlash-2 \(detail)")
        }
        handle = result
    }

    deinit { glimmer_df2_destroy(handle, 1) }

    private func submit(position: Int, _ body: (inout GlimmerDF2Args) throws -> Int32) throws {
        var args = GlimmerDF2Args()
        args.seen = UInt32(position)
        args.cap = UInt32(window + 32)
        args.ring_cap = args.cap
        let status = try kViews.withUnsafeBufferPointer { keys in
            try vViews.withUnsafeBufferPointer { values in
                args.k = keys.baseAddress
                args.v = values.baseAddress
                return try body(&args)
            }
        }
        try checkGlimmer(status, "DFlash-2 submission")
    }

    /// Appends only accepted rows. A nil buffer borrows the decoder's token-major tap arena.
    func append(position: Int, count: Int, packed: ManagedMetalBuffer? = nil) throws {
        try submit(position: position) { args in
            args.n_keep = UInt32(count)
            if let packed {
                args.tap_mtl_buf = packed.rawMTLBuffer
            } else {
                var length: UInt64 = 0
                args.tap_mtl_buf = glimmer_engine_tap_buffer(
                    target.engine, UInt32(taps.count), &args.tap_offset, &length
                )
            }
            return glimmer_df2_append_kv(handle, &args)
        }
    }

    /// Binds the previous verification rows before the target reuses its tap arena.
    private func bind(_ handoff: GlimmerHandoff, cache: GlimmerKVCache, args: inout GlimmerDF2Args) throws {
        let path = handoff.path
        guard let last = path.last, path.first == 0, last < handoff.width, handoff.width <= 16,
            zip(path, path.dropFirst()).allSatisfy({ $0 < $1 })
        else { throw AnvilEngineError.internalError("Invalid DFlash-2 path") }
        args.n_keep = UInt32(path.count)
        var length: UInt64 = 0
        args.tap_mtl_buf = glimmer_engine_tap_buffer(target.engine, UInt32(taps.count), &args.tap_offset, &length)
        guard args.tap_mtl_buf != nil, length >= (last + 1) * taps.count * config.hiddenSize * 2 else {
            throw AnvilEngineError.internalError("Missing DFlash-2 taps")
        }
        guard path.count < handoff.width else { return }
        args.target_eng = UnsafeMutableRawPointer(target.engine)
        args.target_cache_desc = UnsafeRawPointer(cache.descriptor)
        args.target_start_pos = UInt32(handoff.start)
        args.encode_rollback_fn = { engine, pass, descriptor, keep, start in
            glimmer_engine_encode_rollback(
                OpaquePointer(engine), pass, descriptor?.assumingMemoryBound(to: GlimmerCacheDesc.self), keep, start
            )
        }
        guard last != path.count - 1 else { return }
        // Native compaction saves the selected SWA rows before rollback and moves global metadata too.
        args.compact_target_kv = 1
        args.target_num_layers = UInt32(target.config.numHiddenLayers)
        args.target_n_kv_heads = UInt32(target.config.numKeyValueHeads)
        args.target_head_dim = UInt32(target.config.headDim)
        args.target_swa_mask = slidingMask
        withUnsafeMutableBytes(of: &args.tap_rows) { bytes in
            let rows = bytes.bindMemory(to: UInt32.self)
            for i in path.indices { rows[i] = UInt32(path[i]) }
        }
    }

    /// Commits the final verified path when there is no subsequent proposal.
    func flush(_ handoff: GlimmerHandoff, cache: GlimmerKVCache) throws {
        try submit(position: handoff.start) { args in
            try bind(handoff, cache: cache, args: &args)
            return glimmer_df2_append_kv(handle, &args)
        }
    }

    /// Fuses target compaction, SWA rollback, tap append, drafting and tree expansion in one submission.
    func propose(
        anchor: Int, width: Int, handoff: GlimmerHandoff, cache: GlimmerKVCache,
        policy: GlimmerDraftPolicy, sparse: UInt32
    ) throws -> GlimmerTree {
        let depth = min(config.blockSize, width) - 1
        let words = policy.configuration(
            depth: depth, k: candidateCount, width: width, stops: target.eos,
            bits: cache.descriptor.pointee.global_bits, sparse: sparse, useRingTiles: useRingTiles
        )
        var tree = [Float](repeating: 0, count: 128)
        if let anchorRow {
            try target.embeddings.copyRow(anchor, to: anchorRow.pointer)
        }
        try submit(position: handoff.start) { args in
            try bind(handoff, cache: cache, args: &args)
            args.anchor_id = UInt32(anchor)
            args.block = UInt32(depth + 1)
            if let anchorRow {
                args.anchor_emb = anchorRow.view
            } else {
                var size: UInt64 = 0
                args.embed_mtl_buf = glimmer_engine_embed_buffer(target.engine, &args.embed_offset, &size)
            }
            args.vocab_tier = policy.vocabulary.tier
            return policy.vocabulary.extras.withUnsafeBufferPointer { extras in
                if args.vocab_tier == 0 {
                    args.extra_ids = extras.baseAddress
                    args.extra_count = UInt32(extras.count)
                }
                return words.withUnsafeBufferPointer { cfg in
                    tree.withUnsafeMutableBufferPointer { output in
                        args.tree_cfg = cfg.baseAddress
                        args.tree_out = output.baseAddress
                        return syncPropose(&args)
                    }
                }
            }
        }
        return try GlimmerTree(anchor: anchor, rows: tree, width: width, vocab: config.vocabSize)
    }

    /// Proposes a speculative tree when DFlash-2 KV is already flushed up to `position` (e.g. after wide verify).
    func proposeSynced(
        anchor: Int, position: Int, width: Int, cache: GlimmerKVCache,
        policy: GlimmerDraftPolicy, sparse: UInt32
    ) throws -> GlimmerTree {
        let depth = min(config.blockSize, width) - 1
        let words = policy.configuration(
            depth: depth, k: candidateCount, width: width, stops: target.eos,
            bits: cache.descriptor.pointee.global_bits, sparse: sparse, useRingTiles: useRingTiles
        )
        var tree = [Float](repeating: 0, count: 128)
        if let anchorRow {
            try target.embeddings.copyRow(anchor, to: anchorRow.pointer)
        }
        try submit(position: position) { args in
            args.n_keep = 0
            args.anchor_id = UInt32(anchor)
            args.block = UInt32(depth + 1)
            if let anchorRow {
                args.anchor_emb = anchorRow.view
            } else {
                var size: UInt64 = 0
                args.embed_mtl_buf = glimmer_engine_embed_buffer(target.engine, &args.embed_offset, &size)
            }
            args.vocab_tier = policy.vocabulary.tier
            return policy.vocabulary.extras.withUnsafeBufferPointer { extras in
                if args.vocab_tier == 0 {
                    args.extra_ids = extras.baseAddress
                    args.extra_count = UInt32(extras.count)
                }
                return words.withUnsafeBufferPointer { cfg in
                    tree.withUnsafeMutableBufferPointer { output in
                        args.tree_cfg = cfg.baseAddress
                        args.tree_out = output.baseAddress
                        return proposeOnly(&args)
                    }
                }
            }
        }
        return try GlimmerTree(anchor: anchor, rows: tree, width: width, vocab: config.vocabSize)
    }

    private func proposeOnly(_ args: inout GlimmerDF2Args) -> Int32 {
        candidates.withUnsafeMutableBufferPointer { ids in
            scores.withUnsafeMutableBufferPointer { logits in
                args.cand_ids_out = ids.baseAddress
                args.scores_out = logits.baseAddress
                return glimmer_df2_propose(handle, &args)
            }
        }
    }

    private func syncPropose(_ args: inout GlimmerDF2Args) -> Int32 {
        candidates.withUnsafeMutableBufferPointer { ids in
            scores.withUnsafeMutableBufferPointer { logits in
                args.cand_ids_out = ids.baseAddress
                args.scores_out = logits.baseAddress
                return glimmer_df2_sync_propose(handle, &args)
            }
        }
    }
}

/// Supplements the resident shortlist with recent prompt and completion tokens.
struct GlimmerDraftVocabulary {
    private var present: [Bool]
    private var next = 0
    private var remaining = 0
    private(set) var extras: [Int32] = []
    var tier: UInt32 { remaining > 0 ? 1 : 0 }

    init(shortlist: [Bool], prompt: [Int]) {
        present = shortlist
        guard !present.isEmpty else { return }
        var recent = [Int]()
        var seen = Set<Int>()
        for id in prompt.dropLast(6).reversed() where !present[id] && seen.insert(id).inserted {
            recent.append(id)
            if recent.count == 512 { break }
        }
        for id in recent.reversed() { promote(id) }
        for id in prompt.suffix(6) { observe(id) }
    }

    /// Scores the full vocabulary for six tokens after a miss.
    mutating func observe(_ id: Int) {
        guard !present.isEmpty else { return }
        if !present[id] {
            promote(id)
            remaining = 6
        } else if remaining > 0 {
            remaining -= 1
        }
    }

    private mutating func promote(_ id: Int) {
        if extras.count == 512 {
            present[Int(extras[next])] = false
            extras[next] = Int32(id)
        } else {
            extras.append(Int32(id))
        }
        present[id] = true
        next = (next + 1) % 512
    }
}

/// Per-request tree calibration, prompt lookup and vocabulary selection.
final class GlimmerDraftPolicy {
    private static let prior = [1.0] + Array(repeating: -0.25, count: 15)
    private static let precision = [4.0] + Array(repeating: 2.0, count: 15)
    private(set) var theta = GlimmerDraftPolicy.prior
    private var labels = [(Double, Double, Double, Double)]()
    private var cursor = 0
    private var cycles = 0
    private(set) var vocabulary: GlimmerDraftVocabulary

    // Four match-length buckets, each split by agreement with the Markov candidates.
    private var hits = [
        0.72, 0.32, 0.09, 0.24, 0.83, 0.46, 0.22, 0.42,
        0.91, 0.65, 0.43, 0.62, 0.97, 0.84, 0.69, 0.83,
    ].map { Float($0 * 4) }
    private var trials = [Float](repeating: 4, count: 16)
    private var history: [Int] = []
    private var occurrences: [UInt64: Int] = [:]
    private var previous: [Int] = []
    private var matchLength = 0
    private let normalizedLookup: PromptLookup?

    init(prompt: [Int], shortlist: [Bool], promptText: String? = nil, encode: ((String) -> [Int])? = nil) {
        vocabulary = GlimmerDraftVocabulary(shortlist: shortlist, prompt: prompt)
        if let promptText, let encode {
            let blocks = PromptLookup.extractNormalizedBlocks(from: promptText).map(encode).filter { $0.count >= 4 }
            normalizedLookup = blocks.isEmpty ? nil : PromptLookup(prompt: prompt, normalizedBlocks: blocks)
        } else {
            normalizedLookup = nil
        }
        for token in prompt { push(token) }
    }

    private func push(_ token: Int) {
        history.append(token)
        let end = history.count
        guard end >= 3 else {
            previous.append(0)
            return
        }
        // Glimmer token IDs fit in 18 bits.
        let key = UInt64(history[end - 3]) << 36 | UInt64(history[end - 2]) << 18 | UInt64(token)
        previous.append(occurrences.updateValue(end, forKey: key) ?? 0)
    }

    /// Candidate continuation for dense wide context-copy verification (`T = 25..64`).
    struct WideCopyCandidate: Equatable {
        let matchLength: Int
        let chain: [Int]
        let fromNormalized: Bool
    }

    /// Finds the strongest long suffix match for wide context-copy verification, prioritizing
    /// candidates that qualify (`>= minDraftLength` continuation tokens and strong suffix match).
    func lookupWideChain(
        limit: Int,
        minDraftLength: Int = 24,
        minVerbatimMatch: Int = 5,
        minNormalizedMatch: Int = 6,
        stops: Set<Int> = []
    ) -> WideCopyCandidate? {
        guard limit > 0, history.count >= minVerbatimMatch else { return nil }

        func trimStops(_ span: [Int]) -> [Int] {
            guard !stops.isEmpty, let idx = span.firstIndex(where: stops.contains) else { return span }
            return Array(span.prefix(idx + 1))
        }

        func qualifies(_ matchLen: Int, _ spanCount: Int, _ fromNorm: Bool) -> Bool {
            spanCount >= minDraftLength && matchLen >= (fromNorm ? minNormalizedMatch : minVerbatimMatch)
        }

        var best: WideCopyCandidate?
        func consider(matchLength: Int, chain: [Int], fromNormalized: Bool) {
            let trimmed = trimStops(chain)
            guard !trimmed.isEmpty else { return }
            let cand = WideCopyCandidate(matchLength: matchLength, chain: trimmed, fromNormalized: fromNormalized)
            guard let prev = best else {
                best = cand
                return
            }
            let candQual = qualifies(cand.matchLength, cand.chain.count, cand.fromNormalized)
            let prevQual = qualifies(prev.matchLength, prev.chain.count, prev.fromNormalized)
            if candQual != prevQual {
                if candQual { best = cand }
                return
            }
            if cand.matchLength != prev.matchLength {
                if cand.matchLength > prev.matchLength { best = cand }
                return
            }
            if cand.chain.count != prev.chain.count {
                if cand.chain.count > prev.chain.count { best = cand }
                return
            }
            // Prefer #6663 normalized views on exact ties (strips line-number prefixes across newlines).
            if cand.fromNormalized && !prev.fromNormalized {
                best = cand
            }
        }

        var candidate = previous.last ?? 0
        for _ in 0..<64 {
            guard candidate > 0 else { break }
            var length = 3
            while length < min(64, candidate),
                history[candidate - length - 1] == history[history.count - length - 1]
            {
                length += 1
            }
            if length >= minVerbatimMatch, candidate < history.count {
                let span = Array(history[candidate...].prefix(limit))
                consider(matchLength: length, chain: span, fromNormalized: false)
                if let b = best, !b.fromNormalized, b.matchLength == 64, b.chain.count >= limit {
                    break
                }
            }
            candidate = previous[candidate - 1]
        }

        if let normalizedLookup {
            for match in normalizedLookup.proposeMulti(limit: limit, minLen: minVerbatimMatch, maxBranches: 2) {
                consider(matchLength: match.matchLength, chain: match.span, fromNormalized: match.fromNormalized)
            }
        }

        return best
    }

    /// Updates suffix history, vocabulary, and normalized lookup after a wide context-copy step
    /// without altering DFlash-2 tree calibration weights.
    func observeWide(tokens: [Int]) {
        for token in tokens {
            vocabulary.observe(token)
            push(token)
            normalizedLookup?.push(token)
        }
    }

    /// Finds the longest recent repeated suffix (including `#6663` normalized tool-output views).
    func lookupChain(limit: Int) -> (matchLength: Int, chain: [Int]) {
        matchLength = 0
        var candidate = previous.last ?? 0
        var best = 0
        for _ in 0..<64 {
            guard candidate > 0 else { break }
            var length = 3
            while length < min(64, candidate),
                history[candidate - length - 1] == history[history.count - length - 1]
            {
                length += 1
            }
            if length > matchLength {
                best = candidate
                matchLength = length
            }
            if length == 64 { break }
            candidate = previous[candidate - 1]
        }
        var bestChain: [Int] = best > 0 ? Array(history[best...].prefix(limit)) : []
        if let normalizedLookup,
            let normMatch = normalizedLookup.proposeMulti(limit: limit, minLen: 3, maxBranches: 1).first,
            normMatch.matchLength > matchLength || (normMatch.matchLength == matchLength && normMatch.span.count > bestChain.count)
        {
            matchLength = normMatch.matchLength
            bestChain = normMatch.span
        }
        return (matchLength, bestChain)
    }

    /// Finds the longest recent repeated suffix. The tree kernel can graft its continuation.
    private func lookup(limit: Int) -> [Int] {
        lookupChain(limit: limit).chain
    }

    private func bucket(_ depth: Int) -> Int {
        switch matchLength + depth {
        case ..<5: 0
        case ..<8: 4
        case ..<12: 8
        default: 12
        }
    }

    /// Encodes LamqDf2TreeCfg. Cost includes one parallel draft and the context-dependent target rows.
    func configuration(
        depth: Int, k: Int, width: Int, stops: Set<Int>, bits: UInt32, sparse: UInt32, useRingTiles: Bool = false
    ) -> [UInt32] {
        let limit = width - 1
        let chain = lookup(limit: limit)
        let eos = stops.sorted().compactMap(UInt32.init(exactly:)).prefix(16)
        var words = [UInt32](repeating: 0, count: 128)
        words[0] = UInt32(depth)
        words[1] = UInt32(k)
        words[2] = UInt32(limit)
        words[3] = UInt32(min(2, limit))
        words[4] = UInt32(chain.count)
        words[5] = UInt32(eos.count)
        for i in theta.indices { words[6 + i] = Float(theta[i]).bitPattern }
        let context = sparse > 0 && history.count > 16_384 ? min(history.count, Int(sparse) + 2176) : history.count
        let scale: Float = bits == 0 ? 2.5 : (bits == 8 ? 1.5 : 1)
        let premium = 5 * scale * Float(context) / 262_144
        for i in 0..<limit {
            for agreement in 0..<4 {
                let key = bucket(i) + agreement
                words[22 + 4 * i + agreement] = (hits[key] / trials[key]).bitPattern
            }
            // M6 processes four rows per 64-query SWA tile at offsets from 256 onwards.
            // Price the whole tile once so a partial tile can use its remaining rows.
            let rows = useRingTiles && history.count > 256 ? min(width, (i + 5) / 4 * 4) : i + 2
            let cost: Float = rows == 2 ? 87.5 : (rows == 3 ? 89 : 88 + Float(rows) * 0.5)
            words[82 + i] = (cost + Float(rows - 1) * premium).bitPattern
        }
        for (i, id) in chain.enumerated() { words[97 + i] = UInt32(id) }
        for (i, id) in eos.enumerated() { words[112 + i] = id }
        return words
    }

    /// Only visited parents provide labels. Fit the latest 512 edges every eight proposals.
    func observe(tree: GlimmerTree, verified: GlimmerVerification) {
        for (parent, token) in zip(verified.path, verified.tokens) {
            vocabulary.observe(token)
            push(token)
            normalizedLookup?.push(token)
            let depth = tree.nodes[parent].depth
            for node in tree.nodes where node.parent == parent {
                let hit = node.token == token
                if node.agreement >= 0 {
                    let key = bucket(depth) + node.agreement
                    trials[key] += 1
                    if hit { hits[key] += 1 }
                }
                guard node.probability >= 0 else { continue }
                let q = min(1 - 1e-6, max(1e-6, Double(node.probability)))
                let label = (Double(depth + 1), log(q / (1 - q)), hit ? 1.0 : 0.0, Double(node.cap))
                if labels.count < 512 {
                    labels.append(label)
                } else {
                    labels[cursor] = label
                }
                cursor = (cursor + 1) % 512
            }
        }
        guard tree.nodes.count > 1 else { return }
        cycles += 1
        if cycles.isMultiple(of: 8), !labels.isEmpty {
            glimmer_df2_fit_tree(labels, UInt32(labels.count), &theta, Self.prior, Self.precision)
        }
    }
}
