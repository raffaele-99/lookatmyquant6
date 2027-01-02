import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Geometry of the Qwen4 DFlash-2 sliding-window companion.
private struct DFlashConfiguration: Decodable {
    struct Options: Decodable {
        let targetLayerIds: [Int]
        let maskTokenId: Int
        let blockSize: Int?
        let convKernelSize: Int?
        let convGroupSize: Int?
        let selectorRank: Int?
        let selectorTopK: Int?
        let outputMultiplier: Float?
        let finalLogitSoftcapping: Float?
    }

    let dflashConfig: Options
    let hiddenSize: Int
    let vocabSize: Int
    let numHiddenLayers: Int
    let headDim: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let intermediateSize: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let isCausal: Bool
    let slidingWindow: Int
    let blockSize: Int?

    var block: Int { dflashConfig.blockSize ?? blockSize ?? 8 }

    func validate(target: Qwen4Config) throws {
        let options = dflashConfig
        let ids = options.targetLayerIds
        guard hiddenSize == 2048, vocabSize == target.vocabSize, (1...8).contains(numHiddenLayers),
            headDim == 128, numAttentionHeads == 16, numKeyValueHeads == 2,
            intermediateSize == 6144, rmsNormEps > 0, ropeTheta > 0, (1...262_144).contains(slidingWindow),
            (2...8).contains(block), (0..<vocabSize).contains(options.maskTokenId),
            [0, 2].contains(options.convKernelSize ?? 0), (options.convGroupSize ?? 16) == 16,
            (options.selectorRank ?? 256) == 256, (options.selectorTopK ?? 16) == 16,
            (1...16).contains(ids.count), ids == Set(ids).sorted(),
            ids.allSatisfy({ (0..<target.numLayers).contains($0) })
        else {
            throw AnvilEngineError.invalidManifest("Unsupported Qwen4 DFlash-2 geometry")
        }
    }
}

/// Maps the BF16 DFlash-2 companion and scores a 16-way transition lattice.
final class Qwen4DFlash2: Qwen4DraftModel {
    private let engine: OpaquePointer
    private let weights: Qwen4Weights
    private let draft: Qwen4DraftWeights
    private let config: DFlashConfiguration
    private let captureMask: UInt64
    private let captureFinal: UInt32
    private let rowBytes: Int
    private var cache = Q4DF2CacheDesc()
    private var prefillAux: ManagedMetalBuffer?
    private weak var targetCache: Qwen4KVCache?
    private var pending: (position: Int, count: Int)?

    private(set) var regions: [Qwen4CacheRegion] = []
    private(set) var alternate: Int?

    init(directory: URL, weights: Qwen4Weights) throws {
        let model = weights.config
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        let config = try decoder.decode(DFlashConfiguration.self, from: data)
        try config.validate(target: model)
        engine = weights.engine
        self.weights = weights
        self.config = config
        draft = try Qwen4DraftWeights(url: directory.appending(path: "model.safetensors"), target: weights)
        // Training layer IDs refer to outputs. The target exposes inputs of the following layers.
        let inputs = config.dflashConfig.targetLayerIds.map { $0 + 1 }
        captureMask = inputs.filter { $0 < model.numLayers }.reduce(UInt64(0)) { $0 | (1 << $1) }
        captureFinal = inputs.last == model.numLayers ? 1 : 0
        rowBytes = inputs.count * 2048 * 2
        try bind()
        try allocateRings(runtime: weights.runtime)
    }

    private func bind() throws {
        let options = config.dflashConfig
        var desc = Q4DFlash2Desc()
        desc.n_layers = UInt32(config.numHiddenLayers)
        desc.inter_size = UInt32(config.intermediateSize)
        desc.sliding_window = UInt32(config.slidingWindow)
        desc.is_causal = config.isCausal ? 1 : 0
        desc.conv_taps = UInt32(options.convKernelSize ?? 0)
        desc.cb_bits = 16
        desc.rms_norm_eps = config.rmsNormEps
        desc.rope_theta = config.ropeTheta
        desc.out_mult = options.outputMultiplier ?? 1
        desc.softcap = options.finalLogitSoftcapping ?? 0
        desc.fc = try draft.linear("fc", rows: 2048, columns: rowBytes / 2)
        desc.hidden_norm = try draft.tensor("hidden_norm.weight", [2048])
        desc.norm = try draft.tensor("norm.weight", [2048])
        desc.mask_emb = try weights.store(weights.embeddings([options.maskTokenId]))
        let selector = "candidate_selector."
        desc.sel_hidden_proj = try draft.tensor(selector + "hidden_projection.weight", [256, 2048])
        desc.pred_w = try draft.tensor(selector + "predecessor_codebook", [config.vocabSize, 256])
        desc.succ_w = try draft.tensor(selector + "successor_codebook", [config.vocabSize, 256])
        try bindVocabulary(&desc)
        try withUnsafeMutableBytes(of: &desc.layers) { bytes in
            let layers = bytes.bindMemory(to: Q4DF2LayerDesc.self)
            for index in 0..<config.numHiddenLayers {
                try Task.checkCancellation()
                layers[index] = try layer(index)
            }
        }
        let shader = try MetalRuntime.shaderSource("qwen4_dflash2.metal")
        var message = [CChar](repeating: 0, count: 8192)
        let capacity = message.count
        let result = q4_engine_bind_dflash2(engine, shader, &desc, &message, capacity)
        guard result == 0 else {
            let detail = String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.shaderCompilationFailed("Cannot bind Qwen4 DFlash-2 (\(result)) \(detail)")
        }
    }

    /// Reuses the target's Cert4p1 prefix and the first eleven frequency buckets.
    private func bindVocabulary(_ desc: inout Q4DFlash2Desc) throws {
        let head = weights.head
        guard head.tail_n_mats > 0 else { return }
        desc.wide_stage_mats = head.n_mats
        desc.wide_stage_rows = head.m1
        (desc.wide_tail_mats, desc.wide_tail_rows) = head.draftTail(buckets: 11)
        let prefixBytes = Int(head.m0 + head.m1) * 4
        let tailBytes = Int(desc.wide_tail_rows) * 4
        guard let prefix = UnsafeRawPointer(bitPattern: UInt(head.top_to_vocab.ptr)),
            let tail = UnsafeRawPointer(bitPattern: UInt(head.tail_to_vocab.ptr)),
            head.top_to_vocab.nbytes >= prefixBytes, head.tail_to_vocab.nbytes >= tailBytes
        else { throw AnvilEngineError.invalidManifest("Missing Qwen4 draft vocabulary") }
        let mapping = try weights.allocate(prefixBytes + tailBytes)
        mapping.pointer.copyMemory(from: prefix, byteCount: prefixBytes)
        (mapping.pointer + prefixBytes).copyMemory(from: tail, byteCount: tailBytes)
        desc.wide_d_ids = mapping.view
    }

    private func layer(_ index: Int) throws -> Q4DF2LayerDesc {
        let base = "layers.\(index)."
        let attention = base + "self_attn."
        let mlp = base + "mlp."
        var layer = Q4DF2LayerDesc()
        layer.input_layernorm = try draft.tensor(base + "input_layernorm.weight", [2048])
        layer.post_attention_layernorm = try draft.tensor(base + "post_attention_layernorm.weight", [2048])
        layer.q_norm = try draft.tensor(attention + "q_norm.weight", [128])
        layer.k_norm = try draft.tensor(attention + "k_norm.weight", [128])
        layer.qkv_proj = try draft.projection([
            (attention + "q_proj", 2048), (attention + "k_proj", 256), (attention + "v_proj", 256),
        ])
        // The append pass reads just the two suffix matrices of the fused QKV projection.
        layer.kv_proj = layer.qkv_proj
        layer.kv_proj.M = 512
        layer.kv_proj.w0.ptr += 2048 * 2048 * 2
        layer.kv_proj.w0.nbytes = 512 * 2048 * 2
        layer.o_proj = try draft.linear(attention + "o_proj", rows: 2048)
        layer.gate_up_proj = try draft.projection([(mlp + "gate_proj", 6144), (mlp + "up_proj", 6144)])
        layer.down_proj = try draft.linear(mlp + "down_proj", rows: 2048, columns: 6144)
        if config.dflashConfig.convKernelSize == 2 {
            layer.att_conv_base = try draft.tensor(base + "attention_conv.base_kernel", [2, 2, 2048])
            layer.att_conv_proj = try draft.linear(base + "attention_conv.kernel_projection", rows: 512)
            layer.mlp_conv_base = try draft.tensor(base + "mlp_conv.base_kernel", [2, 2, 2048])
            layer.mlp_conv_proj = try draft.linear(base + "mlp_conv.kernel_projection", rows: 512)
        }
        return layer
    }

    private func allocateRings(runtime: MetalRuntime) throws {
        let capacity = config.slidingWindow + 16
        let bytes = 2 * capacity * 128 * MemoryLayout<UInt16>.stride
        try Qwen4KVCache.checkHeadroom(bytes: 2 * config.numHiddenLayers * bytes)
        cache.n_layers = UInt32(config.numHiddenLayers)
        cache.cap = UInt32(capacity)
        cache.ring_cap = cache.cap
        for layer in 0..<config.numHiddenLayers {
            let key = try runtime.allocate(byteCount: bytes)
            let value = try runtime.allocate(byteCount: bytes)
            withUnsafeMutableBytes(of: &cache.k_ring) { $0.bindMemory(to: LamqPtrView.self)[layer] = key.view }
            withUnsafeMutableBytes(of: &cache.v_ring) { $0.bindMemory(to: LamqPtrView.self)[layer] = value.view }
            for (name, buffer) in [("k", key), ("v", value)] {
                regions.append(
                    Qwen4CacheRegion(
                        name: "dflash2.\(layer).\(name)", buffer: buffer, heads: 2, capacity: capacity
                    ))
            }
        }
    }

    func prepare(cache: Qwen4KVCache) throws {
        targetCache = cache
        pending = nil
        alternate = nil
    }

    func capture(_ args: inout Q4ForwardArgs) {
        args.aux_capture_mask = captureMask
        args.aux_capture_final = captureFinal
        args.aux_out = LamqPtrView(ptr: 0, nbytes: UInt64(args.T) * UInt64(rowBytes))
    }

    func beginBatchedPrefill(maxChunk: Int) throws {
        guard maxChunk > 0 else { return }
        let needed = maxChunk * rowBytes
        if let existing = prefillAux, existing.byteLength >= needed { return }
        prefillAux = try weights.runtime.allocate(byteCount: needed, dynamic: true)
    }

    func configureBatchedPrefill(_ args: inout Q4PrefillArgs, count: Int) throws {
        let needed = count * rowBytes
        if prefillAux == nil || (prefillAux?.byteLength ?? 0) < needed {
            try beginBatchedPrefill(maxChunk: count)
        }
        guard let prefillAux else { throw AnvilEngineError.internalError("Missing DFlash-2 prefill capture buffer") }
        args.aux_capture_mask = captureMask
        args.aux_capture_final = captureFinal
        args.aux_out = LamqPtrView(ptr: prefillAux.view.ptr, nbytes: UInt64(needed))
    }

    func appendBatchedPrefill(tokens: [Int], position: Int) throws {
        guard pending == nil, let prefillAux, tokens.count * rowBytes <= prefillAux.byteLength else {
            throw AnvilEngineError.internalError("Invalid DFlash-2 batched target path")
        }
        let view = LamqPtrView(ptr: prefillAux.view.ptr, nbytes: UInt64(tokens.count * rowBytes))
        cache.seen = UInt32(position)
        let result = q4_engine_df2_prefill_kv(engine, &cache, view, UInt32(tokens.count), UInt32(position))
        guard result == 0 else {
            throw AnvilEngineError.internalError("DFlash-2 batched append failed (\(result))")
        }
        cache.seen = UInt32(position + tokens.count)
    }

    func endBatchedPrefill() {
        prefillAux = nil
    }

    /// Compacts a DFS path in place, then submits up to eight rows per native append.
    func append(tokens: [Int], position: Int, rows: [Int], deferProposal: Bool) throws {
        guard pending == nil, zip(rows, rows.dropFirst()).allSatisfy(<),
            let source = q4_engine_io_aux_ptr(engine, UInt32(config.dflashConfig.targetLayerIds.count))
        else { throw AnvilEngineError.internalError("Invalid DFlash-2 target path") }
        for (destination, index) in rows.enumerated() where destination != index {
            (source + rowBytes * destination).copyMemory(from: source + rowBytes * index, byteCount: rowBytes)
        }
        if deferProposal && rows.count <= 8 {
            pending = (position, rows.count)
            return
        }
        try appendFromIOAux(position: position, count: rows.count)
    }

    func flush() throws {
        guard let pending else { return }
        try appendFromIOAux(position: pending.position, count: pending.count)
        self.pending = nil
    }

    private func appendFromIOAux(position: Int, count: Int) throws {
        guard let source = q4_engine_io_aux_ptr(engine, UInt32(config.dflashConfig.targetLayerIds.count)) else {
            throw AnvilEngineError.internalError("Missing DFlash-2 target activations")
        }
        for start in stride(from: 0, to: count, by: 8) {
            let chunk = min(8, count - start)
            let view = LamqPtrView(
                ptr: UInt64(UInt(bitPattern: source + rowBytes * start)), nbytes: UInt64(chunk * rowBytes))
            let offset = UInt32(position + start)
            cache.seen = offset
            let result = q4_engine_df2_append_kv(engine, &cache, view, UInt32(chunk), offset, start == 0 ? 1 : 0)
            guard result == 0 else { throw AnvilEngineError.internalError("DFlash-2 append failed (\(result))") }
        }
    }

    /// Fuses target linear rollback (with deferred GDN) + DFlash-2 KV append + proposal into ONE Metal 4 CB.
    func proposeFused(
        anchor: Int, position: Int, count: Int, commit: Qwen4PendingCommit, eosIDs: [Int]
    ) throws -> (tokens: [Int], committedTarget: Bool)? {
        guard commit.targetSyncMode == 0 || commit.targetSyncMode == 1,
            commit.path.count <= 8, pending == nil,
            let targetCache,
            let source = q4_engine_io_aux_ptr(engine, UInt32(config.dflashConfig.targetLayerIds.count))
        else { return nil }
        for (destination, index) in commit.path.enumerated() where destination != index {
            (source + rowBytes * destination).copyMemory(from: source + rowBytes * index, byteCount: rowBytes)
        }
        let depth = min(config.block - 1, count)
        let input = weights.hasGPUEmbed ? [] : try weights.embeddings([anchor])
        var args = Q4DF2SyncProposeArgs()
        args.do_rollback = commit.targetSyncMode == 1 ? 1 : 0
        args.n_keep = UInt32(commit.path.count)
        args.start_pos = UInt32(commit.startPosition)
        args.blk_len = UInt32(depth + 1)
        args.anchor_id = UInt32(anchor)
        args.use_io_aux = 1
        args.use_gpu_anchor = weights.hasGPUEmbed ? 1 : 0
        args.gdn_write_off = commit.gdnWriteOffset
        args.defer_gdn = commit.deferGDN ? 1 : 0
        cache.seen = args.start_pos
        let result = input.withUnsafeBytes { bytes in
            args.anchor_emb_cpu = bytes.baseAddress
            return q4_engine_df2_sync_propose(
                engine, commit.targetSyncMode == 1 ? targetCache.descriptor : nil, &cache, &args
            )
        }
        guard result == 0 else { throw AnvilEngineError.internalError("DFlash-2 fused sync failed (\(result))") }
        return (select(ids: args.cand_ids_out, scores: args.scores_out, depth: depth), true)
    }

    func propose(anchor: Int, position: Int, count: Int) throws -> [Int] {
        let depth = min(config.block - 1, count)
        let input = weights.hasGPUEmbed ? [] : try weights.embeddings([anchor])
        if let pending {
            guard pending.position + pending.count == position else {
                throw AnvilEngineError.internalError("DFlash-2 proposal does not follow the accepted path")
            }
            var args = Q4DF2SyncProposeArgs()
            args.n_keep = UInt32(pending.count)
            args.start_pos = UInt32(pending.position)
            args.blk_len = UInt32(depth + 1)
            args.anchor_id = UInt32(anchor)
            args.use_io_aux = 1
            args.use_gpu_anchor = weights.hasGPUEmbed ? 1 : 0
            cache.seen = args.start_pos
            let result = input.withUnsafeBytes { bytes in
                args.anchor_emb_cpu = bytes.baseAddress
                return q4_engine_df2_sync_propose(engine, nil, &cache, &args)
            }
            guard result == 0 else { throw AnvilEngineError.internalError("DFlash-2 sync failed (\(result))") }
            self.pending = nil
            return select(ids: args.cand_ids_out, scores: args.scores_out, depth: depth)
        }
        var args = Q4DF2ProposeArgs()
        args.blk_len = UInt32(depth + 1)
        args.anchor_id = UInt32(anchor)
        args.use_gpu_anchor = weights.hasGPUEmbed ? 1 : 0
        cache.seen = UInt32(position)
        let result = input.withUnsafeBytes { bytes in
            args.anchor_emb_cpu = bytes.baseAddress
            return q4_engine_df2_propose(engine, &cache, &args)
        }
        guard result == 0 else { throw AnvilEngineError.internalError("DFlash-2 proposal failed (\(result))") }
        return select(ids: args.cand_ids_out, scores: args.scores_out, depth: depth)
    }

    /// Each row of the transition matrix is conditioned on the preceding candidate.
    private func select<IDs, Scores>(ids: IDs, scores: Scores, depth: Int) -> [Int] {
        withUnsafeBytes(of: ids) { idBytes in
            withUnsafeBytes(of: scores) { scoreBytes in
                let candidates = idBytes.bindMemory(to: Int32.self)
                let logits = scoreBytes.bindMemory(to: Float.self)
                var previous = 0
                return (0..<depth).map { row in
                    let start = (row * 16 + previous) * 16
                    var best = 0
                    var second = 1
                    if logits[start + second] > logits[start + best] { swap(&best, &second) }
                    for index in 2..<16 {
                        if logits[start + index] > logits[start + best] {
                            second = best
                            best = index
                        } else if logits[start + index] > logits[start + second] {
                            second = index
                        }
                    }
                    if row == 0 { alternate = Int(candidates[second]) }
                    previous = best
                    return Int(candidates[row * 16 + best])
                }
            }
        }
    }
}
