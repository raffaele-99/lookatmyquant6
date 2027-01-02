import CAnvilMetalCore
import CAnvilMistral5
import Foundation

/// Owns every pointer borrowed by the native target and its optional shared-context drafter.
final class Mistral5Weights {
    private let config: Mistral5Config
    private let spine: Mistral5WeightFile
    private let embeddings: ReadOnlyMapping
    private var blocks: [M5TargetBlockDesc] = []
    private var target = M5TargetDesc()
    private var draft: Mistral5WeightFile?
    private var draftExperts: ReadOnlyMapping?

    /// Biases in arena-layer order for the CPU lookahead predictor.
    private(set) var routerBiases: [Float] = []
    let draftVocabularySize = 65_536

    /// Maps the BF16 hot embedding table and builds the target projection views.
    init(directory: URL, config: Mistral5Config) throws {
        self.config = config
        embeddings = try ReadOnlyMapping(url: directory.appending(path: "embed_bf16/embed.bin"))
        guard embeddings.byteLength == 2 * config.dim * config.vocabSize else {
            throw AnvilEngineError.invalidManifest("Expected the complete BF16 embedding table")
        }

        // The C constructor needs all the views before it can create the target's command context.
        // This mapping context needs no shader libraries or archive.
        guard let context = lamq_metal_create(nil) else {
            throw AnvilEngineError.metalInitializationFailed("Cannot create the Mistral 5 mapping context")
        }
        guard lamq_metal_supports_metal4(context) != 0 else {
            lamq_metal_destroy(context)
            throw AnvilEngineError.metalInitializationFailed("Mistral 5 requires Metal 4")
        }
        let runtime = try MetalRuntime(adoptedContext: context) { lamq_metal_destroy(context) }
        spine = try Mistral5WeightFile(directory: directory, runtime: runtime, isDraft: false)
        for block in config.blocks {
            try Task.checkCancellation()
            blocks.append(try makeBlock(block))
        }

        target.dim = UInt32(config.dim)
        target.streams = UInt32(config.streams)
        target.heads = UInt32(config.heads)
        target.head_dim = UInt32(config.headDim)
        target.linear_heads = UInt32(config.linearHeads)
        target.index_heads = UInt32(config.indexHeads)
        target.index_dim = UInt32(config.indexDim)
        target.index_topk = UInt32(config.indexTopK)
        target.experts = UInt32(config.experts)
        target.top_k = UInt32(config.topK)
        target.latent = UInt32(config.latent)
        target.expert_hidden = UInt32(config.expertHidden)
        target.vocab_size = UInt32(config.vocabSize)
        target.fp8_kv = config.fp8KV ? 1 : 0
        target.fp8_index = config.fp8Index ? 1 : 0
        target.norm_eps = config.normEps
        target.index_eps = config.indexEps
        target.n_blocks = UInt32(blocks.count)
        target.readout_reader = try spine.reader("wide_residual_readout")
        target.final_norm = try spine.bf16("norm.weight", [config.dim])
        let books = spine.tables.mixed
        target.mixed_books = try spine.store(books.flatMap { $0 }).view
        target.mixed_shifts = try spine.store(Mistral5WeightTables.shifts).view
        target.fiber128_shared = try spine.store(Mistral5WeightTables.fiber128(books[3])).view
        target.fiber128_r1 = try spine.store(Mistral5WeightTables.fiber128(books[1], lowRate: true)).view
        target.signs_768 = try spine.signs(count: config.latent, seed: 0)
        target.signs_4096 = try spine.signs(count: config.expertHidden, seed: 0)
        target.hot_embed_rows = target.vocab_size
        target.hot_embed_file_backed = 1
        target.hot_embed_table = LamqPtrView(
            ptr: UInt64(UInt(bitPattern: embeddings.pointer)), nbytes: UInt64(embeddings.byteLength))
        target.lm_head = try spine.linear("output", config.vocabSize, config.dim, scoring: true)
    }

    /// The native constructor copies the block descriptors synchronously and borrows the underlying weights.
    func createTarget(archivePath: String?) throws -> OpaquePointer {
        let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
        let mistral = try MetalRuntime.shaderSource("mistral5_kernels.metal")
        let prefill = try MetalRuntime.shaderSource("mistral5_prefill.metal")
        var error = [CChar](repeating: 0, count: 8192)
        let capacity = error.count
        let engine = blocks.withUnsafeBufferPointer { buffer in
            var descriptor = target
            descriptor.blocks = buffer.baseAddress
            return m5_target_create(archivePath, common, mistral, &descriptor, &error, capacity)
        }
        guard let engine else {
            let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("Cannot create the Mistral 5 target. \(detail)")
        }
        error = [CChar](repeating: 0, count: 8192)
        let prefillStatus = m5_target_compile_prefill(engine, prefill, &error, capacity)
        guard prefillStatus == 0 else {
            m5_target_destroy(engine)
            let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("Cannot compile Mistral 5 prefill kernels. \(detail)")
        }
        return engine
    }

    /// Binds the mixer to its checkpoint layer and to the native arena's contiguous MoE index.
    private func makeBlock(_ block: Mistral5Config.Block) throws -> M5TargetBlockDesc {
        var result = M5TargetBlockDesc()
        result.layer_idx = Int32(block.layerIndex)
        result.is_dsa = block.isDSA ? 1 : 0
        result.ffn_kind = block.ffnKind
        result.arena_layer_idx = block.arenaIndex
        result.next_moe_block = block.nextMoEBlock
        result.la_only_block = block.lookaheadBlock
        let layer = "layers.\(block.layerIndex)."
        let attention = layer + "attention"
        result.attn_reader = try spine.reader(attention + "_connection.reader")
        result.attn_norm = try spine.bf16(attention + "_norm.weight", [config.dim])
        (result.attn_write_w, result.attn_keep_w) = try spine.writer(attention, maxForget: config.maxForget)
        if block.isDSA {
            try spine.dsa(attention + ".", into: &result)
        } else {
            try spine.gdp(attention + ".", into: &result)
        }

        switch block.ffnKind {
        case 1:
            let ffn = "layers.\(block.layerIndex + 1).ffn"
            result.dense_reader = try spine.reader(ffn + "_connection.reader")
            result.dense_norm = try spine.bf16(ffn + "_norm.weight", [config.dim])
            (result.dense_write_w, result.dense_keep_w) = try spine.writer(ffn, maxForget: config.maxForget)
            result.dense_w1 = try spine.linear(ffn + ".ffn.w1", 12_288, config.dim)
            result.dense_w2 = try spine.linear(ffn + ".ffn.w2", config.dim, 12_288)
        case 2:
            result.sc_reader = try spine.reader(layer + "shortcut_moe_reader")
            result.ffn_reader = try spine.reader(layer + "ffn_connection.reader")
            (result.ffn_write_w, result.ffn_keep_w) = try spine.writer(layer + "ffn", maxForget: config.maxForget)
            let biases = try spine.moe(layer, into: &result)
            routerBiases.append(
                contentsOf: UnsafeBufferPointer(
                    start: biases.pointer.assumingMemoryBound(to: Float.self), count: config.experts))
        default:
            break
        }
        return result
    }

    /// Shares the full head and embedding mapping. Draft scoring starts with a contiguous Tekken prefix.
    func mtpDescriptor(directory: URL) throws -> M5MtpDesc {
        let root =
            FileManager.default.fileExists(atPath: directory.appending(path: "dense.safetensors").path)
            ? directory : directory.appending(path: "mtp_rtr2")
        guard draft == nil else { throw AnvilEngineError.internalError("MTP weights are already bound") }
        let file = try Mistral5WeightFile(directory: root, runtime: spine.runtime, isDraft: true)
        let experts = try ReadOnlyMapping(url: root.appending(path: "experts.bin"))
        guard experts.byteLength == config.experts * Int(Mistral5Config.recordBytes[4]) else {
            throw AnvilEngineError.invalidManifest("Invalid MTP RTR2 expert bank size")
        }
        var block = M5TargetBlockDesc()
        let layer = "mtp_layers.0."
        try file.dsa(layer + "attention.", into: &block)
        _ = try file.moe(layer, into: &block)
        var descriptor = M5MtpDesc()
        descriptor.dim = target.dim
        descriptor.heads = target.heads
        descriptor.head_dim = target.head_dim
        descriptor.index_heads = target.index_heads
        descriptor.index_dim = target.index_dim
        descriptor.index_topk = target.index_topk
        descriptor.experts = target.experts
        descriptor.top_k = target.top_k
        descriptor.latent = target.latent
        descriptor.expert_hidden = target.expert_hidden
        descriptor.fp8_kv = config.mtpFP8KV ? 1 : 0
        descriptor.fp8_index = config.mtpFP8Index ? 1 : 0
        descriptor.norm_eps = target.norm_eps
        descriptor.index_eps = target.index_eps
        descriptor.mtp_norm_e = try file.bf16("mtp_norm_e.weight", [config.dim])
        descriptor.mtp_norm_h = try file.bf16("mtp_norm_h.weight", [config.dim])
        descriptor.mtp_linear = try file.linear("mtp_linear", config.dim, 2 * config.dim)
        descriptor.mtp_norm = try file.bf16("mtp_norm.weight", [config.dim])
        descriptor.attn_norm = try file.bf16(layer + "attention_norm.weight", [config.dim])
        descriptor.wq = block.dsa_wq
        descriptor.kv = block.dsa_kv
        descriptor.wk = block.dsa_wk
        descriptor.wv = block.dsa_wv
        descriptor.wo = block.dsa_wo
        descriptor.idx_k_norm_w = block.idx_k_norm_w
        descriptor.idx_k_norm_b = block.idx_k_norm_b
        descriptor.idx_q_norm_w = block.idx_q_norm_w
        descriptor.idx_q_norm_b = block.idx_q_norm_b
        descriptor.idx_wk = block.idx_wk
        descriptor.idx_wq_b = block.idx_wq_b
        descriptor.idx_weights_proj = block.idx_weights_proj
        descriptor.shortcut_pre_norm = block.sc_pre_norm
        descriptor.gate = block.gate
        descriptor.router_biases = block.router_biases
        descriptor.down_proj = block.down_proj
        descriptor.routed_norm = block.routed_norm
        descriptor.up_proj = block.up_proj
        descriptor.ffn_norm = block.ffn_norm
        descriptor.sh_w1 = block.sh_w1
        descriptor.sh_w2 = block.sh_w2
        descriptor.expert_bank_file_backed = 1
        descriptor.expert_bank = LamqPtrView(
            ptr: UInt64(UInt(bitPattern: experts.pointer)), nbytes: UInt64(experts.byteLength))
        descriptor.fiber128_rtr2 = try file.store(Mistral5WeightTables.fiber128(file.tables.mixed[0])).view
        descriptor.signs_768 = target.signs_768
        descriptor.signs_4096 = target.signs_4096
        descriptor.hot_embed_rows = target.hot_embed_rows
        descriptor.hot_embed_file_backed = target.hot_embed_file_backed
        descriptor.hot_embed_table = target.hot_embed_table
        descriptor.draft_vocab_size = UInt32(draftVocabularySize)
        descriptor.full_lm_head = target.lm_head
        descriptor.draft_head = target.lm_head
        descriptor.draft_head.M = descriptor.draft_vocab_size
        draft = file
        draftExperts = experts
        return descriptor
    }
}
