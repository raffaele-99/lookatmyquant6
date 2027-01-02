import CAnvilMetalCore
import CAnvilQwen4
import Darwin
import Foundation

extension SafetensorsFile {
    /// Checks the external tensor contract before exposing its pointer to Metal.
    func q4Tensor(_ name: String, _ dtype: String, _ shape: [Int]) throws -> TensorSlice {
        let tensor = try tensor(named: name)
        guard tensor.dtype == dtype, tensor.shape == shape else {
            throw AnvilEngineError.invalidManifest("Expected \(name) to have type \(dtype) and shape \(shape)")
        }
        return tensor
    }
}

extension TensorSlice {
    /// Copies a validated, naturally aligned, small metadata vector from the mapping.
    func q4Values<T: BitwiseCopyable>(_ type: T.Type) -> [T] {
        let stride = MemoryLayout<T>.stride
        return (0..<(byteLength / stride)).map { pointer.loadUnaligned(fromByteOffset: $0 * stride, as: type) }
    }

    func q4Floats() throws -> [Float] {
        switch dtype {
        case "BF16": q4Values(UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
        case "F16": q4Values(Float16.self).map(Float.init)
        case "F32": q4Values(Float.self)
        case "I8": q4Values(Int8.self).map(Float.init)
        default: throw AnvilEngineError.invalidManifest("Expected floating-point weights or signs")
        }
    }
}

extension Float {
    /// Round to the nearest BF16 value, with ties to the even significand.
    var q4BF16: UInt16 {
        UInt16(truncatingIfNeeded: (bitPattern &+ 0x7fff &+ ((bitPattern >> 16) & 1)) >> 16)
    }
}

/// Retains the original file mappings, converted projections and borrowed C strings until teardown.
///
/// Native binding copies each descriptor. The payloads stay in these owners for every forward pass.
final class Qwen4Weights {
    typealias Matrix = Qwen4Repack.Matrix

    let engine: OpaquePointer
    let runtime: MetalRuntime
    let luts: SafetensorsFile
    let repack: Qwen4Repack
    private(set) var hasGPUEmbed = true
    let config: Qwen4Config
    private let embedding: Embedding
    private let smallMemory = ProcessInfo.processInfo.physicalMemory < 28 << 30
    private let ple: Qwen4PLE?
    private var files: [SafetensorsFile] = []
    private var allocations: [ManagedMetalBuffer] = []
    private var names: [UnsafeMutablePointer<CChar>] = []
    var coldFiles: [Qwen4ColdFile] = []
    var expertTables: [UInt64: LamqPtrView] = [:]
    var periodicTables: [[UInt64]: LamqPtrView] = [:]
    private(set) var head = Q4LMHeadDesc()

    var hasCertifiedHead: Bool { head.tail_n_mats > 0 }

    /// The native engine changes dense table residency independently of the row permutation.
    /// Keep the validated file mapping outside the always-resident Metal file set.
    private struct Embedding {
        private let file: ReadOnlyMapping
        private let denseOffset: Int
        private let rowsOffset: Int
        let dense: LamqPtrView
        let rows: LamqPtrView

        init(url: URL, vocabulary: Int, runtime: MetalRuntime) throws {
            let index = try SafetensorsFile(url: url, runtime: runtime)
            let weights = try index.q4Tensor("b0.dense", "BF16", [vocabulary, 2048])
            let order = try index.q4Tensor("row_to_local", "I32", [vocabulary])
            let mapping = try ReadOnlyMapping(url: url)
            guard weights.byteOffset <= mapping.byteLength - weights.byteLength,
                order.byteOffset <= mapping.byteLength - order.byteLength
            else { throw AnvilEngineError.invalidManifest("Truncated Qwen4 embedding table") }
            let base = UInt64(UInt(bitPattern: mapping.pointer))
            let ids = mapping.pointer + order.byteOffset
            for i in 0..<vocabulary {
                let row = ids.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)
                guard (0..<vocabulary).contains(Int(row)) else {
                    throw AnvilEngineError.invalidManifest("Invalid Qwen4 embedding row")
                }
            }
            file = mapping
            denseOffset = weights.byteOffset
            rowsOffset = order.byteOffset
            dense = LamqPtrView(ptr: base + UInt64(denseOffset), nbytes: UInt64(weights.byteLength))
            rows = LamqPtrView(ptr: base + UInt64(rowsOffset), nbytes: UInt64(order.byteLength))
        }

        func row(_ token: Int) -> UnsafeRawPointer {
            let local = file.pointer.loadUnaligned(fromByteOffset: rowsOffset + token * 4, as: Int32.self)
            return file.pointer + denseOffset + Int(local) * 4096
        }
    }

    /// Maps a local packed checkpoint and binds its descriptors to the adopted engine.
    init(directory: URL, runtime: MetalRuntime, engine: OpaquePointer, config: Qwen4Config) throws {
        self.engine = engine
        self.runtime = runtime
        self.config = config
        repack = try Qwen4Repack()
        luts = try SafetensorsFile(url: directory.appending(path: "luts.safetensors"), runtime: runtime)
        let steering = try SafetensorsFile(url: directory.appending(path: "steering.safetensors"), runtime: runtime)
        embedding = try Embedding(
            url: directory.appending(path: "embed_packed.safetensors"), vocabulary: config.vocabSize, runtime: runtime)
        ple =
            try config.pleLayerIDs.isEmpty
            ? nil
            : Qwen4PLE(
                config: config, steering: steering, luts: luts, runtime: runtime)
        files.append(steering)
        head = try loadHead(directory: directory)
        var model = Q4ModelDesc()
        model.lm_head = head
        model.n_layers = UInt32(config.numLayers)
        model.indexer_budget = UInt32(config.indexerBudget)
        model.indexer_gs = UInt32(config.indexerGroupSize)
        model.is_split = config.isSplit ? 1 : 0
        model.has_gpu_embed = 1
        model.has_gpu_rows = 1
        model.embed_dense = embedding.dense
        model.embed_rows = embedding.rows
        model.final_mixer = try finalMixer(steering: steering, prefix: "model.language_model")
        let layers = try (0..<config.numLayers).map { index in
            try loadLayer(directory: directory, index: index, steering: steering, tables: luts, mtp: false)
        }
        let result = layers.withUnsafeBufferPointer { descriptors in
            model.layers = descriptors.baseAddress
            return q4_engine_bind_model(engine, &model)
        }
        guard result == 0 else {
            throw AnvilEngineError.metalInitializationFailed("Cannot bind Qwen4 model (\(result))")
        }
    }

    deinit {
        for name in names { free(name) }
    }

    /// Returns BF16 embedding rows for CPU lookup and companion anchor tokens.
    func embeddings(_ tokens: [Int]) throws -> [UInt16] {
        guard tokens.allSatisfy({ (0..<config.vocabSize).contains($0) }) else {
            throw AnvilEngineError.tokenizationFailed("Token ID outside Qwen4 vocabulary")
        }
        var values = [UInt16](repeating: 0, count: tokens.count * 2048)
        values.withUnsafeMutableBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            for (index, token) in tokens.enumerated() {
                memcpy(base + index * 4096, embedding.row(token), 4096)
            }
        }
        return values
    }

    /// Supplies input rows and overlaps PLE decoding with the first native layer.
    func forward(
        _ args: inout Q4ForwardArgs, cache: inout Q4CacheDesc, tokens: [Int], history: [Int]
    ) throws {
        guard (1...config.prefillChunkSize).contains(tokens.count),
            tokens.allSatisfy({ (0..<config.vocabSize).contains($0) }),
            Int(args.start_pos) + tokens.count <= Int(cache.cap)
        else { throw AnvilEngineError.internalError("Invalid Qwen4 forward batch") }
        // Preserve space for large KV allocations on Macs with less than 28 GiB of unified memory.
        let gpuLookup = !smallMemory || cache.cap < 131_072
        if gpuLookup != hasGPUEmbed {
            guard q4_engine_set_embed_residency(engine, gpuLookup ? 1 : 0) == 0 else {
                throw AnvilEngineError.metalInitializationFailed("Cannot change Qwen4 embedding residency")
            }
            hasGPUEmbed = gpuLookup
        }
        args.T = UInt32(tokens.count)
        _ = withUnsafeMutableBytes(of: &args.token_ids) { bytes in
            bytes.bindMemory(to: Int32.self).update(from: tokens.map(Int32.init))
        }
        args.use_x_emb = hasGPUEmbed ? 0 : 1
        if config.isSplit { args.split_io_mode = SystemMemoryMonitor.snapshot().pressure == "normal" ? 0 : 1 }
        let cpu = try hasGPUEmbed ? [] : embeddings(tokens)
        let fill = try ple?.batch(tokens: tokens, history: history, args: args)
        if let fill {
            args.ple_fill_user = Unmanaged.passUnretained(fill).toOpaque()
            args.ple_fill_cb = { context, destination in
                guard let context, let destination else { return -1 }
                return Unmanaged<Qwen4PLE.Batch>.fromOpaque(context).takeUnretainedValue().fill(destination)
            }
        }
        defer {
            args.ple_fill_cb = nil
            args.ple_fill_user = nil
            args.x_emb_cpu = nil
        }
        let result = withExtendedLifetime(fill) {
            cpu.withUnsafeBytes { bytes in
                args.x_emb_cpu = hasGPUEmbed ? nil : bytes.baseAddress
                return q4_engine_forward(engine, &cache, &args)
            }
        }
        guard result == 0 else {
            throw AnvilEngineError.internalError("Qwen4 forward failed (\(result))")
        }
    }

    /// Runs a batched Metal 4 NAX prefill chunk (`1...512` packed, `1...256` split) with overlapped PLE decoding.
    func prefillChunk(
        _ args: inout Q4PrefillArgs, cache: inout Q4CacheDesc, tokens: [Int], history: [Int]
    ) throws {
        let maxChunk = config.isSplit ? 256 : 512
        guard (1...maxChunk).contains(tokens.count),
            tokens.allSatisfy({ (0..<config.vocabSize).contains($0) }),
            Int(args.start_pos) + tokens.count <= Int(cache.cap)
        else { throw AnvilEngineError.internalError("Invalid Qwen4 prefill chunk") }
        let gpuLookup = !smallMemory || cache.cap < 131_072
        if gpuLookup != hasGPUEmbed {
            guard q4_engine_set_embed_residency(engine, gpuLookup ? 1 : 0) == 0 else {
                throw AnvilEngineError.metalInitializationFailed("Cannot change Qwen4 embedding residency")
            }
            hasGPUEmbed = gpuLookup
        }
        args.T = UInt32(tokens.count)
        args.use_x_emb = hasGPUEmbed ? 0 : 1
        if config.isSplit { args.split_io_mode = SystemMemoryMonitor.snapshot().pressure == "normal" ? 0 : 1 }
        let tokenIDs = tokens.map(Int32.init)
        let cpu = try hasGPUEmbed ? [] : embeddings(tokens)
        let fill = try ple?.batchLinear(tokens: tokens, history: history)
        if let fill {
            args.ple_fill_user = Unmanaged.passUnretained(fill).toOpaque()
            args.ple_fill_cb = { context, destination in
                guard let context, let destination else { return -1 }
                return Unmanaged<Qwen4PLE.Batch>.fromOpaque(context).takeUnretainedValue().fill(destination)
            }
        }
        defer {
            args.ple_fill_cb = nil
            args.ple_fill_user = nil
            args.token_ids = nil
            args.x_emb_cpu = nil
        }
        let result = withExtendedLifetime(fill) {
            tokenIDs.withUnsafeBufferPointer { ids in
                cpu.withUnsafeBytes { bytes in
                    args.token_ids = hasGPUEmbed ? ids.baseAddress : nil
                    args.x_emb_cpu = hasGPUEmbed ? nil : bytes.baseAddress
                    return q4_engine_prefill_chunk(engine, &cache, &args)
                }
            }
        }
        guard result == 0 else {
            throw AnvilEngineError.internalError("Qwen4 batched prefill failed (\(result))")
        }
    }

    /// Runs Causal 2-Chunk Half-Layer Stagger ANE+GPU prefill (`T = 1024 = 2x512` or `T = 512 = 2x256`).
    func prefillChunkAne2x(
        _ args: inout Q4PrefillArgs, ane: OpaquePointer, cache: inout Q4CacheDesc, tokens: [Int], history: [Int]
    ) throws {
        guard !config.isSplit, (tokens.count == 512 || tokens.count == 1024),
            tokens.allSatisfy({ (0..<config.vocabSize).contains($0) }),
            Int(args.start_pos) + tokens.count <= Int(cache.cap)
        else { throw AnvilEngineError.internalError("Invalid Qwen4 ANE 2-chunk prefill batch") }
        let gpuLookup = !smallMemory || cache.cap < 131_072
        if gpuLookup != hasGPUEmbed {
            guard q4_engine_set_embed_residency(engine, gpuLookup ? 1 : 0) == 0 else {
                throw AnvilEngineError.metalInitializationFailed("Cannot change Qwen4 embedding residency")
            }
            hasGPUEmbed = gpuLookup
        }
        args.T = UInt32(tokens.count)
        args.use_x_emb = hasGPUEmbed ? 0 : 1
        let tokenIDs = tokens.map(Int32.init)
        let cpu = try hasGPUEmbed ? [] : embeddings(tokens)
        let fill = try ple?.batchLinear(tokens: tokens, history: history)
        if let fill {
            args.ple_fill_user = Unmanaged.passUnretained(fill).toOpaque()
            args.ple_fill_cb = { context, destination in
                guard let context, let destination else { return -1 }
                return Unmanaged<Qwen4PLE.Batch>.fromOpaque(context).takeUnretainedValue().fill(destination)
            }
        }
        defer {
            args.ple_fill_cb = nil
            args.ple_fill_user = nil
            args.token_ids = nil
            args.x_emb_cpu = nil
        }
        let result = withExtendedLifetime(fill) {
            tokenIDs.withUnsafeBufferPointer { ids in
                cpu.withUnsafeBytes { bytes in
                    args.token_ids = hasGPUEmbed ? ids.baseAddress : nil
                    args.x_emb_cpu = hasGPUEmbed ? nil : bytes.baseAddress
                    return q4_engine_prefill_chunk_ane_2x(engine, ane, &cache, &args)
                }
            }
        }
        guard result == 0 else {
            throw AnvilEngineError.internalError("Qwen4 ANE 2-chunk prefill failed (\(result))")
        }
    }

    /// Releases the transient native batched-prefill workspace after prefill finishes.
    func releasePrefillWorkspace() {
        q4_engine_prefill_release_workspace(engine)
    }

    /// Current native batched-prefill workspace allocation in bytes.
    var prefillWorkspaceBytes: UInt64 {
        q4_engine_prefill_workspace_bytes(engine)
    }

    /// The MTP checkpoint uses the same packed layer format with a different steering prefix.
    func mtpLayer(directory: URL, steering: SafetensorsFile) throws -> (Q4LayerDesc, Q4HCDesc) {
        files.append(steering)
        let tables = try mapped(directory.appending(path: "luts.safetensors"))
        return try (
            loadLayer(directory: directory, index: 0, steering: steering, tables: tables, mtp: true),
            finalMixer(steering: steering, prefix: "mtp")
        )
    }

    func mapped(_ url: URL) throws -> SafetensorsFile {
        let file = try SafetensorsFile(url: url, runtime: runtime)
        files.append(file)
        return file
    }

    func allocate(_ bytes: Int) throws -> ManagedMetalBuffer {
        let buffer = try runtime.allocate(byteCount: bytes, dynamic: false)
        allocations.append(buffer)
        return buffer
    }

    func store<T: BitwiseCopyable>(_ values: [T]) throws -> LamqPtrView {
        let buffer = try allocate(values.count * MemoryLayout<T>.stride)
        values.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { buffer.pointer.copyMemory(from: base, byteCount: bytes.count) }
        }
        return buffer.view
    }

    func keepString(_ name: String) throws -> UnsafePointer<CChar> {
        guard let pointer = strdup(name) else {
            throw AnvilEngineError.metalInitializationFailed("Cannot retain Qwen4 kernel name")
        }
        names.append(pointer)
        return UnsafePointer(pointer)
    }

    /// Uses a single view for adjacent BF16 projections and fuses discontiguous rows only when necessary.
    func concatenate(_ tensors: [TensorSlice]) throws -> LamqPtrView {
        guard let first = tensors.first else { throw AnvilEngineError.invalidManifest("Empty projection") }
        let size = tensors.reduce(0) { $0 + $1.byteLength }
        if zip(tensors, tensors.dropFirst()).allSatisfy({
            $0.rawMTLBuffer == $1.rawMTLBuffer && $0.byteOffset + $0.byteLength == $1.byteOffset
        }) {
            return LamqPtrView(ptr: first.view.ptr, nbytes: UInt64(size))
        }
        let result = try allocate(size)
        var offset = 0
        for tensor in tensors {
            (result.pointer + offset).copyMemory(from: tensor.pointer, byteCount: tensor.byteLength)
            offset += tensor.byteLength
        }
        return result.view
    }

    /// Converts only projections whose disk representation differs from the native descriptor.
    func projection(_ parts: [Matrix], bits: Int, forceAffine: Bool = false) throws -> Q4LinearDesc {
        guard let first = parts.first, (256...8192).contains(first.columns),
            first.columns.nonzeroBitCount == 1, parts.allSatisfy({ $0.columns == first.columns })
        else { throw AnvilEngineError.invalidManifest("Invalid projection dimensions") }
        let rows = parts.reduce(0) { $0 + $1.rows }
        let elements = rows * first.columns
        var result = Q4LinearDesc()
        result.M = UInt32(rows)
        result.K = UInt32(first.columns)
        if !forceAffine, first.bits >= 16, parts.allSatisfy({ $0.bits == first.bits }) {
            result.kind = first.bits == 16 ? Q4_LIN_BF16.rawValue : Q4_LIN_FP16.rawValue
            result.w0 = try concatenate(parts.map(\.codes))
            return result
        }
        switch bits {
        case 4: result.kind = Q4_LIN_Q4.rawValue
        case 5: result.kind = Q4_LIN_Q5.rawValue
        case 6: result.kind = Q4_LIN_Q6.rawValue
        case 8: result.kind = Q4_LIN_Q8.rawValue
        default: throw AnvilEngineError.unsupportedModel("Unsupported affine projection width")
        }
        let weights = try allocate(elements * bits / 8)
        let scales = try allocate(elements / 32)
        let biases = try allocate(elements / 32)
        try repack.convert(parts, bits: bits, weights: weights, scales: scales, biases: biases)
        result.w0 = weights.view
        result.w1 = scales.view
        result.w2 = biases.view
        return result
    }
}
