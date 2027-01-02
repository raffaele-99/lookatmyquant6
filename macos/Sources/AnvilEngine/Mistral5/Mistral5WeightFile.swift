import CAnvilMetalCore
import CAnvilMistral5
import Foundation

/// Validates the target spine or companion against its matrix manifest and retains derived buffers.
final class Mistral5WeightFile {
    private struct Matrix: Decodable {
        let rate: String
        let shape: [Int]
        let seed: UInt32?
        let block: Int?
        let groupSize: Int?
        let bits: Int?
        let eBase: UInt32?
    }

    private struct Manifest: Decodable {
        struct Section: Decodable { let matrices: [String: Matrix] }
        struct Bank: Decodable { let rate: String }
        let spine: Section?
        let dense: Section?
        let experts: Bank?
    }

    let runtime: MetalRuntime
    let tables: Mistral5WeightTables
    private let file: SafetensorsFile
    private let matrices: [String: Matrix]
    private var buffers: [ManagedMetalBuffer] = []
    private let lm6Book: ManagedMetalBuffer

    init(directory: URL, runtime: MetalRuntime, isDraft: Bool) throws {
        self.runtime = runtime
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try Data(contentsOf: directory.appending(path: "manifest.json"), options: .mappedIfSafe)
        let manifest = try decoder.decode(Manifest.self, from: data)
        if isDraft, manifest.experts?.rate != "rtr2" {
            throw AnvilEngineError.unsupportedModel("Expected the Mistral 5 mtp_rtr2 companion")
        }
        guard let section = isDraft ? manifest.dense : manifest.spine else {
            throw AnvilEngineError.invalidManifest("Missing Mistral 5 projection metadata")
        }
        matrices = section.matrices
        tables = try Mistral5WeightTables(directory: directory, isDraft: isDraft)
        let filename = isDraft ? "dense.safetensors" : "spine.safetensors"
        file = try SafetensorsFile(url: directory.appending(path: filename), runtime: runtime)
        lm6Book = try runtime.allocate(byteCount: 128, dynamic: false)
        tables.lm6.withUnsafeBytes { bytes in
            UnsafeMutableRawBufferPointer(start: lm6Book.pointer, count: lm6Book.byteLength).copyMemory(from: bytes)
        }
    }

    private func allocate(_ size: Int) throws -> ManagedMetalBuffer {
        let buffer = try runtime.allocate(byteCount: size, dynamic: false)
        buffers.append(buffer)
        return buffer
    }

    /// Places derived constants in page-aligned shared memory for no-copy native wrapping.
    func store<Element: BitwiseCopyable>(_ values: [Element]) throws -> ManagedMetalBuffer {
        try values.withUnsafeBytes { bytes in
            let buffer = try allocate(bytes.count)
            UnsafeMutableRawBufferPointer(start: buffer.pointer, count: bytes.count).copyMemory(from: bytes)
            return buffer
        }
    }

    func signs(count: Int, seed: UInt32) throws -> LamqPtrView {
        try store(Mistral5WeightTables.signs(count: count, seed: seed)).view
    }

    private func tensor(_ name: String, _ types: [String], _ shape: [Int]? = nil) throws -> TensorSlice {
        let t = try file.tensor(named: name)
        let alignment = t.dtype == "BF16" || t.dtype == "F16" || t.dtype == "U8" ? 2 : 4
        guard types.contains(t.dtype), shape == nil || shape == t.shape,
            t.byteLength > 0, t.byteOffset.isMultiple(of: alignment)
        else { throw AnvilEngineError.invalidManifest("Unexpected \(name) tensor \(t.dtype) \(t.shape)") }
        return t
    }

    /// Three-element residual logits shift subsequent payloads by six bytes.
    /// Keep aligned views mapped and realign only those that violate the kernel's vector alignment.
    private func view(_ tensor: TensorSlice, alignment: Int = 4) throws -> LamqPtrView {
        if tensor.byteOffset.isMultiple(of: alignment) { return tensor.view }
        let buffer = try allocate(tensor.byteLength)
        buffer.pointer.copyMemory(from: tensor.pointer, byteCount: tensor.byteLength)
        return buffer.view
    }

    func bf16(_ name: String, _ shape: [Int]) throws -> LamqPtrView {
        try view(tensor(name, ["BF16"], shape), alignment: shape.count == 1 ? 4 : 8)
    }

    /// Decodes the three residual-stream logits before the first inference step.
    private func logits(_ key: String) throws -> [Float] {
        let values = try tensor(key, ["BF16"], [3]).pointer.assumingMemoryBound(to: UInt16.self)
        return (0..<3).map { Float(bitPattern: UInt32(values[$0]) << 16) }
    }

    func reader(_ name: String) throws -> LamqPtrView {
        let values = try logits(name + ".read_logit").map { logit -> UInt16 in
            let bits = (1 / (1 + exp(-logit))).bitPattern
            return UInt16(truncatingIfNeeded: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) >> 16)
        }
        return try store(values).view
    }

    func writer(_ name: String, maxForget: Float) throws -> (LamqPtrView, LamqPtrView) {
        let prefix = name + "_connection.writer."
        let write = try logits(prefix + "write_logit").map { 2 / (1 + exp(-$0)) }
        let keep = try logits(prefix + "discount.retention_logit").map { 1 - maxForget / (1 + exp($0)) }
        return try (store(write).view, store(keep).view)
    }

    /// The target and MTP layer have the same DSA projections.
    func dsa(_ name: String, into result: inout M5TargetBlockDesc) throws {
        result.dsa_wq = try linear(name + "wq", 4096, 3072)
        if let kv = try pair(name + "wk", 256, name + "wv", 256) {
            result.dsa_kv = kv
        } else {
            result.dsa_wk = try linear(name + "wk", 256, 3072)
            result.dsa_wv = try linear(name + "wv", 256, 3072)
        }
        result.dsa_wo = try linear(name + "wo", 3072, 4096)
        let indexer = name + "indexer."
        result.idx_k_norm_w = try bf16(indexer + "k_norm.weight", [128])
        result.idx_k_norm_b = try bf16(indexer + "k_norm.bias", [128])
        result.idx_q_norm_w = try bf16(indexer + "q_input_norm.weight", [3072])
        result.idx_q_norm_b = try bf16(indexer + "q_input_norm.bias", [3072])
        result.idx_wk = try linear(indexer + "wk", 128, 3072)
        result.idx_wq_b = try linear(indexer + "wq_b", 512, 3072)
        result.idx_weights_proj = try bf16(indexer + "weights_proj.weight", [4, 3072])
    }

    /// Combines adjacent rows without a copy, or combines both projections as part of alignment repair.
    private func pair(_ a: String, _ m: Int, _ b: String, _ n: Int) throws -> M5LinearDesc? {
        guard matrices[a + ".weight"] == nil, matrices[b + ".weight"] == nil else { return nil }
        let first = try tensor(a + ".weight", ["BF16"], [m, 3072])
        let second = try tensor(b + ".weight", ["BF16"], [n, 3072])
        let bytes = first.byteLength + second.byteLength
        var result = M5LinearDesc()
        result.kind = Int32(M5_LIN_BF16.rawValue)
        result.M = UInt32(m + n)
        result.K = 3072
        if first.byteOffset.isMultiple(of: 8), second.byteOffset.isMultiple(of: 8) {
            guard first.byteOffset + first.byteLength == second.byteOffset else { return nil }
            result.w0 = LamqPtrView(ptr: first.view.ptr, nbytes: UInt64(bytes))
        } else {
            let joined = try allocate(bytes)
            joined.pointer.copyMemory(from: first.pointer, byteCount: first.byteLength)
            (joined.pointer + first.byteLength).copyMemory(from: second.pointer, byteCount: second.byteLength)
            result.w0 = joined.view
        }
        return result
    }

    /// Realigns misaligned LM6 planes in native four-seed order without an intermediate projection copy.
    private func fusedGDP(_ name: String) throws -> M5LinearDesc? {
        let parts = [("wq", 3072), ("wk", 9216), ("wv", 4608), ("wo_gate", 1536)]
        var codes = [TensorSlice]()
        var scales = [TensorSlice]()
        var seeds = [UInt32]()
        for (suffix, rows) in parts {
            let key = name + suffix + ".weight"
            guard let matrix = matrices[key], matrix.rate == "lm6", let seed = matrix.seed,
                matrix.shape == [rows, 3072], matrix.block ?? 0 == 0
            else { return nil }
            let code = try tensor(key + ".codes", ["U8"], [rows, 2304])
            guard !code.byteOffset.isMultiple(of: 4) else { return nil }
            codes.append(code)
            scales.append(try tensor(key + ".scales", ["F16"], [rows]))
            seeds.append(seed)
        }
        let rows = parts.reduce(0) { $0 + $1.1 }
        let weights = try allocate(rows * 2304)
        let factors = try allocate(rows * 2)
        let partitions = try allocate(rows / 8)
        var offset = 0
        for (i, part) in parts.enumerated() {
            (weights.pointer + offset * 2304).copyMemory(from: codes[i].pointer, byteCount: codes[i].byteLength)
            (factors.pointer + offset * 2).copyMemory(from: scales[i].pointer, byteCount: scales[i].byteLength)
            (partitions.pointer + offset / 8).initializeMemory(as: UInt8.self, repeating: UInt8(i), count: part.1 / 8)
            offset += part.1
        }
        var result = M5LinearDesc()
        result.kind = Int32(M5_LIN_LM6.rawValue)
        result.M = UInt32(rows)
        result.K = 3072
        result.aux = UInt32(seeds.count)
        result.aux2 = 1
        result.w0 = weights.view
        result.w1 = factors.view
        result.w2 = lm6Book.view
        result.w3 = try store(seeds.flatMap { Mistral5WeightTables.signs(count: 3072, seed: $0) }).view
        result.w4 = partitions.view
        return result
    }

    /// Selects the native fused or separate projection paths and concatenates their convolution taps.
    func gdp(_ name: String, into result: inout M5TargetBlockDesc) throws {
        if let projection = try fusedGDP(name) {
            result.gdp_qkv_gate = projection
        } else {
            result.gdp_wq = try linear(name + "wq", 3072, 3072)
            result.gdp_wk = try linear(name + "wk", 9216, 3072)
            result.gdp_wv = try linear(name + "wv", 4608, 3072)
            result.gdp_wo_gate = try linear(name + "wo_gate", 1536, 3072)
        }
        if let parameters = try pair(name + "w_decay", 24, name + "w_beta", 72) {
            result.gdp_decay_beta = parameters
        } else {
            result.gdp_w_decay = try linear(name + "w_decay", 24, 3072)
            result.gdp_w_beta = try linear(name + "w_beta", 72, 3072)
        }
        result.gdp_wo = try linear(name + "wo", 3072, 1536)
        let conv = try allocate(24 * 704 * 4 * 2)
        var offset = 0
        for (key, rows) in [("q", 3072), ("k", 9216), ("v", 4608)] {
            let taps = try tensor(name + key + "_conv1d.weight", ["BF16"], [rows, 4])
            (conv.pointer + offset).copyMemory(from: taps.pointer, byteCount: taps.byteLength)
            offset += taps.byteLength
        }
        result.gdp_conv = conv.view
        result.gdp_a_log = try bf16(name + "decay.A_log", [24])
        result.gdp_dt_bias = try bf16(name + "decay.dt_bias", [24])
        result.gdp_o_norm = try bf16(name + "o_norm.weight", [1536])
    }

    /// Binds the shared FFN and router. The target reads routed expert weights through its arena.
    func moe(_ name: String, into result: inout M5TargetBlockDesc) throws -> TensorSlice {
        result.sc_pre_norm = try bf16(name + "shortcut_moe_pre_norm.weight", [3072])
        result.gate = try linear(name + "gate", 512, 3072, scoring: true)
        let biases = try tensor(name + "router_biases", ["F32"], [512])
        result.router_biases = biases.view
        result.down_proj = try linear(name + "routed_expert_down_proj", 768, 3072)
        result.routed_norm = try bf16(name + "routed_expert_norm.weight", [768])
        result.up_proj = try linear(name + "routed_expert_up_proj", 3072, 768)
        result.ffn_norm = try bf16(name + "ffn_norm.weight", [3072])
        result.sh_w1 = try linear(name + "shared_experts.w1", 4096, 3072)
        result.sh_w2 = try linear(name + "shared_experts.w2", 3072, 4096)
        return biases
    }

    /// Validates both logical and physical dimensions before publishing a linear descriptor.
    func linear(_ name: String, _ rows: Int, _ columns: Int, scoring: Bool = false) throws -> M5LinearDesc {
        let key = name + ".weight"
        var result = M5LinearDesc()
        result.M = UInt32(rows)
        result.K = UInt32(columns)
        guard let matrix = matrices[key] else {
            result.kind = Int32(M5_LIN_BF16.rawValue)
            result.w0 = try bf16(key, [rows, columns])
            return result
        }

        let invalid = AnvilEngineError.invalidManifest("Invalid Mistral 5 projection \(key) at rate \(matrix.rate)")
        guard matrix.shape == [rows, columns] else { throw invalid }
        switch matrix.rate {
        case "q4_g64", "q6_g64", "q8_g64":
            let bits = matrix.rate == "q4_g64" ? 4 : (matrix.rate == "q6_g64" ? 6 : 8)
            guard columns.isMultiple(of: 64), (matrix.groupSize ?? 64) == 64,
                (matrix.bits ?? bits) == bits, !scoring || bits != 4
            else { throw invalid }
            result.kind = Int32((bits == 4 ? M5_LIN_Q4 : (bits == 6 ? M5_LIN_Q6 : M5_LIN_Q8)).rawValue)
            let codes = try tensor(key + ".codes", ["I32", "U32"], [rows, columns / 32 * bits])
            result.w0 = try view(codes, alignment: bits == 6 ? 4 : 16)
            result.w1 = try view(tensor(key + ".scales", ["BF16"], [rows, columns / 64]))
            result.w2 = try view(tensor(key + ".biases", ["BF16"], [rows, columns / 64]))
        case "lm6", "lm6_raw":
            guard let seed = matrix.seed, matrix.block ?? 0 == 0, columns.isMultiple(of: 512),
                rows.isMultiple(of: 32)
            else { throw invalid }
            let codes = try tensor(key + ".codes", ["U8"], [rows, columns / 4 * 3])
            let scales = try tensor(key + ".scales", ["F16"], [rows])
            let rotation = try signs(count: columns, seed: seed)
            if name == "output", matrix.rate == "lm6" {
                try certify(codes: codes, scales: scales, signs: rotation, into: &result)
            } else {
                result.aux = 1
                result.w0 = try view(codes)
                result.w1 = try view(scales)
                result.w2 = lm6Book.view
                if scoring {
                    result.kind = Int32(M5_LIN_LM6_RAW.rawValue)
                    result.w4 = rotation
                } else {
                    result.kind = Int32(M5_LIN_LM6.rawValue)
                    result.aux2 = rows.isMultiple(of: 64) ? 1 : 0
                    result.w3 = rotation
                    result.w4 = try allocate(rows / 8).view
                }
            }
        case "bf12":
            guard let base = matrix.eBase, base <= 241, columns.isMultiple(of: 8) else { throw invalid }
            let escapes = try tensor(key + ".esc", ["U32"])
            let offsets = try tensor(key + ".row_ptr", ["U32"], [rows + 1])
            let indices = offsets.pointer.assumingMemoryBound(to: UInt32.self)
            let values = escapes.pointer.assumingMemoryBound(to: UInt32.self)
            guard indices[0] == 0, indices[rows] <= escapes.byteLength / 4,
                (0..<rows).allSatisfy({ indices[$0] <= indices[$0 + 1] }),
                (0..<Int(indices[rows])).allSatisfy({ Int(values[$0] & 0xffff) < columns })
            else { throw invalid }
            result.kind = Int32(M5_LIN_BF12.rawValue)
            result.aux = base
            result.w0 = try view(tensor(key + ".sm", ["U32"], [rows, columns / 4]), alignment: 16)
            result.w1 = try view(tensor(key + ".c4", ["U32"], [rows, columns / 8]), alignment: 8)
            result.w2 = escapes.view
            result.w3 = offsets.view
        default:
            throw invalid
        }
        return result
    }

    /// Seeds the greedy threshold with frequent Tekken controls and the first 192 BPE rows.
    private func certify(
        codes: TensorSlice, scales: TensorSlice, signs: LamqPtrView, into result: inout M5LinearDesc
    ) throws {
        let high = try allocate(codes.byteLength / 6 * 5)
        let low = try allocate(codes.byteLength / 6)
        let radii = try allocate(scales.byteLength)
        try Mistral5WeightPacking.split(
            codes: codes, scales: scales, book: lm6Book, high: high, low: low, radii: radii)
        let seeds = Array(UInt32(0)..<64) + Array(UInt32(1000)..<1192)
        result.kind = Int32(M5_LIN_CERT5P1.rawValue)
        result.aux2 = UInt32(seeds.count)
        result.w0 = high.view
        result.w1 = low.view
        result.w2 = try view(scales)
        result.w3 = lm6Book.view
        result.w4 = signs
        result.w5 = radii.view
        result.w6 = try store(seeds).view
    }
}
