import AnvilCore
import CAnvilMetalCore
import CAnvilQwen4
import Darwin
import Foundation
import Metal
import Testing

@testable import AnvilEngine

/// Numerical parity and residency tests for native Metal 4 NAX batched Qwen4 GPU prefill.
@Suite(.serialized)
struct Qwen4PrefillTests {
    // MARK: - Deterministic Synthetic Fixture

    private struct PRNG {
        var state: UInt64
        init(seed: UInt64) { state = seed }

        mutating func nextU64() -> UInt64 {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return z ^ (z >> 31)
        }

        mutating func uniform(_ lo: Float, _ hi: Float) -> Float {
            let u = Float(nextU64() >> 40) / 16_777_216.0
            return lo + (hi - lo) * u
        }

        mutating func normal(scale: Float) -> Float {
            // Irwin-Hall(6) centered approximation: fast, bounded, deterministic.
            var sum: Float = -3.0
            for _ in 0..<6 { sum += Float(nextU64() >> 40) / 16_777_216.0 }
            return sum * scale
        }
    }

    private enum MoEMode {
        case packedF456
        case periodic
        case split(hotCount: Int, poolSlots: Int)
    }

    private struct FixtureConfig {
        var numLayers: Int = 4
        var fullAttnLayers: Set<Int> = [3]
        var pleLayerIndices: Set<Int> = [1]  // 0-based layer index with has_ple = 1
        var vocabSize: Int = 512
        var indexerBudget: Int = 512
        var indexerGroupSize: Int = 4
        var moeMode: MoEMode = .packedF456
        var routerBF16: Bool = true
        var gdnGateSigmoid: Bool = false
        var seed: UInt64 = 0x2026_0401
    }

    /// Holds all retained Metal allocations, C strings, and optional split temp files for a synthetic model.
    private final class SyntheticModel {
        let metal: Qwen4Metal
        let config: FixtureConfig
        private var allocations: [ManagedMetalBuffer] = []
        private var cStrings: [UnsafeMutablePointer<CChar>] = []
        private var tempFiles: [(url: URL, cold: Qwen4ColdFile)] = []
        private(set) var layerDescs: [Q4LayerDesc] = []
        private(set) var finalMixer = Q4HCDesc()
        private(set) var lmHead = Q4LMHeadDesc()

        init(config: FixtureConfig) throws {
            self.config = config
            metal = try Qwen4Metal(archivePath: nil)
            try Qwen4DenseStage.compile(engine: metal.engine)
            if case .periodic = config.moeMode {
                try Qwen4PeriodicExperts.compile(engine: metal.engine)
            }
            var rng = PRNG(seed: config.seed)

            // Shared embedding table [vocabSize, 2048] BF16 + row permutation
            let embedDense = try makeBF16(count: config.vocabSize * 2048, scale: 0.25, rng: &rng)
            let embedRows = try store((0..<config.vocabSize).map { Int32(($0 * 17 + 3) % config.vocabSize) })

            // Shared Fiber128 / Periodic MoE payload pool (small RAM, distinct offsets across 256 experts)
            let sharedExperts = try buildSharedExperts(mode: config.moeMode, rng: &rng)

            // Final HC mixer
            finalMixer = try makeHC(useCombine: false, bits: 8, rng: &rng)

            // Simple exact BF16 LM Head (m0 = vocabSize, m1 = 0)
            lmHead = try makeLMHead(vocabSize: config.vocabSize, rng: &rng)

            // Build layers
            for li in 0..<config.numLayers {
                let isFull = config.fullAttnLayers.contains(li)
                let hasPLE = config.pleLayerIndices.contains(li)
                let layer = try makeLayer(
                    index: li, isFull: isFull, hasPLE: hasPLE, sharedExperts: sharedExperts, rng: &rng)
                layerDescs.append(layer)
            }

            var modelDesc = Q4ModelDesc()
            modelDesc.n_layers = UInt32(config.numLayers)
            modelDesc.indexer_budget = UInt32(config.indexerBudget)
            modelDesc.indexer_gs = UInt32(config.indexerGroupSize)
            modelDesc.has_gpu_embed = 1
            modelDesc.has_gpu_rows = 1
            if case .split = config.moeMode { modelDesc.is_split = 1 } else { modelDesc.is_split = 0 }
            modelDesc.embed_dense = embedDense
            modelDesc.embed_rows = embedRows
            modelDesc.final_mixer = finalMixer
            modelDesc.lm_head = lmHead

            let rc = layerDescs.withUnsafeBufferPointer { buf -> Int32 in
                modelDesc.layers = buf.baseAddress
                return q4_engine_bind_model(metal.engine, &modelDesc)
            }
            guard rc == 0 else {
                throw AnvilEngineError.metalInitializationFailed("Synthetic q4_engine_bind_model failed (\(rc))")
            }
        }

        deinit {
            for s in cStrings { free(s) }
            for entry in tempFiles { try? FileManager.default.removeItem(at: entry.url) }
        }

        func allocate(_ bytes: Int, dynamic: Bool = false) throws -> ManagedMetalBuffer {
            let buf = try metal.runtime.allocate(byteCount: max(bytes, 16), dynamic: dynamic)
            allocations.append(buf)
            return buf
        }

        func store<T: BitwiseCopyable>(_ values: [T]) throws -> LamqPtrView {
            let buf = try allocate(values.count * MemoryLayout<T>.stride)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { buf.pointer.copyMemory(from: base, byteCount: bytes.count) }
            }
            return buf.view
        }

        func keepString(_ text: String) -> UnsafePointer<CChar> {
            let ptr = strdup(text)!
            cStrings.append(ptr)
            return UnsafePointer(ptr)
        }

        func makeBF16(count: Int, scale: Float, bias: Float = 0, rng: inout PRNG) throws -> LamqPtrView {
            var vals = [UInt16](repeating: 0, count: count)
            for i in 0..<count { vals[i] = (bias + rng.normal(scale: scale)).q4BF16 }
            return try store(vals)
        }

        func makeF32(count: Int, scale: Float, bias: Float = 0, rng: inout PRNG) throws -> LamqPtrView {
            var vals = [Float](repeating: 0, count: count)
            for i in 0..<count { vals[i] = bias + rng.normal(scale: scale) }
            return try store(vals)
        }

        /// Builds either BF16 (`bits == 16`) or affine group-64 quantized (`bits in {4, 5, 6, 8}`) linear weights.
        func makeLinear(rows: Int, cols: Int, bits: Int, scale: Float, rng: inout PRNG) throws -> Q4LinearDesc {
            var d = Q4LinearDesc()
            d.M = UInt32(rows)
            d.K = UInt32(cols)
            if bits == 16 {
                d.kind = Q4_LIN_BF16.rawValue
                d.w0 = try makeBF16(count: rows * cols, scale: scale, rng: &rng)
                return d
            }
            switch bits {
            case 4: d.kind = Q4_LIN_Q4.rawValue
            case 5: d.kind = Q4_LIN_Q5.rawValue
            case 6: d.kind = Q4_LIN_Q6.rawValue
            case 8: d.kind = Q4_LIN_Q8.rawValue
            default: fatalError("Unsupported bits \(bits)")
            }
            let totalElems = rows * cols
            let groupsPerRow = cols / 64
            let wBuf = try allocate(totalElems * bits / 8)
            let sBuf = try allocate(rows * groupsPerRow * 2)
            let bBuf = try allocate(rows * groupsPerRow * 2)
            let wPtr = wBuf.pointer.assumingMemoryBound(to: UInt8.self)
            let sPtr = sBuf.pointer.assumingMemoryBound(to: UInt16.self)
            let bPtr = bBuf.pointer.assumingMemoryBound(to: UInt16.self)
            let qMax = Float((1 << bits) - 1)
            let sVal = (2.0 * scale / qMax).q4BF16
            let bVal = (-scale).q4BF16
            for g in 0..<(rows * groupsPerRow) {
                sPtr[g] = sVal
                bPtr[g] = bVal
            }
            // Fill quantized code bytes directly with uniform PRNG bytes (fast & covers full code range!).
            let nBytes = totalElems * bits / 8
            var word: UInt64 = 0
            for i in 0..<nBytes {
                if (i & 7) == 0 { word = rng.nextU64() }
                wPtr[i] = UInt8(truncatingIfNeeded: word >> ((i & 7) * 8))
            }
            d.w0 = wBuf.view
            d.w1 = sBuf.view
            d.w2 = bBuf.view
            return d
        }

        func makeHC(useCombine: Bool, bits: Int, rng: inout PRNG) throws -> Q4HCDesc {
            var hc = Q4HCDesc()
            hc.hc_norm = try makeBF16(count: 8192, scale: 0.05, bias: 0.0, rng: &rng)
            hc.down_m = 256
            hc.use_combine = useCombine ? 1 : 0
            let dnRows = useCombine ? 260 : 256
            hc.dn = try makeLinear(rows: dnRows, cols: 8192, bits: bits, scale: 0.015, rng: &rng)
            hc.up = try makeLinear(rows: 8192, cols: 256, bits: bits, scale: 0.03, rng: &rng)
            return hc
        }

        private func makeLMHead(vocabSize: Int, rng: inout PRNG) throws -> Q4LMHeadDesc {
            var h = Q4LMHeadDesc()
            h.vocab_size = UInt32(vocabSize)
            h.m0 = UInt32(vocabSize)
            h.m1 = 0
            h.n_mats = 0
            h.b0_is_bf16 = 1
            h.b0_dense = try makeBF16(count: vocabSize * 2048, scale: 0.04, rng: &rng)
            let dummy = try allocate(4096)
            h.codes = dummy.view
            h.inv_perm = try store((0..<vocabSize).map(Int32.init))
            withUnsafeMutableBytes(of: &h.stage_kname) { bytes in
                let ptrs = bytes.bindMemory(to: UnsafePointer<CChar>?.self)
                for t in 1...8 { ptrs[t - 1] = keepString(Qwen4DenseStage.name(t)) }
            }
            withUnsafeMutableBytes(of: &h.stage_sg) { bytes in
                let sg = bytes.bindMemory(to: UInt32.self)
                for i in 0..<8 { sg[i] = 4 }
            }
            withUnsafeMutableBytes(of: &h.stage_ntg) { bytes in
                let ntg = bytes.bindMemory(to: UInt32.self)
                for i in 0..<8 { ntg[i] = 64 }
            }
            return h
        }

        private struct SharedExperts {
            // Fiber128 LUTs for f456 (slots 4, 5, 6) or scalar LUT (slot 6) for periodic
            var luts: [LamqPtrView] = Array(repeating: LamqPtrView(), count: 7)
            // Compact pool of distinct expert code/scale slabs shared via per-expert offsets
            var guCodes = LamqPtrView()
            var guScales = LamqPtrView()
            var dnCodes = LamqPtrView()
            var dnScales = LamqPtrView()
            var perFmtGuCodeOff: [Int: [UInt32]] = [:]   // fid -> [variant offsets in u32 words]
            var perFmtGuScaleOff: [Int: [UInt32]] = [:]  // fid -> [variant offsets in f16 elements]
            var perFmtDnCodeOff: [Int: [UInt32]] = [:]
            var perFmtDnScaleOff: [Int: [UInt32]] = [:]
            // Split cold blob backing
            var coldFile: Qwen4ColdFile?
            var coldRecordOffsets: [Int: [UInt64]] = [:]  // fid -> [variant byte offsets in file]
            var coldRecordNbytes: [Int: UInt32] = [:]
            var coldRecordLayout: [Int: [UInt32]] = [:]   // 5 part byte offsets
            var coldPayloads: [Int: [Data]] = [:]         // for pre-filling dynamic pool slots
        }

        private static func quarterBits(for fid: Int) -> Int {
            switch fid {
            case 4: return 8
            case 5: return 12
            case 6: return 16
            case 12: return 6
            case 13: return 9
            case 14: return 10
            case 15: return 11
            case 16: return 14
            default: fatalError("Unsupported fid \(fid)")
            }
        }

        private func buildSharedExperts(mode: MoEMode, rng: inout PRNG) throws -> SharedExperts {
            var se = SharedExperts()
            let fids: [Int]
            let variantsPerFmt: Int
            switch mode {
            case .packedF456:
                fids = [4, 5, 6]
                variantsPerFmt = 3
            case .periodic:
                fids = [4, 5, 6, 12, 13, 14, 15, 16]
                variantsPerFmt = 2
            case .split:
                fids = [4, 5, 6]
                variantsPerFmt = 2
            }

            // Build 4096-entry scalar LUTs for each format
            var scalarLuts: [Int: [Float16]] = [:]
            for fid in [4, 5, 6, 12, 13, 14, 15, 16] {
                var vals = [Float16](repeating: 0, count: 4096)
                for i in 0..<4096 { vals[i] = Float16(rng.normal(scale: 0.35)) }
                scalarLuts[fid] = vals
            }

            if case .periodic = mode {
                var packed = [Float16]()
                packed.reserveCapacity(8 * 4096)
                for fid in Qwen4PeriodicExperts.formats { packed.append(contentsOf: scalarLuts[fid]!) }
                se.luts[6] = try store(packed)
            } else {
                for fid in [4, 5, 6] {
                    let lut = scalarLuts[fid]!
                    let stride = fid == 5 ? 4 : 8
                    let buf = try allocate(8192 * stride * 2)
                    let table = buf.pointer.assumingMemoryBound(to: Float16.self)
                    for j in 0..<8192 {
                        let row = table + j * stride
                        if fid == 4 {
                            let m = j & 4095
                            let left = ((j >> 12) << 10) | (m >> 2)
                            row[0] = lut[m]
                            row[1] = lut[left]
                            row[2] = lut[2048 | left]
                            row[3] = lut[j >> 1]
                            for bit in 0..<4 { row[4 + bit] = lut[((m << 2) | bit) & 4095] }
                        } else {
                            let shift = fid == 5 ? 2 : 3
                            for bit in 0..<(stride / 2) { row[bit] = lut[(j >> shift) | (bit << (13 - shift))] }
                            for bit in 0..<(stride / 2) {
                                row[stride / 2 + bit] = lut[((j << 1) | (bit & 1)) & 4095]
                            }
                        }
                    }
                    se.luts[fid] = buf.view
                }
            }

            // Build contiguous GU & DN code and scale slabs for all formats * variants
            var totalGuWords = 0
            var totalGuScales = 0
            var totalDnWords = 0
            var totalDnScales = 0
            for fid in fids {
                let qb = Self.quarterBits(for: fid)
                let guW = 1024 * (2048 * qb / 128)
                let dnW = 2048 * (512 * qb / 128)
                var guCO: [UInt32] = []
                var guSO: [UInt32] = []
                var dnCO: [UInt32] = []
                var dnSO: [UInt32] = []
                for _ in 0..<variantsPerFmt {
                    guCO.append(UInt32(totalGuWords))
                    guSO.append(UInt32(totalGuScales))
                    dnCO.append(UInt32(totalDnWords))
                    dnSO.append(UInt32(totalDnScales))
                    totalGuWords += guW
                    totalGuScales += 1024
                    totalDnWords += dnW
                    totalDnScales += 2048
                }
                se.perFmtGuCodeOff[fid] = guCO
                se.perFmtGuScaleOff[fid] = guSO
                se.perFmtDnCodeOff[fid] = dnCO
                se.perFmtDnScaleOff[fid] = dnSO
            }

            let guCBuf = try allocate(totalGuWords * 4)
            let guSBuf = try allocate(totalGuScales * 2)
            let dnCBuf = try allocate(totalDnWords * 4)
            let dnSBuf = try allocate(totalDnScales * 2)
            let guCW = guCBuf.pointer.assumingMemoryBound(to: UInt32.self)
            let guSW = guSBuf.pointer.assumingMemoryBound(to: Float16.self)
            let dnCW = dnCBuf.pointer.assumingMemoryBound(to: UInt32.self)
            let dnSW = dnSBuf.pointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<totalGuWords { guCW[i] = UInt32(truncatingIfNeeded: rng.nextU64()) }
            for i in 0..<totalGuScales { guSW[i] = Float16(rng.uniform(0.015, 0.045)) }
            for i in 0..<totalDnWords { dnCW[i] = UInt32(truncatingIfNeeded: rng.nextU64()) }
            for i in 0..<totalDnScales { dnSW[i] = Float16(rng.uniform(0.015, 0.045)) }
            se.guCodes = guCBuf.view
            se.guScales = guSBuf.view
            se.dnCodes = dnCBuf.view
            se.dnScales = dnSBuf.view

            if case .split = mode {
                let url = FileManager.default.temporaryDirectory
                    .appending(path: "anvil-qwen4-prefill-cold-\(UUID().uuidString).bin")
                var blob = Data()
                for fid in fids {
                    let qb = Self.quarterBits(for: fid)
                    let gcBytes = qb * 65_536
                    let gsBytes = 2048
                    let dcBytes = qb * 32_768
                    let dsBytes = 4096
                    let sgBytes = 64
                    let recBytes = gcBytes + gsBytes + dcBytes + dsBytes + sgBytes
                    se.coldRecordNbytes[fid] = UInt32(recBytes)
                    se.coldRecordLayout[fid] = [
                        0,
                        UInt32(gcBytes),
                        UInt32(gcBytes + gsBytes),
                        UInt32(gcBytes + gsBytes + dcBytes),
                        UInt32(gcBytes + gsBytes + dcBytes + dsBytes),
                    ]
                    var offs: [UInt64] = []
                    var payloads: [Data] = []
                    for v in 0..<variantsPerFmt {
                        offs.append(UInt64(blob.count))
                        var rec = Data(capacity: recBytes)
                        let guCOff = Int(se.perFmtGuCodeOff[fid]![v]) * 4
                        let guSOff = Int(se.perFmtGuScaleOff[fid]![v]) * 2
                        let dnCOff = Int(se.perFmtDnCodeOff[fid]![v]) * 4
                        let dnSOff = Int(se.perFmtDnScaleOff[fid]![v]) * 2
                        rec.append(Data(bytes: guCBuf.pointer + guCOff, count: gcBytes))
                        rec.append(Data(bytes: guSBuf.pointer + guSOff, count: gsBytes))
                        rec.append(Data(bytes: dnCBuf.pointer + dnCOff, count: dcBytes))
                        rec.append(Data(bytes: dnSBuf.pointer + dnSOff, count: dsBytes))
                        var signs = [UInt8](repeating: 0, count: sgBytes)
                        for b in 0..<sgBytes { signs[b] = UInt8(truncatingIfNeeded: rng.nextU64()) }
                        rec.append(contentsOf: signs)
                        blob.append(rec)
                        payloads.append(rec)
                    }
                    se.coldRecordOffsets[fid] = offs
                    se.coldPayloads[fid] = payloads
                }
                try blob.write(to: url)
                let cold = try Qwen4ColdFile(url: url)
                tempFiles.append((url, cold))
                se.coldFile = cold
            }
            return se
        }

        private func makeLayer(
            index: Int, isFull: Bool, hasPLE: Bool, sharedExperts: SharedExperts,
            forceBF16KVIdx: Bool = false, rng: inout PRNG
        ) throws -> Q4LayerDesc {
            var layer = Q4LayerDesc()
            layer.layer_idx = Int32(index)
            layer.is_full_attn = isFull ? 1 : 0
            layer.has_ple = hasPLE ? 1 : 0
            layer.gdn_gate_sigmoid = config.gdnGateSigmoid ? 1 : 0

            // Mix quant widths across layers to cover Q4/Q5/Q6/Q8/BF16 NAX GEMMs + fused HC up-mix variants
            let hcBits = [6, 8, 4, 16][index % 4]
            layer.attn_hc = try makeHC(useCombine: true, bits: hcBits, rng: &rng)
            layer.mlp_hc = try makeHC(useCombine: true, bits: index.isMultiple(of: 2) ? 6 : 8, rng: &rng)

            if hasPLE {
                layer.ple_key_proj = try makeLinear(rows: 8192, cols: 2048, bits: 8, scale: 0.02, rng: &rng)
                layer.ple_val_proj = try makeLinear(rows: 2048, cols: 2048, bits: 8, scale: 0.02, rng: &rng)
                layer.ple_norm_key = try makeBF16(count: 8192, scale: 0.05, rng: &rng)
                layer.ple_norm_query = try makeBF16(count: 8192, scale: 0.05, rng: &rng)
                layer.ple_norm_conv = try makeBF16(count: 8192, scale: 0.05, rng: &rng)
                layer.ple_conv_w = try makeF32(count: 4 * 8192, scale: 0.15, rng: &rng)
            }

            if isFull {
                layer.qsa_q_proj = try makeLinear(rows: 8192, cols: 2048, bits: 5, scale: 0.02, rng: &rng)
                layer.qsa_o_proj = try makeLinear(rows: 2048, cols: 4096, bits: 6, scale: 0.02, rng: &rng)
                if !forceBF16KVIdx && index.isMultiple(of: 2) {
                    layer.qsa_kv_idx_lin = try makeLinear(rows: 1664, cols: 2048, bits: 8, scale: 0.02, rng: &rng)
                } else {
                    layer.qsa_kv_idx_w = try makeBF16(count: 1664 * 2048, scale: 0.02, rng: &rng)
                }
                layer.qsa_q_norm = try makeBF16(count: 256, scale: 0.05, rng: &rng)
                layer.qsa_k_norm = try makeBF16(count: 256, scale: 0.05, rng: &rng)
                layer.qsa_idx_q_norm = try makeBF16(count: 128, scale: 0.05, rng: &rng)
                layer.qsa_idx_k_norm = try makeBF16(count: 128, scale: 0.05, rng: &rng)
            } else {
                let qkvzBits = [5, 8, 4][index % 3]
                layer.gdn_qkvz = try makeLinear(rows: 12288, cols: 2048, bits: qkvzBits, scale: 0.02, rng: &rng)
                layer.gdn_out_proj = try makeLinear(rows: 2048, cols: 4096, bits: 5, scale: 0.02, rng: &rng)
                layer.gdn_in_proj_ab = try makeBF16(count: 64 * 2048, scale: 0.03, rng: &rng)
                layer.gdn_conv_w = try makeF32(count: 4 * 8192, scale: 0.15, rng: &rng)
                var aNeg = [Float](repeating: 0, count: 32)
                var dtB = [Float](repeating: 0, count: 32)
                var nw = [Float](repeating: 0, count: 128)
                for i in 0..<32 {
                    aNeg[i] = -expf(rng.uniform(-2.0, -0.3))
                    dtB[i] = rng.uniform(-1.5, 0.5)
                }
                for i in 0..<128 { nw[i] = rng.uniform(0.8, 1.2) }
                layer.gdn_A_exp_neg = try store(aNeg)
                layer.gdn_dt_bias = try store(dtB)
                layer.gdn_norm_w = try store(nw)
            }

            // Shared expert + router
            layer.sh_gu = try makeLinear(rows: 1024, cols: 2048, bits: 5, scale: 0.02, rng: &rng)
            layer.sh_dn = try makeLinear(rows: 2048, cols: 512, bits: 6, scale: 0.02, rng: &rng)
            layer.sh_gate_w = try makeBF16(count: 2048, scale: 0.04, rng: &rng)

            // Bias router rows slightly so some experts get >32 tokens and others get 1..15 tokens (tests all MoE paths!)
            var routerF32 = [Float](repeating: 0, count: 256 * 2048)
            for e in 0..<256 {
                let boost: Float = (e < 6) ? 0.025 : 0.0
                for k in 0..<2048 {
                    routerF32[e * 2048 + k] = rng.normal(scale: 0.03) + (k == 0 ? boost : 0)
                }
            }
            if config.routerBF16 {
                layer.router_w = try store(routerF32.map(\.q4BF16))
                layer.router_w_bf16 = 1
            } else {
                layer.router_w = try store(routerF32)
                layer.router_w_bf16 = 0
            }

            var guSigns = [Float](repeating: 1, count: 2048)
            for i in 0..<2048 { guSigns[i] = (rng.nextU64() & 1) == 0 ? 1.0 : -1.0 }
            layer.gu_s_in = try store(guSigns)

            switch config.moeMode {
            case .packedF456, .periodic:
                let periodic: Bool = { if case .periodic = config.moeMode { return true } else { return false } }()
                let fids = periodic ? Qwen4PeriodicExperts.formats : [4, 5, 6]
                var guFids = [UInt32](repeating: 4, count: 256)
                var dnFids = [UInt32](repeating: 4, count: 256)
                var guCO = [UInt32](repeating: 0, count: 256)
                var guSO = [UInt32](repeating: 0, count: 256)
                var dnCO = [UInt32](repeating: 0, count: 256)
                var dnSO = [UInt32](repeating: 0, count: 256)
                for e in 0..<256 {
                    let gf = fids[(e + index) % fids.count]
                    let df = fids[(e * 3 + index + 1) % fids.count]
                    guFids[e] = UInt32(gf)
                    dnFids[e] = UInt32(df)
                    let gv = e % sharedExperts.perFmtGuCodeOff[gf]!.count
                    let dv = e % sharedExperts.perFmtDnCodeOff[df]!.count
                    guCO[e] = sharedExperts.perFmtGuCodeOff[gf]![gv]
                    guSO[e] = sharedExperts.perFmtGuScaleOff[gf]![gv]
                    dnCO[e] = sharedExperts.perFmtDnCodeOff[df]![dv]
                    dnSO[e] = sharedExperts.perFmtDnScaleOff[df]![dv]
                }
                var dnSigns = [Float](repeating: 1, count: 256 * 512)
                for i in 0..<(256 * 512) { dnSigns[i] = (rng.nextU64() & 1) == 0 ? 1.0 : -1.0 }
                layer.dn_s_in_all = try store(dnSigns)

                func buildSide(gateUp: Bool, fidArr: [UInt32], co: [UInt32], so: [UInt32]) throws -> Q4MoESideDesc {
                    var s = Q4MoESideDesc()
                    s.codes = gateUp ? sharedExperts.guCodes : sharedExperts.dnCodes
                    s.scales = gateUp ? sharedExperts.guScales : sharedExperts.dnScales
                    s.exp_fid = try store(fidArr)
                    s.kern_fid = s.exp_fid
                    s.exp_code_off = try store(co)
                    s.exp_scale_off = try store(so)
                    withUnsafeMutableBytes(of: &s.luts) { bytes in
                        let dst = bytes.bindMemory(to: LamqPtrView.self)
                        for i in 0..<7 { dst[i] = sharedExperts.luts[i] }
                    }
                    s.m_rows = gateUp ? 1024 : 2048
                    s.n_cols = gateUp ? 2048 : 512
                    s.file_backed = 0
                    if periodic {
                        s.sg_t1 = 8
                        s.sg_grp = 8
                        s.ntg_t1 = gateUp ? 128 : 256
                        s.ntg_grp = gateUp ? 128 : 256
                        s.plan_cap = 257
                        s.f456_mask = 0
                        s.kname_t1 = keepString(Qwen4PeriodicExperts.name(gateUp: gateUp, grouped: false))
                        s.kname_grp = keepString(Qwen4PeriodicExperts.name(gateUp: gateUp, grouped: true))
                        s.kname_plan = keepString(Qwen4PeriodicExperts.plan)
                    } else {
                        s.sg_t1 = 4
                        s.sg_grp = 4
                        s.ntg_t1 = 128
                        s.ntg_grp = 128
                        s.plan_cap = 64
                        s.f456_mask = 0b111
                    }
                    return s
                }
                layer.gu_side = try buildSide(gateUp: true, fidArr: guFids, co: guCO, so: guSO)
                layer.dn_side = try buildSide(gateUp: false, fidArr: dnFids, co: dnCO, so: dnSO)

            case .split(let hotCount, let poolSlots):
                let fids = [4, 5, 6]
                var sp = Q4SplitLayerDesc()
                sp.is_split = 1
                sp.has_dyn_pool = poolSlots > 0 ? 1 : 0
                sp.gu_f456_mask = 0b111
                sp.dn_f456_mask = 0b111
                withUnsafeMutableBytes(of: &sp.gu_luts) { bytes in
                    let dst = bytes.bindMemory(to: LamqPtrView.self)
                    for i in 0..<7 { dst[i] = sharedExperts.luts[i] }
                }
                sp.dn_luts = sp.gu_luts
                sp.cold_fd = sharedExperts.coldFile!.descriptor
                sp.cold_dir_fd = -1
                sp.cold_ubc_fd = -1
                sp.cold_mm_base = sharedExperts.coldFile!.pointer
                sp.cold_mm_len = UInt64(sharedExperts.coldFile!.length)

                var guFid = [UInt8](repeating: 4, count: 256)
                var dnFid = [UInt8](repeating: 4, count: 256)
                var hotMap = [Int32](repeating: -1, count: 256)
                var coldOff = [UInt64](repeating: 0, count: 256)
                var coldLen = [UInt32](repeating: 0, count: 256)
                var coldLay = [UInt32](repeating: 0, count: 256 * 5)
                var hotGuCO: [UInt32] = []
                var hotGuSO: [UInt32] = []
                var hotDnCO: [UInt32] = []
                var hotDnSO: [UInt32] = []
                var hotSigns: [UInt8] = []

                for e in 0..<256 {
                    // Use matching gu/dn fid for cold records so coldRecordOffsets[fid] fits directly
                    let fid = fids[(e + index) % fids.count]
                    guFid[e] = UInt8(fid)
                    dnFid[e] = UInt8(fid)
                    if e < hotCount {
                        hotMap[e] = Int32(e)
                        let v = e % sharedExperts.perFmtGuCodeOff[fid]!.count
                        hotGuCO.append(sharedExperts.perFmtGuCodeOff[fid]![v])
                        hotGuSO.append(sharedExperts.perFmtGuScaleOff[fid]![v])
                        hotDnCO.append(sharedExperts.perFmtDnCodeOff[fid]![v])
                        hotDnSO.append(sharedExperts.perFmtDnScaleOff[fid]![v])
                        for _ in 0..<64 { hotSigns.append(UInt8(truncatingIfNeeded: rng.nextU64())) }
                    } else {
                        let v = e % sharedExperts.coldRecordOffsets[fid]!.count
                        coldOff[e] = sharedExperts.coldRecordOffsets[fid]![v]
                        coldLen[e] = sharedExperts.coldRecordNbytes[fid]!
                        let lay = sharedExperts.coldRecordLayout[fid]!
                        for p in 0..<5 { coldLay[e * 5 + p] = lay[p] }
                    }
                }
                if hotCount > 0 {
                    sp.hot_gu_codes = sharedExperts.guCodes
                    sp.hot_gu_scales = sharedExperts.guScales
                    sp.hot_gu_coff = try store(hotGuCO)
                    sp.hot_gu_soff = try store(hotGuSO)
                    sp.hot_dn_codes = sharedExperts.dnCodes
                    sp.hot_dn_scales = sharedExperts.dnScales
                    sp.hot_dn_coff = try store(hotDnCO)
                    sp.hot_dn_soff = try store(hotDnSO)
                    sp.hot_sign_bits = try store(hotSigns)
                    sp.hot_sign_offs = try store((0..<hotCount).map { UInt32($0 * 16) })
                }
                func copyToField<T: BitwiseCopyable, U>(_ src: [T], _ dst: inout U) {
                    withUnsafeMutableBytes(of: &dst) { bytes in
                        src.withUnsafeBytes { bytes.copyMemory(from: $0) }
                    }
                }
                copyToField(guFid, &sp.gu_fid)
                copyToField(dnFid, &sp.dn_fid)
                copyToField(hotMap, &sp.hot_id_map)
                copyToField(coldOff, &sp.cold_file_off)
                copyToField(coldLen, &sp.cold_nbytes)
                copyToField(coldLay, &sp.cold_layout)

                if poolSlots > 0 {
                    // Build unified dynamic GPU pool matching Qwen4SplitPool.swift:
                    // permanent hot experts packed first, followed by replaceable cold slots.
                    let maxRec = Int(sharedExperts.coldRecordNbytes.values.max()!)
                    let slotStride = (maxRec + 15) & ~15
                    var cursor = 0
                    var hotPayloads: [(eid: Int, fid: Int, bytes: [Data])] = []
                    let guCBase = UnsafeRawPointer(bitPattern: UInt(sharedExperts.guCodes.ptr))!
                    let guSBase = UnsafeRawPointer(bitPattern: UInt(sharedExperts.guScales.ptr))!
                    let dnCBase = UnsafeRawPointer(bitPattern: UInt(sharedExperts.dnCodes.ptr))!
                    let dnSBase = UnsafeRawPointer(bitPattern: UInt(sharedExperts.dnScales.ptr))!
                    for e in 0..<hotCount {
                        let fid = Int(guFid[e])
                        let qb = Self.quarterBits(for: fid)
                        let planes: [Data] = [
                            Data(bytes: guCBase + Int(hotGuCO[e]) * 4, count: qb * 65_536),
                            Data(bytes: guSBase + Int(hotGuSO[e]) * 2, count: 2048),
                            Data(bytes: dnCBase + Int(hotDnCO[e]) * 4, count: qb * 32_768),
                            Data(bytes: dnSBase + Int(hotDnSO[e]) * 2, count: 4096),
                            Data(hotSigns[(e * 64)..<((e + 1) * 64)]),
                        ]
                        hotPayloads.append((e, fid, planes))
                        cursor += planes.reduce(0) { $0 + $1.count }
                    }
                    cursor = (cursor + 15) & ~15
                    let slotsBase = cursor
                    let totalBytes = slotsBase + poolSlots * slotStride + 16
                    let poolBuf = try allocate(totalBytes)
                    var poolGuCO = [UInt32](repeating: 0, count: 256)
                    var poolGuSO = [UInt32](repeating: 0, count: 256)
                    var poolDnCO = [UInt32](repeating: 0, count: 256)
                    var poolDnSO = [UInt32](repeating: 0, count: 256)
                    var poolSgOff = [UInt32](repeating: 0, count: 256)
                    var residentSlot = [Int32](repeating: -1, count: 256)
                    var minBucket = [Int32](repeating: 0, count: 256)

                    var dstOff = 0
                    for entry in hotPayloads {
                        let e = entry.eid
                        residentSlot[e] = -2
                        minBucket[e] = -1
                        let units = [4, 2, 4, 2, 4]
                        var offs = [UInt32](repeating: 0, count: 5)
                        for p in 0..<5 {
                            offs[p] = UInt32(dstOff / units[p])
                            entry.bytes[p].withUnsafeBytes { bytes in
                                if let b = bytes.baseAddress {
                                    (poolBuf.pointer + dstOff).copyMemory(from: b, byteCount: bytes.count)
                                }
                            }
                            dstOff += entry.bytes[p].count
                        }
                        poolGuCO[e] = offs[0]
                        poolGuSO[e] = offs[1]
                        poolDnCO[e] = offs[2]
                        poolDnSO[e] = offs[3]
                        poolSgOff[e] = offs[4]
                    }

                    var slotByteOff = [UInt64](repeating: 0, count: poolSlots)
                    var slotExperts = [Int32](repeating: -1, count: poolSlots)
                    var slotTicks = [Int64](repeating: 0, count: poolSlots)
                    let bucketStarts: [UInt32] = [0]
                    for s in 0..<poolSlots {
                        let sOff = slotsBase + s * slotStride
                        slotByteOff[s] = UInt64(sOff)
                        // Pre-populate half of dynamic slots with cold experts to test both pool hits and cold misses!
                        if s < poolSlots / 2 {
                            let eid = hotCount + s
                            let fid = Int(guFid[eid])
                            let v = eid % sharedExperts.coldPayloads[fid]!.count
                            let rec = sharedExperts.coldPayloads[fid]![v]
                            let lay = sharedExperts.coldRecordLayout[fid]!
                            rec.withUnsafeBytes { bytes in
                                if let b = bytes.baseAddress {
                                    (poolBuf.pointer + sOff).copyMemory(from: b, byteCount: rec.count)
                                }
                            }
                            let uBase = UInt32(sOff)
                            poolGuCO[eid] = (uBase + lay[0]) / 4
                            poolGuSO[eid] = (uBase + lay[1]) / 2
                            poolDnCO[eid] = (uBase + lay[2]) / 4
                            poolDnSO[eid] = (uBase + lay[3]) / 2
                            poolSgOff[eid] = (uBase + lay[4]) / 4
                            residentSlot[eid] = Int32(s)
                            slotExperts[s] = Int32(eid)
                            slotTicks[s] = Int64(s + 1)
                        }
                    }

                    sp.pool_words = poolBuf.view
                    sp.pool_gu_coff = try store(poolGuCO)
                    sp.pool_gu_soff = try store(poolGuSO)
                    sp.pool_dn_coff = try store(poolDnCO)
                    sp.pool_dn_soff = try store(poolDnSO)
                    sp.pool_sign_off = try store(poolSgOff)
                    sp.pool_n_slots = UInt32(poolSlots)
                    sp.pool_n_buckets = 1
                    sp.pool_tick = Int64(poolSlots)
                    sp.pool_bucket_starts = UnsafePointer(bitPattern: UInt(try store(bucketStarts).ptr))
                    sp.pool_slot_byte_off = UnsafePointer(bitPattern: UInt(try store(slotByteOff).ptr))
                    sp.pool_min_bucket = UnsafePointer(bitPattern: UInt(try store(minBucket).ptr))
                    sp.pool_resident_slot = UnsafePointer(bitPattern: UInt(try store(residentSlot).ptr))
                    sp.pool_slot_experts = UnsafePointer(bitPattern: UInt(try store(slotExperts).ptr))
                    sp.pool_slot_ticks = UnsafePointer(bitPattern: UInt(try store(slotTicks).ptr))
                }
                layer.split = sp
            }

            return layer
        }

        /// Binds a synthetic MTP companion to the target engine.
        func bindSyntheticMTP(rng: inout PRNG) throws {
            let shared = try buildSharedExperts(mode: .packedF456, rng: &rng)
            var desc = Q4MTPDesc()
            desc.norm_emb = try makeBF16(count: 2048, scale: 0.05, rng: &rng)
            desc.norm_hid = try makeBF16(count: 8192, scale: 0.05, rng: &rng)
            desc.fc_emb = try makeLinear(rows: 2048, cols: 2048, bits: 16, scale: 0.02, rng: &rng)
            desc.fc_hid = try makeLinear(rows: 2048, cols: 2048, bits: 16, scale: 0.02, rng: &rng)
            desc.layer = try makeLayer(
                index: 0, isFull: true, hasPLE: false, sharedExperts: shared,
                forceBF16KVIdx: true, rng: &rng)
            desc.final_mixer = try makeHC(useCombine: false, bits: 8, rng: &rng)
            let rc = q4_engine_bind_mtp(metal.engine, &desc)
            guard rc == 0 else {
                throw AnvilEngineError.metalInitializationFailed("q4_engine_bind_mtp failed (\(rc))")
            }
        }

        /// Binds a synthetic DFlash-2 companion (`n_layers = 2`, `n_target_layers` aux slots).
        func bindSyntheticDFlash2(auxSlots: Int, slidingWindow: Int = 512, rng: inout PRNG) throws {
            var desc = Q4DFlash2Desc()
            desc.n_layers = 2
            desc.inter_size = 6144
            desc.sliding_window = UInt32(slidingWindow)
            desc.is_causal = 1
            desc.conv_taps = 0
            desc.cb_bits = 16
            desc.rms_norm_eps = 1e-6
            desc.rope_theta = 10_000_000.0
            desc.out_mult = 1.0
            desc.softcap = 0
            desc.fc = try makeLinear(rows: 2048, cols: auxSlots * 2048, bits: 16, scale: 0.02, rng: &rng)
            desc.hidden_norm = try makeBF16(count: 2048, scale: 0.05, bias: 1.0, rng: &rng)
            desc.norm = try makeBF16(count: 2048, scale: 0.05, bias: 1.0, rng: &rng)
            desc.mask_emb = try makeBF16(count: 2048, scale: 0.1, rng: &rng)
            desc.sel_hidden_proj = try makeBF16(count: 256 * 2048, scale: 0.02, rng: &rng)
            desc.pred_w = try makeBF16(count: config.vocabSize * 256, scale: 0.02, rng: &rng)
            desc.succ_w = try makeBF16(count: config.vocabSize * 256, scale: 0.02, rng: &rng)
            try withUnsafeMutableBytes(of: &desc.layers) { bytes in
                let layers = bytes.bindMemory(to: Q4DF2LayerDesc.self)
                for i in 0..<2 {
                    var l = Q4DF2LayerDesc()
                    l.input_layernorm = try makeBF16(count: 2048, scale: 0.05, bias: 1.0, rng: &rng)
                    l.post_attention_layernorm = try makeBF16(count: 2048, scale: 0.05, bias: 1.0, rng: &rng)
                    l.q_norm = try makeBF16(count: 128, scale: 0.05, bias: 1.0, rng: &rng)
                    l.k_norm = try makeBF16(count: 128, scale: 0.05, bias: 1.0, rng: &rng)
                    l.qkv_proj = try makeLinear(rows: 2560, cols: 2048, bits: 16, scale: 0.02, rng: &rng)
                    l.kv_proj = l.qkv_proj
                    l.kv_proj.M = 512
                    l.kv_proj.w0.ptr += 2048 * 2048 * 2
                    l.kv_proj.w0.nbytes = 512 * 2048 * 2
                    l.o_proj = try makeLinear(rows: 2048, cols: 2048, bits: 16, scale: 0.02, rng: &rng)
                    l.gate_up_proj = try makeLinear(rows: 12288, cols: 2048, bits: 16, scale: 0.02, rng: &rng)
                    l.down_proj = try makeLinear(rows: 2048, cols: 6144, bits: 16, scale: 0.02, rng: &rng)
                    layers[i] = l
                }
            }
            let shader = try MetalRuntime.shaderSource("qwen4_dflash2.metal")
            var msg = [CChar](repeating: 0, count: 4096)
            let cap = msg.count
            let rc = q4_engine_bind_dflash2(metal.engine, shader, &desc, &msg, cap)
            guard rc == 0 else {
                let s = String(decoding: msg.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
                throw AnvilEngineError.shaderCompilationFailed("Synthetic bind_dflash2 failed (\(rc)): \(s)")
            }
        }
    }

    /// Lightweight per-test hybrid cache supporting arbitrary `numLayers` and `bits in {0, 4, 8}`.
    private final class SyntheticCache {
        let capacity: Int
        let bits: Int
        let numLayers: Int
        let cosTable: ManagedMetalBuffer
        let sinTable: ManagedMetalBuffer
        var gdnConv: [Int: ManagedMetalBuffer] = [:]
        var gdnRec: [Int: ManagedMetalBuffer] = [:]
        var gdnRecAlt: [Int: ManagedMetalBuffer] = [:]
        var pleConv: [Int: ManagedMetalBuffer] = [:]
        var kCache: [Int: ManagedMetalBuffer] = [:]
        var kScale: [Int: ManagedMetalBuffer] = [:]
        var kBias: [Int: ManagedMetalBuffer] = [:]
        var vCache: [Int: ManagedMetalBuffer] = [:]
        var vScale: [Int: ManagedMetalBuffer] = [:]
        var vBias: [Int: ManagedMetalBuffer] = [:]
        var qsaRaw: [Int: ManagedMetalBuffer] = [:]
        var qsaCmp: [Int: ManagedMetalBuffer] = [:]
        private let views: UnsafeMutableBufferPointer<LamqPtrView>
        let descriptor: UnsafeMutablePointer<Q4CacheDesc>

        init(model: SyntheticModel, capacity: Int, bits: Int, theta: Float = 10_000_000.0) throws {
            let cap = (max(64, capacity) + 3) / 4 * 4
            self.capacity = cap
            self.bits = bits
            self.numLayers = model.config.numLayers
            let rt = model.metal.runtime
            let tableBytes = (cap + 1) * 64 * 2
            cosTable = try rt.allocate(byteCount: tableBytes, dynamic: true)
            sinTable = try rt.allocate(byteCount: tableBytes, dynamic: true)
            let cp = cosTable.pointer.assumingMemoryBound(to: UInt16.self)
            let sp = sinTable.pointer.assumingMemoryBound(to: UInt16.self)
            let freqs = (0..<32).map { 1.0 / powf(theta, Float($0) / 32.0) }
            for pos in 0...cap {
                let row = pos * 64
                for lane in 0..<32 {
                    let ang = Float(pos) * freqs[lane]
                    let c = cosf(ang).q4BF16
                    let s = sinf(ang).q4BF16
                    cp[row + lane] = c
                    cp[row + lane + 32] = c
                    sp[row + lane] = s
                    sp[row + lane + 32] = s
                }
            }

            let L = model.config.numLayers
            var entries = [LamqPtrView](repeating: LamqPtrView(), count: 12 * L)
            for li in 0..<L {
                if model.config.pleLayerIndices.contains(li) {
                    let buf = try rt.allocate(byteCount: 9 * 8192 * 2, dynamic: true)
                    pleConv[li] = buf
                    entries[3 * L + li] = buf.view
                }
                if model.config.fullAttnLayers.contains(li) {
                    let rowW = bits == 0 ? 512 : bits * 32
                    let kc = try rt.allocate(byteCount: 2 * cap * rowW, dynamic: true)
                    let vc = try rt.allocate(byteCount: 2 * cap * rowW, dynamic: true)
                    let qr = try rt.allocate(byteCount: 16 * 256, dynamic: true)
                    let qc = try rt.allocate(byteCount: (cap / 4) * 256, dynamic: true)
                    kCache[li] = kc
                    vCache[li] = vc
                    qsaRaw[li] = qr
                    qsaCmp[li] = qc
                    entries[4 * L + li] = kc.view
                    entries[7 * L + li] = vc.view
                    entries[10 * L + li] = qr.view
                    entries[11 * L + li] = qc.view
                    if bits != 0 {
                        let ks = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                        let kb = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                        let vs = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                        let vb = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                        kScale[li] = ks
                        kBias[li] = kb
                        vScale[li] = vs
                        vBias[li] = vb
                        entries[5 * L + li] = ks.view
                        entries[6 * L + li] = kb.view
                        entries[8 * L + li] = vs.view
                        entries[9 * L + li] = vb.view
                    }
                } else {
                    let gc = try rt.allocate(byteCount: 3 * 8192 * 2, dynamic: true)
                    let gr = try rt.allocate(byteCount: 32 * 128 * 128 * 4, dynamic: true)
                    let ga = try rt.allocate(byteCount: 32 * 128 * 128 * 4, dynamic: true)
                    gdnConv[li] = gc
                    gdnRec[li] = gr
                    gdnRecAlt[li] = ga
                    entries[0 * L + li] = gc.view
                    entries[1 * L + li] = gr.view
                    entries[2 * L + li] = ga.view
                }
            }
            views = .allocate(capacity: entries.count)
            _ = views.initialize(from: entries)
            let base = UnsafePointer(views.baseAddress!)
            descriptor = .allocate(capacity: 1)
            descriptor.initialize(
                to: Q4CacheDesc(
                    kv_bits: UInt32(bits), cap: UInt32(cap), raw_ring: 16,
                    cos_table: cosTable.view, sin_table: sinTable.view,
                    gdn_conv: base, gdn_rec: base + L, gdn_rec_alt: base + 2 * L,
                    ple_conv: base + 3 * L, k_cache: base + 4 * L, k_scale: base + 5 * L,
                    k_bias: base + 6 * L, v_cache: base + 7 * L, v_scale: base + 8 * L,
                    v_bias: base + 9 * L, qsa_k_raw: base + 10 * L, qsa_k_cmp: base + 11 * L
                ))
        }

        deinit {
            descriptor.deinitialize(count: 1)
            descriptor.deallocate()
            views.deinitialize()
            views.deallocate()
        }

        func copyState(from other: SyntheticCache) {
            func copyMap(_ dst: [Int: ManagedMetalBuffer], _ src: [Int: ManagedMetalBuffer]) {
                for (k, d) in dst {
                    if let s = src[k] { d.pointer.copyMemory(from: s.pointer, byteCount: d.byteLength) }
                }
            }
            copyMap(gdnConv, other.gdnConv)
            copyMap(gdnRec, other.gdnRec)
            copyMap(gdnRecAlt, other.gdnRecAlt)
            copyMap(pleConv, other.pleConv)
            copyMap(kCache, other.kCache)
            copyMap(kScale, other.kScale)
            copyMap(kBias, other.kBias)
            copyMap(vCache, other.vCache)
            copyMap(vScale, other.vScale)
            copyMap(vBias, other.vBias)
            copyMap(qsaRaw, other.qsaRaw)
            copyMap(qsaCmp, other.qsaCmp)
        }
    }

    private final class SyntheticMTPCache {
        let kCache: ManagedMetalBuffer
        let kScale: ManagedMetalBuffer?
        let kBias: ManagedMetalBuffer?
        let vCache: ManagedMetalBuffer
        let vScale: ManagedMetalBuffer?
        let vBias: ManagedMetalBuffer?
        let qsaRaw: ManagedMetalBuffer
        let qsaCmp: ManagedMetalBuffer
        var desc: Q4MTPCacheDesc

        init(model: SyntheticModel, target: SyntheticCache) throws {
            let rt = model.metal.runtime
            let cap = target.capacity
            let bits = target.bits
            let rowW = bits == 0 ? 512 : bits * 32
            kCache = try rt.allocate(byteCount: 2 * cap * rowW, dynamic: true)
            vCache = try rt.allocate(byteCount: 2 * cap * rowW, dynamic: true)
            qsaRaw = try rt.allocate(byteCount: 32 * 512, dynamic: true)
            qsaCmp = try rt.allocate(byteCount: (cap / 4) * 256, dynamic: true)
            if bits != 0 {
                kScale = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                kBias = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                vScale = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
                vBias = try rt.allocate(byteCount: 2 * cap * 16, dynamic: true)
            } else {
                kScale = nil
                kBias = nil
                vScale = nil
                vBias = nil
            }
            desc = Q4MTPCacheDesc(
                kv_bits: UInt32(bits), cap: UInt32(cap), raw_ring: 32, raw_width: 256,
                cos_table: target.cosTable.view, sin_table: target.sinTable.view,
                k_cache: kCache.view, k_scale: kScale?.view ?? LamqPtrView(),
                k_bias: kBias?.view ?? LamqPtrView(),
                v_cache: vCache.view, v_scale: vScale?.view ?? LamqPtrView(),
                v_bias: vBias?.view ?? LamqPtrView(),
                qsa_k_raw: qsaRaw.view, qsa_k_cmp: qsaCmp.view
            )
        }
    }

    private final class SyntheticDF2Cache {
        let kRings: [ManagedMetalBuffer]
        let vRings: [ManagedMetalBuffer]
        var desc: Q4DF2CacheDesc

        init(model: SyntheticModel, nLayers: Int = 2, cap: Int = 528) throws {
            let rt = model.metal.runtime
            let bytes = 2 * cap * 128 * 2
            var ks: [ManagedMetalBuffer] = []
            var vs: [ManagedMetalBuffer] = []
            var d = Q4DF2CacheDesc()
            d.n_layers = UInt32(nLayers)
            d.cap = UInt32(cap)
            d.ring_cap = UInt32(cap)
            for li in 0..<nLayers {
                let k = try rt.allocate(byteCount: bytes, dynamic: true)
                let v = try rt.allocate(byteCount: bytes, dynamic: true)
                ks.append(k)
                vs.append(v)
                withUnsafeMutableBytes(of: &d.k_ring) { $0.bindMemory(to: LamqPtrView.self)[li] = k.view }
                withUnsafeMutableBytes(of: &d.v_ring) { $0.bindMemory(to: LamqPtrView.self)[li] = v.view }
            }
            kRings = ks
            vRings = vs
            desc = d
        }
    }

    // MARK: - Comparison Helpers

    private static func bf16ToFloat(_ v: UInt16) -> Float { Float(bitPattern: UInt32(v) << 16) }

    private static func maxAbsDiffF32(_ a: UnsafeRawPointer, _ b: UnsafeRawPointer, count: Int) -> Float {
        let pa = a.assumingMemoryBound(to: Float.self)
        let pb = b.assumingMemoryBound(to: Float.self)
        var best: Float = 0
        for i in 0..<count { best = max(best, abs(pa[i] - pb[i])) }
        return best
    }

    private static func maxAbsDiffBF16(_ a: UnsafeRawPointer, _ b: UnsafeRawPointer, count: Int) -> Float {
        let pa = a.assumingMemoryBound(to: UInt16.self)
        let pb = b.assumingMemoryBound(to: UInt16.self)
        var best: Float = 0
        for i in 0..<count { best = max(best, abs(bf16ToFloat(pa[i]) - bf16ToFloat(pb[i]))) }
        return best
    }

    /// Dequantizes a `q4_0` / `q8_0` / `bf16` QSA KV plane `[2, cap, ...]` over positions `0..<validPos` and compares.
    private static func diffKVPlane(
        bits: Int, validPos: Int, cap: Int,
        aCache: ManagedMetalBuffer, aScale: ManagedMetalBuffer?, aBias: ManagedMetalBuffer?,
        bCache: ManagedMetalBuffer, bScale: ManagedMetalBuffer?, bBias: ManagedMetalBuffer?
    ) -> (maxDiff: Float, meanDiff: Float) {
        let total = max(1, 2 * validPos * 256)
        if bits == 0 {
            let pa = aCache.pointer.assumingMemoryBound(to: UInt16.self)
            let pb = bCache.pointer.assumingMemoryBound(to: UInt16.self)
            var best: Float = 0
            var sum: Double = 0
            for h in 0..<2 {
                for p in 0..<validPos {
                    let base = (h * cap + p) * 256
                    for d in 0..<256 {
                        let diff = abs(bf16ToFloat(pa[base + d]) - bf16ToFloat(pb[base + d]))
                        best = max(best, diff)
                        sum += Double(diff)
                    }
                }
            }
            return (best, Float(sum / Double(total)))
        }
        let paC = aCache.pointer.assumingMemoryBound(to: UInt8.self)
        let pbC = bCache.pointer.assumingMemoryBound(to: UInt8.self)
        let paS = aScale!.pointer.assumingMemoryBound(to: UInt16.self)
        let pbS = bScale!.pointer.assumingMemoryBound(to: UInt16.self)
        let paB = aBias!.pointer.assumingMemoryBound(to: UInt16.self)
        let pbB = bBias!.pointer.assumingMemoryBound(to: UInt16.self)
        let rowBytes = bits * 32
        var best: Float = 0
        var sum: Double = 0
        for h in 0..<2 {
            for p in 0..<validPos {
                let row = h * cap + p
                let cOff = row * rowBytes
                let sbOff = row * 8
                for g in 0..<8 {
                    let sa = bf16ToFloat(paS[sbOff + g])
                    let ba = bf16ToFloat(paB[sbOff + g])
                    let sb = bf16ToFloat(pbS[sbOff + g])
                    let bb = bf16ToFloat(pbB[sbOff + g])
                    for i in 0..<32 {
                        let d = g * 32 + i
                        let qa: Float
                        let qb: Float
                        if bits == 8 {
                            qa = Float(paC[cOff + d])
                            qb = Float(pbC[cOff + d])
                        } else {
                            let byte = d >> 1
                            let shift = (d & 1) * 4
                            qa = Float((paC[cOff + byte] >> shift) & 0xF)
                            qb = Float((pbC[cOff + byte] >> shift) & 0xF)
                        }
                        let diff = abs((qa * sa + ba) - (qb * sb + bb))
                        best = max(best, diff)
                        sum += Double(diff)
                    }
                }
            }
        }
        return (best, Float(sum / Double(total)))
    }

    private static func cosineSim(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (x, y) in zip(a, b) {
            dot += Double(x) * Double(y)
            na += Double(x) * Double(x)
            nb += Double(y) * Double(y)
        }
        return dot / max(1e-12, sqrt(na * nb))
    }

    private static func argmaxF32(_ p: UnsafeRawPointer, count: Int) -> Int {
        let f = p.assumingMemoryBound(to: Float.self)
        var bestIdx = 0
        var bestVal = f[0]
        for i in 1..<count where f[i] > bestVal {
            bestVal = f[i]
            bestIdx = i
        }
        return bestIdx
    }

    /// Runs the reference decode-loop prefill (`T <= stepCap`) over `tokens` starting at `startPos`.
    private static func runRefLoop(
        model: SyntheticModel, cache: SyntheticCache, tokens: [Int32], pleData: [UInt16]?,
        startPos: Int, stepCap: Int,
        wideOut: ManagedMetalBuffer? = nil,
        auxMask: UInt64 = 0, auxFinal: UInt32 = 0, auxSlots: Int = 0, auxOut: ManagedMetalBuffer? = nil,
        computeLastLogits: Bool = true, splitIoMode: UInt32 = 0
    ) throws -> [Float] {
        var lastLogits = [Float](repeating: 0, count: model.config.vocabSize)
        var offset = 0
        while offset < tokens.count {
            let chunk = min(stepCap, tokens.count - offset)
            let isLast = (offset + chunk == tokens.count)
            var args = Q4ForwardArgs()
            args.T = UInt32(chunk)
            args.start_pos = UInt32(startPos + offset)
            args.logits_mode = (computeLastLogits && isLast) ? 1 : 0
            args.split_io_mode = splitIoMode
            withUnsafeMutableBytes(of: &args.token_ids) { bytes in
                let dst = bytes.bindMemory(to: Int32.self)
                for i in 0..<chunk { dst[i] = tokens[offset + i] }
            }
            if let wideOut {
                args.wide_h_out = LamqPtrView(
                    ptr: wideOut.view.ptr + UInt64(offset * 8192 * 2),
                    nbytes: UInt64(chunk * 8192 * 2))
            }
            if let auxOut, auxSlots > 0 {
                let rowBytes = auxSlots * 2048 * 2
                args.aux_capture_mask = auxMask
                args.aux_capture_final = auxFinal
                args.aux_out = LamqPtrView(
                    ptr: auxOut.view.ptr + UInt64(offset * rowBytes),
                    nbytes: UInt64(chunk * rowBytes))
            }
            let rc: Int32
            if let pleData {
                rc = pleData.withUnsafeBufferPointer { buf in
                    args.ple_emb_cpu = UnsafeRawPointer(buf.baseAddress! + offset * 2048)
                    return q4_engine_forward(model.metal.engine, cache.descriptor, &args)
                }
            } else {
                rc = q4_engine_forward(model.metal.engine, cache.descriptor, &args)
            }
            guard rc == 0 else {
                throw AnvilEngineError.internalError("Ref q4_engine_forward failed (\(rc)) at offset \(offset)")
            }
            if computeLastLogits && isLast {
                let ptr = try #require(q4_engine_io_logits_ptr(model.metal.engine)).assumingMemoryBound(to: Float.self)
                for i in 0..<model.config.vocabSize { lastLogits[i] = ptr[i] }
            }
            offset += chunk
        }
        return lastLogits
    }

    /// Runs batched `q4_engine_prefill_chunk` over `tokens` (possibly across multiple chunks if `tokens.count > chunkCap`).
    private static func runBatchedPrefill(
        model: SyntheticModel, cache: SyntheticCache, tokens: [Int32], pleData: [UInt16]?,
        startPos: Int, chunkCap: Int, useAsyncPLE: Bool = false,
        wideOut: ManagedMetalBuffer? = nil,
        auxMask: UInt64 = 0, auxFinal: UInt32 = 0, auxSlots: Int = 0, auxOut: ManagedMetalBuffer? = nil,
        computeLastLogits: Bool = true, splitIoMode: UInt32 = 0,
        coldStatsOut: UnsafeMutablePointer<(UInt32, UInt64)>? = nil
    ) throws -> [Float] {
        var lastLogits = [Float](repeating: 0, count: model.config.vocabSize)
        var totalMisses: UInt32 = 0
        var totalBytes: UInt64 = 0
        var offset = 0
        while offset < tokens.count {
            let chunk = min(chunkCap, tokens.count - offset)
            let isLast = (offset + chunk == tokens.count)
            var args = Q4PrefillArgs()
            args.T = UInt32(chunk)
            args.start_pos = UInt32(startPos + offset)
            args.compute_last_logits = (computeLastLogits && isLast) ? 1 : 0
            args.split_io_mode = splitIoMode
            if let wideOut {
                args.wide_h_out = LamqPtrView(
                    ptr: wideOut.view.ptr + UInt64(offset * 8192 * 2),
                    nbytes: UInt64(chunk * 8192 * 2))
            }
            if let auxOut, auxSlots > 0 {
                let rowBytes = auxSlots * 2048 * 2
                args.aux_capture_mask = auxMask
                args.aux_capture_final = auxFinal
                args.aux_out = LamqPtrView(
                    ptr: auxOut.view.ptr + UInt64(offset * rowBytes),
                    nbytes: UInt64(chunk * rowBytes))
            }

            final class PLEBox {
                let slice: [UInt16]
                init(_ s: [UInt16]) { slice = s }
            }
            let pleBox: PLEBox? = (useAsyncPLE && pleData != nil)
                ? PLEBox(Array(pleData![(offset * 2048)..<((offset + chunk) * 2048)]))
                : nil

            let rc: Int32 = tokens.withUnsafeBufferPointer { tokBuf in
                args.token_ids = tokBuf.baseAddress! + offset
                if let pleBox {
                    args.ple_fill_user = Unmanaged.passUnretained(pleBox).toOpaque()
                    args.ple_fill_cb = { user, dst in
                        guard let user, let dst else { return -1 }
                        let box = Unmanaged<PLEBox>.fromOpaque(user).takeUnretainedValue()
                        box.slice.withUnsafeBytes { bytes in
                            if let base = bytes.baseAddress { dst.copyMemory(from: base, byteCount: bytes.count) }
                        }
                        return 0
                    }
                    return withExtendedLifetime(pleBox) {
                        q4_engine_prefill_chunk(model.metal.engine, cache.descriptor, &args)
                    }
                } else if let pleData {
                    return pleData.withUnsafeBufferPointer { pleBuf in
                        args.ple_emb_cpu = UnsafeRawPointer(pleBuf.baseAddress! + offset * 2048)
                        return q4_engine_prefill_chunk(model.metal.engine, cache.descriptor, &args)
                    }
                } else {
                    return q4_engine_prefill_chunk(model.metal.engine, cache.descriptor, &args)
                }
            }
            guard rc == 0 else {
                throw AnvilEngineError.internalError("q4_engine_prefill_chunk failed (\(rc)) at offset \(offset)")
            }
            totalMisses &+= args.split_cold_misses_out
            totalBytes &+= args.split_cold_bytes_out
            if computeLastLogits && isLast {
                let ptr = try #require(q4_engine_io_logits_ptr(model.metal.engine)).assumingMemoryBound(to: Float.self)
                for i in 0..<model.config.vocabSize { lastLogits[i] = ptr[i] }
            }
            offset += chunk
        }
        coldStatsOut?.pointee = (totalMisses, totalBytes)
        return lastLogits
    }

    private static func compareCaches(
        label: String, model: SyntheticModel, ref: SyntheticCache, bat: SyntheticCache, validPos: Int
    ) -> (
        gdnRec: Float, gdnConv: Float, pleConv: Float,
        qsaK: Float, qsaKMean: Float, qsaV: Float, qsaVMean: Float, qsaRaw: Float, qsaCmp: Float
    ) {
        var maxGdnRec: Float = 0
        var maxGdnConv: Float = 0
        var maxPleConv: Float = 0
        var maxQsaK: Float = 0
        var maxQsaKMean: Float = 0
        var maxQsaV: Float = 0
        var maxQsaVMean: Float = 0
        var maxQsaRaw: Float = 0
        var maxQsaCmp: Float = 0

        for li in 0..<model.config.numLayers {
            if let r = ref.gdnRec[li], let b = bat.gdnRec[li] {
                maxGdnRec = max(maxGdnRec, maxAbsDiffF32(r.pointer, b.pointer, count: 32 * 128 * 128))
            }
            if let r = ref.gdnConv[li], let b = bat.gdnConv[li] {
                maxGdnConv = max(maxGdnConv, maxAbsDiffBF16(r.pointer, b.pointer, count: 3 * 8192))
            }
            if let r = ref.pleConv[li], let b = bat.pleConv[li] {
                maxPleConv = max(maxPleConv, maxAbsDiffBF16(r.pointer, b.pointer, count: 9 * 8192))
            }
            if let rk = ref.kCache[li], let bk = bat.kCache[li],
               let rv = ref.vCache[li], let bv = bat.vCache[li],
               let rr = ref.qsaRaw[li], let br = bat.qsaRaw[li],
               let rc = ref.qsaCmp[li], let bc = bat.qsaCmp[li]
            {
                let kd = diffKVPlane(
                    bits: ref.bits, validPos: validPos, cap: ref.capacity,
                    aCache: rk, aScale: ref.kScale[li], aBias: ref.kBias[li],
                    bCache: bk, bScale: bat.kScale[li], bBias: bat.kBias[li])
                let vd = diffKVPlane(
                    bits: ref.bits, validPos: validPos, cap: ref.capacity,
                    aCache: rv, aScale: ref.vScale[li], aBias: ref.vBias[li],
                    bCache: bv, bScale: bat.vScale[li], bBias: bat.vBias[li])
                maxQsaK = max(maxQsaK, kd.maxDiff)
                maxQsaKMean = max(maxQsaKMean, kd.meanDiff)
                maxQsaV = max(maxQsaV, vd.maxDiff)
                maxQsaVMean = max(maxQsaVMean, vd.meanDiff)
                let rawRows = min(validPos, 16)
                maxQsaRaw = max(maxQsaRaw, maxAbsDiffBF16(rr.pointer, br.pointer, count: rawRows * 128))
                let cmpGroups = validPos / 4
                if cmpGroups > 0 {
                    maxQsaCmp = max(maxQsaCmp, maxAbsDiffBF16(rc.pointer, bc.pointer, count: cmpGroups * 128))
                }
            }
        }
        print(
            "[\(label)] cache diffs: gdnRec=\(maxGdnRec) gdnConv=\(maxGdnConv) pleConv=\(maxPleConv) "
            + "qsaK=\(maxQsaK)(mean=\(maxQsaKMean)) qsaV=\(maxQsaV)(mean=\(maxQsaVMean)) "
            + "qsaRaw=\(maxQsaRaw) qsaCmp=\(maxQsaCmp)")
        return (maxGdnRec, maxGdnConv, maxPleConv, maxQsaK, maxQsaKMean, maxQsaV, maxQsaVMean, maxQsaRaw, maxQsaCmp)
    }

    private static func makeTokens(_ count: Int, vocab: Int, seed: UInt64) -> [Int32] {
        var rng = PRNG(seed: seed)
        return (0..<count).map { _ in Int32(rng.nextU64() % UInt64(vocab)) }
    }

    private static func makePLE(_ count: Int, seed: UInt64) -> [UInt16] {
        var rng = PRNG(seed: seed)
        return (0..<(count * 2048)).map { _ in rng.normal(scale: 0.2).q4BF16 }
    }

    // MARK: - Tests

    @Test
    func metal41PrefillLibrary() throws {
        let metal = try Qwen4Metal(archivePath: nil)
        #expect(metal.runtime.supportsMetal4)
        let required = [
            "q4_prefill_nax_bf16_gemm", "q4_prefill_nax_router_bf16_f32",
            "q4_prefill_nax_q8_g64_gemm", "q4_prefill_nax_q6_g64_gemm",
            "q4_prefill_nax_q5_g64_gemm", "q4_prefill_nax_q4_g64_gemm",
            "q4_prefill_hc_up_mix_nax_q6", "q4_prefill_hc_up_mix_nax_q8",
            "q4_prefill_hc_up_mix_nax_q4", "q4_prefill_hc_up_mix_nax_bf16",
            "q4_prefill_ple_conv_add_bf16", "q4_prefill_ple_conv_update_bf16",
            "q4_prefill_gdn_pre_bf16", "q4_prefill_gdn_conv_update_bf16",
            "q4_prefill_gdn_chunk_s1_c32", "q4_prefill_gdn_chunk_s2_c32",
            "q4_prefill_qsa_score_nax_peaks_f32", "q4_prefill_qsa_union_bq2_u32",
            "q4_prefill_qsa_dense_sdpa_nax_bf16", "q4_prefill_qsa_dense_sdpa_nax_q8",
            "q4_prefill_qsa_dense_sdpa_nax_q4", "q4_prefill_qsa_sparse_sdpa_nax_bf16",
            "q4_prefill_qsa_sparse_sdpa_nax_q8", "q4_prefill_qsa_sparse_sdpa_nax_q4",
            "q4_prefill_moe_sort_plan_256", "q4_prefill_swiglu_rht512_f16",
            "q4_prefill_swiglu_rht512_bits_f16", "q4_prefill_moe_f456_gu_nax",
            "q4_prefill_moe_f456_dn_nax", "q4_prefill_moe_periodic_gu_nax",
            "q4_prefill_moe_periodic_dn_nax",
        ]
        for k in required {
            #expect(lamq_metal_has_kernel(metal.runtime.context, k) == 1, "Missing kernel \(k)")
        }
    }

    @Test(arguments: [4, 8, 0])
    func packedEndToEndParity(kvBits: Int) throws {
        var cfg = FixtureConfig()
        cfg.indexerBudget = 512
        cfg.routerBF16 = (kvBits != 8)  // Exercise both BF16 and F32 routers!
        cfg.gdnGateSigmoid = (kvBits == 0)  // Exercise both SiLU and Sigmoid GDN gates!
        let model = try SyntheticModel(config: cfg)
        defer { q4_engine_prefill_release_workspace(model.metal.engine) }

        // --- Case A: pos_start = 0, T = 137 (single chunk, non-multiple of 2/4/8/16/32/64) + async PLE ---
        let tokensA = Self.makeTokens(137, vocab: cfg.vocabSize, seed: 1001 + UInt64(kvBits))
        let pleA = Self.makePLE(137, seed: 2001 + UInt64(kvBits))
        let refCacheA = try SyntheticCache(model: model, capacity: 256, bits: kvBits)
        let batCacheA = try SyntheticCache(model: model, capacity: 256, bits: kvBits)
        let refWideA = try model.allocate(137 * 8192 * 2, dynamic: true)
        let batWideA = try model.allocate(137 * 8192 * 2, dynamic: true)

        let refLogitsA = try Self.runRefLoop(
            model: model, cache: refCacheA, tokens: tokensA, pleData: pleA,
            startPos: 0, stepCap: 16, wideOut: refWideA)
        let batLogitsA = try Self.runBatchedPrefill(
            model: model, cache: batCacheA, tokens: tokensA, pleData: pleA,
            startPos: 0, chunkCap: 512, useAsyncPLE: true, wideOut: batWideA)

        let logitDiffA = zip(refLogitsA, batLogitsA).map { abs($0 - $1) }.max() ?? 0
        let refTopA = refLogitsA.enumerated().max(by: { $0.element < $1.element })!.offset
        let batTopA = batLogitsA.enumerated().max(by: { $0.element < $1.element })!.offset
        let wideDiffA = Self.maxAbsDiffBF16(refWideA.pointer, batWideA.pointer, count: 137 * 8192)
        let cDiffA = Self.compareCaches(
            label: "packed-kv\(kvBits)-pos0-T137", model: model, ref: refCacheA, bat: batCacheA, validPos: 137)
        print("[packed-kv\(kvBits)-pos0-T137] logitMaxDiff=\(logitDiffA) top1=(\(refTopA),\(batTopA)) wideDiff=\(wideDiffA)")

        #expect(refTopA == batTopA)
        #expect(logitDiffA < 0.05)
        #expect(wideDiffA < 0.1)
        #expect(cDiffA.gdnRec < 0.02)
        #expect(cDiffA.gdnConv < 0.05)
        #expect(cDiffA.pleConv < 0.05)
        // A single 1-ULP BF16 rounding flip on q4_0 shifts one element by 1 quantization bin (~0.40 for K),
        // while meanAbsDiff across all K/V elements stays tiny (< 0.005).
        let kvMaxTol: Float = kvBits == 4 ? 0.55 : 0.1
        #expect(cDiffA.qsaK < kvMaxTol)
        #expect(cDiffA.qsaKMean < 0.01)
        #expect(cDiffA.qsaV < (kvBits == 4 ? 0.25 : 0.05))
        #expect(cDiffA.qsaVMean < 0.005)
        #expect(cDiffA.qsaRaw < 0.05)
        #expect(cDiffA.qsaCmp < 0.05)

        // Verify follow-up decode step T=1 matches between ref cache and batched cache!
        let nextTok: [Int32] = [77]
        let nextPLE = Self.makePLE(1, seed: 9999)
        let refNext = try Self.runRefLoop(
            model: model, cache: refCacheA, tokens: nextTok, pleData: nextPLE, startPos: 137, stepCap: 1)
        let batNext = try Self.runRefLoop(
            model: model, cache: batCacheA, tokens: nextTok, pleData: nextPLE, startPos: 137, stepCap: 1)
        let nextDiff = zip(refNext, batNext).map { abs($0 - $1) }.max() ?? 0
        let refNextTop = refNext.enumerated().max(by: { $0.element < $1.element })!.offset
        let batNextTop = batNext.enumerated().max(by: { $0.element < $1.element })!.offset
        print("[packed-kv\(kvBits)-postDecode] logitMaxDiff=\(nextDiff) top1=(\(refNextTop),\(batNextTop))")
        #expect(refNextTop == batNextTop)
        #expect(nextDiff < 0.05)

        // --- Case B: non-zero pos_start = 19, T = 113 across 2 batched chunks (chunkCap = 64 -> 64 + 49) ---
        let prefixTokens = Self.makeTokens(19, vocab: cfg.vocabSize, seed: 3001 + UInt64(kvBits))
        let prefixPLE = Self.makePLE(19, seed: 3101 + UInt64(kvBits))
        let contTokens = Self.makeTokens(113, vocab: cfg.vocabSize, seed: 3201 + UInt64(kvBits))
        let contPLE = Self.makePLE(113, seed: 3301 + UInt64(kvBits))
        let refCacheB = try SyntheticCache(model: model, capacity: 256, bits: kvBits)
        let batCacheB = try SyntheticCache(model: model, capacity: 256, bits: kvBits)
        _ = try Self.runRefLoop(
            model: model, cache: refCacheB, tokens: prefixTokens, pleData: prefixPLE,
            startPos: 0, stepCap: 16, computeLastLogits: false)
        batCacheB.copyState(from: refCacheB)

        let refLogitsB = try Self.runRefLoop(
            model: model, cache: refCacheB, tokens: contTokens, pleData: contPLE,
            startPos: 19, stepCap: 16)
        let batLogitsB = try Self.runBatchedPrefill(
            model: model, cache: batCacheB, tokens: contTokens, pleData: contPLE,
            startPos: 19, chunkCap: 64, useAsyncPLE: false)

        let logitDiffB = zip(refLogitsB, batLogitsB).map { abs($0 - $1) }.max() ?? 0
        let refTopB = refLogitsB.enumerated().max(by: { $0.element < $1.element })!.offset
        let batTopB = batLogitsB.enumerated().max(by: { $0.element < $1.element })!.offset
        let cDiffB = Self.compareCaches(
            label: "packed-kv\(kvBits)-pos19-T113", model: model, ref: refCacheB, bat: batCacheB, validPos: 132)
        print("[packed-kv\(kvBits)-pos19-T113] logitMaxDiff=\(logitDiffB) top1=(\(refTopB),\(batTopB))")
        #expect(refTopB == batTopB)
        #expect(logitDiffB < 0.05)
        #expect(cDiffB.gdnRec < 0.02)
        #expect(cDiffB.pleConv < 0.05)
        #expect(cDiffB.qsaCmp < 0.05)
    }

    @Test
    func sparseQSAParitySmallAnd512Budget() throws {
        // --- 3A: Small budget (indexerBudget = 64 -> keep = 16), crossing budget mid-chunk (pos=0, T=137) ---
        do {
            var cfg = FixtureConfig()
            cfg.indexerBudget = 64
            cfg.indexerGroupSize = 4
            let model = try SyntheticModel(config: cfg)
            defer { q4_engine_prefill_release_workspace(model.metal.engine) }

            for bits in [4, 8, 0] {
                let tokens = Self.makeTokens(137, vocab: cfg.vocabSize, seed: 4100 + UInt64(bits))
                let ple = Self.makePLE(137, seed: 4200 + UInt64(bits))
                let refCache = try SyntheticCache(model: model, capacity: 256, bits: bits)
                let batCache = try SyntheticCache(model: model, capacity: 256, bits: bits)

                let refLogits = try Self.runRefLoop(
                    model: model, cache: refCache, tokens: tokens, pleData: ple, startPos: 0, stepCap: 16)
                let batLogits = try Self.runBatchedPrefill(
                    model: model, cache: batCache, tokens: tokens, pleData: ple, startPos: 0, chunkCap: 512)
                let diff = zip(refLogits, batLogits).map { abs($0 - $1) }.max() ?? 0
                let cos = Self.cosineSim(refLogits, batLogits)
                let rTop = refLogits.enumerated().max(by: { $0.element < $1.element })!.offset
                let bTop = batLogits.enumerated().max(by: { $0.element < $1.element })!.offset
                print("[sparse-keep16-kv\(bits)] logitMaxDiff=\(diff) cos=\(String(format: "%.6f", cos)) top1=(\(rTop),\(bTop))")
                #expect(rTop == bTop)
                #expect(cos > 0.999)
                #expect(diff < 0.12)
            }
        }

        // --- 3B: Real keep = 512 (indexerBudget = 2048, startPos = 2065, T = 137 -> n_groups = 550 > 512) ---
        do {
            var cfg = FixtureConfig()
            cfg.numLayers = 2
            cfg.fullAttnLayers = [1]
            cfg.pleLayerIndices = []
            cfg.indexerBudget = 2048
            cfg.indexerGroupSize = 4
            let model = try SyntheticModel(config: cfg)
            defer { q4_engine_prefill_release_workspace(model.metal.engine) }

            let refCache = try SyntheticCache(model: model, capacity: 2304, bits: 4)
            let batCache = try SyntheticCache(model: model, capacity: 2304, bits: 4)

            // Seed 2065 synthetic KV + indexer compressed groups so we jump directly into sparse keep=512!
            var rng = PRNG(seed: 512_512)
            let kc = refCache.kCache[1]!.pointer.assumingMemoryBound(to: UInt8.self)
            let vc = refCache.vCache[1]!.pointer.assumingMemoryBound(to: UInt8.self)
            for i in 0..<refCache.kCache[1]!.byteLength {
                kc[i] = UInt8(truncatingIfNeeded: rng.nextU64())
                vc[i] = UInt8(truncatingIfNeeded: rng.nextU64())
            }
            for buf in [refCache.kScale[1]!, refCache.vScale[1]!] {
                let p = buf.pointer.assumingMemoryBound(to: UInt16.self)
                for i in 0..<(buf.byteLength / 2) { p[i] = Float(0.05).q4BF16 }
            }
            for buf in [refCache.kBias[1]!, refCache.vBias[1]!] {
                let p = buf.pointer.assumingMemoryBound(to: UInt16.self)
                for i in 0..<(buf.byteLength / 2) { p[i] = Float(-0.375).q4BF16 }
            }
            let qcmp = refCache.qsaCmp[1]!.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<(516 * 128) { qcmp[i] = rng.normal(scale: 0.4).q4BF16 }
            let qraw = refCache.qsaRaw[1]!.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<(16 * 128) { qraw[i] = rng.normal(scale: 0.4).q4BF16 }
            batCache.copyState(from: refCache)

            let tokens = Self.makeTokens(137, vocab: cfg.vocabSize, seed: 512_999)
            let refLogits = try Self.runRefLoop(
                model: model, cache: refCache, tokens: tokens, pleData: nil, startPos: 2065, stepCap: 16)
            let batLogits = try Self.runBatchedPrefill(
                model: model, cache: batCache, tokens: tokens, pleData: nil, startPos: 2065, chunkCap: 512)
            let diff = zip(refLogits, batLogits).map { abs($0 - $1) }.max() ?? 0
            let rTop = refLogits.enumerated().max(by: { $0.element < $1.element })!.offset
            let bTop = batLogits.enumerated().max(by: { $0.element < $1.element })!.offset
            print("[sparse-keep512-pos2065-T137] logitMaxDiff=\(diff) top1=(\(rTop),\(bTop))")
            #expect(rTop == bTop)
            #expect(diff < 0.05)
        }
    }

    @Test(arguments: [0, 24])
    func splitMoEAndPoolParity(poolSlots: Int) throws {
        var cfg = FixtureConfig()
        cfg.numLayers = 2
        cfg.fullAttnLayers = [1]
        cfg.pleLayerIndices = []
        cfg.moeMode = .split(hotCount: 16, poolSlots: poolSlots)
        let model = try SyntheticModel(config: cfg)
        defer { q4_engine_prefill_release_workspace(model.metal.engine) }

        let tokens = Self.makeTokens(137, vocab: cfg.vocabSize, seed: 6100 + UInt64(poolSlots))
        let refCache = try SyntheticCache(model: model, capacity: 256, bits: 4)
        let batCache = try SyntheticCache(model: model, capacity: 256, bits: 4)

        let ioMode: UInt32 = poolSlots == 0 ? 0 : 1  // Test both mmap memcpy (0) and parallel pread (1)!
        let refLogits = try Self.runRefLoop(
            model: model, cache: refCache, tokens: tokens, pleData: nil,
            startPos: 0, stepCap: 8, splitIoMode: ioMode)
        var coldStats: (UInt32, UInt64) = (0, 0)
        let batLogits = try Self.runBatchedPrefill(
            model: model, cache: batCache, tokens: tokens, pleData: nil,
            startPos: 0, chunkCap: 256, splitIoMode: ioMode, coldStatsOut: &coldStats)

        let diff = zip(refLogits, batLogits).map { abs($0 - $1) }.max() ?? 0
        let rTop = refLogits.enumerated().max(by: { $0.element < $1.element })!.offset
        let bTop = batLogits.enumerated().max(by: { $0.element < $1.element })!.offset
        let cDiff = Self.compareCaches(
            label: "split-pool\(poolSlots)-io\(ioMode)", model: model, ref: refCache, bat: batCache, validPos: 137)
        print(
            "[split-pool\(poolSlots)-io\(ioMode)] logitMaxDiff=\(diff) top1=(\(rTop),\(bTop)) "
            + "coldMisses=\(coldStats.0) coldBytes=\(coldStats.1)")
        #expect(coldStats.0 > 0)
        #expect(coldStats.1 > 0)
        if poolSlots > 0 {
            var counters = Q4SplitPoolCounters()
            #expect(q4_engine_split_pool_counters(model.metal.engine, 0, &counters) == 0)
            print("[split-pool\(poolSlots)-counters] hits=\(counters.hits) misses=\(counters.misses) resident=\(counters.resident_count)")
            #expect(counters.hits > 0)
            #expect(counters.misses > 0)
        }
        #expect(rTop == bTop)
        #expect(diff < 0.05)
        #expect(cDiff.gdnRec < 0.02)
    }

    @Test
    func periodicMoEParity() throws {
        var cfg = FixtureConfig()
        cfg.numLayers = 2
        cfg.fullAttnLayers = [1]
        cfg.pleLayerIndices = []
        cfg.moeMode = .periodic
        let model = try SyntheticModel(config: cfg)
        defer { q4_engine_prefill_release_workspace(model.metal.engine) }

        let tokens = Self.makeTokens(137, vocab: cfg.vocabSize, seed: 7100)
        let refCache = try SyntheticCache(model: model, capacity: 256, bits: 4)
        let batCache = try SyntheticCache(model: model, capacity: 256, bits: 4)

        let refLogits = try Self.runRefLoop(
            model: model, cache: refCache, tokens: tokens, pleData: nil, startPos: 0, stepCap: 16)
        let batLogits = try Self.runBatchedPrefill(
            model: model, cache: batCache, tokens: tokens, pleData: nil, startPos: 0, chunkCap: 512)
        let diff = zip(refLogits, batLogits).map { abs($0 - $1) }.max() ?? 0
        let rTop = refLogits.enumerated().max(by: { $0.element < $1.element })!.offset
        let bTop = batLogits.enumerated().max(by: { $0.element < $1.element })!.offset
        print("[periodic-MoE-T137] logitMaxDiff=\(diff) top1=(\(rTop),\(bTop))")
        #expect(rTop == bTop)
        #expect(diff < 0.05)
    }

    @Test
    func companionMTPAndDFlash2Parity() throws {
        let cfg = FixtureConfig()
        let model = try SyntheticModel(config: cfg)
        defer { q4_engine_prefill_release_workspace(model.metal.engine) }
        var rng = PRNG(seed: 8080)
        try model.bindSyntheticMTP(rng: &rng)
        defer { q4_engine_unbind_mtp(model.metal.engine) }

        let auxMask: UInt64 = (1 << 1) | (1 << 3)
        let auxFinal: UInt32 = 1
        let auxSlots = 3
        try model.bindSyntheticDFlash2(auxSlots: auxSlots, slidingWindow: 512, rng: &rng)

        let T1 = 137
        let T2 = 71
        let allTokens = Self.makeTokens(T1 + T2, vocab: cfg.vocabSize, seed: 8181)
        let allPLE = Self.makePLE(T1 + T2, seed: 8282)

        let refCache = try SyntheticCache(model: model, capacity: 256, bits: 4)
        let batCache = try SyntheticCache(model: model, capacity: 256, bits: 4)
        let refMTP = try SyntheticMTPCache(model: model, target: refCache)
        let batMTP = try SyntheticMTPCache(model: model, target: batCache)
        let refDF2 = try SyntheticDF2Cache(model: model)
        let batDF2 = try SyntheticDF2Cache(model: model)

        // --- Reference path: T <= 16 target + q4_engine_mtp_sync + q4_engine_df2_append_kv ---
        let refLastWide = try model.allocate(8192 * 2, dynamic: true)
        var pos = 0
        while pos < allTokens.count {
            let chunk = min(16, allTokens.count - pos)
            var args = Q4ForwardArgs()
            args.T = UInt32(chunk)
            args.start_pos = UInt32(pos)
            args.wide_h_out = LamqPtrView(ptr: 0, nbytes: UInt64(chunk * 8192 * 2))
            args.aux_capture_mask = auxMask
            args.aux_capture_final = auxFinal
            args.aux_out = LamqPtrView(ptr: 0, nbytes: UInt64(chunk * auxSlots * 2048 * 2))
            withUnsafeMutableBytes(of: &args.token_ids) { bytes in
                let dst = bytes.bindMemory(to: Int32.self)
                for i in 0..<chunk { dst[i] = allTokens[pos + i] }
            }
            let rc = allPLE.withUnsafeBufferPointer { pleBuf in
                args.ple_emb_cpu = UnsafeRawPointer(pleBuf.baseAddress! + pos * 2048)
                return q4_engine_forward(model.metal.engine, refCache.descriptor, &args)
            }
            #expect(rc == 0)

            // DFlash-2 append in slices of <= 8 FIRST (q4_engine_mtp_sync reuses io_aux_off as h_wide staging!)
            let ioAux = try #require(q4_engine_io_aux_ptr(model.metal.engine, UInt32(auxSlots)))
            let auxRowBytes = auxSlots * 2048 * 2
            for start in stride(from: 0, to: chunk, by: 8) {
                let sub = min(8, chunk - start)
                let view = LamqPtrView(
                    ptr: UInt64(UInt(bitPattern: ioAux + start * auxRowBytes)),
                    nbytes: UInt64(sub * auxRowBytes))
                refDF2.desc.seen = UInt32(pos + start)
                #expect(q4_engine_df2_append_kv(
                    model.metal.engine, &refDF2.desc, view, UInt32(sub), UInt32(pos + start), start == 0 ? 1 : 0) == 0)
            }

            // MTP sync in slices of <= 15
            for start in stride(from: pos == 0 ? 1 : 0, to: chunk, by: 15) {
                let end = min(start + 15, chunk)
                var sync = Q4MTPSyncArgs()
                sync.upd_T = UInt32(end - start)
                sync.mtp_start_pos = UInt32(pos + start - 1)
                sync.upd_use_gpu_tok = 1
                sync.upd_h_from_io = 1
                sync.upd_has_prev_h = start == 0 ? 1 : 0
                sync.upd_prev_h_cpu = UnsafeRawPointer(refLastWide.pointer)
                withUnsafeMutableBytes(of: &sync.upd_token_ids) { bytes in
                    let dst = bytes.bindMemory(to: Int32.self)
                    for i in start..<end { dst[i - start] = allTokens[pos + i] }
                }
                withUnsafeMutableBytes(of: &sync.upd_h_rows) { bytes in
                    let dst = bytes.bindMemory(to: UInt32.self)
                    for i in start..<end where i > 0 { dst[i - start] = UInt32(i - 1) }
                }
                #expect(q4_engine_mtp_sync(model.metal.engine, refCache.descriptor, &refMTP.desc, &sync) == 0)
            }
            let ioWide = try #require(q4_engine_io_wide_ptr(model.metal.engine))
            refLastWide.pointer.copyMemory(from: ioWide + (chunk - 1) * 8192 * 2, byteCount: 8192 * 2)
            pos += chunk
        }

        // --- Batched path: two chunks (T1 = 137 at pos 0, T2 = 71 at pos 137) using zero-copy row-0 shift ---
        let maxChunk = max(T1, T2)
        let prefillWide = try model.allocate((maxChunk + 1) * 8192 * 2, dynamic: true)
        let prefillAux = try model.allocate(maxChunk * auxSlots * 2048 * 2, dynamic: true)
        let batLastWide = try model.allocate(8192 * 2, dynamic: true)

        for (chunkStart, chunkLen) in [(0, T1), (T1, T2)] {
            prefillWide.pointer.copyMemory(from: batLastWide.pointer, byteCount: 8192 * 2)
            let chunkToks = Array(allTokens[chunkStart..<(chunkStart + chunkLen)])
            let chunkPLE = Array(allPLE[(chunkStart * 2048)..<((chunkStart + chunkLen) * 2048)])
            var args = Q4PrefillArgs()
            args.T = UInt32(chunkLen)
            args.start_pos = UInt32(chunkStart)
            args.wide_h_out = LamqPtrView(
                ptr: prefillWide.view.ptr + UInt64(8192 * 2), nbytes: UInt64(chunkLen * 8192 * 2))
            args.aux_capture_mask = auxMask
            args.aux_capture_final = auxFinal
            args.aux_out = LamqPtrView(
                ptr: prefillAux.view.ptr, nbytes: UInt64(chunkLen * auxSlots * 2048 * 2))
            let rc = chunkToks.withUnsafeBufferPointer { tokBuf in
                chunkPLE.withUnsafeBufferPointer { pleBuf in
                    args.token_ids = tokBuf.baseAddress
                    args.ple_emb_cpu = UnsafeRawPointer(pleBuf.baseAddress!)
                    return q4_engine_prefill_chunk(model.metal.engine, batCache.descriptor, &args)
                }
            }
            #expect(rc == 0)

            // MTP batched KV append
            let mtpToks: [Int32] = chunkStart == 0 ? Array(chunkToks.dropFirst()) : chunkToks
            let mtpStart: UInt32 = chunkStart == 0 ? 0 : UInt32(chunkStart - 1)
            let mtpHView = LamqPtrView(
                ptr: prefillWide.view.ptr + (chunkStart == 0 ? UInt64(8192 * 2) : 0),
                nbytes: UInt64(mtpToks.count * 8192 * 2))
            let mrc = mtpToks.withUnsafeBufferPointer { idBuf in
                q4_engine_mtp_prefill_kv(
                    model.metal.engine, &batMTP.desc, UInt32(mtpToks.count), mtpStart, 0,
                    1, idBuf.baseAddress, nil, mtpHView)
            }
            #expect(mrc == 0)
            batLastWide.pointer.copyMemory(from: prefillWide.pointer + chunkLen * 8192 * 2, byteCount: 8192 * 2)

            // DFlash-2 batched KV append
            batDF2.desc.seen = UInt32(chunkStart)
            let dfView = LamqPtrView(ptr: prefillAux.view.ptr, nbytes: UInt64(chunkLen * auxSlots * 2048 * 2))
            #expect(q4_engine_df2_prefill_kv(
                model.metal.engine, &batDF2.desc, dfView, UInt32(chunkLen), UInt32(chunkStart)) == 0)
            batDF2.desc.seen = UInt32(chunkStart + chunkLen)
        }

        // Compare MTP caches (validPos = T1 + T2 - 1 = 207)
        let mtpValid = T1 + T2 - 1
        let mtpKDiff = Self.diffKVPlane(
            bits: 4, validPos: mtpValid, cap: refCache.capacity,
            aCache: refMTP.kCache, aScale: refMTP.kScale, aBias: refMTP.kBias,
            bCache: batMTP.kCache, bScale: batMTP.kScale, bBias: batMTP.kBias)
        let mtpVDiff = Self.diffKVPlane(
            bits: 4, validPos: mtpValid, cap: refCache.capacity,
            aCache: refMTP.vCache, aScale: refMTP.vScale, aBias: refMTP.vBias,
            bCache: batMTP.vCache, bScale: batMTP.vScale, bBias: batMTP.vBias)
        let mtpCmpDiff = Self.maxAbsDiffBF16(refMTP.qsaCmp.pointer, batMTP.qsaCmp.pointer, count: (mtpValid / 4) * 128)
        let mtpLastHDiff = Self.maxAbsDiffBF16(refLastWide.pointer, batLastWide.pointer, count: 8192)

        // Compare DFlash-2 KV rings across both layers (validPos = T1 + T2 = 208)
        var df2KDiff: Float = 0
        var df2VDiff: Float = 0
        for li in 0..<2 {
            for h in 0..<2 {
                let off = h * Int(refDF2.desc.cap) * 128 * 2
                df2KDiff = max(df2KDiff, Self.maxAbsDiffBF16(
                    refDF2.kRings[li].pointer + off, batDF2.kRings[li].pointer + off, count: (T1 + T2) * 128))
                df2VDiff = max(df2VDiff, Self.maxAbsDiffBF16(
                    refDF2.vRings[li].pointer + off, batDF2.vRings[li].pointer + off, count: (T1 + T2) * 128))
            }
        }
        print(
            "[companions-T208] mtpK=\(mtpKDiff.maxDiff)(mean=\(mtpKDiff.meanDiff)) "
            + "mtpV=\(mtpVDiff.maxDiff)(mean=\(mtpVDiff.meanDiff)) mtpCmp=\(mtpCmpDiff) "
            + "mtpLastH=\(mtpLastHDiff) df2K=\(df2KDiff) df2V=\(df2VDiff)")
        #expect(mtpKDiff.maxDiff < 0.55)
        #expect(mtpKDiff.meanDiff < 0.01)
        #expect(mtpVDiff.maxDiff < 0.25)
        #expect(mtpVDiff.meanDiff < 0.005)
        #expect(mtpCmpDiff < 0.05)
        #expect(mtpLastHDiff < 0.1)
        #expect(df2KDiff < 0.05)
        #expect(df2VDiff < 0.05)
    }

    @Test
    func workspaceFootprintReleaseAndAneHook() throws {
        // 1. Measure packed T_chunk = 512 workspace footprint & release
        do {
            var cfg = FixtureConfig()
            cfg.numLayers = 2
            cfg.fullAttnLayers = [1]
            cfg.pleLayerIndices = [0]
            let model = try SyntheticModel(config: cfg)
            let cache = try SyntheticCache(model: model, capacity: 576, bits: 4)
            let tokens = Self.makeTokens(512, vocab: cfg.vocabSize, seed: 9100)
            let ple = Self.makePLE(512, seed: 9200)
            _ = try Self.runBatchedPrefill(
                model: model, cache: cache, tokens: tokens, pleData: ple,
                startPos: 0, chunkCap: 512, computeLastLogits: false)
            let packedBytes = q4_engine_prefill_workspace_bytes(model.metal.engine)
            print("[workspace] packed T=512 bytes=\(packedBytes) (\(String(format: "%.2f", Double(packedBytes) / 1_048_576.0)) MiB)")
            #expect(packedBytes > 0)
            #expect(packedBytes < 100 * 1_048_576)

            // Verify Rank 7 ANE hook callback gets invoked on every layer and falls back cleanly on return > 0!
            final class HookCounter {
                var calls = 0
                var gdnCalls = 0
                var qsaCalls = 0
            }
            let counter = HookCounter()
            var hook = Q4PrefillAneAttnHook(
                fn: { user, args in
                    guard let user, let args else { return 1 }
                    let c = Unmanaged<HookCounter>.fromOpaque(user).takeUnretainedValue()
                    c.calls += 1
                    if args.pointee.is_full_attn != 0 { c.qsaCalls += 1 } else { c.gdnCalls += 1 }
                    return 1  // Fallback to GPU NAX GEMM
                },
                user: Unmanaged.passUnretained(counter).toOpaque()
            )
            let smallToks = Self.makeTokens(16, vocab: cfg.vocabSize, seed: 9300)
            let smallPLE = Self.makePLE(16, seed: 9400)
            var pArgs = Q4PrefillArgs()
            pArgs.T = 16
            pArgs.start_pos = 512
            let hrc = smallToks.withUnsafeBufferPointer { tb in
                smallPLE.withUnsafeBufferPointer { pb in
                    withUnsafePointer(to: &hook) { hp in
                        pArgs.token_ids = tb.baseAddress
                        pArgs.ple_emb_cpu = UnsafeRawPointer(pb.baseAddress!)
                        pArgs.ane_attn_hook = hp
                        return q4_engine_prefill_chunk(model.metal.engine, cache.descriptor, &pArgs)
                    }
                }
            }
            #expect(hrc == 0)
            #expect(counter.calls == 2)
            #expect(counter.gdnCalls == 1)
            #expect(counter.qsaCalls == 1)

            // Verify release drops workspace to 0 and subsequent prefill still works
            q4_engine_prefill_release_workspace(model.metal.engine)
            #expect(q4_engine_prefill_workspace_bytes(model.metal.engine) == 0)

            let post = try Self.runBatchedPrefill(
                model: model, cache: cache, tokens: Self.makeTokens(8, vocab: cfg.vocabSize, seed: 9500),
                pleData: Self.makePLE(8, seed: 9600), startPos: 528, chunkCap: 64)
            #expect(post.allSatisfy { $0.isFinite })
            q4_engine_prefill_release_workspace(model.metal.engine)
            #expect(q4_engine_prefill_workspace_bytes(model.metal.engine) == 0)
        }

        // 2. Measure split T_chunk = 256 workspace footprint & release
        do {
            var cfg = FixtureConfig()
            cfg.numLayers = 2
            cfg.fullAttnLayers = [1]
            cfg.pleLayerIndices = []
            cfg.moeMode = .split(hotCount: 16, poolSlots: 0)
            let model = try SyntheticModel(config: cfg)
            let cache = try SyntheticCache(model: model, capacity: 320, bits: 4)
            let tokens = Self.makeTokens(256, vocab: cfg.vocabSize, seed: 9700)
            _ = try Self.runBatchedPrefill(
                model: model, cache: cache, tokens: tokens, pleData: nil,
                startPos: 0, chunkCap: 256, computeLastLogits: false)
            let splitBytes = q4_engine_prefill_workspace_bytes(model.metal.engine)
            print("[workspace] split T=256 bytes=\(splitBytes) (\(String(format: "%.2f", Double(splitBytes) / 1_048_576.0)) MiB)")
            #expect(splitBytes > 0)
            #expect(splitBytes < 100 * 1_048_576)
            q4_engine_prefill_release_workspace(model.metal.engine)
            #expect(q4_engine_prefill_workspace_bytes(model.metal.engine) == 0)
        }
    }
}
