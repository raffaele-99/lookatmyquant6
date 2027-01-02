import AnvilCore
import CAnvilMetalCore
import CAnvilQwen4
import Darwin
import Foundation
import Metal
import Testing

@testable import AnvilEngine

/// Live Apple Silicon ANE + Metal 4 verification suite for Rank 7: Qwen4 ANE Causal 2-Chunk Prefill.
@Suite(.serialized)
struct Qwen4ANETests {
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
            var sum: Float = -3.0
            for _ in 0..<6 { sum += Float(nextU64() >> 40) / 16_777_216.0 }
            return sum * scale
        }
    }

    private struct FixtureConfig {
        var numLayers: Int = 4
        var fullAttnLayers: Set<Int> = [3]
        var pleLayerIndices: Set<Int> = [1]
        var vocabSize: Int = 512
        var indexerBudget: Int = 512
        var indexerGroupSize: Int = 4
        var seed: UInt64 = 0x2027_0701
    }

    private final class SyntheticModel {
        let metal: Qwen4Metal
        let config: FixtureConfig
        private var allocations: [ManagedMetalBuffer] = []
        private var cStrings: [UnsafeMutablePointer<CChar>] = []
        private(set) var layerDescs: [Q4LayerDesc] = []
        private(set) var finalMixer = Q4HCDesc()
        private(set) var lmHead = Q4LMHeadDesc()

        init(config: FixtureConfig) throws {
            self.config = config
            metal = try Qwen4Metal(archivePath: nil)
            try Qwen4DenseStage.compile(engine: metal.engine)
            var rng = PRNG(seed: config.seed)

            let embedDense = try makeBF16(count: config.vocabSize * 2048, scale: 0.25, rng: &rng)
            let embedRows = try store((0..<config.vocabSize).map { Int32(($0 * 17 + 3) % config.vocabSize) })
            let sharedExperts = try buildSharedF456Experts(rng: &rng)
            finalMixer = try makeHC(useCombine: false, bits: 8, rng: &rng)
            lmHead = try makeLMHead(vocabSize: config.vocabSize, rng: &rng)

            for li in 0..<config.numLayers {
                let layer = try makeLayer(
                    index: li,
                    isFull: config.fullAttnLayers.contains(li),
                    hasPLE: config.pleLayerIndices.contains(li),
                    sharedExperts: sharedExperts,
                    rng: &rng
                )
                layerDescs.append(layer)
            }

            var modelDesc = Q4ModelDesc()
            modelDesc.n_layers = UInt32(config.numLayers)
            modelDesc.indexer_budget = UInt32(config.indexerBudget)
            modelDesc.indexer_gs = UInt32(config.indexerGroupSize)
            modelDesc.has_gpu_embed = 1
            modelDesc.has_gpu_rows = 1
            modelDesc.is_split = 0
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
            hc.dn = try makeLinear(rows: useCombine ? 260 : 256, cols: 8192, bits: bits, scale: 0.015, rng: &rng)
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
            var luts: [LamqPtrView] = Array(repeating: LamqPtrView(), count: 7)
            var guCodes = LamqPtrView()
            var guScales = LamqPtrView()
            var dnCodes = LamqPtrView()
            var dnScales = LamqPtrView()
            var perFmtGuCodeOff: [Int: [UInt32]] = [:]
            var perFmtGuScaleOff: [Int: [UInt32]] = [:]
            var perFmtDnCodeOff: [Int: [UInt32]] = [:]
            var perFmtDnScaleOff: [Int: [UInt32]] = [:]
        }

        private func buildSharedF456Experts(rng: inout PRNG) throws -> SharedExperts {
            var se = SharedExperts()
            let fids = [4, 5, 6]
            let qbits = [4: 8, 5: 12, 6: 16]
            for fid in fids {
                var lut = [Float16](repeating: 0, count: 4096)
                for i in 0..<4096 { lut[i] = Float16(rng.normal(scale: 0.35)) }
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

            var totalGuWords = 0
            var totalGuScales = 0
            var totalDnWords = 0
            var totalDnScales = 0
            for fid in fids {
                let qb = qbits[fid]!
                let guW = 1024 * (2048 * qb / 128)
                let dnW = 2048 * (512 * qb / 128)
                var guCO: [UInt32] = []
                var guSO: [UInt32] = []
                var dnCO: [UInt32] = []
                var dnSO: [UInt32] = []
                for _ in 0..<3 {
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
            return se
        }

        private func makeLayer(
            index: Int, isFull: Bool, hasPLE: Bool, sharedExperts: SharedExperts, rng: inout PRNG
        ) throws -> Q4LayerDesc {
            var layer = Q4LayerDesc()
            layer.layer_idx = Int32(index)
            layer.is_full_attn = isFull ? 1 : 0
            layer.has_ple = hasPLE ? 1 : 0
            layer.gdn_gate_sigmoid = 0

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
                // Production-sized QSA attention input projections: q_proj [8192, 2048] + kv_idx [1664, 2048]
                layer.qsa_q_proj = try makeLinear(rows: 8192, cols: 2048, bits: 5, scale: 0.02, rng: &rng)
                layer.qsa_o_proj = try makeLinear(rows: 2048, cols: 4096, bits: 6, scale: 0.02, rng: &rng)
                layer.qsa_kv_idx_w = try makeBF16(count: 1664 * 2048, scale: 0.02, rng: &rng)
                layer.qsa_q_norm = try makeBF16(count: 256, scale: 0.05, rng: &rng)
                layer.qsa_k_norm = try makeBF16(count: 256, scale: 0.05, rng: &rng)
                layer.qsa_idx_q_norm = try makeBF16(count: 128, scale: 0.05, rng: &rng)
                layer.qsa_idx_k_norm = try makeBF16(count: 128, scale: 0.05, rng: &rng)
            } else {
                // Production-sized GDN attention input projection: qkvz [12288, 2048] across Q5/Q8/Q6
                let qkvzBits = [5, 8, 6][index % 3]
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

            layer.sh_gu = try makeLinear(rows: 1024, cols: 2048, bits: 5, scale: 0.02, rng: &rng)
            layer.sh_dn = try makeLinear(rows: 2048, cols: 512, bits: 6, scale: 0.02, rng: &rng)
            layer.sh_gate_w = try makeBF16(count: 2048, scale: 0.04, rng: &rng)
            var routerF32 = [Float](repeating: 0, count: 256 * 2048)
            for e in 0..<256 {
                let boost: Float = (e < 6) ? 0.025 : 0.0
                for k in 0..<2048 { routerF32[e * 2048 + k] = rng.normal(scale: 0.03) + (k == 0 ? boost : 0) }
            }
            layer.router_w = try store(routerF32.map(\.q4BF16))
            layer.router_w_bf16 = 1

            var guSigns = [Float](repeating: 1, count: 2048)
            for i in 0..<2048 { guSigns[i] = (rng.nextU64() & 1) == 0 ? 1.0 : -1.0 }
            layer.gu_s_in = try store(guSigns)

            let fids = [4, 5, 6]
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
                guCO[e] = sharedExperts.perFmtGuCodeOff[gf]![e % 3]
                guSO[e] = sharedExperts.perFmtGuScaleOff[gf]![e % 3]
                dnCO[e] = sharedExperts.perFmtDnCodeOff[df]![e % 3]
                dnSO[e] = sharedExperts.perFmtDnScaleOff[df]![e % 3]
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
                s.sg_t1 = 4
                s.sg_grp = 4
                s.ntg_t1 = 128
                s.ntg_grp = 128
                s.plan_cap = 64
                s.f456_mask = 0b111
                return s
            }
            layer.gu_side = try buildSide(gateUp: true, fidArr: guFids, co: guCO, so: guSO)
            layer.dn_side = try buildSide(gateUp: false, fidArr: dnFids, co: dnCO, so: dnSO)
            return layer
        }
    }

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

    // MARK: - Comparison Helpers

    private static func bf16ToFloat(_ v: UInt16) -> Float { Float(bitPattern: UInt32(v) << 16) }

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

    private static func cosineSimF32(_ a: UnsafeRawPointer, _ b: UnsafeRawPointer, count: Int) -> Double {
        let pa = a.assumingMemoryBound(to: Float.self)
        let pb = b.assumingMemoryBound(to: Float.self)
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<count {
            let x = Double(pa[i]), y = Double(pb[i])
            dot += x * y; na += x * x; nb += y * y
        }
        return dot / max(1e-12, sqrt(na * nb))
    }

    private static func cosineSimBF16(_ a: UnsafeRawPointer, _ b: UnsafeRawPointer, count: Int) -> Double {
        let pa = a.assumingMemoryBound(to: UInt16.self)
        let pb = b.assumingMemoryBound(to: UInt16.self)
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<count {
            let x = Double(bf16ToFloat(pa[i])), y = Double(bf16ToFloat(pb[i]))
            dot += x * y; na += x * x; nb += y * y
        }
        return dot / max(1e-12, sqrt(na * nb))
    }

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

    private static func dequantKVPlane(
        bits: Int, validPos: Int, cap: Int,
        cache: ManagedMetalBuffer, scale: ManagedMetalBuffer?, bias: ManagedMetalBuffer?
    ) -> [Float] {
        var out = [Float](repeating: 0, count: 2 * validPos * 256)
        if bits == 0 {
            let p = cache.pointer.assumingMemoryBound(to: UInt16.self)
            var dst = 0
            for h in 0..<2 {
                for pos in 0..<validPos {
                    let base = (h * cap + pos) * 256
                    for d in 0..<256 { out[dst] = bf16ToFloat(p[base + d]); dst += 1 }
                }
            }
            return out
        }
        let pC = cache.pointer.assumingMemoryBound(to: UInt8.self)
        let pS = scale!.pointer.assumingMemoryBound(to: UInt16.self)
        let pB = bias!.pointer.assumingMemoryBound(to: UInt16.self)
        let rowBytes = bits * 32
        var dst = 0
        for h in 0..<2 {
            for pos in 0..<validPos {
                let row = h * cap + pos
                let cOff = row * rowBytes
                let sbOff = row * 8
                for g in 0..<8 {
                    let sc = bf16ToFloat(pS[sbOff + g])
                    let bi = bf16ToFloat(pB[sbOff + g])
                    for i in 0..<32 {
                        let d = g * 32 + i
                        let q: Float = bits == 8
                            ? Float(pC[cOff + d])
                            : Float((pC[cOff + (d >> 1)] >> ((d & 1) * 4)) & 0xF)
                        out[dst] = q * sc + bi
                        dst += 1
                    }
                }
            }
        }
        return out
    }

    private static func argmax(_ vals: [Float]) -> Int {
        var best = 0
        for i in 1..<vals.count where vals[i] > vals[best] { best = i }
        return best
    }

    private static func createANEContext(engine: OpaquePointer, cacheDir: URL) throws -> OpaquePointer {
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        var err = [CChar](repeating: 0, count: 8192)
        let cap = err.count
        let ane = cacheDir.path.withCString { path -> OpaquePointer? in
            var cfg = Q4AneConfig(watchdog_ms: 2000, fault_mode: 0, cache_dir: path)
            return q4_ane_create(engine, &cfg, &err, cap)
        }
        guard let ane else {
            let detail = String(decoding: err.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("q4_ane_create failed: \(detail)")
        }
        return ane
    }

    private static func runGPUBatched(
        model: SyntheticModel, cache: SyntheticCache, tokens: [Int32], pleData: [UInt16],
        startPos: Int, chunkCap: Int = 512,
        wideOut: ManagedMetalBuffer? = nil, finalOut: ManagedMetalBuffer? = nil,
        auxMask: UInt64 = 0, auxFinal: UInt32 = 0, auxSlots: Int = 0, auxOut: ManagedMetalBuffer? = nil
    ) throws -> [Float] {
        var logits = [Float](repeating: 0, count: model.config.vocabSize)
        var off = 0
        while off < tokens.count {
            let chunk = min(chunkCap, tokens.count - off)
            let isLast = (off + chunk == tokens.count)
            var args = Q4PrefillArgs()
            args.T = UInt32(chunk)
            args.start_pos = UInt32(startPos + off)
            args.compute_last_logits = isLast ? 1 : 0
            if let wideOut {
                args.wide_h_out = LamqPtrView(
                    ptr: wideOut.view.ptr + UInt64(off * 8192 * 2), nbytes: UInt64(chunk * 8192 * 2))
            }
            if let finalOut {
                args.final_h_out = LamqPtrView(
                    ptr: finalOut.view.ptr + UInt64(off * 2048 * 2), nbytes: UInt64(chunk * 2048 * 2))
            }
            if let auxOut, auxSlots > 0 {
                let rowBytes = auxSlots * 2048 * 2
                args.aux_capture_mask = auxMask
                args.aux_capture_final = auxFinal
                args.aux_out = LamqPtrView(
                    ptr: auxOut.view.ptr + UInt64(off * rowBytes), nbytes: UInt64(chunk * rowBytes))
            }
            let rc: Int32 = tokens.withUnsafeBufferPointer { tb in
                pleData.withUnsafeBufferPointer { pb in
                    args.token_ids = tb.baseAddress! + off
                    args.ple_emb_cpu = UnsafeRawPointer(pb.baseAddress! + off * 2048)
                    return q4_engine_prefill_chunk(model.metal.engine, cache.descriptor, &args)
                }
            }
            guard rc == 0 else { throw AnvilEngineError.internalError("GPU prefill failed (\(rc))") }
            if isLast {
                let ptr = try #require(q4_engine_io_logits_ptr(model.metal.engine)).assumingMemoryBound(to: Float.self)
                for i in 0..<model.config.vocabSize { logits[i] = ptr[i] }
            }
            off += chunk
        }
        return logits
    }

    private static func runANE2x(
        model: SyntheticModel, ane: OpaquePointer, cache: SyntheticCache, tokens: [Int32], pleData: [UInt16],
        startPos: Int, useAsyncPLE: Bool = false,
        wideOut: ManagedMetalBuffer? = nil, finalOut: ManagedMetalBuffer? = nil,
        auxMask: UInt64 = 0, auxFinal: UInt32 = 0, auxSlots: Int = 0, auxOut: ManagedMetalBuffer? = nil
    ) throws -> [Float] {
        var args = Q4PrefillArgs()
        args.T = UInt32(tokens.count)
        args.start_pos = UInt32(startPos)
        args.compute_last_logits = 1
        if let wideOut { args.wide_h_out = wideOut.view }
        if let finalOut { args.final_h_out = finalOut.view }
        if let auxOut, auxSlots > 0 {
            args.aux_capture_mask = auxMask
            args.aux_capture_final = auxFinal
            args.aux_out = auxOut.view
        }

        final class PLEBox {
            let data: [UInt16]
            init(_ d: [UInt16]) { data = d }
        }
        let pleBox: PLEBox? = useAsyncPLE ? PLEBox(pleData) : nil

        let rc: Int32 = tokens.withUnsafeBufferPointer { tb in
            args.token_ids = tb.baseAddress
            if let pleBox {
                args.ple_fill_user = Unmanaged.passUnretained(pleBox).toOpaque()
                args.ple_fill_cb = { user, dst in
                    guard let user, let dst else { return -1 }
                    let box = Unmanaged<PLEBox>.fromOpaque(user).takeUnretainedValue()
                    box.data.withUnsafeBytes { bytes in
                        if let base = bytes.baseAddress { dst.copyMemory(from: base, byteCount: bytes.count) }
                    }
                    return 0
                }
                return withExtendedLifetime(pleBox) {
                    q4_engine_prefill_chunk_ane_2x(model.metal.engine, ane, cache.descriptor, &args)
                }
            }
            return pleData.withUnsafeBufferPointer { pb in
                args.ple_emb_cpu = UnsafeRawPointer(pb.baseAddress)
                return q4_engine_prefill_chunk_ane_2x(model.metal.engine, ane, cache.descriptor, &args)
            }
        }
        guard rc == 0 else { throw AnvilEngineError.internalError("q4_engine_prefill_chunk_ane_2x failed (\(rc))") }
        let ptr = try #require(q4_engine_io_logits_ptr(model.metal.engine)).assumingMemoryBound(to: Float.self)
        return (0..<model.config.vocabSize).map { ptr[$0] }
    }

    // MARK: - Tests

    @Test
    func aneHardwareProbeAndProgramCompile() throws {
        var info = Q4AneHardwareInfo()
        #expect(q4_ane_probe_hardware(&info) == 0)
        let arch = withUnsafeBytes(of: info.arch_type) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        print("[Qwen4ANE] Probe: available=\(info.available) has_ane=\(info.has_ane) num_anes=\(info.num_anes) cores=\(info.num_ane_cores) arch=\(arch)")
        #expect(info.available == 1)
        #expect(info.has_ane == 1)
        #expect(info.num_anes >= 1)
        #expect(info.num_ane_cores >= 16)

        let model = try SyntheticModel(config: FixtureConfig())
        let cacheDir = FileManager.default.temporaryDirectory
            .appending(path: "anvil-q4ane-test-cache", directoryHint: .isDirectory)
        let ane = try Self.createANEContext(engine: model.metal.engine, cacheDir: cacheDir)
        defer {
            q4_engine_prefill_release_workspace(model.metal.engine)
            q4_ane_destroy(ane)
        }

        var stats = Q4AneStats()
        #expect(q4_ane_get_stats(ane, &stats) == 0)
        #expect(stats.retired == 0)
        #expect(stats.n_layers == 4)
        #expect(stats.n_gdn_layers == 3)
        #expect(stats.n_qsa_layers == 1)
        #expect(stats.weight_bank_bytes > 0)
        #expect(stats.io_surface_bytes > 0)
        #expect(q4_ane_memory_bytes(ane) == stats.weight_bank_bytes + stats.io_surface_bytes)

        // Dispatch a live T=512 (2x256) run on the M6 ANE.
        var rng = PRNG(seed: 0x1111)
        let tokens = (0..<512).map { Int32($0 % model.config.vocabSize) }
        let pleData = (0..<(512 * 2048)).map { _ in rng.normal(scale: 0.2).q4BF16 }
        let cache = try SyntheticCache(model: model, capacity: 576, bits: 4)
        let logits = try Self.runANE2x(
            model: model, ane: ane, cache: cache, tokens: tokens, pleData: pleData, startPos: 0, useAsyncPLE: true)
        #expect(logits.allSatisfy { $0.isFinite })

        #expect(q4_ane_get_stats(ane, &stats) == 0)
        print(
            String(
                format: "[Qwen4ANE] Compile=%.1fms Load=%.1fms WeightBuild=%.2fms Total=%.2fms ANE=%.2fms GPU=%.2fms Dispatches=%llu BankMiB=%.1f IOMiB=%.1f",
                stats.compile_ms, stats.load_ms, stats.weight_build_ms,
                stats.last_total_ms, stats.last_ane_ms, stats.last_gpu_ms,
                stats.dispatches_served,
                Double(stats.weight_bank_bytes) / (1024.0 * 1024.0),
                Double(stats.io_surface_bytes) / (1024.0 * 1024.0)
            )
        )
        #expect(stats.dispatches_served == UInt64(model.config.numLayers * 2))
        #expect(stats.fallback_count == 0)
        #expect(stats.retired == 0)
    }

    @Test
    func aneCausalTwoChunkParityAgainstGPU() throws {
        let model = try SyntheticModel(config: FixtureConfig(seed: 0x55AA_1234))
        let cacheDir = FileManager.default.temporaryDirectory
            .appending(path: "anvil-q4ane-test-cache", directoryHint: .isDirectory)
        let ane = try Self.createANEContext(engine: model.metal.engine, cacheDir: cacheDir)
        defer {
            q4_engine_prefill_release_workspace(model.metal.engine)
            q4_ane_destroy(ane)
        }

        // Capture layers 0, 2, 3 + final into DFlash-2 aux buffer (4 slots) alongside MTP wide_h & final_h.
        let auxMask: UInt64 = (1 << 0) | (1 << 2) | (1 << 3)
        let auxFinal: UInt32 = 1
        let auxSlots = 4

        struct CaseSpec {
            let label: String
            let prefixLen: Int
            let chunkLen: Int
            let asyncPLE: Bool
        }
        let cases = [
            CaseSpec(label: "T=512(2x256)@pos=0", prefixLen: 0, chunkLen: 512, asyncPLE: false),
            CaseSpec(label: "T=512(2x256)@pos=19", prefixLen: 19, chunkLen: 512, asyncPLE: true),
            CaseSpec(label: "T=1024(2x512)@pos=0", prefixLen: 0, chunkLen: 1024, asyncPLE: true),
        ]

        var expectedDispatches: UInt64 = 0
        for tc in cases {
            var rng = PRNG(seed: 0xCAFE ^ UInt64(tc.prefixLen * 31 + tc.chunkLen))
            let totalLen = tc.prefixLen + tc.chunkLen
            let allTokens = (0..<totalLen).map { _ in Int32(rng.nextU64() % UInt64(model.config.vocabSize)) }
            let allPLE = (0..<(totalLen * 2048)).map { _ in rng.normal(scale: 0.2).q4BF16 }

            let gpuCache = try SyntheticCache(model: model, capacity: totalLen + 64, bits: 4)
            let aneCache = try SyntheticCache(model: model, capacity: totalLen + 64, bits: 4)

            if tc.prefixLen > 0 {
                // Prime identical prefix with T <= 16 reference decode loop!
                let pfxTokens = Array(allTokens[0..<tc.prefixLen])
                let pfxPLE = Array(allPLE[0..<(tc.prefixLen * 2048)])
                var off = 0
                while off < tc.prefixLen {
                    let step = min(8, tc.prefixLen - off)
                    var fwd = Q4ForwardArgs()
                    fwd.T = UInt32(step)
                    fwd.start_pos = UInt32(off)
                    withUnsafeMutableBytes(of: &fwd.token_ids) { bytes in
                        let dst = bytes.bindMemory(to: Int32.self)
                        for i in 0..<step { dst[i] = pfxTokens[off + i] }
                    }
                    let rc = pfxPLE.withUnsafeBufferPointer { pb in
                        fwd.ple_emb_cpu = UnsafeRawPointer(pb.baseAddress! + off * 2048)
                        return q4_engine_forward(model.metal.engine, gpuCache.descriptor, &fwd)
                    }
                    #expect(rc == 0)
                    off += step
                }
                aneCache.copyState(from: gpuCache)
            }

            let chunkTokens = Array(allTokens[tc.prefixLen..<totalLen])
            let chunkPLE = Array(allPLE[(tc.prefixLen * 2048)..<(totalLen * 2048)])
            let rt = model.metal.runtime

            let gpuWide = try rt.allocate(byteCount: tc.chunkLen * 8192 * 2, dynamic: true)
            let aneWide = try rt.allocate(byteCount: tc.chunkLen * 8192 * 2, dynamic: true)
            let gpuFin = try rt.allocate(byteCount: tc.chunkLen * 2048 * 2, dynamic: true)
            let aneFin = try rt.allocate(byteCount: tc.chunkLen * 2048 * 2, dynamic: true)
            let gpuAux = try rt.allocate(byteCount: tc.chunkLen * auxSlots * 2048 * 2, dynamic: true)
            let aneAux = try rt.allocate(byteCount: tc.chunkLen * auxSlots * 2048 * 2, dynamic: true)

            let gpuLogits = try Self.runGPUBatched(
                model: model, cache: gpuCache, tokens: chunkTokens, pleData: chunkPLE,
                startPos: tc.prefixLen,
                wideOut: gpuWide, finalOut: gpuFin,
                auxMask: auxMask, auxFinal: auxFinal, auxSlots: auxSlots, auxOut: gpuAux
            )
            let aneLogits = try Self.runANE2x(
                model: model, ane: ane, cache: aneCache, tokens: chunkTokens, pleData: chunkPLE,
                startPos: tc.prefixLen, useAsyncPLE: tc.asyncPLE,
                wideOut: aneWide, finalOut: aneFin,
                auxMask: auxMask, auxFinal: auxFinal, auxSlots: auxSlots, auxOut: aneAux
            )

            expectedDispatches += UInt64(model.config.numLayers * 2)
            var stats = Q4AneStats()
            #expect(q4_ane_get_stats(ane, &stats) == 0)
            #expect(stats.dispatches_served == expectedDispatches)
            #expect(stats.fallback_count == 0)
            #expect(stats.retired == 0)

            let logitCos = Self.cosineSim(gpuLogits, aneLogits)
            let logitMaxDiff = zip(gpuLogits, aneLogits).map { abs($0 - $1) }.max() ?? 0
            let gpuTop1 = Self.argmax(gpuLogits)
            let aneTop1 = Self.argmax(aneLogits)
            let wideCos = Self.cosineSimBF16(gpuWide.pointer, aneWide.pointer, count: tc.chunkLen * 8192)
            let finCos = Self.cosineSimBF16(gpuFin.pointer, aneFin.pointer, count: tc.chunkLen * 2048)
            let auxCos = Self.cosineSimBF16(gpuAux.pointer, aneAux.pointer, count: tc.chunkLen * auxSlots * 2048)

            var minGdnRecCos = 1.0
            var minPleCos = 1.0
            var minQsaKCos = 1.0
            var minQsaVCos = 1.0
            for li in 0..<model.config.numLayers {
                if let g = gpuCache.gdnRec[li], let a = aneCache.gdnRec[li] {
                    minGdnRecCos = min(minGdnRecCos, Self.cosineSimF32(g.pointer, a.pointer, count: 32 * 128 * 128))
                }
                if let g = gpuCache.pleConv[li], let a = aneCache.pleConv[li] {
                    minPleCos = min(minPleCos, Self.cosineSimBF16(g.pointer, a.pointer, count: 9 * 8192))
                }
                if let gk = gpuCache.kCache[li], let ak = aneCache.kCache[li] {
                    let gK = Self.dequantKVPlane(bits: 4, validPos: totalLen, cap: gpuCache.capacity, cache: gk, scale: gpuCache.kScale[li], bias: gpuCache.kBias[li])
                    let aK = Self.dequantKVPlane(bits: 4, validPos: totalLen, cap: aneCache.capacity, cache: ak, scale: aneCache.kScale[li], bias: aneCache.kBias[li])
                    minQsaKCos = min(minQsaKCos, Self.cosineSim(gK, aK))
                }
                if let gv = gpuCache.vCache[li], let av = aneCache.vCache[li] {
                    let gV = Self.dequantKVPlane(bits: 4, validPos: totalLen, cap: gpuCache.capacity, cache: gv, scale: gpuCache.vScale[li], bias: gpuCache.vBias[li])
                    let aV = Self.dequantKVPlane(bits: 4, validPos: totalLen, cap: aneCache.capacity, cache: av, scale: aneCache.vScale[li], bias: aneCache.vBias[li])
                    minQsaVCos = min(minQsaVCos, Self.cosineSim(gV, aV))
                }
            }

            print(
                String(
                    format: "[Qwen4ANE Parity %@] logitCos=%.6f logitMaxDiff=%.5f top1=%d/%d wideCos=%.6f finCos=%.6f auxCos=%.6f gdnRecCos=%.6f pleCos=%.6f qsaKCos=%.6f qsaVCos=%.6f total=%.2fms ane=%.2fms gpu=%.2fms",
                    tc.label, logitCos, logitMaxDiff, gpuTop1, aneTop1,
                    wideCos, finCos, auxCos, minGdnRecCos, minPleCos, minQsaKCos, minQsaVCos,
                    stats.last_total_ms, stats.last_ane_ms, stats.last_gpu_ms
                )
            )
            #expect(gpuTop1 == aneTop1)
            #expect(logitCos > 0.999)
            #expect(wideCos > 0.999)
            #expect(finCos > 0.999)
            #expect(auxCos > 0.999)
            #expect(minGdnRecCos > 0.998)
            #expect(minPleCos > 0.999)
            #expect(minQsaKCos > 0.998)
            #expect(minQsaVCos > 0.998)
        }

        // Verify workspace release frees all transient buffers (ws + ane2x).
        #expect(q4_engine_prefill_workspace_bytes(model.metal.engine) > 0)
        q4_engine_prefill_release_workspace(model.metal.engine)
        #expect(q4_engine_prefill_workspace_bytes(model.metal.engine) == 0)
    }

    @Test
    func aneWatchdogFaultFallbackToGPU() throws {
        let model = try SyntheticModel(config: FixtureConfig(seed: 0xDEAD_BEEF))
        let cacheDir = FileManager.default.temporaryDirectory
            .appending(path: "anvil-q4ane-test-cache", directoryHint: .isDirectory)
        let ane = try Self.createANEContext(engine: model.metal.engine, cacheDir: cacheDir)
        defer {
            q4_engine_prefill_release_workspace(model.metal.engine)
            q4_ane_destroy(ane)
        }

        var rng = PRNG(seed: 0x9999)
        let T = 512
        let tokens = (0..<T).map { _ in Int32(rng.nextU64() % UInt64(model.config.vocabSize)) }
        let pleData = (0..<(T * 2048)).map { _ in rng.normal(scale: 0.2).q4BF16 }
        let auxMask: UInt64 = (1 << 0) | (1 << 2)
        let auxSlots = 3
        let rt = model.metal.runtime

        // Reference pure GPU pass at 2x256 chunks (matching the exact 2-chunk schedule!)
        let refCache = try SyntheticCache(model: model, capacity: T + 64, bits: 4)
        let refWide = try rt.allocate(byteCount: T * 8192 * 2, dynamic: true)
        let refAux = try rt.allocate(byteCount: T * auxSlots * 2048 * 2, dynamic: true)
        let refLogits = try Self.runGPUBatched(
            model: model, cache: refCache, tokens: tokens, pleData: pleData,
            startPos: 0, chunkCap: 256,
            wideOut: refWide, auxMask: auxMask, auxFinal: 1, auxSlots: auxSlots, auxOut: refAux
        )

        // Exercise all 3 injected fault modes: 1=timeout, 2=eval failure, 3=non-finite output.
        for mode: UInt32 in [1, 2, 3] {
            q4_ane_reset_breaker(ane)
            q4_ane_set_fault_mode(ane, mode, 50)

            let cache = try SyntheticCache(model: model, capacity: T + 64, bits: 4)
            let wide = try rt.allocate(byteCount: T * 8192 * 2, dynamic: true)
            let aux = try rt.allocate(byteCount: T * auxSlots * 2048 * 2, dynamic: true)
            let logits = try Self.runANE2x(
                model: model, ane: ane, cache: cache, tokens: tokens, pleData: pleData,
                startPos: 0, wideOut: wide, auxMask: auxMask, auxFinal: 1, auxSlots: auxSlots, auxOut: aux
            )

            var stats = Q4AneStats()
            #expect(q4_ane_get_stats(ane, &stats) == 0)
            #expect(stats.retired == 1)
            #expect(stats.fallback_count >= 1)
            if mode == 1 { #expect(stats.watchdog_trips >= 1) }
            if mode == 3 { #expect(stats.nonfinite_trips >= 1) }

            let logitDiff = zip(refLogits, logits).map { abs($0 - $1) }.max() ?? 999
            let wideDiff = Self.maxAbsDiffBF16(refWide.pointer, wide.pointer, count: T * 8192)
            let auxDiff = Self.maxAbsDiffBF16(refAux.pointer, aux.pointer, count: T * auxSlots * 2048)
            var gdnDiff: Float = 0
            var pleDiff: Float = 0
            for li in 0..<model.config.numLayers {
                if let r = refCache.gdnRec[li], let c = cache.gdnRec[li] {
                    gdnDiff = max(gdnDiff, Self.maxAbsDiffF32(r.pointer, c.pointer, count: 32 * 128 * 128))
                }
                if let r = refCache.pleConv[li], let c = cache.pleConv[li] {
                    pleDiff = max(pleDiff, Self.maxAbsDiffBF16(r.pointer, c.pointer, count: 9 * 8192))
                }
            }
            print(
                String(
                    format: "[Qwen4ANE Fault mode=%u] retired=%u fallback=%llu watchdog=%llu nonfinite=%llu logitDiff=%.6f wideDiff=%.6f auxDiff=%.6f gdnDiff=%.6f pleDiff=%.6f",
                    mode, stats.retired, stats.fallback_count, stats.watchdog_trips, stats.nonfinite_trips,
                    logitDiff, wideDiff, auxDiff, gdnDiff, pleDiff
                )
            )
            // Fallback must match pure GPU bit-exactly (0.000000 diff, zero cache corruption)!
            #expect(logitDiff < 1e-4)
            #expect(wideDiff < 1e-4)
            #expect(auxDiff < 1e-4)
            #expect(gdnDiff < 1e-4)
            #expect(pleDiff < 1e-4)
        }

        // Verify breaker reset restores healthy live ANE execution!
        q4_ane_set_fault_mode(ane, 0, 2000)
        q4_ane_reset_breaker(ane)
        var beforeStats = Q4AneStats()
        #expect(q4_ane_get_stats(ane, &beforeStats) == 0)
        #expect(beforeStats.retired == 0)

        let recoveryCache = try SyntheticCache(model: model, capacity: T + 64, bits: 4)
        let recoveryLogits = try Self.runANE2x(
            model: model, ane: ane, cache: recoveryCache, tokens: tokens, pleData: pleData, startPos: 0)
        var afterStats = Q4AneStats()
        #expect(q4_ane_get_stats(ane, &afterStats) == 0)
        #expect(afterStats.retired == 0)
        #expect(afterStats.dispatches_served == beforeStats.dispatches_served + UInt64(model.config.numLayers * 2))
        #expect(Self.cosineSim(refLogits, recoveryLogits) > 0.999)
    }

    @Test
    func aneModeOffSkipsInitialization() throws {
        let model = try SyntheticModel(config: FixtureConfig(seed: 0x0FF0))

        // mode == "off" never initializes ANE, leaves dispatchCount == nil and 0 bank bytes.
        let off = try Qwen4ANE(
            engine: model.metal.engine, runtime: model.metal.runtime, isSplit: false, mode: "off", hfHome: nil)
        #expect(try off.prepare(remaining: 2048) == nil)
        #expect(off.dispatchCount == nil)
        #expect(off.activeContext == nil)
        #expect(off.memoryBytes == 0)

        // mode == "auto" cleanly skips split checkpoints with 0 allocations.
        let autoSplit = try Qwen4ANE(
            engine: model.metal.engine, runtime: model.metal.runtime, isSplit: true, mode: "auto", hfHome: nil)
        #expect(try autoSplit.prepare(remaining: 2048) == nil)
        #expect(autoSplit.dispatchCount == nil)
        #expect(autoSplit.memoryBytes == 0)

        // mode == "on" rejects split checkpoints immediately with a clear error.
        #expect(throws: AnvilEngineError.self) {
            _ = try Qwen4ANE(
                engine: model.metal.engine, runtime: model.metal.runtime, isSplit: true, mode: "on", hfHome: nil)
        }

        // Invalid mode throws immediately.
        #expect(throws: AnvilEngineError.self) {
            _ = try Qwen4ANE(
                engine: model.metal.engine, runtime: model.metal.runtime, isSplit: false, mode: "bogus", hfHome: nil)
        }

        // mode == "on" skips short prompts (< 512) without allocating weight banks, then initializes at >= 512.
        let cacheRoot = FileManager.default.temporaryDirectory
            .appending(path: "anvil-q4ane-swift-hf", directoryHint: .isDirectory)
        let on = try Qwen4ANE(
            engine: model.metal.engine, runtime: model.metal.runtime, isSplit: false, mode: "on", hfHome: cacheRoot.path)
        defer { on.close() }
        #expect(try on.prepare(remaining: 256) == nil)
        #expect(on.dispatchCount == nil)
        #expect(on.memoryBytes == 0)
        #expect(try on.prepare(remaining: 512) != nil)
        #expect(on.dispatchCount == 0)
        #expect(on.memoryBytes > 0)
    }
}
