import AnvilCore
import CAnvilMetalCore
import CAnvilMistral5
import Darwin
import Foundation
import Metal
import Testing

@testable import AnvilEngine

/// End-to-end numerical parity and memory-discipline tests for native Metal 4 NAX batched prefill.
@Suite(.serialized)
struct Mistral5PrefillTests {

    // MARK: - Deterministic PRNG & Precision Helpers

    private struct SplitMix64 {
        var state: UInt64

        mutating func nextU64() -> UInt64 {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return z ^ (z >> 31)
        }

        mutating func nextU32() -> UInt32 { UInt32(truncatingIfNeeded: nextU64()) }

        mutating func nextFloat(_ lo: Float, _ hi: Float) -> Float {
            let u = Float(nextU64() >> 40) / 16_777_216.0
            return lo + (hi - lo) * u
        }
    }

    private static func floatToBF16(_ x: Float) -> UInt16 {
        let bits = x.bitPattern
        let lsb = (bits >> 16) & 1
        let rounded = bits &+ (0x7fff &+ lsb)
        return UInt16(truncatingIfNeeded: rounded >> 16)
    }

    private static func bf16ToFloat(_ h: UInt16) -> Float {
        Float(bitPattern: UInt32(h) << 16)
    }

    private static func floatToF16Bits(_ x: Float) -> UInt16 {
        Float16(x).bitPattern
    }

    /// Page-aligned owned host allocation with zero-copy `LamqPtrView`.
    private final class AlignedBuffer {
        let pointer: UnsafeMutableRawPointer
        let byteCount: Int

        init(byteCount: Int) {
            let aligned = max(16_384, (byteCount + 16_383) & ~16_383)
            pointer = UnsafeMutableRawPointer.allocate(byteCount: aligned, alignment: 16_384)
            memset(pointer, 0, aligned)
            self.byteCount = byteCount
        }

        deinit { pointer.deallocate() }

        var view: LamqPtrView {
            LamqPtrView(ptr: UInt64(UInt(bitPattern: pointer)), nbytes: UInt64(byteCount))
        }

        func bf16Values(count: Int) -> [Float] {
            let p = pointer.assumingMemoryBound(to: UInt16.self)
            return (0..<count).map { Mistral5PrefillTests.bf16ToFloat(p[$0]) }
        }

        func f32Values(count: Int) -> [Float] {
            let p = pointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: p, count: count))
        }

        func u8Values(count: Int) -> [UInt8] {
            let p = pointer.assumingMemoryBound(to: UInt8.self)
            return Array(UnsafeBufferPointer(start: p, count: count))
        }
    }

    // MARK: - Synthetic Multi-Block Mistral 5 Fixture

    /// Synthetic 3-block Mistral 5 model covering:
    /// - Block 0: GDP (fused 4-seed LM6 qkv_gate, BF16 decay_beta, Q8 wo) + Dense FFN (Q4 w1, Q6 w2)
    /// - Block 1: DSA (LM6 wq/wo, BF12 kv, BF16 idx_wk, Q6 idx_wq_b) + Arena-streamed MoE (BF12 gate, Q8 down/up, Q4 shared, all 7 expert rates)
    /// - Block 2: Unfused GDP (BF16/Q8/Q4/Q6) + Resident-bank MoE (Q8 gate, all 7 expert rates)
    /// - Shared-context 1-layer MTP drafter (LM6 mtp_linear, BF16 kv/idx_wk, rtr2 expert bank)
    private final class SyntheticMistral5 {
        static let dim = 3072
        static let streams = 3
        static let heads = 16
        static let headDim = 256
        static let linearHeads = 4
        static let indexHeads = 4
        static let indexDim = 128
        static let experts = 512
        static let topK = 10
        static let latent = 768
        static let expertHidden = 4096
        static let vocab = 256
        static let mtpExpertCount = 16

        let fp8KV: Bool
        let indexTopK: Int
        private var buffers: [AlignedBuffer] = []
        private var blocks: [M5TargetBlockDesc] = []
        private var targetDesc = M5TargetDesc()
        private var mtpDesc = M5MtpDesc()

        let tempFileURL: URL
        let expertFD: Int32
        let expertRates: [UInt8]
        let expertSizes: [UInt32]
        let expertFileOffs: [Int64]
        let recOffsets: [Int64]
        let expertFileBuf: AlignedBuffer

        let target: OpaquePointer
        let mtp: OpaquePointer

        struct CacheSet {
            let gdpWindows: [AlignedBuffer]
            let gdpStates: [AlignedBuffer]
            let dsaK: AlignedBuffer
            let dsaKS: AlignedBuffer
            let dsaV: AlignedBuffer
            let dsaVS: AlignedBuffer
            let dsaIK: AlignedBuffer
            let dsaIKS: AlignedBuffer
            let mtpK: AlignedBuffer
            let mtpKS: AlignedBuffer
            let mtpV: AlignedBuffer
            let mtpVS: AlignedBuffer
            let mtpIK: AlignedBuffer
            let mtpIKS: AlignedBuffer
            let cap: Int
            let fp8KV: Bool

            var gdpViews: [M5GdpCacheViews] {
                [
                    M5GdpCacheViews(window: gdpWindows[0].view, state: gdpStates[0].view),
                    M5GdpCacheViews(),
                    M5GdpCacheViews(window: gdpWindows[1].view, state: gdpStates[1].view),
                ]
            }

            var dsaViews: [M5DsaCacheViews] {
                let dsa = M5DsaCacheViews(
                    k: dsaK.view, k_scale: fp8KV ? dsaKS.view : LamqPtrView(),
                    v: dsaV.view, v_scale: fp8KV ? dsaVS.view : LamqPtrView(),
                    ik: dsaIK.view, ik_scale: dsaIKS.view, cap: UInt32(cap)
                )
                return [M5DsaCacheViews(), dsa, M5DsaCacheViews()]
            }

            var mtpView: M5DsaCacheViews {
                M5DsaCacheViews(
                    k: mtpK.view, k_scale: fp8KV ? mtpKS.view : LamqPtrView(),
                    v: mtpV.view, v_scale: fp8KV ? mtpVS.view : LamqPtrView(),
                    ik: mtpIK.view, ik_scale: mtpIKS.view, cap: UInt32(cap)
                )
            }
        }

        struct ArenaHandle {
            let ring: OpaquePointer
            let slab: AlignedBuffer
        }

        init(fp8KV: Bool, indexTopK: Int, seed: UInt64 = 0x51a7_c0de, noTieRouter: Bool = false) throws {
            self.fp8KV = fp8KV
            self.indexTopK = indexTopK
            var rng = SplitMix64(state: seed)

            var localBuffers: [AlignedBuffer] = []

            func alloc(_ bytes: Int) -> AlignedBuffer {
                let b = AlignedBuffer(byteCount: bytes)
                localBuffers.append(b)
                return b
            }

            func makeBF16Vec(_ count: Int, lo: Float, hi: Float) -> AlignedBuffer {
                let b = alloc(count * 2)
                let p = b.pointer.assumingMemoryBound(to: UInt16.self)
                for i in 0..<count { p[i] = Mistral5PrefillTests.floatToBF16(rng.nextFloat(lo, hi)) }
                return b
            }

            func makeF32Vec(_ count: Int, lo: Float, hi: Float) -> AlignedBuffer {
                let b = alloc(count * 4)
                let p = b.pointer.assumingMemoryBound(to: Float.self)
                for i in 0..<count { p[i] = rng.nextFloat(lo, hi) }
                return b
            }

            func makeReader() -> AlignedBuffer {
                let b = alloc(Self.streams * 2)
                let p = b.pointer.assumingMemoryBound(to: UInt16.self)
                p[0] = Mistral5PrefillTests.floatToBF16(0.5)
                p[1] = Mistral5PrefillTests.floatToBF16(0.3)
                p[2] = Mistral5PrefillTests.floatToBF16(0.2)
                return b
            }

            func makeWriter() -> (AlignedBuffer, AlignedBuffer) {
                let w = alloc(Self.streams * 4)
                let k = alloc(Self.streams * 4)
                let wp = w.pointer.assumingMemoryBound(to: Float.self)
                let kp = k.pointer.assumingMemoryBound(to: Float.self)
                wp[0] = 0.25; wp[1] = 0.15; wp[2] = 0.10
                kp[0] = 0.90; kp[1] = 0.92; kp[2] = 0.95
                return (w, k)
            }

            func makeBF16Lin(_ rows: Int, _ cols: Int, scale: Float? = nil) -> M5LinearDesc {
                let s = scale ?? (0.35 / sqrt(Float(cols)))
                let w = makeBF16Vec(rows * cols, lo: -s, hi: s)
                var lin = M5LinearDesc()
                lin.kind = Int32(M5_LIN_BF16.rawValue)
                lin.M = UInt32(rows)
                lin.K = UInt32(cols)
                lin.w0 = w.view
                return lin
            }

            func makeQuantLin(_ rows: Int, _ cols: Int, bits: Int) -> M5LinearDesc {
                precondition(cols.isMultiple(of: 64))
                let wpr = (cols / 32) * bits
                let gpr = cols / 64
                let wq = alloc(rows * wpr * 4)
                let wp = wq.pointer.assumingMemoryBound(to: UInt32.self)
                for i in 0..<(rows * wpr) { wp[i] = rng.nextU32() }
                let sc = alloc(rows * gpr * 2)
                let bi = alloc(rows * gpr * 2)
                let sp = sc.pointer.assumingMemoryBound(to: UInt16.self)
                let bp = bi.pointer.assumingMemoryBound(to: UInt16.self)
                let halfRange = Float((1 << (bits - 1))) - 0.5
                let targetScale = (0.30 / sqrt(Float(cols))) / max(1.0, halfRange)
                for i in 0..<(rows * gpr) {
                    let sv = rng.nextFloat(targetScale * 0.6, targetScale * 1.4)
                    sp[i] = Mistral5PrefillTests.floatToBF16(sv)
                    bp[i] = Mistral5PrefillTests.floatToBF16(-sv * halfRange)
                }
                var lin = M5LinearDesc()
                lin.kind = Int32(
                    (bits == 8 ? M5_LIN_Q8 : (bits == 6 ? M5_LIN_Q6 : M5_LIN_Q4)).rawValue)
                lin.M = UInt32(rows)
                lin.K = UInt32(cols)
                lin.w0 = wq.view
                lin.w1 = sc.view
                lin.w2 = bi.view
                return lin
            }

            func makeBF12Lin(_ rows: Int, _ cols: Int, eBase: UInt32 = 117) -> M5LinearDesc {
                precondition(cols.isMultiple(of: 8))
                let sm = alloc(rows * (cols / 4) * 4)
                let c4 = alloc(rows * (cols / 8) * 4)
                let smBytes = sm.pointer.assumingMemoryBound(to: UInt8.self)
                for i in 0..<(rows * cols) {
                    let sign: UInt8 = UInt8(rng.nextU32() & 1) << 7
                    let mant: UInt8 = UInt8(rng.nextU32() & 0x7F)
                    smBytes[i] = sign | mant
                }
                let c4Words = c4.pointer.assumingMemoryBound(to: UInt32.self)
                for i in 0..<(rows * (cols / 8)) {
                    var word: UInt32 = 0
                    for nib in 0..<8 {
                        // Mix small exponents (0..10) and zeros (15) so outputs stay well-conditioned.
                        let raw = rng.nextU32() % 16
                        let code: UInt32 = raw < 12 ? (raw % 9) : 15
                        word |= code << (nib * 4)
                    }
                    c4Words[i] = word
                }
                let escPerRow = 2
                let esc = alloc(rows * escPerRow * 4)
                let rowPtr = alloc((rows + 1) * 4)
                let ep = esc.pointer.assumingMemoryBound(to: UInt32.self)
                let rp = rowPtr.pointer.assumingMemoryBound(to: UInt32.self)
                for r in 0..<rows {
                    rp[r] = UInt32(r * escPerRow)
                    for ei in 0..<escPerRow {
                        let col = UInt32((r * 17 + ei * 31) % cols)
                        let ev = Mistral5PrefillTests.floatToBF16(rng.nextFloat(-0.02, 0.02))
                        ep[r * escPerRow + ei] = (UInt32(ev) << 16) | col
                    }
                }
                rp[rows] = UInt32(rows * escPerRow)
                var lin = M5LinearDesc()
                lin.kind = Int32(M5_LIN_BF12.rawValue)
                lin.M = UInt32(rows)
                lin.K = UInt32(cols)
                lin.aux = eBase
                lin.w0 = sm.view
                lin.w1 = c4.view
                lin.w2 = esc.view
                lin.w3 = rowPtr.view
                return lin
            }

            // Shared LM6 64-entry FP16 codebook (symmetric [-1.5, +1.5]).
            let lm6Book = alloc(64 * 2)
            let lm6BookPtr = lm6Book.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<64 {
                let v = -1.5 + 3.0 * Float(i) / 63.0
                lm6BookPtr[i] = Mistral5PrefillTests.floatToF16Bits(v)
            }

            func makeLM6Lin(_ rows: Int, _ cols: Int, partitions: [Int]) -> M5LinearDesc {
                precondition(partitions.reduce(0, +) == rows)
                precondition(rows.isMultiple(of: 64) && cols.isMultiple(of: 512))
                let nSeeds = partitions.count
                let codes = alloc(rows * (cols * 6 / 8))
                let cp = codes.pointer.assumingMemoryBound(to: UInt8.self)
                for i in 0..<(rows * (cols * 6 / 8)) { cp[i] = UInt8(truncatingIfNeeded: rng.nextU32()) }
                let scales = alloc(rows * 2)
                let sp = scales.pointer.assumingMemoryBound(to: UInt16.self)
                let sVal = 0.25 / sqrt(Float(cols))
                for i in 0..<rows {
                    sp[i] = Mistral5PrefillTests.floatToF16Bits(rng.nextFloat(sVal * 0.7, sVal * 1.3))
                }
                let signs = alloc(nSeeds * cols * 4)
                let sgp = signs.pointer.assumingMemoryBound(to: Float.self)
                for s in 0..<nSeeds {
                    let vec = Mistral5WeightTables.signs(count: cols, seed: UInt32(s + 1))
                    for c in 0..<cols { sgp[s * cols + c] = vec[c] }
                }
                let part8 = alloc(rows / 8)
                let pp = part8.pointer.assumingMemoryBound(to: UInt8.self)
                var rowCursor = 0
                for (si, count) in partitions.enumerated() {
                    precondition(count.isMultiple(of: 64))
                    for r in stride(from: rowCursor, to: rowCursor + count, by: 8) {
                        pp[r / 8] = UInt8(si)
                    }
                    rowCursor += count
                }
                var lin = M5LinearDesc()
                lin.kind = Int32(M5_LIN_LM6.rawValue)
                lin.M = UInt32(rows)
                lin.K = UInt32(cols)
                lin.aux = UInt32(nSeeds)
                lin.aux2 = 1
                lin.w0 = codes.view
                lin.w1 = scales.view
                lin.w2 = lm6Book.view
                lin.w3 = signs.view
                lin.w4 = part8.view
                return lin
            }

            // Shared mixed-rate MoE codebooks (7 x 4096 FP16, with rates 3..6 sharing books[3]).
            var mixedBooksArr = [[UInt16]](repeating: [], count: 7)
            for r in 0..<7 {
                if r >= 4 {
                    mixedBooksArr[r] = mixedBooksArr[3]
                } else {
                    var book = [UInt16](repeating: 0, count: 4096)
                    for i in 0..<4096 {
                        let v = rng.nextFloat(-1.1, 1.1)
                        book[i] = Mistral5PrefillTests.floatToF16Bits(v)
                    }
                    mixedBooksArr[r] = book
                }
            }
            let mixedBooksBuf = alloc(7 * 4096 * 2)
            do {
                let p = mixedBooksBuf.pointer.assumingMemoryBound(to: UInt16.self)
                for r in 0..<7 {
                    for i in 0..<4096 { p[r * 4096 + i] = mixedBooksArr[r][i] }
                }
            }
            let mixedShiftsBuf = alloc(Mistral5WeightTables.shifts.count)
            Mistral5WeightTables.shifts.withUnsafeBytes {
                mixedShiftsBuf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            let fiberShared = Mistral5WeightTables.fiber128(mixedBooksArr[3])
            let fiberSharedBuf = alloc(fiberShared.count * 2)
            fiberShared.withUnsafeBytes {
                fiberSharedBuf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            let fiberR1 = Mistral5WeightTables.fiber128(mixedBooksArr[1], lowRate: true)
            let fiberR1Buf = alloc(fiberR1.count * 2)
            fiberR1.withUnsafeBytes {
                fiberR1Buf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            let signs768Vec = Mistral5WeightTables.signs(count: Self.latent, seed: 0)
            let signs768Buf = alloc(Self.latent * 4)
            signs768Vec.withUnsafeBytes {
                signs768Buf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            let signs4096Vec = Mistral5WeightTables.signs(count: Self.expertHidden, seed: 0)
            let signs4096Buf = alloc(Self.expertHidden * 4)
            signs4096Vec.withUnsafeBytes {
                signs4096Buf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }

            // Build 14 distinct mixed-rate expert records (2 per rate r = 0..6, ~21 MiB total)
            // and write them to a backing file for real multi-batch NVMe/pread arena streaming.
            var totalRecBytes = 0
            var rOffsets: [Int64] = []
            for idx in 0..<14 {
                let r = idx % 7
                rOffsets.append(Int64(totalRecBytes))
                totalRecBytes += Int(Mistral5Config.recordBytes[r])
            }
            recOffsets = rOffsets
            let fileBuf = AlignedBuffer(byteCount: totalRecBytes)
            expertFileBuf = fileBuf
            for idx in 0..<14 {
                let r = idx % 7
                let width = 8 + 2 * r
                let strideW1 = (Self.latent * width + 255) / 256
                let strideW2 = (Self.expertHidden * width + 255) / 256
                let baseU32 = (fileBuf.pointer + Int(rOffsets[idx])).assumingMemoryBound(to: UInt32.self)
                let w1CodeWords = Self.expertHidden * strideW1
                for i in 0..<w1CodeWords { baseU32[i] = rng.nextU32() }
                let w1ScalePtr = UnsafeMutableRawPointer(baseU32 + w1CodeWords).assumingMemoryBound(to: UInt16.self)
                for i in 0..<Self.expertHidden {
                    w1ScalePtr[i] = Mistral5PrefillTests.floatToF16Bits(rng.nextFloat(0.015, 0.035))
                }
                let startW2 = w1CodeWords + Self.expertHidden / 2
                let w2CodeWords = Self.latent * strideW2
                for i in 0..<w2CodeWords { baseU32[startW2 + i] = rng.nextU32() }
                let w2ScalePtr = UnsafeMutableRawPointer(baseU32 + startW2 + w2CodeWords).assumingMemoryBound(
                    to: UInt16.self)
                for i in 0..<Self.latent {
                    w2ScalePtr[i] = Mistral5PrefillTests.floatToF16Bits(rng.nextFloat(0.015, 0.035))
                }
            }
            let tmpURL = FileManager.default.temporaryDirectory
                .appending(path: "m5-prefill-test-\(UUID().uuidString).bin")
            try Data(bytesNoCopy: fileBuf.pointer, count: totalRecBytes, deallocator: .none).write(to: tmpURL)
            tempFileURL = tmpURL
            let fd = open(tmpURL.path, O_RDONLY)
            guard fd >= 0 else { throw AnvilEngineError.internalError("Failed to open temp expert file") }
            expertFD = fd

            // Map 512 experts across all 7 rates; keep resident block/rate tables too.
            var rates = [UInt8](repeating: 0, count: Self.experts)
            var sizes = [UInt32](repeating: 0, count: Self.experts)
            var foffs = [Int64](repeating: 0, count: Self.experts)
            let resBlocksBuf = alloc(Self.experts * 4)
            let resRatesBuf = alloc(Self.experts)
            let rbPtr = resBlocksBuf.pointer.assumingMemoryBound(to: UInt32.self)
            let rrPtr = resRatesBuf.pointer.assumingMemoryBound(to: UInt8.self)
            for e in 0..<Self.experts {
                let r = e % 7
                let recIdx = e % 14
                rates[e] = UInt8(r)
                sizes[e] = Mistral5Config.recordBytes[r]
                foffs[e] = rOffsets[recIdx]
                rbPtr[e] = UInt32(rOffsets[recIdx] / 16)
                rrPtr[e] = UInt8(r)
            }
            expertRates = rates
            expertSizes = sizes
            expertFileOffs = foffs

            // Embeddings, norms, readout, LM head
            let embed = makeBF16Vec(Self.vocab * Self.dim, lo: -0.5, hi: 0.5)
            let onesNorm = alloc(Self.dim * 2)
            do {
                let p = onesNorm.pointer.assumingMemoryBound(to: UInt16.self)
                for i in 0..<Self.dim { p[i] = Mistral5PrefillTests.floatToBF16(rng.nextFloat(0.8, 1.2)) }
            }
            let readoutReader = makeReader()
            let lmHead = makeBF16Lin(Self.vocab, Self.dim, scale: 0.05)

            // Block 0: GDP (fused 4-seed LM6 qkv_gate, BF16 decay_beta, Q8 wo) + Dense FFN (Q4 w1, Q6 w2)
            var b0 = M5TargetBlockDesc()
            b0.layer_idx = 0
            b0.is_dsa = 0
            b0.ffn_kind = 1
            b0.arena_layer_idx = -1
            b0.next_moe_block = 1
            b0.la_only_block = -1
            b0.attn_reader = makeReader().view
            b0.attn_norm = onesNorm.view
            let (b0aw, b0ak) = makeWriter()
            b0.attn_write_w = b0aw.view
            b0.attn_keep_w = b0ak.view
            b0.gdp_qkv_gate = makeLM6Lin(
                Self.linearHeads * 768, Self.dim,
                partitions: [
                    Self.linearHeads * 128,
                    Self.linearHeads * 384,
                    Self.linearHeads * 192,
                    Self.linearHeads * 64,
                ]
            )
            b0.gdp_decay_beta = makeBF16Lin(Self.linearHeads * 4, Self.dim, scale: 0.02)
            b0.gdp_wo = makeQuantLin(Self.dim, Self.linearHeads * 64, bits: 8)
            b0.gdp_conv = makeBF16Vec(Self.linearHeads * 704 * 4, lo: -0.2, hi: 0.2).view
            b0.gdp_a_log = makeBF16Vec(Self.linearHeads, lo: -2.0, hi: -0.5).view
            b0.gdp_dt_bias = makeBF16Vec(Self.linearHeads, lo: -1.5, hi: -0.2).view
            b0.gdp_o_norm = makeBF16Vec(Self.linearHeads * 64, lo: 0.8, hi: 1.2).view
            b0.dense_reader = makeReader().view
            b0.dense_norm = onesNorm.view
            let (b0dw, b0dk) = makeWriter()
            b0.dense_write_w = b0dw.view
            b0.dense_keep_w = b0dk.view
            b0.dense_w1 = makeQuantLin(1024, Self.dim, bits: 4)
            b0.dense_w2 = makeQuantLin(Self.dim, 1024, bits: 6)

            // Block 1: DSA + Arena-Streamed MoE (covers all 7 expert rates + multi-batch cold streaming)
            // Bias router so experts 0..<35 (5 per rate 0..6) dominate, with 0..<5 hitting nt64 tiles (>32 tokens)
            // and 5..<35 hitting nt16 tiles (<=32 tokens) across 73+ tokens (~50 MiB total -> 3-4 staging batches!).
            // When `noTieRouter == true`, experts 0..<10 (covering all 7 rates 0..6) are strictly separated from
            // 10..<512 so zero tokens flip top-10 membership, allowing strict element-wise maxAbsDiff assertions.
            let b1Biases = alloc(Self.experts * 4)
            do {
                let p = b1Biases.pointer.assumingMemoryBound(to: Float.self)
                for e in 0..<Self.experts {
                    if noTieRouter {
                        p[e] = e < 10 ? 15.0 : -15.0
                    } else if e < 5 {
                        p[e] = 7.0 + Float(e) * 0.15
                    } else if e < 35 {
                        p[e] = 5.0 + Float((e * 7) % 30) * 0.04
                    } else {
                        p[e] = -25.0
                    }
                }
            }
            let sharedDownProj = makeQuantLin(Self.latent, Self.dim, bits: 8)
            let sharedUpProj = makeQuantLin(Self.dim, Self.latent, bits: 8)
            let sharedShW1 = makeQuantLin(Self.expertHidden, Self.dim, bits: 4)
            let sharedShW2 = makeQuantLin(Self.dim, Self.expertHidden, bits: 4)
            let routedNorm = makeBF16Vec(Self.latent, lo: 0.8, hi: 1.2)
            let idxKNW = makeBF16Vec(Self.indexDim, lo: 0.8, hi: 1.2)
            let idxKNB = makeBF16Vec(Self.indexDim, lo: -0.05, hi: 0.05)
            let idxQNW = makeBF16Vec(Self.dim, lo: 0.8, hi: 1.2)
            let idxQNB = makeBF16Vec(Self.dim, lo: -0.05, hi: 0.05)
            let idxWProj = makeBF16Vec(Self.indexHeads * Self.dim, lo: -0.04, hi: 0.04)

            var b1 = M5TargetBlockDesc()
            b1.layer_idx = 1
            b1.is_dsa = 1
            b1.ffn_kind = 2
            b1.arena_layer_idx = 0
            b1.next_moe_block = 2
            b1.la_only_block = -1
            b1.attn_reader = makeReader().view
            b1.attn_norm = onesNorm.view
            let (b1aw, b1ak) = makeWriter()
            b1.attn_write_w = b1aw.view
            b1.attn_keep_w = b1ak.view
            b1.dsa_wq = makeLM6Lin(Self.heads * Self.headDim, Self.dim, partitions: [Self.heads * Self.headDim])
            b1.dsa_kv = makeBF12Lin(2 * Self.headDim, Self.dim, eBase: 114)
            b1.dsa_wo = makeLM6Lin(Self.dim, Self.heads * Self.headDim, partitions: [Self.dim])
            b1.idx_k_norm_w = idxKNW.view
            b1.idx_k_norm_b = idxKNB.view
            b1.idx_q_norm_w = idxQNW.view
            b1.idx_q_norm_b = idxQNB.view
            b1.idx_wk = makeBF16Lin(Self.indexDim, Self.dim, scale: 0.04)
            b1.idx_wq_b = makeQuantLin(Self.indexHeads * Self.indexDim, Self.dim, bits: 6)
            b1.idx_weights_proj = idxWProj.view
            b1.sc_reader = makeReader().view
            b1.sc_pre_norm = onesNorm.view
            b1.gate = makeBF12Lin(Self.experts, Self.dim, eBase: 119)
            b1.router_biases = b1Biases.view
            b1.down_proj = sharedDownProj
            b1.routed_norm = routedNorm.view
            b1.up_proj = sharedUpProj
            b1.ffn_reader = makeReader().view
            b1.ffn_norm = onesNorm.view
            let (b1fw, b1fk) = makeWriter()
            b1.ffn_write_w = b1fw.view
            b1.ffn_keep_w = b1fk.view
            b1.sh_w1 = sharedShW1
            b1.sh_w2 = sharedShW2
            b1.res_slab = fileBuf.view
            b1.res_blocks = resBlocksBuf.view
            b1.res_rates = resRatesBuf.view

            // Block 2: Unfused GDP + Resident-bank MoE (Q8 gate, all 7 rates)
            var b2 = M5TargetBlockDesc()
            b2.layer_idx = 2
            b2.is_dsa = 0
            b2.ffn_kind = 2
            b2.arena_layer_idx = -1
            b2.next_moe_block = -1
            b2.la_only_block = -1
            b2.attn_reader = makeReader().view
            b2.attn_norm = onesNorm.view
            let (b2aw, b2ak) = makeWriter()
            b2.attn_write_w = b2aw.view
            b2.attn_keep_w = b2ak.view
            b2.gdp_wq = makeBF16Lin(Self.linearHeads * 128, Self.dim, scale: 0.025)
            b2.gdp_wk = makeQuantLin(Self.linearHeads * 384, Self.dim, bits: 8)
            b2.gdp_wv = makeQuantLin(Self.linearHeads * 192, Self.dim, bits: 4)
            b2.gdp_wo_gate = makeQuantLin(Self.linearHeads * 64, Self.dim, bits: 6)
            b2.gdp_w_decay = makeBF16Lin(Self.linearHeads, Self.dim, scale: 0.02)
            b2.gdp_w_beta = makeBF16Lin(Self.linearHeads * 3, Self.dim, scale: 0.02)
            b2.gdp_wo = makeBF16Lin(Self.dim, Self.linearHeads * 64, scale: 0.04)
            b2.gdp_conv = makeBF16Vec(Self.linearHeads * 704 * 4, lo: -0.2, hi: 0.2).view
            b2.gdp_a_log = makeBF16Vec(Self.linearHeads, lo: -2.0, hi: -0.5).view
            b2.gdp_dt_bias = makeBF16Vec(Self.linearHeads, lo: -1.5, hi: -0.2).view
            b2.gdp_o_norm = makeBF16Vec(Self.linearHeads * 64, lo: 0.8, hi: 1.2).view
            b2.sc_reader = makeReader().view
            b2.sc_pre_norm = onesNorm.view
            b2.gate = makeQuantLin(Self.experts, Self.dim, bits: 8)
            b2.router_biases = b1Biases.view
            b2.down_proj = sharedDownProj
            b2.routed_norm = routedNorm.view
            b2.up_proj = sharedUpProj
            b2.ffn_reader = makeReader().view
            b2.ffn_norm = onesNorm.view
            let (b2fw, b2fk) = makeWriter()
            b2.ffn_write_w = b2fw.view
            b2.ffn_keep_w = b2fk.view
            b2.sh_w1 = sharedShW1
            b2.sh_w2 = sharedShW2
            b2.res_slab = fileBuf.view
            b2.res_blocks = resBlocksBuf.view
            b2.res_rates = resRatesBuf.view

            let localBlocks = [b0, b1, b2]

            var localTargetDesc = M5TargetDesc()
            localTargetDesc.dim = UInt32(Self.dim)
            localTargetDesc.streams = UInt32(Self.streams)
            localTargetDesc.heads = UInt32(Self.heads)
            localTargetDesc.head_dim = UInt32(Self.headDim)
            localTargetDesc.linear_heads = UInt32(Self.linearHeads)
            localTargetDesc.index_heads = UInt32(Self.indexHeads)
            localTargetDesc.index_dim = UInt32(Self.indexDim)
            localTargetDesc.index_topk = UInt32(indexTopK)
            localTargetDesc.experts = UInt32(Self.experts)
            localTargetDesc.top_k = UInt32(Self.topK)
            localTargetDesc.latent = UInt32(Self.latent)
            localTargetDesc.expert_hidden = UInt32(Self.expertHidden)
            localTargetDesc.vocab_size = UInt32(Self.vocab)
            localTargetDesc.fp8_kv = fp8KV ? 1 : 0
            localTargetDesc.fp8_index = 1
            localTargetDesc.norm_eps = 1e-5
            localTargetDesc.index_eps = 1e-6
            localTargetDesc.n_blocks = UInt32(localBlocks.count)
            localTargetDesc.readout_reader = readoutReader.view
            localTargetDesc.final_norm = onesNorm.view
            localTargetDesc.mixed_books = mixedBooksBuf.view
            localTargetDesc.mixed_shifts = mixedShiftsBuf.view
            localTargetDesc.fiber128_shared = fiberSharedBuf.view
            localTargetDesc.fiber128_r1 = fiberR1Buf.view
            localTargetDesc.signs_768 = signs768Buf.view
            localTargetDesc.signs_4096 = signs4096Buf.view
            localTargetDesc.lm_head = lmHead
            localTargetDesc.hot_embed_rows = UInt32(Self.vocab)
            localTargetDesc.hot_embed_table = embed.view

            let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
            let mistral = try MetalRuntime.shaderSource("mistral5_kernels.metal")
            let prefill = try MetalRuntime.shaderSource("mistral5_prefill.metal")
            var error = [CChar](repeating: 0, count: 8192)
            let errCap = error.count
            let targetPtr = localBlocks.withUnsafeBufferPointer { buf in
                var desc = localTargetDesc
                desc.blocks = buf.baseAddress
                return m5_target_create(nil, common, mistral, &desc, &error, errCap)
            }
            guard let targetPtr else {
                let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
                close(fd)
                try? FileManager.default.removeItem(at: tmpURL)
                throw AnvilEngineError.metalInitializationFailed("m5_target_create failed: \(detail)")
            }
            error = [CChar](repeating: 0, count: 8192)
            let pfRc = m5_target_compile_prefill(targetPtr, prefill, &error, errCap)
            guard pfRc == 0 else {
                let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
                m5_target_destroy(targetPtr)
                close(fd)
                try? FileManager.default.removeItem(at: tmpURL)
                throw AnvilEngineError.metalInitializationFailed("m5_target_compile_prefill failed: \(detail)")
            }

            // Shared-context 1-layer MTP drafter (biased to experts 0..<16 so a 25 MiB rtr2 bank suffices)
            let rtr2RecBytes = Int(Mistral5Config.recordBytes[4])
            let mtpBank = alloc(Self.mtpExpertCount * rtr2RecBytes)
            let rtr2SampleSrc = fileBuf.pointer + Int(rOffsets[4])
            for e in 0..<Self.mtpExpertCount {
                (mtpBank.pointer + e * rtr2RecBytes).copyMemory(from: rtr2SampleSrc, byteCount: rtr2RecBytes)
            }
            let mtpBiases = alloc(Self.experts * 4)
            do {
                let p = mtpBiases.pointer.assumingMemoryBound(to: Float.self)
                for e in 0..<Self.experts {
                    p[e] = e < Self.mtpExpertCount ? (100.0 + Float(e) * 0.25) : -100.0
                }
            }

            var localMtpDesc = M5MtpDesc()
            localMtpDesc.dim = UInt32(Self.dim)
            localMtpDesc.heads = UInt32(Self.heads)
            localMtpDesc.head_dim = UInt32(Self.headDim)
            localMtpDesc.index_heads = UInt32(Self.indexHeads)
            localMtpDesc.index_dim = UInt32(Self.indexDim)
            localMtpDesc.index_topk = UInt32(indexTopK)
            localMtpDesc.experts = UInt32(Self.experts)
            localMtpDesc.top_k = UInt32(Self.topK)
            localMtpDesc.latent = UInt32(Self.latent)
            localMtpDesc.expert_hidden = UInt32(Self.expertHidden)
            localMtpDesc.fp8_kv = fp8KV ? 1 : 0
            localMtpDesc.fp8_index = 1
            localMtpDesc.norm_eps = 1e-5
            localMtpDesc.index_eps = 1e-6
            localMtpDesc.mtp_norm_e = onesNorm.view
            localMtpDesc.mtp_norm_h = onesNorm.view
            localMtpDesc.mtp_linear = makeLM6Lin(Self.dim, 2 * Self.dim, partitions: [Self.dim])
            localMtpDesc.mtp_norm = onesNorm.view
            localMtpDesc.attn_norm = onesNorm.view
            localMtpDesc.wq = b1.dsa_wq
            localMtpDesc.kv = b1.dsa_kv
            localMtpDesc.wo = b1.dsa_wo
            localMtpDesc.idx_k_norm_w = idxKNW.view
            localMtpDesc.idx_k_norm_b = idxKNB.view
            localMtpDesc.idx_q_norm_w = idxQNW.view
            localMtpDesc.idx_q_norm_b = idxQNB.view
            localMtpDesc.idx_wk = b1.idx_wk
            localMtpDesc.idx_wq_b = b1.idx_wq_b
            localMtpDesc.idx_weights_proj = idxWProj.view
            localMtpDesc.shortcut_pre_norm = onesNorm.view
            localMtpDesc.gate = b2.gate
            localMtpDesc.router_biases = mtpBiases.view
            localMtpDesc.down_proj = sharedDownProj
            localMtpDesc.routed_norm = routedNorm.view
            localMtpDesc.up_proj = sharedUpProj
            localMtpDesc.ffn_norm = onesNorm.view
            localMtpDesc.sh_w1 = sharedShW1
            localMtpDesc.sh_w2 = sharedShW2
            localMtpDesc.expert_is_mxfp4 = 0
            localMtpDesc.expert_bank = mtpBank.view
            localMtpDesc.fiber128_rtr2 = fiberSharedBuf.view
            localMtpDesc.signs_768 = signs768Buf.view
            localMtpDesc.signs_4096 = signs4096Buf.view
            localMtpDesc.hot_embed_rows = UInt32(Self.vocab)
            localMtpDesc.hot_embed_table = embed.view
            localMtpDesc.draft_vocab_size = UInt32(Self.vocab)
            localMtpDesc.draft_head = lmHead
            localMtpDesc.full_lm_head = lmHead

            error = [CChar](repeating: 0, count: 8192)
            guard let mtpPtr = m5_mtp_create_shared(nil, "", "", &localMtpDesc, targetPtr, &error, errCap) else {
                let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
                m5_target_destroy(targetPtr)
                close(fd)
                try? FileManager.default.removeItem(at: tmpURL)
                throw AnvilEngineError.metalInitializationFailed("m5_mtp_create_shared failed: \(detail)")
            }
            buffers = localBuffers
            blocks = localBlocks
            targetDesc = localTargetDesc
            mtpDesc = localMtpDesc
            target = targetPtr
            mtp = mtpPtr
        }

        deinit {
            m5_target_sync(target)
            m5_target_prefill_release(target)
            m5_mtp_destroy(mtp)
            m5_target_destroy(target)
            close(expertFD)
            try? FileManager.default.removeItem(at: tempFileURL)
        }

        func makeCacheSet(capacity: Int) -> CacheSet {
            let winBytes = 3 * Self.linearHeads * 704 * 2
            let stBytes = Self.linearHeads * 128 * 64 * 4
            let kvBytes = capacity * Self.headDim * (fp8KV ? 1 : 2)
            let kvScaleBytes = capacity * (Self.headDim / 128)
            let ikBytes = capacity * Self.indexDim
            let ikScaleBytes = capacity * (Self.indexDim / 128)
            return CacheSet(
                gdpWindows: [AlignedBuffer(byteCount: winBytes), AlignedBuffer(byteCount: winBytes)],
                gdpStates: [AlignedBuffer(byteCount: stBytes), AlignedBuffer(byteCount: stBytes)],
                dsaK: AlignedBuffer(byteCount: kvBytes),
                dsaKS: AlignedBuffer(byteCount: kvScaleBytes),
                dsaV: AlignedBuffer(byteCount: kvBytes),
                dsaVS: AlignedBuffer(byteCount: kvScaleBytes),
                dsaIK: AlignedBuffer(byteCount: ikBytes),
                dsaIKS: AlignedBuffer(byteCount: ikScaleBytes),
                mtpK: AlignedBuffer(byteCount: kvBytes),
                mtpKS: AlignedBuffer(byteCount: kvScaleBytes),
                mtpV: AlignedBuffer(byteCount: kvBytes),
                mtpVS: AlignedBuffer(byteCount: kvScaleBytes),
                mtpIK: AlignedBuffer(byteCount: ikBytes),
                mtpIKS: AlignedBuffer(byteCount: ikScaleBytes),
                cap: capacity,
                fp8KV: fp8KV
            )
        }

        /// Builds a real file-backed `FastArenaRing` with pre-warmed `ST_HOT` hits and free pages.
        func makeArena(nPages: Int, bypassBytes: UInt64, quotaBytes: Double, prewarmHot: Bool) throws -> ArenaHandle {
            let pageBytes = 2 * 1024 * 1024
            let pageWords = UInt64(pageBytes / 4)
            let slab = AlignedBuffer(byteCount: nPages * pageBytes)
            guard
                let ring = arena_create(
                    UInt64(nPages * pageBytes), bypassBytes, 0, slab.pointer,
                    Int32(nPages), pageWords, 2, 4, 0, 0
                )
            else {
                throw AnvilEngineError.internalError("arena_create failed")
            }
            for r in 0..<7 {
                arena_set_rate_spec(ring, Int32(r), Mistral5Config.recordBytes[r])
            }
            arena_register_layer(
                ring, 0, expertFD, Int32(Self.experts),
                expertRates, expertSizes, expertFileOffs, quotaBytes, 1.0
            )
            arena_configure_layer_dual_fd(ring, 0, -1, 1)
            arena_set_io_policy(ring, 2, 0, 0)

            if prewarmHot && nPages >= 4 {
                // Pre-load 2 rate-0 experts on page 0 (experts 0 & 7) and 1 rate-4 expert on page 1 (expert 4)
                // so batched prefill exercises BOTH ST_HOT hits AND non-evicting warm-up + cold streaming!
                let r0Size = Int(Mistral5Config.recordBytes[0])
                let r4Size = Int(Mistral5Config.recordBytes[4])
                let r0SlotWords = UInt64(r0Size / 4)
                slab.pointer.copyMemory(from: expertFileBuf.pointer + Int(recOffsets[0]), byteCount: r0Size)
                (slab.pointer + r0Size).copyMemory(
                    from: expertFileBuf.pointer + Int(recOffsets[7]), byteCount: r0Size)
                (slab.pointer + pageBytes).copyMemory(
                    from: expertFileBuf.pointer + Int(recOffsets[4]), byteCount: r4Size)
                arena_import_hot(
                    ring,
                    [0, 0, 0],
                    [0, 7, 4],
                    [0, r0SlotWords, pageWords],
                    [0, 0, 0],
                    [3, 3, 3],
                    [1.0, 0.9, 0.8],
                    3
                )
                let freePages = Array(Int32(2)..<Int32(nPages))
                arena_import_free_pages(ring, freePages, Int32(freePages.count))
            } else {
                let freePages = Array(Int32(0)..<Int32(nPages))
                arena_import_free_pages(ring, freePages, Int32(freePages.count))
            }
            return ArenaHandle(ring: ring, slab: slab)
        }

        /// Reference `T <= 8` prefill via `m5_target_step` + `m5_mtp_kv_only_step`.
        func runReferencePrefill(
            tokens: [UInt32],
            startPos: Int,
            count: Int,
            cache: CacheSet,
            arena: ArenaHandle,
            outHidden: AlignedBuffer,
            outLastLogits: AlignedBuffer?
        ) throws {
            let gdp = cache.gdpViews
            let dsa = cache.dsaViews
            var mtpCache = cache.mtpView
            var offset = 0
            while offset < count {
                let stepLen = min(8, count - offset)
                let isLastMicro = (offset + stepLen == count)
                let scoreLastNow = (outLastLogits != nil && isLastMicro)
                var run = M5TargetRunState()
                run.n_blocks = UInt32(blocks.count)
                run.pos = UInt32(startPos + offset)
                run.use_hot_embed = 1
                run.arena_ring_ptr = UnsafeMutableRawPointer(arena.ring)
                run.arena_slab = arena.slab.view
                withUnsafeMutableBytes(of: &run.token_ids) { bytes in
                    let dst = bytes.bindMemory(to: UInt32.self)
                    for i in 0..<stepLen { dst[i] = tokens[startPos + offset + i] }
                }
                var actual: UInt32 = 0
                let stepLogitsBuf = scoreLastNow ? AlignedBuffer(byteCount: stepLen * Self.vocab * 4) : nil
                let mode: Int32 = scoreLastNow ? 2 : 0
                let status = gdp.withUnsafeBufferPointer { gPtr in
                    dsa.withUnsafeBufferPointer { dPtr in
                        run.gdp_caches = gPtr.baseAddress
                        run.dsa_caches = dPtr.baseAddress
                        return m5_target_step(
                            target, UInt32(stepLen), LamqPtrView(), &run, LamqPtrView(), &actual,
                            mode, stepLogitsBuf?.view ?? LamqPtrView(), nil
                        )
                    }
                }
                try checkMistral5(status, "reference m5_target_step")
                guard Int(actual) == stepLen else {
                    throw AnvilEngineError.internalError("Unexpected reference actual count")
                }
                let hPtr = m5_target_hout_ptr(target)
                guard let hRaw = UnsafeRawPointer(bitPattern: UInt(hPtr)) else {
                    throw AnvilEngineError.internalError("Missing reference h_out")
                }
                let rowBytes = Self.dim * 2
                (outHidden.pointer + offset * rowBytes).copyMemory(from: hRaw, byteCount: stepLen * rowBytes)

                if let stepLogitsBuf, let outLastLogits {
                    let lastRowOff = (stepLen - 1) * Self.vocab * 4
                    outLastLogits.pointer.copyMemory(
                        from: stepLogitsBuf.pointer + lastRowOff, byteCount: Self.vocab * 4)
                }

                // Pair hidden[startPos + offset ..< +stepLen] with tokens[startPos + offset + 1 ..< +stepLen + 1]
                let shifted = (0..<stepLen).map { tokens[startPos + offset + $0 + 1] }
                let hView = LamqPtrView(ptr: hPtr, nbytes: UInt64(stepLen * rowBytes))
                let mtpRc = shifted.withUnsafeBufferPointer { sPtr in
                    m5_mtp_kv_only_step(
                        mtp, UInt32(stepLen), UInt32(startPos + offset), 1,
                        sPtr.baseAddress, LamqPtrView(), hView, &mtpCache
                    )
                }
                try checkMistral5(mtpRc, "reference m5_mtp_kv_only_step")
                offset += stepLen
            }
        }

        /// Batched prefill via `m5_target_prefill_chunk` + zero-copy `m5_mtp_kv_prefill`.
        func runBatchedPrefill(
            tokens: [UInt32],
            startPos: Int,
            count: Int,
            cache: CacheSet,
            arena: ArenaHandle,
            outHidden: AlignedBuffer,
            outLastLogits: AlignedBuffer?
        ) throws {
            let gdp = cache.gdpViews
            let dsa = cache.dsaViews
            var mtpCache = cache.mtpView
            let chunkToks = Array(tokens[startPos..<(startPos + count)])
            var run = M5TargetRunState()
            run.n_blocks = UInt32(blocks.count)
            run.pos = UInt32(startPos)
            run.use_hot_embed = 1
            run.arena_ring_ptr = UnsafeMutableRawPointer(arena.ring)
            run.arena_slab = arena.slab.view

            let status = gdp.withUnsafeBufferPointer { gPtr in
                dsa.withUnsafeBufferPointer { dPtr in
                    chunkToks.withUnsafeBufferPointer { tPtr in
                        run.gdp_caches = gPtr.baseAddress
                        run.dsa_caches = dPtr.baseAddress
                        return m5_target_prefill_chunk(
                            target, UInt32(count), tPtr.baseAddress, LamqPtrView(), &run,
                            outHidden.view, outLastLogits != nil ? 1 : 0,
                            outLastLogits?.view ?? LamqPtrView()
                        )
                    }
                }
            }
            try checkMistral5(status, "batched m5_target_prefill_chunk")

            let hPtr = m5_target_prefill_hout_ptr(target)
            guard hPtr != 0 else { throw AnvilEngineError.internalError("Missing batched h_out") }
            let hView = LamqPtrView(ptr: hPtr, nbytes: UInt64(count * Self.dim * 2))
            let shifted = Array(tokens[(startPos + 1)..<(startPos + count + 1)])
            let mtpRc = shifted.withUnsafeBufferPointer { sPtr in
                m5_mtp_kv_prefill(
                    mtp, UInt32(count), UInt32(startPos), 1,
                    sPtr.baseAddress, LamqPtrView(), hView, &mtpCache
                )
            }
            try checkMistral5(mtpRc, "batched m5_mtp_kv_prefill")
        }

        /// Single-token post-prefill decode step (`m5_target_step` mode=2) to verify cached state parity.
        func runSingleDecode(
            token: UInt32,
            pos: Int,
            cache: CacheSet,
            arena: ArenaHandle,
            outHidden: AlignedBuffer,
            outLogits: AlignedBuffer
        ) throws {
            let gdp = cache.gdpViews
            let dsa = cache.dsaViews
            var run = M5TargetRunState()
            run.n_blocks = UInt32(blocks.count)
            run.pos = UInt32(pos)
            run.use_hot_embed = 1
            run.arena_ring_ptr = UnsafeMutableRawPointer(arena.ring)
            run.arena_slab = arena.slab.view
            run.token_ids.0 = token
            var actual: UInt32 = 0
            let status = gdp.withUnsafeBufferPointer { gPtr in
                dsa.withUnsafeBufferPointer { dPtr in
                    run.gdp_caches = gPtr.baseAddress
                    run.dsa_caches = dPtr.baseAddress
                    return m5_target_step(
                        target, 1, LamqPtrView(), &run, outHidden.view, &actual, 2, outLogits.view, nil
                    )
                }
            }
            try checkMistral5(status, "post-prefill decode step")
            guard actual == 1 else { throw AnvilEngineError.internalError("Expected 1 decode token") }
        }

        /// Post-prefill MTP draft step (`m5_mtp_step` mode=2) to verify MTP KV cache & drafting parity.
        func runPostPrefillDraft(
            token: UInt32,
            pos: Int,
            hidRow: AlignedBuffer,
            cache: CacheSet,
            outHidden: AlignedBuffer,
            outLogits: AlignedBuffer
        ) throws {
            var mtpCache = cache.mtpView
            let rc = m5_mtp_step(
                mtp, 1, UInt32(pos), 1, token, LamqPtrView(), hidRow.view, &mtpCache,
                outHidden.view, 2, outLogits.view, nil, nil, 0, nil, 1.0, nil, 0.0
            )
            try checkMistral5(rc, "post-prefill m5_mtp_step")
        }
    }

    // MARK: - Comparison Helpers

    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var best: Float = 0
        for i in 0..<a.count {
            let d = abs(a[i] - b[i])
            if d > best { best = d }
        }
        return best
    }

    private static func meanAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var sum: Double = 0
        for i in 0..<a.count { sum += Double(abs(a[i] - b[i])) }
        return Float(sum / Double(max(1, a.count)))
    }

    private static func perTokenStats(_ a: [Float], _ b: [Float], rows: Int, cols: Int) -> (p95: Float, over05: Int, worstTok: Int) {
        var rowMax = [Float](repeating: 0, count: rows)
        var over = 0
        var worstTok = 0
        var worstVal: Float = -1
        for r in 0..<rows {
            var m: Float = 0
            let base = r * cols
            for c in 0..<cols {
                let d = abs(a[base + c] - b[base + c])
                if d > m { m = d }
            }
            rowMax[r] = m
            if m > 0.05 { over += 1 }
            if m > worstVal { worstVal = m; worstTok = r }
        }
        rowMax.sort()
        let p95 = rowMax[min(rows - 1, Int(Double(rows) * 0.95))]
        return (p95, over, worstTok)
    }

    private static func argmax(_ a: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, v) in a.enumerated() where v > bestVal {
            bestVal = v
            bestIdx = i
        }
        return bestIdx
    }

    private static func fp8DequantRow(_ raw: [UInt8], _ scales: [UInt8], pos: Int, dim: Int) -> [Float] {
        let blocks = dim / 128
        var out = [Float](repeating: 0, count: dim)
        for b in 0..<blocks {
            let eb = UInt32(scales[pos * blocks + b])
            let sc = Float(bitPattern: (eb &+ 8) << 23)
            for j in 0..<128 {
                let c = UInt16(raw[pos * dim + b * 128 + j])
                let halfBits = ((c & 0x7F) << 7) | ((c & 0x80) << 8)
                out[b * 128 + j] = Float(Float16(bitPattern: halfBits)) * sc
            }
        }
        return out
    }

    private static func maxDsaKVDiff(
        refK: AlignedBuffer, refKS: AlignedBuffer, refV: AlignedBuffer, refVS: AlignedBuffer,
        refIK: AlignedBuffer, refIKS: AlignedBuffer,
        batK: AlignedBuffer, batKS: AlignedBuffer, batV: AlignedBuffer, batVS: AlignedBuffer,
        batIK: AlignedBuffer, batIKS: AlignedBuffer,
        length: Int, fp8KV: Bool
    ) -> (kDiff: Float, vDiff: Float, ikDiff: Float, kMean: Float, vMean: Float, ikMean: Float) {
        let hd = SyntheticMistral5.headDim
        let id = SyntheticMistral5.indexDim
        var kDiff: Float = 0
        var vDiff: Float = 0
        var kSum: Double = 0
        var vSum: Double = 0
        if fp8KV {
            let rk = refK.u8Values(count: length * hd), rks = refKS.u8Values(count: length * (hd / 128))
            let bk = batK.u8Values(count: length * hd), bks = batKS.u8Values(count: length * (hd / 128))
            let rv = refV.u8Values(count: length * hd), rvs = refVS.u8Values(count: length * (hd / 128))
            let bv = batV.u8Values(count: length * hd), bvs = batVS.u8Values(count: length * (hd / 128))
            for p in 0..<length {
                let rkRow = fp8DequantRow(rk, rks, pos: p, dim: hd)
                let bkRow = fp8DequantRow(bk, bks, pos: p, dim: hd)
                let rvRow = fp8DequantRow(rv, rvs, pos: p, dim: hd)
                let bvRow = fp8DequantRow(bv, bvs, pos: p, dim: hd)
                kDiff = max(kDiff, maxAbsDiff(rkRow, bkRow))
                vDiff = max(vDiff, maxAbsDiff(rvRow, bvRow))
                kSum += Double(meanAbsDiff(rkRow, bkRow))
                vSum += Double(meanAbsDiff(rvRow, bvRow))
            }
            kSum /= Double(max(1, length))
            vSum /= Double(max(1, length))
        } else {
            let rk = refK.bf16Values(count: length * hd), bk = batK.bf16Values(count: length * hd)
            let rv = refV.bf16Values(count: length * hd), bv = batV.bf16Values(count: length * hd)
            kDiff = maxAbsDiff(rk, bk)
            vDiff = maxAbsDiff(rv, bv)
            kSum = Double(meanAbsDiff(rk, bk))
            vSum = Double(meanAbsDiff(rv, bv))
        }
        let rik = refIK.u8Values(count: length * id), riks = refIKS.u8Values(count: length)
        let bik = batIK.u8Values(count: length * id), biks = batIKS.u8Values(count: length)
        var ikDiff: Float = 0
        var ikSum: Double = 0
        for p in 0..<length {
            let rRow = fp8DequantRow(rik, riks, pos: p, dim: id)
            let bRow = fp8DequantRow(bik, biks, pos: p, dim: id)
            ikDiff = max(ikDiff, maxAbsDiff(rRow, bRow))
            ikSum += Double(meanAbsDiff(rRow, bRow))
        }
        ikSum /= Double(max(1, length))
        return (kDiff, vDiff, ikDiff, Float(kSum), Float(vSum), Float(ikSum))
    }

    // MARK: - Tests

    @Test
    func prefillShaderCompilation() throws {
        let context = try #require(lamq_metal_create(nil))
        defer { lamq_metal_destroy(context) }
        for (tag, file) in [
            ("common", "lamq_common_kernels.metal"),
            ("mistral5", "mistral5_kernels.metal"),
            ("mistral5_prefill", "mistral5_prefill.metal"),
        ] {
            let source = try MetalRuntime.shaderSource(file)
            var message = [CChar](repeating: 0, count: 8192)
            let capacity = message.count
            let status = lamq_metal_compile_source(context, tag, source, &message, capacity)
            let detail = String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            #expect(status == 0, "\(file): \(detail)")
        }
        for name in [
            "m5_prefill_nax_bf16_bf16",
            "m5_prefill_nax_q8_bf16",
            "m5_prefill_nax_q6_bf16",
            "m5_prefill_nax_q4_bf16",
            "m5_prefill_nax_lm6_m64_n64_bf16",
            "m5_prefill_nax_lm6_m64_n128_bf16",
            "m5_prefill_gdp_conv1d_inplace",
            "m5_prefill_gdp_stage1_b16",
            "m5_prefill_gdp_stage2_b16",
            "m5_prefill_gdp_post_gate_norm",
            "m5_prefill_index_hist",
            "m5_prefill_hist_thresh",
            "m5_prefill_index_gather",
            "m5_prefill_finalize_topk",
            "m5_prefill_nax_mqa_fp8",
            "m5_prefill_nax_mqa_bf16",
            "m5_prefill_nax_mixed_w1_nt16",
            "m5_prefill_nax_mixed_w1_nt64",
            "m5_prefill_nax_mixed_w2_nt16",
            "m5_prefill_nax_mixed_w2_nt64",
        ] {
            #expect(lamq_metal_has_kernel(context, name) == 1, "Missing kernel \(name)")
        }
    }

    /// Verifies strict element-wise parity across all kernels (0/73 routing tie flips, covering all 7 MoE rates,
    /// ST_HOT hits + cold file-backed streaming + resident bank, fused/unfused GDP, FP8 DSA, and isolated MTP KV).
    @Test
    func exactNoTieAllKernelsParity() throws {
        let model = try SyntheticMistral5(fp8KV: true, indexTopK: 2048, seed: 0x0909, noTieRouter: true)
        let refArena = try model.makeArena(nPages: 48, bypassBytes: 20 << 20, quotaBytes: 72_000_000, prewarmHot: false)
        let batArena = try model.makeArena(nPages: 16, bypassBytes: 20 << 20, quotaBytes: 8_000_000, prewarmHot: true)
        defer {
            m5_target_suspend_residency(model.target)
            arena_destroy(refArena.ring)
            arena_destroy(batArena.ring)
        }

        var rng = SplitMix64(state: 0x1919)
        let tokens = (0..<96).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }
        let T = 73
        let refCache = model.makeCacheSet(capacity: 96)
        let batCache = model.makeCacheSet(capacity: 96)
        let refH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
        let batH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
        let refLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

        try model.runReferencePrefill(
            tokens: tokens, startPos: 0, count: T, cache: refCache, arena: refArena,
            outHidden: refH, outLastLogits: refLg)
        try model.runBatchedPrefill(
            tokens: tokens, startPos: 0, count: T, cache: batCache, arena: batArena,
            outHidden: batH, outLastLogits: batLg)

        #expect(arena_verify_invariants(batArena.ring) == 0)

        let refHVals = refH.bf16Values(count: T * SyntheticMistral5.dim)
        let batHVals = batH.bf16Values(count: T * SyntheticMistral5.dim)
        let hDiff = Self.maxAbsDiff(refHVals, batHVals)
        let hMean = Self.meanAbsDiff(refHVals, batHVals)
        let refLogits = refLg.f32Values(count: SyntheticMistral5.vocab)
        let batLogits = batLg.f32Values(count: SyntheticMistral5.vocab)
        let lgDiff = Self.maxAbsDiff(refLogits, batLogits)
        #expect(Self.argmax(refLogits) == Self.argmax(batLogits))

        let winElems = 3 * SyntheticMistral5.linearHeads * 704
        let stElems = SyntheticMistral5.linearHeads * 128 * 64
        let winDiff = max(
            Self.maxAbsDiff(
                refCache.gdpWindows[0].bf16Values(count: winElems),
                batCache.gdpWindows[0].bf16Values(count: winElems)),
            Self.maxAbsDiff(
                refCache.gdpWindows[1].bf16Values(count: winElems),
                batCache.gdpWindows[1].bf16Values(count: winElems))
        )
        let stDiff = max(
            Self.maxAbsDiff(
                refCache.gdpStates[0].f32Values(count: stElems),
                batCache.gdpStates[0].f32Values(count: stElems)),
            Self.maxAbsDiff(
                refCache.gdpStates[1].f32Values(count: stElems),
                batCache.gdpStates[1].f32Values(count: stElems))
        )
        let dsaDiff = Self.maxDsaKVDiff(
            refK: refCache.dsaK, refKS: refCache.dsaKS, refV: refCache.dsaV, refVS: refCache.dsaVS,
            refIK: refCache.dsaIK, refIKS: refCache.dsaIKS,
            batK: batCache.dsaK, batKS: batCache.dsaKS, batV: batCache.dsaV, batVS: batCache.dsaVS,
            batIK: batCache.dsaIK, batIKS: batCache.dsaIKS,
            length: T, fp8KV: true
        )

        // Isolated m5_mtp_kv_prefill parity on identical refH input
        let isoCache = model.makeCacheSet(capacity: 96)
        var isoView = isoCache.mtpView
        let shiftedAll = Array(tokens[1..<(T + 1)])
        let isoRc = shiftedAll.withUnsafeBufferPointer { sPtr in
            m5_mtp_kv_prefill(
                model.mtp, UInt32(T), 0, 1, sPtr.baseAddress, LamqPtrView(), refH.view, &isoView)
        }
        try checkMistral5(isoRc, "isolated m5_mtp_kv_prefill")
        let isoMtpDiff = Self.maxDsaKVDiff(
            refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
            refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
            batK: isoCache.mtpK, batKS: isoCache.mtpKS, batV: isoCache.mtpV, batVS: isoCache.mtpVS,
            batIK: isoCache.mtpIK, batIKS: isoCache.mtpIKS,
            length: T, fp8KV: true
        )

        let refDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let batDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let refDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        try model.runSingleDecode(
            token: tokens[T], pos: T, cache: refCache, arena: refArena,
            outHidden: refDecH, outLogits: refDecLg)
        try model.runSingleDecode(
            token: tokens[T], pos: T, cache: batCache, arena: batArena,
            outHidden: batDecH, outLogits: batDecLg)
        let decLgDiff = Self.maxAbsDiff(
            refDecLg.f32Values(count: SyntheticMistral5.vocab),
            batDecLg.f32Values(count: SyntheticMistral5.vocab))
        #expect(
            Self.argmax(refDecLg.f32Values(count: SyntheticMistral5.vocab))
                == Self.argmax(batDecLg.f32Values(count: SyntheticMistral5.vocab))
        )

        print(
            String(
                format:
                    "[M5Prefill NoTie pos=0 T=73] hOut(max=%.5f,mean=%.6f) logits=%.5f decLogits=%.5f gdpWin=%.5f gdpState=%.5f dsaKV_mean=(%.6f,%.6f,%.6f) isoMtpKV_mean=(%.6f,%.6f,%.6f)",
                hDiff, hMean, lgDiff, decLgDiff, winDiff, stDiff,
                dsaDiff.kMean, dsaDiff.vMean, dsaDiff.ikMean,
                isoMtpDiff.kMean, isoMtpDiff.vMean, isoMtpDiff.ikMean
            )
        )
        #expect(hDiff < 0.05)
        #expect(hMean < 0.01)
        #expect(lgDiff < 0.05)
        #expect(decLgDiff < 0.05)
        #expect(winDiff < 0.02)
        #expect(stDiff < 0.001)
        #expect(max(dsaDiff.kMean, max(dsaDiff.vMean, dsaDiff.ikMean)) < 0.001)
        #expect(max(isoMtpDiff.kMean, max(isoMtpDiff.vMean, isoMtpDiff.ikMean)) < 0.0005)
        m5_target_prefill_release(model.target)
    }

    /// Verifies exact numerical parity on FP8 KV dense DSA, fused/unfused GDP, arena-streamed & resident MoE
    /// across all 7 rates (35 active experts -> 3-4 double-buffered staging batches + nt16 & nt64 tiles),
    /// MTP KV prefill + post-prefill drafting, both from `pos_start = 0` (`T = 73`)
    /// and non-zero `pos_start = 11` (`T = 69`), plus bounded transient workspace & clean release.
    @Test
    func denseFP8PrefillParityFromZeroAndOffset() throws {
        let model = try SyntheticMistral5(fp8KV: true, indexTopK: 2048, seed: 0x1001)
        let refArena = try model.makeArena(nPages: 48, bypassBytes: 20 << 20, quotaBytes: 72_000_000, prewarmHot: false)
        let batArena = try model.makeArena(nPages: 16, bypassBytes: 20 << 20, quotaBytes: 8_000_000, prewarmHot: true)
        defer {
            m5_target_suspend_residency(model.target)
            arena_destroy(refArena.ring)
            arena_destroy(batArena.ring)
        }

        var rng = SplitMix64(state: 0x2002)
        let tokens = (0..<96).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }

        // --- Sub-case A: pos_start = 0, T = 73 ---
        do {
            let T = 73
            let refCache = model.makeCacheSet(capacity: 96)
            let batCache = model.makeCacheSet(capacity: 96)
            let refH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let batH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let refLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

            try model.runReferencePrefill(
                tokens: tokens, startPos: 0, count: T, cache: refCache, arena: refArena,
                outHidden: refH, outLastLogits: refLg
            )
            try model.runBatchedPrefill(
                tokens: tokens, startPos: 0, count: T, cache: batCache, arena: batArena,
                outHidden: batH, outLastLogits: batLg
            )

            #expect(arena_verify_invariants(batArena.ring) == 0)

            let refHVals = refH.bf16Values(count: T * SyntheticMistral5.dim)
            let batHVals = batH.bf16Values(count: T * SyntheticMistral5.dim)
            let hDiff = Self.maxAbsDiff(refHVals, batHVals)
            let hMean = Self.meanAbsDiff(refHVals, batHVals)
            let hTok = Self.perTokenStats(refHVals, batHVals, rows: T, cols: SyntheticMistral5.dim)
            let refLogits = refLg.f32Values(count: SyntheticMistral5.vocab)
            let batLogits = batLg.f32Values(count: SyntheticMistral5.vocab)
            let lgDiff = Self.maxAbsDiff(refLogits, batLogits)
            #expect(Self.argmax(refLogits) == Self.argmax(batLogits))

            let winElems = 3 * SyntheticMistral5.linearHeads * 704
            let stElems = SyntheticMistral5.linearHeads * 128 * 64
            let winDiff0 = Self.maxAbsDiff(
                refCache.gdpWindows[0].bf16Values(count: winElems),
                batCache.gdpWindows[0].bf16Values(count: winElems))
            let winDiff2 = Self.maxAbsDiff(
                refCache.gdpWindows[1].bf16Values(count: winElems),
                batCache.gdpWindows[1].bf16Values(count: winElems))
            let stDiff0 = Self.maxAbsDiff(
                refCache.gdpStates[0].f32Values(count: stElems),
                batCache.gdpStates[0].f32Values(count: stElems))
            let stDiff2 = Self.maxAbsDiff(
                refCache.gdpStates[1].f32Values(count: stElems),
                batCache.gdpStates[1].f32Values(count: stElems))

            let dsaDiff = Self.maxDsaKVDiff(
                refK: refCache.dsaK, refKS: refCache.dsaKS, refV: refCache.dsaV, refVS: refCache.dsaVS,
                refIK: refCache.dsaIK, refIKS: refCache.dsaIKS,
                batK: batCache.dsaK, batKS: batCache.dsaKS, batV: batCache.dsaV, batVS: batCache.dsaVS,
                batIK: batCache.dsaIK, batIKS: batCache.dsaIKS,
                length: T, fp8KV: true
            )
            let mtpDiff = Self.maxDsaKVDiff(
                refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
                refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
                batK: batCache.mtpK, batKS: batCache.mtpKS, batV: batCache.mtpV, batVS: batCache.mtpVS,
                batIK: batCache.mtpIK, batIKS: batCache.mtpIKS,
                length: T, fp8KV: true
            )

            // Post-prefill single-token decode + MTP draft parity at pos = 73
            let refDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let batDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let refDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            try model.runSingleDecode(
                token: tokens[T], pos: T, cache: refCache, arena: refArena,
                outHidden: refDecH, outLogits: refDecLg)
            try model.runSingleDecode(
                token: tokens[T], pos: T, cache: batCache, arena: batArena,
                outHidden: batDecH, outLogits: batDecLg)
            let decRefL = refDecLg.f32Values(count: SyntheticMistral5.vocab)
            let decBatL = batDecLg.f32Values(count: SyntheticMistral5.vocab)
            let decLgDiff = Self.maxAbsDiff(decRefL, decBatL)
            #expect(Self.argmax(decRefL) == Self.argmax(decBatL))

            let refDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let batDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let refDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            try model.runPostPrefillDraft(
                token: tokens[T + 1], pos: T, hidRow: refDecH, cache: refCache,
                outHidden: refDraftH, outLogits: refDraftLg)
            try model.runPostPrefillDraft(
                token: tokens[T + 1], pos: T, hidRow: batDecH, cache: batCache,
                outHidden: batDraftH, outLogits: batDraftLg)
            let draftRefL = refDraftLg.f32Values(count: SyntheticMistral5.vocab)
            let draftBatL = batDraftLg.f32Values(count: SyntheticMistral5.vocab)
            let draftLgDiff = Self.maxAbsDiff(draftRefL, draftBatL)
            let draftHDiff = Self.maxAbsDiff(
                refDraftH.bf16Values(count: SyntheticMistral5.dim),
                batDraftH.bf16Values(count: SyntheticMistral5.dim))
            let decHDiff = Self.maxAbsDiff(
                refDecH.bf16Values(count: SyntheticMistral5.dim),
                batDecH.bf16Values(count: SyntheticMistral5.dim))
            #expect(Self.argmax(draftRefL) == Self.argmax(draftBatL))
            #expect(decHDiff < 0.05)

            // Also verify m5_mtp_kv_prefill in isolation (identical refH input -> pure MTP kernel parity)
            let isoCache = model.makeCacheSet(capacity: 96)
            var isoView = isoCache.mtpView
            let shiftedAll = Array(tokens[1..<(T + 1)])
            let isoRc = shiftedAll.withUnsafeBufferPointer { sPtr in
                m5_mtp_kv_prefill(
                    model.mtp, UInt32(T), 0, 1, sPtr.baseAddress, LamqPtrView(), refH.view, &isoView)
            }
            try checkMistral5(isoRc, "isolated m5_mtp_kv_prefill")
            let isoMtpDiff = Self.maxDsaKVDiff(
                refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
                refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
                batK: isoCache.mtpK, batKS: isoCache.mtpKS, batV: isoCache.mtpV, batVS: isoCache.mtpVS,
                batIK: isoCache.mtpIK, batIKS: isoCache.mtpIKS,
                length: T, fp8KV: true
            )

            print(
                String(
                    format:
                        "[M5Prefill FP8 pos=0 T=73] hOut(max=%.5f,mean=%.6f,p95=%.5f) logits=%.5f decLogits=%.5f gdpWin=(%.5f,%.5f) gdpState=(%.5f,%.5f) dsaKV_mean=(%.6f,%.6f,%.6f) mtpKV_mean=(%.6f,%.6f,%.6f) draftLogits=%.5f",
                    hDiff, hMean, hTok.p95, lgDiff, decLgDiff, winDiff0, winDiff2, stDiff0, stDiff2,
                    dsaDiff.kMean, dsaDiff.vMean, dsaDiff.ikMean,
                    mtpDiff.kMean, mtpDiff.vMean, mtpDiff.ikMean, draftLgDiff
                )
            )

            #expect(hMean < 0.015)
            #expect(hTok.p95 < 0.05)
            #expect(lgDiff < 0.06)
            #expect(decLgDiff < 0.05)
            #expect(max(winDiff0, winDiff2) < 0.03)
            #expect(max(stDiff0, stDiff2) < 0.002)
            #expect(max(dsaDiff.kMean, max(dsaDiff.vMean, dsaDiff.ikMean)) < 0.002)
            #expect(max(mtpDiff.kMean, max(mtpDiff.vMean, mtpDiff.ikMean)) < 0.01)
            #expect(max(isoMtpDiff.kMean, max(isoMtpDiff.vMean, isoMtpDiff.ikMean)) < 0.001)
            #expect(draftHDiff < 0.15)
            #expect(draftLgDiff < 0.15)
        }

        // --- Sub-case B: non-zero pos_start = 11, T = 69 (total 80 tokens) ---
        do {
            let prefix = 11
            let T = 69
            let refCache = model.makeCacheSet(capacity: 96)
            let batCache = model.makeCacheSet(capacity: 96)
            let preH = AlignedBuffer(byteCount: prefix * SyntheticMistral5.dim * 2)

            // Populate identical 11-token prefix on both caches (keep batArena untouched until batched chunk).
            try model.runReferencePrefill(
                tokens: tokens, startPos: 0, count: prefix, cache: refCache, arena: refArena,
                outHidden: preH, outLastLogits: nil
            )
            try model.runReferencePrefill(
                tokens: tokens, startPos: 0, count: prefix, cache: batCache, arena: refArena,
                outHidden: preH, outLastLogits: nil
            )

            let refH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let batH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let refLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

            try model.runReferencePrefill(
                tokens: tokens, startPos: prefix, count: T, cache: refCache, arena: refArena,
                outHidden: refH, outLastLogits: refLg
            )
            try model.runBatchedPrefill(
                tokens: tokens, startPos: prefix, count: T, cache: batCache, arena: batArena,
                outHidden: batH, outLastLogits: batLg
            )

            #expect(arena_verify_invariants(batArena.ring) == 0)

            let refHVals = refH.bf16Values(count: T * SyntheticMistral5.dim)
            let batHVals = batH.bf16Values(count: T * SyntheticMistral5.dim)
            let hDiff = Self.maxAbsDiff(refHVals, batHVals)
            let hMean = Self.meanAbsDiff(refHVals, batHVals)
            let hTok = Self.perTokenStats(refHVals, batHVals, rows: T, cols: SyntheticMistral5.dim)
            let refLogits = refLg.f32Values(count: SyntheticMistral5.vocab)
            let batLogits = batLg.f32Values(count: SyntheticMistral5.vocab)
            let lgDiff = Self.maxAbsDiff(refLogits, batLogits)
            #expect(Self.argmax(refLogits) == Self.argmax(batLogits))

            let winElems = 3 * SyntheticMistral5.linearHeads * 704
            let stElems = SyntheticMistral5.linearHeads * 128 * 64
            let winDiff = max(
                Self.maxAbsDiff(
                    refCache.gdpWindows[0].bf16Values(count: winElems),
                    batCache.gdpWindows[0].bf16Values(count: winElems)),
                Self.maxAbsDiff(
                    refCache.gdpWindows[1].bf16Values(count: winElems),
                    batCache.gdpWindows[1].bf16Values(count: winElems))
            )
            let stDiff = max(
                Self.maxAbsDiff(
                    refCache.gdpStates[0].f32Values(count: stElems),
                    batCache.gdpStates[0].f32Values(count: stElems)),
                Self.maxAbsDiff(
                    refCache.gdpStates[1].f32Values(count: stElems),
                    batCache.gdpStates[1].f32Values(count: stElems))
            )
            let dsaDiff = Self.maxDsaKVDiff(
                refK: refCache.dsaK, refKS: refCache.dsaKS, refV: refCache.dsaV, refVS: refCache.dsaVS,
                refIK: refCache.dsaIK, refIKS: refCache.dsaIKS,
                batK: batCache.dsaK, batKS: batCache.dsaKS, batV: batCache.dsaV, batVS: batCache.dsaVS,
                batIK: batCache.dsaIK, batIKS: batCache.dsaIKS,
                length: prefix + T, fp8KV: true
            )
            let mtpDiff = Self.maxDsaKVDiff(
                refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
                refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
                batK: batCache.mtpK, batKS: batCache.mtpKS, batV: batCache.mtpV, batVS: batCache.mtpVS,
                batIK: batCache.mtpIK, batIKS: batCache.mtpIKS,
                length: prefix + T, fp8KV: true
            )

            // Peak transient workspace budget check & clean release before decode!
            let peakBytes = m5_target_prefill_peak_bytes(model.target)
            print(
                String(
                    format:
                        "[M5Prefill FP8 pos=11 T=69] hOut(max=%.5f,mean=%.6f,p95=%.5f) logits=%.5f gdpWin=%.5f gdpState=%.5f dsaKV_mean=(%.6f,%.6f,%.6f) mtpKV_mean=(%.6f,%.6f,%.6f) peakMiB=%.2f",
                    hDiff, hMean, hTok.p95, lgDiff, winDiff, stDiff,
                    dsaDiff.kMean, dsaDiff.vMean, dsaDiff.ikMean,
                    mtpDiff.kMean, mtpDiff.vMean, mtpDiff.ikMean,
                    Double(peakBytes) / (1024.0 * 1024.0)
                )
            )
            #expect(peakBytes > 0)
            #expect(peakBytes <= 192 * 1024 * 1024)

            m5_target_prefill_release(model.target)
            #expect(m5_target_prefill_hout_ptr(model.target) == 0)

            // Verify decode works seamlessly AFTER releasing transient prefill buffers.
            let refDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let batDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let refDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            try model.runSingleDecode(
                token: tokens[prefix + T], pos: prefix + T, cache: refCache, arena: refArena,
                outHidden: refDecH, outLogits: refDecLg)
            try model.runSingleDecode(
                token: tokens[prefix + T], pos: prefix + T, cache: batCache, arena: batArena,
                outHidden: batDecH, outLogits: batDecLg)
            let decDiff = Self.maxAbsDiff(
                refDecLg.f32Values(count: SyntheticMistral5.vocab),
                batDecLg.f32Values(count: SyntheticMistral5.vocab))
            #expect(
                Self.argmax(refDecLg.f32Values(count: SyntheticMistral5.vocab))
                    == Self.argmax(batDecLg.f32Values(count: SyntheticMistral5.vocab))
            )
            #expect(hMean < 0.015)
            #expect(hTok.p95 < 0.05)
            #expect(lgDiff < 0.06)
            #expect(decDiff < 0.05)
            #expect(winDiff < 0.03)
            #expect(stDiff < 0.002)
            #expect(max(dsaDiff.kMean, max(dsaDiff.vMean, dsaDiff.ikMean)) < 0.002)
            #expect(max(mtpDiff.kMean, max(mtpDiff.vMean, mtpDiff.ikMean)) < 0.01)
        }
    }

    /// Exercises all 4 passes of the zero-score-buffer NAX sparse indexer top-K + sparse NAX MQA
    /// across both a boundary-crossing chunk (`pos=11, T=69, topk=64`) and a fully-sparse multi-subchunk
    /// chunk (`pos=80, T=37, topk=64`).
    @Test
    func sparseDSAPrefillParity() throws {
        let model = try SyntheticMistral5(fp8KV: true, indexTopK: 64, seed: 0x3003)
        let refArena = try model.makeArena(nPages: 48, bypassBytes: 20 << 20, quotaBytes: 72_000_000, prewarmHot: false)
        let batArena = try model.makeArena(nPages: 16, bypassBytes: 20 << 20, quotaBytes: 8_000_000, prewarmHot: true)
        defer {
            m5_target_suspend_residency(model.target)
            arena_destroy(refArena.ring)
            arena_destroy(batArena.ring)
        }

        var rng = SplitMix64(state: 0x4004)
        let tokens = (0..<128).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }
        let refCache = model.makeCacheSet(capacity: 128)
        let batCache = model.makeCacheSet(capacity: 128)

        // Identical 11-token prefix (keep batArena untouched until batched chunk).
        let preH = AlignedBuffer(byteCount: 11 * SyntheticMistral5.dim * 2)
        try model.runReferencePrefill(
            tokens: tokens, startPos: 0, count: 11, cache: refCache, arena: refArena,
            outHidden: preH, outLastLogits: nil)
        try model.runReferencePrefill(
            tokens: tokens, startPos: 0, count: 11, cache: batCache, arena: refArena,
            outHidden: preH, outLastLogits: nil)

        // Chunk 1: pos=11, T=69 (crosses index_topk=64 at row 53)
        let refH1 = AlignedBuffer(byteCount: 69 * SyntheticMistral5.dim * 2)
        let batH1 = AlignedBuffer(byteCount: 69 * SyntheticMistral5.dim * 2)
        let refLg1 = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batLg1 = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        try model.runReferencePrefill(
            tokens: tokens, startPos: 11, count: 69, cache: refCache, arena: refArena,
            outHidden: refH1, outLastLogits: refLg1)
        try model.runBatchedPrefill(
            tokens: tokens, startPos: 11, count: 69, cache: batCache, arena: batArena,
            outHidden: batH1, outLastLogits: batLg1)

        // Chunk 2: pos=80, T=37 (100% sparse, spans 2 indexer sub-chunks: 32 + 5)
        let refH2 = AlignedBuffer(byteCount: 37 * SyntheticMistral5.dim * 2)
        let batH2 = AlignedBuffer(byteCount: 37 * SyntheticMistral5.dim * 2)
        let refLg2 = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batLg2 = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        try model.runReferencePrefill(
            tokens: tokens, startPos: 80, count: 37, cache: refCache, arena: refArena,
            outHidden: refH2, outLastLogits: refLg2)
        try model.runBatchedPrefill(
            tokens: tokens, startPos: 80, count: 37, cache: batCache, arena: batArena,
            outHidden: batH2, outLastLogits: batLg2)

        #expect(arena_verify_invariants(batArena.ring) == 0)

        let refH1Vals = refH1.bf16Values(count: 69 * SyntheticMistral5.dim)
        let batH1Vals = batH1.bf16Values(count: 69 * SyntheticMistral5.dim)
        let refH2Vals = refH2.bf16Values(count: 37 * SyntheticMistral5.dim)
        let batH2Vals = batH2.bf16Values(count: 37 * SyntheticMistral5.dim)
        let hDiff1 = Self.maxAbsDiff(refH1Vals, batH1Vals)
        let hMean1 = Self.meanAbsDiff(refH1Vals, batH1Vals)
        let hTok1 = Self.perTokenStats(refH1Vals, batH1Vals, rows: 69, cols: SyntheticMistral5.dim)
        let hDiff2 = Self.maxAbsDiff(refH2Vals, batH2Vals)
        let hMean2 = Self.meanAbsDiff(refH2Vals, batH2Vals)
        let hTok2 = Self.perTokenStats(refH2Vals, batH2Vals, rows: 37, cols: SyntheticMistral5.dim)
        let lg1Ref = refLg1.f32Values(count: SyntheticMistral5.vocab)
        let lg1Bat = batLg1.f32Values(count: SyntheticMistral5.vocab)
        let lg2Ref = refLg2.f32Values(count: SyntheticMistral5.vocab)
        let lg2Bat = batLg2.f32Values(count: SyntheticMistral5.vocab)
        let lgDiff1 = Self.maxAbsDiff(lg1Ref, lg1Bat)
        let lgDiff2 = Self.maxAbsDiff(lg2Ref, lg2Bat)

        #expect(Self.argmax(lg1Ref) == Self.argmax(lg1Bat))
        #expect(Self.argmax(lg2Ref) == Self.argmax(lg2Bat))

        print(
            String(
                format:
                    "[M5Prefill Sparse topk=64] chunk1(pos=11,T=69): hOut(max=%.5f,mean=%.6f,p95=%.5f) logits=%.5f | chunk2(pos=80,T=37): hOut(max=%.5f,mean=%.6f,p95=%.5f) logits=%.5f",
                hDiff1, hMean1, hTok1.p95, lgDiff1, hDiff2, hMean2, hTok2.p95, lgDiff2
            )
        )
        #expect(hMean1 < 0.015)
        #expect(hTok1.p95 < 0.05)
        #expect(lgDiff1 < 0.06)
        #expect(hMean2 < 0.015)
        #expect(hTok2.p95 < 0.05)
        #expect(lgDiff2 < 0.06)

        m5_target_prefill_release(model.target)
    }

    /// Verifies BF16 KV cache mode (`fp8_kv = false`) for both target DSA (dense + sparse) and MTP KV prefill.
    @Test
    func bf16KVPrefillParity() throws {
        let model = try SyntheticMistral5(fp8KV: false, indexTopK: 64, seed: 0x5005)
        let refArena = try model.makeArena(nPages: 48, bypassBytes: 20 << 20, quotaBytes: 72_000_000, prewarmHot: false)
        let batArena = try model.makeArena(nPages: 16, bypassBytes: 20 << 20, quotaBytes: 8_000_000, prewarmHot: true)
        defer {
            m5_target_suspend_residency(model.target)
            arena_destroy(refArena.ring)
            arena_destroy(batArena.ring)
        }

        var rng = SplitMix64(state: 0x6006)
        let tokens = (0..<96).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }
        let T = 73
        let refCache = model.makeCacheSet(capacity: 96)
        let batCache = model.makeCacheSet(capacity: 96)
        let refH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
        let batH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
        let refLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

        try model.runReferencePrefill(
            tokens: tokens, startPos: 0, count: T, cache: refCache, arena: refArena,
            outHidden: refH, outLastLogits: refLg)
        try model.runBatchedPrefill(
            tokens: tokens, startPos: 0, count: T, cache: batCache, arena: batArena,
            outHidden: batH, outLastLogits: batLg)

        #expect(arena_verify_invariants(batArena.ring) == 0)

        let refHVals = refH.bf16Values(count: T * SyntheticMistral5.dim)
        let batHVals = batH.bf16Values(count: T * SyntheticMistral5.dim)
        let hDiff = Self.maxAbsDiff(refHVals, batHVals)
        let hMean = Self.meanAbsDiff(refHVals, batHVals)
        let hTok = Self.perTokenStats(refHVals, batHVals, rows: T, cols: SyntheticMistral5.dim)
        let lgRef = refLg.f32Values(count: SyntheticMistral5.vocab)
        let lgBat = batLg.f32Values(count: SyntheticMistral5.vocab)
        let lgDiff = Self.maxAbsDiff(lgRef, lgBat)
        #expect(Self.argmax(lgRef) == Self.argmax(lgBat))

        // Isolated BF16 m5_mtp_kv_prefill parity (identical refH input)
        let isoCache = model.makeCacheSet(capacity: 96)
        var isoView = isoCache.mtpView
        let shiftedAll = Array(tokens[1..<(T + 1)])
        let isoRc = shiftedAll.withUnsafeBufferPointer { sPtr in
            m5_mtp_kv_prefill(
                model.mtp, UInt32(T), 0, 1, sPtr.baseAddress, LamqPtrView(), refH.view, &isoView)
        }
        try checkMistral5(isoRc, "isolated BF16 m5_mtp_kv_prefill")
        let isoMtpDiff = Self.maxDsaKVDiff(
            refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
            refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
            batK: isoCache.mtpK, batKS: isoCache.mtpKS, batV: isoCache.mtpV, batVS: isoCache.mtpVS,
            batIK: isoCache.mtpIK, batIKS: isoCache.mtpIKS,
            length: T, fp8KV: false
        )

        let dsaDiff = Self.maxDsaKVDiff(
            refK: refCache.dsaK, refKS: refCache.dsaKS, refV: refCache.dsaV, refVS: refCache.dsaVS,
            refIK: refCache.dsaIK, refIKS: refCache.dsaIKS,
            batK: batCache.dsaK, batKS: batCache.dsaKS, batV: batCache.dsaV, batVS: batCache.dsaVS,
            batIK: batCache.dsaIK, batIKS: batCache.dsaIKS,
            length: T, fp8KV: false
        )
        let mtpDiff = Self.maxDsaKVDiff(
            refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
            refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
            batK: batCache.mtpK, batKS: batCache.mtpKS, batV: batCache.mtpV, batVS: batCache.mtpVS,
            batIK: batCache.mtpIK, batIKS: batCache.mtpIKS,
            length: T, fp8KV: false
        )

        // Post-prefill BF16 MTP draft parity at pos = 73
        let refDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let batDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let refDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        try model.runSingleDecode(
            token: tokens[T], pos: T, cache: refCache, arena: refArena,
            outHidden: refDecH, outLogits: refDecLg)
        try model.runSingleDecode(
            token: tokens[T], pos: T, cache: batCache, arena: batArena,
            outHidden: batDecH, outLogits: batDecLg)

        let refDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let batDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
        let refDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        let batDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
        try model.runPostPrefillDraft(
            token: tokens[T + 1], pos: T, hidRow: refDecH, cache: refCache,
            outHidden: refDraftH, outLogits: refDraftLg)
        try model.runPostPrefillDraft(
            token: tokens[T + 1], pos: T, hidRow: batDecH, cache: batCache,
            outHidden: batDraftH, outLogits: batDraftLg)
        let draftLgDiff = Self.maxAbsDiff(
            refDraftLg.f32Values(count: SyntheticMistral5.vocab),
            batDraftLg.f32Values(count: SyntheticMistral5.vocab))
        #expect(
            Self.argmax(refDraftLg.f32Values(count: SyntheticMistral5.vocab))
                == Self.argmax(batDraftLg.f32Values(count: SyntheticMistral5.vocab))
        )

        print(
            String(
                format:
                    "[M5Prefill BF16 topk=64 pos=0 T=73] hOut(max=%.5f,mean=%.6f,p95=%.5f) logits=%.5f dsaKV=(%.5f,%.5f,ikMean=%.6f) isoMtpKV=(%.5f,%.5f,ikMean=%.6f) mtpKV_mean=(%.6f,%.6f,%.6f) draftLogits=%.5f",
                hDiff, hMean, hTok.p95, lgDiff, dsaDiff.kDiff, dsaDiff.vDiff, dsaDiff.ikMean,
                isoMtpDiff.kDiff, isoMtpDiff.vDiff, isoMtpDiff.ikMean,
                mtpDiff.kMean, mtpDiff.vMean, mtpDiff.ikMean, draftLgDiff
            )
        )
        #expect(hMean < 0.015)
        #expect(hTok.p95 < 0.05)
        #expect(lgDiff < 0.06)
        #expect(max(dsaDiff.kDiff, dsaDiff.vDiff) < 0.03)
        #expect(dsaDiff.ikMean < 0.002)
        #expect(max(isoMtpDiff.kDiff, isoMtpDiff.vDiff) < 0.03)
        #expect(isoMtpDiff.ikMean < 0.001)
        #expect(max(mtpDiff.kMean, max(mtpDiff.vMean, mtpDiff.ikMean)) < 0.01)
        #expect(draftLgDiff < 0.15)

        m5_target_prefill_release(model.target)
    }

    // MARK: - Wide Sub-Tiled Prefill (T = 600 & T = 4096 Skewed), Sampled Coarse MTP, & Sparse Block Verification

    /// Verifies multi-subslice prefill parity (`T = 600 = 512 + 88` against `T <= 8` decode reference)
    /// across GDP, sparse DSA (`indexTopK = 64`), Dense FFN, Arena/Resident MoE, and sliced MTP KV prefill,
    /// AND verifies `T = 4096` heavy expert skew (`cnt = 4096 > kPfMaxGpuRoutes` per active expert,
    /// `40` MoE sub-batches crossing descriptor-slot ring) with bounded transient workspace (`<= 380 MiB`).
    @Test
    func wideSubTiledAndSkewedExpertPrefillParity() throws {
        let model = try SyntheticMistral5(fp8KV: true, indexTopK: 64, seed: 0x7007, noTieRouter: true)
        let refArena = try model.makeArena(nPages: 48, bypassBytes: 20 << 20, quotaBytes: 72_000_000, prewarmHot: false)
        let batArena = try model.makeArena(nPages: 16, bypassBytes: 20 << 20, quotaBytes: 8_000_000, prewarmHot: true)
        defer {
            m5_target_suspend_residency(model.target)
            arena_destroy(refArena.ring)
            arena_destroy(batArena.ring)
        }

        // --- Sub-case A: T = 600 (2 causal sub-tiles: 512 + 88, sparse DSA crossing & post-crossing) vs T <= 8 reference ---
        do {
            let T = 600
            var rng = SplitMix64(state: 0x7107)
            let tokens = (0..<(T + 16)).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }
            let refCache = model.makeCacheSet(capacity: T + 16)
            let batCache = model.makeCacheSet(capacity: T + 16)
            let refH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let batH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let refLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

            try model.runReferencePrefill(
                tokens: tokens, startPos: 0, count: T, cache: refCache, arena: refArena,
                outHidden: refH, outLastLogits: refLg)
            try model.runBatchedPrefill(
                tokens: tokens, startPos: 0, count: T, cache: batCache, arena: batArena,
                outHidden: batH, outLastLogits: batLg)

            #expect(arena_verify_invariants(batArena.ring) == 0)

            let refHVals = refH.bf16Values(count: T * SyntheticMistral5.dim)
            let batHVals = batH.bf16Values(count: T * SyntheticMistral5.dim)
            let hDiff = Self.maxAbsDiff(refHVals, batHVals)
            let hMean = Self.meanAbsDiff(refHVals, batHVals)
            let refLogits = refLg.f32Values(count: SyntheticMistral5.vocab)
            let batLogits = batLg.f32Values(count: SyntheticMistral5.vocab)
            let lgDiff = Self.maxAbsDiff(refLogits, batLogits)
            #expect(Self.argmax(refLogits) == Self.argmax(batLogits))

            let winElems = 3 * SyntheticMistral5.linearHeads * 704
            let stElems = SyntheticMistral5.linearHeads * 128 * 64
            let winDiff = max(
                Self.maxAbsDiff(
                    refCache.gdpWindows[0].bf16Values(count: winElems),
                    batCache.gdpWindows[0].bf16Values(count: winElems)),
                Self.maxAbsDiff(
                    refCache.gdpWindows[1].bf16Values(count: winElems),
                    batCache.gdpWindows[1].bf16Values(count: winElems))
            )
            let stDiff = max(
                Self.maxAbsDiff(
                    refCache.gdpStates[0].f32Values(count: stElems),
                    batCache.gdpStates[0].f32Values(count: stElems)),
                Self.maxAbsDiff(
                    refCache.gdpStates[1].f32Values(count: stElems),
                    batCache.gdpStates[1].f32Values(count: stElems))
            )
            let dsaDiff = Self.maxDsaKVDiff(
                refK: refCache.dsaK, refKS: refCache.dsaKS, refV: refCache.dsaV, refVS: refCache.dsaVS,
                refIK: refCache.dsaIK, refIKS: refCache.dsaIKS,
                batK: batCache.dsaK, batKS: batCache.dsaKS, batV: batCache.dsaV, batVS: batCache.dsaVS,
                batIK: batCache.dsaIK, batIKS: batCache.dsaIKS,
                length: T, fp8KV: true
            )
            let mtpDiff = Self.maxDsaKVDiff(
                refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
                refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
                batK: batCache.mtpK, batKS: batCache.mtpKS, batV: batCache.mtpV, batVS: batCache.mtpVS,
                batIK: batCache.mtpIK, batIKS: batCache.mtpIKS,
                length: T, fp8KV: true
            )

            // Post-prefill decode & MTP draft at pos = 600
            let refDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let batDecH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let refDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batDecLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            try model.runSingleDecode(
                token: tokens[T], pos: T, cache: refCache, arena: refArena,
                outHidden: refDecH, outLogits: refDecLg)
            try model.runSingleDecode(
                token: tokens[T], pos: T, cache: batCache, arena: batArena,
                outHidden: batDecH, outLogits: batDecLg)
            let decLgDiff = Self.maxAbsDiff(
                refDecLg.f32Values(count: SyntheticMistral5.vocab),
                batDecLg.f32Values(count: SyntheticMistral5.vocab))
            #expect(
                Self.argmax(refDecLg.f32Values(count: SyntheticMistral5.vocab))
                    == Self.argmax(batDecLg.f32Values(count: SyntheticMistral5.vocab))
            )

            let refDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let batDraftH = AlignedBuffer(byteCount: SyntheticMistral5.dim * 2)
            let refDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let batDraftLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            try model.runPostPrefillDraft(
                token: tokens[T + 1], pos: T, hidRow: refDecH, cache: refCache,
                outHidden: refDraftH, outLogits: refDraftLg)
            try model.runPostPrefillDraft(
                token: tokens[T + 1], pos: T, hidRow: batDecH, cache: batCache,
                outHidden: batDraftH, outLogits: batDraftLg)
            let draftLgDiff = Self.maxAbsDiff(
                refDraftLg.f32Values(count: SyntheticMistral5.vocab),
                batDraftLg.f32Values(count: SyntheticMistral5.vocab))
            #expect(
                Self.argmax(refDraftLg.f32Values(count: SyntheticMistral5.vocab))
                    == Self.argmax(batDraftLg.f32Values(count: SyntheticMistral5.vocab))
            )

            // Also verify sliced m5_mtp_kv_prefill (512 + 88) in isolation on identical refH input
            let isoCache = model.makeCacheSet(capacity: T + 16)
            var isoView = isoCache.mtpView
            let shiftedAll = Array(tokens[1..<(T + 1)])
            let isoRc = shiftedAll.withUnsafeBufferPointer { sPtr in
                m5_mtp_kv_prefill(
                    model.mtp, UInt32(T), 0, 1, sPtr.baseAddress, LamqPtrView(), refH.view, &isoView)
            }
            try checkMistral5(isoRc, "isolated sliced m5_mtp_kv_prefill T=600")
            let isoMtpDiff = Self.maxDsaKVDiff(
                refK: refCache.mtpK, refKS: refCache.mtpKS, refV: refCache.mtpV, refVS: refCache.mtpVS,
                refIK: refCache.mtpIK, refIKS: refCache.mtpIKS,
                batK: isoCache.mtpK, batKS: isoCache.mtpKS, batV: isoCache.mtpV, batVS: isoCache.mtpVS,
                batIK: isoCache.mtpIK, batIKS: isoCache.mtpIKS,
                length: T, fp8KV: true
            )

            print(
                String(
                    format:
                        "[M5Prefill SubTile T=600 (512+88) sparse topk=64] hOut(max=%.5f,mean=%.6f) logits=%.5f decLogits=%.5f draftLogits=%.5f gdpWin=%.5f gdpState=%.5f dsaKV_mean=(%.6f,%.6f,%.6f) mtpKV_mean=(%.6f,%.6f,%.6f) isoMtpKV_mean=(%.6f,%.6f,%.6f)",
                    hDiff, hMean, lgDiff, decLgDiff, draftLgDiff, winDiff, stDiff,
                    dsaDiff.kMean, dsaDiff.vMean, dsaDiff.ikMean,
                    mtpDiff.kMean, mtpDiff.vMean, mtpDiff.ikMean,
                    isoMtpDiff.kMean, isoMtpDiff.vMean, isoMtpDiff.ikMean
                )
            )
            #expect(hDiff < 0.08)
            #expect(hMean < 0.01)
            #expect(lgDiff < 0.05)
            #expect(decLgDiff < 0.05)
            #expect(draftLgDiff < 0.25)
            #expect(winDiff < 0.03)
            #expect(stDiff < 0.002)
            #expect(max(dsaDiff.kMean, max(dsaDiff.vMean, dsaDiff.ikMean)) < 0.002)
            #expect(max(mtpDiff.kMean, max(mtpDiff.vMean, mtpDiff.ikMean)) < 0.01)
            #expect(max(isoMtpDiff.kMean, max(isoMtpDiff.vMean, isoMtpDiff.ikMean)) < 0.001)
            m5_target_prefill_release(model.target)
        }

        // --- Sub-case B: T = 4096 heavy skew (all 10 active experts have cnt = 4096 > 1024, 40 sub-batches!) ---
        do {
            let T = 4096
            var rng = SplitMix64(state: 0x7409)
            let tokens = (0..<(T + 8)).map { _ in rng.nextU32() % UInt32(SyntheticMistral5.vocab) }
            let chunkCache = model.makeCacheSet(capacity: T + 8)
            let wideCache = model.makeCacheSet(capacity: T + 8)
            let chunkH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let wideH = AlignedBuffer(byteCount: T * SyntheticMistral5.dim * 2)
            let chunkLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)
            let wideLg = AlignedBuffer(byteCount: SyntheticMistral5.vocab * 4)

            // Reference: 8 x 512-token batched chunks
            let rowBytes = SyntheticMistral5.dim * 2
            let tmpH = AlignedBuffer(byteCount: 512 * rowBytes)
            for s in stride(from: 0, to: T, by: 512) {
                let isLast = (s + 512 == T)
                try model.runBatchedPrefill(
                    tokens: tokens, startPos: s, count: 512, cache: chunkCache, arena: refArena,
                    outHidden: tmpH, outLastLogits: isLast ? chunkLg : nil)
                (chunkH.pointer + s * rowBytes).copyMemory(from: tmpH.pointer, byteCount: 512 * rowBytes)
            }
            m5_target_prefill_release(model.target)

            // Wide single call: T = 4096 (8 sub-tiles, 40,960 routes, 40 MoE sub-batches, cnt = 4096 per expert!)
            try model.runBatchedPrefill(
                tokens: tokens, startPos: 0, count: T, cache: wideCache, arena: batArena,
                outHidden: wideH, outLastLogits: wideLg)
            #expect(arena_verify_invariants(batArena.ring) == 0)

            let peakBytes = m5_target_prefill_peak_bytes(model.target)
            let refHVals = chunkH.bf16Values(count: T * SyntheticMistral5.dim)
            let batHVals = wideH.bf16Values(count: T * SyntheticMistral5.dim)
            let hDiff = Self.maxAbsDiff(refHVals, batHVals)
            let hMean = Self.meanAbsDiff(refHVals, batHVals)
            let lgDiff = Self.maxAbsDiff(
                chunkLg.f32Values(count: SyntheticMistral5.vocab),
                wideLg.f32Values(count: SyntheticMistral5.vocab))
            #expect(
                Self.argmax(chunkLg.f32Values(count: SyntheticMistral5.vocab))
                    == Self.argmax(wideLg.f32Values(count: SyntheticMistral5.vocab))
            )

            let winElems = 3 * SyntheticMistral5.linearHeads * 704
            let stElems = SyntheticMistral5.linearHeads * 128 * 64
            let winDiff = max(
                Self.maxAbsDiff(
                    chunkCache.gdpWindows[0].bf16Values(count: winElems),
                    wideCache.gdpWindows[0].bf16Values(count: winElems)),
                Self.maxAbsDiff(
                    chunkCache.gdpWindows[1].bf16Values(count: winElems),
                    wideCache.gdpWindows[1].bf16Values(count: winElems))
            )
            let stDiff = max(
                Self.maxAbsDiff(
                    chunkCache.gdpStates[0].f32Values(count: stElems),
                    wideCache.gdpStates[0].f32Values(count: stElems)),
                Self.maxAbsDiff(
                    chunkCache.gdpStates[1].f32Values(count: stElems),
                    wideCache.gdpStates[1].f32Values(count: stElems))
            )
            let mtpDiff = Self.maxDsaKVDiff(
                refK: chunkCache.mtpK, refKS: chunkCache.mtpKS, refV: chunkCache.mtpV, refVS: chunkCache.mtpVS,
                refIK: chunkCache.mtpIK, refIKS: chunkCache.mtpIKS,
                batK: wideCache.mtpK, batKS: wideCache.mtpKS, batV: wideCache.mtpV, batVS: wideCache.mtpVS,
                batIK: wideCache.mtpIK, batIKS: wideCache.mtpIKS,
                length: T, fp8KV: true
            )

            print(
                String(
                    format:
                        "[M5Prefill Wide Skew T=4096 (cnt=4096/exp, 40 sub-batches)] hOut(max=%.5f,mean=%.6f) logits=%.5f gdpWin=%.5f gdpState=%.5f mtpKV_mean=(%.6f,%.6f,%.6f) peakMiB=%.2f",
                    hDiff, hMean, lgDiff, winDiff, stDiff,
                    mtpDiff.kMean, mtpDiff.vMean, mtpDiff.ikMean,
                    Double(peakBytes) / (1024.0 * 1024.0)
                )
            )
            #expect(peakBytes > 0)
            #expect(peakBytes <= 380 * 1024 * 1024)
            #expect(hDiff < 0.02)
            #expect(hMean < 0.001)
            #expect(lgDiff < 0.02)
            #expect(winDiff < 0.005)
            #expect(stDiff < 0.0005)
            #expect(max(mtpDiff.kMean, max(mtpDiff.vMean, mtpDiff.ikMean)) < 0.0005)

            m5_target_prefill_release(model.target)
            #expect(m5_target_prefill_hout_ptr(model.target) == 0)
        }
    }

    /// Helper: build a realistic Gaussian Cert5p1LM6 descriptor (`V` rows, `K = 3072`) with exact
    /// 5+1 bitplane packing and per-row L2 radii.
    private static func makeSyntheticCert5p1Head(
        vocab: Int,
        cols: Int,
        scaleBase: Float,
        rng: inout SplitMix64,
        alloc: (Int) -> AlignedBuffer
    ) -> (desc: M5LinearDesc, scales: AlignedBuffer, radii: AlignedBuffer) {
        precondition(cols % 1024 == 0)
        let nGroups = cols / 32
        let hi5WordsPerRow = nGroups * 5

        // Unit-RMS Gaussian-like 64-entry FP16 codebook spanning [-2.8, +2.8]
        let book = alloc(64 * 2)
        let bp = book.pointer.assumingMemoryBound(to: UInt16.self)
        var bookF32 = [Float](repeating: 0, count: 64)
        for i in 0..<64 {
            // Inverse-CDF-like symmetric grid with rms ~ 1.0
            let u = (Float(i) + 0.5) / 64.0
            let t = 2.0 * u - 1.0
            let v = t * (1.25 + 1.55 * t * t)
            bookF32[i] = v
        }
        let rms = sqrt(bookF32.reduce(0) { $0 + $1 * $1 } / 64.0)
        for i in 0..<64 {
            bookF32[i] /= rms
            bp[i] = floatToF16Bits(bookF32[i])
        }
        var halfRadSq = [Float](repeating: 0, count: 32)
        for h in 0..<32 {
            let r = 0.5 * abs(bookF32[2 * h + 1] - bookF32[2 * h])
            halfRadSq[h] = r * r
        }

        let hi5 = alloc(vocab * hi5WordsPerRow * 4)
        let lo1 = alloc(vocab * nGroups * 4)
        let scales = alloc(vocab * 2)
        let radii = alloc(vocab * 2)
        let hi5Ptr = hi5.pointer.assumingMemoryBound(to: UInt32.self)
        let lo1Ptr = lo1.pointer.assumingMemoryBound(to: UInt32.self)
        let scPtr = scales.pointer.assumingMemoryBound(to: UInt16.self)
        let r2Ptr = radii.pointer.assumingMemoryBound(to: UInt16.self)

        for row in 0..<vocab {
            let sc = rng.nextFloat(scaleBase * 0.82, scaleBase * 1.18)
            let scF16 = Float(Float16(sc))
            scPtr[row] = floatToF16Bits(scF16)
            var radSqSum: Float = 0
            for g in 0..<nGroups {
                var mask: UInt32 = 0
                var words: (UInt32, UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0, 0)
                for j in 0..<32 {
                    // Bell-shaped code index (sum of 4 uniforms -> realistic Gaussian weight distribution)
                    let uSum = (rng.nextU32() & 15) + (rng.nextU32() & 15) + (rng.nextU32() & 15) + (rng.nextU32() & 15)
                    let code = min(63, uSum)
                    let h = code >> 1
                    radSqSum += halfRadSq[Int(h)]
                    mask |= (code & 1) << j
                    let bitPos = j * 5
                    let wi = bitPos >> 5
                    let sh = bitPos & 31
                    func orWord(_ idx: Int, _ val: UInt32) {
                        switch idx {
                        case 0: words.0 |= val
                        case 1: words.1 |= val
                        case 2: words.2 |= val
                        case 3: words.3 |= val
                        default: words.4 |= val
                        }
                    }
                    orWord(wi, h << sh)
                    if sh > 27 { orWord(wi + 1, h >> (32 - sh)) }
                }
                let base = row * hi5WordsPerRow + g * 5
                hi5Ptr[base + 0] = words.0
                hi5Ptr[base + 1] = words.1
                hi5Ptr[base + 2] = words.2
                hi5Ptr[base + 3] = words.3
                hi5Ptr[base + 4] = words.4
                lo1Ptr[row * nGroups + g] = mask
            }
            let r2 = sqrt(radSqSum) * abs(scF16) * 1.002
            r2Ptr[row] = floatToF16Bits(r2)
        }

        let signsVec = Mistral5WeightTables.signs(count: cols, seed: 1)
        let signs = alloc(cols * 4)
        signsVec.withUnsafeBytes {
            signs.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }

        var seeds: [UInt32] = Array(0..<UInt32(min(64, vocab)))
        if vocab > 1192 { seeds.append(contentsOf: 1000..<1192) }
        let seedBuf = alloc(seeds.count * 4)
        seeds.withUnsafeBytes {
            seedBuf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }

        var desc = M5LinearDesc()
        desc.kind = Int32(M5_LIN_CERT5P1.rawValue)
        desc.M = UInt32(vocab)
        desc.K = UInt32(cols)
        desc.aux2 = UInt32(seeds.count)
        desc.w0 = hi5.view
        desc.w1 = lo1.view
        desc.w2 = scales.view
        desc.w3 = book.view
        desc.w4 = signs.view
        desc.w5 = radii.view
        desc.w6 = seedBuf.view
        return (desc, scales, radii)
    }

    /// Verifies `m5_mtp_step_fused_kv` in sampled mode (`score_mode == 3`, `temp = 0.7, top_p = 0.95`)
    /// executes cleanly through `p_mtp_c5_coarse_k1024` across BOTH Pass 1A (hot `0..<4096`) and
    /// Pass 1B (tail `4096..<8192`) with ZERO fallback overflow and preserves >= 99.5% of target mass,
    /// whether the peak token lives in static seeds, non-seed hot rows, or tail rows.
    @Test
    func sampledMtpCoarseZeroOverflowAndParity() throws {
        var rng = SplitMix64(state: 0x8008)
        var owned: [AlignedBuffer] = []
        func alloc(_ bytes: Int) -> AlignedBuffer {
            let b = AlignedBuffer(byteCount: bytes)
            owned.append(b)
            return b
        }
        func makeBF16(_ count: Int, lo: Float, hi: Float) -> AlignedBuffer {
            let b = alloc(count * 2)
            let p = b.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { p[i] = Self.floatToBF16(rng.nextFloat(lo, hi)) }
            return b
        }
        func makeBF16Lin(_ m: Int, _ k: Int, scale: Float? = nil) -> M5LinearDesc {
            let s = scale ?? (0.25 / sqrt(Float(k)))
            var l = M5LinearDesc()
            l.kind = Int32(M5_LIN_BF16.rawValue)
            l.M = UInt32(m)
            l.K = UInt32(k)
            l.w0 = makeBF16(m * k, lo: -s, hi: s).view
            return l
        }

        let dim = 3072
        let vocab = 8192
        let certHead = Self.makeSyntheticCert5p1Head(
            vocab: vocab, cols: dim, scaleBase: 0.017, rng: &rng, alloc: alloc)

        let onesNorm = alloc(dim * 2)
        do {
            let p = onesNorm.pointer.assumingMemoryBound(to: UInt16.self)
            // Realistic final norm scale (~1.94 -> ||x||_2 ~ 107)
            for i in 0..<dim { p[i] = Self.floatToBF16(rng.nextFloat(1.6, 2.2)) }
        }
        let embed = makeBF16(64 * dim, lo: -0.5, hi: 0.5)
        let hidIn = makeBF16(dim, lo: -0.5, hi: 0.5)

        let mtpBiases = alloc(512 * 4)
        do {
            let p = mtpBiases.pointer.assumingMemoryBound(to: Float.self)
            for e in 0..<512 { p[e] = e < 12 ? (100.0 + Float(e) * 0.25) : -100.0 }
        }
        let rtr2RecBytes = Int(Mistral5Config.recordBytes[4])
        let mtpBank = alloc(12 * rtr2RecBytes)
        let bookArr = (0..<4096).map { _ in Self.floatToF16Bits(rng.nextFloat(-0.5, 0.5)) }
        let fiber = Mistral5WeightTables.fiber128(bookArr)
        let fiberBuf = alloc(fiber.count * 2)
        fiber.withUnsafeBytes { fiberBuf.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let signs768 = alloc(768 * 4)
        Mistral5WeightTables.signs(count: 768, seed: 0).withUnsafeBytes {
            signs768.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        let signs4096 = alloc(4096 * 4)
        Mistral5WeightTables.signs(count: 4096, seed: 0).withUnsafeBytes {
            signs4096.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }

        var desc = M5MtpDesc()
        desc.dim = UInt32(dim)
        desc.heads = 16
        desc.head_dim = 256
        desc.index_heads = 4
        desc.index_dim = 128
        desc.index_topk = 2048
        desc.experts = 512
        desc.top_k = 10
        desc.latent = 768
        desc.expert_hidden = 4096
        desc.fp8_kv = 1
        desc.fp8_index = 1
        desc.norm_eps = 1e-5
        desc.index_eps = 1e-6
        desc.mtp_norm_e = onesNorm.view
        desc.mtp_norm_h = onesNorm.view
        desc.mtp_linear = makeBF16Lin(dim, 2 * dim)
        desc.mtp_norm = onesNorm.view
        desc.attn_norm = onesNorm.view
        desc.wq = makeBF16Lin(16 * 256, dim)
        desc.kv = makeBF16Lin(512, dim)
        desc.wo = makeBF16Lin(dim, 16 * 256)
        desc.idx_k_norm_w = makeBF16(128, lo: 0.8, hi: 1.2).view
        desc.idx_k_norm_b = makeBF16(128, lo: -0.05, hi: 0.05).view
        desc.idx_q_norm_w = makeBF16(dim, lo: 0.8, hi: 1.2).view
        desc.idx_q_norm_b = makeBF16(dim, lo: -0.05, hi: 0.05).view
        desc.idx_wk = makeBF16Lin(128, dim)
        desc.idx_wq_b = makeBF16Lin(4 * 128, dim)
        desc.idx_weights_proj = makeBF16(4 * dim, lo: -0.04, hi: 0.04).view
        desc.shortcut_pre_norm = onesNorm.view
        desc.gate = makeBF16Lin(512, dim)
        desc.router_biases = mtpBiases.view
        desc.down_proj = makeBF16Lin(768, dim)
        desc.routed_norm = makeBF16(768, lo: 0.8, hi: 1.2).view
        desc.up_proj = makeBF16Lin(dim, 768)
        desc.ffn_norm = onesNorm.view
        desc.sh_w1 = makeBF16Lin(4096, dim)
        desc.sh_w2 = makeBF16Lin(dim, 4096)
        desc.expert_is_mxfp4 = 0
        desc.expert_bank = mtpBank.view
        desc.fiber128_rtr2 = fiberBuf.view
        desc.signs_768 = signs768.view
        desc.signs_4096 = signs4096.view
        desc.hot_embed_rows = 64
        desc.hot_embed_table = embed.view
        desc.draft_vocab_size = UInt32(vocab)
        desc.draft_head = certHead.desc
        desc.full_lm_head = certHead.desc

        let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
        let mistral = try MetalRuntime.shaderSource("mistral5_kernels.metal")
        var err = [CChar](repeating: 0, count: 8192)
        let errCap = err.count
        guard let mtp = m5_mtp_create(nil, common, mistral, &desc, &err, errCap) else {
            let detail = String(decoding: err.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            Issue.record("m5_mtp_create failed: \(detail)")
            return
        }
        defer { m5_mtp_destroy(mtp) }

        let cap = 16
        let cK = alloc(cap * 256), cKS = alloc(cap * 2), cV = alloc(cap * 256), cVS = alloc(cap * 2)
        let cIK = alloc(cap * 128), cIKS = alloc(cap)
        var cache = M5DsaCacheViews(
            k: cK.view, k_scale: cKS.view, v: cV.view, v_scale: cVS.view,
            ik: cIK.view, ik_scale: cIKS.view, cap: UInt32(cap)
        )
        let fullLogits = alloc(vocab * 4)
        let tokIds: [UInt32] = [7]

        // Baseline full-vocab logits (score_mode = 2) to find positive-dot candidate rows in each region.
        let baseRc = tokIds.withUnsafeBufferPointer { tp in
            m5_mtp_step_fused_kv(
                mtp, 1, 0, 1, tp.baseAddress, LamqPtrView(), hidIn.view, &cache,
                LamqPtrView(), 2, fullLogits.view, nil, nil, 0, nil, 1.0, nil, 0.0
            )
        }
        try checkMistral5(baseRc, "baseline full-vocab MTP step")
        let baseVals = fullLogits.f32Values(count: vocab)

        // Pick one strong positive row in each of 3 regions: static seeds (0..63), hot non-seed (2048..4095), tail (4096..8191).
        func bestIn(_ range: Range<Int>) -> Int {
            range.max(by: { baseVals[$0] < baseVals[$1] })!
        }
        let regions: [(name: String, row: Int)] = [
            ("seed", bestIn(0..<64)),
            ("hot", bestIn(2048..<4096)),
            ("tail", bestIn(4096..<vocab)),
        ]
        let secondaryHot = bestIn(1200..<2048)

        let scPtr = certHead.scales.pointer.assumingMemoryBound(to: UInt16.self)
        let r2Ptr = certHead.radii.pointer.assumingMemoryBound(to: UInt16.self)
        let origSc = Array(UnsafeBufferPointer(start: scPtr, count: vocab))
        let origR2 = Array(UnsafeBufferPointer(start: r2Ptr, count: vocab))

        let temp: Float = 0.7
        let topP: Float = 0.95
        let draftMargin: Float = -max(6.0, 9.0 * temp) // -6.3

        for region in regions {
            // Restore original scales/radii, then boost the chosen region's winner to ~22.0 and secondary to ~20.8.
            for i in 0..<vocab { scPtr[i] = origSc[i]; r2Ptr[i] = origR2[i] }
            let mult1 = max(1.0, 22.0 / max(0.5, baseVals[region.row]))
            let mult2 = max(1.0, 20.8 / max(0.5, baseVals[secondaryHot]))
            scPtr[region.row] = Self.floatToF16Bits(Float(Float16(bitPattern: origSc[region.row])) * mult1)
            r2Ptr[region.row] = Self.floatToF16Bits(Float(Float16(bitPattern: origR2[region.row])) * mult1)
            scPtr[secondaryHot] = Self.floatToF16Bits(Float(Float16(bitPattern: origSc[secondaryHot])) * mult2)
            r2Ptr[secondaryHot] = Self.floatToF16Bits(Float(Float16(bitPattern: origR2[secondaryHot])) * mult2)

            // Reference full logits (score_mode = 2)
            let refRc = tokIds.withUnsafeBufferPointer { tp in
                m5_mtp_step_fused_kv(
                    mtp, 1, 0, 1, tp.baseAddress, LamqPtrView(), hidIn.view, &cache,
                    LamqPtrView(), 2, fullLogits.view, nil, nil, 0, nil, 1.0, nil, 0.0
                )
            }
            try checkMistral5(refRc, "ref full MTP \(region.name)")
            let refLg = fullLogits.f32Values(count: vocab)
            let refMax = refLg.max()!
            var refItems = (0..<vocab).map { (id: $0, logit: refLg[$0], w: Double(exp((refLg[$0] - refMax) / temp))) }
            refItems.sort { $0.logit != $1.logit ? $0.logit > $1.logit : $0.id < $1.id }
            let zAll = refItems.reduce(0.0) { $0 + $1.w }
            var cs = 0.0
            var keepRef: [Int: Double] = [:]
            var zKeep = 0.0
            for (idx, it) in refItems.enumerated() {
                if idx > 0 && cs > Double(topP) * zAll { break }
                cs += it.w
                keepRef[it.id] = it.w
                zKeep += it.w
            }
            for k in keepRef.keys { keepRef[k]! /= zKeep }

            // Sampled coarse filter path (score_mode = 3)
            let cRc = tokIds.withUnsafeBufferPointer { tp in
                m5_mtp_step_fused_kv(
                    mtp, 1, 0, 1, tp.baseAddress, LamqPtrView(), hidIn.view, &cache,
                    LamqPtrView(), 3, LamqPtrView(), nil, nil, 0, nil, 1.0, nil, draftMargin
                )
            }
            try checkMistral5(cRc, "coarse sampled MTP \(region.name)")

            let c5Ok = m5_mtp_last_c5_sampled_ok(mtp)
            let c5Cnt = m5_mtp_last_c5_cnt(mtp)

            var cfg = LamqSampleCfg(
                T: 1, V: UInt32(vocab), temp: temp, min_p: 0, top_p: topP, top_k: 1024, flags: 4, n_parts: 64
            )
            var uVal: Float = 0.25
            var tokOut: UInt32 = 0
            var probOut: Float = 0
            var qCnt: UInt32 = 0
            var qIds = [UInt32](repeating: 0, count: 1024)
            var qProbs = [Float](repeating: 0, count: 1024)
            let sRc = m5_mtp_sample_scratch(mtp, &cfg, &uVal, &tokOut, &probOut, &qCnt, &qIds, &qProbs)
            try checkMistral5(sRc, "m5_mtp_sample_scratch \(region.name)")

            var qMap: [Int: Double] = [:]
            for i in 0..<Int(qCnt) { qMap[Int(qIds[i])] = Double(qProbs[i]) }
            let unionKeys = Set(keepRef.keys).union(qMap.keys)
            var l1 = 0.0
            for k in unionKeys { l1 += abs((keepRef[k] ?? 0.0) - (qMap[k] ?? 0.0)) }
            let massCovered = keepRef.reduce(0.0) { $0 + (qMap[$1.key] != nil ? $1.value : 0.0) }

            print(
                String(
                    format:
                        "[M5MTP Coarse %@] c5_ok=%d surv_cnt=%u q_cnt=%u mass=%.4f%% L1=%.6f top1_match=%@",
                    region.name, c5Ok, c5Cnt, qCnt, massCovered * 100.0, l1,
                    (qMap.max(by: { $0.value < $1.value })?.key == refItems[0].id) ? "true" : "false"
                )
            )
            #expect(c5Ok == 1)
            #expect(c5Cnt > 0 && c5Cnt < 256)
            #expect(qCnt > 0 && qCnt <= 1024)
            #expect(massCovered >= 0.995)
            #expect(l1 < 0.01)
            #expect(qMap.max(by: { $0.value < $1.value })?.key == refItems[0].id)
        }

        // Sub-case D: Multi-modal high-entropy distribution spanning BOTH hot (0..<4096) and tail (4096..<8192)
        // with low static seed_max, proving Pass 1A -> Tighten #1 -> Pass 1B -> Tighten #2 -> Refine-Tight
        // preserves >= 99.5% mass with < 256 survivors and ZERO fallback overflow.
        do {
            for i in 0..<vocab { scPtr[i] = origSc[i]; r2Ptr[i] = origR2[i] }
            let hotTops = (2048..<4096).sorted { baseVals[$0] > baseVals[$1] }.prefix(6)
            let tailTops = (4096..<vocab).sorted { baseVals[$0] > baseVals[$1] }.prefix(6)
            for (idx, row) in hotTops.enumerated() {
                let targetLg = 19.5 - Float(idx) * 0.45
                let mult = max(1.0, targetLg / max(0.5, baseVals[row]))
                scPtr[row] = Self.floatToF16Bits(Float(Float16(bitPattern: origSc[row])) * mult)
                r2Ptr[row] = Self.floatToF16Bits(Float(Float16(bitPattern: origR2[row])) * mult)
            }
            for (idx, row) in tailTops.enumerated() {
                let targetLg = 20.5 - Float(idx) * 0.40
                let mult = max(1.0, targetLg / max(0.5, baseVals[row]))
                scPtr[row] = Self.floatToF16Bits(Float(Float16(bitPattern: origSc[row])) * mult)
                r2Ptr[row] = Self.floatToF16Bits(Float(Float16(bitPattern: origR2[row])) * mult)
            }

            let refRc = tokIds.withUnsafeBufferPointer { tp in
                m5_mtp_step_fused_kv(
                    mtp, 1, 0, 1, tp.baseAddress, LamqPtrView(), hidIn.view, &cache,
                    LamqPtrView(), 2, fullLogits.view, nil, nil, 0, nil, 1.0, nil, 0.0
                )
            }
            try checkMistral5(refRc, "ref full MTP multimodal")
            let refLg = fullLogits.f32Values(count: vocab)
            let refMax = refLg.max()!
            var refItems = (0..<vocab).map { (id: $0, logit: refLg[$0], w: Double(exp((refLg[$0] - refMax) / temp))) }
            refItems.sort { $0.logit != $1.logit ? $0.logit > $1.logit : $0.id < $1.id }
            let zAll = refItems.reduce(0.0) { $0 + $1.w }
            var cs = 0.0
            var keepRef: [Int: Double] = [:]
            var zKeep = 0.0
            for (idx, it) in refItems.enumerated() {
                if idx > 0 && cs > Double(topP) * zAll { break }
                cs += it.w
                keepRef[it.id] = it.w
                zKeep += it.w
            }
            for k in keepRef.keys { keepRef[k]! /= zKeep }

            let cRc = tokIds.withUnsafeBufferPointer { tp in
                m5_mtp_step_fused_kv(
                    mtp, 1, 0, 1, tp.baseAddress, LamqPtrView(), hidIn.view, &cache,
                    LamqPtrView(), 3, LamqPtrView(), nil, nil, 0, nil, 1.0, nil, draftMargin
                )
            }
            try checkMistral5(cRc, "coarse sampled MTP multimodal")
            let c5Ok = m5_mtp_last_c5_sampled_ok(mtp)
            let c5Cnt = m5_mtp_last_c5_cnt(mtp)

            var cfg = LamqSampleCfg(
                T: 1, V: UInt32(vocab), temp: temp, min_p: 0, top_p: topP, top_k: 1024, flags: 4, n_parts: 64
            )
            var uVal: Float = 0.42
            var tokOut: UInt32 = 0
            var probOut: Float = 0
            var qCnt: UInt32 = 0
            var qIds = [UInt32](repeating: 0, count: 1024)
            var qProbs = [Float](repeating: 0, count: 1024)
            let sRc = m5_mtp_sample_scratch(mtp, &cfg, &uVal, &tokOut, &probOut, &qCnt, &qIds, &qProbs)
            try checkMistral5(sRc, "m5_mtp_sample_scratch multimodal")

            var qMap: [Int: Double] = [:]
            for i in 0..<Int(qCnt) { qMap[Int(qIds[i])] = Double(qProbs[i]) }
            let unionKeys = Set(keepRef.keys).union(qMap.keys)
            var l1 = 0.0
            for k in unionKeys { l1 += abs((keepRef[k] ?? 0.0) - (qMap[k] ?? 0.0)) }
            let massCovered = keepRef.reduce(0.0) { $0 + (qMap[$1.key] != nil ? $1.value : 0.0) }

            print(
                String(
                    format:
                        "[M5MTP Coarse multimodal] c5_ok=%d surv_cnt=%u q_cnt=%u mass=%.4f%% L1=%.6f top1_match=%@",
                    c5Ok, c5Cnt, qCnt, massCovered * 100.0, l1,
                    (qMap.max(by: { $0.value < $1.value })?.key == refItems[0].id) ? "true" : "false"
                )
            )
            #expect(c5Ok == 1)
            #expect(c5Cnt > 0 && c5Cnt < 256)
            #expect(qCnt >= 6 && qCnt <= 1024)
            #expect(massCovered >= 0.995)
            #expect(l1 < 0.01)
            #expect(qMap.max(by: { $0.value < $1.value })?.key == refItems[0].id)
        }
    }

    /// Verifies Lossless Block Verification (`draft_mode == 1`) in `m5_target_verify_scratch`'s
    /// CPU sparse Cert5p1 path (`eng->last_c5_sampled_ok == true`):
    /// - Acceptance rate for `K = 2` matches `reach[2] = min(1, (p_0/q_0)*(p_1/q_1))` (`~0.90`),
    ///   strictly beating token-by-token Leviathan SD (`0.50`).
    /// - Marginal token-0 and conditional token-1 distributions match exact target `p_0, p_1` losslessly.
    @Test
    func targetSparseCert5p1BlockVerification() throws {
        var rng = SplitMix64(state: 0x9009)
        var owned: [AlignedBuffer] = []
        func alloc(_ bytes: Int) -> AlignedBuffer {
            let b = AlignedBuffer(byteCount: bytes)
            owned.append(b)
            return b
        }
        func makeBF16(_ count: Int, lo: Float, hi: Float) -> AlignedBuffer {
            let b = alloc(count * 2)
            let p = b.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { p[i] = Self.floatToBF16(rng.nextFloat(lo, hi)) }
            return b
        }
        func makeBF16Lin(_ m: Int, _ k: Int, scale: Float? = nil) -> M5LinearDesc {
            let s = scale ?? (0.20 / sqrt(Float(k)))
            var l = M5LinearDesc()
            l.kind = Int32(M5_LIN_BF16.rawValue)
            l.M = UInt32(m)
            l.K = UInt32(k)
            l.w0 = makeBF16(m * k, lo: -s, hi: s).view
            return l
        }

        let dim = 3072
        let vocab = 256
        let linearHeads = 4
        let certHead = Self.makeSyntheticCert5p1Head(
            vocab: vocab, cols: dim, scaleBase: 0.020, rng: &rng, alloc: alloc)

        let onesNorm = alloc(dim * 2)
        do {
            let p = onesNorm.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<dim { p[i] = Self.floatToBF16(1.0) }
        }
        let reader = alloc(3 * 2)
        do {
            let p = reader.pointer.assumingMemoryBound(to: UInt16.self)
            p[0] = Self.floatToBF16(0.5); p[1] = Self.floatToBF16(0.3); p[2] = Self.floatToBF16(0.2)
        }
        let writeW = alloc(3 * 4), keepW = alloc(3 * 4)
        do {
            let wp = writeW.pointer.assumingMemoryBound(to: Float.self)
            let kp = keepW.pointer.assumingMemoryBound(to: Float.self)
            wp[0] = 0.25; wp[1] = 0.15; wp[2] = 0.10
            kp[0] = 0.90; kp[1] = 0.92; kp[2] = 0.95
        }
        let embed = makeBF16(vocab * dim, lo: -0.6, hi: 0.6)

        var b0 = M5TargetBlockDesc()
        b0.layer_idx = 0
        b0.is_dsa = 0
        b0.ffn_kind = 0
        b0.arena_layer_idx = -1
        b0.next_moe_block = -1
        b0.la_only_block = -1
        b0.attn_reader = reader.view
        b0.attn_norm = onesNorm.view
        b0.attn_write_w = writeW.view
        b0.attn_keep_w = keepW.view
        b0.gdp_qkv_gate = makeBF16Lin(linearHeads * 768, dim)
        b0.gdp_decay_beta = makeBF16Lin(linearHeads * 4, dim, scale: 0.02)
        b0.gdp_wo = makeBF16Lin(dim, linearHeads * 64)
        b0.gdp_conv = makeBF16(linearHeads * 704 * 4, lo: -0.15, hi: 0.15).view
        b0.gdp_a_log = makeBF16(linearHeads, lo: -2.0, hi: -0.5).view
        b0.gdp_dt_bias = makeBF16(linearHeads, lo: -1.0, hi: -0.2).view
        b0.gdp_o_norm = makeBF16(linearHeads * 64, lo: 0.9, hi: 1.1).view

        let blocks = [b0]
        let mixedBooks = alloc(7 * 4096 * 2)
        let mixedShifts = alloc(Mistral5WeightTables.shifts.count)
        Mistral5WeightTables.shifts.withUnsafeBytes {
            mixedShifts.pointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
        let fiber = alloc(8192 * 8 * 2)
        let signs768 = alloc(768 * 4)
        let signs4096 = alloc(4096 * 4)

        var tDesc = M5TargetDesc()
        tDesc.dim = UInt32(dim)
        tDesc.streams = 3
        tDesc.heads = 16
        tDesc.head_dim = 256
        tDesc.linear_heads = UInt32(linearHeads)
        tDesc.index_heads = 4
        tDesc.index_dim = 128
        tDesc.index_topk = 2048
        tDesc.experts = 512
        tDesc.top_k = 10
        tDesc.latent = 768
        tDesc.expert_hidden = 4096
        tDesc.vocab_size = UInt32(vocab)
        tDesc.fp8_kv = 1
        tDesc.fp8_index = 1
        tDesc.norm_eps = 1e-5
        tDesc.index_eps = 1e-6
        tDesc.n_blocks = 1
        tDesc.readout_reader = reader.view
        tDesc.final_norm = onesNorm.view
        tDesc.mixed_books = mixedBooks.view
        tDesc.mixed_shifts = mixedShifts.view
        tDesc.fiber128_shared = fiber.view
        tDesc.fiber128_r1 = fiber.view
        tDesc.signs_768 = signs768.view
        tDesc.signs_4096 = signs4096.view
        tDesc.lm_head = certHead.desc
        tDesc.hot_embed_rows = UInt32(vocab)
        tDesc.hot_embed_table = embed.view

        let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
        let mistral = try MetalRuntime.shaderSource("mistral5_kernels.metal")
        var err = [CChar](repeating: 0, count: 8192)
        let errCap = err.count
        let targetPtr = blocks.withUnsafeBufferPointer { bPtr in
            var d = tDesc
            d.blocks = bPtr.baseAddress
            return m5_target_create(nil, common, mistral, &d, &err, errCap)
        }
        guard let target = targetPtr else {
            let detail = String(decoding: err.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            Issue.record("m5_target_create failed: \(detail)")
            return
        }
        defer { m5_target_destroy(target) }

        let temp: Float = 0.7
        let minP: Float = 0.01
        let logMargin: Float = temp * log(minP) // ~ -3.22

        func runTarget(mode: Int32, outLogits: AlignedBuffer?) throws {
            let gdpWin = alloc(3 * linearHeads * 704 * 2)
            let gdpSt = alloc(linearHeads * 128 * 64 * 4)
            let gdpViews = [M5GdpCacheViews(window: gdpWin.view, state: gdpSt.view)]
            let dsaViews = [M5DsaCacheViews()]
            var run = M5TargetRunState()
            run.n_blocks = 1
            run.pos = 0
            run.use_hot_embed = 1
            run.token_ids.0 = 11
            run.token_ids.1 = 23
            run.token_ids.2 = 37
            run.cert_allow_prune = 1
            run.cert_log_margin = logMargin
            run.extra_seeds = (-1, -1, -1, -1, -1, -1, -1, -1)
            var actual: UInt32 = 0
            let rc = gdpViews.withUnsafeBufferPointer { gp in
                dsaViews.withUnsafeBufferPointer { dp in
                    run.gdp_caches = gp.baseAddress
                    run.dsa_caches = dp.baseAddress
                    return m5_target_step(
                        target, 3, LamqPtrView(), &run, LamqPtrView(), &actual,
                        mode, outLogits?.view ?? LamqPtrView(), nil
                    )
                }
            }
            try checkMistral5(rc, "block-verify target step mode=\(mode)")
            #expect(actual == 3)
        }

        // 1. Exact full logits (mode = 2) to compute ground-truth target distributions p_0, p_1, p_2.
        let fullLgBuf = alloc(3 * vocab * 4)
        try runTarget(mode: 2, outLogits: fullLgBuf)
        let fullLg = fullLgBuf.f32Values(count: 3 * vocab)

        func targetDist(row: Int) -> [Double] {
            let slice = Array(fullLg[(row * vocab)..<((row + 1) * vocab)])
            let m = slice.max()!
            let cut = log(minP)
            var probs = [Double](repeating: 0, count: vocab)
            var z = 0.0
            for i in 0..<vocab {
                let s = (slice[i] - m) / temp
                if s >= cut {
                    let w = Double(exp(s))
                    probs[i] = w
                    z += w
                }
            }
            for i in 0..<vocab { probs[i] /= z }
            return probs
        }
        let p0 = targetDist(row: 0)
        let p1 = targetDist(row: 1)

        // Pick d0 with p0[d0] > 0.05 and d1 with p1[d1] > 0.05 so we can set:
        //   q0[d0] = min(0.95, 2.0 * p0[d0])  -> p0[d0] / q0[d0] = 0.50 (reach[1] = 0.50)
        //   q1[d1] = p1[d1] / 1.80            -> p1[d1] / q1[d1] = 1.80 (reach[2] = min(1, 0.50 * 1.80) = 0.90!)
        let d0 = (0..<vocab).max(by: { p0[$0] < p0[$1] })!
        let d1 = (0..<vocab).max(by: { p1[$0] < p1[$1] })!
        let q0Sel = min(0.95, 2.0 * p0[d0])
        let q1Sel = p1[d1] / 1.80
        let expectedReach1 = min(1.0, p0[d0] / q0Sel)
        let expectedReach2 = min(1.0, expectedReach1 * (p1[d1] / q1Sel))
        #expect(expectedReach2 > expectedReach1 + 0.25)

        // Build valid normalized sparse draft distributions q0 and q1 supported on d0/d1 + remaining positive-p tokens.
        func buildSparseQ(targetP: [Double], d: Int, qd: Double) -> (ids: [UInt32], probs: [Float]) {
            var ids: [UInt32] = [UInt32(d)]
            var probs: [Float] = [Float(qd)]
            let remMass = max(0.0, 1.0 - qd)
            let others = (0..<vocab).filter { $0 != d && targetP[$0] > 0 }
            let oSum = others.reduce(0.0) { $0 + targetP[$1] }
            if oSum > 0 {
                for o in others {
                    ids.append(UInt32(o))
                    probs.append(Float(remMass * targetP[o] / oSum))
                }
            }
            return (ids, probs)
        }
        let q0 = buildSparseQ(targetP: p0, d: d0, qd: q0Sel)
        let q1 = buildSparseQ(targetP: p1, d: d1, qd: q1Sel)

        let stride = 256
        let qIdsBuf = alloc(2 * stride * 4)
        let qPrsBuf = alloc(2 * stride * 4)
        let qiPtr = qIdsBuf.pointer.assumingMemoryBound(to: UInt32.self)
        let qpPtr = qPrsBuf.pointer.assumingMemoryBound(to: Float.self)
        for i in 0..<q0.ids.count { qiPtr[i] = q0.ids[i]; qpPtr[i] = q0.probs[i] }
        for i in 0..<q1.ids.count { qiPtr[stride + i] = q1.ids[i]; qpPtr[stride + i] = q1.probs[i] }

        // 2. Run mode = 3 with Cert5p1 pruning to populate `eng->last_c5_sampled_ok == true`!
        try runTarget(mode: 3, outLogits: nil)

        var cfg = LamqSampleCfg(
            T: 3, V: UInt32(vocab), temp: temp, min_p: minP, top_p: 1.0, top_k: 0, flags: 0, n_parts: 64
        )
        let proposals: [UInt32] = [UInt32(d0), UInt32(d1)]
        let qSel: [Float] = [Float(q0Sel), Float(q1Sel)]
        let qCnt: [UInt32] = [UInt32(q0.ids.count), UInt32(q1.ids.count)]

        // 3. Monte Carlo check over 3,000 draws on fixed (d0, d1):
        //    Verify block acceptance rate ~ reach[2] (~0.90), strictly beating Leviathan SD (~0.50)!
        let trials = 3000
        var acceptAll = 0
        var vRng = SplitMix64(state: 0xbeef_1234)

        for _ in 0..<trials {
            let uAcc: [Float] = [vRng.nextFloat(0, 1), vRng.nextFloat(0, 1)]
            let uFin: Float = vRng.nextFloat(0, 1)
            var matches: UInt32 = 0
            var finalTok: UInt32 = 0
            let rc = m5_target_verify_scratch(
                target, &cfg, 2, proposals, qSel, 1, qCnt, UInt32(stride),
                qIdsBuf.view, qPrsBuf.view, uAcc, uFin, &matches, &finalTok
            )
            try checkMistral5(rc, "sparse block verify")
            #expect(matches <= 2)
            #expect(Int(finalTok) < vocab)
            if matches == 2 { acceptAll += 1 }
        }

        let acceptRate = Double(acceptAll) / Double(trials)
        #expect(abs(acceptRate - expectedReach2) < 0.03)

        // 4. Full (d0, d1) ~ (q0, q1) Monte Carlo proves exact losslessness of marginal p_0 & conditional p_1!
        func sampleFrom(_ ids: [UInt32], _ probs: [Float], u: Float) -> (id: UInt32, p: Float) {
            var acc: Float = 0
            for i in 0..<ids.count {
                acc += probs[i]
                if acc >= u { return (ids[i], probs[i]) }
            }
            return (ids.last!, probs.last!)
        }
        var joint0 = [Int](repeating: 0, count: vocab)
        var joint1 = [Int](repeating: 0, count: vocab)
        var joint1Denom = 0
        let jTrials = 4000
        for _ in 0..<jTrials {
            let s0 = sampleFrom(q0.ids, q0.probs, u: vRng.nextFloat(0, 1))
            let s1 = sampleFrom(q1.ids, q1.probs, u: vRng.nextFloat(0, 1))
            let props: [UInt32] = [s0.id, s1.id]
            let qs: [Float] = [s0.p, s1.p]
            let uAcc: [Float] = [vRng.nextFloat(0, 1), vRng.nextFloat(0, 1)]
            let uFin: Float = vRng.nextFloat(0, 1)
            var matches: UInt32 = 0
            var finalTok: UInt32 = 0
            let rc = m5_target_verify_scratch(
                target, &cfg, 2, props, qs, 1, qCnt, UInt32(stride),
                qIdsBuf.view, qPrsBuf.view, uAcc, uFin, &matches, &finalTok
            )
            try checkMistral5(rc, "joint sparse block verify")
            let t0 = matches >= 1 ? Int(s0.id) : Int(finalTok)
            joint0[t0] += 1
            if matches >= 1 {
                let t1 = matches == 2 ? Int(s1.id) : Int(finalTok)
                joint1[t1] += 1
                joint1Denom += 1
            }
        }
        var maxP0Err = 0.0
        for i in 0..<vocab {
            let err0 = abs(Double(joint0[i]) / Double(jTrials) - p0[i])
            if err0 > maxP0Err { maxP0Err = err0 }
        }
        var maxP1Err = 0.0
        for i in 0..<vocab {
            let err1 = abs(Double(joint1[i]) / Double(max(1, joint1Denom)) - p1[i])
            if err1 > maxP1Err { maxP1Err = err1 }
        }

        print(
            String(
                format:
                    "[M5Target Sparse BlockVerify] fixed_accept=%.3f (reach2=%.3f vs leviathan=%.3f) | lossless maxP0Err=%.4f maxP1Err=%.4f (n1=%d)",
                acceptRate, expectedReach2, expectedReach1, maxP0Err, maxP1Err, joint1Denom
            )
        )
        #expect(maxP0Err < 0.025)
        #expect(maxP1Err < 0.03)
    }
}
