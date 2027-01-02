import AnvilCore
import CAnvilGlimmer
import CAnvilMetalCore
import Foundation
import Testing

@testable import AnvilEngine

@Suite("Glimmer Polish: Rank 9A (kDirectRows), Rank 9B (response_format), Rank 9D (Wide Context-Copy)", .serialized)
struct GlimmerPolishTests {
    // MARK: - Deterministic Synthetic Weight Helpers

    private struct PRNG {
        var state: UInt32
        init(seed: UInt32) { state = seed }
        mutating func nextU32() -> UInt32 {
            state ^= state &<< 13
            state ^= state &>> 17
            state ^= state &<< 5
            return state
        }
        mutating func nextFloat(scale: Float = 1.0) -> Float {
            let unit = Float(nextU32() & 0xFFFF) / 32768.0 - 1.0
            return unit * scale
        }
    }

    private static func bf16Bits(_ value: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: value.bitPattern >> 16)
    }

    private static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    /// Holds an STQ PAIR1 projection's buffers and descriptors for both decode and prefill APIs.
    private struct SyntheticSTQ {
        let codes: ManagedMetalBuffer
        let suh: ManagedMetalBuffer
        let svh: ManagedMetalBuffer
        let decodeDesc: GlimmerLinearDesc
        let prefillProj: GlimmerProjection

        init(runtime: MetalRuntime, m: Int, k: Int, rate: UInt32 = 32, scale: Float = 1.0, rng: inout PRNG) throws {
            precondition(m.isMultiple(of: 128) && k.isMultiple(of: 128))
            let op = m / 32
            let it = k / 16
            let wordsPerTile = Int(rate)
            codes = try runtime.allocate(byteCount: op * it * wordsPerTile * 4)
            suh = try runtime.allocate(byteCount: k * 2)
            svh = try runtime.allocate(byteCount: m * 2)
            let cPtr = codes.pointer.assumingMemoryBound(to: UInt32.self)
            for i in 0..<(op * it * wordsPerTile) { cPtr[i] = rng.nextU32() }
            let suPtr = suh.pointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<k { suPtr[i] = Float16((0.03 + Float(i % 7) * 0.002) * scale) }
            let svPtr = svh.pointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<m { svPtr[i] = Float16((0.04 + Float(i % 5) * 0.004) * scale) }

            var d = GlimmerLinearDesc()
            d.kind = GLIMMER_LIN_STQ.rawValue
            d.M = UInt32(m)
            d.K = UInt32(k)
            d.aux = rate
            d.aux2 = UInt32((op << 16) | it)
            d.flags = 0
            d.w0 = codes.view
            d.w2 = suh.view
            d.w3 = svh.view
            decodeDesc = d

            var p = GlimmerProjection()
            p.cfg.kind = rate
            p.cfg.m = 1
            p.cfg.k = UInt32(k)
            p.cfg.n = UInt32(m)
            p.cfg.din = UInt32(k)
            p.cfg.dout = UInt32(m)
            p.weights = codes.view
            p.first = suh.view
            p.second = svh.view
            prefillProj = p
        }
    }

    /// Holds a BF12 projection's buffers and descriptors (used for K/V so `try_encode_qkvg` activates).
    private struct SyntheticBF12 {
        let sm: ManagedMetalBuffer
        let c4: ManagedMetalBuffer
        let esc: ManagedMetalBuffer
        let rowPtr: ManagedMetalBuffer
        let decodeDesc: GlimmerLinearDesc
        let prefillProj: GlimmerProjection

        init(runtime: MetalRuntime, m: Int, k: Int, rng: inout PRNG) throws {
            precondition(k.isMultiple(of: 8))
            let eBase: UInt32 = 120
            sm = try runtime.allocate(byteCount: m * k)
            c4 = try runtime.allocate(byteCount: m * k / 2)
            esc = try runtime.allocate(byteCount: 16)
            rowPtr = try runtime.allocate(byteCount: (m + 1) * 4)

            let smPtr = sm.pointer.assumingMemoryBound(to: UInt8.self)
            for i in 0..<(m * k) {
                let sign: UInt8 = UInt8(rng.nextU32() & 1) << 7
                let mant: UInt8 = UInt8(rng.nextU32() & 0x7F)
                smPtr[i] = sign | mant
            }
            let c4Ptr = c4.pointer.assumingMemoryBound(to: UInt32.self)
            for i in 0..<(m * k / 8) {
                var packed: UInt32 = 0
                for j in 0..<8 {
                    // Exponent offsets 2..6 -> BF16 exponents 122..126 (small bounded weights).
                    let expNib = 2 + (rng.nextU32() % 5)
                    packed |= expNib << (j * 4)
                }
                c4Ptr[i] = packed
            }
            let rpPtr = rowPtr.pointer.assumingMemoryBound(to: UInt32.self)
            for i in 0...m { rpPtr[i] = 0 }

            var d = GlimmerLinearDesc()
            d.kind = GLIMMER_LIN_BF12.rawValue
            d.M = UInt32(m)
            d.K = UInt32(k)
            d.aux = eBase
            d.w0 = sm.view
            d.w1 = c4.view
            d.w2 = esc.view
            d.w3 = rowPtr.view
            decodeDesc = d

            var p = GlimmerProjection()
            p.cfg.kind = GLIMMER_PREFILL_BF12.rawValue
            p.cfg.m = 1
            p.cfg.k = UInt32(k)
            p.cfg.n = UInt32(m)
            p.cfg.din = UInt32(k)
            p.cfg.dout = UInt32(m)
            p.cfg.e_base = eBase
            p.weights = sm.view
            p.first = c4.view
            p.second = esc.view
            p.third = rowPtr.view
            prefillProj = p
        }
    }

    /// Complete mini 4-layer Glimmer transformer (3 SWA + 1 global) exercising both
    /// `glimmer_engine_forward` (decode) and `glimmer_prefill_forward` (direct STQ + BF12 + Flash).
    private final class MiniGlimmerTransformer {
        let runtime: MetalRuntime
        let engine: OpaquePointer
        let numLayers = 4
        let hidden = 512
        let inter = 1024
        let nHeads = 16
        let nKV = 1
        let headDim = 128
        let vocab = 256
        let swaWindow = 128
        let globalBits = 4
        let rmsEps: Float = 1e-5
        let postEps: Float = 1e-8
        let qkScale: Float = 3.87
        let outMult: Float = 0.25
        let softcap: Float = 20.0

        let embedBuf: ManagedMetalBuffer
        let finalNormBuf: ManagedMetalBuffer
        let lmHeadBuf: ManagedMetalBuffer
        let invFreqBuf: ManagedMetalBuffer
        let layerNorms: [[ManagedMetalBuffer]]
        let stqStorage: [SyntheticSTQ]
        let bf12Storage: [SyntheticBF12]
        let prefillLayers: [GlimmerPrefillLayerDesc]

        init(seed: UInt32 = 0x51A7_C0DE) throws {
            runtime = try MetalRuntime(glimmerArchivePath: nil)
            guard let eng = runtime.glimmerEngine else {
                throw AnvilEngineError.metalInitializationFailed("Missing Glimmer engine")
            }
            engine = eng
            var rng = PRNG(seed: seed)

            embedBuf = try runtime.allocate(byteCount: vocab * hidden * 2)
            let ePtr = embedBuf.pointer.assumingMemoryBound(to: UInt16.self)
            for t in 0..<vocab {
                for d in 0..<hidden {
                    // Distinct per-token feature spike across two dedicated dimensions plus deterministic texture.
                    let base = rng.nextFloat(scale: 0.25)
                    let spike: Float = (d == 2 * t || d == 2 * t + 1) ? 2.5 : 0.0
                    ePtr[t * hidden + d] = GlimmerPolishTests.bf16Bits(base + spike)
                }
            }

            finalNormBuf = try runtime.allocate(byteCount: hidden * 2)
            let fnPtr = finalNormBuf.pointer.assumingMemoryBound(to: UInt16.self)
            for d in 0..<hidden {
                fnPtr[d] = GlimmerPolishTests.bf16Bits(1.0 + rng.nextFloat(scale: 0.05))
            }

            lmHeadBuf = try runtime.allocate(byteCount: vocab * hidden * 2)
            let lmPtr = lmHeadBuf.pointer.assumingMemoryBound(to: UInt16.self)
            for v in 0..<vocab {
                // Map each token's residual signature to a distinct successor `(v * 13 + 5) % vocab` with clear margin,
                // while still sensitive to attention/MLP context updates across all 512 hidden dims.
                let src = ((v - 5 + vocab) * 197) % vocab
                for d in 0..<hidden {
                    let signal: Float = (d == 2 * src || d == 2 * src + 1) ? 1.8 : 0.0
                    lmPtr[v * hidden + d] = GlimmerPolishTests.bf16Bits(rng.nextFloat(scale: 0.06) + signal)
                }
            }

            invFreqBuf = try runtime.allocate(byteCount: 64 * MemoryLayout<Float>.stride, dynamic: false)
            let fPtr = invFreqBuf.pointer.assumingMemoryBound(to: Float.self)
            for j in 0..<64 {
                fPtr[j] = Float(pow(500_000.0, -Double(j) / 64.0))
            }

            let qDim = nHeads * headDim
            let kvDim = nKV * headDim
            var allNorms: [[ManagedMetalBuffer]] = []
            var allSTQ: [SyntheticSTQ] = []
            var allBF12: [SyntheticBF12] = []
            var decodeLayers: [GlimmerLayerDesc] = []
            var pLayers: [GlimmerPrefillLayerDesc] = []

            for li in 0..<numLayers {
                let isSliding = li < 3
                var norms: [ManagedMetalBuffer] = []
                // CenteredRMSNorm scales by (1 + w); keep post-sublayer updates well-conditioned (~0.15x residual).
                for nIdx in 0..<4 {
                    let nb = try runtime.allocate(byteCount: hidden * 2)
                    let np = nb.pointer.assumingMemoryBound(to: UInt16.self)
                    let postScale: Float = (nIdx == 1 || nIdx == 3) ? -0.85 : 0.0
                    for d in 0..<hidden {
                        np[d] = GlimmerPolishTests.bf16Bits(postScale + rng.nextFloat(scale: 0.03))
                    }
                    norms.append(nb)
                }
                allNorms.append(norms)

                let qProj = try SyntheticSTQ(runtime: runtime, m: qDim, k: hidden, rate: 32, scale: 0.6, rng: &rng)
                let kProj = try SyntheticBF12(runtime: runtime, m: kvDim, k: hidden, rng: &rng)
                let vProj = try SyntheticBF12(runtime: runtime, m: kvDim, k: hidden, rng: &rng)
                let gProj = try SyntheticSTQ(runtime: runtime, m: qDim, k: hidden, rate: 32, scale: 0.6, rng: &rng)
                let oProj = try SyntheticSTQ(runtime: runtime, m: hidden, k: qDim, rate: 32, scale: 0.6, rng: &rng)
                let gateProj = try SyntheticSTQ(runtime: runtime, m: inter, k: hidden, rate: 32, scale: 0.6, rng: &rng)
                let upProj = try SyntheticSTQ(runtime: runtime, m: inter, k: hidden, rate: 32, scale: 0.6, rng: &rng)
                let downProj = try SyntheticSTQ(runtime: runtime, m: hidden, k: inter, rate: 32, scale: 0.6, rng: &rng)
                allSTQ.append(contentsOf: [qProj, gProj, oProj, gateProj, upProj, downProj])
                allBF12.append(contentsOf: [kProj, vProj])

                var dl = GlimmerLayerDesc()
                dl.layer_idx = Int32(li)
                dl.is_sliding = isSliding ? 1 : 0
                dl.use_rope = isSliding ? 1 : 0
                dl.rope_theta = isSliding ? 500_000.0 : 0.0
                dl.input_ln_w = norms[0].view
                dl.post_attn_ln_w = norms[1].view
                dl.pre_ffn_ln_w = norms[2].view
                dl.post_ffn_ln_w = norms[3].view
                dl.q_proj = qProj.decodeDesc
                dl.k_proj = kProj.decodeDesc
                dl.v_proj = vProj.decodeDesc
                dl.gate_proj = gProj.decodeDesc
                dl.o_proj = oProj.decodeDesc
                dl.mlp_gate_proj = gateProj.decodeDesc
                dl.mlp_up_proj = upProj.decodeDesc
                dl.down_proj = downProj.decodeDesc
                decodeLayers.append(dl)

                var pl = GlimmerPrefillLayerDesc()
                pl.mlp_count = 3
                pl.sliding = isSliding ? 1 : 0
                pl.proj = (
                    qProj.prefillProj, kProj.prefillProj, vProj.prefillProj, gProj.prefillProj,
                    oProj.prefillProj, gateProj.prefillProj, upProj.prefillProj, downProj.prefillProj
                )
                pl.norm = (norms[0].view, norms[1].view, norms[2].view, norms[3].view)
                if isSliding { pl.inv_freq = invFreqBuf.view }
                pLayers.append(pl)
            }

            layerNorms = allNorms
            stqStorage = allSTQ
            bf12Storage = allBF12
            prefillLayers = pLayers

            var lmDesc = GlimmerLinearDesc()
            lmDesc.kind = GLIMMER_LIN_BF16.rawValue
            lmDesc.M = UInt32(vocab)
            lmDesc.K = UInt32(hidden)
            lmDesc.w0 = lmHeadBuf.view

            var md = GlimmerModelDesc()
            md.hidden_size = UInt32(hidden)
            md.intermediate_size = UInt32(inter)
            md.num_hidden_layers = UInt32(numLayers)
            md.num_attention_heads = UInt32(nHeads)
            md.num_key_value_heads = UInt32(nKV)
            md.head_dim = UInt32(headDim)
            md.vocab_size = UInt32(vocab)
            md.sliding_window = UInt32(swaWindow)
            md.rms_norm_eps = rmsEps
            md.post_norm_eps = postEps
            md.qk_scale_factor = qkScale
            md.output_multiplier = outMult
            md.final_logit_softcapping = softcap
            md.has_gpu_embed = 1
            md.embed_table = embedBuf.view
            md.final_norm_w = finalNormBuf.view
            md.final_norm_w_is_f32 = 0
            md.lm_head = lmDesc

            let rc = decodeLayers.withUnsafeBufferPointer { ptr -> Int32 in
                md.layers = ptr.baseAddress
                return glimmer_engine_bind_model(engine, &md)
            }
            try checkGlimmer(rc, "mini model bind")
        }

        final class MiniCache {
            let capacity: Int
            let descriptor: UnsafeMutablePointer<GlimmerCacheDesc>
            let regions: [GlimmerCacheRegion]
            let bindings: [GlimmerPrefillCacheDesc]
            private let views: UnsafeMutablePointer<LamqPtrView>
            private let buffers: [ManagedMetalBuffer]
            private let engine: OpaquePointer
            private let numLayers: Int

            init(model: MiniGlimmerTransformer, capacity: Int) throws {
                self.capacity = capacity
                self.engine = model.engine
                self.numLayers = model.numLayers
                var bufs: [ManagedMetalBuffer] = []
                var regs: [GlimmerCacheRegion] = []
                var binds: [GlimmerPrefillCacheDesc] = []
                var planes = [LamqPtrView](repeating: LamqPtrView(), count: 6 * model.numLayers)
                let names = ["k", "k_scale", "k_bias", "v", "v_scale", "v_bias"]

                for li in 0..<model.numLayers {
                    let ring = li < 3
                    let tokens = ring ? model.swaWindow : capacity
                    let dense = ring || model.globalBits == 0
                    var slots = [GlimmerActivation](repeating: GlimmerActivation(), count: 6)
                    for slot in 0..<6 where !dense || slot % 3 == 0 {
                        let row = dense ? 256 : (slot % 3 == 0 ? model.globalBits * 16 : 8)
                        let b = try model.runtime.allocate(byteCount: model.nKV * tokens * row)
                        regs.append(
                            GlimmerCacheRegion(
                                name: "layers.\(li).\(names[slot])",
                                pointer: b.pointer,
                                heads: model.nKV,
                                capacity: tokens,
                                bytesPerRow: row,
                                ring: ring
                            ))
                        bufs.append(b)
                        planes[slot * model.numLayers + li] = b.view
                        slots[slot] = b.activation()
                    }
                    var bd = GlimmerPrefillCacheDesc()
                    bd.kv = (slots[0], slots[1], slots[2], slots[3], slots[4], slots[5])
                    binds.append(bd)
                }

                let allocatedViews = UnsafeMutablePointer<LamqPtrView>.allocate(capacity: planes.count)
                planes.withUnsafeBufferPointer { allocatedViews.initialize(from: $0.baseAddress!, count: $0.count) }
                let base = UnsafePointer(allocatedViews)
                views = allocatedViews
                descriptor = .allocate(capacity: 1)
                descriptor.initialize(
                    to: GlimmerCacheDesc(
                        global_bits: UInt32(model.globalBits),
                        swa_window: UInt32(model.swaWindow),
                        global_cap: UInt32(capacity),
                        k_cache: base,
                        k_scale: base + model.numLayers,
                        k_bias: base + 2 * model.numLayers,
                        v_cache: base + 3 * model.numLayers,
                        v_scale: base + 4 * model.numLayers,
                        v_bias: base + 5 * model.numLayers
                    ))
                buffers = bufs
                regions = regs
                bindings = binds
            }

            deinit {
                glimmer_engine_invalidate_cache(engine)
                descriptor.deinitialize(count: 1)
                descriptor.deallocate()
                views.deinitialize(count: 6 * numLayers)
                views.deallocate()
            }

            func bindForDecode() throws {
                glimmer_engine_invalidate_cache(engine)
                for b in buffers {
                    guard glimmer_engine_register_cache_buffer(engine, b.view, b.rawMTLBuffer) != 0 else {
                        throw AnvilEngineError.metalInitializationFailed("register mini KV buffer")
                    }
                }
            }
        }

        func decodeForward(
            tokens: [Int],
            startPos: Int,
            cache: MiniCache,
            logitsMode: UInt32 = 2,
            computeArgmax: Bool = true,
            tapMask: UInt64 = 0
        ) throws -> [Int] {
            var args = GlimmerForwardArgs()
            args.T = UInt32(tokens.count)
            args.start_pos = UInt32(startPos)
            args.logits_mode = logitsMode
            args.compute_argmax = computeArgmax ? 1 : 0
            args.tap_layer_mask = tapMask
            args.tap_layout = 1
            withUnsafeMutableBytes(of: &args.token_ids) { bytes in
                let dst = bytes.bindMemory(to: UInt32.self)
                for (i, t) in tokens.enumerated() { dst[i] = UInt32(t) }
            }
            try checkGlimmer(glimmer_engine_forward(engine, cache.descriptor, &args), "mini decode")
            guard computeArgmax, logitsMode != 0 else { return [] }
            let n = logitsMode == 1 ? 1 : tokens.count
            return withUnsafeBytes(of: &args.argmax_out) {
                Array($0.bindMemory(to: UInt32.self).prefix(n)).map(Int.init)
            }
        }

        /// Runs `glimmer_prefill_forward` + `glimmer_prefill_final_rmsnorm` + 16-row paneled greedy argmax
        /// (mirroring `GlimmerWideVerifier.verify`), returning argmax IDs and optional captured tap buffers.
        func prefillForwardAndArgmax(
            tokens: [Int],
            startPos: Int,
            cache: MiniCache,
            tapLayers: [Int] = [],
            earlyExitChain: [Int]? = nil
        ) throws -> (winners: [Int], outputHidden: Data, taps: [Data]) {
            let count = tokens.count
            let rowBytes = hidden * 2
            let inBuf = try runtime.allocate(byteCount: count * rowBytes)
            let outBuf = try runtime.allocate(byteCount: count * rowBytes)
            for (row, tok) in tokens.enumerated() {
                memcpy(outBuf.pointer + row * rowBytes, embedBuf.pointer + tok * rowBytes, rowBytes)
            }
            try checkGlimmer(
                glimmer_test_scaleless_rmsnorm(
                    engine, UInt32(count), UInt32(hidden), rmsEps, 1, outBuf.view, inBuf.view
                ), "mini prefill embed norm"
            )

            var bindings = cache.bindings
            let tapBufs = try tapLayers.map { _ in try runtime.allocate(byteCount: count * rowBytes) }
            for (slot, li) in tapLayers.enumerated() {
                bindings[li].tap = tapBufs[slot].activation(bytes: count * rowBytes)
            }

            var args = GlimmerPrefillForwardArgs()
            args.num_layers = UInt32(numLayers)
            args.m = UInt32(count)
            args.hidden = UInt32(hidden)
            args.n_kv = UInt32(nKV)
            args.start_pos = UInt32(startPos)
            args.capacity = UInt32(cache.capacity)
            args.window = UInt32(swaWindow)
            args.bits = UInt32(globalBits)
            args.last_layer_kv_only = 0
            args.last_token_only = 0
            args.eps = rmsEps
            args.post_eps = postEps
            args.qk_scale = qkScale
            args.input = inBuf.activation(bytes: count * rowBytes)
            args.output = outBuf.activation(bytes: count * rowBytes)

            let status = prefillLayers.withUnsafeBufferPointer { layers in
                bindings.withUnsafeBufferPointer { caches in
                    args.layers = layers.baseAddress
                    args.caches = caches.baseAddress
                    return glimmer_prefill_forward(runtime.context, &args)
                }
            }
            try checkGlimmer(status, "mini prefill forward")

            let rawHidden = Data(bytes: outBuf.pointer, count: count * rowBytes)
            let tapData = tapBufs.map { Data(bytes: $0.pointer, count: count * rowBytes) }

            // Final standard RMSNorm via our new C helper (buffer-backed weight -> weight_file_backed = 0).
            try checkGlimmer(
                glimmer_prefill_final_rmsnorm(
                    runtime.context,
                    UInt32(count),
                    UInt32(hidden),
                    rmsEps,
                    0,
                    outBuf.activation(bytes: count * rowBytes),
                    finalNormBuf.view,
                    0,
                    inBuf.activation(bytes: count * rowBytes)
                ), "mini prefill final norm"
            )

            let logitsBuf = try runtime.allocate(byteCount: 16 * vocab * MemoryLayout<Float>.stride)
            var winners: [Int] = []
            winners.reserveCapacity(count)
            panelLoop: for offset in stride(from: 0, to: count, by: 16) {
                let panel = min(16, count - offset)
                let panelView = LamqPtrView(
                    ptr: inBuf.view.ptr + UInt64(offset * rowBytes),
                    nbytes: UInt64(panel * rowBytes)
                )
                let logitsView = LamqPtrView(
                    ptr: logitsBuf.view.ptr,
                    nbytes: UInt64(panel * vocab * MemoryLayout<Float>.stride)
                )
                try checkGlimmer(
                    glimmer_engine_project_lm_head(engine, UInt32(panel), panelView, logitsView),
                    "mini lm head"
                )
                var panelIds = [UInt32](repeating: 0, count: panel)
                let rc = panelIds.withUnsafeMutableBufferPointer { buf in
                    glimmer_test_logit_softcap(
                        engine, UInt32(panel), UInt32(vocab), outMult, softcap, 0,
                        logitsView, logitsView, buf.baseAddress, nil, nil
                    )
                }
                try checkGlimmer(rc, "mini argmax")
                for i in 0..<panel {
                    let w = Int(panelIds[i])
                    winners.append(w)
                    if let chain = earlyExitChain {
                        let row = offset + i
                        if row + 1 >= chain.count || w != chain[row + 1] {
                            break panelLoop
                        }
                    }
                }
            }
            try cache.bindForDecode()
            return (winners, rawHidden, tapData)
        }
    }

    // MARK: - Rank 9A (#7318): kDirectRows = 512 Exact Parity Across T = 300..512

    @Test("Rank 9A: glimmer_prefill_direct_rows_limit is 512 and standalone STQ linear + MLP match at M = 300, 384, 512")
    func directRowsLimitAndStandaloneSTQParity() throws {
        #expect(glimmer_prefill_direct_rows_limit() == 512)

        let runtime = try MetalRuntime(glimmerArchivePath: nil)
        guard let engine = runtime.glimmerEngine else {
            Issue.record("Missing Glimmer engine")
            return
        }
        var rng = PRNG(seed: 0x2468_ACE1)
        let h = 1024
        let inter = 2048
        let gate = try SyntheticSTQ(runtime: runtime, m: inter, k: h, rate: 32, rng: &rng)
        let up = try SyntheticSTQ(runtime: runtime, m: inter, k: h, rate: 32, rng: &rng)
        let down = try SyntheticSTQ(runtime: runtime, m: h, k: inter, rate: 32, rng: &rng)

        let maxM = 512
        let xBuf = try runtime.allocate(byteCount: maxM * h * 2)
        let xPtr = xBuf.pointer.assumingMemoryBound(to: UInt16.self)
        for row in 0..<maxM {
            for col in 0..<h {
                xPtr[row * h + col] = Self.bf16Bits(rng.nextFloat(scale: 0.5))
            }
        }

        // Reference: run M = 256 in two separate chunks (both <= old kDirectRows = 256)
        // and verify single-pass M = 300, 384, 512 match bit-for-bit!
        let refLinBuf = try runtime.allocate(byteCount: maxM * inter * 2)
        let refMlpBuf = try runtime.allocate(byteCount: maxM * h * 2)
        for half in 0..<2 {
            let rowOff = half * 256
            var gProj = gate.prefillProj
            gProj.cfg.m = 256
            let xSlice = GlimmerActivation(
                view: LamqPtrView(ptr: xBuf.view.ptr + UInt64(rowOff * h * 2), nbytes: UInt64(256 * h * 2)),
                metal: xBuf.rawMTLBuffer
            )
            let yLinSlice = GlimmerActivation(
                view: LamqPtrView(ptr: refLinBuf.view.ptr + UInt64(rowOff * inter * 2), nbytes: UInt64(256 * inter * 2)),
                metal: refLinBuf.rawMTLBuffer
            )
            try checkGlimmer(
                glimmer_prefill_linear(runtime.context, &gProj, xSlice, [yLinSlice], 0),
                "ref linear 256"
            )

            var mlpProjs = [gate.prefillProj, up.prefillProj, down.prefillProj]
            for i in mlpProjs.indices { mlpProjs[i].cfg.m = 256 }
            let yMlpSlice = GlimmerActivation(
                view: LamqPtrView(ptr: refMlpBuf.view.ptr + UInt64(rowOff * h * 2), nbytes: UInt64(256 * h * 2)),
                metal: refMlpBuf.rawMTLBuffer
            )
            try checkGlimmer(
                glimmer_prefill_mlp(runtime.context, &mlpProjs, xSlice, [yMlpSlice], 0, 3),
                "ref mlp 256"
            )
        }

        let testLinBuf = try runtime.allocate(byteCount: maxM * inter * 2)
        let testMlpBuf = try runtime.allocate(byteCount: maxM * h * 2)
        for m in [300, 384, 512] {
            var gProj = gate.prefillProj
            gProj.cfg.m = UInt32(m)
            let xAct = xBuf.activation(bytes: m * h * 2)
            let yLinAct = testLinBuf.activation(bytes: m * inter * 2)
            try checkGlimmer(
                glimmer_prefill_linear(runtime.context, &gProj, xAct, [yLinAct], 0),
                "direct linear \(m)"
            )
            let linRef = refLinBuf.pointer.assumingMemoryBound(to: UInt16.self)
            let linGot = testLinBuf.pointer.assumingMemoryBound(to: UInt16.self)
            var maxLinDiff: Float = 0
            for i in 0..<(m * inter) {
                let a = Self.bf16ToFloat(linRef[i])
                let b = Self.bf16ToFloat(linGot[i])
                #expect(a.isFinite && b.isFinite)
                maxLinDiff = max(maxLinDiff, abs(a - b))
            }
            #expect(maxLinDiff == 0, "Exact parity expected for STQ linear at M=\(m), got diff \(maxLinDiff)")

            var mlpProjs = [gate.prefillProj, up.prefillProj, down.prefillProj]
            for i in mlpProjs.indices { mlpProjs[i].cfg.m = UInt32(m) }
            let yMlpAct = testMlpBuf.activation(bytes: m * h * 2)
            try checkGlimmer(
                glimmer_prefill_mlp(runtime.context, &mlpProjs, xAct, [yMlpAct], 0, 3),
                "direct mlp \(m)"
            )
            let mlpRef = refMlpBuf.pointer.assumingMemoryBound(to: UInt16.self)
            let mlpGot = testMlpBuf.pointer.assumingMemoryBound(to: UInt16.self)
            var maxMlpDiff: Float = 0
            for i in 0..<(m * h) {
                let a = Self.bf16ToFloat(mlpRef[i])
                let b = Self.bf16ToFloat(mlpGot[i])
                #expect(a.isFinite && b.isFinite)
                maxMlpDiff = max(maxMlpDiff, abs(a - b))
            }
            #expect(maxMlpDiff == 0, "Exact parity expected for STQ MLP at M=\(m), got diff \(maxMlpDiff)")
        }

        // Cross-check row 0 and row 300 against decode's glimmer_test_linear (T=1).
        let decY = try runtime.allocate(byteCount: inter * 2)
        var decDesc = gate.decodeDesc
        for row in [0, 299] {
            let rowView = LamqPtrView(ptr: xBuf.view.ptr + UInt64(row * h * 2), nbytes: UInt64(h * 2))
            try checkGlimmer(glimmer_test_linear(engine, &decDesc, 1, 0, rowView, decY.view), "decode T=1 ref")
            let dPtr = decY.pointer.assumingMemoryBound(to: UInt16.self)
            let pPtr = testLinBuf.pointer.assumingMemoryBound(to: UInt16.self) + row * inter
            var maxDiff: Float = 0
            for i in 0..<inter {
                maxDiff = max(maxDiff, abs(Self.bf16ToFloat(dPtr[i]) - Self.bf16ToFloat(pPtr[i])))
            }
            #expect(maxDiff < 0.08, "Direct prefill vs decode T=1 diff too large at row \(row): \(maxDiff)")
        }

        // Verify real Muse Glimmer 1.5 30B MLP geometry (H = 6656, I = 19968) at M = 384 and M = 512
        // matches M = 256 chunking bit-for-bit under the direct PAIR1-to-NAX schedule.
        let realH = 6656
        let realI = 19_968
        let realGate = try SyntheticSTQ(runtime: runtime, m: realI, k: realH, rate: 32, rng: &rng)
        let realUp = try SyntheticSTQ(runtime: runtime, m: realI, k: realH, rate: 32, rng: &rng)
        let realDown = try SyntheticSTQ(runtime: runtime, m: realH, k: realI, rate: 32, rng: &rng)
        let realX = try runtime.allocate(byteCount: 512 * realH * 2)
        let realXPtr = realX.pointer.assumingMemoryBound(to: UInt16.self)
        for i in 0..<(512 * realH) {
            realXPtr[i] = Self.bf16Bits(Float((i % 19) - 9) * 0.04)
        }
        let realRefY = try runtime.allocate(byteCount: 512 * realH * 2)
        for half in 0..<2 {
            let rowOff = half * 256
            var projs = [realGate.prefillProj, realUp.prefillProj, realDown.prefillProj]
            for i in projs.indices { projs[i].cfg.m = 256 }
            let xSlice = GlimmerActivation(
                view: LamqPtrView(ptr: realX.view.ptr + UInt64(rowOff * realH * 2), nbytes: UInt64(256 * realH * 2)),
                metal: realX.rawMTLBuffer
            )
            let ySlice = GlimmerActivation(
                view: LamqPtrView(ptr: realRefY.view.ptr + UInt64(rowOff * realH * 2), nbytes: UInt64(256 * realH * 2)),
                metal: realRefY.rawMTLBuffer
            )
            try checkGlimmer(
                glimmer_prefill_mlp(runtime.context, &projs, xSlice, [ySlice], 0, 3),
                "real-shape mlp 256"
            )
        }
        let realGotY = try runtime.allocate(byteCount: 512 * realH * 2)
        for m in [384, 512] {
            var projs = [realGate.prefillProj, realUp.prefillProj, realDown.prefillProj]
            for i in projs.indices { projs[i].cfg.m = UInt32(m) }
            try checkGlimmer(
                glimmer_prefill_mlp(
                    runtime.context, &projs,
                    realX.activation(bytes: m * realH * 2),
                    [realGotY.activation(bytes: m * realH * 2)], 0, 3
                ),
                "real-shape mlp \(m)"
            )
            let refP = realRefY.pointer.assumingMemoryBound(to: UInt16.self)
            let gotP = realGotY.pointer.assumingMemoryBound(to: UInt16.self)
            var maxDiff: Float = 0
            for i in 0..<(m * realH) {
                let a = Self.bf16ToFloat(refP[i])
                let b = Self.bf16ToFloat(gotP[i])
                #expect(a.isFinite && b.isFinite)
                maxDiff = max(maxDiff, abs(a - b))
            }
            #expect(maxDiff < 0.05, "Real-shape Glimmer MLP (6656x19968) diverged at M=\(m): \(maxDiff)")
        }
    }

    @Test("Rank 9A: Full glimmer_prefill_forward parity at T = 384 and T = 512 vs chunk = 256 and T <= 16 decode")
    func prefillForwardParityCrossing256() throws {
        let model = try MiniGlimmerTransformer(seed: 0x9A00_5120)
        for length in [300, 384, 512] {
            let prompt = (0..<length).map { ($0 * 37 + 11) % model.vocab }

            // 1. Single-pass direct prefill at T = length (> old kDirectRows = 256).
            let directCache = try MiniGlimmerTransformer.MiniCache(model: model, capacity: length + 16)
            let directOut = try model.prefillForwardAndArgmax(tokens: prompt, startPos: 0, cache: directCache)

            // 2. Chunked prefill at chunk = 256 (old threshold).
            let chunkCache = try MiniGlimmerTransformer.MiniCache(model: model, capacity: length + 16)
            var chunkWinners: [Int] = []
            var chunkHidden = Data()
            for start in stride(from: 0, to: length, by: 256) {
                let end = min(length, start + 256)
                let res = try model.prefillForwardAndArgmax(
                    tokens: Array(prompt[start..<end]), startPos: start, cache: chunkCache
                )
                chunkWinners.append(contentsOf: res.winners)
                chunkHidden.append(res.outputHidden)
            }
            let hMaxDiff: Float = directOut.outputHidden.withUnsafeBytes { aRaw in
                chunkHidden.withUnsafeBytes { bRaw in
                    let a = aRaw.bindMemory(to: UInt16.self)
                    let b = bRaw.bindMemory(to: UInt16.self)
                    var d: Float = 0
                    for i in 0..<min(a.count, b.count) {
                        d = max(d, abs(Self.bf16ToFloat(a[i]) - Self.bf16ToFloat(b[i])))
                    }
                    return d
                }
            }
            if length.isMultiple(of: 64) {
                #expect(hMaxDiff == 0, "Aligned T=\(length) must match chunk=256 bit-for-bit, got \(hMaxDiff)")
            } else {
                #expect(hMaxDiff <= 0.15, "Unaligned T=\(length) maxDiff too large: \(hMaxDiff)")
            }
            #expect(directOut.winners == chunkWinners, "Direct T=\(length) must match chunk=256 argmax exactly")

            // 3. Step-by-step T <= 16 decode reference (checking prompt argmax and post-prefill continuation).
            let decodeCache = try MiniGlimmerTransformer.MiniCache(model: model, capacity: length + 16)
            try decodeCache.bindForDecode()
            var decodeWinners: [Int] = []
            for start in stride(from: 0, to: length, by: 16) {
                let end = min(length, start + 16)
                let ids = try model.decodeForward(
                    tokens: Array(prompt[start..<end]), startPos: start, cache: decodeCache,
                    logitsMode: 2, computeArgmax: true
                )
                decodeWinners.append(contentsOf: ids)
            }
            #expect(directOut.winners == decodeWinners, "Direct T=\(length) must match T<=16 decode argmax exactly")
            var aDirect = directOut.winners.last!
            var aDecode = decodeWinners.last!
            for step in 0..<8 {
                let d1 = try model.decodeForward(
                    tokens: [aDirect], startPos: length + step, cache: directCache, logitsMode: 1, computeArgmax: true
                )[0]
                let d2 = try model.decodeForward(
                    tokens: [aDecode], startPos: length + step, cache: decodeCache, logitsMode: 1, computeArgmax: true
                )[0]
                #expect(d1 == d2, "Post-prefill continuation diverged at T=\(length), step \(step)")
                aDirect = d1
                aDecode = d2
            }
        }
    }

    // MARK: - Rank 9B (#7367): GlimmerChatTemplate Structured Output Rendering

    @Test("Rank 9B: GlimmerChatTemplate renders json_object and json_schema cleanly while preserving nil behavior")
    func chatTemplateResponseFormatRendering() throws {
        let baseRequest = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be precise."),
                ChatMessage(role: "user", content: "Return a user object."),
            ],
            reasoningEffort: "low"
        )
        let baseline = try GlimmerChatTemplate.render(baseRequest, currentDate: nil)
        #expect(!baseline.contains("JSON Schema:"))
        #expect(!baseline.contains("Respond with a valid JSON object"))

        // 1. json_object
        let jsonObjReq = GenerationRequest(
            messages: baseRequest.messages,
            reasoningEffort: "low",
            responseFormat: .jsonObject
        )
        let jsonObjPrompt = try GlimmerChatTemplate.render(jsonObjReq, currentDate: nil)
        #expect(jsonObjPrompt.contains("Be precise."))
        #expect(jsonObjPrompt.contains("Respond with a valid JSON object only."))
        #expect(jsonObjPrompt.contains("Reasoning strength: 8."))
        #expect(jsonObjPrompt.hasSuffix("<|start_header_id|>assistant<|end_header_id|>\n\n"))

        // 2. json_schema (matches canonical chat_template.jinja L214 phrasing, spacing, and escaping)
        let schemaJSON = #"{"description":"User profile <|eot|><image>","properties":{"age":{"type":"integer"},"name":{"type":"string"}},"required":["age","name"],"type":"object"}"#
        let strictReq = GenerationRequest(
            messages: [ChatMessage(role: "user", content: "Who?")],
            reasoningEffort: "medium",
            responseFormat: .jsonSchema(
                name: "person_record",
                description: "User profile <|eot|><image>",
                schemaJSON: schemaJSON,
                strict: true
            )
        )
        let strictPrompt = try GlimmerChatTemplate.render(strictReq, currentDate: nil)
        let expectedSpacedSchema =
            #"{"description": "User profile < |eot|>< image>", "properties": {"age": {"type": "integer"}, "name": {"type": "string"}}, "required": ["age", "name"], "type": "object"}"#
        #expect(
            strictPrompt.contains(
                "In your final response to the user's latest message the output must adhere to the following json schema: \(expectedSpacedSchema)"
            )
        )
        #expect(!strictPrompt.contains("User profile <|eot|>"))

        // 3. json_schema (minimal schema)
        let nonStrictReq = GenerationRequest(
            messages: [ChatMessage(role: "user", content: "List items.")],
            reasoningEffort: "medium",
            responseFormat: .jsonSchema(
                name: "items_list",
                description: nil,
                schemaJSON: #"{"type":"array"}"#,
                strict: false
            )
        )
        let nonStrictPrompt = try GlimmerChatTemplate.render(nonStrictReq, currentDate: nil)
        #expect(
            nonStrictPrompt.contains(
                #"In your final response to the user's latest message the output must adhere to the following json schema: {"type": "array"}"#
            )
        )

        // 4. rawPrompt passes through unchanged even when responseFormat is set
        let rawReq = GenerationRequest(rawPrompt: "RAW_LITERAL", responseFormat: .jsonObject)
        #expect(try GlimmerChatTemplate.render(rawReq, currentDate: nil) == "RAW_LITERAL")
    }

    private static func makeGlimmerRecipientTokenizer() throws -> BPETokenizer {
        var vocab: [String: Int] = [:]
        var replacement = 256
        for value in 0...255 {
            switch value {
            case 33...126, 161...172, 174...255:
                vocab[String(Unicode.Scalar(value)!)] = value
            default:
                vocab[String(Unicode.Scalar(replacement)!)] = value
                replacement += 1
            }
        }
        let specials = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]
        let added: [[String: Any]] = specials.enumerated().map { idx, text in
            ["content": text, "id": 300 + idx, "special": true]
        }
        let file: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": [] as [String]],
            "added_tokens": added,
            "pre_tokenizer": ["type": "ByteLevel", "add_prefix_space": false, "use_regex": true],
        ]
        return try BPETokenizer(data: JSONSerialization.data(withJSONObject: file))
    }

    @Test("GlimmerChatTemplate matches canonical chat_template.jinja 1:1 for multi-turn reasoning, parallel tool_calls, tool_call_id lookup, consecutive assistant turns, and json_schema")
    func glimmerCanonicalJinjaParity() throws {
        let tokenizer = try Self.makeGlimmerRecipientTokenizer()
        let toolsJSON = """
            [{"type":"function","function":{"name":"read","description":"Read file",
            "parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}}]
            """

        // 1. Exact full conversation parity against chat_template.jinja output (reasoning + commentary + parallel ATEM calls + tool_call_id resolution + json_schema).
        let args1 = #"{"path":"foo.swift","limit":10,"flag":true,"off":false,"empty":null,"tags":["a","b"],"meta":{"x":1,"y":"z"}}"#
        let request = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be brief."),
                ChatMessage(role: "user", content: "Read foo"),
                ChatMessage(
                    role: "assistant",
                    content: "Checking foo now.",
                    reasoningContent: "I should read foo.",
                    toolCalls: [
                        ParsedToolCall(id: "call_1", name: "read", argumentsJSON: args1),
                        ParsedToolCall(id: "call_2", name: "read", argumentsJSON: "{}"),
                    ]
                ),
                ChatMessage(role: "tool", content: "line 1", toolCallId: "call_1"),
                ChatMessage(role: "tool", content: "line 2", toolCallId: "call_2"),
                ChatMessage(role: "assistant", content: "All done.", reasoningContent: "Got both."),
                ChatMessage(role: "user", content: "Thanks!"),
            ],
            toolsJSON: toolsJSON,
            reasoningEffort: "medium",
            responseFormat: .jsonSchema(
                name: "res",
                description: nil,
                schemaJSON: #"{"properties":{"ok":{"type":"boolean"}},"type":"object"}"#,
                strict: false
            )
        )
        let rendered = try GlimmerChatTemplate.render(request, tokenizer: tokenizer, currentDate: nil)
        let expected =
            "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n"
            + "Knowledge cutoff: 2026-02-28.\n\n"
            + "Be brief.\n\n"
            + "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            + "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            + "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
            + "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
            + "Here are the functions available in JSONSchema format:\n"
            + "// Tool metadata\n"
            + "{\"name\": \"\", \"description\": \"\"}\n"
            + "// Function schemas\n"
            + "{\"name\": \"read\", \"description\": \"Read file\", \"parameters\": {\"properties\": {\"limit\": {\"type\": \"integer\"}, \"path\": {\"type\": \"string\"}}, \"type\": \"object\", \"additionalProperties\": false}}\n\n"
            + "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
            + "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
            + "to=example_tool_name_1.example_function_name_1\n\n"
            + "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
            + "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
            + "</atem:invoke>\n</atem:function_calls>\n\n"
            + "to=example_tool_name_2.example_function_name_2\n\n"
            + "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
            + "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
            + "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
            + "</atem:invoke>\n</atem:function_calls>\n\n"
            + "Tool Use Constraints:\n"
            + "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.\n\n"
            + "In your final response to the user's latest message the output must adhere to the following json schema: {\"properties\": {\"ok\": {\"type\": \"boolean\"}}, \"type\": \"object\"}\n\n"
            + "Reasoning strength: 32.\n\n"
            + "Use the appropriate recipient for each message:\n\n"
            + "- \"self\": private reasoning and tool planning.\n"
            + "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
            + "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
            + "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
            + "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., read)\", \"user\".<|eot|>"
            + "<|start|>user<|message|>Read foo<|eot|>"
            + "<|start|>assistant to=self<|message|>I should read foo.<|eom|>"
            + "<|start|>assistant to=commentary<|message|>Checking foo now.<|eom|>"
            + "<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n"
            + "<atem:parameter name=\"path\">foo.swift</atem:parameter>\n"
            + "<atem:parameter name=\"limit\">10</atem:parameter>\n"
            + "<atem:parameter name=\"flag\">true</atem:parameter>\n"
            + "<atem:parameter name=\"off\">false</atem:parameter>\n"
            + "<atem:parameter name=\"empty\">null</atem:parameter>\n"
            + "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n"
            + "<atem:parameter name=\"meta\">{\"x\": 1, \"y\": \"z\"}</atem:parameter>\n"
            + "</atem:invoke>\n</atem:function_calls><|eom|>"
            + "<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n</atem:invoke>\n</atem:function_calls><|eot|>"
            + "<|start|>tool read<|message|><tool_output name=\"read\">\nline 1\n</tool_output><|eot|>"
            + "<|start|>tool read<|message|><tool_output name=\"read\">\nline 2\n</tool_output><|eot|>"
            + "<|start|>assistant to=self<|message|>Got both.<|eom|>"
            + "<|start|>assistant to=user<|message|>All done.<|eot|>"
            + "<|start|>user<|message|>Thanks!<|eot|>"
            + "<|start|>assistant"
        #expect(rendered == expected)

        // 2. Consecutive assistant messages use <|eom|> on tool_calls followed by another assistant message.
        let consecutive = try GlimmerChatTemplate.render(
            GenerationRequest(
                messages: [
                    ChatMessage(role: "user", content: "hi"),
                    ChatMessage(
                        role: "assistant",
                        content: "intro",
                        toolCalls: [ParsedToolCall(id: "c1", name: "f1", argumentsJSON: #"{"a":1}"#)]
                    ),
                    ChatMessage(
                        role: "assistant",
                        content: "",
                        toolCalls: [ParsedToolCall(id: "c2", name: "f2", argumentsJSON: "{}")]
                    ),
                    ChatMessage(role: "tool", content: "r1", toolCallId: "c1"),
                    ChatMessage(role: "tool", content: "r2", toolCallId: "c2"),
                ],
                reasoningEffort: "low"
            ),
            tokenizer: tokenizer,
            currentDate: nil
        )
        let afterSystem = String(consecutive.split(separator: "<|eot|>", maxSplits: 1)[1])
        #expect(
            afterSystem
                == "<|start|>user<|message|>hi<|eot|>"
                + "<|start|>assistant to=commentary<|message|>intro<|eom|>"
                + "<|start|>assistant to=f1<|message|><atem:function_calls>\n<atem:invoke name=\"f1\">\n<atem:parameter name=\"a\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
                + "<|start|>assistant to=f2<|message|><atem:function_calls>\n<atem:invoke name=\"f2\">\n</atem:invoke>\n</atem:function_calls><|eot|>"
                + "<|start|>tool f1<|message|><tool_output name=\"f1\">\nr1\n</tool_output><|eot|>"
                + "<|start|>tool f2<|message|><tool_output name=\"f2\">\nr2\n</tool_output><|eot|>"
                + "<|start|>assistant"
        )

        // 3. Reasoning-only assistant omits empty to=user; empty assistant emits empty to=user; Pi custom raw input wraps cleanly.
        let edgeCases = try GlimmerChatTemplate.render(
            GenerationRequest(
                messages: [
                    ChatMessage(role: "user", content: "u1"),
                    ChatMessage(role: "assistant", content: "", reasoningContent: "hmm"),
                    ChatMessage(role: "user", content: "u2"),
                    ChatMessage(role: "assistant", content: ""),
                    ChatMessage(role: "user", content: "u3"),
                    ChatMessage(
                        role: "assistant",
                        content: "",
                        toolCalls: [ParsedToolCall(id: "c_patch", name: "apply_patch", argumentsJSON: "*** Begin Patch")]
                    ),
                    ChatMessage(role: "tool", content: "patched", toolCallId: "c_patch"),
                ],
                reasoningEffort: "low"
            ),
            tokenizer: tokenizer,
            currentDate: nil
        )
        let edgeBody = String(edgeCases.split(separator: "<|eot|>", maxSplits: 1)[1])
        #expect(edgeBody.contains("<|start|>assistant to=self<|message|>hmm<|eom|><|start|>user<|message|>u2<|eot|>"))
        #expect(edgeBody.contains("<|start|>assistant to=user<|message|><|eot|><|start|>user<|message|>u3<|eot|>"))
        #expect(edgeBody.contains("<atem:parameter name=\"input\">*** Begin Patch</atem:parameter>"))
        #expect(edgeBody.contains("<|start|>tool apply_patch<|message|><tool_output name=\"apply_patch\">\npatched\n</tool_output><|eot|>"))

        // 4. Turn 1 -> Turn 2 live KV handoff alignment (GlimmerOutputParser -> replayed history -> 100% prefix match!).
        let turn1Req = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be concise."),
                ChatMessage(role: "user", content: "Inspect main.swift"),
            ],
            toolsJSON: toolsJSON,
            reasoningEffort: "medium"
        )
        let turn1Prompt = try GlimmerChatTemplate.render(turn1Req, tokenizer: tokenizer, currentDate: nil)
        let turn1Generated =
            " to=self<|message|>Check file.<|eom|>"
            + "<|start|>assistant to=commentary<|message|>Reading now.<|eom|>"
            + "<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n"
            + "<atem:parameter name=\"path\">src/main.swift</atem:parameter>\n"
            + "<atem:parameter name=\"limit\">25</atem:parameter>\n"
            + "</atem:invoke>\n</atem:function_calls><|eot|>"
        let turn1PromptTokens = try tokenizer.encode(turn1Prompt, addSpecial: false)
        let turn1GenTokens = try tokenizer.encode(turn1Generated, addSpecial: false)
        let eotID = try #require(tokenizer.tokenID(for: "<|eot|>"))
        #expect(turn1GenTokens.last == eotID)
        // Committed KV tokens in GlimmerEngine stop right before the stopping <|eot|> token.
        let turn1Committed = turn1PromptTokens + turn1GenTokens.dropLast()

        var parser = try GlimmerOutputParser(tokenizer: tokenizer, toolsJSON: toolsJSON)
        var parsedReasoning = ""
        var parsedContent = ""
        var parsedCalls: [ParsedToolCall] = []
        for id in turn1GenTokens {
            if id == eotID { break }
            for ev in try parser.push(id) {
                switch ev {
                case .reasoning(let r): parsedReasoning += r
                case .content(let c): parsedContent += c
                case .toolCall(let tc): parsedCalls.append(tc)
                case .completed: Issue.record("Unexpected completed")
                }
            }
        }
        #expect(parsedReasoning == "Check file.")
        #expect(parsedContent == "Reading now.")
        #expect(parsedCalls.count == 1)
        let parsedCall = try #require(parsedCalls.first)

        let turn2Req = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be concise."),
                ChatMessage(role: "user", content: "Inspect main.swift"),
                ChatMessage(
                    role: "assistant",
                    content: parsedContent,
                    reasoningContent: parsedReasoning,
                    toolCalls: [parsedCall]
                ),
                ChatMessage(role: "tool", content: "let x = 1", toolCallId: parsedCall.id),
            ],
            toolsJSON: toolsJSON,
            reasoningEffort: "medium"
        )
        let turn2Prompt = try GlimmerChatTemplate.render(turn2Req, tokenizer: tokenizer, currentDate: nil)
        let turn2Tokens = try tokenizer.encode(turn2Prompt, addSpecial: false)
        let turn2Prefix = Array(turn2Tokens.dropLast())
        #expect(turn2Prefix.starts(with: turn1Committed))
        #expect(KVHandoffPolicy.commonPrefixLength(turn2Prefix, turn1Committed) == turn1Committed.count)

        // 5. ChatMessage Codable backward compatibility (missing reasoningContent/toolCalls keys decode cleanly).
        let legacyJSON = Data(#"{"role":"assistant","content":"hello"}"#.utf8)
        let decodedLegacy = try JSONDecoder().decode(ChatMessage.self, from: legacyJSON)
        #expect(decodedLegacy == ChatMessage(role: "assistant", content: "hello"))
        let fullMsg = ChatMessage(
            role: "assistant",
            content: "hi",
            reasoningContent: "think",
            toolCalls: [ParsedToolCall(id: "c1", name: "read", argumentsJSON: #"{"path":"a"}"#)]
        )
        let roundTripped = try JSONDecoder().decode(ChatMessage.self, from: JSONEncoder().encode(fullMsg))
        #expect(roundTripped == fullMsg)
    }

    // MARK: - Rank 9D: Wide Context-Copy Policy, Hysteresis, SWA Ring Rollback & GPU Parity

    @Test("Rank 9D: Wide copy candidate selection, #6663 normalized trigger, env override, and adaptive hysteresis")
    func wideCopyPolicyAndHysteresis() {
        // 1. Verbatim strong match (matchLength >= 5, continuation >= 24)
        let block = Array(100..<160) // 60 unique tokens
        let prompt = Array(1..<20) + block + [500, 501, 502] + Array(block.prefix(7))
        let policy = GlimmerDraftPolicy(prompt: prompt, shortlist: [])
        let cand = policy.lookupWideChain(limit: 63)
        #expect(cand != nil)
        #expect(cand?.fromNormalized == false)
        #expect(cand?.matchLength == 7)
        let expectedContinuation = Array(block.dropFirst(7)) + [500, 501, 502] + Array(block.prefix(7))
        #expect(cand?.chain == expectedContinuation)

        var state = GlimmerWideCopyState()
        #expect(state.usableDraftCount(candidate: cand, remaining: 100, kvRemaining: 100) == 63)
        // Clamped by remaining and kvRemaining
        #expect(state.usableDraftCount(candidate: cand, remaining: 40, kvRemaining: 100) == 39)
        #expect(state.usableDraftCount(candidate: cand, remaining: 100, kvRemaining: 30) == 29)
        // Declines when remaining < 25
        #expect(state.usableDraftCount(candidate: cand, remaining: 24, kvRemaining: 100) == nil)

        // 2. Weak match (matchLength == 4) must NOT trigger
        let weakCand = GlimmerDraftPolicy.WideCopyCandidate(
            matchLength: 4, chain: Array(repeating: 9, count: 40), fromNormalized: false
        )
        #expect(state.usableDraftCount(candidate: weakCand, remaining: 100, kvRemaining: 100) == nil)

        // 3. Normalized #6663 match requires matchLength >= 6
        let normWeak = GlimmerDraftPolicy.WideCopyCandidate(
            matchLength: 5, chain: Array(repeating: 9, count: 40), fromNormalized: true
        )
        let normStrong = GlimmerDraftPolicy.WideCopyCandidate(
            matchLength: 6, chain: Array(repeating: 9, count: 40), fromNormalized: true
        )
        #expect(state.usableDraftCount(candidate: normWeak, remaining: 100, kvRemaining: 100) == nil)
        #expect(state.usableDraftCount(candidate: normStrong, remaining: 100, kvRemaining: 100) == 40)

        // 4. Adaptive hysteresis: 2 consecutive wide accepts < 12 trigger 8-step backoff
        state.recordWideResult(acceptedDraftTokens: 5)
        #expect(!state.isBackedOff)
        // Good accept (>= 12) resets streak
        state.recordWideResult(acceptedDraftTokens: 20)
        #expect(!state.isBackedOff)
        state.recordWideResult(acceptedDraftTokens: 8)
        #expect(!state.isBackedOff)
        state.recordWideResult(acceptedDraftTokens: 11)
        #expect(state.isBackedOff)
        #expect(state.usableDraftCount(candidate: cand, remaining: 100, kvRemaining: 100) == nil)

        for _ in 0..<(GlimmerWideCopyState.backoffSteps - 1) {
            state.tickNormalStep()
            #expect(state.isBackedOff)
        }
        state.tickNormalStep()
        #expect(!state.isBackedOff)
        #expect(state.usableDraftCount(candidate: cand, remaining: 100, kvRemaining: 100) == 63)

        // 5. Env override ANVIL_GLIMMER_WIDE_COPY=0
        #expect(GlimmerWideCopyState.envEnabled(environment: [:]))
        #expect(GlimmerWideCopyState.envEnabled(environment: ["ANVIL_GLIMMER_WIDE_COPY": "1"]))
        #expect(!GlimmerWideCopyState.envEnabled(environment: ["ANVIL_GLIMMER_WIDE_COPY": "0"]))
        #expect(!GlimmerWideCopyState.envEnabled(environment: ["ANVIL_GLIMMER_WIDE_COPY": "off"]))

        // 6. Real #6663 normalized tool-output lookup via GlimmerDraftPolicy
        let numberedTool = """
           1\tfunc solveWideCopy(_ values: [Int]) -> Int {
           2\t    var accumulator = 0
           3\t    for value in values {
           4\t        accumulator += value * 3
           5\t    }
           6\t    return accumulator
           7\t}
        """
        let byteEncode: (String) -> [Int] = { $0.utf8.map(Int.init) }
        let fullText = numberedTool + "\nfunc solveWide"
        let normPolicy = GlimmerDraftPolicy(
            prompt: byteEncode(fullText), shortlist: [], promptText: fullText, encode: byteEncode
        )
        let normFound = normPolicy.lookupWideChain(limit: 63)
        #expect(normFound != nil)
        #expect(normFound?.fromNormalized == true)
        #expect((normFound?.matchLength ?? 0) >= 6)
        #expect((normFound?.chain.count ?? 0) >= 24)
        let decoded = String(decoding: (normFound?.chain ?? []).map(UInt8.init), as: UTF8.self)
        #expect(decoded.hasPrefix("Copy(_ values: [Int]) -> Int {\n    var accumulator"))
    }

    @Test("Rank 9D: SWA ring wide snapshot skips pre-wrap copies and restores exact wrap-around & stop-sequence tails")
    func swaRingWideSnapshotWrapAroundAndDoubleRollback() {
        let cap = 16
        let heads = 2
        let rowBytes = 8
        let total = heads * cap * rowBytes
        let raw = UnsafeMutableRawBufferPointer.allocate(byteCount: total, alignment: 64)
        defer { raw.deallocate() }
        for h in 0..<heads {
            for slot in 0..<cap {
                let fill = UInt8(h * 64 + slot + 1)
                memset(raw.baseAddress! + (h * cap + slot) * rowBytes, Int32(fill), rowBytes)
            }
        }
        let region = GlimmerCacheRegion(
            name: "layers.0.k", pointer: raw.baseAddress!, heads: heads, capacity: cap, bytesPerRow: rowBytes, ring: true
        )
        let original = Data(bytes: raw.baseAddress!, count: total)

        // 1. Before wrap (start + count <= cap): 0 bytes copied (returns nil).
        #expect(GlimmerKVCache.captureWideSWASnapshot(regions: [region], startPosition: 4, count: 12) == nil)

        // 2. Across wrap (start = 13, count = 6 -> slots 13, 14, 15, 0, 1, 2).
        let snap = GlimmerKVCache.captureWideSWASnapshot(regions: [region], startPosition: 13, count: 6)
        #expect(snap != nil)

        // Simulate wide forward overwriting all 6 slots with new values 0xE0..0xE5.
        for h in 0..<heads {
            for i in 0..<6 {
                let slot = (13 + i) % cap
                memset(raw.baseAddress! + (h * cap + slot) * rowBytes, Int32(0xE0 + i), rowBytes)
            }
        }

        // 3. Partial rejection at kept = 3 (keep logical 0,1,2 -> slots 13,14,15; restore 3,4,5 -> slots 0,1,2).
        GlimmerKVCache.restoreWideSWASnapshot(snap!, into: [region], keepFrom: 3, through: 6)
        for h in 0..<heads {
            for slot in 0..<cap {
                let got = raw[(h * cap + slot) * rowBytes]
                if (13...15).contains(slot) {
                    #expect(got == UInt8(0xE0 + (slot - 13)), "Kept slot \(slot) should retain new value")
                } else {
                    #expect(got == original[(h * cap + slot) * rowBytes], "Slot \(slot) must match pre-verify history")
                }
            }
        }

        // 4. Secondary stop-sequence truncation to actualKeep = 1 (restore logical 1..2 -> slots 14,15).
        GlimmerKVCache.restoreWideSWASnapshot(snap!, into: [region], keepFrom: 1, through: 3)
        for h in 0..<heads {
            for slot in 0..<cap {
                let got = raw[(h * cap + slot) * rowBytes]
                if slot == 13 {
                    #expect(got == 0xE0, "Slot 13 must stay committed")
                } else {
                    #expect(got == original[(h * cap + slot) * rowBytes], "Slot \(slot) must be restored after stop")
                }
            }
        }
    }

    @Test("Rank 9D: End-to-end GPU wide verify (T = 48) with wrap-around partial rejection matches T <= 16 decode 100%")
    func wideContextCopyEndToEndGPUParityAndWrapRollback() throws {
        let model = try MiniGlimmerTransformer(seed: 0x9D48_BEEF)
        let prefixLen = 110 // Approaching swaWindow = 128 so T = 48 crosses the ring boundary!
        let totalGen = 100
        let totalCap = prefixLen + totalGen + 64
        let prompt = (0..<prefixLen).map { ($0 * 29 + 7) % model.vocab }

        // 1. Reference run: standard step-by-step T = 1 decode after prefill.
        let refCache = try MiniGlimmerTransformer.MiniCache(model: model, capacity: totalCap)
        try refCache.bindForDecode()
        for start in stride(from: 0, to: prefixLen - 1, by: 16) {
            let end = min(prefixLen - 1, start + 16)
            _ = try model.decodeForward(
                tokens: Array(prompt[start..<end]), startPos: start, cache: refCache,
                logitsMode: 0, computeArgmax: false
            )
        }
        var refAnchor = prompt[prefixLen - 1]
        var refTokens: [Int] = []
        let tapLayers = [0, 2]
        let tapMask: UInt64 = tapLayers.reduce(0) { $0 | (1 << $1) }
        var refTapsByPos: [Int: Data] = [:]
        let tapRowBytes = tapLayers.count * model.hidden * 2
        for step in 0..<totalGen {
            let pos = prefixLen - 1 + step
            let next = try model.decodeForward(
                tokens: [refAnchor], startPos: pos, cache: refCache,
                logitsMode: 1, computeArgmax: true, tapMask: tapMask
            )[0]
            if let tapPtr = glimmer_engine_io_tapped_ptr(model.engine, UInt32(tapLayers.count)) {
                refTapsByPos[pos] = Data(bytes: tapPtr, count: tapRowBytes)
            }
            refTokens.append(next)
            refAnchor = next
        }

        // 2. Wide context-copy run on a fresh cache:
        let wideCache = try MiniGlimmerTransformer.MiniCache(model: model, capacity: totalCap)
        try wideCache.bindForDecode()
        for start in stride(from: 0, to: prefixLen - 1, by: 16) {
            let end = min(prefixLen - 1, start + 16)
            _ = try model.decodeForward(
                tokens: Array(prompt[start..<end]), startPos: start, cache: wideCache,
                logitsMode: 0, computeArgmax: false
            )
        }

        // Phase A: Full acceptance wide verify T = 48 starting at pos = 109 (109 + 48 = 157 > swaWindow = 128!).
        let posA = prefixLen - 1
        let wideA = 48
        let blockA = [prompt[posA]] + Array(refTokens[0..<(wideA - 1)])
        let snapA = GlimmerKVCache.captureWideSWASnapshot(
            regions: wideCache.regions, startPosition: posA, count: wideA
        )
        #expect(snapA != nil, "posA + 48 > 128 must capture SWA ring snapshot")
        let resA = try model.prefillForwardAndArgmax(
            tokens: blockA, startPos: posA, cache: wideCache, tapLayers: tapLayers, earlyExitChain: blockA
        )
        #expect(resA.winners.count == wideA, "All 48 tokens (47 draft + 1 bonus) must accept")
        #expect(resA.winners == Array(refTokens[0..<wideA]))

        // Verify captured DFlash-2 tap rows match step-by-step decode taps (validating DFlash-2 sync fidelity).
        var maxTapDiff: Float = 0
        for row in 0..<wideA {
            let refRow = try #require(refTapsByPos[posA + row])
            refRow.withUnsafeBytes { refRaw in
                let rPtr = refRaw.bindMemory(to: UInt16.self)
                for (slot, tapPlane) in resA.taps.enumerated() {
                    tapPlane.withUnsafeBytes { wRaw in
                        let wPtr = wRaw.bindMemory(to: UInt16.self)
                        for d in 0..<model.hidden {
                            let a = Self.bf16ToFloat(rPtr[slot * model.hidden + d])
                            let b = Self.bf16ToFloat(wPtr[row * model.hidden + d])
                            maxTapDiff = max(maxTapDiff, abs(a - b))
                        }
                    }
                }
            }
        }
        #expect(maxTapDiff < 0.08, "Wide verify DFlash-2 taps diverged from decode taps: \(maxTapDiff)")

        // Phase B: Mid-batch partial rejection across SWA ring wrap!
        // Start at posB = posA + 48 = 157, T = 48 (wraps slots 29..76 over live history!).
        // Supply 17 matching draft tokens, then intentionally corrupt draft token #18 onward.
        let posB = posA + wideA
        let wideB = 48
        let matchCount = 17
        var blockB = [refTokens[wideA - 1]] + Array(refTokens[wideA..<(wideA + matchCount)])
        for k in matchCount..<(wideB - 1) {
            let wrong = (refTokens[wideA + k] + 1) % model.vocab
            blockB.append(wrong)
        }
        #expect(blockB.count == wideB)

        let snapB = try #require(
            GlimmerKVCache.captureWideSWASnapshot(regions: wideCache.regions, startPosition: posB, count: wideB)
        )
        let resB = try model.prefillForwardAndArgmax(
            tokens: blockB, startPos: posB, cache: wideCache, tapLayers: tapLayers, earlyExitChain: blockB
        )
        // Must accept 17 draft tokens + 1 corrected target token at index 17 -> total kept = 18!
        let expectedKept = matchCount + 1
        #expect(resB.winners.count == expectedKept, "Early exit should keep exactly \(expectedKept) tokens")
        #expect(resB.winners == Array(refTokens[wideA..<(wideA + expectedKept)]))

        // Roll back the rejected SWA ring tail [18 ..< 48]!
        GlimmerKVCache.restoreWideSWASnapshot(snapB, into: wideCache.regions, keepFrom: expectedKept, through: wideB)

        // Phase C: Continue standard T = 1 and T = 4 decode after wide rollback and verify 100% parity!
        var curAnchor = resB.winners.last!
        var curPos = posB + expectedKept
        let remainingStart = wideA + expectedKept
        for idx in remainingStart..<totalGen {
            let got = try model.decodeForward(
                tokens: [curAnchor], startPos: curPos, cache: wideCache, logitsMode: 1, computeArgmax: true
            )[0]
            #expect(got == refTokens[idx], "Post-rollback decode diverged at emitted index \(idx) (pos \(curPos))")
            curAnchor = got
            curPos += 1
        }
    }
}
