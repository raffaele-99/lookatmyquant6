import CAnvilGlimmer
import CAnvilMetalCore
import Foundation

/// Bounded workspace for a single prompt. Reuses the same activation buffers for every chunk.
final class GlimmerPrefill {
    let chunkSize: Int
    private let input: ManagedMetalBuffer
    private let output: ManagedMetalBuffer
    private let captured: [ManagedMetalBuffer]
    private let packed: ManagedMetalBuffer?
    private let model: GlimmerModel
    private let ane: GlimmerANE
    private let hasSTQ: Bool

    init(model: GlimmerModel, ane: GlimmerANE, remaining: Int, taps: Int) throws {
        self.model = model
        self.ane = ane
        let rows = min(2048, remaining)
        chunkSize = rows
        let bytes = model.config.hiddenSize * 2
        let runtime = model.runtime
        input = try runtime.allocate(byteCount: rows * bytes)
        output = try runtime.allocate(byteCount: rows * bytes)
        captured = try (0..<taps).map { _ in try runtime.allocate(byteCount: rows * bytes) }
        // Native prefill clears all dynamic Metal bindings on return. The drafter borrows
        // this buffer directly, so keep it resident until the last prompt append completes.
        packed = taps == 0 ? nil : try runtime.allocate(byteCount: 16 * taps * bytes, dynamic: false)
        hasSTQ = GlimmerANE.hasSTQ(model.prefillLayers)
    }

    /// Populates KV without evaluating the language head. Positive native status permits decode fallback.
    func forward(
        tokens: ArraySlice<Int>, position: Int, cache: GlimmerKVCache,
        sparse: UInt32, draft: GlimmerDrafter?, draftStart: Int
    ) throws -> Bool {
        let c = model.config
        let bytes = c.hiddenSize * 2
        let count = tokens.count
        // Gather only the requested rows. The output plane doubles as the unnormalised input.
        for (row, token) in tokens.enumerated() {
            try model.embeddings.copyRow(token, to: output.pointer + row * bytes)
        }
        try checkGlimmer(
            glimmer_test_scaleless_rmsnorm(
                model.engine, UInt32(count), UInt32(c.hiddenSize), c.rmsNormEps, 1, output.view, input.view
            ), "embedding RMSNorm"
        )
        try ane.prepare(rows: count, hasSTQ: hasSTQ)
        var bindings = cache.bindings
        let capture = position + count > draftStart
        if let draft, capture {
            for (slot, index) in draft.taps.enumerated() {
                bindings[index].tap = captured[slot].activation(bytes: count * bytes)
            }
        }
        let kv = cache.descriptor.pointee
        var args = GlimmerPrefillForwardArgs()
        args.num_layers = UInt32(c.numHiddenLayers)
        args.m = UInt32(count)
        args.hidden = UInt32(c.hiddenSize)
        args.n_kv = UInt32(c.numKeyValueHeads)
        args.start_pos = UInt32(position)
        args.capacity = kv.global_cap
        args.window = kv.swa_window
        args.bits = kv.global_bits
        args.last_layer_kv_only = 1
        args.global_sparse_k = sparse
        args.eps = c.rmsNormEps
        args.post_eps = c.postNormEps ?? 1e-8
        args.qk_scale = c.qkScaleFactor ?? 3.87
        args.input = input.activation(bytes: count * bytes)
        args.output = output.activation(bytes: count * bytes)
        let status = model.prefillLayers.withUnsafeBufferPointer { layers in
            bindings.withUnsafeBufferPointer { caches in
                args.layers = layers.baseAddress
                args.caches = caches.baseAddress
                return glimmer_prefill_forward(model.runtime.context, &args)
            }
        }
        guard status <= 0 else { return false }
        try checkGlimmer(status, "prefill")

        // The draft ABI accepts up to 16 token-major rows per append.
        if let draft, let packed, capture {
            for start in stride(from: max(0, draftStart - position), to: count, by: 16) {
                try Task.checkCancellation()
                let n = min(16, count - start)
                for j in 0..<n {
                    for (slot, tap) in captured.enumerated() {
                        let dest = packed.pointer + (j * captured.count + slot) * bytes
                        memcpy(dest, tap.pointer + (start + j) * bytes, bytes)
                    }
                }
                try draft.append(position: position + start, count: n, packed: packed)
            }
        }
        return true
    }
}

/// Compact 64-row batched prefill verifier for Glimmer dense wide context-copy (`T = 25..64`).
///
/// Reuses `glimmer_prefill_forward` with `last_layer_kv_only = 0`, applies standard final RMSNorm,
/// and evaluates greedy argmax in 16-row panels with early exit on the first mismatch or EOS token.
final class GlimmerWideVerifier {
    static let maxRows = 64

    private let model: GlimmerModel
    private let input: ManagedMetalBuffer
    private let output: ManagedMetalBuffer
    private let captured: [ManagedMetalBuffer]
    private let packed: ManagedMetalBuffer?
    private var logits: ManagedMetalBuffer?

    init(model: GlimmerModel, taps: Int) throws {
        self.model = model
        let bytes = model.config.hiddenSize * 2
        let runtime = model.runtime
        input = try runtime.allocate(byteCount: Self.maxRows * bytes)
        output = try runtime.allocate(byteCount: Self.maxRows * bytes)
        captured = try (0..<taps).map { _ in try runtime.allocate(byteCount: Self.maxRows * bytes) }
        packed = taps == 0 ? nil : try runtime.allocate(byteCount: 16 * taps * bytes, dynamic: false)
    }

    /// Runs a batched dense forward pass and returns the greedy verified prefix, or `nil` if
    /// native prefill declined before mutating the KV cache.
    func verify(
        tokens: [Int],
        position: Int,
        cache: GlimmerKVCache,
        sparse: UInt32,
        draft: GlimmerDrafter?,
        stops: Set<Int>
    ) throws -> GlimmerVerification? {
        let count = tokens.count
        guard (1...Self.maxRows).contains(count) else {
            throw AnvilEngineError.internalError("Invalid Glimmer wide verification width \(count)")
        }
        let c = model.config
        let bytes = c.hiddenSize * 2
        let vocab = c.vocabSize
        for (row, token) in tokens.enumerated() {
            try model.embeddings.copyRow(token, to: output.pointer + row * bytes)
        }
        try checkGlimmer(
            glimmer_test_scaleless_rmsnorm(
                model.engine, UInt32(count), UInt32(c.hiddenSize), c.rmsNormEps, 1, output.view, input.view
            ), "wide verify embedding RMSNorm"
        )

        var bindings = cache.bindings
        if let draft {
            for (slot, index) in draft.taps.enumerated() {
                bindings[index].tap = captured[slot].activation(bytes: count * bytes)
            }
        }
        let kv = cache.descriptor.pointee
        var args = GlimmerPrefillForwardArgs()
        args.num_layers = UInt32(c.numHiddenLayers)
        args.m = UInt32(count)
        args.hidden = UInt32(c.hiddenSize)
        args.n_kv = UInt32(c.numKeyValueHeads)
        args.start_pos = UInt32(position)
        args.capacity = kv.global_cap
        args.window = kv.swa_window
        args.bits = kv.global_bits
        args.last_layer_kv_only = 0
        args.last_token_only = 0
        args.global_sparse_k = sparse
        args.eps = c.rmsNormEps
        args.post_eps = c.postNormEps ?? 1e-8
        args.qk_scale = c.qkScaleFactor ?? 3.87
        args.input = input.activation(bytes: count * bytes)
        args.output = output.activation(bytes: count * bytes)
        let status = model.prefillLayers.withUnsafeBufferPointer { layers in
            bindings.withUnsafeBufferPointer { caches in
                args.layers = layers.baseAddress
                args.caches = caches.baseAddress
                return glimmer_prefill_forward(model.runtime.context, &args)
            }
        }
        guard status <= 0 else { return nil }
        try checkGlimmer(status, "wide verify prefill")

        // Apply final standard (non-centered) RMSNorm into `input` (`output` holds post-last-layer residual).
        try checkGlimmer(
            glimmer_prefill_final_rmsnorm(
                model.runtime.context,
                UInt32(count),
                UInt32(c.hiddenSize),
                c.rmsNormEps,
                UInt32(model.finalNormType),
                output.activation(bytes: count * bytes),
                model.finalNormView,
                1,
                input.activation(bytes: count * bytes)
            ), "wide verify final RMSNorm"
        )

        // Evaluate greedy argmax in 16-row panels and exit as soon as a mismatch or EOS occurs.
        let isCert = model.lmHead.kind == GLIMMER_LIN_CERT4P1.rawValue
            || model.lmHead.kind == GLIMMER_LIN_CERT5P1.rawValue
        let outMult = c.outputMultiplier ?? 0.196116135
        let softcap = c.finalLogitSoftcapping ?? 20
        var path: [Int] = []
        var emitted: [Int] = []
        path.reserveCapacity(count)
        emitted.reserveCapacity(count)

        for offset in stride(from: 0, to: count, by: 16) {
            let panel = min(16, count - offset)
            let panelView = LamqPtrView(
                ptr: input.view.ptr + UInt64(offset * bytes),
                nbytes: UInt64(panel * bytes)
            )
            var winners = [UInt32](repeating: 0, count: panel)
            var computed = false
            if isCert {
                let rc = winners.withUnsafeMutableBufferPointer { buf in
                    glimmer_test_cert_head(model.engine, UInt32(panel), panelView, buf.baseAddress)
                }
                if rc == 0 { computed = true }
            }
            if !computed {
                let logitsBuf: ManagedMetalBuffer
                if let existing = logits {
                    logitsBuf = existing
                } else {
                    let allocated = try model.runtime.allocate(byteCount: 16 * vocab * MemoryLayout<Float>.stride)
                    logits = allocated
                    logitsBuf = allocated
                }
                let logitsView = LamqPtrView(
                    ptr: logitsBuf.view.ptr,
                    nbytes: UInt64(panel * vocab * MemoryLayout<Float>.stride)
                )
                try checkGlimmer(
                    glimmer_engine_project_lm_head(model.engine, UInt32(panel), panelView, logitsView),
                    "wide verify LM head"
                )
                let rc = winners.withUnsafeMutableBufferPointer { buf in
                    glimmer_test_logit_softcap(
                        model.engine, UInt32(panel), UInt32(vocab), outMult, softcap, 0,
                        logitsView, logitsView, buf.baseAddress, nil, nil
                    )
                }
                try checkGlimmer(rc, "wide verify argmax")
            }

            for i in 0..<panel {
                let row = offset + i
                guard winners[i] < UInt32(vocab) else {
                    throw AnvilEngineError.internalError("Invalid Glimmer wide verification token")
                }
                let winner = Int(winners[i])
                path.append(row)
                emitted.append(winner)
                if stops.contains(winner) || row + 1 >= count || winner != tokens[row + 1] {
                    return GlimmerVerification(path: path, tokens: emitted)
                }
            }
        }
        return GlimmerVerification(path: path, tokens: emitted)
    }

    /// Appends the accepted prefix (`0 ..< count`) of captured tap rows to DFlash-2 in 16-row chunks.
    func appendCapturedTaps(to draft: GlimmerDrafter, startPosition: Int, count: Int) throws {
        guard count > 0, let packed, !captured.isEmpty else { return }
        let bytes = model.config.hiddenSize * 2
        for start in stride(from: 0, to: count, by: 16) {
            let n = min(16, count - start)
            for j in 0..<n {
                for (slot, tap) in captured.enumerated() {
                    let dest = packed.pointer + (j * captured.count + slot) * bytes
                    memcpy(dest, tap.pointer + (start + j) * bytes, bytes)
                }
            }
            try draft.append(position: startPosition + start, count: n, packed: packed)
        }
    }
}
