import AnvilCore
import CAnvilMetalCore
import CAnvilMistral5
import Foundation

/// Owns the single-layer MTP engine. Its target owns the shared Metal queue and mapped weights.
final class Mistral5Drafter {
    private let runtime: MetalRuntime
    private let engine: OpaquePointer
    private let vocabulary: UInt32
    private let hiddenBytes: Int
    private let supportsActiveRows: Bool
    private let sparseIDs: ManagedMetalBuffer
    private let sparseProbabilities: ManagedMetalBuffer

    /// The companion predicts three tokens. The native sampler exports at most 1024 entries per row.
    private static let depth = 3
    private static let stride = 1024

    /// Resolves an explicit path, an embedded companion or a sibling Hugging Face snapshot.
    static func directory(for config: AnvilConfiguration, target: URL) throws -> URL? {
        let requested = config.drafter
        switch requested {
        case "none", "off": return nil
        case "mtp_stock": throw AnvilEngineError.unsupportedModel("MTP requires the mtp_rtr2 companion")
        case nil, "auto", "mtp", "mtp_rtr2": break
        case let path?:
            let root = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true)
            return try variant(in: root, named: "mtp_rtr2")
        }

        let name = "mtp_rtr2"
        var candidates = [target.appending(path: "mtp/\(name)"), target.appending(path: name)]
        let snapshots = target.deletingLastPathComponent()
        var hubs: [URL] = []
        if snapshots.lastPathComponent == "snapshots" {
            hubs.append(snapshots.deletingLastPathComponent().deletingLastPathComponent())
        }
        if let home = config.hfHome {
            hubs.append(URL(fileURLWithPath: AnvilPaths.expandPath(home)).appending(path: "hub"))
        }
        for hub in hubs {
            let repo = hub.appending(path: "models--shinmegamiboson--Mistral-5-Nano-LookAtMyQuant-mtp")
            if let ref = try? String(contentsOf: repo.appending(path: "refs/main"), encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines),
                ref.count == 40, ref.allSatisfy(\.isHexDigit)
            {
                candidates.append(repo.appending(path: "snapshots/\(ref)/\(name)"))
            }
        }
        if let found = candidates.first(where: hasWeights) { return found }
        guard requested == nil || requested == "auto" else {
            throw AnvilEngineError.checkpointNotFound("Mistral 5 \(name) companion")
        }
        return nil
    }

    private static func variant(in root: URL, named name: String) throws -> URL {
        if hasWeights(root) { return root }
        let variant = root.appending(path: name)
        guard hasWeights(variant) else { throw AnvilEngineError.checkpointNotFound(root.path) }
        return variant
    }

    private static func hasWeights(_ url: URL) -> Bool {
        ["manifest.json", "dense.safetensors", "experts.bin", "codebooks.pt"].allSatisfy {
            FileManager.default.isReadableFile(atPath: url.appending(path: $0).path)
        }
    }

    init(directory: URL, weights: Mistral5Weights, target: OpaquePointer, runtime: MetalRuntime) throws {
        self.runtime = runtime
        var descriptor = try weights.mtpDescriptor(directory: directory)
        vocabulary = descriptor.draft_vocab_size
        hiddenBytes = Int(descriptor.dim) * 2
        supportsActiveRows = descriptor.full_lm_head.kind == M5_LIN_CERT5P1.rawValue
        guard vocabulary > 0, descriptor.draft_head.M == vocabulary else {
            throw AnvilEngineError.invalidManifest("Missing MTP vocabulary projection")
        }
        let byteCount = Self.depth * Self.stride * MemoryLayout<UInt32>.stride
        sparseIDs = try runtime.allocate(byteCount: byteCount)
        sparseProbabilities = try runtime.allocate(byteCount: byteCount)

        // The shared constructor requires non-null source strings, but reuses both compiled libraries.
        var error = [CChar](repeating: 0, count: 8192)
        let size = error.count
        guard let engine = m5_mtp_create_shared(nil, "", "", &descriptor, target, &error, size) else {
            let message = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("Cannot create Mistral MTP. \(message)")
        }
        self.engine = engine
    }

    deinit { m5_mtp_destroy(engine) }

    /// Includes rare prompt tokens in the greedy shortlist. Sampled verification uses contiguous draft IDs.
    func prepare(prompt: [Int], greedy: Bool) throws {
        guard greedy, supportsActiveRows else {
            try checkMistral5(m5_mtp_set_active_rows(engine, nil, 0), "clear active draft rows")
            return
        }
        let extras = Set(prompt.lazy.map(UInt32.init).filter { $0 >= self.vocabulary })
        let rows = Array(0..<vocabulary) + extras.sorted()
        try checkMistral5(m5_mtp_set_active_rows(engine, rows, UInt32(rows.count)), "set active draft rows")
    }

    /// Pairs target hidden state at position i with the embedding of token i + 1.
    func prefill(tokens: [UInt32], position: Int, hidden: LamqPtrView, cache: M5DsaCacheViews) throws {
        var cache = cache
        try checkMistral5(
            m5_mtp_kv_only_step(
                engine, UInt32(tokens.count), UInt32(position), 1, tokens, LamqPtrView(), hidden, &cache
            ), "prefill MTP KV"
        )
    }

    /// Prefills MTP KV in batched Metal 4 command buffers (`1...4096` tokens).
    func prefillBatched(tokens: [UInt32], position: Int, hidden: LamqPtrView, cache: M5DsaCacheViews) throws {
        var cache = cache
        try checkMistral5(
            m5_mtp_kv_prefill(
                engine, UInt32(tokens.count), UInt32(position), 1, tokens, LamqPtrView(), hidden, &cache
            ), "batched prefill MTP KV"
        )
    }

    /// Flushes all but the final committed row of the last step into MTP KV and returns the
    /// final target hidden row (`dim` BF16 values) so Turn 2 can pair it with the next token.
    func flushPendingForHandoff(
        previous: Mistral5Verification, hidden: LamqPtrView, position: Int, cache: M5DsaCacheViews
    ) throws -> [UInt16] {
        guard !previous.path.isEmpty, previous.path.count == previous.tokens.count,
            let source = UnsafeRawPointer(bitPattern: UInt(hidden.ptr))
        else { throw AnvilEngineError.internalError("Missing Mistral 5 handoff state") }
        let count = previous.path.count
        let start = position - count
        if count > 1 {
            let prefixPath = Array(previous.path.prefix(count - 1))
            let prefixTokens = Array(previous.tokens.prefix(count - 1))
            try withPathHidden(prefixPath, hidden: hidden) { view in
                try prefill(tokens: prefixTokens, position: start, hidden: view, cache: cache)
            }
        }
        let lastNode = Int(previous.path[count - 1])
        var row = [UInt16](repeating: 0, count: hiddenBytes / 2)
        row.withUnsafeMutableBytes { dst in
            if let base = dst.baseAddress {
                base.copyMemory(from: source.advanced(by: lastNode * hiddenBytes), byteCount: hiddenBytes)
            }
        }
        return row
    }

    /// Completes the final MTP KV row at `position` using a saved BF16 target hidden row and `token`.
    func appendSingleHidden(
        token: UInt32, position: Int, hiddenRow: [UInt16], cache: M5DsaCacheViews
    ) throws {
        guard hiddenRow.count * 2 == hiddenBytes else {
            throw AnvilEngineError.internalError("Invalid Mistral 5 saved hidden row size")
        }
        try hiddenRow.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            let view = LamqPtrView(ptr: UInt64(UInt(bitPattern: base)), nbytes: UInt64(bytes.count))
            try prefill(tokens: [token], position: position, hidden: view, cache: cache)
        }
    }

    /// Overwrites the previously speculative suffix with verified hidden states before scoring the next row.
    ///
    /// When `lookup` supplies verbatim or `#6663`-normalized candidates in greedy mode, step 0 passes
    /// them into the native MTP lookup gate (`p_hi5_idx_reduce_top2` / `p_cert5p1_lookup_gate`) and
    /// also supports zero-extra-step mid-tree SA-IS grafting up to the native `T <= 8` window.
    func propose(
        previous: Mistral5Verification, hidden: LamqPtrView, position: Int, remaining: Int,
        cache: M5DsaCacheViews, sampler: inout Mistral5Sampler,
        lookup: PromptLookup? = nil, eosID: Int = -1, lookupCooling: Bool = false
    ) throws -> (proposals: Mistral5Proposals, fromLookup: Bool) {
        let maxVerifyProposals = min(7, remaining - 1)
        let depth = min(Self.depth, maxVerifyProposals)
        let start = position - previous.tokens.count
        var cache = cache
        var result = Mistral5Proposals()
        var tokens = previous.tokens
        var ids = [UInt32](repeating: 0, count: 2)
        var probabilities = [Float](repeating: 0, count: 2)

        // Prepare up to 2 distinct prompt-lookup candidates for step-0 native draft-head gating.
        // On 24 GB NVMe streaming, proposing T=8 doubles cold expert reads (80 vs 40 routes), so
        // gate long spans strictly by match length and rank-0 draft agreement.
        let gateVocab = supportsActiveRows ? Int(sampler.config.V) : Int(vocabulary)
        var lookupCands: [(matchLen: Int, span: [Int], allowNormProb: Bool)] = []
        if sampler.greedy, let lookup, !lookupCooling, maxVerifyProposals >= 3 {
            let raw = lookup.proposeMulti(limit: maxVerifyProposals, minLen: 4, maxBranches: 2)
            for match in raw {
                let spCap: Int
                let allowNormProb: Bool
                if match.matchLength >= 10 {
                    spCap = maxVerifyProposals
                    allowNormProb = false
                } else if match.matchLength >= 6 {
                    spCap = min(maxVerifyProposals, 4)
                    allowNormProb = false
                } else {
                    spCap = min(maxVerifyProposals, 3)
                    allowNormProb = match.fromNormalized
                }
                var span = Array(match.span.prefix(spCap))
                if eosID >= 0, let eosIdx = span.firstIndex(of: eosID) {
                    span = Array(span.prefix(eosIdx + 1))
                }
                if let first = span.first, (0..<gateVocab).contains(first) {
                    lookupCands.append((match.matchLength, span, allowNormProb))
                }
            }
        }
        let lookupFirstIDs: [UInt32] = lookupCands.map { UInt32($0.span[0]) }
        var lookupStats = [Float](repeating: 0, count: max(2, lookupFirstIDs.count * 2))

        for index in 0..<depth {
            let offset = index == 0 ? start : position + index - 1
            guard offset >= 0, offset + tokens.count <= cache.cap else {
                throw AnvilEngineError.internalError("MTP KV position exceeds its allocation")
            }
            let nLookup = index == 0 ? UInt32(lookupFirstIDs.count) : 0
            func step(_ input: LamqPtrView) throws {
                let rc: Int32 = lookupFirstIDs.withUnsafeBufferPointer { candPtr in
                    lookupStats.withUnsafeMutableBufferPointer { statPtr in
                        m5_mtp_step_fused_kv(
                            engine, UInt32(tokens.count), UInt32(offset), 1, tokens, LamqPtrView(), input,
                            &cache, LamqPtrView(), sampler.scoreMode, LamqPtrView(), &ids, &probabilities,
                            nLookup, nLookup > 0 ? candPtr.baseAddress : nil, 1,
                            nLookup > 0 ? statPtr.baseAddress : nil, sampler.draftMargin
                        )
                    }
                }
                try checkMistral5(rc, "MTP draft step")
            }
            if index == 0 {
                try withPathHidden(previous.path, hidden: hidden, step)
            } else {
                // A null hidden view reuses the previous output in the native MTP buffer.
                try step(LamqPtrView())
            }
            if sampler.greedy {
                if index == 0, !lookupCands.isEmpty {
                    var bestScore: Float = -1
                    var chosenSpan: [Int]?
                    for (ci, cand) in lookupCands.enumerated() {
                        let prob = lookupStats[ci * 2]
                        let rank = Int(lookupStats[ci * 2 + 1].rounded())
                        let passes = (rank == 0) || (cand.allowNormProb && prob >= 0.30)
                        if passes && prob > bestScore {
                            bestScore = prob
                            chosenSpan = cand.span
                        }
                    }
                    if let span = chosenSpan {
                        result.tokens = span.map(UInt32.init)
                        result.alternative = nil
                        return (result, true)
                    }
                }
                if index == 0, remaining >= depth + 2, ids[0] != ids[1], probabilities[1] > 0 {
                    result.alternative = ids[1]
                }
                result.tokens.append(ids[0])
                // Mid-tree SA-IS graft: after a confident step-0 token (p >= 0.55), graft a >=6-token
                // verbatim suffix while capping span length by match strength to avoid wasted NVMe routes.
                if index == 0, let lookup, !lookupCooling,
                    probabilities[0] >= 0.55, Int(ids[0]) != eosID, maxVerifyProposals >= 2
                {
                    let graftLimit = min(6, maxVerifyProposals - 1)
                    if let graft = lookup.proposeGraft(nextToken: Int(ids[0]), limit: graftLimit, minLen: 6) {
                        let cappedLen = graft.matchLength >= 10 ? graftLimit : min(3, graftLimit)
                        var span = Array(graft.span.prefix(cappedLen))
                        if eosID >= 0, let eosIdx = span.firstIndex(of: eosID) {
                            span = Array(span.prefix(eosIdx + 1))
                        }
                        if !span.isEmpty {
                            result.tokens.append(contentsOf: span.map(UInt32.init))
                            result.alternative = nil
                            return (result, true)
                        }
                    }
                }
                if eosID >= 0, Int(ids[0]) == eosID { break }
            } else {
                guard try sample(row: index, into: &result, sampler: &sampler) else { break }
            }
            guard let last = result.tokens.last, last < sampler.config.V else {
                throw AnvilEngineError.internalError("MTP returned an invalid token")
            }
            tokens = [last]
        }
        return (result, false)
    }

    /// A branch can select non-contiguous rows from the target's ping-pong readout.
    private func withPathHidden(
        _ path: [UInt32], hidden: LamqPtrView, _ operation: (LamqPtrView) throws -> Void
    ) throws {
        if path.enumerated().allSatisfy({ $0.offset == $0.element }) {
            return try operation(hidden)
        }
        guard let source = UnsafeRawPointer(bitPattern: UInt(hidden.ptr)) else {
            throw AnvilEngineError.internalError("Missing target readout")
        }
        try withUnsafeTemporaryAllocation(byteCount: path.count * hiddenBytes, alignment: 16) { buffer in
            for (row, node) in path.enumerated() {
                buffer.baseAddress!.advanced(by: row * hiddenBytes).copyMemory(
                    from: source.advanced(by: Int(node) * hiddenBytes), byteCount: hiddenBytes
                )
            }
            try operation(LamqPtrView(ptr: UInt64(UInt(bitPattern: buffer.baseAddress)), nbytes: UInt64(buffer.count)))
        }
    }

    /// Retains the full filtered proposal distribution for exact residual sampling on rejection.
    private func sample(
        row: Int, into result: inout Mistral5Proposals, sampler: inout Mistral5Sampler
    ) throws -> Bool {
        var config = sampler.config
        config.V = vocabulary
        config.flags = 4
        config.top_k = config.top_k == 0 ? UInt32(Self.stride) : min(config.top_k, UInt32(Self.stride))
        var u = sampler.draw()
        var token: UInt32 = 0
        var probability: Float = 0
        var count: UInt32 = 0
        let ids = sparseIDs.pointer.assumingMemoryBound(to: UInt32.self) + row * Self.stride
        let probabilities = sparseProbabilities.pointer.assumingMemoryBound(to: Float.self) + row * Self.stride
        try checkMistral5(
            m5_mtp_sample_scratch(engine, &config, &u, &token, &probability, &count, ids, probabilities),
            "sample draft logits"
        )
        // A radix fallback can report UINT32_MAX. Discard that proposal instead of using incomplete q.
        guard count > 0, count <= Self.stride, probability.isFinite, probability > 0 else { return false }
        result.tokens.append(token)
        result.probabilities.append(probability)
        result.counts.append(count)
        result.sparseIDs = sparseIDs.view
        result.sparseProbabilities = sparseProbabilities.view
        result.stride = UInt32(Self.stride)
        return true
    }
}
