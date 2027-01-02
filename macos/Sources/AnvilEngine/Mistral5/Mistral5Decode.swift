import CAnvilMetalCore
import CAnvilMistral5
import Foundation

/// Converts native return codes into errors with the operation that failed.
func checkMistral5(_ result: Int32, _ operation: String) throws {
    guard result == 0 else { throw AnvilEngineError.internalError("Mistral 5 \(operation) failed (\(result))") }
}

/// Keeps Mistral's strict nucleus cutoff and a request-local, reproducible sequence of uniform draws.
struct Mistral5Sampler {
    let config: LamqSampleCfg
    private var state: UInt64
    var greedy: Bool { config.temp == 0 }
    var scoreMode: Int32 { greedy ? 1 : 3 }

    /// Nucleus sampling requires the full normalisation sum before any pruning.
    var margin: Float {
        guard !greedy, config.min_p > 0, config.top_p == 1 else { return 0 }
        let value = config.temp * log(config.min_p)
        return value.isFinite ? value : 0
    }

    /// Draft-head log-margin for Mistral 5 sampled MTP partial-K coarse filtering.
    ///
    /// Target verification remains 100% lossless via Block Verification over the exact exported
    /// sparse draft distribution `q`, so MTP can prune negligible tail tokens (`p < e^-9`) even
    /// when `top_p < 1` or `min_p == 0`, cutting draft-head DRAM reads by 3x-3.6x with 0 MB RAM.
    var draftMargin: Float {
        guard !greedy else { return 0 }
        let cap = -max(6.0, 9.0 * config.temp)
        if margin < 0 { return max(margin, cap) }
        return cap
    }

    init(request: GenerationRequest, vocabulary: Int) throws {
        guard request.temperature.isFinite, request.temperature >= 0,
            request.topP > 0, request.topP <= 1, (0...1).contains(request.minP), request.topK >= 0
        else { throw AnvilEngineError.internalError("Invalid Mistral 5 sampling parameters") }
        state = request.seed ?? .random(in: .min ... .max)
        config = LamqSampleCfg(
            T: 1, V: UInt32(vocabulary), temp: request.temperature, min_p: request.minP,
            top_p: request.topP, top_k: UInt32(min(request.topK, vocabulary)), flags: 0, n_parts: 64
        )
    }

    /// Maps the high 24 bits of SplitMix64 into the half-open unit interval.
    mutating func draw() -> Float {
        state &+= 0x9e37_79b9_7f4a_7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58_476d_1ce4_e5b9
        value = (value ^ (value >> 27)) &* 0x94d0_49bb_1331_11eb
        return Float((value ^ (value >> 31)) >> 40) / 16_777_216
    }

    mutating func verify(target: OpaquePointer, proposals: Mistral5Proposals) throws -> Mistral5Verification {
        var config = config
        var token: UInt32 = 0
        var accepted: UInt32 = 0
        if proposals.tokens.isEmpty {
            var u = draw()
            var probability: Float = 0
            try checkMistral5(
                m5_target_sample_scratch(target, &config, &u, &token, &probability), "sample target logits"
            )
        } else {
            let draws = proposals.tokens.map { _ in draw() }
            let final = draw()
            config.T = UInt32(draws.count + 1)
            try checkMistral5(
                m5_target_verify_scratch(
                    target, &config, UInt32(draws.count), proposals.tokens, proposals.probabilities,
                    1, proposals.counts, proposals.stride, proposals.sparseIDs, proposals.sparseProbabilities,
                    draws, final, &accepted, &token
                ), "verify sampled proposals"
            )
        }
        guard accepted <= proposals.tokens.count, token < config.V else {
            throw AnvilEngineError.internalError("Invalid Mistral 5 verifier output")
        }
        return Mistral5Verification(
            tokens: Array(proposals.tokens.prefix(Int(accepted))) + [token], path: Array(0...accepted)
        )
    }
}

/// Each output token corresponds to one committed input node, including the bonus or correction row.
struct Mistral5Verification {
    let tokens: [UInt32]
    let path: [UInt32]
}

/// A depth-first primary chain with an optional second child of the root for greedy verification.
struct Mistral5Proposals {
    var tokens: [UInt32] = []
    var alternative: UInt32?
    var probabilities: [Float] = []
    var counts: [UInt32] = []
    var sparseIDs = LamqPtrView()
    var sparseProbabilities = LamqPtrView()
    var stride: UInt32 = 0

    /// The root and each ancestor are visible to a node. Siblings cannot attend to each other.
    func configure(_ run: inout M5TargetRunState) {
        run.save_delta = tokens.isEmpty ? 0 : 1
        run.extra_seeds = (-1, -1, -1, -1, -1, -1, -1, -1)
        withUnsafeMutableBytes(of: &run.extra_seeds) { bytes in
            let ids = bytes.bindMemory(to: Int32.self)
            for (i, token) in tokens.enumerated() { ids[i] = Int32(token) }
        }
        guard alternative != nil else { return }
        run.is_tree = 1
        let sibling = tokens.count + 1
        withUnsafeMutableBytes(of: &run.tree_parents) { bytes in
            let parents = bytes.bindMemory(to: Int8.self)
            for node in 0..<sibling { parents[node] = Int8(node - 1) }
            parents[sibling] = 0
        }
        withUnsafeMutableBytes(of: &run.tree_child_counts) { children in
            children[0] = 2
            for node in 1..<tokens.count { children[node] = 1 }
        }
        withUnsafeMutableBytes(of: &run.tree_mask) { bytes in
            let mask = bytes.bindMemory(to: UInt16.self)
            for node in 0..<sibling { mask[node] = (1 << (node + 1)) - 1 }
            mask[sibling] = 1 | (1 << sibling)
        }
    }

    /// Follows only target argmax decisions, including a possible jump to the last DFS node.
    func greedyResult(_ winners: [UInt32]) -> Mistral5Verification {
        if let alternative, winners[0] == alternative {
            let node = tokens.count + 1
            return Mistral5Verification(tokens: [alternative, winners[node]], path: [0, UInt32(node)])
        }
        let accepted = zip(tokens, winners).prefix { $0 == $1 }.count
        return Mistral5Verification(tokens: Array(winners.prefix(accepted + 1)), path: Array(0...UInt32(accepted)))
    }
}

/// Executes a request using one set of GDP states and DSA cache planes.
struct Mistral5Decode {
    let target: OpaquePointer
    let arena: Mistral5Arena
    let cache: Mistral5KVCache
    let draft: Mistral5Drafter?
    let config: Mistral5Config
    var sampler: Mistral5Sampler
    let lookup: PromptLookup?
    let eosID: Int
    private var lookupCooldown = 0
    private(set) var previous: Mistral5Verification?
    private(set) var committedTokens: [Int] = []

    /// Records an already-populated prefix restored from memory or disk cache.
    mutating func resume(from prefix: ArraySlice<Int>) {
        committedTokens = Array(prefix)
        previous = nil
    }

    /// The native target retains this readout until the next target call.
    private func hidden(rows: Int) throws -> LamqPtrView {
        let address = m5_target_hout_ptr(target)
        guard address != 0 else { throw AnvilEngineError.internalError("Missing Mistral 5 hidden states") }
        return LamqPtrView(ptr: address, nbytes: UInt64(rows * config.dim * 2))
    }

    /// Retains the batched prefill readout until the next chunk or workspace release.
    private func prefillHidden(rows: Int) throws -> LamqPtrView {
        let address = m5_target_prefill_hout_ptr(target)
        guard address != 0 else { throw AnvilEngineError.internalError("Missing Mistral 5 prefill hidden states") }
        return LamqPtrView(ptr: address, nbytes: UInt64(rows * config.dim * 2))
    }

    /// Leaves the last prompt token unprocessed for the first scored step.
    mutating func prefill(_ prompt: [Int], range: Range<Int>) throws {
        _ = try forward(prompt[range].map(UInt32.init), position: range.lowerBound, scoring: false)
        committedTokens.append(contentsOf: prompt[range])
        if let draft, let view = cache.draft {
            let shifted = (range.lowerBound + 1)..<(range.upperBound + 1)
            try draft.prefill(
                tokens: prompt[shifted].map(UInt32.init), position: range.lowerBound,
                hidden: hidden(rows: range.count), cache: view
            )
        }
    }

    /// Prefills a batched chunk (`1...4096` tokens) using Metal 4 NAX kernels and sorted expert streaming.
    mutating func prefillBatched(_ prompt: [Int], range: Range<Int>) throws {
        let count = range.count
        let position = range.lowerBound
        let tokens = prompt[range].map(UInt32.init)
        guard (1...4096).contains(count), position >= 0, position <= cache.capacity - count,
            tokens.allSatisfy({ $0 < config.vocabSize })
        else { throw AnvilEngineError.internalError("Invalid Mistral 5 batched prefill chunk") }
        var run = M5TargetRunState()
        run.n_blocks = UInt32(cache.gdp.count)
        run.pos = UInt32(position)
        run.use_hot_embed = 1
        arena.configure(&run)

        let status = cache.gdp.withUnsafeBufferPointer { gdp in
            cache.dsa.withUnsafeBufferPointer { dsa in
                tokens.withUnsafeBufferPointer { tokBuf in
                    run.gdp_caches = gdp.baseAddress
                    run.dsa_caches = dsa.baseAddress
                    return m5_target_prefill_chunk(
                        target, UInt32(count), tokBuf.baseAddress, LamqPtrView(), &run,
                        LamqPtrView(), 0, LamqPtrView()
                    )
                }
            }
        }
        try checkMistral5(status, "batched prefill chunk")
        committedTokens.append(contentsOf: prompt[range])
        if let draft, let view = cache.draft {
            let shifted = (range.lowerBound + 1)..<(range.upperBound + 1)
            try draft.prefillBatched(
                tokens: prompt[shifted].map(UInt32.init), position: position,
                hidden: try prefillHidden(rows: count), cache: view
            )
        }
    }

    /// Releases transient batched-prefill Metal buffers immediately after prefill finishes.
    func releasePrefillWorkspace() {
        m5_target_prefill_release(target)
    }

    /// Flushes all but the last committed row into MTP KV and returns the saved final hidden row.
    func finishForHandoff(position: Int) throws -> [UInt16]? {
        guard let draft, let view = cache.draft, let previous, let lastNode = previous.path.last else {
            return nil
        }
        let input = try hidden(rows: Int(lastNode) + 1)
        return try draft.flushPendingForHandoff(previous: previous, hidden: input, position: position, cache: view)
    }

    /// Completes the trailing MTP KV row when resuming a parked turn with a known next token.
    func completeDraftHandoff(nextToken: Int, position: Int, hiddenRow: [UInt16]) throws {
        guard let draft, let view = cache.draft else { return }
        try draft.appendSingleHidden(token: UInt32(nextToken), position: position, hiddenRow: hiddenRow, cache: view)
    }

    /// Returns exactly the verified tokens and leaves both target caches at the accepted prefix.
    mutating func step(anchor: Int, position: Int, remaining: Int) throws -> [UInt32] {
        var proposals = Mistral5Proposals()
        var fromLookup = false
        if remaining > 1, let draft, let view = cache.draft, let previous, let lastNode = previous.path.last {
            let input = try hidden(rows: Int(lastNode) + 1)
            let drafted = try draft.propose(
                previous: previous, hidden: input, position: position, remaining: remaining,
                cache: view, sampler: &sampler, lookup: lookup, eosID: eosID,
                lookupCooling: lookupCooldown > 0
            )
            proposals = drafted.proposals
            fromLookup = drafted.fromLookup
        } else if remaining > 1, draft == nil, sampler.greedy, let lookup, lookupCooldown == 0 {
            let maxLu = min(7, remaining - 1)
            if maxLu >= 2, let best = lookup.proposeMulti(limit: maxLu, minLen: 6, maxBranches: 1).first,
                best.matchLength >= 8 || (best.fromNormalized && best.matchLength >= 6)
            {
                var span = best.span
                if eosID >= 0, let idx = span.firstIndex(of: eosID) { span = Array(span.prefix(idx + 1)) }
                if span.count >= 2 {
                    proposals.tokens = span.map(UInt32.init)
                    fromLookup = true
                }
            }
        }
        var tokens = [UInt32(anchor)] + proposals.tokens
        if let alternative = proposals.alternative { tokens.append(alternative) }
        let winners = try forward(tokens, position: position, scoring: true, proposals: proposals)
        let result: Mistral5Verification
        if sampler.greedy {
            result = proposals.greedyResult(winners)
        } else {
            result = try sampler.verify(target: target, proposals: proposals)
        }
        guard result.tokens.allSatisfy({ $0 < config.vocabSize }), result.tokens.count <= remaining else {
            throw AnvilEngineError.internalError("Invalid Mistral 5 output tokens")
        }
        if fromLookup {
            lookupCooldown = result.path.count <= 1 ? 4 : 0
        } else if lookupCooldown > 0 {
            lookupCooldown -= 1
        }
        lookup?.push(result.tokens.map(Int.init))
        let count = UInt32(result.path.count)
        let blocks = UInt32(cache.gdp.count)
        if proposals.alternative != nil {
            try checkMistral5(
                m5_target_commit_tree_path(
                    target, UInt32(position), count, result.path, cache.gdp, cache.dsa, blocks, 1),
                "commit tree path"
            )
        } else if result.path.count < tokens.count {
            try checkMistral5(
                m5_target_commit_deltas(target, count, cache.gdp, blocks, 1), "commit GDP deltas"
            )
        }
        previous = result
        committedTokens.append(anchor)
        if result.tokens.count > 1 {
            committedTokens.append(contentsOf: result.tokens.dropLast().map(Int.init))
        }
        return result.tokens
    }

    private func forward(
        _ tokens: [UInt32], position: Int, scoring: Bool, proposals: Mistral5Proposals = Mistral5Proposals()
    ) throws -> [UInt32] {
        guard (1...8).contains(tokens.count), position >= 0, position <= cache.capacity - tokens.count,
            tokens.allSatisfy({ $0 < config.vocabSize })
        else { throw AnvilEngineError.internalError("Invalid Mistral 5 target batch") }
        var run = M5TargetRunState()
        run.n_blocks = UInt32(cache.gdp.count)
        run.pos = UInt32(position)
        run.use_hot_embed = 1
        withUnsafeMutableBytes(of: &run.token_ids) { bytes in
            tokens.withUnsafeBytes { bytes.copyMemory(from: $0) }
        }
        run.cert_allow_prune = sampler.greedy || sampler.margin < 0 ? 1 : 0
        run.cert_log_margin = sampler.margin
        proposals.configure(&run)
        arena.configure(&run)

        var actual: UInt32 = 0
        var winners = [UInt32](repeating: 0, count: tokens.count)
        let mode: Int32 = scoring ? sampler.scoreMode : 0
        let status = cache.gdp.withUnsafeBufferPointer { gdp in
            cache.dsa.withUnsafeBufferPointer { dsa in
                run.gdp_caches = gdp.baseAddress
                run.dsa_caches = dsa.baseAddress
                return m5_target_step(
                    target, UInt32(tokens.count), LamqPtrView(), &run, LamqPtrView(), &actual,
                    mode, LamqPtrView(), &winners
                )
            }
        }
        try checkMistral5(status, "target step")
        guard actual == tokens.count else {
            throw AnvilEngineError.internalError("Incomplete Mistral 5 target batch")
        }
        return winners
    }
}
