import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// A depth-first chain with an optional second child at the root.
struct Qwen4Batch {
    let tokens: [Int]
    let proposals: [Int]
    let tree: Bool

    init(anchor: Int, proposals: [Int], alternate: Int?) {
        self.proposals = proposals
        if let alternate, let first = proposals.first, alternate != first {
            tree = true
            tokens = [anchor] + proposals + [alternate]
        } else {
            tree = false
            tokens = [anchor] + proposals
        }
    }

    /// Packs inclusive attention masks and the three signed ancestors for each four-tap convolution.
    func configureTree(_ args: inout Q4ForwardArgs) {
        guard tree else { return }
        args.tree_mode = 1
        var parents = tokens.indices.map { Int32($0 - 1) }
        parents[tokens.count - 1] = 0
        var children = [UInt32](repeating: 0, count: tokens.count)
        var depths = [UInt32](repeating: 0, count: 2)
        var masks = [UInt32](repeating: 0, count: 8)
        var ancestors: [Int32] = []
        func parent(of row: Int32) -> Int32 { row < 0 ? row - 1 : parents[Int(row)] }
        for row in tokens.indices {
            let last = parents[row]
            if last >= 0 { children[Int(last)] += 1 }
            let second = parent(of: last)
            ancestors += [parent(of: second), second, last]
            let alternate = row == tokens.count - 1
            let depth = alternate ? 1 : row
            let mask: UInt32 = alternate ? 1 | (1 << row) : (1 << (row + 1)) - 1
            depths[row / 8] |= UInt32(depth) << ((row % 8) * 4)
            masks[row / 2] |= mask << ((row % 2) * 16)
        }
        _ = withUnsafeMutableBytes(of: &args.tree_parents) { $0.bindMemory(to: Int32.self).update(from: parents) }
        _ = withUnsafeMutableBytes(of: &args.tree_child_counts) {
            $0.bindMemory(to: UInt32.self).update(from: children)
        }
        _ = withUnsafeMutableBytes(of: &args.tree_gdn_anc) { $0.bindMemory(to: Int32.self).update(from: ancestors) }
        _ = withUnsafeMutableBytes(of: &args.tree_anc) { $0.bindMemory(to: UInt32.self).update(from: masks) }
        _ = withUnsafeMutableBytes(of: &args.tree_depths_packed) { $0.bindMemory(to: UInt32.self).update(from: depths) }
    }

    /// The last prediction supplies the next anchor. It has no KV row until the next forward pass.
    func accepted(predictions: [Int]) -> (path: [Int], next: Int) {
        if tree, predictions[0] == tokens.last {
            return ([0, tokens.count - 1], predictions[tokens.count - 1])
        }
        let matches = zip(proposals, predictions).prefix { $0 == $1 }.count
        return (Array(0...matches), predictions[matches])
    }
}

/// Owns the random stream for one request and reads results from the engine's shared I/O buffer.
struct Qwen4Sampler {
    private var state: UInt64
    private var config: LamqSampleCfg
    var greedy: Bool { config.temp == 0 }

    init(request: GenerationRequest, vocabulary: Int) throws {
        guard request.temperature.isFinite, request.temperature >= 0, request.topK >= 0,
            (0...1).contains(request.topP), (0...1).contains(request.minP)
        else { throw AnvilEngineError.internalError("Invalid Qwen4 sampling parameters") }
        state = request.seed ?? .random(in: .min ... .max)
        config = LamqSampleCfg(
            T: 1, V: UInt32(vocabulary), temp: request.temperature, min_p: request.minP,
            top_p: request.topP, top_k: UInt32(min(request.topK, vocabulary)), flags: 1, n_parts: 64)
    }

    /// SplitMix64 supplies exactly representable 24-bit draws in the half-open unit interval.
    private mutating func draw() -> Float {
        state &+= 0x9e37_79b9_7f4a_7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58_476d_1ce4_e5b9
        value = (value ^ (value >> 27)) &* 0x94d0_49bb_1331_11eb
        return Float((value ^ (value >> 31)) >> 40) / 16_777_216
    }

    mutating func configure(_ args: inout Q4ForwardArgs, certified: Bool) {
        args.logits_mode = args.T == 1 ? 1 : 2
        args.compute_argmax = greedy ? 1 : 0
        guard !greedy, certified, (1...64).contains(config.top_k) else { return }
        args.sample_mode = 1
        args.sample_top_k = config.top_k
        args.sample_temp = config.temp
        args.sample_top_p = config.top_p
        args.sample_min_p = config.min_p
        let count = Int(args.T)
        withUnsafeMutableBytes(of: &args.sample_u) { bytes in
            let draws = bytes.bindMemory(to: Float.self)
            for row in 0..<count { draws[row] = draw() }
        }
    }

    mutating func verify(
        _ batch: Qwen4Batch, args: Q4ForwardArgs, engine: OpaquePointer
    ) throws -> (path: [Int], next: Int) {
        if greedy || args.sample_mode == 1 {
            // For deterministic proposals, accepting a matching target draw is exact rejection sampling.
            // The first unequal draw already follows the residual distribution.
            let predictions = withUnsafeBytes(of: greedy ? args.argmax_out : args.sample_tok_out) {
                $0.bindMemory(to: UInt32.self).prefix(batch.tokens.count).map(Int.init)
            }
            guard predictions.allSatisfy({ $0 < config.V }) else {
                throw AnvilEngineError.internalError("Invalid Qwen4 prediction")
            }
            return batch.accepted(predictions: predictions)
        }

        config.T = args.T
        var matches: UInt32 = 0
        var next: UInt32 = 0
        let result: Int32
        if batch.proposals.isEmpty {
            var uniform = draw()
            var probability: Float = 0
            result = q4_engine_sample_io_logits(
                engine, &config, &uniform, &next, &probability, nil, nil, nil, nil, nil)
        } else {
            let ids = batch.proposals.map(UInt32.init)
            let uniforms = ids.map { _ in draw() }
            let final = draw()
            result = q4_engine_verify_io_logits(
                engine, &config, UInt32(ids.count), ids, nil, 0, nil, 0, LamqPtrView(), LamqPtrView(),
                uniforms, final, &matches, &next)
        }
        guard result == 0, matches <= batch.proposals.count, next < config.V else {
            throw AnvilEngineError.internalError("Qwen4 sampling failed (\(result))")
        }
        return (Array(0...Int(matches)), Int(next))
    }
}

/// Maintains a single token boundary shared by target attention, n-gram history and the drafter.
final class Qwen4Decode {
    private let weights: Qwen4Weights
    private let cache: Qwen4KVCache
    private let draft: Qwen4Drafter?
    private let lookup: PromptLookup?
    private let ane: Qwen4ANE?
    private var sampler: Qwen4Sampler
    private var history: [Int] = []
    private var pending: [UInt32] = []
    private var pendingCommit: Qwen4PendingCommit?
    private var lookupCooldown = 0
    private(set) var position = 0
    private(set) var committedTokens: [Int] = []

    init(
        weights: Qwen4Weights, cache: Qwen4KVCache, draft: Qwen4Drafter?, sampler: Qwen4Sampler,
        lookup: PromptLookup? = nil, ane: Qwen4ANE? = nil
    ) {
        self.weights = weights
        self.cache = cache
        self.draft = draft
        self.sampler = sampler
        self.lookup = lookup
        self.ane = ane
    }

    /// Restores the two preceding token IDs needed to evaluate the next PLE trigram.
    func resume(from prefix: ArraySlice<Int>) {
        committedTokens = Array(prefix)
        position = prefix.count
        history = Array(prefix.suffix(2))
        pendingCommit = nil
    }

    static var batchedPrefillEnabled: Bool {
        ProcessInfo.processInfo.environment["ANVIL_QWEN4_BATCHED_PREFILL"] != "0"
    }

    /// Returns the batched NAX prefill chunk size, or `0` to use the decode-loop micro-batch path.
    func batchedPrefillChunkSize(remaining: Int) -> Int {
        guard Self.batchedPrefillEnabled, weights.runtime.supportsMetal4, remaining >= 64 else {
            return 0
        }
        let base = weights.config.isSplit ? 256 : 512
        let cap: Int
        switch SystemMemoryMonitor.snapshot().pressure {
        case "normal": cap = base
        case "warn", "warning": cap = min(base, 256)
        default: cap = min(base, 128)
        }
        return min(remaining, cap)
    }

    /// Selects the optimal prefill dispatch: ANE Causal 2-Chunk (`1024` or `512`) or Rank 1A GPU batched (`>= 64`).
    func batchedPrefillPlan(remaining: Int) throws -> (chunk: Int, useANE: Bool) {
        guard Self.batchedPrefillEnabled, weights.runtime.supportsMetal4, remaining >= 64 else {
            return (0, false)
        }
        if remaining >= 512, let ane, try ane.prepare(remaining: remaining) != nil {
            switch SystemMemoryMonitor.snapshot().pressure {
            case "normal":
                return (remaining >= 1024 ? 1024 : 512, true)
            case "warn", "warning":
                return (512, true)
            default:
                break
            }
        }
        return (batchedPrefillChunkSize(remaining: remaining), false)
    }

    /// Allocates transient companion capture storage before a batched prefill loop.
    func beginBatchedPrefill(maxChunk: Int) throws {
        guard maxChunk > 0 else { return }
        try draft?.beginBatchedPrefill(maxChunk: maxChunk)
    }

    /// Prefills a batched chunk (`1...512` GPU, `512`/`1024` ANE Causal 2-Chunk, `1...256` split).
    func prefillBatched(_ tokens: [Int], useANE: Bool = false) throws {
        try flushPendingCommit()
        try flush()
        var args = Q4PrefillArgs()
        args.T = UInt32(tokens.count)
        args.start_pos = UInt32(position)
        try draft?.configureBatchedPrefill(&args, count: tokens.count)
        if useANE, let aneCtx = ane?.activeContext, (tokens.count == 512 || tokens.count == 1024) {
            try weights.prefillChunkAne2x(&args, ane: aneCtx, cache: &cache.descriptor.pointee, tokens: tokens, history: history)
        } else {
            try weights.prefillChunk(&args, cache: &cache.descriptor.pointee, tokens: tokens, history: history)
        }
        try draft?.appendBatchedPrefill(tokens: tokens, position: position)
        advance(tokens)
    }

    /// Releases transient prefill scratch and companion capture storage once prefill finishes.
    func endBatchedPrefill() {
        draft?.endBatchedPrefill()
        weights.releasePrefillWorkspace()
    }

    /// Prefills a block without projecting the vocabulary or recording rollback history.
    func prefill(_ tokens: [Int]) throws {
        try flushPendingCommit()
        var args = Q4ForwardArgs()
        args.T = UInt32(tokens.count)
        args.start_pos = UInt32(position)
        draft?.capture(&args)
        try weights.forward(&args, cache: &cache.descriptor.pointee, tokens: tokens, history: history)
        try draft?.append(tokens: tokens, position: position)
        advance(tokens)
    }

    /// Verifies one draft and returns the accepted proposals followed by a correction or bonus token.
    func step(anchor: Int, remaining: Int, first: Bool) throws -> [Int] {
        let maxVerifyProposals = weights.config.isSplit ? 7 : 15
        let baseMTPCount = weights.config.isSplit ? 4 : 6
        var proposals: [Int] = []
        var fromLookup = false

        if !first, remaining > 1 {
            // 1. High-confidence prompt lookup (`#6663` normalized + exact SA-IS) up to native kernel cap.
            if let lookup, sampler.greedy, lookupCooldown == 0 {
                let luLimit = min(remaining - 1, maxVerifyProposals)
                if luLimit >= 2, let best = lookup.proposeMulti(limit: luLimit, minLen: 5, maxBranches: 1).first,
                    best.matchLength >= 8 || (best.fromNormalized && best.matchLength >= 5)
                {
                    let trimmed = trimAtEOS(best.span)
                    if trimmed.count >= 2 {
                        try flushPendingCommit()
                        proposals = trimmed
                        fromLookup = true
                    }
                }
            }
            // 2. Fused 1-CB target rollback/commit + draft KV sync + GPU-gated proposal!
            if proposals.isEmpty, let draft {
                let wantCount = min(remaining - 1, baseMTPCount)
                if let commit = pendingCommit,
                    let fused = try draft.proposeFused(
                        anchor: anchor, position: position, count: wantCount, commit: commit,
                        eosIDs: weights.config.eosTokenIDs)
                {
                    if fused.committedTarget {
                        applyDeferredGDN(for: commit)
                        pendingCommit = nil
                    } else {
                        try flushPendingCommit()
                    }
                    proposals = fused.tokens
                } else {
                    try flushPendingCommit()
                    proposals = try draft.propose(anchor: anchor, position: position, count: wantCount)
                }
                // 3. Mid-chain SA-IS graft: extend a confident greedy MTP proposal with a verbatim suffix at 0 extra MTP steps!
                if sampler.greedy, let lookup, lookupCooldown == 0,
                    let tail = proposals.last,
                    !weights.config.eosTokenIDs.contains(tail),
                    proposals.count < min(remaining - 1, maxVerifyProposals)
                {
                    let graftLim = min(remaining - 1, maxVerifyProposals) - proposals.count
                    if let graft = lookup.proposeGraft(nextToken: tail, limit: graftLim, minLen: 6) {
                        proposals.append(contentsOf: trimAtEOS(graft.span))
                        fromLookup = true
                    }
                }
            } else if proposals.isEmpty {
                try flushPendingCommit()
            }
        } else {
            try flushPendingCommit()
        }

        let canBranch = !fromLookup && sampler.greedy && !proposals.isEmpty
            && position + proposals.count + 2 <= cache.capacity
            && proposals.count + 2 <= (weights.config.isSplit ? 8 : 16)
        let batch = Qwen4Batch(
            anchor: anchor, proposals: proposals, alternate: canBranch ? draft?.alternate : nil)
        var args = Q4ForwardArgs()
        args.T = UInt32(batch.tokens.count)
        args.start_pos = UInt32(position)
        args.record_hist = proposals.isEmpty ? 0 : 1
        batch.configureTree(&args)
        sampler.configure(&args, certified: weights.hasCertifiedHead)
        draft?.capture(&args)

        if proposals.isEmpty || batch.tree {
            try flush()
        } else {
            // Alternate the two 16-row history banks. The next linear pass replays the accepted bank.
            args.gdn_defer_write = 1
            args.gdn_write_off = pending.first == 0 ? 16 : 0
            args.gdn_n_pending = UInt32(pending.count)
            withUnsafeMutableBytes(of: &args.gdn_pend_slots) { $0.copyBytes(from: pending.map(UInt8.init)) }
        }
        try weights.forward(&args, cache: &cache.descriptor.pointee, tokens: batch.tokens, history: history)
        pending.removeAll(keepingCapacity: true)
        let (path, next) = try sampler.verify(batch, args: args, engine: weights.engine)
        let accepted = path.map { batch.tokens[$0] }
        let produced = Array(accepted.dropFirst()) + [next]

        if fromLookup {
            if path.count <= 1 {
                lookupCooldown = 4
            } else {
                lookupCooldown = 0
            }
        } else if lookupCooldown > 0 {
            lookupCooldown -= 1
        }
        lookup?.push(produced)

        let syncMode: UInt32
        let isLinear: Bool
        let deferGDN: Bool
        if batch.tree {
            syncMode = 2
            isLinear = path.elementsEqual(path.indices)
            deferGDN = true
        } else if path.count < batch.tokens.count {
            syncMode = 1
            isLinear = true
            deferGDN = true
        } else {
            syncMode = 0
            isLinear = true
            deferGDN = !batch.proposals.isEmpty
        }

        let commit = Qwen4PendingCommit(
            targetSyncMode: syncMode,
            path: path,
            accepted: accepted,
            startPosition: position,
            gdnWriteOffset: args.gdn_write_off,
            isLinearPrefix: isLinear,
            deferGDN: deferGDN
        )
        advance(accepted)
        if draft != nil && remaining > path.count && !weights.config.eosTokenIDs.contains(next) {
            pendingCommit = commit
        } else {
            try executeCommit(commit)
        }
        return produced
    }

    private func trimAtEOS(_ span: [Int]) -> [Int] {
        if let idx = span.firstIndex(where: { weights.config.eosTokenIDs.contains($0) }) {
            return Array(span.prefix(idx + 1))
        }
        return span
    }

    private func applyDeferredGDN(for commit: Qwen4PendingCommit) {
        guard commit.deferGDN else { return }
        if commit.targetSyncMode == 2 {
            pending = commit.path.map { commit.gdnWriteOffset + UInt32($0) }
        } else {
            pending = Array(commit.gdnWriteOffset..<(commit.gdnWriteOffset + UInt32(commit.path.count)))
        }
    }

    private func flushPendingCommit() throws {
        guard let commit = pendingCommit else { return }
        pendingCommit = nil
        try executeCommit(commit)
    }

    private func executeCommit(_ commit: Qwen4PendingCommit) throws {
        let count = UInt32(commit.path.count)
        if commit.targetSyncMode == 2 {
            let result = q4_engine_commit_tree(
                weights.engine, cache.descriptor, commit.path.map(UInt32.init), count,
                UInt32(commit.startPosition), commit.isLinearPrefix ? 1 : 0)
            guard result == 0 else { throw AnvilEngineError.internalError("Qwen4 tree commit failed (\(result))") }
        } else if commit.targetSyncMode == 1 {
            let result = q4_engine_rollback_ex(
                weights.engine, cache.descriptor, count, commit.gdnWriteOffset, UInt32(commit.startPosition))
            guard result == 0 else { throw AnvilEngineError.internalError("Qwen4 rollback failed (\(result))") }
            cache.swapRecurrent()
        } else if commit.deferGDN {
            pending = Array(commit.gdnWriteOffset..<(commit.gdnWriteOffset + count))
        }
        try draft?.append(
            tokens: commit.accepted, position: commit.startPosition, rows: commit.path, deferProposal: false)
    }

    private func advance(_ tokens: [Int]) {
        committedTokens.append(contentsOf: tokens)
        position += tokens.count
        history = Array((history + tokens).suffix(2))
    }

    /// Materialises deferred updates before a tree, an ordinary forward pass or a snapshot.
    func flush() throws {
        guard !pending.isEmpty else { return }
        let result = q4_engine_flush_gdn_path(weights.engine, cache.descriptor, pending, UInt32(pending.count))
        guard result == 0 else { throw AnvilEngineError.internalError("Qwen4 GDN flush failed (\(result))") }
        pending.removeAll(keepingCapacity: true)
    }

    /// Flushes any pending commit, deferred GDN updates, and deferred companion KV rows.
    func finish() throws {
        try flushPendingCommit()
        try flush()
        try draft?.flush()
    }
}
