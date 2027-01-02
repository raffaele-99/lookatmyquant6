import CAnvilGlimmer
import CAnvilMetalCore
import Foundation

/// A tree in target row order. Each visibility mask contains the node and all its ancestors.
struct GlimmerTree {
    struct Node {
        let parent: Int
        let token: Int
        let mask: UInt16
        let probability: Float
        let cap: Float
        let agreement: Int

        var depth: Int { mask.nonzeroBitCount - 1 }
    }

    private(set) var nodes: [Node]
    var branched: Bool { nodes.indices.contains { nodes[$0].parent != $0 - 1 } }

    init(anchor: Int) {
        nodes = [Node(parent: -1, token: anchor, mask: 1, probability: -1, cap: 1, agreement: -1)]
    }

    /// Converts Metal's priority order to DFS while preserving sibling order.
    init(anchor: Int, rows: [Float], width: Int, vocab: Int) throws {
        self.init(anchor: anchor)
        let invalid = AnvilEngineError.internalError("Invalid DFlash-2 tree")
        guard rows.count == 128, let count = Int(exactly: rows[0]), count > 1, count <= min(width, 16) else {
            throw invalid
        }
        var children = Array(repeating: [Int](), count: count)
        for i in 1..<count {
            guard let parent = Int(exactly: rows[8 * i]), (0..<i).contains(parent) else { throw invalid }
            children[parent].append(i)
        }
        func visit(_ row: Int, parent: Int) throws {
            for child in children[row] {
                let offset = child * 8
                let probability = rows[offset + 3]
                let cap = rows[offset + 4]
                guard let token = Int(exactly: rows[offset + 1]), (0..<vocab).contains(token),
                    let agreement = Int(exactly: rows[offset + 5]), (-1...3).contains(agreement),
                    probability == -1 || (0...1).contains(probability), (0...1).contains(cap)
                else { throw invalid }
                let index = nodes.count
                let mask = nodes[parent].mask | (1 << index)
                nodes.append(Node(
                    parent: parent, token: token, mask: mask, probability: probability, cap: cap, agreement: agreement
                ))
                try visit(child, parent: index)
            }
        }
        try visit(0, parent: 0)
    }

    /// Sets logical RoPE positions and prevents each row from attending to siblings.
    func configure(_ args: inout GlimmerForwardArgs) {
        guard branched else { return }
        args.has_tree_mask = 1
        withUnsafeMutableBytes(of: &args.tree_mask) { bytes in
            let masks = bytes.bindMemory(to: UInt16.self)
            for i in nodes.indices { masks[i] = nodes[i].mask }
        }
        withUnsafeMutableBytes(of: &args.tree_pos_offsets) { bytes in
            let offsets = bytes.bindMemory(to: UInt16.self)
            for i in nodes.indices { offsets[i] = UInt16(nodes[i].depth) }
        }
    }

    /// Commits the input row for each emitted token. The last output becomes the next anchor.
    func follow(_ winners: [UInt32], vocab: UInt32, stops: Set<Int>) throws -> GlimmerVerification {
        var result = GlimmerVerification(path: [], tokens: [])
        var parent = 0
        while true {
            guard winners.indices.contains(parent), winners[parent] < vocab else {
                throw AnvilEngineError.internalError("Invalid Glimmer target token")
            }
            let token = Int(winners[parent])
            result.path.append(parent)
            result.tokens.append(token)
            guard !stops.contains(token),
                let child = nodes.indices.first(where: { nodes[$0].parent == parent && nodes[$0].token == token })
            else { return result }
            parent = child
        }
    }
}

/// Target input rows and corresponding output tokens along the accepted path.
struct GlimmerVerification {
    var path: [Int]
    var tokens: [Int]
}

/// Keeps a reproducible sequence of draws for the native sampler and speculative verifier.
struct GlimmerSampler {
    private var state: UInt64
    private var config: LamqSampleCfg
    private let seeded: Bool
    var greedy: Bool { config.temp <= 0 }
    var margin: Float {
        !greedy && config.min_p > 0 && config.top_p == 1 ? config.temp * log(config.min_p) : 0
    }

    init(request: GenerationRequest, vocab: Int) throws {
        guard request.temperature.isFinite, (0...1).contains(request.topP),
            (0...1).contains(request.minP), request.topK >= 0
        else { throw AnvilEngineError.internalError("Invalid sampling parameters") }
        seeded = request.seed != nil
        state = request.seed ?? .random(in: .min ... .max)
        config = LamqSampleCfg(
            T: 1, V: UInt32(vocab), temp: request.temperature, min_p: request.minP,
            top_p: request.topP, top_k: UInt32(min(request.topK, vocab)), flags: 1, n_parts: 64
        )
    }

    /// SplitMix64 with the high 24 bits mapped exactly into [0, 1).
    mutating func draw() -> Float {
        state &+= 0x9e37_79b9_7f4a_7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return Float((z ^ (z >> 31)) >> 40) / 16_777_216
    }

    /// Uses one target draw per emitted token for seeded requests, independent of the proposal shape.
    mutating func verified(
        engine: OpaquePointer, tree: GlimmerTree, stops: Set<Int>, result: inout GlimmerForwardArgs
    ) throws -> GlimmerVerification {
        let count = tree.nodes.count
        config.T = UInt32(count)
        if greedy {
            let ids = withUnsafeBytes(of: &result.argmax_out) { Array($0.bindMemory(to: UInt32.self).prefix(count)) }
            return try tree.follow(ids, vocab: config.V, stops: stops)
        }
        // Unseeded chains can use the native point-mass verifier with a separate residual draw.
        if !seeded, count > 1, !tree.branched, config.top_p == 1, config.top_k == 0 || config.top_k == config.V {
            let proposals = tree.nodes.dropFirst().map { UInt32($0.token) }
            let draws = proposals.map { _ in draw() }
            let final = draw()
            var accepted: UInt32 = 0
            var token: UInt32 = 0
            try checkGlimmer(
                glimmer_engine_verify_io_logits(
                    engine, &config, UInt32(proposals.count), proposals, nil, 0, nil, 0,
                    LamqPtrView(), LamqPtrView(), draws, final, &accepted, &token
                ), "speculative verification"
            )
            guard token < config.V, accepted <= proposals.count else {
                throw AnvilEngineError.internalError("Invalid verification result")
            }
            let tokens = proposals.prefix(Int(accepted)).map(Int.init) + [Int(token)]
            let kept = tokens.firstIndex(where: stops.contains).map { $0 + 1 } ?? tokens.count
            return GlimmerVerification(path: Array(0..<kept), tokens: Array(tokens.prefix(kept)))
        }

        // Only one node at each depth can be reached. Its uniform is independent of all earlier choices.
        // Sampling the target directly also retains the full support of distributions larger than 1,024.
        var preview = self
        let uniforms = (0..<count).map { _ in preview.draw() }
        let draws = tree.nodes.map { uniforms[$0.depth] }
        var tokens = [UInt32](repeating: 0, count: count)
        var probabilities = [Float](repeating: 0, count: count)
        try checkGlimmer(
            glimmer_engine_sample_io_logits(
                engine, &config, draws, &tokens, &probabilities, nil, nil, nil, nil, nil
            ), "sampling"
        )
        let verified = try tree.follow(tokens, vocab: config.V, stops: stops)
        for _ in verified.path { _ = draw() }
        return verified
    }
}

/// Holds the target's borrowed tap rows until the next proposal or final flush.
struct GlimmerHandoff {
    let start: Int
    let width: Int
    let path: [Int]
}

/// Adaptive trigger and hysteresis policy for dense wide context-copy verification (`T = 25..64`).
struct GlimmerWideCopyState: Equatable {
    static let minDraftLength = 24
    static let maxBlockLength = 64
    static let minVerbatimMatchLength = 5
    static let minNormalizedMatchLength = 6
    static let lowAcceptThreshold = 12
    static let lowAcceptStreakLimit = 2
    static let backoffSteps = 8

    private(set) var consecutiveLowAccepts = 0
    private(set) var backoffRemaining = 0

    var isBackedOff: Bool { backoffRemaining > 0 }

    static func envEnabled(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        guard let raw = environment["ANVIL_GLIMMER_WIDE_COPY"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    mutating func tickNormalStep() {
        if backoffRemaining > 0 { backoffRemaining -= 1 }
    }

    mutating func recordWideResult(acceptedDraftTokens: Int) {
        if acceptedDraftTokens < Self.lowAcceptThreshold {
            consecutiveLowAccepts += 1
            if consecutiveLowAccepts >= Self.lowAcceptStreakLimit {
                backoffRemaining = Self.backoffSteps
                consecutiveLowAccepts = 0
            }
        } else {
            consecutiveLowAccepts = 0
        }
    }

    func usableDraftCount(
        candidate: GlimmerDraftPolicy.WideCopyCandidate?,
        remaining: Int,
        kvRemaining: Int
    ) -> Int? {
        guard !isBackedOff, let candidate else { return nil }
        let maxBlock = min(Self.maxBlockLength, remaining, kvRemaining)
        guard maxBlock > Self.minDraftLength else { return nil }
        let minMatch = candidate.fromNormalized ? Self.minNormalizedMatchLength : Self.minVerbatimMatchLength
        guard candidate.matchLength >= minMatch else { return nil }
        let usable = min(candidate.chain.count, maxBlock - 1)
        return usable >= Self.minDraftLength ? usable : nil
    }
}

/// Retains a wide verification's SWA snapshot until emitted tokens are finalized (handling mid-batch stops).
private struct GlimmerWideHandoff {
    let start: Int
    let kept: Int
    let swaSnapshot: GlimmerKVCache.WideSWASnapshot?
}

/// Executes target-only steps and speculative blocks against one stable cache descriptor.
struct GlimmerDecode {
    let model: GlimmerModel
    let cache: GlimmerKVCache
    let draft: GlimmerDrafter?
    let sparse: UInt32
    private var sampler: GlimmerSampler
    private let policy: GlimmerDraftPolicy?
    private var pending: GlimmerHandoff?
    private var pendingWide: GlimmerWideHandoff?
    private var draftSyncedPosition: Int?
    private var wideVerifier: GlimmerWideVerifier?
    private var wideState = GlimmerWideCopyState()
    private let wideCopyEnabled: Bool

    init(
        model: GlimmerModel, cache: GlimmerKVCache, draft: GlimmerDrafter?, sparse: UInt32,
        sampler: GlimmerSampler, prompt: [Int], promptText: String? = nil, encode: ((String) -> [Int])? = nil,
        wideCopyEnabled: Bool? = nil
    ) {
        self.model = model
        self.cache = cache
        self.draft = draft
        self.sparse = sparse
        self.sampler = sampler
        let wideOn = (wideCopyEnabled ?? GlimmerWideCopyState.envEnabled())
            && sampler.greedy && !model.prefillLayers.isEmpty
        self.wideCopyEnabled = wideOn
        if let draft {
            policy = GlimmerDraftPolicy(
                prompt: prompt, shortlist: draft.shortlist, promptText: promptText, encode: encode
            )
        } else if wideOn {
            policy = GlimmerDraftPolicy(
                prompt: prompt, shortlist: [], promptText: promptText, encode: encode
            )
        } else {
            policy = nil
        }
    }

    /// Uses the decoder for short prefixes and projections unsupported by the batched prefill kernels.
    func append(_ tokens: ArraySlice<Int>, position: Int) throws {
        _ = try forward(tokens.map(UInt32.init), position: position, tree: nil, budget: 0)
        try draft?.append(position: position, count: tokens.count)
    }

    /// Flushes before reusing target taps. A stop sequence can shorten the last verified path.
    mutating func finish(emittedThrough position: Int) throws {
        if let pendingWide {
            let keep = position - pendingWide.start
            guard keep > 0, keep <= pendingWide.kept else {
                throw AnvilEngineError.internalError("Invalid wide verification commit position")
            }
            if keep < pendingWide.kept, let snap = pendingWide.swaSnapshot {
                cache.restoreWideSWASnapshot(snap, keepFrom: keep, through: pendingWide.kept)
            }
            if let draft, let verifier = wideVerifier {
                try verifier.appendCapturedTaps(to: draft, startPosition: pendingWide.start, count: keep)
                draftSyncedPosition = position
            }
            self.pendingWide = nil
        }
        guard let draft, let pending else { return }
        let keep = position - pending.start
        guard keep > 0, keep <= pending.path.count else {
            throw AnvilEngineError.internalError("Invalid DFlash-2 commit position")
        }
        let path = Array(pending.path.prefix(keep))
        try draft.flush(GlimmerHandoff(start: pending.start, width: pending.width, path: path), cache: cache)
        self.pending = nil
        draftSyncedPosition = position
    }

    mutating func step(anchor: Int, position: Int, remaining: Int, first: Bool = false) throws -> [Int] {
        if wideCopyEnabled, let policy, remaining > GlimmerWideCopyState.minDraftLength {
            let kvRemaining = cache.capacity - position
            let maxDraft = min(GlimmerWideCopyState.maxBlockLength - 1, remaining - 1, kvRemaining - 1)
            if maxDraft >= GlimmerWideCopyState.minDraftLength {
                let candidate = policy.lookupWideChain(
                    limit: maxDraft,
                    minDraftLength: GlimmerWideCopyState.minDraftLength,
                    minVerbatimMatch: GlimmerWideCopyState.minVerbatimMatchLength,
                    minNormalizedMatch: GlimmerWideCopyState.minNormalizedMatchLength,
                    stops: model.eos
                )
                if let draftCount = wideState.usableDraftCount(
                    candidate: candidate, remaining: remaining, kvRemaining: kvRemaining
                ), let candidate {
                    if let tokens = try wideStep(
                        anchor: anchor,
                        draftTokens: Array(candidate.chain.prefix(draftCount)),
                        position: position,
                        first: first,
                        policy: policy
                    ) {
                        return tokens
                    }
                }
            }
        }

        wideState.tickNormalStep()
        let tree: GlimmerTree
        if pendingWide != nil {
            try finish(emittedThrough: position)
        }
        if let draft, let policy, let pending, remaining > 1 {
            guard pending.start + pending.path.count == position else {
                throw AnvilEngineError.internalError("Discontinuous DFlash-2 handoff")
            }
            tree = try draft.propose(
                anchor: anchor, width: min(16, remaining), handoff: pending, cache: cache,
                policy: policy, sparse: sparse
            )
            self.pending = nil
            draftSyncedPosition = nil
        } else if let draft, let policy, draftSyncedPosition == position, remaining > 1 {
            tree = try draft.proposeSynced(
                anchor: anchor, position: position, width: min(16, remaining), cache: cache,
                policy: policy, sparse: sparse
            )
            draftSyncedPosition = nil
        } else {
            try finish(emittedThrough: position)
            draftSyncedPosition = nil
            tree = GlimmerTree(anchor: anchor)
        }
        var result = try forward(
            tree.nodes.map { UInt32($0.token) }, position: position, tree: tree, budget: first ? 0 : sparse
        )
        let verified = try sampler.verified(engine: model.engine, tree: tree, stops: model.eos, result: &result)
        if let policy {
            policy.observe(tree: tree, verified: verified)
            if draft != nil {
                pending = GlimmerHandoff(start: position, width: tree.nodes.count, path: verified.path)
            }
        }
        return verified.tokens
    }

    private mutating func wideStep(
        anchor: Int,
        draftTokens: [Int],
        position: Int,
        first: Bool,
        policy: GlimmerDraftPolicy
    ) throws -> [Int]? {
        // Flush any prior normal or wide handoff so target KV and DFlash-2 KV are synced at `position`.
        try finish(emittedThrough: position)
        let verifier: GlimmerWideVerifier
        if let existing = wideVerifier {
            verifier = existing
        } else {
            let created = try GlimmerWideVerifier(model: model, taps: draft?.taps.count ?? 0)
            wideVerifier = created
            verifier = created
        }
        let block = [anchor] + draftTokens
        let swaSnapshot = cache.captureWideSWASnapshot(startPosition: position, count: block.count)
        let effectiveSparse: UInt32 = (first || position + block.count <= 16_384) ? 0 : sparse
        let verified: GlimmerVerification?
        do {
            verified = try verifier.verify(
                tokens: block,
                position: position,
                cache: cache,
                sparse: effectiveSparse,
                draft: draft,
                stops: model.eos
            )
        } catch {
            try? cache.bindForDecode()
            throw error
        }
        // Re-register dynamic Metal cache mappings cleared by prefill / LM-head test entry points.
        try cache.bindForDecode()
        guard let verified else { return nil }

        let kept = verified.path.count
        if kept < block.count, let swaSnapshot {
            cache.restoreWideSWASnapshot(swaSnapshot, keepFrom: kept, through: block.count)
        }
        wideState.recordWideResult(acceptedDraftTokens: max(0, kept - 1))
        policy.observeWide(tokens: verified.tokens)
        draftSyncedPosition = nil
        pendingWide = GlimmerWideHandoff(start: position, kept: kept, swaSnapshot: swaSnapshot)
        return verified.tokens
    }

    private func forward(
        _ tokens: [UInt32], position: Int, tree: GlimmerTree?, budget: UInt32
    ) throws -> GlimmerForwardArgs {
        guard (1...16).contains(tokens.count) else {
            throw AnvilEngineError.internalError("Invalid Glimmer block size")
        }
        var args = GlimmerForwardArgs()
        args.T = UInt32(tokens.count)
        args.start_pos = UInt32(position)
        args.logits_mode = tree == nil ? 0 : (tokens.count == 1 ? 1 : 2)
        args.compute_argmax = tree != nil && sampler.greedy ? 1 : 0
        args.save_rollback = tree != nil && tokens.count > 1 ? 1 : 0
        tree?.configure(&args)
        args.tap_layer_mask = draft?.tapMask ?? 0
        args.tap_layout = 1
        args.cert_log_margin = sampler.margin
        args.global_sparse_k = budget
        args.global_sparse_thresh = 16384
        args.global_sparse_sink = 128
        args.global_sparse_recent = 2048
        if let input = model.decodeInput {
            let stride = model.config.hiddenSize * 2
            for (row, token) in tokens.enumerated() {
                try model.embeddings.copyRow(Int(token), to: input.pointer + row * stride)
            }
            args.use_x_emb = 1
            args.x_emb = input.view
        }
        withUnsafeMutableBytes(of: &args.token_ids) { bytes in
            tokens.withUnsafeBytes { bytes.copyBytes(from: $0) }
        }
        try checkGlimmer(glimmer_engine_forward(model.engine, cache.descriptor, &args), "decode")
        return args
    }
}
