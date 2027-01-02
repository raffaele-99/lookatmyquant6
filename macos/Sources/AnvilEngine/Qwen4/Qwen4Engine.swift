import AnvilCore
import CAnvilQwen4
import Foundation

/// Runs the packed Qwen4-35B-A3B decoder on a single Metal command context.
///
/// One request owns the native scratch buffers until its final submission completes.
/// Tokenisation, capacity updates and telemetry remain available between submissions.
public actor Qwen4Backend: InferenceBackend {
    /// The configured model reference.
    public nonisolated let modelRef: String
    /// The identifier presented to inference clients.
    public nonisolated let modelId: String
    /// The resolved checkpoint directory.
    public nonisolated let modelPath: String
    /// The family used by the server.
    public nonisolated let family: ModelFamily = .qwen4
    /// The validated packed checkpoint format.
    public nonisolated let format: String
    /// Maximum combined prompt and completion length.
    public nonisolated let contextLength: Int
    /// The storage precision of QSA keys and values.
    public nonisolated let kvMode: String
    /// The selected MTP or DFlash-2 companion.
    public nonisolated let drafterName: String?
    /// The active Metal device.
    public nonisolated let deviceName: String

    private let capacity: CapacityController
    private let bits: Int
    private var session: Session?
    private var parked: ParkedTurn?
    private var parkedEvictTask: Task<Void, Never>?
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    /// Retains the most recently completed turn's live KV cache for instant multi-turn handoff (`#7149`).
    private struct ParkedTurn {
        let cache: Qwen4KVCache
        let committedTokens: [Int]
        let promptPrefixTokens: [Int]
        let promptSnapshot: Qwen4KVCache.RecurrentSnapshot?
    }

    /// Keeps the adopted runtime alive while any descriptor references mapped memory.
    private final class Session {
        let tokenizer: BPETokenizer
        let weights: Qwen4Weights
        let ane: Qwen4ANE
        let draft: Qwen4Drafter?
        let disk: Qwen4PromptCache

        init(config: AnvilConfiguration, model: Qwen4Config) throws {
            let directory = model.directory
            tokenizer = try BPETokenizer(url: directory.appending(path: "tokenizer.json"))
            let archive = try Qwen4Metal.archivePath(hfHome: config.hfHome)
            let metal = try Qwen4Metal(archivePath: archive)
            weights = try Qwen4Weights(
                directory: directory, runtime: metal.runtime, engine: metal.engine, config: model)
            ane = try Qwen4ANE(
                engine: metal.engine, runtime: metal.runtime, isSplit: model.isSplit,
                mode: config.anePrefill, hfHome: config.hfHome)
            draft = try Qwen4Drafter(config: config, weights: weights)
            var identity = ""
            if config.promptCacheDir != nil {
                identity = try Qwen4PromptCache.fingerprint(directory: directory)
                if model.tableDirectory != directory {
                    identity += try Qwen4PromptCache.fingerprint(directory: model.tableDirectory)
                }
            }
            let key = [identity, model.routerMode ?? "stock", draft?.fingerprint ?? "none"].joined(separator: "|")
            disk = try Qwen4PromptCache(config: config, fingerprint: key)
            guard q4_engine_save_archive(metal.engine) == 0 else {
                throw AnvilEngineError.shaderCompilationFailed("Cannot save the Qwen4 Metal archive")
            }
            _ = metal.runtime.memoryStatus()
        }

        deinit {
            ane.close()
            q4_engine_suspend_residency(weights.engine)
        }
    }

    /// Opens a local packed model and any selected companion. KV storage grows with the request size.
    public init(config: AnvilConfiguration, directory: URL, inspection: CheckpointInspection) throws {
        let model = try Qwen4Config(
            directory: directory, routerMode: config.routerMode, gpuExpertCacheMb: config.gpuExpertCacheMb,
            fullTable: config.fullTable, hfHome: config.hfHome)
        guard inspection.family == .qwen4, inspection.format == model.format else {
            throw AnvilEngineError.invalidManifest("Qwen4 inspection disagrees with the checkpoint")
        }
        guard config.context > 0 else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 context length") }
        guard !config.swiftOverlay || model.hasOverlay else {
            throw AnvilEngineError.invalidManifest("Select a Qwen4 checkpoint with a Swift attention overlay")
        }
        switch config.globalKv.lowercased() {
        case "q4", "q4_0": (kvMode, bits) = ("q4_0", 4)
        case "q8", "q8_0": (kvMode, bits) = ("q8_0", 8)
        case "bf16", "bfloat16": (kvMode, bits) = ("bf16", 0)
        default: throw AnvilEngineError.unsupportedModel("Qwen4 KV requires q4_0, q8_0 or bf16")
        }
        modelRef = config.model
        modelId = config.effectiveServedModelId
        modelPath = directory.path
        format = model.format
        contextLength = min(config.context, model.maxContext)
        capacity = CapacityController(initial: config.capacity)
        let resources = try Session(config: config, model: model)
        deviceName = resources.weights.runtime.deviceName
        drafterName = resources.draft?.name
        session = resources
    }

    /// Starts a cancellable stream. A concurrent request receives a busy error.
    public nonisolated func generate(request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await self.run(request, stream: continuation)
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish(throwing: AnvilEngineError.cancelled)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in task.cancel() }
        }
    }

    /// Encodes text with optional tokenizer post-processing.
    public func tokenize(_ text: String, addSpecial: Bool) throws -> [Int] {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.encode(text, addSpecial: addSpecial)
    }

    /// Decodes a complete token sequence, including control tokens.
    public func detokenize(_ ids: [Int]) throws -> String {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.decode(ids)
    }

    /// Updates the duty cycle immediately, including during a pending pause.
    public nonisolated func setCapacity(_ percent: Int) async -> Int { capacity.setCapacity(percent) }

    /// Returns the effective GPU duty cycle.
    public nonisolated func currentCapacity() async -> Int { capacity.capacity }

    /// Removes Qwen4 snapshots from the configured disk prompt cache and evicts any parked live KV cache.
    public func clearPromptCache() throws -> CacheClearResponse {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        guard !busy else { throw AnvilEngineError.serverBusy }
        clearParked()
        return try session.disk.clear()
    }

    /// Reports snapshot counts and disk use without loading tensor payloads.
    public func promptCacheStatus() -> PromptCacheStatus {
        session?.disk.status(memoryEntries: parked == nil ? 0 : 1) ?? PromptCacheStatus()
    }

    /// Reports memory allocated on the active Metal device.
    public func memoryStatus() -> MemoryStatus { session?.weights.runtime.memoryStatus() ?? MemoryStatus() }

    /// Returns successful ANE projection dispatches since initialisation, or `nil` if uninitialised.
    public func aneDispatchCount() -> Int? { session?.ane.dispatchCount }

    /// Stops new work and waits for the current request to release its native buffers.
    public func close() async {
        clearParked()
        session = nil
        if busy { await withCheckedContinuation { waiters.append($0) } }
    }

    private func clearParked() {
        parkedEvictTask?.cancel()
        parkedEvictTask = nil
        parked = nil
    }

    private func parkTurn(_ turn: ParkedTurn) {
        clearParked()
        guard KVHandoffPolicy.canPark() else { return }
        parked = turn
        let ttl = KVHandoffPolicy.idleTTLSeconds
        parkedEvictTask = Task { [weak self] in
            do {
                try await Task.sleep(for: .seconds(ttl))
            } catch {
                return
            }
            await self?.evictParkedIfIdle()
        }
    }

    private func evictParkedIfIdle() {
        guard !busy else { return }
        clearParked()
    }

    private func checkActive() throws {
        try Task.checkCancellation()
        guard session != nil else { throw AnvilEngineError.engineUnloaded }
    }

    private func run(
        _ request: GenerationRequest, stream: AsyncThrowingStream<GenerationEvent, Error>.Continuation
    ) async throws {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        guard !busy else { throw AnvilEngineError.serverBusy }
        busy = true
        defer {
            busy = false
            for waiter in waiters { waiter.resume() }
            waiters.removeAll()
        }
        try checkActive()
        let start = ContinuousClock.now
        let model = session.weights.config
        let prompt = try Qwen4ChatTemplate.render(request)
        let tokens = try session.tokenizer.encode(prompt)
        guard let last = tokens.last, tokens.allSatisfy({ (0..<model.vocabSize).contains($0) }) else {
            throw AnvilEngineError.tokenizationFailed("Empty prompt or token outside the Qwen4 vocabulary")
        }
        guard tokens.count < contextLength else {
            throw AnvilEngineError.contextExceeded(promptTokens: tokens.count, contextLimit: contextLength)
        }
        guard request.maxTokens > 0 else { throw AnvilEngineError.internalError("maxTokens must be positive") }
        let limit = min(request.maxTokens, contextLength - tokens.count)
        let sampler = try Qwen4Sampler(request: request, vocabulary: model.vocabSize)
        var parser = try Qwen4OutputParser(
            tokenizer: session.tokenizer, toolsJSON: request.toolsJSON, stopSequences: request.stopSequences,
            startsInReasoning: prompt.hasSuffix("<think>"))
        let draft = session.draft
        let prefix = Array(tokens.dropLast())
        let neededCapacity = tokens.count + limit
        let bytesPerToken = (bits == 0 ? 512 : 32 * bits + 32) * 4 * 11 + 64 * 11

        // Attempt live in-memory KV cache handoff from the previous turn before allocating fresh KV storage.
        var previousParked = parked
        clearParked()
        var cache: Qwen4KVCache?
        var matched = 0
        if request.usePromptCache, let prev = previousParked {
            if !prev.committedTokens.isEmpty,
                prefix.count >= prev.committedTokens.count,
                prefix.starts(with: prev.committedTokens)
            {
                matched = prev.committedTokens.count
                if prev.cache.capacity >= neededCapacity {
                    cache = prev.cache
                    try cache?.ensureRegistered(drafter: draft)
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try Qwen4KVCache(
                        runtime: session.weights.runtime, engine: session.weights.engine, config: model,
                        capacity: allocCap, bits: bits, drafter: draft, clearSharedDrafter: false)
                    try grown.copyPrefix(from: prev.cache, tokenCount: matched)
                    previousParked = nil
                    try grown.ensureRegistered(drafter: draft)
                    cache = grown
                }
            } else if let snap = prev.promptSnapshot,
                !prev.promptPrefixTokens.isEmpty,
                prefix.count >= prev.promptPrefixTokens.count,
                prefix.starts(with: prev.promptPrefixTokens)
            {
                matched = prev.promptPrefixTokens.count
                prev.cache.restoreRecurrentSnapshot(snap, drafter: draft)
                if prev.cache.capacity >= neededCapacity {
                    cache = prev.cache
                    try cache?.ensureRegistered(drafter: draft)
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try Qwen4KVCache(
                        runtime: session.weights.runtime, engine: session.weights.engine, config: model,
                        capacity: allocCap, bits: bits, drafter: draft, clearSharedDrafter: false)
                    try grown.copyPrefix(from: prev.cache, tokenCount: matched)
                    previousParked = nil
                    try grown.ensureRegistered(drafter: draft)
                    cache = grown
                }
            }
        }
        previousParked = nil

        let useDisk = request.usePromptCache && session.disk.enabled
        let liveCache: Qwen4KVCache
        if let reused = cache {
            liveCache = reused
        } else {
            let allocCap = KVHandoffPolicy.allocationCapacity(
                needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
            liveCache = try Qwen4KVCache(
                runtime: session.weights.runtime, engine: session.weights.engine, config: model,
                capacity: allocCap, bits: bits, drafter: draft)
            let regions = liveCache.regions + (draft?.regions ?? [])
            matched = useDisk ? try session.disk.restore(prefixOf: prefix, regions: regions) : 0
        }

        let lookup = PromptLookup(prompt: tokens, promptText: prompt) { text in
            (try? session.tokenizer.encode(text, addSpecial: false)) ?? []
        }
        let decode = Qwen4Decode(
            weights: session.weights, cache: liveCache, draft: draft, sampler: sampler,
            lookup: lookup, ane: session.ane)
        let regions = liveCache.regions + (draft?.regions ?? [])
        decode.resume(from: prefix.prefix(matched))
        let prefillStart = ContinuousClock.now
        let initialPlan = try decode.batchedPrefillPlan(remaining: prefix.count - decode.position)
        var batchedActive = initialPlan.chunk > 0
        if batchedActive {
            try decode.beginBatchedPrefill(maxChunk: initialPlan.chunk)
        }
        defer {
            if batchedActive { decode.endBatchedPrefill() }
        }
        while decode.position < prefix.count {
            try checkActive()
            let before = ContinuousClock.now
            let remainingPrefix = prefix.count - decode.position
            let plan = try decode.batchedPrefillPlan(remaining: remainingPrefix)
            if plan.chunk > 0 {
                let take = plan.chunk
                if !batchedActive {
                    try decode.beginBatchedPrefill(maxChunk: take)
                    batchedActive = true
                }
                try decode.prefillBatched(
                    Array(prefix[decode.position..<(decode.position + take)]),
                    useANE: plan.useANE
                )
            } else {
                if batchedActive {
                    decode.endBatchedPrefill()
                    batchedActive = false
                }
                let end = min(prefix.count, decode.position + model.prefillChunkSize)
                try decode.prefill(Array(prefix[decode.position..<end]))
            }
            try await capacity.pace(active: before.duration(to: .now))
            await Task.yield()
        }
        if batchedActive {
            decode.endBatchedPrefill()
            batchedActive = false
        }
        var prefillTime = prefillStart.duration(to: .now)
        if useDisk && matched < prefix.count {
            try checkActive()
            try session.disk.store(tokens: prefix, regions: regions)
        }
        let promptSnapshot: Qwen4KVCache.RecurrentSnapshot? =
            (request.usePromptCache && prefix.count >= 64 && KVHandoffPolicy.canPark(extraBytes: 80 << 20))
            ? liveCache.captureRecurrentSnapshot(drafter: draft)
            : nil
        var anchor = last
        var emitted = 0
        var reason = "length"
        var first: ContinuousClock.Instant?
        generation: while emitted < limit {
            try checkActive()
            let before = ContinuousClock.now
            let batch = try decode.step(anchor: anchor, remaining: limit - emitted, first: emitted == 0)
            let ready = ContinuousClock.now
            if first == nil {
                first = ready
                prefillTime += before.duration(to: ready)
                _ = session.weights.runtime.memoryStatus()
            }
            for token in batch {
                emitted += 1
                if model.eosTokenIDs.contains(token) {
                    reason = "stop"
                    break generation
                }
                for event in try parser.push(token) { stream.yield(event) }
                if parser.stopped {
                    reason = "stop"
                    break generation
                }
                anchor = token
            }
            if emitted < limit {
                try await capacity.pace(active: before.duration(to: ready))
                await Task.yield()
            }
        }
        try checkActive()
        try decode.finish()
        let finalRegions = liveCache.regions + (draft?.regions ?? [])
        if useDisk && decode.committedTokens.count > prefix.count + 4 {
            try? session.disk.store(tokens: decode.committedTokens, regions: finalRegions)
        }
        if request.usePromptCache, !decode.committedTokens.isEmpty {
            parkTurn(
                ParkedTurn(
                    cache: liveCache,
                    committedTokens: decode.committedTokens,
                    promptPrefixTokens: prefix,
                    promptSnapshot: promptSnapshot
                ))
        }
        for event in parser.finish() { stream.yield(event) }
        let end = ContinuousClock.now
        let decodeTime = (first ?? end).duration(to: end).qwenSeconds
        let usage = GenerationUsage(promptTokens: tokens.count, cachedTokens: matched, completionTokens: emitted)
        let metrics = RequestMetric(
            timestamp: Date().timeIntervalSince1970, promptTokens: tokens.count, cachedTokens: matched,
            genTokens: emitted, prefillTps: Double(tokens.count - matched) / max(1e-9, prefillTime.qwenSeconds),
            decodeTps: emitted > 1 && decodeTime > 0 ? Double(emitted - 1) / decodeTime : nil,
            ttftMs: first.map { start.duration(to: $0).qwenSeconds * 1000 },
            totalMs: start.duration(to: end).qwenSeconds * 1000, cacheHit: matched > 0)
        stream.yield(
            .completed(usage: usage, finishReason: parser.hasToolCalls ? "tool_calls" : reason, metrics: metrics))
    }
}

extension Duration {
    fileprivate var qwenSeconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
