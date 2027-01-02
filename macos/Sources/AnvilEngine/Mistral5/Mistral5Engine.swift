import AnvilCore
import CAnvilMistral5
import Foundation

/// Runs Mistral 5 Nano with a streamed expert arena and optional shared-context MTP.
public actor Mistral5Backend: InferenceBackend {
    /// Original repository identifier or local path.
    public nonisolated let modelRef: String
    /// Identifier advertised to clients.
    public nonisolated let modelId: String
    /// Resolved checkpoint directory.
    public nonisolated let modelPath: String
    /// Model family used by the inference server.
    public nonisolated let family: ModelFamily = .mistral5
    /// Packed checkpoint format.
    public nonisolated let format: String
    /// Maximum combined prompt and completion length.
    public nonisolated let contextLength: Int
    /// Precision of the DSA key and value caches.
    public nonisolated let kvMode: String
    /// Active speculative companion, if available.
    public nonisolated let drafterName: String?
    /// Display name of the Metal device.
    public nonisolated let deviceName: String

    private let capacity: CapacityController
    private var session: Session?
    private var parked: ParkedTurn?
    private var parkedEvictTask: Task<Void, Never>?
    private var generating = false
    private var closing: [CheckedContinuation<Void, Never>] = []

    /// Retains the most recently completed turn's live KV cache for instant multi-turn handoff (`#7149`).
    private struct ParkedTurn {
        let cache: Mistral5KVCache
        let committedTokens: [Int]
        let lastTargetHidden: [UInt16]?
        let promptTokens: [Int]
        let promptSnapshot: Mistral5KVCache.RecurrentSnapshot?
    }

    /// Retains all native resources until the last submission has completed.
    private final class Session {
        let config: Mistral5Config
        let tokenizer: TekkenTokenizer
        let engine: OpaquePointer
        let runtime: MetalRuntime
        let arena: Mistral5Arena
        let draft: Mistral5Drafter?
        let disk: Mistral5PromptCache

        init(directory: URL, settings: AnvilConfiguration, config: Mistral5Config) throws {
            self.config = config
            tokenizer = try TekkenTokenizer(url: directory.appending(path: "tekken.json"))
            guard tokenizer.vocabSize == config.vocabSize else {
                throw AnvilEngineError.invalidManifest("The Tekken vocabulary differs from the LM head")
            }
            let companion = try Mistral5Drafter.directory(for: settings, target: directory)
            disk = try Mistral5PromptCache(
                config: settings, roots: [directory] + (companion.map { [$0] } ?? []),
                kvMode: config.fp8KV ? "fp8" : "bf16"
            )
            let archive = Mistral5Backend.archiveURL(hfHome: settings.hfHome)
            try FileManager.default.createDirectory(
                at: archive.deletingLastPathComponent(), withIntermediateDirectories: true)
            let weights = try Mistral5Weights(directory: directory, config: config)
            let target = try weights.createTarget(archivePath: archive.path)
            guard let context = m5_target_metal_ctx(target) else {
                m5_target_destroy(target)
                throw AnvilEngineError.metalInitializationFailed("Missing Mistral 5 target context")
            }
            engine = target
            runtime = try MetalRuntime(adoptedContext: context) {
                withExtendedLifetime(weights) { m5_target_destroy(target) }
            }
            if let companion {
                draft = try Mistral5Drafter(directory: companion, weights: weights, target: target, runtime: runtime)
            } else {
                draft = nil
            }
            arena = try Mistral5Arena(runtime: runtime, config: config, biases: weights.routerBiases)
        }

        deinit {
            m5_target_sync(engine)
            m5_target_invalidate_cache(engine)
            // The native target retains a second no-copy view over the arena slab.
            m5_target_suspend_residency(engine)
        }
    }

    /// Opens an inspected checkpoint without downloading weights or starting a separate process.
    public init(config: AnvilConfiguration, directory: URL, inspection: CheckpointInspection) throws {
        guard inspection.family == .mistral5 else { throw AnvilEngineError.unsupportedModel(inspection.format) }
        guard config.context > 0 else { throw AnvilEngineError.invalidManifest("Invalid context length") }
        if let reason = VolumeInspector.validateStorage(for: config).userMessage {
            throw AnvilEngineError.internalError(reason)
        }
        let fp8: Bool?
        switch config.globalKv.lowercased() {
        case "auto", "": fp8 = nil
        case "fp8", "q8", "q8_0": fp8 = true
        case "bf16", "bfloat16": fp8 = false
        default: throw AnvilEngineError.unsupportedModel("Mistral 5 DSA requires fp8 or bf16")
        }
        let model = try Mistral5Config(directory: directory, preset: config.preset, cacheGB: config.cacheGb, fp8KV: fp8)
        guard model.format == inspection.format, model.banks.count == 28 else {
            throw AnvilEngineError.invalidManifest("Expected 28 expert banks in the inspected Mistral 5 checkpoint")
        }
        modelRef = config.model
        modelId = config.effectiveServedModelId
        modelPath = directory.path
        format = model.format
        kvMode = model.fp8KV ? "fp8" : "bf16"
        contextLength = min(
            config.context, model.maxContext, inspection.maxContext > 0 ? inspection.maxContext : model.maxContext)
        capacity = CapacityController(initial: config.capacity)
        let session = try Session(directory: directory, settings: config, config: model)
        deviceName = session.runtime.deviceName
        drafterName = session.draft == nil ? nil : "mtp_rtr2"
        self.session = session
    }

    /// The binary archive contains pipelines only. Disk prompt snapshots require a separate explicit path.
    static func archiveURL(hfHome: String?) -> URL {
        if let hfHome, !hfHome.isEmpty {
            return URL(fileURLWithPath: AnvilPaths.expandPath(hfHome), isDirectory: true)
                .appending(path: "anvil/metal/mistral5.metallib")
        }
        return AnvilPaths.homeDirectory().appending(path: "Library/Caches/com.anvil.app/metal/mistral5.metallib")
    }

    /// Starts cancellable generation. A second request cannot use the active arena concurrently.
    public nonisolated func generate(request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { stream in
            let task = Task {
                do {
                    try await self.run(request, stream: stream)
                    stream.finish()
                } catch is CancellationError {
                    stream.finish(throwing: AnvilEngineError.cancelled)
                } catch {
                    stream.finish(throwing: error)
                }
            }
            stream.onTermination = { @Sendable _ in task.cancel() }
        }
    }

    /// Encodes ordinary text, optionally prepending the beginning-of-sequence marker.
    public func tokenize(_ text: String, addSpecial: Bool) throws -> [Int] {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.encode(text, addSpecial: addSpecial)
    }

    /// Decodes token bytes, preserving explicit special markers.
    public func detokenize(_ ids: [Int]) throws -> String {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.decode(ids)
    }

    /// Changes the duty cycle and interrupts a pending pacing delay.
    public nonisolated func setCapacity(_ percent: Int) async -> Int { capacity.setCapacity(percent) }

    /// Returns the active duty cycle percentage.
    public nonisolated func currentCapacity() async -> Int { capacity.capacity }

    /// Removes the backend's snapshots while the engine is idle and evicts any parked live KV cache.
    public func clearPromptCache() throws -> CacheClearResponse {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        guard !generating else { throw AnvilEngineError.serverBusy }
        clearParked()
        return try session.disk.clear()
    }

    /// Returns the disk prompt cache budget and usage.
    public func promptCacheStatus() -> PromptCacheStatus {
        session?.disk.status(memoryEntries: parked == nil ? 0 : 1) ?? PromptCacheStatus()
    }

    /// Reports Metal allocations and the recommended working set.
    public func memoryStatus() -> MemoryStatus { session?.runtime.memoryStatus() ?? MemoryStatus() }

    /// Mistral 5 runs entirely on Metal.
    public func aneDispatchCount() -> Int? { nil }

    /// Stops accepting requests and waits for any active request to release its native resources.
    public func close() async {
        clearParked()
        session = nil
        if generating {
            await withCheckedContinuation { closing.append($0) }
        }
    }

    private func clearParked() {
        parkedEvictTask?.cancel()
        parkedEvictTask = nil
        if let old = parked, let session {
            withExtendedLifetime(old.cache) { m5_target_invalidate_cache(session.engine) }
        }
        parked = nil
    }

    private func parkTurn(_ turn: ParkedTurn) {
        clearParked()
        guard KVHandoffPolicy.canPark() else {
            if let session {
                withExtendedLifetime(turn.cache) { m5_target_invalidate_cache(session.engine) }
            }
            return
        }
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
        guard !generating else { return }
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
        guard !generating else { throw AnvilEngineError.serverBusy }
        generating = true
        defer {
            generating = false
            for waiter in closing { waiter.resume() }
            closing.removeAll()
        }
        let start = ContinuousClock.now
        try checkActive()
        let tokens = try Mistral5ChatTemplate.encode(request, tokenizer: session.tokenizer)
        guard var anchor = tokens.last else { throw AnvilEngineError.tokenizationFailed("Empty Mistral 5 prompt") }
        guard tokens.count < contextLength else {
            throw AnvilEngineError.contextExceeded(promptTokens: tokens.count, contextLimit: contextLength)
        }
        guard request.maxTokens > 0 else { throw AnvilEngineError.internalError("maxTokens must be positive") }
        let limit = min(request.maxTokens, contextLength - tokens.count)
        let sampler = try Mistral5Sampler(request: request, vocabulary: session.config.vocabSize)
        var parser = try Mistral5OutputParser(
            tokenizer: session.tokenizer, toolsJSON: request.toolsJSON, stopSequences: request.stopSequences
        )
        let neededCapacity = tokens.count + limit
        let dsaPerToken = (session.config.fp8KV ? 258 : 512) * 2 + 129
        let bytesPerToken = dsaPerToken * (session.draft != nil ? 9 : 8)

        var previousParked = parked
        parkedEvictTask?.cancel()
        parkedEvictTask = nil
        parked = nil

        var reusedCache: Mistral5KVCache?
        var matched = 0
        var pendingDraftHidden: [UInt16]?
        if request.usePromptCache, let prev = previousParked {
            if !prev.committedTokens.isEmpty,
                tokens.count > prev.committedTokens.count,
                tokens.starts(with: prev.committedTokens)
            {
                matched = prev.committedTokens.count
                pendingDraftHidden = prev.lastTargetHidden
                if prev.cache.capacity >= neededCapacity {
                    reusedCache = prev.cache
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try Mistral5KVCache(
                        runtime: session.runtime, config: session.config, capacity: allocCap,
                        includeDraft: session.draft != nil)
                    try grown.copyPrefix(from: prev.cache, length: matched)
                    withExtendedLifetime(prev.cache) { m5_target_invalidate_cache(session.engine) }
                    reusedCache = grown
                }
            } else if let snap = prev.promptSnapshot,
                prev.promptTokens.count > 1,
                tokens.count >= prev.promptTokens.count,
                tokens.starts(with: prev.promptTokens)
            {
                matched = prev.promptTokens.count - 1
                prev.cache.restoreRecurrentSnapshot(snap)
                if prev.cache.capacity >= neededCapacity {
                    reusedCache = prev.cache
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try Mistral5KVCache(
                        runtime: session.runtime, config: session.config, capacity: allocCap,
                        includeDraft: session.draft != nil)
                    try grown.copyPrefix(from: prev.cache, length: matched)
                    withExtendedLifetime(prev.cache) { m5_target_invalidate_cache(session.engine) }
                    reusedCache = grown
                }
            } else {
                withExtendedLifetime(prev.cache) { m5_target_invalidate_cache(session.engine) }
            }
        } else if let prev = previousParked {
            withExtendedLifetime(prev.cache) { m5_target_invalidate_cache(session.engine) }
        }
        previousParked = nil

        let useDisk = request.usePromptCache && session.disk.enabled
        let cache: Mistral5KVCache
        if let reusedCache {
            cache = reusedCache
        } else {
            let allocCap = KVHandoffPolicy.allocationCapacity(
                needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
            cache = try Mistral5KVCache(
                runtime: session.runtime, config: session.config, capacity: allocCap,
                includeDraft: session.draft != nil)
            matched = useDisk ? try session.disk.restore(prompt: tokens, segments: cache.segments(length:)) : 0
        }
        var didPark = false
        defer {
            if !didPark {
                withExtendedLifetime(cache) { m5_target_invalidate_cache(session.engine) }
            }
        }
        try session.draft?.prepare(prompt: tokens, greedy: sampler.greedy)
        let promptText = request.rawPrompt ?? request.messages.map(\.content).joined(separator: "\n")
        let lookup = PromptLookup(prompt: tokens, promptText: promptText) { text in
            (try? session.tokenizer.encode(text, addSpecial: false)) ?? []
        }
        var decoder = Mistral5Decode(
            target: session.engine, arena: session.arena, cache: cache, draft: session.draft,
            config: session.config, sampler: sampler, lookup: lookup, eosID: session.tokenizer.eos
        )
        decoder.resume(from: tokens.prefix(matched))
        if let pendingDraftHidden, matched > 0 {
            try decoder.completeDraftHandoff(
                nextToken: tokens[matched], position: matched - 1, hiddenRow: pendingDraftHidden)
        }
        var position = matched
        let useBatchedPrefill = Self.batchedPrefillEnabled
        let batchChunk = Self.prefillChunkSize
        var usedBatchedPrefill = false
        defer {
            if usedBatchedPrefill {
                decoder.releasePrefillWorkspace()
            }
        }
        let prefillStart = ContinuousClock.now
        while position < tokens.count - 1 {
            try checkActive()
            let before = ContinuousClock.now
            let remaining = (tokens.count - 1) - position
            if useBatchedPrefill && remaining >= 32 {
                let end = position + min(remaining, batchChunk)
                usedBatchedPrefill = true
                try decoder.prefillBatched(tokens, range: position..<end)
                position = end
            } else {
                let end = min(position + 8, tokens.count - 1)
                try decoder.prefill(tokens, range: position..<end)
                position = end
            }
            try await capacity.pace(active: before.duration(to: .now))
            await Task.yield()
        }
        if usedBatchedPrefill {
            decoder.releasePrefillWorkspace()
            usedBatchedPrefill = false
        }
        var prefillTime = prefillStart.duration(to: .now)
        if useDisk, matched < position {
            try session.disk.store(prompt: tokens, segments: cache.segments(length: position))
        }
        let promptSnapshot: Mistral5KVCache.RecurrentSnapshot? =
            (request.usePromptCache && tokens.count >= 64 && KVHandoffPolicy.canPark(extraBytes: 32 << 20))
            ? cache.captureRecurrentSnapshot()
            : nil
        var emitted = 0
        var first: ContinuousClock.Instant?
        var reason = "length"
        generation: while emitted < limit {
            try checkActive()
            let before = ContinuousClock.now
            let result = try decoder.step(anchor: anchor, position: position, remaining: limit - emitted)
            let ready = ContinuousClock.now
            if first == nil {
                first = ready
                prefillTime += before.duration(to: ready)
            }
            for id in result {
                emitted += 1
                position += 1
                anchor = Int(id)
                for event in try parser.push(anchor) { stream.yield(event) }
                if parser.stopped {
                    reason = "stop"
                    break generation
                }
            }
            if emitted < limit {
                try await capacity.pace(active: before.duration(to: ready))
                await Task.yield()
            }
        }
        try checkActive()
        let lastHidden = try decoder.finishForHandoff(position: decoder.committedTokens.count)
        if useDisk, decoder.committedTokens.count > tokens.count - 1 {
            let nextTok = Int(decoder.previous?.tokens.last ?? UInt32(anchor))
            if let lastHidden {
                try decoder.completeDraftHandoff(
                    nextToken: nextTok, position: decoder.committedTokens.count - 1, hiddenRow: lastHidden)
            }
            try? session.disk.store(
                prompt: decoder.committedTokens + [nextTok],
                segments: cache.segments(length: decoder.committedTokens.count))
        }
        if request.usePromptCache, !decoder.committedTokens.isEmpty {
            didPark = true
            parkTurn(
                ParkedTurn(
                    cache: cache,
                    committedTokens: decoder.committedTokens,
                    lastTargetHidden: lastHidden,
                    promptTokens: tokens,
                    promptSnapshot: promptSnapshot
                ))
        }
        for event in parser.finish() { stream.yield(event) }
        let end = ContinuousClock.now
        let decodeSeconds = Self.seconds((first ?? end).duration(to: end))
        let usage = GenerationUsage(promptTokens: tokens.count, cachedTokens: matched, completionTokens: emitted)
        let metrics = RequestMetric(
            timestamp: Date().timeIntervalSince1970,
            promptTokens: tokens.count, cachedTokens: matched, genTokens: emitted,
            prefillTps: Double(tokens.count - matched) / max(1e-9, Self.seconds(prefillTime)),
            decodeTps: emitted > 1 && decodeSeconds > 0 ? Double(emitted - 1) / decodeSeconds : nil,
            ttftMs: first.map { Self.seconds(start.duration(to: $0)) * 1000 },
            totalMs: Self.seconds(start.duration(to: end)) * 1000, cacheHit: matched > 0
        )
        stream.yield(
            .completed(usage: usage, finishReason: parser.hasToolCalls ? "tool_calls" : reason, metrics: metrics))
    }

    private static var batchedPrefillEnabled: Bool {
        ProcessInfo.processInfo.environment["ANVIL_MISTRAL5_BATCHED_PREFILL"] != "0"
    }

    private static var prefillChunkSize: Int {
        if let raw = ProcessInfo.processInfo.environment["ANVIL_MISTRAL5_PREFILL_CHUNK"],
            let parsed = Int(raw), (32...4096).contains(parsed)
        {
            return parsed
        }
        let mem = SystemMemoryMonitor.snapshot()
        if mem.pressure == "normal" {
            if mem.availableBytes >= Int64(3) << 30 { return 4096 }
            if mem.availableBytes >= Int64(3) << 29 { return 2048 }
        }
        return 512
    }

    private static func seconds(_ duration: Duration) -> Double {
        let components = duration.components
        return Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
