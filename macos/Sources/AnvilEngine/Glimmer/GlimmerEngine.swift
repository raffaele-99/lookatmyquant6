import AnvilCore
import CAnvilGlimmer
import Foundation

/// Locations for small compiler artefacts. Checkpoint and disk prompt cache paths remain independent.
struct GlimmerCompilationCache {
    let metal: URL
    let ane: URL

    init(hfHome: String?) {
        let root: URL
        if let hfHome, !hfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            root = URL(filePath: AnvilPaths.expandPath(hfHome), directoryHint: .isDirectory)
                .appending(path: "anvil", directoryHint: .isDirectory)
        } else {
            root = URL.cachesDirectory.appending(path: AnvilPaths.bundleIdentifier, directoryHint: .isDirectory)
        }
        metal = root.appending(path: "metal", directoryHint: .isDirectory)
        ane = root.appending(path: "ane", directoryHint: .isDirectory)
    }
}

/// Serialises all access to mapped weights, target and draft queues, and the disk prompt cache.
public actor GlimmerBackend: InferenceBackend {
    /// Original Hub identifier or local directory.
    public nonisolated let modelRef: String
    /// Model identifier advertised to clients.
    public nonisolated let modelId: String
    /// Resolved directory containing the mapped weights.
    public nonisolated let modelPath: String
    /// Model family reported to the server.
    public nonisolated let family: ModelFamily = .glimmer
    /// Checkpoint format determined during inspection.
    public nonisolated let format: String
    /// Maximum combined prompt and completion length.
    public nonisolated let contextLength: Int
    /// Precision of global attention. Sliding-window layers always use BF16.
    public nonisolated let kvMode: String
    /// The active speculative companion, if present.
    public nonisolated let drafterName: String?
    /// Name of the Metal device serving this model.
    public nonisolated let deviceName: String

    private let capacity: CapacityController
    private let bits: Int
    private let sparse: UInt32
    private var session: Session?
    private var parked: ParkedTurn?
    private var parkedEvictTask: Task<Void, Never>?
    private var generating = false
    private var closing: [CheckedContinuation<Void, Never>] = []

    /// Retains the most recently completed turn's live KV cache for instant multi-turn handoff (`#7149`).
    private struct ParkedTurn {
        let cache: GlimmerKVCache
        let committedTokens: [Int]
        let promptPrefixTokens: [Int]
        let swaSnapshot: GlimmerKVCache.SWASnapshot?
    }

    /// Holds resources until all native queues have finished their synchronous submissions.
    private final class Session {
        let model: GlimmerModel
        let draft: GlimmerDrafter?
        let ane: GlimmerANE
        let tokenizer: BPETokenizer
        let disk: GlimmerPromptCache

        init(
            directory: URL, config: AnvilConfiguration, inspection: CheckpointInspection, sparse: UInt32
        ) throws {
            tokenizer = try BPETokenizer(url: directory.appending(path: "tokenizer.json"))
            let compilerCache = GlimmerCompilationCache(hfHome: config.hfHome)
            try FileManager.default.createDirectory(at: compilerCache.metal, withIntermediateDirectories: true)
            let archive = compilerCache.metal.appending(path: "glimmer.metallib")
            let runtime = try MetalRuntime(glimmerArchivePath: archive.path)
            model = try GlimmerModel(directory: directory, format: inspection.format, runtime: runtime)
            ane = GlimmerANE(runtime: runtime, mode: config.anePrefill, cacheDirectory: compilerCache.ane)
            let draftURL: URL?
            switch config.drafter {
            case nil, "auto": draftURL = inspection.hasDrafter ? directory.appending(path: "dflash2") : nil
            case "none", "off": draftURL = nil
            case "dflash2": draftURL = directory.appending(path: "dflash2")
            case let path?:
                draftURL = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true)
            }
            if let draftURL {
                guard FileManager.default.fileExists(atPath: draftURL.appending(path: "config.json").path) else {
                    throw AnvilEngineError.checkpointNotFound(draftURL.path)
                }
                draft = try GlimmerDrafter(directory: draftURL, target: model)
            } else {
                draft = nil
            }
            let key = "\(model.fingerprint)|\(sparse)|\(draft?.fingerprint ?? "none")|\(config.anePrefill ?? "auto")"
            disk = try GlimmerPromptCache(config: config, fingerprint: key)
            // Reserve at least one anchor and one completion token outside the prefill batch.
            try ane.warmUp(layers: model.prefillLayers, maxRows: min(2048, config.context - 2))
        }

        deinit {
            ane.detach()
            glimmer_engine_invalidate_cache(model.engine)
            glimmer_prefill_suspend_residency(model.runtime.context)
        }
    }

    init(config: AnvilConfiguration, directory: URL, inspection: CheckpointInspection) throws {
        modelRef = config.model
        modelId = config.effectiveServedModelId
        modelPath = directory.path
        format = inspection.format
        guard config.context > 0 else { throw AnvilEngineError.invalidManifest("Invalid context length") }
        contextLength = min(config.context, inspection.maxContext > 0 ? inspection.maxContext : 262_144, 262_144)
        switch config.globalKv.lowercased() {
        case "q4_0", "q4": (kvMode, bits) = ("q4_0", 4)
        case "q8_0", "q8": (kvMode, bits) = ("q8_0", 8)
        case "bf16", "bfloat16": (kvMode, bits) = ("bf16", 0)
        default: throw AnvilEngineError.unsupportedModel("Glimmer global KV requires q4_0, q8_0 or bf16")
        }
        sparse = UInt32(min(contextLength, max(0, config.globalSparseK ?? 8192)))
        capacity = CapacityController(initial: config.capacity)
        let resources = try Session(directory: directory, config: config, inspection: inspection, sparse: sparse)
        deviceName = resources.model.runtime.deviceName
        drafterName = resources.draft == nil ? nil : "dflash2"
        session = resources
    }

    /// Starts a cancellable generation. Concurrent requests receive a busy error.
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

    /// Encodes text with the checkpoint's optional post-processing template.
    public func tokenize(_ text: String, addSpecial: Bool) throws -> [Int] {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.encode(text, addSpecial: addSpecial)
    }

    /// Decodes a complete token sequence, including special tokens.
    public func detokenize(_ ids: [Int]) throws -> String {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        return try session.tokenizer.decode(ids)
    }

    /// Updates the duty cycle and wakes a pending throttle delay.
    public nonisolated func setCapacity(_ percent: Int) async -> Int { capacity.setCapacity(percent) }
    /// Returns the duty cycle as a percentage.
    public nonisolated func currentCapacity() async -> Int { capacity.capacity }

    /// Removes Glimmer snapshots from the configured disk prompt cache and evicts any parked live KV cache.
    public func clearPromptCache() throws -> CacheClearResponse {
        guard let session else { throw AnvilEngineError.engineUnloaded }
        guard !generating else { throw AnvilEngineError.serverBusy }
        clearParked()
        return try session.disk.clear()
    }

    /// Returns disk usage without reading tensor payloads.
    public func promptCacheStatus() -> PromptCacheStatus {
        session?.disk.status(memoryEntries: parked == nil ? 0 : 1) ?? PromptCacheStatus()
    }
    /// Reads allocation statistics from the active Metal device.
    public func memoryStatus() -> MemoryStatus { session?.model.runtime.memoryStatus() ?? MemoryStatus() }
    /// Returns successful ANE dispatches since initialisation, or nil before the first eligible prefill.
    public func aneDispatchCount() -> Int? { session?.ane.dispatchCount }

    /// Prevents new submissions and waits for any current operation to release its buffers.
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
        let text = try GlimmerChatTemplate.render(request, tokenizer: session.tokenizer)
        var tokens = try session.tokenizer.encode(text, addSpecial: false)
        let model = session.model
        if tokens.isEmpty, let bos = model.config.bosTokenId { tokens = [bos] }
        guard !tokens.isEmpty, tokens.allSatisfy({ (0..<model.config.vocabSize).contains($0) }) else {
            throw AnvilEngineError.tokenizationFailed("Empty prompt or token outside the Glimmer vocabulary")
        }
        guard tokens.count < contextLength else {
            throw AnvilEngineError.contextExceeded(promptTokens: tokens.count, contextLimit: contextLength)
        }
        guard request.maxTokens > 0 else { throw AnvilEngineError.internalError("maxTokens must be positive") }
        let limit = min(request.maxTokens, contextLength - tokens.count)
        let sampler = try GlimmerSampler(request: request, vocab: model.config.vocabSize)
        var parser = try GlimmerOutputParser(
            tokenizer: session.tokenizer, toolsJSON: request.toolsJSON, stopSequences: request.stopSequences
        )
        let prefix = Array(tokens.dropLast())
        let neededCapacity = tokens.count + limit
        let globalRowBytes = bits == 0 ? 256 : bits * 16 + 16
        let bytesPerToken = 2 * 2 * 13 * globalRowBytes
        let draftRegions = session.draft?.regions ?? []

        var previousParked = parked
        clearParked()
        var reusedCache: GlimmerKVCache?
        var matched = 0
        if request.usePromptCache, let prev = previousParked {
            if !prev.committedTokens.isEmpty,
                prefix.count >= prev.committedTokens.count,
                prefix.starts(with: prev.committedTokens)
            {
                matched = prev.committedTokens.count
                if prev.cache.capacity >= neededCapacity {
                    reusedCache = prev.cache
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try GlimmerKVCache(model: model, capacity: allocCap, bits: bits)
                    try grown.copyPrefix(from: prev.cache, tokenCount: matched)
                    previousParked = nil
                    reusedCache = grown
                }
            } else if let snap = prev.swaSnapshot,
                !prev.promptPrefixTokens.isEmpty,
                prefix.count >= prev.promptPrefixTokens.count,
                prefix.starts(with: prev.promptPrefixTokens)
            {
                matched = prev.promptPrefixTokens.count
                prev.cache.restoreSWASnapshot(snap, drafterRegions: draftRegions)
                if prev.cache.capacity >= neededCapacity {
                    reusedCache = prev.cache
                } else {
                    let allocCap = KVHandoffPolicy.allocationCapacity(
                        needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
                    let grown = try GlimmerKVCache(model: model, capacity: allocCap, bits: bits)
                    try grown.copyPrefix(from: prev.cache, tokenCount: matched)
                    previousParked = nil
                    reusedCache = grown
                }
            }
        }
        previousParked = nil

        let useDisk = request.usePromptCache && session.disk.enabled
        let cache: GlimmerKVCache
        if let reusedCache {
            cache = reusedCache
        } else {
            let allocCap = KVHandoffPolicy.allocationCapacity(
                needed: neededCapacity, contextLimit: contextLength, bytesPerToken: bytesPerToken)
            cache = try GlimmerKVCache(model: model, capacity: allocCap, bits: bits)
            let regions = cache.regions + draftRegions
            matched = useDisk ? try session.disk.restore(prefixOf: prefix, regions: regions) : 0
        }
        var decode = GlimmerDecode(
            model: model, cache: cache, draft: session.draft, sparse: sparse, sampler: sampler, prompt: tokens,
            promptText: text, encode: { (try? session.tokenizer.encode($0, addSpecial: false)) ?? [] }
        )
        let regions = cache.regions + draftRegions
        let prefillStart = ContinuousClock.now
        try await prefill(prefix, from: matched, decode: decode, ane: session.ane)
        let prefixDuration = prefillStart.duration(to: .now)
        if useDisk && matched < prefix.count {
            try session.disk.store(tokens: prefix, regions: regions)
        }
        let swaSnapshot: GlimmerKVCache.SWASnapshot? =
            request.usePromptCache
            ? cache.captureSWASnapshot(promptCount: prefix.count, maxNewTokens: limit, drafterRegions: draftRegions)
            : nil

        var committedTokens = prefix
        var anchor = tokens[tokens.count - 1]
        var position = prefix.count
        var emitted = 0
        var first: ContinuousClock.Instant?
        var prefillDuration = prefixDuration
        var reason = "length"
        generation: while emitted < limit {
            try checkActive()
            let before = ContinuousClock.now
            let result = try decode.step(
                anchor: anchor, position: position, remaining: limit - emitted, first: emitted == 0
            )
            let ready = ContinuousClock.now
            if first == nil {
                first = ready
                prefillDuration += before.duration(to: ready)
            }
            for id in result {
                committedTokens.append(anchor)
                emitted += 1
                if model.eos.contains(id) {
                    reason = "stop"
                    break generation
                }
                for event in try parser.push(id) { stream.yield(event) }
                if parser.stopped {
                    reason = "stop"
                    break generation
                }
                anchor = id
                position += 1
            }
            if emitted < limit {
                try await capacity.pace(active: before.duration(to: ready))
                await Task.yield()
            }
        }
        try decode.finish(emittedThrough: prefix.count + emitted)
        if useDisk && committedTokens.count > prefix.count + 4 {
            try? session.disk.store(tokens: committedTokens, regions: regions)
        }
        if request.usePromptCache, !committedTokens.isEmpty {
            parkTurn(
                ParkedTurn(
                    cache: cache,
                    committedTokens: committedTokens,
                    promptPrefixTokens: prefix,
                    swaSnapshot: swaSnapshot
                ))
        }
        for event in parser.finish() { stream.yield(event) }
        try checkActive()
        let end = ContinuousClock.now
        let decodeSeconds = (first ?? end).duration(to: end).secondsValue
        let usage = GenerationUsage(promptTokens: tokens.count, cachedTokens: matched, completionTokens: emitted)
        let metric = RequestMetric(
            timestamp: Date().timeIntervalSince1970,
            promptTokens: tokens.count, cachedTokens: matched, genTokens: emitted,
            prefillTps: Double(tokens.count - matched) / max(1e-9, prefillDuration.secondsValue),
            decodeTps: emitted > 1 && decodeSeconds > 0 ? Double(emitted - 1) / decodeSeconds : nil,
            ttftMs: first.map { start.duration(to: $0).secondsValue * 1000 },
            totalMs: start.duration(to: end).secondsValue * 1000,
            cacheHit: matched > 0
        )
        stream.yield(
            .completed(usage: usage, finishReason: parser.hasToolCalls ? "tool_calls" : reason, metrics: metric))
    }

    private func prefill(
        _ prefix: [Int], from matched: Int, decode: GlimmerDecode, ane: GlimmerANE
    ) async throws {
        defer { ane.detach() }
        let count = prefix.count - matched
        let model = decode.model
        let draft = decode.draft
        let draftStart = max(0, prefix.count - (draft?.window ?? 0) - 32)
        var batched: GlimmerPrefill?
        if count >= 64, !model.prefillLayers.isEmpty {
            batched = try GlimmerPrefill(model: model, ane: ane, remaining: count, taps: draft?.taps.count ?? 0)
        }
        var position = matched
        var bound = false
        while position < prefix.count {
            try checkActive()
            let before = ContinuousClock.now
            if let batch = batched, prefix.count - position >= 64 {
                try GlimmerKVCache.checkHeadroom()
                let end = min(prefix.count, position + batch.chunkSize)
                let done = try batch.forward(
                    tokens: prefix[position..<end], position: position, cache: decode.cache,
                    sparse: prefix.count - end < 512 ? 0 : sparse, draft: draft, draftStart: draftStart
                )
                if done {
                    position = end
                } else {
                    batched = nil
                    continue
                }
            } else {
                if !bound { try decode.cache.bindForDecode() }
                bound = true
                let end = min(position + 16, prefix.count)
                try decode.append(prefix[position..<end], position: position)
                position = end
            }
            try await capacity.pace(active: before.duration(to: .now))
            await Task.yield()
        }
        if !bound { try decode.cache.bindForDecode() }
    }
}

extension Duration {
    fileprivate var secondsValue: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
