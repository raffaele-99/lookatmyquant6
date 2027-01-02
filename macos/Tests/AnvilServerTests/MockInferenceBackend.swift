import AnvilCore
import AnvilEngine
import Foundation

/// Deterministic Swift 6 actor implementing `InferenceBackend` for end-to-end `AnvilHTTPServer` tests.
actor MockInferenceBackend: InferenceBackend {
    nonisolated let modelRef: String
    nonisolated let modelId: String
    nonisolated let modelPath: String
    nonisolated let family: ModelFamily
    nonisolated let format: String
    nonisolated let contextLength: Int
    nonisolated let kvMode: String
    nonisolated let drafterName: String?
    nonisolated let deviceName: String

    private var reasoningChunks: [String]
    private var contentChunks: [String]
    private var toolCalls: [ParsedToolCall]
    private var finishReason: String
    private var usage: GenerationUsage
    private var metric: RequestMetric
    private var capacityPercent: Int
    private var aneDispatches: Int?
    private var clearedCacheCount: Int = 0
    private var isClosed: Bool = false
    private var capturedRequests: [GenerationRequest] = []

    init(
        modelRef: String = "netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        modelId: String = "Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit",
        modelPath: String = "/tmp/mock-glimmer",
        family: ModelFamily = .glimmer,
        format: String = "glimmer-lamq-1",
        contextLength: Int = 262_144,
        kvMode: String = "q4_0",
        drafterName: String? = "dflash2",
        deviceName: String = "Apple M4 Pro",
        reasoningChunks: [String] = ["Step 1: ", "multiply 17 by 23."],
        contentChunks: [String] = ["The answer is ", "391."],
        toolCalls: [ParsedToolCall] = [
            ParsedToolCall(
                id: "call_mock_01",
                name: "calculator",
                argumentsJSON: #"{"expression":"17*23"}"#
            ),
        ],
        finishReason: String = "stop",
        usage: GenerationUsage = GenerationUsage(promptTokens: 42, cachedTokens: 16, completionTokens: 24),
        metric: RequestMetric = RequestMetric(
            timestamp: 1_735_000_123.5,
            promptTokens: 42,
            cachedTokens: 16,
            genTokens: 24,
            prefillTps: 612.4,
            decodeTps: 74.8,
            ttftMs: 68.5,
            totalMs: 389.2,
            cacheHit: true
        ),
        capacityPercent: Int = 100,
        aneDispatches: Int? = 19
    ) {
        self.modelRef = modelRef
        self.modelId = modelId
        self.modelPath = modelPath
        self.family = family
        self.format = format
        self.contextLength = contextLength
        self.kvMode = kvMode
        self.drafterName = drafterName
        self.deviceName = deviceName
        self.reasoningChunks = reasoningChunks
        self.contentChunks = contentChunks
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
        self.metric = metric
        self.capacityPercent = capacityPercent
        self.aneDispatches = aneDispatches
    }

    nonisolated func generate(request: GenerationRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                await self.recordRequest(request)
                let (rChunks, cChunks, calls, reason, u, m) = await self.snapshotResponseScript()
                for chunk in rChunks {
                    continuation.yield(.reasoning(chunk))
                }
                for chunk in cChunks {
                    continuation.yield(.content(chunk))
                }
                for call in calls {
                    continuation.yield(.toolCall(call))
                }
                continuation.yield(.completed(usage: u, finishReason: reason, metrics: m))
                continuation.finish()
            }
        }
    }

    func tokenize(_ text: String, addSpecial: Bool) async throws -> [Int] {
        var ids = text.utf8.map { Int($0) }
        if addSpecial {
            ids.insert(1, at: 0)
        }
        return ids
    }

    func detokenize(_ ids: [Int]) async throws -> String {
        let bytes = ids.compactMap { id -> UInt8? in
            guard (0...255).contains(id), id != 1 else { return nil }
            return UInt8(id)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func setCapacity(_ percent: Int) async -> Int {
        let normalized = AnvilConfiguration.normalizedCapacity(percent)
        capacityPercent = normalized
        return normalized
    }

    func currentCapacity() async -> Int {
        capacityPercent
    }

    func clearPromptCache() async throws -> CacheClearResponse {
        clearedCacheCount += 1
        return CacheClearResponse(clearedBytes: 4096, removedFiles: 3)
    }

    func promptCacheStatus() async -> PromptCacheStatus {
        PromptCacheStatus(
            enabled: true,
            dir: "/tmp/mock-prompt-cache",
            budgetGb: 20.0,
            usedBytes: 8192,
            snapshotCount: 2,
            memoryEntries: 1
        )
    }

    func memoryStatus() async -> MemoryStatus {
        MemoryStatus(
            activeBytes: 13_500_000_000,
            peakBytes: 14_100_000_000,
            cacheBytes: 256_000_000,
            systemTotalBytes: 25_769_803_776,
            recommendedWorkingSetBytes: 19_327_352_832
        )
    }

    func aneDispatchCount() async -> Int? {
        aneDispatches
    }

    func close() async {
        isClosed = true
    }

    // MARK: - Test Inspection Helpers

    func lastRequest() -> GenerationRequest? {
        capturedRequests.last
    }

    func requestCount() -> Int {
        capturedRequests.count
    }

    func wasClosed() -> Bool {
        isClosed
    }

    func clearCacheInvocations() -> Int {
        clearedCacheCount
    }

    private func recordRequest(_ request: GenerationRequest) {
        capturedRequests.append(request)
    }

    private func snapshotResponseScript() -> ([String], [String], [ParsedToolCall], String, GenerationUsage, RequestMetric) {
        (reasoningChunks, contentChunks, toolCalls, finishReason, usage, metric)
    }
}
