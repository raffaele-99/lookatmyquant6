import AnvilCore
import Foundation

// MARK: - Generation Request & Streaming Events

/// A single chat message passed to an Anvil inference engine.
public struct ChatMessage: Codable, Equatable, Sendable {
    public let role: String
    public let content: String
    public let name: String?
    public let toolCallId: String?
    public let reasoningContent: String?
    public let toolCalls: [ParsedToolCall]

    public init(
        role: String,
        content: String,
        name: String? = nil,
        toolCallId: String? = nil,
        reasoningContent: String? = nil,
        toolCalls: [ParsedToolCall] = []
    ) {
        self.role = role
        self.content = content
        self.name = name
        self.toolCallId = toolCallId
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
    }

    private enum CodingKeys: String, CodingKey {
        case role
        case content
        case name
        case toolCallId
        case reasoningContent
        case toolCalls
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        role = try container.decode(String.self, forKey: .role)
        content = try container.decode(String.self, forKey: .content)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        toolCallId = try container.decodeIfPresent(String.self, forKey: .toolCallId)
        reasoningContent = try container.decodeIfPresent(String.self, forKey: .reasoningContent)
        toolCalls = try container.decodeIfPresent([ParsedToolCall].self, forKey: .toolCalls) ?? []
    }
}

/// Structured output constraint parsed from OpenAI `response_format` or `/v1/responses` `text.format`.
public enum ResponseFormat: Codable, Equatable, Sendable {
    /// Require a valid JSON object without a fixed schema (`{"type": "json_object"}`).
    case jsonObject
    /// Require valid JSON conforming to a canonical compact JSON Schema (`{"type": "json_schema", ...}`).
    case jsonSchema(name: String, description: String?, schemaJSON: String, strict: Bool)

    /// Concise system-turn instruction enforcing the structured output format.
    public var systemInstruction: String {
        switch self {
        case .jsonObject:
            return "Respond with a valid JSON object only. Do not include markdown code fences or text outside the JSON object."
        case let .jsonSchema(name, description, schemaJSON, strict):
            var lines = [
                strict
                    ? "Respond with valid JSON only that strictly conforms to the JSON schema \"\(name)\"."
                    : "Respond with valid JSON only that conforms to the JSON schema \"\(name)\".",
            ]
            if let description {
                let trimmed = description.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    lines.append("Schema description: \(trimmed)")
                }
            }
            lines.append("Do not include markdown code fences or text outside the JSON.")
            lines.append("JSON Schema:\n\(schemaJSON)")
            return lines.joined(separator: "\n")
        }
    }
}

/// Parameters for a single generation request.
public struct GenerationRequest: Sendable {
    public let messages: [ChatMessage]
    public let rawPrompt: String?
    public let toolsJSON: String?
    public let maxTokens: Int
    public let temperature: Float
    public let topP: Float
    public let topK: Int
    public let minP: Float
    public let seed: UInt64?
    public let reasoningEffort: String
    public let usePromptCache: Bool
    public let stopSequences: [String]
    public let responseFormat: ResponseFormat?

    public init(
        messages: [ChatMessage] = [],
        rawPrompt: String? = nil,
        toolsJSON: String? = nil,
        maxTokens: Int = 1024,
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        seed: UInt64? = nil,
        reasoningEffort: String = "medium",
        usePromptCache: Bool = true,
        stopSequences: [String] = [],
        responseFormat: ResponseFormat? = nil
    ) {
        self.messages = messages
        self.rawPrompt = rawPrompt
        self.toolsJSON = toolsJSON
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.seed = seed
        self.reasoningEffort = reasoningEffort
        self.usePromptCache = usePromptCache
        self.stopSequences = stopSequences
        self.responseFormat = responseFormat
    }

    /// Concise structured-output instruction for templates, or `nil` when unconstrained.
    public var systemInstructionForResponseFormat: String? {
        responseFormat?.systemInstruction
    }
}

/// A parsed tool invocation emitted during streaming or completion.
public struct ParsedToolCall: Codable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

/// Token usage counts for a completed generation request.
public struct GenerationUsage: Codable, Equatable, Sendable {
    public let promptTokens: Int
    public let cachedTokens: Int
    public let completionTokens: Int

    public var totalTokens: Int { promptTokens + completionTokens }

    public init(promptTokens: Int, cachedTokens: Int = 0, completionTokens: Int) {
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.completionTokens = completionTokens
    }
}

/// Incremental event yielded by a running inference stream.
public enum GenerationEvent: Sendable {
    case reasoning(String)
    case content(String)
    case toolCall(ParsedToolCall)
    case completed(usage: GenerationUsage, finishReason: String, metrics: RequestMetric)
}

// MARK: - Checkpoint Inspection

/// Metadata read from a local checkpoint directory without loading weights.
public struct CheckpointInspection: Codable, Equatable, Sendable {
    public let path: String
    public let family: ModelFamily
    public let format: String
    public let architecture: String
    public let numLayers: Int
    public let hiddenSize: Int
    public let vocabSize: Int
    public let maxContext: Int
    public let hasDrafter: Bool
    public let diskBytes: Int64

    public init(
        path: String,
        family: ModelFamily,
        format: String,
        architecture: String,
        numLayers: Int,
        hiddenSize: Int,
        vocabSize: Int,
        maxContext: Int,
        hasDrafter: Bool,
        diskBytes: Int64
    ) {
        self.path = path
        self.family = family
        self.format = format
        self.architecture = architecture
        self.numLayers = numLayers
        self.hiddenSize = hiddenSize
        self.vocabSize = vocabSize
        self.maxContext = maxContext
        self.hasDrafter = hasDrafter
        self.diskBytes = diskBytes
    }
}

// MARK: - Inference Engine Protocol

/// Unified actor interface implemented by every Anvil native Metal 4.1 model backend.
public protocol InferenceBackend: AnyObject, Sendable {
    var modelRef: String { get }
    var modelId: String { get }
    var modelPath: String { get }
    var family: ModelFamily { get }
    var format: String { get }
    var contextLength: Int { get }
    var kvMode: String { get }
    var drafterName: String? { get }
    var deviceName: String { get }

    func generate(
        request: GenerationRequest
    ) -> AsyncThrowingStream<GenerationEvent, Error>

    func tokenize(_ text: String, addSpecial: Bool) async throws -> [Int]
    func detokenize(_ ids: [Int]) async throws -> String
    func setCapacity(_ percent: Int) async -> Int
    func currentCapacity() async -> Int
    func clearPromptCache() async throws -> CacheClearResponse
    func promptCacheStatus() async -> PromptCacheStatus
    func memoryStatus() async -> MemoryStatus
    func aneDispatchCount() async -> Int?
    func close() async
}

/// Errors surfaced by the native zero-Python Anvil inference engine.
public enum AnvilEngineError: Error, LocalizedError, Sendable {
    case checkpointNotFound(String)
    case invalidManifest(String)
    case unsupportedModel(String)
    case metalInitializationFailed(String)
    case shaderCompilationFailed(String)
    case tokenizationFailed(String)
    case contextExceeded(promptTokens: Int, contextLimit: Int)
    case serverBusy
    case engineUnloaded
    case cancelled
    case internalError(String)

    public var errorDescription: String? {
        switch self {
        case .checkpointNotFound(let path):
            return "Checkpoint not found at \(path)."
        case .invalidManifest(let detail):
            return "Invalid checkpoint manifest: \(detail)."
        case .unsupportedModel(let detail):
            return "Unsupported model format: \(detail)."
        case .metalInitializationFailed(let detail):
            return "Metal initialization failed: \(detail)."
        case .shaderCompilationFailed(let detail):
            return "Metal shader compilation failed: \(detail)."
        case .tokenizationFailed(let detail):
            return "Tokenization failed: \(detail)."
        case .contextExceeded(let prompt, let limit):
            return "Prompt (\(prompt) tokens) exceeds context limit (\(limit) tokens)."
        case .serverBusy:
            return "Server is busy serving another request."
        case .engineUnloaded:
            return "No model is currently loaded."
        case .cancelled:
            return "Generation was cancelled."
        case .internalError(let detail):
            return detail
        }
    }
}
