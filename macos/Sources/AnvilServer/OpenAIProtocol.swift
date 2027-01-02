import AnvilCore
import AnvilEngine
import Foundation

/// Implements OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions`, and `POST /v1/responses`.
public enum OpenAIProtocol {
    // MARK: - GET /v1/models

    /// Handles `GET /v1/models`, advertising the active loaded model or an empty list when unloaded.
    public static func handleModels(state: ServerState) async -> HTTPResponse {
        let status = await state.buildServerStatus()
        guard let backend = await state.activeBackend() else {
            return encodeJSONObject(["object": "list", "data": []])
        }
        let created = Int(Date().timeIntervalSince1970)
        let entry: [String: Any] = [
            "id": backend.modelId,
            "object": "model",
            "created": created,
            "owned_by": "anvil",
            "context_length": backend.contextLength,
            "format": backend.format,
            "family": backend.family.rawValue,
            "vision_supported": status.visionSupported,
            "reasoning_effort": status.reasoningEffort ?? "medium",
            "available_reasoning_efforts": status.availableReasoningEfforts,
        ]
        return encodeJSONObject([
            "object": "list",
            "data": [entry],
        ])
    }

    // MARK: - POST /v1/chat/completions

    /// Handles `POST /v1/chat/completions` (both non-streaming JSON and streaming SSE).
    public static func handleChatCompletions(
        request: HTTPRequest,
        state: ServerState,
        sseWriter: SSEStreamWriter,
        corsHeaders: [(String, String)]
    ) async -> HTTPHandlerResult {
        let parsed: ParsedChatCompletionRequest
        do {
            parsed = try parseChatCompletionRequest(data: request.body)
        } catch let error as ProtocolValidationError {
            return .response(.error(status: 400, type: "invalid_request_error", message: error.message))
        } catch {
            return .response(.error(status: 400, type: "invalid_request_error", message: "Malformed JSON request body."))
        }

        let acquired: (backend: any InferenceBackend, defaults: InferenceDefaults)
        do {
            acquired = try await state.acquireInference()
        } catch let engineError as AnvilEngineError {
            return .response(responseForEngineError(engineError))
        } catch {
            return .response(.error(status: 500, type: "internal_error", message: error.localizedDescription))
        }

        let genRequest = GenerationRequest(
            messages: parsed.messages,
            rawPrompt: nil,
            toolsJSON: parsed.toolsJSON,
            maxTokens: parsed.maxTokens ?? acquired.defaults.maxTokens,
            temperature: parsed.temperature ?? acquired.defaults.temp,
            topP: parsed.topP ?? acquired.defaults.topP,
            topK: parsed.topK ?? acquired.defaults.topK,
            minP: parsed.minP ?? acquired.defaults.minP,
            seed: parsed.seed ?? acquired.defaults.seed,
            reasoningEffort: parsed.reasoningEffort ?? acquired.defaults.reasoningEffort,
            usePromptCache: acquired.defaults.usePromptCache,
            stopSequences: parsed.stopSequences,
            responseFormat: parsed.responseFormat
        )

        let completionId = "chatcmpl-\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))"
        let created = Int(Date().timeIntervalSince1970)
        let modelId = acquired.backend.modelId

        if parsed.stream {
            return await streamChatCompletion(
                completionId: completionId,
                created: created,
                modelId: modelId,
                includeUsage: parsed.includeUsage,
                backend: acquired.backend,
                request: genRequest,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
        } else {
            let response = await collectChatCompletion(
                completionId: completionId,
                created: created,
                modelId: modelId,
                backend: acquired.backend,
                request: genRequest,
                state: state
            )
            return .response(response)
        }
    }

    // MARK: - POST /v1/responses

    /// Handles `POST /v1/responses` (OpenAI Responses API for Codex CLI, streaming & non-streaming).
    public static func handleResponses(
        request: HTTPRequest,
        state: ServerState,
        sseWriter: SSEStreamWriter,
        corsHeaders: [(String, String)]
    ) async -> HTTPHandlerResult {
        let parsed: ParsedResponsesRequest
        do {
            parsed = try parseResponsesRequest(data: request.body)
        } catch let error as ProtocolValidationError {
            return .response(.error(status: 400, type: "invalid_request_error", message: error.message))
        } catch {
            return .response(.error(status: 400, type: "invalid_request_error", message: "Malformed JSON request body."))
        }

        let acquired: (backend: any InferenceBackend, defaults: InferenceDefaults)
        do {
            acquired = try await state.acquireInference()
        } catch let engineError as AnvilEngineError {
            return .response(responseForEngineError(engineError))
        } catch {
            return .response(.error(status: 500, type: "internal_error", message: error.localizedDescription))
        }

        let genRequest = GenerationRequest(
            messages: parsed.messages,
            rawPrompt: nil,
            toolsJSON: parsed.toolsJSON,
            maxTokens: parsed.maxOutputTokens ?? acquired.defaults.maxTokens,
            temperature: parsed.temperature ?? acquired.defaults.temp,
            topP: parsed.topP ?? acquired.defaults.topP,
            topK: parsed.topK ?? acquired.defaults.topK,
            minP: parsed.minP ?? acquired.defaults.minP,
            seed: parsed.seed ?? acquired.defaults.seed,
            reasoningEffort: parsed.reasoningEffort ?? acquired.defaults.reasoningEffort,
            usePromptCache: acquired.defaults.usePromptCache,
            stopSequences: [],
            responseFormat: parsed.responseFormat
        )

        let responseId = "resp_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))"
        let createdAt = Int(Date().timeIntervalSince1970)
        let modelId = acquired.backend.modelId

        if parsed.stream {
            return await streamResponsesAPI(
                responseId: responseId,
                createdAt: createdAt,
                modelId: modelId,
                backend: acquired.backend,
                request: genRequest,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
        } else {
            let response = await collectResponsesAPI(
                responseId: responseId,
                createdAt: createdAt,
                modelId: modelId,
                backend: acquired.backend,
                request: genRequest,
                state: state
            )
            return .response(response)
        }
    }

    // MARK: - Chat Completions Execution

    private static func collectChatCompletion(
        completionId: String,
        created: Int,
        modelId: String,
        backend: any InferenceBackend,
        request: GenerationRequest,
        state: ServerState
    ) async -> HTTPResponse {
        var reasoning = ""
        var content = ""
        var toolCalls: [ParsedToolCall] = []
        var usage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var finishReason = "stop"
        var recordedMetric: RequestMetric?

        do {
            for try await event in backend.generate(request: request) {
                switch event {
                case .reasoning(let delta):
                    reasoning += delta
                case .content(let delta):
                    content += delta
                case .toolCall(let call):
                    toolCalls.append(call)
                case .completed(let u, let reason, let metric):
                    usage = u
                    finishReason = reason
                    recordedMetric = metric
                }
            }
        } catch let engineError as AnvilEngineError {
            await state.releaseInference(metric: nil)
            return responseForEngineError(engineError)
        } catch {
            await state.releaseInference(metric: nil)
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }

        await state.releaseInference(metric: recordedMetric)

        let effectiveFinish = (!toolCalls.isEmpty && finishReason == "stop") ? "tool_calls" : finishReason
        return buildChatCompletionJSONResponse(
            id: completionId,
            created: created,
            modelId: modelId,
            reasoning: reasoning,
            content: content,
            toolCalls: toolCalls,
            finishReason: effectiveFinish,
            usage: usage
        )
    }

    private static func streamChatCompletion(
        completionId: String,
        created: Int,
        modelId: String,
        includeUsage: Bool,
        backend: any InferenceBackend,
        request: GenerationRequest,
        state: ServerState,
        sseWriter: SSEStreamWriter,
        corsHeaders: [(String, String)]
    ) async -> HTTPHandlerResult {
        guard await sseWriter.sendHeaders(statusCode: 200, extraHeaders: corsHeaders) else {
            await state.releaseInference(metric: nil)
            return .streamed
        }

        // Emit initial role delta chunk.
        if let roleChunk = encodeChatChunk(
            id: completionId,
            created: created,
            modelId: modelId,
            delta: ["role": "assistant"],
            finishReason: nil
        ) {
            _ = await sseWriter.sendData(roleChunk)
        }

        var toolCallIndex = 0
        var finalUsage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var finalFinishReason = "stop"
        var recordedMetric: RequestMetric?

        do {
            for try await event in backend.generate(request: request) {
                if await sseWriter.isDisconnected {
                    break
                }
                switch event {
                case .reasoning(let text):
                    if let chunk = encodeChatChunk(
                        id: completionId,
                        created: created,
                        modelId: modelId,
                        delta: ["reasoning_content": text],
                        finishReason: nil
                    ) {
                        _ = await sseWriter.sendData(chunk)
                    }

                case .content(let text):
                    if let chunk = encodeChatChunk(
                        id: completionId,
                        created: created,
                        modelId: modelId,
                        delta: ["content": text],
                        finishReason: nil
                    ) {
                        _ = await sseWriter.sendData(chunk)
                    }

                case .toolCall(let call):
                    let idx = toolCallIndex
                    toolCallIndex += 1
                    if let chunk = encodeToolCallChunk(
                        id: completionId,
                        created: created,
                        modelId: modelId,
                        index: idx,
                        call: call
                    ) {
                        _ = await sseWriter.sendData(chunk)
                    }

                case .completed(let usage, let reason, let metric):
                    finalUsage = usage
                    finalFinishReason = (toolCallIndex > 0 && reason == "stop") ? "tool_calls" : reason
                    recordedMetric = metric
                }
            }
        } catch {
            if let errorChunk = encodeStreamError(message: error.localizedDescription) {
                _ = await sseWriter.sendData(errorChunk)
            }
            await state.releaseInference(metric: recordedMetric)
            _ = await sseWriter.sendData("[DONE]")
            return .streamed
        }

        await state.releaseInference(metric: recordedMetric)

        if !(await sseWriter.isDisconnected) {
            if let finishChunk = encodeChatChunk(
                id: completionId,
                created: created,
                modelId: modelId,
                delta: [:],
                finishReason: finalFinishReason
            ) {
                _ = await sseWriter.sendData(finishChunk)
            }

            if includeUsage, let usageChunk = encodeChatUsageChunk(
                id: completionId,
                created: created,
                modelId: modelId,
                usage: finalUsage
            ) {
                _ = await sseWriter.sendData(usageChunk)
            }

            _ = await sseWriter.sendData("[DONE]")
        }

        return .streamed
    }

    // MARK: - Responses API Execution

    private static func collectResponsesAPI(
        responseId: String,
        createdAt: Int,
        modelId: String,
        backend: any InferenceBackend,
        request: GenerationRequest,
        state: ServerState
    ) async -> HTTPResponse {
        var reasoning = ""
        var content = ""
        var toolCalls: [ParsedToolCall] = []
        var usage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var recordedMetric: RequestMetric?

        do {
            for try await event in backend.generate(request: request) {
                switch event {
                case .reasoning(let delta):
                    reasoning += delta
                case .content(let delta):
                    content += delta
                case .toolCall(let call):
                    toolCalls.append(call)
                case .completed(let u, _, let metric):
                    usage = u
                    recordedMetric = metric
                }
            }
        } catch let engineError as AnvilEngineError {
            await state.releaseInference(metric: nil)
            return responseForEngineError(engineError)
        } catch {
            await state.releaseInference(metric: nil)
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }

        await state.releaseInference(metric: recordedMetric)

        return buildResponsesJSONResponse(
            id: responseId,
            createdAt: createdAt,
            modelId: modelId,
            reasoning: reasoning,
            content: content,
            toolCalls: toolCalls,
            usage: usage
        )
    }

    private static func streamResponsesAPI(
        responseId: String,
        createdAt: Int,
        modelId: String,
        backend: any InferenceBackend,
        request: GenerationRequest,
        state: ServerState,
        sseWriter: SSEStreamWriter,
        corsHeaders: [(String, String)]
    ) async -> HTTPHandlerResult {
        guard await sseWriter.sendHeaders(statusCode: 200, extraHeaders: corsHeaders) else {
            await state.releaseInference(metric: nil)
            return .streamed
        }

        if let createdData = encodeResponsesLifecycleEvent(
            type: "response.created",
            id: responseId,
            createdAt: createdAt,
            modelId: modelId,
            status: "in_progress"
        ) {
            _ = await sseWriter.sendEvent(event: "response.created", data: createdData)
        }
        if let inProgressData = encodeResponsesLifecycleEvent(
            type: "response.in_progress",
            id: responseId,
            createdAt: createdAt,
            modelId: modelId,
            status: "in_progress"
        ) {
            _ = await sseWriter.sendEvent(event: "response.in_progress", data: inProgressData)
        }

        let messageItemId = "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))"
        var messageOpened = false
        var outputIndex = 0
        var reasoning = ""
        var content = ""
        var toolCalls: [ParsedToolCall] = []
        var finalUsage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var recordedMetric: RequestMetric?

        do {
            for try await event in backend.generate(request: request) {
                if await sseWriter.isDisconnected {
                    break
                }
                switch event {
                case .reasoning(let delta):
                    reasoning += delta
                    if let payload = encodeJSONString([
                        "type": "response.reasoning_text.delta",
                        "delta": delta,
                    ]) {
                        _ = await sseWriter.sendEvent(event: "response.reasoning_text.delta", data: payload)
                    }

                case .content(let delta):
                    if !messageOpened {
                        messageOpened = true
                        if let added = encodeJSONString([
                            "type": "response.output_item.added",
                            "output_index": outputIndex,
                            "item": [
                                "id": messageItemId,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            ],
                        ]) {
                            _ = await sseWriter.sendEvent(event: "response.output_item.added", data: added)
                        }
                        if let partAdded = encodeJSONString([
                            "type": "response.content_part.added",
                            "item_id": messageItemId,
                            "output_index": outputIndex,
                            "content_index": 0,
                            "part": ["type": "output_text", "text": ""],
                        ]) {
                            _ = await sseWriter.sendEvent(event: "response.content_part.added", data: partAdded)
                        }
                    }
                    content += delta
                    if let deltaJSON = encodeJSONString([
                        "type": "response.output_text.delta",
                        "item_id": messageItemId,
                        "output_index": outputIndex,
                        "content_index": 0,
                        "delta": delta,
                    ]) {
                        _ = await sseWriter.sendEvent(event: "response.output_text.delta", data: deltaJSON)
                    }

                case .toolCall(let call):
                    if messageOpened {
                        if let textDone = encodeJSONString([
                            "type": "response.output_text.done",
                            "item_id": messageItemId,
                            "output_index": outputIndex,
                            "content_index": 0,
                            "text": content,
                        ]) {
                            _ = await sseWriter.sendEvent(event: "response.output_text.done", data: textDone)
                        }
                        outputIndex += 1
                        messageOpened = false
                    }
                    toolCalls.append(call)
                    let fcItemId = "fc_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))"
                    let callIndex = outputIndex
                    outputIndex += 1
                    if let added = encodeJSONString([
                        "type": "response.output_item.added",
                        "output_index": callIndex,
                        "item": [
                            "id": fcItemId,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": "",
                        ],
                    ]) {
                        _ = await sseWriter.sendEvent(event: "response.output_item.added", data: added)
                    }
                    if let argDelta = encodeJSONString([
                        "type": "response.function_call_arguments.delta",
                        "item_id": fcItemId,
                        "output_index": callIndex,
                        "delta": call.argumentsJSON,
                    ]) {
                        _ = await sseWriter.sendEvent(event: "response.function_call_arguments.delta", data: argDelta)
                    }
                    if let argDone = encodeJSONString([
                        "type": "response.function_call_arguments.done",
                        "item_id": fcItemId,
                        "output_index": callIndex,
                        "arguments": call.argumentsJSON,
                    ]) {
                        _ = await sseWriter.sendEvent(event: "response.function_call_arguments.done", data: argDone)
                    }

                case .completed(let usage, _, let metric):
                    finalUsage = usage
                    recordedMetric = metric
                }
            }
        } catch {
            if let failData = encodeJSONString([
                "type": "error",
                "message": error.localizedDescription,
            ]) {
                _ = await sseWriter.sendEvent(event: "error", data: failData)
            }
            await state.releaseInference(metric: recordedMetric)
            return .streamed
        }

        await state.releaseInference(metric: recordedMetric)

        if !(await sseWriter.isDisconnected) {
            if messageOpened {
                if let textDone = encodeJSONString([
                    "type": "response.output_text.done",
                    "item_id": messageItemId,
                    "output_index": outputIndex,
                    "content_index": 0,
                    "text": content,
                ]) {
                    _ = await sseWriter.sendEvent(event: "response.output_text.done", data: textDone)
                }
            }

            if let completedData = encodeResponsesCompletedEvent(
                id: responseId,
                createdAt: createdAt,
                modelId: modelId,
                reasoning: reasoning,
                content: content,
                toolCalls: toolCalls,
                usage: finalUsage
            ) {
                _ = await sseWriter.sendEvent(event: "response.completed", data: completedData)
            }
        }

        return .streamed
    }

    // MARK: - Synchronous Request Parsers (Swift 6 Sendable Safe)

    private struct ProtocolValidationError: Error {
        let message: String
    }

    private struct ParsedChatCompletionRequest: Sendable {
        let messages: [ChatMessage]
        let toolsJSON: String?
        let maxTokens: Int?
        let temperature: Float?
        let topP: Float?
        let topK: Int?
        let minP: Float?
        let seed: UInt64?
        let reasoningEffort: String?
        let stopSequences: [String]
        let responseFormat: ResponseFormat?
        let stream: Bool
        let includeUsage: Bool
    }

    private struct ParsedResponsesRequest: Sendable {
        let messages: [ChatMessage]
        let toolsJSON: String?
        let maxOutputTokens: Int?
        let temperature: Float?
        let topP: Float?
        let topK: Int?
        let minP: Float?
        let seed: UInt64?
        let reasoningEffort: String?
        let responseFormat: ResponseFormat?
        let stream: Bool
    }

    private static func parseChatCompletionRequest(data: Data) throws -> ParsedChatCompletionRequest {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ProtocolValidationError(message: "Request body must be a JSON object.")
        }

        guard let rawMessages = root["messages"] as? [[String: Any]], !rawMessages.isEmpty else {
            throw ProtocolValidationError(message: "Field 'messages' must be a non-empty array.")
        }

        var messages: [ChatMessage] = []
        messages.reserveCapacity(rawMessages.count)
        for item in rawMessages {
            guard let role = item["role"] as? String, !role.isEmpty else {
                throw ProtocolValidationError(message: "Every message must include a non-empty 'role'.")
            }
            messages.append(parseChatMessage(from: item, role: role))
        }

        var toolsJSON: String?
        if let toolChoice = root["tool_choice"] {
            if let str = toolChoice as? String {
                if str == "none" {
                    toolsJSON = nil
                } else if str != "auto" {
                    throw ProtocolValidationError(message: "Forced tool_choice '\(str)' is not supported; use 'auto' or 'none'.")
                }
            } else if !(toolChoice is NSNull) {
                throw ProtocolValidationError(message: "Forced tool_choice objects are not supported; use 'auto' or 'none'.")
            }
        }

        let toolChoiceNone = (root["tool_choice"] as? String) == "none"
        if !toolChoiceNone, let rawTools = root["tools"], !(rawTools is NSNull) {
            let toolsData = try JSONSerialization.data(withJSONObject: rawTools, options: [.withoutEscapingSlashes])
            toolsJSON = String(decoding: toolsData, as: UTF8.self)
        }

        let maxTokens = intValue(root["max_completion_tokens"]) ?? intValue(root["max_tokens"])
        let temperature = floatValue(root["temperature"])
        let topP = floatValue(root["top_p"])
        let topK = intValue(root["top_k"])
        let minP = floatValue(root["min_p"])
        let seed = uint64Value(root["seed"])
        let reasoningEffort = (root["reasoning_effort"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)

        var stopSequences: [String] = []
        if let stopString = root["stop"] as? String {
            stopSequences = [stopString]
        } else if let stopArray = root["stop"] as? [String] {
            stopSequences = stopArray
        }

        let responseFormat = try parseResponseFormat(root["response_format"], allowFlatJSONSchema: false)

        let stream = (root["stream"] as? Bool) ?? false
        let streamOptions = root["stream_options"] as? [String: Any]
        let includeUsage = (streamOptions?["include_usage"] as? Bool) ?? false

        return ParsedChatCompletionRequest(
            messages: messages,
            toolsJSON: toolsJSON,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP,
            seed: seed,
            reasoningEffort: reasoningEffort,
            stopSequences: stopSequences,
            responseFormat: responseFormat,
            stream: stream,
            includeUsage: includeUsage
        )
    }

    private static func parseResponsesRequest(data: Data) throws -> ParsedResponsesRequest {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ProtocolValidationError(message: "Request body must be a JSON object.")
        }

        var messages: [ChatMessage] = []
        if let instructions = root["instructions"] as? String, !instructions.isEmpty {
            messages.append(ChatMessage(role: "system", content: instructions))
        }

        if let inputString = root["input"] as? String {
            messages.append(ChatMessage(role: "user", content: inputString))
        } else if let inputArray = root["input"] as? [[String: Any]] {
            var pendingReasoning: String?
            func flushPendingReasoning() {
                if let reasoning = pendingReasoning {
                    messages.append(ChatMessage(role: "assistant", content: "", reasoningContent: reasoning))
                    pendingReasoning = nil
                }
            }

            for item in inputArray {
                let itemType = (item["type"] as? String)?.lowercased()
                switch itemType {
                case "reasoning":
                    if let text = extractReasoningItemText(from: item) {
                        pendingReasoning = mergeReasoning(pendingReasoning, text)
                    }

                case "function_call", "custom_tool_call":
                    guard let name = nonEmptyString(item["name"]) else { continue }
                    let callId = nonEmptyString(item["call_id"])
                        ?? nonEmptyString(item["id"])
                        ?? fallbackToolCallID()
                    let argumentsJSON = (itemType == "custom_tool_call")
                        ? serializeCustomToolInput(item["input"])
                        : serializeToolArguments(item["arguments"])
                    let call = ParsedToolCall(id: callId, name: name, argumentsJSON: argumentsJSON)
                    if let last = messages.last, last.role == "assistant",
                       pendingReasoning == nil || last.toolCalls.isEmpty
                    {
                        let mergedReasoning = mergeReasoning(last.reasoningContent, pendingReasoning)
                        pendingReasoning = nil
                        messages[messages.count - 1] = ChatMessage(
                            role: last.role,
                            content: last.content,
                            name: last.name,
                            toolCallId: last.toolCallId,
                            reasoningContent: mergedReasoning,
                            toolCalls: last.toolCalls + [call]
                        )
                    } else {
                        messages.append(
                            ChatMessage(
                                role: "assistant",
                                content: "",
                                reasoningContent: pendingReasoning,
                                toolCalls: [call]
                            )
                        )
                        pendingReasoning = nil
                    }

                case "function_call_output", "custom_tool_call_output":
                    flushPendingReasoning()
                    let callId = item["call_id"] as? String
                    let output = extractToolOutputText(from: item["output"])
                    messages.append(ChatMessage(role: "tool", content: output, toolCallId: callId))

                default:
                    let role = (item["role"] as? String) ?? "user"
                    var message = parseChatMessage(from: item, role: role)
                    if role == "assistant" {
                        if let merged = mergeReasoning(pendingReasoning, message.reasoningContent) {
                            message = ChatMessage(
                                role: message.role,
                                content: message.content,
                                name: message.name,
                                toolCallId: message.toolCallId,
                                reasoningContent: merged,
                                toolCalls: message.toolCalls
                            )
                        }
                        pendingReasoning = nil
                    } else {
                        flushPendingReasoning()
                    }
                    messages.append(message)
                }
            }
            flushPendingReasoning()
        } else if let rawMessages = root["messages"] as? [[String: Any]] {
            for item in rawMessages {
                let role = (item["role"] as? String) ?? "user"
                messages.append(parseChatMessage(from: item, role: role))
            }
        }

        guard !messages.isEmpty else {
            throw ProtocolValidationError(message: "Field 'input' is required.")
        }

        var toolsJSON: String?
        if let rawTools = root["tools"], !(rawTools is NSNull) {
            let toolsData = try JSONSerialization.data(withJSONObject: rawTools, options: [.withoutEscapingSlashes])
            toolsJSON = String(decoding: toolsData, as: UTF8.self)
        }

        var reasoningEffort = (root["reasoning_effort"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        if reasoningEffort == nil, let reasoningDict = root["reasoning"] as? [String: Any] {
            reasoningEffort = (reasoningDict["effort"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let responseFormat: ResponseFormat?
        if let rawText = root["text"], !(rawText is NSNull) {
            guard let textDict = rawText as? [String: Any] else {
                throw ProtocolValidationError(message: "Field 'text' must be a JSON object.")
            }
            responseFormat = try parseResponseFormat(textDict["format"], allowFlatJSONSchema: true)
        } else {
            responseFormat = try parseResponseFormat(root["response_format"], allowFlatJSONSchema: false)
        }

        return ParsedResponsesRequest(
            messages: messages,
            toolsJSON: toolsJSON,
            maxOutputTokens: intValue(root["max_output_tokens"]) ?? intValue(root["max_tokens"]),
            temperature: floatValue(root["temperature"]),
            topP: floatValue(root["top_p"]),
            topK: intValue(root["top_k"]),
            minP: floatValue(root["min_p"]),
            seed: uint64Value(root["seed"]),
            reasoningEffort: reasoningEffort,
            responseFormat: responseFormat,
            stream: (root["stream"] as? Bool) ?? false
        )
    }

    private static func parseResponseFormat(
        _ raw: Any?,
        allowFlatJSONSchema: Bool
    ) throws -> ResponseFormat? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let dict = raw as? [String: Any] else {
            throw ProtocolValidationError(message: "Field 'response_format' must be a JSON object.")
        }
        guard let type = (dict["type"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !type.isEmpty else {
            throw ProtocolValidationError(message: "Field 'response_format.type' must be a non-empty string.")
        }
        switch type {
        case "text":
            return nil
        case "json_object":
            return .jsonObject
        case "json_schema":
            let spec: [String: Any]
            if allowFlatJSONSchema, dict["schema"] != nil {
                spec = dict
            } else if let nested = dict["json_schema"] as? [String: Any] {
                spec = nested
            } else if allowFlatJSONSchema {
                throw ProtocolValidationError(message: "Field 'text.format.schema' must be a JSON object when type is 'json_schema'.")
            } else {
                throw ProtocolValidationError(message: "Field 'response_format.json_schema' must be a JSON object when type is 'json_schema'.")
            }
            guard let schemaObj = spec["schema"] as? [String: Any] else {
                throw ProtocolValidationError(message: "Field 'json_schema.schema' must be a JSON object.")
            }
            let name: String
            if let rawName = spec["name"], !(rawName is NSNull) {
                guard let nameStr = rawName as? String,
                      !nameStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                else {
                    throw ProtocolValidationError(message: "Field 'json_schema.name' must be a non-empty string.")
                }
                name = nameStr.trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                name = "response"
            }
            let description: String?
            if let rawDesc = spec["description"], !(rawDesc is NSNull) {
                guard let descStr = rawDesc as? String else {
                    throw ProtocolValidationError(message: "Field 'json_schema.description' must be a string.")
                }
                description = descStr
            } else {
                description = nil
            }
            let strict: Bool
            if let rawStrict = spec["strict"], !(rawStrict is NSNull) {
                guard let boolNum = rawStrict as? NSNumber, CFGetTypeID(boolNum) == CFBooleanGetTypeID() else {
                    throw ProtocolValidationError(message: "Field 'json_schema.strict' must be a boolean.")
                }
                strict = boolNum.boolValue
            } else {
                strict = false
            }
            guard JSONSerialization.isValidJSONObject(schemaObj),
                  let schemaData = try? JSONSerialization.data(
                      withJSONObject: schemaObj,
                      options: [.sortedKeys, .withoutEscapingSlashes]
                  )
            else {
                throw ProtocolValidationError(message: "Field 'json_schema.schema' could not be serialized as JSON.")
            }
            let schemaJSON = String(decoding: schemaData, as: UTF8.self)
            return .jsonSchema(name: name, description: description, schemaJSON: schemaJSON, strict: strict)
        default:
            throw ProtocolValidationError(message: "Unsupported response_format type '\(type)'. Expected 'text', 'json_object', or 'json_schema'.")
        }
    }

    // MARK: - Synchronous JSON Builders

    private static func buildChatCompletionJSONResponse(
        id: String,
        created: Int,
        modelId: String,
        reasoning: String,
        content: String,
        toolCalls: [ParsedToolCall],
        finishReason: String,
        usage: GenerationUsage
    ) -> HTTPResponse {
        var message: [String: Any] = [
            "role": "assistant",
            "content": (!content.isEmpty || toolCalls.isEmpty) ? content : NSNull(),
        ]
        if !reasoning.isEmpty {
            message["reasoning_content"] = reasoning
        }
        if !toolCalls.isEmpty {
            message["tool_calls"] = toolCalls.map { call -> [String: Any] in
                [
                    "id": call.id,
                    "type": "function",
                    "function": [
                        "name": call.name,
                        "arguments": call.argumentsJSON,
                    ],
                ]
            }
        }

        let payload: [String: Any] = [
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": modelId,
            "choices": [
                [
                    "index": 0,
                    "message": message,
                    "finish_reason": finishReason,
                ],
            ],
            "usage": [
                "prompt_tokens": usage.promptTokens,
                "completion_tokens": usage.completionTokens,
                "total_tokens": usage.totalTokens,
                "prompt_tokens_details": [
                    "cached_tokens": usage.cachedTokens,
                ],
            ],
        ]
        return encodeJSONObject(payload)
    }

    private static func buildResponsesJSONResponse(
        id: String,
        createdAt: Int,
        modelId: String,
        reasoning: String,
        content: String,
        toolCalls: [ParsedToolCall],
        usage: GenerationUsage
    ) -> HTTPResponse {
        let object = buildResponsesObject(
            id: id,
            createdAt: createdAt,
            modelId: modelId,
            status: "completed",
            reasoning: reasoning,
            content: content,
            toolCalls: toolCalls,
            usage: usage
        )
        return encodeJSONObject(object)
    }

    private static func buildResponsesObject(
        id: String,
        createdAt: Int,
        modelId: String,
        status: String,
        reasoning: String,
        content: String,
        toolCalls: [ParsedToolCall],
        usage: GenerationUsage?
    ) -> [String: Any] {
        var outputItems: [[String: Any]] = []
        if !reasoning.isEmpty {
            outputItems.append([
                "id": "rs_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))",
                "type": "reasoning",
                "status": "completed",
                "summary": [
                    ["type": "summary_text", "text": reasoning],
                ],
            ])
        }
        if !content.isEmpty || toolCalls.isEmpty {
            outputItems.append([
                "id": "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    [
                        "type": "output_text",
                        "text": content,
                        "annotations": [],
                    ],
                ],
            ])
        }
        for call in toolCalls {
            outputItems.append([
                "id": "fc_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20))",
                "type": "function_call",
                "status": "completed",
                "call_id": call.id,
                "name": call.name,
                "arguments": call.argumentsJSON,
            ])
        }

        var response: [String: Any] = [
            "id": id,
            "object": "response",
            "created_at": createdAt,
            "status": status,
            "model": modelId,
            "output": outputItems,
            "output_text": content,
        ]
        if let usage {
            response["usage"] = [
                "input_tokens": usage.promptTokens,
                "output_tokens": usage.completionTokens,
                "total_tokens": usage.totalTokens,
                "input_tokens_details": [
                    "cached_tokens": usage.cachedTokens,
                ],
            ]
        }
        return response
    }

    private static func encodeChatChunk(
        id: String,
        created: Int,
        modelId: String,
        delta: [String: Any],
        finishReason: String?
    ) -> String? {
        let choice: [String: Any] = [
            "index": 0,
            "delta": delta,
            "finish_reason": finishReason ?? NSNull(),
        ]
        return encodeJSONString([
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": modelId,
            "choices": [choice],
        ])
    }

    private static func encodeToolCallChunk(
        id: String,
        created: Int,
        modelId: String,
        index: Int,
        call: ParsedToolCall
    ) -> String? {
        let delta: [String: Any] = [
            "tool_calls": [
                [
                    "index": index,
                    "id": call.id,
                    "type": "function",
                    "function": [
                        "name": call.name,
                        "arguments": call.argumentsJSON,
                    ],
                ],
            ],
        ]
        return encodeChatChunk(id: id, created: created, modelId: modelId, delta: delta, finishReason: nil)
    }

    private static func encodeChatUsageChunk(
        id: String,
        created: Int,
        modelId: String,
        usage: GenerationUsage
    ) -> String? {
        encodeJSONString([
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": modelId,
            "choices": [],
            "usage": [
                "prompt_tokens": usage.promptTokens,
                "completion_tokens": usage.completionTokens,
                "total_tokens": usage.totalTokens,
                "prompt_tokens_details": [
                    "cached_tokens": usage.cachedTokens,
                ],
            ],
        ])
    }

    private static func encodeResponsesLifecycleEvent(
        type: String,
        id: String,
        createdAt: Int,
        modelId: String,
        status: String
    ) -> String? {
        encodeJSONString([
            "type": type,
            "response": [
                "id": id,
                "object": "response",
                "created_at": createdAt,
                "status": status,
                "model": modelId,
                "output": [],
            ],
        ])
    }

    private static func encodeResponsesCompletedEvent(
        id: String,
        createdAt: Int,
        modelId: String,
        reasoning: String,
        content: String,
        toolCalls: [ParsedToolCall],
        usage: GenerationUsage
    ) -> String? {
        let responseObj = buildResponsesObject(
            id: id,
            createdAt: createdAt,
            modelId: modelId,
            status: "completed",
            reasoning: reasoning,
            content: content,
            toolCalls: toolCalls,
            usage: usage
        )
        return encodeJSONString([
            "type": "response.completed",
            "response": responseObj,
        ])
    }

    private static func encodeStreamError(message: String) -> String? {
        encodeJSONString([
            "error": [
                "type": "internal_error",
                "message": message,
            ],
        ])
    }

    // MARK: - Shared Helpers

    internal static func responseForEngineError(_ error: AnvilEngineError) -> HTTPResponse {
        switch error {
        case .engineUnloaded:
            return .error(status: 503, type: "model_unloaded", message: error.localizedDescription)
        case .serverBusy:
            return .error(status: 503, type: "server_busy", message: error.localizedDescription)
        case .contextExceeded:
            return .error(status: 400, type: "context_length_exceeded", message: error.localizedDescription)
        case .checkpointNotFound, .invalidManifest, .unsupportedModel, .tokenizationFailed:
            return .error(status: 400, type: "invalid_request_error", message: error.localizedDescription)
        case .cancelled:
            return .error(status: 499, type: "cancelled", message: error.localizedDescription)
        case .metalInitializationFailed, .shaderCompilationFailed, .internalError:
            return .error(status: 500, type: "internal_error", message: error.localizedDescription)
        }
    }

    private static func parseChatMessage(from item: [String: Any], role: String) -> ChatMessage {
        let content = extractMessageText(from: item["content"])
        let name = item["name"] as? String
        let toolCallId = item["tool_call_id"] as? String
        let reasoningContent = extractReasoningContent(from: item)
        let toolCalls = parseToolCalls(from: item["tool_calls"])
        return ChatMessage(
            role: role,
            content: content,
            name: name,
            toolCallId: toolCallId,
            reasoningContent: reasoningContent,
            toolCalls: toolCalls
        )
    }

    private static func nonEmptyString(_ raw: Any?) -> String? {
        guard let str = raw as? String, !str.isEmpty else { return nil }
        return str
    }

    private static func fallbackToolCallID() -> String {
        "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))"
    }

    private static func mergeReasoning(_ first: String?, _ second: String?) -> String? {
        switch (nonEmptyString(first), nonEmptyString(second)) {
        case (nil, nil): return nil
        case let (a?, nil): return a
        case let (nil, b?): return b
        case let (a?, b?): return "\(a)\n\(b)"
        }
    }

    private static func extractReasoningContent(from item: [String: Any]) -> String? {
        for key in ["reasoning_content", "reasoning", "reasoning_text"] {
            if let text = item[key] as? String, !text.isEmpty {
                return text
            }
        }
        return nil
    }

    private static func extractReasoningItemText(from item: [String: Any]) -> String? {
        let summaryText = extractTextParts(from: item["summary"])
        let contentText = extractTextParts(from: item["content"])
        if !summaryText.isEmpty && !contentText.isEmpty {
            return summaryText == contentText ? summaryText : "\(summaryText)\n\(contentText)"
        }
        if !summaryText.isEmpty { return summaryText }
        if !contentText.isEmpty { return contentText }
        if let text = item["text"] as? String, !text.isEmpty { return text }
        return nil
    }

    private static func extractTextParts(from raw: Any?) -> String {
        if let str = raw as? String {
            return str
        }
        if let parts = raw as? [Any] {
            var chunks: [String] = []
            for part in parts {
                if let str = part as? String, !str.isEmpty {
                    chunks.append(str)
                } else if let dict = part as? [String: Any], let text = dict["text"] as? String, !text.isEmpty {
                    chunks.append(text)
                }
            }
            return chunks.joined(separator: "\n")
        }
        return ""
    }

    private static func extractToolOutputText(from raw: Any?) -> String {
        if let str = raw as? String {
            return str
        }
        let partsText = extractMessageText(from: raw)
        if !partsText.isEmpty {
            return partsText
        }
        if let raw, !(raw is NSNull), JSONSerialization.isValidJSONObject(raw),
           let data = try? JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys, .withoutEscapingSlashes])
        {
            return String(decoding: data, as: UTF8.self)
        }
        return ""
    }

    private static func parseToolCalls(from raw: Any?) -> [ParsedToolCall] {
        guard let entries = raw as? [[String: Any]], !entries.isEmpty else { return [] }
        var calls: [ParsedToolCall] = []
        calls.reserveCapacity(entries.count)
        for entry in entries {
            let id = nonEmptyString(entry["id"]) ?? fallbackToolCallID()
            if let custom = entry["custom"] as? [String: Any], let name = nonEmptyString(custom["name"]) {
                let argumentsJSON = serializeCustomToolInput(custom["input"])
                calls.append(ParsedToolCall(id: id, name: name, argumentsJSON: argumentsJSON))
            } else if let fn = entry["function"] as? [String: Any], let name = nonEmptyString(fn["name"]) {
                let argumentsJSON = serializeToolArguments(fn["arguments"])
                calls.append(ParsedToolCall(id: id, name: name, argumentsJSON: argumentsJSON))
            } else if let name = nonEmptyString(entry["name"]) {
                let argumentsJSON = serializeToolArguments(entry["arguments"])
                calls.append(ParsedToolCall(id: id, name: name, argumentsJSON: argumentsJSON))
            }
        }
        return calls
    }

    private static func serializeCustomToolInput(_ raw: Any?) -> String {
        if let str = raw as? String {
            return str
        }
        return serializeToolArguments(raw)
    }

    private static func serializeToolArguments(_ raw: Any?) -> String {
        guard let raw, !(raw is NSNull) else { return "{}" }
        if let str = raw as? String {
            return str.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "{}" : str
        }
        if JSONSerialization.isValidJSONObject(raw),
           let data = try? JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys, .withoutEscapingSlashes])
        {
            return String(decoding: data, as: UTF8.self)
        }
        if let data = try? JSONSerialization.data(
            withJSONObject: raw,
            options: [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]
        ) {
            return String(decoding: data, as: UTF8.self)
        }
        return "{}"
    }

    private static func extractMessageText(from raw: Any?) -> String {
        if let str = raw as? String {
            return str
        }
        if let parts = raw as? [[String: Any]] {
            var chunks: [String] = []
            for part in parts {
                if let text = part["text"] as? String {
                    chunks.append(text)
                }
            }
            return chunks.joined()
        }
        return ""
    }

    private static func intValue(_ raw: Any?) -> Int? {
        if let num = raw as? Int { return num }
        if let num = raw as? NSNumber { return num.intValue }
        return nil
    }

    private static func floatValue(_ raw: Any?) -> Float? {
        if let num = raw as? Float { return num }
        if let num = raw as? Double { return Float(num) }
        if let num = raw as? NSNumber { return num.floatValue }
        return nil
    }

    private static func uint64Value(_ raw: Any?) -> UInt64? {
        if let num = raw as? UInt64 { return num }
        if let num = raw as? Int, num >= 0 { return UInt64(num) }
        if let num = raw as? NSNumber, num.int64Value >= 0 { return UInt64(num.int64Value) }
        return nil
    }

    private static func encodeJSONObject(_ object: [String: Any], status: Int = 200) -> HTTPResponse {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) else {
            return .error(status: 500, type: "internal_error", message: "Failed to serialize JSON response.")
        }
        return .jsonData(status: status, data: data)
    }

    private static func encodeJSONString(_ object: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) else {
            return nil
        }
        return String(decoding: data, as: UTF8.self)
    }
}
