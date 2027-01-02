import AnvilCore
import AnvilEngine
import Foundation

/// Implements the native Anthropic Messages API (`POST /v1/messages`) for streaming and non-streaming requests.
public enum AnthropicProtocol {
    // MARK: - POST /v1/messages

    /// Handles `POST /v1/messages`, supporting `system`, content-block arrays, `tools`, `thinking`, and SSE streaming.
    public static func handleMessages(
        request: HTTPRequest,
        state: ServerState,
        sseWriter: SSEStreamWriter,
        corsHeaders: [(String, String)]
    ) async -> HTTPHandlerResult {
        let parsed: ParsedAnthropicRequest
        do {
            parsed = try parseRequest(data: request.body)
        } catch let error as ValidationError {
            return .response(.error(status: 400, type: "invalid_request_error", message: error.message))
        } catch {
            return .response(.error(status: 400, type: "invalid_request_error", message: "Malformed JSON request body."))
        }

        let acquired: (backend: any InferenceBackend, defaults: InferenceDefaults)
        do {
            acquired = try await state.acquireInference()
        } catch let engineError as AnvilEngineError {
            return .response(OpenAIProtocol.responseForEngineError(engineError))
        } catch {
            return .response(.error(status: 500, type: "api_error", message: error.localizedDescription))
        }

        let genRequest = GenerationRequest(
            messages: parsed.messages,
            rawPrompt: nil,
            toolsJSON: parsed.toolsJSON,
            maxTokens: parsed.maxTokens ?? acquired.defaults.maxTokens,
            temperature: parsed.temperature ?? acquired.defaults.temp,
            topP: parsed.topP ?? acquired.defaults.topP,
            topK: parsed.topK ?? acquired.defaults.topK,
            minP: acquired.defaults.minP,
            seed: acquired.defaults.seed,
            reasoningEffort: parsed.reasoningEffort ?? acquired.defaults.reasoningEffort,
            usePromptCache: acquired.defaults.usePromptCache,
            stopSequences: parsed.stopSequences
        )

        let messageId = "msg_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))"
        let modelId = acquired.backend.modelId

        if parsed.stream {
            return await streamMessages(
                messageId: messageId,
                modelId: modelId,
                backend: acquired.backend,
                request: genRequest,
                state: state,
                sseWriter: sseWriter,
                corsHeaders: corsHeaders
            )
        } else {
            let response = await collectMessages(
                messageId: messageId,
                modelId: modelId,
                backend: acquired.backend,
                request: genRequest,
                state: state
            )
            return .response(response)
        }
    }

    // MARK: - Non-Streaming Execution

    private static func collectMessages(
        messageId: String,
        modelId: String,
        backend: any InferenceBackend,
        request: GenerationRequest,
        state: ServerState
    ) async -> HTTPResponse {
        var thinking = ""
        var text = ""
        var toolCalls: [ParsedToolCall] = []
        var usage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var finishReason = "stop"
        var recordedMetric: RequestMetric?

        do {
            for try await event in backend.generate(request: request) {
                switch event {
                case .reasoning(let delta):
                    thinking += delta
                case .content(let delta):
                    text += delta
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
            return OpenAIProtocol.responseForEngineError(engineError)
        } catch {
            await state.releaseInference(metric: nil)
            return .error(status: 500, type: "api_error", message: error.localizedDescription)
        }

        await state.releaseInference(metric: recordedMetric)

        let stopReason = mapStopReason(finishReason: finishReason, hasToolCalls: !toolCalls.isEmpty)
        return buildMessageJSONResponse(
            id: messageId,
            modelId: modelId,
            thinking: thinking,
            text: text,
            toolCalls: toolCalls,
            stopReason: stopReason,
            usage: usage
        )
    }

    // MARK: - Streaming SSE Execution

    private enum OpenBlockKind {
        case thinking
        case text
    }

    private static func streamMessages(
        messageId: String,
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

        if let startJSON = encodeMessageStart(id: messageId, modelId: modelId) {
            _ = await sseWriter.sendEvent(event: "message_start", data: startJSON)
        }

        var nextBlockIndex = 0
        var openBlock: (index: Int, kind: OpenBlockKind)?
        var emittedToolCalls = false
        var finalUsage = GenerationUsage(promptTokens: 0, cachedTokens: 0, completionTokens: 0)
        var finalFinishReason = "stop"
        var recordedMetric: RequestMetric?

        func closeOpenBlockIfNeeded() async {
            guard let current = openBlock else { return }
            openBlock = nil
            if let stopJSON = encodeContentBlockStop(index: current.index) {
                _ = await sseWriter.sendEvent(event: "content_block_stop", data: stopJSON)
            }
        }

        do {
            for try await event in backend.generate(request: request) {
                if await sseWriter.isDisconnected {
                    break
                }

                switch event {
                case .reasoning(let delta):
                    if openBlock?.kind != .thinking {
                        await closeOpenBlockIfNeeded()
                        let idx = nextBlockIndex
                        nextBlockIndex += 1
                        openBlock = (index: idx, kind: .thinking)
                        if let startBlock = encodeContentBlockStart(
                            index: idx,
                            contentBlock: ["type": "thinking", "thinking": ""]
                        ) {
                            _ = await sseWriter.sendEvent(event: "content_block_start", data: startBlock)
                        }
                    }
                    if let current = openBlock,
                       let deltaJSON = encodeContentBlockDelta(
                           index: current.index,
                           delta: ["type": "thinking_delta", "thinking": delta]
                       )
                    {
                        _ = await sseWriter.sendEvent(event: "content_block_delta", data: deltaJSON)
                    }

                case .content(let delta):
                    if openBlock?.kind != .text {
                        await closeOpenBlockIfNeeded()
                        let idx = nextBlockIndex
                        nextBlockIndex += 1
                        openBlock = (index: idx, kind: .text)
                        if let startBlock = encodeContentBlockStart(
                            index: idx,
                            contentBlock: ["type": "text", "text": ""]
                        ) {
                            _ = await sseWriter.sendEvent(event: "content_block_start", data: startBlock)
                        }
                    }
                    if let current = openBlock,
                       let deltaJSON = encodeContentBlockDelta(
                           index: current.index,
                           delta: ["type": "text_delta", "text": delta]
                       )
                    {
                        _ = await sseWriter.sendEvent(event: "content_block_delta", data: deltaJSON)
                    }

                case .toolCall(let call):
                    await closeOpenBlockIfNeeded()
                    emittedToolCalls = true
                    let idx = nextBlockIndex
                    nextBlockIndex += 1
                    if let startBlock = encodeContentBlockStart(
                        index: idx,
                        contentBlock: [
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": [String: Any](),
                        ]
                    ) {
                        _ = await sseWriter.sendEvent(event: "content_block_start", data: startBlock)
                    }
                    if let deltaJSON = encodeContentBlockDelta(
                        index: idx,
                        delta: ["type": "input_json_delta", "partial_json": call.argumentsJSON]
                    ) {
                        _ = await sseWriter.sendEvent(event: "content_block_delta", data: deltaJSON)
                    }
                    if let stopJSON = encodeContentBlockStop(index: idx) {
                        _ = await sseWriter.sendEvent(event: "content_block_stop", data: stopJSON)
                    }

                case .completed(let usage, let reason, let metric):
                    finalUsage = usage
                    finalFinishReason = reason
                    recordedMetric = metric
                }
            }
        } catch {
            await closeOpenBlockIfNeeded()
            if let errorJSON = encodeJSONString([
                "type": "error",
                "error": [
                    "type": "api_error",
                    "message": error.localizedDescription,
                ],
            ]) {
                _ = await sseWriter.sendEvent(event: "error", data: errorJSON)
            }
            await state.releaseInference(metric: recordedMetric)
            return .streamed
        }

        await closeOpenBlockIfNeeded()
        await state.releaseInference(metric: recordedMetric)

        if !(await sseWriter.isDisconnected) {
            let stopReason = mapStopReason(finishReason: finalFinishReason, hasToolCalls: emittedToolCalls)
            if let deltaJSON = encodeMessageDelta(stopReason: stopReason, usage: finalUsage) {
                _ = await sseWriter.sendEvent(event: "message_delta", data: deltaJSON)
            }
            if let stopJSON = encodeJSONString(["type": "message_stop"]) {
                _ = await sseWriter.sendEvent(event: "message_stop", data: stopJSON)
            }
        }

        return .streamed
    }

    // MARK: - Synchronous Request Parser

    private struct ValidationError: Error {
        let message: String
    }

    private struct ParsedAnthropicRequest: Sendable {
        let messages: [ChatMessage]
        let toolsJSON: String?
        let maxTokens: Int?
        let temperature: Float?
        let topP: Float?
        let topK: Int?
        let reasoningEffort: String?
        let stopSequences: [String]
        let stream: Bool
    }

    private static func parseRequest(data: Data) throws -> ParsedAnthropicRequest {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ValidationError(message: "Request body must be a JSON object.")
        }

        var messages: [ChatMessage] = []

        // Parse optional system prompt (string or array of text blocks).
        if let systemString = root["system"] as? String, !systemString.isEmpty {
            messages.append(ChatMessage(role: "system", content: systemString))
        } else if let systemBlocks = root["system"] as? [[String: Any]] {
            let combined = systemBlocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
            if !combined.isEmpty {
                messages.append(ChatMessage(role: "system", content: combined))
            }
        }

        guard let rawMessages = root["messages"] as? [[String: Any]], !rawMessages.isEmpty else {
            throw ValidationError(message: "Field 'messages' must be a non-empty array.")
        }

        for item in rawMessages {
            guard let role = item["role"] as? String, !role.isEmpty else {
                throw ValidationError(message: "Every Anthropic message requires a non-empty 'role'.")
            }

            if let text = item["content"] as? String {
                messages.append(ChatMessage(role: role, content: text))
            } else if let blocks = item["content"] as? [[String: Any]] {
                var textParts: [String] = []
                var thinkingParts: [String] = []
                var toolCalls: [ParsedToolCall] = []

                func flushPendingMessage() {
                    let reasoningText = thinkingParts.joined(separator: "\n")
                    let reasoning = reasoningText.isEmpty ? nil : reasoningText
                    if !textParts.isEmpty || reasoning != nil || !toolCalls.isEmpty {
                        messages.append(
                            ChatMessage(
                                role: role,
                                content: textParts.joined(separator: "\n"),
                                reasoningContent: reasoning,
                                toolCalls: toolCalls
                            )
                        )
                        textParts.removeAll()
                        thinkingParts.removeAll()
                        toolCalls.removeAll()
                    }
                }

                for block in blocks {
                    let blockType = (block["type"] as? String)?.lowercased() ?? "text"
                    switch blockType {
                    case "thinking":
                        if let thinking = block["thinking"] as? String, !thinking.isEmpty {
                            thinkingParts.append(thinking)
                        }
                    case "text":
                        if let text = block["text"] as? String {
                            textParts.append(text)
                        }
                    case "tool_result":
                        flushPendingMessage()
                        let toolUseId = block["tool_use_id"] as? String
                        let resultText: String
                        if let str = block["content"] as? String {
                            resultText = str
                        } else if let nested = block["content"] as? [[String: Any]] {
                            resultText = nested.compactMap { $0["text"] as? String }.joined(separator: "\n")
                        } else {
                            resultText = ""
                        }
                        messages.append(ChatMessage(role: "tool", content: resultText, toolCallId: toolUseId))
                    case "tool_use":
                        let id = (block["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                            ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))"
                        let name = (block["name"] as? String) ?? "tool"
                        let inputJSON: String
                        if let inputStr = block["input"] as? String {
                            inputJSON = inputStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "{}" : inputStr
                        } else if let inputObj = block["input"], !(inputObj is NSNull),
                                  JSONSerialization.isValidJSONObject(inputObj),
                                  let inputData = try? JSONSerialization.data(
                                      withJSONObject: inputObj,
                                      options: [.sortedKeys, .withoutEscapingSlashes]
                                  )
                        {
                            inputJSON = String(decoding: inputData, as: UTF8.self)
                        } else {
                            inputJSON = "{}"
                        }
                        toolCalls.append(ParsedToolCall(id: id, name: name, argumentsJSON: inputJSON))
                    default:
                        break
                    }
                }
                flushPendingMessage()
            } else {
                messages.append(ChatMessage(role: role, content: ""))
            }
        }

        // Convert Anthropic tools into OpenAI-style function schemas in toolsJSON for the engine.
        var toolsJSON: String?
        if let rawTools = root["tools"] as? [[String: Any]], !rawTools.isEmpty {
            let converted: [[String: Any]] = rawTools.map { tool in
                let name = (tool["name"] as? String) ?? ""
                let description = (tool["description"] as? String) ?? ""
                let parameters = tool["input_schema"] ?? ["type": "object", "properties": [String: Any]()]
                return [
                    "type": "function",
                    "function": [
                        "name": name,
                        "description": description,
                        "parameters": parameters,
                    ],
                ]
            }
            let data = try JSONSerialization.data(withJSONObject: converted, options: [.withoutEscapingSlashes])
            toolsJSON = String(decoding: data, as: UTF8.self)
        }

        // Map Anthropic thinking configuration to reasoning effort.
        var reasoningEffort: String?
        if let thinking = root["thinking"] as? [String: Any] {
            let thinkingType = (thinking["type"] as? String)?.lowercased()
            if thinkingType == "disabled" {
                reasoningEffort = "off"
            } else if thinkingType == "enabled" {
                if let budget = intValue(thinking["budget_tokens"]) {
                    if budget <= 1024 {
                        reasoningEffort = "low"
                    } else if budget <= 4096 {
                        reasoningEffort = "medium"
                    } else {
                        reasoningEffort = "high"
                    }
                } else {
                    reasoningEffort = "medium"
                }
            }
        }

        let stopSequences = (root["stop_sequences"] as? [String]) ?? []

        return ParsedAnthropicRequest(
            messages: messages,
            toolsJSON: toolsJSON,
            maxTokens: intValue(root["max_tokens"]),
            temperature: floatValue(root["temperature"]),
            topP: floatValue(root["top_p"]),
            topK: intValue(root["top_k"]),
            reasoningEffort: reasoningEffort,
            stopSequences: stopSequences,
            stream: (root["stream"] as? Bool) ?? false
        )
    }

    // MARK: - Synchronous JSON Response & Event Builders

    private static func mapStopReason(finishReason: String, hasToolCalls: Bool) -> String {
        if hasToolCalls {
            return "tool_use"
        }
        switch finishReason {
        case "length", "max_tokens":
            return "max_tokens"
        case "tool_calls", "tool_use":
            return "tool_use"
        case "stop_sequence":
            return "stop_sequence"
        default:
            return "end_turn"
        }
    }

    private static func buildMessageJSONResponse(
        id: String,
        modelId: String,
        thinking: String,
        text: String,
        toolCalls: [ParsedToolCall],
        stopReason: String,
        usage: GenerationUsage
    ) -> HTTPResponse {
        var contentBlocks: [[String: Any]] = []
        if !thinking.isEmpty {
            contentBlocks.append([
                "type": "thinking",
                "thinking": thinking,
            ])
        }
        if !text.isEmpty || (thinking.isEmpty && toolCalls.isEmpty) {
            contentBlocks.append([
                "type": "text",
                "text": text,
            ])
        }
        for call in toolCalls {
            let parsedInput: Any
            if let data = call.argumentsJSON.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data)
            {
                parsedInput = obj
            } else {
                parsedInput = [String: Any]()
            }
            contentBlocks.append([
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": parsedInput,
            ])
        }

        let payload: [String: Any] = [
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": modelId,
            "content": contentBlocks,
            "stop_reason": stopReason,
            "stop_sequence": NSNull(),
            "usage": [
                "input_tokens": usage.promptTokens,
                "output_tokens": usage.completionTokens,
                "cache_read_input_tokens": usage.cachedTokens,
            ],
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.withoutEscapingSlashes]) else {
            return .error(status: 500, type: "api_error", message: "Failed to serialize Anthropic message response.")
        }
        return .jsonData(status: 200, data: data)
    }

    private static func encodeMessageStart(id: String, modelId: String) -> String? {
        encodeJSONString([
            "type": "message_start",
            "message": [
                "id": id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": modelId,
                "stop_reason": NSNull(),
                "stop_sequence": NSNull(),
                "usage": [
                    "input_tokens": 0,
                    "output_tokens": 0,
                ],
            ],
        ])
    }

    private static func encodeContentBlockStart(index: Int, contentBlock: [String: Any]) -> String? {
        encodeJSONString([
            "type": "content_block_start",
            "index": index,
            "content_block": contentBlock,
        ])
    }

    private static func encodeContentBlockDelta(index: Int, delta: [String: Any]) -> String? {
        encodeJSONString([
            "type": "content_block_delta",
            "index": index,
            "delta": delta,
        ])
    }

    private static func encodeContentBlockStop(index: Int) -> String? {
        encodeJSONString([
            "type": "content_block_stop",
            "index": index,
        ])
    }

    private static func encodeMessageDelta(stopReason: String, usage: GenerationUsage) -> String? {
        encodeJSONString([
            "type": "message_delta",
            "delta": [
                "stop_reason": stopReason,
                "stop_sequence": NSNull(),
            ],
            "usage": [
                "input_tokens": usage.promptTokens,
                "output_tokens": usage.completionTokens,
                "cache_read_input_tokens": usage.cachedTokens,
            ],
        ])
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

    private static func encodeJSONString(_ object: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) else {
            return nil
        }
        return String(decoding: data, as: UTF8.self)
    }
}
