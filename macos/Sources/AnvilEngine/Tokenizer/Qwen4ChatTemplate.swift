import Foundation

/// Renders Qwen4 text conversations, including the initial assistant reasoning marker.
public enum Qwen4ChatTemplate {
    /// Raw prompts pass through unchanged. Encode the result without adding special tokens.
    public static func render(_ request: GenerationRequest) throws -> String {
        if let raw = request.rawPrompt { return raw }
        let effort: String
        switch request.reasoningEffort.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "none", "off": effort = "off"
        case "minimal", "low": effort = "low"
        case "medium", "high": effort = "high"
        case "max", "xhigh": effort = "xhigh"
        default: throw AnvilEngineError.tokenizationFailed("Unknown Qwen4 reasoning effort")
        }
        let tools = try Qwen4Tools(request.toolsJSON)
        var prompt = "<|im_start|>system\nReasoning effort is set to \(effort)."
        if !tools.declarations.isEmpty {
            prompt += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query."
            prompt += "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            prompt += tools.declarations.joined(separator: "\n")
            prompt += "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            prompt += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            prompt += "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        }
        if let formatInstruction = request.systemInstructionForResponseFormat {
            prompt += "\n\n" + formatInstruction.replacingOccurrences(of: "<|", with: "< |")
        }
        prompt += "<|im_end|>\n"
        for message in request.messages {
            let role = message.role == "developer" ? "system" : message.role
            var body = message.content.replacingOccurrences(of: "<|", with: "< |")
            switch role {
            case "system", "user": break
            case "assistant":
                body = body.trimmingCharacters(in: .whitespacesAndNewlines)
                if !message.toolCalls.isEmpty {
                    let renderedCalls = message.toolCalls.map(renderToolCall).joined(separator: "\n")
                    body = body.isEmpty ? renderedCalls : "\(body)\n\(renderedCalls)"
                }
                if !body.hasPrefix("<think>") { body = "<think></think>" + body }
            case "tool": body += "\n"
            default: throw AnvilEngineError.tokenizationFailed("Unknown Qwen4 role \(role)")
            }
            prompt += "<|im_start|>\(role)\n\(body)<|im_end|>\n"
        }
        return prompt + "<|im_start|>assistant\n<think>" + (effort == "off" ? "</think>" : "")
    }

    private static func renderToolCall(_ call: ParsedToolCall) -> String {
        let name = call.name.replacingOccurrences(of: "<|", with: "< |")
        var out = "<tool_call>\n<function=\(name)>\n"
        for (key, value) in ToolArgumentsJSON.orderedEntries(from: call.argumentsJSON) {
            let safeKey = key.replacingOccurrences(of: "<|", with: "< |")
            out += "<parameter=\(safeKey)>\n\(renderToolParameterValue(value))\n</parameter>\n"
        }
        out += "</function>\n</tool_call>"
        return out
    }

    private static func renderToolParameterValue(_ value: Any) -> String {
        let raw: String
        if value is NSNull {
            raw = "null"
        } else if let string = value as? String {
            raw = string
        } else if let number = value as? NSNumber {
            raw = ToolArgumentsJSON.isBoolean(number) ? (number.boolValue ? "true" : "false") : String(describing: number)
        } else if (value is [String: Any] || value is [Any]),
            let data = try? JSONSerialization.data(
                withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes]
            )
        {
            raw = String(decoding: data, as: UTF8.self)
        } else {
            raw = String(describing: value)
        }
        return raw.replacingOccurrences(of: "<|", with: "< |")
    }
}

/// Normalises OpenAI function schemas and preserves string parameter types for XML replies.
private struct Qwen4Tools: Sendable {
    private(set) var declarations: [String] = []
    private var strings: [String: Set<String>] = [:]

    init(_ json: String?) throws {
        guard let json, !json.isEmpty else { return }
        guard let entries = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]] else {
            throw AnvilEngineError.tokenizationFailed("Expected a JSON array of tool declarations")
        }
        for entry in entries {
            let function = entry["function"] as? [String: Any] ?? entry
            guard let name = function["name"] as? String, !name.isEmpty, strings[name] == nil else {
                throw AnvilEngineError.tokenizationFailed("Each tool requires a unique function name")
            }
            let parameters = function["parameters"] as? [String: Any]
            let properties = parameters?["properties"] as? [String: [String: Any]] ?? [:]
            strings[name] = Set(properties.compactMap { $1["type"] as? String == "string" ? $0 : nil })
            let declaration: [String: Any] = ["type": "function", "function": function]
            declarations.append(try Self.encode(declaration).replacingOccurrences(of: "<|", with: "\\u003c|"))
        }
    }

    private static func encode(_ object: [String: Any]) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
        return String(decoding: data, as: UTF8.self)
    }

    func parse(_ body: String) -> ParsedToolCall? {
        let name: String
        let arguments: [String: Any]
        if let json = try? JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any] {
            let function = json["function"] as? [String: Any] ?? json
            guard let key = function["name"] as? String else { return nil }
            name = key
            if let raw = function["arguments"] as? String {
                guard let object = try? JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
                else { return nil }
                arguments = object
            } else {
                guard let object = (function["arguments"] ?? [:]) as? [String: Any] else { return nil }
                arguments = object
            }
        } else {
            guard let call = parseXML(body) else { return nil }
            (name, arguments) = call
        }
        guard !name.isEmpty, strings.isEmpty || strings[name] != nil,
            let json = try? Self.encode(arguments)
        else { return nil }
        return ParsedToolCall(id: "call_\(UUID().uuidString)", name: name, argumentsJSON: json)
    }

    private func parseXML(_ body: String) -> (String, [String: Any])? {
        var rest = body.trimmingCharacters(in: .whitespacesAndNewlines)[...]
        func field(_ prefix: String) -> String? {
            guard rest.hasPrefix(prefix), let end = rest.firstIndex(of: ">") else { return nil }
            let value = rest[..<end].dropFirst(prefix.count)
            rest = rest[rest.index(after: end)...].drop(while: \.isWhitespace)
            return value.isEmpty ? nil : String(value)
        }
        guard let name = field("<function=") else { return nil }
        var args: [String: Any] = [:]
        while rest != "</function>" {
            guard let key = field("<parameter="), args[key] == nil, let end = rest.range(of: "</parameter>") else {
                return nil
            }
            let value = rest[..<end.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            if strings[name]?.contains(key) != true,
                let parsed = try? JSONSerialization.jsonObject(with: Data(value.utf8), options: .fragmentsAllowed)
            {
                args[key] = parsed
            } else {
                args[key] = value
            }
            rest = rest[end.upperBound...].drop(while: \.isWhitespace)
        }
        return (name, args)
    }
}

/// Separates reasoning, text and complete JSON or Qwen4 XML function calls across token boundaries.
public struct Qwen4OutputParser: Sendable {
    private enum Marker: Sendable { case think, answer, call, endCall, stop }
    private let tokenizer: BPETokenizer
    private let tools: Qwen4Tools
    private var markers: [UInt8: [([UInt8], Marker)]] = [:]
    private var pending: [UInt8] = []
    private var reasoning: Bool
    private var call: [UInt8]?

    /// Indicates that the stream reached an end marker or a user stop sequence.
    public private(set) var stopped = false
    /// Indicates that the parser emitted at least one complete invocation.
    public private(set) var hasToolCalls = false

    /// Set `startsInReasoning` when the prompt already ends with an open thinking tag.
    public init(
        tokenizer: BPETokenizer, toolsJSON: String? = nil, stopSequences: [String] = [],
        startsInReasoning: Bool = false
    ) throws {
        self.tokenizer = tokenizer
        tools = try Qwen4Tools(toolsJSON)
        reasoning = startsInReasoning
        let controls: [(String, Marker)] = [
            ("<think>", .think), ("</think>", .answer), ("<tool_call>", .call),
            ("</tool_call>", .endCall), ("<|im_end|>", .stop), ("<|endoftext|>", .stop),
        ]
        for (text, marker) in stopSequences.map({ ($0, Marker.stop) }) + controls {
            if let first = text.utf8.first { markers[first, default: []].append((Array(text.utf8), marker)) }
        }
    }

    /// Decodes one token while retaining any incomplete UTF-8 scalar or control sequence.
    public mutating func push(_ tokenID: Int) throws -> [GenerationEvent] {
        guard !stopped else { return [] }
        return push(bytes: try tokenizer.bytes(for: tokenID))
    }

    mutating func push(bytes: [UInt8]) -> [GenerationEvent] {
        guard !stopped else { return [] }
        pending.append(contentsOf: bytes)
        return drain(final: false)
    }

    /// Flushes a partial stop sequence or an incomplete call as ordinary text.
    public mutating func finish() -> [GenerationEvent] {
        guard !stopped else { return [] }
        var events = drain(final: true)
        if let call {
            events.append(.content("<tool_call>" + String(decoding: call, as: UTF8.self)))
            self.call = nil
        }
        stopped = true
        return events
    }

    private mutating func drain(final: Bool) -> [GenerationEvent] {
        var events: [GenerationEvent] = []
        var start = 0
        var cursor = 0
        scan: while cursor < pending.count {
            if let candidates = markers[pending[cursor]] {
                var partial = false
                for (bytes, marker) in candidates {
                    if marker == .endCall && call == nil { continue }
                    if marker == .call && reasoning { continue }
                    if call != nil && marker != .endCall && marker != .stop { continue }
                    guard pending[cursor...].starts(with: bytes) else {
                        if !final && bytes.starts(with: pending[cursor...]) { partial = true }
                        continue
                    }
                    consume(start..<cursor, events: &events)
                    switch marker {
                    case .think: reasoning = true
                    case .answer: reasoning = false
                    case .call: call = []
                    case .endCall:
                        let body = String(decoding: call ?? [], as: UTF8.self)
                        if let invocation = tools.parse(body) {
                            events.append(.toolCall(invocation))
                            hasToolCalls = true
                        } else {
                            events.append(.content("<tool_call>\(body)</tool_call>"))
                        }
                        call = nil
                    case .stop:
                        stopped = true
                        pending.removeAll()
                        call = nil
                        return events
                    }
                    cursor += bytes.count
                    start = cursor
                    continue scan
                }
                if partial { break }
            }
            cursor += 1
        }
        if !final && cursor == pending.count && start < cursor {
            var lead = cursor - 1
            while lead > start && pending[lead] & 0xc0 == 0x80 { lead -= 1 }
            let first = pending[lead]
            let width = first >= 0xf0 ? 4 : first >= 0xe0 ? 3 : first >= 0xc0 ? 2 : 1
            if cursor - lead < width { cursor = lead }
        }
        consume(start..<cursor, events: &events)
        pending.removeFirst(cursor)
        return events
    }

    private mutating func consume(_ range: Range<Int>, events: inout [GenerationEvent]) {
        guard !range.isEmpty else { return }
        if call != nil {
            call?.append(contentsOf: pending[range])
        } else {
            let text = String(decoding: pending[range], as: UTF8.self)
            events.append(reasoning ? .reasoning(text) : .content(text))
        }
    }
}
