import Foundation

/// Formats a Mistral 5 Nano conversation using the Tekken v15 control IDs.
public enum Mistral5ChatTemplate {
    /// Builds a generation prompt. Raw prompts bypass all conversation formatting.
    ///
    /// For assistant tool history, supply the function name, tool call ID and JSON arguments as message content.
    public static func encode(_ request: GenerationRequest, tokenizer: TekkenTokenizer) throws -> [Int] {
        if let text = request.rawPrompt { return try tokenizer.encode(text) }
        guard let role = request.messages.last?.role, role == "user" || role == "tool" else {
            throw AnvilEngineError.tokenizationFailed("Expected a final user or tool turn")
        }
        let effort = try normalise(request.reasoningEffort)
        let tools = try Mistral5Tools(json: request.toolsJSON)
        var ids = [tokenizer.bos]
        var firstUser = true
        var order = [String: Int]()

        func marker(_ name: String) throws {
            guard let id = tokenizer.special[name] else {
                throw AnvilEngineError.tokenizationFailed("Missing Tekken marker \(name)")
            }
            ids.append(id)
        }

        func wrap(_ tag: String, _ text: String) throws {
            try marker("[\(tag)]")
            ids += try tokenizer.encode(text)
            try marker("[/\(tag)]")
        }

        var remaining = request.messages[...]
        while let role = remaining.first?.role {
            let group = remaining.prefix { $0.role == role }
            remaining = remaining.dropFirst(group.count)
            switch role {
            case "system", "developer":
                for message in group { try wrap("SYSTEM_PROMPT", message.content) }
            case "user":
                if firstUser {
                    if let formatInstruction = request.systemInstructionForResponseFormat {
                        try wrap("SYSTEM_PROMPT", formatInstruction)
                    }
                    if let definitions = tools.definitions { try wrap("AVAILABLE_TOOLS", definitions) }
                    try wrap("MODEL_SETTINGS", #"{"reasoning_effort": "\#(effort)"}"#)
                    firstUser = false
                }
                try wrap("INST", joined(group))
            case "assistant" where !firstUser:
                // V15 excludes reasoning from assistant history.
                let history = try AssistantHistory(group)
                ids += try tokenizer.encode(history.text)
                order.removeAll(keepingCapacity: true)
                for call in history.calls {
                    if let id = call.id { order[id] = order.count }
                    try marker("[TOOL_CALLS]")
                    ids += try tokenizer.encode(call.name)
                    try marker("[ARGS]")
                    ids += try tokenizer.encode(call.arguments)
                }
                ids.append(tokenizer.eos)
            case "tool" where !firstUser:
                func position(_ message: ChatMessage) -> Int {
                    message.toolCallId.flatMap { order[$0] } ?? order.count
                }
                for result in group.sorted(by: { position($0) < position($1) }) {
                    try wrap("TOOL_RESULTS", result.content)
                }
                order.removeAll(keepingCapacity: true)
            default:
                throw AnvilEngineError.tokenizationFailed("Unexpected \(role) turn in Mistral conversation")
            }
        }
        return ids
    }

    /// Renders the prompt with literal control names for inspection.
    public static func render(_ request: GenerationRequest, tokenizer: TekkenTokenizer) throws -> String {
        try tokenizer.decode(encode(request, tokenizer: tokenizer))
    }

    private static func normalise(_ value: String) throws -> String {
        switch value {
        case "none", "minimal", "off", "low": return "low"
        case "medium", "high": return "high"
        case "xhigh", "max": return "max"
        default: throw AnvilEngineError.tokenizationFailed("Invalid Mistral reasoning effort \(value)")
        }
    }

    private static func joined(_ group: ArraySlice<ChatMessage>) -> String {
        group.map(\.content).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    private struct AssistantHistory {
        var text: String
        var calls: [(id: String?, name: String, arguments: String)] = []

        init(_ group: ArraySlice<ChatMessage>) throws {
            var answers = [String]()
            for message in group {
                if !message.toolCalls.isEmpty {
                    if !message.content.isEmpty { answers.append(message.content) }
                    for call in message.toolCalls {
                        let raw = call.argumentsJSON.isEmpty ? "{}" : call.argumentsJSON
                        let arguments = try Mistral5JSON.arguments(raw)
                        let id = call.id.isEmpty ? nil : call.id
                        calls.append((id, call.name, arguments))
                    }
                    continue
                }
                if let name = message.name, !name.isEmpty, let id = message.toolCallId {
                    let raw = message.content.isEmpty ? "{}" : message.content
                    let arguments = try Mistral5JSON.arguments(raw)
                    calls.append((id, name, arguments))
                    continue
                }
                // Anvil's Anthropic adapter wraps previous calls in single-line tool_use elements.
                let prefix = #"<tool_use name=""#
                let suffix = "</tool_use>"
                guard message.content.contains(prefix) else {
                    if !message.content.isEmpty { answers.append(message.content) }
                    continue
                }
                var lines = [Substring]()
                for line in message.content.split(separator: "\n", omittingEmptySubsequences: false) {
                    if line.hasPrefix(prefix), line.hasSuffix(suffix),
                        let separator = line.dropFirst(prefix.count).range(of: #"">"#),
                        separator.lowerBound > line.index(line.startIndex, offsetBy: prefix.count),
                        separator.upperBound <= line.index(line.endIndex, offsetBy: -suffix.count)
                    {
                        let name = line[..<separator.lowerBound].dropFirst(prefix.count)
                        let raw = line[separator.upperBound...].dropLast(suffix.count)
                        calls.append((nil, String(name), try Mistral5JSON.arguments(String(raw))))
                    } else {
                        lines.append(line)
                    }
                }
                let answer = lines.joined(separator: "\n")
                if !answer.isEmpty { answers.append(answer) }
            }
            text = answers.joined(separator: "\n\n")
            while text.last == " " { text.removeLast() }
        }
    }
}

/// V15 fixes the order of function metadata and preserves the order of nested schema fields.
private struct Mistral5Tools {
    private(set) var names: Set<String> = []
    private(set) var definitions: String?

    init(json: String?) throws {
        guard let json, !json.isEmpty else { return }
        let value = try JSONSerialization.jsonObject(with: Data(json.utf8), options: [.fragmentsAllowed])
        if value is NSNull { return }
        guard let tools = value as? [[String: Any]] else {
            throw AnvilEngineError.tokenizationFailed("Expected a list of Mistral function tools")
        }
        guard !tools.isEmpty else { return }
        let entries = Mistral5JSON.elements(Array(json.utf8)[...])
        guard entries.count == tools.count else {
            throw AnvilEngineError.tokenizationFailed("Invalid Mistral function declarations")
        }
        var functions: [String] = []
        for (tool, entry) in zip(tools, entries) {
            let function = tool["function"] as? [String: Any] ?? tool
            guard let name = function["name"] as? String, !name.isEmpty else {
                throw AnvilEngineError.tokenizationFailed("Each tool must declare a function name")
            }
            names.insert(name)
            let description = function["description"] as? String ?? ""
            let object = Mistral5JSON.field("function", in: entry) ?? entry
            let parameters: String
            if function["parameters"] == nil || function["parameters"] is NSNull {
                parameters = "{}"
            } else if function["parameters"] is [String: Any],
                let schema = Mistral5JSON.field("parameters", in: object)
            {
                parameters = Mistral5JSON.format(schema)
            } else {
                throw AnvilEngineError.tokenizationFailed("Invalid parameters for \(name)")
            }
            let label = try Mistral5JSON.quote(name)
            let detail = try Mistral5JSON.quote(description)
            let metadata = #""name": \#(label), "description": \#(detail), "parameters": \#(parameters)"#
            functions.append(#"{"type": "function", "function": {\#(metadata)}}"#)
        }
        definitions = "[" + functions.joined(separator: ", ") + "]"
    }
}

/// Keeps JSON key order and string contents intact while adjusting whitespace outside strings.
private enum Mistral5JSON {
    static func quote(_ text: String) throws -> String {
        let data = try JSONSerialization.data(
            withJSONObject: text, options: [.fragmentsAllowed, .withoutEscapingSlashes]
        )
        return String(decoding: data, as: UTF8.self)
    }

    static func arguments(_ text: String) throws -> String {
        guard (try? JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed])) != nil else {
            return try quote(text)
        }
        return format(Array(text.utf8)[...])
    }

    /// Scans previously validated JSON. Only structural bytes outside strings affect the nesting depth.
    private static func scan(_ input: ArraySlice<UInt8>, visit: (Int, UInt8, Int) -> Void) {
        var quoted = false
        var escaped = false
        var depth = 0
        for index in input.indices {
            let byte = input[index]
            if quoted {
                if escaped {
                    escaped = false
                } else if byte == 92 {
                    escaped = true
                } else if byte == 34 {
                    quoted = false
                }
                continue
            }
            switch byte {
            case 34: quoted = true
            case 91, 123: depth += 1
            case 93, 125: depth -= 1
            default: visit(index, byte, depth)
            }
        }
    }

    static func elements(_ input: ArraySlice<UInt8>) -> [ArraySlice<UInt8>] {
        guard let first = input.firstIndex(where: { $0 > 32 }), let last = input.lastIndex(where: { $0 > 32 }),
            first < last
        else { return [] }
        var start = first + 1
        var result: [ArraySlice<UInt8>] = []
        scan(input) { index, byte, depth in
            if depth == 1, byte == 44 {
                result.append(input[start..<index])
                start = index + 1
            }
        }
        if start < last { result.append(input[start..<last]) }
        return result
    }

    static func field(_ key: String, in input: ArraySlice<UInt8>) -> ArraySlice<UInt8>? {
        for field in elements(input) {
            var colon: Int?
            scan(field) { index, byte, depth in
                if depth == 0, byte == 58 { colon = index }
            }
            if let colon, (try? JSONDecoder().decode(String.self, from: Data(field[..<colon]))) == key {
                return field[(colon + 1)...]
            }
        }
        return nil
    }

    static func format(_ input: ArraySlice<UInt8>, spaced: Bool = true) -> String {
        var output = [UInt8]()
        var start = input.startIndex
        scan(input) { index, byte, _ in
            guard byte <= 32 || byte == 44 || byte == 58 else { return }
            output += input[start..<index]
            if byte > 32 {
                output.append(byte)
                if spaced { output.append(32) }
            }
            start = index + 1
        }
        output += input[start...]
        return String(decoding: output, as: UTF8.self)
    }
}

/// Separates Mistral reasoning, visible text and declared function calls using control IDs.
///
/// Use one parser per generation. Pass the end-of-sequence token to complete the last tool call.
public struct Mistral5OutputParser: Sendable {
    /// Indicates a completed turn or a matched stop sequence.
    public private(set) var stopped = false
    /// Indicates that a complete, declared tool call has been emitted.
    public private(set) var hasToolCalls = false

    private enum Channel { case content, reasoning, toolName, toolArguments }

    private let tokenizer: TekkenTokenizer
    private let functions: Set<String>
    private let callID: Int?
    private let argsID: Int?
    private var stops: [UInt8: [[UInt8]]] = [:]
    private var channel = Channel.content
    private var pending = [UInt8]()
    private var functionName = ""

    /// Accepts calls for functions declared in `toolsJSON` and withholds partial stop sequences.
    public init(
        tokenizer: TekkenTokenizer,
        toolsJSON: String? = nil,
        stopSequences: [String] = []
    ) throws {
        self.tokenizer = tokenizer
        functions = try Mistral5Tools(json: toolsJSON).names
        callID = tokenizer.special["[TOOL_CALLS]"]
        argsID = tokenizer.special["[ARGS]"]
        for text in stopSequences {
            if let first = text.utf8.first { stops[first, default: []].append(Array(text.utf8)) }
        }
    }

    /// Consumes a generated ID. Only special IDs can switch channels.
    public mutating func push(_ token: Int) throws -> [GenerationEvent] {
        guard !stopped else { return [] }
        if token == tokenizer.eos || token == callID {
            let events = channel == .toolArguments ? completeCall() : drain(final: true)
            pending.removeAll(keepingCapacity: true)
            functionName = ""
            if token == tokenizer.eos { stopped = true } else { channel = .toolName }
            return events
        }
        if token == argsID {
            let events = drain(final: true)
            if channel == .toolName {
                functionName = String(decoding: pending, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            } else {
                functionName = ""
            }
            pending.removeAll(keepingCapacity: true)
            channel = .toolArguments
            return events
        }
        if token == tokenizer.begin || token == tokenizer.end {
            guard channel == .content || channel == .reasoning else { return [] }
            let events = drain(final: true)
            channel = token == tokenizer.begin ? .reasoning : .content
            return events
        }
        if (0..<tokenizer.offset).contains(token) { return [] }
        pending += try tokenizer.bytes(for: token)
        return drain(final: false)
    }

    /// Flushes partial UTF-8 and stop prefixes at the token limit. Incomplete calls are discarded.
    public mutating func finish() -> [GenerationEvent] {
        guard !stopped else { return [] }
        let events = drain(final: true)
        pending.removeAll()
        stopped = true
        return events
    }

    private mutating func completeCall() -> [GenerationEvent] {
        guard functions.contains(functionName), let raw = String(bytes: pending, encoding: .utf8) else { return [] }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = trimmed.isEmpty ? "{}" : trimmed
        guard (try? JSONSerialization.jsonObject(with: Data(text.utf8))) is [String: Any] else { return [] }
        let arguments = Mistral5JSON.format(Array(text.utf8)[...], spaced: false)
        let id = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24).lowercased()
        let call = ParsedToolCall(id: "call_" + id, name: functionName, argumentsJSON: arguments)
        hasToolCalls = true
        return [.toolCall(call)]
    }

    private mutating func drain(final: Bool) -> [GenerationEvent] {
        guard channel == .content || channel == .reasoning, !pending.isEmpty else { return [] }
        var count = pending.count
        if !stops.isEmpty {
            scan: for index in pending.indices {
                guard let candidates = stops[pending[index]] else { continue }
                let suffix = pending[index...]
                if candidates.contains(where: { suffix.starts(with: $0) }) {
                    stopped = true
                    count = index
                    break scan
                }
                if !final, candidates.contains(where: { $0.starts(with: suffix) }) {
                    count = index
                    break scan
                }
            }
        }
        if !final, count == pending.count {
            var lead = count - 1
            while lead > 0, pending[lead] & 0xC0 == 0x80 { lead -= 1 }
            let first = pending[lead]
            let width = first >= 0xF0 ? 4 : first >= 0xE0 ? 3 : first >= 0xC0 ? 2 : 1
            if count - lead < width { count = lead }
        }
        let text = String(decoding: pending.prefix(count), as: UTF8.self)
        pending.removeFirst(stopped ? pending.count : count)
        guard !text.isEmpty else { return [] }
        return [channel == .reasoning ? .reasoning(text) : .content(text)]
    }
}
