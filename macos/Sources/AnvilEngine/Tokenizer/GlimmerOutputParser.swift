import Foundation

/// Incrementally separates Glimmer recipient headers, reasoning, text and complete ATEM calls.
///
/// Keep one parser per generation. Call `finish()` at the token limit or end of stream.
public struct GlimmerOutputParser: Sendable {
    /// Indicates an end-of-turn token or an explicit stop sequence.
    public private(set) var stopped = false

    /// Indicates that the parser has emitted at least one declared tool call.
    public private(set) var hasToolCalls = false

    private enum Channel { case header, content, reasoning, tool }
    private enum Boundary { case start, message, next, end, think, answer, openTool, closeTool }
    private struct Delimiter {
        let bytes: [UInt8]
        let boundary: Boundary
    }

    private let tokenizer: BPETokenizer
    private let tools: GlimmerTools
    private var delimiters: [UInt8: [Delimiter]] = [:]
    private var pending: [UInt8] = []
    private var channel: Channel = .header
    private var header = ""
    private var toolBody = ""
    private var inCall = false

    /// Builds a parser that accepts calls only for functions in `toolsJSON`.
    public init(
        tokenizer: BPETokenizer,
        toolsJSON: String? = nil,
        stopSequences: [String] = []
    ) throws {
        self.tokenizer = tokenizer
        tools = try GlimmerTools(json: toolsJSON)
        var controls: [(String, Boundary)] = [
            ("<|start|>", .start), ("<|start_header_id|>", .start),
            ("<|message|>", .message), ("<|end_header_id|>", .message),
            ("<|eom|>", .next), ("<|eot|>", .end), ("<|end_of_text|>", .end),
            ("<think>", .think), ("</think>", .answer),
        ]
        if !tools.stringParameters.isEmpty {
            controls.append(("<atem:function_calls>", .openTool))
            controls.append(("</atem:function_calls>", .closeTool))
        }
        for (text, boundary) in stopSequences.map({ ($0, Boundary.end) }) + controls {
            guard let first = text.utf8.first else { continue }
            delimiters[first, default: []].append(Delimiter(bytes: Array(text.utf8), boundary: boundary))
        }
    }

    /// Consumes one token, retaining partial UTF-8 scalars and markers across token boundaries.
    public mutating func push(_ tokenID: Int) throws -> [GenerationEvent] {
        guard !stopped else { return [] }
        pending += try tokenizer.bytes(for: tokenID)
        return drain(final: false)
    }

    /// Flushes any text that could have been a prefix of a stop sequence.
    public mutating func finish() -> [GenerationEvent] {
        guard !stopped else { return [] }
        var events = drain(final: true)
        if !stopped { transition(.end, events: &events) }
        return events
    }

    private mutating func drain(final: Bool) -> [GenerationEvent] {
        var events: [GenerationEvent] = []
        var start = 0
        var cursor = 0
        scan: while cursor < pending.count {
            if let controls = delimiters[pending[cursor]] {
                for control in controls {
                    // Tool parameters contain arbitrary text, including examples of reasoning tags.
                    if inCall, [.think, .answer, .openTool].contains(control.boundary) { continue }
                    if pending[cursor...].starts(with: control.bytes) {
                        if start < cursor { consume(start..<cursor, events: &events) }
                        transition(control.boundary, events: &events)
                        if stopped {
                            pending.removeAll()
                            return events
                        }
                        cursor += control.bytes.count
                        start = cursor
                        continue scan
                    }
                    if !final, control.bytes.starts(with: pending[cursor...]) { break scan }
                }
            }
            cursor += 1
        }
        if !final, cursor == pending.count, cursor > start {
            // A token can end after the first byte of a multi-byte scalar.
            var index = cursor - 1
            while index > start, pending[index] & 0xC0 == 0x80 { index -= 1 }
            let first = pending[index]
            let width = first >= 0xF0 ? 4 : first >= 0xE0 ? 3 : first >= 0xC0 ? 2 : 1
            if cursor - index < width { cursor = index }
        }
        if start < cursor { consume(start..<cursor, events: &events) }
        pending.removeFirst(cursor)
        return events
    }

    private mutating func consume(_ range: Range<Int>, events: inout [GenerationEvent]) {
        let text = String(decoding: pending[range], as: UTF8.self)
        switch channel {
        case .header:
            header += text
            let value = header.trimmingCharacters(in: .whitespacesAndNewlines)
            if value.isEmpty || "assistant to=".hasPrefix(value) || "to=".hasPrefix(value) { return }
            if value.hasPrefix("assistant to=") || value.hasPrefix("to=") { return }
            events.append(.content(header))
            header = ""
            channel = .content
        case .content:
            events.append(.content(text))
        case .reasoning:
            events.append(.reasoning(text))
        case .tool:
            if inCall { toolBody += text }
        }
    }

    private mutating func transition(_ boundary: Boundary, events: inout [GenerationEvent]) {
        let value = header.trimmingCharacters(in: .whitespacesAndNewlines)
        if channel == .header, boundary != .message, !header.isEmpty,
            !value.hasPrefix("to="), !value.hasPrefix("assistant to=")
        {
            events.append(.content(header))
        }
        header = ""
        switch boundary {
        case .end, .start, .next:
            stopped = boundary == .end
            channel = .header
            toolBody = ""
            inCall = false
        case .message:
            let recipient = value.components(separatedBy: "to=").dropFirst().first?
                .split(whereSeparator: \.isWhitespace).first.map(String.init)
            switch recipient {
            case "self": channel = .reasoning
            case "user", "commentary", nil: channel = .content
            default: channel = tools.stringParameters.isEmpty ? .content : .tool
            }
        case .think:
            channel = .reasoning
        case .answer:
            channel = .content
        case .openTool:
            if channel == .reasoning {
                events.append(.reasoning("<atem:function_calls>"))
            } else {
                channel = .tool
                inCall = true
                toolBody = ""
            }
        case .closeTool:
            if channel == .reasoning {
                events.append(.reasoning("</atem:function_calls>"))
            } else if inCall {
                for call in calls(in: toolBody) {
                    hasToolCalls = true
                    events.append(.toolCall(call))
                }
                toolBody = ""
                inCall = false
                channel = .content
            }
        }
    }

    // ATEM permits unescaped text values. XML parsers would reject valid tool arguments.
    private static let invocation = try! NSRegularExpression(
        pattern: #"<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>"#,
        options: .dotMatchesLineSeparators
    )
    private static let parameter = try! NSRegularExpression(
        pattern: #"<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>"#,
        options: .dotMatchesLineSeparators
    )

    private func calls(in body: String) -> [ParsedToolCall] {
        Self.matches(Self.invocation, in: body).compactMap { name, values in
            let function = name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let strings = tools.stringParameters[function] else { return nil }
            var order: [String] = []
            var arguments: [String: Any] = [:]
            for (key, raw) in Self.matches(Self.parameter, in: values) {
                if arguments[key] == nil { order.append(key) }
                if !strings.contains(key),
                    let value = try? JSONSerialization.jsonObject(with: Data(raw.utf8), options: .fragmentsAllowed)
                {
                    arguments[key] = value
                } else {
                    arguments[key] = raw
                }
            }
            guard let encoded = ToolArgumentsJSON.encodeOrderedObject(keys: order, values: arguments) else {
                return nil
            }
            let id = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24)
            return ParsedToolCall(id: "call_" + id, name: function, argumentsJSON: encoded)
        }
    }

    private static func matches(_ expression: NSRegularExpression, in text: String) -> [(String, String)] {
        let source = text as NSString
        return expression.matches(in: text, range: NSRange(location: 0, length: source.length)).map {
            let name = source.substring(with: $0.range(at: 1))
                .replacingOccurrences(of: "&quot;", with: "\"")
                .replacingOccurrences(of: "&#39;", with: "'")
                .replacingOccurrences(of: "&lt;", with: "<")
                .replacingOccurrences(of: "&gt;", with: ">")
                .replacingOccurrences(of: "&amp;", with: "&")
            return (name, source.substring(with: $0.range(at: 2)))
        }
    }
}
