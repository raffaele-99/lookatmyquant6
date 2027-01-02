import Foundation

/// Formats text conversations for Muse Glimmer 1.5.
///
/// Checkpoints with `<|message|>` use recipient headers. Older vocabularies use header id delimiters.
public enum GlimmerChatTemplate {
    /// Renders a complete prompt, including the beginning-of-text token and generation header.
    ///
    /// Pass `addSpecial: false` when encoding the result.
    public static func render(
        _ request: GenerationRequest,
        tokenizer: BPETokenizer? = nil,
        currentDate: Date? = Date()
    ) throws -> String {
        if let raw = request.rawPrompt { return raw }
        let strengths = ["low": 8, "medium": 32, "high": 256, "xhigh": 512]
        guard let strength = strengths[request.reasoningEffort] else {
            throw AnvilEngineError.tokenizationFailed("Expected low, medium, high or xhigh reasoning effort")
        }
        let recipients = tokenizer?.tokenID(for: "<|message|>") != nil
        func header(_ role: String) -> String {
            recipients
                ? "<|start|>\(role)<|message|>"
                : "<|start_header_id|>\(role)<|end_header_id|>\n\n"
        }
        var messages = request.messages[...]
        var instructions = ""
        if let message = messages.first, ["system", "developer"].contains(message.role) {
            instructions = escape(message.content)
                .replacingOccurrences(of: "Reasoning effort", with: "Reasoning strength")
                .replacingOccurrences(of: "Reasoning Effort", with: "Reasoning Strength")
                .replacingOccurrences(of: "reasoning effort", with: "reasoning strength")
                .replacingOccurrences(of: "REASONING EFFORT", with: "REASONING STRENGTH")
            messages.removeFirst()
        }
        let tools = try GlimmerTools(json: request.toolsJSON)
        var system = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
        ]
        if let currentDate {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyy-MM-dd"
            system.append("Current date: \(formatter.string(from: currentDate)).")
        }
        if !instructions.isEmpty { system.append(instructions) }
        if !tools.functions.isEmpty || !tools.metadata.isEmpty {
            system.append(tools.declarations)
        }
        switch request.responseFormat {
        case let .jsonSchema(_, _, schemaJSON, _):
            let formattedSchema: String
            if let data = schemaJSON.data(using: .utf8),
                let object = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]),
                let json = try? GlimmerTools.json(object)
            {
                formattedSchema = json
            } else {
                formattedSchema = escape(schemaJSON)
            }
            system.append(
                "In your final response to the user's latest message the output must adhere to the following json schema: \(formattedSchema)"
            )
        case .jsonObject:
            if let formatInstruction = request.systemInstructionForResponseFormat {
                system.append(escape(formatInstruction))
            }
        case nil:
            break
        }
        if !instructions.lowercased().contains("reasoning strength:") {
            system.append("Reasoning strength: \(strength).")
        }
        if recipients { system.append(tools.validRecipients) }

        var callNames: [String: String] = [:]
        for msg in request.messages {
            for call in msg.toolCalls where !call.id.isEmpty && !call.name.isEmpty {
                callNames[call.id] = call.name
            }
        }

        let rest = Array(messages)
        var result = "<|begin_of_text|>" + header("system") + system.joined(separator: "\n\n") + "<|eot|>"
        for (index, message) in rest.enumerated() {
            let nextRole = (index + 1 < rest.count) ? rest[index + 1].role : nil
            let endToken = (nextRole == message.role) ? "<|eom|>" : "<|eot|>"
            let body = escape(message.content)
            switch message.role {
            case "user", "system", "developer":
                result += header(message.role) + body + "<|eot|>"
            case "assistant":
                let reasoning = nonEmpty(message.reasoningContent)
                if recipients {
                    if let reasoning {
                        result += "<|start|>assistant to=self<|message|>\(escape(reasoning))<|eom|>"
                    }
                    if !message.toolCalls.isEmpty {
                        if !body.isEmpty {
                            result += "<|start|>assistant to=commentary<|message|>\(body)<|eom|>"
                        }
                        for (tcIndex, call) in message.toolCalls.enumerated() {
                            let tail = (tcIndex == message.toolCalls.count - 1) ? endToken : "<|eom|>"
                            result += "<|start|>assistant to=\(escapeHeader(call.name))<|message|>\(try renderAtem(call))\(tail)"
                        }
                    } else if !body.isEmpty || reasoning == nil {
                        result += "<|start|>assistant to=user<|message|>\(body)<|eot|>"
                    }
                } else {
                    var text = ""
                    if let reasoning {
                        text += "<think>\(escape(reasoning))</think>"
                    }
                    text += body
                    for call in message.toolCalls {
                        if !text.isEmpty { text += "\n" }
                        text += try renderAtem(call)
                    }
                    result += header("assistant") + text + "<|eot|>"
                }
            case "tool":
                let name = nonEmpty(message.name)
                    ?? message.toolCallId.flatMap { callNames[$0] }
                    ?? nonEmpty(message.toolCallId)
                guard let name else {
                    throw AnvilEngineError.tokenizationFailed("Tool response requires a name or tool call id")
                }
                result += header("tool " + escapeHeader(name))
                result += "<tool_output name=\"\(attribute(name))\">\n\(body)\n</tool_output><|eot|>"
            default:
                throw AnvilEngineError.tokenizationFailed("Unsupported chat role \(message.role)")
            }
        }
        return result + (recipients ? "<|start|>assistant" : header("assistant"))
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let value, !value.isEmpty else { return nil }
        return value
    }

    private static func renderAtem(_ call: ParsedToolCall) throws -> String {
        var out = "<atem:function_calls>\n<atem:invoke name=\"\(attribute(call.name))\">\n"
        for (key, value) in ToolArgumentsJSON.orderedEntries(from: call.argumentsJSON) {
            out += "<atem:parameter name=\"\(attribute(key))\">\(try renderAtemValue(value))</atem:parameter>\n"
        }
        out += "</atem:invoke>\n</atem:function_calls>"
        return out
    }

    private static func renderAtemValue(_ value: Any) throws -> String {
        if value is NSNull {
            return "null"
        }
        if let string = value as? String {
            return escape(string)
        }
        if let number = value as? NSNumber {
            if ToolArgumentsJSON.isBoolean(number) {
                return number.boolValue ? "true" : "false"
            }
            return escape(String(describing: number))
        }
        if value is [String: Any] || value is [Any] {
            return try GlimmerTools.json(value)
        }
        return escape(String(describing: value))
    }

    fileprivate static func escape(_ value: String) -> String {
        value.replacingOccurrences(of: "<|", with: "< |")
            .replacingOccurrences(of: "<image>", with: "< image>")
            .replacingOccurrences(of: "<video>", with: "< video>")
    }

    fileprivate static func escapeHeader(_ value: String) -> String {
        escape(value).replacingOccurrences(of: "\r", with: " ").replacingOccurrences(of: "\n", with: " ")
    }

    private static func attribute(_ value: String) -> String {
        escapeHeader(value).replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#39;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }
}

/// Tool headers and string parameter types share the same parsed declarations.
struct GlimmerTools: Sendable {
    private(set) var functions: [String] = []
    private(set) var metadata: [String] = []
    private(set) var stringParameters: [String: Set<String>] = [:]
    private var recipients = Set<String>()

    init(json: String?) throws {
        guard let json, !json.isEmpty else { return }
        let data = try JSONSerialization.jsonObject(with: Data(json.utf8), options: [.fragmentsAllowed])
        if data is NSNull { return }
        guard let tools = data as? [[String: Any]] else {
            throw AnvilEngineError.tokenizationFailed("Expected an array of function tools")
        }
        var hasLooseFunction = false
        for tool in tools {
            if tool["type"] as? String == "namespace" {
                let name = try Self.name(tool)
                let deferred = tool["defer_loading"] as? Bool == true
                var description = tool["description"] as? String ?? ""
                if deferred {
                    if !description.isEmpty { description += " " }
                    description += "[deferred: use tool_search to discover functions]"
                }
                let flag = deferred ? ", \"has_deferred_functions\": true" : ""
                metadata.append(try Self.metadataLine(name, description) + flag + "}")
                recipients.insert(name + ".*")
                let members = (tool["tools"] as? [[String: Any]] ?? []).map { $0["function"] as? [String: Any] ?? $0 }
                let mixed = members.contains { $0["defer_loading"] as? Bool != false }
                for member in members where !deferred || (mixed && member["defer_loading"] as? Bool == false) {
                    try append(member, name: name + "." + Self.name(member))
                }
            } else {
                let function = tool["function"] as? [String: Any] ?? tool
                let name = try Self.name(function)
                if !hasLooseFunction {
                    metadata.append(#"{"name": "", "description": ""}"#)
                    recipients.insert("[func_name] (e.g., \(name))")
                    hasLooseFunction = true
                }
                try append(function, name: name)
            }
        }
    }

    private static func name(_ function: [String: Any]) throws -> String {
        guard let name = function["name"] as? String, !name.isEmpty else {
            throw AnvilEngineError.tokenizationFailed("A tool declaration requires a name")
        }
        return name
    }

    private static func metadataLine(_ name: String, _ description: String) throws -> String {
        try "{\"name\": \(json(name)), \"description\": \(json(description))"
    }

    private mutating func append(_ function: [String: Any], name: String) throws {
        let description = function["description"] as? String ?? ""
        let parameters = function["parameters"] as? [String: Any] ?? [:]
        let properties = parameters["properties"] as? [String: [String: Any]] ?? [:]
        stringParameters[name] = Set(
            properties.compactMap { key, value in
                (value["type"] as? String) == "string" ? key : nil
            })

        let line: String
        if function["defer_loading"] as? Bool == true {
            let text = description + " [deferred: use tool_search to load full schema]"
            line = try Self.metadataLine(name, text) + ", \"defer_loading\": true}"
        } else {
            var schema: String
            if parameters.isEmpty {
                schema = #"{"type": "object", "properties": {}, "additionalProperties": false}"#
            } else {
                schema = try Self.json(parameters)
                if parameters["additionalProperties"] == nil {
                    schema = schema.dropLast() + ", \"additionalProperties\": false}"
                }
            }
            line = try Self.metadataLine(name, description) + ", \"parameters\": \(schema)}"
        }
        functions.append(line)
    }

    /// Match the training renderer's JSON spacing without changing punctuation in string values.
    fileprivate static func json(_ value: Any) throws -> String {
        let data = try JSONSerialization.data(
            withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]
        )
        var result: [UInt8] = []
        var quoted = false
        var escaped = false
        for byte in data {
            result.append(byte)
            if escaped {
                escaped = false
            } else if byte == 92 {
                escaped = true
            } else if byte == 34 {
                quoted.toggle()
            } else if !quoted, byte == 44 || byte == 58 {
                result.append(32)
            }
        }
        return GlimmerChatTemplate.escape(String(decoding: result, as: UTF8.self))
    }

    var validRecipients: String {
        let names = ["self", "commentary"] + recipients.sorted() + ["user"]
        let list = names.map { "\"\(GlimmerChatTemplate.escapeHeader($0))\"" }.joined(separator: ", ")
        let tool = recipients.isEmpty ? "" : "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
        return """
            Use the appropriate recipient for each message:

            - "self": private reasoning and tool planning.
            - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
            \(tool)- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

            # Valid recipients: \(list).
            """
    }

    // These literals form part of the checkpoint's training template.
    var declarations: String {
        """
        In this environment you have access to a set of tools you can use to answer the user's question.

        You can invoke a function by writing a "<atem:function_calls>" block like the following:
        <atem:function_calls>
        <atem:invoke name="$FUNCTION_NAME">
        <atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
        ...
        </atem:invoke>
        </atem:function_calls>

        String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
        Here are the functions available in JSONSchema format:
        // Tool metadata
        \(metadata.joined(separator: "\n"))
        // Function schemas
        \(functions.joined(separator: "\n"))

        Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
        (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

        to=example_tool_name_1.example_function_name_1

        <atem:function_calls>
        <atem:invoke name="example_tool_name_1.example_function_name_1">
        <atem:parameter name="example_parameter_1">value_1</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

        to=example_tool_name_2.example_function_name_2

        <atem:function_calls>
        <atem:invoke name="example_tool_name_2.example_function_name_2">
        <atem:parameter name="example_parameter_2">This is the value for the second parameter
        that can span
        "multiple" lines
        </atem:parameter>
        <atem:parameter name="example_parameter_3">value_3</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

        Tool Use Constraints:
        You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.
        """
    }
}
