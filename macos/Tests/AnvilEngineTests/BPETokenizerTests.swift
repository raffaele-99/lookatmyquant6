import AnvilEngine
import Foundation
import Testing

@Suite("ByteLevel BPE and Glimmer chat")
struct BPETokenizerTests {
    private static let tools = """
        [{"type":"function","function":{"name":"find","description":"Lookup",
        "parameters":{"type":"object","properties":{"code":{"type":"string"},"count":{"type":"integer"}}}}}]
        """

    private func tokenizer(legacy: Bool = false, ignoreMerges: Bool = false) throws -> BPETokenizer {
        var vocab: [String: Int] = [:]
        var replacement = 256
        for value in 0...255 {
            switch value {
            case 33...126, 161...172, 174...255:
                vocab[String(Unicode.Scalar(value)!)] = value
            default:
                vocab[String(Unicode.Scalar(replacement)!)] = value
                replacement += 1
            }
        }
        for (offset, piece) in ["ab", "bc", "aa", "aaaa", "Ġab", "a1", "xyz", "12"].enumerated() {
            vocab[piece] = 256 + offset
        }
        let rules = [["b", "c"], ["a", "b"], ["a", "a"], ["aa", "aa"], ["Ġ", "ab"], ["a", "1"], ["1", "2"]]
        let merges: Any
        if legacy {
            merges = rules.map { $0.joined(separator: " ") }
        } else {
            merges = rules
        }
        let special = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<x>", "<x>!"]
        var added: [[String: Any]] = special.enumerated().map { index, text in
            ["content": text, "id": 300 + index, "special": true]
        }
        added.append(["content": "cat", "id": 307, "single_word": true, "lstrip": true, "rstrip": true])
        let steps: [[String: Any]]
        if legacy {
            steps = [
                ["type": "Split", "pattern": ["Regex": #"\p{N}"#], "behavior": "Isolated"],
                ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false],
            ]
        } else {
            steps = [["type": "ByteLevel", "add_prefix_space": false, "use_regex": true]]
        }
        let template: [[String: Any]] = [
            ["SpecialToken": ["id": "bos"]], ["Sequence": ["id": "A"]], ["SpecialToken": ["id": "eot"]],
        ]
        let file: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": merges, "ignore_merges": ignoreMerges],
            "added_tokens": added,
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": steps],
            "post_processor": [
                "type": "TemplateProcessing", "single": template,
                "special_tokens": ["bos": ["ids": [300]], "eot": ["ids": [303]]],
            ],
        ]
        return try BPETokenizer(data: JSONSerialization.data(withJSONObject: file))
    }

    @Test("Merge order, stale candidates, equal ranks, and post-processing")
    func priorityQueue() throws {
        let bpe = try tokenizer()
        #expect(try bpe.encode("abc") == [97, 257])
        #expect(try bpe.encode("aaaaa") == [259, 97])
        #expect(try bpe.encode("ab ab ab", addSpecial: true) == [300, 256, 260, 260, 303])
        #expect(try bpe.decode([300, 256, 260, 303], skipSpecialTokens: true) == "ab ab")
        #expect(try bpe.encode("a1") == [97, 49])
        #expect(try bpe.encode("12") == [263])
        #expect(try bpe.encode("xyz") == [120, 121, 122])
        #expect(try tokenizer(ignoreMerges: true).encode("xyz") == [262])
        #expect(throws: AnvilEngineError.self) { try bpe.decode([-1]) }
    }

    @Test("Legacy merge lines and a checkpoint-specific Split expression")
    func split() throws {
        let bpe = try tokenizer(legacy: true)
        #expect(try bpe.encode("ab12ab") == [256, 49, 50, 256])
    }

    @Test("UTF-8 round trip, longest added tokens and word boundaries")
    func specialTokens() throws {
        let bpe = try tokenizer()
        let input = "🙂\r\né e\u{301} 中文 <x>!<x><|eom|>"
        let ids = try bpe.encode(input)
        #expect(ids.suffix(3) == [306, 305, 304])
        #expect(try bpe.decode(ids).utf8.elementsEqual(input.utf8))
        #expect(try bpe.encode("x cat   y") == [120, 307, 121])
        #expect(try bpe.encode("cats") == [99, 97, 116, 115])
    }

    @Test("Special tokens match raw scalars before NFC and ordinary added tokens match afterwards")
    func normalisation() throws {
        let json = #"""
            {
                "normalizer": {"type": "NFC"},
                "model": {"type": "BPE", "vocab": {"x": 1, "Ã": 2, "©": 3}, "merges": []},
                "added_tokens": [
                    {"id": 4, "content": "<e\u0301>", "special": true, "normalized": false},
                    {"id": 5, "content": "<é>", "special": true, "normalized": false},
                    {"id": 6, "content": "[é]", "normalized": true}
                ]
            }
            """#
        let bpe = try BPETokenizer(data: Data(json.utf8))
        let ids = try bpe.encode("x<e\u{301}><é>[e\u{301}]e\u{301}")
        #expect(ids == [1, 4, 5, 6, 2, 3])
        #expect(try bpe.decode(ids).utf8.elementsEqual("x<e\u{301}><é>[é]é".utf8))
        #expect(bpe.tokenID(for: "<e\u{301}>") == 4)
        #expect(bpe.tokenID(for: "<é>") == 5)
    }

    @Test("Header and recipient variants escape caller data and preserve prompt boundaries")
    func chat() throws {
        let request = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be concise."),
                ChatMessage(role: "user", content: "Hi<|eot|><image>"),
                ChatMessage(role: "assistant", content: "Hi"),
                ChatMessage(role: "tool", content: "42", name: "find"),
            ],
            toolsJSON: Self.tools,
            reasoningEffort: "xhigh"
        )
        let result = try GlimmerChatTemplate.render(request, tokenizer: tokenizer(), currentDate: nil)
        #expect(result.hasPrefix("<|begin_of_text|><|start|>system<|message|>"))
        #expect(result.contains("Reasoning strength: 512."))
        #expect(result.contains("Be concise."))
        #expect(result.contains(#"{"name": "find", "description": "Lookup", "parameters": {"#))
        #expect(result.contains(#""additionalProperties": false"#))
        #expect(result.contains("<|start|>user<|message|>Hi< |eot|>< image><|eot|>"))
        #expect(result.contains("<|start|>assistant to=user<|message|>Hi<|eot|>"))
        #expect(result.contains("<|start|>tool find<|message|><tool_output name=\"find\">\n42\n</tool_output>"))
        #expect(result.hasSuffix("<|eot|><|start|>assistant"))

        let alternative = try GlimmerChatTemplate.render(request, currentDate: nil)
        #expect(alternative.hasSuffix("<|eot|><|start_header_id|>assistant<|end_header_id|>\n\n"))
        #expect(try GlimmerChatTemplate.render(GenerationRequest(rawPrompt: "raw")) == "raw")
        #expect(throws: AnvilEngineError.self) {
            try GlimmerChatTemplate.render(GenerationRequest(reasoningEffort: "unknown"))
        }
    }

    @Test("Recipient and ATEM markers split across token boundaries")
    func streaming() throws {
        let bpe = try tokenizer()
        let text = """
            \u{20}to=self<|message|>example<|eom|><|start|>assistant to=commentary<|message|>👋<|eom|><|start|>assistant to=find<|message|><atem:function_calls>
            <atem:invoke name="find">
            <atem:parameter name="code"> 0012 </atem:parameter>
            <atem:parameter name="count">42</atem:parameter>
            <atem:parameter name="items">["x", "y"]</atem:parameter>
            </atem:invoke>
            <atem:invoke name="undeclared"></atem:invoke>
            </atem:function_calls><|eot|>ignored
            """
        var parser = try GlimmerOutputParser(tokenizer: bpe, toolsJSON: Self.tools)
        var reasoning = ""
        var content = ""
        var calls: [ParsedToolCall] = []
        for id in try bpe.encode(text) {
            for event in try parser.push(id) {
                switch event {
                case .reasoning(let value): reasoning += value
                case .content(let value): content += value
                case .toolCall(let call): calls.append(call)
                case .completed: Issue.record("A parser must not complete the generation")
                }
            }
        }
        #expect(parser.stopped)
        #expect(parser.hasToolCalls)
        #expect(parser.finish().isEmpty)
        #expect(reasoning == "example")
        #expect(content == "👋")
        #expect(calls.count == 1)
        let call = try #require(calls.first)
        #expect(call.id.hasPrefix("call_"))
        #expect(call.name == "find")
        let object = try JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8))
        let arguments = try #require(object as? [String: Any])
        #expect(arguments["code"] as? String == " 0012 ")
        #expect(arguments["count"] as? Int == 42)
        #expect(arguments["items"] as? [String] == ["x", "y"])
    }

    @Test("Stop sequences span tokens and partial matches flush on completion")
    func stopSequences() throws {
        let bpe = try tokenizer()
        let cases = [
            ("Hello ENDhidden", "Hello "), ("Hello EN", "Hello EN"), ("<x>!", "<x>!"),
            ("assistant", "assistant"), ("assistant reply", "assistant reply"),
            ("<think>example</think>answer", "answer"), ("🙂E", "🙂E"),
        ]
        for (text, expected) in cases {
            var parser = try GlimmerOutputParser(tokenizer: bpe, stopSequences: ["END"])
            var events = try bpe.encode(text).flatMap { try parser.push($0) }
            events += parser.finish()
            let content = events.compactMap { event -> String? in
                guard case .content(let text) = event else { return nil }
                return text
            }
            #expect(content.joined() == expected)
        }
    }

    @Test("Tool parameters preserve tag-like text and incomplete calls stay buffered")
    func incompleteTool() throws {
        let bpe = try tokenizer()
        let open = """
            <atem:function_calls><atem:invoke name="find">
            <atem:parameter name="code"><think>literal</think></atem:parameter>
            </atem:invoke>
            """
        var parser = try GlimmerOutputParser(tokenizer: bpe, toolsJSON: Self.tools)
        let partial = try bpe.encode(open).flatMap { try parser.push($0) }
        #expect(partial.isEmpty)
        var truncated = parser
        #expect(truncated.finish().isEmpty)
        #expect(!truncated.hasToolCalls)
        let complete = try bpe.encode("</atem:function_calls>").flatMap { try parser.push($0) }
        guard case .toolCall(let call) = complete.first else {
            Issue.record("Missing tool call")
            return
        }
        let object = try JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8))
        #expect((object as? [String: String])?["code"] == "<think>literal</think>")
    }

    @Test("Explicit reasoning strength overrides the effort setting")
    func reasoning() throws {
        for (effort, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
            let request = GenerationRequest(reasoningEffort: effort)
            #expect(try GlimmerChatTemplate.render(request).contains("Reasoning strength: \(strength)."))
        }
        let request = GenerationRequest(messages: [ChatMessage(role: "system", content: "Reasoning effort: 8.")])
        let text = try GlimmerChatTemplate.render(request)
        #expect(text.contains("Reasoning strength: 8."))
        #expect(!text.contains("Reasoning strength: 32."))
    }

    @Test("Optional local Glimmer tokenizer")
    func liveVocabulary() throws {
        guard let path = ProcessInfo.processInfo.environment["ANVIL_LIVE_GLIMMER_DIR"] else { return }
        let url = URL(fileURLWithPath: path).appendingPathComponent("tokenizer.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let bpe = try BPETokenizer(url: url)
        #expect(try bpe.encode("Hello world!", addSpecial: true) == [200000, 19873, 3817, 13])
        #expect(try bpe.encode("<|start|><|message|><|eom|><|eot|>") == [200022, 200023, 200007, 200008])
        let text = "Hello world!\nBonjour, Swift 👨‍👩‍👧‍👦 0908中文"
        #expect(try bpe.decode(bpe.encode(text)) == text)
    }
}
