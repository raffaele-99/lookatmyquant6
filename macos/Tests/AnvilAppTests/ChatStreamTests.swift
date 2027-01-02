@testable import AnvilApp
import Foundation
import Testing

@Suite("Chat stream")
struct ChatStreamTests {
    @Test("Chat posts the message list, reasoning effort and streaming usage options")
    func request() throws {
        let baseURL = try #require(URL(string: "http://127.0.0.1:8521"))
        let request = try ChatStream.request(baseURL: baseURL, model: "local", messages: [
            .init(role: "user", content: "One\nTwo"),
            .init(role: "assistant", content: "Three"),
        ], reasoningEffort: "xhigh")
        #expect(request.url?.absoluteString == "http://127.0.0.1:8521/v1/chat/completions")
        #expect(request.httpMethod == "POST")
        #expect(request.value(forHTTPHeaderField: "Accept") == "text/event-stream")
        #expect(request.value(forHTTPHeaderField: "Content-Type") == "application/json")
        #expect(request.value(forHTTPHeaderField: "Cache-Control") == "no-store")
        #expect(!request.httpShouldHandleCookies)

        let data = try #require(request.httpBody)
        let object = try JSONSerialization.jsonObject(with: data)
        let body = try #require(object as? [String: Any])
        #expect(body["model"] as? String == "local")
        #expect(body["reasoning_effort"] as? String == "xhigh")
        #expect(body["stream"] as? Bool == true)
        #expect(body["stream_options"] as? [String: Bool] == ["include_usage": true])
        #expect(body["messages"] as? [[String: String]] == [
            ["role": "user", "content": "One\nTwo"],
            ["role": "assistant", "content": "Three"],
        ])
    }

    @Test("Reasoning and content preserve whitespace and Unicode")
    func delta() throws {
        let reasoning = #"data: {"choices":[{"delta":{"reasoning_content":" think\n"}}]}"#
        let content = #"data:{"choices":[{"delta":{"content":" café"}}]}"#
        #expect(try ChatStream.parse(reasoning) == .update(.init(reasoning: " think\n", content: nil, usage: nil)))
        #expect(try ChatStream.parse(content) == .update(.init(reasoning: nil, content: " café", usage: nil)))
    }

    @Test("The finish delta leaves the stream open for usage and DONE")
    func usageAndDone() throws {
        #expect(try ChatStream.parse(": keepalive") == nil)
        #expect(try ChatStream.parse(#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#) == nil)
        #expect(try ChatStream.parse(#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#) == nil)
        let line = #"data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}}"#
        let usage = ChatStream.Usage(promptTokens: 7, completionTokens: 5, totalTokens: 12)
        #expect(try ChatStream.parse(line) == .update(.init(reasoning: nil, content: nil, usage: usage)))
        #expect(try ChatStream.parse("data: [DONE]\r") == .done)
    }

    @Test("The stream reports server errors and malformed JSON")
    func errors() {
        #expect(throws: ChatStream.Failure(message: "Context exceeded.")) {
            try ChatStream.parse(#"data: {"error":{"type":"internal_error","message":"Context exceeded."}}"#)
        }
        #expect(throws: ChatStream.Failure.self) {
            try ChatStream.parse("data: {")
        }
    }
}
