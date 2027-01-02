@testable import AnvilApp
import AnvilCore
import Foundation
import Testing

@MainActor
@Suite("In-memory chat")
struct ChatSessionTests {
    private let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ChatFixture.self]
        configuration.timeoutIntervalForResource = 10
        return URLSession(configuration: configuration)
    }()

    private func send(_ chat: ChatSession, to scenario: String = "reply") {
        chat.send(baseURL: URL(string: "http://\(scenario).invalid")!, model: "local", session: session)
    }

    @Test("Chat offers the model's supported efforts even without server options", arguments: [
        (ModelFamily.qwen4, ["off", "low", "medium", "high", "xhigh"], "medium"),
        (.glimmer, ["low", "medium", "high", "xhigh"], "medium"),
        (.mistral5, ["low", "high", "max"], "high"),
    ])
    func reasoningFallback(family: ModelFamily, options: [String], initial: String) {
        let chat = ChatSession()
        chat.updateReasoning(for: ServerStatus(phase: .ready), family: family, configuredEffort: "medium")
        #expect(chat.availableReasoningEfforts == options)
        #expect(chat.reasoningEffort == initial)
    }

    @Test("Glimmer rejects the advertised Off and supports Extra High", arguments: [
        ["off", "low", "medium", "high"],
        ["low", "medium", "high", "off", "low"],
    ])
    func glimmerReasoning(advertised: [String]) {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let state = AnvilAppState(configStore: ConfigurationStore(fileURL: file))
        state.serverStatus = ServerStatus(
            phase: .ready, model: "local", format: "glimmer-lamq-1", reasoningEffort: "off",
            availableReasoningEfforts: advertised
        )
        #expect(state.chat.availableReasoningEfforts == ["low", "medium", "high", "xhigh"])
        #expect(state.chat.reasoningEffort == "low")
        state.chat.reasoningEffort = "xhigh"
        state.chat.reasoningEffort = "off"
        #expect(state.chat.reasoningEffort == "xhigh")
    }

    @Test("Chat follows live defaults and keeps a valid choice across polls without changing settings")
    func reasoningSelection() {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let state = AnvilAppState(configStore: ConfigurationStore(fileURL: file))
        let config = state.configuration
        func poll(_ effort: String, options: [String] = ["low", "high"]) {
            state.serverStatus = ServerStatus(
                phase: .ready, model: "Qwen4", reasoningEffort: effort, availableReasoningEfforts: options
            )
        }
        poll("low")
        #expect(state.chat.availableReasoningEfforts == ["low", "high"])
        #expect(state.chat.reasoningEffort == "low")
        poll("high")
        #expect(state.chat.reasoningEffort == "high")
        state.chat.reasoningEffort = "low"
        poll("high")
        #expect(state.chat.reasoningEffort == "low")
        #expect(state.configuration == config)
        state.chat.clear()
        #expect(state.chat.reasoningEffort == "high")
        state.chat.reasoningEffort = "low"
        poll("off", options: ["off", "high"])
        #expect(state.chat.reasoningEffort == "off")
        state.chat.reasoningEffort = "high"
        state.serverStatus = ServerStatus(
            phase: .ready, model: "Mistral5-Nano", reasoningEffort: "xhigh",
            availableReasoningEfforts: ["low", "high", "max"]
        )
        #expect(state.chat.reasoningEffort == "max")
    }

    @Test("Each request captures the selected reasoning effort at send time")
    func reasoningPerRequest() async {
        defer { session.invalidateAndCancel() }
        let chat = ChatSession()
        chat.updateReasoning(for: ServerStatus(phase: .ready), family: .qwen4, configuredEffort: "medium")
        chat.reasoningEffort = "off"
        chat.draft = "First"
        send(chat, to: "effort")
        chat.reasoningEffort = "xhigh"
        await chat.task?.value
        chat.draft = "Second"
        send(chat, to: "effort")
        await chat.task?.value
        #expect(chat.turns.map(\.content) == ["off", "xhigh"])
        #expect(chat.turns.allSatisfy { $0.thinking == .unavailable })
    }

    @Test("Thinking retains the user's choice as reasoning and answer tokens arrive")
    func toggleThinking() {
        let turn = ChatTurn(prompt: "Question")
        turn.receive(.init(reasoning: "", content: "", usage: nil))
        #expect(turn.isWaitingForFirstToken)
        #expect(turn.thinking == .unavailable)

        turn.receive(.init(reasoning: "First", content: nil, usage: nil))
        #expect(!turn.isWaitingForFirstToken)
        #expect(turn.thinking == .collapsed)
        turn.toggleThinking()
        turn.receive(.init(reasoning: " step\n", content: nil, usage: nil))
        #expect(turn.thinking == .expanded)
        #expect(turn.reasoning == "First step\n")

        turn.toggleThinking()
        turn.receive(.init(reasoning: "Next", content: nil, usage: nil))
        #expect(turn.thinking == .collapsed)
        turn.toggleThinking()
        #expect(turn.reasoning == "First step\nNext")
        #expect(turn.content.isEmpty)
        turn.receive(.init(reasoning: nil, content: "Answer", usage: nil))
        #expect(turn.thinking == .expanded)
        #expect(turn.content == "Answer")
    }

    @Test("Thinking is interactive before the answer and independent across turns")
    func liveThinking() async throws {
        defer { session.invalidateAndCancel() }
        let chat = ChatSession()
        chat.draft = "First"
        send(chat, to: "thinking")
        let task = try #require(chat.task)
        let turn = try #require(chat.turns.first)
        let deadline = ContinuousClock.now + .seconds(3)
        while turn.reasoning.isEmpty && chat.isStreaming && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(turn.status == .streaming)
        #expect(turn.content.isEmpty)
        #expect(!turn.isWaitingForFirstToken)
        turn.toggleThinking()
        #expect(turn.thinking == .expanded)
        #expect(turn.reasoning == "Plan")
        #expect(chat.isStreaming)
        chat.stop()
        await task.value
        #expect(turn.thinking == .expanded)

        chat.draft = "Second"
        send(chat)
        await chat.task?.value
        #expect(chat.turns.last?.thinking == .collapsed)
        #expect(turn.thinking == .expanded)
    }

    @Test("Only one message streams at a time and only the answer enters the next prompt")
    func sendAndReceive() async throws {
        defer { session.invalidateAndCancel() }
        let chat = ChatSession()
        chat.draft = "  \n"
        send(chat)
        #expect(chat.turns.isEmpty)

        chat.draft = "  First\nquestion  "
        send(chat)
        let task = try #require(chat.task)
        #expect(chat.draft.isEmpty)
        chat.draft = "Next"
        #expect(!chat.canSend)
        send(chat)
        #expect(chat.turns.count == 1)
        await task.value

        let turn = try #require(chat.turns.first)
        #expect(turn.status == .complete)
        #expect(turn.reasoning == "Plan")
        #expect(turn.content == "A reply")
        #expect(turn.usage == ChatStream.Usage(promptTokens: 7, completionTokens: 5, totalTokens: 12))
        #expect(chat.canSend)
        send(chat)
        #expect(chat.requestMessages.map(\.role) == ["user", "assistant", "user"])
        #expect(chat.requestMessages.map(\.content) == ["First\nquestion", "A reply", "Next"])
        await chat.task?.value
    }

    @Test("Stop and Clear cancel the live request without disturbing a new send", arguments: [false, true])
    func cancel(clear: Bool) async throws {
        defer { session.invalidateAndCancel() }
        let chat = ChatSession()
        let id = chat.id
        chat.draft = "Question"
        send(chat, to: "open")
        let task = try #require(chat.task)
        let turn = try #require(chat.turns.first)
        let deadline = ContinuousClock.now + .seconds(3)
        while turn.content.isEmpty && chat.isStreaming && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        #expect(turn.status == .streaming)
        #expect(turn.reasoning == "Plan")
        #expect(turn.content == "A")
        let connections = await session.allTasks
        let connection = try #require(connections.first)
        chat.draft = "Draft"
        if clear {
            chat.clear()
            #expect(chat.id != id)
            #expect(chat.turns.isEmpty)
            #expect(chat.draft.isEmpty)
        } else {
            chat.stop()
            #expect(chat.turns.last?.status == .stopped)
            #expect(chat.draft == "Draft")
        }
        #expect(!chat.isStreaming)
        #expect(task.isCancelled)

        chat.draft = "New"
        send(chat, to: "open")
        let replacement = try #require(chat.task)
        await task.value
        #expect(connection.state == .canceling || connection.state == .completed)
        #expect(chat.task == replacement)
        #expect(chat.requestMessages.map(\.content) == ["New"])
        #expect(turn.status == .stopped)
        chat.stop()
        await replacement.value
    }

    @Test("HTTP errors, stream errors and early EOF release the composer", arguments: [
        ("busy", "Server returned HTTP 503: Busy."),
        ("error", "Context exceeded."),
        ("truncated", "The connection closed before the reply finished."),
    ])
    func failure(_ scenario: String, _ message: String) async {
        defer { session.invalidateAndCancel() }
        let chat = ChatSession()
        chat.draft = "Question"
        send(chat, to: scenario)
        await chat.task?.value
        #expect(chat.turns.last?.status == .failed(message))
        #expect(chat.requestMessages.isEmpty)
        chat.draft = "Retry"
        #expect(chat.canSend)
    }

    @Test("Navigation preserves chat and changes to the configured or served model reset it")
    func modelChanges() async throws {
        defer { session.invalidateAndCancel() }
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let state = AnvilAppState(configStore: ConfigurationStore(fileURL: file))
        state.serverStatus = ServerStatus(phase: .ready, modelId: "first")
        state.selectedSection = .chat
        state.chat.draft = "Question"
        send(state.chat, to: "open")
        let task = try #require(state.chat.task)
        state.selectedSection = .models
        state.selectedSection = .chat
        #expect(AnvilMetalHeroCoordinator.isInferenceActive)
        #expect(state.isInferenceActive)
        #expect(state.chat.turns.count == 1)
        state.configuration.model = "next"
        #expect(task.isCancelled)
        #expect(!state.isInferenceActive)
        #expect(!AnvilMetalHeroCoordinator.isInferenceActive)
        #expect(state.chat.turns.isEmpty)
        await task.value

        state.chat.draft = "Another question"
        send(state.chat)
        await state.chat.task?.value
        state.chat.draft = "Draft"
        state.serverStatus = nil
        state.serverStatus = ServerStatus(phase: .ready, modelId: "second")
        #expect(state.chat.turns.isEmpty)
        #expect(state.chat.draft.isEmpty)
    }

    @Test("Stopping chat respects other active requests and a stopped server cancels the stream")
    func serverActivity() throws {
        defer { session.invalidateAndCancel() }
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let state = AnvilAppState(configStore: ConfigurationStore(fileURL: file))
        state.serverStatus = ServerStatus(phase: .ready)
        state.chat.draft = "First"
        send(state.chat, to: "open")
        state.serverStatus = ServerStatus(phase: .ready, busy: true, activeRequests: 1)
        #expect(state.chat.isStreaming)
        state.chat.stop()
        #expect(state.isInferenceActive)
        #expect(AnvilMetalHeroCoordinator.isInferenceActive)

        state.serverStatus = ServerStatus(phase: .ready)
        state.chat.draft = "Second"
        send(state.chat, to: "open")
        let task = try #require(state.chat.task)
        state.serverStatus = nil
        #expect(task.isCancelled)
        #expect(!state.chat.isStreaming)
        #expect(!AnvilMetalHeroCoordinator.isInferenceActive)
    }
}

private final class ChatFixture: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url, let client else { return }
        let busy = url.host == "busy.invalid"
        let response = HTTPURLResponse(
            url: url, statusCode: busy ? 503 : 200, httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": busy ? "application/json" : "text/event-stream"]
        )!
        client.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        func emit(_ line: String) {
            client.urlProtocol(self, didLoad: Data((line + "\n\n").utf8))
        }
        if busy {
            emit(#"{"error":{"message":"Busy."}}"#)
        } else if url.host == "effort.invalid" {
            let effort = postedEffort ?? "missing"
            emit(#"data: {"choices":[{"delta":{"content":"\#(effort)"}}]}"#)
            emit("data: [DONE]")
        } else {
            emit(#"data: {"choices":[{"delta":{"reasoning_content":"Plan"}}]}"#)
            if url.host == "thinking.invalid" { return }
            emit(#"data: {"choices":[{"delta":{"content":"A"}}]}"#)
            switch url.host {
            case "open.invalid": return
            case "truncated.invalid": break
            case "error.invalid": emit(#"data: {"error":{"message":"Context exceeded."}}"#)
            default:
                emit(#"data: {"choices":[{"delta":{"content":" reply"}}]}"#)
                emit(#"data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}}"#)
                emit("data: [DONE]")
            }
        }
        client.urlProtocolDidFinishLoading(self)
    }

    private var postedEffort: String? {
        guard let stream = request.httpBodyStream ?? request.httpBody.map(InputStream.init(data:)) else { return nil }
        stream.open()
        defer { stream.close() }
        let body = try? JSONSerialization.jsonObject(with: stream) as? [String: Any]
        return body?["reasoning_effort"] as? String
    }

    override func stopLoading() {}
}
