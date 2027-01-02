import AnvilCore
import Foundation
import Observation

/// One in-memory conversation shared by the window and the app menu.
@MainActor
@Observable
final class ChatSession {
    var draft = ""
    private(set) var availableReasoningEfforts: [String] = []
    private var defaultEffort = "medium"
    private var effortOverride: String?
    var reasoningEffort: String {
        get { effortOverride ?? defaultEffort }
        set {
            if availableReasoningEfforts.contains(newValue) { effortOverride = newValue }
        }
    }

    private(set) var turns: [ChatTurn] = []
    private(set) var id = UUID()
    private(set) var task: Task<Void, Never>? {
        didSet { onStreamingChange?() }
    }
    @ObservationIgnored var onStreamingChange: (() -> Void)?

    var isStreaming: Bool { task != nil }
    var canSend: Bool { !isStreaming && draft.contains { !$0.isWhitespace } }

    /// Follow the live default until the user picks an effort for this chat.
    func updateReasoning(for status: ServerStatus, family: ModelFamily, configuredEffort: String) {
        let supported: [String]
        switch family {
        case .qwen4: supported = ["off", "low", "medium", "high", "xhigh"]
        case .mistral5: supported = ["low", "high", "max"]
        case .glimmer: supported = ["low", "medium", "high", "xhigh"]
        }

        func normalise(_ value: String) -> String {
            let effort = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            switch (family, effort) {
            case (.qwen4, "none"): return "off"
            case (.qwen4, "minimal"): return "low"
            case (.qwen4, "max"): return "xhigh"
            case (.mistral5, "none"), (.mistral5, "minimal"), (.mistral5, "off"): return "low"
            case (.mistral5, "medium"): return "high"
            case (.mistral5, "xhigh"): return "max"
            default: return effort
            }
        }

        let advertised = status.availableReasoningEfforts.map(normalise)
        var options: [String] = []
        for effort in advertised where supported.contains(effort) && !options.contains(effort) {
            options.append(effort)
        }
        // Anvil 0.0.1 advertises off for Glimmer, but its template accepts xhigh instead.
        if options.isEmpty || (family == .glimmer && Set(advertised) == ["off", "low", "medium", "high"]) {
            options = supported
        }
        availableReasoningEfforts = options
        let preferred = normalise(status.reasoningEffort ?? configuredEffort)
        defaultEffort = options.contains(preferred) ? preferred : options[0]
        if let effortOverride, !options.contains(effortOverride) { self.effortOverride = nil }
    }

    func send(baseURL: URL, model: String, session: URLSession = .shared) {
        guard canSend else { return }
        let turn = ChatTurn(prompt: draft.trimmingCharacters(in: .whitespacesAndNewlines))
        draft = ""
        turns.append(turn)
        let messages = requestMessages

        task = Task { [weak self, reasoningEffort] in
            do {
                try Task.checkCancellation()
                let request = try ChatStream.request(
                    baseURL: baseURL, model: model, messages: messages, reasoningEffort: reasoningEffort
                )
                try await ChatStream.read(request, session: session) { update in
                    guard !Task.isCancelled else { return }
                    turn.receive(update)
                }
                guard !Task.isCancelled else { return }
                turn.status = turn.content.isEmpty ? .failed("The model returned no answer.") : .complete
            } catch {
                guard !Task.isCancelled else { return }
                turn.status = .failed(error.localizedDescription)
            }
            self?.task = nil
        }
    }

    func stop() {
        guard let task else { return }
        task.cancel()
        turns.last?.status = .stopped
        self.task = nil
    }

    func clear() {
        stop()
        draft = ""
        effortOverride = nil
        turns.removeAll()
        id = UUID()
    }

    /// Keep reasoning, errors and interrupted exchanges out of the next prompt.
    var requestMessages: [ChatStream.Message] {
        var messages: [ChatStream.Message] = []
        for turn in turns where turn.status == .complete || turn.status == .streaming {
            messages.append(.init(role: "user", content: turn.prompt))
            if turn.status == .complete {
                messages.append(.init(role: "assistant", content: turn.content))
            }
        }
        return messages
    }
}

/// Only the active turn needs a redraw when a token arrives.
@MainActor
@Observable
final class ChatTurn: Identifiable {
    enum Status: Equatable {
        case streaming, complete, stopped, failed(String)
    }

    enum Thinking {
        case unavailable, collapsed, expanded
    }

    let id = UUID()
    let prompt: String
    private(set) var thinking: Thinking = .unavailable
    private(set) var reasoning = ""
    private(set) var content = ""
    private(set) var usage: ChatStream.Usage?
    fileprivate(set) var status: Status = .streaming

    var isWaitingForFirstToken: Bool {
        status == .streaming && thinking == .unavailable && content.isEmpty
    }

    init(prompt: String) {
        self.prompt = prompt
    }

    func receive(_ update: ChatStream.Update) {
        if let delta = update.reasoning, !delta.isEmpty {
            reasoning += delta
            if thinking == .unavailable { thinking = .collapsed }
        }
        if let delta = update.content, !delta.isEmpty { content += delta }
        if let usage = update.usage { self.usage = usage }
    }

    func toggleThinking() {
        switch thinking {
        case .unavailable: break
        case .collapsed: thinking = .expanded
        case .expanded: thinking = .collapsed
        }
    }
}
