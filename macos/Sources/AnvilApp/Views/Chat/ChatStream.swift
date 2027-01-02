import AnvilCore
import Foundation

enum ChatStream {
    struct Message: Encodable, Sendable {
        let role: String
        let content: String
    }

    struct Usage: Decodable, Equatable, Sendable {
        let promptTokens: Int
        let completionTokens: Int
        let totalTokens: Int
    }

    struct Update: Equatable, Sendable {
        let reasoning: String?
        let content: String?
        let usage: Usage?
    }

    enum Event: Equatable {
        case update(Update)
        case done
    }

    struct Failure: Decodable, LocalizedError, Equatable {
        let message: String
        var errorDescription: String? { message }
    }

    private struct Chunk: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable {
                let reasoningContent: String?
                let content: String?
            }
            let delta: Delta?
        }
        let choices: [Choice]?
        let usage: Usage?
        let error: Failure?
    }

    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }()

    static func request(
        baseURL: URL, model: String, messages: [Message], reasoningEffort: String
    ) throws -> URLRequest {
        struct Body: Encodable {
            let model: String
            let messages: [Message]
            let reasoning_effort: String
            let stream = true
            let stream_options = ["include_usage": true]
        }

        let url = baseURL.appendingPathComponent("v1/chat/completions")
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 300)
        request.httpMethod = "POST"
        request.httpShouldHandleCookies = false
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = try JSONEncoder().encode(
            Body(model: model, messages: messages, reasoning_effort: reasoningEffort)
        )
        return request
    }

    static func parse(_ line: String) throws -> Event? {
        guard line.hasPrefix("data:") else { return nil }
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        if payload == "[DONE]" { return .done }
        guard !payload.isEmpty else { return nil }
        guard let chunk = try? decoder.decode(Chunk.self, from: Data(payload.utf8)) else {
            throw Failure(message: "The server sent an invalid chat response.")
        }
        if let error = chunk.error { throw error }
        let delta = chunk.choices?.first?.delta
        guard delta?.reasoningContent != nil || delta?.content != nil || chunk.usage != nil else { return nil }
        return .update(Update(reasoning: delta?.reasoningContent, content: delta?.content, usage: chunk.usage))
    }

    static func read(
        _ request: URLRequest,
        session: URLSession = .shared,
        receive: @MainActor @Sendable (Update) -> Void
    ) async throws {
        try Task.checkCancellation()
        let (bytes, response) = try await session.bytes(for: request)
        defer { bytes.task.cancel() }
        try await withTaskCancellationHandler {
            guard let http = response as? HTTPURLResponse else { throw ServerClientError.invalidResponse }
            guard (200...299).contains(http.statusCode) else {
                var body = Data()
                for try await byte in bytes.prefix(8192) { body.append(byte) }
                let chunk = try? decoder.decode(Chunk.self, from: body)
                throw ServerClientError.httpError(statusCode: http.statusCode, message: chunk?.error?.message)
            }
            for try await line in bytes.lines {
                try Task.checkCancellation()
                switch try parse(line) {
                case .update(let update): await receive(update)
                case .done: return
                case nil: continue
                }
            }
            try Task.checkCancellation()
            throw Failure(message: "The connection closed before the reply finished.")
        } onCancel: {
            bytes.task.cancel()
        }
    }
}
