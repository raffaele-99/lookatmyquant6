import Foundation

public struct ClientSnippet: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    public let subtitle: String
    public let iconName: String
    public let code: String
    public let note: String?

    public init(
        id: String,
        title: String,
        subtitle: String,
        iconName: String,
        code: String,
        note: String? = nil
    ) {
        self.id = id
        self.title = title
        self.subtitle = subtitle
        self.iconName = iconName
        self.code = code
        self.note = note
    }
}

/// Generates ready-to-paste client configuration snippets for the local `lamq6` server.
public enum ClientSnippets {
    public static func all(
        host: String,
        port: Int,
        modelId: String
    ) -> [ClientSnippet] {
        let safeHost = AppConfig.normalizedClientHost(for: host)
        let baseURL = "http://\(safeHost):\(port)"
        let apiV1 = "\(baseURL)/v1"

        return [
            ClientSnippet(
                id: "claude-code",
                title: "Claude Code",
                subtitle: "Anthropic Messages API (/v1/messages)",
                iconName: "terminal",
                code: """
                ANTHROPIC_BASE_URL=\(baseURL) \\
                ANTHROPIC_AUTH_TOKEN=lamq6 \\
                ANTHROPIC_API_KEY=lamq6 \\
                claude --model \(modelId)
                """,
                note: "Run from your project directory. Tool calling and streaming work out of the box."
            ),
            ClientSnippet(
                id: "codex-cli",
                title: "Codex CLI",
                subtitle: "OpenAI Responses API (/v1/responses)",
                iconName: "chevron.left.forwardslash.chevron.right",
                code: """
                # Add to ~/.codex/config.toml
                model = "\(modelId)"
                model_provider = "lamq6"

                [model_providers.lamq6]
                name = "LookAtMyQuant-6"
                base_url = "\(apiV1)"
                wire_api = "responses"
                """,
                note: "Uses the native /v1/responses endpoint with tool-call parsing and reasoning output."
            ),
            ClientSnippet(
                id: "openai-python",
                title: "OpenAI Python SDK",
                subtitle: "Chat Completions API (/v1/chat/completions)",
                iconName: "curlybraces",
                code: """
                from openai import OpenAI

                client = OpenAI(
                    base_url="\(apiV1)",
                    api_key="lamq6",
                )
                resp = client.chat.completions.create(
                    model="\(modelId)",
                    messages=[{"role": "user", "content": "What is 17 times 23?"}],
                )
                print(resp.choices[0].message.content)
                """,
                note: "Compatible with any OpenAI SDK client (Cursor, Continue, Open WebUI, etc.)."
            ),
            ClientSnippet(
                id: "curl",
                title: "curl",
                subtitle: "Quick HTTP health & chat test",
                iconName: "network",
                code: """
                curl \(apiV1)/chat/completions \\
                  -H 'Content-Type: application/json' \\
                  -d '{
                    "model": "\(modelId)",
                    "messages": [{"role": "user", "content": "What is 17 times 23?"}],
                    "reasoning_effort": "low"
                  }'
                """
            ),
            ClientSnippet(
                id: "browser-chat",
                title: "Browser Chat UI",
                subtitle: "Built-in local web chat (when UI is enabled)",
                iconName: "globe",
                code: "\(baseURL)/",
                note: "Conversation history stays in your browser's local session storage."
            ),
        ]
    }
}
