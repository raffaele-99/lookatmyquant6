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
                subtitle: "/v1/messages",
                iconName: "terminal",
                code: """
                ANTHROPIC_BASE_URL=\(baseURL) \\
                ANTHROPIC_AUTH_TOKEN=lamq6 \\
                ANTHROPIC_API_KEY=lamq6 \\
                claude --model \(modelId)
                """
            ),
            ClientSnippet(
                id: "codex-cli",
                title: "Codex CLI",
                subtitle: "/v1/responses",
                iconName: "chevron.left.forwardslash.chevron.right",
                code: """
                # ~/.codex/config.toml
                model = "\(modelId)"
                model_provider = "lamq6"

                [model_providers.lamq6]
                name = "LookAtMyQuant-6"
                base_url = "\(apiV1)"
                wire_api = "responses"
                """
            ),
            ClientSnippet(
                id: "openai-python",
                title: "OpenAI Python SDK",
                subtitle: "/v1/chat/completions",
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
                """
            ),
            ClientSnippet(
                id: "curl",
                title: "curl",
                subtitle: "/v1/chat/completions",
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
                title: "Browser Chat",
                subtitle: "Web UI",
                iconName: "globe",
                code: "\(baseURL)/"
            ),
        ]
    }
}
