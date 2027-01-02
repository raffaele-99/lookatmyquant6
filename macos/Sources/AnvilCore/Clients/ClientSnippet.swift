import Foundation

/// Ready-to-copy client integration snippet for connecting external tools to Anvil.
public struct ClientSnippet: Identifiable, Equatable, Sendable {
    /// Stable snippet identifier (for example, `"claude-code"` or `"cursor"`).
    public let id: String

    /// Client display title.
    public let title: String

    /// Target HTTP API endpoint path.
    public let subtitle: String

    /// SF Symbols icon name for UI lists.
    public let iconName: String

    /// Copyable configuration or code block.
    public let code: String

    /// Optional explanatory note shown beneath the code block.
    public let note: String?

    /// Creates a client integration snippet.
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

/// Generates ready-to-paste client snippets for the local `anvil` inference server.
public enum ClientSnippets {
    /// Default path to the bundled Pi provider extension inside `Anvil.app`.
    public static let defaultPiExtensionPath = "/Applications/Anvil.app/Contents/Resources/pi-anvil.mjs"

    /// Builds integration snippets for Pi, Claude Code, Codex CLI, Cursor, OpenAI Python SDK, Anthropic Python SDK, and curl.
    public static func all(
        host: String,
        port: Int,
        modelId: String,
        contextLength: Int = AnvilConfiguration.defaultContext,
        piExtensionPath: String? = nil
    ) -> [ClientSnippet] {
        let safeHost = AnvilConfiguration.normalizedClientHost(for: host)
        let baseURL = "http://\(safeHost):\(port)"
        let apiV1 = "\(baseURL)/v1"
        let resolvedPiExt = (piExtensionPath?.isEmpty == false) ? piExtensionPath! : defaultPiExtensionPath
        let quotedPiExt = shellQuoteIfNeeded(resolvedPiExt)

        return [
            ClientSnippet(
                id: "pi",
                title: "Pi",
                subtitle: "/v1/chat/completions",
                iconName: "command",
                code: """
                ANVIL_BASE_URL=\(apiV1) \\
                ANVIL_MODEL=\(modelId) \\
                ANVIL_CONTEXT_WINDOW=\(contextLength) \\
                pi -e \(quotedPiExt) \\
                  --provider anvil --model \(modelId)
                """,
                note: "Run this command in Terminal to launch Pi against Anvil without modifying ~/.pi/agent/models.json."
            ),
            ClientSnippet(
                id: "claude-code",
                title: "Claude Code",
                subtitle: "/v1/messages",
                iconName: "terminal",
                code: """
                ANTHROPIC_BASE_URL=\(baseURL) \\
                ANTHROPIC_AUTH_TOKEN=anvil \\
                ANTHROPIC_API_KEY=anvil \\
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
                model_provider = "anvil"

                [model_providers.anvil]
                name = "Anvil"
                base_url = "\(apiV1)"
                wire_api = "responses"
                """
            ),
            ClientSnippet(
                id: "cursor",
                title: "Cursor",
                subtitle: "/v1/chat/completions",
                iconName: "cursorarrow.rays",
                code: """
                # Cursor Settings -> Models -> OpenAI API Key
                Override OpenAI Base URL: \(apiV1)
                OpenAI API Key: anvil
                Model Name: \(modelId)
                """,
                note: "Enable \"Override OpenAI Base URL\" and add the model name under Custom Models."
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
                    api_key="anvil",
                )
                resp = client.chat.completions.create(
                    model="\(modelId)",
                    messages=[{"role": "user", "content": "What is 17 times 23?"}],
                )
                print(resp.choices[0].message.content)
                """
            ),
            ClientSnippet(
                id: "anthropic-python",
                title: "Anthropic Python SDK",
                subtitle: "/v1/messages",
                iconName: "text.bubble",
                code: """
                from anthropic import Anthropic

                client = Anthropic(
                    base_url="\(baseURL)",
                    api_key="anvil",
                )
                msg = client.messages.create(
                    model="\(modelId)",
                    max_tokens=256,
                    messages=[{"role": "user", "content": "What is 17 times 23?"}],
                )
                print(msg.content[0].text)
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
        ]
    }

    private static func shellQuoteIfNeeded(_ value: String) -> String {
        let safe = value.unicodeScalars.allSatisfy { scalar in
            CharacterSet.alphanumerics.contains(scalar) || "/._-:@".unicodeScalars.contains(scalar)
        }
        if safe { return value }
        return "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
