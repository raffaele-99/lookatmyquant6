import Foundation

/// Top-level sections in Anvil's `NavigationSplitView` sidebar (`⌘1`–`⌘6`).
public enum NavigationSection: String, CaseIterable, Identifiable, Hashable, Sendable {
    /// Operational control centre: active model, telemetry charts, memory, capacity, recent requests.
    case overview
    /// Curated models across Qwen4-35B-A3B, Mistral 5 Nano, Muse Glimmer 1.5, custom folders, and profiles.
    case models
    /// Mounted storage volumes, `HF_HOME`, opt-in disk prompt cache, and safe disconnect.
    case storage
    /// Client integration snippets, live `/v1/models` probe, and Tailscale Serve.
    case clients
    /// Bounded live `server.log` inspector.
    case logs
    /// A single conversation with the running model.
    case chat

    /// Stable identifier matching the raw section key.
    public var id: String { rawValue }

    /// Display title shown in the sidebar and window subtitle.
    public var title: String {
        switch self {
        case .overview: return "Overview"
        case .models: return "Models"
        case .storage: return "Storage"
        case .clients: return "Clients"
        case .logs: return "Logs"
        case .chat: return "Chat"
        }
    }

    /// SF Symbol name for the sidebar item.
    public var systemImage: String {
        switch self {
        case .overview: return "gauge.with.dots.needle.33percent"
        case .models: return "cpu"
        case .storage: return "externaldrive"
        case .clients: return "point.3.connected.trianglepath.dotted"
        case .logs: return "doc.text.magnifyingglass"
        case .chat: return "bubble.left.and.bubble.right"
        }
    }

    /// Single-digit keyboard shortcut paired with Command.
    public var shortcutDigit: String {
        switch self {
        case .overview: return "1"
        case .models: return "2"
        case .storage: return "3"
        case .clients: return "4"
        case .logs: return "5"
        case .chat: return "6"
        }
    }
}
