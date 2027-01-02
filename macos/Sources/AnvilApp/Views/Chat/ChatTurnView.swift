import SwiftUI

struct ChatTurnView: View {
    let turn: ChatTurn
    let modelName: String

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(verbatim: turn.prompt)
                .textSelection(.enabled)
                .padding(.horizontal, 15)
                .padding(.vertical, 10)
                .background(AnvilTheme.surfaceElevated, in: .rect(cornerRadius: 18))
                .padding(.leading, 48)
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.bottom, 10)
            HStack(spacing: 8) {
                Text(modelName)
                    .fontWeight(.medium)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if turn.isWaitingForFirstToken {
                    ProgressView().controlSize(.mini)
                        .accessibilityLabel("Generating")
                } else if let usage = turn.usage {
                    Text("· ^[\(usage.completionTokens) token](inflect: true)")
                        .monospacedDigit()
                        .help("\(usage.promptTokens) input · \(usage.totalTokens) total")
                }
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            if turn.thinking != .unavailable {
                thinking
            }
            if !turn.content.isEmpty {
                Text(verbatim: turn.content)
                    .textSelection(.enabled)
            }
            switch turn.status {
            case .failed(let message):
                Label(message, systemImage: "exclamationmark.circle")
                    .foregroundStyle(AnvilTheme.statusError)
                    .textSelection(.enabled)
            case .stopped:
                Text("Stopped").font(.callout).foregroundStyle(.secondary)
            case .streaming, .complete:
                EmptyView()
            }
        }
        .font(.system(size: 15))
        .lineSpacing(3)
    }

    private var thinking: some View {
        let expanded = turn.thinking == .expanded
        return VStack(alignment: .leading, spacing: 4) {
            Button(action: turn.toggleThinking) {
                HStack(spacing: 6) {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.caption.weight(.semibold))
                        .frame(width: 10)
                        .accessibilityHidden(true)
                    Text("Thinking")
                }
                .frame(maxWidth: .infinity, minHeight: 26, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(expanded ? "Expanded" : "Collapsed")
            if expanded {
                ThinkingText(turn: turn)
            }
        }
        .font(.callout)
        .foregroundStyle(.secondary)
    }
}

/// Only the expanded text observes each reasoning delta.
private struct ThinkingText: View {
    let turn: ChatTurn
    private let maxHeight: CGFloat = 180

    var body: some View {
        let text = Text(verbatim: turn.reasoning)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)

        // Keep the toggle within reach as long reasoning streams grow.
        ViewThatFits(in: .vertical) {
            text
            ScrollView { text }
                .defaultScrollAnchor(.bottom)
                .frame(height: maxHeight)
        }
        .frame(maxHeight: maxHeight)
    }
}
