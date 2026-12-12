import SwiftUI

struct StatusPillView: View {
    let state: ServerUIState

    private var color: Color {
        switch state {
        case .stopped:
            return .secondary
        case .starting, .downloading, .loading, .warmingUp:
            return .blue
        case .ready:
            return .green
        case .busy:
            return .blue
        case .driveUnplugged:
            return .orange
        case .error:
            return .red
        }
    }

    private var showsSpinner: Bool {
        switch state {
        case .starting, .downloading, .loading, .warmingUp:
            return true
        default:
            return false
        }
    }

    private var labelColor: Color {
        switch state {
        case .driveUnplugged:
            return .orange
        case .error:
            return .red
        default:
            return .secondary
        }
    }

    var body: some View {
        HStack(spacing: 5) {
            if showsSpinner {
                ProgressView()
                    .controlSize(.mini)
            } else {
                Circle()
                    .fill(color)
                    .frame(width: 7, height: 7)
            }
            Text(state.pillLabel)
                .font(.subheadline)
                .foregroundStyle(labelColor)
                .lineLimit(1)
        }
    }
}
