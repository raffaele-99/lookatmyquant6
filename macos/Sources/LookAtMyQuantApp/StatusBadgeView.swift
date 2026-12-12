import LookAtMyQuantCore
import SwiftUI

/// Compact pill displaying live server status with semantic color dot / spinner.
struct StatusPillView: View {
    let state: ServerUIState

    private var tint: Color {
        switch state {
        case .ready:
            return .green
        case .busy:
            return .blue
        case .starting, .downloading, .loading, .warmingUp:
            return .orange
        case .driveUnplugged:
            return .orange
        case .error:
            return .red
        case .stopped:
            return .secondary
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

    var body: some View {
        HStack(spacing: 5) {
            if showsSpinner {
                ProgressView()
                    .controlSize(.mini)
                    .scaleEffect(0.75)
            } else {
                Circle()
                    .fill(tint)
                    .frame(width: 7, height: 7)
            }
            Text(state.pillLabel)
                .font(.caption.weight(.semibold))
                .foregroundStyle(tint == .secondary ? .secondary : tint)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(tint.opacity(0.14), in: Capsule())
    }
}

/// Hardware-fit pill for model tiers (`Recommended`, `Fits`, `Tight Fit`, `Too Large`).
struct FitBadgeView: View {
    let fit: HardwareFit

    private var tint: Color {
        switch fit {
        case .ideal: return .green
        case .fits: return .blue
        case .tight: return .orange
        case .tooLarge: return .red
        }
    }

    var body: some View {
        Text(fit.label)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.14), in: Capsule())
    }
}

/// Small metadata tag chip (e.g., `256K`, `Q8_0`, `MTP`).
struct MetricChipView: View {
    let text: String
    var tint: Color = .secondary

    var body: some View {
        Text(text)
            .font(.caption2.monospaced().weight(.medium))
            .foregroundStyle(tint == .secondary ? .secondary : tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
    }
}

/// Thin rounded progress bar with semantic coloring.
struct MeterBarView: View {
    let fraction: Double
    let tint: Color

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(.quaternary)
                Capsule()
                    .fill(tint)
                    .frame(width: max(4, geo.size.width * min(1.0, max(0.0, fraction))))
            }
        }
        .frame(height: 6)
    }
}

/// Small button that temporarily switches to a checkmark after copying.
struct CopyConfirmationButton: View {
    let label: String
    var systemImage: String = "doc.on.doc"
    let action: () -> Void

    @State private var copied = false

    var body: some View {
        Button {
            action()
            copied = true
            Task {
                try? await Task.sleep(for: .seconds(1.6))
                copied = false
            }
        } label: {
            Label(copied ? "Copied" : label, systemImage: copied ? "checkmark" : systemImage)
        }
    }
}
