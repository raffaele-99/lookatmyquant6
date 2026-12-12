import LookAtMyQuantCore
import SwiftUI

struct LaunchStepView: View {
    @ObservedObject var serverManager: ServerManager
    let selectedTier: ModelTier
    let storageTarget: OnboardingStorageTarget
    let enablePromptCache: Bool
    let onLaunch: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            // Summary Card
            VStack(alignment: .leading, spacing: 8) {
                Text("Ready to Launch")
                    .font(.subheadline.weight(.semibold))

                summaryRow(label: "Model", value: selectedTier.displayName)
                summaryRow(
                    label: "Hugging Face Storage",
                    value: resolvedHFPathDescription
                )
                summaryRow(
                    label: "Disk Prompt Cache",
                    value: resolvedPromptCacheDescription
                )
                summaryRow(
                    label: "Local API Endpoint",
                    value: serverManager.config.apiBaseURLString
                )
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

            // Live Progress / Action Card
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Server Status")
                        .font(.subheadline.weight(.semibold))
                    Spacer()
                    StatusPillView(state: serverManager.uiState)
                }

                switch serverManager.uiState {
                case .stopped:
                    Button {
                        onLaunch()
                    } label: {
                        Label("Download & Start Server", systemImage: "arrow.down.circle.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)

                case .starting, .loading, .warmingUp:
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView()
                            .progressViewStyle(.linear)
                        Text(launchPhaseMessage)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }

                case .downloading(let progress, let completed, let total, let currentFile):
                    VStack(alignment: .leading, spacing: 6) {
                        if let progress {
                            ProgressView(value: progress)
                                .progressViewStyle(.linear)
                        } else {
                            ProgressView()
                                .progressViewStyle(.linear)
                        }
                        HStack {
                            Text(currentFile ?? "Downloading weights from Hugging Face…")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer()
                            if total > 0 {
                                Text("\(Formatting.bytes(completed)) / \(Formatting.bytes(total))")
                                    .font(.caption.monospacedDigit())
                            }
                        }
                    }

                case .ready, .busy:
                    VStack(alignment: .leading, spacing: 10) {
                        Label("Your local Qwen4-35B-A3B server is live and ready.", systemImage: "checkmark.seal.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.green)

                        HStack(spacing: 10) {
                            Button {
                                serverManager.openChatInBrowser()
                            } label: {
                                Label("Open Chat", systemImage: "bubble.left.and.bubble.right.fill")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.large)

                            CopyConfirmationButton(label: "Copy API URL") {
                                serverManager.copyAPIURL()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.large)
                            .frame(maxWidth: .infinity)
                        }
                    }

                case .driveUnplugged(_, let detail):
                    VStack(alignment: .leading, spacing: 8) {
                        Text(detail)
                            .font(.caption)
                            .foregroundStyle(.orange)
                        Button("Retry") { onLaunch() }
                            .buttonStyle(.bordered)
                    }

                case .error(let message):
                    VStack(alignment: .leading, spacing: 8) {
                        Text(message)
                            .font(.caption)
                            .foregroundStyle(.red)
                        HStack {
                            Button("Retry") { onLaunch() }
                                .buttonStyle(.borderedProminent)
                            Button("Reveal Log") { serverManager.revealLogInFinder() }
                                .buttonStyle(.bordered)
                        }
                    }
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

            Spacer()
        }
        .padding(20)
    }

    private func summaryRow(label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 145, alignment: .leading)
            Text(value)
                .font(.caption.weight(.medium))
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    private var resolvedHFPathDescription: String {
        switch storageTarget {
        case .external(let vol):
            return vol.suggestedHuggingFacePath
        case .internalSSD:
            return "~/.cache/huggingface (Internal SSD)"
        }
    }

    private var resolvedPromptCacheDescription: String {
        guard enablePromptCache else { return "Off (recommended default)" }
        switch storageTarget {
        case .external(let vol):
            return "\(vol.suggestedPromptCachePath) (20 GB budget)"
        case .internalSSD:
            let path = AppPaths.applicationSupportDirectory().appendingPathComponent("prompt-cache").path
            return "\(path) (Internal SSD, 20 GB budget)"
        }
    }

    private var launchPhaseMessage: String {
        switch serverManager.uiState {
        case .starting:
            return "Starting local server process…"
        case .loading:
            return "Loading quantized weights into Apple Silicon unified memory…"
        case .warmingUp:
            return "Warming up Metal compute kernels…"
        default:
            return "Working…"
        }
    }
}
