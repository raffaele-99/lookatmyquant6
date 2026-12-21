import LookAtMyQuantCore
import SwiftUI

struct LaunchStepView: View {
    @ObservedObject var serverManager: ServerManager
    let selectedTier: ModelTier
    let useSwiftOverlay: Bool
    let selectedPreset: String?
    let storageChoice: OnboardingStorageChoice
    let enablePromptCache: Bool
    let promptCacheGB: Double
    let onLaunch: () -> Void

    @State private var copiedAPI = false

    private var effectiveSwift: Bool {
        selectedTier.effectiveSwiftOverlay(useSwiftOverlay)
    }

    private var isDownloaded: Bool {
        serverManager.isTierDownloaded(selectedTier, swiftOverlay: effectiveSwift)
    }

    private var residencySummary: String {
        let preset = Mistral5Preset.fromConfig(selectedPreset)
        let effectiveRam = selectedTier.effectiveRamGB(for: serverManager.hardware, preset: selectedPreset)
        if preset == .auto {
            let resolved = selectedTier.effectivePresetLabel(for: serverManager.hardware, preset: nil) ?? "Resident"
            return "Auto (\(resolved) · \(Formatting.gigabytes(effectiveRam)))"
        }
        return "\(preset.shortLabel) (\(Formatting.gigabytes(effectiveRam)))"
    }

    var body: some View {
        Form {
            Section("Summary") {
                LabeledContent("Model", value: selectedTier.displayName(swiftOverlay: effectiveSwift))
                if selectedTier.family == .mistral5 {
                    LabeledContent("Residency", value: residencySummary)
                } else {
                    LabeledContent("Variant", value: effectiveSwift ? "Swift (BF16 Attention)" : "Stock")
                }
                LabeledContent("Storage", value: storageChoice.displayName)
                LabeledContent(
                    "Prompt Cache",
                    value: enablePromptCache ? Formatting.gigabytes(promptCacheGB, decimals: 0) : "Off"
                )
                LabeledContent("Endpoint", value: serverManager.config.apiBaseURLString)
            }

            Section("Status") {
                HStack {
                    StatusPillView(state: serverManager.uiState)
                    Spacer()
                    if !serverManager.uiState.isRunningOrTransitioning {
                        Button(isDownloaded ? "Load Model" : "Download & Load") {
                            onLaunch()
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(serverManager.isActionInFlight || serverManager.discoveredExecutable == nil)
                    }
                }

                if case .downloading(let progress, let completed, let total, let file) = serverManager.uiState {
                    VStack(alignment: .leading, spacing: 6) {
                        if let progress {
                            ProgressView(value: progress)
                                .progressViewStyle(.linear)
                        } else {
                            ProgressView()
                                .progressViewStyle(.linear)
                        }
                        HStack {
                            if let file, !file.isEmpty {
                                Text(file)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            Spacer()
                            if total > 0 {
                                Text("\(Formatting.bytes(completed)) / \(Formatting.bytes(total))")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                } else if case .error(let message) = serverManager.uiState {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(.red)
                } else if serverManager.discoveredExecutable == nil {
                    Text("lamq6 CLI was not found. Configure its path in Settings → General.")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }

                if serverManager.uiState.isReadyOrBusy {
                    HStack(spacing: 10) {
                        if serverManager.config.ui {
                            Button("Open Chat") {
                                serverManager.openChatInBrowser()
                            }
                            .buttonStyle(.borderedProminent)
                        }

                        Button(copiedAPI ? "Copied" : "Copy API URL") {
                            serverManager.copyAPIURL()
                            copiedAPI = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                                copiedAPI = false
                            }
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }
}
