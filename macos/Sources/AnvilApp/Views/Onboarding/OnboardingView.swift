import AnvilCore
import SwiftUI

public struct OnboardingView: View {
    let state: AnvilAppState
    @State private var storage = false
    @State private var choice: ModelChoice?
    @State private var draft: AnvilConfiguration
    @State private var startServer = true
    @State private var checkingFolder = false
    @State private var saving = false
    @State private var saveIssue: String?

    public init(state: AnvilAppState) {
        self.state = state
        _draft = State(initialValue: state.configuration)
    }

    private var selection: ModelChoice? { choice ?? state.configuredChoice }

    private var pending: AnvilConfiguration {
        var next = selection.map { state.configuration(for: $0) } ?? state.configuration
        next.hfHome = draft.hfHome
        next.promptCacheDir = draft.promptCacheDir
        next.promptCacheGb = draft.promptCacheGb
        next.requireExternalVolume = draft.requireExternalVolume
        next.startOnLogin = draft.startOnLogin
        return next
    }

    private var startNow: Bool { startServer && !state.isServerRunning }

    public var body: some View {
        let needsFolder = storage && state.needsDownloadFolder(for: pending)
        let storageIssue = storage ? VolumeInspector.validateStorage(for: pending).userMessage : nil
        VStack(spacing: 0) {
            heading
                .padding(.horizontal, 28)
                .padding(.top, 24)

            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if storage {
                        storageOptions(needsFolder: needsFolder)
                    } else {
                        CheckpointBrowser(
                            state: state, selection: selection, setup: true, checkingFolder: $checkingFolder
                        ) { choice = $0 }
                    }
                }
                .padding(.horizontal, 28)
                .padding(.vertical, 20)
            }
            .id(storage)

            Divider()
            VStack(spacing: 12) {
                if let message = saveIssue ?? storageIssue {
                    Label(message, systemImage: "exclamationmark.triangle")
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                footer(blocked: storageIssue != nil || (startNow && needsFolder))
            }
            .padding(.horizontal, 28)
            .padding(.vertical, 16)
        }
        .frame(width: 666, height: 558)
        .background(AnvilTheme.canvas)
        .interactiveDismissDisabled()
        .disabled(saving || checkingFolder)
        .onChange(of: draft) { saveIssue = nil }
        .task { await state.refreshStorageSnapshot() }
    }

    private var heading: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(storage ? "Storage and startup" : "Choose a model")
                    .font(.system(size: 26, weight: .bold))
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Text(storage ? "Step 2 of 2" : "Step 1 of 2")
                    .font(.callout.weight(.medium))
                    .foregroundStyle(.secondary)
            }
            Text(storage ? selection?.name ?? "No model selected" :
                    "Open a model on your Mac or pick one to download from Hugging Face.")
                .font(.title3)
                .lineLimit(1)
                .truncationMode(.middle)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func storageOptions(needsFolder: Bool) -> some View {
        StorageLocation(
            purpose: .downloads, state: state, configuration: $draft, needsDownloadFolder: needsFolder
        )
        .anvilReadingCard()
        StorageLocation(purpose: .promptCache, state: state, configuration: $draft)
            .anvilReadingCard()
        HStack(spacing: 28) {
            if !state.isServerRunning {
                Toggle("Start server now", isOn: $startServer)
            }
            Toggle("Open Anvil at login", isOn: $draft.startOnLogin)
        }
        .padding(.horizontal, 6)
        if state.isServerRunning {
            Text("Reload the server after setup to apply your changes.")
                .foregroundStyle(.secondary)
        }
    }

    private func footer(blocked: Bool) -> some View {
        HStack(spacing: 12) {
            if storage {
                Button("Back") {
                    saveIssue = nil
                    storage = false
                }
                .keyboardShortcut(.cancelAction)
            } else {
                Button(state.configuration.onboardingCompleted ? "Cancel" : "Skip Setup") {
                    if state.configuration.onboardingCompleted {
                        state.showOnboarding = false
                    } else {
                        finish(skip: true)
                    }
                }
                .keyboardShortcut(.cancelAction)
            }
            Spacer()
            if saving {
                ProgressView().controlSize(.small)
            } else if !storage, let selection {
                Text(selection.name)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            Button(storage ? finishTitle : "Continue") {
                if storage { finish() } else { storage = true }
            }
            .keyboardShortcut(.defaultAction)
            .buttonStyle(.borderedProminent)
            .disabled(selection == nil || blocked)
        }
        .controlSize(.large)
    }

    private var finishTitle: String {
        guard startNow else { return "Finish" }
        if case .catalog(let tier) = selection, !state.isLocalPath(pending.model),
           draft.hfHome != state.configuration.hfHome || state.downloadStatus(for: tier)?.isAvailableLocally != true {
            return "Download and Start"
        }
        return "Start Server"
    }

    private func finish(skip: Bool = false) {
        let config = skip ? nil : pending
        if let path = config?.promptCacheDir, let issue = VolumeInspector.cacheFolderIssue(at: path) {
            saveIssue = issue
            return
        }
        saving = true
        Task {
            await state.completeOnboarding(startServerNow: !skip && startNow, configuration: config)
            if state.showOnboarding {
                saveIssue = state.bannerMessage?.detail ?? state.bannerMessage?.title ?? "Couldn’t save setup. Try again."
            }
            saving = false
        }
    }
}
