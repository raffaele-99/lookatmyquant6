import LookAtMyQuantCore
import SwiftUI

enum OnboardingStorageTarget: Equatable {
    case external(StorageVolume)
    case internalSSD
}

struct OnboardingView: View {
    @ObservedObject var serverManager: ServerManager
    let onFinish: () -> Void

    private enum Step: Int, CaseIterable {
        case model = 0
        case storage = 1
        case launch = 2

        var title: String {
            switch self {
            case .model: return "Model"
            case .storage: return "Storage"
            case .launch: return "Launch"
            }
        }
    }

    @State private var step: Step = .model
    @State private var selectedTier: ModelTier
    @State private var storageTarget: OnboardingStorageTarget = .internalSSD
    @State private var confirmedInternalSSD = false
    @State private var enablePromptCache = false
    @State private var protectExternalDrive = true
    @State private var hasInitiatedLaunch = false

    init(serverManager: ServerManager, onFinish: @escaping () -> Void) {
        self.serverManager = serverManager
        self.onFinish = onFinish
        let initialTier = ModelCatalog.tier(matching: serverManager.config.model)
            ?? serverManager.recommendation.primaryTier
        _selectedTier = State(initialValue: initialTier)
    }

    private var canAdvanceFromStorage: Bool {
        switch storageTarget {
        case .external:
            return true
        case .internalSSD:
            return confirmedInternalSSD
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            stepHeader
            Divider()

            Group {
                switch step {
                case .model:
                    ModelStepView(
                        serverManager: serverManager,
                        selectedTier: $selectedTier
                    )
                case .storage:
                    StorageStepView(
                        serverManager: serverManager,
                        selectedTier: selectedTier,
                        storageTarget: $storageTarget,
                        confirmedInternalSSD: $confirmedInternalSSD,
                        enablePromptCache: $enablePromptCache,
                        protectExternalDrive: $protectExternalDrive
                    )
                case .launch:
                    LaunchStepView(
                        serverManager: serverManager,
                        selectedTier: selectedTier,
                        storageTarget: storageTarget,
                        enablePromptCache: enablePromptCache,
                        onLaunch: applySelectionsAndLaunch
                    )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider()
            navigationFooter
        }
        .frame(width: 640, height: 560)
        .onAppear {
            serverManager.refreshVolumes()
            serverManager.refreshOfflineCacheAndDownloads()
            // Pre-select the best non-backup external volume if one is mounted.
            if let bestExternal = serverManager.externalVolumes.first(where: { !$0.isLikelyBackupVolume }) {
                storageTarget = .external(bestExternal)
                protectExternalDrive = true
            } else {
                storageTarget = .internalSSD
                protectExternalDrive = false
            }
            // Disk Prompt Cache ALWAYS starts OFF by default.
            enablePromptCache = false
        }
    }

    // MARK: - Step Header

    private var stepHeader: some View {
        HStack(spacing: 16) {
            HStack(spacing: 8) {
                Image(systemName: "cube.fill")
                    .font(.title2)
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Welcome to LookAtMyQuant-6")
                        .font(.headline)
                    Text("Local Qwen4-35B-A3B inference for Apple Silicon")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            Spacer()
            HStack(spacing: 10) {
                ForEach(Step.allCases, id: \.rawValue) { item in
                    HStack(spacing: 5) {
                        ZStack {
                            Circle()
                                .fill(item.rawValue <= step.rawValue ? Color.accentColor : Color.secondary.opacity(0.25))
                                .frame(width: 20, height: 20)
                            if item.rawValue < step.rawValue {
                                Image(systemName: "checkmark")
                                    .font(.caption2.bold())
                                    .foregroundStyle(.white)
                            } else {
                                Text("\(item.rawValue + 1)")
                                    .font(.caption2.bold())
                                    .foregroundStyle(item == step ? .white : .secondary)
                            }
                        }
                        Text(item.title)
                            .font(.caption.weight(item == step ? .semibold : .regular))
                            .foregroundStyle(item == step ? .primary : .secondary)
                    }
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Footer

    private var navigationFooter: some View {
        HStack {
            if step != .model {
                Button("Back") {
                    if let prev = Step(rawValue: step.rawValue - 1) {
                        step = prev
                    }
                }
            } else {
                Button("Skip for Now") {
                    serverManager.config.onboardingCompleted = true
                    serverManager.saveConfig()
                    onFinish()
                }
                .foregroundStyle(.secondary)
            }

            Spacer()

            switch step {
            case .model:
                Button("Continue") {
                    step = .storage
                }
                .buttonStyle(.borderedProminent)

            case .storage:
                Button("Continue") {
                    applyConfigOnly(markCompleted: false)
                    step = .launch
                }
                .buttonStyle(.borderedProminent)
                .disabled(!canAdvanceFromStorage)

            case .launch:
                if serverManager.uiState.isReadyOrBusy || hasInitiatedLaunch {
                    Button(serverManager.uiState.isReadyOrBusy ? "Done" : "Continue in Menu Bar") {
                        serverManager.config.onboardingCompleted = true
                        serverManager.saveConfig()
                        onFinish()
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button("Save Without Starting") {
                        applyConfigOnly(markCompleted: true)
                        onFinish()
                    }
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
    }

    // MARK: - Actions

    private func applyConfigOnly(markCompleted: Bool) {
        serverManager.config.model = selectedTier.repoId
        serverManager.config.routerMode = selectedTier.recommendedRouterMode(for: serverManager.hardware)
        serverManager.config.fullTable = false

        switch storageTarget {
        case .external(let vol):
            serverManager.config.hfHome = vol.suggestedHuggingFacePath
            serverManager.config.promptCacheDir = enablePromptCache ? vol.suggestedPromptCachePath : nil
            serverManager.config.requireExternalVolume = protectExternalDrive
        case .internalSSD:
            serverManager.config.hfHome = nil
            if enablePromptCache {
                serverManager.config.promptCacheDir = AppPaths.applicationSupportDirectory()
                    .appendingPathComponent("prompt-cache", isDirectory: true)
                    .path
            } else {
                serverManager.config.promptCacheDir = nil
            }
            serverManager.config.requireExternalVolume = false
        }

        if markCompleted {
            serverManager.config.onboardingCompleted = true
        }
        serverManager.saveConfig()
    }

    private func applySelectionsAndLaunch() {
        applyConfigOnly(markCompleted: true)
        hasInitiatedLaunch = true
        Task {
            await serverManager.startServer()
        }
    }
}
