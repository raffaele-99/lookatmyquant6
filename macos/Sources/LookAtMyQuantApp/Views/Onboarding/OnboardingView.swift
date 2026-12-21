import LookAtMyQuantCore
import SwiftUI

enum OnboardingStep: Int, CaseIterable {
    case model = 0
    case storage = 1
    case launch = 2

    var title: String {
        switch self {
        case .model: return "Choose a Model"
        case .storage: return "Choose Storage"
        case .launch: return "Load Model"
        }
    }
}

enum OnboardingStorageChoice: Equatable {
    case internalSSD
    case external(StorageVolume)

    var displayName: String {
        switch self {
        case .internalSSD:
            return "Internal SSD"
        case .external(let vol):
            return vol.name
        }
    }
}

struct OnboardingView: View {
    @ObservedObject var serverManager: ServerManager
    let onFinish: () -> Void

    @State private var step: OnboardingStep = .model
    @State private var selectedTier: ModelTier
    @State private var useSwiftOverlay: Bool
    @State private var selectedPreset: String?
    @State private var storageChoice: OnboardingStorageChoice = .internalSSD
    @State private var externalHFHomePath: String?
    @State private var confirmedInternalSSD = false
    @State private var enablePromptCache = false
    @State private var promptCacheGB: Double = 20.0
    @State private var requireExternalVolume = false

    init(serverManager: ServerManager, onFinish: @escaping () -> Void) {
        self.serverManager = serverManager
        self.onFinish = onFinish
        let initialSwift = serverManager.config.swiftOverlay
        let initialTier = ModelCatalog.tier(matching: serverManager.config.model)
            ?? serverManager.recommendation(swiftOverlay: initialSwift).primaryTier
        _selectedTier = State(initialValue: initialTier)
        _useSwiftOverlay = State(initialValue: initialTier.effectiveSwiftOverlay(initialSwift))
        _selectedPreset = State(initialValue: serverManager.config.preset)
    }

    private var canProceedFromStorage: Bool {
        switch storageChoice {
        case .external(let vol):
            return !vol.isReadOnly
        case .internalSSD:
            return confirmedInternalSSD
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Text(step.title)
                    .font(.title2.weight(.semibold))
                Spacer()
                Text("Step \(step.rawValue + 1) of \(OnboardingStep.allCases.count)")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 16)

            Divider()

            Group {
                switch step {
                case .model:
                    ModelStepView(
                        serverManager: serverManager,
                        selectedTier: $selectedTier,
                        useSwiftOverlay: $useSwiftOverlay,
                        selectedPreset: $selectedPreset
                    )
                case .storage:
                    StorageStepView(
                        serverManager: serverManager,
                        selectedTier: selectedTier,
                        useSwiftOverlay: useSwiftOverlay,
                        storageChoice: $storageChoice,
                        externalHFHomePath: $externalHFHomePath,
                        confirmedInternalSSD: $confirmedInternalSSD,
                        enablePromptCache: $enablePromptCache,
                        promptCacheGB: $promptCacheGB,
                        requireExternalVolume: $requireExternalVolume
                    )
                case .launch:
                    LaunchStepView(
                        serverManager: serverManager,
                        selectedTier: selectedTier,
                        useSwiftOverlay: useSwiftOverlay,
                        selectedPreset: selectedPreset,
                        storageChoice: storageChoice,
                        enablePromptCache: enablePromptCache,
                        promptCacheGB: promptCacheGB,
                        onLaunch: applyConfigAndStart
                    )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider()

            footerBar
                .padding(.horizontal, 20)
                .padding(.vertical, 12)
        }
        .frame(width: 580, height: 560)
        .onAppear {
            serverManager.refreshEnvironment()
            hydrateInitialSelections()
        }
    }

    private var footerBar: some View {
        HStack {
            if step != .model {
                Button("Back") {
                    if let previous = OnboardingStep(rawValue: step.rawValue - 1) {
                        step = previous
                    }
                }
            }

            Spacer()

            switch step {
            case .model:
                Button("Continue") {
                    step = .storage
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)

            case .storage:
                Button("Continue") {
                    applyConfigOnly(markCompleted: false)
                    step = .launch
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(!canProceedFromStorage)

            case .launch:
                if serverManager.uiState.isReadyOrBusy {
                    Button("Done") {
                        applyConfigOnly(markCompleted: true)
                        onFinish()
                    }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                } else {
                    Button("Finish Later") {
                        applyConfigOnly(markCompleted: true)
                        onFinish()
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
    }

    private func hydrateInitialSelections() {
        let cfg = serverManager.config

        if let existingHF = cfg.hfHome,
           let extRoot = VolumeInspector.externalVolumeRoot(for: existingHF),
           let matchingVol = serverManager.externalVolumes.first(where: { $0.mountPath == extRoot.mountRoot })
        {
            storageChoice = .external(matchingVol)
            externalHFHomePath = existingHF
            requireExternalVolume = cfg.requireExternalVolume
        } else if let preferredExternal = serverManager.externalVolumes.first(where: {
            !$0.isReadOnly
                && !$0.isLikelyBackupVolume
                && $0.availableGB >= selectedTier.diskGB(fullTable: false, swiftOverlay: useSwiftOverlay) + 5.0
        }) {
            storageChoice = .external(preferredExternal)
            externalHFHomePath = preferredExternal.resolvedHuggingFacePath()
            requireExternalVolume = true
        } else {
            storageChoice = .internalSSD
            externalHFHomePath = nil
            requireExternalVolume = false
        }

        if let existingCache = cfg.promptCacheDir, !existingCache.isEmpty {
            enablePromptCache = true
            promptCacheGB = cfg.promptCacheGb
        } else {
            enablePromptCache = false
            promptCacheGB = 20.0
        }
    }

    private func applyConfigOnly(markCompleted: Bool) {
        serverManager.config.model = selectedTier.repoId
        serverManager.config.fullTable = false
        if selectedTier.family == .mistral5 {
            serverManager.config.swiftOverlay = false
            serverManager.config.routerMode = nil
            serverManager.config.preset = selectedPreset
            if serverManager.config.drafter == "dflash2" {
                serverManager.config.drafter = nil
            }
        } else {
            serverManager.config.swiftOverlay = selectedTier.effectiveSwiftOverlay(useSwiftOverlay)
            serverManager.config.routerMode = selectedTier.recommendedRouterMode(for: serverManager.hardware)
        }

        switch storageChoice {
        case .internalSSD:
            serverManager.config.hfHome = nil
            serverManager.config.requireExternalVolume = false
            serverManager.config.promptCacheDir = enablePromptCache
                ? AppPaths.applicationSupportDirectory()
                    .appendingPathComponent("prompt-cache", isDirectory: true)
                    .path
                : nil
        case .external(let vol):
            serverManager.config.hfHome = externalHFHomePath ?? vol.resolvedHuggingFacePath()
            serverManager.config.requireExternalVolume = requireExternalVolume
            if enablePromptCache {
                if let existingCache = serverManager.config.promptCacheDir,
                   VolumeInspector.externalVolumeRoot(for: existingCache)?.mountRoot == vol.mountPath
                {
                    serverManager.config.promptCacheDir = existingCache
                } else {
                    serverManager.config.promptCacheDir = vol.suggestedPromptCachePath
                }
            } else {
                serverManager.config.promptCacheDir = nil
            }
        }

        serverManager.config.promptCacheGb = promptCacheGB
        if markCompleted {
            serverManager.config.onboardingCompleted = true
        }
        serverManager.saveConfig()
    }

    private func applyConfigAndStart() {
        applyConfigOnly(markCompleted: true)
        Task {
            await serverManager.startServer()
        }
    }
}
