import AnvilCore
import SwiftUI

public struct StorageView: View {
    let state: AnvilAppState
    @State private var cacheToClear: String?

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        AnvilPage(title: "Storage", subtitle: "Choose where Anvil saves models and prompt snapshots.") {
            StorageLocation(
                purpose: .downloads, state: state, configuration: settings,
                needsDownloadFolder: state.needsDownloadFolder(for: state.configuration)
            )
            .anvilReadingCard()
            diskPromptCache
            StorageDriveList(state: state)
        }
        .alert(
            "Clear Disk Prompt Cache?",
            isPresented: Binding(
                get: { cacheToClear != nil },
                set: { if !$0 { cacheToClear = nil } }
            ),
            presenting: cacheToClear
        ) { path in
            Button("Clear Cache", role: .destructive) {
                Task {
                    guard state.configuration.promptCacheDir == path, canClearCache else { return }
                    await state.clearPromptCache()
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { path in
            Text("This deletes saved prompt snapshots and cache metadata in \(path). You can’t undo this.")
        }
    }

    private var settings: Binding<AnvilConfiguration> {
        Binding(get: { state.configuration }, set: { next in
            let previous = state.configuration
            guard next != previous else { return }
            state.configuration = next
            Task {
                await state.saveConfiguration()
                if previous.promptCacheDir != next.promptCacheDir {
                    await state.refreshStorageSnapshot()
                }
            }
        })
    }

    private var diskPromptCache: some View {
        VStack(alignment: .leading, spacing: 14) {
            StorageLocation(purpose: .promptCache, state: state, configuration: settings)

            if let path = state.configuration.promptCacheDir, !cacheFolderChanged {
                Divider()
                cacheUsage(path: path)
            }
            if cacheFolderChanged || cacheLimitChanged {
                HStack(spacing: 12) {
                    Label("Reload the server to apply cache changes.", systemImage: "arrow.clockwise")
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Reload Server") { Task { await state.reloadServer() } }
                        .disabled(state.isPerformingAction || state.isInferenceActive || !state.storageGuard.isOK)
                }
            }
        }
        .anvilReadingCard()
    }

    private var cacheFolderChanged: Bool {
        guard let live = state.serverStatus?.promptCache else { return false }
        return live.dir.map { AnvilPaths.expandPath($0) }
            != state.configuration.promptCacheDir.map { AnvilPaths.expandPath($0) }
    }

    private var cacheLimitChanged: Bool {
        guard let live = state.serverStatus?.promptCache, live.dir != nil else { return false }
        return live.budgetGb != state.configuration.promptCacheGb
    }

    private var canClearCache: Bool {
        !state.isPerformingAction && !state.isInferenceActive && !cacheFolderChanged
            && (!state.isServerRunning || state.serverStatus?.promptCache?.dir != nil)
    }

    private func cacheUsage(path: String) -> some View {
        let live = state.serverStatus?.promptCache
        let used = live?.usedBytes ?? state.offlinePromptCacheStats?.usedBytes
        let count = live?.snapshotCount ?? state.offlinePromptCacheStats?.snapshotCount ?? 0
        return HStack(spacing: 12) {
            if let used {
                Text("\(AnvilFormatting.bytes(used)) used")
                Text(count == 1 ? "1 snapshot" : "\(count) snapshots")
                    .foregroundStyle(.secondary)
                if let entries = live?.memoryEntries, entries > 0 {
                    Text("\(entries) in memory")
                        .foregroundStyle(.secondary)
                }
            } else {
                ProgressView().controlSize(.small)
                Text("Checking cache…").foregroundStyle(.secondary)
            }
            Spacer()
            Button("Clear Cache…", role: .destructive) { cacheToClear = path }
                .disabled(!canClearCache || used == nil || (used == 0 && count == 0 && (live?.memoryEntries ?? 0) == 0))
        }
        .monospacedDigit()
    }
}
