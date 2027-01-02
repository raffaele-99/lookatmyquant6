@testable import AnvilApp
import AnvilCore
import Foundation
import Testing

@MainActor
@Suite("Anvil desktop journeys")
struct UserJourneyTests {
    private let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    private var store: ConfigurationStore { ConfigurationStore(fileURL: folder.appending(path: "config.json")) }

    @Test("Skip setup, return to setup, enable the cache, then turn it off and relaunch")
    func setupAndRelaunch() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        let state = AnvilAppState(configStore: store)
        #expect(state.showOnboarding)
        #expect(state.configuration.promptCacheDir == nil)
        await state.completeOnboarding(startServerNow: false)
        #expect(!state.isServerRunning)
        #expect(!state.showOnboarding)
        #expect(try await store.loadStrict().promptCacheDir == nil)

        state.showOnboarding = true
        var draft = state.configuration
        let cache = folder.appending(path: "snapshots")
        draft.promptCacheDir = cache.path
        draft.promptCacheGb = 15
        #expect(state.configuration.promptCacheDir == nil)
        await state.completeOnboarding(startServerNow: false, configuration: draft)
        #expect(!FileManager.default.fileExists(atPath: cache.path))
        let reopened = AnvilAppState(configStore: store)
        #expect(!reopened.showOnboarding)
        #expect(reopened.configuration.promptCacheDir == cache.path)
        #expect(reopened.configuration.promptCacheGb == 15)
        reopened.offlinePromptCacheStats = DiskPromptCacheStats(usedBytes: 12, snapshotCount: 1)
        reopened.configuration.promptCacheDir = nil
        #expect(reopened.offlinePromptCacheStats == nil)
        #expect(await reopened.saveConfiguration())
        #expect(try await store.loadStrict().promptCacheDir == nil)
    }

    @Test("A failed setup save leaves the prior settings intact and the sheet open")
    func failedSave() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        let saved = AnvilConfiguration(onboardingCompleted: true)
        try await store.save(saved)
        let state = AnvilAppState(configStore: store)
        state.showOnboarding = true
        var draft = state.configuration
        draft.promptCacheDir = folder.appending(path: "snapshots").path
        try FileManager.default.removeItem(at: folder)
        try Data().write(to: folder)
        await state.completeOnboarding(startServerNow: false, configuration: draft)
        #expect(state.showOnboarding)
        #expect(state.configuration == saved)
        #expect(state.bannerMessage?.tone == .error)
    }

    @Test("Only a new download needs a storage choice", arguments: ModelFamily.allCases)
    func firstModel(_ family: ModelFamily) {
        let state = AnvilAppState(configStore: store)
        let tier = state.recommendation(for: family).primaryTier
        var draft = state.configuration(for: .catalog(tier))
        #expect(state.needsDownloadFolder(for: draft, environment: [:]))
        #expect(!state.needsDownloadFolder(for: draft, environment: ["HF_HOME": folder.path]))
        state.localDownloadStatuses[tier.repoId] = .downloaded(sizeBytes: 42)
        #expect(!state.needsDownloadFolder(for: draft, environment: [:]))
        state.localDownloadStatuses.removeAll()
        draft.hfHome = folder.path
        #expect(!state.needsDownloadFolder(for: draft, environment: [:]))
        draft.hfHome = nil
        draft.model = folder.appending(path: "local-model").path
        #expect(!state.needsDownloadFolder(for: draft, environment: [:]))
    }

    @Test("Switching the selected model updates the client and invalidates the old connection test")
    func switchAndConnect() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        let state = AnvilAppState(configStore: store)
        let tier = state.recommendation(for: .glimmer).primaryTier
        state.lastProbeResult = ModelsProbeResult(isReachable: true)
        await state.selectModel(.catalog(tier))
        #expect(state.lastProbeResult == nil)
        #expect(state.configuration.drafter == "dflash2")
        #expect(try await store.loadStrict().model == tier.repoId)
        state.serverStatus = ServerStatus(status: "ready", phase: .ready, modelId: "served")
        #expect(state.activeServedModelId == "served")
        #expect(state.statusLabel == "Ready")
        state.serverStatus = ServerStatus(phase: .ready, busy: true)
        #expect(state.statusLabel == "Generating")
        state.serverStatus = nil
        #expect(state.statusLabel == "Stopped")
    }

    @Test("Search and severity filters combine on the same log lines")
    func searchLogs() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let file = folder.appending(path: "server.log")
        try "Loading weights\nError opening weights\nWarning about disk\n".write(to: file, atomically: true, encoding: .utf8)
        let state = AnvilAppState(configStore: store, logTailer: LogTailer(fileURL: file))
        await state.refreshLogsNow()
        state.logSearchQuery = "  WEIGHTS "
        #expect(state.filteredLogEntries.count == 2)
        state.logFilter = .errors
        #expect(state.filteredLogEntries.map(\.rawLine) == ["Error opening weights"])
        state.logFilter = .warnings
        #expect(state.filteredLogEntries.isEmpty)
        state.logSearchQuery = ""
        #expect(state.filteredLogEntries.count == 1)
    }

    @Test("An existing cache path that now contains model files must never be cleared")
    func changedCacheContents() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        let cache = folder.appending(path: "snapshots")
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        let model = cache.appending(path: "model.safetensors")
        try Data([1, 2, 3]).write(to: model)
        try await store.save(AnvilConfiguration(onboardingCompleted: true, promptCacheDir: cache.path))
        let state = AnvilAppState(configStore: store)
        await state.clearPromptCache()
        #expect(try Data(contentsOf: model) == Data([1, 2, 3]))
        #expect(state.bannerMessage?.tone == .warning)
        state.configuration.promptCacheDir = nil
        #expect(state.bannerMessage == nil)
        #expect(await state.saveConfiguration())
        #expect(FileManager.default.fileExists(atPath: model.path))
    }

    @Test("Reconnecting a drive restores the selected model and shows both cache locations until reload")
    func disconnectedDrive() {
        let drive = StorageVolume(name: "Sample", mountPath: "/Volumes/Sample",
                                  availableBytes: 100, totalBytes: 200, isExternal: true)
        let state = AnvilAppState(configStore: store)
        state.configuration.model = drive.mountPath + "/model"
        state.configuration.promptCacheDir = drive.suggestedPromptCachePath
        state.configuration.requireExternalVolume = true
        state.storageGuard = VolumeInspector.validateStorage(for: state.configuration) { _ in false }
        #expect(state.menuBarState == .driveWarning)
        #expect(state.storageGuard.userMessage?.contains(drive.name) == true)
        state.storageGuard = VolumeInspector.validateStorage(for: state.configuration) { _ in true }
        #expect(state.menuBarState == .stopped)

        let oldPath = drive.mountPath + "/previous"
        state.serverStatus = ServerStatus(phase: .ready, promptCache: PromptCacheStatus(enabled: true, dir: oldPath))
        #expect(state.dependentPaths(on: drive).contains { $0.contains(oldPath) })
        #expect(state.dependentPaths(on: drive, includePaths: false) == ["Disk Prompt Cache", "Model"])
    }

    @Test("Save, reapply and delete a profile without starting the server")
    func profiles() async throws {
        defer { try? FileManager.default.removeItem(at: folder) }
        let state = AnvilAppState(configStore: store)
        state.configuration.context = 32_768
        await state.saveCurrentAsProfile(named: "Short Context")
        let profile = try #require(state.activeProfileObject)
        state.configuration.context = 131_072
        await state.applyProfile(profile)
        #expect(state.configuration.context == 32_768)
        await state.deleteProfile(id: profile.id)
        #expect(state.configuration.activeProfile == nil)
        #expect(try await store.loadStrict().findProfile(profile.id) == nil)
        #expect(!state.isServerRunning)
    }
}
