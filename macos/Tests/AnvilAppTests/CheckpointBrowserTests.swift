@testable import AnvilApp
import AnvilCore
import Foundation
import Testing

@MainActor
@Suite("Checkpoint browser and quick switcher")
struct CheckpointBrowserTests {
    private let root = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
        .appending(path: UUID().uuidString)
    private var store: ConfigurationStore { ConfigurationStore(fileURL: root.appending(path: "config.json")) }

    private func snapshot(_ repoId: String, format: String) throws -> URL {
        let name = repoId.replacingOccurrences(of: "/", with: "--")
        let url = root.appending(path: "cache/hub/models--\(name)/snapshots/0123456789abcdef")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try JSONEncoder().encode(["format": format]).write(to: url.appending(path: "manifest.json"))
        try Data([1, 2, 3]).write(to: url.appending(path: "model.safetensors"))
        return url
    }

    @Test("Both catalogue views label cached models as Downloaded and leave missing models unlabelled")
    func downloadBadges() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let whole = ModelCatalog.tier11_8
        let split = ModelCatalog.tier3_5
        let mistral = ModelCatalog.nano24
        let selected = try snapshot(whole.repoId, format: "qwen4-packed-1")
        let saved = try snapshot(split.repoId, format: "qwen4-packed-1-split")
        _ = try snapshot(mistral.repoId, format: "mistral5-nano-lamq-v1")
        try await store.save(AnvilConfiguration(
            model: selected.path, hfHome: root.appending(path: "cache").path,
            profiles: [ServerProfile(id: "split", name: "Split", model: saved.path)]
        ))
        let state = AnvilAppState(configStore: store)
        #expect(state.configuredChoice == .catalog(whole))
        #expect(state.activeModelDisplayName == whole.displayName)
        #expect(state.modelTitle(for: saved.path) == split.displayName)
        #expect(state.configuration(for: .catalog(whole)).model == selected.path)
        #expect(CatalogueLabel(state: state, tier: whole).downloadLabel == nil)
        await state.refreshLocalDownloadStatuses()
        #expect(!state.requiresDownload)
        #expect(!state.needsDownloadFolder)
        #expect(ModelCatalog.tiers(for: .qwen4) == [whole, split])
        for showFamily in [false, true] {
            for tier in ModelCatalog.allCatalogTiers {
                let row = CatalogueLabel(state: state, tier: tier, showFamily: showFamily)
                let cached = [whole, split, mistral].contains(tier)
                #expect(row.downloadLabel == (cached ? "Downloaded" : nil))
            }
        }
        state.checkpointLibrary.includeSavedPaths([selected.path, saved.path])
        #expect(state.discoveredCheckpoints.isEmpty)
        #expect(state.checkpointLibrary.catalogSnapshots.count == 2)
    }

    @Test("Saved aliases and manually opened snapshots stay on the matching catalogue row")
    func pinnedSnapshot() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let tier = ModelCatalog.tier3_5
        let url = try snapshot(tier.fullTableRepoId, format: "qwen4-packed-1-split")
        let alias = root.appending(path: "my-model")
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: url)
        let state = AnvilAppState(configStore: store)
        state.localDownloadStatuses[tier.id] = .notDownloaded
        let item = try #require(await state.inspectFolder(alias))
        #expect(state.discoveredCheckpoints.isEmpty)
        #expect(ModelChoice.local(item).id == tier.id)
        let draft = state.configuration(for: .local(item))
        #expect(draft.model == url.path)
        #expect(draft.fullTable)
        #expect(draft.routerMode == tier.recommendedRouterMode(for: state.hardware))
        // A full-table snapshot alone does not provide the compact repository.
        #expect(CatalogueLabel(state: state, tier: tier).downloadLabel == nil)
        state.configuration.model = alias.path
        state.checkpointLibrary.includeSavedPaths([alias.path, url.path])
        #expect(state.discoveredCheckpoints.isEmpty)
        #expect(state.checkpointLibrary.catalogSnapshots.count == 1)
        #expect(state.configuredChoice == .catalog(tier))
        #expect(state.activeModelDisplayName == tier.displayName)
        #expect(state.configuration(for: .catalog(tier)).model == alias.path)
        #expect(CatalogueLabel(state: state, tier: tier).downloadLabel == "Downloaded")
        #expect(!state.requiresDownload)
        #expect(!state.needsDownloadFolder(for: state.configuration, environment: [:]))
    }

    @Test("Choosing a downloaded tier outside the active cache uses its existing files")
    func alternateCache() async throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let tier = ModelCatalog.nano24
        let url = try snapshot(tier.repoId, format: "mistral5-nano-lamq-v1")
        let state = AnvilAppState(configStore: store)
        state.checkpointLibrary.includeSavedPaths([url.path])
        #expect(state.configuration(for: .catalog(tier)).model == url.path)
        state.localDownloadStatuses[tier.id] = .notDownloaded
        #expect(CatalogueLabel(state: state, tier: tier).downloadLabel == "Downloaded")
        #expect(state.configuration(for: .catalog(tier)).model == url.path)
        state.localDownloadStatuses[tier.id] = .downloaded(sizeBytes: 128)
        #expect(state.configuration(for: .catalog(tier)).model == tier.repoId)
    }
}
