import AnvilCore
import Foundation

enum ModelChoice: Equatable {
    case local(DiscoveredCheckpoint)
    case catalog(ModelTier)

    var catalogTier: ModelTier? {
        switch self {
        case .local(let item): item.catalogTier
        case .catalog(let tier): tier
        }
    }

    var id: String {
        switch self {
        case .local(let checkpoint): checkpoint.catalogTier?.id ?? checkpoint.path
        case .catalog(let tier): tier.repoId
        }
    }

    var name: String {
        switch self {
        case .local(let checkpoint): checkpoint.name
        case .catalog(let tier): tier.displayName
        }
    }

    var family: ModelFamily {
        switch self {
        case .local(let checkpoint): checkpoint.family
        case .catalog(let tier): tier.family
        }
    }
}

struct CheckpointScan: Equatable, Sendable {
    var checkpoints: [DiscoveredCheckpoint] = []
    var catalogSnapshots: [DiscoveredCheckpoint] = []
    var aliases: [String: String] = [:]

    /// A saved model, profile or folder selection can refer to a snapshot outside the search roots.
    mutating func includeSavedPaths(_ paths: Set<String>) {
        var seen = Set((checkpoints + catalogSnapshots).map(\.path))
        for path in paths.sorted() where !seen.contains(path) {
            guard !Task.isCancelled else { return }
            let url = URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL
            if url.path != path { aliases[path] = url.path }
            if seen.insert(url.path).inserted, let item = LocalCheckpointDiscovery.inspect(at: url) {
                include(item)
            }
        }
    }

    mutating func include(_ item: DiscoveredCheckpoint, first: Bool = false) {
        let list = item.catalogTier == nil ? \Self.checkpoints : \Self.catalogSnapshots
        if first {
            self[keyPath: list].removeAll { $0.id == item.id }
            self[keyPath: list].insert(item, at: 0)
        } else {
            self[keyPath: list].append(item)
        }
    }
}

extension AnvilAppState {
    func recommendation(for family: ModelFamily) -> ModelRecommendation {
        switch family {
        case .qwen4: ModelCatalog.recommend(for: hardware, swiftOverlay: configuration.swiftOverlay)
        case .mistral5: ModelCatalog.recommendMistral5(for: hardware)
        case .glimmer: ModelCatalog.recommendGlimmer(for: hardware)
        }
    }

    func hardwareFit(for tier: ModelTier) -> HardwareFit {
        let recommendation = recommendation(for: tier.family)
        let result = recommendation.fit(for: tier)
        return result == .ideal && tier.id != recommendation.primaryTier.id ? .fits : result
    }

    var configuredChoice: ModelChoice? {
        let ref = configuration.model
        if let tier = catalogTier(for: ref) { return .catalog(tier) }
        return checkpoint(for: ref).map(ModelChoice.local)
    }

    func resolvedCheckpointPath(_ ref: String) -> String {
        let path = AnvilPaths.expandPath(ref)
        return checkpointLibrary.aliases[path] ?? path
    }

    func catalogTier(for ref: String) -> ModelTier? {
        guard isLocalPath(ref) else { return ModelCatalog.tier(matching: ref) }
        // A standalone folder may have the same name as a catalogue repository.
        return ModelCatalog.hubSnapshotRepoId(for: resolvedCheckpointPath(ref)).flatMap(ModelCatalog.tier(forRepoId:))
    }

    func checkpoint(for ref: String) -> DiscoveredCheckpoint? {
        guard isLocalPath(ref) else { return nil }
        let target = resolvedCheckpointPath(ref)
        return discoveredCheckpoints.first { $0.path == target }
    }

    func modelTitle(for ref: String, swiftOverlay: Bool = false) -> String {
        if let tier = catalogTier(for: ref) {
            return tier.displayName(swiftOverlay: swiftOverlay)
        }
        if isLocalPath(ref) {
            if let item = checkpoint(for: ref) { return item.name }
            let repo = ModelCatalog.hubSnapshotRepoId(for: resolvedCheckpointPath(ref)) ?? ref
            return (repo as NSString).lastPathComponent
        }
        return String(ref.split(separator: "/").last ?? "")
    }

    func family(for ref: String) -> ModelFamily {
        checkpoint(for: ref)?.family ?? catalogTier(for: ref)?.family ?? ModelCatalog.family(for: ref)
    }

    func isLocalPath(_ ref: String) -> Bool {
        ref.hasPrefix("/") || ref.hasPrefix("~")
    }

    var needsDownloadFolder: Bool { needsDownloadFolder(for: configuration) }

    /// Keep the selected revision and downloads on other drives visible outside the active cache.
    private func fallbackSnapshot(for tier: ModelTier) -> DiscoveredCheckpoint? {
        guard localDownloadStatuses[tier.repoId]?.isAvailableLocally != true else { return nil }
        let catalogSnapshots = checkpointLibrary.catalogSnapshots
        if isLocalPath(configuration.model) {
            let path = resolvedCheckpointPath(configuration.model)
            if let selected = catalogSnapshots.first(where: { $0.path == path && $0.catalogTier == tier }) {
                return selected
            }
        }
        let repoId = tier.effectiveRepoId(fullTable: configuration.fullTable)
        return catalogSnapshots.first { $0.hubRepoId?.caseInsensitiveCompare(repoId) == .orderedSame }
    }

    func downloadStatus(for tier: ModelTier) -> LocalDownloadStatus? {
        if let item = fallbackSnapshot(for: tier) {
            return .downloaded(sizeBytes: item.diskBytes)
        }
        return localDownloadStatuses[tier.repoId]
    }

    var requiresDownload: Bool {
        guard !isLocalPath(configuration.model), case .catalog(let tier) = configuredChoice else { return false }
        return localDownloadStatuses[tier.repoId] == .notDownloaded
    }

    func needsDownloadFolder(
        for candidate: AnvilConfiguration,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard !isLocalPath(candidate.model), candidate.hfHome == nil,
              (environment["HF_HOME"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return false }

        // A scan of a previously selected drive says nothing about the default cache.
        guard configuration.hfHome == nil else { return true }
        let key = ModelCatalog.tier(matching: candidate.model)?.repoId ?? candidate.model
        return localDownloadStatuses[key]?.isAvailableLocally != true
    }

    /// Recheck the selected repository before starting, including repositories outside the catalogue.
    func checkDownloadLocation() async -> Bool {
        guard needsDownloadFolder else { return true }
        let model = configuration.model
        let home = resolvedHFHomeURL
        let availability = await Task.detached(priority: .utility) {
            ModelCatalog.localDownloadStatus(for: model, hfHome: home)
        }.value
        guard configuration.model == model, home == resolvedHFHomeURL else { return false }
        localDownloadStatuses[ModelCatalog.tier(matching: model)?.repoId ?? model] = availability
        guard !availability.isAvailableLocally else { return true }
        selectedSection = .storage
        return false
    }

    /// Coalesce simultaneous views. A mount change invalidates even an unfinished scan.
    func refreshCheckpoints(restart: Bool = false) {
        guard restart || checkpointScan == nil else { return }
        checkpointScan?.cancel()
        let hfHome = configuration.hfHome
        let saved = [configuration.model] + configuration.profiles.map(\.model)
        let extra = chosenFolders.union(saved.filter(isLocalPath).map { AnvilPaths.expandPath($0) })
        let scan = Task.detached(priority: .utility) {
            var result = CheckpointScan()
            result.checkpoints = LocalCheckpointDiscovery.discover(configuredHfHome: hfHome) {
                result.catalogSnapshots.append($0)
            }
            result.includeSavedPaths(extra)
            return result
        }
        checkpointScan = scan
        Task { [weak self] in
            let result = await scan.value
            guard let self, !scan.isCancelled else { return }
            self.checkpointScan = nil
            if self.checkpointLibrary != result { self.checkpointLibrary = result }
        }
    }

    func inspectFolder(_ url: URL) async -> DiscoveredCheckpoint? {
        let result = await Task.detached(priority: .userInitiated) {
            LocalCheckpointDiscovery.inspect(at: url)
        }.value
        guard let result else { return nil }
        chosenFolders.insert(result.path)
        checkpointLibrary.include(result, first: true)
        if checkpointScan != nil { refreshCheckpoints(restart: true) }
        return result
    }

    /// Resolve model-specific defaults without modifying the live configuration during setup.
    func configuration(for choice: ModelChoice) -> AnvilConfiguration {
        var next = configuration
        let sameTier = configuredChoice?.id == choice.id
        if let tier = choice.catalogTier {
            if !sameTier {
                next.fullTable = tier.supportsFullTable && next.fullTable
                next.model = tier.effectiveRepoId(fullTable: next.fullTable)
            }
            if case .local(let item) = choice {
                // Honour the specific revision selected in the folder picker.
                next.model = item.path
                next.fullTable = tier.supportsFullTable && item.hubRepoId == tier.fullTableRepoId
            } else if !isLocalPath(next.model), let item = fallbackSnapshot(for: tier) {
                next.model = item.path
            }
        }
        if sameTier { return next }
        next.activeProfile = nil
        next.drafter = nil
        next.routerMode = nil
        next.preset = nil
        next.cacheGb = nil
        next.anePrefill = nil
        next.globalSparseK = nil
        if choice.family == .glimmer {
            next.globalKv = ModelCatalog.recommendGlimmerGlobalKv(for: hardware)
        } else if family(for: configuration.model) != choice.family {
            next.globalKv = "q8_0"
        }
        if let tier = choice.catalogTier {
            next.swiftOverlay = tier.effectiveSwiftOverlay(next.swiftOverlay)
            next.routerMode = tier.recommendedRouterMode(for: hardware)
            if tier.family == .glimmer { next.drafter = "dflash2" }
        } else if case .local(let checkpoint) = choice {
            next.model = checkpoint.path
            next.fullTable = false
            next.swiftOverlay = false
            if checkpoint.format == "qwen4-packed-1-split" { next.routerMode = "balanced" }
            if checkpoint.family == .glimmer {
                next.drafter = checkpoint.drafterPath?.hasSuffix("/dflash2") == true ? "dflash2" : "none"
            }
        }
        return next
    }

    func selectModel(_ choice: ModelChoice, reloadIfRunning: Bool = false) async {
        configuration = configuration(for: choice)
        guard await saveConfiguration() else { return }
        if reloadIfRunning && isServerRunning { await reloadServer() }
    }
}
