import Darwin
import Foundation
import LookAtMyQuantCore

extension ServerManager {
    public func loadModel() async {
        await startServer()
    }

    public func unloadModel() async {
        await stopServer()
    }

    public func reloadModel() async {
        await restartServer()
    }

    public func startServer() async {
        guard !isActionInFlight else { return }
        isActionInFlight = true
        defer { isActionInFlight = false }

        saveConfig()
        refreshVolumes()

        switch storageGuard {
        case .ok:
            break
        case .driveUnplugged(let volumeName, _):
            updateUIState(.driveUnplugged(volumeName: volumeName, detail: storageGuard.userMessage ?? "Drive unplugged."))
            return
        case .internalDiskBlocked(let reason):
            updateUIState(.error(message: reason))
            return
        }

        let execResult = discoveredExecutable ?? ExecutableLocator.locate(configuredPath: config.lamq6Bin)
        discoveredExecutable = execResult
        guard let lamq6Path = execResult?.path else {
            updateUIState(.error(message: "Could not locate `lamq6`. Set its path in Settings -> General."))
            return
        }

        intentionalStop = false
        launchGraceDeadline = Date().addingTimeInterval(15.0)
        updateUIState(.starting)

        await refreshLaunchAgentState()

        if config.keepRunningInBackground || isLaunchAgentLoaded {
            let installRes = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "install"])
            if installRes.exitCode != 0 {
                let errText = Self.compactError(installRes)
                updateUIState(.error(message: "LaunchAgent install failed: \(errText)"))
                return
            }
            let startRes = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "start", "--wait", "0"])
            if startRes.exitCode != 0 {
                let errText = Self.compactError(startRes)
                updateUIState(.error(message: "LaunchAgent start failed: \(errText)"))
                return
            }
            await refreshLaunchAgentState()
            await pollStatusOnce()
            return
        }

        // Foreground app-managed process path
        await stopManagedProcessOnly()
        let supportsServiceRun = await checkSupportsServiceRun(lamq6Path: lamq6Path)
        let arguments = supportsServiceRun ? ["service", "run"] : config.buildServeArguments()

        do {
            try launchManagedProcess(executablePath: lamq6Path, arguments: arguments)
            await pollStatusOnce()
        } catch {
            updateUIState(.error(message: "Failed to launch server: \(error.localizedDescription)"))
        }
    }

    public func stopServer() async {
        guard !isActionInFlight else { return }
        isActionInFlight = true
        defer { isActionInFlight = false }

        intentionalStop = true
        launchGraceDeadline = nil
        await refreshLaunchAgentState()

        let hadOwnedServer = isLaunchAgentLoaded || managedProcess != nil
        if isLaunchAgentLoaded, let lamq6Path = discoveredExecutable?.path ?? ExecutableLocator.locate(configuredPath: config.lamq6Bin)?.path {
            _ = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "stop"])
            await refreshLaunchAgentState()
        }

        await stopManagedProcessOnly()

        // Only signal a cached PID when stopping an externally launched server (not one we already stopped via launchctl or Process).
        if !hadOwnedServer, let pid = serverStatus?.pid, pid > 1 {
            _ = Darwin.kill(pid_t(pid), SIGTERM)
            for _ in 0..<30 {
                if Darwin.kill(pid_t(pid), 0) != 0 {
                    break
                }
                try? await Task.sleep(for: .milliseconds(100))
            }
        }

        serverStatus = nil
        updateUIState(.stopped)
        evaluateStorageGuard()
        refreshOfflineCacheAndDownloads()
    }

    public func restartServer() async {
        guard !isActionInFlight else { return }
        saveConfig()
        await refreshLaunchAgentState()

        if config.keepRunningInBackground && isLaunchAgentLoaded,
           let lamq6Path = discoveredExecutable?.path ?? ExecutableLocator.locate(configuredPath: config.lamq6Bin)?.path
        {
            isActionInFlight = true
            defer { isActionInFlight = false }
            evaluateStorageGuard()
            guard storageGuard.isOK else {
                if case .driveUnplugged(let volumeName, _) = storageGuard {
                    updateUIState(.driveUnplugged(volumeName: volumeName, detail: storageGuard.userMessage ?? "Drive unplugged."))
                } else if let msg = storageGuard.userMessage {
                    updateUIState(.error(message: msg))
                }
                return
            }
            launchGraceDeadline = Date().addingTimeInterval(15.0)
            updateUIState(.starting)
            _ = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "install"])
            let res = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "restart", "--wait", "0"])
            if res.exitCode != 0 {
                updateUIState(.error(message: "Restart failed: \(Self.compactError(res))"))
            }
            await refreshLaunchAgentState()
            await pollStatusOnce()
            return
        }

        await stopServer()
        await startServer()
    }

    /// Refreshes the installed LaunchAgent plist (e.g. after toggling `startOnLogin`) without interrupting a running server.
    public func syncLaunchAgentConfig() async {
        await refreshLaunchAgentState()
        let plistExists = FileManager.default.fileExists(atPath: AppPaths.launchAgentPlistURL().path)
        guard config.keepRunningInBackground || isLaunchAgentLoaded || plistExists else {
            return
        }
        guard let lamq6Path = discoveredExecutable?.path ?? ExecutableLocator.locate(configuredPath: config.lamq6Bin)?.path else {
            return
        }
        _ = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "install"])
    }

    public func setKeepRunningInBackground(_ enabled: Bool) async {
        let wasRunning = uiState.isRunningOrTransitioning
        config.keepRunningInBackground = enabled
        saveConfig()

        guard let lamq6Path = discoveredExecutable?.path ?? ExecutableLocator.locate(configuredPath: config.lamq6Bin)?.path else {
            return
        }

        if enabled {
            if isManagingOwnProcess {
                await stopServer()
            }
            let installRes = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "install"])
            if installRes.exitCode != 0 {
                showNotice("Background service install failed: \(Self.compactError(installRes))")
            } else if wasRunning {
                _ = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "start", "--wait", "0"])
                showNotice("Server handed off to macOS LaunchAgent.")
            }
            await refreshLaunchAgentState()
        } else {
            await refreshLaunchAgentState()
            if isLaunchAgentLoaded || FileManager.default.fileExists(atPath: AppPaths.launchAgentPlistURL().path) {
                _ = await Self.runCommand(executablePath: lamq6Path, arguments: ["service", "uninstall"])
                await refreshLaunchAgentState()
            }
            if wasRunning {
                await startServer()
            }
        }
    }

    public func switchModel(
        to modelRef: String,
        routerMode: String? = nil,
        fullTable: Bool? = nil,
        swiftOverlay: Bool? = nil,
        preset: String?? = nil
    ) async {
        let matchedTier = ModelCatalog.tier(matching: modelRef)
        let isNano = matchedTier?.family == .mistral5 || ModelCatalog.isMistral5Model(modelRef)
        let targetFullTable = isNano ? false : (fullTable ?? config.fullTable)
        let resolvedModelRef = matchedTier?.effectiveRepoId(fullTable: targetFullTable) ?? modelRef
        let resolvedRouterMode: String?
        if isNano {
            resolvedRouterMode = nil
        } else if let matchedTier {
            resolvedRouterMode = routerMode ?? matchedTier.recommendedRouterMode(for: hardware)
        } else {
            resolvedRouterMode = routerMode ?? config.routerMode
        }
        let requestedSwift = swiftOverlay ?? config.swiftOverlay
        let resolvedSwift: Bool
        if isNano {
            resolvedSwift = false
        } else if let matchedTier {
            resolvedSwift = matchedTier.effectiveSwiftOverlay(requestedSwift)
        } else if ModelCatalog.isLocalOverlayDirectory(resolvedModelRef) {
            resolvedSwift = false
        } else {
            resolvedSwift = requestedSwift
        }
        let resolvedPreset: String? = if let explicitPreset = preset {
            explicitPreset
        } else {
            config.preset
        }
        let resolvedDrafter = (isNano && config.drafter == "dflash2") ? nil : config.drafter

        let changed = config.model != resolvedModelRef
            || config.routerMode != resolvedRouterMode
            || config.fullTable != targetFullTable
            || config.swiftOverlay != resolvedSwift
            || config.preset != resolvedPreset
            || config.drafter != resolvedDrafter

        config.model = resolvedModelRef
        config.routerMode = resolvedRouterMode
        config.fullTable = targetFullTable
        config.swiftOverlay = resolvedSwift
        config.preset = resolvedPreset
        config.drafter = resolvedDrafter
        if changed {
            config.activeProfile = nil
        }
        saveConfig()

        if changed && uiState.isRunningOrTransitioning {
            await restartServer()
        }
    }

    /// Applies a saved server profile (model, drafter, residency, reasoning effort, sampling) and hot-reloads when running.
    public func applyProfile(_ profile: ServerProfile) async {
        guard !isActionInFlight else { return }
        config.upsertProfile(profile)
        config.applyProfile(profile)
        saveConfig()
        await syncLaunchAgentConfig()

        guard serverStatus != nil || uiState.isRunningOrTransitioning else {
            showNotice("Profile '\(profile.name)' selected.")
            return
        }

        isActionInFlight = true
        defer { isActionInFlight = false }

        var request = URLRequest(url: config.applyProfileURL(id: profile.id))
        request.httpMethod = "POST"
        request.timeoutInterval = 10.0
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data(#"{"allow_download":false}"#.utf8)

        do {
            let (data, response) = try await urlSession.data(for: request)
            let httpCode = (response as? HTTPURLResponse)?.statusCode ?? 0
            if (200..<300).contains(httpCode) {
                launchGraceDeadline = Date().addingTimeInterval(20.0)
                updateUIState(.loading)
                showNotice("Switching to profile '\(profile.name)'…")
                await pollStatusOnce()
                return
            }
            if httpCode == 409 {
                showNotice("Server is busy — finish the active generation before switching profiles.")
                return
            }
            if httpCode == 400,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let err = obj["error"] as? [String: Any],
               let msg = err["message"] as? String
            {
                showNotice(msg)
                return
            }
        } catch {
            // Fall through to full restart if the live management endpoint is unavailable.
        }

        isActionInFlight = false
        await restartServer()
    }

    public func saveCurrentAsProfile(name: String) {
        guard let profile = config.captureProfile(name: name) else {
            showNotice("Profile name must contain a letter or digit.")
            return
        }
        config.upsertProfile(profile)
        config.activeProfile = profile.id
        saveConfig()
        showNotice("Saved profile '\(profile.name)'.")
    }

    public func updateProfileFromCurrent(_ existing: ServerProfile) {
        guard let updated = config.captureProfile(name: existing.name, id: existing.id) else {
            return
        }
        config.upsertProfile(updated)
        config.activeProfile = updated.id
        saveConfig()
        showNotice("Updated profile '\(updated.name)'.")
    }

    public func deleteProfile(id: String) {
        config.deleteProfile(id: id)
        saveConfig()
    }

    public func setPreset(_ preset: String?) async {
        let trimmed = preset?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized: String? = (trimmed == nil || trimmed!.isEmpty || trimmed == "auto") ? nil : trimmed
        let changed = config.preset != normalized
        config.preset = normalized
        saveConfig()
        if changed && uiState.isRunningOrTransitioning {
            await restartServer()
        }
    }

    public func setSwiftOverlay(_ enabled: Bool) async {
        guard !ModelCatalog.isMistral5Model(config.model) else {
            return
        }
        if enabled {
            if let currentTier = ModelCatalog.tier(matching: config.model), !currentTier.supportsSwiftOverlay {
                let targetTier = swiftRecommendation.primaryTier
                await switchModel(
                    to: targetTier.effectiveRepoId(fullTable: config.fullTable),
                    routerMode: nil,
                    swiftOverlay: true
                )
                return
            }
            await switchModel(to: config.model, swiftOverlay: true)
        } else {
            await switchModel(to: config.model, swiftOverlay: false)
        }
    }

    /// Updates inference capacity (`20...100` in `10%` steps), persisting to `config.json` and applying live when running.
    public func updateCapacity(_ value: Int, commit: Bool = false) {
        let normalized = AppConfig.normalizedCapacity(value)
        config.capacity = normalized
        capacityUpdateTask?.cancel()
        capacityUpdateTask = Task { [weak self] in
            if !commit {
                try? await Task.sleep(for: .milliseconds(120))
            }
            guard !Task.isCancelled, let self else { return }
            await self.applyCapacity(normalized)
            if !Task.isCancelled {
                self.capacityUpdateTask = nil
            }
        }
    }

    public func applyCapacity(_ value: Int) async {
        let normalized = AppConfig.normalizedCapacity(value)
        config.capacity = normalized
        saveConfig()

        guard serverStatus != nil || uiState.isRunningOrTransitioning else {
            return
        }

        var request = URLRequest(url: config.capacityURL)
        request.httpMethod = "POST"
        request.timeoutInterval = 3.0
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONEncoder().encode(CapacityResponse(capacity: normalized))

        do {
            let (data, response) = try await urlSession.data(for: request)
            let httpCode = (response as? HTTPURLResponse)?.statusCode ?? 0
            if (200..<300).contains(httpCode) {
                if let decoded = try? JSONDecoder().decode(CapacityResponse.self, from: data) {
                    config.capacity = AppConfig.normalizedCapacity(decoded.capacity)
                }
                await pollStatusOnce()
            } else if httpCode == 404 {
                showNotice("Capacity saved (\(normalized)%) — reload server to apply live.")
            } else {
                showNotice("Capacity update returned HTTP \(httpCode).")
            }
        } catch {
            showNotice("Could not update capacity: \(error.localizedDescription)")
        }
    }

    /// Clears the disk prompt cache via `POST /v1/cache/clear` when running, or safe local file deletion when stopped.
    public func clearPromptCache() async {
        if serverStatus != nil {
            var request = URLRequest(url: config.cacheClearURL)
            request.httpMethod = "POST"
            request.timeoutInterval = 10.0

            do {
                let (data, response) = try await urlSession.data(for: request)
                let httpCode = (response as? HTTPURLResponse)?.statusCode ?? 0
                if httpCode == 409 {
                    showNotice("Server is busy — wait for the active response to finish before clearing cache.")
                    return
                }
                if (200..<300).contains(httpCode) {
                    let result = try JSONDecoder().decode(CacheClearResponse.self, from: data)
                    showNotice("Cleared \(Formatting.bytes(result.clearedBytes)) (\(result.removedFiles) files).")
                    await pollStatusOnce()
                    return
                }
                showNotice("Cache clear returned HTTP \(httpCode).")
            } catch {
                showNotice("Could not clear cache: \(error.localizedDescription)")
            }
            return
        }

        // Offline cleanup path when server is stopped
        guard let cacheDir = config.promptCacheDir, !cacheDir.isEmpty else {
            showNotice("Disk prompt cache is disabled.")
            return
        }
        let targetDir = cacheDir
        let clearResult: Result<CacheClearResponse, Error> = await Task.detached(priority: .userInitiated) {
            do {
                let res = try VolumeInspector.clearPromptCacheDirectory(at: targetDir)
                return .success(res)
            } catch {
                return .failure(error)
            }
        }.value

        switch clearResult {
        case .success(let res):
            showNotice("Cleared \(Formatting.bytes(res.clearedBytes)) (\(res.removedFiles) files).")
            refreshOfflineCacheAndDownloads()
        case .failure(let error):
            showNotice("Could not clear cache: \(error.localizedDescription)")
        }
    }

    /// Called synchronously during `applicationWillTerminate`.
    public func shutdownForTermination() {
        pollingTask?.cancel()
        pollingTask = nil
        noticeTask?.cancel()
        noticeTask = nil
        capacityUpdateTask?.cancel()
        capacityUpdateTask = nil

        guard !config.keepRunningInBackground, let proc = managedProcess else {
            return
        }
        intentionalStop = true
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(2.5)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                Darwin.kill(proc.processIdentifier, SIGKILL)
            }
        }
        try? managedLogHandle?.close()
        managedLogHandle = nil
        managedProcess = nil
        isManagingOwnProcess = false
    }
}
