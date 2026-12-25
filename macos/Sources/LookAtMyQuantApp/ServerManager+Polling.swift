import Foundation
import LookAtMyQuantCore

extension ServerManager {
    func startPollingLoop() {
        pollingTask?.cancel()
        pollingTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let interval: Duration = self.uiState.isRunningOrTransitioning ? .milliseconds(1500) : .seconds(4)
                try? await Task.sleep(for: interval)
                guard !Task.isCancelled else { return }
                await self.pollStatusOnce()
            }
        }
    }

    public func pollStatusOnce() async {
        syncConfigIfChangedExternally()
        var request = URLRequest(url: config.statusURL)
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        request.timeoutInterval = 1.2

        do {
            let (data, response) = try await urlSession.data(for: request)
            guard let http = response as? HTTPURLResponse, (200..<600).contains(http.statusCode) else {
                handleUnreachableServer()
                return
            }
            let decoded = try JSONDecoder().decode(ServerStatus.self, from: data)
            serverStatus = decoded
            if let liveCapacity = decoded.capacity, !isEditingCapacity, capacityUpdateTask == nil {
                let normalized = AppConfig.normalizedCapacity(liveCapacity)
                if config.capacity != normalized {
                    config.capacity = normalized
                }
            }
            launchGraceDeadline = nil
            updateUIState(deriveUIState(from: decoded))
        } catch {
            handleUnreachableServer()
        }
    }

    private func handleUnreachableServer() {
        serverStatus = nil

        // If we are inside the initial launch window or our managed process is booting up, keep `.starting`.
        let childRunning = managedProcess?.isRunning == true
        let inGraceWindow = launchGraceDeadline.map { Date() < $0 } ?? false
        if childRunning || inGraceWindow {
            if case .error = uiState {
                // Preserve explicit error if one already surfaced.
            } else {
                updateUIState(.starting)
            }
            return
        }

        // Preserve explicit error message until the user acts or retries.
        if case .error = uiState {
            return
        }

        let guardResult = VolumeInspector.validateStorage(for: config)
        storageGuard = guardResult
        if case .driveUnplugged(let volumeName, _) = guardResult {
            updateUIState(.driveUnplugged(volumeName: volumeName, detail: guardResult.userMessage ?? "External drive unplugged."))
        } else {
            updateUIState(.stopped)
        }
    }

    private func deriveUIState(from status: ServerStatus) -> ServerUIState {
        switch status.phase {
        case .starting:
            return .starting
        case .downloading:
            let dl = status.download
            return .downloading(
                progress: dl?.progress,
                completedBytes: dl?.completedBytes ?? 0,
                totalBytes: dl?.totalBytes ?? 0,
                currentFile: dl?.currentFile
            )
        case .loading, .unloading:
            return .loading
        case .warmingUp:
            return .warmingUp
        case .unloaded:
            return .stopped
        case .ready:
            if status.busy || status.activeRequests > 0 {
                return .busy(activeRequests: max(1, status.activeRequests))
            }
            return .ready
        case .error:
            return .error(message: status.error ?? "Server reported an error. Check Logs for details.")
        case .unknown:
            if status.status == "ready" || status.status == "ok" {
                return status.busy ? .busy(activeRequests: max(1, status.activeRequests)) : .ready
            }
            return .starting
        }
    }

    func updateUIState(_ newState: ServerUIState) {
        if uiState != newState {
            let wasReady = uiState.isReadyOrBusy
            uiState = newState
            onUIStateChange?(newState)
            if !wasReady && newState.isReadyOrBusy {
                refreshOfflineCacheAndDownloads()
            }
        }
    }
}
