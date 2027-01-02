import AnvilCore
import AppKit

public enum BrandBridge {
    /// Renders the monochrome template menu bar icon using `AnvilMenuBarGlyph`.
    @MainActor
    public static func menuBarImage(for state: AnvilMenuBarState) -> NSImage {
        AnvilMenuBarGlyph.image(for: state)
    }

    /// Maps live server status, reachability, and storage guard into an `AnvilMenuBarState`.
    public static func menuBarState(
        status: ServerStatus?,
        storageGuard: StorageGuardResult
    ) -> AnvilMenuBarState {
        if !storageGuard.isOK {
            return .driveWarning
        }
        guard let status else {
            return .stopped
        }
        if status.phase == .error || status.status == "error" {
            return .error
        }
        if status.busy || status.activeRequests > 0 {
            return .generating
        }
        if status.phase.isTransitioning {
            return .loading
        }
        if status.phase == .ready || status.status == "ready" {
            return .ready
        }
        return .stopped
    }
}

