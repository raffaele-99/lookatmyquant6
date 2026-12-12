import AppKit
import Foundation
import ServiceManagement

/// Manages "Start Menu Bar App at Login" via macOS `SMAppService.mainApp`.
@MainActor
public final class LoginItemManager: ObservableObject {
    @Published public private(set) var status: SMAppService.Status
    @Published public private(set) var lastError: String?

    public init() {
        self.status = SMAppService.mainApp.status
    }

    public var isEnabled: Bool {
        status == .enabled
    }

    public var statusDescription: String {
        switch status {
        case .enabled:
            return "Enabled"
        case .requiresApproval:
            return "Requires approval in System Settings -> Login Items"
        case .notRegistered:
            return "Off"
        case .notFound:
            return "Run from LookAtMyQuant-6.app bundle to enable login item"
        @unknown default:
            return "Unknown"
        }
    }

    public func refresh() {
        status = SMAppService.mainApp.status
    }

    public func setEnabled(_ enabled: Bool) -> Bool {
        lastError = nil
        do {
            if enabled {
                try SMAppService.mainApp.register()
            } else {
                try SMAppService.mainApp.unregister()
            }
            refresh()
            return true
        } catch {
            refresh()
            lastError = error.localizedDescription
            return false
        }
    }

    public func openLoginItemsSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.LoginItems-Settings.extension") {
            NSWorkspace.shared.open(url)
        }
    }
}
