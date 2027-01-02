import AnvilCore
import AppKit
import SwiftUI

/// Owns the main Anvil desktop window,
/// the native Settings window (`⌘,`), and the About Anvil panel.
///
/// Releases SwiftUI hosting view trees when windows close so background menu-bar mode
/// retains minimal memory footprint.
@MainActor
public final class MainWindowController: NSObject, NSWindowDelegate {
    private let state: AnvilAppState
    private let onLastOrdinaryWindowClosed: @MainActor () -> Void

    private var mainWindow: NSWindow?
    private var settingsWindow: NSWindow?
    private var aboutWindow: NSWindow?

    /// Creates a window coordinator bound to the shared `AnvilAppState`.
    public init(
        state: AnvilAppState,
        onLastOrdinaryWindowClosed: @escaping @MainActor () -> Void
    ) {
        self.state = state
        self.onLastOrdinaryWindowClosed = onLastOrdinaryWindowClosed
        super.init()
    }

    /// Indicates whether any ordinary desktop window (main, settings, or about) is currently visible.
    public var hasVisibleOrdinaryWindow: Bool {
        (mainWindow?.isVisible == true)
            || (settingsWindow?.isVisible == true)
            || (aboutWindow?.isVisible == true)
    }

    /// Opens or focuses the main desktop window.
    public func showMainWindow() {
        promoteToRegularActivation()

        if let existing = mainWindow {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            state.isMainWindowVisible = true
            return
        }

        let contentView = RootShellView(state: state)
        let hostingController = NSHostingController(rootView: contentView)

        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: AnvilTheme.defaultWindowSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = state.selectedSection.title
        window.toolbarStyle = .unified
        window.contentViewController = hostingController
        window.setContentSize(AnvilTheme.defaultWindowSize)
        window.minSize = AnvilTheme.minimumWindowSize
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.setFrameAutosaveName("AnvilMainWindowFrame")
        if !window.setFrameUsingName("AnvilMainWindowFrame") {
            window.center()
        }

        self.mainWindow = window
        state.isMainWindowVisible = true
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Opens or focuses the native Settings window (`⌘,`).
    public func showSettingsWindow() {
        promoteToRegularActivation()

        if let existing = settingsWindow {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hostingController = NSHostingController(rootView: SettingsView(state: state))
        let size = NSSize(width: 548, height: 570)
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Settings"
        window.contentViewController = hostingController
        window.titlebarAppearsTransparent = true
        window.contentMinSize = NSSize(width: 460, height: 400)
        window.contentMaxSize = NSSize(width: 680, height: 720)
        window.setContentSize(size)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()

        self.settingsWindow = window
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Opens or focuses the custom About Anvil panel featuring the Metal tagline.
    public func showAboutWindow() {
        promoteToRegularActivation()

        if let existing = aboutWindow {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hostingController = NSHostingController(rootView: AboutAnvilView(state: state))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 420, height: 340),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "About \(AnvilPaths.appName)"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.contentViewController = hostingController
        window.setContentSize(NSSize(width: 420, height: 340))
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()

        self.aboutWindow = window
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Navigates to `section` and opens the main window if needed.
    public func navigate(to section: NavigationSection) {
        state.selectedSection = section
        showMainWindow()
    }

    /// Opens the `⌘K` Quick Switcher inside the main desktop window.
    public func openQuickSwitcher() {
        showMainWindow()
        guard !state.showOnboarding else { return }
        state.showQuickSwitcher = true
    }

    /// Focuses the Logs view and triggers search field focus (`⌘L`).
    public func focusLogSearch() {
        navigate(to: .logs)
        state.logSearchFocusToken += 1
    }

    // MARK: - NSWindowDelegate

    public func windowWillClose(_ notification: Notification) {
        guard let closingWindow = notification.object as? NSWindow else { return }

        if closingWindow == mainWindow {
            state.isMainWindowVisible = false
            state.showQuickSwitcher = false
            closingWindow.contentViewController = nil
            mainWindow = nil
        } else if closingWindow == settingsWindow {
            closingWindow.contentViewController = nil
            settingsWindow = nil
        } else if closingWindow == aboutWindow {
            closingWindow.contentViewController = nil
            aboutWindow = nil
        }

        if !hasVisibleOrdinaryWindow {
            onLastOrdinaryWindowClosed()
        }
    }

    // MARK: - Private Activation

    private func promoteToRegularActivation() {
        if NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
    }
}
