import AppKit
import LookAtMyQuantCore
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private let serverManager = ServerManager()
    private let loginItemManager = LoginItemManager()
    private let settingsNav = SettingsNavigationModel()

    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private var onboardingWindowController: NSWindowController?
    private var settingsWindowController: NSWindowController?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        installMinimalMainMenu()
        configureStatusItem()
        configurePopover()

        serverManager.onUIStateChange = { [weak self] state in
            self?.updateStatusItemIcon(for: state)
        }
        updateStatusItemIcon(for: serverManager.uiState)
        serverManager.bootstrap()

        if !serverManager.config.onboardingCompleted {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                self?.showOnboardingWindow()
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        serverManager.shutdownForTermination()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            togglePopover()
        }
        return true
    }

    // MARK: - Status Bar & Popover

    private func configureStatusItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        guard let button = statusItem.button else { return }
        button.target = self
        button.action = #selector(handleStatusBarClick(_:))
        button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        button.toolTip = "LookAtMyQuant-6"
    }

    private func configurePopover() {
        let contentView = PopoverView(
            serverManager: serverManager,
            openSettings: { [weak self] tab in
                self?.closePopover()
                self?.showSettingsWindow(tab: tab)
            },
            quitApp: { [weak self] in
                self?.quitApplication()
            }
        )
        let hostingController = NSHostingController(rootView: contentView)
        popover = NSPopover()
        popover.contentViewController = hostingController
        popover.behavior = .transient
        popover.animates = true
    }

    private func updateStatusItemIcon(for state: ServerUIState) {
        guard let button = statusItem?.button else { return }
        let config = NSImage.SymbolConfiguration(pointSize: 14, weight: .medium)
        if let image = NSImage(
            systemSymbolName: state.menuBarSymbolName,
            accessibilityDescription: "LookAtMyQuant-6: \(state.pillLabel)"
        )?.withSymbolConfiguration(config) {
            image.isTemplate = true
            button.image = image
        }
        button.toolTip = "LookAtMyQuant-6 · \(state.pillLabel)"
    }

    @objc private func handleStatusBarClick(_ sender: AnyObject?) {
        guard let event = NSApp.currentEvent else {
            togglePopover()
            return
        }
        let isRightClick = event.type == .rightMouseUp
            || (event.type == .leftMouseUp && event.modifierFlags.contains(.control))

        if isRightClick {
            closePopover()
            showContextMenu()
        } else {
            togglePopover()
        }
    }

    private func togglePopover() {
        guard let button = statusItem.button else { return }
        if popover.isShown {
            popover.performClose(nil)
        } else {
            serverManager.refreshEnvironment()
            NSApp.activate(ignoringOtherApps: true)
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        }
    }

    private func closePopover() {
        if popover.isShown {
            popover.performClose(nil)
        }
    }

    // MARK: - Right-Click Context Menu

    private func showContextMenu() {
        let menu = NSMenu()
        menu.delegate = self

        let header = NSMenuItem(
            title: "LookAtMyQuant-6 — \(serverManager.uiState.pillLabel)",
            action: nil,
            keyEquivalent: ""
        )
        header.isEnabled = false
        menu.addItem(header)
        menu.addItem(.separator())

        if serverManager.uiState.isRunningOrTransitioning {
            let unloadItem = NSMenuItem(title: "Unload Model", action: #selector(menuUnloadModel), keyEquivalent: "")
            unloadItem.target = self
            unloadItem.isEnabled = !serverManager.isActionInFlight
            menu.addItem(unloadItem)

            let reloadItem = NSMenuItem(title: "Reload Model", action: #selector(menuReloadModel), keyEquivalent: "")
            reloadItem.target = self
            reloadItem.isEnabled = !serverManager.isActionInFlight
            menu.addItem(reloadItem)
        } else {
            let loadItem = NSMenuItem(title: "Load Model", action: #selector(menuLoadModel), keyEquivalent: "")
            loadItem.target = self
            loadItem.isEnabled = !serverManager.isActionInFlight
            menu.addItem(loadItem)
        }

        menu.addItem(.separator())

        let openChatItem = NSMenuItem(title: "Open Chat", action: #selector(menuOpenChat), keyEquivalent: "")
        openChatItem.target = self
        openChatItem.isEnabled = serverManager.config.ui && serverManager.uiState.isReadyOrBusy
        menu.addItem(openChatItem)

        let copyAPIItem = NSMenuItem(title: "Copy API URL", action: #selector(menuCopyAPIURL), keyEquivalent: "")
        copyAPIItem.target = self
        menu.addItem(copyAPIItem)

        menu.addItem(.separator())

        let settingsItem = NSMenuItem(title: "Settings…", action: #selector(menuOpenSettings), keyEquivalent: ",")
        settingsItem.target = self
        menu.addItem(settingsItem)

        let logsItem = NSMenuItem(title: "View Logs…", action: #selector(menuOpenLogs), keyEquivalent: "")
        logsItem.target = self
        menu.addItem(logsItem)

        let setupItem = NSMenuItem(title: "Setup…", action: #selector(menuOpenOnboarding), keyEquivalent: "")
        setupItem.target = self
        menu.addItem(setupItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "Quit LookAtMyQuant-6", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu
        statusItem.button?.performClick(nil)
    }

    func menuDidClose(_ menu: NSMenu) {
        statusItem.menu = nil
    }

    @objc private func menuLoadModel() {
        Task { await serverManager.loadModel() }
    }

    @objc private func menuUnloadModel() {
        Task { await serverManager.unloadModel() }
    }

    @objc private func menuReloadModel() {
        Task { await serverManager.reloadModel() }
    }

    @objc private func menuOpenChat() {
        serverManager.openChatInBrowser()
    }

    @objc private func menuCopyAPIURL() {
        serverManager.copyAPIURL()
    }

    @objc private func menuOpenSettings() {
        showSettingsWindow(tab: .general)
    }

    @objc private func menuOpenLogs() {
        showSettingsWindow(tab: .logs)
    }

    @objc private func menuOpenOnboarding() {
        showOnboardingWindow()
    }

    @objc private func menuQuit() {
        quitApplication()
    }

    private func quitApplication() {
        closePopover()
        NSApp.terminate(nil)
    }

    // MARK: - Dedicated Windows (LSUIElement Foreground Activation)

    func showOnboardingWindow() {
        if let existing = onboardingWindowController?.window {
            activateAndPresent(existing)
            return
        }

        let view = OnboardingView(serverManager: serverManager) { [weak self] in
            self?.onboardingWindowController?.close()
            self?.onboardingWindowController = nil
        }
        let hosting = NSHostingController(rootView: view)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 580, height: 560),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        window.title = "LookAtMyQuant-6 Setup"
        window.contentViewController = hosting
        window.isReleasedWhenClosed = false
        window.center()

        let controller = NSWindowController(window: window)
        onboardingWindowController = controller
        activateAndPresent(window)
    }

    func showSettingsWindow(tab: SettingsTab = .general) {
        settingsNav.selectedTab = tab
        if let existing = settingsWindowController?.window {
            activateAndPresent(existing)
            return
        }

        let view = SettingsView(
            serverManager: serverManager,
            loginItemManager: loginItemManager,
            navModel: settingsNav,
            openOnboarding: { [weak self] in
                self?.showOnboardingWindow()
            }
        )
        let hosting = NSHostingController(rootView: view)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 540),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "LookAtMyQuant-6 Settings"
        window.contentViewController = hosting
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 620, height: 480)
        window.center()

        let controller = NSWindowController(window: window)
        settingsWindowController = controller
        activateAndPresent(window)
    }

    private func activateAndPresent(_ window: NSWindow) {
        NSApp.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
    }

    // MARK: - Main Menu (enables Cmd+C/V/A/W/Q in LSUIElement windows)

    private func installMinimalMainMenu() {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        let settingsItem = NSMenuItem(title: "Settings…", action: #selector(menuOpenSettings), keyEquivalent: ",")
        settingsItem.target = self
        appMenu.addItem(settingsItem)
        appMenu.addItem(.separator())
        let quitItem = NSMenuItem(title: "Quit LookAtMyQuant-6", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        appMenu.addItem(quitItem)
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
    }
}
