import AnvilCore
import AppKit
import Carbon.HIToolbox
import SwiftUI

/// Native macOS application delegate coordinating desktop window activation,
/// quiet `.accessory` menu bar companion transitions, native main menus, and clean shutdown.
@MainActor
public final class AppDelegate: NSObject, NSApplicationDelegate, NSPopoverDelegate {
    /// Shared observable state powering all desktop and menu bar surfaces.
    public let state = AnvilAppState()

    private var windowController: MainWindowController?
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?
    private var eventMonitor: Any?

    // MARK: - NSApplicationDelegate

    public func applicationDidFinishLaunching(_ notification: Notification) {
        installMainMenu()
        installStatusItem()

        let controller = MainWindowController(state: state) { [weak self] in
            self?.transitionToAccessoryMode()
        }
        self.windowController = controller

        wireStateCallbacks(controller: controller)
        let center = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.didMountNotification, NSWorkspace.didUnmountNotification, NSWorkspace.didRenameVolumeNotification] {
            center.addObserver(self, selector: #selector(volumesChanged), name: name, object: nil)
        }
        state.startMonitoring()

        if launchedQuietlyInBackground() {
            NSApp.setActivationPolicy(.accessory)
        } else {
            controller.showMainWindow()
        }
    }

    @objc private func volumesChanged() {
        state.refreshCheckpoints(restart: true)
        Task {
            await state.refreshStorageSnapshot()
            await state.refreshLocalDownloadStatuses()
        }
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            windowController?.showMainWindow()
        }
        return true
    }

    public func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // Keep the inference server and menu bar companion active when ordinary windows close.
        false
    }

    public func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        removePopoverDismissMonitor()
        Task {
            await state.handleApplicationWillTerminate()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    // MARK: - Status Item & Compact Popover

    private func installStatusItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = item.button {
            button.image = BrandBridge.menuBarImage(for: state.menuBarState)
            button.imagePosition = .imageOnly
            button.toolTip = AnvilPaths.appName
            button.target = self
            button.action = #selector(toggleMenuBarPopover(_:))
        }
        self.statusItem = item
    }

    @objc private func toggleMenuBarPopover(_ sender: Any?) {
        if let popover, popover.isShown {
            closePopover()
        } else {
            openPopover()
        }
    }

    private func openPopover() {
        guard let button = statusItem?.button else { return }

        let pop = NSPopover()
        pop.behavior = .transient
        pop.animates = true
        pop.delegate = self
        let host = NSHostingController(
            rootView: MenuBarPopoverView(
                state: state,
                onDismiss: { [weak self] in self?.closePopover() }
            )
        )

        host.sizingOptions = .preferredContentSize
        pop.contentViewController = host
        self.popover = pop
        state.isMenuBarPopoverOpen = true
        pop.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
        installPopoverDismissMonitor()
    }

    private func closePopover() {
        popover?.performClose(nil)
    }

    public func popoverDidClose(_ notification: Notification) {
        state.isMenuBarPopoverOpen = false
        popover?.contentViewController = nil
        popover = nil
        removePopoverDismissMonitor()
    }

    private func installPopoverDismissMonitor() {
        removePopoverDismissMonitor()
        eventMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.closePopover()
            }
        }
    }

    private func removePopoverDismissMonitor() {
        if let eventMonitor {
            NSEvent.removeMonitor(eventMonitor)
            self.eventMonitor = nil
        }
    }

    // MARK: - Activation Policy & State Wiring

    private func transitionToAccessoryMode() {
        if NSApp.activationPolicy() != .accessory {
            NSApp.setActivationPolicy(.accessory)
        }
    }

    private func wireStateCallbacks(controller: MainWindowController) {
        state.onMenuBarStateChange = { [weak self] glyphState in
            self?.statusItem?.button?.image = BrandBridge.menuBarImage(for: glyphState)
        }
        state.onOpenMainWindow = { [weak self] in
            self?.closePopover()
            controller.showMainWindow()
        }
        state.onOpenSettings = { [weak self] in
            self?.closePopover()
            controller.showSettingsWindow()
        }
        state.onOpenAbout = { [weak self] in
            self?.closePopover()
            controller.showAboutWindow()
        }
        state.onRequestQuit = {
            NSApp.terminate(nil)
        }
    }

    private func launchedQuietlyInBackground() -> Bool {
        if CommandLine.arguments.contains("--background") || CommandLine.arguments.contains("--menu-bar-only") {
            return true
        }
        guard let event = NSAppleEventManager.shared().currentAppleEvent,
              event.eventID == kAEOpenApplication
        else {
            return false
        }
        let propData = event.paramDescriptor(forKeyword: keyAEPropData)?.enumCodeValue
        return propData == OSType(keyAELaunchedAsLogInItem)
    }

    // MARK: - Native Menu Bar Construction

    private func installMainMenu() {
        let mainMenu = NSMenu(title: "MainMenu")

        // 1. App menu
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu(title: AnvilPaths.appName)
        appMenu.addItem(withTitle: "About \(AnvilPaths.appName)", action: #selector(menuOpenAbout), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Settings…", action: #selector(menuOpenSettings), keyEquivalent: ",")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide \(AnvilPaths.appName)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(
            withTitle: "Hide Others",
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h"
        )
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit \(AnvilPaths.appName)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // 2. File menu
        let fileMenuItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(withTitle: "New Chat", action: #selector(menuNewChat), keyEquivalent: "n")
        fileMenu.addItem(withTitle: "Open \(AnvilPaths.appName)", action: #selector(menuOpenMainWindow), keyEquivalent: "0")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileMenuItem.submenu = fileMenu
        mainMenu.addItem(fileMenuItem)

        // 3. Edit menu (native copy/paste/select-all in text fields)
        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // 4. View menu (⌘1–⌘6, ⌘L)
        let viewMenuItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(withTitle: "Overview", action: #selector(menuSelectOverview), keyEquivalent: "1")
        viewMenu.addItem(withTitle: "Models", action: #selector(menuSelectModels), keyEquivalent: "2")
        viewMenu.addItem(withTitle: "Storage", action: #selector(menuSelectStorage), keyEquivalent: "3")
        viewMenu.addItem(withTitle: "Clients", action: #selector(menuSelectClients), keyEquivalent: "4")
        viewMenu.addItem(withTitle: "Logs", action: #selector(menuSelectLogs), keyEquivalent: "5")
        viewMenu.addItem(withTitle: "Chat", action: #selector(menuSelectChat), keyEquivalent: "6")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Search Logs", action: #selector(menuSearchLogs), keyEquivalent: "l")
        viewMenuItem.submenu = viewMenu
        mainMenu.addItem(viewMenuItem)

        // 5. Server menu (⌘K, ⌘R)
        let serverMenuItem = NSMenuItem()
        let serverMenu = NSMenu(title: "Server")
        serverMenu.addItem(withTitle: "Switch Model…", action: #selector(menuOpenQuickSwitcher), keyEquivalent: "k")
        serverMenu.addItem(.separator())
        serverMenu.addItem(withTitle: "Reload Model", action: #selector(menuReloadServer), keyEquivalent: "r")
        serverMenu.addItem(withTitle: "Unload Model", action: #selector(menuUnloadModel), keyEquivalent: "")
        serverMenu.addItem(.separator())
        serverMenu.addItem(withTitle: "Copy API Base URL", action: #selector(menuCopyAPIURL), keyEquivalent: "")
        serverMenuItem.submenu = serverMenu
        mainMenu.addItem(serverMenuItem)

        // 6. Window menu
        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        windowMenu.addItem(.separator())
        windowMenu.addItem(withTitle: "Bring All to Front", action: #selector(NSApplication.arrangeInFront(_:)), keyEquivalent: "")
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
    }

    // MARK: - Menu Actions

    @objc private func menuOpenAbout() {
        windowController?.showAboutWindow()
    }

    @objc private func menuOpenSettings() {
        windowController?.showSettingsWindow()
    }

    @objc private func menuOpenMainWindow() {
        windowController?.showMainWindow()
    }

    @objc private func menuSelectOverview() {
        windowController?.navigate(to: .overview)
    }

    @objc private func menuSelectModels() {
        windowController?.navigate(to: .models)
    }

    @objc private func menuSelectStorage() {
        windowController?.navigate(to: .storage)
    }

    @objc private func menuSelectClients() {
        windowController?.navigate(to: .clients)
    }

    @objc private func menuSelectLogs() {
        windowController?.navigate(to: .logs)
    }

    @objc private func menuSelectChat() {
        windowController?.navigate(to: .chat)
    }

    @objc private func menuNewChat() {
        state.chat.clear()
        windowController?.navigate(to: .chat)
    }

    @objc private func menuSearchLogs() {
        windowController?.focusLogSearch()
    }

    @objc private func menuOpenQuickSwitcher() {
        windowController?.openQuickSwitcher()
    }

    @objc private func menuReloadServer() {
        Task { await state.reloadServer() }
    }

    @objc private func menuUnloadModel() {
        Task { await state.unloadModel() }
    }

    @objc private func menuCopyAPIURL() {
        state.copyToClipboard(state.configuration.apiBaseURLString)
    }
}
