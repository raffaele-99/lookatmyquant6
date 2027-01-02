import AnvilCore
import SwiftUI

public struct MenuBarPopoverView: View {
    @Bindable private var state: AnvilAppState
    private let onDismiss: () -> Void
    @State private var copiedURL = false

    public init(state: AnvilAppState, onDismiss: @escaping () -> Void) {
        self.state = state
        self.onDismiss = onDismiss
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text(state.activeModelDisplayName)
                    .font(.headline)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(state.activeModelDisplayName)
                Spacer(minLength: 0)
                ServerStatusLabel(state: state)
                    .fixedSize()
            }

            if let status = state.serverStatus, status.phase == .ready {
                HStack(spacing: 8) {
                    metric("Decode", status.lastGenerationTps.map(AnvilFormatting.tokensPerSecond))
                    metric("GPU Memory", status.memory.map { AnvilFormatting.bytes($0.activeBytes) })
                    metric("Swap", status.systemMemory.map { AnvilFormatting.bytes($0.swapUsedBytes) })
                }
            }

            storage
            Divider()
            commands
            Divider()
            footer
        }
        .padding(16)
        .frame(width: AnvilTheme.popoverWidth)
        .tint(AnvilTheme.accent)
        .task(id: copiedURL) {
            guard copiedURL else { return }
            try? await Task.sleep(for: .seconds(1.5))
            if !Task.isCancelled { copiedURL = false }
        }
    }

    private func metric(_ title: String, _ value: String?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.callout)
                .foregroundStyle(.secondary)
            Text(value ?? "—")
                .font(.callout.monospaced().weight(.medium))
                .lineLimit(1)
                .minimumScaleFactor(0.85)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var storage: some View {
        if let warning = state.storageGuard.userMessage {
            Label(warning, systemImage: "externaldrive.badge.exclamationmark")
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
        } else if !state.showOnboarding {
            let path = state.configuration.promptCacheDir
            Button {
                state.selectedSection = .storage
                state.onOpenMainWindow?()
            } label: {
                HStack {
                    Text("Disk Prompt Cache")
                    Spacer()
                    Text(path.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "Off")
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Image(systemName: "chevron.right").font(.caption)
                }
                .font(.callout)
                .foregroundStyle(.secondary)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(path ?? "Open Storage to choose a cache folder")
        }
        if let dispatches = state.serverStatus?.aneDispatches, dispatches > 0 {
            LabeledContent("ANE Dispatches", value: dispatches.formatted())
                .font(.callout.monospacedDigit())
        }
    }

    private var commands: some View {
        VStack(alignment: .leading, spacing: 2) {
            if state.showOnboarding {
                command("Continue Setup…", icon: "arrow.right.circle") { state.onOpenMainWindow?() }
            } else {
                command("Switch Model…", icon: "arrow.triangle.2.circlepath", shortcut: "⌘K") {
                    onDismiss()
                    state.onOpenMainWindow?()
                    state.showQuickSwitcher = true
                }
            }

            command(copiedURL ? "Copied" : "Copy API URL", icon: copiedURL ? "checkmark" : "doc.on.doc") {
                state.copyToClipboard(state.configuration.apiBaseURLString)
                copiedURL = true
            }
            .help(state.configuration.apiBaseURLString)

            if state.isServerReachable {
                let unloaded = state.serverStatus?.phase == .unloaded
                command(unloaded ? "Load Model" : "Reload Model", icon: "arrow.clockwise", shortcut: "⌘R") {
                    Task { await state.reloadServer() }
                }
                .disabled(!state.storageGuard.isOK || state.isPerformingAction)

                if !unloaded {
                    command("Unload Model", icon: "eject") {
                        Task { await state.unloadModel() }
                    }
                    .disabled(state.isPerformingAction)
                }
            }

            if state.isServerRunning {
                command("Stop Server", icon: "stop.fill") {
                    Task { await state.stopServer() }
                }
                .disabled(state.isPerformingAction)
            } else if !state.showOnboarding && (state.needsDownloadFolder || !state.storageGuard.isOK) {
                command("Review Storage…", icon: "externaldrive") {
                    state.selectedSection = .storage
                    state.onOpenMainWindow?()
                }
            } else if !state.showOnboarding {
                command(state.requiresDownload ? "Download and Start" : "Start Server", icon: "play.fill") {
                    Task {
                        await state.startServer()
                        if state.bannerMessage != nil { state.onOpenMainWindow?() }
                    }
                }
                .disabled(!state.storageGuard.isOK || state.isPerformingAction)
            }
        }
    }

    private func command(
        _ title: String,
        icon: String,
        shortcut: String? = nil,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon)
                    .frame(width: 16)
                    .foregroundStyle(.tint)
                    .accessibilityHidden(true)
                Text(title)
                Spacer()
                if let shortcut {
                    Text(shortcut)
                        .foregroundStyle(.secondary)
                        .accessibilityHidden(true)
                }
            }
            .padding(.vertical, 5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var footer: some View {
        HStack(spacing: 10) {
            Button {
                state.onOpenMainWindow?()
            } label: {
                Text("Open \(AnvilPaths.appName)")
                    .frame(maxWidth: .infinity)
            }
            Button("Settings…", systemImage: "gearshape") {
                state.onOpenSettings?()
            }
            .labelStyle(.iconOnly)
            .help("Settings")
            Button("Quit Anvil", systemImage: "power") {
                state.onRequestQuit?()
            }
            .labelStyle(.iconOnly)
            .help("Quit Anvil")
        }
    }
}
