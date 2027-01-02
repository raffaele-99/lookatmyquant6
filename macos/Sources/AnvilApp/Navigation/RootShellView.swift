import AnvilCore
import SwiftUI

public struct RootShellView: View {
    @Bindable private var state: AnvilAppState

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        NavigationSplitView {
            List(NavigationSection.allCases, selection: $state.selectedSection) { section in
                Label(section.title, systemImage: section.systemImage)
                    .font(.system(size: 14, weight: state.selectedSection == section ? .medium : .regular))
                    .padding(.vertical, 5)
                    .tag(section)
                    .help("\(section.title) (⌘\(section.shortcutDigit))")
            }
            .listStyle(.sidebar)
            .safeAreaInset(edge: .bottom, spacing: 0) { sidebarFooter }
            .navigationSplitViewColumnWidth(min: 174, ideal: AnvilTheme.sidebarWidth, max: 244)
        } detail: {
            detailView
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(AnvilTheme.canvas)
                .safeAreaInset(edge: .top, spacing: 0) {
                    if let message = state.storageGuard.userMessage {
                        banner(.warning, "Check Storage", message)
                    } else if let notice = state.bannerMessage {
                        banner(notice.tone, notice.title, notice.detail, dismissible: true)
                    }
                }
                .navigationTitle(AnvilPaths.appName)
                .toolbar { serverToolbar }
                .task(id: state.selectedSection) {
                    switch state.selectedSection {
                    case .overview, .chat: break
                    case .logs: await state.refreshLogsNow()
                    case .storage: await state.refreshStorageSnapshot()
                    case .models: await state.refreshLocalDownloadStatuses()
                    case .clients: await state.refreshTailscaleState()
                    }
                }
        }
        .navigationSplitViewStyle(.balanced)
        .sheet(isPresented: $state.showQuickSwitcher) {
            QuickSwitcherSheet(state: state)
        }
        .sheet(isPresented: $state.showOnboarding) {
            OnboardingView(state: state)
        }
    }

    private var sidebarFooter: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 5) {
                ServerStatusLabel(state: state)
                Text(state.activeModelFamily.shortName)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .help(state.activeModelDisplayName)
            }
            Divider()
            HStack {
                Button("Settings", systemImage: "gearshape") { state.onOpenSettings?() }
                    .help("Settings (⌘,)")
                Spacer()
                Button("About Anvil", systemImage: "info.circle") { state.onOpenAbout?() }
                    .labelStyle(.iconOnly)
                    .help("About Anvil")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.primary)
        }
        .padding(18)
    }

    @ToolbarContentBuilder
    private var serverToolbar: some ToolbarContent {
        ToolbarItem(placement: .primaryAction) {
            Button("Switch Model", systemImage: "arrow.triangle.2.circlepath") {
                state.showQuickSwitcher = true
            }
            .labelStyle(.titleAndIcon)
            .help("Switch Model (⌘K)")
        }
        if state.isServerRunning || (state.selectedSection != .overview && state.selectedSection != .chat) {
            if #available(macOS 26, *) {
                ToolbarSpacer(.fixed, placement: .primaryAction)
            }
            ToolbarItemGroup(placement: .primaryAction) {
                if state.isServerRunning {
                    Button("Reload Model", systemImage: "arrow.clockwise") {
                        Task { await state.reloadServer() }
                    }
                    .help("Reload Model (⌘R)")
                    .disabled(state.isPerformingAction || !state.storageGuard.isOK)
                }
                if state.isServerRunning {
                    Button("Stop", systemImage: "stop.fill") {
                        Task { await state.stopServer() }
                    }
                    .labelStyle(.titleAndIcon)
                    .disabled(state.isPerformingAction)
                } else if state.storageGuard.isOK && state.needsDownloadFolder {
                    if state.selectedSection != .storage {
                        Button("Choose Download Folder", systemImage: "folder") {
                            state.selectedSection = .storage
                        }
                        .labelStyle(.titleAndIcon)
                    }
                } else if state.storageGuard.isOK {
                    Button(state.requiresDownload ? "Download and Start" : "Start", systemImage: "play.fill") {
                        Task { await state.startServer() }
                    }
                    .labelStyle(.titleAndIcon)
                    .disabled(state.isPerformingAction)
                }
            }
        }
    }

    @ViewBuilder
    private var detailView: some View {
        switch state.selectedSection {
        case .overview: OverviewView(state: state)
        case .models: ModelsView(state: state)
        case .storage: StorageView(state: state)
        case .clients: ClientsView(state: state)
        case .logs: LogsView(state: state)
        case .chat: ChatView(state: state)
        }
    }

    private func banner(_ tone: BannerTone, _ title: String, _ detail: String?, dismissible: Bool = false) -> some View {
        HStack(spacing: 12) {
            Image(systemName: tone == .info ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                .font(.title3)
                .foregroundStyle(tone == .error ? AnvilTheme.statusError :
                                 tone == .warning ? AnvilTheme.statusWarning : AnvilTheme.statusReady)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).fontWeight(.semibold)
                if let detail {
                    Text(detail).foregroundStyle(.secondary).textSelection(.enabled)
                }
            }
            Spacer(minLength: 4)
            if dismissible {
                Button("Dismiss", systemImage: "xmark") { state.clearBanner() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
            } else if state.selectedSection != .storage {
                Button("Open Storage") { state.selectedSection = .storage }
            }
        }
        .padding(.horizontal, AnvilTheme.contentPadding)
        .padding(.vertical, 12)
        .background(.regularMaterial)
    }
}

struct ServerStatusLabel: View {
    let state: AnvilAppState

    var body: some View {
        HStack(spacing: 7) {
            Circle()
                .fill(state.statusDotColor)
                .frame(width: 8, height: 8)
                .accessibilityHidden(true)
            Text(state.statusLabel)
                .fontWeight(.medium)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Server \(state.statusLabel)")
    }
}
