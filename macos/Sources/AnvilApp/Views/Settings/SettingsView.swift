import AnvilCore
import AppKit
import SwiftUI

public struct SettingsView: View {
    let state: AnvilAppState
    @State private var editingServer = false
    @State private var editingTool = false

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                startup
                server
                files
                HStack {
                    Button("Run Setup…") {
                        state.showQuickSwitcher = false
                        state.showOnboarding = true
                        state.onOpenMainWindow?()
                    }
                    Spacer()
                    Button("About Anvil") { state.onOpenAbout?() }
                        .buttonStyle(.link)
                }
                .padding(.horizontal, 6)
                if let notice = state.bannerMessage, notice.tone != .info {
                    Text(notice.detail ?? notice.title)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
            }
            .padding(24)
        }
        .background(AnvilTheme.canvas)
        .sheet(isPresented: $editingServer) {
            ConnectionEditor(state: state)
        }
        .sheet(isPresented: $editingTool) {
            ExecutableEditor(state: state)
        }
    }

    private var startup: some View {
        VStack(alignment: .leading, spacing: 13) {
            AnvilSectionHeader("Startup", systemImage: "power")
            setting("Open Anvil at login", isOn: Binding(
                get: { state.configuration.startOnLogin },
                set: { enabled in Task { await state.setStartOnLogin(enabled) } }
            ))
            Divider()
            setting("Start the server when Anvil opens", isOn: preference(\.autoStartServer))
            Divider()
            setting("Keep the server running after quitting Anvil", isOn: preference(\.keepRunningInBackground))
            if state.isServerRunning {
                Text("Changes to background operation take effect the next time you start the server.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
        .anvilReadingCard()
    }

    private func setting(_ title: String, isOn: Binding<Bool>) -> some View {
        Toggle(isOn: isOn) {
            Text(title).frame(maxWidth: .infinity, alignment: .leading)
        }
        .toggleStyle(.switch)
    }

    private func preference(_ key: WritableKeyPath<AnvilConfiguration, Bool>) -> Binding<Bool> {
        Binding(
            get: { state.configuration[keyPath: key] },
            set: { value in
                state.configuration[keyPath: key] = value
                Task { await state.saveConfiguration() }
            }
        )
    }

    private var server: some View {
        VStack(alignment: .leading, spacing: 14) {
            AnvilSectionHeader("Server", systemImage: "server.rack")
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Host and Port")
                    Text(verbatim: "\(state.configuration.host):\(state.configuration.port)")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                Spacer()
                Button("Edit…") { editingServer = true }
            }
            Divider()
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Command Line Tool")
                    Text(toolSummary)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(state.executableDiscovery?.path ?? toolSummary)
                }
                Spacer()
                Button("Change…") { editingTool = true }
            }
        }
        .anvilReadingCard()
    }

    private var toolSummary: String {
        guard let tool = state.executableDiscovery else { return "Choose the anvil executable." }
        if tool.source == "App Bundle" { return "Included with Anvil" }
        return (tool.path as NSString).abbreviatingWithTildeInPath
    }

    private var files: some View {
        AnvilSectionHeader("Show in Finder", systemImage: "folder") {
            Button("Configuration") { state.revealInFinder(path: AnvilPaths.configFileURL().path) }
            Button("Logs") { state.revealInFinder(path: AnvilPaths.logsDirectory().path) }
        }
        .anvilReadingCard()
    }
}
