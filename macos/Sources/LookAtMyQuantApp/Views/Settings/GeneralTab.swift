import AppKit
import LookAtMyQuantCore
import SwiftUI

struct GeneralTab: View {
    @ObservedObject var serverManager: ServerManager
    @ObservedObject var loginItemManager: LoginItemManager
    let openOnboarding: () -> Void

    @State private var portText: String = ""
    @State private var hostText: String = ""

    var body: some View {
        Form {
            Section("Startup & Background Service") {
                Toggle("Start Menu Bar App at Login", isOn: Binding(
                    get: { loginItemManager.isEnabled },
                    set: { enabled in
                        let ok = loginItemManager.setEnabled(enabled)
                        serverManager.config.startOnLogin = ok ? enabled : loginItemManager.isEnabled
                        serverManager.saveConfig()
                        Task { await serverManager.syncLaunchAgentConfig() }
                    }
                ))

                HStack {
                    Text("Login item status: \(loginItemManager.statusDescription)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    if loginItemManager.status == .requiresApproval {
                        Button("Open Login Items…") {
                            loginItemManager.openLoginItemsSettings()
                        }
                        .controlSize(.small)
                    }
                }
                if let err = loginItemManager.lastError {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.orange)
                }

                Toggle("Auto-start server when app launches", isOn: Binding(
                    get: { serverManager.config.autoStartServer },
                    set: { value in
                        serverManager.config.autoStartServer = value
                        serverManager.saveConfig()
                    }
                ))

                Toggle("Keep server running in background (LaunchAgent)", isOn: Binding(
                    get: { serverManager.config.keepRunningInBackground },
                    set: { enabled in
                        Task { await serverManager.setKeepRunningInBackground(enabled) }
                    }
                ))

                HStack {
                    Text("Delegates to `lamq6 service` (\(AppPaths.launchAgentLabel)) so CLI and Menu Bar App share one instance.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    MetricChipView(
                        text: serverManager.isLaunchAgentLoaded ? "LaunchAgent Loaded" : "App-Managed",
                        tint: serverManager.isLaunchAgentLoaded ? .blue : .secondary
                    )
                }
            }

            Section("HTTP Server") {
                HStack {
                    Text("Host")
                    Spacer()
                    TextField("127.0.0.1", text: $hostText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 160)
                        .onSubmit { commitNetworkSettings() }
                }

                HStack {
                    Text("Port")
                    Spacer()
                    TextField("8080", text: $portText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 100)
                        .onSubmit { commitNetworkSettings() }
                    Button("Apply") { commitNetworkSettings() }
                        .controlSize(.small)
                }

                Toggle("Enable built-in Browser Chat UI (--ui)", isOn: Binding(
                    get: { serverManager.config.ui },
                    set: { value in
                        serverManager.config.ui = value
                        serverManager.saveConfig()
                    }
                ))
            }

            Section("lamq6 Executable") {
                HStack(alignment: .center, spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        if let exec = serverManager.discoveredExecutable {
                            Text(exec.path)
                                .font(.caption.monospaced())
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Text("Detected via \(exec.source)")
                                .font(.caption2)
                                .foregroundStyle(.green)
                        } else {
                            Text("Not found")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.red)
                            Text("Install LookAtMyQuant-6 (`uv pip install -e .`) or choose the `lamq6` binary manually.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("Choose…") { chooseExecutable() }
                    if serverManager.config.lamq6Bin != nil {
                        Button("Auto-Detect") {
                            serverManager.config.lamq6Bin = nil
                            serverManager.saveConfig()
                        }
                    }
                }
            }

            Section("Setup") {
                HStack {
                    Text("Shared config: \(AppPaths.configFileURL().path)")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Button("Run Setup Wizard…") {
                        openOnboarding()
                    }
                }
            }
        }
        .formStyle(.grouped)
        .onAppear {
            hostText = serverManager.config.host
            portText = String(serverManager.config.port)
        }
    }

    private func commitNetworkSettings() {
        let trimmedHost = hostText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedHost.isEmpty {
            serverManager.config.host = trimmedHost
        }
        if let parsedPort = Int(portText.trimmingCharacters(in: .whitespacesAndNewlines)),
           (1...65535).contains(parsedPort)
        {
            serverManager.config.port = parsedPort
        } else {
            portText = String(serverManager.config.port)
        }
        serverManager.saveConfig()
    }

    private func chooseExecutable() {
        let panel = NSOpenPanel()
        panel.title = "Choose lamq6 Executable"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.showsHiddenFiles = true
        if panel.runModal() == .OK, let url = panel.url {
            serverManager.config.lamq6Bin = url.path
            serverManager.saveConfig()
        }
    }
}
