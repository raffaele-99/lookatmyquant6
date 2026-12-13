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
            Section("Startup") {
                Toggle("Open at Login", isOn: Binding(
                    get: { loginItemManager.isEnabled },
                    set: { enabled in
                        let ok = loginItemManager.setEnabled(enabled)
                        serverManager.config.startOnLogin = ok ? enabled : loginItemManager.isEnabled
                        serverManager.saveConfig()
                        Task { await serverManager.syncLaunchAgentConfig() }
                    }
                ))

                if loginItemManager.status == .requiresApproval {
                    HStack {
                        Text("Requires approval in System Settings.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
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

                Toggle("Load model when app opens", isOn: Binding(
                    get: { serverManager.config.autoStartServer },
                    set: { value in
                        serverManager.config.autoStartServer = value
                        serverManager.saveConfig()
                    }
                ))

                Toggle("Keep server running in background", isOn: Binding(
                    get: { serverManager.config.keepRunningInBackground },
                    set: { enabled in
                        Task { await serverManager.setKeepRunningInBackground(enabled) }
                    }
                ))
            }

            Section("Server") {
                LabeledContent("Host") {
                    TextField("127.0.0.1", text: $hostText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 160)
                        .onSubmit { commitNetworkSettings() }
                }

                LabeledContent("Port") {
                    HStack(spacing: 8) {
                        TextField(String(AppConfig.defaultPort), text: $portText)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 90)
                            .onSubmit { commitNetworkSettings() }
                        Button("Apply") { commitNetworkSettings() }
                            .controlSize(.small)
                    }
                }

                Toggle("Browser Chat UI", isOn: Binding(
                    get: { serverManager.config.ui },
                    set: { value in
                        serverManager.config.ui = value
                        serverManager.saveConfig()
                    }
                ))
            }

            Section("CLI") {
                LabeledContent("lamq6") {
                    HStack(spacing: 8) {
                        if let exec = serverManager.discoveredExecutable {
                            Text(exec.path)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        } else {
                            Text("Not found")
                                .font(.caption)
                                .foregroundStyle(.red)
                        }
                        Button("Choose…") { chooseExecutable() }
                            .controlSize(.small)
                        if serverManager.config.lamq6Bin != nil {
                            Button("Auto") {
                                serverManager.config.lamq6Bin = nil
                                serverManager.saveConfig()
                            }
                            .controlSize(.small)
                        }
                    }
                }

                HStack {
                    Spacer()
                    Button("Run Setup…") {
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
