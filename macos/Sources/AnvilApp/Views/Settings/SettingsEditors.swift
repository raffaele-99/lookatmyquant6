import AnvilCore
import AppKit
import Darwin
import SwiftUI

struct ConnectionEditor: View {
    let state: AnvilAppState
    @Environment(\.dismiss) private var dismiss
    @State private var host: String
    @State private var port: String
    @State private var saving = false

    init(state: AnvilAppState) {
        self.state = state
        _host = State(initialValue: state.configuration.host)
        _port = State(initialValue: String(state.configuration.port))
    }

    private var address: String {
        let value = host.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? AnvilConfiguration.defaultHost : value
    }

    private var portNumber: Int? {
        guard let number = Int(port.trimmingCharacters(in: .whitespacesAndNewlines)),
              (1...65535).contains(number) else { return nil }
        return number
    }

    private var issue: String? {
        var ipv4 = in_addr()
        var ipv6 = in6_addr()
        let literal = address.hasPrefix("[") && address.hasSuffix("]") ? String(address.dropFirst().dropLast()) : address
        if address != "localhost" && inet_pton(AF_INET, address, &ipv4) != 1 && inet_pton(AF_INET6, literal, &ipv6) != 1 {
            return "Enter localhost or an IP address without a port."
        }
        if portNumber == nil { return "Enter a port from 1 to 65535." }
        return nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Host and Port").font(.title2.bold())
            HStack(spacing: 14) {
                VStack(alignment: .leading) {
                    Text("Host")
                    TextField("Host", text: $host, prompt: Text(AnvilConfiguration.defaultHost))
                }
                VStack(alignment: .leading) {
                    Text("Port")
                    TextField("Port", text: $port).frame(width: 84)
                }
            }
            .textFieldStyle(.roundedBorder)
            .labelsHidden()
            if let issue {
                Text(issue).foregroundStyle(AnvilTheme.statusError)
            } else if state.isServerRunning {
                Text("Applying this change restarts the server and interrupts active requests.")
            } else {
                Text("Use 127.0.0.1 to accept connections only from this Mac. Other devices require an API key.")
                    .foregroundStyle(.secondary)
            }
            HStack {
                Button("Use Defaults") {
                    host = AnvilConfiguration.defaultHost
                    port = String(AnvilConfiguration.defaultPort)
                }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(state.isServerRunning ? "Apply and Restart" : "Apply") { apply() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(issue != nil || state.isPerformingAction ||
                              (address == state.configuration.host && portNumber == state.configuration.port))
            }
        }
        .padding(24)
        .controlSize(.large)
        .frame(width: 470)
        .disabled(saving)
    }

    private func apply() {
        guard let portNumber, issue == nil, !saving else { return }
        saving = true
        let restart = state.isServerRunning
        state.configuration.host = address
        state.configuration.port = portNumber
        Task {
            if await state.saveConfiguration() {
                if restart { await state.reloadServer() }
                await state.refreshTailscaleState()
            }
            saving = false
            dismiss()
        }
    }
}

struct ExecutableEditor: View {
    let state: AnvilAppState
    @Environment(\.dismiss) private var dismiss
    @State private var path: String

    init(state: AnvilAppState) {
        self.state = state
        _path = State(initialValue: state.configuration.anvilBin ?? "")
    }

    private var valid: Bool {
        path.isEmpty || ExecutableLocator.isExecutable(at: AnvilPaths.expandPath(path))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Command Line Tool").font(.title2.bold())
            Text("Anvil uses its built-in tool automatically. Choose a different executable to override it.")
                .foregroundStyle(.secondary)
            HStack {
                TextField("Executable", text: $path, prompt: Text("Automatic"))
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                Button("Choose…") {
                    let panel = NSOpenPanel()
                    panel.title = "Choose the anvil executable"
                    panel.prompt = "Choose"
                    if panel.runModal() == .OK, let url = panel.url {
                        path = url.standardizedFileURL.path
                    }
                }
            }
            if !valid {
                Text("Choose an executable file.").foregroundStyle(AnvilTheme.statusError)
            } else if let tool = state.executableDiscovery {
                Text((tool.path as NSString).abbreviatingWithTildeInPath)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
            HStack {
                Button("Use Automatic") { path = "" }.disabled(path.isEmpty)
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") {
                    Task {
                        await state.updateAnvilBinPath(path)
                        dismiss()
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!valid || path == (state.configuration.anvilBin ?? ""))
            }
        }
        .padding(24)
        .controlSize(.large)
        .frame(width: 470)
    }
}
