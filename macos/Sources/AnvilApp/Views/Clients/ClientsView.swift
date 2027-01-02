import AnvilCore
import SwiftUI

public struct ClientsView: View {
    let state: AnvilAppState
    @State private var selectedClient: String?
    @State private var copiedValue: String?
    @State private var showSharing = false

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        AnvilPage(title: "Clients", subtitle: "Connect an app to your model on this Mac.") {
            endpoint
            clientConfiguration
            tailscale
        }
        .task(id: copiedValue) {
            guard copiedValue != nil else { return }
            try? await Task.sleep(for: .seconds(1.5))
            if !Task.isCancelled { copiedValue = nil }
        }
    }

    private var endpoint: some View {
        VStack(alignment: .leading, spacing: 16) {
            AnvilSectionHeader("Local API", systemImage: "link") {
                if state.isProbing { ProgressView().controlSize(.small) }
                Button("Test Connection") { Task { await state.probeConnection() } }
                    .disabled(state.isProbing)
            }
            Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 12) {
                endpointRow("Base URL", value: state.configuration.apiBaseURLString)
                endpointRow("Model ID", value: state.activeServedModelId)
            }
            if let probe = state.lastProbeResult {
                Divider()
                probeResult(probe)
            } else if !state.isServerRunning {
                Text("You can copy these settings now. Start the server before sending a request.")
                    .foregroundStyle(.secondary)
            }
        }
        .anvilReadingCard()
    }

    private func endpointRow(_ title: String, value: String) -> some View {
        GridRow {
            Text(title).foregroundStyle(.secondary)
            Text(value)
                .font(.body.monospaced())
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            copyButton(title, value: value)
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
        }
    }

    @ViewBuilder
    private func probeResult(_ probe: ModelsProbeResult) -> some View {
        if probe.isReachable {
            HStack(spacing: 12) {
                Label("Connected", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(AnvilTheme.statusReady)
                if let latency = probe.latencyMs {
                    Text(AnvilFormatting.milliseconds(latency)).monospacedDigit()
                }
                Spacer()
                if probe.modelIds.isEmpty {
                    Text("No models loaded")
                } else if probe.modelIds != [state.activeServedModelId] {
                    Text(probe.modelIds.joined(separator: ", ")).textSelection(.enabled)
                }
            }
        } else {
            HStack {
                Label(state.isServerRunning ? probe.errorMessage ?? "Connection failed" : "The server is stopped.",
                      systemImage: "exclamationmark.circle")
                    .textSelection(.enabled)
                Spacer()
                Button(state.isServerRunning ? "View Logs" : "Go to Overview") {
                    state.selectedSection = state.isServerRunning ? .logs : .overview
                }
            }
        }
    }

    @ViewBuilder
    private var clientConfiguration: some View {
        let bundledPiExt = Bundle.main.resourceURL?
            .appendingPathComponent("pi-anvil.mjs", isDirectory: false)
            .path
        let resolvedPiExt = bundledPiExt.flatMap { FileManager.default.fileExists(atPath: $0) ? $0 : nil }
        let snippets = ClientSnippets.all(
            host: state.configuration.host,
            port: state.configuration.port,
            modelId: state.activeServedModelId,
            contextLength: state.serverStatus?.contextLength ?? state.configuration.context,
            piExtensionPath: resolvedPiExt
        )
        if let current = snippets.first(where: { $0.id == selectedClient }) ?? snippets.first {
            VStack(alignment: .leading, spacing: 14) {
                AnvilSectionHeader("Client Setup", systemImage: current.iconName) {
                    Picker("Client", selection: Binding(
                        get: { current.id }, set: { selectedClient = $0 }
                    )) {
                        ForEach(snippets) { snippet in
                            Text(snippet.title).tag(snippet.id)
                        }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                Text(current.note ?? instructions(for: current))
                    .foregroundStyle(.secondary)
                ScrollView(.horizontal) {
                    Text(current.code)
                        .font(.body.monospaced())
                        .lineSpacing(5)
                        .textSelection(.enabled)
                        .fixedSize()
                        .padding(16)
                }
                .id(current.id)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(AnvilTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 12))
                HStack {
                    Text(current.subtitle)
                        .font(.callout.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                    Spacer()
                    copyButton("Snippet", value: current.code)
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                }
            }
            .anvilReadingCard()
        }
    }

    private func instructions(for client: ClientSnippet) -> String {
        switch client.id {
        case "claude-code": "Run this command in Terminal to open Claude Code with your model."
        case "codex-cli": "Add these settings to your Codex configuration file."
        case "curl": "Run this command in Terminal to send a test request."
        default: "Use this example with the \(client.title)."
        }
    }

    private var tailscale: some View {
        let service = state.tailscaleState
        return DisclosureGroup(isExpanded: $showSharing) {
            VStack(alignment: .leading, spacing: 14) {
                if service.isServing, let url = service.serveURL {
                    HStack {
                        Text(url).font(.body.monospaced()).textSelection(.enabled)
                        Spacer()
                        copyButton("HTTPS URL", value: url).labelStyle(.iconOnly)
                    }
                } else {
                    Text("Tailscale Serve lets devices on your private network connect to this server.")
                        .foregroundStyle(.secondary)
                }
                HStack {
                    if !service.installed {
                        Text("Install the Tailscale command line tool to enable sharing.")
                    } else if !service.running {
                        Text("Connect to Tailscale to enable sharing.")
                    } else {
                        Toggle("Share with Tailscale", isOn: Binding(
                            get: { state.tailscaleState.isServing },
                            set: { enabled in Task { await state.setTailscaleServe(enabled: enabled) } }
                        ))
                        .toggleStyle(.switch)
                        if let name = service.nodeDNSName, !service.isServing {
                            Text(name).foregroundStyle(.secondary).textSelection(.enabled)
                        }
                    }
                    Spacer()
                    Button("Refresh", systemImage: "arrow.clockwise") { Task { await state.refreshTailscaleState() } }
                        .labelStyle(.iconOnly)
                        .help("Refresh Tailscale")
                }
                .disabled(state.isUpdatingTailscale)
            }
            .padding(.top, 12)
        } label: {
            AnvilSectionHeader("Tailscale Serve", systemImage: "network") {
                Text(service.isServing ? "Sharing" : "Off")
                    .foregroundStyle(service.isServing ? AnvilTheme.statusReady : .secondary)
            }
        }
        .anvilReadingCard()
    }

    private func copyButton(_ title: String, value: String) -> some View {
        let copied = copiedValue == value
        return Button {
            state.copyToClipboard(value)
            copiedValue = value
        } label: {
            Label(copied ? "Copied" : "Copy \(title)", systemImage: copied ? "checkmark" : "doc.on.doc")
        }
        .help(copied ? "Copied" : "Copy \(title)")
    }
}
