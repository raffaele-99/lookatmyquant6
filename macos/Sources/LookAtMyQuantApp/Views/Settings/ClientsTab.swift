import LookAtMyQuantCore
import SwiftUI

struct ClientsTab: View {
    @ObservedObject var serverManager: ServerManager

    private var snippets: [ClientSnippet] {
        let modelId = serverManager.serverStatus?.modelId ?? serverManager.config.effectiveServedModelId
        return ClientSnippets.all(
            host: serverManager.config.host,
            port: serverManager.config.port,
            modelId: modelId
        )
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Connect Coding Agents & Apps")
                            .font(.headline)
                        Text("Base URL: \(serverManager.config.apiBaseURLString)")
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    CopyConfirmationButton(label: "Copy API URL") {
                        serverManager.copyAPIURL()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }

                ForEach(snippets) { snippet in
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Label(snippet.title, systemImage: snippet.iconName)
                                .font(.subheadline.weight(.semibold))
                            Text("· \(snippet.subtitle)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            if snippet.id == "browser-chat" {
                                Button("Open") {
                                    serverManager.openChatInBrowser()
                                }
                                .controlSize(.small)
                            }
                            CopyConfirmationButton(label: "Copy") {
                                serverManager.copyToPasteboard(snippet.code, notice: "Copied \(snippet.title) snippet")
                            }
                            .controlSize(.small)
                        }

                        Text(snippet.code)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.black.opacity(0.06), in: RoundedRectangle(cornerRadius: 6, style: .continuous))

                        if let note = snippet.note {
                            Text(note)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(12)
                    .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }
            .padding(20)
        }
    }
}
