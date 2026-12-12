import LookAtMyQuantCore
import SwiftUI

struct ClientsTab: View {
    @ObservedObject var serverManager: ServerManager
    @State private var copiedId: String?

    private var activeModelId: String {
        if let modelId = serverManager.serverStatus?.modelId, !modelId.isEmpty {
            return modelId
        }
        if let customId = serverManager.config.modelId, !customId.isEmpty {
            return customId
        }
        return serverManager.config.model.split(separator: "/").last.map(String.init) ?? "qwen4"
    }

    var body: some View {
        let snippets = ClientSnippets.all(
            host: serverManager.config.host,
            port: serverManager.config.port,
            modelId: activeModelId
        )

        Form {
            ForEach(snippets) { snippet in
                Section {
                    ScrollView(.horizontal, showsIndicators: false) {
                        Text(snippet.code)
                            .font(.system(size: 11.5, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                } header: {
                    HStack {
                        Text(snippet.title)
                        Spacer()
                        if snippet.id == "browser-chat" {
                            Button("Open") {
                                serverManager.openChatInBrowser()
                            }
                            .controlSize(.small)
                            .disabled(!serverManager.config.ui || !serverManager.uiState.isReadyOrBusy)
                        }
                        Button(copiedId == snippet.id ? "Copied" : "Copy") {
                            serverManager.copyToPasteboard(snippet.code)
                            copiedId = snippet.id
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                                if copiedId == snippet.id {
                                    copiedId = nil
                                }
                            }
                        }
                        .controlSize(.small)
                    }
                }
            }
        }
        .formStyle(.grouped)
    }
}
