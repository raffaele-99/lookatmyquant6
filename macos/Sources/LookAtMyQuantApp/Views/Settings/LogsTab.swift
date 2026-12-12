import LookAtMyQuantCore
import SwiftUI

struct LogsTab: View {
    @ObservedObject var serverManager: ServerManager
    @State private var filterText = ""
    @State private var refreshTask: Task<Void, Never>?

    private var filteredLines: [String] {
        let query = filterText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return serverManager.logLines }
        return serverManager.logLines.filter { $0.localizedCaseInsensitiveContains(query) }
    }

    var body: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                TextField("Filter logs…", text: $filterText)
                    .textFieldStyle(.roundedBorder)

                Button {
                    serverManager.refreshLogs()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }

                CopyConfirmationButton(label: "Copy") {
                    serverManager.copyToPasteboard(filteredLines.joined(separator: "\n"), notice: "Copied log lines")
                }

                Button {
                    serverManager.revealLogInFinder()
                } label: {
                    Label("Reveal", systemImage: "folder")
                }
            }
            .controlSize(.small)

            ScrollViewReader { proxy in
                ScrollView([.vertical, .horizontal]) {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if filteredLines.isEmpty {
                            Text(serverManager.logLines.isEmpty
                                ? "No server logs yet at \(AppPaths.serverLogURL().path)."
                                : "No log lines match \"\(filterText)\".")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .padding(12)
                        } else {
                            ForEach(Array(filteredLines.enumerated()), id: \.offset) { idx, line in
                                Text(line)
                                    .font(.system(size: 11, design: .monospaced))
                                    .textSelection(.enabled)
                                    .foregroundStyle(lineColor(for: line))
                                    .id(idx)
                            }
                        }
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(.quaternary, lineWidth: 1)
                )
                .onChange(of: serverManager.logLines.count) { _, newCount in
                    if newCount > 0 && filterText.isEmpty {
                        proxy.scrollTo(newCount - 1, anchor: .bottom)
                    }
                }
            }

            HStack {
                Text(AppPaths.serverLogURL().path)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Text("\(filteredLines.count) lines")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .onAppear {
            serverManager.refreshLogs()
            refreshTask?.cancel()
            refreshTask = Task {
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(2))
                    guard !Task.isCancelled else { break }
                    serverManager.refreshLogs()
                }
            }
        }
        .onDisappear {
            refreshTask?.cancel()
            refreshTask = nil
        }
    }

    private func lineColor(for line: String) -> Color {
        if line.localizedCaseInsensitiveContains("error") || line.localizedCaseInsensitiveContains("traceback") {
            return .red
        }
        if line.localizedCaseInsensitiveContains("warn") {
            return .orange
        }
        return .primary
    }
}
