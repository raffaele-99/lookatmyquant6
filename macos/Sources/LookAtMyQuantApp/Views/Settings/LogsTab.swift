import LookAtMyQuantCore
import SwiftUI

struct LogsTab: View {
    @ObservedObject var serverManager: ServerManager
    @State private var filterText: String = ""
    @State private var autoScroll = true

    private var filteredLines: [String] {
        let trimmed = filterText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return serverManager.logLines }
        return serverManager.logLines.filter { $0.localizedCaseInsensitiveContains(trimmed) }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                TextField("Filter…", text: $filterText)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 220)

                Toggle("Auto-scroll", isOn: $autoScroll)
                    .toggleStyle(.checkbox)

                Spacer()

                Button("Refresh") {
                    serverManager.refreshLogs()
                }
                .controlSize(.small)

                Button("Copy") {
                    serverManager.copyToPasteboard(filteredLines.joined(separator: "\n"))
                }
                .controlSize(.small)

                Button("Reveal") {
                    serverManager.revealLogInFinder()
                }
                .controlSize(.small)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if filteredLines.isEmpty {
                            Text("No log entries.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .padding(12)
                        } else {
                            ForEach(Array(filteredLines.enumerated()), id: \.offset) { idx, line in
                                Text(line)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(colorForLine(line))
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(idx)
                            }
                        }
                    }
                    .padding(10)
                }
                .background(Color(nsColor: .textBackgroundColor))
                .onChange(of: filteredLines.count) { _, count in
                    if autoScroll && count > 0 {
                        proxy.scrollTo(count - 1, anchor: .bottom)
                    }
                }
            }
        }
        .onAppear {
            serverManager.refreshLogs()
        }
    }

    private func colorForLine(_ line: String) -> Color {
        let upper = line.uppercased()
        if upper.contains("ERROR") || upper.contains("TRACEBACK") || upper.contains("EXCEPTION") {
            return .red
        }
        if upper.contains("WARN") {
            return .orange
        }
        return .primary
    }
}
