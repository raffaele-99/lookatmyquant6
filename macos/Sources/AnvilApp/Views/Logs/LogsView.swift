import AnvilCore
import SwiftUI

public struct LogsView: View {
    @Bindable private var state: AnvilAppState
    @FocusState private var searchFocused: Bool
    @State private var copied = false

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        let entries = state.filteredLogEntries
        VStack(spacing: AnvilTheme.sectionSpacing) {
            HStack {
                AnvilPageHeading(title: "Logs")
                Spacer()
                search
            }
            VStack(spacing: 0) {
                controls(for: entries)
                Divider()
                if entries.isEmpty {
                    emptyState
                } else {
                    logStream(entries)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .anvilReadingCard(padding: 0)
        }
        .padding(AnvilTheme.contentPadding)
        .onChange(of: state.logSearchFocusToken, initial: true) { _, request in
            guard request != 0 else { return }
            searchFocused = true
            state.logSearchFocusToken = 0
        }
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(1.5))
            if !Task.isCancelled { copied = false }
        }
    }

    private var search: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField("Search Logs", text: $state.logSearchQuery)
                .textFieldStyle(.plain)
                .focused($searchFocused)
                .onExitCommand { searchFocused = false }
            if !state.logSearchQuery.isEmpty {
                Button("Clear Search", systemImage: "xmark.circle.fill") {
                    state.logSearchQuery = ""
                    searchFocused = true
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .frame(width: 258, height: 32)
        .background(AnvilTheme.surface, in: Capsule())
        .overlay {
            if searchFocused { Capsule().strokeBorder(AnvilTheme.accent, lineWidth: 2) }
        }
        .help("Search Logs (⌘L)")
    }

    private func controls(for entries: [LogEntry]) -> some View {
        HStack(spacing: 14) {
            ViewThatFits(in: .horizontal) {
                filters.pickerStyle(.segmented).fixedSize()
                filters.pickerStyle(.menu).fixedSize()
            }
            .layoutPriority(-1)
            Spacer(minLength: 0)
            Toggle("Follow", isOn: $state.followLogs)
                .toggleStyle(.switch)
                .fixedSize()
                .help("Follow new log entries")
                .onChange(of: state.followLogs) { _, follow in
                    if follow { Task { await state.refreshLogsNow() } }
                }
            Button(copied ? "Copied" : "Copy Visible", systemImage: copied ? "checkmark" : "doc.on.doc") {
                state.copyToClipboard(entries.map(\.rawLine).joined(separator: "\n"))
                copied = true
            }
            .help(copied ? "Copied" : "Copy Visible Entries")
            .disabled(entries.isEmpty)
            Button("Show in Finder", systemImage: "folder") {
                state.revealInFinder(path: AnvilPaths.serverLogURL().path)
            }
            .help("Show in Finder")
        }
        .buttonStyle(.borderless)
        .padding(.horizontal, 18)
        .padding(.vertical, 16)
        .labelStyle(.iconOnly)
    }

    private var filters: some View {
        Picker("Show", selection: $state.logFilter) {
            ForEach(LogFilter.allCases) { filter in
                Text(filter.rawValue).tag(filter)
            }
        }
        .labelsHidden()
    }

    private var emptyState: some View {
        ContentUnavailableView {
            Label(state.logEntries.isEmpty ? "No Log Entries" : "No Matches",
                  systemImage: "doc.text.magnifyingglass")
        } description: {
            Text(state.logEntries.isEmpty ? "Server messages will appear here." : "Try another search or show all entries.")
        } actions: {
            if !state.logEntries.isEmpty {
                Button("Clear Filters") {
                    state.logSearchQuery = ""
                    state.logFilter = .all
                }
            } else if !state.followLogs {
                Button("Refresh") { Task { await state.refreshLogsNow() } }
            }
        }
    }

    private func logStream(_ entries: [LogEntry]) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(entries) { entry in
                        HStack(alignment: .firstTextBaseline, spacing: 10) {
                            levelIcon(entry.level).frame(width: 16)
                            Text(verbatim: entry.rawLine)
                                .font(.body.monospaced())
                                .lineSpacing(3)
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(.vertical, 5)
                        .foregroundStyle(entry.level == .error ? AnvilTheme.statusError : Color.primary)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
            }
            .onChange(of: state.followLogs ? entries.last : nil, initial: true) { _, last in
                if let last { proxy.scrollTo(last.id, anchor: .bottomLeading) }
            }
        }
    }

    @ViewBuilder
    private func levelIcon(_ level: LogLevel) -> some View {
        switch level {
        case .error:
            Image(systemName: "exclamationmark.octagon.fill").accessibilityLabel("Error")
        case .warning:
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(AnvilTheme.statusWarning)
                .accessibilityLabel("Warning")
        case .request:
            Image(systemName: "arrow.left.arrow.right").foregroundStyle(.tint).accessibilityLabel("Request")
        case .info:
            Image(systemName: "circle.fill").font(.system(size: 5))
                .baselineOffset(3).foregroundStyle(.tertiary).accessibilityHidden(true)
        }
    }
}
