import AnvilCore
import SwiftUI

public struct QuickSwitcherSheet: View {
    let state: AnvilAppState
    @Environment(\.dismiss) private var dismiss
    @FocusState private var searching: Bool
    @State private var query = ""
    @State private var highlight: String?
    @State private var pending: Result?

    public init(state: AnvilAppState) {
        self.state = state
    }

    private enum Result: Identifiable {
        case local(DiscoveredCheckpoint)
        case profile(ServerProfile)
        case catalog(ModelTier)

        var id: String {
            switch self {
            case .local(let item): item.path
            case .profile(let profile): "profile-\(profile.id)"
            case .catalog(let tier): tier.id
            }
        }

        var section: String {
            switch self {
            case .local: "On This Mac"
            case .profile: "Profiles"
            case .catalog: "Hugging Face"
            }
        }
    }

    private var results: [Result] {
        let words = query.split(whereSeparator: \.isWhitespace)
        func matches(_ fields: String...) -> Bool {
            words.allSatisfy { word in fields.contains { $0.localizedStandardContains(String(word)) } }
        }
        let local = state.discoveredCheckpoints.filter {
            matches($0.name, $0.path, $0.volumeName, $0.family.displayName, $0.format)
        }
        let profiles = state.configuration.profiles.filter {
            matches($0.name, $0.model, $0.reasoningEffort, state.modelTitle(for: $0.model))
        }
        let tiers = ModelCatalog.allCatalogTiers.filter {
            matches($0.displayName, $0.family.displayName, $0.repoId, $0.shortName, $0.family.shortName)
        }
        return local.map(Result.local) + profiles.map(Result.profile) + tiers.map(Result.catalog)
    }

    public var body: some View {
        let items = results
        let focused = items.first { $0.id == highlight } ?? items.first
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Image(systemName: "magnifyingglass").font(.title2).foregroundStyle(.secondary)
                TextField("Search models and profiles", text: $query)
                    .textFieldStyle(.plain)
                    .font(.title2)
                    .focused($searching)
                    .onSubmit { if let focused { choose(focused) } }
                    .onChange(of: query) { highlight = nil }
                if !query.isEmpty {
                    Button("Clear Search", systemImage: "xmark.circle.fill") {
                        query = ""
                        searching = true
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .foregroundStyle(.secondary)
                }
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            .padding(20)
            Divider()
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        if items.isEmpty {
                            ContentUnavailableView(
                                "No matches", systemImage: "magnifyingglass",
                                description: Text("Try a model family, folder or profile name.")
                            )
                            .padding(.top, 60)
                        }
                        ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                            if index == 0 || items[index - 1].section != item.section {
                                Text(item.section)
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 12)
                                    .padding(.top, 12)
                                    .padding(.bottom, 4)
                            }
                            Button { choose(item) } label: {
                                row(item)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 11)
                                    .background(item.id == focused?.id ? AnvilTheme.accent.opacity(0.12) : .clear,
                                                in: .rect(cornerRadius: 11))
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .disabled(state.isPerformingAction)
                            .id(item.id)
                            .accessibilityAddTraits(item.id == focused?.id ? .isSelected : [])
                        }
                    }
                    .padding(10)
                }
                .onChange(of: focused?.id) { _, id in
                    if let id { proxy.scrollTo(id) }
                }
            }
            if let focused {
                Divider()
                HStack {
                    Text(actionDescription(focused))
                    Spacer()
                    Image(systemName: "return")
                        .accessibilityLabel("Return")
                }
                .font(.callout)
                .foregroundStyle(.secondary)
                .padding(.horizontal, 22)
                .padding(.vertical, 12)
            }
        }
        .frame(width: 600, height: 480)
        .background(AnvilTheme.surface)
        .onAppear {
            searching = true
            state.refreshCheckpoints()
        }
        .onKeyPress(keys: [.upArrow, .downArrow]) { press in
            guard !items.isEmpty else { return .ignored }
            let index = items.firstIndex { $0.id == focused?.id } ?? 0
            let next = index + (press.key == .downArrow ? 1 : -1)
            highlight = items[min(items.count - 1, max(0, next))].id
            return .handled
        }
        .alert("Switch Model?", isPresented: Binding(
            get: { pending != nil }, set: { if !$0 { pending = nil } }
        ), presenting: pending) { item in
            Button("Switch Model") { activate(item) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Anvil will reload the server and download any missing files. Active requests may stop.")
        }
    }

    @ViewBuilder
    private func row(_ item: Result) -> some View {
        switch item {
        case .local(let checkpoint):
            CheckpointLabel(item: checkpoint).help(checkpoint.path)
        case .profile(let profile):
            ProfileLabel(state: state, profile: profile)
        case .catalog(let tier):
            CatalogueLabel(state: state, tier: tier, showFamily: true)
        }
    }

    private func actionDescription(_ result: Result) -> String {
        if state.isPerformingAction { return "Wait for the current action to finish." }
        if state.isServerRunning { return "Switch the running server to this selection" }
        if case .catalog(let tier) = result, state.downloadStatus(for: tier) == .notDownloaded {
            return "Select now and download when you start the server"
        }
        return "Select for the next server start"
    }

    private func choose(_ result: Result) {
        guard !state.isPerformingAction else { return }
        if state.isServerRunning {
            pending = result
        } else {
            activate(result)
        }
    }

    private func activate(_ result: Result) {
        dismiss()
        Task {
            switch result {
            case .local(let item): await state.selectModel(.local(item), reloadIfRunning: true)
            case .profile(let profile): await state.applyProfile(profile)
            case .catalog(let tier): await state.selectModel(.catalog(tier), reloadIfRunning: true)
            }
        }
    }
}
