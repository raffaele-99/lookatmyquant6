import AnvilCore
import SwiftUI

public struct ModelsView: View {
    @Bindable private var state: AnvilAppState
    @State private var checkingFolder = false
    @State private var inspector = false
    @State private var newProfile = false
    @State private var deleting: ServerProfile?
    @State private var applying: ServerProfile?

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        AnvilPage(title: "Models", subtitle: state.hardware.summaryLabel) {
            selection
            if let download = state.serverStatus?.download, download.active {
                progress(download)
            }
            CheckpointBrowser(
                state: state, selection: state.configuredChoice, setup: false, checkingFolder: $checkingFolder
            ) { choice in
                Task { await state.selectModel(choice) }
            }
            .disabled(state.isPerformingAction)
            profiles
        }
        .sheet(isPresented: $inspector) { ModelInspectorView(state: state) }
        .sheet(isPresented: $newProfile) { SaveProfileSheet(state: state) }
        .alert("Delete “\(deleting?.name ?? "")”?", isPresented: Binding(
            get: { deleting != nil }, set: { if !$0 { deleting = nil } }
        ), presenting: deleting) { profile in
            Button("Delete", role: .destructive) { Task { await state.deleteProfile(id: profile.id) } }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("This removes the saved settings. Your model files stay on disk.")
        }
        .alert("Use “\(applying?.name ?? "")”?", isPresented: Binding(
            get: { applying != nil }, set: { if !$0 { applying = nil } }
        ), presenting: applying) { profile in
            Button("Switch Profile") { Task { await state.applyProfile(profile) } }
            Button("Cancel", role: .cancel) {}
        } message: { profile in
            Text("Anvil will switch to \(state.modelTitle(for: profile.model)) and download any missing files. Active requests may stop.")
        }
    }

    private var requiresReload: Bool {
        guard let status = state.serverStatus else { return false }
        return status.phase == .unloaded || status.phase == .error
            || (status.model != nil && status.model != state.configuration.model)
    }

    private var selectionDetail: String {
        if state.needsDownloadFolder { return "Choose a download folder in Storage." }
        if !state.storageGuard.isOK { return "Check your storage settings before loading this model." }
        if requiresReload { return "Reload the server to use this model." }
        if state.isServerRunning { return state.statusLabel }
        if state.requiresDownload { return "Anvil downloads this model when you start the server." }
        if case .local(let item) = state.configuredChoice { return item.volumeName }
        return "Start the server to use this model."
    }

    private var selection: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 5) {
                Text("Selected Model")
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.secondary)
                Text(state.modelTitle(for: state.configuration.model, swiftOverlay: state.configuration.swiftOverlay))
                    .font(.title2.weight(.semibold))
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .help(state.configuration.model)
                Text(selectionDetail)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            VStack(alignment: .trailing, spacing: 8) {
                if state.needsDownloadFolder || !state.storageGuard.isOK {
                    Button("Open Storage") { state.selectedSection = .storage }
                        .buttonStyle(.borderedProminent)
                } else if requiresReload || (!state.isServerRunning && state.requiresDownload) {
                    Button(requiresReload ? (state.requiresDownload ? "Download & Reload" : "Reload Model") : "Download & Start") {
                        Task {
                            if state.isServerRunning { await state.reloadServer() }
                            else { await state.startServer() }
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.isInferenceActive)
                }
                Button("Model Settings…", systemImage: "slider.horizontal.3") { inspector = true }
            }
            .fixedSize()
            .disabled(state.isPerformingAction || checkingFolder)
        }
        .anvilReadingCard()
    }

    private func progress(_ download: DownloadStatus) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            AnvilSectionHeader("Downloading", systemImage: "arrow.down.circle") {
                Text(AnvilFormatting.bytes(download.completedBytes))
                    .monospacedDigit()
                if download.totalBytes > 0 {
                    Text("of \(AnvilFormatting.bytes(download.totalBytes))")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
            }
            ProgressView(value: download.progress)
                .progressViewStyle(.linear)
            if let file = download.currentFile {
                Text(file)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .help(state.resolvedHFHomeURL.path)
    }

    private var profiles: some View {
        VStack(alignment: .leading, spacing: 10) {
            AnvilSectionHeader("Profiles", systemImage: "square.stack") {
                Button("Save as Profile…") { newProfile = true }
            }
            if state.configuration.profiles.isEmpty {
                Text("Save a model and its settings together to switch back later.")
                    .foregroundStyle(.secondary)
            } else {
                VStack(spacing: 0) {
                    ForEach(state.configuration.profiles) { profile in
                        HStack(spacing: 12) {
                            Button {
                                if state.isServerRunning {
                                    applying = profile
                                } else {
                                    Task { await state.applyProfile(profile) }
                                }
                            } label: {
                                ProfileLabel(state: state, profile: profile)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityAddTraits(profile.id == state.configuration.activeProfile ? .isSelected : [])
                            Button("Delete Profile", systemImage: "trash") { deleting = profile }
                                .buttonStyle(.borderless)
                                .labelStyle(.iconOnly)
                                .help("Delete “\(profile.name)”")
                        }
                        .padding(12)
                    }
                }
                .anvilReadingCard(padding: 6)
            }
        }
        .disabled(state.isPerformingAction || checkingFolder)
    }
}

struct ProfileLabel: View {
    let state: AnvilAppState
    let profile: ServerProfile

    var body: some View {
        let selected = state.configuration.activeProfile == profile.id
        HStack(spacing: 12) {
            Image(systemName: selected ? "checkmark.circle.fill" : "slider.horizontal.3")
                .font(.title3)
                .foregroundStyle(selected ? AnvilTheme.accent : AnvilTheme.steel)
                .frame(width: 18)
            Text(profile.name).fontWeight(.medium)
            Spacer(minLength: 4)
            Text(state.modelTitle(for: profile.model, swiftOverlay: profile.swiftOverlay))
                .foregroundStyle(.secondary)
                .truncationMode(.middle)
        }
        .lineLimit(1)
    }
}

private struct SaveProfileSheet: View {
    let state: AnvilAppState
    @Environment(\.dismiss) private var dismiss
    @State private var profileName = ""

    var body: some View {
        let name = profileName.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = ServerProfile.normalizeId(name)
        let existing = state.configuration.profiles.first { $0.id == id }
        VStack(alignment: .leading, spacing: 16) {
            Text("Save as Profile").font(.title2.weight(.semibold))
            TextField("Profile name", text: $profileName)
                .textFieldStyle(.roundedBorder)
            if let existing {
                Text("This will replace the settings saved in “\(existing.name)”.")
                    .foregroundStyle(.secondary)
            } else if !name.isEmpty && id.isEmpty {
                Text("Include a letter from A to Z or a number.")
                    .foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(existing == nil ? "Save" : "Replace") {
                    dismiss()
                    Task { await state.saveCurrentAsProfile(named: name) }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(id.isEmpty)
            }
        }
        .controlSize(.large)
        .padding(24)
        .frame(width: 400)
    }
}
