import AnvilCore
import AppKit
import SwiftUI

/// Setup edits a draft. Storage uses the same controls with a persistent binding.
struct StorageLocation: View {
    enum Purpose { case downloads, promptCache }

    let purpose: Purpose
    let state: AnvilAppState
    @Binding var configuration: AnvilConfiguration
    var needsDownloadFolder = false

    @State private var choosing = false
    @State private var issue: String?

    private var isCache: Bool { purpose == .promptCache }
    private var title: String { isCache ? "Disk Prompt Cache" : "Model Downloads" }

    private var directory: String? {
        if isCache { return configuration.promptCacheDir }
        if configuration.hfHome != nil || ProcessInfo.processInfo.environment["HF_HOME"]?.isEmpty == false {
            return ModelCatalog.resolvedHuggingFaceHome(configuredHfHome: configuration.hfHome).path
        }
        return nil
    }

    private var drives: [StorageVolume] {
        state.externalVolumes.filter { !$0.isReadOnly && !$0.isLikelyBackupVolume }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            AnvilSectionHeader(title, systemImage: isCache ? "clock.arrow.circlepath" : "arrow.down.circle") {
                if isCache {
                    Toggle("Disk Prompt Cache", isOn: Binding(
                        get: { configuration.promptCacheDir != nil },
                        set: { enabled in
                            if enabled { choosing = true }
                            else { configuration.promptCacheDir = nil }
                        }
                    ))
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .help("Choose a folder to save prompt snapshots. Turning this off keeps existing files.")
                }
            }
            HStack(spacing: 12) {
                description
                    .frame(maxWidth: .infinity, alignment: .leading)
                folderButton
                    .fixedSize()
                    .accessibilityLabel("\(directory == nil ? "Choose" : "Change") \(title) Folder")
            }
            if isCache, directory != nil {
                cacheLimit
            } else if !isCache {
                Divider()
                Toggle(isOn: $configuration.requireExternalVolume) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Require External Storage")
                        Text("Keep downloads and saved prompts off the internal drive.")
                            .foregroundStyle(.secondary)
                            .font(.callout)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .toggleStyle(.switch)
            }
        }
        .disabled(choosing)
        .task(id: choosing) {
            guard choosing else { return }
            defer { choosing = false }
            await chooseFolder()
        }
        .alert("Choose Another Folder", isPresented: Binding(
            get: { issue != nil }, set: { if !$0 { issue = nil } }
        )) {
            Button("Choose Folder…") { choosing = true }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(issue ?? "")
        }
    }

    @ViewBuilder
    private var description: some View {
        if let directory {
            let path = AnvilPaths.expandPath(directory)
            Button {
                state.revealInFinder(path: path)
            } label: {
                Label((path as NSString).abbreviatingWithTildeInPath, systemImage: "folder.fill")
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("Show in Finder\n\(path)")
            .accessibilityHint("Show in Finder")
        } else if isCache {
            Text("Reuse saved prompts to speed up repeated requests.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        } else if needsDownloadFolder {
            Text("Choose a download folder before starting the server.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text("Choose a folder for future Hugging Face downloads.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var folderButton: some View {
        let label = directory == nil ? "Choose Folder…" : "Change Folder…"
        if !drives.isEmpty || (!isCache && configuration.hfHome != nil) {
            Menu(label) {
                Button(label) { choosing = true }
                if !drives.isEmpty {
                    Section("External Drives") {
                        ForEach(drives) { drive in
                            Button("\(drive.name) · \(AnvilFormatting.bytes(drive.availableBytes)) free") {
                                select(isCache ? drive.suggestedPromptCachePath : drive.resolvedHuggingFacePath())
                            }
                        }
                    }
                }
                if !isCache, configuration.hfHome != nil {
                    Divider()
                    Button("Reset Download Location") { configuration.hfHome = nil }
                }
            } primaryAction: {
                choosing = true
            }
            .help("Choose a folder or pick a drive from the menu.")
        } else {
            Button(label) { choosing = true }
        }
    }

    private var cacheLimit: some View {
        HStack(spacing: 8) {
            Text("Size Limit")
            Spacer()
            Text(AnvilFormatting.gigabytes(configuration.promptCacheGb, decimals: 0))
                .monospacedDigit()
            Stepper("Size Limit", value: $configuration.promptCacheGb, in: 5...100, step: 5)
                .labelsHidden()
                .accessibilityValue(AnvilFormatting.gigabytes(configuration.promptCacheGb, decimals: 0))
        }
    }

    private func chooseFolder() async {
        let panel = NSOpenPanel()
        panel.title = title
        panel.message = isCache
            ? "Choose a separate folder for saved prompt snapshots."
            : "Choose a folder for Hugging Face models. Existing downloads stay where they are."
        panel.prompt = "Choose"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if let directory {
            panel.directoryURL = URL(fileURLWithPath: AnvilPaths.expandPath(directory), isDirectory: true)
        } else if !drives.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: "/Volumes", isDirectory: true)
        }
        let response = if let window = NSApp.keyWindow {
            await panel.beginSheetModal(for: window.attachedSheet ?? window)
        } else {
            panel.runModal()
        }
        guard !Task.isCancelled, response == .OK, let url = panel.url else { return }
        select(url.resolvingSymlinksInPath().standardizedFileURL.path)
    }

    private func select(_ path: String) {
        let other = isCache
            ? ModelCatalog.resolvedHuggingFaceHome(configuredHfHome: configuration.hfHome).path
            : configuration.promptCacheDir
        if let other, URL(fileURLWithPath: AnvilPaths.expandPath(other)).resolvingSymlinksInPath().path == path {
            issue = "Use separate folders for model downloads and the disk prompt cache."
            return
        }
        if configuration.requireExternalVolume && VolumeInspector.externalVolumeRoot(for: path) == nil {
            issue = "Choose a folder on an external drive or turn off Require External Storage."
            return
        }
        if let problem = isCache ? VolumeInspector.cacheFolderIssue(at: path) : VolumeInspector.folderIssue(at: path) {
            issue = problem
            return
        }
        if isCache {
            var next = configuration
            next.promptCacheDir = path
            if next.promptCacheGb <= 0 { next.promptCacheGb = AnvilConfiguration().promptCacheGb }
            configuration = next
        } else {
            configuration.hfHome = path
        }
    }
}
