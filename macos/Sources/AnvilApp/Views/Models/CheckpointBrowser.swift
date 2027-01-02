import AnvilCore
import AppKit
import SwiftUI

struct CheckpointBrowser: View {
    let state: AnvilAppState
    let selection: ModelChoice?
    let setup: Bool
    @Binding var checkingFolder: Bool
    let select: (ModelChoice) -> Void
    @State private var family: ModelFamily
    @State private var expanded = false
    @State private var invalidFolder = false

    init(
        state: AnvilAppState, selection: ModelChoice?, setup: Bool,
        checkingFolder: Binding<Bool>, select: @escaping (ModelChoice) -> Void
    ) {
        self.state = state
        self.selection = selection
        self.setup = setup
        _checkingFolder = checkingFolder
        self.select = select
        _family = State(initialValue: selection?.family ?? .qwen4)
    }

    private var locals: [DiscoveredCheckpoint] { state.discoveredCheckpoints }
    private var limit: Int { setup ? 1 : 5 }

    /// Keep the selected folder visible when a large library is collapsed.
    private var visibleCheckpoints: [DiscoveredCheckpoint] {
        guard !expanded, locals.count > limit else { return locals }
        var items = Array(locals.prefix(limit))
        if case .local(let checkpoint) = selection,
           !items.contains(where: { $0.id == checkpoint.id }),
           let selected = locals.first(where: { $0.id == checkpoint.id }) {
            items[limit - 1] = selected
        }
        return items
    }

    var body: some View {
        VStack(alignment: .leading, spacing: setup ? 18 : 22) {
            localModels
            catalogue
        }
        .onAppear { state.refreshCheckpoints() }
        .onChange(of: selection?.id) {
            if let tier = selection?.catalogTier { family = tier.family }
        }
        .alert("Anvil couldn’t open this model", isPresented: $invalidFolder) {
            Button("Choose Another Folder…") { pickCheckpoint() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Choose a supported model folder that contains manifest.json or lamq_glimmer_manifest.json.")
        }
    }

    private var localModels: some View {
        VStack(alignment: .leading, spacing: 10) {
            AnvilSectionHeader("On This Mac", systemImage: "internaldrive") {
                if checkingFolder || state.isScanningCheckpoints {
                    ProgressView().controlSize(.small)
                }
                Button("Choose Folder…", action: pickCheckpoint)
                    .disabled(checkingFolder)
                Button("Rescan for Models", systemImage: "arrow.clockwise") {
                    state.refreshCheckpoints(restart: true)
                    Task { await state.refreshLocalDownloadStatuses() }
                }
                .buttonStyle(.borderless)
                .labelStyle(.iconOnly)
                .help("Rescan this Mac and connected drives")
                .disabled(checkingFolder || state.isScanningCheckpoints)
            }
            if locals.isEmpty {
                Text(checkingFolder ? "Checking the model folder…" : state.isScanningCheckpoints
                     ? "Looking for models on this Mac and connected drives…"
                     : "No local models found. Choose a folder or select a model below.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(spacing: 0) {
                    ForEach(visibleCheckpoints) { item in
                        choiceRow(.local(item)) { CheckpointLabel(item: item) }
                            .help(item.path)
                            .contextMenu {
                                Button("Show in Finder") { state.revealInFinder(path: item.path) }
                            }
                    }
                    if locals.count > limit {
                        Button(expanded ? "Show Less" : "Show All \(locals.count) Models") {
                            expanded.toggle()
                        }
                        .buttonStyle(.link)
                        .padding(.vertical, 8)
                    }
                }
                .anvilReadingCard(padding: 6)
            }
        }
    }

    private var catalogue: some View {
        VStack(alignment: .leading, spacing: 10) {
            AnvilSectionHeader("Hugging Face", systemImage: "icloud.and.arrow.down") {
                ViewThatFits(in: .horizontal) {
                    familyPicker.pickerStyle(.segmented).fixedSize()
                    familyPicker.pickerStyle(.menu).fixedSize()
                }
                .layoutPriority(-1)
            }
            VStack(spacing: 0) {
                ForEach(ModelCatalog.tiers(for: family)) { tier in
                    choiceRow(.catalog(tier)) {
                        CatalogueLabel(state: state, tier: tier)
                    }
                    .help(tier.effectiveRepoId(fullTable: state.configuration.fullTable))
                }
            }
            .anvilReadingCard(padding: 6)
        }
    }

    private var familyPicker: some View {
        Picker("Model family", selection: Binding(
            get: { family },
            set: { family in
                self.family = family
                if setup { select(.catalog(state.recommendation(for: family).primaryTier)) }
            }
        )) {
            ForEach(ModelFamily.allCases) { item in
                Text(item.shortName).tag(item)
            }
        }
        .labelsHidden()
    }

    private func pickCheckpoint() {
        guard !checkingFolder else { return }
        checkingFolder = true
        Task {
            defer { checkingFolder = false }
            let panel = NSOpenPanel()
            panel.title = "Open a Local Model"
            panel.message = "Choose the folder containing the model files and manifest."
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.allowsMultipleSelection = false
            panel.prompt = "Open Model"
            let response = if let window = NSApp.keyWindow {
                await panel.beginSheetModal(for: window.attachedSheet ?? window)
            } else {
                panel.runModal()
            }
            guard response == .OK, let url = panel.url else { return }
            guard let item = await state.inspectFolder(url) else {
                invalidFolder = true
                return
            }
            select(.local(item))
        }
    }

    private func choiceRow<Content: View>(_ choice: ModelChoice, @ViewBuilder label: () -> Content) -> some View {
        let selected = choice.id == selection?.id
        return Button {
            select(choice)
        } label: {
            HStack(spacing: 12) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundStyle(selected ? AnvilTheme.accent : AnvilTheme.chrome)
                    .accessibilityHidden(true)
                label()
            }
            .padding(.horizontal, 12)
            .padding(.vertical, setup ? 9 : 12)
            .background(selected ? AnvilTheme.accent.opacity(0.1) : .clear, in: .rect(cornerRadius: 11))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(checkingFolder)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct CatalogueLabel: View {
    let state: AnvilAppState
    let tier: ModelTier
    var showFamily = false

    var downloadLabel: String? {
        state.downloadStatus(for: tier)?.isAvailableLocally == true ? "Downloaded" : nil
    }

    var body: some View {
        let config = state.configuration
        let fit = state.hardwareFit(for: tier)
        let disk = tier.diskGB(fullTable: config.fullTable, swiftOverlay: config.swiftOverlay)
        let ram = tier.effectiveRamGB(for: state.hardware, preset: config.preset, swiftOverlay: config.swiftOverlay)
        let title = showFamily ? tier.displayName : tier.shortName.replacingOccurrences(of: "Glimmer ", with: "")
        let memoryInTitle = !showFamily && tier.family == .qwen4 && !config.swiftOverlay
        let memoryTitle = "\(AnvilFormatting.gigabytes(ram)) RAM\(tier.kind == .split ? " · Split" : "")"
        let name = Text(memoryInTitle ? memoryTitle : title)
            .foregroundStyle(.primary)
            .fontWeight(.medium)
            .truncationMode(.middle)
        HStack(spacing: 10) {
            if let downloadLabel {
                let badge = Label {
                    Text(downloadLabel).foregroundStyle(.primary)
                } icon: {
                    Image(systemName: "checkmark.icloud.fill").foregroundStyle(AnvilTheme.statusReady)
                }
                .labelStyle(.titleAndIcon)
                .font(.subheadline.weight(.semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(AnvilTheme.statusReady.opacity(0.14), in: .capsule)
                .fixedSize()
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        name
                        badge
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        name
                        badge
                    }
                }
            } else {
                name
            }
            Spacer(minLength: 0)
            if !showFamily && !memoryInTitle {
                Text("\(AnvilFormatting.gigabytes(ram)) RAM")
                    .frame(minWidth: 82, alignment: .trailing)
                    .foregroundStyle(.secondary)
            }
            Text("\(AnvilFormatting.gigabytes(disk)) disk")
                .frame(minWidth: 82, alignment: .trailing)
                .foregroundStyle(.secondary)
            HStack(spacing: 5) {
                if fit >= .tight {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(AnvilTheme.statusWarning)
                        .accessibilityHidden(true)
                }
                Text(fit == .tight ? "Low RAM" : fit.label)
                    .fontWeight(fit == .ideal ? .semibold : .regular)
                    .foregroundStyle(fit == .ideal ? AnvilTheme.accent : AnvilTheme.steel)
            }
            .frame(width: 104, alignment: .trailing)
        }
        .font(.body.monospacedDigit())
        .lineLimit(1)
    }
}

struct CheckpointLabel: View {
    let item: DiscoveredCheckpoint

    private var metadata: String {
        var parts = [item.family.shortName, item.volumeName]
        if let path = item.drafterPath {
            parts.append(path.hasSuffix("/dflash2") ? "DFlash-2" : "MTP")
        }
        return parts.filter { !$0.isEmpty }.joined(separator: " · ")
    }

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: item.isExternal ? "externaldrive" : "internaldrive")
                .foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 3) {
                Text(item.name).fontWeight(.medium)
                Text(metadata).font(.callout).foregroundStyle(.secondary)
            }
            .lineLimit(1)
            .truncationMode(.middle)
            Spacer(minLength: 4)
            Text(AnvilFormatting.bytes(item.diskBytes))
                .fixedSize()
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }
}
