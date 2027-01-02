import AnvilCore
import SwiftUI

public struct ModelInspectorView: View {
    private let state: AnvilAppState
    @Environment(\.dismiss) private var dismiss
    @State private var original: AnvilConfiguration
    @State private var config: AnvilConfiguration
    @State private var saving = false
    @State private var saveError: String?

    public init(state: AnvilAppState) {
        self.state = state
        _original = State(initialValue: state.configuration)
        _config = State(initialValue: state.configuration)
    }

    private var family: ModelFamily { state.family(for: config.model) }
    private var local: DiscoveredCheckpoint? { state.checkpoint(for: config.model) }

    private var split: Bool {
        if let local { return local.format == "qwen4-packed-1-split" }
        return state.catalogTier(for: config.model)?.kind == .split
    }

    private var reasoningOptions: [String] {
        let options: [String]
        switch family {
        case .qwen4: options = ["off", "low", "medium", "high", "xhigh"]
        case .mistral5: options = ["low", "high", "max"]
        case .glimmer: options = ["off", "low", "medium", "high"]
        }
        return options.contains(config.reasoningEffort) ? options : [config.reasoningEffort] + options
    }

    public var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 5) {
                    Text("Model Settings")
                        .font(.title.weight(.semibold))
                    Text(state.modelTitle(for: config.model, swiftOverlay: config.swiftOverlay))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                if let local {
                    Button("Show in Finder") { state.revealInFinder(path: local.path) }
                        .help(local.path)
                }
            }
            .padding([.horizontal, .top], 24)
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    general
                    advanced
                    sampling
                }
                .padding(24)
            }
            Divider()
            HStack(spacing: 12) {
                if let saveError {
                    Text(saveError).foregroundStyle(AnvilTheme.statusError)
                } else if original != state.configuration && !saving {
                    Text("The configuration changed. Reopen Model Settings to continue.")
                } else if state.isServerRunning {
                    Text("Reload the server after saving to apply changes.")
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") { Task { await save() } }
                    .keyboardShortcut(.defaultAction)
                    .disabled(original == config || original != state.configuration)
            }
            .controlSize(.large)
            .padding(.horizontal, 24)
            .padding(.vertical, 16)
        }
        .frame(width: 560, height: 510)
        .background(AnvilTheme.canvas)
        .disabled(saving)
        .interactiveDismissDisabled(saving)
    }

    private var general: some View {
        VStack(alignment: .leading, spacing: 14) {
            picker("Context Length", selection: $config.context) {
                ForEach(Set([32_768, 65_536, 131_072, 262_144, config.context]).sorted(), id: \.self) { size in
                    Text(AnvilFormatting.contextLength(size)).tag(size)
                }
            }
            picker("Reasoning", selection: $config.reasoningEffort) {
                ForEach(reasoningOptions, id: \.self) { effort in
                    Text(effort == "xhigh" ? "Extra High" : effort.capitalized).tag(effort)
                }
            }
            row("Model ID") {
                TextField("Model ID", text: Binding(
                    get: { config.modelId ?? "" },
                    set: { config.modelId = $0.isEmpty ? nil : $0 }
                ), prompt: Text("Automatic"))
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
                .frame(width: 250)
            }
            if let local { row("Format") { Text(local.format).foregroundStyle(.secondary) } }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .anvilReadingCard()
    }

    private var advanced: some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 14) {
                switch family {
                case .qwen4: qwenOptions
                case .mistral5: mistralOptions
                case .glimmer: glimmerOptions
                }
                drafter
                if family != .mistral5 {
                    picker("Global KV", selection: $config.globalKv) {
                        Text("Q4").tag("q4_0")
                        Text("Q8").tag("q8_0")
                        Text("BF16").tag("bf16")
                        if family == .qwen4 { Text("SymPQ E8").tag("sympq_e8") }
                    }
                }
            }
            .padding(.top, 14)
            .toggleStyle(.switch)
        } label: {
            Text("Advanced").font(.headline)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .anvilReadingCard()
    }

    @ViewBuilder
    private var qwenOptions: some View {
        if split {
            picker("Router", selection: Binding(
                get: { config.routerMode ?? "balanced" },
                set: { config.routerMode = $0 }
            )) {
                Text("Balanced").tag("balanced")
                Text("Fast").tag("fast")
            }
            slider("Expert Cache", value: Binding(
                get: { Double(config.gpuExpertCacheMb) },
                set: { config.gpuExpertCacheMb = Int($0) }
            ), range: 0...8192, step: 256,
                   label: config.gpuExpertCacheMb == 0 ? "Auto" : "\(config.gpuExpertCacheMb) MB")
        } else {
            row("Swift BF16 Overlay") {
                Toggle("Swift BF16 Overlay", isOn: $config.swiftOverlay).labelsHidden()
            }
        }
        if case .catalog(let tier) = state.configuredChoice {
            row("Full n-gram Table") {
                Toggle("Full n-gram Table", isOn: Binding(
                    get: { config.fullTable },
                    set: { enabled in
                        config.model = tier.effectiveRepoId(fullTable: enabled)
                        config.fullTable = enabled
                    }
                ))
                .labelsHidden()
            }
        }
    }

    @ViewBuilder
    private var mistralOptions: some View {
        picker("Residency", selection: Binding(
            get: { Mistral5Preset.fromConfig(config.preset) },
            set: { config.preset = $0.configValue }
        )) {
            ForEach(Mistral5Preset.allCases) { preset in
                Text(preset.label).tag(preset)
            }
        }
        slider("Streaming Cache", value: Binding(
            get: { config.cacheGb ?? 0 },
            set: { config.cacheGb = $0 == 0 ? nil : $0 }
        ), range: 0...24, step: 0.5, label: config.cacheGb.map { AnvilFormatting.gigabytes($0) } ?? "Auto")
    }

    @ViewBuilder
    private var glimmerOptions: some View {
        picker("ANE Prefill", selection: Binding(
            get: { AnePrefillMode.fromConfig(config.anePrefill) },
            set: { config.anePrefill = $0.configValue }
        )) {
            ForEach(AnePrefillMode.allCases) { mode in Text(mode.shortLabel).tag(mode) }
        }
        picker("Sparse K", selection: Binding(
            get: { config.globalSparseK ?? 8192 },
            set: { config.globalSparseK = $0 == 8192 ? nil : $0 }
        )) {
            Text("8,192").tag(8192)
            Text("16,384").tag(16384)
            Text("Dense").tag(0)
        }
    }

    private var drafter: some View {
        picker("Drafter", selection: Binding(
            get: { config.drafter ?? "auto" },
            set: { config.drafter = $0 == "auto" ? nil : $0 }
        )) {
            Text("Auto").tag("auto")
            if family != .glimmer { Text("MTP").tag("mtp") }
            if family != .mistral5 && !split { Text("DFlash-2").tag("dflash2") }
            if family == .mistral5 || config.drafter == "mtp_rtr2" {
                Text("MTP RTR2").tag("mtp_rtr2")
            }
            if config.drafter == "mtp_stock" { Text("MTP Stock").tag("mtp_stock") }
            if let path = config.drafter, path.contains("/") {
                Text(URL(fileURLWithPath: path).lastPathComponent).tag(path)
            }
            Text("Off").tag("none")
        }
    }

    private var sampling: some View {
        DisclosureGroup {
            slider("Temperature", value: Binding(
                get: { config.temp ?? 0.7 },
                set: { config.temp = ($0 * 20).rounded() / 20 }
            ), range: 0...1.5, step: 0.05, label: config.temp.map { String(format: "%.2f", $0) } ?? "Auto")
            .padding(.top, 14)
            slider("Top P", value: Binding(
                get: { config.topP ?? 0.95 },
                set: { config.topP = ($0 * 20).rounded() / 20 }
            ), range: 0.1...1, step: 0.05, label: config.topP.map { String(format: "%.2f", $0) } ?? "Auto")
            .padding(.vertical, 12)
            row("Top K") {
                Text(config.topK.map(String.init) ?? "Auto").monospacedDigit()
                Stepper("Top K", value: Binding(
                    get: { config.topK ?? 0 },
                    set: { config.topK = $0 == 0 ? nil : $0 }
                ), in: 0...200, step: 5)
                .labelsHidden()
                .accessibilityValue(config.topK.map(String.init) ?? "Auto")
            }
            if config.temp != nil || config.topP != nil || config.topK != nil {
                Button("Reset Sampling") {
                    config.temp = nil
                    config.topP = nil
                    config.topK = nil
                }
                .padding(.top, 12)
            }
        } label: {
            Text("Sampling").font(.headline)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .anvilReadingCard()
    }

    private func picker<Value: Hashable, Options: View>(
        _ title: String, selection: Binding<Value>, @ViewBuilder options: () -> Options
    ) -> some View {
        row(title) {
            Picker(title, selection: selection, content: options)
                .labelsHidden()
                .frame(maxWidth: 250, alignment: .trailing)
        }
    }

    private func row<Content: View>(_ title: String, @ViewBuilder control: () -> Content) -> some View {
        HStack(spacing: 10) {
            Text(title)
            Spacer()
            control()
        }
    }

    private func slider(_ title: String, value: Binding<Double>, range: ClosedRange<Double>,
                        step: Double, label: String) -> some View {
        VStack {
            row(title) { Text(label).monospacedDigit() }
            Slider(value: value, in: range, step: step).accessibilityLabel(title).accessibilityValue(label)
        }
    }

    private func save() async {
        guard !saving, state.configuration == original else { return }
        saving = true
        defer { saving = false }
        config.activeProfile = nil
        state.configuration = config
        guard await state.saveConfiguration() else {
            if state.configuration == config { state.configuration = original }
            saveError = state.bannerMessage?.detail ?? "Anvil couldn’t save the model settings."
            return
        }
        dismiss()
    }
}
