import AnvilCore
import SwiftUI

public struct OverviewView: View {
    @Bindable private var state: AnvilAppState

    public init(state: AnvilAppState) {
        self.state = state
    }

    private var status: ServerStatus? { state.serverStatus }

    public var body: some View {
        GeometryReader { bounds in
            let compact = bounds.size.width < 795
            AnvilPage {
                ModelStage(state: state, compact: compact)
                if let error = status?.error, !error.isEmpty {
                    HStack(spacing: 16) {
                        Label(error, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(AnvilTheme.statusError)
                            .textSelection(.enabled)
                        Spacer()
                        Button("View Logs") { state.selectedSection = .logs }
                    }
                    .anvilReadingCard()
                }
                if let status, status.phase == .ready || status.busy {
                    liveMetrics(status)
                    if !state.telemetryHistory.samples.isEmpty {
                        TelemetryChartsView(state: state)
                    }
                }
                let layout = compact
                    ? AnyLayout(VStackLayout(spacing: AnvilTheme.sectionSpacing))
                    : AnyLayout(HStackLayout(alignment: .top, spacing: AnvilTheme.sectionSpacing))
                layout {
                    if status?.systemMemory != nil {
                        memory
                    } else {
                        storageSummary
                    }
                    runtime
                }
                if let status, !status.recentRequests.isEmpty {
                    RecentRequestsTableView(requests: status.recentRequests)
                } else if status?.phase == .ready, !state.telemetryHistory.requestMetrics.isEmpty {
                    RecentRequestsTableView(requests: state.telemetryHistory.requestMetrics)
                } else {
                    clientLink
                }
            }
        }
    }

    private func liveMetrics(_ status: ServerStatus) -> some View {
        HStack(spacing: 12) {
            if status.lastGenerationTps != nil || status.lastPrefillTps != nil {
                metric("Decode", status.lastGenerationTps.map(AnvilFormatting.tokensPerSecond))
                metric("Prefill", status.lastPrefillTps.map(AnvilFormatting.tokensPerSecond))
            }
            if let memory = status.memory {
                metric("GPU Memory", AnvilFormatting.bytes(memory.activeBytes))
            }
            if let memory = status.systemMemory {
                metric("Swap", AnvilFormatting.bytes(memory.swapUsedBytes))
            }
        }
        .padding(.horizontal, 12)
    }

    private var clientLink: some View {
        Button {
            state.selectedSection = .clients
        } label: {
            HStack(spacing: 16) {
                Image(systemName: "point.3.connected.trianglepath.dotted")
                    .font(.title)
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Client Setup").font(.title3.weight(.semibold))
                    Text(status?.phase == .ready
                         ? "Send a request from your client to see generation speed and timings here."
                         : "Get the server address and setup instructions for your app.")
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.right").foregroundStyle(.tertiary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .anvilReadingCard()
    }

    private var storageSummary: some View {
        VStack(alignment: .leading, spacing: 12) {
            AnvilSectionHeader("This Mac", systemImage: "desktopcomputer") {
                Button("Storage") { state.selectedSection = .storage }
                    .buttonStyle(.link)
            }
            Text(state.hardware.summaryLabel)
                .font(.body.weight(.medium))
            Divider()
            summaryRow("Model", modelSource)
            summaryRow("Disk Prompt Cache", state.configuration.promptCacheDir == nil
                       ? "Off" : AnvilFormatting.gigabytes(state.configuration.promptCacheGb, decimals: 0))
        }
        .frame(maxWidth: .infinity, minHeight: 146, alignment: .top)
        .anvilReadingCard()
    }

    private func summaryRow(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).foregroundStyle(.secondary)
            Spacer()
            Text(value).lineLimit(1).truncationMode(.middle)
        }
        .accessibilityElement(children: .combine)
    }

    private var modelSource: String {
        switch state.configuredChoice {
        case .local(let item): item.volumeName
        case .catalog(let tier):
            state.downloadStatus(for: tier)?.isAvailableLocally == true ? "Downloaded" : "Hugging Face"
        case nil: "Custom"
        }
    }

    private func metric(_ name: String, _ value: String?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(name).foregroundStyle(.secondary)
            Text(value ?? "—")
                .font(.system(size: 22, weight: .medium).monospacedDigit())
                .lineLimit(1)
                .minimumScaleFactor(0.72)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private var memory: some View {
        let sample = status?.systemMemory
        return VStack(spacing: 10) {
            AnvilSectionHeader("Memory", systemImage: "memorychip") {
                if let sample, sample.totalBytes > 0 {
                    Text("\(AnvilFormatting.bytes(sample.usedBytes)) / \(AnvilFormatting.bytes(sample.totalBytes))")
                        .font(.callout.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
                usage("App", sample?.appBytes, of: sample?.totalBytes)
                usage("Wired", sample?.wiredBytes, of: sample?.totalBytes)
                usage("Compressed", sample?.compressedBytes, of: sample?.totalBytes)
                usage("Swap", sample?.swapUsedBytes, of: sample?.swapTotalBytes)
            }
            if let pressure = sample?.pressure, ["warning", "critical"].contains(pressure.lowercased()) {
                Label("Memory pressure: \(pressure)", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(AnvilTheme.statusError)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 146, alignment: .top)
        .anvilReadingCard()
    }

    private func usage(_ name: String, _ bytes: Int64?, of total: Int64?) -> some View {
        let fraction = Double(bytes ?? 0) / Double(max(1, total ?? 0))
        return GridRow {
            Text(name).foregroundStyle(.secondary)
            ProgressView(value: min(1, max(0, fraction)))
                .controlSize(.small)
                .accessibilityHidden(true)
            Text(bytes.map(AnvilFormatting.bytes) ?? "—")
                .monospacedDigit()
                .gridColumnAlignment(.trailing)
        }
        .font(.callout)
    }

    private var runtime: some View {
        VStack(alignment: .leading, spacing: 12) {
            AnvilSectionHeader("Runtime", systemImage: "cpu") {
                Button("Models") { state.selectedSection = .models }
                    .buttonStyle(.link)
            }
            HStack(alignment: .top, spacing: 8) {
                spec("Context", AnvilFormatting.contextLength(status?.contextLength ?? state.configuration.context))
                spec("KV Cache", status?.kvMode ?? state.configuration.globalKv)
                if let status {
                    spec("Requests", status.requestsServed.formatted())
                    spec("Uptime", AnvilFormatting.uptime(status.uptimeSeconds))
                }
            }
            summaryRow("GPU Capacity", "\(state.liveCapacity)%")
                .monospacedDigit()
            Slider(value: Binding(
                get: { Double(state.liveCapacity) },
                set: { state.setCapacity(Int($0.rounded())) }
            ), in: Double(AnvilConfiguration.minCapacity)...Double(AnvilConfiguration.maxCapacity),
               step: Double(AnvilConfiguration.capacityStep)) { Text("GPU Capacity") }
                .labelsHidden()
                .accessibilityValue("\(state.liveCapacity)%")
                .help("Lower the limit to leave more GPU time for other apps.")
        }
        .frame(maxWidth: .infinity, minHeight: 146, alignment: .top)
        .anvilReadingCard()
    }

    private func spec(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label).font(.callout).foregroundStyle(.secondary)
            Text(value).font(.callout.monospacedDigit()).lineLimit(1).minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}
