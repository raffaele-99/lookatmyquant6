import AnvilCore
import SwiftUI

struct ModelStage: View {
    let state: AnvilAppState
    let compact: Bool

    private var status: ServerStatus? { state.serverStatus }
    private var reference: String { status?.model ?? state.configuration.model }

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 10) {
                ServerStatusLabel(state: state)
                    .foregroundStyle(.secondary)
                Text(modelName)
                    .font(.system(size: compact ? 27 : 34, weight: .bold))
                    .lineLimit(2)
                    .minimumScaleFactor(0.8)
                    .truncationMode(.middle)
                    .accessibilityAddTraits(.isHeader)
                Text(details)
                    .font(.title3)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(reference)
                action
                    .padding(.top, 10)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(compact ? 22 : 32)
            AnvilMetalHeroView(isInferenceActive: state.isInferenceActive)
                .frame(width: compact ? 210 : 318, height: compact ? 144 : 198)
                .accessibilityHidden(true)
                .padding(.trailing, compact ? 8 : 20)
        }
        .frame(minHeight: compact ? 200 : 240)
        .background(AnvilTheme.stage)
        .clipShape(RoundedRectangle(cornerRadius: AnvilTheme.cardRadius, style: .continuous))
        .modifier(ContrastBorder())
    }

    private var modelName: String {
        if let tier = state.catalogTier(for: reference) { return tier.family.displayName }
        if let local = state.checkpoint(for: reference) { return local.family.displayName }
        return state.activeModelDisplayName
    }

    private var details: String {
        let local = state.checkpoint(for: reference)
        var items: [String] = []
        if let tier = state.catalogTier(for: reference) {
            items.append(tier.shortName)
        } else if let local {
            items += [local.name, local.volumeName]
        }
        if let profile = state.activeProfileObject { items.append(profile.name) }
        if let preset = status?.preset ?? state.configuration.preset { items.append(preset) }
        if let format = status?.format ?? local?.format, !format.isEmpty { items.append(format) }
        if status?.swiftOverlay ?? state.configuration.swiftOverlay { items.append("Swift") }
        switch status?.drafter ?? state.configuration.drafter {
        case "dflash2": items.append("DFlash-2")
        case "mtp", "mtp_stock": items.append("MTP")
        case "mtp_rtr2": items.append("MTP RTR2")
        default: break
        }
        return items.isEmpty ? state.hardware.summaryLabel : items.joined(separator: " · ")
    }

    @ViewBuilder
    private var action: some View {
        if let download = status?.download, download.active {
            VStack(alignment: .leading, spacing: 6) {
                ProgressView(value: download.progress)
                Text("\(AnvilFormatting.bytes(download.completedBytes)) downloaded")
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        } else if state.isPerformingAction || status?.phase.isTransitioning == true ||
                    (state.isServerRunning && status == nil) {
            ProgressView().controlSize(.small)
        } else {
            primaryAction
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .buttonBorderShape(.capsule)
        }
    }

    @ViewBuilder
    private var primaryAction: some View {
        if !state.storageGuard.isOK {
            Button("Review Storage", systemImage: "externaldrive") { state.selectedSection = .storage }
        } else if status?.phase == .ready {
            Button("Connect a Client", systemImage: "link") { state.selectedSection = .clients }
        } else if state.needsDownloadFolder {
            Button("Choose Download Folder", systemImage: "folder") { state.selectedSection = .storage }
        } else if state.isServerRunning {
            let unloaded = status?.phase == .unloaded
            Button(unloaded ? "Load Model" : "Reload Model", systemImage: unloaded ? "play.fill" : "arrow.clockwise") {
                Task { await state.reloadServer() }
            }
        } else {
            Button(state.requiresDownload ? "Download and Start" : "Start Server",
                   systemImage: state.requiresDownload ? "arrow.down.circle" : "play.fill") {
                Task { await state.startServer() }
            }
        }
    }
}
