import AnvilCore
import SwiftUI

struct StorageDriveList: View {
    let state: AnvilAppState
    @State private var volumeToDisconnect: StorageVolume?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            AnvilSectionHeader("Connected Drives", systemImage: "externaldrive") {
                Button("Refresh Drives", systemImage: "arrow.clockwise") {
                    Task { await state.refreshStorageSnapshot() }
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .help("Refresh Drives")
            }
            if state.allVolumes.isEmpty {
                Text("No drives found. Connect a drive and refresh the list.")
                    .foregroundStyle(.secondary)
            }
            ForEach(state.allVolumes) { volume in
                if volume.id != state.allVolumes.first?.id { Divider() }
                volumeRow(volume)
            }
        }
        .anvilReadingCard()
        .confirmationDialog(
            "Eject “\(volumeToDisconnect?.name ?? "")”?",
            isPresented: Binding(
                get: { volumeToDisconnect != nil },
                set: { if !$0 { volumeToDisconnect = nil } }
            ),
            titleVisibility: .visible,
            presenting: volumeToDisconnect
        ) { volume in
            Button(requiresStop(volume) ? "Stop Server and Eject" : "Eject", role: .destructive) {
                Task { await state.prepareToDisconnect(volume: volume, ejectAfterStopping: true) }
            }
            if requiresStop(volume) {
                Button("Stop Server Only") {
                    Task { await state.prepareToDisconnect(volume: volume, ejectAfterStopping: false) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { volume in
            if requiresStop(volume) {
                Text("Anvil will unload the model and stop the server before ejecting this drive.")
            }
        }
    }

    private func volumeRow(_ volume: StorageVolume) -> some View {
        let dependencies = state.dependentPaths(on: volume, includePaths: false)
        let used = max(0, volume.totalBytes - volume.availableBytes)
        let fraction = volume.totalBytes > 0 ? min(1, Double(used) / Double(volume.totalBytes)) : 0
        return HStack(spacing: 14) {
            Image(systemName: volume.isExternal ? "externaldrive.fill" : "internaldrive.fill")
                .font(.title2)
                .foregroundStyle(.secondary)
                .accessibilityLabel(volume.isExternal ? "External" : "Internal")
            VStack(alignment: .leading, spacing: 4) {
                Text(volume.name)
                    .font(.body.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(volume.mountPath)
                if volume.isLikelyBackupVolume {
                    Label("Time Machine backup", systemImage: "clock.arrow.circlepath")
                        .foregroundStyle(.secondary)
                } else if !dependencies.isEmpty {
                    Text(dependencies.joined(separator: " · "))
                        .lineLimit(2)
                        .foregroundStyle(.secondary)
                        .help(state.dependentPaths(on: volume).joined(separator: "\n"))
                }
            }
            .font(.callout)
            .frame(maxWidth: .infinity, alignment: .leading)
            VStack(alignment: .leading, spacing: 6) {
                Text("\(AnvilFormatting.bytes(volume.availableBytes)) free of \(AnvilFormatting.bytes(volume.totalBytes))")
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
                ProgressView(value: fraction)
                    .tint(fraction > 0.95 ? AnvilTheme.statusWarning : AnvilTheme.accent)
                    .accessibilityLabel("Used space on \(volume.name)")
                    .accessibilityValue(AnvilFormatting.bytes(used))
            }
            .frame(minWidth: 162, maxWidth: 260)
            HStack(spacing: 14) {
                Button("Show in Finder", systemImage: "folder") {
                    state.revealInFinder(path: volume.mountPath)
                }
                .help("Show \(volume.name) in Finder")
                if volume.isExternal {
                    Button("Eject…", systemImage: "eject") {
                        volumeToDisconnect = volume
                    }
                    .help("Eject \(volume.name)")
                    .disabled(state.isPerformingAction)
                }
            }
            .frame(width: 52, alignment: .leading)
            .buttonStyle(.borderless)
            .labelStyle(.iconOnly)
        }
    }

    private func requiresStop(_ volume: StorageVolume) -> Bool {
        state.isServerRunning && !state.dependentPaths(on: volume).isEmpty
    }
}
