import LookAtMyQuantCore
import SwiftUI

struct ModelStepView: View {
    @ObservedObject var serverManager: ServerManager
    @Binding var selectedTier: ModelTier

    var body: some View {
        Form {
            Section {
                ForEach(ModelCatalog.allTiers) { tier in
                    let isSelected = selectedTier.repoId == tier.repoId
                    let isPrimary = serverManager.recommendation.primaryTier.repoId == tier.repoId
                    let fit = serverManager.recommendation.fit(for: tier)
                    let localStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded

                    Button {
                        selectedTier = tier
                    } label: {
                        HStack(alignment: .center, spacing: 10) {
                            Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)

                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 8) {
                                    Text(tier.displayName)
                                        .font(.body.weight(isSelected ? .medium : .regular))
                                        .foregroundStyle(.primary)

                                    if isPrimary {
                                        Text("Recommended")
                                            .font(.caption.weight(.medium))
                                            .foregroundStyle(Color.accentColor)
                                    } else if fit == .tight {
                                        Text("Tight")
                                            .font(.caption)
                                            .foregroundStyle(.orange)
                                    } else if fit == .tooLarge {
                                        Text("Too large")
                                            .font(.caption)
                                            .foregroundStyle(.red)
                                    }
                                }

                                Text(specLine(for: tier, localStatus: localStatus))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }

                            Spacer()
                        }
                        .contentShape(Rectangle())
                        .padding(.vertical, 2)
                    }
                    .buttonStyle(.plain)
                }
            } header: {
                Text(serverManager.hardware.summaryLabel)
            }
        }
        .formStyle(.grouped)
    }

    private func specLine(for tier: ModelTier, localStatus: LocalDownloadStatus) -> String {
        let ram = "\(Formatting.gigabytes(tier.ramGB)) RAM"
        let disk: String
        if localStatus.isAvailableLocally {
            disk = "Downloaded"
        } else {
            disk = "\(Formatting.gigabytes(tier.compactDiskGB)) download"
        }
        return "\(ram) · \(disk)"
    }
}
