import LookAtMyQuantCore
import SwiftUI

struct ModelStepView: View {
    @ObservedObject var serverManager: ServerManager
    @Binding var selectedTier: ModelTier

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                // Detected Mac card
                HStack(spacing: 12) {
                    Image(systemName: "cpu")
                        .font(.title2)
                        .foregroundStyle(.tint)
                        .frame(width: 34)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(serverManager.hardware.summaryLabel)
                            .font(.subheadline.weight(.semibold))
                        Text(serverManager.recommendation.reason)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(.tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

                Text("Choose a Qwen4-35B-A3B Checkpoint")
                    .font(.subheadline.weight(.semibold))

                VStack(spacing: 8) {
                    ForEach(ModelCatalog.allTiers) { tier in
                        modelOptionRow(tier)
                    }
                }
            }
            .padding(20)
        }
    }

    private func modelOptionRow(_ tier: ModelTier) -> some View {
        let fit = serverManager.recommendation.fit(for: tier)
        let isSelected = selectedTier.repoId == tier.repoId
        let isRecommendedPrimary = serverManager.recommendation.primaryTier.repoId == tier.repoId
        let ramRatio = min(1.0, tier.ramGB / max(1.0, serverManager.hardware.memoryGB))
        let diskRatio = min(1.0, tier.compactDiskGB / 30.0)
        let localStatus = serverManager.downloadStatuses[tier.repoId] ?? .notDownloaded

        return Button {
            selectedTier = tier
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .center, spacing: 8) {
                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                        .font(.title3)

                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(tier.displayName)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.primary)
                            if isRecommendedPrimary {
                                Text("Best Match")
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(.white)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.accentColor, in: Capsule())
                            }
                            FitBadgeView(fit: fit)
                            if case .downloaded(let bytes) = localStatus {
                                MetricChipView(text: "Cached · \(Formatting.bytes(bytes))", tint: .green)
                            }
                        }
                        Text(tier.tagline)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }

                HStack(spacing: 16) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text("RAM")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(Formatting.gigabytes(tier.ramGB, decimals: 2))
                                .font(.caption2.monospacedDigit())
                        }
                        MeterBarView(
                            fraction: ramRatio,
                            tint: fit == .tooLarge ? .red : (fit == .tight ? .orange : .green)
                        )
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            Text("Download")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(Formatting.gigabytes(tier.compactDiskGB, decimals: 2))
                                .font(.caption2.monospacedDigit())
                        }
                        MeterBarView(fraction: diskRatio, tint: .blue)
                    }
                }
                .padding(.leading, 28)
            }
            .padding(12)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(isSelected ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(isSelected ? Color.accentColor : Color.clear, lineWidth: 1.5)
            )
        }
        .buttonStyle(.plain)
    }
}
