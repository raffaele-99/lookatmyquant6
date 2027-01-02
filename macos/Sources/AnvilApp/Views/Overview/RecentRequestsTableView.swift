import AnvilCore
import SwiftUI

public struct RecentRequestsTableView: View {
    private let requests: [RequestMetric]

    public init(requests: [RequestMetric]) {
        self.requests = Array(requests.sorted { $0.timestamp > $1.timestamp }.prefix(8))
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            AnvilSectionHeader("Recent Requests", systemImage: "clock")
            Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 8) {
                GridRow {
                    Text("Time").gridColumnAlignment(.leading)
                    Text("Prompt")
                    Text("Cached")
                    Text("Generated")
                    Text("First Token").help("Time to first token")
                    Text("Decode")
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                Divider()
                ForEach(requests) { request in
                    GridRow {
                        Text(request.date, format: .dateTime.hour().minute().second())
                            .frame(maxWidth: .infinity, alignment: .leading)
                        cell(request.promptTokens.formatted())
                        cell(request.cachedTokens > 0 ? request.cachedTokens.formatted() : request.cacheHit ? "Hit" : "—")
                        cell(request.genTokens.formatted())
                        cell(request.ttftMs.map(AnvilFormatting.milliseconds) ?? "—")
                        cell(request.decodeTps.map(AnvilFormatting.tokensPerSecond) ?? "—")
                    }
                }
            }
            .lineLimit(1)
            .font(.callout.monospacedDigit())
        }
        .anvilReadingCard()
    }

    private func cell(_ value: String) -> some View {
        Text(value).frame(maxWidth: .infinity, alignment: .trailing)
    }
}
