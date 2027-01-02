import AnvilCore
import Charts
import SwiftUI

public struct TelemetryChartsView: View {
    @Bindable private var state: AnvilAppState

    public init(state: AnvilAppState) {
        self.state = state
    }

    public var body: some View {
        let end = state.serverStatus?.memory == nil ? Date.now : state.telemetryHistory.samples.last?.timestamp ?? Date.now
        let interval = end.addingTimeInterval(-state.telemetryWindow.rawValue)...end
        let samples = state.telemetryHistory.samples(in: state.telemetryWindow, referenceDate: end)
        let events = samples.filter(\.hasThroughputEvent)
        return HStack(alignment: .top, spacing: 24) {
            VStack(spacing: 12) {
                AnvilSectionHeader("Throughput") {
                    legend("Decode")
                    legend("Prefill", dashed: true)
                }
                .frame(height: 24)
                if events.isEmpty {
                    Label("Waiting for a request", systemImage: "waveform.path")
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, minHeight: 128)
                } else {
                    Chart(events) { sample in
                        if let decode = sample.decodeTps {
                            throughput(sample.timestamp, value: decode, name: "Decode")
                        }
                        if let prefill = sample.prefillTps {
                            throughput(sample.timestamp, value: prefill, name: "Prefill", dashed: true)
                        }
                    }
                    .telemetryAxes(interval, unit: "tok/s", empty: false)
                }
            }
            VStack(spacing: 12) {
                AnvilSectionHeader("GPU Memory") {
                    Picker("Chart interval", selection: $state.telemetryWindow) {
                        ForEach(TelemetryWindow.allCases) { window in
                            Text(window.label).tag(window)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 126)
                    .help("Time range for both charts")
                }
                .frame(height: 24)
                Chart(samples) { sample in
                    let value = Double(sample.activeMemoryBytes) / 1_073_741_824
                    AreaMark(x: .value("Time", sample.timestamp), y: .value("GB", value))
                        .foregroundStyle(.linearGradient(
                            colors: [AnvilTheme.chartPrimary.opacity(0.19), AnvilTheme.chartPrimary.opacity(0.01)],
                            startPoint: .top, endPoint: .bottom
                        ))
                    LineMark(x: .value("Time", sample.timestamp), y: .value("GB", value))
                        .foregroundStyle(AnvilTheme.chartPrimary)
                        .lineStyle(StrokeStyle(lineWidth: 1.75))
                    if samples.count == 1 {
                        PointMark(x: .value("Time", sample.timestamp), y: .value("GB", value))
                            .foregroundStyle(AnvilTheme.chartPrimary)
                            .symbolSize(18)
                    }
                }
                .telemetryAxes(interval, unit: "GB", empty: samples.isEmpty)
            }
        }
        .anvilReadingCard()
    }

    @ChartContentBuilder
    private func throughput(_ time: Date, value: Double, name: String, dashed: Bool = false) -> some ChartContent {
        let color = dashed ? AnvilTheme.chartSecondary : AnvilTheme.chartPrimary
        LineMark(x: .value("Time", time), y: .value("tok/s", value), series: .value("Metric", name))
            .foregroundStyle(color)
            .lineStyle(StrokeStyle(lineWidth: 1.75, dash: dashed ? [4, 3] : []))
        PointMark(x: .value("Time", time), y: .value("tok/s", value))
            .foregroundStyle(color)
            .symbolSize(14)
    }

    private func legend(_ label: String, dashed: Bool = false) -> some View {
        HStack(spacing: 4) {
            Path { path in
                path.move(to: CGPoint(x: 0, y: 4))
                path.addLine(to: CGPoint(x: 14, y: 4))
            }
            .stroke(dashed ? AnvilTheme.chartSecondary : AnvilTheme.chartPrimary,
                    style: StrokeStyle(lineWidth: 2, dash: dashed ? [4, 3] : []))
            .frame(width: 14, height: 8)
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }
}

private extension View {
    func telemetryAxes(_ interval: ClosedRange<Date>, unit: String, empty: Bool) -> some View {
        let time: Date.FormatStyle = interval.upperBound.timeIntervalSince(interval.lowerBound) <= 60
            ? .dateTime.hour().minute().second()
            : .dateTime.hour().minute()
        return chartXScale(domain: interval, range: .plotDimension(startPadding: 4, endPadding: 4))
            .chartPlotStyle { plot in
                plot.background {
                    if empty {
                        VStack(spacing: 0) {
                            ForEach(0..<4) { index in
                                if index > 0 { Spacer() }
                                Rectangle().fill(AnvilTheme.separator).frame(height: 0.5)
                            }
                        }
                    }
                }
            }
            .chartYAxis {
                if !empty {
                    AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) {
                        AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                            .foregroundStyle(AnvilTheme.separator)
                        AxisValueLabel().font(.caption.monospacedDigit())
                    }
                }
            }
            .chartYAxisLabel(position: .leading, alignment: .center) {
                Text(unit).font(.caption).foregroundStyle(AnvilTheme.steel)
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                    AxisValueLabel(format: time)
                        .font(.caption.monospacedDigit())
                }
            }
            .frame(height: 128)
            .accessibilityValue(empty ? "No samples" : unit)
    }
}
