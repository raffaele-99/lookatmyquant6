import Foundation

/// Selectable time window for live telemetry charts.
public enum TelemetryWindow: TimeInterval, CaseIterable, Identifiable, Equatable, Sendable {
    /// Trailing 1-minute window.
    case oneMinute = 60
    /// Trailing 5-minute window.
    case fiveMinutes = 300
    /// Trailing 15-minute window.
    case fifteenMinutes = 900

    /// Stable identifier matching the window duration.
    public var id: TimeInterval { rawValue }

    /// Compact label for segmented chart controls.
    public var label: String {
        switch self {
        case .oneMinute: return "1m"
        case .fiveMinutes: return "5m"
        case .fifteenMinutes: return "15m"
        }
    }
}

/// Single time-stamped telemetry sample captured from `ServerStatus`.
public struct TelemetrySample: Equatable, Identifiable, Sendable {
    /// Unique sample identifier.
    public let id: UUID

    /// Capture timestamp.
    public let timestamp: Date

    /// Active MLX unified memory (or system used memory fallback) in bytes.
    public let activeMemoryBytes: Int64

    /// Host-wide swap usage in bytes.
    public let swapUsedBytes: Int64

    /// Observed decode throughput (tok/s) when a request completed on this sample; `nil` during idle polls.
    public let decodeTps: Double?

    /// Observed prefill throughput (tok/s) when a request completed on this sample; `nil` during idle polls.
    public let prefillTps: Double?

    /// Creates a telemetry sample.
    public init(
        id: UUID = UUID(),
        timestamp: Date,
        activeMemoryBytes: Int64,
        swapUsedBytes: Int64 = 0,
        decodeTps: Double? = nil,
        prefillTps: Double? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.activeMemoryBytes = max(0, activeMemoryBytes)
        self.swapUsedBytes = max(0, swapUsedBytes)
        self.decodeTps = decodeTps
        self.prefillTps = prefillTps
    }

    /// Indicates whether this sample carries an actual request throughput observation.
    public var hasThroughputEvent: Bool {
        decodeTps != nil || prefillTps != nil
    }
}

/// Bounded 15-minute time-series telemetry store that records memory polls and genuine request completions.
public struct TelemetryHistory: Equatable, Sendable {
    /// Maximum retention horizon in seconds (15 minutes).
    public static let retentionSeconds: TimeInterval = TelemetryWindow.fifteenMinutes.rawValue

    /// Chronologically ordered telemetry samples within the retention window.
    public private(set) var samples: [TelemetrySample]

    /// Deduplicated recent request completion metrics within the retention window.
    public private(set) var requestMetrics: [RequestMetric]

    private var lastObservedRequestsServed: Int?
    private var lastRecordedRequestTimestamp: Double?

    /// Creates an empty telemetry history store.
    public init(
        samples: [TelemetrySample] = [],
        requestMetrics: [RequestMetric] = []
    ) {
        self.samples = samples
        self.requestMetrics = requestMetrics
        self.lastObservedRequestsServed = nil
        self.lastRecordedRequestTimestamp = requestMetrics.map(\.timestamp).max()
    }

    // MARK: - Recording

    /// Records a new `ServerStatus` poll without duplicating stale throughput metrics across idle polls.
    public mutating func record(status: ServerStatus, at timestamp: Date = Date()) {
        let activeMemory = status.memory?.activeBytes ?? status.systemMemory?.usedBytes ?? 0
        let swapUsed = status.systemMemory?.swapUsedBytes ?? 0

        var observedDecodeTps: Double?
        var observedPrefillTps: Double?

        // 1. Ingest any newly completed per-request telemetry entries from `recentRequests`.
        let sortedIncoming = status.recentRequests.sorted { $0.timestamp < $1.timestamp }
        var newMetrics: [RequestMetric] = []
        for metric in sortedIncoming {
            if let lastTimestamp = lastRecordedRequestTimestamp, metric.timestamp <= lastTimestamp {
                continue
            }
            newMetrics.append(metric)
        }

        if let newestMetric = newMetrics.last {
            requestMetrics.append(contentsOf: newMetrics)
            lastRecordedRequestTimestamp = newestMetric.timestamp
            observedDecodeTps = newestMetric.decodeTps
            observedPrefillTps = newestMetric.prefillTps
        } else {
            // 2. Fallback when `recentRequests` is absent: emit throughput only when `requestsServed` advances.
            let served = status.requestsServed
            let didAdvance: Bool
            if let previous = lastObservedRequestsServed {
                if served < previous {
                    // Server restarted; emit only if requests already completed in the new session.
                    didAdvance = served > 0
                } else {
                    didAdvance = served > previous
                }
            } else {
                // First poll: only emit if server already reports completed requests.
                didAdvance = served > 0
            }

            if didAdvance {
                observedDecodeTps = status.lastGenerationTps
                observedPrefillTps = status.lastPrefillTps
            }
        }

        lastObservedRequestsServed = status.requestsServed

        let sample = TelemetrySample(
            timestamp: timestamp,
            activeMemoryBytes: activeMemory,
            swapUsedBytes: swapUsed,
            decodeTps: observedDecodeTps,
            prefillTps: observedPrefillTps
        )
        samples.append(sample)
        prune(olderThan: timestamp.addingTimeInterval(-Self.retentionSeconds))
    }

    /// Appends a preconstructed sample and prunes entries older than the 15-minute retention window.
    public mutating func recordSample(_ sample: TelemetrySample) {
        samples.append(sample)
        prune(olderThan: sample.timestamp.addingTimeInterval(-Self.retentionSeconds))
    }

    /// Removes all recorded samples and request metrics.
    public mutating func clear() {
        samples.removeAll()
        requestMetrics.removeAll()
        lastObservedRequestsServed = nil
        lastRecordedRequestTimestamp = nil
    }

    // MARK: - Window Queries

    /// Returns all samples falling within `window` ending at `referenceDate` (defaults to the latest sample date).
    public func samples(
        in window: TelemetryWindow,
        referenceDate: Date? = nil
    ) -> [TelemetrySample] {
        guard let anchor = referenceDate ?? samples.last?.timestamp else {
            return []
        }
        let cutoff = anchor.addingTimeInterval(-window.rawValue)
        return samples.filter { $0.timestamp >= cutoff && $0.timestamp <= anchor }
    }

    /// Returns only samples within `window` that correspond to real request throughput observations.
    public func throughputSamples(
        in window: TelemetryWindow,
        referenceDate: Date? = nil
    ) -> [TelemetrySample] {
        samples(in: window, referenceDate: referenceDate).filter(\.hasThroughputEvent)
    }

    /// Returns the peak active memory observed within `window`.
    public func peakActiveMemoryBytes(
        in window: TelemetryWindow,
        referenceDate: Date? = nil
    ) -> Int64 {
        samples(in: window, referenceDate: referenceDate).map(\.activeMemoryBytes).max() ?? 0
    }

    /// Returns the mean decode throughput (tok/s) across completed requests within `window`.
    public func averageDecodeTps(
        in window: TelemetryWindow,
        referenceDate: Date? = nil
    ) -> Double? {
        let values = samples(in: window, referenceDate: referenceDate).compactMap(\.decodeTps)
        guard !values.isEmpty else { return nil }
        return values.reduce(0.0, +) / Double(values.count)
    }

    // MARK: - Private Pruning

    private mutating func prune(olderThan cutoff: Date) {
        samples.removeAll { $0.timestamp < cutoff }
        let cutoffEpoch = cutoff.timeIntervalSince1970
        requestMetrics.removeAll { $0.timestamp < cutoffEpoch }
    }
}
