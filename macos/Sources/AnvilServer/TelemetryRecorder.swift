import AnvilCore
import Foundation

/// Immutable point-in-time snapshot of non-content inference telemetry.
public struct TelemetrySnapshot: Equatable, Sendable {
    /// Number of inference requests currently executing.
    public let activeRequests: Int

    /// Cumulative number of completed inference requests.
    public let requestsServed: Int

    /// Most recently observed prompt prefill throughput in tokens per second.
    public let lastPrefillTps: Double?

    /// Most recently observed output decode throughput in tokens per second.
    public let lastGenerationTps: Double?

    /// Bounded chronological list of recent per-request numeric telemetry entries.
    public let recentRequests: [RequestMetric]

    /// Creates a telemetry snapshot.
    public init(
        activeRequests: Int,
        requestsServed: Int,
        lastPrefillTps: Double?,
        lastGenerationTps: Double?,
        recentRequests: [RequestMetric]
    ) {
        self.activeRequests = activeRequests
        self.requestsServed = requestsServed
        self.lastPrefillTps = lastPrefillTps
        self.lastGenerationTps = lastGenerationTps
        self.recentRequests = recentRequests
    }
}

/// Bounded ring-buffer actor recording strictly non-content per-request inference metrics.
///
/// Never stores prompt text, assistant completions, or tool payloads.
public actor TelemetryRecorder {
    /// Default ring-buffer capacity matching Anvil's telemetry window.
    public static let defaultMaxCount = 64

    /// Maximum number of `RequestMetric` entries retained in memory.
    public let maxCount: Int

    private var ring: [RequestMetric] = []
    private var activeRequestsCount: Int = 0
    private var totalServedCount: Int = 0
    private var latestPrefillTps: Double?
    private var latestGenerationTps: Double?

    /// Creates a telemetry recorder retaining up to `maxCount` recent entries.
    public init(maxCount: Int = TelemetryRecorder.defaultMaxCount) {
        self.maxCount = max(1, maxCount)
        self.ring.reserveCapacity(self.maxCount)
    }

    // MARK: - Request Lifecycle

    /// Marks the start of an active inference request.
    public func beginRequest() {
        activeRequestsCount += 1
    }

    /// Marks the end of an active inference request without recording a metric.
    public func endRequest() {
        activeRequestsCount = max(0, activeRequestsCount - 1)
    }

    /// Records a completed request's numeric telemetry entry into the bounded ring buffer.
    public func record(_ metric: RequestMetric) {
        totalServedCount += 1
        if let prefill = metric.prefillTps {
            latestPrefillTps = prefill
        }
        if let decode = metric.decodeTps {
            latestGenerationTps = decode
        }
        if ring.count >= maxCount {
            ring.removeFirst(ring.count - maxCount + 1)
        }
        ring.append(metric)
    }

    // MARK: - Queries

    /// Returns the number of currently executing inference requests.
    public func activeRequests() -> Int {
        activeRequestsCount
    }

    /// Returns the cumulative number of completed requests recorded.
    public func requestsServed() -> Int {
        totalServedCount
    }

    /// Returns the most recently measured prompt prefill throughput in tok/s.
    public func lastPrefillTps() -> Double? {
        latestPrefillTps
    }

    /// Returns the most recently measured output decode throughput in tok/s.
    public func lastGenerationTps() -> Double? {
        latestGenerationTps
    }

    /// Returns recent non-content request metrics in chronological order.
    public func recentRequests() -> [RequestMetric] {
        ring
    }

    /// Returns a consistent atomic snapshot of all telemetry counters and recent entries.
    public func snapshot() -> TelemetrySnapshot {
        TelemetrySnapshot(
            activeRequests: activeRequestsCount,
            requestsServed: totalServedCount,
            lastPrefillTps: latestPrefillTps,
            lastGenerationTps: latestGenerationTps,
            recentRequests: ring
        )
    }

    /// Clears recorded metrics and resets counters.
    public func reset() {
        ring.removeAll(keepingCapacity: true)
        activeRequestsCount = 0
        totalServedCount = 0
        latestPrefillTps = nil
        latestGenerationTps = nil
    }
}
