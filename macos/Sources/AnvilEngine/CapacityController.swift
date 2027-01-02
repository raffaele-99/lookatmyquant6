import AnvilCore
import Foundation
import os

/// Paces completed GPU work to maintain a configurable duty cycle.
///
/// Share one controller across prefill and decode. A live capacity change wakes every
/// pending pause and recalculates its deadline from the original start time.
public final class CapacityController: Sendable {
    private struct State {
        var capacity: Int
        var sleepers: [UUID: Task<Void, Error>] = [:]
    }

    private let state: OSAllocatedUnfairLock<State>

    /// Creates a controller with the same percentage steps as the server configuration.
    public init(initial: Int = AnvilConfiguration.defaultCapacity) {
        state = OSAllocatedUnfairLock(initialState: State(capacity: AnvilConfiguration.normalizedCapacity(initial)))
    }

    /// The active percentage, from 20 to 100 in steps of ten.
    public var capacity: Int {
        state.withLock { $0.capacity }
    }

    /// Sets the target and returns the effective percentage.
    @discardableResult
    public func setCapacity(_ percent: Int) -> Int {
        let value = AnvilConfiguration.normalizedCapacity(percent)
        let sleepers = state.withLock { state -> [Task<Void, Error>] in
            guard state.capacity != value else { return [] }
            state.capacity = value
            return Array(state.sleepers.values)
        }
        for sleeper in sleepers {
            sleeper.cancel()
        }
        return value
    }

    /// Suspends the caller for the idle part of a work interval.
    ///
    /// - Parameter active: Wall time for the preceding GPU work, including synchronisation.
    /// - Returns: The actual pause. Full capacity bypasses the clock and sleep task.
    /// - Throws: `CancellationError` if the caller cancels the request.
    @discardableResult
    public func pace(active: Duration) async throws -> Duration {
        try Task.checkCancellation()
        guard active > .zero, capacity < 100 else { return .zero }

        let start = ContinuousClock.now
        let id = UUID()
        while true {
            try Task.checkCancellation()
            let sleeper = state.withLock { state -> Task<Void, Error>? in
                let target = Self.pause(for: active, capacity: state.capacity)
                let deadline = start.advanced(by: target)
                guard ContinuousClock.now.duration(to: deadline) > .microseconds(500) else { return nil }
                let sleeper = Task { try await Task.sleep(until: deadline, clock: .continuous) }
                state.sleepers[id] = sleeper
                return sleeper
            }
            guard let sleeper else { return start.duration(to: .now) }
            await withTaskCancellationHandler {
                // A capacity change cancels only the sleeper. Recheck the caller separately.
                _ = await sleeper.result
            } onCancel: {
                sleeper.cancel()
            }
            state.withLock { $0.sleepers[id] = nil }
        }
    }

    static func pause(for active: Duration, capacity: Int) -> Duration {
        guard active > .zero, capacity < 100 else { return .zero }
        return min(.seconds(15), active * (100 - capacity) / capacity)
    }
}
