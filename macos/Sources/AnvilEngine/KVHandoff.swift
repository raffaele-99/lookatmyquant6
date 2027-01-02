import Foundation

/// Shared policy and helpers for single-turn in-memory live KV cache handoff (`#7149`).
enum KVHandoffPolicy {
    /// Default idle eviction TTL (10 minutes). Override via `ANVIL_KV_HANDOFF_TTL_SECONDS` (`0` disables).
    static var idleTTLSeconds: Double {
        if let raw = ProcessInfo.processInfo.environment["ANVIL_KV_HANDOFF_TTL_SECONDS"],
            let value = Double(raw), value.isFinite, value >= 0
        {
            return value
        }
        return 600.0
    }

    static var isEnabled: Bool { idleTTLSeconds > 0 }

    /// Computes a rounded KV allocation capacity with multi-turn headroom when RAM permits,
    /// avoiding reallocation on consecutive follow-up turns while respecting `contextLimit`.
    static func allocationCapacity(needed: Int, contextLimit: Int, bytesPerToken: Int) -> Int {
        let clamped = min(contextLimit, max(64, needed))
        guard isEnabled, bytesPerToken > 0 else { return clamped }
        let status = SystemMemoryMonitor.snapshot()
        guard status.pressure == "normal" else { return clamped }
        let desiredHeadroom: Int
        if clamped <= 8_192 {
            desiredHeadroom = 2_048
        } else if clamped <= 32_768 {
            desiredHeadroom = 1_024
        } else {
            desiredHeadroom = 512
        }
        let extraBytes = Int64(desiredHeadroom) * Int64(bytesPerToken)
        if status.totalBytes > 0, status.availableBytes < extraBytes + 1_536 * 1_048_576 {
            return clamped
        }
        return min(contextLimit, clamped + desiredHeadroom)
    }

    /// Returns true if the system has enough free RAM and normal pressure to park a live KV cache.
    static func canPark(extraBytes: Int = 0) -> Bool {
        guard isEnabled else { return false }
        let status = SystemMemoryMonitor.snapshot()
        guard status.pressure == "normal" else { return false }
        if status.totalBytes > 0 {
            return status.availableBytes > Int64(extraBytes) + 768 * 1_048_576
        }
        return true
    }

    /// Length of the longest identical prefix shared by `a` and `b`.
    static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        let n = min(a.count, b.count)
        var i = 0
        while i < n && a[i] == b[i] { i += 1 }
        return i
    }
}
