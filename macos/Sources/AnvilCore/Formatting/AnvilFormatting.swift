import Foundation

/// Human-readable formatting helpers for memory, disk space, throughput, latency, context, and uptime.
public enum AnvilFormatting {
    /// Formats a byte count using binary units (`B`, `KB`, `MB`, `GB`).
    public static func bytes(_ count: Int64) -> String {
        let clamped = max(0, count)
        let gib = Double(clamped) / 1_073_741_824.0
        if gib >= 100 {
            return String(format: "%.0f GB", gib)
        } else if gib >= 1.0 {
            return String(format: "%.2f GB", gib)
        }
        let mib = Double(clamped) / 1_048_576.0
        if mib >= 1.0 {
            return String(format: "%.0f MB", mib)
        }
        let kib = Double(clamped) / 1024.0
        if kib >= 1.0 {
            return String(format: "%.0f KB", kib)
        }
        return "\(clamped) B"
    }

    /// Formats a gigabyte figure with `decimals` fractional digits (for example, `"14.0 GB"`).
    public static func gigabytes(_ gb: Double, decimals: Int = 1) -> String {
        String(format: "%.\(max(0, decimals))f GB", gb)
    }

    /// Formats token throughput (for example, `"112.4 tok/s"`).
    public static func tokensPerSecond(_ tps: Double) -> String {
        String(format: "%.1f tok/s", tps)
    }

    /// Formats a millisecond latency into milliseconds or seconds (for example, `"42 ms"` or `"1.45 s"`).
    public static func milliseconds(_ ms: Double) -> String {
        let clamped = max(0.0, ms)
        if clamped >= 1000.0 {
            return String(format: "%.2f s", clamped / 1000.0)
        }
        if clamped >= 10.0 || clamped == 0.0 {
            return String(format: "%.0f ms", clamped)
        }
        return String(format: "%.1f ms", clamped)
    }

    /// Formats a context window token limit (for example, `262144` -> `"256K"`).
    public static func contextLength(_ tokens: Int) -> String {
        if tokens >= 1024 && tokens % 1024 == 0 {
            return "\(tokens / 1024)K"
        }
        if tokens >= 1000 {
            return String(format: "%.0fK", Double(tokens) / 1000.0)
        }
        return "\(tokens)"
    }

    /// Formats an elapsed duration in seconds into a compact human-readable string.
    public static func uptime(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        let days = total / 86_400
        let hours = (total % 86_400) / 3600
        let minutes = (total % 3600) / 60
        let secs = total % 60
        if days > 0 {
            return "\(days)d \(hours)h"
        }
        if hours > 0 {
            return "\(hours)h \(minutes)m"
        }
        if minutes > 0 {
            return "\(minutes)m \(secs)s"
        }
        return "\(secs)s"
    }
}
