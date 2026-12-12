import Foundation

/// Human-readable formatting helpers for memory, disk space, throughput, and uptime.
public enum Formatting {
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

    /// Formats decimal gigabytes (matching model card labels such as 14.02 GB or 21.94 GB).
    public static func gigabytes(_ gb: Double, decimals: Int = 1) -> String {
        String(format: "%.\(decimals)f GB", gb)
    }

    public static func tokensPerSecond(_ tps: Double) -> String {
        String(format: "%.1f tok/s", tps)
    }

    public static func contextLength(_ tokens: Int) -> String {
        if tokens >= 1024 && tokens % 1024 == 0 {
            return "\(tokens / 1024)K"
        }
        if tokens >= 1000 {
            return String(format: "%.0fK", Double(tokens) / 1000.0)
        }
        return "\(tokens)"
    }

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
