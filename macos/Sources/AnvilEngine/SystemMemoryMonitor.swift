import AnvilCore
import Darwin
import Foundation

/// Reads host memory counters independently of the active inference backend.
public enum SystemMemoryMonitor {
    private static let totalBytes = Int64(
        clamping: sysctl("hw.memsize", initial: UInt64(0)) ?? ProcessInfo.processInfo.physicalMemory
    )
    private static let pageSize = Int64(getpagesize())

    /// Returns the macOS physical memory breakdown, swap usage and memory pressure.
    public static func snapshot() -> SystemMemoryStatus {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }

        var stats = vm_statistics64_data_t()
        let capacity = MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride
        var count = mach_msg_type_number_t(capacity)
        let result = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return SystemMemoryStatus(totalBytes: totalBytes) }

        // Activity Monitor counts purgeable pages as cached files and excludes speculative pages from free RAM.
        let purgeable = Int64(stats.purgeable_count)
        let app = max(0, Int64(stats.internal_page_count) - purgeable) * pageSize
        let wired = Int64(stats.wire_count) * pageSize
        let compressed = Int64(stats.compressor_page_count) * pageSize
        let rawUsed = app + wired + compressed
        let used = totalBytes > 0 ? min(totalBytes, rawUsed) : rawUsed
        let cached = (Int64(stats.external_page_count) + purgeable) * pageSize
        let free = max(0, Int64(stats.free_count) - Int64(stats.speculative_count)) * pageSize
        let available = totalBytes > 0 ? totalBytes - used : free + cached

        let swap = sysctl("vm.swapusage", initial: xsw_usage()) ?? xsw_usage()
        let pressure =
            switch sysctl("kern.memorystatus_vm_pressure_level", initial: Int32(0)) {
            case 1: "normal"
            case 2: "warning"
            case 4: "critical"
            default: "unknown"
            }
        let percent: Int?
        if let level = sysctl("kern.memorystatus_level", initial: Int32(0)) {
            percent = min(100, max(0, Int(level)))
        } else if totalBytes > 0 {
            percent = Int((Double(available) * 100 / Double(totalBytes)).rounded(.toNearestOrEven))
        } else {
            percent = nil
        }
        return SystemMemoryStatus(
            totalBytes: totalBytes,
            usedBytes: used,
            appBytes: app,
            wiredBytes: wired,
            compressedBytes: compressed,
            cachedFilesBytes: cached,
            freeBytes: free,
            availableBytes: available,
            swapTotalBytes: Int64(clamping: swap.xsu_total),
            swapUsedBytes: Int64(clamping: swap.xsu_used),
            swapFreeBytes: Int64(clamping: swap.xsu_avail),
            pressure: pressure,
            freePercent: percent
        )
    }

    private static func sysctl<Value: BitwiseCopyable>(_ name: String, initial: Value) -> Value? {
        var value = initial
        var size = MemoryLayout<Value>.size
        let result = withUnsafeMutableBytes(of: &value) { bytes in
            sysctlbyname(name, bytes.baseAddress, &size, nil, 0)
        }
        return result == 0 && size == MemoryLayout<Value>.size ? value : nil
    }
}
