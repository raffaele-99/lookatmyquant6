import Darwin
import Foundation

/// Captures Apple Silicon chip, CPU core count, and unified memory specifications.
public struct HardwareProfile: Equatable, Sendable {
    /// Apple Silicon brand string (for example, `"Apple M4 Pro"`).
    public let chipName: String

    /// Mac hardware model identifier (for example, `"Mac16,7"`).
    public let modelIdentifier: String

    /// Total logical CPU cores available on the host.
    public let cpuCoreCount: Int

    /// Total physical unified memory in bytes.
    public let physicalMemoryBytes: UInt64

    /// Creates a hardware profile with explicit specifications.
    public init(
        chipName: String,
        modelIdentifier: String,
        cpuCoreCount: Int = 0,
        physicalMemoryBytes: UInt64
    ) {
        self.chipName = chipName
        self.modelIdentifier = modelIdentifier
        self.cpuCoreCount = max(0, cpuCoreCount)
        self.physicalMemoryBytes = physicalMemoryBytes
    }

    /// Physical unified memory in gibibytes (GiB).
    public var memoryGB: Double {
        Double(physicalMemoryBytes) / 1_073_741_824.0
    }

    /// Physical unified memory rounded to the nearest whole GiB.
    public var memoryRoundedGB: Int {
        Int(memoryGB.rounded())
    }

    /// Compact one-line summary for UI banners and onboarding headers.
    public var summaryLabel: String {
        if cpuCoreCount > 0 {
            return "\(chipName) · \(cpuCoreCount) cores · \(memoryRoundedGB) GB RAM"
        }
        return "\(chipName) · \(memoryRoundedGB) GB RAM"
    }

    // MARK: - Detection & Simulation

    /// Reads the live Mac hardware specifications via `sysctlbyname` and `ProcessInfo`.
    public static func current() -> HardwareProfile {
        let brand = sysctlString("machdep.cpu.brand_string") ?? "Apple Silicon"
        let model = sysctlString("hw.model") ?? "Mac"
        let cores = sysctlInt("hw.logicalcpu") ?? ProcessInfo.processInfo.processorCount
        let memory = ProcessInfo.processInfo.physicalMemory
        return HardwareProfile(
            chipName: brand,
            modelIdentifier: model,
            cpuCoreCount: cores,
            physicalMemoryBytes: memory
        )
    }

    /// Creates a simulated hardware profile for unit tests and memory-tier previews.
    public static func simulated(
        ramGB: Int,
        chipName: String = "Apple Silicon",
        cpuCoreCount: Int = 12
    ) -> HardwareProfile {
        HardwareProfile(
            chipName: chipName,
            modelIdentifier: "Mac",
            cpuCoreCount: cpuCoreCount,
            physicalMemoryBytes: UInt64(max(1, ramGB)) * 1_073_741_824
        )
    }

    // MARK: - Private Sysctl Helpers

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return nil
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let value = String(decoding: bytes, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    private static func sysctlInt(_ name: String) -> Int? {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0, value > 0 else {
            return nil
        }
        return Int(value)
    }
}
