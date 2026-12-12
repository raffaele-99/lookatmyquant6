import Darwin
import Foundation

/// Captures Apple Silicon chip and unified memory hardware specifications.
public struct HardwareProfile: Equatable, Sendable {
    public let chipName: String
    public let modelIdentifier: String
    public let physicalMemoryBytes: UInt64

    public init(chipName: String, modelIdentifier: String, physicalMemoryBytes: UInt64) {
        self.chipName = chipName
        self.modelIdentifier = modelIdentifier
        self.physicalMemoryBytes = physicalMemoryBytes
    }

    /// Physical unified memory in GiB (e.g., 8.0, 16.0, 24.0, 32.0, 64.0).
    public var memoryGB: Double {
        Double(physicalMemoryBytes) / 1_073_741_824.0
    }

    public var memoryRoundedGB: Int {
        Int(memoryGB.rounded())
    }

    public var summaryLabel: String {
        "\(chipName) · \(memoryRoundedGB) GB Unified Memory"
    }

    /// Reads the live Mac hardware specifications via `sysctlbyname` and `ProcessInfo`.
    public static func current() -> HardwareProfile {
        let brand = sysctlString("machdep.cpu.brand_string") ?? "Apple Silicon"
        let model = sysctlString("hw.model") ?? "Mac"
        let mem = ProcessInfo.processInfo.physicalMemory
        return HardwareProfile(
            chipName: brand,
            modelIdentifier: model,
            physicalMemoryBytes: mem
        )
    }

    /// Convenience builder for tests and simulations.
    public static func simulated(ramGB: Int, chipName: String = "Apple Silicon") -> HardwareProfile {
        HardwareProfile(
            chipName: chipName,
            modelIdentifier: "Mac",
            physicalMemoryBytes: UInt64(max(1, ramGB)) * 1_073_741_824
        )
    }

    private static func sysctlString(_ name: String) -> String? {
        var size: Int = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return nil
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let value = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }
}
