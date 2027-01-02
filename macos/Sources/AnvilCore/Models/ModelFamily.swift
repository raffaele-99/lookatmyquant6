import Foundation

/// Supported Apple Silicon MLX model families managed by Anvil.
public enum ModelFamily: String, Codable, CaseIterable, Identifiable, Sendable {
    /// Qwen4-35B-A3B sparse MoE family.
    case qwen4
    /// Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) MoE family.
    case mistral5
    /// Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`) dense hybrid-attention family.
    case glimmer

    /// Stable identifier matching the raw family key.
    public var id: String { rawValue }

    /// Full family display title.
    public var displayName: String {
        switch self {
        case .qwen4: return "Qwen4-35B-A3B"
        case .mistral5: return "Mistral 5 Nano (95B)"
        case .glimmer: return "Muse Glimmer 1.5 (30B)"
        }
    }

    /// Compact family title for segmented pickers and status pills.
    public var shortName: String {
        switch self {
        case .qwen4: return "Qwen4 35B"
        case .mistral5: return "Mistral 5 Nano"
        case .glimmer: return "Glimmer 1.5"
        }
    }
}

/// Memory residency presets for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`).
public enum Mistral5Preset: String, Codable, CaseIterable, Identifiable, Sendable {
    /// Automatically selects a residency preset from host unified memory.
    case auto
    /// Keeps all layers resident in unified memory.
    case all
    /// Streaming preset tuned for 24 GB Macs (~10.8 GB peak RAM).
    case mac24GB = "24gb_mac"
    /// Streaming preset tuned for 16 GB Macs (~13.3 GB peak RAM).
    case gb16 = "16gb"
    /// Streaming preset tuned for 12 GB Macs (~10.3 GB peak RAM).
    case gb12 = "12gb"

    /// Stable identifier matching the raw preset string.
    public var id: String { rawValue }

    /// Config value persisted in `config.json` (`nil` when `.auto`).
    public var configValue: String? {
        self == .auto ? nil : rawValue
    }

    /// Parses an optional persisted preset value into a `Mistral5Preset`.
    public static func fromConfig(_ raw: String?) -> Mistral5Preset {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty,
              trimmed != "auto"
        else {
            return .auto
        }
        return Mistral5Preset(rawValue: trimmed) ?? .auto
    }

    /// Descriptive label for picker rows.
    public var label: String {
        switch self {
        case .auto: return "Auto"
        case .all: return "Resident (all)"
        case .mac24GB: return "24gb_mac (10.8 GB RAM)"
        case .gb16: return "16gb (13.3 GB RAM)"
        case .gb12: return "12gb (10.3 GB RAM)"
        }
    }

    /// Compact label for status strips and profile badges.
    public var shortLabel: String {
        switch self {
        case .auto: return "Auto"
        case .all: return "Resident"
        case .mac24GB: return "24gb_mac"
        case .gb16: return "16gb"
        case .gb12: return "12gb"
        }
    }
}

/// Apple Neural Engine (ANE) FFN split-prefill mode for Muse Glimmer 1.5.
public enum AnePrefillMode: String, Codable, CaseIterable, Identifiable, Sendable {
    /// Lets the runtime pick ANE split prefill automatically based on prompt length and hardware.
    case auto
    /// Forces ANE split prefill on when available.
    case on
    /// Disables ANE split prefill and runs prefill purely on Metal GPU.
    case off

    /// Stable identifier matching the raw CLI option string.
    public var id: String { rawValue }

    /// Value persisted in `config.json` (`nil` represents default auto mode).
    public var configValue: String? {
        self == .auto ? nil : rawValue
    }

    /// Parses an optional persisted ANE prefill string into an `AnePrefillMode`.
    public static func fromConfig(_ raw: String?) -> AnePrefillMode {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !trimmed.isEmpty
        else {
            return .auto
        }
        return AnePrefillMode(rawValue: trimmed) ?? .auto
    }

    /// Descriptive label for Settings controls.
    public var label: String {
        switch self {
        case .auto: return "Auto"
        case .on: return "Always On"
        case .off: return "Off (Metal Only)"
        }
    }

    /// Compact label for status pills and badges.
    public var shortLabel: String {
        switch self {
        case .auto: return "Auto"
        case .on: return "On"
        case .off: return "Off"
        }
    }
}

/// Checkpoint storage layout describing whether weights load whole or split-streamed.
public enum ModelDistributionKind: String, Codable, Sendable {
    /// All checkpoint weights are resident or managed as a unified bundle.
    case whole
    /// Split checkpoint keeping hot experts in RAM and streaming cold experts from disk.
    case split
}

/// Qualitative rating describing how comfortably a model tier fits host unified memory.
public enum HardwareFit: String, Codable, Sendable, Comparable {
    /// Optimal balance of quality, speed, and memory headroom.
    case ideal
    /// Runs comfortably with adequate KV cache headroom.
    case fits
    /// Runs with reduced memory headroom or elevated swap risk.
    case tight
    /// Exceeds safe unified memory limits for this Mac.
    case tooLarge

    private var rank: Int {
        switch self {
        case .ideal: return 0
        case .fits: return 1
        case .tight: return 2
        case .tooLarge: return 3
        }
    }

    public static func < (lhs: HardwareFit, rhs: HardwareFit) -> Bool {
        lhs.rank < rhs.rank
    }

    /// Human-readable badge label for model cards.
    public var label: String {
        switch self {
        case .ideal: return "Recommended"
        case .fits: return "Fits"
        case .tight: return "Tight"
        case .tooLarge: return "Too large"
        }
    }
}
