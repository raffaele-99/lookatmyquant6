import AnvilCore
import CAnvilQwen4
import Foundation

/// Manages the native Apple Neural Engine MIL program and pre-quantized INT8 attention weight banks
/// for Qwen4 Causal 2-Chunk Half-Layer Stagger prefill (`T = 1024 = 2x512` and `T = 512 = 2x256`).
final class Qwen4ANE {
    /// Minimum available unified memory required in `auto` mode before allocating ~0.92 GiB INT8 banks.
    static let autoMinAvailableBytes: Int64 = 2_684_354_560  // 2.5 GiB (>= 1.5 GiB headroom after banks)

    private let engine: OpaquePointer
    private let runtime: MetalRuntime
    private let isSplit: Bool
    let mode: String
    private let cacheDirectory: URL
    private var ane: OpaquePointer?
    private var unavailable = false

    init(
        engine: OpaquePointer,
        runtime: MetalRuntime,
        isSplit: Bool,
        mode: String?,
        hfHome: String?
    ) throws {
        self.engine = engine
        self.runtime = runtime
        self.isSplit = isSplit
        let setting = mode ?? ProcessInfo.processInfo.environment["ANVIL_QWEN4_ANE_PREFILL"] ?? "auto"
        let normalized = setting.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard ["auto", "on", "off"].contains(normalized) else {
            throw AnvilEngineError.metalInitializationFailed("Qwen4 ANE prefill must be auto, on or off")
        }
        self.mode = normalized
        if let hfHome, !hfHome.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            cacheDirectory = URL(filePath: AnvilPaths.expandPath(hfHome), directoryHint: .isDirectory)
                .appending(path: "anvil/ane", directoryHint: .isDirectory)
        } else {
            cacheDirectory = URL.cachesDirectory
                .appending(path: AnvilPaths.bundleIdentifier, directoryHint: .isDirectory)
                .appending(path: "ane", directoryHint: .isDirectory)
        }

        if normalized == "on" {
            guard !isSplit else {
                throw AnvilEngineError.metalInitializationFailed(
                    "Qwen4 ANE prefill requires a packed (non-split) checkpoint")
            }
            guard runtime.supportsMetal4 else {
                throw AnvilEngineError.metalInitializationFailed("Qwen4 ANE prefill requires Metal 4")
            }
            var info = Q4AneHardwareInfo()
            guard q4_ane_probe_hardware(&info) == 0, info.available != 0 else {
                let detail = withUnsafeBytes(of: info.unavailable_reason) {
                    String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
                }
                throw AnvilEngineError.metalInitializationFailed("Apple Neural Engine unavailable (\(detail))")
            }
        }
    }

    deinit {
        close()
    }

    /// Releases the native ANE context, compiled model handle and INT8 weight banks.
    func close() {
        if let ane { q4_ane_destroy(ane) }
        ane = nil
    }

    /// Returns the active ANE context if initialized and not retired by the circuit breaker.
    var activeContext: OpaquePointer? {
        guard let ane else { return nil }
        var stats = Q4AneStats()
        guard q4_ane_get_stats(ane, &stats) == 0, stats.retired == 0 else { return nil }
        return ane
    }

    /// Counts successful ANE projection dispatches since initialization, or `nil` if uninitialized.
    var dispatchCount: Int? {
        guard let ane else { return nil }
        var stats = Q4AneStats()
        guard q4_ane_get_stats(ane, &stats) == 0 else { return nil }
        return Int(clamping: stats.dispatches_served)
    }

    /// Total unified memory held by INT8 weight banks and ping-pong I/O IOSurfaces.
    var memoryBytes: UInt64 {
        ane.map(q4_ane_memory_bytes) ?? 0
    }

    /// Lazily initializes ANE weight banks and MIL program when an eligible prefill (`>= 512` tokens) arrives.
    func prepare(remaining: Int) throws -> OpaquePointer? {
        guard !unavailable, mode != "off", !isSplit, runtime.supportsMetal4, remaining >= 512 else {
            return nil
        }
        if let existing = ane {
            var stats = Q4AneStats()
            guard q4_ane_get_stats(existing, &stats) == 0, stats.retired == 0 else { return nil }
            return existing
        }
        if mode == "auto" {
            let mem = SystemMemoryMonitor.snapshot()
            guard mem.pressure == "normal", mem.availableBytes >= Self.autoMinAvailableBytes else {
                return nil
            }
        }
        do {
            try initialise()
            return activeContext
        } catch {
            if mode == "on" { throw error }
            unavailable = true
            return nil
        }
    }

    private func initialise() throws {
        var info = Q4AneHardwareInfo()
        guard q4_ane_probe_hardware(&info) == 0, info.available != 0 else {
            let detail = withUnsafeBytes(of: info.unavailable_reason) {
                String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
            }
            throw AnvilEngineError.metalInitializationFailed("Apple Neural Engine unavailable (\(detail))")
        }
        try FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        var error = [CChar](repeating: 0, count: 8192)
        let capacity = error.count
        let instance = cacheDirectory.path.withCString { path -> OpaquePointer? in
            var cfg = Q4AneConfig(watchdog_ms: 2000, fault_mode: 0, cache_dir: path)
            return q4_ane_create(engine, &cfg, &error, capacity)
        }
        guard let instance else {
            let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("Qwen4 ANE initialisation failed (\(detail))")
        }
        ane = instance
    }
}
