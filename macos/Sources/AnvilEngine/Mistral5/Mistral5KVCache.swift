import CAnvilMetalCore
import CAnvilMistral5
import Foundation

/// Owns shared GDP state and DSA history on the backend executor.
///
/// The native API indexes both descriptor arrays by target block. Unused slots have zero-length views.
final class Mistral5KVCache {
    /// A borrowed logical prefix, excluding allocation padding and the uncommitted DSA tail.
    struct Segment {
        let name: String
        let pointer: UnsafeMutableRawPointer
        let byteCount: Int
    }

    private struct Plane {
        let name: String
        let buffer: ManagedMetalBuffer
        let rowBytes: Int?
    }

    private static let windowBytes = 3 * 24 * 704 * 2
    private static let stateBytes = 24 * 128 * 64 * 4
    static let gdpBytes = 32 * (windowBytes + stateBytes)

    /// Returns payload bytes for the 40 blocks and optional MTP layer.
    ///
    /// The FP8 format adds an E8M0 scale for each group of 128 values.
    static func bytes(
        capacity: Int, fp8KV: Bool = true, fp8Index: Bool = true, includeDraft: Bool = false
    ) -> Int {
        let kv = fp8KV ? 256 + 2 : 256 * 2
        let index = fp8Index ? 128 + 1 : 128 * 2
        return gdpBytes + capacity * (includeDraft ? 9 : 8) * (2 * kv + index)
    }

    let capacity: Int
    let gdp: [M5GdpCacheViews]
    let dsa: [M5DsaCacheViews]
    let draft: M5DsaCacheViews?
    private let planes: [Plane]

    /// Allocates each plane once. Every native pointer stays valid across generation and verification.
    init(runtime: MetalRuntime, config: Mistral5Config, capacity: Int, includeDraft: Bool = false) throws {
        guard (1...config.maxContext).contains(capacity) else {
            throw AnvilEngineError.contextExceeded(promptTokens: capacity, contextLimit: config.maxContext)
        }
        self.capacity = capacity
        var gdp = [M5GdpCacheViews](repeating: M5GdpCacheViews(), count: config.blocks.count)
        var dsa = [M5DsaCacheViews](repeating: M5DsaCacheViews(), count: config.blocks.count)
        var storage = [Plane]()

        func allocate(_ name: String, bytes: Int, perToken: Bool = false) throws -> LamqPtrView {
            let buffer = try runtime.allocate(byteCount: bytes * (perToken ? capacity : 1))
            storage.append(Plane(name: name, buffer: buffer, rowBytes: perToken ? bytes : nil))
            return buffer.view
        }

        func attention(_ prefix: String, fp8: Bool) throws -> M5DsaCacheViews {
            let width = config.headDim * (fp8 ? 1 : 2)
            var views = M5DsaCacheViews()
            views.cap = UInt32(capacity)
            views.k = try allocate(prefix + ".k", bytes: width, perToken: true)
            views.v = try allocate(prefix + ".v", bytes: width, perToken: true)
            if fp8 {
                views.k_scale = try allocate(prefix + ".k.scale", bytes: config.headDim / 128, perToken: true)
                views.v_scale = try allocate(prefix + ".v.scale", bytes: config.headDim / 128, perToken: true)
            }
            // The Metal indexer always uses FP8, including when attention itself uses BF16.
            views.ik = try allocate(prefix + ".ik", bytes: config.indexDim, perToken: true)
            views.ik_scale = try allocate(prefix + ".ik.scale", bytes: config.indexDim / 128, perToken: true)
            return views
        }

        for (index, block) in config.blocks.enumerated() {
            try Task.checkCancellation()
            let prefix = "target.layers.\(block.layerIndex).attention"
            if block.isDSA {
                dsa[index] = try attention(prefix, fp8: config.fp8KV)
            } else {
                gdp[index].window = try allocate(prefix + ".window", bytes: Self.windowBytes)
                gdp[index].state = try allocate(prefix + ".state", bytes: Self.stateBytes)
            }
        }
        self.gdp = gdp
        self.dsa = dsa
        draft = includeDraft ? try attention("draft.layers.0.attention", fp8: config.mtpFP8KV) : nil
        planes = storage
    }

    /// Clears recurrent state after GPU synchronisation. DSA overwrites each position before reading it.
    func reset() {
        for plane in planes where plane.rowBytes == nil {
            memset(plane.buffer.pointer, 0, plane.buffer.byteLength)
        }
    }

    /// Snapshot of the 32 non-rewindable GDP recurrent states (~28 MiB) for multi-turn handoff (`#7149`).
    struct RecurrentSnapshot {
        let planes: [String: Data]
    }

    /// Captures all GDP recurrent window and state planes before generation begins.
    func captureRecurrentSnapshot() -> RecurrentSnapshot {
        var data: [String: Data] = [:]
        for plane in planes where plane.rowBytes == nil {
            data[plane.name] = Data(bytes: plane.buffer.pointer, count: plane.buffer.byteLength)
        }
        return RecurrentSnapshot(planes: data)
    }

    /// Restores the GDP recurrent planes while keeping append-only DSA KV caches intact.
    func restoreRecurrentSnapshot(_ snapshot: RecurrentSnapshot) {
        for plane in planes where plane.rowBytes == nil {
            if let saved = snapshot.planes[plane.name], saved.count == plane.buffer.byteLength {
                saved.withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress {
                        plane.buffer.pointer.copyMemory(from: base, byteCount: saved.count)
                    }
                }
            }
        }
    }

    /// Copies the live prefix (`0..<length`) and GDP recurrent states from a smaller cache during growth.
    func copyPrefix(from source: Mistral5KVCache, length: Int) throws {
        guard length >= 0, length <= source.capacity, length <= capacity else {
            throw AnvilEngineError.internalError("Invalid Mistral 5 prefix copy length")
        }
        let byName = Dictionary(uniqueKeysWithValues: source.planes.map { ($0.name, $0) })
        for dst in planes {
            guard let src = byName[dst.name] else {
                throw AnvilEngineError.internalError("Mismatched Mistral 5 cache plane \(dst.name)")
            }
            let bytes = dst.rowBytes.map { $0 * length } ?? min(dst.buffer.byteLength, src.buffer.byteLength)
            if bytes > 0 {
                dst.buffer.pointer.copyMemory(from: src.buffer.pointer, byteCount: bytes)
            }
        }
    }

    /// Exposes only the committed prefix for streaming reads and writes while this cache remains alive.
    func segments(length: Int) -> [Segment] {
        guard (0...capacity).contains(length) else { return [] }
        return planes.map { plane in
            Segment(
                name: plane.name, pointer: plane.buffer.pointer,
                byteCount: plane.rowBytes.map { $0 * length } ?? plane.buffer.byteLength)
        }
    }
}
