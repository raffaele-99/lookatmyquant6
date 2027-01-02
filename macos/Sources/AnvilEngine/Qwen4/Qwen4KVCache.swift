import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// A head-major cache plane retained for synchronous snapshot I/O.
///
/// A ring keeps its physical order. The indexer emits one row per complete group of four.
/// The MTP stream trails the target by one token.
struct Qwen4CacheRegion {
    let name: String
    let buffer: ManagedMetalBuffer
    let heads: Int
    let capacity: Int
    let ring: Bool
    let tokensPerRow: Int
    let delay: Int

    init(
        name: String, buffer: ManagedMetalBuffer, heads: Int = 1, capacity: Int = 1, ring: Bool = true,
        tokensPerRow: Int = 1, delay: Int = 0
    ) {
        self.name = name
        self.buffer = buffer
        self.heads = heads
        self.capacity = capacity
        self.ring = ring
        self.tokensPerRow = tokensPerRow
        self.delay = delay
    }
}

/// Owns the hybrid Qwen4 cache and the stable array addresses borrowed by the native engine.
///
/// The inference actor serialises access to this cache and its optional MTP extension.
/// Only the active recurrent state participates in snapshots.
final class Qwen4KVCache {
    private static let ring = 16
    private static let group = 4
    private static let convolutionBytes = 3 * 8192 * 2
    private static let recurrentBytes = 32 * 128 * 128 * 4
    private static let pleBytes = 9 * 8192 * 2

    private let runtime: MetalRuntime
    private let engine: OpaquePointer
    private let theta: Float
    private let tables: RotaryTables
    private let views: UnsafeMutableBufferPointer<LamqPtrView>
    private let fixed: [Qwen4CacheRegion]
    private let recurrent: [[Qwen4CacheRegion]]
    private var active = 0
    private var mtp: (descriptor: Q4MTPCacheDesc, tables: RotaryTables, planes: [Qwen4CacheRegion])?

    let capacity: Int
    let descriptor: UnsafeMutablePointer<Q4CacheDesc>

    /// Returns the planes for the current token boundary, excluding transient rollback storage.
    var regions: [Qwen4CacheRegion] { fixed + recurrent[active] + (mtp?.planes ?? []) }

    init(
        runtime: MetalRuntime, engine: OpaquePointer, config: Qwen4Config, capacity: Int, bits: Int,
        drafter: Qwen4Drafter? = nil, clearSharedDrafter: Bool = true
    ) throws {
        let required = try Self.storageBytes(capacity: capacity, bits: bits)
        let layers = config.numLayers
        guard layers == 40, config.indexerGroupSize == Self.group,
            (0..<layers).filter(config.isFullAttention).count == 10
        else {
            throw AnvilEngineError.invalidManifest("Unsupported Qwen4 cache geometry")
        }
        try Self.checkHeadroom(bytes: required + max(0, config.pleLayerIDs.count - 1) * Self.pleBytes)
        self.runtime = runtime
        self.engine = engine
        let cap = Self.alignedCapacity(capacity)
        self.capacity = cap
        theta = Float(config.ropeTheta)
        tables = try RotaryTables(runtime: runtime, capacity: cap, theta: theta)

        var entries = [LamqPtrView](repeating: LamqPtrView(), count: 12 * layers)
        var fixed = [Qwen4CacheRegion]()
        var recurrent = [[Qwen4CacheRegion](), [Qwen4CacheRegion]()]
        for layer in 0..<layers {
            try Task.checkCancellation()
            let prefix = "layers.\(layer)"
            if config.pleLayerIDs.contains(layer + 1) {
                let buffer = try runtime.allocate(byteCount: Self.pleBytes)
                entries[3 * layers + layer] = buffer.view
                fixed.append(Qwen4CacheRegion(name: "\(prefix).ple_conv", buffer: buffer))
            }
            if config.isFullAttention(layer) {
                let qsa = try Self.makeQSA(runtime: runtime, capacity: cap, bits: bits, prefix: prefix, mtp: false)
                for (index, plane) in qsa.views.enumerated() {
                    entries[(4 + index) * layers + layer] = plane
                }
                fixed += qsa.regions
            } else {
                let conv = try runtime.allocate(byteCount: Self.convolutionBytes)
                entries[layer] = conv.view
                fixed.append(Qwen4CacheRegion(name: "\(prefix).gdn_conv", buffer: conv))
                for bank in 0...1 {
                    let state = try runtime.allocate(byteCount: Self.recurrentBytes)
                    entries[(1 + bank) * layers + layer] = state.view
                    recurrent[bank].append(Qwen4CacheRegion(name: "\(prefix).gdn_rec", buffer: state))
                }
            }
        }
        self.fixed = fixed
        self.recurrent = recurrent
        views = .allocate(capacity: entries.count)
        _ = views.initialize(from: entries)
        let base = UnsafePointer(views.baseAddress!)
        descriptor = .allocate(capacity: 1)
        descriptor.initialize(
            to: Q4CacheDesc(
                kv_bits: UInt32(bits), cap: UInt32(cap), raw_ring: UInt32(Self.ring),
                cos_table: tables.cosine.view, sin_table: tables.sine.view,
                gdn_conv: base, gdn_rec: base + layers, gdn_rec_alt: base + 2 * layers,
                ple_conv: base + 3 * layers, k_cache: base + 4 * layers, k_scale: base + 5 * layers,
                k_bias: base + 6 * layers, v_cache: base + 7 * layers, v_scale: base + 8 * layers,
                v_bias: base + 9 * layers, qsa_k_raw: base + 10 * layers, qsa_k_cmp: base + 11 * layers
            ))
        // Newly allocated planes are zero-filled. Only companion buffers survive a request.
        try drafter?.prepare(cache: self)
        let shared = drafter?.regions ?? []
        if clearSharedDrafter {
            for region in shared {
                memset(region.buffer.pointer, 0, region.buffer.byteLength)
            }
        }
        try registerBuffers(extraRegions: shared)
    }

    /// Snapshot of non-rewindable recurrent/ring state at a prompt boundary (`#7149` multi-turn handoff).
    struct RecurrentSnapshot {
        let fixedRings: [String: Data]
        let recurrent: [String: Data]
        let mtpRaw: Data?
        let drafterData: [String: Data]
    }

    /// Re-registers live buffers with the native engine after reuse or migration.
    func ensureRegistered(drafter: Qwen4Drafter?) throws {
        try drafter?.prepare(cache: self)
        try registerBuffers(extraRegions: drafter?.regions ?? [])
    }

    /// Copies the live prefix (`0..<tokenCount`) and recurrent states from a smaller cache during growth.
    func copyPrefix(from source: Qwen4KVCache, tokenCount: Int) throws {
        let srcFixed = Dictionary(uniqueKeysWithValues: source.fixed.map { ($0.name, $0) })
        for dst in fixed {
            guard let src = srcFixed[dst.name] else {
                throw AnvilEngineError.internalError("Mismatched Qwen4 cache plane \(dst.name)")
            }
            Self.copyRegion(from: src, to: dst, tokenCount: tokenCount)
        }
        let srcRec = Dictionary(uniqueKeysWithValues: source.recurrent[source.active].map { ($0.name, $0) })
        for dst in recurrent[active] {
            guard let src = srcRec[dst.name] else {
                throw AnvilEngineError.internalError("Mismatched Qwen4 recurrent plane \(dst.name)")
            }
            dst.buffer.pointer.copyMemory(from: src.buffer.pointer, byteCount: min(dst.buffer.byteLength, src.buffer.byteLength))
        }
        if let srcMtp = source.mtp, let dstMtp = mtp {
            let srcPlanes = Dictionary(uniqueKeysWithValues: srcMtp.planes.map { ($0.name, $0) })
            for dst in dstMtp.planes {
                guard let src = srcPlanes[dst.name] else { continue }
                Self.copyRegion(from: src, to: dst, tokenCount: tokenCount)
            }
        }
    }

    /// Captures the small (~62 MiB) non-rewindable GDN/PLE/ring state before generation begins.
    func captureRecurrentSnapshot(drafter: Qwen4Drafter?) -> RecurrentSnapshot {
        var fixedRings: [String: Data] = [:]
        for region in fixed where region.ring {
            fixedRings[region.name] = Data(bytes: region.buffer.pointer, count: region.buffer.byteLength)
        }
        var rec: [String: Data] = [:]
        for region in recurrent[active] {
            rec[region.name] = Data(bytes: region.buffer.pointer, count: region.buffer.byteLength)
        }
        let mtpRaw = mtp?.planes.first(where: { $0.ring }).map {
            Data(bytes: $0.buffer.pointer, count: $0.buffer.byteLength)
        }
        var drafterData: [String: Data] = [:]
        for region in drafter?.regions ?? [] {
            drafterData[region.name] = Data(bytes: region.buffer.pointer, count: region.buffer.byteLength)
        }
        return RecurrentSnapshot(fixedRings: fixedRings, recurrent: rec, mtpRaw: mtpRaw, drafterData: drafterData)
    }

    /// Restores a pre-generation recurrent/ring checkpoint while preserving append-only QSA KV planes.
    func restoreRecurrentSnapshot(_ snapshot: RecurrentSnapshot, drafter: Qwen4Drafter?) {
        for region in fixed where region.ring {
            if let data = snapshot.fixedRings[region.name], data.count == region.buffer.byteLength {
                data.withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress { region.buffer.pointer.copyMemory(from: base, byteCount: data.count) }
                }
            }
        }
        for region in recurrent[active] {
            if let data = snapshot.recurrent[region.name], data.count == region.buffer.byteLength {
                data.withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress { region.buffer.pointer.copyMemory(from: base, byteCount: data.count) }
                }
            }
        }
        if let raw = snapshot.mtpRaw, let dst = mtp?.planes.first(where: { $0.ring }), raw.count == dst.buffer.byteLength {
            raw.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { dst.buffer.pointer.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        for region in drafter?.regions ?? [] {
            if let data = snapshot.drafterData[region.name], data.count == region.buffer.byteLength {
                data.withUnsafeBytes { bytes in
                    if let base = bytes.baseAddress { region.buffer.pointer.copyMemory(from: base, byteCount: data.count) }
                }
            }
        }
    }

    private static func copyRegion(from src: Qwen4CacheRegion, to dst: Qwen4CacheRegion, tokenCount: Int) {
        if src.ring {
            let bytes = min(src.buffer.byteLength, dst.buffer.byteLength)
            dst.buffer.pointer.copyMemory(from: src.buffer.pointer, byteCount: bytes)
            return
        }
        let srcStride = src.buffer.byteLength / src.heads
        let dstStride = dst.buffer.byteLength / dst.heads
        let rowBytes = srcStride / src.capacity
        let live = max(0, tokenCount - src.delay) / src.tokensPerRow
        let rows = min(live, min(src.capacity, dst.capacity))
        let span = rows * rowBytes
        guard span > 0 else { return }
        for head in 0..<min(src.heads, dst.heads) {
            (dst.buffer.pointer + head * dstStride).copyMemory(from: src.buffer.pointer + head * srcStride, byteCount: span)
        }
    }

    deinit {
        q4_engine_clear_dynamic_maps(engine)
        descriptor.deinitialize(count: 1)
        descriptor.deallocate()
        views.deinitialize()
        views.deallocate()
    }

    /// Promotes the verified linear state after full acceptance or after native rollback.
    ///
    /// Tree commits and deferred replay update the active state in place.
    func swapRecurrent() {
        let previous = descriptor.pointee.gdn_rec
        descriptor.pointee.gdn_rec = descriptor.pointee.gdn_rec_alt
        descriptor.pointee.gdn_rec_alt = previous
        active ^= 1
    }

    /// Allocates one additional QSA layer for MTP and shares identical rotary tables.
    func makeMTPCache(theta: Float) throws -> Q4MTPCacheDesc {
        if let mtp {
            guard mtp.tables.theta == theta else {
                throw AnvilEngineError.invalidManifest("MTP rotary base changed on an active cache")
            }
            return mtp.descriptor
        }
        let bits = Int(descriptor.pointee.kv_bits)
        let tableBytes = theta == self.theta ? 0 : RotaryTables.storageBytes(capacity: capacity)
        try Self.checkHeadroom(bytes: Self.qsaBytes(capacity: capacity, bits: bits, mtp: true) + tableBytes)
        let rotary = theta == self.theta ? tables : try RotaryTables(runtime: runtime, capacity: capacity, theta: theta)
        let qsa = try Self.makeQSA(runtime: runtime, capacity: capacity, bits: bits, prefix: "mtp", mtp: true)
        let v = qsa.views
        let cache = Q4MTPCacheDesc(
            kv_bits: UInt32(bits), cap: UInt32(capacity), raw_ring: UInt32(2 * Self.ring), raw_width: 256,
            cos_table: rotary.cosine.view, sin_table: rotary.sine.view, k_cache: v[0], k_scale: v[1],
            k_bias: v[2], v_cache: v[3], v_scale: v[4], v_bias: v[5], qsa_k_raw: v[6], qsa_k_cmp: v[7]
        )
        mtp = (cache, rotary, qsa.regions)
        return cache
    }

    // A shared allocation registers itself with MetalRuntime. Clear that registration before
    // binding the canonical handles and invalidate the native indexer's cached screening keys.
    private func registerBuffers(extraRegions: [Qwen4CacheRegion]) throws {
        q4_engine_clear_dynamic_maps(engine)
        var buffers = [tables.cosine, tables.sine]
        if let mtp, mtp.tables.theta != theta {
            buffers += [mtp.tables.cosine, mtp.tables.sine]
        }
        buffers += (regions + recurrent[active ^ 1] + extraRegions).map(\.buffer)
        var seen = Set<UInt64>()
        for buffer in buffers where seen.insert(buffer.view.ptr).inserted {
            guard q4_engine_register_cache_buffer(engine, buffer.view, buffer.rawMTLBuffer) != 0 else {
                throw AnvilEngineError.metalInitializationFailed("Cannot register Qwen4 cache storage")
            }
        }
    }

    /// Counts logical bytes for the standard 30 GDN, 10 QSA and one PLE layer.
    ///
    /// The count includes both recurrent banks and the two rotary tables.
    /// The Metal allocator adds page padding and the engine manages its own scratch space.
    static func storageBytes(capacity: Int, bits: Int) throws -> Int {
        guard (1...262_144).contains(capacity), [0, 4, 8].contains(bits) else {
            throw AnvilEngineError.invalidManifest("Invalid Qwen4 cache dimensions")
        }
        let cap = alignedCapacity(capacity)
        let gdn = 30 * (convolutionBytes + 2 * recurrentBytes)
        let qsa = 10 * qsaBytes(capacity: cap, bits: bits, mtp: false)
        return gdn + qsa + pleBytes + RotaryTables.storageBytes(capacity: cap)
    }

    /// Reserves space for native rollback buffers, sparse attention and allocation padding.
    static func checkHeadroom(bytes: Int = 0) throws {
        let status = SystemMemoryMonitor.snapshot()
        guard status.pressure != "critical",
            status.totalBytes == 0 || status.availableBytes > Int64(bytes) + 256 * 1_048_576
        else {
            throw AnvilEngineError.internalError(
                "Insufficient unified memory for Qwen4. Reduce the context length or KV precision."
            )
        }
    }

    private static func alignedCapacity(_ requested: Int) -> Int {
        (max(64, requested) + group - 1) / group * group
    }

    private static func qsaBytes(capacity: Int, bits: Int, mtp: Bool) -> Int {
        // Each quantised head stores eight BF16 scale and bias pairs per row.
        let row = bits == 0 ? 512 : 32 * bits + 32
        let kv = 2 * 2 * capacity * row
        return kv + capacity / group * 256 + ring * 256 * (mtp ? 4 : 1)
    }

    private static func makeQSA(
        runtime: MetalRuntime, capacity: Int, bits: Int, prefix: String, mtp: Bool
    ) throws -> (views: [LamqPtrView], regions: [Qwen4CacheRegion]) {
        var views = [LamqPtrView](repeating: LamqPtrView(), count: 8)
        var regions = [Qwen4CacheRegion]()
        let names = ["k_cache", "k_scale", "k_bias", "v_cache", "v_scale", "v_bias", "qsa_k_raw", "qsa_k_cmp"]
        for index in names.indices {
            let heads = index < 6 ? 2 : 1
            let rows: Int
            let width: Int
            switch index {
            case 6:
                rows = mtp ? 2 * ring : ring
                width = mtp ? 512 : 256
            case 7:
                rows = capacity / group
                width = 256
            case 0, 3:
                rows = capacity
                width = bits == 0 ? 512 : bits * 32
            default:
                if bits == 0 { continue }
                rows = capacity
                width = 16
            }
            try Task.checkCancellation()
            let buffer = try runtime.allocate(byteCount: heads * rows * width)
            views[index] = buffer.view
            regions.append(
                Qwen4CacheRegion(
                    name: "\(prefix).\(names[index])", buffer: buffer, heads: heads, capacity: rows,
                    ring: index == 6, tokensPerRow: index == 7 ? group : 1, delay: mtp ? 1 : 0
                ))
        }
        return (views, regions)
    }

    /// Generates text RoPE directly into shared BF16 storage, with identical frequency halves.
    private struct RotaryTables {
        let cosine: ManagedMetalBuffer
        let sine: ManagedMetalBuffer
        let theta: Float

        static func storageBytes(capacity: Int) -> Int {
            // MTP uses position + 1.
            (capacity + 1) * 64 * 2 * 2
        }

        init(runtime: MetalRuntime, capacity: Int, theta: Float) throws {
            guard theta.isFinite, theta >= 1 else {
                throw AnvilEngineError.invalidManifest("Invalid Qwen4 rotary base")
            }
            self.theta = theta
            let bytes = Self.storageBytes(capacity: capacity) / 2
            cosine = try runtime.allocate(byteCount: bytes)
            sine = try runtime.allocate(byteCount: bytes)
            let cosines = cosine.pointer.assumingMemoryBound(to: UInt16.self)
            let sines = sine.pointer.assumingMemoryBound(to: UInt16.self)
            let frequency = (0..<32).map { 1 / powf(theta, Float($0) / 32) }
            for position in 0...capacity {
                if position.isMultiple(of: 4096) { try Task.checkCancellation() }
                let row = position * 64
                for lane in 0..<32 {
                    let angle = Float(position) * frequency[lane]
                    let c = cosf(angle).q4BF16
                    let s = sinf(angle).q4BF16
                    cosines[row + lane] = c
                    cosines[row + lane + 32] = c
                    sines[row + lane] = s
                    sines[row + lane + 32] = s
                }
            }
        }
    }
}
