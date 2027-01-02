import CAnvilGlimmer
import CAnvilMetalCore
import Foundation

extension ManagedMetalBuffer {
    func activation(bytes: Int? = nil) -> GlimmerActivation {
        var range = view
        if let bytes {
            precondition(bytes <= byteLength)
            range.nbytes = UInt64(bytes)
        }
        return GlimmerActivation(view: range, metal: rawMTLBuffer)
    }
}

/// Owns one request's SWA rings, global KV planes and stable C descriptor.
///
/// The native decoder uses the descriptor address as an identity key for rollback
/// and sparse envelopes. Invalidate it before freeing any of the planes.
final class GlimmerKVCache {
    let capacity: Int
    let descriptor: UnsafeMutablePointer<GlimmerCacheDesc>
    let regions: [GlimmerCacheRegion]
    let bindings: [GlimmerPrefillCacheDesc]
    private let views: UnsafeMutablePointer<LamqPtrView>
    private let buffers: [ManagedMetalBuffer]
    private let engine: OpaquePointer
    private let layerCount: Int

    init(model: GlimmerModel, capacity: Int, bits: Int) throws {
        let cfg = model.config
        let heads = cfg.numKeyValueHeads
        let layers = cfg.numHiddenLayers
        let window = cfg.slidingWindow
        let required = try Self.storageBytes(capacity: capacity, bits: bits)
        try Self.checkHeadroom(bytes: required)
        var buffers = [ManagedMetalBuffer]()
        var regions = [GlimmerCacheRegion]()
        var bindings = [GlimmerPrefillCacheDesc]()
        var planes = [LamqPtrView](repeating: LamqPtrView(), count: 6 * layers)
        for index in 0..<layers {
            try Task.checkCancellation()
            let ring = cfg.sliding(index)
            let tokens = ring ? window : capacity
            let dense = ring || bits == 0
            let names = ["k", "k_scale", "k_bias", "v", "v_scale", "v_bias"]
            var slots = [GlimmerActivation](repeating: GlimmerActivation(), count: 6)
            for slot in names.indices where !dense || slot % 3 == 0 {
                // Each affine row has four BF16 scales and four BF16 biases.
                let row = dense ? 256 : (slot % 3 == 0 ? bits * 16 : 8)
                let buffer = try model.runtime.allocate(byteCount: heads * tokens * row)
                regions.append(
                    GlimmerCacheRegion(
                        name: "layers.\(index).\(names[slot])", pointer: buffer.pointer,
                        heads: heads, capacity: tokens, bytesPerRow: row, ring: ring
                    ))
                buffers.append(buffer)
                planes[slot * layers + index] = buffer.view
                slots[slot] = buffer.activation()
            }
            var binding = GlimmerPrefillCacheDesc()
            binding.kv = (slots[0], slots[1], slots[2], slots[3], slots[4], slots[5])
            bindings.append(binding)
        }

        let views = UnsafeMutablePointer<LamqPtrView>.allocate(capacity: planes.count)
        planes.withUnsafeBufferPointer { views.initialize(from: $0.baseAddress!, count: $0.count) }
        let base = UnsafePointer(views)
        descriptor = .allocate(capacity: 1)
        descriptor.initialize(
            to: GlimmerCacheDesc(
                global_bits: UInt32(bits), swa_window: UInt32(window), global_cap: UInt32(capacity),
                k_cache: base, k_scale: base + layers, k_bias: base + 2 * layers,
                v_cache: base + 3 * layers, v_scale: base + 4 * layers, v_bias: base + 5 * layers
            ))
        self.capacity = capacity
        self.buffers = buffers
        self.bindings = bindings
        self.views = views
        self.regions = regions
        self.engine = model.engine
        self.layerCount = layers
    }

    deinit {
        glimmer_engine_invalidate_cache(engine)
        descriptor.deinitialize(count: 1)
        descriptor.deallocate()
        views.deinitialize(count: 6 * layerCount)
        views.deallocate()
    }

    /// Re-registers the original Metal buffers after prefill clears its transient bindings.
    func bindForDecode() throws {
        glimmer_engine_invalidate_cache(engine)
        for buffer in buffers {
            guard glimmer_engine_register_cache_buffer(engine, buffer.view, buffer.rawMTLBuffer) != 0 else {
                throw AnvilEngineError.metalInitializationFailed("Cannot register Glimmer KV storage")
            }
        }
    }

    /// Snapshot of SWA ring slices that generation could overwrite, enabling rewind to `promptCount`.
    struct SWASnapshot {
        let promptCount: Int
        let rowCount: Int
        let slices: [String: Data]
    }

    /// Snapshot of target SWA ring rows overwritten by a wide verification batch (`startPosition ..< startPosition + count`).
    struct WideSWASnapshot {
        let startPosition: Int
        let count: Int
        let slices: [String: Data]
    }

    /// Captures only the target SWA ring rows `(startPosition ..< startPosition + count) % cap`
    /// when `startPosition + count > swaCap`. Returns `nil` (0 bytes copied) before the first wrap.
    func captureWideSWASnapshot(startPosition: Int, count: Int) -> WideSWASnapshot? {
        Self.captureWideSWASnapshot(regions: regions, startPosition: startPosition, count: count)
    }

    /// Restores rejected SWA ring rows in logical range `keepFrom ..< through` (`0 <= keepFrom <= through <= snapshot.count`).
    func restoreWideSWASnapshot(_ snapshot: WideSWASnapshot, keepFrom: Int, through: Int) {
        Self.restoreWideSWASnapshot(snapshot, into: regions, keepFrom: keepFrom, through: through)
    }

    /// Region-level helper enabling direct unit tests of SWA ring wrap-around rollback.
    static func captureWideSWASnapshot(
        regions: [GlimmerCacheRegion], startPosition: Int, count: Int
    ) -> WideSWASnapshot? {
        guard startPosition >= 0, count > 0 else { return nil }
        let ringRegions = regions.filter(\.ring)
        guard let minCap = ringRegions.map(\.capacity).min(), minCap > 0 else { return nil }
        // Before any ring wraps, slots in startPosition ..< startPosition + count were never occupied.
        if startPosition + count <= minCap {
            return nil
        }
        var slices: [String: Data] = [:]
        slices.reserveCapacity(ringRegions.count)
        for region in ringRegions {
            let take = min(count, region.capacity)
            let slotStart = startPosition % region.capacity
            let firstPart = min(take, region.capacity - slotStart)
            let secondPart = take - firstPart
            let stride = region.capacity * region.bytesPerRow
            var data = Data(capacity: region.heads * take * region.bytesPerRow)
            for head in 0..<region.heads {
                let headBase = region.pointer + head * stride
                data.append(
                    (headBase + slotStart * region.bytesPerRow).assumingMemoryBound(to: UInt8.self),
                    count: firstPart * region.bytesPerRow
                )
                if secondPart > 0 {
                    data.append(
                        headBase.assumingMemoryBound(to: UInt8.self),
                        count: secondPart * region.bytesPerRow
                    )
                }
            }
            slices[region.name] = data
        }
        return WideSWASnapshot(startPosition: startPosition, count: count, slices: slices)
    }

    /// Region-level helper restoring logical rows `keepFrom ..< through` back into `regions`.
    static func restoreWideSWASnapshot(
        _ snapshot: WideSWASnapshot, into regions: [GlimmerCacheRegion], keepFrom: Int, through: Int
    ) {
        let clampedStart = max(0, keepFrom)
        let clampedEnd = min(snapshot.count, through)
        let restoreCount = clampedEnd - clampedStart
        guard restoreCount > 0 else { return }
        for region in regions where region.ring {
            guard let data = snapshot.slices[region.name] else { continue }
            let savedRows = min(snapshot.count, region.capacity)
            guard clampedEnd <= savedRows else { continue }
            let expected = region.heads * savedRows * region.bytesPerRow
            guard data.count == expected else { continue }
            let restoreSlot = (snapshot.startPosition + clampedStart) % region.capacity
            let firstPart = min(restoreCount, region.capacity - restoreSlot)
            let secondPart = restoreCount - firstPart
            let stride = region.capacity * region.bytesPerRow
            data.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                for head in 0..<region.heads {
                    let headBase = region.pointer + head * stride
                    let srcOff = (head * savedRows + clampedStart) * region.bytesPerRow
                    let b1 = firstPart * region.bytesPerRow
                    (headBase + restoreSlot * region.bytesPerRow).copyMemory(from: base + srcOff, byteCount: b1)
                    if secondPart > 0 {
                        let b2 = secondPart * region.bytesPerRow
                        headBase.copyMemory(from: base + srcOff + b1, byteCount: b2)
                    }
                }
            }
        }
    }

    /// Copies the live prefix (`0..<tokenCount`) from a smaller cache during multi-turn growth.
    func copyPrefix(from source: GlimmerKVCache, tokenCount: Int) throws {
        let byName = Dictionary(uniqueKeysWithValues: source.regions.map { ($0.name, $0) })
        for dst in regions {
            guard let src = byName[dst.name] else {
                throw AnvilEngineError.internalError("Mismatched Glimmer cache plane \(dst.name)")
            }
            let rows = min(tokenCount, min(src.capacity, dst.capacity))
            let span = rows * dst.bytesPerRow
            guard span > 0 else { continue }
            let srcStride = src.capacity * src.bytesPerRow
            let dstStride = dst.capacity * dst.bytesPerRow
            for head in 0..<min(src.heads, dst.heads) {
                (dst.pointer + head * dstStride).copyMemory(from: src.pointer + head * srcStride, byteCount: span)
            }
        }
    }

    /// Captures only the SWA/DFlash-2 ring rows that could be overwritten during generation.
    /// When `promptCount + maxNewTokens <= 2048`, no ring wraps and 0 bytes are copied.
    func captureSWASnapshot(
        promptCount: Int, maxNewTokens: Int, drafterRegions: [GlimmerCacheRegion]
    ) -> SWASnapshot? {
        guard promptCount > 0 else { return nil }
        let ringRegions = (regions + drafterRegions).filter(\.ring)
        let minCap = ringRegions.map(\.capacity).min() ?? 2048
        if promptCount + maxNewTokens <= minCap {
            return SWASnapshot(promptCount: promptCount, rowCount: 0, slices: [:])
        }
        guard promptCount >= 512 else { return nil }
        let rowCount = min(maxNewTokens + 16, minCap)
        let estimatedBytes = ringRegions.reduce(0) { $0 + $1.heads * min(rowCount, $1.capacity) * $1.bytesPerRow }
        guard KVHandoffPolicy.canPark(extraBytes: estimatedBytes) else { return nil }
        var slices: [String: Data] = [:]
        for region in ringRegions {
            let take = min(rowCount, region.capacity)
            let start = promptCount % region.capacity
            let firstPart = min(take, region.capacity - start)
            let secondPart = take - firstPart
            let stride = region.capacity * region.bytesPerRow
            var data = Data(capacity: region.heads * take * region.bytesPerRow)
            for head in 0..<region.heads {
                let headBase = region.pointer + head * stride
                data.append(
                    (headBase + start * region.bytesPerRow).assumingMemoryBound(to: UInt8.self),
                    count: firstPart * region.bytesPerRow)
                if secondPart > 0 {
                    data.append(headBase.assumingMemoryBound(to: UInt8.self), count: secondPart * region.bytesPerRow)
                }
            }
            slices[region.name] = data
        }
        return SWASnapshot(promptCount: promptCount, rowCount: rowCount, slices: slices)
    }

    /// Restores the saved ring rows before resuming from `snapshot.promptCount`.
    func restoreSWASnapshot(_ snapshot: SWASnapshot, drafterRegions: [GlimmerCacheRegion]) {
        guard snapshot.rowCount > 0 else { return }
        let ringRegions = (regions + drafterRegions).filter(\.ring)
        for region in ringRegions {
            guard let data = snapshot.slices[region.name] else { continue }
            let take = min(snapshot.rowCount, region.capacity)
            let expected = region.heads * take * region.bytesPerRow
            guard data.count == expected else { continue }
            let start = snapshot.promptCount % region.capacity
            let firstPart = min(take, region.capacity - start)
            let secondPart = take - firstPart
            let stride = region.capacity * region.bytesPerRow
            data.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                var srcOff = 0
                for head in 0..<region.heads {
                    let headBase = region.pointer + head * stride
                    let b1 = firstPart * region.bytesPerRow
                    (headBase + start * region.bytesPerRow).copyMemory(from: base + srcOff, byteCount: b1)
                    srcOff += b1
                    if secondPart > 0 {
                        let b2 = secondPart * region.bytesPerRow
                        headBase.copyMemory(from: base + srcOff, byteCount: b2)
                        srcOff += b2
                    }
                }
            }
        }
    }

    /// Counts the 39 fixed BF16 rings and 13 global planes, including affine metadata.
    static func storageBytes(capacity: Int, bits: Int) throws -> Int {
        guard (1...262_144).contains(capacity), [0, 4, 8].contains(bits) else {
            throw AnvilEngineError.invalidManifest("Invalid hybrid KV dimensions")
        }
        let globalRowBytes = bits == 0 ? 256 : bits * 16 + 16
        return 2 * 2 * (39 * 2048 * 256 + 13 * capacity * globalRowBytes)
    }

    static func checkHeadroom(bytes: Int = 0) throws {
        let status = SystemMemoryMonitor.snapshot()
        guard status.pressure != "critical",
            status.totalBytes == 0 || status.availableBytes > Int64(bytes) + 256 * 1_048_576
        else {
            throw AnvilEngineError.internalError(
                "Insufficient unified memory for Glimmer. Close other workloads or reduce the context or KV precision."
            )
        }
    }
}
