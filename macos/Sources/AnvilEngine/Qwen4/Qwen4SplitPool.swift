import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Plans the per-layer LRU slots in ascending capacity order.
/// A small cold record can use a larger slot when its own bucket is full.
enum Qwen4SplitPool {
    /// Distributes bytes in proportion to the population of each cold record size.
    /// Zero lengths represent permanent hot experts and consume no dynamic budget.
    static func slotSizes(lengths: [UInt32], budgetBytes: Int) -> [Int] {
        guard budgetBytes > 0, lengths.count <= 256, lengths.allSatisfy({ $0.isMultiple(of: 4) }) else {
            return []
        }
        let cold = lengths.filter { $0 > 0 }.map(Int.init)
        let counts = Dictionary(grouping: cold, by: { $0 }).mapValues(\.count)
        let sizes = counts.keys.sorted()
        guard let smallest = sizes.first, smallest <= budgetBytes else { return [] }
        let total = cold.reduce(0, +)
        if total <= budgetBytes { return cold.sorted() }

        let population = sizes.map { counts[$0, default: 0] }
        var slots = population.map { $0 * budgetBytes / total }
        var remaining = budgetBytes - sizes.indices.reduce(0) { $0 + sizes[$1] * slots[$1] }
        func lessCovered(_ lhs: Int, _ rhs: Int) -> Bool {
            let a = slots[lhs] * population[rhs]
            let b = slots[rhs] * population[lhs]
            return a == b ? sizes[lhs] < sizes[rhs] : a < b
        }

        // Reserve larger classes first. Rebalance only if every class can fit at least once.
        let coverAll = sizes.reduce(0, +) <= budgetBytes
        for index in sizes.indices.reversed() where slots[index] == 0 {
            while coverAll && remaining < sizes[index] {
                guard let donor = sizes.indices.filter({ slots[$0] > 1 }).max(by: lessCovered) else { break }
                slots[donor] -= 1
                remaining += sizes[donor]
            }
            if sizes[index] <= remaining {
                slots[index] = 1
                remaining -= sizes[index]
            }
        }
        while let index = sizes.indices.filter({
            slots[$0] < population[$0] && sizes[$0] <= remaining
        }).min(by: lessCovered) {
            slots[index] += 1
            remaining -= sizes[index]
        }
        return sizes.indices.flatMap { repeatElement(sizes[$0], count: slots[$0]) }
    }
}

extension Qwen4Weights {
    /// Packs the permanent hot rows before the replaceable cold slots.
    ///
    /// The C++ engine owns eviction and promotion. Records without a suitable slot use the cold staging buffer.
    func bindSplitPool(_ desc: inout Q4SplitLayerDesc) throws {
        guard desc.is_split != 0, config.gpuExpertCacheMb > 0 else { return }
        let budget = config.gpuExpertCacheMb * 1_048_576 / config.numLayers
        let lengths = withUnsafeBytes(of: desc.cold_nbytes) { Array($0.bindMemory(to: UInt32.self)) }
        let slots = Qwen4SplitPool.slotSizes(lengths: lengths, budgetBytes: budget)
        guard !slots.isEmpty else { return }

        let hot = withUnsafeBytes(of: desc.hot_id_map) { Array($0.bindMemory(to: Int32.self)) }
        let gate = withUnsafeBytes(of: desc.gu_fid) { Array($0) }
        let down = withUnsafeBytes(of: desc.dn_fid) { Array($0) }
        let sources = [
            desc.hot_gu_codes, desc.hot_gu_scales, desc.hot_dn_codes, desc.hot_dn_scales, desc.hot_sign_bits,
        ]
        let indices = [
            desc.hot_gu_coff, desc.hot_gu_soff, desc.hot_dn_coff, desc.hot_dn_soff, desc.hot_sign_offs,
        ]
        // Native scales use half-word offsets. Codes and packed signs use word offsets.
        let units = [4, 2, 4, 2, 4]
        var copies: [(source: UnsafeRawPointer, bytes: Int)] = []
        var tables = Array(repeating: [UInt32](repeating: 0, count: 256), count: 5)
        var cursor = 0
        for id in hot.indices where hot[id] >= 0 {
            guard (4...6).contains(gate[id]), (4...6).contains(down[id]) else {
                throw AnvilEngineError.invalidManifest("Unsupported hot expert format")
            }
            let local = Int(hot[id])
            let sizes = [(Int(gate[id]) - 2) * 262_144, 2048, (Int(down[id]) - 2) * 131_072, 4096, 64]
            for plane in sizes.indices {
                let unit = units[plane]
                let bytes = sizes[plane]
                guard let offsets = UnsafeRawPointer(bitPattern: UInt(indices[plane].ptr)),
                    let source = UnsafeRawPointer(bitPattern: UInt(sources[plane].ptr)),
                    (local + 1) * 4 <= indices[plane].nbytes
                else { throw AnvilEngineError.invalidManifest("Missing offsets for hot expert \(id)") }
                let offset = Int(offsets.loadUnaligned(fromByteOffset: local * 4, as: UInt32.self)) * unit
                guard offset + bytes <= sources[plane].nbytes else {
                    throw AnvilEngineError.invalidManifest("Truncated hot expert \(id)")
                }
                tables[plane][id] = UInt32(cursor / unit)
                copies.append((source + offset, bytes))
                cursor += bytes
            }
        }

        var capacities: [Int] = []
        var starts: [UInt32] = []
        var slotOffsets: [UInt64] = []
        for size in slots {
            if capacities.last != size {
                starts.append(UInt32(slotOffsets.count))
                capacities.append(size)
            }
            slotOffsets.append(UInt64(cursor))
            cursor += size
        }
        let minimum = lengths.map { size -> Int32 in
            guard size > 0, let index = capacities.firstIndex(where: { $0 >= size }) else { return -1 }
            return Int32(index)
        }
        let residents: [Int32] = hot.map { $0 >= 0 ? -2 : -1 }
        // The native vectorised kernels can read four words beyond the final record.
        try Qwen4KVCache.checkHeadroom(bytes: cursor + 16)
        let pool = try allocate(cursor + 16)
        var destination = pool.pointer
        for copy in copies {
            destination.copyMemory(from: copy.source, byteCount: copy.bytes)
            destination += copy.bytes
        }

        // Five writable offset tables and six initial LRU arrays fit in a single Apple Silicon page.
        let metadata = try allocate(16_384)
        var used = 0
        func retain<T: BitwiseCopyable>(_ values: [T]) throws -> UnsafePointer<T> {
            let size = values.count * MemoryLayout<T>.stride
            used = (used + 7) & ~7
            guard used + size <= metadata.byteLength else {
                throw AnvilEngineError.invalidManifest("Invalid Qwen4 expert cache metadata size")
            }
            let base = metadata.pointer + used
            values.withUnsafeBytes { bytes in
                UnsafeMutableRawBufferPointer(start: base, count: size).copyMemory(from: bytes)
            }
            used += size
            return UnsafePointer(base.assumingMemoryBound(to: T.self))
        }
        let views = try tables.map { table in
            LamqPtrView(ptr: UInt64(UInt(bitPattern: try retain(table))), nbytes: UInt64(table.count * 4))
        }
        desc.pool_words = pool.view
        desc.pool_gu_coff = views[0]
        desc.pool_gu_soff = views[1]
        desc.pool_dn_coff = views[2]
        desc.pool_dn_soff = views[3]
        desc.pool_sign_off = views[4]
        desc.pool_n_slots = UInt32(slots.count)
        desc.pool_n_buckets = UInt32(starts.count)
        desc.pool_bucket_starts = try retain(starts)
        desc.pool_slot_byte_off = try retain(slotOffsets)
        desc.pool_min_bucket = try retain(minimum)
        desc.pool_resident_slot = try retain(residents)
        desc.pool_slot_experts = try retain([Int32](repeating: -1, count: slots.count))
        desc.pool_slot_ticks = try retain([Int64](repeating: 0, count: slots.count))
        desc.pool_tick = 0
        desc.has_dyn_pool = 1
    }
}
