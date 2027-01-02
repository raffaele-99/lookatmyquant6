import CAnvilQwen4
import Foundation
import os

/// Demand-paged n-gram reader. All stored mappings are immutable and read-only.
///
/// The worker never accesses the Metal context. It owns a strong reference to the mappings
/// until it has decoded the final row, including when the native command fails early.
final class Qwen4PLE: Sendable {
    private struct Metadata: Decodable {
        struct Entry: Decodable {
            let bucket: Int
            let fmt: String
            let rows: Int
            let byteOffset: Int
            let rowBytes: Int
        }
        let format: String?
        let numRows: Int
        let dim: Int
        let blockRows: Int?
        let buckets: [Entry]?
        let rowsPerShard: Int?
        let shards: [String]?
        let dtype: String?
    }

    private struct Bucket {
        let entry: Metadata.Entry
        let values: [Float]
        let signs: [Float]
        let width: Int
        let trellis: Bool
    }

    /// Each read-only mapping owns its file descriptor and cannot expose a mutable address.
    private enum Storage: @unchecked Sendable {
        case compact(index: ReadOnlyMapping, data: ReadOnlyMapping, block: Int, buckets: [Bucket])
        case sharded(rows: Int, files: [ReadOnlyMapping])
    }

    private let storage: Storage
    private let rowCount: Int
    private let eos: Int
    private let multipliers: [Int64]
    private let sizes: [Int64]
    private let offsets: [Int64]

    init(config: Qwen4Config, steering: SafetensorsFile, luts: SafetensorsFile, runtime: MetalRuntime) throws {
        let directory = config.tableDirectory
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let meta = try decoder.decode(
            Metadata.self, from: Data(contentsOf: directory.appending(path: "ple_ngram_meta.json")))
        guard meta.dim == 128, (1...Int(UInt32.max)).contains(meta.numRows) else {
            throw AnvilEngineError.invalidManifest("Invalid Qwen4 n-gram table dimensions")
        }
        let key = "model.language_model.layers.1.ple.ple_embedding."
        eos = config.eosTokenID
        rowCount = meta.numRows
        multipliers = try steering.q4Tensor(key + "layer_multipliers", "I64", [3]).q4Values(Int64.self)
        sizes = try steering.q4Tensor(key + "ngram_heads_vocab_sizes", "I64", [16]).q4Values(Int64.self)
        offsets = try steering.q4Tensor(key + "ngram_heads_offsets", "I64", [16]).q4Values(Int64.self)
        for (base, size) in zip(offsets, sizes) {
            guard base >= 0, size > 0, base <= Int64(meta.numRows) - size else {
                throw AnvilEngineError.invalidManifest("Invalid Qwen4 n-gram head range")
            }
        }
        if meta.format == "bf16_sharded" {
            guard meta.dtype == "bfloat16", let rows = meta.rowsPerShard, (1...Int(UInt32.max)).contains(rows),
                let names = meta.shards, names.count == (meta.numRows + rows - 1) / rows,
                Set(names).count == names.count
            else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 n-gram shards") }
            let files = try names.enumerated().map { index, name in
                guard !name.contains("/") else { throw AnvilEngineError.invalidManifest("Invalid shard name") }
                let file = try ReadOnlyMapping(url: directory.appending(path: name))
                guard file.byteLength == min(rows, meta.numRows - index * rows) * 256 else {
                    throw AnvilEngineError.invalidManifest("Truncated n-gram shard \(name)")
                }
                return file
            }
            storage = .sharded(rows: rows, files: files)
            return
        }

        let index = try ReadOnlyMapping(url: directory.appending(path: "ple_ngram_index.bin"))
        let data = try ReadOnlyMapping(url: directory.appending(path: "ple_ngram.bin"))
        let table = try SafetensorsFile(url: directory.appending(path: "ple_ngram_meta.safetensors"), runtime: runtime)
        guard let block = meta.blockRows, (1...65_536).contains(block),
            let entries = meta.buckets, (1...256).contains(entries.count),
            index.byteLength >= meta.numRows + (meta.numRows + block - 1) / block * entries.count * 4
        else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 n-gram block index") }
        let buckets = try entries.enumerated().map { id, entry -> Bucket in
            let trellis = entry.fmt.hasPrefix("rtr")
            let width: Int
            var values: [Float] = []
            var signs: [Float] = []
            switch entry.fmt {
            case "fp16": width = 16
            case "zero": width = 0
            case "mean":
                width = 0
                values = try table.tensor(named: "b\(id).mean").q4Floats()
                guard values.count == 128 else { throw AnvilEngineError.invalidManifest("Invalid n-gram mean") }
            default:
                guard let bits = Int(entry.fmt.dropFirst(trellis ? 3 : 2)),
                    trellis ? (1...5).contains(bits) : [4, 5, 6, 8].contains(bits)
                else { throw AnvilEngineError.unsupportedModel("Unknown n-gram codec \(entry.fmt)") }
                width = bits
                values = try luts.q4Tensor(entry.fmt, "F32", [trellis ? 4096 : 1 << bits]).q4Floats()
                signs = try table.q4Tensor("b\(id).s_in", "I8", [128]).q4Floats()
            }
            let stride = width == 16 ? 256 : (width == 0 ? 0 : 16 * width + 2)
            guard entry.bucket == id, (0...meta.numRows).contains(entry.rows), entry.rowBytes == stride,
                entry.byteOffset >= 0, entry.byteOffset <= data.byteLength - stride * entry.rows
            else { throw AnvilEngineError.invalidManifest("Invalid n-gram bucket \(id)") }
            return Bucket(entry: entry, values: values, signs: signs, width: width, trellis: trellis)
        }
        storage = .compact(index: index, data: data, block: block, buckets: buckets)
    }

    /// Starts the CPU work before the first command buffer is encoded.
    func batch(tokens: [Int], history: [Int], args: Q4ForwardArgs) throws -> Batch {
        let parents = withUnsafeBytes(of: args.tree_parents) { bytes in
            tokens.indices.map { args.tree_mode == 0 ? $0 - 1 : Int(bytes.bindMemory(to: Int32.self)[$0]) }
        }
        return try batch(tokens: tokens, history: history, parents: parents)
    }

    /// Starts CPU n-gram decoding for a linear batched prefill chunk.
    func batchLinear(tokens: [Int], history: [Int]) throws -> Batch {
        try batch(tokens: tokens, history: history, parents: tokens.indices.map { $0 - 1 })
    }

    private func batch(tokens: [Int], history: [Int], parents: [Int]) throws -> Batch {
        let last = history.last ?? eos
        let previous = history.dropLast().last ?? eos
        var rows: [Int] = []
        rows.reserveCapacity(tokens.count * 16)
        for i in tokens.indices {
            let parent = parents[i]
            guard (-1..<i).contains(parent) else { throw AnvilEngineError.internalError("Invalid PLE parent") }
            let first = parent < 0 ? last : tokens[parent]
            let second = parent < 0 ? previous : (parents[parent] < 0 ? last : tokens[parents[parent]])
            let pair = (Int64(tokens[i]) &* multipliers[0]) ^ (Int64(first) &* multipliers[1])
            let triple = pair ^ (Int64(first == eos ? eos : second) &* multipliers[2])
            for head in 0..<16 {
                let hash = (head < 8 ? pair : triple) % sizes[head]
                rows.append(Int(offsets[head] + (hash < 0 ? hash + sizes[head] : hash)))
            }
        }
        return Batch(reader: self, rows: rows)
    }

    /// Only the synchronous native callback reads the worker result.
    final class Batch {
        private struct SendableOut: @unchecked Sendable {
            let base: UnsafeMutablePointer<UInt16>
        }

        private let group = DispatchGroup()
        private let output = OSAllocatedUnfairLock<[UInt16]?>(initialState: nil)

        init(reader: Qwen4PLE, rows: [Int]) {
            DispatchQueue.global(qos: .userInitiated).async(group: group) { [output] in
                var buffer = [UInt16](repeating: 0, count: rows.count * 128)
                let success = buffer.withUnsafeMutableBufferPointer { values -> Bool in
                    guard let base = values.baseAddress else { return false }
                    if rows.count < 512 {
                        for (i, row) in rows.enumerated() {
                            if !reader.decode(row, into: base + 128 * i) { return false }
                        }
                        return true
                    }
                    let sliceSize = 256
                    let slices = (rows.count + sliceSize - 1) / sliceSize
                    let sendableBase = SendableOut(base: base)
                    let ok = OSAllocatedUnfairLock<Bool>(initialState: true)
                    DispatchQueue.concurrentPerform(iterations: slices) { slice in
                        let start = slice * sliceSize
                        let end = min(start + sliceSize, rows.count)
                        for i in start..<end {
                            if !reader.decode(rows[i], into: sendableBase.base + 128 * i) {
                                ok.withLock { $0 = false }
                                return
                            }
                        }
                    }
                    return ok.withLock { $0 }
                }
                if success { output.withLock { [buffer] in $0 = buffer } }
            }
        }

        func fill(_ address: UnsafeMutableRawPointer) -> Int32 {
            group.wait()
            guard let result = output.withLock({ $0 }) else { return -1 }
            result.withUnsafeBytes { data in
                if let base = data.baseAddress { address.copyMemory(from: base, byteCount: data.count) }
            }
            return 0
        }
    }

    private func decode(_ row: Int, into output: UnsafeMutablePointer<UInt16>) -> Bool {
        switch storage {
        case .sharded(let rows, let files):
            memcpy(output, files[row / rows].pointer + (row % rows) * 256, 256)
            return true
        case .compact(let index, let data, let block, let buckets):
            let ids = index.pointer.assumingMemoryBound(to: UInt8.self)
            let id = Int(ids[row])
            guard buckets.indices.contains(id) else { return false }
            let bucket = buckets[id]
            if bucket.width == 0 {
                for i in bucket.values.indices { output[i] = bucket.values[i].q4BF16 }
                return true
            }
            let offset = rowCount + (row / block * buckets.count + id) * 4
            var local = Int(index.pointer.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
            for j in (row / block * block)..<row where ids[j] == id { local += 1 }
            guard local < bucket.entry.rows else { return false }
            let source = data.pointer + bucket.entry.byteOffset + local * bucket.entry.rowBytes
            if bucket.width == 16 {
                memcpy(output, source, 256)
            } else {
                Self.transform(bucket, source: source, output: output)
            }
            return true
        }
    }

    private static func transform(
        _ bucket: Bucket, source: UnsafeRawPointer, output: UnsafeMutablePointer<UInt16>
    ) {
        let count = bucket.entry.rowBytes - 2
        let scale = Float(source.loadUnaligned(fromByteOffset: count, as: Float16.self))
        let mask = bucket.trellis ? 4095 : (1 << bucket.width) - 1
        withUnsafeTemporaryAllocation(of: Float.self, capacity: 128) { values in
            for i in 0..<128 {
                let bit = (bucket.trellis ? 127 - i : i) * bucket.width
                let byte = bit >> 3
                var word = Int(source.load(fromByteOffset: byte, as: UInt8.self))
                if byte + 1 < count { word |= Int(source.load(fromByteOffset: byte + 1, as: UInt8.self)) << 8 }
                if byte + 2 < count { word |= Int(source.load(fromByteOffset: byte + 2, as: UInt8.self)) << 16 }
                values[i] = bucket.values[(word >> (bit & 7)) & mask] * scale
            }
            var step = 1
            while step < 128 {
                for base in stride(from: 0, to: 128, by: step * 2) {
                    for i in base..<(base + step) {
                        let left = values[i]
                        let right = values[i + step]
                        values[i] = left + right
                        values[i + step] = left - right
                    }
                }
                step *= 2
            }
            let norm = Float(1 / sqrt(128.0))
            for i in 0..<128 { output[i] = (values[i] * norm * bucket.signs[i]).q4BF16 }
        }
    }
}
