import CAnvilMetalCore
import CAnvilQwen4
import Foundation

extension Qwen4Weights {
    private struct HeadMetadata: Decodable {
        struct Bucket: Decodable {
            let bucket: Int
            let fmt: String
            let rows: Int
        }
        let shape: [Int]
        let buckets: [Bucket]
    }

    /// Keeps the vocabulary permutation exact across the dense prefix and certified tail.
    func loadHead(directory: URL) throws -> Q4LMHeadDesc {
        let metadata = try JSONDecoder().decode(
            HeadMetadata.self, from: Data(contentsOf: directory.appending(path: "head_meta.json")))
        let buckets = metadata.buckets
        let vocabulary = config.vocabSize
        guard metadata.shape == [vocabulary, 2048], (2...32).contains(buckets.count),
            buckets[0].fmt == "fp16",
            buckets.enumerated().allSatisfy({
                $0.offset == $0.element.bucket && (1...vocabulary).contains($0.element.rows)
            }),
            buckets.reduce(0, { $0 + $1.rows }) == vocabulary
        else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 head dimensions") }

        let file = try mapped(directory.appending(path: "head_packed.safetensors"))
        var order: [Int32] = []
        var inverse = [Int32](repeating: -1, count: vocabulary)
        for bucket in buckets {
            let rows = try file.q4Tensor("b\(bucket.bucket).rows", "I32", [bucket.rows])
            for token in rows.q4Values(Int32.self) {
                guard (0..<vocabulary).contains(Int(token)), inverse[Int(token)] == -1 else {
                    throw AnvilEngineError.invalidManifest("Invalid Qwen4 head permutation")
                }
                inverse[Int(token)] = Int32(order.count)
                order.append(token)
            }
        }

        var head = Q4LMHeadDesc()
        head.vocab_size = UInt32(vocabulary)
        head.m0 = UInt32(buckets[0].rows)
        let dense = try file.tensor(named: "b0.dense")
        guard dense.shape == [buckets[0].rows, 2048], ["BF16", "F16"].contains(dense.dtype) else {
            throw AnvilEngineError.invalidManifest("Invalid Qwen4 dense head bucket")
        }
        head.b0_is_bf16 = dense.dtype == "BF16" ? 1 : 0
        head.b0_dense = dense.view
        head.inv_perm = try store(inverse)

        var start = buckets.count
        while start > 2, buckets.count - start < 8, buckets[start - 1].fmt == "lm5",
            !file.tensorNames.contains("b\(start - 1).lut")
        {
            start -= 1
        }
        try bindDenseStage(
            head: &head, file: file, buckets: buckets[1..<start].map { (rows: $0.rows, format: $0.fmt) })
        guard start < buckets.count else { return head }

        func matrix(_ bucket: HeadMetadata.Bucket) throws -> Matrix {
            try Matrix(
                file: file, prefix: "b\(bucket.bucket)", rows: bucket.rows, columns: 2048,
                format: bucket.fmt, luts: luts)
        }
        let prefix = Int(head.m0 + head.m1)
        if prefix >= 4096 {
            let parts = try [Matrix(dense: dense)] + buckets[1..<start].map(matrix)
            head.pre_q6 = try projection(parts, bits: 6, forceAffine: true)
        }
        let tail = try buckets[start...].map(matrix)
        let count = vocabulary - prefix
        let high = try allocate(count * 1024)
        let low = try allocate(count * 256)
        let bounds = try allocate(count * 2)
        try repack.certify(tail, high: high, low: low, bounds: bounds)
        head.tail_n_mats = UInt32(tail.count)
        head.tail_m = UInt32(count)
        head.tail_hi4 = high.view
        head.tail_lo1 = low.view
        head.tail_r2 = bounds.view
        head.tail_scales = try concatenate(tail.compactMap(\.scales))
        head.tail_lut32 = try store(luts.q4Tensor("lm5", "F32", [32]).q4Floats().map(Float16.init))
        head.tail_s_in = try store(tail.compactMap(\.signs).flatMap { try $0.q4Floats() })
        var ends: [UInt32] = []
        withUnsafeMutableBytes(of: &head.tail_mat_rows) { bytes in
            let rows = bytes.bindMemory(to: UInt32.self)
            for (index, part) in tail.enumerated() {
                rows[index] = UInt32(part.rows)
                ends.append((ends.last ?? 0) + rows[index])
            }
        }
        head.tail_mat_ends = try store(ends)
        head.top_to_vocab = try store(Array(order.prefix(prefix)))
        head.tail_to_vocab = try store(Array(order.dropFirst(prefix)))
        return head
    }
}
