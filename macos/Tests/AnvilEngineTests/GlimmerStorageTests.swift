import Foundation
import Testing

@testable import AnvilEngine

@Suite
struct GlimmerStorageTests {
    @Test
    func fullContextKVFootprint() throws {
        let ringBytes = 78 * 1_048_576
        for (bits, globalRow) in [(0, 256), (4, 80), (8, 144)] {
            for count in [1, 2048, 262_144] {
                let bytes = try GlimmerKVCache.storageBytes(capacity: count, bits: bits)
                #expect(bytes == ringBytes + 13 * 2 * 2 * count * globalRow)
            }
        }
        for (size, bits) in [(0, 4), (262_145, 4), (1, 3), (Int.max, 0)] {
            #expect(throws: AnvilEngineError.self) {
                try GlimmerKVCache.storageBytes(capacity: size, bits: bits)
            }
        }
    }

    @Test
    func mappedRowsAndBounds() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try Data(0..<20).write(to: url)
        let embedding = try GlimmerEmbeddings(hot: url, offset: 4, rows: 2, width: 4)
        #expect(embedding.gpuTable == nil)
        var bytes = [UInt8](repeating: 0, count: 8)
        try bytes.withUnsafeMutableBytes { buffer in
            let pointer = try #require(buffer.baseAddress)
            try embedding.copyRow(1, to: pointer)
            for index in [-1, 2, Int.max] {
                #expect(throws: AnvilEngineError.self) { try embedding.copyRow(index, to: pointer) }
            }
        }
        #expect(bytes == Array(12..<20))
        for offset in [-1, 1, 6, Int.max] {
            #expect(throws: AnvilEngineError.self) {
                try GlimmerEmbeddings(hot: url, offset: offset, rows: 2, width: 4)
            }
        }
    }

    @Test
    func packedAffineRows() throws {
        let runtime = try MetalRuntime()
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        for bits in [2, 3, 4, 5, 6, 8] {
            let count = 8 * bits
            var header = """
                {"model.embed_tokens.weight":{"dtype":"U32","shape":[2,\(bits)],"data_offsets":[0,\(count)]},
                "model.embed_tokens.scales":{"dtype":"F16","shape":[2,1],"data_offsets":[\(count),\(count+4)]},
                "model.embed_tokens.biases":{"dtype":"F16","shape":[2,1],"data_offsets":[\(count+4),\(count+8)]}}
                """
            while header.utf8.count % 8 != 0 { header += " " }
            var length = UInt64(header.utf8.count).littleEndian
            var data = withUnsafeBytes(of: &length) { Data($0) } + Data(header.utf8)
            var payload = Data(repeating: 0, count: count)
            let mask = (1 << bits) - 1
            for column in 0..<32 {
                for bit in 0..<bits where (column >> bit) & 1 != 0 {
                    let index = (32 + column) * bits + bit
                    payload[index / 8] |= 1 << (index % 8)
                }
            }
            data.append(payload)
            let metadata: [Float16] = [0, 2, 0, -1]
            metadata.withUnsafeBytes { data.append(contentsOf: $0) }
            try data.write(to: url, options: .atomic)
            let weights = try GlimmerWeights(files: [url], runtime: runtime)
            let rows = try GlimmerEmbeddings(weights: weights, rows: 2, width: 32)
            var result = [UInt16](repeating: 0, count: 32)
            try result.withUnsafeMutableBytes { try rows.copyRow(1, to: $0.baseAddress!) }
            let floats = result.map { Float(bitPattern: UInt32($0) << 16) }
            #expect(floats == (0..<32).map { Float(2 * ($0 & mask) - 1) })
        }
    }
}
