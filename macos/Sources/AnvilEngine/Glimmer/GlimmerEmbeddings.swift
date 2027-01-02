import CAnvilMetalCore
import Foundation

/// Gathers only the requested embedding rows from the checkpoint.
///
/// The standalone BF16 table stays outside the Metal residency set. This leaves
/// about 2.5 GiB of unified memory available for the global KV planes.
struct GlimmerEmbeddings {
    private enum Storage {
        case hot(ReadOnlyMapping, Int)
        case dense(TensorSlice)
        case affine(codes: TensorSlice, scales: TensorSlice, biases: TensorSlice, bits: Int, group: Int)
    }

    private let storage: Storage
    private let rows: Int
    private let width: Int

    /// Dense tensors in a safetensors shard already have a Metal buffer.
    var gpuTable: LamqPtrView? {
        if case .dense(let tensor) = storage, tensor.dtype == "BF16" { return tensor.view }
        return nil
    }

    init(hot: URL, offset: Int, rows: Int, width: Int) throws {
        let file = try ReadOnlyMapping(url: hot)
        guard offset >= 0, offset % 2 == 0, rows > 0, width > 0,
            width <= (file.byteLength - offset) / 2 / rows
        else {
            throw AnvilEngineError.invalidManifest("Truncated BF16 embedding table")
        }
        storage = .hot(file, offset)
        self.rows = rows
        self.width = width
    }

    init(weights: GlimmerWeights, rows: Int, width: Int) throws {
        self.rows = rows
        self.width = width
        let base = "model.embed_tokens."
        if weights.contains(base + "scales") {
            let codes = try weights.tensor(base + "weight", ["U32"])
            let scales = try weights.tensor(base + "scales", ["F16", "BF16"])
            let biases = try weights.tensor(base + "biases", [scales.dtype], scales.shape)
            guard width >= 32, width % 32 == 0,
                codes.shape.count == 2, codes.shape[0] == rows, codes.shape[1] % (width / 32) == 0,
                scales.shape.count == 2, scales.shape[0] == rows, width % scales.shape[1] == 0,
                [32, 64, 128].contains(width / scales.shape[1]),
                [2, 3, 4, 5, 6, 8].contains(codes.shape[1] / (width / 32))
            else { throw AnvilEngineError.invalidManifest("Invalid affine embedding table") }
            storage = .affine(
                codes: codes, scales: scales, biases: biases,
                bits: codes.shape[1] / (width / 32), group: width / scales.shape[1]
            )
        } else {
            storage = .dense(try weights.tensor(base + "weight", ["BF16", "F16"], [rows, width]))
        }
    }

    func copyRow(_ id: Int, to destination: UnsafeMutableRawPointer) throws {
        guard (0..<rows).contains(id) else {
            throw AnvilEngineError.tokenizationFailed("Embedding index outside the vocabulary")
        }
        let offset = id * width
        let output = destination.assumingMemoryBound(to: UInt16.self)
        switch storage {
        case .hot(let file, let start):
            memcpy(destination, file.pointer + start + offset * 2, width * 2)
        case .dense(let value):
            if value.dtype == "BF16" {
                memcpy(destination, value.pointer + offset * 2, width * 2)
            } else {
                let input = value.pointer.assumingMemoryBound(to: Float16.self) + offset
                for j in 0..<width { output[j] = Self.bfloat16(Float(input[j])) }
            }
        case .affine(let codes, let scales, let biases, let bits, let group):
            let words = codes.pointer.assumingMemoryBound(to: UInt32.self) + offset / 32 * bits
            let mask = UInt32((1 << bits) - 1)
            for g in 0..<(width / group) {
                let index = offset / group + g
                let scale = Self.value(scales, at: index)
                let bias = Self.value(biases, at: index)
                for j in (g * group)..<((g + 1) * group) {
                    let word = j * bits / 32
                    let shift = j * bits % 32
                    var code = words[word] >> shift
                    if shift + bits > 32 { code |= words[word + 1] << (32 - shift) }
                    output[j] = Self.bfloat16(Float(code & mask) * scale + bias)
                }
            }
        }
    }

    private static func value(_ tensor: TensorSlice, at index: Int) -> Float {
        let bits = tensor.pointer.assumingMemoryBound(to: UInt16.self)[index]
        return tensor.dtype == "F16" ? Float(Float16(bitPattern: bits)) : Float(bitPattern: UInt32(bits) << 16)
    }

    private static func bfloat16(_ x: Float) -> UInt16 {
        let word = x.bitPattern
        return UInt16((word &+ 0x7fff &+ ((word >> 16) & 1)) >> 16)
    }
}
