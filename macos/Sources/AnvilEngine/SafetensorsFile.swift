import CAnvilMetalCore
import Darwin
import Foundation

/// A page-aligned, read-only mapping. The kernel can reclaim clean pages between lookups.
final class ReadOnlyMapping {
    private let descriptor: Int32
    fileprivate let alignedLength: Int
    let pointer: UnsafeRawPointer
    let byteLength: Int

    init(url: URL) throws {
        let descriptor = open(url.path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
        guard descriptor >= 0 else {
            throw AnvilEngineError.checkpointNotFound(url.path)
        }
        do {
            let pageSize = Int(getpagesize())
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                info.st_size > 0, info.st_size <= Int.max - (pageSize - 1)
            else {
                throw AnvilEngineError.invalidManifest("Invalid file size or type for \(url.lastPathComponent)")
            }
            let size = Int(info.st_size)
            let aligned = (size + pageSize - 1) & ~(pageSize - 1)
            guard let address = mmap(nil, aligned, PROT_READ, MAP_SHARED, descriptor, 0), address != MAP_FAILED else {
                throw AnvilEngineError.invalidManifest("Cannot map \(url.lastPathComponent)")
            }
            self.descriptor = descriptor
            self.pointer = UnsafeRawPointer(address)
            self.byteLength = size
            self.alignedLength = aligned
        } catch {
            Darwin.close(descriptor)
            throw error
        }
    }

    deinit {
        let base = UnsafeMutableRawPointer(mutating: pointer)
        // Release clean UBC pages when unmapping a checkpoint so model switches reclaim RAM immediately.
        _ = msync(base, alignedLength, MS_INVALIDATE)
        munmap(base, alignedLength)
        Darwin.close(descriptor)
    }
}

/// Shares a single Metal allocation across all tensors in a file.
private final class MappedMetalFile {
    private let runtime: MetalRuntime
    private let file: ReadOnlyMapping
    private let handle: UnsafeMutableRawPointer
    let rawMTLBuffer: UnsafeMutableRawPointer
    var pointer: UnsafeRawPointer { file.pointer }
    var byteLength: Int { file.byteLength }

    init(url: URL, runtime: MetalRuntime) throws {
        self.runtime = runtime
        file = try ReadOnlyMapping(url: url)
        let address = UnsafeMutableRawPointer(mutating: file.pointer)
        let handle = anvil_metal_wrap_nocopy(runtime.context, address, file.alignedLength, 1)
        guard let handle, let raw = anvil_metal_raw_buffer(handle) else {
            anvil_metal_free_buffer(runtime.context, handle)
            throw AnvilEngineError.metalInitializationFailed("Cannot wrap \(url.lastPathComponent) in Metal")
        }
        self.handle = handle
        rawMTLBuffer = raw
    }

    deinit { anvil_metal_free_buffer(runtime.context, handle) }
}

/// A validated region of a safetensors file. Each slice retains its backing mapping.
public struct TensorSlice {
    fileprivate let mapping: MappedMetalFile

    /// The original safetensors data type.
    public let dtype: String

    /// The tensor dimensions, in file order.
    public let shape: [Int]

    /// The absolute byte offset in the file and its Metal buffer, including the header.
    public let byteOffset: Int

    /// The number of bytes occupied by this tensor.
    public let byteLength: Int

    /// The first tensor byte in the shared read-only mapping.
    public var pointer: UnsafeRawPointer { mapping.pointer.advanced(by: byteOffset) }

    /// The native tensor view. Keep the slice or file alive while using it.
    public var view: LamqPtrView {
        LamqPtrView(ptr: UInt64(UInt(bitPattern: pointer)), nbytes: UInt64(byteLength))
    }

    /// The underlying Metal buffer. Use ``byteOffset`` to locate this tensor.
    public var rawMTLBuffer: UnsafeMutableRawPointer { mapping.rawMTLBuffer }
}

/// Validates a safetensors index and maps its payload without copying weights into unified memory.
public final class SafetensorsFile {
    private var mapping: MappedMetalFile?
    private let dataStart: Int
    private let index: [String: Descriptor]

    /// Extra string properties stored under the reserved metadata key.
    public let metadata: [String: String]

    /// The names available for lookup, excluding metadata.
    public var tensorNames: Set<String> { Set(index.keys) }

    /// Opens a local checkpoint file and validates every shape and byte range.
    public init(url: URL, runtime: MetalRuntime) throws {
        let file = try MappedMetalFile(url: url, runtime: runtime)
        guard file.byteLength >= 8 else {
            throw AnvilEngineError.invalidManifest("Truncated safetensors length in \(url.lastPathComponent)")
        }
        let length = UInt64(littleEndian: file.pointer.load(as: UInt64.self))
        // The reference format limits the JSON header to 100 MB.
        guard length > 0, length <= 100_000_000, length <= file.byteLength - 8,
            file.pointer.load(fromByteOffset: 8, as: UInt8.self) == 0x7B
        else {
            throw AnvilEngineError.invalidManifest("Invalid safetensors header in \(url.lastPathComponent)")
        }
        let dataStart = 8 + Int(length)
        let header = Data(
            bytesNoCopy: UnsafeMutableRawPointer(mutating: file.pointer.advanced(by: 8)),
            count: Int(length),
            deallocator: .none
        )
        let entries: [String: Entry]
        do {
            entries = try JSONDecoder().decode([String: Entry].self, from: header)
        } catch {
            throw AnvilEngineError.invalidManifest("Cannot decode \(url.lastPathComponent) header (\(error))")
        }
        var metadata: [String: String] = [:]
        var tensors: [String: Descriptor] = [:]
        for (name, entry) in entries {
            switch entry {
            case .metadata(let values):
                metadata = values
            case .tensor(let descriptor):
                guard descriptor.isValid(payloadBytes: file.byteLength - dataStart) else {
                    throw AnvilEngineError.invalidManifest("Invalid tensor \(name) in \(url.lastPathComponent)")
                }
                tensors[name] = descriptor
            }
        }
        // Empty tensors can share an offset with the next non-empty tensor.
        var end = 0
        for tensor in tensors.values.sorted(by: { $0.dataOffsets.lexicographicallyPrecedes($1.dataOffsets) }) {
            guard tensor.dataOffsets[0] == end else {
                throw AnvilEngineError.invalidManifest("Overlapping or missing tensor data in \(url.lastPathComponent)")
            }
            end = tensor.dataOffsets[1]
        }
        guard end == file.byteLength - dataStart else {
            throw AnvilEngineError.invalidManifest("Unindexed data in \(url.lastPathComponent)")
        }
        self.mapping = file
        self.dataStart = dataStart
        self.index = tensors
        self.metadata = metadata
    }

    /// Returns a read-only tensor backed by the original file.
    public func tensor(named name: String) throws -> TensorSlice {
        guard let mapping else { throw AnvilEngineError.engineUnloaded }
        guard let tensor = index[name] else {
            throw AnvilEngineError.invalidManifest("Missing tensor \(name)")
        }
        return TensorSlice(
            mapping: mapping,
            dtype: tensor.dtype,
            shape: tensor.shape,
            byteOffset: dataStart + tensor.dataOffsets[0],
            byteLength: tensor.dataOffsets[1] - tensor.dataOffsets[0]
        )
    }

    /// Ends lookup and releases the mapping when the last outstanding slice leaves scope.
    public func close() {
        mapping = nil
    }

    private enum Entry: Decodable {
        case metadata([String: String])
        case tensor(Descriptor)

        init(from decoder: Decoder) throws {
            if decoder.codingPath.last?.stringValue == "__metadata__" {
                self = .metadata(try [String: String](from: decoder))
            } else {
                self = .tensor(try Descriptor(from: decoder))
            }
        }
    }

    private struct Descriptor: Decodable {
        let dtype: String
        let shape: [Int]
        let dataOffsets: [Int]

        enum CodingKeys: String, CodingKey {
            case dtype, shape
            case dataOffsets = "data_offsets"
        }

        func isValid(payloadBytes: Int) -> Bool {
            guard dataOffsets.count == 2, dataOffsets[0] >= 0, dataOffsets[0] <= dataOffsets[1],
                dataOffsets[1] <= payloadBytes
            else { return false }

            var bits: Int
            switch dtype {
            case "F4": bits = 4
            case "F6_E2M3", "F6_E3M2": bits = 6
            case "BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ": bits = 8
            case "U16", "I16", "F16", "BF16": bits = 16
            case "U32", "I32", "F32": bits = 32
            case "U64", "I64", "F64", "C64": bits = 64
            default: return false
            }
            for dimension in shape {
                let (product, overflow) = bits.multipliedReportingOverflow(by: dimension)
                guard dimension >= 0, !overflow else { return false }
                bits = product
            }
            return bits.isMultiple(of: 8) && bits / 8 == dataOffsets[1] - dataOffsets[0]
        }
    }
}
