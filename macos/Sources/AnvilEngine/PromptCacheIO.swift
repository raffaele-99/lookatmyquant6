import Compression
import CryptoKit
import Darwin
import Foundation

/// Page-aligned `F_NOCACHE` streaming I/O with optional Apple `COMPRESSION_LZ4` framing.
///
/// Every bulk `read` and `write` syscall on the file descriptor uses a 16 KiB-aligned
/// 4 MiB staging buffer at a 16 KiB-aligned file offset so XNU bypasses the Unified Buffer
/// Cache (UBC) cleanly without leaking snapshot pages into unified memory.
enum PromptCacheIO {
    /// Apple Silicon VM page size (16 KiB).
    static let pageSize = 16_384
    /// Bulk staging buffer size (4 MiB, an exact multiple of 16 KiB).
    static let chunkSize = 4 * 1024 * 1024
    /// Payloads at or above 64 KiB are compressed with streaming LZ4 by default.
    static let lz4Threshold = 65_536

    enum IOError: Error {
        case corrupt
        case compressionFailed
        case posix(POSIXError)
    }

    /// Serialises a safetensors header padded with ASCII spaces so `8 + json.count`
    /// is an exact multiple of 16 KiB (`pageSize`).
    static func makeAlignedHeader(_ entries: [String: Any]) throws -> Data {
        var json = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        let totalUnpadded = 8 + json.count
        let remainder = totalUnpadded % pageSize
        if remainder != 0 {
            let pad = pageSize - remainder
            json.append(contentsOf: repeatElement(UInt8(0x20), count: pad))
        }
        var length = UInt64(json.count).littleEndian
        var header = Data(capacity: 8 + json.count)
        withUnsafeBytes(of: &length) { header.append(contentsOf: $0) }
        header.append(json)
        return header
    }

    /// Builds a valid safetensors header for a compressed payload whose size is written
    /// at a fixed width (16 digits zero-padded in metadata / exact offsets) so the header
    /// occupies a deterministic 16 KiB-aligned prefix before and after streaming compression.
    static func makeAlignedHeader(
        metadata: [String: String],
        tensors: [(name: String, shape: [Int], offset: Int, size: Int)],
        checksumOffset: Int,
        checksumSize: Int = SHA256.Digest.byteCount,
        minTotalBytes: Int = pageSize
    ) throws -> Data {
        var entries: [String: Any] = ["__metadata__": metadata]
        for tensor in tensors {
            entries[tensor.name] = [
                "dtype": "U8",
                "shape": tensor.shape,
                "data_offsets": [tensor.offset, tensor.offset + tensor.size],
            ]
        }
        entries["sha256"] = [
            "dtype": "U8",
            "shape": [checksumSize],
            "data_offsets": [checksumOffset, checksumOffset + checksumSize],
        ]
        var json = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        let target = max(minTotalBytes, ((8 + json.count + pageSize - 1) / pageSize) * pageSize)
        let pad = target - (8 + json.count)
        if pad > 0 {
            json.append(contentsOf: repeatElement(UInt8(0x20), count: pad))
        }
        var length = UInt64(json.count).littleEndian
        var header = Data(capacity: target)
        withUnsafeBytes(of: &length) { header.append(contentsOf: $0) }
        header.append(json)
        return header
    }

    /// Allocates a 16 KiB-aligned raw buffer suitable for `F_NOCACHE` direct I/O.
    final class PageAlignedBuffer {
        let pointer: UnsafeMutableRawPointer
        let capacity: Int

        init(capacity: Int = PromptCacheIO.chunkSize) throws {
            let aligned = max(PromptCacheIO.pageSize, ((capacity + PromptCacheIO.pageSize - 1) / PromptCacheIO.pageSize) * PromptCacheIO.pageSize)
            var raw: UnsafeMutableRawPointer?
            let rc = posix_memalign(&raw, PromptCacheIO.pageSize, aligned)
            guard rc == 0, let base = raw else {
                throw IOError.posix(POSIXError(POSIXErrorCode(rawValue: rc) ?? .ENOMEM))
            }
            pointer = base
            self.capacity = aligned
        }

        deinit {
            free(pointer)
        }
    }

    /// Buffers arbitrary writes and flushes exact 16 KiB-aligned chunks to an `F_NOCACHE` fd.
    final class DirectWriter {
        private let fd: Int32
        private let staging: PageAlignedBuffer
        private var buffered = 0
        private(set) var bytesWritten = 0

        init(fd: Int32, capacity: Int = PromptCacheIO.chunkSize) throws {
            self.fd = fd
            self.staging = try PageAlignedBuffer(capacity: capacity)
        }

        func write(_ bytes: UnsafeRawBufferPointer) throws {
            guard !bytes.isEmpty, let srcBase = bytes.baseAddress else { return }
            var offset = 0
            while offset < bytes.count {
                let space = staging.capacity - buffered
                let take = min(space, bytes.count - offset)
                (staging.pointer + buffered).copyMemory(from: srcBase + offset, byteCount: take)
                buffered += take
                offset += take
                if buffered == staging.capacity {
                    try flushFullPages(staging.capacity)
                }
            }
        }

        func write(_ data: Data) throws {
            try data.withUnsafeBytes { try write($0) }
        }

        /// Flushes any full 16 KiB pages first, then writes the final `< 16 KiB` EOF remainder.
        func finish() throws {
            let wholePages = (buffered / PromptCacheIO.pageSize) * PromptCacheIO.pageSize
            if wholePages > 0 {
                try flushFullPages(wholePages)
            }
            if buffered > 0 {
                try Self.writeAll(UnsafeRawBufferPointer(start: staging.pointer, count: buffered), to: fd)
                bytesWritten += buffered
                buffered = 0
            }
        }

        /// Overwrites a 16 KiB-aligned header at file offset 0 using `pwrite` with a page-aligned buffer.
        func pwriteHeaderAtZero(_ header: Data) throws {
            guard header.count <= staging.capacity, header.count.isMultiple(of: PromptCacheIO.pageSize) else {
                throw IOError.corrupt
            }
            header.withUnsafeBytes { src in
                if let base = src.baseAddress {
                    staging.pointer.copyMemory(from: base, byteCount: header.count)
                }
            }
            var offset = 0
            while offset < header.count {
                let n = Darwin.pwrite(fd, staging.pointer + offset, header.count - offset, off_t(offset))
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { throw IOError.posix(Self.posixError()) }
                offset += n
            }
        }

        private func flushFullPages(_ count: Int) throws {
            try Self.writeAll(UnsafeRawBufferPointer(start: staging.pointer, count: count), to: fd)
            bytesWritten += count
            let remaining = buffered - count
            if remaining > 0 {
                memmove(staging.pointer, staging.pointer + count, remaining)
            }
            buffered = remaining
        }

        private static func writeAll(_ bytes: UnsafeRawBufferPointer, to fd: Int32) throws {
            var offset = 0
            while offset < bytes.count {
                let n = Darwin.write(fd, bytes.baseAddress! + offset, bytes.count - offset)
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { throw IOError.posix(posixError()) }
                offset += n
            }
        }

        private static func posixError() -> POSIXError {
            POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    /// Reads an `F_NOCACHE` file strictly in 16 KiB-aligned bulk chunks and serves arbitrary slices.
    final class DirectReader {
        private let fd: Int32
        private let staging: PageAlignedBuffer
        private var cursor = 0
        private var available = 0
        private var eof = false

        init(fd: Int32, capacity: Int = PromptCacheIO.chunkSize) throws {
            self.fd = fd
            self.staging = try PageAlignedBuffer(capacity: capacity)
        }

        func readExact(into dst: UnsafeMutableRawBufferPointer) throws {
            guard !dst.isEmpty, let dstBase = dst.baseAddress else { return }
            var filled = 0
            while filled < dst.count {
                if cursor == available {
                    try refill()
                    if available == 0 { throw IOError.corrupt }
                }
                let take = min(available - cursor, dst.count - filled)
                (dstBase + filled).copyMemory(from: staging.pointer + cursor, byteCount: take)
                cursor += take
                filled += take
            }
        }

        func readData(count: Int) throws -> Data {
            var data = Data(count: count)
            try data.withUnsafeMutableBytes { try readExact(into: $0) }
            return data
        }

        /// Reads up to `maxCount` available bytes from the aligned staging buffer without extra copies.
        func nextChunk(maxCount: Int) throws -> UnsafeRawBufferPointer {
            guard maxCount > 0 else { return UnsafeRawBufferPointer(start: nil, count: 0) }
            if cursor == available {
                try refill()
                if available == 0 { return UnsafeRawBufferPointer(start: nil, count: 0) }
            }
            let take = min(available - cursor, maxCount)
            let slice = UnsafeRawBufferPointer(start: staging.pointer + cursor, count: take)
            cursor += take
            return slice
        }

        private func refill() throws {
            cursor = 0
            available = 0
            guard !eof else { return }
            // Read as much as possible up to `staging.capacity` (4 MiB) so every non-EOF
            // syscall lands on an exact 4 MiB / 16 KiB boundary.
            while available < staging.capacity {
                let n = Darwin.read(fd, staging.pointer + available, staging.capacity - available)
                if n < 0, errno == EINTR { continue }
                guard n >= 0 else { throw IOError.posix(POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)) }
                if n == 0 {
                    eof = true
                    break
                }
                available += n
            }
        }
    }

    /// Streams raw bytes through Apple `COMPRESSION_LZ4` into a `DirectWriter` while hashing the raw bytes.
    final class LZ4StreamWriter {
        private var stream = compression_stream(
            dst_ptr: UnsafeMutablePointer<UInt8>(bitPattern: 1)!,
            dst_size: 0,
            src_ptr: UnsafePointer<UInt8>(bitPattern: 1)!,
            src_size: 0,
            state: nil
        )
        private var initialized = false
        private let outBuf: PageAlignedBuffer
        private let writer: DirectWriter
        private var hash = SHA256()
        private(set) var compressedBytes = 0

        init(writer: DirectWriter) throws {
            self.writer = writer
            self.outBuf = try PageAlignedBuffer(capacity: 256 * 1024)
            let status = compression_stream_init(&stream, COMPRESSION_STREAM_ENCODE, COMPRESSION_LZ4)
            guard status == COMPRESSION_STATUS_OK else { throw IOError.compressionFailed }
            initialized = true
        }

        deinit {
            if initialized { compression_stream_destroy(&stream) }
        }

        func update(_ input: UnsafeRawBufferPointer) throws {
            guard !input.isEmpty, let base = input.baseAddress else { return }
            hash.update(bufferPointer: input)
            stream.src_ptr = base.assumingMemoryBound(to: UInt8.self)
            stream.src_size = input.count
            while stream.src_size > 0 {
                stream.dst_ptr = outBuf.pointer.assumingMemoryBound(to: UInt8.self)
                stream.dst_size = outBuf.capacity
                let status = compression_stream_process(&stream, 0)
                guard status == COMPRESSION_STATUS_OK || status == COMPRESSION_STATUS_END else {
                    throw IOError.compressionFailed
                }
                let produced = outBuf.capacity - stream.dst_size
                if produced > 0 {
                    try writer.write(UnsafeRawBufferPointer(start: outBuf.pointer, count: produced))
                    compressedBytes += produced
                }
            }
        }

        func finalize() throws -> SHA256.Digest {
            stream.src_size = 0
            while true {
                stream.dst_ptr = outBuf.pointer.assumingMemoryBound(to: UInt8.self)
                stream.dst_size = outBuf.capacity
                let status = compression_stream_process(&stream, Int32(COMPRESSION_STREAM_FINALIZE.rawValue))
                let produced = outBuf.capacity - stream.dst_size
                if produced > 0 {
                    try writer.write(UnsafeRawBufferPointer(start: outBuf.pointer, count: produced))
                    compressedBytes += produced
                }
                if status == COMPRESSION_STATUS_END { break }
                guard status == COMPRESSION_STATUS_OK else { throw IOError.compressionFailed }
            }
            return hash.finalize()
        }
    }

    /// Streams LZ4-compressed bytes from a `DirectReader` directly into caller slices while hashing raw output.
    final class LZ4StreamReader {
        private var stream = compression_stream(
            dst_ptr: UnsafeMutablePointer<UInt8>(bitPattern: 1)!,
            dst_size: 0,
            src_ptr: UnsafePointer<UInt8>(bitPattern: 1)!,
            src_size: 0,
            state: nil
        )
        private var initialized = false
        private let reader: DirectReader
        private var remainingCompressed: Int
        private var reachedEnd = false
        private var hash = SHA256()

        init(reader: DirectReader, compressedBytes: Int) throws {
            self.reader = reader
            self.remainingCompressed = compressedBytes
            let status = compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, COMPRESSION_LZ4)
            guard status == COMPRESSION_STATUS_OK else { throw IOError.compressionFailed }
            initialized = true
        }

        deinit {
            if initialized { compression_stream_destroy(&stream) }
        }

        func readExact(into dst: UnsafeMutableRawBufferPointer) throws {
            guard !dst.isEmpty, let dstBase = dst.baseAddress else { return }
            stream.dst_ptr = dstBase.assumingMemoryBound(to: UInt8.self)
            stream.dst_size = dst.count
            while stream.dst_size > 0 {
                if stream.src_size == 0, remainingCompressed > 0 {
                    let chunk = try reader.nextChunk(maxCount: remainingCompressed)
                    guard !chunk.isEmpty, let base = chunk.baseAddress else { throw IOError.corrupt }
                    stream.src_ptr = base.assumingMemoryBound(to: UInt8.self)
                    stream.src_size = chunk.count
                    remainingCompressed -= chunk.count
                }
                let flags: Int32 = (remainingCompressed == 0 && stream.src_size == 0)
                    ? Int32(COMPRESSION_STREAM_FINALIZE.rawValue)
                    : 0
                let prevDst = stream.dst_size
                let prevSrc = stream.src_size
                let status = compression_stream_process(&stream, flags)
                if status == COMPRESSION_STATUS_END {
                    reachedEnd = true
                    if stream.dst_size > 0 { throw IOError.corrupt }
                    break
                }
                guard status == COMPRESSION_STATUS_OK else { throw IOError.corrupt }
                if stream.dst_size == prevDst && stream.src_size == prevSrc {
                    throw IOError.corrupt
                }
            }
            hash.update(bufferPointer: UnsafeRawBufferPointer(dst))
        }

        func finish() throws -> SHA256.Digest {
            var sink: UInt8 = 0
            while !reachedEnd {
                if stream.src_size == 0, remainingCompressed > 0 {
                    let chunk = try reader.nextChunk(maxCount: remainingCompressed)
                    guard !chunk.isEmpty, let base = chunk.baseAddress else { throw IOError.corrupt }
                    stream.src_ptr = base.assumingMemoryBound(to: UInt8.self)
                    stream.src_size = chunk.count
                    remainingCompressed -= chunk.count
                }
                let status = withUnsafeMutablePointer(to: &sink) { ptr -> compression_status in
                    stream.dst_ptr = ptr
                    stream.dst_size = 1
                    return compression_stream_process(
                        &stream,
                        remainingCompressed == 0 && stream.src_size == 0
                            ? Int32(COMPRESSION_STREAM_FINALIZE.rawValue)
                            : 0
                    )
                }
                if stream.dst_size == 0 {
                    // Extra decompressed bytes beyond expected raw payload length.
                    throw IOError.corrupt
                }
                if status == COMPRESSION_STATUS_END {
                    reachedEnd = true
                    break
                }
                guard status == COMPRESSION_STATUS_OK else { throw IOError.corrupt }
            }
            guard remainingCompressed == 0, stream.src_size == 0 else { throw IOError.corrupt }
            return hash.finalize()
        }
    }

    /// Reads and validates a safetensors header from a `DirectReader`, returning the JSON object and raw header length.
    static func readHeader(from reader: DirectReader, maxHeaderBytes: Int = 8 * 1024 * 1024) throws -> (json: [String: Any], totalHeaderBytes: Int, rawHeader: Data) {
        let lenData = try reader.readData(count: 8)
        let jsonLen = lenData.withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
        guard jsonLen > 0, jsonLen <= maxHeaderBytes - 8 else { throw IOError.corrupt }
        let jsonData = try reader.readData(count: jsonLen)
        guard let object = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw IOError.corrupt
        }
        var raw = Data(capacity: 8 + jsonLen)
        raw.append(lenData)
        raw.append(jsonData)
        return (object, 8 + jsonLen, raw)
    }
}
