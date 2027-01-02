import AnvilCore
import CryptoKit
import Darwin
import Foundation

/// Stores physical KV rows in an opt-in, size-limited disk prompt cache.
///
/// The inference actor exclusively owns the borrowed buffers during each synchronous operation.
/// Snapshots preserve ring order so the decoder can resume at the original token offset.
/// All `F_NOCACHE` I/O uses 16 KiB-aligned headers and 4 MiB page-aligned staging buffers,
/// with automatic streaming `COMPRESSION_LZ4` for payloads at or above 64 KiB.
struct GlimmerPromptCache {
    private static let prefix = "anvil_glimmer_v1"
    private let directory: URL?
    private let fingerprint: String
    private let budgetGB: Double
    private let budget: Int
    private let lz4Threshold: Int

    var enabled: Bool { directory != nil && budget > 0 }

    init(
        config: AnvilConfiguration, fingerprint: String,
        lz4Threshold: Int = PromptCacheIO.lz4Threshold
    ) throws {
        let limit = config.promptCacheGb * 1_073_741_824
        guard limit.isFinite, limit >= 0, limit < Double(Int.max) else {
            throw AnvilEngineError.internalError("Invalid disk prompt cache budget.")
        }
        budget = Int(limit)
        budgetGB = config.promptCacheGb
        self.lz4Threshold = lz4Threshold
        let key = "\(fingerprint)|\(config.globalKv)"
        self.fingerprint = Self.hex(SHA256.hash(data: Data(key.utf8)))
        guard let path = config.promptCacheDir?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty else {
            directory = nil
            return
        }
        let root = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true)
        directory = root
        if budget > 0 {
            if let volume = VolumeInspector.externalVolumeRoot(for: root.path),
                !VolumeInspector.isMountPointMounted(volume.mountRoot)
            {
                throw AnvilEngineError.internalError("Mount the disk prompt cache volume before use.")
            }
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        }
    }

    /// Reports only snapshots owned by this version of the Glimmer cache.
    func status(memoryEntries: Int = 0) -> PromptCacheStatus {
        let files = snapshots()
        return PromptCacheStatus(
            enabled: enabled,
            dir: directory?.path,
            budgetGb: budgetGB,
            usedBytes: files.reduce(0) { $0 + Int64($1.size) },
            snapshotCount: files.count,
            memoryEntries: memoryEntries
        )
    }

    /// Removes only Glimmer snapshots, leaving neighbouring weights and unrelated files intact.
    func clear() throws -> CacheClearResponse {
        let files = snapshots()
        var removed: Int64 = 0
        for file in files {
            try FileManager.default.removeItem(at: file.url)
            removed += Int64(file.size)
        }
        return CacheClearResponse(clearedBytes: removed, removedFiles: files.count)
    }

    /// Restores the longest valid prefix and returns the number of restored tokens.
    func restore(prefixOf tokens: [Int], regions: [GlimmerCacheRegion]) throws -> Int {
        guard enabled, !tokens.isEmpty, !regions.isEmpty else { return 0 }
        let candidates = snapshots().filter {
            $0.fingerprint == fingerprint && $0.count <= tokens.count
        }.sorted { $0.count > $1.count }
        var previous = 0
        var digest = ""
        for file in candidates {
            try Task.checkCancellation()
            if previous != file.count {
                previous = file.count
                digest = Self.tokenDigest(tokens, count: previous)
            }
            guard file.digest == digest,
                regions.allSatisfy({ $0.ring || file.count <= $0.capacity })
            else { continue }
            let layout = try Layout(count: file.count, digest: digest, fingerprint: fingerprint, regions: regions)
            do {
                try read(file, layout: layout)
                try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.url.path)
                return file.count
            } catch CacheError.corrupt, PromptCacheIO.IOError.corrupt, PromptCacheIO.IOError.compressionFailed {
                try? FileManager.default.removeItem(at: file.url)
            } catch is POSIXError, PromptCacheIO.IOError.posix {
                // Another process can evict a snapshot during the lookup.
                continue
            }
        }
        return 0
    }

    /// Streams one head from one cache plane at a time and atomically publishes the snapshot.
    func store(tokens: [Int], regions: [GlimmerCacheRegion]) throws {
        guard enabled, let directory, !tokens.isEmpty, !regions.isEmpty else { return }
        try Task.checkCancellation()
        let digest = Self.tokenDigest(tokens, count: tokens.count)
        let layout = try Layout(count: tokens.count, digest: digest, fingerprint: fingerprint, regions: regions)
        let useLZ4 = layout.rawPayloadBytes >= lz4Threshold
        if !useLZ4, layout.rawFileBytes > budget { return }
        let name = "\(Self.prefix)-\(fingerprint)-\(tokens.count)-\(digest).safetensors"
        let destination = directory.appending(path: name)
        let temporary = directory.appending(path: ".\(UUID().uuidString).incomplete")
        let fd = open(temporary.path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { throw Self.ioError() }
        defer {
            close(fd)
            unlink(temporary.path)
        }
        _ = fcntl(fd, F_NOCACHE, 1)
        let writer = try PromptCacheIO.DirectWriter(fd: fd)
        let finalBytes: Int
        if useLZ4 {
            let reserve = try layout.lz4Header(compressedBytes: Int.max - 1024).count
            try writer.write(Data(repeating: 0x20, count: reserve))
            let lz4 = try PromptCacheIO.LZ4StreamWriter(writer: writer)
            try layout.stream { chunk in
                try lz4.update(UnsafeRawBufferPointer(chunk))
            }
            let checksum = try lz4.finalize()
            try checksum.withUnsafeBytes { try writer.write($0) }
            try writer.finish()
            let finalHeader = try layout.lz4Header(compressedBytes: lz4.compressedBytes, minTotalBytes: reserve)
            guard finalHeader.count == reserve else { throw CacheError.corrupt }
            try writer.pwriteHeaderAtZero(finalHeader)
            finalBytes = reserve + lz4.compressedBytes + SHA256.Digest.byteCount
        } else {
            try writer.write(layout.rawHeader)
            var hash = SHA256()
            try layout.stream { chunk in
                hash.update(bufferPointer: UnsafeRawBufferPointer(chunk))
                try writer.write(UnsafeRawBufferPointer(chunk))
            }
            try hash.finalize().withUnsafeBytes { try writer.write($0) }
            try writer.finish()
            finalBytes = layout.rawFileBytes
        }
        guard finalBytes <= budget else { return }
        try Task.checkCancellation()
        guard rename(temporary.path, destination.path) == 0 else { throw Self.ioError() }
        let files = snapshots()
        var used = files.reduce(0) { $0 + $1.size }
        for file in files.sorted(by: { $0.modified < $1.modified }) where used > budget {
            guard file.url.lastPathComponent != name else { continue }
            try FileManager.default.removeItem(at: file.url)
            used -= file.size
        }
    }

    private enum CacheError: Error { case corrupt }

    private struct Snapshot {
        let url: URL
        let fingerprint: String
        let count: Int
        let digest: String
        let size: Int
        let modified: Date
    }

    private func snapshots() -> [Snapshot] {
        let keys: Set<URLResourceKey> = [
            .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey, .contentModificationDateKey,
        ]
        guard let directory,
            let urls = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: Array(keys))
        else { return [] }
        return urls.compactMap { url in
            guard url.pathExtension == "safetensors" else { return nil }
            let parts = url.deletingPathExtension().lastPathComponent.split(
                separator: "-", omittingEmptySubsequences: false)
            guard parts.count == 4, parts[0] == Self.prefix,
                parts[1].count == 64, parts[1].allSatisfy(\.isHexDigit),
                let count = Int(parts[2]), count > 0,
                parts[3].count == 64, parts[3].allSatisfy(\.isHexDigit),
                let values = try? url.resourceValues(forKeys: keys), values.isRegularFile == true,
                values.isSymbolicLink != true, let size = values.fileSize
            else { return nil }
            return Snapshot(
                url: url, fingerprint: String(parts[1]), count: count, digest: String(parts[3]),
                size: size, modified: values.contentModificationDate ?? .distantPast
            )
        }
    }

    /// Derives all offsets from the live allocation, never from untrusted file dimensions.
    private struct Layout {
        let rawHeader: Data
        let rawPayloadBytes: Int
        let rawFileBytes: Int
        let layoutDigest: String
        let digest: String
        let fingerprint: String
        let count: Int
        let regions: [GlimmerCacheRegion]

        init(count: Int, digest: String, fingerprint: String, regions: [GlimmerCacheRegion]) throws {
            self.count = count
            self.digest = digest
            self.fingerprint = fingerprint
            self.regions = regions
            var entries: [String: Any] = [
                "__metadata__": ["format": GlimmerPromptCache.prefix, "fingerprint": fingerprint, "tokens": digest]
            ]
            var offset = 0
            var schemaHash = SHA256()
            for region in regions {
                guard region.heads > 0, region.capacity > 0, region.bytesPerRow > 0,
                    region.capacity <= Int.max / region.bytesPerRow / region.heads,
                    !region.name.isEmpty, region.name != "sha256", region.name != "lz4_stream",
                    entries[region.name] == nil
                else { throw AnvilEngineError.invalidManifest("Invalid prompt cache plane") }
                guard region.ring || count <= region.capacity else {
                    throw AnvilEngineError.contextExceeded(promptTokens: count, contextLimit: region.capacity)
                }
                let rows = min(count, region.capacity)
                let length = region.heads * rows * region.bytesPerRow
                guard length <= Int.max - offset else {
                    throw AnvilEngineError.invalidManifest("Prompt cache size overflow")
                }
                entries[region.name] = [
                    "dtype": "U8", "shape": [region.heads, rows, region.bytesPerRow],
                    "data_offsets": [offset, offset + length],
                ]
                schemaHash.update(data: Data("\(region.name):\(region.heads):\(rows):\(region.bytesPerRow)\n".utf8))
                offset += length
            }
            let checksum = SHA256.Digest.byteCount
            guard offset < Int.max - checksum - 8 else { throw CacheError.corrupt }
            entries["sha256"] = ["dtype": "U8", "shape": [checksum], "data_offsets": [offset, offset + checksum]]
            rawHeader = try PromptCacheIO.makeAlignedHeader(entries)
            guard rawHeader.count <= Int.max - offset - checksum else { throw CacheError.corrupt }
            rawPayloadBytes = offset
            rawFileBytes = rawHeader.count + offset + checksum
            layoutDigest = GlimmerPromptCache.hex(schemaHash.finalize())
        }

        func lz4Header(compressedBytes: Int, minTotalBytes: Int = PromptCacheIO.pageSize) throws -> Data {
            try PromptCacheIO.makeAlignedHeader(
                metadata: [
                    "format": GlimmerPromptCache.prefix,
                    "fingerprint": fingerprint,
                    "tokens": digest,
                    "compression": "lz4",
                    "layout_sha256": layoutDigest,
                    "raw_bytes": String(rawPayloadBytes),
                ],
                tensors: [(name: "lz4_stream", shape: [compressedBytes], offset: 0, size: compressedBytes)],
                checksumOffset: compressedBytes,
                minTotalBytes: minTotalBytes
            )
        }

        func stream(_ operation: (UnsafeMutableRawBufferPointer) throws -> Void) throws {
            for region in regions {
                let stride = region.capacity * region.bytesPerRow
                let span = min(count, region.capacity) * region.bytesPerRow
                for head in 0..<region.heads {
                    var offset = 0
                    while offset < span {
                        try Task.checkCancellation()
                        let bytes = min(span - offset, PromptCacheIO.chunkSize)
                        let address = region.pointer.advanced(by: head * stride + offset)
                        try operation(UnsafeMutableRawBufferPointer(start: address, count: bytes))
                        offset += bytes
                    }
                }
            }
        }

        func discard() {
            for region in regions {
                let stride = region.capacity * region.bytesPerRow
                for head in 0..<region.heads {
                    memset(region.pointer + head * stride, 0, min(count, region.capacity) * region.bytesPerRow)
                }
            }
        }
    }

    private func read(_ file: Snapshot, layout: Layout) throws {
        let fd = open(file.url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { throw Self.ioError() }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        let reader = try PromptCacheIO.DirectReader(fd: fd)
        let (json, headerBytes, rawHeader) = try PromptCacheIO.readHeader(from: reader)
        let meta = json["__metadata__"] as? [String: String]
        let compression = meta?["compression"]

        if compression == "lz4" {
            guard meta?["format"] == Self.prefix,
                meta?["fingerprint"] == fingerprint,
                meta?["tokens"] == file.digest,
                meta?["layout_sha256"] == layout.layoutDigest,
                meta?["raw_bytes"] == String(layout.rawPayloadBytes),
                let streamEntry = json["lz4_stream"] as? [String: Any],
                let offsets = streamEntry["data_offsets"] as? [Int],
                offsets.count == 2, offsets[0] == 0, offsets[1] >= 0,
                file.size == headerBytes + offsets[1] + SHA256.Digest.byteCount
            else { throw CacheError.corrupt }
            do {
                let lz4 = try PromptCacheIO.LZ4StreamReader(reader: reader, compressedBytes: offsets[1])
                try layout.stream { chunk in
                    try lz4.readExact(into: chunk)
                }
                let digest = try lz4.finish()
                let checksum = try reader.readData(count: SHA256.Digest.byteCount)
                guard Data(digest) == checksum else { throw CacheError.corrupt }
            } catch {
                layout.discard()
                throw error
            }
            return
        }

        guard compression == nil || compression == "none",
            file.size == headerBytes + layout.rawPayloadBytes + SHA256.Digest.byteCount
        else { throw CacheError.corrupt }
        if rawHeader != layout.rawHeader {
            let expected = try JSONSerialization.jsonObject(with: layout.rawHeader.dropFirst(8)) as? NSDictionary
            guard let expected, expected.isEqual(json as NSDictionary) else { throw CacheError.corrupt }
        }
        var hash = SHA256()
        do {
            try layout.stream { chunk in
                try reader.readExact(into: chunk)
                hash.update(bufferPointer: UnsafeRawBufferPointer(chunk))
            }
            let checksum = try reader.readData(count: SHA256.Digest.byteCount)
            guard Data(hash.finalize()) == checksum else { throw CacheError.corrupt }
        } catch {
            layout.discard()
            throw error
        }
    }

    private static func ioError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }

    private static func tokenDigest(_ tokens: [Int], count: Int) -> String {
        var hash = SHA256()
        tokens.withUnsafeBytes {
            hash.update(bufferPointer: UnsafeRawBufferPointer(rebasing: $0.prefix(count * MemoryLayout<Int>.size)))
        }
        return hex(hash.finalize())
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
