import AnvilCore
import CryptoKit
import Darwin
import Foundation

/// Stores exact Qwen4 prefix states as private, atomically published safetensors files.
///
/// The inference actor holds the command queue idle throughout each transfer.
/// All `F_NOCACHE` transfers use 16 KiB-aligned headers and 4 MiB page-aligned staging buffers,
/// with automatic streaming `COMPRESSION_LZ4` for payloads at or above 64 KiB.
struct Qwen4PromptCache {
    private static let prefix = "anvil_qwen4_v1"
    private let directory: URL?
    private let budget: Int
    private let budgetGB: Double
    private let identity: String
    private let lz4Threshold: Int

    var enabled: Bool { directory != nil && budget > 0 }

    init(config: AnvilConfiguration, fingerprint: String, lz4Threshold: Int = PromptCacheIO.lz4Threshold) throws {
        let bytes = config.promptCacheGb * 1_073_741_824
        guard bytes.isFinite, bytes >= 0, bytes < Double(Int.max) else {
            throw AnvilEngineError.internalError("Invalid disk prompt cache budget")
        }
        budget = Int(bytes)
        budgetGB = config.promptCacheGb
        self.lz4Threshold = lz4Threshold
        let key = [
            fingerprint, config.globalKv, config.routerMode ?? "auto",
            String(config.fullTable), String(config.swiftOverlay), config.drafter ?? "auto",
        ].joined(separator: "|")
        identity = Self.hex(SHA256.hash(data: Data(key.utf8)))
        guard let path = config.promptCacheDir?.trimmingCharacters(in: .whitespacesAndNewlines),
            !path.isEmpty, budget > 0
        else {
            directory = nil
            return
        }

        let root = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true).standardizedFileURL
        if let volume = VolumeInspector.externalVolumeRoot(for: root.path),
            !VolumeInspector.isMountPointMounted(volume.mountRoot)
        {
            throw AnvilEngineError.internalError("Mount the Qwen4 disk prompt cache volume before use.")
        }
        if config.requireExternalVolume,
            VolumeInspector.externalVolumeRoot(for: root.resolvingSymlinksInPath().path) == nil
        {
            throw AnvilEngineError.internalError("The Qwen4 disk prompt cache requires an external volume.")
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        directory = root
    }

    /// Identifies a checkpoint, including its overlays and external blobs, without paging in weights.
    static func fingerprint(directory: URL) throws -> String {
        let root = directory.resolvingSymlinksInPath()
        let files = try FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: nil, options: .skipsHiddenFiles
        )
        var digest = SHA256()
        for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard ["json", "safetensors", "bin", "blob"].contains(file.pathExtension),
                !file.lastPathComponent.hasPrefix("\(prefix)-")
            else { continue }
            let path = file.resolvingSymlinksInPath().path
            var info = stat()
            guard stat(path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
                throw AnvilEngineError.invalidManifest("Cannot identify \(file.lastPathComponent)")
            }
            let modified = info.st_mtimespec
            let key =
                "\(file.lastPathComponent)\0\(path)\0\(info.st_ino):\(info.st_size)"
                + ":\(modified.tv_sec):\(modified.tv_nsec)\n"
            digest.update(data: Data(key.utf8))
        }
        return hex(digest.finalize())
    }

    /// Reports only files belonging to this Qwen4 disk prompt cache format.
    func status(memoryEntries: Int = 0) -> PromptCacheStatus {
        let files = snapshots()
        return PromptCacheStatus(
            enabled: enabled, dir: directory?.path, budgetGb: budgetGB,
            usedBytes: files.reduce(0) { $0 + Int64($1.bytes) }, snapshotCount: files.count,
            memoryEntries: memoryEntries
        )
    }

    /// Preserves unrelated snapshots and checkpoint files in the same directory.
    func clear() throws -> CacheClearResponse {
        var removed = 0
        var bytes: Int64 = 0
        for file in snapshots() {
            if unlink(file.url.path) != 0 {
                if errno == ENOENT { continue }
                throw Self.ioError()
            }
            removed += 1
            bytes += Int64(file.bytes)
        }
        return CacheClearResponse(clearedBytes: bytes, removedFiles: removed)
    }

    /// Restores the longest compatible prefix. The returned token count also sets the drafter position.
    func restore(prefixOf tokens: [Int], regions: [Qwen4CacheRegion]) throws -> Int {
        guard enabled, !tokens.isEmpty, !regions.isEmpty else { return 0 }
        let candidates = snapshots().filter {
            $0.identity == identity && $0.count <= tokens.count
        }.sorted { $0.count < $1.count }
        var matches = [Snapshot]()
        var digest = SHA256()
        var offset = 0
        var prefixDigest = ""
        try tokens.withUnsafeBytes { data in
            for candidate in candidates {
                try Task.checkCancellation()
                let end = candidate.count * MemoryLayout<Int>.stride
                if offset < end {
                    digest.update(bufferPointer: UnsafeRawBufferPointer(rebasing: data[offset..<end]))
                    offset = end
                    prefixDigest = Self.hex(digest.finalize())
                }
                if prefixDigest == candidate.digest { matches.append(candidate) }
            }
        }

        for file in matches.reversed() {
            let layout = try Layout(
                regions: regions, count: file.count, identity: identity, digest: file.digest
            )
            do {
                try load(file, layout: layout)
                try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.url.path)
                return file.count
            } catch CacheError.corrupt, PromptCacheIO.IOError.corrupt, PromptCacheIO.IOError.compressionFailed {
                // Leave concurrent writers alone. A fresh prefill can replace the invalid file.
                continue
            } catch is POSIXError, PromptCacheIO.IOError.posix {
                // A different process can evict a file after enumeration.
                continue
            }
        }
        return 0
    }

    /// Streams the active GDN bank, convolution tails, QSA prefixes and attached drafter state.
    func store(tokens: [Int], regions: [Qwen4CacheRegion]) throws {
        guard let directory, !tokens.isEmpty, !regions.isEmpty else { return }
        try Task.checkCancellation()
        let digest = tokens.withUnsafeBytes { data in
            var hash = SHA256()
            hash.update(bufferPointer: data)
            return Self.hex(hash.finalize())
        }
        let layout = try Layout(regions: regions, count: tokens.count, identity: identity, digest: digest)
        let useLZ4 = layout.rawPayloadBytes >= lz4Threshold
        if !useLZ4, layout.rawFileBytes > budget { return }
        let name = "\(Self.prefix)-\(identity)-\(tokens.count)-\(digest).safetensors"
        let destination = directory.appending(path: name)
        let temporary = directory.appending(path: ".anvil_qwen4_\(UUID().uuidString).incomplete")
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
            var checksum = SHA256()
            try layout.stream { chunk in
                let data = UnsafeRawBufferPointer(chunk)
                checksum.update(bufferPointer: data)
                try writer.write(data)
            }
            try checksum.finalize().withUnsafeBytes { try writer.write($0) }
            try writer.finish()
            finalBytes = layout.rawFileBytes
        }
        guard finalBytes <= budget else { return }
        try Task.checkCancellation()
        guard rename(temporary.path, destination.path) == 0 else { throw Self.ioError() }

        var remaining = budget - finalBytes
        for file in snapshots().sorted(by: { $0.modified > $1.modified }) where file.url.lastPathComponent != name {
            if file.bytes <= remaining {
                remaining -= file.bytes
            } else if unlink(file.url.path) != 0, errno != ENOENT {
                throw Self.ioError()
            }
        }
    }

    private enum CacheError: Error { case corrupt }

    private struct Snapshot {
        let url: URL
        let identity: String
        let count: Int
        let digest: String
        let bytes: Int
        let modified: Date
    }

    private func snapshots() -> [Snapshot] {
        let keys: Set<URLResourceKey> = [
            .fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey, .contentModificationDateKey,
        ]
        guard let directory,
            let files = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: Array(keys))
        else { return [] }
        return files.compactMap { file in
            guard file.pathExtension == "safetensors" else { return nil }
            let fields = file.deletingPathExtension().lastPathComponent.split(
                separator: "-", omittingEmptySubsequences: false)
            guard fields.count == 4, fields[0] == Self.prefix,
                fields[1].count == 64, fields[1].allSatisfy(\.isHexDigit),
                let count = Int(fields[2]), (1...262_144).contains(count),
                fields[3].count == 64, fields[3].allSatisfy(\.isHexDigit),
                let metadata = try? file.resourceValues(forKeys: keys),
                metadata.isRegularFile == true, metadata.isSymbolicLink != true, let bytes = metadata.fileSize
            else { return nil }
            return Snapshot(
                url: file, identity: String(fields[1]), count: count, digest: String(fields[3]),
                bytes: bytes, modified: metadata.contentModificationDate ?? .distantPast
            )
        }
    }

    /// Derives the expected header and each address from live buffers, independent of untrusted file dimensions.
    private struct Layout {
        private struct Plane {
            let region: Qwen4CacheRegion
            let stride: Int
            let span: Int
        }

        private let planes: [Plane]
        private let identity: String
        private let count: Int
        private let digest: String
        let rawHeader: Data
        let rawPayloadBytes: Int
        let rawFileBytes: Int
        let layoutDigest: String

        init(regions: [Qwen4CacheRegion], count: Int, identity: String, digest: String) throws {
            self.identity = identity
            self.count = count
            self.digest = digest
            var planes = [Plane]()
            var entries: [String: Any] = [
                "__metadata__": [
                    "format": Qwen4PromptCache.prefix, "identity": identity, "count": String(count), "digest": digest,
                ]
            ]
            var offset = 0
            var schemaHash = SHA256()
            for region in regions {
                let length = region.buffer.byteLength
                guard region.heads > 0, region.capacity > 0, region.tokensPerRow > 0, region.delay >= 0,
                    length.isMultiple(of: region.heads), (length / region.heads).isMultiple(of: region.capacity),
                    !region.name.isEmpty, region.name != "sha256", region.name != "lz4_stream",
                    entries[region.name] == nil
                else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 snapshot region") }

                let stride = length / region.heads
                let rowBytes = stride / region.capacity
                let live = max(0, count - region.delay) / region.tokensPerRow
                guard region.ring || live <= region.capacity else {
                    throw AnvilEngineError.contextExceeded(promptTokens: live, contextLimit: region.capacity)
                }
                let rows = min(live, region.capacity)
                let span = rows * rowBytes
                let size = span * region.heads
                guard size <= Int.max - offset else { throw CacheError.corrupt }
                entries[region.name] = [
                    "dtype": "U8", "shape": [region.heads, rows, rowBytes], "data_offsets": [offset, offset + size],
                ]
                schemaHash.update(data: Data("\(region.name):\(region.heads):\(rows):\(rowBytes)\n".utf8))
                offset += size
                planes.append(Plane(region: region, stride: stride, span: span))
            }
            let checksum = SHA256.Digest.byteCount
            guard offset <= Int.max - checksum else { throw CacheError.corrupt }
            entries["sha256"] = ["dtype": "U8", "shape": [checksum], "data_offsets": [offset, offset + checksum]]
            rawHeader = try PromptCacheIO.makeAlignedHeader(entries)
            guard rawHeader.count <= Int.max - checksum - offset else { throw CacheError.corrupt }
            rawPayloadBytes = offset
            rawFileBytes = rawHeader.count + offset + checksum
            layoutDigest = Qwen4PromptCache.hex(schemaHash.finalize())
            self.planes = planes
        }

        func lz4Header(compressedBytes: Int, minTotalBytes: Int = PromptCacheIO.pageSize) throws -> Data {
            try PromptCacheIO.makeAlignedHeader(
                metadata: [
                    "format": Qwen4PromptCache.prefix,
                    "identity": identity,
                    "count": String(count),
                    "digest": digest,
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
            for plane in planes {
                for head in 0..<plane.region.heads {
                    let base = plane.region.buffer.pointer + head * plane.stride
                    var offset = 0
                    while offset < plane.span {
                        try Task.checkCancellation()
                        let size = min(plane.span - offset, PromptCacheIO.chunkSize)
                        try operation(UnsafeMutableRawBufferPointer(start: base + offset, count: size))
                        offset += size
                    }
                }
            }
        }

        /// Discards a partial restore before trying a shorter snapshot or prefilling from zero.
        func discard() {
            for plane in planes {
                for head in 0..<plane.region.heads {
                    memset(plane.region.buffer.pointer + head * plane.stride, 0, plane.span)
                }
            }
        }
    }

    private func load(_ file: Snapshot, layout: Layout) throws {
        let fd = open(file.url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw Self.ioError() }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == file.bytes else {
            throw CacheError.corrupt
        }
        _ = fcntl(fd, F_NOCACHE, 1)
        let reader = try PromptCacheIO.DirectReader(fd: fd)
        let (json, headerBytes, rawHeader) = try PromptCacheIO.readHeader(from: reader)
        let meta = json["__metadata__"] as? [String: String]
        let compression = meta?["compression"]

        if compression == "lz4" {
            guard meta?["format"] == Self.prefix,
                meta?["identity"] == identity,
                meta?["count"] == String(file.count),
                meta?["digest"] == file.digest,
                meta?["layout_sha256"] == layout.layoutDigest,
                meta?["raw_bytes"] == String(layout.rawPayloadBytes),
                let streamEntry = json["lz4_stream"] as? [String: Any],
                let offsets = streamEntry["data_offsets"] as? [Int],
                offsets.count == 2, offsets[0] == 0, offsets[1] >= 0,
                file.bytes == headerBytes + offsets[1] + SHA256.Digest.byteCount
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

        // Uncompressed raw snapshot (also accepts legacy 8-byte-padded headers if exact byte layout matches).
        guard compression == nil || compression == "none",
            file.bytes == headerBytes + layout.rawPayloadBytes + SHA256.Digest.byteCount
        else { throw CacheError.corrupt }
        if rawHeader != layout.rawHeader {
            guard meta?["format"] == Self.prefix,
                meta?["identity"] == identity,
                meta?["count"] == String(file.count),
                meta?["digest"] == file.digest
            else { throw CacheError.corrupt }
            // Verify JSON structure matches our trusted raw header before streaming into live buffers.
            let expectedJSON = try JSONSerialization.jsonObject(with: layout.rawHeader.dropFirst(8)) as? NSDictionary
            guard let expectedJSON, expectedJSON.isEqual(json as NSDictionary) else { throw CacheError.corrupt }
        }
        do {
            var hash = SHA256()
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

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
