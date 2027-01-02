import AnvilCore
import CryptoKit
import Darwin
import Foundation

/// Streams GDP state and the occupied KV prefixes to an explicitly configured directory.
///
/// A snapshot for N processed rows also identifies token N. The MTP cache already embeds that token.
/// The next target step scores it, so restoration never requires saving vocabulary logits.
/// All `F_NOCACHE` I/O uses 16 KiB-aligned headers and 4 MiB page-aligned staging buffers,
/// with automatic streaming `COMPRESSION_LZ4` for payloads at or above 64 KiB.
struct Mistral5PromptCache {
    typealias Segment = Mistral5KVCache.Segment
    private static let prefix = "anvil_mistral5_v1"
    private let directory: URL?
    private let model: String
    private let budget: Int
    private let budgetGB: Double
    private let lz4Threshold: Int
    var enabled: Bool { directory != nil && budget > 0 }

    init(
        config: AnvilConfiguration, roots: [URL], kvMode: String,
        lz4Threshold: Int = PromptCacheIO.lz4Threshold
    ) throws {
        let bytes = config.promptCacheGb * 1_073_741_824
        guard bytes.isFinite, bytes >= 0, bytes < Double(Int.max) else {
            throw AnvilEngineError.invalidManifest("Invalid disk prompt cache budget")
        }
        budget = Int(bytes)
        budgetGB = config.promptCacheGb
        self.lz4Threshold = lz4Threshold
        guard let path = config.promptCacheDir?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty else {
            directory = nil
            model = ""
            return
        }
        let root = URL(fileURLWithPath: AnvilPaths.expandPath(path), isDirectory: true)
        if let volume = VolumeInspector.externalVolumeRoot(for: root.path),
            !VolumeInspector.isMountPointMounted(volume.mountRoot)
        {
            throw AnvilEngineError.internalError("Mount the disk prompt cache volume before use.")
        }
        if budget > 0 {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        }
        directory = root
        var hash = SHA256()
        hash.update(data: Data(kvMode.utf8))
        for source in roots {
            let names = try FileManager.default.contentsOfDirectory(atPath: source.path).sorted()
            for name in names + ["embed_bf16/embed.bin"] {
                let file = source.appending(path: name)
                guard ["json", "bin", "pt", "safetensors"].contains(file.pathExtension) else { continue }
                var info = stat()
                guard stat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { continue }
                let time = info.st_mtimespec
                let identity = "\(file.resolvingSymlinksInPath().path)|\(info.st_size)|\(time.tv_sec)|\(time.tv_nsec)"
                hash.update(data: Data(identity.utf8))
            }
        }
        model = Self.hex(hash.finalize())
    }

    /// Reports only this backend's snapshots, across all checkpoint fingerprints.
    func status(memoryEntries: Int = 0) -> PromptCacheStatus {
        let files = snapshots()
        return PromptCacheStatus(
            enabled: enabled, dir: directory?.path, budgetGb: budgetGB,
            usedBytes: files.reduce(0) { $0 + Int64($1.size) }, snapshotCount: files.count,
            memoryEntries: memoryEntries
        )
    }

    /// Leaves unrelated cache files, symlinks and checkpoints untouched.
    func clear() throws -> CacheClearResponse {
        var count = 0
        var total: Int64 = 0
        for file in snapshots() {
            if unlink(file.url.path) == 0 {
                count += 1
                total += Int64(file.size)
            } else if errno != ENOENT {
                throw Self.ioError()
            }
        }
        return CacheClearResponse(clearedBytes: total, removedFiles: count)
    }

    private struct Snapshot {
        let url: URL
        let model: String
        let count: Int
        let digest: String
        let size: Int
        let modified: Date
    }

    private func snapshots() -> [Snapshot] {
        let keys: Set<URLResourceKey> = [
            .isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey, .contentModificationDateKey,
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
                let count = Int(parts[2]), (1...Mistral5Config.contextLimit).contains(count),
                parts[3].count == 64, parts[3].allSatisfy(\.isHexDigit),
                let values = try? url.resourceValues(forKeys: keys), values.isRegularFile == true,
                values.isSymbolicLink == false, let size = values.fileSize
            else { return nil }
            return Snapshot(
                url: url, model: String(parts[1]), count: count, digest: String(parts[3]),
                size: size, modified: values.contentModificationDate ?? .distantPast
            )
        }
    }

    /// Restores the longest matching prompt prefix, validating all lengths before touching live state.
    func restore(prompt: [Int], segments: (Int) throws -> [Segment]) throws -> Int {
        guard enabled, prompt.count > 1 else { return 0 }
        let candidates = snapshots().filter { $0.model == model && $0.count < prompt.count && $0.size <= budget }
        var matches: [Int: String] = [:]
        for file in candidates.sorted(by: { $0.count > $1.count }) {
            try Task.checkCancellation()
            let digest = matches[file.count] ?? Self.digest(prompt, rows: file.count)
            matches[file.count] = digest
            guard digest == file.digest else { continue }
            let layout = try Layout(segments: segments(file.count), model: model, digest: digest)
            let fd = open(file.url.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            guard fd >= 0 else { continue }
            defer { close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == file.size else { continue }
            _ = fcntl(fd, F_NOCACHE, 1)
            do {
                let reader = try PromptCacheIO.DirectReader(fd: fd)
                let (json, headerBytes, rawHeader) = try PromptCacheIO.readHeader(from: reader)
                let meta = json["__metadata__"] as? [String: String]
                let compression = meta?["compression"]
                if compression == "lz4" {
                    guard meta?["format"] == Self.prefix,
                        meta?["model"] == model,
                        meta?["tokens"] == digest,
                        meta?["layout_sha256"] == layout.layoutDigest,
                        meta?["raw_bytes"] == String(layout.rawPayloadBytes),
                        let streamEntry = json["lz4_stream"] as? [String: Any],
                        let offsets = streamEntry["data_offsets"] as? [Int],
                        offsets.count == 2, offsets[0] == 0, offsets[1] >= 0,
                        file.size == headerBytes + offsets[1] + SHA256.Digest.byteCount
                    else { continue }
                    let lz4 = try PromptCacheIO.LZ4StreamReader(reader: reader, compressedBytes: offsets[1])
                    try layout.streamRaw { try lz4.readExact(into: $0) }
                    let computed = try lz4.finish()
                    let stored = try reader.readData(count: SHA256.Digest.byteCount)
                    guard Data(computed) == stored else { throw PromptCacheIO.IOError.corrupt }
                } else {
                    guard compression == nil || compression == "none",
                        file.size == headerBytes + layout.rawPayloadBytes + SHA256.Digest.byteCount
                    else { continue }
                    if rawHeader != layout.rawHeader {
                        let expected = try JSONSerialization.jsonObject(with: layout.rawHeader.dropFirst(8)) as? NSDictionary
                        guard let expected, expected.isEqual(json as NSDictionary) else { continue }
                    }
                    let computed = try layout.stream { try reader.readExact(into: $0) }
                    let stored = try reader.readData(count: computed.count)
                    guard stored == computed else { throw PromptCacheIO.IOError.corrupt }
                }
                try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.url.path)
                return file.count
            } catch {
                // A short or corrupt read must never seed the next GDP recurrence.
                for segment in layout.segments { memset(segment.pointer, 0, segment.byteCount) }
                if error is CancellationError { throw error }
            }
        }
        return 0
    }

    /// Publishes a complete snapshot atomically and evicts the least recently used files.
    func store(prompt: [Int], segments: [Segment]) throws {
        guard enabled, let directory, prompt.count > 1 else { return }
        try Task.checkCancellation()
        let rows = prompt.count - 1
        let digest = Self.digest(prompt, rows: rows)
        let layout = try Layout(segments: segments, model: model, digest: digest)
        let useLZ4 = layout.rawPayloadBytes >= lz4Threshold
        if !useLZ4, layout.rawFileBytes > budget { return }
        let name = "\(Self.prefix)-\(model)-\(rows)-\(digest).safetensors"
        let destination = directory.appending(path: name)
        let temporary = directory.appending(path: ".\(UUID().uuidString).incomplete")
        let fd = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR)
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
            try layout.streamRaw { try lz4.update(UnsafeRawBufferPointer($0)) }
            let checksum = try lz4.finalize()
            try checksum.withUnsafeBytes { try writer.write($0) }
            try writer.finish()
            let finalHeader = try layout.lz4Header(compressedBytes: lz4.compressedBytes, minTotalBytes: reserve)
            guard finalHeader.count == reserve else { throw PromptCacheIO.IOError.corrupt }
            try writer.pwriteHeaderAtZero(finalHeader)
            finalBytes = reserve + lz4.compressedBytes + SHA256.Digest.byteCount
        } else {
            try writer.write(layout.rawHeader)
            let checksum = try layout.stream { try writer.write(UnsafeRawBufferPointer($0)) }
            try checksum.withUnsafeBytes { try writer.write($0) }
            try writer.finish()
            finalBytes = layout.rawFileBytes
        }
        guard finalBytes <= budget else { return }
        try Task.checkCancellation()
        guard rename(temporary.path, destination.path) == 0 else { throw Self.ioError() }
        let files = snapshots()
        var usage = files.reduce(0) { $0 + $1.size }
        for file in files.sorted(by: { $0.modified < $1.modified }) where usage > budget {
            guard file.url.lastPathComponent != name else { continue }
            if unlink(file.url.path) == 0 || errno == ENOENT { usage -= file.size }
        }
    }

    /// Derives offsets from trusted live views. The checksum is itself a valid safetensors entry.
    private struct Layout {
        let rawHeader: Data
        let rawPayloadBytes: Int
        let rawFileBytes: Int
        let layoutDigest: String
        let model: String
        let digest: String
        let segments: [Segment]

        init(segments: [Segment], model: String, digest: String) throws {
            self.segments = segments
            self.model = model
            self.digest = digest
            var entries: [String: Any] = [
                "__metadata__": ["format": Mistral5PromptCache.prefix, "model": model, "tokens": digest]
            ]
            var offset = 0
            var schemaHash = SHA256()
            for plane in segments {
                guard !plane.name.isEmpty, entries[plane.name] == nil, plane.name != "sha256",
                    plane.name != "lz4_stream", plane.byteCount > 0, plane.byteCount <= Int.max - offset
                else { throw AnvilEngineError.invalidManifest("Invalid Mistral 5 prompt cache plane") }
                entries[plane.name] = [
                    "dtype": "U8", "shape": [plane.byteCount], "data_offsets": [offset, offset + plane.byteCount],
                ]
                schemaHash.update(data: Data("\(plane.name):\(plane.byteCount)\n".utf8))
                offset += plane.byteCount
            }
            let checksum = SHA256.Digest.byteCount
            guard offset > 0, offset < Int.max - checksum else { throw POSIXError(.EOVERFLOW) }
            entries["sha256"] = ["dtype": "U8", "shape": [checksum], "data_offsets": [offset, offset + checksum]]
            rawHeader = try PromptCacheIO.makeAlignedHeader(entries)
            guard rawHeader.count <= Int.max - offset - checksum else { throw POSIXError(.EOVERFLOW) }
            rawPayloadBytes = offset
            rawFileBytes = rawHeader.count + offset + checksum
            layoutDigest = Mistral5PromptCache.hex(schemaHash.finalize())
        }

        func lz4Header(compressedBytes: Int, minTotalBytes: Int = PromptCacheIO.pageSize) throws -> Data {
            try PromptCacheIO.makeAlignedHeader(
                metadata: [
                    "format": Mistral5PromptCache.prefix,
                    "model": model,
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

        func streamRaw(_ operation: (UnsafeMutableRawBufferPointer) throws -> Void) throws {
            for segment in segments {
                var offset = 0
                while offset < segment.byteCount {
                    try Task.checkCancellation()
                    let length = min(PromptCacheIO.chunkSize, segment.byteCount - offset)
                    let bytes = UnsafeMutableRawBufferPointer(start: segment.pointer + offset, count: length)
                    try operation(bytes)
                    offset += length
                }
            }
        }

        func stream(_ operation: (UnsafeMutableRawBufferPointer) throws -> Void) throws -> Data {
            var hash = SHA256()
            try streamRaw { bytes in
                try operation(bytes)
                hash.update(bufferPointer: UnsafeRawBufferPointer(bytes))
            }
            return Data(hash.finalize())
        }
    }

    private static func ioError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }

    private static func digest(_ tokens: [Int], rows: Int) -> String {
        var hash = SHA256()
        tokens.withUnsafeBytes { bytes in
            hash.update(
                bufferPointer: UnsafeRawBufferPointer(rebasing: bytes.prefix((rows + 1) * MemoryLayout<Int>.stride)))
        }
        return hex(hash.finalize())
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
