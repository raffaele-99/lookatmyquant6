import AnvilCore
import Foundation
import Testing

@testable import AnvilEngine

@Suite
struct GlimmerPromptCacheTests {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    }

    @Test
    func disabledByDefault() throws {
        let cache = try GlimmerPromptCache(config: AnvilConfiguration(), fingerprint: "test")
        #expect(!cache.enabled)
        #expect(cache.status().dir == nil)
        #expect(try cache.restore(prefixOf: [1], regions: []) == 0)
        #expect(try cache.clear().removedFiles == 0)
    }

    @Test
    func longestPrefixRestoresWrappedHeadsAndGlobalRows() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let config = AnvilConfiguration(promptCacheDir: root.path)
        let cache = try GlimmerPromptCache(config: config, fingerprint: "test")
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: 32, alignment: 16)
        defer { buffer.deallocate() }
        let regions = [
            GlimmerCacheRegion(
                name: "swa.0.k", pointer: buffer.baseAddress!, heads: 2, capacity: 2, bytesPerRow: 2, ring: true
            ),
            GlimmerCacheRegion(
                name: "global.3.v", pointer: buffer.baseAddress! + 8, heads: 2, capacity: 6, bytesPerRow: 2, ring: false
            ),
        ]
        for i in buffer.indices { buffer[i] = UInt8(i + 1) }
        try cache.store(tokens: [7, 8], regions: regions)
        try cache.store(tokens: [7, 8, 9], regions: regions)
        let status = cache.status()
        #expect(status.enabled)
        #expect(status.snapshotCount == 2)
        #expect(status.usedBytes > 0)
        #expect(status.memoryEntries == 0)

        let reopened = try GlimmerPromptCache(config: config, fingerprint: "test")
        let other = try GlimmerPromptCache(config: config, fingerprint: "other")
        #expect(try other.restore(prefixOf: [7, 8, 9], regions: regions) == 0)
        #expect(try reopened.restore(prefixOf: [7, 3], regions: regions) == 0)
        buffer.initializeMemory(as: UInt8.self, repeating: 0)
        #expect(try reopened.restore(prefixOf: [7, 8, 9, 10], regions: regions) == 3)
        #expect(Array(buffer[0..<14]) == Array(UInt8(1)...14))
        #expect(Array(buffer[14..<20]) == Array(repeating: 0, count: 6))
        #expect(Array(buffer[20..<26]) == Array(UInt8(21)...26))
        #expect(Array(buffer[26..<32]) == Array(repeating: 0, count: 6))
        #expect(try reopened.restore(prefixOf: [7, 8], regions: regions) == 2)
        #expect(try reopened.restore(prefixOf: [7, 8, 100], regions: regions) == 2)
        #expect(throws: AnvilEngineError.self) {
            try cache.store(tokens: Array(1...7), regions: regions)
        }

        let unrelated = root.appending(path: "model.safetensors")
        try Data([1]).write(to: unrelated)
        let cleared = try cache.clear()
        #expect(cleared.removedFiles == 2)
        #expect(cleared.clearedBytes == status.usedBytes)
        #expect(cache.status().snapshotCount == 0)
        #expect(FileManager.default.fileExists(atPath: unrelated.path))
    }

    @Test
    func corruptSnapshotFallsBackToSmallerPrefix() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = try GlimmerPromptCache(config: AnvilConfiguration(promptCacheDir: root.path), fingerprint: "test")
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: 64, alignment: 16)
        defer { buffer.deallocate() }
        let region = GlimmerCacheRegion(
            name: "global.3.k", pointer: buffer.baseAddress!, heads: 1, capacity: 16, bytesPerRow: 4, ring: false
        )
        buffer.initializeMemory(as: UInt8.self, repeating: 1)
        try cache.store(tokens: [1, 2], regions: [region])
        let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        let snapshot = try #require(files.first)
        var bytes = try Data(contentsOf: snapshot)
        let headerLength = bytes.withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
        let header = try JSONSerialization.jsonObject(with: bytes[8..<(8 + headerLength)]) as? [String: Any]
        #expect(header?["global.3.k"] != nil)
        bytes[8 + headerLength] ^= 0xFF
        try bytes.write(to: snapshot)

        buffer.initializeMemory(as: UInt8.self, repeating: 42)
        try cache.store(tokens: [1], regions: [region])
        buffer.initializeMemory(as: UInt8.self, repeating: 0)
        #expect(try cache.restore(prefixOf: [1, 2], regions: [region]) == 1)
        #expect(Array(buffer.prefix(4)) == [42, 42, 42, 42])
        #expect(cache.status().snapshotCount == 1)
    }

    @Test
    func diskBudgetEvictsOldSnapshotsAndSkipsOversizeEntries() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: 64, alignment: 16)
        defer { buffer.deallocate() }
        buffer.initializeMemory(as: UInt8.self, repeating: 0)
        let region = GlimmerCacheRegion(
            name: "global.3.k", pointer: buffer.baseAddress!, heads: 1, capacity: 16, bytesPerRow: 4, ring: false
        )
        var config = AnvilConfiguration(promptCacheDir: root.path)
        let cache = try GlimmerPromptCache(config: config, fingerprint: "test")
        try cache.store(tokens: [1], regions: [region])
        config.promptCacheGb = Double(cache.status().usedBytes) / 1_073_741_824
        let limited = try GlimmerPromptCache(config: config, fingerprint: "test")
        try limited.store(tokens: [2], regions: [region])
        try limited.store(tokens: Array(1...16), regions: [region])
        #expect(limited.status().snapshotCount == 1)
        #expect(try limited.restore(prefixOf: [1], regions: [region]) == 0)
        #expect(try limited.restore(prefixOf: [2], regions: [region]) == 1)
    }
}
