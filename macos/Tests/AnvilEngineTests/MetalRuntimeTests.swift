import CAnvilGlimmer
import CAnvilMetalCore
import Foundation
import Testing

@testable import AnvilEngine

@Suite(.serialized)
struct MetalRuntimeTests {
    @Test
    func shaderLibrariesAndArchive() throws {
        let archive = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).metallib")
        defer { try? FileManager.default.removeItem(at: archive) }
        let runtime = try MetalRuntime(archivePath: archive.path)

        #expect(runtime.supportsMetal4)
        #expect(!runtime.deviceName.isEmpty)
        for name in [
            "lamq_rmsnorm_bf16",
            "lamq_cert_prep_bf16_x",
            "lamq_df2_gather_taps_bf16",
            "lamq_stq_fwht128_pre_bf16_to_f32",
            "glimmer_centered_rmsnorm_bf16",
            "glimmer_prefill_select",
        ] {
            #expect(lamq_metal_has_kernel(runtime.context, name) == 1, "Missing kernel \(name)")
        }
        let size = try #require(archive.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        #expect(size > 0)

        let status = runtime.memoryStatus()
        #expect(status.activeBytes > 0)
        #expect(status.peakBytes >= status.activeBytes)
        #expect(status.recommendedWorkingSetBytes > 0)
        #expect(status.systemTotalBytes > 0)
    }

    @Test
    func sharedBufferViews() throws {
        let runtime = try MetalRuntime(glimmerArchivePath: nil)
        let engine = try #require(runtime.glimmerEngine)
        #expect(glimmer_engine_metal_ctx(engine) == runtime.context)
        #expect(glimmer_engine_has_kernel(engine, "glimmer_prefill_select") == 1)
        #expect(throws: AnvilEngineError.self) { try runtime.allocate(byteCount: 0) }
        for dynamic in [true, false] {
            let bytes = 19_123
            let buffer = try runtime.allocate(byteCount: bytes, dynamic: dynamic)
            #expect(buffer.byteLength == bytes)
            #expect(buffer.view.nbytes == UInt64(bytes))
            #expect(buffer.view.ptr == UInt64(UInt(bitPattern: buffer.pointer)))
            #expect(buffer.pointer.load(fromByteOffset: bytes - 1, as: UInt8.self) == 0)
            buffer.pointer.storeBytes(of: UInt32(0x1234_5678), as: UInt32.self)
            #expect(buffer.pointer.load(as: UInt32.self) == 0x1234_5678)
        }
    }

    @Test
    func anePrefillEligibility() throws {
        let runtime = try MetalRuntime()
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        for (mode, rows, hasSTQ) in [("off", 2048, true), ("auto", 384, true), ("on", 512, false)] {
            let ane = GlimmerANE(runtime: runtime, mode: mode, cacheDirectory: directory)
            try ane.prepare(rows: rows, hasSTQ: hasSTQ)
            #expect(ane.dispatchCount == nil)
            #expect(!FileManager.default.fileExists(atPath: directory.path))
            ane.detach()
        }
        let invalid = GlimmerANE(runtime: runtime, mode: "invalid", cacheDirectory: nil)
        #expect(throws: AnvilEngineError.self) { try invalid.prepare(rows: 512, hasSTQ: true) }
    }
}
