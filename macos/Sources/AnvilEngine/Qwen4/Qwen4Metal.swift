import AnvilCore
import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Owns the native decoder through the runtime retained by every mapped file and allocation.
struct Qwen4Metal {
    let engine: OpaquePointer
    let runtime: MetalRuntime

    /// Creates the shared context and compiles the core decoder pipelines.
    init(archivePath: String?) throws {
        let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
        let kernels = try MetalRuntime.shaderSource("qwen4_kernels.metal")
        var message = [CChar](repeating: 0, count: 8192)
        let count = message.count
        guard let decoder = q4_engine_create(archivePath, common, kernels, &message, count) else {
            throw AnvilEngineError.metalInitializationFailed(Self.diagnostic(message))
        }
        guard let context = q4_engine_metal_ctx(decoder) else {
            q4_engine_destroy(decoder)
            throw AnvilEngineError.metalInitializationFailed("Missing Qwen4 command context")
        }
        engine = decoder
        let adopted = try MetalRuntime(adoptedContext: context) { q4_engine_destroy(decoder) }
        let prefill = try MetalRuntime.shaderSource("qwen4_prefill.metal")
        try Self.compile(engine: decoder, tag: "qwen4_prefill", source: prefill)
        runtime = adopted
    }

    static func archivePath(hfHome: String?) throws -> String {
        let root: URL
        if let hfHome {
            root = URL(filePath: AnvilPaths.expandPath(hfHome)).appending(path: "anvil/metal")
        } else {
            root = URL.cachesDirectory.appending(path: "com.anvil.app/metal")
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root.appending(path: "qwen4.metallib").path
    }

    static func compile(engine: OpaquePointer, tag: String, source: String) throws {
        var message = [CChar](repeating: 0, count: 8192)
        let count = message.count
        let code = q4_engine_compile_extra(engine, tag, source, &message, count)
        guard code == 0 else {
            throw AnvilEngineError.shaderCompilationFailed("\(tag) (\(code)) \(diagnostic(message))")
        }
    }

    private static func diagnostic(_ message: [CChar]) -> String {
        String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}
