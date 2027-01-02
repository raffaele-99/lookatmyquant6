import AnvilCore
import CAnvilGlimmer
import CAnvilMetalCore
import Foundation

/// Owns the Metal command queue, resident allocations and compiled pipelines for one backend.
///
/// Keep this runtime and its buffers on the same executor.
public final class MetalRuntime {
    /// The native command context. The runtime owns its lifetime.
    public let context: OpaquePointer

    /// The decoder shares this runtime's context when a Glimmer model is active.
    let glimmerEngine: OpaquePointer?

    /// Optional custom teardown for engine-owned contexts (e.g., Qwen4, Mistral 5).
    private let customDestroy: (() -> Void)?

    /// The display name of the selected Metal device.
    public let deviceName: String

    /// Indicates whether the device and command queue support Metal 4.
    public var supportsMetal4: Bool { lamq_metal_supports_metal4(context) != 0 }

    private var peakBytes: Int64 = 0

    private static let libraries = [
        ("common", "lamq_common_kernels.metal"),
        ("glimmer", "glimmer_kernels.metal"),
        ("cert_head", "lamq_cert_head_kernels.metal"),
        ("stq", "lamq_stq_kernels.metal"),
        ("dflash2", "lamq_dflash2_kernels.metal"),
        ("glimmer_prefill", "glimmer_prefill_int8.metal"),
    ]

    /// Creates a standalone runtime. Supply an archive path to persist compiled pipelines across launches.
    public convenience init(archivePath: String? = nil) throws {
        guard let context = lamq_metal_create(archivePath) else {
            throw AnvilEngineError.metalInitializationFailed("Cannot create a Metal command queue")
        }
        try self.init(context: context, glimmerEngine: nil)
    }

    /// Creates a single native context for Glimmer prefill, decode and speculative verification.
    convenience init(glimmerArchivePath: String?) throws {
        let common = try Self.shaderSource("lamq_common_kernels.metal")
        let glimmer = try Self.shaderSource("glimmer_kernels.metal")
        var error = [CChar](repeating: 0, count: 8192)
        let capacity = error.count
        guard let engine = glimmer_engine_create(glimmerArchivePath, common, glimmer, &error, capacity) else {
            throw AnvilEngineError.metalInitializationFailed(Self.string(from: error))
        }
        guard let context = glimmer_engine_metal_ctx(engine) else {
            glimmer_engine_destroy(engine)
            throw AnvilEngineError.metalInitializationFailed("Missing Glimmer command context")
        }
        try self.init(context: context, glimmerEngine: engine)
    }

    /// Wraps an already-initialised native engine context without compiling Glimmer libraries.
    init(adoptedContext context: OpaquePointer, destroy: @escaping () -> Void) throws {
        self.context = context
        self.glimmerEngine = nil
        self.customDestroy = destroy
        var name = [CChar](repeating: 0, count: 256)
        let nameCapacity = name.count
        anvil_metal_device_name(context, &name, nameCapacity)
        deviceName = Self.string(from: name)
        guard supportsMetal4 else {
            destroy()
            throw AnvilEngineError.metalInitializationFailed(
                "This backend requires a Metal 4 device and macOS 26 or later")
        }
    }

    private init(context: OpaquePointer, glimmerEngine: OpaquePointer?) throws {
        self.context = context
        self.glimmerEngine = glimmerEngine
        self.customDestroy = nil
        var name = [CChar](repeating: 0, count: 256)
        let nameCapacity = name.count
        anvil_metal_device_name(context, &name, nameCapacity)
        deviceName = Self.string(from: name)

        guard supportsMetal4 else {
            throw AnvilEngineError.metalInitializationFailed(
                "This backend requires a Metal 4 device and macOS 26 or later")
        }
        for (tag, filename) in Self.libraries {
            // The Glimmer constructor already compiled the two libraries needed to initialise its decoder.
            if glimmerEngine != nil && (tag == "common" || tag == "glimmer") { continue }
            try compile(tag: tag, filename: filename)
        }
        guard lamq_metal_save_archive(context) == 0 else {
            throw AnvilEngineError.shaderCompilationFailed("Cannot save the Metal binary archive")
        }
    }

    deinit {
        if let customDestroy {
            customDestroy()
        } else if let glimmerEngine {
            glimmer_engine_destroy(glimmerEngine)
        } else {
            lamq_metal_destroy(context)
        }
    }

    /// Allocates a zero-filled, page-aligned shared buffer.
    public func allocate(byteCount: Int, dynamic: Bool = true) throws -> ManagedMetalBuffer {
        try ManagedMetalBuffer(runtime: self, byteCount: byteCount, dynamic: dynamic)
    }

    /// Returns the device allocation, observed peak, scratch capacity and recommended working set.
    public func memoryStatus() -> MemoryStatus {
        let active = Int64(clamping: anvil_metal_current_allocated_bytes(context))
        peakBytes = max(peakBytes, active)
        return MemoryStatus(
            activeBytes: active,
            peakBytes: peakBytes,
            cacheBytes: Int64(clamping: lamq_metal_scratch_bytes(context)),
            systemTotalBytes: Int64(clamping: ProcessInfo.processInfo.physicalMemory),
            recommendedWorkingSetBytes: Int64(clamping: anvil_metal_recommended_working_set_bytes(context))
        )
    }

    private func compile(tag: String, filename: String) throws {
        let source = try Self.shaderSource(filename)
        var error = [CChar](repeating: 0, count: 8192)
        let capacity = error.count
        let result: Int32
        if tag == "glimmer_prefill" {
            result = glimmer_prefill_compile_source(context, tag, source, &error, capacity)
        } else if let glimmerEngine {
            result = glimmer_engine_compile_extra(glimmerEngine, tag, source, &error, capacity)
        } else {
            result = lamq_metal_compile_source(context, tag, source, &error, capacity)
        }
        guard result == 0 else {
            throw AnvilEngineError.shaderCompilationFailed("\(filename) (\(result)) \(Self.string(from: error))")
        }
    }

    private static func string(from chars: [CChar]) -> String {
        String(decoding: chars.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    /// Resolves the C target resources in an app bundle, symlinked CLI binary, SwiftPM executable, or source checkout.
    static func shaderSource(_ filename: String) throws -> String {
        let target: String
        if filename.hasPrefix("glimmer_") {
            target = "CAnvilGlimmer"
        } else if filename.hasPrefix("qwen4_") {
            target = "CAnvilQwen4"
        } else if filename.hasPrefix("mistral5_") {
            target = "CAnvilMistral5"
        } else {
            target = "CAnvilMetalCore"
        }

        var roots: [URL] = [
            Bundle.main.resourceURL,
            Bundle.main.bundleURL,
            Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent(),
            Bundle.main.executableURL?.deletingLastPathComponent(),
            Bundle(for: MetalRuntime.self).resourceURL,
        ].compactMap { $0 }

        // Resolve argv[0] for standalone or symlinked CLI binaries (e.g. /usr/local/bin/anvil -> Anvil.app/Contents/MacOS/anvil).
        if let argv0 = CommandLine.arguments.first, !argv0.isEmpty {
            let execDir = URL(fileURLWithPath: argv0).resolvingSymlinksInPath().deletingLastPathComponent()
            roots.append(execDir)
        }

        var directories: [URL] = []
        for root in roots {
            let bundle = root.appending(path: "Anvil_\(target).bundle")
            directories.append(bundle.appending(path: "Contents/Resources/Shaders"))
            directories.append(bundle.appending(path: "Shaders"))
            directories.append(root.appending(path: "Shaders"))
            // Contents/MacOS/anvil -> Contents/Resources/Shaders
            directories.append(root.deletingLastPathComponent().appending(path: "Resources/Shaders"))
            // dist/anvil -> dist/Anvil.app/Contents/Resources/Shaders
            directories.append(root.appending(path: "Anvil.app/Contents/Resources/Shaders"))
        }
        let sources = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        directories.append(sources.appending(path: "\(target)/Shaders"))

        for directory in directories {
            let url = directory.appending(path: filename)
            if FileManager.default.isReadableFile(atPath: url.path) {
                return try String(contentsOf: url, encoding: .utf8)
            }
        }
        throw AnvilEngineError.shaderCompilationFailed("Missing shader resource \(filename) in \(target)")
    }
}

/// A shared Metal allocation that retains its runtime until the buffer leaves scope.
public final class ManagedMetalBuffer {
    private let runtime: MetalRuntime
    private let handle: UnsafeMutableRawPointer

    /// The logical byte range, excluding any trailing allocation padding.
    public let view: LamqPtrView

    /// The borrowed Objective-C Metal buffer for native activation and cache descriptors.
    public let rawMTLBuffer: UnsafeMutableRawPointer

    /// The shared CPU address. Synchronise GPU work before accessing this memory.
    public let pointer: UnsafeMutableRawPointer

    /// The size of the requested allocation in bytes.
    public var byteLength: Int { Int(view.nbytes) }

    fileprivate init(runtime: MetalRuntime, byteCount: Int, dynamic: Bool) throws {
        guard byteCount > 0 else {
            throw AnvilEngineError.metalInitializationFailed("A buffer must contain at least one byte")
        }
        var view = LamqPtrView()
        guard let handle = anvil_metal_alloc_shared(runtime.context, byteCount, dynamic ? 1 : 0, &view) else {
            throw AnvilEngineError.metalInitializationFailed("Cannot allocate \(byteCount) bytes of unified memory")
        }
        guard let raw = anvil_metal_raw_buffer(handle),
            let pointer = UnsafeMutableRawPointer(bitPattern: UInt(view.ptr))
        else {
            anvil_metal_free_buffer(runtime.context, handle)
            throw AnvilEngineError.metalInitializationFailed("Missing shared buffer address")
        }
        self.runtime = runtime
        self.handle = handle
        self.view = view
        self.rawMTLBuffer = raw
        self.pointer = pointer
    }

    deinit {
        anvil_metal_free_buffer(runtime.context, handle)
    }
}
