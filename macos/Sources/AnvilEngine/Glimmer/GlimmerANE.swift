import CAnvilGlimmer
import CAnvilMetalCore
import Foundation
import Metal

/// Attaches native ANE callbacks only for eligible Glimmer STQ prefill batches.
///
/// The ANE uses a separate Metal queue because prefill holds the decoder's context lock during callbacks.
final class GlimmerANE {
    private let runtime: MetalRuntime
    private let mode: String
    private let cacheDirectory: URL
    private var metalContext: OpaquePointer?
    private var ane: OpaquePointer?
    private var dispatchOffset: UInt64?
    private var attached = false
    private var unavailable = false

    init(runtime: MetalRuntime, mode: String?, cacheDirectory: URL?) {
        self.runtime = runtime
        let setting = mode ?? ProcessInfo.processInfo.environment["LAMQ_GLIMMER_ANE_PREFILL"] ?? "auto"
        self.mode = setting.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.cacheDirectory = cacheDirectory ?? GlimmerCompilationCache(hfHome: nil).ane
    }

    deinit {
        detach()
        releaseResources()
    }

    private func releaseResources() {
        if let ane { glimmer_ane_destroy(ane) }
        ane = nil
        if let metalContext { lamq_metal_destroy(metalContext) }
        metalContext = nil
    }

    /// Counts successful request dispatches. Excludes the attention warm-up.
    var dispatchCount: Int? {
        guard let ane, let dispatchOffset else { return nil }
        var stats = GlimmerAneStats()
        guard glimmer_ane_get_stats(ane, &stats) == 0 else { return nil }
        return Int(clamping: stats.dispatches_served - dispatchOffset)
    }

    /// The split FFN requires three separate STQ projections.
    static func hasSTQ(_ layers: [GlimmerPrefillLayerDesc]) -> Bool {
        layers.contains { layer in
            layer.mlp_count == 3 && layer.proj.5.cfg.kind >= 32
                && layer.proj.6.cfg.kind >= 32 && layer.proj.7.cfg.kind >= 32
        }
    }

    /// Loads both MIL programs before the first request. The native constructor loads only the FFN.
    func warmUp(layers: [GlimmerPrefillLayerDesc], maxRows: Int) throws {
        guard maxRows >= 64, let ane = try load(rows: maxRows, hasSTQ: Self.hasSTQ(layers)) else { return }
        do {
            try warmAttention(ane, layers: layers)
            glimmer_ane_suspend_residency(ane)
        } catch {
            if mode == "on" { throw error }
            releaseResources()
            unavailable = true
        }
    }

    /// Loads the shared Q, gate and output program with one zero row and real projection descriptors.
    private func warmAttention(_ ane: OpaquePointer, layers: [GlimmerPrefillLayerDesc]) throws {
        let projections: [GlimmerProjection]
        if let layer = layers.first(where: { $0.proj.4.cfg.kind >= 32 }) {
            projections = [layer.proj.4]
        } else if let layer = layers.first(where: { $0.proj.0.cfg.kind >= 32 && $0.proj.3.cfg.kind >= 32 }) {
            projections = [layer.proj.0, layer.proj.3]
        } else {
            return
        }
        let weights = projections.map { p in
            GlimmerAneStqProj(
                rate: p.cfg.kind, k: p.cfg.k, n: p.cfg.n, din: p.cfg.din, dout: p.cfg.dout,
                suh_is_f32: p.cfg.suh_is_f32, svh_is_f32: p.cfg.svh_is_f32, file_mask: p.cfg.file_mask,
                trellis: p.weights, suh: p.first, svh: p.second
            )
        }
        let input = try runtime.allocate(byteCount: Int(weights[0].k) * 2)
        let outputs = try weights.map { try runtime.allocate(byteCount: Int($0.n) * 2) }
        let status = withExtendedLifetime((input, outputs)) {
            let x = GlimmerAneActivation(view: input.view, metal: input.rawMTLBuffer)
            let y = outputs.map { GlimmerAneActivation(view: $0.view, metal: $0.rawMTLBuffer) }
            if weights.count == 1 {
                return glimmer_ane_linear_stq(ane, weights, x, y[0], 1, 0, 0)
            }
            return glimmer_ane_attn_qg_stq(ane, weights, x, y[0], y[1], 1, 0, 0, nil, nil)
        }
        try checkGlimmer(status, "ANE attention warm-up")
        // GPU replay can succeed after the native service retires the ANE program.
        var stats = GlimmerAneStats()
        try checkGlimmer(glimmer_ane_get_stats(ane, &stats), "ANE attention warm-up counters")
        guard stats.retired == 0 else {
            let reason = withUnsafeBytes(of: stats.retire_reason) {
                String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
            }
            throw AnvilEngineError.metalInitializationFailed("Glimmer ANE warm-up failed (\(reason))")
        }
    }

    private func load(rows: Int, hasSTQ: Bool) throws -> OpaquePointer? {
        guard ["auto", "on", "off"].contains(mode) else {
            throw AnvilEngineError.metalInitializationFailed("ANE prefill must be auto, on or off")
        }
        guard !unavailable, mode != "off", hasSTQ, rows > 0, mode == "on" || rows >= 385 else { return nil }
        if ane == nil {
            do {
                try initialise()
            } catch {
                if mode == "on" { throw error }
                unavailable = true
                return nil
            }
        }
        return ane
    }

    /// Attaches the split model once per eligible batch. Automatic mode keeps small batches on the GPU.
    func prepare(rows: Int, hasSTQ: Bool) throws {
        guard let ane = try load(rows: rows, hasSTQ: hasSTQ) else {
            detach()
            return
        }
        guard !attached else { return }
        if dispatchOffset == nil {
            var stats = GlimmerAneStats()
            try checkGlimmer(glimmer_ane_get_stats(ane, &stats), "ANE dispatch counters")
            dispatchOffset = stats.dispatches_served
        }
        guard let ffn = glimmer_ane_prefill_hook_ptr(),
            let qg = glimmer_ane_prefill_qg_hook_ptr(),
            let linear = glimmer_ane_prefill_linear_hook_ptr()
        else {
            throw AnvilEngineError.metalInitializationFailed("Missing native ANE callback")
        }
        // The C bridge provides callbacks with ABI-compatible argument records in glimmer_ane.h.
        let user = UnsafeMutableRawPointer(ane)
        glimmer_prefill_set_ane_ffn_fn(runtime.context, unsafeBitCast(ffn, to: GlimmerPrefillAneFfnFn.self), user)
        glimmer_prefill_set_ane_qg_fn(runtime.context, unsafeBitCast(qg, to: GlimmerPrefillAneAttnFn.self), user)
        glimmer_prefill_set_ane_linear_fn(
            runtime.context, unsafeBitCast(linear, to: GlimmerPrefillAneAttnFn.self), user)
        attached = true
    }

    /// Releases prefill references before the backend unmaps weights. Retains the compiled model and counters.
    func detach() {
        guard attached else { return }
        glimmer_prefill_set_ane_ffn_fn(runtime.context, nil, nil)
        glimmer_prefill_set_ane_qg_fn(runtime.context, nil, nil)
        glimmer_prefill_set_ane_linear_fn(runtime.context, nil, nil)
        glimmer_ane_suspend_residency(ane)
        attached = false
    }

    private func initialise() throws {
        guard MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) == true else {
            throw AnvilEngineError.metalInitializationFailed(
                "Glimmer ANE prefill requires a GPU with Neural Accelerators")
        }
        var info = GlimmerAneHardwareInfo()
        guard glimmer_ane_probe_hardware(&info) == 0, info.available != 0 else {
            let detail = withUnsafeBytes(of: info.unavailable_reason) {
                String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
            }
            throw AnvilEngineError.metalInitializationFailed("Apple Neural Engine unavailable (\(detail))")
        }

        // The ANE compiler uses the stable MIL directory as part of its compiled model identity.
        try FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        let archive = cacheDirectory.appending(path: "glimmer-ane.metallib").path
        guard let ctx = lamq_metal_create(archive) else {
            throw AnvilEngineError.metalInitializationFailed("Cannot create the ANE Metal command queue")
        }
        var error = [CChar](repeating: 0, count: 16384)
        let capacity = error.count
        let instance = cacheDirectory.path.withCString { path in
            var config = GlimmerAneConfig(
                hidden_size: 6656,
                inter_size: 19968,
                ane_channels: 11008,
                max_rows: 2048,
                watchdog_ms: 2000,
                fault_mode: 0,
                cache_dir: path
            )
            return glimmer_ane_create(ctx, &config, &error, capacity)
        }
        guard let instance else {
            lamq_metal_destroy(ctx)
            let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw AnvilEngineError.metalInitializationFailed("Glimmer ANE initialisation failed (\(detail))")
        }
        glimmer_ane_set_prefill_proj_stride(instance, UInt32(MemoryLayout<GlimmerProjection>.stride))
        lamq_metal_save_archive(ctx)
        metalContext = ctx
        ane = instance
    }
}
