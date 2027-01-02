import CAnvilGlimmer
import CAnvilMetalCore
import Foundation

/// Validates each mapped tensor before its address crosses the Metal ABI.
struct GlimmerWeights {
    private var sources: [String: (SafetensorsFile, String)] = [:]

    init(files: [URL], runtime: MetalRuntime, languageOnly: Bool = false) throws {
        for url in files {
            try Task.checkCancellation()
            let file = try SafetensorsFile(url: url, runtime: runtime)
            for key in file.tensorNames {
                var name = key
                if languageOnly {
                    for prefix in ["model.language_model.", "language_model."] where name.hasPrefix(prefix) {
                        name.removeFirst(prefix.count)
                    }
                    if name.hasPrefix("layers.") || name.hasPrefix("norm.") || name.hasPrefix("embed_tokens.") {
                        name = "model." + name
                    }
                }
                guard sources.updateValue((file, key), forKey: name) == nil else {
                    throw AnvilEngineError.invalidManifest("Duplicate tensor \(name)")
                }
            }
        }
    }

    func contains(_ name: String) -> Bool { sources[name] != nil }

    func tensor(_ name: String, _ types: [String], _ shape: [Int]? = nil) throws -> TensorSlice {
        guard let (file, key) = sources[name] else {
            throw AnvilEngineError.invalidManifest("Missing tensor \(name)")
        }
        let value = try file.tensor(named: key)
        guard types.contains(value.dtype), shape == nil || value.shape == shape,
            value.byteLength > 0, value.view.ptr % 4 == 0
        else {
            throw AnvilEngineError.invalidManifest("Invalid \(name) tensor \(value.dtype) \(value.shape)")
        }
        return value
    }

    /// Builds the target descriptor. The draft and prefill adapters use the same validated dimensions.
    func linear(_ name: String, input k: Int, output m: Int) throws -> GlimmerLinearDesc {
        var d = GlimmerLinearDesc()
        d.M = UInt32(m)
        d.K = UInt32(k)
        let invalid = AnvilEngineError.invalidManifest("Invalid projection \(name) for \(m) × \(k)")
        let metadata = ["F16", "BF16"]

        if contains(name + ".trellis") {
            let codes = try tensor(name + ".trellis", ["U32"])
            let s = codes.shape
            guard s.count == 4, s[0] == (m + 127) / 128 * 4, s[1] == (k + 127) / 128 * 8,
                s[2] == 2, [16, 20, 24, 28, 32].contains(s[3])
            else { throw invalid }
            let su = try tensor(name + ".suh", ["F16", "F32"], [s[1] * 16])
            let sv = try tensor(name + ".svh", ["F16", "F32"], [s[0] * 32])
            d.kind = GLIMMER_LIN_STQ.rawValue
            d.aux = UInt32(2 * s[3])
            d.aux2 = UInt32(s[0] << 16 | s[1])
            d.flags = (su.dtype == "F32" ? 1 : 0) | (sv.dtype == "F32" ? 2 : 0)
            d.w0 = codes.view
            d.w2 = su.view
            d.w3 = sv.view
        } else if contains(name + ".sm") {
            d.kind = GLIMMER_LIN_BF12.rawValue
            d.w0 = try tensor(name + ".sm", ["U32"], [m, k / 4]).view
            d.w1 = try tensor(name + ".c4", ["U32"], [m, k / 8]).view
            let escapes = try tensor(name + ".esc", ["U32"])
            let rows = try tensor(name + ".row_ptr", ["U32"], [m + 1])
            let pointers = rows.pointer.assumingMemoryBound(to: UInt32.self)
            guard pointers[0] == 0, pointers[m] <= escapes.byteLength / 4,
                (0..<m).allSatisfy({ pointers[$0] <= pointers[$0 + 1] })
            else { throw invalid }
            d.w2 = escapes.view
            d.w3 = rows.view
            d.aux = 120
            if contains(name + ".e_base") {
                let base = try tensor(name + ".e_base", ["I32", "U32"], [1])
                d.aux = base.pointer.load(as: UInt32.self)
                guard d.aux <= 241 else { throw invalid }
            }
        } else if contains(name + ".hi_codes") {
            let hi = try tensor(name + ".hi_codes", ["U32"])
            guard hi.shape.count == 2, hi.shape[0] == m,
                hi.shape[1] == k / 32 * 5 || hi.shape[1] == k / 32 * 4
            else { throw invalid }
            let five = hi.shape[1] == k / 32 * 5
            d.kind = five ? GLIMMER_LIN_CERT5P1.rawValue : GLIMMER_LIN_CERT4P1.rawValue
            d.aux = 64
            d.w0 = hi.view
            d.w1 = try tensor(name + ".lo1_u32", ["U32"], [m, k / 32]).view
            let sc = try tensor(name + ".scales", metadata)
            d.w2 = sc.view
            if contains(name + ".biases") {
                guard sc.shape.count == 2, sc.shape[0] == m, k % sc.shape[1] == 0,
                    [32, 64, 128].contains(k / sc.shape[1])
                else { throw invalid }
                d.aux = UInt32(k / sc.shape[1])
                d.w3 = try tensor(name + ".biases", [sc.dtype], sc.shape).view
                d.aux2 = 1
                d.flags = sc.dtype == "F16" ? 3 : 0
            } else {
                guard sc.dtype == "F16", sc.byteLength == 2 * m else { throw invalid }
                d.w4 = try tensor(name + ".book", ["F16"], [five ? 64 : 32]).view
                for suffix in [".signs", ".s_in"] where contains(name + suffix) {
                    d.w6 = try tensor(name + suffix, ["F32"], [k]).view
                    d.aux2 |= 2
                }
            }
            if contains(name + ".row_r2") {
                d.w5 = try tensor(name + ".row_r2", ["F16"], [m]).view
            }
        } else if contains(name + ".packed_sb") {
            d.kind = GLIMMER_LIN_ZP16.rawValue
            d.aux = 64
            d.w0 = try tensor(name + ".weight", ["U32"], [m, k / 8]).view
            d.w1 = try tensor(name + ".packed_sb", ["U16"], [m, k / 64]).view
            d.w2 = try tensor(name + ".zp_lut", ["U32"], [256]).view
        } else if contains(name + ".scales") {
            let codes = try tensor(name + ".weight", ["U32"])
            let scales = try tensor(name + ".scales", metadata)
            guard codes.shape.count == 2, codes.shape[0] == m,
                scales.shape.count == 2, scales.shape[0] == m, k % scales.shape[1] == 0,
                [32, 64, 128].contains(k / scales.shape[1]), codes.shape[1] % (k / 32) == 0
            else { throw invalid }
            switch codes.shape[1] / (k / 32) {
            case 3: d.kind = GLIMMER_LIN_Q3.rawValue
            case 4: d.kind = GLIMMER_LIN_Q4.rawValue
            case 5: d.kind = GLIMMER_LIN_Q5.rawValue
            case 6: d.kind = GLIMMER_LIN_Q6.rawValue
            case 8: d.kind = GLIMMER_LIN_Q8.rawValue
            default: throw invalid
            }
            d.aux = UInt32(k / scales.shape[1])
            d.flags = scales.dtype == "F16" ? 3 : 0
            d.w0 = codes.view
            d.w1 = scales.view
            d.w2 = try tensor(name + ".biases", [scales.dtype], scales.shape).view
        } else {
            let w = try tensor(name + ".weight", metadata, [m, k])
            d.kind = w.dtype == "BF16" ? GLIMMER_LIN_BF16.rawValue : GLIMMER_LIN_FP16.rawValue
            d.w0 = w.view
        }
        for (index, view) in [d.w0, d.w1, d.w2, d.w3, d.w4, d.w5, d.w6].enumerated() where view.ptr != 0 {
            d.flags |= 1 << (8 + index)
        }
        return d
    }
}

extension GlimmerLinearDesc {
    /// Converts the decode layout into the NAX projection layout.
    var prefill: GlimmerProjection? {
        var p = GlimmerProjection()
        p.cfg.m = 1
        p.cfg.din = K
        p.cfg.dout = M
        p.cfg.k = K
        p.cfg.n = M
        p.cfg.file_mask = 7
        p.weights = w0
        p.first = w1
        p.second = w2
        switch kind {
        case GLIMMER_LIN_STQ.rawValue:
            p.cfg.kind = aux
            p.cfg.k = (aux2 & 0xffff) * 16
            p.cfg.n = (aux2 >> 16) * 32
            p.cfg.suh_is_f32 = flags & 1
            p.cfg.svh_is_f32 = (flags >> 1) & 1
            p.first = w2
            p.second = w3
        case GLIMMER_LIN_BF12.rawValue:
            p.cfg.kind = 12
            p.cfg.e_base = aux
            p.cfg.file_mask = 15
            p.third = w3
        case GLIMMER_LIN_ZP16.rawValue:
            p.cfg.kind = 16
        case GLIMMER_LIN_Q4.rawValue, GLIMMER_LIN_Q5.rawValue, GLIMMER_LIN_Q6.rawValue:
            guard aux == 64 else { return nil }
            p.cfg.kind = UInt32(w0.nbytes * 8 / UInt64(K) / UInt64(M))
            p.cfg.scales_is_f16 = flags & 1
        default:
            return nil
        }
        return p
    }
}
