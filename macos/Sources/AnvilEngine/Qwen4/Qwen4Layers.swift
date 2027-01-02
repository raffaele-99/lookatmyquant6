import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Per-layer metadata describes the rotated projections and the optional cold expert records.
struct Qwen4LayerMetadata: Decodable {
    struct Linear: Decodable {
        let fmt: String
        let shape: [Int]
        let outRot: Bool?
    }

    struct Experts: Decodable {
        struct Format: Decodable {
            let lutKey: String?
            let outRot: Bool?
        }

        struct Record: Decodable {
            struct Part: Decodable {
                let side: String
                let name: String
                let dtype: String
                let nbytes: Int
            }

            let offset: Int
            let nbytes: Int
            let parts: [Part]
        }

        let guFormats: [String: Format]
        let dnFormats: [String: Format]
        let coldIndex: [String: Record]?
        let coldFile: String?
        let hiddenSize: Int
        let intermediateSize: Int
        let numExperts: Int
    }

    let layerIdx: Int
    let linears: [String: Linear]
    let isSplit: Bool?
    let experts: Experts
}

extension Qwen4Weights {
    /// Maps the BF16 mixer after the last target or MTP decoder layer.
    func finalMixer(steering: SafetensorsFile, prefix: String) throws -> Q4HCDesc {
        let key = prefix + ".hyper_connection_mixer."
        var result = Q4HCDesc()
        result.hc_norm = try steering.q4Tensor(key + "hc_norm.weight", "BF16", [8192]).view
        result.down_m = 256
        let down = try steering.q4Tensor(key + "input_mix_weight_down.weight", "BF16", [256, 8192])
        let up = try steering.q4Tensor(key + "input_mix_weight_up.weight", "BF16", [8192, 256])
        result.dn = try projection([Matrix(dense: down)], bits: 8)
        result.up = try projection([Matrix(dense: up)], bits: 8)
        return result
    }

    /// Resolves every linear against its declared dimensions and the optional BF16 overlay.
    func loadLayer(
        directory: URL, index: Int, steering: SafetensorsFile, tables: SafetensorsFile, mtp: Bool
    ) throws -> Q4LayerDesc {
        let base = String(format: "layer_%02d", index)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let metadata = try decoder.decode(
            Qwen4LayerMetadata.self, from: Data(contentsOf: directory.appending(path: base + "_meta.json")))
        let split = config.isSplit && !mtp
        guard metadata.layerIdx == index, (metadata.isSplit ?? false) == split,
            metadata.experts.numExperts == 256, metadata.experts.hiddenSize == 2048,
            metadata.experts.intermediateSize == 512
        else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 layer \(index)") }
        let packed = try mapped(directory.appending(path: base + "_packed.safetensors"))
        let overlay =
            try (!mtp && config.hasOverlay)
            ? mapped(directory.appending(path: base + "_overlay.safetensors")) : nil
        if let overlay {
            let roles =
                config.isFullAttention(index)
                ? ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
                : ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
            guard overlay.tensorNames == Set(roles.map { "lin.\($0).dense" }) else {
                throw AnvilEngineError.invalidManifest("Invalid attention overlay in \(base)")
            }
            let steeringKeys = steering.tensorNames
            for role in roles {
                guard let spec = metadata.linears[role], spec.fmt == "fp16",
                    !steeringKeys.contains("lora.\(index).\(role).A"),
                    !steeringKeys.contains("lora.\(index).\(role).B"),
                    !steeringKeys.contains("stage4_row_scale.\(index).\(role)")
                else { throw AnvilEngineError.invalidManifest("Incompatible overlay for \(role)") }
                _ = try overlay.q4Tensor("lin.\(role).dense", "BF16", spec.shape)
            }
        }
        let prefix = mtp ? "mtp.layers.0." : "model.language_model.layers.\(index)."
        func weight(_ key: String, _ shape: [Int]) throws -> TensorSlice {
            try steering.q4Tensor(prefix + key + ".weight", "BF16", shape)
        }
        func norm(_ key: String, _ length: Int) throws -> LamqPtrView {
            let tensor = try steering.tensor(named: prefix + key + ".weight")
            guard tensor.shape == [length] else {
                throw AnvilEngineError.invalidManifest("Invalid \(prefix)\(key) norm")
            }
            return try tensor.dtype == "BF16" ? tensor.view : store(tensor.q4Floats().map(\.q4BF16))
        }
        func convolution(_ key: String) throws -> LamqPtrView {
            let values = try weight(key + ".conv1d", [8192, 1, 4]).q4Floats()
            return try store((0..<values.count).map { values[($0 % 8192) * 4 + $0 / 8192] })
        }
        func matrix(_ key: String, _ rows: Int, _ columns: Int) throws -> Matrix {
            guard let spec = metadata.linears[key], spec.shape == [rows, columns], spec.outRot != true else {
                throw AnvilEngineError.invalidManifest("Invalid \(prefix)\(key) projection")
            }
            let name = "lin." + key
            if spec.fmt == "fp16" {
                let source: SafetensorsFile
                if let overlay, key.hasPrefix("linear_attn.") || key.hasPrefix("self_attn.") {
                    source = overlay
                } else {
                    source = packed
                }
                let dense = try source.tensor(named: name + ".dense")
                guard dense.shape == spec.shape, ["BF16", "F16"].contains(dense.dtype)
                else { throw AnvilEngineError.invalidManifest("Invalid \(name) dense tensor") }
                return Matrix(dense: dense)
            }
            return try Matrix(
                file: packed, prefix: name, rows: rows, columns: columns, format: spec.fmt, luts: tables)
        }
        func linear(_ key: String, _ rows: Int, _ columns: Int, bits: Int = 5) throws -> Q4LinearDesc {
            let part = try matrix(key, rows, columns)
            return try projection([part], bits: part.bits == 8 ? 8 : bits)
        }
        func connection(_ name: String) throws -> Q4HCDesc {
            let key = name + "_hyper_connection."
            var result = Q4HCDesc()
            result.hc_norm = try norm(key + "hc_norm", 8192)
            result.down_m = 256
            result.use_combine = 1
            let injection = try weight(key + "block_inject_weight", [4, 8192])
            let down = try matrix(key + "input_mix_weight_down", 256, 8192)
            let up = try matrix(key + "input_mix_weight_up", 8192, 256)
            result.dn = try projection([down, Matrix(dense: injection)], bits: 6)
            result.up = try projection([up], bits: 6)
            return result
        }

        var layer = Q4LayerDesc()
        layer.layer_idx = Int32(index)
        layer.attn_hc = try connection("attn")
        layer.mlp_hc = try connection("mlp")
        if !mtp && config.pleLayerIDs.contains(index + 1) {
            layer.has_ple = 1
            layer.ple_key_proj = try linear("ple.key_proj", 8192, 2048, bits: 8)
            layer.ple_val_proj = try linear("ple.value_proj", 2048, 2048, bits: 8)
            layer.ple_norm_key = try norm("ple.norm_key", 8192)
            layer.ple_norm_query = try norm("ple.norm_query", 8192)
            layer.ple_norm_conv = try norm("ple.norm_conv", 8192)
            layer.ple_conv_w = try convolution("ple")
        }

        if mtp || config.isFullAttention(index) {
            layer.is_full_attn = 1
            layer.qsa_q_proj = try linear("self_attn.q_proj", 8192, 2048)
            layer.qsa_o_proj = try linear("self_attn.o_proj", 2048, 4096)
            let indexer = try weight("self_attn.indexer.index_qk_proj", [640, 2048])
            let key =
                try mtp
                ? Matrix(dense: weight("self_attn.k_proj", [512, 2048]))
                : matrix("self_attn.k_proj", 512, 2048)
            let value =
                try mtp
                ? Matrix(dense: weight("self_attn.v_proj", [512, 2048]))
                : matrix("self_attn.v_proj", 512, 2048)
            if key.bits == 16 && value.bits == 16 {
                layer.qsa_kv_idx_w = try concatenate([key.codes, value.codes, indexer])
            } else {
                layer.qsa_kv_idx_lin = try projection(
                    [key, value, Matrix(dense: indexer)], bits: 8, forceAffine: true)
            }
            layer.qsa_q_norm = try norm("self_attn.q_norm", 256)
            layer.qsa_k_norm = try norm("self_attn.k_norm", 256)
            layer.qsa_idx_q_norm = try norm("self_attn.indexer.q_layernorm", 128)
            layer.qsa_idx_k_norm = try norm("self_attn.indexer.k_layernorm", 128)
        } else {
            layer.gdn_gate_sigmoid = config.gdnGateSigmoid ? 1 : 0
            let qkv = try matrix("linear_attn.in_proj_qkv", 8192, 2048)
            let z = try matrix("linear_attn.in_proj_z", 4096, 2048)
            layer.gdn_qkvz = try projection([qkv, z], bits: (qkv.bits == 8 || z.bits == 8) ? 8 : 5)
            layer.gdn_out_proj = try linear("linear_attn.out_proj", 2048, 4096)
            layer.gdn_in_proj_ab = try concatenate([
                weight("linear_attn.in_proj_a", [32, 2048]), weight("linear_attn.in_proj_b", [32, 2048]),
            ])
            layer.gdn_conv_w = try convolution("linear_attn")
            let a = try steering.q4Tensor(prefix + "linear_attn.A_log", "BF16", [32]).q4Floats()
            layer.gdn_A_exp_neg = try store(a.map { -expf($0) })
            layer.gdn_dt_bias = try store(steering.q4Tensor(prefix + "linear_attn.dt_bias", "BF16", [32]).q4Floats())
            layer.gdn_norm_w = try store(weight("linear_attn.norm", [128]).q4Floats())
        }

        let gate = try matrix("mlp.shared_expert.gate_proj", 512, 2048)
        let up = try matrix("mlp.shared_expert.up_proj", 512, 2048)
        layer.sh_gu = try projection([gate, up], bits: (gate.bits == 8 || up.bits == 8) ? 8 : 5)
        layer.sh_dn = try linear("mlp.shared_expert.down_proj", 2048, 512)
        layer.sh_gate_w = try weight("mlp.shared_expert_gate", [1, 2048]).view
        let routerName: String
        if split, let mode = config.routerMode {
            routerName = "split.routers.\(mode).\(base)"
        } else {
            routerName = prefix + "mlp.gate.weight"
        }
        let router = try steering.tensor(named: routerName)
        guard router.shape == [256, 2048], ["BF16", "F32"].contains(router.dtype) else {
            throw AnvilEngineError.invalidManifest("Invalid router for layer \(index)")
        }
        layer.router_w = router.view
        layer.router_w_bf16 = router.dtype == "BF16" ? 1 : 0
        layer.gu_s_in = try store(packed.q4Tensor("exp.gu.s_in", "I8", [2048]).q4Floats())
        try bindExperts(
            layer: &layer, directory: directory, file: packed, metadata: metadata, tables: tables)
        return layer
    }
}
