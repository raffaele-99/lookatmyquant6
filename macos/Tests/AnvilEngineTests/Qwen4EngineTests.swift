import AnvilCore
import CAnvilMetalCore
import CAnvilQwen4
import Foundation
import Metal
import Testing

@testable import AnvilEngine

/// Exercises the Qwen4 ABI without opening a checkpoint unless the live test is enabled.
@Suite(.serialized)
struct Qwen4EngineTests {
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        return directory
    }

    private func metadata(in directory: URL, format: String, overlay: Bool = false) throws {
        var manifest: [String: Any] = ["format": format, "num_layers": 40]
        if overlay {
            manifest["weight_overlay"] =
                [
                    "kind": "layer_linear_overlay", "version": 1,
                    "layer_file_pattern": "layer_{layer:02d}_overlay.safetensors",
                ] as [String: Any]
        }
        let text: [String: Any] = [
            "hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256, "vocab_size": 248_320,
            "max_position_embeddings": 1_048_576, "ple_layer_ids": [2], "eos_token_id": 248_044,
            "rope_parameters": ["rope_theta": 10_000_000], "mtp": ["rope_theta": 5_000_000],
            "layer_types": (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: directory.appending(path: "manifest.json"))
        try JSONSerialization.data(withJSONObject: ["text_config": text])
            .write(to: directory.appending(path: "config.json"))
        try JSONEncoder().encode(["eos_token_id": [248_046, 248_044]])
            .write(to: directory.appending(path: "generation_config.json"))
    }

    @Test(arguments: ["qwen4-packed-1", "qwen4-packed-1-split"])
    func packedConfiguration(format: String) throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try metadata(in: directory, format: format)
        let model = try Qwen4Config(directory: directory)
        #expect(model.format == format)
        #expect(model.isSplit == format.hasSuffix("-split"))
        #expect(model.prefillChunkSize == (model.isSplit ? 8 : 16))
        #expect(model.numLayers == 40)
        #expect((0..<model.numLayers).filter(model.isFullAttention) == Array(stride(from: 3, to: 40, by: 4)))
        #expect(model.hiddenSize == 2048)
        #expect(model.vocabSize == 248_320)
        #expect(model.numExperts == 256)
        #expect(model.pleLayerIDs == [2])
        #expect(model.maxContext == 262_144)
        #expect(model.eosTokenID == 248_044)
        #expect(model.eosTokenIDs == [248_046, 248_044])
        #expect(model.ropeTheta == 10_000_000)
        #expect(model.mtpRopeTheta == 5_000_000)
        #expect(!model.hasOverlay)
    }

    @Test
    func overlayAndInvalidDimensions() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try metadata(in: directory, format: "qwen4-packed-1", overlay: true)
        #expect(try Qwen4Config(directory: directory).hasOverlay)
        try JSONEncoder().encode(["hidden_size": 4096]).write(to: directory.appending(path: "config.json"))
        #expect(throws: AnvilEngineError.self) { try Qwen4Config(directory: directory) }
        try JSONEncoder().encode(["text_config": 0]).write(to: directory.appending(path: "config.json"))
        #expect(throws: AnvilEngineError.self) { try Qwen4Config(directory: directory) }
        try metadata(in: directory, format: "qwen4-packed-1-split", overlay: true)
        #expect(throws: AnvilEngineError.self) { try Qwen4Config(directory: directory) }
    }

    @Test
    func externalNGramTable() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        try metadata(in: root, format: "qwen4-packed-1")
        let manifest: [String: Any] = [
            "format": "qwen4-packed-1", "num_layers": 40, "ple_table_repo": "example/table",
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: root.appending(path: "manifest.json"))
        #expect(throws: AnvilEngineError.self) { try Qwen4Config(directory: root, hfHome: root.path) }
        let repository = root.appending(path: "hub/models--example--table")
        let revision = String(repeating: "a", count: 40)
        let snapshot = repository.appending(path: "snapshots/\(revision)")
        try FileManager.default.createDirectory(
            at: repository.appending(path: "refs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try Data(revision.utf8).write(to: repository.appending(path: "refs/main"))
        let meta = #"{"format":"bf16_sharded","shards":["part.bin"]}"#
        try Data(meta.utf8).write(to: snapshot.appending(path: "ple_ngram_meta.json"))
        try Data(count: 256).write(to: snapshot.appending(path: "part.bin"))
        let model = try Qwen4Config(directory: root, hfHome: root.path)
        #expect(model.tableDirectory.path == snapshot.path)
        try Data("{}".utf8).write(to: root.appending(path: "ple_ngram_meta.json"))
        try Data(count: 16).write(to: root.appending(path: "ple_ngram.bin"))
        #expect(try Qwen4Config(directory: root, hfHome: root.path).tableDirectory == root)
        #expect(
            try Qwen4Config(directory: root, fullTable: true, hfHome: root.path).tableDirectory.path == snapshot.path)
    }

    private let tools = #"[{"name":"lookup","parameters":{"properties":{"code":{"type":"string"}}}}]"#

    @Test
    func chatTemplate() throws {
        let messages = [
            ChatMessage(role: "system", content: "Answer in English."),
            ChatMessage(role: "user", content: "Query"),
            ChatMessage(role: "assistant", content: "Checking"),
            ChatMessage(role: "tool", content: "Result", toolCallId: "1"),
        ]
        let prompt = try Qwen4ChatTemplate.render(GenerationRequest(messages: messages, toolsJSON: tools))
        #expect(prompt.hasPrefix("<|im_start|>system\nReasoning effort is set to high."))
        #expect(prompt.contains("<tools>\n{\"function\":{\"name\":\"lookup\""))
        #expect(prompt.contains("<|im_start|>system\nAnswer in English.<|im_end|>\n<|im_start|>user\nQuery"))
        #expect(prompt.contains("<|im_start|>assistant\n<think></think>Checking<|im_end|>"))
        #expect(prompt.hasSuffix("<|im_start|>tool\nResult\n<|im_end|>\n<|im_start|>assistant\n<think>"))
        let off = try Qwen4ChatTemplate.render(GenerationRequest(messages: messages, reasoningEffort: "none"))
        #expect(off.hasSuffix("<|im_start|>assistant\n<think></think>"))
        #expect(try Qwen4ChatTemplate.render(GenerationRequest(rawPrompt: "raw")) == "raw")
        #expect(throws: AnvilEngineError.self) {
            try Qwen4ChatTemplate.render(GenerationRequest(toolsJSON: "invalid"))
        }

        // Multi-turn structured assistant toolCalls render Qwen4 XML tool_call blocks while preserving <think></think>.
        let toolHistory = [
            ChatMessage(role: "user", content: "Lookup code A"),
            ChatMessage(
                role: "assistant",
                content: "Checking",
                toolCalls: [
                    ParsedToolCall(id: "call_1", name: "lookup", argumentsJSON: #"{"code":"A","count":2,"flag":true,"tags":["x","y"]}"#),
                    ParsedToolCall(id: "call_2", name: "lookup", argumentsJSON: "{}"),
                ]
            ),
            ChatMessage(role: "tool", content: "OK", toolCallId: "call_1"),
        ]
        let toolPrompt = try Qwen4ChatTemplate.render(GenerationRequest(messages: toolHistory, toolsJSON: tools))
        let expectedAssistant =
            "<|im_start|>assistant\n<think></think>Checking\n"
            + "<tool_call>\n<function=lookup>\n"
            + "<parameter=code>\nA\n</parameter>\n"
            + "<parameter=count>\n2\n</parameter>\n"
            + "<parameter=flag>\ntrue\n</parameter>\n"
            + "<parameter=tags>\n[\"x\",\"y\"]\n</parameter>\n"
            + "</function>\n</tool_call>\n"
            + "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n"
        #expect(toolPrompt.contains(expectedAssistant))

        let emptyContentToolHistory = [
            ChatMessage(role: "user", content: "Lookup"),
            ChatMessage(
                role: "assistant",
                content: "",
                toolCalls: [ParsedToolCall(id: "call_3", name: "lookup", argumentsJSON: #"{"code":"42"}"#)]
            ),
            ChatMessage(role: "tool", content: "Done", toolCallId: "call_3"),
        ]
        let emptyContentPrompt = try Qwen4ChatTemplate.render(
            GenerationRequest(messages: emptyContentToolHistory, toolsJSON: tools)
        )
        #expect(
            emptyContentPrompt.contains(
                "<|im_start|>assistant\n<think></think><tool_call>\n<function=lookup>\n<parameter=code>\n42\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            )
        )
    }

    private func tokenizer() throws -> BPETokenizer {
        // The GPT-2 byte alphabet represents the three bytes of U+20AC as three distinct tokens.
        let model = #"{"model":{"type":"BPE","vocab":{"â":0,"Ĥ":1,"¬":2,"x":3},"merges":[]}}"#
        return try BPETokenizer(data: Data(model.utf8))
    }

    @Test
    func streamingBoundaries() throws {
        var parser = try Qwen4OutputParser(tokenizer: tokenizer(), toolsJSON: tools, stopSequences: ["DONE"])
        var reasoning = ""
        var content = ""
        var calls = [ParsedToolCall]()
        func collect(_ events: [GenerationEvent]) {
            for event in events {
                switch event {
                case .reasoning(let text): reasoning += text
                case .content(let text): content += text
                case .toolCall(let call): calls.append(call)
                case .completed: Issue.record("Unexpected parser completion")
                }
            }
        }
        for byte in "<think>cost ".utf8 { collect(parser.push(bytes: [byte])) }
        #expect(try parser.push(0).isEmpty)
        #expect(try parser.push(1).isEmpty)
        collect(try parser.push(2))
        let text = #"</think>🦉<tool_call>{"name":"lookup","arguments":{"code":"A"}}</tool_call>okDONEhidden"#
        for byte in text.utf8 { collect(parser.push(bytes: [byte])) }
        collect(parser.finish())
        #expect(parser.stopped)
        #expect(parser.hasToolCalls)
        #expect(reasoning == "cost €")
        #expect(content == "🦉ok")
        #expect(calls.count == 1)
        #expect(calls.first?.name == "lookup")
        #expect(calls.first?.argumentsJSON == #"{"code":"A"}"#)
    }

    @Test
    func prefilledThinkingAndXML() throws {
        var parser = try Qwen4OutputParser(
            tokenizer: tokenizer(), toolsJSON: tools, stopSequences: ["END"], startsInReasoning: true)
        let text =
            "plan</think><tool_call>\n<function=lookup>\n<parameter=code>\n42\n</parameter>\n"
            + "</function>\n</tool_call>EN"
        let events = parser.push(bytes: Array(text.utf8)) + parser.finish()
        guard events.count == 3, case .reasoning("plan") = events[0], case .toolCall(let call) = events[1],
            case .content("EN") = events[2]
        else {
            Issue.record("Lost a channel boundary or a partial stop")
            return
        }
        #expect(call.argumentsJSON == #"{"code":"42"}"#)
    }

    @Test
    func hybridCacheBudget() throws {
        #expect(try Qwen4KVCache.storageBytes(capacity: 262_144, bits: 4) == 2_040_094_976)
        #expect(try Qwen4KVCache.storageBytes(capacity: 262_144, bits: 8) == 3_382_272_256)
        #expect(try Qwen4KVCache.storageBytes(capacity: 262_144, bits: 0) == 5_731_082_496)
        let base = try Qwen4KVCache.storageBytes(capacity: 64, bits: 8)
        #expect(try Qwen4KVCache.storageBytes(capacity: 1, bits: 8) == base)
        #expect(try Qwen4KVCache.storageBytes(capacity: 65, bits: 8) == base + 49_664)
        #expect(throws: AnvilEngineError.self) { try Qwen4KVCache.storageBytes(capacity: 262_145, bits: 4) }
        #expect(throws: AnvilEngineError.self) { try Qwen4KVCache.storageBytes(capacity: 1024, bits: 3) }
    }

    @Test
    func speculativePathsAndSampling() throws {
        let tree = Qwen4Batch(anchor: 7, proposals: [8, 9], alternate: 10)
        var args = Q4ForwardArgs()
        args.T = 4
        tree.configureTree(&args)
        #expect(args.tree_mode == 1)
        #expect(args.tree_depths_packed.0 == 0x1210)
        #expect(args.tree_anc.0 == 0x0003_0001)
        #expect(args.tree_anc.1 == 0x0009_0007)
        #expect(args.tree_child_counts.0 == 2)
        #expect(args.tree_gdn_anc.9 == -2)
        #expect(args.tree_gdn_anc.11 == 0)
        #expect(tree.accepted(predictions: [8, 9, 12, 13]).path == [0, 1, 2])
        #expect(tree.accepted(predictions: [8, 1, 12, 13]).path == [0, 1])
        let second = tree.accepted(predictions: [10, 9, 12, 13])
        #expect(second.path == [0, 3])
        #expect(second.next == 13)
        let request = GenerationRequest(temperature: 0.8, topP: 0.95, topK: 64, seed: 42)
        var a = try Qwen4Sampler(request: request, vocabulary: 248_320)
        var b = a
        var other = Q4ForwardArgs()
        other.T = 4
        a.configure(&args, certified: true)
        b.configure(&other, certified: true)
        #expect(args.sample_mode == 1)
        #expect(args.sample_top_k == 64)
        #expect(args.sample_u.3 == other.sample_u.3)
        #expect(args.sample_u.0 != args.sample_u.1)
        #expect(args.sample_u.0 >= 0 && args.sample_u.0 < 1)
        var dense = Q4ForwardArgs()
        dense.T = 1
        a.configure(&dense, certified: false)
        #expect(dense.sample_mode == 0)
        #expect(throws: AnvilEngineError.self) {
            try Qwen4Sampler(request: GenerationRequest(temperature: .nan), vocabulary: 248_320)
        }
    }

    @Test
    func splitSlotBudget() {
        let sizes: [UInt32] = [0, 8, 8, 8, 8, 12]
        #expect(Qwen4SplitPool.slotSizes(lengths: sizes, budgetBytes: 7).isEmpty)
        #expect(Qwen4SplitPool.slotSizes(lengths: sizes, budgetBytes: 20) == [8, 12])
        #expect(Qwen4SplitPool.slotSizes(lengths: sizes, budgetBytes: 100) == [8, 8, 8, 8, 12])
        let records = [UInt32](repeating: 792_640, count: 184) + [UInt32](repeating: 923_712, count: 53)
        let slots = Qwen4SplitPool.slotSizes(lengths: records, budgetBytes: 8 * 1_048_576)
        #expect(slots.first == 792_640 && slots.last == 923_712)
        #expect(slots.reduce(0, +) <= 8 * 1_048_576)
    }

    @Test
    func hybridCacheDescriptors() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try metadata(in: directory, format: "qwen4-packed-1")
        let model = try Qwen4Config(directory: directory)
        let metal = try Qwen4Metal(archivePath: nil)
        let cache = try Qwen4KVCache(
            runtime: metal.runtime, engine: metal.engine, config: model, capacity: 65, bits: 4)
        let descriptor = cache.descriptor.pointee
        #expect(descriptor.cap == 68)
        #expect(descriptor.kv_bits == 4)
        #expect(descriptor.raw_ring == 16)
        #expect(descriptor.gdn_rec[0].nbytes == 32 * 128 * 128 * 4)
        #expect(descriptor.gdn_rec[3].ptr == 0)
        #expect(descriptor.ple_conv[1].nbytes == 9 * 8192 * 2)
        #expect(descriptor.k_cache[3].nbytes == 2 * 68 * 128)
        #expect(descriptor.k_scale[3].nbytes == 2 * 68 * 16)
        #expect(descriptor.qsa_k_cmp[3].nbytes == 17 * 256)
        #expect(descriptor.qsa_k_raw[3].nbytes == 16 * 256)
        let cosine = try #require(UnsafePointer<UInt16>(bitPattern: UInt(descriptor.cos_table.ptr)))
        #expect(cosine[0] == 0x3f80)
        #expect(cosine[64] == cosf(1).q4BF16)
        #expect(cosine[64] == cosine[96])
        cache.swapRecurrent()
        let active = try #require(cache.regions.first { $0.name == "layers.0.gdn_rec" })
        #expect(active.buffer.view.ptr == descriptor.gdn_rec_alt[0].ptr)
        #expect(cache.descriptor.pointee.gdn_rec_alt[0].ptr == descriptor.gdn_rec[0].ptr)
    }

    @Test
    func nativeSamplingAndRejection() throws {
        // A zero-layer descriptor exposes the native I/O arena without any checkpoint weights.
        let metal = try Qwen4Metal(archivePath: nil)
        let vocabulary = 1024
        let backing = try metal.runtime.allocate(byteCount: 4096, dynamic: false)
        defer { withExtendedLifetime(backing) {} }
        var descriptor = Q4ModelDesc()
        descriptor.lm_head.vocab_size = UInt32(vocabulary)
        descriptor.lm_head.b0_dense = backing.view
        descriptor.lm_head.codes = backing.view
        descriptor.lm_head.inv_perm = backing.view
        try #require(q4_engine_bind_model(metal.engine, &descriptor) == 0)
        let buffer = try #require(q4_engine_io_logits_ptr(metal.engine))
        let logits = buffer.assumingMemoryBound(to: Float.self)
        logits.update(repeating: -1000, count: vocabulary * 3)
        for (row, token) in [42, 19, 8].enumerated() { logits[row * vocabulary + token] = 0 }
        var sampler = try Qwen4Sampler(
            request: GenerationRequest(temperature: 1, topK: 0, seed: 867), vocabulary: vocabulary)
        func check(_ proposals: [Int], path: [Int], next: Int) throws {
            let batch = Qwen4Batch(anchor: 7, proposals: proposals, alternate: nil)
            var args = Q4ForwardArgs()
            args.T = UInt32(batch.tokens.count)
            sampler.configure(&args, certified: false)
            let result = try sampler.verify(batch, args: args, engine: metal.engine)
            #expect(result.path == path)
            #expect(result.next == next)
        }
        try check([], path: [0], next: 42)
        try check([42, 9], path: [0, 1], next: 19)
        try check([42, 19], path: [0, 1, 2], next: 8)
    }

    @Test
    func metal41Sources() throws {
        guard #available(macOS 27.0, *) else { return }
        let device = try #require(MTLCreateSystemDefaultDevice())
        let options = MTLCompileOptions()
        options.languageVersion = .version4_1
        options.mathMode = .fast
        for file in ["lamq_common_kernels.metal", "qwen4_kernels.metal", "qwen4_dflash2.metal"] {
            let source = try MetalRuntime.shaderSource(file)
            let library = try device.makeLibrary(source: source, options: options)
            #expect(!library.functionNames.isEmpty, "No functions in \(file)")
        }
    }

    @Test
    func nativeShaderLibraries() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let archive = try Qwen4Metal.archivePath(hfHome: directory.path)
        let metal = try Qwen4Metal(archivePath: archive)
        #expect(metal.runtime.supportsMetal4)
        #expect(q4_engine_metal_ctx(metal.engine) == metal.runtime.context)
        let source = try MetalRuntime.shaderSource("qwen4_dflash2.metal")
        try Qwen4Metal.compile(engine: metal.engine, tag: "qwen4_dflash2", source: source)
        try Qwen4DenseStage.compile(engine: metal.engine)
        try Qwen4PeriodicExperts.compile(engine: metal.engine)
        _ = try Qwen4Repack()
        for kernel in ["lamq_rmsnorm_bf16", "q4_gdn_step_ab_f32", "df2_rmsnorm_2048_bf16"]
            + (1...8).map(Qwen4DenseStage.name)
        {
            #expect(lamq_metal_has_kernel(metal.runtime.context, kernel) == 1, "Missing kernel \(kernel)")
        }
        #expect(q4_engine_save_archive(metal.engine) == 0)
        let attributes = try FileManager.default.attributesOfItem(atPath: archive)
        #expect((attributes[.size] as? Int ?? 0) > 0)
        let buffer = try metal.runtime.allocate(byteCount: 4096)
        q4_engine_clear_dynamic_maps(metal.engine)
        #expect(q4_engine_register_cache_buffer(metal.engine, buffer.view, buffer.rawMTLBuffer) != 0)
        q4_engine_clear_dynamic_maps(metal.engine)
    }

    @Test
    func projectionAndTailConversion() throws {
        // Two synthetic rows exercise the largest HC transform and all 32 LM5 codes.
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "synthetic.safetensors")
        var header = [String: Any]()
        var payload = Data()
        func tensor<T: BitwiseCopyable>(_ key: String, _ dtype: String, _ shape: [Int], _ values: [T]) {
            let start = payload.count
            values.withUnsafeBytes { payload.append(contentsOf: $0) }
            header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [start, payload.count]]
        }
        var impulse = [UInt8](repeating: 0, count: 8192)
        impulse[0] = 1
        tensor("hc.codes", "U8", [1, 8192], impulse)
        tensor("hc.s_in", "I8", [8192], (0..<8192).map { Int8($0.isMultiple(of: 2) ? 1 : -1) })
        tensor("lm8", "F32", [256], (0..<256).map(Float.init))
        var packed = [UInt32](repeating: 0, count: 320)
        for i in 0..<2048 {
            let code = UInt32(i % 32)
            let word = i * 5 / 32
            let bit = i * 5 % 32
            packed[word] |= code << bit
            if bit > 27 { packed[word + 1] |= code >> (32 - bit) }
        }
        tensor("b7.codes", "U32", [1, 320], packed)
        tensor("b7.s_in", "I8", [2048], [Int8](repeating: 1, count: 2048))
        tensor("lm5", "F32", [32], (0..<32).map(Float.init))
        tensor("hc.scales", "F16", [1], [Float16(1)])
        tensor("b7.scales", "F16", [1], [Float16(1)])
        var json = try JSONSerialization.data(withJSONObject: header)
        while !json.count.isMultiple(of: 8) { json.append(32) }
        var size = UInt64(json.count).littleEndian
        let fileData = withUnsafeBytes(of: &size) { Data($0) } + json + payload
        try fileData.write(to: url)

        let metal = try Qwen4Metal(archivePath: nil)
        let runtime = metal.runtime
        let file = try SafetensorsFile(url: url, runtime: runtime)
        let repack = try Qwen4Repack()
        let hc = try Qwen4Repack.Matrix(
            file: file, prefix: "hc", rows: 1, columns: 8192, format: "lm8", luts: file)
        let codes = try runtime.allocate(byteCount: 6144)
        let scales = try runtime.allocate(byteCount: 256)
        let biases = try runtime.allocate(byteCount: 256)
        try repack.convert([hc], bits: 6, weights: codes, scales: scales, biases: biases)
        func bf16(_ buffer: ManagedMetalBuffer, _ index: Int) -> Float {
            let raw = buffer.pointer.load(fromByteOffset: 2 * index, as: UInt16.self)
            return Float(bitPattern: UInt32(raw) << 16)
        }
        let bytes = codes.pointer.assumingMemoryBound(to: UInt8.self)
        var error: Float = 0
        for index in 0..<8192 {
            let byte = index * 6 / 8
            let shift = index * 6 % 8
            var field = UInt16(bytes[byte])
            if shift > 2 { field |= UInt16(bytes[byte + 1]) << 8 }
            let decoded = Float((field >> shift) & 63) * bf16(scales, index / 64) + bf16(biases, index / 64)
            let expected: Float = (index.isMultiple(of: 2) ? 1 : -1) / sqrt(8192)
            error = max(error, abs(decoded - expected))
        }
        #expect(error < 0.0005)

        let tail = try Qwen4Repack.Matrix(
            file: file, prefix: "b7", rows: 1, columns: 2048, format: "lm5", luts: file)
        let high = try runtime.allocate(byteCount: 1024)
        let low = try runtime.allocate(byteCount: 256)
        let bounds = try runtime.allocate(byteCount: 2)
        try repack.certify([tail], high: high, low: low, bounds: bounds)
        let hi = high.pointer.assumingMemoryBound(to: UInt32.self)
        let lo = low.pointer.assumingMemoryBound(to: UInt32.self)
        #expect(
            (0..<2048).allSatisfy { index in
                let nibble = (hi[index / 8] >> (4 * (index % 8))) & 15
                let bit = (lo[index / 32] >> (index % 32)) & 1
                return (nibble << 1) | bit == UInt32(index % 32)
            })
        let radius = Float(bounds.pointer.load(as: Float16.self))
        #expect(radius.isFinite && radius >= sqrt(2048) / 2)
    }

    @Test
    func promptCacheRoundTrip() throws {
        let off = try Qwen4PromptCache(config: AnvilConfiguration(), fingerprint: "fixture")
        #expect(!off.enabled)
        #expect(off.status().dir == nil)
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let disk = try Qwen4PromptCache(
            config: AnvilConfiguration(promptCacheDir: root.path, promptCacheGb: 0.01), fingerprint: "fixture")
        let metal = try Qwen4Metal(archivePath: nil)
        let state = try metal.runtime.allocate(byteCount: 16)
        let kv = try metal.runtime.allocate(byteCount: 64)
        let regions = [
            Qwen4CacheRegion(name: "layers.0.gdn_rec", buffer: state),
            Qwen4CacheRegion(name: "layers.3.k_cache", buffer: kv, heads: 2, capacity: 8, ring: false),
        ]
        memset(state.pointer, 0x11, 16)
        memset(kv.pointer, 0x22, 64)
        try disk.store(tokens: [1, 2, 3], regions: regions)
        memset(state.pointer, 0, 16)
        memset(kv.pointer, 0, 64)
        #expect(try disk.restore(prefixOf: [1, 2, 4], regions: regions) == 0)
        #expect(try disk.restore(prefixOf: [1, 2, 3, 4], regions: regions) == 3)
        #expect(state.pointer.load(as: UInt8.self) == 0x11)
        #expect(kv.pointer.load(fromByteOffset: 43, as: UInt8.self) == 0x22)
        #expect(kv.pointer.load(fromByteOffset: 44, as: UInt8.self) == 0)
        #expect(disk.status().snapshotCount == 1)
        let snapshot = try #require(
            FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).first)
        let file = try SafetensorsFile(url: snapshot, runtime: metal.runtime)
        #expect(try file.tensor(named: "layers.3.k_cache").shape == [2, 3, 4])
        #expect(try disk.clear().removedFiles == 1)
        #expect(disk.status().snapshotCount == 0)
    }

    @Test
    func corruptSnapshotFallsBackToShorterDraftPrefix() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let disk = try Qwen4PromptCache(
            config: AnvilConfiguration(promptCacheDir: root.path, promptCacheGb: 0.01), fingerprint: "fixture")
        let metal = try Qwen4Metal(archivePath: nil)
        let hidden = try metal.runtime.allocate(byteCount: 16)
        let compressed = try metal.runtime.allocate(byteCount: 16)
        let regions = [
            Qwen4CacheRegion(name: "mtp.last_hidden", buffer: hidden),
            Qwen4CacheRegion(
                name: "mtp.qsa_k_cmp", buffer: compressed, capacity: 4, ring: false, tokensPerRow: 4, delay: 1),
        ]
        let prompt = Array(1...10)
        memset(hidden.pointer, 0x11, 16)
        memset(compressed.pointer, 0x22, 16)
        try disk.store(tokens: Array(prompt.prefix(8)), regions: regions)
        memset(hidden.pointer, 0x33, 16)
        memset(compressed.pointer, 0x44, 16)
        try disk.store(tokens: prompt, regions: regions)
        #expect(try disk.restore(prefixOf: prompt, regions: regions) == 10)
        let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        let longest = try #require(files.first { $0.lastPathComponent.contains("-10-") })
        var data = try Data(contentsOf: longest)
        data[data.count - 1] ^= 1
        try data.write(to: longest)
        #expect(try disk.restore(prefixOf: prompt, regions: regions) == 8)
        #expect(hidden.pointer.load(as: UInt8.self) == 0x11)
        #expect(compressed.pointer.load(fromByteOffset: 3, as: UInt8.self) == 0x22)
        #expect(compressed.pointer.load(fromByteOffset: 4, as: UInt8.self) == 0)
    }

    private static var livePath: String? {
        ProcessInfo.processInfo.environment["ANVIL_LIVE_QWEN4_DIR"].flatMap { $0.isEmpty ? nil : $0 }
    }

    @Test(.enabled(if: livePath != nil))
    func liveGeneration() async throws {
        let path = try #require(Self.livePath)
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let config = AnvilConfiguration(model: path, context: 4096)
        let engine = try Qwen4Backend(
            config: config, directory: directory, inspection: CheckpointInspector.inspect(at: directory))
        #expect(await engine.aneDispatchCount() == nil)
        #expect(await engine.promptCacheStatus().enabled == false)
        let request = GenerationRequest(
            rawPrompt: "Continue the list of whole numbers through one hundred. 1, 2, 3, 4, 5,",
            maxTokens: 16, temperature: 0, seed: 17)
        var text = ""
        var usage: GenerationUsage?
        for try await event in engine.generate(request: request) {
            switch event {
            case .content(let value), .reasoning(let value): text += value
            case .completed(let result, _, _): usage = result
            case .toolCall: Issue.record("Unexpected tool call")
            }
        }
        await engine.close()
        #expect(usage?.completionTokens == 16)
        #expect(!text.isEmpty)
    }
}
