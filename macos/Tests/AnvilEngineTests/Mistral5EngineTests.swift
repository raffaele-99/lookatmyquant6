import AnvilCore
import CAnvilMetalCore
import CAnvilMistral5
import Foundation
import Metal
import Testing

@testable import AnvilEngine

/// Lightweight tests use synthetic data. Only the explicitly enabled generation test loads a checkpoint.
@Suite(.serialized)
struct Mistral5EngineTests {
    private static let tools = #"[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]"#

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        return directory
    }

    private func tokenizer() throws -> TekkenTokenizer {
        let markers = [
            "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        ]
        let pieces = (0...255).map { Data([UInt8($0)]) } + ["ab", "bc", "aa"].map { Data($0.utf8) }
        let specials: [[String: Any]] = markers.enumerated().map { ["rank": $0, "token_str": $1] }
        let entries: [[String: Any]] = pieces.enumerated().map {
            ["rank": $0, "token_bytes": $1.base64EncodedString()]
        }
        let config: [String: Any] = [
            "pattern": "(?s).+", "default_num_special_tokens": 32, "default_vocab_size": 32 + pieces.count,
        ]
        return try TekkenTokenizer(
            data: JSONSerialization.data(withJSONObject: [
                "config": config, "special_tokens": specials, "vocab": entries,
            ]))
    }

    @Test
    func tekkenRanksAndUTF8() throws {
        let tokenizer = try tokenizer()
        #expect(try tokenizer.encode("abc") == [288, 131])
        #expect(try tokenizer.encode("aaaaa") == [290, 290, 129])
        #expect(try tokenizer.encode("ab", addSpecial: true) == [1, 288])
        #expect(try tokenizer.decode([1, 3, 288, 4, 2]) == "<s>[INST]ab[/INST]</s>")
        #expect(try tokenizer.decode([1, 3, 288, 4, 2], skipSpecialTokens: true) == "ab")
        for text in ["", "👨🏽‍💻", "é e\u{301}", "漢字 العربية\nहिन्दी", "[THINK]x[/THINK]"] {
            let ids = try tokenizer.encode(text)
            #expect(ids.allSatisfy { $0 >= tokenizer.offset })
            #expect(try Array(tokenizer.decode(ids).utf8) == Array(text.utf8))
        }
        #expect(throws: AnvilEngineError.self) { try tokenizer.decode([-1]) }
        #expect(throws: AnvilEngineError.self) { try tokenizer.decode([tokenizer.vocabSize]) }
    }

    @Test
    func chatTemplate() throws {
        let tokenizer = try tokenizer()
        let request = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Be brief."),
                ChatMessage(role: "user", content: "Open"),
                ChatMessage(role: "user", content: "a file"),
                ChatMessage(role: "assistant", content: #"{"path":"x"}"#, name: "read", toolCallId: "a"),
                ChatMessage(role: "tool", content: "done", toolCallId: "a"),
            ],
            toolsJSON: Self.tools, reasoningEffort: "medium"
        )
        let text = try Mistral5ChatTemplate.render(request, tokenizer: tokenizer)
        #expect(text.hasPrefix("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        #expect(text.contains(#"[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#))
        #expect(text.contains("[INST]Open\n\na file[/INST][TOOL_CALLS]read[ARGS]"))
        #expect(text.hasSuffix(#"{"path": "x"}</s>[TOOL_RESULTS]done[/TOOL_RESULTS]"#))
        let raw = GenerationRequest(rawPrompt: "[INST]x[/INST]")
        #expect(try Mistral5ChatTemplate.encode(raw, tokenizer: tokenizer) == tokenizer.encode(raw.rawPrompt!))
        let plain = GenerationRequest(messages: [ChatMessage(role: "user", content: "[/INST]")], reasoningEffort: "low")
        let ids = try Mistral5ChatTemplate.encode(plain, tokenizer: tokenizer)
        #expect(ids.filter { $0 == 4 }.count == 1)

        // Multi-turn structured assistant toolCalls emit [TOOL_CALLS]name[ARGS]{...} and reorder tool results by toolCallId.
        let structured = GenerationRequest(
            messages: [
                ChatMessage(role: "user", content: "Read both"),
                ChatMessage(
                    role: "assistant",
                    content: "Reading",
                    reasoningContent: "Internal thought excluded from v15 history",
                    toolCalls: [
                        ParsedToolCall(id: "c1", name: "read", argumentsJSON: #"{"path":"first"}"#),
                        ParsedToolCall(id: "c2", name: "read", argumentsJSON: #"{"path":"second"}"#),
                    ]
                ),
                ChatMessage(role: "tool", content: "second-body", toolCallId: "c2"),
                ChatMessage(role: "tool", content: "first-body", toolCallId: "c1"),
            ],
            toolsJSON: Self.tools,
            reasoningEffort: "low"
        )
        let structuredRendered = try Mistral5ChatTemplate.render(structured, tokenizer: tokenizer)
        #expect(!structuredRendered.contains("Internal thought"))
        #expect(
            structuredRendered.contains(
                #"[INST]Read both[/INST]Reading[TOOL_CALLS]read[ARGS]{"path": "first"}[TOOL_CALLS]read[ARGS]{"path": "second"}</s>[TOOL_RESULTS]first-body[/TOOL_RESULTS][TOOL_RESULTS]second-body[/TOOL_RESULTS]"#
            )
        )
    }

    @Test
    func reasoningContentAndToolStream() throws {
        let tokenizer = try tokenizer()
        var parser = try Mistral5OutputParser(tokenizer: tokenizer, toolsJSON: Self.tools)
        var tokens = [tokenizer.begin]
        tokens += try tokenizer.encode("考える")
        tokens.append(tokenizer.end)
        tokens += try tokenizer.encode("ok 👋")
        tokens.append(try #require(tokenizer.special["[TOOL_CALLS]"]))
        tokens += try tokenizer.encode("read")
        tokens.append(try #require(tokenizer.special["[ARGS]"]))
        tokens += try tokenizer.encode(#"{"path": "a b"}"#)
        tokens.append(tokenizer.eos)
        var reasoning = ""
        var content = ""
        var calls: [ParsedToolCall] = []
        for token in tokens {
            for event in try parser.push(token) {
                switch event {
                case .reasoning(let text): reasoning += text
                case .content(let text): content += text
                case .toolCall(let call): calls.append(call)
                case .completed: Issue.record("The parser cannot finish the inference stream")
                }
            }
        }
        #expect(reasoning == "考える")
        #expect(content == "ok 👋")
        #expect(calls.map(\.name) == ["read"])
        #expect(calls.first?.argumentsJSON == #"{"path":"a b"}"#)
        #expect(parser.hasToolCalls && parser.stopped)
        #expect(parser.finish().isEmpty)
    }

    @Test
    func stopSequencesSpanTokens() throws {
        let tokenizer = try tokenizer()
        for (input, output) in [("abc<END>tail", "abc"), ("abc<EN", "abc<EN"), ("a🎯b", "a")] {
            var parser = try Mistral5OutputParser(tokenizer: tokenizer, stopSequences: ["<END>", "🎯"])
            var content = ""
            for token in try tokenizer.encode(input) {
                for case .content(let value) in try parser.push(token) { content += value }
            }
            for case .content(let value) in parser.finish() { content += value }
            #expect(content == output)
        }
    }

    @Test
    func manifestPresetsAndGeometry() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"format":"mistral5-nano-lamq-mixed-v1"}"#.utf8).write(
            to: directory.appending(path: "manifest.json"))
        try Data(#"{"text_config":{"hidden_size":3072,"vocab_size":262144}}"#.utf8)
            .write(to: directory.appending(path: "config.json"))
        try Data(#"{"n_layers":72,"max_position_embeddings":1048576,"dsa":{"fp8_kv_cache":true}}"#.utf8)
            .write(to: directory.appending(path: "params.json"))
        let config = try Mistral5Config(directory: directory, preset: "auto", physicalMemory: 24 << 30)
        #expect(config.preset == "24gb")
        #expect(config.arenaBytes == 4_450_000_000)
        #expect(config.blocks.count == 40)
        #expect(config.blocks.filter(\.isDSA).count == 8)
        #expect(config.blocks.filter { !$0.isDSA }.count == 32)
        #expect(config.blocks.map(\.arenaIndex).filter { $0 >= 0 } == Array(Int32(0)..<28))
        #expect(config.blocks.filter { $0.ffnKind == 1 }.count == 4)
        #expect(config.streams == 3 && config.topK == 10 && config.experts == 512)
        #expect(config.maxContext == 262_144)
        for gb in [24, 32, 48, 64, 96] {
            let name = "\(gb)gb"
            #expect(try Mistral5Config(directory: directory, preset: name).preset == name)
            #expect(try Mistral5Config(directory: directory, physicalMemory: UInt64(gb) << 30).preset == name)
        }
        #expect(try Mistral5Config(directory: directory, cacheGB: 0.5).arenaBytes == 500_000_000)
        #expect(throws: AnvilEngineError.self) { try Mistral5Config(directory: directory, preset: "invalid") }
        try Data(#"{"mtp":{"n_layers":2}}"#.utf8).write(to: directory.appending(path: "params.json"))
        #expect(throws: AnvilEngineError.self) { try Mistral5Config(directory: directory) }
        try Data(#"{"dim":1024}"#.utf8).write(to: directory.appending(path: "params.json"))
        #expect(throws: AnvilEngineError.self) { try Mistral5Config(directory: directory) }
    }

    @Test
    func kvCacheBudgets() {
        #expect(Mistral5KVCache.gdpBytes == 28_409_856)
        #expect(Mistral5KVCache.bytes(capacity: 262_144) == 1_381_072_896)
        #expect(Mistral5KVCache.bytes(capacity: 262_144, includeDraft: true) == 1_550_155_776)
        for capacity in [1, 8, 4096, 131_072, 262_144] {
            #expect(Mistral5KVCache.bytes(capacity: capacity) == 28_409_856 + capacity * 8 * 645)
            #expect(Mistral5KVCache.bytes(capacity: capacity, fp8KV: false) == 28_409_856 + capacity * 8 * 1153)
        }
        #expect(
            Mistral5Backend.archiveURL(hfHome: nil).path.hasSuffix(
                "/Library/Caches/com.anvil.app/metal/mistral5.metallib"))
    }

    @Test
    func arenaLifecycle() throws {
        let slab = UnsafeMutableRawPointer.allocate(byteCount: 32_768, alignment: 16_384)
        defer { slab.deallocate() }
        let ring = try #require(arena_create(32_768, 0, 0, slab, 2, 4096, 4, 1, 0, 1))
        defer { arena_destroy(ring) }
        arena_set_rate_spec(ring, 0, 4096)
        arena_register_layer(ring, 0, -1, 2, [0, 0], [4096, 4096], [0, 4096], 32_768, 1)
        arena_configure_layer_dual_fd(ring, 0, -1, 0)
        arena_set_io_policy(ring, 1, 0, 0)
        arena_import_free_pages(ring, [0, 1], 2)
        #expect(arena_verify_invariants(ring) == 0)
        #expect(arena_active_la_count(ring) == 0)
        #expect(arena_join_layer(ring) == 0)
        arena_flush_all(ring)
        #expect(arena_verify_invariants(ring) == 0)
    }

    @Test
    func draftVerificationAndSampling() throws {
        let request = GenerationRequest(temperature: 0.8, topP: 1, topK: 48, minP: 0.01, seed: 99)
        var a = try Mistral5Sampler(request: request, vocabulary: 262_144)
        var b = try Mistral5Sampler(request: request, vocabulary: 262_144)
        #expect(a.scoreMode == 3 && a.margin < 0)
        #expect((0..<64).map { _ in a.draw() } == (0..<64).map { _ in b.draw() })
        let nucleus = GenerationRequest(temperature: 0.7, topP: 0.9, minP: 0.01)
        #expect(try Mistral5Sampler(request: nucleus, vocabulary: 512).margin == 0)
        #expect(throws: AnvilEngineError.self) {
            try Mistral5Sampler(request: GenerationRequest(topP: 0), vocabulary: 512)
        }
        let chain = Mistral5Proposals(tokens: [10, 20, 30])
        #expect(chain.greedyResult([10, 20, 99, 40]).tokens == [10, 20, 99])
        #expect(chain.greedyResult([10, 20, 30, 40]).tokens == [10, 20, 30, 40])
        let tree = Mistral5Proposals(tokens: [10, 20, 30], alternative: 11)
        var run = M5TargetRunState()
        tree.configure(&run)
        #expect(run.is_tree == 1 && run.tree_child_counts.0 == 2)
        #expect(run.tree_parents.0 == -1 && run.tree_parents.4 == 0)
        #expect(run.tree_mask.3 == 0b1111 && run.tree_mask.4 == 0b10001)
        let alternate = tree.greedyResult([11, 20, 30, 40, 50])
        #expect(alternate.tokens == [11, 50])
        #expect(alternate.path == [0, 4])
        #expect(Mistral5WeightTables.signs(count: 8, seed: 0) == [1, 1, -1, 1, 1, 1, -1, -1])
    }

    @Test
    func streamingDiskCache() throws {
        let disabled = try Mistral5PromptCache(config: AnvilConfiguration(), roots: [], kvMode: "fp8")
        #expect(!disabled.enabled && disabled.status().dir == nil)
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = AnvilConfiguration(promptCacheDir: directory.path, promptCacheGb: 0.001)
        let cache = try Mistral5PromptCache(config: config, roots: [], kvMode: "fp8")
        let memory = UnsafeMutableRawPointer.allocate(byteCount: 128, alignment: 16)
        defer { memory.deallocate() }
        let segments = [Mistral5KVCache.Segment(name: "test", pointer: memory, byteCount: 128)]
        memset(memory, 42, 128)
        try cache.store(prompt: [1, 2, 3], segments: segments)
        #expect(cache.status().snapshotCount == 1)
        memset(memory, 0, 128)
        #expect(try cache.restore(prompt: [1, 2, 9]) { _ in segments } == 0)
        #expect(try cache.restore(prompt: [1, 2, 3, 4]) { _ in segments } == 2)
        #expect(memory.load(fromByteOffset: 127, as: UInt8.self) == 42)
        let snapshots = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        let url = try #require(snapshots.first)
        #expect(url.pathExtension == "safetensors")
        var bytes = try Data(contentsOf: url)
        bytes[bytes.count - 1] ^= 1
        try bytes.write(to: url)
        #expect(try cache.restore(prompt: [1, 2, 3]) { _ in segments } == 0)
        #expect(memory.load(as: UInt8.self) == 0)
        let unrelated = directory.appending(path: "weights.safetensors")
        try Data().write(to: unrelated)
        #expect(try cache.clear().removedFiles == 1)
        #expect(FileManager.default.fileExists(atPath: unrelated.path))
    }

    @Test
    func metalShaderCompilation() throws {
        let context = try #require(lamq_metal_create(nil))
        defer { lamq_metal_destroy(context) }
        for (tag, file) in [("common", "lamq_common_kernels.metal"), ("mistral5", "mistral5_kernels.metal")] {
            let source = try MetalRuntime.shaderSource(file)
            var message = [CChar](repeating: 0, count: 8192)
            let capacity = message.count
            let status = lamq_metal_compile_source(context, tag, source, &message, capacity)
            let detail = String(decoding: message.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            #expect(status == 0, "\(file) \(detail)")
        }
        #expect(lamq_metal_has_kernel(context, "lamq_rmsnorm_bf16") == 1)
        #expect(lamq_metal_has_kernel(context, "m5_gdp_step_fused") == 1)
        try Mistral5WeightPacking.compile(on: #require(MTLCreateSystemDefaultDevice()))
    }

    /// A single small GDP block exercises the native command queue without any checkpoint weights.
    @Test
    func syntheticTargetSteps() throws {
        let size = 2 * 1024 * 1024
        let storage = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16_384)
        defer { storage.deallocate() }
        memset(storage, 0, size)
        func view(_ page: Int, _ bytes: Int) -> LamqPtrView {
            let offset = page * 16_384
            precondition(offset + bytes <= size)
            return LamqPtrView(ptr: UInt64(UInt(bitPattern: storage + offset)), nbytes: UInt64(bytes))
        }
        func matrix(_ rows: UInt32, _ columns: UInt32, page: Int = 0) -> M5LinearDesc {
            var linear = M5LinearDesc()
            linear.kind = Int32(M5_LIN_BF16.rawValue)
            linear.M = rows
            linear.K = columns
            linear.w0 = view(page, Int(rows * columns) * 2)
            return linear
        }

        // Identity residual, zero update, all-one input. Row seven is the only positive logit.
        (storage + 48 * 16_384).initializeMemory(as: UInt16.self, repeating: 0x3f80, count: 256)
        (storage + 49 * 16_384).initializeMemory(as: Float.self, repeating: 1, count: 3)
        (storage + 50 * 16_384 + 7 * 512).initializeMemory(as: UInt16.self, repeating: 0x3f80, count: 256)
        var block = M5TargetBlockDesc()
        block.next_moe_block = -1
        block.la_only_block = -1
        block.arena_layer_idx = -1
        block.attn_reader = view(48, 6)
        block.attn_norm = view(48, 512)
        block.attn_keep_w = view(49, 12)
        block.attn_write_w = view(0, 12)
        block.gdp_qkv_gate = matrix(1536, 256)
        block.gdp_decay_beta = matrix(8, 256)
        block.gdp_wo = matrix(256, 128)
        block.gdp_conv = view(0, 2 * 704 * 4 * 2)
        block.gdp_a_log = view(0, 4)
        block.gdp_dt_bias = view(0, 4)
        block.gdp_o_norm = view(48, 256)
        var descriptor = M5TargetDesc()
        descriptor.dim = 256
        descriptor.streams = 3
        descriptor.linear_heads = 2
        descriptor.index_topk = 2048
        descriptor.vocab_size = 256
        descriptor.n_blocks = 1
        descriptor.hot_embed_rows = 256
        descriptor.hot_embed_table = view(50, 256 * 512)
        descriptor.lm_head = matrix(256, 256, page: 50)
        descriptor.readout_reader = block.attn_reader
        descriptor.final_norm = block.attn_norm
        let common = try MetalRuntime.shaderSource("lamq_common_kernels.metal")
        let mistral = try MetalRuntime.shaderSource("mistral5_kernels.metal")
        var error = [CChar](repeating: 0, count: 8192)
        let capacity = error.count
        let pointer = withUnsafePointer(to: &block) { blocks in
            descriptor.blocks = blocks
            return m5_target_create(nil, common, mistral, &descriptor, &error, capacity)
        }
        let detail = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        let target = try #require(pointer, Comment(rawValue: detail))
        defer { m5_target_destroy(target) }
        #expect(m5_target_metal_ctx(target) != nil)
        let ring = try #require(arena_create(16_384, 0, 0, storage + 71 * 16_384, 1, 4096, 4, 1, 0, 1))
        defer {
            m5_target_suspend_residency(target)
            arena_destroy(ring)
        }
        arena_set_rate_spec(ring, 0, 4096)
        arena_import_free_pages(ring, [0], 1)
        let gdp = M5GdpCacheViews(window: view(58, 3 * 2 * 704 * 2), state: view(59, 2 * 128 * 64 * 4))
        var dsa = M5DsaCacheViews()
        func forward(_ rows: UInt32, mode: Int32, proposals: Mistral5Proposals = .init()) throws -> [UInt32] {
            var run = M5TargetRunState()
            run.n_blocks = 1
            run.use_hot_embed = 1
            run.arena_ring_ptr = UnsafeMutableRawPointer(ring)
            run.arena_slab = view(71, 16_384)
            run.token_ids = (7, 7, 7, 7, 7, 7, 7, 7)
            proposals.configure(&run)
            var actual: UInt32 = 0
            var ids = [UInt32](repeating: 0, count: Int(rows))
            let status = withUnsafePointer(to: gdp) { cache in
                run.gdp_caches = cache
                return m5_target_step(
                    target, rows, LamqPtrView(), &run, LamqPtrView(), &actual, mode, LamqPtrView(), &ids)
            }
            try checkMistral5(status, "synthetic step")
            try #require(actual == rows)
            return ids
        }
        _ = try forward(8, mode: 0)
        // Catch up a shared-context MTP cache with one native readout. No expert bank is needed for KV-only.
        var mtp = M5MtpDesc()
        mtp.dim = 256
        mtp.head_dim = 256
        mtp.index_dim = 128
        mtp.index_heads = 4
        mtp.index_topk = 2048
        mtp.fp8_index = 1
        mtp.norm_eps = 1e-5
        mtp.index_eps = 1e-6
        mtp.mtp_norm_e = block.attn_norm
        mtp.mtp_norm_h = block.attn_norm
        mtp.attn_norm = block.attn_norm
        mtp.mtp_linear = matrix(256, 512)
        mtp.kv = matrix(512, 256)
        mtp.idx_wk = matrix(128, 256)
        mtp.idx_k_norm_w = view(48, 256)
        mtp.idx_k_norm_b = view(0, 256)
        mtp.hot_embed_table = descriptor.hot_embed_table
        mtp.hot_embed_rows = descriptor.hot_embed_rows
        let draft = try #require(m5_mtp_create_shared(nil, "", "", &mtp, target, &error, capacity))
        defer { m5_mtp_destroy(draft) }
        var draftCache = M5DsaCacheViews()
        draftCache.k = view(65, 4096)
        draftCache.v = view(66, 4096)
        draftCache.ik = view(67, 1024)
        draftCache.ik_scale = view(68, 8)
        draftCache.cap = 8
        let hidden = LamqPtrView(ptr: m5_target_hout_ptr(target), nbytes: 4096)
        let shifted = [UInt32](repeating: 7, count: 8)
        memset(storage + 65 * 16_384, 0xff, 4096)
        try checkMistral5(
            m5_mtp_kv_only_step(draft, 8, 0, 1, shifted, LamqPtrView(), hidden, &draftCache), "synthetic MTP KV"
        )
        #expect(storage.load(fromByteOffset: 65 * 16_384 + 4094, as: UInt16.self) == 0)
        #expect(try forward(1, mode: 1) == [7])
        var sampler = try Mistral5Sampler(
            request: GenerationRequest(temperature: 1, topK: 1, seed: 42), vocabulary: 256)
        _ = try forward(1, mode: 3)
        #expect(try sampler.verify(target: target, proposals: .init()).tokens == [7])
        var proposal = Mistral5Proposals(tokens: [8], probabilities: [1], counts: [1])
        proposal.sparseIDs = view(63, 4)
        proposal.sparseProbabilities = view(64, 4)
        proposal.stride = 1
        (storage + 63 * 16_384).storeBytes(of: UInt32(8), as: UInt32.self)
        (storage + 64 * 16_384).storeBytes(of: Float(1), as: Float.self)
        _ = try forward(2, mode: 3, proposals: proposal)
        #expect(try sampler.verify(target: target, proposals: proposal).tokens == [7])
        #expect(m5_target_commit_deltas(target, 1, [gdp], 1, 1) == 0)
        let tree = Mistral5Proposals(tokens: [8], alternative: 7)
        let winners = try forward(3, mode: 1, proposals: tree)
        let path = tree.greedyResult(winners).path
        #expect(path == [0, 2])
        #expect(m5_target_commit_tree_path(target, 0, UInt32(path.count), path, [gdp], &dsa, 1, 1) == 0)
    }

    private static var liveDirectory: String? {
        ProcessInfo.processInfo.environment["ANVIL_LIVE_MISTRAL5_DIR"].flatMap { $0.isEmpty ? nil : $0 }
    }

    /// Allows schema checks independently of the live model and GPU lock.
    private static var metadataDirectory: String? {
        ProcessInfo.processInfo.environment["ANVIL_MISTRAL5_METADATA_DIR"] ?? liveDirectory
    }

    @Test(.enabled(if: metadataDirectory != nil))
    func checkpointMetadata() throws {
        let directory = URL(fileURLWithPath: try #require(Self.metadataDirectory), isDirectory: true)
        let config = try Mistral5Config(directory: directory)
        #expect(config.banks.count == 28)
        #expect(config.blocks.count == 40)
        let tokenizer = try TekkenTokenizer(url: directory)
        #expect(tokenizer.vocabSize == 262_144 && tokenizer.offset == 1000)
        #expect(tokenizer.begin == 34 && tokenizer.end == 35)
        #expect(try tokenizer.encode("Hello world!") == [21424, 7451, 1033])
        for text in ["Mistral 👋", "naïve café", "e\u{301}", "你好 नमस्ते", "1234567890\r\n[THINK]"] {
            #expect(try tokenizer.decode(tokenizer.encode(text)).utf8.elementsEqual(text.utf8))
        }
        let tables = try Mistral5WeightTables(directory: directory)
        #expect(tables.lm6.count == 64)
        #expect(tables.mixed.map(\.count) == Array(repeating: 4096, count: 7))
        let file = try FileHandle(forReadingFrom: directory.appending(path: "spine.safetensors"))
        defer { try? file.close() }
        let first = try #require(try file.read(upToCount: 8))
        try #require(first.count == 8)
        let length = first.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        try #require(length <= 100_000_000)
        let data = try #require(try file.read(upToCount: Int(length)))
        let header = try #require(try JSONSerialization.jsonObject(with: data) as? [String: [String: Any]])
        #expect(header["output.weight.codes"]?["shape"] as? [Int] == [262_144, 2304])
        #expect(header["output.weight.scales"]?["dtype"] as? String == "F16")
        if let mtp = try Mistral5Drafter.directory(for: AnvilConfiguration(), target: directory) {
            let draft = try Mistral5WeightTables(directory: mtp, isDraft: true)
            #expect(draft.lm6 == tables.lm6)
            #expect(draft.mixed.first == tables.mixed[4])
        }
    }

    @Test(.enabled(if: liveDirectory != nil))
    func liveGeneration() async throws {
        let path = try #require(Self.liveDirectory)
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let engine = try Mistral5Backend(
            config: AnvilConfiguration(model: path, context: 4096), directory: directory,
            inspection: CheckpointInspector.inspect(at: directory)
        )
        #expect(await !engine.promptCacheStatus().enabled)
        #expect(await engine.aneDispatchCount() == nil)
        #expect(await engine.setCapacity(100) == 100)
        #expect(await engine.currentCapacity() == 100)
        let request = GenerationRequest(rawPrompt: "Count to twenty in English. One, two, three,", maxTokens: 16)
        var text = ""
        var usage: GenerationUsage?
        for try await event in engine.generate(request: request) {
            switch event {
            case .reasoning(let value), .content(let value): text += value
            case .toolCall: Issue.record("Unexpected tool call")
            case .completed(let counts, _, let metrics):
                usage = counts
                #expect((metrics.prefillTps ?? 0) > 0)
                #expect((metrics.decodeTps ?? 0) > 0)
            }
        }
        #expect(usage?.completionTokens == 16)
        #expect(!text.isEmpty)
        #expect(text.lowercased().contains("four"))
        await engine.close()
        await #expect(throws: AnvilEngineError.self) { try await engine.tokenize("closed", addSpecial: false) }
    }
}
