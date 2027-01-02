import AnvilCore
import CAnvilGlimmer
import Foundation
import Testing

@testable import AnvilEngine

@Suite(.serialized)
struct GlimmerEngineTests {
    @Test
    func compilerCacheLocations() {
        let defaults = GlimmerCompilationCache(hfHome: nil)
        let root = URL.cachesDirectory.appending(path: "com.anvil.app")
        #expect(defaults.metal.path == root.appending(path: "metal").path)
        #expect(defaults.ane.path == root.appending(path: "ane").path)
        let home = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let custom = GlimmerCompilationCache(hfHome: home.path)
        #expect(custom.metal.path == home.appending(path: "anvil/metal").path)
        #expect(custom.ane.path == home.appending(path: "anvil/ane").path)
    }

    @Test
    func vocabularyPromotesRecentTokensAndExpiresBursts() {
        var shortlist = Array(repeating: false, count: 600)
        shortlist[0] = true
        let prompt = Array(1...513) + [2, 0, 0, 0, 0, 0, 0]
        var vocabulary = GlimmerDraftVocabulary(shortlist: shortlist, prompt: prompt)
        #expect(vocabulary.tier == 0)
        #expect(vocabulary.extras.count == 512)
        #expect(vocabulary.extras.last == 2)
        #expect(!vocabulary.extras.contains(1))
        vocabulary.observe(1)
        #expect(vocabulary.extras.first == 1)
        for _ in 0..<6 {
            #expect(vocabulary.tier == 1)
            vocabulary.observe(1)
        }
        #expect(vocabulary.tier == 0)
        #expect(Set(vocabulary.extras).count == 512)
        let suffix = GlimmerDraftVocabulary(shortlist: shortlist, prompt: [4, 4, 0])
        #expect(suffix.tier == 1)
        #expect(suffix.extras == [4])
    }

    /// Mimics priority-ordered Metal rows with a sibling preceding its cousin.
    private func treeRows() -> [Float] {
        var rows = [Float](repeating: 0, count: 128)
        rows[0] = 6
        for (i, parent) in [0, 0, 0, 1, 2, 4].enumerated().dropFirst() {
            rows[i * 8] = Float(parent)
            rows[i * 8 + 1] = Float(100 + i)
            rows[i * 8 + 3] = 0.6
            rows[i * 8 + 4] = 1
            rows[i * 8 + 5] = -1
        }
        return rows
    }

    @Test
    func treeFollowsSiblingAndTruncatesAtStop() throws {
        let tree = try GlimmerTree(anchor: 99, rows: treeRows(), width: 16, vocab: 512)
        #expect(tree.branched)
        #expect(tree.nodes.map(\.token) == [99, 101, 103, 102, 104, 105])
        var args = GlimmerForwardArgs()
        tree.configure(&args)
        #expect(args.has_tree_mask == 1)
        let masks = withUnsafeBytes(of: args.tree_mask) { Array($0.bindMemory(to: UInt16.self).prefix(6)) }
        let offsets = withUnsafeBytes(of: args.tree_pos_offsets) { Array($0.bindMemory(to: UInt16.self).prefix(6)) }
        #expect(masks == [1, 3, 7, 9, 25, 57])
        #expect(offsets == [0, 1, 2, 1, 2, 3])
        let winners: [UInt32] = [102, 103, 1, 104, 105, 300]
        let result = try tree.follow(winners, vocab: 512, stops: [])
        #expect(result.path == [0, 3, 4, 5])
        #expect(result.tokens == [102, 104, 105, 300])
        let stop = try tree.follow(winners, vocab: 512, stops: [104])
        #expect(stop.path == [0, 3])
        #expect(stop.tokens == [102, 104])
        let miss = try tree.follow([400], vocab: 512, stops: [])
        #expect(miss.path == [0])
        #expect(miss.tokens == [400])
    }

    @Test
    func rejectsMalformedTree() {
        for (offset, value) in [(0, Float(17)), (8, 1), (9, 512), (11, .nan), (12, -0.1)] {
            var rows = treeRows()
            rows[offset] = value
            #expect(throws: AnvilEngineError.self) {
                try GlimmerTree(anchor: 0, rows: rows, width: 16, vocab: 512)
            }
        }
    }

    @Test
    func calibratedTreeUsesFullBudgetAndVisitedEdges() throws {
        let policy = GlimmerDraftPolicy(prompt: [1, 2, 3, 4, 5, 1, 2, 3], shortlist: [])
        let cfg = policy.configuration(depth: 15, k: 16, width: 16, stops: [77, 66], bits: 4, sparse: 8192)
        #expect(cfg.count == 128)
        #expect(Array(cfg.prefix(6)) == [15, 16, 15, 2, 5, 2])
        #expect(Array(cfg[97...101]) == [4, 5, 1, 2, 3])
        #expect(Array(cfg[112...113]) == [66, 77])
        #expect(Float(bitPattern: cfg[96]) > Float(bitPattern: cfg[82]))
        let tiled = GlimmerDraftPolicy(prompt: Array(repeating: 1, count: 257), shortlist: [])
        let costs = tiled.configuration(depth: 7, k: 16, width: 16, stops: [], bits: 8, sparse: 0, useRingTiles: true)
        #expect(Array(costs.prefix(4)) == [7, 16, 15, 2])
        #expect(costs[82] == costs[84])
        #expect(costs[85] == costs[88])
        #expect(costs[84] < costs[85])
        let tree = try GlimmerTree(anchor: 3, rows: treeRows(), width: 16, vocab: 512)
        let missed = try tree.follow([400], vocab: 512, stops: [])
        let prior = policy.theta
        for _ in 0..<7 { policy.observe(tree: tree, verified: missed) }
        #expect(policy.theta == prior)
        policy.observe(tree: tree, verified: missed)
        #expect(policy.theta[1] < prior[1])
        #expect(policy.theta.dropFirst(2) == prior.dropFirst(2))
    }

    @Test
    func samplingParametersAndSeed() throws {
        var a = try GlimmerSampler(request: GenerationRequest(temperature: 0.8, seed: 42), vocab: 512)
        var b = try GlimmerSampler(request: GenerationRequest(temperature: 0.8, seed: 42), vocab: 512)
        let draws = (0..<100).map { _ in a.draw() }
        #expect(draws == (0..<100).map { _ in b.draw() })
        #expect(draws.allSatisfy { (0..<1).contains($0) })
        for request in [
            GenerationRequest(temperature: .infinity), GenerationRequest(topP: -0.1),
            GenerationRequest(topK: -1), GenerationRequest(minP: 2),
        ] {
            #expect(throws: AnvilEngineError.self) { try GlimmerSampler(request: request, vocab: 512) }
        }
    }

    @Test(arguments: ["llama-gguf-v3", "unknown-custom-format"])
    func unsupportedLocalCheckpoint(format: String) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONEncoder().encode(["format": format]).write(to: directory.appending(path: "manifest.json"))
        do {
            _ = try await AnvilEngineFactory.load(config: AnvilConfiguration(model: directory.path))
            Issue.record("Unexpectedly loaded \(format)")
        } catch AnvilEngineError.unsupportedModel(let guidance) {
            #expect(guidance.contains(format))
        }
    }

    @Test(arguments: ["qwen4-packed-1", "mistral5-nano-lamq-v1"])
    func dispatchesQwen4AndMistral5NativeBackends(format: String) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONEncoder().encode(["format": format]).write(to: directory.appending(path: "manifest.json"))
        do {
            _ = try await AnvilEngineFactory.load(config: AnvilConfiguration(model: directory.path))
            Issue.record("Unexpectedly loaded empty synthetic \(format)")
        } catch AnvilEngineError.unsupportedModel {
            Issue.record("Expected native dispatch for \(format), not unsupportedModel")
        } catch {
            // Expected manifest/weight validation error because the synthetic directory has no weights.
        }
    }

    @Test
    func m6N32AndCert4p1KernelsParity() throws {
        let runtime = try MetalRuntime(glimmerArchivePath: nil)
        guard let engine = runtime.glimmerEngine else {
            Issue.record("Missing native Glimmer engine")
            return
        }
        guard runtime.deviceName == "Apple M6", glimmer_engine_metal_language_version(engine) >= 410 else {
            return
        }
        for name in [
            "m6_stq_32_s4_m1", "m6_stq_32_s4_m8", "m6_stq_32_s4_m16",
            "m6_stq_s3_4_32_m1", "m6_stq_s3_4_32_m8", "m6_stq_s3_4_32_m16",
            "m6_cert4p1_affine_gather_nax16", "m6_cert4p1_affine_filter_s4_nax16", "m6_cert4p1_affine_full_s4_nax16",
            "lamq_df2_pack_cert4", "lamq_df2_cert4_reg_f32", "lamq_df2_cert4_full_reg_f32",
        ] {
            #expect(glimmer_engine_has_kernel(engine, name) == 1, "Missing M6 kernel \(name)")
        }

        // 1. Verify N=32 STQ PAIR1 M6 fast-path parity across T=1, T=8, T=16 on real Glimmer shape [4096 x 6656].
        let mStq = 4096
        let kStq = 6656
        let op = mStq / 32
        let it = kStq / 16
        let codesBuf = try runtime.allocate(byteCount: op * it * 2 * 16 * 4)
        let suhBuf = try runtime.allocate(byteCount: kStq * 2)
        let svhBuf = try runtime.allocate(byteCount: mStq * 2)
        let xBuf = try runtime.allocate(byteCount: 16 * kStq * 2)
        let y1Buf = try runtime.allocate(byteCount: mStq * 2)
        let y8Buf = try runtime.allocate(byteCount: 8 * mStq * 2)
        let y16Buf = try runtime.allocate(byteCount: 16 * mStq * 2)

        var seed: UInt32 = 0x1357_9BDF
        func nextU32() -> UInt32 {
            seed ^= seed &<< 13
            seed ^= seed &>> 17
            seed ^= seed &<< 5
            return seed
        }
        func bf16Bits(_ value: Float) -> UInt16 {
            UInt16(truncatingIfNeeded: value.bitPattern >> 16)
        }
        func bf16ToFloat(_ bits: UInt16) -> Float {
            Float(bitPattern: UInt32(bits) << 16)
        }

        let codesPtr = codesBuf.pointer.assumingMemoryBound(to: UInt32.self)
        for i in 0..<(op * it * 32) { codesPtr[i] = nextU32() }
        let suhPtr = suhBuf.pointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<kStq { suhPtr[i] = Float16(0.02 + Float(i % 7) * 0.003) }
        let svhPtr = svhBuf.pointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<mStq { svhPtr[i] = Float16(0.05 + Float(i % 5) * 0.01) }

        var xRow = [UInt16](repeating: 0, count: kStq)
        for i in 0..<kStq { xRow[i] = bf16Bits(Float(Int(i % 13) - 6) * 0.125) }
        let xPtr = xBuf.pointer.assumingMemoryBound(to: UInt16.self)
        for row in 0..<16 {
            for col in 0..<kStq { xPtr[row * kStq + col] = xRow[col] }
        }

        var stqDesc = GlimmerLinearDesc()
        stqDesc.kind = GLIMMER_LIN_STQ.rawValue
        stqDesc.M = UInt32(mStq)
        stqDesc.K = UInt32(kStq)
        stqDesc.aux = 32
        stqDesc.aux2 = UInt32((op << 16) | it)
        stqDesc.w0 = codesBuf.view
        stqDesc.w2 = suhBuf.view
        stqDesc.w3 = svhBuf.view

        #expect(glimmer_test_linear(engine, &stqDesc, 1, 0, xBuf.view, y1Buf.view) == 0)
        #expect(glimmer_test_linear(engine, &stqDesc, 8, 0, xBuf.view, y8Buf.view) == 0)
        #expect(glimmer_test_linear(engine, &stqDesc, 16, 0, xBuf.view, y16Buf.view) == 0)

        let y1 = y1Buf.pointer.assumingMemoryBound(to: UInt16.self)
        let y8 = y8Buf.pointer.assumingMemoryBound(to: UInt16.self)
        let y16 = y16Buf.pointer.assumingMemoryBound(to: UInt16.self)
        var maxDiff8: Float = 0
        var maxDiff16: Float = 0
        for i in 0..<mStq {
            let a = bf16ToFloat(y1[i])
            let b = bf16ToFloat(y8[i])
            let c = bf16ToFloat(y16[i])
            #expect(a.isFinite && b.isFinite && c.isFinite)
            maxDiff8 = max(maxDiff8, abs(a - b))
            maxDiff16 = max(maxDiff16, abs(a - c))
        }
        #expect(maxDiff8 < 0.05)
        #expect(maxDiff16 < 0.05)

        // 2. Verify Cert4p1 affine M6 NAX16 fast-path parity across T=1, T=4, T=16 on [64 x 6656].
        let mCert = 64
        let hiBuf = try runtime.allocate(byteCount: mCert * (kStq / 32 * 4) * 4)
        let loBuf = try runtime.allocate(byteCount: mCert * (kStq / 32) * 4)
        let scBuf = try runtime.allocate(byteCount: mCert * (kStq / 64) * 2)
        let biBuf = try runtime.allocate(byteCount: mCert * (kStq / 64) * 2)
        let r2Buf = try runtime.allocate(byteCount: mCert * 2)
        let c1Buf = try runtime.allocate(byteCount: mCert * 4)
        let c4Buf = try runtime.allocate(byteCount: 4 * mCert * 4)
        let c16Buf = try runtime.allocate(byteCount: 16 * mCert * 4)

        let hiPtr = hiBuf.pointer.assumingMemoryBound(to: UInt32.self)
        for i in 0..<(mCert * (kStq / 32 * 4)) { hiPtr[i] = nextU32() }
        let loPtr = loBuf.pointer.assumingMemoryBound(to: UInt32.self)
        for i in 0..<(mCert * (kStq / 32)) { loPtr[i] = nextU32() }
        let scPtr = scBuf.pointer.assumingMemoryBound(to: UInt16.self)
        let biPtr = biBuf.pointer.assumingMemoryBound(to: UInt16.self)
        for i in 0..<(mCert * (kStq / 64)) {
            scPtr[i] = bf16Bits(0.002 + Float(i % 7) * 0.0005)
            biPtr[i] = bf16Bits(-0.03 + Float(i % 5) * 0.002)
        }
        let r2Ptr = r2Buf.pointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<mCert { r2Ptr[i] = Float16(0.5) }

        var certDesc = GlimmerLinearDesc()
        certDesc.kind = GLIMMER_LIN_CERT4P1.rawValue
        certDesc.M = UInt32(mCert)
        certDesc.K = UInt32(kStq)
        certDesc.aux = 64
        certDesc.aux2 = 1 // affine
        certDesc.w0 = hiBuf.view
        certDesc.w1 = loBuf.view
        certDesc.w2 = scBuf.view
        certDesc.w3 = biBuf.view
        certDesc.w5 = r2Buf.view

        #expect(glimmer_test_linear(engine, &certDesc, 1, 1, xBuf.view, c1Buf.view) == 0)
        #expect(glimmer_test_linear(engine, &certDesc, 4, 1, xBuf.view, c4Buf.view) == 0)
        #expect(glimmer_test_linear(engine, &certDesc, 16, 1, xBuf.view, c16Buf.view) == 0)

        let c1 = c1Buf.pointer.assumingMemoryBound(to: Float.self)
        let c4 = c4Buf.pointer.assumingMemoryBound(to: Float.self)
        let c16 = c16Buf.pointer.assumingMemoryBound(to: Float.self)
        var maxCert4: Float = 0
        var maxCert16: Float = 0
        for i in 0..<mCert {
            #expect(c1[i].isFinite && c4[i].isFinite && c16[i].isFinite)
            maxCert4 = max(maxCert4, abs(c1[i] - c4[i]))
            maxCert16 = max(maxCert16, abs(c1[i] - c16[i]))
        }
        #expect(maxCert4 < 0.05)
        #expect(maxCert16 < 0.05)
    }

    private static var liveDirectory: String? {
        guard let path = ProcessInfo.processInfo.environment["ANVIL_LIVE_GLIMMER_DIR"],
            FileManager.default.fileExists(atPath: path)
        else { return nil }
        return path
    }

    @Test(.enabled(if: liveDirectory != nil))
    func liveGeneration() async throws {
        let path = try #require(Self.liveDirectory)
        let config = AnvilConfiguration(model: path, context: 4096, globalKv: "q4_0")
        let engine = try await AnvilEngineFactory.load(config: config)
        let status = await engine.promptCacheStatus()
        #expect(!status.enabled)
        let request = GenerationRequest(
            rawPrompt: "Count from one to twenty in English. One, two, three,",
            maxTokens: 16
        )
        var text = ""
        var metrics: RequestMetric?
        for try await event in engine.generate(request: request) {
            switch event {
            case .content(let chunk), .reasoning(let chunk):
                text += chunk
            case .toolCall:
                Issue.record("Unexpected tool call")
            case .completed(let usage, _, let measured):
                #expect(usage.completionTokens == 16)
                #expect(usage.cachedTokens == 0)
                #expect(usage.promptTokens == measured.promptTokens)
                metrics = measured
            }
        }
        let measured = try #require(metrics)
        #expect((measured.decodeTps ?? 0) > 0)
        #expect((measured.prefillTps ?? 0) > 0)
        #expect((measured.ttftMs ?? 0) > 0)
        #expect(!text.isEmpty)
        #expect(text.lowercased().contains("four"))
        print(
            "Glimmer \(engine.deviceName) \(engine.drafterName ?? "target only") \(measured) \(text.debugDescription)")
        await engine.close()
        await #expect(throws: AnvilEngineError.self) {
            try await engine.tokenize("closed", addSpecial: false)
        }
    }

    @Test(.enabled(if: liveDirectory != nil && ProcessInfo.processInfo.environment["ANVIL_LIVE_CACHE_DIR"] != nil))
    func sampledPrefillAndRestore() async throws {
        let path = try #require(Self.liveDirectory)
        let cacheRoot = try #require(ProcessInfo.processInfo.environment["ANVIL_LIVE_CACHE_DIR"])
        let directory = URL(fileURLWithPath: cacheRoot).appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = AnvilConfiguration(
            model: path, context: 4096, globalKv: "q8_0", promptCacheDir: directory.path, promptCacheGb: 0.125
        )
        let engine = try await AnvilEngineFactory.load(config: config)
        let request = GenerationRequest(
            rawPrompt: String(repeating: "One, two, three, four, five. ", count: 102) + "One, two,",
            maxTokens: 40, temperature: 0.7, topP: 0.95, topK: 64, seed: 1234
        )
        var outputs: [String] = []
        var prefillDispatches: Int?
        for hit in [false, true] {
            var output = ""
            var completed = false
            for try await event in engine.generate(request: request) {
                switch event {
                case .content(let chunk), .reasoning(let chunk):
                    output += chunk
                case .toolCall:
                    Issue.record("Unexpected tool call")
                case .completed(let usage, _, let metric):
                    completed = true
                    #expect(metric.cacheHit == hit)
                    #expect(usage.promptTokens >= 385)
                    #expect(usage.cachedTokens == (hit ? usage.promptTokens - 1 : 0))
                    print("Glimmer sampled \(metric) \(output.debugDescription)")
                }
            }
            #expect(completed)
            #expect(!output.isEmpty)
            outputs.append(output)
            let count = await engine.aneDispatchCount()
            if hit {
                #expect(count == prefillDispatches)
            } else {
                prefillDispatches = count
            }
        }
        #expect(outputs.first == outputs.last)
        let dispatches = await engine.aneDispatchCount()
        print("Glimmer ANE dispatches \(String(describing: dispatches))")
        #expect(try await engine.clearPromptCache().removedFiles == 1)
        #expect(await engine.promptCacheStatus().snapshotCount == 0)
        // Replay the complete prompt on the warm session after a cache hit.
        let warm = GenerationRequest(
            rawPrompt: request.rawPrompt, maxTokens: request.maxTokens, temperature: request.temperature,
            topP: request.topP, topK: request.topK, seed: request.seed, usePromptCache: false
        )
        var replay = ""
        for try await event in engine.generate(request: warm) {
            switch event {
            case .content(let chunk), .reasoning(let chunk): replay += chunk
            case .toolCall: Issue.record("Unexpected tool call")
            case .completed(let usage, _, let metric):
                #expect(usage.cachedTokens == 0)
                #expect(!metric.cacheHit)
                print("Glimmer warm prefill \(metric)")
            }
        }
        #expect(replay == outputs.first)
        #expect(await engine.promptCacheStatus().snapshotCount == 0)
        await engine.close()
    }

    /// Replays seeded min-p sampling across both linear and branching proposals.
    @Test(.enabled(if: liveDirectory != nil))
    func seededTreeReplay() async throws {
        let path = try #require(Self.liveDirectory)
        let config = AnvilConfiguration(model: path, context: 4096, globalKv: "q8_0")
        let engine = try await AnvilEngineFactory.load(config: config)
        let request = GenerationRequest(
            messages: [ChatMessage(role: "user", content: "write a clean rust lock free spsc ring buffer no dependencies")],
            maxTokens: 256, temperature: 0.6, minP: 0.05, seed: 42, usePromptCache: false
        )
        var responses = [String]()
        for _ in 0..<2 {
            var text = ""
            for try await event in engine.generate(request: request) {
                switch event {
                case .content(let delta), .reasoning(let delta): text += delta
                case .completed(let usage, _, _): #expect(usage.cachedTokens == 0)
                case .toolCall: Issue.record("Unexpected tool call")
                }
            }
            #expect(!text.isEmpty)
            responses.append(text)
        }
        await engine.close()
        #expect(Set(responses).count == 1)
    }

    @Test(.enabled(if: liveDirectory != nil && ProcessInfo.processInfo.environment["ANVIL_LIVE_LONG"] == "1"))
    func sparseAttentionAndSerialChat() async throws {
        let path = try #require(Self.liveDirectory)
        let config = AnvilConfiguration(
            model: path, context: 32_768, globalKv: "bf16", drafter: "none", anePrefill: "off"
        )
        let engine = try await AnvilEngineFactory.load(config: config)
        #expect(engine.drafterName == nil)
        // Cross both the 2,048-token sliding window and the 16,384-token sparse decode threshold.
        let filler = String(repeating: " red blue green yellow", count: 4200)
        let request = GenerationRequest(
            messages: [
                ChatMessage(role: "system", content: "Answer briefly."),
                ChatMessage(role: "user", content: filler + "\nWhat colour comes after red?"),
            ],
            maxTokens: 16, reasoningEffort: "low"
        )
        var text = ""
        var completed = false
        for try await event in engine.generate(request: request) {
            switch event {
            case .content(let chunk), .reasoning(let chunk): text += chunk
            case .toolCall: Issue.record("Unexpected tool call")
            case .completed(let usage, _, let metrics):
                completed = true
                #expect(usage.promptTokens > 16_384)
                #expect(usage.completionTokens > 1)
                #expect(!metrics.cacheHit)
                print("Glimmer serial chat \(metrics) \(text.debugDescription)")
            }
        }
        #expect(completed)
        #expect(!text.isEmpty)
        #expect(await engine.aneDispatchCount() == nil)
        await engine.close()
    }
}

extension GlimmerEngineTests {
    /// Forces a non-prefix DFS path across the ring boundary for each global KV format.
    @Test(.enabled(if: liveDirectory.map { FileManager.default.fileExists(atPath: "\($0)/dflash2/config.json") } == true))
    func liveTreeCompactionAcrossWrap() throws {
        let directory = URL(filePath: try #require(Self.liveDirectory), directoryHint: .isDirectory)
        let inspection = try CheckpointInspector.inspect(at: directory)
        let metal = GlimmerCompilationCache(hfHome: nil).metal
        try FileManager.default.createDirectory(at: metal, withIntermediateDirectories: true)
        let runtime = try MetalRuntime(glimmerArchivePath: metal.appending(path: "glimmer.metallib").path)
        let model = try GlimmerModel(directory: directory, format: inspection.format, runtime: runtime)
        let draft = try GlimmerDrafter(directory: directory.appending(path: "dflash2"), target: model)
        let start = 2 * model.config.slidingWindow - 2
        let parents = [0, 0, 0, 2, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13]
        let path = [0, 2, 3, 5, 7, 9, 11, 13, 15]
        let handoff = GlimmerHandoff(start: start, width: parents.count, path: path)
        var masks = [UInt16](repeating: 1, count: parents.count)
        for i in parents.indices.dropFirst() { masks[i] = masks[parents[i]] | (1 << i) }
        let depths = masks.map { UInt16($0.nonzeroBitCount - 1) }
        let tokens = parents.indices.map { UInt32(100 + $0) }
        var args = GlimmerForwardArgs()
        args.T = UInt32(tokens.count)
        args.start_pos = UInt32(start)
        args.save_rollback = 1
        args.tap_layer_mask = draft.tapMask
        args.tap_layout = 1
        args.has_tree_mask = 1
        withUnsafeMutableBytes(of: &args.tree_mask) { bytes in
            masks.withUnsafeBytes { bytes.copyBytes(from: $0) }
        }
        withUnsafeMutableBytes(of: &args.tree_pos_offsets) { bytes in
            depths.withUnsafeBytes { bytes.copyBytes(from: $0) }
        }
        withUnsafeMutableBytes(of: &args.token_ids) { bytes in
            tokens.withUnsafeBytes { bytes.copyBytes(from: $0) }
        }
        if let input = model.decodeInput {
            for (i, token) in tokens.enumerated() {
                try model.embeddings.copyRow(Int(token), to: input.pointer + i * model.config.hiddenSize * 2)
            }
            args.use_x_emb = 1
            args.x_emb = input.view
        }

        func row(_ plane: GlimmerCacheRegion, head: Int, index: Int) -> UnsafeMutableRawPointer {
            let slot = (start + index) % plane.capacity
            return plane.pointer + (head * plane.capacity + slot) * plane.bytesPerRow
        }
        func snapshot(_ plane: GlimmerCacheRegion, _ indices: [Int]) -> Data {
            var data = Data()
            for head in 0..<plane.heads {
                for i in indices {
                    data.append(Data(bytes: row(plane, head: head, index: i), count: plane.bytesPerRow))
                }
            }
            return data
        }

        let rejected = Array(path.count..<tokens.count)
        for bits in [4, 8, 0] {
            let cache = try GlimmerKVCache(model: model, capacity: start + tokens.count, bits: bits)
            try cache.bindForDecode()
            for plane in cache.regions where plane.ring {
                for head in 0..<plane.heads {
                    for i in tokens.indices {
                        memset(row(plane, head: head, index: i), Int32(0x20 + i + head), plane.bytesPerRow)
                    }
                }
            }
            let history = cache.regions.map { snapshot($0, rejected) }
            try checkGlimmer(glimmer_engine_forward(model.engine, cache.descriptor, &args), "tree verification")
            let selected = cache.regions.map { snapshot($0, path) }
            let taps = try #require(glimmer_engine_io_tapped_ptr(model.engine, UInt32(draft.taps.count)))
            let stride = draft.taps.count * model.config.hiddenSize * 2
            let packed = try runtime.allocate(byteCount: path.count * stride)
            for (i, source) in path.enumerated() {
                memcpy(packed.pointer + i * stride, taps + source * stride, stride)
            }
            if bits == 4 {
                let policy = GlimmerDraftPolicy(prompt: [100], shortlist: draft.shortlist)
                let tree = try draft.propose(
                    anchor: 100, width: 16, handoff: handoff, cache: cache, policy: policy, sparse: 0
                )
                #expect((2...16).contains(tree.nodes.count))
            } else {
                try draft.flush(handoff, cache: cache)
            }
            let committed = draft.regions.map { snapshot($0, Array(path.indices)) }
            try draft.append(position: start, count: path.count, packed: packed)
            for (i, plane) in draft.regions.enumerated() {
                #expect(snapshot(plane, Array(path.indices)) == committed[i], "Taps \(bits) \(plane.name)")
            }
            for (i, plane) in cache.regions.enumerated() {
                #expect(snapshot(plane, Array(path.indices)) == selected[i], "Compaction \(bits) \(plane.name)")
                if plane.ring {
                    #expect(snapshot(plane, rejected) == history[i], "Rollback \(bits) \(plane.name)")
                }
            }
        }
    }
}
