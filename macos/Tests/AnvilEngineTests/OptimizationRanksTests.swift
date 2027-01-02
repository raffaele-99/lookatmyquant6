import AnvilCore
import CAnvilMetalCore
import Darwin
import Foundation
import Testing

@testable import AnvilEngine

@Suite(.serialized)
struct OptimizationRanksTests {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    }

    // MARK: - Rank 4 (16 KiB F_NOCACHE Alignment) & Rank 9C (LZ4 Streaming)

    @Test
    func directIOFNoCacheMultiMegabyteRoundTrip() throws {
        let dir = temporaryDirectory()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(path: "aligned.bin")

        // 5 MiB + 12345 odd trailing bytes exercises multiple 4 MiB flushes, partial pages, and EOF remainder.
        let totalBytes = 5 * 1024 * 1024 + 12_345
        var expected = Data(count: totalBytes)
        expected.withUnsafeMutableBytes { raw in
            let ptr = raw.bindMemory(to: UInt8.self)
            for i in 0..<totalBytes {
                ptr[i] = UInt8((i &* 31 ^ (i >> 7)) & 0xFF)
            }
        }

        let wfd = open(file.path, O_WRONLY | O_CREAT | O_TRUNC, 0o600)
        #expect(wfd >= 0)
        _ = fcntl(wfd, F_NOCACHE, 1)
        let writer = try PromptCacheIO.DirectWriter(fd: wfd)
        try expected.withUnsafeBytes { raw in
            // Feed in irregular slice sizes to exercise staging buffer boundary splits.
            var off = 0
            var step = 7_919
            while off < raw.count {
                let take = min(step, raw.count - off)
                try writer.write(UnsafeRawBufferPointer(start: raw.baseAddress! + off, count: take))
                off += take
                step = (step * 3) % 131_071 + 513
            }
        }
        try writer.finish()
        close(wfd)
        #expect(writer.bytesWritten == totalBytes)

        let rfd = open(file.path, O_RDONLY)
        #expect(rfd >= 0)
        _ = fcntl(rfd, F_NOCACHE, 1)
        let reader = try PromptCacheIO.DirectReader(fd: rfd)
        let actual = try reader.readData(count: totalBytes)
        close(rfd)
        #expect(actual == expected)
    }

    @Test
    func promptCacheHeaderPageAlignedAndLZ4Compressed() throws {
        let dir = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let cache = try GlimmerPromptCache(
            config: AnvilConfiguration(promptCacheDir: dir.path),
            fingerprint: "lz4-align-test"
        )

        // 256 KiB structured compressible KV payload (> 64 KiB LZ4 threshold).
        let heads = 4
        let capacity = 128
        let bytesPerRow = 512
        let totalBytes = heads * capacity * bytesPerRow
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: totalBytes, alignment: 16_384)
        defer { buffer.deallocate() }
        for i in 0..<totalBytes {
            buffer[i] = UInt8((i / 64) & 0x3F)
        }

        let region = GlimmerCacheRegion(
            name: "global.0.k",
            pointer: buffer.baseAddress!,
            heads: heads,
            capacity: capacity,
            bytesPerRow: bytesPerRow,
            ring: false
        )
        let tokens = Array(1...capacity)
        try cache.store(tokens: tokens, regions: [region])

        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey])
        let snapshot = try #require(files.first(where: { $0.pathExtension == "safetensors" }))
        let fileData = try Data(contentsOf: snapshot)

        // 1. Header must be exact 16 KiB multiple so tensor payload starts on an Apple Silicon VM page boundary.
        let headerLen = fileData.withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
        #expect((8 + headerLen).isMultiple(of: PromptCacheIO.pageSize))

        // 2. Metadata must record lz4 compression and file must be dramatically smaller than 256 KiB raw.
        let jsonObj = try #require(
            try JSONSerialization.jsonObject(with: fileData[8..<(8 + headerLen)]) as? [String: Any]
        )
        let meta = try #require(jsonObj["__metadata__"] as? [String: String])
        #expect(meta["compression"] == "lz4")
        #expect(fileData.count < totalBytes / 2)

        // 3. Exact bit-for-bit restore.
        let expected = Data(bytes: buffer.baseAddress!, count: totalBytes)
        buffer.initializeMemory(as: UInt8.self, repeating: 0)
        let reopened = try GlimmerPromptCache(
            config: AnvilConfiguration(promptCacheDir: dir.path),
            fingerprint: "lz4-align-test"
        )
        let restored = try reopened.restore(prefixOf: tokens, regions: [region])
        #expect(restored == capacity)
        #expect(Data(bytes: buffer.baseAddress!, count: totalBytes) == expected)

        // 4. Bit-flip in compressed stream must be detected and rejected.
        var corrupted = fileData
        corrupted[8 + headerLen + 12] ^= 0xFF
        try corrupted.write(to: snapshot)
        buffer.initializeMemory(as: UInt8.self, repeating: 0)
        let reopenedCorrupt = try GlimmerPromptCache(
            config: AnvilConfiguration(promptCacheDir: dir.path),
            fingerprint: "lz4-align-test"
        )
        #expect(try reopenedCorrupt.restore(prefixOf: tokens, regions: [region]) == 0)
    }

    // MARK: - Rank 2 (KV Handoff Policy)

    @Test
    func kvHandoffCapacityRoundingHeadroom() {
        // Ensures Turn 1 allocates bounded growth headroom and respects context limits.
        let small = KVHandoffPolicy.allocationCapacity(needed: 500, contextLimit: 65_536, bytesPerToken: 4_096)
        #expect(small >= 500 && small <= 2_548)
        let capped = KVHandoffPolicy.allocationCapacity(needed: 70_000, contextLimit: 65_536, bytesPerToken: 4_096)
        #expect(capped == 65_536)
        #expect(KVHandoffPolicy.commonPrefixLength([1, 2, 3, 4], [1, 2, 3, 9]) == 3)
        #expect(KVHandoffPolicy.commonPrefixLength([1, 2], [9, 2]) == 0)
    }

    // MARK: - Rank 3 (PromptLookup SA-IS + Online SAM + Duval + #6663 Normalization)

    @Test
    func promptLookupExactSAMDuvalAndToolNormalization() {
        // 1. Primary SA-IS over a 64-token prompt.
        let pattern = [101, 102, 103, 104, 105, 106, 107, 108]
        var prompt = Array(1...40)
        prompt.append(contentsOf: pattern)
        prompt.append(contentsOf: [201, 202, 203, 204])
        prompt.append(contentsOf: pattern.prefix(4))
        let lookup = PromptLookup(prompt: prompt)
        let matches = lookup.proposeMulti(limit: 4, minLen: 3, maxBranches: 2)
        #expect(matches.first?.span == [105, 106, 107, 108])
        #expect(matches.first?.fromNormalized == false)

        // 2. Online SAM picks up newly generated tokens not in the original prompt.
        lookup.push([900, 901, 902, 903, 904, 905, 900, 901, 902])
        let samMatches = lookup.proposeMulti(limit: 3, minLen: 3, maxBranches: 2)
        #expect(samMatches.first?.span == [903, 904, 905])

        // 3. Duval periodicity detects repeating suffix loops.
        let periodic = PromptLookup(prompt: [50, 51, 52, 50, 51, 52, 50, 51, 52])
        let dupMatches = periodic.proposeMulti(limit: 6, minLen: 3, maxBranches: 2)
        #expect(dupMatches.first?.span == [50, 51, 52, 50, 51, 52])

        // 4. `#6663` line-number stripping and JSON-escaped multiline extraction.
        let toolOutput = """
        Here is the file:
           10\tfunc computeSum(_ xs: [Int]) -> Int {
           11\t    var total = 0
           12\t    for x in xs { total += x }
           13\t    return total
           14\t}
        And tool JSON:
        {"content": "struct Widget {\\n    let id: Int\\n    let name: String\\n    let active: Bool\\n}"}
        """
        let blocks = PromptLookup.extractNormalizedBlocks(from: toolOutput)
        #expect(blocks.count >= 2)
        #expect(blocks[0].contains("func computeSum(_ xs: [Int]) -> Int {\n    var total = 0"))
        #expect(blocks[1].contains("struct Widget {\n    let id: Int\n    let name: String"))

        // Byte-level toy encoder proves normalized SA-IS matches clean output across line boundaries.
        let encode: (String) -> [Int] = { $0.utf8.map(Int.init) }
        let promptIds = encode(toolOutput + "\nfunc computeSum(_ xs:")
        let normLookup = PromptLookup(prompt: promptIds, promptText: toolOutput, encode: encode)
        let normMatches = normLookup.proposeMulti(limit: 32, minLen: 6, maxBranches: 2)
        let top = normMatches.first
        #expect(top != nil)
        #expect(top?.fromNormalized == true)
        let decoded = String(decoding: (top?.span ?? []).map(UInt8.init), as: UTF8.self)
        #expect(decoded.hasPrefix(" [Int]) -> Int {\n    var total"))

        // `proposeGraft` works through the normalized index across line breaks as well.
        let graft = normLookup.proposeGraft(nextToken: Int(UInt8(ascii: " ")), limit: 32, minLen: 6)
        let graftStr = String(decoding: (graft?.span ?? []).map(UInt8.init), as: UTF8.self)
        #expect(graftStr.hasPrefix("[Int]) -> Int {\n    var total"))
    }

    // MARK: - Rank 8 (Lossless Block Verification Exactness & Acceptance Gain on Live Metal GPU)

    @Test
    func blockVerificationExactDistributionAndHigherAcceptanceOnGPU() throws {
        let runtime = try MetalRuntime(glimmerArchivePath: nil)
        let V = 4
        let K = 2
        let T = K + 1

        // Construct a distribution where p_0(0)/q_0(0) = 0.5 < 1 and p_1(0)/q_1(0) = 2.0 > 1.
        // Standard Leviathan SD accepts (0, 0) with prob 0.5 * 1.0 = 0.5.
        // Block Verification has reach_2 = min(1, 0.5 * 2.0) = 1.0 -> accepts (0, 0) with prob 1.0,
        // while keeping the joint distribution P(X_0, X_1) EXACTLY equal to p_0(X_0) * p_1(X_1)!
        let pRows: [[Float]] = [
            [0.25, 0.55, 0.15, 0.05], // row 0 (position 0)
            [0.80, 0.10, 0.05, 0.05], // row 1 (position 1)
            [0.40, 0.30, 0.20, 0.10], // row 2 (bonus position 2)
        ]
        let qRows: [[Float]] = [
            [0.50, 0.25, 0.15, 0.10],
            [0.40, 0.30, 0.20, 0.10],
        ]

        let logitsBuf = try runtime.allocate(byteCount: T * V * MemoryLayout<Float>.stride, dynamic: true)
        let logitsPtr = logitsBuf.pointer.bindMemory(to: Float.self, capacity: T * V)
        for r in 0..<T {
            for v in 0..<V {
                logitsPtr[r * V + v] = logf(pRows[r][v])
            }
        }

        let qStride = 16
        let qIdsBuf = try runtime.allocate(byteCount: K * qStride * MemoryLayout<UInt32>.stride, dynamic: true)
        let qProbsBuf = try runtime.allocate(byteCount: K * qStride * MemoryLayout<Float>.stride, dynamic: true)
        let qIdsPtr = qIdsBuf.pointer.bindMemory(to: UInt32.self, capacity: K * qStride)
        let qProbsPtr = qProbsBuf.pointer.bindMemory(to: Float.self, capacity: K * qStride)
        for r in 0..<K {
            for v in 0..<V {
                qIdsPtr[r * qStride + v] = UInt32(v)
                qProbsPtr[r * qStride + v] = qRows[r][v]
            }
        }
        let qCnt: [UInt32] = [UInt32(V), UInt32(V)]

        var cfg = LamqSampleCfg(
            T: UInt32(T),
            V: UInt32(V),
            temp: 1.0,
            min_p: 0.0,
            top_p: 1.0,
            top_k: 0,
            flags: 0,
            n_parts: 1
        )

        // Part A: Deterministic check on pair (0, 0): reach_2 == 1.0 MUST accept both draft tokens for all u.
        var fixedProps: [UInt32] = [0, 0]
        var fixedQSel: [Float] = [qRows[0][0], qRows[1][0]]
        var fixedU: [Float] = [0.99, 0.99]
        var matches: UInt32 = 0
        var finalTok: UInt32 = 0
        let rcFixed = lamq_metal_verify_sampled_f32(
            runtime.context,
            &cfg,
            logitsBuf.view,
            UInt32(K),
            &fixedProps,
            &fixedQSel,
            1, // draft_mode == 1 -> Block Verification
            qCnt,
            UInt32(qStride),
            qIdsBuf.view,
            qProbsBuf.view,
            &fixedU,
            0.25,
            &matches,
            &finalTok
        )
        #expect(rcFixed == 0)
        #expect(matches == 2, "Block Verification must achieve reach_2 = 1.0 on (0,0) even when u_accept = 0.99")

        // Part B: Exact Monte Carlo joint distribution verification over 1,500 trials with seeded RNG.
        var rngState: UInt64 = 0xD1B5_4A32_D192_ED03
        func nextUniform() -> Float {
            rngState ^= rngState >> 12
            rngState ^= rngState << 25
            rngState ^= rngState >> 27
            let x = rngState &* 0x2545_F491_4F6C_DD1D
            return Float(x >> 40) / Float(1 << 24)
        }
        func drawCategorical(_ probs: [Float]) -> Int {
            let u = nextUniform()
            var acc: Float = 0
            for (i, p) in probs.enumerated() {
                acc += p
                if u < acc { return i }
            }
            return probs.count - 1
        }

        let trials = 1_500
        var marg0 = [Int](repeating: 0, count: V)
        var joint01 = [[Int]](repeating: [Int](repeating: 0, count: V), count: V)
        var totalAccepted = 0

        for _ in 0..<trials {
            let d0 = drawCategorical(qRows[0])
            let d1 = drawCategorical(qRows[1])
            var props: [UInt32] = [UInt32(d0), UInt32(d1)]
            var qSel: [Float] = [qRows[0][d0], qRows[1][d1]]
            var uAcc: [Float] = [nextUniform(), nextUniform()]
            let uFin = nextUniform()
            var m: UInt32 = 0
            var ft: UInt32 = 0
            let rc = lamq_metal_verify_sampled_f32(
                runtime.context,
                &cfg,
                logitsBuf.view,
                UInt32(K),
                &props,
                &qSel,
                1,
                qCnt,
                UInt32(qStride),
                qIdsBuf.view,
                qProbsBuf.view,
                &uAcc,
                uFin,
                &m,
                &ft
            )
            #expect(rc == 0)
            totalAccepted += Int(m)
            let x0: Int
            let x1: Int
            if m == 0 {
                x0 = Int(ft)
                // Draw x1 independently from p_1 to test full joint coupling (since step stops at pos 0).
                x1 = drawCategorical(pRows[1])
            } else if m == 1 {
                x0 = d0
                x1 = Int(ft)
            } else {
                x0 = d0
                x1 = d1
            }
            marg0[x0] += 1
            joint01[x0][x1] += 1
        }

        // Exactness check: marginal P(X_0) and joint P(X_0, X_1) match p_0 × p_1.
        for a in 0..<V {
            let emp0 = Double(marg0[a]) / Double(trials)
            let exp0 = Double(pRows[0][a])
            #expect(abs(emp0 - exp0) < 0.035, "Marginal mismatch at \(a): emp=\(emp0) exp=\(exp0)")
            for b in 0..<V {
                let emp = Double(joint01[a][b]) / Double(trials)
                let exp = Double(pRows[0][a] * pRows[1][b])
                #expect(abs(emp - exp) < 0.035, "Joint mismatch at (\(a),\(b)): emp=\(emp) exp=\(exp)")
            }
        }

        // Expected accepted tokens under standard Leviathan SD is:
        // alpha_0 = sum_x min(p_0(x), q_0(x)) = 0.25 + 0.25 + 0.15 + 0.05 = 0.70
        // alpha_1 = sum_x min(p_1(x), q_1(x)) = 0.40 + 0.10 + 0.05 + 0.05 = 0.60
        // E_std[matches] = 0.70 + 0.70 * 0.60 = 1.12.
        // Block Verification MUST strictly exceed E_std[matches] (analytic E_bv = 1.32!).
        let meanAccepted = Double(totalAccepted) / Double(trials)
        #expect(meanAccepted > 1.22, "Expected Block Verification meanAccepted > 1.22 (std=1.12), got \(meanAccepted)")
    }
}
