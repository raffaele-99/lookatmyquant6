import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Conditions the single MTP layer on the preceding target residual and the current input token.
final class Qwen4MTP: Qwen4DraftModel {
    private static let rowBytes = 8192 * MemoryLayout<UInt16>.stride

    private let engine: OpaquePointer
    private let weights: Qwen4Weights
    private let steering: Qwen4DraftWeights
    private let theta: Float
    private let lastHidden: ManagedMetalBuffer
    private var prefillWide: ManagedMetalBuffer?
    private weak var target: Qwen4KVCache?
    private(set) var alternate: Int?

    var regions: [Qwen4CacheRegion] {
        [Qwen4CacheRegion(name: "mtp.last_hidden", buffer: lastHidden)]
    }

    init(directory: URL, weights: Qwen4Weights) throws {
        let metadata = try Data(contentsOf: directory.appending(path: "manifest.json"))
        guard let manifest = try JSONSerialization.jsonObject(with: metadata) as? [String: Any],
            manifest["format"] as? String == "qwen4-mtp-1"
        else {
            throw AnvilEngineError.invalidManifest("Expected a qwen4-mtp-1 companion")
        }
        theta = Float(weights.config.mtpRopeTheta)
        engine = weights.engine
        self.weights = weights
        lastHidden = try weights.runtime.allocate(byteCount: Self.rowBytes)
        steering = try Qwen4DraftWeights(url: directory.appending(path: "steering.safetensors"), target: weights)
        var model = Q4MTPDesc()
        model.norm_emb = try steering.tensor("mtp.pre_fc_norm_embedding.weight", [2048], convertNorm: true)
        model.norm_hid = try steering.tensor("mtp.pre_fc_norm_hidden.weight", [8192], convertNorm: true)
        model.fc_emb = try steering.linear("mtp.fc_embedding", rows: 2048)
        model.fc_hid = try steering.linear("mtp.fc_hidden", rows: 2048)
        (model.layer, model.final_mixer) = try weights.mtpLayer(directory: directory, steering: steering.file)
        model.kv_idx_lin = model.layer.qsa_kv_idx_lin
        if weights.head.tail_n_mats > 0 {
            model.draft_stage_mats = weights.head.n_mats
            model.draft_stage_rows = weights.head.m1
            (model.draft_tail_mats, model.draft_tail_rows) = weights.head.draftTail(buckets: 10)
        }
        let result = q4_engine_bind_mtp(engine, &model)
        guard result == 0 else {
            q4_engine_unbind_mtp(engine)
            throw AnvilEngineError.metalInitializationFailed("Cannot bind MTP (\(result))")
        }
    }

    deinit { q4_engine_unbind_mtp(engine) }

    func prepare(cache: Qwen4KVCache) throws {
        _ = try cache.makeMTPCache(theta: theta)
        target = cache
        alternate = nil
    }

    func capture(_ args: inout Q4ForwardArgs) {
        args.wide_h_out = LamqPtrView(ptr: 0, nbytes: UInt64(args.T) * UInt64(Self.rowBytes))
    }

    func beginBatchedPrefill(maxChunk: Int) throws {
        guard maxChunk > 0 else { return }
        let needed = (maxChunk + 1) * Self.rowBytes
        if let existing = prefillWide, existing.byteLength >= needed { return }
        prefillWide = try weights.runtime.allocate(byteCount: needed, dynamic: true)
    }

    func configureBatchedPrefill(_ args: inout Q4PrefillArgs, count: Int) throws {
        let needed = (count + 1) * Self.rowBytes
        if prefillWide == nil || (prefillWide?.byteLength ?? 0) < needed {
            try beginBatchedPrefill(maxChunk: count)
        }
        guard let prefillWide else { throw AnvilEngineError.internalError("Missing MTP prefill capture buffer") }
        prefillWide.pointer.copyMemory(from: lastHidden.pointer, byteCount: Self.rowBytes)
        args.wide_h_out = LamqPtrView(
            ptr: prefillWide.view.ptr + UInt64(Self.rowBytes),
            nbytes: UInt64(count * Self.rowBytes)
        )
    }

    func appendBatchedPrefill(tokens: [Int], position: Int) throws {
        guard let target, let prefillWide, position <= target.capacity - tokens.count,
            (tokens.count + 1) * Self.rowBytes <= prefillWide.byteLength
        else { throw AnvilEngineError.internalError("Missing MTP batched target activations") }
        let mtpTokens: [Int]
        let mtpStartPos: UInt32
        let hWideView: LamqPtrView
        if position == 0 {
            mtpTokens = Array(tokens.dropFirst())
            mtpStartPos = 0
            hWideView = LamqPtrView(
                ptr: prefillWide.view.ptr + UInt64(Self.rowBytes),
                nbytes: UInt64(mtpTokens.count * Self.rowBytes)
            )
        } else {
            mtpTokens = tokens
            mtpStartPos = UInt32(position - 1)
            hWideView = LamqPtrView(
                ptr: prefillWide.view.ptr,
                nbytes: UInt64(mtpTokens.count * Self.rowBytes)
            )
        }
        if !mtpTokens.isEmpty {
            var cache = try target.makeMTPCache(theta: theta)
            let ids = mtpTokens.map(Int32.init)
            let cpu = weights.hasGPUEmbed ? [] : try weights.embeddings(mtpTokens)
            let result = ids.withUnsafeBufferPointer { idBuf in
                cpu.withUnsafeBytes { embBytes in
                    q4_engine_mtp_prefill_kv(
                        engine, &cache, UInt32(mtpTokens.count), mtpStartPos, 0,
                        weights.hasGPUEmbed ? 1 : 0,
                        weights.hasGPUEmbed ? idBuf.baseAddress : nil,
                        weights.hasGPUEmbed ? nil : embBytes.baseAddress,
                        hWideView
                    )
                }
            }
            guard result == 0 else {
                throw AnvilEngineError.internalError("MTP batched cache update failed (\(result))")
            }
        }
        lastHidden.pointer.copyMemory(from: prefillWide.pointer + tokens.count * Self.rowBytes, byteCount: Self.rowBytes)
    }

    func endBatchedPrefill() {
        prefillWide = nil
    }

    /// Rewrites the accepted path with teacher-forced states, including the anchor.
    ///
    /// The raw ring retains the preceding incomplete group throughout the tentative chain.
    /// The next append overwrites rejected KV rows before the layer can attend to them.
    func append(tokens: [Int], position: Int, rows: [Int], deferProposal: Bool) throws {
        guard let target, position <= target.capacity - tokens.count,
            let hidden = q4_engine_io_wide_ptr(engine), let last = rows.last
        else { throw AnvilEngineError.internalError("Missing MTP target activations") }
        var cache = try target.makeMTPCache(theta: theta)
        // The first prompt token has no predecessor. The sync ABI accepts up to 15 shifted pairs.
        for start in stride(from: position == 0 ? 1 : 0, to: tokens.count, by: 15) {
            let end = min(start + 15, tokens.count)
            var sync = Q4MTPSyncArgs()
            sync.upd_T = UInt32(end - start)
            sync.mtp_start_pos = UInt32(position + start - 1)
            sync.upd_use_gpu_tok = weights.hasGPUEmbed ? 1 : 0
            sync.upd_h_from_io = 1
            sync.upd_has_prev_h = start == 0 ? 1 : 0
            sync.upd_prev_h_cpu = UnsafeRawPointer(lastHidden.pointer)
            withUnsafeMutableBytes(of: &sync.upd_token_ids) { bytes in
                let ids = bytes.bindMemory(to: Int32.self)
                for i in start..<end { ids[i - start] = Int32(tokens[i]) }
            }
            withUnsafeMutableBytes(of: &sync.upd_h_rows) { bytes in
                let indices = bytes.bindMemory(to: UInt32.self)
                for i in start..<end where i > 0 { indices[i - start] = UInt32(rows[i - 1]) }
            }
            let input = weights.hasGPUEmbed ? [] : try weights.embeddings(Array(tokens[start..<end]))
            let result = input.withUnsafeBytes { bytes in
                sync.upd_tok_emb_cpu = bytes.baseAddress
                return q4_engine_mtp_sync(engine, target.descriptor, &cache, &sync)
            }
            guard result == 0 else { throw AnvilEngineError.internalError("MTP cache update failed (\(result))") }
        }
        lastHidden.pointer.copyMemory(from: hidden + last * Self.rowBytes, byteCount: Self.rowBytes)
    }

    /// Fuses target rollback/tree commit + MTP KV sync + GPU-gated MTP chain drafting into ONE Metal 4 CB.
    func proposeFused(
        anchor: Int, position: Int, count: Int, commit: Qwen4PendingCommit, eosIDs: [Int]
    ) throws -> (tokens: [Int], committedTarget: Bool)? {
        guard weights.hasGPUEmbed, weights.hasCertifiedHead,
            let target, let hidden = q4_engine_io_wide_ptr(engine),
            let lastRow = commit.path.last,
            commit.accepted.count <= 15,
            position <= target.capacity - count + 1
        else { return nil }

        alternate = nil
        var cache = try target.makeMTPCache(theta: theta)

        // Snapshot target's anchor wide hidden state before the chain CB can overwrite io_wide_off[0].
        let nextLastHidden = Data(bytes: hidden + lastRow * Self.rowBytes, count: Self.rowBytes)

        var sync = Q4MTPSyncArgs()
        sync.target_sync_mode = commit.targetSyncMode
        sync.target_n_keep = UInt32(commit.path.count)
        sync.target_start_pos = UInt32(commit.startPosition)
        sync.target_is_linear_prefix = commit.isLinearPrefix ? 1 : 0
        sync.defer_gdn = commit.deferGDN ? 1 : 0
        sync.gdn_write_off = commit.gdnWriteOffset
        withUnsafeMutableBytes(of: &sync.target_path) { bytes in
            let dst = bytes.bindMemory(to: UInt32.self)
            for (i, node) in commit.path.enumerated() { dst[i] = UInt32(node) }
        }

        let updStart = commit.startPosition == 0 ? 1 : 0
        let updCount = max(0, commit.accepted.count - updStart)
        sync.upd_T = UInt32(updCount)
        sync.mtp_start_pos = UInt32(max(0, commit.startPosition + updStart - 1))
        sync.upd_use_gpu_tok = 1
        sync.upd_h_from_io = 1
        sync.upd_has_prev_h = updStart == 0 ? 1 : 0
        sync.upd_prev_h_cpu = UnsafeRawPointer(lastHidden.pointer)
        withUnsafeMutableBytes(of: &sync.upd_token_ids) { bytes in
            let ids = bytes.bindMemory(to: Int32.self)
            for i in updStart..<commit.accepted.count {
                ids[i - updStart] = Int32(commit.accepted[i])
            }
        }
        withUnsafeMutableBytes(of: &sync.upd_h_rows) { bytes in
            let rows = bytes.bindMemory(to: UInt32.self)
            for i in updStart..<commit.accepted.count where i > 0 {
                rows[i - updStart] = UInt32(commit.path[i - 1])
            }
        }

        var step = Q4MTPArgs()
        step.T = 1
        step.start_pos = UInt32(position - 1)
        step.use_gpu_tok = 1
        step.token_ids.0 = Int32(anchor)
        step.use_io_h_wide = 1
        step.h_wide_row_off = UInt32(lastRow)
        step.logits_mode = 2
        step.sample_mode = 1
        step.sample_top_k = 2
        step.sample_write_q = 1
        step.sample_temp = 1
        step.sample_top_p = 1

        var gate = Q4MTPChainGateCfg()
        gate.enabled = 1
        gate.use_cal_samp = 0
        gate.ema_step_acc = 0.78
        gate.cal = 1.0
        let clippedEOS = eosIDs.filter { $0 >= 0 }.prefix(8)
        gate.n_eos = UInt32(clippedEOS.count)
        withUnsafeMutableBytes(of: &gate.eos_ids) { bytes in
            let dst = bytes.bindMemory(to: UInt32.self)
            for (i, id) in clippedEOS.enumerated() { dst[i] = UInt32(id) }
        }
        // Calibrated Dinkelbach marginal acceptance thresholds & OOD confidence decay per step.
        let taus: [Float] = [0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.65, 0.70, 0.75, 0.80, 0.84, 0.88, 0.92, 0.95]
        let rhos: [Float] = [1.00, 0.94, 0.89, 0.85, 0.82, 0.80, 0.78, 0.76, 0.74, 0.72, 0.70, 0.68, 0.66, 0.64, 0.62, 0.60]
        withUnsafeMutableBytes(of: &gate.tau_step) { bytes in
            _ = bytes.bindMemory(to: Float.self).update(from: taus)
        }
        withUnsafeMutableBytes(of: &gate.rho_next) { bytes in
            _ = bytes.bindMemory(to: Float.self).update(from: rhos)
        }

        var valid: UInt32 = 0
        let result = q4_engine_mtp_chain_sample_ex(
            engine, target.descriptor, &cache, &sync, &step, UInt32(count), 0, &gate, &valid
        )
        guard result == 0 else { throw AnvilEngineError.internalError("Fused MTP chain failed (\(result))") }

        nextLastHidden.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress {
                lastHidden.pointer.copyMemory(from: base, byteCount: Self.rowBytes)
            }
        }
        if valid > 0 {
            alternate = secondCandidate(step)
            let tokens = withUnsafeBytes(of: step.sample_tok_out) {
                $0.bindMemory(to: UInt32.self).prefix(Int(valid)).map(Int.init)
            }
            return (tokens, true)
        }
        // Step 0 overflowed certificate; target rollback and MTP sync already ran in the CB above.
        var fallback = step
        fallback.use_io_h_wide = 0
        fallback.h_wide = lastHidden.view
        let tokens = try sequentialProposals(step: fallback, cache: &cache, count: count)
        return (tokens, true)
    }

    func propose(anchor: Int, position: Int, count: Int) throws -> [Int] {
        guard let target, position <= target.capacity - count + 1 else {
            throw AnvilEngineError.internalError("MTP proposal exceeds the active cache")
        }
        alternate = nil
        var cache = try target.makeMTPCache(theta: theta)
        var step = Q4MTPArgs()
        step.T = 1
        step.start_pos = UInt32(position - 1)
        step.use_gpu_tok = weights.hasGPUEmbed ? 1 : 0
        step.token_ids.0 = Int32(anchor)
        step.h_wide = lastHidden.view
        if weights.hasCertifiedHead {
            // A zero draw selects the maximum. Keep the second candidate for optional tree verification.
            step.logits_mode = 2
            step.sample_mode = 1
            step.sample_top_k = 2
            step.sample_write_q = 1
            step.sample_temp = 1
            step.sample_top_p = 1
        } else {
            step.logits_mode = 1
            step.compute_top2 = 1
        }
        if weights.hasGPUEmbed, weights.hasCertifiedHead {
            var valid: UInt32 = 0
            let result = q4_engine_mtp_chain_sample_ex(
                engine, target.descriptor, &cache, nil, &step, UInt32(count), 0, nil, &valid
            )
            guard result == 0 else { throw AnvilEngineError.internalError("MTP chain failed (\(result))") }
            if valid > 0 {
                alternate = secondCandidate(step)
                return withUnsafeBytes(of: step.sample_tok_out) {
                    $0.bindMemory(to: UInt32.self).prefix(Int(valid)).map(Int.init)
                }
            }
            // The single-step API has a full-logit fallback for certificate overflow.
        }
        return try sequentialProposals(step: step, cache: &cache, count: count)
    }

    private func secondCandidate(_ step: Q4MTPArgs) -> Int? {
        guard step.sample_q_cnt_out.0 >= 2, let ids = q4_engine_io_topk_ids_ptr(engine) else { return nil }
        return Int(ids.load(fromByteOffset: 4, as: UInt32.self))
    }

    /// Streams host embeddings when the target has no dense GPU embedding table.
    private func sequentialProposals(step: Q4MTPArgs, cache: inout Q4MTPCacheDesc, count: Int) throws -> [Int] {
        var args = step
        var tokens: [Int] = []
        for index in 0..<count {
            let input = weights.hasGPUEmbed ? [] : try weights.embeddings([Int(args.token_ids.0)])
            let result = input.withUnsafeBytes { bytes in
                args.tok_emb_cpu = bytes.baseAddress
                return q4_engine_mtp_forward(engine, &cache, &args)
            }
            let next = args.sample_mode == 1 ? args.sample_tok_out.0 : args.top2_ids.0
            guard result == 0, next < weights.head.vocab_size else {
                throw AnvilEngineError.internalError("MTP forward failed (\(result))")
            }
            if index == 0 {
                alternate = args.sample_mode == 1 ? secondCandidate(args) : Int(args.top2_ids.1)
            }
            tokens.append(Int(next))
            args.token_ids.0 = Int32(next)
            args.start_pos += 1
            args.use_io_h_wide = 1
        }
        return tokens
    }
}
