import AnvilCore
import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Describes a deferred target rollback or tree commit that can fuse into the next draft CB.
struct Qwen4PendingCommit {
    let targetSyncMode: UInt32   // 0 = none, 1 = rollback, 2 = commit_tree
    let path: [Int]
    let accepted: [Int]
    let startPosition: Int
    let gdnWriteOffset: UInt32
    let isLinearPrefix: Bool
    let deferGDN: Bool
}

/// A companion consumes only rows on the path that the target committed.
protocol Qwen4DraftModel: AnyObject {
    var regions: [Qwen4CacheRegion] { get }
    var alternate: Int? { get }
    func prepare(cache: Qwen4KVCache) throws
    func capture(_ args: inout Q4ForwardArgs)
    func append(tokens: [Int], position: Int, rows: [Int], deferProposal: Bool) throws
    func beginBatchedPrefill(maxChunk: Int) throws
    func configureBatchedPrefill(_ args: inout Q4PrefillArgs, count: Int) throws
    func appendBatchedPrefill(tokens: [Int], position: Int) throws
    func endBatchedPrefill()
    func propose(anchor: Int, position: Int, count: Int) throws -> [Int]
    func proposeFused(
        anchor: Int, position: Int, count: Int, commit: Qwen4PendingCommit, eosIDs: [Int]
    ) throws -> (tokens: [Int], committedTarget: Bool)?
    func flush() throws
}

extension Qwen4DraftModel {
    func proposeFused(
        anchor: Int, position: Int, count: Int, commit: Qwen4PendingCommit, eosIDs: [Int]
    ) throws -> (tokens: [Int], committedTarget: Bool)? { nil }
    func flush() throws {}
}

/// Resolves a local companion and keeps its mappings alive for the lifetime of the target.
final class Qwen4Drafter {
    let name: String
    let fingerprint: String
    private let draft: any Qwen4DraftModel
    private let vocabulary: Int
    private var capturedRows = 0

    /// MTP shares the target's QSA allocator. These regions contain only additional state.
    var regions: [Qwen4CacheRegion] { draft.regions }

    /// The second choice at depth one, for a greedy verification tree.
    var alternate: Int? { draft.alternate }

    init?(config: AnvilConfiguration, weights: Qwen4Weights) throws {
        let model = weights.config
        guard let (kind, directory) = try Companion.resolve(config: config, model: model) else {
            return nil
        }
        name = kind.rawValue
        vocabulary = model.vocabSize
        fingerprint = try config.promptCacheDir == nil ? "" : Qwen4PromptCache.fingerprint(directory: directory)
        switch kind {
        case .mtp:
            draft = try Qwen4MTP(directory: directory, weights: weights)
        case .dflash2:
            draft = try Qwen4DFlash2(directory: directory, weights: weights)
        }
    }

    /// Attaches the request cache before a possible disk prompt cache restore.
    func prepare(cache: Qwen4KVCache) throws {
        capturedRows = 0
        try draft.prepare(cache: cache)
    }

    /// Requests the target activations required by the current companion.
    func capture(_ args: inout Q4ForwardArgs) {
        capturedRows = Int(args.T)
        draft.capture(&args)
    }

    /// Updates the draft cache from a linear prefix or an accepted tree path.
    ///
    /// Set `deferProposal` only when the next operation is a proposal.
    func append(tokens: [Int], position: Int, rows: [Int]? = nil, deferProposal: Bool = false) throws {
        let path = rows ?? Array(tokens.indices)
        guard !tokens.isEmpty, path.count == tokens.count, (1...16).contains(capturedRows),
            path.allSatisfy({ (0..<capturedRows).contains($0) }),
            tokens.allSatisfy({ (0..<vocabulary).contains($0) }), position >= 0
        else {
            throw AnvilEngineError.internalError("Invalid Qwen4 draft update")
        }
        try draft.append(tokens: tokens, position: position, rows: path, deferProposal: deferProposal)
    }

    /// Flushes any deferred companion KV updates before parking or saving a snapshot.
    func flush() throws {
        try draft.flush()
    }

    /// Allocates transient capture storage for batched GPU prefill.
    func beginBatchedPrefill(maxChunk: Int) throws {
        try draft.beginBatchedPrefill(maxChunk: maxChunk)
    }

    /// Requests batched prefill activations for the current companion.
    func configureBatchedPrefill(_ args: inout Q4PrefillArgs, count: Int) throws {
        capturedRows = count
        try draft.configureBatchedPrefill(&args, count: count)
    }

    /// Appends a batched prefill chunk to the companion KV cache.
    func appendBatchedPrefill(tokens: [Int], position: Int) throws {
        guard !tokens.isEmpty, tokens.count == capturedRows,
            tokens.allSatisfy({ (0..<vocabulary).contains($0) }), position >= 0
        else {
            throw AnvilEngineError.internalError("Invalid Qwen4 batched draft update")
        }
        try draft.appendBatchedPrefill(tokens: tokens, position: position)
    }

    /// Releases transient batched prefill capture storage.
    func endBatchedPrefill() {
        capturedRows = 0
        draft.endBatchedPrefill()
    }

    /// Attempts a single-CB fused target rollback/commit + draft KV sync + draft proposal.
    func proposeFused(
        anchor: Int, position: Int, count: Int, commit: Qwen4PendingCommit, eosIDs: [Int]
    ) throws -> (tokens: [Int], committedTarget: Bool)? {
        guard (0..<vocabulary).contains(anchor), position > 0, (1...15).contains(count) else {
            throw AnvilEngineError.internalError("Invalid Qwen4 fused proposal request")
        }
        guard let result = try draft.proposeFused(
            anchor: anchor, position: position, count: count, commit: commit, eosIDs: eosIDs)
        else { return nil }
        guard result.tokens.allSatisfy({ (0..<vocabulary).contains($0) }),
            alternate.map({ (0..<vocabulary).contains($0) }) ?? true
        else {
            throw AnvilEngineError.internalError("The Qwen4 drafter returned an invalid fused token")
        }
        return result
    }

    /// Returns deterministic proposals. The sampling verifier treats each as a point mass.
    func propose(anchor: Int, position: Int, count: Int) throws -> [Int] {
        guard (0..<vocabulary).contains(anchor), position > 0, (1...15).contains(count) else {
            throw AnvilEngineError.internalError("Invalid Qwen4 proposal request")
        }
        let tokens = try draft.propose(anchor: anchor, position: position, count: count)
        guard tokens.allSatisfy({ (0..<vocabulary).contains($0) }),
            alternate.map({ (0..<vocabulary).contains($0) }) ?? true
        else {
            throw AnvilEngineError.internalError("The Qwen4 drafter returned an invalid token")
        }
        return tokens
    }

    private enum Companion: String, CaseIterable {
        case mtp, dflash2

        var files: [String] {
            switch self {
            case .mtp:
                [
                    "manifest.json", "layer_00_meta.json", "layer_00_packed.safetensors",
                    "steering.safetensors", "luts.safetensors",
                ]
            case .dflash2:
                ["config.json", "model.safetensors"]
            }
        }

        func repository(for model: Qwen4Config) -> String {
            switch self {
            case .mtp: model.manifest["mtp_repo"] as? String ?? "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp"
            case .dflash2: "incoai/Qwen4-35B-A3B-DFlash2"
            }
        }

        func installed(in directory: URL) -> Bool {
            files.allSatisfy { FileManager.default.isReadableFile(atPath: directory.appending(path: $0).path) }
        }

        /// Checks bundled files first, then locally cached Hugging Face snapshots.
        static func resolve(config: AnvilConfiguration, model: Qwen4Config) throws -> (Self, URL)? {
            let directory = model.directory
            let requested = config.drafter ?? "auto"
            let kinds: [Self]
            switch requested {
            case "off", "none": return nil
            case "auto": kinds = allCases
            case "mtp": kinds = [.mtp]
            case "dflash2": kinds = [.dflash2]
            default:
                let path = URL(fileURLWithPath: AnvilPaths.expandPath(requested), isDirectory: true)
                guard let kind = allCases.first(where: { $0.installed(in: path) }) else {
                    throw AnvilEngineError.checkpointNotFound(path.path)
                }
                return (kind, path)
            }
            for kind in kinds {
                for child in [kind.rawValue, "drafter"] {
                    let path = directory.appending(path: child)
                    if kind.installed(in: path) { return (kind, path) }
                }
            }

            for kind in kinds {
                let repo = kind.repository(for: model)
                let paths =
                    [directory.appending(path: repo)]
                    + Qwen4Config.snapshots(of: repo, near: directory, hfHome: config.hfHome)
                if let path = paths.first(where: kind.installed) { return (kind, path) }
            }
            if requested == "auto" { return nil }
            throw AnvilEngineError.checkpointNotFound("Qwen4 \(requested) companion")
        }
    }
}

/// Maps the companion's BF16 tensors and forms the projections expected by the native decoder.
final class Qwen4DraftWeights {
    let file: SafetensorsFile
    private let target: Qwen4Weights
    private let names: Set<String>

    init(url: URL, target: Qwen4Weights) throws {
        self.target = target
        file = try SafetensorsFile(url: url, runtime: target.runtime)
        names = file.tensorNames
    }

    private func resolve(_ key: String) -> String {
        names.contains(key) ? key : "model." + key
    }

    func tensor(_ key: String, _ shape: [Int], convertNorm: Bool = false) throws -> LamqPtrView {
        let slice = try file.tensor(named: resolve(key))
        guard slice.shape == shape else { throw AnvilEngineError.invalidManifest("Invalid shape for \(key)") }
        if slice.dtype == "BF16" { return slice.view }
        guard convertNorm, slice.dtype == "F16" else {
            throw AnvilEngineError.invalidManifest("Expected BF16 for \(key)")
        }
        // The MTP packer stores losslessly convertible steering values in FP16.
        return try target.store(slice.q4Floats().map(\.q4BF16))
    }

    func linear(_ key: String, rows: Int, columns: Int = 2048) throws -> Q4LinearDesc {
        try projection([(key, rows)], columns: columns)
    }

    /// Contiguous gate and up projections share the original mapping.
    func projection(_ parts: [(String, Int)], columns: Int = 2048) throws -> Q4LinearDesc {
        let slices = try parts.map { try file.q4Tensor(resolve($0.0 + ".weight"), "BF16", [$0.1, columns]) }
        var desc = Q4LinearDesc()
        desc.kind = Q4_LIN_BF16.rawValue
        desc.K = UInt32(columns)
        desc.M = UInt32(parts.reduce(0) { $0 + $1.1 })
        desc.w0 = try target.concatenate(slices)
        return desc
    }
}

extension Q4LMHeadDesc {
    /// Includes the complete prefix plus as many whole Cert4p1 buckets as the draft vocabulary needs.
    func draftTail(buckets: Int) -> (count: UInt32, rows: UInt32) {
        let count = min(Int(tail_n_mats), max(0, buckets - 1 - Int(n_mats)))
        let rows = withUnsafeBytes(of: tail_mat_rows) { $0.bindMemory(to: UInt32.self).prefix(count).reduce(0, +) }
        return (UInt32(count), rows)
    }
}
