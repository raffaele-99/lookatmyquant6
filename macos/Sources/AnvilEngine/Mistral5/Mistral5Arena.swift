import CAnvilMistral5
import Darwin
import Foundation

/// Keeps the streamed expert slab and all file descriptors alive until the C11 workers have joined.
///
/// The backend must suspend target residency before releasing this arena.
final class Mistral5Arena {
    private let slab: ManagedMetalBuffer
    private let files: [ExpertFile]
    private let ring: OpaquePointer
    private let lookahead: Bool

    /// Opens all banks before allocating the slab so an incomplete snapshot fails cheaply.
    init(
        runtime: MetalRuntime,
        config: Mistral5Config,
        biases: [Float],
        dualFD: Bool = false
    ) throws {
        let banks = config.banks
        guard banks.count == 28, biases.count == banks.count * config.experts else {
            throw AnvilEngineError.invalidManifest("Expected 28 expert indexes and router bias vectors")
        }
        let files = try banks.map { bank in
            let name = String(format: "experts_layer_%02d.bin", bank.block.layerIndex)
            return try ExpertFile(url: config.directory.appending(path: name), bytes: bank.byteCount, dualFD: dualFD)
        }
        let rates = Set(banks.flatMap(\.rates)).sorted()
        let sizes = rates.map { Int(Mistral5Config.recordBytes[Int($0)]) }
        let layout = try Layout(sizes: sizes, budget: config.arenaBytes, routes: 8 * config.topK)
        try Task.checkCancellation()
        let slab = try runtime.allocate(byteCount: layout.pageCount * layout.pageBytes, dynamic: false)
        guard
            let ring = arena_create(
                UInt64(layout.capacity), UInt64(layout.bypass), UInt64(layout.headroom),
                slab.pointer, Int32(layout.pageCount), UInt64(layout.pageBytes / 4), Int32(layout.maxSlots), 8, 1, 0)
        else { throw AnvilEngineError.metalInitializationFailed("Cannot create the Nano expert arena") }

        for rate in rates {
            arena_set_rate_spec(ring, Int32(rate), Mistral5Config.recordBytes[Int(rate)])
        }
        let quota = Double(layout.capacity - layout.bypass - layout.headroom) / Double(banks.count)
        for (bank, file) in zip(banks, files) {
            let sizes = bank.rates.map { Mistral5Config.recordBytes[Int($0)] }
            let mean = Double(bank.byteCount) / Double(config.experts)
            let weight = (1 + 320_000 / mean) * (bank.block.isDSA ? 0.92 : 1.03)
            // The C11 ring copies all three arrays into its own fixed-size tables.
            arena_register_layer(
                ring, bank.block.arenaIndex, file.cached, Int32(config.experts),
                bank.rates, sizes, bank.offsets, quota, weight)
            arena_configure_layer_dual_fd(
                ring, bank.block.arenaIndex, file.direct ?? file.cached, bank.block.isDSA ? 1 : 0)
        }
        arena_set_io_policy(ring, 3, dualFD ? 1 : 0, 1)
        let pages = (0..<layout.pageCount).map { Int32($0) }
        arena_import_free_pages(ring, pages, Int32(pages.count))
        guard arena_verify_invariants(ring) == 0,
            Self.initialisePredictor(ring, biases: biases, layers: banks.count, topK: config.topK) == 0
        else {
            arena_destroy(ring)
            throw AnvilEngineError.internalError("Cannot initialise the Nano arena lookahead queue")
        }
        self.files = files
        self.slab = slab
        self.ring = ring
        lookahead = layout.headroom > 0
    }

    deinit {
        // arena_destroy drains outstanding reads before joining the workers.
        arena_destroy(ring)
    }

    /// Binds the statically linked arena functions and the shared slab for one target call.
    func configure(_ run: inout M5TargetRunState) {
        run.arena_slab = slab.view
        run.arena_ring_ptr = UnsafeMutableRawPointer(ring)
        run.arena_lib_handle = nil
        run.use_lookahead = lookahead ? 1 : 0
        run.use_c_pred = run.use_lookahead
    }

    /// Seeds the eight online features with the decoder's prior and neutral router norm ratios.
    private static func initialisePredictor(
        _ ring: OpaquePointer, biases: [Float], layers: Int, topK: Int
    ) -> Int32 {
        let prior = [-0.5, 1.5, 0.2, 0.3, -1.2, 0.25, 0.2, 0.2]
        let ratios = [Float](repeating: 1, count: biases.count)
        let zero = [Float](repeating: 0, count: biases.count)
        let layerBias = [Double](repeating: 0, count: layers)
        let gradients = [Double](repeating: 4, count: prior.count)
        let layerGradients = [Double](repeating: 4, count: layers)
        return arena_pred_init(
            ring, 0, Int32(topK), 24, biases, ratios, prior, prior, gradients, layerBias, layerGradients, zero, zero)
    }
}

/// Chooses pages that fit complete expert records across all active rates.
private struct Layout {
    let pageBytes: Int
    let pageCount: Int
    let maxSlots: Int
    let capacity: Int
    let bypass: Int
    let headroom: Int

    init(sizes: [Int], budget: Int, routes: Int) throws {
        guard let largest = sizes.max(), let smallest = sizes.min(), smallest > 0 else {
            throw AnvilEngineError.invalidManifest("Missing Nano expert record sizes")
        }
        let minimum = routes * largest
        // A zero cache budget still needs transient slots for the current batch.
        var page = largest
        var count = routes + sizes.count
        var best = 0
        for size in sizes {
            for multiple in 1...64 {
                let candidate = size * multiple
                guard candidate >= largest else { continue }
                let pages = budget / candidate
                guard pages > sizes.count else { continue }
                // Reserve one partial page per additional rate and a slot for page reclamation.
                let usable = sizes.reduce(candidate) { min($0, candidate / $1 * $1) }
                let effective = (pages - sizes.count + 1) * usable - largest
                guard effective >= minimum else { continue }
                if effective > best || (effective == best && candidate * pages < page * count) {
                    best = effective
                    page = candidate
                    count = pages
                }
            }
        }
        pageBytes = page
        pageCount = count
        maxSlots = page / smallest
        capacity = best == 0 ? min(budget, minimum) : best
        bypass = capacity >= 128 * largest ? 16 * largest : 0
        headroom = best == 0 ? 0 : min(max(2 * page, 48 * largest), (capacity - bypass) / 4)
    }
}

/// Uses separate open file descriptions so F_NOCACHE never affects a cached read.
private final class ExpertFile {
    let cached: Int32
    let direct: Int32?

    init(url: URL, bytes: Int, dualFD: Bool) throws {
        let flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK
        let cached = open(url.path, flags)
        guard cached >= 0 else { throw AnvilEngineError.checkpointNotFound(url.path) }
        var info = stat()
        guard fstat(cached, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == bytes else {
            Darwin.close(cached)
            throw AnvilEngineError.invalidManifest("Incorrect expert bank size for \(url.lastPathComponent)")
        }
        self.cached = cached
        if dualFD {
            let fd = open(url.path, flags)
            var second = stat()
            if fd >= 0, fstat(fd, &second) == 0, info.st_dev == second.st_dev, info.st_ino == second.st_ino,
                fcntl(fd, F_NOCACHE, 1) == 0
            {
                direct = fd
                return
            }
            if fd >= 0 { Darwin.close(fd) }
        }
        direct = nil
    }

    deinit {
        Darwin.close(cached)
        if let direct { Darwin.close(direct) }
    }
}
