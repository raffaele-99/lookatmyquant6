import Foundation

/// FP16 codebooks and rotation constants shared by all projections in a checkpoint.
struct Mistral5WeightTables {
    let lm6: [UInt16]
    let mixed: [[UInt16]]

    /// Reads the uncompressed tensor storages in the native bundle without running a pickle decoder.
    init(directory: URL, isDraft: Bool = false) throws {
        let url = directory.appending(path: "codebooks.pt")
        let file = try ReadOnlyMapping(url: url)
        let archive = try Self.readArchive(file)
        let invalid = AnvilEngineError.invalidManifest("Invalid Mistral 5 codebook storage")
        guard let metadata = archive["data.pkl"], archive["byteorder"] == Data("little".utf8) else {
            throw invalid
        }

        // The checkpoint uses protocol 2 BINUNICODE keys followed by decimal storage IDs.
        // Read only these literals. No code, object references or filenames are evaluated.
        let rates = isDraft ? ["rtr2"] : Mistral5Config.rates
        let keys = ["lm6"] + rates
        var tables: [String: [UInt16]] = [:]
        var key: String?
        var i = 0
        while i + 5 <= metadata.count {
            guard metadata[i] == 0x58 else {
                i += 1
                continue
            }
            let size = metadata.withUnsafeBytes { Int($0.loadUnaligned(fromByteOffset: i + 1, as: UInt32.self)) }
            i += 5
            guard size <= metadata.count - i else { throw invalid }
            let value = String(decoding: metadata[i..<(i + size)], as: UTF8.self)
            i += size
            if keys.contains(value) {
                guard key == nil, tables[value] == nil else { throw invalid }
                key = value
            } else if let name = key, let id = Int(value), id >= 0 {
                let count = name == "lm6" ? 64 : 4096
                guard let storage = archive["data/\(id)"], storage.count == count * 2 else { throw invalid }
                tables[name] = storage.withUnsafeBytes { bytes in
                    (0..<count).map { bytes.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self) }
                }
                key = nil
            }
        }
        guard let lm6 = tables["lm6"], tables.count == keys.count else { throw invalid }
        self.lm6 = lm6
        mixed = rates.compactMap { tables[$0] }
        if !isDraft, !mixed.suffix(3).allSatisfy({ $0 == mixed[3] }) {
            throw AnvilEngineError.invalidManifest("The four highest expert rates require one shared codebook")
        }
    }

    /// Reads the ZIP central directory because the local headers use data descriptors.
    private static func readArchive(_ file: ReadOnlyMapping) throws -> [String: Data] {
        let invalid = AnvilEngineError.invalidManifest("Invalid Mistral 5 codebooks.pt archive")
        guard (22...1_048_576).contains(file.byteLength) else { throw invalid }
        let p = file.pointer
        func word(_ offset: Int) -> Int {
            Int(p.loadUnaligned(fromByteOffset: offset, as: UInt16.self))
        }
        func dword(_ offset: Int) -> Int {
            Int(p.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
        }
        let end = file.byteLength - 22
        guard dword(end) == 0x0605_4b50 else { throw invalid }
        var entry = dword(end + 16)
        let central = entry
        var result: [String: Data] = [:]
        for _ in 0..<word(end + 10) {
            guard entry + 46 <= end, dword(entry) == 0x0201_4b50, word(entry + 10) == 0 else {
                throw invalid
            }
            let length = dword(entry + 24)
            let nameLength = word(entry + 28)
            let start = dword(entry + 42)
            guard length == dword(entry + 20), entry + 46 + nameLength <= end,
                start + 30 <= central, dword(start) == 0x0403_4b50
            else { throw invalid }
            let body = start + 30 + word(start + 26) + word(start + 28)
            guard body + length <= central else { throw invalid }
            let name = String(decoding: UnsafeRawBufferPointer(start: p + entry + 46, count: nameLength), as: UTF8.self)
            guard let slash = name.firstIndex(of: "/") else { throw invalid }
            let key = String(name[name.index(after: slash)...])
            guard result[key] == nil else { throw invalid }
            result[key] = Data(bytes: p + body, count: length)
            entry += 46 + nameLength + word(entry + 30) + word(entry + 32)
        }
        return result
    }

    /// Generates one sign per input column using the packer's MT19937 word order.
    static func signs(count: Int, seed: UInt32) -> [Float] {
        var state = [UInt32](repeating: 0, count: 624)
        state[0] = seed
        for i in 1..<state.count {
            let previous = state[i - 1]
            state[i] = 1_812_433_253 &* (previous ^ (previous >> 30)) &+ UInt32(i)
        }
        var signs = [Float]()
        signs.reserveCapacity(count)
        // A single in-place twist per word also advances past the unused second word of each draw.
        for index in 0..<(count * 2) {
            let i = index % 624
            let bits = (state[i] & 0x8000_0000) | (state[(i + 1) % 624] & 0x7fff_ffff)
            state[i] = state[(i + 397) % 624] ^ (bits >> 1) ^ (bits & 1 == 0 ? 0 : 0x9908_b0df)
            if index.isMultiple(of: 2) {
                var word = state[i]
                word ^= word >> 11
                word ^= (word << 7) & 0x9d2c_5680
                word ^= (word << 15) & 0xefc6_0000
                word ^= word >> 18
                signs.append(word & (1 << 20) == 0 ? -1 : 1)
            }
        }
        return signs
    }

    /// Aligns the last code in each eight-column group to bit zero.
    static let shifts: [UInt8] = {
        let periods = [[1], [1, 1, 1, 2], [1, 2], [1, 2, 2, 2], [2], [2, 2, 2, 3], [2, 3]]
        return periods.flatMap { period -> [UInt8] in
            var row = [UInt8](repeating: 0, count: 8)
            for i in (1..<8).reversed() {
                row[i - 1] = row[i] + UInt8(period[i % period.count])
            }
            return row
        }
    }()

    /// Builds the 8192 × 8 FP16 lookup table for each supported De Bruijn window.
    static func fiber128(_ book: [UInt16], lowRate: Bool = false) -> [UInt16] {
        var table = [UInt16](repeating: 0, count: 8192 * 8)
        for i in 0..<8192 {
            let row = 8 * i
            let m = i & 4095
            table[row] = book[m]
            if lowRate {
                table[row + 1] = book[i >> 1]
                table[row + 2] = book[(m << 1) & 4095]
                table[row + 3] = book[((m << 1) | 1) & 4095]
            } else {
                table[row + 1] = book[i >> 2]
                table[row + 2] = book[2048 | (i >> 2)]
                table[row + 3] = book[i >> 1]
            }
            for j in 0..<4 {
                table[row + 4 + j] = book[((m << 2) | j) & 4095]
            }
        }
        return table
    }
}
