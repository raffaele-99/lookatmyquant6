import Foundation

/// A Hugging Face ByteLevel BPE tokenizer with immutable vocabulary and merge tables.
///
/// Each encoding has its own bounded piece cache. Concurrent requests can share the tokenizer.
public final class BPETokenizer: Sendable {
    private let vocab: [[UInt8]: Int]
    private let tokenBytes: [Int: [UInt8]]
    private let alphabet: [Int?]
    private let merges: [Pair: Merge]
    private let ignoreMerges: Bool
    private let added: AddedTokens
    private let normalised: AddedTokens
    private let normaliser: Normaliser?
    private let specialIDs: Set<Int>
    private let preTokenizers: [PreTokenizer]
    private let prefix: [Int]
    private let suffix: [Int]

    /// Reads a checkpoint's `tokenizer.json` file.
    public convenience init(url: URL) throws {
        try self.init(data: Data(contentsOf: url, options: .mappedIfSafe))
    }

    /// Reads a serialised ByteLevel tokenizer.
    public init(data: Data) throws {
        let file: TokenizerFile
        do {
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            file = try decoder.decode(TokenizerFile.self, from: data)
        } catch {
            throw AnvilEngineError.tokenizationFailed("Invalid tokenizer.json (\(error))")
        }

        let model = file.model
        guard model.type == "BPE", !model.vocab.isEmpty else {
            throw AnvilEngineError.tokenizationFailed("Expected a ByteLevel BPE vocabulary")
        }
        var table = [[UInt8]: Int](minimumCapacity: model.vocab.count)
        var tokens = [Int: [UInt8]](minimumCapacity: model.vocab.count)
        for (piece, id) in model.vocab {
            guard id >= 0, tokens[id] == nil else {
                throw AnvilEngineError.tokenizationFailed("Duplicate or invalid BPE id \(id)")
            }
            let bytes = try piece.unicodeScalars.map { scalar in
                guard let byte = Self.byteValues[scalar] else {
                    throw AnvilEngineError.tokenizationFailed("Invalid ByteLevel symbol \(scalar)")
                }
                return byte
            }
            tokens[id] = bytes
            table[bytes] = id
        }
        let unknown = model.unkToken.flatMap { model.vocab[$0] }
        alphabet = (0...255).map { table[[UInt8($0)]] ?? unknown }
        vocab = table
        var rules = [Pair: Merge](minimumCapacity: model.merges.count)
        for (rank, pair) in model.merges.enumerated() {
            guard pair.count == 2, let left = model.vocab[pair[0]], let right = model.vocab[pair[1]],
                let id = model.vocab[pair[0] + pair[1]]
            else {
                throw AnvilEngineError.tokenizationFailed("Invalid BPE merge at rank \(rank)")
            }
            rules[Pair(left: left, right: right)] = Merge(rank: rank, id: id)
        }
        merges = rules
        ignoreMerges = model.ignoreMerges == true

        let extras = file.addedTokens ?? []
        for extra in extras {
            guard extra.id >= 0, !extra.content.isEmpty else {
                throw AnvilEngineError.tokenizationFailed("Invalid added token")
            }
            tokens[extra.id] = Array(extra.content.utf8)
        }
        tokenBytes = tokens
        normaliser = file.normalizer?.type
        added = AddedTokens(extras.filter { !$0.isNormalised })
        normalised = AddedTokens(extras.filter(\.isNormalised), normaliser: file.normalizer?.type)
        specialIDs = Set(extras.filter { $0.special == true }.map(\.id))
        preTokenizers = try file.preTokenizer?.steps() ?? []
        (prefix, suffix) = try file.postProcessor?.template() ?? ([], [])
    }

    /// Returns the id of a literal token, including added tokens.
    public func tokenID(for text: String) -> Int? {
        added.id(for: text) ?? normalised.id(for: normaliser?.apply(text) ?? text) ?? vocab[Array(text.utf8)]
    }

    /// Encodes text. Added tokens always match. `addSpecial` controls the post-processing template.
    public func encode(_ text: String, addSpecial: Bool = false) throws -> [Int] {
        var result = addSpecial ? prefix : []
        var cache: [[UInt8]: [Int]] = [:]
        for segment in added.split(text) {
            if case .token(let id) = segment {
                result.append(id)
                continue
            }
            guard case .text(let raw) = segment else { continue }
            for part in normalised.split(normaliser?.apply(raw) ?? raw) {
                switch part {
                case .token(let id):
                    result.append(id)
                case .text(let value):
                    var pieces = [value]
                    for step in preTokenizers {
                        pieces = pieces.flatMap(step.split)
                    }
                    for piece in pieces where !piece.isEmpty {
                        let bytes = Array(piece.utf8)
                        if ignoreMerges, let id = vocab[bytes] {
                            result.append(id)
                        } else if let cached = cache[bytes] {
                            result += cached
                        } else {
                            let ids = try merge(bytes)
                            if cache.count < 8192, bytes.count <= 256 { cache[bytes] = ids }
                            result += ids
                        }
                    }
                }
            }
        }
        if addSpecial { result += suffix }
        return result
    }

    /// Reassembles bytes across token boundaries before decoding UTF-8.
    public func decode(_ ids: [Int], skipSpecialTokens: Bool = false) throws -> String {
        var result: [UInt8] = []
        for id in ids where !skipSpecialTokens || !specialIDs.contains(id) {
            result += try bytes(for: id)
        }
        return String(decoding: result, as: UTF8.self)
    }

    func bytes(for id: Int) throws -> [UInt8] {
        guard let bytes = tokenBytes[id] else {
            throw AnvilEngineError.tokenizationFailed("Unknown token id \(id)")
        }
        return bytes
    }

    // GPT-2 maps bytes outside the printable alphabet to successive Unicode scalars from U+0100.
    private static let byteValues: [Unicode.Scalar: UInt8] = {
        var result: [Unicode.Scalar: UInt8] = [:]
        var next: UInt32 = 256
        for byte in UInt8.min...UInt8.max {
            switch byte {
            case 33...126, 161...172, 174...255:
                result[Unicode.Scalar(byte)] = byte
            default:
                result[Unicode.Scalar(next)!] = byte
                next += 1
            }
        }
        return result
    }()

    private struct Pair: Hashable {
        let left: Int
        let right: Int
    }

    private struct Merge {
        let rank: Int
        let id: Int
    }

    private struct Symbol {
        var id: Int
        var previous: Int
        var next: Int
    }

    private struct Candidate {
        let merge: Merge
        let index: Int

        func precedes(_ other: Self) -> Bool {
            (merge.rank, index) < (other.merge.rank, other.index)
        }
    }

    /// A binary min-heap resolves equal ranks from left to right.
    private struct Queue {
        private var heap: [Candidate] = []

        mutating func insert(_ candidate: Candidate) {
            var index = heap.count
            heap.append(candidate)
            while index > 0 {
                let parent = (index - 1) / 2
                guard candidate.precedes(heap[parent]) else { break }
                heap[index] = heap[parent]
                index = parent
            }
            heap[index] = candidate
        }

        mutating func pop() -> Candidate? {
            guard let first = heap.first else { return nil }
            let last = heap.removeLast()
            guard !heap.isEmpty else { return first }
            var index = 0
            while 2 * index + 1 < heap.count {
                var child = 2 * index + 1
                if child + 1 < heap.count, heap[child + 1].precedes(heap[child]) { child += 1 }
                guard heap[child].precedes(last) else { break }
                heap[index] = heap[child]
                index = child
            }
            heap[index] = last
            return first
        }
    }

    private func merge(_ bytes: [UInt8]) throws -> [Int] {
        var symbols = try bytes.enumerated().map { index, byte in
            guard let id = alphabet[Int(byte)] else {
                throw AnvilEngineError.tokenizationFailed("Byte \(byte) has no vocabulary entry")
            }
            return Symbol(id: id, previous: index - 1, next: index + 1)
        }
        var queue = Queue()
        func rule(at index: Int) -> Merge? {
            guard index >= 0, symbols[index].id >= 0 else { return nil }
            let right = symbols[index].next
            guard right < symbols.count else { return nil }
            return merges[Pair(left: symbols[index].id, right: symbols[right].id)]
        }
        func enqueue(_ index: Int) {
            if let merge = rule(at: index) { queue.insert(Candidate(merge: merge, index: index)) }
        }
        for index in symbols.indices { enqueue(index) }
        while let candidate = queue.pop() {
            let left = candidate.index
            // An earlier merge may have changed either endpoint of this candidate.
            guard rule(at: left)?.rank == candidate.merge.rank else { continue }
            let right = symbols[left].next
            let next = symbols[right].next
            symbols[right].id = -1
            symbols[left].id = candidate.merge.id
            symbols[left].next = next
            if next < symbols.count { symbols[next].previous = left }
            enqueue(symbols[left].previous)
            enqueue(left)
        }
        return symbols.compactMap { $0.id >= 0 ? $0.id : nil }
    }
}

private struct TokenizerFile: Decodable {
    let model: Model
    let preTokenizer: PreTokenizer?
    let postProcessor: Processor?
    let normalizer: Normalizer?
    let addedTokens: [AddedToken]?

    struct Normalizer: Decodable {
        let type: Normaliser
    }

    struct Model: Decodable {
        let type: String
        let vocab: [String: Int]
        let merges: [[String]]
        let ignoreMerges: Bool?
        let unkToken: String?

        private enum CodingKeys: CodingKey { case type, vocab, merges, ignoreMerges, unkToken }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            type = try container.decode(String.self, forKey: .type)
            vocab = try container.decode([String: Int].self, forKey: .vocab)
            ignoreMerges = try container.decodeIfPresent(Bool.self, forKey: .ignoreMerges)
            unkToken = try container.decodeIfPresent(String.self, forKey: .unkToken)
            if let pairs = try? container.decode([[String]].self, forKey: .merges) {
                merges = pairs
            } else {
                let lines = try container.decode([String].self, forKey: .merges)
                merges = lines.map { $0.components(separatedBy: " ") }
            }
        }
    }

    struct Processor: Decodable {
        let type: String
        let single: [[String: Entry]]?
        let specialTokens: [String: Entry]?
        let processors: [Processor]?

        struct Entry: Decodable {
            let id: String?
            let ids: [Int]?
        }

        func template() throws -> ([Int], [Int]) {
            var prefix: [Int] = []
            var suffix: [Int] = []
            if type == "Sequence" {
                for processor in processors ?? [] {
                    let (before, after) = try processor.template()
                    prefix = before + prefix
                    suffix += after
                }
            } else if type == "TemplateProcessing" {
                var beforeText = true
                for item in single ?? [] {
                    if item["Sequence"] != nil {
                        beforeText = false
                    } else if let name = item["SpecialToken"]?.id, let ids = specialTokens?[name]?.ids {
                        if beforeText { prefix += ids } else { suffix += ids }
                    } else {
                        throw AnvilEngineError.tokenizationFailed("Invalid post-processing template")
                    }
                }
            } else if type != "ByteLevel" {
                throw AnvilEngineError.tokenizationFailed("Unsupported post-processor \(type)")
            }
            return (prefix, suffix)
        }
    }
}

private enum Normaliser: String, Decodable {
    case nfc = "NFC"
    case nfd = "NFD"
    case nfkc = "NFKC"
    case nfkd = "NFKD"

    func apply(_ text: String) -> String {
        switch self {
        case .nfc: text.precomposedStringWithCanonicalMapping
        case .nfd: text.decomposedStringWithCanonicalMapping
        case .nfkc: text.precomposedStringWithCompatibilityMapping
        case .nfkd: text.decomposedStringWithCompatibilityMapping
        }
    }
}

private struct AddedToken: Decodable {
    let id: Int
    let content: String
    let singleWord: Bool?
    let lstrip: Bool?
    let rstrip: Bool?
    let special: Bool?
    let normalized: Bool?

    var isNormalised: Bool { normalized ?? (special != true) }
}

/// A trie implements leftmost longest matching without a regular expression per added token.
private struct AddedTokens {
    enum Segment {
        case text(String)
        case token(Int)
    }

    private struct Node {
        var edges: [Unicode.Scalar: Int] = [:]
        var token: AddedToken?
    }

    private var nodes = [Node()]

    init(_ tokens: [AddedToken], normaliser: Normaliser? = nil) {
        for token in tokens {
            let content = normaliser?.apply(token.content) ?? token.content
            var node = 0
            for scalar in content.unicodeScalars {
                if let next = nodes[node].edges[scalar] {
                    node = next
                } else {
                    nodes[node].edges[scalar] = nodes.count
                    node = nodes.count
                    nodes.append(Node())
                }
            }
            nodes[node].token = token
        }
    }

    func id(for text: String) -> Int? {
        var node = 0
        for scalar in text.unicodeScalars {
            guard let next = nodes[node].edges[scalar] else { return nil }
            node = next
        }
        return nodes[node].token?.id
    }

    func split(_ text: String) -> [Segment] {
        guard nodes.count > 1 else { return [.text(text)] }
        let scalars = text.unicodeScalars
        func word(_ scalar: Unicode.Scalar) -> Bool {
            scalar == "_" || CharacterSet.alphanumerics.contains(scalar)
        }
        var segments: [Segment] = []
        var start = scalars.startIndex
        var cursor = start
        while cursor < scalars.endIndex {
            var node = 0
            var end = cursor
            var match: (AddedToken, String.Index)?
            while end < scalars.endIndex, let next = nodes[node].edges[scalars[end]] {
                node = next
                scalars.formIndex(after: &end)
                guard let token = nodes[node].token else { continue }
                if token.singleWord == true {
                    if cursor > scalars.startIndex, word(scalars[scalars.index(before: cursor)]) { continue }
                    if end < scalars.endIndex, word(scalars[end]) { continue }
                }
                match = (token, end)
            }
            guard let (token, after) = match else {
                scalars.formIndex(after: &cursor)
                continue
            }
            if token.lstrip == true {
                while cursor > start, scalars[scalars.index(before: cursor)].properties.isWhitespace {
                    scalars.formIndex(before: &cursor)
                }
            }
            if start < cursor { segments.append(.text(String(scalars[start..<cursor]))) }
            segments.append(.token(token.id))
            cursor = after
            if token.rstrip == true {
                while cursor < scalars.endIndex, scalars[cursor].properties.isWhitespace {
                    scalars.formIndex(after: &cursor)
                }
            }
            start = cursor
        }
        if start < scalars.endIndex { segments.append(.text(String(scalars[start...]))) }
        return segments
    }
}

/// The checkpoint provides the Llama, Glimmer and Qwen split patterns.
/// A standalone ByteLevel pre-tokenizer uses the original GPT-2 expression.
private struct PreTokenizer: Decodable {
    let type: String
    let pretokenizers: [PreTokenizer]?
    let pattern: [String: String]?
    let behavior: String?
    let useRegex: Bool?
    let addPrefixSpace: Bool?
    private var expression: NSRegularExpression?

    private enum CodingKeys: CodingKey { case type, pretokenizers, pattern, behavior, useRegex, addPrefixSpace }

    func steps() throws -> [Self] {
        var step = self
        switch type {
        case "Sequence":
            return try (pretokenizers ?? []).flatMap { try $0.steps() }
        case "ByteLevel":
            if useRegex != false {
                step.expression = try NSRegularExpression(
                    pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
                )
            }
        case "Split" where behavior == "Isolated":
            guard let source = pattern?["Regex"] ?? pattern?["String"].map(NSRegularExpression.escapedPattern(for:))
            else {
                throw AnvilEngineError.tokenizationFailed("Invalid pre-tokenizer split expression")
            }
            step.expression = try NSRegularExpression(pattern: source)
        default:
            throw AnvilEngineError.tokenizationFailed("Unsupported pre-tokenizer \(type)")
        }
        return [step]
    }

    func split(_ value: String) -> [String] {
        let prepend = type == "ByteLevel" && addPrefixSpace != false && value.utf8.first != 32
        let text = prepend ? " " + value : value
        guard let expression else { return [text] }
        let source = text as NSString
        var result: [String] = []
        var start = 0
        expression.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) { match, _, _ in
            guard let range = match?.range, range.length > 0 else { return }
            if range.location > start {
                result.append(source.substring(with: NSRange(location: start, length: range.location - start)))
            }
            result.append(source.substring(with: range))
            start = NSMaxRange(range)
        }
        if start < source.length { result.append(source.substring(from: start)) }
        return result
    }
}
