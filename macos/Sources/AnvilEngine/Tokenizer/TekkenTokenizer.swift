import Foundation

/// The immutable, byte-ranked Tekken vocabulary from a Mistral 5 Nano checkpoint.
///
/// Text encoding never recognises control sequences in user input.
/// The chat template inserts control IDs directly.
public final class TekkenTokenizer: Sendable {
    /// The beginning-of-sequence ID.
    public let bos: Int
    /// The end-of-sequence ID.
    public let eos: Int
    /// The opening reasoning marker.
    public let begin: Int
    /// The closing reasoning marker.
    public let end: Int
    /// The first ordinary token ID.
    public let offset: Int
    /// The active vocabulary size including reserved IDs.
    public let vocabSize: Int
    /// The checkpoint's special tokens and their absolute IDs.
    public let special: [String: Int]

    private let pattern: NSRegularExpression
    private let groupsDigits: Bool
    private let names: [Int: String]
    private let vocabulary: [Data]
    private let ids: [Data: Int]
    private let alphabet: [Int]
    private let longestToken: Int

    /// Loads a checkpoint directory or a `tekken.json` file.
    public convenience init(url: URL) throws {
        let path = url.hasDirectoryPath ? url.appending(path: "tekken.json") : url
        try self.init(data: Data(contentsOf: path, options: .mappedIfSafe))
    }

    /// Reads the active vocabulary and validates the rank space.
    public init(data: Data) throws {
        let file: TekkenFile
        do {
            file = try JSONDecoder().decode(TekkenFile.self, from: data)
            // V15 splits digit runs into groups of three from the right.
            // Evaluating its suffix lookahead at each group takes quadratic time on long numbers.
            let digits = #"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"#
            let split = try NSRegularExpression(pattern: file.config.pattern)
            groupsDigits = split.numberOfCaptureGroups == 0 && file.config.pattern.contains(digits)
            if groupsDigits {
                let linear = file.config.pattern.replacingOccurrences(of: digits, with: #"(\p{N}+)"#)
                pattern = try NSRegularExpression(pattern: linear)
            } else {
                pattern = split
            }
        } catch {
            throw AnvilEngineError.tokenizationFailed("Invalid tekken.json (\(error))")
        }
        offset = file.config.defaultNumSpecialTokens
        vocabSize = file.config.defaultVocabSize
        guard offset > 0, vocabSize > offset, vocabSize - offset <= file.vocab.count else {
            throw AnvilEngineError.tokenizationFailed("Invalid Tekken vocabulary size")
        }

        var tokens = [String: Int]()
        var labels = [Int: String]()
        for entry in file.specialTokens {
            guard (0..<offset).contains(entry.rank), !entry.tokenStr.isEmpty,
                tokens[entry.tokenStr] == nil, labels[entry.rank] == nil
            else {
                throw AnvilEngineError.tokenizationFailed("Invalid Tekken special token at rank \(entry.rank)")
            }
            tokens[entry.tokenStr] = entry.rank
            labels[entry.rank] = entry.tokenStr
        }
        guard let bos = tokens["<s>"], let eos = tokens["</s>"],
            let begin = tokens["[THINK]"], let end = tokens["[/THINK]"]
        else {
            throw AnvilEngineError.tokenizationFailed("Missing Tekken sequence or reasoning markers")
        }
        self.bos = bos
        self.eos = eos
        self.begin = begin
        self.end = end
        special = tokens
        names = labels

        let count = vocabSize - offset
        var vocabulary: [Data] = []
        vocabulary.reserveCapacity(count)
        var ids = [Data: Int](minimumCapacity: count)
        var alphabet = [Int](repeating: -1, count: 256)
        var longest = 0
        for entry in file.vocab.prefix(count) {
            let bytes = entry.tokenBytes
            let id = offset + vocabulary.count
            guard entry.rank == vocabulary.count, !bytes.isEmpty,
                ids.updateValue(id, forKey: bytes) == nil
            else {
                throw AnvilEngineError.tokenizationFailed("Invalid Tekken merge rank \(entry.rank)")
            }
            vocabulary.append(bytes)
            if bytes.count == 1 { alphabet[Int(bytes[0])] = id }
            longest = max(longest, bytes.count)
        }
        self.vocabulary = vocabulary
        self.ids = ids
        self.alphabet = alphabet
        longestToken = longest
    }

    /// Looks up one special token or one literal vocabulary entry.
    public func tokenID(for text: String) -> Int? {
        special[text] ?? ids[Data(text.utf8)]
    }

    /// Encodes plain text with the checkpoint's split expression and merge ranks.
    ///
    /// Set `addSpecial` to prepend the beginning-of-sequence token.
    public func encode(_ text: String, addSpecial: Bool = false) throws -> [Int] {
        var result = addSpecial ? [bos] : []
        let source = text as NSString
        var cache = [Data: [Int]]()
        var failure: (any Error)?
        var position = 0
        func append(_ bytes: Data) throws {
            if let id = ids[bytes] {
                result.append(id)
            } else if let cached = cache[bytes] {
                result += cached
            } else {
                let piece = try merge(bytes)
                if cache.count < 8192, bytes.count <= 256 { cache[bytes] = piece }
                result += piece
            }
        }
        pattern.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) {
            [self] match, _, stop in
            guard let match, match.range.length > 0 else { return }
            let range = match.range
            guard range.location == position else {
                stop.pointee = true
                return
            }
            position = NSMaxRange(range)
            // A split can occur inside a Swift Character, including a combining sequence.
            let piece = source.substring(with: range)
            do {
                if groupsDigits, range.length > 3, match.range(at: 1).location != NSNotFound {
                    let digits = piece.unicodeScalars
                    var width = (digits.count - 1) % 3 + 1
                    var index = digits.startIndex
                    while index < digits.endIndex {
                        let next = digits.index(index, offsetBy: width)
                        try append(Data(String(digits[index..<next]).utf8))
                        width = 3
                        index = next
                    }
                } else {
                    try append(Data(piece.utf8))
                }
            } catch {
                failure = error
                stop.pointee = true
            }
        }
        if let failure { throw failure }
        guard position == source.length else {
            throw AnvilEngineError.tokenizationFailed("Tekken split failed at UTF-16 offset \(position)")
        }
        return result
    }

    /// Joins byte fragments before decoding UTF-8. Special tokens retain their literal spelling by default.
    public func decode(_ ids: [Int], skipSpecialTokens: Bool = false) throws -> String {
        var result = Data()
        for id in ids {
            if skipSpecialTokens, (0..<offset).contains(id) { continue }
            result.append(try bytes(for: id))
        }
        return String(decoding: result, as: UTF8.self)
    }

    /// Returns one token's bytes, which can contain an incomplete UTF-8 scalar.
    func bytes(for id: Int) throws -> Data {
        if (offset..<vocabSize).contains(id) { return vocabulary[id - offset] }
        if let label = names[id] { return Data(label.utf8) }
        throw AnvilEngineError.tokenizationFailed("Unknown Tekken token ID \(id)")
    }

    private struct Symbol {
        var id: Int
        var previous: Int
        var next: Int
    }

    private struct Pair {
        let id: Int
        let left: Int
        let right: Int
        let end: Int

        func precedes(_ other: Self) -> Bool {
            (id, left) < (other.id, other.left)
        }
    }

    /// The lowest ranked pair wins. Equal ranks merge from left to right.
    private struct MergeQueue {
        var heap: [Pair] = []

        mutating func insert(_ pair: Pair) {
            var index = heap.count
            heap.append(pair)
            while index > 0 {
                let parent = (index - 1) / 2
                guard pair.precedes(heap[parent]) else { break }
                heap[index] = heap[parent]
                index = parent
            }
            heap[index] = pair
        }

        mutating func pop() -> Pair? {
            guard let first = heap.first else { return nil }
            let last = heap.removeLast()
            guard !heap.isEmpty else { return first }
            var index = 0
            while index * 2 + 1 < heap.count {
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

    private func merge(_ bytes: Data) throws -> [Int] {
        var symbols = try bytes.enumerated().map { index, byte in
            let id = alphabet[Int(byte)]
            guard id >= 0 else {
                throw AnvilEngineError.tokenizationFailed("Missing Tekken byte \(byte)")
            }
            return Symbol(id: id, previous: index - 1, next: index + 1)
        }
        var queue = MergeQueue()
        func offer(_ left: Int) {
            guard left >= 0 else { return }
            let right = symbols[left].next
            guard right < symbols.count else { return }
            let end = symbols[right].next
            guard end - left <= longestToken, let id = ids[bytes[left..<end]] else { return }
            queue.insert(Pair(id: id, left: left, right: right, end: end))
        }
        for index in symbols.indices { offer(index) }
        while let pair = queue.pop() {
            // Reject stale pairs when either endpoint has merged with a neighbour.
            guard symbols[pair.left].next == pair.right, symbols[pair.right].next == pair.end else { continue }
            symbols[pair.left].id = pair.id
            symbols[pair.left].next = pair.end
            symbols[pair.right].next = -1
            if pair.end < symbols.count { symbols[pair.end].previous = pair.left }
            offer(symbols[pair.left].previous)
            offer(pair.left)
        }
        var result: [Int] = []
        var index = 0
        while index < symbols.count {
            result.append(symbols[index].id)
            index = symbols[index].next
        }
        return result
    }
}

private struct TekkenFile: Decodable {
    let config: Config
    let specialTokens: [SpecialToken]
    let vocab: [Entry]

    enum CodingKeys: String, CodingKey {
        case config, vocab
        case specialTokens = "special_tokens"
    }

    struct Config: Decodable {
        let pattern: String
        let defaultVocabSize: Int
        let defaultNumSpecialTokens: Int

        enum CodingKeys: String, CodingKey {
            case pattern
            case defaultVocabSize = "default_vocab_size"
            case defaultNumSpecialTokens = "default_num_special_tokens"
        }
    }

    struct SpecialToken: Decodable {
        let rank: Int
        let tokenStr: String

        enum CodingKeys: String, CodingKey {
            case rank
            case tokenStr = "token_str"
        }
    }

    struct Entry: Decodable {
        let rank: Int
        let tokenBytes: Data

        enum CodingKeys: String, CodingKey {
            case rank
            case tokenBytes = "token_bytes"
        }
    }
}
