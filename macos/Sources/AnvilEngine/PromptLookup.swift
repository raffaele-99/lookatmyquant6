import CAnvilMetalCore
import Foundation

/// Exact C11 Reversed SA-IS + Online SAM + Duval periodicity lookup with `#6663`
/// agent tool-output normalization (line-number stripping and JSON unescaping).
final class PromptLookup {
    struct Match: Equatable {
        let matchLength: Int
        let endPosition: Int
        let span: [Int]
        let fromNormalized: Bool
    }

    private static let saMinLen = 32
    private static let samPromptTail = 2048
    private static let saQueryWindow = 64

    private var ids: [UInt32] = []
    private var sa: [Int32] = []
    private var saLen = 0
    private var sam: OpaquePointer?
    private var samBase = 0

    // Secondary normalized token stream for `#6663` (stripped line numbers + unescaped JSON tool payloads).
    private var normIds: [UInt32] = []
    private var normSa: [Int32] = []

    init(prompt: [Int], normalizedBlocks: [[Int]] = []) {
        ids = prompt.map(UInt32.init)
        buildPrimaryIndex()

        if !normalizedBlocks.isEmpty {
            var flat: [UInt32] = []
            for block in normalizedBlocks where block.count >= 4 {
                if !flat.isEmpty { flat.append(UInt32.max - 1) } // separator sentinel
                flat.append(contentsOf: block.map(UInt32.init))
            }
            if flat.count >= 8 {
                normIds = flat
                var tmp = [Int32](repeating: 0, count: flat.count)
                let rc = flat.withUnsafeBufferPointer { tp in
                    tmp.withUnsafeMutableBufferPointer { sp in
                        build_rev_sa(tp.baseAddress, Int32(flat.count), sp.baseAddress)
                    }
                }
                if rc == 0 { normSa = tmp }
            }
        }
    }

    /// Convenience builder that extracts `#6663` normalized text blocks from `promptText`
    /// and tokenizes only the extracted blocks when line numbers or JSON escapes are present.
    convenience init(prompt: [Int], promptText: String?, encode: (String) -> [Int]) {
        let blocks: [[Int]]
        if let promptText, !promptText.isEmpty {
            let texts = Self.extractNormalizedBlocks(from: promptText)
            blocks = texts.map(encode).filter { $0.count >= 4 }
        } else {
            blocks = []
        }
        self.init(prompt: prompt, normalizedBlocks: blocks)
    }

    deinit {
        if let sam { sam_free(sam) }
    }

    private func buildPrimaryIndex() {
        let n = ids.count
        if n >= Self.saMinLen {
            var tmp = [Int32](repeating: 0, count: n)
            let rc = ids.withUnsafeBufferPointer { tp in
                tmp.withUnsafeMutableBufferPointer { sp in
                    build_rev_sa(tp.baseAddress, Int32(n), sp.baseAddress)
                }
            }
            if rc == 0 {
                sa = tmp
                saLen = n
            }
        }
        let tail = saLen > 0 ? min(n, Self.samPromptTail) : n
        samBase = n - tail
        let cap = max(256, tail + 2048)
        if let ptr = sam_create(Int32(cap)) {
            sam = ptr
            if tail > 0 {
                _ = ids.withUnsafeBufferPointer { tp in
                    sam_extend_bulk(ptr, tp.baseAddress! + samBase, Int32(tail))
                }
            }
        }
    }

    func push(_ token: Int) {
        let u = UInt32(truncatingIfNeeded: token)
        ids.append(u)
        if let sam {
            _ = sam_extend(sam, u)
        }
    }

    func push(_ tokens: [Int]) {
        guard !tokens.isEmpty else { return }
        let added = tokens.map { UInt32(truncatingIfNeeded: $0) }
        ids.append(contentsOf: added)
        if let sam {
            _ = added.withUnsafeBufferPointer { ptr in
                sam_extend_bulk(sam, ptr.baseAddress, Int32(added.count))
            }
        }
    }

    /// Returns up to `maxBranches` distinct next-token continuations of length up to `limit`,
    /// combining exact SA-IS, Online SAM, Duval periodicity, and `#6663` normalized SA-IS.
    func proposeMulti(limit: Int, minLen: Int = 3, maxBranches: Int = 2) -> [Match] {
        guard limit > 0, ids.count >= minLen else { return [] }
        let qlen = min(ids.count, Self.saQueryWindow)
        let qStart = ids.count - qlen
        var matches: [Match] = []

        func consider(_ candidate: Match) {
            guard let first = candidate.span.first else { return }
            if let idx = matches.firstIndex(where: { $0.span.first == first }) {
                let prev = matches[idx]
                let better = candidate.matchLength > prev.matchLength
                    || (candidate.matchLength == prev.matchLength && candidate.fromNormalized && !prev.fromNormalized)
                    || (candidate.matchLength == prev.matchLength && candidate.fromNormalized == prev.fromNormalized
                        && candidate.span.count > prev.span.count)
                if better {
                    matches[idx] = candidate
                }
            } else {
                matches.append(candidate)
            }
        }

        // 1. Primary Reversed SA-IS over prompt tokens.
        if saLen > 1 {
            var ends = [Int32](repeating: 0, count: 8)
            var lens = [Int32](repeating: 0, count: 8)
            let count = ids.withUnsafeBufferPointer { tp in
                sa.withUnsafeBufferPointer { sp in
                    query_rev_sa_multi(
                        tp.baseAddress, Int32(saLen), Int32(saLen), sp.baseAddress,
                        tp.baseAddress! + qStart, Int32(qlen), Int32(minLen), Int32(min(8, maxBranches + 2)),
                        &ends, &lens
                    )
                }
            }
            for i in 0..<Int(count) {
                let ep = Int(ends[i])
                let ml = Int(lens[i])
                let spanEnd = min(ids.count, ep + limit)
                if ep < spanEnd {
                    let span = ids[ep..<spanEnd].map(Int.init)
                    consider(Match(matchLength: ml, endPosition: ep, span: span, fromNormalized: false))
                }
            }
        }

        // 2. Online SAM over recent prompt tail + generated tokens.
        if let sam {
            var prevEnd: Int32 = 0
            let ml = Int(sam_longest_prev_suffix(sam, &prevEnd))
            let ep = samBase + Int(prevEnd)
            if ml >= minLen, ep > 0, ep < ids.count {
                let spanEnd = min(ids.count, ep + limit)
                let span = ids[ep..<spanEnd].map(Int.init)
                consider(Match(matchLength: ml, endPosition: ep, span: span, fromNormalized: false))
            }
        }

        // 3. Duval minimal suffix periodicity (repetitive loops / tables / indentation).
        var runLen: Int32 = 0
        let period = ids.withUnsafeBufferPointer { tp in
            Int(duval_suffix_period(tp.baseAddress, Int32(ids.count), &runLen))
        }
        if period >= 1, Int(runLen) >= max(minLen, 2 * period) {
            let base = ids.count - period
            var span: [Int] = []
            span.reserveCapacity(limit)
            for k in 0..<limit {
                span.append(Int(ids[base + (k % period)]))
            }
            consider(Match(matchLength: Int(runLen), endPosition: ids.count, span: span, fromNormalized: false))
        }

        // 4. `#6663` Normalized SA-IS (stripped line-number prefixes & unescaped JSON tool strings).
        if !normSa.isEmpty {
            var ends = [Int32](repeating: 0, count: 8)
            var lens = [Int32](repeating: 0, count: 8)
            let count = normIds.withUnsafeBufferPointer { np in
                normSa.withUnsafeBufferPointer { sp in
                    ids.withUnsafeBufferPointer { qp in
                        query_rev_sa_multi(
                            np.baseAddress, Int32(normIds.count), Int32(normIds.count), sp.baseAddress,
                            qp.baseAddress! + qStart, Int32(qlen), Int32(minLen), Int32(min(8, maxBranches + 2)),
                            &ends, &lens
                        )
                    }
                }
            }
            for i in 0..<Int(count) {
                let ep = Int(ends[i])
                let ml = Int(lens[i])
                var span: [Int] = []
                span.reserveCapacity(limit)
                var pos = ep
                while pos < normIds.count && span.count < limit {
                    let tok = normIds[pos]
                    if tok == UInt32.max - 1 { break } // stop at block sentinel
                    span.append(Int(tok))
                    pos += 1
                }
                if !span.isEmpty {
                    consider(Match(matchLength: ml, endPosition: ep, span: span, fromNormalized: true))
                }
            }
        }

        matches.sort { lhs, rhs in
            if lhs.matchLength != rhs.matchLength { return lhs.matchLength > rhs.matchLength }
            if lhs.fromNormalized != rhs.fromNormalized { return lhs.fromNormalized }
            return lhs.endPosition > rhs.endPosition
        }
        return Array(matches.prefix(maxBranches))
    }

    /// Queries with `ids + [nextToken]` to graft a verbatim continuation without extra MTP steps.
    func proposeGraft(nextToken: Int, limit: Int, minLen: Int = 5) -> Match? {
        guard limit > 0, !ids.isEmpty else { return nil }
        let tailLen = min(ids.count, Self.saQueryWindow - 1)
        var query = [UInt32]()
        query.reserveCapacity(tailLen + 1)
        query.append(contentsOf: ids[(ids.count - tailLen)...])
        query.append(UInt32(truncatingIfNeeded: nextToken))

        var best: Match?
        if saLen > 1 {
            var ep: Int32 = 0
            let ml = Int(ids.withUnsafeBufferPointer { tp in
                sa.withUnsafeBufferPointer { sp in
                    query.withUnsafeBufferPointer { qp in
                        query_rev_sa(
                            tp.baseAddress, Int32(saLen), Int32(saLen), sp.baseAddress,
                            qp.baseAddress, Int32(qp.count), &ep
                        )
                    }
                }
            })
            let endPos = Int(ep)
            if ml >= minLen, endPos > 0, endPos < ids.count {
                let span = ids[endPos..<min(ids.count, endPos + limit)].map(Int.init)
                if !span.isEmpty {
                    best = Match(matchLength: ml, endPosition: endPos, span: span, fromNormalized: false)
                }
            }
        }
        if !normSa.isEmpty {
            var ep: Int32 = 0
            let ml = Int(normIds.withUnsafeBufferPointer { np in
                normSa.withUnsafeBufferPointer { sp in
                    query.withUnsafeBufferPointer { qp in
                        query_rev_sa(
                            np.baseAddress, Int32(normIds.count), Int32(normIds.count), sp.baseAddress,
                            qp.baseAddress, Int32(qp.count), &ep
                        )
                    }
                }
            })
            let endPos = Int(ep)
            if ml >= minLen, endPos > 0, endPos < normIds.count, (best == nil || ml >= best!.matchLength) {
                var span: [Int] = []
                var pos = endPos
                while pos < normIds.count && span.count < limit {
                    let tok = normIds[pos]
                    if tok == UInt32.max - 1 { break }
                    span.append(Int(tok))
                    pos += 1
                }
                if !span.isEmpty {
                    best = Match(matchLength: ml, endPosition: endPos, span: span, fromNormalized: true)
                }
            }
        }
        return best
    }

    // MARK: - `#6663` Tool-Output Text Normalization

    /// Extracts clean normalized source blocks from line-numbered tool outputs (`"  12\t..."`,
    /// `"12|..."`, `"12→..."`) and JSON-escaped multiline strings (`\n`, `\t`, `\"`, `\\`).
    static func extractNormalizedBlocks(from text: String) -> [String] {
        var blocks: [String] = []

        // Pass 1: Line-numbered code/file views (require >= 4 consecutive numbered lines).
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        var run: [String] = []
        var expectedNumber: Int?
        func flushRun() {
            if run.count >= 4 {
                blocks.append(run.joined(separator: "\n"))
            }
            run.removeAll(keepingCapacity: true)
            expectedNumber = nil
        }
        for line in lines {
            if let (num, stripped) = stripLineNumberPrefix(line) {
                if let exp = expectedNumber, num == exp {
                    run.append(stripped)
                    expectedNumber = num + 1
                } else {
                    flushRun()
                    run.append(stripped)
                    expectedNumber = num + 1
                }
            } else {
                flushRun()
            }
        }
        flushRun()

        // Pass 2: JSON-escaped multiline strings (e.g. `"import Foundation\\n\\nstruct Foo {\\n..."`).
        if text.contains("\\n") {
            let unescaped = extractJSONEscapedStrings(from: text)
            blocks.append(contentsOf: unescaped)
        }

        return blocks
    }

    /// Parses leading optional spaces + digits + delimiter (`\t`, `→`, `|`, `: `).
    private static func stripLineNumberPrefix(_ line: Substring) -> (Int, String)? {
        var idx = line.startIndex
        while idx < line.endIndex && line[idx] == " " { idx = line.index(after: idx) }
        let numStart = idx
        while idx < line.endIndex, let ascii = line[idx].asciiValue, ascii >= 48 && ascii <= 57 {
            idx = line.index(after: idx)
        }
        guard idx > numStart, idx < line.endIndex, let num = Int(line[numStart..<idx]) else {
            return nil
        }
        let delim = line[idx]
        if delim == "\t" || delim == "|" || delim == "→" {
            var contentStart = line.index(after: idx)
            // Handle cat -n / Read variants like "  12 | code" or "  12→code".
            if delim == "|", contentStart < line.endIndex, line[contentStart] == " " {
                contentStart = line.index(after: contentStart)
            }
            return (num, String(line[contentStart...]))
        }
        if delim == ":" {
            let next = line.index(after: idx)
            if next < line.endIndex, line[next] == " " || line[next] == "\t" {
                return (num, String(line[line.index(after: next)...]))
            }
        }
        return nil
    }

    /// Scans for quoted JSON string literals containing at least two `\n` escapes and unescapes them.
    private static func extractJSONEscapedStrings(from text: String) -> [String] {
        var results: [String] = []
        let bytes = Array(text.utf8)
        let n = bytes.count
        var i = 0
        while i < n {
            if bytes[i] == 34 { // '"'
                let start = i + 1
                var j = start
                var newlineEscapes = 0
                var escaped = false
                while j < n {
                    let b = bytes[j]
                    if escaped {
                        if b == 110 { newlineEscapes += 1 } // 'n'
                        escaped = false
                    } else if b == 92 { // '\\'
                        escaped = true
                    } else if b == 34 {
                        break
                    } else if b == 10 {
                        // Raw newline inside quotes -> not a single-line JSON string literal.
                        j = n
                        break
                    }
                    j += 1
                }
                if j < n, bytes[j] == 34, newlineEscapes >= 2, j - start >= 32 {
                    let slice = Data(bytes[i...j])
                    if let decoded = try? JSONSerialization.jsonObject(with: slice, options: [.fragmentsAllowed]) as? String,
                        decoded.count >= 24
                    {
                        results.append(decoded)
                        // Also check if the decoded JSON string ITSELF is line-numbered tool output!
                        let nested = decoded.split(separator: "\n", omittingEmptySubsequences: false)
                        var nRun: [String] = []
                        var exp: Int?
                        for l in nested {
                            if let (num, stripped) = stripLineNumberPrefix(l), (exp == nil || num == exp) {
                                nRun.append(stripped)
                                exp = num + 1
                            } else {
                                if nRun.count >= 4 { results.append(nRun.joined(separator: "\n")) }
                                nRun.removeAll(keepingCapacity: true)
                                exp = nil
                            }
                        }
                        if nRun.count >= 4 { results.append(nRun.joined(separator: "\n")) }
                    }
                    i = j + 1
                    continue
                }
            }
            i += 1
        }
        return results
    }
}
