import Foundation

/// Order-preserving JSON object helpers shared by chat templates and tool output parsers.
enum ToolArgumentsJSON {
    /// Returns `true` when an `NSNumber` represents a JSON boolean (`true` / `false`).
    static func isBoolean(_ number: NSNumber) -> Bool {
        CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    /// Parses a tool call's `argumentsJSON` into ordered `(key, value)` pairs.
    ///
    /// Preserves the top-level JSON key order for deterministic prompts and KV prefix reuse.
    /// Empty or `null` payloads yield `[]`; invalid or non-object payloads wrap cleanly under `"input"`.
    static func orderedEntries(from argumentsJSON: String) -> [(String, Any)] {
        let trimmed = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "null" {
            return []
        }
        let data = Data(argumentsJSON.utf8)
        guard let parsed = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) else {
            return [("input", argumentsJSON)]
        }
        if parsed is NSNull {
            return []
        }
        guard let dict = parsed as? [String: Any] else {
            return [("input", parsed)]
        }
        var entries: [(String, Any)] = []
        entries.reserveCapacity(dict.count)
        var emitted = Set<String>()
        for key in orderedTopLevelKeys(from: data) {
            if let value = dict[key], emitted.insert(key).inserted {
                entries.append((key, value))
            }
        }
        for key in dict.keys.sorted() where !emitted.contains(key) {
            if let value = dict[key] {
                entries.append((key, value))
            }
        }
        return entries
    }

    /// Encodes a dictionary as compact JSON while preserving the caller's top-level key order.
    static func encodeOrderedObject(keys: [String], values: [String: Any]) -> String? {
        if keys.isEmpty { return "{}" }
        var pairs: [String] = []
        pairs.reserveCapacity(keys.count)
        var seen = Set<String>()
        let options: JSONSerialization.WritingOptions = [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]
        for key in keys {
            guard seen.insert(key).inserted, let value = values[key] else { continue }
            guard let keyData = try? JSONSerialization.data(withJSONObject: key, options: options),
                let valueData = try? JSONSerialization.data(withJSONObject: value, options: options)
            else { return nil }
            let encodedKey = String(decoding: keyData, as: UTF8.self)
            let encodedValue = String(decoding: valueData, as: UTF8.self)
            pairs.append("\(encodedKey):\(encodedValue)")
        }
        return "{" + pairs.joined(separator: ",") + "}"
    }

    /// Extracts top-level object keys in appearance order from validated JSON bytes.
    private static func orderedTopLevelKeys(from data: Data) -> [String] {
        let bytes = Array(data)
        let count = bytes.count
        var index = 0
        var keys: [String] = []
        var seen = Set<String>()

        func skipWhitespace() {
            while index < count {
                let b = bytes[index]
                if b == 32 || b == 9 || b == 10 || b == 13 {
                    index += 1
                } else {
                    break
                }
            }
        }

        func scanString() -> String? {
            guard index < count, bytes[index] == 34 else { return nil }
            let start = index
            index += 1
            while index < count {
                let b = bytes[index]
                if b == 92 {
                    index += 2
                } else if b == 34 {
                    index += 1
                    let slice = Data(bytes[start..<index])
                    return try? JSONSerialization.jsonObject(with: slice, options: [.fragmentsAllowed]) as? String
                } else {
                    index += 1
                }
            }
            return nil
        }

        func skipValue() {
            skipWhitespace()
            guard index < count else { return }
            switch bytes[index] {
            case 34:
                _ = scanString()
            case 123, 91:
                var depth = 0
                while index < count {
                    let b = bytes[index]
                    if b == 34 {
                        _ = scanString()
                        continue
                    }
                    if b == 123 || b == 91 {
                        depth += 1
                    } else if b == 125 || b == 93 {
                        depth -= 1
                        if depth == 0 {
                            index += 1
                            return
                        }
                    }
                    index += 1
                }
            default:
                while index < count {
                    let b = bytes[index]
                    if b == 44 || b == 125 || b == 93 || b == 32 || b == 9 || b == 10 || b == 13 {
                        return
                    }
                    index += 1
                }
            }
        }

        skipWhitespace()
        guard index < count, bytes[index] == 123 else { return [] }
        index += 1
        while index < count {
            skipWhitespace()
            if index >= count || bytes[index] == 125 { break }
            guard let key = scanString() else { break }
            if seen.insert(key).inserted {
                keys.append(key)
            }
            skipWhitespace()
            guard index < count, bytes[index] == 58 else { break }
            index += 1
            skipValue()
            skipWhitespace()
            if index < count, bytes[index] == 44 {
                index += 1
            }
        }
        return keys
    }
}
