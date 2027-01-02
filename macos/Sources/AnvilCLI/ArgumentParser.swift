import Darwin
import Foundation

// MARK: - CLI Error & Output Helpers

/// Structured error surfaced by `anvil` subcommands with a POSIX exit status.
enum CLIError: Error, LocalizedError, Sendable {
    /// Invalid command-line syntax or unknown flag (exit code 2).
    case usage(String)
    /// Runtime operational error (exit code 1).
    case runtime(String)

    var exitCode: Int32 {
        switch self {
        case .usage: return 2
        case .runtime: return 1
        }
    }

    var errorDescription: String? {
        switch self {
        case .usage(let message), .runtime(let message):
            return message
        }
    }
}

/// Writes a line to `stderr`.
func writeStderr(_ message: String) {
    let data = Data((message + "\n").utf8)
    try? FileHandle.standardError.write(contentsOf: data)
}

/// Writes raw text to `stdout` and flushes immediately for streaming tokens.
func writeStdout(_ text: String) {
    let data = Data(text.utf8)
    try? FileHandle.standardOutput.write(contentsOf: data)
    fflush(stdout)
}

/// Pretty-prints any `Encodable` value as sorted JSON to `stdout`.
func printJSON<T: Encodable>(_ value: T) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(value)
    if let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

// MARK: - Lightweight POSIX Signal Waiter

/// Awaits `SIGINT` or `SIGTERM` asynchronously using `DispatchSourceSignal`.
enum SignalWaiter {
    static func waitForTerminationSignal() async -> Int32 {
        _ = Darwin.signal(SIGINT, SIG_IGN)
        _ = Darwin.signal(SIGTERM, SIG_IGN)

        let stream = AsyncStream<Int32> { continuation in
            let queue = DispatchQueue(label: "com.anvil.cli.signals")
            let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: queue)
            let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: queue)

            sigInt.setEventHandler {
                continuation.yield(SIGINT)
                continuation.finish()
            }
            sigTerm.setEventHandler {
                continuation.yield(SIGTERM)
                continuation.finish()
            }
            continuation.onTermination = { _ in
                sigInt.cancel()
                sigTerm.cancel()
            }
            sigInt.resume()
            sigTerm.resume()
        }

        for await signal in stream {
            return signal
        }
        return SIGTERM
    }
}

// MARK: - Zero-Dependency Option Parser

/// Parsed command-line options and positional arguments.
struct ParsedArguments: Sendable {
    let positionals: [String]
    let flags: Set<String>
    let values: [String: String]

    func hasFlag(_ name: String) -> Bool {
        flags.contains(name)
    }

    func string(_ name: String) -> String? {
        values[name]
    }

    func int(_ name: String) throws -> Int? {
        guard let raw = values[name] else { return nil }
        guard let parsed = Int(raw) else {
            throw CLIError.usage("Option '--\(name)' requires an integer value, got '\(raw)'.")
        }
        return parsed
    }

    func uint64(_ name: String) throws -> UInt64? {
        guard let raw = values[name] else { return nil }
        guard let parsed = UInt64(raw) else {
            throw CLIError.usage("Option '--\(name)' requires a non-negative integer value, got '\(raw)'.")
        }
        return parsed
    }

    func double(_ name: String) throws -> Double? {
        guard let raw = values[name] else { return nil }
        guard let parsed = Double(raw), parsed.isFinite else {
            throw CLIError.usage("Option '--\(name)' requires a numeric value, got '\(raw)'.")
        }
        return parsed
    }
}

/// Option specification describing a single CLI flag or key-value option.
struct OptionSpec: Sendable {
    let canonicalName: String
    let shortName: String?
    let takesValue: Bool

    init(_ canonicalName: String, short: String? = nil, takesValue: Bool = false) {
        self.canonicalName = canonicalName
        self.shortName = short
        self.takesValue = takesValue
    }
}

/// Strict zero-dependency POSIX/GNU argument parser.
enum ArgumentParser {
    static func parse(
        _ args: [String],
        options: [OptionSpec]
    ) throws -> ParsedArguments {
        var byLong: [String: OptionSpec] = [:]
        var byShort: [String: OptionSpec] = [:]
        for spec in options {
            byLong[spec.canonicalName] = spec
            if let short = spec.shortName {
                byShort[short] = spec
            }
        }

        var positionals: [String] = []
        var flags = Set<String>()
        var values: [String: String] = [:]

        var index = 0
        var literalMode = false

        while index < args.count {
            let token = args[index]
            index += 1

            if literalMode {
                positionals.append(token)
                continue
            }

            if token == "--" {
                literalMode = true
                continue
            }

            if token.hasPrefix("--") {
                let body = String(token.dropFirst(2))
                if let eqIndex = body.firstIndex(of: "=") {
                    let name = String(body[..<eqIndex])
                    let val = String(body[body.index(after: eqIndex)...])
                    guard let spec = byLong[name] else {
                        throw CLIError.usage("Unknown option '--\(name)'.")
                    }
                    guard spec.takesValue else {
                        throw CLIError.usage("Flag '--\(name)' does not accept a value.")
                    }
                    values[spec.canonicalName] = val
                } else {
                    guard let spec = byLong[body] else {
                        throw CLIError.usage("Unknown option '--\(body)'.")
                    }
                    if spec.takesValue {
                        guard index < args.count else {
                            throw CLIError.usage("Option '--\(body)' requires a value.")
                        }
                        values[spec.canonicalName] = args[index]
                        index += 1
                    } else {
                        flags.insert(spec.canonicalName)
                    }
                }
                continue
            }

            if token.hasPrefix("-") && token.count == 2 {
                let short = String(token.dropFirst())
                guard let spec = byShort[short] else {
                    throw CLIError.usage("Unknown option '-\(short)'.")
                }
                if spec.takesValue {
                    guard index < args.count else {
                        throw CLIError.usage("Option '-\(short)' requires a value.")
                    }
                    values[spec.canonicalName] = args[index]
                    index += 1
                } else {
                    flags.insert(spec.canonicalName)
                }
                continue
            }

            positionals.append(token)
        }

        return ParsedArguments(positionals: positionals, flags: flags, values: values)
    }
}
