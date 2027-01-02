import AnvilCore
import AnvilEngine
import Darwin
import Foundation

/// Implements `anvil generate <model> [-p <prompt> | stdin] [options]`.
enum GenerateCommand {
    static let optionSpecs: [OptionSpec] = [
        OptionSpec("help", short: "h"),
        OptionSpec("prompt", short: "p", takesValue: true),
        OptionSpec("max-tokens", takesValue: true),
        OptionSpec("temp", takesValue: true),
        OptionSpec("temperature", takesValue: true),
        OptionSpec("top-p", takesValue: true),
        OptionSpec("top-k", takesValue: true),
        OptionSpec("min-p", takesValue: true),
        OptionSpec("seed", takesValue: true),
        OptionSpec("dflash2"),
        OptionSpec("drafter", takesValue: true),
        OptionSpec("ane-prefill", takesValue: true),
        OptionSpec("global-kv", takesValue: true),
        OptionSpec("context", takesValue: true),
        OptionSpec("reasoning-effort", takesValue: true),
        OptionSpec("no-thinking"),
        OptionSpec("system", takesValue: true),
        OptionSpec("raw"),
        OptionSpec("stats"),
        OptionSpec("json"),
    ]

    static func run(args: [String]) async throws {
        if args.contains("--help") || args.contains("-h") {
            printHelp()
            return
        }

        let parsed = try ArgumentParser.parse(args, options: optionSpecs)
        guard let model = parsed.positionals.first, !model.isEmpty else {
            throw CLIError.usage("Missing required <model> argument. Usage: anvil generate <model> -p <prompt>")
        }

        let promptText: String
        if let explicit = parsed.string("prompt") {
            promptText = explicit
        } else if parsed.positionals.count > 1 {
            promptText = parsed.positionals.dropFirst().joined(separator: " ")
        } else if isatty(STDIN_FILENO) == 0 {
            let stdinData = FileHandle.standardInput.readDataToEndOfFile()
            promptText = String(decoding: stdinData, as: UTF8.self)
        } else {
            throw CLIError.usage("Provide a prompt with -p <prompt> or pipe text on stdin.")
        }

        var config = AnvilConfiguration(model: model)
        if let context = try parsed.int("context") { config.context = context }
        if let kv = parsed.string("global-kv") { config.globalKv = kv }
        if parsed.hasFlag("dflash2") { config.drafter = "dflash2" }
        if let drafter = parsed.string("drafter") { config.drafter = drafter }
        if let ane = parsed.string("ane-prefill") { config.anePrefill = ane }
        if let effort = parsed.string("reasoning-effort") { config.reasoningEffort = effort }

        let maxTokens = try parsed.int("max-tokens") ?? 1024
        let temp = Float(try parsed.double("temperature") ?? parsed.double("temp") ?? 0.0)
        let topP = Float(try parsed.double("top-p") ?? 1.0)
        let topK = try parsed.int("top-k") ?? 0
        let minP = Float(try parsed.double("min-p") ?? 0.0)
        let seed = try parsed.uint64("seed")
        let isRaw = parsed.hasFlag("raw")
        let showStats = parsed.hasFlag("stats")
        let emitJSON = parsed.hasFlag("json")
        let showThinking = !parsed.hasFlag("no-thinking")

        let request: GenerationRequest
        if isRaw {
            request = GenerationRequest(
                messages: [],
                rawPrompt: promptText,
                maxTokens: maxTokens,
                temperature: temp,
                topP: topP,
                topK: topK,
                minP: minP,
                seed: seed,
                reasoningEffort: config.reasoningEffort,
                usePromptCache: false
            )
        } else {
            var messages: [ChatMessage] = []
            if let system = parsed.string("system"), !system.isEmpty {
                messages.append(ChatMessage(role: "system", content: system))
            }
            messages.append(ChatMessage(role: "user", content: promptText))
            request = GenerationRequest(
                messages: messages,
                rawPrompt: nil,
                maxTokens: maxTokens,
                temperature: temp,
                topP: topP,
                topK: topK,
                minP: minP,
                seed: seed,
                reasoningEffort: config.reasoningEffort,
                usePromptCache: false
            )
        }

        let backend = try await CLIBackendHook.loadBackend(
            configuration: config,
            onDownloadProgress: { _ in }
        )
        var reasoning = ""
        var content = ""
        var toolCalls: [ParsedToolCall] = []
        var finalUsage: GenerationUsage?
        var finalMetric: RequestMetric?
        var finalFinishReason = "stop"

        do {
            var text = PlainTextStream()
            defer { text.finish() }
            for try await event in backend.generate(request: request) {
                switch event {
                case .reasoning(let delta):
                    if emitJSON {
                        reasoning += delta
                    } else if showThinking {
                        text.write(delta, reasoning: true)
                    }
                case .content(let delta):
                    if emitJSON {
                        content += delta
                    } else {
                        text.write(delta, reasoning: false)
                    }
                case .toolCall(let call):
                    toolCalls.append(call)
                case .completed(let usage, let finishReason, let metric):
                    finalUsage = usage
                    finalFinishReason = finishReason
                    finalMetric = metric
                }
            }
        } catch {
            await backend.close()
            throw error
        }

        let aneDispatches = emitJSON ? await backend.aneDispatchCount() : nil
        await backend.close()

        if emitJSON {
            struct GenerateJSONOutput: Encodable {
                let model: String
                let content: String
                let reasoning: String
                let toolCalls: [ParsedToolCall]
                let finishReason: String
                let usage: GenerationUsage?
                let metrics: RequestMetric?
                let aneDispatches: Int?

                enum CodingKeys: String, CodingKey {
                    case model
                    case content
                    case reasoning
                    case toolCalls = "tool_calls"
                    case finishReason = "finish_reason"
                    case usage
                    case metrics
                    case aneDispatches = "ane_dispatches"
                }
            }
            try printJSON(
                GenerateJSONOutput(
                    model: backend.modelId,
                    content: content,
                    reasoning: reasoning,
                    toolCalls: toolCalls,
                    finishReason: finalFinishReason,
                    usage: finalUsage,
                    metrics: finalMetric,
                    aneDispatches: aneDispatches
                )
            )
        } else if showStats, let metric = finalMetric {
            let prefill = metric.prefillTps.map(AnvilFormatting.tokensPerSecond) ?? "n/a"
            let decode = metric.decodeTps.map(AnvilFormatting.tokensPerSecond) ?? "n/a"
            let ttft = metric.ttftMs.map(AnvilFormatting.milliseconds) ?? "n/a"
            writeStderr("stats: prompt=\(metric.promptTokens) gen=\(metric.genTokens) prefill=\(prefill) decode=\(decode) ttft=\(ttft)")
        }
    }

    /// Streams text without buffering the completion. Closes partial reasoning at the token limit.
    private struct PlainTextStream {
        private var isThinking = false
        private var needsNewline = false

        mutating func write(_ delta: String, reasoning: Bool) {
            guard !delta.isEmpty else { return }
            if reasoning != isThinking {
                finish()
                if reasoning { writeStdout("<think>\n") }
                isThinking = reasoning
            }
            writeStdout(delta)
            needsNewline = !delta.hasSuffix("\n")
        }

        mutating func finish() {
            if needsNewline { writeStdout("\n") }
            if isThinking { writeStdout("</think>\n\n") }
            needsNewline = false
            isThinking = false
        }
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil generate <model> [-p <prompt> | stdin] [options]

        OPTIONS:
            -p, --prompt <text>         Prompt string (reads stdin if omitted and piped)
            --max-tokens <n>            Maximum completion tokens (default: 1024)
            --temp <float>              Sampling temperature (default: 0.0)
            --temperature <float>       Alias for --temp
            --top-p <float>             Nucleus sampling top_p (default: 1.0)
            --top-k <int>               Top-k sampling limit (default: 0)
            --min-p <float>             Min-p sampling threshold (default: 0.0)
            --seed <uint64>             Deterministic RNG seed
            --dflash2                   Enable DFlash-2 speculative drafting
            --drafter <name|path>       Speculative drafter preset or path
            --ane-prefill <mode>        ANE prefill offload for Glimmer and Qwen4 (auto, on, off)
            --global-kv <dtype>         Global KV quantisation mode
            --context <tokens>          Context window length
            --reasoning-effort <lvl>    Reasoning effort level
            --no-thinking               Hide reasoning in plain text output
            --system <text>             System prompt message
            --raw                       Send prompt directly without chat template
            --stats                     Print throughput & latency telemetry to stderr
            --json                      Output structured JSON instead of plain text
            -h, --help                  Show this help message
        """)
    }
}
