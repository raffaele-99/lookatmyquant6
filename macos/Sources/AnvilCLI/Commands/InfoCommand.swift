import AnvilCore
import AnvilEngine
import Foundation

/// Implements `anvil info <model>` (zero-weight checkpoint metadata inspection).
enum InfoCommand {
    static let optionSpecs: [OptionSpec] = [
        OptionSpec("help", short: "h"),
        OptionSpec("hf-home", takesValue: true),
    ]

    static func run(args: [String]) throws {
        if args.contains("--help") || args.contains("-h") {
            printHelp()
            return
        }

        let parsed = try ArgumentParser.parse(args, options: optionSpecs)
        guard let model = parsed.positionals.first, !model.isEmpty else {
            throw CLIError.usage("Missing required <model> argument. Usage: anvil info <model>")
        }

        let inspection = try CLIBackendHook.inspectCheckpoint(
            at: model,
            hfHome: parsed.string("hf-home")
        )
        try printJSON(inspection)
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil info <model> [--hf-home <path>]

        DESCRIPTION:
            Reads checkpoint metadata (family, format, architecture, layers, context,
            drafter availability, and disk size) as JSON without loading weight tensors.

        OPTIONS:
            --hf-home <path>    Override Hugging Face cache directory
            -h, --help          Show this help message
        """)
    }
}
