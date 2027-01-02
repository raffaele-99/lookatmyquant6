import AnvilCore
import AnvilServer
import Darwin
import Foundation

/// Native arm64 Swift 6 CLI entry point for `anvil`.
@main
struct AnvilCLI {
    static let version = AnvilServerInfo.protocolVersion

    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())

        guard let command = args.first else {
            printTopLevelHelp()
            return
        }

        if command == "--version" || command == "-V" || command == "version" {
            print("\(AnvilPaths.appName) \(version)")
            return
        }

        if command == "--help" || command == "-h" || command == "help" {
            printTopLevelHelp()
            return
        }

        let subArgs = Array(args.dropFirst())

        do {
            switch command {
            case "serve":
                try await ServeCommand.run(args: subArgs)
            case "generate":
                try await GenerateCommand.run(args: subArgs)
            case "info":
                try InfoCommand.run(args: subArgs)
            case "status":
                try await StatusCommand.run(args: subArgs)
            case "service":
                try await ServiceCommand.run(args: subArgs)
            case "app":
                try await AppCommand.run(args: subArgs)
            default:
                throw CLIError.usage("Unknown command '\(command)'. Run 'anvil --help' for usage.")
            }
        } catch let error as CLIError {
            writeStderr("anvil: \(error.localizedDescription)")
            Darwin.exit(error.exitCode)
        } catch {
            writeStderr("anvil: \(error.localizedDescription)")
            Darwin.exit(1)
        }
    }

    static func printTopLevelHelp() {
        print("""
        \(AnvilPaths.appName) \(version) — \(AnvilPaths.tagline)

        USAGE:
            anvil <command> [options]

        COMMANDS:
            serve <model>       Start the local OpenAI & Anthropic HTTP/SSE inference server
            generate <model>    Run one-shot text generation from a prompt or stdin
            info <model>        Inspect local checkpoint metadata without loading weights
            status              Show live server telemetry, LaunchAgent, and Tailscale state
            service <action>    Manage the background LaunchAgent, config, profiles, and logs
            app                 Launch, build, or install Anvil.app

        OPTIONS:
            -V, --version       Print version information
            -h, --help          Show this help message

        Run 'anvil <command> --help' for command-specific options.
        """)
    }
}
