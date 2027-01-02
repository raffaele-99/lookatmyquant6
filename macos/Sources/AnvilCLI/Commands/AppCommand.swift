import AnvilCore
import Foundation

/// Implements `anvil app [--build|--install|--system|--no-open]`.
enum AppCommand {
    static let optionSpecs: [OptionSpec] = [
        OptionSpec("help", short: "h"),
        OptionSpec("build"),
        OptionSpec("install"),
        OptionSpec("system"),
        OptionSpec("no-open"),
    ]

    static func run(args: [String]) async throws {
        if args.contains("--help") || args.contains("-h") {
            printHelp()
            return
        }

        let parsed = try ArgumentParser.parse(args, options: optionSpecs)
        let shouldBuild = parsed.hasFlag("build")
        let shouldInstall = parsed.hasFlag("install") || parsed.hasFlag("system")
        let systemInstall = parsed.hasFlag("system")
        let noOpen = parsed.hasFlag("no-open")

        var appURL = locateAppBundle()

        if shouldBuild {
            guard let buildScript = locateBuildScript() else {
                throw CLIError.runtime("Could not locate macos/build_app.sh from the current directory.")
            }
            let macosDir = buildScript.deletingLastPathComponent()
            print("Building \(AnvilPaths.appBundleName) via \(buildScript.path)...")
            let result = try await ProcessRunner.run(
                executablePath: "/bin/bash",
                arguments: [buildScript.path],
                currentDirectoryURL: macosDir,
                timeout: 600.0
            )
            if !result.succeeded {
                throw CLIError.runtime("build_app.sh failed (exit \(result.exitCode)):\n\(result.stderr)")
            }
            appURL = macosDir
                .appendingPathComponent("dist", isDirectory: true)
                .appendingPathComponent(AnvilPaths.appBundleName, isDirectory: true)
        }

        guard let sourceAppURL = appURL, FileManager.default.fileExists(atPath: sourceAppURL.path) else {
            throw CLIError.runtime("\(AnvilPaths.appBundleName) not found. Run 'anvil app --build' from the repository.")
        }

        var launchTarget = sourceAppURL

        if shouldInstall {
            let targetDir = systemInstall
                ? URL(fileURLWithPath: "/Applications", isDirectory: true)
                : AnvilPaths.homeDirectory().appendingPathComponent("Applications", isDirectory: true)
            try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)
            let destURL = targetDir.appendingPathComponent(AnvilPaths.appBundleName, isDirectory: true)
            if FileManager.default.fileExists(atPath: destURL.path) {
                try FileManager.default.removeItem(at: destURL)
            }
            try FileManager.default.copyItem(at: sourceAppURL, to: destURL)
            print("Installed \(AnvilPaths.appBundleName) to \(destURL.path)")
            launchTarget = destURL
        }

        if !noOpen {
            let result = try await ProcessRunner.run(
                executablePath: "/usr/bin/open",
                arguments: [launchTarget.path],
                timeout: 15.0
            )
            if !result.succeeded {
                throw CLIError.runtime("Failed to open \(launchTarget.path): \(result.stderr)")
            }
            print("Launched \(launchTarget.path)")
        }
    }

    // MARK: - Discovery Helpers

    private static func locateAppBundle() -> URL? {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        let home = AnvilPaths.homeDirectory()

        var candidates: [URL] = [
            cwd.appendingPathComponent("macos/dist/\(AnvilPaths.appBundleName)", isDirectory: true),
            cwd.appendingPathComponent("dist/\(AnvilPaths.appBundleName)", isDirectory: true),
            home.appendingPathComponent("Applications/\(AnvilPaths.appBundleName)", isDirectory: true),
            URL(fileURLWithPath: "/Applications/\(AnvilPaths.appBundleName)", isDirectory: true),
        ]

        // Walk up from current executable in case `anvil` is inside `macos/dist/` or `.build/`.
        if let argv0 = CommandLine.arguments.first {
            var dir = URL(fileURLWithPath: argv0).standardizedFileURL.deletingLastPathComponent()
            for _ in 0..<5 {
                candidates.append(dir.appendingPathComponent(AnvilPaths.appBundleName, isDirectory: true))
                candidates.append(dir.appendingPathComponent("dist/\(AnvilPaths.appBundleName)", isDirectory: true))
                candidates.append(dir.appendingPathComponent("macos/dist/\(AnvilPaths.appBundleName)", isDirectory: true))
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }

        return candidates.first { fm.fileExists(atPath: $0.path) }
    }

    private static func locateBuildScript() -> URL? {
        let fm = FileManager.default
        var current = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true).standardizedFileURL
        for _ in 0..<6 {
            let candidates = [
                current.appendingPathComponent("macos/build_app.sh"),
                current.appendingPathComponent("build_app.sh"),
            ]
            for candidate in candidates where fm.fileExists(atPath: candidate.path) {
                return candidate
            }
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { break }
            current = parent
        }
        return nil
    }

    static func printHelp() {
        print("""
        USAGE:
            anvil app [options]

        OPTIONS:
            --build             Rebuild Anvil.app via macos/build_app.sh before launching
            --install           Copy Anvil.app into ~/Applications
            --system            Copy Anvil.app into /Applications (implies --install)
            --no-open           Build or install without launching Anvil.app
            -h, --help          Show this help message
        """)
    }
}
