import AppKit

/// Main entry point for `Anvil.app`.
@main
@MainActor
enum AnvilMain {
    static func main() {
        let application = NSApplication.shared
        let delegate = AppDelegate()
        application.delegate = delegate
        application.run()
    }
}
