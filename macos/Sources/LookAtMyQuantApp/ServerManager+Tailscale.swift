import AppKit
import Foundation
import LookAtMyQuantCore

extension ServerManager {
    /// Refreshes local Tailscale CLI availability, tailnet status, and active `tailscale serve` state.
    public func refreshTailscaleState() async {
        guard let cli = TailscaleService.discoverCLI() else {
            tailscaleState = .unavailable
            return
        }

        let targetPort = config.port
        let statusRes = await Self.runCommand(executablePath: cli, arguments: ["status", "--json"], timeoutSeconds: 5.0)
        guard statusRes.exitCode == 0, let statusData = statusRes.stdout.data(using: .utf8) else {
            tailscaleState = TailscaleServeState(installed: true, running: false, isServing: false, cliPath: cli)
            return
        }
        let parsedStatus = TailscaleService.parseStatusJSON(statusData)
        guard parsedStatus.running else {
            tailscaleState = TailscaleServeState(
                installed: true,
                running: false,
                isServing: false,
                nodeDNSName: parsedStatus.dnsName,
                cliPath: cli
            )
            return
        }

        let serveRes = await Self.runCommand(
            executablePath: cli,
            arguments: ["serve", "status", "--json"],
            timeoutSeconds: 5.0
        )
        let serveData = serveRes.stdout.data(using: .utf8) ?? Data()
        let parsedServe = TailscaleService.parseServeStatusJSON(serveData, targetPort: targetPort)

        tailscaleState = TailscaleServeState(
            installed: true,
            running: true,
            isServing: parsedServe.isServing,
            activeHTTPSPort: parsedServe.activeHTTPSPort,
            serveURL: parsedServe.serveURL,
            nodeDNSName: parsedStatus.dnsName,
            cliPath: cli,
            occupiedHTTPSPorts: parsedServe.occupiedHTTPSPorts
        )
    }

    /// Enables or disables `tailscale serve` for the active local port without restarting the model server.
    public func toggleTailscaleServe(_ enable: Bool) async {
        guard !isTailscaleActionInFlight else { return }
        guard let cli = tailscaleState.cliPath ?? TailscaleService.discoverCLI() else {
            showNotice("Tailscale CLI not found.")
            return
        }

        isTailscaleActionInFlight = true
        defer { isTailscaleActionInFlight = false }

        let args: [String]
        if enable {
            args = TailscaleService.enableArguments(
                localPort: config.port,
                occupiedHTTPSPorts: tailscaleState.occupiedHTTPSPorts
            )
        } else {
            args = TailscaleService.disableArguments(httpsPort: tailscaleState.activeHTTPSPort ?? 443)
        }

        let result = await Self.runCommand(executablePath: cli, arguments: args, timeoutSeconds: 10.0)
        await refreshTailscaleState()

        if result.exitCode != 0 {
            let err = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            showNotice(err.isEmpty ? "Tailscale Serve failed (exit \(result.exitCode))." : err)
        } else if enable, let url = tailscaleState.apiBaseURL {
            showNotice("Tailscale Serve active at \(url)")
        } else if !enable {
            showNotice("Tailscale Serve stopped.")
        }
    }

    /// Copies the active Tailscale HTTPS OpenAI API base URL (`/v1`) to the clipboard.
    public func copyTailscaleAPIURL() {
        guard let apiURL = tailscaleState.apiBaseURL else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(apiURL, forType: .string)
    }
}
