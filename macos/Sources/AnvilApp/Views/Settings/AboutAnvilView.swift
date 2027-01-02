import AnvilCore
import AppKit
import SwiftUI

public struct AboutAnvilView: View {
    private let state: AnvilAppState

    public init(state: AnvilAppState) {
        self.state = state
    }

    static var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.0.1"
    }

    public var body: some View {
        VStack(spacing: 10) {
            Image(nsImage: NSApplication.shared.applicationIconImage)
                .resizable()
                .scaledToFit()
                .frame(width: 118, height: 118)
                .accessibilityHidden(true)
            Text(AnvilPaths.appName)
                .font(.largeTitle.weight(.semibold))
            Text("Version \(Self.version)")
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
            VStack(spacing: 6) {
                Text(AnvilPaths.tagline)
                Text(state.hardware.summaryLabel)
            }
            .font(.callout.monospacedDigit())
            .foregroundStyle(.secondary)
            .textSelection(.enabled)
            .padding(.top, 10)
        }
        .multilineTextAlignment(.center)
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(AnvilTheme.canvas)
        .tint(AnvilTheme.accent)
    }
}
