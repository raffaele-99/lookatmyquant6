import AppKit
import SwiftUI

public enum AnvilTheme {
    public static let canvas = adaptiveColor(light: 0xF5F5F7, dark: 0x101012)
    public static let stage = adaptiveColor(light: 0xFFFFFF, dark: 0x000000)
    public static let surface = adaptiveColor(light: 0xFFFFFF, dark: 0x1C1C1E)
    public static let surfaceElevated = adaptiveColor(light: 0xF3F4F7, dark: 0x29292D)
    public static let steel = adaptiveColor(light: 0x5F6065, dark: 0xB3B4BA)
    public static let chrome = adaptiveColor(light: 0xABADB4, dark: 0xCACBD0)
    public static let separator = adaptiveColor(light: 0xDBDCE0, dark: 0x323235)
    public static let accent = Color(nsColor: .controlAccentColor)
    public static let chartPrimary = adaptiveColor(light: 0x0068D5, dark: 0x49AEFF)
    public static let chartSecondary = adaptiveColor(light: 0x7952BC, dark: 0xC699FF)

    public static let statusReady = Color(nsColor: .systemGreen)
    public static let statusWarning = Color(nsColor: .systemOrange)
    public static let statusError = Color(nsColor: .systemRed)
    public static let statusInactive = steel

    public static let cardRadius: CGFloat = 20
    public static let sectionSpacing: CGFloat = 22
    public static let contentPadding: CGFloat = 28
    public static let sidebarWidth: CGFloat = 202
    public static let defaultWindowSize = NSSize(width: 1120, height: 800)
    public static let minimumWindowSize = NSSize(width: 880, height: 600)
    public static let popoverWidth: CGFloat = 340

    private static func adaptiveColor(light: UInt32, dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let hex = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
            return NSColor(
                srgbRed: CGFloat((hex >> 16) & 0xFF) / 255,
                green: CGFloat((hex >> 8) & 0xFF) / 255,
                blue: CGFloat(hex & 0xFF) / 255,
                alpha: 1
            )
        })
    }
}
