import AppKit

/// The status that the Anvil menu bar item displays.
public enum AnvilMenuBarState: Sendable {
    /// The server is offline.
    case stopped
    /// The server can accept requests.
    case ready
    /// The model is loading into memory.
    case loading
    /// The model is generating tokens.
    case generating
    /// The model drive needs attention.
    case driveWarning
    /// The server encountered an error.
    case error
}

/// Draws monochrome template images for the Anvil menu bar item.
public enum AnvilMenuBarGlyph {
    /// Returns an 18-point square image that AppKit can tint for the current appearance.
    @MainActor
    public static func image(for state: AnvilMenuBarState) -> NSImage {
        let image = NSImage(size: NSSize(width: 18, height: 18), flipped: true) { bounds in
            guard let context = NSGraphicsContext.current?.cgContext else { return false }
            context.saveGState()
            defer { context.restoreGState() }

            // Each unit on this grid covers one pixel on a 2× display.
            context.translateBy(x: bounds.minX, y: bounds.minY)
            context.scaleBy(x: bounds.width / 36, y: bounds.height / 36)
            context.setFillColor(gray: 0, alpha: 1)
            draw(state, in: context)
            return true
        }
        image.isTemplate = true
        return image
    }

    private static func draw(_ state: AnvilMenuBarState, in context: CGContext) {
        let path = silhouette(compact: state == .driveWarning)
        switch state {
        case .stopped, .loading:
            addInterior(to: path, filledBase: state == .loading)
        case .ready:
            break
        case .generating:
            let cuts = CGMutablePath()
            cuts.move(to: CGPoint(x: 16, y: 11))
            cuts.addLine(to: CGPoint(x: 13.5, y: 15.5))
            cuts.move(to: CGPoint(x: 22, y: 11))
            cuts.addLine(to: CGPoint(x: 19.5, y: 15.5))
            path.addPath(cuts.copy(strokingWithWidth: 3, lineCap: .round, lineJoin: .round, miterLimit: 1))
        case .driveWarning:
            let badge = CGRect(x: 18, y: 15, width: 17, height: 17)
            let stem = CGRect(x: 25, y: 18, width: 3, height: 7)
            context.addEllipse(in: badge)
            context.addPath(CGPath(roundedRect: stem, cornerWidth: 1.5, cornerHeight: 1.5, transform: nil))
            context.addEllipse(in: CGRect(x: 25, y: 27, width: 3, height: 3))
            context.fillPath(using: .evenOdd)

            // Leave two clear pixels between the badge and the anvil.
            context.addRect(CGRect(x: 0, y: 0, width: 36, height: 36))
            context.addEllipse(in: badge.insetBy(dx: -2, dy: -2))
            context.clip(using: .evenOdd)
        case .error:
            context.addRect(CGRect(x: 0, y: 0, width: 36, height: 36))
            context.move(to: CGPoint(x: 3, y: 0))
            context.addLine(to: CGPoint(x: 7, y: 0))
            context.addLine(to: CGPoint(x: 28, y: 36))
            context.addLine(to: CGPoint(x: 24, y: 36))
            context.closePath()
            context.clip(using: .evenOdd)
        }
        context.addPath(path)
        context.fillPath(using: .evenOdd)
    }

    private static func silhouette(compact: Bool) -> CGMutablePath {
        func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            guard compact else { return CGPoint(x: x, y: y) }
            return CGPoint(x: (0.8 * x).rounded(), y: (0.75 * y + 1.5).rounded())
        }

        let path = CGMutablePath()
        path.move(to: point(3, 6))
        path.addLine(to: point(22, 6))
        path.addQuadCurve(to: point(24, 8), control: point(24, 6))
        path.addLine(to: point(34, 8))
        path.addQuadCurve(to: point(34.5, 10), control: point(35.5, 8))
        path.addCurve(to: point(23, 17), control1: point(32, 14), control2: point(28, 16))
        path.addCurve(to: point(25, 24), control1: point(19, 18), control2: point(20, 23))
        path.addQuadCurve(to: point(27, 26), control: point(27, 24))
        path.addLine(to: point(27, 28))
        path.addQuadCurve(to: point(25, 30), control: point(27, 30))
        path.addLine(to: point(8, 30))
        path.addQuadCurve(to: point(6, 28), control: point(6, 30))
        path.addLine(to: point(6, 26))
        path.addQuadCurve(to: point(8, 24), control: point(6, 24))
        path.addCurve(to: point(3, 13), control1: point(15, 23), control2: point(12, 14))
        path.addQuadCurve(to: point(1, 11), control: point(1, 13))
        path.addLine(to: point(1, 8))
        path.addQuadCurve(to: point(3, 6), control: point(1, 6))
        path.closeSubpath()
        return path
    }

    // Keep the outline inside the same silhouette at both fill levels.
    private static func addInterior(to path: CGMutablePath, filledBase: Bool) {
        path.move(to: CGPoint(x: 4, y: 9))
        path.addLine(to: CGPoint(x: 21, y: 9))
        path.addQuadCurve(to: CGPoint(x: 23, y: 11), control: CGPoint(x: 21, y: 11))
        path.addLine(to: CGPoint(x: 30, y: 11))
        path.addQuadCurve(to: CGPoint(x: 22, y: 14), control: CGPoint(x: 28, y: 13))
        path.addQuadCurve(to: CGPoint(x: 18, y: 18), control: CGPoint(x: 19, y: 15))
        if filledBase {
            path.addLine(to: CGPoint(x: 14, y: 18))
        } else {
            path.addQuadCurve(to: CGPoint(x: 25, y: 27), control: CGPoint(x: 16, y: 25))
            path.addLine(to: CGPoint(x: 8, y: 27))
            path.addQuadCurve(to: CGPoint(x: 14, y: 18), control: CGPoint(x: 16, y: 25))
        }
        path.addQuadCurve(to: CGPoint(x: 4, y: 10), control: CGPoint(x: 13, y: 12))
        path.closeSubpath()
    }
}
