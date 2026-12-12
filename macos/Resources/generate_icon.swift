#!/usr/bin/env swift
import AppKit
import CoreGraphics
import Foundation

/// Generates a full macOS `.iconset` directory with a crisp geometric quantized-prism AppIcon.
/// Usage: swift generate_icon.swift /path/to/AppIcon.iconset

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: generate_icon.swift <output.iconset>\n", stderr)
    exit(2)
}

let outputDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let fm = FileManager.default
try? fm.removeItem(at: outputDir)
try fm.createDirectory(at: outputDir, withIntermediateDirectories: true)

func renderIcon(pixels: Int) -> Data {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: pixels,
        pixelsHigh: pixels,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    rep.size = NSSize(width: pixels, height: pixels)

    NSGraphicsContext.saveGraphicsState()
    let nsCtx = NSGraphicsContext(bitmapImageRep: rep)!
    NSGraphicsContext.current = nsCtx
    let ctx = nsCtx.cgContext

    let s = CGFloat(pixels)
    let colorSpace = CGColorSpaceCreateDeviceRGB()

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.interpolationQuality = .high

    // macOS app icon outer margin (~9.7% inset squircle)
    let inset = s * 0.092
    let tileRect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let cornerRadius = tileRect.width * 0.225
    let squirclePath = CGPath(
        roundedRect: tileRect,
        cornerWidth: cornerRadius,
        cornerHeight: cornerRadius,
        transform: nil
    )

    // Subtle drop shadow under tile
    ctx.saveGState()
    ctx.setShadow(
        offset: CGSize(width: 0, height: -s * 0.018),
        blur: s * 0.045,
        color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.35)
    )
    ctx.addPath(squirclePath)
    ctx.setFillColor(CGColor(red: 0.07, green: 0.09, blue: 0.16, alpha: 1.0))
    ctx.fillPath()
    ctx.restoreGState()

    // Clip to squircle for backdrop & prism artwork
    ctx.saveGState()
    ctx.addPath(squirclePath)
    ctx.clip()

    // Deep midnight-indigo to slate-teal radial/linear backdrop
    let bgColors = [
        CGColor(red: 0.05, green: 0.08, blue: 0.17, alpha: 1.0),
        CGColor(red: 0.09, green: 0.14, blue: 0.28, alpha: 1.0),
        CGColor(red: 0.07, green: 0.20, blue: 0.32, alpha: 1.0),
    ] as CFArray
    let bgGradient = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 0.55, 1.0])!
    ctx.drawLinearGradient(
        bgGradient,
        start: CGPoint(x: tileRect.minX, y: tileRect.minY),
        end: CGPoint(x: tileRect.maxX, y: tileRect.maxY),
        options: []
    )

    // Soft glowing halo behind the quantized prism
    let glowColors = [
        CGColor(red: 0.22, green: 0.78, blue: 0.96, alpha: 0.30),
        CGColor(red: 0.45, green: 0.35, blue: 0.95, alpha: 0.10),
        CGColor(red: 0.05, green: 0.08, blue: 0.17, alpha: 0.0),
    ] as CFArray
    let glowGradient = CGGradient(colorsSpace: colorSpace, colors: glowColors, locations: [0.0, 0.48, 1.0])!
    let center = CGPoint(x: s * 0.5, y: s * 0.51)
    ctx.drawRadialGradient(
        glowGradient,
        startCenter: center,
        startRadius: 0,
        endCenter: center,
        endRadius: tileRect.width * 0.52,
        options: []
    )

    // Subtle quantized lattice dots in the background (only visible at >= 64px)
    if pixels >= 64 {
        let gridSteps = 7
        let margin = tileRect.width * 0.14
        let usable = tileRect.width - margin * 2
        let step = usable / CGFloat(gridSteps - 1)
        let dotR = max(1.0, s * 0.005)
        ctx.setFillColor(CGColor(red: 0.65, green: 0.85, blue: 1.0, alpha: 0.14))
        for gx in 0..<gridSteps {
            for gy in 0..<gridSteps {
                let x = tileRect.minX + margin + CGFloat(gx) * step
                let y = tileRect.minY + margin + CGFloat(gy) * step
                ctx.fillEllipse(in: CGRect(x: x - dotR, y: y - dotR, width: dotR * 2, height: dotR * 2))
            }
        }
    }

    // Isometric hexagonal quantized prism geometry
    let r = tileRect.width * 0.335
    let dx = r * cos(.pi / 6.0)
    let dy = r * sin(.pi / 6.0)

    let topVertex = CGPoint(x: center.x, y: center.y + r)
    let topRight = CGPoint(x: center.x + dx, y: center.y + dy)
    let bottomRight = CGPoint(x: center.x + dx, y: center.y - dy)
    let bottomVertex = CGPoint(x: center.x, y: center.y - r)
    let bottomLeft = CGPoint(x: center.x - dx, y: center.y - dy)
    let topLeft = CGPoint(x: center.x - dx, y: center.y + dy)

    func fillFacet(_ points: [CGPoint], colors: [CGColor], start: CGPoint, end: CGPoint) {
        ctx.saveGState()
        let path = CGMutablePath()
        path.addLines(between: points)
        path.closeSubpath()
        ctx.addPath(path)
        ctx.clip()
        let grad = CGGradient(colorsSpace: colorSpace, colors: colors as CFArray, locations: [0.0, 1.0])!
        ctx.drawLinearGradient(grad, start: start, end: end, options: [])
        ctx.restoreGState()
    }

    // Top face (bright cyan -> glacier blue)
    fillFacet(
        [topVertex, topRight, center, topLeft],
        colors: [
            CGColor(red: 0.56, green: 0.96, blue: 1.00, alpha: 1.0),
            CGColor(red: 0.22, green: 0.72, blue: 0.98, alpha: 1.0),
        ],
        start: topVertex,
        end: center
    )

    // Left face (cobalt -> deep violet)
    fillFacet(
        [topLeft, center, bottomVertex, bottomLeft],
        colors: [
            CGColor(red: 0.24, green: 0.52, blue: 0.96, alpha: 1.0),
            CGColor(red: 0.38, green: 0.26, blue: 0.86, alpha: 1.0),
        ],
        start: topLeft,
        end: bottomVertex
    )

    // Right face (emerald-teal -> warm amber prism refraction accent)
    fillFacet(
        [center, topRight, bottomRight, bottomVertex],
        colors: [
            CGColor(red: 0.14, green: 0.78, blue: 0.78, alpha: 1.0),
            CGColor(red: 0.12, green: 0.36, blue: 0.64, alpha: 1.0),
        ],
        start: topRight,
        end: bottomVertex
    )

    // Inner quantized stepped crystal core (represents bit-packed trellis levels)
    let innerScale: CGFloat = 0.48
    let ir = r * innerScale
    let idx = ir * cos(.pi / 6.0)
    let idy = ir * sin(.pi / 6.0)
    let iTop = CGPoint(x: center.x, y: center.y + ir)
    let iTopRight = CGPoint(x: center.x + idx, y: center.y + idy)
    let iBottomRight = CGPoint(x: center.x + idx, y: center.y - idy)
    let iBottom = CGPoint(x: center.x, y: center.y - ir)
    let iBottomLeft = CGPoint(x: center.x - idx, y: center.y - idy)
    let iTopLeft = CGPoint(x: center.x - idx, y: center.y + idy)

    fillFacet(
        [iTop, iTopRight, center, iTopLeft],
        colors: [
            CGColor(red: 0.92, green: 0.99, blue: 1.0, alpha: 0.92),
            CGColor(red: 0.55, green: 0.92, blue: 1.0, alpha: 0.85),
        ],
        start: iTop,
        end: center
    )
    fillFacet(
        [iTopLeft, center, iBottom, iBottomLeft],
        colors: [
            CGColor(red: 0.56, green: 0.44, blue: 0.98, alpha: 0.90),
            CGColor(red: 0.24, green: 0.20, blue: 0.66, alpha: 0.88),
        ],
        start: iTopLeft,
        end: iBottom
    )
    fillFacet(
        [center, iTopRight, iBottomRight, iBottom],
        colors: [
            CGColor(red: 1.0, green: 0.76, blue: 0.36, alpha: 0.92),
            CGColor(red: 0.92, green: 0.42, blue: 0.48, alpha: 0.88),
        ],
        start: iTopRight,
        end: iBottom
    )

    // Crisp vector edge highlights
    let strokeW = max(1.0, s * 0.011)
    ctx.setLineWidth(strokeW)
    ctx.setLineJoin(.round)
    ctx.setLineCap(.round)
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.55))

    let outerHex = CGMutablePath()
    outerHex.addLines(between: [topVertex, topRight, bottomRight, bottomVertex, bottomLeft, topLeft])
    outerHex.closeSubpath()
    ctx.addPath(outerHex)
    ctx.strokePath()

    ctx.setLineWidth(max(0.8, s * 0.008))
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.45))
    for v in [topLeft, topRight, bottomVertex] {
        ctx.move(to: center)
        ctx.addLine(to: v)
    }
    ctx.strokePath()

    // Subtle metallic top inner bezel on the squircle
    ctx.addPath(squirclePath)
    ctx.setLineWidth(max(1.0, s * 0.012))
    ctx.setStrokeColor(CGColor(red: 0.75, green: 0.90, blue: 1.0, alpha: 0.22))
    ctx.strokePath()

    ctx.restoreGState()
    NSGraphicsContext.restoreGraphicsState()

    return rep.representation(using: .png, properties: [:])!
}

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (filename, size) in specs {
    let data = renderIcon(pixels: size)
    let dest = outputDir.appendingPathComponent(filename)
    try data.write(to: dest)
}
