#!/usr/bin/env swift
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Regenerate the standalone vector master with
// swift generate_icon.swift --svg > AnvilIcon.svg

/// The drawing uses top-left coordinates in a 1024-unit square.
struct Shape {
    let name: String
    let path: CGPath

    init(_ name: String, _ draw: (CGMutablePath) -> Void) {
        self.name = name
        let path = CGMutablePath()
        draw(path)
        self.path = path
    }
}

extension CGMutablePath {
    func move(_ x: CGFloat, _ y: CGFloat) {
        move(to: CGPoint(x: x, y: y))
    }

    func line(_ x: CGFloat, _ y: CGFloat) {
        addLine(to: CGPoint(x: x, y: y))
    }

    func curve(_ x1: CGFloat, _ y1: CGFloat, _ x2: CGFloat, _ y2: CGFloat, _ x: CGFloat, _ y: CGFloat) {
        addCurve(to: CGPoint(x: x, y: y), control1: CGPoint(x: x1, y: y1), control2: CGPoint(x: x2, y: y2))
    }
}

struct Stop {
    let offset: CGFloat
    let rgb: Int
    let opacity: CGFloat

    init(_ offset: CGFloat, _ rgb: Int, _ opacity: CGFloat = 1) {
        self.offset = offset
        self.rgb = rgb
        self.opacity = opacity
    }

    var components: [CGFloat] {
        [CGFloat(rgb >> 16) / 255, CGFloat((rgb >> 8) & 255) / 255, CGFloat(rgb & 255) / 255, opacity]
    }
}

enum Paint {
    case linear(CGFloat, CGFloat, CGFloat, CGFloat, [Stop])
    case radial(CGFloat, CGFloat, CGFloat, CGFloat, [Stop])
    case shadow(Int, opacity: CGFloat, offset: CGFloat, sigma: CGFloat)

    static func light(
        _ x: CGFloat, _ y: CGFloat, _ rx: CGFloat, _ ry: CGFloat, _ rgb: Int, _ opacity: CGFloat
    ) -> Self {
        .radial(
            x, y, rx, ry,
            [
                Stop(0, rgb, opacity), Stop(0.25, rgb, 0.8 * opacity), Stop(0.65, rgb, 0.29 * opacity),
                Stop(0.86, rgb, 0.055 * opacity), Stop(1, rgb, 0),
            ])
    }
}

struct Layer {
    let shape: Shape
    let paint: Paint
    let stroke: CGFloat
    let clip: Shape?

    init(_ shape: Shape, _ paint: Paint, stroke: CGFloat = 0, clip: Shape? = nil) {
        self.shape = shape
        self.paint = paint
        self.stroke = stroke
        self.clip = clip
    }
}

// MARK: - Vector artwork

func glassTile(inset: CGFloat) -> Shape {
    Shape("glass") { path in
        // Each corner has a flat tangent at both ends and a tighter central arc.
        let scale = (1024 - 2 * inset) / 824
        for index in 0..<4 {
            let transform = CGAffineTransform(translationX: 512, y: 512)
                .rotated(by: CGFloat(index) * .pi / 2)
                .scaledBy(x: scale, y: scale)
                .translatedBy(x: -512, y: -512)
            let start = CGPoint(x: 676, y: 100).applying(transform)
            if index == 0 { path.move(to: start) } else { path.addLine(to: start) }
            path.addCurve(
                to: CGPoint(x: 837, y: 134), control1: CGPoint(x: 758, y: 100),
                control2: CGPoint(x: 798, y: 107), transform: transform)
            path.addCurve(
                to: CGPoint(x: 890, y: 187), control1: CGPoint(x: 858, y: 148),
                control2: CGPoint(x: 876, y: 166), transform: transform)
            path.addCurve(
                to: CGPoint(x: 924, y: 348), control1: CGPoint(x: 917, y: 226),
                control2: CGPoint(x: 924, y: 266), transform: transform)
        }
        path.closeSubpath()
    }
}

/// Align the deck, step and foot to whole device pixels at the two smallest sizes.
func smallAnvil(pixels: Int) -> Shape {
    Shape("mark") { path in
        if pixels == 16 {
            path.move(256, 384)
            path.line(832, 384)
            path.curve(784, 480, 716, 506, 640, 512)
            path.curve(555, 519, 568, 630, 704, 640)
            path.line(704, 704)
            path.line(320, 704)
            path.line(320, 640)
            path.curve(454, 626, 449, 461, 256, 448)
        } else {
            path.move(224, 352)
            path.line(608, 352)
            path.line(640, 384)
            path.line(800, 384)
            path.curve(781, 446, 701, 491, 626, 501)
            path.curve(556, 515, 571, 622, 672, 640)
            path.line(672, 704)
            path.line(320, 704)
            path.line(320, 640)
            path.curve(446, 618, 425, 429, 224, 416)
        }
        path.closeSubpath()
    }
}

func anvil(inset: Bool) -> Shape {
    Shape(inset ? "polish" : "mark") { path in
        if inset {
            path.move(247, 371)
            path.line(612, 371)
            path.curve(617, 371, 620, 374, 620, 381)
            path.curve(620, 391, 625, 396, 635, 396)
            path.line(797, 396)
            path.curve(801, 396, 802, 398, 799, 403)
            path.curve(768, 454, 704, 491, 632, 500)
            path.curve(601, 503, 585, 524, 585, 554)
            path.curve(585, 598, 621, 629, 663, 636)
            path.curve(669, 637, 671, 640, 671, 647)
            path.line(671, 676)
            path.curve(671, 682, 668, 685, 663, 685)
            path.line(322, 685)
            path.curve(317, 685, 314, 682, 314, 676)
            path.line(314, 646)
            path.curve(314, 640, 317, 637, 323, 636)
            path.curve(368, 630, 400, 594, 400, 548)
            path.curve(400, 483, 334, 427, 247, 422)
            path.curve(242, 422, 240, 419, 240, 414)
            path.line(240, 379)
            path.curve(240, 374, 242, 371, 247, 371)
        } else {
            path.move(247, 365)
            path.line(612, 365)
            path.curve(621, 365, 626, 370, 626, 381)
            path.curve(626, 387, 629, 390, 635, 390)
            path.line(797, 390)
            path.curve(807, 390, 809, 398, 804, 406)
            path.curve(772, 460, 706, 497, 633, 506)
            path.curve(605, 509, 591, 529, 591, 554)
            path.curve(591, 595, 624, 624, 664, 630)
            path.curve(673, 631, 677, 636, 677, 646)
            path.line(677, 677)
            path.curve(677, 686, 672, 691, 663, 691)
            path.line(322, 691)
            path.curve(313, 691, 308, 686, 308, 677)
            path.line(308, 646)
            path.curve(308, 636, 313, 631, 322, 630)
            path.curve(364, 624, 394, 591, 394, 548)
            path.curve(394, 486, 330, 432, 246, 428)
            path.curve(238, 428, 234, 424, 234, 416)
            path.line(234, 378)
            path.curve(234, 370, 239, 365, 247, 365)
        }
        path.closeSubpath()
    }
}

func artwork(pixels: Int = 1024) -> [Layer] {
    let small = pixels <= 32
    let glass = glassTile(inset: pixels == 16 ? 128 : pixels == 32 ? 96 : 100)
    let mark = small ? smallAnvil(pixels: pixels) : anvil(inset: false)
    let face = small ? mark : anvil(inset: true)
    var layers: [Layer] = [
        Layer(glass, .shadow(0x151e2d, opacity: 0.21, offset: 15, sigma: 14)),
        Layer(glass, .shadow(0x19222f, opacity: 0.08, offset: 2, sigma: 8)),
        Layer(
            glass,
            .linear(
                512, 100, 512, 924,
                [
                    Stop(0, 0xfefefe), Stop(0.26, 0xfafafa), Stop(0.5, 0xeff3f6),
                    Stop(0.78, 0xeaeef2), Stop(1, 0xe6eaee),
                ])),
        Layer(
            glass,
            .linear(
                512, 100, 512, 924,
                [
                    Stop(0, 0xffffff, 0.96), Stop(0.69, 0xffffff, 0.28), Stop(1, 0xffffff, 0.5),
                ]), stroke: 8, clip: glass),
        Layer(mark, .shadow(0x1a2432, opacity: 0.2, offset: 11, sigma: 10)),
        Layer(mark, .shadow(0x18202d, opacity: 0.09, offset: 3, sigma: 4)),
    ]
    if !small {
        layers += [
            Layer(
                mark,
                .linear(
                    0, 365, 0, 691,
                    [
                        Stop(0, 0x151c24), Stop(0.19, 0x10161d), Stop(0.43, 0x46515d),
                        Stop(0.69, 0xa4aeba), Stop(1, 0x8895a2),
                    ])),
            Layer(mark, .light(487, 368, 247, 126, 0x5c6977, 0.94)),
            Layer(mark, .light(709, 402, 150, 118, 0x475260, 0.84)),
            Layer(mark, .light(380, 479, 96, 71, 0xa9b4bf, 0.56)),
            Layer(mark, .light(591, 546, 48, 60, 0xe1ebf5, 0.61)),
            Layer(mark, .light(500, 692, 166, 77, 0xd0dae2, 0.5)),
        ]
    }
    let horn = Shape("horn") { path in
        path.move(505, 491)
        path.curve(599, 422, 680, 474, 809, 393)
        path.line(809, 522)
        path.line(505, 522)
        path.closeSubpath()
    }
    layers += [
        Layer(
            face,
            .linear(
                0, 370, 0, 686,
                [
                    Stop(0, 0x272f38), Stop(0.17, 0x1b2129), Stop(0.32, 0x282f39),
                    Stop(0.45, 0x535f6a), Stop(0.64, 0x85919d), Stop(0.85, 0x9da9b4),
                    Stop(1, small ? 0x738291 : 0x8e9ca9),
                ])),
        Layer(face, .light(557, 367, 316, 162, 0x727e8b, 0.78)),
        Layer(face, .light(732, 393, 177, 76, 0x7c8593, 0.63)),
        Layer(
            horn,
            .linear(
                625, 427, 627, 507,
                [
                    Stop(0, 0x1f2731, 0.71), Stop(0.45, 0x2e3540, 0.72), Stop(1, 0x4a5663, 0),
                ]), clip: face),
        Layer(face, .light(488, 494, 124, 99, 0x85bcff, 0.41)),
        Layer(face, .light(516, 551, 93, 92, 0xffdab7, 0.30)),
        Layer(face, .light(703, 497, 99, 53, 0xaebccd, 0.47)),
        Layer(face, .light(495, 684, 199, 129, 0xf4f7fb, small ? 0.35 : 0.88)),
    ]
    if small {
        layers.append(Layer(face, .light(504, 524, 116, 55, 0xffffff, 0.92)))
        return layers
    }

    // The blue and amber reflections overlap along the polished waist.
    let wave = Shape("wave") { path in
        path.move(396, 489)
        path.curve(468, 463, 500, 541, 590, 534)
        path.curve(496, 564, 478, 483, 396, 489)
        path.closeSubpath()
    }
    layers += [
        Layer(face, .light(374, 606, 55, 58, 0xffffff, 0.63)),
        Layer(face, .light(606, 563, 54, 72, 0xf0f6fb, 0.56)),
        Layer(face, .light(626, 615, 60, 42, 0xeaf3fc, 0.42)),
        Layer(wave, .shadow(0x4faaff, opacity: 0.95, offset: -9, sigma: 7), clip: face),
        Layer(wave, .shadow(0xffad62, opacity: 0.95, offset: 9, sigma: 7), clip: face),
        Layer(wave, .shadow(0xffffff, opacity: 0.9, offset: 0, sigma: 6), clip: face),
        Layer(
            wave,
            .linear(
                380, 490, 588, 537,
                [
                    Stop(0, 0xd9e8f7, 0), Stop(0.17, 0xeaf2fa, 0.13), Stop(0.38, 0xf8fdff, 0.38),
                    Stop(0.69, 0xffffff, 0.42), Stop(0.86, 0xf7fbff, 0.19), Stop(1, 0xe5edf6, 0),
                ]), clip: face),
        Layer(face, .light(390, 492, 51, 25, 0x485666, 0.56)),
        Layer(face, .light(572, 536, 41, 32, 0x788591, 0.35)),
        Layer(
            face,
            .linear(
                0, 370, 0, 686,
                [
                    Stop(0, 0xbac7d5, 0.1), Stop(0.18, 0x616e7d, 0.07), Stop(0.37, 0xb6c4d0, 0.22),
                    Stop(0.61, 0xf9fcff, 0.31), Stop(0.79, 0xe6edf3, 0.51), Stop(1, 0xc7d0da, 0.08),
                ]), stroke: 5, clip: face),
        Layer(face, .light(447, 371, 207, 30, 0xe0edf8, 0.58), stroke: 6, clip: face),
        Layer(face, .light(713, 396, 91, 14, 0xf4f7ff, 0.67), stroke: 5, clip: face),
        Layer(face, .light(490, 685, 173, 25, 0xffffff, 0.73), stroke: 6, clip: face),
        Layer(face, .light(393, 591, 68, 65, 0xffffff, 0.62), stroke: 5, clip: face),
        Layer(face, .light(586, 554, 35, 58, 0xf7fbff, 0.58), stroke: 6, clip: face),
    ]
    return layers
}

// MARK: - Core Graphics renderer

enum RenderError: Error {
    case bitmap(Int)
    case gradient
    case write(URL)
}

extension Layer {
    func draw(in context: CGContext, scale: CGFloat, space: CGColorSpace) throws {
        context.saveGState()
        defer { context.restoreGState() }
        if let clip {
            context.addPath(clip.path)
            context.clip()
        }

        if case .shadow(let rgb, let opacity, let offset, let sigma) = paint {
            // Move the caster off the canvas. Quartz measures shadow offsets in device space.
            let shift: CGFloat = 2048
            context.translateBy(x: -shift, y: offset)
            let colour = CGColor(colorSpace: space, components: Stop(0, rgb, opacity).components)
            context.setShadow(offset: CGSize(width: shift * scale, height: 0), blur: 2 * sigma * scale, color: colour)
            context.addPath(shape.path)
            context.fillPath()
            return
        }

        context.addPath(shape.path)
        if stroke > 0 {
            context.setLineWidth(stroke)
            context.setLineJoin(.round)
            context.replacePathWithStrokedPath()
        }
        context.clip()

        func gradient(_ stops: [Stop]) throws -> CGGradient {
            guard
                let gradient = CGGradient(
                    colorSpace: space, colorComponents: stops.flatMap(\.components),
                    locations: stops.map(\.offset), count: stops.count
                )
            else { throw RenderError.gradient }
            return gradient
        }

        switch paint {
        case .linear(let x1, let y1, let x2, let y2, let stops):
            context.drawLinearGradient(
                try gradient(stops), start: CGPoint(x: x1, y: y1), end: CGPoint(x: x2, y: y2),
                options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
        case .radial(let x, let y, let rx, let ry, let stops):
            context.translateBy(x: x, y: y)
            context.scaleBy(x: rx, y: ry)
            context.drawRadialGradient(
                try gradient(stops), startCenter: .zero, startRadius: 0, endCenter: .zero, endRadius: 1,
                options: [.drawsAfterEndLocation])
        case .shadow:
            break
        }
    }
}

func writePNG(pixels: Int, to url: URL) throws {
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
        let context = CGContext(
            data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0, space: space,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
    else { throw RenderError.bitmap(pixels) }

    let scale = CGFloat(pixels) / 1024
    context.translateBy(x: 0, y: CGFloat(pixels))
    context.scaleBy(x: scale, y: -scale)
    for layer in artwork(pixels: pixels) {
        try layer.draw(in: context, scale: scale, space: space)
    }
    guard let image = context.makeImage(),
        let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw RenderError.write(url) }

    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw RenderError.write(url) }
}

// MARK: - Standalone SVG export

func number(_ value: CGFloat) -> String {
    let rounded = (value * 1000).rounded() / 1000
    return rounded == rounded.rounded() ? String(Int(rounded)) : String(Double(rounded))
}

extension Shape {
    var svgPath: String {
        var commands: [String] = []
        path.applyWithBlock { element in
            let points = element.pointee.points
            func point(_ index: Int) -> String {
                "\(number(points[index].x)) \(number(points[index].y))"
            }
            switch element.pointee.type {
            case .moveToPoint: commands.append("M\(point(0))")
            case .addLineToPoint: commands.append("L\(point(0))")
            case .addCurveToPoint: commands.append("C\(point(0)) \(point(1)) \(point(2))")
            case .addQuadCurveToPoint: commands.append("Q\(point(0)) \(point(1))")
            case .closeSubpath: commands.append("Z")
            @unknown default: preconditionFailure("Unsupported path element")
            }
        }
        return commands.joined(separator: " ")
    }
}

func svg() -> String {
    var definitions: [String] = []
    var elements: [String] = []
    var shapes: Set<String> = []
    func colour(_ rgb: Int) -> String {
        String(format: "#%06x", rgb)
    }
    func gradient(_ type: String, _ id: String, _ coordinates: String, _ stops: [Stop]) {
        definitions.append(#"<\#(type) id="\#(id)" gradientUnits="userSpaceOnUse" \#(coordinates)>"#)
        for stop in stops {
            let alpha = stop.opacity == 1 ? "" : #" stop-opacity="\#(number(stop.opacity))""#
            definitions.append(
                #"  <stop offset="\#(number(stop.offset))" stop-color="\#(colour(stop.rgb))"\#(alpha)/>"#)
        }
        definitions.append("</\(type)>")
    }

    for (index, layer) in artwork().enumerated() {
        let name = layer.shape.name
        if shapes.insert(name).inserted {
            definitions.append(#"<path id="\#(name)" d="\#(layer.shape.svgPath)"/>"#)
        }
        let id = "p\(index)"
        var attributes =
            layer.stroke == 0
            ? #"fill="url(#\#(id))""#
            : #"fill="none" stroke="url(#\#(id))" stroke-width="\#(number(layer.stroke))" stroke-linejoin="round""#
        switch layer.paint {
        case .linear(let x1, let y1, let x2, let y2, let stops):
            let xy = #"x1="\#(number(x1))" y1="\#(number(y1))" x2="\#(number(x2))" y2="\#(number(y2))""#
            gradient("linearGradient", id, xy, stops)
        case .radial(let x, let y, let rx, let ry, let stops):
            let matrix = "translate(\(number(x)) \(number(y))) scale(\(number(rx)) \(number(ry)))"
            gradient("radialGradient", id, #"cx="0" cy="0" r="1" gradientTransform="\#(matrix)""#, stops)
        case .shadow(let rgb, let opacity, let offset, let sigma):
            definitions.append(
                #"<filter id="\#(id)" filterUnits="userSpaceOnUse" x="0" y="0" width="1024" height="1024">"#)
            definitions.append(#"  <feGaussianBlur stdDeviation="\#(number(sigma))"/>"#)
            definitions.append("</filter>")
            attributes =
                #"fill="\#(colour(rgb))" opacity="\#(number(opacity))" y="\#(number(offset))" filter="url(#\#(id))""#
        }
        if let clip = layer.clip {
            let key = "\(clip.name)Clip"
            if shapes.insert(key).inserted {
                definitions.append(##"<clipPath id="\##(key)"><use xlink:href="#\##(clip.name)"/></clipPath>"##)
            }
            attributes += #" clip-path="url(#\#(key))""#
        }
        elements.append(##"<use xlink:href="#\##(name)" \##(attributes)/>"##)
    }
    return """
        <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1024 1024" width="1024" height="1024">
          <title>Anvil</title>
          <!-- Generated by generate_icon.swift from the Core Graphics artwork. -->
          <defs>
            \(definitions.joined(separator: "\n    "))
          </defs>
          \(elements.joined(separator: "\n  "))
        </svg>
        """
}

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write(Data("Usage: generate_icon.swift <output.iconset> | --svg\n".utf8))
    exit(2)
}

let argument = CommandLine.arguments[1]
if argument == "--svg" {
    print(svg())
} else {
    let output = URL(fileURLWithPath: argument, isDirectory: true)
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    for size in [16, 32, 128, 256, 512] {
        for scale in [1, 2] {
            let suffix = scale == 2 ? "@2x" : ""
            let file = output.appendingPathComponent("icon_\(size)x\(size)\(suffix).png")
            try writePNG(pixels: size * scale, to: file)
        }
    }
}
