import MetalKit
import SwiftUI

/// A Metal stage that holds its last frame during inference.
@MainActor
public struct AnvilMetalHeroView: NSViewRepresentable {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colourScheme

    /// Whether this surface must yield the GPU to inference.
    public var isInferenceActive: Bool

    /// Creates a hero that follows the system appearance and motion preferences.
    public init(isInferenceActive: Bool) {
        self.isInferenceActive = isInferenceActive
    }

    public func makeCoordinator() -> AnvilMetalHeroCoordinator {
        AnvilMetalHeroCoordinator()
    }

    public func makeNSView(context: Context) -> MTKView {
        // Delay device and pipeline creation until this surface can actually draw.
        let view = HeroSurface(frame: .zero, device: nil)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = true
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        view.preferredFramesPerSecond = 30
        view.setAccessibilityElement(false)
        view.addSubview(view.placeholder)
        context.coordinator.attach(view)
        updateNSView(view, context: context)
        return view
    }

    public func updateNSView(_ nsView: MTKView, context: Context) {
        context.coordinator.update(
            busy: isInferenceActive, reduceMotion: reduceMotion, dark: colourScheme == .dark)
    }

    public static func dismantleNSView(_ nsView: MTKView, coordinator: AnvilMetalHeroCoordinator) {
        coordinator.detach()
    }
}

/// Reports changes that can occur independently of SwiftUI updates.
@MainActor
private final class HeroSurface: MTKView {
    // A window opened during inference has no previous frame to display.
    let placeholder: NSImageView = {
        let image = NSImageView(image: NSApplication.shared.applicationIconImage)
        image.imageScaling = .scaleProportionallyUpOrDown
        image.setAccessibilityElement(false)
        return image
    }()

    private var coordinator: AnvilMetalHeroCoordinator? {
        delegate as? AnvilMetalHeroCoordinator
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        coordinator?.observeWindow()
    }

    override func viewDidHide() {
        super.viewDidHide()
        coordinator?.suspend()
    }

    override func viewDidUnhide() {
        super.viewDidUnhide()
        coordinator?.refresh()
    }

    override func layout() {
        super.layout()
        if !placeholder.isHidden {
            placeholder.frame = bounds.insetBy(dx: 0, dy: bounds.height * 0.12)
        }
        coordinator?.refresh()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        coordinator?.refresh()
    }
}

/// Serialises hero submissions and inference handoffs on the main actor.
@MainActor
public final class AnvilMetalHeroCoordinator: NSObject, MTKViewDelegate {
    private enum Mode {
        case suspended, still, animated
    }

    private static let coordinators = NSHashTable<AnvilMetalHeroCoordinator>.weakObjects()
    private static var lastFrame: (any MTLCommandBuffer)?

    /// A synchronous gate for every open hero, independent of SwiftUI update timing.
    ///
    /// Set this to `true` before starting inference and clear it after the engine finishes.
    /// Closing the gate stops display callbacks and waits for pending hero commands.
    public static var isInferenceActive = false {
        didSet {
            guard isInferenceActive != oldValue else { return }
            for coordinator in coordinators.allObjects {
                coordinator.refresh()
            }
            if isInferenceActive { waitForIdle() }
        }
    }

    /// Waits for all previously submitted hero draws on the shared, ordered command queue.
    public static func waitForIdle() {
        lastFrame?.waitUntilCompleted()
        lastFrame = nil
    }

    private weak var view: HeroSurface?
    private var mode = Mode.suspended
    private var busy = true
    private var reduceMotion = false
    private var dark = false
    private var needsStill = false
    private var startedAt: CFTimeInterval = 0
    private var elapsed: CFTimeInterval = 0

    fileprivate func attach(_ view: HeroSurface) {
        self.view = view
        view.delegate = self
        Self.coordinators.add(self)
        observeWindow()
    }

    fileprivate func detach() {
        NotificationCenter.default.removeObserver(self)
        Self.coordinators.remove(self)
        suspend()
        view?.delegate = nil
        view?.releaseDrawables()
        view = nil
    }

    fileprivate func observeWindow() {
        let centre = NotificationCenter.default
        centre.removeObserver(self)
        guard let window = view?.window else {
            suspend()
            return
        }
        for name in [
            NSApplication.didBecomeActiveNotification, NSApplication.didResignActiveNotification,
            NSApplication.didHideNotification, NSApplication.didUnhideNotification,
        ] {
            centre.addObserver(self, selector: #selector(visibilityChanged), name: name, object: NSApp)
        }
        for name in [
            NSWindow.didChangeOcclusionStateNotification, NSWindow.didMiniaturizeNotification,
            NSWindow.didDeminiaturizeNotification, NSWindow.willCloseNotification,
        ] {
            centre.addObserver(self, selector: #selector(visibilityChanged), name: name, object: window)
        }
        refresh()
    }

    @objc private func visibilityChanged(_ notification: Notification) {
        switch notification.name {
        case NSApplication.didResignActiveNotification, NSApplication.didHideNotification,
            NSWindow.didMiniaturizeNotification, NSWindow.willCloseNotification:
            suspend()
        default:
            refresh()
        }
    }

    fileprivate func update(busy: Bool, reduceMotion: Bool, dark: Bool) {
        let drain = busy && !self.busy
        if self.dark != dark { needsStill = true }
        self.busy = busy
        self.reduceMotion = reduceMotion
        self.dark = dark
        if let view, !view.placeholder.isHidden {
            view.layer?.backgroundColor = (dark ? NSColor.black : NSColor.white).cgColor
        }
        refresh()
        if drain { Self.waitForIdle() }
    }

    private var canDraw: Bool {
        guard !Self.isInferenceActive, !busy, let view, let window = view.window else { return false }
        return NSApp.isActive && !NSApp.isHidden && window.isVisible && !window.isMiniaturized
            && window.occlusionState.contains(.visible) && !view.isHiddenOrHasHiddenAncestor
            && !view.bounds.isEmpty
    }

    fileprivate func suspend() {
        guard mode != .suspended else { return }
        if mode == .animated { elapsed += CACurrentMediaTime() - startedAt }
        mode = .suspended
        view?.isPaused = true
        view?.enableSetNeedsDisplay = false
        Self.waitForIdle()
    }

    fileprivate func refresh() {
        guard canDraw, let view, let studio = Studio.shared else {
            suspend()
            return
        }
        if view.device == nil { view.device = studio.queue.device }

        let next: Mode = reduceMotion ? .still : .animated
        if mode != next {
            if mode == .animated { elapsed += CACurrentMediaTime() - startedAt }
            mode = next
            needsStill = next == .still
            if next == .animated {
                startedAt = CACurrentMediaTime()
                view.enableSetNeedsDisplay = false
                view.isPaused = false
            } else {
                view.isPaused = true
                view.enableSetNeedsDisplay = true
            }
        }

        // Limit animated work to a fixed pixel budget. Stills use the full backing resolution.
        let size = view.convertToBacking(view.bounds).size
        let scale = reduceMotion ? 1 : min(1, sqrt(268_800 / (size.width * size.height)))
        let target = CGSize(
            width: max(1, (size.width * scale).rounded()), height: max(1, (size.height * scale).rounded()))
        if view.drawableSize != target {
            view.drawableSize = target
            needsStill = true
        }
        if mode == .still && needsStill { view.needsDisplay = true }
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        guard mode == .still else { return }
        needsStill = true
        view.needsDisplay = true
    }

    public func draw(in view: MTKView) {
        guard mode != .suspended, mode == .animated || needsStill else { return }
        guard canDraw else {
            suspend()
            return
        }
        guard let studio = Studio.shared, let pass = view.currentRenderPassDescriptor,
            let drawable = view.currentDrawable, let buffer = studio.queue.makeCommandBuffer()
        else { return }

        pass.colorAttachments[0].loadAction = .dontCare
        guard let encoder = buffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        let seconds = mode == .animated ? elapsed + (CACurrentMediaTime() - startedAt) : 0
        var frame = SIMD4<Float>(
            Float(drawable.texture.width), Float(drawable.texture.height), Float(seconds), dark ? 1 : 0)
        encoder.setRenderPipelineState(studio.pipeline)
        encoder.setFragmentBytes(&frame, length: MemoryLayout.size(ofValue: frame), index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        buffer.present(drawable)
        buffer.commit()
        Self.lastFrame = buffer
        needsStill = false
        if let placeholder = self.view?.placeholder, !placeholder.isHidden {
            placeholder.isHidden = true
        }
    }
}

/// All surfaces share a pipeline and queue. The first visible, idle surface compiles the shader.
@MainActor
private struct Studio {
    static let shared = Studio()

    let pipeline: any MTLRenderPipelineState
    let queue: any MTLCommandQueue

    private init?() {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            return nil
        }
        queue.label = "Anvil hero"
        self.queue = queue
        do {
            let options = MTLCompileOptions()
            if #available(macOS 27, *) { options.languageVersion = .version4_1 }
            guard let url = Bundle.module.url(forResource: "AnvilMetalStage", withExtension: "metal") else {
                NSLog("Anvil hero unavailable: missing shader")
                return nil
            }
            let source = try String(contentsOf: url, encoding: .utf8)
            let library = try device.makeLibrary(source: source, options: options)
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "Anvil studio"
            descriptor.vertexFunction = library.makeFunction(name: "anvilVertex")
            descriptor.fragmentFunction = library.makeFunction(name: "anvilFragment")
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
            pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            NSLog("Anvil hero unavailable: %@", error.localizedDescription)
            return nil
        }
    }
}
