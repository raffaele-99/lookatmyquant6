@testable import AnvilApp
import SwiftUI
import Testing

@MainActor
struct ChatTurnViewTests {
    @Test("The Thinking button reveals live deltas and collapses during generation")
    func liveDisclosure() throws {
        _ = NSApplication.shared
        let turn = ChatTurn(prompt: "Question")
        let host = NSHostingView(rootView: ChatTranscript(turns: [turn], modelName: "Local"))
        host.sizingOptions = []
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 500, height: 400),
            styleMask: [.borderless], backing: .buffered, defer: false
        )
        window.contentView = host
        window.alphaValue = 0
        window.ignoresMouseEvents = true
        window.orderBack(nil)
        defer { window.orderOut(nil) }

        // Click the middle of the row, well beyond the chevron and label.
        func clickRow(above height: CGFloat) throws {
            for type: NSEvent.EventType in [.leftMouseDown, .leftMouseUp] {
                let event = try #require(NSEvent.mouseEvent(
                    with: type, location: .init(x: host.bounds.midX, y: height + 13),
                    modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                    windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1
                ))
                window.sendEvent(event)
            }
            host.layoutSubtreeIfNeeded()
        }

        turn.receive(.init(reasoning: "First", content: nil, usage: nil))
        host.layoutSubtreeIfNeeded()
        let transcript = try #require(scrollView(in: host)?.documentView)
        let collapsedHeight = transcript.bounds.height
        try clickRow(above: 0)
        #expect(turn.thinking == .expanded)
        #expect(transcript.bounds.height > collapsedHeight)

        turn.receive(.init(reasoning: String(repeating: "\nLine", count: 25), content: nil, usage: nil))
        host.layoutSubtreeIfNeeded()
        let reasoning = try #require(scrollView(in: transcript))
        let previousBottom = reasoning.documentVisibleRect.maxY
        turn.receive(.init(reasoning: "\nLast", content: nil, usage: nil))
        host.layoutSubtreeIfNeeded()
        #expect(reasoning.documentVisibleRect.maxY > previousBottom)
        #expect(reasoning.documentVisibleRect.maxY == reasoning.documentView?.bounds.maxY)

        try clickRow(above: transcript.bounds.height - collapsedHeight)
        #expect(turn.thinking == .collapsed)
        #expect(turn.status == .streaming)
        #expect(transcript.bounds.height == collapsedHeight)
    }

    private func scrollView(in view: NSView) -> NSScrollView? {
        if let scroll = view as? NSScrollView { return scroll }
        for child in view.subviews {
            if let scroll = scrollView(in: child) { return scroll }
        }
        return nil
    }
}
