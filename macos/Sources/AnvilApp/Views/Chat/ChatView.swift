import AnvilCore
import SwiftUI

struct ChatView: View {
    let state: AnvilAppState
    private var chat: ChatSession { state.chat }

    var body: some View {
        VStack(spacing: AnvilTheme.sectionSpacing) {
            HStack {
                AnvilPageHeading(title: "Chat")
                Spacer()
                Button("Clear", systemImage: "eraser") { chat.clear() }
                    .disabled(chat.turns.isEmpty && chat.draft.isEmpty)
                    .help("New Chat (⌘N)")
            }
            VStack(spacing: 0) {
                if state.serverStatus?.phase == .ready || chat.isStreaming {
                    conversation
                } else {
                    unavailable
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(AnvilTheme.stage)
            .clipShape(.rect(cornerRadius: AnvilTheme.cardRadius))
            .modifier(ContrastBorder())
        }
        .frame(maxWidth: 940)
        .padding(AnvilTheme.contentPadding)
    }

    @ViewBuilder
    private var conversation: some View {
        if chat.turns.isEmpty {
            Spacer(minLength: 0)
            VStack(spacing: 10) {
                Image(nsImage: AnvilMenuBarGlyph.image(for: .ready))
                    .resizable()
                    .frame(width: 46, height: 46)
                    .foregroundStyle(AnvilTheme.steel)
                    .accessibilityHidden(true)
                Text(state.activeModelDisplayName)
                    .font(.title2.weight(.medium))
                    .multilineTextAlignment(.center)
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .help(state.activeServedModelId)
            }
            .padding(.horizontal, AnvilTheme.contentPadding)
        } else {
            ChatTranscript(turns: chat.turns, modelName: state.activeModelDisplayName)
        }

        ChatComposer(state: state)
            .id(chat.id)
            .frame(maxWidth: 700)
            .padding(AnvilTheme.contentPadding)
        if chat.turns.isEmpty { Spacer(minLength: 0) }
    }

    @ViewBuilder
    private var unavailable: some View {
        if state.isPerformingAction || state.serverStatus?.phase.isTransitioning == true ||
            (state.isServerRunning && !state.isServerReachable) {
            ProgressView().controlSize(.small)
        } else if !state.isServerRunning {
            ContentUnavailableView {
                Label("Server Stopped", systemImage: "power")
            } actions: {
                Button("Start Server", systemImage: "play.fill") {
                    Task { await state.startServer() }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
            }
        } else {
            ContentUnavailableView {
                Label(state.serverStatus?.phase == .unloaded ? "Model Unloaded" : "Model Unavailable",
                      systemImage: "cpu")
            } actions: {
                Button("Load Model") { Task { await state.reloadServer() } }
            }
        }
    }
}

struct ChatTranscript: View {
    let turns: [ChatTurn]
    let modelName: String

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 30) {
                ForEach(turns) { turn in
                    ChatTurnView(turn: turn, modelName: modelName)
                }
            }
            .frame(maxWidth: 700)
            .padding([.horizontal, .top], AnvilTheme.contentPadding)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.bottom)
    }
}

private struct ChatComposer: View {
    let state: AnvilAppState
    @FocusState private var focused: Bool

    private var canSend: Bool {
        state.chat.canSend && !state.isInferenceActive && !state.isPerformingAction && state.serverStatus?.phase == .ready
    }

    var body: some View {
        @Bindable var chat = state.chat
        HStack(alignment: .bottom, spacing: 12) {
            TextField("Message", text: $chat.draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 15))
                .lineLimit(1...6)
                .focused($focused)
                .padding(.vertical, 7)
                .onKeyPress(.return, phases: .down) { press in
                    guard let editor = (NSApp.currentEvent?.window ?? NSApp.keyWindow)?.firstResponder as? NSTextView,
                          !editor.hasMarkedText() else { return .ignored }
                    if press.modifiers.contains(.shift) {
                        editor.insertNewlineIgnoringFieldEditor(nil)
                        return .handled
                    }
                    send()
                    return .handled
                }
                .help("Return to send, Shift-Return for a new line")
            Picker("Reasoning", selection: $chat.reasoningEffort) {
                ForEach(chat.availableReasoningEfforts, id: \.self) { effort in
                    Text(effort == "xhigh" ? "Extra High" : effort.capitalized).tag(effort)
                }
            }
            .pickerStyle(.menu)
            .controlSize(.small)
            .fixedSize()
            .frame(minHeight: 32)
            .disabled(chat.isStreaming)
            Group {
                if chat.isStreaming {
                    Button("Stop Reply", systemImage: "stop.circle.fill") {
                        chat.stop()
                        focused = true
                    }
                    .help("Stop Reply")
                } else {
                    Button("Send", systemImage: "arrow.up.circle.fill") { send() }
                        .foregroundStyle(.tint)
                        .disabled(!canSend)
                        .help("Send (Return)")
                }
            }
            .buttonStyle(.plain)
            .labelStyle(.iconOnly)
            .font(.system(size: 29))
        }
        .padding(.leading, 17)
        .padding(.trailing, 9)
        .padding(.vertical, 9)
        .background(AnvilTheme.surfaceElevated, in: .rect(cornerRadius: 25))
        .overlay {
            RoundedRectangle(cornerRadius: 25)
                .strokeBorder(focused ? AnvilTheme.accent.opacity(0.65) : AnvilTheme.separator)
                .allowsHitTesting(false)
        }
        .onAppear { focused = true }
    }

    private func send() {
        guard canSend else { return }
        state.chat.send(baseURL: state.configuration.localBaseURL, model: state.activeServedModelId)
        focused = true
    }
}
