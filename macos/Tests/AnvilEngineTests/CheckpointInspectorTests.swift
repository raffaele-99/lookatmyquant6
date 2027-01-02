import AnvilCore
import Foundation
import Testing

@testable import AnvilEngine

@Suite
struct CheckpointInspectorTests {
    private func directory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    @Test
    func glimmerManifestAndLogicalSize() throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        let snapshot = root.appending(path: "snapshot")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        let manifest = Data(
            """
            {"format":"glimmer-lamq-1","dflash2":{"enabled":true},
             "config":{"model_type":"muse_glimmer_text","num_hidden_layers":52,
             "hidden_size":6656,"max_position_embeddings":1048576,"vocab_size":202048}}
            """.utf8)
        try manifest.write(to: snapshot.appending(path: "lamq_glimmer_manifest.json"))
        let blob = root.appending(path: "blob")
        try Data(repeating: 42, count: 100).write(to: blob)
        for name in ["a", "b"] {
            try FileManager.default.createSymbolicLink(
                at: snapshot.appending(path: "\(name).safetensors"), withDestinationURL: blob
            )
        }
        try Data([1]).write(to: snapshot.appending(path: "test.incomplete"))

        let info = try CheckpointInspector.inspect(at: snapshot)
        #expect(info.family == .glimmer)
        #expect(info.format == "glimmer-lamq-1")
        #expect(info.architecture == "muse_glimmer_text")
        #expect(info.numLayers == 52)
        #expect(info.hiddenSize == 6656)
        #expect(info.vocabSize == 202_048)
        #expect(info.maxContext == 1_048_576)
        #expect(info.hasDrafter)
        #expect(info.diskBytes == Int64(manifest.count + 100))
    }

    @Test
    func nestedGlimmerConfiguration() throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(
            """
            {"model_type":"muse_glimmer_vlm","architectures":["MuseGlimmerForConditionalGeneration"],
             "hidden_size":1,"text_config":{"model_type":"muse_glimmer","hidden_size":6656}}
            """.utf8
        ).write(to: root.appending(path: "config.json"))
        let info = try CheckpointInspector.inspect(at: root.path)
        #expect(info.family == .glimmer)
        #expect(info.format == "muse_glimmer")
        #expect(info.architecture == "MuseGlimmerForConditionalGeneration")
        #expect(info.hiddenSize == 6656)
        #expect(!info.hasDrafter)
    }

    @Test(arguments: ["qwen4-packed-1", "qwen4-packed-1-split"])
    func qwen4(format: String) throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(
            """
            {"format":"\(format)","num_layers":40}
            """.utf8
        ).write(to: root.appending(path: "manifest.json"))
        try Data(
            """
            {"architectures":["Qwen4ForCausalLM"],"text_config":{"hidden_size":2048,"vocab_size":256}}
            """.utf8
        ).write(to: root.appending(path: "config.json"))
        let info = try CheckpointInspector.inspect(at: root)
        #expect(info.family == .qwen4)
        #expect(info.format == format)
        #expect(info.numLayers == 40)
        #expect(info.hiddenSize == 2048)
        #expect(info.architecture == "Qwen4ForCausalLM")
        #expect(!info.hasDrafter)
    }

    @Test(arguments: ["mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"])
    func mistralNano(format: String) throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(
            """
            {"format":"\(format)"}
            """.utf8
        ).write(to: root.appending(path: "manifest.json"))
        try Data(
            """
            {"n_layers":48,"dim":4096,"vocab_size":1000,"max_position_embeddings":262144}
            """.utf8
        ).write(to: root.appending(path: "params.json"))
        try FileManager.default.createDirectory(at: root.appending(path: "mtp"), withIntermediateDirectories: false)
        let info = try CheckpointInspector.inspect(at: root)
        #expect(info.family == .mistral5)
        #expect(info.format == format)
        #expect(info.architecture == "nemochonk")
        #expect(info.numLayers == 48)
        #expect(info.hiddenSize == 4096)
        #expect(info.vocabSize == 1000)
        #expect(info.maxContext == 262_144)
        #expect(info.hasDrafter)
    }

    @Test(arguments: ["[]", "not JSON", #"{"format":"glimmer-lamq-1","num_layers":-1}"#])
    func invalidManifest(contents: String) throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(contents.utf8).write(to: root.appending(path: "manifest.json"))
        #expect(throws: AnvilEngineError.self) { try CheckpointInspector.inspect(at: root) }
    }

    @Test
    func rejectsUnknownModelWithoutGuessingFromDirectory() throws {
        let root = try directory()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(path: "glimmer")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        try Data(#"{"format":"unknown"}"#.utf8).write(to: folder.appending(path: "manifest.json"))
        do {
            _ = try CheckpointInspector.inspect(at: folder)
            Issue.record("Expected an unsupported model error")
        } catch AnvilEngineError.unsupportedModel(let detail) {
            #expect(detail.contains("unknown"))
        }
    }
}
