import AnvilEngine
import Foundation
import Metal
import Testing

@Suite(.serialized)
struct SafetensorsFileTests {
    private func fixture(header: String, payload: [UInt8]) -> Data {
        var length = UInt64(header.utf8.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(contentsOf: header.utf8)
        data.append(contentsOf: payload)
        return data
    }

    @Test
    func oneMetalBufferForEveryTensor() throws {
        let runtime = try MetalRuntime()
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let header = """
            {"__metadata__":{"format":"glimmer"},
             "scales":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},
             "empty":{"dtype":"F16","shape":[0,4],"data_offsets":[8,8]},
             "codes":{"dtype":"U32","shape":[2],"data_offsets":[8,16]},
             "scalar":{"dtype":"U8","shape":[],"data_offsets":[16,17]}}
            """
        let payload = Array(UInt8(0)..<17)
        try fixture(header: header, payload: payload).write(to: url)

        let file = try SafetensorsFile(url: url, runtime: runtime)
        #expect(file.tensorNames == ["scales", "empty", "codes", "scalar"])
        #expect(file.metadata == ["format": "glimmer"])
        let scales = try file.tensor(named: "scales")
        let codes = try file.tensor(named: "codes")
        let empty = try file.tensor(named: "empty")
        let scalar = try file.tensor(named: "scalar")
        #expect(scales.dtype == "BF16")
        #expect(scales.shape == [2, 2])
        #expect(scales.byteLength == 8)
        #expect(scales.byteOffset == header.utf8.count + 8)
        #expect(codes.dtype == "U32")
        #expect(codes.shape == [2])
        #expect(codes.byteOffset == scales.byteOffset + 8)
        #expect(codes.view.nbytes == 8)
        #expect(codes.view.ptr == scales.view.ptr + 8)
        #expect(codes.rawMTLBuffer == scales.rawMTLBuffer)
        #expect(empty.byteLength == 0)
        #expect(scalar.shape.isEmpty)
        #expect(scalar.byteLength == 1)
        #expect(throws: AnvilEngineError.self) { try file.tensor(named: "missing") }

        let buffer = try #require(
            Unmanaged<AnyObject>.fromOpaque(scales.rawMTLBuffer).takeUnretainedValue() as? MTLBuffer)
        #expect(UnsafeRawPointer(buffer.contents() + scales.byteOffset) == scales.pointer)
        #expect(Array(UnsafeRawBufferPointer(start: scales.pointer, count: scales.byteLength)) == Array(payload[0..<8]))
        #expect(Array(UnsafeRawBufferPointer(start: codes.pointer, count: codes.byteLength)) == Array(payload[8..<16]))
        file.close()
        file.close()
        #expect(throws: AnvilEngineError.self) { try file.tensor(named: "scales") }
        #expect(scalar.pointer.load(as: UInt8.self) == 16)
    }

    @Test
    func rejectsInvalidHeadersAndPayloads() throws {
        let runtime = try MetalRuntime()
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let headers = [
            #"{"bad":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}}"#,
            #"{"bad":{"dtype":"U8","shape":[2],"data_offsets":[0,3]}}"#,
            #"{"bad":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            #"{"bad":{"dtype":"U8","shape":[1],"data_offsets":[-1,0]}}"#,
            #"{"bad":{"dtype":"U8","shape":[2],"data_offsets":[2,0]}}"#,
            #"{"bad":{"dtype":"U8","shape":[2],"data_offsets":[0]}}"#,
            #"{"bad":{"dtype":"I64","shape":[9223372036854775807,2],"data_offsets":[0,2]}}"#,
            #"{"bad":{"dtype":"U8","shape":[-1],"data_offsets":[0,2]}}"#,
            #"{"bad":{"dtype":"bogus","shape":[2],"data_offsets":[0,2]}}"#,
            #"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
            "{}",
            "{",
        ]
        let invalidFiles =
            [Data(), Data([1, 0]), Data(repeating: 0xff, count: 8)]
            + headers.map { fixture(header: $0, payload: [0, 0]) }
        for bytes in invalidFiles {
            try bytes.write(to: url, options: .atomic)
            #expect(throws: AnvilEngineError.self) { try SafetensorsFile(url: url, runtime: runtime) }
        }
    }
}
