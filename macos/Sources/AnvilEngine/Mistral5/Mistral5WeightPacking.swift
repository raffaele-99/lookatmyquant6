import Metal

/// Splits packed LM6 rows into Cert5p1 planes once at load time.
/// The original scales, rotation signs and codebook remain shared with the drafter.
enum Mistral5WeightPacking {
    /// One SIMD group processes one 3072-column row, in three stripes of 1024 codes.
    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void anvil_m5_split_head(
            device const ushort *codeBase [[buffer(0)]],
            device const half *scaleBase [[buffer(1)]],
            constant half *book [[buffer(2)]],
            device ushort *high [[buffer(3)]],
            device uint *low [[buffer(4)]],
            device half *radii [[buffer(5)]],
            constant uint2 &offsets [[buffer(6)]],
            uint row [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]
        ) {
            device const ushort *codes = codeBase + offsets.x;
            device const half *scales = scaleBase + offsets.y;
            threadgroup float squared[32];
            float radius = 0.5f * (float(book[2 * lane + 1]) - float(book[2 * lane]));
            squared[lane] = radius * radius;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0;
            for (uint stripe = 0; stripe < 3; ++stripe) {
                uint group = row * 96 + stripe * 32 + lane;
                device const ushort *src = codes + group * 12;
                device ushort *dst = high + group * 10;
                uint mask = 0, packed = 0, offset = 0;
                #pragma unroll
                for (uint j = 0; j < 32; ++j) {
                    uint bit = j * 6, index = bit >> 4, shift = bit & 15;
                    uint code = uint(src[index]) >> shift;
                    if (shift > 10) code |= uint(src[index + 1]) << (16 - shift);
                    uint hi = (code >> 1) & 31;
                    sum += squared[hi];
                    mask |= (code & 1) << j;
                    packed |= hi << offset;
                    offset += 5;
                    if (offset >= 16) {
                        *dst++ = ushort(packed);
                        packed >>= 16;
                        offset -= 16;
                    }
                }
                low[group] = mask;
            }
            float norm = sqrt(simd_sum(sum)) * abs(float(scales[row]));
            if (lane == 0) radii[row] = half(norm * 1.002f);
        }
        """

    /// Compiles independently of the decoder to keep preprocessing out of its per-step pipeline.
    @discardableResult
    static func compile(on device: any MTLDevice) throws -> any MTLComputePipelineState {
        let library = try device.makeLibrary(source: source, options: nil)
        guard let function = library.makeFunction(name: "anvil_m5_split_head") else {
            throw AnvilEngineError.shaderCompilationFailed("Missing Mistral 5 Cert5p1 packer")
        }
        let pipeline = try device.makeComputePipelineState(function: function)
        guard pipeline.threadExecutionWidth == 32 else {
            throw AnvilEngineError.metalInitializationFailed("Mistral 5 requires 32-lane SIMD groups")
        }
        return pipeline
    }

    /// Writes exactly six bits per weight. No full-precision copy of the LM head is required.
    static func split(
        codes: TensorSlice, scales: TensorSlice, book: ManagedMetalBuffer,
        high: ManagedMetalBuffer, low: ManagedMetalBuffer, radii: ManagedMetalBuffer
    ) throws {
        guard codes.shape == [scales.shape.first ?? 0, 2304], scales.shape.count == 1,
            codes.dtype == "U8", scales.dtype == "F16", book.byteLength == 128,
            high.byteLength == codes.shape[0] * 1920, low.byteLength == codes.shape[0] * 384,
            radii.byteLength == scales.byteLength
        else { throw AnvilEngineError.invalidManifest("Incorrect Cert5p1 plane dimensions") }

        func metalBuffer(_ pointer: UnsafeMutableRawPointer) throws -> any MTLBuffer {
            let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
            guard let buffer = object as? any MTLBuffer else {
                throw AnvilEngineError.metalInitializationFailed("Expected a Metal buffer for the LM head")
            }
            return buffer
        }

        let input = try metalBuffer(codes.rawMTLBuffer)
        let pipeline = try compile(on: input.device)
        guard let queue = input.device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else { throw AnvilEngineError.metalInitializationFailed("Cannot encode the Mistral 5 LM head") }
        encoder.setComputePipelineState(pipeline)
        // Metal bindings are word-aligned. The checkpoint may start either payload halfway through a word.
        encoder.setBuffer(input, offset: codes.byteOffset & ~3, index: 0)
        encoder.setBuffer(try metalBuffer(scales.rawMTLBuffer), offset: scales.byteOffset & ~3, index: 1)
        var offsets = SIMD2<UInt32>(UInt32((codes.byteOffset & 2) >> 1), UInt32((scales.byteOffset & 2) >> 1))
        encoder.setBytes(&offsets, length: MemoryLayout.size(ofValue: offsets), index: 6)
        for (i, buffer) in [book, high, low, radii].enumerated() {
            encoder.setBuffer(try metalBuffer(buffer.rawMTLBuffer), offset: 0, index: 2 + i)
        }
        encoder.dispatchThreadgroups(
            MTLSize(width: codes.shape[0], height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw AnvilEngineError.metalInitializationFailed(
                command.error?.localizedDescription ?? "Cannot split LM6 rows")
        }
    }
}
