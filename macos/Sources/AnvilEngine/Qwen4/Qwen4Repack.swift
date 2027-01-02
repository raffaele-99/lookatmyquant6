import CAnvilMetalCore
import CAnvilQwen4
import Foundation
import Metal

/// Converts the rotated on-disk projections directly into the native decoder's group-of-64 format.
///
/// Each threadgroup processes one row. The largest transform needs 32 KiB of threadgroup memory.
/// The source and destination buffers share unified memory with the decoder.
final class Qwen4Repack {
    private let queue: any MTLCommandQueue
    private let affine: any MTLComputePipelineState
    private let certificate: any MTLComputePipelineState

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw AnvilEngineError.metalInitializationFailed("Cannot create the Qwen4 weight conversion queue")
        }
        self.queue = queue
        let options = MTLCompileOptions()
        if #available(macOS 27.0, *) {
            options.languageVersion = .version4_1
        } else if #available(macOS 26.0, *) {
            options.languageVersion = .version4_0
        } else {
            options.languageVersion = .version3_1
        }
        let library = try device.makeLibrary(source: Self.source, options: options)
        func pipeline(_ name: String) throws -> any MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw AnvilEngineError.shaderCompilationFailed("Missing Metal kernel \(name)")
            }
            return try device.makeComputePipelineState(function: function)
        }
        affine = try pipeline("qwen4_affine")
        certificate = try pipeline("qwen4_certify")
    }

    /// One projection or one bucket of a concatenated projection.
    struct Matrix {
        let codes: TensorSlice
        let scales: TensorSlice?
        let signs: TensorSlice?
        let lookup: TensorSlice?
        let bits: Int
        let rows: Int
        let columns: Int

        init(dense: TensorSlice) {
            codes = dense
            scales = nil
            signs = nil
            lookup = nil
            bits = dense.dtype == "BF16" ? 16 : 17
            rows = dense.shape[0]
            columns = dense.shape[1]
        }

        init(
            file: SafetensorsFile, prefix: String, rows: Int, columns: Int, format: String, luts: SafetensorsFile
        ) throws {
            self.rows = rows
            self.columns = columns
            let trellis = format.hasPrefix("rtr")
            guard let width = Int(format.dropFirst(trellis ? 3 : 2)),
                (trellis && [2, 3, 4, 5].contains(width))
                    || (format.hasPrefix("lm") && [4, 5, 6, 8].contains(width))
            else {
                throw AnvilEngineError.unsupportedModel("Unsupported projection format \(format)")
            }
            bits = trellis ? -width : width
            let weights = try file.tensor(named: "\(prefix).codes")
            guard weights.shape.first == rows, ["I32", "U32", "U8"].contains(weights.dtype),
                weights.byteLength == rows * columns * width / 8
            else {
                throw AnvilEngineError.invalidManifest("Invalid codes for \(prefix)")
            }
            codes = weights
            scales = try file.q4Tensor("\(prefix).scales", "F16", [rows])
            signs = try file.q4Tensor("\(prefix).s_in", "I8", [columns])
            let local = "\(prefix).lut"
            let count = trellis ? 4096 : 1 << width
            lookup =
                try file.tensorNames.contains(local)
                ? file.q4Tensor(local, "F32", [count]) : luts.q4Tensor(format, "F32", [count])
        }
    }

    /// Writes a contiguous affine projection without allocating an intermediate dense matrix.
    func convert(
        _ matrices: [Matrix], bits: Int, weights: ManagedMetalBuffer,
        scales: ManagedMetalBuffer, biases: ManagedMetalBuffer
    ) throws {
        try dispatch(affine) { encoder in
            var row = 0
            for matrix in matrices {
                for (index, slice) in [matrix.codes, matrix.scales, matrix.signs, matrix.lookup].enumerated() {
                    let input = slice ?? matrix.codes
                    encoder.setBuffer(try buffer(input.rawMTLBuffer), offset: input.byteOffset, index: index)
                }
                let base = row * matrix.columns
                encoder.setBuffer(try buffer(weights.rawMTLBuffer), offset: base * bits / 8, index: 4)
                encoder.setBuffer(try buffer(scales.rawMTLBuffer), offset: base / 32, index: 5)
                encoder.setBuffer(try buffer(biases.rawMTLBuffer), offset: base / 32, index: 6)
                var dims = SIMD4<Int32>(Int32(matrix.columns), Int32(matrix.bits), Int32(bits), 0)
                encoder.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 7)
                encoder.setThreadgroupMemoryLength(matrix.columns * 4, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: matrix.rows, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                row += matrix.rows
            }
        }
    }

    /// Splits the 5-bit tail into high nibbles, refinement bits and conservative residual bounds.
    func certify(
        _ matrices: [Matrix], high: ManagedMetalBuffer, low: ManagedMetalBuffer, bounds: ManagedMetalBuffer
    ) throws {
        try dispatch(certificate) { encoder in
            var row = 0
            for matrix in matrices {
                guard let scales = matrix.scales, let lookup = matrix.lookup, matrix.bits == 5 else {
                    throw AnvilEngineError.invalidManifest("Invalid Cert4p1 tail")
                }
                for (index, input) in [matrix.codes, scales, lookup].enumerated() {
                    encoder.setBuffer(try buffer(input.rawMTLBuffer), offset: input.byteOffset, index: index)
                }
                encoder.setBuffer(try buffer(high.rawMTLBuffer), offset: row * 1024, index: 3)
                encoder.setBuffer(try buffer(low.rawMTLBuffer), offset: row * 256, index: 4)
                encoder.setBuffer(try buffer(bounds.rawMTLBuffer), offset: row * 2, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: matrix.rows, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                row += matrix.rows
            }
        }
    }

    private func buffer(_ address: UnsafeMutableRawPointer) throws -> any MTLBuffer {
        guard let result = Unmanaged<AnyObject>.fromOpaque(address).takeUnretainedValue() as? any MTLBuffer else {
            throw AnvilEngineError.metalInitializationFailed("Missing Qwen4 projection buffer")
        }
        return result
    }

    private func dispatch(
        _ pipeline: any MTLComputePipelineState, encode: (any MTLComputeCommandEncoder) throws -> Void
    ) throws {
        try autoreleasepool {
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw AnvilEngineError.metalInitializationFailed("Cannot encode Qwen4 weight conversion")
            }
            encoder.setComputePipelineState(pipeline)
            do {
                try encode(encoder)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        // Extract a little-endian field with zero extension at the right edge of a trellis row.
        inline uint field(device const uchar *row, uint bit, uint bits, uint size) {
            const uint p = bit / 8;
            uint result = row[p];
            if (p + 1 < size) result |= uint(row[p + 1]) << 8;
            if (bits > 9 && p + 2 < size) result |= uint(row[p + 2]) << 16;
            return (result >> (bit % 8)) & ((1u << bits) - 1u);
        }

        kernel void qwen4_affine(
            device const uchar *codes [[buffer(0)]], device const half *scale [[buffer(1)]],
            device const char *signs [[buffer(2)]], device const float *lut [[buffer(3)]],
            device uint *words [[buffer(4)]], device bfloat *scales [[buffer(5)]],
            device bfloat *biases [[buffer(6)]], constant int4 &dims [[buffer(7)]],
            threadgroup float *x [[threadgroup(0)]],
            uint row [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
            const uint n = dims.x, width = abs(dims.y), bits = dims.z;
            if (width >= 16) {
                for (uint i = lane; i < n; i += 256) {
                    const uint j = row * n + i;
                    x[i] = width == 16 ? float(((device const bfloat*)codes)[j])
                                       : float(bfloat(((device const half*)codes)[j]));
                }
            } else {
                const uint bytes = n * width / 8;
                for (uint i = lane; i < n; i += 256) {
                    uint code = dims.y < 0 ? field(codes + row * bytes, (n-1-i) * width, 12, bytes)
                                           : field(codes + row * bytes, i * width, width, bytes);
                    x[i] = float(half(lut[code]) * scale[row]);
                }
                // Inverse normalised Sylvester transform. Each pair belongs to one thread.
                for (uint d = 1; d < n; d *= 2) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = lane; j < n / 2; j += 256) {
                        uint i = j + (j & ~(d-1));
                        float a = x[i], b = x[i+d];
                        x[i] = a + b;
                        x[i+d] = a - b;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < n; i += 256)
                    x[i] = float(bfloat(x[i] * rsqrt(float(n)) * float(signs[i])));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane >= n / 64) return;
            const uint g = row * (n / 64) + lane;
            const float levels = float((1u << bits) - 1u);
            threadgroup float *values = x + 64 * lane;
            float lo = values[0], hi = lo;
            for (uint j = 1; j < 64; ++j) {
                lo = min(lo, values[j]);
                hi = max(hi, values[j]);
            }
            const bool useLo = abs(lo) > abs(hi);
            const float edge = useLo ? lo : hi;
            const float step = max(precise::divide(hi - lo, levels), 1e-7f);
            const float initial = useLo ? step : -step;
            const float q0 = round(precise::divide(edge, initial));
            const float s = q0 == 0.0f ? initial : precise::divide(edge, q0);
            const float bias = q0 == 0.0f ? 0.0f : edge;
            scales[g] = bfloat(s);
            biases[g] = bfloat(bias);
            uint offset = g * 2 * bits, packed = 0, shift = 0;
            for (uint j = 0; j < 64; ++j) {
                uint q = uint(clamp(round(precise::divide(values[j] - bias, s)), 0.0f, levels));
                packed |= q << shift;
                shift += bits;
                if (shift >= 32) {
                    words[offset++] = packed;
                    shift -= 32;
                    packed = q >> (bits - shift);
                }
            }
        }

        kernel void qwen4_certify(
            device const uchar *codes [[buffer(0)]], device const half *scales [[buffer(1)]],
            device const float *lut [[buffer(2)]], device uint *high [[buffer(3)]],
            device uint *low [[buffer(4)]], device half *bounds [[buffer(5)]],
            uint row [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
            const uint g = row * 64 + lane;
            uint lo = 0;
            float2 squares = float2(0);
            for (uint q = 0; q < 4; ++q) {
                uint hi = 0;
                for (uint i = 0; i < 8; ++i) {
                    uint j = q * 8 + i;
                    uint v = field(codes + g * 20, j * 5, 5, 20);
                    hi |= (v >> 1) << (i * 4);
                    lo |= (v & 1) << j;
                    float a = float(half(lut[v & ~1u])), b = float(half(lut[v | 1u]));
                    float mid = float(half((a + b) * 0.5f));
                    float2 terms((v & 1 ? b : a) - mid, mid);
                    squares = fma(terms, terms, squares);
                }
                high[g * 4 + q] = hi;
            }
            low[g] = lo;
            threadgroup float2 sums[2];
            float2 subtotal = simd_sum(squares);
            if (lane % 32 == 0) sums[lane / 32] = subtotal;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                // Include accumulation error in both 2048-term dot products and round outwards.
                float2 norms = sqrt(sums[0] + sums[1]);
                float radius = (1.002f * norms.x + 0.00026f * norms.y) * abs(float(scales[row]));
                half bound = half(radius);
                if (float(bound) < radius) bound = as_type<half>(ushort(as_type<ushort>(bound) + 1u));
                bounds[row] = bound;
            }
        }
        """
}
