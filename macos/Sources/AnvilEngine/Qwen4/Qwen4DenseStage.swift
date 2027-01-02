import CAnvilMetalCore
import CAnvilQwen4
import Foundation

/// Specialises the native head projection for the eight supported token counts.
///
/// Each SIMD group decodes one vocabulary row. All tokens share the decoded weights.
/// The dispatch reads the native RHT output in bucket, token and column order.
enum Qwen4DenseStage {
    static func name(_ tokens: Int) -> String { "anvil_qwen4_stage_\(tokens)" }

    static func compile(engine: OpaquePointer) throws {
        let functions = (1...8).map { tokens in
            """
            kernel void \(name(tokens))(
                const device half *x [[buffer(0)]],
                const device uint *codes [[buffer(1)]],
                const device half *scales [[buffer(2)]],
                const device half *levels [[buffer(3)]],
                const device uint *dims [[buffer(4)]],
                constant uint *meta [[buffer(12)]],
                device float *output [[buffer(13)]],
                uint group [[threadgroup_position_in_grid]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]
            ) {
                const uint row = group * 8 + simd;
                if (row >= meta[0]) return;
                uint m = 0;
                while (m + 1 < meta[1] && row >= dims[(m + 1) * 6]) ++m;
                const device uint *d = dims + 6 * m;
                const uint localRow = row - d[0];
                const device uint *w = codes + d[1] + localRow * d[2];
                const device half *lut = levels + d[3];
                const device half *input = x + m * 2048 * \(tokens);
                const float scale = float(scales[d[4] + localRow]);
                float sums[\(tokens)] = {};
                switch (d[5]) {
                    case 5: project<\(tokens),5>(w, lut, input, lane, sums); break;
                    case 6: project<\(tokens),6>(w, lut, input, lane, sums); break;
                    case 8: project<\(tokens),8>(w, lut, input, lane, sums); break;
                    case 12: project<\(tokens),12>(w, lut, input, lane, sums); break;
                }
                for (uint t = 0; t < \(tokens); ++t) {
                    const float total = simd_sum(sums[t]);
                    if (lane == 0) output[t * meta[0] + row] = total * scale;
                }
            }
            """
        }
        let source = """
            #include <metal_stdlib>
            using namespace metal;

            template<uint T, uint B>
            inline void project(const device uint *w, const device half *lut,
                                const device half *x, uint lane, thread float *sums) {
                // RTR5 stores overlapping 12-bit states in reverse column order.
                constexpr uint stride = B == 12 ? 5 : B;
                constexpr uint words = 2048 * stride / 32;
                for (uint c = lane * 4; c < 2048; c += 128) {
                    half4 weights;
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        const uint bit = (B == 12 ? 2047 - c - i : c + i) * stride;
                        const uint index = bit >> 5, shift = bit & 31;
                        uint value = w[index] >> shift;
                        if (shift + B > 32 && index + 1 < words)
                            value |= w[index + 1] << (32 - shift);
                        weights[i] = lut[value & ((1u << B) - 1)];
                    }
                    #pragma unroll
                    for (uint t = 0; t < T; ++t) {
                        const half4 a = *(const device half4 *)(x + t * 2048 + c);
                        sums[t] += dot(float4(a), float4(weights));
                    }
                }
            }
            """
        try Qwen4Metal.compile(
            engine: engine, tag: "qwen4_dense_stage", source: ([source] + functions).joined(separator: "\n"))
    }
}

extension Qwen4Weights {
    /// Binds file-relative code and scale offsets without concatenating the large mapped tensors.
    func bindDenseStage(
        head: inout Q4LMHeadDesc, file: SafetensorsFile, buckets: [(rows: Int, format: String)]
    ) throws {
        let matrices = try buckets.enumerated().map { index, bucket in
            try Qwen4Repack.Matrix(
                file: file, prefix: "b\(index + 1)", rows: bucket.rows, columns: 2048,
                format: bucket.format, luts: luts)
        }
        func span(_ slices: [TensorSlice]) throws -> LamqPtrView {
            guard let start = slices.map(\.view.ptr).min(),
                let end = slices.map({ $0.view.ptr + $0.view.nbytes }).max(),
                end > start, end - start <= UInt32.max
            else { throw AnvilEngineError.invalidManifest("Invalid LM head bucket range") }
            return LamqPtrView(ptr: start, nbytes: end - start)
        }
        head.codes = try span(matrices.map(\.codes))
        head.scales = try span(matrices.compactMap(\.scales))
        var dims: [UInt32] = []
        var levels: [Float16] = []
        var signs: [Float] = []
        var rows = 0
        for matrix in matrices {
            guard [5, 6, 8, -5].contains(matrix.bits),
                let scale = matrix.scales, let sign = matrix.signs, let lut = matrix.lookup,
                matrix.codes.view.ptr.isMultiple(of: 4), scale.view.ptr.isMultiple(of: 2)
            else { throw AnvilEngineError.invalidManifest("Invalid Qwen4 LM head matrix") }
            let codeOffset = (matrix.codes.view.ptr - head.codes.ptr) / 4
            let scaleOffset = (scale.view.ptr - head.scales.ptr) / 2
            dims += [
                UInt32(rows), UInt32(codeOffset), UInt32(abs(matrix.bits) * 64), UInt32(levels.count),
                UInt32(scaleOffset), matrix.bits < 0 ? 12 : UInt32(matrix.bits),
            ]
            let table = UnsafeBufferPointer(start: lut.pointer.assumingMemoryBound(to: Float.self), count: lut.shape[0])
            levels.append(contentsOf: table.map { Float16($0) })
            let input = UnsafeBufferPointer(start: sign.pointer.assumingMemoryBound(to: Int8.self), count: 2048)
            signs.append(contentsOf: input.map { Float($0) })
            rows += matrix.rows
        }
        head.m1 = UInt32(rows)
        head.n_mats = UInt32(matrices.count)
        head.dims = try store(dims)
        head.levels = try store(levels)
        head.s_in = try store(signs)
        // The native encoder binds seven LUT arguments even for per-matrix tables.
        let table = head.levels
        withUnsafeMutableBytes(of: &head.luts) { bytes in
            bytes.bindMemory(to: LamqPtrView.self).update(repeating: table)
        }
        try Qwen4DenseStage.compile(engine: engine)
        let names = try (1...8).map { try keepString(Qwen4DenseStage.name($0)) }
        withUnsafeMutableBytes(of: &head.stage_kname) { bytes in
            let target = bytes.bindMemory(to: UnsafePointer<CChar>?.self)
            for index in names.indices { target[index] = names[index] }
        }
        withUnsafeMutableBytes(of: &head.stage_sg) { $0.bindMemory(to: UInt32.self).update(repeating: 8) }
        withUnsafeMutableBytes(of: &head.stage_ntg) {
            $0.bindMemory(to: UInt32.self).update(repeating: UInt32((rows + 7) / 8))
        }
    }
}
