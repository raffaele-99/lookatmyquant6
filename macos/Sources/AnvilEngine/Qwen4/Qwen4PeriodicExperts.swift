import CAnvilMetalCore
import CAnvilQwen4

/// Decodes resident experts with periodic RTR widths in the Qwen4 14 GB checkpoint.
///
/// Each SIMD group computes one row. A grouped prefill can share that row across four routed tokens.
/// Both projections use the same expert plan and preserve the router's original slot order.
enum Qwen4PeriodicExperts {
    static let plan = "anvil_qwen4_periodic_plan"

    /// Maps native dispatch IDs to consecutive rows in the scalar lookup table.
    static let formats = [4, 5, 6, 12, 13, 14, 15, 16]

    static func name(gateUp: Bool, grouped: Bool) -> String {
        "anvil_qwen4_periodic_\(gateUp ? "gu" : "dn")_\(grouped ? "group" : "single")"
    }

    /// Compiles the routing plan and all native shape specialisations into a single library.
    static func compile(engine: OpaquePointer) throws {
        var source = implementation
        for gateUp in [true, false] {
            for grouped in [false, true] {
                source += """

                    kernel void \(name(gateUp: gateUp, grouped: grouped))(
                        const device half *input [[buffer(0)]],
                        const device uint *codes [[buffer(1)]],
                        const device half *scales [[buffer(2)]],
                        const device uint *formats [[buffer(3)]],
                        const device uint *codeOffsets [[buffer(4)]],
                        const device uint *scaleOffsets [[buffer(5)]],
                        const device half *levels [[buffer(12)]],
                        const device uint *slots [[buffer(13)]],
                        constant uint *meta [[buffer(14)]],
                        device float *output [[buffer(15)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]
                    ) {
                        project<\(gateUp ? 2048 : 512), \(grouped)>(
                            input, codes, scales, formats, codeOffsets, scaleOffsets,
                            levels, slots, meta, output, group * 8 + simd, lane);
                    }

                    """
            }
        }
        try Qwen4Metal.compile(engine: engine, tag: "qwen4_periodic", source: source)
    }

    private static let implementation = """
        #include <metal_stdlib>
        using namespace metal;

        // Up to 128 routes fit in 257 words of the native 520-word plan.
        // Each pair holds the expert ID and four one-based slot IDs. Zero terminates a partial group.
        kernel void \(plan)(
            const device uint *experts [[buffer(0)]],
            constant uint &count [[buffer(2)]],
            device uint *plan [[buffer(3)]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            threadgroup atomic_uint units;
            threadgroup uint ids[128];
            if (tid == 0) atomic_store_explicit(&units, 0u, memory_order_relaxed);
            if (tid < count) ids[tid] = experts[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < count) {
                const uint id = ids[tid];
                uint rank = 0;
                for (uint s = 0; s < tid; ++s) rank += uint(ids[s] == id);
                if ((rank & 3) == 0) {
                    uint packed = tid + 1, shift = 8;
                    for (uint s = tid + 1; s < count && shift < 32; ++s) {
                        if (ids[s] == id) {
                            packed |= (s + 1) << shift;
                            shift += 8;
                        }
                    }
                    const uint unit = atomic_fetch_add_explicit(&units, 1u, memory_order_relaxed);
                    plan[2 * unit + 1] = id;
                    plan[2 * unit + 2] = packed;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) plan[0] = atomic_load_explicit(&units, memory_order_relaxed);
        }

        // The final column occupies the least significant bits. Each state spans twelve bits.
        // Each vector gives the four-column width and offsets of the first three states.
        constant uint4 schedules[8] = {
            uint4(8, 6, 4, 2), uint4(12, 9, 6, 3), uint4(16, 12, 8, 4),
            uint4(6, 5, 3, 2), uint4(9, 7, 5, 3), uint4(10, 8, 5, 3),
            uint4(11, 9, 6, 3), uint4(14, 11, 7, 4)
        };

        template<uint K, bool Grouped>
        inline void project(
            const device half *input, const device uint *codes, const device half *scales,
            const device uint *formats, const device uint *codeOffsets, const device uint *scaleOffsets,
            const device half *levels, const device uint *slots, constant uint *meta,
            device float *output, uint index, uint lane
        ) {
            const uint rows = meta[0], count = Grouped ? slots[0] : meta[1];
            const uint step = (Grouped ? meta[2] : meta[3]) * 8;
            constexpr uint limit = Grouped ? 4 : 1;
            for (; index < rows * count; index += step) {
                const uint unit = index / rows, row = index % rows;
                const uint expert = Grouped ? slots[1 + 2 * unit] : slots[unit];
                const uint packed = Grouped ? slots[2 + 2 * unit] : unit + 1;
                const uint fid = formats[expert];
                const uint table = fid < 12 ? fid - 4 : fid - 9;
                const uint4 schedule = schedules[table];
                const uint words = schedule.x * (K / 128);
                const device uint *w = codes + codeOffsets[expert] + row * words;
                const device half *lut = levels + 4096 * table;
                const float scale = float(scales[scaleOffsets[expert] + row]);
                float sums[limit] = {};
                for (uint c = lane; c < K / 4; c += 32) {
                    const uint bit = (K / 4 - c - 1) * schedule.x;
                    const uint offset = bit >> 5, shift = bit & 31;
                    uint states = w[offset] >> shift;
                    if (shift != 0 && offset + 1 < words)
                        states |= w[offset + 1] << (32 - shift);
                    const float4 weights = float4(
                        lut[(states >> schedule.y) & 4095], lut[(states >> schedule.z) & 4095],
                        lut[(states >> schedule.w) & 4095], lut[states & 4095]);
                    #pragma unroll
                    for (uint i = 0; i < limit; ++i) {
                        const uint slot = (packed >> (8 * i)) & 255;
                        if (slot != 0) {
                            const uint token = K == 2048 ? (slot - 1) / 8 : slot - 1;
                            const device half4 *x = (const device half4 *)(input + token * K);
                            sums[i] += dot(float4(x[c]), weights);
                        }
                    }
                }
                #pragma unroll
                for (uint i = 0; i < limit; ++i) {
                    const uint slot = (packed >> (8 * i)) & 255;
                    const float sum = simd_sum(sums[i]);
                    if (lane == 0 && slot != 0) output[(slot - 1) * rows + row] = sum * scale;
                }
            }
        }

        """
}

extension Qwen4Weights {
    /// Packs scalar lookup tables once per distinct set of expert formats and binds the shader names.
    func bindPeriodic(side: inout Q4MoESideDesc, tables: [Int: TensorSlice], gateUp: Bool) throws {
        let sources = try Qwen4PeriodicExperts.formats.map { id in
            guard let table = tables[id], table.dtype == "F32", table.shape == [4096] else {
                throw AnvilEngineError.invalidManifest("Missing Qwen4 expert lookup table \(id)")
            }
            return table
        }
        let key = sources.map(\.view.ptr)
        if periodicTables.isEmpty { try Qwen4PeriodicExperts.compile(engine: engine) }
        if periodicTables[key] == nil {
            periodicTables[key] = try store(sources.flatMap { try $0.q4Floats().map(Float16.init) })
        }
        guard let lookup = periodicTables[key] else {
            throw AnvilEngineError.internalError("Cannot allocate Qwen4 expert tables")
        }
        // The native encoder binds all seven arguments. The periodic kernels read only the scalar table.
        withUnsafeMutableBytes(of: &side.luts) { $0.bindMemory(to: LamqPtrView.self).update(repeating: lookup) }
        side.sg_t1 = 8
        side.sg_grp = 8
        side.ntg_t1 = side.m_rows
        side.ntg_grp = side.m_rows
        side.plan_cap = 128
        side.kname_plan = try keepString(Qwen4PeriodicExperts.plan)
        side.kname_t1 = try keepString(Qwen4PeriodicExperts.name(gateUp: gateUp, grouped: false))
        side.kname_grp = try keepString(Qwen4PeriodicExperts.name(gateUp: gateUp, grouped: true))
    }
}
