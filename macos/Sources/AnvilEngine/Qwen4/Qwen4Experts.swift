import CAnvilMetalCore
import CAnvilQwen4
import Darwin
import Foundation

/// Owns the POSIX descriptor and optional mapping used by the native parallel pread workers.
final class Qwen4ColdFile {
    let descriptor: Int32
    let length: Int
    let pointer: UnsafePointer<UInt8>?

    init(url: URL) throws {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC | O_NONBLOCK)
        guard fd >= 0 else { throw AnvilEngineError.checkpointNotFound(url.path) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size > 0 else {
            Darwin.close(fd)
            throw AnvilEngineError.invalidManifest("Invalid cold expert file \(url.lastPathComponent)")
        }
        descriptor = fd
        length = Int(info.st_size)
        let address = mmap(nil, length, PROT_READ, MAP_SHARED, fd, 0)
        pointer = address == MAP_FAILED ? nil : UnsafeRawPointer(address)?.assumingMemoryBound(to: UInt8.self)
    }

    deinit {
        if let pointer {
            let base = UnsafeMutableRawPointer(mutating: pointer)
            _ = msync(base, length, MS_INVALIDATE)
            munmap(base, length)
        }
        Darwin.close(descriptor)
    }
}

extension Qwen4Weights {
    /// The serialized format IDs and the Metal dispatch IDs belong to different namespaces.
    private struct Format {
        let name: String
        let id: Int
        let quarterBits: Int

        init(_ code: UInt8) throws {
            switch code {
            case 1: (name, id, quarterBits) = ("rtr2", 4, 8)
            case 2: (name, id, quarterBits) = ("rtr3", 5, 12)
            case 3: (name, id, quarterBits) = ("rtr4", 6, 16)
            case 11: (name, id, quarterBits) = ("rtr1p5", 12, 6)
            case 12: (name, id, quarterBits) = ("rtr2p25", 13, 9)
            case 13: (name, id, quarterBits) = ("rtr2p5", 14, 10)
            case 14: (name, id, quarterBits) = ("rtr2p75", 15, 11)
            case 15: (name, id, quarterBits) = ("rtr3p5", 16, 14)
            default: throw AnvilEngineError.unsupportedModel("Unknown routed expert format \(code)")
            }
        }
    }

    private struct Slab {
        let codes: TensorSlice
        let scales: TensorSlice
        let signs: TensorSlice?
        let stride: Int
    }

    /// View spans include the small interleaved expert-ID tensors between code slabs.
    private struct Side {
        var desc: Q4MoESideDesc
        let formats: [Format]
        let slots: [Int32]
        let signs: [UInt8]
    }

    func bindExperts(
        layer: inout Q4LayerDesc, directory: URL, file: SafetensorsFile,
        metadata: Qwen4LayerMetadata, tables: SafetensorsFile
    ) throws {
        let split = metadata.isSplit ?? false
        let gu = try file.q4Tensor("exp.gu.fmt", "U8", [256]).q4Values(UInt8.self).map(Format.init)
        let dn = try file.q4Tensor("exp.dn.fmt", "U8", [256]).q4Values(UInt8.self).map(Format.init)
        let periodic = (gu + dn).contains { $0.id > 6 }
        guard !(split && periodic) else {
            throw AnvilEngineError.unsupportedModel("Split routing requires RTR2, RTR3 or RTR4")
        }
        let gate = try side(
            gateUp: true, file: file, tables: tables, formats: gu, overrides: metadata.experts.guFormats,
            split: split, periodic: periodic)
        let down = try side(
            gateUp: false, file: file, tables: tables, formats: dn, overrides: metadata.experts.dnFormats,
            split: split, periodic: periodic)
        if split {
            layer.split = try splitLayer(directory: directory, gate: gate, down: down, metadata: metadata.experts)
        } else {
            layer.gu_side = gate.desc
            layer.dn_side = down.desc
            let buffer = try allocate(256 * 512 * MemoryLayout<Float>.stride)
            let signs = buffer.pointer.assumingMemoryBound(to: Float.self)
            for (i, byte) in down.signs.enumerated() {
                for bit in 0..<8 { signs[i * 8 + bit] = byte & (1 << bit) == 0 ? -1 : 1 }
            }
            layer.dn_s_in_all = buffer.view
        }
    }

    private func side(
        gateUp: Bool, file: SafetensorsFile, tables: SafetensorsFile, formats: [Format],
        overrides: [String: Qwen4LayerMetadata.Experts.Format], split: Bool, periodic: Bool
    ) throws -> Side {
        let prefix = gateUp ? "exp.gu." : "exp.dn."
        let rows = gateUp ? 1024 : 2048
        let columns = gateUp ? 2048 : 512
        let slots = try file.q4Tensor(prefix + (split ? "hot_slot" : "slot"), "I32", [256]).q4Values(Int32.self)
        let active = formats.indices.filter { slots[$0] >= 0 }
        guard split || active.count == 256 else {
            throw AnvilEngineError.invalidManifest("Missing resident expert slots")
        }
        var slabs: [Int: Slab] = [:]
        var lookups: [Int: TensorSlice] = [:]
        let names = file.tensorNames
        for format in formats where lookups[format.id] == nil {
            let base = prefix + format.name + "."
            let info = overrides[format.name]
            guard info?.outRot != true else {
                throw AnvilEngineError.unsupportedModel("Rotated expert output at \(base)")
            }
            let key = info?.lutKey ?? (names.contains(base + "lut") ? base + "lut" : format.name)
            lookups[format.id] = try (names.contains(key) ? file : tables).q4Tensor(key, "F32", [4096])
            let count = active.count { formats[$0].id == format.id }
            guard count > 0 else { continue }
            let width = columns * format.quarterBits / 128
            let codes = try file.tensor(named: base + "codes")
            guard ["I32", "U32"].contains(codes.dtype), codes.shape == [count, rows, width] else {
                throw AnvilEngineError.invalidManifest("Invalid slab \(base)codes")
            }
            let scales = try file.q4Tensor(base + "scales", "F16", [count, rows])
            let signs = try gateUp ? nil : file.q4Tensor(base + "s_in_bits", "U8", [count, 64])
            slabs[format.id] = Slab(codes: codes, scales: scales, signs: signs, stride: rows * width)
        }

        func span(_ slices: [TensorSlice], unit: UInt64) throws -> LamqPtrView {
            guard let start = slices.map(\.view.ptr).min(),
                let end = slices.map({ $0.view.ptr + $0.view.nbytes }).max()
            else { return LamqPtrView() }
            guard (end - start) / unit <= UInt32.max,
                slices.allSatisfy({ $0.view.ptr.isMultiple(of: unit) })
            else { throw AnvilEngineError.invalidManifest("Invalid expert offset") }
            return LamqPtrView(ptr: start, nbytes: end - start)
        }

        var desc = Q4MoESideDesc()
        desc.m_rows = UInt32(rows)
        desc.n_cols = UInt32(columns)
        desc.codes = try span(slabs.values.map(\.codes), unit: 4)
        desc.scales = try span(slabs.values.map(\.scales), unit: 2)
        var codeOffsets: [UInt32] = []
        var scaleOffsets: [UInt32] = []
        var signs: [UInt8] = []
        for expert in active {
            let local = Int(slots[expert])
            guard let slab = slabs[formats[expert].id], local < slab.codes.shape[0] else {
                throw AnvilEngineError.invalidManifest("Invalid \(prefix)slot for expert \(expert)")
            }
            codeOffsets.append(UInt32((slab.codes.view.ptr - desc.codes.ptr) / 4) + UInt32(local * slab.stride))
            scaleOffsets.append(UInt32((slab.scales.view.ptr - desc.scales.ptr) / 2) + UInt32(local * rows))
            if let bits = slab.signs {
                let start = (bits.pointer + 64 * local).assumingMemoryBound(to: UInt8.self)
                signs.append(contentsOf: UnsafeBufferPointer(start: start, count: 64))
            }
        }
        if !active.isEmpty {
            desc.exp_code_off = try store(codeOffsets)
            desc.exp_scale_off = try store(scaleOffsets)
        }
        if !split {
            desc.exp_fid = try store(formats.map { UInt32($0.id) })
            desc.kern_fid = desc.exp_fid
        }
        desc.file_backed = 1
        if periodic {
            for code in [1, 2, 3, 11, 12, 13, 14, 15] {
                let format = try Format(UInt8(code))
                if lookups[format.id] == nil {
                    lookups[format.id] = try tables.q4Tensor(format.name, "F32", [4096])
                }
            }
            try bindPeriodic(side: &desc, tables: lookups, gateUp: gateUp)
        } else {
            desc.sg_t1 = 4
            desc.sg_grp = 4
            desc.ntg_t1 = 128
            desc.ntg_grp = 128
            desc.plan_cap = 64
            for (id, source) in lookups {
                let view = try decodeTable(id: id, source: source)
                withUnsafeMutableBytes(of: &desc.luts) { $0.bindMemory(to: LamqPtrView.self)[id] = view }
                desc.f456_mask |= 1 << (id - 4)
            }
        }
        return Side(desc: desc, formats: formats, slots: slots, signs: signs)
    }

    /// Builds the Fiber128 RTR2 table and paired RTR3/RTR4 tables shared by all resident layers.
    private func decodeTable(id: Int, source: TensorSlice) throws -> LamqPtrView {
        if let cached = expertTables[source.view.ptr] { return cached }
        let lut = try source.q4Floats().map(Float16.init)
        let stride = id == 5 ? 4 : 8
        let buffer = try allocate(8192 * stride * 2)
        let table = buffer.pointer.assumingMemoryBound(to: Float16.self)
        for j in 0..<8192 {
            let row = table + j * stride
            if id == 4 {
                let m = j & 4095
                let left = ((j >> 12) << 10) | (m >> 2)
                row[0] = lut[m]
                row[1] = lut[left]
                row[2] = lut[2048 | left]
                row[3] = lut[j >> 1]
                for bit in 0..<4 { row[4 + bit] = lut[((m << 2) | bit) & 4095] }
            } else {
                let shift = id == 5 ? 2 : 3
                for bit in 0..<(stride / 2) { row[bit] = lut[(j >> shift) | (bit << (13 - shift))] }
                for bit in 0..<(stride / 2) { row[stride / 2 + bit] = lut[((j << 1) | (bit & 1)) & 4095] }
            }
        }
        expertTables[source.view.ptr] = buffer.view
        return buffer.view
    }

    /// Binds permanent hot rows by local ID and cold records by global expert ID.
    private func splitLayer(
        directory: URL, gate: Side, down: Side, metadata: Qwen4LayerMetadata.Experts
    ) throws -> Q4SplitLayerDesc {
        var result = Q4SplitLayerDesc()
        result.is_split = 1
        result.gu_f456_mask = gate.desc.f456_mask
        result.dn_f456_mask = down.desc.f456_mask
        result.gu_luts = gate.desc.luts
        result.dn_luts = down.desc.luts
        result.hot_gu_codes = gate.desc.codes
        result.hot_gu_scales = gate.desc.scales
        result.hot_gu_coff = gate.desc.exp_code_off
        result.hot_gu_soff = gate.desc.exp_scale_off
        result.hot_dn_codes = down.desc.codes
        result.hot_dn_scales = down.desc.scales
        result.hot_dn_coff = down.desc.exp_code_off
        result.hot_dn_soff = down.desc.exp_scale_off
        result.cold_fd = -1
        result.cold_dir_fd = -1
        result.cold_ubc_fd = -1
        let records = metadata.coldIndex ?? [:]
        var file: Qwen4ColdFile?
        if !records.isEmpty {
            guard let name = metadata.coldFile, !name.contains("/") else {
                throw AnvilEngineError.invalidManifest("Invalid cold expert filename")
            }
            let cold = try Qwen4ColdFile(url: directory.appending(path: name))
            coldFiles.append(cold)
            file = cold
            result.cold_fd = cold.descriptor
            result.cold_mm_base = cold.pointer
            result.cold_mm_len = UInt64(cold.length)
        }
        var ids = [Int32](repeating: -1, count: 256)
        var offsets = [UInt64](repeating: 0, count: 256)
        var lengths = [UInt32](repeating: 0, count: 256)
        var layout = [UInt32](repeating: 0, count: 256 * 5)
        var hot = 0
        for id in 0..<256 {
            let resident = gate.slots[id] >= 0
            guard resident == (down.slots[id] >= 0) else {
                throw AnvilEngineError.invalidManifest("Mismatched hot expert slots")
            }
            if resident {
                ids[id] = Int32(hot)
                hot += 1
                continue
            }
            guard let file, let record = records[String(id)], record.offset >= 0,
                (1...2_097_152).contains(record.nbytes), record.nbytes.isMultiple(of: 4),
                record.offset <= file.length - record.nbytes, record.parts.count == 5
            else { throw AnvilEngineError.invalidManifest("Invalid cold expert record \(id)") }
            let sizes = [gate.formats[id].quarterBits * 65_536, 2048, down.formats[id].quarterBits * 32_768, 4096, 64]
            var offset = 0
            for (i, part) in record.parts.enumerated() {
                let types = i == 4 ? ["uint8"] : (i.isMultiple(of: 2) ? ["int32", "uint32"] : ["float16"])
                guard part.name == ["codes", "scales", "codes", "scales", "s_in_bits"][i],
                    part.side == (i < 2 ? "gu" : "dn"), types.contains(part.dtype), part.nbytes == sizes[i]
                else { throw AnvilEngineError.invalidManifest("Invalid cold expert layout \(id)") }
                layout[id * 5 + i] = UInt32(offset)
                offset += part.nbytes
            }
            guard offset <= record.nbytes else { throw AnvilEngineError.invalidManifest("Truncated cold expert") }
            offsets[id] = UInt64(record.offset)
            lengths[id] = UInt32(record.nbytes)
        }
        guard hot + records.count == 256 else {
            throw AnvilEngineError.invalidManifest("Inconsistent split expert count")
        }
        if hot > 0 {
            result.hot_sign_bits = try store(down.signs)
            result.hot_sign_offs = try store((0..<hot).map { UInt32($0 * 16) })
        }
        func write<T: BitwiseCopyable, U>(_ values: [T], to field: inout U) {
            withUnsafeMutableBytes(of: &field) { bytes in
                values.withUnsafeBytes { bytes.copyMemory(from: $0) }
            }
        }
        write(gate.formats.map { UInt8($0.id) }, to: &result.gu_fid)
        write(down.formats.map { UInt8($0.id) }, to: &result.dn_fid)
        write(ids, to: &result.hot_id_map)
        write(offsets, to: &result.cold_file_off)
        write(lengths, to: &result.cold_nbytes)
        write(layout, to: &result.cold_layout)
        try bindSplitPool(&result)
        return result
    }
}
