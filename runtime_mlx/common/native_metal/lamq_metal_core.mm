#import "lamq_metal_core.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

static constexpr size_t kApplePageSize = 16384u;

LamqBufRef LamqMetalContext::wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic) {
    if (ptr_u64 == 0 || nbytes == 0) {
        return {nil, 0, 0};
    }
    const uintptr_t addr = (uintptr_t)ptr_u64;
    const uintptr_t base = addr & ~(kApplePageSize - 1u);
    const size_t off = (size_t)(addr - base);
    const size_t map_len = lamq_align_up(off + (size_t)nbytes, kApplePageSize);
    const uintptr_t end = base + map_len;

    // O(1) lookup: static weights live in mapped_static_cache; dynamic cache buffers live in bounded mapped_dynamic_cache.
    if (!is_dynamic) {
        auto it = mapped_static_cache.find((uint64_t)base);
        if (it != mapped_static_cache.end() && it->second.length >= map_len) {
            return {it->second.buf, (NSUInteger)off, (NSUInteger)nbytes};
        }
        for (const auto &r : mapped_static) {
            if (addr >= r.base && end <= r.base + r.length) {
                return {r.buf, (NSUInteger)(addr - r.base), (NSUInteger)nbytes};
            }
        }
    } else {
        LamqDynKey dk{(uint64_t)base, (uint64_t)map_len};
        auto it = mapped_dynamic_cache.find(dk);
        if (it != mapped_dynamic_cache.end()) {
            return {it->second.buf, (NSUInteger)off, (NSUInteger)nbytes};
        }
    }

    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:(void *)base
                                                  length:map_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!buf) {
        return {nil, 0, 0};
    }
    LamqMappedRange entry{base, map_len, buf, is_dynamic};
    if (!is_dynamic) {
        mapped_static.push_back(entry);
        mapped_static_cache[(uint64_t)base] = entry;
    } else {
        if (mapped_dynamic_cache.size() >= 512u) {
            mapped_dynamic_cache.clear();
        }
        mapped_dynamic_cache[LamqDynKey{(uint64_t)base, (uint64_t)map_len}] = entry;
    }
    return {buf, (NSUInteger)off, (NSUInteger)nbytes};
}

void LamqMetalContext::clear_dynamic_maps() {
    mapped_dynamic_cache.clear();
}

LamqBufRef LamqMetalContext::wrap_fresh(uint64_t ptr_u64, uint64_t nbytes) {
    if (ptr_u64 == 0 || nbytes == 0) {
        return {nil, 0, 0};
    }
    const uintptr_t addr = (uintptr_t)ptr_u64;
    const uintptr_t base = addr & ~(kApplePageSize - 1u);
    const size_t off = (size_t)(addr - base);
    const size_t map_len = lamq_align_up(off + (size_t)nbytes, kApplePageSize);
    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:(void *)base
                                                  length:map_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!buf) return {nil, 0, 0};
    return {buf, (NSUInteger)off, (NSUInteger)nbytes};
}

id<MTLBuffer> LamqMetalContext::ensure_scratch(size_t needed_bytes) {
    const size_t aligned = lamq_align_up(std::max<size_t>(needed_bytes, kApplePageSize), kApplePageSize);
    if (scratch_buf != nil && scratch_cap >= aligned) {
        return scratch_buf;
    }
    scratch_buf = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    scratch_cap = scratch_buf ? aligned : 0;
    return scratch_buf;
}

id<MTLComputePipelineState> LamqMetalContext::pso(const char *name) {
    auto it = psos.find(name);
    return (it != psos.end()) ? it->second : nil;
}

int LamqMetalContext::compile_source(const char *lib_tag, const char *source_utf8, std::string &err_out) {
    @autoreleasepool {
        if (!device || !source_utf8) {
            err_out = "invalid Metal device or null source";
            return -1;
        }
        std::string tag = lib_tag ? std::string(lib_tag) : std::string("anon");
        if (libs.find(tag) != libs.end()) {
            return 0;
        }
        NSString *src = [NSString stringWithUTF8String:source_utf8];
        if (!src) {
            err_out = "invalid UTF-8 Metal source";
            return -2;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (@available(macOS 26.0, *)) {
            if (supports_metal4) {
                opts.languageVersion = MTLLanguageVersion4_0;
            } else {
                opts.languageVersion = MTLLanguageVersion3_2;
            }
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            err_out = err ? std::string(err.localizedDescription.UTF8String) : "Metal library compile failed";
            return -3;
        }
        libs[tag] = lib;

        NSArray<NSString *> *fnNames = [lib functionNames];
        for (NSString *fnName in fnNames) {
            std::string key(fnName.UTF8String);
            if (psos.find(key) != psos.end()) continue;
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            if (!fn || fn.functionType != MTLFunctionTypeKernel) continue;

            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            if (archive != nil) {
                desc.binaryArchives = @[archive];
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> st =
                [device newComputePipelineStateWithDescriptor:desc
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&perr];
            if (!st) {
                err_out = perr ? std::string(perr.localizedDescription.UTF8String)
                               : ("PSO creation failed for " + key);
                return -4;
            }
            psos[key] = st;
            if (archive != nil) {
                NSError *aerr = nil;
                if ([archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                    archive_dirty = true;
                }
            }
        }
        return 0;
    }
}

int LamqMetalContext::save_archive() {
    @autoreleasepool {
        if (archive == nil || !archive_dirty || archive_path.empty()) return 0;
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
        NSError *err = nil;
        BOOL ok = [archive serializeToURL:url error:&err];
        if (ok) {
            archive_dirty = false;
            return 0;
        }
        return -1;
    }
}

extern "C" {

LamqMetalContext *lamq_metal_create(const char *archive_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return nullptr;

        auto *ctx = new LamqMetalContext();
        ctx->device = dev;
        ctx->queue = q;
        if (@available(macOS 26.0, *)) {
            ctx->supports_metal4 = [dev supportsFamily:MTLGPUFamilyMetal4];
        } else {
            ctx->supports_metal4 = false;
        }
        if (archive_path && archive_path[0] != '\0') {
            ctx->archive_path = archive_path;
            MTLBinaryArchiveDescriptor *adesc = [MTLBinaryArchiveDescriptor new];
            NSString *nsPath = [NSString stringWithUTF8String:archive_path];
            if ([[NSFileManager defaultManager] fileExistsAtPath:nsPath]) {
                adesc.url = [NSURL fileURLWithPath:nsPath];
            }
            NSError *aerr = nil;
            ctx->archive = [dev newBinaryArchiveWithDescriptor:adesc error:&aerr];
            if (!ctx->archive && adesc.url != nil) {
                // Corrupt or mismatched GPU/OS archive: recreate fresh.
                adesc.url = nil;
                ctx->archive = [dev newBinaryArchiveWithDescriptor:adesc error:&aerr];
            }
        }
        return ctx;
    }
}

void lamq_metal_destroy(LamqMetalContext *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->save_archive();
        delete ctx;
    }
}

int lamq_metal_compile_source(
    LamqMetalContext *ctx,
    const char *lib_tag,
    const char *source_utf8,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    std::string err;
    int rc = ctx->compile_source(lib_tag, source_utf8, err);
    if (rc != 0 && err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", err.c_str());
    }
    return rc;
}

int lamq_metal_has_kernel(LamqMetalContext *ctx, const char *fn_name) {
    if (!ctx || !fn_name) return 0;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->pso(fn_name) != nil ? 1 : 0;
}

int lamq_metal_save_archive(LamqMetalContext *ctx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->save_archive();
}

double lamq_metal_last_gpu_ms(const LamqMetalContext *ctx) {
    return ctx ? ctx->last_gpu_ms : 0.0;
}

uint64_t lamq_metal_scratch_bytes(const LamqMetalContext *ctx) {
    return ctx ? (uint64_t)ctx->scratch_cap : 0ULL;
}

int lamq_metal_test_qlinear(
    LamqMetalContext *ctx,
    int bits,
    uint32_t T,
    uint32_t M,
    uint32_t K,
    LamqPtrView x_bf16,
    LamqPtrView w_codes,
    LamqPtrView w_scales,
    LamqPtrView w_biases,
    LamqPtrView y_bf16
) {
    if (!ctx || T == 0 || T > 8 || M == 0 || K == 0) return -1;
    @autoreleasepool {
        char kname[64];
        if (bits == 8) std::snprintf(kname, sizeof(kname), "lamq_q8_g64_t%u_bf16", T);
        else if (bits == 6) std::snprintf(kname, sizeof(kname), "lamq_q6_g64_t%u_bf16", T);
        else if (bits == 4) std::snprintf(kname, sizeof(kname), "lamq_q4_g64_t%u_bf16", T);
        else if (bits == 16) std::snprintf(kname, sizeof(kname), "lamq_bf16_t%u_bf16", T);
        else return -2;

        id<MTLComputePipelineState> st = ctx->pso(kname);
        if (!st) return -3;

        auto bx = ctx->wrap(x_bf16, true);
        auto bw = ctx->wrap(w_codes, true);
        auto bs = (bits == 16) ? LamqBufRef{nil, 0, 0} : ctx->wrap(w_scales, true);
        auto bb = (bits == 16) ? LamqBufRef{nil, 0, 0} : ctx->wrap(w_biases, true);
        auto by = ctx->wrap(y_bf16, true);
        if (!bx.buf || !bw.buf || !by.buf) return -4;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:st];
        uint32_t dims[4] = {T, M, K, 0u};
        if (bits == 16) {
            [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
            [enc setBuffer:bw.buf offset:bw.offset atIndex:1];
            [enc setBuffer:by.buf offset:by.offset atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
        } else {
            [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
            [enc setBuffer:bw.buf offset:bw.offset atIndex:1];
            [enc setBuffer:bs.buf offset:bs.offset atIndex:2];
            [enc setBuffer:bb.buf offset:bb.offset atIndex:3];
            [enc setBuffer:by.buf offset:by.offset atIndex:4];
            [enc setBytes:dims length:sizeof(dims) atIndex:5];
        }
        const NSUInteger ntg = (M + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        ctx->clear_dynamic_maps();
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

int lamq_metal_test_lm_bucket(
    LamqMetalContext *ctx,
    int fmt_id,
    uint32_t T,
    uint32_t M,
    uint32_t K,
    LamqPtrView x_f16,
    LamqPtrView codes,
    LamqPtrView scales,
    LamqPtrView lut,
    LamqPtrView y_f32
) {
    if (!ctx || T == 0 || T > 8 || M == 0 || K == 0) return -1;
    @autoreleasepool {
        char kname[64];
        if (fmt_id == 9) std::snprintf(kname, sizeof(kname), "lamq_lm5_t%u_f32", T);
        else if (fmt_id == 10) std::snprintf(kname, sizeof(kname), "lamq_lm6_t%u_f32", T);
        else if (fmt_id == 11) std::snprintf(kname, sizeof(kname), "lamq_lm8_t%u_f32", T);
        else if (fmt_id == 0) std::snprintf(kname, sizeof(kname), "lamq_fp16_lm_t%u_f32", T);
        else return -2;

        id<MTLComputePipelineState> st = ctx->pso(kname);
        if (!st) return -3;
        auto bx = ctx->wrap(x_f16, true);
        auto bc = ctx->wrap(codes, true);
        auto by = ctx->wrap(y_f32, true);
        if (!bx.buf || !bc.buf || !by.buf) return -4;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:st];
        uint32_t dims[4] = {T, M, K, 0u};
        if (fmt_id == 0) {
            [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
            [enc setBuffer:bc.buf offset:bc.offset atIndex:1];
            [enc setBuffer:by.buf offset:by.offset atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
        } else {
            auto bs = ctx->wrap(scales, true);
            auto bl = ctx->wrap(lut, true);
            if (!bs.buf || !bl.buf) return -4;
            [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
            [enc setBuffer:bc.buf offset:bc.offset atIndex:1];
            [enc setBuffer:bs.buf offset:bs.offset atIndex:2];
            [enc setBuffer:bl.buf offset:bl.offset atIndex:3];
            [enc setBuffer:by.buf offset:by.offset atIndex:4];
            [enc setBytes:dims length:sizeof(dims) atIndex:5];
        }
        const NSUInteger ntg = (M + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        ctx->clear_dynamic_maps();
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

int lamq_metal_test_bf12(
    LamqMetalContext *ctx,
    uint32_t T,
    uint32_t M,
    uint32_t K,
    uint32_t e_base,
    LamqPtrView x_bf16,
    LamqPtrView sm,
    LamqPtrView c4,
    LamqPtrView esc,
    LamqPtrView row_ptr,
    LamqPtrView y_bf16
) {
    if (!ctx || T == 0 || T > 8 || M == 0 || K == 0) return -1;
    @autoreleasepool {
        char kname[64];
        std::snprintf(kname, sizeof(kname), "lamq_bf12_t%u_bf16", T);
        id<MTLComputePipelineState> st = ctx->pso(kname);
        if (!st) return -3;
        auto bx = ctx->wrap(x_bf16, true);
        auto bsm = ctx->wrap(sm, true);
        auto bc4 = ctx->wrap(c4, true);
        auto besc = ctx->wrap(esc, true);
        auto brp = ctx->wrap(row_ptr, true);
        auto by = ctx->wrap(y_bf16, true);
        if (!bx.buf || !bsm.buf || !bc4.buf || !besc.buf || !brp.buf || !by.buf) return -4;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:st];
        uint32_t dims[4] = {T, M, K, e_base};
        [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
        [enc setBuffer:bsm.buf offset:bsm.offset atIndex:1];
        [enc setBuffer:bc4.buf offset:bc4.offset atIndex:2];
        [enc setBuffer:besc.buf offset:besc.offset atIndex:3];
        [enc setBuffer:brp.buf offset:brp.offset atIndex:4];
        [enc setBuffer:by.buf offset:by.offset atIndex:5];
        [enc setBytes:dims length:sizeof(dims) atIndex:6];
        const NSUInteger ntg = (M + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        ctx->clear_dynamic_maps();
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

int lamq_metal_test_rht2048(
    LamqMetalContext *ctx,
    uint32_t n_rows,
    LamqPtrView x_bf16,
    LamqPtrView signs_f32,
    LamqPtrView y_f16
) {
    if (!ctx || n_rows == 0) return -1;
    @autoreleasepool {
        id<MTLComputePipelineState> st = ctx->pso("lamq_rht2048_f16");
        if (!st) return -3;
        auto bx = ctx->wrap(x_bf16, true);
        auto bs = ctx->wrap(signs_f32, true);
        auto by = ctx->wrap(y_f16, true);
        if (!bx.buf || !bs.buf || !by.buf) return -4;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:st];
        [enc setBuffer:bx.buf offset:bx.offset atIndex:0];
        [enc setBuffer:bs.buf offset:bs.offset atIndex:1];
        [enc setBuffer:by.buf offset:by.offset atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        ctx->clear_dynamic_maps();
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

int lamq_metal_test_top2(
    LamqMetalContext *ctx,
    uint32_t T,
    uint32_t V,
    LamqPtrView logits_f32,
    LamqPtrView out_ids_u32,
    LamqPtrView out_prob_f32
) {
    if (!ctx || T == 0 || V < 2) return -1;
    @autoreleasepool {
        id<MTLComputePipelineState> st = ctx->pso("lamq_top2_prob_f32");
        if (!st) return -3;
        auto bl = ctx->wrap(logits_f32, true);
        auto bi = ctx->wrap(out_ids_u32, true);
        auto bp = ctx->wrap(out_prob_f32, true);
        if (!bl.buf || !bi.buf || !bp.buf) return -4;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:st];
        uint32_t dims[4] = {T, V, 0u, 0u};
        [enc setBuffer:bl.buf offset:bl.offset atIndex:0];
        [enc setBuffer:bi.buf offset:bi.offset atIndex:1];
        [enc setBuffer:bp.buf offset:bp.offset atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        ctx->clear_dynamic_maps();
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -5;
    }
}

} // extern "C"
