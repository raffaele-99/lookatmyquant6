#import "lamq_metal_core.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

static constexpr size_t kApplePageSize = 16384u;
static constexpr size_t kUniformBufBytes = 256u * 1024u;

static inline double lamq_now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

LamqMetalContext::~LamqMetalContext() {
    if (!res_file_requested) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> files = (id<MTLResidencySet>)res_file_obj;
        [(id<MTL4CommandQueue>)queue4_obj removeResidencySet:files];
        [files endResidency];
    }
}

void LamqMetalContext::ensure_resident_file(id<MTLBuffer> buf) {
    if (!buf || !supports_metal4) return;
    const void *key = (__bridge const void *)buf;
    if (res_file_seen.contains(key)) return;
    if (@available(macOS 26.0, *)) {
        if (!res_file_obj) {
            MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 16;
            res_file_obj = [device newResidencySetWithDescriptor:desc error:nullptr];
            if (!res_file_obj) {
                ensure_resident_static(buf);
                return;
            }
        }
        remove_resident_static(buf);
        [(id<MTLResidencySet>)res_file_obj addAllocation:buf];
        res_file_seen.insert(key);
        res_file_dirty = true;
    }
}

void LamqMetalContext::remove_resident_file(id<MTLBuffer> buf) {
    if (!buf || !res_file_seen.erase((__bridge const void *)buf)) return;
    if (@available(macOS 26.0, *)) {
        [(id<MTLResidencySet>)res_file_obj removeAllocation:buf];
        res_file_dirty = true;
    }
}

void LamqMetalContext::flush_file_residency() {
    if (!res_file_dirty) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> files = (id<MTLResidencySet>)res_file_obj;
        [files commit];
        // Later commits update the same request, including shared engine bindings.
        if (!res_file_requested) {
            [(id<MTL4CommandQueue>)queue4_obj addResidencySet:files];
            [files requestResidency];
            res_file_requested = true;
        }
        res_file_dirty = false;
    }
}

void LamqMetalContext::ensure_resident_static(id<MTLBuffer> buf) {
    if (!buf || !supports_metal4 || !res_static_obj) return;
    const void *key = (__bridge const void *)buf;
    if (res_file_seen.contains(key)) return;
    if (res_static_seen.find(key) != res_static_seen.end()) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)res_static_obj;
        [rset addAllocation:buf];
        res_static_seen.insert(key);
        res_static_dirty = true;
    }
}

void LamqMetalContext::remove_resident_static(id<MTLBuffer> buf) {
    if (!buf || !supports_metal4 || !res_static_obj) return;
    const void *key = (__bridge const void *)buf;
    if (res_static_seen.find(key) == res_static_seen.end()) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)res_static_obj;
        [rset removeAllocation:buf];
        res_static_seen.erase(key);
        res_static_dirty = true;
    }
}

void LamqMetalContext::flush_static_residency() {
    if (!supports_metal4 || !res_static_dirty || !res_static_obj) return;
    if (@available(macOS 26.0, *)) {
        [(id<MTLResidencySet>)res_static_obj commit];
        res_static_dirty = false;
    }
}

void LamqMetalContext::ensure_resident_dynamic(id<MTLBuffer> buf) {
    if (!buf || !supports_metal4 || !res_dynamic_obj) return;
    const void *key = (__bridge const void *)buf;
    if (res_file_seen.contains(key)) return;
    if (res_static_seen.find(key) != res_static_seen.end()) return;
    if (res_dynamic_seen.find(key) != res_dynamic_seen.end()) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)res_dynamic_obj;
        [rset addAllocation:buf];
        res_dynamic_seen.insert(key);
        res_dynamic_dirty = true;
    }
}

void LamqMetalContext::remove_resident_dynamic(id<MTLBuffer> buf) {
    if (!buf || !supports_metal4 || !res_dynamic_obj) return;
    const void *key = (__bridge const void *)buf;
    if (res_dynamic_seen.find(key) == res_dynamic_seen.end()) return;
    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)res_dynamic_obj;
        [rset removeAllocation:buf];
        res_dynamic_seen.erase(key);
        res_dynamic_dirty = true;
    }
}

void LamqMetalContext::commit_residency_sets() {
    if (!supports_metal4) return;
    flush_file_residency();
    if (@available(macOS 26.0, *)) {
        if (res_static_dirty && res_static_obj) {
            [(id<MTLResidencySet>)res_static_obj commit];
            res_static_dirty = false;
        }
        if (res_dynamic_dirty && res_dynamic_obj) {
            [(id<MTLResidencySet>)res_dynamic_obj commit];
            res_dynamic_dirty = false;
        }
        if (!residency_attached && queue4_obj) {
            id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)queue4_obj;
            if (res_static_obj) [q4 addResidencySet:(id<MTLResidencySet>)res_static_obj];
            if (res_dynamic_obj) [q4 addResidencySet:(id<MTLResidencySet>)res_dynamic_obj];
            residency_attached = true;
        }
    }
}

void LamqMetalContext::suspend_residency() {
    clear_dynamic_maps();
    if (!supports_metal4) return;
    flush_file_residency();
    if (@available(macOS 26.0, *)) {
        if (queue4_obj && residency_attached) {
            id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)queue4_obj;
            if (res_static_obj) [q4 removeResidencySet:(id<MTLResidencySet>)res_static_obj];
            if (res_dynamic_obj) [q4 removeResidencySet:(id<MTLResidencySet>)res_dynamic_obj];
            residency_attached = false;
        }
        flush_static_residency();
    }
}

LamqBufRef LamqMetalContext::wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic) {
    return wrap(ptr_u64, nbytes, is_dynamic, false);
}

LamqBufRef LamqMetalContext::wrap(uint64_t ptr_u64, uint64_t nbytes, bool is_dynamic, bool is_file_backed) {
    if (ptr_u64 == 0 || nbytes == 0) {
        return {nil, 0, 0};
    }
    // File mappings must outlive the dynamic cache, including during suspension.
    if (is_file_backed) is_dynamic = false;
    const uintptr_t addr = (uintptr_t)ptr_u64;
    const uintptr_t base = addr & ~(kApplePageSize - 1u);
    const size_t off = (size_t)(addr - base);
    const size_t map_len = lamq_align_up(off + (size_t)nbytes, kApplePageSize);
    const uintptr_t end = base + map_len;

    // O(1) lookup: static weights live in mapped_static_cache; dynamic cache buffers live in bounded mapped_dynamic_cache.
    if (!is_dynamic) {
        auto it = mapped_static_cache.find((uint64_t)base);
        if (it != mapped_static_cache.end() && it->second.length >= map_len) {
            if (is_file_backed) ensure_resident_file(it->second.buf);
            return {it->second.buf, (NSUInteger)off, (NSUInteger)nbytes};
        }
        for (const auto &r : mapped_static) {
            if (addr >= r.base && end <= r.base + r.length) {
                if (is_file_backed) ensure_resident_file(r.buf);
                return {r.buf, (NSUInteger)(addr - r.base), (NSUInteger)nbytes};
            }
        }
    } else {
        LamqDynKey dk{(uint64_t)base, (uint64_t)map_len};
        auto it = mapped_dynamic_cache.find(dk);
        if (it != mapped_dynamic_cache.end()) {
            ensure_resident_dynamic(it->second.buf);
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
        if (is_file_backed) ensure_resident_file(buf);
        else ensure_resident_static(buf);
    } else {
        if (mapped_dynamic_cache.size() >= 512u) {
            clear_dynamic_maps();
        }
        mapped_dynamic_cache[LamqDynKey{(uint64_t)base, (uint64_t)map_len}] = entry;
        ensure_resident_dynamic(buf);
    }
    return {buf, (NSUInteger)off, (NSUInteger)nbytes};
}

bool LamqMetalContext::register_dynamic_buffer(LamqPtrView view, id<MTLBuffer> buffer) {
    // Reuse an existing Metal allocation only if it covers the entire page mapping.
    // Slices and unsupported exports keep the ordinary wrap() path.
    if (!buffer || !view.ptr || !view.nbytes || buffer.device != device) return false;
    const uintptr_t base = view.ptr & ~(kApplePageSize - 1u);
    const size_t length = lamq_align_up(view.ptr - base + view.nbytes, kApplePageSize);
    if ((uintptr_t)buffer.contents != base || buffer.length < length) return false;
    const LamqDynKey key{base, length};
    if (mapped_dynamic_cache.contains(key) || mapped_dynamic_cache.size() >= 512u) return false;
    mapped_dynamic_cache.emplace(key, LamqMappedRange{base, length, buffer, true});
    ensure_resident_dynamic(buffer);
    return true;
}

void LamqMetalContext::clear_dynamic_maps() {
    mapped_dynamic_cache.clear();
    if (supports_metal4 && res_dynamic_obj && !res_dynamic_seen.empty()) {
        if (@available(macOS 26.0, *)) {
            id<MTLResidencySet> rdyn = (id<MTLResidencySet>)res_dynamic_obj;
            [rdyn removeAllAllocations];
            [rdyn commit];
            res_dynamic_seen.clear();
            res_dynamic_dirty = false;
        }
    }
}

LamqBufRef LamqMetalContext::wrap_fresh(uint64_t ptr_u64, uint64_t nbytes, bool add_dynamic) {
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
    if (add_dynamic) ensure_resident_dynamic(buf);
    return {buf, (NSUInteger)off, (NSUInteger)nbytes};
}

id<MTLBuffer> LamqMetalContext::ensure_scratch(size_t needed_bytes) {
    const size_t aligned = lamq_align_up(std::max<size_t>(needed_bytes, kApplePageSize), kApplePageSize);
    if (scratch_buf != nil && scratch_cap >= aligned) {
        return scratch_buf;
    }
    if (scratch_buf != nil) {
        remove_resident_static(scratch_buf);
    }
    scratch_buf = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    scratch_cap = scratch_buf ? aligned : 0;
    if (scratch_buf) ensure_resident_static(scratch_buf);
    return scratch_buf;
}

id<MTLBuffer> LamqMetalContext::ensure_sample_scratch(size_t needed_bytes) {
    const size_t aligned = lamq_align_up(std::max<size_t>(needed_bytes, kApplePageSize), kApplePageSize);
    if (sample_scratch_buf != nil && sample_scratch_cap >= aligned) {
        return sample_scratch_buf;
    }
    if (sample_scratch_buf != nil) {
        remove_resident_static(sample_scratch_buf);
    }
    sample_scratch_buf = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    sample_scratch_cap = sample_scratch_buf ? aligned : 0;
    if (sample_scratch_buf) ensure_resident_static(sample_scratch_buf);
    return sample_scratch_buf;
}

uint64_t LamqMetalContext::alloc_uniform(const void *data, size_t nbytes) {
    const size_t sz = lamq_align_up(nbytes, 16u);
    if (uniform_off + sz > uniform_cap) {
        // Grow uniform buffer if an unusually large CB exceeds 256 KiB.
        const size_t new_cap = lamq_align_up(std::max(uniform_cap * 2u, uniform_off + sz + kApplePageSize), kApplePageSize);
        id<MTLBuffer> nb = [device newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
        if (nb) {
            if (uniform_ptr && uniform_off > 0) std::memcpy(nb.contents, uniform_ptr, uniform_off);
            if (uniform_buf != nil) retired_uniform_bufs.push_back(uniform_buf);
            uniform_buf = nb;
            uniform_ptr = (uint8_t *)nb.contents;
            uniform_gpu = nb.gpuAddress;
            uniform_cap = new_cap;
            ensure_resident_static(nb);
        }
    }
    const size_t off = uniform_off;
    std::memcpy(uniform_ptr + off, data, nbytes);
    uniform_off = off + sz;
    return uniform_gpu + off;
}

id<MTLComputePipelineState> LamqMetalContext::pso(const char *name) {
    auto it = psos.find(name);
    return (it != psos.end()) ? it->second : nil;
}

// ============================================================================
// LamqMtl4Pass implementation (true Metal 4 with seamless Metal 3 fallback)
// ============================================================================
bool LamqMtl4Pass::begin(LamqMetalContext *c, bool prefer_mtl4) {
    ctx = c;
    cur_pso = nil;
    cb3 = nil;
    enc3 = nil;
    enc4_obj = nil;
    use_mtl4 = false;
    use_aux_cb = false;
    wait_before_commit_sig = 0;
    if (!c) return false;
    if (prefer_mtl4 && c->supports_metal4 && c->queue4_obj && c->alloc4_obj && c->cb4_obj && c->arg_table4_obj) {
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)c->alloc4_obj;
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)c->cb4_obj;
            id<MTL4ArgumentTable> argt = (id<MTL4ArgumentTable>)c->arg_table4_obj;
            [alloc reset];
            c->reset_uniforms();
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (e) {
                [e setArgumentTable:argt];
                enc4_obj = e;
                use_mtl4 = true;
                return true;
            }
            [cb endCommandBuffer];
        }
    }
    cb3 = [c->queue commandBufferWithUnretainedReferences];
    if (!cb3) return false;
    enc3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    return enc3 != nil;
}

bool LamqMtl4Pass::begin_aux(LamqMetalContext *c, bool prefer_mtl4) {
    ctx = c;
    cur_pso = nil;
    cb3 = nil;
    enc3 = nil;
    enc4_obj = nil;
    use_mtl4 = false;
    use_aux_cb = false;
    wait_before_commit_sig = 0;
    if (!c) return false;
    if (prefer_mtl4 && c->supports_metal4 && c->queue4_obj && c->alloc4_aux_obj && c->cb4_aux_obj && c->arg_table4_obj) {
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)c->alloc4_aux_obj;
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)c->cb4_aux_obj;
            id<MTL4ArgumentTable> argt = (id<MTL4ArgumentTable>)c->arg_table4_obj;
            [alloc reset];
            c->reset_uniforms();
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (e) {
                [e setArgumentTable:argt];
                enc4_obj = e;
                use_mtl4 = true;
                use_aux_cb = true;
                return true;
            }
            [cb endCommandBuffer];
        }
    }
    cb3 = [c->queue commandBufferWithUnretainedReferences];
    if (!cb3) return false;
    enc3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    return enc3 != nil;
}

bool LamqMtl4Pass::begin_chained(LamqMetalContext *c, uint64_t wait_sig, bool prefer_mtl4) {
    ctx = c;
    cur_pso = nil;
    cb3 = nil;
    enc3 = nil;
    enc4_obj = nil;
    use_mtl4 = false;
    use_aux_cb = false;
    wait_before_commit_sig = wait_sig;
    if (!c) return false;
    if (prefer_mtl4 && c->supports_metal4 && c->queue4_obj && c->alloc4_obj && c->cb4_obj && c->arg_table4_obj) {
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)c->alloc4_obj;
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)c->cb4_obj;
            id<MTL4ArgumentTable> argt = (id<MTL4ArgumentTable>)c->arg_table4_obj;
            [alloc reset];
            // Do NOT reset uniform_buf here: the in-flight aux CB0 still reads uniforms [0..off0).
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (e) {
                [e setArgumentTable:argt];
                enc4_obj = e;
                use_mtl4 = true;
                return true;
            }
            [cb endCommandBuffer];
        }
    }
    cb3 = [c->queue commandBufferWithUnretainedReferences];
    if (!cb3) return false;
    enc3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    return enc3 != nil;
}

void LamqMtl4Pass::set_pso(id<MTLComputePipelineState> p) {
    if (!p || p == cur_pso) return;
    cur_pso = p;
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj setComputePipelineState:p];
        }
    } else {
        [enc3 setComputePipelineState:p];
    }
}

void LamqMtl4Pass::set_buf(NSUInteger idx, id<MTLBuffer> buf, NSUInteger offset) {
    if (!buf) return;
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ArgumentTable>)ctx->arg_table4_obj setAddress:(buf.gpuAddress + offset) atIndex:idx];
        }
    } else {
        [enc3 setBuffer:buf offset:offset atIndex:idx];
    }
}

void LamqMtl4Pass::set_bytes(NSUInteger idx, const void *data, size_t nbytes) {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            uint64_t addr = ctx->alloc_uniform(data, nbytes);
            [(id<MTL4ArgumentTable>)ctx->arg_table4_obj setAddress:addr atIndex:idx];
        }
    } else {
        [enc3 setBytes:data length:nbytes atIndex:idx];
    }
}

void LamqMtl4Pass::dispatch_tgs(MTLSize grid, MTLSize tg) {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    } else {
        [enc3 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

void LamqMtl4Pass::dispatch_indirect(id<MTLBuffer> indirect_buf, NSUInteger offset, MTLSize tg) {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj
                dispatchThreadgroupsWithIndirectBuffer:(indirect_buf.gpuAddress + offset)
                                 threadsPerThreadgroup:tg];
        }
    } else {
        [enc3 dispatchThreadgroupsWithIndirectBuffer:indirect_buf
                                indirectBufferOffset:offset
                               threadsPerThreadgroup:tg];
    }
}

void LamqMtl4Pass::fill_zero(id<MTLBuffer> buf, NSUInteger offset, NSUInteger length) {
    if (!buf || length == 0) return;
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj fillBuffer:buf range:NSMakeRange(offset, length) value:0];
        }
    } else {
        // Fallback for Metal 3: break compute encoder into blit encoder and reopen concurrent compute encoder.
        [enc3 endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb3 blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(offset, length) value:0];
        [blit endEncoding];
        enc3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        cur_pso = nil;
    }
}

void LamqMtl4Pass::copy_buf(id<MTLBuffer> src, NSUInteger src_off, id<MTLBuffer> dst, NSUInteger dst_off, NSUInteger length) {
    if (!src || !dst || length == 0) return;
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj
                copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:length];
        }
    } else {
        [enc3 endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb3 blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:length];
        [blit endEncoding];
        enc3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        cur_pso = nil;
    }
}

void LamqMtl4Pass::barrier() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj
                barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
    } else {
        [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void LamqMtl4Pass::barrier_blit_to_dispatch() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj
                barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
    }
    // Metal 3 already split encoders for blit -> compute.
}

void LamqMtl4Pass::barrier_dispatch_to_blit() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            [(id<MTL4ComputeCommandEncoder>)enc4_obj
                barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageBlit
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
    }
}

int LamqMtl4Pass::commit_async() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            ctx->commit_residency_sets();
            [(id<MTL4ComputeCommandEncoder>)enc4_obj endEncoding];
            id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)(use_aux_cb ? ctx->cb4_aux_obj : ctx->cb4_obj);
            [cb endCommandBuffer];
            id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)ctx->queue4_obj;
            if (wait_before_commit_sig != 0) {
                [q waitForEvent:ctx->sync_event value:wait_before_commit_sig];
                wait_before_commit_sig = 0;
            }
            id<MTL4CommandBuffer> cbs[1] = {cb};
            async_t0 = lamq_now_ms();
            [q commit:cbs count:1];
            async_sig = ++ctx->sync_val;
            [q signalEvent:ctx->sync_event value:async_sig];
            enc4_obj = nil;
            return 0;
        }
    }
    [enc3 endEncoding];
    [cb3 commit];
    enc3 = nil;
    wait_before_commit_sig = 0;
    return 0;
}

int LamqMtl4Pass::wait() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            BOOL ok = [ctx->sync_event waitUntilSignaledValue:async_sig timeoutMS:60000];
            ctx->last_gpu_ms = lamq_now_ms() - async_t0;
            async_sig = 0;
            return ok ? 0 : -5;
        }
    }
    [cb3 waitUntilCompleted];
    ctx->last_gpu_ms = ([cb3 GPUEndTime] - [cb3 GPUStartTime]) * 1000.0;
    const BOOL ok = ([cb3 status] == MTLCommandBufferStatusCompleted);
    cb3 = nil;
    return ok ? 0 : -5;
}

int LamqMtl4Pass::commit_and_wait() {
    int rc = commit_async();
    if (rc != 0) return rc;
    return wait();
}

void LamqMtl4Pass::discard() {
    if (use_mtl4) {
        if (@available(macOS 26.0, *)) {
            if (enc4_obj) {
                [(id<MTL4ComputeCommandEncoder>)enc4_obj endEncoding];
                enc4_obj = nil;
                id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)(use_aux_cb ? ctx->cb4_aux_obj : ctx->cb4_obj);
                [cb endCommandBuffer];
            }
            if (wait_before_commit_sig != 0) {
                [ctx->sync_event waitUntilSignaledValue:wait_before_commit_sig timeoutMS:60000];
                wait_before_commit_sig = 0;
            }
        }
        return;
    }
    if (enc3) {
        [enc3 endEncoding];
        enc3 = nil;
    }
    cb3 = nil;
    wait_before_commit_sig = 0;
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

// ============================================================================
// Internal GPU sampling helper shared by C-ABI & target/drafter engines
// ============================================================================
namespace {

struct LamqRadixStateHost {
    uint32_t prefix;
    uint32_t shift;
    uint32_t cnt_above;
    float    mass_above;
    uint32_t mode;
    uint32_t k_target;
    float    p_target;
    uint32_t tau_k_ord;
    uint32_t tau_k_ties;
    float    z_denom;
    uint32_t tau_p_ord;
    uint32_t tau_p_ties;
};

struct SampleScratchLayout {
    size_t part_max_off;
    size_t row_max_off;
    size_t chunk_sum_off;
    size_t chunk_cmass_off;
    size_t chunk_ties_off;
    size_t cand_cnt_off;
    size_t cand_ids_off;
    size_t cand_z_off;
    size_t u_sample_off;
    size_t eval_tok_off;
    size_t forbid_tok_off;
    size_t out_tok_off;
    size_t out_prob_off;
    size_t out_eval_p_off;
    size_t row_tau_off;
    size_t row_zkept_off;
    size_t need_radix_off;
    size_t out_q_cnt_off;
    size_t out_q_ids_off;
    size_t out_q_probs_off;
    size_t rstate_off;
    size_t hist_cnt_off;
    size_t hist_mass_off;
    size_t q_dense_off;
    size_t res_sum_off;
    size_t total_bytes;
};

static SampleScratchLayout compute_sample_layout(uint32_t T, uint32_t V, uint32_t n_parts) {
    SampleScratchLayout L{};
    size_t o = 0;
    auto alloc = [&](size_t bytes) -> size_t {
        size_t r = o;
        o = lamq_align_up(o + bytes, 256u);
        return r;
    };
    const size_t Tsz = std::max<size_t>(T, 8u);
    L.part_max_off    = alloc(Tsz * n_parts * 4u);
    L.row_max_off     = alloc(Tsz * 4u);
    L.chunk_sum_off   = alloc(Tsz * n_parts * 4u);
    L.chunk_cmass_off = alloc(Tsz * n_parts * 4u);
    L.chunk_ties_off  = alloc(Tsz * n_parts * 4u);
    L.cand_cnt_off    = alloc(Tsz * 4u);
    L.cand_ids_off    = alloc(Tsz * 1024u * 4u);
    L.cand_z_off      = alloc(Tsz * 1024u * 4u);
    L.u_sample_off    = alloc(Tsz * 4u);
    L.eval_tok_off    = alloc(Tsz * 4u);
    L.forbid_tok_off  = alloc(Tsz * 4u);
    L.out_tok_off     = alloc(Tsz * 4u);
    L.out_prob_off    = alloc(Tsz * 4u);
    L.out_eval_p_off  = alloc(Tsz * 4u);
    L.row_tau_off     = alloc(Tsz * 4u);
    L.row_zkept_off   = alloc(Tsz * 4u);
    L.need_radix_off  = alloc(Tsz * 4u);
    L.out_q_cnt_off   = alloc(Tsz * 4u);
    L.out_q_ids_off   = alloc(Tsz * 1024u * 4u);
    L.out_q_probs_off = alloc(Tsz * 1024u * 4u);
    L.rstate_off      = alloc(Tsz * sizeof(LamqRadixStateHost));
    L.hist_cnt_off    = alloc(Tsz * 256u * 4u);
    L.hist_mass_off   = alloc(Tsz * 256u * 4u);
    L.q_dense_off     = alloc(std::max<size_t>(V, 262144u) * 4u);
    L.res_sum_off     = alloc(256u);
    L.total_bytes     = o;
    return L;
}

static int run_gpu_sample_internal(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg_in,
    LamqBufRef b_logits,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    const uint32_t *forbid_tok,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs,
    float *out_row_max,
    float *out_row_tau,
    float *out_row_zkept
) {
    if (!ctx || !cfg_in || !b_logits.buf || cfg_in->T == 0 || cfg_in->T > 8 || cfg_in->V == 0) return -1;
    ctx->ensure_resident_static(b_logits.buf);
    LamqSampleCfg cfg = *cfg_in;
    if (cfg.n_parts == 0 || cfg.n_parts > 64u) cfg.n_parts = 64u;
    if (eval_tok && out_eval_prob) cfg.flags |= 8u;
    else cfg.flags &= ~8u;
    if (forbid_tok && (cfg.flags & 2u)) cfg.flags |= 2u;
    else cfg.flags &= ~2u;
    if (out_q_cnt && out_q_ids && out_q_probs && (cfg.flags & 4u)) cfg.flags |= 4u;
    else cfg.flags &= ~4u;

    const SampleScratchLayout L = compute_sample_layout(cfg.T, cfg.V, cfg.n_parts);
    id<MTLBuffer> sc = ctx->ensure_sample_scratch(L.total_bytes);
    if (!sc) return -4;
    uint8_t *sc_ptr = (uint8_t *)sc.contents;

    // Greedy fast path (temp <= 0): 2-pass multi-TG argmax (~10 us on 262K vocab)!
    if (cfg.temp <= 0.0f && (cfg.flags & 2u) == 0u) {
        id<MTLComputePipelineState> p1 = ctx->pso("lamq_argmax_part_f32");
        id<MTLComputePipelineState> p2 = ctx->pso("lamq_argmax_reduce_f32");
        if (!p1 || !p2) return -3;
        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        uint32_t dims[4] = {cfg.T, cfg.V, cfg.n_parts, 0u};
        pass.set_pso(p1);
        pass.set_buf(0, b_logits);
        pass.set_buf(1, sc, L.cand_ids_off);
        pass.set_buf(2, sc, L.part_max_off);
        pass.set_bytes(3, dims, sizeof(dims));
        pass.dispatch_tgs(MTLSizeMake(cfg.n_parts, cfg.T, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();
        pass.set_pso(p2);
        pass.set_buf(0, sc, L.cand_ids_off);
        pass.set_buf(1, sc, L.part_max_off);
        pass.set_buf(2, sc, L.out_tok_off);
        pass.set_buf(3, sc, L.row_max_off);
        pass.set_bytes(4, dims, sizeof(dims));
        pass.dispatch_tgs(MTLSizeMake(cfg.T, 1, 1), MTLSizeMake(64, 1, 1));
        int rc = pass.commit_and_wait();
        if (rc != 0) return rc;
        const uint32_t *got_tok = (const uint32_t *)(sc_ptr + L.out_tok_off);
        const float *got_max = (const float *)(sc_ptr + L.row_max_off);
        for (uint32_t t = 0; t < cfg.T; ++t) {
            if (out_tok) out_tok[t] = got_tok[t];
            if (out_prob) out_prob[t] = 1.0f;
            if (out_eval_prob && eval_tok) out_eval_prob[t] = (eval_tok[t] == got_tok[t]) ? 1.0f : 0.0f;
            if (out_row_max) out_row_max[t] = got_max[t];
            if (out_row_tau) out_row_tau[t] = got_max[t];
            if (out_row_zkept) out_row_zkept[t] = 1.0f;
            if (cfg.flags & 4u) {
                out_q_cnt[t] = 1u;
                out_q_ids[t * 1024u] = got_tok[t];
                out_q_probs[t * 1024u] = 1.0f;
            }
        }
        return 0;
    }

    // Prepare host inputs in shared scratch buffer
    float *u_dst = (float *)(sc_ptr + L.u_sample_off);
    uint32_t *ev_dst = (uint32_t *)(sc_ptr + L.eval_tok_off);
    uint32_t *fb_dst = (uint32_t *)(sc_ptr + L.forbid_tok_off);
    for (uint32_t t = 0; t < cfg.T; ++t) {
        u_dst[t] = u_sample ? u_sample[t] : 0.5f;
        ev_dst[t] = eval_tok ? eval_tok[t] : 0u;
        fb_dst[t] = forbid_tok ? forbid_tok[t] : 0xFFFFFFFFu;
    }

    id<MTLComputePipelineState> p_max1 = ctx->pso("lamq_sample_max_part_f32");
    id<MTLComputePipelineState> p_max2 = ctx->pso("lamq_sample_max_reduce_f32");
    id<MTLComputePipelineState> p_col  = ctx->pso("lamq_sample_collect_part_f32");
    id<MTLComputePipelineState> p_draw = ctx->pso("lamq_sample_fast_draw_f32");
    if (!p_max1 || !p_max2 || !p_col || !p_draw) return -3;

    LamqMtl4Pass pass;
    if (!pass.begin(ctx)) return -5;
    // Pass 1: chunk max
    pass.set_pso(p_max1);
    pass.set_buf(0, b_logits);
    pass.set_buf(1, sc, L.forbid_tok_off);
    pass.set_buf(2, sc, L.part_max_off);
    pass.set_bytes(3, &cfg, sizeof(cfg));
    pass.dispatch_tgs(MTLSizeMake(cfg.n_parts, cfg.T, 1), MTLSizeMake(256, 1, 1));
    pass.barrier();

    // Pass 1B: reduce max & zero counters
    pass.set_pso(p_max2);
    pass.set_buf(0, sc, L.part_max_off);
    pass.set_buf(1, sc, L.row_max_off);
    pass.set_buf(2, sc, L.cand_cnt_off);
    pass.set_buf(3, sc, L.need_radix_off);
    pass.set_bytes(4, &cfg, sizeof(cfg));
    pass.dispatch_tgs(MTLSizeMake(cfg.T, 1, 1), MTLSizeMake(64, 1, 1));
    pass.barrier();

    // Pass 2: chunk sums & fast candidate collect
    pass.set_pso(p_col);
    pass.set_buf(0, b_logits);
    pass.set_buf(1, sc, L.forbid_tok_off);
    pass.set_buf(2, sc, L.row_max_off);
    pass.set_buf(3, sc, L.chunk_sum_off);
    pass.set_buf(4, sc, L.chunk_cmass_off);
    pass.set_buf(5, sc, L.cand_cnt_off);
    pass.set_buf(6, sc, L.cand_ids_off);
    pass.set_buf(7, sc, L.cand_z_off);
    pass.set_bytes(8, &cfg, sizeof(cfg));
    pass.dispatch_tgs(MTLSizeMake(cfg.n_parts, cfg.T, 1), MTLSizeMake(256, 1, 1));
    pass.barrier();

    // Pass 3: exact fast draw (handles direct min_p/temp + <=1024 bitonic top_k/top_p!)
    pass.set_pso(p_draw);
    pass.set_buf(0, b_logits);
    pass.set_buf(1, sc, L.forbid_tok_off);
    pass.set_buf(2, sc, L.row_max_off);
    pass.set_buf(3, sc, L.chunk_sum_off);
    pass.set_buf(4, sc, L.chunk_cmass_off);
    pass.set_buf(5, sc, L.cand_cnt_off);
    pass.set_buf(6, sc, L.cand_ids_off);
    pass.set_buf(7, sc, L.cand_z_off);
    pass.set_buf(8, sc, L.u_sample_off);
    pass.set_buf(9, sc, L.eval_tok_off);
    pass.set_buf(10, sc, L.out_tok_off);
    pass.set_buf(11, sc, L.out_prob_off);
    pass.set_buf(12, sc, L.out_eval_p_off);
    pass.set_buf(13, sc, L.row_tau_off);
    pass.set_buf(14, sc, L.row_zkept_off);
    pass.set_buf(15, sc, L.need_radix_off);
    pass.set_buf(16, sc, L.out_q_cnt_off);
    pass.set_buf(17, sc, L.out_q_ids_off);
    pass.set_buf(18, sc, L.out_q_probs_off);
    pass.set_bytes(19, &cfg, sizeof(cfg));
    pass.dispatch_tgs(MTLSizeMake(cfg.T, 1, 1), MTLSizeMake(256, 1, 1));

    int rc = pass.commit_and_wait();
    if (rc != 0) return rc;

    // Rare exact radix fallback (flat distribution / top_k > 1024): check need_radix[0..T-1]
    const uint32_t *need_r = (const uint32_t *)(sc_ptr + L.need_radix_off);
    bool any_radix = false;
    for (uint32_t t = 0; t < cfg.T; ++t) {
        if (need_r[t] != 0u) any_radix = true;
    }
    if (any_radix) {
        auto *rstates = (LamqRadixStateHost *)(sc_ptr + L.rstate_off);
        const float *z_unfilt = (const float *)(sc_ptr + L.row_zkept_off);
        const bool do_tk = (cfg.top_k > 0u && cfg.top_k < cfg.V);
        const bool do_tp = (cfg.top_p < 1.0f);
        for (uint32_t t = 0; t < cfg.T; ++t) {
            LamqRadixStateHost st{};
            st.prefix = 0u;
            st.shift = 24u;
            st.cnt_above = 0u;
            st.mass_above = 0.0f;
            st.mode = do_tk ? 0u : 1u;
            st.k_target = cfg.top_k;
            st.z_denom = z_unfilt[t];
            st.p_target = cfg.top_p * st.z_denom;
            st.tau_k_ord = 0u;
            st.tau_k_ties = 0u;
            st.tau_p_ord = 0u;
            st.tau_p_ties = 0u;
            rstates[t] = st;
        }
        id<MTLComputePipelineState> p_rz = ctx->pso("lamq_radix_zero_hist");
        id<MTLComputePipelineState> p_rh = ctx->pso("lamq_radix_hist_pass");
        id<MTLComputePipelineState> p_rs = ctx->pso("lamq_radix_step");
        id<MTLComputePipelineState> p_rp = ctx->pso("lamq_radix_sum_part_f32");
        id<MTLComputePipelineState> p_rd = ctx->pso("lamq_radix_draw_f32");
        if (!p_rz || !p_rh || !p_rs || !p_rp || !p_rd) return -3;

        const uint32_t n_passes = (do_tk && do_tp) ? 8u : 4u;
        const uint32_t hist_tot = cfg.T * 256u;
        LamqMtl4Pass rpass;
        if (!rpass.begin(ctx)) return -5;
        for (uint32_t it = 0; it < n_passes; ++it) {
            rpass.set_pso(p_rz);
            rpass.set_buf(0, sc, L.hist_cnt_off);
            rpass.set_buf(1, sc, L.hist_mass_off);
            rpass.set_bytes(2, &hist_tot, sizeof(hist_tot));
            rpass.dispatch_tgs(MTLSizeMake((hist_tot + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            rpass.barrier();

            rpass.set_pso(p_rh);
            rpass.set_buf(0, b_logits);
            rpass.set_buf(1, sc, L.forbid_tok_off);
            rpass.set_buf(2, sc, L.row_max_off);
            rpass.set_buf(3, sc, L.need_radix_off);
            rpass.set_buf(4, sc, L.rstate_off);
            rpass.set_buf(5, sc, L.hist_cnt_off);
            rpass.set_buf(6, sc, L.hist_mass_off);
            rpass.set_bytes(7, &cfg, sizeof(cfg));
            rpass.dispatch_tgs(MTLSizeMake(cfg.n_parts, cfg.T, 1), MTLSizeMake(256, 1, 1));
            rpass.barrier();

            rpass.set_pso(p_rs);
            rpass.set_buf(0, sc, L.need_radix_off);
            rpass.set_buf(1, sc, L.hist_cnt_off);
            rpass.set_buf(2, sc, L.hist_mass_off);
            rpass.set_buf(3, sc, L.rstate_off);
            rpass.set_bytes(4, &cfg, sizeof(cfg));
            rpass.dispatch_tgs(MTLSizeMake(cfg.T, 1, 1), MTLSizeMake(1, 1, 1));
            rpass.barrier();
        }
        rpass.set_pso(p_rp);
        rpass.set_buf(0, b_logits);
        rpass.set_buf(1, sc, L.forbid_tok_off);
        rpass.set_buf(2, sc, L.row_max_off);
        rpass.set_buf(3, sc, L.need_radix_off);
        rpass.set_buf(4, sc, L.rstate_off);
        rpass.set_buf(5, sc, L.chunk_sum_off);
        rpass.set_buf(6, sc, L.chunk_ties_off);
        rpass.set_bytes(7, &cfg, sizeof(cfg));
        rpass.dispatch_tgs(MTLSizeMake(cfg.n_parts, cfg.T, 1), MTLSizeMake(256, 1, 1));
        rpass.barrier();

        rpass.set_pso(p_rd);
        rpass.set_buf(0, b_logits);
        rpass.set_buf(1, sc, L.forbid_tok_off);
        rpass.set_buf(2, sc, L.row_max_off);
        rpass.set_buf(3, sc, L.need_radix_off);
        rpass.set_buf(4, sc, L.rstate_off);
        rpass.set_buf(5, sc, L.chunk_sum_off);
        rpass.set_buf(6, sc, L.chunk_ties_off);
        rpass.set_buf(7, sc, L.u_sample_off);
        rpass.set_buf(8, sc, L.eval_tok_off);
        rpass.set_buf(9, sc, L.out_tok_off);
        rpass.set_buf(10, sc, L.out_prob_off);
        rpass.set_buf(11, sc, L.out_eval_p_off);
        rpass.set_buf(12, sc, L.row_tau_off);
        rpass.set_buf(13, sc, L.row_zkept_off);
        rpass.set_bytes(14, &cfg, sizeof(cfg));
        rpass.dispatch_tgs(MTLSizeMake(cfg.T, 1, 1), MTLSizeMake(256, 1, 1));

        rc = rpass.commit_and_wait();
        if (rc != 0) return rc;
        if (cfg.flags & 4u) {
            for (uint32_t t = 0; t < cfg.T; ++t) {
                if (need_r[t] != 0u) ((uint32_t *)(sc_ptr + L.out_q_cnt_off))[t] = 0xFFFFFFFFu;
            }
        }
    }

    if (out_tok) std::memcpy(out_tok, sc_ptr + L.out_tok_off, cfg.T * sizeof(uint32_t));
    if (out_prob) std::memcpy(out_prob, sc_ptr + L.out_prob_off, cfg.T * sizeof(float));
    if (out_eval_prob && eval_tok) std::memcpy(out_eval_prob, sc_ptr + L.out_eval_p_off, cfg.T * sizeof(float));
    if (out_row_max) std::memcpy(out_row_max, sc_ptr + L.row_max_off, cfg.T * sizeof(float));
    if (out_row_tau) std::memcpy(out_row_tau, sc_ptr + L.row_tau_off, cfg.T * sizeof(float));
    if (out_row_zkept) std::memcpy(out_row_zkept, sc_ptr + L.row_zkept_off, cfg.T * sizeof(float));
    if (cfg.flags & 4u) {
        const uint32_t *qcnt = (const uint32_t *)(sc_ptr + L.out_q_cnt_off);
        std::memcpy(out_q_cnt, qcnt, cfg.T * sizeof(uint32_t));
        for (uint32_t t = 0; t < cfg.T; ++t) {
            if (qcnt[t] <= 1024u) {
                std::memcpy(out_q_ids + t * 1024u, sc_ptr + L.out_q_ids_off + t * 1024u * 4u, qcnt[t] * 4u);
                std::memcpy(out_q_probs + t * 1024u, sc_ptr + L.out_q_probs_off + t * 1024u * 4u, qcnt[t] * 4u);
            }
        }
    }
    return 0;
}

} // anonymous namespace

int lamq_metal_sample_buf_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,
    LamqBufRef logits_f32,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    const uint32_t *forbid_tok,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
) {
    if (!ctx || !cfg || !logits_f32.buf) return -1;
    @autoreleasepool {
        return run_gpu_sample_internal(
            ctx, cfg, logits_f32, u_sample, out_tok, out_prob,
            eval_tok, out_eval_prob, forbid_tok,
            out_q_cnt, out_q_ids, out_q_probs,
            nullptr, nullptr, nullptr
        );
    }
}

int lamq_metal_verify_buf_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg_in,
    LamqBufRef target_logits_f32,
    uint32_t K,
    const uint32_t *proposals,
    const float *draft_q_sel,
    uint32_t draft_mode,
    const uint32_t *draft_q_cnt,
    uint32_t draft_q_stride,
    LamqPtrView draft_q_ids_u32,
    LamqPtrView draft_q_probs_f32,
    const float *u_accept,
    float u_final,
    uint32_t *out_matches,
    uint32_t *out_final_tok
) {
    if (!ctx || !cfg_in || !target_logits_f32.buf || !out_matches || !out_final_tok) return -1;
    if (K > 7u || cfg_in->T != K + 1u || cfg_in->V == 0u) return -2;
    @autoreleasepool {
        ctx->ensure_resident_static(target_logits_f32.buf);
        LamqSampleCfg cfg = *cfg_in;
        cfg.flags &= ~6u;
        float u_rows[8];
        uint32_t eval_rows[8];
        for (uint32_t t = 0; t < K; ++t) {
            u_rows[t] = u_final;
            eval_rows[t] = proposals ? proposals[t] : 0u;
        }
        u_rows[K] = u_final;
        eval_rows[K] = 0u;

        uint32_t sampled_tok[8] = {0};
        float sampled_prob[8] = {0};
        float p_prop[8] = {0};
        float row_max[8] = {0};
        float row_tau[8] = {0};
        float row_zkept[8] = {0};

        int rc = run_gpu_sample_internal(
            ctx, &cfg, target_logits_f32, u_rows, sampled_tok, sampled_prob,
            (K > 0u) ? eval_rows : nullptr,
            (K > 0u) ? p_prop : nullptr,
            nullptr, nullptr, nullptr, nullptr,
            row_max, row_tau, row_zkept
        );
        if (rc != 0) return rc;

        if (K == 0u) {
            *out_matches = 0u;
            *out_final_tok = sampled_tok[0];
            return 0;
        }

        uint32_t matches = K;
        for (uint32_t j = 0; j < K; ++j) {
            const float p = p_prop[j];
            const float q = (draft_mode == 0u) ? 1.0f : (draft_q_sel ? draft_q_sel[j] : 0.0f);
            const float u = u_accept ? u_accept[j] : 0.5f;
            const bool acc = (q > 0.0f) && ((p >= q) || (u * q < p));
            if (!acc) {
                matches = j;
                break;
            }
        }
        *out_matches = matches;

        if (matches == K || cfg.temp <= 0.0f) {
            *out_final_tok = sampled_tok[matches];
            return 0;
        }

        const uint32_t m = matches;
        const size_t row_byte_off = (size_t)m * (size_t)cfg.V * sizeof(float);
        LamqBufRef b_row{
            target_logits_f32.buf,
            (NSUInteger)(target_logits_f32.offset + row_byte_off),
            (NSUInteger)((size_t)cfg.V * sizeof(float))
        };

        const uint32_t n_parts = (cfg.n_parts > 0u && cfg.n_parts <= 64u) ? cfg.n_parts : 64u;
        const SampleScratchLayout L = compute_sample_layout(cfg.T, cfg.V, n_parts);
        id<MTLBuffer> sc = ctx->ensure_sample_scratch(L.total_bytes);
        id<MTLComputePipelineState> p_sc = ctx->pso("lamq_scatter_q_f32");
        id<MTLComputePipelineState> p_rp = ctx->pso("lamq_residual_sum_part_f32");
        id<MTLComputePipelineState> p_rd = ctx->pso("lamq_residual_draw_f32");
        if (!sc || !p_sc || !p_rp || !p_rd) return -3;

        if (draft_mode == 0u) {
            if (p_prop[m] >= 1.0f - 1e-7f) {
                *out_final_tok = sampled_tok[m];
                return 0;
            }
            LamqMtl4Pass pass;
            if (!pass.begin(ctx)) return -5;
            pass.fill_zero(sc, L.q_dense_off, (size_t)cfg.V * sizeof(float));
            pass.barrier_blit_to_dispatch();
            uint32_t one_id = proposals[m];
            float one_p = 1.0f;
            uint32_t scfg[4] = {1u, cfg.V, 0u, 0u};
            pass.set_pso(p_sc);
            pass.set_bytes(0, &one_id, sizeof(one_id));
            pass.set_bytes(1, &one_p, sizeof(one_p));
            pass.set_buf(2, sc, L.q_dense_off);
            pass.set_bytes(3, scfg, sizeof(scfg));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
            pass.barrier();

            float fcfg[4] = {row_max[m], 1.0f / cfg.temp, row_tau[m], 1.0f / std::max(row_zkept[m], 1e-30f)};
            float fcfg2[4] = {u_final, 0.0f, 0.0f, 0.0f};
            uint32_t ucfg[4] = {cfg.V, n_parts, sampled_tok[m], 0u};
            pass.set_pso(p_rp);
            pass.set_buf(0, b_row);
            pass.set_buf(1, sc, L.q_dense_off);
            pass.set_buf(2, sc, L.chunk_sum_off);
            pass.set_bytes(3, fcfg, sizeof(fcfg));
            pass.set_bytes(4, ucfg, sizeof(ucfg));
            pass.dispatch_tgs(MTLSizeMake(n_parts, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();

            pass.set_pso(p_rd);
            pass.set_buf(0, b_row);
            pass.set_buf(1, sc, L.q_dense_off);
            pass.set_buf(2, sc, L.chunk_sum_off);
            pass.set_buf(3, sc, L.out_tok_off);
            pass.set_buf(4, sc, L.res_sum_off);
            pass.set_bytes(5, fcfg, sizeof(fcfg));
            pass.set_bytes(6, fcfg2, sizeof(fcfg2));
            pass.set_bytes(7, ucfg, sizeof(ucfg));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            rc = pass.commit_and_wait();
            if (rc == 0) {
                *out_final_tok = *(const uint32_t *)((const uint8_t *)sc.contents + L.out_tok_off);
            }
            return rc;
        }

        const uint32_t q_cnt = draft_q_cnt ? draft_q_cnt[m] : 0u;
        const size_t q_row_off = (size_t)m * (size_t)draft_q_stride * sizeof(uint32_t);
        uint8_t *sc_ptr = (uint8_t *)sc.contents;
        bool cpu_scattered = false;
        if (q_cnt > 0u) {
            if (!draft_q_ids_u32.ptr || !draft_q_probs_f32.ptr) return -4;
            const uint8_t *ids_src = (const uint8_t *)(uintptr_t)draft_q_ids_u32.ptr + q_row_off;
            const uint8_t *prs_src = (const uint8_t *)(uintptr_t)draft_q_probs_f32.ptr + q_row_off;
            if (q_cnt <= 8192u) {
                std::memcpy(sc_ptr + L.out_q_ids_off, ids_src, (size_t)q_cnt * sizeof(uint32_t));
                std::memcpy(sc_ptr + L.out_q_probs_off, prs_src, (size_t)q_cnt * sizeof(float));
            } else {
                float *qd = (float *)(sc_ptr + L.q_dense_off);
                std::memset(qd, 0, (size_t)cfg.V * sizeof(float));
                const uint32_t *qids = (const uint32_t *)ids_src;
                const float *qprs = (const float *)prs_src;
                for (uint32_t qi = 0; qi < q_cnt; ++qi) {
                    uint32_t id = qids[qi];
                    if (id < cfg.V) qd[id] = qprs[qi];
                }
                cpu_scattered = true;
            }
        }

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        if (!cpu_scattered) {
            pass.fill_zero(sc, L.q_dense_off, (size_t)cfg.V * sizeof(float));
            pass.barrier_blit_to_dispatch();

            if (q_cnt > 0u) {
                uint32_t scfg[4] = {q_cnt, cfg.V, 0u, 0u};
                pass.set_pso(p_sc);
                pass.set_buf(0, sc, L.out_q_ids_off);
                pass.set_buf(1, sc, L.out_q_probs_off);
                pass.set_buf(2, sc, L.q_dense_off);
                pass.set_bytes(3, scfg, sizeof(scfg));
                pass.dispatch_tgs(MTLSizeMake((q_cnt + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }
        }

        float fcfg[4] = {row_max[m], 1.0f / cfg.temp, row_tau[m], 1.0f / std::max(row_zkept[m], 1e-30f)};
        float fcfg2[4] = {u_final, 0.0f, 0.0f, 0.0f};
        uint32_t ucfg[4] = {cfg.V, n_parts, sampled_tok[m], 0u};
        pass.set_pso(p_rp);
        pass.set_buf(0, b_row);
        pass.set_buf(1, sc, L.q_dense_off);
        pass.set_buf(2, sc, L.chunk_sum_off);
        pass.set_bytes(3, fcfg, sizeof(fcfg));
        pass.set_bytes(4, ucfg, sizeof(ucfg));
        pass.dispatch_tgs(MTLSizeMake(n_parts, 1, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();

        pass.set_pso(p_rd);
        pass.set_buf(0, b_row);
        pass.set_buf(1, sc, L.q_dense_off);
        pass.set_buf(2, sc, L.chunk_sum_off);
        pass.set_buf(3, sc, L.out_tok_off);
        pass.set_buf(4, sc, L.res_sum_off);
        pass.set_bytes(5, fcfg, sizeof(fcfg));
        pass.set_bytes(6, fcfg2, sizeof(fcfg2));
        pass.set_bytes(7, ucfg, sizeof(ucfg));
        pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

        rc = pass.commit_and_wait();
        if (rc == 0) {
            *out_final_tok = *(const uint32_t *)((const uint8_t *)sc.contents + L.out_tok_off);
        }
        return rc;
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
            if (ctx->supports_metal4) {
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                id<MTL4CommandAllocator> a4 = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
                id<MTL4CommandAllocator> a4_aux = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cb4_aux = [dev newCommandBuffer];
                MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = 31;
                NSError *m4err = nil;
                id<MTL4ArgumentTable> argt = [dev newArgumentTableWithDescriptor:atd error:&m4err];
                MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                rsd.initialCapacity = 512;
                id<MTLResidencySet> rstat = [dev newResidencySetWithDescriptor:rsd error:&m4err];
                MTLResidencySetDescriptor *drsd = [MTLResidencySetDescriptor new];
                drsd.initialCapacity = 256;
                id<MTLResidencySet> rdyn = [dev newResidencySetWithDescriptor:drsd error:&m4err];
                id<MTLSharedEvent> sev = [dev newSharedEvent];
                id<MTLBuffer> ubuf = [dev newBufferWithLength:kUniformBufBytes options:MTLResourceStorageModeShared];
                if (q4 && a4 && cb4 && a4_aux && cb4_aux && argt && rstat && rdyn && sev && ubuf) {
                    ctx->queue4_obj = q4;
                    ctx->alloc4_obj = a4;
                    ctx->cb4_obj = cb4;
                    ctx->alloc4_aux_obj = a4_aux;
                    ctx->cb4_aux_obj = cb4_aux;
                    ctx->arg_table4_obj = argt;
                    ctx->res_static_obj = rstat;
                    ctx->res_dynamic_obj = rdyn;
                    ctx->sync_event = sev;
                    ctx->sync_val = 0;
                    ctx->uniform_buf = ubuf;
                    ctx->uniform_ptr = (uint8_t *)ubuf.contents;
                    ctx->uniform_gpu = ubuf.gpuAddress;
                    ctx->uniform_cap = kUniformBufBytes;
                    ctx->uniform_off = 0;
                    [rstat addAllocation:ubuf];
                    [rstat commit];
                    [rdyn commit];
                    ctx->res_static_seen.insert((__bridge const void *)ubuf);
                    [q4 addResidencySet:rstat];
                    [q4 addResidencySet:rdyn];
                    ctx->residency_attached = true;
                } else {
                    ctx->supports_metal4 = false;
                }
            }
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
        ctx->suspend_residency();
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

int lamq_metal_supports_metal4(const LamqMetalContext *ctx) {
    return (ctx && ctx->supports_metal4 && ctx->queue4_obj != nil) ? 1 : 0;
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

int lamq_metal_sample_logits_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg,
    LamqPtrView logits_f32,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    const uint32_t *forbid_tok,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
) {
    if (!ctx || !cfg) return -1;
    @autoreleasepool {
        auto bl = ctx->wrap(logits_f32, true);
        if (!bl.buf) return -4;
        int rc = run_gpu_sample_internal(
            ctx, cfg, bl, u_sample, out_tok, out_prob,
            eval_tok, out_eval_prob, forbid_tok,
            out_q_cnt, out_q_ids, out_q_probs,
            nullptr, nullptr, nullptr
        );
        ctx->clear_dynamic_maps();
        return rc;
    }
}

int lamq_metal_verify_sampled_f32(
    LamqMetalContext *ctx,
    const LamqSampleCfg *cfg_in,
    LamqPtrView target_logits_f32,
    uint32_t K,
    const uint32_t *proposals,
    const float *draft_q_sel,
    uint32_t draft_mode,
    const uint32_t *draft_q_cnt,
    uint32_t draft_q_stride,
    LamqPtrView draft_q_ids_u32,
    LamqPtrView draft_q_probs_f32,
    const float *u_accept,
    float u_final,
    uint32_t *out_matches,
    uint32_t *out_final_tok
) {
    if (!ctx || !cfg_in || !out_matches || !out_final_tok) return -1;
    if (K > 7u || cfg_in->T != K + 1u || cfg_in->V == 0u) return -2;
    @autoreleasepool {
        auto bl = ctx->wrap(target_logits_f32, true);
        if (!bl.buf) return -4;

        LamqSampleCfg cfg = *cfg_in;
        cfg.flags &= ~6u; // clear forbid & write_sparse_q
        float u_rows[8];
        uint32_t eval_rows[8];
        for (uint32_t t = 0; t < K; ++t) {
            u_rows[t] = u_final;
            eval_rows[t] = proposals ? proposals[t] : 0u;
        }
        u_rows[K] = u_final;
        eval_rows[K] = 0u;

        uint32_t sampled_tok[8] = {0};
        float sampled_prob[8] = {0};
        float p_prop[8] = {0};
        float row_max[8] = {0};
        float row_tau[8] = {0};
        float row_zkept[8] = {0};

        int rc = run_gpu_sample_internal(
            ctx, &cfg, bl, u_rows, sampled_tok, sampled_prob,
            (K > 0u) ? eval_rows : nullptr,
            (K > 0u) ? p_prop : nullptr,
            nullptr, nullptr, nullptr, nullptr,
            row_max, row_tau, row_zkept
        );
        if (rc != 0) {
            ctx->clear_dynamic_maps();
            return rc;
        }

        if (K == 0u) {
            *out_matches = 0u;
            *out_final_tok = sampled_tok[0];
            ctx->clear_dynamic_maps();
            return 0;
        }

        // Exact Leviathan acceptance test for j = 0..K-1
        uint32_t matches = K;
        for (uint32_t j = 0; j < K; ++j) {
            const float p = p_prop[j];
            const float q = (draft_mode == 0u) ? 1.0f : (draft_q_sel ? draft_q_sel[j] : 0.0f);
            const float u = u_accept ? u_accept[j] : 0.5f;
            const bool acc = (q > 0.0f) && ((p >= q) || (u * q < p));
            if (!acc) {
                matches = j;
                break;
            }
        }
        *out_matches = matches;

        // All K accepted -> bonus token from row K is already sampled!
        if (matches == K || cfg.temp <= 0.0f) {
            *out_final_tok = sampled_tok[matches];
            ctx->clear_dynamic_maps();
            return 0;
        }

        // Rejection at row m = matches: draw exact correction token from max(p_m - q_m, 0) on GPU!
        const uint32_t m = matches;
        const size_t row_byte_off = (size_t)m * (size_t)cfg.V * sizeof(float);
        LamqBufRef b_row{bl.buf, (NSUInteger)(bl.offset + row_byte_off), (NSUInteger)((size_t)cfg.V * sizeof(float))};

        if (draft_mode == 0u) {
            // Deterministic drafter (q_m(proposals[m]) = 1): residual is p_m with proposals[m] forbidden!
            // If p_m(proposals[m]) >= 1.0 - 1e-7, residual is empty -> fall back to sampled_tok[m].
            if (p_prop[m] >= 1.0f - 1e-7f) {
                *out_final_tok = sampled_tok[m];
                ctx->clear_dynamic_maps();
                return 0;
            }
            // Fast 1-row residual draw with q_dense = 0 except q_dense[proposals[m]] = 1.0 (or forbid_tok)!
            // Note: using residual kernel with q_dense[proposals[m]]=1 preserves exact p_m(x) cutoff (row_tau[m])
            // without changing top_k / top_p membership!
            const uint32_t n_parts = (cfg.n_parts > 0u && cfg.n_parts <= 64u) ? cfg.n_parts : 64u;
            const SampleScratchLayout L = compute_sample_layout(cfg.T, cfg.V, n_parts);
            id<MTLBuffer> sc = ctx->ensure_sample_scratch(L.total_bytes);
            id<MTLComputePipelineState> p_rp = ctx->pso("lamq_residual_sum_part_f32");
            id<MTLComputePipelineState> p_rd = ctx->pso("lamq_residual_draw_f32");
            if (!sc || !p_rp || !p_rd) { ctx->clear_dynamic_maps(); return -3; }

            LamqMtl4Pass pass;
            if (!pass.begin(ctx)) { ctx->clear_dynamic_maps(); return -5; }
            pass.fill_zero(sc, L.q_dense_off, (size_t)cfg.V * sizeof(float));
            pass.barrier_blit_to_dispatch();
            // Write q_dense[proposals[m]] = 1.0 via 1-thread scatter
            uint32_t one_id = proposals[m];
            float one_p = 1.0f;
            uint32_t scfg[4] = {1u, cfg.V, 0u, 0u};
            id<MTLComputePipelineState> p_sc = ctx->pso("lamq_scatter_q_f32");
            if (!p_sc) { ctx->clear_dynamic_maps(); return -3; }
            pass.set_pso(p_sc);
            pass.set_bytes(0, &one_id, sizeof(one_id));
            pass.set_bytes(1, &one_p, sizeof(one_p));
            pass.set_buf(2, sc, L.q_dense_off);
            pass.set_bytes(3, scfg, sizeof(scfg));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
            pass.barrier();

            float fcfg[4] = {row_max[m], 1.0f / cfg.temp, row_tau[m], 1.0f / std::max(row_zkept[m], 1e-30f)};
            float fcfg2[4] = {u_final, 0.0f, 0.0f, 0.0f};
            uint32_t ucfg[4] = {cfg.V, n_parts, sampled_tok[m], 0u};
            pass.set_pso(p_rp);
            pass.set_buf(0, b_row);
            pass.set_buf(1, sc, L.q_dense_off);
            pass.set_buf(2, sc, L.chunk_sum_off);
            pass.set_bytes(3, fcfg, sizeof(fcfg));
            pass.set_bytes(4, ucfg, sizeof(ucfg));
            pass.dispatch_tgs(MTLSizeMake(n_parts, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();

            pass.set_pso(p_rd);
            pass.set_buf(0, b_row);
            pass.set_buf(1, sc, L.q_dense_off);
            pass.set_buf(2, sc, L.chunk_sum_off);
            pass.set_buf(3, sc, L.out_tok_off);
            pass.set_buf(4, sc, L.res_sum_off);
            pass.set_bytes(5, fcfg, sizeof(fcfg));
            pass.set_bytes(6, fcfg2, sizeof(fcfg2));
            pass.set_bytes(7, ucfg, sizeof(ucfg));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            rc = pass.commit_and_wait();
            if (rc == 0) {
                *out_final_tok = *(const uint32_t *)((const uint8_t *)sc.contents + L.out_tok_off);
            }
            ctx->clear_dynamic_maps();
            return rc;
        }

        // Sparse or subset draft_mode == 1: scatter draft row m into q_dense[V], then run exact GPU residual sampler!
        const uint32_t q_cnt = draft_q_cnt ? draft_q_cnt[m] : 0u;
        const uint32_t n_parts = (cfg.n_parts > 0u && cfg.n_parts <= 64u) ? cfg.n_parts : 64u;
        const SampleScratchLayout L = compute_sample_layout(cfg.T, cfg.V, n_parts);
        id<MTLBuffer> sc = ctx->ensure_sample_scratch(L.total_bytes);
        id<MTLComputePipelineState> p_sc = ctx->pso("lamq_scatter_q_f32");
        id<MTLComputePipelineState> p_rp = ctx->pso("lamq_residual_sum_part_f32");
        id<MTLComputePipelineState> p_rd = ctx->pso("lamq_residual_draw_f32");
        if (!sc || !p_sc || !p_rp || !p_rd) { ctx->clear_dynamic_maps(); return -3; }

        auto b_qids = ctx->wrap(draft_q_ids_u32, true);
        auto b_qprs = ctx->wrap(draft_q_probs_f32, true);
        if (q_cnt > 0u && (!b_qids.buf || !b_qprs.buf)) { ctx->clear_dynamic_maps(); return -4; }

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) { ctx->clear_dynamic_maps(); return -5; }
        pass.fill_zero(sc, L.q_dense_off, (size_t)cfg.V * sizeof(float));
        pass.barrier_blit_to_dispatch();

        if (q_cnt > 0u) {
            const size_t q_row_off = (size_t)m * (size_t)draft_q_stride * sizeof(uint32_t);
            uint32_t scfg[4] = {q_cnt, cfg.V, 0u, 0u};
            pass.set_pso(p_sc);
            pass.set_buf(0, b_qids.buf, b_qids.offset + q_row_off);
            pass.set_buf(1, b_qprs.buf, b_qprs.offset + q_row_off);
            pass.set_buf(2, sc, L.q_dense_off);
            pass.set_bytes(3, scfg, sizeof(scfg));
            pass.dispatch_tgs(MTLSizeMake((q_cnt + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        }

        float fcfg[4] = {row_max[m], 1.0f / cfg.temp, row_tau[m], 1.0f / std::max(row_zkept[m], 1e-30f)};
        float fcfg2[4] = {u_final, 0.0f, 0.0f, 0.0f};
        uint32_t ucfg[4] = {cfg.V, n_parts, sampled_tok[m], 0u};
        pass.set_pso(p_rp);
        pass.set_buf(0, b_row);
        pass.set_buf(1, sc, L.q_dense_off);
        pass.set_buf(2, sc, L.chunk_sum_off);
        pass.set_bytes(3, fcfg, sizeof(fcfg));
        pass.set_bytes(4, ucfg, sizeof(ucfg));
        pass.dispatch_tgs(MTLSizeMake(n_parts, 1, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();

        pass.set_pso(p_rd);
        pass.set_buf(0, b_row);
        pass.set_buf(1, sc, L.q_dense_off);
        pass.set_buf(2, sc, L.chunk_sum_off);
        pass.set_buf(3, sc, L.out_tok_off);
        pass.set_buf(4, sc, L.res_sum_off);
        pass.set_bytes(5, fcfg, sizeof(fcfg));
        pass.set_bytes(6, fcfg2, sizeof(fcfg2));
        pass.set_bytes(7, ucfg, sizeof(ucfg));
        pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

        rc = pass.commit_and_wait();
        if (rc == 0) {
            *out_final_tok = *(const uint32_t *)((const uint8_t *)sc.contents + L.out_tok_off);
        }
        ctx->clear_dynamic_maps();
        return rc;
    }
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

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        pass.set_pso(st);
        uint32_t dims[4] = {T, M, K, 0u};
        if (bits == 16) {
            pass.set_buf(0, bx);
            pass.set_buf(1, bw);
            pass.set_buf(2, by);
            pass.set_bytes(3, dims, sizeof(dims));
        } else {
            pass.set_buf(0, bx);
            pass.set_buf(1, bw);
            pass.set_buf(2, bs);
            pass.set_buf(3, bb);
            pass.set_buf(4, by);
            pass.set_bytes(5, dims, sizeof(dims));
        }
        const NSUInteger ntg = (M + 7u) / 8u;
        pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
    }
}

int lamq_metal_test_nax_gemm(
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
    if (!ctx || !ctx->supports_metal4 || T == 0 || M == 0 || K == 0) return -1;
    @autoreleasepool {
        const char *kname = nullptr;
        if (bits == 16) kname = "lamq_nax_bf16_gemm";
        else if (bits == 8) kname = "lamq_nax_q8_g64_gemm";
        else if (bits == 6) kname = "lamq_nax_q6_g64_gemm";
        else if (bits == 4) kname = "lamq_nax_q4_g64_gemm";
        else return -2;

        id<MTLComputePipelineState> st = ctx->pso(kname);
        if (!st) return -3;

        auto bx = ctx->wrap(x_bf16, true);
        auto bw = ctx->wrap(w_codes, true);
        auto bs = (bits == 16) ? LamqBufRef{nil, 0, 0} : ctx->wrap(w_scales, true);
        auto bb = (bits == 16) ? LamqBufRef{nil, 0, 0} : ctx->wrap(w_biases, true);
        auto by = ctx->wrap(y_bf16, true);
        if (!bx.buf || !bw.buf || !by.buf) return -4;

        LamqMtl4Pass pass;
        if (!pass.begin(ctx, true)) return -5;
        pass.set_pso(st);
        uint32_t dims[4] = {T, M, K, 0u};
        if (bits == 16) {
            pass.set_buf(0, bx);
            pass.set_buf(1, bw);
            pass.set_buf(2, by);
            pass.set_bytes(3, dims, sizeof(dims));
            pass.dispatch_tgs(MTLSizeMake((M + 255u) / 256u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        } else {
            pass.set_buf(0, bx);
            pass.set_buf(1, bw);
            pass.set_buf(2, bs);
            pass.set_buf(3, bb);
            pass.set_buf(4, by);
            pass.set_bytes(5, dims, sizeof(dims));
            pass.dispatch_tgs(MTLSizeMake((M + 63u) / 64u, (T + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        }
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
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

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        pass.set_pso(st);
        uint32_t dims[4] = {T, M, K, 0u};
        if (fmt_id == 0) {
            pass.set_buf(0, bx);
            pass.set_buf(1, bc);
            pass.set_buf(2, by);
            pass.set_bytes(3, dims, sizeof(dims));
        } else {
            auto bs = ctx->wrap(scales, true);
            auto bl = ctx->wrap(lut, true);
            if (!bs.buf || !bl.buf) return -4;
            pass.set_buf(0, bx);
            pass.set_buf(1, bc);
            pass.set_buf(2, bs);
            pass.set_buf(3, bl);
            pass.set_buf(4, by);
            pass.set_bytes(5, dims, sizeof(dims));
        }
        const NSUInteger ntg = (M + 7u) / 8u;
        pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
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

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        pass.set_pso(st);
        uint32_t dims[4] = {T, M, K, e_base};
        pass.set_buf(0, bx);
        pass.set_buf(1, bsm);
        pass.set_buf(2, bc4);
        pass.set_buf(3, besc);
        pass.set_buf(4, brp);
        pass.set_buf(5, by);
        pass.set_bytes(6, dims, sizeof(dims));
        pass.dispatch_tgs(MTLSizeMake((M + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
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

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        pass.set_pso(st);
        pass.set_buf(0, bx);
        pass.set_buf(1, bs);
        pass.set_buf(2, by);
        pass.dispatch_tgs(MTLSizeMake(n_rows, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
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

        LamqMtl4Pass pass;
        if (!pass.begin(ctx)) return -5;
        pass.set_pso(st);
        uint32_t dims[4] = {T, V, 0u, 0u};
        pass.set_buf(0, bl);
        pass.set_buf(1, bi);
        pass.set_buf(2, bp);
        pass.set_bytes(3, dims, sizeof(dims));
        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        int rc = pass.commit_and_wait();
        ctx->clear_dynamic_maps();
        return rc;
    }
}

} // extern "C"
