#include "anvil_metal_bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdlib>
#include <cstring>

struct AnvilMetalBufHandle {
    id<MTLBuffer> buf;
    void *owned_host_ptr;
    size_t nbytes;
    int kind; // 0 = shared static, 1 = shared dynamic, 2 = nocopy static, 3 = nocopy file
};

static size_t anvil_page_align(size_t n) {
    const size_t ps = 16384;
    if (n == 0) return ps;
    return (n + ps - 1) & ~(ps - 1);
}

extern "C" int anvil_metal_device_name(LamqMetalContext *ctx, char *out_buf, size_t out_cap) {
    if (!ctx || !ctx->device || !out_buf || out_cap == 0) return -1;
    const char *name = ctx->device.name.UTF8String;
    if (!name) name = "Apple Silicon GPU";
    size_t len = std::strlen(name);
    if (len >= out_cap) len = out_cap - 1;
    std::memcpy(out_buf, name, len);
    out_buf[len] = '\0';
    return static_cast<int>(len);
}

extern "C" uint64_t anvil_metal_current_allocated_bytes(LamqMetalContext *ctx) {
    if (!ctx || !ctx->device) return 0;
    return static_cast<uint64_t>(ctx->device.currentAllocatedSize);
}

extern "C" uint64_t anvil_metal_recommended_working_set_bytes(LamqMetalContext *ctx) {
    if (!ctx || !ctx->device) return 0;
    return static_cast<uint64_t>(ctx->device.recommendedMaxWorkingSetSize);
}

extern "C" void *anvil_metal_alloc_shared(
    LamqMetalContext *ctx,
    size_t nbytes,
    int is_dynamic,
    LamqPtrView *out_view
) {
    if (!ctx || !ctx->device || !out_view) return nullptr;
    const size_t aligned = anvil_page_align(nbytes);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 16384, aligned) != 0 || !ptr) return nullptr;
    std::memset(ptr, 0, aligned);

    id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:ptr
                                                       length:aligned
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
    if (!buf) {
        std::free(ptr);
        return nullptr;
    }

    LamqPtrView view{reinterpret_cast<uint64_t>(ptr), static_cast<uint64_t>(aligned)};
    {
        std::lock_guard<std::mutex> lock(ctx->mu);
        if (is_dynamic) {
            ctx->register_dynamic_buffer(view, buf);
        } else {
            ctx->ensure_resident_static(buf);
            ctx->mapped_static.push_back(LamqMappedRange{
                reinterpret_cast<uintptr_t>(ptr), aligned, buf, false
            });
            ctx->mapped_static_cache[reinterpret_cast<uint64_t>(ptr)] = LamqMappedRange{
                reinterpret_cast<uintptr_t>(ptr), aligned, buf, false
            };
        }
    }

    *out_view = LamqPtrView{reinterpret_cast<uint64_t>(ptr), static_cast<uint64_t>(nbytes)};
    auto *h = new AnvilMetalBufHandle{buf, ptr, aligned, is_dynamic ? 1 : 0};
    return h;
}

extern "C" void *anvil_metal_wrap_nocopy(
    LamqMetalContext *ctx,
    void *page_aligned_ptr,
    size_t page_aligned_len,
    int is_file_backed
) {
    if (!ctx || !ctx->device || !page_aligned_ptr || page_aligned_len == 0) return nullptr;
    id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:page_aligned_ptr
                                                       length:page_aligned_len
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
    if (!buf) return nullptr;

    {
        std::lock_guard<std::mutex> lock(ctx->mu);
        if (is_file_backed) {
            ctx->ensure_resident_file(buf);
        } else {
            ctx->ensure_resident_static(buf);
        }
        LamqMappedRange range{
            reinterpret_cast<uintptr_t>(page_aligned_ptr), page_aligned_len, buf, false
        };
        ctx->mapped_static.push_back(range);
        ctx->mapped_static_cache[reinterpret_cast<uint64_t>(page_aligned_ptr)] = range;
    }

    return new AnvilMetalBufHandle{buf, nullptr, page_aligned_len, is_file_backed ? 3 : 2};
}

extern "C" void anvil_metal_free_buffer(LamqMetalContext *ctx, void *buf_handle) {
    if (!buf_handle) return;
    auto *h = static_cast<AnvilMetalBufHandle *>(buf_handle);
    if (ctx && h->buf) {
        std::lock_guard<std::mutex> lock(ctx->mu);
        uintptr_t base = reinterpret_cast<uintptr_t>(h->buf.contents);
        if (h->kind == 1) {
            ctx->remove_resident_dynamic(h->buf);
            ctx->mapped_dynamic_cache.erase(LamqDynKey{base, h->nbytes});
        } else if (h->kind == 3) {
            ctx->remove_resident_file(h->buf);
            ctx->mapped_static_cache.erase(static_cast<uint64_t>(base));
        } else {
            ctx->remove_resident_static(h->buf);
            ctx->mapped_static_cache.erase(static_cast<uint64_t>(base));
        }
        ctx->mapped_static.erase(
            std::remove_if(ctx->mapped_static.begin(), ctx->mapped_static.end(),
                           [&](const LamqMappedRange &r) { return r.buf == h->buf; }),
            ctx->mapped_static.end()
        );
    }
    h->buf = nil;
    if (h->owned_host_ptr) {
        std::free(h->owned_host_ptr);
        h->owned_host_ptr = nullptr;
    }
    delete h;
}

extern "C" void *anvil_metal_raw_buffer(void *buf_handle) {
    if (!buf_handle) return nullptr;
    auto *h = static_cast<AnvilMetalBufHandle *>(buf_handle);
    return (__bridge void *)h->buf;
}
