#pragma once

#include <stddef.h>
#include <stdint.h>

#include "lamq_metal_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Copy the Metal GPU device name into `out_buf` (null-terminated).
/// Returns the number of characters written, or -1 on error.
int anvil_metal_device_name(LamqMetalContext *ctx, char *out_buf, size_t out_cap);

/// Current Metal GPU allocated bytes on the context's device.
uint64_t anvil_metal_current_allocated_bytes(LamqMetalContext *ctx);

/// Recommended maximum Metal GPU working set size in bytes.
uint64_t anvil_metal_recommended_working_set_bytes(LamqMetalContext *ctx);

/// Allocate a page-aligned shared-memory buffer (`StorageModeShared`) and register it with `ctx`.
/// Returns an opaque buffer handle (`void *`) and writes its host pointer & byte size to `out_view`.
/// Free with `anvil_metal_free_buffer`.
void *anvil_metal_alloc_shared(
    LamqMetalContext *ctx,
    size_t nbytes,
    int is_dynamic,
    LamqPtrView *out_view
);

/// Wrap an existing page-aligned read-only `mmap` range zero-copy into a Metal buffer and
/// register it in the static file residency set. Free handle with `anvil_metal_free_buffer`
/// (does NOT unmap the caller's `mmap` mapping).
void *anvil_metal_wrap_nocopy(
    LamqMetalContext *ctx,
    void *page_aligned_ptr,
    size_t page_aligned_len,
    int is_file_backed
);

/// Release a Metal buffer handle returned by `anvil_metal_alloc_shared` or `anvil_metal_wrap_nocopy`.
void anvil_metal_free_buffer(LamqMetalContext *ctx, void *buf_handle);

/// Return the underlying `id<MTLBuffer>` pointer (`void *`) for a handle returned above.
void *anvil_metal_raw_buffer(void *buf_handle);

#ifdef __cplusplus
}
#endif
