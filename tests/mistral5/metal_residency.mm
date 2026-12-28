#import "../../runtime_mlx/mistral5/native/mistral5_metal.h"
#include <memory>

// Observe the Metal calls even when the test process has no GPU access.
@interface ResidencySpy : NSObject
@property int attachments;
@property int allocations;
@property int commits;
@property int requests;
@property int ends;
@end

@implementation ResidencySpy
- (void)addAllocation:(id)buf { ++_allocations; }
- (void)removeAllocation:(id)buf { --_allocations; }
- (void)removeAllAllocations { _allocations = 0; }
- (void)commit { ++_commits; }
- (void)requestResidency { ++_requests; }
- (void)endResidency { ++_ends; }
@end

@interface MetalSpy : NSObject
@end

@implementation MetalSpy
- (id)newBufferWithBytesNoCopy:(void *)bytes length:(NSUInteger)length
                       options:(MTLResourceOptions)options deallocator:(id)deallocator {
    return [NSObject new];
}
- (id)newResidencySetWithDescriptor:(id)desc error:(NSError **)error { return [ResidencySpy new]; }
- (void)addResidencySet:(ResidencySpy *)set { set.attachments += 1; }
- (void)removeResidencySet:(ResidencySpy *)set { set.attachments -= 1; }
@end

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (0)

using TestContext = std::unique_ptr<LamqMetalContext, decltype(&lamq_metal_destroy)>;

static int check_file_residency(bool release_before_destroy) {
    @autoreleasepool {
        TestContext ctx(new LamqMetalContext(), lamq_metal_destroy);
        MetalSpy *metal = [MetalSpy new];
        ResidencySpy *weights = [ResidencySpy new];
        ResidencySpy *dynamic = [ResidencySpy new];
        ctx->device = (id<MTLDevice>)metal;
        ctx->queue4_obj = metal;
        ctx->supports_metal4 = true;
        ctx->res_static_obj = weights;
        ctx->res_dynamic_obj = dynamic;

        // Exercise the original raw pointer and view overloads before adding any files.
        LamqBufRef (LamqMetalContext::*raw)(uint64_t, uint64_t, bool) = &LamqMetalContext::wrap;
        LamqBufRef (LamqMetalContext::*view)(LamqPtrView, bool) = &LamqMetalContext::wrap;
        auto weight = (ctx.get()->*raw)(0x4000, 16384, false);
        CHECK(ctx->wrap(LamqPtrView{0x4000, 16384}).buf == weight.buf);
        (ctx.get()->*view)(LamqPtrView{0x8000, 16384}, true);
        ctx->commit_residency_sets();
        CHECK(!ctx->res_file_obj && weights.allocations == 1 && dynamic.allocations == 1);

        auto file = ctx->wrap(LamqPtrView{0xc000, 32768}, false, true);
        auto alias = ctx->wrap(0x10000, 16384, false, true);
        CHECK(file.buf && file.buf == alias.buf && ctx->res_file_dirty);
        ctx->commit_residency_sets();
        ResidencySpy *files = (ResidencySpy *)ctx->res_file_obj;
        CHECK(files.allocations == 1 && files.commits == 1 && files.requests == 1);
        CHECK(weights.allocations == 1 && weights.attachments == 1 && dynamic.attachments == 1);

        ctx->suspend_residency();
        ctx->suspend_residency();
        CHECK(!weights.attachments && !dynamic.attachments && !dynamic.allocations);
        CHECK(files.attachments == 1 && files.allocations == 1 && !files.ends);
        CHECK(ctx->res_file_seen.size() == 1 && !ctx->res_file_dirty);

        // A shared drafter can add mappings without reattaching the MLX sets.
        auto mapped = ctx->wrap(0x14000, 16384);
        CHECK(weights.allocations == 2);
        CHECK(ctx->wrap(0x14000, 16384, false, true).buf == mapped.buf);
        ctx->ensure_resident_static(mapped.buf);
        ctx->ensure_resident_dynamic(mapped.buf);
        ctx->flush_file_residency();
        CHECK(weights.allocations == 1 && !dynamic.allocations);
        CHECK(!weights.attachments && files.allocations == 2 && files.commits == 2);
        // A file added just before prefill is committed even without a decode dispatch.
        auto embedding = ctx->wrap(0x18000, 16384, true, true);
        ctx->suspend_residency();
        CHECK(ctx->wrap(0x18000, 16384, false, true).buf == embedding.buf);
        CHECK(files.allocations == 3 && files.commits == 3 && !ctx->res_file_dirty);
        ctx->commit_residency_sets();
        CHECK(weights.attachments == 1 && dynamic.attachments == 1);
        CHECK(files.attachments == 1 && files.requests == 1);

        // The target and MTP share this context. Release exactly once for a
        // long prefill, without discarding the buffers or reattaching on suspend.
        ctx->suspend_residency();
        m5_set_file_residency(ctx.get(), false);
        m5_set_file_residency(ctx.get(), false);
        ctx->suspend_residency();
        CHECK(!files.attachments && files.ends == 1 && files.requests == 1);
        CHECK(files.allocations == 3 && !ctx->res_file_requested);
        CHECK(ctx->wrap(0xc000, 32768, false, true).buf == file.buf);
        CHECK(!weights.attachments && !dynamic.attachments);
        m5_set_file_residency(ctx.get(), true);
        m5_set_file_residency(ctx.get(), true);
        ctx->commit_residency_sets();
        CHECK(files.attachments == 1 && files.requests == 2 && files.ends == 1);
        CHECK(files.allocations == 3 && ctx->res_file_requested);
        CHECK(weights.attachments == 1 && dynamic.attachments == 1);
        if (release_before_destroy) {
            ctx->suspend_residency();
            m5_set_file_residency(ctx.get(), false);
        }
        ctx.reset();
        CHECK(!weights.attachments && !dynamic.attachments);
        CHECK(!files.attachments && files.ends == 2 && files.requests == 2);
        __weak ResidencySpy *weak_files = files;
        files = nil;
        CHECK(!weak_files);
        return 0;
    }
}

extern "C" int test_file_residency() {
    int rc = check_file_residency(false);
    return rc ? rc : check_file_residency(true);
}

extern "C" int test_mapped_file_residency(uint64_t ptr, uint64_t size) {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev || ![dev supportsFamily:MTLGPUFamilyMetal4]) return -1;
            TestContext ctx(lamq_metal_create(nullptr), lamq_metal_destroy);
            CHECK(ctx && ctx->supports_metal4);
            auto file = ctx->wrap(ptr, size, false, true);
            CHECK(file.buf && file.buf.contents == (void *)ptr);
            ctx->commit_residency_sets();
            id<MTLResidencySet> files = (id<MTLResidencySet>)ctx->res_file_obj;
            CHECK(files && files.allocationCount == 1 && ctx->res_file_requested);
            CHECK([files containsAllocation:file.buf]);
            CHECK(![(id<MTLResidencySet>)ctx->res_static_obj containsAllocation:file.buf]);
            CHECK(![(id<MTLResidencySet>)ctx->res_dynamic_obj containsAllocation:file.buf]);
            ctx->suspend_residency();
            CHECK(!ctx->residency_attached && ctx->res_file_requested);
            CHECK(files == ctx->res_file_obj && [files containsAllocation:file.buf]);
            ctx->commit_residency_sets();
            CHECK(ctx->residency_attached && files.allocationCount == 1);
            return 0;
        }
        return -1;
    }
}
