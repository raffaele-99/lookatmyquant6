#include "glimmer_ane.h"

#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <sys/qos.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

// Resolve and check the private ABI before sending any of these messages.
@protocol GlimmerModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol GlimmerClient
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)loadModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)opts request:(id)req
                      qos:(unsigned)qos error:(NSError **)err;
@end
@protocol GlimmerSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol GlimmerRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)indices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outIndices
          weightsBuffer:(id)weights perfStats:(id)stats procedureIndex:(NSNumber *)proc
           sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL, NSError *))handler;
@end
@protocol GlimmerEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)index
                 eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

namespace {
using std::string;
using std::to_string;
using Buffer = id<MTLBuffer>;
using Event = id<MTLSharedEvent>;
constexpr auto kQos = QOS_CLASS_USER_INITIATED;
constexpr uint32_t kSegment = 4096;
constexpr uint32_t kWatchdogMs = 2000;
extern const char kMetalSource[];

// #121 uses the old config padding for e_base and appends a fourth view.
static_assert(sizeof(GlimmerAnePrefillArgs) == 88 &&
              offsetof(GlimmerAnePrefillArgs, x_mtl_buf) == 32 &&
              offsetof(GlimmerAnePrefillArgs, sync_event) == 64 &&
              offsetof(GlimmerAnePrefillArgs, signal_value) == 80);
static_assert(offsetof(GlimmerProjection, weights) == 48 &&
              offsetof(GlimmerProjection, first) == 64 &&
              offsetof(GlimmerProjection, second) == 80);
static_assert(sizeof(GlimmerProjection) == 96 || sizeof(GlimmerProjection) == 112);

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void fail(const string &msg, NSError *error = nil) {
    throw std::runtime_error(error ? msg + ": " + error.localizedDescription.UTF8String : msg);
}

template <typename F>
auto checked(F fn) {
    @try {
        return fn();
    } @catch (NSException *exception) {
        fail(exception.description.UTF8String);
    }
}

Class resolve(const char *name, std::initializer_list<std::pair<const char *, const char *>> methods) {
    Class cls = objc_lookUpClass(name);
    if (!cls) fail(string("Missing class ") + name);
    for (const auto &[method, expected] : methods) {
        SEL sel = sel_registerName(method + 1);
        Method m = *method == '+' ? class_getClassMethod(cls, sel) : class_getInstanceMethod(cls, sel);
        const char *enc = m ? method_getTypeEncoding(m) : nullptr;
        string actual;
        if (enc) for (; *enc; ++enc) if (*enc < '0' || *enc > '9') actual += *enc;
        if (actual != expected) fail(string("Unexpected ABI for ") + name + method + ": " + actual);
    }
    return cls;
}

struct Framework {
    Class<GlimmerModel> model;
    Class<GlimmerSurface> surface;
    Class<GlimmerRequest> request;
    Class<GlimmerEvents> events, signal, wait;
    id<GlimmerClient> client;
    GlimmerAneHardwareInfo info{};

    Framework();
};

const Framework &api() {
    static const Framework instance;
    return instance;
}

// Prefer 300 MB. Larger user-selected channel splits can use up to 350 MB.
constexpr size_t kPreferredBytes = 300'000'000;
constexpr size_t kMaxBytes = 350'000'000;
constexpr size_t kPage = 16384;

enum class Path { Split, Gpu, Replay };

// Match the number of 64-by-128 threadgroups to each measured M6 workload.
constexpr uint32_t slab_width(size_t rows, Path path) {
    if (rows == 1024 || rows == 2048) return 384;
    if (rows == 512 && path == Path::Split) return 640;
    return 512;
}

// Liveness: packed inputs and gate slabs die before down. Down weights overwrite peaks.
// Replay cannot read or write any ANE surface, even after the caller resets a fault.
struct Arena {
    size_t rows, dscale, peaks, scale[2], packed, temp, gate_bytes, bytes, output_pad;
    uint32_t gate_width, down_width;
    bool borrow_hidden, overlap, use_output;

    Arena(uint32_t m, uint32_t h, uint32_t g, Path path, size_t idle_bytes, size_t output_offset)
        : rows(lamq_align_up(m, 64)), output_pad(lamq_align_up(output_offset, 16) - output_offset),
          gate_width(std::min(g, slab_width(rows, path))), down_width(std::min(h, slab_width(rows, path))),
          borrow_hidden(path == Path::Gpu && idle_bytes >= rows * g), overlap(path == Path::Gpu) {
        dscale = borrow_hidden ? 0 : rows * g;
        peaks = dscale + rows * 4;
        scale[0] = peaks + rows * (g / 32);
        scale[1] = scale[0] + rows * 4;
        packed = scale[1] + rows * 4;
        temp = packed + (path == Path::Replay ? 2 * rows * h : 0);
        gate_bytes = 2 * rows * gate_width;
        size_t workspace = gate_bytes + gate_width * h * (overlap ? 2 : 1);
        use_output = output_pad + workspace <= 2 * size_t(m) * h;
        size_t gate_end = temp + (use_output ? 0 : workspace);
        bytes = lamq_align_up(std::max(gate_end, peaks + down_width * g), kPage);
    }
};

// Surfaces use the largest bucket. Smaller procedures address a packed prefix.
// Each MTLBuffer owns its IOSurface until the last command releases the buffer.
struct Surface {
    Buffer buffer;
    id object;
    uint32_t rows, cols, bytes;
    bool token_cols, token_rows;

    uint32_t height(uint32_t m) const { return token_rows ? m : rows; }
    uint32_t width(uint32_t m) const { return token_cols ? m : cols; }
    uint32_t stride(uint32_t m) const { return lamq_align_up(width(m) * bytes, 64) / bytes; }
    const char *type() const { return bytes == 1 ? "int8" : "fp16"; }
    string strides(uint32_t m) const {
        auto s = stride(m);
        auto plane = to_string(height(m) * s);
        return "[" + plane + ", " + plane + ", " + to_string(s) + ", 1]";
    }
    string buffer_type(uint32_t m) const {
        return string("tensor_buffer<") + type() + ", shape=[1, 1, " + to_string(height(m)) + ", " +
               to_string(width(m)) + "], strides=" + strides(m) + ", interleave_factors=[1, 1, 1, 1]>";
    }

    static size_t allocation(uint32_t r, uint32_t c, uint32_t b) {
        return lamq_align_up(size_t(lamq_align_up(c * b, 64)) * r, kPage);
    }

    Surface(id<MTLDevice> device, uint32_t r, uint32_t c, uint32_t b, bool tc, bool tr)
        : rows(r), cols(c), bytes(b), token_cols(tc), token_rows(tr) {
        const auto pitch = stride(c) * b;
        const auto size = allocation(r, c, b);
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(c), (id)kIOSurfaceHeight: @(r),
            (id)kIOSurfaceBytesPerElement: @(b), (id)kIOSurfaceBytesPerRow: @(pitch),
            (id)kIOSurfaceAllocSize: @(size),
            (id)kIOSurfacePixelFormat: @(b == 1 ? 0x4c303038u : 0x4c303068u)
        };
        IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surface) fail("IOSurface allocation failed");
        std::shared_ptr<void> owner(surface, [](void *p) { CFRelease(p); });
        if (IOSurfaceGetBytesPerRow(surface) != pitch || IOSurfaceGetAllocSize(surface) != size)
            fail("Unexpected IOSurface layout");
        object = [api().surface objectWithIOSurface:surface];
        buffer = [device newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surface) length:size
                                          options:MTLResourceStorageModeShared
                                      deallocator:^(void *, NSUInteger) { (void)owner; }];
        if (!object || !buffer) fail("Cannot share IOSurface between Metal and ANE");
    }
};

struct Binding {
    NSNumber *index;
    NSArray *inputs, *input_indices, *outputs, *output_indices;
};

struct Program {
    uint32_t h, a, max_rows;
    std::map<string, Surface> surfaces;
    std::map<uint32_t, Binding> functions;
    id<GlimmerModel> model = nil;
    bool loaded = false;

    string procedure(uint32_t m) const;
    void load(const char *directory, GlimmerAneStats &stats);
    void bind();
    Program(id<MTLDevice> dev, const GlimmerAneConfig &cfg, GlimmerAneStats &stats, size_t limit)
        : h(cfg.hidden_size), a(cfg.ane_channels), max_rows(cfg.max_rows) {
        // Price the entire pool, including row and page padding, before allocating anything.
        struct Shape { string name; uint32_t r, c, b; };
        std::vector<Shape> plan;
        auto add = [&](string name, uint32_t r, uint32_t c, uint32_t b) {
            stats.surface_bytes += Surface::allocation(r ? r : max_rows, c ? c : max_rows, b);
            if (stats.surface_bytes > limit) fail("Glimmer ANE surfaces and GPU scratch exceed 350 MB");
            plan.push_back({name, r, c, b});
        };
        for (uint32_t i = 0; i < h; i += kSegment) {
            auto seg = to_string(i / kSegment);
            auto k = std::min(kSegment, h - i);
            add("wg" + seg, a, k, 1);
            add("wu" + seg, a, k, 1);
        }
        for (uint32_t i = 0; i < a; i += kSegment)
            add("wd" + to_string(i / kSegment), h, std::min(kSegment, a - i), 1);
        // Both processors read the same row-major INT8 activations.
        add("xg", 0, h, 1);
        add("xu", 0, h, 1);
        for (auto name : {"svg", "svu"}) add(name, a, 1, 2);
        for (auto name : {"txg", "txu"}) add(name, 1, 0, 2);
        add("y", h + 1, 0, 2);
        for (const auto &[name, r, c, b] : plan)
            surfaces.try_emplace(name, dev, r ? r : max_rows, c ? c : max_rows, b, !c, !r);
    }

    ~Program() {
        if (!loaded) return;
        @try {
            [api().client unloadModel:model options:@{} qos:kQos error:nil];
        } @catch (NSException *) {}
    }
};
} // namespace
namespace {
const char kMetalSource[] = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct Params {
    uint m, h, g, flags;
    uint rg, ru, rd, stride;
    uint start, width, k, total_k, k0, row0;
};

inline float4 load_diag(const device ushort *v, uint i, bool f32) {
    if (f32) return float4(((const device packed_float4 *)v)[i]);
    return float4(half4(((const device packed_half4 *)v)[i]));
}

inline float4 load_value(const device ushort *v, uint i, bool f16) {
    const ushort4 bits = ushort4(((const device packed_ushort4 *)v)[i]);
    return f16 ? float4(as_type<half4>(bits)) : as_type<float4>(uint4(bits) << 16);
}

inline ushort4 encode_value(float4 x, bool f16) {
    return f16 ? as_type<ushort4>(half4(x)) : as_type<ushort4>(bfloat4(x));
}

// Four adjacent values per lane. The last five butterflies stay within the SIMD group.
inline float4 fwht128(float4 x, uint lane) {
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    #pragma unroll
    for (uint s = 1; s < 32; s <<= 1) {
        const float4 y = simd_shuffle_xor(x, s);
        x = (lane & s) ? y - x : x + y;
    }
    return x * 0.08838834764831845f;
}

inline float amax4(float4 x) {
    x = abs(x);
    return max(max(x.x, x.y), max(x.z, x.w));
}

inline char4 quantize4(float4 v, float inv) {
    return char4(clamp(rint(v * inv), -127.0f, 127.0f));
}

// Sushi STQ PAIR1, (c) 2026 Theinruj Toranavikrai (MIT).
// Each bound covers all 65536 possible cyclic windows for one rate.
template<uint N> struct Pair1;
#define PAIR(N, MULT, ROT, M0, M1, PEAK) \
template<> struct Pair1<N> { \
    static constant constexpr uint mul = MULT, rot = ROT, m0 = M0, m1 = M1; \
    static constant constexpr float peak = PEAK; \
};
PAIR(32, 0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u, 2.728516f)
PAIR(40, 0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu, 3.533203f)
PAIR(48, 0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu, 3.534180f)
PAIR(56, 0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu, 3.507812f)
PAIR(64, 0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u, 3.718750f)
#undef PAIR

inline float peak(uint rate) {
    return rate == 32 ? Pair1<32>::peak : rate == 40 ? Pair1<40>::peak :
           rate == 48 ? Pair1<48>::peak : rate == 56 ? Pair1<56>::peak : Pair1<64>::peak;
}

template<uint N>
inline ushort pair_i8(uint window) {
    const uint prod = (window & 65535u) * Pair1<N>::mul;
    const half2 a = as_type<half2>(prod & Pair1<N>::m0);
    const half2 b = as_type<half2>(rotate(prod, Pair1<N>::rot) & Pair1<N>::m1);
    const float2 v = float2(a.x + a.y, b.x + b.y);
    return as_type<ushort>(char2(rint(v * (4096.0f * 127.0f / Pair1<N>::peak))));
}

// Write C directly to either an ANE segment or a contiguous GPU slab.
// Each SIMD group decodes two 32-by-16 tiles before the coalesced stores.
template<uint N>
inline void unpack(const device uint *w, device uint4 *out, constant Params &p,
                   uint2 tg, uint lane, uint sg, threadgroup uint4 *tiles) {
    #pragma unroll
    for (uint sub = 0; sub < 2; ++sub) {
        const uint it = tg.x * 8 + sub * 4 + sg;
        const uint op = p.start / 32 + tg.y;
        const device uint *input = w + (ulong(op) * (p.total_k / 16) + p.k0 / 16 + it) * N;
        constexpr uint words = N / 2;
        const uint end = (lane + 1) * words;
        const uint last = (end - 1) / 32;
        const uint prev = last ? last - 1 : words - 1;
        const uint sh = 32 * (last + 1) - end;
        const uint r = lane & 3, c = lane >> 2;
        threadgroup ushort *tile = (threadgroup ushort *)(tiles + sub * 128 + sg * 32);
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const device uint *src = input + j * words;
            ulong bits;
            if constexpr (N == 64) {
                const uint word = src[lane];
                bits = (ulong(simd_shuffle(word, (lane + 31u) & 31u)) << 32) | word;
            } else {
                bits = ((ulong(src[prev]) << 32) | src[last]) >> sh;
                if constexpr (N == 56) {
                    // Four 7-bit steps need 37 bits when the shift is 28.
                    if (sh == 28) bits |= ulong(src[prev ? prev - 1 : words - 1] & 1) << 36;
                }
            }
            const uint hi = uint(bits >> (N / 4)), lo = uint(bits);
            const uint idx = (j * 16 + c) * 8 + r;
            tile[idx]      = pair_i8<N>(hi >> (N / 8));
            tile[idx + 4]  = pair_i8<N>(hi);
            tile[idx + 64] = pair_i8<N>(lo >> (N / 8));
            tile[idx + 68] = pair_i8<N>(lo);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = sg * 8 + (lane >> 2), r = lane & 3;
    out[(tg.y * 32 + row) * (p.stride / 16) + tg.x * 8 + r] = tiles[r * 32 + row];
    out[(tg.y * 32 + row) * (p.stride / 16) + tg.x * 8 + r + 4] = tiles[128 + r * 32 + row];
}

#define STQ_UNPACK(N) \
kernel void glimmer_ane_stq_unpack_##N( \
    const device uint *w [[buffer(0)]], device uint4 *out [[buffer(1)]], \
    constant Params &p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 tiles[8 * 32]; \
    unpack<N>(w, out, p, tg, lane, sg, tiles); \
}
STQ_UNPACK(32)
STQ_UNPACK(40)
STQ_UNPACK(48)
STQ_UNPACK(56)
STQ_UNPACK(64)
#undef STQ_UNPACK

// Fold the down input diagonal into the up output diagonal before the pointwise product.
kernel void glimmer_ane_pack_diag(
    const device ushort *svhg [[buffer(0)]], const device ushort *svhu [[buffer(1)]],
    const device ushort *suhd [[buffer(2)]], device half *svg [[buffer(3)]], device half *svu [[buffer(4)]],
    constant Params &p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    const uint col = p.start + i;
    auto diag = [&](const device ushort *v, uint flag) {
        return (p.flags & flag) ? ((const device float *)v)[col] : float(as_type<half>(v[col]));
    };
    svg[i * p.stride] = half(diag(svhg, 4));
    svu[i * p.stride] = half(diag(svhu, 16) * diag(suhd, 32));
}

// Both rotations use the same activation load. Padding never reads x.
kernel void glimmer_ane_pack_x_dual(
    const device ushort *x [[buffer(0)]],
    const device ushort *suhg [[buffer(1)]], const device ushort *suhu [[buffer(2)]],
    device char4 *xg [[buffer(3)]], device char4 *xu [[buffer(4)]],
    device float *xsg [[buffer(5)]], device float *xsu [[buffer(6)]],
    device half *txg [[buffer(7)]], device half *txu [[buffer(8)]],
    constant Params &p [[buffer(9)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const bool split = p.flags & 128;
    const uint width = p.h / 4;
    if (row >= p.m) {
        if (!tid && split) txg[row] = txu[row] = half(0);
        if (split || row < ((p.m + 63u) & ~63u)) {
            for (uint k = tid; k < width; k += 512)
                xg[row * width + k] = xu[row * width + k] = char4(0);
        }
        return;
    }
    float4 gate[4], up[4];
    float2 vmax = float2(1e-4f);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint k = tid + 512 * j;
        if (k >= width) break;
        const float4 v = load_value(x, row * width + k, p.flags & 1);
        gate[j] = fwht128(v * load_diag(suhg, k, p.flags & 2), lane);
        up[j] = fwht128(v * load_diag(suhu, k, p.flags & 8), lane);
        vmax = max(vmax, float2(amax4(gate[j]), amax4(up[j])));
    }
    threadgroup float2 maxima[16];
    vmax = float2(simd_max(vmax.x), simd_max(vmax.y));
    if (!lane) maxima[sg] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 pair = maxima[lane & 15];
    const float2 scale = float2(simd_max(pair.x), simd_max(pair.y)) / 127.0f;
    if (!tid) {
        xsg[row] = scale.x;
        xsu[row] = scale.y;
        if (split) {
            txg[row] = half(scale.x * (peak(p.rg) * (16384.0f / 127.0f)));
            txu[row] = half(scale.y * (peak(p.ru) * (16384.0f / 127.0f)));
        }
    }
    const float2 inv = 1.0f / scale;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const uint k = tid + 512 * j;
        if (k >= width) break;
        xg[row * width + k] = quantize4(gate[j], inv.x);
        xu[row * width + k] = quantize4(up[j], inv.y);
    }
}

// One NAX output row covers a complete STQ block. Only the input rows need padding.
using NaxOp = mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(
    64, 128, static_cast<int>(dynamic_extent), false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>;
using XShape = extents<int, dynamic_extent, 64>;
using WShape = extents<int, dynamic_extent, 128>;
using XTile = tensor<device int8_t, XShape, tensor_inline>;
using WTile = tensor<device int8_t, WShape, tensor_inline>;

// Redistribute eight rows at a time. All lanes reach both barriers, including on the last tile.
template<typename Dot, typename Store>
inline void rotate_tile(thread Dot &dot, threadgroup float4 tmp[8][32],
                        uint m, uint rows, uint lane, uint sg, Store store) {
    #pragma unroll
    for (uint r0 = 0; r0 < 64; r0 += 8) {
        #pragma unroll
        for (uint16_t i = 0; i < dot.get_capacity(); i += 4) {
            // M6 distributes groups of four adjacent columns to each lane.
            uint4 r(8), c(0);
            #pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                if (i + j >= dot.get_capacity() || !dot.is_valid_element(i + j)) continue;
                const auto idx = dot.get_multidimensional_index(i + j);
                r[j] = uint(idx[1]) - r0;
                c[j] = idx[0];
            }
            if (all(r >= 8u)) continue;
            if (all(r == r.x) && !(c.x & 3) && all(c == c.x + uint4(0, 1, 2, 3))) {
                tmp[r.x][c.x / 4] = float4(dot[i], dot[i + 1], dot[i + 2], dot[i + 3]);
            } else {
                #pragma unroll
                for (uint16_t j = 0; j < 4; ++j) {
                    if (r[j] < 8) ((threadgroup float *)tmp[r[j]])[c[j]] = float(dot[i + j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint u = 0; u < 2; ++u) {
            const uint r = sg * 2 + u, row = m + r0 + r;
            if (row < rows) store(row, fwht128(tmp[r][lane], lane));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Visit eight M tiles per weight tile. Keep partial waves in row-major order.
inline uint2 tile_order(uint2 tg, constant Params &p) {
    if (p.m % 512) return tg;
    const uint i = (tg.y % 8) * (p.width / 128) + tg.x;
    return uint2(i / 8, tg.y / 8 * 8 + i % 8);
}

// Store one contiguous gate slab. The next dispatch consumes it before reuse.
kernel void glimmer_ane_fused_gate_64x128(
    device int8_t *xg [[buffer(0)]], device int8_t *wg [[buffer(1)]],
    const device float *xsg [[buffer(2)]], const device ushort *svhg [[buffer(3)]],
    device half4 *gate [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tmp[8][32];
    tg = tile_order(tg, p);
    const uint m = p.row0 + tg.y * 64, n = tg.x * 128, col = (p.start + n) / 4 + lane;
    const int k = p.h;
    const array<int64_t, 2> strides{1, k};
    NaxOp op;
    auto dot = op.template get_destination_cooperative_tensor<XTile, WTile, int32_t>();
    XTile txg(xg + m * k, XShape(k), strides);
    WTile twg(wg + n * k, WShape(k), strides);
    op.run(txg, twg, dot);
    const float4 svg = load_diag(svhg, col, p.flags & 4);
    rotate_tile(dot, tmp, m, p.m, lane, sg, [&](uint row, float4 v) {
        gate[row * (p.width / 4) + n / 4 + lane] = half4(v * (xsg[row] * (peak(p.rg) / 127.0f)) * svg);
    });
}

kernel void glimmer_ane_fused_up_swiglu_64x128(
    device int8_t *xu [[buffer(0)]], device int8_t *wu [[buffer(1)]],
    const device float *xsu [[buffer(2)]], const device ushort *svhu [[buffer(3)]],
    const device ushort *suhd [[buffer(4)]], const device half4 *gate [[buffer(5)]],
    device char4 *hidden [[buffer(6)]], device float *peaks [[buffer(7)]],
    constant Params &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tmp[8][32];
    tg = tile_order(tg, p);
    const uint m = p.row0 + tg.y * 64, n = tg.x * 128, col = (p.start + n) / 4 + lane;
    const int k = p.h;
    const array<int64_t, 2> strides{1, k};
    NaxOp op;
    auto dot = op.template get_destination_cooperative_tensor<XTile, WTile, int32_t>();
    XTile txu(xu + m * k, XShape(k), strides);
    WTile twu(wu + n * k, WShape(k), strides);
    op.run(txu, twu, dot);
    const float4 svu = load_diag(svhu, col, p.flags & 16);
    const float4 sud = load_diag(suhd, col, p.flags & 32);
    rotate_tile(dot, tmp, m, p.m, lane, sg, [&](uint row, float4 v) {
        const float4 u = v * (xsu[row] * (peak(p.ru) / 127.0f)) * svu;
        const float4 g = float4(gate[row * (p.width / 4) + n / 4 + lane]);
        const float4 act = g * (1.0f / (1.0f + fast::exp(-g))) * u;
        const float4 h = fwht128(act * sud, lane);
        const float block_peak = max(simd_max(amax4(h)), 0x1p-9f);
        hidden[row * (p.g / 4) + col] = quantize4(h, 127.0f / block_peak);
        if (!lane) peaks[row * (p.g / 128) + col / 32] = block_peak;
    });
}

// Convert block-local INT8 values to one common row scale for the down projection.
// The conversion reads and writes only the four values owned by the current lane.
kernel void glimmer_ane_quant_hidden(
    device char4 *x [[buffer(0)]], const device float *peaks [[buffer(1)]],
    device float *xs [[buffer(2)]], constant Params &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = p.g / 128;
    const uint width = p.g / 4;
    if (row >= p.m) {
        for (uint i = tid; i < width; i += 512) x[row * width + i] = char4(0);
        return;
    }
    threadgroup float maxima[16];
    float vmax = simd_max(tid < blocks ? peaks[row * blocks + tid] : 0.0f);
    if (!lane) maxima[sg] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vmax = max(simd_max(maxima[lane & 15]), 0x1p-9f);
    if (!tid) xs[row] = vmax / 127.0f;
    const float inv = 1.0f / vmax;
    for (uint i = tid; i < width; i += 512) {
        const uint idx = row * width + i;
        x[idx] = quantize4(float4(x[idx]), inv * peaks[row * blocks + i / 32]);
    }
}

kernel void glimmer_ane_fused_down_64x128(
    device int8_t *x [[buffer(0)]], device int8_t *wd [[buffer(1)]],
    const device float *dscale [[buffer(2)]], const device ushort *svhd [[buffer(3)]],
    device packed_ushort4 *y [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tmp[8][32];
    tg = tile_order(tg, p);
    const uint m = p.row0 + tg.y * 64, n = tg.x * 128, col = (p.start + n) / 4 + lane;
    // Even the maximum supported K fits in one int32 reduction (32768 * 127 * 127).
    const int k = p.g;
    const array<int64_t, 2> strides{1, k};
    XTile tx(x + m * k, XShape(k), strides);
    WTile tw(wd + n * k, WShape(k), strides);
    NaxOp op;
    auto dot = op.template get_destination_cooperative_tensor<XTile, WTile, int32_t>();
    op.run(tx, tw, dot);
    const float4 svd = load_diag(svhd, col, p.flags & 64);
    rotate_tile(dot, tmp, m, p.m, lane, sg, [&](uint row, float4 v) {
        v *= (dscale[row] * (peak(p.rd) / 127.0f)) * svd;
        y[row * (p.h / 4) + col] = packed_ushort4(encode_value(v, p.flags & 1));
    });
}

// Coalesce the reads of [H+1, bucket] before the register FWHT.
// Integer exponent tests also work under fast maths.
kernel void glimmer_ane_join_cspace(
    device ushort *y [[buffer(0)]], const device ushort *partial [[buffer(1)]],
    const device ushort *svhd [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
    constant Params &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half tile[128][17];
    const uint col = tg.x * 128, row = tg.y * 16;
    const uint token = row + (tid & 15);
    bool fault = false;
    for (uint c = tid / 16; c < 128; c += 8) {
        ushort bits = partial[(col + c) * p.stride + token];
        if ((p.flags & 256) && !token && !(col + c)) bits = 0x7e00;
        fault = fault || (bits & 0x7c00) == 0x7c00;
        tile[c][tid & 15] = as_type<half>(bits);
    }
    fault = fault && token < p.m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = lane * 4, k = col / 4 + lane;
    const bool f16 = p.flags & 1;
    const ushort mask = f16 ? 0x7c00 : 0x7f80;
    const float4 scale = load_diag(svhd, k, p.flags & 64) * (peak(p.rd) * (128.0f / 127.0f));
    for (uint t = sg; t < 16 && row + t < p.m; t += 4) {
        const ushort bits = partial[p.h * p.stride + row + t];
        fault = fault || (bits & 0x7c00) == 0x7c00;
        const float4 dc(tile[c][t], tile[c + 1][t], tile[c + 2][t], tile[c + 3][t]);
        const float4 add = fwht128(dc, lane) * float(as_type<half>(bits)) * scale;
        const uint i = (row + t) * (p.h / 4) + k;
        const ushort4 out = encode_value(load_value(y, i, f16) + add, f16);
        fault = fault || any((out & mask) == mask);
        ((device packed_ushort4 *)y)[i] = packed_ushort4(out);
    }
    if (fault) atomic_store_explicit(status, 1u, memory_order_relaxed);
}
)MSL";
} // namespace

@protocol GlimmerDevice
+ (BOOL)hasANE;
+ (unsigned)numANEs;
+ (unsigned)numANECores;
+ (NSString *)aneArchitectureType;
@end

namespace {
Framework::Framework() {
    static void *handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/"
                                 "AppleNeuralEngine", RTLD_LOCAL | RTLD_NOW);
    if (!handle) fail("AppleNeuralEngine.framework is unavailable");
    Class<GlimmerDevice> device = resolve("_ANEDeviceInfo", {
        {"+hasANE", "B@:"}, {"+numANEs", "I@:"}, {"+numANECores", "I@:"}, {"+aneArchitectureType", "@@:"}
    });
    info.has_ane = [device hasANE];
    info.num_anes = [device numANEs];
    info.num_ane_cores = [device numANECores];
    NSString *arch = [device aneArchitectureType];
    if (arch) snprintf(info.arch_type, sizeof(info.arch_type), "%s", arch.UTF8String);
    model = resolve("_ANEModel", {{"+modelAtURL:key:", "@@:@@"}, {"-modelAttributes", "@@:"}});
    Class<GlimmerClient> cls = resolve("_ANEClient", {
        {"+sharedConnection", "@@:"}, {"-compiledModelExistsFor:", "B@:@"}, {"-purgeCompiledModel:", "v@:@"},
        {"-compileModel:options:qos:error:", "B@:@@I^@"}, {"-loadModel:options:qos:error:", "B@:@@I^@"},
        {"-unloadModel:options:qos:error:", "B@:@@I^@"},
        {"-evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"}
    });
    surface = resolve("_ANEIOSurfaceObject", {{"+objectWithIOSurface:", "@@:^{__IOSurface=}"}});
    request = resolve("_ANERequest", {
        {"+requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"
         "sharedEvents:transactionHandle:", "@@:@@@@@@@@@"},
        {"-setCompletionHandler:", "v@:@?"}
    });
    events = resolve("_ANESharedEvents", {{"+sharedEventsWithSignalEvents:waitEvents:", "@@:@@"}});
    signal = resolve("_ANESharedSignalEvent", {{"+signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"}});
    wait = resolve("_ANESharedWaitEvent", {{"+waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"}});
    if (!info.has_ane || !info.num_anes || !info.num_ane_cores) fail("No Neural Engine");
    client = [cls sharedConnection];
    if (![(id)client isKindOfClass:cls]) fail("No ANE connection");
    info.available = 1;
}

// Unblocked W8A8 projections. Segment only the reduction axis to stay in SRAM.
string Program::procedure(uint32_t m) const {
    string args, body;
    auto dims = [](uint32_t rows, uint32_t cols, uint32_t groups = 1) {
        return "[1, " + to_string(groups) + ", " + to_string(rows) + ", " + to_string(cols) + "]";
    };
    auto emit = [&](string name, uint32_t rows, uint32_t cols, string expr,
                    string type = "fp16", uint32_t groups = 1) {
        body += "        tensor<" + type + ", " + dims(rows, cols, groups) + "> " + name + " = " + expr + ";\n";
    };
    for (auto &[name, s] : surfaces) {
        if (name == "y") continue;
        if (!args.empty()) args += ", ";
        args += s.buffer_type(m) + " " + name;
        emit(name + "_t", s.height(m), s.width(m), "tensor_buffer_to_tensor<ios17>(input = " + name + ")", s.type());
        if (s.bytes == 1)
            emit(name + "_d", s.height(m), s.width(m), "dequantize(input = " + name + "_t, scale = fp16(0x1p-7))");
    }
    emit("h128", 128, 128, R"(const()[name = string("h128"), val = tensor<fp16, [1, 1, 128, 128]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))])");
    auto matmul = [](string x, string y, bool transpose = false) {
        return "matmul(transpose_x = bool(false), transpose_y = bool(" + string(transpose ? "true" : "false") +
               "), x = " + x + ", y = " + y + ")";
    };
    auto rotate = [&](string src, string dst) {
        auto reshape = [](string x, string shape) {
            return "reshape(x = " + x + ", shape = tensor<int32, [4]>(" + shape + "))";
        };
        emit(dst + "_r", 128, m, reshape(src, dims(128, m, a / 128)), "fp16", a / 128);
        emit(dst + "_h", 128, m, matmul("h128", dst + "_r"), "fp16", a / 128);
        emit(dst, a, m, reshape(dst + "_h", dims(a, m)));
    };
    auto project = [&](string p, uint32_t k, uint32_t n) {
        string sum;
        for (uint32_t i = 0; i < k; i += kSegment) {
            auto j = to_string(i / kSegment);
            string x = "x" + p + j + "_d";
            uint32_t len = std::min(kSegment, k - i);
            if (p == "d") {
                emit(x, len, m, "slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, " + to_string(i) +
                     ", 0]), size = tensor<int32, [4]>(" + dims(len, m) + "))");
            } else if (h <= kSegment) {
                x = "x" + p + "_d";
            } else {
                emit(x, m, len, "slice_by_size(x = x" + p + "_d, begin = tensor<int32, [4]>([0, 0, 0, " + to_string(i) +
                     "]), size = tensor<int32, [4]>(" + dims(m, len) + "))");
            }
            auto term = p + "m" + j;
            emit(term, n, m, matmul("w" + p + j + "_d", x, p != "d"));
            if (!i) sum = term;
            else {
                auto next = p + "a" + j;
                emit(next, n, m, "add(x = " + sum + ", y = " + term + ")");
                sum = next;
            }
        }
        return sum;
    };
    for (string p : {"g", "u"}) {
        rotate(project(p, h, a), p + "h");
        emit(p + "v", a, m, "mul(x = " + p + "h, y = sv" + p + "_t)");
        emit(p, a, m, "mul(x = " + p + "v, y = tx" + p + "_t)");
    }
    emit("ghalf", a, m, "mul(x = g, y = fp16(0x1p-1))");
    emit("gt", a, m, "tanh(x = ghalf)");
    emit("gt1", a, m, "add(x = gt, y = fp16(0x1p+0))");
    emit("silu", a, m, "mul(x = ghalf, y = gt1)");
    emit("act", a, m, "mul(x = silu, y = u)");
    rotate("act", "hr");
    emit("hab", a, m, "abs(x = hr)");
    emit("hpeak", 1, m, "reduce_max(x = hab, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
    emit("hflr", 1, m, "maximum(x = hpeak, y = fp16(0x1p-9))");
    emit("hinv", 1, m, "real_div(x = fp16(0x1.fcp+6), y = hflr)");
    emit("hs", a, m, "mul(x = hr, y = hinv)");
    emit("hq", a, m, "quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))", "int8");
    emit("hd", a, m, "dequantize(input = hq, scale = fp16(0x1p-7))");
    // 128/127 rounded to fp16. The join restores the other 128/127 and PEAK_d.
    emit("hscale", 1, m, "mul(x = hflr, y = fp16(0x1.02p+0))");
    emit("yt", h + 1, m, "concat(axis = int32(2), interleave = bool(false), values = (" +
         project("d", a, h) + ", hscale))");
    auto &y = surfaces.at("y");
    body += "        " + y.buffer_type(m) + " y = tensor_to_tensor_buffer<ios17>(input = yt, "
            "interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" +
            y.strides(m) + "));\n";
    return "    func ffn_" + to_string(m) + "<ios18>(" + args + ") {\n" + body + "    } -> (y);\n";
}

NSData *hadamard_blob() {
    constexpr uint64_t bytes = 128 * 128 * sizeof(_Float16);
    auto data = [NSMutableData dataWithLength:128 + bytes];
    auto header = static_cast<uint32_t *>(data.mutableBytes);
    header[0] = 1;
    header[1] = 2;
    header[16] = 0xdeadbeef;
    header[17] = 1; // fp16
    header[18] = bytes;
    header[20] = 128;
    auto values = reinterpret_cast<_Float16 *>(header + 32);
    for (unsigned i = 0; i < 128; ++i)
        for (unsigned j = 0; j < 128; ++j)
            values[i * 128 + j] = (std::popcount(i & j) & 1 ? -1 : 1) * 0.08838834764831845f;
    return data;
}

void Program::load(const char *directory, GlimmerAneStats &stats) {
    string mil = "program(1.3)\n{\n";
    for (uint32_t m = 512; m <= max_rows; m *= 2) mil += procedure(m);
    mil += "}\n";
    NSData *source = [NSData dataWithBytes:mil.data() length:mil.size()];
    NSData *weights = hadamard_blob();
    uint64_t hash = 14695981039346656037ULL;
    for (NSData *part in @[source, weights]) {
        auto bytes = static_cast<const uint8_t *>(part.bytes);
        for (size_t i = 0; i < part.length; ++i) hash = (hash ^ bytes[i]) * 1099511628211ULL;
    }
    NSString *key = [NSString stringWithFormat:@"glimmer_%016llx", (unsigned long long)hash];
    NSString *base = directory && *directory ? @(directory) : @"~/.cache/lamq6/ane_cache";
    NSURL *url = [NSURL fileURLWithPath:[base.stringByExpandingTildeInPath stringByAppendingPathComponent:key]
                            isDirectory:YES];
    NSError *err = nil;
    if (![NSFileManager.defaultManager createDirectoryAtURL:url withIntermediateDirectories:YES
                                                attributes:nil error:&err]) fail("ANE cache", err);
    auto store = [&](NSString *name, NSData *data) {
        NSURL *path = [url URLByAppendingPathComponent:name];
        if (![data isEqualToData:[NSData dataWithContentsOfURL:path]] &&
            ![data writeToURL:path options:NSDataWritingAtomic error:&err]) fail("ANE cache write", err);
    };
    store(@"model.mil", source);
    store(@"weights.bin", weights);
    model = [api().model modelAtURL:url key:key];
    if (!model) fail("Cannot create ANE model");
    auto client = api().client;
    bool cached = [client compiledModelExistsFor:model];
    for (;;) {
        if (!cached) {
            auto start = now_ms();
            NSDictionary *options = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
            if (![client compileModel:model options:options qos:kQos error:&err]) fail("ANE compile", err);
            stats.compile_ms = now_ms() - start;
        }
        auto start = now_ms();
        if ([client loadModel:model options:@{} qos:kQos error:&err]) {
            loaded = true;
            stats.load_ms = now_ms() - start;
            break;
        }
        if (!cached) fail("ANE load", err);
        [client purgeCompiledModel:model];
        cached = false;
    }
    bind();
}

void Program::bind() {
    NSDictionary *desc = [model modelAttributes][@"ANEFModelDescription"];
    NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
    NSArray *names = desc[@"kANEFModelInputSymbolsArrayKey"];
    for (uint32_t m = 512; m <= max_rows; m *= 2) {
        NSNumber *index = ids[[NSString stringWithFormat:@"ffn_%u", m]];
        NSDictionary *entry = nil;
        for (NSDictionary *candidate in desc[@"ANEFModelProcedures"])
            if ([index isEqual:candidate[@"ANEFModelProcedureID"]]) entry = candidate;
        NSArray *inputs = entry[@"ANEFModelInputSymbolIndexArray"];
        NSArray *outputs = entry[@"ANEFModelOutputSymbolIndexArray"];
        if (!entry || outputs.count != 1 || inputs.count + 1 != surfaces.size())
            fail("Invalid ANE procedure metadata");
        NSMutableArray *objects = [NSMutableArray array];
        for (NSNumber *slot in inputs) {
            if (slot.unsignedIntegerValue >= names.count) fail("Invalid ANE input symbol");
            NSString *name = names[slot.unsignedIntegerValue];
            auto it = surfaces.find(name.UTF8String);
            if (it == surfaces.end() || it->first == "y") fail("Invalid ANE input name");
            [objects addObject:it->second.object];
        }
        functions[m] = {index, objects, inputs, @[surfaces.at("y").object], outputs};
    }
}
} // namespace

namespace {
// The host joins both producers. Metal never waits for an ANE signal.
// The service block and callback retain the program, not the context or MLX storage.
struct Job {
    using Clock = std::chrono::steady_clock;
    std::mutex mu;
    std::condition_variable changed;
    Event event;
    uint64_t ready, done;
    Clock::time_point deadline;
    bool returned = false, reported = false, accepted = false, late = false;
    const char *failure = nullptr;
    double finished = 0;

    Job(Event ev, uint64_t value, uint32_t timeout)
        : event(ev), ready(value), done(value + 1),
          deadline(Clock::now() + std::chrono::milliseconds(timeout)) {}

    void complete(bool success) {
        std::lock_guard lock(mu);
        if (reported) return;
        reported = true;
        late |= Clock::now() > deadline;
        finished = now_ms();
        if (!success) failure = "ANE completion reported failure";
        changed.notify_all();
    }

    void submitted(bool ok) {
        std::lock_guard lock(mu);
        returned = true;
        late |= Clock::now() > deadline;
        accepted = ok;
        if (!ok) {
            reported = true;
            failure = "ANE evaluateWithModel failed";
        }
        changed.notify_all();
    }

    // Use one deadline for submission, the callback and the shared event.
    const char *wait(GlimmerAneStats &stats, double started) {
        std::unique_lock lock(mu);
        if (changed.wait_until(lock, deadline, [&] { return returned && reported; }) && !late) {
            if (failure) return failure;
            auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (event.signaledValue >= done || (left > 0 && [event waitUntilSignaledValue:done timeoutMS:left])) {
                stats.last_ane_ms += std::max(0.0, finished - started);
                return nullptr;
            }
        }
        ++stats.watchdog_trips;
        return "ANE watchdog timeout";
    }

    bool reusable() {
        std::lock_guard lock(mu);
        return returned && reported && (!accepted || failure || event.signaledValue >= done);
    }
};

void evaluate(std::shared_ptr<Job> job, std::shared_ptr<Program> program, uint32_t bucket,
              uint32_t fault, dispatch_queue_t queue) {
    if (fault == 1) {
        // Exercise a lost completion event without an outstanding request.
        std::lock_guard guard(job->mu);
        job->returned = job->reported = true;
        return;
    }
    dispatch_async(queue, ^{
        @autoreleasepool {
            bool accepted = false;
            @try {
                const auto &f = api();
                const auto &b = program->functions.at(bucket);
                id signal = [f.signal signalEventWithValue:job->done symbolIndex:0 eventType:0 sharedEvent:job->event];
                id wait = [f.wait waitEventWithValue:job->ready sharedEvent:job->event eventType:0];
                id events = signal && wait ? [f.events sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]] : nil;
                id<GlimmerRequest> req = events ?
                    [f.request requestWithInputs:b.inputs inputIndices:b.input_indices
                                         outputs:b.outputs outputIndices:b.output_indices
                                   weightsBuffer:nil perfStats:nil procedureIndex:b.index
                                    sharedEvents:events transactionHandle:nil] : nil;
                if (req) {
                    [req setCompletionHandler:^(BOOL success, NSError *) {
                        (void)program;
                        job->complete(success);
                    }];
                    NSError *err = nil;
                    accepted = fault != 2 && [f.client evaluateWithModel:program->model options:@{}
                                                                 request:req qos:kQos error:&err];
                }
            } @catch (NSException *) {}
            job->submitted(accepted);
        }
    });
}
} // namespace

struct GlimmerAneContext {
    mutable std::mutex mu;
    LamqMetalContext *metal;
    GlimmerAneConfig cfg;
    GlimmerAneStats stats{};
    uint32_t stride = sizeof(GlimmerProjection);
    std::shared_ptr<Program> program;
    std::shared_ptr<Job> last_job;
    dispatch_queue_t service;
    Event event;
    uint64_t value = 0;
    Buffer status, scratch;
    std::unordered_map<LamqDynKey, LamqBufRef, LamqDynKeyHash> mappings;

    size_t fixed_bytes() const { return kPage + metal->uniform_cap; }
    size_t scratch_limit = 0, replay_limit = 0;

    // The native prefill caller has a faster GPU path for sparsely filled ANE buckets.
    // Explicit standalone calls still support every positive row count.
    bool prefer_native(uint32_t m) const {
        if (cfg.hidden_size != 6656 || cfg.inter_size != 19968 || cfg.ane_channels != 11008 ||
            m > cfg.max_rows || std::strcmp(api().info.arch_type, "h18g")) return false;
        if (m <= 512) return m <= 384;
        if (m <= 1024) return m <= 768;
        return m <= 1152;
    }

    GlimmerAneContext(LamqMetalContext *ctx, const GlimmerAneConfig &config) : metal(ctx), cfg(config) {
        auto dev = ctx->device;
        stats.ane_channels = cfg.ane_channels;
        stats.gpu_channels = cfg.inter_size - cfg.ane_channels;
        if (!cfg.watchdog_ms) cfg.watchdog_ms = kWatchdogMs;
        event = [dev newSharedEvent];
        status = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, kQos, 0);
        service = dispatch_queue_create("lamq6.glimmer.ane.evaluate", attr);
        if (!service || !status || ![event respondsToSelector:NSSelectorFromString(@"eventPort")])
            fail("Metal cannot share events with ANE");
        // Reserve an independent GPU replay, even with all ANE surfaces quarantined.
        Arena recovery(64, cfg.hidden_size, cfg.inter_size, Path::Replay, 0, 0);
        Arena gpu(64, cfg.hidden_size, cfg.inter_size, Path::Gpu, 0, 0);
        size_t reserved = fixed_bytes() + std::max(recovery.bytes, gpu.bytes);
        if (reserved >= kMaxBytes) fail("Glimmer ANE workspace exceeds 350 MB");
        program = std::make_shared<Program>(dev, cfg, stats, kMaxBytes - reserved);
        size_t base = stats.surface_bytes + fixed_bytes();
        scratch_limit = kMaxBytes - base;
        replay_limit = base + recovery.bytes <= kPreferredBytes ? kPreferredBytes - base : scratch_limit;
        program->load(cfg.cache_dir, stats);
        cfg.cache_dir = nullptr;
    }

    LamqBufRef wrap(LamqPtrView view, bool cache = false) {
        LamqDynKey key{view.ptr, view.nbytes};
        if (cache) {
            auto it = mappings.find(key);
            if (it != mappings.end()) return it->second;
        }
        auto ref = metal->wrap_fresh(view, false);
        if (!ref.buf) fail("Cannot wrap MLX storage");
        if (cache) mappings.emplace(key, ref);
        return ref;
    }
};

int glimmer_ane_probe_hardware(GlimmerAneHardwareInfo *out) {
    if (!out) return -1;
    @autoreleasepool {
        try {
            *out = checked([] { return api().info; });
        } catch (const std::exception &e) {
            *out = {};
            snprintf(out->unavailable_reason, sizeof(out->unavailable_reason), "%s", e.what());
        }
    }
    return 0;
}

GlimmerAneContext *glimmer_ane_create(LamqMetalContext *ctx, const GlimmerAneConfig *cfg,
                                     char *err_buf, size_t err_cap) {
    if (err_buf && err_cap) *err_buf = 0;
    @autoreleasepool {
        try {
            return checked([&] {
                if (!cfg || !ctx || !ctx->supports_metal4) fail("Metal 4 required");
                auto h = cfg->hidden_size, i = cfg->inter_size, a = cfg->ane_channels, m = cfg->max_rows;
                if (!h || !a || (h | i | a) % 128 || h > 7680 || i > 32768 || a > 16384 || a >= i ||
                    (m != 512 && m != 1024 && m != 2048) || cfg->fault_mode > 3 || cfg->watchdog_ms > kWatchdogMs)
                    fail("Invalid Glimmer ANE configuration");
                (void)api();
                std::lock_guard lock(ctx->mu);
                string error;
                if (ctx->compile_source("glimmer_ane", kMetalSource, error)) fail(error);
                return new GlimmerAneContext(ctx, *cfg);
            });
        } catch (const std::exception &e) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "%s", e.what());
            return nullptr;
        }
    }
}

void glimmer_ane_destroy(GlimmerAneContext *ane) {
    if (!ane) return;
    @autoreleasepool { delete ane; }
}

uint64_t glimmer_ane_scratch_bytes(const GlimmerAneContext *ane) {
    if (!ane) return 0;
    std::lock_guard lock(ane->mu);
    return ane->fixed_bytes() + ane->scratch.length;
}

int glimmer_ane_get_stats(const GlimmerAneContext *ane, GlimmerAneStats *out) {
    if (!ane || !out) return -1;
    std::lock_guard lock(ane->mu);
    *out = ane->stats;
    return 0;
}

void glimmer_ane_set_fault_mode(GlimmerAneContext *ane, uint32_t mode, uint32_t ms) {
    if (!ane || mode > 3) return;
    std::lock_guard lock(ane->mu);
    ane->cfg.fault_mode = mode;
    ane->cfg.watchdog_ms = ms ? std::min(ms, kWatchdogMs) : kWatchdogMs;
}

void glimmer_ane_reset_breaker(GlimmerAneContext *ane) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    if (ane->last_job && !ane->last_job->reusable()) return;
    ane->last_job.reset();
    ane->stats.retired = 0;
    ane->stats.retire_reason[0] = 0;
}

void glimmer_ane_suspend_residency(GlimmerAneContext *ane) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    ane->mappings.clear();
    ane->scratch = nil;
}

void glimmer_ane_set_prefill_proj_stride(GlimmerAneContext *ane, uint32_t stride) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    ane->stride = stride ? stride : sizeof(GlimmerProjection);
}

void *glimmer_ane_prefill_hook_ptr(void) {
    return reinterpret_cast<void *>(&glimmer_ane_prefill_hook);
}

namespace {
struct Params {
    uint32_t m, h, g, flags;
    uint32_t rg, ru, rd, stride;
    uint32_t start, width, k, total_k, k0, row0;
};

struct Weight {
    LamqBufRef w, suh, svh;
    id<MTLComputePipelineState> unpack;
};

LamqBufRef at(Buffer b, size_t offset = 0) { return {b, offset, b.length - offset}; }
LamqBufRef advance(LamqBufRef b, size_t bytes) { return {b.buf, b.offset + bytes, b.length - bytes}; }

// Commit with feedback so stage timings and failures come from Metal, not CPU encode times.
struct Submission : LamqMtl4Pass {
    struct Feedback {
        dispatch_semaphore_t complete = dispatch_semaphore_create(0);
        bool ok = false;
        double duration = 0, finished = 0;
    };
    std::shared_ptr<Feedback> result = std::make_shared<Feedback>();
    bool pending = false;

    enum Stage { Pack, Split, Standalone };
    Submission(LamqMetalContext *c, Stage stage) {
        bool ok = stage == Pack ? begin_aux(c) : stage == Split ? begin_chained(c, 0) : begin(c);
        if (!ok || !use_mtl4) {
            discard();
            fail("Cannot start Glimmer Metal 4 pass");
        }
    }

    void send(Event event = nil, uint64_t value = 0) {
        if (@available(macOS 26.0, *)) {
            auto feedback = result;
            MTL4CommitOptions *options = [MTL4CommitOptions new];
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> report) {
                feedback->duration = (report.GPUEndTime - report.GPUStartTime) * 1000.0;
                feedback->finished = now_ms();
                feedback->ok = report.error == nil;
                dispatch_semaphore_signal(feedback->complete);
            }];
            ctx->commit_residency_sets();
            [(id<MTL4ComputeCommandEncoder>)enc4_obj endEncoding];
            enc4_obj = nil;
            auto cb = (id<MTL4CommandBuffer>)(use_aux_cb ? ctx->cb4_aux_obj : ctx->cb4_obj);
            [cb endCommandBuffer];
            auto q = (id<MTL4CommandQueue>)ctx->queue4_obj;
            id<MTL4CommandBuffer> buffers[] = {cb};
            [q commit:buffers count:1 options:options];
            pending = true;
            if (event) [q signalEvent:event value:value];
        }
    }

    bool finish(double &duration) {
        if (!pending) return false;
        pending = false;
        if (dispatch_semaphore_wait(result->complete, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)))
            fail("Metal 4 completion timeout");
        duration += result->duration;
        return result->ok;
    }

    ~Submission() {
        if (pending) dispatch_semaphore_wait(result->complete, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
        else if (enc4_obj) discard();
    }
};

struct Kernels {
    GlimmerAneContext &ane;
    Weight weights[3];
    Params base{};
    LamqBufRef x, y;
    LamqBufRef packed[2], hidden;
    Submission *pass = nullptr;

    Kernels(GlimmerAneContext &a, const GlimmerAneStqProj *proj, uint32_t f16, bool session)
        : ane(a) {
        base.h = a.cfg.hidden_size;
        base.flags = f16;
        base.rg = proj[0].rate;
        base.ru = proj[1].rate;
        base.rd = proj[2].rate;
        for (unsigned j = 0; j < 3; ++j) {
            const auto &p = proj[j];
            base.flags |= (p.suh_is_f32 | (p.svh_is_f32 << 1)) << (1 + 2 * j);
            auto name = "glimmer_ane_stq_unpack_" + to_string(p.rate);
            weights[j] = {a.wrap(p.trellis, session), a.wrap(p.suh, session), a.wrap(p.svh, session),
                          a.metal->pso(name.c_str())};
        }
    }

    ~Kernels() { ane.metal->clear_dynamic_maps(); }

    void barrier() { pass->barrier(); }

    void run(id<MTLComputePipelineState> kernel, const Params &p, size_t nx, size_t ny,
             std::initializer_list<LamqBufRef> args, size_t threads = 128, size_t threads_y = 1) {
        if (!kernel) fail("Missing Glimmer ANE kernel");
        pass->set_pso(kernel);
        NSUInteger idx = 0;
        for (const auto &b : args) {
            ane.metal->ensure_resident_dynamic(b.buf);
            pass->set_buf(idx++, b);
        }
        pass->set_bytes(idx, &p, sizeof(p));
        pass->dispatch_tgs(MTLSizeMake(nx, ny, 1), MTLSizeMake(threads, threads_y, 1));
    }
    void run(const char *name, const Params &p, size_t nx, size_t ny,
             std::initializer_list<LamqBufRef> args, size_t threads = 128, size_t threads_y = 1) {
        run(ane.metal->pso(name), p, nx, ny, args, threads, threads_y);
    }

    void unpack(unsigned j, Params p, LamqBufRef out) {
        p.stride = p.k;
        p.total_k = j == 2 ? ane.cfg.inter_size : p.h;
        run(weights[j].unpack, p, p.k / 128, p.width / 32, {weights[j].w, out});
    }

    void pack(Params p, const Arena &sc, bool split) {
        auto &surfaces = ane.program->surfaces;
        auto b = ane.scratch;
        auto surface = [&](const string &name) {
            return at(split ? surfaces.at(name).buffer : ane.status);
        };
        auto &[gate, up, down] = weights;
        if (ane.stats.retired) {
            packed[0] = at(b, sc.packed);
            packed[1] = advance(packed[0], sc.rows * p.h);
        } else {
            packed[0] = at(surfaces.at("xg").buffer);
            packed[1] = at(surfaces.at("xu").buffer);
        }
        run("glimmer_ane_pack_x_dual", p, split ? p.stride : sc.rows, 1,
            {x, gate.suh, up.suh, packed[0], packed[1], at(b, sc.scale[0]), at(b, sc.scale[1]),
             surface("txg"), surface("txu")}, 512);
        if (!split) {
            barrier();
            return;
        }

        const auto a = ane.cfg.ane_channels;
        p.start = p.g;
        p.width = a;
        p.stride = surfaces.at("svg").stride(p.m);
        run("glimmer_ane_pack_diag", p, a / 128, 1,
            {gate.svh, up.svh, down.suh, surface("svg"), surface("svu")});
        for (p.k0 = 0; p.k0 < p.h; p.k0 += kSegment) {
            auto j = to_string(p.k0 / kSegment);
            p.k = std::min(kSegment, p.h - p.k0);
            unpack(0, p, surface("wg" + j));
            unpack(1, p, surface("wu" + j));
        }
        p.start = 0;
        p.width = p.h;
        for (uint32_t i = 0; i < a; i += kSegment) {
            p.k0 = p.g + i;
            p.k = std::min(kSegment, a - i);
            unpack(2, p, surface("wd" + to_string(i / kSegment)));
        }
    }

    // Split 2048 rows into two dispatches. Each full slab then launches 48 threadgroups.
    void project(const char *name, Params p, const Arena &sc, std::initializer_list<LamqBufRef> args) {
        const uint32_t rows = sc.rows == 2048 ? 1024 : sc.rows;
        for (p.row0 = 0; p.row0 < sc.rows; p.row0 += rows) {
            if (p.row0) barrier();
            run(name, p, p.width / 128, rows / 64, args);
        }
    }

    void gate_up(Params p, const Arena &sc) {
        auto b = ane.scratch;
        // Reuse the output before down, without touching padding or neighbouring rows.
        auto gate = sc.use_output ? advance(y, sc.output_pad) : at(b, sc.temp);
        auto wg = advance(gate, sc.gate_bytes);
        auto wu = advance(wg, sc.overlap ? sc.gate_width * p.h : 0);
        p.k = p.h;
        for (p.start = 0; p.start < p.g; p.start += sc.gate_width) {
            p.width = std::min(sc.gate_width, p.g - p.start);
            // A single weight slot reduces cache pressure while the ANE streams its own weights.
            if (p.start && !sc.overlap) barrier();
            unpack(0, p, wg);
            barrier();
            project("glimmer_ane_fused_gate_64x128", p, sc,
                    {packed[0], wg, at(b, sc.scale[0]), weights[0].svh, gate});
            if (!sc.overlap) barrier();
            unpack(1, p, wu);
            barrier();
            project("glimmer_ane_fused_up_swiglu_64x128", p, sc,
                    {packed[1], wu, at(b, sc.scale[1]), weights[1].svh, weights[2].suh, gate, hidden, at(b, sc.peaks)});
        }
        barrier();
        run("glimmer_ane_quant_hidden", p, sc.rows, 1, {hidden, at(b, sc.peaks), at(b, sc.dscale)}, 512);
        barrier();
    }

    void down(Params p, const Arena &sc) {
        auto b = ane.scratch;
        auto wd = at(b, sc.peaks);
        p.k = p.g;
        for (p.start = 0; p.start < p.h; p.start += sc.down_width) {
            p.width = std::min(sc.down_width, p.h - p.start);
            if (p.start) barrier();
            unpack(2, p, wd);
            barrier();
            project("glimmer_ane_fused_down_64x128", p, sc,
                    {hidden, wd, at(b, sc.dscale), weights[2].svh, y});
        }
    }

    void gpu(Params p, const Arena &sc) {
        hidden = at(sc.borrow_hidden ? ane.program->surfaces.at("wg0").buffer : ane.scratch);
        gate_up(p, sc);
        down(p, sc);
    }

    void join(Params p) {
        run("glimmer_ane_join_cspace", p, p.h / 128, (p.m + 15) / 16,
            {y, at(ane.program->surfaces.at("y").buffer), weights[2].svh, at(ane.status)});
    }
};

bool retire(GlimmerAneStats &stats, const char *reason) {
    stats.retired = 1;
    snprintf(stats.retire_reason, sizeof(stats.retire_reason), "%s", reason);
    return false;
}

bool run_chunk(Kernels &k, uint32_t m, bool split, const Arena &sc) {
    auto &ane = k.ane;
    auto &stats = ane.stats;
    Params p = k.base;
    p.m = m;
    p.g = split ? stats.gpu_channels : ane.cfg.inter_size;
    p.stride = ane.program->functions.lower_bound(m)->first;
    if (split) p.flags |= 128 | (ane.cfg.fault_mode == 3 ? 256 : 0);
    if (ane.scratch.length < sc.bytes) {
        // Drop the previous chunk's strong references before growing the arena.
        k.packed[0] = k.packed[1] = k.hidden = {};
        ane.metal->clear_dynamic_maps();
        ane.scratch = nil;
        ane.scratch = [ane.metal->device newBufferWithLength:sc.bytes options:MTLResourceStorageModePrivate];
        if (!ane.scratch) fail("Cannot allocate Glimmer GPU scratch");
    }
    if (!split) {
        Submission gpu(ane.metal, Submission::Standalone);
        k.pass = &gpu;
        k.pack(p, sc, false);
        k.gpu(p, sc);
        gpu.send();
        if (!gpu.finish(stats.last_gpu_ms)) fail("GPU FFN failed");
        return true;
    }

    auto status = static_cast<uint32_t *>(ane.status.contents);
    *status = 0;
    Submission pack(ane.metal, Submission::Pack);
    k.pass = &pack;
    k.pack(p, sc, true);
    auto job = std::make_shared<Job>(ane.event, ane.value + 1, ane.cfg.watchdog_ms);
    ane.value = job->done;
    ane.last_job = job;
    pack.send(job->event, job->ready);
    evaluate(job, ane.program, p.stride, ane.cfg.fault_mode, ane.service);

    // Encode the independent GPU projection while Metal prepares the surfaces.
    Submission gpu(ane.metal, Submission::Split);
    k.pass = &gpu;
    k.gpu(p, sc);
    if (!pack.finish(stats.last_unpack_ms)) return retire(stats, "GPU packing failed");
    gpu.send();
    const char *error = job->wait(stats, pack.result->finished);
    if (!gpu.finish(stats.last_gpu_ms)) return retire(stats, "GPU split command failed");
    if (error) return retire(stats, error);
    ane.last_job.reset();

    Submission join(ane.metal, Submission::Standalone);
    k.pass = &join;
    k.join(p);
    join.send();
    if (!join.finish(stats.last_join_ms)) return retire(stats, "Metal join failed");
    if (*status) {
        ++stats.nonfinite_trips;
        return retire(stats, "Non-finite ANE output");
    }
    return true;
}

bool valid(const GlimmerAneConfig &cfg, const GlimmerAneStqProj *proj) {
    if (!proj) return false;
    for (unsigned i = 0; i < 3; ++i) {
        auto &p = proj[i];
        if (p.rate < 32 || p.rate > 64 || p.rate % 8 || p.suh_is_f32 > 1 || p.svh_is_f32 > 1 ||
            p.k != p.din || p.n != p.dout || p.k != (i == 2 ? cfg.inter_size : cfg.hidden_size) ||
            p.n != (i == 2 ? cfg.hidden_size : cfg.inter_size) ||
            !p.trellis.ptr || !p.suh.ptr || !p.svh.ptr || (p.trellis.ptr & 3) ||
            p.trellis.nbytes != uint64_t(p.k) * p.n * p.rate / 128 ||
            p.suh.ptr % (p.suh_is_f32 ? 4 : 2) || p.svh.ptr % (p.svh_is_f32 ? 4 : 2) ||
            p.suh.nbytes != p.k * (p.suh_is_f32 ? 4 : 2) || p.svh.nbytes != p.n * (p.svh_is_f32 ? 4 : 2))
            return false;
    }
    return true;
}

int submit(GlimmerAneContext &ane, const GlimmerAneStqProj *proj, LamqBufRef x, LamqBufRef y,
           uint32_t m, uint32_t f16, bool session, bool gpu_only) {
    double start = now_ms();
    const size_t pitch = ane.cfg.hidden_size * 2;
    if (!m || f16 > 1 || !x.buf || !y.buf || x.length < m * pitch || y.length < m * pitch ||
        (x.offset | y.offset) % 2 || x.buf.device != ane.metal->device || y.buf.device != ane.metal->device)
        return -1;
    if (x.buf == y.buf && x.offset < y.offset + m * pitch && y.offset < x.offset + m * pitch) return -1;
    Kernels k(ane, proj, f16, session);
    auto &s = ane.stats;
    // An exception after pack submission must not expose the surfaces to the next call.
    if (ane.last_job && !s.retired) retire(s, "Unfinished ANE request");
    s.last_ane_ms = s.last_unpack_ms = s.last_gpu_ms = s.last_join_ms = 0;
    auto run = [&](bool split) {
        const auto g = split ? s.gpu_channels : ane.cfg.inter_size;
        const auto path = split ? Path::Split : s.retired ? Path::Replay : Path::Gpu;
        const size_t limit = path == Path::Replay ? ane.replay_limit : ane.scratch_limit;
        const size_t idle = path == Path::Gpu ? ane.program->surfaces.at("wg0").buffer.length : 0;
        for (uint32_t row = 0; row < m;) {
            @autoreleasepool {
                k.x = advance(x, row * pitch);
                k.y = advance(y, row * pitch);
                uint32_t count = std::min(ane.cfg.max_rows, m - row);
                for (;;) {
                    Arena sc(count, ane.cfg.hidden_size, g, path, idle, k.y.offset);
                    if (sc.bytes <= limit) {
                        if (!run_chunk(k, count, split, sc)) return false;
                        row += count;
                        break;
                    }
                    // Keep tails and recovery within the same allocation limit.
                    if (count <= 64) fail("Insufficient Glimmer GPU scratch budget");
                    count = std::bit_floor(count - 1);
                }
            }
        }
        return true;
    };
    if (!gpu_only && !s.retired && run(true)) ++s.dispatches_served;
    else {
        // Rewrite every row, including earlier successful buckets, on any split fault.
        if (!gpu_only) ++s.fallback_count;
        run(false);
    }
    s.last_total_ms = now_ms() - start;
    return 0;
}

LamqBufRef activation(GlimmerAneContext &ane, GlimmerAneActivation a) {
    Buffer b = (__bridge Buffer)a.metal;
    if (b && b.device == ane.metal->device && b.contents) {
        auto offset = a.view.ptr - uintptr_t(b.contents);
        if (offset <= b.length && a.view.nbytes <= b.length - offset)
            return {b, offset, a.view.nbytes};
    }
    return ane.wrap(a.view);
}

int dispatch(GlimmerAneContext *ane, const GlimmerAneStqProj *p, GlimmerAneActivation x,
             GlimmerAneActivation y, uint32_t m, uint32_t f16, bool session, bool gpu_only) {
    if (!ane || !x.view.ptr || !y.view.ptr || !m) return -1;
    @autoreleasepool {
        try {
            std::lock_guard guard(ane->mu);
            if (!valid(ane->cfg, p)) return -1;
            auto bytes = uint64_t(m) * ane->cfg.hidden_size * 2;
            auto distance = std::max(x.view.ptr, y.view.ptr) - std::min(x.view.ptr, y.view.ptr);
            if (distance < bytes || x.view.nbytes < bytes || y.view.nbytes < bytes) return -1;
            return checked([&] {
                return submit(*ane, p, activation(*ane, x), activation(*ane, y), m, f16, session, gpu_only);
            });
        } catch (...) { return -2; }
    }
}
} // namespace

int glimmer_ane_mlp_stq(GlimmerAneContext *ane, const GlimmerAneStqProj p[3],
                        GlimmerAneActivation x, GlimmerAneActivation y, uint32_t m, uint32_t f16, uint32_t session) {
    return dispatch(ane, p, x, y, m, f16, session, false);
}

int glimmer_ane_mlp_stq_gpu_only(GlimmerAneContext *ane, const GlimmerAneStqProj p[3],
                                 GlimmerAneActivation x, GlimmerAneActivation y,
                                 uint32_t m, uint32_t f16, uint32_t session) {
    return dispatch(ane, p, x, y, m, f16, session, true);
}

int glimmer_ane_prefill_hook(LamqMetalContext *ctx, const void *opaque,
                             const GlimmerAnePrefillArgs *args, void *user_data) {
    auto ane = static_cast<GlimmerAneContext *>(user_data);
    if (!ane || !args) return -1;
    @autoreleasepool {
        try {
            // The sibling may already hold ctx->mu. Use only our own queue and mappings.
            std::lock_guard lock(ane->mu);
            if (ane->stats.retired || !opaque || args->count != 3 || !args->m || ane->prefer_native(args->m) ||
                args->hidden_size != ane->cfg.hidden_size || args->inter_size != ane->cfg.inter_size ||
                args->x_is_f16 > 1 || args->flags & ~GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY ||
                (ane->stride != 96 && ane->stride != 112)) return 1;
            GlimmerAneStqProj p[3];
            for (unsigned j = 0; j < 3; ++j) {
                GlimmerProjection proj{};
                memcpy(&proj, static_cast<const char *>(opaque) + size_t(j) * ane->stride,
                       offsetof(GlimmerProjection, second) + sizeof(LamqPtrView));
                auto &c = proj.cfg;
                if (c.m != args->m || c.x_is_f16 != args->x_is_f16) return 1;
                p[j] = {c.kind, c.k, c.n, c.din, c.dout, c.suh_is_f32, c.svh_is_f32, c.file_mask,
                        proj.weights, proj.first, proj.second};
            }
            if (!valid(ane->cfg, p)) return 1;
            if (args->flags & GLIMMER_ANE_PREFILL_FLAG_PROBE_ONLY) return 0;
            if (!ctx || !args->x_mtl_buf || !args->y_mtl_buf) return -1;
            return checked([&] {
                Buffer x = (__bridge Buffer)args->x_mtl_buf, y = (__bridge Buffer)args->y_mtl_buf;
                if (args->x_offset > x.length || args->y_offset > y.length) return -1;
                Event sync = (__bridge Event)args->sync_event;
                if (args->wait_value == UINT64_MAX || (args->wait_value && !sync)) return 1;
                if (args->wait_value && ![sync waitUntilSignaledValue:args->wait_value timeoutMS:ane->cfg.watchdog_ms]) {
                    ++ane->stats.watchdog_trips;
                    retire(ane->stats, "Prefill producer watchdog timeout");
                    return 1;
                }
                int rc = submit(*ane, p, at(x, args->x_offset), at(y, args->y_offset),
                                args->m, args->x_is_f16, false, false);
                if (!rc && args->signal_value) {
                    // submit is synchronous. Signal only after a possible full GPU replay.
                    uint64_t signal = sync ? args->wait_value + 1 : 0;
                    if (sync && sync.signaledValue < signal) sync.signaledValue = signal;
                    *args->signal_value = signal;
                }
                return rc;
            });
        } catch (...) { return -2; }
    }
}
