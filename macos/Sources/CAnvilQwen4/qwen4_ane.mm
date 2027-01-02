#import "qwen4_internal.h"

#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <sys/qos.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Resolve and verify private AppleNeuralEngine.framework ABI before sending any message.
@protocol Q4AneDevice
+ (BOOL)hasANE;
+ (unsigned)numANEs;
+ (unsigned)numANECores;
+ (NSString *)aneArchitectureType;
@end

@protocol Q4AneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end

@protocol Q4AneClient
+ (id)sharedConnection;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)compileModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)loadModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)opts qos:(unsigned)qos error:(NSError **)err;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)opts request:(id)req
                      qos:(unsigned)qos error:(NSError **)err;
@end

@protocol Q4AneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end

@protocol Q4AneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)indices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outIndices
          weightsBuffer:(id)weights perfStats:(id)stats procedureIndex:(NSNumber *)proc
           sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL, NSError *))handler;
@end

@protocol Q4AneEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)index
                 eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

namespace {

using std::string;
using std::to_string;
constexpr auto kQos = QOS_CLASS_USER_INITIATED;
constexpr uint32_t kDefaultWatchdogMs = 2000u;
constexpr uint32_t kMaxWatchdogMs = 10000u;
constexpr uint32_t kHiddenK = 2048u;
constexpr uint32_t kBucketSmall = 256u;
constexpr uint32_t kBucketLarge = 512u;
constexpr size_t kPageBytes = 16384u;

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

Class resolve_class(const char *name, std::initializer_list<std::pair<const char *, const char *>> methods) {
    Class cls = objc_lookUpClass(name);
    if (!cls) fail(string("Missing class ") + name);
    for (const auto &[method, expected] : methods) {
        SEL sel = sel_registerName(method + 1);
        Method m = (*method == '+') ? class_getClassMethod(cls, sel) : class_getInstanceMethod(cls, sel);
        const char *enc = m ? method_getTypeEncoding(m) : nullptr;
        string actual;
        if (enc) {
            for (; *enc; ++enc) {
                if (*enc < '0' || *enc > '9') actual += *enc;
            }
        }
        if (actual != expected) fail(string("Unexpected ABI for ") + name + method + ": " + actual);
    }
    return cls;
}

struct AneFramework {
    Class<Q4AneModel> model = nil;
    Class<Q4AneSurface> surface = nil;
    Class<Q4AneRequest> request = nil;
    Class<Q4AneEvents> events = nil;
    Class<Q4AneEvents> signal = nil;
    Class<Q4AneEvents> wait = nil;
    id<Q4AneClient> client = nil;
    Q4AneHardwareInfo info{};

    AneFramework() {
        static void *handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_LOCAL | RTLD_NOW
        );
        if (!handle) fail("AppleNeuralEngine.framework is unavailable");
        Class<Q4AneDevice> device = resolve_class("_ANEDeviceInfo", {
            {"+hasANE", "B@:"}, {"+numANEs", "I@:"}, {"+numANECores", "I@:"}, {"+aneArchitectureType", "@@:"}
        });
        info.has_ane = [device hasANE] ? 1u : 0u;
        info.num_anes = [device numANEs];
        info.num_ane_cores = [device numANECores];
        NSString *arch = [device aneArchitectureType];
        if (arch) std::snprintf(info.arch_type, sizeof(info.arch_type), "%s", arch.UTF8String);

        model = resolve_class("_ANEModel", {{"+modelAtURL:key:", "@@:@@"}, {"-modelAttributes", "@@:"}});
        Class<Q4AneClient> cls = resolve_class("_ANEClient", {
            {"+sharedConnection", "@@:"},
            {"-compiledModelExistsFor:", "B@:@"},
            {"-purgeCompiledModel:", "v@:@"},
            {"-compileModel:options:qos:error:", "B@:@@I^@"},
            {"-loadModel:options:qos:error:", "B@:@@I^@"},
            {"-unloadModel:options:qos:error:", "B@:@@I^@"},
            {"-evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"}
        });
        surface = resolve_class("_ANEIOSurfaceObject", {{"+objectWithIOSurface:", "@@:^{__IOSurface=}"}});
        request = resolve_class("_ANERequest", {
            {"+requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"
             "sharedEvents:transactionHandle:", "@@:@@@@@@@@@"},
            {"-setCompletionHandler:", "v@:@?"}
        });
        events = resolve_class("_ANESharedEvents", {{"+sharedEventsWithSignalEvents:waitEvents:", "@@:@@"}});
        signal = resolve_class("_ANESharedSignalEvent", {{"+signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"}});
        wait = resolve_class("_ANESharedWaitEvent", {{"+waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"}});

        if (!info.has_ane || !info.num_anes || !info.num_ane_cores) fail("No Apple Neural Engine detected");
        client = [cls sharedConnection];
        if (![(id)client isKindOfClass:cls]) fail("No Apple Neural Engine client connection");
        info.available = 1u;
    }
};

const AneFramework &ane_api() {
    static const AneFramework instance;
    return instance;
}

// 64B row-stride IOSurface zero-copy shared between Metal and ANE.
struct AneSurface {
    id<MTLBuffer> buffer = nil;
    id object = nil;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t elem_bytes = 1;
    uint32_t row_stride_elems = 0;
    size_t alloc_bytes = 0;

    static uint32_t stride_elems_for(uint32_t c, uint32_t b) {
        return static_cast<uint32_t>(lamq_align_up(size_t(c) * b, 64u) / b);
    }

    static size_t alloc_bytes_for(uint32_t r, uint32_t c, uint32_t b) {
        return lamq_align_up(size_t(lamq_align_up(size_t(c) * b, 64u)) * r, kPageBytes);
    }

    AneSurface() = default;

    AneSurface(id<MTLDevice> device, uint32_t r, uint32_t c, uint32_t b)
        : rows(r), cols(c), elem_bytes(b),
          row_stride_elems(stride_elems_for(c, b)),
          alloc_bytes(alloc_bytes_for(r, c, b)) {
        const size_t pitch = size_t(row_stride_elems) * elem_bytes;
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(c),
            (id)kIOSurfaceHeight: @(r),
            (id)kIOSurfaceBytesPerElement: @(b),
            (id)kIOSurfaceBytesPerRow: @(pitch),
            (id)kIOSurfaceAllocSize: @(alloc_bytes),
            (id)kIOSurfacePixelFormat: @(b == 1u ? 0x4c303038u : 0x4c303068u),
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surf) fail("IOSurface allocation failed");
        std::shared_ptr<void> owner(surf, [](void *p) { CFRelease(p); });
        if (IOSurfaceGetBytesPerRow(surf) != pitch || IOSurfaceGetAllocSize(surf) != alloc_bytes) {
            fail("Unexpected IOSurface stride or allocation size");
        }
        object = [ane_api().surface objectWithIOSurface:surf];
        buffer = [device newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surf)
                                           length:alloc_bytes
                                          options:MTLResourceStorageModeShared
                                      deallocator:^(void *, NSUInteger) { (void)owner; }];
        if (!object || !buffer) fail("Failed to share IOSurface between Metal and ANE");
    }
};

struct ProcBinding {
    bool valid = false;
    NSNumber *index = nil;
    NSArray *input_indices = nil;
    NSArray *output_indices = nil;
    uint32_t w_pos = 0;
    uint32_t x_pos = 1;
};

struct Q4AneProgram {
    uint32_t n_gdn = 0;
    uint32_t n_qsa = 0;
    id<Q4AneModel> model = nil;
    bool loaded = false;
    // [is_full_attn (0=GDN, 1=QSA)][bucket_idx (0=256, 1=512)]
    ProcBinding procs[2][2];

    static string make_buffer_type(const char *dtype, uint32_t r, uint32_t c, uint32_t b) {
        const uint32_t s = AneSurface::stride_elems_for(c, b);
        const uint64_t plane = uint64_t(r) * s;
        return string("tensor_buffer<") + dtype + ", shape=[1, 1, " + to_string(r) + ", " + to_string(c) +
               "], strides=[" + to_string(plane) + ", " + to_string(plane) + ", " + to_string(s) +
               ", 1], interleave_factors=[1, 1, 1, 1]>";
    }

    static string make_strides_vec(uint32_t r, uint32_t c, uint32_t b) {
        const uint32_t s = AneSurface::stride_elems_for(c, b);
        const uint64_t plane = uint64_t(r) * s;
        return "[" + to_string(plane) + ", " + to_string(plane) + ", " + to_string(s) + ", 1]";
    }

    static string proc_name(bool is_qsa, uint32_t m) {
        return string(is_qsa ? "qsa_" : "gdn_") + to_string(m);
    }

    static string emit_procedure(bool is_qsa, uint32_t n_out, uint32_t m) {
        const string w_name = is_qsa ? "w_qsa" : "w_gdn";
        const string w_ty = make_buffer_type("int8", n_out, kHiddenK, 1u);
        const string x_ty = make_buffer_type("int8", m, kHiddenK, 1u);
        const string y_ty = make_buffer_type("fp16", n_out, m, 2u);
        const string y_strides = make_strides_vec(n_out, m, 2u);
        const string n_s = to_string(n_out);
        const string k_s = to_string(kHiddenK);
        const string m_s = to_string(m);

        string s;
        s += "    func " + proc_name(is_qsa, m) + "<ios18>(" + w_ty + " " + w_name + ", " + x_ty + " x) {\n";
        s += "        tensor<int8, [1, 1, " + n_s + ", " + k_s + "]> w_t = tensor_buffer_to_tensor<ios17>(input = " + w_name + ");\n";
        s += "        tensor<fp16, [1, 1, " + n_s + ", " + k_s + "]> w_d = dequantize(input = w_t, scale = fp16(0x1p-7));\n";
        s += "        tensor<int8, [1, 1, " + m_s + ", " + k_s + "]> x_t = tensor_buffer_to_tensor<ios17>(input = x);\n";
        s += "        tensor<fp16, [1, 1, " + m_s + ", " + k_s + "]> x_d = dequantize(input = x_t, scale = fp16(0x1p-7));\n";
        s += "        tensor<fp16, [1, 1, " + n_s + ", " + m_s + "]> yt = matmul(transpose_x = bool(false), transpose_y = bool(true), x = w_d, y = x_d);\n";
        s += "        " + y_ty + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y_strides + "));\n";
        s += "    } -> (y);\n";
        return s;
    }

    void compile_and_load(uint32_t gdn_n, uint32_t qsa_n, const char *cache_dir, Q4AneStats &stats) {
        n_gdn = gdn_n;
        n_qsa = qsa_n;
        string mil = "program(1.3)\n{\n";
        if (n_gdn > 0u) {
            mil += emit_procedure(false, n_gdn, kBucketSmall);
            mil += emit_procedure(false, n_gdn, kBucketLarge);
        }
        if (n_qsa > 0u) {
            mil += emit_procedure(true, n_qsa, kBucketSmall);
            mil += emit_procedure(true, n_qsa, kBucketLarge);
        }
        mil += "}\n";

        NSData *source = [NSData dataWithBytes:mil.data() length:mil.size()];
        uint64_t hash = 14695981039346656037ULL;
        const auto *bytes = static_cast<const uint8_t *>(source.bytes);
        for (size_t i = 0; i < source.length; ++i) {
            hash = (hash ^ bytes[i]) * 1099511628211ULL;
        }
        NSString *key = [NSString stringWithFormat:@"qwen4_ane_%016llx", (unsigned long long)hash];
        NSString *base = (cache_dir && *cache_dir) ? @(cache_dir) : @"~/.cache/lamq6/ane_cache";
        NSURL *url = [NSURL fileURLWithPath:[base.stringByExpandingTildeInPath stringByAppendingPathComponent:key]
                                isDirectory:YES];
        NSError *err = nil;
        if (![NSFileManager.defaultManager createDirectoryAtURL:url
                                    withIntermediateDirectories:YES
                                                     attributes:nil
                                                          error:&err]) {
            fail("ANE cache directory creation failed", err);
        }
        NSURL *mil_path = [url URLByAppendingPathComponent:@"model.mil"];
        if (![source isEqualToData:[NSData dataWithContentsOfURL:mil_path]] &&
            ![source writeToURL:mil_path options:NSDataWritingAtomic error:&err]) {
            fail("ANE model.mil write failed", err);
        }

        model = [ane_api().model modelAtURL:url key:key];
        if (!model) fail("Cannot create Qwen4 ANE model handle");

        auto client = ane_api().client;
        bool cached = [client compiledModelExistsFor:model];
        for (;;) {
            if (!cached) {
                const double t0 = now_ms();
                NSDictionary *opts = @{
                    @"kANEFModelType": @"kANEFModelMIL",
                    @"kANEFNetPlistFilenameKey": @"model.mil",
                };
                if (![client compileModel:model options:opts qos:kQos error:&err]) {
                    fail("Qwen4 ANE MIL compilation failed", err);
                }
                stats.compile_ms = now_ms() - t0;
            }
            const double t0 = now_ms();
            if ([client loadModel:model options:@{} qos:kQos error:&err]) {
                loaded = true;
                stats.load_ms = now_ms() - t0;
                break;
            }
            if (!cached) fail("Qwen4 ANE model load failed", err);
            [client purgeCompiledModel:model];
            cached = false;
        }
        bind_procedures();
    }

    void bind_procedures() {
        NSDictionary *desc = [model modelAttributes][@"ANEFModelDescription"];
        NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
        NSArray *sym_names = desc[@"kANEFModelInputSymbolsArrayKey"];
        NSArray *entries = desc[@"ANEFModelProcedures"];
        if (!desc || !ids || !sym_names || !entries) fail("Missing ANE model metadata");

        auto bind_one = [&](bool is_qsa, uint32_t m, uint32_t bidx) {
            const string pname = proc_name(is_qsa, m);
            NSNumber *idx = ids[@(pname.c_str())];
            NSDictionary *entry = nil;
            for (NSDictionary *cand in entries) {
                if ([idx isEqual:cand[@"ANEFModelProcedureID"]]) {
                    entry = cand;
                    break;
                }
            }
            if (!entry) fail("Missing ANE procedure " + pname);
            NSArray *in_idx = entry[@"ANEFModelInputSymbolIndexArray"];
            NSArray *out_idx = entry[@"ANEFModelOutputSymbolIndexArray"];
            if (!in_idx || !out_idx || in_idx.count != 2 || out_idx.count != 1) {
                fail("Unexpected ANE symbol count in " + pname);
            }
            uint32_t w_pos = 2u, x_pos = 2u;
            for (NSUInteger i = 0; i < 2; ++i) {
                NSNumber *slot = in_idx[i];
                if (slot.unsignedIntegerValue >= sym_names.count) fail("Invalid ANE input symbol index");
                NSString *nm = sym_names[slot.unsignedIntegerValue];
                if ([nm hasPrefix:@"w"]) w_pos = (uint32_t)i;
                else if ([nm isEqualToString:@"x"]) x_pos = (uint32_t)i;
            }
            if (w_pos >= 2u || x_pos >= 2u || w_pos == x_pos) {
                fail("Cannot resolve w/x input slots in " + pname);
            }
            procs[is_qsa ? 1 : 0][bidx] = {true, idx, in_idx, out_idx, w_pos, x_pos};
        };

        if (n_gdn > 0u) {
            bind_one(false, kBucketSmall, 0u);
            bind_one(false, kBucketLarge, 1u);
        }
        if (n_qsa > 0u) {
            bind_one(true, kBucketSmall, 0u);
            bind_one(true, kBucketLarge, 1u);
        }
    }

    ~Q4AneProgram() {
        if (!loaded) return;
        @try {
            [ane_api().client unloadModel:model options:@{} qos:kQos error:nil];
        } @catch (NSException *) {}
    }
};

struct Q4AneJob {
    using Clock = std::chrono::steady_clock;
    std::mutex mu;
    std::condition_variable cv;
    id<MTLSharedEvent> wait_ev = nil;
    id<MTLSharedEvent> done_ev = nil;
    uint64_t wait_val = 0;
    uint64_t done_val = 0;
    Clock::time_point deadline;
    bool returned = false;
    bool reported = false;
    bool accepted = false;
    bool late = false;
    const char *failure = nullptr;
    double finished_ms = 0.0;

    Q4AneJob(id<MTLSharedEvent> wev, uint64_t wv, id<MTLSharedEvent> dev, uint64_t dv, uint32_t timeout_ms)
        : wait_ev(wev), done_ev(dev), wait_val(wv), done_val(dv),
          deadline(Clock::now() + std::chrono::milliseconds(timeout_ms)) {}

    void complete(bool ok) {
        std::lock_guard lock(mu);
        if (reported) return;
        reported = true;
        late |= (Clock::now() > deadline);
        finished_ms = now_ms();
        if (!ok) failure = "ANE completion handler reported failure";
        cv.notify_all();
    }

    void submitted(bool ok) {
        std::lock_guard lock(mu);
        returned = true;
        late |= (Clock::now() > deadline);
        accepted = ok;
        if (!ok) {
            reported = true;
            failure = "ANE evaluateWithModel failed";
        }
        cv.notify_all();
    }

    const char *wait(double started_ms, double &ane_ms_out, bool &timed_out_out) {
        timed_out_out = false;
        std::unique_lock lock(mu);
        if (cv.wait_until(lock, deadline, [&] { return returned && reported; }) && !late) {
            if (failure) return failure;
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (done_ev.signaledValue >= done_val ||
                (left > 0 && [done_ev waitUntilSignaledValue:done_val timeoutMS:(uint64_t)left])) {
                ane_ms_out = std::max(0.0, finished_ms - started_ms);
                return nullptr;
            }
        }
        timed_out_out = true;
        return "ANE watchdog timeout";
    }

    bool reusable() {
        std::lock_guard lock(mu);
        return returned && reported && (!accepted || done_ev.signaledValue >= done_val);
    }
};

static bool supported_wbank_kind(int32_t kind) {
    return kind == Q4_LIN_BF16 || kind == Q4_LIN_FP16 || kind == Q4_LIN_Q8 ||
           kind == Q4_LIN_Q6 || kind == Q4_LIN_Q5 || kind == Q4_LIN_Q4;
}

static id<MTLComputePipelineState> wbank_pso_for_kind(LamqMetalContext *ctx, int32_t kind) {
    switch (kind) {
        case Q4_LIN_BF16: return ctx->pso("q4_ane_build_wbank_bf16");
        case Q4_LIN_FP16: return ctx->pso("q4_ane_build_wbank_fp16");
        case Q4_LIN_Q8:   return ctx->pso("q4_ane_build_wbank_q8");
        case Q4_LIN_Q6:   return ctx->pso("q4_ane_build_wbank_q6");
        case Q4_LIN_Q5:   return ctx->pso("q4_ane_build_wbank_q5");
        case Q4_LIN_Q4:   return ctx->pso("q4_ane_build_wbank_q4");
        default:          return nil;
    }
}

} // namespace

struct Q4AneContext {
    mutable std::mutex mu;
    LamqMetalContext *metal_ctx = nullptr;
    uint32_t watchdog_ms = kDefaultWatchdogMs;
    uint32_t fault_mode = 0;
    Q4AneStats stats{};
    double cur_ane_ms = 0.0;

    uint32_t n_layers = 0;
    uint32_t n_gdn = 0;
    uint32_t n_qsa = 0;
    uint32_t n_qsa_q = 0;
    uint32_t n_qsa_kv = 0;
    std::vector<uint8_t> layer_is_full;

    // Pre-quantized per-layer INT8 weight banks (read only by ANE after build!)
    std::vector<AneSurface> w_surfs;
    id<MTLBuffer> w_scales_buf = nil;
    std::vector<uint32_t> w_scale_offs; // element offsets in float[]

    // Ping-pong activation/output surfaces (slot 0 = Chunk 0, slot 1 = Chunk 1)
    AneSurface x_surfs[2];
    AneSurface y_surfs[2];
    id<MTLBuffer> x_scales_buf = nil;   // [2, 512] float
    id<MTLBuffer> status_buf = nil;     // [1] uint32

    // Pre-built request surface arrays: [layer_idx * 4 + slot * 2 + bucket_idx]
    std::vector<NSArray *> req_inputs;
    NSArray *req_outputs[2] = {nil, nil};

    std::shared_ptr<Q4AneProgram> program;
    std::shared_ptr<Q4AneJob> last_job;
    dispatch_queue_t service = nil;
    id<MTLSharedEvent> gpu_ready_ev = nil;
    id<MTLSharedEvent> ane_done_ev = nil;
    uint64_t gpu_sig = 0;
    uint64_t ane_sig = 0;

    Q4AneContext(const Q4PrefillAccess &acc, const Q4AneConfig &cfg) : metal_ctx(acc.ctx) {
        if (!acc.ctx || !acc.ctx->supports_metal4) fail("Metal 4 required for Qwen4 ANE prefill");
        if (acc.is_split != 0) fail("Qwen4 ANE prefill supports packed checkpoints only");
        if (acc.n_layers == 0u) fail("No decoder layers bound");
        if (cfg.fault_mode > 3u) fail("Invalid Qwen4 ANE fault mode");

        watchdog_ms = cfg.watchdog_ms ? std::min(cfg.watchdog_ms, kMaxWatchdogMs) : kDefaultWatchdogMs;
        fault_mode = cfg.fault_mode;
        n_layers = acc.n_layers;
        stats.n_layers = n_layers;

        // Validate every layer's attention input projections and collect dimensions.
        layer_is_full.resize(n_layers, 0u);
        for (uint32_t li = 0u; li < n_layers; ++li) {
            const auto &bl = acc.layers[li];
            layer_is_full[li] = bl.is_full_attn ? 1u : 0u;
            if (!bl.is_full_attn) {
                if (bl.gdn_qkvz.K != kHiddenK || bl.gdn_qkvz.M == 0u || (bl.gdn_qkvz.M % 64u) != 0u ||
                    !supported_wbank_kind(bl.gdn_qkvz.kind)) {
                    fail("Unsupported GDN qkvz projection for ANE offload");
                }
                if (n_gdn == 0u) n_gdn = bl.gdn_qkvz.M;
                else if (n_gdn != bl.gdn_qkvz.M) fail("Inconsistent GDN qkvz rows across layers");
                stats.n_gdn_layers++;
            } else {
                if (bl.qsa_q_proj.K != kHiddenK || bl.qsa_q_proj.M == 0u || (bl.qsa_q_proj.M % 64u) != 0u ||
                    !supported_wbank_kind(bl.qsa_q_proj.kind)) {
                    fail("Unsupported QSA q_proj projection for ANE offload");
                }
                uint32_t kv_m = 1664u;
                if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                    if (bl.qsa_kv_idx_lin.K != kHiddenK || bl.qsa_kv_idx_lin.M == 0u ||
                        !supported_wbank_kind(bl.qsa_kv_idx_lin.kind)) {
                        fail("Unsupported QSA kv_idx linear projection for ANE offload");
                    }
                    kv_m = bl.qsa_kv_idx_lin.M;
                } else if (!bl.qsa_kv_idx_w.buf) {
                    fail("Missing QSA kv_idx weights for ANE offload");
                }
                const uint32_t tot = bl.qsa_q_proj.M + kv_m;
                if ((tot % 64u) != 0u) fail("QSA stacked output rows must be a multiple of 64");
                if (n_qsa == 0u) {
                    n_qsa = tot;
                    n_qsa_q = bl.qsa_q_proj.M;
                    n_qsa_kv = kv_m;
                } else if (n_qsa != tot || n_qsa_q != bl.qsa_q_proj.M || n_qsa_kv != kv_m) {
                    fail("Inconsistent QSA projection shapes across layers");
                }
                stats.n_qsa_layers++;
            }
        }

        // Verify ANE hardware & private framework ABI.
        (void)ane_api();

        id<MTLDevice> dev = acc.ctx->device;
        gpu_ready_ev = [dev newSharedEvent];
        ane_done_ev = [dev newSharedEvent];
        if (!gpu_ready_ev || !ane_done_ev ||
            ![gpu_ready_ev respondsToSelector:NSSelectorFromString(@"eventPort")] ||
            ![ane_done_ev respondsToSelector:NSSelectorFromString(@"eventPort")]) {
            fail("Metal device cannot share MTLSharedEvent with ANE");
        }
        auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, kQos, 0);
        service = dispatch_queue_create("lamq6.qwen4.ane.evaluate", attr);
        if (!service) fail("Cannot create ANE dispatch queue");

        // Allocate per-layer INT8 weight bank IOSurfaces and unified FP32 row scale buffer.
        w_surfs.reserve(n_layers);
        w_scale_offs.resize(n_layers, 0u);
        uint32_t total_scale_elems = 0u;
        for (uint32_t li = 0u; li < n_layers; ++li) {
            const uint32_t n_rows = layer_is_full[li] ? n_qsa : n_gdn;
            w_surfs.emplace_back(dev, n_rows, kHiddenK, 1u);
            stats.weight_bank_bytes += w_surfs.back().alloc_bytes;
            w_scale_offs[li] = total_scale_elems;
            total_scale_elems += n_rows;
        }
        const size_t w_scale_bytes = lamq_align_up(size_t(total_scale_elems) * sizeof(float), kPageBytes);
        w_scales_buf = [dev newBufferWithLength:w_scale_bytes options:MTLResourceStorageModeShared];
        if (!w_scales_buf) fail("Cannot allocate Qwen4 ANE weight scales");
        stats.weight_bank_bytes += w_scales_buf.length;

        // Allocate 2 ping-pong activation/output IOSurfaces (max bucket M = 512; M = 256 uses packed prefix).
        const uint32_t max_n = std::max(n_gdn, n_qsa);
        for (uint32_t s = 0u; s < 2u; ++s) {
            x_surfs[s] = AneSurface(dev, kBucketLarge, kHiddenK, 1u);
            y_surfs[s] = AneSurface(dev, max_n, kBucketLarge, 2u);
            stats.io_surface_bytes += x_surfs[s].alloc_bytes + y_surfs[s].alloc_bytes;
            req_outputs[s] = @[y_surfs[s].object];
        }
        x_scales_buf = [dev newBufferWithLength:(2u * kBucketLarge * sizeof(float))
                                        options:MTLResourceStorageModeShared];
        status_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!x_scales_buf || !status_buf) fail("Cannot allocate Qwen4 ANE auxiliary buffers");
        stats.io_surface_bytes += x_scales_buf.length + status_buf.length;

        // Build all 40 layers' INT8 weight banks in ONE single Metal 4 command buffer!
        build_weight_banks(acc);

        // Compile & load the single shared dynamic-weight MIL program.
        program = std::make_shared<Q4AneProgram>();
        program->compile_and_load(n_gdn, n_qsa, cfg.cache_dir, stats);

        // Pre-build 2-element NSArray input lists for every (layer, slot, bucket) combination.
        req_inputs.resize((size_t)n_layers * 4u, nil);
        for (uint32_t li = 0u; li < n_layers; ++li) {
            const uint32_t kind_idx = layer_is_full[li] ? 1u : 0u;
            for (uint32_t slot = 0u; slot < 2u; ++slot) {
                for (uint32_t bidx = 0u; bidx < 2u; ++bidx) {
                    const auto &pb = program->procs[kind_idx][bidx];
                    if (!pb.valid) continue;
                    id pair[2];
                    pair[pb.w_pos] = w_surfs[li].object;
                    pair[pb.x_pos] = x_surfs[slot].object;
                    req_inputs[(size_t)li * 4u + slot * 2u + bidx] = @[pair[0], pair[1]];
                }
            }
        }
    }

    void build_weight_banks(const Q4PrefillAccess &acc) {
        const double t0 = now_ms();
        LamqMetalContext *ctx = acc.ctx;
        ctx->ensure_resident_dynamic(w_scales_buf);
        for (uint32_t li = 0u; li < n_layers; ++li) {
            ctx->ensure_resident_dynamic(w_surfs[li].buffer);
        }

        auto cleanup_w_residency = [&]() {
            for (uint32_t li = 0u; li < n_layers; ++li) {
                ctx->remove_resident_dynamic(w_surfs[li].buffer);
            }
        };

        try {
            LamqMtl4Pass pass;
            if (!pass.begin(ctx, !acc.use_serial)) fail("Cannot begin Metal 4 pass for ANE weight bank build");
            const LamqBufRef dummy{w_scales_buf, 0, 0};

            auto encode_one = [&](const Q4BoundLinear &lin, uint32_t li, uint32_t dst_row_off) {
                id<MTLComputePipelineState> st = wbank_pso_for_kind(ctx, lin.kind);
                if (!st) fail("Missing q4_ane_build_wbank PSO");
                Q4Dims d{lin.M, lin.K, dst_row_off, w_surfs[li].row_stride_elems};
                pass.set_pso(st);
                pass.set_buf(0, lin.w0);
                pass.set_buf(1, lin.w1.buf ? lin.w1 : dummy);
                pass.set_buf(2, lin.w2.buf ? lin.w2 : dummy);
                pass.set_buf(3, w_surfs[li].buffer, 0);
                pass.set_buf(4, w_scales_buf, (NSUInteger)w_scale_offs[li] * sizeof(float));
                pass.set_bytes(5, &d, sizeof(d));
                pass.dispatch_tgs(MTLSizeMake(lin.M, 1, 1), MTLSizeMake(128, 1, 1));
            };

            for (uint32_t li = 0u; li < n_layers; ++li) {
                const auto &bl = acc.layers[li];
                if (!bl.is_full_attn) {
                    encode_one(bl.gdn_qkvz, li, 0u);
                } else {
                    encode_one(bl.qsa_q_proj, li, 0u);
                    if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                        encode_one(bl.qsa_kv_idx_lin, li, bl.qsa_q_proj.M);
                    } else {
                        Q4BoundLinear kv_bf16;
                        kv_bf16.kind = Q4_LIN_BF16;
                        kv_bf16.M = n_qsa_kv;
                        kv_bf16.K = kHiddenK;
                        kv_bf16.w0 = bl.qsa_kv_idx_w;
                        encode_one(kv_bf16, li, bl.qsa_q_proj.M);
                    }
                }
            }

            const int rc = pass.commit_and_wait();
            cleanup_w_residency();
            if (rc != 0) fail("Metal 4 weight bank build command failed");
        } catch (...) {
            cleanup_w_residency();
            throw;
        }
        stats.weight_build_ms = now_ms() - t0;
    }

    void retire_locked(const char *reason) {
        if (!stats.retired) {
            stats.retired = 1u;
            std::snprintf(stats.retire_reason, sizeof(stats.retire_reason), "%s", reason);
        }
    }

    ~Q4AneContext() {
        // Wait briefly for any outstanding job handle to release cleanly before tearing down.
        if (last_job) {
            double dummy_ms = 0.0;
            bool dummy_to = false;
            last_job->wait(now_ms(), dummy_ms, dummy_to);
            last_job.reset();
        }
        if (metal_ctx) {
            if (w_scales_buf) metal_ctx->remove_resident_dynamic(w_scales_buf);
            if (x_scales_buf) metal_ctx->remove_resident_dynamic(x_scales_buf);
            if (status_buf) metal_ctx->remove_resident_dynamic(status_buf);
            for (uint32_t s = 0u; s < 2u; ++s) {
                if (x_surfs[s].buffer) metal_ctx->remove_resident_dynamic(x_surfs[s].buffer);
                if (y_surfs[s].buffer) metal_ctx->remove_resident_dynamic(y_surfs[s].buffer);
            }
        }
    }
};

// ============================================================================
// Internal Bridge Functions (used by qwen4_prefill.mm)
// ============================================================================

bool q4_ane_internal_prepare_2x(
    Q4AneContext *ane,
    LamqMetalContext *ctx,
    uint32_t M,
    uint32_t n_layers,
    Q4AneSlotBuffers slots[2],
    id<MTLBuffer> __strong &w_scales_buf_out,
    const uint32_t *&w_scale_offs_out,
    id<MTLSharedEvent> __strong &gpu_ready_ev_out,
    uint64_t &gpu_sig_out,
    uint32_t &fault_mode_out
) {
    if (!ane || !ctx || (M != kBucketSmall && M != kBucketLarge) || ane->n_layers != n_layers) return false;
    std::lock_guard lock(ane->mu);
    ane->cur_ane_ms = 0.0;
    if (ane->last_job && !ane->last_job->reusable()) {
        ane->retire_locked("Unfinished ANE request");
    }

    ctx->ensure_resident_dynamic(ane->w_scales_buf);
    ctx->ensure_resident_dynamic(ane->x_scales_buf);
    ctx->ensure_resident_dynamic(ane->status_buf);
    for (uint32_t s = 0u; s < 2u; ++s) {
        ctx->ensure_resident_dynamic(ane->x_surfs[s].buffer);
        ctx->ensure_resident_dynamic(ane->y_surfs[s].buffer);
        slots[s].x_buf = ane->x_surfs[s].buffer;
        slots[s].x_stride = ane->x_surfs[s].row_stride_elems;
        slots[s].x_scale_buf = ane->x_scales_buf;
        slots[s].x_scale_off = (NSUInteger)s * kBucketLarge * sizeof(float);
        slots[s].y_buf = ane->y_surfs[s].buffer;
        slots[s].status_buf = ane->status_buf;
    }
    w_scales_buf_out = ane->w_scales_buf;
    w_scale_offs_out = ane->w_scale_offs.data();
    gpu_ready_ev_out = ane->gpu_ready_ev;
    gpu_sig_out = ane->gpu_sig;
    fault_mode_out = ane->fault_mode;
    return true;
}

bool q4_ane_internal_is_retired(const Q4AneContext *ane) {
    if (!ane) return true;
    std::lock_guard lock(ane->mu);
    return ane->stats.retired != 0u;
}

void *q4_ane_internal_launch_async(
    Q4AneContext *ane,
    uint32_t layer_idx,
    uint32_t slot,
    uint32_t M,
    uint64_t wait_gpu_sig
) {
    if (!ane || layer_idx >= ane->n_layers || slot > 1u || (M != kBucketSmall && M != kBucketLarge)) {
        return nullptr;
    }
    std::shared_ptr<Q4AneJob> job;
    std::shared_ptr<Q4AneProgram> prog;
    NSArray *inputs = nil;
    NSArray *outputs = nil;
    ProcBinding pb;
    uint32_t fault = 0u;
    dispatch_queue_t q = nil;

    {
        std::lock_guard lock(ane->mu);
        if (ane->stats.retired) return nullptr;
        const uint32_t kind_idx = ane->layer_is_full[layer_idx] ? 1u : 0u;
        const uint32_t bidx = (M == kBucketLarge) ? 1u : 0u;
        pb = ane->program->procs[kind_idx][bidx];
        if (!pb.valid) {
            ane->retire_locked("Missing ANE procedure binding");
            return nullptr;
        }
        const uint64_t done_val = ++ane->ane_sig;
        job = std::make_shared<Q4AneJob>(ane->gpu_ready_ev, wait_gpu_sig, ane->ane_done_ev, done_val, ane->watchdog_ms);
        ane->last_job = job;
        prog = ane->program;
        inputs = ane->req_inputs[(size_t)layer_idx * 4u + slot * 2u + bidx];
        outputs = ane->req_outputs[slot];
        fault = ane->fault_mode;
        q = ane->service;
    }

    if (fault == 1u) {
        // Inject lost completion event to exercise the watchdog timeout path without hanging hardware.
        std::lock_guard jlock(job->mu);
        job->returned = true;
        job->reported = true;
    } else {
        dispatch_async(q, ^{
            @autoreleasepool {
                bool accepted = false;
                @try {
                    const auto &f = ane_api();
                    id sig = [f.signal signalEventWithValue:job->done_val
                                                 symbolIndex:0
                                                   eventType:0
                                                 sharedEvent:job->done_ev];
                    id wait = [f.wait waitEventWithValue:job->wait_val
                                             sharedEvent:job->wait_ev
                                               eventType:0];
                    id evs = (sig && wait)
                        ? [f.events sharedEventsWithSignalEvents:@[sig] waitEvents:@[wait]]
                        : nil;
                    id<Q4AneRequest> req = evs
                        ? [f.request requestWithInputs:inputs
                                          inputIndices:pb.input_indices
                                               outputs:outputs
                                         outputIndices:pb.output_indices
                                         weightsBuffer:nil
                                             perfStats:nil
                                        procedureIndex:pb.index
                                          sharedEvents:evs
                                     transactionHandle:nil]
                        : nil;
                    if (req) {
                        [req setCompletionHandler:^(BOOL success, NSError *) {
                            (void)prog;
                            job->complete(success);
                        }];
                        NSError *err = nil;
                        accepted = (fault != 2u) &&
                                   [f.client evaluateWithModel:prog->model options:@{} request:req qos:kQos error:&err];
                    }
                } @catch (NSException *) {}
                job->submitted(accepted);
            }
        });
    }

    return new std::shared_ptr<Q4AneJob>(std::move(job));
}

bool q4_ane_internal_wait_job(Q4AneContext *ane, void *job_handle, double started_ms) {
    if (!job_handle) return false;
    auto *holder = static_cast<std::shared_ptr<Q4AneJob> *>(job_handle);
    std::shared_ptr<Q4AneJob> job = std::move(*holder);
    delete holder;
    if (!ane || !job) return false;

    double ane_ms = 0.0;
    bool timed_out = false;
    const char *err = job->wait(started_ms, ane_ms, timed_out);

    std::lock_guard lock(ane->mu);
    if (!err) {
        ane->cur_ane_ms += ane_ms;
        if (ane->last_job == job) ane->last_job.reset();
        return true;
    }
    if (timed_out) ++ane->stats.watchdog_trips;
    ++ane->stats.fallback_count;
    ane->retire_locked(err);
    if (ane->last_job == job && job->reusable()) {
        ane->last_job.reset();
    }
    return false;
}

void q4_ane_internal_drain_job(Q4AneContext *ane, void *job_handle) {
    if (!job_handle) return;
    auto *holder = static_cast<std::shared_ptr<Q4AneJob> *>(job_handle);
    std::shared_ptr<Q4AneJob> job = std::move(*holder);
    delete holder;
    if (!job) return;
    double ane_ms = 0.0;
    bool timed_out = false;
    (void)job->wait(now_ms(), ane_ms, timed_out);
    if (ane) {
        std::lock_guard lock(ane->mu);
        if (ane->last_job == job && job->reusable()) ane->last_job.reset();
    }
}

void q4_ane_internal_record_served(Q4AneContext *ane) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    ++ane->stats.dispatches_served;
}

void q4_ane_internal_report_nonfinite(Q4AneContext *ane) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    ++ane->stats.nonfinite_trips;
    ++ane->stats.fallback_count;
    ane->retire_locked("Non-finite ANE output");
}

void q4_ane_internal_commit_gpu_sig(Q4AneContext *ane, uint64_t new_gpu_sig) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    if (new_gpu_sig > ane->gpu_sig) ane->gpu_sig = new_gpu_sig;
}

void q4_ane_internal_finish_2x(Q4AneContext *ane, double total_ms, double gpu_ms) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    ane->stats.last_total_ms = total_ms;
    ane->stats.last_gpu_ms = gpu_ms;
    ane->stats.last_ane_ms = ane->cur_ane_ms;
}

// ============================================================================
// Public C API
// ============================================================================

extern "C" {

int q4_ane_probe_hardware(Q4AneHardwareInfo *out) {
    if (!out) return -1;
    @autoreleasepool {
        try {
            *out = checked([] { return ane_api().info; });
        } catch (const std::exception &e) {
            *out = {};
            std::snprintf(out->unavailable_reason, sizeof(out->unavailable_reason), "%s", e.what());
        }
    }
    return 0;
}

Q4AneContext *q4_ane_create(
    Q4NativeEngine *eng,
    const Q4AneConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap) err_buf[0] = '\0';
    @autoreleasepool {
        try {
            return checked([&] {
                if (!eng) fail("Null Q4NativeEngine");
                Q4PrefillAccess acc;
                if (!q4_internal_get_prefill_access(eng, acc)) fail("Qwen4 model is not bound");
                Q4AneConfig eff{};
                if (cfg) eff = *cfg;
                return new Q4AneContext(acc, eff);
            });
        } catch (const std::exception &e) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "%s", e.what());
            return nullptr;
        }
    }
}

void q4_ane_destroy(Q4AneContext *ane) {
    if (!ane) return;
    @autoreleasepool {
        delete ane;
    }
}

int q4_ane_get_stats(const Q4AneContext *ane, Q4AneStats *out) {
    if (!ane || !out) return -1;
    std::lock_guard lock(ane->mu);
    *out = ane->stats;
    return 0;
}

uint64_t q4_ane_memory_bytes(const Q4AneContext *ane) {
    if (!ane) return 0u;
    std::lock_guard lock(ane->mu);
    return ane->stats.weight_bank_bytes + ane->stats.io_surface_bytes;
}

void q4_ane_set_fault_mode(Q4AneContext *ane, uint32_t fault_mode, uint32_t watchdog_ms) {
    if (!ane || fault_mode > 3u) return;
    std::lock_guard lock(ane->mu);
    ane->fault_mode = fault_mode;
    ane->watchdog_ms = watchdog_ms ? std::min(watchdog_ms, kMaxWatchdogMs) : kDefaultWatchdogMs;
}

void q4_ane_reset_breaker(Q4AneContext *ane) {
    if (!ane) return;
    std::lock_guard lock(ane->mu);
    if (ane->last_job && !ane->last_job->reusable()) return;
    ane->last_job.reset();
    ane->stats.retired = 0u;
    ane->stats.retire_reason[0] = '\0';
}

} // extern "C"
